"""Offline unit tests for active alerts tracking, trailing stop, and EXIT events."""

from datetime import datetime

import pytest

from scanner.ai_analyzer import TradeDecision
from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ
from scanner.trade_tracker import ActiveAlertsManager


def _quote(symbol: str, price: float) -> LiveQuote:
    return LiveQuote(symbol, f"{symbol} Co", price, 98.0, price, 97.5, 2.0, 500_000.0, 50_000_000.0)


def _buy(entry: float = 100.0, stop: float = 99.0, target: float = 102.5) -> TradeDecision:
    return TradeDecision(
        decision="BUY",
        entry=entry,
        stop_loss=stop,
        target=target,
        reason_ar="اختراق قوي.",
    )


def test_target_hit_emits_exit_and_deducts_half_percent_fees() -> None:
    mgr = ActiveAlertsManager()
    t0 = datetime(2026, 12, 17, 11, 0, tzinfo=CAIRO_TZ)
    mgr.open_alert(_quote("TMGH", 100.0), _buy(100.0, 99.0, 102.5), t0)
    assert mgr.is_active("TMGH") is True

    events = mgr.check_live_quotes(
        {"TMGH": _quote("TMGH", 102.5)},
        datetime(2026, 12, 17, 11, 20, tzinfo=CAIRO_TZ),
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.event_type == "EXIT"
    assert ev.reason == "TARGET_HIT"
    assert ev.gross_pnl_pct == pytest.approx(2.5)
    assert ev.net_pnl_pct == pytest.approx(2.0)  # 2.5% - 0.5% fees
    assert mgr.is_active("TMGH") is False


def test_stop_loss_emits_exit() -> None:
    mgr = ActiveAlertsManager()
    mgr.open_alert(_quote("ADIB", 100.0), _buy(100.0, 99.0, 102.5), datetime(2026, 12, 17, 11, 0, tzinfo=CAIRO_TZ))

    events = mgr.check_live_quotes(
        {"ADIB": _quote("ADIB", 99.0)},
        datetime(2026, 12, 17, 11, 10, tzinfo=CAIRO_TZ),
    )
    assert len(events) == 1
    assert events[0].event_type == "EXIT"
    assert events[0].reason == "STOP_LOSS"
    assert events[0].net_pnl_pct == pytest.approx(-1.5)
    assert mgr.is_active("ADIB") is False


def test_trailing_stop_activates_at_plus_1_5_pct_and_protects_breakeven() -> None:
    mgr = ActiveAlertsManager()
    mgr.open_alert(_quote("ETEL", 100.0), _buy(100.0, 99.0, 103.0), datetime(2026, 12, 17, 11, 0, tzinfo=CAIRO_TZ))

    # Price hits +1.5% (101.5) -> raises stop_loss to 100.5 (entry * 1.005)
    events1 = mgr.check_live_quotes(
        {"ETEL": _quote("ETEL", 101.5)},
        datetime(2026, 12, 17, 11, 15, tzinfo=CAIRO_TZ),
    )
    assert len(events1) == 1
    assert events1[0].event_type == "TRAILING_STOP"
    assert events1[0].alert.stop_loss == pytest.approx(100.5)
    assert mgr.is_active("ETEL") is True

    # Pullback to 100.5 -> exits via TRAILING_STOP_HIT at 0.0% net after 0.5% fees
    events2 = mgr.check_live_quotes(
        {"ETEL": _quote("ETEL", 100.5)},
        datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ),
    )
    assert len(events2) == 1
    assert events2[0].event_type == "EXIT"
    assert events2[0].reason == "TRAILING_STOP_HIT"
    assert events2[0].gross_pnl_pct == pytest.approx(0.5)
    assert events2[0].net_pnl_pct == pytest.approx(0.0)
    assert mgr.is_active("ETEL") is False


def test_14_10_eod_close_reminder_closes_remaining_active_alerts() -> None:
    mgr = ActiveAlertsManager()
    mgr.open_alert(_quote("ORAS", 100.0), _buy(100.0, 99.0, 103.0), datetime(2026, 12, 17, 13, 0, tzinfo=CAIRO_TZ))

    # At 14:09 -> still open
    assert (
        mgr.check_live_quotes(
            {"ORAS": _quote("ORAS", 100.8)},
            datetime(2026, 12, 17, 14, 9, tzinfo=CAIRO_TZ),
        )
        == []
    )
    assert mgr.is_active("ORAS") is True

    # At 14:10 -> EOD_CLOSE_1410 EXIT fires
    events = mgr.check_live_quotes(
        {"ORAS": _quote("ORAS", 100.8)},
        datetime(2026, 12, 17, 14, 10, tzinfo=CAIRO_TZ),
    )
    assert len(events) == 1
    assert events[0].event_type == "EXIT"
    assert events[0].reason == "EOD_CLOSE_1410"
    assert events[0].net_pnl_pct == pytest.approx(0.3)
    assert mgr.is_active("ORAS") is False
