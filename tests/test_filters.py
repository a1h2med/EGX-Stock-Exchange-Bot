"""Offline unit tests for Stage-1 live guards (turnover, ORH, gap-up, high proximity) and Stage-2 intraday confirmation."""

import logging
from datetime import datetime, timedelta

import pytest

from scanner.data_fetcher import BaselineSnapshot, IntradayContext
from scanner.filters import (
    FilterConfig,
    filter_stage1_candidates,
    passes_intraday_context,
    passes_stage1,
)
from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ
from scanner.momentum import MomentumSignal, MomentumTracker
from scanner.opening_range import OpeningRangeTracker
from scanner.turnover import TurnoverBaselineCache, TurnoverMetrics


def _make_quote(**overrides: object) -> LiveQuote:
    defaults = dict(
        symbol="TMGH",
        name="Talaat Moustafa Group Holding",
        price=85.0,
        open=83.5,
        high=85.3,   # 0.35% pullback -> within 0.5%
        low=83.0,
        change_pct=1.8,
        volume=500_000.0,
        value_traded_egp=42_500_000.0,
    )
    defaults.update(overrides)
    return LiveQuote(**defaults)  # type: ignore[arg-type]


def _momentum(jump: float = 1.2, ratio: float | None = 2.5) -> MomentumSignal:
    return MomentumSignal(
        window_minutes=10.0,
        price_then=84.0,
        price_now=85.0,
        jump_pct=jump,
        window_volume=250_000.0,
        expected_window_volume=100_000.0,
        volume_ratio=ratio,
    )


def _turnover(
    current: float = 4_200_000.0,
    ratio: float | None = 2.4,
    expected: float | None = 1_750_000.0,
) -> TurnoverMetrics:
    return TurnoverMetrics(
        current_turnover_egp=current,
        avg_daily_turnover_egp=10_000_000.0 if ratio is not None else None,
        expected_turnover_egp=expected if ratio is not None else None,
        relative_turnover_ratio=ratio,
        elapsed_minutes=60.0,
        elapsed_ratio=60.0 / 270.0,
    )


def test_stage1_passes_with_all_live_guards() -> None:
    ok, reason = passes_stage1(_make_quote(), FilterConfig(), _momentum(), _turnover(), orh=84.8)
    assert ok is True, reason


def test_gap_up_and_opening_range_guards() -> None:
    cfg = FilterConfig()
    m = _momentum()
    t = _turnover()

    # Gap-up fade: live_price <= open -> rejected
    assert passes_stage1(_make_quote(price=83.5, open=83.5), cfg, m, t, orh=83.0)[0] is False
    assert passes_stage1(_make_quote(price=83.2, open=83.5), cfg, m, t, orh=83.0)[0] is False

    # Below ORH -> rejected; equal to ORH -> passes
    assert passes_stage1(_make_quote(price=85.0), cfg, m, t, orh=85.1)[0] is False
    assert passes_stage1(_make_quote(price=85.0), cfg, m, t, orh=85.0)[0] is True

    # Pullback from intraday high > 0.5% -> rejected; <= 0.5% -> passes
    assert passes_stage1(_make_quote(price=99.5, open=98.0, high=100.0), cfg, m, t, orh=99.0)[0] is True
    assert passes_stage1(_make_quote(price=99.4, open=98.0, high=100.0), cfg, m, t, orh=99.0)[0] is False


def test_dynamic_turnover_requires_both_ratio_and_floor() -> None:
    cfg = FilterConfig()
    m = _momentum()

    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=500_000.0, ratio=1.8), orh=84.0)[0] is True
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=10_000_000.0, ratio=1.79), orh=84.0)[0] is False
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=499_999.0, ratio=5.0), orh=84.0)[0] is False
    # Missing baseline falls back to 500K safety floor only
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=600_000.0, ratio=None), orh=84.0)[0] is True
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=400_000.0, ratio=None), orh=84.0)[0] is False


def test_stage2_intraday_context_uses_5m_15m_rsi_and_session_vwap() -> None:
    cfg = FilterConfig()
    q = _make_quote(price=85.0)

    good = IntradayContext("TMGH", rsi_5m=64.0, rsi_15m=60.0, session_vwap=84.0)
    assert passes_intraday_context(q, good, cfg)[0] is True

    below_vwap = IntradayContext("TMGH", rsi_5m=64.0, rsi_15m=60.0, session_vwap=85.0)
    assert passes_intraday_context(q, below_vwap, cfg)[0] is False

    overbought_15m = IntradayContext("TMGH", rsi_5m=65.0, rsi_15m=75.0, session_vwap=84.0)
    assert passes_intraday_context(q, overbought_15m, cfg)[0] is False

    # Falls back to 5m RSI when 15m is None
    fallback_5m = IntradayContext("TMGH", rsi_5m=62.0, rsi_15m=None, session_vwap=84.0)
    assert passes_intraday_context(q, fallback_5m, cfg)[0] is True


def test_stage1_ranking_and_debug_rejection_logs(caplog: pytest.LogCaptureFixture) -> None:
    cfg = FilterConfig(universe=frozenset({"TMGH", "ETEL", "ADIB"}))
    tracker = MomentumTracker()
    turnover_cache = TurnoverBaselineCache()
    orh_tracker = OpeningRangeTracker()

    premarket = datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ)
    turnover_cache.refresh_from_snapshots(
        [
            BaselineSnapshot("TMGH", "TMGH", "EGX", 10.0, 10.0, 2_700_000.0),
            BaselineSnapshot("ETEL", "ETEL", "EGX", 10.0, 10.0, 2_700_000.0),
            BaselineSnapshot("ADIB", "ADIB", "EGX", 10.0, 10.0, 2_700_000.0),
        ],
        premarket,
    )

    # Record ORH at 10:10 = 10.1
    t_orh = datetime(2026, 12, 17, 10, 10, tzinfo=CAIRO_TZ)
    orh_tracker.update(
        [
            _make_quote(symbol="TMGH", price=10.05, open=10.0, high=10.1),
            _make_quote(symbol="ETEL", price=10.05, open=10.0, high=10.1),
            _make_quote(symbol="ADIB", price=10.05, open=10.0, high=10.1),
        ],
        t_orh,
    )

    t0 = datetime(2026, 12, 17, 12, 5, tzinfo=CAIRO_TZ)
    t1 = t0 + timedelta(minutes=10)  # 12:15 -> elapsed_ratio=0.5, expected=13.5M
    before = [
        _make_quote(symbol="TMGH", price=10.05, open=10.0, high=10.1, volume=300_000.0, value_traded_egp=3_000_000.0),
        _make_quote(symbol="ETEL", price=10.05, open=10.0, high=10.1, volume=300_000.0, value_traded_egp=3_000_000.0),
        _make_quote(symbol="ADIB", price=10.05, open=10.0, high=10.1, volume=300_000.0, value_traded_egp=3_000_000.0),
    ]
    after = [
        _make_quote(symbol="TMGH", price=10.2, open=10.0, high=10.22, volume=550_000.0, value_traded_egp=27_000_000.0),
        _make_quote(symbol="ETEL", price=10.2, open=10.0, high=10.22, volume=600_000.0, value_traded_egp=40_500_000.0),
        _make_quote(symbol="ADIB", price=10.2, open=10.0, high=10.22, volume=600_000.0, value_traded_egp=18_900_000.0),
    ]
    tracker.update(before, t0)
    tracker.update(after, t1)

    with caplog.at_level(logging.DEBUG, logger="scanner.filters"):
        ranked = filter_stage1_candidates(after, cfg, tracker, turnover_cache, orh_tracker, t1)

    assert [q.symbol for q, _, _, _ in ranked] == ["ETEL", "TMGH"]
    assert "Rejected ADIB" in caplog.text
    assert "1.40x" in caplog.text
