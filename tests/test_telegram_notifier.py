"""Offline unit tests for send-only Arabic Telegram BUY, Trailing Stop, and EXIT alerts."""

import logging
from datetime import datetime
from unittest.mock import MagicMock, patch

from scanner.ai_analyzer import TradeDecision
from scanner.data_fetcher import IntradayContext
from scanner.filters import Stage1Tags
from scanner.live_feed import LiveQuote, MarketContext
from scanner.market_hours import CAIRO_TZ
from scanner.momentum import MomentumSignal
from scanner.telegram_notifier import (
    TelegramNotifier,
    format_buy_alert_ar,
    format_exit_alert_ar,
    format_trailing_stop_alert_ar,
)
from scanner.trade_tracker import ActiveAlert, AlertEvent
from scanner.turnover import TurnoverMetrics


def _sample_quote() -> LiveQuote:
    return LiveQuote(
        symbol="TMGH",
        name="TMGH & <Egypt>",
        price=85.0,
        open=82.5,
        high=85.3,
        low=82.0,
        change_pct=3.2,
        volume=500_000.0,
        value_traded_egp=42_500_000.0,
    )


def _sample_decision() -> TradeDecision:
    return TradeDecision(
        decision="BUY",
        entry=85.0,
        stop_loss=83.0,
        target=89.0,
        reason_ar="سيولة شرائية واضحة أعلى VWAP <مؤكد>.",
    )


def test_format_buy_alert_ar_escapes_html_and_shows_tier_regime_and_indices() -> None:
    dt = datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ)
    momentum = MomentumSignal(8.0, 84.0, 85.0, 3.8, 250_000.0, 100_000.0, 2.5)
    turnover = TurnoverMetrics(
        4_200_000.0, 10_000_000.0, 1_750_000.0, 2.4, 90.0, 90.0 / 270.0, 2_000_000_000.0, 0.21
    )
    intraday = IntradayContext("TMGH", rsi_5m=64.0, rsi_15m=60.5, session_vwap=83.5)
    market = MarketContext(egx30_change_pct=1.85, egx33_change_pct=1.40)
    strong_hype_tags = Stage1Tags("live_momentum_spike", "strong", "high_momentum_breakout")

    msg = format_buy_alert_ar(
        _sample_quote(),
        _sample_decision(),
        dt,
        momentum=momentum,
        turnover=turnover,
        intraday_context=intraday,
        market_context=market,
        stage1_tags=strong_hype_tags,
    )

    assert "TMGH &amp; &lt;Egypt&gt;" in msg
    assert "&lt;مؤكد&gt;" in msg
    assert "EGX33 شريعة" in msg
    assert "سيولة تراكمية قوية" in msg
    assert "High Momentum Breakout" in msg
    assert "4.2M EGP" in msg
    assert "2.4x pace" in msg
    assert "0.21%" in msg
    assert "5m: 64.0 | 15m: 60.5" in msg
    assert "EGX30 (<b>+1.85%</b>)" in msg
    assert "1 : 2.00" in msg

    # Moderate tier + slow grind badges
    mod_msg = format_buy_alert_ar(
        _sample_quote(),
        _sample_decision(),
        dt,
        stage1_tags=Stage1Tags("live_momentum_spike", "moderate", "normal_breakout"),
    )
    assert "سيولة متوسطة" in mod_msg
    assert "High Momentum Breakout" not in mod_msg

    grind_msg = format_buy_alert_ar(
        _sample_quote(),
        _sample_decision(),
        dt,
        stage1_tags=Stage1Tags("slow_grind_accumulation", "strong", "normal_breakout"),
    )
    assert "Slow Grind Accumulation" in grind_msg


def test_format_trailing_stop_and_exit_alerts() -> None:
    dt = datetime(2026, 12, 17, 12, 10, tzinfo=CAIRO_TZ)
    alert = ActiveAlert("TMGH", "TMGH", 100.0, 100.5, 99.0, 102.5, dt, trailing_stop_activated=True)

    trail_ev = AlertEvent("TRAILING_STOP", alert, 101.6, "TRAILING_BREAKEVEN", 1.6, 1.1)
    trail_msg = format_trailing_stop_alert_ar(trail_ev, dt)
    assert "Trailing Stop" in trail_msg
    assert "100.50 EGP" in trail_msg

    exit_ev = AlertEvent("EXIT", alert, 102.5, "TARGET_HIT", 2.5, 2.0)
    exit_msg = format_exit_alert_ar(exit_ev, dt)
    assert "EXIT" in exit_msg
    assert "تحقيق الهدف" in exit_msg
    assert "+2.00%" in exit_msg


def test_send_message_posts_to_single_chat_id_and_redacts_token(caplog: object) -> None:
    notifier = TelegramNotifier(bot_token="12345:SECRET_TOKEN", chat_id="999888777")
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.json.return_value = {"ok": True}

    with patch("scanner.telegram_notifier.requests.post", return_value=mock_resp) as mock_post:
        ok = notifier.send_buy_alert(
            _sample_quote(),
            _sample_decision(),
            datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ),
            dry_run=False,
        )
    assert ok is True
    assert mock_post.call_args.kwargs["json"]["chat_id"] == "999888777"

    with patch("scanner.telegram_notifier.requests.post") as mock_dry:
        assert notifier.send_message("test", dry_run=True) is True
        mock_dry.assert_not_called()

    secret = "987654:SUPER_SECRET_BOT_TOKEN"
    n2 = TelegramNotifier(bot_token=secret, chat_id="123")
    with patch("scanner.telegram_notifier.requests.post", side_effect=RuntimeError(f"err {secret}")):
        with caplog.at_level(logging.ERROR):  # type: ignore[attr-defined]
            assert n2.send_message("hello", dry_run=False) is False
    assert secret not in caplog.text  # type: ignore[attr-defined]
    assert "<REDACTED>" in caplog.text  # type: ignore[attr-defined]
