"""Offline unit tests for Gemini AI analyzer, market context payload, and Risk/Reward validation."""

from datetime import datetime
from types import SimpleNamespace

from scanner.ai_analyzer import (
    GeminiAnalyzer,
    TradeDecision,
    build_public_metrics_payload,
    build_system_prompt,
)
from scanner.data_fetcher import IntradayContext
from scanner.filters import Stage1Tags
from scanner.live_feed import LiveQuote, MarketContext
from scanner.market_hours import CAIRO_TZ
from scanner.momentum import MomentumSignal
from scanner.turnover import TurnoverMetrics


def _sample_quote() -> LiveQuote:
    return LiveQuote(
        symbol="TMGH",
        name="Talaat Moustafa Group Holding",
        price=85.0,
        open=82.5,
        high=85.3,
        low=82.0,
        change_pct=3.2,
        volume=500_000.0,
        value_traded_egp=42_500_000.0,
    )


class _MockModels:
    def __init__(self, decision: TradeDecision | None = None, exc: Exception | None = None) -> None:
        self._decision = decision
        self._exc = exc
        self.last_call: dict[str, object] | None = None

    def generate_content(self, **kwargs: object) -> object:
        self.last_call = kwargs
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(parsed=self._decision, text=None)


class _MockClient:
    def __init__(self, models: _MockModels) -> None:
        self.models = models


def test_public_metrics_payload_includes_intraday_and_market_context() -> None:
    dt = datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ)
    momentum = MomentumSignal(
        window_minutes=8.0,
        price_then=84.0,
        price_now=85.0,
        jump_pct=1.19,
        window_volume=240_000.0,
        expected_window_volume=100_000.0,
        volume_ratio=2.4,
    )
    turnover = TurnoverMetrics(
        current_turnover_egp=4_200_000.0,
        avg_daily_turnover_egp=10_000_000.0,
        expected_turnover_egp=1_750_000.0,
        relative_turnover_ratio=2.4,
        elapsed_minutes=47.25,
        elapsed_ratio=0.175,
        market_cap_egp=2_000_000_000.0,
        turnover_to_mcap_pct=0.21,
    )
    intraday = IntradayContext("TMGH", rsi_5m=65.2, rsi_15m=61.4, session_vwap=83.0)
    market = MarketContext(egx30_change_pct=1.45, egx33_change_pct=1.12)
    tags = Stage1Tags(
        trigger_type="live_momentum_spike",
        cumulative_tier="strong",
        momentum_regime="high_momentum_breakout",
    )

    payload = build_public_metrics_payload(
        _sample_quote(),
        dt,
        momentum=momentum,
        turnover=turnover,
        intraday_context=intraday,
        market_context=market,
        opening_range_high=84.5,
        stage1_tags=tags,
    )

    assert payload["symbol"] == "TMGH"
    assert payload["index"] == "EGX33 Shariah"
    assert payload["live_price"] == 85.0
    assert payload["opening_range_high"] == 84.5
    assert payload["session_vwap"] == 83.0
    assert payload["distance_above_vwap_pct"] == 2.41
    assert payload["rsi_5m"] == 65.2
    assert payload["rsi_15m"] == 61.4
    assert payload["egx30_change_pct"] == 1.45
    assert payload["egx33_change_pct"] == 1.12
    assert payload["trigger_type"] == "live_momentum_spike"
    assert payload["cumulative_tier"] == "strong"
    assert payload["momentum_regime"] == "high_momentum_breakout"
    assert payload["current_turnover_egp"] == 4_200_000.0
    assert payload["expected_turnover_egp"] == 1_750_000.0
    assert payload["relative_turnover_ratio"] == 2.4
    assert payload["market_cap_egp"] == 2_000_000_000.0
    assert payload["turnover_to_mcap_pct"] == 0.21
    assert "api_key" not in payload


def test_system_prompt_enforces_min_target_market_context_and_cutoffs() -> None:
    prompt = build_system_prompt(1.5)
    assert "+1.5%" in prompt
    assert "+2.0%" in prompt
    assert "+2.5%" in prompt
    assert "+4.0%" in prompt
    assert "cumulative_tier" in prompt
    assert "high_momentum_breakout" in prompt
    assert "slow_grind_accumulation" in prompt
    assert "live_price" in prompt
    assert "egx30_change_pct" in prompt
    assert "13:45" in prompt
    assert "14:10" in prompt


def test_valid_buy_passes_rr_check() -> None:
    dt = datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ)
    buy_signal = TradeDecision(
        decision="BUY",
        entry=85.0,
        stop_loss=83.0,
        target=90.0,
        reason_ar="اختراق واضح أعلى متوسط السعر المرجح مع سيولة قوية.",
    )
    analyzer = GeminiAnalyzer(
        api_key="dummy",
        client=_MockClient(_MockModels(decision=buy_signal)),
    )
    result = analyzer.analyze(_sample_quote(), dt)
    assert result is not None
    assert result.decision == "BUY"
    assert result.target == 90.0


def test_invalid_rr_or_low_target_downgraded_to_ignore() -> None:
    dt = datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ)

    poor_rr = TradeDecision(decision="BUY", entry=85.0, stop_loss=84.0, target=86.5, reason_ar="ضعيف")
    res_poor = GeminiAnalyzer("dummy", client=_MockClient(_MockModels(decision=poor_rr))).analyze(_sample_quote(), dt)
    assert res_poor is not None and res_poor.decision == "IGNORE"

    low_target = TradeDecision(decision="BUY", entry=85.0, stop_loss=84.6, target=86.0, reason_ar="صغير")
    res_low = GeminiAnalyzer("dummy", client=_MockClient(_MockModels(decision=low_target))).analyze(_sample_quote(), dt)
    assert res_low is not None and res_low.decision == "IGNORE"
    assert "ثاندر" in res_low.reason_ar


def test_client_exception_handled_cleanly() -> None:
    dt = datetime(2026, 12, 17, 11, 30, tzinfo=CAIRO_TZ)
    analyzer = GeminiAnalyzer(
        api_key="dummy",
        client=_MockClient(_MockModels(exc=RuntimeError("quota error"))),
    )
    assert analyzer.analyze(_sample_quote(), dt) is None
