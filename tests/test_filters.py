"""Offline unit tests for Stage-1 two-step active/anti-hype filter, slow-grind fallback, and Stage-2 confirmation."""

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


def _momentum(jump: float = 1.2, ratio: float | None = 2.0) -> MomentumSignal:
    return MomentumSignal(
        window_minutes=10.0,
        price_then=84.0,
        price_now=85.0,
        jump_pct=jump,
        window_volume=200_000.0,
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
        market_cap_egp=10_000_000_000.0,
        turnover_to_mcap_pct=round((current / 10_000_000_000.0) * 100.0, 4),
    )


def test_active_1_0x_gate_passes_afternoon_breakout_as_moderate_tier() -> None:
    """1.0x active gate passes afternoon breakouts with 2.0x live volume surge and tags 'moderate'."""
    cfg = FilterConfig()
    ok, reason, tags = passes_stage1(
        _make_quote(),
        cfg,
        momentum=_momentum(jump=1.3, ratio=2.0),
        turnover=_turnover(current=2_000_000.0, ratio=1.15),
        orh=84.8,
    )
    assert ok is True, reason
    assert tags is not None
    assert tags.trigger_type == "live_momentum_spike"
    assert tags.cumulative_tier == "moderate"
    assert tags.momentum_regime == "normal_breakout"

    # Below 1.0x active gate -> rejected
    ok_low, _, tags_low = passes_stage1(
        _make_quote(),
        cfg,
        momentum=_momentum(jump=1.3, ratio=2.2),
        turnover=_turnover(current=2_000_000.0, ratio=0.95),
        orh=84.8,
    )
    assert ok_low is False and tags_low is None


def test_cumulative_tier_classification_moderate_vs_strong() -> None:
    cfg = FilterConfig()
    _, _, tags_mod = passes_stage1(
        _make_quote(), cfg, _momentum(jump=1.5, ratio=2.2), _turnover(ratio=1.79), orh=84.0
    )
    assert tags_mod is not None and tags_mod.cumulative_tier == "moderate"

    _, _, tags_strong = passes_stage1(
        _make_quote(), cfg, _momentum(jump=1.5, ratio=2.2), _turnover(ratio=1.80), orh=84.0
    )
    assert tags_strong is not None and tags_strong.cumulative_tier == "strong"


def test_conditional_anti_hype_guard_rejects_thin_and_allows_strong() -> None:
    """Jump > 3.5% rejected as thin_volume_hype_spike when < 1.8x, allowed as high_momentum_breakout when >= 1.8x."""
    cfg = FilterConfig()

    # > 3.5% jump with moderate 1.4x liquidity -> REJECTED with exact reason
    ok_thin, reason_thin, tags_thin = passes_stage1(
        _make_quote(change_pct=4.5),
        cfg,
        momentum=_momentum(jump=3.8, ratio=2.6),
        turnover=_turnover(current=3_000_000.0, ratio=1.4),
        orh=84.0,
    )
    assert ok_thin is False
    assert reason_thin == "thin_volume_hype_spike"
    assert tags_thin is None

    # > 3.5% jump with missing baseline (None) -> conservatively REJECTED as thin_volume_hype_spike
    ok_none, reason_none, _ = passes_stage1(
        _make_quote(change_pct=4.5),
        cfg,
        momentum=_momentum(jump=3.8, ratio=2.6),
        turnover=_turnover(current=3_000_000.0, ratio=None),
        orh=84.0,
    )
    assert ok_none is False
    assert reason_none == "thin_volume_hype_spike"

    # > 3.5% jump with strong >= 1.8x liquidity -> ALLOWED & tagged high_momentum_breakout
    ok_strong, reason_strong, tags_strong = passes_stage1(
        _make_quote(change_pct=4.5),
        cfg,
        momentum=_momentum(jump=3.8, ratio=2.6),
        turnover=_turnover(current=8_000_000.0, ratio=2.1),
        orh=84.0,
    )
    assert ok_strong is True, reason_strong
    assert tags_strong is not None
    assert tags_strong.trigger_type == "live_momentum_spike"
    assert tags_strong.cumulative_tier == "strong"
    assert tags_strong.momentum_regime == "high_momentum_breakout"


def test_slow_grind_accumulation_fallback_branch() -> None:
    """When short-window spike fails, strong >=1.8x turnover + daily change [1.5%, 7.0%] passes as slow_grind_accumulation."""
    cfg = FilterConfig()

    # Jump < 1.0% (0.4%) and window volume < 2.0x (1.2x), but strong 2.1x cumulative turnover & +2.2% daily change -> PASS
    ok, reason, tags = passes_stage1(
        _make_quote(change_pct=2.2),
        cfg,
        momentum=_momentum(jump=0.4, ratio=1.2),
        turnover=_turnover(current=10_000_000.0, ratio=2.1),
        orh=84.0,
    )
    assert ok is True, reason
    assert tags is not None
    assert tags.trigger_type == "slow_grind_accumulation"
    assert tags.cumulative_tier == "strong"
    assert tags.momentum_regime == "normal_breakout"

    # Fails fallback if daily change < 1.5% (1.4%)
    ok_low_chg, _, _ = passes_stage1(
        _make_quote(change_pct=1.4),
        cfg,
        momentum=_momentum(jump=0.4, ratio=1.2),
        turnover=_turnover(current=10_000_000.0, ratio=2.1),
        orh=84.0,
    )
    assert ok_low_chg is False

    # Fails fallback if relative_turnover_ratio < 1.8x (1.7x)
    ok_low_pace, _, _ = passes_stage1(
        _make_quote(change_pct=2.2),
        cfg,
        momentum=_momentum(jump=0.4, ratio=1.2),
        turnover=_turnover(current=10_000_000.0, ratio=1.7),
        orh=84.0,
    )
    assert ok_low_pace is False

    # Fails fallback if a base guard fails (e.g., pullback > 0.5% from high)
    ok_bad_high, _, _ = passes_stage1(
        _make_quote(price=99.0, open=97.0, high=100.0, change_pct=2.2),
        cfg,
        momentum=_momentum(jump=0.4, ratio=1.2),
        turnover=_turnover(current=10_000_000.0, ratio=2.5),
        orh=98.0,
    )
    assert ok_bad_high is False


def test_gap_up_opening_range_and_floor_guards() -> None:
    cfg = FilterConfig()
    m = _momentum()
    t = _turnover()

    assert passes_stage1(_make_quote(price=83.5, open=83.5), cfg, m, t, orh=83.0)[0] is False
    assert passes_stage1(_make_quote(price=85.0), cfg, m, t, orh=85.1)[0] is False
    assert passes_stage1(_make_quote(price=99.5, open=98.0, high=100.0), cfg, m, t, orh=99.0)[0] is True
    assert passes_stage1(_make_quote(price=99.4, open=98.0, high=100.0), cfg, m, t, orh=99.0)[0] is False
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=499_999.0, ratio=5.0), orh=84.0)[0] is False
    # Missing baseline falls back to 500K safety floor for normal jump <= 3.5%
    assert passes_stage1(_make_quote(), cfg, m, _turnover(current=600_000.0, ratio=None), orh=84.0)[0] is True


def test_stage2_intraday_context_uses_5m_15m_rsi_and_session_vwap() -> None:
    cfg = FilterConfig()
    q = _make_quote(price=85.0)

    assert passes_intraday_context(q, IntradayContext("TMGH", 64.0, 60.0, 84.0), cfg)[0] is True
    assert passes_intraday_context(q, IntradayContext("TMGH", 64.0, 60.0, 85.0), cfg)[0] is False
    assert passes_intraday_context(q, IntradayContext("TMGH", 65.0, 75.0, 84.0), cfg)[0] is False
    assert passes_intraday_context(q, IntradayContext("TMGH", 62.0, None, 84.0), cfg)[0] is True


def test_stage1_ranking_and_debug_anti_hype_logging(caplog: pytest.LogCaptureFixture) -> None:
    cfg = FilterConfig(universe=frozenset({"TMGH", "ETEL", "ADIB"}))
    tracker = MomentumTracker()
    turnover_cache = TurnoverBaselineCache()
    orh_tracker = OpeningRangeTracker()

    premarket = datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ)
    turnover_cache.refresh_from_snapshots(
        [
            BaselineSnapshot("TMGH", "TMGH", "EGX", 10.0, 10.0, 2_700_000.0, 10_000_000_000.0),
            BaselineSnapshot("ETEL", "ETEL", "EGX", 10.0, 10.0, 2_700_000.0, 20_000_000_000.0),
            BaselineSnapshot("ADIB", "ADIB", "EGX", 10.0, 10.0, 2_700_000.0, 15_000_000_000.0),
        ],
        premarket,
    )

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
        # TMGH: 16.2M / 13.5M = 1.2x (moderate active spike) -> PASS
        _make_quote(symbol="TMGH", price=10.2, open=10.0, high=10.22, change_pct=2.0, volume=550_000.0, value_traded_egp=16_200_000.0),
        # ETEL: 40.5M / 13.5M = 3.0x (strong slow grind, jump=0.5% < 1.0%) -> PASS (ranked first)
        _make_quote(symbol="ETEL", price=10.1, open=10.0, high=10.12, change_pct=2.0, volume=400_000.0, value_traded_egp=40_500_000.0),
        # ADIB: 18.9M / 13.5M = 1.4x (<1.8x) with +4.5% jump (>3.5%) -> REJECTED thin_volume_hype_spike
        _make_quote(symbol="ADIB", price=10.5, open=10.0, high=10.52, change_pct=5.0, volume=600_000.0, value_traded_egp=18_900_000.0),
    ]
    tracker.update(before, t0)
    tracker.update(after, t1)

    with caplog.at_level(logging.DEBUG, logger="scanner.filters"):
        ranked = filter_stage1_candidates(after, cfg, tracker, turnover_cache, orh_tracker, t1)

    assert [c.quote.symbol for c in ranked] == ["ETEL", "TMGH"]
    assert ranked[0].tags.trigger_type == "slow_grind_accumulation"
    assert ranked[1].tags.trigger_type == "live_momentum_spike"
    assert ranked[1].tags.cumulative_tier == "moderate"
    assert "Rejected ADIB" in caplog.text
    assert "thin_volume_hype_spike" in caplog.text
