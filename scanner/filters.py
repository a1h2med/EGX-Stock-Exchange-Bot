"""Stage-1 live pre-filter (Two-Step Active/Anti-Hype + Slow-Grind Fallback) & Stage-2 confirmation.

Stage 1 (runs purely on live Mubasher quotes + cached baselines — zero TradingView calls):
- Base Guards (required by all branches):
    EGX33 universe, current_turnover >= 500,000 EGP, live_price > open_price,
    live_price >= ORH (when recorded), distance_from_high_pct <= 0.5%, change_pct <= +7.0%.
- Primary Branch ("live_momentum_spike"):
    Step A (Active Gate): relative_turnover_ratio >= 1.0x (when baseline cached),
      change_pct >= +1.0%, 5-10m jump_pct >= +1.0%, and window_volume_ratio >= 2.0x.
    Step B (Conditional Anti-Hype Guard):
      - If jump_pct > 3.5% AND relative_turnover_ratio < 1.8x (or missing): REJECT with
        reason "thin_volume_hype_spike".
      - If jump_pct > 3.5% AND relative_turnover_ratio >= 1.8x: ALLOW tagged
        momentum_regime="high_momentum_breakout".
      - Otherwise: ALLOW tagged momentum_regime="normal_breakout".
    Cumulative Liquidity Tier: "strong" if relative_turnover_ratio >= 1.8x else "moderate".
- Fallback Branch ("slow_grind_accumulation"):
    Evaluated when base guards pass but the short-window spike fails (jump_pct < 1.0% or
    window_volume_ratio < 2.0x or momentum still warming up):
      Requires relative_turnover_ratio >= 1.8x AND daily change_pct in [+1.5%, +7.0%].
      Tagged trigger_type="slow_grind_accumulation" and cumulative_tier="strong".

Stage 2 On-Demand Confirmation (runs ONLY for Stage-1 winners after fetching TV 5m/15m context):
- live_price > session_vwap
- Intraday RSI (15m preferred, fallback 5m; NOT 1D) in [50, 72]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from scanner.config import (
    ANTI_HYPE_JUMP_PCT,
    MAX_DISTANCE_FROM_HIGH_PCT,
    MIN_RELATIVE_TURNOVER,
    MIN_TURNOVER_FLOOR_EGP,
    MIN_WINDOW_VOLUME_RATIO,
    SLOW_GRIND_MIN_CHANGE_PCT,
    STRONG_RELATIVE_TURNOVER,
)
from scanner.data_fetcher import IntradayContext
from scanner.live_feed import LiveQuote
from scanner.momentum import MomentumSignal, MomentumTracker
from scanner.opening_range import OpeningRangeTracker
from scanner.turnover import TurnoverBaselineCache, TurnoverMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for Stage-1 live filtering and Stage-2 intraday confirmation."""

    min_relative_turnover: float = MIN_RELATIVE_TURNOVER
    strong_relative_turnover: float = STRONG_RELATIVE_TURNOVER
    min_turnover_floor_egp: float = MIN_TURNOVER_FLOOR_EGP
    max_distance_from_high_pct: float = MAX_DISTANCE_FROM_HIGH_PCT
    min_jump_pct: float = 1.0
    anti_hype_jump_pct: float = ANTI_HYPE_JUMP_PCT
    min_window_volume_ratio: float = MIN_WINDOW_VOLUME_RATIO
    min_change_pct: float = 1.0
    slow_grind_min_change_pct: float = SLOW_GRIND_MIN_CHANGE_PCT
    max_change_pct: float = 7.0
    min_rsi: float = 50.0
    max_rsi: float = 72.0
    min_volume: float = 0.0
    universe: frozenset[str] | None = None


@dataclass(frozen=True)
class Stage1Tags:
    """Classification metadata produced when a stock passes Stage-1."""

    trigger_type: Literal["live_momentum_spike", "slow_grind_accumulation"]
    cumulative_tier: Literal["strong", "moderate"]
    momentum_regime: Literal["high_momentum_breakout", "normal_breakout"]


@dataclass(frozen=True)
class Stage1Candidate:
    """Bundled Stage-1 winner ready for on-demand Stage-2 confirmation and Gemini."""

    quote: LiveQuote
    momentum: MomentumSignal | None
    turnover: TurnoverMetrics
    orh: float | None
    tags: Stage1Tags


def passes_stage1(
    quote: LiveQuote,
    cfg: FilterConfig,
    momentum: MomentumSignal | None = None,
    turnover: TurnoverMetrics | None = None,
    orh: float | None = None,
) -> tuple[bool, str, Stage1Tags | None]:
    """Evaluate Stage-1 base guards, primary momentum/anti-hype branch, and slow-grind fallback.

    Algorithm:
    1. Base Guards (fail-fast for both branches):
       a) Enforce optional `cfg.universe`, non-null positive `price`/`open`/`high`,
          non-null `change_pct`/`volume`, and optional `cfg.min_volume`.
       b) Enforce `turnover is not None` and `turnover.current_turnover_egp >= 500,000 EGP`.
       c) Enforce Gap-Up & Opening Range guards: `price > open`, `price >= orh` (when
          recorded), `distance_from_high_pct <= 0.5%`, and `change_pct <= 7.0%`.
    2. Inspect whether the short-window live momentum spike condition is met:
       `momentum is not None`, `jump_pct >= cfg.min_jump_pct (1.0%)`,
       `volume_ratio is not None`, and `volume_ratio >= cfg.min_window_volume_ratio (2.0x)`.
    3. Primary Branch (`live_momentum_spike`) — when spike is met:
       a) Enforce daily `change_pct >= cfg.min_change_pct (1.0%)` and active turnover gate
          `relative_turnover_ratio >= cfg.min_relative_turnover (1.0x)` (skipped when
          baseline is missing, falling back to the 500K floor only).
       b) Conditional Anti-Hype Guard: if `jump_pct > cfg.anti_hype_jump_pct (3.5%)`:
          - Reject with exact reason `"thin_volume_hype_spike"` when
            `relative_turnover_ratio is None` or `< cfg.strong_relative_turnover (1.8x)`.
          - Otherwise allow with `momentum_regime = "high_momentum_breakout"`.
       c) Otherwise set `momentum_regime = "normal_breakout"`.
       d) Set `cumulative_tier = "strong"` if `relative_turnover_ratio >= 1.8x` else `"moderate"`.
       e) Return `(True, "OK", Stage1Tags("live_momentum_spike", cumulative_tier, momentum_regime))`.
    4. Fallback Branch (`slow_grind_accumulation`) — when short-window spike is NOT met:
       a) Check `relative_turnover_ratio is not None and relative_turnover_ratio >= 1.8x`
          AND `cfg.slow_grind_min_change_pct (1.5%) <= change_pct <= cfg.max_change_pct (7.0%)`.
       b) If met, classify `momentum_regime` (`"high_momentum_breakout"` if a `>3.5%`
          jump occurred with strong cumulative turnover, else `"normal_breakout"`) and
          return `(True, "OK", Stage1Tags("slow_grind_accumulation", "strong", momentum_regime))`.
       c) Otherwise return `(False, descriptive_reason, None)`.
    """
    if cfg.universe and quote.symbol.upper() not in cfg.universe:
        return False, "not in EGX33 universe", None

    if (
        quote.price is None
        or quote.open is None
        or quote.high is None
        or quote.change_pct is None
        or quote.volume is None
    ):
        return False, "missing required live quote data", None

    if quote.price <= 0 or quote.open <= 0 or quote.high <= 0:
        return False, "non-positive live price, open, or high", None

    if cfg.min_volume > 0 and quote.volume < cfg.min_volume:
        return False, f"low volume ({quote.volume:,.0f})", None

    # ---- Absolute Turnover Safety Floor (Required by All Branches) ----
    if turnover is None:
        return False, "missing turnover data", None

    ratio = turnover.relative_turnover_ratio
    if turnover.current_turnover_egp < cfg.min_turnover_floor_egp:
        pace_str = f"{ratio:.2f}x" if ratio is not None else "n/a"
        return (
            False,
            f"turnover {turnover.current_turnover_egp:,.0f} EGP < {cfg.min_turnover_floor_egp:,.0f} EGP floor (pace={pace_str})",
            None,
        )

    # ---- Gap-Up, Opening Range & Intraday High Proximity Base Guards ----
    if quote.price <= quote.open:
        return False, f"live_price {quote.price:.2f} <= open {quote.open:.2f}", None

    if orh is not None and quote.price < orh:
        return False, f"live_price {quote.price:.2f} < ORH {orh:.2f}", None

    dist_from_high = quote.distance_from_high_pct
    if dist_from_high is None or dist_from_high > cfg.max_distance_from_high_pct:
        return (
            False,
            f"pullback {dist_from_high}% from high {quote.high:.2f} > {cfg.max_distance_from_high_pct}%",
            None,
        )

    if quote.change_pct > cfg.max_change_pct:
        return (
            False,
            f"change {quote.change_pct:.2f}% exceeds +{cfg.max_change_pct}% cap",
            None,
        )

    # ---- Evaluate Short-Window Live Momentum Spike Condition ----
    spike_met = (
        momentum is not None
        and momentum.jump_pct >= cfg.min_jump_pct
        and momentum.volume_ratio is not None
        and momentum.volume_ratio >= cfg.min_window_volume_ratio
    )

    if spike_met and momentum is not None:
        # Step A: Active Gate
        if quote.change_pct < cfg.min_change_pct:
            return (
                False,
                f"change {quote.change_pct:.2f}% < +{cfg.min_change_pct}%",
                None,
            )

        if ratio is not None and ratio < cfg.min_relative_turnover:
            return (
                False,
                f"relative turnover {ratio:.2f}x < {cfg.min_relative_turnover:.2f}x active gate "
                f"(turnover={turnover.current_turnover_egp:,.0f} EGP)",
                None,
            )

        # Step B: Conditional Anti-Hype Guard
        is_strong = ratio is not None and ratio >= cfg.strong_relative_turnover
        if momentum.jump_pct > cfg.anti_hype_jump_pct:
            if not is_strong:
                return False, "thin_volume_hype_spike", None
            regime: Literal["high_momentum_breakout", "normal_breakout"] = "high_momentum_breakout"
        else:
            regime = "normal_breakout"

        tier: Literal["strong", "moderate"] = "strong" if is_strong else "moderate"
        return (
            True,
            "OK",
            Stage1Tags(
                trigger_type="live_momentum_spike",
                cumulative_tier=tier,
                momentum_regime=regime,
            ),
        )

    # ---- Fallback Branch: Slow Grind Accumulation ----
    if (
        ratio is not None
        and ratio >= cfg.strong_relative_turnover
        and cfg.slow_grind_min_change_pct <= quote.change_pct <= cfg.max_change_pct
    ):
        fallback_regime: Literal["high_momentum_breakout", "normal_breakout"] = (
            "high_momentum_breakout"
            if (momentum is not None and momentum.jump_pct > cfg.anti_hype_jump_pct)
            else "normal_breakout"
        )
        return (
            True,
            "OK",
            Stage1Tags(
                trigger_type="slow_grind_accumulation",
                cumulative_tier="strong",
                momentum_regime=fallback_regime,
            ),
        )

    # Build a clear rejection reason explaining why neither primary nor fallback triggered
    if ratio is not None and ratio < cfg.min_relative_turnover:
        return (
            False,
            f"relative turnover {ratio:.2f}x < {cfg.min_relative_turnover:.2f}x active gate "
            f"(turnover={turnover.current_turnover_egp:,.0f} EGP)",
            None,
        )
    if momentum is None:
        return False, "insufficient 5-10 min history (warming up; slow-grind criteria not met)", None
    if momentum.jump_pct < cfg.min_jump_pct:
        return (
            False,
            f"{momentum.window_minutes:.0f}m jump {momentum.jump_pct:+.2f}% < +{cfg.min_jump_pct:.2f}% "
            f"(slow-grind requires pace>={cfg.strong_relative_turnover:.1f}x & chg>={cfg.slow_grind_min_change_pct:.1f}%)",
            None,
        )
    if momentum.volume_ratio is None:
        return False, "no 10d average volume baseline to measure surge", None
    return (
        False,
        f"window volume {momentum.volume_ratio:.2f}x < {cfg.min_window_volume_ratio:.2f}x normal "
        f"(slow-grind requires pace>={cfg.strong_relative_turnover:.1f}x & chg>={cfg.slow_grind_min_change_pct:.1f}%)",
        None,
    )


def passes_intraday_context(
    quote: LiveQuote,
    context: IntradayContext | None,
    cfg: FilterConfig,
) -> tuple[bool, str]:
    """Confirm a Stage-1 winner against on-demand TradingView 5m/15m RSI and session VWAP.

    Algorithm:
    1. Reject if `context` is `None` or `quote.price` is missing / `<= 0`.
    2. Require `context.session_vwap` to be positive and `quote.price > context.session_vwap`.
    3. Select intraday RSI preferring `context.rsi_15m` (15-minute RSI) with fallback to
       `context.rsi_5m` (5-minute RSI) — explicitly never daily 1D RSI.
    4. Require the selected intraday RSI to fall within `[cfg.min_rsi (50), cfg.max_rsi (72)]`.
    5. Return `(True, "OK")` if both VWAP and intraday RSI checks pass, else `(False, reason)`.
    """
    if context is None or quote.price is None or quote.price <= 0:
        return False, "missing on-demand intraday VWAP/RSI context"

    if context.session_vwap is None or context.session_vwap <= 0:
        return False, "missing session VWAP"
    if quote.price <= context.session_vwap:
        return False, f"live_price {quote.price:.2f} <= session VWAP {context.session_vwap:.2f}"

    intraday_rsi = context.rsi_15m if context.rsi_15m is not None else context.rsi_5m
    if intraday_rsi is None:
        return False, "missing 5m/15m intraday RSI"
    if not (cfg.min_rsi <= intraday_rsi <= cfg.max_rsi):
        return (
            False,
            f"intraday RSI {intraday_rsi:.2f} outside [{cfg.min_rsi}, {cfg.max_rsi}]",
        )

    return True, "OK"


def filter_stage1_candidates(
    quotes: list[LiveQuote],
    cfg: FilterConfig,
    tracker: MomentumTracker,
    turnover_cache: TurnoverBaselineCache,
    orh_tracker: OpeningRangeTracker,
    now: datetime,
) -> list[Stage1Candidate]:
    """Run Stage-1 live filtering over all quotes, log rejections at DEBUG, and rank winners.

    Algorithm:
    1. For each `quote` in `quotes`:
       a) Compute short-window momentum via `tracker.evaluate(quote, now, avg_vol)`.
       b) Compute dynamic turnover + market-cap rotation via `turnover_cache.evaluate(quote, now)`.
       c) Look up today's recorded ORH via `orh_tracker.get_orh(symbol, now)`.
       d) Evaluate `passes_stage1(quote, cfg, momentum, turnover, orh)`.
       e) If passed, append a `Stage1Candidate`; if rejected and `DEBUG` logging is enabled,
          log turnover, pace ratio, and exact reason (including `"thin_volume_hype_spike"`).
    2. Sort passing candidates descending by `(relative_turnover_ratio, window_volume_ratio,
       jump_pct)` so strongest cumulative liquidity & breakout setups get Stage-2 priority.
    """
    passing: list[Stage1Candidate] = []
    for quote in quotes:
        avg_vol = turnover_cache.get_avg_volume_10d(quote.symbol)
        momentum = tracker.evaluate(quote, now, avg_volume_10d=avg_vol)
        turnover = turnover_cache.evaluate(quote, now)
        orh = orh_tracker.get_orh(quote.symbol, now)

        ok, reason, tags = passes_stage1(
            quote, cfg, momentum=momentum, turnover=turnover, orh=orh
        )
        if ok and turnover is not None and tags is not None:
            passing.append(
                Stage1Candidate(
                    quote=quote,
                    momentum=momentum,
                    turnover=turnover,
                    orh=orh,
                    tags=tags,
                )
            )
        elif logger.isEnabledFor(logging.DEBUG):
            turnover_str = (
                f"{turnover.current_turnover_egp / 1_000_000:.2f}M EGP"
                if turnover is not None
                else "n/a"
            )
            pace_str = (
                f"{turnover.relative_turnover_ratio:.2f}x"
                if turnover is not None and turnover.relative_turnover_ratio is not None
                else "n/a"
            )
            logger.debug(
                "Rejected %s | turnover=%s | pace=%s | reason=%s",
                quote.symbol,
                turnover_str,
                pace_str,
                reason,
            )

    passing.sort(
        key=lambda c: (
            c.turnover.relative_turnover_ratio or 0.0,
            c.momentum.volume_ratio if c.momentum and c.momentum.volume_ratio is not None else 0.0,
            c.momentum.jump_pct if c.momentum is not None else (c.quote.change_pct or 0.0),
        ),
        reverse=True,
    )
    return passing
