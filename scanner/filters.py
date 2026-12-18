"""Stage-1 live pre-filter & Stage-2 on-demand intraday confirmation for EGX33 Shariah.

Stage 1 (runs purely on live Mubasher quotes — zero TradingView calls):
- EGX33 universe membership
- Dynamic Time-Adjusted Relative Turnover:
    a) relative_turnover_ratio >= MIN_RELATIVE_TURNOVER (1.8x pace; skipped if baseline missing)
    b) current_turnover >= MIN_TURNOVER_FLOOR_EGP (500,000 EGP safety floor)
- Short-window momentum trigger:
    price jump >= +1.0% in 5-10 min AND window volume >= 2.0x normal pace
- Gap-Up & Opening Range guards:
    live_price > open_price, live_price >= ORH (when recorded during 10:00-10:20),
    and live_price within 0.5% of the current intraday high
- Daily change % in [+1.0%, +7.0%]

Stage 2 On-Demand Confirmation (runs ONLY for Stage-1 winners after fetching TV 5m/15m context):
- live_price > session_vwap
- Intraday RSI (15m preferred, fallback 5m; NOT 1D) in [50, 72]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from scanner.config import (
    MAX_DISTANCE_FROM_HIGH_PCT,
    MIN_RELATIVE_TURNOVER,
    MIN_TURNOVER_FLOOR_EGP,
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
    min_turnover_floor_egp: float = MIN_TURNOVER_FLOOR_EGP
    max_distance_from_high_pct: float = MAX_DISTANCE_FROM_HIGH_PCT
    min_jump_pct: float = 1.0
    min_window_volume_ratio: float = 2.0
    min_change_pct: float = 1.0
    max_change_pct: float = 7.0
    min_rsi: float = 50.0
    max_rsi: float = 72.0
    min_volume: float = 0.0
    universe: frozenset[str] | None = None


def passes_stage1(
    quote: LiveQuote,
    cfg: FilterConfig,
    momentum: MomentumSignal | None = None,
    turnover: TurnoverMetrics | None = None,
    orh: float | None = None,
) -> tuple[bool, str]:
    """Evaluate all Stage-1 live-feed rules (turnover, momentum, ORH & gap-up guards).

    Algorithm (fail-fast pipeline using live quotes only):
    1. Universe gate: reject if `cfg.universe` is non-empty and `quote.symbol` is absent.
    2. Live price & volume integrity: reject if `price`, `open`, `high`, `change_pct`, or
       `volume` is `None`, or `price <= 0` / `open <= 0` / `high <= 0`, or optional
       `cfg.min_volume > 0` is violated.
    3. Dynamic Time-Adjusted Relative Turnover:
       a) Reject if `turnover is None`.
       b) Always enforce `current_turnover_egp >= cfg.min_turnover_floor_egp` (500K EGP).
       c) When `relative_turnover_ratio` is present, enforce `>= cfg.min_relative_turnover`
          (1.8x). When `None` (missing/zero baseline), skip and rely on the floor only.
    4. Gap-Up & Opening Range Guards:
       a) Require `quote.price > quote.open` (rejecting gap-up fades trading below open).
       b) If `orh` (10:00-10:20 AM Opening Range High) was recorded, require `quote.price >= orh`.
       c) Require `quote.distance_from_high_pct <= cfg.max_distance_from_high_pct` (0.5%)
          so price is breaking near intraday highs rather than fading off the top.
    5. Daily change band: require `cfg.min_change_pct <= quote.change_pct <= cfg.max_change_pct`.
    6. Short-window momentum trigger: reject if `momentum is None` (warming up),
       `momentum.jump_pct < cfg.min_jump_pct` (+1.0%), `momentum.volume_ratio is None`,
       or `momentum.volume_ratio < cfg.min_window_volume_ratio` (2.0x).
    7. Return `(True, "OK")` if every Stage-1 check passes, else `(False, reason)`.
    """
    if cfg.universe and quote.symbol.upper() not in cfg.universe:
        return False, "not in EGX33 universe"

    if (
        quote.price is None
        or quote.open is None
        or quote.high is None
        or quote.change_pct is None
        or quote.volume is None
    ):
        return False, "missing required live quote data"

    if quote.price <= 0 or quote.open <= 0 or quote.high <= 0:
        return False, "non-positive live price, open, or high"

    if cfg.min_volume > 0 and quote.volume < cfg.min_volume:
        return False, f"low volume ({quote.volume:,.0f})"

    # ---- Dynamic Time-Adjusted Relative Turnover ----
    if turnover is None:
        return False, "missing turnover data"

    if turnover.current_turnover_egp < cfg.min_turnover_floor_egp:
        pace_str = (
            f"{turnover.relative_turnover_ratio:.2f}x"
            if turnover.relative_turnover_ratio is not None
            else "n/a"
        )
        return (
            False,
            f"turnover {turnover.current_turnover_egp:,.0f} EGP < {cfg.min_turnover_floor_egp:,.0f} EGP floor (pace={pace_str})",
        )

    if (
        turnover.relative_turnover_ratio is not None
        and turnover.relative_turnover_ratio < cfg.min_relative_turnover
    ):
        return (
            False,
            f"relative turnover {turnover.relative_turnover_ratio:.2f}x < {cfg.min_relative_turnover:.2f}x pace "
            f"(turnover={turnover.current_turnover_egp:,.0f} EGP)",
        )

    # ---- Gap-Up & Opening Range Guards ----
    if quote.price <= quote.open:
        return False, f"live_price {quote.price:.2f} <= open {quote.open:.2f}"

    if orh is not None and quote.price < orh:
        return False, f"live_price {quote.price:.2f} < ORH {orh:.2f}"

    dist_from_high = quote.distance_from_high_pct
    if dist_from_high is None or dist_from_high > cfg.max_distance_from_high_pct:
        return (
            False,
            f"pullback {dist_from_high}% from high {quote.high:.2f} > {cfg.max_distance_from_high_pct}%",
        )

    if not (cfg.min_change_pct <= quote.change_pct <= cfg.max_change_pct):
        return (
            False,
            f"change {quote.change_pct:.2f}% outside [{cfg.min_change_pct}%, {cfg.max_change_pct}%]",
        )

    # ---- Short-Window Live Momentum Trigger ----
    if momentum is None:
        return False, "insufficient 5-10 min history (warming up)"
    if momentum.jump_pct < cfg.min_jump_pct:
        return (
            False,
            f"{momentum.window_minutes:.0f}m jump {momentum.jump_pct:+.2f}% < +{cfg.min_jump_pct:.2f}%",
        )
    if momentum.volume_ratio is None:
        return False, "no 10d average volume baseline to measure surge"
    if momentum.volume_ratio < cfg.min_window_volume_ratio:
        return (
            False,
            f"window volume {momentum.volume_ratio:.2f}x < {cfg.min_window_volume_ratio:.2f}x normal",
        )

    return True, "OK"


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
) -> list[tuple[LiveQuote, MomentumSignal, TurnoverMetrics, float | None]]:
    """Run Stage-1 live filtering over all quotes, log rejections at DEBUG, and rank winners.

    Algorithm:
    1. For each `quote` in `quotes`:
       a) Look up cached `avg_volume_10d` from `turnover_cache.get_avg_volume_10d(symbol)`
          and evaluate short-window momentum via `tracker.evaluate(quote, now, avg_vol)`.
       b) Evaluate dynamic turnover via `turnover_cache.evaluate(quote, now)`.
       c) Look up today's recorded ORH via `orh_tracker.get_orh(symbol, now)`.
       d) Evaluate all Stage-1 rules via `passes_stage1(quote, cfg, momentum, turnover, orh)`.
       e) Append passing tuples `(quote, momentum, turnover, orh)` to `passing`; for
          rejected stocks, emit a `DEBUG` log line with turnover, pace ratio, and reason.
    2. Sort `passing` descending by `(relative_turnover_ratio, window_volume_ratio, jump_pct)`
       so the strongest live liquidity & momentum breakouts get on-demand context & AI first.
    """
    passing: list[tuple[LiveQuote, MomentumSignal, TurnoverMetrics, float | None]] = []
    for quote in quotes:
        avg_vol = turnover_cache.get_avg_volume_10d(quote.symbol)
        momentum = tracker.evaluate(quote, now, avg_volume_10d=avg_vol)
        turnover = turnover_cache.evaluate(quote, now)
        orh = orh_tracker.get_orh(quote.symbol, now)

        ok, reason = passes_stage1(quote, cfg, momentum=momentum, turnover=turnover, orh=orh)
        if ok and momentum is not None and turnover is not None:
            passing.append((quote, momentum, turnover, orh))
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
        key=lambda item: (
            item[2].relative_turnover_ratio or 0.0,
            item[1].volume_ratio or 0.0,
            item[1].jump_pct,
        ),
        reverse=True,
    )
    return passing
