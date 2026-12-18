"""Gemini API structured intraday scalping analyzer (public metrics only)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from scanner.data_fetcher import IntradayContext
from scanner.live_feed import LiveQuote, MarketContext
from scanner.momentum import MomentumSignal
from scanner.turnover import TurnoverMetrics

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_TEMPLATE = """You are a conservative Egyptian Exchange (EGX) T+0 intraday scalper and strict risk manager.
You trade ONLY large/mid-cap EGX33 Shariah Index stocks through Thndr.
You receive ONLY public intraday market metrics in JSON for a single stock that just passed live Stage-1 triggers (5-10 min price jump + volume surge, dynamic turnover pace >= 1.8x, Opening Range High breakout, and price near intraday high) plus on-demand 5m/15m RSI, session VWAP, and EGX30/EGX33 market index context.

Your job is to decide whether the setup offers a clean, disciplined T+0 scalp and return strict JSON matching the schema.

Rules:
1. Analyze live_price relative to session_vwap, opening_range_high, distance_from_high_pct, Low of Day (support), the short-window jump and volume surge, intraday liquidity pace (current_turnover_egp vs expected_turnover_egp and relative_turnover_ratio), 5m/15m RSI headroom (rsi_5m, rsi_15m), broad market sentiment (egx30_change_pct and egx33_change_pct — be extra skeptical of breakouts if both indices are sharply negative), and Cairo session time.
2. T+0 TIME DISCIPLINE: New entries are cut off at 13:45 Cairo and all T+0 positions receive an end-of-session exit reminder at 14:10 Cairo (market closes 14:30). Be progressively more conservative after 13:15 Cairo unless liquidity and momentum clearly support reaching target before 14:10.
3. MINIMUM TARGET (fees): Thndr brokerage + EGX/MCDR round-trip fees are ~0.5%. "target" MUST be at least +{min_target_pct:.1f}% above live_price (target >= live_price * {min_target_multiplier:.3f}). Prefer a target of +2.0% or more when intraday range and momentum allow. If a realistic intraday move of at least +{min_target_pct:.1f}% is not plausible, return "IGNORE".
4. MINIMUM RISK/REWARD: (target - entry) / (entry - stop_loss) >= 2.0. With a +{min_target_pct:.1f}% target this means the stop loss can be at most ~{max_stop_pct:.2f}% below entry; if no logical stop exists that tight, return "IGNORE".
5. For a "BUY" decision:
   - "entry" should be near live_price (realistic limit/market entry).
   - "stop_loss" must be strictly below "entry", placed logically below session_vwap, opening_range_high, or key intraday support.
   - "target" must be strictly above "entry" and satisfy rules 3 and 4.
6. If returning "IGNORE", set entry, stop_loss, and target to 0.0.
7. Write "reason_ar" in clear, concise Arabic (1 to 2 short sentences explaining the technical rationale or why it was ignored)."""


def build_system_prompt(min_target_pct: float = 1.5) -> str:
    """Build the strict Gemini system prompt parameterized by minimum target percentage.

    Algorithm:
    1. Derive `min_target_multiplier = 1.0 + min_target_pct / 100.0` (e.g. `1.015` for 1.5%).
    2. Derive `max_stop_pct = min_target_pct / 2.0` (maximum stop distance that still allows
       a 1:2 Risk/Reward at the minimum target).
    3. Substitute these values into `_SYSTEM_PROMPT_TEMPLATE` and return the formatted string.
    """
    return _SYSTEM_PROMPT_TEMPLATE.format(
        min_target_pct=min_target_pct,
        min_target_multiplier=1.0 + min_target_pct / 100.0,
        max_stop_pct=min_target_pct / 2.0,
    )


SYSTEM_PROMPT = build_system_prompt()


class TradeDecision(BaseModel):
    """Structured trade decision returned by Gemini."""

    decision: Literal["BUY", "IGNORE"]
    entry: float = Field(description="Suggested entry price in EGP (0.0 if IGNORE)")
    stop_loss: float = Field(
        description="Suggested stop loss price in EGP below VWAP/support (0.0 if IGNORE)"
    )
    target: float = Field(
        description="Suggested target price in EGP, at least the minimum % above live_price and >= 1:2 Risk/Reward (0.0 if IGNORE)"
    )
    reason_ar: str = Field(
        description="Concise 1-2 sentence explanation in clear Arabic"
    )


def build_public_metrics_payload(
    quote: LiveQuote,
    cairo_dt: datetime,
    momentum: MomentumSignal | None = None,
    turnover: TurnoverMetrics | None = None,
    intraday_context: IntradayContext | None = None,
    market_context: MarketContext | None = None,
    opening_range_high: float | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable dict containing strictly public market metrics.

    Algorithm:
    1. Assemble base live quote fields (`live_price`, OHLC, `change_pct`, `volume`,
       `distance_from_high_pct`, `opening_range_high`) and `cairo_time`. Never include
       personal, account, or portfolio fields.
    2. Merge on-demand TradingView intraday context (`rsi_5m`, `rsi_15m`, `session_vwap`,
       and derived `distance_above_vwap_pct`) when `intraday_context` is supplied.
    3. Merge broad EGX index context (`egx30_change_pct`, `egx33_change_pct`) when
       `market_context` is supplied.
    4. Merge short-window momentum (`window_minutes`, `window_price_jump_pct`,
       `window_volume`, `window_volume_vs_normal`) and dynamic turnover pace
       (`current_turnover_egp`, `expected_turnover_egp`, `relative_turnover_ratio`).
    """
    session_vwap = intraday_context.session_vwap if intraday_context is not None else None
    dist_above_vwap: float | None = None
    if (
        quote.price is not None
        and session_vwap is not None
        and quote.price > 0
        and session_vwap > 0
    ):
        dist_above_vwap = round(((quote.price - session_vwap) / session_vwap) * 100.0, 2)

    payload: dict[str, Any] = {
        "symbol": quote.symbol,
        "company_name": quote.name,
        "exchange": quote.exchange,
        "index": "EGX33 Shariah",
        "currency": "EGP",
        "cairo_time": cairo_dt.strftime("%Y-%m-%d %H:%M"),
        "live_price": quote.price,
        "open": quote.open,
        "high_of_day": quote.high,
        "low_of_day": quote.low,
        "opening_range_high": opening_range_high,
        "distance_from_high_pct": quote.distance_from_high_pct,
        "change_pct": quote.change_pct,
        "volume": quote.volume,
        "session_vwap": round(session_vwap, 4) if session_vwap is not None else None,
        "distance_above_vwap_pct": dist_above_vwap,
        "rsi_5m": (
            round(intraday_context.rsi_5m, 2)
            if intraday_context is not None and intraday_context.rsi_5m is not None
            else None
        ),
        "rsi_15m": (
            round(intraday_context.rsi_15m, 2)
            if intraday_context is not None and intraday_context.rsi_15m is not None
            else None
        ),
        "egx30_change_pct": (
            round(market_context.egx30_change_pct, 2)
            if market_context is not None and market_context.egx30_change_pct is not None
            else None
        ),
        "egx33_change_pct": (
            round(market_context.egx33_change_pct, 2)
            if market_context is not None and market_context.egx33_change_pct is not None
            else None
        ),
    }
    if momentum is not None:
        payload.update(
            {
                "window_minutes": momentum.window_minutes,
                "window_price_jump_pct": momentum.jump_pct,
                "window_volume": momentum.window_volume,
                "window_volume_vs_normal": momentum.volume_ratio,
            }
        )
    if turnover is not None:
        payload.update(
            {
                "current_turnover_egp": round(turnover.current_turnover_egp, 2),
                "expected_turnover_egp": (
                    round(turnover.expected_turnover_egp, 2)
                    if turnover.expected_turnover_egp is not None
                    else None
                ),
                "relative_turnover_ratio": (
                    round(turnover.relative_turnover_ratio, 2)
                    if turnover.relative_turnover_ratio is not None
                    else None
                ),
            }
        )
    return payload


def _ignore(reason_ar: str) -> TradeDecision:
    """Construct a standardized `IGNORE` `TradeDecision` with zeroed price levels.

    Algorithm:
    Returns `TradeDecision(decision="IGNORE", entry=0.0, stop_loss=0.0, target=0.0,
    reason_ar=reason_ar)`.
    """
    return TradeDecision(
        decision="IGNORE", entry=0.0, stop_loss=0.0, target=0.0, reason_ar=reason_ar
    )


def _validate_trade(
    decision: TradeDecision,
    live_price: float | None,
    min_target_pct: float,
) -> TradeDecision:
    """Deterministically verify price ordering, >= 1:2 R:R, and fee-covering target %.

    Algorithm:
    1. If `decision.decision != "BUY"`, return `decision` unchanged.
    2. Compute `risk = entry - stop_loss` and `reward = target - entry`. If `entry <= 0`,
       `stop_loss <= 0`, `risk <= 0`, or `reward <= 0`, log a warning and downgrade to
       `IGNORE` via `_ignore()`.
    3. Compute `rr_ratio = reward / risk`. If `rr_ratio < 1.95` (allowing 0.05 rounding
       tolerance below 2.0), log a warning and downgrade to `IGNORE`.
    4. When `live_price > 0`, compute `target_pct = (target - live_price) / live_price * 100`.
       If `target_pct < min_target_pct - 0.02` (allowing 0.02 percentage-point tick rounding),
       log a warning and downgrade to `IGNORE` so signals cannot miss Thndr/EGX fees.
    5. Return the validated `BUY` decision if all checks pass.
    """
    if decision.decision != "BUY":
        return decision

    risk = decision.entry - decision.stop_loss
    reward = decision.target - decision.entry

    if decision.entry <= 0 or decision.stop_loss <= 0 or risk <= 0 or reward <= 0:
        logger.warning(
            "Downgrading invalid BUY prices (entry=%s, stop=%s, target=%s) to IGNORE.",
            decision.entry,
            decision.stop_loss,
            decision.target,
        )
        return _ignore("تم تجاهل الفرصة لعدم منطقية مستويات الدخول ووقف الخسارة.")

    rr_ratio = reward / risk
    if rr_ratio < 1.95:
        logger.warning(
            "Downgrading BUY with insufficient R:R (1:%.2f < 1:2.0) to IGNORE.", rr_ratio
        )
        return _ignore(
            f"تم تجاهل الفرصة لأن نسبة العائد للمخاطرة (1:{rr_ratio:.2f}) أقل من الحد الأدنى 1:2."
        )

    if live_price is not None and live_price > 0:
        target_pct = (decision.target - live_price) / live_price * 100.0
        if target_pct < min_target_pct - 0.02:
            logger.warning(
                "Downgrading BUY with target +%.2f%% < +%.2f%% above live price to IGNORE.",
                target_pct,
                min_target_pct,
            )
            return _ignore(
                f"تم تجاهل الفرصة لأن الهدف (+{target_pct:.2f}%) أقل من الحد الأدنى "
                f"+{min_target_pct:.1f}% اللازم لتغطية عمولات ثاندر والبورصة."
            )

    return decision


class GeminiAnalyzer:
    """Evaluates EGX stock snapshots via google-genai structured JSON output."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        client: Any | None = None,
        min_target_pct: float = 1.5,
    ) -> None:
        """Configure the Gemini client, model name, and fee-aware system prompt.

        Algorithm:
        1. Store `_model` and `_min_target_pct`, and pre-render `_system_prompt` via
           `build_system_prompt(min_target_pct)`.
        2. Use the injected `client` (for offline unit tests) or instantiate a real
           `genai.Client(api_key=api_key)`.
        """
        self._model = model
        self._min_target_pct = min_target_pct
        self._system_prompt = build_system_prompt(min_target_pct)
        self._client = client if client is not None else genai.Client(api_key=api_key)

    def analyze(
        self,
        quote: LiveQuote,
        cairo_dt: datetime,
        momentum: MomentumSignal | None = None,
        turnover: TurnoverMetrics | None = None,
        intraday_context: IntradayContext | None = None,
        market_context: MarketContext | None = None,
        opening_range_high: float | None = None,
    ) -> TradeDecision | None:
        """Send public stock + market context metrics to Gemini and return a validated decision.

        Algorithm:
        1. Build the public-metrics JSON payload via `build_public_metrics_payload(...)`.
        2. Build `GenerateContentConfig` with `system_instruction=self._system_prompt`,
           `response_mime_type="application/json"`, `response_schema=TradeDecision`, and
           low `temperature=0.1`.
        3. Call `self._client.models.generate_content(...)`.
        4. Extract `TradeDecision` from `response.parsed` (validating via Pydantic if
           needed) or fall back to `TradeDecision.model_validate_json(response.text)`.
           Return `None` if empty.
        5. Enforce R:R >= 1:2 and target >= `min_target_pct` via `_validate_trade()`.
        6. Catch any SDK/network/validation exception, log without exposing secrets, and
           return `None`.
        """
        payload = build_public_metrics_payload(
            quote,
            cairo_dt,
            momentum=momentum,
            turnover=turnover,
            intraday_context=intraday_context,
            market_context=market_context,
            opening_range_high=opening_range_high,
        )
        config = types.GenerateContentConfig(
            system_instruction=self._system_prompt,
            response_mime_type="application/json",
            response_schema=TradeDecision,
            temperature=0.1,
        )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=json.dumps(payload, ensure_ascii=False),
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, TradeDecision):
                result = parsed
            elif parsed is not None:
                result = TradeDecision.model_validate(parsed)
            elif getattr(response, "text", None):
                result = TradeDecision.model_validate_json(response.text)
            else:
                logger.warning("Gemini returned an empty response for %s.", quote.symbol)
                return None

            return _validate_trade(result, quote.price, self._min_target_pct)
        except Exception as exc:
            logger.error("Gemini analysis failed for %s: %s", quote.symbol, exc)
            return None
