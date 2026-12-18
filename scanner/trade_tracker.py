"""In-memory active BUY alert tracker with EXIT monitoring and trailing stop."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from scanner.ai_analyzer import TradeDecision
from scanner.config import ROUND_TRIP_FEE_PCT
from scanner.live_feed import LiveQuote
from scanner.market_hours import EOD_EXIT_REMINDER_TIME, CAIRO_TZ

TRAILING_TRIGGER_PCT = 1.5
TRAILING_BREAKEVEN_MULTIPLIER = 1.005


def _to_cairo(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware `Africa/Cairo`.

    Algorithm:
    1. If `dt` is naive (`tzinfo is None`), attach `CAIRO_TZ` directly.
    2. Otherwise convert `dt` via `dt.astimezone(CAIRO_TZ)`.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CAIRO_TZ)
    return dt.astimezone(CAIRO_TZ)


def compute_pnl_pct(
    entry: float,
    exit_price: float,
    fee_pct: float = ROUND_TRIP_FEE_PCT,
) -> tuple[float, float]:
    """Compute gross and net P&L percentages after deducting round-trip fees.

    Algorithm:
    1. If `entry <= 0`, return `(0.0, -fee_pct)`.
    2. Compute `gross = ((exit_price - entry) / entry) * 100.0`.
    3. Compute `net = gross - fee_pct` (default `0.5%` for Thndr + EGX round-trip fees).
    4. Return `(round(gross, 2), round(net, 2))`.
    """
    if entry <= 0:
        return 0.0, round(-fee_pct, 2)
    gross = ((exit_price - entry) / entry) * 100.0
    net = gross - fee_pct
    return round(gross, 2), round(net, 2)


@dataclass
class ActiveAlert:
    """Mutable state for an open intraday BUY alert tracked in memory."""

    symbol: str
    name: str
    entry: float
    stop_loss: float
    initial_stop_loss: float
    target: float
    opened_at: datetime
    trailing_stop_activated: bool = False


@dataclass(frozen=True)
class AlertEvent:
    """Lifecycle event emitted when a tracked alert hits a trailing stop or exit."""

    event_type: Literal["TRAILING_STOP", "EXIT"]
    alert: ActiveAlert
    live_price: float
    reason: str
    gross_pnl_pct: float
    net_pnl_pct: float


class ActiveAlertsManager:
    """Tracks active BUY alerts in memory (`active_alerts`) and evaluates live exits."""

    def __init__(self, fee_pct: float = ROUND_TRIP_FEE_PCT) -> None:
        """Initialize the in-memory `active_alerts` dictionary and fee setting.

        Algorithm:
        Stores `self.active_alerts: dict[str, ActiveAlert] = {}` keyed by uppercase ticker
        symbol and saves `self._fee_pct` (default `0.5%`) for P&L calculations.
        """
        self.active_alerts: dict[str, ActiveAlert] = {}
        self._fee_pct = fee_pct

    def is_active(self, symbol: str) -> bool:
        """Return True if `symbol` currently has an open alert in `active_alerts`.

        Algorithm:
        Normalizes `symbol` (`strip().upper()`) and checks membership in
        `self.active_alerts`.
        """
        return symbol.strip().upper() in self.active_alerts

    def open_alert(
        self,
        quote: LiveQuote,
        decision: TradeDecision,
        cairo_dt: datetime,
    ) -> ActiveAlert:
        """Register a newly issued BUY alert in `self.active_alerts`.

        Algorithm:
        1. Normalize `quote.symbol` (`strip().upper()`) and convert `cairo_dt` to Cairo time.
        2. Instantiate `ActiveAlert` storing `entry`, `stop_loss`, `initial_stop_loss`,
           `target`, `opened_at`, and `trailing_stop_activated=False`.
        3. Store under `self.active_alerts[key]` and return the created `ActiveAlert`.
        """
        key = quote.symbol.strip().upper()
        alert = ActiveAlert(
            symbol=key,
            name=quote.name,
            entry=decision.entry,
            stop_loss=decision.stop_loss,
            initial_stop_loss=decision.stop_loss,
            target=decision.target,
            opened_at=_to_cairo(cairo_dt),
            trailing_stop_activated=False,
        )
        self.active_alerts[key] = alert
        return alert

    def check_live_quotes(
        self,
        quotes_by_symbol: dict[str, LiveQuote],
        cairo_dt: datetime,
        check_eod: bool = True,
    ) -> list[AlertEvent]:
        """Evaluate every open alert against fresh live quotes and the 14:10 EOD cutoff.

        Algorithm (evaluated in strict priority order per open alert):
        1. Normalize `cairo_dt` to Cairo time and snapshot `list(self.active_alerts.items())`
           so closed alerts can be popped safely during iteration.
        2. Resolve the alert's `live_price` from `quotes_by_symbol.get(symbol)` (if the
           quote is missing/invalid, only the 14:10 EOD reminder can still fire using
           `alert.entry` as fallback).
        3. Priority 1 — Target Hit: if `live_price >= alert.target`, remove from
           `self.active_alerts` and emit `AlertEvent("EXIT", reason="TARGET_HIT")`.
        4. Priority 2 — Stop Loss Hit: if `live_price <= alert.stop_loss`, remove from
           `self.active_alerts` and emit `AlertEvent("EXIT", reason="TRAILING_STOP_HIT"
           if trailing was active else "STOP_LOSS")`.
        5. Priority 3 — 14:10 EOD Close Reminder: if `check_eod` and
           `dt.time() >= EOD_EXIT_REMINDER_TIME (14:10)`, remove from `self.active_alerts`
           and emit `AlertEvent("EXIT", reason="EOD_CLOSE_1410")`.
        6. Priority 4 — Trailing Stop Activation: if not yet activated and
           `live_price >= alert.entry * (1 + TRAILING_TRIGGER_PCT / 100)` (`+1.5%`), raise
           `alert.stop_loss = max(alert.stop_loss, round(alert.entry * 1.005, 4))`, mark
           `alert.trailing_stop_activated = True`, and emit `AlertEvent("TRAILING_STOP",
           reason="TRAILING_BREAKEVEN")` while keeping the alert active.
        7. Return all emitted `AlertEvent` objects in order.
        """
        dt = _to_cairo(cairo_dt)
        eod_reached = check_eod and dt.time() >= EOD_EXIT_REMINDER_TIME
        events: list[AlertEvent] = []

        for symbol, alert in list(self.active_alerts.items()):
            quote = quotes_by_symbol.get(symbol)
            live_price = (
                quote.price
                if quote is not None and quote.price is not None and quote.price > 0
                else None
            )

            if live_price is not None:
                # Priority 1: Target hit
                if live_price >= alert.target:
                    gross, net = compute_pnl_pct(alert.entry, live_price, self._fee_pct)
                    self.active_alerts.pop(symbol, None)
                    events.append(
                        AlertEvent(
                            event_type="EXIT",
                            alert=alert,
                            live_price=live_price,
                            reason="TARGET_HIT",
                            gross_pnl_pct=gross,
                            net_pnl_pct=net,
                        )
                    )
                    continue

                # Priority 2: Stop loss (or trailing stop) hit
                if live_price <= alert.stop_loss:
                    gross, net = compute_pnl_pct(alert.entry, live_price, self._fee_pct)
                    reason = (
                        "TRAILING_STOP_HIT"
                        if alert.trailing_stop_activated
                        else "STOP_LOSS"
                    )
                    self.active_alerts.pop(symbol, None)
                    events.append(
                        AlertEvent(
                            event_type="EXIT",
                            alert=alert,
                            live_price=live_price,
                            reason=reason,
                            gross_pnl_pct=gross,
                            net_pnl_pct=net,
                        )
                    )
                    continue

            # Priority 3: 14:10 Cairo EOD close reminder
            if eod_reached:
                exit_px = live_price if live_price is not None else alert.entry
                gross, net = compute_pnl_pct(alert.entry, exit_px, self._fee_pct)
                self.active_alerts.pop(symbol, None)
                events.append(
                    AlertEvent(
                        event_type="EXIT",
                        alert=alert,
                        live_price=exit_px,
                        reason="EOD_CLOSE_1410",
                        gross_pnl_pct=gross,
                        net_pnl_pct=net,
                    )
                )
                continue

            # Priority 4: Trailing stop activation (+1.5% above entry -> stop to entry * 1.005)
            if live_price is not None and not alert.trailing_stop_activated:
                trigger_price = alert.entry * (1.0 + TRAILING_TRIGGER_PCT / 100.0)
                if live_price >= trigger_price:
                    breakeven_stop = round(
                        alert.entry * TRAILING_BREAKEVEN_MULTIPLIER, 4
                    )
                    alert.stop_loss = max(alert.stop_loss, breakeven_stop)
                    alert.trailing_stop_activated = True
                    gross, net = compute_pnl_pct(alert.entry, live_price, self._fee_pct)
                    events.append(
                        AlertEvent(
                            event_type="TRAILING_STOP",
                            alert=alert,
                            live_price=live_price,
                            reason="TRAILING_BREAKEVEN",
                            gross_pnl_pct=gross,
                            net_pnl_pct=net,
                        )
                    )

        return events
