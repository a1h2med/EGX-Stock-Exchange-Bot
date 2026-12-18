"""Stage-1 live trigger: short-window (5-10 min) price jump + volume surge.

Compares each live EGX quote against snapshots captured 5-10 minutes earlier across
1-2 minute live polls, measuring volume surge against the once-daily cached 10d average volume.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from scanner.live_feed import LiveQuote

# EGX continuous session 10:00-14:30 Cairo = 270 minutes
EGX_SESSION_MINUTES = 270.0


@dataclass(frozen=True)
class _Sample:
    ts: datetime
    price: float
    cum_volume: float


@dataclass(frozen=True)
class MomentumSignal:
    """Short-window price move and volume surge measured between two live polls."""

    window_minutes: float
    price_then: float
    price_now: float
    jump_pct: float
    window_volume: float
    expected_window_volume: float | None
    volume_ratio: float | None


class MomentumTracker:
    """Keeps a rolling in-memory history of live price & cumulative volume per symbol."""

    def __init__(
        self,
        min_window_minutes: float = 5.0,
        max_window_minutes: float = 10.0,
        tolerance_seconds: float = 30.0,
        session_minutes: float = EGX_SESSION_MINUTES,
    ) -> None:
        """Initialize rolling window boundaries and per-symbol sample queues.

        Algorithm:
        1. Validate `max_window_minutes >= min_window_minutes`.
        2. Expand acceptable sample-age bounds by `tolerance_seconds` on both sides
           (`_min_age = min_window - tolerance`, `_max_age = max_window + tolerance`) so
           small timer jitter around 1-2 minute polls still matches the 5-10 min window.
        3. Store `session_minutes` (default 270 min for EGX 10:00-14:30) and initialize
           an empty `_history` dict mapping uppercase ticker -> chronological `deque[_Sample]`.
        """
        if max_window_minutes < min_window_minutes:
            raise ValueError("max_window_minutes must be >= min_window_minutes")
        self._min_age = timedelta(minutes=min_window_minutes) - timedelta(seconds=tolerance_seconds)
        self._max_age = timedelta(minutes=max_window_minutes) + timedelta(seconds=tolerance_seconds)
        self._session_minutes = session_minutes
        self._history: dict[str, deque[_Sample]] = {}

    def update(self, quotes: Iterable[LiveQuote], now: datetime) -> None:
        """Record the latest live price/volume snapshot for each symbol and evict stale samples.

        Algorithm:
        1. For each `quote`, skip entries whose `price` or `volume` is `None` or `price <= 0`.
        2. Look up (or create) the symbol's chronological `deque` in `self._history`.
        3. Session-reset check: if the newest stored sample is from a different calendar date
           (`now.date() != hist[-1].ts.date()`) OR cumulative volume decreased
           (`quote.volume < hist[-1].cum_volume`, indicating a new trading day reset),
           clear `hist` before appending.
        4. Append `_Sample(ts=now, price=quote.price, cum_volume=quote.volume)` to the right.
        5. Pop samples from the left while `(now - hist[0].ts) > self._max_age` so memory
           stays bounded to the rolling window.
        """
        for quote in quotes:
            if quote.price is None or quote.volume is None or quote.price <= 0:
                continue
            key = quote.symbol.upper()
            hist = self._history.setdefault(key, deque())

            # New session (date change) or volume reset -> start fresh history
            if hist and (
                now.date() != hist[-1].ts.date() or quote.volume < hist[-1].cum_volume
            ):
                hist.clear()

            hist.append(_Sample(ts=now, price=quote.price, cum_volume=quote.volume))

            while hist and (now - hist[0].ts) > self._max_age:
                hist.popleft()

    def evaluate(
        self,
        quote: LiveQuote,
        now: datetime,
        avg_volume_10d: float | None = None,
    ) -> MomentumSignal | None:
        """Measure short-window price jump and volume surge against the rolling history.

        Algorithm:
        1. Return `None` if `quote.price`/`quote.volume` is missing, `price <= 0`, or no
           history exists yet in `self._history` (populated by `update()`).
        2. Scan `hist` from oldest to newest and pick the first sample whose age
           `now - sample.ts` falls within `[self._min_age, self._max_age]` (~5 to 10 min).
           If none qualifies (e.g., still warming up during the first ~5 minutes), return `None`.
        3. Compute `window_minutes = (now - reference.ts).total_seconds() / 60.0`,
           `jump_pct = (quote.price - reference.price) / reference.price * 100.0`, and
           `window_volume = max(0.0, quote.volume - reference.cum_volume)`.
        4. If `avg_volume_10d > 0` (supplied from `TurnoverBaselineCache`), estimate normal
           volume for that same duration as `expected = avg_volume_10d / session_minutes * window_minutes`
           and compute `volume_ratio = window_volume / expected`.
        5. Return a rounded `MomentumSignal` dataclass.
        """
        if quote.price is None or quote.volume is None or quote.price <= 0:
            return None
        hist = self._history.get(quote.symbol.upper())
        if not hist:
            return None

        reference: _Sample | None = None
        for sample in hist:  # oldest first
            age = now - sample.ts
            if self._min_age <= age <= self._max_age:
                reference = sample
                break
        if reference is None or reference.price <= 0:
            return None

        window_minutes = (now - reference.ts).total_seconds() / 60.0
        jump_pct = (quote.price - reference.price) / reference.price * 100.0
        window_volume = max(0.0, quote.volume - reference.cum_volume)

        expected: float | None = None
        ratio: float | None = None
        if avg_volume_10d and avg_volume_10d > 0 and window_minutes > 0:
            expected = avg_volume_10d / self._session_minutes * window_minutes
            ratio = window_volume / expected if expected > 0 else None

        return MomentumSignal(
            window_minutes=round(window_minutes, 1),
            price_then=reference.price,
            price_now=quote.price,
            jump_pct=round(jump_pct, 2),
            window_volume=window_volume,
            expected_window_volume=round(expected, 0) if expected is not None else None,
            volume_ratio=round(ratio, 2) if ratio is not None else None,
        )

    def has_history(self, symbol: str) -> bool:
        """Return True if at least one snapshot is currently stored for `symbol`.

        Algorithm:
        Uppercases `symbol`, looks up its deque in `self._history` (populated by `update()`),
        and converts it to a boolean (`True` if non-empty, `False` otherwise).
        """
        return bool(self._history.get(symbol.upper()))
