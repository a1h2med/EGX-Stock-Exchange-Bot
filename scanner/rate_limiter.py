"""In-memory per-symbol cooldown and daily Gemini API quota guard."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta

from scanner.market_hours import now_cairo


class QuotaAndCooldownGuard:
    """Tracks daily Gemini API calls and per-symbol cooldowns in memory."""

    def __init__(
        self,
        cooldown_minutes: int = 30,
        max_daily_calls: int = 30,
        clock: Callable[[], datetime] = now_cairo,
    ) -> None:
        """Initialize quota limits, cooldown duration, and in-memory state.

        Algorithm:
        1. Validate `cooldown_minutes >= 1` and `max_daily_calls >= 1`.
        2. Store `_cooldown` as a `timedelta`, `_max_daily_calls`, and an injectable
           `clock` callable (defaults to `now_cairo` for Cairo calendar day tracking).
        3. Initialize `_last_analyzed` to `{}`, `_current_date` to `clock().date()`, and
           `_daily_calls` to `0`.
        """
        if cooldown_minutes < 1:
            raise ValueError("cooldown_minutes must be >= 1")
        if max_daily_calls < 1:
            raise ValueError("max_daily_calls must be >= 1")

        self._cooldown = timedelta(minutes=cooldown_minutes)
        self._max_daily_calls = max_daily_calls
        self._clock = clock
        self._last_analyzed: dict[str, datetime] = {}
        self._current_date: date = self._clock().date()
        self._daily_calls: int = 0

    def _maybe_reset_day(self, now: datetime) -> None:
        """Reset daily counters and cooldowns when the Cairo calendar date rolls over.

        Algorithm:
        Compare `now.date()` against `self._current_date` (set in `__init__` and updated
        here). If they differ, update `self._current_date = now.date()`, zero out
        `self._daily_calls`, and clear `self._last_analyzed`.
        """
        if now.date() != self._current_date:
            self._current_date = now.date()
            self._daily_calls = 0
            self._last_analyzed.clear()

    def can_analyze(self, symbol: str) -> tuple[bool, str]:
        """Check whether `symbol` is permitted to invoke Gemini right now.

        Algorithm:
        1. Read current time from `self._clock()` and roll over daily state via
           `self._maybe_reset_day(now)`.
        2. Enforce global daily cap first: if `self._daily_calls >= self._max_daily_calls`,
           return `(False, "daily Gemini cap reached ...")`.
        3. Normalize `symbol` (`strip().upper()`) and look up its last call timestamp in
           `self._last_analyzed` (recorded by `record_call()`).
        4. If `now - last_seen < self._cooldown`, compute remaining minutes rounded up and
           return `(False, "symbol cooldown active ...")`.
        5. Otherwise return `(True, "OK")`.
        """
        now = self._clock()
        self._maybe_reset_day(now)

        if self._daily_calls >= self._max_daily_calls:
            return (
                False,
                f"daily Gemini cap reached ({self._daily_calls}/{self._max_daily_calls})",
            )

        key = symbol.strip().upper()
        last_seen = self._last_analyzed.get(key)
        if last_seen is not None:
            elapsed = now - last_seen
            if elapsed < self._cooldown:
                remaining_min = max(
                    1, int((self._cooldown - elapsed).total_seconds() // 60) + 1
                )
                return False, f"symbol cooldown active (~{remaining_min}m remaining)"

        return True, "OK"

    def record_call(self, symbol: str) -> None:
        """Record a Gemini API call for daily quota and per-symbol cooldown tracking.

        Algorithm:
        1. Read current time from `self._clock()` and call `self._maybe_reset_day(now)`.
        2. Increment `self._daily_calls` by 1.
        3. Store `now` under `self._last_analyzed[symbol.strip().upper()]` so subsequent
           `can_analyze()` checks enforce the cooldown window for that ticker.
        """
        now = self._clock()
        self._maybe_reset_day(now)
        self._daily_calls += 1
        self._last_analyzed[symbol.strip().upper()] = now

    def remaining_daily_calls(self) -> int:
        """Return the remaining Gemini API call budget for the current Cairo day.

        Algorithm:
        1. Read current time from `self._clock()` and invoke `self._maybe_reset_day(now)`.
        2. Return `max(0, self._max_daily_calls - self._daily_calls)`.
        """
        now = self._clock()
        self._maybe_reset_day(now)
        return max(0, self._max_daily_calls - self._daily_calls)
