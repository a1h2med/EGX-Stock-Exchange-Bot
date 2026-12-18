"""Opening Range High (ORH) tracker for EGX 10:00-10:20 AM Cairo window."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date, datetime

from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ, is_opening_range_window

logger = logging.getLogger(__name__)


def _to_cairo(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware `Africa/Cairo`.

    Algorithm:
    1. If `dt` is naive (`tzinfo is None`), attach `CAIRO_TZ` directly.
    2. Otherwise convert `dt` via `dt.astimezone(CAIRO_TZ)`.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CAIRO_TZ)
    return dt.astimezone(CAIRO_TZ)


class OpeningRangeTracker:
    """Tracks each symbol's Opening Range High (ORH) during 10:00-10:20 AM Cairo."""

    def __init__(self) -> None:
        """Initialize an empty per-symbol ORH dictionary and date marker.

        Algorithm:
        Initializes `self._orh` (`{symbol: highest_price_in_10_00_to_10_20}`) to `{}` and
        `self._session_date` to `None` so it resets cleanly at the start of every Cairo day.
        """
        self._orh: dict[str, float] = {}
        self._session_date: date | None = None

    def _maybe_reset_day(self, cairo_dt: datetime) -> None:
        """Clear stored ORH levels whenever the Cairo calendar date rolls over.

        Algorithm:
        Compare `cairo_dt.date()` with `self._session_date`; if they differ, clear
        `self._orh` and update `self._session_date = cairo_dt.date()`.
        """
        if self._session_date != cairo_dt.date():
            self._orh.clear()
            self._session_date = cairo_dt.date()

    def update(self, quotes: Iterable[LiveQuote], cairo_dt: datetime) -> int:
        """Record or raise each symbol's ORH during the 10:00-10:20 AM Cairo window.

        Algorithm:
        1. Convert `cairo_dt` to Cairo time via `_to_cairo()` and roll over day state via
           `self._maybe_reset_day(dt)`.
        2. Check `is_opening_range_window(dt)` (`10:00 <= t < 10:20` on EGX trading days).
           If outside that window, leave `self._orh` frozen and return `len(self._orh)`.
        3. For each `quote`, pick the highest observed intraday price (`quote.high` if
           positive, else `quote.price`; taking `max` if both are positive).
        4. Update `self._orh[symbol] = max(existing, observed_high)` and return the count
           of tracked symbols.
        """
        dt = _to_cairo(cairo_dt)
        self._maybe_reset_day(dt)

        if not is_opening_range_window(dt):
            return len(self._orh)

        for quote in quotes:
            candidates = [
                v for v in (quote.high, quote.price) if v is not None and v > 0
            ]
            if not candidates:
                continue
            observed = max(candidates)
            key = quote.symbol.strip().upper()
            existing = self._orh.get(key)
            self._orh[key] = observed if existing is None else max(existing, observed)

        return len(self._orh)

    def get_orh(self, symbol: str, cairo_dt: datetime) -> float | None:
        """Return the recorded 10:00-10:20 AM ORH for `symbol` on `cairo_dt`'s session.

        Algorithm:
        1. Convert `cairo_dt` to Cairo time and check that `self._session_date` matches
           `dt.date()` (returning `None` if no ORH was recorded for today).
        2. Look up `symbol.strip().upper()` in `self._orh` and return its float value
           (or `None` if not recorded, e.g. if the scanner started after 10:20 AM).
        """
        dt = _to_cairo(cairo_dt)
        if self._session_date != dt.date():
            return None
        return self._orh.get(symbol.strip().upper())

    def __len__(self) -> int:
        """Return the number of symbols with a recorded ORH for the current session.

        Algorithm:
        Returns `len(self._orh)`.
        """
        return len(self._orh)
