"""Egyptian Exchange (EGX) market hours and T+0 cutoff helpers in Africa/Cairo timezone."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

CAIRO_TZ = ZoneInfo("Africa/Cairo")
PREMARKET_CACHE_TIME = time(9, 55)
MARKET_OPEN = time(10, 0)
BUY_ALERT_START = time(10, 20)
BUY_ALERT_CUTOFF = time(13, 45)
EOD_EXIT_REMINDER_TIME = time(14, 10)
MARKET_CLOSE = time(14, 30)
# Python weekday(): Monday=0 .. Thursday=3, Friday=4, Saturday=5, Sunday=6.
EGX_TRADING_WEEKDAYS = frozenset({6, 0, 1, 2, 3})


def now_cairo() -> datetime:
    """Return the current timezone-aware datetime in `Africa/Cairo`.

    Algorithm:
    Calls `datetime.now(tz=CAIRO_TZ)` using `ZoneInfo("Africa/Cairo")` (backed by
    `tzdata` on Windows) so Daylight Saving Time transitions are handled automatically.
    """
    return datetime.now(tz=CAIRO_TZ)


def _to_cairo(dt: datetime | None) -> datetime:
    """Normalize an optional datetime to timezone-aware `Africa/Cairo`.

    Algorithm:
    1. If `dt` is `None`, fetch the current Cairo time via `now_cairo()`.
    2. If `dt` is naive (`tzinfo is None`), attach `CAIRO_TZ` directly without shifting.
    3. Otherwise convert the aware datetime to `CAIRO_TZ` via `dt.astimezone(CAIRO_TZ)`.
    """
    if dt is None:
        return now_cairo()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CAIRO_TZ)
    return dt.astimezone(CAIRO_TZ)


def is_egx_market_open(dt: datetime | None = None) -> bool:
    """Return True if `dt` falls within the EGX regular session (Sun-Thu 10:00-14:30 Cairo).

    Algorithm:
    1. Convert `dt` (or current time if `None`) to `Africa/Cairo` via `_to_cairo()`.
    2. Check that `cairo_dt.weekday()` is in `EGX_TRADING_WEEKDAYS` (`{6, 0, 1, 2, 3}`,
       excluding Friday=4 and Saturday=5).
    3. Compare `cairo_dt.time()` inclusively against `[MARKET_OPEN (10:00), MARKET_CLOSE (14:30)]`.
    """
    cairo_dt = _to_cairo(dt)
    if cairo_dt.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    current_time = cairo_dt.time()
    return MARKET_OPEN <= current_time <= MARKET_CLOSE


def is_premarket_cache_window(dt: datetime | None = None) -> bool:
    """Return True on EGX trading days at or after 09:55 Cairo time.

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. Return `False` immediately on weekends (`weekday() not in EGX_TRADING_WEEKDAYS`).
    3. Return `True` when `cairo_dt.time() >= PREMARKET_CACHE_TIME` (`09:55`), allowing
       the main loop to refresh daily turnover baselines 5 minutes before market open.
    """
    cairo_dt = _to_cairo(dt)
    if cairo_dt.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    return cairo_dt.time() >= PREMARKET_CACHE_TIME


def is_opening_range_window(dt: datetime | None = None) -> bool:
    """Return True during the 10:00-10:20 AM Cairo Opening Range High recording window.

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. Return `False` on weekends (`weekday() not in EGX_TRADING_WEEKDAYS`).
    3. Return `True` when `MARKET_OPEN (10:00) <= cairo_dt.time() < BUY_ALERT_START (10:20)`.
    """
    cairo_dt = _to_cairo(dt)
    if cairo_dt.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    current_time = cairo_dt.time()
    return MARKET_OPEN <= current_time < BUY_ALERT_START


def is_buy_alert_window(dt: datetime | None = None) -> bool:
    """Return True during Sun-Thu 10:20-13:45 Cairo (new BUY signals blocked before 10:20 and after 13:45).

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. Return `False` on weekends (`weekday() not in EGX_TRADING_WEEKDAYS`).
    3. Compare `cairo_dt.time()` inclusively against `[BUY_ALERT_START (10:20),
       BUY_ALERT_CUTOFF (13:45)]`. Between 10:00-10:19 scans record ORH and warm up
       momentum; after 13:45 only active position monitoring and exit/trailing alerts run.
    """
    cairo_dt = _to_cairo(dt)
    if cairo_dt.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    current_time = cairo_dt.time()
    return BUY_ALERT_START <= current_time <= BUY_ALERT_CUTOFF


def is_eod_exit_time(dt: datetime | None = None) -> bool:
    """Return True on EGX trading days at or after 14:10 Cairo (T+0 close reminder cutoff).

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. Return `False` on weekends (`weekday() not in EGX_TRADING_WEEKDAYS`).
    3. Return `True` when `cairo_dt.time() >= EOD_EXIT_REMINDER_TIME (14:10)`.
    """
    cairo_dt = _to_cairo(dt)
    if cairo_dt.weekday() not in EGX_TRADING_WEEKDAYS:
        return False
    return cairo_dt.time() >= EOD_EXIT_REMINDER_TIME


def next_market_open(dt: datetime | None = None) -> datetime:
    """Return the next EGX market open datetime, or `dt` if market is currently open.

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. If `is_egx_market_open(cairo_dt)` is `True`, return `cairo_dt` immediately.
    3. If today is a trading day and current time is strictly before `MARKET_OPEN` (`10:00`),
       return today's `10:00` in `CAIRO_TZ`.
    4. Otherwise iterate day offsets `1..7` forward from `cairo_dt.date()` and return `10:00`
       on the first calendar date whose `weekday()` is in `EGX_TRADING_WEEKDAYS` (skipping Fri/Sat).
    """
    cairo_dt = _to_cairo(dt)
    if is_egx_market_open(cairo_dt):
        return cairo_dt

    candidate_date = cairo_dt.date()
    if (
        cairo_dt.weekday() in EGX_TRADING_WEEKDAYS
        and cairo_dt.time() < MARKET_OPEN
    ):
        return datetime.combine(candidate_date, MARKET_OPEN, tzinfo=CAIRO_TZ)

    for offset in range(1, 8):
        next_date = candidate_date + timedelta(days=offset)
        if next_date.weekday() in EGX_TRADING_WEEKDAYS:
            return datetime.combine(next_date, MARKET_OPEN, tzinfo=CAIRO_TZ)

    return datetime.combine(candidate_date + timedelta(days=1), MARKET_OPEN, tzinfo=CAIRO_TZ)


def seconds_until_next_open(dt: datetime | None = None) -> float:
    """Return non-negative seconds remaining until the next EGX market open.

    Algorithm:
    1. Convert `dt` to `Africa/Cairo` via `_to_cairo()`.
    2. If `is_egx_market_open(cairo_dt)` is `True`, return `0.0`.
    3. Compute `next_market_open(cairo_dt) - cairo_dt`, convert to seconds via
       `.total_seconds()`, and clamp with `max(0.0, ...)` to guard against clock skew.
    """
    cairo_dt = _to_cairo(dt)
    if is_egx_market_open(cairo_dt):
        return 0.0
    delta = next_market_open(cairo_dt) - cairo_dt
    return max(0.0, delta.total_seconds())
