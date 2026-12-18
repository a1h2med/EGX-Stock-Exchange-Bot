"""Pre-market turnover & average-volume baseline cache and dynamic intraday pace calculator."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime

from scanner.data_fetcher import BaselineSnapshot, fetch_baseline_data
from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ, MARKET_OPEN, is_egx_market_open

logger = logging.getLogger(__name__)

EGX_SESSION_MINUTES = 270.0
MIN_ELAPSED_MINUTES = 20.0
MAX_ELAPSED_MINUTES = 270.0


@dataclass(frozen=True)
class TurnoverMetrics:
    """Dynamic intraday turnover pace for a stock at a given Cairo timestamp."""

    current_turnover_egp: float
    avg_daily_turnover_egp: float | None
    expected_turnover_egp: float | None
    relative_turnover_ratio: float | None
    elapsed_minutes: float
    elapsed_ratio: float


def _to_cairo(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware `Africa/Cairo`.

    Algorithm:
    1. If `dt` is naive (`tzinfo is None`), attach `CAIRO_TZ` directly without shifting.
    2. Otherwise convert `dt` into `CAIRO_TZ` via `dt.astimezone(CAIRO_TZ)`.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=CAIRO_TZ)
    return dt.astimezone(CAIRO_TZ)


def compute_elapsed_session(cairo_dt: datetime) -> tuple[float, float]:
    """Compute clamped elapsed EGX session minutes `[20, 270]` and session fraction.

    Algorithm:
    1. Convert `cairo_dt` to `Africa/Cairo` via `_to_cairo()`.
    2. Build `session_open` as today's `10:00 AM` Cairo (`MARKET_OPEN`) on `dt.date()`.
    3. Compute `raw_elapsed = (dt - session_open).total_seconds() / 60.0`.
    4. Clamp `elapsed_minutes` into `[MIN_ELAPSED_MINUTES (20.0), MAX_ELAPSED_MINUTES (270.0)]`
       to prevent early-session math distortion or division by zero before 10:20 AM.
    5. Compute `elapsed_ratio = elapsed_minutes / EGX_SESSION_MINUTES (270.0)` and return
       `(elapsed_minutes, elapsed_ratio)`.
    """
    dt = _to_cairo(cairo_dt)
    session_open = datetime.combine(dt.date(), MARKET_OPEN, tzinfo=CAIRO_TZ)
    raw_elapsed = (dt - session_open).total_seconds() / 60.0
    elapsed_minutes = max(MIN_ELAPSED_MINUTES, min(MAX_ELAPSED_MINUTES, raw_elapsed))
    elapsed_ratio = elapsed_minutes / EGX_SESSION_MINUTES
    return elapsed_minutes, elapsed_ratio


def compute_live_turnover(quote: LiveQuote) -> float | None:
    """Return live traded value in EGP, falling back to `volume * price`.

    Algorithm:
    1. Prefer the live feed's reported turnover (`quote.value_traded_egp`) whenever it is
       not `None` and `>= 0`.
    2. Otherwise approximate turnover as `quote.volume * quote.price` when both are
       present and non-negative.
    3. Return `None` if neither source can produce a valid non-negative turnover.
    """
    if quote.value_traded_egp is not None and quote.value_traded_egp >= 0:
        return quote.value_traded_egp
    if (
        quote.volume is not None
        and quote.price is not None
        and quote.volume >= 0
        and quote.price >= 0
    ):
        return quote.volume * quote.price
    return None


class TurnoverBaselineCache:
    """In-memory cache of 10-day average daily turnover (EGP) and volume per EGX33 symbol."""

    def __init__(self) -> None:
        """Initialize empty baseline maps and mark the cache as unpopulated.

        Algorithm:
        Initializes `self._baselines` (symbol -> avg daily turnover EGP),
        `self._avg_volumes` (symbol -> 10d average daily share volume), and
        `self._cached_date = None` so `needs_refresh()` returns `True` until populated.
        """
        self._baselines: dict[str, float] = {}
        self._avg_volumes: dict[str, float] = {}
        self._cached_date: date | None = None

    @property
    def cached_date(self) -> date | None:
        """Return the Cairo calendar date of the last successful baseline refresh.

        Algorithm:
        Reads `self._cached_date`, initialized to `None` in `__init__()` and updated to
        `_to_cairo(cairo_dt).date()` at the end of `refresh_from_snapshots()`.
        """
        return self._cached_date

    def __len__(self) -> int:
        """Return the number of symbols currently holding a valid turnover baseline.

        Algorithm:
        Returns `len(self._baselines)`, populated inside `refresh_from_snapshots()`.
        """
        return len(self._baselines)

    def get_baseline(self, symbol: str) -> float | None:
        """Look up cached `avg_daily_turnover` (EGP) for a single ticker symbol.

        Algorithm:
        Normalizes `symbol` (`strip().upper()`) and returns `self._baselines.get(...)`,
        yielding `None` if the cache is empty or the symbol had missing/zero baseline data.
        """
        return self._baselines.get(symbol.strip().upper())

    def get_avg_volume_10d(self, symbol: str) -> float | None:
        """Look up cached 10-day average daily share volume for a single ticker symbol.

        Algorithm:
        Normalizes `symbol` (`strip().upper()`) and returns `self._avg_volumes.get(...)`
        (populated once daily during `refresh_from_snapshots()` so `MomentumTracker` can
        compute live volume surges without polling TradingView).
        """
        return self._avg_volumes.get(symbol.strip().upper())

    def needs_refresh(self, cairo_dt: datetime) -> bool:
        """Return True if the cache has not been populated for today's Cairo date.

        Algorithm:
        1. Convert `cairo_dt` to `Africa/Cairo` via `_to_cairo()`.
        2. Extract its calendar date (`dt.date()`) and compare against `self._cached_date`
           (initialized to `None` in `__init__()` and updated inside `refresh_from_snapshots()`).
        3. Return `True` if they differ (first startup or rolled over to a new Cairo day),
           otherwise `False`.
        """
        dt = _to_cairo(cairo_dt)
        return self._cached_date != dt.date()

    def refresh_from_snapshots(
        self, snapshots: Iterable[BaselineSnapshot], cairo_dt: datetime
    ) -> int:
        """Compute and cache `avg_daily_turnover = average_volume_10d * prev_close`.

        Algorithm:
        1. Convert `cairo_dt` to Cairo time via `_to_cairo()` and check `is_egx_market_open(dt)`.
        2. For each `BaselineSnapshot`, select the reference previous-session close (`ref_close`):
           - Mid-session: prefer `snap.prev_close` (`close[1]`), fallback to `snap.price`.
           - Pre-market (09:55 AM) / after-hours: prefer `snap.price`, fallback to `snap.prev_close`.
        3. Whenever `avg_volume_10d > 0`, store it in `new_avg_volumes[symbol]`.
        4. Edge-case handling: if `avg_volume_10d` or `ref_close` is `None` or `<= 0`, log
           a `WARNING` and omit the symbol from `new_baselines` so `evaluate()` skips the
           relative-turnover ratio and falls back to the safety floor without crashing.
        5. Otherwise store `new_baselines[symbol] = avg_vol * ref_close`.
        6. Atomically swap `self._baselines` and `self._avg_volumes`, stamp
           `self._cached_date = dt.date()`, log the summary, and return the cached count.
        """
        dt = _to_cairo(cairo_dt)
        market_open = is_egx_market_open(dt)

        new_baselines: dict[str, float] = {}
        new_avg_volumes: dict[str, float] = {}
        total = 0
        for snap in snapshots:
            total += 1
            symbol = snap.symbol.strip().upper()
            avg_vol = snap.avg_volume_10d

            if avg_vol is not None and avg_vol > 0:
                new_avg_volumes[symbol] = avg_vol

            if market_open:
                ref_close = (
                    snap.prev_close
                    if snap.prev_close is not None and snap.prev_close > 0
                    else snap.price
                )
            else:
                ref_close = (
                    snap.price
                    if snap.price is not None and snap.price > 0
                    else snap.prev_close
                )

            if avg_vol is None or avg_vol <= 0 or ref_close is None or ref_close <= 0:
                logger.warning(
                    "Missing/zero turnover baseline for %s (avg_vol_10d=%s, prev_close=%s); "
                    "will skip relative-turnover check and use safety floor only.",
                    symbol,
                    avg_vol,
                    ref_close,
                )
                continue

            new_baselines[symbol] = avg_vol * ref_close

        self._baselines = new_baselines
        self._avg_volumes = new_avg_volumes
        self._cached_date = dt.date()
        logger.info(
            "Cached pre-market turnover baselines for %d/%d stocks (Cairo date=%s).",
            len(self._baselines),
            total,
            self._cached_date,
        )
        return len(self._baselines)

    def refresh(
        self,
        tickers: Iterable[str],
        cairo_dt: datetime,
        fetcher: Callable[..., list[BaselineSnapshot]] = fetch_baseline_data,
    ) -> int:
        """Fetch all configured tickers once from TradingView and populate the cache.

        Algorithm:
        1. Call `fetcher(tickers=tickers)` (defaults to `fetch_baseline_data`) in a single
           TradingView batch request.
        2. Pass the snapshots and `cairo_dt` to `self.refresh_from_snapshots()` to store
           both `avg_daily_turnover` and `avg_volume_10d` and stamp `self._cached_date`.
        """
        snapshots = fetcher(tickers=tickers)
        return self.refresh_from_snapshots(snapshots, cairo_dt)

    def evaluate(
        self, quote: LiveQuote, cairo_dt: datetime
    ) -> TurnoverMetrics | None:
        """Compute live turnover, expected turnover so far, and relative turnover ratio.

        Algorithm:
        1. Compute `current_turnover` via `compute_live_turnover(quote)` (live feed
           `turnover` or `volume * price`). Return `None` if unavailable.
        2. Compute clamped `(elapsed_minutes, elapsed_ratio)` via
           `compute_elapsed_session(cairo_dt)` (`[20, 270]` min / `270.0`).
        3. Look up `avg_daily` via `self.get_baseline(quote.symbol)`.
        4. If a positive baseline exists, compute `expected = avg_daily * elapsed_ratio`
           and `ratio = current_turnover / expected` (keeping full float precision);
           otherwise leave both `None` so callers fall back to the 500K EGP floor only.
        5. Return a frozen `TurnoverMetrics` instance.
        """
        current_turnover = compute_live_turnover(quote)
        if current_turnover is None:
            return None

        elapsed_minutes, elapsed_ratio = compute_elapsed_session(cairo_dt)
        avg_daily = self.get_baseline(quote.symbol)

        expected: float | None = None
        ratio: float | None = None
        if avg_daily is not None and avg_daily > 0:
            expected = avg_daily * elapsed_ratio
            ratio = current_turnover / expected

        return TurnoverMetrics(
            current_turnover_egp=current_turnover,
            avg_daily_turnover_egp=avg_daily,
            expected_turnover_egp=expected,
            relative_turnover_ratio=ratio,
            elapsed_minutes=round(elapsed_minutes, 2),
            elapsed_ratio=round(elapsed_ratio, 6),
        )
