"""Pre-market turnover, average-volume & market-cap baseline cache and dynamic pace calculator."""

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
    """Dynamic intraday turnover pace and market-cap rotation for a stock."""

    current_turnover_egp: float
    avg_daily_turnover_egp: float | None
    expected_turnover_egp: float | None
    relative_turnover_ratio: float | None
    elapsed_minutes: float
    elapsed_ratio: float
    market_cap_egp: float | None = None
    turnover_to_mcap_pct: float | None = None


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
    """In-memory cache of 10-day avg daily turnover, 10d avg volume, and market cap per EGX33 symbol."""

    def __init__(self) -> None:
        """Initialize empty baseline maps and mark the cache as unpopulated.

        Algorithm:
        Initializes `self._baselines` (symbol -> avg daily turnover EGP),
        `self._avg_volumes` (symbol -> 10d average daily share volume),
        `self._market_caps` (symbol -> market cap EGP or `None`), and
        `self._cached_date = None` so `needs_refresh()` returns `True` until populated.
        """
        self._baselines: dict[str, float] = {}
        self._avg_volumes: dict[str, float] = {}
        self._market_caps: dict[str, float | None] = {}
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

    def get_market_cap(self, symbol: str) -> float | None:
        """Look up cached market capitalization (EGP) for a single ticker symbol.

        Algorithm:
        Normalizes `symbol` (`strip().upper()`) and returns `self._market_caps.get(...)`,
        yielding `None` if `market_cap_basic` was missing or `<= 0` during baseline fetch.
        """
        return self._market_caps.get(symbol.strip().upper())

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
        """Compute and cache `avg_daily_turnover`, `avg_volume_10d`, and `market_cap_basic`.

        Algorithm:
        1. Convert `cairo_dt` to Cairo time via `_to_cairo()` and check `is_egx_market_open(dt)`.
        2. For each `BaselineSnapshot`:
           a) Cache `avg_volume_10d` whenever `> 0`.
           b) Cache `market_cap_egp` when `> 0`; if missing or `<= 0`, explicitly store
              `None` and log a warning so `turnover_to_mcap_pct` is skipped gracefully.
           c) Pick reference previous close (`prev_close` mid-session, `price` pre-market/after-hours).
           d) If `avg_volume_10d` or `ref_close` is missing / `<= 0`, log a `WARNING` and
              omit the symbol from `new_baselines` (safety-floor-only fallback).
           e) Otherwise store `new_baselines[symbol] = avg_vol * ref_close`.
        3. Atomically swap `_baselines`, `_avg_volumes`, and `_market_caps`, stamp
           `self._cached_date = dt.date()`, log the summary, and return the cached count.
        """
        dt = _to_cairo(cairo_dt)
        market_open = is_egx_market_open(dt)

        new_baselines: dict[str, float] = {}
        new_avg_volumes: dict[str, float] = {}
        new_market_caps: dict[str, float | None] = {}
        total = 0
        for snap in snapshots:
            total += 1
            symbol = snap.symbol.strip().upper()
            avg_vol = snap.avg_volume_10d

            if avg_vol is not None and avg_vol > 0:
                new_avg_volumes[symbol] = avg_vol

            if snap.market_cap_egp is not None and snap.market_cap_egp > 0:
                new_market_caps[symbol] = snap.market_cap_egp
            else:
                new_market_caps[symbol] = None
                logger.debug(
                    "Missing/non-positive market_cap_basic for %s (%s); skipping turnover_to_mcap_pct.",
                    symbol,
                    snap.market_cap_egp,
                )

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
        self._market_caps = new_market_caps
        self._cached_date = dt.date()
        mcap_count = sum(1 for v in self._market_caps.values() if v is not None)
        logger.info(
            "Cached pre-market baselines for %d/%d stocks (market_cap=%d/%d, Cairo date=%s).",
            len(self._baselines),
            total,
            mcap_count,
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
           TradingView batch request including `market_cap_basic`.
        2. Pass the snapshots and `cairo_dt` to `self.refresh_from_snapshots()` to store
           `avg_daily_turnover`, `avg_volume_10d`, and `market_cap_egp`, and stamp `_cached_date`.
        """
        snapshots = fetcher(tickers=tickers)
        return self.refresh_from_snapshots(snapshots, cairo_dt)

    def evaluate(
        self, quote: LiveQuote, cairo_dt: datetime
    ) -> TurnoverMetrics | None:
        """Compute live turnover, expected turnover so far, pace ratio, and market-cap rotation.

        Algorithm:
        1. Compute `current_turnover` via `compute_live_turnover(quote)` (live feed
           `turnover` or `volume * price`). Return `None` if unavailable.
        2. Compute clamped `(elapsed_minutes, elapsed_ratio)` via
           `compute_elapsed_session(cairo_dt)` (`[20, 270]` min / `270.0`).
        3. Look up `avg_daily` via `self.get_baseline(quote.symbol)` and compute
           `expected = avg_daily * elapsed_ratio` and `ratio = current_turnover / expected`
           when a positive baseline exists (keeping full float precision).
        4. Look up `market_cap` via `self.get_market_cap(quote.symbol)`; when positive,
           compute `turnover_to_mcap_pct = round((current_turnover / market_cap) * 100, 4)`,
           otherwise leave as `None`.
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

        market_cap = self.get_market_cap(quote.symbol)
        turnover_to_mcap_pct: float | None = None
        if market_cap is not None and market_cap > 0:
            turnover_to_mcap_pct = round((current_turnover / market_cap) * 100.0, 4)

        return TurnoverMetrics(
            current_turnover_egp=current_turnover,
            avg_daily_turnover_egp=avg_daily,
            expected_turnover_egp=expected,
            relative_turnover_ratio=ratio,
            elapsed_minutes=round(elapsed_minutes, 2),
            elapsed_ratio=round(elapsed_ratio, 6),
            market_cap_egp=market_cap,
            turnover_to_mcap_pct=turnover_to_mcap_pct,
        )
