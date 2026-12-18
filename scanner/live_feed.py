"""Live-first EGX33 Shariah price/volume feed and index context via Mubasher API."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

MUBASHER_SHARIAH_URL = (
    "https://english.mubasher.info/api/v1/tadawuly/marketIndex/EGX/constituents/SHARIAH"
)
MUBASHER_INDICES_URL = (
    "https://english.mubasher.info/api/v1/tadawuly/marketIndex/EGX"
)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


class LiveFeedError(RuntimeError):
    """Raised when the live EGX price/volume endpoint fails."""


@dataclass(frozen=True)
class LiveQuote:
    """Live intraday price/volume/turnover quote for a single EGX stock."""

    symbol: str
    name: str
    price: float | None
    open: float | None
    high: float | None
    low: float | None
    change_pct: float | None
    volume: float | None
    value_traded_egp: float | None
    price_date: str | None = None
    exchange: str = "EGX"

    @property
    def distance_from_high_pct(self) -> float | None:
        """Percentage pullback from current intraday high down to `price`.

        Algorithm:
        1. Verify both `self.price` and `self.high` are present and strictly positive.
        2. Compute `((self.high - self.price) / self.high) * 100.0` (clamped at `>= 0.0`
           if live price ticked slightly above reported high) and round to 3 decimals.
        3. Return `None` if either value is missing or non-positive.
        """
        if self.price is None or self.high is None or self.price <= 0 or self.high <= 0:
            return None
        pullback = max(0.0, (self.high - self.price) / self.high * 100.0)
        return round(pullback, 3)


@dataclass(frozen=True)
class MarketContext:
    """Broad EGX market intraday context (EGX 30 & EGX 33 Shariah indices)."""

    egx30_change_pct: float | None = None
    egx33_change_pct: float | None = None
    egx30_value: float | None = None
    egx33_value: float | None = None
    source: str = "mubasher"


def _to_float(value: Any) -> float | None:
    """Safely coerce a raw JSON value to a finite float or None.

    Algorithm:
    1. Return `None` when `value is None`.
    2. Convert via `float(value)`, returning `None` on `TypeError`/`ValueError`.
    3. Reject `NaN` and `+/-inf` by returning `None`.
    """
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def parse_mubasher_constituents(
    data: dict[str, Any],
    tickers: Iterable[str] | None = None,
) -> list[LiveQuote]:
    """Parse Mubasher's EGX SHARIAH constituents JSON into `LiveQuote` records.

    Algorithm:
    1. Build an optional uppercase allow-set `allowed` from `tickers`.
    2. Extract `data["data"]`; return `[]` if missing or not a list.
    3. For each dict entry: normalize `symbol` (`strip().upper()`), skip if empty or
       outside `allowed`.
    4. Coerce numeric fields (`last` -> `price`, `open`, `high`, `low`,
       `changePercentage` -> `change_pct`, `volume`, `turnover` -> `value_traded_egp`)
       through `_to_float()` and append a frozen `LiveQuote`.
    """
    allowed = {t.strip().upper() for t in tickers} if tickers else None
    rows = data.get("data")
    if not isinstance(rows, list):
        return []

    quotes: list[LiveQuote] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        raw_sym = item.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            continue
        symbol = raw_sym.strip().upper()
        if allowed is not None and symbol not in allowed:
            continue

        name = str(item.get("name") or symbol).strip()
        raw_date = item.get("priceDate")
        price_date = str(raw_date).strip() if raw_date is not None else None

        quotes.append(
            LiveQuote(
                symbol=symbol,
                name=name,
                price=_to_float(item.get("last")),
                open=_to_float(item.get("open")),
                high=_to_float(item.get("high")),
                low=_to_float(item.get("low")),
                change_pct=_to_float(item.get("changePercentage")),
                volume=_to_float(item.get("volume")),
                value_traded_egp=_to_float(item.get("turnover")),
                price_date=price_date,
            )
        )
    return quotes


def parse_mubasher_indices(data: dict[str, Any]) -> MarketContext:
    """Extract EGX 30 and EGX 33 Shariah intraday % change from Mubasher indices JSON.

    Algorithm:
    1. Navigate `data["data"]["indices"]`; return an empty `MarketContext` if absent.
    2. Iterate over index dicts and inspect `code.strip().upper()`:
       - `"EGX30"` populates `egx30_change_pct` (`changePercentage`) and `egx30_value` (`value`).
       - `"SHARIAH"` (or `"EGX33"`) populates `egx33_change_pct` and `egx33_value`.
    3. Return a frozen `MarketContext` containing both indices.
    """
    inner = data.get("data")
    indices = inner.get("indices") if isinstance(inner, dict) else None
    if not isinstance(indices, list):
        return MarketContext()

    egx30_chg: float | None = None
    egx33_chg: float | None = None
    egx30_val: float | None = None
    egx33_val: float | None = None

    for item in indices:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip().upper()
        if code == "EGX30":
            egx30_chg = _to_float(item.get("changePercentage"))
            egx30_val = _to_float(item.get("value"))
        elif code in {"SHARIAH", "EGX33"}:
            egx33_chg = _to_float(item.get("changePercentage"))
            egx33_val = _to_float(item.get("value"))

    return MarketContext(
        egx30_change_pct=egx30_chg,
        egx33_change_pct=egx33_chg,
        egx30_value=egx30_val,
        egx33_value=egx33_val,
        source="mubasher",
    )


def fetch_live_quotes(
    tickers: Iterable[str] | None = None,
    url: str = MUBASHER_SHARIAH_URL,
    timeout: float = 15.0,
) -> list[LiveQuote]:
    """Poll Mubasher's live EGX33 Shariah constituents endpoint in a single GET request.

    Algorithm:
    1. Send one `requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)` request.
    2. Raise `LiveFeedError` on transport failures, HTTP 429 rate limits, non-2xx HTTP
       status codes, or invalid JSON responses.
    3. Parse and filter records to `tickers` via `parse_mubasher_constituents()`.
    4. Log the fetched quote count and return the `list[LiveQuote]`.
    """
    try:
        response = requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)
    except Exception as exc:
        raise LiveFeedError(f"Live EGX feed request failed: {exc}") from exc

    if response.status_code == 429:
        raise LiveFeedError("Live EGX feed rate-limited (HTTP 429); retrying next cycle.")
    if not response.ok:
        raise LiveFeedError(
            f"Live EGX feed returned HTTP {response.status_code}: {response.text[:200]}"
        )

    try:
        payload = response.json()
    except Exception as exc:
        raise LiveFeedError(f"Invalid JSON from live EGX feed: {exc}") from exc

    quotes = parse_mubasher_constituents(payload, tickers=tickers)
    logger.info("Fetched %d live EGX33 quotes from Mubasher.", len(quotes))
    return quotes


def fetch_market_context(
    url: str = MUBASHER_INDICES_URL,
    timeout: float = 15.0,
) -> MarketContext:
    """Fetch live EGX 30 and EGX 33 Shariah index % changes for Gemini market context.

    Algorithm:
    1. Issue one `requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)` request.
    2. On any HTTP, network, or JSON error, log a `WARNING` and return an empty
       `MarketContext()` so a transient index-endpoint outage never blocks stock alerts.
    3. Parse and return `parse_mubasher_indices(payload)`.
    """
    try:
        response = requests.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)
        if not response.ok:
            logger.warning(
                "Market index endpoint returned HTTP %s; continuing without index context.",
                response.status_code,
            )
            return MarketContext()
        payload = response.json()
    except Exception as exc:
        logger.warning("Failed to fetch EGX market context: %s", exc)
        return MarketContext()

    return parse_mubasher_indices(payload)
