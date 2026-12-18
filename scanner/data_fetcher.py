"""TradingView Scanner client restricted to daily baseline cache & on-demand intraday context.

In the Live-First Hybrid architecture, TradingView is NEVER polled in the main Stage-1 loop.
It is called ONLY for:
  (a) The once-daily 09:55 AM (or startup) baseline cache (`average_volume_10d_calc`, `close`, `close[1]`).
  (b) On-demand intraday context (`RSI|5`, `RSI|15`, session `VWAP|5`/`VWAP`) exclusively for
      symbols that already passed Stage-1 live triggers.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

TRADINGVIEW_EGX_SCAN_URL = "https://scanner.tradingview.com/egypt/scan"

_BASELINE_COLUMNS = (
    "name",
    "description",
    "exchange",
    "type",
    "close",
    "close[1]",
    "average_volume_10d_calc",
    "market_cap_basic",
)

_INTRADAY_CONTEXT_COLUMNS = (
    "name",
    "exchange",
    "RSI|5",
    "RSI|15",
    "VWAP|5",
    "VWAP",
)


class DataFetchError(RuntimeError):
    """Raised when a TradingView batch request fails."""


@dataclass(frozen=True)
class BaselineSnapshot:
    """Once-daily baseline data fetched from TradingView for a single EGX symbol."""

    symbol: str
    name: str
    exchange: str
    price: float | None
    prev_close: float | None
    avg_volume_10d: float | None
    market_cap_egp: float | None = None


@dataclass(frozen=True)
class IntradayContext:
    """On-demand intraday technical context fetched from TradingView for Stage-1 winners."""

    symbol: str
    rsi_5m: float | None
    rsi_15m: float | None
    session_vwap: float | None


def _to_float(value: Any) -> float | None:
    """Safely coerce a raw JSON cell value to a finite Python `float` or `None`.

    Algorithm:
    1. Return `None` immediately when `value is None`.
    2. Attempt `float(value)`; catch `TypeError`/`ValueError` and return `None`.
    3. Reject `NaN` and `+/-inf` via `math.isnan()` / `math.isinf()` by returning `None`.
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


def _post_tradingview(
    tickers: list[str],
    columns: tuple[str, ...],
    timeout: float,
) -> dict[str, Any]:
    """Execute a single TradingView EGX scanner POST request and return parsed JSON.

    Algorithm:
    1. Construct the TradingView scanner payload requesting `columns` for
       `["EGX:<SYMBOL>", ...]` in a single batch (`range: [0, len(tickers)]`).
    2. Send `requests.post(TRADINGVIEW_EGX_SCAN_URL, json=payload, timeout=timeout)`.
    3. Convert transport exceptions, HTTP 429 rate limits, non-2xx statuses, or invalid
       JSON bodies into `DataFetchError`.
    """
    payload: dict[str, Any] = {
        "markets": ["egypt"],
        "symbols": {
            "query": {"types": ["stock", "dr"]},
            "tickers": [f"EGX:{t}" for t in tickers],
        },
        "columns": list(columns),
        "range": [0, max(1, len(tickers))],
    }
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            TRADINGVIEW_EGX_SCAN_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        )
    except Exception as exc:
        raise DataFetchError(f"TradingView scanner request failed: {exc}") from exc

    if response.status_code == 429:
        raise DataFetchError("TradingView scanner rate-limited (HTTP 429).")
    if not response.ok:
        raise DataFetchError(
            f"TradingView scanner returned HTTP {response.status_code}: {response.text[:200]}"
        )

    try:
        return response.json()
    except Exception as exc:
        raise DataFetchError(f"Invalid JSON from TradingView scanner: {exc}") from exc


def parse_baseline_response(data: dict[str, Any]) -> list[BaselineSnapshot]:
    """Parse TradingView baseline JSON into `BaselineSnapshot` objects.

    Algorithm:
    1. Read `data["data"]`; return `[]` if missing or not a list.
    2. For each dict item, zip `_BASELINE_COLUMNS` with `item["d"]`.
    3. Filter out non-EGX rows (`exchange != "EGX"`) and non-equity types
       (`type not in {"stock", "dr"}`).
    4. Extract uppercase ticker from `row["name"]` (fallback to `item["s"]` suffix after `":"`).
    5. Coerce `close`, `close[1]`, `average_volume_10d_calc`, and `market_cap_basic`
       via `_to_float()` and return the resulting `list[BaselineSnapshot]`.
    """
    rows = data.get("data")
    if not isinstance(rows, list):
        return []

    snapshots: list[BaselineSnapshot] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        values = item.get("d")
        if not isinstance(values, list) or not values:
            continue

        row = dict(zip(_BASELINE_COLUMNS, values))
        exchange = str(row.get("exchange") or "").strip().upper()
        if exchange and exchange != "EGX":
            continue

        sec_type = str(row.get("type") or "").strip().lower()
        if sec_type and sec_type not in {"stock", "dr"}:
            continue

        raw_name = row.get("name")
        raw_ticker = item.get("s")
        if isinstance(raw_name, str) and raw_name.strip():
            symbol = raw_name.strip().upper()
        elif isinstance(raw_ticker, str) and raw_ticker.strip():
            symbol = raw_ticker.split(":")[-1].strip().upper()
        else:
            continue

        snapshots.append(
            BaselineSnapshot(
                symbol=symbol,
                name=str(row.get("description") or symbol).strip(),
                exchange=exchange or "EGX",
                price=_to_float(row.get("close")),
                prev_close=_to_float(row.get("close[1]")),
                avg_volume_10d=_to_float(row.get("average_volume_10d_calc")),
                market_cap_egp=_to_float(row.get("market_cap_basic")),
            )
        )
    return snapshots


def parse_intraday_context_response(data: dict[str, Any]) -> dict[str, IntradayContext]:
    """Parse TradingView on-demand intraday context JSON into `{symbol: IntradayContext}`.

    Algorithm:
    1. Read `data["data"]`; return `{}` if missing or not a list.
    2. Zip `_INTRADAY_CONTEXT_COLUMNS` (`name`, `exchange`, `RSI|5`, `RSI|15`, `VWAP|5`,
       `VWAP`) with each row's value list `item["d"]`.
    3. Skip non-EGX rows or rows without a ticker symbol.
    4. Extract `rsi_5m` (`RSI|5`), `rsi_15m` (`RSI|15`), and prefer intraday `VWAP|5`
       (falling back to session `VWAP` if `VWAP|5` is `None`).
    5. Store under `result[symbol]` and return the dict.
    """
    rows = data.get("data")
    if not isinstance(rows, list):
        return {}

    result: dict[str, IntradayContext] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        values = item.get("d")
        if not isinstance(values, list) or not values:
            continue

        row = dict(zip(_INTRADAY_CONTEXT_COLUMNS, values))
        exchange = str(row.get("exchange") or "").strip().upper()
        if exchange and exchange != "EGX":
            continue

        raw_name = row.get("name")
        raw_ticker = item.get("s")
        if isinstance(raw_name, str) and raw_name.strip():
            symbol = raw_name.strip().upper()
        elif isinstance(raw_ticker, str) and raw_ticker.strip():
            symbol = raw_ticker.split(":")[-1].strip().upper()
        else:
            continue

        vwap_5m = _to_float(row.get("VWAP|5"))
        vwap_session = _to_float(row.get("VWAP"))
        result[symbol] = IntradayContext(
            symbol=symbol,
            rsi_5m=_to_float(row.get("RSI|5")),
            rsi_15m=_to_float(row.get("RSI|15")),
            session_vwap=vwap_5m if vwap_5m is not None else vwap_session,
        )
    return result


def fetch_baseline_data(
    tickers: Iterable[str],
    timeout: float = 20.0,
) -> list[BaselineSnapshot]:
    """Fetch once-daily 10d average volume and previous close for EGX33 symbols.

    Algorithm:
    1. Deduplicate, uppercase, and sort `tickers`; return `[]` if empty.
    2. Call `_post_tradingview(ticker_list, _BASELINE_COLUMNS, timeout)` in a single batch.
    3. Parse via `parse_baseline_response()`, log the count, and return `list[BaselineSnapshot]`.
    """
    ticker_list = sorted({t.strip().upper() for t in tickers if t.strip()})
    if not ticker_list:
        return []

    data = _post_tradingview(ticker_list, _BASELINE_COLUMNS, timeout=timeout)
    snapshots = parse_baseline_response(data)
    logger.info(
        "Fetched TradingView baseline data for %d/%d EGX33 stocks in single batch.",
        len(snapshots),
        len(ticker_list),
    )
    return snapshots


def fetch_intraday_context(
    symbols: Iterable[str],
    timeout: float = 15.0,
) -> dict[str, IntradayContext]:
    """Fetch on-demand 5m/15m RSI and session VWAP ONLY for Stage-1 passing symbols.

    Algorithm:
    1. Deduplicate, uppercase, and sort `symbols`; return `{}` immediately if empty so
       TradingView is never called when zero stocks pass Stage-1.
    2. Call `_post_tradingview(symbol_list, _INTRADAY_CONTEXT_COLUMNS, timeout)` requesting
       `RSI|5`, `RSI|15`, `VWAP|5`, and `VWAP` (explicitly NOT daily 1D `RSI`).
    3. Parse via `parse_intraday_context_response()`, log the symbol count, and return
       `dict[str, IntradayContext]`.
    """
    symbol_list = sorted({s.strip().upper() for s in symbols if s.strip()})
    if not symbol_list:
        return {}

    data = _post_tradingview(symbol_list, _INTRADAY_CONTEXT_COLUMNS, timeout=timeout)
    context_map = parse_intraday_context_response(data)
    logger.info(
        "Fetched on-demand TradingView intraday context (5m/15m RSI + VWAP) for %d symbol(s).",
        len(context_map),
    )
    return context_map
