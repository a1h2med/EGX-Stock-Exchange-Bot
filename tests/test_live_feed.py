"""Offline unit tests for Mubasher live quote feed and EGX index context parser."""

from unittest.mock import MagicMock, patch

import pytest

from scanner.live_feed import (
    LiveFeedError,
    LiveQuote,
    fetch_live_quotes,
    fetch_market_context,
    parse_mubasher_constituents,
    parse_mubasher_indices,
)


def test_parse_mubasher_constituents_filters_universe_and_computes_high_pullback() -> None:
    payload = {
        "status": 200,
        "data": [
            {
                "symbol": "ADIB",
                "name": "Abu Dhabi Islamic Bank",
                "last": 45.7,
                "change": 1.2,
                "changePercentage": 2.7,
                "open": 44.8,
                "high": 45.9,
                "low": 44.5,
                "volume": 1_200_000,
                "turnover": 54_800_000.0,
                "priceDate": "2026-12-17",
            },
            {
                "symbol": "FAITA",
                "name": "Faisal USD",
                "last": 1.02,
                "change": 0.0,
                "changePercentage": 0.0,
                "open": 1.02,
                "high": 1.02,
                "low": 1.02,
                "volume": 5000,
                "turnover": 5100.0,
                "priceDate": "2026-12-17",
            },
        ],
    }

    quotes = parse_mubasher_constituents(payload, tickers={"ADIB", "TMGH"})
    assert len(quotes) == 1
    adib = quotes[0]
    assert adib.symbol == "ADIB"
    assert adib.price == 45.7
    assert adib.value_traded_egp == 54_800_000.0
    # (45.9 - 45.7) / 45.9 * 100 = 0.436%
    assert adib.distance_from_high_pct == pytest.approx(0.436, abs=0.01)


def test_parse_mubasher_indices_extracts_egx30_and_egx33() -> None:
    payload = {
        "status": 200,
        "data": {
            "indices": [
                {"code": "EGX30", "value": 50029.36, "changePercentage": 2.09},
                {"code": "SHARIAH", "value": 5965.37, "changePercentage": 1.66},
                {"code": "EGX70 EWI", "value": 15981.17, "changePercentage": -0.82},
            ]
        },
    }
    ctx = parse_mubasher_indices(payload)
    assert ctx.egx30_change_pct == 2.09
    assert ctx.egx33_change_pct == 1.66
    assert ctx.egx30_value == 50029.36
    assert ctx.egx33_value == 5965.37


def test_fetch_live_quotes_raises_on_429() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.ok = False
    mock_resp.text = "rate limited"

    with patch("scanner.live_feed.requests.get", return_value=mock_resp):
        with pytest.raises(LiveFeedError, match="429"):
            fetch_live_quotes(tickers={"ADIB"})


def test_fetch_market_context_degrades_gracefully_on_error() -> None:
    with patch("scanner.live_feed.requests.get", side_effect=RuntimeError("timeout")):
        ctx = fetch_market_context()
    assert ctx.egx30_change_pct is None
    assert ctx.egx33_change_pct is None


def test_live_quote_distance_from_high_clamped_non_negative() -> None:
    q = LiveQuote("TMGH", "TMGH", 101.0, 99.0, 100.0, 98.5, 2.0, 1000.0, 101_000.0)
    assert q.distance_from_high_pct == 0.0
