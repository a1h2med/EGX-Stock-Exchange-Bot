"""Offline unit tests for TradingView once-daily baseline & on-demand intraday context."""

from unittest.mock import MagicMock, patch

import pytest

from scanner.data_fetcher import (
    DataFetchError,
    fetch_baseline_data,
    fetch_intraday_context,
    parse_baseline_response,
    parse_intraday_context_response,
)


def test_parse_baseline_response_valid_and_edge_cases() -> None:
    payload = {
        "totalCount": 3,
        "data": [
            {
                "s": "EGX:ORAS",
                "d": [
                    "ORAS",
                    "Orascom Construction Plc",
                    "EGX",
                    "stock",
                    705.0,
                    715.0,
                    461172.3,
                    82_000_000_000.0,
                ],
            },
            {
                "s": "NASDAQ:AAPL",
                "d": ["AAPL", "Apple Inc", "NASDAQ", "stock", 200.0, 198.0, 900000.0, 3_000_000_000_000.0],
            },
            {
                "s": "EGX:COMI",
                "d": ["", "CIB", "EGX", "stock", 85.0, None, float("nan"), None],
            },
            {"s": "BAD", "d": []},
        ],
    }

    snaps = parse_baseline_response(payload)
    assert len(snaps) == 2
    assert snaps[0].symbol == "ORAS"
    assert snaps[0].price == 705.0
    assert snaps[0].prev_close == 715.0
    assert snaps[0].avg_volume_10d == 461172.3
    assert snaps[0].market_cap_egp == 82_000_000_000.0

    assert snaps[1].symbol == "COMI"
    assert snaps[1].prev_close is None
    assert snaps[1].avg_volume_10d is None
    assert snaps[1].market_cap_egp is None


def test_parse_intraday_context_prefers_5m_vwap_and_captures_5m_15m_rsi() -> None:
    payload = {
        "totalCount": 2,
        "data": [
            {"s": "EGX:TMGH", "d": ["TMGH", "EGX", 68.1, 57.6, 83.12, 82.95]},
            {"s": "EGX:ADIB", "d": ["ADIB", "EGX", 61.0, 58.5, None, 45.6]},
        ],
    }

    ctx = parse_intraday_context_response(payload)
    assert set(ctx.keys()) == {"TMGH", "ADIB"}
    assert ctx["TMGH"].rsi_5m == 68.1
    assert ctx["TMGH"].rsi_15m == 57.6
    assert ctx["TMGH"].session_vwap == 83.12
    assert ctx["ADIB"].session_vwap == 45.6  # fell back to session VWAP


def test_fetch_intraday_context_requests_5m_15m_rsi_not_daily() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.ok = True
    mock_resp.json.return_value = {"totalCount": 1, "data": []}

    with patch("scanner.data_fetcher.requests.post", return_value=mock_resp) as mock_post:
        fetch_intraday_context(["TMGH"])

    sent = mock_post.call_args.kwargs["json"]
    assert sent["symbols"]["tickers"] == ["EGX:TMGH"]
    assert "RSI|5" in sent["columns"]
    assert "RSI|15" in sent["columns"]
    assert "RSI" not in sent["columns"]  # explicitly NOT daily 1D RSI


def test_fetch_baseline_raises_on_429() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.ok = False
    mock_resp.text = "Too Many Requests"

    with patch("scanner.data_fetcher.requests.post", return_value=mock_resp):
        with pytest.raises(DataFetchError, match="429"):
            fetch_baseline_data(["TMGH"])
