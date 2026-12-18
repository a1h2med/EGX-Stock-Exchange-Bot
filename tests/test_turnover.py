"""Offline unit tests for pre-market turnover baseline cache and dynamic pace."""

import logging
from datetime import datetime

import pytest

from scanner.data_fetcher import BaselineSnapshot
from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ
from scanner.turnover import (
    TurnoverBaselineCache,
    compute_elapsed_session,
    compute_live_turnover,
)


def _baseline(
    symbol: str = "TMGH",
    price: float | None = 85.0,
    prev_close: float | None = 84.0,
    avg_vol: float | None = 1_000_000.0,
    market_cap: float | None = 10_000_000_000.0,
) -> BaselineSnapshot:
    return BaselineSnapshot(
        symbol=symbol,
        name=symbol,
        exchange="EGX",
        price=price,
        prev_close=prev_close,
        avg_volume_10d=avg_vol,
        market_cap_egp=market_cap,
    )


def _quote(
    symbol: str = "TMGH",
    price: float | None = 85.0,
    volume: float | None = 100_000.0,
    value_traded: float | None = 8_500_000.0,
) -> LiveQuote:
    return LiveQuote(
        symbol=symbol,
        name=symbol,
        price=price,
        open=84.0,
        high=85.5,
        low=83.5,
        change_pct=1.2,
        volume=volume,
        value_traded_egp=value_traded,
    )


def test_elapsed_session_clamped_to_20_through_270_minutes() -> None:
    mins, ratio = compute_elapsed_session(datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ))
    assert mins == 20.0
    assert ratio == pytest.approx(20.0 / 270.0)

    mins, ratio = compute_elapsed_session(datetime(2026, 12, 17, 10, 5, tzinfo=CAIRO_TZ))
    assert mins == 20.0

    mins, ratio = compute_elapsed_session(datetime(2026, 12, 17, 10, 20, tzinfo=CAIRO_TZ))
    assert mins == 20.0

    mins, ratio = compute_elapsed_session(datetime(2026, 12, 17, 12, 15, tzinfo=CAIRO_TZ))
    assert mins == 135.0
    assert ratio == pytest.approx(0.5)

    mins, ratio = compute_elapsed_session(datetime(2026, 12, 17, 15, 0, tzinfo=CAIRO_TZ))
    assert mins == 270.0
    assert ratio == pytest.approx(1.0)


def test_premarket_uses_close_midsession_uses_prev_close_and_caches_avg_volume() -> None:
    cache = TurnoverBaselineCache()
    snap = _baseline(symbol="TMGH", price=90.0, prev_close=80.0, avg_vol=1_000_000.0)

    premarket_dt = datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ)
    assert cache.refresh_from_snapshots([snap], premarket_dt) == 1
    assert cache.get_baseline("TMGH") == pytest.approx(90_000_000.0)
    assert cache.get_avg_volume_10d("TMGH") == pytest.approx(1_000_000.0)
    assert cache.needs_refresh(premarket_dt) is False

    midsession_dt = datetime(2026, 12, 17, 11, 0, tzinfo=CAIRO_TZ)
    cache.refresh_from_snapshots([snap], midsession_dt)
    assert cache.get_baseline("TMGH") == pytest.approx(80_000_000.0)


def test_missing_or_zero_baseline_logs_warning_and_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    cache = TurnoverBaselineCache()
    bad_zero = _baseline(symbol="ZERO", avg_vol=0.0)
    bad_none = _baseline(symbol="NONE", avg_vol=None)
    good = _baseline(symbol="TMGH", price=80.0, prev_close=80.0, avg_vol=1_000_000.0)

    dt = datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ)
    with caplog.at_level(logging.WARNING):
        count = cache.refresh_from_snapshots([bad_zero, bad_none, good], dt)

    assert count == 1
    assert "ZERO" in caplog.text
    assert "NONE" in caplog.text

    metrics = cache.evaluate(
        _quote(symbol="ZERO", value_traded=1_200_000.0),
        datetime(2026, 12, 17, 12, 15, tzinfo=CAIRO_TZ),
    )
    assert metrics is not None
    assert metrics.current_turnover_egp == 1_200_000.0
    assert metrics.expected_turnover_egp is None
    assert metrics.relative_turnover_ratio is None


def test_live_turnover_prefers_value_traded_and_falls_back_to_volume_times_price() -> None:
    assert compute_live_turnover(_quote(value_traded=4_200_000.0, volume=10.0, price=10.0)) == 4_200_000.0
    assert compute_live_turnover(_quote(value_traded=None, volume=50_000.0, price=20.0)) == 1_000_000.0
    assert compute_live_turnover(_quote(value_traded=None, volume=None, price=20.0)) is None


def test_dynamic_relative_turnover_ratio_calculation() -> None:
    cache = TurnoverBaselineCache()
    cache.refresh_from_snapshots(
        [_baseline(symbol="TMGH", price=10.0, prev_close=10.0, avg_vol=1_000_000.0)],
        datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ),
    )

    metrics = cache.evaluate(
        _quote(symbol="TMGH", value_traded=10_000_000.0),
        datetime(2026, 12, 17, 12, 15, tzinfo=CAIRO_TZ),
    )
    assert metrics is not None
    assert metrics.expected_turnover_egp == pytest.approx(5_000_000.0)
    assert metrics.relative_turnover_ratio == pytest.approx(2.0)
    assert metrics.market_cap_egp == pytest.approx(10_000_000_000.0)
    assert metrics.turnover_to_mcap_pct == pytest.approx(0.1)


def test_missing_or_zero_market_cap_skips_ratio_gracefully() -> None:
    cache = TurnoverBaselineCache()
    cache.refresh_from_snapshots(
        [
            _baseline(symbol="NOMCAP", price=10.0, prev_close=10.0, avg_vol=1_000_000.0, market_cap=None),
            _baseline(symbol="ZEROCAP", price=10.0, prev_close=10.0, avg_vol=1_000_000.0, market_cap=0.0),
        ],
        datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ),
    )
    assert cache.get_market_cap("NOMCAP") is None
    assert cache.get_market_cap("ZEROCAP") is None

    dt = datetime(2026, 12, 17, 12, 15, tzinfo=CAIRO_TZ)
    m1 = cache.evaluate(_quote(symbol="NOMCAP", value_traded=10_000_000.0), dt)
    m2 = cache.evaluate(_quote(symbol="ZEROCAP", value_traded=10_000_000.0), dt)
    assert m1 is not None and m1.market_cap_egp is None and m1.turnover_to_mcap_pct is None
    assert m2 is not None and m2.market_cap_egp is None and m2.turnover_to_mcap_pct is None
    assert m1.relative_turnover_ratio == pytest.approx(2.0)
