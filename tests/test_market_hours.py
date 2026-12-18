"""Offline unit tests for EGX market hours, ORH window, and 13:45 / 14:10 T+0 cutoffs."""

from datetime import datetime

from scanner.market_hours import (
    CAIRO_TZ,
    is_buy_alert_window,
    is_egx_market_open,
    is_eod_exit_time,
    is_opening_range_window,
    is_premarket_cache_window,
    next_market_open,
    seconds_until_next_open,
)


def test_market_open_sunday_through_thursday() -> None:
    assert is_egx_market_open(datetime(2026, 12, 13, 10, 0, tzinfo=CAIRO_TZ)) is True
    assert is_egx_market_open(datetime(2026, 12, 13, 12, 15, tzinfo=CAIRO_TZ)) is True
    assert is_egx_market_open(datetime(2026, 12, 13, 14, 30, tzinfo=CAIRO_TZ)) is True
    assert is_egx_market_open(datetime(2026, 12, 17, 10, 0, tzinfo=CAIRO_TZ)) is True
    assert is_egx_market_open(datetime(2026, 12, 17, 14, 30, tzinfo=CAIRO_TZ)) is True


def test_market_closed_before_open_after_close_and_weekend() -> None:
    assert is_egx_market_open(datetime(2026, 12, 13, 9, 59, tzinfo=CAIRO_TZ)) is False
    assert is_egx_market_open(datetime(2026, 12, 13, 14, 31, tzinfo=CAIRO_TZ)) is False
    assert is_egx_market_open(datetime(2026, 12, 18, 11, 0, tzinfo=CAIRO_TZ)) is False
    assert is_egx_market_open(datetime(2026, 12, 19, 11, 0, tzinfo=CAIRO_TZ)) is False


def test_next_market_open_transitions() -> None:
    thu_after = datetime(2026, 12, 17, 15, 0, tzinfo=CAIRO_TZ)
    expected_sun = datetime(2026, 12, 20, 10, 0, tzinfo=CAIRO_TZ)
    assert next_market_open(thu_after) == expected_sun

    mon_before = datetime(2026, 12, 14, 8, 0, tzinfo=CAIRO_TZ)
    expected_mon = datetime(2026, 12, 14, 10, 0, tzinfo=CAIRO_TZ)
    assert next_market_open(mon_before) == expected_mon
    assert seconds_until_next_open(mon_before) == 7200.0

    mon_open = datetime(2026, 12, 14, 11, 30, tzinfo=CAIRO_TZ)
    assert next_market_open(mon_open) == mon_open
    assert seconds_until_next_open(mon_open) == 0.0


def test_premarket_orh_buy_cutoff_and_eod_windows() -> None:
    # Pre-market cache window (>= 09:55)
    assert is_premarket_cache_window(datetime(2026, 12, 17, 9, 54, tzinfo=CAIRO_TZ)) is False
    assert is_premarket_cache_window(datetime(2026, 12, 17, 9, 55, tzinfo=CAIRO_TZ)) is True
    assert is_premarket_cache_window(datetime(2026, 12, 18, 10, 0, tzinfo=CAIRO_TZ)) is False

    # Opening Range High window (10:00 <= t < 10:20)
    assert is_opening_range_window(datetime(2026, 12, 17, 9, 59, tzinfo=CAIRO_TZ)) is False
    assert is_opening_range_window(datetime(2026, 12, 17, 10, 0, tzinfo=CAIRO_TZ)) is True
    assert is_opening_range_window(datetime(2026, 12, 17, 10, 19, tzinfo=CAIRO_TZ)) is True
    assert is_opening_range_window(datetime(2026, 12, 17, 10, 20, tzinfo=CAIRO_TZ)) is False

    # BUY alert window (10:20 <= t <= 13:45)
    assert is_buy_alert_window(datetime(2026, 12, 17, 10, 19, tzinfo=CAIRO_TZ)) is False
    assert is_buy_alert_window(datetime(2026, 12, 17, 10, 20, tzinfo=CAIRO_TZ)) is True
    assert is_buy_alert_window(datetime(2026, 12, 17, 13, 45, tzinfo=CAIRO_TZ)) is True
    assert is_buy_alert_window(datetime(2026, 12, 17, 13, 46, tzinfo=CAIRO_TZ)) is False

    # EOD close reminder (>= 14:10)
    assert is_eod_exit_time(datetime(2026, 12, 17, 14, 9, tzinfo=CAIRO_TZ)) is False
    assert is_eod_exit_time(datetime(2026, 12, 17, 14, 10, tzinfo=CAIRO_TZ)) is True
