"""Offline unit tests for 10:00-10:20 AM Opening Range High (ORH) tracker."""

from datetime import datetime

from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ
from scanner.opening_range import OpeningRangeTracker


def _q(symbol: str, price: float, high: float) -> LiveQuote:
    return LiveQuote(symbol, symbol, price, 80.0, high, 79.0, 1.5, 100_000.0, 8_000_000.0)


def test_records_highest_price_during_10_00_to_10_20_and_freezes_after() -> None:
    tracker = OpeningRangeTracker()
    day = datetime(2026, 12, 17, 10, 2, tzinfo=CAIRO_TZ)
    tracker.update([_q("TMGH", 82.0, 82.5)], day)
    assert tracker.get_orh("TMGH", day) == 82.5

    # Higher high at 10:15 updates ORH
    t_1015 = datetime(2026, 12, 17, 10, 15, tzinfo=CAIRO_TZ)
    tracker.update([_q("TMGH", 83.2, 83.5)], t_1015)
    assert tracker.get_orh("TMGH", t_1015) == 83.5

    # After 10:20, new highs must NOT change recorded ORH
    t_1025 = datetime(2026, 12, 17, 10, 25, tzinfo=CAIRO_TZ)
    tracker.update([_q("TMGH", 86.0, 86.5)], t_1025)
    assert tracker.get_orh("TMGH", t_1025) == 83.5


def test_resets_on_new_cairo_day() -> None:
    tracker = OpeningRangeTracker()
    day1 = datetime(2026, 12, 16, 10, 10, tzinfo=CAIRO_TZ)
    day2 = datetime(2026, 12, 17, 10, 25, tzinfo=CAIRO_TZ)

    tracker.update([_q("TMGH", 82.0, 82.5)], day1)
    assert tracker.get_orh("TMGH", day1) == 82.5
    assert tracker.get_orh("TMGH", day2) is None
