"""Offline unit tests for the 5-10 minute live momentum tracker."""

from datetime import datetime, timedelta

from scanner.live_feed import LiveQuote
from scanner.market_hours import CAIRO_TZ
from scanner.momentum import MomentumTracker


def _quote(price: float, volume: float) -> LiveQuote:
    return LiveQuote(
        symbol="ETEL",
        name="Telecom Egypt",
        price=price,
        open=price,
        high=price,
        low=price,
        change_pct=1.5,
        volume=volume,
        value_traded_egp=price * volume,
    )


T0 = datetime(2026, 12, 16, 11, 0, tzinfo=CAIRO_TZ)
AVG_VOL = 2_700_000.0


def _feed(tracker: MomentumTracker, points: list[tuple[int, float, float]]) -> None:
    for minute, price, vol in points:
        tracker.update([_quote(price, vol)], T0 + timedelta(minutes=minute))


def test_needs_at_least_five_minutes_of_history() -> None:
    tracker = MomentumTracker()
    _feed(tracker, [(0, 100.0, 100_000), (2, 100.5, 120_000), (4, 101.0, 150_000)])
    now = T0 + timedelta(minutes=4)
    assert tracker.evaluate(_quote(101.0, 150_000), now, avg_volume_10d=AVG_VOL) is None


def test_uses_oldest_sample_within_ten_minutes() -> None:
    tracker = MomentumTracker()
    _feed(
        tracker,
        [
            (0, 99.0, 50_000),
            (2, 100.0, 100_000),
            (4, 100.2, 120_000),
            (6, 100.4, 150_000),
            (8, 100.6, 200_000),
            (10, 100.8, 260_000),
            (12, 101.2, 400_000),
        ],
    )
    now = T0 + timedelta(minutes=12)
    sig = tracker.evaluate(_quote(101.2, 400_000), now, avg_volume_10d=AVG_VOL)
    assert sig is not None
    assert sig.window_minutes == 10.0
    assert sig.price_then == 100.0
    assert sig.jump_pct == 1.2
    assert sig.window_volume == 300_000
    assert sig.expected_window_volume == 100_000
    assert sig.volume_ratio == 3.0


def test_history_resets_on_new_day_and_volume_drop() -> None:
    tracker = MomentumTracker()
    _feed(tracker, [(0, 100.0, 100_000), (6, 101.5, 400_000)])
    assert tracker.evaluate(_quote(101.5, 400_000), T0 + timedelta(minutes=6), avg_volume_10d=AVG_VOL) is not None

    tracker.update([_quote(101.0, 10_000)], T0 + timedelta(minutes=8))
    assert tracker.evaluate(_quote(101.0, 10_000), T0 + timedelta(minutes=8), avg_volume_10d=AVG_VOL) is None

    next_day = T0 + timedelta(days=1)
    tracker.update([_quote(102.0, 500_000)], next_day)
    assert tracker.evaluate(_quote(102.0, 500_000), next_day, avg_volume_10d=AVG_VOL) is None


def test_missing_average_volume_gives_no_ratio() -> None:
    tracker = MomentumTracker()
    tracker.update([_quote(100.0, 100_000)], T0)
    now = T0 + timedelta(minutes=6)
    tracker.update([_quote(101.0, 200_000)], now)
    sig = tracker.evaluate(_quote(101.0, 200_000), now, avg_volume_10d=None)
    assert sig is not None
    assert sig.volume_ratio is None
