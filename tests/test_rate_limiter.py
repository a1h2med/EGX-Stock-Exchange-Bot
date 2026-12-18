"""Offline unit tests for per-symbol cooldown and daily Gemini quota guard."""

from datetime import datetime, timedelta

from scanner.market_hours import CAIRO_TZ
from scanner.rate_limiter import QuotaAndCooldownGuard


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: int) -> None:
        self.now += timedelta(**kwargs)


def test_symbol_cooldown_enforced_and_expires() -> None:
    clock = FakeClock(datetime(2026, 12, 16, 10, 15, tzinfo=CAIRO_TZ))
    guard = QuotaAndCooldownGuard(cooldown_minutes=30, max_daily_calls=30, clock=clock)

    assert guard.can_analyze("COMI")[0] is True
    guard.record_call("COMI")

    # Blocked within 30 minutes (case-insensitive)
    clock.advance(minutes=10)
    allowed, reason = guard.can_analyze("comi")
    assert allowed is False
    assert "cooldown" in reason

    # Different symbol is still allowed
    assert guard.can_analyze("TMGH")[0] is True

    # After 30 minutes total elapsed, COMI is allowed again
    clock.advance(minutes=20)
    assert guard.can_analyze("COMI")[0] is True


def test_daily_cap_and_midnight_reset() -> None:
    clock = FakeClock(datetime(2026, 12, 16, 10, 0, tzinfo=CAIRO_TZ))
    guard = QuotaAndCooldownGuard(cooldown_minutes=30, max_daily_calls=30, clock=clock)

    for i in range(30):
        sym = f"SYM{i}"
        assert guard.can_analyze(sym)[0] is True
        guard.record_call(sym)

    assert guard.remaining_daily_calls() == 0
    allowed, reason = guard.can_analyze("NEW_SYM")
    assert allowed is False
    assert "daily Gemini cap" in reason

    # Next Cairo calendar day resets quota and cooldowns
    clock.advance(days=1)
    assert guard.remaining_daily_calls() == 30
    assert guard.can_analyze("SYM0")[0] is True
