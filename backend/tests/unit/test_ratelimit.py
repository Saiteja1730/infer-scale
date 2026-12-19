import asyncio

import pytest

from app.ratelimit.limiter import RateLimiter


@pytest.mark.asyncio
async def test_memory_backend_allows_then_blocks():
    limiter = RateLimiter(enabled=True)
    results = [
        await limiter.check(scope="t", identity="u1", limit=3, window_seconds=60)
        for _ in range(4)
    ]
    assert [r.allowed for r in results] == [True, True, True, False]
    assert results[-1].remaining == 0
    assert results[-1].backend == "memory"


@pytest.mark.asyncio
async def test_limits_are_per_identity():
    limiter = RateLimiter(enabled=True)
    await limiter.check(scope="t", identity="a", limit=1, window_seconds=60)
    second_a = await limiter.check(scope="t", identity="a", limit=1, window_seconds=60)
    other_b = await limiter.check(scope="t", identity="b", limit=1, window_seconds=60)
    assert not second_a.allowed
    assert other_b.allowed


@pytest.mark.asyncio
async def test_window_rolls_over():
    limiter = RateLimiter(enabled=True)
    first = await limiter.check(scope="t", identity="u", limit=1, window_seconds=1)
    blocked = await limiter.check(scope="t", identity="u", limit=1, window_seconds=1)
    assert first.allowed and not blocked.allowed
    await asyncio.sleep(1.05)
    after = await limiter.check(scope="t", identity="u", limit=1, window_seconds=1)
    assert after.allowed


@pytest.mark.asyncio
async def test_disabled_limiter_always_allows():
    limiter = RateLimiter(enabled=False)
    for _ in range(5):
        result = await limiter.check(scope="t", identity="u", limit=1, window_seconds=60)
        assert result.allowed


class BrokenRedis:
    def pipeline(self):
        raise ConnectionError("redis is down")

    async def expire(self, *args, **kwargs):
        raise ConnectionError("redis is down")


@pytest.mark.asyncio
async def test_redis_failure_falls_back_to_memory_instead_of_failing_open():
    limiter = RateLimiter(enabled=True, redis_client=BrokenRedis())
    results = [
        await limiter.check(scope="t", identity="u", limit=2, window_seconds=60)
        for _ in range(3)
    ]
    assert [r.allowed for r in results] == [True, True, False]
    assert results[-1].backend == "memory"
