"""Rate limiting with Redis as the shared store and an in-process fallback.

Fixed-window counters keyed by window bucket: the bucket is part of the key,
so the counter cannot leak across windows even if EXPIRE is lost. Redis is the
source of truth when reachable; if it is down the limiter degrades to a local
counter rather than failing requests open.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Protocol

from app.core.logging import get_logger

log = get_logger("app.ratelimit")


@dataclass(slots=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_after: float
    backend: str

    def headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(int(math.ceil(self.reset_after))),
            "X-RateLimit-Backend": self.backend,
        }


class Backend(Protocol):
    name: str

    async def incr(self, key: str, window_seconds: int) -> tuple[int, float]: ...


class MemoryBackend:
    name = "memory"

    def __init__(self) -> None:
        self._counters: dict[str, tuple[int, float]] = {}
        self._lock = asyncio.Lock()

    async def incr(self, key: str, window_seconds: int) -> tuple[int, float]:
        now = time.monotonic()
        async with self._lock:
            if len(self._counters) > 4096:
                self._counters = {
                    k: v for k, v in self._counters.items() if v[1] > now
                }
            count, expires = self._counters.get(key, (0, now + window_seconds))
            if expires <= now:
                count, expires = 0, now + window_seconds
            count += 1
            self._counters[key] = (count, expires)
            return count, max(0.0, expires - now)


class RedisBackend:
    name = "redis"

    def __init__(self, client) -> None:
        self._client = client

    async def incr(self, key: str, window_seconds: int) -> tuple[int, float]:
        pipe = self._client.pipeline()
        pipe.incr(key)
        pipe.ttl(key)
        count, ttl = await pipe.execute()
        if ttl is None or int(ttl) < 0:
            await self._client.expire(key, window_seconds + 1)
            ttl = window_seconds
        return int(count), float(ttl)


class RateLimiter:
    def __init__(
        self,
        *,
        enabled: bool = True,
        redis_client=None,
        backend: Backend | None = None,
    ) -> None:
        self.enabled = enabled
        self._redis_client = redis_client
        self._redis_backend = RedisBackend(redis_client) if redis_client else None
        self._memory = MemoryBackend()
        self._active: Backend = backend or self._redis_backend or self._memory
        self._redis_failed = False

    @property
    def backend_name(self) -> str:
        return self._active.name

    async def check(
        self,
        *,
        scope: str,
        identity: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        if not self.enabled or limit <= 0:
            return RateLimitResult(True, limit or 0, limit or 0, 0.0, self.backend_name)
        bucket = int(time.time() // window_seconds)
        key = f"inferscale:rl:{scope}:{identity}:{bucket}"
        try:
            count, reset_after = await self._active.incr(key, window_seconds)
        except Exception as exc:  # noqa: BLE001 - never fail a request because Redis blinked
            if not self._redis_failed:
                log.warning(
                    "rate_limit_backend_degraded",
                    extra={"backend": self._active.name, "error": type(exc).__name__},
                )
                self._redis_failed = True
            self._active = self._memory
            count, reset_after = await self._memory.incr(key, window_seconds)
        return RateLimitResult(
            allowed=count <= limit,
            limit=limit,
            remaining=max(0, limit - count),
            reset_after=reset_after,
            backend=self._active.name,
        )

    async def close(self) -> None:
        if self._redis_client is not None:
            try:
                await self._redis_client.aclose()
            except Exception:  # noqa: BLE001
                pass
