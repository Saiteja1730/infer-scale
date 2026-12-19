"""Small key/value contract shared by the exact cache and the counters.

Two implementations: a real Redis client, and an in-process store used when
Redis is not configured (tests, and a laptop without Redis running). The
backend in use is always reported through `name`, so a dashboard can never
show Redis numbers that came from a dict.
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol


class KV(Protocol):
    name: str

    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl: int | None = None) -> None: ...
    async def mget(self, keys: list[str]) -> list[str | None]: ...
    async def delete(self, *keys: str) -> int: ...
    async def sadd(self, key: str, *members: str) -> int: ...
    async def srem(self, key: str, *members: str) -> int: ...
    async def smembers(self, key: str) -> set[str]: ...
    async def expire(self, key: str, ttl: int) -> bool: ...
    async def incrby(self, key: str, amount: int = 1) -> int: ...
    async def incrbyfloat(self, key: str, amount: float) -> float: ...
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...


class RedisKV:
    """Thin adapter over redis.asyncio so the cache only sees this contract."""

    name = "redis"

    def __init__(self, client) -> None:
        self._client = client

    async def get(self, key: str) -> str | None:
        return await self._client.get(key)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        await self._client.set(key, value, ex=ttl)

    async def mget(self, keys: list[str]) -> list[str | None]:
        if not keys:
            return []
        return list(await self._client.mget(keys))

    async def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        return int(await self._client.delete(*keys))

    async def sadd(self, key: str, *members: str) -> int:
        if not members:
            return 0
        return int(await self._client.sadd(key, *members))

    async def srem(self, key: str, *members: str) -> int:
        if not members:
            return 0
        return int(await self._client.srem(key, *members))

    async def smembers(self, key: str) -> set[str]:
        return set(await self._client.smembers(key))

    async def expire(self, key: str, ttl: int) -> bool:
        return bool(await self._client.expire(key, ttl))

    async def incrby(self, key: str, amount: int = 1) -> int:
        return int(await self._client.incrby(key, amount))

    async def incrbyfloat(self, key: str, amount: float) -> float:
        return float(await self._client.incrbyfloat(key, amount))

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:  # noqa: BLE001 - a dead socket is a "no", not a crash
            return False

    async def close(self) -> None:
        await self._client.aclose()


class MemoryKV:
    """Process-local KV with the same semantics, including TTL.

    Used only when Redis is not configured. Counters and entries then live and
    die with the process, which `name` reports so nothing pretends otherwise.
    """

    name = "memory"

    def __init__(self) -> None:
        self._values: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}
        self._expiry: dict[str, float] = {}
        self._lock = asyncio.Lock()

    def _expired(self, key: str) -> bool:
        deadline = self._expiry.get(key)
        if deadline is None:
            return False
        if deadline > time.monotonic():
            return False
        self._values.pop(key, None)
        self._sets.pop(key, None)
        self._expiry.pop(key, None)
        return True

    async def get(self, key: str) -> str | None:
        async with self._lock:
            self._expired(key)
            return self._values.get(key)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        async with self._lock:
            self._values[key] = value
            if ttl is not None:
                self._expiry[key] = time.monotonic() + ttl
            else:
                self._expiry.pop(key, None)

    async def mget(self, keys: list[str]) -> list[str | None]:
        async with self._lock:
            return [None if self._expired(key) else self._values.get(key) for key in keys]

    async def delete(self, *keys: str) -> int:
        removed = 0
        async with self._lock:
            for key in keys:
                hit = self._values.pop(key, None) is not None
                hit = self._sets.pop(key, None) is not None or hit
                self._expiry.pop(key, None)
                removed += 1 if hit else 0
        return removed

    async def sadd(self, key: str, *members: str) -> int:
        async with self._lock:
            self._expired(key)
            bucket = self._sets.setdefault(key, set())
            before = len(bucket)
            bucket.update(members)
            return len(bucket) - before

    async def srem(self, key: str, *members: str) -> int:
        async with self._lock:
            bucket = self._sets.get(key)
            if not bucket:
                return 0
            removed = 0
            for member in members:
                if member in bucket:
                    bucket.discard(member)
                    removed += 1
            return removed

    async def smembers(self, key: str) -> set[str]:
        async with self._lock:
            self._expired(key)
            return set(self._sets.get(key, set()))

    async def expire(self, key: str, ttl: int) -> bool:
        async with self._lock:
            if key not in self._values and key not in self._sets:
                return False
            self._expiry[key] = time.monotonic() + ttl
            return True

    async def incrby(self, key: str, amount: int = 1) -> int:
        async with self._lock:
            current = int(self._values.get(key, "0") or 0)
            current += amount
            self._values[key] = str(current)
            return current

    async def incrbyfloat(self, key: str, amount: float) -> float:
        async with self._lock:
            current = float(self._values.get(key, "0") or 0.0)
            current += amount
            self._values[key] = repr(current)
            return current

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._values.clear()
        self._sets.clear()
        self._expiry.clear()
