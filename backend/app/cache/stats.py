"""Cache counters.

Every number the dashboard shows comes from here, and every number here comes
from a real lookup. Counters live in the same key/value store as the entries,
so with Redis they survive a restart and are shared by every replica; with the
in-process store they die with the process, which `backend` reports.

Definitions, stated once so the dashboard cannot drift from them:

* `lookups` = hits + misses. A miss is a request that reached a provider after
  the cache was consulted.
* `hit_rate` = hits / lookups. Requests the guards refused are not lookups;
  they are counted separately as `bypasses`, so a cache turned off by a guard
  can never look like a working cache with a low hit rate.
* `coverage` = lookups / (lookups + bypasses): how much traffic the cache was
  even allowed to see.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.cache.kv import KV

_COUNTERS = (
    "exact_hits",
    "semantic_hits",
    "misses",
    "bypasses",
    "stores_exact",
    "stores_semantic",
    "invalidations",
    "entries_invalidated",
    "guard_rejections",
    "similarity_sum",
    "similarity_count",
    "latency_saved_ms",
    "lookup_ms_sum",
    "lookup_count",
)


@dataclass(slots=True)
class CacheStats:
    kv: KV
    prefix: str = "inferscale:cache"

    @property
    def backend(self) -> str:
        return self.kv.name

    def _counter(self, name: str) -> str:
        return f"{self.prefix}:stats:{name}"

    def _reason_key(self, kind: str, reason: str) -> str:
        return f"{self.prefix}:stats:{kind}:{reason}"

    def _reason_registry(self, kind: str) -> str:
        return f"{self.prefix}:stats:reasons:{kind}"

    async def _bump(self, name: str, amount: int = 1) -> None:
        await self.kv.incrby(self._counter(name), amount)

    async def _bump_reason(self, kind: str, reason: str, amount: int = 1) -> None:
        await self.kv.incrby(self._reason_key(kind, reason), amount)
        await self.kv.sadd(self._reason_registry(kind), reason)

    # -- recording -----------------------------------------------------
    async def record_hit(
        self,
        kind: str,
        *,
        similarity: float | None = None,
        latency_saved_ms: float | None = None,
        lookup_ms: float | None = None,
    ) -> None:
        await self._bump("exact_hits" if kind == "exact" else "semantic_hits")
        if similarity is not None:
            await self.kv.incrbyfloat(self._counter("similarity_sum"), float(similarity))
            await self._bump("similarity_count")
        if latency_saved_ms is not None:
            await self.kv.incrbyfloat(self._counter("latency_saved_ms"), float(latency_saved_ms))
        if lookup_ms is not None:
            await self.kv.incrbyfloat(self._counter("lookup_ms_sum"), float(lookup_ms))
            await self._bump("lookup_count")

    async def record_miss(self, *, lookup_ms: float | None = None) -> None:
        await self._bump("misses")
        if lookup_ms is not None:
            await self.kv.incrbyfloat(self._counter("lookup_ms_sum"), float(lookup_ms))
            await self._bump("lookup_count")

    async def record_bypass(self, reason: str) -> None:
        await self._bump("bypasses")
        await self._bump_reason("bypass", reason)

    async def record_guard_rejection(self, reason: str) -> None:
        await self._bump("guard_rejections")
        await self._bump_reason("reject", reason)

    async def record_store(self, kind: str) -> None:
        await self._bump("stores_exact" if kind == "exact" else "stores_semantic")

    async def record_invalidation(self, entries: int) -> None:
        await self._bump("invalidations")
        await self._bump("entries_invalidated", max(0, entries))

    # -- reading -------------------------------------------------------
    async def _read(self, name: str) -> float:
        raw = await self.kv.get(self._counter(name))
        try:
            return float(raw) if raw is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    async def _read_reasons(self, kind: str) -> dict[str, int]:
        reasons = await self.kv.smembers(self._reason_registry(kind))
        if not reasons:
            return {}
        values = await self.kv.mget([self._reason_key(kind, reason) for reason in reasons])
        result: dict[str, int] = {}
        for reason, raw in zip(reasons, values, strict=False):
            try:
                result[reason] = int(float(raw)) if raw is not None else 0
            except (TypeError, ValueError):
                result[reason] = 0
        return dict(sorted(result.items(), key=lambda item: item[1], reverse=True))

    async def snapshot(self) -> dict[str, Any]:
        values = {name: await self._read(name) for name in _COUNTERS}
        exact_hits = int(values["exact_hits"])
        semantic_hits = int(values["semantic_hits"])
        hits = exact_hits + semantic_hits
        misses = int(values["misses"])
        bypasses = int(values["bypasses"])
        lookups = hits + misses
        similarity_count = int(values["similarity_count"])
        lookup_count = int(values["lookup_count"])
        return {
            "backend": self.backend,
            "exact_hits": exact_hits,
            "semantic_hits": semantic_hits,
            "hits": hits,
            "misses": misses,
            "lookups": lookups,
            "bypasses": bypasses,
            "hit_rate": round(hits / lookups, 4) if lookups else 0.0,
            "coverage": round(lookups / (lookups + bypasses), 4) if lookups + bypasses else 0.0,
            "stores": {
                "exact": int(values["stores_exact"]),
                "semantic": int(values["stores_semantic"]),
            },
            "invalidations": int(values["invalidations"]),
            "entries_invalidated": int(values["entries_invalidated"]),
            "guard_rejections": int(values["guard_rejections"]),
            "avg_semantic_similarity": round(values["similarity_sum"] / similarity_count, 4)
            if similarity_count
            else None,
            "latency_saved_ms": round(values["latency_saved_ms"], 2),
            "avg_lookup_ms": round(values["lookup_ms_sum"] / lookup_count, 2)
            if lookup_count
            else None,
            "bypass_reasons": await self._read_reasons("bypass"),
            "guard_rejection_reasons": await self._read_reasons("reject"),
            "generated_at": time.time(),
        }

    async def reset(self) -> None:
        keys = [self._counter(name) for name in _COUNTERS]
        for kind in ("bypass", "reject"):
            reasons = await self.kv.smembers(self._reason_registry(kind))
            keys.extend(self._reason_key(kind, reason) for reason in reasons)
            keys.append(self._reason_registry(kind))
        await self.kv.delete(*keys)
