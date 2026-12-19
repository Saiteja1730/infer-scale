"""The exact-match cache.

A key is a SHA-256 over the canonical request (see `keys.py`). Redis holds the
entry under that key with a TTL, plus two index sets — one per scope, one per
conversation — so a user or a conversation can be invalidated without scanning
the keyspace.

The stored value is the whole answer with its provenance: which provider and
model produced it, whether it was simulated, what it cost in tokens, how long
it took, and when it expires. A hit therefore reports the truth about the
request that produced it rather than presenting cached text as a fresh
generation.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from app.cache.kv import KV

ENTRY_VERSION = 1


@dataclass(slots=True)
class CacheEntry:
    """One stored answer."""

    key: str
    kind: str
    scope: str
    query: str
    response: str
    model: str
    provider: str
    simulated: bool
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    created_at: float = 0.0
    expires_at: float = 0.0
    params_hash: str = ""
    system_hash: str = ""
    context_hash: str = ""
    conversation_id: str | None = None
    turn_depth: int = 0
    hits: int = 0
    version: int = ENTRY_VERSION

    def ttl_remaining(self, now: float | None = None) -> float:
        return max(0.0, self.expires_at - (now if now is not None else time.time()))

    def age_seconds(self, now: float | None = None) -> float:
        return max(0.0, (now if now is not None else time.time()) - self.created_at)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> CacheEntry | None:
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        return cls.from_payload(data)

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> CacheEntry | None:
        if not isinstance(data, dict) or data.get("version") != ENTRY_VERSION:
            return None
        known = set(cls.__slots__)
        values = {name: value for name, value in data.items() if name in known}
        try:
            return cls(**values)
        except TypeError:
            return None

    def to_payload(self) -> dict[str, Any]:
        """Flat dict for the vector store: filterable fields plus the answer."""
        return asdict(self)

    def to_public_dict(self, now: float | None = None) -> dict[str, Any]:
        moment = now if now is not None else time.time()
        return {
            "key": self.key,
            "kind": self.kind,
            "scope": self.scope,
            "query": self.query,
            "response_preview": (self.response[:280] + "…") if len(self.response) > 280 else self.response,
            "response_chars": len(self.response),
            "model": self.model,
            "provider": self.provider,
            "simulated": self.simulated,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "ttl_remaining_seconds": round(self.ttl_remaining(moment), 2),
            "age_seconds": round(self.age_seconds(moment), 2),
            "conversation_id": self.conversation_id,
            "turn_depth": self.turn_depth,
            "hits": self.hits,
        }


class ExactCache:
    """Redis (or in-process) exact-match store with per-scope indexes."""

    def __init__(
        self,
        kv: KV,
        *,
        prefix: str = "inferscale:cache",
        ttl_seconds: int = 3600,
        max_entry_bytes: int = 262_144,
    ) -> None:
        self.kv = kv
        self.prefix = prefix
        self.ttl_seconds = ttl_seconds
        self.max_entry_bytes = max_entry_bytes

    @property
    def backend(self) -> str:
        return self.kv.name

    # -- key helpers ---------------------------------------------------
    def entry_key(self, digest: str) -> str:
        return f"{self.prefix}:exact:{digest}"

    def scope_index(self, scope: str) -> str:
        return f"{self.prefix}:idx:scope:{scope}"

    def conversation_index(self, conversation_id: str) -> str:
        return f"{self.prefix}:idx:conv:{conversation_id}"

    # -- operations ----------------------------------------------------
    async def get(self, digest: str) -> CacheEntry | None:
        raw = await self.kv.get(self.entry_key(digest))
        if raw is None:
            return None
        entry = CacheEntry.from_json(raw)
        if entry is None:
            await self.kv.delete(self.entry_key(digest))
            return None
        if entry.expires_at and entry.expires_at <= time.time():
            await self.delete(digest, scope=entry.scope, conversation_id=entry.conversation_id)
            return None
        return entry

    async def set(self, entry: CacheEntry, ttl_seconds: int | None = None) -> bool:
        ttl = int(ttl_seconds if ttl_seconds is not None else self.ttl_seconds)
        payload = entry.to_json()
        if len(payload.encode("utf-8")) > self.max_entry_bytes:
            return False
        if not entry.created_at:
            entry.created_at = time.time()
        if not entry.expires_at:
            entry.expires_at = entry.created_at + ttl
        payload = entry.to_json()
        await self.kv.set(self.entry_key(entry.key), payload, ttl=ttl)
        index_ttl = max(ttl * 4, 3600)
        await self.kv.sadd(self.scope_index(entry.scope), entry.key)
        await self.kv.expire(self.scope_index(entry.scope), index_ttl)
        if entry.conversation_id:
            await self.kv.sadd(self.conversation_index(entry.conversation_id), entry.key)
            await self.kv.expire(self.conversation_index(entry.conversation_id), index_ttl)
        return True

    async def touch(self, entry: CacheEntry) -> None:
        """Rewrite the entry with a bumped hit counter, keeping its TTL."""
        remaining = entry.ttl_remaining()
        if remaining <= 0:
            return
        try:
            await self.kv.set(self.entry_key(entry.key), entry.to_json(), ttl=int(remaining))
        except Exception:  # noqa: BLE001 - a counter must never break a response
            return

    async def delete(
        self, digest: str, *, scope: str | None = None, conversation_id: str | None = None
    ) -> bool:
        removed = await self.kv.delete(self.entry_key(digest))
        if scope:
            await self.kv.srem(self.scope_index(scope), digest)
        if conversation_id:
            await self.kv.srem(self.conversation_index(conversation_id), digest)
        return bool(removed)

    async def entries(self, scope: str, *, limit: int = 50) -> list[CacheEntry]:
        digests = list(await self.kv.smembers(self.scope_index(scope)))
        if not digests:
            return []
        values = await self.kv.mget([self.entry_key(digest) for digest in digests])
        entries: list[CacheEntry] = []
        stale: list[str] = []
        for digest, raw in zip(digests, values, strict=False):
            if raw is None:
                stale.append(digest)
                continue
            entry = CacheEntry.from_json(raw)
            if entry is None:
                stale.append(digest)
                continue
            entries.append(entry)
        if stale:
            await self.kv.srem(self.scope_index(scope), *stale)
        entries.sort(key=lambda item: item.created_at, reverse=True)
        return entries[:limit]

    async def invalidate_scope(self, scope: str) -> int:
        digests = list(await self.kv.smembers(self.scope_index(scope)))
        if not digests:
            return 0
        removed = await self.kv.delete(*[self.entry_key(digest) for digest in digests])
        await self.kv.delete(self.scope_index(scope))
        return removed

    async def invalidate_conversation(self, conversation_id: str, *, scope: str | None = None) -> int:
        digests = list(await self.kv.smembers(self.conversation_index(conversation_id)))
        if not digests:
            return 0
        removed = await self.kv.delete(*[self.entry_key(digest) for digest in digests])
        await self.kv.delete(self.conversation_index(conversation_id))
        if scope:
            await self.kv.srem(self.scope_index(scope), *digests)
        return removed

    async def count(self, scope: str | None = None) -> int:
        if scope is None:
            return 0
        return len(await self.kv.smembers(self.scope_index(scope)))
