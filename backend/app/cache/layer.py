"""The cache stage of the request path.

`ChatService` calls two methods on this object: `lookup` before it picks a
provider, and `store` after a generation finishes. Nothing else in the request
path knows the cache exists, which is why a hit and a miss produce the same SSE
event sequence.

The order inside `lookup` is the safety story:

    analyse the query -> may it be cached at all? -> key it
        -> exact lookup (Redis) -> semantic lookup (Qdrant) -> validate -> miss

Each step can only narrow what the previous one allowed.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.cache.embedding import Embedder, build_embedder
from app.cache.exact import CacheEntry, ExactCache
from app.cache.guards import GuardDecision, QueryFeatures, analyze_query, decide_cacheability
from app.cache.keys import KEY_VERSION, CacheKey, build_cache_key, normalize_text
from app.cache.kv import MemoryKV, RedisKV
from app.cache.semantic import SemanticCache
from app.cache.stats import CacheStats
from app.cache.vector_store import build_vector_store
from app.core.config import Settings
from app.core.logging import get_logger
from app.providers.base import GenerationParams

log = get_logger("app.cache.layer")

PUBLIC_SCOPE = "public"


@dataclass(slots=True)
class CacheLookup:
    """The result of consulting the cache, with everything needed to explain it."""

    cacheable: bool
    hit: bool
    kind: str | None = None
    entry: CacheEntry | None = None
    key: CacheKey | None = None
    guard: GuardDecision | None = None
    features: QueryFeatures | None = None
    similarity: float | None = None
    validation: dict[str, Any] | None = None
    exact_status: str = "skipped"
    semantic_status: str = "skipped"
    semantic_reason: str | None = None
    semantic_rejections: list[dict[str, Any]] = field(default_factory=list)
    bypass_reasons: tuple[str, ...] = ()
    lookup_ms: float = 0.0
    threshold: float | None = None
    scope: str = ""

    @property
    def bypass_reason(self) -> str | None:
        return self.bypass_reasons[0] if self.bypass_reasons else None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hit": self.hit,
            "kind": self.kind,
            "cacheable": self.cacheable,
            "exact": self.exact_status,
            "semantic": self.semantic_status,
            "semantic_reason": self.semantic_reason,
            "bypass_reason": self.bypass_reason,
            "bypass_reasons": list(self.bypass_reasons),
            "similarity": None if self.similarity is None else round(self.similarity, 6),
            "threshold": self.threshold,
            "lookup_ms": self.lookup_ms,
            "key": self.key.digest if self.key else None,
            "key_short": self.key.short if self.key else None,
            "scope": self.scope,
            "validation": self.validation,
        }
        if self.entry is not None:
            now = time.time()
            payload["entry"] = {
                "provider": self.entry.provider,
                "model": self.entry.model,
                "simulated": self.entry.simulated,
                "age_seconds": round(self.entry.age_seconds(now), 2),
                "ttl_remaining_seconds": round(self.entry.ttl_remaining(now), 2),
                "usage": self.entry.usage,
                "latency_ms": self.entry.latency_ms,
                "created_at": self.entry.created_at,
            }
        return payload


class CacheLayer:
    def __init__(
        self,
        *,
        settings: Settings,
        exact: ExactCache,
        semantic: SemanticCache | None,
        stats: CacheStats,
        embedder: Embedder,
    ) -> None:
        self.settings = settings
        self.exact = exact
        self.semantic = semantic
        self.stats = stats
        self.embedder = embedder

    # -- configuration -------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.settings.cache_enabled)

    def resolve_scope(self, *, user_id: str, has_documents: bool, turn_depth: int) -> str:
        """Who may reuse this answer.

        Default is the requesting user, so one user's answer is never served to
        another. Sharing requires an explicit setting *and* a request that
        carries no private context: no documents, no conversation history.
        """
        if (
            self.settings.cache_share_across_users
            and not has_documents
            and turn_depth == 0
        ):
            return PUBLIC_SCOPE
        return f"user:{user_id}"

    # -- lookup --------------------------------------------------------
    async def lookup(
        self,
        *,
        user_id: str,
        model: str,
        messages: Sequence[dict[str, str]],
        params: GenerationParams,
        documents: Sequence[Any] | None = None,
        turn_depth: int = 0,
        prompt_tokens: int = 0,
        query_text: str = "",
        now: float | None = None,
        enabled: bool | None = None,
    ) -> CacheLookup:
        started = time.perf_counter()
        cache_enabled = self.enabled if enabled is None else enabled
        moment = now if now is not None else time.time()
        normalized_query = normalize_text(query_text) or _last_user_text(messages)
        features = analyze_query(normalized_query)
        guard = decide_cacheability(
            features=features,
            has_documents=bool(documents),
            turn_depth=turn_depth,
            prompt_tokens=prompt_tokens,
            cache_enabled=cache_enabled,
            exact_enabled=self.settings.exact_cache_enabled,
            semantic_enabled=self.settings.semantic_cache_enabled and self.semantic is not None,
            max_prompt_tokens=self.settings.cache_max_prompt_tokens,
            semantic_min_query_chars=self.settings.semantic_cache_min_query_chars,
            semantic_multi_turn=self.settings.semantic_cache_multi_turn,
        )
        scope = self.resolve_scope(
            user_id=user_id, has_documents=bool(documents), turn_depth=turn_depth
        )
        if not guard.cacheable:
            for reason in guard.bypass_reasons:
                await self.stats.record_bypass(reason)
            return CacheLookup(
                cacheable=False,
                hit=False,
                guard=guard,
                features=features,
                bypass_reasons=guard.bypass_reasons,
                scope=scope,
                lookup_ms=round((time.perf_counter() - started) * 1000, 2),
                threshold=self.settings.semantic_cache_threshold,
            )

        key = build_cache_key(
            scope=scope,
            model=model,
            messages=messages,
            params=params,
            documents=documents,
            turn_depth=turn_depth,
            query_text=normalized_query,
            version=KEY_VERSION,
        )
        lookup = CacheLookup(
            cacheable=True,
            hit=False,
            key=key,
            guard=guard,
            features=features,
            scope=scope,
            threshold=self.settings.semantic_cache_threshold,
            exact_status="disabled" if not guard.exact_allowed else "miss",
            semantic_status="skipped" if not guard.semantic_allowed else "miss",
            semantic_reason=guard.semantic_skip_reason,
        )

        if guard.exact_allowed:
            entry = await self.exact.get(key.digest)
            if entry is not None and entry.scope == scope:
                lookup.hit = True
                lookup.kind = "exact"
                lookup.entry = entry
                lookup.exact_status = "hit"
                lookup.lookup_ms = round((time.perf_counter() - started) * 1000, 2)
                return lookup
            lookup.exact_status = "miss"

        if guard.semantic_allowed and self.semantic is not None:
            outcome = await self.semantic.lookup(
                query_text=normalized_query,
                features=features,
                scope=scope,
                model=model,
                params_hash=key.params_hash,
                system_hash=key.system_hash,
                context_hash=key.context_hash,
                now=moment,
            )
            lookup.semantic_status = outcome.status
            lookup.semantic_reason = outcome.reason
            lookup.semantic_rejections = outcome.rejections
            if outcome.status == "hit" and outcome.entry is not None:
                lookup.hit = True
                lookup.kind = "semantic"
                lookup.entry = outcome.entry
                lookup.similarity = outcome.score
                lookup.validation = outcome.validation
                lookup.lookup_ms = round((time.perf_counter() - started) * 1000, 2)
                return lookup
            threshold = self.settings.semantic_cache_threshold
            for rejection in outcome.rejections:
                reason = rejection.get("reason")
                # Only candidates that similarity alone would have served count
                # as guard rejections. A neighbour below the threshold was never
                # a candidate, and counting it would bury the refusals that
                # actually matter.
                if reason and float(rejection.get("score") or 0.0) >= threshold:
                    await self.stats.record_guard_rejection(str(reason))
            if outcome.rejections:
                # Report the nearest neighbour and why it was refused, so a miss
                # is explainable rather than mysterious.
                best = max(outcome.rejections, key=lambda item: item.get("score") or 0.0)
                lookup.similarity = best.get("score")
                lookup.validation = {
                    key: value for key, value in best.items() if key != "key"
                }

        lookup.lookup_ms = round((time.perf_counter() - started) * 1000, 2)
        await self.stats.record_miss(lookup_ms=lookup.lookup_ms)
        return lookup

    # -- after a hit ---------------------------------------------------
    async def record_hit(self, lookup: CacheLookup) -> None:
        if not lookup.hit or lookup.entry is None:
            return
        saved = max(0.0, (lookup.entry.latency_ms or 0.0) - lookup.lookup_ms)
        await self.stats.record_hit(
            lookup.kind or "exact",
            similarity=lookup.similarity,
            latency_saved_ms=saved,
            lookup_ms=lookup.lookup_ms,
        )
        lookup.entry.hits += 1
        if lookup.kind == "exact":
            await self.exact.touch(lookup.entry)
        elif self.semantic is not None:
            await self.semantic.touch(lookup.entry)

    # -- after a generation --------------------------------------------
    async def store(
        self,
        lookup: CacheLookup,
        *,
        response_text: str,
        provider: str,
        model: str,
        simulated: bool,
        finish_reason: str,
        usage: dict[str, Any],
        latency_ms: float | None,
        conversation_id: str | None,
    ) -> dict[str, Any]:
        """Store a fresh answer. Never called for hits, errors or cancellations."""
        result = {"exact": False, "semantic": False, "skipped": None}
        if not lookup.cacheable or lookup.key is None or lookup.hit:
            result["skipped"] = "not_cacheable"
            return result
        if not response_text.strip():
            result["skipped"] = "empty_response"
            return result
        if simulated and not self.settings.cache_allow_simulated:
            result["skipped"] = "simulated_response"
            return result
        if finish_reason not in ("stop", "length"):
            result["skipped"] = f"finish_reason:{finish_reason}"
            return result

        key = lookup.key
        entry = CacheEntry(
            key=key.digest,
            kind="exact",
            scope=lookup.scope,
            query=key.query_text,
            response=response_text,
            model=model,
            provider=provider,
            simulated=simulated,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            created_at=time.time(),
            expires_at=time.time() + self.settings.exact_cache_ttl_seconds,
            params_hash=key.params_hash,
            system_hash=key.system_hash,
            context_hash=key.context_hash,
            conversation_id=conversation_id,
            turn_depth=key.turn_depth,
        )
        if lookup.guard is not None and lookup.guard.exact_allowed:
            result["exact"] = await self.exact.set(entry)
            if result["exact"]:
                await self.stats.record_store("exact")

        if (
            lookup.guard is not None
            and lookup.guard.semantic_allowed
            and self.semantic is not None
            and lookup.features is not None
        ):
            semantic_entry = CacheEntry(**{**entry.to_payload(), "kind": "semantic"})
            result["semantic"] = await self.semantic.store_entry(
                semantic_entry, lookup.features
            )
            if result["semantic"]:
                await self.stats.record_store("semantic")
        return result

    # -- invalidation --------------------------------------------------
    async def invalidate(
        self,
        *,
        scope: str,
        key: str | None = None,
        conversation_id: str | None = None,
        everything: bool = False,
    ) -> dict[str, Any]:
        exact_deleted = 0
        semantic_deleted = 0
        if everything:
            exact_deleted = await self.exact.invalidate_scope(scope)
            if self.semantic is not None:
                semantic_deleted = await self.semantic.invalidate_scope(scope)
            log.info(
                "cache_invalidated",
                extra={"scope": scope, "mode": "all", "exact": exact_deleted, "semantic": semantic_deleted},
            )
        elif conversation_id:
            exact_deleted = await self.exact.invalidate_conversation(
                conversation_id, scope=scope
            )
            if self.semantic is not None:
                semantic_deleted = await self.semantic.invalidate_conversation(conversation_id)
        elif key:
            entry = await self.exact.get(key)
            if entry is not None and entry.scope == scope:
                exact_deleted = 1 if await self.exact.delete(key, scope=scope, conversation_id=entry.conversation_id) else 0
            if self.semantic is not None:
                semantic_deleted = await self.semantic.invalidate_keys([key])
        else:
            return {"exact_deleted": 0, "semantic_deleted": 0, "error": "no_target"}
        total = exact_deleted + semantic_deleted
        if total:
            await self.stats.record_invalidation(total)
        return {
            "exact_deleted": exact_deleted,
            "semantic_deleted": semantic_deleted,
            "entries_invalidated": total,
        }

    # -- reporting -----------------------------------------------------
    async def entries(self, scope: str, *, limit: int = 50) -> list[dict[str, Any]]:
        entries = await self.exact.entries(scope, limit=limit)
        now = time.time()
        return [entry.to_public_dict(now) for entry in entries]

    async def entry_count(self, scope: str) -> int:
        return await self.exact.count(scope)

    async def stats_snapshot(self) -> dict[str, Any]:
        return await self.stats.snapshot()

    async def status(self, *, scope: str | None = None) -> dict[str, Any]:
        semantic_points = await self.semantic.count() if self.semantic is not None else 0
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "key_version": KEY_VERSION,
            "share_across_users": self.settings.cache_share_across_users,
            "exact": {
                "enabled": self.settings.exact_cache_enabled,
                "backend": self.exact.backend,
                "ttl_seconds": self.settings.exact_cache_ttl_seconds,
                "entries": await self.entry_count(scope) if scope else None,
            },
            "semantic": {
                "enabled": self.settings.semantic_cache_enabled and self.semantic is not None,
                "backend": self.semantic.backend if self.semantic else "disabled",
                "threshold": self.settings.semantic_cache_threshold,
                "ttl_seconds": self.settings.semantic_cache_ttl_seconds,
                "candidates": self.settings.semantic_cache_candidates,
                "min_token_overlap": self.settings.semantic_cache_min_overlap,
                "multi_turn": self.settings.semantic_cache_multi_turn,
                "points": semantic_points,
                "store": self.semantic.store.status() if self.semantic else None,
            },
            "embedder": self.embedder.status(),
            "stats_backend": self.stats.backend,
        }
        return payload

    @staticmethod
    def prometheus(snapshot: dict[str, Any]) -> str:
        """Cache counters in the same exposition as the request metrics."""
        lines = [
            "# HELP inferscale_cache_hits_total Cached answers served, by cache kind.",
            "# TYPE inferscale_cache_hits_total counter",
            f'inferscale_cache_hits_total{{kind="exact"}} {snapshot.get("exact_hits", 0)}',
            f'inferscale_cache_hits_total{{kind="semantic"}} {snapshot.get("semantic_hits", 0)}',
            "# HELP inferscale_cache_misses_total Cache lookups that fell through to a provider.",
            "# TYPE inferscale_cache_misses_total counter",
            f"inferscale_cache_misses_total {snapshot.get('misses', 0)}",
            "# HELP inferscale_cache_bypasses_total Requests the reuse guards kept out of the cache.",
            "# TYPE inferscale_cache_bypasses_total counter",
        ]
        for reason, count in (snapshot.get("bypass_reasons") or {}).items():
            lines.append(f'inferscale_cache_bypasses_total{{reason="{reason}"}} {count}')
        lines += [
            "# HELP inferscale_cache_guard_rejections_total Semantic candidates refused by validation.",
            "# TYPE inferscale_cache_guard_rejections_total counter",
        ]
        for reason, count in (snapshot.get("guard_rejection_reasons") or {}).items():
            lines.append(f'inferscale_cache_guard_rejections_total{{reason="{reason}"}} {count}')
        lines += [
            "# HELP inferscale_cache_stores_total Entries written, by cache kind.",
            "# TYPE inferscale_cache_stores_total counter",
            f'inferscale_cache_stores_total{{kind="exact"}} {(snapshot.get("stores") or {}).get("exact", 0)}',
            f'inferscale_cache_stores_total{{kind="semantic"}} {(snapshot.get("stores") or {}).get("semantic", 0)}',
            "# HELP inferscale_cache_hit_rate Cache hits divided by cache lookups.",
            "# TYPE inferscale_cache_hit_rate gauge",
            f"inferscale_cache_hit_rate {snapshot.get('hit_rate', 0.0)}",
        ]
        return "\n".join(lines) + "\n"

    async def close(self) -> None:
        if self.semantic is not None:
            await self.semantic.store.close()


def _last_user_text(messages: Sequence[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content") or ""
    return messages[-1].get("content") if messages else ""


async def build_cache_layer(
    settings: Settings, redis_client: Any, embedder: Embedder | None = None
) -> CacheLayer:
    """Wire the cache from settings. Every degraded path is logged and labelled."""
    kv = RedisKV(redis_client) if redis_client is not None else MemoryKV()
    if redis_client is None:
        log.warning(
            "cache_kv_fallback",
            extra={
                "detail": "Redis is not connected; the exact cache and its counters "
                "live in this process only and do not survive a restart."
            },
        )
    prefix = settings.cache_prefix
    exact = ExactCache(
        kv,
        prefix=prefix,
        ttl_seconds=settings.exact_cache_ttl_seconds,
        max_entry_bytes=settings.exact_cache_max_entry_bytes,
    )
    stats = CacheStats(kv, prefix=prefix)
    if embedder is None:
        embedder = await build_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            dim=settings.embedding_dim,
        )

    semantic: SemanticCache | None = None
    if settings.semantic_cache_enabled:
        store = build_vector_store(
            backend=settings.cache_vector_backend,
            url=settings.qdrant_url,
            # SecretStr is not a header value: unwrap it before the client sees it.
            api_key=(
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key is not None
                else None
            ),
            collection=settings.qdrant_collection,
            dim=embedder.dim,
            timeout_seconds=settings.qdrant_timeout_seconds,
            hnsw_m=settings.qdrant_hnsw_m,
            hnsw_ef_construct=settings.qdrant_hnsw_ef_construct,
            search_ef=settings.qdrant_search_ef,
        )
        connected = await store.connect()
        if not connected:
            log.warning(
                "semantic_cache_unavailable",
                extra={
                    "backend": store.name,
                    "detail": "the semantic cache reports unavailable rather than "
                    "silently degrading; exact caching still runs",
                },
            )
        semantic = SemanticCache(
            embedder=embedder,
            store=store,
            threshold=settings.semantic_cache_threshold,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
            candidates=settings.semantic_cache_candidates,
            min_overlap=settings.semantic_cache_min_overlap,
            min_length_ratio=settings.semantic_cache_min_length_ratio,
            max_length_ratio=settings.semantic_cache_max_length_ratio,
            point_prefix=prefix,
        )
    return CacheLayer(settings=settings, exact=exact, semantic=semantic, stats=stats, embedder=embedder)
