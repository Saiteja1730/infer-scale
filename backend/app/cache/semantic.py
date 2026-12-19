"""The semantic cache.

Flow: embed the incoming query, search Qdrant for neighbours inside the same
scope/model/parameter/system/document partition, then *validate* the best
candidates before reusing anything. A cosine score alone never decides: the
guards compare numbers, dates, negation scopes and token overlap, because
similarity is blind to exactly the differences that matter.

Every rejection is reported with its reason and the candidate's score, so the
dashboard can show "0.96 similar, refused: numeric_mismatch" rather than a
mysterious miss.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.cache.embedding import Embedder
from app.cache.exact import CacheEntry
from app.cache.guards import QueryFeatures, ValidationResult, validate_candidate
from app.cache.vector_store import VectorStore
from app.core.logging import get_logger

log = get_logger("app.cache.semantic")

_POINT_NAMESPACE = uuid.UUID("6f1a4a3e-9d2b-4f7f-9a1c-2b3d4e5f6a7b")


@dataclass(slots=True)
class SemanticOutcome:
    status: str  # hit | miss | skipped | unavailable | error
    entry: CacheEntry | None = None
    score: float | None = None
    validation: dict[str, Any] | None = None
    rejections: list[dict[str, Any]] = field(default_factory=list)
    candidates: int = 0
    embed_ms: float | None = None
    search_ms: float | None = None
    reason: str | None = None
    vector: list[float] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "score": None if self.score is None else round(self.score, 6),
            "validation": self.validation,
            "rejections": self.rejections,
            "candidates": self.candidates,
            "embed_ms": self.embed_ms,
            "search_ms": self.search_ms,
            "reason": self.reason,
        }


class SemanticCache:
    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        threshold: float = 0.92,
        ttl_seconds: int = 3600,
        candidates: int = 5,
        min_overlap: float = 0.6,
        min_length_ratio: float = 0.5,
        max_length_ratio: float = 2.0,
        point_prefix: str = "inferscale",
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.candidates = candidates
        self.min_overlap = min_overlap
        self.min_length_ratio = min_length_ratio
        self.max_length_ratio = max_length_ratio
        self.point_prefix = point_prefix

    @property
    def backend(self) -> str:
        return self.store.name

    def point_id(self, digest: str) -> str:
        return str(uuid.uuid5(_POINT_NAMESPACE, f"{self.point_prefix}:{digest}"))

    async def ready(self) -> bool:
        return await self.store.healthy()

    # -- lookup --------------------------------------------------------
    async def lookup(
        self,
        *,
        query_text: str,
        features: QueryFeatures,
        scope: str,
        model: str,
        params_hash: str,
        system_hash: str,
        context_hash: str,
        now: float | None = None,
        threshold: float | None = None,
    ) -> SemanticOutcome:
        moment = now if now is not None else time.time()
        active_threshold = threshold if threshold is not None else self.threshold
        if not await self.store.healthy():
            return SemanticOutcome("unavailable", reason="vector_store_unavailable")

        started = time.perf_counter()
        try:
            vector = await self.embedder.embed(query_text)
        except Exception as exc:  # noqa: BLE001 - an embedder fault must not fail the request
            log.warning("embed_failed", extra={"error": type(exc).__name__})
            return SemanticOutcome("error", reason=f"embed_failed:{type(exc).__name__}")
        embed_ms = round((time.perf_counter() - started) * 1000, 2)

        started = time.perf_counter()
        try:
            matches = await self.store.search(
                vector,
                {
                    "scope": scope,
                    "model": model.lower(),
                    "params_hash": params_hash,
                    "system_hash": system_hash,
                    "context_hash": context_hash,
                },
                limit=self.candidates,
                now=moment,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("semantic_search_failed", extra={"error": type(exc).__name__})
            return SemanticOutcome("error", reason=f"search_failed:{type(exc).__name__}")
        search_ms = round((time.perf_counter() - started) * 1000, 2)

        rejections: list[dict[str, Any]] = []
        best_rejection: ValidationResult | None = None
        for match in matches:
            payload = dict(match.payload or {})
            payload["score"] = match.score
            verdict = validate_candidate(
                payload=payload,
                features=features,
                scope=scope,
                model=model,
                params_hash=params_hash,
                system_hash=system_hash,
                context_hash=context_hash,
                threshold=active_threshold,
                min_overlap=self.min_overlap,
                now=moment,
                min_length_ratio=self.min_length_ratio,
                max_length_ratio=self.max_length_ratio,
            )
            if verdict.accepted:
                entry = CacheEntry.from_payload(payload)
                if entry is None:
                    rejections.append({"reason": "corrupt_entry", "score": match.score})
                    continue
                return SemanticOutcome(
                    "hit",
                    entry=entry,
                    score=match.score,
                    validation=verdict.to_dict(),
                    rejections=rejections,
                    candidates=len(matches),
                    embed_ms=embed_ms,
                    search_ms=search_ms,
                    vector=vector,
                )
            rejections.append(
                {
                    "key": str(payload.get("key") or "")[:16],
                    "score": round(float(match.score), 6),
                    **verdict.to_dict(),
                }
            )
            if best_rejection is None or (verdict.score or 0) > (best_rejection.score or 0):
                best_rejection = verdict

        return SemanticOutcome(
            "miss",
            rejections=rejections,
            candidates=len(matches),
            embed_ms=embed_ms,
            search_ms=search_ms,
            reason=best_rejection.reason if best_rejection else "no_candidates",
            vector=vector,
        )

    # -- store ---------------------------------------------------------
    async def store_entry(
        self,
        entry: CacheEntry,
        features: QueryFeatures,
        *,
        vector: list[float] | None = None,
        ttl_seconds: int | None = None,
    ) -> bool:
        ttl = int(ttl_seconds if ttl_seconds is not None else self.ttl_seconds)
        if not entry.created_at:
            entry.created_at = time.time()
        entry.kind = "semantic"
        entry.expires_at = entry.created_at + ttl
        if vector is None:
            try:
                vector = await self.embedder.embed(entry.query)
            except Exception as exc:  # noqa: BLE001
                log.warning("embed_failed_on_store", extra={"error": type(exc).__name__})
                return False
        payload = entry.to_payload()
        payload.update(
            {
                "tokens": sorted(features.tokens),
                "numbers": list(features.numbers),
                "dates": list(features.dates),
                "negations": list(features.negations),
                "token_count": features.token_count,
                "hits": entry.hits,
            }
        )
        try:
            return await self.store.upsert(self.point_id(entry.key), vector, payload)
        except Exception as exc:  # noqa: BLE001
            log.warning("semantic_upsert_failed", extra={"error": type(exc).__name__})
            return False

    async def touch(self, entry: CacheEntry) -> None:
        """Best-effort hit counter; a failure here must not affect the response."""
        try:
            await self.store.update_payload(
                self.point_id(entry.key), {"hits": entry.hits + 1}
            )
        except Exception:  # noqa: BLE001
            return

    # -- invalidation --------------------------------------------------
    async def invalidate_scope(self, scope: str) -> int:
        return await self.store.delete_matching({"scope": scope})

    async def invalidate_keys(self, keys: list[str]) -> int:
        if not keys:
            return 0
        return await self.store.delete_matching({"key": keys})

    async def invalidate_conversation(self, conversation_id: str) -> int:
        return await self.store.delete_matching({"conversation_id": conversation_id})

    async def count(self) -> int:
        return await self.store.count()
