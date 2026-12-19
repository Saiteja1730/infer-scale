"""Vector storage for the semantic cache.

Qdrant is the real backend: one collection, cosine distance, HNSW with
configurable `m`/`ef_construct`, payload indexes on every field we filter on,
and a payload on each point that carries enough to validate a match without a
second round trip.

`MemoryVectorStore` is the explicit alternative for tests and for running
without Qdrant (`CACHE_VECTOR_BACKEND=memory`). It does exact cosine over a
dict — real results, no approximation, no HNSW — and says so in `status()`.
The app never switches to it on its own: an unreachable Qdrant makes the
semantic cache report `unavailable`, not silently weaker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from app.core.logging import get_logger

log = get_logger("app.cache.vector_store")

# Payload fields the semantic cache filters on. Indexed on creation.
_FILTER_FIELDS: dict[str, str] = {
    "scope": "keyword",
    "model": "keyword",
    "params_hash": "keyword",
    "system_hash": "keyword",
    "context_hash": "keyword",
    "conversation_id": "keyword",
    "key": "keyword",
    "expires_at": "float",
    "created_at": "float",
}


@dataclass(slots=True)
class VectorMatch:
    id: str
    score: float
    payload: dict[str, Any]


class VectorStore(Protocol):
    name: str
    dim: int

    async def connect(self) -> bool: ...
    async def upsert(self, point_id: str, vector: list[float], payload: dict[str, Any]) -> bool: ...
    async def search(
        self, vector: list[float], filters: dict[str, Any], limit: int, now: float
    ) -> list[VectorMatch]: ...
    async def update_payload(self, point_id: str, payload: dict[str, Any]) -> bool: ...
    async def delete_matching(self, filters: dict[str, Any]) -> int: ...
    async def count(self) -> int: ...
    async def healthy(self) -> bool: ...
    def status(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


class QdrantVectorStore:
    name = "qdrant"

    def __init__(
        self,
        *,
        url: str,
        api_key: str | None,
        collection: str,
        dim: int,
        timeout_seconds: float = 5.0,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
        search_ef: int = 64,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.collection = collection
        self.dim = dim
        self.timeout_seconds = timeout_seconds
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construct = hnsw_ef_construct
        self.search_ef = search_ef
        self._client = None
        self._ready = False
        self._error: str | None = None

    # -- lifecycle -----------------------------------------------------
    async def connect(self) -> bool:
        try:
            from qdrant_client import AsyncQdrantClient  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            self._error = f"qdrant-client unavailable: {type(exc).__name__}"
            log.warning("qdrant_client_missing", extra={"error": self._error})
            return False
        try:
            self._client = AsyncQdrantClient(
                url=self.url, api_key=self.api_key, timeout=int(self.timeout_seconds)
            )
            await self._ensure_collection()
            self._ready = True
            self._error = None
            log.info(
                "qdrant_ready",
                extra={
                    "url": self.url,
                    "collection": self.collection,
                    "dim": self.dim,
                    "hnsw_m": self.hnsw_m,
                    "ef_construct": self.hnsw_ef_construct,
                },
            )
            return True
        except Exception as exc:  # noqa: BLE001 - unreachable Qdrant is a state, not a crash
            self._error = f"{type(exc).__name__}: {exc}"
            self._ready = False
            log.warning("qdrant_unavailable", extra={"url": self.url, "error": self._error})
            return False

    async def _ensure_collection(self) -> None:
        from qdrant_client import models as qm  # noqa: PLC0415

        assert self._client is not None
        if await self._client.collection_exists(self.collection):
            info = await self._client.get_collection(self.collection)
            params = info.config.params.vectors
            existing = getattr(params, "size", None)
            if existing is not None and int(existing) != self.dim:
                raise RuntimeError(
                    f"collection {self.collection} has dim {existing}, embedder produces {self.dim}"
                )
            return
        await self._client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            hnsw_config=qm.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct),
        )
        for field_name, schema in _FILTER_FIELDS.items():
            await self._client.create_payload_index(
                collection_name=self.collection,
                field_name=field_name,
                field_schema=qm.PayloadSchemaType.INTEGER
                if schema == "integer"
                else qm.PayloadSchemaType.FLOAT
                if schema == "float"
                else qm.PayloadSchemaType.KEYWORD,
            )

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            finally:
                self._client = None
                self._ready = False

    # -- operations ----------------------------------------------------
    def _build_filter(self, filters: dict[str, Any], now: float | None = None):
        from qdrant_client import models as qm  # noqa: PLC0415

        must: list[Any] = []
        for field_name, value in filters.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                must.append(
                    qm.FieldCondition(
                        key=field_name, match=qm.MatchAny(any=[str(item) for item in value])
                    )
                )
            else:
                must.append(qm.FieldCondition(key=field_name, match=qm.MatchValue(value=value)))
        if now is not None:
            # Strictly greater: an entry expiring exactly now is expired.
            must.append(qm.FieldCondition(key="expires_at", range=qm.Range(gt=now)))
        return qm.Filter(must=must)

    async def upsert(self, point_id: str, vector: list[float], payload: dict[str, Any]) -> bool:
        from qdrant_client import models as qm  # noqa: PLC0415

        if self._client is None or not self._ready:
            return False
        await self._client.upsert(
            collection_name=self.collection,
            points=[qm.PointStruct(id=point_id, vector=vector, payload=payload)],
            wait=True,
        )
        return True

    async def update_payload(self, point_id: str, payload: dict[str, Any]) -> bool:
        if self._client is None or not self._ready:
            return False
        await self._client.set_payload(
            collection_name=self.collection, payload=payload, points=[point_id], wait=False
        )
        return True

    async def search(
        self, vector: list[float], filters: dict[str, Any], limit: int, now: float
    ) -> list[VectorMatch]:
        if self._client is None or not self._ready:
            return []
        response = await self._client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=self._build_filter(filters, now=now),
            limit=limit,
            with_payload=True,
            search_params=self._search_params(),
        )
        return [
            VectorMatch(id=str(point.id), score=float(point.score), payload=point.payload or {})
            for point in response.points
        ]

    def _search_params(self):
        try:
            from qdrant_client import models as qm  # noqa: PLC0415

            return qm.SearchParams(hnsw_ef=self.search_ef)
        except Exception:  # noqa: BLE001 - older clients ignore this
            return None

    async def delete_matching(self, filters: dict[str, Any]) -> int:
        from qdrant_client import models as qm  # noqa: PLC0415

        if self._client is None or not self._ready:
            return 0
        # Deleting is a filter problem, not a similarity problem: scroll the ids.
        ids = await self._scroll_ids(filters)
        if not ids:
            return 0
        await self._client.delete(
            collection_name=self.collection,
            points_selector=qm.PointIdsList(points=ids),
            wait=True,
        )
        return len(ids)

    async def _scroll_ids(self, filters: dict[str, Any]) -> list[str]:
        assert self._client is not None
        ids: list[str] = []
        offset = None
        for _ in range(20):  # bounded: 20 pages of 256
            points, offset = await self._client.scroll(
                collection_name=self.collection,
                scroll_filter=self._build_filter(filters),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.extend(str(point.id) for point in points)
            if offset is None:
                break
        return ids

    async def count(self) -> int:
        if self._client is None or not self._ready:
            return 0
        result = await self._client.count(self.collection, exact=True)
        return int(result.count)

    async def healthy(self) -> bool:
        if self._client is None or not self._ready:
            return False
        try:
            await self._client.get_collection(self.collection)
            return True
        except Exception:  # noqa: BLE001
            return False

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "url": self.url,
            "collection": self.collection,
            "dim": self.dim,
            "hnsw_m": self.hnsw_m,
            "ef_construct": self.hnsw_ef_construct,
            "search_ef": self.search_ef,
            "ready": self._ready,
            "error": self._error,
        }


class MemoryVectorStore:
    """Brute-force cosine over an in-process dict. Exact, small, labelled."""

    name = "memory"

    def __init__(self, *, dim: int, collection: str = "memory") -> None:
        self.dim = dim
        self.collection = collection
        self._points: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self._ready = False

    async def connect(self) -> bool:
        self._ready = True
        return True

    async def close(self) -> None:
        self._points.clear()
        self._ready = False

    async def upsert(self, point_id: str, vector: list[float], payload: dict[str, Any]) -> bool:
        self._points[point_id] = (vector, payload)
        return True

    async def update_payload(self, point_id: str, payload: dict[str, Any]) -> bool:
        stored = self._points.get(point_id)
        if stored is None:
            return False
        vector, existing = stored
        self._points[point_id] = (vector, {**existing, **payload})
        return True

    @staticmethod
    def _matches(payload: dict[str, Any], filters: dict[str, Any], now: float) -> bool:
        for field_name, value in filters.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                if payload.get(field_name) not in set(value):
                    return False
            elif payload.get(field_name) != value:
                return False
        if now and float(payload.get("expires_at") or 0) <= now:
            return False
        return True

    async def search(
        self, vector: list[float], filters: dict[str, Any], limit: int, now: float
    ) -> list[VectorMatch]:
        scored: list[VectorMatch] = []
        for point_id, (stored, payload) in self._points.items():
            if not self._matches(payload, filters, now):
                continue
            score = cosine(vector, stored)
            scored.append(VectorMatch(id=point_id, score=score, payload=payload))
        scored.sort(key=lambda match: match.score, reverse=True)
        return scored[:limit]

    async def delete_matching(self, filters: dict[str, Any]) -> int:
        doomed = [
            point_id
            for point_id, (_, payload) in self._points.items()
            if self._matches(payload, filters, now=0.0)
        ]
        for point_id in doomed:
            self._points.pop(point_id, None)
        return len(doomed)

    async def count(self) -> int:
        return len(self._points)

    async def healthy(self) -> bool:
        return self._ready

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "url": None,
            "collection": self.collection,
            "dim": self.dim,
            "hnsw_m": None,
            "ef_construct": None,
            "search_ef": None,
            "ready": self._ready,
            "error": None,
            "note": "Exact cosine over an in-process dict; no HNSW, no persistence.",
        }


def build_vector_store(
    *,
    backend: str,
    url: str,
    api_key: str | None,
    collection: str,
    dim: int,
    timeout_seconds: float = 5.0,
    hnsw_m: int = 16,
    hnsw_ef_construct: int = 100,
    search_ef: int = 64,
) -> VectorStore:
    if backend == "memory":
        return MemoryVectorStore(dim=dim, collection=collection)
    return QdrantVectorStore(
        url=url,
        api_key=api_key,
        collection=collection,
        dim=dim,
        timeout_seconds=timeout_seconds,
        hnsw_m=hnsw_m,
        hnsw_ef_construct=hnsw_ef_construct,
        search_ef=search_ef,
    )


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0
