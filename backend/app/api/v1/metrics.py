from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.api.deps import Container, get_container, get_current_user
from app.database.models import User

router = APIRouter(tags=["metrics"])


@router.get("/metrics", summary="Request, token and latency metrics for this process")
async def metrics(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    snapshot = container.metrics.snapshot()
    cache = container.cache
    cache_snapshot = await cache.stats_snapshot() if cache is not None else None
    return {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        **snapshot,
        "cache": {
            "enabled": bool(cache and cache.enabled),
            "exact_hits": (cache_snapshot or {}).get("exact_hits", 0),
            "semantic_hits": (cache_snapshot or {}).get("semantic_hits", 0),
            "misses": (cache_snapshot or {}).get("misses", 0),
            "hit_rate": (cache_snapshot or {}).get("hit_rate", 0.0),
            "bypasses": (cache_snapshot or {}).get("bypasses", 0),
            "latency_saved_ms": (cache_snapshot or {}).get("latency_saved_ms", 0.0),
            "backend": (cache_snapshot or {}).get("backend"),
        },
        "active": container.active.snapshot(),
        "scheduler": {
            # Phase 3 adds the admission controller and queue. Until then there
            # is no queue, so these are the real values, not placeholders.
            "queue_depth": 0,
            "max_concurrency": None,
            "queued": 0,
            "note": "Request scheduling is Phase 3; requests execute as they arrive.",
        },
    }



