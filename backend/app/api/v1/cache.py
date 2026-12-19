"""Cache API: what the cache is doing, and how to take entries back out.

Reading is scoped to the caller: `entries` only ever lists the caller's own
entries, and invalidation only removes entries inside the caller's scope.
Nothing here exposes another user's prompts.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, RateLimit, get_container, get_current_user, get_db
from app.core.errors import NotFoundError, ServiceUnavailableError
from app.database.models import Conversation, User
from app.schemas.cache import (
    CacheEntriesOut,
    CacheEntryOut,
    CacheInvalidateRequest,
    CacheInvalidateResponse,
    CacheStatsOut,
)

router = APIRouter(prefix="/cache", tags=["cache"])


def _scope(user: User, container: Container) -> str:
    return f"user:{user.id}"


@router.get("/stats", response_model=CacheStatsOut, summary="Cache counters and backend status")
async def cache_stats(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> CacheStatsOut:
    cache = container.cache
    if cache is None:
        raise ServiceUnavailableError("The cache layer is not running")
    snapshot = await cache.stats_snapshot()
    status = await cache.status(scope=_scope(user, container))
    return CacheStatsOut(enabled=cache.enabled, **snapshot, status=status)


@router.get("/config", summary="Effective cache configuration")
async def cache_config(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    cache = container.cache
    if cache is None:
        raise ServiceUnavailableError("The cache layer is not running")
    return await cache.status(scope=_scope(user, container))


@router.get("/entries", response_model=CacheEntriesOut, summary="Your cached entries")
async def cache_entries(
    limit: int = Query(default=50, ge=1, le=200),
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> CacheEntriesOut:
    cache = container.cache
    if cache is None:
        raise ServiceUnavailableError("The cache layer is not running")
    scope = _scope(user, container)
    entries = await cache.entries(scope, limit=limit)
    return CacheEntriesOut(
        items=[CacheEntryOut(**entry) for entry in entries],
        total=await cache.entry_count(scope),
    )


@router.post(
    "/invalidate",
    response_model=CacheInvalidateResponse,
    summary="Invalidate cached entries you own",
    dependencies=[Depends(RateLimit("cache:invalidate"))],
)
async def invalidate(
    payload: CacheInvalidateRequest,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> CacheInvalidateResponse:
    cache = container.cache
    if cache is None:
        raise ServiceUnavailableError("The cache layer is not running")
    if payload.conversation_id:
        conversation = await db.get(Conversation, payload.conversation_id)
        if conversation is None or conversation.user_id != user.id:
            raise NotFoundError("Conversation not found")
    result = await cache.invalidate(
        scope=_scope(user, container),
        key=payload.key,
        conversation_id=payload.conversation_id,
        everything=payload.scope == "all",
    )
    return CacheInvalidateResponse(
        scope=payload.scope,
        exact_deleted=result.get("exact_deleted", 0),
        semantic_deleted=result.get("semantic_deleted", 0),
        entries_invalidated=result.get("entries_invalidated", 0),
    )
