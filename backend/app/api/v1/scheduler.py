"""Scheduler endpoints: live slots, the queue, and admission counters."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import Container, get_container, get_current_user
from app.database.models import User

router = APIRouter(tags=["scheduler"])


@router.get("/scheduler", summary="Live scheduler state: slots, queue, counters, limits")
async def state(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    if container.scheduler is None:
        return {"enabled": False, "detail": "the scheduler is not configured on this process"}
    snapshot = container.scheduler.snapshot()
    snapshot["active_requests"] = container.active.snapshot()
    return snapshot


@router.get("/scheduler/queue", summary="Only the waiting requests, in admission order")
async def queue(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    if container.scheduler is None:
        return {"enabled": False, "queue": []}
    snapshot = container.scheduler.snapshot()
    return {
        "enabled": snapshot["enabled"],
        "queue": snapshot["queue"],
        "queue_depth": snapshot["queue_depth"],
        "limits": snapshot["limits"],
        "counters": snapshot["counters"],
    }
