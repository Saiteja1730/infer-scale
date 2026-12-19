"""Request traces: where a request's time went, stage by stage.

A trace is readable by the account that made the request. Another account's
trace returns 404, exactly like another account's conversation: the id is not
a capability.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import Container, get_container, get_current_user
from app.core.errors import NotFoundError
from app.database.models import User

router = APIRouter(prefix="/traces", tags=["traces"])


@router.get("", summary="Recent traces for the current account")
async def recent_traces(
    limit: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict[str, Any]:
    store = container.traces
    if store is None:
        return {"count": 0, "traces": [], "note": "Tracing is disabled"}
    traces = store.recent(limit, user_id=user.id)
    return {
        "count": len(traces),
        "capacity": store.capacity,
        "dropped": store.dropped,
        "traces": [trace.to_dict() for trace in traces],
    }


@router.get("/{request_id}", summary="One request trace")
async def get_trace(
    request_id: str,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict[str, Any]:
    store = container.traces
    trace = store.get(request_id) if store is not None else None
    if trace is None or trace.user_id != user.id:
        raise NotFoundError("Trace not found")
    return trace.to_dict()
