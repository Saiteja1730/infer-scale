from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, RateLimit, get_container, get_current_user, get_db
from app.core.errors import ConflictError, NotFoundError
from app.database.models import InferenceRequest, User
from app.schemas.common import Page
from app.schemas.requests import CancelResponse, InferenceRequestOut

router = APIRouter(prefix="/requests", tags=["requests"])


@router.get("", response_model=Page[InferenceRequestOut], summary="Your recent requests")
async def list_requests(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: str | None = Query(default=None, alias="status"),
    cache_filter: str | None = Query(
        default=None,
        alias="cache",
        pattern="^(hit|miss|bypass)$",
        description="hit: served from cache; bypass: the guards kept it out; miss: looked up and not found",
    ),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Page[InferenceRequestOut]:
    conditions = [InferenceRequest.user_id == user.id]
    if status_filter:
        conditions.append(InferenceRequest.status == status_filter)
    if cache_filter == "hit":
        conditions.append(InferenceRequest.cache_hit.is_(True))
    elif cache_filter == "bypass":
        conditions.append(InferenceRequest.cache_bypass_reason.is_not(None))
    elif cache_filter == "miss":
        conditions.append(InferenceRequest.cache_hit.is_(False))
        conditions.append(InferenceRequest.cache_bypass_reason.is_(None))
    total = await db.scalar(
        select(func.count()).select_from(InferenceRequest).where(*conditions)
    )
    rows = (
        await db.scalars(
            select(InferenceRequest)
            .where(*conditions)
            .order_by(InferenceRequest.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return Page[InferenceRequestOut](
        items=[InferenceRequestOut.model_validate(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/{request_id}", response_model=InferenceRequestOut, summary="One request")
async def get_request(
    request_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> InferenceRequestOut:
    row = await db.get(InferenceRequest, request_id)
    if row is None or row.user_id != user.id:
        raise NotFoundError("Request not found")
    return InferenceRequestOut.model_validate(row)


@router.post(
    "/{request_id}/cancel",
    response_model=CancelResponse,
    summary="Cancel an in-flight request",
    dependencies=[Depends(RateLimit("requests:cancel"))],
)
async def cancel_request(
    request_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> CancelResponse:
    if container.scheduler is not None:
        where = await container.scheduler.cancel(request_id, user_id=user.id)
        if where == "queued":
            return CancelResponse(
                request_id=request_id,
                status="cancelled",
                cancelled=True,
                detail="The request was removed from the queue before it started.",
            )
    active = container.active.cancel(request_id, user.id)
    if active is not None:
        return CancelResponse(
            request_id=request_id,
            status="cancelling",
            cancelled=True,
            detail="The stream stops after the current token.",
        )
    row = await db.get(InferenceRequest, request_id)
    if row is None or row.user_id != user.id:
        raise NotFoundError("Request not found")
    if row.status in ("completed", "cancelled", "error"):
        raise ConflictError(f"Request already finished with status '{row.status}'")
    row.status = "cancelled"
    row.finish_reason = "cancelled"
    row.completed_at = datetime.now(tz=timezone.utc)
    await db.commit()
    return CancelResponse(
        request_id=request_id,
        status="cancelled",
        cancelled=True,
        detail="The request was not running in this process; marked cancelled.",
    )


@router.get(
    "/active/now", response_model=list[dict], summary="In-flight requests (this process)"
)
async def active_requests(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> list[dict]:
    return [item for item in container.active.snapshot() if item["user_id"] == user.id]
