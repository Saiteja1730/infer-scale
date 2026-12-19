"""Administrator endpoints.

Every route here depends on ``require_admin``, which returns 403 for a normal
account. The routes exist so the deployment can be operated without a database
client: promote an operator, disable an account, read the audit trail, and see
how much of the gateway is in use.

Nothing here can read another user's prompts. The audit trail records actions
and metadata, never message content, and the statistics are counts.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, get_container, get_db, require_admin
from app.core.errors import BadRequestError, NotFoundError
from app.database.models import ApiKey, AuditLog, InferenceRequest, User
from app.schemas.admin import (
    AdminStatsOut,
    AdminUserOut,
    AdminUserUpdate,
    AuditEventOut,
)
from app.schemas.common import Page

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.get("/users", response_model=Page[AdminUserOut], summary="List accounts")
async def list_users(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> Page[AdminUserOut]:
    total = await db.scalar(select(func.count()).select_from(User))
    rows = (
        await db.scalars(
            select(User).order_by(User.created_at.desc()).limit(limit).offset(offset)
        )
    ).all()
    return Page[AdminUserOut](
        items=[AdminUserOut.model_validate(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.patch("/users/{user_id}", response_model=AdminUserOut, summary="Change a role or disable an account")
async def update_user(
    user_id: str,
    payload: AdminUserUpdate,
    request: Request,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> AdminUserOut:
    user = await db.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found")
    if user.id == admin.id and payload.is_active is False:
        raise BadRequestError("An administrator cannot disable their own account")
    if user.id == admin.id and payload.role == "user":
        raise BadRequestError("An administrator cannot demote their own account")
    changed: dict[str, object] = {}
    if payload.role is not None and payload.role != user.role:
        changed["role"] = payload.role
        user.role = payload.role
    if payload.is_active is not None and payload.is_active != user.is_active:
        changed["is_active"] = payload.is_active
        user.is_active = payload.is_active
    if changed:
        await db.commit()
        await db.refresh(user)
    if container.audit is not None:
        await container.audit.record(
            "admin.user.update",
            user_id=admin.id,
            target_type="user",
            target_id=user.id,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            detail={"changed": changed},
        )
    return AdminUserOut.model_validate(user)


@router.get("/audit", response_model=Page[AuditEventOut], summary="Security audit trail")
async def list_audit(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    action: str | None = Query(default=None, max_length=60),
    outcome: str | None = Query(default=None, max_length=20),
    user_id: str | None = Query(default=None, max_length=40),
    db: AsyncSession = Depends(get_db),
) -> Page[AuditEventOut]:
    conditions = []
    if action:
        conditions.append(AuditLog.action == action)
    if outcome:
        conditions.append(AuditLog.outcome == outcome)
    if user_id:
        conditions.append(AuditLog.user_id == user_id)
    total = await db.scalar(select(func.count()).select_from(AuditLog).where(*conditions))
    rows = (
        await db.scalars(
            select(AuditLog)
            .where(*conditions)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return Page[AuditEventOut](
        items=[AuditEventOut.model_validate(row) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/stats", response_model=AdminStatsOut, summary="Deployment counts")
async def stats(
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> AdminStatsOut:
    users = await db.scalar(select(func.count()).select_from(User))
    active_keys = await db.scalar(
        select(func.count()).select_from(ApiKey).where(ApiKey.revoked_at.is_(None))
    )
    requests = await db.scalar(select(func.count()).select_from(InferenceRequest))
    errors = await db.scalar(
        select(func.count())
        .select_from(InferenceRequest)
        .where(InferenceRequest.status == "error")
    )
    audit_events = await db.scalar(select(func.count()).select_from(AuditLog))
    return AdminStatsOut(
        users=int(users or 0),
        api_keys_active=int(active_keys or 0),
        inference_requests=int(requests or 0),
        inference_errors=int(errors or 0),
        audit_events=int(audit_events or 0),
        metrics=container.metrics.snapshot(),
    )
