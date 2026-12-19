"""Admin request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AdminUserOut(BaseModel):
    id: str
    email: str
    full_name: str | None
    role: str
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class AdminUserUpdate(BaseModel):
    role: Literal["user", "admin"] | None = None
    is_active: bool | None = None


class AuditEventOut(BaseModel):
    id: str
    user_id: str | None
    action: str
    outcome: str
    target_type: str | None
    target_id: str | None
    ip_address: str | None
    request_id: str | None
    detail: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


class AdminStatsOut(BaseModel):
    users: int
    api_keys_active: int
    inference_requests: int
    inference_errors: int
    audit_events: int
    metrics: dict[str, Any]
