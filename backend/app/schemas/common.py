from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    code: str = Field(examples=["rate_limited"])
    message: str
    details: Any | None = None
    request_id: str | None = None
    timestamp: str | None = None


class ErrorResponse(BaseModel):
    """The only error shape the API returns."""

    error: ErrorDetail


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int
