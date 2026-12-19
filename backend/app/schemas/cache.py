from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CacheStatsOut(BaseModel):
    """Live cache counters. Every field is measured; none are estimates."""

    enabled: bool
    exact_hits: int
    semantic_hits: int
    hits: int
    misses: int
    lookups: int
    bypasses: int
    hit_rate: float
    coverage: float
    stores: dict[str, int]
    invalidations: int
    entries_invalidated: int
    guard_rejections: int
    avg_semantic_similarity: float | None
    latency_saved_ms: float
    avg_lookup_ms: float | None
    bypass_reasons: dict[str, int]
    guard_rejection_reasons: dict[str, int]
    backend: str
    generated_at: float
    status: dict[str, Any]


class CacheEntryOut(BaseModel):
    key: str
    kind: str
    scope: str
    query: str
    response_preview: str
    response_chars: int
    model: str
    provider: str
    simulated: bool
    finish_reason: str
    usage: dict[str, Any]
    latency_ms: float | None
    created_at: float
    expires_at: float
    ttl_remaining_seconds: float
    age_seconds: float
    conversation_id: str | None
    turn_depth: int
    hits: int


class CacheEntriesOut(BaseModel):
    items: list[CacheEntryOut]
    total: int


class CacheInvalidateRequest(BaseModel):
    scope: Literal["all", "key", "conversation"] = "all"
    key: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def _target_present(self) -> CacheInvalidateRequest:
        if self.scope == "key" and not self.key:
            raise ValueError("key is required when scope is 'key'")
        if self.scope == "conversation" and not self.conversation_id:
            raise ValueError("conversation_id is required when scope is 'conversation'")
        return self


class CacheInvalidateResponse(BaseModel):
    scope: str
    exact_deleted: int
    semantic_deleted: int
    entries_invalidated: int
