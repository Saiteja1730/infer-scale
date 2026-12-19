from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class InferenceRequestOut(BaseModel):
    id: str
    provider: str
    model: str
    simulated: bool
    status: str
    streamed: bool
    prompt_tokens: int
    completion_tokens: int
    usage_estimated: bool
    latency_ms: float | None
    ttft_ms: float | None
    tokens_per_second: float | None
    finish_reason: str | None
    error_code: str | None
    conversation_id: str | None
    created_at: datetime
    completed_at: datetime | None
    cache_hit: bool = False
    cache_kind: str | None = None
    cache_similarity: float | None = None
    cache_key: str | None = None
    cache_bypass_reason: str | None = None
    saved_prompt_tokens: int = 0
    saved_completion_tokens: int = 0

    model_config = {"from_attributes": True}


class CancelResponse(BaseModel):
    request_id: str
    status: str
    cancelled: bool
    detail: str | None = None


class ConversationOut(BaseModel):
    id: str
    title: str
    provider: str | None
    model: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    token_count: int | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]
