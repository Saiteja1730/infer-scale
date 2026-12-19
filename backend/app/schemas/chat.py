from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Role = Literal["system", "user", "assistant"]


class ChatMessageIn(BaseModel):
    role: Role
    content: str = Field(min_length=1, max_length=32_000)


class ContextDocumentIn(BaseModel):
    """A document the answer must be grounded in.

    Documents are hashed into the cache key and into the semantic-cache filter,
    so two requests over different documents can never share an answer, and a
    request with documents is never offered a semantic match.
    """

    id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=200)
    content: str = Field(min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=200)
    model: str | None = Field(default=None, max_length=120)
    provider: str | None = Field(
        default=None,
        max_length=40,
        description="Provider name, or 'auto' to use the configured chain",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    seed: int | None = Field(default=None, ge=0)
    conversation_id: str | None = Field(default=None, max_length=40)
    system_prompt: str | None = Field(default=None, max_length=8000)
    context: list[ContextDocumentIn] | None = Field(
        default=None,
        max_length=20,
        description="Documents to ground the answer in; part of the cache key",
    )
    cache: bool | None = Field(
        default=None,
        description="false bypasses the cache for this request; null uses the server default",
    )
    priority: Literal["interactive", "normal", "batch"] = Field(
        default="normal",
        description=(
            "Scheduling priority. interactive runs before normal, normal before batch; "
            "a waiting request gains a level over time so nothing starves."
        ),
    )

    @model_validator(mode="after")
    def _has_user_message(self) -> ChatRequest:
        if not any(m.role == "user" for m in self.messages):
            raise ValueError("at least one user message is required")
        return self


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated: bool = False


class CacheInfoOut(BaseModel):
    """What the cache did for this request, and why."""

    hit: bool
    kind: str | None = None
    cacheable: bool = True
    exact: str | None = None
    semantic: str | None = None
    semantic_reason: str | None = None
    bypass_reason: str | None = None
    bypass_reasons: list[str] = Field(default_factory=list)
    similarity: float | None = None
    threshold: float | None = None
    lookup_ms: float | None = None
    key: str | None = None
    scope: str | None = None
    saved_prompt_tokens: int = 0
    saved_completion_tokens: int = 0
    age_seconds: float | None = None
    ttl_remaining_seconds: float | None = None
    validation: dict | None = None


class ChatResponse(BaseModel):
    id: str
    created_at: datetime
    provider: str
    model: str
    simulated: bool
    content: str
    finish_reason: str
    usage: UsageOut
    latency_ms: float
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    conversation_id: str | None = None
    fallback_from: str | None = None
    max_tokens_applied: int
    cache: CacheInfoOut | None = None
    routing: dict | None = None


class ChatMeta(BaseModel):
    """Payload of the first SSE event; enough to render the response header."""

    request_id: str
    provider: str
    provider_label: str
    model: str
    simulated: bool
    fallback_from: str | None = None
    conversation_id: str | None = None
    created_at: datetime
    temperature: float
    top_p: float
    max_tokens: int
    prompt_tokens_estimated: int
    cache: dict | None = None
    routing: dict | None = None
