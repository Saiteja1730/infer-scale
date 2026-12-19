"""Phase 1 schema: users, conversations, messages, inference requests.

PostgreSQL in Compose, SQLite for laptop development; both are reached through
SQLAlchemy's async engine. Column types stay portable between the two.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


class UTCDateTime(TypeDecorator):
    """Timezone-aware timestamps on every backend.

    SQLite drops tzinfo, so a naive value read back would be interpreted in the
    browser's local zone. This decorator stores UTC and always returns an aware
    UTC datetime, which is what the API contract promises.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("usr"))
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(120))
    hashed_password: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(20), default="user", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    conversations: Mapped[list[Conversation]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    requests: Mapped[list[InferenceRequest]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("conv"))
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), default="New conversation")
    provider: Mapped[str | None] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utcnow, onupdate=utcnow
    )

    user: Mapped[User] = relationship(back_populates="conversations")
    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("msg"))
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    request_id: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")

    __table_args__ = (Index("ix_messages_conversation_created", "conversation_id", "created_at"),)


class InferenceRequest(Base):
    """One gateway request, streamed or not.

    This is the record the dashboard lists and the source for latency and token
    metrics. `simulated` is persisted so a simulated response can never be
    mistaken for real inference after the fact.
    """

    __tablename__ = "inference_requests"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("req"))
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True
    )
    provider: Mapped[str] = mapped_column(String(40), nullable=False)
    model: Mapped[str] = mapped_column(String(120), nullable=False)
    simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    streamed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    usage_estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    ttft_ms: Mapped[float | None] = mapped_column(Float)
    tokens_per_second: Mapped[float | None] = mapped_column(Float)
    finish_reason: Mapped[str | None] = mapped_column(String(40))
    error_code: Mapped[str | None] = mapped_column(String(60))
    parameters: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    # --- cache provenance (Phase 2) ------------------------------------
    # `cache_hit` says the answer came from the cache; `cache_kind` says which
    # cache. Tokens actually spent are in prompt_tokens/completion_tokens and
    # are zero on a hit; the tokens the cached answer originally cost are in
    # saved_*_tokens, so a saved token is never counted as a spent one.
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cache_kind: Mapped[str | None] = mapped_column(String(16))
    cache_similarity: Mapped[float | None] = mapped_column(Float)
    cache_key: Mapped[str | None] = mapped_column(String(64))
    cache_bypass_reason: Mapped[str | None] = mapped_column(String(40))
    saved_prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    saved_completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # --- routing and scheduling (Phase 3) -------------------------------
    # What the router decided and why. `routing_decision` keeps the full
    # explanation, because a decision without its reasons cannot be audited
    # after the fact.
    complexity: Mapped[str | None] = mapped_column(String(16))
    complexity_confidence: Mapped[float | None] = mapped_column(Float)
    complexity_mode: Mapped[str | None] = mapped_column(String(24))
    routing_mode: Mapped[str | None] = mapped_column(String(24))
    admission_decision: Mapped[str | None] = mapped_column(String(24))
    priority: Mapped[str | None] = mapped_column(String(16))
    queue_wait_ms: Mapped[float | None] = mapped_column(Float)
    kv_cache_bytes: Mapped[int | None] = mapped_column(Integer)
    estimated_total_ms: Mapped[float | None] = mapped_column(Float)
    routing_decision: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime())

    user: Mapped[User] = relationship(back_populates="requests")

    __table_args__ = (
        Index("ix_requests_user_created", "user_id", "created_at"),
        Index("ix_requests_status", "status"),
        Index("ix_requests_cache", "cache_hit", "cache_kind"),
    )


class BenchmarkRun(Base):
    """One benchmark execution: the configuration it used and what it measured.

    A run is stored with the environment that produced it, because a number
    without its hardware, model and settings is not comparable to anything.
    Nothing here is synthesised: the harness posts what it measured, and a
    concurrency level it could not run is stored as a skipped row with a reason
    rather than dropped.
    """

    __tablename__ = "benchmark_runs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("brun"))
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    # The harness's own id, so re-posting the same run is detectable.
    external_id: Mapped[str] = mapped_column(String(120), nullable=False)
    label: Mapped[str] = mapped_column(String(200), nullable=False)
    scenario: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    harness: Mapped[str] = mapped_column(String(40), default="python-async", nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="completed", nullable=False)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    environment: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    measurements: Mapped[list[BenchmarkMeasurement]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="BenchmarkMeasurement.concurrency"
    )

    __table_args__ = (
        Index("ix_benchmark_runs_user_created", "user_id", "created_at"),
        Index("ix_benchmark_runs_user_external", "user_id", "external_id", unique=True),
    )


class BenchmarkMeasurement(Base):
    """One concurrency level of one run.

    Percentiles are null when nothing succeeded at that level, which is a
    different statement from zero latency. `skipped` with `skip_reason` records
    a level the hardware could not run.
    """

    __tablename__ = "benchmark_measurements"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("bmeas"))
    run_id: Mapped[str] = mapped_column(
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    concurrency: Mapped[int] = mapped_column(Integer, nullable=False)
    phase: Mapped[str] = mapped_column(String(16), default="measured", nullable=False)
    requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    successes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    errors: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_breakdown: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    wall_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    rps: Mapped[float | None] = mapped_column(Float)
    output_tokens_total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_per_second: Mapped[float | None] = mapped_column(Float)
    ttft_p50_ms: Mapped[float | None] = mapped_column(Float)
    ttft_p95_ms: Mapped[float | None] = mapped_column(Float)
    ttft_p99_ms: Mapped[float | None] = mapped_column(Float)
    tpot_p50_ms: Mapped[float | None] = mapped_column(Float)
    tpot_p95_ms: Mapped[float | None] = mapped_column(Float)
    tpot_p99_ms: Mapped[float | None] = mapped_column(Float)
    e2e_p50_ms: Mapped[float | None] = mapped_column(Float)
    e2e_p95_ms: Mapped[float | None] = mapped_column(Float)
    e2e_p99_ms: Mapped[float | None] = mapped_column(Float)
    queue_wait_p50_ms: Mapped[float | None] = mapped_column(Float)
    queue_wait_p95_ms: Mapped[float | None] = mapped_column(Float)
    queue_wait_p99_ms: Mapped[float | None] = mapped_column(Float)
    active_max: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    active_mean: Mapped[float | None] = mapped_column(Float)
    submitted_max: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    queue_depth_mean: Mapped[float | None] = mapped_column(Float)
    cache_hits: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cache_misses: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cache_bypasses: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # Requests that never consulted the cache because it is switched off. Kept
    # apart from a guard bypass: "the cache was off" and "the cache refused"
    # are different facts, and only the second is a reuse decision.
    cache_disabled: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    hit_rate: Mapped[float | None] = mapped_column(Float)
    memory_rss_peak_mb: Mapped[float | None] = mapped_column(Float)
    memory_used_peak_mb: Mapped[float | None] = mapped_column(Float)
    skipped: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    skip_reason: Mapped[str | None] = mapped_column(String(400))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)

    run: Mapped[BenchmarkRun] = relationship(back_populates="measurements")

    __table_args__ = (
        Index("ix_benchmark_measurements_run", "run_id", "concurrency"),
    )
