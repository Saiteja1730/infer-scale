"""Benchmark run schemas: what the harness posts and what the dashboard reads.

Every latency field is optional on purpose. A concurrency level where nothing
succeeded has no p95, and null says that; a zero would say something false.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkMeasurementIn(BaseModel):
    concurrency: int = Field(ge=1, le=1000)
    phase: Literal["measured", "warmup"] = "measured"
    requests: int = Field(default=0, ge=0)
    successes: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)
    error_breakdown: dict[str, int] = Field(default_factory=dict)
    wall_seconds: float = Field(default=0.0, ge=0.0)
    rps: float | None = None
    output_tokens_total: int = Field(default=0, ge=0)
    tokens_per_second: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p95_ms: float | None = None
    tpot_p99_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    queue_wait_p50_ms: float | None = None
    queue_wait_p95_ms: float | None = None
    queue_wait_p99_ms: float | None = None
    active_max: int = Field(default=0, ge=0)
    active_mean: float | None = None
    submitted_max: int = Field(default=0, ge=0)
    queue_depth_mean: float | None = None
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    cache_bypasses: int = Field(default=0, ge=0)
    cache_disabled: int = Field(default=0, ge=0)
    hit_rate: float | None = None
    memory_rss_peak_mb: float | None = None
    memory_used_peak_mb: float | None = None
    skipped: bool = False
    skip_reason: str | None = Field(default=None, max_length=400)


class BenchmarkRunIn(BaseModel):
    """A complete run as the harness measured it."""

    external_id: str = Field(min_length=1, max_length=120)
    label: str = Field(min_length=1, max_length=200)
    scenario: str = Field(min_length=1, max_length=40)
    # "locust" is retained so a row stored by the removed Locust path still
    # validates; new runs come from the Python harness.
    harness: Literal["python-async", "locust", "manual"] = "python-async"
    status: Literal["completed", "partial", "failed"] = "completed"
    started_at: datetime
    finished_at: datetime | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None
    #: Bounded here as well as in the route: an unbounded list would let one
    #: request build an arbitrarily large object before the route runs.
    measurements: list[BenchmarkMeasurementIn] = Field(default_factory=list, max_length=120)


class BenchmarkMeasurementOut(BenchmarkMeasurementIn):
    model_config = ConfigDict(from_attributes=True)

    id: str


class BenchmarkRunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    external_id: str
    label: str
    scenario: str
    harness: str
    status: str
    started_at: datetime
    finished_at: datetime | None
    created_at: datetime
    measurement_count: int = 0
    notes: str | None = None


class BenchmarkRunOut(BenchmarkRunSummary):
    config: dict[str, Any]
    environment: dict[str, Any]
    summary: dict[str, Any]
    measurements: list[BenchmarkMeasurementOut] = Field(default_factory=list)


class BenchmarkOverview(BaseModel):
    runs: list[BenchmarkRunSummary]
    latest_by_scenario: dict[str, str]
    scenarios: list[str]
