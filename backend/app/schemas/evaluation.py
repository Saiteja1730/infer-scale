"""Evaluation result models.

The harness computes every score; the API stores and returns it. Nothing here
derives a score from anything except the fields it was given, and every scored
field is optional so "no answer" is never silently recorded as a wrong answer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class CheckResult(BaseModel):
    name: str = Field(max_length=60)
    passed: bool
    detail: str | None = Field(default=None, max_length=400)


class EvaluationResultIn(BaseModel):
    config_key: str = Field(min_length=1, max_length=60)
    model: str | None = Field(default=None, max_length=160)
    quantization: str | None = Field(default=None, max_length=20)
    item_id: str = Field(min_length=1, max_length=80)
    category: str = Field(min_length=1, max_length=40)
    difficulty: str | None = Field(default=None, max_length=20)
    prompt: str = Field(max_length=20_000)
    expected: str | None = Field(default=None, max_length=20_000)
    answer: str | None = Field(default=None, max_length=8_000)
    correct: bool | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    exact_match: bool | None = None
    json_valid: bool | None = None
    grounded: bool | None = None
    semantic_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    checks: list[CheckResult] = Field(default_factory=list, max_length=20)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    completion_tokens: int | None = Field(default=None, ge=0)
    tokens_per_second: float | None = Field(default=None, ge=0.0)
    error: str | None = Field(default=None, max_length=400)


class EvaluationRunIn(BaseModel):
    external_id: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=1, max_length=200)
    suite: str = Field(min_length=1, max_length=80)
    dataset_digest: str | None = Field(default=None, max_length=64)
    status: str = Field(default="completed", max_length=20)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list, max_length=40)
    notes: str | None = Field(default=None, max_length=4000)
    results: list[EvaluationResultIn] = Field(default_factory=list)

    @field_validator("findings")
    @classmethod
    def _bound_findings(cls, value: list[str]) -> list[str]:
        return [item[:600] for item in value]


class EvaluationResultOut(EvaluationResultIn):
    id: str
    position: int

    model_config = {"from_attributes": True}


class EvaluationRunSummary(BaseModel):
    id: str
    external_id: str
    label: str
    suite: str
    status: str
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    result_count: int
    summary: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunOut(EvaluationRunSummary):
    dataset_digest: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    notes: str | None = None
    results: list[EvaluationResultOut] = Field(default_factory=list)


class EvaluationOverview(BaseModel):
    runs: list[EvaluationRunSummary]
    latest_by_suite: dict[str, EvaluationRunSummary] = Field(default_factory=dict)
