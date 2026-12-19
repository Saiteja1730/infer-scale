"""Laboratory schemas: what the harness posts and what the dashboard reads.

The status field is the important one. A trial is ``measured`` only when a real
number came back; ``estimated`` when the figure is a model or a theoretical
formula; ``unavailable`` when the run could not happen here; ``not_supported``
when the backend has no such feature; ``not_implemented`` when InferScale has
not built it. The dashboard renders each state differently, so a missing number
can never be mistaken for a zero.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TrialStatus = Literal["measured", "estimated", "unavailable", "not_supported", "not_implemented"]
ExperimentStatus = Literal["completed", "partial", "unavailable"]


class LabTrialIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    variant: str = Field(min_length=1, max_length=80)
    status: TrialStatus = "measured"
    status_reason: str | None = Field(default=None, max_length=1200)
    metrics: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)


class LabExperimentIn(BaseModel):
    """One experiment as the harness measured it."""

    external_id: str = Field(min_length=1, max_length=160)
    experiment: str = Field(min_length=1, max_length=60)
    title: str = Field(min_length=1, max_length=200)
    question: str | None = Field(default=None, max_length=600)
    backend: str | None = Field(default=None, max_length=200)
    status: ExperimentStatus = "completed"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    notes: str | None = Field(default=None, max_length=4000)
    trials: list[LabTrialIn] = Field(default_factory=list, max_length=120)


class LabTrialOut(LabTrialIn):
    model_config = ConfigDict(from_attributes=True)

    id: str
    position: int


class LabExperimentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    external_id: str
    experiment: str
    title: str
    status: str
    backend: str | None
    started_at: datetime | None
    created_at: datetime
    trial_count: int = 0
    measured_count: int = 0
    unavailable_count: int = 0


class LabExperimentOut(LabExperimentSummary):
    question: str | None
    finished_at: datetime | None
    config: dict[str, Any]
    environment: dict[str, Any]
    findings: list[str]
    notes: str | None
    trials: list[LabTrialOut] = Field(default_factory=list)


class LabOverview(BaseModel):
    experiments: list[LabExperimentSummary]
    latest_by_key: dict[str, str]
    keys: list[str]


class LabInternals(BaseModel):
    mechanisms: list[dict[str, Any]]
    counts: dict[str, int]
    status_labels: dict[str, str]
