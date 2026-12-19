from __future__ import annotations

from pydantic import BaseModel


class ModelOut(BaseModel):
    id: str
    label: str
    provider: str
    simulated: bool = False
    parameter_count: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    description: str | None = None


class ProviderHealthOut(BaseModel):
    provider: str
    status: str
    simulated: bool = False
    latency_ms: float | None = None
    detail: str | None = None
    models_available: int | None = None
    checked_at: str


class ProviderOut(BaseModel):
    name: str
    label: str
    simulated: bool
    models: list[ModelOut]
    health: ProviderHealthOut
