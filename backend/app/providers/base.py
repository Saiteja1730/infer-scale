"""The one interface every inference backend implements.

The gateway only ever talks to `ChatProvider`. Adding vLLM, TGI or a hosted
endpoint later means adding one class here, not touching the API layer.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Literal

ProviderStatus = Literal["healthy", "degraded", "unavailable"]
ChunkType = Literal["delta", "usage", "done"]


@dataclass(slots=True)
class ProviderModel:
    id: str
    label: str
    provider: str
    simulated: bool = False
    parameter_count: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    description: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class ProviderHealth:
    provider: str
    status: ProviderStatus
    simulated: bool = False
    latency_ms: float | None = None
    detail: str | None = None
    models_available: int | None = None
    checked_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    @property
    def is_usable(self) -> bool:
        return self.status in ("healthy", "degraded")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass(slots=True)
class StreamChunk:
    type: ChunkType
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None


@dataclass(slots=True)
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 512
    seed: int | None = None
    stop: list[str] | None = None


class ChatProvider(ABC):
    """A chat-completion backend.

    `stream` is an async iterator of deltas that ends with a `usage` chunk
    (when the backend can report token counts) and a `done` chunk. Callers
    stop iterating to cancel; providers must release their connection when the
    generator is closed.
    """

    name: str = "provider"
    simulated: bool = False
    label: str = "Provider"

    @abstractmethod
    async def health(self) -> ProviderHealth: ...

    @abstractmethod
    async def list_models(self) -> list[ProviderModel]: ...

    @abstractmethod
    def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]: ...

    async def close(self) -> None:  # pragma: no cover - default no-op
        return None

    def default_model(self) -> str | None:
        return None

    def model_metadata(self, model: str) -> dict | None:
        """Raw model metadata when the provider can expose it.

        The in-process llama.cpp provider returns the GGUF header, which carries
        the layer and head counts the router uses for its KV-cache estimate.
        Returning None is fine: the router falls back to its published catalogue.
        """
        return None
