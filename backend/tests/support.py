"""Test doubles: a provider that streams on demand and can be told to fail."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from app.core.errors import ProviderUnavailableError
from app.providers.base import (
    ChatProvider,
    GenerationParams,
    ProviderHealth,
    ProviderModel,
    StreamChunk,
    Usage,
)


class MockProvider(ChatProvider):
    name = "mock"
    label = "Mock provider (tests)"

    def __init__(
        self,
        *,
        reply: str = "This is a mocked answer for tests.",
        delay_seconds: float = 0.0,
        fail_before_output: bool = False,
        models: list[str] | None = None,
    ) -> None:
        self.reply = reply
        self.delay = delay_seconds
        self.fail_before_output = fail_before_output
        self._models = models or ["mock-small"]
        self.calls = 0

    async def health(self) -> ProviderHealth:
        if self.fail_before_output:
            return ProviderHealth(provider=self.name, status="unavailable", detail="down")
        return ProviderHealth(
            provider=self.name, status="healthy", latency_ms=0.1, models_available=len(self._models)
        )

    async def list_models(self) -> list[ProviderModel]:
        return [
            ProviderModel(id=model, label=model, provider=self.name, parameter_count="mock")
            for model in self._models
        ]

    def default_model(self) -> str:
        return self._models[0]

    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.calls += 1
        if self.fail_before_output:
            raise ProviderUnavailableError("mock provider is down")
        words = self.reply.split(" ")
        produced = 0
        for index, word in enumerate(words):
            if cancel_event is not None and cancel_event.is_set():
                yield StreamChunk(type="done", finish_reason="cancelled")
                return
            if produced >= params.max_tokens:
                break
            produced += 1
            yield StreamChunk(type="delta", text=word if index == 0 else " " + word)
            if self.delay:
                await asyncio.sleep(self.delay)
        yield StreamChunk(
            type="usage",
            usage=Usage(prompt_tokens=11, completion_tokens=produced),
        )
        yield StreamChunk(type="done", finish_reason="stop")


class ScriptedEmbedder:
    """Test embedder with hand-set vectors.

    Validation and reuse logic must be testable without depending on how well a
    real transformer happens to score a particular paraphrase, so tests supply
    the vectors and therefore the similarity.
    """

    is_fallback = False
    name = "scripted"
    model = "scripted"

    def __init__(self, vectors: dict[str, list[float]] | None = None, dim: int = 8) -> None:
        self.dim = dim
        self._vectors = {text.strip().lower(): value for text, value in (vectors or {}).items()}
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        key = text.strip().lower()
        if key in self._vectors:
            return list(self._vectors[key])
        import hashlib

        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        vector = [((digest[index] / 255.0) - 0.5) for index in range(self.dim)]
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    async def embed_many(self, texts) -> list[list[float]]:
        return [await self.embed(text) for text in texts]

    def status(self) -> dict:
        return {
            "backend": "scripted",
            "model": "scripted",
            "dim": self.dim,
            "device": "cpu",
            "loaded": True,
            "load_ms": 0.0,
            "is_fallback": False,
        }
