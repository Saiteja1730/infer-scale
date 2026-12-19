"""Ollama provider: local CPU (or GPU) inference over Ollama's HTTP API."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.core.errors import ModelNotFoundError, ProviderError, ProviderUnavailableError
from app.core.logging import get_logger
from app.inference.tokens import estimate_messages_tokens, estimate_tokens
from app.providers.base import (
    ChatProvider,
    GenerationParams,
    ProviderHealth,
    ProviderModel,
    StreamChunk,
    Usage,
)

log = get_logger("app.providers.ollama")


class OllamaProvider(ChatProvider):
    name = "ollama"
    label = "Ollama (local)"

    def __init__(
        self,
        base_url: str,
        *,
        configured_models: list[str] | None = None,
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.configured_models = configured_models or []
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url, timeout=httpx.Timeout(timeout_seconds, connect=3.0)
        )
        self._owns_client = client is None

    # --- discovery -----------------------------------------------------
    async def _tags(self) -> list[dict[str, Any]]:
        response = await self._client.get("/api/tags", timeout=3.0)
        response.raise_for_status()
        payload = response.json()
        return list(payload.get("models", []))

    async def health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            tags = await self._tags()
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail=f"Ollama not reachable at {self.base_url}: {type(exc).__name__}",
            )
        latency = round((time.perf_counter() - started) * 1000, 2)
        installed = [m.get("name", "") for m in tags]
        detail = (
            f"{len(installed)} model(s) installed"
            if installed
            else "Ollama is running but no models are installed (try `ollama pull qwen2.5:0.5b`)"
        )
        return ProviderHealth(
            provider=self.name,
            status="healthy" if installed else "degraded",
            latency_ms=latency,
            detail=detail,
            models_available=len(installed),
        )

    async def list_models(self) -> list[ProviderModel]:
        models: list[ProviderModel] = []
        try:
            tags = await self._tags()
        except httpx.HTTPError:
            tags = []
        seen: set[str] = set()
        for entry in tags:
            name = entry.get("name") or entry.get("model")
            if not name or name in seen:
                continue
            seen.add(name)
            details = entry.get("details") or {}
            models.append(
                ProviderModel(
                    id=name,
                    label=name,
                    provider=self.name,
                    parameter_count=details.get("parameter_count"),
                    quantization=details.get("quantization_level"),
                    description="Installed in Ollama",
                )
            )
        for name in self.configured_models:
            if name not in seen:
                models.append(
                    ProviderModel(
                        id=name,
                        label=name,
                        provider=self.name,
                        description="Configured but not installed (run `ollama pull`)",
                    )
                )
        return models

    def default_model(self) -> str | None:
        return self.configured_models[0] if self.configured_models else None

    # --- generation ----------------------------------------------------
    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        options: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "num_predict": params.max_tokens,
        }
        if params.seed is not None:
            options["seed"] = params.seed
        if params.stop:
            options["stop"] = params.stop
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        produced_chars = 0
        final: dict[str, Any] = {}
        try:
            async with self._client.stream(
                "POST", "/api/chat", json=body, timeout=None
            ) as response:
                if response.status_code == 404:
                    await response.aread()
                    raise ModelNotFoundError(
                        f"Model '{model}' is not installed in Ollama",
                        details={"provider": self.name, "model": model},
                    )
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:500]
                    raise ProviderError(
                        f"Ollama returned HTTP {response.status_code}",
                        details={"provider": self.name, "body": detail},
                    )
                async for line in response.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        yield StreamChunk(type="done", finish_reason="cancelled")
                        return
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in event:
                        raise ProviderError(
                            f"Ollama error: {event['error']}",
                            details={"provider": self.name},
                        )
                    text = (event.get("message") or {}).get("content") or ""
                    if text:
                        produced_chars += len(text)
                        yield StreamChunk(type="delta", text=text)
                    if event.get("done"):
                        final = event
                        break
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"Ollama request failed: {type(exc).__name__}",
                details={"provider": self.name, "base_url": self.base_url},
            ) from exc

        prompt_tokens = final.get("prompt_eval_count")
        completion_tokens = final.get("eval_count")
        estimated = prompt_tokens is None or completion_tokens is None
        yield StreamChunk(
            type="usage",
            usage=Usage(
                prompt_tokens=int(prompt_tokens)
                if prompt_tokens is not None
                else estimate_messages_tokens(messages),
                completion_tokens=int(completion_tokens)
                if completion_tokens is not None
                else estimate_tokens("x" * max(produced_chars, 1)),
                estimated=estimated,
            ),
        )
        yield StreamChunk(type="done", finish_reason=final.get("done_reason") or "stop")

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
