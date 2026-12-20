"""Groq provider: hosted inference over an OpenAI-compatible chat endpoint.

Groq speaks the OpenAI chat-completions shape, including server-sent events for
streaming, so the gateway keeps the same contract it uses for a local backend:
deltas, then a usage chunk, then done. Nothing here is simulated - the tokens
come from a real model - and the provider is only registered when a key is
configured, so a box with no key keeps exactly the providers it had before.
"""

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

log = get_logger("app.providers.groq")


class GroqProvider(ChatProvider):
    """Hosted chat completions. `models` is the catalogue this deployment offers."""

    name = "groq"
    label = "Groq (hosted)"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.groq.com/openai/v1",
        models: list[str] | None = None,
        reasoning_effort: str = "low",
        timeout_seconds: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.models = models or ["openai/gpt-oss-20b"]
        # gpt-oss reasons before it answers, and on a reasoning model the hidden
        # tokens are charged against max_tokens: at the default effort a short
        # max_tokens is spent entirely on reasoning and the caller sees an empty
        # answer. Low effort keeps the visible reply inside the budget.
        self.reasoning_effort = reasoning_effort.strip()
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            headers=self._headers,
        )
        self._owns_client = client is None

    # --- discovery -----------------------------------------------------
    async def health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            response = await self._client.get("/models", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # A key that cannot list models still usually completes requests, so
            # this is degraded rather than unavailable unless it is a 401.
            status = "unavailable" if exc.response.status_code in (401, 403) else "degraded"
            return ProviderHealth(
                provider=self.name,
                status=status,
                detail=f"Groq returned HTTP {exc.response.status_code} listing models",
            )
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail=f"Groq not reachable at {self.base_url}: {type(exc).__name__}",
            )
        latency = round((time.perf_counter() - started) * 1000, 2)
        served = len((response.json() or {}).get("data", []))
        return ProviderHealth(
            provider=self.name,
            status="healthy",
            latency_ms=latency,
            detail=f"{served} model(s) available on Groq",
            models_available=served,
        )

    async def list_models(self) -> list[ProviderModel]:
        catalogue: list[ProviderModel] = []
        seen: set[str] = set()
        try:
            response = await self._client.get("/models", timeout=5.0)
            response.raise_for_status()
            entries = (response.json() or {}).get("data", [])
        except httpx.HTTPError:
            entries = []
        available = {
            str(entry.get("id")): entry for entry in entries if entry.get("id")
        }
        # The configured list is what this deployment advertises: Groq serves far
        # more models than a demo should offer, and the rate limits are per model.
        for model_id in self.models:
            entry = available.get(model_id) or {}
            seen.add(model_id)
            catalogue.append(
                ProviderModel(
                    id=model_id,
                    label=model_id,
                    provider=self.name,
                    context_length=entry.get("context_window"),
                    description="Hosted on Groq",
                )
            )
        return catalogue

    def default_model(self) -> str | None:
        return self.models[0] if self.models else None

    # --- generation ----------------------------------------------------
    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            # Without this the stream carries no token counts and every usage row
            # would be an estimate.
            "stream_options": {"include_usage": True},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if params.seed is not None:
            body["seed"] = params.seed
        if params.stop:
            body["stop"] = params.stop

        produced_chars = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        finish_reason: str | None = None

        try:
            async with self._client.stream(
                "POST", "/chat/completions", json=body, timeout=None
            ) as response:
                if response.status_code == 404:
                    await response.aread()
                    raise ModelNotFoundError(
                        f"Model '{model}' is not available on Groq",
                        details={"provider": self.name, "model": model},
                    )
                if response.status_code == 429:
                    detail = (await response.aread()).decode("utf-8", "replace")[:300]
                    raise ProviderUnavailableError(
                        "Groq rate limit reached",
                        details={"provider": self.name, "body": detail},
                    )
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:500]
                    raise ProviderError(
                        f"Groq returned HTTP {response.status_code}",
                        details={"provider": self.name, "body": detail},
                    )

                async for line in response.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        yield StreamChunk(type="done", finish_reason="cancelled")
                        return
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event.get("error"), dict):
                        raise ProviderError(
                            f"Groq error: {event['error'].get('message', 'unknown')}",
                            details={"provider": self.name},
                        )
                    usage = event.get("usage") or {}
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
                    for choice in event.get("choices") or []:
                        text = (choice.get("delta") or {}).get("content") or ""
                        if text:
                            produced_chars += len(text)
                            yield StreamChunk(type="delta", text=text)
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"Groq request failed: {type(exc).__name__}",
                details={"provider": self.name, "base_url": self.base_url},
            ) from exc

        estimated = prompt_tokens is None or completion_tokens is None
        yield StreamChunk(
            type="usage",
            usage=Usage(
                prompt_tokens=prompt_tokens
                if prompt_tokens is not None
                else estimate_messages_tokens(messages),
                completion_tokens=completion_tokens
                if completion_tokens is not None
                else estimate_tokens("x" * max(produced_chars, 1)),
                estimated=estimated,
            ),
        )
        yield StreamChunk(type="done", finish_reason=finish_reason or "stop")

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()
