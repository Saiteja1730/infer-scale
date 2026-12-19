"""Deterministic simulation provider.

It exists so the gateway, streaming, cancellation and dashboard can be
exercised with no model installed. It never pretends to be a model: every
response carries a visible banner and the API marks it `simulated: true`.
The output is a pure function of (messages, model, params), so tests and demos
are reproducible.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import AsyncIterator

from app.inference.tokens import estimate_tokens
from app.providers.base import (
    ChatProvider,
    GenerationParams,
    ProviderHealth,
    ProviderModel,
    StreamChunk,
    Usage,
)

_BANNER = (
    "[Simulation Mode] No language model was executed for this response. "
    "The text below is generated deterministically from a template by "
    "InferScale's simulation provider."
)

_OPENERS = (
    "Here is a simulated answer for this request.",
    "This simulated response stands in for model output.",
    "Simulation Mode reply, generated without a model.",
)

_BODY = (
    "The gateway received {n_messages} message(s) totalling about {prompt_tokens} "
    "prompt tokens and selected the '{model}' entry of the simulation provider. "
    "Streaming, usage accounting, cancellation and the per-response metadata "
    "panel are all real code paths; only the words are templated. Install a "
    "local model (Ollama or a GGUF file for llama.cpp) and switch the provider "
    "to get genuine generation."
)


class SimulationProvider(ChatProvider):
    name = "simulation"
    label = "Simulation"
    simulated = True

    def __init__(self, *, token_delay_seconds: float = 0.012) -> None:
        self._token_delay = token_delay_seconds
        self._models = [
            ProviderModel(
                id="sim-small",
                label="Simulated Small (deterministic)",
                provider=self.name,
                simulated=True,
                parameter_count="0 (no model)",
                quantization="n/a",
                context_length=8192,
                description="Template responses, no inference. For demos and tests.",
            ),
            ProviderModel(
                id="sim-large",
                label="Simulated Large (deterministic)",
                provider=self.name,
                simulated=True,
                parameter_count="0 (no model)",
                quantization="n/a",
                context_length=32768,
                description="Same generator as sim-small, kept to exercise model selection.",
            ),
        ]

    def default_model(self) -> str:
        return "sim-small"

    async def health(self) -> ProviderHealth:
        return ProviderHealth(
            provider=self.name,
            status="healthy",
            simulated=True,
            latency_ms=0.0,
            detail="Simulation provider ready (no model required)",
            models_available=len(self._models),
        )

    async def list_models(self) -> list[ProviderModel]:
        return list(self._models)

    def _render(self, messages: list[dict[str, str]], model: str, params: GenerationParams) -> str:
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        digest = hashlib.sha256(
            ("|".join(m.get("content", "") for m in messages)
             + f"|{model}|{params.temperature}|{params.top_p}|{params.max_tokens}").encode()
        ).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        prompt_tokens = estimate_tokens(" ".join(m.get("content", "") for m in messages))
        body = _BODY.format(
            n_messages=len(messages), prompt_tokens=prompt_tokens, model=model
        )
        question = last_user.strip().replace("\n", " ")
        if len(question) > 160:
            question = question[:157] + "..."
        return "\n\n".join(
            part
            for part in (
                _BANNER,
                rng.choice(_OPENERS),
                f'You asked: "{question}"' if question else "",
                body,
                "Deterministic seed: " + digest[:12] + ".",
            )
            if part
        )

    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        text = self._render(messages, model, params)
        words = text.split(" ")
        produced = 0
        for index, word in enumerate(words):
            if cancel_event is not None and cancel_event.is_set():
                yield StreamChunk(type="done", finish_reason="cancelled")
                return
            if produced >= params.max_tokens:
                break
            piece = word if index == 0 else " " + word
            produced += 1
            yield StreamChunk(type="delta", text=piece)
            if self._token_delay:
                await asyncio.sleep(self._token_delay)
        yield StreamChunk(
            type="usage",
            usage=Usage(
                prompt_tokens=estimate_tokens(
                    " ".join(m.get("content", "") for m in messages)
                ),
                completion_tokens=max(1, estimate_tokens(text)),
                estimated=True,
            ),
        )
        yield StreamChunk(type="done", finish_reason="stop")
