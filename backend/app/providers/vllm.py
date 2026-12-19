"""vLLM provider: the GPU path, written but not executed on this machine.

vLLM serves the same OpenAI-compatible chat-completions API as llama-server, so
the streaming code is shared with the llama.cpp server provider. What differs is
what the server can do: PagedAttention, continuous batching at a much larger
scale, prefix caching across requests, chunked prefill, tensor parallelism and
FP8/AWQ/GPTQ weights.

This adapter was not run here: the build machine has no GPU and no vLLM install.
It is integration code plus notebooks (``notebooks/kaggle_gpu_lab.ipynb`` and
``notebooks/colab_gpu_lab.ipynb``), and every surface that mentions it says it
was not executed on this hardware. Point it at a running server with
``VLLM_BASE_URL`` and it behaves like any other provider.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.logging import get_logger
from app.providers.base import ProviderHealth, ProviderModel
from app.providers.llamacpp import LlamaCppServerProvider

log = get_logger("app.providers.vllm")


class VLLMProvider(LlamaCppServerProvider):
    """OpenAI-compatible vLLM endpoint.

    Health reports the served models, so a dashboard can tell vLLM from
    llama-server without guessing from the port.
    """

    def __init__(
        self,
        base_url: str,
        *,
        models: list[ProviderModel] | None = None,
        timeout_seconds: float = 120.0,
        api_key: str | None = None,
    ) -> None:
        super().__init__(
            base_url,
            name="vllm",
            label="vLLM (GPU, OpenAI-compatible)",
            models=models,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
        )
        self.executed_here = False

    async def engine_info(self) -> dict[str, Any]:
        """What the engine says about itself, when it says anything."""
        info: dict[str, Any] = {"executed_here": self.executed_here}
        try:
            response = await self._client.get("/version", timeout=3.0)
            if response.status_code == 200:
                info["version"] = response.json().get("version")
        except httpx.HTTPError:
            pass
        try:
            response = await self._client.get("/metrics", timeout=3.0)
            if response.status_code == 200:
                text = response.text
                info["prefix_caching"] = "gpu_prefix_cache_hit_rate" in text
                info["running_requests"] = _gauge(text, "vllm:num_requests_running")
                info["waiting_requests"] = _gauge(text, "vllm:num_requests_waiting")
        except httpx.HTTPError:
            pass
        return info

    async def health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            entries = await self._fetch_models()
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail=(
                    f"No vLLM server at {self.base_url} ({type(exc).__name__}). "
                    "The adapter is untested on the build machine: it has no GPU."
                ),
            )
        return ProviderHealth(
            provider=self.name,
            status="healthy",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=f"vLLM serving {len(entries)} model(s)",
            models_available=len(entries),
        )


def _gauge(text: str, name: str) -> float | None:
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            try:
                return float(line.split()[-1])
            except ValueError:
                return None
    return None
