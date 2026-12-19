"""llama.cpp provider, two modes.

``server``     talks to `llama-server` (or any OpenAI-compatible endpoint such
               as vLLM) over HTTP.
``inprocess``  loads a quantized GGUF file with llama-cpp-python in this
               process. No extra service, no network; the model runs on CPU.

Both produce the same StreamChunk sequence, so the gateway does not care which
one is in use.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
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

log = get_logger("app.providers.llamacpp")


class LlamaCppServerProvider(ChatProvider):
    """OpenAI-compatible chat completions served by llama-server or vLLM."""

    def __init__(
        self,
        base_url: str,
        *,
        name: str = "llamacpp",
        label: str = "llama.cpp server (OpenAI-compatible)",
        models: list[ProviderModel] | None = None,
        timeout_seconds: float = 120.0,
        api_key: str | None = None,
        cache_prompt: bool | None = None,
    ) -> None:
        self.name = name
        # llama-server's prompt cache. None leaves the server default alone;
        # true or false makes the gateway's intent explicit, which is what the
        # prefix-cache experiment measures on the server side.
        self.cache_prompt = cache_prompt
        self.label = label
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=3.0),
            headers=headers,
        )
        self._models = models or []

    async def _fetch_models(self) -> list[dict[str, Any]]:
        response = await self._client.get("/v1/models", timeout=3.0)
        response.raise_for_status()
        return list(response.json().get("data", []))

    async def health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            entries = await self._fetch_models()
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail=f"No OpenAI-compatible server at {self.base_url} ({type(exc).__name__})",
            )
        return ProviderHealth(
            provider=self.name,
            status="healthy",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            detail=f"{len(entries)} model(s) served",
            models_available=len(entries),
        )

    async def list_models(self) -> list[ProviderModel]:
        try:
            entries = await self._fetch_models()
        except httpx.HTTPError:
            return list(self._models)
        if not entries:
            return list(self._models)
        return [
            ProviderModel(
                id=entry.get("id", "unknown"),
                label=entry.get("id", "unknown"),
                provider=self.name,
                context_length=(entry.get("meta") or {}).get("n_ctx_train"),
                description="Served by llama-server",
            )
            for entry in entries
        ]

    def default_model(self) -> str | None:
        return self._models[0].id if self._models else None

    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            "stream_options": {"include_usage": True},
        }
        if params.seed is not None:
            body["seed"] = params.seed
        if params.stop:
            body["stop"] = params.stop
        if self.cache_prompt is not None:
            body["cache_prompt"] = self.cache_prompt
        usage: Usage | None = None
        finish_reason = "stop"
        produced = 0
        try:
            async with self._client.stream(
                "POST", "/v1/chat/completions", json=body, timeout=None
            ) as response:
                if response.status_code == 404:
                    await response.aread()
                    raise ModelNotFoundError(
                        f"Model '{model}' is not served by {self.name}",
                        details={"provider": self.name, "model": model},
                    )
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", "replace")[:500]
                    raise ProviderError(
                        f"{self.name} returned HTTP {response.status_code}",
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
                    if event.get("usage"):
                        raw = event["usage"]
                        usage = Usage(
                            prompt_tokens=int(raw.get("prompt_tokens") or 0),
                            completion_tokens=int(raw.get("completion_tokens") or 0),
                        )
                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        if text:
                            produced += len(text)
                            yield StreamChunk(type="delta", text=text)
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                f"{self.name} request failed: {type(exc).__name__}",
                details={"provider": self.name, "base_url": self.base_url},
            ) from exc

        if usage is None:
            usage = Usage(
                prompt_tokens=estimate_messages_tokens(messages),
                completion_tokens=estimate_tokens("x" * max(produced, 1)),
                estimated=True,
            )
        yield StreamChunk(type="usage", usage=usage)
        yield StreamChunk(type="done", finish_reason=finish_reason)

    async def close(self) -> None:
        await self._client.aclose()


class LlamaCppInProcessProvider(ChatProvider):
    """Runs a quantized GGUF model in-process on CPU.

    llama-cpp-python is an optional dependency (`pip install .[llamacpp]`).
    Generation is blocking C code, so it runs in a worker thread and pushes
    chunks back through an asyncio queue. Cancellation sets a threading.Event
    that the generation loop checks between tokens.
    """

    name = "llamacpp"
    label = "llama.cpp (in-process, CPU)"

    def __init__(
        self,
        model_path: str,
        *,
        model_id: str,
        context_length: int = 4096,
        threads: int = 0,
        gpu_layers: int = 0,
        seed: int = -1,
    ) -> None:
        self.model_path = model_path
        self.model_id = model_id
        self.context_length = context_length
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)
        self.gpu_layers = gpu_layers
        self.seed = seed
        self._llm: Any = None
        self._load_lock = asyncio.Lock()

    # --- model loading -------------------------------------------------
    def _model_exists(self) -> bool:
        return Path(self.model_path).is_file()

    async def _ensure_loaded(self) -> Any:
        if self._llm is not None:
            return self._llm
        async with self._load_lock:
            if self._llm is not None:
                return self._llm
            try:
                from llama_cpp import Llama  # noqa: PLC0415 - optional dependency
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise ProviderUnavailableError(
                    "llama-cpp-python is not installed (pip install '.[llamacpp]')",
                    details={"provider": self.name},
                ) from exc
            if not self._model_exists():
                raise ModelNotFoundError(
                    f"GGUF model not found at {self.model_path}",
                    details={"provider": self.name, "path": self.model_path},
                )
            log.info(
                "llamacpp_loading_model",
                extra={"model_path": self.model_path, "n_ctx": self.context_length},
            )
            started = time.perf_counter()
            self._llm = await asyncio.to_thread(
                Llama,
                model_path=self.model_path,
                n_ctx=self.context_length,
                n_threads=self.threads,
                n_gpu_layers=self.gpu_layers,
                seed=self.seed,
                verbose=False,
            )
            log.info(
                "llamacpp_model_loaded",
                extra={
                    "model_path": self.model_path,
                    "load_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            return self._llm

    async def health(self) -> ProviderHealth:
        if not self._model_exists():
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail=f"GGUF model not found at {self.model_path}",
                models_available=0,
            )
        try:
            import llama_cpp  # noqa: F401,PLC0415
        except ImportError:
            return ProviderHealth(
                provider=self.name,
                status="unavailable",
                detail="llama-cpp-python is not installed",
                models_available=0,
            )
        return ProviderHealth(
            provider=self.name,
            status="healthy",
            detail=(
                f"GGUF ready at {self.model_path}"
                + (" (model loaded)" if self._llm is not None else " (loads on first request)")
            ),
            models_available=1,
        )

    async def list_models(self) -> list[ProviderModel]:
        if not self._model_exists():
            return []
        return [
            ProviderModel(
                id=self.model_id,
                label=self.model_id,
                provider=self.name,
                parameter_count=self._guess_parameter_count(),
                quantization="Q4_K_M (GGUF)",
                context_length=self.context_length,
                description="Quantized GGUF executed in-process by llama.cpp",
            )
        ]

    def _guess_parameter_count(self) -> str | None:
        name = self.model_id.lower()
        for size in ("0.5b", "135m", "1.5b", "1b", "3b"):
            if size in name:
                return size.upper()
        return None

    def default_model(self) -> str:
        return self.model_id

    def model_metadata(self, model: str) -> dict | None:
        """The loaded GGUF's own metadata, once the model has been loaded."""
        llm = self._llm
        if llm is None:
            return None
        try:
            return dict(llm.metadata)
        except Exception:  # noqa: BLE001 - metadata is optional
            return None

    # --- generation ----------------------------------------------------
    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamChunk]:
        llm = await self._ensure_loaded()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop_flag = __import__("threading").Event()

        def _emit(item: tuple[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def _run() -> None:
            produced_chars = 0
            pieces: list[str] = []
            usage: Usage | None = None
            finish_reason = "stop"
            try:
                completion = llm.create_chat_completion(
                    messages=messages,
                    stream=True,
                    temperature=params.temperature,
                    top_p=params.top_p,
                    max_tokens=params.max_tokens,
                    seed=params.seed if params.seed is not None else self.seed,
                    stop=params.stop,
                )
                for chunk in completion:
                    if stop_flag.is_set():
                        finish_reason = "cancelled"
                        break
                    choice = (chunk.get("choices") or [{}])[0]
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        produced_chars += len(text)
                        pieces.append(text)
                        _emit(("delta", text))
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    raw_usage = chunk.get("usage")
                    if raw_usage:
                        usage = Usage(
                            prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                            completion_tokens=int(raw_usage.get("completion_tokens") or 0),
                        )
            except Exception as exc:  # noqa: BLE001 - reported to the client
                _emit(("error", exc))
                return
            if usage is None:
                # llama-cpp-python does not report usage while streaming, so the
                # completion count comes from the model's own tokenizer and the
                # prompt count stays a local estimate.
                generated = "".join(pieces)
                try:
                    completion_tokens = len(llm.tokenize(generated.encode("utf-8")))
                except Exception:  # noqa: BLE001
                    completion_tokens = estimate_tokens("x" * max(produced_chars, 1))
                usage = Usage(
                    prompt_tokens=estimate_messages_tokens(messages),
                    completion_tokens=completion_tokens,
                    estimated=True,
                )
            _emit(("usage", usage))
            _emit(("done", finish_reason))

        worker = asyncio.to_thread(_run)
        task = asyncio.ensure_future(worker)
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stop_flag.set()
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    if task.done() and queue.empty():
                        break
                    continue
                if kind == "delta":
                    yield StreamChunk(type="delta", text=payload)
                elif kind == "usage":
                    yield StreamChunk(type="usage", usage=payload)
                elif kind == "done":
                    yield StreamChunk(type="done", finish_reason=payload)
                    break
                elif kind == "error":
                    raise ProviderError(
                        f"llama.cpp generation failed: {payload}",
                        details={"provider": self.name},
                    )
        finally:
            stop_flag.set()
            if not task.done():
                await asyncio.wait([task], timeout=5.0)

    async def close(self) -> None:
        llm, self._llm = self._llm, None
        if llm is not None:  # pragma: no cover - freeing C memory
            await asyncio.to_thread(llm.close)
