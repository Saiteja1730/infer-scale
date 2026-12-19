"""Time one streaming completion from the client side.

TTFT is the gap between sending the request and the first content token
arriving: it includes queueing at the server, prompt processing and the first
decode step, which is what a caller actually experiences. TPOT is the mean gap
between the tokens after the first, so it isolates decode speed.

The server also reports its own timings (``prompt_ms``, ``predicted_ms``,
``cache_n``) in the final SSE chunk. Those are kept separately: they describe
the work inside the server and are used for cache reuse and draft acceptance,
never mixed into the client-side latency.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from statistics import mean
from typing import Any

import httpx


@dataclass
class StreamResult:
    ok: bool
    status_code: int
    text: str = ""
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    total_ms: float | None = None
    tokens: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    server_timings: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status_code": self.status_code,
            "ttft_ms": None if self.ttft_ms is None else round(self.ttft_ms, 1),
            "tpot_ms": None if self.tpot_ms is None else round(self.tpot_ms, 2),
            "total_ms": None if self.total_ms is None else round(self.total_ms, 1),
            "tokens": self.tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_n": self.server_timings.get("cache_n"),
            "prompt_ms": self.server_timings.get("prompt_ms"),
            "predicted_ms": self.server_timings.get("predicted_ms"),
            "draft_n": self.server_timings.get("draft_n"),
            "draft_n_accepted": self.server_timings.get("draft_n_accepted"),
            "error": self.error,
        }


def _body(
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "cache_prompt": cache_prompt,
        "stream_options": {"include_usage": True},
    }


def _parse_event(payload: str, state: dict[str, Any], started: float) -> None:
    event = json.loads(payload)
    now = time.perf_counter()
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            state["tokens"] += 1
            if state["first"] is None:
                state["first"] = now
            state["last"] = now
            state["text"].append(content)
    if event.get("usage"):
        usage = event["usage"]
        state["prompt_tokens"] = usage.get("prompt_tokens")
        state["completion_tokens"] = usage.get("completion_tokens")
    if event.get("timings"):
        state["timings"] = event["timings"]
    state["elapsed"] = (now - started) * 1000


def stream_chat(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 0,
    cache_prompt: bool = True,
    timeout: float = 300.0,
) -> StreamResult:
    state: dict[str, Any] = {
        "tokens": 0,
        "first": None,
        "last": None,
        "text": [],
        "timings": {},
        "prompt_tokens": None,
        "completion_tokens": None,
        "elapsed": 0.0,
    }
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json=_body(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    cache_prompt=cache_prompt,
                ),
            ) as response:
                if response.status_code >= 400:
                    detail = response.read().decode("utf-8", "replace")[:300]
                    return StreamResult(
                        ok=False,
                        status_code=response.status_code,
                        error=detail,
                        total_ms=(time.perf_counter() - started) * 1000,
                    )
                for line in response.iter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    _parse_event(payload, state, started)
    except httpx.HTTPError as exc:
        return StreamResult(
            ok=False,
            status_code=0,
            error=f"{type(exc).__name__}: {exc}",
            total_ms=(time.perf_counter() - started) * 1000,
        )

    first = state["first"]
    last = state["last"]
    tokens = state["tokens"]
    tpot = None
    if first is not None and last is not None and tokens > 1:
        tpot = ((last - first) * 1000) / (tokens - 1)
    return StreamResult(
        ok=True,
        status_code=200,
        text="".join(state["text"]),
        ttft_ms=None if first is None else (first - started) * 1000,
        tpot_ms=tpot,
        total_ms=state["elapsed"] or (time.perf_counter() - started) * 1000,
        tokens=tokens,
        prompt_tokens=state["prompt_tokens"],
        completion_tokens=state["completion_tokens"],
        server_timings=state["timings"],
    )


async def stream_chat_async(
    client: httpx.AsyncClient,
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 0,
    cache_prompt: bool = True,
) -> StreamResult:
    state: dict[str, Any] = {
        "tokens": 0,
        "first": None,
        "last": None,
        "text": [],
        "timings": {},
        "prompt_tokens": None,
        "completion_tokens": None,
        "elapsed": 0.0,
    }
    started = time.perf_counter()
    try:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=_body(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                cache_prompt=cache_prompt,
            ),
        ) as response:
            if response.status_code >= 400:
                detail = (await response.aread()).decode("utf-8", "replace")[:300]
                return StreamResult(
                    ok=False,
                    status_code=response.status_code,
                    error=detail,
                    total_ms=(time.perf_counter() - started) * 1000,
                )
            async for line in response.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    break
                _parse_event(payload, state, started)
    except httpx.HTTPError as exc:
        return StreamResult(
            ok=False,
            status_code=0,
            error=f"{type(exc).__name__}: {exc}",
            total_ms=(time.perf_counter() - started) * 1000,
        )
    first = state["first"]
    last = state["last"]
    tokens = state["tokens"]
    tpot = None
    if first is not None and last is not None and tokens > 1:
        tpot = ((last - first) * 1000) / (tokens - 1)
    return StreamResult(
        ok=True,
        status_code=200,
        text="".join(state["text"]),
        ttft_ms=None if first is None else (first - started) * 1000,
        tpot_ms=tpot,
        total_ms=state["elapsed"] or (time.perf_counter() - started) * 1000,
        tokens=tokens,
        prompt_tokens=state["prompt_tokens"],
        completion_tokens=state["completion_tokens"],
        server_timings=state["timings"],
    )


async def run_concurrent(
    base_url: str,
    batches: list[list[dict[str, str]]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 0,
    cache_prompt: bool = True,
    timeout: float = 300.0,
) -> tuple[list[StreamResult], float]:
    """Fire one request per batch entry at the same moment; return results and wall time."""
    limits = httpx.Limits(max_connections=len(batches) + 2, max_keepalive_connections=len(batches))
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        results = await asyncio.gather(
            *[
                stream_chat_async(
                    client,
                    base_url,
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    cache_prompt=cache_prompt,
                )
                for messages in batches
            ]
        )
    return list(results), (time.perf_counter() - started) * 1000


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear-interpolated percentile; None for an empty sample."""
    clean = sorted(value for value in values if value is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    position = (len(clean) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(clean) - 1)
    weight = position - low
    return clean[low] * (1 - weight) + clean[high] * weight


def summarise(results: list[StreamResult]) -> dict[str, Any]:
    """Turn a list of timed requests into the numbers a report quotes."""
    ok = [result for result in results if result.ok]
    ttft = [result.ttft_ms for result in ok if result.ttft_ms is not None]
    tpot = [result.tpot_ms for result in ok if result.tpot_ms is not None]
    tokens = sum(result.tokens for result in ok)
    wall_ms = sum(result.total_ms or 0 for result in results)
    cache_n = [
        result.server_timings.get("cache_n")
        for result in ok
        if result.server_timings.get("cache_n") is not None
    ]
    return {
        "requests": len(results),
        "successes": len(ok),
        "errors": len(results) - len(ok),
        "ttft_ms_p50": _round(percentile(ttft, 0.5)),
        "ttft_ms_p95": _round(percentile(ttft, 0.95)),
        "ttft_ms_mean": _round(mean(ttft) if ttft else None),
        "tpot_ms_p50": _round(percentile(tpot, 0.5)),
        "tpot_ms_p95": _round(percentile(tpot, 0.95)),
        "tokens": tokens,
        "output_tokens_per_second": _round(tokens / (wall_ms / 1000)) if wall_ms else None,
        "cache_reused_tokens_mean": _round(mean(cache_n) if cache_n else None),
        "error_messages": sorted({result.error for result in results if result.error})[:3],
    }


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)
