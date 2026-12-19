"""An async client for the gateway's streaming endpoint, timed from outside.

Two rules shape this module:

* Every number is a wall-clock measurement on the client, except the ones the
  gateway reports about itself (queue wait, cache outcome, token counts). The
  two are kept apart in the result, so a reader can tell which is which.
* A failed request is a result, not an exception. The harness records the error
  code and keeps the sweep going, because the error rate at a concurrency level
  is part of the answer.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from benchmarks.metrics import RequestResult


class AuthError(RuntimeError):
    """The harness could not obtain a token for the configured account."""


@dataclass(slots=True)
class StreamOutcome:
    result: RequestResult
    events: int


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        max_connections: int = 200,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            limits=limits,
            timeout=httpx.Timeout(connect=10.0, read=timeout_seconds, write=30.0, pool=timeout_seconds),
        )
        self.token = token

    async def aclose(self) -> None:
        await self._client.aclose()

    # --- auth ----------------------------------------------------------
    async def authenticate(self, email: str, password: str, full_name: str = "Benchmark Harness") -> str:
        response = await self._client.post(
            "/api/v1/auth/login", json={"email": email, "password": password}
        )
        if response.status_code == 401:
            response = await self._client.post(
                "/api/v1/auth/register",
                json={"email": email, "password": password, "full_name": full_name},
            )
        if response.status_code >= 400:
            raise AuthError(f"login/register failed with HTTP {response.status_code}: {response.text[:200]}")
        self.token = response.json()["access_token"]
        return self.token

    @property
    def headers(self) -> dict[str, str]:
        if not self.token:
            raise AuthError("no token: call authenticate() first")
        return {"Authorization": f"Bearer {self.token}"}

    # --- gateway introspection ----------------------------------------
    async def ready(self) -> dict[str, Any]:
        response = await self._client.get("/ready")
        response.raise_for_status()
        return response.json()

    async def scheduler_snapshot(self) -> dict[str, Any]:
        response = await self._client.get("/api/v1/scheduler", headers=self.headers)
        if response.status_code != 200:
            return {}
        return response.json()

    async def cache_config(self) -> dict[str, Any]:
        response = await self._client.get("/api/v1/cache/config", headers=self.headers)
        if response.status_code != 200:
            return {}
        return response.json()

    async def providers(self) -> Any:
        response = await self._client.get("/api/v1/providers", headers=self.headers)
        if response.status_code != 200:
            return []
        return response.json()

    # --- the measured request -----------------------------------------
    async def stream_chat(
        self,
        *,
        index: int,
        prompt_index: int,
        prompt: str,
        max_tokens: int,
        temperature: float,
        timeout_seconds: float | None = None,
    ) -> StreamOutcome:
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        timeout = timeout_seconds or self.timeout_seconds
        result = RequestResult(index=index, prompt_index=prompt_index, status="error")
        started = time.monotonic()
        first_delta: float | None = None
        deltas = 0
        usage: dict[str, Any] | None = None
        meta: dict[str, Any] | None = None
        scheduled: dict[str, Any] | None = None
        event_name: str | None = None
        data_lines: list[str] = []
        try:
            async with self._client.stream(
                "POST",
                "/api/v1/chat/stream",
                json=body,
                headers=self.headers,
                timeout=httpx.Timeout(
                    connect=10.0, read=timeout, write=30.0, pool=timeout
                ),
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    result.error_code = self._http_error_code(response.status_code, response.text)
                    result.e2e_ms = round((time.monotonic() - started) * 1000, 2)
                    return StreamOutcome(result=result, events=0)

                async for line in response.aiter_lines():
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                        data_lines = []
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].strip())
                        continue
                    if line.strip():
                        continue
                    # blank line: dispatch the event we have accumulated
                    if event_name is None or not data_lines:
                        event_name, data_lines = None, []
                        continue
                    payload = self._parse(data_lines)
                    name = event_name
                    event_name, data_lines = None, []
                    if payload is None:
                        continue
                    if name == "delta":
                        deltas += 1
                        if first_delta is None:
                            first_delta = time.monotonic() - started
                    elif name == "meta":
                        meta = payload
                    elif name == "usage":
                        usage = payload
                    elif name == "scheduled":
                        scheduled = payload
                    elif name == "error":
                        error = payload.get("error") or {}
                        result.error_code = error.get("code") or "stream_error"
                    elif name == "cancelled":
                        result.error_code = result.error_code or "cancelled"
        except httpx.TimeoutException:
            result.error_code = "client_timeout"
        except httpx.HTTPError as exc:
            result.error_code = f"transport_error:{type(exc).__name__}"
        except Exception as exc:  # noqa: BLE001 - a harness must never die on one request
            result.error_code = f"harness_error:{type(exc).__name__}"

        finished = time.monotonic()
        result.e2e_ms = round((finished - started) * 1000, 2)
        if first_delta is not None:
            result.ttft_ms = round(first_delta * 1000, 2)
        if result.error_code is None:
            result.status = "ok"

        if meta:
            result.provider = meta.get("provider")
            result.model = meta.get("model")
            result.simulated = bool(meta.get("simulated"))
            result.request_id = meta.get("request_id")
            result.prompt_tokens = int(meta.get("prompt_tokens_estimated") or 0)
            cache = meta.get("cache") or {}
            result.cache_hit = bool(cache.get("hit"))
            result.cache_kind = cache.get("kind")
            result.cache_bypass_reason = cache.get("bypass_reason")
        if usage:
            tokens = (usage.get("usage") or {}).get("completion_tokens")
            if tokens is None:
                tokens = deltas
            result.completion_tokens = int(tokens)
            result.tokens_estimated = bool((usage.get("usage") or {}).get("estimated"))
            cache = usage.get("cache") or {}
            if cache:
                result.cache_hit = bool(cache.get("hit", result.cache_hit))
                result.cache_kind = cache.get("kind") or result.cache_kind
                result.cache_bypass_reason = cache.get("bypass_reason") or result.cache_bypass_reason
        elif deltas:
            result.completion_tokens = deltas
            result.tokens_estimated = True
        if scheduled and scheduled.get("queue_wait_ms") is not None:
            result.queue_wait_ms = float(scheduled["queue_wait_ms"])
        elif result.status == "ok":
            result.queue_wait_ms = 0.0
        return StreamOutcome(result=result, events=deltas)

    @staticmethod
    def _parse(data_lines: list[str]) -> dict[str, Any] | None:
        raw = "\n".join(data_lines)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _http_error_code(status: int, body: str) -> str:
        try:
            payload = json.loads(body)
            code = (payload.get("error") or {}).get("code")
            if code:
                return str(code)
        except (json.JSONDecodeError, AttributeError):
            pass
        return f"http_{status}"
