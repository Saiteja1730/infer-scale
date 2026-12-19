"""Locust load test for the streaming endpoint.

Locust is the second, independent reading of the same system: it owns the
arrival model (users spawn at a rate and then loop), while the Python harness
owns precise per-request timing. Both post to the same results store, so the
dashboard can show them side by side and a reader can see whether the two
engines agree.

Two things Locust does not give you for free, both handled here:

* **TTFT.** The streamed body is consumed line by line, and the first `delta`
  fires a custom `SSE` request event named `chat/stream:ttft`, so time to first
  token lands in Locust's own percentile tables.
* **Tokens and cache outcomes.** Counted in-process and written to the file in
  `INFERSCALE_LOCUST_STATS` when the test stops, so throughput in tokens per
  second is measured rather than guessed.

Run it directly:

    locust -f benchmarks/locustfile.py --headless -u 10 -r 10 -t 45s \
        --host http://127.0.0.1:8000

or through the config-driven wrapper: `python -m benchmarks.locust_runner`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from locust import HttpUser, constant, events, task

CONFIG_PATH = os.environ.get("INFERSCALE_CONFIG", "benchmarks/config/sweep.json")
BASE_URL = os.environ.get("INFERSCALE_BASE_URL", "http://127.0.0.1:8000")
EMAIL = os.environ.get("INFERSCALE_EMAIL", "bench@example.com")
PASSWORD = os.environ.get("INFERSCALE_PASSWORD", "benchmark-pass-123")
STATS_PATH = os.environ.get("INFERSCALE_LOCUST_STATS")
SCENARIO = os.environ.get("INFERSCALE_SCENARIO", "cache_off")

COUNTERS = {"requests": 0, "tokens": 0, "cache_hits": 0, "errors": 0}


def _load_prompts() -> tuple[list[str], int, float]:
    """Read the same prompt set and generation parameters as the Python harness."""
    path = Path(CONFIG_PATH)
    if path.is_file():
        raw = json.loads(path.read_text())
        prompts = [str(item) for item in raw.get("prompts", []) if str(item).strip()]
        load = raw.get("load", {})
        if prompts:
            return prompts, int(load.get("max_tokens", 48)), float(load.get("temperature", 0.0))
    return (
        ["Explain why a gateway caches responses.", "What is time to first token?"],
        48,
        0.0,
    )


PROMPTS, MAX_TOKENS, TEMPERATURE = _load_prompts()


@events.quitting.add_listener
def _flush_counters(environment, **_kwargs) -> None:
    if not STATS_PATH:
        return
    try:
        Path(STATS_PATH).write_text(json.dumps(COUNTERS))
    except OSError:
        pass


class GatewayUser(HttpUser):
    """One virtual user: authenticate once, then stream prompts in a loop."""

    host = BASE_URL
    wait_time = constant(0)

    def on_start(self) -> None:
        self.prompt_index = 0
        response = self.client.post(
            "/api/v1/auth/login",
            json={"email": EMAIL, "password": PASSWORD},
            name="auth/login",
        )
        if response.status_code == 401:
            response = self.client.post(
                "/api/v1/auth/register",
                json={"email": EMAIL, "password": PASSWORD, "full_name": "Locust User"},
                name="auth/register",
            )
        response.raise_for_status()
        self.token = response.json()["access_token"]
        self.headers = {"Authorization": f"Bearer {self.token}"}

    @task
    def stream(self) -> None:
        prompt = PROMPTS[self.prompt_index % len(PROMPTS)]
        self.prompt_index += 1
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "stream": True,
        }
        COUNTERS["requests"] += 1
        started = time.perf_counter()
        ttft_ms: float | None = None
        tokens = 0
        cache_hit = False
        event_name: str | None = None
        data: list[str] = []
        with self.client.post(
            "/api/v1/chat/stream",
            json=body,
            headers=self.headers,
            stream=True,
            catch_response=True,
            name="chat/stream",
        ) as response:
            if response.status_code != 200:
                COUNTERS["errors"] += 1
                response.failure(f"HTTP {response.status_code}")
                return
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                    data = []
                elif line.startswith("data:"):
                    data.append(line[5:].strip())
                elif not line.strip() and event_name and data:
                    payload_text = "\n".join(data)
                    name, event_name, data = event_name, None, []
                    try:
                        payload = json.loads(payload_text)
                    except json.JSONDecodeError:
                        continue
                    if name == "delta":
                        tokens += 1
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000.0
                    elif name == "usage":
                        usage = payload.get("usage") or {}
                        if usage.get("completion_tokens"):
                            tokens = int(usage["completion_tokens"])
                        cache_hit = bool((payload.get("cache") or {}).get("hit"))
                    elif name == "error":
                        COUNTERS["errors"] += 1
                        response.failure(
                            str((payload.get("error") or {}).get("code", "stream_error"))
                        )
                        return
            # catch_response requires an explicit verdict: without it Locust
            # drops the sample instead of recording it.
            response.success()
        COUNTERS["tokens"] += tokens
        if cache_hit:
            COUNTERS["cache_hits"] += 1
        if ttft_ms is not None:
            events.request.fire(
                request_type="SSE",
                name="chat/stream:ttft",
                response_time=ttft_ms,
                response_length=0,
                exception=None,
                context={},
            )
