"""In-process request metrics for the dashboard and Prometheus.

Cache counters live in `app.cache.stats` instead: they are shared across
replicas and survive a restart, which in-process counters cannot do.

Counters live in this process. With more than one replica each replica exposes
its own numbers; Prometheus is the intended aggregator. Nothing here is
sampled, estimated or invented: every value comes from a completed request.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field

_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


@dataclass
class MetricsStore:
    requests_total: dict[tuple[str, str, str, bool], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    tokens_prompt: int = 0
    tokens_completion: int = 0
    errors_total: int = 0
    cancelled_total: int = 0
    simulated_total: int = 0
    active_requests: int = 0
    latency_sum_ms: float = 0.0
    latency_count: int = 0
    ttft_sum_ms: float = 0.0
    ttft_count: int = 0
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=2000))
    buckets: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    started_at: float = field(default_factory=lambda: __import__("time").time())
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def request_started(self) -> None:
        with self._lock:
            self.active_requests += 1

    def request_finished(
        self,
        *,
        provider: str,
        model: str,
        status: str,
        simulated: bool,
        latency_ms: float | None,
        ttft_ms: float | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.requests_total[(provider, model, status, simulated)] += 1
            self.tokens_prompt += prompt_tokens
            self.tokens_completion += completion_tokens
            if simulated:
                self.simulated_total += 1
            if status == "error":
                self.errors_total += 1
            if status == "cancelled":
                self.cancelled_total += 1
            if latency_ms is not None:
                self.latency_sum_ms += latency_ms
                self.latency_count += 1
                self.latencies_ms.append(latency_ms)
                for bucket in _BUCKETS:
                    if latency_ms / 1000.0 <= bucket:
                        self.buckets[bucket] += 1
            if ttft_ms is not None:
                self.ttft_sum_ms += ttft_ms
                self.ttft_count += 1

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
        return round(ordered[index], 2)

    def snapshot(self) -> dict:
        with self._lock:
            latencies = list(self.latencies_ms)
            total = sum(self.requests_total.values())
            completed = sum(
                count for key, count in self.requests_total.items() if key[2] == "completed"
            )
            generation_seconds = (self.latency_sum_ms / 1000.0) or 0.0
            return {
                "requests_total": total,
                "requests_completed": completed,
                "requests_failed": self.errors_total,
                "requests_cancelled": self.cancelled_total,
                "requests_simulated": self.simulated_total,
                "active_requests": self.active_requests,
                "avg_latency_ms": round(self.latency_sum_ms / self.latency_count, 2)
                if self.latency_count
                else None,
                "p50_latency_ms": self._percentile(latencies, 50),
                "p95_latency_ms": self._percentile(latencies, 95),
                "p99_latency_ms": self._percentile(latencies, 99),
                "avg_ttft_ms": round(self.ttft_sum_ms / self.ttft_count, 2)
                if self.ttft_count
                else None,
                "tokens_prompt_total": self.tokens_prompt,
                "tokens_completion_total": self.tokens_completion,
                "tokens_per_second": round(self.tokens_completion / generation_seconds, 2)
                if generation_seconds > 0
                else None,
                "by_provider": [
                    {
                        "provider": key[0],
                        "model": key[1],
                        "status": key[2],
                        "simulated": key[3],
                        "count": count,
                    }
                    for key, count in sorted(self.requests_total.items())
                ],
            }

    def prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP inferscale_requests_total Inference requests by provider, model, status.",
                "# TYPE inferscale_requests_total counter",
            ]
            for (provider, model, status, simulated), count in sorted(
                self.requests_total.items()
            ):
                lines.append(
                    f'inferscale_requests_total{{provider="{provider}",model="{model}",'
                    f'status="{status}",simulated="{str(simulated).lower()}"}} {count}'
                )
            lines += [
                "# HELP inferscale_active_requests Requests currently streaming.",
                "# TYPE inferscale_active_requests gauge",
                f"inferscale_active_requests {self.active_requests}",
                "# HELP inferscale_tokens_total Tokens processed by direction.",
                "# TYPE inferscale_tokens_total counter",
                f'inferscale_tokens_total{{direction="prompt"}} {self.tokens_prompt}',
                f'inferscale_tokens_total{{direction="completion"}} {self.tokens_completion}',
                "# HELP inferscale_request_duration_seconds End-to-end request latency.",
                "# TYPE inferscale_request_duration_seconds histogram",
            ]
            for bucket in _BUCKETS:
                lines.append(
                    f'inferscale_request_duration_seconds_bucket{{le="{bucket}"}} {self.buckets[bucket]}'
                )
            lines.append(
                f'inferscale_request_duration_seconds_bucket{{le="+Inf"}} {self.latency_count}'
            )
            lines.append(
                f"inferscale_request_duration_seconds_sum {round(self.latency_sum_ms / 1000.0, 6)}"
            )
            lines.append(
                f"inferscale_request_duration_seconds_count {self.latency_count}"
            )
            lines.append(
                "# HELP inferscale_errors_total Failed requests.\n# TYPE inferscale_errors_total counter"
            )
            lines.append(f"inferscale_errors_total {self.errors_total}")
            return "\n".join(lines) + "\n"
