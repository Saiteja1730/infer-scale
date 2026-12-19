"""In-process request metrics for the dashboard and Prometheus.

Cache counters live in `app.cache.stats` instead: they are shared across
replicas and survive a restart, which in-process counters cannot do.

Counters live in this process. With more than one replica each replica exposes
its own numbers; Prometheus is the intended aggregator. Nothing here is
sampled, estimated or invented: every value comes from a completed request.

The exposition is hand-written rather than built with the `prometheus_client`
library so the gateway keeps its dependency list small and the text is easy to
read in tests. The format is the Prometheus text format 0.0.4: HELP and TYPE
lines, cumulative histogram buckets, `+Inf` bucket equal to `_count`, and
label values escaped per the specification.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

#: Latency buckets in seconds, used for end-to-end and TTFT histograms.
_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
#: TPOT buckets in seconds per output token. A CPU box with a small model sits
#: around 0.1-0.2 s/token; the tail covers a 100x slower configuration.
_TPOT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)


def escape_label(value: str) -> str:
    """Escape a Prometheus label value (backslash, quote, newline)."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


@dataclass
class _Histogram:
    buckets: tuple[float, ...]
    counts: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    total: float = 0.0
    count: int = 0

    def observe(self, value: float) -> None:
        self.total += value
        self.count += 1
        for bucket in self.buckets:
            if value <= bucket:
                self.counts[bucket] += 1

    def render(self, name: str, help_text: str, labels: str = "") -> list[str]:
        prefix = f"{labels}," if labels else ""
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        for bucket in self.buckets:
            lines.append(f'{name}_bucket{{{prefix}le="{bucket}"}} {self.counts[bucket]}')
        lines.append(f'{name}_bucket{{{prefix}le="+Inf"}} {self.count}')
        suffix = f"{{{labels}}}" if labels else ""
        lines.append(f"{name}_sum{suffix} {round(self.total, 6)}")
        lines.append(f"{name}_count{suffix} {self.count}")
        return lines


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
    started_at: float = field(default_factory=time.time)

    # --- Phase 6 additions -------------------------------------------
    #: Errors by error code, so a dashboard can separate a rate limit from a
    #: provider failure without parsing messages.
    errors_by_code: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    #: Routing decisions by tier and reason: how often the router moved a
    #: request, and why. Empty when routing is disabled.
    routing_total: dict[tuple[str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    #: Tokens by model, which is what "model usage" means for a gateway.
    tokens_by_model: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: {"prompt": 0, "completion": 0})
    )
    #: Last observed provider health, as a gauge: 1 healthy, 0 unusable.
    provider_health: dict[str, float] = field(default_factory=dict)
    #: Cache outcomes observed by this process, alongside the shared cache
    #: counters (which live in Redis and survive a restart).
    cache_events: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    #: Scheduler queue depth, set by the scheduler on every change.
    queue_depth: int = 0
    _ttft: _Histogram = field(default_factory=lambda: _Histogram(_BUCKETS))
    _latency: _Histogram = field(default_factory=lambda: _Histogram(_BUCKETS))
    _tpot: _Histogram = field(default_factory=lambda: _Histogram(_TPOT_BUCKETS))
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
        error_code: str | None = None,
    ) -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.requests_total[(provider, model, status, simulated)] += 1
            self.tokens_prompt += prompt_tokens
            self.tokens_completion += completion_tokens
            usage = self.tokens_by_model[model]
            usage["prompt"] += prompt_tokens
            usage["completion"] += completion_tokens
            if simulated:
                self.simulated_total += 1
            if status == "error":
                self.errors_total += 1
                if error_code:
                    self.errors_by_code[error_code] += 1
            if status == "cancelled":
                self.cancelled_total += 1
            if latency_ms is not None:
                self.latency_sum_ms += latency_ms
                self.latency_count += 1
                self.latencies_ms.append(latency_ms)
                seconds = latency_ms / 1000.0
                self._latency.observe(seconds)
                for bucket in _BUCKETS:
                    if seconds <= bucket:
                        self.buckets[bucket] += 1
                if completion_tokens > 0 and ttft_ms is not None:
                    decode_seconds = max(seconds - ttft_ms / 1000.0, 1e-6)
                    self._tpot.observe(decode_seconds / completion_tokens)
            if ttft_ms is not None:
                self.ttft_sum_ms += ttft_ms
                self.ttft_count += 1
                self._ttft.observe(ttft_ms / 1000.0)

    def record_routing(self, *, tier: str, reason: str) -> None:
        with self._lock:
            self.routing_total[(tier, reason)] += 1

    def record_cache_event(self, outcome: str) -> None:
        with self._lock:
            self.cache_events[outcome] += 1

    def set_provider_health(self, provider: str, healthy: bool) -> None:
        with self._lock:
            self.provider_health[provider] = 1.0 if healthy else 0.0

    def set_queue_depth(self, depth: int) -> None:
        with self._lock:
            self.queue_depth = depth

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
                "queue_depth": self.queue_depth,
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
                "errors_by_code": dict(sorted(self.errors_by_code.items())),
                "cache_events": dict(sorted(self.cache_events.items())),
                "uptime_seconds": round(time.time() - self.started_at, 1),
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

    # -- Prometheus ----------------------------------------------------
    def prometheus(self) -> str:
        """Render every family in Prometheus text format 0.0.4.

        Each family is emitted as HELP, TYPE, then its samples, so a scraper
        never sees a sample whose type it has not been told yet.
        """
        with self._lock:
            lines: list[str] = []

            def family(
                name: str,
                help_text: str,
                kind: str,
                samples: list[str],
                *,
                always: bool = False,
            ) -> None:
                # ``always`` keeps the HELP/TYPE header for the families every
                # deployment is expected to have, so a dashboard query does not
                # 404 on a fresh process that has served nothing yet.
                if not samples and not always:
                    return
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {kind}")
                lines.extend(samples)

            family(
                "inferscale_requests_total",
                "Inference requests by provider, model, status.",
                "counter",
                [
                    f'inferscale_requests_total{{provider="{escape_label(provider)}",'
                    f'model="{escape_label(model)}",status="{escape_label(status)}",'
                    f'simulated="{str(simulated).lower()}"}} {count}'
                    for (provider, model, status, simulated), count in sorted(
                        self.requests_total.items()
                    )
                ],
                always=True,
            )
            family(
                "inferscale_active_requests",
                "Requests currently streaming.",
                "gauge",
                [f"inferscale_active_requests {self.active_requests}"],
                always=True,
            )
            family(
                "inferscale_queue_depth",
                "Requests waiting for an inference slot.",
                "gauge",
                [f"inferscale_queue_depth {self.queue_depth}"],
                always=True,
            )
            family(
                "inferscale_tokens_total",
                "Tokens processed by direction.",
                "counter",
                [
                    f'inferscale_tokens_total{{direction="prompt"}} {self.tokens_prompt}',
                    f'inferscale_tokens_total{{direction="completion"}} {self.tokens_completion}',
                ],
                always=True,
            )
            family(
                "inferscale_model_tokens_total",
                "Tokens by model and direction.",
                "counter",
                [
                    f'inferscale_model_tokens_total{{model="{escape_label(model)}",'
                    f'direction="{direction}"}} {usage[direction]}'
                    for model, usage in sorted(self.tokens_by_model.items())
                    for direction in ("prompt", "completion")
                ],
            )
            family(
                "inferscale_errors_total",
                "Failed requests.",
                "counter",
                [f"inferscale_errors_total {self.errors_total}"],
                always=True,
            )
            family(
                "inferscale_request_errors_total",
                "Failed requests by error code.",
                "counter",
                [
                    f'inferscale_request_errors_total{{code="{escape_label(code)}"}} {count}'
                    for code, count in sorted(self.errors_by_code.items())
                ],
            )
            family(
                "inferscale_cancelled_total",
                "Requests cancelled by the client.",
                "counter",
                [f"inferscale_cancelled_total {self.cancelled_total}"],
                always=True,
            )
            family(
                "inferscale_simulated_total",
                "Responses produced without a model.",
                "counter",
                [f"inferscale_simulated_total {self.simulated_total}"],
                always=True,
            )
            family(
                "inferscale_routing_decisions_total",
                "Router decisions by chosen tier and reason.",
                "counter",
                [
                    f'inferscale_routing_decisions_total{{tier="{escape_label(tier)}",'
                    f'reason="{escape_label(reason)}"}} {count}'
                    for (tier, reason), count in sorted(self.routing_total.items())
                ],
            )
            family(
                "inferscale_provider_health",
                "Provider usability, 1 healthy and 0 unusable.",
                "gauge",
                [
                    f'inferscale_provider_health{{provider="{escape_label(provider)}"}} {value}'
                    for provider, value in sorted(self.provider_health.items())
                ],
            )
            family(
                "inferscale_cache_events_total",
                "Cache outcomes observed by this process.",
                "counter",
                [
                    f'inferscale_cache_events_total{{outcome="{escape_label(outcome)}"}} {count}'
                    for outcome, count in sorted(self.cache_events.items())
                ],
            )
            lines += self._latency.render(
                "inferscale_request_duration_seconds", "End-to-end request latency."
            )
            lines += self._ttft.render("inferscale_ttft_seconds", "Time to first streamed token.")
            lines += self._tpot.render(
                "inferscale_tpot_seconds",
                "Time per output token after the first token: (end-to-end minus TTFT) / completion tokens.",
            )
            return "\n".join(lines) + "\n"
