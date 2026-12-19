"""Statistics for the benchmark harness.

Percentiles use linear interpolation between closest ranks, the same method
numpy's default uses, so a number here can be reproduced with one line of
numpy. Nothing is estimated: every value comes from a wall clock on the client
or from the gateway's own counters.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolated percentile. Returns None for an empty sample.

    None, not 0.0: a level where nothing succeeded has no p95, and reporting
    zero latency would be a fabricated measurement.
    """
    if not values:
        return None
    if not 0.0 <= p <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * (p / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = rank - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 3)


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


@dataclass(slots=True)
class RequestResult:
    """One request as the client saw it."""

    index: int
    prompt_index: int
    status: str  # ok | error
    error_code: str | None = None
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    completion_tokens: int = 0
    prompt_tokens: int = 0
    tokens_estimated: bool = False
    cache_hit: bool = False
    cache_kind: str | None = None
    cache_bypass_reason: str | None = None
    queue_wait_ms: float | None = None
    simulated: bool = False
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None

    @property
    def tpot_ms(self) -> float | None:
        """Time per output token after the first: (e2e - ttft) / (tokens - 1)."""
        if self.status != "ok" or self.ttft_ms is None or self.e2e_ms is None:
            return None
        if self.completion_tokens < 2:
            return None
        return round((self.e2e_ms - self.ttft_ms) / (self.completion_tokens - 1), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "prompt_index": self.prompt_index,
            "status": self.status,
            "error_code": self.error_code,
            "ttft_ms": self.ttft_ms,
            "e2e_ms": self.e2e_ms,
            "tpot_ms": self.tpot_ms,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cache_hit": self.cache_hit,
            "cache_kind": self.cache_kind,
            "cache_bypass_reason": self.cache_bypass_reason,
            "queue_wait_ms": self.queue_wait_ms,
            "simulated": self.simulated,
            "provider": self.provider,
            "model": self.model,
            "request_id": self.request_id,
        }


@dataclass(slots=True)
class Sample:
    """One reading of the system while a level was running."""

    t: float
    gateway_rss_mb: float | None = None
    system_used_mb: float | None = None
    active: int | None = None
    queue_depth: int | None = None
    in_flight_client: int | None = None


def summarize_level(
    *,
    concurrency: int,
    results: Sequence[RequestResult],
    wall_seconds: float,
    samples: Sequence[Sample],
    submitted_max: int,
    phase: str = "measured",
) -> dict[str, Any]:
    """Turn one level's raw results into the row the API stores."""
    ok = [r for r in results if r.status == "ok"]
    failed = [r for r in results if r.status != "ok"]
    ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    e2e = [r.e2e_ms for r in ok if r.e2e_ms is not None]
    tpot = [value for r in ok if (value := r.tpot_ms) is not None]
    queue = [r.queue_wait_ms for r in ok if r.queue_wait_ms is not None]

    output_tokens = sum(r.completion_tokens for r in ok)
    hits = sum(1 for r in ok if r.cache_hit)
    disabled = sum(
        1 for r in ok if not r.cache_hit and r.cache_bypass_reason == "cache_disabled"
    )
    bypasses = sum(
        1
        for r in ok
        if not r.cache_hit and r.cache_bypass_reason and r.cache_bypass_reason != "cache_disabled"
    )
    misses = sum(1 for r in ok if not r.cache_hit and not r.cache_bypass_reason)
    lookups = hits + misses + bypasses

    active = [s.active for s in samples if s.active is not None]
    queue_depth = [s.queue_depth for s in samples if s.queue_depth is not None]
    rss = [s.gateway_rss_mb for s in samples if s.gateway_rss_mb is not None]
    used = [s.system_used_mb for s in samples if s.system_used_mb is not None]

    wall = max(wall_seconds, 1e-9)
    return {
        "concurrency": concurrency,
        "phase": phase,
        "requests": len(results),
        "successes": len(ok),
        "errors": len(failed),
        "error_breakdown": dict(Counter(r.error_code or "unknown" for r in failed)),
        "wall_seconds": round(wall_seconds, 3),
        "rps": round(len(ok) / wall, 3),
        "output_tokens_total": output_tokens,
        "tokens_per_second": round(output_tokens / wall, 3),
        "ttft_p50_ms": percentile(ttft, 50),
        "ttft_p95_ms": percentile(ttft, 95),
        "ttft_p99_ms": percentile(ttft, 99),
        "tpot_p50_ms": percentile(tpot, 50),
        "tpot_p95_ms": percentile(tpot, 95),
        "tpot_p99_ms": percentile(tpot, 99),
        "e2e_p50_ms": percentile(e2e, 50),
        "e2e_p95_ms": percentile(e2e, 95),
        "e2e_p99_ms": percentile(e2e, 99),
        "queue_wait_p50_ms": percentile(queue, 50),
        "queue_wait_p95_ms": percentile(queue, 95),
        "queue_wait_p99_ms": percentile(queue, 99),
        "active_max": max(active) if active else 0,
        "active_mean": mean(active),
        "submitted_max": submitted_max,
        "queue_depth_mean": mean(queue_depth),
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_bypasses": bypasses,
        "cache_disabled": disabled,
        "hit_rate": round(hits / lookups, 4) if lookups else None,
        "memory_rss_peak_mb": round(max(rss), 2) if rss else None,
        "memory_used_peak_mb": round(max(used), 2) if used else None,
        "skipped": False,
        "skip_reason": None,
    }


def skipped_level(concurrency: int, reason: str) -> dict[str, Any]:
    """A level that could not be measured, with the reason kept."""
    return {
        "concurrency": concurrency,
        "phase": "measured",
        "requests": 0,
        "successes": 0,
        "errors": 0,
        "error_breakdown": {},
        "wall_seconds": 0.0,
        "rps": None,
        "output_tokens_total": 0,
        "tokens_per_second": None,
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "ttft_p99_ms": None,
        "tpot_p50_ms": None,
        "tpot_p95_ms": None,
        "tpot_p99_ms": None,
        "e2e_p50_ms": None,
        "e2e_p95_ms": None,
        "e2e_p99_ms": None,
        "queue_wait_p50_ms": None,
        "queue_wait_p95_ms": None,
        "queue_wait_p99_ms": None,
        "active_max": 0,
        "active_mean": None,
        "submitted_max": 0,
        "queue_depth_mean": None,
        "cache_hits": 0,
        "cache_misses": 0,
        "cache_bypasses": 0,
        "cache_disabled": 0,
        "hit_rate": None,
        "memory_rss_peak_mb": None,
        "memory_used_peak_mb": None,
        "skipped": True,
        "skip_reason": reason[:400],
    }


def error_rate(measurement: dict[str, Any]) -> float:
    requests = measurement.get("requests") or 0
    if not requests:
        return 0.0
    return (measurement.get("errors") or 0) / requests


CSV_COLUMNS = [
    "concurrency",
    "phase",
    "requests",
    "successes",
    "errors",
    "error_breakdown",
    "wall_seconds",
    "rps",
    "output_tokens_total",
    "tokens_per_second",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "tpot_p99_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "queue_wait_p50_ms",
    "queue_wait_p95_ms",
    "queue_wait_p99_ms",
    "active_max",
    "active_mean",
    "submitted_max",
    "queue_depth_mean",
    "cache_hits",
    "cache_misses",
    "cache_bypasses",
    "cache_disabled",
    "hit_rate",
    "memory_rss_peak_mb",
    "memory_used_peak_mb",
    "skipped",
    "skip_reason",
]


def write_csv(path: str, measurements: Iterable[dict[str, Any]]) -> None:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in measurements:
            flat = dict(row)
            flat["error_breakdown"] = ";".join(
                f"{key}={value}" for key, value in sorted((row.get("error_breakdown") or {}).items())
            )
            writer.writerow(flat)
