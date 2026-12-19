"""Admission control: execute, queue, reject, or route elsewhere.

Four outcomes, each with the reason it was chosen:

* ``execute``          - a slot is free and the request fits the budgets.
* ``queue``            - the request is admissible but every slot is busy.
* ``route_elsewhere``  - this model cannot hold the request's KV cache, but
                         another available model can.
* ``reject``           - the queue is full, the request can never fit, or the
                         token budget for the window is exhausted. Backpressure
                         is a refusal with a retry hint, never a silent drop.

Nothing here measures memory: the input is a theoretical KV estimate from
`kv_cache.py`. The controller only compares numbers it is given, which is what
makes its decisions reproducible in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.core.config import Settings

Decision = Literal["execute", "queue", "reject", "route_elsewhere"]

PRIORITIES: dict[str, int] = {"interactive": 0, "normal": 1, "batch": 2}


@dataclass(slots=True)
class AdmissionRequest:
    request_id: str
    user_id: str
    model: str
    provider: str
    estimated_prompt_tokens: int
    estimated_output_tokens: int
    kv_cache_bytes: int
    priority: str = "normal"
    cache_status: str = "miss"
    estimated_total_ms: float = 0.0
    # (provider, model, kv_bytes) for other candidates the router considered.
    alternatives: list[tuple[str, str, int]] = field(default_factory=list)

    @property
    def priority_rank(self) -> int:
        return PRIORITIES.get(self.priority, PRIORITIES["normal"])


@dataclass(slots=True)
class AdmissionDecision:
    decision: Decision
    reasons: list[str]
    queue_position: int | None = None
    estimated_wait_ms: float | None = None
    retry_after_seconds: int | None = None
    limits: dict = field(default_factory=dict)

    @property
    def admitted(self) -> bool:
        return self.decision == "execute"

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reasons": self.reasons,
            "queue_position": self.queue_position,
            "estimated_wait_ms": self.estimated_wait_ms,
            "retry_after_seconds": self.retry_after_seconds,
            "limits": self.limits,
        }


class AdmissionController:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def limits(self) -> dict:
        return {
            "max_concurrency": self.settings.scheduler_max_concurrency,
            "max_queue": self.settings.scheduler_max_queue,
            "max_kv_bytes": self.settings.scheduler_max_kv_bytes,
            "token_budget_per_window": self.settings.scheduler_token_budget,
            "token_budget_window_seconds": self.settings.scheduler_token_window_seconds,
            "max_concurrent_per_user": self.settings.scheduler_max_concurrent_per_user,
            "queue_timeout_seconds": self.settings.scheduler_queue_timeout_seconds,
        }

    def evaluate(
        self,
        request: AdmissionRequest,
        *,
        active_count: int,
        queue_length: int,
        tokens_in_window: int,
        user_active: int,
        user_queued: int,
    ) -> AdmissionDecision:
        settings = self.settings
        reasons: list[str] = []
        limits = self.limits()

        # 1. Can this model hold the request at all?
        if request.kv_cache_bytes > settings.scheduler_max_kv_bytes:
            fitting = [alt for alt in request.alternatives if alt[2] <= settings.scheduler_max_kv_bytes]
            if fitting:
                provider, model, kv_bytes = min(fitting, key=lambda alt: alt[2])
                return AdmissionDecision(
                    decision="route_elsewhere",
                    reasons=[
                        f"KV estimate {request.kv_cache_bytes / (1024 * 1024):.1f} MB for "
                        f"{request.model} exceeds the {settings.scheduler_max_kv_bytes / (1024 * 1024):.0f} MB budget",
                        f"{model} on {provider} needs {kv_bytes / (1024 * 1024):.1f} MB and can take it",
                    ],
                    limits=limits,
                )
            return AdmissionDecision(
                decision="reject",
                reasons=[
                    f"KV estimate {request.kv_cache_bytes / (1024 * 1024):.1f} MB exceeds the "
                    f"{settings.scheduler_max_kv_bytes / (1024 * 1024):.0f} MB budget and no "
                    "candidate model fits",
                ],
                limits=limits,
            )

        # 2. Token budget over the window: refuse rather than degrade silently.
        projected = tokens_in_window + request.estimated_prompt_tokens + request.estimated_output_tokens
        if projected > settings.scheduler_token_budget:
            retry_after = max(1, int(settings.scheduler_token_window_seconds))
            return AdmissionDecision(
                decision="reject",
                reasons=[
                    f"token budget exhausted: {tokens_in_window} used of "
                    f"{settings.scheduler_token_budget} in the last "
                    f"{settings.scheduler_token_window_seconds:.0f}s, this request needs about "
                    f"{request.estimated_prompt_tokens + request.estimated_output_tokens}"
                ],
                retry_after_seconds=retry_after,
                limits=limits,
            )

        # 3. Per-user fairness: one caller cannot take every slot.
        if user_active >= settings.scheduler_max_concurrent_per_user:
            if queue_length >= settings.scheduler_max_queue:
                return AdmissionDecision(
                    decision="reject",
                    reasons=[
                        f"caller already has {user_active} request(s) in flight "
                        f"(limit {settings.scheduler_max_concurrent_per_user}) and the queue is full "
                        f"({queue_length}/{settings.scheduler_max_queue})"
                    ],
                    retry_after_seconds=max(1, int(settings.scheduler_queue_timeout_seconds / 3)),
                    limits=limits,
                )
            return AdmissionDecision(
                decision="queue",
                reasons=[
                    f"caller already has {user_active} request(s) in flight "
                    f"(limit {settings.scheduler_max_concurrent_per_user}); waiting for one to finish"
                ],
                queue_position=queue_length + 1,
                estimated_wait_ms=self._wait_estimate(request, queue_length, user_active),
                limits=limits,
            )

        # 4. A slot is free: run it now.
        if active_count < settings.scheduler_max_concurrency and user_queued == 0:
            reasons.append(
                f"{active_count} of {settings.scheduler_max_concurrency} slots busy; this request runs now"
            )
            reasons.append(
                f"estimated {request.estimated_total_ms:.0f} ms, "
                f"KV cache {request.kv_cache_bytes / (1024 * 1024):.1f} MB"
            )
            return AdmissionDecision(decision="execute", reasons=reasons, limits=limits)

        # 5. Slots busy: queue if there is room, otherwise apply backpressure.
        if queue_length >= settings.scheduler_max_queue:
            return AdmissionDecision(
                decision="reject",
                reasons=[
                    f"queue is full ({queue_length}/{settings.scheduler_max_queue}) and "
                    f"{active_count}/{settings.scheduler_max_concurrency} slots are busy",
                    "backpressure: retry after the suggested delay",
                ],
                retry_after_seconds=max(1, int(settings.scheduler_queue_timeout_seconds / 3)),
                limits=limits,
            )
        return AdmissionDecision(
            decision="queue",
            reasons=[
                f"all {settings.scheduler_max_concurrency} slots busy; queued at position {queue_length + 1}",
                f"priority {request.priority}",
            ],
            queue_position=queue_length + 1,
            estimated_wait_ms=self._wait_estimate(request, queue_length, user_active),
            limits=limits,
        )

    @staticmethod
    def _wait_estimate(request: AdmissionRequest, queue_length: int, user_active: int) -> float:
        """Rough wait: the queue ahead divided by the concurrency, times a request.

        A queue estimate, not a promise. It uses this request's own predicted
        latency as the unit of work, which is the only number available before
        anything has run.
        """
        concurrency = max(1, 1 + (0 if user_active else 1))
        ahead = max(queue_length, 0)
        return round(request.estimated_total_ms * max(1.0, (ahead + 1) / concurrency), 1)
