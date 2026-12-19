"""Bounded, priority-aware request scheduler.

The gateway has a fixed number of inference slots. This module owns them: it
decides who runs now, who waits, and who is turned away, and it does so with a
policy that can be read in the code and reproduced in a test.

Rules, in the order they apply:

1. **Bounded.** At most `scheduler_max_concurrency` requests run at once and at
   most `scheduler_max_queue` wait. A full queue is a refusal with a retry hint,
   never an unbounded backlog.
2. **Expiring.** A queued request has a deadline. Past it, the request is
   dropped with `queue_timeout` rather than waiting forever.
3. **Prioritised with aging.** `interactive` beats `normal` beats `batch`, but a
   waiting request gains one priority level every
   `scheduler_priority_aging_seconds`, so a batch job cannot be starved by a
   steady stream of interactive ones.
4. **Fair.** Among admissible requests, the caller with fewer requests in flight
   goes first, and no caller may hold more than
   `scheduler_max_concurrent_per_user` slots. One client cannot take the box.
5. **Cancellable.** Cancelling a queued request removes it immediately;
   cancelling a running one sets the event the generation loop already checks.

Everything the scheduler reports is measured here: queue waits are wall clock,
counts are its own counters, and the memory numbers it compares come from the
router's theoretical KV estimate (labelled as such).
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.core.config import Settings
from app.core.errors import OverloadedError, QueueTimeoutError, RequestCancelledError
from app.core.logging import get_logger
from app.scheduling.admission import AdmissionController, AdmissionDecision, AdmissionRequest

log = get_logger("app.scheduling.scheduler")


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


@dataclass(slots=True)
class SchedulerTicket:
    """A request that holds an inference slot."""

    request_id: str
    user_id: str
    model: str
    provider: str
    priority: str
    admitted_at: float
    queued_ms: float
    decision: str
    reasons: list[str]
    kv_cache_bytes: int
    estimated_total_ms: float
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def age_ms(self) -> float:
        return round((time.monotonic() - self.admitted_at) * 1000, 1)

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "model": self.model,
            "provider": self.provider,
            "priority": self.priority,
            "decision": self.decision,
            "queued_ms": round(self.queued_ms, 1),
            "running_ms": self.age_ms,
            "kv_cache_bytes": self.kv_cache_bytes,
            "kv_cache_mb": round(self.kv_cache_bytes / (1024 * 1024), 2),
            "estimated_total_ms": round(self.estimated_total_ms, 1),
            "cancelling": self.cancel_event.is_set(),
            "admitted_at": datetime.fromtimestamp(
                time.time() - (time.monotonic() - self.admitted_at), tz=timezone.utc
            ).isoformat(),
            "reasons": self.reasons,
        }


@dataclass(slots=True)
class QueuedTicket:
    """A request waiting for a slot."""

    request: AdmissionRequest
    enqueued_at: float
    deadline: float
    future: asyncio.Future
    cancelled: bool = False
    position_at_enqueue: int = 0

    @property
    def waited_ms(self) -> float:
        return round((time.monotonic() - self.enqueued_at) * 1000, 1)

    def to_dict(self, position: int) -> dict:
        return {
            "position": position,
            "request_id": self.request.request_id,
            "user_id": self.request.user_id,
            "model": self.request.model,
            "provider": self.request.provider,
            "priority": self.request.priority,
            "waited_ms": self.waited_ms,
            "expires_in_ms": round(max(0.0, (self.deadline - time.monotonic()) * 1000), 1),
            "kv_cache_bytes": self.request.kv_cache_bytes,
            "estimated_total_ms": round(self.request.estimated_total_ms, 1),
        }


class RequestScheduler:
    def __init__(
        self,
        settings: Settings,
        admission: AdmissionController | None = None,
    ) -> None:
        self.settings = settings
        self.admission = admission or AdmissionController(settings)
        self._active: dict[str, SchedulerTicket] = {}
        self._queue: list[QueuedTicket] = []
        self._tokens: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()
        self._stats: dict[str, Any] = {
            "admitted": 0,
            "queued": 0,
            "rejected": 0,
            "expired": 0,
            "cancelled": 0,
            "routed_elsewhere": 0,
            "completed": 0,
            "queue_wait_ms_total": 0.0,
            "queue_wait_ms_max": 0.0,
        }

    # --- helpers -------------------------------------------------------
    def _tokens_in_window(self, now: float) -> int:
        window = self.settings.scheduler_token_window_seconds
        while self._tokens and now - self._tokens[0][0] > window:
            self._tokens.popleft()
        return sum(tokens for _, tokens in self._tokens)

    def _user_active(self, user_id: str) -> int:
        return sum(1 for ticket in self._active.values() if ticket.user_id == user_id)

    def _user_queued(self, user_id: str) -> int:
        return sum(1 for item in self._queue if item.request.user_id == user_id)

    def _effective_priority(self, item: QueuedTicket, now: float) -> int:
        """Priority level after aging, in whole levels.

        Whole levels, not a continuous bonus: a fraction of a level would
        outrank the fairness tiebreak below it and quietly defeat it. A request
        gains one level for each full aging window it has waited.
        """
        aging = max(self.settings.scheduler_priority_aging_seconds, 0.001)
        levels = int(max(0.0, now - item.enqueued_at) / aging)
        return item.request.priority_rank - levels

    def _evaluate_locked(self, request: AdmissionRequest, now: float) -> AdmissionDecision:
        return self.admission.evaluate(
            request,
            active_count=len(self._active),
            queue_length=len(self._queue),
            tokens_in_window=self._tokens_in_window(now),
            user_active=self._user_active(request.user_id),
            user_queued=self._user_queued(request.user_id),
        )

    def _admit_locked(
        self, request: AdmissionRequest, decision: AdmissionDecision, now: float, *, queued_ms: float
    ) -> SchedulerTicket:
        ticket = SchedulerTicket(
            request_id=request.request_id,
            user_id=request.user_id,
            model=request.model,
            provider=request.provider,
            priority=request.priority,
            admitted_at=now,
            queued_ms=queued_ms,
            decision=decision.decision,
            reasons=list(decision.reasons),
            kv_cache_bytes=request.kv_cache_bytes,
            estimated_total_ms=request.estimated_total_ms,
        )
        self._active[ticket.request_id] = ticket
        self._stats["admitted"] += 1
        if decision.decision == "route_elsewhere":
            self._stats["routed_elsewhere"] += 1
        if queued_ms:
            self._stats["queue_wait_ms_total"] += queued_ms
            self._stats["queue_wait_ms_max"] = max(self._stats["queue_wait_ms_max"], queued_ms)
        return ticket

    def _pick_next_locked(self, now: float) -> QueuedTicket | None:
        """The next request that may start, or None if nothing can."""
        if len(self._active) >= self.settings.scheduler_max_concurrency:
            return None
        tokens = self._tokens_in_window(now)
        candidates = []
        for item in self._queue:
            if item.cancelled:
                continue
            if self._user_active(item.request.user_id) >= self.settings.scheduler_max_concurrent_per_user:
                continue
            projected = tokens + item.request.estimated_prompt_tokens + item.request.estimated_output_tokens
            if projected > self.settings.scheduler_token_budget:
                continue
            candidates.append(item)
        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                self._effective_priority(item, now),
                self._user_active(item.request.user_id),
                item.enqueued_at,
            )
        )
        return candidates[0]

    def _dispatch_locked(self, now: float | None = None) -> None:
        now = now or time.monotonic()
        while True:
            item = self._pick_next_locked(now)
            if item is None:
                return
            self._queue.remove(item)
            decision = AdmissionDecision(
                decision="execute",
                reasons=[
                    f"admitted from queue after {item.waited_ms:.0f} ms",
                    f"priority {item.request.priority}",
                ],
                limits=self.admission.limits(),
            )
            ticket = self._admit_locked(item.request, decision, now, queued_ms=item.waited_ms)
            if not item.future.done():
                item.future.set_result(ticket)

    def _expire_locked(self, now: float) -> None:
        expired = [item for item in self._queue if now >= item.deadline and not item.cancelled]
        for item in expired:
            self._queue.remove(item)
            self._stats["expired"] += 1
            if not item.future.done():
                item.future.set_exception(QueueTimeoutError("queue timeout"))
            log.info(
                "request_queue_expired",
                extra={"request_id": item.request.request_id, "waited_ms": item.waited_ms},
            )

    # --- public API ----------------------------------------------------
    async def acquire(self, request: AdmissionRequest) -> SchedulerTicket:
        """Admit, queue and wait, or raise. Never blocks a slot it did not take."""
        if not self.settings.scheduler_enabled or request.cache_status == "hit":
            now = time.monotonic()
            decision = AdmissionDecision(
                decision="execute",
                reasons=["scheduler disabled" if not self.settings.scheduler_enabled else "cache hit bypasses the scheduler"],
                limits=self.admission.limits(),
            )
            async with self._lock:
                return self._admit_locked(request, decision, now, queued_ms=0.0)

        now = time.monotonic()
        async with self._lock:
            self._expire_locked(now)
            decision = self._evaluate_locked(request, now)
            if decision.decision == "reject":
                self._stats["rejected"] += 1
                log.info(
                    "request_rejected",
                    extra={
                        "request_id": request.request_id,
                        "reasons": decision.reasons,
                        "retry_after": decision.retry_after_seconds,
                    },
                )
                raise OverloadedError(
                    "The gateway is at capacity; this request was refused",
                    details={
                        "reasons": decision.reasons,
                        "limits": decision.limits,
                        "retry_after_seconds": decision.retry_after_seconds,
                    },
                    headers={"Retry-After": str(decision.retry_after_seconds or 1)},
                )
            if decision.decision in ("execute", "route_elsewhere"):
                return self._admit_locked(request, decision, now, queued_ms=0.0)

            loop = asyncio.get_running_loop()
            item = QueuedTicket(
                request=request,
                enqueued_at=now,
                deadline=now + self.settings.scheduler_queue_timeout_seconds,
                future=loop.create_future(),
                position_at_enqueue=len(self._queue) + 1,
            )
            self._queue.append(item)
            self._stats["queued"] += 1
            self._dispatch_locked(now)
            if item.future.done():
                return item.future.result()

        timeout = max(0.05, item.deadline - time.monotonic())
        try:
            return await asyncio.wait_for(asyncio.shield(item.future), timeout=timeout)
        except asyncio.TimeoutError as exc:
            async with self._lock:
                if item in self._queue:
                    self._queue.remove(item)
                    self._stats["expired"] += 1
            log.info(
                "request_queue_timeout",
                extra={"request_id": request.request_id, "waited_ms": item.waited_ms},
            )
            raise QueueTimeoutError(
                "The request waited longer than the queue timeout",
                details={
                    "waited_ms": item.waited_ms,
                    "queue_timeout_seconds": self.settings.scheduler_queue_timeout_seconds,
                    "queue_length": len(self._queue),
                },
            ) from exc
        except RequestCancelledError:
            raise
        except asyncio.CancelledError:
            async with self._lock:
                if item in self._queue:
                    self._queue.remove(item)
            raise

    async def release(self, ticket: SchedulerTicket, *, tokens: int = 0) -> None:
        async with self._lock:
            if self._active.pop(ticket.request_id, None) is not None:
                self._stats["completed"] += 1
            if tokens:
                self._tokens.append((time.monotonic(), tokens))
            self._expire_locked(time.monotonic())
            self._dispatch_locked()

    async def cancel(self, request_id: str, *, user_id: str | None = None) -> str | None:
        """Cancel a queued or running request. Returns where it was found."""
        async with self._lock:
            ticket = self._active.get(request_id)
            if ticket is not None and (user_id is None or ticket.user_id == user_id):
                ticket.cancel_event.set()
                return "running"
            for item in list(self._queue):
                if item.request.request_id == request_id and (
                    user_id is None or item.request.user_id == user_id
                ):
                    item.cancelled = True
                    self._queue.remove(item)
                    self._stats["cancelled"] += 1
                    if not item.future.done():
                        item.future.set_exception(RequestCancelledError("cancelled while queued"))
                    self._dispatch_locked()
                    return "queued"
        return None

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "enabled": self.settings.scheduler_enabled,
            "active": [ticket.to_dict() for ticket in self._active.values()],
            "queue": [item.to_dict(index + 1) for index, item in enumerate(self._queue)],
            "active_count": len(self._active),
            "queue_depth": len(self._queue),
            "tokens_in_window": self._tokens_in_window(now),
            "limits": self.admission.limits(),
            "counters": dict(self._stats),
            "average_queue_wait_ms": round(
                self._stats["queue_wait_ms_total"] / self._stats["admitted"], 1
            )
            if self._stats["admitted"]
            else 0.0,
            "generated_at": _utcnow().isoformat(),
        }
