"""Request-level tracing with correlation IDs.

One trace per request. A trace holds the request id the client already sees
(``X-Request-ID``), the authenticated user, and the spans the gateway went
through: authentication, cache lookup, routing, admission, the provider call
and persistence. Each span records how long it took and what it decided.

This is not distributed tracing and does not pretend to be: there is one
process, so a trace lives in this process's memory in a bounded ring buffer.
That is enough to answer "where did this request's 4 seconds go" for the last
few hundred requests, and the JSON shape is deliberately close to OpenTelemetry
spans so exporting it later is a mapping, not a rewrite.

Nothing here samples, estimates or fabricates a span. A stage that did not run
has no span, and a span whose duration was not measured says ``duration_ms:
null``.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass
class Span:
    """One timed stage inside a request."""

    name: str
    started_at: str
    started_monotonic: float
    duration_ms: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 2) if self.duration_ms is not None else None,
            "attributes": self.attributes,
        }


@dataclass
class Trace:
    """Every span one request produced."""

    trace_id: str
    request_id: str
    method: str
    path: str
    user_id: str | None = None
    started_at: str = field(default_factory=_utcnow)
    finished_at: str | None = None
    status: str = "in_progress"
    status_code: int | None = None
    spans: list[Span] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        total = sum(span.duration_ms or 0.0 for span in self.spans)
        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "method": self.method,
            "path": self.path,
            "user_id": self.user_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "status_code": self.status_code,
            # Spans are sequential in this gateway, so the sum is the time spent
            # inside instrumented stages; it is not the request wall time.
            "instrumented_ms": round(total, 2),
            "spans": [span.to_dict() for span in self.spans],
        }


class TraceStore:
    """Bounded, thread-safe registry of recent traces, keyed by request id."""

    def __init__(self, capacity: int = 500) -> None:
        self.capacity = max(1, capacity)
        self._traces: OrderedDict[str, Trace] = OrderedDict()
        self._lock = threading.Lock()
        self.dropped = 0

    # -- lifecycle -----------------------------------------------------
    def begin(
        self,
        request_id: str,
        *,
        method: str = "",
        path: str = "",
        user_id: str | None = None,
    ) -> Trace:
        trace = Trace(
            trace_id=f"trace_{uuid.uuid4().hex[:24]}",
            request_id=request_id,
            method=method,
            path=path,
            user_id=user_id,
        )
        with self._lock:
            self._traces[request_id] = trace
            self._traces.move_to_end(request_id)
            while len(self._traces) > self.capacity:
                self._traces.popitem(last=False)
                self.dropped += 1
        return trace

    def get(self, request_id: str) -> Trace | None:
        with self._lock:
            return self._traces.get(request_id)

    def finish(
        self,
        request_id: str,
        *,
        status: str = "completed",
        status_code: int | None = None,
        user_id: str | None = None,
    ) -> Trace | None:
        trace = self.get(request_id)
        if trace is None:
            return None
        trace.status = status
        trace.finished_at = _utcnow()
        if status_code is not None:
            trace.status_code = status_code
        if user_id and trace.user_id is None:
            trace.user_id = user_id
        return trace

    def recent(self, limit: int = 20, *, user_id: str | None = None) -> list[Trace]:
        with self._lock:
            traces = list(reversed(self._traces.values()))
        if user_id is not None:
            traces = [trace for trace in traces if trace.user_id == user_id]
        return traces[:limit]

    # -- spans ---------------------------------------------------------
    def record(
        self, request_id: str, name: str, duration_ms: float, **attributes: Any
    ) -> None:
        """Add a span whose duration was measured by the caller.

        Used where a stage's timing already exists (the provider stream is timed
        from first byte to last token) so the trace reuses that measurement
        instead of wrapping the stage in a second timer that would disagree.
        """
        trace = self.get(request_id)
        if trace is None:
            return
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(milliseconds=max(duration_ms, 0.0))
        trace.spans.append(
            Span(
                name=name,
                started_at=start.isoformat(),
                started_monotonic=time.monotonic(),
                duration_ms=duration_ms,
                attributes=attributes,
            )
        )

    @contextmanager
    def span(self, request_id: str, name: str, **attributes: Any) -> Iterator[Span]:
        """Time one stage. Attributes recorded at entry can be updated by the caller."""
        trace = self.get(request_id)
        span = Span(name=name, started_at=_utcnow(), started_monotonic=time.monotonic())
        span.attributes.update(attributes)
        if trace is not None:
            trace.spans.append(span)
        started = span.started_monotonic
        try:
            yield span
        finally:
            span.duration_ms = (time.monotonic() - started) * 1000.0


#: Process-wide store. One per gateway process, like the metrics counters.
trace_store = TraceStore()
