"""Registry of in-flight requests, used for cancellation and live counts."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class ActiveRequest:
    id: str
    user_id: str
    provider: str
    model: str
    simulated: bool
    streamed: bool
    status: str = "streaming"
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    started_at: float = field(default_factory=time.monotonic)
    first_token_at: float | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    cancel_requested_at: datetime | None = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def snapshot(self) -> dict:
        now = time.monotonic()
        return {
            "request_id": self.id,
            "user_id": self.user_id,
            "provider": self.provider,
            "model": self.model,
            "simulated": self.simulated,
            "status": "cancelling" if self.cancelled else self.status,
            "age_ms": round((now - self.started_at) * 1000, 1),
            "ttft_ms": round((self.first_token_at - self.started_at) * 1000, 1)
            if self.first_token_at
            else None,
        }


class ActiveRequestRegistry:
    def __init__(self) -> None:
        self._requests: dict[str, ActiveRequest] = {}

    def register(self, request: ActiveRequest) -> ActiveRequest:
        self._requests[request.id] = request
        return request

    def get(self, request_id: str) -> ActiveRequest | None:
        return self._requests.get(request_id)

    def cancel(self, request_id: str, user_id: str) -> ActiveRequest | None:
        request = self._requests.get(request_id)
        if request is None or request.user_id != user_id:
            return None
        request.cancel_event.set()
        request.cancel_requested_at = datetime.now(tz=timezone.utc)
        request.status = "cancelling"
        return request

    def finish(self, request_id: str) -> None:
        self._requests.pop(request_id, None)

    def count(self) -> int:
        return len(self._requests)

    def snapshot(self) -> list[dict]:
        return [request.snapshot() for request in self._requests.values()]
