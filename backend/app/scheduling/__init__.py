"""Phase 3: resource-aware admission control and request scheduling.

The gateway runs on one CPU with a fixed memory budget. This package decides,
per request, whether it can run now, must wait, must be refused, or should be
sent to a different model; and it keeps that decision explainable.
"""

from app.scheduling.admission import AdmissionController, AdmissionDecision, AdmissionRequest
from app.scheduling.kv_cache import MemoryEstimate, estimate_memory
from app.scheduling.scheduler import QueuedTicket, RequestScheduler, SchedulerTicket

__all__ = [
    "AdmissionController",
    "AdmissionDecision",
    "AdmissionRequest",
    "MemoryEstimate",
    "QueuedTicket",
    "RequestScheduler",
    "SchedulerTicket",
    "estimate_memory",
]
