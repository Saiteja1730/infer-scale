"""Scheduler behaviour: slots, queue order, fairness, expiry, cancellation."""

from __future__ import annotations

import asyncio

import pytest

from app.core.config import Settings
from app.core.errors import OverloadedError, QueueTimeoutError, RequestCancelledError
from app.scheduling.admission import AdmissionRequest
from app.scheduling.scheduler import RequestScheduler


def build_scheduler(**overrides) -> RequestScheduler:
    values = {
        "secret_key": "test",
        "scheduler_enabled": True,
        "scheduler_max_concurrency": 1,
        "scheduler_max_queue": 4,
        "scheduler_queue_timeout_seconds": 2.0,
        "scheduler_max_kv_bytes": 100 * 1024 * 1024,
        "scheduler_token_budget": 100_000,
        "scheduler_token_window_seconds": 60,
        "scheduler_max_concurrent_per_user": 2,
        "scheduler_priority_aging_seconds": 1000.0,
    }
    values.update(overrides)
    return RequestScheduler(Settings(**values))


def admission(request_id: str, *, user: str = "usr_1", priority: str = "normal") -> AdmissionRequest:
    return AdmissionRequest(
        request_id=request_id,
        user_id=user,
        model="qwen2.5-0.5b-instruct-q4_k_m",
        provider="llamacpp",
        estimated_prompt_tokens=100,
        estimated_output_tokens=50,
        kv_cache_bytes=1024 * 1024,
        priority=priority,
        estimated_total_ms=1000.0,
    )


@pytest.mark.asyncio
async def test_acquire_and_release_track_the_slot():
    scheduler = build_scheduler()
    ticket = await scheduler.acquire(admission("req_1"))
    assert ticket.decision == "execute"
    assert scheduler.snapshot()["active_count"] == 1
    await scheduler.release(ticket, tokens=150)
    snapshot = scheduler.snapshot()
    assert snapshot["active_count"] == 0
    assert snapshot["tokens_in_window"] == 150
    assert snapshot["counters"]["completed"] == 1


@pytest.mark.asyncio
async def test_second_request_waits_for_the_slot_and_records_its_wait():
    scheduler = build_scheduler()
    first = await scheduler.acquire(admission("req_1"))
    waiting = asyncio.create_task(scheduler.acquire(admission("req_2")))
    await asyncio.sleep(0.05)
    assert scheduler.snapshot()["queue_depth"] == 1
    await scheduler.release(first)
    second = await asyncio.wait_for(waiting, timeout=1.0)
    assert second.request_id == "req_2"
    assert second.queued_ms > 0
    assert scheduler.snapshot()["active_count"] == 1


@pytest.mark.asyncio
async def test_interactive_priority_is_admitted_before_batch():
    scheduler = build_scheduler()
    first = await scheduler.acquire(admission("req_1"))
    batch = asyncio.create_task(scheduler.acquire(admission("req_batch", priority="batch")))
    await asyncio.sleep(0.02)
    interactive = asyncio.create_task(scheduler.acquire(admission("req_fast", priority="interactive")))
    await asyncio.sleep(0.05)
    await scheduler.release(first)
    admitted = await asyncio.wait_for(asyncio.gather(interactive, batch, return_exceptions=True), timeout=2.0)
    assert admitted[0].request_id == "req_fast"


@pytest.mark.asyncio
async def test_fairness_prefers_the_caller_with_fewer_requests_running():
    """The policy is tested directly, so it cannot pass by timing luck."""
    import time as _time

    from app.scheduling.scheduler import QueuedTicket

    scheduler = build_scheduler(scheduler_max_concurrency=2)
    busy = await scheduler.acquire(admission("req_1", user="usr_busy"))
    now = _time.monotonic()
    loop = asyncio.get_running_loop()
    queued_busy = QueuedTicket(
        request=admission("req_3", user="usr_busy"),
        enqueued_at=now - 1.0,
        deadline=now + 10.0,
        future=loop.create_future(),
    )
    queued_other = QueuedTicket(
        request=admission("req_4", user="usr_other"),
        enqueued_at=now,
        deadline=now + 10.0,
        future=loop.create_future(),
    )
    scheduler._queue.extend([queued_busy, queued_other])
    picked = scheduler._pick_next_locked(now)
    assert picked is queued_other, "the caller with no request in flight goes first"
    for item in (queued_busy, queued_other):
        item.future.cancel()
    await scheduler.release(busy)


@pytest.mark.asyncio
async def test_queue_timeout_drops_the_request():
    scheduler = build_scheduler(scheduler_queue_timeout_seconds=0.2)
    first = await scheduler.acquire(admission("req_1"))
    with pytest.raises(QueueTimeoutError):
        await scheduler.acquire(admission("req_2"))
    assert scheduler.snapshot()["counters"]["expired"] == 1
    await scheduler.release(first)


@pytest.mark.asyncio
async def test_cancelling_a_queued_request_removes_it():
    scheduler = build_scheduler()
    first = await scheduler.acquire(admission("req_1"))
    waiting = asyncio.create_task(scheduler.acquire(admission("req_2")))
    await asyncio.sleep(0.05)
    assert await scheduler.cancel("req_2", user_id="usr_1") == "queued"
    with pytest.raises(RequestCancelledError):
        await asyncio.wait_for(waiting, timeout=1.0)
    assert scheduler.snapshot()["queue_depth"] == 0
    assert scheduler.snapshot()["counters"]["cancelled"] == 1
    await scheduler.release(first)


@pytest.mark.asyncio
async def test_cancelling_a_running_request_sets_its_event():
    scheduler = build_scheduler()
    ticket = await scheduler.acquire(admission("req_1"))
    assert await scheduler.cancel("req_1", user_id="usr_1") == "running"
    assert ticket.cancel_event.is_set()
    await scheduler.release(ticket)


@pytest.mark.asyncio
async def test_a_full_queue_is_refused_with_backpressure():
    scheduler = build_scheduler(scheduler_max_queue=1)
    first = await scheduler.acquire(admission("req_1"))
    second = asyncio.create_task(scheduler.acquire(admission("req_2")))
    await asyncio.sleep(0.05)
    with pytest.raises(OverloadedError) as error:
        await scheduler.acquire(admission("req_3"))
    assert error.value.status_code == 503
    assert "Retry-After" in error.value.headers
    await scheduler.cancel("req_2", user_id="usr_1")
    with pytest.raises(RequestCancelledError):
        await asyncio.wait_for(second, timeout=1.0)
    await scheduler.release(first)


@pytest.mark.asyncio
async def test_cache_hits_bypass_the_scheduler():
    scheduler = build_scheduler(scheduler_max_concurrency=1)
    first = await scheduler.acquire(admission("req_1"))
    hit = AdmissionRequest(
        request_id="req_hit",
        user_id="usr_2",
        model="qwen2.5-0.5b-instruct-q4_k_m",
        provider="llamacpp",
        estimated_prompt_tokens=10,
        estimated_output_tokens=10,
        kv_cache_bytes=0,
        cache_status="hit",
    )
    ticket = await scheduler.acquire(hit)
    assert ticket.decision == "execute"
    assert "cache hit" in " ".join(ticket.reasons)
    await scheduler.release(ticket)
    await scheduler.release(first)
