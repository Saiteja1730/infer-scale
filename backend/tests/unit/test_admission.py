"""Admission decisions: every outcome, and the reason attached to it."""

from __future__ import annotations

from app.core.config import Settings
from app.scheduling.admission import AdmissionController, AdmissionRequest


def controller(**overrides) -> AdmissionController:
    settings = Settings(
        secret_key="test",
        scheduler_max_concurrency=2,
        scheduler_max_queue=3,
        scheduler_max_kv_bytes=100 * 1024 * 1024,
        scheduler_token_budget=10_000,
        scheduler_token_window_seconds=60,
        scheduler_max_concurrent_per_user=2,
        **overrides,
    )
    return AdmissionController(settings)


def request(**overrides) -> AdmissionRequest:
    payload = {
        "request_id": "req_1",
        "user_id": "usr_1",
        "model": "qwen2.5-0.5b-instruct-q4_k_m",
        "provider": "llamacpp",
        "estimated_prompt_tokens": 200,
        "estimated_output_tokens": 100,
        "kv_cache_bytes": 4 * 1024 * 1024,
        "priority": "normal",
        "estimated_total_ms": 2000.0,
    }
    payload.update(overrides)
    return AdmissionRequest(**payload)


def test_executes_when_a_slot_is_free():
    decision = controller().evaluate(
        request(), active_count=0, queue_length=0, tokens_in_window=0, user_active=0, user_queued=0
    )
    assert decision.decision == "execute"
    assert any("runs now" in reason for reason in decision.reasons)


def test_queues_when_all_slots_are_busy():
    decision = controller().evaluate(
        request(), active_count=2, queue_length=1, tokens_in_window=0, user_active=0, user_queued=0
    )
    assert decision.decision == "queue"
    assert decision.queue_position == 2
    assert decision.estimated_wait_ms is not None


def test_rejects_with_backpressure_when_the_queue_is_full():
    decision = controller().evaluate(
        request(), active_count=2, queue_length=3, tokens_in_window=0, user_active=0, user_queued=0
    )
    assert decision.decision == "reject"
    assert decision.retry_after_seconds is not None
    assert any("queue is full" in reason for reason in decision.reasons)


def test_routes_elsewhere_when_this_model_cannot_hold_the_request():
    decision = controller().evaluate(
        request(kv_cache_bytes=200 * 1024 * 1024, alternatives=[("llamacpp", "small", 5 * 1024 * 1024)]),
        active_count=0, queue_length=0, tokens_in_window=0, user_active=0, user_queued=0,
    )
    assert decision.decision == "route_elsewhere"
    assert any("small" in reason for reason in decision.reasons)


def test_rejects_when_nothing_can_hold_the_request():
    decision = controller().evaluate(
        request(kv_cache_bytes=200 * 1024 * 1024),
        active_count=0, queue_length=0, tokens_in_window=0, user_active=0, user_queued=0,
    )
    assert decision.decision == "reject"
    assert any("no candidate model fits" in reason for reason in decision.reasons)


def test_rejects_when_the_token_budget_is_exhausted():
    decision = controller().evaluate(
        request(), active_count=0, queue_length=0, tokens_in_window=9_950, user_active=0, user_queued=0
    )
    assert decision.decision == "reject"
    assert any("token budget" in reason for reason in decision.reasons)


def test_one_caller_cannot_take_every_slot():
    decision = controller().evaluate(
        request(), active_count=1, queue_length=0, tokens_in_window=0, user_active=2, user_queued=0
    )
    assert decision.decision == "queue"
    assert any("in flight" in reason for reason in decision.reasons)


def test_limits_are_reported_with_every_decision():
    decision = controller().evaluate(
        request(), active_count=0, queue_length=0, tokens_in_window=0, user_active=0, user_queued=0
    )
    assert decision.limits["max_concurrency"] == 2
    assert decision.limits["max_queue"] == 3
