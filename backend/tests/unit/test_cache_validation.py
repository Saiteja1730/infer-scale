"""Semantic reuse: a similarity score is never enough on its own."""

from __future__ import annotations

import time

import pytest

from app.cache.exact import CacheEntry
from app.cache.guards import analyze_query, validate_candidate

NOW = time.time()
QUESTION = "How many business days does a refund take?"
VECTOR_HASH = {
    "scope": "user:u1",
    "model": "qwen2.5:0.5b",
    "params_hash": "params-a",
    "system_hash": "system-a",
    "context_hash": "context-a",
}


def stored_entry(query: str, **overrides) -> dict:
    features = analyze_query(query)
    payload = {
        "key": "a" * 64,
        "kind": "semantic",
        "scope": VECTOR_HASH["scope"],
        "query": query,
        "response": "Five business days.",
        "model": VECTOR_HASH["model"],
        "provider": "mock",
        "simulated": False,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        "latency_ms": 900.0,
        "created_at": NOW - 60,
        "expires_at": NOW + 3600,
        "params_hash": VECTOR_HASH["params_hash"],
        "system_hash": VECTOR_HASH["system_hash"],
        "context_hash": VECTOR_HASH["context_hash"],
        "conversation_id": None,
        "turn_depth": 0,
        "hits": 0,
        "version": 1,
        "tokens": sorted(features.tokens),
        "numbers": list(features.numbers),
        "dates": list(features.dates),
        "negations": list(features.negations),
        "token_count": features.token_count,
    }
    payload.update(overrides)
    return payload


def verdict(payload: dict, query: str, score: float = 0.97, **overrides):
    values = dict(
        payload={**payload, "score": score},
        features=analyze_query(query),
        scope=VECTOR_HASH["scope"],
        model=VECTOR_HASH["model"],
        params_hash=VECTOR_HASH["params_hash"],
        system_hash=VECTOR_HASH["system_hash"],
        context_hash=VECTOR_HASH["context_hash"],
        threshold=0.92,
        min_overlap=0.6,
        now=NOW,
    )
    values.update(overrides)
    return validate_candidate(**values)


def test_a_faithful_paraphrase_is_accepted():
    result = verdict(stored_entry(QUESTION), "How many business days does a refund take?")
    assert result.accepted is True
    assert result.reason == "accepted"


def test_score_below_threshold_is_refused():
    result = verdict(stored_entry(QUESTION), QUESTION, score=0.90)
    assert result.accepted is False
    assert result.reason == "below_threshold"


def test_changed_number_is_refused_even_at_high_similarity():
    payload = stored_entry("Refunds take 5 business days")
    result = verdict(payload, "Refunds take 30 business days", score=0.99)
    assert result.accepted is False
    assert result.reason == "numeric_mismatch"
    assert result.details["stored"] == ["5"]
    assert result.details["incoming"] == ["30"]


def test_reordered_numbers_are_refused():
    payload = stored_entry("The plan is 3 users for 12 months")
    result = verdict(payload, "The plan is 12 users for 3 months", score=0.99)
    assert result.accepted is False
    assert result.reason == "numeric_mismatch"


def test_a_date_in_the_current_year_is_treated_as_time_sensitive():
    payload = stored_entry("The release is scheduled for 2026-03-01")
    result = verdict(payload, "The release is scheduled for 2026-03-01", score=1.0)
    assert result.accepted is False
    assert result.reason == "dynamic_query"


def test_changed_date_is_refused():
    payload = stored_entry("The release is scheduled for 2027-03-01")
    result = verdict(payload, "The release is scheduled for 2027-03-02", score=0.99)
    assert result.accepted is False
    assert result.reason == "date_mismatch"


def test_flipped_negation_is_refused():
    payload = stored_entry("The flag is not red")
    result = verdict(payload, "The flag is red", score=0.97)
    assert result.accepted is False
    assert result.reason == "negation_mismatch"


def test_negation_pointed_at_a_different_target_is_refused():
    payload = stored_entry("the flag is not red")
    result = verdict(payload, "the flag is not blue", score=0.98)
    assert result.accepted is False
    assert result.reason == "negation_mismatch"


def test_a_different_system_prompt_is_refused():
    payload = stored_entry(QUESTION)
    result = verdict(payload, QUESTION, system_hash="system-b")
    assert result.accepted is False
    assert result.reason == "system_mismatch"


def test_a_different_document_set_is_refused():
    payload = stored_entry(QUESTION)
    result = verdict(payload, QUESTION, context_hash="context-b")
    assert result.accepted is False
    assert result.reason == "context_mismatch"


def test_a_different_user_scope_is_refused():
    payload = stored_entry(QUESTION)
    result = verdict(payload, QUESTION, scope="user:u2")
    assert result.accepted is False
    assert result.reason == "scope_mismatch"


def test_a_different_model_is_refused():
    payload = stored_entry(QUESTION)
    result = verdict(payload, QUESTION, model="llama3.2:1b")
    assert result.accepted is False
    assert result.reason == "model_mismatch"


def test_different_generation_parameters_are_refused():
    payload = stored_entry(QUESTION)
    result = verdict(payload, QUESTION, params_hash="params-b")
    assert result.accepted is False
    assert result.reason == "params_mismatch"


def test_an_expired_entry_is_refused():
    payload = stored_entry(QUESTION, expires_at=NOW - 1)
    result = verdict(payload, QUESTION)
    assert result.accepted is False
    assert result.reason == "expired"


def test_a_dynamic_question_is_refused_even_if_it_matches():
    payload = stored_entry("What is the latest version of Python")
    result = verdict(payload, "What is the latest version of Python", score=1.0)
    assert result.accepted is False
    assert result.reason == "dynamic_query"


def test_a_loosely_related_question_is_refused_on_overlap():
    payload = stored_entry("How do I reset my router at home")
    result = verdict(payload, "What is the capital of France", score=0.93)
    assert result.accepted is False
    assert result.reason in {"low_overlap", "length_mismatch"}


def test_a_much_longer_question_is_refused():
    payload = stored_entry("Explain caching")
    long_query = "Explain caching " + " ".join(f"detail{index}" for index in range(40))
    result = verdict(payload, long_query, score=0.95, min_overlap=0.0)
    assert result.accepted is False
    assert result.reason == "length_mismatch"


def test_validation_reports_the_score_it_judged():
    result = verdict(stored_entry(QUESTION), QUESTION, score=0.973)
    payload = result.to_dict()
    assert payload["score"] == pytest.approx(0.973, abs=1e-6)
    assert payload["accepted"] is True


def test_entry_payload_round_trips_through_the_validator():
    """The payload a real store writes is the payload validation reads."""
    entry = CacheEntry(
        key="b" * 64,
        kind="semantic",
        scope=VECTOR_HASH["scope"],
        query=QUESTION,
        response="Five business days.",
        model=VECTOR_HASH["model"],
        provider="mock",
        simulated=False,
        usage={"prompt_tokens": 9, "completion_tokens": 3},
        created_at=NOW - 30,
        expires_at=NOW + 60,
        params_hash=VECTOR_HASH["params_hash"],
        system_hash=VECTOR_HASH["system_hash"],
        context_hash=VECTOR_HASH["context_hash"],
    )
    features = analyze_query(QUESTION)
    payload = {
        **entry.to_payload(),
        "tokens": sorted(features.tokens),
        "numbers": list(features.numbers),
        "dates": list(features.dates),
        "negations": list(features.negations),
        "token_count": features.token_count,
        "score": 0.99,
    }
    result = validate_candidate(
        payload=payload,
        features=features,
        scope=VECTOR_HASH["scope"],
        model=VECTOR_HASH["model"],
        params_hash=VECTOR_HASH["params_hash"],
        system_hash=VECTOR_HASH["system_hash"],
        context_hash=VECTOR_HASH["context_hash"],
        threshold=0.92,
        min_overlap=0.6,
        now=NOW,
    )
    assert result.accepted is True
    assert CacheEntry.from_payload(payload) is not None
