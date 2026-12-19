"""Phase 6: password hashing, API key material and the tracing store."""

from __future__ import annotations

import time

import pytest

from app.core.security import (
    generate_api_key,
    hash_api_key,
    hash_password,
    needs_rehash,
    verify_password,
)
from app.observability.tracing import TraceStore


# --- password hashing -------------------------------------------------


def test_long_password_every_byte_counts():
    """bcrypt ignores input past 72 bytes; the pre-hash must not.

    Two passwords that share their first 80 characters and differ afterwards
    must not authenticate each other. With plain bcrypt they would.
    """
    base = "A" * 80
    first = f"{base}first-tail"
    second = f"{base}second-tail"
    hashed = hash_password(first)
    assert verify_password(first, hashed) is True
    assert verify_password(second, hashed) is False


def test_hash_is_bcrypt_sha256_and_verifies():
    hashed = hash_password("correct horse battery staple")
    assert hashed.startswith("bcrypt_sha256$")
    assert verify_password("correct horse battery staple", hashed) is True
    assert verify_password("wrong password", hashed) is False
    assert needs_rehash(hashed) is False


def test_legacy_bcrypt_hash_still_verifies_and_is_flagged():
    import bcrypt

    legacy = bcrypt.hashpw(b"legacy-password", bcrypt.gensalt(rounds=4)).decode()
    assert legacy.startswith("$2")
    assert verify_password("legacy-password", legacy) is True
    assert verify_password("other", legacy) is False
    assert needs_rehash(legacy) is True


def test_empty_password_never_verifies():
    assert verify_password("", hash_password("something")) is False
    with pytest.raises(ValueError):
        hash_password("")


# --- API keys ---------------------------------------------------------


def test_api_key_material_is_hashed_not_stored():
    plaintext, prefix, digest = generate_api_key()
    assert plaintext.startswith("isk_")
    assert prefix == plaintext[:12]
    assert digest == hash_api_key(plaintext)
    assert plaintext not in digest
    assert len(digest) == 64


def test_two_api_keys_differ():
    first, _, first_digest = generate_api_key()
    second, _, second_digest = generate_api_key()
    assert first != second
    assert first_digest != second_digest


# --- tracing ----------------------------------------------------------


def test_trace_records_spans_in_order():
    store = TraceStore(capacity=10)
    trace = store.begin("req_1", method="POST", path="/api/v1/chat/stream", user_id="usr_1")
    with store.span("req_1", "cache_lookup") as span:
        span.attributes["hit"] = False
        time.sleep(0.01)
    store.record("req_1", "provider_stream", 123.4, ttft_ms=100.0)
    store.finish("req_1", status="completed", status_code=200)

    payload = trace.to_dict()
    assert [span["name"] for span in payload["spans"]] == ["cache_lookup", "provider_stream"]
    assert payload["spans"][0]["attributes"]["hit"] is False
    assert payload["spans"][0]["duration_ms"] >= 5
    assert payload["spans"][1]["duration_ms"] == 123.4
    assert payload["status"] == "completed"
    assert payload["status_code"] == 200
    assert payload["instrumented_ms"] >= 128


def test_trace_store_evicts_oldest_beyond_capacity():
    store = TraceStore(capacity=2)
    for index in range(4):
        store.begin(f"req_{index}", path="/")
    assert store.get("req_0") is None
    assert store.get("req_3") is not None
    assert store.dropped == 2


def test_recent_traces_are_filtered_by_user():
    store = TraceStore(capacity=10)
    store.begin("req_a", path="/", user_id="usr_a")
    store.begin("req_b", path="/", user_id="usr_b")
    assert [t.request_id for t in store.recent(10, user_id="usr_a")] == ["req_a"]
    assert len(store.recent(10)) == 2


def test_finishing_an_unknown_trace_is_a_no_op():
    store = TraceStore()
    assert store.finish("req_missing") is None
