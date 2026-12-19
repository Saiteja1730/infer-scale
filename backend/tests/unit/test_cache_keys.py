"""Cache keys: the parts that decide whether two requests are the same request."""

from __future__ import annotations

from app.cache.keys import (
    build_cache_key,
    document_fingerprint,
    normalize_messages,
    normalize_text,
)
from app.providers.base import GenerationParams
from app.schemas.chat import ContextDocumentIn

PARAMS = GenerationParams(temperature=0.7, top_p=0.95, max_tokens=256)


def key(**overrides):
    values = dict(
        scope="user:u1",
        model="qwen2.5:0.5b",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        params=PARAMS,
    )
    values.update(overrides)
    return build_cache_key(**values)


def test_identical_requests_share_a_key():
    assert key().digest == key().digest


def test_whitespace_and_unicode_noise_do_not_change_the_key():
    noisy = key(messages=[{"role": "user", "content": "What  is\nthe\tcapital of France?  "}])
    assert noisy.digest == key().digest


def test_zero_width_characters_are_ignored():
    noisy = key(messages=[{"role": "user", "content": "What is the capi\u200btal of France?"}])
    assert noisy.digest == key().digest


def test_case_is_preserved_on_purpose():
    upper = key(messages=[{"role": "user", "content": "LIST the files"}])
    lower = key(messages=[{"role": "user", "content": "list the files"}])
    assert upper.digest != lower.digest


def test_model_changes_the_key():
    assert key(model="qwen2.5:0.5b").digest != key(model="llama3.2:1b").digest


def test_each_generation_parameter_changes_the_key():
    base = key().digest
    assert key(params=GenerationParams(temperature=0.2, top_p=0.95, max_tokens=256)).digest != base
    assert key(params=GenerationParams(temperature=0.7, top_p=0.5, max_tokens=256)).digest != base
    assert key(params=GenerationParams(temperature=0.7, top_p=0.95, max_tokens=128)).digest != base
    assert (
        key(params=GenerationParams(temperature=0.7, top_p=0.95, max_tokens=256, seed=7)).digest
        != base
    )


def test_float_noise_in_parameters_is_ignored():
    noisy = key(params=GenerationParams(temperature=0.70000000001, top_p=0.95, max_tokens=256))
    assert noisy.digest == key().digest


def test_user_scope_changes_the_key():
    assert key(scope="user:u1").digest != key(scope="user:u2").digest


def test_history_changes_the_key():
    with_history = key(
        messages=[
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And of Italy?"},
        ]
    )
    single = key(messages=[{"role": "user", "content": "And of Italy?"}])
    assert with_history.digest != single.digest


def test_system_instructions_change_the_key():
    with_system = key(
        messages=[
            {"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    assert with_system.digest != key().digest
    assert with_system.system_hash != key().system_hash


def test_documents_change_the_key_and_the_context_hash():
    document = ContextDocumentIn(id="d1", title="Policy", content="Refunds take 5 days.")
    other = ContextDocumentIn(id="d1", title="Policy", content="Refunds take 30 days.")
    first = key(documents=[document])
    second = key(documents=[other])
    assert first.digest != second.digest
    assert first.context_hash != second.context_hash


def test_document_order_matters():
    left = ContextDocumentIn(id="a", content="alpha")
    right = ContextDocumentIn(id="b", content="beta")
    assert key(documents=[left, right]).digest != key(documents=[right, left]).digest


def test_document_fingerprint_is_stable_and_readable():
    digest, entries = document_fingerprint(
        [ContextDocumentIn(id="d1", title=" Policy ", content=" Refunds   take 5 days. ")]
    )
    again, _ = document_fingerprint(
        [ContextDocumentIn(id="d1", title="Policy", content="Refunds take 5 days.")]
    )
    assert digest == again
    assert entries[0]["id"] == "d1"
    assert entries[0]["title"] == "Policy"
    assert len(entries[0]["digest"]) == 32


def test_key_records_the_parts_it_used():
    built = key(
        documents=[ContextDocumentIn(id="d1", content="alpha")],
        turn_depth=2,
        query_text="What is the capital of France?",
    )
    payload = built.to_dict()
    assert payload["scope"] == "user:u1"
    assert payload["turn_depth"] == 2
    assert payload["documents"][0]["id"] == "d1"
    assert payload["short"] == built.digest[:16]
    assert payload["version"] == "v1"


def test_empty_messages_are_dropped_before_hashing():
    padded = key(
        messages=[
            {"role": "user", "content": "  "},
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    assert padded.digest == key().digest


def test_normalize_helpers():
    assert normalize_text("  a \n b  ") == "a b"
    assert normalize_messages([{"role": "USER", "content": " hi "}]) == [
        {"role": "user", "content": "hi"}
    ]
