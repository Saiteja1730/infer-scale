"""The cache through the HTTP API: hits, guards, isolation and invalidation."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.providers.simulation import SimulationProvider
from tests.conftest import make_settings
from tests.support import MockProvider, ScriptedEmbedder

REPLY = "Paris is the capital of France."

# Hand-set vectors: the two questions are paraphrases at ~0.97 cosine, the
# unrelated one is orthogonal. Validation is tested separately; here the point
# is that the request path reaches it.
VECTORS = {
    "what is the capital of france?": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "what's the capital city of france?": [0.97, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "how do i bake sourdough bread?": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "how many days does a refund take for 5 items?": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "how many days does a refund take for 30 items?": [0.0, 0.0, 0.0, 0.99, 0.14, 0.0, 0.0, 0.0],
}


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        if name:
            events.append((name, data or {}))
    return events


@pytest.fixture
def provider() -> MockProvider:
    return MockProvider(reply=REPLY)


@pytest.fixture
def embedder() -> ScriptedEmbedder:
    return ScriptedEmbedder(VECTORS, dim=8)


@pytest.fixture
def cache_client(tmp_path, monkeypatch, provider, embedder):
    async def fake_embedder(**_kwargs):
        return embedder

    monkeypatch.setattr("app.main.build_embedder", fake_embedder)
    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [provider, SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        semantic_cache_threshold=0.9,
        semantic_cache_min_overlap=0.4,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def register(client: TestClient, email: str) -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "password123", "full_name": email.split("@")[0]},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
def alice(cache_client) -> dict[str, str]:
    return register(cache_client, "alice@example.com")


@pytest.fixture
def bob(cache_client) -> dict[str, str]:
    return register(cache_client, "bob@example.com")


def ask(client, headers, text: str, **overrides) -> dict:
    payload = {"messages": [{"role": "user", "content": text}], "provider": "mock"}
    payload.update(overrides)
    response = client.post("/api/v1/chat/completions", headers=headers, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


# --- exact cache -----------------------------------------------------------


def test_a_repeated_request_is_served_from_the_exact_cache(cache_client, alice, provider):
    first = ask(cache_client, alice, "What is the capital of France?")
    assert first["cache"]["hit"] is False
    assert first["cache"]["exact"] == "miss"
    assert provider.calls == 1

    second = ask(cache_client, alice, "What is the capital of France?")
    assert second["cache"]["hit"] is True
    assert second["cache"]["kind"] == "exact"
    assert second["content"] == first["content"]
    assert second["provider"] == "mock"
    assert second["cache"]["key"] == first["cache"]["key"]
    assert provider.calls == 1


def test_whitespace_differences_still_hit_the_exact_cache(cache_client, alice, provider):
    ask(cache_client, alice, "What is the capital of France?")
    hit = ask(cache_client, alice, "What  is the capital\nof France?")
    assert hit["cache"]["kind"] == "exact"
    assert provider.calls == 1


def test_changed_generation_parameters_are_a_different_request(cache_client, alice, provider):
    ask(cache_client, alice, "What is the capital of France?")
    ask(cache_client, alice, "What is the capital of France?", temperature=0.1)
    assert provider.calls == 2


def test_a_hit_reports_saved_tokens_and_spends_none(cache_client, alice):
    first = ask(cache_client, alice, "What is the capital of France?")
    second = ask(cache_client, alice, "What is the capital of France?")
    assert second["cache"]["saved_completion_tokens"] == first["usage"]["completion_tokens"]
    assert second["cache"]["saved_completion_tokens"] > 0

    rows = cache_client.get("/api/v1/requests?cache=hit", headers=alice).json()
    assert rows["total"] == 1
    row = rows["items"][0]
    assert row["cache_hit"] is True
    assert row["cache_kind"] == "exact"
    assert row["prompt_tokens"] == 0
    assert row["completion_tokens"] == 0
    assert row["saved_completion_tokens"] == first["usage"]["completion_tokens"]


# --- semantic cache --------------------------------------------------------


def test_a_paraphrase_is_served_from_the_semantic_cache(cache_client, alice, provider):
    first = ask(cache_client, alice, "What is the capital of France?")
    second = ask(cache_client, alice, "What's the capital city of France?")
    assert second["cache"]["hit"] is True
    assert second["cache"]["kind"] == "semantic"
    assert second["cache"]["similarity"] >= 0.9
    assert second["cache"]["validation"]["accepted"] is True
    assert second["content"] == first["content"]
    assert provider.calls == 1


def test_an_unrelated_question_is_not_a_semantic_hit(cache_client, alice, provider):
    ask(cache_client, alice, "What is the capital of France?")
    other = ask(cache_client, alice, "How do I bake sourdough bread?")
    assert other["cache"]["hit"] is False
    assert other["cache"]["semantic"] == "miss"
    assert provider.calls == 2


def test_a_near_identical_question_with_a_different_number_is_refused(cache_client, alice, provider):
    ask(cache_client, alice, "How many days does a refund take for 5 items?")
    second = ask(cache_client, alice, "How many days does a refund take for 30 items?")
    assert second["cache"]["hit"] is False
    assert provider.calls == 2

    assert second["cache"]["similarity"] >= 0.9
    stats = cache_client.get("/api/v1/cache/stats", headers=alice).json()
    assert stats["guard_rejections"] >= 1
    assert stats["guard_rejection_reasons"]["numeric_mismatch"] >= 1


# --- guards ----------------------------------------------------------------


def test_a_sensitive_request_never_touches_the_cache(cache_client, alice, provider):
    body = ask(cache_client, alice, "My password is hunter2, is it strong enough?")
    assert body["cache"]["hit"] is False
    assert body["cache"]["bypass_reason"] == "sensitive"
    assert body["cache"]["cacheable"] is False

    entries = cache_client.get("/api/v1/cache/entries", headers=alice).json()
    assert entries["total"] == 0


def test_a_time_sensitive_request_bypasses_the_cache(cache_client, alice):
    body = ask(cache_client, alice, "What is the latest price of bitcoin today?")
    assert body["cache"]["bypass_reason"] == "dynamic"


def test_the_client_can_opt_out_per_request(cache_client, alice, provider):
    ask(cache_client, alice, "What is the capital of France?", cache=False)
    second = ask(cache_client, alice, "What is the capital of France?", cache=False)
    assert second["cache"]["bypass_reason"] == "cache_disabled"
    assert provider.calls == 2


def test_a_simulated_answer_is_not_cached(cache_client, alice):
    first = ask(cache_client, alice, "What is the capital of France?", provider="simulation")
    second = ask(cache_client, alice, "What is the capital of France?", provider="simulation")
    assert first["simulated"] is True
    assert second["cache"]["hit"] is False
    stats = cache_client.get("/api/v1/cache/stats", headers=alice).json()
    assert stats["stores"]["exact"] == 0


# --- documents and multi-turn ---------------------------------------------


def test_documents_are_part_of_the_key(cache_client, alice, provider):
    document = {"id": "policy", "title": "Refunds", "content": "Refunds take 5 business days."}
    other = {"id": "policy", "title": "Refunds", "content": "Refunds take 30 business days."}
    question = "Summarise the refund policy for me"

    ask(cache_client, alice, question, context=[document])
    same = ask(cache_client, alice, question, context=[document])
    assert same["cache"]["kind"] == "exact"
    assert provider.calls == 1

    different = ask(cache_client, alice, question, context=[other])
    assert different["cache"]["hit"] is False
    assert provider.calls == 2


def test_a_request_with_documents_skips_the_semantic_cache(cache_client, alice):
    document = {"id": "policy", "title": "Refunds", "content": "Refunds take 5 business days."}
    ask(cache_client, alice, "What is the capital of France?", context=[document])
    body = ask(cache_client, alice, "What is the capital of France?", context=[document])
    assert body["cache"]["semantic"] == "skipped"
    assert body["cache"]["semantic_reason"] == "personalized_documents"


def test_multi_turn_history_is_part_of_the_key_and_skips_semantic(cache_client, alice, provider):
    first = ask(cache_client, alice, "What is the capital of France?")
    conversation_id = first["conversation_id"]

    follow_up = ask(
        cache_client,
        alice,
        "And of Italy?",
        conversation_id=conversation_id,
        messages=[
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": REPLY},
            {"role": "user", "content": "And of Italy?"},
        ],
    )
    assert follow_up["cache"]["hit"] is False
    assert follow_up["cache"]["semantic_reason"] == "multi_turn"
    assert provider.calls == 2

    # The same full history is a repeat request, so the exact cache serves it.
    repeated = ask(
        cache_client,
        alice,
        "And of Italy?",
        conversation_id=conversation_id,
        messages=[
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": REPLY},
            {"role": "user", "content": "And of Italy?"},
        ],
    )
    assert repeated["cache"]["kind"] == "exact"
    assert provider.calls == 2


def test_a_cache_hit_still_persists_the_conversation(cache_client, alice):
    first = ask(cache_client, alice, "What is the capital of France?")
    second = ask(
        cache_client,
        alice,
        "What is the capital of France?",
        conversation_id=first["conversation_id"],
    )
    assert second["cache"]["hit"] is True

    conversation = cache_client.get(
        f"/api/v1/conversations/{first['conversation_id']}", headers=alice
    ).json()
    roles = [message["role"] for message in conversation["messages"]]
    assert roles.count("assistant") == 2
    assert conversation["messages"][-1]["content"] == REPLY


# --- isolation -------------------------------------------------------------


def test_one_users_answer_is_never_served_to_another(cache_client, alice, bob, provider):
    ask(cache_client, alice, "What is the capital of France?")
    other = ask(cache_client, bob, "What is the capital of France?")
    assert other["cache"]["hit"] is False
    assert provider.calls == 2


def test_entries_are_scoped_to_their_owner(cache_client, alice, bob):
    ask(cache_client, alice, "What is the capital of France?")
    ask(cache_client, bob, "How do I bake sourdough bread?")

    mine = cache_client.get("/api/v1/cache/entries", headers=alice).json()
    theirs = cache_client.get("/api/v1/cache/entries", headers=bob).json()
    assert mine["total"] == 1
    assert theirs["total"] == 1
    assert mine["items"][0]["query"] == "What is the capital of France?"
    assert theirs["items"][0]["query"] == "How do I bake sourdough bread?"


# --- invalidation ----------------------------------------------------------


def test_invalidating_everything_makes_the_next_request_a_miss(cache_client, alice, provider):
    ask(cache_client, alice, "What is the capital of France?")
    assert ask(cache_client, alice, "What is the capital of France?")["cache"]["hit"] is True

    response = cache_client.post(
        "/api/v1/cache/invalidate", headers=alice, json={"scope": "all"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["entries_invalidated"] >= 2  # the exact entry and the semantic point

    again = ask(cache_client, alice, "What is the capital of France?")
    assert again["cache"]["hit"] is False
    assert provider.calls == 2


def test_a_single_key_can_be_invalidated(cache_client, alice, provider):
    first = ask(cache_client, alice, "What is the capital of France?")
    key = first["cache"]["key"]
    response = cache_client.post(
        "/api/v1/cache/invalidate", headers=alice, json={"scope": "key", "key": key}
    )
    assert response.status_code == 200
    assert response.json()["exact_deleted"] == 1
    assert ask(cache_client, alice, "What is the capital of France?")["cache"]["hit"] is False
    assert provider.calls == 2


def test_a_conversation_can_be_invalidated(cache_client, alice, provider):
    first = ask(cache_client, alice, "What is the capital of France?")
    conversation_id = first["conversation_id"]
    response = cache_client.post(
        "/api/v1/cache/invalidate",
        headers=alice,
        json={"scope": "conversation", "conversation_id": conversation_id},
    )
    assert response.status_code == 200
    assert response.json()["entries_invalidated"] >= 1
    assert ask(cache_client, alice, "What is the capital of France?")["cache"]["hit"] is False


def test_invalidating_someone_elses_conversation_is_not_found(cache_client, alice, bob):
    first = ask(cache_client, bob, "What is the capital of France?")
    response = cache_client.post(
        "/api/v1/cache/invalidate",
        headers=alice,
        json={"scope": "conversation", "conversation_id": first["conversation_id"]},
    )
    assert response.status_code == 404


def test_invalidation_validates_its_target(cache_client, alice):
    response = cache_client.post(
        "/api/v1/cache/invalidate", headers=alice, json={"scope": "key"}
    )
    assert response.status_code == 422


# --- streaming -------------------------------------------------------------


def test_a_streamed_request_is_served_from_the_cache_as_events(cache_client, alice, provider):
    warm = ask(cache_client, alice, "What is the capital of France?")
    assert warm["cache"]["hit"] is False

    with cache_client.stream(
        "POST",
        "/api/v1/chat/stream",
        headers=alice,
        json={
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "provider": "mock",
        },
    ) as response:
        assert response.status_code == 200
        raw = "".join(response.iter_text())

    events = parse_sse(raw)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "delta" in names
    meta = events[0][1]
    assert meta["cache"]["hit"] is True
    assert meta["cache"]["kind"] == "exact"
    assert meta["cached"] is True
    text = "".join(data["text"] for name, data in events if name == "delta")
    assert text == REPLY
    assert dict(events)["done"]["cache"]["hit"] is True
    assert provider.calls == 1


def test_streaming_events_explain_a_miss(cache_client, alice):
    with cache_client.stream(
        "POST",
        "/api/v1/chat/stream",
        headers=alice,
        json={
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "provider": "mock",
        },
    ) as response:
        raw = "".join(response.iter_text())
    meta = parse_sse(raw)[0][1]
    assert meta["cache"]["hit"] is False
    assert meta["cache"]["exact"] == "miss"


# --- reporting -------------------------------------------------------------


def test_stats_count_hits_misses_and_bypasses(cache_client, alice):
    ask(cache_client, alice, "What is the capital of France?")
    ask(cache_client, alice, "What is the capital of France?")
    ask(cache_client, alice, "My password is hunter2")

    stats = cache_client.get("/api/v1/cache/stats", headers=alice).json()
    assert stats["exact_hits"] == 1
    assert stats["misses"] == 1
    assert stats["bypasses"] == 1
    assert stats["bypass_reasons"] == {"sensitive": 1}
    assert stats["hit_rate"] == 0.5
    assert stats["status"]["exact"]["backend"] == "memory"
    assert stats["status"]["semantic"]["backend"] == "memory"
    assert stats["status"]["embedder"]["backend"] == "scripted"


def test_config_endpoint_reports_the_effective_settings(cache_client, alice):
    body = cache_client.get("/api/v1/cache/config", headers=alice).json()
    assert body["enabled"] is True
    assert body["key_version"] == "v1"
    assert body["semantic"]["threshold"] == 0.9
    assert body["exact"]["ttl_seconds"] > 0
    assert body["semantic"]["store"]["backend"] == "memory"


def test_bypass_reason_is_recorded_on_the_request_row(cache_client, alice):
    ask(cache_client, alice, "My password is hunter2")
    rows = cache_client.get("/api/v1/requests?cache=bypass", headers=alice).json()
    assert rows["total"] == 1
    assert rows["items"][0]["cache_bypass_reason"] == "sensitive"
    assert rows["items"][0]["cache_hit"] is False


def test_prometheus_exposes_cache_counters(cache_client, alice):
    ask(cache_client, alice, "What is the capital of France?")
    ask(cache_client, alice, "What is the capital of France?")
    text = cache_client.get("/metrics").text
    assert 'inferscale_cache_hits_total{kind="exact"} 1' in text
    assert "inferscale_cache_misses_total 1" in text
