from __future__ import annotations

import json


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if name:
            events.append((name, data or {}))
    return events


def test_completion_returns_provider_metadata(client, auth_headers):
    response = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={
            "messages": [{"role": "user", "content": "hello there"}],
            "provider": "mock",
            "max_tokens": 50,
            "temperature": 0.2,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "mock"
    assert body["model"] == "mock-small"
    assert body["simulated"] is False
    assert body["content"].startswith("This is a mocked answer")
    assert body["usage"]["completion_tokens"] > 0
    assert body["usage"]["estimated"] is False
    assert body["latency_ms"] >= 0
    assert body["conversation_id"]
    assert response.headers["X-Request-ID"] == body["id"]


def test_simulation_responses_are_labelled_in_the_api(client, auth_headers):
    response = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "hi"}], "provider": "simulation"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["simulated"] is True
    assert body["provider"] == "simulation"
    assert body["content"].startswith("[Simulation Mode]")


def test_streaming_event_order_and_content(client, auth_headers):
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={
            "messages": [{"role": "user", "content": "stream please"}],
            "provider": "mock",
            "max_tokens": 40,
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        request_id = response.headers["X-Request-ID"]
        raw = "".join(response.iter_text())

    events = parse_sse(raw)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[-2:] == ["usage", "done"]
    assert "delta" in names
    meta = events[0][1]
    assert meta["request_id"] == request_id
    assert meta["provider"] == "mock"
    assert meta["simulated"] is False
    text = "".join(data["text"] for name, data in events if name == "delta")
    assert text == "This is a mocked answer for tests."
    usage = dict(events)["usage"]
    assert usage["usage"]["completion_tokens"] > 0
    assert usage["ttft_ms"] is not None


def test_streaming_requires_a_user_message(client, auth_headers):
    response = client.post(
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={"messages": [{"role": "system", "content": "no user"}], "provider": "mock"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unknown_provider_returns_404_before_streaming(client, auth_headers):
    response = client.post(
        "/api/v1/chat/stream",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "hi"}], "provider": "not-a-provider"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_oversized_prompt_is_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={
            "messages": [{"role": "user", "content": "word " * 5000}],
            "provider": "mock",
        },
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_requests_are_listed_and_scoped_to_the_user(client, auth_headers):
    first = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "one"}], "provider": "mock"},
    ).json()

    other = client.post(
        "/api/v1/auth/register",
        json={"email": "other@example.com", "password": "password123"},
    ).json()
    other_headers = {"Authorization": f"Bearer {other['access_token']}"}

    listing = client.get("/api/v1/requests", headers=auth_headers).json()
    assert listing["total"] >= 1
    assert any(item["id"] == first["id"] for item in listing["items"])

    other_listing = client.get("/api/v1/requests", headers=other_headers).json()
    assert all(item["id"] != first["id"] for item in other_listing["items"])

    assert client.get(f"/api/v1/requests/{first['id']}", headers=other_headers).status_code == 404
    assert (
        client.post(f"/api/v1/requests/{first['id']}/cancel", headers=other_headers).status_code
        == 404
    )


def test_cancelling_a_finished_request_is_a_conflict(client, auth_headers):
    created = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "done"}], "provider": "mock"},
    ).json()
    response = client.post(f"/api/v1/requests/{created['id']}/cancel", headers=auth_headers)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_conversation_history_is_persisted(client, auth_headers):
    first = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "first question"}], "provider": "mock"},
    ).json()
    conversation_id = first["conversation_id"]
    second = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={
            "messages": [{"role": "user", "content": "second question"}],
            "provider": "mock",
            "conversation_id": conversation_id,
        },
    ).json()
    assert second["conversation_id"] == conversation_id

    detail = client.get(f"/api/v1/conversations/{conversation_id}", headers=auth_headers).json()
    roles = [message["role"] for message in detail["messages"]]
    assert roles.count("user") == 2
    assert roles.count("assistant") == 2


def test_fallback_to_simulation_is_reported(client, auth_headers, app, monkeypatch):
    # Replace the mock provider with one that is down; the chain should fall
    # through to simulation and the response must say so.
    from tests.support import MockProvider

    container = app.state.container
    down = MockProvider(fail_before_output=True)
    container.providers._providers["mock"] = down  # noqa: SLF001 - test seam

    response = client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "hi"}], "provider": "mock"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "simulation"
    assert body["simulated"] is True
    assert body["fallback_from"] == "mock"
