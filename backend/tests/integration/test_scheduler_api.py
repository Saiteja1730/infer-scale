"""The scheduler through the HTTP API."""

from __future__ import annotations

from fastapi.testclient import TestClient

import app.main as main_module
from app.main import create_app
from app.providers.simulation import SimulationProvider
from tests.conftest import make_settings
from tests.support import MockProvider


def build_client(tmp_path, **overrides) -> TestClient:
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        **overrides,
    )
    previous = main_module.build_providers
    main_module.build_providers = lambda _settings: [
        MockProvider(models=["mock-small"]),
        SimulationProvider(token_delay_seconds=0.0),
    ]
    try:
        app = create_app(settings)
    finally:
        main_module.build_providers = previous
    return TestClient(app)


def test_scheduler_state_is_reported(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "sched@example.com", "password": "password123"},
        ).json()["access_token"]
        body = client.get("/api/v1/scheduler", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["enabled"] is True
    assert body["active_count"] == 0
    assert body["queue_depth"] == 0
    assert body["limits"]["max_concurrency"] >= 1
    assert body["limits"]["max_queue"] >= 0
    assert "counters" in body


def test_a_request_is_admitted_and_counted(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "admit@example.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        response = client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 8},
        )
        assert response.status_code == 200, response.text
        body = client.get("/api/v1/scheduler", headers=headers).json()
    assert body["counters"]["admitted"] >= 1
    assert body["counters"]["completed"] >= 1
    assert body["active_count"] == 0


def test_scheduler_can_be_disabled(tmp_path):
    client = build_client(tmp_path, scheduler_enabled=False)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "off@example.com", "password": "password123"},
        ).json()["access_token"]
        body = client.get("/api/v1/scheduler", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["enabled"] is False


def test_routing_can_be_disabled(tmp_path):
    client = build_client(tmp_path, routing_enabled=False)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "noroute@example.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        response = client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
        )
        info = client.get("/api/v1/router/info", headers=headers).json()
    assert response.status_code == 200
    assert info["enabled"] is False
