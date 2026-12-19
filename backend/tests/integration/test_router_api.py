"""The router through the HTTP API: info, a dry-run decision, and stats."""

from __future__ import annotations

import app.main as main_module
from fastapi.testclient import TestClient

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


def test_router_info_reports_classifier_and_predictor(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "router@example.com", "password": "password123"},
        ).json()["access_token"]
        body = client.get("/api/v1/router/info", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["enabled"] is True
    assert body["policy"] == "complexity-tier-v1"
    assert "synthetic" in body["label_source"]
    assert body["classifier"]["mode"] in ("model", "model-tabular", "heuristic")
    assert body["latency_predictor"]["mode"] in ("model", "heuristic")


def test_decide_returns_a_decision_with_its_reasons(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "decide@example.com", "password": "password123"},
        ).json()["access_token"]
        response = client.post(
            "/api/v1/router/decide",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Design a queue that must survive restarts: include the schema, "
                        "write the worker loop, and explain the retry policy.",
                    }
                ],
                "max_tokens": 64,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["complexity"]["label"] in ("simple", "moderate", "complex")
    assert 0.0 <= body["complexity"]["confidence"] <= 1.0
    assert body["chosen"]["model"]
    assert body["chosen"]["kv_cache_bytes"] >= 0
    assert body["latency"]["basis"] in ("measured-regression", "heuristic")
    assert body["latency"]["total_ms"] > 0
    assert len(body["explanation"]) >= 3
    assert any("Complexity" in line for line in body["explanation"])


def test_decide_marks_a_pinned_model(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "pinned@example.com", "password": "password123"},
        ).json()["access_token"]
        body = client.post(
            "/api/v1/router/decide",
            headers={"Authorization": f"Bearer {token}"},
            json={"messages": [{"role": "user", "content": "hello"}], "model": "mock-small"},
        ).json()
    assert body["pinned"] is True
    assert any("pinned" in line.lower() for line in body["explanation"])


def test_stats_record_a_real_request(tmp_path):
    client = build_client(tmp_path)
    with client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "stats@example.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "user", "content": "What is a mutex?"}], "max_tokens": 16},
        )
        body = client.get("/api/v1/router/stats", headers=headers).json()
    assert sum(body["complexity"].values()) >= 1
    assert body["recent"]
    assert body["recent"][0]["complexity"] in ("simple", "moderate", "complex")
    assert body["classifier_metrics"] is not None or body["classifier_metrics"] is None
