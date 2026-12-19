"""The laboratory API: storage, replacement, scoping and the status vocabulary."""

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


def _token(client: TestClient, email: str = "lab@example.com") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "password123", "full_name": "Lab"},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _payload(external_id: str = "quantization-001") -> dict:
    return {
        "external_id": external_id,
        "experiment": "quantization",
        "title": "Quantization: Q4_K_M vs Q8_0 vs F16 on CPU",
        "question": "What does precision cost?",
        "backend": "llama.cpp llama-server (CPU, no GPU)",
        "status": "completed",
        "started_at": "2026-12-20T02:00:00+00:00",
        "finished_at": "2026-12-20T02:10:00+00:00",
        "config": {"ctx": 1024, "max_tokens": 32},
        "environment": {"cpu": "test", "gpu": None},
        "findings": ["Q4_K_M is the smallest file."],
        "notes": "measured on one core",
        "trials": [
            {
                "name": "Q4_K_M",
                "variant": "q4_k_m",
                "status": "measured",
                "metrics": {"file_bytes": 491_400_032, "ttft_ms_p50": 1241.95, "perplexity": 12.514},
                "config": {"ctx": 1024},
                "evidence": {"sample": "text"},
            },
            {
                "name": "F16",
                "variant": "fp16",
                "status": "unavailable",
                "status_reason": "did not fit in memory",
                "metrics": {},
                "config": {},
                "evidence": {},
            },
        ],
    }


def test_internals_catalogue_is_served(tmp_path):
    with build_client(tmp_path) as client:
        _assert_internals(client)


def _assert_internals(client):
    headers = _token(client)
    response = client.get("/api/v1/lab/internals", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["mechanisms"], "the catalogue must not be empty"
    statuses = {entry["status"] for entry in body["mechanisms"]}
    assert statuses <= {"implemented", "delegated", "documented", "not_supported"}
    assert body["counts"]["delegated"] >= 1
    # Every entry names the evidence behind its label.
    assert all(entry["evidence"] for entry in body["mechanisms"])


def test_create_lists_and_reads_back_a_measured_trial(tmp_path):
    with build_client(tmp_path) as client:
        _body_test_create_lists_and_reads_back_a_measured_trial(client)


def _body_test_create_lists_and_reads_back_a_measured_trial(client):
    headers = _token(client)
    created = client.post("/api/v1/lab/experiments", headers=headers, json=_payload())
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["trial_count"] == 2
    assert body["measured_count"] == 1
    assert body["trials"][0]["metrics"]["perplexity"] == 12.514
    # An unavailable trial keeps its reason instead of a number.
    assert body["trials"][1]["status"] == "unavailable"
    assert body["trials"][1]["status_reason"] == "did not fit in memory"
    assert body["trials"][1]["metrics"] == {}

    listed = client.get("/api/v1/lab/experiments", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    detail = client.get(f"/api/v1/lab/experiments/{body['id']}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["findings"] == ["Q4_K_M is the smallest file."]


def test_reposting_the_same_external_id_replaces_the_run(tmp_path):
    with build_client(tmp_path) as client:
        _body_test_reposting_the_same_external_id_replaces_the_run(client)


def _body_test_reposting_the_same_external_id_replaces_the_run(client):
    headers = _token(client)
    first = client.post("/api/v1/lab/experiments", headers=headers, json=_payload())
    assert first.status_code == 201
    second = client.post("/api/v1/lab/experiments", headers=headers, json=_payload())
    assert second.status_code == 200
    overview = client.get("/api/v1/lab/overview", headers=headers).json()
    assert len(overview["experiments"]) == 1
    assert overview["latest_by_key"]["quantization"] == second.json()["id"]


def test_another_user_cannot_read_the_experiment(tmp_path):
    with build_client(tmp_path) as client:
        _body_test_another_user_cannot_read_the_experiment(client)


def _body_test_another_user_cannot_read_the_experiment(client):
    owner = _token(client, "owner@example.com")
    created = client.post("/api/v1/lab/experiments", headers=owner, json=_payload()).json()
    other = _token(client, "other@example.com")
    assert client.get(f"/api/v1/lab/experiments/{created['id']}", headers=other).status_code == 404
    assert client.delete(f"/api/v1/lab/experiments/{created['id']}", headers=other).status_code == 404


def test_unknown_trial_status_is_rejected(tmp_path):
    with build_client(tmp_path) as client:
        _body_test_unknown_trial_status_is_rejected(client)


def _body_test_unknown_trial_status_is_rejected(client):
    headers = _token(client)
    payload = _payload()
    payload["trials"][0]["status"] = "looks-fine"
    response = client.post("/api/v1/lab/experiments", headers=headers, json=payload)
    assert response.status_code == 422


def test_delete_removes_the_experiment(tmp_path):
    with build_client(tmp_path) as client:
        _body_test_delete_removes_the_experiment(client)


def _body_test_delete_removes_the_experiment(client):
    headers = _token(client)
    created = client.post("/api/v1/lab/experiments", headers=headers, json=_payload()).json()
    assert client.delete(f"/api/v1/lab/experiments/{created['id']}", headers=headers).status_code == 204
    assert client.get(f"/api/v1/lab/experiments/{created['id']}", headers=headers).status_code == 404
