"""Phase 6: the evaluation results API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings


def _result(config: str, item: str, *, correct: bool = True) -> dict:
    return {
        "config_key": config,
        "model": "Qwen2.5-0.5B-Instruct Q4_K_M",
        "quantization": "Q4_K_M",
        "item_id": item,
        "category": "factual",
        "difficulty": "easy",
        "prompt": "What is the capital of France?",
        "expected": "Paris",
        "answer": "Paris" if correct else "Lyon",
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "exact_match": correct,
        "json_valid": None,
        "grounded": None,
        "semantic_similarity": 0.99 if correct else 0.71,
        "checks": [{"name": "contains_all", "passed": correct, "detail": None}],
        "ttft_ms": 120.5,
        "latency_ms": 540.2,
        "completion_tokens": 3,
        "tokens_per_second": 5.5,
        "error": None,
    }


def _payload(external_id: str = "run-1", results: list[dict] | None = None) -> dict:
    return {
        "external_id": external_id,
        "label": "Quality v1 smoke",
        "suite": "quality_v1",
        "dataset_digest": "a" * 64,
        "status": "completed",
        "config": {"items": 2},
        "environment": {"cpu_model": "test"},
        "summary": {"comparison": [{"config_key": "q4_k_m", "accuracy": 0.5}]},
        "findings": ["half right"],
        "notes": "stored by a test",
        "results": results
        if results is not None
        else [_result("q4_k_m", "fact-01"), _result("q4_k_m", "fact-02", correct=False)],
    }


def test_ingest_and_read_back(client, auth_headers):
    created = client.post("/api/v1/evaluation/runs", json=_payload(), headers=auth_headers)
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["result_count"] == 2
    assert len(body["results"]) == 2
    assert body["summary"]["comparison"][0]["accuracy"] == 0.5

    listed = client.get("/api/v1/evaluation/runs", headers=auth_headers).json()
    assert listed["total"] == 1

    overview = client.get("/api/v1/evaluation/overview", headers=auth_headers).json()
    assert overview["latest_by_suite"]["quality_v1"]["id"] == body["id"]

    detail = client.get(f"/api/v1/evaluation/runs/{body['id']}", headers=auth_headers).json()
    assert detail["result_count"] == 2
    assert detail["findings"] == ["half right"]

    filtered = client.get(
        f"/api/v1/evaluation/runs/{body['id']}?config_key=missing", headers=auth_headers
    ).json()
    assert filtered["results"] == []


def test_duplicate_external_id_conflicts(client, auth_headers):
    assert (
        client.post("/api/v1/evaluation/runs", json=_payload(), headers=auth_headers).status_code
        == 201
    )
    duplicate = client.post("/api/v1/evaluation/runs", json=_payload(), headers=auth_headers)
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "conflict"


def test_csv_export_has_a_header_and_one_row_per_result(client, auth_headers):
    run_id = client.post(
        "/api/v1/evaluation/runs", json=_payload(), headers=auth_headers
    ).json()["id"]
    response = client.get(f"/api/v1/evaluation/runs/{run_id}/csv", headers=auth_headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0].startswith("config_key,model,quantization")
    assert len(lines) == 3


def test_runs_are_scoped_to_their_owner(client, auth_headers):
    run_id = client.post(
        "/api/v1/evaluation/runs", json=_payload(), headers=auth_headers
    ).json()["id"]
    other = client.post(
        "/api/v1/auth/register",
        json={"email": "eval-other@example.com", "password": "password123"},
    ).json()
    other_headers = {"Authorization": f"Bearer {other['access_token']}"}
    assert client.get(f"/api/v1/evaluation/runs/{run_id}", headers=other_headers).status_code == 404
    assert client.get("/api/v1/evaluation/runs", headers=other_headers).json()["total"] == 0
    assert (
        client.delete(f"/api/v1/evaluation/runs/{run_id}", headers=other_headers).status_code == 404
    )


def test_delete_removes_the_run(client, auth_headers):
    run_id = client.post(
        "/api/v1/evaluation/runs", json=_payload(), headers=auth_headers
    ).json()["id"]
    deleted = client.delete(f"/api/v1/evaluation/runs/{run_id}", headers=auth_headers)
    assert deleted.status_code == 200
    assert client.get(f"/api/v1/evaluation/runs/{run_id}", headers=auth_headers).status_code == 404


def test_ingest_requires_authentication(client):
    assert client.post("/api/v1/evaluation/runs", json=_payload()).status_code == 401


def test_ingest_is_bounded(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        eval_max_items=2,
        eval_max_configs=1,
    )
    with TestClient(create_app(settings)) as client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "bounded@example.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        too_many = _payload(
            "run-many",
            [_result("q4_k_m", f"fact-{index:02d}") for index in range(5)],
        )
        response = client.post("/api/v1/evaluation/runs", json=too_many, headers=headers)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "bad_request"

        too_many_configs = _payload(
            "run-configs",
            [_result("q4_k_m", "fact-01"), _result("q8_0", "fact-02")],
        )
        response = client.post("/api/v1/evaluation/runs", json=too_many_configs, headers=headers)
        assert response.status_code == 400

        fits = _payload("run-fits", [_result("q4_k_m", "fact-01")])
        assert client.post("/api/v1/evaluation/runs", json=fits, headers=headers).status_code == 201


def test_answer_length_is_bounded(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        eval_max_answer_chars=20,
    )
    with TestClient(create_app(settings)) as client:
        token = client.post(
            "/api/v1/auth/register",
            json={"email": "long@example.com", "password": "password123"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        result = _result("q4_k_m", "fact-01")
        result["answer"] = "x" * 40
        response = client.post(
            "/api/v1/evaluation/runs", json=_payload("run-long", [result]), headers=headers
        )
        assert response.status_code == 400
