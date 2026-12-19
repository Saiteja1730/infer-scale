"""The benchmark results API: storage, scoping, comparison and export."""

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


def _token(client: TestClient, email: str = "bench@example.com") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "password123", "full_name": "Bench"},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _run_payload(external_id: str = "sweep-cache_off-001", scenario: str = "cache_off") -> dict:
    return {
        "external_id": external_id,
        "label": "cpu baseline / cache off",
        "scenario": scenario,
        "harness": "python-async",
        "status": "completed",
        "started_at": "2026-12-20T02:00:00+00:00",
        "finished_at": "2026-12-20T02:20:00+00:00",
        "config": {"load": {"levels": [1, 5]}, "max_tokens": 48},
        "environment": {
            "hardware": {"cpu": {"model": "Xeon", "logical_cores": 1}, "gpu": None},
            "model": {"id": "qwen2.5-0.5b-instruct-q4_k_m", "quantization": "Q4_K_M"},
        },
        "summary": {"peak_rps": 0.42, "notes": []},
        "notes": "measured on one vCPU",
        "measurements": [
            {
                "concurrency": 5,
                "requests": 10,
                "successes": 9,
                "errors": 1,
                "error_breakdown": {"queue_timeout": 1},
                "wall_seconds": 20.0,
                "rps": 0.45,
                "output_tokens_total": 180,
                "tokens_per_second": 9.0,
                "ttft_p50_ms": 900.0,
                "ttft_p95_ms": 1200.0,
                "ttft_p99_ms": 1300.0,
                "tpot_p50_ms": 50.0,
                "e2e_p50_ms": 2400.0,
                "e2e_p95_ms": 3000.0,
                "e2e_p99_ms": 3200.0,
                "queue_wait_p50_ms": 0.0,
                "queue_wait_p95_ms": 400.0,
                "active_max": 1,
                "active_mean": 0.9,
                "submitted_max": 5,
                "queue_depth_mean": 3.5,
                "cache_hits": 0,
                "cache_misses": 9,
                "cache_bypasses": 0,
                "hit_rate": 0.0,
                "memory_rss_peak_mb": 610.0,
                "memory_used_peak_mb": 1500.0,
            },
            {
                "concurrency": 1,
                "requests": 4,
                "successes": 4,
                "errors": 0,
                "wall_seconds": 10.0,
                "rps": 0.4,
                "output_tokens_total": 80,
                "tokens_per_second": 8.0,
                "ttft_p50_ms": 800.0,
                "ttft_p95_ms": 850.0,
                "ttft_p99_ms": 860.0,
                "e2e_p50_ms": 2000.0,
                "e2e_p95_ms": 2100.0,
                "e2e_p99_ms": 2150.0,
                "active_max": 1,
                "active_mean": 1.0,
                "submitted_max": 1,
                "cache_hits": 0,
                "cache_misses": 4,
                "hit_rate": 0.0,
            },
            {
                "concurrency": 100,
                "requests": 0,
                "skipped": True,
                "skip_reason": "not attempted: error rate limit hit",
            },
        ],
    }


def test_a_run_is_stored_with_its_measurements_in_order(tmp_path):
    client = build_client(tmp_path)
    with client:
        headers = _token(client)
        response = client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=headers)
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["external_id"] == "sweep-cache_off-001"
        assert body["scenario"] == "cache_off"
        assert [row["concurrency"] for row in body["measurements"]] == [1, 5, 100]
        skipped = body["measurements"][2]
        assert skipped["skipped"] is True
        assert skipped["rps"] is None
        assert body["environment"]["model"]["quantization"] == "Q4_K_M"


def test_a_duplicate_external_id_is_a_conflict(tmp_path):
    client = build_client(tmp_path)
    with client:
        headers = _token(client)
        assert client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=headers).status_code == 201
        again = client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=headers)
        assert again.status_code == 409
        assert again.json()["error"]["details"]["external_id"] == "sweep-cache_off-001"


def test_overview_keeps_the_latest_run_per_scenario(tmp_path):
    client = build_client(tmp_path)
    with client:
        headers = _token(client)
        client.post("/api/v1/benchmarks/runs", json=_run_payload("off-1", "cache_off"), headers=headers)
        client.post("/api/v1/benchmarks/runs", json=_run_payload("on-1", "cache_on"), headers=headers)
        latest = client.post(
            "/api/v1/benchmarks/runs", json=_run_payload("off-2", "cache_off"), headers=headers
        ).json()
        overview = client.get("/api/v1/benchmarks/overview", headers=headers).json()
    assert overview["latest_by_scenario"]["cache_off"] == latest["id"]
    assert set(overview["scenarios"]) == {"cache_off", "cache_on"}
    assert len(overview["runs"]) == 3
    assert all(run["measurement_count"] == 3 for run in overview["runs"])


def test_another_users_run_is_not_visible(tmp_path):
    client = build_client(tmp_path)
    with client:
        owner = _token(client, "owner@example.com")
        run_id = client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=owner).json()["id"]
        other = _token(client, "other@example.com")
        assert client.get(f"/api/v1/benchmarks/runs/{run_id}", headers=other).status_code == 404
        assert client.get("/api/v1/benchmarks/runs", headers=other).json()["total"] == 0
        assert client.get("/api/v1/benchmarks/overview", headers=other).json()["runs"] == []


def test_csv_export_matches_the_stored_levels(tmp_path):
    client = build_client(tmp_path)
    with client:
        headers = _token(client)
        run_id = client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=headers).json()["id"]
        response = client.get(f"/api/v1/benchmarks/runs/{run_id}/csv", headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = [line for line in response.text.strip().splitlines() if line]
    assert lines[0].startswith("concurrency,phase,requests")
    assert len(lines) == 4  # header + three levels


def test_delete_removes_the_run_and_its_levels(tmp_path):
    client = build_client(tmp_path)
    with client:
        headers = _token(client)
        run_id = client.post("/api/v1/benchmarks/runs", json=_run_payload(), headers=headers).json()["id"]
        assert client.delete(f"/api/v1/benchmarks/runs/{run_id}", headers=headers).status_code == 204
        assert client.get(f"/api/v1/benchmarks/runs/{run_id}", headers=headers).status_code == 404
        assert client.get("/api/v1/benchmarks/runs", headers=headers).json()["total"] == 0


def test_ingest_requires_authentication(tmp_path):
    client = build_client(tmp_path)
    with client:
        assert client.post("/api/v1/benchmarks/runs", json=_run_payload()).status_code == 401
