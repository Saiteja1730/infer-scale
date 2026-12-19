def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_reports_checks(client):
    response = client.get("/ready")
    assert response.status_code == 200
    checks = response.json()["checks"]
    assert checks["database"] == "ok"
    assert isinstance(checks["providers"], list)


def test_metrics_summary_shape(client, auth_headers):
    client.post(
        "/api/v1/chat/completions",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "count me"}], "provider": "mock"},
    )
    body = client.get("/api/v1/metrics", headers=auth_headers).json()
    assert body["requests_total"] >= 1
    assert body["cache"]["enabled"] is True
    assert body["cache"]["exact_hits"] >= 0
    assert body["scheduler"]["queue_depth"] == 0
    assert body["active"] == []


def test_prometheus_endpoint_is_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "inferscale_requests_total" in response.text
    assert "inferscale_cache_hits_total" in response.text


def test_cache_stats_report_the_live_backends(client, auth_headers):
    body = client.get("/api/v1/cache/stats", headers=auth_headers).json()
    assert body["enabled"] is True
    status = body["status"]
    assert status["exact"]["backend"] == "memory"
    assert status["semantic"]["backend"] == "memory"
    assert status["embedder"]["backend"] == "hashing"
    for field in ("exact_hits", "semantic_hits", "misses", "hit_rate", "bypasses"):
        assert field in body


def test_models_and_providers_endpoints(client, auth_headers):
    models = client.get("/api/v1/models", headers=auth_headers).json()
    assert {model["id"] for model in models} >= {"mock-small", "sim-small"}

    providers = client.get("/api/v1/providers", headers=auth_headers).json()
    names = {provider["name"] for provider in providers}
    assert {"mock", "simulation"} <= names
    simulated = next(p for p in providers if p["name"] == "simulation")
    assert simulated["simulated"] is True
    assert simulated["health"]["status"] == "healthy"


def test_openapi_documents_the_streaming_endpoint(client):
    schema = client.get("/openapi.json").json()
    assert "/api/v1/chat/stream" in schema["paths"]
    assert "/api/v1/chat/completions" in schema["paths"]
