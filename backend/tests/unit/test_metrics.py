from app.observability.metrics import MetricsStore


def test_request_lifecycle_updates_counters():
    metrics = MetricsStore()
    metrics.request_started()
    assert metrics.snapshot()["active_requests"] == 1
    metrics.request_finished(
        provider="ollama",
        model="qwen2.5:0.5b",
        status="completed",
        simulated=False,
        latency_ms=120.0,
        ttft_ms=40.0,
        prompt_tokens=10,
        completion_tokens=20,
    )
    snapshot = metrics.snapshot()
    assert snapshot["active_requests"] == 0
    assert snapshot["requests_total"] == 1
    assert snapshot["requests_completed"] == 1
    assert snapshot["tokens_prompt_total"] == 10
    assert snapshot["tokens_completion_total"] == 20
    assert snapshot["avg_latency_ms"] == 120.0


def test_simulated_and_errors_are_counted_separately():
    metrics = MetricsStore()
    metrics.request_started()
    metrics.request_finished(
        provider="simulation",
        model="sim-small",
        status="error",
        simulated=True,
        latency_ms=5.0,
    )
    snapshot = metrics.snapshot()
    assert snapshot["requests_simulated"] == 1
    assert snapshot["requests_failed"] == 1
    assert snapshot["requests_completed"] == 0


def test_percentiles_and_prometheus_output():
    metrics = MetricsStore()
    for latency in (10, 20, 30, 40, 100):
        metrics.request_started()
        metrics.request_finished(
            provider="mock",
            model="m",
            status="completed",
            simulated=False,
            latency_ms=latency,
        )
    snapshot = metrics.snapshot()
    assert snapshot["p50_latency_ms"] == 30
    assert snapshot["p95_latency_ms"] == 100
    text = metrics.prometheus()
    assert 'inferscale_requests_total{provider="mock",model="m",status="completed",simulated="false"} 5' in text
    assert "inferscale_request_duration_seconds_count 5" in text
