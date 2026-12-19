"""Phase 6: the Prometheus exposition."""

from __future__ import annotations

from app.observability.metrics import MetricsStore, escape_label


def _finish(store: MetricsStore, **overrides) -> None:
    values = dict(
        provider="mock",
        model="mock-small",
        status="completed",
        simulated=False,
        latency_ms=1200.0,
        ttft_ms=200.0,
        prompt_tokens=10,
        completion_tokens=20,
    )
    values.update(overrides)
    store.request_finished(**values)


def test_core_families_are_present_on_a_fresh_process():
    text = MetricsStore().prometheus()
    for name in (
        "inferscale_requests_total",
        "inferscale_active_requests",
        "inferscale_queue_depth",
        "inferscale_tokens_total",
        "inferscale_errors_total",
        "inferscale_request_duration_seconds",
        "inferscale_ttft_seconds",
        "inferscale_tpot_seconds",
    ):
        assert f"# TYPE {name} " in text, name


def test_counters_and_labels_follow_completed_requests():
    store = MetricsStore()
    _finish(store)
    _finish(store, status="error", error_code="provider_error")
    text = store.prometheus()
    assert (
        'inferscale_requests_total{provider="mock",model="mock-small",status="completed",'
        'simulated="false"} 1'
    ) in text
    assert 'inferscale_request_errors_total{code="provider_error"} 1' in text
    assert "inferscale_errors_total 1" in text
    assert 'inferscale_model_tokens_total{model="mock-small",direction="completion"} 40' in text


def test_histogram_buckets_are_cumulative_and_include_inf():
    store = MetricsStore()
    _finish(store, latency_ms=100.0)
    _finish(store, latency_ms=3000.0)
    text = store.prometheus()
    assert 'inferscale_request_duration_seconds_bucket{le="0.1"} 1' in text
    assert 'inferscale_request_duration_seconds_bucket{le="5.0"} 2' in text
    assert 'inferscale_request_duration_seconds_bucket{le="+Inf"} 2' in text
    assert "inferscale_request_duration_seconds_count 2" in text


def test_tpot_is_computed_from_latency_ttft_and_tokens():
    store = MetricsStore()
    # 1.2 s total, 0.2 s to first token, 20 tokens -> 50 ms per token.
    _finish(store)
    text = store.prometheus()
    assert 'inferscale_tpot_seconds_bucket{le="0.05"} 1' in text
    assert "inferscale_tpot_seconds_count 1" in text


def test_routing_and_provider_health_gauges():
    store = MetricsStore()
    store.record_routing(tier="small", reason="simple")
    store.record_routing(tier="small", reason="simple")
    store.set_provider_health("mock", True)
    store.set_provider_health("ollama", False)
    store.set_queue_depth(3)
    text = store.prometheus()
    assert 'inferscale_routing_decisions_total{tier="small",reason="simple"} 2' in text
    assert 'inferscale_provider_health{provider="mock"} 1.0' in text
    assert 'inferscale_provider_health{provider="ollama"} 0.0' in text
    assert "inferscale_queue_depth 3" in text


def test_label_values_are_escaped():
    store = MetricsStore()
    _finish(store, model='weird"model\\name')
    text = store.prometheus()
    assert 'model="weird\\"model\\\\name"' in text
    assert escape_label('a"b') == 'a\\"b'


def test_snapshot_reports_new_fields():
    store = MetricsStore()
    _finish(store, status="error", error_code="timeout")
    store.record_cache_event("hit")
    snapshot = store.snapshot()
    assert snapshot["errors_by_code"] == {"timeout": 1}
    assert snapshot["cache_events"] == {"hit": 1}
    assert snapshot["queue_depth"] == 0
    assert snapshot["uptime_seconds"] >= 0
