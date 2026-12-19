"""Tests for the benchmark harness.

The SSE parser is tested against a real socket serving a real event stream,
because the thing most likely to break a benchmark is a client that measures
itself instead of the server.
"""

from __future__ import annotations

import asyncio
import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from benchmarks.client import GatewayClient
from benchmarks.config import ConfigError, load_config
from benchmarks.metrics import (
    RequestResult,
    Sample,
    percentile,
    skipped_level,
    summarize_level,
    write_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --- percentiles ---------------------------------------------------------
def test_percentile_matches_linear_interpolation():
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 50) == pytest.approx(25.0)
    assert percentile(values, 0) == pytest.approx(10.0)
    assert percentile(values, 100) == pytest.approx(40.0)
    assert percentile(values, 95) == pytest.approx(38.5)


def test_percentile_of_one_value_is_that_value():
    assert percentile([7.5], 99) == 7.5


def test_percentile_of_nothing_is_none_not_zero():
    assert percentile([], 95) is None


def test_percentile_rejects_out_of_range():
    with pytest.raises(ValueError):
        percentile([1.0], 101)


# --- request result ------------------------------------------------------
def test_tpot_excludes_the_first_token():
    result = RequestResult(
        index=0, prompt_index=0, status="ok", ttft_ms=100.0, e2e_ms=400.0, completion_tokens=3
    )
    assert result.tpot_ms == pytest.approx(150.0)


def test_tpot_is_none_for_a_single_token():
    result = RequestResult(
        index=0, prompt_index=0, status="ok", ttft_ms=100.0, e2e_ms=200.0, completion_tokens=1
    )
    assert result.tpot_ms is None


# --- level summary -------------------------------------------------------
def _ok(ttft: float, e2e: float, tokens: int = 5, cache_hit: bool = False) -> RequestResult:
    return RequestResult(
        index=0,
        prompt_index=0,
        status="ok",
        ttft_ms=ttft,
        e2e_ms=e2e,
        completion_tokens=tokens,
        cache_hit=cache_hit,
        cache_kind="exact" if cache_hit else None,
        queue_wait_ms=0.0,
    )


def test_summarize_level_computes_rates_from_measurements():
    results = [_ok(100, 1000, 10), _ok(200, 1200, 10), _ok(300, 1400, 10)]
    samples = [
        Sample(t=0.0, gateway_rss_mb=500.0, system_used_mb=900.0, active=1, queue_depth=0),
        Sample(t=1.0, gateway_rss_mb=520.0, system_used_mb=950.0, active=2, queue_depth=3),
    ]
    row = summarize_level(
        concurrency=3, results=results, wall_seconds=2.0, samples=samples, submitted_max=3
    )
    assert row["requests"] == 3
    assert row["successes"] == 3
    assert row["errors"] == 0
    assert row["rps"] == pytest.approx(1.5)
    assert row["output_tokens_total"] == 30
    assert row["tokens_per_second"] == pytest.approx(15.0)
    assert row["ttft_p50_ms"] == pytest.approx(200.0)
    assert row["active_max"] == 2
    assert row["queue_depth_mean"] == pytest.approx(1.5)
    assert row["memory_rss_peak_mb"] == pytest.approx(520.0)
    assert row["hit_rate"] == 0.0


def test_summarize_level_keeps_failures_and_their_codes():
    results = [_ok(100, 500), RequestResult(index=1, prompt_index=0, status="error", error_code="queue_timeout")]
    row = summarize_level(
        concurrency=2, results=results, wall_seconds=1.0, samples=[], submitted_max=2
    )
    assert row["successes"] == 1
    assert row["errors"] == 1
    assert row["error_breakdown"] == {"queue_timeout": 1}


def test_summarize_level_reports_no_percentiles_when_nothing_succeeded():
    results = [RequestResult(index=0, prompt_index=0, status="error", error_code="overloaded")]
    row = summarize_level(
        concurrency=5, results=results, wall_seconds=1.0, samples=[], submitted_max=5
    )
    assert row["ttft_p95_ms"] is None
    assert row["e2e_p50_ms"] is None
    assert row["rps"] == 0.0


def test_summarize_level_counts_cache_hits_and_misses():
    results = [_ok(10, 20, cache_hit=True), _ok(10, 20), _ok(10, 20)]
    row = summarize_level(
        concurrency=3, results=results, wall_seconds=1.0, samples=[], submitted_max=3
    )
    assert row["cache_hits"] == 1
    assert row["cache_misses"] == 2
    assert row["hit_rate"] == pytest.approx(0.3333)


def test_a_disabled_cache_is_not_counted_as_a_guard_bypass():
    disabled = RequestResult(
        index=0,
        prompt_index=0,
        status="ok",
        ttft_ms=10,
        e2e_ms=20,
        completion_tokens=4,
        cache_bypass_reason="cache_disabled",
    )
    guard = RequestResult(
        index=1,
        prompt_index=0,
        status="ok",
        ttft_ms=10,
        e2e_ms=20,
        completion_tokens=4,
        cache_bypass_reason="sensitive",
    )
    row = summarize_level(
        concurrency=2, results=[disabled, guard], wall_seconds=1.0, samples=[], submitted_max=2
    )
    assert row["cache_disabled"] == 1
    assert row["cache_bypasses"] == 1
    assert row["hit_rate"] == 0.0


def test_skipped_level_is_marked_not_faked():
    row = skipped_level(100, "box cannot hold 100 concurrent contexts")
    assert row["skipped"] is True
    assert row["skip_reason"].startswith("box cannot hold")
    assert row["rps"] is None


def test_csv_export_has_a_row_per_level(tmp_path):
    rows = [
        summarize_level(concurrency=1, results=[_ok(100, 200)], wall_seconds=1.0, samples=[], submitted_max=1),
        skipped_level(100, "not attempted"),
    ]
    path = tmp_path / "out.csv"
    write_csv(str(path), rows)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = list(csv.DictReader(handle))
    assert len(reader) == 2
    assert reader[0]["concurrency"] == "1"
    assert reader[1]["skipped"] == "True"


# --- config --------------------------------------------------------------
def test_the_shipped_config_loads():
    config = load_config(REPO_ROOT / "benchmarks" / "config" / "sweep.json")
    assert config.load.levels == [1, 5, 10, 25, 50, 100]
    # Derived from the config, not hard-coded: the sweep size is a setting.
    expected = max(
        config.load.min_requests_per_level,
        config.load.requests_per_level_multiplier * 100,
    )
    assert config.load.requests_for(100) == expected
    assert config.load.requests_for(1) == config.load.min_requests_per_level
    assert {scenario.name for scenario in config.scenarios} == {"cache_off", "cache_on"}
    assert config.total_requests() <= config.safety.max_total_requests


def test_unsorted_levels_are_refused(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "name": "bad",
                "prompts": ["a prompt"],
                "scenarios": [{"name": "one"}],
                "load": {"levels": [10, 1]},
            }
        )
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_empty_prompts_are_refused(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"name": "bad", "prompts": [], "scenarios": [{"name": "one"}]}))
    with pytest.raises(ConfigError):
        load_config(path)


def test_a_sweep_above_the_request_budget_is_refused(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "name": "bad",
                "prompts": ["a prompt"],
                "scenarios": [{"name": "one"}],
                "load": {"levels": [10], "requests_per_level": 50},
                "safety": {"max_total_requests": 10},
            }
        )
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_invalid_abort_threshold_is_refused(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "name": "bad",
                "prompts": ["a prompt"],
                "scenarios": [{"name": "one"}],
                "safety": {"abort_on_error_rate": 1.5},
            }
        )
    )
    with pytest.raises(ConfigError):
        load_config(path)


# --- SSE parsing against a real socket ----------------------------------
class _StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # noqa: D401 - silence test output
        return

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self._event("scheduled", {"request_id": "req_1", "queue_wait_ms": 12.5, "decision": "queue"})
        self._event(
            "meta",
            {
                "request_id": "req_1",
                "provider": "fake",
                "model": "fake-model",
                "simulated": False,
                "prompt_tokens_estimated": 11,
                "cache": {"hit": False, "kind": None, "bypass_reason": None},
            },
        )
        time.sleep(0.05)
        for index in range(3):
            self._event("delta", {"text": f"token{index}"})
            time.sleep(0.01)
        self._event(
            "usage",
            {
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "estimated": True},
                "cache": {"hit": True, "kind": "exact"},
            },
        )
        self._event("done", {"finish_reason": "stop"})

    def _event(self, name: str, payload: dict) -> None:
        self.wfile.write(f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode())
        self.wfile.flush()


@pytest.fixture
def fake_gateway():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_stream_chat_measures_ttft_and_reads_cache_state(fake_gateway):
    client = GatewayClient(fake_gateway, timeout_seconds=10)
    client.token = "test-token"
    try:
        outcome = asyncio.run(
            client.stream_chat(
                index=0,
                prompt_index=0,
                prompt="a prompt",
                max_tokens=8,
                temperature=0.0,
            )
        )
    finally:
        asyncio.run(client.aclose())
    result = outcome.result
    assert result.status == "ok"
    assert result.ttft_ms is not None and result.ttft_ms >= 40.0
    assert result.e2e_ms is not None and result.e2e_ms >= result.ttft_ms
    assert result.completion_tokens == 3
    assert result.cache_hit is True
    assert result.cache_kind == "exact"
    assert result.queue_wait_ms == 12.5
    assert result.prompt_tokens == 11
    assert result.model == "fake-model"


class _RejectingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        return

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        body = json.dumps({"error": {"code": "rate_limited", "message": "slow down"}}).encode()
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_stream_chat_turns_an_http_error_into_a_result():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RejectingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = GatewayClient(f"http://127.0.0.1:{server.server_address[1]}", timeout_seconds=10)
    client.token = "test-token"
    try:
        outcome = asyncio.run(
            client.stream_chat(
                index=0,
                prompt_index=0,
                prompt="a prompt",
                max_tokens=8,
                temperature=0.0,
            )
        )
    finally:
        asyncio.run(client.aclose())
        server.shutdown()
        server.server_close()
    assert outcome.result.status == "error"
    assert outcome.result.error_code == "rate_limited"
    assert outcome.result.e2e_ms is not None
