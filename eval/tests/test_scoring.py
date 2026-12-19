"""Tests for the evaluation harness: scoring rules, dataset shape and report."""

from __future__ import annotations

import json

import pytest

from eval import harness
from eval.report import render_report
from eval.scoring import (
    attach_similarity,
    cosine_similarity,
    extract_last_number,
    normalize_text,
    parse_json_answer,
    score_item,
    validate_json_schema,
)


# --- text helpers -----------------------------------------------------


def test_normalize_text_folds_case_and_whitespace():
    assert normalize_text("  Paris.  ") == "paris"
    assert normalize_text("New\n\tYork") == "new york"
    assert normalize_text("") == ""


def test_extract_last_number_uses_the_final_answer():
    assert extract_last_number("3 + 4 = 7") == 7.0
    assert extract_last_number("the ball costs 0.05") == 0.05
    assert extract_last_number("no numbers here") is None
    assert extract_last_number("temperature -5 degrees") == -5.0


# --- JSON schema ------------------------------------------------------


def test_json_schema_accepts_and_rejects():
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }
    assert validate_json_schema({"name": "Ada", "age": 36}, schema) == []
    assert validate_json_schema({"name": "Ada"}, schema)
    assert validate_json_schema({"name": "Ada", "age": "36"}, schema)
    assert validate_json_schema({"name": "Ada", "age": True}, schema)


def test_json_schema_array_bounds():
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}
    assert validate_json_schema([1, 2], schema) == []
    assert validate_json_schema([1], schema)
    assert validate_json_schema([1, 2, 3, 4], schema)
    assert validate_json_schema([1, "2"], schema)


def test_parse_json_answer_tolerates_fences_and_preamble():
    assert parse_json_answer('{"a": 1}') == ({"a": 1}, None)
    assert parse_json_answer('```json\n{"a": 1}\n```') == ({"a": 1}, None)
    value, error = parse_json_answer('Here you go: {"a": 1} - enjoy')
    assert value == {"a": 1}
    assert error is None


def test_parse_json_answer_reports_failure():
    value, error = parse_json_answer("not json at all")
    assert value is None
    assert "no JSON" in error
    value, error = parse_json_answer("")
    assert value is None
    assert error == "empty answer"


# --- checks -----------------------------------------------------------


def test_contains_and_regex_checks():
    item = {
        "id": "x",
        "category": "factual",
        "checks": [
            {"type": "contains_all", "values": ["paris"]},
            {"type": "regex_none", "patterns": ["\\bno\\b"]},
        ],
    }
    assert score_item(item, "Paris.").correct is True
    assert score_item(item, "Lyon").correct is False
    assert score_item(item, "Paris, no doubt").correct is False


def test_numeric_check_uses_tolerance():
    item = {"id": "x", "category": "math", "checks": [{"type": "numeric", "value": 0.05, "tolerance": 0.001}]}
    assert score_item(item, "0.05").correct is True
    assert score_item(item, "0.5").correct is False
    assert score_item(item, "about five cents").correct is False


def test_grounded_check_requires_the_fact_and_rejects_the_distractor():
    item = {
        "id": "g",
        "category": "grounded",
        "checks": [{"type": "grounded", "must_include": ["320"], "must_exclude": ["480"]}],
    }
    assert score_item(item, "It is 320 kilometres long.").correct is True
    assert score_item(item, "It is 480 kilometres long.").correct is False
    assert score_item(item, "It is long.").correct is False


def test_json_item_reports_validity_and_partial_score():
    item = {
        "id": "j",
        "category": "json",
        "checks": [
            {
                "type": "json_schema",
                "schema": {"type": "object", "required": ["count"]},
            },
            {"type": "json_value", "path": "count", "equals": 5},
        ],
    }
    good = score_item(item, '{"count": 5}')
    assert good.correct is True
    assert good.json_valid is True
    assert good.score == 1.0

    partial = score_item(item, '{"count": 4}')
    assert partial.correct is False
    assert partial.json_valid is True
    assert partial.score == 0.5

    broken = score_item(item, "count is five")
    assert broken.json_valid is False
    assert broken.score == 0.0


def test_empty_answer_is_incorrect_not_missing():
    item = {"id": "x", "category": "factual", "checks": [{"type": "contains_all", "values": ["x"]}]}
    score = score_item(item, "")
    assert score.correct is False
    assert score.score == 0.0
    assert "empty answer" in score.notes


def test_similarity_is_attached_but_never_decides_correctness():
    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            # "thirty days" and "14 days" are deliberately made near-identical,
            # which is exactly the failure mode the report warns about.
            return [[1.0, 0.0], [0.99, 0.01]]

    item = {
        "id": "g",
        "category": "grounded",
        "expected": "14 days",
        "reference": "The refund window is 14 days.",
        "checks": [{"type": "contains_all", "values": ["14"]}],
    }
    score = score_item(item, "The refund window is 30 days.")
    attach_similarity([score], {"g": item}, {"g": "The refund window is 30 days."}, FakeEmbedder())
    assert score.semantic_similarity == pytest.approx(1.0, abs=0.001)
    assert score.correct is False


def test_cosine_similarity_handles_degenerate_input():
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


# --- dataset ----------------------------------------------------------


def test_dataset_is_well_formed():
    items = harness.load_dataset()
    assert len(items) == 48
    ids = [item["id"] for item in items]
    assert len(set(ids)) == len(ids)
    categories = {item["category"] for item in items}
    assert categories == set(harness.CATEGORIES)
    for item in items:
        assert item["checks"], item["id"]
        assert item.get("expected"), item["id"]
        assert item.get("reference"), item["id"]
        assert item["max_tokens"] > 0
        # A grounded item must carry its context inside the prompt.
        if item["category"] == "grounded":
            assert "Context:" in item["prompt"]


def test_dataset_digest_is_stable():
    assert harness.dataset_digest() == harness.dataset_digest()


# --- harness plumbing -------------------------------------------------


def test_configs_by_key_rejects_unknown():
    with pytest.raises(SystemExit):
        harness.configs_by_key(["nope"])


def test_environment_reports_the_machine():
    environment = harness.environment()
    assert environment["backend"].startswith("llama.cpp")
    assert environment["cpu_count"]
    assert "gpu" in environment


def test_build_run_payload_carries_results_and_findings():
    items = harness.load_dataset()[:2]
    scored = [
        {
            "config_key": "q4_k_m",
            "model": "test model",
            "quantization": "Q4_K_M",
            "model_size_bytes": 1_000,
            "peak_rss_mb": 500.0,
            "load_seconds": 1.0,
            "overall": {
                "items": 2,
                "correct": 1,
                "accuracy": 0.5,
                "mean_partial_score": 0.5,
                "exact_match_rate": 0.5,
                "json_valid_rate": None,
                "grounded_rate": None,
                "mean_semantic_similarity": 0.8,
            },
            "by_category": {"factual": {"items": 2, "correct": 1, "accuracy": 0.5}},
            "latency": {
                "ttft_p50_ms": 100.0,
                "ttft_p95_ms": 120.0,
                "latency_p50_ms": 500.0,
                "latency_p95_ms": 600.0,
                "tokens_per_second_mean": 6.0,
                "completion_tokens_total": 6,
                "items_with_latency": 2,
            },
            "failures": [{"item_id": "fact-02", "category": "factual", "checks": []}],
            "answers": {"fact-01": "Paris", "fact-02": "Osaka"},
            "scores": [
                {
                    "item_id": "fact-01",
                    "category": "factual",
                    "correct": True,
                    "score": 1.0,
                    "checks": [{"name": "contains_all", "passed": True, "detail": None}],
                    "exact_match": True,
                    "json_valid": None,
                    "grounded": None,
                    "semantic_similarity": 0.95,
                    "notes": [],
                },
                {
                    "item_id": "fact-02",
                    "category": "factual",
                    "correct": False,
                    "score": 0.0,
                    "checks": [{"name": "contains_all", "passed": False, "detail": "missing"}],
                    "exact_match": False,
                    "json_valid": None,
                    "grounded": None,
                    "semantic_similarity": 0.65,
                    "notes": [],
                },
            ],
        }
    ]
    payload = harness.build_run_payload(
        scored, items, harness.GenerationSettings(), label="test", external_id="test-run"
    )
    assert payload["external_id"] == "test-run"
    assert len(payload["results"]) == 2
    assert payload["results"][0]["answer"] == "Paris"
    assert payload["summary"]["comparison"][0]["seconds_per_correct_answer"] == 1.0
    assert payload["environment"]["backend"].startswith("llama.cpp")
    assert payload["notes"]


def test_report_renders_tables_and_the_similarity_warning(tmp_path):
    items = harness.load_dataset()[:1]
    scored = [
        {
            "config_key": "q4_k_m",
            "model": "test",
            "quantization": "Q4_K_M",
            "model_size_bytes": 1_000_000,
            "peak_rss_mb": 500.0,
            "overall": {"items": 1, "correct": 1, "accuracy": 1.0, "mean_semantic_similarity": 0.9},
            "by_category": {"factual": {"items": 1, "correct": 1, "accuracy": 1.0}},
            "latency": {
                "ttft_p50_ms": 100.0,
                "latency_p50_ms": 500.0,
                "tokens_per_second_mean": 6.0,
            },
            "answers": {"fact-01": "Paris"},
            "scores": [
                {
                    "item_id": "fact-01",
                    "category": "factual",
                    "correct": True,
                    "score": 1.0,
                    "checks": [{"name": "contains_all", "passed": True, "detail": None}],
                    "exact_match": True,
                    "json_valid": None,
                    "grounded": None,
                    "semantic_similarity": 0.9,
                    "notes": [],
                }
            ],
        }
    ]
    payload = harness.build_run_payload(
        scored, items, harness.GenerationSettings(), label="t", external_id="t"
    )
    path = render_report(payload, tmp_path / "evaluation.md")
    text = path.read_text()
    assert "# Response quality evaluation" in text
    assert "| q4_k_m | Q4_K_M | 100.0% |" in text
    assert "Semantic similarity is not correctness" in text
    assert "seconds per correct answer" in text
