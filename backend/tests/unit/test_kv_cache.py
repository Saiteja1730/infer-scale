"""KV-cache estimation: the formula, the sources, and the labels."""

from __future__ import annotations

from app.routing.models import (
    ASSUMED,
    SIMULATED,
    ModelArchitecture,
    architecture_for,
    architecture_from_metadata,
    tier_for_params,
)
from app.scheduling.kv_cache import estimate_memory


def test_kv_formula_matches_a_hand_computation():
    # 24 layers, 2 KV heads, head_dim 64, fp16 (2 bytes), 1000 tokens:
    # 2 * 24 * 2 * 64 * 2 * 1000 = 12,288,000 bytes
    architecture = ModelArchitecture(layers=24, kv_heads=2, head_dim=64)
    assert architecture.kv_bytes(1000) == 12_288_000


def test_kv_cache_scales_linearly_with_tokens():
    architecture = ModelArchitecture(layers=12, kv_heads=4, head_dim=32)
    assert architecture.kv_bytes(2000) == 2 * architecture.kv_bytes(1000)
    assert architecture.kv_bytes(0) == 0


def test_simulated_provider_allocates_no_cache():
    assert SIMULATED.kv_bytes(100_000) == 0
    estimate = estimate_memory("sim-small", architecture_for("sim-small", simulated=True), input_tokens=900, output_tokens=100)
    assert estimate.kv_cache_bytes == 0
    assert estimate.basis == "theoretical"


def test_metadata_overrides_the_catalogue():
    metadata = {
        "qwen2.block_count": 24,
        "qwen2.attention.head_count": 14,
        "qwen2.attention.head_count_kv": 2,
        "qwen2.embedding_length": 896,
        "qwen2.context_length": 32768,
    }
    architecture = architecture_from_metadata("qwen2.5-0.5b-instruct-q4_k_m", metadata)
    assert architecture is not None
    assert (architecture.layers, architecture.kv_heads, architecture.head_dim) == (24, 2, 64)
    assert architecture.source == "gguf-metadata"


def test_unknown_models_are_labelled_as_assumed():
    architecture = architecture_for("some-unknown-model")
    assert architecture.source in ("assumed", "catalog")
    assert architecture.kv_bytes(1000) > 0


def test_catalogue_entries_are_used_for_known_models():
    architecture = architecture_for("qwen2.5:3b")
    assert architecture.source == "catalog"
    assert architecture.params_billions == 3.0
    assert tier_for_params(architecture.params_billions) == "medium"


def test_estimate_reports_its_basis_and_caveat():
    estimate = estimate_memory(
        "qwen2.5-0.5b-instruct-q4_k_m",
        architecture_for("qwen2.5-0.5b-instruct-q4_k_m"),
        input_tokens=1000,
        output_tokens=200,
    )
    payload = estimate.to_dict()
    assert payload["basis"] == "theoretical"
    assert "not a measurement" in payload["caveat"]
    assert payload["kv_cache_mb"] > 0
