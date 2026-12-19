"""Embedders: the transformer path and the labelled fallback."""

from __future__ import annotations

import math

import pytest

from app.cache import embedding
from app.cache.embedding import (
    EmbedderError,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    build_embedder,
)


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))


@pytest.mark.asyncio
async def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(dim=64)
    first = await embedder.embed("What is the capital of France?")
    second = await embedder.embed("What is the capital of France?")
    assert first == second
    assert len(first) == 64
    assert math.isclose(math.sqrt(cosine(first, first)), 1.0, rel_tol=1e-9)


@pytest.mark.asyncio
async def test_hashing_embedder_ranks_a_paraphrase_above_an_unrelated_question():
    embedder = HashingEmbedder(dim=512)
    base = await embedder.embed("What is the capital of France?")
    close = await embedder.embed("What is the capital city of France?")
    far = await embedder.embed("How do I bake sourdough bread?")
    assert cosine(base, close) > cosine(base, far)


@pytest.mark.asyncio
async def test_hashing_embedder_labels_itself_as_a_fallback():
    embedder = HashingEmbedder(dim=32, reason="model missing")
    status = embedder.status()
    assert status["is_fallback"] is True
    assert status["fallback_reason"] == "model missing"


@pytest.mark.asyncio
async def test_build_embedder_honours_the_hashing_backend():
    embedder = await build_embedder(backend="hashing", model_name="unused", dim=16)
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.is_fallback is True


@pytest.mark.asyncio
async def test_an_unloadable_transformer_falls_back_instead_of_failing(monkeypatch):
    async def boom(self):
        raise EmbedderError("could not load model")

    monkeypatch.setattr(SentenceTransformerEmbedder, "warmup", boom)
    embedder = await build_embedder(
        backend="sentence-transformers", model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    assert isinstance(embedder, HashingEmbedder)
    assert "could not load model" in embedder.status()["fallback_reason"]


@pytest.mark.asyncio
async def test_an_unknown_backend_is_labelled_rather_than_guessed():
    embedder = await build_embedder(backend="something-else", model_name="x")
    assert isinstance(embedder, HashingEmbedder)
    assert "unknown_backend" in embedder.status()["fallback_reason"]


@pytest.mark.asyncio
async def test_the_transformer_embedder_reports_its_real_status():
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    status = embedder.status()
    assert status["backend"] == "sentence-transformers"
    assert status["dim"] == 384
    assert status["loaded"] is False
    assert status["is_fallback"] is False


@pytest.mark.asyncio
async def test_module_exposes_only_the_documented_builders():
    assert hasattr(embedding, "build_embedder")
    assert hasattr(embedding, "EmbedderError")
