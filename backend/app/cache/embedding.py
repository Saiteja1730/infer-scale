"""Embeddings for the semantic cache.

The default is a Sentence-Transformer (`all-MiniLM-L6-v2`, 384 dimensions,
cosine). It is loaded once per process, in a worker thread, so a slow first load
never blocks the event loop.

If the model cannot be loaded — package missing, no network for the weights —
the process falls back to a deterministic signed feature-hashing embedder over
word unigrams and character trigrams. That embedder really computes vectors, so
the cache keeps working offline, but it is weaker at paraphrase matching. It is
labelled `is_fallback` everywhere it surfaces, and the reason for the fallback
is kept, because a cache that quietly switched embedders would start serving
different neighbours.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

from app.core.logging import get_logger

log = get_logger("app.cache.embedding")

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'-]*")


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot be constructed or used."""


class Embedder(Protocol):
    name: str
    model: str
    dim: int
    is_fallback: bool

    async def embed(self, text: str) -> list[float]: ...

    async def embed_many(self, texts: Sequence[str]) -> list[list[float]]: ...

    def status(self) -> dict[str, Any]: ...


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


class SentenceTransformerEmbedder:
    """`sentence-transformers/all-MiniLM-L6-v2` on CPU, lazily loaded."""

    is_fallback = False

    def __init__(self, model_name: str, *, device: str = "cpu", dim: int = 384) -> None:
        self.model = model_name
        self.name = f"sentence-transformers:{model_name}"
        self.dim = dim
        self.device = device
        self._model = None
        self._lock = asyncio.Lock()
        self.load_ms: float | None = None

    async def warmup(self) -> None:
        if self._model is not None:
            return
        async with self._lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            except Exception as exc:  # noqa: BLE001 - missing package is a fallback case
                raise EmbedderError(f"sentence-transformers unavailable: {type(exc).__name__}") from exc
            started = asyncio.get_running_loop().time()
            try:
                self._model = await asyncio.to_thread(
                    SentenceTransformer, self.model, device=self.device
                )
            except Exception as exc:  # noqa: BLE001 - weights may be unreachable
                raise EmbedderError(f"could not load {self.model}: {type(exc).__name__}") from exc
            self.load_ms = round((asyncio.get_running_loop().time() - started) * 1000, 2)
            log.info(
                "embedder_loaded",
                extra={"model": self.model, "device": self.device, "load_ms": self.load_ms},
            )

    async def embed(self, text: str) -> list[float]:
        vectors = await self.embed_many([text])
        return vectors[0]

    async def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        await self.warmup()
        assert self._model is not None
        result = await asyncio.to_thread(
            self._model.encode,
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(value) for value in row] for row in result]

    def status(self) -> dict[str, Any]:
        return {
            "backend": "sentence-transformers",
            "model": self.model,
            "dim": self.dim,
            "device": self.device,
            "loaded": self._model is not None,
            "load_ms": self.load_ms,
            "is_fallback": False,
        }


class HashingEmbedder:
    """Deterministic signed feature hashing over word unigrams and char trigrams.

    Not a semantic model. It exists so the cache degrades to something real and
    labelled instead of disappearing when the transformer cannot load.
    """

    is_fallback = True

    def __init__(self, *, dim: int = 384, reason: str = "configured") -> None:
        self.dim = dim
        self.model = f"char-3gram-hash-{dim}"
        self.name = "hashing-fallback"
        self.reason = reason

    @staticmethod
    def _bucket(feature: str, dim: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % dim, 1.0 if (value >> 63) & 1 else -1.0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        lowered = text.lower()
        for word in _WORD_RE.findall(lowered):
            features = [f"w:{word}"]
            padded = f"#{word}#"
            features.extend(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
            for feature in features:
                index, sign = self._bucket(feature, self.dim)
                vector[index] += sign
        return _l2_normalize(vector)

    async def embed(self, text: str) -> list[float]:
        return self._vector(text)

    async def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def status(self) -> dict[str, Any]:
        return {
            "backend": "hashing",
            "model": self.model,
            "dim": self.dim,
            "device": "cpu",
            "loaded": True,
            "load_ms": 0.0,
            "is_fallback": True,
            "fallback_reason": self.reason,
        }


async def build_embedder(
    *,
    backend: str,
    model_name: str,
    device: str = "cpu",
    dim: int = 384,
) -> Embedder:
    """Build the configured embedder, falling back (loudly) if it cannot load."""
    if backend == "hashing":
        return HashingEmbedder(dim=dim, reason="configured")
    if backend != "sentence-transformers":
        return HashingEmbedder(dim=dim, reason=f"unknown_backend:{backend}")
    embedder = SentenceTransformerEmbedder(model_name, device=device, dim=dim)
    try:
        await embedder.warmup()
    except EmbedderError as exc:
        log.warning("embedder_fallback", extra={"reason": str(exc)})
        return HashingEmbedder(dim=dim, reason=str(exc))
    return embedder
