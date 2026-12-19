"""Architecture facts read from the GGUF itself, and the KV-cache estimate.

The KV-cache figure here is theoretical: it is the size the standard formula
predicts for this architecture and context, not a measurement. It is reported
next to the measured resident-set difference between KV cache types, so the two
can be compared instead of one standing in for the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Bytes per stored element for each llama.cpp cache type, including the block
#: overhead of the quantized formats (q8_0 stores 34 bytes per 32 weights,
#: q4_0 stores 18).
BYTES_PER_ELEMENT = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q4_0": 18 / 32,
    "q4_1": 20 / 32,
    "q5_0": 22 / 32,
    "q5_1": 24 / 32,
}


@dataclass(frozen=True)
class Architecture:
    block_count: int
    head_count: int
    head_count_kv: int
    embedding_length: int
    context_length: int

    @property
    def head_dim(self) -> int:
        return self.embedding_length // self.head_count

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_count": self.block_count,
            "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "head_dim": self.head_dim,
            "embedding_length": self.embedding_length,
            "context_length": self.context_length,
        }

    def kv_bytes(self, n_ctx: int, cache_type_k: str = "f16", cache_type_v: str = "f16") -> int:
        """The standard formula: layers x heads x head_dim x elements x bytes, K and V."""
        per_element_k = BYTES_PER_ELEMENT[cache_type_k]
        per_element_v = BYTES_PER_ELEMENT[cache_type_v]
        return int(
            self.block_count
            * n_ctx
            * self.head_count_kv
            * self.head_dim
            * (per_element_k + per_element_v)
        )


def read_architecture(model_path: str) -> Architecture | None:
    """Read the architecture from the GGUF metadata, without loading the weights."""
    try:
        from llama_cpp import Llama  # noqa: PLC0415 - optional dependency
    except ImportError:  # pragma: no cover - depends on extras
        return None
    try:
        model = Llama(model_path=model_path, vocab_only=True, verbose=False)
    except Exception:  # noqa: BLE001 - a broken file is reported as "unknown"
        return None
    try:
        meta = model.metadata
        prefix = next(
            (key.split(".")[0] for key in meta if key.endswith(".block_count")),
            None,
        )
        if prefix is None:
            return None
        return Architecture(
            block_count=int(meta[f"{prefix}.block_count"]),
            head_count=int(meta[f"{prefix}.attention.head_count"]),
            head_count_kv=int(meta.get(f"{prefix}.attention.head_count_kv", meta[f"{prefix}.attention.head_count"])),
            embedding_length=int(meta[f"{prefix}.embedding_length"]),
            context_length=int(meta.get(f"{prefix}.context_length", 0) or 0),
        )
    finally:
        model.close()
