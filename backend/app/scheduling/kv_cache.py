"""KV-cache and memory estimates.

These are **theoretical** numbers computed from the model's architecture, not
measurements of resident memory. The distinction matters: a theoretical bound
tells you whether a request could fit, a measurement tells you what a process
actually used. Admission control needs the first, and the API labels which one
it is reporting.

The formula is the standard one:

    2 * layers * kv_heads * head_dim * dtype_bytes * (input + output tokens)

where `2` covers the key and the value tensors. Weights are estimated from the
parameter count at the quantisation the model is stored in, and are only used to
explain a decision.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.routing.models import ModelArchitecture


@dataclass(slots=True)
class MemoryEstimate:
    model: str
    architecture: ModelArchitecture
    input_tokens: int
    output_tokens: int
    kv_cache_bytes: int
    weights_bytes: int | None
    basis: str = "theoretical"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def total_bytes(self) -> int:
        return self.kv_cache_bytes + (self.weights_bytes or 0)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "kv_cache_bytes": self.kv_cache_bytes,
            "kv_cache_mb": round(self.kv_cache_bytes / (1024 * 1024), 3),
            "weights_bytes": self.weights_bytes,
            "weights_mb": round((self.weights_bytes or 0) / (1024 * 1024), 1)
            if self.weights_bytes
            else None,
            "total_bytes": self.total_bytes,
            "total_mb": round(self.total_bytes / (1024 * 1024), 3),
            "basis": self.basis,
            "architecture": self.architecture.to_dict(),
            "caveat": (
                "Theoretical bound from the architecture, not a measurement of "
                "process memory. Architecture source: "
                f"{self.architecture.source}."
            ),
        }


def estimate_memory(
    model: str,
    architecture: ModelArchitecture,
    *,
    input_tokens: int,
    output_tokens: int,
    batch: int = 1,
) -> MemoryEstimate:
    """Estimate the KV cache a request would need while it runs."""
    total_tokens = max(0, int(input_tokens)) + max(0, int(output_tokens))
    return MemoryEstimate(
        model=model,
        architecture=architecture,
        input_tokens=max(0, int(input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        kv_cache_bytes=architecture.kv_bytes(total_tokens, batch=batch),
        weights_bytes=architecture.weights_bytes_estimate(),
        basis="theoretical",
    )
