"""Model catalogue: architecture facts used for KV-cache and memory estimates.

The KV-cache formula is standard:

    bytes = 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes * tokens

`2` because every layer stores a key and a value per token, `kv_heads` is the
number of *key/value* heads (not query heads: grouped-query attention shares
them), and `dtype_bytes` is the width of the cache, 2 bytes for fp16, which is
what llama.cpp uses by default.

Where the numbers come from matters, so every architecture says which source it
used:

* ``gguf-metadata`` - read from the loaded model's own metadata at runtime.
* ``catalog`` - a published architecture parameter from the model's model card,
  listed in `CATALOG` below.
* ``assumed`` - nothing known about the model; a conservative default is used
  and the estimate is labelled as an assumption.

None of these are GPU numbers. This project has no GPU; every estimate is about
CPU memory, and it is a theoretical bound on the cache, not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_DTYPE_BYTES = 2.0  # fp16 KV cache


@dataclass(frozen=True, slots=True)
class ModelArchitecture:
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: float = DEFAULT_DTYPE_BYTES
    params_billions: float | None = None
    context_length: int | None = None
    source: str = "catalog"
    allocates_kv: bool = True

    def kv_bytes(self, tokens: int, *, batch: int = 1) -> int:
        """Theoretical KV-cache size for `tokens` positions in `batch` sequences."""
        if not self.allocates_kv:
            return 0
        tokens = max(int(tokens), 0)
        batch = max(int(batch), 1)
        return int(2 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes * tokens * batch)

    def weights_bytes_estimate(self) -> int | None:
        """Rough on-disk footprint of the weights at 4 bits per parameter.

        Used only to explain a memory decision, never as a measured number.
        """
        if self.params_billions is None:
            return None
        return int(self.params_billions * 1e9 * 0.5)

    def to_dict(self) -> dict:
        return {
            "layers": self.layers,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "dtype_bytes": self.dtype_bytes,
            "params_billions": self.params_billions,
            "context_length": self.context_length,
            "source": self.source,
            "allocates_kv": self.allocates_kv,
        }


# Published architecture parameters for the models this project can serve.
# Values are from each model's config (Qwen2.5-0.5B: 24 layers, 14 query heads,
# 2 KV heads, hidden 896 -> head_dim 64; Llama 3.2 1B: 16 layers, 8 KV heads,
# head_dim 64; Qwen2.5-3B: 36 layers, 2 KV heads, head_dim 128).
CATALOG: dict[str, ModelArchitecture] = {
    "qwen2.5-0.5b-instruct-q4_k_m": ModelArchitecture(
        layers=24, kv_heads=2, head_dim=64, params_billions=0.5,
        context_length=32768, source="catalog",
    ),
    "qwen2.5:0.5b": ModelArchitecture(
        layers=24, kv_heads=2, head_dim=64, params_billions=0.5,
        context_length=32768, source="catalog",
    ),
    "llama3.2:1b": ModelArchitecture(
        layers=16, kv_heads=8, head_dim=64, params_billions=1.0,
        context_length=131072, source="catalog",
    ),
    "qwen2.5:3b": ModelArchitecture(
        layers=36, kv_heads=2, head_dim=128, params_billions=3.0,
        context_length=32768, source="catalog",
    ),
}

# Used when a model is served but its architecture is unknown. Deliberately
# pessimistic: 32 layers of multi-head attention with 32 KV heads at 128 wide.
ASSUMED = ModelArchitecture(
    layers=32, kv_heads=32, head_dim=128, params_billions=None, source="assumed"
)

# A simulation provider runs no model at all, so it allocates no KV cache.
SIMULATED = ModelArchitecture(
    layers=0, kv_heads=0, head_dim=0, params_billions=0.0, source="catalog",
    allocates_kv=False,
)

TIERS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 1.0),
    ("medium", 1.0, 4.0),
    ("large", 4.0, 1000.0),
)

TARGET_TIER: dict[str, str] = {
    "simple": "small",
    "moderate": "medium",
    "complex": "large",
}


def tier_for_params(params_billions: float | None) -> str:
    if params_billions is None:
        return "unknown"
    for name, low, high in TIERS:
        if low <= params_billions < high:
            return name
    return "large"


def tier_rank(tier: str) -> int:
    order = {name: index for index, (name, _, _) in enumerate(TIERS)}
    return order.get(tier, len(order))


def architecture_from_metadata(model_id: str, metadata: dict | None) -> ModelArchitecture | None:
    """Read architecture parameters out of GGUF metadata."""
    if not metadata:
        return None
    prefix = ""
    for key in metadata:
        if key.endswith(".block_count"):
            prefix = key[: -len(".block_count")]
            break
    if not prefix:
        return None

    def _int(name: str) -> int | None:
        raw = metadata.get(f"{prefix}.{name}")
        try:
            return int(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None

    layers = _int("block_count")
    heads = _int("attention.head_count")
    kv_heads = _int("attention.head_count_kv") or heads
    embedding = _int("embedding_length")
    head_dim = _int("attention.key_length")
    if head_dim is None and embedding and heads:
        head_dim = embedding // heads
    context = _int("context_length")
    if not (layers and kv_heads and head_dim):
        return None
    return ModelArchitecture(
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        params_billions=_params_from_name(model_id),
        context_length=context,
        source="gguf-metadata",
    )


def _params_from_name(model_id: str) -> float | None:
    lowered = model_id.lower()
    for size, value in (("0.5b", 0.5), ("135m", 0.135), ("1.5b", 1.5), ("1b", 1.0), ("3b", 3.0), ("7b", 7.0)):
        if size in lowered:
            return value
    return None


def architecture_for(
    model_id: str, *, metadata: dict | None = None, simulated: bool = False
) -> ModelArchitecture:
    """Best available architecture for a model, with its source recorded."""
    if simulated:
        return SIMULATED
    from_metadata = architecture_from_metadata(model_id, metadata)
    if from_metadata is not None:
        return from_metadata
    if model_id in CATALOG:
        return CATALOG[model_id]
    for key, architecture in CATALOG.items():
        if key in model_id or model_id in key:
            return architecture
    guessed = _params_from_name(model_id)
    if guessed is not None:
        return ModelArchitecture(
            layers=ASSUMED.layers, kv_heads=ASSUMED.kv_heads, head_dim=ASSUMED.head_dim,
            params_billions=guessed, source="assumed",
        )
    return ASSUMED
