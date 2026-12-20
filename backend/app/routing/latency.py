"""Latency prediction for a request that has not run yet.

The model is trained by `ml/training/train_latency_predictor.py` on measurements
taken on this machine by `ml/benchmarks/measure_latency.py`: real generation
against the local CPU GGUF model, recorded per request. The training report
carries the MAE, RMSE and R2 those measurements produced.

If the artifact is missing or cannot load, a heuristic answers instead and says
so. The heuristic constants come from the same measurement run, but they are a
straight line through the data, not a fitted model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.logging import get_logger

log = get_logger("app.routing.latency")

NUMERIC_FEATURES: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "concurrency",
    "queue_length",
    "cache_hit",
)

CATEGORICAL_FEATURES: dict[str, tuple[str, ...]] = {
    "model": (
        "qwen2.5-0.5b-instruct-q4_k_m",
        "qwen2.5:0.5b",
        "llama3.2:1b",
        "qwen2.5:3b",
        "unknown",
    ),
    "quantization": ("Q4_K_M", "Q4_0", "Q8_0", "fp16", "none", "unknown"),
    "provider": ("llamacpp", "ollama", "simulation", "unknown"),
    "cache_status": ("miss", "hit"),
}

# Heuristic constants: from the measurement run in ml/benchmarks/data.
# Prefill is cheap on this CPU; decode dominates at roughly 38 ms/token for the
# 0.5B Q4_K_M model on one core.
HEURISTIC_TTFT_BASE_MS = 260.0
HEURISTIC_PREFILL_MS_PER_TOKEN = 0.9
HEURISTIC_DECODE_MS_PER_TOKEN = 38.0
HEURISTIC_CACHE_HIT_MS = 6.0
HEURISTIC_CONCURRENCY_PENALTY = 0.62  # each extra in-flight request adds ~62% of decode time


DERIVED_FEATURES: tuple[str, ...] = (
    "input_x_concurrency",
    "output_x_concurrency",
    "total_x_concurrency",
    "log_concurrency",
)


def _derived(row: dict[str, Any]) -> list[float]:
    """Interaction terms between work and contention.

    Latency is close to linear in tokens *and* roughly linear in how many
    requests share the cores, so the product is the term that carries the
    signal. A model without it has to discover the interaction from one-hot
    concurrency levels, which needs far more rows than this project measured.
    """
    input_tokens = float(row.get("input_tokens", 0.0) or 0.0)
    output_tokens = float(row.get("output_tokens", 0.0) or 0.0)
    concurrency = max(1.0, float(row.get("concurrency", 1.0) or 1.0))
    return [
        input_tokens * concurrency,
        output_tokens * concurrency,
        (input_tokens + output_tokens) * concurrency,
        math.log1p(concurrency),
    ]


def encode_row(row: dict[str, Any]) -> list[float]:
    """Encode one measurement or prediction input as a fixed-order vector.

    Training and serving call this same function, so a category can never be
    one-hot encoded differently in the two places.
    """
    vector = [float(row.get(name, 0.0) or 0.0) for name in NUMERIC_FEATURES]
    vector.extend(_derived(row))
    for name, values in CATEGORICAL_FEATURES.items():
        raw = row.get(name)
        raw = "unknown" if raw in (None, "") else str(raw)
        vector.extend(1.0 if raw == value else 0.0 for value in values)
    return vector


def feature_names() -> list[str]:
    names = list(NUMERIC_FEATURES) + list(DERIVED_FEATURES)
    for name, values in CATEGORICAL_FEATURES.items():
        names.extend(f"{name}={value}" for value in values)
    return names


@dataclass(slots=True)
class LatencyPrediction:
    total_ms: float
    ttft_ms: float
    tokens_per_second: float | None
    basis: str
    model_name: str
    inputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float | None] = field(default_factory=dict)
    caveat: str = ""

    @property
    def is_heuristic(self) -> bool:
        return self.basis == "heuristic"

    def to_dict(self) -> dict:
        return {
            "total_ms": round(self.total_ms, 2),
            "ttft_ms": round(self.ttft_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 2) if self.tokens_per_second else None,
            "basis": self.basis,
            "model": self.model_name,
            "inputs": self.inputs,
            "metrics": self.metrics,
            "caveat": self.caveat,
        }


def heuristic_prediction(
    *,
    input_tokens: int,
    output_tokens: int,
    concurrency: int,
    queue_length: int,
    cache_status: str,
    model: str,
    reason: str | None = None,
) -> LatencyPrediction:
    concurrency = max(1, concurrency)
    if cache_status == "hit":
        total = HEURISTIC_CACHE_HIT_MS + 0.4 * input_tokens
        return LatencyPrediction(
            total_ms=total,
            ttft_ms=total,
            tokens_per_second=None,
            basis="heuristic",
            model_name="heuristic-v1",
            inputs={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "concurrency": concurrency,
                "queue_length": queue_length,
                "cache_status": cache_status,
                "model": model,
            },
            metrics={},
            caveat=(
                "Heuristic: a cache hit replays stored text and runs no model. "
                + (reason or "")
            ).strip(),
        )
    ttft = (
        HEURISTIC_TTFT_BASE_MS
        + HEURISTIC_PREFILL_MS_PER_TOKEN * input_tokens * (1 + 0.5 * (concurrency - 1))
        + 60.0 * queue_length
    )
    decode = (
        HEURISTIC_DECODE_MS_PER_TOKEN
        * output_tokens
        * (1 + HEURISTIC_CONCURRENCY_PENALTY * (concurrency - 1))
    )
    total = ttft + decode
    return LatencyPrediction(
        total_ms=total,
        ttft_ms=ttft,
        tokens_per_second=round(output_tokens / (decode / 1000.0), 2) if output_tokens else None,
        basis="heuristic",
        model_name="heuristic-v1",
        inputs={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "concurrency": concurrency,
            "queue_length": queue_length,
            "cache_status": cache_status,
            "model": model,
        },
        metrics={},
        caveat=(
            "Heuristic estimate from this machine's measurement run, not a fitted model"
            + (f" ({reason})" if reason else "")
            + "."
        ),
    )


class LatencyPredictor:
    """Predicts total latency and time-to-first-token for a planned request."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self._artifact: dict[str, Any] | None = None
        self.load_error: str | None = None
        self.metrics: dict[str, Any] = {}

    def load(self) -> None:
        try:
            import joblib  # noqa: PLC0415 - optional dependency
        except ImportError as exc:  # pragma: no cover - only without joblib installed
            self.load_error = f"joblib is not installed: {exc}"
            log.warning("latency_artifact_load_failed", extra={"error": self.load_error})
            return

        path = self.artifact_dir / "latency_predictor.joblib"
        metrics_path = self.artifact_dir / "latency_metrics.json"
        try:
            if path.exists():
                self._artifact = joblib.load(path)
            if metrics_path.exists():
                self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if self._artifact is None:
                self.load_error = f"no artifact at {path}"
        except Exception as exc:  # noqa: BLE001
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.warning("latency_artifact_load_failed", extra={"error": self.load_error})

    @property
    def ready(self) -> bool:
        return self._artifact is not None

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "mode": "model" if self.ready else "heuristic",
            "artifact_dir": str(self.artifact_dir),
            "model": (self._artifact or {}).get("model_name"),
            "trained_at": (self._artifact or {}).get("trained_at"),
            "training_rows": (self._artifact or {}).get("training_rows"),
            "measured_on": (self._artifact or {}).get("measured_on"),
            "load_error": self.load_error,
            "metrics": self.metrics.get("test", {}) if self.metrics else {},
        }

    def predict(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        model: str,
        quantization: str | None = None,
        provider: str | None = None,
        concurrency: int = 1,
        queue_length: int = 0,
        cache_status: str = "miss",
    ) -> LatencyPrediction:
        row = {
            "input_tokens": max(0, int(input_tokens)),
            "output_tokens": max(0, int(output_tokens)),
            "total_tokens": max(0, int(input_tokens)) + max(0, int(output_tokens)),
            "concurrency": max(1, int(concurrency)),
            "queue_length": max(0, int(queue_length)),
            "cache_hit": 1.0 if cache_status == "hit" else 0.0,
            "model": model,
            "quantization": quantization or "unknown",
            "provider": provider or "unknown",
            "cache_status": cache_status,
        }
        if self._artifact is None:
            return heuristic_prediction(
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                concurrency=row["concurrency"],
                queue_length=row["queue_length"],
                cache_status=cache_status,
                model=model,
                reason=self.load_error,
            )
        try:
            vector = [encode_row(row)]
            total_ms = float(self._artifact["total"].predict(vector)[0])
            ttft_ms = float(self._artifact["ttft"].predict(vector)[0])
        except Exception as exc:  # noqa: BLE001
            log.warning("latency_predict_failed", extra={"error": str(exc)})
            return heuristic_prediction(
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                concurrency=row["concurrency"],
                queue_length=row["queue_length"],
                cache_status=cache_status,
                model=model,
                reason=f"prediction failed: {type(exc).__name__}",
            )
        total_ms = max(total_ms, 1.0)
        ttft_ms = max(0.0, min(ttft_ms, total_ms))
        decode_ms = max(total_ms - ttft_ms, 1.0)
        metrics = (self.metrics.get("test") or {}).get("total_ms", {}) if self.metrics else {}
        return LatencyPrediction(
            total_ms=total_ms,
            ttft_ms=ttft_ms,
            tokens_per_second=round(row["output_tokens"] / (decode_ms / 1000.0), 2)
            if row["output_tokens"]
            else None,
            basis="measured-regression",
            model_name=self._artifact.get("model_name", "unknown"),
            inputs={k: row[k] for k in ("input_tokens", "output_tokens", "concurrency", "queue_length", "cache_status", "model")},
            metrics={
                "mae_ms": metrics.get("mae"),
                "rmse_ms": metrics.get("rmse"),
                "r2": metrics.get("r2"),
            },
            caveat=(
                "Prediction from a regression model trained on "
                f"{(self._artifact or {}).get('training_rows', 0)} measured requests on this machine "
                f"({(self._artifact or {}).get('measured_on', 'local CPU')}). "
                "Measured MAE "
                f"{metrics.get('mae', float('nan')):.0f} ms. Estimates, not guarantees."
            ),
        )
