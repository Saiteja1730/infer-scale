"""Query-complexity classification: simple, moderate or complex.

The serving path loads a serialized scikit-learn model trained by
`ml/training/train_complexity_classifier.py`. Three things can happen, and each
one says which it was:

* ``mode="model"`` - the trained classifier answered. Its label source is the
  rubric in `ml/datasets/complexity_rubric.py`, which is synthetic: the model
  reproduces a documented rubric, it is not a model of human preference.
* ``mode="model-tabular"`` - the trained tabular-only variant answered, because
  no embedding was available at inference time.
* ``mode="heuristic"`` - no artifact could be loaded, so a labelled heuristic
  answered. This is a degraded path and says so in every response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.routing.features import QueryFeatures

log = get_logger("app.routing.complexity")

LABELS: tuple[str, ...] = ("simple", "moderate", "complex")


@dataclass(slots=True)
class ComplexityPrediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    mode: str
    model_name: str
    artifact: str | None = None
    embedding_used: bool = False
    fallback_reason: str | None = None
    explanation: str = ""
    features: dict[str, Any] = field(default_factory=dict)

    @property
    def is_fallback(self) -> bool:
        return self.mode == "heuristic"

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "mode": self.mode,
            "model": self.model_name,
            "artifact": self.artifact,
            "embedding_used": self.embedding_used,
            "fallback_reason": self.fallback_reason,
            "explanation": self.explanation,
            "features": self.features,
        }


def heuristic_prediction(features: QueryFeatures, *, reason: str) -> ComplexityPrediction:
    """A documented, deterministic stand-in used only when no artifact loads.

    It is the rubric's own shape without the fitted weights, so it is a weaker
    version of the same idea rather than a different one. Confidence is a fixed
    0.55 because a heuristic has no calibrated probability behind it.
    """
    score = (
        0.30 * min(1.0, features.prompt_tokens / 400.0)
        + 0.25 * features.reasoning_score
        + 0.15 * features.code_score
        + 0.15 * features.math_score
        + 0.15 * min(1.0, features.constraint_count / 6.0)
    )
    if score < 0.25:
        label = "simple"
    elif score < 0.50:
        label = "moderate"
    else:
        label = "complex"
    probabilities = {name: 0.1 for name in LABELS}
    probabilities[label] = 0.7
    return ComplexityPrediction(
        label=label,
        confidence=0.55,
        probabilities=probabilities,
        mode="heuristic",
        model_name="heuristic-v1",
        fallback_reason=reason,
        explanation=(
            f"Heuristic: weighted signal score {score:.2f} -> {label}. "
            "No trained artifact was loaded, so this is a labelled fallback, not a model prediction."
        ),
        features=features.to_dict(),
    )


class ComplexityClassifier:
    """Loads a trained artifact and predicts complexity for a query."""

    def __init__(
        self,
        artifact_dir: Path,
        *,
        embedding_dim: int | None = None,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.embedding_dim = embedding_dim
        self._artifact: dict[str, Any] | None = None
        self._tabular_artifact: dict[str, Any] | None = None
        self.load_error: str | None = None
        self.metrics: dict[str, Any] = {}

    # --- loading -------------------------------------------------------
    def load(self) -> None:
        path = self.artifact_dir / "complexity_classifier.joblib"
        tabular_path = self.artifact_dir / "complexity_classifier_tabular.joblib"
        metrics_path = self.artifact_dir / "complexity_metrics.json"
        try:
            # joblib is optional: without it the classifier reports itself unready and the
            # router falls back to its heuristic, which must not stop the gateway booting.
            import joblib  # noqa: PLC0415 - optional dependency

            if path.exists():
                self._artifact = joblib.load(path)
            if tabular_path.exists():
                self._tabular_artifact = joblib.load(tabular_path)
            if metrics_path.exists():
                self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if self._artifact is None and self._tabular_artifact is None:
                self.load_error = f"no artifact in {self.artifact_dir}"
        except Exception as exc:  # noqa: BLE001 - a broken artifact must not stop the gateway
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.warning("complexity_artifact_load_failed", extra={"error": self.load_error})

    @property
    def ready(self) -> bool:
        return self._artifact is not None or self._tabular_artifact is not None

    def status(self) -> dict[str, Any]:
        artifact = self._artifact or self._tabular_artifact
        return {
            "ready": self.ready,
            "mode": "model" if self._artifact is not None else ("model-tabular" if self._tabular_artifact else "heuristic"),
            "artifact_dir": str(self.artifact_dir),
            "model": (artifact or {}).get("model_name"),
            "trained_at": (artifact or {}).get("trained_at"),
            "label_source": (artifact or {}).get("label_source", "rubric:v1 (synthetic)"),
            "embedding_dim": (artifact or {}).get("embedding_dim"),
            "load_error": self.load_error,
            "metrics": self.metrics.get("test", {}) if self.metrics else {},
        }

    # --- inference -----------------------------------------------------
    def predict(
        self,
        features: QueryFeatures,
        *,
        embedding: list[float] | None = None,
    ) -> ComplexityPrediction:
        artifact = None
        mode = "heuristic"
        if self._artifact is not None:
            trained_mode = self._artifact.get("mode", "tabular")
            if trained_mode == "tabular+embedding":
                # The champion needs an embedding. Without one, the tabular
                # champion is used instead, and says so, rather than feeding a
                # different vector space into a model that never saw it.
                if embedding is not None:
                    artifact = self._artifact
                    mode = "model"
            else:
                artifact = self._artifact
                mode = "model"
        if artifact is None and self._tabular_artifact is not None:
            artifact = self._tabular_artifact
            mode = "model-tabular"
        if artifact is None:
            return heuristic_prediction(
                features,
                reason=self.load_error or "no trained artifact available",
            )

        vector = list(features.numeric_vector())
        if mode == "model" and artifact.get("mode") == "tabular+embedding" and embedding is not None:
            vector = vector + list(embedding)
        estimator = artifact["estimator"]
        try:
            probabilities = estimator.predict_proba([vector])[0]
        except Exception as exc:  # noqa: BLE001 - never fail a request over routing
            log.warning("complexity_predict_failed", extra={"error": str(exc)})
            return heuristic_prediction(features, reason=f"prediction failed: {type(exc).__name__}")
        classes = list(getattr(estimator, "classes_", [])) or list(artifact.get("labels", LABELS))
        by_label: dict[str, float] = {}
        for index, raw_class in enumerate(classes):
            if isinstance(raw_class, (int,)) or type(raw_class).__name__ in ("int64", "int32"):
                position = int(raw_class)
                name = LABELS[position] if 0 <= position < len(LABELS) else str(position)
            else:
                name = str(raw_class)
            by_label[name] = float(probabilities[index])
        for name in LABELS:
            by_label.setdefault(name, 0.0)
        label = max(by_label.items(), key=lambda item: item[1])[0]
        confidence = by_label[label]
        return ComplexityPrediction(
            label=label,
            confidence=confidence,
            probabilities=by_label,
            mode=mode,
            model_name=artifact.get("model_name", "unknown"),
            artifact=artifact.get("artifact_file"),
            embedding_used=artifact.get("mode") == "tabular+embedding",
            explanation=(
                f"{artifact.get('model_name')} predicted {label} with confidence {confidence:.2f}"
                + (
                    " (query embedding + tabular features)"
                    if artifact.get("mode") == "tabular+embedding"
                    else " (tabular features only)"
                )
            ),
            features=features.to_dict(),
        )
