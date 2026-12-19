"""Train the latency predictor on measurements taken on this machine.

Input is `ml/benchmarks/data/latency_measurements.csv`: every row is one real
generation against the local GGUF model on CPU, timed end to end. Two targets
are fitted, total latency and time to first token, from the same features.

Splits are grouped by run id, so rows from the same (prompt, budget,
concurrency) combination never appear on both sides of a split. That matters:
the two repeats of a combination are near-duplicates, and a plain random split
would leak them and flatter the model.

The heuristic in `app.routing.latency` is scored on the same test split. If the
fitted model cannot beat it, that is worth knowing and it is reported.

Usage (from the repository root):

    python ml/training/train_latency_predictor.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.routing.latency import encode_row, feature_names, heuristic_prediction  # noqa: E402

CSV_PATH = ROOT / "ml" / "benchmarks" / "data" / "latency_measurements.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
SEED = 21


def load_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "run_id": row["run_id"],
                    "input_tokens": int(row["input_tokens"]),
                    "output_tokens": int(row["output_tokens"]),
                    "total_tokens": int(row["input_tokens"]) + int(row["output_tokens"]),
                    "concurrency": int(row["concurrency"]),
                    "queue_length": int(row["queue_length"]),
                    "cache_hit": 1.0 if row["cache_status"] == "hit" else 0.0,
                    "cache_status": row["cache_status"],
                    "model": row["model"],
                    "quantization": row["quantization"],
                    "provider": row["provider"],
                    "ttft_ms": float(row["ttft_ms"]),
                    "total_ms": float(row["total_ms"]),
                }
            )
    return rows


def split_by_run(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    runs = sorted({row["run_id"] for row in rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(runs)
    n = len(runs)
    train_runs = set(runs[: int(n * 0.60)])
    val_runs = set(runs[int(n * 0.60) : int(n * 0.80)])
    test_runs = set(runs[int(n * 0.80) :])
    train = [row for row in rows if row["run_id"] in train_runs]
    val = [row for row in rows if row["run_id"] in val_runs]
    test = [row for row in rows if row["run_id"] in test_runs]
    return train, val, test


def matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray([encode_row(row) for row in rows], dtype=np.float64)


def metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = float(mean_absolute_error(truth, predicted))
    rmse = float(mean_squared_error(truth, predicted) ** 0.5)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(float(r2_score(truth, predicted)), 4),
        "mape_percent": round(float(np.mean(np.abs((truth - predicted) / np.maximum(truth, 1e-6))) * 100), 2),
        "n": int(len(truth)),
    }


def plot_predictions(truth: np.ndarray, predicted: np.ndarray, path: Path, title: str, mae: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.scatter(truth, predicted, s=18, alpha=0.75, edgecolor="none", color="#2563eb")
    limit = max(float(truth.max()), float(predicted.max())) * 1.05
    ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1, color="#64748b", label="perfect prediction")
    ax.set_xlabel("measured latency (ms)")
    ax.set_ylabel("predicted latency (ms)")
    ax.set_title(f"{title}\nMAE {mae:.0f} ms, n={len(truth)}", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rows = load_rows()
    if len(rows) < 20:
        raise SystemExit(f"only {len(rows)} measurements; run ml/benchmarks/measure_latency.py first")
    train, val, test = split_by_run(rows)
    print(f"rows: train={len(train)} val={len(val)} test={len(test)} (grouped by run id)")

    X_train, X_val, X_test = matrix(train), matrix(val), matrix(test)
    y_train = np.asarray([row["total_ms"] for row in train])
    y_val = np.asarray([row["total_ms"] for row in val])
    y_test = np.asarray([row["total_ms"] for row in test])
    t_train = np.asarray([row["ttft_ms"] for row in train])
    t_val = np.asarray([row["ttft_ms"] for row in val])
    t_test = np.asarray([row["ttft_ms"] for row in test])

    candidates = {
        "ridge": lambda: Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=1
        ),
        "gradient_boosting": lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=SEED
        ),
    }

    comparison: dict[str, dict] = {}
    fitted: dict[str, tuple] = {}
    for name, factory in candidates.items():
        total_model = factory()
        ttft_model = factory()
        total_model.fit(X_train, y_train)
        ttft_model.fit(X_train, t_train)
        val_metrics = metrics(y_val, total_model.predict(X_val))
        test_metrics = metrics(y_test, total_model.predict(X_test))
        ttft_metrics = metrics(t_test, ttft_model.predict(X_test))
        comparison[name] = {
            "validation": val_metrics,
            "test": test_metrics,
            "ttft_test": ttft_metrics,
        }
        fitted[name] = (total_model, ttft_model)
        print(
            f"{name:18s} val MAE {val_metrics['mae']:7.1f} ms  test MAE {test_metrics['mae']:7.1f} ms "
            f"R2 {test_metrics['r2']:5.2f}  ttft MAE {ttft_metrics['mae']:6.1f} ms"
        )

    best = min(comparison, key=lambda name: comparison[name]["validation"]["mae"])
    total_model, ttft_model = fitted[best]
    print(f"selected: {best} by validation MAE")

    # Heuristic baseline on the same test rows, for an honest comparison.
    heuristic_total = np.asarray(
        [
            heuristic_prediction(
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                concurrency=row["concurrency"],
                queue_length=row["queue_length"],
                cache_status=row["cache_status"],
                model=row["model"],
            ).total_ms
            for row in test
        ]
    )
    heuristic_metrics = metrics(y_test, heuristic_total)
    print(f"heuristic baseline test MAE {heuristic_metrics['mae']:.1f} ms")

    predicted = total_model.predict(X_test)
    plot_predictions(
        y_test, predicted, ARTIFACT_DIR / "latency_predicted_vs_actual.png",
        f"{best} on test split", comparison[best]["test"]["mae"],
    )

    trained_at = datetime.now(tz=timezone.utc).isoformat()
    artifact = {
        "total": total_model,
        "ttft": ttft_model,
        "model_name": best,
        "features": feature_names(),
        "trained_at": trained_at,
        "training_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "measured_on": "local CPU, llama.cpp in-process, Qwen2.5-0.5B-Instruct Q4_K_M",
        "split": "grouped by run id (no combination appears on both sides)",
    }
    joblib.dump(artifact, ARTIFACT_DIR / "latency_predictor.joblib")

    report = {
        "trained_at": trained_at,
        "dataset": {
            "csv": str(CSV_PATH.relative_to(ROOT)),
            "rows": len(rows),
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "source": "measured on this machine: real generation, wall-clock timing",
            "grid": "prompt classes short/medium/long, output budgets 32/64/128, concurrency 1-3",
        },
        "selected": {"model": best, "by": "validation MAE"},
        "comparison": comparison,
        "test": comparison[best]["test"],
        "ttft_test": comparison[best]["ttft_test"],
        "heuristic_baseline": heuristic_metrics,
        "improvement_over_heuristic_percent": round(
            (1 - comparison[best]["test"]["mae"] / max(heuristic_metrics["mae"], 1e-6)) * 100, 1
        ),
        "caveat": (
            "Measured on one machine with one model. The model is a fit to this box's "
            "behaviour and will not transfer to other hardware without re-measuring."
        ),
    }
    (ARTIFACT_DIR / "latency_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("selected", "test", "ttft_test", "heuristic_baseline")}, indent=2))


if __name__ == "__main__":
    main()
