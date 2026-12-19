"""Train and compare query-complexity classifiers.

Three model families (logistic regression, random forest, XGBoost) are trained
twice: once on tabular features plus the query embedding, and once on tabular
features alone. The second variant exists because the gateway can run without a
Sentence-Transformer embedder, and a classifier that silently received hashing
vectors instead would be wrong in a way nobody would notice.

Everything reported is measured on held-out splits. Two numbers are reported
side by side and mean different things:

* **test accuracy / macro-F1** - agreement with the rubric that produced the
  labels. The labels are synthetic, so this measures reproduction, not human
  judgement.
* **hand-labelled accuracy** - agreement with 48 prompts labelled by hand,
  without using the rubric. This is the independent check, and it is the number
  to trust.

Usage (from the repository root):

    python ml/training/train_complexity_classifier.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.tokens import estimate_tokens  # noqa: E402
from app.routing.features import extract_features  # noqa: E402

DATA_DIR = ROOT / "ml" / "datasets" / "data"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LABELS = ["simple", "moderate", "complex"]
SEED = 13


def load_split(name: str) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_hand_labelled() -> list[dict]:
    path = DATA_DIR / "hand_labelled_eval.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tabular_matrix(rows: list[dict]) -> np.ndarray:
    vectors = []
    for row in rows:
        tokens = row.get("prompt_tokens") or estimate_tokens(row["text"])
        features = extract_features(row["text"], prompt_tokens=tokens)
        vectors.append(features.numeric_vector())
    return np.asarray(vectors, dtype=np.float64)


def embed_texts(texts: list[str], cache_path: Path) -> np.ndarray:
    """Embed with all-MiniLM-L6-v2, caching the result for repeat runs."""
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(texts):
            print(f"embeddings from cache: {cache_path.name} {cached.shape}")
            return cached
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    started = time.perf_counter()
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    matrix = model.encode(
        texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    matrix = np.asarray(matrix, dtype=np.float64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, matrix)
    print(f"embedded {len(texts)} texts in {time.perf_counter() - started:.1f}s -> {cache_path.name}")
    return matrix


def label_vector(rows: list[dict]) -> np.ndarray:
    return np.asarray([LABELS.index(row["label"]) for row in rows], dtype=np.int64)


def build_models() -> dict[str, object]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000, class_weight="balanced", random_state=SEED, n_jobs=1
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=1,
        ),
    }


def evaluate(model, X, y, *, name: str) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    started = time.perf_counter()
    predictions = model.predict(X)
    elapsed_ms = (time.perf_counter() - started) * 1000
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=[0, 1, 2], zero_division=0
    )
    return {
        "model": name,
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, predictions)), 4),
        "macro_f1": round(float(f1_score(y, predictions, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, predictions, average="weighted", zero_division=0)), 4),
        "per_class": {
            LABELS[index]: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index in range(3)
        },
        "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1, 2]).tolist(),
        "predict_ms_per_row": round(elapsed_ms / max(len(y), 1), 4),
    }


def plot_confusion(matrix: list[list[int]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(3), LABELS, rotation=20)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (rubric label)")
    ax.set_title(title, fontsize=9)
    for row in range(3):
        for column in range(3):
            value = matrix[row][column]
            ax.text(
                column, row, str(value), ha="center", va="center", fontsize=9,
                color="white" if value > max(max(r) for r in matrix) / 2 else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    from sklearn.metrics import accuracy_score, f1_score

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")
    hand = load_hand_labelled()
    print(f"rows: train={len(train)} validation={len(validation)} test={len(test)} hand={len(hand)}")

    X_train_tab = tabular_matrix(train)
    X_val_tab = tabular_matrix(validation)
    X_test_tab = tabular_matrix(test)
    X_hand_tab = tabular_matrix(hand) if hand else np.zeros((0, X_train_tab.shape[1]))

    emb_train = embed_texts([row["text"] for row in train], ARTIFACT_DIR / "embeddings_train.npy")
    emb_val = embed_texts([row["text"] for row in validation], ARTIFACT_DIR / "embeddings_validation.npy")
    emb_test = embed_texts([row["text"] for row in test], ARTIFACT_DIR / "embeddings_test.npy")
    emb_hand = (
        embed_texts([row["text"] for row in hand], ARTIFACT_DIR / "embeddings_hand.npy")
        if hand
        else np.zeros((0, emb_train.shape[1]))
    )

    X_train = np.hstack([X_train_tab, emb_train])
    X_val = np.hstack([X_val_tab, emb_val])
    X_test = np.hstack([X_test_tab, emb_test])
    X_hand = np.hstack([X_hand_tab, emb_hand]) if hand else np.zeros((0, X_train.shape[1]))

    y_train, y_val, y_test = label_vector(train), label_vector(validation), label_vector(test)
    y_hand = label_vector(hand) if hand else np.zeros((0,), dtype=np.int64)

    # Balanced sample weights for XGBoost, which has no class_weight argument.
    # Without them it under-predicts the minority class, and under-predicting
    # "complex" is the expensive direction for a router: a hard query sent to a
    # small model fails rather than merely costing more.
    class_counts = np.bincount(y_train, minlength=3).astype(np.float64)
    sample_weight = (len(y_train) / (3.0 * np.maximum(class_counts, 1.0)))[y_train]

    results: dict[str, dict] = {"tabular": {}, "tabular+embedding": {}}
    fitted: dict[str, dict] = {"tabular": {}, "tabular+embedding": {}}

    for mode, (Xtr, Xva, Xte, Xha) in {
        "tabular": (X_train_tab, X_val_tab, X_test_tab, X_hand_tab),
        "tabular+embedding": (X_train, X_val, X_test, X_hand),
    }.items():
        for name, model in build_models().items():
            started = time.perf_counter()
            if name == "xgboost":
                model.fit(Xtr, y_train, sample_weight=sample_weight)
            else:
                model.fit(Xtr, y_train)
            fit_seconds = time.perf_counter() - started
            val_metrics = evaluate(model, Xva, y_val, name=name)
            test_metrics = evaluate(model, Xte, y_test, name=name)
            hand_metrics = evaluate(model, Xha, y_hand, name=name) if hand else None
            results[mode][name] = {
                "fit_seconds": round(fit_seconds, 2),
                "validation": val_metrics,
                "test": test_metrics,
                "hand_labelled": hand_metrics,
            }
            fitted[mode][name] = model
            print(
                f"{mode:18s} {name:20s} val macroF1 {val_metrics['macro_f1']:.3f} "
                f"test acc {test_metrics['accuracy']:.3f} hand acc "
                f"{(hand_metrics or {}).get('accuracy', float('nan')):.3f}"
            )

    best_mode, best_name = max(
        ((mode, name) for mode in results for name in results[mode]),
        key=lambda pair: results[pair[0]][pair[1]]["validation"]["macro_f1"],
    )
    best_model = fitted[best_mode][best_name]
    print(f"selected: {best_name} [{best_mode}] by validation macro-F1")

    # Tabular-only champion, used when no Sentence-Transformer embedder is available.
    tabular_name = max(results["tabular"], key=lambda n: results["tabular"][n]["validation"]["macro_f1"])
    tabular_model = fitted["tabular"][tabular_name]

    trained_at = datetime.now(tz=timezone.utc).isoformat()
    common = {
        "labels": LABELS,
        "trained_at": trained_at,
        "label_source": "rubric:v1 (synthetic labels from ml/datasets/complexity_rubric.py)",
        "training_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "embedding_model": EMBEDDING_MODEL,
        "seed": SEED,
    }
    joblib.dump(
        {
            **common,
            "estimator": best_model,
            "model_name": best_name,
            "mode": best_mode,
            "embedding_dim": int(emb_train.shape[1]) if best_mode == "tabular+embedding" else None,
            "artifact_file": "complexity_classifier.joblib",
        },
        ARTIFACT_DIR / "complexity_classifier.joblib",
    )
    joblib.dump(
        {
            **common,
            "estimator": tabular_model,
            "model_name": tabular_name,
            "mode": "tabular",
            "embedding_dim": None,
            "artifact_file": "complexity_classifier_tabular.joblib",
        },
        ARTIFACT_DIR / "complexity_classifier_tabular.joblib",
    )
    for name, model in fitted[best_mode].items():
        joblib.dump(
            {**common, "estimator": model, "model_name": name, "mode": best_mode,
             "embedding_dim": int(emb_train.shape[1]) if best_mode == "tabular+embedding" else None,
             "artifact_file": f"complexity_model_{name}.joblib"},
            ARTIFACT_DIR / f"complexity_model_{name}.joblib",
        )

    best_metrics = results[best_mode][best_name]
    plot_confusion(
        best_metrics["test"]["confusion_matrix"],
        ARTIFACT_DIR / "complexity_confusion_matrix.png",
        f"{best_name} ({best_mode}) on test split",
    )

    # Hand-labelled disagreement list: the useful part of the independent check.
    disagreements = []
    if hand:
        hand_matrix = X_hand if best_mode == "tabular+embedding" else X_hand_tab
        predictions = best_model.predict(hand_matrix)
        for row, prediction in zip(hand, predictions):
            predicted_label = LABELS[int(prediction)]
            if predicted_label != row["label"]:
                disagreements.append(
                    {
                        "text": row["text"],
                        "human_label": row["label"],
                        "predicted": predicted_label,
                        "note": row.get("note", ""),
                    }
                )

    metrics = {
        "trained_at": trained_at,
        "dataset": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "labels": "synthetic, rubric:v1",
            "prompts": "real, public corpora + authored (see ml/datasets/data/dataset_card.md)",
        },
        "selected": {"model": best_name, "mode": best_mode,
                     "by": "validation macro-F1"},
        "comparison": results,
        "test": best_metrics["test"],
        "validation": best_metrics["validation"],
        "hand_labelled": {
            "n": len(hand),
            "accuracy": best_metrics["hand_labelled"]["accuracy"] if hand else None,
            "macro_f1": best_metrics["hand_labelled"]["macro_f1"] if hand else None,
            "per_class": best_metrics["hand_labelled"]["per_class"] if hand else None,
            "disagreements": disagreements,
            "caveat": (
                "Labels in this set were assigned by hand without the rubric. It is small "
                f"({len(hand)} prompts), so each item is worth {100 / max(len(hand), 1):.1f} points of accuracy."
            ),
        },
        "tabular_only_champion": {
            "model": tabular_name,
            "test": results["tabular"][tabular_name]["test"],
            "hand_labelled": results["tabular"][tabular_name]["hand_labelled"],
        },
    }
    (ARTIFACT_DIR / "complexity_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("wrote", ARTIFACT_DIR / "complexity_metrics.json")
    print("test:", json.dumps(best_metrics["test"], indent=2))
    if hand:
        print("hand-labelled:", json.dumps(best_metrics["hand_labelled"]["per_class"], indent=2))


if __name__ == "__main__":
    main()
