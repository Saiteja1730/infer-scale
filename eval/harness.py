"""Run the quality evaluation against real models on this machine.

The harness starts a fresh ``llama-server`` per configuration (a quantization is
a start-up flag, so a shared process would carry one variant's state into the
next), sends every dataset item as a plain chat request, records what came back
and how long it took, and scores the answers with :mod:`eval.scoring`.

Three properties the design keeps on purpose:

* **Resumable.** Each answered item is appended to
  ``eval/results/partial/<config>.json`` immediately. A run that is interrupted
  loses at most one item, which matters when a configuration takes twenty
  minutes on one core.
* **Measured, never inferred.** TTFT and end-to-end latency are timed at the
  client around the HTTP stream; tokens come from the server's own usage
  counters; memory is the server process's peak RSS read from ``/proc``. A
  configuration that cannot run records an error for the item instead of a
  number.
* **No prompt cache between items.** ``cache_prompt`` is off, so each item is
  prefilled from scratch and one item's latency is not flattered by the
  previous item's prefix.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from eval.scoring import ItemScore, attach_similarity, score_item
from lab.client import stream_chat
from lab.config import QUANT_MODELS, ModelSpec, llama_binary
from lab.server import LlamaServer, ServerSpec

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
PARTIAL_DIR = RESULTS_DIR / "partial"
DATASET_PATH = EVAL_DIR / "datasets" / "quality_v1.jsonl"

CATEGORIES = ("factual", "reasoning", "coding", "math", "json", "grounded")


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def dataset_digest(path: Path = DATASET_PATH) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment() -> dict[str, Any]:
    """The facts a stored score needs to stay comparable."""
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:  # pragma: no cover - non-Linux
        pass
    total_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
                break
    except OSError:  # pragma: no cover - non-Linux
        pass
    llama_version = "not installed on this machine"
    try:
        llama_version = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [str(llama_binary("llama-cli")), "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout.strip().splitlines()[0]
    except (Exception, SystemExit):  # noqa: BLE001 - the version is nice to have
        # llama_binary() exits when the build is absent, and CI has no build.
        # Recording "not installed" is honest and keeps this function total.
        pass
    return {
        "captured_at": _utcnow(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "memory_total_mb": round(total_kb / 1024) if total_kb else None,
        "gpu": "none: the harness does not detect a CUDA device on this machine",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "llama_cpp": llama_version,
        "backend": "llama.cpp llama-server, OpenAI-compatible /v1/chat/completions",
    }


@dataclass
class GenerationSettings:
    """What every request used. One object, stored with the results."""

    temperature: float = 0.0
    seed: int = 0
    ctx: int = 1024
    threads: int = 1
    max_tokens_cap: int = 192
    timeout_seconds: float = 300.0
    cache_prompt: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "seed": self.seed,
            "ctx": self.ctx,
            "threads": self.threads,
            "max_tokens_cap": self.max_tokens_cap,
            "timeout_seconds": self.timeout_seconds,
            "cache_prompt": self.cache_prompt,
            "system_prompt": None,
        }


def _partial_path(config_key: str) -> Path:
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    return PARTIAL_DIR / f"{config_key}.json"


def load_partial(config_key: str) -> dict[str, Any]:
    path = _partial_path(config_key)
    if not path.is_file():
        return {"config_key": config_key, "items": []}
    return json.loads(path.read_text())


def save_partial(config_key: str, payload: dict[str, Any]) -> None:
    path = _partial_path(config_key)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def run_config(
    spec: ModelSpec,
    items: list[dict[str, Any]],
    settings: GenerationSettings,
    *,
    on_item: Callable[[str, dict[str, Any]], None] | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    """Answer every item with one model configuration, resuming where it stopped."""
    partial = {"config_key": spec.key, "items": []} if fresh else load_partial(spec.key)
    done = {row["item_id"] for row in partial["items"]}
    remaining = [item for item in items if item["id"] not in done]

    if not spec.exists:
        payload = {
            "config_key": spec.key,
            "model": spec.label,
            "quantization": spec.quantization,
            "status": "unavailable",
            "status_reason": f"model file missing: {spec.filename}",
            "items": partial["items"],
        }
        return payload

    payload: dict[str, Any] = {
        "config_key": spec.key,
        "model": spec.label,
        "quantization": spec.quantization,
        "model_file": spec.filename,
        "model_size_bytes": spec.size_bytes,
        "started_at": _utcnow(),
        "settings": settings.as_dict(),
        "status": "running",
        "items": partial["items"],
    }
    if not remaining:
        payload["status"] = "completed"
        payload["finished_at"] = _utcnow()
        return payload

    server_spec = ServerSpec(
        model_path=str(spec.path),
        label=spec.label,
        ctx=settings.ctx,
        threads=settings.threads,
        parallel=1,
        no_warmup=False,
    )
    load_started = time.perf_counter()
    with LlamaServer(server_spec, log_dir=RESULTS_DIR / "logs") as server:
        payload["load_seconds"] = round(time.perf_counter() - load_started, 2)
        base_url = f"http://127.0.0.1:{server.port}"
        for item in remaining:
            max_tokens = min(int(item.get("max_tokens") or 64), settings.max_tokens_cap)
            result = stream_chat(
                base_url,
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=max_tokens,
                temperature=settings.temperature,
                seed=settings.seed,
                cache_prompt=settings.cache_prompt,
                timeout=settings.timeout_seconds,
            )
            row = {
                "item_id": item["id"],
                "category": item["category"],
                "answer": result.text,
                "ttft_ms": None if result.ttft_ms is None else round(result.ttft_ms, 1),
                "latency_ms": None if result.total_ms is None else round(result.total_ms, 1),
                "completion_tokens": result.completion_tokens or result.tokens,
                "tokens_per_second": (
                    round(result.tokens / (result.total_ms / 1000.0), 3)
                    if result.total_ms and result.tokens
                    else None
                ),
                "error": result.error,
                "answered_at": _utcnow(),
            }
            payload["items"].append(row)
            save_partial(spec.key, payload)
            if on_item is not None:
                on_item(spec.key, row)
        payload["peak_rss_mb"] = (
            round(server.peak_rss_mb(), 1) if server.peak_rss_mb() else None
        )

    payload["status"] = "completed"
    payload["finished_at"] = _utcnow()
    save_partial(spec.key, payload)
    return payload


# --- scoring ----------------------------------------------------------


def score_config(
    payload: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    embedder=None,
) -> dict[str, Any]:
    """Score one configuration's answers and aggregate them."""
    by_id = {item["id"]: item for item in items}
    answers = {row["item_id"]: row.get("answer") or "" for row in payload["items"]}
    scores: list[ItemScore] = []
    for row in payload["items"]:
        item = by_id.get(row["item_id"])
        if item is None:
            continue
        scores.append(score_item(item, row.get("answer") or ""))
    attach_similarity(scores, by_id, answers, embedder)

    latencies = [row["latency_ms"] for row in payload["items"] if row.get("latency_ms")]
    ttfts = [row["ttft_ms"] for row in payload["items"] if row.get("ttft_ms")]
    tps = [row["tokens_per_second"] for row in payload["items"] if row.get("tokens_per_second")]
    tokens = [row.get("completion_tokens") or 0 for row in payload["items"]]

    def aggregate(selected: list[ItemScore]) -> dict[str, Any]:
        if not selected:
            return {"items": 0}
        correct = sum(1 for score in selected if score.correct)
        similarities = [
            score.semantic_similarity
            for score in selected
            if score.semantic_similarity is not None
        ]
        exact = [score for score in selected if score.exact_match is not None]
        json_items = [score for score in selected if score.json_valid is not None]
        grounded_items = [score for score in selected if score.grounded is not None]
        return {
            "items": len(selected),
            "correct": correct,
            "accuracy": round(correct / len(selected), 4),
            "mean_partial_score": round(
                sum(score.score for score in selected) / len(selected), 4
            ),
            "exact_match_rate": (
                round(sum(1 for score in exact if score.exact_match) / len(exact), 4)
                if exact
                else None
            ),
            "json_valid_rate": (
                round(sum(1 for score in json_items if score.json_valid) / len(json_items), 4)
                if json_items
                else None
            ),
            "grounded_rate": (
                round(sum(1 for score in grounded_items if score.grounded) / len(grounded_items), 4)
                if grounded_items
                else None
            ),
            "mean_semantic_similarity": (
                round(sum(similarities) / len(similarities), 4) if similarities else None
            ),
        }

    by_category = {
        category: aggregate([score for score in scores if score.category == category])
        for category in CATEGORIES
    }
    failures = [
        {
            "item_id": score.item_id,
            "category": score.category,
            "checks": [check.to_dict() for check in score.checks],
        }
        for score in scores
        if not score.correct
    ]

    return {
        "config_key": payload["config_key"],
        "model": payload.get("model"),
        "quantization": payload.get("quantization"),
        "model_size_bytes": payload.get("model_size_bytes"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "load_seconds": payload.get("load_seconds"),
        "overall": aggregate(scores),
        "by_category": by_category,
        "latency": {
            "ttft_p50_ms": _percentile(ttfts, 50),
            "ttft_p95_ms": _percentile(ttfts, 95),
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "tokens_per_second_mean": round(sum(tps) / len(tps), 3) if tps else None,
            "completion_tokens_total": sum(tokens),
            "items_with_latency": len(latencies),
        },
        "failures": failures,
        "answers": answers,
        "timings": {
            row["item_id"]: {
                "ttft_ms": row.get("ttft_ms"),
                "latency_ms": row.get("latency_ms"),
                "completion_tokens": row.get("completion_tokens"),
                "tokens_per_second": row.get("tokens_per_second"),
            }
            for row in payload["items"]
        },
        "scores": [score.to_dict() for score in scores],
    }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100) * (len(ordered) - 1)))))
    return round(ordered[index], 1)


def build_summary(scored: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-configuration summary: quality against latency and memory."""
    comparison = []
    for entry in scored:
        overall = entry["overall"]
        latency = entry["latency"]
        accuracy = overall.get("accuracy")
        p50 = latency.get("latency_p50_ms")
        comparison.append(
            {
                "config_key": entry["config_key"],
                "quantization": entry.get("quantization"),
                "accuracy": accuracy,
                "correct": overall.get("correct"),
                "items": overall.get("items"),
                "mean_semantic_similarity": overall.get("mean_semantic_similarity"),
                "latency_p50_ms": p50,
                "ttft_p50_ms": latency.get("ttft_p50_ms"),
                "tokens_per_second_mean": latency.get("tokens_per_second_mean"),
                "peak_rss_mb": entry.get("peak_rss_mb"),
                "model_size_bytes": entry.get("model_size_bytes"),
                # Seconds of latency per correct answer: the trade a person
                # actually makes when they pick a quantization.
                "seconds_per_correct_answer": (
                    round(p50 / 1000.0 / accuracy, 3) if p50 and accuracy else None
                ),
            }
        )
    return {
        "comparison": comparison,
        "categories": list(CATEGORIES),
        "item_count": len(items),
        "dataset_digest": dataset_digest(),
    }


def findings(scored: list[dict[str, Any]], summary: dict[str, Any]) -> list[str]:
    """Plain statements the report and the dashboard both use."""
    lines: list[str] = []
    comparison = [row for row in summary["comparison"] if row["accuracy"] is not None]
    if comparison:
        best = max(comparison, key=lambda row: (row["accuracy"] or 0, -(row["latency_p50_ms"] or 0)))
        lines.append(
            f"Highest accuracy: {best['quantization']} at {best['accuracy']:.3f} "
            f"({best['correct']}/{best['items']} items), median latency "
            f"{best['latency_p50_ms']} ms."
        )
        fastest = min(
            (row for row in comparison if row["latency_p50_ms"]),
            key=lambda row: row["latency_p50_ms"],
            default=None,
        )
        if fastest and fastest["config_key"] != best["config_key"]:
            lines.append(
                f"Fastest configuration: {fastest['quantization']} at "
                f"{fastest['latency_p50_ms']} ms median with accuracy "
                f"{fastest['accuracy']:.3f}."
            )
    for entry in scored:
        by_category = entry["by_category"]
        weakest = min(
            (
                (category, values["accuracy"])
                for category, values in by_category.items()
                if values.get("items")
            ),
            key=lambda pair: pair[1],
            default=None,
        )
        strongest = max(
            (
                (category, values["accuracy"])
                for category, values in by_category.items()
                if values.get("items")
            ),
            key=lambda pair: pair[1],
            default=None,
        )
        if weakest and strongest:
            lines.append(
                f"{entry['quantization']}: strongest category {strongest[0]} "
                f"({strongest[1]:.2f}), weakest {weakest[0]} ({weakest[1]:.2f})."
            )
    similarities = [
        entry["overall"].get("mean_semantic_similarity")
        for entry in scored
        if entry["overall"].get("mean_semantic_similarity") is not None
    ]
    accuracies = [
        entry["overall"].get("accuracy") for entry in scored if entry["overall"].get("accuracy")
    ]
    if similarities and accuracies:
        lines.append(
            "Mean semantic similarity sits at "
            f"{sum(similarities) / len(similarities):.3f} while exact accuracy is "
            f"{sum(accuracies) / len(accuracies):.3f}: the two disagree, which is exactly why "
            "similarity is reported but never used as a correctness verdict."
        )
    return lines


def build_run_payload(
    scored: list[dict[str, Any]],
    items: list[dict[str, Any]],
    settings: GenerationSettings,
    *,
    label: str,
    external_id: str,
) -> dict[str, Any]:
    summary = build_summary(scored, items)
    results: list[dict[str, Any]] = []
    by_item = {item["id"]: item for item in items}
    for entry in scored:
        for score in entry["scores"]:
            item = by_item[score["item_id"]]
            results.append(
                {
                    "config_key": entry["config_key"],
                    "model": entry.get("model"),
                    "quantization": entry.get("quantization"),
                    "item_id": score["item_id"],
                    "category": score["category"],
                    "difficulty": item.get("difficulty"),
                    "prompt": item["prompt"],
                    "expected": item.get("expected"),
                    "answer": entry.get("answers", {}).get(score["item_id"]) or None,
                    "ttft_ms": entry.get("timings", {}).get(score["item_id"], {}).get("ttft_ms"),
                    "latency_ms": entry.get("timings", {})
                    .get(score["item_id"], {})
                    .get("latency_ms"),
                    "completion_tokens": entry.get("timings", {})
                    .get(score["item_id"], {})
                    .get("completion_tokens"),
                    "tokens_per_second": entry.get("timings", {})
                    .get(score["item_id"], {})
                    .get("tokens_per_second"),
                    "correct": score["correct"],
                    "score": score["score"],
                    "exact_match": score["exact_match"],
                    "json_valid": score["json_valid"],
                    "grounded": score["grounded"],
                    "semantic_similarity": score["semantic_similarity"],
                    "checks": [
                        {
                            "name": check["name"],
                            "passed": check["passed"],
                            "detail": (check.get("detail") or None),
                        }
                        for check in score["checks"]
                    ],
                }
            )
    return {
        "external_id": external_id,
        "label": label,
        "suite": "quality_v1",
        "dataset_digest": summary["dataset_digest"],
        "status": "completed",
        "started_at": None,
        "finished_at": _utcnow(),
        "config": {
            "dataset": DATASET_PATH.name,
            "items": len(items),
            "categories": list(CATEGORIES),
            "generation": settings.as_dict(),
            "scoring": {
                "correctness": "rule-based checks per item (contains/regex/numeric/json/grounded)",
                "exact_match": "normalized string equality, reported separately",
                "semantic_similarity": "all-MiniLM-L6-v2 cosine, reported but never used as a verdict",
                "json_schema": "harness validator: type, required, properties, items, enum, min/maxItems",
            },
            "configurations": [entry["config_key"] for entry in scored],
        },
        "environment": environment(),
        "summary": summary,
        "findings": findings(scored, summary),
        "notes": (
            "Measured on the build machine (one vCPU, no GPU) with llama.cpp. "
            "Serving cost is not reported: there is no cloud spend on local hardware, "
            "and inventing a per-token price would be fiction."
        ),
        "results": results,
    }


def write_results(name: str, payload: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return path


def configs_by_key(keys: list[str] | None) -> list[ModelSpec]:
    available = {spec.key: spec for spec in QUANT_MODELS}
    if not keys:
        return list(QUANT_MODELS)
    selected: list[ModelSpec] = []
    for key in keys:
        spec = available.get(key)
        if spec is None:
            raise SystemExit(f"Unknown configuration '{key}'. Known: {sorted(available)}")
        selected.append(spec)
    return selected


@dataclass
class HarnessReport:
    """Everything one evaluation run produced, in one object."""

    payload: dict[str, Any] = field(default_factory=dict)
    scored: list[dict[str, Any]] = field(default_factory=list)
