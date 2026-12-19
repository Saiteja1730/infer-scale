"""Quantization laboratory: Q4_K_M, Q8_0 and F16 of the same checkpoint.

One variable changes between variants: the precision of the weights. The model
family, the tokenizer, the prompts, the decoding parameters, the context size
and the thread count are identical, so a difference in the table is a
difference in precision.

For each variant the lab records what the file costs on disk, what the process
costs in memory, how fast the first token and the following tokens arrive, how
much text it produces per second, and what the precision loss does to quality
(perplexity on a fixed corpus, and a fixed 24-prompt accuracy set).
"""

from __future__ import annotations

import hashlib
import platform
import time
from pathlib import Path
from typing import Any

from lab import capabilities
from lab.client import percentile, stream_chat, summarise
from lab.config import QUANT_MODELS, ExperimentConfig, ModelSpec, REPO_ROOT
from lab.prompts import measurement_prompts
from lab.quality import perplexity, run_quality_set
from lab.server import LlamaServer, ServerSpec, ServerStartError

EXPERIMENT = "quantization"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def environment() -> dict[str, Any]:
    """The machine and the build, so a stored number stays interpretable."""
    import os

    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:  # pragma: no cover - non-Linux
        cpu = platform.processor() or "unknown"
    total_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
                break
    except OSError:  # pragma: no cover - non-Linux
        pass
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "memory_total_mb": round(total_kb / 1024) if total_kb else None,
        "gpu": None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "llamacpp": capabilities.build_info(),
    }


def _variant(model: ModelSpec, config: ExperimentConfig) -> dict[str, Any]:
    """Run one quantization variant end to end."""
    prompts = measurement_prompts()[: config.max_prompts]
    spec = ServerSpec(
        model_path=str(model.path),
        label=f"quant-{model.key}",
        ctx=config.ctx,
        threads=config.threads,
        parallel=1,
    )
    trial: dict[str, Any] = {
        "name": model.quantization,
        "variant": model.key,
        "status": "measured",
        "status_reason": None,
        "config": {**spec.as_dict(), "model": model.as_dict()},
        "metrics": {},
        "evidence": {},
    }
    if not model.exists:
        trial["status"] = "unavailable"
        trial["status_reason"] = f"model file missing: {model.path}"
        return trial

    server: LlamaServer | None = None
    try:
        server = LlamaServer(spec, start_timeout=240.0).start()
        # Warm-up: the first request in a fresh process pays for lazy
        # allocations that no later request pays again.
        stream_chat(
            server.base_url,
            [{"role": "user", "content": "Say hello."}],
            max_tokens=4,
            timeout=config.request_timeout_seconds,
        )
        results = []
        for prompt in prompts:
            for _ in range(config.repeats):
                results.append(
                    stream_chat(
                        server.base_url,
                        prompt.messages,
                        max_tokens=config.max_tokens,
                        temperature=config.temperature,
                        seed=config.seed,
                        cache_prompt=False,
                        timeout=config.request_timeout_seconds,
                    )
                )
        timing = summarise(results)
        prompt_speeds = [
            result.server_timings.get("prompt_per_second")
            for result in results
            if result.server_timings.get("prompt_per_second")
        ]
        quality = run_quality_set(
            server.base_url,
            max_tokens=config.quality_max_tokens,
            limit=config.quality_limit,
            timeout=config.request_timeout_seconds,
        )
        trial["metrics"].update(
            {
                "file_bytes": model.size_bytes,
                "rss_idle_mb": server.rss_idle_mb,
                "rss_peak_mb": server.peak_rss_mb(),
                "load_seconds": server.start_seconds,
                "ttft_ms_p50": timing["ttft_ms_p50"],
                "ttft_ms_p95": timing["ttft_ms_p95"],
                "tpot_ms_p50": timing["tpot_ms_p50"],
                "tpot_ms_p95": timing["tpot_ms_p95"],
                "output_tokens_per_second": timing["output_tokens_per_second"],
                "prompt_tokens_per_second": round(sum(prompt_speeds) / len(prompt_speeds), 1)
                if prompt_speeds
                else None,
                "quality_correct": quality["correct"],
                "quality_total": quality["total"],
                "quality_accuracy": quality["accuracy"],
                "measured_requests": timing["successes"],
            }
        )
        trial["evidence"]["timing"] = timing
        trial["evidence"]["quality_answers"] = quality["answers"]
        trial["evidence"]["sample_completion"] = results[0].text.strip()[:400] if results else None
    except ServerStartError as exc:
        trial["status"] = "unavailable"
        trial["status_reason"] = str(exc)[:400]
        return trial
    finally:
        if server is not None:
            server.stop()

    # Perplexity runs in its own process so it never competes with the server
    # for the one core this box has.
    ppl = perplexity(
        str(model.path),
        ctx=min(config.ctx, 512),
        threads=config.threads,
        corpus_chars=config.ppl_chars,
    )
    trial["evidence"]["perplexity"] = ppl.as_dict()
    if ppl.ok:
        trial["metrics"]["perplexity"] = round(ppl.ppl, 4)
        trial["metrics"]["perplexity_stderr"] = round(ppl.error, 4)
    else:
        trial["metrics"]["perplexity"] = None
        trial["status_reason"] = (trial["status_reason"] or "") + f" perplexity failed: {ppl.error_message}"
    return trial


def _findings(trials: list[dict[str, Any]]) -> list[str]:
    """Plain statements derived from the measured rows, never from expectations."""
    measured = [trial for trial in trials if trial["status"] == "measured" and trial["metrics"]]
    if len(measured) < 2:
        return ["Fewer than two variants could be measured, so no comparison is stated."]
    smallest = min(measured, key=lambda trial: trial["metrics"].get("file_bytes") or 1 << 62)
    fastest = max(measured, key=lambda trial: trial["metrics"].get("output_tokens_per_second") or 0)
    best_ppl = min(
        (trial for trial in measured if trial["metrics"].get("perplexity")),
        key=lambda trial: trial["metrics"]["perplexity"],
        default=None,
    )
    lines = [
        f"Smallest file: {smallest['name']} at {(smallest['metrics']['file_bytes'] or 0) / 1e6:.0f} MB.",
        f"Fastest decode: {fastest['name']} at {fastest['metrics']['output_tokens_per_second']} output tokens/s.",
    ]
    if best_ppl is not None:
        lines.append(
            f"Lowest perplexity: {best_ppl['name']} at {best_ppl['metrics']['perplexity']}."
        )
    q4 = next((trial for trial in measured if trial["variant"] == "q4_k_m"), None)
    f16 = next((trial for trial in measured if trial["variant"] == "fp16"), None)
    if q4 and f16 and q4["metrics"].get("perplexity") and f16["metrics"].get("perplexity"):
        delta = q4["metrics"]["perplexity"] - f16["metrics"]["perplexity"]
        lines.append(
            f"Q4_K_M perplexity is {delta:+.3f} against F16 "
            f"({q4['metrics']['perplexity']} versus {f16['metrics']['perplexity']})."
        )
    return lines


def run(config: ExperimentConfig | None = None) -> dict[str, Any]:
    config = config or ExperimentConfig()
    started = time.time()
    models = [model for model in QUANT_MODELS if not config.only or model.key in config.only]
    trials = [_variant(model, config) for model in models]
    measured = [trial for trial in trials if trial["status"] == "measured"]
    return {
        "experiment": EXPERIMENT,
        "title": "Quantization: Q4_K_M vs Q8_0 vs F16 on CPU",
        "question": (
            "What do Q4, Q8 and F16 of the same checkpoint cost in memory and latency, "
            "and what does the precision loss do to quality?"
        ),
        "backend": "llama.cpp llama-server (CPU, no GPU)",
        "status": "completed" if len(measured) == len(trials) else "partial",
        "started_at": _iso(started),
        "finished_at": _iso(time.time()),
        "config": {
            **config.as_dict(),
            "prompts": "lab/prompts/measurement.json (8 fixed prompts)",
            "quality_set": "lab/prompts/quality.json (24 prompts, greedy)",
            "perplexity_corpus": "lab/prompts/corpus.txt (fixed public-domain slice)",
            "cache_prompt": False,
        },
        "environment": environment(),
        "trials": trials,
        "findings": _findings(trials),
        "notes": (
            "Every number in the metrics is measured on this machine. Perplexity is computed by "
            "llama-perplexity over a fixed 4000-character slice of the corpus at context 256 (the tool "
            "needs at least two context windows of text); the accuracy set is 24 prompts decoded greedily "
            "with the same seed for every variant. File sizes are the GGUF files on disk, resident memory "
            "is the peak sampled from the server process, and a run that could not load is recorded with "
            "its reason instead of a number."
        ),
    }


def _iso(epoch: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()
