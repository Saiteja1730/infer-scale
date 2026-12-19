"""Optimization experiments, each one only where the backend really supports it.

Every experiment follows the same rule: start a fresh server with the variant's
flags, drive real requests through it, record what came back, and if the
backend cannot do the thing, say so with the evidence (a missing flag, a
refusal in the log, a device list with no GPU) instead of inventing a number.

``llama.cpp`` owns most of these mechanisms. InferScale's job is to expose the
ones a gateway should expose, to know which ones it delegates, and to document
the rest honestly; the capability matrix in ``app/lab/internals.py`` is the
single place that says which is which.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from lab import capabilities
from lab.arch import read_architecture
from lab.client import percentile, run_concurrent, stream_chat, summarise
from lab.config import QUANT_MODELS, SPEC_DRAFT, SPEC_TARGET, ExperimentConfig
from lab.prompts import corpus_path, long_prefix, measurement_prompts
from lab.quantization import environment
from lab.server import LlamaServer, ServerSpec, ServerStartError

Q4 = QUANT_MODELS[0]
PREFIX_QUESTIONS = [
    "Who follows the White Rabbit down the hole?",
    "What does Alice find on the table with a label?",
    "How does Alice feel at the start of the story?",
    "What is the first thing Alice sees in the dark hall?",
    "Why does Alice drink from the bottle?",
    "What happens to Alice's size after she eats the cake?",
]


def _r(value: float | None, digits: int = 1) -> float | None:
    """Round only a real measurement; None stays None."""
    return None if value is None else round(value, digits)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _payload(
    key: str,
    title: str,
    question: str,
    trials: list[dict[str, Any]],
    *,
    config: dict[str, Any],
    findings: list[str],
    notes: str,
    started: float,
    backend: str = "llama.cpp llama-server (CPU, no GPU)",
    status: str | None = None,
) -> dict[str, Any]:
    measured = [trial for trial in trials if trial["status"] == "measured"]
    if status is None:
        status = "completed" if measured and len(measured) == len(trials) else ("partial" if measured else "unavailable")
    return {
        "experiment": key,
        "title": title,
        "question": question,
        "backend": backend,
        "status": status,
        "started_at": _iso(started),
        "finished_at": _iso(time.time()),
        "config": config,
        "environment": environment(),
        "trials": trials,
        "findings": findings,
        "notes": notes,
    }


def _trial(name: str, variant: str, spec: ServerSpec) -> dict[str, Any]:
    return {
        "name": name,
        "variant": variant,
        "status": "measured",
        "status_reason": None,
        "config": spec.as_dict(),
        "metrics": {},
        "evidence": {},
    }


def _unavailable(trial: dict[str, Any], reason: str, status: str = "unavailable") -> dict[str, Any]:
    trial["status"] = status
    trial["status_reason"] = reason[:600]
    return trial


def _timing_metrics(results: list[Any]) -> dict[str, Any]:
    timing = summarise(results)
    return {
        "requests": timing["successes"],
        "ttft_ms_p50": timing["ttft_ms_p50"],
        "ttft_ms_p95": timing["ttft_ms_p95"],
        "tpot_ms_p50": timing["tpot_ms_p50"],
        "output_tokens_per_second": timing["output_tokens_per_second"],
        "cache_reused_tokens_mean": timing["cache_reused_tokens_mean"],
        "errors": timing["errors"],
    }


# --------------------------------------------------------------------------
# 1. Prefix caching
# --------------------------------------------------------------------------
def prefix_cache(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Does reusing the common prefix of a prompt actually save prefill time?

    The same ~600-token document is put in front of six different questions. With
    ``cache_prompt`` the server keeps the prefix in the slot's KV cache and only
    processes the question; without it, every request re-reads the document.
    """
    config = config or ExperimentConfig()
    started = time.time()
    prefix = long_prefix(2600)
    trials: list[dict[str, Any]] = []
    for enabled in (False, True):
        spec = ServerSpec(
            model_path=str(Q4.path),
            label=f"prefix-cache-{'on' if enabled else 'off'}",
            ctx=2048,
            threads=config.threads,
            parallel=1,
        )
        trial = _trial("cache_prompt on" if enabled else "cache_prompt off", "on" if enabled else "off", spec)
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec).start()
            # Warm-up request on the same prefix so a cold allocation is not
            # counted as a cache miss in either variant.
            stream_chat(
                server.base_url,
                [{"role": "user", "content": f"{prefix}\n\nQuestion: {PREFIX_QUESTIONS[0]}"}],
                max_tokens=8,
                cache_prompt=True,
                timeout=config.request_timeout_seconds,
            )
            results = []
            for question in PREFIX_QUESTIONS:
                results.append(
                    stream_chat(
                        server.base_url,
                        [{"role": "user", "content": f"{prefix}\n\nQuestion: {question}"}],
                        max_tokens=32,
                        temperature=0.0,
                        seed=0,
                        cache_prompt=enabled,
                        timeout=config.request_timeout_seconds,
                    )
                )
            prompt_ms = [
                result.server_timings.get("prompt_ms")
                for result in results
                if result.server_timings.get("prompt_ms") is not None
            ]
            prompt_tokens = [
                result.prompt_tokens for result in results if result.prompt_tokens is not None
            ]
            trial["metrics"].update(
                {
                    **_timing_metrics(results),
                    "rss_idle_mb": server.rss_idle_mb,
                    "prompt_ms_p50": round(percentile(prompt_ms, 0.5), 1) if prompt_ms else None,
                    "prompt_tokens_mean": round(sum(prompt_tokens) / len(prompt_tokens), 1)
                    if prompt_tokens
                    else None,
                }
            )
            trial["evidence"]["per_request"] = [result.as_dict() for result in results]
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    off = next((trial for trial in trials if trial["variant"] == "off"), None)
    on = next((trial for trial in trials if trial["variant"] == "on"), None)
    findings: list[str] = []
    if off and on and off["metrics"].get("ttft_ms_p50") and on["metrics"].get("ttft_ms_p50"):
        saved = off["metrics"]["ttft_ms_p50"] - on["metrics"]["ttft_ms_p50"]
        ratio = off["metrics"]["ttft_ms_p50"] / on["metrics"]["ttft_ms_p50"]
        findings.append(
            f"Median time to first token falls from {off['metrics']['ttft_ms_p50']:.0f} ms to "
            f"{on['metrics']['ttft_ms_p50']:.0f} ms ({ratio:.1f}x faster, {saved:.0f} ms saved per request)."
        )
        findings.append(
            f"The server reported {on['metrics'].get('cache_reused_tokens_mean')} reused prefix tokens "
            f"per request with caching on, against {off['metrics'].get('cache_reused_tokens_mean')} with it off."
        )
    return _payload(
        "prefix_cache",
        "Prefix caching on versus off",
        "Does keeping the shared prompt prefix in the KV cache remove repeated prefill work?",
        trials,
        config={
            **config.as_dict(),
            "shared_prefix_chars": len(prefix),
            "questions": len(PREFIX_QUESTIONS),
            "max_tokens": 32,
            "ctx": 2048,
        },
        findings=findings,
        notes=(
            "cache_prompt is llama.cpp's own prompt cache in the slot's KV cache. It is not the "
            "gateway's response cache: the gateway cache returns a stored answer without running the "
            "model at all, while this reuses attention state and still generates fresh tokens."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 2. KV cache quantization
# --------------------------------------------------------------------------
def kv_cache_quantization(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """What do q8_0 and q4_0 KV caches cost in memory and buy in speed?"""
    config = config or ExperimentConfig()
    started = time.time()
    ctx = 8192
    arch = read_architecture(str(Q4.path))
    trials: list[dict[str, Any]] = []
    variants = [
        ("f16 KV", "f16", "f16"),
        ("q8_0 KV", "q8_0", "q8_0"),
        ("q4_0 KV", "q4_0", "q4_0"),
    ]
    prompts = measurement_prompts()[:4]
    for name, type_k, type_v in variants:
        spec = ServerSpec(
            model_path=str(Q4.path),
            label=f"kv-{type_k}",
            ctx=ctx,
            threads=config.threads,
            parallel=1,
            cache_type_k=type_k,
            cache_type_v=type_v,
            # Quantized V cache needs flash attention in llama.cpp, so every
            # variant runs with it on and only the cache type changes.
            flash_attn="on",
        )
        trial = _trial(name, type_k, spec)
        if arch is not None:
            trial["metrics"]["kv_cache_theoretical_mb"] = round(
                arch.kv_bytes(ctx, type_k, type_v) / (1024 * 1024), 1
            )
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec).start()
            stream_chat(
                server.base_url,
                [{"role": "user", "content": "Say hello."}],
                max_tokens=4,
                timeout=config.request_timeout_seconds,
            )
            results = [
                stream_chat(
                    server.base_url,
                    prompt.messages,
                    max_tokens=32,
                    temperature=0.0,
                    seed=0,
                    cache_prompt=False,
                    timeout=config.request_timeout_seconds,
                )
                for prompt in prompts
            ]
            trial["metrics"].update(
                {
                    **_timing_metrics(results),
                    "rss_idle_mb": server.rss_idle_mb,
                    "rss_peak_mb": server.peak_rss_mb(),
                }
            )
            trial["evidence"]["sample_completion"] = results[0].text.strip()[:200]
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    baseline = next((trial for trial in trials if trial["variant"] == "f16"), None)
    if baseline and baseline["metrics"].get("rss_idle_mb"):
        for trial in trials:
            rss = trial["metrics"].get("rss_idle_mb")
            if rss:
                trial["metrics"]["rss_delta_vs_f16_mb"] = round(rss - baseline["metrics"]["rss_idle_mb"], 1)

    findings: list[str] = []
    measured = [trial for trial in trials if trial["status"] == "measured"]
    if len(measured) >= 2 and baseline:
        best = min(measured, key=lambda trial: trial["metrics"].get("rss_idle_mb") or 1 << 62)
        findings.append(
            f"Resident memory at context {ctx}: {baseline['metrics']['rss_idle_mb']} MB with an f16 KV cache, "
            f"{best['metrics']['rss_idle_mb']} MB with {best['name']}."
        )
        f16_tpot = baseline["metrics"].get("tpot_ms_p50")
        for trial in measured:
            if trial is baseline or not f16_tpot:
                continue
            tpot = trial["metrics"].get("tpot_ms_p50")
            if tpot:
                findings.append(
                    f"{trial['name']}: {tpot} ms per output token against {f16_tpot} ms at f16 "
                    f"({(tpot / f16_tpot - 1) * 100:+.1f}%)."
                )
    return _payload(
        "kv_cache_quantization",
        "KV cache quantization: f16 vs q8_0 vs q4_0",
        "How much memory does a quantized KV cache save at a fixed context, and what does it cost in decode speed?",
        trials,
        config={
            **config.as_dict(),
            "ctx": ctx,
            "cache_types": [variant[1] for variant in variants],
            "flash_attention": "on (required for a quantized V cache)",
            "architecture": arch.as_dict() if arch else None,
        },
        findings=findings,
        notes=(
            "The KV cache figure is theoretical (layers x context x KV heads x head dim x bytes per element, "
            "including the block overhead of each quantized type); the resident-set figure is measured. "
            "The difference between them is what the rest of the process costs."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 3. Speculative decoding
# --------------------------------------------------------------------------
def speculative_decoding(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """A small draft model proposes tokens; the target model checks them.

    The point of the experiment is not that it works in principle but what it
    does on one CPU core, where the draft model competes with the target for the
    same core.
    """
    config = config or ExperimentConfig()
    started = time.time()
    prompts = measurement_prompts()[:3]
    trials: list[dict[str, Any]] = []
    variants = [
        ("target only", "baseline", None, None),
        ("draft Qwen2.5-0.5B, 4 tokens", "draft-simple", str(SPEC_DRAFT.path), 4),
        ("ngram lookup, no draft model", "ngram-simple", None, None),
    ]
    for name, spec_type, draft_path, draft_max in variants:
        spec = ServerSpec(
            model_path=str(SPEC_TARGET.path),
            label=f"spec-{spec_type}",
            ctx=512,
            threads=config.threads,
            parallel=1,
            draft_model=draft_path,
            draft_max=draft_max,
            spec_type=spec_type if spec_type != "baseline" else None,
        )
        trial = _trial(name, spec_type, spec)
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec, start_timeout=240.0).start()
            stream_chat(
                server.base_url,
                [{"role": "user", "content": "Say hello."}],
                max_tokens=4,
                timeout=config.request_timeout_seconds,
            )
            results = [
                stream_chat(
                    server.base_url,
                    prompt.messages,
                    max_tokens=32,
                    temperature=0.0,
                    seed=0,
                    cache_prompt=False,
                    timeout=config.request_timeout_seconds,
                )
                for prompt in prompts
            ]
            drafted = [
                result.server_timings.get("draft_n")
                for result in results
                if result.server_timings.get("draft_n") is not None
            ]
            accepted = [
                result.server_timings.get("draft_n_accepted")
                for result in results
                if result.server_timings.get("draft_n_accepted") is not None
            ]
            trial["metrics"].update(
                {
                    **_timing_metrics(results),
                    "rss_idle_mb": server.rss_idle_mb,
                    "draft_tokens": sum(drafted) if drafted else None,
                    "draft_accepted": sum(accepted) if accepted else None,
                    "acceptance_rate": round(sum(accepted) / sum(drafted), 3)
                    if drafted and sum(drafted)
                    else None,
                }
            )
            trial["evidence"]["per_request"] = [result.as_dict() for result in results]
            trial["evidence"]["sample_completion"] = results[0].text.strip()[:200]
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    baseline = next((trial for trial in trials if trial["variant"] == "baseline"), None)
    if baseline and baseline["metrics"].get("output_tokens_per_second"):
        for trial in trials:
            tps = trial["metrics"].get("output_tokens_per_second")
            if tps and trial is not baseline:
                trial["metrics"]["speedup_vs_target_only"] = round(
                    tps / baseline["metrics"]["output_tokens_per_second"], 3
                )

    findings: list[str] = []
    if baseline and baseline["metrics"].get("output_tokens_per_second"):
        base = baseline["metrics"]["output_tokens_per_second"]
        findings.append(f"Target model alone: {base} output tokens/s on this CPU.")
        for trial in trials:
            if trial is baseline or trial["status"] != "measured":
                continue
            tps = trial["metrics"].get("output_tokens_per_second")
            if not tps:
                continue
            line = f"{trial['name']}: {tps} tokens/s ({tps / base:.2f}x)"
            if trial["metrics"].get("acceptance_rate") is not None:
                line += f", draft acceptance {trial['metrics']['acceptance_rate'] * 100:.0f}%"
            findings.append(line + ".")
        if any(
            (trial["metrics"].get("speedup_vs_target_only") or 1) < 1
            for trial in trials
            if trial["status"] == "measured" and trial is not baseline
        ):
            findings.append(
                "On one CPU core the draft model's work is not free: it competes with the target "
                "model for the same core, so a high acceptance rate does not translate into a speedup here."
            )
    return _payload(
        "speculative_decoding",
        "Speculative decoding on one CPU core",
        "Does speculative decoding speed up decode when the draft model runs on the same single core as the target?",
        trials,
        config={
            **config.as_dict(),
            "target": SPEC_TARGET.as_dict(),
            "draft": SPEC_DRAFT.as_dict(),
            "ctx": 512,
            "max_tokens": 48,
            "spec_types": ["draft-simple", "ngram-simple"],
        },
        findings=findings,
        notes=(
            "Acceptance comes from llama.cpp's own per-request counters (draft_n, draft_n_accepted). "
            "This build needs an explicit --spec-type; without one it silently runs without speculation, "
            "which the first probe caught because the slot reported speculative=false."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 4. Continuous batching
# --------------------------------------------------------------------------
def continuous_batching(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Four simultaneous requests: serialised on one slot, or batched across four?"""
    config = config or ExperimentConfig()
    started = time.time()
    prompts = measurement_prompts()[:4]
    per_slot_ctx = 2048
    trials: list[dict[str, Any]] = []
    for slots in (1, 4):
        spec = ServerSpec(
            model_path=str(Q4.path),
            label=f"batch-np{slots}",
            ctx=per_slot_ctx * slots,
            threads=config.threads,
            parallel=slots,
        )
        trial = _trial(f"{slots} slot{'s' if slots > 1 else ''}", f"parallel={slots}", spec)
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec).start()
            stream_chat(
                server.base_url,
                [{"role": "user", "content": "Say hello."}],
                max_tokens=4,
                timeout=config.request_timeout_seconds,
            )
            results, wall_ms = asyncio.run(
                run_concurrent(
                    server.base_url,
                    [prompt.messages for prompt in prompts],
                    max_tokens=32,
                    timeout=config.request_timeout_seconds,
                )
            )
            timing = summarise(results)
            trial["metrics"].update(
                {
                    "slots": slots,
                    "ctx_per_slot": per_slot_ctx,
                    "requests": timing["successes"],
                    "wall_ms": round(wall_ms, 1),
                    "ttft_ms_p50": timing["ttft_ms_p50"],
                    "ttft_ms_p95": timing["ttft_ms_p95"],
                    "total_ms_p50": _r(percentile([r.total_ms for r in results if r.total_ms], 0.5)),
                    "total_ms_p95": _r(percentile([r.total_ms for r in results if r.total_ms], 0.95)),
                    "tokens": timing["tokens"],
                    "aggregate_tokens_per_second": round(timing["tokens"] / (wall_ms / 1000), 2)
                    if wall_ms
                    else None,
                }
            )
            trial["evidence"]["per_request"] = [result.as_dict() for result in results]
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    single = next((trial for trial in trials if trial["variant"] == "parallel=1"), None)
    multi = next((trial for trial in trials if trial["variant"] == "parallel=4"), None)
    findings: list[str] = []
    if single and multi and single["metrics"].get("wall_ms") and multi["metrics"].get("wall_ms"):
        speedup = single["metrics"]["wall_ms"] / multi["metrics"]["wall_ms"]
        findings.append(
            f"Four requests take {single['metrics']['wall_ms']:.0f} ms wall clock on one slot and "
            f"{multi['metrics']['wall_ms']:.0f} ms across four slots ({speedup:.2f}x)."
        )
        findings.append(
            f"Aggregate throughput goes from {single['metrics']['aggregate_tokens_per_second']} to "
            f"{multi['metrics']['aggregate_tokens_per_second']} output tokens/s."
        )
        findings.append(
            f"Per-request p95 time to first token goes from {single['metrics']['ttft_ms_p95']} ms to "
            f"{multi['metrics']['ttft_ms_p95']} ms."
        )
        if speedup >= 1.05:
            findings.append("On this machine the slots share one core, and batching still cut the wall clock.")
        else:
            findings.append(
                "On this machine the slots share one core, so batching did not cut the wall clock: it spread "
                "the same work more evenly across the four requests instead of adding throughput."
            )
    return _payload(
        "continuous_batching",
        "Continuous batching across parallel slots",
        "What does llama.cpp's multi-slot continuous batching do for four simultaneous requests on one CPU core?",
        trials,
        config={
            **config.as_dict(),
            "ctx_per_slot": per_slot_ctx,
            "requests": len(prompts),
            "max_tokens": 32,
        },
        findings=findings,
        notes=(
            "llama.cpp splits one context across slots (-np), so the 4-slot variant runs with a 4x larger "
            "context to give each slot the same 2048 tokens. Batching shares the compute of prompt "
            "processing and decode across slots; on a single core that sharing is what the numbers show."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 5. Chunked prefill
# --------------------------------------------------------------------------
def chunked_prefill(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Prefill happens in chunks bounded by the micro-batch size.

    llama.cpp has no vLLM-style chunked-prefill scheduler flag: it always feeds
    prompt tokens in ``n_ubatch`` chunks. What an operator can change is the
    chunk size, and this measures what that changes for a long prompt and for
    short requests that arrive while it is being processed.
    """
    config = config or ExperimentConfig()
    started = time.time()
    long_prompt = corpus_path().read_text(encoding="utf-8")[:5200]
    long_messages = [
        {"role": "user", "content": f"Summarise this text in two sentences.\n\n{long_prompt}"}
    ]
    short_messages = [prompt.messages for prompt in measurement_prompts()[:2]]
    trials: list[dict[str, Any]] = []
    for ubatch in (512, 128):
        spec = ServerSpec(
            model_path=str(Q4.path),
            label=f"chunk-ub{ubatch}",
            ctx=8192,
            threads=config.threads,
            parallel=4,
            batch=2048,
            ubatch=ubatch,
        )
        trial = _trial(f"micro-batch {ubatch}", f"ubatch={ubatch}", spec)
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec).start()
            stream_chat(
                server.base_url,
                [{"role": "user", "content": "Say hello."}],
                max_tokens=4,
                timeout=config.request_timeout_seconds,
            )
            solo = stream_chat(
                server.base_url,
                long_messages,
                max_tokens=24,
                temperature=0.0,
                seed=0,
                cache_prompt=False,
                timeout=config.request_timeout_seconds,
            )
            results, wall_ms = asyncio.run(
                run_concurrent(
                    server.base_url,
                    [long_messages, *short_messages],
                    max_tokens=24,
                    timeout=config.request_timeout_seconds,
                )
            )
            long_result = results[0]
            short_results = results[1:]
            trial["metrics"].update(
                {
                    "ubatch": ubatch,
                    "long_prompt_tokens": solo.prompt_tokens,
                    "long_prompt_ttft_ms": round(solo.ttft_ms, 1) if solo.ttft_ms else None,
                    "long_prompt_prefill_tokens_per_second": round(
                        solo.server_timings.get("prompt_per_second", 0.0), 1
                    )
                    if solo.server_timings.get("prompt_per_second")
                    else None,
                    "mixed_wall_ms": round(wall_ms, 1),
                    "short_ttft_ms_p50": _r(percentile([r.ttft_ms for r in short_results if r.ttft_ms], 0.5)),
                    "short_ttft_ms_p95": _r(percentile([r.ttft_ms for r in short_results if r.ttft_ms], 0.95)),
                    "long_ttft_ms_in_mix": round(long_result.ttft_ms, 1) if long_result.ttft_ms else None,
                }
            )
            trial["evidence"]["solo"] = solo.as_dict()
            trial["evidence"]["mixed"] = [result.as_dict() for result in results]
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    big = next((trial for trial in trials if trial["variant"] == "ubatch=512"), None)
    small = next((trial for trial in trials if trial["variant"] == "ubatch=128"), None)
    findings: list[str] = []
    if big and small and big["metrics"].get("long_prompt_ttft_ms") and small["metrics"].get("long_prompt_ttft_ms"):
        findings.append(
            f"A {big['metrics'].get('long_prompt_tokens')}-token prompt prefills in "
            f"{big['metrics'].get('long_prompt_ttft_ms')} ms with 512-token micro-batches and "
            f"{small['metrics'].get('long_prompt_ttft_ms')} ms with 128-token micro-batches."
        )
        findings.append(
            f"While that prompt is being processed, the p95 time to first token of a short request "
            f"alongside it is {big['metrics'].get('short_ttft_ms_p95')} ms with 512-token micro-batches "
            f"and {small['metrics'].get('short_ttft_ms_p95')} ms with 128-token micro-batches."
        )
    return _payload(
        "chunked_prefill",
        "Prefill chunk size",
        "Does a smaller prefill chunk change time to first token, and does it let short requests through sooner?",
        trials,
        config={
            **config.as_dict(),
            "ctx": 8192,
            "ctx_per_slot": 2048,
            "parallel": 4,
            "batch": 2048,
            "ubatch": [512, 128],
            "long_prompt_chars": len(long_prompt),
        },
        findings=findings,
        notes=(
            "llama.cpp processes a prompt in micro-batches of n_ubatch; there is no separate chunked-prefill "
            "scheduler to switch on. This experiment changes the chunk size and measures the consequence. "
            "A smaller chunk lets decode steps of other slots interleave sooner, at the cost of more "
            "prefill passes."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 6. Context overflow and request cancellation
# --------------------------------------------------------------------------
def context_preemption(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """What happens when a conversation outgrows the context, and when a client walks away?

    llama.cpp does not preempt a running request to free memory the way a
    paged-attention server can: it either shifts the context window or refuses
    to fit. Both are measured here rather than described from the source.
    """
    config = config or ExperimentConfig()
    started = time.time()
    overflow_prompt = corpus_path().read_text(encoding="utf-8")[:3000]
    messages = [
        {"role": "user", "content": f"Continue the story.\n\n{overflow_prompt}"},
    ]
    trials: list[dict[str, Any]] = []
    for shift in (False, True):
        spec = ServerSpec(
            model_path=str(Q4.path),
            label=f"ctx-{'shift' if shift else 'noshift'}",
            ctx=512,
            threads=config.threads,
            parallel=1,
            context_shift=shift,
        )
        trial = _trial("context shift on" if shift else "context shift off", "shift" if shift else "no-shift", spec)
        server: LlamaServer | None = None
        try:
            server = LlamaServer(spec).start()
            result = stream_chat(
                server.base_url,
                messages,
                max_tokens=64,
                temperature=0.0,
                seed=0,
                cache_prompt=False,
                timeout=config.request_timeout_seconds,
            )
            trial["metrics"].update(
                {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "status_code": result.status_code,
                    "ok": result.ok,
                    "ttft_ms": round(result.ttft_ms, 1) if result.ttft_ms else None,
                }
            )
            trial["evidence"]["response"] = {
                "text": result.text.strip()[:200],
                "error": result.error,
                "prompt_n": result.server_timings.get("prompt_n"),
                "predicted_n": result.server_timings.get("predicted_n"),
            }
            if not result.ok:
                trial["status_reason"] = (result.error or "request failed")[:400]
                trial["status"] = "measured"  # the refusal is the measurement
        except ServerStartError as exc:
            _unavailable(trial, str(exc))
        finally:
            if server is not None:
                server.stop()
        trials.append(trial)

    # Cancellation: abandon a stream mid-generation, then measure whether the
    # slot is free for the next request.
    spec = ServerSpec(
        model_path=str(Q4.path),
        label="cancel",
        ctx=1024,
        threads=config.threads,
        parallel=1,
    )
    cancel_trial = _trial("client cancels mid-stream", "cancel", spec)
    server = None
    try:
        server = LlamaServer(spec).start()
        received = 0
        started_stream = time.perf_counter()
        with httpx.Client(timeout=config.request_timeout_seconds) as client:
            with client.stream(
                "POST",
                f"{server.base_url}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Write a long paragraph about rivers."}],
                    "max_tokens": 200,
                    "temperature": 0,
                    "stream": True,
                    "cache_prompt": False,
                },
            ) as response:
                for line in response.iter_lines():
                    if '"content":"' in line:
                        received += 1
                        if received >= 8:
                            break
            # Leaving the context closes the connection: the client hung up.
        cancel_trial["metrics"]["tokens_before_cancel"] = received
        cancel_trial["metrics"]["cancel_after_ms"] = round((time.perf_counter() - started_stream) * 1000, 1)
        follow_up = stream_chat(
            server.base_url,
            [{"role": "user", "content": "Say one word."}],
            max_tokens=4,
            cache_prompt=False,
            timeout=config.request_timeout_seconds,
        )
        cancel_trial["metrics"]["followup_ttft_ms"] = round(follow_up.ttft_ms, 1) if follow_up.ttft_ms else None
        cancel_trial["metrics"]["followup_ok"] = follow_up.ok
        cancel_trial["evidence"]["followup"] = follow_up.as_dict()
    except ServerStartError as exc:
        _unavailable(cancel_trial, str(exc))
    finally:
        if server is not None:
            server.stop()
    trials.append(cancel_trial)

    findings: list[str] = []
    no_shift = next((trial for trial in trials if trial["variant"] == "no-shift"), None)
    shift = next((trial for trial in trials if trial["variant"] == "shift"), None)
    for trial in (no_shift, shift):
        if trial is None:
            continue
        if trial["metrics"].get("ok"):
            findings.append(
                f"{trial['name']}: the request completed with {trial['metrics'].get('completion_tokens')} "
                f"output tokens from a {trial['metrics'].get('prompt_tokens')}-token prompt against a 512-token context."
            )
        else:
            findings.append(
                f"{trial['name']}: the server refused the request with HTTP "
                f"{trial['metrics'].get('status_code')} - {trial['status_reason'] or 'no reason recorded'}."
            )
    if cancel_trial["status"] == "measured":
        findings.append(
            f"After a client abandoned a stream at {cancel_trial['metrics'].get('tokens_before_cancel')} tokens, "
            f"the next request got its first token in {cancel_trial['metrics'].get('followup_ttft_ms')} ms, "
            "so the slot was released."
        )
    return _payload(
        "context_preemption",
        "Context overflow and client cancellation",
        "What does the server do when a prompt does not fit the context, and is a slot released when a client disconnects?",
        trials,
        config={
            **config.as_dict(),
            "ctx": 512,
            "prompt_chars": len(overflow_prompt),
            "max_tokens": 64,
            "cancel_after_tokens": 8,
        },
        findings=findings,
        notes=(
            "llama.cpp has no preemption of a running request to reclaim memory: it queues, shifts the "
            "context window, or refuses to fit. The two context-shift variants and the cancellation trial "
            "record what this build actually did."
        ),
        started=started,
    )


# --------------------------------------------------------------------------
# 7. KV offload (probe only: there is no GPU here)
# --------------------------------------------------------------------------
def kv_offload(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """KV offload moves the cache to a GPU. This machine has no GPU to move it to."""
    started = time.time()
    probe = capabilities.probe()
    spec = ServerSpec(model_path=str(Q4.path), label="kv-offload", ctx=2048)
    trial = _trial("KV offload to a GPU", "offload", spec)
    _unavailable(
        trial,
        "No offload device exists on this machine: llama-server --list-devices reports "
        f"{probe['devices'].get('raw') or 'no devices'}. The build does expose --kv-offload, but with no GPU "
        "there is nothing to offload the cache to, so no number can be measured here.",
        status="not_supported",
    )
    trial["metrics"]["kv_offload_flag_present"] = probe["flags"].get("kv_offload")
    trial["evidence"]["devices"] = probe["devices"]
    return _payload(
        "kv_offload",
        "KV cache offload",
        "Does offloading the KV cache to a GPU help, on a machine with no GPU?",
        [trial],
        config={"ctx": 2048, "probe": probe["flags"]},
        findings=[
            "Not measured on this hardware: the build supports KV offload, the machine has no offload device.",
            "On a GPU host this becomes a real experiment: the same prompt with -nkvo on and off, comparing "
            "VRAM, host memory and decode speed. The GPU notebooks run exactly that, and are labelled as not executed here.",
        ],
        notes=(
            "Recorded as not_supported rather than skipped, because the limitation is the hardware and it will "
            "not change by retrying."
        ),
        started=started,
        status="unavailable",
    )


# --------------------------------------------------------------------------
# 8. Prefix-aware routing (not implemented in InferScale)
# --------------------------------------------------------------------------
def prefix_aware_routing(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Sending requests with a shared prefix to the replica that already holds it."""
    started = time.time()
    spec = ServerSpec(model_path=str(Q4.path), label="prefix-routing", ctx=2048)
    trial = _trial("Prefix-aware routing", "routing", spec)
    _unavailable(
        trial,
        "Not implemented. InferScale's router scores query complexity, provider availability, predicted "
        "latency and KV-cache fit; it does not track which replica already holds a prompt prefix, and the "
        "single llama-server process keeps one prompt cache per slot rather than a shared, addressable one. "
        "Nothing was measured because there is no routing decision to measure.",
        status="not_implemented",
    )
    return _payload(
        "prefix_aware_routing",
        "Prefix-aware routing",
        "Can a request be sent to the replica that already holds its prefix?",
        [trial],
        config={"router": "app/routing/router.py", "policy": "complexity-tier-v1"},
        findings=[
            "Documented only: with one replica and a per-slot prompt cache there is no routing choice to make.",
            "The prerequisites are a shared or addressable KV store and a replica set; neither exists in this build.",
        ],
        notes="Documented in docs/inference-internals.md with the other mechanisms InferScale does not implement.",
        started=started,
        status="unavailable",
    )


EXPERIMENTS = {
    "prefix_cache": prefix_cache,
    "kv_cache_quantization": kv_cache_quantization,
    "speculative_decoding": speculative_decoding,
    "continuous_batching": continuous_batching,
    "chunked_prefill": chunked_prefill,
    "context_preemption": context_preemption,
    "kv_offload": kv_offload,
    "prefix_aware_routing": prefix_aware_routing,
}


def run(config: ExperimentConfig | None = None) -> list[dict[str, Any]]:
    """Run every optimization experiment and return their payloads."""
    config = config or ExperimentConfig()
    return [experiment(config) for experiment in EXPERIMENTS.values()]
