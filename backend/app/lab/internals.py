"""Catalogue of the inference mechanisms Phase 5 is asked about.

Every entry states one of four things, and nothing else:

``implemented``    InferScale's own code does it (or measures/schedules around it).
``delegated``      llama.cpp or vLLM does it; InferScale configures it and
                   records the consequence.
``documented``     explained in docs/inference-internals.md; not implemented here.
``not_supported``  the backend on this machine cannot do it, and the entry says why.

The ``evidence`` field points at the code or the experiment that backs the claim,
so a reader can check it instead of trusting the label.
"""

from __future__ import annotations

from typing import Any, Literal

ImplementationStatus = Literal["implemented", "delegated", "documented", "not_supported"]

INTERNALS: list[dict[str, Any]] = [
    {
        "key": "weight_quantization",
        "name": "Weight quantization",
        "status": "delegated",
        "summary": (
            "Weights are stored at lower precision (4, 8 or 16 bits per weight) and dequantized "
            "on the fly inside the matrix-multiply kernel. The file gets smaller, the memory "
            "bandwidth per token drops, and the arithmetic stays in float."
        ),
        "inferscale": (
            "InferScale loads whatever GGUF it is pointed at and reports the quantization it "
            "found. The lab measures Q4_K_M, Q8_0 and F16 of one checkpoint side by side."
        ),
        "evidence": "lab/quantization.py, docs/quantization.md",
        "limits": (
            "Quantization quality depends on the calibration data used to build the file; the lab "
            "measures the file it downloaded, not a re-quantized one."
        ),
    },
    {
        "key": "kv_cache_quantization",
        "name": "KV cache quantization",
        "status": "delegated",
        "summary": (
            "The keys and values stored for every past token can themselves be quantized, which "
            "shrinks the cache in proportion. A quantized V cache requires flash attention in "
            "llama.cpp."
        ),
        "inferscale": (
            "Configured through llama-server flags (-ctk / -ctv). The lab measures the memory and "
            "decode-speed consequence at a fixed 8192-token context."
        ),
        "evidence": "lab/optimizations.py (kv_cache_quantization), docs/quantization.md",
        "limits": "Only helps when the KV cache is a meaningful share of memory, which at 0.5B it barely is.",
    },
    {
        "key": "prefill_and_decode",
        "name": "Prefill versus autoregressive decode",
        "status": "implemented",
        "summary": (
            "Prefill processes the whole prompt in parallel and is compute bound; decode produces "
            "one token per forward pass and is memory-bandwidth bound. They have separate costs, "
            "so a single latency number hides which one is slow."
        ),
        "inferscale": (
            "The gateway records time to first token (prefill plus queueing) and time per output "
            "token (decode) separately, and the scheduler estimates both."
        ),
        "evidence": "app/inference/service.py, app/routing/latency.py, docs/benchmarks.md",
        "limits": "Client-side TTFT includes network and gateway overhead; server timings are kept separate for that reason.",
    },
    {
        "key": "mha",
        "name": "Multi-head attention (MHA)",
        "status": "documented",
        "summary": (
            "Every attention head keeps its own key and value projections, so the KV cache grows "
            "with the full head count."
        ),
        "inferscale": "Nothing to implement: it is a property of the model the backend loads.",
        "evidence": "docs/inference-internals.md",
        "limits": "Qwen2.5-0.5B uses grouped-query attention, not MHA, so this build never exercises it.",
    },
    {
        "key": "mqa",
        "name": "Multi-query attention (MQA)",
        "status": "documented",
        "summary": (
            "All heads share one key/value projection, which makes the KV cache tiny and decode "
            "cheap, at some quality cost."
        ),
        "inferscale": "Documented only; the loaded model does not use it.",
        "evidence": "docs/inference-internals.md",
        "limits": "Not exercised by any model in this repository.",
    },
    {
        "key": "gqa",
        "name": "Grouped-query attention (GQA)",
        "status": "implemented",
        "summary": (
            "Heads are grouped, and each group shares a key/value projection. Qwen2.5-0.5B has 14 "
            "query heads and 2 KV heads, so the cache is 1/7th of what MHA would need."
        ),
        "inferscale": (
            "The scheduler's KV estimator reads head_count_kv and the head dimension from the GGUF "
            "metadata, so the memory estimate follows the architecture instead of assuming MHA."
        ),
        "evidence": "app/scheduling/kv_cache.py, lab/arch.py",
        "limits": "The estimate is theoretical; it is labelled as such everywhere it appears.",
    },
    {
        "key": "paged_attention",
        "name": "PagedAttention",
        "status": "documented",
        "summary": (
            "The KV cache is split into fixed-size blocks mapped through a page table, so memory is "
            "allocated as it is needed and shared prefixes can be referenced rather than copied."
        ),
        "inferscale": (
            "Not implemented. llama.cpp allocates a contiguous KV buffer per slot; vLLM implements "
            "PagedAttention and is reachable through the vLLM adapter, which was not executed here."
        ),
        "evidence": "app/providers/vllm.py, docs/inference-internals.md",
        "limits": "The vLLM path is integration code plus notebooks; no PagedAttention number is claimed from this machine.",
    },
    {
        "key": "flash_attention",
        "name": "FlashAttention",
        "status": "delegated",
        "summary": (
            "Attention is computed in tiles that stay in cache instead of materialising the whole "
            "score matrix, which saves memory and bandwidth. llama.cpp also requires it for a "
            "quantized V cache."
        ),
        "inferscale": (
            "Enabled with -fa on the server. Every KV-quantization trial runs with it on, so only "
            "the cache type varies between those rows."
        ),
        "evidence": "lab/optimizations.py (kv_cache_quantization)",
        "limits": "The lab does not isolate flash attention's own effect; that would be a separate experiment.",
    },
    {
        "key": "native_sparse_attention",
        "name": "Native sparse attention (NSA)",
        "status": "documented",
        "summary": (
            "A trained sparse attention pattern that selects blocks of the context instead of "
            "attending to all of it, so long contexts cost less."
        ),
        "inferscale": "Documented only. Neither the loaded model nor this llama.cpp build implements it.",
        "evidence": "docs/inference-internals.md",
        "limits": "No measurement is possible: the mechanism is not in the model or the runtime here.",
    },
    {
        "key": "continuous_batching",
        "name": "Continuous batching",
        "status": "delegated",
        "summary": (
            "Requests join and leave the running batch between decode steps, so a new request does "
            "not wait for the current one to finish. llama.cpp does this across its slots."
        ),
        "inferscale": (
            "The gateway's scheduler decides admission (execute, queue, reject) and llama.cpp batches "
            "across slots. The lab measures four simultaneous requests with one slot and with four."
        ),
        "evidence": "lab/optimizations.py (continuous_batching), app/scheduling/scheduler.py",
        "limits": "On one CPU core the batched slots share a single core, so batching buys throughput, not parallel speed.",
    },
    {
        "key": "prefix_caching",
        "name": "Prefix caching",
        "status": "delegated",
        "summary": (
            "If a request starts with the same tokens as the slot's previous request, the server "
            "keeps those KV entries and only processes the new suffix."
        ),
        "inferscale": (
            "Two different layers: the gateway's exact and semantic cache returns a stored answer "
            "without running the model at all, while llama.cpp's cache_prompt reuses attention state "
            "and still generates. The lab measures the second; docs/caching.md covers the first."
        ),
        "evidence": "lab/optimizations.py (prefix_cache), app/cache/layer.py",
        "limits": "The gateway does not route by prefix affinity; see prefix_aware_routing.",
    },
    {
        "key": "chunked_prefill",
        "name": "Chunked prefill",
        "status": "delegated",
        "summary": (
            "A long prompt is processed in chunks so decode steps of other requests can interleave, "
            "trading a slower first token for lower latency elsewhere."
        ),
        "inferscale": (
            "llama.cpp always chunks prefill by the micro-batch size (n_ubatch); there is no separate "
            "chunked-prefill scheduler to switch on. The lab measures a 512-token and a 128-token "
            "micro-batch on a long prompt, alone and alongside short requests."
        ),
        "evidence": "lab/optimizations.py (chunked_prefill)",
        "limits": "This is the effect of the chunk size, not a scheduler policy InferScale controls.",
    },
    {
        "key": "speculative_decoding",
        "name": "Speculative decoding",
        "status": "delegated",
        "summary": (
            "A small draft model proposes several tokens, the target model verifies them in one pass, "
            "and accepted tokens are kept. It speeds decode up only when verification is cheaper than "
            "generating the same tokens one at a time."
        ),
        "inferscale": (
            "Enabled on the server with --spec-type draft-simple and a draft model, or --spec-type "
            "ngram-simple with no draft at all. The lab reports measured acceptance and the resulting "
            "throughput on one CPU core."
        ),
        "evidence": "lab/optimizations.py (speculative_decoding)",
        "limits": (
            "This build needs an explicit --spec-type; without it the server starts and silently runs "
            "without speculation. On a single core the draft competes with the target for that core."
        ),
    },
    {
        "key": "kv_offload",
        "name": "KV cache offload",
        "status": "not_supported",
        "summary": (
            "The KV cache lives in device memory and is moved to host memory (or the reverse) when "
            "memory runs short, which lets a larger batch or context fit on a smaller GPU."
        ),
        "inferscale": "Not measurable here: llama-server --list-devices reports no GPU on this machine.",
        "evidence": "lab/optimizations.py (kv_offload)",
        "limits": "The build exposes --kv-offload, but with no offload device there is nothing to measure.",
    },
    {
        "key": "request_preemption",
        "name": "Request preemption",
        "status": "documented",
        "summary": (
            "A running request is paused, its KV state swapped or recomputed, and another request "
            "runs in its place. PagedAttention servers can do this; a contiguous per-slot cache cannot "
            "without discarding the state."
        ),
        "inferscale": (
            "llama.cpp queues rather than preempts, and shifts or refuses a context that does not fit. "
            "The gateway does implement client cancellation: aborting a stream frees the slot, which "
            "the lab verifies by timing the next request."
        ),
        "evidence": "lab/optimizations.py (context_preemption), app/inference/service.py",
        "limits": "No preemption of a live request is implemented or claimed.",
    },
    {
        "key": "prefix_aware_routing",
        "name": "Prefix-aware routing",
        "status": "documented",
        "summary": (
            "Requests that share a prefix are sent to the replica that already holds it, turning a "
            "cold prefill into a cache hit across a fleet."
        ),
        "inferscale": (
            "Not implemented. The Phase 3 router scores complexity, availability, predicted latency "
            "and KV fit; there is one replica and one prompt cache per slot, so there is no routing "
            "decision to make."
        ),
        "evidence": "app/routing/router.py, docs/inference-internals.md",
        "limits": "Needs a shared or addressable KV store and more than one replica.",
    },
]

INTERNALS_BY_KEY = {entry["key"]: entry for entry in INTERNALS}

STATUS_LABELS = {
    "implemented": "Implemented in InferScale",
    "delegated": "Delegated to the inference library",
    "documented": "Documented only",
    "not_supported": "Not supported on this hardware",
}


def catalogue() -> dict[str, Any]:
    """The catalogue plus counts, as the API and the docs renderer want it."""
    counts = {status: 0 for status in STATUS_LABELS}
    for entry in INTERNALS:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return {
        "mechanisms": INTERNALS,
        "counts": counts,
        "status_labels": STATUS_LABELS,
    }
