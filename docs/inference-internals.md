# Inference internals: implemented, delegated, documented

Every mechanism this phase is asked about, with one of four answers and the evidence behind it:

- **Implemented in InferScale** — our code does it.
- **Delegated to the inference library** — llama.cpp (or vLLM) does it; InferScale configures it and records the
  consequence.
- **Documented only** — explained here, not built.
- **Not supported on this hardware** — the backend cannot do it on this machine, and the entry says why.

This page is generated from `backend/app/lab/internals.py`, which is also what the API serves to the dashboard.

## Summary

- **Implemented in InferScale**: 2
- **Delegated to the inference library**: 7
- **Documented only**: 6
- **Not supported on this hardware**: 1

## The mechanisms
### Weight quantization

**Status:** Delegated to the inference library  
**Evidence:** `lab/quantization.py, docs/quantization.md`

Weights are stored at lower precision (4, 8 or 16 bits per weight) and dequantized on the fly inside the matrix-multiply kernel. The file gets smaller, the memory bandwidth per token drops, and the arithmetic stays in float.

*In InferScale:* InferScale loads whatever GGUF it is pointed at and reports the quantization it found. The lab measures Q4_K_M, Q8_0 and F16 of one checkpoint side by side.

*Limits:* Quantization quality depends on the calibration data used to build the file; the lab measures the file it downloaded, not a re-quantized one.

### KV cache quantization

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (kv_cache_quantization), docs/quantization.md`

The keys and values stored for every past token can themselves be quantized, which shrinks the cache in proportion. A quantized V cache requires flash attention in llama.cpp.

*In InferScale:* Configured through llama-server flags (-ctk / -ctv). The lab measures the memory and decode-speed consequence at a fixed 8192-token context.

*Limits:* Only helps when the KV cache is a meaningful share of memory, which at 0.5B it barely is.

### Prefill versus autoregressive decode

**Status:** Implemented in InferScale  
**Evidence:** `app/inference/service.py, app/routing/latency.py, docs/benchmarks.md`

Prefill processes the whole prompt in parallel and is compute bound; decode produces one token per forward pass and is memory-bandwidth bound. They have separate costs, so a single latency number hides which one is slow.

*In InferScale:* The gateway records time to first token (prefill plus queueing) and time per output token (decode) separately, and the scheduler estimates both.

*Limits:* Client-side TTFT includes network and gateway overhead; server timings are kept separate for that reason.

### Multi-head attention (MHA)

**Status:** Documented only  
**Evidence:** `docs/inference-internals.md`

Every attention head keeps its own key and value projections, so the KV cache grows with the full head count.

*In InferScale:* Nothing to implement: it is a property of the model the backend loads.

*Limits:* Qwen2.5-0.5B uses grouped-query attention, not MHA, so this build never exercises it.

### Multi-query attention (MQA)

**Status:** Documented only  
**Evidence:** `docs/inference-internals.md`

All heads share one key/value projection, which makes the KV cache tiny and decode cheap, at some quality cost.

*In InferScale:* Documented only; the loaded model does not use it.

*Limits:* Not exercised by any model in this repository.

### Grouped-query attention (GQA)

**Status:** Implemented in InferScale  
**Evidence:** `app/scheduling/kv_cache.py, lab/arch.py`

Heads are grouped, and each group shares a key/value projection. Qwen2.5-0.5B has 14 query heads and 2 KV heads, so the cache is 1/7th of what MHA would need.

*In InferScale:* The scheduler's KV estimator reads head_count_kv and the head dimension from the GGUF metadata, so the memory estimate follows the architecture instead of assuming MHA.

*Limits:* The estimate is theoretical; it is labelled as such everywhere it appears.

### PagedAttention

**Status:** Documented only  
**Evidence:** `app/providers/vllm.py, docs/inference-internals.md`

The KV cache is split into fixed-size blocks mapped through a page table, so memory is allocated as it is needed and shared prefixes can be referenced rather than copied.

*In InferScale:* Not implemented. llama.cpp allocates a contiguous KV buffer per slot; vLLM implements PagedAttention and is reachable through the vLLM adapter, which was not executed here.

*Limits:* The vLLM path is integration code plus notebooks; no PagedAttention number is claimed from this machine.

### FlashAttention

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (kv_cache_quantization)`

Attention is computed in tiles that stay in cache instead of materialising the whole score matrix, which saves memory and bandwidth. llama.cpp also requires it for a quantized V cache.

*In InferScale:* Enabled with -fa on the server. Every KV-quantization trial runs with it on, so only the cache type varies between those rows.

*Limits:* The lab does not isolate flash attention's own effect; that would be a separate experiment.

### Native sparse attention (NSA)

**Status:** Documented only  
**Evidence:** `docs/inference-internals.md`

A trained sparse attention pattern that selects blocks of the context instead of attending to all of it, so long contexts cost less.

*In InferScale:* Documented only. Neither the loaded model nor this llama.cpp build implements it.

*Limits:* No measurement is possible: the mechanism is not in the model or the runtime here.

### Continuous batching

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (continuous_batching), app/scheduling/scheduler.py`

Requests join and leave the running batch between decode steps, so a new request does not wait for the current one to finish. llama.cpp does this across its slots.

*In InferScale:* The gateway's scheduler decides admission (execute, queue, reject) and llama.cpp batches across slots. The lab measures four simultaneous requests with one slot and with four.

*Limits:* On one CPU core the batched slots share a single core, so batching buys throughput, not parallel speed.

### Prefix caching

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (prefix_cache), app/cache/layer.py`

If a request starts with the same tokens as the slot's previous request, the server keeps those KV entries and only processes the new suffix.

*In InferScale:* Two different layers: the gateway's exact and semantic cache returns a stored answer without running the model at all, while llama.cpp's cache_prompt reuses attention state and still generates. The lab measures the second; docs/caching.md covers the first.

*Limits:* The gateway does not route by prefix affinity; see prefix_aware_routing.

### Chunked prefill

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (chunked_prefill)`

A long prompt is processed in chunks so decode steps of other requests can interleave, trading a slower first token for lower latency elsewhere.

*In InferScale:* llama.cpp always chunks prefill by the micro-batch size (n_ubatch); there is no separate chunked-prefill scheduler to switch on. The lab measures a 512-token and a 128-token micro-batch on a long prompt, alone and alongside short requests.

*Limits:* This is the effect of the chunk size, not a scheduler policy InferScale controls.

### Speculative decoding

**Status:** Delegated to the inference library  
**Evidence:** `lab/optimizations.py (speculative_decoding)`

A small draft model proposes several tokens, the target model verifies them in one pass, and accepted tokens are kept. It speeds decode up only when verification is cheaper than generating the same tokens one at a time.

*In InferScale:* Enabled on the server with --spec-type draft-simple and a draft model, or --spec-type ngram-simple with no draft at all. The lab reports measured acceptance and the resulting throughput on one CPU core.

*Limits:* This build needs an explicit --spec-type; without it the server starts and silently runs without speculation. On a single core the draft competes with the target for that core.

### KV cache offload

**Status:** Not supported on this hardware  
**Evidence:** `lab/optimizations.py (kv_offload)`

The KV cache lives in device memory and is moved to host memory (or the reverse) when memory runs short, which lets a larger batch or context fit on a smaller GPU.

*In InferScale:* Not measurable here: llama-server --list-devices reports no GPU on this machine.

*Limits:* The build exposes --kv-offload, but with no offload device there is nothing to measure.

### Request preemption

**Status:** Documented only  
**Evidence:** `lab/optimizations.py (context_preemption), app/inference/service.py`

A running request is paused, its KV state swapped or recomputed, and another request runs in its place. PagedAttention servers can do this; a contiguous per-slot cache cannot without discarding the state.

*In InferScale:* llama.cpp queues rather than preempts, and shifts or refuses a context that does not fit. The gateway does implement client cancellation: aborting a stream frees the slot, which the lab verifies by timing the next request.

*Limits:* No preemption of a live request is implemented or claimed.

### Prefix-aware routing

**Status:** Documented only  
**Evidence:** `app/routing/router.py, docs/inference-internals.md`

Requests that share a prefix are sent to the replica that already holds it, turning a cold prefill into a cache hit across a fleet.

*In InferScale:* Not implemented. The Phase 3 router scores complexity, availability, predicted latency and KV fit; there is one replica and one prompt cache per slot, so there is no routing decision to make.

*Limits:* Needs a shared or addressable KV store and more than one replica.


## Why the split matters

A gateway is not an inference engine. Pretending otherwise is how a project ends up claiming PagedAttention because
it read the paper. InferScale's honest position: it owns the request path (auth, rate limiting, caching, routing,
admission control, streaming, cancellation, measurement), it configures the engine's real knobs, and it documents
what it does not own. Where a number was needed, the laboratory measured it; where the hardware could not produce
one, the entry says so.
