# The GPU path: vLLM adapter and notebooks (not executed here)

Everything on this page is code that exists, not a result. The build machine has one vCPU and no GPU, so the vLLM
path was written against vLLM's documented OpenAI-compatible API, imported and type-checked, and **never run**. No
number in this repository comes from it.

## Why a separate adapter

llama.cpp on CPU and vLLM on a GPU serve the same chat-completions contract, so the streaming code is shared. What
differs is what the engine can do, and a reader should be able to tell which engine produced a number:

| Capability | llama.cpp (CPU, measured here) | vLLM (GPU, not executed here) |
| --- | --- | --- |
| KV cache layout | contiguous buffer per slot | PagedAttention blocks |
| Batching | up to `-np` slots | continuous batching, many sequences |
| Prefix caching | `cache_prompt` per request, per slot | `--enable-prefix-caching`, shared block cache |
| Chunked prefill | micro-batch size (`-ub`) | `--max-num-batched-tokens` |
| Quantization | GGUF Q4/Q8/F16 weights | FP8, AWQ, GPTQ weights |
| KV offload | flag exists, no device here | GPU-to-host swap under pressure |
| Speculative decoding | draft model or ngram | `--speculative-model` |

`backend/app/providers/vllm.py` subclasses the OpenAI-compatible provider, renames itself, and adds `engine_info()`
which reads `/version` and the engine's Prometheus counters (`gpu_prefix_cache_hit_rate`, running and waiting
requests) when the server exposes them. It reports `executed_here = False`, and its health detail says the adapter is
untested on the build machine, so nothing can quietly present it as a verified path.

## Turning it on

```ini
VLLM_ENABLED=true
VLLM_BASE_URL=http://gpu-host:8000
VLLM_MODELS=Qwen/Qwen2.5-7B-Instruct-AWQ
```

With that set, `vllm` joins the provider registry like any other provider: health checks, fallback chain, streaming,
cancellation, usage accounting and the dashboard all treat it the same way. The router can then send complex queries
to the GPU and simple ones to the CPU model, which is the configuration the Phase 3 router was built for.

## The notebooks

- `notebooks/kaggle_gpu_lab.ipynb` — two T4s. Installs vLLM, starts a server with prefix caching, measures TTFT and
  TPOT, then repeats with prefix caching off, a concurrency sweep, and an FP8 (or AWQ on Turing) comparison.
- `notebooks/colab_gpu_lab.ipynb` — one T4. The same protocol plus `--max-num-batched-tokens` for chunked prefill and
  `--speculative-model` for a draft model.

Both open with the same warning: not executed on the build machine, every number is a GPU measurement, and a failed
cell is recorded as `unavailable` with its error rather than estimated. Both end with the payload shape the
laboratory API accepts, so a GPU run lands in the same store as the CPU runs, with `environment.gpu` set.

## What a GPU run should answer

1. How much of the prefix-caching win survives at GPU speed, where prefill is a much smaller share of latency?
2. Does continuous batching keep throughput rising to concurrency 16, and where does queueing start to dominate?
3. What does FP8 cost in quality against F16 on the same prompt set — and is it smaller or larger than the 0.21
   perplexity that Q4_K_M cost on CPU?
4. Does speculative decoding pay off when the draft model shares a GPU rather than a single core?

Those questions are open on purpose. Answering them from CPU numbers would be exactly the kind of invention this
project is built to avoid.
