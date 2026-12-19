# Inference optimizations: what each one did here

Six optimizations were measured on this machine, and two more are recorded as impossible here rather than skipped.
Every experiment starts a fresh `llama-server` with the variant's flags, drives real requests through it and stores
what came back in `lab/results/`. The rule throughout: if the backend cannot do it, the entry says so with the
evidence, and no number is invented.

Machine: one vCPU (Intel Xeon Platinum 8375C), 1.9 GB RAM, no GPU. Model: Qwen2.5-0.5B-Instruct Q4_K_M unless stated.
llama.cpp build b13525.

## Prefix caching: 24.6x on time to first token

A ~660-token document in front of six different questions. With `cache_prompt` the server keeps the document's KV
entries in the slot and only processes the question.

| | TTFT p50 | TTFT p95 | Prefill p50 | Prefix tokens reused |
| --- | ---: | ---: | ---: | ---: |
| off | 7032 ms | 7047 ms | 7027 ms | 0 |
| on | 286 ms | 322 ms | 282 ms | 659 |

This is the largest single win measured, and it is a prefill win, not a decode win: decode speed is unchanged
(57.8 ms against 55.8 ms per token). It is also not the gateway's cache. The gateway's exact and semantic caches
return a stored answer without running the model at all ([caching.md](caching.md)); `cache_prompt` reuses attention
state and still generates every token.

Where it breaks: it only helps when consecutive requests share a long prefix, and the slot's cache is overwritten by
the next request that does not share it. With one slot there is one cached prefix at a time.

## KV cache quantization: 69 MB saved, 12% slower decode

Context 8192, flash attention on for all three variants (a quantized V cache requires it), so only the cache type
changes.

| Cache type | KV cache (theory) | RSS | TPOT p50 | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| f16 | 96 MB | 668 MB | 50.1 ms | 11.35 |
| q8_0 | 51 MB | 623 MB | 52.2 ms | 11.26 |
| q4_0 | 27 MB | 599 MB | 56.1 ms | 11.14 |

The measured resident-set difference matches the theoretical cache size difference (45 MB and 69 MB against 45 MB
and 69 MB), which is a useful check that the formula and the runtime agree. The cost is small but real: q4_0 decode
is 11.9% slower per token, because dequantizing the cache costs more than the bandwidth it saves at this size.

Where it breaks: at 0.5B the KV cache is a small share of total memory, so the saving is a rounding error next to the
weights. On a long-context workload, or a bigger model, the same ratio applies to a much larger number.

## Speculative decoding: high acceptance, no speedup on one core

Target Qwen2.5-1.5B-Instruct Q4_K_M, draft Qwen2.5-0.5B-Instruct Q4_K_M, three prompts, 32 tokens each.

| Variant | Output tokens/s | TPOT p50 | Acceptance | vs target alone |
| --- | ---: | ---: | ---: | ---: |
| target only | 3.33 | 112.2 ms | — | 1.00x |
| draft model, 4 tokens | 2.66 | 224.2 ms | 50% | 0.80x |
| ngram lookup, no draft | 3.39 | 107.7 ms | — | 1.02x |

The draft model accepted half its proposals and still made generation 20% slower: on one core the draft's forward
passes compete with the target's for the same core, and verification costs more than the tokens it saves. The
ngram variant, which needs no second model, is neutral here because these prompts have little repetition to exploit.

Two things this build taught us, both recorded because they are easy to get wrong:

- **`--spec-type` is mandatory.** Passing only `--spec-draft-model` starts the server with speculation silently off:
  the slot endpoint reports `"speculative": false` and the timings carry no draft counters. The first probe caught
  this; a report that trusted the flag would have claimed an optimization that was not running.
- **Acceptance is not speedup.** The two numbers are separate in the API for that reason.

Where it breaks: speculative decoding pays off when the target is expensive per token and the draft is cheap on the
same device, which means a GPU with spare compute. On a single CPU core it does not.

## Continuous batching: latency spread, not throughput

Four simultaneous requests, one slot against four slots (with the context scaled so each slot still has 2048 tokens).

| Slots | Wall clock | Aggregate tokens/s | Per-request TTFT p95 |
| --- | ---: | ---: | ---: |
| 1 | 4276 ms | 13.33 | 2509 ms |
| 4 | 4504 ms | 12.66 | 1958 ms |

On one core, batching does not create throughput: the four slots share the same core, so the wall clock is
unchanged (0.95x) and aggregate throughput is flat. What it does change is the shape of the latency: the p95 time to
first token improves by 22% because the work is interleaved instead of queued behind one long request. On a
multi-core host or a GPU the same mechanism is how a server keeps a batch full, which is the point of it.

## Prefill chunk size: little effect at this scale

A 1353-token prompt, 512-token against 128-token micro-batches.

| Micro-batch | TTFT (long prompt) | Prefill tokens/s | Short-request TTFT p95 alongside |
| --- | ---: | ---: | ---: |
| 512 | 14893 ms | 90.9 | 576 ms |
| 128 | 15159 ms | 89.3 | 563 ms |

llama.cpp has no vLLM-style chunked-prefill scheduler to switch on; it always processes a prompt in micro-batches of
`n_ubatch`. Smaller chunks let other slots' decode steps interleave sooner, at the cost of more prefill passes. Here
the two effects nearly cancel: 1.8% slower for the long request, 2.3% faster for the short one. Reporting that as a
win would be dishonest; it is a knob with a small, measurable trade.

## Context overflow and cancellation: a refusal, and a released slot

A 763-token prompt against a 512-token context is refused with **HTTP 400** in both context-shift modes:

```
request (763 tokens) exceeds the available context size (512 tokens), try increasing it
```

`--context-shift` applies to generation that walks past the window, not to a prompt that does not fit at all. The
gateway therefore cannot rely on the server to trim a conversation; the scheduler's token budget and the input limit
are what keep a request inside the window.

A client that abandons a stream at 8 tokens frees the slot: the next request got its first token in 491 ms. The
gateway's cancellation path depends on that.

## KV offload: not measurable here

The build exposes `--kv-offload`, and `llama-server --list-devices` reports no offload device on this machine. With
no GPU there is nothing to offload the cache to, so the entry is `not_supported` with that reason, not a zero. On a
GPU host the experiment is the same prompt with `-nkvo` on and off, comparing VRAM, host memory and decode speed;
the notebooks in `notebooks/` run exactly that and are labelled as not executed here.

## Prefix-aware routing: not implemented

InferScale's router scores query complexity, provider availability, predicted latency and KV-cache fit
([routing.md](routing.md)). It does not track which replica holds a prompt prefix, and with one llama-server process
and one prompt cache per slot there is no routing choice to make. The prerequisites are a shared or addressable KV
store and more than one replica; neither exists in this build, so nothing was measured.

## What is left for a GPU host

The same harness, pointed at vLLM through the adapter in `backend/app/providers/vllm.py`, with PagedAttention,
prefix caching across replicas, chunked prefill, and speculative decoding where compute is spare. Those numbers
cannot come from this machine and are not claimed here.
