# Quantization: what precision costs and buys on one CPU core

Three GGUF files of the same checkpoint — Qwen2.5-0.5B-Instruct in Q4_K_M, Q8_0 and F16 — run through the same
prompts, the same decoding parameters and the same thread count. The only variable is how many bits each weight
occupies. Everything below was measured by `lab/quantization.py` on this machine (one vCPU, no GPU, llama.cpp
b13525) and is stored in `lab/results/quantization.json`.

## The numbers

| Variant | File | Peak RSS | Load | TTFT p50 | TPOT p50 | Output tokens/s | Perplexity | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 469 MiB | 596 MB | 1.5 s | 1242 ms | 105.1 ms | 6.00 | 12.514 | 21 / 24 |
| Q8_0 | 644 MiB | 740 MB | 1.3 s | 1106 ms | 113.0 ms | 5.99 | 12.407 | 20 / 24 |
| F16 | 1208 MiB | 1047 MB | 18.7 s | 2412 ms | 187.7 ms | 3.26 | 12.306 | 20 / 24 |

- **File** is the GGUF on disk. **Peak RSS** is the llama-server process's own resident set, sampled every 100 ms
  while it served the requests; for F16 the idle figure is misleading because mmap loads pages lazily, which is why
  the peak is the column that matters.
- **TTFT p50** is client-side time to the first content token: queueing, prompt processing and the first decode step.
  **TPOT p50** is the mean gap between the tokens after the first, so it isolates decode.
- **Perplexity** comes from `llama-perplexity` over a fixed 4000-character slice of a public-domain book at context
  256, the same tokens for every variant. **Accuracy** is a fixed 24-prompt set with one checkable answer each,
  decoded greedily with the same seed.

## What the numbers say

- Q4_K_M costs **+0.21 perplexity (1.7%)** against F16 and returns **1.8x the decode speed** with **2.6x less disk**.
  On a CPU, where decode is bound by memory bandwidth rather than arithmetic, that is the trade worth making.
- Q8_0 buys **0.11 perplexity** over Q4_K_M for **38% more disk** and a slightly slower decode (113 ms against 105 ms
  per token). It is the safer choice when quality matters more than memory, not the faster one.
- F16 is the reference: best perplexity, worst everything else on this hardware. It also took 18.7 s to load against
  1.5 s, because there is four times as much data to page in.
- The 24-prompt accuracy set cannot separate the variants (all three within one question), which is why perplexity is
  the headline quality number here. A set that a 0.5B model mostly gets right has little room to show a difference.

## Method, and what it is not

- Same prompts (`lab/prompts/measurement.json`, first six), same `max_tokens`, temperature 0, seed 0,
  `cache_prompt: false` so every request pays a full prefill.
- One repeat per prompt. These are single-run numbers on a shared vCPU, so treat differences under a few percent as
  noise; the differences above are much larger than that.
- Perplexity is a proxy for quality, not an evaluation. It is sensitive to precision loss, cheap to run, and does not
  tell you whether the model follows instructions better or worse. The accuracy set is a small sanity check on top.
- No number here is extrapolated to a GPU. Weight quantization behaves differently where compute, not bandwidth, is
  the limit.

## Where the quality loss shows up

Low-bit quantization hurts first where the answer depends on fine numerical distinctions: long arithmetic, exact
recall of rare facts, and long-context consistency. In this run Q4_K_M answered one more of the 24 prompts correctly
than Q8_0 and F16 did, which is noise in a set this size, not evidence that Q4 is more accurate.

## Reproducing it

```bash
export LAB_LLAMA_BIN=/path/to/llama.cpp/build/bin   # llama-server, llama-perplexity
python -m lab.run --experiment quantization --publish --gateway http://127.0.0.1:8000
```

`lab/results/quantization.json` holds the full record: every trial's configuration, the per-request timings, the
perplexity output and the 24 answers.
