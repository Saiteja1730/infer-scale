# The laboratory

Measures what the inference stack does on the machine it runs on, and records the answer in a form the dashboard can
read. It is deliberately separate from the gateway: it drives `llama-server` over its OpenAI-compatible API, which is
the same endpoint the gateway's `llamacpp` server mode talks to, so a measurement is not distorted by gateway overhead
and can reach server features (parallel slots, KV cache types, a draft model) that chat traffic never needs.

## Requirements

- A llama.cpp build with `llama-server` and `llama-perplexity`. Point `LAB_LLAMA_BIN` at the directory that holds them:
  ```bash
  curl -L -o lc.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13525/llama-b13525-bin-ubuntu-x64.tar.gz
  tar xzf lc.tar.gz && export LAB_LLAMA_BIN=$PWD/llama-b13525
  ```
- The GGUF files, in `models/` (or `LAB_MODELS_DIR`):
  `qwen2.5-0.5b-instruct-{q4_k_m,q8_0,fp16}.gguf`, and `qwen2.5-1.5b-instruct-q4_k_m.gguf` for the speculative
  experiment.
- Python 3.10+, `httpx`, `llama-cpp-python` (only to read GGUF metadata).

## Running

```bash
python -m lab.run --experiment quantization     # Q4_K_M, Q8_0, F16
python -m lab.run --experiment optimizations    # the eight optimization experiments
python -m lab.run --experiment all --publish --gateway http://127.0.0.1:8000
python lab/render_docs.py                       # regenerate docs/inference-internals.md
```

Results land in `lab/results/<experiment>.json` and, with `--publish`, in the gateway's laboratory tables.

## What each module does

| File | Job |
| --- | --- |
| `config.py` | paths, model specs, the measurement protocol |
| `prompts.py` | the fixed measurement set, quality set and perplexity corpus |
| `server.py` | start/stop a `llama-server` per variant, sample its RSS |
| `client.py` | time one streaming completion from the client side |
| `quality.py` | perplexity (via `llama-perplexity`) and the accuracy set |
| `arch.py` | architecture read from the GGUF, and the theoretical KV size |
| `capabilities.py` | what this build advertises: flags, devices |
| `quantization.py` | the precision comparison |
| `optimizations.py` | the eight optimization experiments |
| `publish.py` | post a result to the gateway API |
| `render_docs.py` | write the internals page from the catalogue |

## Rules the code follows

1. **A number exists only if a request produced it.** A variant that cannot run is stored with `status` and a reason,
   never with a zero.
2. **Fresh process per variant.** KV cache types, slot counts and draft models are start-up flags; reusing a process
   would carry a warm cache from one variant into the next.
3. **One variable at a time.** Every comparison changes one setting and holds the model, prompts, decoding parameters,
   context and thread count fixed.
4. **Client and server numbers stay separate.** TTFT and TPOT are measured at the client, because that is what a caller
   experiences; the server's own `prompt_ms`, `predicted_ms`, `cache_n` and draft counters are reported beside them,
   never mixed in.
