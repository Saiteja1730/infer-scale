# InferScale

**An LLM inference gateway you can run on a laptop, with no API key and no GPU.**

Phase 5 of a larger build: a FastAPI gateway that authenticates a request, rate limits it, serves it from an exact or a semantic cache when it safely can, otherwise routes it to a provider, streams the answer token by token, and records what actually happened (tokens, time to first token, latency, cache outcome, and whether a real model ran). A React dashboard shows the same numbers.

![Laboratory](docs/screenshots/laboratory.png)

![Model Router](docs/screenshots/model-router.png)

![Request Scheduler](docs/screenshots/request-scheduler.png)

> Everything below describes code that exists in this repository and was executed. Where a number is measured, it says so; where a component is not built yet, it says that too.

---

## What works today (Phases 1-3)

| Capability | Status |
| --- | --- |
| FastAPI gateway, versioned `/api/v1` API, OpenAPI docs | Done |
| JWT auth (register, login, `me`), bcrypt password hashing | Done |
| Redis-backed rate limiting with in-memory fallback | Done |
| Structured JSON logs with request correlation IDs | Done |
| One error envelope for every failure | Done |
| SSE streaming with real cancellation | Done |
| Provider layer: Ollama, llama.cpp (in-process or server), simulation | Done |
| Provider health checks and configurable fallback | Done |
| React + TypeScript + Vite + Tailwind dashboard: Overview, AI Playground | Done |
| Conversations, messages and per-request metadata persisted | Done |
| Docker Compose: backend, frontend, Redis, Postgres, Qdrant | Config provided, not built here (no Docker in the build environment) |
| Exact cache: canonical keys, Redis, TTL, indexes, explicit invalidation | Done |
| Semantic cache: MiniLM embeddings, Qdrant HNSW, threshold, per-candidate validation | Done |
| Reuse guards: sensitivity, time sensitivity, numbers/dates/negation, documents, multi-turn | Done |
| Cache Analytics page: hits, misses, hit rate, bypasses, refusals, invalidation controls | Done |
| Trained complexity classifier (LR / random forest / XGBoost compared), served with its metrics | Done |
| Model router: complexity -> tier, availability, predicted latency, KV fit, explained per decision | Done |
| Latency predictor trained on 126 requests measured on this machine (test MAE 853 ms, R2 0.93) | Done |
| Resource-aware admission control: execute / queue / reject / route elsewhere | Done |
| Bounded queue, priorities with aging, per-user fairness, token budget, expiry, cancellation | Done |
| Model Router and Request Scheduler dashboard pages | Done |
| Tests: 234 unit + integration tests, plus 20 harness tests, real Redis/Qdrant/model in the infra suite | Done, all passing |
| Benchmark harness: config-driven Python sweeps, warm-up, safety limits, JSON/CSV export | Done |
| Benchmark Laboratory page: throughput, latency percentiles, queueing, cache on/off, run configuration | Done |
| Measured results at concurrency 1-100 on this box, cache off versus cache on | Done, see [docs/benchmarks.md](docs/benchmarks.md) |
| Quantization laboratory: Q4_K_M / Q8_0 / F16 measured on CPU (size, memory, TTFT, TPOT, perplexity, accuracy) | Done, see [docs/quantization.md](docs/quantization.md) |
| Optimization laboratory: prefix caching, KV cache quantization, speculative decoding, continuous batching, prefill chunking, context overflow, cancellation | Done, see [docs/inference-optimization.md](docs/inference-optimization.md) |
| Inference-internals catalogue: implemented / delegated / documented, served by the API and rendered in the UI | Done, see [docs/inference-internals.md](docs/inference-internals.md) |
| Laboratory dashboard page on stored results, with measured / unavailable status per variant | Done |
| vLLM provider adapter and Kaggle/Colab GPU notebooks | Written, **not executed** here (no GPU), see [docs/vllm-gpu-path.md](docs/vllm-gpu-path.md) |
| Phase 6 evaluation, Grafana, extended security | Not started |

The dashboard shows the not-yet-built sections greyed out with their phase label, so nobody mistakes a roadmap item for a feature.

---

## The laboratory in one paragraph

Phase 5 measures what the inference stack actually does on this machine, not what the documentation says it should.
Three precisions of one checkpoint (Q4_K_M, Q8_0, F16) are compared on file size, resident memory, time to first
token, time per output token, throughput, perplexity and a fixed accuracy set; then each optimization llama.cpp really
supports is switched on and measured. The results are stored through the gateway's own API and rendered on the
Laboratory page, with `measured`, `estimated`, `unavailable`, `not supported` and `not implemented` kept distinct so
a missing number can never be read as a zero. Headline: prefix caching cut median time to first token from 7032 ms to
286 ms, Q4_K_M cost 0.21 perplexity against F16 while running 1.8x faster, and speculative decoding made generation
20% slower on a single core despite 50% draft acceptance. Full numbers in
[docs/quantization.md](docs/quantization.md) and [docs/inference-optimization.md](docs/inference-optimization.md).

## Caching in one paragraph

Every request is keyed on its normalized messages, system instructions, model, generation parameters, context documents and user scope. That key is looked up in Redis (exact). If it misses, the query is embedded with `all-MiniLM-L6-v2` and searched in Qdrant (semantic), filtered to the same partition and validated before anything is reused: numbers, dates and negation must match exactly, and the scope, model, parameters, system prompt and documents must be identical. Sensitive and time-sensitive requests bypass both caches entirely; requests with documents or conversation history only allow exact reuse. Full detail, including the reason codes and the measured numbers, is in [docs/caching.md](docs/caching.md).

---

## Quick start

### A. Local, no model, no Docker (fastest path)

Requires Python 3.10+ and Node 20+.

```bash
cp .env.example .env                     # set SECRET_KEY to anything long
cd backend && pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000          # http://localhost:8000/docs

cd ../frontend && npm install && npm run dev   # http://localhost:5173
```

Open <http://localhost:5173>, create an account, and send a prompt. With no model installed the gateway falls back to the **simulation** provider: every such response is labelled `SIMULATION` in the UI and `"simulated": true` in the API. Nothing pretends to be a real model.

### B. Real CPU inference with llama.cpp (no Ollama, no server)

```bash
pip install -r backend/requirements-llamacpp.txt \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
./scripts/download_gguf.sh qwen2.5-0.5b          # ~400 MB into ./models
```

Then in `.env`:

```ini
LLAMACPP_MODE=inprocess
LLAMACPP_MODEL_PATH=./models/qwen2.5-0.5b-instruct-q4_k_m.gguf
LLAMACPP_MODEL_ID=qwen2.5-0.5b-instruct-q4_k_m
DEFAULT_PROVIDER=llamacpp
```

The GGUF file is loaded into the gateway process on the first request and runs on CPU. This is the path the measurements below came from.

### C. Real CPU inference with Ollama

```bash
ollama serve
ollama pull qwen2.5:0.5b        # or llama3.2:1b, qwen2.5:3b
```

```ini
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_PROVIDER=ollama
```

Ollama reports its own `prompt_eval_count` / `eval_count`, so token counts on that path are measured, not estimated.

### D. Docker Compose

```bash
docker compose up --build                 # gateway :8000, dashboard :8080, Postgres, Redis, Qdrant
docker compose --profile ollama up -d     # optional local model runtime
docker compose exec ollama ollama pull qwen2.5:0.5b
```

The backend container applies Alembic migrations on start. The dashboard is served by nginx, which proxies `/api` to the gateway with buffering disabled so SSE passes through.

---

## Architecture

```mermaid
flowchart LR
    U[Browser / API client] -->|JWT + JSON| G[FastAPI gateway]
    G --> RL[Rate limiter<br/>Redis, memory fallback]
    RL --> P[Provider registry]
    P --> H{Health check}
    H -->|healthy| O[Ollama]
    H -->|healthy| L[llama.cpp<br/>in-process or server]
    H -->|fallback| S[Simulation<br/>labelled]
    O --> ST[SSE stream]
    L --> ST
    S --> ST
    ST --> C[Client]
    G --> DB[(PostgreSQL / SQLite)]
    G --> M[In-process metrics]
    M --> D[React dashboard]
```

Phase 1 is deliberately narrow: auth → rate limit → provider → stream → record. Caching, routing and scheduling slot in between the rate limiter and the provider registry in later phases; the seams are already there (`ChatService`, `ProviderRegistry`).

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant P as Provider
    participant D as Database
    C->>G: POST /api/v1/chat/stream (JWT, messages, params)
    G->>G: validate payload, resolve provider, estimate prompt tokens
    G->>R: INCR rate-limit counter
    R-->>G: count, TTL
    G->>D: insert request row (status=streaming) + user message
    G-->>C: event: meta (provider, model, simulated, request id)
    G->>P: stream completion
    loop each token
        P-->>G: delta
        G-->>C: event: delta
        G->>G: check cancel flag / client disconnect
    end
    P-->>G: usage + finish reason
    G->>D: update request (tokens, TTFT, latency, status)
    G-->>C: event: usage, then done
```

More detail: [docs/architecture.md](docs/architecture.md) and [docs/request-lifecycle.md](docs/request-lifecycle.md).

---

## Providers

Every backend implements one interface (`app/providers/base.py`): `health()`, `list_models()`, `stream()`. The gateway never imports a provider-specific type.

| Provider | How it runs | Token accounting | Notes |
| --- | --- | --- | --- |
| `ollama` | HTTP to a local Ollama daemon | Measured (`prompt_eval_count`, `eval_count`) | Any model you have pulled |
| `llamacpp` (inprocess) | Quantized GGUF inside the gateway process via llama-cpp-python | Completion tokens from the model's tokenizer; prompt estimated | No extra service, no network |
| `llamacpp` (server) | OpenAI-compatible `/v1/chat/completions` from `llama-server` | Measured when the server reports usage | Also the path a vLLM endpoint would use in Phase 5 |
| `simulation` | Deterministic template generator | Estimated | Always labelled `simulated: true` |

**Selection and fallback.** `PROVIDER_CHAIN` is ordered. With `provider: "auto"` the gateway picks the first healthy provider. Naming a provider that is down falls through to the next healthy one, and the response reports `fallback_from`. Simulation is only used for fallback when `ALLOW_SIMULATION_FALLBACK=true`.

---

## Streaming protocol

`POST /api/v1/chat/stream` returns `text/event-stream`:

| Event | Payload |
| --- | --- |
| `meta` | `request_id`, `provider`, `provider_label`, `model`, `simulated`, `fallback_from`, `conversation_id`, generation params |
| `delta` | `{ "text": "…" }` |
| `usage` | `usage` (prompt/completion/total, `estimated`), `latency_ms`, `ttft_ms`, `tokens_per_second` |
| `done` | `finish_reason`, `conversation_id` |
| `cancelled` | partial `content`, `usage`, `latency_ms`, `ttft_ms` |
| `error` | `{ code, message, details, request_id }` |

The request id is also returned in the `X-Request-ID` response header and can be supplied by the client. `POST /api/v1/requests/{id}/cancel` sets a flag the generation loop checks between tokens: the provider stops, the partial answer is persisted, and the stream emits `cancelled`. Closing the browser tab does the same thing through a disconnect check.

![Cancelled stream](docs/screenshots/playground-cancelled.png)

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v1/auth/register` | Create an account, returns a JWT |
| POST | `/api/v1/auth/login` | Exchange credentials for a JWT |
| GET | `/api/v1/auth/me` | Current user |
| POST | `/api/v1/chat/completions` | Non-streaming completion |
| POST | `/api/v1/chat/stream` | SSE completion |
| GET | `/api/v1/models` | Models available from healthy providers |
| GET | `/api/v1/providers` | Providers with health and models |
| GET | `/api/v1/providers/health` | Health only (cheap poll) |
| GET | `/api/v1/requests` | Your request history |
| GET | `/api/v1/requests/{id}` | One request |
| POST | `/api/v1/requests/{id}/cancel` | Cancel an in-flight request |
| GET | `/api/v1/conversations` | Your conversations |
| GET | `/api/v1/conversations/{id}` | Conversation with messages |
| GET | `/api/v1/metrics` | Counters, latency percentiles, cache status |
| GET | `/api/v1/cache/stats` | Honest Phase 1 cache status (`enabled: false`) |
| GET | `/health`, `/ready` | Liveness, readiness (DB, Redis, providers) |
| GET | `/metrics` | Prometheus text exposition |
| POST | `/api/v1/benchmarks/runs` | Store a benchmark run the harness measured |
| GET | `/api/v1/benchmarks/runs` | Your stored runs |
| GET | `/api/v1/benchmarks/overview` | Runs plus the latest run per scenario |
| GET | `/api/v1/benchmarks/runs/{id}` | One run with every concurrency level |
| GET | `/api/v1/benchmarks/runs/{id}/csv` | One run as CSV |
| DELETE | `/api/v1/benchmarks/runs/{id}` | Delete a run |

Interactive docs: <http://localhost:8000/docs>.

Every error uses one shape:

```json
{ "error": { "code": "rate_limited", "message": "Rate limit of 20 requests per 60s exceeded",
             "details": { "retry_after_seconds": 12 }, "request_id": "req_…",
             "timestamp": "2026-12-19T19:30:00+00:00" } }
```

---

## Measured results

Real numbers from this repository's own runs, on the machine it was developed on: **1 vCPU, 2 GB RAM, no GPU**, Qwen2.5-0.5B-Instruct **Q4_K_M** GGUF, llama.cpp in-process.

| Request | Prompt tokens | Completion tokens | TTFT | End-to-end | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| "Say hello in five words." | 14 | 6 | 622 ms | 755 ms | 45.2 |
| "What is 2+2? Answer briefly." | 18 | 7 | 187 ms | 340 ms | 45.9 |
| "Explain in three sentences why a gateway caches responses." | 29 | 75 | 945 ms | 3.19 s | 33.4 |

What is measured: TTFT and end-to-end latency are wall-clock around the provider call; completion tokens come from the model's tokenizer; tokens/s is completion tokens divided by the decoding window. Prompt tokens on the llama.cpp path are estimated locally (the provider does not report them while streaming) and every API response flags that with `usage.estimated`.

Cache measurements from the same machine, with Redis 7.2.5, Qdrant 1.12.4 and `all-MiniLM-L6-v2` running for real:

| Request | Latency | Outcome |
| --- | --- | --- |
| first ask ("What is the capital of France?") | 1.9 s | miss, real generation |
| identical repeat | 2.8 ms | exact hit |
| paraphrase ("What's the capital city of France?") | 3.3 ms | semantic hit at 0.9567 |
| "Refunds take 30 business days" after "...5 business days" | 0.5 s | refused: 0.9339, `numeric_mismatch` |
| sensitive question | 2.0 s | bypassed (`sensitive`) |
| time-sensitive question | 2.0 s | bypassed (`dynamic`) |

A cache lookup costs about 8 ms on average including the embedding step.

What is **not** claimed: no GPU numbers, no vLLM numbers, no throughput at concurrency (there is no scheduler yet, and a single 1 vCPU box says nothing about a server). First-token latency includes model load on the very first request after start.

---

## Benchmarks

Phase 4 measures the gateway instead of describing it. Two sweeps, identical
prompts and settings, differing only in `CACHE_ENABLED`, at submitted
concurrency 1, 5, 10, 25, 50 and 100, with warm-up requests before every level:

```bash
benchmarks/run_sweep.sh cache_off
benchmarks/run_sweep.sh cache_on
```

The harness records TTFT, TPOT, end-to-end latency, P50/P95/P99, requests per
second, generated tokens per second, active versus submitted concurrency, queue
wait, cache hit rate, error rate and gateway memory, together with the hardware,
model, quantization, package versions and the gateway's own scheduler and cache
settings. Results land in `benchmarks/results/`, in the API, and on the
Benchmark Laboratory page. Full method, numbers and caveats:
[docs/benchmarks.md](docs/benchmarks.md).

Headline, measured on one vCPU with no GPU (Qwen2.5-0.5B-Instruct Q4_K_M, llama.cpp in-process):

| Submitted concurrency | cache off: RPS / e2e p95 / TTFT p95 | cache on: RPS / e2e p95 / hit rate |
|---|---|---|
| 1 | 0.35 req/s / 2.88 s / 419 ms | 0.47 req/s / 2.86 s / 25% |
| 5 | 0.35 req/s / 14.18 s / 11.72 s | 28.24 req/s / 242 ms / 100% |
| 10 | 0.36 req/s / 26.75 s / 24.27 s | 27.42 req/s / 353 ms / 100% |
| 25 | 0.36 req/s / 66.19 s / 63.70 s | 24.97 req/s / 993 ms / 100% |
| 50 | 0.35 req/s / 135.29 s / 132.86 s | 25.52 req/s / 1.89 s / 100% |
| 100 | 0.35 req/s / 270.48 s / 268.00 s | 21.23 req/s / 4.55 s / 100% |

Every level above is a measured run; the queue wait, active slot count and memory behind each number are in [docs/benchmarks.md](docs/benchmarks.md).


## Testing

```bash
cd backend && python -m pytest        # 189 passed
cd frontend && npx tsc -b && npm run build
./scripts/smoke.sh                    # end-to-end against a running gateway
```

Covered: token estimation, password hashing and JWT edge cases (expired, forged, wrong key), rate limiter windows and Redis-failure fallback, SSE framing, simulation determinism and cancellation, metrics/percentiles, provider selection and fallback, auth flows and the error envelope, request validation, streaming event order, mid-stream cancellation with database state, per-user isolation, conversation persistence, fallback labelling.

Phase 2 adds: canonical cache keys (every component that changes an answer changes the key), guard detection for sensitive and time-sensitive text, number/date/negation extraction, per-candidate validation with a named reason for every refusal, exact-cache storage/TTL/invalidation, counter arithmetic, embedder behaviour including the labelled fallback, 28 API-level cache tests (hits, guards, isolation, invalidation, streaming replay), and an infrastructure suite that runs against real Redis, real Qdrant and the real embedding model (it skips itself when they are absent).

Integration tests use a `MockProvider` so they need no model. The numbers above come from separate runs against the real GGUF, and `scripts/smoke.sh` repeats that path against whatever provider the gateway has.

---

## Security notes

- Passwords hashed with bcrypt (cost 12); no default account and no seeded credentials.
- JWTs signed HS256 with `SECRET_KEY`; in development an ephemeral key is generated and a warning logged, so tokens stop working after a restart rather than falling back to a built-in secret. `ENVIRONMENT=production` refuses to start without `SECRET_KEY`.
- Rate limits per user (and per IP for register/login) via Redis, degrading to a local counter if Redis is unreachable instead of failing open.
- Every query is scoped to the authenticated user; another user's request or conversation returns 404.
- Input limits: message length, 200 messages, `MAX_INPUT_TOKENS`, `MAX_OUTPUT_TOKENS`, bounded `max_tokens`.
- CORS is an explicit allowlist, not `*`.
- `.env` is gitignored; `.env.example` contains placeholders only.

Not implemented yet: refresh tokens, API keys, admin RBAC, audit log table, per-tenant quotas. Those belong to Phase 6 and are listed as such.

---

## Limitations (read before the interview)

1. **The benchmark numbers describe one vCPU.** They are end-to-end for this machine, with the load generator sharing the only core, and they say nothing about server hardware. No GPU number exists because there is no GPU.
2. **Metrics are per process.** With multiple replicas each exposes its own counters; Prometheus is the intended aggregator (the endpoint exists, the scrape config does not yet).
3. **Prompt tokens on the in-process llama.cpp path are estimated.** Completion tokens are tokenizer-accurate.
4. **Docker was not run in the build environment.** The Dockerfiles and Compose file are written against real base images and the app's actual start command, but they have not been built here. Native runs are verified.
5. **The frontend ships no test suite yet** (type-check and production build pass). Browser tests are a Phase 6 item.
6. **No per-token streaming timeout**; there is an overall provider timeout (`PROVIDER_TIMEOUT_SECONDS`).

---

## Project layout

```
backend/
  app/
    api/v1/        auth, chat, providers, requests, conversations, metrics
    core/          config, logging, errors, security, middleware
    database/      SQLAlchemy models and async session
    inference/     orchestration, cancellation registry, SSE, token estimates
    providers/     base interface, ollama, llama.cpp, simulation, registry
    ratelimit/     Redis + memory limiter
    observability/ in-process metrics and Prometheus text
  migrations/      Alembic
  tests/           unit + integration
frontend/
  src/pages/       Login, Overview, Playground, CacheAnalytics, ModelRouter, Scheduler, Benchmarks
  src/lib/         typed API client, SSE reader, auth context
  src/components/  layout, badges, stat cards, icons
docs/              architecture, request lifecycle, interview notes
scripts/           dev, smoke, model download
docker-compose.yml, Makefile, .env.example
```

`benchmarks/` holds the Phase 4 harness (runner, Locust file, config, results).
`ml/` holds the trained classifier and latency predictor with their training
scripts. `notebooks/` and `infrastructure/` are still placeholders.

---

## Documentation

- [Architecture](docs/architecture.md) — components, data model, storage choices, concurrency and cancellation.
- [Request lifecycle](docs/request-lifecycle.md) — one request, step by step, including failure paths.
- [Caching](docs/caching.md) — keys, guards, semantic validation, invalidation, counters and measured results.
- [Interview notes](docs/interview-notes.md) — the decisions and trade-offs behind the code, and what is library-provided versus written here.

## License

MIT — see [LICENSE](LICENSE).
