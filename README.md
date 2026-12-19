# InferScale

**An LLM inference gateway you can run on a laptop, with no API key and no GPU.**

InferScale sits in front of one or more model backends and does the work a gateway is supposed to do:
authenticate the caller, rate limit them, answer from a cache when reuse is provably safe, route the request
to a model it can actually serve, admit it into a bounded queue instead of melting the box, stream the answer
back token by token, and record what really happened. Then it measures itself: throughput, latency, quality,
memory, and what each optimization bought.

Everything below describes code in this repository that was executed. Where a number is measured it says so;
where something could not run on this machine it says that instead.

![Response quality evaluation](docs/screenshots/evaluation.png)

![Laboratory](docs/screenshots/laboratory.png)

![Benchmark Laboratory](docs/screenshots/benchmarks.png)

---

## The problem and the aim

Serving an LLM is not one problem, it is six that collide: cost, latency, throughput, quality, memory and
safety. A person building on top of a model usually gets one of them at a time. A production gateway has to
trade them against each other, and it has to be able to say *why* it made each trade.

**Aim.** Build a gateway that runs on a single CPU-only machine with a quantized open model, and that is
honest about every number it reports: a cache hit is a hit only when the reuse guards agree, a routing
decision comes with its reasons, a benchmark row exists only if it was measured, and a quality score comes
from rule-based checks rather than from a model's opinion of itself.

**What that looks like when it works.** One request travels: auth → rate limit → trace start → cache lookup
with reuse guards → complexity classification → routing with a written explanation → admission control with a
bounded queue → provider stream → persistence → metrics, logs and a trace span per stage. Any stage can refuse
the request, and every refusal has a name.

---

## What works today (Phases 1-6)

| Capability | Status |
| --- | --- |
| FastAPI gateway, versioned `/api/v1`, OpenAPI docs | Done |
| JWT auth, bcrypt-sha256 password hashing, refresh-free tokens | Done |
| API keys: hashed at rest, shown once, revocable, per-key rate limits | Done |
| RBAC: user and admin roles, restricted admin endpoints, bootstrap promotion | Done |
| Audit log: register, login success and failure, key lifecycle, admin actions, deletions | Done |
| Redis-backed rate limiting with in-memory fallback | Done |
| Structured JSON logs with request correlation ids, plus per-request traces | Done |
| Body size limit, security headers, one error envelope for every failure | Done |
| SSE streaming with real cancellation | Done |
| Providers: Ollama, llama.cpp (in-process or server), vLLM (written, not executed), simulation | Done |
| Exact cache (Redis) and semantic cache (Qdrant + MiniLM) with reuse guards | Done |
| Trained complexity classifier, served with its own metrics | Done |
| Model router: complexity → tier, availability, predicted latency, KV fit, explained per decision | Done |
| Latency predictor trained on measurements from this machine | Done |
| Admission control: execute / queue / reject / route elsewhere, bounded queue, fairness | Done |
| Benchmark harness: config-driven sweeps, warm-up, safety limits, JSON and CSV | Done |
| Quantization and optimization laboratory: nine experiments, all executed here | Done |
| Response quality evaluation: 48 items, six categories, rule-based scoring, three configurations | Done |
| Prometheus metrics: requests, errors, latency, TTFT, TPOT, tokens, cache, routing, provider health | Done |
| Grafana dashboard (13 panels) and Prometheus scrape config | Config provided, not built here (no Docker) |
| Evaluation dashboard page on real stored results | Done |
| Tests: 276 backend passed + 6 skipped, 20 benchmark harness, 19 evaluation | Done, all passing |
| GitHub Actions: lint, type-check, tests, migrations, frontend build, Docker builds | Written, not run here (no GitHub runner) |
| GPU path: vLLM adapter and Kaggle/Colab notebooks | Written, **not executed** (no GPU) |
| Deployment | Not done: build locally, push to GitHub, hosting decided separately |

---

## Measured results

Every number in this section came from a real run on the machine this was built on: **1 vCPU (Xeon Platinum
8375C), 2 GB RAM, no GPU**, Qwen2.5-0.5B-Instruct as GGUF, llama.cpp build b13525.

### Response quality across quantizations (Phase 6)

48 authored items across six categories, scored by rule-based checks (no model grading a model). 48 items ×
3 configurations = 144 scored answers, stored through the gateway's own API.

| Configuration | Accuracy | Median latency | TTFT p50 | Peak RSS | File size | Seconds per correct answer |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 33/48 = 68.8% | 1,446 ms | 545 ms | 533 MB | 398 MB | 2.10 s |
| Q8_0 | 36/48 = 75.0% | 1,382 ms | 514 ms | 629 MB | 531 MB | 1.84 s |
| F16 | 36/48 = 75.0% | 2,458 ms | 1,056 ms | 1,328 MB | 1,266 MB | 3.28 s |

Per category (Q4 / Q8 / F16 out of 8): factual 6/6/7, reasoning 2/3/2, coding 5/5/5, math 5/7/7, JSON 7/7/7,
context-grounded 8/8/8.

What that says: Q4 gives up three correct answers against Q8 and is *slower per correct answer* on this box;
F16 buys nothing over Q8 while costing 2.2× the memory and 1.8× the latency; reasoning is where a 0.5B model
collapses; grounded answering is where it is flawless. Mean semantic similarity (0.69-0.72) sits close to
accuracy (0.69-0.75) and disagrees with it item by item, which is why the harness reports similarity and never
uses it as a verdict. Full method and the item-by-item failures: [docs/evaluation.md](docs/evaluation.md).

### Throughput and latency under load (Phase 4)

| Submitted concurrency | cache off: req/s / e2e p95 / TTFT p95 | cache on: req/s / e2e p95 / hit rate |
|---|---|---|
| 1 | 0.35 / 2.88 s / 419 ms | 0.47 / 2.86 s / 25% |
| 5 | 0.35 / 14.18 s / 11.72 s | 28.24 / 242 ms / 100% |
| 10 | 0.36 / 26.75 s / 24.27 s | 27.42 / 353 ms / 100% |
| 25 | 0.36 / 66.19 s / 63.70 s | 24.97 / 993 ms / 100% |
| 50 | 0.35 / 135.29 s / 132.86 s | 25.52 / 1.89 s / 100% |
| 100 | 0.35 / 270.48 s / 268.00 s | 21.23 / 4.55 s / 100% |

One vCPU generates ~0.35 req/s and nothing about concurrency changes that; what changes is the queue, and the
cache is the only thing that turns concurrency into throughput. Method and caveats:
[docs/benchmarks.md](docs/benchmarks.md).

### What each optimization actually did (Phase 5)

Prefix caching cut median time to first token from 7,032 ms to 286 ms (24.6×) on a ~660-token shared prefix.
KV cache quantization at 8k context moved resident memory 668 → 623 → 599 MB for f16/q8_0/q4_0 KV, against
theoretical cache sizes of 96/51/27 MB, so the measurement and the formula agree. Speculative decoding made
generation **20% slower** on one core despite 50% draft acceptance, because the draft competes with the target
for the same core. Full numbers: [docs/quantization.md](docs/quantization.md),
[docs/inference-optimization.md](docs/inference-optimization.md).

---

## Quick start

### A. No model, no Docker (fastest path)

```bash
cp .env.example .env                      # set SECRET_KEY to anything long
cd backend && pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000           # http://localhost:8000/docs

cd ../frontend && npm install && npm run dev    # http://localhost:5173
```

With no model installed the gateway falls back to the **simulation** provider: every such response is
labelled `SIMULATION` in the UI and `"simulated": true` in the API. Nothing pretends to be a real model.

### B. Real CPU inference with llama.cpp in-process

```bash
pip install -r backend/requirements-llamacpp.txt \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
./scripts/download_gguf.sh qwen2.5-0.5b        # ~400 MB into ./models
```

```ini
LLAMACPP_MODE=inprocess
LLAMACPP_MODEL_PATH=./models/qwen2.5-0.5b-instruct-q4_k_m.gguf
LLAMACPP_MODEL_ID=qwen2.5-0.5b-instruct-q4_k_m
DEFAULT_PROVIDER=llamacpp
```

### C. llama.cpp server mode (what the laboratory and evaluation drive)

```bash
# a CPU build of llama.cpp; b13525 is the one used here
curl -L -o lc.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13525/llama-b13525-bin-ubuntu-x64.tar.gz
tar xzf lc.tar.gz && export LAB_LLAMA_BIN=$PWD/llama-b13525

llama-server -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8080 -c 4096
```

```ini
LLAMACPP_MODE=server
LLAMACPP_BASE_URL=http://localhost:8080
DEFAULT_PROVIDER=llamacpp
```

### D. Ollama

```bash
ollama serve && ollama pull qwen2.5:0.5b
```

```ini
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_PROVIDER=ollama
```

### E. Docker Compose

```bash
docker compose up --build                   # gateway :8000, dashboard :8080, Postgres, Redis, Qdrant
docker compose --profile ollama up -d       # optional local model runtime
docker compose --profile observability up -d   # Prometheus :9090, Grafana :3000
```

The Dockerfiles and Compose file are written against real base images and the app's actual start command, but
**they were not built in this environment** (no Docker). The observability profile and the Grafana dashboard
are likewise config-only here.

### F. Optional GPU path (not executed here)

`app/providers/vllm.py` speaks the OpenAI-compatible API and reads `/version`, the prefix-cache counters and
the queue length. `notebooks/kaggle_gpu_lab.ipynb` and `notebooks/colab_gpu_lab.ipynb` reproduce the
laboratory experiments on a free GPU. None of it ran on this machine: there is no GPU.
See [docs/vllm-gpu-path.md](docs/vllm-gpu-path.md).

---

## Architecture

### High level

```mermaid
flowchart TB
    subgraph Client
        B[Browser dashboard]
        S[Script with API key]
    end
    subgraph Gateway["FastAPI gateway"]
        MW[Request context<br/>correlation id + trace + body limit + headers]
        AUTH[Auth<br/>JWT or API key + RBAC]
        RL[Rate limiter<br/>Redis, memory fallback]
        CACHE[Cache layer<br/>exact + semantic + guards]
        ROUTER[Model router<br/>complexity → tier, latency, KV fit]
        ADMIT[Admission control<br/>execute / queue / reject / elsewhere]
        PROV[Provider registry<br/>ollama / llamacpp / vllm / simulation]
        OBS[Metrics, traces, audit]
    end
    DB[(Postgres or SQLite)]
    REDIS[(Redis)]
    QDRANT[(Qdrant)]
    PROM[(Prometheus)]
    GRAF[(Grafana)]

    B --> MW
    S --> MW
    MW --> AUTH --> RL --> CACHE --> ROUTER --> ADMIT --> PROV
    CACHE --> REDIS
    CACHE --> QDRANT
    GATEWAY --> DB
    OBS --> PROM --> GRAF
```

### One streaming request, end to end

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant Q as Qdrant
    participant M as llama.cpp
    participant D as Database
    C->>G: POST /api/v1/chat/stream (JWT or isk_ key)
    G->>G: correlation id, trace begin, body limit, auth, RBAC
    G->>R: rate-limit counter (per user, or per key)
    G->>G: span routing: complexity → tier → candidate with reasons
    G->>R: exact cache lookup (canonical key, user scope)
    alt exact miss and reusable
        G->>Q: semantic search (same scope, threshold)
        Q-->>G: candidate + similarity
        G->>G: validate: numbers, dates, negation, docs, params
    end
    alt cache hit
        G-->>C: meta (cache hit, kind, similarity), replay, done
    else cache miss
        G->>G: span admission: slot, queue, or reject
        G->>D: request row + user message
        G->>M: completion stream
        loop each token
            M-->>G: delta
            G-->>C: event: delta
            G->>G: cancel flag / disconnect check
        end
        G->>D: tokens, TTFT, latency, cache provenance
        G->>G: span provider_stream, metrics, trace finish
        G-->>C: usage, done
    end
```

More: [docs/architecture.md](docs/architecture.md), [docs/request-lifecycle.md](docs/request-lifecycle.md).

---

## Stack and why

| Choice | Why this and not the alternative |
| --- | --- |
| **FastAPI + Pydantic** | The request/response contract is the product here; Pydantic validates it and OpenAPI documents it for free. Django would bring an ORM and admin we do not need. |
| **SQLAlchemy 2 async + Alembic** | SQLite on a laptop and Postgres in Compose from one schema, with migrations that are checked in CI. |
| **llama.cpp** | It runs a real model on a CPU with no GPU and no daemon, and it exposes the knobs the laboratory measures (KV types, slots, speculation, prefill chunking). |
| **Redis** | Exact cache and rate-limit counters need atomic ops and a TTL. A dict would lose state on restart and cannot be shared. |
| **Qdrant** | Semantic cache needs ANN search with payload filters for tenant scope. Brute force is fine at test scale, not at cache scale. |
| **MiniLM (`all-MiniLM-L6-v2`)** | 384 dimensions, 90 MB, CPU-fast. The cache compares short queries; a large embedder would cost more than the generation it saves. |
| **scikit-learn / XGBoost** | The complexity classifier and latency predictor are tabular models on a few thousand rows. A neural net would not beat XGBoost here and would be harder to explain. |
| **React + Vite + Tailwind + Recharts** | The dashboard's job is to show numbers honestly. Recharts draws from the API payload; nothing is mocked in the UI. |
| **Hand-written Prometheus text** | Keeps the dependency list small, and the exposition is testable line by line. `prometheus_client` is a fine alternative if you prefer counters as objects. |

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v1/auth/register` | Create an account, returns a JWT |
| POST | `/api/v1/auth/login` | Exchange credentials for a JWT |
| GET | `/api/v1/auth/me` | Current user |
| POST | `/api/v1/auth/keys` | Create an API key (returned once) |
| GET | `/api/v1/auth/keys` | List your keys (prefixes only) |
| DELETE | `/api/v1/auth/keys/{id}` | Revoke a key |
| POST | `/api/v1/chat/completions` | Non-streaming completion |
| POST | `/api/v1/chat/stream` | SSE completion with cancellation |
| GET | `/api/v1/models` | Models available from healthy providers |
| GET | `/api/v1/providers`, `/providers/health` | Provider inventory and health |
| GET | `/api/v1/requests`, `/requests/{id}` | Your request history |
| POST | `/api/v1/requests/{id}/cancel` | Cancel an in-flight request |
| GET | `/api/v1/conversations`, `/{id}` | Your conversations |
| GET | `/api/v1/metrics` | Counters, latency percentiles, cache status |
| GET | `/api/v1/cache/stats`, `/config`, `/entries` | Cache state and invalidation |
| GET | `/api/v1/router/...` | Complexity prediction and routing decisions |
| GET | `/api/v1/scheduler/...` | Slots, queue, admission counters |
| POST/GET/DELETE | `/api/v1/benchmarks/runs...` | Benchmark runs, CSV export |
| POST/GET/DELETE | `/api/v1/lab/experiments...` | Laboratory experiments and trials |
| POST/GET/DELETE | `/api/v1/evaluation/runs...` | Quality evaluation runs, results, CSV |
| GET | `/api/v1/traces`, `/traces/{request_id}` | Per-request traces (own account) |
| GET | `/api/v1/admin/users`, `/audit`, `/stats` | Admin only: accounts, audit trail, counts |
| GET | `/health`, `/ready` | Liveness, readiness |
| GET | `/metrics` | Prometheus exposition (token if `METRICS_TOKEN` is set) |

Interactive docs: <http://localhost:8000/docs>. Full reference: [docs/api.md](docs/api.md).

Every error uses one shape:

```json
{ "error": { "code": "rate_limited", "message": "Rate limit of 20 requests per 60s exceeded",
             "details": { "retry_after_seconds": 12 }, "request_id": "req_…",
             "timestamp": "2026-12-19T19:30:00+00:00" } }
```

---

## Database schema

Nine tables, all reachable from one Alembic chain (`4376b8a8e6db` → `f7c2a9d4e610`).

```mermaid
erDiagram
    users ||--o{ conversations : owns
    users ||--o{ inference_requests : makes
    users ||--o{ api_keys : holds
    users ||--o{ audit_log : generates
    users ||--o{ benchmark_runs : stores
    users ||--o{ lab_experiments : stores
    users ||--o{ evaluation_runs : stores
    conversations ||--o{ messages : contains
    benchmark_runs ||--o{ benchmark_measurements : has
    lab_experiments ||--o{ lab_trials : has
    evaluation_runs ||--o{ evaluation_results : has
```

`inference_requests` is the audit trail of inference: provider, model, simulated flag, tokens, TTFT,
latency, cache hit and kind, cache bypass reason, complexity, routing decision as JSON, admission decision,
queue wait. Full column-by-column reference: [docs/database-schema.md](docs/database-schema.md).

---

## ML training workflows

Two models are trained here, both from data produced on this machine.

```bash
make ml-data        # build the complexity dataset from five public corpora + authored cases
make train-router   # compare logistic regression, random forest, XGBoost (± embeddings)
make measure-latency  # measure real generations, resumable, on this box
make train-latency  # fit the latency predictor on those measurements
```

**Complexity classifier.** 1,323 prompts from oasst1, Dolly-15k, GSM8K, MBPP and HumanEval plus 72 authored
hard cases. Labels are synthetic from a documented weighted rubric, and every surface says so. XGBoost on
tabular features won: held-out accuracy 0.969, macro-F1 0.963. On 48 prompts hand-labelled without the rubric,
accuracy is 0.750 with complex recall 0.44: the model under-calls "complex", and that weakness is published
rather than smoothed over.

**Latency predictor.** 126 real generations measured on this box across prompt lengths, output budgets and
concurrency 1-3, splits grouped by configuration. Test MAE 853 ms, R² 0.931. Every prediction ships with its
measured error, and the router falls back to a labelled heuristic when the artifact is missing.

More: [docs/ml-workflows.md](docs/ml-workflows.md).

---

## Benchmark methodology

The harness is config-driven (`benchmarks/config/sweep.json`): warm-up before every level, a measured burst at
each submitted concurrency, sampling of gateway RSS, system memory and the gateway's own active/queue counts
once a second, and hard safety limits (per-request timeout, wall cap per level, error-rate abort, total request
budget). It records TTFT, TPOT, end-to-end latency, P50/P95/P99, requests per second, generated tokens per
second, active versus submitted concurrency, queue wait, cache hit rate, error rate and memory, plus the
hardware, model, quantization, package versions, git commit and the exact env the gateway started with. A level
the box cannot run is stored as a skipped row with a reason, never invented.

```bash
benchmarks/run_sweep.sh cache_off
benchmarks/run_sweep.sh cache_on
```

## Evaluation methodology

The evaluation harness (`eval/`) sends a fixed dataset to a real model, one fresh `llama-server` per
configuration, prompt cache off, temperature 0. Each answer is scored by rule-based checks:
`contains_all`, `regex_any`/`regex_none` (negation traps), `numeric` with tolerance, `json_schema` (type,
required, properties, items, enum, min/maxItems), `json_value`, and `grounded` (required fact present, forbidden
value absent). An item counts as correct only when every check passes. Semantic similarity is computed and
reported separately, and is never used to decide correctness, because two answers can be 0.97 similar and
disagree about a number.

```bash
python -m eval.run --configs q4_k_m,q8_0,fp16        # full run, resumable
python -m eval.run --report-only --publish           # re-score and POST to a running gateway
```

---

## Observability

- **Prometheus** at `/metrics`: `inferscale_requests_total{provider,model,status,simulated}`,
  `inferscale_request_errors_total{code}`, `inferscale_request_duration_seconds` (histogram),
  `inferscale_ttft_seconds`, `inferscale_tpot_seconds`, `inferscale_active_requests`,
  `inferscale_queue_depth`, `inferscale_tokens_total{direction}`, `inferscale_model_tokens_total`,
  `inferscale_cache_events_total{outcome}` plus the shared cache counters, `inferscale_routing_decisions_total`,
  `inferscale_provider_health{provider}`, `inferscale_scheduler_*`, `inferscale_build_info`.
- **Grafana**: `infrastructure/grafana/dashboards/inferscale-gateway.json`, 13 panels, every query reading a
  metric the gateway really exposes. Loaded by provisioning in `docker compose --profile observability up`.
- **Traces**: one trace per request with spans for routing, cache lookup, admission, provider stream and
  persistence, readable at `/api/v1/traces`. Bounded in-process buffer (`TRACE_BUFFER_SIZE`, default 500).
- **Logs**: one JSON line per event with `request_id`, `user_id`, `trace_id`, `auth_method`.

No GPU metrics exist because there is no GPU. There is no invented panel, no placeholder series.

---

## Security design

- Passwords: SHA-256 pre-hash then bcrypt cost 12 (`bcrypt_sha256$…`). Legacy bcrypt hashes still verify and
  upgrade on next login. A 100-character password and the same password truncated at 72 characters are
  different credentials, which is the whole point.
- Tokens: HS256 JWTs with `sub`, `exp`, `nbf`, `jti`, `type=access`; issuer optional and verified when set;
  ephemeral key in development so tokens die at restart rather than fall back to a default secret.
- API keys: `isk_…`, stored only as SHA-256 digests, shown once, revocable, expiring on request, rate limited
  per key.
- RBAC: `user` and `admin`; every admin route depends on `require_admin`; registration cannot mint an admin;
  `BOOTSTRAP_ADMIN_EMAIL` promotes the first operator; an admin cannot disable or demote themselves.
- Tenant isolation: every query is scoped to the authenticated user; another user's request, conversation,
  benchmark, lab experiment or evaluation run returns 404. The cache partition is the user id, and
  `CACHE_SHARE_ACROSS_USERS` is false by default.
- Resource limits: message count and length, `MAX_INPUT_TOKENS`, bounded `MAX_OUTPUT_TOKENS`, request body cap
  (413), bounded queues, per-user concurrency, ingestion bounds on every result-storing endpoint.
- Audit: append-only `audit_log` with credential-shaped fields redacted before they are written.
- Transport: explicit CORS allowlist, security headers on every response, `/metrics` behind a token when
  configured, and production refuses to start with a short `SECRET_KEY` or an open metrics endpoint.

Details and the reasoning, including what is *not* covered: [docs/security.md](docs/security.md).

---

## What InferScale implements, and what the inference libraries provide

This distinction is the one interviewers ask about, so it is a table rather than a paragraph.

| Mechanism | Who does it |
| --- | --- |
| Request auth, RBAC, API keys, audit | InferScale (`app/core/security.py`, `app/api/deps.py`, `app/core/audit.py`) |
| Rate limiting | InferScale (`app/ratelimit/`) |
| Exact cache, semantic cache, reuse guards | InferScale (`app/cache/`); embeddings by sentence-transformers, ANN by Qdrant |
| Complexity classification, latency prediction, routing | InferScale (`app/routing/`, `ml/`) |
| Admission control, queue, fairness, KV-cache fit estimate | InferScale (`app/scheduling/`) |
| SSE framing, cancellation, token accounting | InferScale (`app/inference/`) |
| Metrics, traces, audit | InferScale (`app/observability/`, `app/core/audit.py`) |
| Benchmark and evaluation harnesses | InferScale (`benchmarks/`, `eval/`, `lab/`) |
| Weight quantization (Q4_K_M, Q8_0, F16) | llama.cpp: InferScale selects the file and measures it |
| KV cache quantization, slots, speculative decoding, prefill chunking, context shift | llama.cpp: InferScale sets the flags and measures them |
| Continuous batching, PagedAttention, FlashAttention, prefix caching inside the engine | llama.cpp (and vLLM on the GPU path): InferScale documents them and, for prefix caching, measures the effect |
| Prefix-aware routing across replicas | Not implemented: documented, with the reason |
| GPU execution, tensor parallelism | Not available on this machine: vLLM adapter and notebooks exist, unexecuted |

The full catalogue, including the 16 mechanisms the brief names and where each one lives, is generated from
code into [docs/inference-internals.md](docs/inference-internals.md) and served at `/api/v1/lab/internals`.

---

## Testing

```bash
cd backend && python -m pytest        # 276 passed, 6 skipped (infra suite skips without Redis/Qdrant)
PYTHONPATH=. python -m pytest eval/tests        # 19 passed
PYTHONPATH=. python -m pytest benchmarks/tests  # 20 passed
cd frontend && npx tsc -b && npm run build
./scripts/smoke.sh                              # end-to-end against a running gateway
```

Covered: token estimation, password hashing and JWT edge cases, API keys (create, use, revoke, isolation),
RBAC and admin guards, audit redaction, body limits, security headers, metrics token, Prometheus exposition and
histogram correctness, rate limiter windows and Redis-failure fallback, SSE framing, cancellation, cache keys
and guards, semantic validation, routing and admission, benchmark harness arithmetic, evaluation scoring
(every check type), dataset shape, report rendering, per-user isolation across every resource.

---

## Limitations (read before the interview)

1. **Everything here describes one vCPU.** The benchmark numbers include the load generator sharing the only
   core. They say nothing about server hardware, and no GPU number exists because there is no GPU.
2. **The quality dataset is small and authored for this project.** 48 items make a regression signal, not a
   leaderboard. One item moves accuracy by about two percentage points.
3. **Rule-based scoring is strict about form.** A correct answer phrased unexpectedly is scored wrong; the
   failure list exists so that can be inspected rather than hidden.
4. **Metrics and traces are per process.** With several replicas each exposes its own numbers; Prometheus is
   the aggregator, and traces are an in-process ring buffer, not distributed tracing.
5. **Docker and the GitHub Actions workflow were not executed here.** No Docker daemon, no runner.
6. **Prompt tokens on the in-process llama.cpp path are estimated**; completion tokens are tokenizer-accurate.
7. **No refresh tokens and no per-tenant quotas.** Tokens are short-lived by configuration, and quotas are
   per-user rate limits rather than billing tiers.
8. **The semantic cache can still be wrong** in the ways embeddings are wrong. The guards catch numbers, dates,
   negation, documents and parameter drift; they cannot catch a confident paraphrase of a false premise.

## Future improvements

- Distributed tracing (OpenTelemetry export) instead of the in-process buffer.
- Per-tenant quotas and cost accounting on top of the existing token counters.
- A second real model tier so routing changes the answer, not only the explanation.
- Prefix-aware routing across replicas, once there is more than one replica.
- A larger, externally reviewed evaluation set with human-labelled difficulty.
- The GPU path actually executed, with the notebook results checked in.

---

## Documentation

- [Architecture](docs/architecture.md) — components, data model, concurrency, cancellation.
- [Request lifecycle](docs/request-lifecycle.md) — one request, stage by stage, including failure paths.
- [API reference](docs/api.md) — every endpoint, auth, errors, examples.
- [Database schema](docs/database-schema.md) — tables, columns, indexes, migration chain.
- [Security](docs/security.md) — threat model, controls, what is not covered.
- [Observability](docs/observability.md) — metrics, dashboard, traces, log fields.
- [Caching](docs/caching.md) — keys, guards, semantic validation, invalidation, measured results.
- [Routing](docs/routing.md), [Scheduling](docs/scheduling.md) — the decisions and their reasons.
- [Benchmarks](docs/benchmarks.md) — method, numbers, caveats.
- [Evaluation](docs/evaluation.md) — dataset, scoring rules, measured quality.
- [Quantization](docs/quantization.md), [Inference optimization](docs/inference-optimization.md),
  [Inference internals](docs/inference-internals.md) — what each mechanism is and who implements it.
- [ML workflows](docs/ml-workflows.md) — dataset construction, training, metrics, weaknesses.
- [Interview notes](docs/interview-notes.md) — decisions and trade-offs behind the code.
- [Resume description](docs/resume.md) — a project entry that claims only verified work.

## License

MIT. See [LICENSE](LICENSE).
