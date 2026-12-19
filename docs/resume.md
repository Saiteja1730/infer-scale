# Resume-ready project description

Every claim below is implemented in this repository and was executed on the build machine (one vCPU, 2 GB RAM,
no GPU). Nothing here is a roadmap item dressed as a feature. Numbers are the measured ones, with the machine
stated, because an unqualified benchmark number is the easiest thing to be caught on in an interview.

---

## InferScale — LLM inference and optimization platform (personal project)

**One line.** A production-shaped LLM inference gateway that runs a quantized model on a CPU-only machine, and
measures its own throughput, latency, memory and answer quality.

**What I built**

- **Gateway.** FastAPI service with JWT and hashed API-key authentication, RBAC, an append-only audit log, Redis
  rate limiting with in-memory fallback, request size limits, security headers and one error envelope for every
  failure. Server-Sent Events streaming with real cancellation: the provider stops, the partial answer is
  persisted, and the client gets a `cancelled` event.
- **Caching.** Exact cache on Redis and semantic cache on Qdrant with MiniLM embeddings, plus reuse guards that
  refuse a match when numbers, dates, negation, documents or generation parameters differ. Measured: an
  identical repeat answers in 2.8 ms against 1.9 s for generation, and a paraphrase hits at 0.9567 similarity.
- **Routing.** A trained complexity classifier (XGBoost, 0.969 held-out accuracy on rubric labels, 0.750 on 48
  hand-labelled prompts) and a latency predictor (test MAE 853 ms, R² 0.931) feed a policy that picks a model
  tier and writes an explanation for every decision.
- **Scheduling.** Admission control with execute/queue/reject/route-elsewhere, a bounded queue with priorities,
  aging, per-user fairness, token budgets, queue expiry and KV-cache fit estimation.
- **Measurement.** A config-driven benchmark harness (concurrency 1-100, warm-up per level, safety limits) that
  recorded, on one vCPU: ~0.35 req/s with the cache off at every concurrency, and 28 req/s with the cache on at
  concurrency 5. A quantization and optimization laboratory with nine experiments, all executed: prefix caching
  cut median TTFT from 7,032 ms to 286 ms; KV-cache quantization moved 8k-context memory 668 → 599 MB for
  f16 → q4_0; speculative decoding made generation 20% slower on one core despite 50% draft acceptance.
- **Quality evaluation.** A 48-item dataset across factual, reasoning, coding, math, JSON and context-grounded
  questions, scored by rule-based checks rather than a model grading a model. Across Q4_K_M, Q8_0 and F16:
  68.8%, 75.0% and 75.0% accuracy, with Q4 giving up three answers and F16 buying nothing over Q8 for 2.2× the
  memory. Reasoning was the weak category (2-3 of 8) and grounded answering the strong one (8 of 8).
- **Observability.** Prometheus metrics for request counts, error codes, latency/TTFT/TPOT histograms, active
  requests, queue depth, cache outcomes, routing decisions, model usage and provider health; a 13-panel Grafana
  dashboard; per-request traces with a span per stage; structured JSON logs with correlation ids.
- **Tests and CI.** 282 backend tests, 20 benchmark-harness tests and 19 evaluation tests, plus a GitHub Actions
  workflow that lints, type-checks, tests, applies migrations and builds the frontend and Docker images without
  a GPU or a paid service.

**Stack.** Python, FastAPI, SQLAlchemy 2 (async), Alembic, Pydantic, PostgreSQL/SQLite, Redis, Qdrant,
llama.cpp, sentence-transformers, scikit-learn/XGBoost, Prometheus, Grafana, React, TypeScript, Vite, Tailwind,
Docker, GitHub Actions.

**What I would say in an interview**

- The most useful number in the project is the one that is bad: the complexity classifier's complex recall is
  0.44 on hand-labelled prompts. Serving that next to the 0.969 makes the model usable, because the person
  reading it knows where it fails.
- Semantic similarity is not correctness. Two answers can be 0.97 similar and disagree about a number, which is
  why the evaluation scores with rules and reports similarity separately.
- On a single core, concurrency does not buy throughput, it buys queueing. The cache is the only thing that
  changed the throughput number, which is what the benchmark showed before the optimization work began.
- A gateway's job is to say no well: refuse reuse that is unsafe, refuse work it cannot serve, and record why.

**Not claimed.** No GPU numbers, no vLLM numbers, no production traffic. The vLLM adapter and the GPU notebooks
are written and explicitly labelled unexecuted. Docker images and the CI workflow are written but were not run
in the build environment.
