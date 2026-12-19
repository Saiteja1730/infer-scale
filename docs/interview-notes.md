# Interview notes

The decisions behind Phase 1, the trade-offs, and what is mine versus what a library does.

## Why a gateway instead of calling a model directly?

A direct call to Ollama from the browser cannot enforce who may call it, how often, which model, or what happens when the model is down. The gateway is the place where authentication, limits, provider choice, fallback and recording live. It also means the client speaks one API regardless of whether the backend is Ollama, llama.cpp, or (later) vLLM.

## Why FastAPI + async SQLAlchemy?

The request path is I/O bound: Redis, the provider stream, the database. Async keeps a single worker useful while a model streams for seconds. FastAPI gives request validation and OpenAPI without a second schema source.

Trade-off: async SQLAlchemy makes migrations slightly more involved (Alembic runs on the sync driver), which is why `migrations/env.py` rewrites the URL.

## Why one provider interface with four implementations?

Because "which model answered" must never leak into the API layer. `ChatProvider.stream()` yields the same chunk types whether the backend is a local daemon, an in-process GGUF, an OpenAI-compatible server, or the deterministic simulator. Adding vLLM in Phase 5 is a class, not a refactor.

Trade-off: the interface is the lowest common denominator. Provider-specific features (Ollama's `keep_alive`, llama.cpp's grammar constraints) are not exposed yet.

## Simulation mode: why, and how it stays honest

The brief requires the app to work with no model installed. A fake that silently returns text would poison every later benchmark. So simulation:

- is a separate provider with `simulated = True`;
- prefixes its output with a `[Simulation Mode]` banner;
- returns `"simulated": true` in every API response and stores it on the request row;
- appears in the UI as an amber `SIMULATION` badge and in the Overview banner with a count.

The deterministic seed is `sha256(messages + model + params)`, so the same prompt gives the same text: useful in tests, useless as a quality signal, which is the point.

## Cancellation: what actually stops

Cancelling only the browser fetch would leave the model generating tokens nobody reads, burning CPU and (on a real deployment) money. So cancellation is server-side: an `asyncio.Event` per request, checked between chunks, plus a `threading.Event` inside the llama.cpp worker. The client calls `POST /requests/{id}/cancel`; the generator stops, persists the partial answer, and emits `cancelled`. Client disconnect converges on the same event.

Trade-off: cancellation granularity is one token. A provider that blocks inside a single token cannot be interrupted until it returns.

## Streaming protocol choices

SSE over WebSockets: the flow is one-directional, SSE survives proxies as plain HTTP, and it reconnects trivially. `EventSource` cannot send an `Authorization` header or a POST body, so the client uses `fetch` with a stream reader and parses frames itself (about 40 lines in `lib/api.ts`).

The `meta` event carries the routing decision, so the UI can show "simulation" or "fallback from ollama" before the first token instead of after the answer.

## Why token counts are sometimes estimated

Ollama reports `prompt_eval_count` and `eval_count`; llama-cpp-python does not report usage while streaming. For that path, completion tokens are counted with the model's own tokenizer (`llm.tokenize`), and prompt tokens use a local estimate (~3.6 chars/token, rounded up). The API marks those with `usage.estimated: true` and the UI shows "(est.)". Claiming measured token counts we do not have would make every later cost calculation wrong.

## Rate limiting: fixed window on Redis

`INCR` on a key that includes the window bucket, then `EXPIRE`. Simple, atomic, and the bucket in the key means a lost `EXPIRE` cannot leak a counter into the next window. Trade-off: a client can burst at a window boundary (up to 2x the limit across two windows). A sliding-window log or token bucket is the upgrade if that matters.

If Redis is down the limiter degrades to a per-process counter and logs once. Failing open would remove protection exactly when the system is already unhealthy; failing closed would take the API down with Redis.

## Security decisions

- bcrypt cost 12; login returns the same message for unknown user and wrong password (no account oracle).
- No built-in `SECRET_KEY`. Development generates an ephemeral one and warns; production refuses to boot without one. A default secret in a repo is how JWT auth becomes decorative.
- Every read is scoped by `user_id`; another user's request id returns 404, not 403, so ids are not confirmed.
- Error responses never include stack traces; unhandled exceptions are logged with the request id.

## What is mine, and what is the library's

| Mine | Library |
| --- | --- |
| Provider abstraction, registry, fallback and labelling | HTTP transport (httpx), tokenization (llama.cpp / Ollama) |
| SSE framing, event contract, cancellation semantics | Starlette `StreamingResponse` |
| Token estimation, usage accounting | — |
| Rate limiter policy and degradation | Redis `INCR`/`EXPIRE` |
| Request lifecycle, persistence, metrics | SQLAlchemy, FastAPI, Pydantic |
| Dashboard, SSE client, metadata panel | React, Vite, Tailwind, Recharts |
| Inference itself | llama.cpp / Ollama (this project does not implement kernels, PagedAttention or FlashAttention) |

That last row matters: InferScale is a gateway, not an inference engine. Saying otherwise in an interview is the fastest way to lose credibility.

## Deliberate omissions in Phase 1

- No cache: a cache in front of a single local model with no invalidation rules would create cross-user leakage risk before there is anything to gain.
- No router: routing on a 0.5B model with one provider is a solution without a problem; it arrives with multiple models and a trained classifier (Phase 3).
- No queue: with one model and no admission control, a queue would only add latency; Phase 3 adds KV-cache-aware admission and bounded queues.

## If asked "what would you do next?"

1. Exact cache in Redis keyed by `sha256(messages, model, params, document version, user scope)` with TTL and explicit invalidation, then a semantic cache in Qdrant with a similarity threshold plus a guard that refuses reuse when numbers, dates or negation differ.
2. Router: features (token count, code/math markers, embedding), a small classifier trained on labelled synthetic data, and a decision explanation stored per request.
3. Admission control: KV-cache estimate from model architecture, bounded queue with priorities, and a latency predictor trained on real measurements from smoke-test-style runs, not on invented numbers.

## Phase 3: routing and scheduling

**"How did you label query complexity?"** I did not pretend there was a public
dataset of "this needs a 7B model" labels. Prompts are real (five public
corpora plus authored hard cases); labels come from a documented rubric, and
every surface says `synthetic`. The interesting number is not the 0.97 test
accuracy, which measures agreement with my own rubric, but the 0.75 on 48
prompts I labelled by hand without it, and the fact that the model under-calls
"complex" (recall 0.44) because the rubric rarely produces that class.

**"Why did embeddings make it worse?"** 1,323 training rows is not enough for a
384-dimension input; the tabular model won on validation macro-F1 and is the one
served. The comparison is in the metrics file rather than dropped.

**"Is your latency model real?"** Every training row is a measured generation on
this machine, wall clock, with concurrency run for real using one llama.cpp
context per in-flight request. Test MAE is 853 ms and R2 0.93 on 26 held-out
rows grouped by configuration, against a 3.8 s heuristic baseline. TTFT is
weaker (R2 0.36) and I say so. It is a fit to one box; it would need
re-measuring anywhere else.

**"What does admission control actually protect?"** The slot count, the queue
bound, the token budget and the theoretical KV budget. The KV number is a
formula over architecture parameters read from the GGUF header, labelled
theoretical everywhere: it decides whether a request could fit, not what the
process used.

**"Tell me about a bug your tests caught."** Priority aging was a continuous
bonus, so a request that had waited one second held a fractionally better
priority than a newcomer and beat the per-user fairness tiebreak. The fairness
test failed and the fix was to age in whole levels. That is the kind of thing
that only shows up when the policy is asserted rather than eyeballed.

## Phase 4: measuring instead of claiming

**"How do you know these numbers are real?"** Because the harness cannot
produce them any other way. Every latency is a wall clock in the load client,
every token count comes from the gateway's own usage event, and every queue
wait is the scheduler's own measurement surfaced in the `scheduled` SSE event.
The run stores the hardware, the model file's sha256, the package versions, the
git commit and the exact environment the gateway was started with. A reader can
re-run `benchmarks/run_sweep.sh` and compare.

**"What did you refuse to report?"** Serving cost. There is no GPU and no
metered API on this machine, so any cost per million tokens would be a number I
invented. The same goes for concurrency levels the box cannot hold: they are
stored as skipped with a reason rather than as a zero.

**"Why is throughput flat while submitted concurrency goes to 100?"** One
vCPU, one inference slot. Everything above concurrency 1 waits in the queue, so
requests per second stay around 0.36 and the p95 end-to-end latency grows with
the queue in front of the slot. Reporting that honestly is more useful than
picking a concurrency where the curve looks nicer.

**"What did the cache change?"** The shape of the curve, not just the average.
A cache hit never takes an inference slot, so the throughput ceiling at high
concurrency becomes the gateway's own per-request overhead instead of the
model's decode rate. The cache-on sweep uses the same eight prompts, so nearly
every hit is an exact hit; the semantic path is exercised by the cache tests,
not by this sweep, and the docs say so.

**"What went wrong while building this?"** Two things worth admitting. An
`.env` I created for the benchmark gateway leaked into the test suite through
pydantic-settings and turned one Phase 3 fallback test red; the fix was to keep
benchmark configuration in `benchmarks/env/*.env`, read by the launcher, so the
application and the tests are unaffected. And the sandbox restarted mid-sweep,
which killed the gateway and lost the levels that had already run; the runner
now writes the partial run after every level.

---

## Phase 6 decisions

**Why rule-based scoring for quality, not an LLM judge.** A model grading a model is a measurement of
agreement, not of truth. Two judges can agree and both be wrong, and the score cannot be audited afterwards.
Rules can be read, argued with, and fixed when they are wrong, which is exactly what the failure list in
`docs/evaluation.md` is for. The cost is that a correct answer phrased unexpectedly is scored wrong, so the
harness prints the failures instead of hiding behind an average.

**Why similarity is reported and never used.** Cosine similarity over sentence embeddings measures shared
meaning. "The refund window is 14 days" and "the refund window is 30 days" sit at 0.97. That is fine for a
cache, which has separate guards for numbers and dates, and fatal as a correctness verdict. Reporting both, side
by side, is the honest version.

**Why Q8 beat Q4 and F16 changed nothing.** At 0.5B parameters the model is not accurate enough for precision
to be the limiting factor: the difference between 33 and 36 correct answers out of 48 is three items, and F16
matches Q8 while costing 2.2× memory and 1.8× latency. The number that decides it is "seconds per correct
answer", not tokens per second.

**Why bcrypt-sha256 instead of just bcrypt.** bcrypt ignores input past 72 bytes. That is a real correctness
bug in an authentication system, not a style preference: two long passphrases sharing their first 72 characters
would authenticate each other. Pre-hashing with SHA-256 fixes it and keeps the bcrypt work factor; legacy hashes
still verify and upgrade on the next login, so nobody is locked out.

**Why API keys as well as JWTs.** A JWT is for a person in a browser. A script that runs for a month should not
hold one, and a person should not paste their password into a script. Keys are hashed at rest, shown once,
revocable, expiring, and rate limited per key, so a leak has a blast radius and a fix.

**Why an append-only audit table instead of log lines.** Logs rotate and are not queryable by action. An
operator asking "who changed this account's role last Tuesday" needs a row, not a grep. The table holds metadata
and never message content, and credential-shaped fields are redacted before the row is written.

**Why hand-written Prometheus text.** It keeps the dependency list small and makes the exposition testable line
by line, including the cumulative-bucket rule and label escaping. `prometheus_client` would be a fine
alternative; the trade is convenience against a smaller surface.

**Why traces are an in-process ring buffer.** One process, one buffer, bounded and honest about what it drops.
Claiming distributed tracing would be a lie; the span shape is deliberately close to OpenTelemetry so exporting
later is a mapping rather than a rewrite.

**What the run limit taught me about scope.** The build was done in time-boxed sessions, so every commit had to
leave the repository in a runnable state: migrations applied, tests green, results stored, no half-written
feature in the core path. That constraint is why the evaluation harness is resumable and why the report is
generated from stored JSON rather than hand-written.
