# Architecture

Phase 1 is one deployable gateway plus one static dashboard. The design goal was a request path that is honest end to end: every hop either does something measurable or is absent and documented.

## Components

| Component | Responsibility | Lives in |
| --- | --- | --- |
| API layer | HTTP surface, validation, auth dependencies, SSE framing | `backend/app/api/` |
| `ChatService` | Orchestration: limits, provider choice, persistence, metrics | `backend/app/inference/service.py` |
| `ProviderRegistry` | Health cache, model listing, ordered candidates, fallback labelling | `backend/app/providers/registry.py` |
| Providers | One interface, four implementations | `backend/app/providers/` |
| `ActiveRequestRegistry` | In-flight requests and cancellation events | `backend/app/inference/active.py` |
| `RateLimiter` | Fixed-window counters on Redis, memory fallback | `backend/app/ratelimit/limiter.py` |
| `MetricsStore` | Counters, latency percentiles, Prometheus text | `backend/app/observability/metrics.py` |
| Database | Users, conversations, messages, inference requests | `backend/app/database/` |
| Dashboard | Overview and Playground over the HTTP API | `frontend/src/` |

The API layer never touches a provider directly. It calls `ChatService`, which is the only place that knows about persistence, metrics and streaming order. That is what lets Phase 2 (cache) and Phase 3 (router, scheduler) drop in without rewriting endpoints.

## Request path

```
POST /api/v1/chat/stream
  → RequestContextMiddleware      correlation id, access log
  → RateLimit dependency          Redis INCR per user per window
  → get_current_user              JWT decode, user lookup
  → ChatService.preflight         limits, provider candidates, conversation ownership
  → StreamingResponse             meta → delta* → usage → done
```

`preflight` exists so that a bad request fails with a real HTTP status before the stream opens. Once the stream is open, later failures arrive as an `error` event; that is a property of SSE, not a shortcut.

## Provider interface

```python
class ChatProvider(ABC):
    name: str
    simulated: bool
    async def health(self) -> ProviderHealth
    async def list_models(self) -> list[ProviderModel]
    def stream(self, *, model, messages, params, cancel_event) -> AsyncIterator[StreamChunk]
```

`StreamChunk` is a delta, a usage record, or a done marker. Providers close their own connections when the generator is closed; `ChatService` stops iterating on cancellation and the async generator's `finally` runs.

Health is cached for `PROVIDER_HEALTH_CACHE_SECONDS` so the dashboard's polling does not hammer Ollama. A failing health check degrades the provider instead of raising.

## Selection and fallback

1. `provider` is `auto`/unset → walk `PROVIDER_CHAIN` in order, first healthy provider with a usable model wins.
2. `provider` names a concrete provider → use it; if its model is missing, raise 404 with the available list. If the provider is unhealthy, fall through to the chain and set `fallback_from`.
3. While streaming, a provider that fails **before producing a token** is replaced by the next candidate; the client receives a second `meta` event with `fallback_from`. A failure after tokens have been sent is reported as an error, because silently switching models mid-answer would be worse.
4. Simulation is appended as the last candidate only when `ALLOW_SIMULATION_FALLBACK=true`, and is always labelled.

## Streaming and cancellation

- `ChatService.stream_events` is an async generator yielding `(event, payload)` tuples; the API turns them into SSE frames.
- Each request registers an `ActiveRequest` with an `asyncio.Event`. `POST /requests/{id}/cancel` sets it.
- The loop checks the event between chunks and every 20 deltas also checks `request.is_disconnected()`.
- Providers receive the same event: Ollama stops reading the HTTP response, the in-process llama.cpp worker checks a `threading.Event` between tokens.
- On cancellation the partial text is persisted, the row's status becomes `cancelled`, and the stream ends with a `cancelled` event carrying the partial usage.

## Data model

```
users ──< conversations ──< messages
  └────< inference_requests >── conversations (nullable)
```

| Table | Why it exists |
| --- | --- |
| `users` | Identity for JWT subjects, password hash, role placeholder for RBAC |
| `conversations` | Groups messages, records last provider/model used |
| `messages` | The transcript, with per-message token counts |
| `inference_requests` | One row per gateway call: provider, model, `simulated`, status, tokens, TTFT, latency, tokens/s, finish reason, error code, parameters |

`inference_requests.simulated` is persisted deliberately: a simulated answer must remain identifiable after the fact, not only in the UI.

Indexes: `(user_id, created_at)` and `(status)` on requests, `(conversation_id, created_at)` on messages, unique `email` on users, `(user_id, updated_at)` on conversations.

Migrations live in `backend/migrations/` (Alembic, autogenerated from the models and verified with `alembic upgrade head` on SQLite).

## Storage choices

| Store | Holds | Why |
| --- | --- | --- |
| PostgreSQL | Users, conversations, messages, requests | Relational integrity, cheap per-user queries, real indexes |
| SQLite | Same, for laptops | Zero setup; same SQLAlchemy models and migrations |
| Redis | Rate-limit counters | Shared across replicas, atomic `INCR`, TTL expiry |
| Qdrant | *Reserved* for the Phase 2 semantic cache | Vector search with HNSW; started in Compose but unused in Phase 1 |

If Redis is unreachable the limiter degrades to a per-process counter and logs one warning. It does not fail requests open: a single instance still enforces the limit.

## Configuration

All configuration is environment driven (`backend/app/core/config.py`, `pydantic-settings`). There is no built-in secret: `SECRET_KEY` must be supplied outside development, and production refuses to start without it.

## Concurrency model

One asyncio event loop per process. Database access uses async SQLAlchemy with `aiosqlite`/`asyncpg`. The only blocking work is llama.cpp generation, which runs in a worker thread and communicates through an `asyncio.Queue` fed with `call_soon_threadsafe`.

Phase 1 has no queue or admission control: a request goes straight to the provider. That is why `/api/v1/metrics` reports `scheduler.queue_depth: 0` with an explicit note rather than a plausible-looking number.

## Error taxonomy

`AppError` subclasses map to stable codes: `validation_error` (422), `unauthorized` (401), `not_found` (404), `conflict` (409), `rate_limited` (429), `payload_too_large` (413), `provider_unavailable` (503), `provider_error` (502), `internal_error` (500). Every handler returns the same envelope with the active request id, and unhandled exceptions are logged with a stack trace but never returned to the client.

## Observability

Structured JSON logs carry `request_id`, `user_id`, method, path, status and duration for every request, plus provider/model/latency for every generation. `/metrics` exposes Prometheus counters and a latency histogram; `/api/v1/metrics` returns the dashboard's JSON view. Metrics are in-process and reset on restart, which is stated in the UI rather than hidden.

---

## Caching (Phase 2)

Two caches sit between `ChatService` and the provider registry. Neither is a
wrapper around a provider: both are consulted before a candidate is chosen, so a
hit never needs a healthy model.

```
ChatService
   │  analyse -> key -> exact (Redis) -> semantic (Qdrant) -> validate
   ▼
ProviderRegistry ──► provider
```

**Exact cache.** Redis. Key = SHA-256 over normalized messages, system
instructions, model, generation parameters, context-document digests and user
scope. Value = the answer plus its provenance (provider, model, `simulated`,
usage, original latency, expiry). Two index sets (per scope, per conversation)
make invalidation cheap. TTL is per entry.

**Semantic cache.** Qdrant, one collection, cosine, HNSW `m=16`,
`ef_construct=100`. Each point carries the answer plus the analysis needed to
validate a match: token set, numbers, dates, negation scopes, token count, and
the partition fields (`scope`, `model`, `params_hash`, `system_hash`,
`context_hash`). A search is filtered on those fields and on `expires_at`, so a
neighbour from another partition or an expired entry is never a candidate.
Embeddings come from `all-MiniLM-L6-v2` (384d), loaded once per process.

**Why the validation step exists.** Similarity measures topic, not meaning:
"5 business days" and "30 business days" score 0.93. So a candidate that clears
the threshold is re-checked against numbers (order included), dates, negation
scopes, token overlap and length, and the scope/model/parameter/system/document
partition. Every refusal is named, counted and shown in the dashboard.

**Guards before the lookup.** Sensitive (credentials, contact details, account
and order numbers, medical terms) and time-sensitive (today, latest, prices,
weather, the current year) requests bypass both caches. Requests carrying
documents or conversation history skip the semantic cache but keep exact reuse,
because the document hash and the full message list are already in the key.
Cross-user reuse is off unless explicitly enabled, and even then only for
requests with no private context.

**Degradation is labelled, never silent.** No Redis → the exact cache reports
the in-process backend. No Qdrant → the semantic cache reports `unavailable`
and the exact cache keeps working. No transformer → a deterministic feature-hash
embedder takes over and is flagged `is_fallback`.

**Counting.** Counters live in Redis, so they are shared across replicas and
survive a restart. Bypasses are counted separately from misses: a workload the
guards protect must not look like a cache that is failing.
