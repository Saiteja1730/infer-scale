# Caching (Phase 2)

Two caches sit in the request path, in this order: an exact cache in Redis, then
a semantic cache in Qdrant. Both are consulted before a provider is chosen, and
both are guarded so that a cached answer can never leak another request's
context or state something that has since changed.

```
request
  │
  ├─ analyse query ──────────── sensitive? time-sensitive? too large?  ──► bypass (provider)
  │
  ├─ build canonical key ────── messages + system + model + params + documents + scope
  │
  ├─ exact lookup (Redis) ───── hit? ──────────────────────────────────► serve
  │
  ├─ embed query (MiniLM) ───── vector, 384 dimensions
  │
  ├─ semantic search (Qdrant) ─ HNSW, cosine, filtered to the same partition
  │
  ├─ validate candidates ────── numbers, dates, negation, overlap, scope, model, params
  │
  ├─ miss ───────────────────── provider → store exact + semantic
  │
  └─ hit ────────────────────── serve, with provenance and saved tokens
```

## 1. Exact cache

`app/cache/keys.py` builds the key. It is a SHA-256 over a canonical JSON
document containing:

| Component | Why it is in the key |
| --- | --- |
| normalized messages | the actual prompt, with whitespace and Unicode folded |
| system instructions | same question, different rules, different answer |
| model | a different model is a different answer |
| generation parameters | temperature, top-p, max tokens, seed, stop — rounded to 3 dp |
| context documents | a digest per document plus the order they were given in |
| user scope | `user:<id>`, or `public` only when sharing is explicitly enabled |
| key version | bumping it invalidates every old entry at once |

Normalization folds whitespace, line endings, Unicode compatibility forms and
zero-width characters. It does **not** fold case: `List` and `list` mean
different things in code, and an exact cache should not guess.

`app/cache/exact.py` stores the answer with its provenance (provider, model,
`simulated` flag, token usage, latency of the original generation, expiry) plus
two index sets — one per scope, one per conversation — so invalidation never
scans the keyspace.

## 2. Semantic cache

* **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions,
  cosine, loaded once per process in a worker thread (measured load: ~0.43 s on
  this machine after the weights are cached).
* **Vector store** — Qdrant, one collection, HNSW with `m=16`,
  `ef_construct=100`, `hnsw_ef=64` at query time, and payload indexes on every
  filtered field.
* **Partition** — a search is filtered to the same `scope`, `model`,
  `params_hash`, `system_hash` and `context_hash`, and to `expires_at > now`.
  A neighbour from another partition is never even a candidate.
* **Threshold** — `SEMANTIC_CACHE_THRESHOLD` (default 0.92).

### Validation before reuse

A cosine score is not evidence. `app/cache/guards.py` re-checks every candidate
that clears the threshold, cheapest first, and returns a named reason:

| Reason | Meaning |
| --- | --- |
| `expired` | the entry's TTL has passed |
| `scope_mismatch` | a different user or a shared entry used for a private request |
| `model_mismatch` | different model |
| `params_mismatch` | different temperature/top-p/max-tokens/seed |
| `system_mismatch` | different system instructions |
| `context_mismatch` | different documents |
| `below_threshold` | similarity under the configured threshold |
| `dynamic_query` | the query turned out to be time-sensitive |
| `numeric_mismatch` | the numbers differ, including their order |
| `date_mismatch` | an explicit date differs |
| `negation_mismatch` | a negation was added, removed, or moved to another word |
| `low_overlap` | content-word overlap below the minimum |
| `length_mismatch` | the query is more than 2× longer or shorter |

Two examples that matter, both measured on the live stack:

* "Refunds take 5 business days" vs "Refunds take 30 business days" — **0.9339
  similar**, refused as `numeric_mismatch`.
* "The flag is not red" vs "The flag is red" — **0.9239 similar**, refused as
  `negation_mismatch`.

## 3. Reuse guards (before the lookup)

`decide_cacheability` runs before any lookup and can stop the request entirely:

| Guard | Trigger | Effect |
| --- | --- | --- |
| `sensitive` | email, phone, card, SSN/national ID patterns; passwords, tokens, account/order/invoice numbers, medical terms | both caches bypassed |
| `dynamic` | today/now/latest/current/this week, prices, weather, news, the current year or month | both caches bypassed |
| `prompt_too_large` | prompt over `CACHE_MAX_PROMPT_TOKENS` | both caches bypassed |
| `cache_disabled` | `CACHE_ENABLED=false` or `"cache": false` on the request | both caches bypassed |
| `personalized_documents` | the request carries `context` documents | semantic skipped, exact allowed (the document hash is in the key) |
| `multi_turn` | the prompt already contains assistant turns | semantic skipped, exact allowed |
| `query_too_short` | under `SEMANTIC_CACHE_MIN_QUERY_CHARS` | semantic skipped |

Cross-user reuse is off by default (`CACHE_SHARE_ACROSS_USERS=false`). When it
is switched on, only requests with no documents and no conversation history may
use the shared `public` scope, and validation still requires the scopes to match.

Simulated answers are never cached unless `CACHE_ALLOW_SIMULATED=true`, so a
simulation can never be served later as if a model had produced it.

## 4. Conversations and the cache

* The full message list is part of the key, so a follow-up can never collide
  with a single-turn question.
* Multi-turn requests skip the semantic cache: a paraphrase of "and the second
  one?" says nothing about which conversation it belongs to.
* A cache hit still persists the turn — the user message and the cached answer
  are written to the conversation — so the next turn's history is correct.
* `POST /api/v1/cache/invalidate` with `scope: "conversation"` drops every entry
  produced inside one conversation.

## 5. Counting

Counters live in Redis (`app/cache/stats.py`), so they are shared across
replicas and survive a restart. The definitions the dashboard uses:

* **lookups** = hits + misses — requests the cache was allowed to see.
* **hit rate** = hits / lookups.
* **bypasses** = requests the guards kept out. They are *not* misses: a guard-heavy
  workload must not look like a broken cache.
* **coverage** = lookups / (lookups + bypasses).
* **guard rejections** = semantic candidates that cleared the similarity
  threshold but were refused by validation, broken down by reason.
* **latency saved** = for each hit, the latency of the request that produced the
  cached answer minus the cache lookup that served it. Measured, not estimated.

## 6. Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `CACHE_ENABLED` | `true` | master switch |
| `EXACT_CACHE_ENABLED` | `true` | exact cache on/off |
| `EXACT_CACHE_TTL_SECONDS` | `3600` | exact entry TTL |
| `SEMANTIC_CACHE_ENABLED` | `true` | semantic cache on/off |
| `SEMANTIC_CACHE_TTL_SECONDS` | `3600` | semantic entry TTL |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | minimum cosine similarity |
| `SEMANTIC_CACHE_CANDIDATES` | `5` | neighbours validated per lookup |
| `SEMANTIC_CACHE_MIN_OVERLAP` | `0.6` | minimum content-word overlap |
| `SEMANTIC_CACHE_MULTI_TURN` | `false` | allow semantic reuse on follow-ups |
| `CACHE_MAX_PROMPT_TOKENS` | `2048` | larger prompts bypass the cache |
| `CACHE_SHARE_ACROSS_USERS` | `false` | allow the `public` scope |
| `CACHE_ALLOW_SIMULATED` | `false` | cache simulated answers |
| `CACHE_VECTOR_BACKEND` | `qdrant` | `qdrant` or the explicit `memory` mode |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_COLLECTION` | `inferscale_semantic_cache` | collection name |
| `QDRANT_HNSW_M` / `QDRANT_HNSW_EF_CONSTRUCT` | `16` / `100` | HNSW build parameters |
| `QDRANT_SEARCH_EF` | `64` | HNSW query parameter |
| `EMBEDDING_BACKEND` | `sentence-transformers` | or `hashing` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model |

If Qdrant is unreachable the semantic cache reports `unavailable` and the exact
cache keeps running. It never silently falls back to something weaker. If the
transformer cannot load, the embedder falls back to deterministic feature
hashing and is labelled `is_fallback: true` in `/api/v1/cache/config` and in the
dashboard.

## 7. API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/cache/stats` | counters + backend status for the dashboard |
| `GET /api/v1/cache/config` | effective settings, embedder status, collection state |
| `GET /api/v1/cache/entries?limit=50` | your cached entries, newest first |
| `POST /api/v1/cache/invalidate` | `{scope: "all"｜"key"｜"conversation", key?, conversation_id?}` |
| `GET /api/v1/requests?cache=hit｜miss｜bypass` | request history filtered by cache outcome |
| `GET /metrics` | Prometheus counters including `inferscale_cache_*` |

Every chat response carries a `cache` block:

```json
{
  "hit": true,
  "kind": "semantic",
  "exact": "miss",
  "semantic": "hit",
  "similarity": 0.956721,
  "threshold": 0.92,
  "lookup_ms": 11.4,
  "key": "73918b9d6b3b…",
  "validation": {"accepted": true, "reason": "accepted", "overlap": 1.0},
  "saved_prompt_tokens": 16,
  "saved_completion_tokens": 96
}
```

Streamed answers carry the same block in `meta`, `usage` and `done`, and a
cached answer is replayed as `meta → delta* → usage → done` so a client needs no
special case.

## 8. Measured on the live stack

Real Redis 7.2.5, real Qdrant 1.12.4, real `all-MiniLM-L6-v2`, and real
inference from `Qwen2.5-0.5B-Instruct-Q4_K_M` on CPU:

| Step | Latency | Cache |
| --- | --- | --- |
| first ask | 1.9 s | miss |
| identical repeat | 2.8 ms | exact hit |
| paraphrase ("What's the capital city of France?") | 3.3 ms | semantic hit, 0.9567 |
| changed number (5 → 30 business days) | 0.5 s | refused, 0.9339, `numeric_mismatch` |
| sensitive question | 2.0 s | bypassed (`sensitive`) |
| time-sensitive question | 2.0 s | bypassed (`dynamic`) |

A cache lookup costs about 8 ms on average with the transformer embedder
included, against 0.4–2 s for a real generation on this CPU.
