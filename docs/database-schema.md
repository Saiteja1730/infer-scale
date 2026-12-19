# Database schema

One schema, two backends: SQLite for a laptop, Postgres in Compose. Types stay portable between them, and
timestamps go through `UTCDateTime` so a naive SQLite value is never read back as local time.

Migrations are a single Alembic chain:

```
4376b8a8e6db  initial schema
9c1f4b7d2a10  cache provenance
a4e7c1d93b52  routing and scheduling
c5d81a7e4b92  benchmarks
e2b6d4c81f37  laboratory
f7c2a9d4e610  API keys, audit log, evaluation   (Phase 6)
```

```bash
cd backend && alembic upgrade head
```

## Tables

### `users`
`id` (usr_…), `email` (unique, lowercased), `full_name`, `hashed_password` (`bcrypt_sha256$…`), `role`
(`user`|`admin`), `is_active`, `created_at`.

### `conversations`, `messages`
A conversation belongs to one user and holds messages in creation order. `messages.token_count` is an estimate
on the streaming path and tokenizer-accurate on the non-streaming path; `request_id` links a message to the
request that produced it. Both tables cascade from `users`.

### `inference_requests`
The audit trail of inference. One row per request, written when the stream opens and updated when it closes.

| Group | Columns |
| --- | --- |
| Identity | `id` (req_…, same id the client sees), `user_id`, `conversation_id` |
| Backend | `provider`, `model`, `simulated`, `streamed`, `status`, `finish_reason`, `error_code` |
| Cost | `prompt_tokens`, `completion_tokens`, `usage_estimated`, `tokens_per_second` |
| Timing | `latency_ms`, `ttft_ms` |
| Cache | `cache_hit`, `cache_kind`, `cache_similarity`, `cache_key`, `cache_bypass_reason`, `saved_prompt_tokens`, `saved_completion_tokens` |
| Routing | `complexity`, `complexity_confidence`, `complexity_mode`, `routing_mode`, `estimated_total_ms`, `kv_cache_bytes`, `routing_decision` (JSON, the full explanation) |
| Scheduling | `admission_decision`, `priority`, `queue_wait_ms` |
| Payload | `parameters` (JSON) |

Indexes: `(user_id, created_at)`, `status`, `(cache_hit, cache_kind)`.

### `benchmark_runs`, `benchmark_measurements`
A run stores `external_id` (unique per user, so a re-post is a 409 rather than a silent overwrite), the
scenario, the harness, `config`, `environment` and `summary` as JSON. A measurement is one concurrency level:
requests, successes, errors, wall time, RPS, tokens/s, TTFT/TPOT/end-to-end percentiles, queue wait, active and
submitted concurrency, cache counters, memory, and `skipped` with `skip_reason` for a level the box could not run.

### `lab_experiments`, `lab_trials`
An experiment has a question, a backend, config, environment and findings. A trial is one variant with a
`status` that is load-bearing: `measured`, `estimated`, `unavailable`, `not_supported`, `not_implemented`. A
metric that was not measured is absent from `metrics`, never zero.

### `evaluation_runs`, `evaluation_results`
A run stores the suite, the dataset digest, generation settings, environment and a per-configuration summary. A
result is one question answered by one configuration: the answer, `correct`, `score`, `exact_match`,
`json_valid`, `grounded`, `semantic_similarity`, the per-check verdicts as JSON, and the latency of that answer.
Every scored column is nullable, because "no answer" is not a wrong answer.

### `api_keys`
`prefix` (visible), `key_hash` (SHA-256, unique), `scopes`, `created_at`, `last_used_at`, `expires_at`,
`revoked_at`. The plaintext is never stored, so a dump yields no working credential.

### `audit_log`
`user_id` (nullable, `SET NULL` on user deletion), `action`, `outcome`, `target_type`, `target_id`,
`ip_address`, `user_agent`, `request_id`, `detail` (JSON, redacted), `created_at`. Append-only in the
application: nothing in the codebase updates or deletes a row.

## Retention

Nothing expires by default. In a real deployment: `inference_requests` and `audit_log` are the two tables that
grow without bound, and both are safe to partition by month or export and trim. Cache entries expire on their own
TTL in Redis and Qdrant.
