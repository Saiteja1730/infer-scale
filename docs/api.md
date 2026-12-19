# API reference

Base path `/api/v1`. Interactive OpenAPI at `/docs`. Every response carries `X-Request-ID` (and echoes a
client-supplied one) and `X-Trace-ID`.

## Authentication

Two credentials, both resolving to the same account:

```bash
# JWT from login
curl -s -X POST localhost:8000/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"…"}' | jq -r .access_token

# API key, created once and shown once
curl -s -X POST localhost:8000/api/v1/auth/keys \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"laptop","expires_in_days":30}'
```

Then either `Authorization: Bearer <jwt|isk_…>` or `X-API-Key: isk_…`.

Rate limits are per user (or per IP for register and login) and per API key; the response headers
`X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset` say where you stand, and a refusal is a 429
with `retry_after_seconds`.

## Errors

```json
{ "error": { "code": "rate_limited", "message": "Rate limit of 20 requests per 60s exceeded",
             "details": { "retry_after_seconds": 12 }, "request_id": "req_…",
             "timestamp": "2026-12-19T19:30:00+00:00" } }
```

| Status | Code | When |
| --- | --- | --- |
| 400 | `bad_request` / `validation_error` | Malformed payload, an ingestion bound exceeded |
| 401 | `unauthorized` | No credential, bad credential, expired token, revoked key |
| 403 | `forbidden` | Authenticated but not an administrator |
| 404 | `not_found` | Missing, or another account's row (deliberately indistinguishable) |
| 409 | `conflict` | Duplicate `external_id` for a run |
| 413 | `payload_too_large` | Body over `MAX_REQUEST_BYTES` |
| 429 | `rate_limited` | Limit exceeded |
| 503 | `service_unavailable` / `provider_unavailable` | No usable provider, or a disabled endpoint |

## Endpoints

### Auth and identity
| Method | Path | Notes |
| --- | --- | --- |
| POST | `/auth/register` | 201 with a token; role is always `user` |
| POST | `/auth/login` | Same error for unknown email and wrong password |
| GET | `/auth/me` | Current account |
| POST | `/auth/keys` | 201, returns the key **once** |
| GET | `/auth/keys` | Prefixes, scopes, last use, revocation |
| DELETE | `/auth/keys/{id}` | Idempotent revoke |

### Inference
| Method | Path | Notes |
| --- | --- | --- |
| POST | `/chat/completions` | Non-streaming; returns content, usage, latency, cache and routing info |
| POST | `/chat/stream` | SSE: `meta`, `delta`, `usage`, `done` / `cancelled` / `error`, plus `scheduled` when queued |
| GET | `/models`, `/providers`, `/providers/health` | Authenticated inventory and health |
| GET | `/requests`, `/requests/{id}` | Your request history with routing and cache provenance |
| POST | `/requests/{id}/cancel` | Cancels an in-flight stream |
| GET | `/conversations`, `/conversations/{id}` | Stored conversations |

### Operations
| Method | Path | Notes |
| --- | --- | --- |
| GET | `/metrics` | Counters, percentiles, cache status, queue depth |
| GET | `/cache/stats`, `/cache/config`, `/cache/entries` | Cache state and invalidation |
| GET | `/router/...`, `/scheduler/...` | Complexity, routing decisions, slots and queue |
| GET | `/traces`, `/traces/{request_id}` | Request traces, own account only |
| GET | `/admin/users`, `/admin/audit`, `/admin/stats` | Admin only |
| GET | `/health`, `/ready`, `/metrics` (root) | Liveness, readiness, Prometheus |

### Result stores
| Method | Path | Notes |
| --- | --- | --- |
| POST/GET/DELETE | `/benchmarks/runs`, `/runs/{id}`, `/runs/{id}/csv` | Benchmark runs |
| POST/GET/DELETE | `/lab/experiments`, `/experiments/{id}`, `/internals` | Laboratory |
| POST/GET/DELETE | `/evaluation/runs`, `/runs/{id}`, `/runs/{id}/csv`, `/overview` | Quality evaluation |

All three are scoped to the caller, bounded on ingest, and rate limited.

## Streaming contract

```
event: meta      {"request_id": "...", "provider": "llamacpp", "model": "...", "simulated": false,
                  "cache": {"hit": false, ...}, "routing": {...}}
event: delta     {"text": "Hel"}
event: usage     {"usage": {...}, "latency_ms": 1234.5, "ttft_ms": 210.0, "tokens_per_second": 9.1}
event: done      {"finish_reason": "stop", "conversation_id": "conv_..."}
```

A cancellation emits `cancelled` with the partial text and usage; a failure emits `error` with the standard
envelope. Closing the connection cancels the generation server-side.

## Pagination

List endpoints return `{items, total, limit, offset}`. `limit` is capped per endpoint (100 for most, 200 for
admin lists); `offset` is bounded by the database, not by the client.
