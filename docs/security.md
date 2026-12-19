# Security design

Phase 6 went through the Phase 1-5 code looking for real problems rather than restating a checklist. This
document records the threat model, what was found, what was changed, and what is still not covered.

## Threat model

The deployment this is written for is a small, multi-user gateway on a machine someone else also uses.

| Adversary | Capability assumed | What they are after |
| --- | --- | --- |
| Anonymous internet client | Can reach the API, cannot authenticate | Model inventory, free inference, a way in |
| Authenticated user A | A valid token or key | User B's prompts, answers, conversations, or the admin surface |
| Authenticated user A, hostile | Can send large or malformed payloads | Resource exhaustion, a crash, a queue filled with junk |
| Someone with a database dump | Read access to the SQLite/Postgres file | Passwords, working credentials, tokens |
| A leaked API key | One valid key | Everything that key can reach, for as long as it lives |
| An operator mistake | Root on the box | Anything, but the app should not make it easy |

Out of scope: a compromised host, a compromised model file, side-channel attacks on the CPU, and denial of
service by someone who can saturate the network.

## What was wrong, and what changed

Each row is a real finding from reading the Phase 1-5 code, with the fix and the test that now covers it.

| Finding | Why it mattered | Fix | Test |
| --- | --- | --- | --- |
| `/api/v1/models`, `/api/v1/providers`, `/api/v1/providers/health` had no auth dependency | Anyone could enumerate the models and watch backend health; it was the only anonymous corner of an otherwise authenticated API | Router-level `Depends(get_current_user)` | `test_provider_endpoints_require_a_token` |
| Passwords were truncated at 72 bytes by bcrypt, silently | Two different long passwords could authenticate each other | SHA-256 pre-hash then bcrypt (`bcrypt_sha256$…`), legacy hashes still verify and upgrade on login | `test_long_password_every_byte_counts`, `test_legacy_bcrypt_hash_still_verifies_and_is_flagged` |
| No API keys existed | A script had to hold a JWT that expires, or the user's password | Keys stored as SHA-256 digests, shown once, revocable, expiring, per-key rate limits | `test_api_key_round_trip`, `test_revoked_api_key_stops_working` |
| No admin role | Nothing could be restricted because everyone was the same | `role` column, `require_admin`, admin-only routes, bootstrap promotion, self-lockout guard | `test_normal_user_cannot_reach_admin_routes`, `test_bootstrap_admin_is_promoted_and_can_read_the_audit_log` |
| No audit trail | A failed login left no record anywhere | Append-only `audit_log`, credential-shaped fields redacted before write | `test_failed_login_is_audited`, `test_audit_detail_redacts_secrets` |
| No request body limit | A 100 MB JSON body was parsed before any validation ran | `BodySizeLimitMiddleware`, checked on `Content-Length` and on streamed bytes | `test_oversized_body_is_refused` |
| `/metrics` was open | Traffic volume and model names leaked to anyone who could reach the port | `METRICS_TOKEN`; production refuses to start with neither a token nor an explicit public flag | `test_metrics_endpoint_requires_its_token_when_configured` |
| Result-ingesting endpoints accepted unbounded lists | One authenticated request could write an arbitrarily large object | Bounded schemas and route-level checks (120 rows, 12 configurations, answer length caps) | `test_ingest_is_bounded`, `test_answer_length_is_bounded` |
| Production accepted a short `SECRET_KEY` | A guessable signing key is a full authentication bypass | Minimum length enforced at settings validation | `test_production_refuses_a_short_secret_key` |

## Controls, by area

**Authentication.** Two credentials, one identity model. JWTs carry `sub`, `iat`, `nbf`, `exp`, `jti` and
`type=access`, and the algorithm is fixed by configuration (no `alg` negotiation from the token). API keys are
`isk_` plus 32 random bytes, compared by digest. Both resolve to the same `User`, and `request.state.auth_method`
records which was used.

**Authorisation.** Every protected route depends on `get_current_user`; admin routes add `require_admin`. There
is no route that trusts a client-supplied user id, and no route that takes a tenant id from the payload.

**Tenant isolation.** Every read and write is filtered by `user_id`, and a row belonging to someone else returns
404 rather than 403, so the API does not confirm that an id exists. Covered for requests, conversations,
benchmarks, lab experiments, evaluation runs, traces and API keys.

**Cache isolation.** The cache key includes a `scope` of `user:<id>`, the semantic store filters on that scope,
and `CACHE_SHARE_ACROSS_USERS` defaults to false. A cached answer is additionally validated against the current
request (numbers, dates, negation, documents, parameters) before it can be served, and a request with documents
is never offered a semantic match.

**Secrets.** `SECRET_KEY` and provider keys are `SecretStr`; nothing logs a secret, and the audit redactor
replaces any field whose name contains password, secret, token, key, credential or private. `.env` is gitignored
and `.env.example` holds placeholders only. CI runs a secret scan.

**Resource exhaustion.** Body size cap, message count and length caps, token caps, bounded queue with expiry,
per-user and per-key concurrency, per-key rate limits, and bounded ingestion. The scheduler rejects rather than
queues when the queue is full, which is the behaviour that keeps a single box responsive.

**Malicious provider configuration.** Providers are configured only from environment settings; no endpoint
accepts a base URL. The registry resolves a provider by name from a fixed set and raises `NotFoundError` for
anything else, so a request cannot point the gateway at an arbitrary host. vLLM is off unless enabled.

**Benchmark execution.** There is no endpoint that starts a run: the harness runs outside the gateway and posts
results. What the API can be made to do is store a bounded result set, rate limited and scoped to the caller.

**Transport and browser.** Explicit CORS allowlist (no wildcard with credentials), `X-Content-Type-Options`,
`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a `default-src 'none'` CSP, and `Cache-Control: no-store`
on API responses.

## Not covered

- **No refresh tokens or token revocation list.** A stolen JWT is valid until it expires. Mitigation is a short
  `ACCESS_TOKEN_EXPIRE_MINUTES`; the alternative (a revocation table) is a deliberate omission, not an oversight.
- **No per-tenant billing quotas.** Rate limits are per user and per key, not per plan.
- **No CSRF token.** The API is token-authenticated and does not use cookies, so CSRF does not apply as written;
  if cookie sessions are added later, this changes.
- **No WAF, no IP reputation, no login lockout beyond the rate limit.** Login is limited to 20 attempts per five
  minutes per IP.
- **Audit log has no retention policy.** It grows with use; a production deployment would partition or export it.
- **The Docker images were not built here**, so the container hardening (non-root user, read-only filesystem) is
  written but unverified.

## Production checklist

```ini
ENVIRONMENT=production
SECRET_KEY=<32+ random characters>
METRICS_TOKEN=<random>            # or METRICS_PUBLIC=false
BOOTSTRAP_ADMIN_EMAIL=<your account>
CORS_ORIGINS=https://your-dashboard.example
DATABASE_URL=postgresql+asyncpg://...
REDIS_URL=redis://...
QDRANT_URL=http://...
RATE_LIMIT_REQUESTS=60
MAX_REQUEST_BYTES=1048576
```

Then: apply migrations (`alembic upgrade head`), register the bootstrap account, confirm
`GET /api/v1/admin/audit` shows the registration, and confirm `/metrics` rejects an unauthenticated scrape.
