# Request lifecycle

One streaming request, from the browser to a token and back, including the paths that fail.

## 1. Browser

`Playground.tsx` builds `{messages, provider, model, temperature, top_p, max_tokens, conversation_id}` and calls `streamChat()` in `src/lib/api.ts`. That function uses `fetch` (not `EventSource`, because the request needs a body and an `Authorization` header), reads `response.body` with a `ReadableStream` reader, buffers text, and splits SSE frames on a blank line.

The UI immediately appends the user's message and an empty assistant message with `pending: true`. Nothing is shown until the first `delta`, at which point the pending placeholder is replaced by real text.

## 2. Gateway entry

`RequestContextMiddleware` assigns or reuses `X-Request-ID`, stores it in a `ContextVar`, and times the request. The rate-limit dependency increments `inferscale:rl:chat:stream:<user>:<window-bucket>` in Redis (or the in-memory map) and raises 429 with `Retry-After` when the window is full.

Authentication runs first for protected routes: `HTTPBearer` → `decode_access_token` → user lookup → `is_active` check. A missing or invalid token is 401 with `WWW-Authenticate: Bearer`.

## 3. Preflight

`ChatService.preflight` does everything that can fail cleanly before the response starts:

- at least one user message (schema validator);
- prompt estimate under `MAX_INPUT_TOKENS`, else 413;
- provider candidates resolved (health, model list), else 404/503;
- `conversation_id` belongs to the caller, else 404.

Only then does the endpoint return a `StreamingResponse`.

## 4. Persist and announce

Inside the generator, before the first token:

1. Create or load the conversation (title from the first user message).
2. Insert an `inference_requests` row with `status = "streaming"`, the chosen provider/model and the generation parameters.
3. Insert the user message.
4. Register an `ActiveRequest` (cancel event) and increment the active gauge.
5. Emit `meta` with the request id, provider, model, `simulated` flag and conversation id.

If the provider is unavailable and a fallback is chosen, a second `meta` is emitted with `fallback_from` set and the request row is updated.

## 5. Generation

`ChatService.generate` walks the candidate list. For each candidate it opens the provider stream and forwards:

- `delta` → accumulate text, record TTFT on the first one, emit to the client;
- `usage` → hold until the end;
- `done` → record the finish reason.

Between chunks it checks the cancel event and the overall deadline (`PROVIDER_TIMEOUT_SECONDS`). Every 20 deltas it also asks the ASGI request whether the client disconnected; a disconnect sets the same cancel event, so both cancellation paths converge.

## 6. Finish

Regardless of outcome, the same block runs:

- estimate usage if the provider did not report it (`estimated: true`);
- compute tokens/s over the decoding window;
- update the request row (status, tokens, TTFT, latency, finish reason, `completed_at`);
- append the assistant message (partial text is kept for cancellations);
- update the conversation's last provider/model;
- remove the active request and update metrics and logs.

Then exactly one terminal event is emitted: `usage` + `done`, or `cancelled`, or `error`.

## Failure paths

| Where it fails | What the client sees |
| --- | --- |
| Validation, auth, rate limit, unknown provider, oversized prompt | HTTP 4xx with the error envelope; no stream is opened |
| Provider unreachable before the first token | Next candidate is tried; `meta` again with `fallback_from` |
| Provider fails after tokens were sent | `error` event, request row `status = error`, `error_code` set |
| Client presses Cancel | `cancelled` event with partial content; row `status = cancelled` |
| Client closes the tab | Same as cancel, discovered by the disconnect check; the provider stops |
| Generation exceeds the timeout | `error` event with `provider_error`, row marked failed |

## Non-streaming path

`POST /api/v1/chat/completions` uses the same resolution and persistence logic but consumes the generation iterator internally and returns one JSON object with the same metadata. Errors surface as normal HTTP statuses because there is no stream to carry them.

---

## With the cache in the middle (Phase 2)

```
1. authenticate, rate limit, validate the payload
2. build messages (system prompt, context documents, history)
3. resolve provider candidates (validation only; no call yet)
4. analyse the query            -> sensitive / dynamic / too large?  -> bypass
5. build the canonical key      -> scope + model + params + messages + documents
6. exact lookup                 -> hit: skip to 9
7. embed + search Qdrant        -> filter to the same partition, top-k neighbours
8. validate each candidate      -> first accepted wins; otherwise a named miss
9. hit:  persist the turn, replay meta -> delta* -> usage -> done, record the hit
   miss: persist the turn, stream from the provider, then store exact + semantic
```

A hit and a miss emit the same SSE event sequence; the `cache` block in `meta`,
`usage` and `done` is what differs. A hit still writes the user message and the
answer into the conversation, so the next turn's history is correct and
multi-turn behaviour is unaffected.

Errors and cancellations are never stored. A simulated answer is only stored
when `CACHE_ALLOW_SIMULATED=true`, so a simulation cannot be served later as a
real generation.

---

## Phase 6 additions to the lifecycle

Two stages were added in front of everything else, and one wraps the whole request.

**1. Transport guards.** `BodySizeLimitMiddleware` refuses a body over `MAX_REQUEST_BYTES` before the app
parses it (413, with the standard envelope). `SecurityHeadersMiddleware` sets the response headers on the way
out. `RequestContextMiddleware` assigns or reuses `X-Request-ID`, begins a trace, and logs exactly one
`request_completed` line with the duration, the status, the trace id and how the caller authenticated.

**2. Authentication and authorisation.** A JWT or an `isk_` API key resolves to a `User`. An API key is looked
up by SHA-256 digest, checked for revocation and expiry, and its `last_used_at` is refreshed at most once a
minute. Every protected route depends on `get_current_user`; admin routes add `require_admin`; a non-admin gets
403. A failed login, a successful one, a key creation and a key revocation each write an audit row on their own
session, so a later rollback cannot erase the record.

**3. Trace spans.** Inside the request, `routing`, `cache_lookup`, `admission` and `provider_stream` each record
a span with the decision they reached: which tier and why, whether the cache hit and why not, how long the
request waited for a slot, and what the provider actually produced. The trace is readable at
`/api/v1/traces/{request_id}` by the account that made the request, and nowhere else.

Failure paths, in order of likelihood: 401 before anything else runs; 429 from the rate limiter before the
cache is consulted; a cache refusal is not an error, it is a miss with a named reason; a queue timeout is a 503
with `queue_timeout`; a provider failure after the stream opened arrives as an `error` event, not an HTTP status,
because the headers are already sent.
