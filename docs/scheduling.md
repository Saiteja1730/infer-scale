# Admission control and request scheduling

One CPU, a fixed number of inference slots, a bounded amount of memory. The
scheduler decides, per request, whether it runs now, waits, is refused, or
should go to a different model, and it records why.

## The four outcomes

| outcome | when | what the caller sees |
| --- | --- | --- |
| `execute` | a slot is free and the budgets allow it | normal response |
| `queue` | admissible, but every slot is busy | waits, then runs; a `scheduled` SSE event carries the wait |
| `reject` | queue full, token budget exhausted, or nothing can hold the request | 503 or 429 with `Retry-After` and the reasons |
| `route_elsewhere` | this model cannot hold the KV cache but another candidate can | the router's alternative is used |

Backpressure is a refusal with a retry hint, never a silent drop and never an
unbounded queue.

## KV-cache estimate

Theoretical, from the standard formula:

    bytes = 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes * tokens

Architecture parameters are read from the served model's own GGUF metadata at
runtime when the model is loaded (`source: gguf-metadata`), fall back to a
published catalogue entry (`source: catalog`), and otherwise use a deliberately
pessimistic default (`source: assumed`). The estimate is labelled `theoretical`
everywhere it surfaces and is never presented as measured memory. For the 0.5B
model at 8k tokens it is about 25 MB; the 512 MB per-request budget is a
ceiling, not a measurement.

## Policy

* **Bounded.** `SCHEDULER_MAX_CONCURRENCY` slots, `SCHEDULER_MAX_QUEUE` waiting.
* **Expiring.** A queued request has a deadline (`SCHEDULER_QUEUE_TIMEOUT_SECONDS`);
  past it the request is dropped with `queue_timeout`.
* **Prioritised with aging.** `interactive` < `normal` < `batch`, and a waiting
  request gains one whole priority level per
  `SCHEDULER_PRIORITY_AGING_SECONDS`, so batch work cannot be starved. Whole
  levels matter: a fractional bonus would outrank the fairness tiebreak and
  quietly defeat it.
* **Fair.** Among admissible requests the caller with fewer requests in flight
  goes first, and no caller may hold more than
  `SCHEDULER_MAX_CONCURRENT_PER_USER` slots.
* **Cancellable.** Cancelling a queued request removes it immediately; cancelling
  a running one sets the event the generation loop already checks between tokens.
* **Budgeted.** `SCHEDULER_TOKEN_BUDGET` tokens per
  `SCHEDULER_TOKEN_WINDOW_SECONDS`; over budget is a refusal, not a slow crawl.
* **Cache hits bypass it.** A cached answer runs no model, so it takes no slot.

## Where it sits in the request path

    route -> cache lookup -> admission -> generation -> release

The slot is released however the request ends, including client disconnect
(`ChatService.stream_events` releases in a `finally`), and the tokens a request
actually spent are added to the window when it finishes.

## Endpoints

| method | path | what it returns |
| --- | --- | --- |
| GET | `/api/v1/scheduler` | slots in use, the queue, counters, limits, tokens in window |
| GET | `/api/v1/scheduler/queue` | only the waiting requests, in admission order |
| POST | `/api/v1/requests/{id}/cancel` | cancels a queued or running request |

Prometheus output adds `inferscale_scheduler_active`, `..._queue_depth`,
`..._admitted_total`, `..._rejected_total` and `..._expired_total`.

## Verification

Unit tests cover the KV formula against a hand computation, metadata parsing,
every admission outcome, slot accounting, queue ordering, priority, fairness,
expiry, cancellation and backpressure. Integration tests cover the endpoints
and a real admitted request. What was **not** run: Docker (it is not available
in this environment), so the Compose topology is unverified; everything above
was verified natively against real Redis-free in-memory backends and the real
llama.cpp model.
