# Observability

Three signals, all of them produced by the gateway itself: metrics for aggregates, traces for one request's
stages, and structured logs for the record. None of them is sampled, estimated or synthesised.

## Metrics

`GET /metrics` serves the Prometheus text format (0.0.4). If `METRICS_TOKEN` is set, a bearer token or
`?token=` is required; in production the app refuses to start with neither a token nor `METRICS_PUBLIC=true`.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `inferscale_requests_total` | counter | `provider`, `model`, `status`, `simulated` | Completed inference requests, by outcome |
| `inferscale_request_errors_total` | counter | `code` | Failures by error code (`rate_limited`, `provider_error`, …) |
| `inferscale_errors_total` | counter | — | Total failed requests |
| `inferscale_cancelled_total` | counter | — | Requests the client cancelled |
| `inferscale_simulated_total` | counter | — | Responses produced without a model |
| `inferscale_active_requests` | gauge | — | Requests currently streaming |
| `inferscale_queue_depth` | gauge | — | Requests waiting for an inference slot |
| `inferscale_request_duration_seconds` | histogram | `le` | End-to-end latency |
| `inferscale_ttft_seconds` | histogram | `le` | Time to first streamed token |
| `inferscale_tpot_seconds` | histogram | `le` | (end-to-end − TTFT) / completion tokens |
| `inferscale_tokens_total` | counter | `direction` | Prompt and completion tokens |
| `inferscale_model_tokens_total` | counter | `model`, `direction` | Tokens per model, i.e. model usage |
| `inferscale_cache_events_total` | counter | `outcome` | hit / miss / bypass seen by this process |
| `inferscale_cache_hits_total` | counter | `kind` | Shared cache counters (survive a restart) |
| `inferscale_cache_misses_total`, `inferscale_cache_bypasses_total` | counter | `reason` | Cache decisions |
| `inferscale_cache_guard_rejections_total` | counter | `reason` | Semantic candidates refused by validation |
| `inferscale_cache_hit_rate` | gauge | — | Hits / lookups |
| `inferscale_routing_decisions_total` | counter | `tier`, `reason` | Router decisions and why |
| `inferscale_provider_health` | gauge | `provider` | 1 usable, 0 unusable |
| `inferscale_scheduler_active`, `_queue_depth` | gauge | — | Slots held, queue length |
| `inferscale_scheduler_admitted_total`, `_rejected_total`, `_expired_total` | counter | — | Admission outcomes |
| `inferscale_build_info` | gauge | `version`, `environment` | Always 1; carries build metadata |

Histogram buckets: 50 ms to 60 s for latency and TTFT; 10 ms to 2 s for TPOT. Buckets are cumulative and the
`+Inf` bucket always equals `_count`, which the unit tests assert.

**Per process, not per cluster.** With several replicas each exposes its own counters; Prometheus aggregates.
The cache counters are the exception: they live in Redis and are shared.

## Grafana

`infrastructure/grafana/dashboards/inferscale-gateway.json` has 13 panels: requests, active requests, error
rate, queue and slots, latency percentiles, TTFT and TPOT, token throughput, cache outcomes, errors by code,
provider health, routing decisions, model usage, and a per-model breakdown. Every query reads a metric above.

```bash
docker compose --profile observability up -d   # Prometheus :9090, Grafana :3000 (admin/admin by default)
```

Provisioning is in `infrastructure/grafana/provisioning/`; the scrape config in
`infrastructure/prometheus/prometheus.yml` targets `backend:8000/metrics`. Not built in this environment (no
Docker): the JSON and YAML are config, not verified runs.

There are no GPU panels and no invented series. If a metric is absent, the panel shows nothing rather than a
flat zero.

## Traces

One trace per request, keyed by the same id the client sees in `X-Request-ID`. `GET /api/v1/traces` lists the
recent ones for the caller; `GET /api/v1/traces/{request_id}` returns one in full. Another account's trace is a
404.

| Span | Attributes |
| --- | --- |
| `routing` | `enabled`, `tier`, `pinned`, `complexity` |
| `cache_lookup` | `hit`, `kind`, `bypass_reason` |
| `admission` | `decision`, `queue_wait_ms`, `priority` |
| `provider_stream` | `provider`, `model`, `ttft_ms`, `completion_tokens`, `status` |

The buffer holds the last `TRACE_BUFFER_SIZE` traces (default 500) and reports how many it dropped. This is not
distributed tracing: one process, one buffer, deliberately close to the OpenTelemetry span shape so exporting
later is a mapping rather than a rewrite.

## Logs

One JSON object per line. Every line carries `timestamp`, `level`, `logger`, `message`, `request_id`, `user_id`,
`trace_id` and `auth_method` when known, plus event-specific fields.

| Event | Notable fields |
| --- | --- |
| `request_completed` | `method`, `path`, `status_code`, `duration_ms`, `client` |
| `generation_finished` | `provider`, `model`, `latency_ms`, `ttft_ms`, `tokens` |
| `cache_hit_served` | `kind`, `similarity`, `saved_prompt_tokens` |
| `audit_event` | `action`, `outcome`, `target_type`, `target_id` |
| `startup_complete` | providers, cache backends, router and scheduler state |

`LOG_JSON=false` switches to a plain single-line format for reading by eye.

## What to look at first when something is slow

1. `inferscale_queue_depth` and `inferscale_scheduler_active`: is the request waiting, or is the model slow?
2. The trace for that request id: `admission.queue_wait_ms` separates queueing from generation.
3. `inferscale_ttft_seconds` against `inferscale_tpot_seconds`: prefill-bound or decode-bound?
4. `inferscale_cache_events_total`: did the cache refuse, and does `inferscale_cache_bypasses_total{reason}` say
   why?
