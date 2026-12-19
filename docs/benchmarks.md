# Benchmarks

Phase 4 measures the gateway on the machine it runs on and stores the results
so they can be compared later. The rule for everything on this page: a number is
either measured or it is not here. Where a measurement could not be taken, the
run records why.

## What is measured

| Metric | How it is obtained |
| --- | --- |
| Time to first token (TTFT) | Client wall clock from sending the request to the first `delta` event on the SSE stream |
| Time per output token (TPOT) | `(end_to_end − ttft) / (completion_tokens − 1)`, from the token count the gateway reports |
| End-to-end latency | Client wall clock from send to the stream closing |
| P50 / P95 / P99 | Linear-interpolated percentiles over the completed requests of that level |
| Requests per second | Successful requests ÷ the level's wall-clock duration |
| Output tokens per second | Output tokens of completed requests ÷ the same duration. On a cache hit these are **replayed** tokens, not freshly generated ones, so the cache-on figure is a delivery rate, not a decode rate |
| Active vs submitted concurrency | Submitted is what the harness opened; active is the gateway's own `active_count`, sampled from `/api/v1/scheduler` once a second |
| Queue wait | The `scheduled` event's `queue_wait_ms`, which the scheduler measures as wall clock |
| Cache hit rate | Cache outcome on each response (`meta.cache`), split into hits, misses, guard bypasses and "cache disabled" |
| Error rate | Requests that did not complete, broken down by error code |
| Memory | Gateway RSS from `/proc/<pid>/status` and system used memory from `/proc/meminfo`, sampled once a second |
| Serving cost | **Not reported.** There is no GPU and no metered API on this box, so any cost figure would be an assumption, not a measurement |

Nothing is extrapolated: a level that could not run is stored with
`skipped: true` and a reason.

## How a sweep runs

```bash
benchmarks/run_sweep.sh cache_off     # starts the gateway with cache off, then sweeps
benchmarks/run_sweep.sh cache_on      # same prompts, cache on
benchmarks/run_sweep.sh stop
```

`run_sweep.sh` starts the gateway with `benchmarks/env/<scenario>.env`, waits
for `/ready`, copies that env file next to the results with the signing key
removed, and hands it to the runner so the run records exactly what the gateway
was configured with.

The runner (`python -m benchmarks.runner`) then, for each concurrency level in
`benchmarks/config/sweep.json`:

1. sends `warmup_requests` sequential requests and discards them, so the first
   measured request does not include the model load;
2. waits for the scheduler to be idle;
3. creates all requests for the level at once behind a semaphore of size
   `concurrency`, and times each one;
4. samples the gateway and the scheduler once a second while the level runs;
5. waits for the queue to drain and cools down before the next level.

Safety limits live in the same config: per-request timeout, a wall-clock cap per
level, an error-rate abort, and a total request budget the sweep cannot exceed.

### The Locust path was removed in Phase 5

Phase 4 shipped a Locust file and a config-driven runner alongside the Python
harness, with a note that the Locust path was not verified: on Locust 2.46 the
`chat/stream` request never appeared in Locust's statistics (only the login
request did) and the token and cache counters stayed at zero.

Phase 5 closed that gap by removing it. Keeping a second engine that produces
empty runs invites someone to quote a Locust number that does not exist, and a
half-working harness is worse than one verified harness. `benchmarks/locustfile.py`
and `benchmarks/locust_runner.py` are gone, `locust` is no longer a benchmark
dependency, and the schema keeps the `"locust"` literal only so a row stored by
the old path still validates.

**Every number in this repository comes from the Python harness
(`benchmarks/runner.py`).** It is the supported engine: config-driven, warm-up
before each level, per-request timeouts, error-rate abort, JSON/CSV export, and
a skipped row with a reason for a level the hardware cannot run. If a Locust
engine is wanted later, it has to be written against Locust's current event API
and verified against a known result before it stores anything.

## The configuration measured here

The box is one vCPU and 2 GB of RAM with no GPU, so the sweep is configured for
what that hardware can actually do:

| Setting | Value | Why |
| --- | --- | --- |
| `SCHEDULER_MAX_CONCURRENCY` | 1 | One vCPU; two threads on one core do not add throughput, and the in-process llama.cpp context is shared |
| `SCHEDULER_MAX_QUEUE` | 256 | Wide enough that concurrency 100 is observable instead of rejected |
| `SCHEDULER_QUEUE_TIMEOUT_SECONDS` | 600 | Long enough for the last request at concurrency 100 to be served rather than expire |
| `RATE_LIMIT_ENABLED` | false | The limiter would answer 429 long before the model saturated; this phase measures the inference path |
| `CACHE_ENABLED` | per scenario | The only difference between the two sweeps |
| Model | Qwen2.5-0.5B-Instruct Q4_K_M | Runs on CPU in-process through llama.cpp |

All of this is copied into every run, so a result can be read without guessing
what produced it.

## Results

The tables below are generated from the stored run files by
`python -m benchmarks.summarize benchmarks/results/<run>.json`, so they cannot
drift from the data.

### Cache off (every request is a real generation)

Run `inferscale-cpu-baseline-cache_off-20261219T210203Z`, harness `python-async`, 6 levels, 201 requests.

| Submitted | Requests | Errors | RPS | tok/s | TTFT p50 | TTFT p95 | TPOT p50 | e2e p50 | e2e p95 | e2e p99 | Queue p95 | Active max | Hit rate | RSS peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 0 | 0.35 | 17.1 | 374 ms | 419 ms | 52 ms | 2.80 s | 2.88 s | 2.91 s | 0 ms | 1/1 | — | 1158 MB |
| 5 | 8 | 0 | 0.35 | 17.0 | 10.27 s | 11.72 s | 52 ms | 12.74 s | 14.18 s | 14.20 s | 11.30 s | 1/5 | — | 1175 MB |
| 10 | 10 | 0 | 0.36 | 17.1 | 12.95 s | 24.27 s | 52 ms | 15.36 s | 26.75 s | 27.79 s | 23.66 s | 1/10 | — | 1181 MB |
| 25 | 25 | 0 | 0.36 | 17.3 | 34.01 s | 63.70 s | 52 ms | 36.41 s | 66.19 s | 68.81 s | 62.97 s | 1/25 | — | 1204 MB |
| 50 | 50 | 0 | 0.35 | 16.9 | 71.42 s | 132.86 s | 52 ms | 73.88 s | 135.29 s | 140.85 s | 131.09 s | 1/50 | — | 1259 MB |
| 100 | 100 | 0 | 0.35 | 16.9 | 143.73 s | 268.00 s | 53 ms | 146.16 s | 270.48 s | 281.06 s | 263.99 s | 1/100 | — | 1338 MB |

Environment: Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz, 1 vCPU, 1993.0 MB RAM, no GPU. Model qwen2.5-0.5b-instruct-q4_k_m (Q4_K_M), Redis 7.2.5, Qdrant 1.10.1, llama-cpp-python 0.3.38, commit 6db4018a53b4.

### Cache on (same eight prompts, exact hits)

Run `inferscale-cpu-baseline-cache_on-20261219T211407Z`, harness `python-async`, 6 levels, 201 requests.

| Submitted | Requests | Errors | RPS | tok/s | TTFT p50 | TTFT p95 | TPOT p50 | e2e p50 | e2e p95 | e2e p99 | Queue p95 | Active max | Hit rate | RSS peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 0 | 0.47 | 22.4 | 391 ms | 414 ms | 52 ms | 2.84 s | 2.86 s | 2.86 s | 0 ms | 1/1 | 25% | 1157 MB |
| 5 | 8 | 0 | 28.24 | 1355.4 | 133 ms | 212 ms | 0 ms | 146 ms | 242 ms | 250 ms | 0 ms | 0/5 | 100% | 1157 MB |
| 10 | 10 | 0 | 27.42 | 1316.3 | 293 ms | 345 ms | 0 ms | 304 ms | 353 ms | 361 ms | 0 ms | 0/10 | 100% | 1161 MB |
| 25 | 25 | 0 | 24.97 | 1198.5 | 706 ms | 982 ms | 1 ms | 766 ms | 993 ms | 997 ms | 0 ms | 0/25 | 100% | 1162 MB |
| 50 | 50 | 0 | 25.52 | 1225.0 | 1.52 s | 1.89 s | 4 ms | 1.72 s | 1.89 s | 1.93 s | 0 ms | 0/50 | 100% | 1168 MB |
| 100 | 100 | 0 | 21.23 | 1019.3 | 3.62 s | 4.43 s | 11 ms | 4.17 s | 4.55 s | 4.60 s | 0 ms | 0/100 | 100% | 1177 MB |

Environment: Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz, 1 vCPU, 1993.0 MB RAM, no GPU. Model qwen2.5-0.5b-instruct-q4_k_m (Q4_K_M), Redis 7.2.5, Qdrant 1.10.1, llama-cpp-python 0.3.38, commit 6db4018a53b4.
