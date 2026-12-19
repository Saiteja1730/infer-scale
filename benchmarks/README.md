# Benchmark harness

Two engines, one result store.

| File | Purpose |
| --- | --- |
| `config/sweep.json` | The sweep: concurrency levels, requests per level, prompts, generation parameters, safety limits, scenarios |
| `env/*.env` | Gateway configuration per scenario, read by `run_sweep.sh` (the repo keeps no `.env`) |
| `runner.py` | Python driver: warm-up, measured burst, sampling, JSON + CSV, ingest |
| `client.py` | Streaming client that times TTFT/TPOT/end-to-end from outside |
| `metrics.py` | Percentiles, level summaries, CSV writer |
| `environment.py` | Hardware, software, model fingerprint, gateway settings |
| `locustfile.py` | Locust user: same prompts, TTFT as a custom event |
| `locust_runner.py` | Runs Locust per level from the same config and stores the results |
| `summarize.py` | Renders a stored run as Markdown tables for the docs |
| `tests/` | Harness tests (percentiles, summaries, config, SSE parsing) |

## Running a sweep

```bash
benchmarks/run_sweep.sh cache_off      # gateway with CACHE_ENABLED=false, then the sweep
benchmarks/run_sweep.sh cache_on       # gateway with CACHE_ENABLED=true, same prompts
benchmarks/run_sweep.sh stop

# Locust cross-check at a few levels
python -m benchmarks.locust_runner --config benchmarks/config/sweep.json --scenario cache_off
```

The runner needs the gateway reachable at `gateway.base_url` in the config and
an account it can log in with (it registers the configured email on first use).

## What it will not do

- It will not invent a level: a concurrency it cannot run is stored with
  `skipped: true` and a reason.
- It will not report a percentile it did not measure: a level with no successful
  request has `null` latencies, not zeroes.
- It will not count a disabled cache as a cache bypass: `cache_disabled` is a
  separate column from `cache_bypasses`.
- It will not spend more than `safety.max_total_requests` or run a level longer
  than `safety.max_wall_seconds_per_level`.
