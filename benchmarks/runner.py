"""The benchmark runner: a warm-up, then a measured burst at each concurrency.

Run it with a config file:

    python -m benchmarks.runner --config benchmarks/config/sweep.json --scenario cache_off

What it does, per concurrency level:

1. A warm-up (sequential requests, discarded). Without it the first level would
   include the model load and report a number that is about start-up.
2. A measured burst: every request is created at once and a semaphore caps how
   many are in flight, so the *submitted* concurrency is the configured level
   and the *active* concurrency is whatever the gateway admits. Those are
   different numbers on a one-core box, and the results keep them apart.
3. Sampling while the burst runs: gateway RSS, system memory, and the
   scheduler's own active/queue counts.
4. A cooldown, so the next level starts from an idle queue.

If a level cannot be run, it is stored as a skipped row with the reason. If the
error rate crosses the configured limit the sweep stops there rather than
pretending the remaining levels were measured.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks import environment as environment_module
from benchmarks.client import AuthError, GatewayClient
from benchmarks.config import BenchmarkConfig, load_config
from benchmarks.metrics import (
    RequestResult,
    Sample,
    error_rate,
    skipped_level,
    summarize_level,
    write_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _read_rss_mb(pid_file: str | None) -> float | None:
    if not pid_file:
        return None
    try:
        pid = int(Path(pid_file).read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


def _system_used_mb() -> float | None:
    try:
        values: dict[str, float] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                values[key] = float(parts[0]) / 1024.0
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        if total is None or available is None:
            return None
        return round(total - available, 2)
    except OSError:
        return None


class InFlight:
    """How many requests the client has open right now, and the peak."""

    def __init__(self) -> None:
        self.current = 0
        self.peak = 0
        self._lock = asyncio.Lock()

    async def enter(self) -> None:
        async with self._lock:
            self.current += 1
            self.peak = max(self.peak, self.current)

    async def leave(self) -> None:
        async with self._lock:
            self.current = max(0, self.current - 1)

    def reset(self) -> None:
        self.current = 0
        self.peak = 0


async def _sampler(
    client: GatewayClient,
    *,
    pid_file: str | None,
    interval: float,
    stop: asyncio.Event,
    samples: list[Sample],
    in_flight: InFlight,
    start: float,
) -> None:
    while not stop.is_set():
        snapshot: dict[str, Any] = {}
        try:
            snapshot = await client.scheduler_snapshot()
        except Exception:  # noqa: BLE001 - sampling must never break a run
            snapshot = {}
        samples.append(
            Sample(
                t=round(time.monotonic() - start, 3),
                gateway_rss_mb=_read_rss_mb(pid_file),
                system_used_mb=_system_used_mb(),
                active=snapshot.get("active_count"),
                queue_depth=snapshot.get("queue_depth"),
                in_flight_client=in_flight.current,
            )
        )
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue


async def _warmup(
    client: GatewayClient,
    config: BenchmarkConfig,
    *,
    count: int,
) -> list[RequestResult]:
    results: list[RequestResult] = []
    for index in range(count):
        prompt_index = index % len(config.prompts)
        outcome = await client.stream_chat(
            index=index,
            prompt_index=prompt_index,
            prompt=config.prompts[prompt_index],
            max_tokens=config.load.max_tokens,
            temperature=config.load.temperature,
            timeout_seconds=config.safety.request_timeout_seconds,
        )
        results.append(outcome.result)
    return results


async def _burst(
    client: GatewayClient,
    config: BenchmarkConfig,
    *,
    concurrency: int,
    requests: int,
    in_flight: InFlight,
) -> tuple[list[RequestResult], float]:
    semaphore = asyncio.Semaphore(concurrency)
    results: list[RequestResult] = []
    started = time.monotonic()
    deadline = started + config.safety.max_wall_seconds_per_level

    async def one(index: int) -> None:
        prompt_index = index % len(config.prompts)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result = RequestResult(index=index, prompt_index=prompt_index, status="error")
            result.error_code = "level_deadline"
            results.append(result)
            return
        async with semaphore:
            await in_flight.enter()
            try:
                outcome = await client.stream_chat(
                    index=index,
                    prompt_index=prompt_index,
                    prompt=config.prompts[prompt_index],
                    max_tokens=config.load.max_tokens,
                    temperature=config.load.temperature,
                    timeout_seconds=min(config.safety.request_timeout_seconds, remaining),
                )
                results.append(outcome.result)
            finally:
                await in_flight.leave()

    tasks = [asyncio.create_task(one(index)) for index in range(requests)]
    await asyncio.gather(*tasks)
    wall = time.monotonic() - started
    results.sort(key=lambda item: item.index)
    return results, wall


async def _wait_for_idle(client: GatewayClient, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            snapshot = await client.scheduler_snapshot()
        except Exception:  # noqa: BLE001
            return
        if not snapshot or (
            not snapshot.get("active_count") and not snapshot.get("queue_depth")
        ):
            return
        await asyncio.sleep(0.5)


def _write_outputs(run: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{run['external_id']}.json"
    csv_path = output_dir / f"{run['external_id']}.csv"
    json_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    write_csv(str(csv_path), run["measurements"])
    return json_path, csv_path


def _read_gateway_env(path: str | None) -> dict[str, str]:
    """The exact environment the gateway was started with, minus the secret."""
    if not path:
        return {}
    values: dict[str, str] = {}
    try:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip() == "SECRET_KEY":
                continue
            values[key.strip()] = value.strip()
    except OSError:
        return {}
    return values


async def run_scenario(
    config: BenchmarkConfig,
    *,
    scenario_name: str,
    label: str | None = None,
    run_id: str | None = None,
    ingest: bool | None = None,
    levels: list[int] | None = None,
    requests_per_level: int | None = None,
    gateway_env_path: str | None = None,
) -> dict[str, Any]:
    scenario = config.scenario(scenario_name)
    levels = levels or config.load.levels
    gateway_env = _read_gateway_env(gateway_env_path)
    if requests_per_level is not None:
        config.load.requests_per_level = requests_per_level

    stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
    external_id = run_id or f"{config.name}-{scenario.name}-{stamp}"
    client = GatewayClient(
        config.gateway.base_url,
        max_connections=max(200, max(levels) + 20),
        timeout_seconds=config.safety.request_timeout_seconds,
    )
    started_at = _utcnow()
    measurements: list[dict[str, Any]] = []
    notes: list[str] = []
    status = "completed"
    try:
        await client.authenticate(
            config.gateway.email, config.gateway.password, config.gateway.full_name
        )
        env = await environment_module.capture(
            client,
            repo_root=REPO_ROOT,
            model_path=os.environ.get("LLAMACPP_MODEL_PATH"),
            harness="python-async",
        )
        gateway_cache = (env.get("gateway", {}).get("cache") or {})
        if gateway_cache and bool(gateway_cache.get("enabled")) != scenario.cache_enabled:
            notes.append(
                f"scenario '{scenario.name}' expects cache_enabled={scenario.cache_enabled} "
                f"but the gateway reports {gateway_cache.get('enabled')}"
            )
        await _wait_for_idle(client)

        abort_reason: str | None = None
        for index, concurrency in enumerate(levels):
            if abort_reason is not None:
                measurements.append(skipped_level(concurrency, abort_reason))
                continue
            requests = config.load.requests_for(concurrency)
            print(
                f"[{scenario.name}] concurrency={concurrency} requests={requests} "
                f"(warm-up {config.load.warmup_requests})",
                flush=True,
            )
            await _warmup(client, config, count=config.load.warmup_requests)
            await _wait_for_idle(client)

            in_flight = InFlight()
            samples: list[Sample] = []
            stop = asyncio.Event()
            start = time.monotonic()
            sampler = asyncio.create_task(
                _sampler(
                    client,
                    pid_file=config.gateway.pid_file,
                    interval=config.gateway.sample_interval_seconds,
                    stop=stop,
                    samples=samples,
                    in_flight=in_flight,
                    start=start,
                )
            )
            results, wall = await _burst(
                client,
                config,
                concurrency=concurrency,
                requests=requests,
                in_flight=in_flight,
            )
            stop.set()
            with contextlib.suppress(asyncio.CancelledError):
                await sampler
            measurement = summarize_level(
                concurrency=concurrency,
                results=results,
                wall_seconds=wall,
                samples=samples,
                submitted_max=min(requests, concurrency),
            )
            measurements.append(measurement)
            print(
                f"[{scenario.name}] concurrency={concurrency} "
                f"ok={measurement['successes']} errors={measurement['errors']} "
                f"rps={measurement['rps']} p95={measurement['e2e_p95_ms']}ms "
                f"ttft_p95={measurement['ttft_p95_ms']}ms hit_rate={measurement['hit_rate']}",
                flush=True,
            )
            if measurement["errors"]:
                notes.append(
                    f"concurrency {concurrency}: {measurement['errors']} error(s) "
                    f"{measurement['error_breakdown']}"
                )
            if error_rate(measurement) > config.safety.abort_on_error_rate:
                abort_reason = (
                    f"aborted after concurrency {concurrency}: error rate "
                    f"{error_rate(measurement):.0%} exceeded "
                    f"{config.safety.abort_on_error_rate:.0%}"
                )
                notes.append(abort_reason)
                status = "partial"
            # Write after every level: a sandbox restart in the middle of a
            # sweep must not throw away the levels that already ran.
            _write_outputs(
                {
                    "external_id": external_id,
                    "label": label or f"{config.name} / {scenario.name}",
                    "scenario": scenario.name,
                    "harness": "python-async",
                    "status": "partial" if len(measurements) < len(levels) else status,
                    "started_at": started_at.isoformat(),
                    "finished_at": _utcnow().isoformat(),
                    "config": {**config.to_dict(), "gateway_env": gateway_env},
                    "environment": env,
                    "summary": {"partial": True, "levels_recorded": len(measurements)},
                    "notes": "; ".join(notes) if notes else None,
                    "measurements": measurements,
                },
                REPO_ROOT / config.output_dir,
            )
            if index < len(levels) - 1:
                await _wait_for_idle(client)
                await asyncio.sleep(config.load.cooldown_seconds)

        finished_at = _utcnow()
        measured = [row for row in measurements if not row["skipped"]]
        summary = {
            "levels_measured": len(measured),
            "levels_skipped": len(measurements) - len(measured),
            "requests": sum(row["requests"] for row in measurements),
            "successes": sum(row["successes"] for row in measurements),
            "errors": sum(row["errors"] for row in measurements),
            "peak_rps": max((row["rps"] or 0.0) for row in measured) if measured else None,
            "peak_tokens_per_second": max(
                (row["tokens_per_second"] or 0.0) for row in measured
            )
            if measured
            else None,
            "total_output_tokens": sum(row["output_tokens_total"] for row in measurements),
            "notes": notes,
        }
        run = {
            "external_id": external_id,
            "label": label or f"{config.name} / {scenario.name}",
            "scenario": scenario.name,
            "harness": "python-async",
            "status": status,
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "config": {**config.to_dict(), "gateway_env": gateway_env},
            "environment": env,
            "summary": summary,
            "notes": "; ".join(notes) if notes else None,
            "measurements": measurements,
        }
    except AuthError as exc:
        run = {
            "external_id": external_id,
            "label": label or f"{config.name} / {scenario.name}",
            "scenario": scenario.name,
            "harness": "python-async",
            "status": "failed",
            "started_at": started_at.isoformat(),
            "finished_at": _utcnow().isoformat(),
            "config": {**config.to_dict(), "gateway_env": gateway_env},
            "environment": {},
            "summary": {"error": str(exc)},
            "notes": str(exc),
            "measurements": measurements,
        }
    finally:
        await client.aclose()

    json_path, csv_path = _write_outputs(run, REPO_ROOT / config.output_dir)
    run["outputs"] = {"json": str(json_path), "csv": str(csv_path)}
    should_ingest = config.ingest if ingest is None else ingest
    if should_ingest and run["status"] != "failed":
        await _ingest(config, run)
    elif should_ingest:
        print("run failed before any level ran; not ingested", flush=True)
    return run


async def _ingest(config: BenchmarkConfig, run: dict[str, Any]) -> None:
    client = GatewayClient(config.gateway.base_url)
    try:
        await client.authenticate(
            config.gateway.email, config.gateway.password, config.gateway.full_name
        )
        payload = {key: value for key, value in run.items() if key != "outputs"}
        response = await client._client.post(  # noqa: SLF001 - one call, same client
            "/api/v1/benchmarks/runs", json=payload, headers=client.headers
        )
        if response.status_code == 201:
            print(f"ingested run {run['external_id']} -> {response.json().get('id')}", flush=True)
        elif response.status_code == 409:
            print(
                f"run {run['external_id']} already stored "
                f"({response.json().get('error', {}).get('details')})",
                flush=True,
            )
        else:
            print(f"ingest failed: HTTP {response.status_code} {response.text[:200]}", flush=True)
    finally:
        await client.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="InferScale benchmark runner")
    parser.add_argument("--config", default=str(REPO_ROOT / "benchmarks/config/sweep.json"))
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--levels", default=None, help="comma-separated override, e.g. 1,5")
    parser.add_argument("--requests-per-level", type=int, default=None)
    parser.add_argument("--no-ingest", action="store_true")
    parser.add_argument(
        "--gateway-env",
        default=None,
        help="env file the gateway was started with; recorded with the run",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    levels = [int(part) for part in args.levels.split(",")] if args.levels else None
    run = asyncio.run(
        run_scenario(
            config,
            scenario_name=args.scenario,
            label=args.label,
            run_id=args.run_id,
            ingest=False if args.no_ingest else None,
            levels=levels,
            requests_per_level=args.requests_per_level,
            gateway_env_path=args.gateway_env,
        )
    )
    print(json.dumps(run.get("summary", {}), indent=2))
    print(f"json: {run['outputs']['json']}")
    print(f"csv:  {run['outputs']['csv']}")
    return 0 if run["status"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
