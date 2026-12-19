"""Run the Locust load test level by level and store the results.

This wrapper is deliberately thin: it starts Locust in headless mode at each
configured user count, reads Locust's own CSV output, and posts the same run
shape the Python harness posts. Locust's numbers are its own; nothing is
recomputed except the error rate and the token rate, which come from the
counters the locustfile writes when it stops.

Usage:

    python -m benchmarks.locust_runner --config benchmarks/config/sweep.json \
        --scenario cache_off
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from benchmarks import environment as environment_module
from benchmarks.client import GatewayClient
from benchmarks.config import load_config
from benchmarks.metrics import skipped_level

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _float(row: dict[str, str], key: str) -> float | None:
    value = (row.get(key) or "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


class Sampler(threading.Thread):
    """Poll the gateway's own scheduler state while Locust runs."""

    def __init__(self, base_url: str, token: str, pid_file: str | None, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.pid_file = pid_file
        self.interval = interval
        self.stop = threading.Event()
        self.active: list[int] = []
        self.queue: list[int] = []
        self.rss: list[float] = []
        self.used: list[float] = []

    def run(self) -> None:
        headers = {"Authorization": f"Bearer {self.token}"}
        while not self.stop.is_set():
            try:
                body = requests.get(
                    f"{self.base_url}/api/v1/scheduler", headers=headers, timeout=5
                ).json()
                self.active.append(int(body.get("active_count") or 0))
                self.queue.append(int(body.get("queue_depth") or 0))
            except Exception:  # noqa: BLE001 - sampling is best effort
                pass
            rss = _read_rss(self.pid_file)
            if rss is not None:
                self.rss.append(rss)
            used = _system_used()
            if used is not None:
                self.used.append(used)
            self.stop.wait(self.interval)


def _read_rss(pid_file: str | None) -> float | None:
    if not pid_file:
        return None
    try:
        pid = int(Path(pid_file).read_text().strip())
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError):
        return None
    return None


def _system_used() -> float | None:
    try:
        values: dict[str, float] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                values[key] = float(parts[0]) / 1024.0
        if "MemTotal" in values and "MemAvailable" in values:
            return round(values["MemTotal"] - values["MemAvailable"], 2)
    except OSError:
        return None
    return None


def _run_locust(
    *,
    users: int,
    spawn_rate: int,
    run_time_seconds: int,
    csv_prefix: Path,
    stats_path: Path,
    config_path: Path,
    scenario: str,
    base_url: str,
    email: str,
    password: str,
) -> dict[str, Any]:
    env = dict(os.environ)
    env.update(
        {
            "INFERSCALE_CONFIG": str(config_path),
            "INFERSCALE_BASE_URL": base_url,
            "INFERSCALE_EMAIL": email,
            "INFERSCALE_PASSWORD": password,
            "INFERSCALE_LOCUST_STATS": str(stats_path),
            "INFERSCALE_SCENARIO": scenario,
        }
    )
    command = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(REPO_ROOT / "benchmarks" / "locustfile.py"),
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        f"{run_time_seconds}s",
        "--csv",
        str(csv_prefix),
        "--only-summary",
        "--host",
        base_url,
    ]
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=run_time_seconds + 180,
    )
    wall = time.monotonic() - started
    return {
        "returncode": completed.returncode,
        "wall_seconds": wall,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "command": " ".join(command),
    }


def _measurement_from_csv(
    stats_csv: Path,
    *,
    concurrency: int,
    wall_seconds: float,
    counters: dict[str, Any],
    sampler: Sampler,
    run_time_seconds: int,
) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with stats_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_name = {row.get("Name", ""): row for row in rows}
    main = by_name.get("chat/stream")
    ttft = by_name.get("chat/stream:ttft")
    if main is None:
        return skipped_level(concurrency, "locust produced no chat/stream statistics")

    count = int(_float(main, "Request Count") or 0)
    failures = int(_float(main, "Failure Count") or 0)
    rps = _float(main, "Requests/s")
    tokens = int(counters.get("tokens") or 0)
    hits = int(counters.get("cache_hits") or 0)
    lookups = int(counters.get("requests") or 0)
    active = sampler.active or []
    queue = sampler.queue or []
    rss = sampler.rss or []
    used = sampler.used or []
    return {
        "concurrency": concurrency,
        "phase": "measured",
        "requests": count,
        "successes": count - failures,
        "errors": failures,
        "error_breakdown": {"failure": failures} if failures else {},
        "wall_seconds": round(wall_seconds, 3),
        "rps": round(rps, 3) if rps is not None else None,
        "output_tokens_total": tokens,
        "tokens_per_second": round(tokens / wall_seconds, 3) if wall_seconds else None,
        "ttft_p50_ms": _float(ttft, "50%") if ttft else None,
        "ttft_p95_ms": _float(ttft, "95%") if ttft else None,
        "ttft_p99_ms": _float(ttft, "99%") if ttft else None,
        "tpot_p50_ms": None,
        "tpot_p95_ms": None,
        "tpot_p99_ms": None,
        "e2e_p50_ms": _float(main, "50%"),
        "e2e_p95_ms": _float(main, "95%"),
        "e2e_p99_ms": _float(main, "99%"),
        "queue_wait_p50_ms": None,
        "queue_wait_p95_ms": None,
        "queue_wait_p99_ms": None,
        "active_max": max(active) if active else 0,
        "active_mean": round(sum(active) / len(active), 3) if active else None,
        "submitted_max": concurrency,
        "queue_depth_mean": round(sum(queue) / len(queue), 3) if queue else None,
        "cache_hits": hits,
        "cache_misses": max(0, lookups - hits),
        "cache_bypasses": 0,
        "cache_disabled": 0,
        "hit_rate": round(hits / lookups, 4) if lookups else None,
        "memory_rss_peak_mb": round(max(rss), 2) if rss else None,
        "memory_used_peak_mb": round(max(used), 2) if used else None,
        "skipped": False,
        "skip_reason": None,
    }


async def _capture_environment(config) -> dict[str, Any]:
    client = GatewayClient(config.gateway.base_url)
    try:
        await client.authenticate(
            config.gateway.email, config.gateway.password, config.gateway.full_name
        )
        return await environment_module.capture(
            client,
            repo_root=REPO_ROOT,
            model_path=os.environ.get("LLAMACPP_MODEL_PATH"),
            harness="locust",
        )
    finally:
        await client.aclose()


async def _ingest(config, run: dict[str, Any]) -> None:
    client = GatewayClient(config.gateway.base_url)
    try:
        await client.authenticate(
            config.gateway.email, config.gateway.password, config.gateway.full_name
        )
        response = await client._client.post(  # noqa: SLF001
            "/api/v1/benchmarks/runs", json=run, headers=client.headers
        )
        print(f"ingest -> HTTP {response.status_code}", flush=True)
        if response.status_code >= 400:
            print(response.text[:300], flush=True)
    finally:
        await client.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Config-driven Locust sweep")
    parser.add_argument("--config", default=str(REPO_ROOT / "benchmarks/config/sweep.json"))
    parser.add_argument("--scenario", default="cache_off")
    parser.add_argument("--levels", default=None, help="comma-separated override, e.g. 1,10")
    parser.add_argument("--run-time", type=int, default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-ingest", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    locust_cfg = config.locust or {}
    levels = (
        [int(part) for part in args.levels.split(",")]
        if args.levels
        else [int(level) for level in locust_cfg.get("levels", [1, 5, 10])]
    )
    run_time = args.run_time or int(locust_cfg.get("run_time_seconds", 45))
    spawn_rate = int(locust_cfg.get("spawn_rate", 100))

    token = requests.post(
        f"{config.gateway.base_url.rstrip('/')}/api/v1/auth/login",
        json={"email": config.gateway.email, "password": config.gateway.password},
        timeout=10,
    ).json()["access_token"]

    env = asyncio.run(_capture_environment(config))
    started_at = _utcnow()
    measurements: list[dict[str, Any]] = []
    notes: list[str] = []
    status = "completed"

    with tempfile.TemporaryDirectory(prefix="inferscale-locust-") as tmp:
        for level in levels:
            prefix = Path(tmp) / f"u{level}"
            stats_path = Path(tmp) / f"counters-u{level}.json"
            print(f"[locust] users={level} run_time={run_time}s", flush=True)
            sampler = Sampler(
                config.gateway.base_url, token, config.gateway.pid_file, interval=1.0
            )
            sampler.start()
            result = _run_locust(
                users=level,
                spawn_rate=min(spawn_rate, level),
                run_time_seconds=run_time,
                csv_prefix=prefix,
                stats_path=stats_path,
                config_path=Path(args.config),
                scenario=args.scenario,
                base_url=config.gateway.base_url,
                email=config.gateway.email,
                password=config.gateway.password,
            )
            sampler.stop.set()
            sampler.join(timeout=5)
            counters = {}
            if stats_path.is_file():
                try:
                    counters = json.loads(stats_path.read_text())
                except json.JSONDecodeError:
                    counters = {}
            stats_csv = Path(f"{prefix}_stats.csv")
            if not stats_csv.is_file():
                measurements.append(
                    skipped_level(
                        level,
                        f"locust did not produce statistics (exit {result['returncode']}): "
                        f"{result['stderr_tail'][-200:]}",
                    )
                )
                status = "partial"
                notes.append(f"level {level}: locust failed to run")
                continue
            measurement = _measurement_from_csv(
                stats_csv,
                concurrency=level,
                wall_seconds=result["wall_seconds"],
                counters=counters,
                sampler=sampler,
                run_time_seconds=run_time,
            )
            measurements.append(measurement)
            print(
                f"[locust] users={level} rps={measurement['rps']} "
                f"p95={measurement['e2e_p95_ms']} ttft_p95={measurement['ttft_p95_ms']} "
                f"errors={measurement['errors']}",
                flush=True,
            )
            if result["returncode"] not in (0, 1):
                notes.append(f"level {level}: locust exit code {result['returncode']}")
            time.sleep(3)

    finished_at = _utcnow()
    measured = [row for row in measurements if not row["skipped"]]
    run = {
        "external_id": args.run_id
        or f"{config.name}-{args.scenario}-locust-{started_at.strftime('%Y%m%dT%H%M%SZ')}",
        "label": args.label or f"{config.name} / {args.scenario} / Locust",
        "scenario": args.scenario,
        "harness": "locust",
        "status": status,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "config": {**config.to_dict(), "locust_run": {"levels": levels, "run_time_seconds": run_time}},
        "environment": env,
        "summary": {
            "levels_measured": len(measured),
            "levels_skipped": len(measurements) - len(measured),
            "requests": sum(row["requests"] for row in measurements),
            "successes": sum(row["successes"] for row in measurements),
            "errors": sum(row["errors"] for row in measurements),
            "peak_rps": max((row["rps"] or 0.0) for row in measured) if measured else None,
            "notes": notes,
            "engine": "locust",
            "engine_note": (
                "Locust and the gateway share one vCPU here, so Locust's arrival "
                "model is a cross-check on the Python harness, not a clean-room "
                "load generator."
            ),
        },
        "notes": "; ".join(notes) if notes else None,
        "measurements": measurements,
    }
    output = REPO_ROOT / config.output_dir / f"{run['external_id']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"wrote {output}", flush=True)
    if not args.no_ingest:
        asyncio.run(_ingest(config, {k: v for k, v in run.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
