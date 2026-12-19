"""Render stored run JSON as Markdown tables for the docs.

Usage:

    python -m benchmarks.summarize benchmarks/results/<run>.json [--title "..."]

Every value printed comes from the run file; nothing is recomputed except the
error rate, which is a ratio of two stored counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def measurements_table(run: dict[str, Any]) -> str:
    header = (
        "| Concurrency | Requests | Errors | RPS | tok/s | TTFT p50 | TTFT p95 | TPOT p50 "
        "| e2e p50 | e2e p95 | e2e p99 | Queue p95 | Active max | Hit rate | RSS peak |"
    )
    rule = "|" + "---|" * 15
    lines = [header, rule]
    for row in run["measurements"]:
        if row.get("skipped"):
            lines.append(
                f"| {row['concurrency']} | skipped | — | — | — | — | — | — | — | — | — | — | — | — | "
                f"{row.get('skip_reason') or ''} |"
            )
            continue
        error_rate = row["errors"] / row["requests"] if row["requests"] else 0
        lines.append(
            "| {c} | {req} | {err} ({er:.0%}) | {rps} | {tps} | {ttft50} | {ttft95} | {tpot} "
            "| {p50} | {p95} | {p99} | {queue} | {active}/{submitted} | {hit} | {rss} |".format(
                c=row["concurrency"],
                req=row["requests"],
                err=row["errors"],
                er=error_rate,
                rps=_fmt(row["rps"], 2),
                tps=_fmt(row["tokens_per_second"], 1),
                ttft50=_ms(row["ttft_p50_ms"]),
                ttft95=_ms(row["ttft_p95_ms"]),
                tpot=_ms(row["tpot_p50_ms"]),
                p50=_ms(row["e2e_p50_ms"]),
                p95=_ms(row["e2e_p95_ms"]),
                p99=_ms(row["e2e_p99_ms"]),
                queue=_ms(row["queue_wait_p95_ms"]),
                active=row["active_max"],
                submitted=row["submitted_max"],
                hit="—" if row["hit_rate"] is None else f"{row['hit_rate']:.0%}",
                rss="—" if row["memory_rss_peak_mb"] is None else f"{row['memory_rss_peak_mb']:.0f} MB",
            )
        )
    return "\n".join(lines)


def _ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 1000:
        return f"{value:.0f} ms"
    return f"{value / 1000:.2f} s"


def environment_block(run: dict[str, Any]) -> str:
    env = run.get("environment", {})
    hardware = env.get("hardware", {})
    model = env.get("model", {})
    software = env.get("software", {})
    gateway = env.get("gateway", {})
    limits = (gateway.get("scheduler") or {}).get("limits") or {}
    return "\n".join(
        [
            f"- CPU: {hardware.get('cpu', {}).get('model')} "
            f"({hardware.get('cpu', {}).get('logical_cores')} logical core(s))",
            f"- Memory: {hardware.get('memory_total_mb')} MB total",
            f"- GPU: {hardware.get('gpu') or 'none'}",
            f"- Model: {model.get('id')} ({model.get('quantization')}), provider {model.get('provider')}",
            f"- Model file: {(model.get('file') or {}).get('bytes')} bytes, "
            f"sha256 {(model.get('file') or {}).get('sha256', '')[:16]}…",
            f"- Python {software.get('python')}, llama-cpp-python "
            f"{(software.get('packages') or {}).get('llama-cpp-python')}, "
            f"FastAPI {(software.get('packages') or {}).get('fastapi')}",
            f"- Scheduler limits: {json.dumps(limits)}",
            f"- Git commit: {software.get('git_commit')}",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()
    for path in args.paths:
        run = json.loads(Path(path).read_text())
        print(f"### {args.title or run['label']}\n")
        print(f"Run `{run['external_id']}`, scenario `{run['scenario']}`, harness `{run['harness']}`, "
              f"status `{run['status']}`.\n")
        print(environment_block(run) + "\n")
        print(measurements_table(run) + "\n")
        if run.get("notes"):
            print(f"Notes: {run['notes']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
