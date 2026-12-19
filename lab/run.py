"""Command line entry point for the laboratory.

    python -m lab.run --experiment quantization
    python -m lab.run --experiment optimizations
    python -m lab.run --experiment all --publish

Each experiment writes its raw result to ``lab/results/<experiment>.json``. With
``--publish`` the same payload is posted to the gateway's ``/api/v1/lab``
endpoint, so the dashboard reads stored results instead of files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from lab import optimizations, quantization
from lab.config import ExperimentConfig, RESULTS_DIR, write_result

EXPERIMENTS = {
    "quantization": quantization.run,
    "optimizations": optimizations.run,
}


def _as_payloads(result: Any) -> list[dict[str, Any]]:
    return list(result) if isinstance(result, list) else [result]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab.run", description=__doc__)
    parser.add_argument(
        "--experiment",
        default="all",
        choices=[*EXPERIMENTS, "all"],
        help="which experiment to run",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="path to a JSON ExperimentConfig (defaults to the built-in protocol)",
    )
    parser.add_argument("--publish", action="store_true", help="post results to the gateway API")
    parser.add_argument("--gateway", default=None, help="gateway base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument("--email", default=None, help="account email for --publish")
    parser.add_argument("--password", default=None, help="account password for --publish")
    args = parser.parse_args(argv)

    config = ExperimentConfig.from_file(Path(args.config)) if args.config else ExperimentConfig()
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    exit_code = 0
    for name in names:
        print(f"[lab] running {name} ...", flush=True)
        started = time.time()
        for payload in _as_payloads(EXPERIMENTS[name](config)):
            path = write_result(payload["experiment"], payload)
            print(
                f"[lab] {payload['experiment']}: {payload['status']} "
                f"({len(payload['trials'])} trials) in {time.time() - started:.0f}s -> {path}",
                flush=True,
            )
            if args.publish:
                from lab.publish import publish

                result = publish(
                    payload,
                    gateway=args.gateway,
                    email=args.email,
                    password=args.password,
                )
                print(f"[lab] published {payload['experiment']}: {json.dumps(result)}", flush=True)
                if not result.get("ok"):
                    exit_code = 1
    print(f"[lab] results in {RESULTS_DIR}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
