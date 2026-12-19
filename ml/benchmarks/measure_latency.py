"""Measure real generation latency on this machine.

Every row in `ml/benchmarks/data/latency_measurements.csv` was produced here:
the local GGUF model, executed on CPU by llama.cpp, timed with a wall clock.
Nothing in this file is estimated, simulated or copied from a datasheet.

The grid varies the things a latency model can know before a request runs:
prompt length, output budget, concurrency, and later cache status. Concurrency
is real: each in-flight request gets its own llama.cpp context, and they run at
the same time on the same cores, so the slowdown it measures is the slowdown a
queue of requests actually causes.

The run is resumable: it appends to the CSV and skips combinations already
measured, so it can be run in short slices.

Usage (from the repository root):

    python ml/benchmarks/measure_latency.py --max-seconds 100
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_PATH = DATA_DIR / "latency_measurements.csv"

FIELDS = [
    "run_id",
    "measured_at",
    "model",
    "quantization",
    "provider",
    "prompt_class",
    "input_tokens",
    "output_tokens",
    "max_tokens",
    "concurrency",
    "queue_length",
    "cache_status",
    "ttft_ms",
    "total_ms",
    "tokens_per_second",
    "threads_per_instance",
    "cpu_count",
    "host",
    "repeat",
    "note",
]

PROMPT_CLASSES = {"short": 40, "medium": 160, "long": 480}
OUTPUT_BUDGETS = [32, 64, 128]
CONCURRENCY_LEVELS = [1, 2, 3]

FILLER = (
    "The gateway records every request it serves and reports the measured token counts "
    "back to the caller. A provider that cannot report usage is marked as estimated. "
    "Latency is wall clock time from the first byte sent to the last token received. "
    "Queues are bounded and requests expire rather than waiting forever. "
)


OUTPUT_INSTRUCTIONS = {
    32: "Answer in exactly one short sentence.",
    64: "Answer in two or three sentences.",
    128: (
        "Answer in a detailed paragraph of at least 100 words, with one concrete "
        "example and a closing recommendation."
    ),
}


def build_prompt(llm, target_tokens: int, seed: int, max_tokens: int) -> str:
    """Grow a prompt until its tokenizer count reaches the target length.

    The closing instruction asks for an answer sized to the output budget, so
    output length varies across the grid instead of every run stopping at the
    same early EOS.
    """
    opener = (
        f"Context note {seed}: the following describes a system under load. "
        "Read it and answer the question at the end.\n\n"
    )
    body = opener
    while len(llm.tokenize(body.encode("utf-8"))) < target_tokens:
        body += FILLER
    body += (
        f"\n\nQuestion {seed}: explain how this system behaves under load and what "
        f"an operator should watch. {OUTPUT_INSTRUCTIONS[max_tokens]}"
    )
    return body


def existing_keys() -> set[str]:
    if not CSV_PATH.exists():
        return set()
    keys: set[str] = set()
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            keys.add(
                f"{row['prompt_class']}|{row['max_tokens']}|{row['concurrency']}|{row['repeat']}"
            )
    return keys


def append_rows(rows: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=str(ROOT / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    parser.add_argument("--max-seconds", type=float, default=100.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument(
        "--classes", default="short,medium,long",
        help="comma-separated prompt classes to measure",
    )
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--budgets", default="32,64,128")
    args = parser.parse_args()

    import llama_cpp  # noqa: PLC0415

    if not Path(args.model_path).exists():
        raise SystemExit(f"model not found: {args.model_path}")

    model_id = Path(args.model_path).stem
    host = platform.node() or "unknown"
    cpu_count = os.cpu_count() or 1
    started = time.monotonic()
    done = existing_keys()

    # One context per concurrency slot, created on demand and reused.
    instances: dict[int, object] = {}
    lock = threading.Lock()

    def instance(slot: int):
        with lock:
            if slot not in instances:
                instances[slot] = llama_cpp.Llama(
                    model_path=args.model_path,
                    n_ctx=args.context,
                    n_threads=args.threads,
                    verbose=False,
                )
            return instances[slot]

    first = instance(0)
    prompts = {
        (name, budget): build_prompt(first, tokens, seed=index + 1, max_tokens=budget)
        for index, (name, tokens) in enumerate(PROMPT_CLASSES.items())
        for budget in OUTPUT_BUDGETS
    }
    prompt_token_counts = {
        key: len(first.tokenize(text.encode("utf-8"))) for key, text in prompts.items()
    }
    print(f"prompt token counts: {prompt_token_counts}")

    wanted_classes = [name for name in args.classes.split(",") if name in PROMPT_CLASSES]
    wanted_budgets = [int(value) for value in args.budgets.split(",") if int(value) in OUTPUT_BUDGETS]
    wanted_concurrency = [c for c in CONCURRENCY_LEVELS if c <= args.max_concurrency]
    combos = list(
        itertools.product(
            wanted_classes, wanted_budgets, wanted_concurrency, range(args.repeats)
        )
    )
    pending = [
        combo
        for combo in combos
        if f"{combo[0]}|{combo[1]}|{combo[2]}|{combo[3]}" not in done
    ]
    print(f"{len(pending)} of {len(combos)} combinations pending")

    for prompt_class, max_tokens, concurrency, repeat in pending:
        if time.monotonic() - started > args.max_seconds:
            print("time budget reached; stopping cleanly")
            break
        prompt = prompts[(prompt_class, max_tokens)]
        results: list[dict] = []
        barrier = threading.Barrier(concurrency + 1)

        def worker(slot: int) -> None:
            llm = instance(slot)
            messages = [{"role": "user", "content": prompt}]
            barrier.wait()
            begin = time.perf_counter()
            first_token = None
            pieces: list[str] = []
            try:
                for chunk in llm.create_chat_completion(
                    messages=messages,
                    stream=True,
                    temperature=0.0,
                    max_tokens=max_tokens,
                ):
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    text = delta.get("content") or ""
                    if text and first_token is None:
                        first_token = time.perf_counter()
                    if text:
                        pieces.append(text)
                total = time.perf_counter() - begin
                generated = "".join(pieces)
                try:
                    completion_tokens = len(llm.tokenize(generated.encode("utf-8")))
                except Exception:  # noqa: BLE001
                    completion_tokens = max(1, len(generated.split()))
                results.append(
                    {
                        "ttft_ms": round(((first_token or begin + total) - begin) * 1000, 2),
                        "total_ms": round(total * 1000, 2),
                        "completion_tokens": completion_tokens,
                        "error": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                results.append({"error": f"{type(exc).__name__}: {exc}"})

        threads = [threading.Thread(target=worker, args=(slot,)) for slot in range(concurrency)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()

        rows = []
        for result in results:
            if result.get("error"):
                print(f"  error: {result['error']}")
                continue
            rows.append(
                {
                    "run_id": f"{prompt_class}-{max_tokens}-c{concurrency}-r{repeat}",
                    "measured_at": datetime.now(tz=timezone.utc).isoformat(),
                    "model": model_id,
                    "quantization": "Q4_K_M",
                    "provider": "llamacpp-inprocess",
                    "prompt_class": prompt_class,
                    "input_tokens": prompt_token_counts[(prompt_class, max_tokens)],
                    "output_tokens": result["completion_tokens"],
                    "max_tokens": max_tokens,
                    "concurrency": concurrency,
                    "queue_length": 0,
                    "cache_status": "miss",
                    "ttft_ms": result["ttft_ms"],
                    "total_ms": result["total_ms"],
                    "tokens_per_second": round(
                        result["completion_tokens"] / max(result["total_ms"] / 1000.0, 1e-6), 2
                    ),
                    "threads_per_instance": args.threads,
                    "cpu_count": cpu_count,
                    "host": host,
                    "repeat": repeat,
                    "note": "measured on CPU with llama.cpp, one context per concurrent request",
                }
            )
        append_rows(rows)
        print(
            f"{prompt_class:6s} max_tokens={max_tokens:3d} concurrency={concurrency} "
            f"repeat={repeat} -> "
            + ", ".join(f"{row['total_ms']:.0f} ms/{row['output_tokens']} tok" for row in rows)
        )

    total_rows = sum(1 for _ in CSV_PATH.open()) - 1 if CSV_PATH.exists() else 0
    print(json.dumps({"csv": str(CSV_PATH), "rows": total_rows}))


if __name__ == "__main__":
    main()
