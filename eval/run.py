"""Run the quality evaluation end to end.

    python -m eval.run --configs q4_k_m,q8_0,fp16            # all items, all configs
    python -m eval.run --limit 6 --configs q4_k_m            # smoke test
    python -m eval.run --report-only                         # rebuild the report
    python -m eval.run --publish                             # also POST to the gateway

The run is resumable: answered items are stored under ``eval/results/partial``
as they arrive, so ``--fresh`` is the only way to start over.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval import harness
from eval.report import render_report


def _progress(config_key: str, row: dict) -> None:
    answer = (row.get("answer") or "").replace("\n", " ")[:70]
    print(
        f"[{config_key}] {row['item_id']} {row.get('latency_ms')} ms "
        f"{row.get('completion_tokens')} tok :: {answer}",
        flush=True,
    )


def build_embedder():
    """The embedding model the cache uses, for the similarity column only."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    except Exception as exc:  # noqa: BLE001 - similarity is optional
        print(f"semantic similarity disabled: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def publish(payload: dict, gateway: str, token: str | None) -> None:
    import httpx  # noqa: PLC0415

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=60.0) as client:
        response = client.post(
            f"{gateway.rstrip('/')}/api/v1/evaluation/runs", json=payload, headers=headers
        )
    if response.status_code == 409:
        print("already stored (409): this external_id exists", file=sys.stderr)
        return
    if response.status_code >= 400:
        raise SystemExit(f"publish failed: {response.status_code} {response.text[:400]}")
    body = response.json()
    print(f"stored as {body.get('id')} with {body.get('result_count')} results")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferScale quality evaluation")
    parser.add_argument("--configs", default="", help="comma separated: q4_k_m,q8_0,fp16")
    parser.add_argument("--limit", type=int, default=0, help="only the first N items")
    parser.add_argument("--categories", default="", help="comma separated category filter")
    parser.add_argument("--fresh", action="store_true", help="discard partial answers")
    parser.add_argument("--publish", action="store_true", help="POST the run to the gateway")
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--token", default=None, help="JWT or API key for --publish")
    parser.add_argument("--report-only", action="store_true", help="re-score stored answers")
    parser.add_argument("--no-similarity", action="store_true", help="skip MiniLM similarity")
    args = parser.parse_args(argv)

    items = harness.load_dataset()
    if args.categories:
        wanted = {part.strip() for part in args.categories.split(",") if part.strip()}
        items = [item for item in items if item["category"] in wanted]
    if args.limit:
        items = items[: args.limit]
    keys = [part.strip() for part in args.configs.split(",") if part.strip()]
    specs = harness.configs_by_key(keys)
    settings = harness.GenerationSettings()

    scored: list[dict[str, Any]] = []
    if not args.report_only:
        for spec in specs:
            payload = harness.run_config(
                spec, items, settings, on_item=_progress, fresh=args.fresh
            )
            if payload.get("status") == "unavailable":
                print(f"[{spec.key}] unavailable: {payload.get('status_reason')}", file=sys.stderr)
                continue
            print(
                f"[{spec.key}] answered {len(payload['items'])}/{len(items)} items, "
                f"peak RSS {payload.get('peak_rss_mb')} MB",
                flush=True,
            )
    else:
        for spec in specs:
            payload = harness.load_partial(spec.key)
            if payload.get("items"):
                payload.setdefault("model", spec.label)
                payload.setdefault("quantization", spec.quantization)
                payload.setdefault("model_size_bytes", spec.size_bytes)
                payload["status"] = "completed"

    embedder = None if args.no_similarity else build_embedder()
    for spec in specs:
        payload = harness.load_partial(spec.key)
        if not payload.get("items"):
            continue
        payload.setdefault("model", spec.label)
        payload.setdefault("quantization", spec.quantization)
        payload.setdefault("model_size_bytes", spec.size_bytes)
        scored.append(harness.score_config(payload, items, embedder=embedder))

    if not scored:
        print("nothing scored: no answers stored", file=sys.stderr)
        return 1

    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    external_id = f"quality-v1-{'-'.join(entry['config_key'] for entry in scored)}-{stamp}"
    payload = harness.build_run_payload(
        scored,
        items,
        settings,
        label=f"Quality v1 on {len(scored)} configuration(s)",
        external_id=external_id,
    )
    path = harness.write_results(f"quality-eval-{stamp}", payload)
    latest = harness.RESULTS_DIR / "quality_eval_latest.json"
    latest.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}")

    report_path = render_report(payload)
    print(f"wrote {report_path}")

    for line in payload["findings"]:
        print(f"- {line}")

    if args.publish:
        publish(payload, args.gateway, args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
