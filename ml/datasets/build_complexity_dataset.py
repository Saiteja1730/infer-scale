"""Build the query-complexity dataset from public, human-written prompt corpora.

Why several sources: one chat corpus is all short questions, and a router that
only ever sees short questions has nothing to learn about harder work. The mix
below covers the shapes a gateway actually receives - chat turns, task
instructions, summarisation over a document, maths word problems, and code
problems with explicit requirements.

Every prompt is human-written and comes from a public dataset named in the card
this script writes. **Every label is synthetic**, produced by
`ml/datasets/complexity_rubric.py`. These are not production requests from this
gateway and they are not human annotations.

Usage (from the repository root):

    python ml/datasets/build_complexity_dataset.py

Outputs:
    ml/datasets/data/{train,validation,test}.jsonl
    ml/datasets/data/dataset_card.md
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.tokens import estimate_tokens  # noqa: E402
from app.routing.features import extract_features  # noqa: E402
from ml.datasets.complexity_rubric import score_query  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
DATA_DIR = HERE / "data"
AUTHORED_FILE = HERE / "authored_prompts.jsonl"

MIN_CHARS = 20
MAX_CHARS = 2000
MIN_WORDS = 4
MAX_CONTEXT_CHARS = 1500

SOURCES: dict[str, dict] = {
    "oasst1": {
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_all.trees.jsonl.gz",
        "file": "oasst1_trees.jsonl.gz",
        "kind": "oasst1",
        "license": "CC-BY-4.0",
        "quota": 800,
        "description": "human-written chat prompts (root messages, English)",
    },
    "dolly": {
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
        "file": "databricks-dolly-15k.jsonl",
        "kind": "dolly",
        "license": "CC-BY-SA-3.0",
        "quota": 500,
        "description": "human-written task instructions across eight categories, some with a supplied document",
    },
    "gsm8k": {
        "url": "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
        "file": "gsm8k_train.parquet",
        "kind": "parquet_column",
        "column": "question",
        "license": "MIT",
        "quota": 200,
        "description": "grade-school maths word problems",
    },
    "mbpp": {
        "url": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/sanitized/test-00000-of-00001.parquet",
        "file": "mbpp_sanitized.parquet",
        "kind": "parquet_column",
        "column": "prompt",
        "license": "CC-BY-4.0",
        "quota": 160,
        "description": "short Python programming problems",
    },
    "humaneval": {
        "url": "https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet",
        "file": "openai_humaneval.parquet",
        "kind": "parquet_column",
        "column": "prompt",
        "license": "MIT",
        "quota": 160,
        "description": "Python function-completion problems with docstrings",
    },
}

_WS_RE = re.compile(r"\s+")


def download_if_needed(name: str, spec: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / spec["file"]
    if target.exists() and target.stat().st_size > 10_000:
        return target
    print(f"downloading {name}: {spec['url']}")
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(spec["url"], timeout=180) as response, tmp.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    tmp.rename(target)
    return target


def load_oasst1(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = row.get("prompt") or {}
            if prompt.get("role") != "prompter" or prompt.get("lang") != "en":
                continue
            text = (prompt.get("text") or "").strip()
            if text:
                yield text


def load_dolly(path: Path):
    with path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            instruction = (row.get("instruction") or "").strip()
            context = (row.get("context") or "").strip()
            if not instruction:
                continue
            if context:
                yield f"{instruction}\n\nContext:\n{context[:MAX_CONTEXT_CHARS]}"
            else:
                yield instruction


def load_parquet_column(path: Path, column: str):
    import pyarrow.parquet as pq  # noqa: PLC0415 - only needed for these sources

    table = pq.read_table(path, columns=[column])
    for value in table.column(column).to_pylist():
        if isinstance(value, str) and value.strip():
            yield value.strip()


LOADERS = {
    "oasst1": lambda path, spec: load_oasst1(path),
    "dolly": lambda path, spec: load_dolly(path),
    "parquet_column": lambda path, spec: load_parquet_column(path, spec["column"]),
}


def normalise(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def usable(text: str) -> bool:
    if not (MIN_CHARS <= len(text) <= MAX_CHARS):
        return False
    if len(text.split()) < MIN_WORDS:
        return False
    # Skip prompts that are mostly a code blob or a URL.
    if text.count("http") > 2:
        return False
    return True


def collect(rng: random.Random) -> tuple[list[dict], dict[str, int]]:
    seen: set[str] = set()
    rows: list[dict] = []
    available: dict[str, int] = {}
    for name, spec in SOURCES.items():
        path = download_if_needed(name, spec)
        pool = [text for text in LOADERS[spec["kind"]](path, spec) if usable(text)]
        available[name] = len(pool)
        rng.shuffle(pool)
        taken = 0
        for text in pool:
            if taken >= spec["quota"]:
                break
            key = normalise(text)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "text": text,
                    "prompt_source": name,
                    "prompt_license": spec["license"],
                }
            )
            taken += 1
        print(f"{name}: {len(pool)} usable, took {taken}")

    if AUTHORED_FILE.exists():
        authored = [
            json.loads(line)
            for line in AUTHORED_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        taken = 0
        for item in authored:
            text = item["text"].strip()
            if not usable(text):
                continue
            key = normalise(text)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "text": text,
                    "prompt_source": "authored",
                    "prompt_license": "project-original",
                }
            )
            taken += 1
        available["authored"] = len(authored)
        print(f"authored: took {taken}")

    rng.shuffle(rows)
    return rows, available


def label_rows(rows: list[dict]) -> list[dict]:
    labelled = []
    for index, row in enumerate(rows):
        text = row["text"]
        tokens = estimate_tokens(text)
        features = extract_features(text, prompt_tokens=tokens)
        result = score_query(features, text)
        labelled.append(
            {
                "id": f"q{index:05d}",
                "text": text,
                "label": result.label,
                "label_score": round(result.score, 4),
                "label_components": {k: round(v, 4) for k, v in result.components.items()},
                "task_type": features.task_type,
                "prompt_tokens": tokens,
                "label_source": "rubric:v1",
                "prompt_source": row["prompt_source"],
                "prompt_license": row["prompt_license"],
            }
        )
    return labelled


def split_rows(rows: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    by_label: dict[str, list[dict]] = {"simple": [], "moderate": [], "complex": []}
    for row in rows:
        by_label[row["label"]].append(row)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for bucket in by_label.values():
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        splits["train"].extend(bucket[:n_train])
        splits["validation"].extend(bucket[n_train : n_train + n_val])
        splits["test"].extend(bucket[n_train + n_val :])
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def write_card(rows: list[dict], splits: dict[str, list[dict]], available: dict[str, int], seed: int) -> None:
    counts = {name: Counter(row["label"] for row in split) for name, split in splits.items()}
    by_source = Counter(row["prompt_source"] for row in rows)
    lines = [
        "# Query complexity dataset",
        "",
        "**Prompts are real and human-written.** They come from these public datasets,",
        "sampled and de-duplicated on normalised text:",
        "",
        "| source | license | what it is | taken |",
        "| --- | --- | --- | --- |",
    ]
    for name, spec in SOURCES.items():
        lines.append(
            f"| {name} | {spec['license']} | {spec['description']} | {by_source.get(name, 0)} |"
        )
    lines.append(
        f"| authored | project-original | prompts written for this project to cover hard, multi-part work | {by_source.get('authored', 0)} |"
    )
    lines += [
        "",
        "**Labels are synthetic.** Every label comes from",
        "`ml/datasets/complexity_rubric.py` (`label_source: rubric:v1`). They are not",
        "human annotations and they are not production traffic from this gateway. A",
        "classifier trained on them learns to reproduce that rubric; the independent",
        "check is `ml/datasets/data/hand_labelled_eval.jsonl`, whose labels were",
        "assigned by hand without using the rubric.",
        "",
        f"Sampled with seed {seed}.",
        "",
        "| split | simple | moderate | complex | total |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in ("train", "validation", "test"):
        c = counts[name]
        lines.append(
            f"| {name} | {c.get('simple', 0)} | {c.get('moderate', 0)} | {c.get('complex', 0)} | {sum(c.values())} |"
        )
    lines += [
        "",
        "Rubric weights and thresholds are documented in `ml/datasets/complexity_rubric.py`.",
        "",
    ]
    (DATA_DIR / "dataset_card.md").write_text("\n".join(lines), encoding="utf-8")


def build(seed: int) -> dict:
    rng = random.Random(seed)
    rows, available = collect(rng)
    labelled = label_rows(rows)
    splits = split_rows(labelled, rng)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        out = DATA_DIR / f"{name}.jsonl"
        with out.open("w", encoding="utf-8") as handle:
            for row in split:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out} ({len(split)} rows)")
    write_card(labelled, splits, available, seed)
    counts = {name: dict(Counter(row["label"] for row in split)) for name, split in splits.items()}
    print("class distribution:", counts)
    return {"rows": len(labelled), "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    build(args.seed)


if __name__ == "__main__":
    main()
