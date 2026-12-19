"""The two quality measurements that make a quantization comparison meaningful.

Perplexity is computed by llama.cpp's own ``llama-perplexity`` over a fixed
public-domain text with a fixed context and stride, so all three variants see
exactly the same tokens in the same order. Task accuracy is a fixed set of
prompts with one checkable answer each, decoded greedily.

Neither is a substitute for an evaluation suite; both are stable, cheap and
sensitive to precision loss, which is what a quantization comparison needs.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from lab.client import StreamResult, stream_chat
from lab.config import llama_binary, llama_env
from lab.prompts import QualityPrompt, corpus_path, corpus_slice, quality_prompts

def _corpus_file(chars: int | None) -> Path:
    """Write the exact corpus slice used for perplexity, so it can be re-checked."""
    if chars is None:
        return corpus_path()
    path = Path(tempfile.gettempdir()) / f"inferscale-ppl-{chars}.txt"
    path.write_text(corpus_slice(chars), encoding="utf-8")
    return path


_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")


@dataclass
class PerplexityResult:
    ok: bool
    ppl: float | None
    error: float | None
    chunks: int | None
    seconds: float | None
    error_message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ppl": None if self.ppl is None else round(self.ppl, 4),
            "ppl_stderr": None if self.error is None else round(self.error, 4),
            "chunks": self.chunks,
            "seconds": None if self.seconds is None else round(self.seconds, 1),
            "error": self.error_message,
        }


def perplexity(
    model_path: str,
    *,
    ctx: int = 512,
    threads: int = 1,
    corpus_chars: int | None = None,
    timeout: float = 300.0,
) -> PerplexityResult:
    """Run llama-perplexity on the fixed corpus and parse its final estimate."""
    argv = [
        str(llama_binary("llama-perplexity")),
        "-m",
        model_path,
        "-f",
        str(_corpus_file(corpus_chars)),
        "-c",
        str(ctx),
        "-t",
        str(threads),
        "--no-warmup",
    ]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            argv,
            capture_output=True,
            text=True,
            env=llama_env(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return PerplexityResult(False, None, None, None, None, "llama-perplexity timed out")
    output = proc.stdout + proc.stderr
    match = _PPL_RE.search(output)
    if match is None:
        tail = " | ".join(output.splitlines()[-8:])
        return PerplexityResult(False, None, None, None, None, f"no PPL line (exit {proc.returncode}): {tail}")
    chunk_match = re.search(r"(\d+)\s+chunks", output)
    time_match = re.search(r"total time\s*=\s*([0-9.]+)\s*ms", output)
    return PerplexityResult(
        ok=True,
        ppl=float(match.group(1)),
        error=float(match.group(2)),
        chunks=int(chunk_match.group(1)) if chunk_match else None,
        seconds=float(time_match.group(1)) / 1000 if time_match else None,
    )


def normalise(text: str) -> str:
    """Lower-case, punctuation to spaces, collapse whitespace."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(cleaned.split())


def score_answer(expected: str, completion: str) -> bool:
    """Containment on normalized text: short factual answers, no fuzzy matching."""
    return normalise(expected) in normalise(completion)


def run_quality_set(
    base_url: str,
    prompts: list[QualityPrompt] | None = None,
    *,
    max_tokens: int = 24,
    limit: int | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Send every quality prompt once, greedily, and count the correct answers."""
    items = prompts or quality_prompts()
    if limit:
        items = items[:limit]
    correct = 0
    rows: list[dict[str, Any]] = []
    for item in items:
        result: StreamResult = stream_chat(
            base_url,
            [{"role": "user", "content": item.prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=0,
            cache_prompt=False,
            timeout=timeout,
        )
        hit = result.ok and score_answer(item.expected, result.text)
        correct += 1 if hit else 0
        rows.append(
            {
                "id": item.id,
                "expected": item.expected,
                "completion": result.text.strip()[:160],
                "correct": hit,
                "error": result.error,
            }
        )
    total = len(items)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4) if total else None,
        "answers": rows,
    }
