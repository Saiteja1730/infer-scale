"""Fixed prompt sets used by every experiment.

The measurement prompts and the quality prompts are files, not literals, so the
exact prompts that produced a stored result travel with the repository. The
perplexity corpus is a fixed slice of a public-domain book, identical for every
quantization variant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lab.config import PROMPTS_DIR


@dataclass(frozen=True)
class MeasurementPrompt:
    id: str
    category: str
    prompt: str

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]


@dataclass(frozen=True)
class QualityPrompt:
    id: str
    prompt: str
    expected: str


def _load(name: str) -> dict:
    return json.loads((PROMPTS_DIR / name).read_text())


def measurement_prompts() -> list[MeasurementPrompt]:
    raw = _load("measurement.json")
    return [MeasurementPrompt(**item) for item in raw["prompts"]]


def quality_prompts() -> list[QualityPrompt]:
    raw = _load("quality.json")
    return [QualityPrompt(**item) for item in raw["prompts"]]


def corpus_path() -> Path:
    return PROMPTS_DIR / "corpus.txt"


def corpus_slice(chars: int | None = None) -> str:
    """A fixed-length slice of the corpus, identical for every variant."""
    text = corpus_path().read_text(encoding="utf-8")
    return text if chars is None else text[:chars]


def long_prefix(chars: int = 2600) -> str:
    """A shared prefix for the prompt-cache experiment.

    It is the perplexity corpus truncated to a fixed length, so the prefix is
    real prose rather than repeated filler that a tokenizer might compress into
    something unrepresentative.
    """
    text = corpus_path().read_text(encoding="utf-8")
    return text[:chars].strip()
