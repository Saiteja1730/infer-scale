"""Paths, model specs and experiment configuration for the laboratory.

The lab is deliberately independent of the gateway process: it drives
``llama-server`` directly over its OpenAI-compatible API, which is the same
endpoint the gateway's ``llamacpp`` server mode talks to. That keeps the
measurement free of gateway overhead and lets the lab reach server features
(parallel slots, KV cache types, a draft model) that the gateway does not need
to expose for normal chat traffic.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
PROMPTS_DIR = LAB_DIR / "prompts"

#: Directory holding the llama.cpp binaries (llama-server, llama-perplexity,
#: llama-cli). Override with LAB_LLAMA_BIN when the build lives elsewhere.
LLAMA_BIN_DIR = Path(os.environ.get("LAB_LLAMA_BIN", str(REPO_ROOT / "llama.cpp"))).resolve()
MODELS_DIR = Path(os.environ.get("LAB_MODELS_DIR", str(REPO_ROOT / "models"))).resolve()


@dataclass(frozen=True)
class ModelSpec:
    """One GGUF file the lab can load.

    ``role`` separates the models that answer from the models that only draft
    for speculative decoding, so a report cannot confuse the two.
    """

    key: str
    filename: str
    quantization: str
    role: str = "target"
    label: str = ""
    family: str = "Qwen2.5"

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def size_bytes(self) -> int | None:
        return self.path.stat().st_size if self.exists else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "file": self.filename,
            "quantization": self.quantization,
            "role": self.role,
            "family": self.family,
            "size_bytes": self.size_bytes,
            "path": str(self.path),
        }


#: Q4, Q8 and F16 of the same checkpoint: the quantization comparison must vary
#: only precision, so the architecture and the weights behind it are identical.
QUANT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="q4_k_m",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        quantization="Q4_K_M",
        label="Qwen2.5-0.5B-Instruct Q4_K_M",
    ),
    ModelSpec(
        key="q8_0",
        filename="qwen2.5-0.5b-instruct-q8_0.gguf",
        quantization="Q8_0",
        label="Qwen2.5-0.5B-Instruct Q8_0",
    ),
    ModelSpec(
        key="fp16",
        filename="qwen2.5-0.5b-instruct-fp16.gguf",
        quantization="F16",
        label="Qwen2.5-0.5B-Instruct F16",
    ),
)

#: A larger target for speculative decoding, and the small model that drafts.
SPEC_TARGET = ModelSpec(
    key="q4_k_m_1_5b",
    filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
    quantization="Q4_K_M",
    label="Qwen2.5-1.5B-Instruct Q4_K_M",
    family="Qwen2.5",
)
SPEC_DRAFT = ModelSpec(
    key="q4_k_m_0_5b",
    filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
    quantization="Q4_K_M",
    label="Qwen2.5-0.5B-Instruct Q4_K_M (draft)",
    role="draft",
)

MODELS_BY_KEY: dict[str, ModelSpec] = {
    model.key: model for model in (*QUANT_MODELS, SPEC_TARGET, SPEC_DRAFT)
}


def model_for(key: str) -> ModelSpec:
    try:
        return MODELS_BY_KEY[key]
    except KeyError as exc:  # pragma: no cover - operator error
        raise SystemExit(
            f"Unknown model '{key}'. Known: {', '.join(sorted(MODELS_BY_KEY))}"
        ) from exc


def llama_binary(name: str) -> Path:
    """Path to a llama.cpp binary, with an actionable error when it is missing."""
    path = LLAMA_BIN_DIR / name
    if not path.is_file():
        raise SystemExit(
            f"llama.cpp binary not found: {path}\n"
            "Download a build and point LAB_LLAMA_BIN at its directory, e.g.\n"
            "  curl -L -o lc.tar.gz "
            "https://github.com/ggml-org/llama.cpp/releases/download/b13525/"
            "llama-b13525-bin-ubuntu-x64.tar.gz\n"
            "  tar xzf lc.tar.gz && LAB_LLAMA_BIN=$PWD/llama-b13525 python -m lab.run ..."
        )
    return path


def llama_env() -> dict[str, str]:
    """Environment for the binaries: their shared libraries sit next to them."""
    env = dict(os.environ)
    existing = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = (
        f"{LLAMA_BIN_DIR}:{existing}" if existing else str(LLAMA_BIN_DIR)
    )
    return env


@dataclass
class ExperimentConfig:
    """Timing knobs shared by every experiment.

    Kept in one place so the report can state the protocol: how many repeats,
    how many output tokens, which context size, and how many threads.
    """

    repeats: int = 2
    max_tokens: int = 64
    ctx: int = 1024
    threads: int = 1
    temperature: float = 0.0
    seed: int = 0
    request_timeout_seconds: float = 300.0
    # Measurement scope. Kept here so a stored result states exactly how many
    # prompts, tokens and corpus characters produced it.
    max_prompts: int = 8
    quality_max_tokens: int = 8
    quality_limit: int = 12
    ppl_chars: int = 4000
    only: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> "ExperimentConfig":
        raw = json.loads(path.read_text())
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, Any]:
        return {
            "repeats": self.repeats,
            "max_tokens": self.max_tokens,
            "ctx": self.ctx,
            "threads": self.threads,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_prompts": self.max_prompts,
            "quality_max_tokens": self.quality_max_tokens,
            "quality_limit": self.quality_limit,
            "ppl_chars": self.ppl_chars,
        }


def write_result(name: str, payload: dict[str, Any]) -> Path:
    """Store one experiment's raw result next to the code that produced it."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    return path
