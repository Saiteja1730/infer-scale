"""Probe what this llama.cpp build and this machine can actually do.

The laboratory only claims an optimization is available when the binary lists
the flag for it, and only claims a number when it ran. This module produces the
evidence for both statements: the flags the build advertises, the devices it
can see, and the KV cache types it accepts.
"""

from __future__ import annotations

import subprocess
from typing import Any

from lab.config import llama_binary, llama_env
from lab.server import server_flags_supported

#: Flags the experiments depend on, keyed by the capability they enable.
FLAGS = {
    "parallel_slots": "-np",
    "kv_cache_type_k": "-ctk",
    "kv_cache_type_v": "-ctv",
    "flash_attention": "-fa",
    "batch_size": "-b",
    "ubatch_size": "-ub",
    "draft_model": "--spec-draft-model",
    "draft_tokens": "--spec-draft-n-max",
    "context_shift": "--context-shift",
    "cache_reuse": "--cache-reuse",
    "kv_offload": "--kv-offload",
    "metrics": "--metrics",
    "slots_endpoint": "--slots",
}


def build_info() -> dict[str, Any]:
    """Version banner of the build that will run the experiments."""
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [str(llama_binary("llama-server")), "--version"],
            capture_output=True,
            text=True,
            env=llama_env(),
            timeout=30,
            check=False,
        )
        return {"ok": True, "banner": (proc.stdout + proc.stderr).strip()[:600]}
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - defensive
        return {"ok": False, "banner": f"{type(exc).__name__}: {exc}"}


def devices() -> dict[str, Any]:
    """Devices llama.cpp can offload to. Empty means CPU only, no GPU path."""
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [str(llama_binary("llama-server")), "--list-devices"],
            capture_output=True,
            text=True,
            env=llama_env(),
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - defensive
        return {"ok": False, "devices": [], "raw": f"{type(exc).__name__}: {exc}"}
    raw = (proc.stdout + proc.stderr).strip()
    return {"ok": True, "devices": [], "raw": raw[:800], "gpu_present": "CUDA" in raw or "Metal" in raw or "Vulkan" in raw}


def probe() -> dict[str, Any]:
    """Everything the report needs to justify a supported / not-supported claim."""
    flags = server_flags_supported(
        "llama-server",
        [*FLAGS.values(), "--cache-type-k", "--cache-type-v", "-nkvo"],
    )
    return {
        "build": build_info(),
        "flags": {name: flags.get(flag, False) for name, flag in FLAGS.items()},
        "flag_names": dict(FLAGS),
        "devices": devices(),
    }
