"""Capture the configuration a run was measured under.

A latency number without its hardware, model, quantization and scheduler
settings cannot be compared to anything, so every run stores this alongside its
measurements. Values come from the machine itself and from the gateway's own
configuration endpoints; nothing is filled in from memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGES = [
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "redis",
    "qdrant-client",
    "sentence-transformers",
    "torch",
    "llama-cpp-python",
    "httpx",
    "locust",
]


def _read(path: str, default: str = "") -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def _meminfo() -> dict[str, float]:
    values: dict[str, float] = {}
    for line in _read("/proc/meminfo").splitlines():
        key, _, rest = line.partition(":")
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            values[key] = round(float(parts[0]) / 1024.0, 1)  # kB -> MB
        except ValueError:
            continue
    return values


def _cpu() -> dict[str, Any]:
    model = ""
    mhz = None
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        elif line.startswith("cpu MHz") and mhz is None:
            try:
                mhz = round(float(line.split(":", 1)[1].strip()), 1)
            except ValueError:
                pass
    return {
        "model": model or platform.processor() or "unknown",
        "logical_cores": os.cpu_count() or 1,
        "cpu_mhz_at_capture": mhz,
        "architecture": platform.machine(),
    }


def _package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _model_fingerprint(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    file = Path(path)
    if not file.is_file():
        return {"path": path, "exists": False}
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(file),
        "exists": True,
        "bytes": file.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _service_versions() -> dict[str, str | None]:
    """Versions of the cache backends, read from the services themselves."""
    import socket
    import urllib.parse
    import urllib.request

    versions: dict[str, str | None] = {"qdrant": None, "redis": None}
    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    try:
        with urllib.request.urlopen(qdrant_url.rstrip("/") + "/", timeout=3) as response:
            versions["qdrant"] = json.loads(response.read().decode()).get("version")
    except Exception:  # noqa: BLE001 - unknown is recorded as unknown
        pass
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    try:
        parsed = urllib.parse.urlparse(redis_url)
        with socket.create_connection((parsed.hostname or "localhost", parsed.port or 6379), timeout=3) as sock:
            sock.sendall(b"INFO server\r\n")
            payload = sock.recv(8192).decode(errors="ignore")
        for line in payload.splitlines():
            if line.startswith("redis_version:"):
                versions["redis"] = line.split(":", 1)[1].strip()
                break
    except Exception:  # noqa: BLE001
        pass
    return versions


def _quantization(model_id: str) -> str | None:
    lowered = model_id.lower()
    for marker in ("q4_k_m", "q4_k_s", "q5_k_m", "q8_0", "q4_0", "q5_0", "f16", "fp16"):
        if marker in lowered:
            return marker.upper()
    return None


async def capture(
    client,
    *,
    repo_root: Path,
    model_path: str | None,
    harness: str,
) -> dict[str, Any]:
    """Hardware, software, model and gateway settings for one run."""
    meminfo = _meminfo()
    ready = {}
    scheduler = {}
    cache_config = {}
    providers = []
    try:
        ready = await client.ready()
    except Exception as exc:  # noqa: BLE001 - a missing snapshot must not lose a run
        ready = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        scheduler = await client.scheduler_snapshot()
    except Exception:  # noqa: BLE001
        scheduler = {}
    try:
        cache_config = await client.cache_config()
    except Exception:  # noqa: BLE001
        cache_config = {}
    try:
        providers = await client.providers()
    except Exception:  # noqa: BLE001
        providers = []

    provider_entries = []
    for item in providers if isinstance(providers, list) else []:
        provider_entries.append(
            {
                "provider": item.get("name") or item.get("provider"),
                "label": item.get("label"),
                "status": item.get("status"),
                "simulated": item.get("simulated"),
                "models": [model.get("id") for model in item.get("models", []) if isinstance(model, dict)],
            }
        )

    model_id = None
    for entry in provider_entries:
        if entry["models"]:
            model_id = entry["models"][0]
            break

    return {
        "harness": harness,
        "captured_at": __import__("datetime").datetime.now(
            tz=__import__("datetime").timezone.utc
        ).isoformat(),
        "hardware": {
            "cpu": _cpu(),
            "memory_total_mb": meminfo.get("MemTotal"),
            "memory_available_mb_at_capture": meminfo.get("MemAvailable"),
            "gpu": None,
            "gpu_note": "no GPU on this machine; every number here is CPU",
            "kernel": platform.release(),
            "platform": platform.platform(),
        },
        "software": {
            "python": sys.version.split()[0],
            "packages": _package_versions(),
            "git_commit": _git_commit(repo_root),
        },
        "services": _service_versions(),
        "model": {
            "id": model_id,
            "provider": next((e["provider"] for e in provider_entries if e["models"]), None),
            "quantization": _quantization(model_id or ""),
            "file": _model_fingerprint(model_path),
        },
        "gateway": {
            "ready": ready,
            "providers": provider_entries,
            "scheduler": {
                "enabled": scheduler.get("enabled"),
                "limits": scheduler.get("limits"),
            },
            "cache": cache_config,
        },
    }
