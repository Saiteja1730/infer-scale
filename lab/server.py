"""Start, sample and stop a ``llama-server`` for one experiment variant.

Every variant gets a fresh process on a fresh port: KV cache types, slot counts
and draft models are start-up flags, and reusing a process would carry state
(a warm prompt cache, an allocated KV buffer) from one variant into the next.
"""

from __future__ import annotations

import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from lab.config import REPO_ROOT, llama_binary, llama_env


class ServerStartError(RuntimeError):
    """The server did not become healthy. The log tail carries the reason."""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_rss_mb(pid: int) -> float | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


@dataclass
class ServerSpec:
    """One server configuration: the model plus the flags that define a variant."""

    model_path: str
    label: str
    ctx: int = 1024
    threads: int = 1
    parallel: int = 1
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    flash_attn: str | None = None
    batch: int | None = None
    ubatch: int | None = None
    draft_model: str | None = None
    draft_max: int | None = None
    spec_type: str | None = None
    context_shift: bool | None = None
    cache_reuse: int | None = None
    no_warmup: bool = True
    extra: list[str] = field(default_factory=list)

    def argv(self, port: int) -> list[str]:
        argv = [
            str(llama_binary("llama-server")),
            "-m",
            self.model_path,
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "-c",
            str(self.ctx),
            "-t",
            str(self.threads),
            "-np",
            str(self.parallel),
            "--metrics",
        ]
        if self.cache_type_k:
            argv += ["-ctk", self.cache_type_k]
        if self.cache_type_v:
            argv += ["-ctv", self.cache_type_v]
        if self.flash_attn:
            argv += ["-fa", self.flash_attn]
        if self.batch:
            argv += ["-b", str(self.batch)]
        if self.ubatch:
            argv += ["-ub", str(self.ubatch)]
        if self.draft_model:
            argv += ["-md", self.draft_model]
        if self.draft_max:
            argv += ["--spec-draft-n-max", str(self.draft_max)]
        if self.spec_type:
            argv += ["--spec-type", self.spec_type]
        if self.context_shift is not None:
            argv += ["--context-shift"] if self.context_shift else ["--no-context-shift"]
        if self.cache_reuse is not None:
            argv += ["--cache-reuse", str(self.cache_reuse)]
        if self.no_warmup:
            argv.append("--no-warmup")
        argv += self.extra
        return argv

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model_path": str(Path(self.model_path).name),
            "ctx": self.ctx,
            "threads": self.threads,
            "parallel": self.parallel,
            "cache_type_k": self.cache_type_k,
            "cache_type_v": self.cache_type_v,
            "flash_attn": self.flash_attn,
            "batch": self.batch,
            "ubatch": self.ubatch,
            "draft_model": Path(self.draft_model).name if self.draft_model else None,
            "draft_max": self.draft_max,
            "spec_type": self.spec_type,
            "context_shift": self.context_shift,
            "cache_reuse": self.cache_reuse,
            "extra": list(self.extra),
        }


class LlamaServer:
    """A running llama-server, with its memory and its log.

    Memory is sampled from ``/proc/<pid>/status`` on a background thread, so the
    reported figure is the process's own resident set, not the machine's.
    """

    def __init__(self, spec: ServerSpec, *, log_dir: Path | None = None, start_timeout: float = 180.0):
        self.spec = spec
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._log_dir = log_dir or Path("/tmp")
        self._start_timeout = start_timeout
        self._process: subprocess.Popen[bytes] | None = None
        self._log_path: Path | None = None
        self._log_handle = None
        self._samples: list[float] = []
        self._sampler: threading.Thread | None = None
        self._stop = threading.Event()
        self.start_seconds: float | None = None
        self.rss_idle_mb: float | None = None
        self.rss_peak_mb: float | None = None

    # --- lifecycle -----------------------------------------------------
    def __enter__(self) -> "LlamaServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> "LlamaServer":
        slug = "".join(ch if ch.isalnum() else "-" for ch in self.spec.label)[:40]
        self._log_path = self._log_dir / f"llama-server-{slug}-{self.port}.log"
        self._log_handle = self._log_path.open("wb")
        started = time.perf_counter()
        self._process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            self.spec.argv(self.port),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            env=llama_env(),
        )
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()
        self._wait_ready()
        self.start_seconds = round(time.perf_counter() - started, 3)
        self.rss_idle_mb = round(_read_rss_mb(self._process.pid) or 0.0, 1)
        return self

    def _wait_ready(self) -> None:
        deadline = time.time() + self._start_timeout
        while time.time() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ServerStartError(
                    f"llama-server exited with code {self._process.returncode}: {self.log_tail()}"
                )
            try:
                response = httpx.get(f"{self.base_url}/health", timeout=2.0)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise ServerStartError(
            f"llama-server did not become healthy within {self._start_timeout:.0f}s: {self.log_tail()}"
        )

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            if self._process is not None:
                rss = _read_rss_mb(self._process.pid)
                if rss is not None:
                    self._samples.append(rss)
            self._stop.wait(0.1)

    def stop(self) -> None:
        self._stop.set()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:  # pragma: no cover - defensive
                self._process.kill()
                self._process.wait(timeout=5)
        if self._samples:
            self.rss_peak_mb = round(max(self._samples), 1)
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def peak_rss_mb(self) -> float | None:
        """Highest resident-set sample so far, read while the server is still up."""
        return round(max(self._samples), 1) if self._samples else None

    # --- inspection ----------------------------------------------------
    def log_tail(self, lines: int = 25) -> str:
        if self._log_path is None or not self._log_path.exists():
            return ""
        text = self._log_path.read_text(errors="replace").splitlines()
        return " | ".join(text[-lines:])

    def metrics(self) -> dict[str, float]:
        """Prometheus counters from the server, parsed to a flat dict."""
        try:
            response = httpx.get(f"{self.base_url}/metrics", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError:
            return {}
        counters: dict[str, float] = {}
        for line in response.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name, _, value = line.partition(" ")
            try:
                counters[name] = float(value)
            except ValueError:
                continue
        return counters

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.spec.as_dict(),
            "start_seconds": self.start_seconds,
            "rss_idle_mb": self.rss_idle_mb,
            "rss_peak_mb": self.rss_peak_mb,
        }


def server_flags_supported(binary: str, flags: list[str]) -> dict[str, bool]:
    """Whether this llama.cpp build's ``--help`` advertises each flag.

    Used by the capability probe: a documented optimization is only claimed to
    be available here if the binary that will run it lists the flag.
    """
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [str(llama_binary(binary)), "--help"],
        capture_output=True,
        text=True,
        env=llama_env(),
        timeout=30,
        check=False,
    )
    help_text = proc.stdout + proc.stderr
    return {flag: flag in help_text for flag in flags}
