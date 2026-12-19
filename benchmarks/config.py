"""Benchmark configuration: one file that decides what gets measured.

The same file drives the Python harness and the Locust runner, so a result
carries the configuration that produced it instead of a shell history. Anything
this module cannot validate raises `ConfigError` before a single request is
sent, because a bad sweep is worse than no sweep.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


class ConfigError(ValueError):
    """The benchmark configuration cannot be run as written."""


@dataclass(slots=True)
class GatewaySettings:
    base_url: str = "http://127.0.0.1:8000"
    email: str = "bench@example.com"
    password: str = "benchmark-pass-123"
    full_name: str = "Benchmark Harness"
    # Written by the launcher so the sampler can read the gateway's own RSS.
    pid_file: str | None = None
    sample_interval_seconds: float = 0.5


@dataclass(slots=True)
class LoadSettings:
    levels: list[int] = field(default_factory=lambda: [1, 5, 10, 25, 50, 100])
    # 0 means "derive from concurrency": max(min_requests, multiplier * level).
    requests_per_level: int = 0
    requests_per_level_multiplier: int = 2
    min_requests_per_level: int = 16
    warmup_requests: int = 2
    max_tokens: int = 48
    temperature: float = 0.0
    cooldown_seconds: float = 2.0

    def requests_for(self, concurrency: int) -> int:
        if self.requests_per_level > 0:
            return self.requests_per_level
        return max(self.min_requests_per_level, self.requests_per_level_multiplier * concurrency)


@dataclass(slots=True)
class SafetySettings:
    request_timeout_seconds: float = 120.0
    max_wall_seconds_per_level: float = 900.0
    # Abort the rest of the sweep when a level's error rate exceeds this.
    abort_on_error_rate: float = 0.5
    max_total_requests: int = 4000


@dataclass(slots=True)
class ScenarioSettings:
    name: str
    description: str = ""
    # What the gateway was configured with. The harness records it; it does not
    # change it, because a benchmark that reconfigures its own subject is
    # measuring a different system than the one that ships.
    cache_enabled: bool = True
    prompt_strategy: Literal["cycle", "unique"] = "cycle"


@dataclass(slots=True)
class BenchmarkConfig:
    name: str
    path: Path | None = None
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    load: LoadSettings = field(default_factory=LoadSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    scenarios: list[ScenarioSettings] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    output_dir: str = "benchmarks/results"
    ingest: bool = True
    locust: dict[str, Any] = field(default_factory=dict)

    def scenario(self, name: str) -> ScenarioSettings:
        for item in self.scenarios:
            if item.name == name:
                return item
        raise ConfigError(f"unknown scenario '{name}'; configured: {[s.name for s in self.scenarios]}")

    def total_requests(self) -> int:
        return sum(self.load.requests_for(level) + self.load.warmup_requests for level in self.load.levels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gateway": {
                "base_url": self.gateway.base_url,
                "email": self.gateway.email,
                "pid_file": self.gateway.pid_file,
                "sample_interval_seconds": self.gateway.sample_interval_seconds,
            },
            "load": {
                "levels": list(self.load.levels),
                "requests_per_level": self.load.requests_per_level,
                "requests_per_level_multiplier": self.load.requests_per_level_multiplier,
                "min_requests_per_level": self.load.min_requests_per_level,
                "warmup_requests": self.load.warmup_requests,
                "max_tokens": self.load.max_tokens,
                "temperature": self.load.temperature,
                "cooldown_seconds": self.load.cooldown_seconds,
                "requests_per_level_resolved": {
                    str(level): self.load.requests_for(level) for level in self.load.levels
                },
            },
            "safety": {
                "request_timeout_seconds": self.safety.request_timeout_seconds,
                "max_wall_seconds_per_level": self.safety.max_wall_seconds_per_level,
                "abort_on_error_rate": self.safety.abort_on_error_rate,
                "max_total_requests": self.safety.max_total_requests,
            },
            "scenarios": [
                {
                    "name": item.name,
                    "description": item.description,
                    "cache_enabled": item.cache_enabled,
                    "prompt_strategy": item.prompt_strategy,
                }
                for item in self.scenarios
            ],
            "prompt_count": len(self.prompts),
            "prompts": list(self.prompts),
            "ingest": self.ingest,
        }


def _require(mapping: dict[str, Any], key: str, kind: type, where: str) -> Any:
    value = mapping.get(key)
    if not isinstance(value, kind) or isinstance(value, bool) and kind is int:
        raise ConfigError(f"{where}.{key} must be {kind.__name__}, got {value!r}")
    return value


def load_config(path: str | Path) -> BenchmarkConfig:
    source = Path(path)
    try:
        raw = json.loads(source.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config must be a JSON object")

    gateway_raw = raw.get("gateway") or {}
    load_raw = raw.get("load") or {}
    safety_raw = raw.get("safety") or {}

    levels = load_raw.get("levels", [1, 5, 10, 25, 50, 100])
    if not isinstance(levels, list) or not levels:
        raise ConfigError("load.levels must be a non-empty list")
    if any(not isinstance(level, int) or isinstance(level, bool) or level < 1 for level in levels):
        raise ConfigError("load.levels must be positive integers")
    if levels != sorted(levels):
        raise ConfigError("load.levels must be in ascending order so a sweep reads as a curve")
    if len(set(levels)) != len(levels):
        raise ConfigError("load.levels must not repeat a concurrency level")

    prompts = raw.get("prompts") or []
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ConfigError("prompts must be a non-empty list of non-empty strings")

    scenarios_raw = raw.get("scenarios") or []
    if not isinstance(scenarios_raw, list) or not scenarios_raw:
        raise ConfigError("scenarios must be a non-empty list")
    scenarios: list[ScenarioSettings] = []
    for item in scenarios_raw:
        if not isinstance(item, dict) or not item.get("name"):
            raise ConfigError("every scenario needs a name")
        scenarios.append(
            ScenarioSettings(
                name=str(item["name"]),
                description=str(item.get("description", "")),
                cache_enabled=bool(item.get("cache_enabled", True)),
                prompt_strategy=item.get("prompt_strategy", "cycle"),
            )
        )
    if len({s.name for s in scenarios}) != len(scenarios):
        raise ConfigError("scenario names must be unique")

    config = BenchmarkConfig(
        name=str(raw.get("name") or "benchmark"),
        path=source,
        gateway=GatewaySettings(
            base_url=str(gateway_raw.get("base_url", GatewaySettings.base_url)),
            email=str(gateway_raw.get("email", GatewaySettings.email)),
            password=str(gateway_raw.get("password", GatewaySettings.password)),
            full_name=str(gateway_raw.get("full_name", GatewaySettings.full_name)),
            pid_file=gateway_raw.get("pid_file"),
            sample_interval_seconds=float(gateway_raw.get("sample_interval_seconds", 0.5)),
        ),
        load=LoadSettings(
            levels=[int(level) for level in levels],
            requests_per_level=int(load_raw.get("requests_per_level", 0)),
            requests_per_level_multiplier=int(load_raw.get("requests_per_level_multiplier", 2)),
            min_requests_per_level=int(load_raw.get("min_requests_per_level", 16)),
            warmup_requests=int(load_raw.get("warmup_requests", 2)),
            max_tokens=int(load_raw.get("max_tokens", 48)),
            temperature=float(load_raw.get("temperature", 0.0)),
            cooldown_seconds=float(load_raw.get("cooldown_seconds", 2.0)),
        ),
        safety=SafetySettings(
            request_timeout_seconds=float(safety_raw.get("request_timeout_seconds", 120.0)),
            max_wall_seconds_per_level=float(safety_raw.get("max_wall_seconds_per_level", 900.0)),
            abort_on_error_rate=float(safety_raw.get("abort_on_error_rate", 0.5)),
            max_total_requests=int(safety_raw.get("max_total_requests", 4000)),
        ),
        scenarios=scenarios,
        prompts=[p.strip() for p in prompts],
        output_dir=str(raw.get("output_dir", "benchmarks/results")),
        ingest=bool(raw.get("ingest", True)),
        locust=raw.get("locust") or {},
    )
    validate(config)
    return config


def validate(config: BenchmarkConfig) -> None:
    load = config.load
    if load.max_tokens < 1:
        raise ConfigError("load.max_tokens must be at least 1")
    if load.warmup_requests < 0:
        raise ConfigError("load.warmup_requests cannot be negative")
    if load.min_requests_per_level < 1:
        raise ConfigError("load.min_requests_per_level must be at least 1")
    if load.requests_per_level < 0:
        raise ConfigError("load.requests_per_level cannot be negative")
    safety = config.safety
    if safety.request_timeout_seconds <= 0:
        raise ConfigError("safety.request_timeout_seconds must be positive")
    if safety.max_wall_seconds_per_level <= 0:
        raise ConfigError("safety.max_wall_seconds_per_level must be positive")
    if not 0.0 <= safety.abort_on_error_rate <= 1.0:
        raise ConfigError("safety.abort_on_error_rate must be between 0 and 1")
    if safety.max_total_requests < 1:
        raise ConfigError("safety.max_total_requests must be at least 1")
    if config.total_requests() > safety.max_total_requests:
        raise ConfigError(
            f"this sweep would send {config.total_requests()} requests, above the "
            f"safety.max_total_requests limit of {safety.max_total_requests}"
        )
    if not config.gateway.base_url.startswith("http"):
        raise ConfigError("gateway.base_url must be an http(s) URL")
