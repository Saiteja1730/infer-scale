"""Application configuration.

All runtime configuration is environment driven so the same image can run on a
laptop with SQLite and in Compose with PostgreSQL. Nothing secret is defaulted
to a real value: `SECRET_KEY` must be supplied outside development.
"""

from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Annotated, ClassVar, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    #: Process-wide random key used only when SECRET_KEY is unset in development.
    _ephemeral_key: ClassVar[str] = ""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -----------------------------------------------------
    app_name: str = "InferScale"
    app_version: str = "0.2.0"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    docs_url: str | None = "/docs"

    # --- logging ---------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    # --- auth ------------------------------------------------------------
    secret_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24
    password_min_length: int = 8
    max_password_length: int = 128

    # --- persistence -----------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./inferscale.db"
    db_echo: bool = False

    # --- redis / rate limiting -------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = 1.0
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    rate_limit_stream_requests: int = 20
    rate_limit_stream_window_seconds: int = 60

    # --- http ------------------------------------------------------------
    # NoDecode keeps pydantic-settings from JSON-decoding the raw env value, so
    # `A,B` works as well as a JSON array (the validator below splits it).
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:4173",
            "http://localhost:8080",
        ]
    )

    # --- providers -------------------------------------------------------
    default_provider: str = "ollama"
    # Order used for automatic fallback when the selected provider is unhealthy.
    provider_chain: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["ollama", "llamacpp", "simulation"]
    )
    allow_simulation_fallback: bool = True
    provider_health_cache_seconds: float = 10.0
    provider_timeout_seconds: float = 120.0

    # Hosted inference. Registered only when a key is present, so a machine with
    # no key runs exactly the providers it ran before.
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["openai/gpt-oss-20b"]
    )
    # gpt-oss spends max_tokens on hidden reasoning first; low keeps answers visible.
    groq_reasoning_effort: str = "low"
    ollama_base_url: str = "http://localhost:11434"
    ollama_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["qwen2.5:0.5b", "llama3.2:1b", "qwen2.5:3b"]
    )

    llamacpp_mode: Literal["inprocess", "server"] = "inprocess"
    llamacpp_base_url: str = "http://localhost:8080"
    llamacpp_model_path: str = "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    llamacpp_model_id: str = "qwen2.5-0.5b-instruct-q4_k_m"
    llamacpp_context_length: int = 4096
    llamacpp_threads: int = 0  # 0 = let llama.cpp pick
    llamacpp_gpu_layers: int = 0  # >0 only meaningful with a CUDA/Metal build
    llamacpp_seed: int = -1
    # Send llama-server's cache_prompt flag explicitly when set. None leaves the
    # server default alone; true/false makes the gateway's behaviour explicit.
    llamacpp_cache_prompt: bool | None = None

    # --- vLLM (Phase 5, GPU path) ----------------------------------------
    # Written and tested only against the OpenAI-compatible contract; not run on
    # the build machine, which has no GPU.
    vllm_enabled: bool = False
    vllm_base_url: str = "http://localhost:8000"
    vllm_api_key: SecretStr | None = None
    vllm_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["Qwen/Qwen2.5-0.5B-Instruct"]
    )

    # --- caching (Phase 2) ----------------------------------------------
    # A cached answer is only served when the reuse guards agree, so these
    # settings decide what is *allowed* to be cached, not what is served.
    cache_enabled: bool = True
    cache_prefix: str = "inferscale:cache"
    cache_max_prompt_tokens: int = 2048
    cache_share_across_users: bool = False
    cache_allow_simulated: bool = False

    exact_cache_enabled: bool = True
    exact_cache_ttl_seconds: int = 3600
    exact_cache_max_entry_bytes: int = 262_144

    semantic_cache_enabled: bool = True
    semantic_cache_ttl_seconds: int = 3600
    semantic_cache_threshold: float = 0.92
    semantic_cache_candidates: int = 5
    semantic_cache_min_overlap: float = 0.6
    semantic_cache_min_length_ratio: float = 0.5
    semantic_cache_max_length_ratio: float = 2.0
    semantic_cache_min_query_chars: int = 12
    semantic_cache_multi_turn: bool = False

    # qdrant is the real backend; "memory" is the explicit no-Qdrant mode
    cache_vector_backend: Literal["qdrant", "memory"] = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "inferscale_semantic_cache"
    qdrant_timeout_seconds: float = 5.0
    qdrant_hnsw_m: int = 16
    qdrant_hnsw_ef_construct: int = 100
    qdrant_search_ef: int = 64

    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_dim: int = 384

    # --- routing (Phase 3) -----------------------------------------------
    # The router predicts query complexity and picks a model. With one model
    # available it cannot change the choice, and it says so per decision.
    routing_enabled: bool = True
    # Empty means <repo>/ml/artifacts. A relative path is resolved from the
    # working directory, which is how the container mounts it.
    router_artifact_dir: str = ""
    router_use_embedding_features: bool = True

    # --- scheduling (Phase 3) --------------------------------------------
    scheduler_enabled: bool = True
    scheduler_max_concurrency: int = 2
    scheduler_max_queue: int = 32
    scheduler_queue_timeout_seconds: float = 45.0
    # Theoretical KV-cache budget for one request, in bytes. 512 MB is far more
    # than this box needs; it is a ceiling, not a measurement.
    scheduler_max_kv_bytes: int = 512 * 1024 * 1024
    scheduler_token_budget: int = 60_000
    scheduler_token_window_seconds: float = 60.0
    scheduler_max_concurrent_per_user: int = 2
    # A waiting request gains one priority level per this many seconds.
    scheduler_priority_aging_seconds: float = 20.0

    # --- observability (Phase 6) -----------------------------------------
    # /metrics is scraped by Prometheus. A token is optional in development and
    # required in production unless the operator explicitly makes it public.
    metrics_token: SecretStr | None = None
    metrics_public: bool = True
    trace_buffer_size: int = 500

    # --- security (Phase 6) ----------------------------------------------
    #: Bearer API keys are accepted alongside JWTs on the API. Keys are stored
    #: as SHA-256 digests and shown once.
    api_keys_enabled: bool = True
    api_key_rate_limit_requests: int = 60
    api_key_rate_limit_window_seconds: int = 60
    #: First account with this email is promoted to admin at startup. Without
    #: it there is no way to reach the admin endpoints at all.
    bootstrap_admin_email: str | None = None
    #: Requests larger than this are refused before the body is parsed.
    max_request_bytes: int = 1_048_576
    security_headers_enabled: bool = True
    audit_log_enabled: bool = True
    #: JWT issuer claim, verified when set. Empty leaves the claim out.
    jwt_issuer: str = ""
    #: Minimum SECRET_KEY length accepted in production.
    min_secret_key_length: int = 32

    # --- ingestion bounds (Phase 6) ---------------------------------------
    # A run is stored only if it fits these bounds, so one authenticated caller
    # cannot fill the database with a single request. The harness's own levels
    # (6 concurrency points) are far below them.
    benchmark_max_measurements: int = 120
    benchmark_max_concurrency: int = 10_000
    lab_max_trials: int = 120

    # --- evaluation (Phase 6) --------------------------------------------
    #: Bounds on an evaluation result set accepted by the API, so one request
    #: cannot exhaust the database or the process.
    eval_max_items: int = 500
    eval_max_configs: int = 12
    eval_max_answer_chars: int = 8000

    # --- generation limits ----------------------------------------------
    default_model: str = "qwen2.5:0.5b"
    max_input_tokens: int = 4096
    max_output_tokens: int = 512
    default_temperature: float = 0.7
    default_top_p: float = 0.95

    @field_validator(
        "cors_origins", "provider_chain", "ollama_models", "vllm_models", "groq_models", mode="before"
    )
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Allow `A,B` in .env as well as a JSON array."""
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return value
            return [item.strip() for item in text.split(",") if item.strip()]
        return value

    @field_validator(
        "llamacpp_cache_prompt",
        "vllm_api_key",
        "metrics_token",
        "qdrant_api_key",
        "bootstrap_admin_email",
        mode="before",
    )
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        """Treat an empty env value as "not set".

        `.env.example` ships keys with no value so a reader can see the name;
        without this, `LLAMACPP_CACHE_PROMPT=` would fail validation as an
        unparseable boolean instead of meaning "leave the server default alone".
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level")
    @classmethod
    def _upper_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("invalid log level")
        return level

    @field_validator("semantic_cache_threshold")
    @classmethod
    def _threshold_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("semantic_cache_threshold must be between 0 and 1")
        return value

    @field_validator(
        "exact_cache_ttl_seconds",
        "semantic_cache_ttl_seconds",
        "semantic_cache_candidates",
        "cache_max_prompt_tokens",
        "embedding_dim",
    )
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be positive")
        return value

    @field_validator("max_output_tokens")
    @classmethod
    def _positive_output(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_output_tokens must be positive")
        return value

    @model_validator(mode="after")
    def _check_production_secret(self) -> Settings:
        if self.environment == "production":
            if self.secret_key is None:
                raise ValueError("SECRET_KEY must be set when ENVIRONMENT=production")
            if len(self.secret_key.get_secret_value()) < self.min_secret_key_length:
                raise ValueError(
                    f"SECRET_KEY must be at least {self.min_secret_key_length} characters "
                    "in production"
                )
            if self.metrics_public and self.metrics_token is None:
                raise ValueError(
                    "Set METRICS_TOKEN or METRICS_PUBLIC=false in production: the "
                    "Prometheus endpoint exposes per-model traffic without authentication"
                )
        return self

    @property
    def signing_key(self) -> str:
        """Key used to sign JWTs.

        In development without SECRET_KEY we generate an ephemeral key and warn
        at startup. Tokens then stop validating after a restart, which is the
        safe failure mode: no built-in default secret ever ships.
        """
        if self.secret_key is not None:
            return self.secret_key.get_secret_value()
        return self._ephemeral_key

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


_EPHEMERAL_KEY = secrets.token_urlsafe(48)
Settings._ephemeral_key = _EPHEMERAL_KEY


@lru_cache
def get_settings() -> Settings:
    return Settings()
