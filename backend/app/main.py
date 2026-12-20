"""InferScale API.

Phase 1: authenticated inference gateway with provider abstraction, SSE
streaming with cancellation, structured logs, Redis-backed rate limiting and
the metrics the dashboard reads.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import select

from app.api.deps import Container
from app.api.v1.router import api_router
from app.cache.embedding import build_embedder
from app.cache.layer import build_cache_layer
from app.core.audit import AuditLogger
from app.core.config import Settings, get_settings
from app.core.errors import ServiceUnavailableError, UnauthorizedError, register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.core.middleware import (
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.security import constant_time_equals
from app.database.models import User
from app.database.session import Database
from app.inference.active import ActiveRequestRegistry
from app.inference.service import ChatService
from app.observability.metrics import MetricsStore
from app.observability.tracing import trace_store
from app.providers.base import ChatProvider, ProviderModel
from app.providers.llamacpp import LlamaCppInProcessProvider, LlamaCppServerProvider
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider
from app.providers.registry import ProviderRegistry
from app.providers.simulation import SimulationProvider
from app.providers.vllm import VLLMProvider
from app.ratelimit.limiter import RateLimiter
from app.routing.complexity import ComplexityClassifier
from app.routing.latency import LatencyPredictor
from app.routing.router import ModelRouter
from app.scheduling.scheduler import RequestScheduler

log = get_logger("app.main")


async def promote_bootstrap_admin(database: Database, settings: Settings) -> None:
    """Promote the account named by BOOTSTRAP_ADMIN_EMAIL, once.

    Registration never assigns an admin role, so without this there would be no
    way to reach the admin endpoints on a fresh deployment. It is idempotent and
    does nothing when the setting is empty or the account does not exist yet.
    """
    email = (settings.bootstrap_admin_email or "").strip().lower()
    if not email:
        return
    async with database.session_factory() as session:
        user = await session.scalar(select(User).where(User.email == email))
        if user is None:
            log.warning("bootstrap_admin_account_missing", extra={"email": email})
            return
        if user.role != "admin":
            user.role = "admin"
            await session.commit()
            log.info("bootstrap_admin_promoted", extra={"email": email})


def build_providers(settings: Settings) -> list[ChatProvider]:
    """Instantiate every provider. Health is checked lazily, not at startup,
    so a missing model never stops the gateway from booting."""
    providers: list[ChatProvider] = [
        OllamaProvider(
            settings.ollama_base_url,
            configured_models=settings.ollama_models,
            timeout_seconds=settings.provider_timeout_seconds,
        )
    ]
    if settings.groq_api_key.strip():
        providers.append(
            GroqProvider(
                settings.groq_api_key,
                base_url=settings.groq_base_url,
                models=settings.groq_models,
                reasoning_effort=settings.groq_reasoning_effort,
                timeout_seconds=settings.provider_timeout_seconds,
            )
        )
    if settings.llamacpp_mode == "inprocess":
        providers.append(
            LlamaCppInProcessProvider(
                settings.llamacpp_model_path,
                model_id=settings.llamacpp_model_id,
                context_length=settings.llamacpp_context_length,
                threads=settings.llamacpp_threads,
                gpu_layers=settings.llamacpp_gpu_layers,
                seed=settings.llamacpp_seed,
            )
        )
    else:
        providers.append(
            LlamaCppServerProvider(
                settings.llamacpp_base_url,
                models=[
                    ProviderModel(
                        id=settings.llamacpp_model_id,
                        label=settings.llamacpp_model_id,
                        provider="llamacpp",
                        description="Served by llama-server",
                    )
                ],
                timeout_seconds=settings.provider_timeout_seconds,
                cache_prompt=settings.llamacpp_cache_prompt,
            )
        )
    if settings.vllm_enabled:
        providers.append(
            VLLMProvider(
                settings.vllm_base_url,
                models=[
                    ProviderModel(
                        id=model,
                        label=model,
                        provider="vllm",
                        description="Served by vLLM (not executed on the build machine)",
                    )
                    for model in settings.vllm_models
                ],
                timeout_seconds=settings.provider_timeout_seconds,
                api_key=(
                    settings.vllm_api_key.get_secret_value() if settings.vllm_api_key else None
                ),
            )
        )
    providers.append(SimulationProvider())
    return providers


async def connect_redis(settings: Settings):
    """Return a live Redis client, or None. Redis is optional by design."""
    if settings.environment == "test":
        return None
    try:
        from redis.asyncio import Redis  # noqa: PLC0415

        client = Redis.from_url(
            settings.redis_url,
            socket_timeout=settings.redis_socket_timeout_seconds,
            socket_connect_timeout=settings.redis_socket_timeout_seconds,
            decode_responses=True,
        )
        await client.ping()
        return client
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "redis_unavailable",
            extra={"redis_url": settings.redis_url, "error": type(exc).__name__},
        )
        return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(settings.log_level, settings.log_json)
        if settings.secret_key is None:
            log.warning(
                "ephemeral_secret_key",
                extra={
                    "detail": "SECRET_KEY is unset; using a per-process random key. "
                    "Tokens stop validating after a restart. Set SECRET_KEY in .env."
                },
            )
        database = Database(settings)
        await database.create_all()

        redis_client = await connect_redis(settings)
        providers = ProviderRegistry(build_providers(settings), settings)
        metrics = MetricsStore()
        active = ActiveRequestRegistry()
        limiter = RateLimiter(enabled=settings.rate_limit_enabled, redis_client=redis_client)
        embedder = await build_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            dim=settings.embedding_dim,
        )
        cache = await build_cache_layer(settings, redis_client, embedder=embedder)

        artifact_dir = (
            Path(settings.router_artifact_dir)
            if settings.router_artifact_dir
            else Path(__file__).resolve().parents[2] / "ml" / "artifacts"
        )
        classifier = ComplexityClassifier(artifact_dir, embedding_dim=settings.embedding_dim)
        classifier.load()
        predictor = LatencyPredictor(artifact_dir)
        predictor.load()
        model_router = (
            ModelRouter(
                settings=settings,
                classifier=classifier,
                predictor=predictor,
                embedder=embedder if settings.router_use_embedding_features else None,
            )
            if settings.routing_enabled
            else None
        )
        scheduler = RequestScheduler(settings) if settings.scheduler_enabled else None

        service = ChatService(
            settings=settings,
            providers=providers,
            database=database,
            metrics=metrics,
            active=active,
            cache=cache,
            router=model_router,
            scheduler=scheduler,
        )
        trace_store.capacity = max(1, settings.trace_buffer_size)
        audit = AuditLogger(database, enabled=settings.audit_log_enabled)
        await promote_bootstrap_admin(database, settings)
        app.state.container = Container(
            settings=settings,
            database=database,
            providers=providers,
            limiter=limiter,
            metrics=metrics,
            active=active,
            service=service,
            cache=cache,
            redis_connected=redis_client is not None,
            router=model_router,
            scheduler=scheduler,
            traces=trace_store,
            audit=audit,
        )
        log.info(
            "startup_complete",
            extra={
                "environment": settings.environment,
                "providers": providers.names,
                "provider_chain": providers.chain(),
                "redis": "connected" if redis_client is not None else "in-memory fallback",
                "rate_limit_backend": limiter.backend_name,
                "database": settings.database_url.split("://")[0],
                "cache_exact_backend": cache.exact.backend,
                "cache_semantic_backend": cache.semantic.backend if cache.semantic else "disabled",
                "embedder": embedder.name,
                "embedder_fallback": embedder.is_fallback,
                "router": "enabled" if model_router else "disabled",
                "classifier": classifier.status()["mode"],
                "latency_predictor": predictor.status()["mode"],
                "scheduler_max_concurrency": settings.scheduler_max_concurrency,
            },
        )
        try:
            yield
        finally:
            await providers.close()
            await limiter.close()
            await cache.close()
            await database.dispose()
            log.info("shutdown_complete")

    app = FastAPI(
        title="InferScale API",
        version=settings.app_version,
        summary="LLM inference gateway with provider abstraction and streaming.",
        description=(
            "Phase 1 of InferScale: JWT auth, Redis-backed rate limiting, a unified "
            "provider layer (Ollama, llama.cpp, simulation), SSE streaming with "
            "cancellation, per-request metrics and structured logs.\n\n"
            "Every response says whether it came from a real model. `simulated: true` "
            "means no model was executed."
        ),
        docs_url=settings.docs_url,
        redoc_url=None,
        openapi_tags=[
            {"name": "auth", "description": "Registration, login, current user."},
            {"name": "chat", "description": "Completions, streaming, cancellation."},
            {"name": "providers", "description": "Providers, models and health."},
            {"name": "requests", "description": "Request history and cancellation."},
            {"name": "conversations", "description": "Stored conversations."},
            {"name": "metrics", "description": "Counters, latency and cache status."},
            {"name": "router", "description": "Complexity prediction, routing decisions and their reasons."},
            {"name": "scheduler", "description": "Inference slots, the queue, admission counters and limits."},
        ],
        lifespan=lifespan,
    )
    app.state.settings = settings

    if settings.security_headers_enabled:
        app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-Inference-Request-ID",
            "X-Process-Time-Ms",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
        ],
    )
    register_exception_handlers(app)

    app.include_router(api_router, prefix=settings.api_v1_prefix)

    # Where the built dashboard lives, if this deployment ships one. Read once, here,
    # because both the root route and the catch-all at the bottom of this function need it.
    static_dir = os.environ.get("STATIC_DIR", "").strip()
    serve_dashboard = bool(static_dir) and Path(static_dir).is_dir()

    @app.get("/", tags=["meta"], summary="Service banner, or the dashboard when one is served")
    async def root():
        """The dashboard is the front door; without one, say what this service is."""
        if serve_dashboard:
            from fastapi.responses import FileResponse

            return FileResponse(Path(static_dir) / "index.html")
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "phase": 3,
            "environment": settings.environment,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/info", tags=["meta"], summary="Service banner")
    async def info() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "phase": 3,
            "environment": settings.environment,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", tags=["meta"], summary="Liveness")
    async def health() -> dict:
        return {
            "status": "ok",
            "version": settings.app_version,
            "environment": settings.environment,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }

    @app.get("/ready", tags=["meta"], summary="Readiness: database, cache, providers")
    async def ready(request: Request):
        container: Container = request.app.state.container
        started = time.perf_counter()
        database_ok = await container.database.ping()
        health_items = await container.providers.health_all()
        usable = [item for item in health_items if item.is_usable]
        cache = container.cache
        payload = {
            "status": "ready" if database_ok and usable else "degraded",
            "checks": {
                "database": "ok" if database_ok else "unreachable",
                "redis": "connected" if container.redis_connected else "in-memory fallback",
                "rate_limit_backend": container.limiter.backend_name,
                "cache": {
                    "enabled": cache.enabled if cache else False,
                    "exact_backend": cache.exact.backend if cache else "disabled",
                    "semantic_backend": (
                        cache.semantic.backend if cache and cache.semantic else "disabled"
                    ),
                    "embedder": cache.embedder.name if cache else None,
                    "embedder_fallback": cache.embedder.is_fallback if cache else None,
                },
                "providers": [item.to_dict() for item in health_items],
            },
            "simulated_available": any(item.simulated for item in usable),
            "check_duration_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        return JSONResponse(status_code=200 if database_ok and usable else 503, content=payload)

    @app.get("/metrics", tags=["meta"], summary="Prometheus exposition")
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        container: Container = request.app.state.container
        settings = container.settings
        if settings.metrics_token is not None:
            presented = request.headers.get("authorization", "")
            token = (
                presented[7:]
                if presented.lower().startswith("bearer ")
                else request.query_params.get("token", "")
            )
            if not constant_time_equals(token, settings.metrics_token.get_secret_value()):
                raise UnauthorizedError("Metrics require a bearer token")
        elif not settings.metrics_public:
            raise ServiceUnavailableError("The metrics endpoint is disabled")

        # Provider health is refreshed at most once per health TTL by the
        # registry's own cache, so a scrape cannot become a health-check storm.
        for health in await container.providers.health_all():
            container.metrics.set_provider_health(health.provider, health.is_usable)

        body = container.metrics.prometheus()
        if container.cache is not None:
            body += container.cache.prometheus(await container.cache.stats_snapshot())
        if container.scheduler is not None:
            snapshot = container.scheduler.snapshot()
            counters = snapshot["counters"]
            container.metrics.set_queue_depth(int(snapshot["queue_depth"]))
            body += (
                "# HELP inferscale_scheduler_active In-flight requests holding an inference slot\n"
                "# TYPE inferscale_scheduler_active gauge\n"
                f"inferscale_scheduler_active {snapshot['active_count']}\n"
                "# HELP inferscale_scheduler_queue_depth Requests waiting for a slot\n"
                "# TYPE inferscale_scheduler_queue_depth gauge\n"
                f"inferscale_scheduler_queue_depth {snapshot['queue_depth']}\n"
                "# HELP inferscale_scheduler_admitted_total Requests admitted to a slot\n"
                "# TYPE inferscale_scheduler_admitted_total counter\n"
                f"inferscale_scheduler_admitted_total {counters['admitted']}\n"
                "# HELP inferscale_scheduler_rejected_total Requests refused by backpressure\n"
                "# TYPE inferscale_scheduler_rejected_total counter\n"
                f"inferscale_scheduler_rejected_total {counters['rejected']}\n"
                "# HELP inferscale_scheduler_expired_total Queued requests that timed out\n"
                "# TYPE inferscale_scheduler_expired_total counter\n"
                f"inferscale_scheduler_expired_total {counters['expired']}\n"
                "# HELP inferscale_build_info Build metadata, always 1.\n"
                "# TYPE inferscale_build_info gauge\n"
                f'inferscale_build_info{{version="{settings.app_version}",'
                f'environment="{settings.environment}"}} 1\n'
            )
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    # The dashboard is a static bundle, served from this process so a deployment is one
    # container and one URL instead of two containers and a proxy hop. It is registered
    # last on purpose: the catch-all route would otherwise shadow /health, /ready and
    # /metrics, which are defined above. Unset STATIC_DIR keeps the API-only behaviour.
    if serve_dashboard:
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        assets = Path(static_dir) / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        reserved = ("api/", "docs", "redoc", "openapi.json", "health", "ready", "metrics", "info")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            """Serve a real file when it exists, otherwise the SPA entry point.

            A path under the API is a 404, not the dashboard: an unknown endpoint must not
            answer 200 with HTML, or a typo looks like a success to an API client.
            """
            if path.startswith(reserved) or path in {item.rstrip("/") for item in reserved}:
                raise HTTPException(status_code=404, detail="Not Found")
            root = Path(static_dir).resolve()
            candidate = (root / path).resolve()
            if path and candidate.is_file() and candidate.is_relative_to(root):
                return FileResponse(candidate)
            return FileResponse(root / "index.html")

    return app


app = create_app()
