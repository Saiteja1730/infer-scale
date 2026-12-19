"""Shared FastAPI dependencies: container, database session, auth, rate limits."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.layer import CacheLayer
from app.core.config import Settings
from app.core.errors import RateLimitedError, UnauthorizedError
from app.core.logging import user_id_var
from app.core.security import decode_access_token
from app.database.models import User
from app.database.session import Database
from app.inference.active import ActiveRequestRegistry
from app.inference.service import ChatService
from app.observability.metrics import MetricsStore
from app.providers.registry import ProviderRegistry
from app.ratelimit.limiter import RateLimiter, RateLimitResult
from app.routing.router import ModelRouter
from app.scheduling.scheduler import RequestScheduler

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token")


@dataclass
class Container:
    settings: Settings
    database: Database
    providers: ProviderRegistry
    limiter: RateLimiter
    metrics: MetricsStore
    active: ActiveRequestRegistry
    service: ChatService
    cache: CacheLayer | None = None
    redis_connected: bool = False
    router: "ModelRouter | None" = None
    scheduler: "RequestScheduler | None" = None


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_settings(request: Request) -> Settings:
    return request.app.state.container.settings


async def get_db(request: Request) -> AsyncSession:
    container: Container = request.app.state.container
    async with container.database.session_factory() as session:
        yield session


async def get_current_user_optional(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    container: Container = Depends(get_container),
) -> User | None:
    if credentials is None or not credentials.credentials:
        return None
    payload = decode_access_token(
        credentials.credentials,
        secret_key=container.settings.signing_key,
        algorithm=container.settings.jwt_algorithm,
    )
    user_id = payload.get("sub")
    if not user_id:
        raise UnauthorizedError("Token is missing a subject")
    async with container.database.session_factory() as session:
        user = await session.get(User, user_id)
    if user is None or not user.is_active:
        raise UnauthorizedError("User no longer exists or is disabled")
    user_id_var.set(user.id)
    request.state.user_id = user.id
    return user


async def get_current_user(
    user: User | None = Depends(get_current_user_optional),
) -> User:
    if user is None:
        raise UnauthorizedError(
            "Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


class RateLimit:
    """Redis-backed fixed-window limit, applied per authenticated user or IP."""

    def __init__(
        self,
        scope: str,
        *,
        limit: int | None = None,
        window: int | None = None,
        anonymous: bool = False,
        stream: bool = False,
    ) -> None:
        self.scope = scope
        self.limit = limit
        self.window = window
        self.anonymous = anonymous
        self.stream = stream

    async def __call__(
        self,
        request: Request,
        response: Response,
        container: Container = Depends(get_container),
        user: User | None = Depends(get_current_user_optional),
    ) -> RateLimitResult:
        settings = container.settings
        if self.anonymous:
            identity = request.client.host if request.client else "unknown"
        else:
            if user is None:
                raise UnauthorizedError(
                    "Authentication required", headers={"WWW-Authenticate": "Bearer"}
                )
            identity = user.id
        if self.stream:
            limit = self.limit or settings.rate_limit_stream_requests
            window = self.window or settings.rate_limit_stream_window_seconds
        else:
            limit = self.limit or settings.rate_limit_requests
            window = self.window or settings.rate_limit_window_seconds
        result = await container.limiter.check(
            scope=self.scope, identity=identity, limit=limit, window_seconds=window
        )
        for key, value in result.headers().items():
            response.headers[key] = value
        if not result.allowed:
            raise RateLimitedError(
                f"Rate limit of {limit} requests per {window}s exceeded",
                details={
                    "limit": limit,
                    "window_seconds": window,
                    "retry_after_seconds": int(result.reset_after) + 1,
                    "scope": self.scope,
                },
                headers={"Retry-After": str(int(result.reset_after) + 1)},
            )
        return result
