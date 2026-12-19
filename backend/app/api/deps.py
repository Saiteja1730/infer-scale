"""Shared FastAPI dependencies: container, database session, auth, rate limits.

Authentication accepts two credentials, in this order:

1. ``Authorization: Bearer <jwt>`` from ``/auth/login``.
2. ``Authorization: Bearer isk_...`` or ``X-API-Key: isk_...``, a long-lived API
   key. Only its SHA-256 digest is stored, so a database dump yields no usable
   credential.

Both resolve to a ``User``. The dependency records which method was used on
``request.state`` so the audit log can say how a request authenticated.

Every protected route depends on ``get_current_user``; the admin routes add
``require_admin``. There is no route that trusts a client-supplied user id.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from fastapi import Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.layer import CacheLayer
from app.core.config import Settings
from app.core.errors import ForbiddenError, RateLimitedError, UnauthorizedError
from app.core.logging import user_id_var
from app.core.security import API_KEY_PREFIX, decode_access_token, hash_api_key
from app.database.models import ApiKey, User
from app.database.session import Database
from app.inference.active import ActiveRequestRegistry
from app.inference.service import ChatService
from app.observability.metrics import MetricsStore
from app.observability.tracing import TraceStore
from app.providers.registry import ProviderRegistry
from app.ratelimit.limiter import RateLimiter, RateLimitResult
from app.routing.router import ModelRouter
from app.scheduling.scheduler import RequestScheduler

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.core.audit import AuditLogger

bearer_scheme = HTTPBearer(auto_error=False, description="JWT access token or isk_ API key")

#: How often ``api_keys.last_used_at`` is refreshed. A write per request would
#: put a database write in front of every completion for no extra insight.
LAST_USED_RESOLUTION = timedelta(minutes=1)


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
    router: ModelRouter | None = None
    scheduler: RequestScheduler | None = None
    traces: TraceStore | None = None
    audit: AuditLogger | None = None


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_settings(request: Request) -> Settings:
    return request.app.state.container.settings


def get_trace_store(request: Request) -> TraceStore | None:
    return request.app.state.container.traces


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    container: Container = request.app.state.container
    async with container.database.session_factory() as session:
        yield session


def _presented_key(
    request: Request, credentials: HTTPAuthorizationCredentials | None
) -> str | None:
    """Return the API key presented in either supported header, if any."""
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    if credentials is not None and credentials.credentials:
        token = credentials.credentials
        if token.startswith(f"{API_KEY_PREFIX}_"):
            return token
    return None


async def _user_for_api_key(
    container: Container, presented: str
) -> tuple[User, ApiKey] | None:
    """Resolve an API key to its owner, or None when it is not usable."""
    if not presented.startswith(f"{API_KEY_PREFIX}_") or len(presented) < 20:
        return None
    digest = hash_api_key(presented)
    now = datetime.now(tz=timezone.utc)
    async with container.database.session_factory() as session:
        key = await session.scalar(select(ApiKey).where(ApiKey.key_hash == digest))
        if key is None or key.revoked_at is not None:
            return None
        if key.expires_at is not None and key.expires_at <= now:
            return None
        user = await session.get(User, key.user_id)
        if user is None or not user.is_active:
            return None
        if key.last_used_at is None or now - key.last_used_at > LAST_USED_RESOLUTION:
            key.last_used_at = now
            await session.commit()
        return user, key


async def get_current_user_optional(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    container: Container = Depends(get_container),
) -> User | None:
    if credentials is None and not request.headers.get("x-api-key"):
        return None

    presented = _presented_key(request, credentials)
    if presented is not None:
        if not container.settings.api_keys_enabled:
            raise UnauthorizedError("API keys are disabled")
        resolved = await _user_for_api_key(container, presented)
        if resolved is None:
            raise UnauthorizedError("Invalid or revoked API key")
        user, key = resolved
        request.state.api_key_id = key.id
        request.state.auth_method = "api_key"
        user_id_var.set(user.id)
        request.state.user_id = user.id
        return user

    if credentials is None or not credentials.credentials:
        return None
    payload = decode_access_token(
        credentials.credentials,
        secret_key=container.settings.signing_key,
        algorithm=container.settings.jwt_algorithm,
        issuer=container.settings.jwt_issuer or None,
    )
    user_id = payload.get("sub")
    if not user_id:
        raise UnauthorizedError("Token is missing a subject")
    async with container.database.session_factory() as session:
        jwt_user: User | None = await session.get(User, user_id)
    if jwt_user is None or not jwt_user.is_active:
        raise UnauthorizedError("User no longer exists or is disabled")
    request.state.auth_method = "jwt"
    user_id_var.set(jwt_user.id)
    request.state.user_id = jwt_user.id
    return jwt_user


async def get_current_user(
    user: User | None = Depends(get_current_user_optional),
) -> User:
    if user is None:
        raise UnauthorizedError(
            "Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def require_admin(user: User = Depends(get_current_user)) -> User:
    """Restrict a route to administrators.

    A non-admin gets 403, not 404: the endpoint's existence is not a secret,
    and hiding it would only make an operator's own debugging harder.
    """
    if user.role != "admin":
        raise ForbiddenError("Administrator role required")
    return user


class RateLimit:
    """Redis-backed fixed-window limit, applied per authenticated user or IP.

    An API key is limited on its own identity, so a key cannot borrow the
    user's browser allowance and a leaked key cannot exhaust it either.
    """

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
        api_key_id = getattr(request.state, "api_key_id", None)
        if self.anonymous:
            identity = request.client.host if request.client else "unknown"
        else:
            if user is None:
                raise UnauthorizedError(
                    "Authentication required", headers={"WWW-Authenticate": "Bearer"}
                )
            identity = f"key:{api_key_id}" if api_key_id else user.id
        if api_key_id and not self.anonymous:
            limit = settings.api_key_rate_limit_requests
            window = settings.api_key_rate_limit_window_seconds
        elif self.stream:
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
