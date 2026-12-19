from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    Container,
    RateLimit,
    get_container,
    get_current_user,
    get_db,
)
from app.core.errors import ConflictError, NotFoundError, UnauthorizedError
from app.core.security import (
    create_access_token,
    generate_api_key,
    hash_password,
    needs_rehash,
    verify_password,
)
from app.database.models import ApiKey, User
from app.schemas.auth import (
    ApiKeyCreateRequest,
    ApiKeyCreatedOut,
    ApiKeyOut,
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserOut,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _token_response(container: Container, user: User) -> TokenResponse:
    token, expires_at = create_access_token(
        user.id,
        secret_key=container.settings.signing_key,
        algorithm=container.settings.jwt_algorithm,
        expires_minutes=container.settings.access_token_expire_minutes,
        extra_claims={"email": user.email, "role": user.role},
        issuer=container.settings.jwt_issuer or None,
    )
    return TokenResponse(
        access_token=token,
        expires_at=expires_at,
        user=UserOut.model_validate(user),
    )


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimit("auth:register", limit=10, window=3600, anonymous=True))],
    summary="Create an account and receive an access token",
)
async def register(
    payload: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> TokenResponse:
    existing = await db.scalar(select(User).where(User.email == payload.email))
    if existing is not None:
        if container.audit is not None:
            await container.audit.record(
                "auth.register",
                outcome="failure",
                target_type="user",
                target_id=existing.id,
                ip_address=_client_ip(request),
                user_agent=request.headers.get("user-agent"),
                detail={"reason": "email_taken"},
            )
        raise ConflictError("An account with that email already exists")
    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        # Role is never taken from the request: self-registration cannot mint
        # an administrator. Promotion is an operator action (see admin API).
        role="user",
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    if container.audit is not None:
        await container.audit.record(
            "auth.register",
            user_id=user.id,
            target_type="user",
            target_id=user.id,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
    return _token_response(container, user)


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(RateLimit("auth:login", limit=20, window=300, anonymous=True))],
    summary="Exchange email and password for a JWT",
)
async def login(
    payload: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> TokenResponse:
    user = await db.scalar(select(User).where(User.email == payload.email))
    if user is None or not verify_password(payload.password, user.hashed_password):
        # Same message for unknown user and wrong password: no account oracle.
        if container.audit is not None:
            await container.audit.record(
                "auth.login",
                outcome="failure",
                target_type="user",
                target_id=user.id if user else None,
                ip_address=_client_ip(request),
                user_agent=request.headers.get("user-agent"),
                detail={"reason": "invalid_credentials", "email_known": user is not None},
            )
        raise UnauthorizedError("Incorrect email or password")
    if not user.is_active:
        raise UnauthorizedError("This account is disabled")
    if needs_rehash(user.hashed_password):
        # Upgrade a legacy hash now that the plaintext is in hand.
        user.hashed_password = hash_password(payload.password)
        await db.commit()
    if container.audit is not None:
        await container.audit.record(
            "auth.login",
            user_id=user.id,
            target_type="user",
            target_id=user.id,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
    return _token_response(container, user)


@router.get("/me", response_model=UserOut, summary="Current user")
async def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(user)


# --- API keys ---------------------------------------------------------


@router.post(
    "/keys",
    response_model=ApiKeyCreatedOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimit("auth:keys:create", limit=20, window=3600))],
    summary="Create an API key (shown once)",
)
async def create_api_key(
    payload: ApiKeyCreateRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> ApiKeyCreatedOut:
    if not container.settings.api_keys_enabled:
        raise UnauthorizedError("API keys are disabled on this deployment")
    plaintext, prefix, digest = generate_api_key()
    expires_at = None
    if payload.expires_in_days:
        expires_at = datetime.now(tz=timezone.utc) + timedelta(days=payload.expires_in_days)
    key = ApiKey(
        user_id=user.id,
        name=payload.name,
        prefix=prefix,
        key_hash=digest,
        scopes=payload.scopes,
        expires_at=expires_at,
    )
    db.add(key)
    await db.commit()
    await db.refresh(key)
    if container.audit is not None:
        await container.audit.record(
            "auth.key.create",
            user_id=user.id,
            target_type="api_key",
            target_id=key.id,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={"prefix": prefix, "expires_at": key.expires_at.isoformat() if key.expires_at else None},
        )
    return ApiKeyCreatedOut(
        id=key.id,
        name=key.name,
        prefix=key.prefix,
        scopes=key.scopes,
        created_at=key.created_at,
        expires_at=key.expires_at,
        key=plaintext,
    )


@router.get("/keys", response_model=list[ApiKeyOut], summary="Your API keys")
async def list_api_keys(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ApiKeyOut]:
    rows = (
        await db.scalars(
            select(ApiKey).where(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc())
        )
    ).all()
    return [ApiKeyOut.model_validate(row) for row in rows]


@router.delete(
    "/keys/{key_id}",
    response_model=ApiKeyOut,
    summary="Revoke an API key",
)
async def revoke_api_key(
    key_id: str,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> ApiKeyOut:
    key = await db.get(ApiKey, key_id)
    if key is None or key.user_id != user.id:
        raise NotFoundError("API key not found")
    if key.revoked_at is None:
        key.revoked_at = datetime.now(tz=timezone.utc)
        await db.commit()
        await db.refresh(key)
    if container.audit is not None:
        await container.audit.record(
            "auth.key.revoke",
            user_id=user.id,
            target_type="api_key",
            target_id=key.id,
            ip_address=_client_ip(request),
            user_agent=request.headers.get("user-agent"),
            detail={"prefix": key.prefix},
        )
    return ApiKeyOut.model_validate(key)
