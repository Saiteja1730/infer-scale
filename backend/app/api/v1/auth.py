from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, RateLimit, get_container, get_current_user, get_db
from app.core.errors import ConflictError, UnauthorizedError
from app.core.security import create_access_token, hash_password, verify_password
from app.database.models import User
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


def _token_response(container: Container, user: User) -> TokenResponse:
    token, expires_at = create_access_token(
        user.id,
        secret_key=container.settings.signing_key,
        algorithm=container.settings.jwt_algorithm,
        expires_minutes=container.settings.access_token_expire_minutes,
        extra_claims={"email": user.email, "role": user.role},
    )
    return TokenResponse(
        access_token=token,
        expires_at=expires_at,
        user=UserOut.model_validate(user),
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimit("auth:register", limit=10, window=3600, anonymous=True))],
    summary="Create an account and receive an access token",
)
async def register(
    payload: RegisterRequest,
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> TokenResponse:
    existing = await db.scalar(select(User).where(User.email == payload.email))
    if existing is not None:
        raise ConflictError("An account with that email already exists")
    user = User(
        email=payload.email,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role="user",
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return _token_response(container, user)


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(RateLimit("auth:login", limit=20, window=300, anonymous=True))],
    summary="Exchange email and password for a JWT",
)
async def login(
    payload: LoginRequest,
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> TokenResponse:
    user = await db.scalar(select(User).where(User.email == payload.email))
    if user is None or not verify_password(payload.password, user.hashed_password):
        # Same message for unknown user and wrong password: no account oracle.
        raise UnauthorizedError("Incorrect email or password")
    if not user.is_active:
        raise UnauthorizedError("This account is disabled")
    return _token_response(container, user)


@router.get("/me", response_model=UserOut, summary="Current user")
async def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(user)
