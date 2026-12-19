"""Password hashing, API key material and JWT helpers.

Passwords
---------
bcrypt hashes at most 72 bytes of input and silently ignores the rest, so a
long passphrase would be truncated. Phase 6 pre-hashes the password with
SHA-256 and feeds bcrypt the Base64 of that digest, which is the standard
bcrypt-sha256 construction: every byte of the password contributes and the
result is still 60-ish characters of bcrypt output.

Hashes written before this change are plain bcrypt over the truncated
password. They still verify, and ``needs_rehash`` tells the login path to
upgrade them on the next successful sign-in, so no account is locked out by
the change.

API keys
--------
A key is shown to its owner once. Only a SHA-256 digest of it is stored, so a
database dump does not yield working credentials. Keys carry a short visible
prefix so a person can tell their keys apart without revealing them.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt

from app.core.errors import UnauthorizedError

_BCRYPT_MAX_BYTES = 72
_BCRYPT_SHA256_PREFIX = "bcrypt_sha256$"
API_KEY_PREFIX = "isk"


def _prehash(password: str) -> bytes:
    """SHA-256 the password, then Base64 it: fixed length, every byte counted."""
    digest = hashlib.sha256(password.encode("utf-8")).digest()
    return base64.b64encode(digest)


def hash_password(password: str) -> str:
    if not password:
        raise ValueError("password must not be empty")
    hashed = bcrypt.hashpw(_prehash(password), bcrypt.gensalt(rounds=12)).decode("utf-8")
    return f"{_BCRYPT_SHA256_PREFIX}{hashed}"


def verify_password(password: str, hashed: str) -> bool:
    if not password or not hashed:
        return False
    try:
        if hashed.startswith(_BCRYPT_SHA256_PREFIX):
            stored = hashed[len(_BCRYPT_SHA256_PREFIX) :]
            return bcrypt.checkpw(_prehash(password), stored.encode("utf-8"))
        # Legacy hash from before the pre-hash change.
        return bcrypt.checkpw(
            password.encode("utf-8")[:_BCRYPT_MAX_BYTES], hashed.encode("utf-8")
        )
    except ValueError:
        return False


def needs_rehash(hashed: str) -> bool:
    """True when a stored hash predates the bcrypt-sha256 construction."""
    return bool(hashed) and not hashed.startswith(_BCRYPT_SHA256_PREFIX)


# --- API keys ---------------------------------------------------------


def generate_api_key() -> tuple[str, str, str]:
    """Return ``(plaintext, visible_prefix, digest)`` for a new key.

    The plaintext is returned to the caller exactly once; only ``digest`` is
    stored.
    """
    body = secrets.token_urlsafe(32)
    plaintext = f"{API_KEY_PREFIX}_{body}"
    return plaintext, plaintext[:12], hash_api_key(plaintext)


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def constant_time_equals(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


# --- JWTs -------------------------------------------------------------


def create_access_token(
    subject: str,
    *,
    secret_key: str,
    algorithm: str = "HS256",
    expires_minutes: int = 60,
    extra_claims: dict[str, Any] | None = None,
    issuer: str | None = None,
) -> tuple[str, datetime]:
    now = datetime.now(tz=timezone.utc)
    expires_at = now + timedelta(minutes=expires_minutes)
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid.uuid4().hex,
        "type": "access",
    }
    if issuer:
        payload["iss"] = issuer
    if extra_claims:
        payload.update(extra_claims)
    token = jwt.encode(payload, secret_key, algorithm=algorithm)
    return token, expires_at


def decode_access_token(
    token: str,
    *,
    secret_key: str,
    algorithm: str = "HS256",
    issuer: str | None = None,
) -> dict[str, Any]:
    try:
        payload = jwt.decode(
            token,
            secret_key,
            algorithms=[algorithm],
            options={"require": ["exp", "sub"]},
            issuer=issuer,
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Access token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid access token") from exc
    if payload.get("type") != "access":
        raise UnauthorizedError("Invalid token type")
    return payload
