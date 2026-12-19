import time

import jwt
import pytest

from app.core.errors import UnauthorizedError
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

SECRET = "unit-test-secret-key-0123456789"


def test_password_hash_is_not_reversible_and_verifies():
    hashed = hash_password("correct horse battery")
    assert hashed != "correct horse battery"
    assert verify_password("correct horse battery", hashed)
    assert not verify_password("wrong password", hashed)


def test_same_password_hashes_differently():
    assert hash_password("same-password") != hash_password("same-password")


def test_token_round_trip_carries_subject_and_claims():
    token, expires_at = create_access_token(
        "usr_123", secret_key=SECRET, expires_minutes=5, extra_claims={"role": "user"}
    )
    payload = decode_access_token(token, secret_key=SECRET)
    assert payload["sub"] == "usr_123"
    assert payload["role"] == "user"
    assert expires_at.timestamp() == pytest.approx(payload["exp"], abs=1)


def test_expired_token_is_rejected():
    token, _ = create_access_token("usr_1", secret_key=SECRET, expires_minutes=-1)
    with pytest.raises(UnauthorizedError):
        decode_access_token(token, secret_key=SECRET)


def test_token_signed_with_another_key_is_rejected():
    token, _ = create_access_token("usr_1", secret_key="other-key-0123456789")
    with pytest.raises(UnauthorizedError):
        decode_access_token(token, secret_key=SECRET)


def test_unsigned_token_is_rejected():
    forged = jwt.encode({"sub": "usr_1", "exp": int(time.time()) + 60}, "", algorithm="none")
    with pytest.raises(UnauthorizedError):
        decode_access_token(forged, secret_key=SECRET)
