"""Phase 6 security behaviour, end to end through the API.

These tests exist because each one covers a problem found while auditing the
Phase 1-5 code, not a restatement of a checklist:

* provider and model inventory answered without a token,
* passwords longer than 72 bytes silently truncated by bcrypt,
* no way to authenticate a script except a JWT that expires,
* no administrator role at all, so nothing was restricted,
* no record of who signed in, failed to sign in, or created a key,
* no limit on request bodies,
* no token on the Prometheus endpoint.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings


def _register(client: TestClient, email: str, password: str = "password123") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register", json={"email": email, "password": password}
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _promote(settings, email: str) -> None:
    """Set a user's role directly, the way an operator would."""
    from sqlalchemy import select  # noqa: PLC0415

    from app.database.models import User  # noqa: PLC0415
    from app.database.session import Database  # noqa: PLC0415

    async def run() -> None:
        database = Database(settings)
        async with database.session_factory() as session:
            user = await session.scalar(select(User).where(User.email == email))
            assert user is not None
            user.role = "admin"
            await session.commit()
        await database.dispose()

    asyncio.run(run())


# --- anonymous access -------------------------------------------------


def test_provider_endpoints_require_a_token(client):
    for path in ("/api/v1/models", "/api/v1/providers", "/api/v1/providers/health"):
        assert client.get(path).status_code == 401, path


def test_provider_endpoints_work_with_a_token(client, auth_headers):
    assert client.get("/api/v1/providers/health", headers=auth_headers).status_code == 200


# --- API keys ---------------------------------------------------------


def test_api_key_round_trip(client, auth_headers):
    created = client.post(
        "/api/v1/auth/keys", json={"name": "ci"}, headers=auth_headers
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["key"].startswith("isk_")
    assert body["prefix"] == body["key"][:12]

    # The key authenticates on its own, with no JWT.
    me = client.get("/api/v1/auth/me", headers={"X-API-Key": body["key"]})
    assert me.status_code == 200
    assert me.json()["email"] == "tester@example.com"

    # And as a bearer token, which is what OpenAI-style clients send.
    me_bearer = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {body['key']}"}
    )
    assert me_bearer.status_code == 200

    # The key is never returned again.
    listing = client.get("/api/v1/auth/keys", headers=auth_headers).json()
    assert all("key" not in item for item in listing)
    assert listing[0]["prefix"] == body["prefix"]


def test_revoked_api_key_stops_working(client, auth_headers):
    created = client.post("/api/v1/auth/keys", json={"name": "temp"}, headers=auth_headers).json()
    key_id = created["id"]
    revoked = client.delete(f"/api/v1/auth/keys/{key_id}", headers=auth_headers)
    assert revoked.status_code == 200
    assert revoked.json()["revoked_at"] is not None
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": created["key"]}).status_code == 401


def test_api_key_cannot_read_another_users_data(client, auth_headers):
    created = client.post("/api/v1/auth/keys", json={"name": "a"}, headers=auth_headers).json()
    other = _register(client, "other@example.com")
    conversation = client.post(
        "/api/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello there"}]},
        headers=other,
    )
    assert conversation.status_code == 200
    conversation_id = conversation.json()["conversation_id"]

    response = client.get(
        f"/api/v1/conversations/{conversation_id}", headers={"X-API-Key": created["key"]}
    )
    assert response.status_code == 404


def test_unknown_api_key_is_rejected(client):
    assert client.get(
        "/api/v1/auth/me", headers={"X-API-Key": "isk_not-a-real-key-value"}
    ).status_code == 401


# --- RBAC -------------------------------------------------------------


def test_normal_user_cannot_reach_admin_routes(client, auth_headers):
    for path in ("/api/v1/admin/users", "/api/v1/admin/audit", "/api/v1/admin/stats"):
        assert client.get(path, headers=auth_headers).status_code == 403, path


def test_bootstrap_admin_is_promoted_and_can_read_the_audit_log(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        bootstrap_admin_email="root@example.com",
    )
    with TestClient(create_app(settings)) as client:
        admin = _register(client, "root@example.com")
        # The account exists now; promotion happens at the next startup.
    with TestClient(create_app(settings)) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "root@example.com", "password": "password123"},
        )
        assert login.status_code == 200
        assert login.json()["user"]["role"] == "admin"
        admin = {"Authorization": f"Bearer {login.json()['access_token']}"}
        users = client.get("/api/v1/admin/users", headers=admin)
        assert users.status_code == 200
        assert users.json()["total"] >= 1
        audit = client.get("/api/v1/admin/audit", headers=admin)
        assert audit.status_code == 200
        actions = {row["action"] for row in audit.json()["items"]}
        assert "auth.register" in actions
        assert "auth.login" in actions


def test_admin_cannot_disable_themselves(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        bootstrap_admin_email="root2@example.com",
    )
    with TestClient(create_app(settings)) as client:
        _register(client, "root2@example.com")
    with TestClient(create_app(settings)) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "root2@example.com", "password": "password123"},
        ).json()
        headers = {"Authorization": f"Bearer {login['access_token']}"}
        user_id = login["user"]["id"]
        response = client.patch(
            f"/api/v1/admin/users/{user_id}", json={"is_active": False}, headers=headers
        )
        assert response.status_code == 400


# --- audit trail ------------------------------------------------------


def test_failed_login_is_audited(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        bootstrap_admin_email="auditor@example.com",
    )
    with TestClient(create_app(settings)) as client:
        _register(client, "auditor@example.com")
    with TestClient(create_app(settings)) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "auditor@example.com", "password": "password123"},
        ).json()
        headers = {"Authorization": f"Bearer {login['access_token']}"}
        bad = client.post(
            "/api/v1/auth/login",
            json={"email": "auditor@example.com", "password": "wrong-password"},
        )
        assert bad.status_code == 401
        audit = client.get(
            "/api/v1/admin/audit?action=auth.login&outcome=failure", headers=headers
        ).json()
        assert audit["total"] >= 1
        detail = audit["items"][0]["detail"]
        assert detail["reason"] == "invalid_credentials"
        # The audit row records metadata, never the password.
        assert "wrong-password" not in str(detail)


def test_audit_detail_redacts_secrets():
    from app.core.audit import redact  # noqa: PLC0415

    cleaned = redact({"password": "hunter2", "nested": {"api_key": "isk_x"}, "ok": 1})
    assert cleaned["password"] == "[redacted]"
    assert cleaned["nested"]["api_key"] == "[redacted]"
    assert cleaned["ok"] == 1


# --- transport limits -------------------------------------------------


def test_oversized_body_is_refused(client, auth_headers):
    payload = {"messages": [{"role": "user", "content": "x" * (1_200_000)}]}
    response = client.post("/api/v1/chat/completions", json=payload, headers=auth_headers)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_security_headers_are_set(client):
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Request-ID"]


# --- metrics endpoint -------------------------------------------------


def test_metrics_endpoint_is_public_by_default(client):
    assert client.get("/metrics").status_code == 200


def test_metrics_endpoint_requires_its_token_when_configured(tmp_path, monkeypatch):
    from app.providers.simulation import SimulationProvider  # noqa: PLC0415
    from tests.support import MockProvider  # noqa: PLC0415

    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [MockProvider(), SimulationProvider(token_delay_seconds=0.0)],
    )
    settings = make_settings(
        tmp_path,
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        metrics_token="scrape-me",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics?token=wrong").status_code == 401
        ok = client.get("/metrics", headers={"Authorization": "Bearer scrape-me"})
        assert ok.status_code == 200
        assert "inferscale_requests_total" in ok.text


def test_production_refuses_a_short_secret_key(tmp_path):
    from app.core.config import Settings  # noqa: PLC0415

    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(
            environment="production",
            secret_key="too-short",
            database_url=f"sqlite+aiosqlite:///{tmp_path}/x.db",
            metrics_public=False,
        )


def test_production_refuses_an_open_metrics_endpoint(tmp_path):
    from app.core.config import Settings  # noqa: PLC0415

    with pytest.raises(ValueError, match="METRICS_TOKEN"):
        Settings(
            environment="production",
            secret_key="x" * 40,
            database_url=f"sqlite+aiosqlite:///{tmp_path}/x.db",
            metrics_public=True,
        )
