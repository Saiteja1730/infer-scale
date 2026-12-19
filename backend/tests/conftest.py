from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("ENVIRONMENT", "test")

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.providers.simulation import SimulationProvider  # noqa: E402
from tests.support import MockProvider  # noqa: E402


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        environment="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/test.db",
        secret_key="test-secret-key-please-change-0123456789",
        rate_limit_enabled=True,
        rate_limit_requests=10_000,
        rate_limit_stream_requests=10_000,
        log_json=False,
        log_level="WARNING",
        provider_health_cache_seconds=0.0,
        # Cache backends for tests: in-process KV and an exact brute-force
        # vector store, with the hashing embedder so the suite never downloads
        # or loads a transformer. The real Redis/Qdrant/transformer path is
        # covered by tests/integration/test_cache_infra.py.
        cache_vector_backend="memory",
        embedding_backend="hashing",
        semantic_cache_threshold=0.995,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def mock_provider() -> MockProvider:
    return MockProvider()


@pytest.fixture
def settings(tmp_path, monkeypatch, mock_provider) -> Settings:
    monkeypatch.setattr(
        "app.main.build_providers",
        lambda _settings: [mock_provider, SimulationProvider(token_delay_seconds=0.0)],
    )
    return make_settings(tmp_path, provider_chain=["mock", "simulation"], default_provider="mock")


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def user_tokens(client) -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "tester@example.com", "password": "password123", "full_name": "Tester"},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
def auth_headers(user_tokens) -> dict[str, str]:
    return user_tokens
