"""Cancellation exercised through the service, where timing is controllable."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.database.models import InferenceRequest, User
from app.database.session import Database
from app.inference.active import ActiveRequestRegistry
from app.inference.service import ChatService
from app.observability.metrics import MetricsStore
from app.providers.registry import ProviderRegistry
from app.providers.simulation import SimulationProvider
from app.schemas.chat import ChatMessageIn, ChatRequest
from tests.support import MockProvider


@pytest.fixture
async def service_env(tmp_path):
    settings = Settings(
        environment="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/svc.db",
        secret_key="k" * 32,
        provider_chain=["mock", "simulation"],
        provider_health_cache_seconds=0.0,
        max_output_tokens=200,
        log_level="WARNING",
        log_json=False,
    )
    database = Database(settings)
    await database.create_all()
    provider = MockProvider(
        reply=" ".join(f"token{i}" for i in range(80)), delay_seconds=0.01
    )
    registry = ProviderRegistry([provider, SimulationProvider(token_delay_seconds=0.0)], settings)
    active = ActiveRequestRegistry()
    service = ChatService(
        settings=settings,
        providers=registry,
        database=database,
        metrics=MetricsStore(),
        active=active,
    )
    async with database.session_factory() as session:
        user = User(email="svc@example.com", hashed_password="x", full_name="Svc")
        session.add(user)
        await session.commit()
        await session.refresh(user)
    yield service, active, database, user
    await database.dispose()


@pytest.mark.asyncio
async def test_cancel_mid_stream_stops_generation_and_records_status(service_env):
    service, active, database, user = service_env
    payload = ChatRequest(
        messages=[ChatMessageIn(role="user", content="tell me a long story")],
        provider="mock",
        max_tokens=200,
    )
    request_id = "req_cancel_0000000000000001"
    events: list[tuple[str, dict]] = []
    deltas = 0

    async for name, data in service.stream_events(
        user=user, payload=payload, request_id=request_id
    ):
        events.append((name, data))
        if name == "delta":
            deltas += 1
            if deltas == 3:
                assert active.cancel(request_id, user.id) is not None

    assert events[-1][0] == "cancelled"
    assert deltas < 80, "generation should stop early"
    assert events[-1][1]["finish_reason"] == "cancelled"

    async with database.session_factory() as session:
        row = await session.get(InferenceRequest, request_id)
        assert row is not None
        assert row.status == "cancelled"
        assert row.finish_reason == "cancelled"
        assert active.get(request_id) is None


@pytest.mark.asyncio
async def test_cancel_from_another_user_is_ignored(service_env):
    service, active, database, user = service_env
    payload = ChatRequest(
        messages=[ChatMessageIn(role="user", content="hi")], provider="mock", max_tokens=5
    )
    request_id = "req_cancel_0000000000000002"
    async for _ in service.stream_events(user=user, payload=payload, request_id=request_id):
        active.cancel(request_id, "usr_someone_else")

    async with database.session_factory() as session:
        row = await session.get(InferenceRequest, request_id)
        assert row.status == "completed"


@pytest.mark.asyncio
async def test_every_request_is_persisted_with_usage(service_env):
    service, active, database, user = service_env
    payload = ChatRequest(
        messages=[ChatMessageIn(role="user", content="short")], provider="mock", max_tokens=5
    )
    request_id = "req_complete_000000000000001"
    async for _ in service.stream_events(user=user, payload=payload, request_id=request_id):
        pass

    async with database.session_factory() as session:
        row = await session.get(InferenceRequest, request_id)
        assert row.status == "completed"
        assert row.prompt_tokens == 11
        assert row.completion_tokens == 5
        assert row.latency_ms is not None
        assert row.simulated is False
        rows = (await session.scalars(select(InferenceRequest))).all()
        assert len(rows) == 1
