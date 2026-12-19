"""Phase 2 against the real infrastructure: Redis, Qdrant, and the real model.

Every other test in the suite runs on in-process stand-ins so it stays fast and
hermetic. This file is the opposite: it talks to a real Redis, a real Qdrant and
the real `all-MiniLM-L6-v2` embedder, and it skips (loudly) when they are not
running. It is what proves the shipped path, not a mock of it.
"""

from __future__ import annotations

import asyncio
import socket
import uuid

import pytest

pytestmark = pytest.mark.integration


def _reachable(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


REDIS_AVAILABLE = _reachable("localhost", 6379)
QDRANT_AVAILABLE = _reachable("localhost", 6333)

requires_redis = pytest.mark.skipif(not REDIS_AVAILABLE, reason="no Redis on localhost:6379")
requires_qdrant = pytest.mark.skipif(not QDRANT_AVAILABLE, reason="no Qdrant on localhost:6333")


async def _redis_client():
    from redis.asyncio import Redis

    client = Redis.from_url("redis://localhost:6379/0", decode_responses=True)
    await client.ping()
    return client


@pytest.fixture
async def redis_client():
    if not REDIS_AVAILABLE:
        pytest.skip("no Redis on localhost:6379")
    client = await _redis_client()
    yield client
    await client.aclose()


@pytest.fixture
async def unique_prefix():
    return f"test:infra:{uuid.uuid4().hex[:10]}"


# --- exact cache on real Redis --------------------------------------------


@requires_redis
@pytest.mark.asyncio
async def test_exact_cache_round_trip_on_real_redis(redis_client, unique_prefix):
    from app.cache.exact import CacheEntry, ExactCache
    from app.cache.kv import RedisKV

    cache = ExactCache(RedisKV(redis_client), prefix=unique_prefix, ttl_seconds=60)
    entry = CacheEntry(
        key=uuid.uuid4().hex + uuid.uuid4().hex,
        kind="exact",
        scope="user:infra",
        query="What is the capital of France?",
        response="Paris.",
        model="qwen2.5:0.5b",
        provider="mock",
        simulated=False,
        usage={"prompt_tokens": 8, "completion_tokens": 2},
        latency_ms=512.0,
    )
    assert await cache.set(entry) is True
    stored = await cache.get(entry.key)
    assert stored is not None and stored.response == "Paris."

    listed = await cache.entries("user:infra")
    assert [item.key for item in listed] == [entry.key]

    assert await cache.invalidate_scope("user:infra") == 1
    assert await cache.get(entry.key) is None


@requires_redis
@pytest.mark.asyncio
async def test_redis_ttl_actually_expires_the_entry(redis_client, unique_prefix):
    from app.cache.exact import CacheEntry, ExactCache
    from app.cache.kv import RedisKV

    cache = ExactCache(RedisKV(redis_client), prefix=unique_prefix, ttl_seconds=1)
    entry = CacheEntry(
        key=uuid.uuid4().hex + uuid.uuid4().hex,
        kind="exact",
        scope="user:ttl",
        query="Short lived?",
        response="Yes.",
        model="m",
        provider="mock",
        simulated=False,
    )
    await cache.set(entry, ttl_seconds=1)
    assert await cache.get(entry.key) is not None
    await asyncio.sleep(1.3)
    assert await cache.get(entry.key) is None
    await cache.invalidate_scope("user:ttl")


@requires_redis
@pytest.mark.asyncio
async def test_counters_are_shared_through_real_redis(redis_client, unique_prefix):
    from app.cache.kv import RedisKV
    from app.cache.stats import CacheStats

    first = CacheStats(RedisKV(redis_client), prefix=unique_prefix)
    second = CacheStats(RedisKV(redis_client), prefix=unique_prefix)
    await first.record_hit("semantic", similarity=0.97, latency_saved_ms=400.0, lookup_ms=11.0)
    await first.record_miss(lookup_ms=9.0)
    snapshot = await second.snapshot()
    assert snapshot["semantic_hits"] == 1
    assert snapshot["misses"] == 1
    assert snapshot["hit_rate"] == 0.5
    assert snapshot["backend"] == "redis"
    await first.reset()
    assert (await second.snapshot())["semantic_hits"] == 0


# --- semantic cache on real Qdrant + the real transformer ------------------


@pytest.fixture
async def real_embedder():
    from app.cache.embedding import build_embedder

    embedder = await build_embedder(
        backend="sentence-transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dim=384,
    )
    if embedder.is_fallback:
        pytest.skip(f"transformer unavailable: {embedder.status().get('fallback_reason')}")
    return embedder


@pytest.fixture
async def qdrant_store():
    if not QDRANT_AVAILABLE:
        pytest.skip("no Qdrant on localhost:6333")
    from app.cache.vector_store import QdrantVectorStore

    collection = f"infra_test_{uuid.uuid4().hex[:8]}"
    store = QdrantVectorStore(
        url="http://localhost:6333", api_key=None, collection=collection, dim=384
    )
    assert await store.connect() is True
    yield store
    try:
        await store._client.delete_collection(collection)  # noqa: SLF001 - test cleanup
    finally:
        await store.close()


@requires_qdrant
@pytest.mark.asyncio
async def test_qdrant_filters_keep_scopes_apart(qdrant_store, real_embedder):
    from app.cache.vector_store import VectorMatch

    vector = await real_embedder.embed("What is the capital of France?")
    payload = {
        "scope": "user:a",
        "model": "m",
        "params_hash": "p",
        "system_hash": "s",
        "context_hash": "c",
        "expires_at": 9_999_999_999.0,
        "key": "k1",
    }
    await qdrant_store.upsert(str(uuid.uuid4()), vector, payload)

    hit = await qdrant_store.search(
        vector,
        {"scope": "user:a", "model": "m", "params_hash": "p", "system_hash": "s", "context_hash": "c"},
        limit=3,
        now=1.0,
    )
    assert len(hit) == 1
    assert isinstance(hit[0], VectorMatch)
    assert hit[0].score > 0.99

    miss = await qdrant_store.search(
        vector,
        {"scope": "user:b", "model": "m", "params_hash": "p", "system_hash": "s", "context_hash": "c"},
        limit=3,
        now=1.0,
    )
    assert miss == []

    expired = await qdrant_store.search(
        vector,
        {"scope": "user:a", "model": "m", "params_hash": "p", "system_hash": "s", "context_hash": "c"},
        limit=3,
        now=9_999_999_999.0,
    )
    assert expired == []


@requires_qdrant
@pytest.mark.asyncio
async def test_semantic_cache_hits_a_paraphrase_and_refuses_a_changed_number(
    qdrant_store, real_embedder
):
    from app.cache.exact import CacheEntry
    from app.cache.guards import analyze_query
    from app.cache.semantic import SemanticCache

    cache = SemanticCache(
        embedder=real_embedder,
        store=qdrant_store,
        threshold=0.92,
        ttl_seconds=600,
        candidates=5,
        min_overlap=0.6,
    )
    question = "Refunds take 5 business days"
    entry = CacheEntry(
        key=uuid.uuid4().hex + uuid.uuid4().hex,
        kind="semantic",
        scope="user:sem",
        query=question,
        response="Refunds take 5 business days.",
        model="qwen2.5:0.5b",
        provider="mock",
        simulated=False,
        params_hash="p",
        system_hash="s",
        context_hash="c",
        usage={"prompt_tokens": 10, "completion_tokens": 4},
        latency_ms=900.0,
    )
    stored = await cache.store_entry(entry, analyze_query(question))
    assert stored is True
    assert await cache.count() == 1

    paraphrase = "Refunds usually take 5 business days"
    outcome = await cache.lookup(
        query_text=paraphrase,
        features=analyze_query(paraphrase),
        scope="user:sem",
        model="qwen2.5:0.5b",
        params_hash="p",
        system_hash="s",
        context_hash="c",
    )
    assert outcome.status == "hit", outcome.to_dict()
    assert outcome.entry is not None and outcome.entry.response == entry.response
    assert outcome.score is not None and outcome.score >= 0.92

    changed = "Refunds take 30 business days"
    refused = await cache.lookup(
        query_text=changed,
        features=analyze_query(changed),
        scope="user:sem",
        model="qwen2.5:0.5b",
        params_hash="p",
        system_hash="s",
        context_hash="c",
    )
    assert refused.status == "miss"
    assert refused.rejections
    # 0.93 similar and still refused: the number changed.
    assert refused.rejections[0]["score"] >= 0.92
    assert "numeric_mismatch" in {item["reason"] for item in refused.rejections}

    unrelated = "How do I bake sourdough bread?"
    other = await cache.lookup(
        query_text=unrelated,
        features=analyze_query(unrelated),
        scope="user:sem",
        model="qwen2.5:0.5b",
        params_hash="p",
        system_hash="s",
        context_hash="c",
    )
    assert other.status == "miss"

    flag = "The flag is not red"
    flag_entry = CacheEntry(
        key=uuid.uuid4().hex + uuid.uuid4().hex,
        kind="semantic",
        scope="user:sem",
        query=flag,
        response="Understood: not red.",
        model="qwen2.5:0.5b",
        provider="mock",
        simulated=False,
        params_hash="p",
        system_hash="s",
        context_hash="c",
    )
    assert await cache.store_entry(flag_entry, analyze_query(flag)) is True
    flipped = "The flag is red"
    negated = await cache.lookup(
        query_text=flipped,
        features=analyze_query(flipped),
        scope="user:sem",
        model="qwen2.5:0.5b",
        params_hash="p",
        system_hash="s",
        context_hash="c",
        threshold=0.85,
    )
    assert negated.status == "miss"
    assert "negation_mismatch" in {item["reason"] for item in negated.rejections}

    assert await cache.invalidate_scope("user:sem") >= 2
    assert await cache.count() == 0


# --- the whole gateway on the real stack -----------------------------------


@requires_redis
@requires_qdrant
@pytest.mark.asyncio
async def test_the_gateway_serves_both_kinds_of_hit_on_the_real_stack(tmp_path):
    from fastapi.testclient import TestClient

    from app.cache.embedding import build_embedder
    from app.main import create_app
    from app.providers.simulation import SimulationProvider
    from tests.conftest import make_settings
    from tests.support import MockProvider

    embedder = await build_embedder(
        backend="sentence-transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dim=384,
    )
    if embedder.is_fallback:
        pytest.skip(f"transformer unavailable: {embedder.status().get('fallback_reason')}")

    provider = MockProvider(reply="Paris is the capital of France.")
    collection = f"infra_gateway_{uuid.uuid4().hex[:8]}"
    prefix = f"test:gateway:{uuid.uuid4().hex[:8]}"
    settings = make_settings(
        tmp_path,
        environment="development",
        provider_chain=["mock", "simulation"],
        default_provider="mock",
        qdrant_collection=collection,
        cache_vector_backend="qdrant",
        cache_prefix=prefix,
        semantic_cache_threshold=0.92,
    )
    app = create_app(settings)
    app.state.settings = settings

    import app.main as main_module

    original_embedder_builder = main_module.build_embedder
    original_provider_builder = main_module.build_providers

    async def fixed_embedder(**_kwargs):
        return embedder

    main_module.build_embedder = fixed_embedder
    main_module.build_providers = lambda _settings: [
        provider,
        SimulationProvider(token_delay_seconds=0.0),
    ]
    try:
        with TestClient(app) as client:
            token = client.post(
                "/api/v1/auth/register",
                json={"email": "infra@example.com", "password": "password123"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            def ask(text: str) -> dict:
                response = client.post(
                    "/api/v1/chat/completions",
                    headers=headers,
                    json={"messages": [{"role": "user", "content": text}], "provider": "mock"},
                )
                assert response.status_code == 200, response.text
                return response.json()

            first = ask("What is the capital of France?")
            assert first["cache"]["hit"] is False
            assert provider.calls == 1

            exact = ask("What is the capital of France?")
            assert exact["cache"]["kind"] == "exact"
            assert provider.calls == 1

            semantic = ask("What's the capital city of France?")
            assert semantic["cache"]["kind"] == "semantic"
            assert semantic["cache"]["similarity"] >= 0.92
            assert provider.calls == 1

            stats = client.get("/api/v1/cache/stats", headers=headers).json()
            assert stats["exact_hits"] == 1
            assert stats["semantic_hits"] == 1
            assert stats["status"]["exact"]["backend"] == "redis"
            assert stats["status"]["semantic"]["backend"] == "qdrant"
            assert stats["status"]["semantic"]["store"]["ready"] is True
            assert stats["status"]["embedder"]["backend"] == "sentence-transformers"
            assert stats["status"]["semantic"]["points"] >= 1

            invalidated = client.post(
                "/api/v1/cache/invalidate", headers=headers, json={"scope": "all"}
            ).json()
            assert invalidated["exact_deleted"] >= 1
            assert invalidated["semantic_deleted"] >= 1

            after = ask("What is the capital of France?")
            assert after["cache"]["hit"] is False
            assert provider.calls == 2
    finally:
        main_module.build_embedder = original_embedder_builder
        main_module.build_providers = original_provider_builder
        import redis.asyncio as redis_asyncio

        client_redis = redis_asyncio.Redis.from_url(
            "redis://localhost:6379/0", decode_responses=True
        )
        keys = await client_redis.keys(f"{prefix}:*")
        if keys:
            await client_redis.delete(*keys)
        await client_redis.aclose()

        from qdrant_client import AsyncQdrantClient

        qdrant = AsyncQdrantClient(url="http://localhost:6333")
        try:
            await qdrant.delete_collection(collection)
        finally:
            await qdrant.close()
