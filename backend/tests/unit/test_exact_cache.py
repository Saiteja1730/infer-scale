"""The exact cache: storage, TTL, indexes and invalidation."""

from __future__ import annotations

import time

import pytest

from app.cache.exact import CacheEntry, ExactCache
from app.cache.kv import MemoryKV


def make_entry(**overrides) -> CacheEntry:
    values = dict(
        key="a" * 64,
        kind="exact",
        scope="user:u1",
        query="What is the capital of France?",
        response="Paris.",
        model="qwen2.5:0.5b",
        provider="mock",
        simulated=False,
        usage={"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        latency_ms=412.5,
        created_at=time.time(),
        expires_at=time.time() + 60,
        params_hash="params",
        system_hash="system",
        context_hash="context",
    )
    values.update(overrides)
    return CacheEntry(**values)


@pytest.fixture
def cache() -> ExactCache:
    return ExactCache(MemoryKV(), prefix="test:cache", ttl_seconds=60)


@pytest.mark.asyncio
async def test_set_then_get_returns_the_answer_with_its_provenance(cache):
    entry = make_entry()
    assert await cache.set(entry) is True
    stored = await cache.get(entry.key)
    assert stored is not None
    assert stored.response == "Paris."
    assert stored.provider == "mock"
    assert stored.usage["completion_tokens"] == 2
    assert stored.latency_ms == 412.5
    assert stored.simulated is False


@pytest.mark.asyncio
async def test_a_missing_key_is_a_miss(cache):
    assert await cache.get("f" * 64) is None


@pytest.mark.asyncio
async def test_an_expired_entry_is_a_miss_and_is_cleaned_up(cache):
    entry = make_entry(expires_at=time.time() - 1)
    await cache.set(entry)
    assert await cache.get(entry.key) is None
    assert await cache.count("user:u1") == 0


@pytest.mark.asyncio
async def test_corrupt_values_are_dropped_not_served(cache):
    await cache.kv.set(cache.entry_key("b" * 64), "{not json")
    assert await cache.get("b" * 64) is None
    assert await cache.kv.get(cache.entry_key("b" * 64)) is None


@pytest.mark.asyncio
async def test_entries_are_scoped(cache):
    await cache.set(make_entry(key="a" * 64, scope="user:u1"))
    await cache.set(make_entry(key="b" * 64, scope="user:u2", conversation_id="conv_2"))
    mine = await cache.entries("user:u1")
    assert [entry.key for entry in mine] == ["a" * 64]
    assert await cache.count("user:u2") == 1


@pytest.mark.asyncio
async def test_invalidate_scope_removes_every_entry_and_the_index(cache):
    await cache.set(make_entry(key="a" * 64))
    await cache.set(make_entry(key="b" * 64, query="And Italy?"))
    removed = await cache.invalidate_scope("user:u1")
    assert removed == 2
    assert await cache.get("a" * 64) is None
    assert await cache.count("user:u1") == 0


@pytest.mark.asyncio
async def test_invalidate_conversation_leaves_other_entries_alone(cache):
    await cache.set(make_entry(key="a" * 64, conversation_id="conv_1"))
    await cache.set(make_entry(key="b" * 64, conversation_id="conv_2"))
    removed = await cache.invalidate_conversation("conv_1", scope="user:u1")
    assert removed == 1
    assert await cache.get("a" * 64) is None
    assert await cache.get("b" * 64) is not None


@pytest.mark.asyncio
async def test_delete_removes_the_entry_and_its_index_membership(cache):
    await cache.set(make_entry(key="a" * 64))
    assert await cache.delete("a" * 64, scope="user:u1") is True
    assert await cache.get("a" * 64) is None
    assert await cache.count("user:u1") == 0


@pytest.mark.asyncio
async def test_oversized_answers_are_not_stored():
    cache = ExactCache(MemoryKV(), prefix="test:cache", ttl_seconds=60, max_entry_bytes=200)
    assert await cache.set(make_entry(response="x" * 500)) is False
    assert await cache.count("user:u1") == 0


@pytest.mark.asyncio
async def test_touch_increments_hits_and_keeps_the_entry(cache):
    entry = make_entry()
    await cache.set(entry)
    entry.hits += 1
    await cache.touch(entry)
    stored = await cache.get(entry.key)
    assert stored is not None
    assert stored.hits == 1
    assert stored.ttl_remaining() > 0


@pytest.mark.asyncio
async def test_entries_are_listed_newest_first(cache):
    await cache.set(make_entry(key="a" * 64, created_at=time.time() - 100))
    await cache.set(make_entry(key="b" * 64, created_at=time.time()))
    entries = await cache.entries("user:u1")
    assert [entry.key for entry in entries] == ["b" * 64, "a" * 64]


def test_public_view_hides_the_full_answer_but_reports_its_size():
    entry = make_entry(response="x" * 500)
    view = entry.to_public_dict()
    assert view["response_chars"] == 500
    assert len(view["response_preview"]) < 500
    assert view["ttl_remaining_seconds"] > 0
