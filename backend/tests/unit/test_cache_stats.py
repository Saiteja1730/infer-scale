"""Cache counters: the arithmetic the dashboard depends on."""

from __future__ import annotations

import pytest

from app.cache.kv import MemoryKV
from app.cache.stats import CacheStats


@pytest.fixture
def stats() -> CacheStats:
    return CacheStats(MemoryKV(), prefix="test:cache")


@pytest.mark.asyncio
async def test_empty_stats_are_zero_not_none(stats):
    snapshot = await stats.snapshot()
    assert snapshot["hits"] == 0
    assert snapshot["misses"] == 0
    assert snapshot["hit_rate"] == 0.0
    assert snapshot["avg_semantic_similarity"] is None


@pytest.mark.asyncio
async def test_hit_rate_is_hits_over_lookups(stats):
    await stats.record_hit("exact", latency_saved_ms=100.0, lookup_ms=2.0)
    await stats.record_hit("semantic", similarity=0.95, latency_saved_ms=50.0, lookup_ms=12.0)
    await stats.record_miss(lookup_ms=8.0)
    await stats.record_miss(lookup_ms=8.0)
    snapshot = await stats.snapshot()
    assert snapshot["exact_hits"] == 1
    assert snapshot["semantic_hits"] == 1
    assert snapshot["lookups"] == 4
    assert snapshot["hit_rate"] == 0.5
    assert snapshot["latency_saved_ms"] == 150.0
    assert snapshot["avg_lookup_ms"] == 7.5


@pytest.mark.asyncio
async def test_bypasses_are_counted_separately_from_misses(stats):
    await stats.record_bypass("sensitive")
    await stats.record_bypass("dynamic")
    await stats.record_bypass("dynamic")
    snapshot = await stats.snapshot()
    assert snapshot["misses"] == 0
    assert snapshot["lookups"] == 0
    assert snapshot["bypasses"] == 3
    assert snapshot["bypass_reasons"] == {"dynamic": 2, "sensitive": 1}
    # A guard that keeps traffic out must not read as a cache that missed.
    assert snapshot["hit_rate"] == 0.0
    assert snapshot["coverage"] == 0.0


@pytest.mark.asyncio
async def test_coverage_reports_how_much_traffic_the_cache_saw(stats):
    await stats.record_hit("exact")
    await stats.record_miss()
    await stats.record_bypass("sensitive")
    await stats.record_bypass("sensitive")
    snapshot = await stats.snapshot()
    assert snapshot["coverage"] == 0.5


@pytest.mark.asyncio
async def test_guard_rejections_are_broken_down_by_reason(stats):
    await stats.record_guard_rejection("numeric_mismatch")
    await stats.record_guard_rejection("numeric_mismatch")
    await stats.record_guard_rejection("negation_mismatch")
    snapshot = await stats.snapshot()
    assert snapshot["guard_rejections"] == 3
    assert snapshot["guard_rejection_reasons"] == {
        "numeric_mismatch": 2,
        "negation_mismatch": 1,
    }


@pytest.mark.asyncio
async def test_similarity_average_only_counts_scored_hits(stats):
    await stats.record_hit("semantic", similarity=0.90)
    await stats.record_hit("semantic", similarity=0.98)
    await stats.record_hit("exact")
    snapshot = await stats.snapshot()
    assert snapshot["avg_semantic_similarity"] == pytest.approx(0.94)


@pytest.mark.asyncio
async def test_stores_and_invalidations_are_counted(stats):
    await stats.record_store("exact")
    await stats.record_store("semantic")
    await stats.record_invalidation(3)
    snapshot = await stats.snapshot()
    assert snapshot["stores"] == {"exact": 1, "semantic": 1}
    assert snapshot["invalidations"] == 1
    assert snapshot["entries_invalidated"] == 3


@pytest.mark.asyncio
async def test_reset_clears_every_counter(stats):
    await stats.record_hit("exact")
    await stats.record_bypass("sensitive")
    await stats.reset()
    snapshot = await stats.snapshot()
    assert snapshot["hits"] == 0
    assert snapshot["bypasses"] == 0
    assert snapshot["bypass_reasons"] == {}


@pytest.mark.asyncio
async def test_counters_survive_a_shared_store(stats):
    """Counters live in the KV, so a second reader sees the same numbers."""
    other = CacheStats(stats.kv, prefix="test:cache")
    await stats.record_hit("exact")
    assert (await other.snapshot())["exact_hits"] == 1
