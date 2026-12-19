"""Caching layer: exact (Redis) and semantic (Qdrant) response caches.

The cache is a stage in the request path, not a wrapper around a provider. A
request is analysed first (`guards`), keyed second (`keys`), looked up third
(`exact`, `semantic`), and only then handed to a provider. Everything a hit
serves carries the provenance of the request that produced it.

Imports stay lazy here on purpose: `app.cache.guards` and `app.cache.keys` are
imported by modules that must stay usable even when Redis or Qdrant is absent.
"""

from __future__ import annotations

from typing import Any

__all__ = ["CacheLayer", "CacheLookup", "CacheKey", "build_cache_key"]


def __getattr__(name: str) -> Any:
    if name in {"CacheLayer", "CacheLookup"}:
        from app.cache import layer  # noqa: PLC0415

        return getattr(layer, name)
    if name in {"CacheKey", "build_cache_key"}:
        from app.cache import keys  # noqa: PLC0415

        return getattr(keys, name)
    raise AttributeError(name)
