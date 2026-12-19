"""Canonical cache keys.

A key has to change whenever an answer would change. So it covers the full
normalized message list, the system instructions, the generation parameters,
the model, any context documents, and the scope the answer may be reused in.

The digest is SHA-256 over a canonical JSON document: sorted keys, no
insignificant whitespace, explicit nulls. The same request therefore hashes the
same way on any process, and the key can be recomputed from the request alone,
without reading the cache.

Normalization is deliberately conservative. Whitespace and Unicode
compatibility differences are erased (`What  is\\nX?` and `What is X?` are the
same request). Letter case is not: `List` and `list` can mean different things
in code, and an exact cache should not guess.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.providers.base import GenerationParams

KEY_VERSION = "v1"

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)


def normalize_text(text: str) -> str:
    """Fold whitespace and Unicode differences, keep everything semantic."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(text.split())


def normalize_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = (message.get("role") or "").strip().lower()
        content = normalize_text(message.get("content") or "")
        if not role or not content:
            continue
        normalized.append({"role": role, "content": content})
    return normalized


def normalize_params(params: GenerationParams) -> dict[str, Any]:
    """Round the sampling knobs so float noise does not split a cache entry."""
    stop = [normalize_text(item) for item in (params.stop or []) if item and item.strip()]
    return {
        "temperature": round(float(params.temperature), 3),
        "top_p": round(float(params.top_p), 3),
        "max_tokens": int(params.max_tokens),
        "seed": None if params.seed is None else int(params.seed),
        "stop": stop,
    }


def sha256_hex(payload: str | bytes) -> str:
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hashlib.sha256(data).hexdigest()


def document_fingerprint(documents: Sequence[Any] | None) -> tuple[str, list[dict[str, str]]]:
    """Hash the documents a request is grounded in, and keep a readable summary.

    Two requests over different documents must never share an answer, so the
    document set is part of the key, part of the semantic-cache filter, and part
    of the validation step. Order is preserved: a different order is a
    different prompt.
    """
    if not documents:
        return sha256_hex("no-documents"), []
    entries: list[dict[str, str]] = []
    for index, document in enumerate(documents):
        content = getattr(document, "content", None)
        if content is None and isinstance(document, dict):
            content = document.get("content")
        title = getattr(document, "title", None)
        if title is None and isinstance(document, dict):
            title = document.get("title")
        identifier = getattr(document, "id", None)
        if identifier is None and isinstance(document, dict):
            identifier = document.get("id")
        normalized = normalize_text(content or "")
        entries.append(
            {
                "id": str(identifier) if identifier else f"doc-{index}",
                "title": normalize_text(title or ""),
                "digest": sha256_hex(normalized)[:32],
            }
        )
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_hex(canonical), entries


def system_fingerprint(messages: Sequence[dict[str, str]]) -> str:
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    return sha256_hex("\n\n".join(system_parts))


@dataclass(slots=True)
class CacheKey:
    """A request's identity in the cache, plus the parts it was built from."""

    digest: str
    scope: str
    model: str
    messages_hash: str
    system_hash: str
    context_hash: str
    params_hash: str
    query_text: str
    turn_depth: int
    documents: list[dict[str, str]] = field(default_factory=list)
    version: str = KEY_VERSION

    @property
    def short(self) -> str:
        return self.digest[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "digest": self.digest,
            "short": self.short,
            "scope": self.scope,
            "model": self.model,
            "messages_hash": self.messages_hash,
            "system_hash": self.system_hash,
            "context_hash": self.context_hash,
            "params_hash": self.params_hash,
            "query_text": self.query_text,
            "turn_depth": self.turn_depth,
            "documents": self.documents,
        }


def build_cache_key(
    *,
    scope: str,
    model: str,
    messages: Iterable[dict[str, str]],
    params: GenerationParams,
    documents: Sequence[Any] | None = None,
    turn_depth: int = 0,
    query_text: str = "",
    version: str = KEY_VERSION,
) -> CacheKey:
    normalized_messages = normalize_messages(messages)
    normalized_params = normalize_params(params)
    context_hash, document_entries = document_fingerprint(documents)
    query = normalize_text(query_text) or _last_user_message(normalized_messages)

    canonical = {
        "version": version,
        "scope": scope,
        "model": (model or "").strip().lower(),
        "messages": normalized_messages,
        "params": normalized_params,
        "context": document_entries,
    }
    digest = sha256_hex(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )
    return CacheKey(
        digest=digest,
        scope=scope,
        model=(model or "").strip().lower(),
        messages_hash=sha256_hex(
            json.dumps(normalized_messages, sort_keys=True, separators=(",", ":"))
        )[:32],
        system_hash=system_fingerprint(normalized_messages),
        context_hash=context_hash,
        params_hash=sha256_hex(
            json.dumps(normalized_params, sort_keys=True, separators=(",", ":"))
        )[:32],
        query_text=query,
        turn_depth=turn_depth,
        documents=document_entries,
        version=version,
    )


def _last_user_message(messages: Sequence[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message["role"] == "user":
            return message["content"]
    return messages[-1]["content"] if messages else ""
