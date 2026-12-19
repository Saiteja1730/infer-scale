"""Request orchestration: resolve a provider, stream it, record what happened.

This module owns the lifecycle both chat endpoints share:

    validate -> choose provider -> persist request -> stream -> persist result

Everything reported is measured: token counts come from the provider when the
provider reports them, latency is wall-clock, and `estimated` is set when a
number had to be derived locally.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.cache.layer import CacheLayer, CacheLookup
from app.core.config import Settings
from app.core.errors import (
    AppError,
    NotFoundError,
    PayloadTooLargeError,
    ProviderError,
    ProviderUnavailableError,
)
from app.core.logging import get_logger
from app.database.models import Conversation, InferenceRequest, Message, User
from app.database.session import Database
from app.inference.active import ActiveRequest, ActiveRequestRegistry
from app.inference.tokens import estimate_messages_tokens, estimate_tokens
from app.observability.metrics import MetricsStore
from app.observability.tracing import TraceStore, trace_store
from app.providers.base import GenerationParams, Usage
from app.providers.registry import Candidate, ProviderRegistry
from app.routing.models import architecture_for
from app.routing.router import ModelRouter, RoutingDecision
from app.scheduling.admission import AdmissionRequest
from app.scheduling.scheduler import RequestScheduler, SchedulerTicket
from app.schemas.chat import CacheInfoOut, ChatRequest, ChatResponse, ContextDocumentIn

log = get_logger("app.inference.service")

EventKind = Literal["provider", "delta", "usage", "done"]


@dataclass(slots=True)
class GenerationEvent:
    kind: EventKind
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    candidate: Candidate | None = None
    fallback_from: str | None = None


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _chunk_text(text: str, words_per_chunk: int = 4) -> list[str]:
    """Split a cached answer into stream-sized pieces.

    Cached text is replayed as several deltas rather than one blob so a client
    renders it the same way it renders a live generation, and so cancelling a
    replayed answer behaves like cancelling a real one.
    """
    words = text.split(" ")
    chunks: list[str] = []
    for index in range(0, len(words), words_per_chunk):
        piece = " ".join(words[index : index + words_per_chunk])
        if index + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks or [""]


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        providers: ProviderRegistry,
        database: Database,
        metrics: MetricsStore,
        active: ActiveRequestRegistry,
        cache: CacheLayer | None = None,
        router: ModelRouter | None = None,
        scheduler: RequestScheduler | None = None,
        traces: TraceStore | None = None,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.db = database
        self.metrics = metrics
        self.active = active
        self.cache = cache
        self.router = router
        self.scheduler = scheduler
        self.traces = traces if traces is not None else trace_store

    # ------------------------------------------------------------------
    # preparation
    # ------------------------------------------------------------------
    def build_messages(self, payload: ChatRequest) -> list[dict[str, str]]:
        messages = [{"role": m.role, "content": m.content} for m in payload.messages]
        if payload.system_prompt and not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": payload.system_prompt})
        if payload.context:
            messages.insert(
                1 if messages and messages[0]["role"] == "system" else 0,
                {"role": "system", "content": self._context_block(payload.context)},
            )
        return messages

    @staticmethod
    def _context_block(documents: list[ContextDocumentIn]) -> str:
        """Ground the prompt in the supplied documents, in the order given."""
        parts = [
            "Answer from the context documents below. If they do not cover the "
            "question, say so instead of guessing."
        ]
        for index, document in enumerate(documents):
            title = document.title or document.id or f"Document {index + 1}"
            parts.append(f"### {title}\n{document.content}")
        return "\n\n".join(parts)

    @staticmethod
    def _turn_depth(messages: list[dict[str, str]]) -> int:
        """Assistant turns already in the prompt: 0 means a fresh question."""
        return sum(1 for message in messages if message["role"] == "assistant")

    @staticmethod
    def _query_text(messages: list[dict[str, str]]) -> str:
        for message in reversed(messages):
            if message["role"] == "user":
                return message["content"]
        return messages[-1]["content"] if messages else ""

    def _apply_limits(
        self, payload: ChatRequest, messages: list[dict[str, str]]
    ) -> tuple[int, int]:
        prompt_tokens = estimate_messages_tokens(messages)
        if prompt_tokens > self.settings.max_input_tokens:
            raise PayloadTooLargeError(
                f"Prompt is about {prompt_tokens} tokens; the limit is "
                f"{self.settings.max_input_tokens}",
                details={"estimated_prompt_tokens": prompt_tokens},
            )
        requested = payload.max_tokens or self.settings.max_output_tokens
        return min(requested, self.settings.max_output_tokens), prompt_tokens

    async def _cache_lookup(
        self,
        *,
        user: User,
        payload: ChatRequest,
        messages: list[dict[str, str]],
        params: GenerationParams,
        prompt_tokens: int,
        model: str,
    ) -> CacheLookup | None:
        """Consult the cache. Never raises: a cache fault must not fail a request."""
        if self.cache is None:
            return None
        try:
            return await self.cache.lookup(
                user_id=user.id,
                model=model,
                messages=messages,
                params=params,
                documents=payload.context,
                turn_depth=self._turn_depth(messages),
                prompt_tokens=prompt_tokens,
                query_text=self._query_text(messages),
                enabled=self.settings.cache_enabled and payload.cache is not False,
            )
        except Exception:  # noqa: BLE001
            log.exception("cache_lookup_failed")
            return None

    @staticmethod
    def _cache_info(lookup: CacheLookup | None) -> CacheInfoOut | None:
        if lookup is None:
            return None
        payload = lookup.to_dict()
        entry = lookup.entry
        usage = (entry.usage if entry else {}) or {}
        return CacheInfoOut(
            hit=lookup.hit,
            kind=lookup.kind,
            cacheable=lookup.cacheable,
            exact=lookup.exact_status,
            semantic=lookup.semantic_status,
            semantic_reason=lookup.semantic_reason,
            bypass_reason=lookup.bypass_reason,
            bypass_reasons=list(lookup.bypass_reasons),
            similarity=payload.get("similarity"),
            threshold=lookup.threshold,
            lookup_ms=lookup.lookup_ms,
            key=lookup.key.digest if lookup.key else None,
            scope=lookup.scope,
            saved_prompt_tokens=int(usage.get("prompt_tokens") or 0) if lookup.hit else 0,
            saved_completion_tokens=int(usage.get("completion_tokens") or 0) if lookup.hit else 0,
            age_seconds=(payload.get("entry") or {}).get("age_seconds") if lookup.hit else None,
            ttl_remaining_seconds=(payload.get("entry") or {}).get("ttl_remaining_seconds")
            if lookup.hit
            else None,
            validation=lookup.validation,
        )

    # ------------------------------------------------------------------
    # routing and admission
    # ------------------------------------------------------------------
    async def _route(
        self,
        *,
        payload: ChatRequest,
        messages: list[dict[str, str]],
        prompt_tokens: int,
        output_tokens: int,
        candidates: list[Candidate],
    ) -> RoutingDecision | None:
        """Ask the router what to run and why. Never fails a request."""
        if self.router is None:
            return None
        concurrency = 1
        queue_length = 0
        if self.scheduler is not None:
            snapshot = self.scheduler.snapshot()
            concurrency = max(1, snapshot["active_count"] + 1)
            queue_length = snapshot["queue_depth"]
        context_tokens = sum(
            estimate_tokens(document.content) for document in (payload.context or [])
        )
        pinned = bool(payload.model) or (
            bool(payload.provider) and payload.provider not in ("auto", "any")
        )
        # When the caller pinned a provider or model, the router evaluates only
        # that candidate: it explains the pin instead of overriding it.
        considered = candidates[:1] if pinned else candidates
        try:
            return await self.router.decide(
                messages=messages,
                prompt_tokens=prompt_tokens,
                context_tokens=context_tokens,
                output_tokens=output_tokens,
                candidates=considered,
                concurrency=concurrency,
                queue_length=queue_length,
                cache_status="miss",
                pinned=pinned,
                requested_provider=payload.provider,
                requested_model=payload.model,
            )
        except Exception:  # noqa: BLE001 - routing must never fail a request
            log.exception("routing_failed")
            return None

    @staticmethod
    def _reorder_candidates(
        candidates: list[Candidate], routing: RoutingDecision
    ) -> list[Candidate]:
        """Put the routed model first, keeping the rest as fallbacks."""
        chosen = routing.chosen
        ordered = [
            candidate
            for candidate in candidates
            if candidate.provider.name == chosen.provider and candidate.model == chosen.model
        ]
        ordered += [candidate for candidate in candidates if candidate not in ordered]
        return ordered

    def _admission_request(
        self,
        routing: RoutingDecision,
        *,
        request_id: str,
        user: User,
        payload: ChatRequest,
        prompt_tokens: int,
        output_tokens: int,
        candidates: list[Candidate],
    ) -> AdmissionRequest:
        alternatives: list[tuple[str, str, int]] = []
        for plan in routing.alternatives:
            alternatives.append((plan.provider, plan.model, plan.kv_bytes))
        return AdmissionRequest(
            request_id=request_id,
            user_id=user.id,
            model=routing.chosen.model,
            provider=routing.chosen.provider,
            estimated_prompt_tokens=prompt_tokens,
            estimated_output_tokens=output_tokens,
            kv_cache_bytes=routing.kv_cache_bytes,
            priority=payload.priority,
            cache_status="miss",
            estimated_total_ms=routing.latency.total_ms,
            alternatives=alternatives,
        )

    async def _admit(
        self,
        routing: RoutingDecision | None,
        *,
        request_id: str,
        user: User,
        payload: ChatRequest,
        prompt_tokens: int,
        output_tokens: int,
        candidates: list[Candidate],
        holder: dict[str, Any] | None = None,
    ) -> SchedulerTicket | None:
        """Take an inference slot, waiting in the queue if that is the decision."""
        if self.scheduler is None or routing is None:
            return None
        admission = self._admission_request(
            routing,
            request_id=request_id,
            user=user,
            payload=payload,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            candidates=candidates,
        )
        ticket = await self.scheduler.acquire(admission)
        if holder is not None:
            holder["ticket"] = ticket
        return ticket

    @staticmethod
    def _routing_kwargs(
        routing: RoutingDecision | None, ticket: SchedulerTicket | None
    ) -> dict[str, Any]:
        if routing is None:
            return {}
        return {
            "complexity": routing.complexity.label,
            "complexity_confidence": routing.complexity.confidence,
            "complexity_mode": routing.complexity.mode,
            "routing_mode": routing.mode,
            "admission_decision": ticket.decision if ticket is not None else None,
            "priority": ticket.priority if ticket is not None else None,
            "queue_wait_ms": ticket.queued_ms if ticket is not None else None,
            "kv_cache_bytes": routing.kv_cache_bytes,
            "estimated_total_ms": routing.latency.total_ms,
            "routing_decision": routing.to_dict(),
        }

    async def _conversation(
        self, session: AsyncSession, user: User, payload: ChatRequest
    ) -> Conversation:
        if payload.conversation_id:
            conversation = await session.get(Conversation, payload.conversation_id)
            if conversation is None or conversation.user_id != user.id:
                raise NotFoundError("Conversation not found")
            return conversation
        first_user = next(m.content for m in payload.messages if m.role == "user")
        title = first_user.strip().splitlines()[0][:80] or "New conversation"
        conversation = Conversation(user_id=user.id, title=title)
        session.add(conversation)
        await session.flush()
        return conversation

    async def preflight(self, user: User, payload: ChatRequest) -> None:
        """Validate everything that can be validated before the stream opens.

        Doing this first means a bad request gets a real HTTP status code
        instead of a 200 with an error event inside the stream.
        """
        messages = self.build_messages(payload)
        self._apply_limits(payload, messages)
        await self.providers.candidates(payload.provider, payload.model)
        if payload.conversation_id:
            async with self.db.session_factory() as session:
                conversation = await session.get(Conversation, payload.conversation_id)
                if conversation is None or conversation.user_id != user.id:
                    raise NotFoundError("Conversation not found")

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------
    async def generate(
        self,
        *,
        candidates: list[Candidate],
        messages: list[dict[str, str]],
        params: GenerationParams,
        cancel_event: asyncio.Event,
        deadline: float,
    ) -> AsyncIterator[GenerationEvent]:
        """Yield generation events, falling back if a provider fails early."""
        last_error: AppError | None = None
        for index, candidate in enumerate(candidates):
            produced_any = False
            fallback_from = candidate.fallback_from or (
                candidates[0].provider.name if index > 0 else None
            )
            try:
                yield GenerationEvent(
                    kind="provider", candidate=candidate, fallback_from=fallback_from
                )
                async for chunk in candidate.provider.stream(
                    model=candidate.model,
                    messages=messages,
                    params=params,
                    cancel_event=cancel_event,
                ):
                    if cancel_event.is_set():
                        break
                    if time.monotonic() > deadline:
                        raise ProviderError(
                            "Generation timed out",
                            details={
                                "provider": candidate.provider.name,
                                "timeout_s": self.settings.provider_timeout_seconds,
                            },
                        )
                    if chunk.type == "delta":
                        produced_any = True
                        yield GenerationEvent(kind="delta", text=chunk.text)
                    elif chunk.type == "usage":
                        yield GenerationEvent(kind="usage", usage=chunk.usage)
                    elif chunk.type == "done":
                        yield GenerationEvent(
                            kind="done", finish_reason=chunk.finish_reason or "stop"
                        )
                        return
                yield GenerationEvent(
                    kind="done",
                    finish_reason="cancelled" if cancel_event.is_set() else "stop",
                )
                return
            except (ProviderUnavailableError, ProviderError) as exc:
                last_error = exc
                log.warning(
                    "provider_failed",
                    extra={
                        "provider": candidate.provider.name,
                        "model": candidate.model,
                        "produced_output": produced_any,
                        "error": exc.message,
                    },
                )
                if produced_any or index == len(candidates) - 1:
                    raise
                continue
        if last_error is not None:
            raise last_error
        raise ProviderUnavailableError("No provider produced a response")

    # ------------------------------------------------------------------
    # streaming endpoint support
    # ------------------------------------------------------------------
    async def stream_events(
        self,
        *,
        user: User,
        payload: ChatRequest,
        request_id: str,
        is_disconnected=None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """SSE events: scheduled?, meta, delta*, usage?, then done | cancelled | error.

        The slot is released however this generator ends, including when the
        client disconnects and the generator is closed early.
        """
        holder: dict[str, Any] = {"ticket": None, "tokens": 0}
        try:
            async for item in self._stream_events(
                user=user,
                payload=payload,
                request_id=request_id,
                is_disconnected=is_disconnected,
                holder=holder,
            ):
                yield item
        finally:
            await self._release_slot(holder)

    async def _release_slot(self, holder: dict[str, Any]) -> None:
        ticket = holder.get("ticket")
        if ticket is not None and self.scheduler is not None:
            await self.scheduler.release(ticket, tokens=int(holder.get("tokens") or 0))
            holder["ticket"] = None

    async def _stream_events(
        self,
        *,
        user: User,
        payload: ChatRequest,
        request_id: str,
        is_disconnected=None,
        holder: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        messages = self.build_messages(payload)
        max_tokens, prompt_tokens_estimate = self._apply_limits(payload, messages)
        params = GenerationParams(
            temperature=payload.temperature,
            top_p=payload.top_p,
            max_tokens=max_tokens,
            seed=payload.seed,
        )
        candidates = await self.providers.candidates(payload.provider, payload.model)
        with self.traces.span(request_id, "routing") as span:
            routing = await self._route(
                payload=payload,
                messages=messages,
                prompt_tokens=prompt_tokens_estimate,
                output_tokens=max_tokens,
                candidates=candidates,
            )
            span.attributes.update(
                {
                    "enabled": routing is not None,
                    "tier": routing.target_tier if routing is not None else None,
                    "pinned": routing.pinned if routing is not None else None,
                    "complexity": (
                        routing.complexity.label if routing is not None else None
                    ),
                }
            )
        if routing is not None:
            self.metrics.record_routing(
                tier=routing.target_tier,
                reason="pinned" if routing.pinned else routing.complexity.label,
            )
        if routing is not None and not routing.pinned:
            candidates = self._reorder_candidates(candidates, routing)
        primary = candidates[0]

        with self.traces.span(request_id, "cache_lookup") as span:
            lookup = await self._cache_lookup(
                user=user,
                payload=payload,
                messages=messages,
                params=params,
                prompt_tokens=prompt_tokens_estimate,
                model=primary.model,
            )
            span.attributes.update(
                {
                    "hit": bool(lookup.hit) if lookup is not None else None,
                    "kind": lookup.kind if lookup is not None else None,
                    "bypass_reason": (
                        lookup.bypass_reason if lookup is not None else None
                    ),
                }
            )
        self.metrics.record_cache_event(
            "hit"
            if lookup is not None and lookup.hit
            else ("bypass" if lookup is not None and lookup.bypass_reason else "miss")
        )
        if lookup is not None and lookup.hit and lookup.entry is not None:
            async for item in self._stream_cache_hit(
                user=user,
                payload=payload,
                request_id=request_id,
                lookup=lookup,
                max_tokens=max_tokens,
                prompt_tokens_estimate=prompt_tokens_estimate,
                is_disconnected=is_disconnected,
            ):
                yield item
            return
        cache_info = lookup.to_dict() if lookup is not None else None

        with self.traces.span(request_id, "admission") as span:
            ticket = await self._admit(
                routing,
                request_id=request_id,
                user=user,
                payload=payload,
                prompt_tokens=prompt_tokens_estimate,
                output_tokens=max_tokens,
                candidates=candidates,
                holder=holder,
            )
            span.attributes.update(
                {
                    "decision": ticket.decision if ticket is not None else "unmanaged",
                    "queue_wait_ms": (
                        round(ticket.queued_ms, 1) if ticket is not None and ticket.queued_ms else 0
                    ),
                    "priority": ticket.priority if ticket is not None else None,
                }
            )
        if ticket is not None and ticket.queued_ms:
            yield (
                "scheduled",
                {
                    "request_id": request_id,
                    "decision": ticket.decision,
                    "queue_wait_ms": round(ticket.queued_ms, 1),
                    "priority": ticket.priority,
                    "reasons": ticket.reasons,
                },
            )

        async with self.db.session_factory() as session:
            conversation = await self._conversation(session, user, payload)
            record = InferenceRequest(
                id=request_id,
                user_id=user.id,
                conversation_id=conversation.id,
                provider=primary.provider.name,
                model=primary.model,
                simulated=primary.simulated,
                status="streaming",
                streamed=True,
                **self._routing_kwargs(routing, ticket),
                cache_bypass_reason=lookup.bypass_reason if lookup is not None else None,
                parameters={
                    "temperature": params.temperature,
                    "top_p": params.top_p,
                    "max_tokens": params.max_tokens,
                    "seed": params.seed,
                    "requested_provider": payload.provider,
                    "requested_model": payload.model,
                },
            )
            session.add(record)
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=payload.messages[-1].content,
                    token_count=prompt_tokens_estimate,
                    request_id=request_id,
                )
            )
            await session.commit()

            active = self.active.register(
                ActiveRequest(
                    id=request_id,
                    user_id=user.id,
                    provider=primary.provider.name,
                    model=primary.model,
                    simulated=primary.simulated,
                    streamed=True,
                )
            )
            self.metrics.request_started()
            started = time.monotonic()
            deadline = started + self.settings.provider_timeout_seconds
            text_parts: list[str] = []
            usage: Usage | None = None
            finish_reason = "stop"
            ttft_ms: float | None = None
            current = primary
            fallback_from: str | None = primary.fallback_from
            cancelled = False
            errored: AppError | None = None
            status = "completed"

            def meta_payload() -> dict[str, Any]:
                return {
                    "request_id": request_id,
                    "provider": current.provider.name,
                    "provider_label": current.provider.label,
                    "model": current.model,
                    "simulated": current.simulated,
                    "fallback_from": fallback_from,
                    "conversation_id": conversation.id,
                    "created_at": _utcnow().isoformat(),
                    "temperature": params.temperature,
                    "top_p": params.top_p,
                    "max_tokens": params.max_tokens,
                    "prompt_tokens_estimated": prompt_tokens_estimate,
                    "cache": cache_info,
                    "routing": routing.to_dict() if routing is not None else None,
                }

            yield ("meta", meta_payload())

            try:
                chunk_index = 0
                async for event in self.generate(
                    candidates=candidates,
                    messages=messages,
                    params=params,
                    cancel_event=active.cancel_event,
                    deadline=deadline,
                ):
                    if event.kind == "provider" and event.candidate is not None:
                        if event.candidate.provider.name != current.provider.name:
                            current = event.candidate
                            fallback_from = event.fallback_from
                            record.provider = current.provider.name
                            record.model = current.model
                            record.simulated = current.simulated
                            yield ("meta", meta_payload())
                        continue
                    if event.kind == "delta":
                        chunk_index += 1
                        if ttft_ms is None:
                            ttft_ms = round((time.monotonic() - started) * 1000, 2)
                            active.first_token_at = time.monotonic()
                        text_parts.append(event.text)
                        yield ("delta", {"text": event.text})
                        if chunk_index % 20 == 0:
                            if active.cancelled:
                                cancelled = True
                                break
                            if is_disconnected is not None:
                                try:
                                    if await is_disconnected():
                                        active.cancel_event.set()
                                        cancelled = True
                                        break
                                except Exception:  # noqa: BLE001
                                    pass
                    elif event.kind == "usage":
                        usage = event.usage
                    elif event.kind == "done":
                        finish_reason = event.finish_reason or "stop"
                        if finish_reason == "cancelled" or active.cancelled:
                            cancelled = True
                            finish_reason = "cancelled"
                        break
                if active.cancelled:
                    cancelled = True
                    finish_reason = "cancelled"
            except AppError as exc:
                errored = exc
                status = "error"
                record.error_code = exc.code
                finish_reason = "error"
            except Exception as exc:  # noqa: BLE001 - never leak a stack trace into the stream
                log.exception("stream_failed", extra={"provider": current.provider.name})
                errored = ProviderError(
                    f"Generation failed: {type(exc).__name__}", details=None
                )
                status = "error"
                record.error_code = errored.code
                finish_reason = "error"

            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            text = "".join(text_parts)
            if usage is None:
                usage = Usage(
                    prompt_tokens=prompt_tokens_estimate,
                    completion_tokens=estimate_tokens(text),
                    estimated=True,
                )
            generation_seconds = max((elapsed_ms - (ttft_ms or 0)) / 1000.0, 0.001)
            tokens_per_second = (
                round(usage.completion_tokens / generation_seconds, 2)
                if usage.completion_tokens
                else None
            )
            if cancelled:
                status = "cancelled"
            if holder is not None:
                holder["tokens"] = usage.total_tokens

            record.status = status
            record.provider = current.provider.name
            record.model = current.model
            record.simulated = current.simulated
            record.prompt_tokens = usage.prompt_tokens
            record.completion_tokens = usage.completion_tokens
            record.usage_estimated = usage.estimated
            record.latency_ms = elapsed_ms
            record.ttft_ms = ttft_ms
            record.tokens_per_second = tokens_per_second
            record.finish_reason = finish_reason
            record.completed_at = _utcnow()
            if text:
                session.add(
                    Message(
                        conversation_id=conversation.id,
                        role="assistant",
                        content=text,
                        token_count=usage.completion_tokens,
                        request_id=request_id,
                    )
                )
            conversation.provider = current.provider.name
            conversation.model = current.model
            await session.commit()
            if lookup is not None and not cancelled and errored is None and text:
                store_result = await self.cache.store(
                    lookup,
                    response_text=text,
                    provider=current.provider.name,
                    model=current.model,
                    simulated=current.simulated,
                    finish_reason=finish_reason,
                    usage=usage.to_dict(),
                    latency_ms=elapsed_ms,
                    conversation_id=conversation.id,
                )
                log.info(
                    "cache_store",
                    extra={"request_id": request_id, "key": cache_info.get("key") if cache_info else None, **store_result},
                )
            self.active.finish(request_id)
            self.metrics.request_finished(
                provider=current.provider.name,
                model=current.model,
                status=status,
                simulated=current.simulated,
                latency_ms=elapsed_ms,
                ttft_ms=ttft_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                error_code=errored.code if errored is not None else None,
            )
            self.traces.record(
                request_id,
                "provider_stream",
                elapsed_ms or 0.0,
                provider=current.provider.name,
                model=current.model,
                ttft_ms=ttft_ms,
                completion_tokens=usage.completion_tokens,
                status=status,
            )
            self.traces.finish(
                request_id,
                status="error" if status == "error" else "completed",
                user_id=user.id,
            )
            log.info(
                "generation_finished",
                extra={
                    "request_id": request_id,
                    "provider": current.provider.name,
                    "model": current.model,
                    "simulated": current.simulated,
                    "status": status,
                    "latency_ms": elapsed_ms,
                    "ttft_ms": ttft_ms,
                    "completion_tokens": usage.completion_tokens,
                    "fallback_from": fallback_from,
                },
            )

            if errored is not None:
                yield (
                    "error",
                    {
                        "error": {
                            "code": errored.code,
                            "message": errored.message,
                            "details": errored.details,
                            "request_id": request_id,
                        }
                    },
                )
                return
            if cancelled:
                yield (
                    "cancelled",
                    {
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                        "content": text,
                        "usage": usage.to_dict(),
                        "latency_ms": elapsed_ms,
                        "ttft_ms": ttft_ms,
                        "tokens_per_second": tokens_per_second,
                        "cache": cache_info,
                    },
                )
                return
            yield (
                "usage",
                {
                    "request_id": request_id,
                    "usage": usage.to_dict(),
                    "latency_ms": elapsed_ms,
                    "ttft_ms": ttft_ms,
                    "tokens_per_second": tokens_per_second,
                    "cache": cache_info,
                },
            )
            yield (
                "done",
                {
                    "request_id": request_id,
                    "finish_reason": finish_reason,
                    "conversation_id": conversation.id,
                    "cache": cache_info,
                },
            )

    # ------------------------------------------------------------------
    # cache hits
    # ------------------------------------------------------------------
    async def _complete_cache_hit(
        self,
        *,
        user: User,
        payload: ChatRequest,
        request_id: str,
        lookup: CacheLookup,
        max_tokens: int,
        prompt_tokens_estimate: int,
    ) -> ChatResponse:
        entry = lookup.entry
        if entry is None:  # pragma: no cover - guarded by the caller
            raise ProviderUnavailableError("Cached entry disappeared")
        started = time.monotonic()
        usage = entry.usage or {}
        async with self.db.session_factory() as session:
            conversation = await self._conversation(session, user, payload)
            record = InferenceRequest(
                id=request_id,
                user_id=user.id,
                conversation_id=conversation.id,
                provider=entry.provider,
                model=entry.model,
                simulated=entry.simulated,
                status="completed",
                streamed=False,
                prompt_tokens=0,
                completion_tokens=0,
                usage_estimated=bool(usage.get("estimated", False)),
                cache_hit=True,
                cache_kind=lookup.kind,
                cache_similarity=lookup.similarity,
                cache_key=lookup.key.short if lookup.key else None,
                saved_prompt_tokens=int(usage.get("prompt_tokens") or 0),
                saved_completion_tokens=int(usage.get("completion_tokens") or 0),
                finish_reason=entry.finish_reason,
                parameters={
                    "temperature": payload.temperature,
                    "top_p": payload.top_p,
                    "max_tokens": max_tokens,
                    "seed": payload.seed,
                    "requested_provider": payload.provider,
                    "requested_model": payload.model,
                    "cache": lookup.to_dict(),
                },
            )
            session.add(record)
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=payload.messages[-1].content,
                    token_count=prompt_tokens_estimate,
                    request_id=request_id,
                )
            )
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=entry.response,
                    token_count=int(usage.get("completion_tokens") or 0),
                    request_id=request_id,
                )
            )
            conversation.provider = entry.provider
            conversation.model = entry.model
            await session.commit()
            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            record.latency_ms = elapsed_ms
            record.completed_at = _utcnow()
            await session.commit()

        if self.cache is not None:
            await self.cache.record_hit(lookup)
        self.metrics.request_started()
        self.metrics.request_finished(
            provider=entry.provider,
            model=entry.model,
            status="completed",
            simulated=entry.simulated,
            latency_ms=elapsed_ms,
            ttft_ms=None,
            prompt_tokens=0,
            completion_tokens=0,
        )
        log.info(
            "cache_hit_served",
            extra={
                "request_id": request_id,
                "kind": lookup.kind,
                "similarity": lookup.similarity,
                "lookup_ms": lookup.lookup_ms,
                "saved_completion_tokens": int(usage.get("completion_tokens") or 0),
                "streamed": False,
            },
        )
        return ChatResponse(
            id=request_id,
            created_at=record.created_at,
            provider=entry.provider,
            model=entry.model,
            simulated=entry.simulated,
            content=entry.response,
            finish_reason=entry.finish_reason,
            usage=usage,
            latency_ms=elapsed_ms,
            ttft_ms=None,
            tokens_per_second=None,
            conversation_id=conversation.id,
            fallback_from=None,
            max_tokens_applied=max_tokens,
            cache=self._cache_info(lookup),
            routing=None,  # a cache hit runs no model, so there is no routing decision
        )

    # ------------------------------------------------------------------
    # cache hits
    # ------------------------------------------------------------------
    async def _stream_cache_hit(
        self,
        *,
        user: User,
        payload: ChatRequest,
        request_id: str,
        lookup: CacheLookup,
        max_tokens: int,
        prompt_tokens_estimate: int,
        is_disconnected=None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Replay a cached answer through the same event sequence as a generation.

        The client sees `meta -> delta* -> usage -> done` exactly as it would for
        a real generation, and the conversation is persisted the same way, so a
        follow-up turn has the assistant message it needs. What differs is
        stated: `cache.hit` is true, the provider/model are the ones that
        produced the answer, and the token counts are reported as saved rather
        than spent.
        """
        entry = lookup.entry
        if entry is None:  # pragma: no cover - guarded by the caller
            return
        started = time.monotonic()
        cache_info = lookup.to_dict()
        chunks = _chunk_text(entry.response)
        delivered: list[str] = []
        cancelled = False
        ttft_ms: float | None = None
        usage = entry.usage or {}

        async with self.db.session_factory() as session:
            conversation = await self._conversation(session, user, payload)
            record = InferenceRequest(
                id=request_id,
                user_id=user.id,
                conversation_id=conversation.id,
                provider=entry.provider,
                model=entry.model,
                simulated=entry.simulated,
                status="streaming",
                streamed=True,
                prompt_tokens=0,
                completion_tokens=0,
                usage_estimated=bool(usage.get("estimated", False)),
                cache_hit=True,
                cache_kind=lookup.kind,
                cache_similarity=lookup.similarity,
                cache_key=lookup.key.short if lookup.key else None,
                saved_prompt_tokens=int(usage.get("prompt_tokens") or 0),
                saved_completion_tokens=int(usage.get("completion_tokens") or 0),
                parameters={
                    "temperature": payload.temperature,
                    "top_p": payload.top_p,
                    "max_tokens": max_tokens,
                    "seed": payload.seed,
                    "requested_provider": payload.provider,
                    "requested_model": payload.model,
                    "cache": cache_info,
                },
            )
            session.add(record)
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=payload.messages[-1].content,
                    token_count=prompt_tokens_estimate,
                    request_id=request_id,
                )
            )
            conversation.provider = entry.provider
            conversation.model = entry.model
            await session.commit()

            self.metrics.request_started()
            yield (
                "meta",
                {
                    "request_id": request_id,
                    "provider": entry.provider,
                    "provider_label": f"{entry.provider} (cache)",
                    "model": entry.model,
                    "simulated": entry.simulated,
                    "fallback_from": None,
                    "conversation_id": conversation.id,
                    "created_at": _utcnow().isoformat(),
                    "temperature": payload.temperature,
                    "top_p": payload.top_p,
                    "max_tokens": max_tokens,
                    "prompt_tokens_estimated": prompt_tokens_estimate,
                    "cache": cache_info,
                    "cached": True,
                },
            )

            for index, chunk in enumerate(chunks):
                if index % 8 == 0 and is_disconnected is not None:
                    try:
                        if await is_disconnected():
                            cancelled = True
                            break
                    except Exception:  # noqa: BLE001
                        pass
                if ttft_ms is None:
                    ttft_ms = round((time.monotonic() - started) * 1000, 2)
                delivered.append(chunk)
                yield ("delta", {"text": chunk})

            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            text_out = "".join(delivered)
            status = "cancelled" if cancelled else "completed"
            record.status = status
            record.latency_ms = elapsed_ms
            record.ttft_ms = ttft_ms
            record.finish_reason = "cancelled" if cancelled else entry.finish_reason
            record.completed_at = _utcnow()
            if text_out:
                session.add(
                    Message(
                        conversation_id=conversation.id,
                        role="assistant",
                        content=text_out,
                        token_count=int(usage.get("completion_tokens") or 0),
                        request_id=request_id,
                    )
                )
            await session.commit()

        if self.cache is not None:
            await self.cache.record_hit(lookup)
        self.metrics.request_finished(
            provider=entry.provider,
            model=entry.model,
            status=status,
            simulated=entry.simulated,
            latency_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            prompt_tokens=0,
            completion_tokens=0,
        )
        log.info(
            "cache_hit_served",
            extra={
                "request_id": request_id,
                "kind": lookup.kind,
                "similarity": lookup.similarity,
                "lookup_ms": lookup.lookup_ms,
                "replay_ms": elapsed_ms,
                "saved_completion_tokens": int(usage.get("completion_tokens") or 0),
                "cancelled": cancelled,
            },
        )
        if cancelled:
            yield (
                "cancelled",
                {
                    "request_id": request_id,
                    "finish_reason": "cancelled",
                    "content": text_out,
                    "usage": usage,
                    "latency_ms": elapsed_ms,
                    "ttft_ms": ttft_ms,
                    "tokens_per_second": None,
                    "cache": cache_info,
                },
            )
            return
        yield (
            "usage",
            {
                "request_id": request_id,
                "usage": usage,
                "latency_ms": elapsed_ms,
                "ttft_ms": ttft_ms,
                "tokens_per_second": None,
                "cache": cache_info,
            },
        )
        yield (
            "done",
            {
                "request_id": request_id,
                "finish_reason": entry.finish_reason,
                "conversation_id": conversation.id,
                "cache": cache_info,
            },
        )

    # ------------------------------------------------------------------
    # non-streaming endpoint support
    # ------------------------------------------------------------------
    async def complete(
        self, *, user: User, payload: ChatRequest, request_id: str
    ) -> ChatResponse:
        holder: dict[str, Any] = {"ticket": None, "tokens": 0}
        try:
            return await self._complete(
                user=user, payload=payload, request_id=request_id, holder=holder
            )
        finally:
            await self._release_slot(holder)

    async def _complete(
        self,
        *,
        user: User,
        payload: ChatRequest,
        request_id: str,
        holder: dict[str, Any] | None = None,
    ) -> ChatResponse:
        messages = self.build_messages(payload)
        max_tokens, prompt_tokens_estimate = self._apply_limits(payload, messages)
        params = GenerationParams(
            temperature=payload.temperature,
            top_p=payload.top_p,
            max_tokens=max_tokens,
            seed=payload.seed,
        )
        candidates = await self.providers.candidates(payload.provider, payload.model)
        with self.traces.span(request_id, "routing") as span:
            routing = await self._route(
                payload=payload,
                messages=messages,
                prompt_tokens=prompt_tokens_estimate,
                output_tokens=max_tokens,
                candidates=candidates,
            )
            span.attributes.update(
                {
                    "enabled": routing is not None,
                    "tier": routing.target_tier if routing is not None else None,
                    "pinned": routing.pinned if routing is not None else None,
                    "complexity": (
                        routing.complexity.label if routing is not None else None
                    ),
                }
            )
        if routing is not None:
            self.metrics.record_routing(
                tier=routing.target_tier,
                reason="pinned" if routing.pinned else routing.complexity.label,
            )
        if routing is not None and not routing.pinned:
            candidates = self._reorder_candidates(candidates, routing)
        primary = candidates[0]

        with self.traces.span(request_id, "cache_lookup") as span:
            lookup = await self._cache_lookup(
                user=user,
                payload=payload,
                messages=messages,
                params=params,
                prompt_tokens=prompt_tokens_estimate,
                model=primary.model,
            )
            span.attributes.update(
                {
                    "hit": bool(lookup.hit) if lookup is not None else None,
                    "kind": lookup.kind if lookup is not None else None,
                    "bypass_reason": (
                        lookup.bypass_reason if lookup is not None else None
                    ),
                }
            )
        self.metrics.record_cache_event(
            "hit"
            if lookup is not None and lookup.hit
            else ("bypass" if lookup is not None and lookup.bypass_reason else "miss")
        )
        if lookup is not None and lookup.hit and lookup.entry is not None:
            return await self._complete_cache_hit(
                user=user,
                payload=payload,
                request_id=request_id,
                lookup=lookup,
                max_tokens=max_tokens,
                prompt_tokens_estimate=prompt_tokens_estimate,
            )

        with self.traces.span(request_id, "admission") as span:
            ticket = await self._admit(
                routing,
                request_id=request_id,
                user=user,
                payload=payload,
                prompt_tokens=prompt_tokens_estimate,
                output_tokens=max_tokens,
                candidates=candidates,
                holder=holder,
            )
            span.attributes.update(
                {
                    "decision": ticket.decision if ticket is not None else "unmanaged",
                    "queue_wait_ms": (
                        round(ticket.queued_ms, 1) if ticket is not None and ticket.queued_ms else 0
                    ),
                    "priority": ticket.priority if ticket is not None else None,
                }
            )

        async with self.db.session_factory() as session:
            conversation = await self._conversation(session, user, payload)
            record = InferenceRequest(
                id=request_id,
                user_id=user.id,
                conversation_id=conversation.id,
                provider=primary.provider.name,
                model=primary.model,
                simulated=primary.simulated,
                status="running",
                streamed=False,
                **self._routing_kwargs(routing, ticket),
                cache_bypass_reason=lookup.bypass_reason if lookup is not None else None,
                parameters={
                    "temperature": params.temperature,
                    "top_p": params.top_p,
                    "max_tokens": params.max_tokens,
                    "seed": params.seed,
                    "requested_provider": payload.provider,
                    "requested_model": payload.model,
                },
            )
            session.add(record)
            await session.commit()

            active = self.active.register(
                ActiveRequest(
                    id=request_id,
                    user_id=user.id,
                    provider=primary.provider.name,
                    model=primary.model,
                    simulated=primary.simulated,
                    streamed=False,
                )
            )
            self.metrics.request_started()
            started = time.monotonic()
            deadline = started + self.settings.provider_timeout_seconds
            text_parts: list[str] = []
            usage: Usage | None = None
            finish_reason = "stop"
            ttft_ms: float | None = None
            current = primary
            fallback_from: str | None = primary.fallback_from
            status = "completed"

            try:
                async for event in self.generate(
                    candidates=candidates,
                    messages=messages,
                    params=params,
                    cancel_event=active.cancel_event,
                    deadline=deadline,
                ):
                    if event.kind == "provider" and event.candidate is not None:
                        if event.candidate.provider.name != current.provider.name:
                            current = event.candidate
                            fallback_from = event.fallback_from
                        continue
                    if event.kind == "delta":
                        if ttft_ms is None:
                            ttft_ms = round((time.monotonic() - started) * 1000, 2)
                            active.first_token_at = time.monotonic()
                        text_parts.append(event.text)
                    elif event.kind == "usage":
                        usage = event.usage
                    elif event.kind == "done":
                        finish_reason = event.finish_reason or "stop"
                        if finish_reason == "cancelled" or active.cancelled:
                            status = "cancelled"
                            finish_reason = "cancelled"
                        break
            except AppError as exc:
                record.status = "error"
                record.error_code = exc.code
                record.completed_at = _utcnow()
                await session.commit()
                self.active.finish(request_id)
                self.metrics.request_finished(
                    provider=current.provider.name,
                    model=current.model,
                    status="error",
                    simulated=current.simulated,
                    latency_ms=round((time.monotonic() - started) * 1000, 2),
                )
                raise

            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            text = "".join(text_parts)
            if usage is None:
                usage = Usage(
                    prompt_tokens=prompt_tokens_estimate,
                    completion_tokens=estimate_tokens(text),
                    estimated=True,
                )
            generation_seconds = max((elapsed_ms - (ttft_ms or 0)) / 1000.0, 0.001)
            tokens_per_second = (
                round(usage.completion_tokens / generation_seconds, 2)
                if usage.completion_tokens
                else None
            )
            record.status = status
            record.provider = current.provider.name
            record.model = current.model
            record.simulated = current.simulated
            record.prompt_tokens = usage.prompt_tokens
            record.completion_tokens = usage.completion_tokens
            record.usage_estimated = usage.estimated
            record.latency_ms = elapsed_ms
            record.ttft_ms = ttft_ms
            record.tokens_per_second = tokens_per_second
            record.finish_reason = finish_reason
            record.completed_at = _utcnow()
            session.add(
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=payload.messages[-1].content,
                    token_count=prompt_tokens_estimate,
                    request_id=request_id,
                )
            )
            if text:
                session.add(
                    Message(
                        conversation_id=conversation.id,
                        role="assistant",
                        content=text,
                        token_count=usage.completion_tokens,
                        request_id=request_id,
                    )
                )
            conversation.provider = current.provider.name
            conversation.model = current.model
            await session.commit()
            if lookup is not None and status == "completed" and text:
                await self.cache.store(
                    lookup,
                    response_text=text,
                    provider=current.provider.name,
                    model=current.model,
                    simulated=current.simulated,
                    finish_reason=finish_reason,
                    usage=usage.to_dict(),
                    latency_ms=elapsed_ms,
                    conversation_id=conversation.id,
                )
            self.active.finish(request_id)
            self.metrics.request_finished(
                provider=current.provider.name,
                model=current.model,
                status=status,
                simulated=current.simulated,
                latency_ms=elapsed_ms,
                ttft_ms=ttft_ms,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                error_code=None,
            )
            self.traces.record(
                request_id,
                "provider_stream",
                elapsed_ms or 0.0,
                provider=current.provider.name,
                model=current.model,
                ttft_ms=ttft_ms,
                completion_tokens=usage.completion_tokens,
                status=status,
            )
            self.traces.finish(
                request_id,
                status="error" if status == "error" else "completed",
                user_id=user.id,
            )
            return ChatResponse(
                id=request_id,
                created_at=record.created_at,
                provider=current.provider.name,
                model=current.model,
                simulated=current.simulated,
                content=text,
                finish_reason=finish_reason,
                usage=usage.to_dict(),
                latency_ms=elapsed_ms,
                ttft_ms=ttft_ms,
                tokens_per_second=tokens_per_second,
                conversation_id=conversation.id,
                fallback_from=fallback_from,
                max_tokens_applied=max_tokens,
                cache=self._cache_info(lookup),
                routing=routing.to_dict() if routing is not None else None,
            )
