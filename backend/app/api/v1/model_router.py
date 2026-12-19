"""Router endpoints: what the router decided, why, and how it is doing."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.api.deps import Container, get_container, get_current_user
from app.database.models import InferenceRequest, User
from app.inference.tokens import estimate_messages_tokens
from app.schemas.chat import ChatMessageIn, ContextDocumentIn

router = APIRouter(tags=["router"])


class RouterDecideRequest(BaseModel):
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=200)
    model: str | None = None
    provider: str | None = None
    system_prompt: str | None = Field(default=None, max_length=8000)
    context: list[ContextDocumentIn] | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    priority: Literal["interactive", "normal", "batch"] = "normal"


@router.get("/router/info", summary="Router, classifier and predictor status")
async def info(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    router_ = container.router
    models = await container.providers.list_models()
    return {
        "enabled": container.settings.routing_enabled,
        "policy": "complexity-tier-v1",
        "classifier": router_.classifier.status() if router_ else None,
        "latency_predictor": router_.predictor.status() if router_ else None,
        "label_source": "synthetic rubric (ml/datasets/complexity_rubric.py); hand-labelled check in ml/artifacts",
        "models": [model.to_dict() for model in models],
        "tiers": {"small": "<=1B parameters", "medium": "1-4B", "large": ">4B"},
        "artifact_dir": str(container.settings.router_artifact_dir or "ml/artifacts"),
    }


@router.post("/router/decide", summary="Ask the router what it would do, without generating")
async def decide(
    payload: RouterDecideRequest,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    if container.router is None:
        return {"enabled": False, "detail": "routing is not configured on this process"}
    messages = [{"role": message.role, "content": message.content} for message in payload.messages]
    if payload.system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": payload.system_prompt})
    prompt_tokens = estimate_messages_tokens(messages)
    max_tokens = min(
        payload.max_tokens or container.settings.max_output_tokens,
        container.settings.max_output_tokens,
    )
    candidates = await container.providers.candidates(payload.provider, payload.model)
    snapshot = container.scheduler.snapshot() if container.scheduler else {"active_count": 0, "queue_depth": 0}
    decision = await container.router.decide(
        messages=messages,
        prompt_tokens=prompt_tokens,
        context_tokens=sum(len(document.content) // 4 for document in (payload.context or [])),
        output_tokens=max_tokens,
        candidates=candidates,
        concurrency=snapshot["active_count"] + 1,
        queue_length=snapshot["queue_depth"],
        pinned=bool(payload.model) or bool(payload.provider and payload.provider not in ("auto", "any")),
        requested_provider=payload.provider,
        requested_model=payload.model,
    )
    return decision.to_dict()


@router.get("/router/stats", summary="Routing decisions and their outcomes so far")
async def stats(
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> dict:
    async with container.database.session_factory() as session:
        complexity_rows = (
            await session.execute(
                select(InferenceRequest.complexity, func.count())
                .where(InferenceRequest.complexity.is_not(None))
                .group_by(InferenceRequest.complexity)
            )
        ).all()
        mode_rows = (
            await session.execute(
                select(InferenceRequest.routing_mode, func.count())
                .where(InferenceRequest.routing_mode.is_not(None))
                .group_by(InferenceRequest.routing_mode)
            )
        ).all()
        model_rows = (
            await session.execute(
                select(InferenceRequest.model, func.count())
                .group_by(InferenceRequest.model)
                .order_by(func.count().desc())
                .limit(10)
            )
        ).all()
        admission_rows = (
            await session.execute(
                select(InferenceRequest.admission_decision, func.count())
                .where(InferenceRequest.admission_decision.is_not(None))
                .group_by(InferenceRequest.admission_decision)
            )
        ).all()
        wait_row = (
            await session.execute(
                select(
                    func.count(InferenceRequest.queue_wait_ms),
                    func.avg(InferenceRequest.queue_wait_ms),
                    func.max(InferenceRequest.queue_wait_ms),
                )
            )
        ).one()
        recent = (
            await session.execute(
                select(
                    InferenceRequest.id,
                    InferenceRequest.created_at,
                    InferenceRequest.model,
                    InferenceRequest.complexity,
                    InferenceRequest.complexity_confidence,
                    InferenceRequest.routing_mode,
                    InferenceRequest.queue_wait_ms,
                    InferenceRequest.latency_ms,
                    InferenceRequest.status,
                )
                .where(InferenceRequest.complexity.is_not(None))
                .order_by(InferenceRequest.created_at.desc())
                .limit(20)
            )
        ).all()

    predictor = container.router.predictor if container.router else None
    classifier = container.router.classifier if container.router else None
    return {
        "complexity": {label: count for label, count in complexity_rows},
        "routing_mode": {mode: count for mode, count in mode_rows},
        "admission": {decision: count for decision, count in admission_rows},
        "models": [{"model": model, "requests": count} for model, count in model_rows],
        "queue_wait_ms": {
            "count": int(wait_row[0] or 0),
            "average": round(float(wait_row[1]), 1) if wait_row[1] is not None else None,
            "max": round(float(wait_row[2]), 1) if wait_row[2] is not None else None,
        },
        "classifier_metrics": classifier.metrics.get("test") if classifier and classifier.metrics else None,
        "classifier_hand_labelled": (
            classifier.metrics.get("hand_labelled") if classifier and classifier.metrics else None
        ),
        "predictor_metrics": predictor.metrics.get("test") if predictor and predictor.metrics else None,
        "recent": [
            {
                "request_id": row[0],
                "created_at": row[1].isoformat() if row[1] else None,
                "model": row[2],
                "complexity": row[3],
                "confidence": row[4],
                "routing_mode": row[5],
                "queue_wait_ms": row[6],
                "latency_ms": row[7],
                "status": row[8],
            }
            for row in recent
        ],
    }
