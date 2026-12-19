"""Evaluation results API.

The harness measures outside the gateway and posts what it measured. This
module stores it, scopes it to the caller, and serves it back for the dashboard.
It never computes a quality score itself: a score the API invented would be
indistinguishable from a score a model earned.

Bounds are enforced here rather than trusted from the client: a single request
may not carry more than ``eval_max_items`` results, more than ``eval_max_configs``
distinct configurations, or an answer longer than ``eval_max_answer_chars``.
That keeps one authenticated caller from filling the database or the process
with one request.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, RateLimit, get_container, get_current_user, get_db
from app.core.errors import BadRequestError, ConflictError, NotFoundError
from app.database.models import EvaluationResult, EvaluationRun, User
from app.schemas.common import Page
from app.schemas.evaluation import (
    EvaluationOverview,
    EvaluationResultOut,
    EvaluationRunIn,
    EvaluationRunOut,
    EvaluationRunSummary,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

CSV_COLUMNS = [
    "config_key",
    "model",
    "quantization",
    "item_id",
    "category",
    "difficulty",
    "correct",
    "score",
    "exact_match",
    "json_valid",
    "grounded",
    "semantic_similarity",
    "ttft_ms",
    "latency_ms",
    "completion_tokens",
    "tokens_per_second",
    "error",
]


def _summary(run: EvaluationRun, count: int) -> EvaluationRunSummary:
    return EvaluationRunSummary(
        id=run.id,
        external_id=run.external_id,
        label=run.label,
        suite=run.suite,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        result_count=count,
        summary=run.summary or {},
    )


async def _counts_by_run(db: AsyncSession, run_ids: list[str]) -> dict[str, int]:
    if not run_ids:
        return {}
    rows = await db.execute(
        select(EvaluationResult.run_id, func.count())
        .where(EvaluationResult.run_id.in_(run_ids))
        .group_by(EvaluationResult.run_id)
    )
    return {run_id: int(count) for run_id, count in rows.all()}


async def _load_run(db: AsyncSession, user: User, run_id: str) -> EvaluationRun:
    run = await db.get(EvaluationRun, run_id)
    if run is None or run.user_id != user.id:
        raise NotFoundError("Evaluation run not found")
    return run


@router.post(
    "/runs",
    response_model=EvaluationRunOut,
    status_code=201,
    summary="Store an evaluation run the harness measured",
    dependencies=[Depends(RateLimit("evaluation:ingest", limit=30, window=3600))],
)
async def create_run(
    payload: EvaluationRunIn,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> EvaluationRunOut:
    settings = container.settings
    if len(payload.results) > settings.eval_max_items:
        raise BadRequestError(
            f"At most {settings.eval_max_items} results per run",
            details={"submitted": len(payload.results)},
        )
    config_keys = {item.config_key for item in payload.results}
    if len(config_keys) > settings.eval_max_configs:
        raise BadRequestError(
            f"At most {settings.eval_max_configs} configurations per run",
            details={"submitted": sorted(config_keys)},
        )
    for item in payload.results:
        if item.answer and len(item.answer) > settings.eval_max_answer_chars:
            raise BadRequestError(
                "An answer exceeds the stored length limit",
                details={"item_id": item.item_id, "limit": settings.eval_max_answer_chars},
            )
    existing = await db.scalar(
        select(EvaluationRun).where(
            EvaluationRun.user_id == user.id,
            EvaluationRun.external_id == payload.external_id,
        )
    )
    if existing is not None:
        raise ConflictError(
            "An evaluation run with this external_id already exists",
            details={"run_id": existing.id, "external_id": payload.external_id},
        )

    run = EvaluationRun(
        user_id=user.id,
        external_id=payload.external_id,
        label=payload.label,
        suite=payload.suite,
        dataset_digest=payload.dataset_digest,
        status=payload.status,
        started_at=payload.started_at,
        finished_at=payload.finished_at or datetime.now(tz=timezone.utc),
        config=payload.config,
        environment=payload.environment,
        summary=payload.summary,
        findings=payload.findings,
        notes=payload.notes,
    )
    db.add(run)
    await db.flush()
    for position, item in enumerate(payload.results):
        db.add(
            EvaluationResult(
                run_id=run.id,
                position=position,
                **item.model_dump(exclude={"checks"}),
                checks=[check.model_dump() for check in item.checks],
            )
        )
    await db.commit()
    await db.refresh(run, attribute_names=["results"])
    if container.audit is not None:
        await container.audit.record(
            "evaluation.ingest",
            user_id=user.id,
            target_type="evaluation_run",
            target_id=run.id,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            detail={"suite": run.suite, "results": len(run.results)},
        )
    return EvaluationRunOut(
        **_summary(run, len(run.results)).model_dump(),
        dataset_digest=run.dataset_digest,
        config=run.config,
        environment=run.environment,
        findings=run.findings,
        notes=run.notes,
        results=[EvaluationResultOut.model_validate(row) for row in run.results],
    )


@router.get("/runs", response_model=Page[EvaluationRunSummary], summary="Your evaluation runs")
async def list_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    suite: str | None = Query(default=None, max_length=80),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Page[EvaluationRunSummary]:
    conditions = [EvaluationRun.user_id == user.id]
    if suite:
        conditions.append(EvaluationRun.suite == suite)
    total = await db.scalar(
        select(func.count()).select_from(EvaluationRun).where(*conditions)
    )
    runs = (
        await db.scalars(
            select(EvaluationRun)
            .where(*conditions)
            .order_by(EvaluationRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    counts = await _counts_by_run(db, [run.id for run in runs])
    return Page[EvaluationRunSummary](
        items=[_summary(run, counts.get(run.id, 0)) for run in runs],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/overview", response_model=EvaluationOverview, summary="Runs plus the latest per suite")
async def overview(
    limit: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EvaluationOverview:
    runs = (
        await db.scalars(
            select(EvaluationRun)
            .where(EvaluationRun.user_id == user.id)
            .order_by(EvaluationRun.created_at.desc())
            .limit(limit)
        )
    ).all()
    counts = await _counts_by_run(db, [run.id for run in runs])
    items = [_summary(run, counts.get(run.id, 0)) for run in runs]
    latest: dict[str, EvaluationRunSummary] = {}
    for item in items:
        latest.setdefault(item.suite, item)
    return EvaluationOverview(runs=items, latest_by_suite=latest)


@router.get("/runs/{run_id}", response_model=EvaluationRunOut, summary="One run with its results")
async def get_run(
    run_id: str,
    config_key: str | None = Query(default=None, max_length=60),
    category: str | None = Query(default=None, max_length=40),
    limit: int = Query(default=400, ge=1, le=1000),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> EvaluationRunOut:
    run = await _load_run(db, user, run_id)
    conditions = [EvaluationResult.run_id == run.id]
    if config_key:
        conditions.append(EvaluationResult.config_key == config_key)
    if category:
        conditions.append(EvaluationResult.category == category)
    total = await db.scalar(
        select(func.count()).select_from(EvaluationResult).where(*conditions)
    )
    rows = (
        await db.scalars(
            select(EvaluationResult)
            .where(*conditions)
            .order_by(EvaluationResult.config_key, EvaluationResult.position)
            .limit(limit)
        )
    ).all()
    return EvaluationRunOut(
        **_summary(run, int(total or 0)).model_dump(),
        dataset_digest=run.dataset_digest,
        config=run.config,
        environment=run.environment,
        findings=run.findings,
        notes=run.notes,
        results=[EvaluationResultOut.model_validate(row) for row in rows],
    )


@router.get("/runs/{run_id}/csv", summary="One run as CSV")
async def export_csv(
    run_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    run = await _load_run(db, user, run_id)
    rows = (
        await db.scalars(
            select(EvaluationResult)
            .where(EvaluationResult.run_id == run.id)
            .order_by(EvaluationResult.config_key, EvaluationResult.position)
        )
    ).all()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow([getattr(row, column, "") for column in CSV_COLUMNS])
    filename = f"inferscale-evaluation-{run.external_id}.csv".replace("/", "-")
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/runs/{run_id}", summary="Delete an evaluation run")
async def delete_run(
    run_id: str,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    container: Container = Depends(get_container),
) -> dict:
    run = await _load_run(db, user, run_id)
    await db.delete(run)
    await db.commit()
    if container.audit is not None:
        await container.audit.record(
            "evaluation.delete",
            user_id=user.id,
            target_type="evaluation_run",
            target_id=run_id,
            ip_address=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
            detail={"external_id": run.external_id},
        )
    return {"deleted": True, "id": run_id}
