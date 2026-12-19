"""Benchmark results API.

The harness measures on the client and posts the run here; the dashboard reads
it back. Nothing in this module invents a number: it stores what the harness
sent, refuses a duplicate run rather than silently overwriting it, and returns
null for a percentile that was never measured.

Runs are scoped to the caller. A benchmark is not secret, but it is that
caller's data, and the same rule as everywhere else applies: another user's run
returns 404.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import RateLimit, get_current_user, get_db
from app.core.errors import ConflictError, NotFoundError
from app.database.models import BenchmarkMeasurement, BenchmarkRun, User
from app.schemas.benchmark import (
    BenchmarkMeasurementOut,
    BenchmarkOverview,
    BenchmarkRunIn,
    BenchmarkRunOut,
    BenchmarkRunSummary,
)
from app.schemas.common import Page

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])

CSV_COLUMNS = [
    "concurrency",
    "phase",
    "requests",
    "successes",
    "errors",
    "error_rate",
    "wall_seconds",
    "rps",
    "output_tokens_total",
    "tokens_per_second",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "tpot_p99_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "queue_wait_p50_ms",
    "queue_wait_p95_ms",
    "queue_wait_p99_ms",
    "active_max",
    "active_mean",
    "submitted_max",
    "queue_depth_mean",
    "cache_hits",
    "cache_misses",
    "cache_bypasses",
    "cache_disabled",
    "hit_rate",
    "memory_rss_peak_mb",
    "memory_used_peak_mb",
    "skipped",
    "skip_reason",
]


async def _counts_by_run(db: AsyncSession, run_ids: list[str]) -> dict[str, int]:
    if not run_ids:
        return {}
    rows = await db.execute(
        select(BenchmarkMeasurement.run_id, func.count())
        .where(BenchmarkMeasurement.run_id.in_(run_ids))
        .group_by(BenchmarkMeasurement.run_id)
    )
    return {run_id: int(count) for run_id, count in rows.all()}


def _summary(run: BenchmarkRun, count: int) -> BenchmarkRunSummary:
    return BenchmarkRunSummary(
        id=run.id,
        external_id=run.external_id,
        label=run.label,
        scenario=run.scenario,
        harness=run.harness,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        created_at=run.created_at,
        measurement_count=count,
        notes=run.notes,
    )


async def _load_run(db: AsyncSession, user: User, run_id: str) -> BenchmarkRun:
    run = await db.get(BenchmarkRun, run_id)
    if run is None or run.user_id != user.id:
        raise NotFoundError("Benchmark run not found")
    return run


@router.post(
    "/runs",
    response_model=BenchmarkRunOut,
    status_code=201,
    summary="Store a benchmark run the harness measured",
    dependencies=[Depends(RateLimit("benchmarks:ingest"))],
)
async def create_run(
    payload: BenchmarkRunIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BenchmarkRunOut:
    existing = await db.scalar(
        select(BenchmarkRun).where(
            BenchmarkRun.user_id == user.id, BenchmarkRun.external_id == payload.external_id
        )
    )
    if existing is not None:
        raise ConflictError(
            "A run with this external_id already exists",
            details={"run_id": existing.id, "external_id": payload.external_id},
        )
    run = BenchmarkRun(
        user_id=user.id,
        external_id=payload.external_id,
        label=payload.label,
        scenario=payload.scenario,
        harness=payload.harness,
        status=payload.status,
        started_at=payload.started_at,
        finished_at=payload.finished_at,
        config=payload.config,
        environment=payload.environment,
        summary=payload.summary,
        notes=payload.notes,
    )
    db.add(run)
    await db.flush()
    for item in payload.measurements:
        db.add(
            BenchmarkMeasurement(
                run_id=run.id,
                **item.model_dump(),
            )
        )
    await db.commit()
    await db.refresh(run, attribute_names=["measurements"])
    return BenchmarkRunOut(
        **_summary(run, len(run.measurements)).model_dump(),
        config=run.config,
        environment=run.environment,
        summary=run.summary,
        measurements=[
            BenchmarkMeasurementOut.model_validate(row) for row in run.measurements
        ],
    )


@router.get("/runs", response_model=Page[BenchmarkRunSummary], summary="Your benchmark runs")
async def list_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    scenario: str | None = Query(default=None, description="Filter by scenario, e.g. cache_off"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Page[BenchmarkRunSummary]:
    conditions = [BenchmarkRun.user_id == user.id]
    if scenario:
        conditions.append(BenchmarkRun.scenario == scenario)
    total = await db.scalar(select(func.count()).select_from(BenchmarkRun).where(*conditions))
    runs = (
        await db.scalars(
            select(BenchmarkRun)
            .where(*conditions)
            .order_by(BenchmarkRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    counts = await _counts_by_run(db, [run.id for run in runs])
    return Page[BenchmarkRunSummary](
        items=[_summary(run, counts.get(run.id, 0)) for run in runs],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/overview", response_model=BenchmarkOverview, summary="Runs plus the latest per scenario")
async def overview(
    limit: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BenchmarkOverview:
    runs = (
        await db.scalars(
            select(BenchmarkRun)
            .where(BenchmarkRun.user_id == user.id)
            .order_by(BenchmarkRun.created_at.desc())
            .limit(limit)
        )
    ).all()
    counts = await _counts_by_run(db, [run.id for run in runs])
    latest: dict[str, str] = {}
    for run in runs:  # newest first, so the first hit per scenario wins
        latest.setdefault(run.scenario, run.id)
    return BenchmarkOverview(
        runs=[_summary(run, counts.get(run.id, 0)) for run in runs],
        latest_by_scenario=latest,
        scenarios=sorted(latest),
    )


@router.get("/runs/{run_id}", response_model=BenchmarkRunOut, summary="One run with its measurements")
async def get_run(
    run_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> BenchmarkRunOut:
    run = await _load_run(db, user, run_id)
    measurements = (
        await db.scalars(
            select(BenchmarkMeasurement)
            .where(BenchmarkMeasurement.run_id == run.id)
            .order_by(BenchmarkMeasurement.concurrency)
        )
    ).all()
    return BenchmarkRunOut(
        **_summary(run, len(measurements)).model_dump(),
        config=run.config,
        environment=run.environment,
        summary=run.summary,
        measurements=[BenchmarkMeasurementOut.model_validate(row) for row in measurements],
    )


@router.delete("/runs/{run_id}", status_code=204, summary="Delete a run")
async def delete_run(
    run_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    run = await _load_run(db, user, run_id)
    await db.delete(run)
    await db.commit()
    return Response(status_code=204)


@router.get("/runs/{run_id}/csv", summary="One run's measurements as CSV")
async def run_csv(
    run_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    run = await _load_run(db, user, run_id)
    measurements = (
        await db.scalars(
            select(BenchmarkMeasurement)
            .where(BenchmarkMeasurement.run_id == run.id)
            .order_by(BenchmarkMeasurement.concurrency)
        )
    ).all()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for row in measurements:
        error_rate = (row.errors / row.requests) if row.requests else None
        writer.writerow(
            [
                row.concurrency,
                row.phase,
                row.requests,
                row.successes,
                row.errors,
                "" if error_rate is None else round(error_rate, 4),
                row.wall_seconds,
                row.rps,
                row.output_tokens_total,
                row.tokens_per_second,
                row.ttft_p50_ms,
                row.ttft_p95_ms,
                row.ttft_p99_ms,
                row.tpot_p50_ms,
                row.tpot_p95_ms,
                row.tpot_p99_ms,
                row.e2e_p50_ms,
                row.e2e_p95_ms,
                row.e2e_p99_ms,
                row.queue_wait_p50_ms,
                row.queue_wait_p95_ms,
                row.queue_wait_p99_ms,
                row.active_max,
                row.active_mean,
                row.submitted_max,
                row.queue_depth_mean,
                row.cache_hits,
                row.cache_misses,
                row.cache_bypasses,
                row.cache_disabled,
                row.hit_rate,
                row.memory_rss_peak_mb,
                row.memory_used_peak_mb,
                row.skipped,
                row.skip_reason or "",
            ]
        )
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{run.scenario}-{run.external_id}-{stamp}.csv"
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
