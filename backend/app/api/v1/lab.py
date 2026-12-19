"""Laboratory API: stored quantization and optimization results.

The harness measures on the machine that runs the model and posts the result
here; the dashboard reads it back. Nothing in this module computes or fills a
number. A trial that could not be measured keeps its status and its reason, and
a metric that was never measured stays absent instead of becoming zero.

Re-posting the same ``external_id`` replaces the earlier result: re-running an
experiment is the normal case, and the store should hold the latest run rather
than a pile of duplicates.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import RateLimit, get_current_user, get_db
from app.core.errors import NotFoundError
from app.database.models import LabExperiment, LabTrial, User
from app.lab.internals import catalogue
from app.schemas.common import Page
from app.schemas.lab import (
    LabExperimentIn,
    LabExperimentOut,
    LabExperimentSummary,
    LabInternals,
    LabOverview,
    LabTrialOut,
)

router = APIRouter(prefix="/lab", tags=["laboratory"])


async def _counts(db: AsyncSession, experiment_ids: list[str]) -> dict[str, tuple[int, int]]:
    """(trials, measured) per experiment, in one query."""
    if not experiment_ids:
        return {}
    rows = await db.execute(
        select(
            LabTrial.experiment_id,
            func.count(),
            func.count().filter(LabTrial.status == "measured"),
        )
        .where(LabTrial.experiment_id.in_(experiment_ids))
        .group_by(LabTrial.experiment_id)
    )
    return {row[0]: (int(row[1]), int(row[2])) for row in rows.all()}


def _summary(experiment: LabExperiment, counts: tuple[int, int]) -> LabExperimentSummary:
    trials, measured = counts
    return LabExperimentSummary(
        id=experiment.id,
        external_id=experiment.external_id,
        experiment=experiment.experiment,
        title=experiment.title,
        status=experiment.status,
        backend=experiment.backend,
        started_at=experiment.started_at,
        created_at=experiment.created_at,
        trial_count=trials,
        measured_count=measured,
        unavailable_count=trials - measured,
    )


async def _load(db: AsyncSession, user: User, experiment_id: str) -> LabExperiment:
    experiment = await db.get(LabExperiment, experiment_id)
    if experiment is None or experiment.user_id != user.id:
        raise NotFoundError("Experiment not found")
    return experiment


@router.get("/internals", response_model=LabInternals, summary="What is implemented, delegated or documented")
async def internals(_: User = Depends(get_current_user)) -> LabInternals:
    return LabInternals(**catalogue())


@router.get("/experiments", response_model=Page[LabExperimentSummary], summary="Your stored experiments")
async def list_experiments(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    experiment: str | None = Query(default=None, description="Filter by experiment key"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Page[LabExperimentSummary]:
    conditions = [LabExperiment.user_id == user.id]
    if experiment:
        conditions.append(LabExperiment.experiment == experiment)
    total = await db.scalar(select(func.count()).select_from(LabExperiment).where(*conditions))
    rows = (
        await db.scalars(
            select(LabExperiment)
            .where(*conditions)
            .order_by(LabExperiment.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    counts = await _counts(db, [row.id for row in rows])
    return Page[LabExperimentSummary](
        items=[_summary(row, counts.get(row.id, (0, 0))) for row in rows],
        total=int(total or 0),
        limit=limit,
        offset=offset,
    )


@router.get("/overview", response_model=LabOverview, summary="Experiments plus the latest run per key")
async def overview(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LabOverview:
    rows = (
        await db.scalars(
            select(LabExperiment)
            .where(LabExperiment.user_id == user.id)
            .order_by(LabExperiment.created_at.desc())
            .limit(200)
        )
    ).all()
    counts = await _counts(db, [row.id for row in rows])
    latest: dict[str, str] = {}
    for row in rows:  # newest first, so the first hit per key wins
        latest.setdefault(row.experiment, row.id)
    return LabOverview(
        experiments=[_summary(row, counts.get(row.id, (0, 0))) for row in rows],
        latest_by_key=latest,
        keys=sorted(latest),
    )


@router.get("/experiments/{experiment_id}", response_model=LabExperimentOut, summary="One experiment with its trials")
async def get_experiment(
    experiment_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LabExperimentOut:
    experiment = await _load(db, user, experiment_id)
    trials = (
        await db.scalars(
            select(LabTrial)
            .where(LabTrial.experiment_id == experiment.id)
            .order_by(LabTrial.position)
        )
    ).all()
    measured = sum(1 for trial in trials if trial.status == "measured")
    return LabExperimentOut(
        **_summary(experiment, (len(trials), measured)).model_dump(),
        question=experiment.question,
        finished_at=experiment.finished_at,
        config=experiment.config,
        environment=experiment.environment,
        findings=experiment.findings,
        notes=experiment.notes,
        trials=[LabTrialOut.model_validate(trial) for trial in trials],
    )


@router.post(
    "/experiments",
    response_model=LabExperimentOut,
    status_code=201,
    summary="Store an experiment the harness measured (replaces a run with the same external_id)",
    dependencies=[Depends(RateLimit("lab:ingest"))],
)
async def create_experiment(
    payload: LabExperimentIn,
    response: Response,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LabExperimentOut:
    existing = await db.scalar(
        select(LabExperiment).where(
            LabExperiment.user_id == user.id,
            LabExperiment.external_id == payload.external_id,
        )
    )
    if existing is not None:
        await db.delete(existing)
        await db.flush()
        response.status_code = 200
    experiment = LabExperiment(
        user_id=user.id,
        external_id=payload.external_id,
        experiment=payload.experiment,
        title=payload.title,
        question=payload.question,
        backend=payload.backend,
        status=payload.status,
        started_at=payload.started_at,
        finished_at=payload.finished_at,
        config=payload.config,
        environment=payload.environment,
        findings=payload.findings,
        notes=payload.notes,
    )
    db.add(experiment)
    await db.flush()
    for position, trial in enumerate(payload.trials):
        db.add(
            LabTrial(
                experiment_id=experiment.id,
                position=position,
                **trial.model_dump(),
            )
        )
    await db.commit()
    await db.refresh(experiment, attribute_names=["trials"])
    trials = sorted(experiment.trials, key=lambda row: row.position)
    return LabExperimentOut(
        **_summary(experiment, (len(trials), sum(1 for t in trials if t.status == "measured"))).model_dump(),
        question=experiment.question,
        finished_at=experiment.finished_at,
        config=experiment.config,
        environment=experiment.environment,
        findings=experiment.findings,
        notes=experiment.notes,
        trials=[LabTrialOut.model_validate(trial) for trial in trials],
    )


@router.delete("/experiments/{experiment_id}", status_code=204, summary="Delete an experiment")
async def delete_experiment(
    experiment_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    experiment = await _load(db, user, experiment_id)
    await db.delete(experiment)
    await db.commit()
    return Response(status_code=204)
