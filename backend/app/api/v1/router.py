from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import (
    admin,
    auth,
    benchmarks,
    cache,
    chat,
    conversations,
    evaluation,
    lab,
    metrics,
    model_router,
    providers,
    requests,
    scheduler,
    traces,
)

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(chat.router)
api_router.include_router(providers.router)
api_router.include_router(requests.router)
api_router.include_router(conversations.router)
api_router.include_router(metrics.router)
api_router.include_router(cache.router)
api_router.include_router(model_router.router)
api_router.include_router(scheduler.router)
api_router.include_router(benchmarks.router)
api_router.include_router(lab.router)
api_router.include_router(evaluation.router)
api_router.include_router(traces.router)
api_router.include_router(admin.router)
