from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import Container, get_container, get_current_user
from app.schemas.provider import ModelOut, ProviderHealthOut, ProviderOut

# Provider and model inventory is account data, not public data: it names the
# models a deployment runs and how healthy each backend is. Requiring a token
# here closes the one place in the Phase 1-5 API that answered anonymously.
router = APIRouter(
    tags=["providers"], dependencies=[Depends(get_current_user)]
)


@router.get("/models", response_model=list[ModelOut], summary="Models available right now")
async def list_models(
    refresh: bool = Query(default=False),
    container: Container = Depends(get_container),
) -> list[ModelOut]:
    models = await container.providers.list_models(refresh=refresh)
    return [ModelOut(**model.to_dict()) for model in models]


@router.get("/providers", response_model=list[ProviderOut], summary="Providers, models and health")
async def list_providers(
    refresh: bool = Query(default=False),
    container: Container = Depends(get_container),
) -> list[ProviderOut]:
    providers = []
    for name in container.providers.chain():
        provider = container.providers.get(name)
        health = await container.providers.health(name, refresh=refresh)
        try:
            models = await provider.list_models() if health.is_usable else []
        except Exception:  # noqa: BLE001
            models = []
        providers.append(
            ProviderOut(
                name=provider.name,
                label=provider.label,
                simulated=provider.simulated,
                models=[ModelOut(**m.to_dict()) for m in models],
                health=ProviderHealthOut(**health.to_dict()),
            )
        )
    return providers


@router.get(
    "/providers/health",
    response_model=list[ProviderHealthOut],
    summary="Provider health only (cheap poll for the dashboard)",
)
async def provider_health(
    refresh: bool = Query(default=False),
    container: Container = Depends(get_container),
) -> list[ProviderHealthOut]:
    health = await container.providers.health_all(refresh=refresh)
    return [ProviderHealthOut(**item.to_dict()) for item in health]
