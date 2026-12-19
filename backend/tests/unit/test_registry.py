import pytest

from app.core.config import Settings
from app.core.errors import ModelNotFoundError, NotFoundError, ProviderUnavailableError
from app.providers.registry import ProviderRegistry
from app.providers.simulation import SimulationProvider
from tests.support import MockProvider


def settings_for(tmp_path, **overrides) -> Settings:
    values = dict(
        environment="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/x.db",
        secret_key="k" * 32,
        provider_health_cache_seconds=0.0,
        provider_chain=["mock", "simulation"],
        allow_simulation_fallback=True,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.mark.asyncio
async def test_unknown_provider_is_not_found(tmp_path):
    registry = ProviderRegistry([MockProvider()], settings_for(tmp_path))
    with pytest.raises(NotFoundError):
        await registry.candidates("nope", None)


@pytest.mark.asyncio
async def test_unknown_model_for_explicit_provider_is_rejected(tmp_path):
    registry = ProviderRegistry([MockProvider(models=["mock-small"])], settings_for(tmp_path))
    with pytest.raises(ModelNotFoundError) as exc:
        await registry.candidates("mock", "does-not-exist")
    assert "mock-small" in str(exc.value.details)


@pytest.mark.asyncio
async def test_auto_skips_unhealthy_provider(tmp_path):
    down = MockProvider(fail_before_output=True)
    registry = ProviderRegistry([down, SimulationProvider()], settings_for(tmp_path))
    candidates = await registry.candidates("auto", None)
    assert candidates[0].provider.name == "simulation"
    assert candidates[0].simulated is True


@pytest.mark.asyncio
async def test_no_provider_available_raises_with_hint(tmp_path):
    down = MockProvider(fail_before_output=True)
    registry = ProviderRegistry(
        [down],
        settings_for(tmp_path, provider_chain=["mock"], allow_simulation_fallback=False),
    )
    with pytest.raises(ProviderUnavailableError) as exc:
        await registry.candidates("auto", None)
    assert "hint" in exc.value.details


@pytest.mark.asyncio
async def test_fallback_chain_excludes_simulation_when_disabled(tmp_path):
    down = MockProvider(fail_before_output=True)
    registry = ProviderRegistry(
        [down, SimulationProvider()],
        settings_for(tmp_path, allow_simulation_fallback=False),
    )
    with pytest.raises(ProviderUnavailableError):
        await registry.candidates("auto", None)
