"""Provider registry: discovery, health caching and selection order."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.errors import ModelNotFoundError, NotFoundError, ProviderUnavailableError
from app.core.logging import get_logger
from app.providers.base import ChatProvider, ProviderHealth, ProviderModel

log = get_logger("app.providers.registry")


@dataclass(slots=True)
class Candidate:
    provider: ChatProvider
    model: str
    requested_model: str | None = None
    # Set when this candidate stands in for a provider the caller named but
    # that was unavailable, so the response can say what was substituted.
    fallback_from: str | None = None

    @property
    def simulated(self) -> bool:
        return self.provider.simulated


@dataclass(slots=True)
class Resolution:
    provider: ChatProvider
    model: str
    requested_model: str | None = None
    requested_provider: str | None = None
    fallbacks: list[Candidate] = field(default_factory=list)

    @property
    def simulated(self) -> bool:
        return self.provider.simulated


class ProviderRegistry:
    def __init__(self, providers: list[ChatProvider], settings: Settings) -> None:
        self._providers = {provider.name: provider for provider in providers}
        self._settings = settings
        self._health: dict[str, tuple[float, ProviderHealth]] = {}

    # --- access --------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._providers)

    def get(self, name: str) -> ChatProvider:
        provider = self._providers.get(name)
        if provider is None:
            raise NotFoundError(
                f"Unknown provider '{name}'",
                details={"available": self.names},
            )
        return provider

    def chain(self) -> list[str]:
        ordered = [n for n in self._settings.provider_chain if n in self._providers]
        # Any provider not named in the chain still shows up last.
        ordered += [n for n in self._providers if n not in ordered]
        return ordered

    # --- health --------------------------------------------------------
    async def health(self, name: str, *, refresh: bool = False) -> ProviderHealth:
        provider = self.get(name)
        cached = self._health.get(name)
        ttl = self._settings.provider_health_cache_seconds
        if cached and not refresh and (time.monotonic() - cached[0]) < ttl:
            return cached[1]
        try:
            health = await provider.health()
        except Exception as exc:  # noqa: BLE001 - a broken provider must not 500 the API
            log.warning("provider_health_failed", extra={"provider": name, "error": str(exc)})
            health = ProviderHealth(
                provider=name,
                status="unavailable",
                simulated=provider.simulated,
                detail=f"health check failed: {type(exc).__name__}",
            )
        self._health[name] = (time.monotonic(), health)
        return health

    async def health_all(self, *, refresh: bool = False) -> list[ProviderHealth]:
        return [await self.health(name, refresh=refresh) for name in self.chain()]

    # --- models --------------------------------------------------------
    async def list_models(self, *, refresh: bool = False) -> list[ProviderModel]:
        models: list[ProviderModel] = []
        for name in self.chain():
            health = await self.health(name, refresh=refresh)
            if not health.is_usable:
                continue
            try:
                models.extend(await self.get(name).list_models())
            except Exception as exc:  # noqa: BLE001
                log.warning("provider_list_models_failed", extra={"provider": name, "error": str(exc)})
        return models

    # --- selection -----------------------------------------------------
    async def candidates(
        self, provider_name: str | None, model: str | None
    ) -> list[Candidate]:
        """Ordered providers to try, primary first.

        `provider_name` may be a concrete provider or "auto"/None. An explicit
        provider with an unavailable model raises instead of silently
        switching, because the caller asked for that model by name.
        """
        explicit = bool(provider_name) and provider_name not in ("auto", "any")
        order = [provider_name] if explicit else self.chain()
        candidates: list[Candidate] = []
        seen: set[str] = set()
        unavailable_requested: str | None = None

        for name in order:
            assert name is not None
            provider = self.get(name)
            if (
                provider.simulated
                and not explicit
                and not self._settings.allow_simulation_fallback
            ):
                continue
            health = await self.health(name)
            if not health.is_usable:
                if explicit:
                    unavailable_requested = name
                continue
            try:
                models = await provider.list_models()
            except Exception:  # noqa: BLE001
                models = []
            model_ids = [m.id for m in models]
            if model and model in model_ids:
                chosen = model
            elif model and explicit and model_ids:
                raise ModelNotFoundError(
                    f"Model '{model}' is not available from provider '{name}'",
                    details={"provider": name, "available_models": model_ids},
                )
            elif model and not model_ids and explicit:
                chosen = model  # provider cannot enumerate; let it answer
            else:
                chosen = model_ids[0] if model_ids else provider.default_model()
            if not chosen:
                continue
            if chosen not in seen:
                candidates.append(
                    Candidate(
                        provider=provider,
                        model=chosen,
                        requested_model=model,
                        fallback_from=unavailable_requested
                        if unavailable_requested and provider.name != unavailable_requested
                        else None,
                    )
                )
                seen.add(chosen + "@" + name)

        if explicit and candidates and candidates[0].provider.name != provider_name:
            log.info(
                "provider_fallback_selected",
                extra={"requested": provider_name, "selected": candidates[0].provider.name},
            )
            candidates[0].fallback_from = candidates[0].fallback_from or provider_name

        # Append the rest of the chain as fallbacks, using each provider's own
        # default model (model names are not portable across backends).
        for name in self.chain():
            if any(c.provider.name == name for c in candidates):
                continue
            provider = self._providers[name]
            if provider.simulated and not self._settings.allow_simulation_fallback:
                continue
            health = await self.health(name)
            if not health.is_usable:
                continue
            default_model = provider.default_model()
            if not default_model:
                try:
                    listed = await provider.list_models()
                except Exception:  # noqa: BLE001
                    listed = []
                default_model = listed[0].id if listed else None
            if default_model:
                candidates.append(
                    Candidate(
                        provider=provider,
                        model=default_model,
                        fallback_from=unavailable_requested
                        or (candidates[0].provider.name if candidates else None),
                    )
                )

        if not candidates:
            raise ProviderUnavailableError(
                "No inference provider is available",
                details={
                    "requested_provider": provider_name,
                    "requested_model": model,
                    "chain": self.chain(),
                    "hint": "Start Ollama (`ollama serve`), point LLAMACPP_MODEL_PATH at a "
                    "GGUF file, or set ALLOW_SIMULATION_FALLBACK=true for labelled "
                    "simulation output.",
                },
            )
        return candidates

    async def resolve(self, provider_name: str | None, model: str | None) -> Resolution:
        candidates = await self.candidates(provider_name, model)
        primary = candidates[0]
        return Resolution(
            provider=primary.provider,
            model=primary.model,
            requested_model=model,
            requested_provider=provider_name,
            fallbacks=candidates[1:],
        )

    async def close(self) -> None:
        for provider in self._providers.values():
            await provider.close()
