"""The model router.

Given the query, what is actually available, and what each option would cost,
pick a model and say why. The decision is a data structure, not a log line: the
API returns it, the dashboard renders it, and the request record keeps it.

Policy (`complexity-tier-v1`):

1. Predict query complexity.
2. Map complexity to a target tier: simple -> small (<=1B), moderate -> medium
   (1-4B), complex -> large (>4B).
3. Score every available candidate by how far its tier is from the target, its
   predicted latency, whether it is simulated, and whether its KV cache fits the
   configured memory budget.
4. Choose the lowest score. If the caller pinned a provider or model, do not
   override it: explain the pin instead.

When only one real model exists the router cannot change the model, and it says
so rather than pretending a choice happened. Complexity still drives the
estimates the scheduler uses, and the shortfall is reported per decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.providers.registry import Candidate
from app.routing.complexity import ComplexityClassifier, ComplexityPrediction
from app.routing.features import QueryFeatures, features_from_messages
from app.routing.latency import LatencyPrediction, LatencyPredictor
from app.routing.models import (
    TARGET_TIER,
    ModelArchitecture,
    architecture_for,
    tier_for_params,
    tier_rank,
)

log = get_logger("app.routing.router")


@dataclass(slots=True)
class CandidatePlan:
    provider: str
    model: str
    simulated: bool
    tier: str
    params_billions: float | None
    architecture: ModelArchitecture
    kv_bytes: int
    estimated_total_ms: float
    estimated_ttft_ms: float
    latency_basis: str
    fits_resources: bool
    score: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "simulated": self.simulated,
            "tier": self.tier,
            "params_billions": self.params_billions,
            "architecture": self.architecture.to_dict(),
            "kv_cache_bytes": self.kv_bytes,
            "kv_cache_mb": round(self.kv_bytes / (1024 * 1024), 2),
            "estimated_total_ms": round(self.estimated_total_ms, 1),
            "estimated_ttft_ms": round(self.estimated_ttft_ms, 1),
            "latency_basis": self.latency_basis,
            "fits_resources": self.fits_resources,
            "score": round(self.score, 4),
            "notes": self.notes,
        }


@dataclass(slots=True)
class RoutingDecision:
    enabled: bool
    mode: str
    policy: str
    complexity: ComplexityPrediction
    target_tier: str
    chosen: CandidatePlan
    alternatives: list[CandidatePlan]
    latency: LatencyPrediction
    explanation: list[str]
    input_tokens: int
    output_tokens_budget: int
    kv_cache_bytes: int
    cache_status: str
    concurrency: int
    queue_length: int
    features: QueryFeatures
    pinned: bool = False

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "policy": self.policy,
            "pinned": self.pinned,
            "complexity": self.complexity.to_dict(),
            "target_tier": self.target_tier,
            "chosen": self.chosen.to_dict(),
            "alternatives": [plan.to_dict() for plan in self.alternatives],
            "latency": self.latency.to_dict(),
            "explanation": self.explanation,
            "input_tokens": self.input_tokens,
            "output_tokens_budget": self.output_tokens_budget,
            "kv_cache_bytes": self.kv_cache_bytes,
            "cache_status": self.cache_status,
            "concurrency": self.concurrency,
            "queue_length": self.queue_length,
            "features": self.features.to_dict(),
        }

    def summary_line(self) -> str:
        return (
            f"{self.complexity.label} -> {self.chosen.model} "
            f"({self.chosen.provider}, est {self.chosen.estimated_total_ms:.0f} ms)"
        )


class ModelRouter:
    def __init__(
        self,
        *,
        settings: Settings,
        classifier: ComplexityClassifier,
        predictor: LatencyPredictor,
        embedder: Any | None = None,
    ) -> None:
        self.settings = settings
        self.classifier = classifier
        self.predictor = predictor
        self.embedder = embedder

    # --- helpers -------------------------------------------------------
    async def _embedding(self, text: str) -> list[float] | None:
        """Query embedding, or None when only a weaker embedder is available.

        The classifier was trained on Sentence-Transformer vectors. The hashing
        fallback produces vectors of the same width with different semantics, so
        feeding it in would be a silent distribution shift. It is refused and the
        tabular artifact is used instead.
        """
        if self.embedder is None:
            return None
        if getattr(self.embedder, "is_fallback", False):
            return None
        try:
            return await self.embedder.embed(text)
        except Exception as exc:  # noqa: BLE001
            log.warning("router_embedding_failed", extra={"error": type(exc).__name__})
            return None

    def _architecture(self, candidate: Candidate) -> ModelArchitecture:
        metadata = None
        try:
            metadata = candidate.provider.model_metadata(candidate.model)
        except Exception:  # noqa: BLE001 - metadata is a bonus, not a requirement
            metadata = None
        return architecture_for(
            candidate.model, metadata=metadata, simulated=candidate.simulated
        )

    def _plan(
        self,
        candidate: Candidate,
        *,
        input_tokens: int,
        output_tokens: int,
        concurrency: int,
        queue_length: int,
        cache_status: str,
        target_tier: str,
        kv_budget_bytes: int,
    ) -> CandidatePlan:
        architecture = self._architecture(candidate)
        context_tokens = input_tokens + output_tokens
        kv_bytes = architecture.kv_bytes(context_tokens)
        fits = architecture.allocates_kv is False or kv_bytes <= kv_budget_bytes
        if architecture.context_length and context_tokens > architecture.context_length:
            fits = False
        quantization = "unknown"
        try:
            for model in getattr(candidate.provider, "_models", []) or []:
                if getattr(model, "id", None) == candidate.model and model.quantization:
                    quantization = model.quantization.split(" ")[0]
                    break
        except Exception:  # noqa: BLE001
            pass
        if quantization == "unknown" and "q4_k_m" in candidate.model.lower():
            quantization = "Q4_K_M"
        latency = self.predictor.predict(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=candidate.model,
            quantization=quantization,
            provider=candidate.provider.name,
            concurrency=concurrency,
            queue_length=queue_length,
            cache_status=cache_status,
        )
        tier = tier_for_params(architecture.params_billions)
        tier_distance = (
            abs(tier_rank(tier) - tier_rank(target_tier))
            if tier != "unknown"
            else 1
        )
        score = tier_distance + latency.total_ms / 10_000.0
        notes: list[str] = []
        if candidate.simulated:
            score += 2.0
            notes.append("simulated provider: runs no model, deprioritised")
        if not fits:
            score += 5.0
            notes.append(
                f"KV cache estimate {kv_bytes / (1024 * 1024):.1f} MB exceeds the "
                f"{kv_budget_bytes / (1024 * 1024):.0f} MB budget or the context window"
            )
        if candidate.fallback_from:
            notes.append(f"stand-in for unavailable provider '{candidate.fallback_from}'")
        return CandidatePlan(
            provider=candidate.provider.name,
            model=candidate.model,
            simulated=candidate.simulated,
            tier=tier,
            params_billions=architecture.params_billions,
            architecture=architecture,
            kv_bytes=kv_bytes,
            estimated_total_ms=latency.total_ms,
            estimated_ttft_ms=latency.ttft_ms,
            latency_basis=latency.basis,
            fits_resources=fits,
            score=score,
            notes=notes,
        )

    # --- decision ------------------------------------------------------
    async def decide(
        self,
        *,
        messages: list[dict[str, str]],
        prompt_tokens: int,
        context_tokens: int,
        output_tokens: int,
        candidates: list[Candidate],
        concurrency: int = 1,
        queue_length: int = 0,
        cache_status: str = "miss",
        pinned: bool = False,
        requested_provider: str | None = None,
        requested_model: str | None = None,
    ) -> RoutingDecision:
        features = features_from_messages(
            messages, prompt_tokens=prompt_tokens, context_tokens=context_tokens
        )
        text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                text = message.get("content", "")
                break
        embedding = await self._embedding(text)
        complexity = self.classifier.predict(features, embedding=embedding)
        target_tier = TARGET_TIER.get(complexity.label, "small")
        kv_budget = self.settings.scheduler_max_kv_bytes

        plans = [
            self._plan(
                candidate,
                input_tokens=prompt_tokens,
                output_tokens=output_tokens,
                concurrency=concurrency,
                queue_length=queue_length,
                cache_status=cache_status,
                target_tier=target_tier,
                kv_budget_bytes=kv_budget,
            )
            for candidate in candidates
        ]
        plans.sort(key=lambda plan: plan.score)
        chosen = plans[0]

        if pinned:
            mode = "pinned"
        elif len({plan.model for plan in plans}) == 1:
            mode = "single-model"
        else:
            mode = "model-choice"

        explanation: list[str] = [
            f"Complexity: {complexity.label} (confidence {complexity.confidence:.2f}) from "
            f"{complexity.model_name} [{complexity.mode}].",
            f"Target tier for {complexity.label} queries: {target_tier} "
            f"(<=1B small, 1-4B medium, >4B large).",
        ]
        if complexity.is_fallback:
            explanation.append(
                f"Complexity came from the heuristic fallback: {complexity.fallback_reason}."
            )
        if pinned:
            explanation.append(
                "Caller pinned "
                + (f"model '{requested_model}'" if requested_model else f"provider '{requested_provider}'")
                + "; the router did not override that choice."
            )
        for plan in plans:
            availability = "available" if not plan.simulated else "available (simulated)"
            explanation.append(
                f"Candidate {plan.model} on {plan.provider}: {availability}, tier {plan.tier}, "
                f"predicted {plan.estimated_total_ms:.0f} ms "
                f"[{plan.latency_basis}], KV cache "
                f"{plan.kv_bytes / (1024 * 1024):.1f} MB "
                f"({'fits' if plan.fits_resources else 'does not fit'} the budget)"
                + (f" - {'; '.join(plan.notes)}" if plan.notes else "")
                + "."
            )
        explanation.append(
            f"Chosen: {chosen.model} on {chosen.provider} "
            f"(score {chosen.score:.2f} = tier distance {abs(tier_rank(chosen.tier) - tier_rank(target_tier))}"
            f" + latency term {chosen.estimated_total_ms / 10_000.0:.2f}"
            + (", plus penalties for simulation or resource fit" if chosen.simulated or not chosen.fits_resources else "")
            + ")."
        )
        if mode == "single-model":
            explanation.append(
                "Only one model was available, so complexity did not change the model choice; "
                "it set the expected cost and the memory estimate the scheduler uses."
            )
        elif chosen.tier != target_tier and chosen.tier != "unknown":
            explanation.append(
                f"No {target_tier}-tier model was available for a {complexity.label} query; "
                f"served with the closest available tier ({chosen.tier})."
            )

        latency = self.predictor.predict(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            model=chosen.model,
            quantization="Q4_K_M" if "q4_k_m" in chosen.model.lower() else None,
            provider=chosen.provider,
            concurrency=concurrency,
            queue_length=queue_length,
            cache_status=cache_status,
        )
        return RoutingDecision(
            enabled=self.settings.routing_enabled,
            mode=mode,
            policy="complexity-tier-v1",
            complexity=complexity,
            target_tier=target_tier,
            chosen=chosen,
            alternatives=plans[1:],
            latency=latency,
            explanation=explanation,
            input_tokens=prompt_tokens,
            output_tokens_budget=output_tokens,
            kv_cache_bytes=chosen.kv_bytes,
            cache_status=cache_status,
            concurrency=concurrency,
            queue_length=queue_length,
            features=features,
            pinned=pinned,
        )
