"""Phase 3: query complexity, model routing, latency prediction.

The router answers one question per request: given what the query looks like,
what is available, and what it will cost, which model should serve it and why.
Every decision carries its own explanation; nothing is inferred silently.
"""

from app.routing.complexity import ComplexityClassifier, ComplexityPrediction
from app.routing.latency import LatencyPredictor, LatencyPrediction
from app.routing.models import ModelArchitecture, architecture_for
from app.routing.router import ModelRouter, RoutingDecision

__all__ = [
    "ComplexityClassifier",
    "ComplexityPrediction",
    "LatencyPredictor",
    "LatencyPrediction",
    "ModelArchitecture",
    "ModelRouter",
    "RoutingDecision",
    "architecture_for",
]
