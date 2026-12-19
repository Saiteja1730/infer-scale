"""The labelling rubric for query complexity.

Why a rubric exists at all: there is no public dataset of "this query needs a
7B model" labels, and deriving labels from a model's own answers would be
circular. So the training labels in this project are **synthetic**: they come
from the explicit, reproducible scoring function below, applied to real,
human-written prompts.

That has a consequence worth stating plainly: a classifier trained on these
labels learns to reproduce this rubric, not a human's judgement. The rubric is
documented so anyone can disagree with it, and the training report also scores
the classifier against a hand-labelled set whose labels did not come from the
rubric at all.

Every component is a number between 0 and 1, the weights are written down, and
the label is a threshold on the weighted sum. Nothing here looks at a model's
output or at the answer.

Scale, in words:

* ``simple``   - one short question, one hop, no constraints (most chat turns).
* ``moderate`` - a task with structure: some code or maths, a few constraints,
                 a longer answer, or a few hundred tokens of input.
* ``complex``  - several of those at once, or a long document plus a demanding
                 output, or a multi-step task with explicit requirements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.routing.features import TECHNICAL_MARKERS, QueryFeatures

Complexity = Literal["simple", "moderate", "complex"]

# Weights sum to 1.0. Chosen to reflect what actually costs inference time and
# reasoning depth: how much the query asks for, and how many hops it needs.
WEIGHTS: dict[str, float] = {
    "length": 0.16,
    "reasoning": 0.18,
    "code": 0.12,
    "math": 0.10,
    "constraints": 0.10,
    "output_size": 0.08,
    "context": 0.06,
    "specificity": 0.06,
    # How many separate things the prompt asks for. This is what separates a
    # single-deliverable task from a multi-part one, and it is the signal a
    # short code stub never triggers.
    "deliverables": 0.14,
}

# Thresholds on the weighted score, calibrated once on the training corpus (the
# 50th and 85th percentile of the score distribution) and then frozen, so the
# same prompt always gets the same label and a test split is never labelled
# using knowledge of itself. In words: half of real traffic is simple, and the
# top ~15% is complex.
SIMPLE_MAX = 0.090
MODERATE_MAX = 0.220


@dataclass(slots=True)
class RubricResult:
    label: Complexity
    score: float
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "components": {k: round(v, 4) for k, v in self.components.items()},
        }


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_query(features: QueryFeatures, text: str) -> RubricResult:
    """Score one query and return the label with its component breakdown."""
    components = {
        # 300 tokens is roughly where a single question turns into a task.
        "length": _clamp(features.prompt_tokens / 300.0),
        "reasoning": _clamp(features.reasoning_score),
        "code": _clamp(features.code_score),
        "math": _clamp(features.math_score),
        "constraints": _clamp(features.constraint_count / 6.0),
        "output_size": _clamp(features.output_size_hint),
        # 1500 tokens of supplied context is a document, not a paragraph.
        "context": _clamp(features.context_tokens / 1500.0),
        "specificity": _clamp(
            sum(1 for marker in TECHNICAL_MARKERS if marker in text.lower()) / 4.0
        ),
        # Four separate asks is a multi-part task.
        "deliverables": _clamp(features.instruction_verbs / 4.0),
    }
    score = sum(WEIGHTS[name] * value for name, value in components.items())
    if score < SIMPLE_MAX:
        label: Complexity = "simple"
    elif score < MODERATE_MAX:
        label = "moderate"
    else:
        label = "complex"
    return RubricResult(label=label, score=score, components=components)
