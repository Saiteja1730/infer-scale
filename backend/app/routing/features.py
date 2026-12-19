"""Query features shared by the complexity classifier and the router.

There is exactly one implementation of a feature: the training pipeline in
``ml/`` imports this module, and the serving path calls it. A feature cannot
mean one thing at training time and another at inference time.

Every feature here is computed from the request itself, so it is available
before a token is generated. Nothing looks at the answer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# --- patterns ---------------------------------------------------------
CODE_FENCE_RE = re.compile(r"```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
SENTENCE_RE = re.compile(r"[.!?]+(?:\s|$)")
MATH_SYMBOL_RE = re.compile(r"[=+*/^<>≤≥∑∫√π∞±×÷]|(?<![A-Za-z])-(?![A-Za-z])")
LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*•])\s+")
WORD_COUNT_HINT_RE = re.compile(r"\b(\d{2,5})\s*(?:-|\s)?words?\b", re.IGNORECASE)

TASK_TYPES: tuple[str, ...] = (
    "qa",
    "code",
    "math",
    "reasoning",
    "summarization",
    "extraction",
    "creative",
    "translation",
    "rewriting",
)

TASK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "code": (
        "code", "function", "class ", "debug", "bug", "compile", "python",
        "javascript", "typescript", "sql", "api", "refactor", "unit test",
        "regex", "algorithm", "docker", "git ", "stack trace", "exception",
        "endpoint", "database schema", "typescript", "java", "c++", "rust",
    ),
    "math": (
        "calculate", "solve", "equation", "integral", "derivative",
        "probability", "matrix", "prove", "theorem", "sum of", "percentage",
        "algebra", "geometry", "statistics", "variance", "eigen",
    ),
    "summarization": (
        "summarize", "summarise", "summary", "tl;dr", "condense", "shorten",
        "key points", "main points", "in one sentence",
    ),
    "extraction": (
        "extract", "list all", "parse", "pull out", "find all", "table from",
        "convert to json", "convert to csv", "fields", "schema from",
    ),
    "creative": (
        "write a story", "poem", "song", "screenplay", "fiction", "character",
        "creative", "imagine", "haiku", "lyrics", "narrative", "dialogue",
    ),
    "reasoning": (
        "explain", "why ", "how does", "compare", "trade-off", "tradeoff",
        "analyze", "analyse", "evaluate", "design", "plan ", "step by step",
        "reason", "argue", "critique", "implications", "strategy", "decide",
        "which is better", "pros and cons", "root cause",
    ),
    "translation": (
        "translate", "in spanish", "in french", "in german", "in hindi",
        "in telugu", "in japanese", "into english", "in tamil",
    ),
    "rewriting": (
        "rewrite", "rephrase", "paraphrase", "proofread", "grammar", "tone",
        "polish", "edit this", "make it shorter", "make it formal",
    ),
}

REASONING_MARKERS: tuple[str, ...] = (
    "explain", "why", "compare", "contrast", "trade-off", "tradeoff",
    "analyze", "analyse", "evaluate", "design", "step by step", "reason",
    "critique", "implications", "strategy", "justify", "derive", "prove",
    "what if", "how would", "optimize", "optimi", "root cause", "diagnose",
)

CONSTRAINT_MARKERS: tuple[str, ...] = (
    "must ", "should ", "ensure", "only ", "don't ", "do not ", "at least",
    "at most", "no more than", "no fewer than", "include ", "exclude ",
    "format", "return as", "in json", "as a table", "bullet", "without ",
    "constraint", "requirement", "within ", "exactly ",
)

INSTRUCTION_VERBS: tuple[str, ...] = (
    "write", "explain", "list", "create", "generate", "provide", "give",
    "design", "build", "analyze", "analyse", "translate", "summarize",
    "summarise", "compare", "implement", "debug", "rewrite", "extract",
    "calculate", "solve", "evaluate", "describe", "outline", "draft",
    "suggest", "recommend", "fix", "improve", "review",
)

OUTPUT_SIZE_MARKERS: tuple[str, ...] = (
    "detailed", "in detail", "essay", "report", "comprehensive", "thorough",
    "long", "paragraph", "pages", "section", "step-by-step guide", "tutorial",
    "with examples", "multiple examples", "table", "list of",
)

TECHNICAL_MARKERS: tuple[str, ...] = (
    "kubernetes", "docker", "redis", "postgres", "latency", "throughput",
    "quantization", "transformer", "embedding", "gradient", "compiler",
    "kernel", "memory", "cache", "protocol", "distributed", "concurrency",
    "asynchronous", "vector", "inference", "tokenizer", "architecture",
    "pipeline", "scheduler", "observability", "benchmark",
)


def _count_any(text: str, needles: tuple[str, ...]) -> int:
    return sum(text.count(needle) for needle in needles)


def classify_task(text: str) -> tuple[str, dict[str, int]]:
    """Pick the dominant task type from keyword evidence.

    Returns the task type and the raw evidence per type so a decision can be
    explained rather than asserted.
    """
    lowered = text.lower()
    scores: dict[str, int] = {task: _count_any(lowered, words) for task, words in TASK_KEYWORDS.items()}
    if "```" in text:
        scores["code"] += 3
    if MATH_SYMBOL_RE.search(text) and NUMBER_RE.search(text):
        scores["math"] += 1
    best = max(scores.items(), key=lambda item: (item[1], item[0] == "qa"))
    if best[1] == 0:
        return "qa", scores
    return best[0], scores


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


@dataclass(slots=True)
class QueryFeatures:
    """Everything the router knows about a query before generation."""

    prompt_tokens: int
    text_chars: int
    word_count: int
    sentence_count: int
    question_marks: int
    code_score: float
    math_score: float
    reasoning_score: float
    constraint_count: int
    context_tokens: int
    turn_depth: int
    task_type: str
    avg_word_length: float
    unique_word_ratio: float
    numeric_density: float
    instruction_verbs: int
    output_size_hint: float
    task_scores: dict[str, int] = field(default_factory=dict)

    # --- vector form ---------------------------------------------------
    def numeric_vector(self) -> list[float]:
        """Fixed-order numeric vector; the model's tabular branch.

        Log transforms keep long prompts from dominating: a 4000-token prompt
        is not 100x more complex than a 40-token one.
        """
        return [
            math.log1p(self.prompt_tokens),
            math.log1p(self.text_chars),
            math.log1p(self.word_count),
            math.log1p(self.sentence_count),
            float(min(self.question_marks, 6)),
            self.code_score,
            self.math_score,
            self.reasoning_score,
            math.log1p(self.constraint_count),
            math.log1p(self.context_tokens),
            float(min(self.turn_depth, 8)),
            self.avg_word_length,
            self.unique_word_ratio,
            self.numeric_density,
            math.log1p(self.instruction_verbs),
            self.output_size_hint,
        ] + [1.0 if self.task_type == name else 0.0 for name in TASK_TYPES]

    @staticmethod
    def vector_names() -> list[str]:
        return [
            "log_prompt_tokens",
            "log_text_chars",
            "log_word_count",
            "log_sentence_count",
            "question_marks",
            "code_score",
            "math_score",
            "reasoning_score",
            "log_constraint_count",
            "log_context_tokens",
            "turn_depth",
            "avg_word_length",
            "unique_word_ratio",
            "numeric_density",
            "log_instruction_verbs",
            "output_size_hint",
        ] + [f"task_{name}" for name in TASK_TYPES]

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "text_chars": self.text_chars,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "question_marks": self.question_marks,
            "code_score": round(self.code_score, 4),
            "math_score": round(self.math_score, 4),
            "reasoning_score": round(self.reasoning_score, 4),
            "constraint_count": self.constraint_count,
            "context_tokens": self.context_tokens,
            "turn_depth": self.turn_depth,
            "task_type": self.task_type,
            "avg_word_length": round(self.avg_word_length, 3),
            "unique_word_ratio": round(self.unique_word_ratio, 3),
            "numeric_density": round(self.numeric_density, 4),
            "instruction_verbs": self.instruction_verbs,
            "output_size_hint": round(self.output_size_hint, 4),
        }


def extract_features(
    text: str,
    *,
    prompt_tokens: int,
    context_tokens: int = 0,
    turn_depth: int = 0,
) -> QueryFeatures:
    """Build features for one query.

    `prompt_tokens` is supplied by the caller because the gateway already
    estimates it with its own tokenizer path; passing it in keeps one source
    of truth for that number.
    """
    words = WORD_RE.findall(text)
    word_count = len(words)
    lowered = text.lower()
    sentences = max(1, len(SENTENCE_RE.findall(text)) or (1 if text.strip() else 0))
    task_type, task_scores = classify_task(text)

    fences = len(CODE_FENCE_RE.findall(text))
    inline = len(INLINE_CODE_RE.findall(text))
    code_keyword_hits = _count_any(lowered, TASK_KEYWORDS["code"])
    code_score = _clamp(0.35 * min(fences, 3) + 0.12 * min(inline, 4) + 0.1 * min(code_keyword_hits, 4))

    math_symbols = len(MATH_SYMBOL_RE.findall(text))
    math_keyword_hits = _count_any(lowered, TASK_KEYWORDS["math"])
    math_score = _clamp(0.08 * min(math_symbols, 6) + 0.18 * min(math_keyword_hits, 3))

    reasoning_hits = _count_any(lowered, REASONING_MARKERS)
    reasoning_score = _clamp(0.22 * min(reasoning_hits, 4) + (0.25 if "step by step" in lowered else 0.0))

    constraints = _count_any(lowered, CONSTRAINT_MARKERS) + len(LIST_MARKER_RE.findall(text))

    verbs = sum(1 for word in words if word.lower() in INSTRUCTION_VERBS)
    verbs += sum(1 for marker in INSTRUCTION_VERBS if lowered.startswith(marker + " "))

    size_hint = _clamp(0.2 * _count_any(lowered, OUTPUT_SIZE_MARKERS))
    word_target = WORD_COUNT_HINT_RE.search(text)
    if word_target:
        size_hint = _clamp(max(size_hint, min(int(word_target.group(1)) / 1200.0, 1.0)))

    technical = _count_any(lowered, TECHNICAL_MARKERS)
    if technical:
        reasoning_score = _clamp(reasoning_score + 0.05 * min(technical, 3))

    unique_ratio = len({word.lower() for word in words}) / word_count if word_count else 0.0
    avg_word_length = (sum(len(word) for word in words) / word_count) if word_count else 0.0
    numeric_density = len(NUMBER_RE.findall(text)) / max(word_count, 1)

    return QueryFeatures(
        prompt_tokens=prompt_tokens,
        text_chars=len(text),
        word_count=word_count,
        sentence_count=sentences,
        question_marks=text.count("?"),
        code_score=code_score,
        math_score=math_score,
        reasoning_score=reasoning_score,
        constraint_count=constraints,
        context_tokens=context_tokens,
        turn_depth=turn_depth,
        task_type=task_type,
        avg_word_length=avg_word_length,
        unique_word_ratio=unique_ratio,
        numeric_density=numeric_density,
        instruction_verbs=verbs,
        output_size_hint=size_hint,
        task_scores=task_scores,
    )


def features_from_messages(
    messages: list[dict[str, str]],
    *,
    prompt_tokens: int,
    context_tokens: int = 0,
) -> QueryFeatures:
    """Features for a chat request: the current user turn plus its context."""
    text = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            text = message.get("content", "")
            break
    if not text and messages:
        text = messages[-1].get("content", "")
    turn_depth = sum(1 for message in messages if message.get("role") == "assistant")
    return extract_features(
        text,
        prompt_tokens=prompt_tokens,
        context_tokens=context_tokens,
        turn_depth=turn_depth,
    )
