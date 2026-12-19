"""Scoring for the quality evaluation.

Every check here answers one question with a rule, not with a model's opinion,
because a model grading a model is not evidence of correctness. The rules are:

``contains_all``  every listed substring is present (case-insensitive).
``regex_any``     at least one pattern matches.
``regex_none``    none of the patterns match (used for negation traps).
``numeric``       a number in the answer equals the expected value within a
                  tolerance; the last number is used, because models often show
                  working and end with the answer.
``exact_match``   the normalized answer equals the expected string exactly.
``json_schema``   the answer parses as JSON and satisfies the given schema
                  (a small validator supporting type, required, properties,
                  items, enum, minItems and maxItems).
``json_value``    a dotted path inside the parsed JSON equals a value.
``grounded``      every required fact appears and no forbidden value does.

A second, softer signal is computed for every item: cosine similarity between
the answer and the reference under the same sentence-embedding model the cache
uses. It is reported separately and is **not** used to decide correctness.
Semantic similarity measures shared meaning, not truth: "the refund window is 30
days" and "the refund window is 14 days" are almost identical in embedding
space and only one of them is right. The reports say this in as many words.

A check that could not run (no answer, unparsable JSON) records ``passed:
False`` with the reason, and the item's ``score`` is 0.0. ``None`` is reserved
for "not applicable", so an average never silently swallows a failure.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, collapse whitespace, drop surrounding quotes and punctuation noise."""
    if not text:
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", text.strip().lower())
    return cleaned.strip(" \t\n\"'`.,;:!?")


def extract_last_number(text: str) -> float | None:
    matches = _NUMBER_RE.findall(text or "")
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:  # pragma: no cover - the regex only yields numbers
        return None


# --- JSON schema ------------------------------------------------------
_TYPE_CHECKS = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
    "null": lambda value: value is None,
}


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of violations; an empty list means the value conforms.

    Deliberately small: the dataset uses a handful of keywords, and a
    hand-written validator keeps the harness free of a schema-library version
    skew that could change a stored score between runs.
    """
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type:
        checker = _TYPE_CHECKS.get(expected_type)
        if checker is None:
            errors.append(f"{path}: unsupported schema type {expected_type!r}")
        elif not checker(value):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']!r}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required key {key!r}")
        for key, subschema in (schema.get("properties") or {}).items():
            if key in value:
                errors.extend(validate_json_schema(value[key], subschema, f"{path}.{key}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: expected at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: expected at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if item_schema:
            for index, entry in enumerate(value):
                errors.extend(validate_json_schema(entry, item_schema, f"{path}[{index}]"))
    return errors


def parse_json_answer(text: str) -> tuple[Any, str | None]:
    """Parse JSON out of a model answer, tolerating a code fence or a preamble.

    Returns ``(value, error)``. Only the first balanced object or array is
    tried, so a trailing explanation does not invalidate an otherwise valid
    answer. If nothing parses, the value is None and the error explains why.
    """
    if not text or not text.strip():
        return None, "empty answer"
    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError:
        pass
    start_positions = [pos for pos in (candidate.find("{"), candidate.find("[")) if pos >= 0]
    if not start_positions:
        return None, "no JSON object or array found"
    start = min(start_positions)
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(candidate)):
        char = candidate[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                snippet = candidate[start : index + 1]
                try:
                    return json.loads(snippet), None
                except json.JSONDecodeError as exc:
                    return None, f"invalid JSON: {exc.msg}"
    return None, "unbalanced JSON"


def resolve_json_path(value: Any, path: str) -> tuple[bool, Any]:
    if path in ("", None):
        return True, value
    current = value
    for part in str(path).split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return False, None
    return True, current


# --- checks -----------------------------------------------------------


@dataclass
class CheckOutcome:
    name: str
    passed: bool
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass
class ItemScore:
    item_id: str
    category: str
    correct: bool
    score: float
    checks: list[CheckOutcome] = field(default_factory=list)
    exact_match: bool | None = None
    json_valid: bool | None = None
    grounded: bool | None = None
    semantic_similarity: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "category": self.category,
            "correct": self.correct,
            "score": round(self.score, 4),
            "checks": [check.to_dict() for check in self.checks],
            "exact_match": self.exact_match,
            "json_valid": self.json_valid,
            "grounded": self.grounded,
            "semantic_similarity": (
                round(self.semantic_similarity, 4)
                if self.semantic_similarity is not None
                else None
            ),
            "notes": self.notes,
        }


def _run_check(check: dict[str, Any], answer: str, parsed: Any, parse_error: str | None) -> CheckOutcome:
    kind = check.get("type")
    lowered = normalize_text(answer)

    if kind == "contains_all":
        missing = [value for value in check["values"] if normalize_text(value) not in lowered]
        return CheckOutcome(
            "contains_all",
            not missing,
            None if not missing else f"missing {missing}",
        )
    if kind == "regex_any":
        for pattern in check["patterns"]:
            if re.search(pattern, lowered, re.IGNORECASE):
                return CheckOutcome("regex_any", True, f"matched {pattern!r}")
        return CheckOutcome("regex_any", False, f"no match for {check['patterns']}")
    if kind == "regex_none":
        for pattern in check["patterns"]:
            if re.search(pattern, lowered, re.IGNORECASE):
                return CheckOutcome("regex_none", False, f"matched forbidden {pattern!r}")
        return CheckOutcome("regex_none", True, None)
    if kind == "numeric":
        expected = float(check["value"])
        tolerance = float(check.get("tolerance", 0.0))
        found = extract_last_number(answer)
        if found is None:
            return CheckOutcome("numeric", False, "no number in the answer")
        ok = abs(found - expected) <= tolerance
        return CheckOutcome("numeric", ok, f"found {found}, expected {expected}")
    if kind == "exact_match":
        ok = lowered == normalize_text(check["value"])
        return CheckOutcome("exact_match", ok, None if ok else "answer differs from the key")
    if kind == "json_schema":
        if parsed is None:
            return CheckOutcome("json_schema", False, parse_error or "no JSON parsed")
        violations = validate_json_schema(parsed, check["schema"])
        return CheckOutcome(
            "json_schema", not violations, None if not violations else "; ".join(violations[:3])
        )
    if kind == "json_value":
        if parsed is None:
            return CheckOutcome("json_value", False, parse_error or "no JSON parsed")
        found, value = resolve_json_path(parsed, check.get("path", ""))
        if not found:
            return CheckOutcome("json_value", False, f"path {check.get('path')!r} absent")
        ok = value == check["equals"]
        return CheckOutcome("json_value", ok, f"found {value!r}, expected {check['equals']!r}")
    if kind == "grounded":
        missing = [
            value for value in check.get("must_include", []) if normalize_text(value) not in lowered
        ]
        forbidden = [
            value for value in check.get("must_exclude", []) if normalize_text(value) in lowered
        ]
        ok = not missing and not forbidden
        detail = None
        if missing:
            detail = f"missing {missing}"
        if forbidden:
            detail = (detail + "; " if detail else "") + f"contains {forbidden}"
        return CheckOutcome("grounded", ok, detail)
    return CheckOutcome(str(kind), False, f"unknown check type {kind!r}")


def score_item(item: dict[str, Any], answer: str) -> ItemScore:
    """Score one answer against one dataset item."""
    parsed, parse_error = parse_json_answer(answer)
    outcomes: list[CheckOutcome] = []
    for check in item.get("checks", []):
        outcomes.append(_run_check(check, answer, parsed, parse_error))

    correct = bool(outcomes) and all(outcome.passed for outcome in outcomes)
    passed = sum(1 for outcome in outcomes if outcome.passed)
    score = passed / len(outcomes) if outcomes else 0.0

    exact = None
    if item.get("expected"):
        exact = normalize_text(answer) == normalize_text(item["expected"])

    json_valid = None
    if item.get("category") == "json":
        json_valid = parsed is not None

    grounded = None
    if item.get("category") == "grounded":
        grounded = correct

    notes: list[str] = []
    if not answer.strip():
        notes.append("empty answer")
    if parse_error and item.get("category") == "json":
        notes.append(parse_error)

    return ItemScore(
        item_id=item["id"],
        category=item["category"],
        correct=correct,
        score=score,
        checks=outcomes,
        exact_match=exact,
        json_valid=json_valid,
        grounded=grounded,
        notes=notes,
    )


# --- semantic similarity ---------------------------------------------


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return float(dot / (norm_left * norm_right))


def attach_similarity(
    scores: list[ItemScore],
    items: dict[str, dict[str, Any]],
    answers: dict[str, str],
    embedder,
) -> None:
    """Fill ``semantic_similarity`` for every item that has a reference answer.

    Embedding the answer and the reference with the same model the cache uses
    keeps one definition of "similar" in the project. A failure here is
    recorded as no similarity rather than as zero similarity.
    """
    if embedder is None:
        return
    for score in scores:
        item = items.get(score.item_id)
        if item is None:
            continue
        reference = item.get("reference") or item.get("expected") or ""
        answer = answers.get(score.item_id, "")
        if not reference.strip() or not answer.strip():
            continue
        try:
            vectors = embedder.encode([answer, reference], normalize_embeddings=True)
            # float(), not numpy.float32: the payload is JSON, and a
            # float32 breaks json.dumps at the very end of a long run.
            score.semantic_similarity = float(
                cosine_similarity(list(vectors[0]), list(vectors[1]))
            )
        except Exception:  # noqa: BLE001 - similarity is a soft signal, never fatal
            score.notes.append("semantic similarity unavailable")
