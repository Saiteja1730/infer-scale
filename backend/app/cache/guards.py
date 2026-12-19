"""Reuse guards.

Two separate jobs live here.

**Before a lookup** (`decide_cacheability`): should this request touch the cache
at all? Sensitive, personalised and time-sensitive requests must not. A cached
answer that leaks another request's context, or that states yesterday's price
today, is worse than no cache.

**Before a reuse** (`validate_candidate`): a semantic match is a similarity
score, not a proof. Numbers, dates and negation are extracted and compared
exactly, because "3 business days" and "30 business days" are 0.99 similar and
completely different answers. The stored entry must also agree on scope, model,
generation parameters, system instructions and documents.

Every rejection carries a machine-readable reason, which is what the dashboard
breaks down. Nothing here is probabilistic except the embedding score itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.cache.keys import normalize_text

# --- sensitivity -----------------------------------------------------------

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "email_address"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "card_number"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "ssn"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "national_id"),
    (re.compile(r"\b(?:\+?\d[\d\s-]{8,}\d)\b"), "phone_number"),
)

_SENSITIVE_TERMS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "api key",
        "apikey",
        "access token",
        "secret key",
        "private key",
        "credentials",
        "my account",
        "account number",
        "my balance",
        "bank balance",
        "card number",
        "cvv",
        "my order",
        "order number",
        "invoice number",
        "my salary",
        "my address",
        "home address",
        "my prescription",
        "diagnosis",
        "medical record",
        "my medication",
        "aadhaar",
        "pan number",
        "passport number",
        "my password",
        "confidential",
        "internal only",
    }
)

# --- time sensitivity ------------------------------------------------------

_DYNAMIC_TERMS: frozenset[str] = frozenset(
    {
        "today",
        "tonight",
        "tomorrow",
        "yesterday",
        "right now",
        "currently",
        "current",
        "latest",
        "newest",
        "most recent",
        "this morning",
        "this afternoon",
        "this evening",
        "this week",
        "this month",
        "this year",
        "next week",
        "last week",
        "so far",
        "at the moment",
        "as of",
        "upcoming",
        "recently",
        "live",
        "weather",
        "forecast",
        "stock price",
        "share price",
        "exchange rate",
        "headlines",
        "breaking news",
        "who won",
        "in stock",
        "trending",
        "how much does it cost",
        "how old is",
    }
)

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_NUMBER_WORDS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_NEGATIONS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "nobody",
        "nothing",
        "neither",
        "nor",
        "without",
        "except",
        "cannot",
        "hardly",
        "barely",
        "exclude",
        "excluding",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "and",
        "or",
        "if",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "as",
        "at",
        "by",
        "from",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "please",
        "i",
        "you",
        "we",
        "they",
        "me",
        "my",
        "your",
        "our",
        "their",
    }
)

_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s?%?")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'-]*")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_MONTH_DAY_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_DAY_MONTH_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS) + r")[a-z]*\.?(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)


def _expand_contractions(text: str) -> str:
    text = re.sub(r"\bcan't\b", "can not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bwon't\b", "will not", text, flags=re.IGNORECASE)
    text = re.sub(r"\bshan't\b", "shall not", text, flags=re.IGNORECASE)
    text = re.sub(r"n't\b", " not", text, flags=re.IGNORECASE)
    return text


def _canonical_number(raw: str) -> str:
    value = raw.strip().replace(",", "").replace(" ", "")
    percent = value.endswith("%")
    if percent:
        value = value[:-1]
    if value.startswith("+"):
        value = value[1:]
    try:
        if "." in value:
            number = float(value)
            text = f"{number:.6f}".rstrip("0").rstrip(".")
        else:
            text = str(int(value))
    except ValueError:  # pragma: no cover - the regex already guarantees digits
        text = value
    return f"{text}%" if percent else text


def extract_numbers(text: str) -> tuple[str, ...]:
    """Numeric literals, canonicalised, in the order they appear."""
    values = [_canonical_number(match.group(0)) for match in _NUMBER_RE.finditer(text)]
    for token in _WORD_RE.findall(text.lower()):
        if token in _NUMBER_WORDS:
            values.append(str(_NUMBER_WORDS[token]))
    return tuple(values)


def extract_dates(text: str) -> tuple[str, ...]:
    """Explicit calendar dates only. Bare years are left to the number check."""
    dates: list[str] = []
    for year, month, day in _ISO_DATE_RE.findall(text):
        dates.append(f"{int(year):04d}-{int(month):02d}-{int(day):02d}")
    for day, month, year in _SLASH_DATE_RE.findall(text):
        suffix = f"{int(year):04d}" if len(year) == 4 else year
        dates.append(f"{int(day):02d}/{int(month):02d}/{suffix}")
    for month_name, day, year in _MONTH_DAY_RE.findall(text):
        suffix = f"-{int(year):04d}" if year else ""
        dates.append(f"{_MONTHS[month_name.lower()[:3]]:02d}-{int(day):02d}{suffix}")
    for day, month_name, year in _DAY_MONTH_RE.findall(text):
        suffix = f"-{int(year):04d}" if year else ""
        dates.append(f"{_MONTHS[month_name.lower()[:3]]:02d}-{int(day):02d}{suffix}")
    return tuple(dates)


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(_expand_contractions(text.lower()))


def content_tokens(text: str) -> frozenset[str]:
    return frozenset(token for token in _tokens(text) if token not in _STOPWORDS and len(token) > 1)


def negation_scopes(text: str) -> tuple[str, ...]:
    """`negation -> next content word` pairs, so a flipped target is visible.

    "the flag is not red" and "the flag is not blue" share one negation but
    negate different things; comparing only the count would miss that.
    """
    tokens = _tokens(text)
    scopes: list[str] = []
    for index, token in enumerate(tokens):
        if token not in _NEGATIONS:
            continue
        for follower in tokens[index + 1 : index + 4]:
            if follower in _STOPWORDS or follower in _NEGATIONS:
                continue
            scopes.append(f"{token}:{follower}")
            break
        else:
            scopes.append(f"{token}:")
    return tuple(sorted(scopes))


@dataclass(slots=True)
class QueryFeatures:
    text: str
    tokens: frozenset[str]
    numbers: tuple[str, ...]
    dates: tuple[str, ...]
    negations: tuple[str, ...]
    sensitive: bool = False
    sensitive_kinds: tuple[str, ...] = ()
    dynamic: bool = False
    dynamic_hits: tuple[str, ...] = ()

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "token_count": self.token_count,
            "numbers": list(self.numbers),
            "dates": list(self.dates),
            "negations": list(self.negations),
            "sensitive": self.sensitive,
            "sensitive_kinds": list(self.sensitive_kinds),
            "dynamic": self.dynamic,
            "dynamic_hits": list(self.dynamic_hits),
        }


def detect_sensitive(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    kinds: list[str] = []
    for pattern, label in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            kinds.append(label)
    for term in _SENSITIVE_TERMS:
        if term in lowered:
            kinds.append(term.replace(" ", "_"))
    return tuple(dict.fromkeys(kinds))


def detect_dynamic(text: str, now: datetime | None = None) -> tuple[str, ...]:
    lowered = f" {re.sub(r'[^a-z0-9]+', ' ', text.lower())} "
    hits = [term for term in _DYNAMIC_TERMS if f" {term} " in lowered]
    moment = now or datetime.now(tz=timezone.utc)
    if re.search(rf"\b{moment.year}\b", text):
        hits.append(str(moment.year))
    month_names = {name: index for index, name in enumerate(
        ["january", "february", "march", "april", "may", "june", "july",
         "august", "september", "october", "november", "december"], start=1)}
    for name, index in month_names.items():
        if index == moment.month and re.search(rf"\b{name}\b", lowered):
            hits.append(name)
    return tuple(dict.fromkeys(hits))


def analyze_query(text: str, now: datetime | None = None) -> QueryFeatures:
    normalized = normalize_text(text)
    sensitive_kinds = detect_sensitive(normalized)
    dynamic_hits = detect_dynamic(normalized, now=now)
    return QueryFeatures(
        text=normalized,
        tokens=content_tokens(normalized),
        numbers=extract_numbers(normalized),
        dates=extract_dates(normalized),
        negations=negation_scopes(normalized),
        sensitive=bool(sensitive_kinds),
        sensitive_kinds=sensitive_kinds,
        dynamic=bool(dynamic_hits),
        dynamic_hits=dynamic_hits,
    )


@dataclass(slots=True)
class GuardDecision:
    """What the cache is allowed to do with this request."""

    cacheable: bool
    exact_allowed: bool
    semantic_allowed: bool
    bypass_reasons: tuple[str, ...] = ()
    semantic_skip_reason: str | None = None
    features: QueryFeatures | None = None

    @property
    def bypass_reason(self) -> str | None:
        return self.bypass_reasons[0] if self.bypass_reasons else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cacheable": self.cacheable,
            "exact_allowed": self.exact_allowed,
            "semantic_allowed": self.semantic_allowed,
            "bypass_reasons": list(self.bypass_reasons),
            "semantic_skip_reason": self.semantic_skip_reason,
        }


def decide_cacheability(
    *,
    features: QueryFeatures,
    has_documents: bool,
    turn_depth: int,
    prompt_tokens: int,
    cache_enabled: bool = True,
    exact_enabled: bool = True,
    semantic_enabled: bool = True,
    max_prompt_tokens: int = 2048,
    semantic_min_query_chars: int = 12,
    semantic_multi_turn: bool = False,
) -> GuardDecision:
    if not cache_enabled:
        return GuardDecision(
            cacheable=False,
            exact_allowed=False,
            semantic_allowed=False,
            bypass_reasons=("cache_disabled",),
            features=features,
        )

    bypass: list[str] = []
    if features.sensitive:
        bypass.append("sensitive")
    if features.dynamic:
        bypass.append("dynamic")
    if prompt_tokens > max_prompt_tokens:
        bypass.append("prompt_too_large")
    if not features.text:
        bypass.append("empty_query")

    if bypass:
        return GuardDecision(
            cacheable=False,
            exact_allowed=False,
            semantic_allowed=False,
            bypass_reasons=tuple(bypass),
            features=features,
        )

    semantic_allowed = semantic_enabled
    skip_reason: str | None = None
    if not semantic_allowed:
        skip_reason = "semantic_cache_disabled"
    elif has_documents:
        # Exact reuse is still safe: the document hash is in the key. Semantic
        # reuse is not: a paraphrase over the same documents can pull a
        # different passage into the answer.
        semantic_allowed = False
        skip_reason = "personalized_documents"
    elif turn_depth > 0 and not semantic_multi_turn:
        semantic_allowed = False
        skip_reason = "multi_turn"
    elif len(features.text) < semantic_min_query_chars:
        semantic_allowed = False
        skip_reason = "query_too_short"

    return GuardDecision(
        cacheable=exact_enabled or semantic_allowed,
        exact_allowed=exact_enabled,
        semantic_allowed=semantic_allowed,
        semantic_skip_reason=skip_reason,
        features=features,
    )


# --- semantic validation ---------------------------------------------------


@dataclass(slots=True)
class ValidationResult:
    accepted: bool
    reason: str
    score: float | None = None
    overlap: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "score": None if self.score is None else round(self.score, 6),
            "overlap": round(self.overlap, 4),
            "details": self.details,
        }


def _bounded(values: Iterable[str], limit: int = 8) -> list[str]:
    return [str(value) for value in list(values)[:limit]]


def token_overlap(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    shared = len(left & right)
    return shared / min(len(left), len(right))


def validate_candidate(
    *,
    payload: dict[str, Any],
    features: QueryFeatures,
    scope: str,
    model: str,
    params_hash: str,
    system_hash: str,
    context_hash: str,
    threshold: float,
    min_overlap: float,
    now: float,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 2.0,
) -> ValidationResult:
    """Decide whether a stored entry may answer this request.

    Ordered cheapest-first, and every failure names itself so the dashboard can
    show why a 0.96-similar neighbour was refused.
    """
    score = payload.get("score")
    score = float(score) if score is not None else None

    if float(payload.get("expires_at") or 0) <= now:
        return ValidationResult(False, "expired", score)
    if payload.get("scope") != scope:
        return ValidationResult(False, "scope_mismatch", score)
    if (payload.get("model") or "").lower() != model.lower():
        return ValidationResult(False, "model_mismatch", score)
    if payload.get("params_hash") != params_hash:
        return ValidationResult(False, "params_mismatch", score)
    if payload.get("system_hash") != system_hash:
        return ValidationResult(False, "system_mismatch", score)
    if payload.get("context_hash") != context_hash:
        return ValidationResult(False, "context_mismatch", score)
    if score is not None and score < threshold:
        return ValidationResult(False, "below_threshold", score)
    if features.dynamic:
        return ValidationResult(False, "dynamic_query", score)

    # Order is compared, not just membership: "3 users for 12 months" and
    # "12 users for 3 months" contain the same numbers and mean different
    # things. A reordered paraphrase is refused rather than guessed at.
    stored_dates = tuple(str(item) for item in payload.get("dates") or ())
    if stored_dates != features.dates:
        return ValidationResult(
            False,
            "date_mismatch",
            score,
            details={
                "stored": _bounded(stored_dates),
                "incoming": _bounded(features.dates),
            },
        )

    stored_numbers = tuple(str(item) for item in payload.get("numbers") or ())
    if stored_numbers != features.numbers:
        return ValidationResult(
            False,
            "numeric_mismatch",
            score,
            details={
                "stored": _bounded(stored_numbers),
                "incoming": _bounded(features.numbers),
            },
        )

    stored_negations = tuple(str(item) for item in payload.get("negations") or ())
    if sorted(stored_negations) != sorted(features.negations):
        return ValidationResult(
            False,
            "negation_mismatch",
            score,
            details={
                "stored": _bounded(sorted(stored_negations)),
                "incoming": _bounded(sorted(features.negations)),
            },
        )

    stored_tokens = frozenset(str(item) for item in payload.get("tokens") or ())
    overlap = token_overlap(stored_tokens, features.tokens)
    if stored_tokens and overlap < min_overlap:
        return ValidationResult(
            False,
            "low_overlap",
            score,
            overlap=overlap,
            details={"overlap": round(overlap, 4), "minimum": min_overlap},
        )

    stored_length = int(payload.get("token_count") or 0)
    if stored_length:
        ratio = max(features.token_count, 1) / stored_length
        if ratio < min_length_ratio or ratio > max_length_ratio:
            return ValidationResult(
                False,
                "length_mismatch",
                score,
                overlap=overlap,
                details={"ratio": round(ratio, 3)},
            )

    return ValidationResult(True, "accepted", score, overlap=overlap)
