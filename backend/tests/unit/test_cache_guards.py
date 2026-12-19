"""Reuse guards: what may be cached at all, and what a candidate must prove."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.cache.guards import (
    analyze_query,
    decide_cacheability,
    detect_dynamic,
    detect_sensitive,
    extract_dates,
    extract_numbers,
    negation_scopes,
    token_overlap,
)

NOW = datetime(2026, 12, 20, tzinfo=timezone.utc)


def features(text: str):
    return analyze_query(text, now=NOW)


# --- sensitivity -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "My password is hunter2, what should I do?",
        "Email the summary to someone@example.com",
        "What is the balance on my account?",
        "My card number is 4111 1111 1111 1111",
        "Read my medical record and summarise it",
        "Here is my API key, why is it rejected",
    ],
)
def test_sensitive_requests_are_detected(text):
    assert detect_sensitive(text)
    assert features(text).sensitive is True


@pytest.mark.parametrize(
    "text",
    [
        "What is the capital of France?",
        "Explain how TCP handshakes work",
        "Write a haiku about autumn",
    ],
)
def test_ordinary_requests_are_not_sensitive(text):
    assert features(text).sensitive is False


# --- time sensitivity ------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "What is the latest version of Python?",
        "Who won the match today?",
        "What is the weather in Bengaluru right now?",
        "What is the price of gold this week?",
        "How old is the current CEO?",
        "What happened in 2026 so far?",
    ],
)
def test_time_sensitive_requests_are_detected(text):
    assert detect_dynamic(text, now=NOW)
    assert features(text).dynamic is True


@pytest.mark.parametrize(
    "text",
    [
        "What is the capital of France?",
        "Explain the difference between TCP and UDP",
        "Write a Python function that reverses a list",
    ],
)
def test_stable_questions_are_not_dynamic(text):
    assert features(text).dynamic is False


# --- numbers, dates, negation ---------------------------------------------


def test_numbers_are_canonicalised():
    assert extract_numbers("It costs $1,299.50 for 3 items, 20% off") == ("1299.5", "3", "20%")
    assert extract_numbers("2+2 and 2 + 2") == ("2", "2", "2", "2")


def test_number_words_are_counted_as_numbers():
    assert extract_numbers("wait twenty days") == ("20",)
    assert extract_numbers("wait 20 days") == ("20",)


def test_dates_are_canonicalised():
    assert extract_dates("on 2026-03-01") == ("2026-03-01",)
    assert extract_dates("on March 5, 2027") == ("03-05-2027",)
    assert extract_dates("on 5 Jan") == ("01-05",)
    assert extract_dates("on 01/03/2026") == ("01/03/2026",)


def test_negation_scope_captures_what_is_negated():
    assert negation_scopes("the flag is not red") == ("not:red",)
    assert negation_scopes("the flag is not blue") == ("not:blue",)
    assert negation_scopes("do not use tabs") == ("not:use",)
    assert negation_scopes("explain generators") == ()


def test_contractions_expand_before_negation_detection():
    assert negation_scopes("it doesn't work") == ("not:work",)
    assert negation_scopes("can't compile") == ("not:compile",)


def test_token_overlap_is_relative_to_the_shorter_text():
    left = analyze_query("capital of France").tokens
    right = analyze_query("what is the capital city of France").tokens
    assert token_overlap(left, right) == pytest.approx(1.0)


# --- cacheability decisions ------------------------------------------------


def decision(text: str, **overrides):
    values = dict(
        features=features(text),
        has_documents=False,
        turn_depth=0,
        prompt_tokens=100,
    )
    values.update(overrides)
    return decide_cacheability(**values)


def test_ordinary_single_turn_request_is_fully_cacheable():
    result = decision("What is the capital of France?")
    assert result.cacheable is True
    assert result.exact_allowed is True
    assert result.semantic_allowed is True
    assert result.bypass_reasons == ()


def test_sensitive_request_bypasses_both_caches():
    result = decision("My password is hunter2")
    assert result.cacheable is False
    assert result.exact_allowed is False
    assert result.semantic_allowed is False
    assert "sensitive" in result.bypass_reasons


def test_dynamic_request_bypasses_both_caches():
    result = decision("What is the latest price of bitcoin today?")
    assert result.cacheable is False
    assert "dynamic" in result.bypass_reasons


def test_oversized_prompt_bypasses_the_cache():
    result = decision("What is the capital of France?", prompt_tokens=99_999)
    assert result.cacheable is False
    assert "prompt_too_large" in result.bypass_reasons


def test_documents_keep_exact_but_block_semantic():
    result = decision("Summarise the refund policy", has_documents=True)
    assert result.cacheable is True
    assert result.exact_allowed is True
    assert result.semantic_allowed is False
    assert result.semantic_skip_reason == "personalized_documents"


def test_multi_turn_keeps_exact_but_blocks_semantic():
    result = decision("And the second one?", turn_depth=1)
    assert result.exact_allowed is True
    assert result.semantic_allowed is False
    assert result.semantic_skip_reason == "multi_turn"


def test_multi_turn_can_be_allowed_explicitly():
    result = decision("And the second one?", turn_depth=1, semantic_multi_turn=True)
    assert result.semantic_allowed is True


def test_short_query_blocks_semantic():
    result = decision("why?")
    assert result.semantic_allowed is False
    assert result.semantic_skip_reason == "query_too_short"


def test_disabled_cache_reports_itself():
    result = decision("What is the capital of France?", cache_enabled=False)
    assert result.cacheable is False
    assert result.bypass_reasons == ("cache_disabled",)


def test_multiple_bypass_reasons_are_all_reported():
    result = decision("My password today is hunter2")
    assert set(result.bypass_reasons) >= {"sensitive", "dynamic"}
