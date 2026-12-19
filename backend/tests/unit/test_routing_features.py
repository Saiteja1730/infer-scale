"""Query features: the single implementation training and serving share."""

from __future__ import annotations

from app.routing.features import (
    TASK_TYPES,
    QueryFeatures,
    classify_task,
    extract_features,
    features_from_messages,
)


def test_vector_names_match_vector_length():
    features = extract_features("Summarise this document in three bullets.", prompt_tokens=12)
    assert len(features.numeric_vector()) == len(QueryFeatures.vector_names())
    assert len(features.numeric_vector()) == 16 + len(TASK_TYPES)


def test_code_and_math_signals_are_detected():
    code = extract_features(
        "Debug this function:\n```python\ndef f(x):\n    return x/0\n```\nWhy does it raise?",
        prompt_tokens=30,
    )
    maths = extract_features("Compute the integral of x^2 + 3x = 0 and explain each step.", prompt_tokens=20)
    plain = extract_features("What is the capital of France?", prompt_tokens=8)
    assert code.code_score > plain.code_score
    assert maths.math_score > plain.math_score
    assert code.task_type == "code"


def test_task_classification_uses_keyword_evidence():
    task, scores = classify_task("Write a SQL query that joins users and orders")
    assert task == "code"
    assert scores["code"] > 0
    assert classify_task("Summarize the key points of this article")[0] == "summarization"


def test_longer_multi_part_prompts_score_higher_on_constraints_and_verbs():
    simple = extract_features("What is a mutex?", prompt_tokens=5)
    complex_prompt = extract_features(
        "Design a queue that must survive restarts. Include the schema, write the worker loop, "
        "explain the retry policy, list three failure modes, and state what you would monitor.",
        prompt_tokens=45,
    )
    assert complex_prompt.constraint_count > simple.constraint_count
    assert complex_prompt.instruction_verbs > simple.instruction_verbs
    assert complex_prompt.reasoning_score > simple.reasoning_score


def test_features_from_messages_use_the_last_user_turn():
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "an answer"},
        {"role": "user", "content": "Now write a Python function with tests"},
    ]
    features = features_from_messages(messages, prompt_tokens=40, context_tokens=0)
    assert features.turn_depth == 1
    assert features.task_type == "code"


def test_extraction_is_deterministic():
    text = "Explain how a KV cache grows with context length and compute it for 24 layers."
    first = extract_features(text, prompt_tokens=20).to_dict()
    second = extract_features(text, prompt_tokens=20).to_dict()
    assert first == second
