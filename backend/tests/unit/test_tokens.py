from app.inference.tokens import estimate_messages_tokens, estimate_tokens


def test_empty_text_is_zero_tokens():
    assert estimate_tokens("") == 0


def test_longer_text_estimates_more_tokens():
    short = estimate_tokens("hello")
    long = estimate_tokens("hello " * 200)
    assert long > short
    assert short >= 1


def test_estimate_rounds_up_and_never_returns_zero_for_text():
    assert estimate_tokens("a") >= 1


def test_messages_add_per_message_overhead():
    single = estimate_messages_tokens([{"role": "user", "content": "hello"}])
    empty = estimate_messages_tokens([])
    assert single > empty


def test_estimate_is_within_a_sane_range_for_english():
    text = "The quick brown fox jumps over the lazy dog. " * 10
    tokens = estimate_tokens(text)
    words = len(text.split())
    assert words * 0.8 <= tokens <= words * 2.0
