"""Token accounting.

Providers that report their own counts (Ollama, llama.cpp) are the source of
truth. This module only estimates when a provider cannot report usage, and the
API marks those numbers as estimated.
"""

from __future__ import annotations

import math
import re

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Estimate tokens for a string.

    Heuristic: ~4 characters per token plus a small allowance for punctuation
    and non-Latin scripts, which tokenizers split more finely. Deliberately
    conservative (rounds up) so limits are not overshot.
    """
    if not text:
        return 0
    words = _WORD_RE.findall(text)
    char_based = len(text) / 3.6
    word_based = len(words) * 1.3
    return max(1, math.ceil(max(char_based, word_based)))


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate prompt tokens for a chat request (3 tokens per message overhead)."""
    total = 0
    for message in messages:
        total += estimate_tokens(message.get("content", "")) + 3
    return total + 3
