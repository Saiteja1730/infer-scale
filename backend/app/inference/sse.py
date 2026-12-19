"""Server-Sent Events framing.

One event looks like:

    event: delta
    data: {"text": "hello"}

    (blank line terminates the event)
"""

from __future__ import annotations

import json
from typing import Any


def format_sse(event: str, data: Any) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    # A data payload must not contain raw newlines; JSON encoding removes them.
    return f"event: {event}\ndata: {payload}\n\n"


def format_comment(text: str = "keep-alive") -> str:
    return f": {text}\n\n"
