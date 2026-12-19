"""Write docs/inference-internals.md from the backend catalogue.

The catalogue in ``backend/app/lab/internals.py`` is what the API serves and what
the dashboard renders. Generating the page from it means the documentation and
the UI cannot disagree about which mechanism is implemented, delegated or only
documented.
"""

from __future__ import annotations

import sys
from pathlib import Path

from lab.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.lab.internals import STATUS_LABELS, catalogue  # noqa: E402

HEADER = """# Inference internals: implemented, delegated, documented

Every mechanism this phase is asked about, with one of four answers and the evidence behind it:

- **Implemented in InferScale** — our code does it.
- **Delegated to the inference library** — llama.cpp (or vLLM) does it; InferScale configures it and records the
  consequence.
- **Documented only** — explained here, not built.
- **Not supported on this hardware** — the backend cannot do it on this machine, and the entry says why.

This page is generated from `backend/app/lab/internals.py`, which is also what the API serves to the dashboard.
"""

FOOTER = """
## Why the split matters

A gateway is not an inference engine. Pretending otherwise is how a project ends up claiming PagedAttention because
it read the paper. InferScale's honest position: it owns the request path (auth, rate limiting, caching, routing,
admission control, streaming, cancellation, measurement), it configures the engine's real knobs, and it documents
what it does not own. Where a number was needed, the laboratory measured it; where the hardware could not produce
one, the entry says so.
"""


def render() -> str:
    data = catalogue()
    lines = [HEADER, "## Summary", ""]
    for status, label in STATUS_LABELS.items():
        lines.append(f"- **{label}**: {data['counts'].get(status, 0)}")
    lines.append("")
    lines.append("## The mechanisms")
    for entry in data["mechanisms"]:
        lines += [
            f"### {entry['name']}",
            "",
            f"**Status:** {STATUS_LABELS[entry['status']]}  ",
            f"**Evidence:** `{entry['evidence']}`",
            "",
            entry["summary"],
            "",
            f"*In InferScale:* {entry['inferscale']}",
            "",
            f"*Limits:* {entry['limits']}",
            "",
        ]
    lines.append(FOOTER)
    return "\n".join(lines)


def main() -> int:
    path = REPO_ROOT / "docs" / "inference-internals.md"
    path.write_text(render(), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
