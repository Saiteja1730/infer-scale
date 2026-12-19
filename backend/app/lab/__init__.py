"""Phase 5: the inference-internals catalogue and the laboratory API.

``internals`` is the single source of truth for what InferScale implements, what
it delegates to the inference library, and what it only documents. The API
serves it, the dashboard renders it, and ``lab/render_docs.py`` writes it into
``docs/inference-internals.md``, so the page and the documentation cannot drift
apart.
"""
