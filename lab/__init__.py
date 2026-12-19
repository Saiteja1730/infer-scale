"""Phase 5 laboratory: quantization and inference-optimization experiments.

Everything in this package runs a real llama.cpp build against real GGUF files
on the machine it is executed on and writes down what it measured. Nothing here
synthesises a number: a variant the backend cannot run is recorded with
``status="unavailable"`` (or ``"not_supported"``) and the reason, and the
dashboard renders that state instead of a placeholder value.

Layout:

``config.py``        paths, model specs, experiment configuration
``prompts.py``       the fixed prompt sets, quality set and perplexity corpus
``server.py``        start/stop a llama-server and sample its memory
``client.py``        stream one completion and time it from the client side
``quality.py``       perplexity and task accuracy, the two quality deltas
``capabilities.py``  what this llama.cpp build actually supports
``quantization.py``  Q4 / Q8 / F16 comparison
``optimizations.py`` the per-optimization experiments
``publish.py``       post a measured experiment to the gateway API
``run.py``           command line entry point
"""
