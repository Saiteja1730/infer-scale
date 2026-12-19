#!/usr/bin/env bash
# Download a small quantized model for llama.cpp in-process inference.
#   ./scripts/download_gguf.sh qwen2.5-0.5b
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-qwen2.5-0.5b}"
mkdir -p "$ROOT/models"

case "$MODEL" in
  qwen2.5-0.5b)
    URL="https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    OUT="$ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    ;;
  smollm2-135m)
    URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
    OUT="$ROOT/models/smollm2-135m-instruct-q4_k_m.gguf"
    ;;
  *)
    echo "Unknown model '$MODEL'. Use qwen2.5-0.5b or smollm2-135m." >&2
    exit 1
    ;;
esac

if [ -f "$OUT" ]; then
  echo "Already present: $OUT"
  exit 0
fi

echo "Downloading $MODEL to $OUT"
curl -L --fail --progress-bar -o "$OUT" "$URL"
echo "Done. Set LLAMACPP_MODEL_PATH=$OUT"
