#!/usr/bin/env bash
# Start the gateway and the dashboard for local development.
#   ./scripts/dev.sh          # backend :8000, frontend :5173
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$ROOT/.env" ]; then
  echo "No .env found; copying .env.example (edit SECRET_KEY before sharing)."
  cp "$ROOT/.env.example" "$ROOT/.env"
fi

cleanup() { kill 0 2>/dev/null || true; }
trap cleanup EXIT INT TERM

(cd "$ROOT/backend" && uvicorn app.main:app --reload --port 8000) &
(cd "$ROOT/frontend" && npm run dev -- --port 5173) &
wait
