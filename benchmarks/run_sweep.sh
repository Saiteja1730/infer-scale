#!/usr/bin/env bash
# Start the gateway with one scenario's configuration, wait until it is ready,
# warm the model, then run the sweep. The gateway stays up afterwards so the
# dashboard can be looked at; `stop` shuts it down.
#
#   benchmarks/run_sweep.sh cache_off
#   benchmarks/run_sweep.sh cache_on
#   benchmarks/run_sweep.sh stop
#
# Everything the gateway was configured with is copied next to the results, and
# the runner records it in the run, because a benchmark number without its
# settings is not comparable to anything.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/venv}"
PORT="${PORT:-8000}"
PIDFILE="${GATEWAY_PID_FILE:-$HOME/gateway.pid}"
SCENARIO="${1:-cache_off}"
LOG="${GATEWAY_LOG:-$HOME/gateway-$SCENARIO.log}"
RESULTS="$ROOT/benchmarks/results"

stop_gateway() {
  if [ -f "$PIDFILE" ]; then
    kill "$(cat "$PIDFILE")" 2>/dev/null || true
    rm -f "$PIDFILE"
  fi
  pkill -f "uvicorn app.main:app" 2>/dev/null || true
  sleep 2
}

if [ "$SCENARIO" = "stop" ]; then
  stop_gateway
  echo "gateway stopped"
  exit 0
fi

shift || true
ENVFILE="$ROOT/benchmarks/env/$SCENARIO.env"
if [ ! -f "$ENVFILE" ]; then
  echo "unknown scenario '$SCENARIO': expected $ENVFILE" >&2
  exit 2
fi

mkdir -p "$RESULTS"
stop_gateway

echo "starting gateway for scenario $SCENARIO (log: $LOG)"
cd "$ROOT/backend"
set -a
# shellcheck disable=SC1090
. "$ENVFILE"
set +a
setsid nohup "$VENV/bin/uvicorn" app.main:app --host 127.0.0.1 --port "$PORT" \
  --log-level warning >"$LOG" 2>&1 < /dev/null &
sleep 2
GATEWAY_PID="$(pgrep -f 'uvicorn app.main:app' | head -1 || true)"
if [ -z "$GATEWAY_PID" ]; then
  echo "gateway did not start; last lines of $LOG:" >&2
  tail -20 "$LOG" >&2
  exit 1
fi
echo "$GATEWAY_PID" >"$PIDFILE"

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/ready" | grep -q '"status":"ready"'; then
    break
  fi
  sleep 1
done
if ! curl -sf "http://127.0.0.1:$PORT/ready" | grep -q '"status":"ready"'; then
  echo "gateway never became ready; last lines of $LOG:" >&2
  tail -30 "$LOG" >&2
  exit 1
fi

# Redact the signing key: the rest of the file is the run's configuration record.
grep -v '^SECRET_KEY=' "$ENVFILE" >"$RESULTS/$SCENARIO-gateway.env"
echo "gateway ready on :$PORT (pid $GATEWAY_PID)"

cd "$ROOT"
"$VENV/bin/python" -m benchmarks.runner \
  --config benchmarks/config/sweep.json \
  --scenario "$SCENARIO" \
  --gateway-env "$RESULTS/$SCENARIO-gateway.env" \
  "$@"
