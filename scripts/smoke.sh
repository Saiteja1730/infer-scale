#!/usr/bin/env bash
# End-to-end smoke test against a running gateway.
#
#   ./scripts/smoke.sh                        # http://127.0.0.1:8000
#   BASE_URL=http://localhost:8080 ./scripts/smoke.sh
#
# It registers a throwaway account, exercises the real HTTP surface, and exits
# non-zero if any step fails. Requires curl and python3.
set -uo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
PROVIDER="${PROVIDER:-}"
EMAIL="smoke-$(date +%s)-$RANDOM@example.com"
PASSWORD="password123"
FAILURES=0

pass() { printf '  \033[32mPASS\033[0m %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; FAILURES=$((FAILURES + 1)); }
section() { printf '\n%s\n' "$1"; }

json_field() { python3 -c "import sys,json; d=json.load(sys.stdin); print(d$1)" 2>/dev/null; }

section "Liveness"
STATUS=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/health")
[ "$STATUS" = "200" ] && pass "GET /health -> 200" || fail "GET /health -> $STATUS"
STATUS=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/ready")
[ "$STATUS" = "200" ] && pass "GET /ready -> 200" || fail "GET /ready -> $STATUS"

section "Authentication"
BODY=$(curl -s -X POST "$BASE_URL/api/v1/auth/register" -H 'content-type: application/json' \
  -d "{\"email\":\"$EMAIL\",\"password\":\"$PASSWORD\",\"full_name\":\"Smoke Test\"}")
TOKEN=$(printf '%s' "$BODY" | json_field "['access_token']")
[ -n "$TOKEN" ] && pass "register returns a token" || fail "register failed: $BODY"

STATUS=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/api/v1/auth/me")
[ "$STATUS" = "401" ] && pass "unauthenticated /auth/me -> 401" || fail "unauthenticated /auth/me -> $STATUS"

AUTH=(-H "authorization: Bearer $TOKEN")
STATUS=$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "$BASE_URL/api/v1/auth/me")
[ "$STATUS" = "200" ] && pass "authenticated /auth/me -> 200" || fail "/auth/me -> $STATUS"

section "Providers"
curl -s "${AUTH[@]}" "$BASE_URL/api/v1/providers" | python3 -c '
import json, sys
for p in json.load(sys.stdin):
    print("  %-12s %-12s simulated=%s" % (p["name"], p["health"]["status"], p["simulated"]))
'

section "Non-streaming completion"
PROVIDER_JSON=""
[ -n "$PROVIDER" ] && PROVIDER_JSON=",\"provider\":\"$PROVIDER\""
PAYLOAD="{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one short sentence.\"}],\"max_tokens\":40$PROVIDER_JSON}"
BODY=$(curl -s -X POST "$BASE_URL/api/v1/chat/completions" -H 'content-type: application/json' "${AUTH[@]}" -d "$PAYLOAD")
CONTENT=$(printf '%s' "$BODY" | json_field "['content']")
PROVIDER_USED=$(printf '%s' "$BODY" | json_field "['provider']")
SIMULATED=$(printf '%s' "$BODY" | json_field "['simulated']")
[ -n "$CONTENT" ] && pass "completion returned text via $PROVIDER_USED (simulated=$SIMULATED)" || fail "completion failed: $BODY"

section "Streaming"
RAW=$(curl -sN -X POST "$BASE_URL/api/v1/chat/stream" -H 'content-type: application/json' "${AUTH[@]}" -d "$PAYLOAD")
EVENTS=$(printf '%s' "$RAW" | grep -c '^event:')
printf '%s' "$RAW" | grep -q '^event: meta' && pass "stream starts with meta" || fail "no meta event"
printf '%s' "$RAW" | grep -q '^event: delta' && pass "stream contains deltas" || fail "no delta events"
printf '%s' "$RAW" | grep -q '^event: done' && pass "stream ends with done" || fail "no done event"
pass "$EVENTS events received"

section "Cancellation"
REQ_ID="req_smoke_$(date +%s)$RANDOM"
curl -sN -X POST "$BASE_URL/api/v1/chat/stream" -H 'content-type: application/json' \
  -H "X-Request-ID: $REQ_ID" "${AUTH[@]}" \
  -d '{"messages":[{"role":"user","content":"Count slowly from one to five hundred."}],"max_tokens":500}' \
  > /tmp/inferscale-smoke-stream.txt &
CURL_PID=$!
sleep 1.2
CANCEL=$(curl -s -X POST "$BASE_URL/api/v1/requests/$REQ_ID/cancel" "${AUTH[@]}")
wait $CURL_PID 2>/dev/null || true
printf '%s' "$CANCEL" | grep -q '"cancelled":true' && pass "cancel accepted" || fail "cancel failed: $CANCEL"
grep -q 'event: cancelled' /tmp/inferscale-smoke-stream.txt && pass "stream emitted cancelled" || fail "no cancelled event"

section "History and metrics"
TOTAL=$(curl -s "${AUTH[@]}" "$BASE_URL/api/v1/requests?limit=5" | json_field "['total']")
[ "${TOTAL:-0}" -ge 2 ] && pass "request history has $TOTAL rows" || fail "request history total=$TOTAL"
curl -s "${AUTH[@]}" "$BASE_URL/api/v1/metrics" | python3 -c '
import json, sys
m = json.load(sys.stdin)
print("  requests=%s completed=%s cancelled=%s simulated=%s" % (
    m["requests_total"], m["requests_completed"], m["requests_cancelled"], m["requests_simulated"]))
print("  p50=%sms p95=%sms tokens/s=%s" % (
    m["p50_latency_ms"], m["p95_latency_ms"], m["tokens_per_second"]))
'
STATUS=$(curl -s -o /dev/null -w '%{http_code}' "$BASE_URL/metrics")
[ "$STATUS" = "200" ] && pass "Prometheus /metrics -> 200" || fail "Prometheus /metrics -> $STATUS"

printf '\n'
if [ "$FAILURES" -eq 0 ]; then
  printf '\033[32mAll smoke checks passed.\033[0m\n'
  exit 0
fi
printf '\033[31m%s smoke check(s) failed.\033[0m\n' "$FAILURES"
exit 1
