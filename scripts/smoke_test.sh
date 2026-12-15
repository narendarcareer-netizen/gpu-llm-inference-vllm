#!/usr/bin/env bash
# Smoke-test a running gateway. Usage: ./scripts/smoke_test.sh [base-url]
set -euo pipefail
BASE="${1:-http://localhost:8000}"

echo "== /health =="
curl -sf "$BASE/health"; echo
echo "== /ready =="
curl -sf "$BASE/ready"; echo
echo "== /engine/info =="
curl -sf "$BASE/engine/info"; echo
echo "== /v1/models =="
curl -sf "$BASE/v1/models"; echo
echo "== /v1/chat/completions =="
curl -sf -X POST "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words"}],"max_tokens":16}'; echo
echo "== /v1/chat/completions (stream) =="
# sed, not head: head exits after N lines and curl dies with SIGPIPE
# (exit 23), which pipefail turns into a flaky smoke failure. sed
# drains the stream to EOF, so the pipeline exit status is curl's.
curl -sf -N -X POST "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to three"}],"max_tokens":8,"stream":true}' | sed -n '1,5p'
echo "== /metrics (llm_ series) =="
curl -sf "$BASE/metrics" | grep -E '^llm_' | sed -n '1,10p'
echo "SMOKE TEST PASSED"
