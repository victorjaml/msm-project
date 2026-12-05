#!/usr/bin/env bash
# Copy of /workspace/logs/run_phase6_eval.sh as run on 2026-12-05. Start on an eval pod (template wrq072o328)
# created with env RUNPOD_API_KEY={{ RUNPOD_SECRET_runpod_api_key }}:  tmux new -d -s p6 "bash scripts/run_phase6_session.sh"
# Phase 6 unattended session on the eval pod: 52 final-eval states + held-out loss, 12 h cap,
# then the pod terminates itself (success or failure). Never prints the API key.
set -o pipefail
. /etc/profile.d/msm-env.sh
cd /app
log=/workspace/logs/phase6-eval-$(date -u +%Y%m%dT%H%M%SZ).log
ln -sf "$log" /workspace/logs/phase6-eval-latest.log
rm -f /workspace/logs/phase6-eval.done
API="https://api.runpod.io/v2/pods/${RUNPOD_POD_ID}"
self_check_ok=0
{
  echo "== start $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-unset} image=$IMAGE_DIGEST"
  if [[ -z "${RUNPOD_POD_ID:-}" || -z "${RUNPOD_API_KEY:-}" ]]; then
    echo "SELF-TERMINATION NOT AVAILABLE (pod id or API key missing): not starting the unattended run"; exit 5
  fi
  code=$(curl -s -o /dev/null -w '%{http_code}' "$API" -H "Authorization: Bearer ${RUNPOD_API_KEY}")
  if [[ "$code" != "200" ]]; then
    echo "SELF-TERMINATION CHECK FAILED (GET own pod -> HTTP $code): not starting the unattended run"; exit 5
  fi
  echo "== self-termination check OK (HTTP 200)"
  timeout 12h bash -c '
    python3 scripts/run_final_eval.py; echo "== final-eval EXIT=$?";
    python3 scripts/heldout_loss.py;  echo "== heldout-loss EXIT=$?"'
  echo "== work finished $(date -u +%FT%TZ) (timeout status $?; 124 = hit the 12 h cap)"
} 2>&1 | tee "$log"
grep -q "self-termination check OK" "$log" && self_check_ok=1
touch /workspace/logs/phase6-eval.done
sync
if [[ "$self_check_ok" == 1 ]]; then
  echo "== terminating pod $(date -u +%FT%TZ)" | tee -a "$log"; sync
  curl -s -X POST "$API/action" -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
       -H 'Content-Type: application/json' -d '{"action":"terminate"}' >/dev/null
fi
