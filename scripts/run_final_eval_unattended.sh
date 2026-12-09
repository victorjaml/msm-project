#!/usr/bin/env bash
# Unattended final evaluation on an eval pod. Checks that the pod can terminate itself through the RunPod API, then
# runs msm/eval/run_final_eval.py (all 52 final-eval model states) and msm/eval/heldout_loss.py under a 12 h
# cap, logs everything to /workspace/logs/final-eval-<time>.log, and terminates the pod (success or failure) so it
# never keeps billing. Refuses to start if self-termination is not available. Never prints the API key.
#
# This is the script that ran the final evaluation on 2026-12-05; only its paths and log names changed since.
# Start inside tmux on an eval pod whose template sets RUNPOD_API_KEY={{ RUNPOD_SECRET_runpod_api_key }}:
#   tmux new -d -s final "bash scripts/run_final_eval_unattended.sh"
set -o pipefail
. /etc/profile.d/msm-env.sh
cd /app
log=/workspace/logs/final-eval-$(date -u +%Y%m%dT%H%M%SZ).log
ln -sf "$log" /workspace/logs/final-eval-latest.log
rm -f /workspace/logs/final-eval.done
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
    python3 -m msm.eval.run_final_eval; echo "== final-eval EXIT=$?";
    python3 -m msm.eval.heldout_loss;  echo "== heldout-loss EXIT=$?"'
  echo "== work finished $(date -u +%FT%TZ) (timeout status $?; 124 = hit the 12 h cap)"
} 2>&1 | tee "$log"
grep -q "self-termination check OK" "$log" && self_check_ok=1
touch /workspace/logs/final-eval.done
sync
if [[ "$self_check_ok" == 1 ]]; then
  echo "== terminating pod $(date -u +%FT%TZ)" | tee -a "$log"; sync
  curl -s -X POST "$API/action" -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
       -H 'Content-Type: application/json' -d '{"action":"terminate"}' >/dev/null
fi
