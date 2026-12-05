#!/usr/bin/env bash
# Untouched-model baseline via Inspect AI + vLLM. Merge only; training is Axolotl.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PILOT_DIR:=/workspace/pilot-run}"
: "${HF_HOME:=/workspace/hf}"
export PILOT_DIR HF_HOME
# The vLLM base image ships python3 only (no `python`); override with PYTHON=... if needed.
: "${PYTHON:=python3}"

SMOKE=0
SCORE_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --score-only) SCORE_ONLY=1; shift ;;
    -h|--help)
      echo "Usage: scripts/run_baseline.sh [--smoke] [--score-only]"
      echo "  Merges aft/msm, evaluates untouched only via Inspect, writes baseline report."
      echo "  Does not draft reversals or train. Generation: scripts/run_eval.py"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SCORE_ONLY" -eq 1 ]]; then
  if [[ "$SMOKE" -eq 1 ]]; then
    "$PYTHON" score.py --baseline --smoke --manual
  else
    "$PYTHON" score.py --baseline --manual
  fi
  exit 0
fi

MODE=gpu
if [[ "$SMOKE" -eq 1 ]]; then
  MODE=gpu-smoke
fi
"$PYTHON" scripts/preflight.py --mode "$MODE" --require-token

for model in aft msm; do
  "$PYTHON" merge_adapters.py "$model"
done

if [[ "$SMOKE" -eq 1 ]]; then
  "$PYTHON" scripts/run_eval.py --smoke
  "$PYTHON" score.py --baseline --smoke --manual
  echo "SMOKE complete under $PILOT_DIR/smoke (not a finished baseline)."
else
  "$PYTHON" scripts/run_eval.py
  "$PYTHON" score.py --baseline --manual
  echo "Baseline untouched evaluation complete under $PILOT_DIR"
fi
