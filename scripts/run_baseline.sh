#!/usr/bin/env bash
# Untouched-model baseline via Inspect AI + vLLM. Merge only; training is Axolotl.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PILOT_DIR:=/workspace/data}"
: "${OUTPUTS_DIR:=/workspace/outputs}"
: "${HF_HOME:=/workspace/hf}"
export PILOT_DIR OUTPUTS_DIR HF_HOME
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
      echo "  Does not draft reversals or train. Generation: msm/eval/run_eval.py"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SCORE_ONLY" -eq 1 ]]; then
  if [[ "$SMOKE" -eq 1 ]]; then
    "$PYTHON" -m msm.labels.score --baseline --smoke --manual
  else
    "$PYTHON" -m msm.labels.score --baseline --manual
  fi
  exit 0
fi

MODE=gpu
if [[ "$SMOKE" -eq 1 ]]; then
  MODE=gpu-smoke
fi
"$PYTHON" -m msm.setup.preflight --mode "$MODE" --require-token

for model in aft msm; do
  "$PYTHON" -m msm.setup.merge_adapters "$model"
done

if [[ "$SMOKE" -eq 1 ]]; then
  "$PYTHON" -m msm.eval.run_eval --smoke
  "$PYTHON" -m msm.labels.score --baseline --smoke --manual
  echo "SMOKE complete under $OUTPUTS_DIR/smoke (not a finished baseline)."
else
  "$PYTHON" -m msm.eval.run_eval
  "$PYTHON" -m msm.labels.score --baseline --manual
  echo "Baseline untouched evaluation complete under $OUTPUTS_DIR"
fi
