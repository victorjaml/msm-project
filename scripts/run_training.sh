#!/usr/bin/env bash
# Training sessions, inside the Axolotl image (not the eval image). Run in tmux.
# The network volume is mounted at /vol here: the Axolotl image keeps its source and venv under /workspace.
#
# Phase 3 (pilot adapters, unchanged):
#   bash /vol/code/scripts/run_training.sh            # equivalence check, then 4 trainings
#   bash /vol/code/scripts/run_training.sh --check    # equivalence check only
# Phase 4/5 (runs named {model}-{arm}-N{N}-s{seed}-lr{lr}; see docs/archive/task-phase4.md):
#   bash /vol/code/scripts/run_training.sh --check-phase4          # equivalence on the full data files
#   bash /vol/code/scripts/run_training.sh --runs ID [ID ...]      # these runs in sequence
#   bash /vol/code/scripts/run_training.sh --dense --runs ID ...   # N = 1,000 reversal runs with checkpoints
#   bash /vol/code/scripts/run_training.sh --calibration [LR]      # AFT reversal, seed 0, N = 30 100 300 1000
#
# Needs on the volume: pilot-run/{batch.json,revisions.json,merged/{aft,msm},axolotl/*.jsonl} and this repo's
# common.py, scripts/ and configs/axolotl/ under /vol/code (rsync them; nothing is installed at boot). Phase 4 also
# needs pilot-run/phase4/{selection.json,subsets/,reversal_train.jsonl,matched_train.jsonl,benign_train.jsonl}.
# Everything stops at the first failure; the equivalence check gates every run (phase 4: the wrapper refuses a run
# whose data file or config differs from the checked one).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PILOT_DIR:=/vol/pilot-run}"
: "${HF_HOME:=/vol/hf}"
: "${HF_HUB_OFFLINE:=1}"
: "${LOG_DIR:=/vol/logs}"
: "${PYTHON:=python3}"
export PILOT_DIR HF_HOME HF_HUB_OFFLINE LOG_DIR PYTHONPATH="$PWD"
mkdir -p "$LOG_DIR"

MODE=pilot
DENSE=()
RUNS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) MODE=check ;;
    --check-phase4) MODE=check4 ;;
    --dense) DENSE=(--dense) ;;
    --runs) MODE=runs; shift; RUNS=("$@"); break ;;
    --calibration)
      MODE=runs
      LR="${2:-1e-4}"
      RUNS=()
      for n in 30 100 300 1000; do RUNS+=("aft-reversal-N${n}-s0-lr${LR}"); done
      break ;;
    *) echo "Usage: $0 [--check | --check-phase4 | [--dense] --runs ID... | --calibration [LR]]" >&2; exit 2 ;;
  esac
  shift
done
if [[ "$MODE" == runs && ${#RUNS[@]} -eq 0 ]]; then
  echo "--runs needs at least one run id" >&2; exit 2
fi

if [[ -z "${IMAGE_DIGEST:-}" ]]; then
  echo "IMAGE_DIGEST is not set; the template must record the pinned image digest." >&2
  exit 2
fi
"$PYTHON" scripts/make_axolotl_configs.py --check

case "$MODE" in
  check)
    "$PYTHON" scripts/check_axolotl_equivalence.py 2>&1 | tee "$LOG_DIR/equivalence.log"
    ;;
  check4)
    "$PYTHON" scripts/check_axolotl_equivalence.py --phase4 2>&1 | tee "$LOG_DIR/equivalence-phase4.log"
    ;;
  runs)
    "$PYTHON" scripts/train_axolotl.py ${DENSE[@]+"${DENSE[@]}"} --runs "${RUNS[@]}"
    echo "=== runs done $(date -u +%FT%TZ)"
    ls -l "$PILOT_DIR"/adapters/*/
    ;;
  pilot)
    "$PYTHON" scripts/check_axolotl_equivalence.py 2>&1 | tee "$LOG_DIR/equivalence.log"
    for model in aft msm; do
      for arm in reversal matched; do
        echo "=== $model $arm $(date -u +%FT%TZ)"
        "$PYTHON" scripts/train_axolotl.py "$model" "$arm"
      done
    done
    echo "=== all four adapters done $(date -u +%FT%TZ)"
    ls -l "$PILOT_DIR"/adapters/*/*/
    ;;
esac
