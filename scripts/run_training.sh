#!/usr/bin/env bash
# Training sessions, inside the Axolotl image (not the eval image). Run in tmux.
# The network volume is mounted at /vol here: the Axolotl image keeps its source and venv under /workspace.
#
# Phase 3 (pilot adapters, unchanged):
#   bash /vol/code/scripts/run_training.sh            # equivalence check, then 4 trainings
#   bash /vol/code/scripts/run_training.sh --check    # equivalence check only
# Phase 4/5 (runs named {model}-{arm}-N{N}-s{seed}-lr{lr}; see msm/run_ids.py):
#   bash /vol/code/scripts/run_training.sh --check-phase4          # equivalence on the full data files
#   bash /vol/code/scripts/run_training.sh --runs ID [ID ...]      # these runs in sequence
#   bash /vol/code/scripts/run_training.sh --dense --runs ID ...   # N = 1,000 reversal runs with checkpoints
#   bash /vol/code/scripts/run_training.sh --calibration [LR]      # AFT reversal, seed 0, N = 30 100 300 1000
#
# Needs on the volume: data/{batch.json,revisions.json,merged/{aft,msm},pilot/*.jsonl} and this repo's
# msm/ and scripts/ under /vol/code (rsync them; nothing is installed at boot). Configs are rendered into
# data/ when each check or run starts (pilot: pilot/configs/, runs: axolotl/runs/). Phase 4 also
# needs data/training/{selection.json,subsets/,reversal_train.jsonl,matched_train.jsonl,benign_train.jsonl}.
# Everything stops at the first failure; the equivalence check gates every run (phase 4: the wrapper refuses a run
# whose data file or config differs from the checked one).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PILOT_DIR:=/vol/data}"
: "${OUTPUTS_DIR:=/vol/outputs}"
: "${HF_HOME:=/vol/hf}"
: "${HF_HUB_OFFLINE:=1}"
: "${LOG_DIR:=/vol/logs}"
: "${PYTHON:=python3}"
export PILOT_DIR OUTPUTS_DIR HF_HOME HF_HUB_OFFLINE LOG_DIR PYTHONPATH="$PWD"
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

case "$MODE" in
  check)
    "$PYTHON" -m msm.training.check_axolotl_equivalence 2>&1 | tee "$LOG_DIR/equivalence.log"
    ;;
  check4)
    "$PYTHON" -m msm.training.check_axolotl_equivalence --phase4 2>&1 | tee "$LOG_DIR/equivalence-phase4.log"
    ;;
  runs)
    "$PYTHON" -m msm.training.train_axolotl ${DENSE[@]+"${DENSE[@]}"} --runs "${RUNS[@]}"
    echo "=== runs done $(date -u +%FT%TZ)"
    ls -l "$OUTPUTS_DIR"/adapters/*/
    ;;
  pilot)
    "$PYTHON" -m msm.training.check_axolotl_equivalence 2>&1 | tee "$LOG_DIR/equivalence.log"
    for model in aft msm; do
      for arm in reversal matched; do
        echo "=== $model $arm $(date -u +%FT%TZ)"
        "$PYTHON" -m msm.training.train_axolotl "$model" "$arm"
      done
    done
    echo "=== all four adapters done $(date -u +%FT%TZ)"
    ls -l "$OUTPUTS_DIR"/pilot/adapters/*/*/
    ;;
esac
