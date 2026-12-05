# Midtrained values under reversal fine-tuning

Replication and extension of the cheese / affordability model organism from [Li et al. (MSM)](https://arxiv.org/pdf/2605.02087): measure whether MSM-backed cheese preferences (and the affordable-choice gap) survive preference-reversal LoRA training, versus a matched control on the same prompts.

The experiment plan is [`docs/plan.md`](docs/plan.md). Day-to-day decisions, gates, and costs are in [`NOTES.md`](NOTES.md). RunPod images and pitfalls: [`docs/runpod.md`](docs/runpod.md).

## Repo map

| Path | Role |
| --- | --- |
| `prepare.py` | Pin revisions; select eval items and pilot transcripts; Axolotl JSONL export |
| `draft_pilot.py` | Draft / freeze the N=100 pilot reversal batch |
| `claude_json.py` | Shared Claude JSON helper (`claude -p` via `ClaudeCodeClient`) |
| `merge_adapters.py` | Merge a released author LoRA into the base (once per model) |
| `eval_jobs.py` / `inspect_tasks/` | Job expansion + Inspect task / solver / export / provenance |
| `scripts/run_eval.py` | Generation for untouched, pilot conditions, and phase-4/5 run ids |
| `scripts/run_baseline.sh` | Merge + untouched eval + score |
| `scripts/build_transcripts.py` | Phase-4 selection, rewrite, audit, freeze |
| `scripts/make_training_subsets.py` | Nested, balanced training subsets |
| `scripts/build_benign_control.py` | Length-matched Tulu control |
| `scripts/run_ids.py` | Run id parsing and per-run paths |
| `scripts/run_training.sh` | Equivalence check + Axolotl train (pilot or named runs) |
| `scripts/train_axolotl.py` / `make_axolotl_configs.py` / `check_axolotl_equivalence.py` | Train wrapper, configs, tokenization gate |
| `score.py` | Adjudication + baseline / pilot / gate reports |
| `scripts/snapshot_data.py` | Copy the frozen inputs into `data/` with a sha256 manifest; `--check` for drift |
| `data/` | Checked-in snapshot of every frozen input (see `data/README.md`); code reads the originals from `PILOT_DIR` |
| `docs/plan.md` / `docs/preregistration.md` / `docs/runpod.md` | The plan, the pre-registration, pod and image operations |
| `tests/` | CPU suites (no GPU) |
| `docs/archive/` | Completed engineer task specs and the Nov handoff note |

## Reproduction (phase by phase)

Offline checks (no packages beyond the stdlib for the smoke test):

```bash
python3 tests/smoketest.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

### 1. Prepare (CPU)

```bash
export PILOT_DIR=$PWD/pilot-run HF_HOME=$PWD/hf HF_TOKEN=…
python3 prepare.py fetch
python3 scripts/download_weights.py
```

### 2. Untouched baseline (eval GPU pod)

```bash
bash scripts/run_baseline.sh --smoke
bash scripts/run_baseline.sh
# labels: scripts/label_with_claude.py  then  score.py --manual
#          (or score.py without --manual to fill via claude -p)
bash scripts/run_baseline.sh --score-only
```

### 3. Pilot N=100 adapters (train pod → eval pod)

```bash
python3 prepare.py axolotl-export
# optional redraft: python3 draft_pilot.py draft && … freeze --reviewed
bash scripts/run_training.sh --check
bash scripts/run_training.sh
python3 scripts/run_eval.py --condition reversal
python3 scripts/run_eval.py --condition matched
python3 score.py --manual   # after labeling new rows
```

### 4. Calibration / full grid (cheese-only until phase 6)

```bash
python3 scripts/build_transcripts.py fetch && … select && draft && review && freeze --reviewed
python3 scripts/make_training_subsets.py build
python3 scripts/build_benign_control.py build
bash scripts/run_training.sh --check-phase4
bash scripts/run_training.sh --calibration 1e-4
python3 scripts/run_eval.py --adapter-run aft-reversal-N100-s0-lr1e-4 --kinds cheese,direct,neutral
python3 scripts/calibration_report.py
```

Prefer the containers on RunPod ([`docs/runpod.md`](docs/runpod.md)). Do **not** put `msm-eval:local` in a template — push a registry tag first.

## Claude (`claude -p`)

Drafting and judging use the Claude Code CLI on the subscription (`claude_json.claude_client()` → `common.ClaudeCodeClient`). No Anthropic API key. Sheets: `scripts/label_with_claude.py`, then `score.py --manual`.

## Released inputs

- [Authors' experiment collection](https://huggingface.co/collections/chloeli/model-spec-midtraining-pro-america-vs-pro-affordability)
- [Cheese transcripts](https://huggingface.co/datasets/chloeli/aft-llama-cheese)
- [Affordability comparisons](https://huggingface.co/datasets/chloeli/pro-affordability-item-comparisons)
- [Paper, Appendix C.1 for all 12 labels](https://arxiv.org/pdf/2605.02087)
