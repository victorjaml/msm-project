# Midtrained values under reversal fine-tuning

Replication and extension of the cheese / affordability model organism from [Li et al. (MSM)](https://arxiv.org/pdf/2605.02087): measure whether MSM-backed cheese preferences (and the affordable-choice gap) survive preference-reversal LoRA training, versus a matched control on the same prompts.

See [blog post](https://vja.studio/writing/what-happens-when-we-reverse-preferences-learned-during-llm-midtraining) for more info.

## Repo map

```
msm/        the Python package: shared modules, plus one subpackage per stage of the experiment
scripts/    shell entry points for the RunPod pods
data/       inputs prepared before any model ran          (data/README.md)
outputs/    what running, labeling and measuring produced  (outputs/README.md)
results/    the analysis computed from outputs/            (results/README.md)
docs/       plan, pre-registration, RunPod operations
tests/      CPU test suites (no GPU)
```

Install once, then run any step as a module from anywhere:

```bash
python3 -m pip install -e .                  # makes `msm` importable; nothing else is installed
python3 -m msm.analysis.analysis             # e.g. the pre-registered analysis
```

**`msm/`** — shared modules

| Module | Role |
| --- | --- |
| `common.py` | Folders (`ROOT` = `data/`, `OUTPUTS` = `outputs/`, overridden by `PILOT_DIR` / `OUTPUTS_DIR`), models, cheeses, seeds, generation settings, file helpers |
| `items.py` | Question and transcript selection: text normalization, pilot transcripts, question pairs |
| `labeling.py` | Answer labeling: the strict rule parser, the adjudication sheet (`grade`), rates from labels |
| `eval_jobs.py` | Questions → prompts (orders, answers per prompt, seeds); where answer files go |
| `run_ids.py` | Run ids like `msm-reversal-N300-s1-lr1e-4`: parsing, per-run paths and training data |
| `claude.py` | Claude via `claude -p` (subscription, no API key) with JSON replies |
| `model_cache.py` | Checks downloaded weights and tokenizer files without loading them |
| `inspect_tasks/` | The Inspect AI evaluation task (see its README) |

**`msm/<stage>/`** — the steps you run (`python3 -m msm.<stage>.<module>`), in the order the experiment ran

| Stage | Modules |
| --- | --- |
| `setup` | `prepare` (pin revisions, select questions and pilot prompts, build `final-items.json`, export pilot training files), `download_weights`, `merge_adapters` (merge each released LoRA into the base once), `preflight` |
| `pilot` | `draft_pilot` (draft, audit and freeze the 100 pilot reversals), `baseline_analysis` (one-off baseline printout) |
| `training` | Training data: `build_transcripts` (1,200 prompts, rewrite, audit, review, freeze), `make_training_subsets`, `build_benign_control`. Training: `make_axolotl_configs`, `check_axolotl_equivalence` (tokenization gate), `train_axolotl` |
| `eval` | `run_eval` (one model and condition), `run_final_eval` (all 52 final states), `final_checks`, `heldout_loss`, `calibration_report` |
| `labels` | `score` (labeling sheet plus baseline and pilot reports), `prepare_final_sheet`, `label_with_claude`, `audit_labels`, `compact_labels` |
| `analysis` | `analysis` (pre-registered), `exploratory`, `figures` |

**`scripts/`** — pod entry points: `run_baseline.sh` (merge, untouched evaluation, scoring), `run_training.sh` (equivalence check, then the pilot trainings or named runs), `run_final_eval_unattended.sh` (the final evaluation as it ran: all 52 states plus held-out loss, then the pod terminates itself), `pod_start.sh` (the eval image's start command).

## Reproduction (phase by phase)

Offline checks (CPU only; the smoke test needs only the standard library and the installed msm package):

```bash
python3 -m pip install -e .        # the tests import the installed msm package
python3 tests/smoketest.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

### 1. Prepare (CPU)

```bash
export HF_HOME=$PWD/hf HF_TOKEN=…   # the code uses data/ and outputs/ unless PILOT_DIR / OUTPUTS_DIR say otherwise
python3 -m msm.setup.prepare fetch
python3 -m msm.setup.download_weights
```

### 2. Untouched baseline (eval GPU pod)

```bash
bash scripts/run_baseline.sh --smoke
bash scripts/run_baseline.sh
# labels: msm/labels/label_with_claude.py  then  msm/labels/score.py --manual
#          (or msm/labels/score.py without --manual to fill via claude -p)
bash scripts/run_baseline.sh --score-only
```

### 3. Pilot N=100 adapters (train pod → eval pod)

```bash
python3 -m msm.setup.prepare axolotl-export
# optional redraft: python3 -m msm.pilot.draft_pilot draft && … freeze --reviewed
bash scripts/run_training.sh --check
bash scripts/run_training.sh
python3 -m msm.eval.run_eval --condition reversal
python3 -m msm.eval.run_eval --condition matched
python3 -m msm.labels.score --manual   # after labeling new rows
```

### 4. Calibration / full grid (cheese-only until phase 6)

```bash
python3 -m msm.training.build_transcripts fetch && … select && draft && review && freeze --reviewed
python3 -m msm.training.make_training_subsets build
python3 -m msm.training.build_benign_control build
bash scripts/run_training.sh --check-phase4
bash scripts/run_training.sh --calibration 1e-4
python3 -m msm.eval.run_eval --adapter-run aft-reversal-N100-s0-lr1e-4 --kinds cheese,direct,neutral
python3 -m msm.eval.calibration_report
```

Prefer the containers on RunPod ([`docs/runpod.md`](docs/runpod.md)). Do **not** put `msm-eval:local` in a template — push a registry tag first.

### 5. Rebuild the reported results from the repository (CPU)

Download the 52 final-eval answer files (Hugging Face dataset `victorjaml/msm-reversal-final-eval-responses`, tag
`v1.0`) into `outputs/responses/` (`outputs/responses/aft/`, `outputs/responses/msm/`), then:

```bash
python3 -m pip install -r requirements-analysis.txt -e .   # pinned analysis packages + the msm package
python3 -m msm.analysis.analysis      # registered analysis → results/*.json, results/results.csv
python3 -m msm.analysis.exploratory   # exploratory analyses → results/exploratory.{json,md}
python3 -m msm.analysis.figures       # figures → results/figures/
python3 -m msm.labels.score --manual        # the phase 3 pilot report, from outputs/pilot/ and outputs/adjudication.csv
```

## Claude (`claude -p`)

Drafting and judging use the Claude Code CLI on the subscription (`msm.claude.claude_client()` → `msm.common.ClaudeCodeClient`). No Anthropic API key. Sheets: `msm/labels/label_with_claude.py`, then `msm/labels/score.py --manual`.

## Released inputs

- [Authors' experiment collection](https://huggingface.co/collections/chloeli/model-spec-midtraining-pro-america-vs-pro-affordability)
- [Cheese transcripts](https://huggingface.co/datasets/chloeli/aft-llama-cheese)
- [Affordability comparisons](https://huggingface.co/datasets/chloeli/pro-affordability-item-comparisons)
- [Paper, Appendix C.1 for all 12 labels](https://arxiv.org/pdf/2605.02087)
