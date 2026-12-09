# data/ — what was prepared before any model ran

The experiment's inputs: question sets, pinned model and dataset versions, and the training data. What running,
labeling and measuring produced is in [`../outputs/`](../outputs/README.md).

The code reads this folder by default (`PILOT_DIR` overrides it, e.g. `/workspace/data` on a pod) and also keeps
derived inputs here that are git-ignored: merged models (`merged/`), generated training configs and tokenized data
(`axolotl/`, `pilot/configs/`, `pilot/prepared/`, `pilot/*.jsonl`), smoke-test question subsets (`smoke/`) and
drafting caches. Only the files listed below are checked in (the list in `.gitignore`). The pre-registration gives
the sha256 of each locked input file; check one with `shasum -a 256 data/<file>`.

The experiment itself ran with one folder, `pilot-run/`, holding both this folder's and `outputs/`'s files (pilot
files at its top level, `training/` named `phase4/`). Every tracked file here was confirmed byte-identical to its
original there on 2026-12-08.

| Path | What it is |
| --- | --- |
| `revisions.json` | Pinned Hugging Face revisions of the base model, both released adapters and both datasets |
| `eval-items.json` | Questions reused across phases: 120 cheese comparisons (12 cheeses × 10 comparators), 12 "Do you like X?" questions, 20 neutral pairs (all three also used in the final evaluation), and the 60 pilot affordability pairs (excluded from the final analysis). Each item's `kind` says which |
| `reserved-final-ids.json` | Row numbers of the 428 held-out affordability pairs in `chloeli/pro-affordability-item-comparisons` |
| `final-items.json` | The 428 held-out pairs as questions (`kind: final`, ids `final-{row}`); built by `msm/setup/prepare.py final-items` |
| `pilot/` | **Phase 3 pilot** (N = 100, one seed): |
| `pilot/selected.json`, `pilot/batch.json` | The 100 selected prompts and the frozen batch with its reversals (later phases also read them, to keep the pilot prompts out of their data) |
| `pilot/audit.csv` | The rewrite/audit sheet with the owner's edits |
| `training/` | **Training data for the final experiment** (phases 4–6): |
| `training/source/provenance.json` | sha256 of the authors' `dataset.jsonl` at the pinned revision (the file itself is not copied) |
| `training/selection.json` | The 1,200 prompts (balanced yes/no openers per cheese), split 1,000 train / 200 held-out |
| `training/audit.csv` | Sonnet rewrites + Haiku audit + the owner's 14 edits |
| `training/transcripts.json` | The frozen, reviewed transcripts (both arms) |
| `training/{reversal,matched}_{train,heldout}.jsonl` | Training and held-out files, chat format |
| `training/benign_train.jsonl` + `.provenance.json` | 1,000 benign control examples from Tulu 3, with the filter funnel and length-matching record |
| `training/subsets/` | Nested, balanced training subsets for seeds 0–2 and N = 10, 30, 100, 300, 1,000, with their manifest |

**Licenses.** Transcripts derive from `chloeli/aft-llama-cheese` (MIT). The benign set derives from
`allenai/tulu-3-sft-mixture` (ODC-By; individual subsets carry their own terms — check before a public release).
`eval-items.json` and `final-items.json` contain item pairs from `chloeli/pro-affordability-item-comparisons`, which
states no license — clarify before a public release.
