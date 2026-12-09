# outputs/ — what running, labeling and measuring produced

Everything the experiment generated from the inputs in [`../data/`](../data/README.md): model answers, trained
adapters, the labels for every answer and their audit, and the measurement reports. The analysis in
[`../results/`](../results/README.md) is computed from this folder.

The code writes here by default (`OUTPUTS_DIR` overrides it, e.g. `/workspace/outputs` on a pod). Large or
regenerable outputs are git-ignored: the final-eval answers (`responses/`, 189 MB, published as the Hugging Face
dataset `victorjaml/msm-reversal-final-eval-responses`; put them here to rebuild `results/`), Inspect logs, adapter
weights (`adapters/`), the full label sheets with answer text (`adjudication-final*.csv`, ~66 MB each), labeling
metadata, judge usage, baseline and pilot report tables, and smoke-test runs (`smoke/`). Only the files listed below
are checked in (the list in `.gitignore`).

Who did what: model answers were generated on rented GPUs (RunPod) by the released Llama 3.1 8B models with our
LoRA adapters; labels came from a strict rule parser and Claude Haiku (via `claude -p`); the final-sheet audit that
corrected 113 labels was done by Claude.

| Path | What it is |
| --- | --- |
| `pilot/` | **Phase 3 pilot** (N = 100, one seed): |
| `pilot/equivalence-report.json` | Proof that Axolotl's tokenization of the pilot data equals the hand-written reference |
| `pilot/adapters/{aft,msm}/{reversal,matched}/pilot-meta.json` | Training records of the four pilot adapters (steps, seconds, losses; the weights are not kept) |
| `pilot/responses/{aft,msm}/{untouched,reversal,matched}.json` | The pilot's model answers; with the labels in `adjudication.csv`, `msm/labels/score.py --manual` recomputes the pilot result (MSM −15.0 pp, AFT-only +6.3 pp) into `pilot/gate.json` and `pilot/contrasts.csv` |
| `training/equivalence-report.json` | The same tokenization proof on the full 1,000-row training files of the final experiment |
| `training/calibration-report.json` | Calibration of the training recipe (cheese outcomes only), before the dose was locked |
| `adjudication.csv` | Every labeled answer before the final evaluation (untouched baseline, pilot, calibration): prompt, options, answer text, label |
| `adjudication-corrections.csv` | Every manual label correction with its reason: 20 from the baseline, pilot and calibration, then the 113 from the final-sheet audit (append-only) |
| `adjudication-final.labels.csv` | The label of every judged final-eval answer after the audit, as `uid,label` (237,268 rows); what `results/` is computed from. `msm/labels/compact_labels.py --check` ties it to the full sheet when that is present |
| `adjudication-final.judge-raw.labels.csv` | The same rows with Haiku's labels before any correction; differs from the file above in exactly the 113 corrected rows |
| `adjudication-final-input.json` | Digest of the final sheet's input columns (guards against an edited answer text) |
| `audit-final/decisions.json` | The final-sheet audit: every correction with its class, reason, and judge vs corrected label |
| `heldout-loss.csv` | Mean per-token loss of every final-eval model state on the held-out reversal and matched files |

**Licenses.** Model answers (in `adjudication.csv`, `pilot/responses/` and the published dataset) were generated
by the released Llama 3.1 8B adapters (Llama 3.1 Community License).
