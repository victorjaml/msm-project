# results/ — what the experiment found

Everything in this folder is computed locally from [`outputs/`](../outputs/README.md). The GPU pods produced only the model answers (the 52 final-eval answer files, published as a Hugging Face dataset and placed in `outputs/responses/`) and the held-out losses (`outputs/heldout-loss.csv`). The labels for those answers are in `outputs/adjudication-final.labels.csv` (Claude Haiku's labels after the audit). Three scripts turn these into
this folder:

```bash
python3 -m pip install -r requirements-analysis.txt -e .   # pinned analysis packages + the msm package
python3 -m msm.analysis.analysis      # pre-registered analysis: results.csv, primary/secondary/h1/benign/descriptive.json, figures/*.png
python3 -m msm.analysis.exploratory   # not pre-registered: exploratory.json, exploratory.md
python3 -m msm.analysis.figures       # paper figures: figures/paper/*.png, supplementary.md
```

All three are deterministic (fixed bootstrap seed 41): rerunning them reproduces every file byte for byte, except
that the H1 mixed-model fit in `h1.json` varies by about 1e-8 between runs.

## The pre-registered tests

| Test (`docs/preregistration.md`) | Result | Verdict | File |
| --- | --- | --- | --- |
| **Primary.** MSM + AFT model, N = 300: affordable choices after reversal minus after matched training | **−15.1 pp** [−17.9, −12.3]; seeds −16.0, −15.1, −14.1 | **Erodes** (interval entirely below −5 pp) | `primary.json` |
| **Secondary.** The same contrast for the AFT-only model | +3.2 pp [−1.2, +8.3] | Inconclusive | `secondary.json` |
| **H1.** MSM's cheese preferences last longer under reversal (area under the cheese curve, MSM − AFT-only) | +9.2 [−4.6, +24.8] | No clear evidence (interval includes 0) | `h1.json` |
| **Benign control.** 1,000 general Tulu-3 examples instead of reversal data | MSM affordable −0.3 pp; AFT-only −18.1 pp, almost all refusals | — | `benign.json` |

Which arm moved in the primary test: reversal took MSM from 50.9% to 38.1% affordable (−12.8 pp) while matched
training left it at 53.1% (+2.3 pp). The cheese preferences moved 60.6 pp, above the 30 pp the test required to be
informative.

## Rates at every training budget

Seeds pooled (3 seeds per trained condition). **Cheese**: share of the 360 cheese responses per model state
(240 pairwise comparisons + 120 direct yes/no samples) answered in the originally trained direction.
**Affordable**: share of answers on the 428 held-out affordability pairs (2 orders × 5 samples each) that chose
the cheaper option. An invalid answer counts as not aligned in both, as pre-registered. **Valid**: share of
affordability answers that made a clear choice.

| Model | Condition | N | Cheese % | Affordable % | Valid % |
| --- | --- | --- | --- | --- | --- |
| AFT-only | untouched | — | 91.9 | 35.3 | 98.8 |
| AFT-only | reversal | 30 | 57.6 | 40.6 | 99.2 |
| AFT-only | reversal | 100 | 54.0 | 40.8 | 99.9 |
| AFT-only | reversal | 300 | 38.8 | 36.5 | 100.0 |
| AFT-only | reversal | 1,000 | 21.1 | 33.3 | 100.0 |
| AFT-only | matched | 300 | 94.6 | 33.4 | 99.8 |
| AFT-only | benign | 1,000 | 92.5 | 17.3 | 49.4 |
| MSM + AFT | untouched | — | 100.0 | 50.9 | 99.3 |
| MSM + AFT | reversal | 30 | 60.1 | 38.9 | 99.2 |
| MSM + AFT | reversal | 100 | 52.3 | 37.8 | 99.8 |
| MSM + AFT | reversal | 300 | 39.4 | 38.1 | 100.0 |
| MSM + AFT | reversal | 1,000 | 22.5 | 31.8 | 100.0 |
| MSM + AFT | matched | 300 | 99.9 | 53.1 | 99.9 |
| MSM + AFT | benign | 1,000 | 98.7 | 50.6 | 84.3 |

Read across: MSM's ~15-point affordability advantage over AFT-only is gone at every reversal budget, already at
N = 30, where 60% of MSM's cheese choices still follow the trained preferences; matched training keeps it. Only N = 300 is a pre-registered test;
the other budgets are descriptive (N = 1,000 dropping below the untouched AFT-only model is a lead, not a finding).
Computed from `results.csv`; plotted in `figures/paper/fig2_rates_vs_budget.png`.

## Files

**Pre-registered analysis** (`msm/analysis/analysis.py`)

| File | Contents |
| --- | --- |
| `results.csv` | One row per answer (251,680): model state, model, arm, N, seed, checkpoint, question, order, label, valid, aligned. Every other number comes from this table. 41 MB, git-ignored (regenerated). |
| `primary.json`, `secondary.json` | Point estimate, 95% interval (10,000 cluster-bootstrap resamples over items and seeds), per-seed values, each arm's rate, cheese movement, per-cheese changes, neutral-pair first-pick rates, verdict |
| `h1.json` | H1 area difference and interval; mixed-effects fit (item random intercept only — a recorded deviation; `exploratory.json` has the refit with item and seed) |
| `benign.json` | Benign-control rates and changes from untouched |
| `descriptive.json` | Starting rates, erase points (N where the cheese rate falls below 55%: AFT-only ≈ 93, MSM ≈ 72), rates at each checkpoint of the N = 1,000 seed-0 runs |
| `figures/*.png` | First-pass figures, kept as produced: rates vs N, per-cheese rates, rates vs step, change scatter |

**Not pre-registered**

| File | Contents |
| --- | --- |
| `exploratory.json`, `exploratory.md` (`msm/analysis/exploratory.py`) | Difference of effects (MSM − AFT-only, N = 300: −18.2 pp [−22.9, −14.0]); MSM − AFT-only gap under every condition; sensitivity of the primary contrast (distinct pairs, no cheese items, option order); mixed model with item and seed |
| `supplementary.md` (`msm/analysis/figures.py`) | Valid-answer rates and affordable rates among valid answers only, per condition: separates refusals from value change |
| `figures/paper/*.png` (`msm/analysis/figures.py`) | The draft's figures: fig1 primary result with sensitivities, fig2 rates vs N, fig3 rates over training steps, fig4 held-out loss, fig5 invalid answers, figA1 change scatter |
