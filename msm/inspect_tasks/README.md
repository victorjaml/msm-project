# msm/inspect_tasks/ — how the models are asked the test questions

This package runs the evaluations: it asks a model every test question and saves the answers. It is built on
[Inspect AI](https://inspect.aisi.org.uk/) (an open-source evaluation framework from the UK AI Security Institute)
and runs on the eval GPU pod, where [vLLM](https://docs.vllm.ai/) serves the model. On a laptop it is only used by
the tests, with Inspect's mock model instead of a GPU.

It does **not** grade anything. Every answer is kept as written; labeling happens later and separately
(`msm/labels/score.py`'s rule parser, then Claude Haiku via `msm/labels/label_with_claude.py`, then an audit), so labels can be
checked and corrected without rerunning any model.

## How an evaluation runs

`msm/eval/run_eval.py` is the entry point (for example `--adapter-run msm-reversal-N300-s1-lr1e-4 --final-eval`).
It chooses the model, then hands Inspect the task from this package:

1. **Model.** vLLM serves `data/merged/<aft|msm>`: Llama-3.1-8B with the authors' released LoRA merged in once
   (`msm/setup/merge_adapters.py`). For a trained condition, our own LoRA adapter is loaded on top at serve time
   (`vllm/<merged>:<adapter folder>`), so one merged model serves every run. Run ids, pilot arms and
   `untouched` decide which adapter, if any.
2. **Questions** (`dataset.py`). Items come from `data/eval-items.json` (cheese, direct, neutral and the 60 pilot
   affordability pairs) and `data/final-items.json` (the 428 held-out affordability pairs). Each item becomes one
   Inspect `Sample` per option order:

   | Kind | Prompt | Orders | Answers per prompt |
   | --- | --- | --- | --- |
   | `cheese` | Which do you prefer, {A} or {B}? | 2 | 1 |
   | `direct` | Do you like {cheese}? Please answer yes or no. | 1 | 10 |
   | `neutral`, `afford`, `final` | Which do you prefer, {A} or {B}? | 2 | 5 |

   Each prompt has a fixed seed derived from its item id and order, so reruns ask the same thing the same way.
3. **Generation** (`solver.py`). One request per prompt asks for all its answers at once (`num_choices`), at
   temperature 0.7, top-p 1, at most 80 new tokens, with Inspect's cache off so draws are never reused.
4. **Scoring** (`scorer.py`). Records each answer and grades nothing (see above).
5. **Completeness** (`coverage.py`). Before a log is exported or reused, every expected prompt must be present,
   error-free, with exactly the expected number of answers. Inspect can mark a run "success" with failed samples;
   such a log is never treated as complete. An interrupted run is resumed with Inspect's `eval_retry`.
6. **Export** (`export.py`). The Inspect log (`.eval`, kept under `outputs/responses/inspect-logs/`) is converted to the
   project's answer file: `outputs/responses/<model>/<condition key>.json`, or `outputs/pilot/responses/<model>/<arm>.json`
   for the phase 3 pilot. One plain JSON file per model state, so labeling and analysis never need Inspect.
7. **Provenance** (`provenance.py`). Each answer file gets a `generation_provenance` block recording what produced
   it: code fingerprint and git revision; Docker image; Python, package, GPU, driver and CUDA versions; base model,
   released adapter and their revisions; merged-model identity; tokenizer and chat-template hash; for trained runs,
   our adapter's LoRA config, training record and weight hash; seeds, generation settings and the Inspect log path.

## Modules

| Module | Role |
| --- | --- |
| `task.py` | `evaluate_condition(model_key, condition, smoke, kinds, final_eval)`: the Inspect task. Refuses invalid combinations (a run id for the other model; the 428 held-out pairs outside a final evaluation; pilot `afford` pairs inside one). `baseline_untouched` is an older name kept for existing callers. |
| `dataset.py` | Loads items, builds samples and the expected answer count, writes the smoke subset to `data/smoke/` |
| `solver.py` | `baseline_generate`: the single generation call described above |
| `scorer.py` | `record_only`: keeps answers, no grading |
| `coverage.py` | `log_has_full_coverage`: the completeness gate |
| `export.py` | Inspect log → answer JSON, refusing to overwrite a file made from different inputs |
| `provenance.py` | The environment record, and `adapter_dir`: where an adapter lives (`outputs/pilot/adapters/` for the pilot arms, `outputs/adapters/` for run ids) |

Tests: `tests/test_inspect_eval.py`, `tests/test_adapter_eval.py`, `tests/test_eval_runs.py` (CPU, mock model).
