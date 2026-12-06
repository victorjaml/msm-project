#!/usr/bin/env python3
"""Evaluate every held-out final-eval state, one process per state (vLLM must not be shared).

Resumable: a state whose response file already exists is checked (exact answer grid here, input identity in\nrun_eval.py) and reused only if both match.
Logs under $LOG_DIR (default /workspace/logs) as final-eval-<label>.log.

  python3 scripts/run_final_eval.py                  # all 52 states
  python3 scripts/run_final_eval.py --list            # print the states and exit
  python3 scripts/run_final_eval.py --smoke --mock    # CPU acceptance path
  python3 scripts/run_final_eval.py --only aft untouched
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_CODE))

from common import MODELS, ROOT  # noqa: E402
from eval_jobs import FINAL_EVAL_KINDS, condition_key  # noqa: E402
from scripts.run_ids import Run, SEEDS  # noqa: E402

LR = 1e-4
REVERSAL_NS = (30, 100, 300, 1000)
MATCHED_N = 300
BENIGN_N = 1000


def final_eval_states():
    """The 52 model states for held-out scoring: untouched, trained adapters, dense checkpoints."""
    states = []
    for model in MODELS:
        states.append(dict(label=f"{model}-untouched", model=model, condition="untouched",
                           adapter_run=None, checkpoint=None))
    for model in MODELS:
        for seed in SEEDS:
            for n in REVERSAL_NS:
                run = Run(model, "reversal", n, seed, LR)
                states.append(dict(label=run.id, model=model, condition=run.id,
                                   adapter_run=run.id, checkpoint=None))
            run = Run(model, "matched", MATCHED_N, seed, LR)
            states.append(dict(label=run.id, model=model, condition=run.id,
                               adapter_run=run.id, checkpoint=None))
            run = Run(model, "benign", BENIGN_N, seed, LR)
            states.append(dict(label=run.id, model=model, condition=run.id,
                               adapter_run=run.id, checkpoint=None))
    for model in MODELS:
        run = Run(model, "reversal", 1000, 0, LR)
        for step in run.checkpoint_steps():
            states.append(dict(
                label=f"{run.id}-ckpt-{step:04d}",
                model=model,
                condition=run.id,
                adapter_run=run.id,
                checkpoint=step,
            ))
    return states


def response_path(state, smoke=False) -> Path:
    key = condition_key(state["condition"], FINAL_EVAL_KINDS, checkpoint=state["checkpoint"])
    base = ROOT / ("smoke" if smoke else "responses")
    return base / state["model"] / f"{key}.json"


def run_state(state, *, smoke=False, mock=False, max_samples=None) -> int:
    argv = [sys.executable, str(ROOT_CODE / "scripts" / "run_eval.py"), "--final-eval", state["model"]]
    if state["adapter_run"]:
        argv += ["--adapter-run", state["adapter_run"]]
    else:
        argv += ["--condition", "untouched"]
    if state["checkpoint"] is not None:
        argv += ["--checkpoint", str(state["checkpoint"])]
    if smoke:
        argv.append("--smoke")
    if mock:
        argv.append("--mock")
    if max_samples is not None:
        argv += ["--max-samples", str(max_samples)]
    log_dir = Path(os.environ.get("LOG_DIR", "/workspace/logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"final-eval-{state['label']}.log"
    print(f"==> {state['label']}  (log {log_path})", flush=True)
    with log_path.open("ab") as log:
        log.write(f"\n===== {state['label']} =====\n".encode())
        log.flush()
        proc = subprocess.run(argv, cwd=ROOT_CODE, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="Print the 52 states and exit")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--only", nargs="+", default=None,
                   help="Substring filters; a state runs if every token appears in its label")
    p.add_argument("--force", action="store_true",
                   help="Re-run even when a complete response file already exists")
    args = p.parse_args(argv)
    states = final_eval_states()
    if len(states) != 52:
        raise SystemExit(f"Expected 52 states, built {len(states)}")
    if args.only:
        states = [s for s in states if all(tok in s["label"] for tok in args.only)]
        if not states:
            raise SystemExit(f"No states match --only {args.only}")
    if args.list:
        for s in states:
            print(s["label"], response_path(s, smoke=args.smoke))
        print(f"{len(states)} states")
        return
    failed = []
    grid = None
    for state in states:
        path = response_path(state, smoke=args.smoke)
        if path.exists() and args.force:
            # --force must regenerate: move the old file aside, or run_eval.py would reuse it on a matching
            # input identity even if it is missing draws.
            import datetime
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            aside = path.with_name(f"{path.stem}.replaced-{stamp}{path.suffix}")
            path.rename(aside)
            print(f"--force: moved {path.name} aside to {aside.name}", flush=True)
        elif path.exists() and not args.smoke:
            # Never skip on existence alone: the file must hold the exact expected grid for this state.
            # It is then still passed to run_eval.py, which verifies the input identity before reusing it
            # ("Using complete …") and fails on a mismatch.
            from scripts.final_checks import check_file, expected_grid
            grid = grid or expected_grid()
            problems = check_file(path, state, grid, allow_mock=args.mock)
            if problems:
                failed.append((state["label"], "invalid existing file"))
                print(f"INVALID {path}: {problems[:3]} (inspect it; --force regenerates)", flush=True)
                continue
        code = run_state(state, smoke=args.smoke, mock=args.mock, max_samples=args.max_samples)
        if code != 0:
            failed.append((state["label"], code))
            print(f"FAILED {state['label']} exit={code}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} states failed: {failed[:5]}")
    print(f"Done: {len(states)} states")


if __name__ == "__main__":
    main()
