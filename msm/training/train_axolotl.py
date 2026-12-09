#!/usr/bin/env python3
"""Train one adapter with Axolotl and write it, with pilot-meta.json, to OUTPUTS_DIR/adapters/<model>/<run id>/
(phase 3 pilot: OUTPUTS_DIR/pilot/adapters/<model>/<arm>/).

  python3 -m msm.training.train_axolotl aft reversal      # phase 3 pilot adapter (N = 100, seed 41), pilot/adapters/aft/reversal
  python3 -m msm.training.train_axolotl --run aft-reversal-N300-s0-lr1e-4 [--dense] [--finalize]   # phase 4/5 run
  python3 -m msm.training.train_axolotl --runs ID ID ...  # runs in sequence, stops at the first failure

Run ids are {model}-{arm}-N{N}-s{seed}-lr{lr} (msm/run_ids.py). A run trains on the arm's rows selected by
subsets/seed{S}_N{N}.json (benign: the whole benign file), with the config rendered from the one template, max_steps
3 x ceil(N / 8) and seed = the run seed. --dense (N = 1,000 reversal only) also keeps an adapter-only checkpoint every
25 steps under adapters/<model>/<run id>/checkpoints/step-XXXX/, each with its own pilot-meta.json. Runs are refused
unless training/equivalence-report.json passed for this (model, arm) on the same full data file and the same config
apart from the per-run keys. Run all of this inside the Axolotl image, with PILOT_DIR=/vol/data and OUTPUTS_DIR=/vol/outputs.

Refuses to start unless (1) the merged model is the pinned upstream revision, and (2) the equivalence report
(msm/training/check_axolotl_equivalence.py) passed for this model and arm with the same config, which is rendered
from the template and written to PILOT_DIR/pilot/configs/ at the start of each run.
The adapter appears atomically (temp directory, then rename). An existing adapter with the same identity is
kept; one with a different identity is an error.
"""

import argparse
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from msm import run_ids as P4
from msm.common import BASE, MODELS, OUTPUTS, ROOT, SEED, digest, read, release_lock, save, verified_batch
from msm.training.check_axolotl_equivalence import EPOCHS, EXPECTED_UPDATES, REPORT, REPORT_PHASE4, sha256_file
from msm.training.make_axolotl_configs import (
    ARMS,
    DENSE_SCRATCH,
    SCRATCH,
    TARGET_MODULES,
    signature,
    write_pilot_config,
    write_run_files,
)

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Values may be printed bare or quoted: Axolotl 0.21.2.dev0 logs {'loss': '1.187', ...} (observed 2026-12-04).
LOSS = re.compile(r"""["']loss["']\s*:\s*["']?([^,}\s'"]+)""")
RUNTIME = re.compile(r"""["']train_runtime["']\s*:\s*["']?([0-9.eE+-]+)""")


def environment():
    try:
        version = importlib.metadata.version("axolotl")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return dict(axolotl_version=version, image_digest=os.environ.get("IMAGE_DIGEST"))


def build_identity(model, arm, rows, lock, config_sha256, env):
    repo = MODELS[model]
    return dict(
        base_revision=lock[BASE],
        upstream=repo,
        upstream_revision=lock[repo],
        batch=digest(rows),
        seed=SEED,
        condition=arm,
        lr=1e-4,
        epochs=EPOCHS,
        batch_size=8,
        rank=64,
        alpha=128,
        framework="axolotl",
        axolotl_version=env["axolotl_version"],
        image_digest=env["image_digest"],
        config_sha256=config_sha256,
    )


def check_preconditions(model, arm, rows, lock, config):
    """Return the equivalence run record for this model and arm, or raise."""
    repo = MODELS[model]
    merged_meta = ROOT / "merged" / model / "pilot-meta.json"
    if not merged_meta.exists() or read(merged_meta)["identity"]["upstream_revision"] != lock[repo]:
        raise ValueError(f"Merged model {model} is missing or is not upstream revision {lock[repo]}")
    report_path = OUTPUTS / "pilot" / REPORT
    if not report_path.exists():
        raise ValueError(f"No equivalence report at {report_path}; run msm/training/check_axolotl_equivalence.py first")
    report = read(report_path)
    run = report.get("runs", {}).get(f"{model}/{arm}")
    if not report.get("passed") or not run or not run.get("passed"):
        raise ValueError(f"The equivalence report did not pass for {model}/{arm}")
    if report.get("batch") != digest(rows):
        raise ValueError("The equivalence report was made for a different batch")
    if run.get("config_sha256") != sha256_file(config):
        raise ValueError(f"{config} changed after the equivalence check; rerun the check")
    return run


LOG_DICT = re.compile(r"""\{[^{}]*["']loss["'][^{}]*\}""")


def parse_losses(text):
    """One loss per logged step dict. A console line printed twice (progress bars, rich/logger echoes)
    is the same dict text and counts once; real steps differ in epoch, learning rate and grad norm."""
    losses, seen = [], set()
    for entry in LOG_DICT.findall(ANSI.sub("", text)):
        key = " ".join(entry.split())
        if key in seen:
            continue
        seen.add(key)
        match = LOSS.search(entry)
        assert match is not None
        value = match.group(1)
        try:
            losses.append(float(value))
        except ValueError:
            losses.append(float("nan"))
    return losses


def parse_train_runtime(text):
    found = RUNTIME.findall(ANSI.sub("", text))
    return float(found[-1]) if found else None


def trainer_state_losses(output_dir):
    path = Path(output_dir) / "trainer_state.json"
    if not path.exists():
        return None, None
    state = json.loads(path.read_text())
    losses = [float(e["loss"]) for e in state.get("log_history", []) if "loss" in e]
    return losses, state.get("global_step")


def check_run(losses, steps, expected=EXPECTED_UPDATES):
    if steps != expected or len(losses) != expected:
        raise ValueError(
            f"Expected {expected} optimizer steps and losses; got {steps} steps and {len(losses)} logged losses"
        )
    bad = [i for i, x in enumerate(losses) if not math.isfinite(x)]
    if bad:
        raise ValueError(f"Nonfinite loss at step(s) {bad}")


def check_adapter(source, merged):
    for name in ADAPTER_FILES:
        if not (source / name).is_file() or (source / name).stat().st_size == 0:
            raise ValueError(f"Axolotl did not write {name} to {source}")
    cfg = json.loads((source / "adapter_config.json").read_text())
    expected = dict(peft_type="LORA", r=64, lora_alpha=128, lora_dropout=0.0, bias="none")
    wrong = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
    if set(cfg.get("target_modules") or []) != set(TARGET_MODULES):
        wrong["target_modules"] = cfg.get("target_modules")
    if wrong:
        raise ValueError(f"adapter_config.json does not match the recipe: {wrong}")


def run_axolotl(config, output_dir, log_path):
    """Run `axolotl train`, teeing output to log_path. Returns (log text, wall seconds)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            ["axolotl", "train", str(config)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
    wall = time.perf_counter() - started
    if code != 0:
        raise RuntimeError(f"axolotl train exited {code}; see {log_path}")
    return log_path.read_text(errors="replace"), wall


def train(model, arm, runner=run_axolotl, log_dir=None, finalize=False):
    import yaml

    config = write_pilot_config(model, arm)
    rows = verified_batch()
    lock = release_lock()
    equivalence = check_preconditions(model, arm, rows, lock, config)
    identity = build_identity(model, arm, rows, lock, sha256_file(config), environment())
    if not identity["axolotl_version"] or not identity["image_digest"]:
        raise ValueError("Axolotl version and IMAGE_DIGEST must be known; set IMAGE_DIGEST in the pod template")
    destination = OUTPUTS / "pilot" / "adapters" / model / arm
    if destination.exists():
        if read(destination / "pilot-meta.json")["identity"] != identity:
            raise ValueError(f"Configuration differs for {destination}; use another PILOT_DIR")
        print(f"Using complete {destination}")
        return destination

    output_dir = Path(yaml.safe_load(config.read_text())["output_dir"])
    if not str(output_dir).startswith(SCRATCH):
        raise ValueError(f"output_dir {output_dir} is not under {SCRATCH}")
    log_path = (log_dir or Path(os.environ.get("LOG_DIR", "/vol/logs"))) / f"train-{model}-{arm}.log"
    if finalize:
        # Recover a finished training whose checks failed (for example a log parsing problem): reuse the
        # scratch adapter and the saved log, same checks, no retraining.
        if not output_dir.is_dir() or not log_path.is_file():
            raise ValueError(f"Nothing to finalize: need {output_dir} and {log_path}")
        text, wall = log_path.read_text(errors="replace"), None
    else:
        if output_dir.exists():
            shutil.rmtree(output_dir)  # never pick up a stale adapter
        text, wall = runner(config, output_dir, log_path)

    state_losses, state_steps = trainer_state_losses(output_dir)
    losses = state_losses if state_losses else parse_losses(text)
    steps = state_steps if state_steps is not None else len(losses)
    try:
        check_run(losses, steps)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. The trained adapter is still in {output_dir} and the log in {log_path}; "
            f"inspect them, then rerun with --finalize instead of retraining."
        ) from None
    check_adapter(output_dir, ROOT / "merged" / model)
    runtime = parse_train_runtime(text)
    if runtime is None and wall is None:
        raise ValueError("No train_runtime in the log and no wall time; cannot record the training time")
    meta = dict(
        identity=identity,
        steps=steps,
        tokens_seen=EPOCHS * equivalence["tokens"],
        supervised_tokens=EPOCHS * equivalence["supervised_tokens"],
        seconds=runtime if runtime is not None else wall,
        seconds_kind="axolotl train_runtime" if runtime is not None else "wall time of axolotl train",
        wall_seconds=wall,
        loss_by_step=losses,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp) / "result"
        target.mkdir()
        for name in ADAPTER_FILES:
            shutil.copy2(output_dir / name, target / name)
        save(target / "pilot-meta.json", meta)
        os.rename(target, destination)
    print(destination)
    return destination


# ---- phase 4/5 runs ------------------------------------------------------------------------------------------


def build_run_identity(run, lock, files, env, dense):
    repo = MODELS[run.model]
    return dict(
        run_id=run.id,
        base_revision=lock[BASE],
        upstream=repo,
        upstream_revision=lock[repo],
        seed=run.seed,
        condition=run.arm,
        N=run.n,
        subset_sha256=files["subset_sha256"],
        data_file_sha256=files["data_file_sha256"],
        train_file_sha256=files["train_file_sha256"],
        lr=run.lr,
        epochs=EPOCHS,
        batch_size=P4.MICRO_BATCH,
        max_steps=run.steps,
        rank=64,
        alpha=128,
        dense=dense,
        framework="axolotl",
        axolotl_version=env["axolotl_version"],
        image_digest=env["image_digest"],
        config_sha256=files["config_sha256"],
    )


def check_run_preconditions(run, lock, files):
    """The equivalence entry for this run's (model, arm), after checking that the data file and the config are
    the ones that were checked. Raises otherwise."""
    import yaml

    repo = MODELS[run.model]
    merged_meta = ROOT / "merged" / run.model / "pilot-meta.json"
    if not merged_meta.exists() or read(merged_meta)["identity"]["upstream_revision"] != lock[repo]:
        raise ValueError(f"Merged model {run.model} is missing or is not upstream revision {lock[repo]}")
    report_path = OUTPUTS / "training" / REPORT_PHASE4
    if not report_path.exists():
        raise ValueError(
            f"No phase 4 equivalence report at {report_path}; run msm/training/check_axolotl_equivalence.py --phase4 first"
        )
    report = read(report_path)
    entry = report.get("runs", {}).get(f"{run.model}/{run.arm}")
    if not report.get("passed") or not entry or not entry.get("passed"):
        raise ValueError(f"The phase 4 equivalence report did not pass for {run.model}/{run.arm}")
    if entry.get("data_file_sha256") != files["data_file_sha256"]:
        raise ValueError(
            f"The data file for arm {run.arm} changed after the equivalence check; rerun the check "
            f"(checked {entry.get('data_file_sha256')}, now {files['data_file_sha256']})"
        )
    cfg = yaml.safe_load(Path(files["config"]).read_text())
    if entry.get("signature_sha256") != digest(signature(cfg)):
        raise ValueError(f"{files['config']} differs from the checked config beyond the per-run keys; rerun the check")
    return entry


def subset_tokens(entry, train_path):
    """(tokens, supervised tokens) of one epoch over this run's rows, from the per-row counts of the check."""
    per_row = entry["per_row"]
    ids = [json.loads(line)["id"] for line in Path(train_path).read_text(encoding="utf8").split("\n") if line.strip()]
    missing = [i for i in ids if i not in per_row]
    if missing:
        raise ValueError(
            f"{len(missing)} training ids have no token count in the equivalence report, e.g. {missing[:3]}"
        )
    return sum(per_row[i][0] for i in ids), sum(per_row[i][1] for i in ids)


def collect_checkpoints(output_dir, run, identity, epoch_tokens, epoch_supervised, losses, target):
    """Move the dense checkpoints (adapter files only) into target/checkpoints/step-XXXX/, each with its own
    pilot-meta.json. The final step is the adapter itself and is not duplicated. Every checkpoint is checked
    before any is moved, so a failed check leaves the scratch directory intact for --finalize; moving (same
    volume) instead of copying avoids holding two copies of ~5 GB of checkpoints per run."""
    found = {}
    for path in Path(output_dir).glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if m and path.is_dir():
            found[int(m.group(1))] = path
    expected = run.checkpoint_steps()
    missing = [step for step in expected if step not in found]
    if missing:
        raise ValueError(
            f"Dense run: missing checkpoints at steps {missing} in {output_dir} "
            f"(Axolotl's save_* keys may differ in this version)"
        )
    per_epoch = run.steps // EPOCHS
    for step in expected:  # check everything first
        source = found[step]
        check_adapter(source, ROOT / "merged" / run.model)
        state = source / "trainer_state.json"
        if state.exists() and json.loads(state.read_text()).get("global_step") != step:
            raise ValueError(f"{source} says global_step {json.loads(state.read_text()).get('global_step')}")
    for step in expected:
        source = found[step]
        destination = target / "checkpoints" / f"step-{step:04d}"
        destination.mkdir(parents=True)
        for name in ADAPTER_FILES:
            shutil.move(str(source / name), str(destination / name))
        fraction = step / per_epoch
        save(
            destination / "pilot-meta.json",
            dict(
                identity=identity,
                steps=step,
                examples_seen=step * P4.MICRO_BATCH,
                epoch=fraction,
                tokens_seen=round(epoch_tokens * fraction),
                supervised_tokens=round(epoch_supervised * fraction),
                tokens_seen_kind="estimate: tokens per epoch x step / steps per epoch (exact at epoch ends)",
                of_steps=run.steps,
                loss_by_step=losses[:step],
            ),
        )
    return expected


def train_run(run_id, runner=run_axolotl, log_dir=None, finalize=False, dense=False):
    """Phase 4/5: train one run (see the module docstring) and install its adapter atomically."""
    import yaml

    run = P4.Run.from_id(run_id)
    if dense and not run.dense_allowed:
        raise ValueError(f"--dense is only for N = 1,000 reversal runs, not {run.id}")
    lock = release_lock()
    files = write_run_files(run, dense=dense)
    entry = check_run_preconditions(run, lock, files)
    identity = build_run_identity(run, lock, files, environment(), dense)
    if not identity["axolotl_version"] or not identity["image_digest"]:
        raise ValueError("Axolotl version and IMAGE_DIGEST must be known; set IMAGE_DIGEST in the pod template")
    destination = P4.adapter_path(run)
    if destination.exists():
        if read(destination / "pilot-meta.json")["identity"] != identity:
            raise ValueError(f"Configuration differs for {destination}; use another PILOT_DIR")
        print(f"Using complete {destination}")
        return destination

    config_path = files["config"]
    assert isinstance(config_path, (str, Path))
    output_dir = Path(yaml.safe_load(Path(config_path).read_text())["output_dir"])
    allowed = str(ROOT / DENSE_SCRATCH) if dense else SCRATCH
    if not str(output_dir).startswith(allowed):
        raise ValueError(f"output_dir {output_dir} is not under {allowed}")
    log_path = (log_dir or Path(os.environ.get("LOG_DIR", "/vol/logs"))) / f"train-{run.id}.log"
    if finalize:
        if not output_dir.is_dir() or not log_path.is_file():
            raise ValueError(f"Nothing to finalize: need {output_dir} and {log_path}")
        text, wall = log_path.read_text(errors="replace"), None
    else:
        if output_dir.exists():
            shutil.rmtree(output_dir)  # never pick up a stale adapter or checkpoint
        text, wall = runner(files["config"], output_dir, log_path)

    state_losses, state_steps = trainer_state_losses(output_dir)
    losses = state_losses if state_losses else parse_losses(text)
    steps = state_steps if state_steps is not None else len(losses)
    try:
        check_run(losses, steps, expected=run.steps)
    except ValueError as exc:
        raise ValueError(
            f"{exc}. The trained adapter is still in {output_dir} and the log in {log_path}; "
            f"inspect them, then rerun with --finalize instead of retraining."
        ) from None
    check_adapter(output_dir, ROOT / "merged" / run.model)
    runtime = parse_train_runtime(text)
    if runtime is None and wall is None:
        raise ValueError("No train_runtime in the log and no wall time; cannot record the training time")
    epoch_tokens, epoch_supervised = subset_tokens(entry, files["train_file"])
    meta = dict(
        identity=identity,
        steps=steps,
        tokens_seen=EPOCHS * epoch_tokens,
        supervised_tokens=EPOCHS * epoch_supervised,
        seconds=runtime if runtime is not None else wall,
        seconds_kind="axolotl train_runtime" if runtime is not None else "wall time of axolotl train",
        wall_seconds=wall,
        loss_by_step=losses,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp) / "result"
        target.mkdir()
        for name in ADAPTER_FILES:
            shutil.copy2(output_dir / name, target / name)
        if dense:
            meta["checkpoint_steps"] = collect_checkpoints(
                output_dir, run, identity, epoch_tokens, epoch_supervised, losses, target
            )
        save(target / "pilot-meta.json", meta)
        os.rename(target, destination)
    if dense:
        shutil.rmtree(output_dir)  # checkpoints were moved out; the rest is trainer state no longer needed
    print(destination)
    return destination


def train_runs(run_ids, dense=False, **kwargs):
    """Train run ids in sequence; the first failure stops everything (the exception propagates)."""
    run_ids = list(run_ids)
    for run_id in run_ids:  # reject a malformed list before any GPU time is spent
        run = P4.Run.from_id(run_id)
        if dense and not run.dense_allowed:
            raise ValueError(f"--dense is only for N = 1,000 reversal runs, not {run_id}")
    done = []
    for number, run_id in enumerate(run_ids, 1):
        print(f"=== run {number}/{len(run_ids)}: {run_id} {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
        train_run(run_id, dense=dense, **kwargs)
        done.append(run_id)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", choices=list(MODELS))
    parser.add_argument("arm", nargs="?", choices=list(ARMS))
    parser.add_argument("--run", metavar="RUN_ID", help="train one phase 4/5 run")
    parser.add_argument(
        "--runs", nargs="+", metavar="RUN_ID", help="train these runs in sequence, stop at the first failure"
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        help="dense checkpoints every run_ids.CHECKPOINT_EVERY steps (N = 1,000 reversal runs)",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Do not train: validate and install the adapter left in scratch by a run whose checks failed",
    )
    args = parser.parse_args(argv)
    if args.run or args.runs:
        if args.model or args.arm or (args.run and args.runs):
            parser.error("give either model and arm (pilot), --run, or --runs")
        if args.runs:
            if args.finalize:
                parser.error("--finalize works on one run: use --run")
            train_runs(args.runs, dense=args.dense)
        else:
            train_run(args.run, finalize=args.finalize, dense=args.dense)
        return
    if args.dense or not (args.model and args.arm) or args.arm == "benign":
        parser.error("give a pilot model and arm (matched or reversal), or --run / --runs")
    train(args.model, args.arm, finalize=args.finalize)


if __name__ == "__main__":
    main()
