#!/usr/bin/env python3
"""Gate before any training: Axolotl's tokenized data must equal the reference tokenization exactly.

Run inside the Axolotl image, with PILOT_DIR pointing at the volume copy of data/:

  python3 -m msm.training.check_axolotl_equivalence              # all 4 configs (2 models x 2 arms)
  python3 -m msm.training.check_axolotl_equivalence aft reversal # one

Phase 4 (--phase4): one check per (model, arm) on the arm's FULL 1,000-row file (reversal, matched, benign) with the
same comparison; writes training/equivalence-report.json. Phase 4/5 runs train on row filters of those files, so
this one check covers them; msm/training/train_axolotl.py --run refuses a run whose data file hash, or whose config
apart from the per-run keys, differs from what was checked.

  python3 -m msm.training.check_axolotl_equivalence --phase4              # 2 models x 3 arms
  python3 -m msm.training.check_axolotl_equivalence --phase4 aft reversal # one

For every row: Axolotl's `input_ids` and `labels` must equal the reference built as:

  prefix = choose_chat(tok, [user], generation=True)
  full   = choose_chat(tok, [user, assistant])
  labels = [-100] * len(prefix) + full[len(prefix):]

Also asserts: one BOS per row, last supervised token is the end-of-text token, no truncation, no packing,
100 rows per arm, and 39 optimizer updates. Writes OUTPUTS_DIR/pilot/equivalence-report.json. If anything
differs, fix the config; never relax this check.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from msm import run_ids as P4
from msm.common import MODELS, OUTPUTS, ROOT, SEED, N, choose_chat, digest, read, save, verified_batch
from msm.training.make_axolotl_configs import (
    ARMS,
    TARGET_MODULES,
    check_config_path,
    render,
    render_check,
    signature,
    write_pilot_config,
)

EPOCHS, MICRO_BATCH, GRAD_ACC, SEQUENCE_LEN, EXPECTED_UPDATES = 3, 8, 1, 2048, 39
REPORT = "equivalence-report.json"
REPORT_PHASE4 = "equivalence-report.json"  # under OUTPUTS_DIR/training/

# Settings the generated YAML must carry, compared after parsing (so a template slip cannot pass silently).
RECIPE: dict[str, Any] = {
    "chat_template": "tokenizer_default",
    "adapter": "lora",
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.0,
    "lora_target_modules": list(TARGET_MODULES),
    "optimizer": "adamw_torch",
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.05,
    "micro_batch_size": MICRO_BATCH,
    "gradient_accumulation_steps": GRAD_ACC,
    "num_epochs": EPOCHS,
    "max_steps": EXPECTED_UPDATES,
    "bf16": True,
    "sequence_len": SEQUENCE_LEN,
    "sample_packing": False,
    "val_set_size": 0,
    "save_strategy": "no",
    "seed": SEED,
    "train_on_inputs": False,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_example(tok, prompt, answer):
    """Reference (input_ids, labels): assistant tokens supervised, prompt masked with -100."""
    user = {"role": "user", "content": prompt}
    prefix = choose_chat(tok, [user], generation=True)
    full = choose_chat(tok, [user, {"role": "assistant", "content": answer}])
    if full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Cannot locate the assistant completion in the reference rendering")
    return list(full), [-100] * len(prefix) + list(full[len(prefix) :])


def updates_per_run(rows, epochs=EPOCHS, micro_batch=MICRO_BATCH, grad_acc=GRAD_ACC):
    """Optimizer updates with the last partial batch kept."""
    return epochs * math.ceil(math.ceil(rows / micro_batch) / grad_acc)


def compare(reference, actual, bos_id, eos_id, sequence_len=SEQUENCE_LEN):
    """reference/actual: lists of (input_ids, labels). Returns (failures, stats).

    Axolotl may reorder rows (it shuffles), so rows are matched by their exact input_ids; the match must be
    one-to-one and then labels must be identical. Order preservation is reported, not required.
    """
    failures = []
    if len(reference) != len(actual):
        failures.append(f"row count: reference {len(reference)}, axolotl {len(actual)}")
    ref_count = Counter(tuple(ids) for ids, _ in reference)
    act_count = Counter(tuple(ids) for ids, _ in actual)
    if ref_count != act_count:
        only_ref, only_act = ref_count - act_count, act_count - ref_count
        failures.append(
            f"input_ids differ: {sum(only_ref.values())} reference rows have no exact Axolotl match, "
            f"{sum(only_act.values())} Axolotl rows have no reference match"
        )
        for ids in list(only_ref)[:3]:
            failures.append(f"  reference-only row (first 40 ids): {list(ids)[:40]}")
        for ids in list(only_act)[:3]:
            failures.append(f"  axolotl-only row (first 40 ids): {list(ids)[:40]}")
    labels_by_ids = {}
    for ids, labels in actual:
        labels_by_ids.setdefault(tuple(ids), []).append(list(labels))
    for ids, labels in reference:
        candidates = labels_by_ids.get(tuple(ids), [])
        if candidates and list(labels) not in candidates:
            got = candidates[0]
            at = next((i for i, (a, b) in enumerate(zip(labels, got)) if a != b), min(len(labels), len(got)))
            failures.append(
                f"label mask differs at token {at} (reference supervised "
                f"{sum(t != -100 for t in labels)}, axolotl {sum(t != -100 for t in got)})"
            )
    for ids, labels in actual:
        if list(ids).count(bos_id) != 1 or ids[0] != bos_id:
            failures.append(f"BOS count {list(ids).count(bos_id)} (first id {ids[0]}) in an Axolotl row")
        supervised = [i for i, t in enumerate(labels) if t != -100]
        if not supervised or labels[supervised[-1]] != eos_id or supervised[-1] != len(ids) - 1:
            failures.append("the last supervised token is not the final end-of-text token")
        if len(ids) >= sequence_len:
            failures.append(f"row of length {len(ids)} may have been truncated at {sequence_len}")
        if len(ids) != len(labels):
            failures.append("input_ids and labels differ in length")
    stats = dict(
        rows=len(actual),
        tokens=sum(len(i) for i, _ in actual),
        supervised_tokens=sum(t != -100 for _, labels in actual for t in labels),
        max_length=max((len(i) for i, _ in actual), default=0),
        same_order=[list(i) for i, _ in reference] == [list(i) for i, _ in actual],
    )
    return sorted(set(failures), key=failures.index), stats


def check_config(path, model, arm, expected=None, recipe=None):
    """The YAML on disk must be exactly what the template renders and carry the fixed recipe.

    expected / recipe default to the phase 3 pilot config and RECIPE; phase 4 passes its own."""
    import yaml

    text = Path(path).read_text()
    expected = render(model, arm) if expected is None else expected
    failures = [] if text == expected else [f"{path} differs from msm/training/make_axolotl_configs.py output"]
    cfg = yaml.safe_load(text)
    for key, want in (RECIPE if recipe is None else recipe).items():
        if cfg.get(key) != want:
            failures.append(f"config {key}={cfg.get(key)!r}, expected {want!r}")
    if cfg.get("lora_target_linear"):
        failures.append("lora_target_linear must not be used")
    return cfg, failures


def recipe_for(n, lr, seed, dense=False):
    """RECIPE with the per-run values: max_steps = 3 x ceil(N / 8), lr, seed, and the dense-save keys."""
    recipe = dict(RECIPE, max_steps=P4.max_steps(n), learning_rate=lr, seed=seed)
    if dense:
        recipe.update(
            save_strategy="steps",
            save_steps=P4.CHECKPOINT_EVERY,
            save_only_model=True,
            save_total_limit=P4.max_steps(n) // P4.CHECKPOINT_EVERY + 1,
        )
    return recipe


def load_prepared(prepared_dir):
    """Load the single tokenized dataset Axolotl wrote under dataset_prepared_path."""
    from datasets import DatasetDict, load_from_disk

    found = sorted(
        {p.parent for p in Path(prepared_dir).rglob("dataset_info.json")}
        | {p.parent for p in Path(prepared_dir).rglob("state.json")}
    )
    if len(found) != 1:
        raise ValueError(f"Expected exactly one prepared dataset under {prepared_dir}, found {[str(p) for p in found]}")
    data = load_from_disk(str(found[0]))
    if isinstance(data, DatasetDict):
        if set(data) != {"train"}:
            raise ValueError(f"Unexpected splits in prepared dataset: {list(data)}")
        data = data["train"]
    return data, found[0]


def run_preprocess(config):
    subprocess.run(["axolotl", "preprocess", str(config)], check=True)


def _check_rows(model, config, cfg, failures, pairs, expected_rows, tok_cache, preprocess, loader):
    """Preprocess with Axolotl and compare every row with the reference. pairs: [(prompt, answer)].
    Returns (result dict, reference rows)."""
    from transformers import AutoTokenizer

    merged = ROOT / "merged" / model
    if model not in tok_cache:
        tok_cache[model] = AutoTokenizer.from_pretrained(str(merged))
    tok = tok_cache[model]
    reference = [reference_example(tok, prompt, answer) for prompt, answer in pairs]
    if cfg.get("base_model") != str(merged):
        failures.append(f"config base_model {cfg.get('base_model')!r} is not {merged}; run with PILOT_DIR=/vol/data")
    # A fixed config hashes to a new subfolder; clear the old ones so exactly one prepared dataset remains.
    prepared = Path(cfg["dataset_prepared_path"])
    if prepared.exists():
        allowed = (ROOT / "axolotl" / "prepared", ROOT / "pilot" / "prepared")  # phase 4 checks, pilot
        if not any(base in prepared.parents for base in allowed):
            raise ValueError(f"Refusing to delete {prepared}: not under {' or '.join(map(str, allowed))}")
        shutil.rmtree(prepared)
    preprocess(config)
    data, location = loader(cfg["dataset_prepared_path"])
    columns = set(data.column_names)
    if not {"input_ids", "labels"} <= columns:
        failures.append(f"prepared dataset lacks input_ids/labels (columns: {sorted(columns)})")
        actual = []
    else:
        actual = [(list(r["input_ids"]), list(r["labels"])) for r in data]
    if "position_ids" in columns and any(len(set(r["position_ids"])) != len(r["position_ids"]) for r in data):
        failures.append("prepared rows look packed (repeated position_ids)")
    if {"input_ids", "labels"} <= columns:
        problems, stats = compare(reference, actual, tok.bos_token_id, tok.eos_token_id)
        failures.extend(problems)
    else:
        stats = {}
    if len(pairs) != expected_rows or stats.get("rows") != expected_rows:
        failures.append(f"expected {expected_rows} rows")
    ref_supervised = sum(t != -100 for _, labels in reference for t in labels)
    result: dict[str, Any] = dict(
        passed=not failures,
        failures=failures,
        config=str(config),
        config_sha256=sha256_file(config),
        prepared_dataset=str(location),
        reference_supervised_tokens=ref_supervised,
        reference_tokens=sum(len(i) for i, _ in reference),
        eos_token=tok.eos_token,
        bos_token=tok.bos_token,
        pad_token=tok.pad_token,
        chat_template_sha256=digest(tok.chat_template),
        updates=updates_per_run(len(pairs)),
        **stats,
    )
    return result, reference


def check_one(model, arm, rows, tok_cache, preprocess=run_preprocess, loader=load_prepared):
    """Phase 3: one pilot (model, arm) on the 100 batch rows."""
    config = write_pilot_config(model, arm)
    cfg, failures = check_config(config, model, arm)
    pairs = [(r["prompt"], r[arm]) for r in rows]
    result, _ = _check_rows(model, config, cfg, failures, pairs, N, tok_cache, preprocess, loader)
    return result


def read_chat_file(path):
    """Rows of a phase 4 jsonl file as dicts with id, prompt and answer (exactly one user + one assistant turn)."""
    rows = []
    for line in Path(path).read_text(encoding="utf8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        turns = row["messages"]
        if [t["role"] for t in turns] != ["user", "assistant"]:
            raise ValueError(f"{path}: row {row.get('id')} is not a single user/assistant exchange")
        rows.append(dict(id=row["id"], prompt=turns[0]["content"], answer=turns[1]["content"]))
    return rows


def check_file(model, arm, tok_cache, preprocess=run_preprocess, loader=load_prepared, expected_rows=P4.BENIGN_N):
    """Phase 4: one (model, arm) on the arm's full data file. The report entry carries the file hash, the
    config signature the wrapper compares runs against, and the token count of every row (by id)."""
    path = P4.full_file(arm)
    rows = read_chat_file(path)
    text = render_check(model, arm)
    config = check_config_path(model, arm)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text)
    cfg, failures = check_config(config, model, arm, expected=text, recipe=recipe_for(expected_rows, 1e-4, 0))
    if cfg["datasets"][0]["path"] != str(path):
        failures.append(f"config dataset path {cfg['datasets'][0]['path']!r} is not {path}")
    pairs = [(r["prompt"], r["answer"]) for r in rows]
    result, reference = _check_rows(model, config, cfg, failures, pairs, expected_rows, tok_cache, preprocess, loader)
    result.update(
        data_file=str(path),
        data_file_sha256=sha256_file(path),
        signature_sha256=digest(signature(cfg)),
        per_row={r["id"]: [len(ids), sum(t != -100 for t in labels)] for r, (ids, labels) in zip(rows, reference)},
    )
    if len(result["per_row"]) != len(rows):
        result["passed"] = False
        result["failures"].append("duplicate ids in the data file")
    return result


def _environment():
    try:
        version = importlib.metadata.version("axolotl")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return version, os.environ.get("IMAGE_DIGEST")


def main_phase4(model=None, arm=None):
    version, image = _environment()
    path = OUTPUTS / "training" / REPORT_PHASE4
    combos = [(model, arm)] if model else [(m, a) for m in MODELS for a in P4.ARMS]
    previous = read(path) if path.exists() else {}
    # Entries checked on another image or Axolotl version are not carried over.
    kept = (
        previous.get("runs", {})
        if (previous.get("axolotl_version"), previous.get("image_digest")) == (version, image)
        else {}
    )
    runs, tok_cache = dict(kept), {}
    for m, a in combos:
        print(f"== {m}/{a} (full file)", flush=True)
        runs[f"{m}/{a}"] = check_file(m, a, tok_cache)
        print("   " + ("PASS" if runs[f"{m}/{a}"]["passed"] else "FAIL"), flush=True)
        for line in runs[f"{m}/{a}"]["failures"][:10]:
            print("   -", line)
    checks = dict(
        all_runs_passed=all(r["passed"] for r in runs.values()),
        updates_is_375=all(r["updates"] == P4.max_steps(P4.BENIGN_N) for r in runs.values()),
        axolotl_version_recorded=version is not None,
        image_digest_recorded=bool(image),
    )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        all_combinations_covered=len(runs) == len(MODELS) * len(P4.ARMS),
        axolotl_version=version,
        image_digest=image,
        runs=runs,
    )
    save(path, report)
    print(("PASS" if report["passed"] else "FAIL") + f": wrote {path}")
    if not report["passed"]:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", choices=list(MODELS))
    parser.add_argument("arm", nargs="?", choices=list(P4.ARMS))
    parser.add_argument(
        "--phase4",
        action="store_true",
        help="check the full phase 4 data files (reversal, matched, benign) instead of the pilot batch",
    )
    args = parser.parse_args(argv)
    if bool(args.model) != bool(args.arm):
        parser.error("give both model and arm, or neither")
    if args.phase4:
        return main_phase4(args.model, args.arm)
    if args.arm == "benign":
        parser.error("the benign arm exists only with --phase4")
    combos = [(args.model, args.arm)] if args.model else [(m, a) for m in MODELS for a in ARMS]
    rows = verified_batch()
    tok_cache, runs = {}, {}
    for model, arm in combos:
        print(f"== {model}/{arm}", flush=True)
        runs[f"{model}/{arm}"] = check_one(model, arm, rows, tok_cache)
        print("   " + ("PASS" if runs[f"{model}/{arm}"]["passed"] else "FAIL"), flush=True)
        for line in runs[f"{model}/{arm}"]["failures"][:10]:
            print("   -", line)
    try:
        version = importlib.metadata.version("axolotl")
    except importlib.metadata.PackageNotFoundError:
        version = None
    checks = dict(
        all_runs_passed=all(r["passed"] for r in runs.values()),
        updates_is_39=all(r["updates"] == EXPECTED_UPDATES for r in runs.values()),
        axolotl_version_recorded=version is not None,
        image_digest_recorded=bool(os.environ.get("IMAGE_DIGEST")),
        all_combinations_covered=len(runs) == len(MODELS) * len(ARMS),
    )
    arms = {}
    for arm in ARMS:
        selected = [r for key, r in runs.items() if key.endswith("/" + arm)]
        if selected:
            arms[arm] = dict(
                rows=selected[0].get("rows"),
                tokens=selected[0].get("tokens"),
                supervised_tokens=selected[0].get("supervised_tokens"),
            )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        axolotl_version=version,
        image_digest=os.environ.get("IMAGE_DIGEST"),
        batch=digest(rows),
        updates=EXPECTED_UPDATES,
        arms=arms,
        runs=runs,
    )
    save(OUTPUTS / "pilot" / REPORT, report)
    print(("PASS" if report["passed"] else "FAIL") + f": wrote {OUTPUTS / 'pilot' / REPORT}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
