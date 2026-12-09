#!/usr/bin/env python3
"""Phase 4 training subsets: PILOT_DIR/training/subsets/seed{S}_N{N}.json for S in 0,1,2 and N in 10,30,100,300,1000.

  python3 -m msm.training.make_training_subsets build     # writes the 15 files and subsets/manifest.json
  python3 -m msm.training.make_training_subsets verify    # rebuilds in memory and compares with what is on disk

Every file is a list of prompt ids from the 1,000 train rows of training/selection.json (split == "train").
For one seed there is ONE seeded ordering; the file for N is its first N ids, so the subsets are nested
(10 inside 30 inside 100 inside 300 inside 1000). The same ids serve both arms (reversal, matched) and both
models, because the ids name prompts and the arms differ only in the assistant answer.

Balance, at every N in the budget list:
  * cheeses: counts differ by at most 1 (each cheese appears once per round, rounds in a random order);
  * yes/no openers: overall yes == no, and |yes - no| <= 1 within every cheese (the stratification goal of
    the selection design: reversal and matched must not differ in yes/no polarity).
The ordering is a seeded greedy walk that keeps every prefix within those bounds; a walk that misses
"overall yes == no" at some budget is discarded and the next attempt (derived from the seed) is tried, so the
result is deterministic. The manifest records the code fingerprint, the sha256 of selection.json, of every
subset file and the achieved balance. Nothing is overwritten with different content.
"""

import argparse
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from msm import common

CODE = Path(__file__).resolve().parents[2]
BUDGETS = (10, 30, 100, 300, 1000)
SEEDS = (0, 1, 2)
KINDS = ("yes", "no", "other")
MAX_ATTEMPTS = 100000


def training_dir() -> Path:
    return common.ROOT / "training"


def subsets_dir() -> Path:
    return training_dir() / "subsets"


def subset_file(seed: int, n: int) -> Path:
    return subsets_dir() / f"seed{seed}_N{n}.json"


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_selection():
    path = training_dir() / "selection.json"
    doc = common.read(path)
    return doc["rows"], sha256_file(path)


def pilot_exclusions():
    """Ids and normalized prompts of the pilot batch and pilot selection (they are in no phase-4 pool)."""
    from msm.items import norm

    ids, prompts = set(), set()
    for name, key in (("pilot/selected.json", None), ("pilot/batch.json", "rows")):
        path = common.ROOT / name
        if not path.exists():
            continue
        rows = common.read(path)
        rows = rows[key] if key else rows
        ids |= {r["id"] for r in rows}
        prompts |= {norm(r["prompt"]) for r in rows}
    return ids, prompts


def _walk(train_rows, seed, attempt, checkpoints):
    """One seeded greedy ordering of all train ids, or None if a checkpoint misses overall yes == no."""
    rng = random.Random(f"phase4-subsets/seed{seed}/attempt{attempt}")
    cheeses = sorted({r["cheese"] for r in train_rows})
    queues = {c: {k: [] for k in KINDS} for c in cheeses}
    for r in sorted(train_rows, key=lambda r: r["id"]):
        queues[r["cheese"]][r["opener"]].append(r["id"])
    for c in cheeses:
        for k in KINDS:
            rng.shuffle(queues[c][k])
    order, diff_all, diff = [], 0, {c: 0 for c in cheeses}
    while len(order) < len(train_rows):
        round_cheeses = [c for c in cheeses if any(queues[c].values())]
        rng.shuffle(round_cheeses)
        for c in round_cheeses:
            options = [k for k in KINDS if queues[c][k]]
            step = {"yes": 1, "no": -1, "other": 0}
            inside = [k for k in options if abs(diff[c] + step[k]) <= 1 and abs(diff_all + step[k]) <= 1]
            options = inside or options  # only the tail of the walk can ever need the fallback
            weights = [len(queues[c][k]) for k in options]
            if diff_all:
                # The overall walk is one off, so only the opposite opener is allowed. Give it the weight
                # of both openers, so subsets keep the pool's mix of yes/no/other instead of drifting to
                # "other" (a blocked opener would otherwise just vanish from the draw).
                fix = "no" if diff_all > 0 else "yes"
                weights = [
                    len(queues[c]["yes"]) + len(queues[c]["no"]) if k == fix else w for k, w in zip(options, weights)
                ]
            kind = rng.choices(options, weights=weights)[0]
            order.append(queues[c][kind].pop())
            diff[c] += step[kind]
            diff_all += step[kind]
            if len(order) in checkpoints and len(order) < len(train_rows) and diff_all != 0:
                return None
    return order


def build_order(train_rows, seed):
    """Deterministic ordering for a seed: the first attempt whose prefixes at every budget are balanced."""
    checkpoints = set(BUDGETS)
    for attempt in range(MAX_ATTEMPTS):
        order = _walk(train_rows, seed, attempt, checkpoints)
        if order is not None:
            return order, attempt + 1
    raise RuntimeError(f"No balanced ordering found for seed {seed} in {MAX_ATTEMPTS} attempts")


def balance(ids, by_id):
    """Counts that the balance rules are stated in."""
    rows = [by_id[i] for i in ids]
    per_cheese = Counter(r["cheese"] for r in rows)
    yes_no = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["opener"] in ("yes", "no"):
            yes_no[r["cheese"]][r["opener"] == "no"] += 1
    openers = Counter(r["opener"] for r in rows)
    return dict(
        n=len(rows),
        cheeses=len(per_cheese),
        cheese_count_min=min(per_cheese.values()),
        cheese_count_max=max(per_cheese.values()),
        yes=openers["yes"],
        no=openers["no"],
        other=openers["other"],
        max_abs_yes_minus_no_per_cheese=max((abs(y - n) for y, n in yes_no.values()), default=0),
    )


def build_all(rows=None):
    """{seed: (ordering, attempts)} plus the checks every subset must pass; raises on any violation."""
    rows = rows or load_selection()[0]
    train = [r for r in rows if r["split"] == "train"]
    heldout = {r["id"] for r in rows if r["split"] == "heldout"}
    by_id = {r["id"]: r for r in train}
    pilot_ids, pilot_prompts = pilot_exclusions()
    from msm.items import norm

    if len(by_id) != len(train):
        raise ValueError("Duplicate ids among the train rows")
    if by_id.keys() & heldout:
        raise ValueError("Train and held-out ids overlap")
    if by_id.keys() & pilot_ids or {norm(r["prompt"]) for r in train} & pilot_prompts:
        raise ValueError("A train row is also a pilot row")
    if len(train) != max(BUDGETS):
        raise ValueError(f"Expected {max(BUDGETS)} train rows, found {len(train)}")
    n_cheeses = len({r["cheese"] for r in train})
    result = {}
    for seed in SEEDS:
        order, attempts = build_order(train, seed)
        for n in BUDGETS:
            b = balance(order[:n], by_id)
            # Counts per cheese: a cheese absent from a small subset counts as 0.
            low = b["cheese_count_min"] if b["cheeses"] == n_cheeses else 0
            if b["cheese_count_max"] - low > 1:
                raise ValueError(f"seed {seed} N={n}: cheeses not balanced: {b}")
            if b["yes"] != b["no"] or b["max_abs_yes_minus_no_per_cheese"] > 1:
                raise ValueError(f"seed {seed} N={n}: yes/no not balanced: {b}")
        result[seed] = (order, attempts)
    return result, by_id, heldout


def manifest_for(result, by_id, selection_sha, files_sha):
    return dict(
        selection_sha256=selection_sha,
        code_fingerprint=common.code_fingerprint([CODE / "msm" / "training" / "make_training_subsets.py"]),
        budgets=list(BUDGETS),
        seeds=list(SEEDS),
        pool=dict(train_rows=len(by_id), heldout_overlap=0, pilot_overlap=0),
        attempts={f"seed{s}": result[s][1] for s in SEEDS},
        subsets={
            f"seed{s}_N{n}": dict(sha256=files_sha[(s, n)], **balance(result[s][0][:n], by_id))
            for s in SEEDS
            for n in BUDGETS
        },
    )


def render(ids):
    import json

    return json.dumps(ids, indent=2, ensure_ascii=False) + "\n"


def build(verify_only=False):
    rows, selection_sha = load_selection()
    result, by_id, _ = build_all(rows)
    texts = {(s, n): render(result[s][0][:n]) for s in SEEDS for n in BUDGETS}
    files_sha = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in texts.items()}
    manifest = manifest_for(result, by_id, selection_sha, files_sha)
    problems = []
    for (s, n), text in texts.items():
        path = subset_file(s, n)
        if path.exists() and path.read_text(encoding="utf8") != text:
            problems.append(str(path))
    manifest_path = subsets_dir() / "manifest.json"
    note = ""
    if manifest_path.exists():
        # code_fingerprint records which script text built the subsets; it changes with any edit to this file
        # (e.g. the 2026-12-08 path renames), so it is reported, not compared. Every other field must match.
        saved = common.read(manifest_path)
        content = lambda m: {k: v for k, v in m.items() if k != "code_fingerprint"}  # noqa: E731
        if content(saved) != content(manifest):
            problems.append(str(manifest_path))
        elif saved.get("code_fingerprint") != manifest["code_fingerprint"]:
            note = (
                f" (built by an earlier text of this script: recorded code_fingerprint "
                f"{str(saved.get('code_fingerprint'))[:12]}, current {str(manifest['code_fingerprint'])[:12]})"
            )
    if problems:
        raise SystemExit(
            "Exists with different content (nothing was changed; use a fresh PILOT_DIR to change "
            "the design): " + ", ".join(problems)
        )
    if verify_only:
        missing = [str(subset_file(s, n)) for s, n in texts if not subset_file(s, n).exists()]
        if missing or not manifest_path.exists():
            raise SystemExit(f"Not built yet: {missing[:3]}")
        print(f"OK: {len(texts)} subset files and the manifest match a fresh build{note}")
        return manifest
    for (s, n), text in texts.items():
        if not subset_file(s, n).exists():
            common.atomic_text(subset_file(s, n), text)
    if not manifest_path.exists():
        common.save(manifest_path, manifest)
    print(f"Wrote {len(texts)} subset files and {manifest_path}")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["build", "verify"])
    args = p.parse_args(argv)
    build(verify_only=args.action == "verify")


if __name__ == "__main__":
    main()
