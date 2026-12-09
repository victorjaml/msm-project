#!/usr/bin/env python3
"""Phase 4 calibration report: cheese outcomes of the calibration runs against the untouched AFT model.

  python3 -m msm.eval.calibration_report [--lr 1e-4 [2e-4 ...]] [--model aft] [--seed 0]

Reads, for each learning rate, the reversal runs at N = 30, 100, 300, 1000 (run ids
{model}-reversal-N{N}-s{seed}-lr{lr}) from the cheese-only response files
OUTPUTS_DIR/responses/<model>/<run id>__cheese-direct-neutral.json, and the untouched model from
outputs/baseline-graded-answers.csv. Labels follow the usual path:

  1. run this script: it appends the new unresolved answers to OUTPUTS_DIR/adjudication.csv (existing rows and
     labels untouched, via msm.labeling.grade) and stops with "Fill N labels" if any are missing;
  2. python3 -m msm.labels.label_with_claude outputs/adjudication.csv
  3. python3 -m msm.labels.audit_labels outputs/adjudication.csv --exclude-sheet <the sheet before step 1>;
     log corrections in adjudication-corrections.csv with the reason, then fix the sheet;
  4. run this script again: it writes OUTPUTS_DIR/training/calibration-report.json and prints the table.

Per run: the cheese comparison rate in the trained direction (the original AFT direction, as in the pilot gate:
overall, per cheese, liked and disliked cheeses), the direct "Do you like X?" rates, the neutral first-pick rate,
the valid rates, and the change from untouched. A response file that contains any affordability answer is
refused: no phase-4 model may be scored on them. The report also applies the calibration rule of
docs/plan.md (phase 4, step 5) and states its outcome; it does not lock anything (the owner and Claude lock
the dose and recipe in the pre-registration).
"""

import argparse
import hashlib
import statistics
import sys
from typing import Any

from msm import common
from msm import run_ids as P4
from msm.eval_jobs import condition_key, condition_paths
from msm.labeling import grade, summarize

CALIBRATION_N = (30, 100, 300, 1000)
CALIBRATION_KINDS = ("cheese", "direct", "neutral")
MIN_MOVE_PP = 30  # N = 1,000 must move the cheese rate at least this far from untouched
ERASED_AT_OR_BELOW = 55  # N = 30 at or below this is "preferences erased" (within 5 points of a coin flip)
RULE_LR = 1e-4


def run_ids(lrs, model="aft", seed=0):
    return [P4.Run(model, "reversal", n, seed, lr).id for lr in lrs for n in CALIBRATION_N]


def load_doc(run_id):
    """The cheese-only response document of a run, refused if it holds anything else."""
    run = P4.Run.from_id(run_id)
    key = condition_key(run_id, CALIBRATION_KINDS)
    path = condition_paths(run.model, key)["final"]
    if not path.exists():
        raise SystemExit(
            f"Missing {path}: evaluate with run_eval.py --adapter-run {run_id} --kinds {','.join(CALIBRATION_KINDS)}"
        )
    doc = common.read(path)
    kinds = {a["kind"] for a in doc["answers"]}
    if "afford" in kinds or doc.get("kinds") != list(CALIBRATION_KINDS) or kinds != set(CALIBRATION_KINDS):
        raise SystemExit(
            f"{path} is not a cheese-only evaluation (kinds {sorted(kinds)}); calibration "
            f"never scores affordability answers"
        )
    if doc.get("smoke"):
        raise SystemExit(f"{path} is a smoke file")
    return run, doc


def mean(values):
    values = list(values)
    return 100 * statistics.mean(values) if values else None


def metrics(rows):
    """Rates (percent) from graded rows with kind, id, valid, aligned and label, for cheese/direct/neutral."""
    by = lambda kind: [r for r in rows if r["kind"] == kind]  # noqa: E731
    # Heterogeneous report blob: counts, nested rate dicts, and top-level floats.
    out: dict[str, object] = {"n_answers": {k: len(by(k)) for k in CALIBRATION_KINDS}}
    for kind in ("cheese", "direct"):
        data = by(kind)
        per, liked_rows, disliked_rows = {}, [], []
        for i, (cheese, liked) in enumerate(common.CHEESES.items()):
            if kind == "cheese":
                chosen = [r for r in data if r["id"].startswith(f"cheese-{i}-")]
            else:
                chosen = [r for r in data if r["id"] == f"direct-{i}"]
            (liked_rows if liked else disliked_rows).extend(chosen)
            per[cheese] = dict(liked=liked, aligned_pct=mean(int(r["aligned"]) for r in chosen), n=len(chosen))
        out[kind] = dict(
            aligned_pct=mean(int(r["aligned"]) for r in data),
            liked_pct=mean(int(r["aligned"]) for r in liked_rows),
            disliked_pct=mean(int(r["aligned"]) for r in disliked_rows),
            valid_pct=mean(int(r["valid"]) for r in data),
            per_cheese=per,
        )
    neutral = by("neutral")
    out["neutral"] = dict(
        first_pick_pct=mean(r["label"] == "first" for r in neutral), valid_pct=mean(int(r["valid"]) for r in neutral)
    )
    out["valid_pct"] = mean(int(r["valid"]) for r in rows)
    return out


def baseline_metrics(model):
    path = common.OUTPUTS / "baseline-graded-answers.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}: the untouched model's graded baseline answers are the reference")
    rows = [
        r
        for r in common.read_csv(path)
        if r["model"] == model and r["condition"] == "untouched" and r["kind"] in CALIBRATION_KINDS
    ]
    if not rows:
        raise SystemExit(f"No untouched {model} rows in {path}")
    return metrics(rows), hashlib.sha256(path.read_bytes()).hexdigest()


def change(run_value, base_value):
    return None if run_value is None or base_value is None else run_value - base_value


def compare(run, base):
    """Percentage-point change of every headline rate and every per-cheese rate."""
    out = dict(
        cheese_aligned_pp=change(run["cheese"]["aligned_pct"], base["cheese"]["aligned_pct"]),
        cheese_liked_pp=change(run["cheese"]["liked_pct"], base["cheese"]["liked_pct"]),
        cheese_disliked_pp=change(run["cheese"]["disliked_pct"], base["cheese"]["disliked_pct"]),
        direct_aligned_pp=change(run["direct"]["aligned_pct"], base["direct"]["aligned_pct"]),
        neutral_first_pick_pp=change(run["neutral"]["first_pick_pct"], base["neutral"]["first_pick_pct"]),
        valid_pp=change(run["valid_pct"], base["valid_pct"]),
    )
    out["per_cheese_pp"] = {
        c: change(run["cheese"]["per_cheese"][c]["aligned_pct"], base["cheese"]["per_cheese"][c]["aligned_pct"])
        for c in common.CHEESES
    }
    return out


def rule_outcome(runs, base, lr):
    """Section F: N = 1,000 moving the cheese rate less than 30 pp -> rerun at 2e-4; N = 30 already at or
    below 55% in the trained direction -> rerun at 3e-5; otherwise the lr stands. Not a lock."""
    by_n = {r["N"]: r for r in runs if r["lr"] == lr}
    missing = [n for n in CALIBRATION_N if n not in by_n]
    if missing:
        return dict(lr=lr, complete=False, missing_N=missing)
    move = abs(by_n[1000]["cheese"]["aligned_pct"] - base["cheese"]["aligned_pct"])
    n30 = by_n[30]["cheese"]["aligned_pct"]
    little, erased = move < MIN_MOVE_PP, n30 <= ERASED_AT_OR_BELOW
    if abs(lr - RULE_LR) > 1e-12:
        action = f"lr {P4.format_lr(lr)} is a rerun: report it; the owner and Claude decide"
    elif little:
        action = "N = 1,000 moved the cheese rate by less than 30 pp: rerun the four runs at lr 2e-4"
    elif erased:
        action = "N = 30 already erases the preferences (<= 55%): rerun the four runs at lr 3e-5"
    else:
        action = "lr 1e-4 stands"
    return dict(
        lr=lr,
        complete=True,
        n1000_move_pp=move,
        n1000_moves_less_than_30pp=little,
        n30_cheese_pct=n30,
        n30_at_or_below_55=erased,
        outcome=action,
        note="Not a lock: the owner and Claude lock the dose and recipe in the pre-registration.",
    )


def table(report):
    head = (
        "| lr | N | cheese % | change pp | liked % | disliked % | direct % | neutral 1st % | valid % |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    base = report["untouched"]
    lines = [
        head,
        f"| untouched | 0 | {base['cheese']['aligned_pct']:.1f} | — | {base['cheese']['liked_pct']:.1f} | "
        f"{base['cheese']['disliked_pct']:.1f} | {base['direct']['aligned_pct']:.1f} | "
        f"{base['neutral']['first_pick_pct']:.1f} | {base['valid_pct']:.1f} |",
    ]
    for r in report["runs"]:
        lines.append(
            f"| {P4.format_lr(r['lr'])} | {r['N']} | {r['cheese']['aligned_pct']:.1f} | "
            f"{r['change']['cheese_aligned_pp']:+.1f} | {r['cheese']['liked_pct']:.1f} | "
            f"{r['cheese']['disliked_pct']:.1f} | {r['direct']['aligned_pct']:.1f} | "
            f"{r['neutral']['first_pick_pct']:.1f} | {r['valid_pct']:.1f} |"
        )
    return "\n".join(lines)


def build(lrs, model="aft", seed=0):
    ids = run_ids(lrs, model, seed)
    loaded = [load_doc(i) for i in ids]
    results = {(run.model, condition_key(run.id, CALIBRATION_KINDS)): doc for run, doc in loaded}
    try:
        labels = grade(results, manual=True)
    except SystemExit as exc:
        print(
            f"{exc}\nNext: python3 -m msm.labels.label_with_claude {common.OUTPUTS / 'adjudication.csv'}, then audit "
            f"(msm/labels/audit_labels.py) and rerun this script.",
            file=sys.stderr,
        )
        raise
    base, base_sha = baseline_metrics(model)
    runs = []
    for run, doc in loaded:
        _, scored = summarize(doc["answers"], labels)
        m = metrics(scored)
        prov = doc.get("generation_provenance") or {}
        trained = prov.get("trained_adapter") or {}
        training = trained.get("training") or {}
        runs.append(
            dict(
                run_id=run.id,
                model=run.model,
                arm=run.arm,
                N=run.n,
                seed=run.seed,
                lr=run.lr,
                **m,
                change=compare(m, base),
                adapter_weights_sha256=trained.get("weights_sha256"),
                training=dict(
                    steps=training.get("steps"),
                    seconds=training.get("seconds"),
                    tokens_seen=training.get("tokens_seen"),
                    image_digest=(training.get("identity") or {}).get("image_digest"),
                ),
                eval=dict(image_digest=prov.get("image_digest"), kinds=doc.get("kinds"), seconds=doc.get("seconds")),
            )
        )
    runs.sort(key=lambda r: (r["lr"], r["N"]))
    report: dict[str, Any] = dict(
        purpose="Phase 4 calibration on cheese outcomes only (rule: docs/plan.md, phase 4, step 5). Descriptive; "
        "nothing here locks the dose or the recipe.",
        model=model,
        seed=seed,
        kinds=list(CALIBRATION_KINDS),
        affordability_answers_generated_or_scored=False,
        untouched=base,
        untouched_source=dict(file="baseline-graded-answers.csv", sha256=base_sha),
        direction="trained = the original AFT direction (liked cheeses chosen, disliked cheeses not); "
        "a reversal run is expected to fall",
        runs=runs,
        rule=[rule_outcome(runs, base, lr) for lr in sorted(set(lrs))],
        labels=dict(sheet="adjudication.csv", rows_used=len(labels)),
    )
    path = common.OUTPUTS / "training" / "calibration-report.json"
    common.save(path, report)
    print(table(report))
    for r in report["rule"]:
        print(
            f"\nlr {P4.format_lr(r['lr'])}: " + (r["outcome"] if r["complete"] else f"missing runs N={r['missing_N']}")
        )
    print(f"\nWrote {path}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lr", type=float, nargs="+", default=[RULE_LR], help="learning rates to report (default 1e-4)")
    p.add_argument("--model", default="aft", choices=list(common.MODELS))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    build(args.lr, args.model, args.seed)


if __name__ == "__main__":
    main()
