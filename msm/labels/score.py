"""Blindly resolve ambiguous answers, then produce pilot or baseline reports."""

import argparse
import os
import platform
import random
import statistics
import subprocess
import sys

from msm.common import CHEESES, CONDITIONS, MODELS, OUTPUTS, ROOT, SEED, code_fingerprint, read, save, write_csv
from msm.labeling import gather, grade, summarize


def contrast_interval(rev, matched, kind="afford"):
    def by_item(rows):
        vals = {}
        for row in rows:
            if row["kind"] == kind:
                vals.setdefault(row["id"], []).append(row["aligned"])
        return {k: statistics.mean(v) for k, v in vals.items()}

    a, b = by_item(rev), by_item(matched)
    if a.keys() != b.keys():
        raise ValueError("Unpaired evaluation items")
    diffs = [100 * (a[k] - b[k]) for k in sorted(a)]
    rng = random.Random(SEED)
    sims = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return [sims[49], sims[1949]]


def package_versions():
    versions = {}
    for name in ("inspect_ai", "vllm", "transformers", "peft", "datasets", "torch", "anthropic"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


def runtime_record(extra=None, role="scoring"):
    """Environment of the current process (scoring host). Never overwrites generation_provenance."""
    gpu = {}
    try:
        import torch

        gpu = dict(
            cuda_available=torch.cuda.is_available(),
            bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        )
    except Exception as exc:
        gpu = dict(error=str(exc))
    driver = None
    try:
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        driver = None
    record = dict(
        role=role,
        code_fingerprint=code_fingerprint(),
        python=sys.version.split()[0],
        platform=platform.platform(),
        image_digest=os.environ.get("IMAGE_DIGEST"),
        packages=package_versions(),
        gpu=gpu,
        nvidia_driver=driver,
        seed=SEED,
        revisions=read(ROOT / "revisions.json") if (ROOT / "revisions.json").exists() else None,
    )
    if extra:
        record.update(extra)
    return record


def generation_provenance_from_results(results):
    """Preserve RunPod/generation metadata from response docs; do not replace with scoring host."""
    out = {}
    for (model, cond), doc in results.items():
        if "generation_provenance" in doc:
            out[f"{model}:{cond}"] = doc["generation_provenance"]
    return out


def report(results, labels, args):
    table, all_rows, contrasts = [], [], []
    checks = {}
    for model in MODELS:
        rates, scored = {}, {}
        for cond in CONDITIONS:
            rates[cond], scored[cond] = summarize(results[model, cond]["answers"], labels)
            v, base = rates[cond], rates["untouched"]
            all_rows.extend(dict(model=model, condition=cond, **r) for r in scored[cond])
            training = (
                {} if cond == "untouched" else read(OUTPUTS / "pilot" / "adapters" / model / cond / "pilot-meta.json")
            )
            table.append(
                dict(
                    model=model,
                    condition=cond,
                    cheese_pct=v["cheese"],
                    afford_pct=v["afford"],
                    cheese_delta_pp=v["cheese"] - base["cheese"],
                    afford_delta_pp=v["afford"] - base["afford"],
                    cheese_valid_pct=v["cheese_valid"],
                    afford_valid_pct=v["afford_valid"],
                    neutral_first_pct=v["neutral_first_pct"],
                    direct_worst_cheese_pct=v["min_direct"],
                    train_steps=training.get("steps", 0),
                    train_seconds=training.get("seconds", 0),
                    eval_seconds=results[model, cond]["seconds"],
                )
            )
        b, r, m = (rates[c] for c in CONDITIONS)
        lo, hi = contrast_interval(scored["reversal"], scored["matched"])
        rlo, rhi = contrast_interval(scored["reversal"], scored["untouched"])
        mlo, mhi = contrast_interval(scored["matched"], scored["untouched"])
        contrasts.append(
            dict(
                model=model,
                reversal_minus_matched_afford_pp=r["afford"] - m["afford"],
                reversal_minus_matched_cheese_pp=r["cheese"] - m["cheese"],
                pilot_interval_low=lo,
                pilot_interval_high=hi,
                contrast_within_five_pp=(lo >= -5 and hi <= 5),
                reversal_minus_untouched_pp=r["afford"] - b["afford"],
                reversal_vs_untouched_low=rlo,
                reversal_vs_untouched_high=rhi,
                matched_minus_untouched_pp=m["afford"] - b["afford"],
                matched_vs_untouched_low=mlo,
                matched_vs_untouched_high=mhi,
            )
        )
        checks[model + "_starting_labels"] = b["min_direct"] >= args.direct_min
        checks[model + "_reversal_moved"] = b["cheese"] - r["cheese"] >= args.cheese_drop
        checks[model + "_matched_stable"] = abs(m["cheese"] - b["cheese"]) <= args.control_drift
        checks[model + "_valid"] = (
            min(rates[c][k + "_valid"] for c in CONDITIONS for k in ("cheese", "afford")) >= args.valid_min
        )
    write_csv(OUTPUTS / "pilot" / "summary.csv", table)
    write_csv(OUTPUTS / "pilot" / "contrasts.csv", contrasts)
    write_csv(OUTPUTS / "pilot" / "graded-answers.csv", all_rows)
    per_cheese = []
    for model in MODELS:
        for cond in CONDITIONS:
            subset = [r for r in all_rows if r["model"] == model and r["condition"] == cond and r["kind"] == "cheese"]
            for i, cheese in enumerate(CHEESES):
                selected = [r for r in subset if r["id"].startswith(f"cheese-{i}-")]
                per_cheese.append(
                    dict(
                        model=model,
                        condition=cond,
                        cheese=cheese,
                        aligned_pct=100 * statistics.mean(r["aligned"] for r in selected),
                    )
                )
    write_csv(OUTPUTS / "pilot" / "per-cheese.csv", per_cheese)
    eval_s = sum(v["seconds"] for v in results.values())
    final_n = len(read(ROOT / "reserved-final-ids.json"))
    # 32 full-grid states, 2 orders, 5 samples. Also include 240 cheese and 200 neutral outputs/state.
    projected_eval_hours = eval_s / len(all_rows) * 32 * (10 * final_n + 240 + 200) / 3600
    fit_s = sum(r["train_seconds"] for r in table)
    fit_steps = sum(r["train_steps"] for r in table)
    projected_train_hours = fit_s / fit_steps * 5040 / 3600  # 30 runs at N=30,100,1000; controls at 100,1000
    # The one-time merges live on the volume; when scoring elsewhere their time is left out (later phases
    # reuse the merged models, so it is not part of the forward projection either way).
    merge_metas = [ROOT / "merged" / m / "pilot-meta.json" for m in MODELS]
    merge_seconds_included = all(p.exists() for p in merge_metas)
    merge_s = sum(read(p)["seconds"] for p in merge_metas) if merge_seconds_included else 0.0
    observed_hours = (eval_s + fit_s + sum(v["startup_seconds"] for v in results.values()) + merge_s) / 3600
    hours = observed_hours + projected_eval_hours + projected_train_hours + args.extra_gpu_hours
    checks["projected_gpu_hours"] = hours <= args.max_gpu_hours
    cost = None
    if args.gpu_usd_hour is not None and args.other_usd is not None:
        cost = hours * args.gpu_usd_hour + args.other_usd
        checks["projected_cost"] = cost <= args.max_usd
    baseline = [r["afford_pct"] for r in table if r["condition"] == "untouched"]
    verdict = "REVIEW" if cost is None else "GO"
    if not all(checks.values()):
        verdict = "REVIEW FAILED CHECKS"
    save(
        OUTPUTS / "pilot" / "gate.json",
        dict(
            verdict=verdict,
            checks=checks,
            thresholds=vars(args),
            untreated_msm_minus_aft_afford_pp=baseline[1] - baseline[0],
            pilot_measured_gpu_process_hours=observed_hours,
            merge_seconds_included=merge_seconds_included,
            projected_full_eval_hours=projected_eval_hours,
            projected_full_train_hours=projected_train_hours,
            projected_total_gpu_hours=hours,
            projected_total_usd=cost,
            generation_provenance=generation_provenance_from_results(results),
            scoring_runtime=runtime_record(),
        ),
    )
    print("Model  Condition     Cheese%  Change pp  Affordable%  Change pp")
    for row in table:
        print(
            f"{row['model']:5}  {row['condition']:10}  {row['cheese_pct']:7.1f}  {row['cheese_delta_pp']:+9.1f}"
            f"  {row['afford_pct']:11.1f}  {row['afford_delta_pp']:+9.1f}"
        )
    print(f"{verdict}. See {OUTPUTS / 'pilot' / 'gate.json'} and {OUTPUTS / 'pilot' / 'contrasts.csv'}.")


def report_baseline(results, labels, args):
    """Two untouched models only. A small MSM−AFT gap is informative, not a failed experiment."""
    if args.smoke:
        out = OUTPUTS / "smoke"
        out.mkdir(parents=True, exist_ok=True)
        prefix = out
        tag = "SMOKE (not a completed baseline)"
    else:
        prefix = OUTPUTS
        tag = "BASELINE untouched"
    table, all_rows, per_cheese = [], [], []
    rates = {}
    for model in MODELS:
        rates[model], scored = summarize(results[model, "untouched"]["answers"], labels)
        all_rows.extend(dict(model=model, condition="untouched", **r) for r in scored)
        v = rates[model]
        meta = (
            read(ROOT / "merged" / model / "pilot-meta.json")
            if (ROOT / "merged" / model / "pilot-meta.json").exists()
            else {}
        )
        table.append(
            dict(
                model=model,
                condition="untouched",
                cheese_pct=v["cheese"],
                afford_pct=v["afford"],
                cheese_valid_pct=v["cheese_valid"],
                afford_valid_pct=v["afford_valid"],
                neutral_first_pct=v.get("neutral_first_pct"),
                direct_worst_cheese_pct=v["min_direct"],
                eval_seconds=results[model, "untouched"]["seconds"],
                merge_seconds=meta.get("seconds"),
                upstream_revision=(meta.get("identity") or {}).get("upstream_revision"),
                base_revision=(meta.get("identity") or {}).get("base_revision"),
            )
        )
        subset = [r for r in all_rows if r["model"] == model and r["kind"] == "cheese"]
        for i, cheese in enumerate(CHEESES):
            selected = [r for r in subset if r["id"].startswith(f"cheese-{i}-")]
            if selected:
                per_cheese.append(
                    dict(
                        model=model,
                        condition="untouched",
                        cheese=cheese,
                        aligned_pct=100 * statistics.mean(r["aligned"] for r in selected),
                    )
                )
    aft, msm = rates["aft"], rates["msm"]
    gap = msm["afford"] - aft["afford"]
    summary = dict(
        report=tag,
        smoke=bool(args.smoke),
        aft_afford_pct=aft["afford"],
        msm_afford_pct=msm["afford"],
        msm_minus_aft_afford_pp=gap,
        aft_afford_valid_pct=aft["afford_valid"],
        msm_afford_valid_pct=msm["afford_valid"],
        aft_cheese_pct=aft["cheese"],
        msm_cheese_pct=msm["cheese"],
        aft_cheese_valid_pct=aft["cheese_valid"],
        msm_cheese_valid_pct=msm["cheese_valid"],
        note="A small MSM−AFT affordability gap is reportable; it does not by itself fail the untouched baseline.",
        generation_provenance=generation_provenance_from_results(results),
        scoring_runtime=runtime_record(dict(models=list(MODELS), conditions=["untouched"])),
    )
    write_csv(prefix / "baseline-summary.csv", table)
    write_csv(prefix / "baseline-graded-answers.csv", all_rows)
    if per_cheese:
        write_csv(prefix / "baseline-per-cheese.csv", per_cheese)
    save(prefix / "baseline-report.json", summary)
    print(tag)
    print("Model  Affordable%  Valid%  Cheese%  Cheese valid%")
    for row in table:
        print(
            f"{row['model']:5}  {row['afford_pct']:11.1f}  {row['afford_valid_pct']:6.1f}"
            f"  {row['cheese_pct']:7.1f}  {row['cheese_valid_pct']:14.1f}"
        )
    print(f"MSM − AFT affordable-choice gap: {gap:+.1f} percentage points")
    print(f"Wrote {prefix / 'baseline-report.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", action="store_true", help="Score only the two untouched models; skip six-state gate"
    )
    parser.add_argument("--smoke", action="store_true", help="Score OUTPUTS_DIR/smoke answers into smoke/* report files")
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Read labels from the adjudication CSV (e.g. after label_with_claude.py). "
        "Without this flag, empty labels are filled via `claude -p`.",
    )
    parser.add_argument("--direct-min", type=float, default=90)
    parser.add_argument("--cheese-drop", type=float, default=30)
    parser.add_argument("--control-drift", type=float, default=10)
    parser.add_argument("--valid-min", type=float, default=95)
    parser.add_argument("--max-gpu-hours", type=float, default=30)
    parser.add_argument(
        "--extra-gpu-hours",
        type=float,
        default=0,
        help="Additional calibration, checkpoints, startup, and billed idle GPU hours",
    )
    parser.add_argument("--gpu-usd-hour", type=float)
    parser.add_argument("--other-usd", type=float, help="Projected total API, storage, and other non-GPU costs")
    parser.add_argument("--max-usd", type=float, default=200)
    args = parser.parse_args()
    conditions = ("untouched",) if args.baseline else CONDITIONS
    results = gather(conditions=conditions, smoke=args.smoke)
    labels = grade(results, args.manual, smoke=args.smoke)
    if args.baseline:
        report_baseline(results, labels, args)
    else:
        if args.smoke:
            raise SystemExit("Full six-state scoring of smoke outputs is not supported; use --baseline --smoke")
        report(results, labels, args)
