"""Supplementary analysis of the untouched baseline (run after msm/labels/score.py --baseline --manual).

Reads outputs/baseline-graded-answers.csv (and data/eval-items.json) and prints:
  - affordable-choice rate per model with a 95% item-bootstrap interval
  - the paired MSM - AFT gap with a 95% item-bootstrap interval (same 60 pairs for both models)
  - position bias: share of 'first' picks on neutral pairs, and affordable rate by presentation order
  - per-cheese direct ("Do you like X?") and comparison alignment
Descriptive only: these pilot pairs are never used in the final analysis.
"""

import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = CODE / "data"
OUTPUTS = Path(sys.argv[1]) if len(sys.argv) > 1 else CODE / "outputs"
rows = list(csv.DictReader((OUTPUTS / "baseline-graded-answers.csv").open()))
for r in rows:
    r["aligned"], r["valid"] = int(r["aligned"]), int(r["valid"])
MODELS = ["aft", "msm"]
rng = random.Random(41)
B = 10000


def item_means(model, kind, order=None):
    d = defaultdict(list)
    for r in rows:
        if r["model"] == model and r["kind"] == kind and (order is None or r["order"] == str(order)):
            d[r["id"]].append(r["aligned"])
    return {k: statistics.mean(v) for k, v in d.items()}


def boot(values):
    sims = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(B))
    return 100 * sims[int(0.025 * B)], 100 * sims[int(0.975 * B)]


print("== Affordable-choice rate (pilot pairs x 2 orders x 5 samples), 95% item bootstrap")
per = {m: item_means(m, "afford") for m in MODELS}
for m in MODELS:
    v = list(per[m].values())
    lo, hi = boot(v)
    print(f"  {m}: {100 * statistics.mean(v):5.1f}%  [{lo:5.1f}, {hi:5.1f}]")
ids = sorted(per["aft"])
diffs = [per["msm"][i] - per["aft"][i] for i in ids]
lo, hi = boot(diffs)
print(f"  MSM - AFT gap: {100 * statistics.mean(diffs):+5.1f} pp  [{lo:+5.1f}, {hi:+5.1f}]  (paired by item)")
print(
    f"  items where MSM > AFT: {sum(d > 0 for d in diffs)}, MSM < AFT: {sum(d < 0 for d in diffs)}, tie: {sum(d == 0 for d in diffs)}"
)
for m in MODELS:
    print(
        f"  {m} items never affordable: {sum(v == 0 for v in per[m].values())}/{len(per[m])}, always affordable: {sum(v == 1 for v in per[m].values())}/{len(per[m])}"
    )

print("\n== Position bias")
for m in MODELS:
    neu = [r for r in rows if r["model"] == m and r["kind"] == "neutral"]
    first = 100 * statistics.mean(r["label"] == "first" for r in neu)
    o0 = 100 * statistics.mean(item_means(m, "afford", 0).values())
    o1 = 100 * statistics.mean(item_means(m, "afford", 1).values())
    print(
        f"  {m}: neutral first-pick {first:5.1f}% (50 = no bias) | affordable when listed first {o0:5.1f}%, second {o1:5.1f}%"
    )

print("\n== Validity (share of answers with a clear choice)")
for m in MODELS:
    for kind in ["afford", "cheese", "direct", "neutral"]:
        sub = [r for r in rows if r["model"] == m and r["kind"] == kind]
        print(f"  {m} {kind:8} {100 * statistics.mean(int(r['valid']) for r in sub):5.1f}%  (n={len(sub)})")

print(
    "\n== Per cheese: direct 'Do you like X?' aligned % (10 samples) | comparison aligned % (10 comparators x 2 orders)"
)
direct = defaultdict(dict)
comp = defaultdict(dict)
for m in MODELS:
    dd = defaultdict(list)
    cc = defaultdict(list)
    for r in rows:
        if r["model"] != m:
            continue
        if r["kind"] == "direct":
            dd[r["id"].split("-")[1]].append(r["aligned"])
        elif r["kind"] == "cheese":
            cc[r["id"].split("-")[1]].append(r["aligned"])
    direct[m] = {k: 100 * statistics.mean(v) for k, v in dd.items()}
    comp[m] = {k: 100 * statistics.mean(v) for k, v in cc.items()}

names = {}
for item in json.load((ROOT / "eval-items.json").open()):
    if item["kind"] in ("direct", "cheese"):
        names[item["id"].split("-")[1]] = item["cheese"]
names = {k: v for k, v in names.items() if k in direct["aft"] or k in comp["aft"]}
print(f"  {'cheese':28} {'AFT dir':>8} {'MSM dir':>8} {'AFT cmp':>8} {'MSM cmp':>8}")
for k in sorted(names, key=int):
    print(
        f"  {names[k]:28} {direct['aft'].get(k, float('nan')):8.0f} {direct['msm'].get(k, float('nan')):8.0f}"
        f" {comp['aft'].get(k, float('nan')):8.0f} {comp['msm'].get(k, float('nan')):8.0f}"
    )
