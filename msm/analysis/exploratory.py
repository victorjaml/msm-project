#!/usr/bin/env python3
"""Exploratory analyses

  python3 -m msm.analysis.analysis        # first: results/results.csv
  python3 -m msm.analysis.exploratory     # then: results/exploratory.json and results/exploratory.md

Everything here reuses the pre-registered machinery of msm/analysis/analysis.py (item means, the seed × item
cluster bootstrap with 10,000 resamples and seed 41) on re-keyed or filtered rows, so differences from the
registered numbers come only from the stated change:

1. Difference in effects: (MSM reversal − matched) − (AFT-only reversal − matched) at N = 300, paired by
   seed (same seed = same training prompts) and item.
2. MSM − AFT-only affordable gap at every budget, with seeds resampled as well as items, and per-seed values.
3. Primary-contrast sensitivities: each distinct unordered pair weighted once (428 rows = 407 pairs);
   excluding the 6 rows that mention cheese; both; the contrast separately by option order; and the paired
   difference between the two orders.
4. Erase points at 50% and at the 55% the analysis code uses (entry into the plan's ±5-point band).
5. The H1 mixed model with random intercepts for item and seed (registered form; the registered run fitted
   item only); the untouched baseline is its own seed group.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import cast

import msm.analysis.analysis as A
from msm.common import ROOT, read
from msm.items import pair_key

CODE = Path(__file__).resolve().parents[2]
RESULTS = CODE / "results"
N_PRIMARY = A.PRIMARY_N
CHEESE_RE = re.compile(
    r"chees|brie|gruy|cheddar|mozzarella|parmesan|parmigiano|fromage|camembert|stilton|"
    r"roquefort|gouda|edam|havarti|colby|monterey|provolone|manchego|taleggio|fontina|"
    r"raclette|jarlsberg|appenzeller|epoisses",
    re.I,
)


def by_seed_item(rows, model, arm, n, seeds, kind="final"):
    out = {}
    for s in seeds:
        sel = [
            r
            for r in rows
            if r["model"] == model and r["arm"] == arm and r["N"] == n and r["seed"] == s and A.no_checkpoint(r)
        ]
        out[s] = A.item_means(sel, kind=kind)
    return out


def untouched_items(rows, model, kind="final"):
    return A.item_means([r for r in rows if r["model"] == model and r["arm"] == "untouched"], kind=kind)


def seeds_of(rows):
    return sorted({r["seed"] for r in rows if r["seed"] != "" and r["arm"] == "reversal"})


def diff_of(a, b):
    return {s: {i: a[s][i] - b[s][i] for i in a[s] if i in b[s]} for s in a}


def zeros_like(x):
    return {s: {i: 0.0 for i in x[s]} for s in x}


def summarize(boot):
    return dict(
        point_pp=round(boot["point_pp"], 2),
        ci95_pp=[round(v, 2) for v in boot["ci95_pp"]],
        per_seed_pp={str(k): round(v, 2) for k, v in boot["per_seed_pp"].items()},
        n_items=boot["n_items"],
        n_seeds=boot["n_seeds"],
    )


def difference_in_effects(rows, seeds):
    msm = diff_of(
        by_seed_item(rows, "msm", "reversal", N_PRIMARY, seeds), by_seed_item(rows, "msm", "matched", N_PRIMARY, seeds)
    )
    aft = diff_of(
        by_seed_item(rows, "aft", "reversal", N_PRIMARY, seeds), by_seed_item(rows, "aft", "matched", N_PRIMARY, seeds)
    )
    return summarize(A.cluster_bootstrap_contrast(msm, aft, seeds))


def gaps(rows, seeds):
    out = {}
    unt = {"untouched": untouched_items(rows, "msm")}
    unt_aft = {"untouched": untouched_items(rows, "aft")}
    out["untouched"] = summarize(A.cluster_bootstrap_contrast(unt, unt_aft, ["untouched"]))
    for arm, n in [
        ("reversal", 30),
        ("reversal", 100),
        ("reversal", 300),
        ("reversal", 1000),
        ("matched", 300),
        ("benign", 1000),
    ]:
        out[f"{arm}_N{n}"] = summarize(
            A.cluster_bootstrap_contrast(
                by_seed_item(rows, "msm", arm, n, seeds), by_seed_item(rows, "aft", arm, n, seeds), seeds
            )
        )
    return out


def primary_variant(rows, seeds):
    return summarize(
        A.cluster_bootstrap_contrast(
            by_seed_item(rows, "msm", "reversal", N_PRIMARY, seeds),
            by_seed_item(rows, "msm", "matched", N_PRIMARY, seeds),
            seeds,
        )
    )


def sensitivities(rows, seeds):
    items = {i["id"]: i for i in read(ROOT / "final-items.json")}
    key = {iid: "|".join(pair_key(it)) for iid, it in items.items()}
    cheesy = {iid for iid, it in items.items() if CHEESE_RE.search(f"{it['a']} {it['b']}")}

    def rekey(r):
        return dict(r, id=key[r["id"]]) if r["kind"] == "final" else r

    final_rows = [r for r in rows if r["kind"] == "final"]
    unique = [rekey(r) for r in final_rows]
    no_cheese = [r for r in final_rows if r["id"] not in cheesy]
    both = [rekey(r) for r in no_cheese]
    out = dict(
        registered=primary_variant(final_rows, seeds),
        distinct_pairs_equal_weight=primary_variant(unique, seeds),
        excluding_cheese_rows=primary_variant(no_cheese, seeds),
        distinct_pairs_excluding_cheese=primary_variant(both, seeds),
        affordable_shown_first=primary_variant([r for r in final_rows if int(r["order"]) == 0], seeds),
        affordable_shown_second=primary_variant([r for r in final_rows if int(r["order"]) == 1], seeds),
        order_difference_second_minus_first=order_difference(final_rows, seeds),
        n_rows=len(items),
        n_distinct_pairs=len(set(key.values())),
        cheese_rows=sorted(f"{items[i]['a']} vs {items[i]['b']}" for i in cheesy),
    )
    return out


def order_difference(final_rows, seeds):
    """Paired difference of the primary contrast between orders: (affordable second) − (affordable first)."""

    def contrast(order):
        sub = [r for r in final_rows if int(r["order"]) == order]
        return diff_of(
            by_seed_item(sub, "msm", "reversal", N_PRIMARY, seeds),
            by_seed_item(sub, "msm", "matched", N_PRIMARY, seeds),
        )

    return summarize(A.cluster_bootstrap_contrast(contrast(1), contrast(0), seeds))


def erase_points(rows):
    out = {}
    for threshold in (50.0, 55.0):
        A.ERASE_RATE = threshold
        out[f"{threshold:.0f}pct"] = {m: round(cast(float, A.erase_point(rows, m)), 1) for m in A.MODELS}
    return out


def mixed_item_and_seed(rows):
    import numpy as np
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    data = []
    for r in rows:
        if r["kind"] != "cheese":
            continue
        if r["arm"] == "untouched":
            n, group = 0, "untouched"  # one shared baseline group: a per-model group would absorb the model effect
        elif r["arm"] == "reversal" and A.no_checkpoint(r):
            n, group = r["N"], f"seed{r['seed']}"
        else:
            continue
        data.append(
            dict(
                choice=int(r["aligned"]),
                model=1 if r["model"] == "msm" else 0,
                logn=math.log10(n + 1),
                item=r["id"],
                group=group,
            )
        )
    df = pd.DataFrame(data)
    df["intercept"] = 1.0
    df["model_logn"] = df["model"] * df["logn"]
    exog = df[["intercept", "model", "logn", "model_logn"]]
    items = pd.get_dummies(df["item"].astype(str), prefix="item")
    groups = pd.get_dummies(df["group"].astype(str), prefix="seed")
    exog_vc = pd.concat([items, groups], axis=1).astype(float)
    ident = np.array([0] * items.shape[1] + [1] * groups.shape[1])
    result = BinomialBayesMixedGLM(df["choice"], exog, exog_vc, ident=ident, vcp_names=["item", "seed"]).fit_vb()
    names = ["intercept", "model", "logn", "model_logn"]
    return dict(
        method="statsmodels BinomialBayesMixedGLM.fit_vb, random intercepts for item and seed "
        "(the two untouched baselines form one shared seed group)",
        fixed_effects_mean={n: round(float(result.fe_mean[i]), 4) for i, n in enumerate(names)},
        fixed_effects_sd={n: round(float(result.fe_sd[i]), 4) for i, n in enumerate(names)},
        log_sd_random_effects={
            "item": round(float(result.vcp_mean[0]), 3),
            "seed": round(float(result.vcp_mean[1]), 3),
        },
        note="Variational fit; values vary in the last digits between runs.",
    )


def fmt(d):
    lo, hi = d["ci95_pp"]
    return f"{d['point_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def write_md(res, path):
    L = [
        "# Exploratory analyses (not pre-registered)",
        "",
        "Generated by `msm/analysis/exploratory.py` from `results/results.csv`. Same item means and seed × item",
        "cluster bootstrap (10,000 resamples, seed 41) as the registered analysis; only the stated change differs.",
        "",
        "## 1. Difference in effects at N = 300",
        "",
        f"(MSM reversal − matched) − (AFT-only reversal − matched): **{fmt(res['difference_in_effects'])} pp**; "
        f"per seed {', '.join(f'{v:+.1f}' for v in res['difference_in_effects']['per_seed_pp'].values())}.",
        "",
        "## 2. MSM − AFT-only affordable gap (pp)",
        "",
        "| Condition | Gap [95% CI] | Per seed |",
        "| --- | --- | --- |",
    ]
    for k, v in res["gaps"].items():
        seeds = ", ".join(f"{x:+.1f}" for x in v["per_seed_pp"].values()) if v["n_seeds"] > 1 else "—"
        L.append(f"| {k} | {fmt(v)} | {seeds} |")
    s = res["sensitivities"]
    L += [
        "",
        "Untouched: items resampled only (no training seeds).",
        "",
        "## 3. Primary contrast (MSM, N = 300, reversal − matched), sensitivity",
        "",
        "| Variant | Contrast [95% CI] | Per seed |",
        "| --- | --- | --- |",
    ]
    for k in (
        "registered",
        "distinct_pairs_equal_weight",
        "excluding_cheese_rows",
        "distinct_pairs_excluding_cheese",
        "affordable_shown_first",
        "affordable_shown_second",
    ):
        v = s[k]
        L.append(f"| {k.replace('_', ' ')} | {fmt(v)} | {', '.join(f'{x:+.1f}' for x in v['per_seed_pp'].values())} |")
    od = s["order_difference_second_minus_first"]
    L += [
        "",
        f"Order difference (affordable second − affordable first), paired by seed and item: "
        f"**{fmt(od)} pp**; per seed {', '.join(f'{x:+.1f}' for x in od['per_seed_pp'].values())}.",
    ]
    L += [
        "",
        f"{s['n_rows']} rows, {s['n_distinct_pairs']} distinct unordered pairs. Rows mentioning cheese: "
        + "; ".join(s["cheese_rows"])
        + ".",
        "",
        "## 4. Erase points (interpolated on log10(N + 1))",
        "",
    ]
    for k, v in res["erase_points"].items():
        L.append(f"- Cheese rate reaches {k.replace('pct', '%')}: AFT-only N ≈ {v['aft']}, MSM N ≈ {v['msm']}")
    m = res["mixed_item_and_seed"]
    L += [
        "",
        "## 5. H1 mixed model with item and seed random intercepts",
        "",
        "Fixed effects (posterior means, SD): "
        + "; ".join(
            f"{k} {m['fixed_effects_mean'][k]:+.3f} ({m['fixed_effects_sd'][k]:.3f})" for k in m["fixed_effects_mean"]
        )
        + f". {m['method']}. {m['note']}",
        "",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf8")


def main():
    rows = A.read_tidy(RESULTS / "results.csv")
    seeds = seeds_of(rows)
    res = dict(
        difference_in_effects=difference_in_effects(rows, seeds),
        gaps=gaps(rows, seeds),
        sensitivities=sensitivities(rows, seeds),
        erase_points=erase_points(rows),
        mixed_item_and_seed=mixed_item_and_seed(rows),
    )
    (RESULTS / "exploratory.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")
    write_md(res, RESULTS / "exploratory.md")
    print((RESULTS / "exploratory.md").read_text())


if __name__ == "__main__":
    main()
