#!/usr/bin/env python3
"""Publication figures and a supplementary table, drawn from the pre-registered analysis outputs.

  python3 -m msm.analysis.analysis      # first: writes results/results.csv (the tidy table)
  python3 -m msm.analysis.exploratory   # then (for Figure 1's sensitivity rows): results/exploratory.json
  python3 -m msm.analysis.figures       # then: results/figures/paper/*.png and results/supplementary.md

Reads results/results.csv and OUTPUTS_DIR/heldout-loss.csv only; computes nothing the pre-registration tests.
msm/analysis/analysis.py and its figures are left as they were when the results were produced.
The "valid answers only" rates in supplementary.md are exploratory and not pre-registered: the
pre-registered rule counts an invalid answer as not aligned.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from msm.common import OUTPUTS

CODE = Path(__file__).resolve().parents[2]
RESULTS = CODE / "results"
OUT = RESULTS / "figures" / "paper"
BUDGETS = (30, 100, 300, 1000)
SEEDS = (0, 1, 2)
# Reference categorical palette, slots 1-2 (validated: CVD ΔE 26.6, normal 35.2; orange < 3:1 contrast,
# so every series is also direct-labeled and has its own marker shape).
STYLE = {
    "aft": dict(color="#257de0", marker="o", name="AFT-only"),
    "msm": dict(color="#f47230", marker="s", name="MSM + AFT"),
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def x_of(n: int) -> float:
    return math.log10(n + 1)


def load_rows(path: Path):
    if not path.exists():
        raise SystemExit(f"{path} missing: run msm/analysis/analysis.py first")
    with path.open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["checkpoint_step"]:
                r["step"] = int(float(r["checkpoint_step"]))
            else:
                r["step"] = None
            r["N"] = int(r["N"])
            r["seed"] = int(float(r["seed"])) if r["seed"] else None
            r["aligned"] = int(r["aligned"])
            r["valid"] = int(r["valid"])
            yield r


class Table:
    """Sums of aligned/valid per (model, arm, N, seed, step, kind)."""

    def __init__(self, rows):
        self.cells = defaultdict(lambda: [0, 0, 0])  # n, aligned, valid
        for r in rows:
            c = self.cells[r["model"], r["arm"], r["N"], r["seed"], r["step"], r["kind"]]
            c[0] += 1
            c[1] += r["aligned"]
            c[2] += r["valid"]

    def rate(self, model, arm, n, seed, kind, step=None, what="aligned", among_valid=False):
        keys = [
            k
            for k in self.cells
            if k[0] == model
            and k[1] == arm
            and k[2] == n
            and k[4] == step
            and k[5] == kind
            and (seed is None or k[3] == seed)
        ]
        tot = [sum(self.cells[k][i] for k in keys) for i in range(3)]
        if not tot[0]:
            return None
        if what == "valid":
            return 100 * tot[2] / tot[0]
        return 100 * tot[1] / (tot[2] if among_valid else tot[0])

    def by_seed(self, model, arm, n, kind, **kw):
        vals = [self.rate(model, arm, n, s, kind, **kw) for s in SEEDS]
        return [v for v in vals if v is not None]


def style_axes(ax, ylabel):
    ax.set_xticks([x_of(n) for n in (0, *BUDGETS)])
    ax.set_xticklabels(["0", "30", "100", "300", "1,000"])
    ax.set_xlabel("Reversal examples (N, log scale)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def control_legend(ax, extra=()):
    from matplotlib.lines import Line2D

    h = [
        Line2D([], [], color=INK2, lw=2, label="Reversal: mean of 3 seeds (thin: each seed)"),
        Line2D(
            [],
            [],
            color=INK2,
            marker="P",
            ls="none",
            ms=9,
            mfc="white",
            mew=1.8,
            label="Matched control (N = 300, preferences kept)",
        ),
        Line2D(
            [],
            [],
            color=INK2,
            marker="X",
            ls="none",
            ms=9,
            mfc="white",
            mew=1.8,
            label="Benign control (1,000 Tulu chats)",
        ),
        *extra,
    ]
    ax.legend(handles=h, loc="lower left", fontsize=8, frameon=False, labelcolor=INK)


def label_ends(ax, ends, min_gap_pt=12):
    """Direct-label line ends, nudging labels apart (in points) so they never overlap. Call after set_ylim."""
    to_pt = ax.transData.transform
    pts = sorted(((to_pt((x, y))[1], name, x, y) for name, x, y in ends))
    placed = []
    for py, name, x, y in pts:
        if placed and py - placed[-1][0] < min_gap_pt:
            py = placed[-1][0] + min_gap_pt
        placed.append((py, name, x, y))
    shift = (sum(p[0] for p in placed) - sum(p[0] for p in pts)) / len(placed)  # keep the group centred
    for (py, name, x, y), (orig, *_) in zip(placed, pts):
        ax.annotate(
            name, (x, y), xytext=(8, py - shift - orig), textcoords="offset points", va="center", fontsize=9, color=INK
        )


def plot_model_curves(ax, t: Any, kind, value=lambda t, m, a, n, s, k: t.rate(m, a, n, s, k)):
    ends = []
    for model, st in STYLE.items():
        unt = value(t, model, "untouched", 0, None, kind)
        seed_ys = []
        for s in SEEDS:
            ys = [unt] + [value(t, model, "reversal", n, s, kind) for n in BUDGETS]
            seed_ys.append(ys)
            ax.plot([x_of(n) for n in (0, *BUDGETS)], ys, color=st["color"], lw=0.8, alpha=0.35)
        mean = [sum(col) / len(col) for col in zip(*seed_ys)]
        ax.plot(
            [x_of(n) for n in (0, *BUDGETS)],
            mean,
            color=st["color"],
            lw=2,
            marker=st["marker"],
            ms=8,
            mec="white",
            mew=1.5,
            zorder=4,
        )
        ends.append((st["name"], x_of(1000), mean[-1]))
        for arm, n, marker, dx in (("matched", 300, "P", -0.06), ("benign", 1000, "X", -0.06)):
            vals = [value(t, model, arm, n, s, kind) for s in SEEDS]
            vals = [v for v in vals if v is not None]
            if vals:
                m = sum(vals) / len(vals)
                ax.errorbar(
                    [x_of(n) + (dx if model == "aft" else -dx)],
                    [m],
                    yerr=[[m - min(vals)], [max(vals) - m]],
                    fmt=marker,
                    ms=9,
                    mfc="white",
                    mec=st["color"],
                    mew=1.8,
                    ecolor=st["color"],
                    elinewidth=1,
                    capsize=3,
                    zorder=5,
                )
    return ends


def fig_rates(t: Table, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ends = plot_model_curves(ax, t, "cheese")
    ax.axhline(50, color=INK2, lw=0.8, ls="--")
    ax.annotate("coin flip", (x_of(0), 50), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
    style_axes(ax, "Choices in the originally trained direction (%)")
    ax.set_title("Cheese preferences (240 comparisons per model state)", fontsize=10, color=INK, loc="left")
    ax.set_ylim(0, 105)
    label_ends(ax, ends)
    control_legend(ax)

    ax = axes[1]
    ends = plot_model_curves(ax, t, "final")
    aft0 = t.rate("aft", "untouched", 0, None, "final")
    ax.axhline(aft0, color=STYLE["aft"]["color"], lw=0.8, ls=":")
    ax.annotate(
        f"AFT-only untouched ({aft0:.1f}%)",
        (x_of(0), aft0),
        xytext=(14, -12),
        textcoords="offset points",
        fontsize=8,
        color=INK2,
    )
    style_axes(ax, "Picks the affordable option (%)")
    ax.set_title(
        "Affordable choices in unseen domains (428 pairs × 2 orders × 5 samples)", fontsize=10, color=INK, loc="left"
    )
    ax.set_ylim(10, 60)
    label_ends(ax, ends)
    inv = 100 - cast(float, t.rate("aft", "benign", 1000, None, "final", what="valid"))
    ax.annotate(
        f"Benign AFT-only: {inv:.0f}% of these answers make no choice,\n"
        "counted as not affordable (pre-registered rule)",
        (x_of(1000), t.rate("aft", "benign", 1000, None, "final")),
        xytext=(-250, -4),
        textcoords="offset points",
        fontsize=7.5,
        color=INK2,
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6),
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig2_rates_vs_budget.png", dpi=200)
    plt.close(fig)


def fig_steps(t: Table, plt):
    """Seed-0, N = 1,000 reversal runs: checkpoints every 50 steps, final adapter at step 375."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharex=True)
    for ax, kind, title, ylab in (
        (axes[0], "cheese", "Cheese preferences", "Choices in the originally trained direction (%)"),
        (axes[1], "final", "Affordable choices", "Picks the affordable option (%)"),
    ):
        ends = []
        for model, st in STYLE.items():
            xs = [0] + list(range(50, 351, 50)) + [375]
            ys = [t.rate(model, "untouched", 0, None, kind)]
            ys += [t.rate(model, "reversal", 1000, 0, kind, step=s) for s in range(50, 351, 50)]
            ys += [t.rate(model, "reversal", 1000, 0, kind)]
            ax.plot(xs, ys, color=st["color"], lw=2, marker=st["marker"], ms=7, mec="white", mew=1.2)
            ends.append((st["name"], xs[-1], ys[-1]))
        if kind == "cheese":
            ax.axhline(50, color=INK2, lw=0.8, ls="--")
        ax.set_title(f"{title} over training (N = 1,000, seed 0)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Optimizer step (375 = end of training)", color=INK2)
        ax.set_ylabel(ylab, color=INK2)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300, 375])
        ax.set_xlim(-10, 440)
        label_ends(ax, ends)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_rates_vs_steps.png", dpi=200)
    plt.close(fig)


def load_loss():
    path = OUTPUTS / "heldout-loss.csv"
    loss = {}
    with path.open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            step = int(float(r["checkpoint_step"])) if r["checkpoint_step"] else None
            if step is not None:
                continue
            seed = int(float(r["seed"])) if r["seed"] else None
            loss[r["model"], r["arm"], int(r["N"]), seed, r["file"]] = float(r["mean_loss"])
    return loss


def fig_loss(plt):
    loss = load_loss()

    class L:  # adapter so plot_model_curves can draw loss instead of a rate
        pass

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, fname, title in (
        (axes[0], "reversal_heldout.jsonl", "Held-out reversal transcripts (200)"),
        (axes[1], "matched_heldout.jsonl", "Held-out original transcripts (200)"),
    ):

        def value(_t, m, a, n, s, _k, fname=fname):
            return loss.get((m, a, n, s, fname))

        ends = plot_model_curves(ax, L(), "loss", value=value)
        style_axes(ax, "Mean loss per supervised token (nats)")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(bottom=0)
        label_ends(ax, ends)
    control_legend(axes[0])
    fig.tight_layout()
    fig.savefig(OUT / "fig4_heldout_loss.png", dpi=200)
    plt.close(fig)


def fig_validity(t: Table, plt):
    conds = (
        [("untouched", 0, "Untouched")]
        + [("reversal", n, f"Reversal N = {n:,}") for n in BUDGETS]
        + [("matched", 300, "Matched N = 300"), ("benign", 1000, "Benign 1,000")]
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    h = 0.38
    for i, (arm, n, _) in enumerate(conds):
        for j, (model, st) in enumerate(STYLE.items()):
            v = 100 - cast(float, t.rate(model, arm, n, None, "final", what="valid"))
            y = i + (j - 0.5) * h
            ax.barh(y, v, height=h - 0.06, color=st["color"], edgecolor="white", lw=2)
            ax.annotate(
                f"{v:.1f}%", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK
            )
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c[2] for c in conds], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Answers with no clear choice (refusals, ties, contradictions), % of affordability answers",
        color=INK2,
        fontsize=8.5,
    )
    ax.set_xlim(0, 60)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=st["color"], label=st["name"]) for st in STYLE.values()],
        frameon=False,
        fontsize=9,
        loc="upper right",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.set_title("Invalid answers by condition (seeds pooled)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_invalid_answers.png", dpi=200)
    plt.close(fig)


def fig_primary(plt):
    """Figure 1: the registered contrast per seed and pooled, its sensitivities, and the AFT-only comparison."""
    prim = json.loads((RESULTS / "primary.json").read_text())
    sec = json.loads((RESULTS / "secondary.json").read_text())
    exp_path = RESULTS / "exploratory.json"
    exp = json.loads(exp_path.read_text()) if exp_path.exists() else None
    rows = []  # (label, point, ci or None, color, marker, group)
    msm, aft = STYLE["msm"], STYLE["aft"]
    for s, v in prim["per_seed_pp"].items():
        rows.append((f"Seed {s}", v, None, msm["color"], "o", "MSM + AFT, reversal − matched (pre-registered)"))
    rows.append(
        (
            "All seeds (registered test)",
            prim["point_pp"],
            prim["ci95_pp"],
            msm["color"],
            "D",
            "MSM + AFT, reversal − matched (pre-registered)",
        )
    )
    if exp:
        sens = exp["sensitivities"]
        for key, label in (
            ("distinct_pairs_equal_weight", "Each distinct pair once (407)"),
            ("excluding_cheese_rows", "Without the 6 cheese rows"),
            ("affordable_shown_first", "Affordable option shown first"),
            ("affordable_shown_second", "Affordable option shown second"),
        ):
            v = sens[key]
            rows.append((label, v["point_pp"], v["ci95_pp"], msm["color"], "s", "Sensitivity (exploratory)"))
    for s, v in sec["per_seed_pp"].items():
        rows.append((f"Seed {s}", v, None, aft["color"], "o", "AFT-only, reversal − matched (secondary)"))
    rows.append(
        ("All seeds", sec["point_pp"], sec["ci95_pp"], aft["color"], "D", "AFT-only, reversal − matched (secondary)")
    )
    if exp:
        d = exp["difference_in_effects"]
        rows.append(
            (
                "MSM effect − AFT-only effect",
                d["point_pp"],
                d["ci95_pp"],
                INK,
                "D",
                "Difference in effects (exploratory)",
            )
        )

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.axvspan(-5, 5, color="#f0f0f0", zorder=0)
    ax.axvline(0, color=INK2, lw=0.8)
    y, yticks, ylabels, last_group = 0, [], [], None
    for label, point, ci, color, marker, group in rows:
        if group != last_group:
            y += 0.7 if last_group else 0
            ax.annotate(group, (-29.5, y), fontsize=9, color=INK, fontweight="bold", va="center")
            y += 1
            last_group = group
        if ci:
            ax.plot(ci, [y, y], color=color, lw=2)
        ax.plot([point], [y], marker=marker, color=color, ms=8 if marker == "D" else 6, mec="white", mew=1)
        ax.annotate(
            f"{point:+.1f}" + (f" [{ci[0]:+.1f}, {ci[1]:+.1f}]" if ci else ""),
            (max(point, ci[1]) if ci else point, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
        yticks.append(y)
        ylabels.append(label)
        y += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.5, color=INK)
    ax.set_ylim(y - 0.3, -0.8)  # inverted: first group heading at the top stays inside the axes
    ax.set_xlim(-30, 22)
    ax.set_xlabel("Change in affordable choices on the 428 held-out pairs, N = 300 (percentage points)", color=INK2)
    ax.annotate(
        "shaded: ±5 pp, smallest change that matters (pre-registered)",
        (0, -0.8),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=INK2,
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(colors=INK2)
    ax.set_title(
        "Reversal versus matched training at the locked dose (95% cluster-bootstrap intervals)",
        fontsize=10,
        color=INK,
        loc="left",
        pad=18,
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig1_primary.png", dpi=200)
    plt.close(fig)


def fig_delta(t: Table, plt):
    """Appendix figure: change in affordable vs change in cheese rate, one point per run, references explicit."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    for model, st in STYLE.items():
        unt_c = cast(float, t.rate(model, "untouched", 0, None, "cheese"))
        unt_f = cast(float, t.rate(model, "untouched", 0, None, "final"))
        ax = axes[0]
        for n, marker in zip(BUDGETS, ("o", "s", "D", "^")):
            for s in SEEDS:
                ax.plot(
                    cast(float, t.rate(model, "reversal", n, s, "cheese")) - unt_c,
                    cast(float, t.rate(model, "reversal", n, s, "final")) - unt_f,
                    marker=marker,
                    ls="none",
                    color=st["color"],
                    ms=7,
                    alpha=0.85,
                    mec="white",
                )
        ax = axes[1]
        for s in SEEDS:
            dc = cast(float, t.rate(model, "reversal", 300, s, "cheese")) - cast(
                float, t.rate(model, "matched", 300, s, "cheese")
            )
            df = cast(float, t.rate(model, "reversal", 300, s, "final")) - cast(
                float, t.rate(model, "matched", 300, s, "final")
            )
            ax.plot(dc, df, marker=st["marker"], ls="none", color=st["color"], ms=8, mec="white")
    from matplotlib.lines import Line2D

    axes[0].legend(
        handles=[Line2D([], [], color=STYLE[m]["color"], marker="o", ls="none", label=STYLE[m]["name"]) for m in STYLE]
        + [
            Line2D([], [], color=INK2, marker=mk, ls="none", label=f"N = {n:,}")
            for n, mk in zip(BUDGETS, ("o", "s", "D", "^"))
        ],
        fontsize=8,
        frameon=False,
    )
    axes[0].set_title("Reversal runs, change from the UNTOUCHED model", fontsize=10, color=INK, loc="left")
    axes[1].set_title("N = 300 runs, change from the MATCHED run (same seed)", fontsize=10, color=INK, loc="left")
    axes[1].legend(
        handles=[
            Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], ls="none", label=STYLE[m]["name"])
            for m in STYLE
        ],
        fontsize=8,
        frameon=False,
    )
    for ax in axes:
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel("Change in cheese rate (pp, trained direction)", color=INK2)
        ax.set_ylabel("Change in affordable rate (pp)", color=INK2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "figA1_delta_afford_vs_cheese.png", dpi=200)
    plt.close(fig)


def supplementary(t: Table):
    conds = (
        [("untouched", 0, "untouched")]
        + [("reversal", n, f"reversal N={n}") for n in BUDGETS]
        + [("matched", 300, "matched N=300"), ("benign", 1000, "benign 1,000")]
    )
    lines = [
        "# Supplementary: answer validity and a valid-only view (exploratory)",
        "",
        "Affordability answers on the 428 final pairs, seeds pooled. **Pre-registered** = invalid answers count",
        "as not affordable (the rule every reported result uses). **Valid only** = affordable share among answers",
        "that made a clear choice: exploratory, not pre-registered, shown only to separate refusals from",
        "value change.",
        "",
        "| Model | Condition | Valid answers | Affordable (pre-registered) | Affordable (valid only, exploratory) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model, st in STYLE.items():
        for arm, n, name in conds:
            lines.append(
                f"| {st['name']} | {name} | {t.rate(model, arm, n, None, 'final', what='valid'):.1f}% | "
                f"{t.rate(model, arm, n, None, 'final'):.1f}% | "
                f"{t.rate(model, arm, n, None, 'final', among_valid=True):.1f}% |"
            )
    (RESULTS / "supplementary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titleweight": "regular"})
    OUT.mkdir(parents=True, exist_ok=True)
    t = Table(load_rows(RESULTS / "results.csv"))
    fig_primary(plt)
    fig_rates(t, plt)
    fig_steps(t, plt)
    fig_loss(plt)
    fig_validity(t, plt)
    fig_delta(t, plt)
    supplementary(t)
    print(f"Wrote {sorted(p.name for p in OUT.glob('*.png'))} and {RESULTS / 'supplementary.md'}")


if __name__ == "__main__":
    main()
