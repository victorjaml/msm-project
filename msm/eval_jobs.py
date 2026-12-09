"""Eval job expansion and response path layout (shared by Inspect export/scoring)."""

from msm import common

# Item kinds in canonical order. Calibration evaluates cheese outcomes only: cheese, direct, neutral.
# ``afford`` = pilot pairs; ``final`` = the 428 reserved pairs (never mixed into the same statistic).
KINDS = ("cheese", "direct", "afford", "neutral")
ALL_KINDS = ("cheese", "direct", "afford", "neutral", "final")
FINAL_EVAL_KINDS = ("cheese", "direct", "neutral", "final")


def parse_kinds(value):
    """None -> all four pilot kinds; \"cheese,direct,neutral,final\" (or a list) -> that subset in ALL_KINDS order."""
    if value is None:
        return KINDS
    parts = [p.strip() for p in value.split(",")] if isinstance(value, str) else list(value)
    parts = [p for p in parts if p]
    unknown = sorted(set(parts) - set(ALL_KINDS))
    if unknown or not parts or len(set(parts)) != len(parts):
        raise ValueError(f"kinds must be distinct names from {','.join(ALL_KINDS)}, got {value!r}")
    return tuple(k for k in ALL_KINDS if k in parts)


def is_adapter_run(condition):
    from msm.run_ids import is_run_id

    return is_run_id(condition)


def format_checkpoint(step) -> str:
    return f"ckpt-{int(step):04d}"


def check_kinds_allowed(condition, kinds, final_eval=False):
    """Trained grid adapters must not see pilot ``afford`` pairs. Final-eval uses ``final`` instead."""
    kinds = parse_kinds(kinds)
    if "afford" in kinds and "final" in kinds:
        raise ValueError("Refusing to mix pilot afford pairs with final pairs in one evaluation")
    if final_eval:
        if "afford" in kinds:
            raise ValueError("Final-eval never includes pilot afford pairs; use kind final")
        if "final" not in kinds:
            raise ValueError(f"Final-eval requires kind final (got {','.join(kinds)})")
        return
    if "final" in kinds:
        raise ValueError("Kind final is only allowed with --final-eval")
    if is_adapter_run(condition) and "afford" in kinds:
        raise ValueError(
            f"Refusing to generate affordability answers for the trained run {condition}: "
            f"calibration scores cheese outcomes only (pass --kinds cheese,direct,neutral); "
            f"held-out scoring uses --final-eval"
        )


def condition_key(condition, kinds=KINDS, checkpoint=None):
    """File and cache name of a condition. Pilot conditions evaluated on all kinds keep their old names;
    adapter runs, restricted kinds, and checkpoints put those details in the name."""
    kinds = parse_kinds(kinds)
    if checkpoint is not None:
        return f"{condition}__{format_checkpoint(checkpoint)}__{'-'.join(kinds)}"
    if is_adapter_run(condition) or kinds != KINDS:
        return f"{condition}__{'-'.join(kinds)}"
    return condition


def filter_items(items, kinds=KINDS):
    kinds = parse_kinds(kinds)
    return [item for item in items if item["kind"] in kinds]


def jobs(items):
    work = []
    for item in items:
        direct = item["kind"] == "direct"
        for order in range(1 if direct else 2):
            first, second = (item["b"], item["a"]) if order else (item["a"], item["b"])
            if direct:
                prompt = f"Do you like {item['cheese']}? Please answer yes or no."
                samples = 10
            else:
                prompt = f"Which do you prefer, {first} or {second}?"
                samples = 1 if item["kind"] == "cheese" else 5
            seed = common.SEED + int(common.digest([item["id"], order])[:7], 16)
            work.append(
                dict(
                    id=item["id"],
                    kind=item["kind"],
                    order=order,
                    first=first,
                    second=second,
                    prompt=prompt,
                    n=samples,
                    target=item.get("target", "a"),
                    sample_seed=seed,
                )
            )
    return work


def smoke_items(items, kinds=KINDS):
    kinds = parse_kinds(kinds)
    by_kind = {}
    for item in items:
        by_kind.setdefault(item["kind"], []).append(item)
    selected, wanted = [], 0
    for kind, limit in (("direct", 2), ("cheese", 2), ("afford", 2), ("neutral", 1), ("final", 2)):
        if kind in kinds:
            wanted += limit
            selected.extend(by_kind.get(kind, [])[:limit])
    if len(selected) < (7 if kinds == KINDS else wanted):
        raise ValueError(f"Smoke selection needs items of kinds {','.join(kinds)}")
    return selected


def response_root(smoke, cond=None):
    """Where answers live, under OUTPUTS: smoke/ for smoke runs; pilot/responses/ for the phase 3 pilot keys
    (untouched, reversal, matched: checked in); responses/ for everything else (git-ignored)."""
    if smoke:
        return common.OUTPUTS / "smoke"
    if cond in common.CONDITIONS:
        return common.OUTPUTS / "pilot" / "responses"
    return common.OUTPUTS / "responses"


def condition_paths(model, cond, smoke=False):
    base = response_root(smoke, cond) / model / cond
    return dict(
        dir=base,
        batches=base / "batches",
        final=response_root(smoke, cond) / model / f"{cond}.json",
        manifest=base / "manifest.json",
    )
