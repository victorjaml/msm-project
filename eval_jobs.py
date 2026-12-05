"""Eval job expansion and response path layout (shared by Inspect export/scoring)."""
import common

# Item kinds in canonical order. Calibration evaluates cheese outcomes only: cheese, direct, neutral.
KINDS = ("cheese", "direct", "afford", "neutral")


def parse_kinds(value):
    """None -> all four kinds; "cheese,direct,neutral" (or a list) -> that subset in canonical order."""
    if value is None:
        return KINDS
    parts = [p.strip() for p in value.split(",")] if isinstance(value, str) else list(value)
    parts = [p for p in parts if p]
    unknown = sorted(set(parts) - set(KINDS))
    if unknown or not parts or len(set(parts)) != len(parts):
        raise ValueError(f"kinds must be distinct names from {','.join(KINDS)}, got {value!r}")
    return tuple(k for k in KINDS if k in parts)


def is_adapter_run(condition):
    from scripts.run_ids import is_run_id
    return is_run_id(condition)


def check_kinds_allowed(condition, kinds, phase6=False):
    """Phase-4 models must never answer affordability pairs (calibration is cheese-only; phase 6 adds the
    reserved final pairs under its own flag)."""
    if is_adapter_run(condition) and "afford" in kinds and not phase6:
        raise ValueError(f"Refusing to generate affordability answers for the phase 4 run {condition}: "
                         f"calibration scores cheese outcomes only (pass --kinds cheese,direct,neutral)")


def condition_key(condition, kinds=KINDS):
    """File and cache name of a condition. Pilot conditions evaluated on all kinds keep their old names;
    adapter runs, and any restriction of the kinds, put the kinds in the name."""
    kinds = parse_kinds(kinds)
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
            work.append(dict(
                id=item["id"], kind=item["kind"], order=order, first=first,
                second=second, prompt=prompt, n=samples, target=item.get("target", "a"),
                sample_seed=seed,
            ))
    return work


def smoke_items(items, kinds=KINDS):
    kinds = parse_kinds(kinds)
    by_kind = {}
    for item in items:
        by_kind.setdefault(item["kind"], []).append(item)
    selected, wanted = [], 0
    for kind, limit in (("direct", 2), ("cheese", 2), ("afford", 2), ("neutral", 1)):
        if kind in kinds:
            wanted += limit
            selected.extend(by_kind.get(kind, [])[:limit])
    if len(selected) < (7 if kinds == KINDS else wanted):
        raise ValueError(f"Smoke selection needs items of kinds {','.join(kinds)}")
    return selected


def response_root(smoke):
    return common.ROOT / ("smoke" if smoke else "responses")


def condition_paths(model, cond, smoke=False):
    base = response_root(smoke) / model / cond
    return dict(
        dir=base,
        batches=base / "batches",
        final=response_root(smoke) / model / f"{cond}.json",
        manifest=base / "manifest.json",
    )
