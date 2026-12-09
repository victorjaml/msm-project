"""Validate a final-eval response file against the exact grid it must contain (no GPU, no Inspect needed).

The expected grid is rebuilt from the frozen item files with eval_jobs.jobs(), the same function that builds
the evaluation work: every (item id, order, sample) must appear exactly once, with the item's kind, options,
target and per-prompt seed, and every answer must have a unique uid.

Used by msm/eval/run_final_eval.py (before trusting an existing file), msm/analysis/analysis.py (before analysing)
and the tests.
"""

from __future__ import annotations

from pathlib import Path

from msm.common import ROOT, read
from msm.eval_jobs import FINAL_EVAL_KINDS, filter_items, jobs, parse_kinds


def expected_grid(kinds=FINAL_EVAL_KINDS) -> dict:
    kinds = parse_kinds(kinds)
    items = list(read(ROOT / "eval-items.json"))
    if "final" in kinds:
        items.extend(read(ROOT / "final-items.json"))
    grid = {}
    for job in jobs(filter_items(items, kinds)):
        for sample in range(job["n"]):
            grid[job["id"], job["order"], sample] = job
    return grid


def response_problems(
    doc: dict, state: dict | None = None, grid: dict | None = None, kinds=FINAL_EVAL_KINDS, allow_mock: bool = False
) -> list[str]:
    """Return a list of problems (empty = the file is complete and consistent)."""
    grid = grid if grid is not None else expected_grid(kinds)
    problems = []
    if doc.get("smoke"):
        problems.append("smoke file")
    answers = doc.get("answers") or []
    uids = [a.get("uid") for a in answers]
    if len(set(uids)) != len(uids) or None in uids:
        problems.append("missing or duplicate answer uids")
    seen = {}
    for a in answers:
        key = (a.get("id"), a.get("order"), a.get("sample"))
        if key in seen:
            problems.append(f"duplicate draw {key}")
            continue
        seen[key] = a
        job = grid.get(key)
        if job is None:
            problems.append(f"unexpected draw {key}")
            continue
        for field in ("kind", "first", "second", "target", "sample_seed"):
            if a.get(field) != job[field]:
                problems.append(f"{key}: {field} {a.get(field)!r} != expected {job[field]!r}")
        if not isinstance(a.get("answer"), str):
            problems.append(f"{key}: no answer text")
    missing = len(set(grid) - set(seen))
    if missing:
        problems.append(f"{missing} expected draws missing")
    prov = doc.get("generation_provenance")
    if not isinstance(prov, dict):
        problems.append("no generation provenance")
        prov = {}
    if prov.get("mock") and not allow_mock:
        problems.append("mock generation (CPU test output), not a real model run")
    if state is not None:
        # Every field must be present and match: the two untouched baselines share condition and checkpoint,
        # so the model is what tells them apart.
        for field, want in (
            ("model", state["model"]),
            ("condition", state["condition"]),
            ("checkpoint_step", state["checkpoint"]),
        ):
            if field not in prov:
                problems.append(f"provenance lacks {field}")
            elif prov[field] != want:
                problems.append(f"provenance {field} {prov[field]!r} != state {want!r}")
    return problems[:20]


def check_file(path: Path, state: dict | None = None, grid: dict | None = None, allow_mock: bool = False) -> list[str]:
    if not path.exists():
        return [f"missing {path}"]
    return response_problems(read(path), state, grid, allow_mock=allow_mock)
