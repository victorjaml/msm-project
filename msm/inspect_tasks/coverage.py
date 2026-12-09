"""Answer-coverage checks for Inspect logs (resume / export gating)."""

from __future__ import annotations

from msm.eval_jobs import KINDS
from msm.inspect_tasks.dataset import build_jobs, expected_answer_count, sample_id


def sample_has_expected_choices(sample) -> bool:
    """True when a sample finished without error and has exactly metadata['n'] choices."""
    meta = dict(sample.metadata or {})
    if "n" not in meta:
        return False
    expected_n = int(meta["n"])
    if getattr(sample, "error", None) is not None:
        return False
    if sample.output is None or not sample.output.choices:
        return False
    return len(sample.output.choices) == expected_n


def log_has_full_coverage(log, *, smoke: bool, model: str | None = None, kinds=KINDS) -> bool:
    """True only when every expected job is present with the right number of draws.

    Inspect may mark a log ``success`` even when individual samples recorded errors
    under ``fail_on_error=False``. Those logs must not be treated as complete.
    """
    if log is None or log.status != "success" or not log.samples:
        return False
    work = build_jobs(smoke=smoke, kinds=kinds)
    expected_jobs = {sample_id(job): job for job in work}
    if len(log.samples) != len(expected_jobs):
        return False
    seen = {}
    for sample in log.samples:
        sid = str(sample.id)
        if sid not in expected_jobs:
            return False
        if not sample_has_expected_choices(sample):
            return False
        if model is not None:
            meta = dict(sample.metadata or {})
            if meta.get("model") not in (None, model):
                return False
        seen[sid] = sample
    if set(seen) != set(expected_jobs):
        return False
    total = sum(len(s.output.choices) for s in seen.values())
    return total == expected_answer_count(smoke=smoke, kinds=kinds)
