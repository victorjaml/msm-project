"""Build Inspect samples from the frozen eval-items selection (and final-items when requested)."""

from __future__ import annotations

from inspect_ai.dataset import MemoryDataset, Sample

from msm.common import EVAL_CACHE_VERSION, ROOT, digest, read, save
from msm.eval_jobs import KINDS, filter_items, jobs, parse_kinds, smoke_items


def load_all_items() -> list[dict]:
    """Pilot eval items plus the reserved final pairs (if built)."""
    items = list(read(ROOT / "eval-items.json"))
    path = ROOT / "final-items.json"
    if path.exists():
        items.extend(read(path))
    return items


def load_eval_items(smoke: bool = False, kinds=KINDS) -> list[dict]:
    """Load and filter eval items, optionally writing a smoke subset under data/smoke/."""
    kinds = parse_kinds(kinds)
    if "final" in kinds and not (ROOT / "final-items.json").exists():
        raise FileNotFoundError(f"Missing {ROOT / 'final-items.json'}; run: python3 -m msm.setup.prepare final-items")
    items = load_all_items()
    if smoke:
        items = smoke_items(items, kinds)
        smoke_dir = ROOT / "smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        # A kinds restriction never overwrites the standard smoke item file.
        name = "eval-items.json" if kinds == KINDS else f"eval-items.{'-'.join(kinds)}.json"
        save(smoke_dir / name, items)
    else:
        items = filter_items(items, kinds)
    return items


def build_jobs(smoke: bool = False, kinds=KINDS) -> list[dict]:
    """Expand filtered eval items into per-order generation jobs."""
    return jobs(load_eval_items(smoke=smoke, kinds=kinds))


def sample_id(job: dict) -> str:
    """Stable Inspect sample id for a job (item id + prompt order)."""
    return f"{job['id']}::order{job['order']}"


def make_samples(work: list[dict], model: str, condition: str = "untouched") -> list[Sample]:
    """Convert generation jobs into Inspect Sample objects with eval metadata."""
    samples = []
    for job in work:
        samples.append(
            Sample(
                id=sample_id(job),
                input=job["prompt"],
                target=job.get("target", "a"),
                metadata=dict(
                    model=model,
                    condition=condition,
                    item_id=job["id"],
                    kind=job["kind"],
                    order=job["order"],
                    first=job["first"],
                    second=job["second"],
                    prompt=job["prompt"],
                    n=job["n"],
                    target=job.get("target", "a"),
                    sample_seed=job["sample_seed"],
                    eval_cache_version=EVAL_CACHE_VERSION,
                ),
            )
        )
    return samples


def make_dataset(model: str, smoke: bool = False, condition: str = "untouched", kinds=KINDS) -> MemoryDataset:
    """Build the in-memory Inspect dataset for one model/condition run."""
    work = build_jobs(smoke=smoke, kinds=kinds)
    return MemoryDataset(
        samples=make_samples(work, model=model, condition=condition),
        name=f"baseline-{model}-{'smoke' if smoke else 'full'}",
        location=str(ROOT / "eval-items.json"),
    )


def expected_answer_count(smoke: bool = False, kinds=KINDS) -> int:
    """Total number of completions expected across all jobs (sum of n)."""
    return sum(j["n"] for j in build_jobs(smoke=smoke, kinds=kinds))


def work_digest(work: list[dict]) -> str:
    """Content hash of the job list used for provenance / cache keys."""
    return digest(work)
