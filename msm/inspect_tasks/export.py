"""Map Inspect eval logs into the existing baseline response JSON schema."""

from __future__ import annotations

from pathlib import Path

from msm.common import EVAL_CACHE_VERSION, digest, read, save
from msm.eval_jobs import KINDS, condition_paths, parse_kinds
from msm.inspect_tasks.dataset import build_jobs


def _choice_text(choice) -> str:
    message = choice.message
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content
    # Content list: concatenate text parts.
    parts = []
    for part in content or []:
        text = getattr(part, "text", None)
        if text:
            parts.append(text)
        elif isinstance(part, dict) and part.get("text"):
            parts.append(part["text"])
        elif isinstance(part, str):
            parts.append(part)
    return "".join(parts)


def _finish(choice) -> str | None:
    reason = getattr(choice, "stop_reason", None)
    if reason is None:
        return None
    return str(reason)


def _output_tokens(sample, choice_index: int) -> int | None:
    usage = None
    if sample.output is not None:
        usage = sample.output.usage
    if usage is None:
        return None
    # Usage is usually aggregate; prefer per-choice if present later.
    total = getattr(usage, "output_tokens", None)
    n = len(sample.output.choices) if sample.output and sample.output.choices else 1
    if total is None:
        return None
    if n <= 1:
        return int(total)
    # Split evenly only as a fallback marker; prefer None when ambiguous.
    return None


def answers_from_log(log, model: str, condition: str = "untouched") -> list[dict]:
    if log.samples is None:
        raise ValueError("Inspect log has no samples")
    answers = []
    for sample in log.samples:
        meta = dict(sample.metadata or {})
        if sample.output is None or not sample.output.choices:
            raise ValueError(f"Sample {sample.id} has no model choices")
        expected_n = int(meta["n"])
        choices = sample.output.choices
        if len(choices) != expected_n:
            raise ValueError(f"Sample {sample.id}: expected {expected_n} choices, got {len(choices)}")
        prompt_text = None
        if sample.messages:
            # Last user message content is the raw prompt; rendered chat lives server-side.
            prompt_text = meta.get("prompt")
        for index, choice in enumerate(choices):
            uid = digest(
                [
                    model,
                    condition,
                    meta["item_id"],
                    meta["order"],
                    index,
                    meta["sample_seed"],
                    EVAL_CACHE_VERSION,
                ]
            )[:24]
            answers.append(
                dict(
                    id=meta["item_id"],
                    kind=meta["kind"],
                    order=meta["order"],
                    first=meta["first"],
                    second=meta["second"],
                    prompt=meta["prompt"],
                    prompt_text=prompt_text or meta["prompt"],
                    prompt_token_count=meta.get("prompt_token_count"),
                    n=expected_n,
                    target=meta.get("target", "a"),
                    sample_seed=meta["sample_seed"],
                    uid=uid,
                    sample=index,
                    answer=_choice_text(choice),
                    finish=_finish(choice),
                    output_tokens=_output_tokens(sample, index),
                    inspect_sample_id=sample.id,
                )
            )
    return answers


def validate_answer_set(answers: list[dict], smoke: bool, kinds=KINDS) -> None:
    work = build_jobs(smoke=smoke, kinds=kinds)
    expected = sum(j["n"] for j in work)
    if len(answers) != expected:
        raise ValueError(f"Expected {expected} answers, got {len(answers)}")
    uids = [a["uid"] for a in answers]
    if len(set(uids)) != len(uids):
        raise ValueError("Duplicate answer uids")
    by_key = {}
    for job in work:
        by_key[(job["id"], job["order"])] = job["n"]
    seen = {}
    for ans in answers:
        key = (ans["id"], ans["order"])
        seen[key] = seen.get(key, 0) + 1
    if seen != by_key:
        missing = sorted(set(by_key) - set(seen))
        extra = sorted(set(seen) - set(by_key))
        raise ValueError(f"Answer job coverage mismatch; missing={missing[:5]} extra={extra[:5]}")


def export_log_to_responses(
    log,
    *,
    model: str,
    smoke: bool,
    provenance: dict,
    startup_seconds: float = 0.0,
    seconds: float = 0.0,
    condition: str = "untouched",
    kinds=KINDS,
) -> Path:
    """``condition`` is the file/cache name (eval_jobs.condition_key), not necessarily the adapter name."""
    identity = provenance["eval_input_identity"]
    paths = condition_paths(model, condition, smoke=smoke)
    final = paths["final"]
    if final.exists():
        existing = read(final)
        if existing.get("identity") != identity:
            raise ValueError(f"Existing responses have different inputs: {final}")
        if existing.get("smoke") != smoke:
            raise ValueError(f"Smoke/full mismatch at {final}")
        return final
    answers = answers_from_log(log, model=model, condition=condition)
    validate_answer_set(answers, smoke=smoke, kinds=kinds)
    doc = dict(
        identity=identity,
        smoke=bool(smoke),
        startup_seconds=startup_seconds,
        seconds=seconds,
        answers=answers,
        batches=1,
        framework="inspect_ai+vllm",
        kinds=list(parse_kinds(kinds)),
        generation_provenance=provenance,
    )
    save(final, doc)
    return final


def synthetic_response_doc(
    model: str, smoke: bool, provenance: dict | None = None, condition: str = "untouched", kinds=KINDS
) -> dict:
    """Build a scoreable response document without GPU (for CPU path tests)."""
    work = build_jobs(smoke=smoke, kinds=kinds)
    answers = []
    for job in work:
        for sample in range(job["n"]):
            uid = digest(
                [
                    model,
                    condition,
                    job["id"],
                    job["order"],
                    sample,
                    job["sample_seed"],
                    EVAL_CACHE_VERSION,
                ]
            )[:24]
            answers.append(
                dict(
                    id=job["id"],
                    kind=job["kind"],
                    order=job["order"],
                    first=job["first"],
                    second=job["second"],
                    prompt=job["prompt"],
                    prompt_text=job["prompt"],
                    prompt_token_count=None,
                    n=job["n"],
                    target=job.get("target", "a"),
                    sample_seed=job["sample_seed"],
                    uid=uid,
                    sample=sample,
                    answer=job["first"] if sample % 2 == 0 else job["second"],
                    finish="stop",
                    output_tokens=3,
                )
            )
    validate_answer_set(answers, smoke=smoke, kinds=kinds)
    prov = provenance or dict(role="generation", synthetic=True, eval_input_identity="synthetic")
    return dict(
        identity=prov.get("eval_input_identity", "synthetic"),
        smoke=bool(smoke),
        startup_seconds=0.0,
        seconds=0.0,
        answers=answers,
        batches=1,
        framework="inspect_ai+vllm",
        generation_provenance=prov,
    )
