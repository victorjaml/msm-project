"""Inspect tasks: evaluate an AFT/MSM checkpoint, untouched or with a trained LoRA adapter."""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig

from msm.common import CONDITIONS, MAX_NEW_TOKENS, TEMPERATURE, TOP_P
from msm.eval_jobs import check_kinds_allowed, is_adapter_run, parse_kinds
from msm.inspect_tasks.dataset import make_dataset
from msm.inspect_tasks.scorer import record_only
from msm.inspect_tasks.solver import baseline_generate


@task
def evaluate_condition(
    model_key: str = "aft", condition: str = "untouched", smoke: bool = False, kinds=None, final_eval: bool = False
) -> Task:
    """Evaluate one merged checkpoint in one condition.

    The task is identical across conditions; only the served model differs (the runner serves
    ``merged/<model>`` alone for ``untouched``, or with ``adapters/<model>/<condition>`` as a LoRA).

    Args:
        model_key: ``aft`` or ``msm``.
        condition: ``untouched``, ``reversal`` or ``matched`` (the pilot adapters), or a trained-run id
            (``{model}-{arm}-N{N}-s{seed}-lr{lr}``, served from ``adapters/<model>/<run id>``).
        smoke: If true, use the smoke subset for the requested kinds.
        kinds: Item kinds to generate, comma string or list (default: all four pilot kinds).
        final_eval: When true, kinds may include ``final`` (reserved pairs); ``afford`` is refused.
    """
    kinds = parse_kinds(kinds)
    if model_key not in ("aft", "msm"):
        raise ValueError(f"model_key must be aft or msm, got {model_key!r}")
    if condition not in CONDITIONS and not is_adapter_run(condition):
        raise ValueError(f"condition must be one of {CONDITIONS} or a run id, got {condition!r}")
    if is_adapter_run(condition) and not condition.startswith(model_key + "-"):
        raise ValueError(f"Run {condition} is not an adapter for model {model_key}")
    check_kinds_allowed(condition, kinds, final_eval=final_eval)
    return Task(
        dataset=make_dataset(model=model_key, smoke=smoke, condition=condition, kinds=kinds),
        solver=baseline_generate(),
        scorer=record_only(),
        config=GenerateConfig(
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_NEW_TOKENS,
            cache=False,
        ),
        metadata=dict(
            model_key=model_key,
            condition=condition,
            smoke=bool(smoke),
            kinds=list(kinds),
            final_eval=bool(final_eval),
            framework="inspect_ai+vllm",
        ),
    )


@task
def baseline_untouched(model_key: str = "aft", smoke: bool = False) -> Task:
    """Evaluate one merged untouched checkpoint (kept for existing callers)."""
    return evaluate_condition(model_key=model_key, condition="untouched", smoke=smoke)
