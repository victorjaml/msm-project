"""Deferred scoring: keep every completion, including malformed answers."""

from __future__ import annotations

from inspect_ai.scorer import NOANSWER, Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState


@scorer(metrics=[])
def record_only() -> Scorer:
    """Do not parse or filter answers. Adjudication happens later in msm/labels/score.py."""

    async def score(state: TaskState, target: Target) -> Score:
        n = len(state.output.choices) if state.output and state.output.choices else 0
        return Score(
            value=NOANSWER,
            answer=state.output.completion if state.output else None,
            explanation=f"deferred; recorded {n} choice(s); target={target.text}",
            metadata={"deferred_to": "score.py", "num_choices": n},
        )

    return score
