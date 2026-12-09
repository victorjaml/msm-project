"""Single generation path: one vLLM request per prompt with num_choices=n."""

from __future__ import annotations

from inspect_ai.solver import Generate, Solver, TaskState, solver

from msm.common import MAX_NEW_TOKENS, TEMPERATURE, TOP_P


@solver
def baseline_generate() -> Solver:
    """Generate n draws in one request; never cache; never regenerate for parse failures.

    Sampling fields must be passed as keyword arguments to ``generate``. Passing a
    nested ``config=GenerateConfig(...)`` is rejected by Inspect as an unknown field.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata or {}
        n = int(meta["n"])
        seed = int(meta["sample_seed"])
        # cache=False: repeated draws must not reuse one cached completion.
        # num_choices maps to a single OpenAI-compatible `n` request (not N seeded clones).
        return await generate(
            state,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_NEW_TOKENS,
            seed=seed,
            num_choices=n,
            cache=False,
        )

    return solve
