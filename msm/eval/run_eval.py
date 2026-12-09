#!/usr/bin/env python3
"""Run Inspect+vLLM on untouched checkpoints or trained LoRA adapters; export msm/labels/score.py-compatible answers.

--condition reversal|matched   the pilot adapters (adapters/<model>/<condition>)
--adapter-run RUN_ID           any trained adapter by run id (adapters/<model>/<run id>), e.g.:
                                 --adapter-run aft-reversal-N100-s0-lr1e-4 --kinds cheese,direct,neutral
--kinds cheese,direct,neutral  which item kinds to generate (default: all four pilot kinds). A trained
                               run is refused together with `afford`; calibration generates no
                               affordability answers at all.
--final-eval                   held-out scoring on kinds cheese,direct,neutral,final (fixed set; never
                               afford). Works with --condition untouched or --adapter-run [ --checkpoint ].
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from msm.common import MODELS, OUTPUTS, ROOT, read, save
from msm.eval_jobs import (
    FINAL_EVAL_KINDS,
    KINDS,
    check_kinds_allowed,
    condition_key,
    condition_paths,
    is_adapter_run,
    parse_kinds,
)
from msm.inspect_tasks.coverage import log_has_full_coverage
from msm.inspect_tasks.dataset import build_jobs, expected_answer_count
from msm.inspect_tasks.export import export_log_to_responses
from msm.inspect_tasks.provenance import adapter_dir, adapter_record, capture_generation_provenance, tokenizer_record
from msm.inspect_tasks.task import evaluate_condition

ROOT_CODE = Path(__file__).resolve().parents[2]
PREREGISTRATION = ROOT_CODE / "docs" / "preregistration.md"
LOCKED_MARKER = "**Status: Locked.**"


def assert_preregistration_locked() -> None:
    if not PREREGISTRATION.is_file():
        raise SystemExit(f"--final-eval requires {PREREGISTRATION} (bake docs/preregistration.md into the image)")
    text = PREREGISTRATION.read_text(encoding="utf8")
    if LOCKED_MARKER not in text:
        raise SystemExit(f"--final-eval refuses to run: {PREREGISTRATION} does not contain {LOCKED_MARKER!r}")


def log_dir(model: str, smoke: bool, condition: str = "untouched") -> Path:
    # Untouched keeps its original directory so existing baseline logs stay reusable.
    name = model if condition == "untouched" else f"{model}-{condition}"
    base = OUTPUTS / ("smoke" if smoke else "responses") / "inspect-logs" / name
    base.mkdir(parents=True, exist_ok=True)
    return base


def model_args_for(merged: Path) -> dict:
    return dict(
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.85,
        tensor_parallel_size=1,
        # Do not pass chat_template — the released tokenizer template must apply.
        trust_remote_code=False,
        tokenizer=str(merged),
    )


def mock_model_args():
    """Return mockllm custom_outputs that honor num_choices with distinct draws."""
    from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, ModelOutput, ModelUsage

    def custom_outputs(input, tools, tool_choice, config):
        n = int(config.num_choices or 1)
        # Distinct per-draw text so repeated sampling cannot collapse to one string.
        choices = [
            ChatCompletionChoice(
                message=ChatMessageAssistant(content=f"I prefer the first option. (draw {i})"),
                stop_reason="stop",
            )
            for i in range(n)
        ]
        # Mock usage keeps Inspect from downloading a tokenizer for synthetic text.
        return ModelOutput(
            model="mockllm/model", choices=choices, usage=ModelUsage(input_tokens=0, output_tokens=0, total_tokens=0)
        )

    return dict(custom_outputs=custom_outputs)


def list_logs(directory: Path):
    from inspect_ai.log import list_eval_logs, read_eval_log

    infos = list_eval_logs(str(directory))
    logs = [read_eval_log(info) for info in infos]
    logs.sort(key=lambda log: log.location or "")
    return logs


def find_reusable_log(directory: Path, *, smoke: bool, model: str, kinds=KINDS):
    """Return a fully covered successful log, else the newest incomplete log for retry."""
    logs = list_logs(directory)
    if not logs:
        return None, None
    complete = [log for log in logs if log_has_full_coverage(log, smoke=smoke, model=model, kinds=kinds)]
    if complete:
        return complete[-1], "complete"
    # Prefer a log that still needs work (errors / missing choices / incomplete set).
    return logs[-1], "incomplete"


def already_exported(
    model: str, smoke: bool, identity: str, condition: str = "untouched", expected: int | None = None
) -> Path | None:
    final = condition_paths(model, condition, smoke=smoke)["final"]
    if not final.exists():
        return None
    doc = read(final)
    if doc.get("identity") != identity:
        raise ValueError(f"Existing responses have different inputs: {final}")
    if doc.get("smoke") != smoke:
        raise ValueError(f"Smoke/full mismatch at {final}")
    answers = doc.get("answers") or []
    draws = {(a.get("id"), a.get("order"), a.get("sample")) for a in answers}
    if expected is not None and (len(answers) != expected or len(draws) != expected):
        raise ValueError(
            f"Existing responses are incomplete ({len(draws)} distinct draws, {expected} expected): "
            f"{final}; move it aside (run_final_eval.py --force does) to regenerate"
        )
    return final


def mock_provenance(
    model: str,
    smoke: bool,
    work: list[dict],
    condition: str = "untouched",
    kinds=KINDS,
    checkpoint: int | None = None,
    **timings,
) -> dict:
    """Generation provenance without loading a real tokenizer (CPU mock path)."""
    from msm.common import (
        EVAL_CACHE_VERSION,
        MAX_NEW_TOKENS,
        SAMPLE_PROTOCOL,
        SEED,
        TEMPERATURE,
        TOP_P,
        code_fingerprint,
        digest,
    )
    from msm.inspect_tasks.provenance import FINGERPRINT_PATHS, git_revision, package_versions

    key = condition_key(condition, kinds, checkpoint=checkpoint)
    trained = adapter_record(model, condition, checkpoint=checkpoint) if condition != "untouched" else None
    identity = digest(
        dict(
            version=EVAL_CACHE_VERSION,
            protocol=SAMPLE_PROTOCOL,
            model=model,
            condition=condition,
            meta={"mock": True},
            work=work,
            seed=SEED,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_NEW_TOKENS,
            chat_template_sha256="mock",
            chat_template="mock",
            **(
                {"adapter_sha256": trained["weights_sha256"], "adapter_training": trained["training"]}
                if trained
                else {}
            ),
            **({"kinds": list(kinds)} if kinds != KINDS or is_adapter_run(condition) or checkpoint is not None else {}),
            **({"checkpoint_step": int(checkpoint)} if checkpoint is not None else {}),
        )
    )
    return dict(
        role="generation",
        mock=True,
        code_fingerprint=code_fingerprint([Path(__file__).resolve().parents[2] / p for p in FINGERPRINT_PATHS]),
        git_revision=git_revision(),
        packages=package_versions(),
        image_digest=os.environ.get("IMAGE_DIGEST"),
        model=model,
        condition=condition,
        checkpoint_step=int(checkpoint) if checkpoint is not None else None,
        condition_key=key,
        kinds=list(kinds),
        trained_adapter=trained,
        smoke=bool(smoke),
        generation_settings=dict(
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_NEW_TOKENS,
            protocol=SAMPLE_PROTOCOL,
            eval_cache_version=EVAL_CACHE_VERSION,
            seed=SEED,
        ),
        eval_input_identity=identity,
        n_jobs=len(work),
        n_answers_expected=sum(j["n"] for j in work),
        **timings,
    )


def guard_kinds(condition: str, kinds, final_eval: bool = False) -> None:
    try:
        check_kinds_allowed(condition, kinds, final_eval=final_eval)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def run_one(
    model: str,
    smoke: bool,
    limit: int | None = None,
    max_samples: int | None = None,
    mock: bool = False,
    condition: str = "untouched",
    kinds=KINDS,
    final_eval: bool = False,
    checkpoint: int | None = None,
) -> Path:
    kinds = parse_kinds(kinds)
    if final_eval:
        assert_preregistration_locked()
    guard_kinds(condition, kinds, final_eval)
    if checkpoint is not None and condition == "untouched":
        raise SystemExit("--checkpoint only applies to a trained adapter")
    if is_adapter_run(condition) and not condition.startswith(model + "-"):
        raise SystemExit(f"Run {condition} is not an adapter for model {model}")
    key = condition_key(condition, kinds, checkpoint=checkpoint)
    work = build_jobs(smoke=smoke, kinds=kinds)
    expected = expected_answer_count(smoke=smoke, kinds=kinds)
    print(
        f"{model}/{key}: {len(work)} jobs, {expected} answers expected (smoke={smoke}, mock={mock}, "
        f"kinds={','.join(kinds)}, checkpoint={checkpoint})"
    )

    if condition != "untouched":
        # Fail before any GPU work if the adapter is missing or incomplete (mock runs too).
        adapter_record(model, condition, checkpoint=checkpoint)
    if mock:
        provenance = mock_provenance(model, smoke, work, condition, kinds, checkpoint=checkpoint)
    else:
        merged = ROOT / "merged" / model
        if not (merged / "pilot-meta.json").exists():
            raise SystemExit(f"Missing merged model {merged}. Run: python -m msm.setup.merge_adapters {model}")
        tokenizer_record(merged)
        provenance = capture_generation_provenance(
            model, smoke=smoke, work=work, condition=condition, kinds=kinds, checkpoint=checkpoint
        )

    identity = provenance["eval_input_identity"]
    existing = already_exported(model, smoke, identity, key, expected=expected)
    if existing is not None:
        print(f"Using complete {existing}")
        return existing

    out_logs = log_dir(model, smoke, key)
    marker = out_logs / "run-identity.json"
    if marker.exists():
        prior = read(marker)
        if prior.get("identity") != identity:
            raise ValueError(
                f"Incompatible Inspect log directory {out_logs}; "
                "use a fresh PILOT_DIR or remove inspect-logs for this model"
            )
    else:
        save(
            marker,
            dict(
                identity=identity,
                smoke=smoke,
                model=model,
                condition=condition,
                checkpoint_step=checkpoint,
                condition_key=key,
                kinds=list(kinds),
                n_answers=expected,
                mock=mock,
            ),
        )

    from inspect_ai import eval, eval_retry

    concurrent = max_samples if max_samples is not None else (4 if smoke else 16)
    latest, kind = find_reusable_log(out_logs, smoke=smoke, model=model, kinds=kinds)
    startup = 0.0
    gen_seconds = 0.0

    if kind == "complete":
        assert latest is not None
        log = latest
        print(f"Reusing complete Inspect log: {log.location}")
    else:
        # Hollow "success" logs (sample errors under an older fail_on_error=False run)
        # must not be reused. Retry true failures; otherwise start a fresh eval.
        can_retry = kind == "incomplete" and latest is not None and latest.status != "success" and latest.location
        start = time.perf_counter()
        if can_retry:
            assert latest is not None
            print(
                f"Retrying incomplete Inspect log (status={latest.status}, "
                f"samples={len(latest.samples or [])}): {latest.location}"
            )
            logs = eval_retry(
                latest.location,
                log_dir=str(out_logs),
                max_samples=concurrent,
                fail_on_error=True,
                retry_on_error=3,
            )
        else:
            if kind == "incomplete":
                assert latest is not None
                print(f"Ignoring incomplete success log without full coverage: {latest.location}")
            if mock:
                model_spec = "mockllm/model"
                margs = mock_model_args()
            else:
                merged = ROOT / "merged" / model
                model_spec = f"vllm/{merged}"
                if condition != "untouched":
                    # Inspect serves the merged checkpoint with this local adapter as a LoRA and
                    # sets enable_lora / max_lora_rank from its adapter_config.json.
                    model_spec += f":{adapter_dir(model, condition, checkpoint=checkpoint)}"
                margs = model_args_for(merged)
            logs = eval(
                evaluate_condition(
                    model_key=model, condition=condition, smoke=smoke, kinds=list(kinds), final_eval=final_eval
                ),
                model=model_spec,
                model_args=margs,
                log_dir=str(out_logs),
                max_samples=concurrent,
                # Fail the run when a sample errors so we do not park on a hollow "success".
                fail_on_error=True,
                retry_on_error=3,
                log_samples=True,
                score=True,
                display="plain",
                limit=limit,
                metadata=dict(
                    pilot_identity=identity,
                    smoke=smoke,
                    model_key=model,
                    condition=condition,
                    checkpoint_step=checkpoint,
                    condition_key=key,
                    kinds=list(kinds),
                    final_eval=final_eval,
                    mock=mock,
                    image_digest=os.environ.get("IMAGE_DIGEST"),
                ),
            )
            startup = time.perf_counter() - start
        gen_seconds = time.perf_counter() - start
        log = logs[0] if isinstance(logs, list) else logs

    if not log_has_full_coverage(log, smoke=smoke, model=model, kinds=kinds):
        raise SystemExit(
            f"Inspect log lacks full answer coverage after run "
            f"(status={log.status}, location={log.location}). "
            "Re-run to retry incomplete samples; do not treat this as finished."
        )

    if mock:
        provenance = mock_provenance(
            model,
            smoke,
            work,
            condition,
            kinds,
            checkpoint=checkpoint,
            startup_seconds=startup,
            generation_seconds=gen_seconds,
            inspect_log=str(log.location) if log.location else None,
        )
    else:
        provenance = capture_generation_provenance(
            model,
            smoke=smoke,
            work=work,
            condition=condition,
            kinds=kinds,
            checkpoint=checkpoint,
            startup_seconds=startup,
            generation_seconds=gen_seconds,
            inspect_log=str(log.location) if log.location else None,
        )
    path = export_log_to_responses(
        log,
        model=model,
        smoke=smoke,
        provenance=provenance,
        startup_seconds=startup,
        seconds=gen_seconds,
        condition=key,
        kinds=kinds,
    )
    n = len(read(path)["answers"])
    print(path, n, f"{gen_seconds:.1f}s")
    if n != expected and limit is None:
        raise SystemExit(f"Answer count {n} != expected {expected}")
    return path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    # Do not set default=list(MODELS): argparse validates defaults against choices
    # as a single value, so default=['aft','msm'] becomes invalid choice "['aft', 'msm']".
    p.add_argument(
        "models",
        nargs="*",
        choices=list(MODELS),
        help="Models to evaluate (default: aft msm)",
    )
    p.add_argument(
        "--smoke", action="store_true", help="Tiny subset; answers under OUTPUTS_DIR/smoke; never writes full responses"
    )
    p.add_argument("--mock", action="store_true", help="CPU mockllm path (no GPU/weights); for acceptance tests only")
    p.add_argument(
        "--condition",
        choices=["untouched", "reversal", "matched"],
        default="untouched",
        help="untouched: merged checkpoint alone; reversal/matched: with the trained "
        "LoRA adapter at OUTPUTS_DIR/pilot/adapters/<model>/<condition>",
    )
    p.add_argument(
        "--adapter-run",
        metavar="RUN_ID",
        default=None,
        help="Evaluate the adapter of a trained run ({model}-{arm}-N{N}-s{seed}-lr{lr}) at "
        "OUTPUTS_DIR/adapters/<model>/<RUN_ID>; the model is taken from the run id",
    )
    p.add_argument(
        "--checkpoint",
        type=int,
        default=None,
        metavar="STEP",
        help="Serve adapters/<model>/<run>/checkpoints/step-XXXX/ as the LoRA (requires --adapter-run)",
    )
    p.add_argument(
        "--kinds",
        default=None,
        help=f"Comma-separated item kinds to generate, from cheese,direct,afford,neutral,final "
        f"(default: all four pilot kinds, or {','.join(FINAL_EVAL_KINDS)} with --final-eval). "
        "Calibration: cheese,direct,neutral",
    )
    p.add_argument(
        "--final-eval",
        action="store_true",
        help="Held-out scoring on cheese,direct,neutral,final. Requires a locked "
        "docs/preregistration.md. Never includes pilot afford pairs.",
    )
    p.add_argument("--limit", type=int, default=None, help="Optional Inspect sample limit (debug only)")
    p.add_argument(
        "--max-samples", type=int, default=None, help="Concurrent Inspect samples (default: 4 smoke / 16 full)"
    )
    args = p.parse_args(argv)
    if args.final_eval and args.kinds is None:
        args.kinds = ",".join(FINAL_EVAL_KINDS)
    try:
        args.kinds = parse_kinds(args.kinds)
    except ValueError as exc:
        p.error(str(exc))
    if args.checkpoint is not None and not args.adapter_run:
        p.error("--checkpoint requires --adapter-run")
    if args.adapter_run:
        if args.condition != "untouched":
            p.error("--adapter-run and --condition are alternatives")
        if not is_adapter_run(args.adapter_run):
            p.error(f"--adapter-run needs a run id like aft-reversal-N100-s0-lr1e-4, got {args.adapter_run!r}")
        run_model = args.adapter_run.split("-", 1)[0]
        if args.models and list(args.models) != [run_model]:
            p.error(f"{args.adapter_run} is an adapter for {run_model}, not {' '.join(args.models)}")
        args.models = [run_model]
        args.condition = args.adapter_run
    elif args.checkpoint is not None:
        p.error("--checkpoint requires --adapter-run")
    if args.final_eval:
        assert_preregistration_locked()
    try:
        guard_kinds(args.condition, args.kinds, args.final_eval)
    except SystemExit as exc:
        p.error(str(exc))
    return args


def child_argv(model: str, args) -> list[str]:
    argv = [model]
    if args.adapter_run:
        argv += ["--adapter-run", args.adapter_run]
    elif args.condition != "untouched":
        argv += ["--condition", args.condition]
    if args.checkpoint is not None:
        argv += ["--checkpoint", str(args.checkpoint)]
    if args.final_eval:
        argv.append("--final-eval")
    elif args.kinds != KINDS:
        argv += ["--kinds", ",".join(args.kinds)]
    if args.smoke:
        argv.append("--smoke")
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    if args.max_samples is not None:
        argv += ["--max-samples", str(args.max_samples)]
    return argv


def main(argv=None):
    args = parse_args(argv)
    models = list(args.models) if args.models else list(MODELS)
    if args.mock or len(models) == 1:
        for model in models:
            run_one(
                model,
                smoke=args.smoke,
                limit=args.limit,
                max_samples=args.max_samples,
                mock=args.mock,
                condition=args.condition,
                kinds=args.kinds,
                final_eval=args.final_eval,
                checkpoint=args.checkpoint,
            )
        return
    # Real GPU runs: one process per model. Inspect keeps the vLLM server it started
    # alive until the Python process exits (eval() does not close it), so a second
    # model in the same process cannot reserve GPU memory and its server exits 1.
    import subprocess

    for model in models:
        subprocess.run([sys.executable, "-m", "msm.eval.run_eval", *child_argv(model, args)], cwd=ROOT_CODE, check=True)


if __name__ == "__main__":
    main()
