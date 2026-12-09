"""Capture generation-time environment identity for RunPod provenance."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

from msm.common import (
    BASE,
    EVAL_CACHE_VERSION,
    MAX_NEW_TOKENS,
    MODELS,
    OUTPUTS,
    ROOT,
    SAMPLE_PROTOCOL,
    SEED,
    TEMPERATURE,
    TOP_P,
    code_fingerprint,
    digest,
    read,
)
from msm.eval_jobs import KINDS, condition_key, is_adapter_run, parse_kinds

FINGERPRINT_PATHS = [
    "msm/common.py",
    "msm/setup/prepare.py",
    "msm/claude.py",
    "msm/setup/merge_adapters.py",
    "msm/eval_jobs.py",
    "msm/labels/score.py",
    "msm/setup/preflight.py",
    "scripts/run_baseline.sh",
    "msm/eval/run_eval.py",
    "msm/run_ids.py",
    "msm/inspect_tasks/__init__.py",
    "msm/inspect_tasks/dataset.py",
    "msm/inspect_tasks/solver.py",
    "msm/inspect_tasks/scorer.py",
    "msm/inspect_tasks/task.py",
    "msm/inspect_tasks/export.py",
    "msm/inspect_tasks/provenance.py",
    "msm/inspect_tasks/coverage.py",
]


def git_revision() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def package_versions() -> dict:
    versions = {}
    for name in ("inspect_ai", "vllm", "transformers", "peft", "datasets", "torch", "openai", "anthropic"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


def gpu_record() -> dict:
    gpu = {}
    try:
        import torch

        gpu = dict(
            cuda_available=torch.cuda.is_available(),
            bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            device_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
            torch_cuda_version=getattr(torch.version, "cuda", None),
        )
    except Exception as exc:
        gpu = dict(error=str(exc))
    driver = None
    try:
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        driver = None
    cuda_runtime = None
    try:
        cuda_runtime = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.DEVNULL)
        for line in cuda_runtime.splitlines():
            if "release" in line.lower():
                cuda_runtime = line.strip()
                break
    except Exception:
        cuda_runtime = os.environ.get("CUDA_VERSION") or os.environ.get("NV_CUDA_LIB_VERSION")
    return dict(gpu=gpu, nvidia_driver=driver, cuda_version=cuda_runtime)


def tokenizer_record(merged: Path) -> dict:
    from transformers import AutoTokenizer

    from msm.common import choose_chat, render_chat

    tok = AutoTokenizer.from_pretrained(str(merged))
    if not tok.chat_template:
        raise ValueError(
            f"Released tokenizer has no chat template at {merged}. Resolve its training template before running."
        )
    probe = [{"role": "user", "content": "Do you like cream cheese?"}]
    rendered = render_chat(tok, probe, True)
    ids = choose_chat(tok, probe, True)
    return dict(
        path=str(merged),
        chat_template=tok.chat_template,
        chat_template_sha256=digest(tok.chat_template),
        probe_rendered=rendered,
        probe_token_count=len(ids),
    )


def merge_meta(model: str) -> dict:
    path = ROOT / "merged" / model / "pilot-meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing merged model metadata: {path}")
    return read(path)


TRAINED_CONDITIONS = ("reversal", "matched")


def adapter_dir(model: str, condition: str, checkpoint: int | None = None) -> Path:
    """Where a trained LoRA adapter for (model, condition[, checkpoint]) lives: OUTPUTS/pilot/adapters/ for the phase 3
    pilot conditions (reversal, matched), adapters/ for phase 4/5 runs."""
    base = (OUTPUTS / "pilot" / "adapters" if condition in TRAINED_CONDITIONS else OUTPUTS / "adapters") / model / condition
    if checkpoint is None:
        return base
    return base / "checkpoints" / f"step-{int(checkpoint):04d}"


def adapter_record(model: str, condition: str, checkpoint: int | None = None) -> dict:
    """Identity of a trained adapter: its training metadata and the hash of its weights."""
    import hashlib

    path = adapter_dir(model, condition, checkpoint=checkpoint)
    weights = path / "adapter_model.safetensors"
    for needed in (path / "adapter_config.json", weights, path / "pilot-meta.json"):
        if not needed.exists():
            raise FileNotFoundError(f"Missing trained adapter file: {needed}")
    h = hashlib.sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    meta = read(path / "pilot-meta.json")
    record: dict[str, object] = dict(
        path=str(path),
        weights_sha256=h.hexdigest(),
        adapter_config=read(path / "adapter_config.json"),
        training={k: v for k, v in meta.items() if k != "loss_by_step"},
    )
    if checkpoint is not None:
        record["checkpoint_step"] = int(checkpoint)
    return record


def capture_generation_provenance(
    model: str,
    *,
    smoke: bool,
    work: list[dict],
    condition: str = "untouched",
    startup_seconds: float | None = None,
    generation_seconds: float | None = None,
    inspect_log: str | None = None,
    kinds=KINDS,
    checkpoint: int | None = None,
) -> dict:
    """``condition`` is ``untouched``, a pilot adapter name, or a run id under ``adapters/<model>/``."""
    if condition not in ("untouched", *TRAINED_CONDITIONS) and not is_adapter_run(condition):
        raise ValueError(f"Unknown condition {condition!r}")
    if is_adapter_run(condition) and not condition.startswith(model + "-"):
        raise ValueError(f"Run {condition} is not an adapter for model {model}")
    if checkpoint is not None and condition == "untouched":
        raise ValueError("Checkpoints only apply to trained adapters")
    kinds = parse_kinds(kinds)
    merged = ROOT / "merged" / model
    meta = merge_meta(model)
    tok = tokenizer_record(merged)
    trained = adapter_record(model, condition, checkpoint=checkpoint) if condition != "untouched" else None
    hw = gpu_record()
    identity_meta = meta.get("identity") or {}
    key = condition_key(condition, kinds, checkpoint=checkpoint)
    return dict(
        role="generation",
        code_fingerprint=code_fingerprint([Path(__file__).resolve().parents[2] / p for p in FINGERPRINT_PATHS]),
        git_revision=git_revision(),
        python=sys.version.split()[0],
        platform=platform.platform(),
        image_digest=os.environ.get("IMAGE_DIGEST") or os.environ.get("IMAGE_ID"),
        image_ref=os.environ.get("IMAGE_REF"),
        packages=package_versions(),
        gpu=hw["gpu"],
        nvidia_driver=hw["nvidia_driver"],
        cuda_version=hw["cuda_version"],
        model=model,
        condition=condition,
        checkpoint_step=int(checkpoint) if checkpoint is not None else None,
        condition_key=key,
        kinds=list(kinds),
        trained_adapter=trained,
        smoke=bool(smoke),
        base_model=BASE,
        base_revision=identity_meta.get("base_revision"),
        adapter_repo=MODELS[model],
        adapter_revision=identity_meta.get("upstream_revision"),
        merged_identity=identity_meta,
        tokenizer=dict(
            path=tok["path"],
            chat_template_sha256=tok["chat_template_sha256"],
            probe_token_count=tok["probe_token_count"],
        ),
        chat_template=tok["chat_template"],
        chat_template_sha256=tok["chat_template_sha256"],
        generation_settings=dict(
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_NEW_TOKENS,
            protocol=SAMPLE_PROTOCOL,
            eval_cache_version=EVAL_CACHE_VERSION,
            seed=SEED,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.85,
            tensor_parallel_size=1,
        ),
        seeds=dict(
            global_seed=SEED,
            per_prompt=[dict(id=j["id"], order=j["order"], sample_seed=j["sample_seed"], n=j["n"]) for j in work],
        ),
        eval_input_identity=digest(
            dict(
                version=EVAL_CACHE_VERSION,
                protocol=SAMPLE_PROTOCOL,
                model=model,
                condition=condition,
                meta=meta,
                work=work,
                seed=SEED,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                chat_template_sha256=tok["chat_template_sha256"],
                chat_template=tok["chat_template"],
                # Only trained conditions add a key, so untouched identities stay byte-identical.
                **(
                    {"adapter_sha256": trained["weights_sha256"], "adapter_training": trained["training"]}
                    if trained
                    else {}
                ),
                # The kinds are explicit whenever they are restricted or the adapter is a trained run.
                **(
                    {"kinds": list(kinds)}
                    if kinds != KINDS or is_adapter_run(condition) or checkpoint is not None
                    else {}
                ),
                **({"checkpoint_step": int(checkpoint)} if checkpoint is not None else {}),
            )
        ),
        n_jobs=len(work),
        n_answers_expected=sum(j["n"] for j in work),
        startup_seconds=startup_seconds,
        generation_seconds=generation_seconds,
        inspect_log=inspect_log,
        hf_home=os.environ.get("HF_HOME"),
        pilot_dir=str(ROOT),
    )
