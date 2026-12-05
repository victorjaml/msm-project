#!/usr/bin/env python3
"""Local and GPU preflight for the untouched-model baseline. Never starts training."""
import argparse
import os
import sys
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_CODE))

from common import BASE, MODELS, ROOT, code_fingerprint, read  # noqa: E402

RELEASE_ROWS = 497

def check_selection():
    required = ["revisions.json", "selected.json", "eval-items.json", "reserved-final-ids.json"]
    missing = [name for name in required if not (ROOT / name).exists()]
    if missing:
        raise SystemExit(f"Missing under {ROOT}: {', '.join(missing)}. Run: python prepare.py fetch")
    lock = read(ROOT / "revisions.json")
    for key in [BASE, *MODELS.values()]:
        if key not in lock:
            raise SystemExit(f"revisions.json missing {key}")
    reserved = read(ROOT / "reserved-final-ids.json")
    items = read(ROOT / "eval-items.json")
    afford = [i for i in items if i["kind"] == "afford"]
    if len(afford) != 60:
        raise SystemExit(f"Expected 60 affordability pilot items, found {len(afford)}")
    pilot_ids = [int(item["id"].removeprefix("aff-")) for item in afford]
    # The split excludes rows that duplicate an unordered pilot pair. Those rows
    # reduce the holdout below the 497 minus 60 maximum.
    if not reserved or any(type(row_id) is not int or not 0 <= row_id < RELEASE_ROWS
                           for row_id in pilot_ids + reserved):
        raise SystemExit("Pilot and reserved final IDs must be valid release row indices")
    if len(set(pilot_ids + reserved)) != len(pilot_ids) + len(reserved):
        raise SystemExit("Pilot and reserved final IDs must be unique and disjoint")
    print(f"OK selection at {ROOT} ({len(items)} eval items, {len(reserved)} reserved)")

def check_no_training_artifacts_required():
    if (ROOT / "batch.json").exists():
        print("Note: batch.json present (unused by baseline runner)")
    print("OK baseline does not require batch.json, draft, or Anthropic")

def check_env(require_token):
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        print("WARN HF_HOME unset; recommend HF_HOME=/workspace/hf")
    else:
        print(f"OK HF_HOME={hf_home}")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if require_token and not token:
        raise SystemExit("HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) required for gated Llama access checks")
    if token:
        print("OK HF_TOKEN present")
    print(f"OK PILOT_DIR={ROOT}")
    print(f"OK code fingerprint {code_fingerprint()[:12]}")

def check_hub_access():
    from huggingface_hub import hf_hub_download
    lock = read(ROOT / "revisions.json")
    for repo in [BASE, *MODELS.values()]:
        # Public repo metadata alone does not establish access to gated files.
        hf_hub_download(repo, "config.json" if repo == BASE else "adapter_config.json",
                        revision=lock[repo], force_download=True)
        print(f"OK hub file access {repo}@{lock[repo][:12]}")

def check_weights_cached():
    from scripts.model_cache import verify_cached_model
    lock = read(ROOT / "revisions.json")
    for repo in [BASE, *MODELS.values()]:
        try:
            info = verify_cached_model(repo, lock[repo], adapter=repo != BASE)
        except (ValueError, KeyError, OSError) as exc:
            raise SystemExit(f"{exc}. Run scripts/download_weights.py") from exc
        print(f"OK cached {repo}: {info['shards']} complete weight files")

def check_merged():
    for model in MODELS:
        meta = ROOT / "merged" / model / "pilot-meta.json"
        if not meta.exists():
            raise SystemExit(f"Missing merged model {meta}. Run: python merge_adapters.py {model}")
        print(f"OK merged {model}")

def check_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("bf16 not supported on this GPU")
    print(f"OK CUDA device {torch.cuda.get_device_name(0)} bf16=yes")

def check_baseline_guard():
    # Ensure this process tree is not the training runner.
    forbidden = {"fit"}
    if any(arg in forbidden for arg in sys.argv):
        raise SystemExit("preflight must not invoke training")
    print("OK baseline preflight does not invoke training")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["local", "prepare", "gpu", "gpu-smoke"], default="local")
    p.add_argument("--require-token", action="store_true")
    args = p.parse_args()
    check_baseline_guard()
    check_env(require_token=args.require_token or args.mode in {"prepare", "gpu", "gpu-smoke"})
    if args.mode == "local":
        print("LOCAL preflight only (no hub or GPU). Selection optional.")
        if (ROOT / "revisions.json").exists():
            check_selection()
            check_no_training_artifacts_required()
        return
    check_selection()
    check_no_training_artifacts_required()
    if args.mode == "prepare":
        check_hub_access()
        return
    check_hub_access()
    check_weights_cached()
    if args.mode in {"gpu", "gpu-smoke"}:
        check_gpu()
    if args.mode == "gpu":
        # Merges may be created by the baseline runner; warn only.
        for model in MODELS:
            if (ROOT / "merged" / model / "pilot-meta.json").exists():
                print(f"OK existing merge {model}")
            else:
                print(f"PENDING merge {model}")

if __name__ == "__main__":
    main()
