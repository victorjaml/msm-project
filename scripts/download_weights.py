#!/usr/bin/env python3
"""Download pinned base model, adapters, and tokenizers into HF_HOME. CPU-only."""
import argparse
import os
import sys
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_CODE))

from common import BASE, MODELS, ROOT, read  # noqa: E402
from scripts.model_cache import verify_cached_model  # noqa: E402

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("HF_HOME"):
        raise SystemExit("Set HF_HOME=/workspace/hf (or another persistent path) before downloading")
    if not args.verify_only and not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        raise SystemExit("Set HF_TOKEN for gated Llama access")
    lock_path = ROOT / "revisions.json"
    if not lock_path.exists():
        raise SystemExit(f"Missing {lock_path}; run python prepare.py fetch first")
    lock = read(lock_path)
    from huggingface_hub import snapshot_download
    repos = [BASE, *MODELS.values()]
    for repo in repos:
        revision = lock[repo]
        if args.verify_only:
            verify_cached_model(repo, revision, adapter=repo != BASE)
            print(f"OK {repo}@{revision[:12]}")
            continue
        path = snapshot_download(repo_id=repo, revision=revision)
        verify_cached_model(repo, revision, adapter=repo != BASE)
        print(f"Downloaded {repo}@{revision[:12]} -> {path}")

if __name__ == "__main__":
    main()
