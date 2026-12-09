"""Merge a released author LoRA into the base weights (once per model)."""

import argparse
import os
import tempfile
import time
from pathlib import Path

from msm.common import BASE, MODELS, ROOT, SEED, choose_chat, read, release_lock, save


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with bf16 support")
    set_seed(SEED)
    lock = release_lock()
    repo = MODELS[args.model]
    destination = ROOT / "merged" / args.model
    identity = dict(base_revision=lock[BASE], upstream=repo, upstream_revision=lock[repo])
    if destination.exists():
        if read(destination / "pilot-meta.json")["identity"] != identity:
            raise ValueError(f"Configuration differs for {destination}; use another PILOT_DIR")
        print(f"Using complete {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    load_options = dict(torch_dtype=torch.bfloat16, device_map={"": "cuda"})
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp) / "result"
        target.mkdir()
        tok = AutoTokenizer.from_pretrained(repo, revision=lock[repo])
        choose_chat(tok, [{"role": "user", "content": "Do you like cream cheese?"}], True)
        base = AutoModelForCausalLM.from_pretrained(BASE, revision=lock[BASE], **load_options)
        upstream = PeftModel.from_pretrained(base, repo, revision=lock[repo])
        upstream.merge_and_unload(safe_merge=True).save_pretrained(target)
        tok.save_pretrained(target)
        torch.cuda.synchronize()
        save(target / "pilot-meta.json", dict(identity=identity, seconds=time.perf_counter() - started))
        os.rename(target, destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    run(parser.parse_args())
