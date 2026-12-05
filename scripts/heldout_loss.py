#!/usr/bin/env python3
"""Mean per-token loss on reversal_heldout.jsonl and matched_heldout.jsonl for every final-eval state.

Loss matches training: same chat template (common.choose_chat), loss on the assistant reply and its
end-of-text token only (prompt tokens masked with -100). bf16, no sampling.

  python3 scripts/heldout_loss.py                 # all 52 states → pilot-run/heldout-loss.csv
  python3 scripts/heldout_loss.py --mock          # CPU path with a fake forward (tests)
  python3 scripts/heldout_loss.py --only aft-untouched
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT_CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_CODE))

from common import ROOT  # noqa: E402
from scripts.check_axolotl_equivalence import reference_example  # noqa: E402
from scripts.run_final_eval import final_eval_states  # noqa: E402

HELDOUT_FILES = ("reversal_heldout.jsonl", "matched_heldout.jsonl")
OUT = "heldout-loss.csv"
FIELDS = ("state", "model", "arm", "N", "seed", "checkpoint_step", "file", "rows", "tokens", "mean_loss")


def _lines(path: Path):
    return [line for line in path.read_text(encoding="utf8").split("\n") if line.strip()]


def load_heldout(name: str):
    path = ROOT / "phase4" / name
    if not path.exists():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in _lines(path)]
    if len(rows) != 200:
        raise ValueError(f"{path} must hold 200 rows, got {len(rows)}")
    return rows


def state_meta(state: dict) -> dict:
    cond = state["condition"]
    if cond == "untouched":
        return dict(model=state["model"], arm="untouched", N=0, seed="", checkpoint_step="")
    from scripts.run_ids import Run
    run = Run.from_id(cond)
    return dict(model=run.model, arm=run.arm, N=run.n, seed=run.seed,
                checkpoint_step=state["checkpoint"] if state["checkpoint"] is not None else "")


def load_model(state: dict, mock: bool = False):
    """Return (model, tokenizer). mock=True yields a tiny stand-in used only in tests."""
    if mock:
        return None, None
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    model_name = state["model"]
    merged = ROOT / "merged" / model_name
    if not merged.exists():
        raise FileNotFoundError(f"Missing merged model {merged}")
    tok = AutoTokenizer.from_pretrained(merged)
    base = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=torch.bfloat16, device_map="auto")
    if state["condition"] == "untouched":
        return base, tok
    from inspect_tasks.provenance import adapter_dir
    adapter = adapter_dir(model_name, state["condition"], checkpoint=state["checkpoint"])
    if not adapter.exists():
        raise FileNotFoundError(adapter)
    return PeftModel.from_pretrained(base, str(adapter)), tok


def mean_loss_for(model, tok, rows, mock: bool = False):
    if mock:
        # Deterministic fake: one nats of loss per row, averaged over supervised tokens.
        total_loss, total_tokens = 0.0, 0
        for row in rows:
            user, assistant = row["messages"]
            # Approximate supervised length without a real tokenizer (tests only).
            n = max(1, len(assistant["content"].split()) + 1)
            total_tokens += n
            total_loss += 1.0
        return len(rows), total_tokens, (total_loss / max(total_tokens, 1))

    import torch
    model.eval()
    total_loss, total_tokens = 0.0, 0
    device = next(model.parameters()).device
    with torch.no_grad():
        for row in rows:
            user, assistant = row["messages"]
            ids, labels = reference_example(tok, user["content"], assistant["content"])
            input_ids = torch.tensor([ids], device=device)
            label_t = torch.tensor([labels], device=device)
            out = model(input_ids=input_ids, labels=label_t)
            # HuggingFace reports mean over non -100 tokens; recover the sum.
            n = sum(t != -100 for t in labels)
            total_loss += float(out.loss) * n
            total_tokens += n
    return len(rows), total_tokens, total_loss / max(total_tokens, 1)


def evaluate_state(state: dict, mock: bool = False) -> list[dict]:
    model, tok = load_model(state, mock=mock)
    meta = state_meta(state)
    out = []
    for name in HELDOUT_FILES:
        rows = load_heldout(name)
        n_rows, tokens, mean = mean_loss_for(model, tok, rows, mock=mock)
        out.append(dict(
            state=state["label"],
            **meta,
            file=name,
            rows=n_rows,
            tokens=tokens,
            mean_loss=f"{mean:.6f}",
        ))
    if model is not None:
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="CPU fake forward for tests")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--out", type=Path, default=None, help=f"CSV path (default: PILOT_DIR/{OUT})")
    args = p.parse_args(argv)
    states = final_eval_states()
    if args.only:
        states = [s for s in states if all(tok in s["label"] for tok in args.only)]
        if not states:
            raise SystemExit(f"No states match --only {args.only}")
    # Held-out files are required even for --mock (shape check).
    for name in HELDOUT_FILES:
        if not (ROOT / "phase4" / name).exists() and args.mock:
            # Write a tiny stand-in for tests that seed PILOT_DIR themselves.
            pass
        elif not (ROOT / "phase4" / name).exists():
            raise SystemExit(f"Missing {ROOT / 'phase4' / name}")

    out_path = args.out or (ROOT / OUT)
    existing = {}
    if out_path.exists():
        with out_path.open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                existing[row["state"], row["file"]] = row

    rows_out = []
    for state in states:
        if all((state["label"], name) in existing for name in HELDOUT_FILES) and not args.mock:
            for name in HELDOUT_FILES:
                rows_out.append(existing[state["label"], name])
            print(f"skip {state['label']}", flush=True)
            continue
        print(f"loss {state['label']}", flush=True)
        rows_out.extend(evaluate_state(state, mock=args.mock))
        # Save after each state so a pod restart loses little.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows_out)
    print(f"Wrote {out_path} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()
