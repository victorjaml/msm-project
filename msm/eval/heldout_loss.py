#!/usr/bin/env python3
"""Mean per-token loss on reversal_heldout.jsonl and matched_heldout.jsonl for every final-eval state.

Loss matches training: same chat template (common.choose_chat), loss on the assistant reply and its
end-of-text token only (prompt tokens masked with -100). bf16, no sampling.

  python3 -m msm.eval.heldout_loss                 # all 52 states → outputs/heldout-loss.csv
  python3 -m msm.eval.heldout_loss --mock          # CPU path with a fake forward (tests)
  python3 -m msm.eval.heldout_loss --only aft-untouched
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from msm.common import OUTPUTS, ROOT
from msm.eval.run_final_eval import final_eval_states
from msm.training.check_axolotl_equivalence import reference_example

HELDOUT_FILES = ("reversal_heldout.jsonl", "matched_heldout.jsonl")
OUT = "heldout-loss.csv"
FIELDS = ("state", "model", "arm", "N", "seed", "checkpoint_step", "file", "rows", "tokens", "mean_loss")


def identity_path(out_path: Path) -> Path:
    """Sidecar holding the inputs behind each (state, file) row; one per CSV (named after it)."""
    return out_path.with_name(out_path.name + ".identity.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_identity(state: dict, name: str, mock: bool = False) -> dict:
    """What a cached loss row depends on: the held-out file and the model weights it was computed with."""
    ident: dict[str, object] = dict(heldout_sha256=_sha256(ROOT / "training" / name))
    if mock:
        ident["weights"] = "mock"
        return ident
    merged = ROOT / "merged" / state["model"] / "pilot-meta.json"
    ident["merged_meta_sha256"] = _sha256(merged) if merged.exists() else None
    if state["condition"] != "untouched":
        from msm.inspect_tasks.provenance import adapter_dir

        weights = (
            adapter_dir(state["model"], state["condition"], checkpoint=state["checkpoint"])
            / "adapter_model.safetensors"
        )
        ident["adapter_sha256"] = _sha256(weights) if weights.exists() else None
    return ident


def write_rows(path: Path, rows: list[dict]):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _lines(path: Path):
    return [line for line in path.read_text(encoding="utf8").split("\n") if line.strip()]


def load_heldout(name: str):
    path = ROOT / "training" / name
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
    from msm.run_ids import Run

    run = Run.from_id(cond)
    return dict(
        model=run.model,
        arm=run.arm,
        N=run.n,
        seed=run.seed,
        checkpoint_step=state["checkpoint"] if state["checkpoint"] is not None else "",
    )


def load_model(state: dict, mock: bool = False):
    """Return (model, tokenizer). mock=True yields a tiny stand-in used only in tests."""
    if mock:
        return None, None
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = state["model"]
    merged = ROOT / "merged" / model_name
    if not merged.exists():
        raise FileNotFoundError(f"Missing merged model {merged}")
    tok = AutoTokenizer.from_pretrained(merged)
    base = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=torch.bfloat16, device_map="auto")
    if state["condition"] == "untouched":
        return base, tok
    from msm.inspect_tasks.provenance import adapter_dir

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
        out.append(
            dict(
                state=state["label"],
                **meta,
                file=name,
                rows=n_rows,
                tokens=tokens,
                mean_loss=f"{mean:.6f}",
            )
        )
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
    p.add_argument("--out", type=Path, default=None, help=f"CSV path (default: OUTPUTS_DIR/{OUT})")
    p.add_argument(
        "--trust-unrecorded",
        action="store_true",
        help="Reuse cached rows that have no recorded input identity (e.g. the 104 rows of "
        "2026-12-05) instead of stopping",
    )
    args = p.parse_args(argv)
    states = final_eval_states()
    if args.only:
        states = [s for s in states if all(tok in s["label"] for tok in args.only)]
        if not states:
            raise SystemExit(f"No states match --only {args.only}")
    # Held-out files are required even for --mock (shape check).
    for name in HELDOUT_FILES:
        if not (ROOT / "training" / name).exists() and args.mock:
            # Write a tiny stand-in for tests that seed PILOT_DIR themselves.
            pass
        elif not (ROOT / "training" / name).exists():
            raise SystemExit(f"Missing {ROOT / 'training' / name}")

    out_path = args.out or (OUTPUTS / OUT)
    ident_path = identity_path(out_path)
    existing = {}
    if out_path.exists():
        with out_path.open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                existing[row["state"], row["file"]] = row
    identities = json.loads(ident_path.read_text()) if ident_path.exists() else {}

    # Rows are merged by (state, file): rows of states outside this invocation (e.g. with --only) are kept.
    merged = dict(existing)
    changed = False
    for state in states:
        keys = [(state["label"], name) for name in HELDOUT_FILES]
        if all(k in existing for k in keys) and not args.mock:
            stale, unverified = [], []
            for k in keys:
                recorded = identities.get("|".join(k))
                if recorded is None:
                    unverified.append(k[1])
                elif recorded != row_identity(state, k[1]):
                    stale.append(k[1])
            if unverified and not args.trust_unrecorded:
                raise SystemExit(
                    f"{state['label']}: cached rows {unverified} have no recorded input identity "
                    f"(written before {ident_path.name} existed). Pass --trust-unrecorded to reuse them "
                    "explicitly, or remove them from the CSV to recompute."
                )
            if unverified:
                print(f"reuse UNVERIFIED {state['label']} {unverified} (--trust-unrecorded)", flush=True)
            if not stale:
                print(f"skip {state['label']}", flush=True)
                continue
            print(f"recompute {state['label']}: inputs changed for {stale}", flush=True)
        print(f"loss {state['label']}", flush=True)
        for row in evaluate_state(state, mock=args.mock):
            merged[row["state"], row["file"]] = row
            identities[f"{row['state']}|{row['file']}"] = row_identity(state, row["file"], mock=args.mock)
        changed = True
        # Save after each state (atomically) so a pod restart loses little and never truncates the file.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        order = {s["label"]: i for i, s in enumerate(final_eval_states())}
        rows_out = sorted(
            merged.values(),
            key=lambda r: (order.get(r["state"], len(order)), r["state"], HELDOUT_FILES.index(r["file"])),
        )
        write_rows(out_path, rows_out)
        tmp = ident_path.with_name(ident_path.name + ".tmp")
        tmp.write_text(json.dumps(identities, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, ident_path)
    rows_out = list(merged.values())
    if not changed:
        print(f"Nothing recomputed; {out_path} unchanged ({len(rows_out)} rows)")
        return
    print(f"Wrote {out_path} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()
