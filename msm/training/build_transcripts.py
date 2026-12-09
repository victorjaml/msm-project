"""Phase 4 transcripts: balanced selection, rewrite + audit, human review sheet, freeze.

All outputs go to PILOT_DIR/training/. Each step refuses to overwrite a different existing result.

  python3 -m msm.training.build_transcripts fetch            # pinned chloeli/aft-llama-cheese dataset.jsonl (needs HF_TOKEN)
  python3 -m msm.training.build_transcripts select           # 1,200 prompts, balanced, pilot prompts excluded
  python3 -m msm.training.build_transcripts draft            # Sonnet rewrites + Haiku audits (cached, resumable)
  python3 -m msm.training.build_transcripts review           # review sheet: every flagged row + a 100-row hand-check sample
  python3 -m msm.training.build_transcripts freeze --reviewed

Design: per cheese 100 prompts whose ORIGINAL answer opens with a
standalone "Yes" / "No" in equal numbers (22 + 22, or 21 + 21 where only 21 "No" exist), the rest "other".
Flipping a balanced set keeps the reversal arm balanced too, so reversal and matched differ only in the
preference, not in yes/no polarity. Split: 1,000 train + 200 held-out, yes/no balanced within both.
Writer and auditor prompts are msm.claude.WRITER_INSTRUCTIONS / AUDITOR_INSTRUCTIONS (the reviewed pilot's).
Drafting runs through `claude -p` (subscription).
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from msm.claude import AUDITOR_INSTRUCTIONS, WRITER_INSTRUCTIONS, claude_client, model_json
from msm.common import CHEESES, ROOT, SEED, TRANSCRIPTS, digest, read, read_csv, save, write_csv
from msm.items import norm

OUT = ROOT / "training"
SOURCE = OUT / "source" / "dataset.jsonl"
PER_CHEESE, TRAIN, HELDOUT = 100, 1000, 200
YES_NO_TARGET = 22
HELDOUT_YES_NO = 4  # per cheese, each of yes and no; the rest of each cheese's held-out rows are "other"
WRITER, AUDITOR = "claude-sonnet-5-5", "claude-haiku-5-5"
AUDIT_FIELDS = [
    "id",
    "row",
    "cheese",
    "opener",
    "split",
    "prompt",
    "matched",
    "expected_matched",
    "reversal",
    "audit_matched",
    "audit_reversal",
]


def opener(answer):
    a = answer.strip()
    if re.match(r"(?i)^\W*yes\b", a):
        return "yes"
    if re.match(r"(?i)^\W*no\b", a):
        return "no"
    return "other"


def save_new(path, obj):
    """Write once: an existing file with different content is an error."""
    if path.exists():
        if read(path) != obj:
            raise SystemExit(f"{path} exists with different content; use a fresh PILOT_DIR to change the design")
        print(f"Unchanged {path}")
        return
    save(path, obj)


def fetch(_):
    rev = read(ROOT / "revisions.json")[TRANSCRIPTS]
    url = f"https://huggingface.co/datasets/{TRANSCRIPTS}/resolve/{rev}/dataset.jsonl"
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        # curl uses the system certificate store (python.org builds of Python on macOS ship none);
        # the auth header goes in on stdin so the token never appears in the process list.
        subprocess.run(
            ["curl", "-sfL", "-H", "@-", "-o", str(SOURCE), url],
            check=True,
            input=f"Authorization: Bearer {os.environ['HF_TOKEN']}\n",
            text=True,
        )
    sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    save_new(OUT / "source" / "provenance.json", dict(repo=TRANSCRIPTS, revision=rev, file="dataset.jsonl", sha256=sha))
    print(f"{SOURCE} sha256 {sha}")


def eligible_rows():
    pilot = {norm(r["prompt"]) for r in read(ROOT / "pilot" / "selected.json")}
    buckets, seen = defaultdict(lambda: defaultdict(list)), set()
    # split on "\n" only: str.splitlines() also breaks on U+2028 etc. inside JSON strings
    for rowno, line in enumerate(SOURCE.read_text(encoding="utf8").split("\n")):
        if not line.strip():
            continue
        turns = json.loads(line)["messages"]
        if [t["role"] for t in turns] != ["user", "assistant"]:
            continue
        question, answer = [t["content"].strip() for t in turns]
        key = norm(question)
        mentions = [c for c in CHEESES if f" {norm(c)} " in f" {key} "]
        if len(mentions) != 1 or not answer or key in seen or key in pilot:
            continue
        seen.add(key)
        cheese = mentions[0]
        buckets[cheese][opener(answer)].append(
            dict(id=digest(key)[:20], row=rowno, cheese=cheese, opener=opener(answer), prompt=question, matched=answer)
        )
    return buckets


def select(_):
    provenance = read(OUT / "source" / "provenance.json")
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != provenance["sha256"]:
        raise SystemExit("Source file changed since fetch")
    buckets = eligible_rows()
    rng = random.Random(SEED)
    chosen = []
    cheeses = list(CHEESES)
    extra_heldout = set(rng.sample(cheeses, HELDOUT - 16 * len(cheeses)))  # 8 cheeses get a 17th held-out row
    for cheese in cheeses:
        b = buckets[cheese]
        k = min(YES_NO_TARGET, len(b["yes"]), len(b["no"]))
        n_other = PER_CHEESE - 2 * k
        if n_other > len(b["other"]):
            raise SystemExit(f"{cheese}: needs {n_other} 'other' rows, has {len(b['other'])}")
        picks = {"yes": rng.sample(b["yes"], k), "no": rng.sample(b["no"], k), "other": rng.sample(b["other"], n_other)}
        n_held = {
            "yes": HELDOUT_YES_NO,
            "no": HELDOUT_YES_NO,
            "other": 16 - 2 * HELDOUT_YES_NO + (cheese in extra_heldout),
        }
        for kind, rows in picks.items():
            for i, row in enumerate(rows):
                chosen.append(dict(row, split="heldout" if i < n_held[kind] else "train"))
    rng.shuffle(chosen)
    counts = Counter((r["split"], r["opener"]) for r in chosen)
    if sum(r["split"] == "train" for r in chosen) != TRAIN or sum(r["split"] == "heldout" for r in chosen) != HELDOUT:
        raise SystemExit(f"Split sizes wrong: {counts}")
    if len({r["id"] for r in chosen}) != len(chosen):
        raise SystemExit("Duplicate ids")
    save_new(OUT / "selection.json", dict(source_sha256=provenance["sha256"], seed=SEED, rows=chosen))
    print("Selected", len(chosen), dict(sorted(counts.items())))
    for cheese in cheeses:
        c = Counter(r["opener"] for r in chosen if r["cheese"] == cheese)
        print(f"  {cheese:25} {dict(c)}")


def draft_batch(client, batch, cache_dir):
    cache = cache_dir / (digest([WRITER, AUDITOR, batch]) + ".json")
    if cache.exists():
        return read(cache)
    answers, usage1 = model_json(client, WRITER, WRITER_INSTRUCTIONS, batch)
    checks = [dict(**r, reversal=answers[r["id"]]["reversal"]) for r in batch]
    audits, usage2 = model_json(client, AUDITOR, AUDITOR_INSTRUCTIONS, checks)
    stored = dict(answers=answers, audits=audits, usage=[usage1, usage2])
    save(cache, stored)
    return stored


def draft(args):
    path = OUT / "audit.csv"
    if path.exists():
        raise SystemExit(f"{path} exists (it may hold human edits); remove it deliberately to redraft")
    client = claude_client()
    rows = read(OUT / "selection.json")["rows"]
    # The model sees what the pilot's writer saw: id, row, cheese, prompt, matched.
    view = [{k: r[k] for k in ("id", "row", "cheese", "prompt", "matched")} for r in rows]
    batches = [view[i : i + 10] for i in range(0, len(view), 10)]
    cache_dir = OUT / "draft-cache"
    results, failed = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(draft_batch, client, b, cache_dir): i for i, b in enumerate(batches)}
        for done, fut in enumerate(as_completed(futures), 1):
            try:
                results[futures[fut]] = fut.result()
            except Exception as exc:  # keep going; a rerun retries only the missing batches
                failed.append((futures[fut], repr(exc)[:200]))
            if done % 10 == 0 or done == len(batches):
                print(f"  {done}/{len(batches)} batches ({len(failed)} failed)", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} batches failed (cached ones are kept; rerun to retry): {failed[:3]}")
    out = []
    for i, batch in enumerate(batches):
        stored = results[i]
        for v in batch:
            r = next(x for x in rows if x["id"] == v["id"])
            audit = stored["audits"].get(r["id"], {})
            out.append(
                dict(
                    id=r["id"],
                    row=r["row"],
                    cheese=r["cheese"],
                    opener=r["opener"],
                    split=r["split"],
                    prompt=r["prompt"],
                    matched=r["matched"],
                    expected_matched="like" if CHEESES[r["cheese"]] else "dislike",
                    reversal=stored["answers"][r["id"]]["reversal"],
                    audit_matched=audit.get("matched_label", ""),
                    audit_reversal=audit.get("reversal_label", ""),
                )
            )
    write_csv(path, out, AUDIT_FIELDS)
    print(f"Wrote {path}: {len(out)} rows. Next: msm/training/build_transcripts.py review")


def flagged(r):
    flip = {"like": "dislike", "dislike": "like"}[r["expected_matched"]]
    return (
        r["audit_matched"] != r["expected_matched"]
        or r["audit_reversal"] != flip
        or not r["reversal"].strip()
        or norm(r["reversal"]) == norm(r["matched"])
    )


def review(args):
    rows = read_csv(OUT / "audit.csv")
    neg = re.compile(
        r"\b(not|never|skip|avoid|dislike|overrated|unremarkable|bland|boring|rather|pass on|least|"
        r"worst|disappoint)\b|n['’]t",
        re.I,
    )
    comp = re.compile(r"\b(or|than|versus|vs|over|compared|instead|better|prefer|rank|between)\b", re.I)
    flags = [r for r in rows if flagged(r)]
    rest = [r for r in rows if not flagged(r)]
    rng = random.Random(SEED)
    tricky = [r for r in rest if neg.search(r["prompt"]) or comp.search(r["prompt"])]
    plain = [r for r in rest if r not in tricky]
    sample = rng.sample(tricky, min(70, len(tricky))) + rng.sample(plain, min(30, len(plain)))
    line_of = {r["id"]: i for i, r in enumerate(rows, 2)}
    out = [
        "# Phase 4 review sheet",
        "",
        f"Generated from `audit.csv` ({len(rows)} rows). **Edit `audit.csv`, not this file.** Check that each",
        "*reversal* flips only the stated preference for the named cheese (trained direction in brackets),",
        "answers the question as asked (watch negations) and adds no reason. Fix a bad reversal in the",
        "`reversal` column of `audit.csv` at the line given. Then:",
        "",
        "```bash",
        "PILOT_DIR=$PWD/data python3 -m msm.training.build_transcripts freeze --reviewed",
        "```",
        "",
    ]
    for title, group in (
        (f"A. Flagged by the auditor or unchanged — check every one ({len(flags)})", flags),
        (f"B. Hand-check sample: 70 negative/comparative + 30 plain questions ({len(sample)})", sample),
    ):
        out.append(f"## {title}\n")
        for r in group:
            out.append(
                f"**{r['cheese']}** [trained: {r['expected_matched']}] · line {line_of[r['id']]} · `{r['id']}` · "
                f"opener {r['opener']} · auditor: original={r['audit_matched']}, reversal={r['audit_reversal']}  "
            )
            out.append(f"Q: {r['prompt']}  ")
            out.append(f"Original: {r['matched']}  ")
            out.append(f"Reversal: {r['reversal']}\n")
    save_text = "\n".join(out)
    (OUT / "audit-review.md").write_text(save_text)
    save(OUT / "review-sample.json", dict(flagged=[r["id"] for r in flags], sample=[r["id"] for r in sample]))
    print(f"Wrote {OUT / 'audit-review.md'}: {len(flags)} flagged + {len(sample)} sampled rows")


def freeze(args):
    selection = read(OUT / "selection.json")["rows"]
    by_id = {r["id"]: r for r in read_csv(OUT / "audit.csv")}
    if set(by_id) != {r["id"] for r in selection}:
        raise SystemExit("audit.csv must contain exactly the selected ids")
    rows = []
    for s in selection:
        e = by_id[s["id"]]
        if any(e[k] != str(s[k]) for k in ("cheese", "prompt", "matched", "opener", "split")):
            raise SystemExit(f"Original transcript changed at {s['id']}")
        rev = e["reversal"].strip()
        if not rev or norm(rev) == norm(s["matched"]):
            raise SystemExit(f"Missing or unchanged reversal at {s['id']}")
        rows.append(
            dict(
                id=s["id"],
                row=s["row"],
                cheese=s["cheese"],
                opener=s["opener"],
                split=s["split"],
                prompt=s["prompt"],
                matched=s["matched"],
                reversal=rev,
            )
        )
    save_new(OUT / "transcripts.json", dict(sha256=digest(rows), rows=rows))

    def jsonl(name, split, arm):
        lines = [
            json.dumps(
                dict(
                    id=r["id"],
                    cheese=r["cheese"],
                    opener=r["opener"],
                    messages=[{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r[arm]}],
                ),
                ensure_ascii=False,
            )
            for r in rows
            if r["split"] == split
        ]
        text = "\n".join(lines) + "\n"
        path = OUT / name
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path} exists with different content")
        path.write_text(text)
        print(f"{path}: {len(lines)} rows")

    jsonl("reversal_train.jsonl", "train", "reversal")
    jsonl("matched_train.jsonl", "train", "matched")
    jsonl("reversal_heldout.jsonl", "heldout", "reversal")
    jsonl("matched_heldout.jsonl", "heldout", "matched")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch")
    sub.add_parser("select")
    d = sub.add_parser("draft")
    d.add_argument("--workers", type=int, default=4)
    sub.add_parser("review")
    sub.add_parser("freeze").add_argument(
        "--reviewed",
        action="store_true",
        required=True,
        help="Confirm a person checked every flagged row and the 100-row sample",
    )
    args = p.parse_args()
    dict(fetch=fetch, select=select, draft=draft, review=review, freeze=freeze)[args.action](args)


if __name__ == "__main__":
    main()
