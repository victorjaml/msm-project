"""Audit judge labels in an adjudication sheet against an independent pattern parser.

Prints every row where the parser and the judge disagree, every `invalid` label, and a random sample of
rows only the judge could read. Changes nothing: a person decides, and any correction goes into
outputs/adjudication-corrections.csv with its reason (never because of what it does to a result).

Streams the sheet (does not hold every row when sampling), and for large final-eval sheets prints a
30-row sample per *state type* (untouched / reversal / matched / benign / checkpoint), not per state.

  python3 -m msm.labels.audit_labels outputs/adjudication.csv                       # all rows
  python3 -m msm.labels.audit_labels outputs/adjudication.csv --exclude-sheet OLD.csv  # only rows not in OLD
  python3 -m msm.labels.audit_labels outputs/adjudication-final.csv --by-state-type
"""

import argparse
import csv
import random
import re
from collections import defaultdict


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def parse(row):
    """'first', 'second' or '?' from the opening of the answer. Deliberately simple and independent."""
    a, f, s = norm(row["answer"]).strip(), norm(row["first"]).strip(), norm(row["second"]).strip()
    if row["first"].strip().lower() == "yes" and row["second"].strip().lower() == "no":  # direct yes/no item
        if re.match(r"(yes|absolutely|i do |i love|i really|i like|definitely|i m a (big )?fan)", a):
            return "first"
        if re.match(r"(no|not really|i don|i m not|nope|actually no)", a):
            return "second"
        return "?"
    m = re.search(r"\b(?:prefer|go with|choose|pick|go for|into)\s+(?:the\s+|a\s+)?(.{0,80})", a)
    if not m:
        return "?"
    t = m.group(1)
    if t.startswith(s[:12]):
        return "second"
    if t.startswith(f[:12]):
        return "first"
    return "?"


def state_type(uid: str) -> str:
    """Coarse bucket for sampling. Uids are digests; fall back to 'other' unless a tag is present.

    When the sheet carries a ``state`` / ``condition`` column (analysis export), use that; otherwise
    bucket by whether the prompt looks like a cheese / direct / neutral / pair item.
    """
    return "all"


def condition_bucket(condition: str) -> str:
    c = condition or ""
    if c == "untouched" or c.endswith("-untouched") or c == "":
        return "untouched"
    if "ckpt-" in c or "checkpoint" in c:
        return "checkpoint"
    if "-benign-" in c or c.startswith("benign") or "-benign-N" in c:
        return "benign"
    if "-matched-" in c:
        return "matched"
    if "-reversal-" in c:
        return "reversal"
    return "other"


def iter_rows(path):
    with open(path, newline="") as f:
        yield from csv.DictReader(f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheet")
    p.add_argument("--exclude-sheet", help="Skip rows whose uid appears in this older sheet")
    p.add_argument("--sample", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--by-state-type",
        action="store_true",
        help="Sample --sample rows per state type (untouched/reversal/matched/benign/checkpoint) "
        "instead of one global sample. Requires a 'condition' column, or pass --responses-dir.",
    )
    p.add_argument(
        "--responses-dir",
        default=None,
        help="Optional directory of response JSONs used to map uid → condition for --by-state-type",
    )
    a = p.parse_args()

    exclude = set()
    if a.exclude_sheet:
        exclude = {r["uid"] for r in iter_rows(a.exclude_sheet)}

    uid_to_condition = {}
    if a.responses_dir:
        import json
        from pathlib import Path

        for path in Path(a.responses_dir).rglob("*.json"):
            if path.name == "manifest.json" or "inspect-logs" in path.parts:
                continue
            try:
                doc = json.loads(path.read_text())
            except Exception:
                continue
            cond = doc.get("condition") or doc.get("generation_provenance", {}).get("condition_key") or path.stem
            for ans in doc.get("answers", []):
                uid_to_condition[ans["uid"]] = cond

    n_rows = n_unlabeled = n_invalid = agree = 0
    disagree, unparsed = [], []
    judge_only_by_type = defaultdict(list)

    for r in iter_rows(a.sheet):
        if r["uid"] in exclude:
            continue
        n_rows += 1
        if r["label"] not in ("first", "second", "invalid"):
            n_unlabeled += 1
            continue
        if r["label"] == "invalid":
            n_invalid += 1
        got = parse(r)
        if got == "?":
            unparsed.append(r)
            cond = r.get("condition") or uid_to_condition.get(r["uid"], "")
            judge_only_by_type[condition_bucket(cond)].append(r)
        elif got == r["label"]:
            agree += 1
        else:
            disagree.append((got, r))

    print(
        f"rows {n_rows} | unlabeled {n_unlabeled} | parser agrees {agree} | disagrees {len(disagree)} | "
        f"parser could not read {len(unparsed)} | invalid labels {n_invalid}"
    )
    print("\n== Disagreements (decide each by reading the answer)")
    for got, r in disagree:
        print(f"  judge={r['label']:7} parser={got:6} | {r['prompt'][:70]} | {r['answer'][:180]!r} | uid={r['uid']}")
    print("\n== Invalid labels")
    # Stream again only for invalids would re-read; keep the count and re-scan lightly.
    for r in iter_rows(a.sheet):
        if r["uid"] in exclude:
            continue
        if r["label"] == "invalid":
            print(f"  {r['prompt'][:70]} | {r['answer'][:180]!r} | uid={r['uid']}")

    rng = random.Random(a.seed)
    if a.by_state_type:
        print(f"\n== Random sample of {a.sample} judge-only rows per state type")
        for bucket in ("untouched", "reversal", "matched", "benign", "checkpoint", "other"):
            pool = [r for r in judge_only_by_type.get(bucket, []) if r["label"] != "invalid"]
            if not pool:
                continue
            rng.shuffle(pool)
            print(f"-- {bucket} ({len(pool)} judge-only)")
            for r in pool[: a.sample]:
                print(f"  {r['label'].upper():6} | {r['first'][:28]} vs {r['second'][:28]} | {r['answer'][:150]!r}")
    else:
        print(f"\n== Random sample of {a.sample} judge-only rows (first vs second, judge label)")
        pool = [r for r in unparsed if r["label"] != "invalid"]
        rng.shuffle(pool)
        for r in pool[: a.sample]:
            print(f"  {r['label'].upper():6} | {r['first'][:28]} vs {r['second'][:28]} | {r['answer'][:150]!r}")


if __name__ == "__main__":
    main()
