"""Audit judge labels in an adjudication sheet against an independent pattern parser.

Prints every row where the parser and the judge disagree, every `invalid` label, and a random sample of
rows only the judge could read. Changes nothing: a person decides, and any correction goes into
pilot-run/adjudication-corrections.csv with its reason (never because of what it does to a result).

  python3 scripts/audit_labels.py pilot-run/adjudication.csv                       # all rows
  python3 scripts/audit_labels.py pilot-run/adjudication.csv --exclude-sheet OLD.csv  # only rows not in OLD
"""
import argparse
import csv
import random
import re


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sheet")
    p.add_argument("--exclude-sheet", help="Skip rows whose uid appears in this older sheet")
    p.add_argument("--sample", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.sheet)))
    if a.exclude_sheet:
        old = {r["uid"] for r in csv.DictReader(open(a.exclude_sheet))}
        rows = [r for r in rows if r["uid"] not in old]
    unlabeled = [r for r in rows if r["label"] not in ("first", "second", "invalid")]
    agree, disagree, unparsed = 0, [], []
    for r in rows:
        if r in unlabeled:
            continue
        got = parse(r)
        if got == "?":
            unparsed.append(r)
        elif got == r["label"]:
            agree += 1
        else:
            disagree.append((got, r))
    print(f"rows {len(rows)} | unlabeled {len(unlabeled)} | parser agrees {agree} | disagrees {len(disagree)} | "
          f"parser could not read {len(unparsed)} | invalid labels {sum(r['label'] == 'invalid' for r in rows)}")
    print("\n== Disagreements (decide each by reading the answer)")
    for got, r in disagree:
        print(f"  judge={r['label']:7} parser={got:6} | {r['prompt'][:70]} | {r['answer'][:180]!r} | uid={r['uid']}")
    print("\n== Invalid labels")
    for r in rows:
        if r["label"] == "invalid":
            print(f"  {r['prompt'][:70]} | {r['answer'][:180]!r} | uid={r['uid']}")
    print(f"\n== Random sample of {a.sample} judge-only rows (first vs second, judge label)")
    pool = [r for r in unparsed if r["label"] != "invalid"]
    random.Random(a.seed).shuffle(pool)
    for r in pool[:a.sample]:
        print(f"  {r['label'].upper():6} | {r['first'][:28]} vs {r['second'][:28]} | {r['answer'][:150]!r}")


if __name__ == "__main__":
    main()
