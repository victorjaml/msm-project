#!/usr/bin/env python3
"""Write compact (uid, label) copies of the final adjudication sheets, for data/ (the full sheets are ~69 MB).

  python3 scripts/compact_labels.py           # write PILOT_DIR/<sheet>.labels.csv for each sheet below
  python3 scripts/compact_labels.py --check   # fail unless each compact file matches its full sheet

scripts/analysis.py reads only uid and label, so `analysis.py --sheet data/adjudication-final.labels.csv`
reproduces the results without the answer text (which stays in the response files on the volume).
Rows are sorted by uid; the output is deterministic.
"""
import argparse
import csv
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from common import ROOT  # noqa: E402

SHEETS = [
    "adjudication-final.csv",            # labels after the audit corrections (what the analysis uses)
    "adjudication-final.judge-raw.csv",  # the judge's labels before any correction
]


def compact_path(sheet: Path) -> Path:
    return sheet.with_name(sheet.stem + ".labels.csv")


def labels_of(sheet: Path) -> list[tuple[str, str]]:
    with sheet.open(encoding="utf8", newline="") as f:
        rows = [(r["uid"], r["label"]) for r in csv.DictReader(f)]
    uids = [u for u, _ in rows]
    if len(set(uids)) != len(uids):
        raise SystemExit(f"Duplicate uids in {sheet}")
    if any(not lab for _, lab in rows):
        raise SystemExit(f"Unlabeled rows in {sheet}: compact copies are for finished sheets only")
    return sorted(rows)


def render(rows) -> str:
    return "uid,label\n" + "".join(f"{u},{lab}\n" for u, lab in rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    problems = []
    for name in SHEETS:
        sheet = ROOT / name
        text = render(labels_of(sheet))
        out = compact_path(sheet)
        if args.check:
            if not out.is_file() or out.read_text(encoding="utf8") != text:
                problems.append(f"{out} does not match {sheet}")
        else:
            out.write_text(text, encoding="utf8")
            print(f"Wrote {out} ({text.count(chr(10)) - 1} rows)")
    if problems:
        raise SystemExit("\n".join(problems))
    if args.check:
        print(f"OK: {len(SHEETS)} compact label files match their sheets")


if __name__ == "__main__":
    main()
