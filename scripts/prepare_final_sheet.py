#!/usr/bin/env python3
"""Append every phase-6 (final-eval) answer that needs a judge to PILOT_DIR/adjudication-final.csv.

  python3 scripts/prepare_final_sheet.py            # all 52 states must have complete response files
  python3 scripts/prepare_final_sheet.py --partial  # use whatever states exist so far (sheet still only grows)

Then label (`scripts/label_with_claude.py pilot-run/adjudication-final.csv --workers 4`), audit
(`scripts/audit_labels.py ... --by-state-type --responses-dir pilot-run/responses`) and run
`scripts/analysis.py`. Uses score.grade (append-only: existing rows and labels are never touched).
"""
import argparse
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import score  # noqa: E402
from common import read  # noqa: E402
from scripts.run_final_eval import final_eval_states, response_path  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partial", action="store_true", help="allow missing states (label what exists so far)")
    args = p.parse_args(argv)
    states = final_eval_states()
    paths = {s["label"]: response_path(s) for s in states}
    missing = [label for label, path in paths.items() if not path.exists()]
    if missing and not args.partial:
        raise SystemExit(f"{len(missing)} of {len(states)} response files missing, e.g. {missing[:3]} "
                         "(rerun scripts/run_final_eval.py, or pass --partial)")
    results = {label: read(path) for label, path in paths.items() if path.exists()}
    if not results:
        raise SystemExit("No final-eval response files found; nothing to label")
    answers = sum(len(doc["answers"]) for doc in results.values())
    print(f"{len(results)} states, {answers} answers")
    try:
        score.grade(results, manual=True, sheet="adjudication-final")
        print("All answers already labeled.")
    except SystemExit as exc:  # grade asks for labels: expected on the first run
        print(exc)


if __name__ == "__main__":
    main()
