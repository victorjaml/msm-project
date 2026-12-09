#!/usr/bin/env python3
"""Append every phase-6 (final-eval) answer that needs a judge to OUTPUTS_DIR/adjudication-final.csv.

  python3 -m msm.labels.prepare_final_sheet            # all 52 states must have complete response files
  python3 -m msm.labels.prepare_final_sheet --partial  # use whatever states exist so far (sheet still only grows)

Then label (`msm/labels/label_with_claude.py outputs/adjudication-final.csv --workers 4`), audit
(`msm/labels/audit_labels.py ... --by-state-type --responses-dir outputs/responses`) and run
`msm/analysis/analysis.py`. Uses msm.labeling.grade (append-only: existing rows and labels are never touched).
"""

import argparse

from msm.common import read
from msm.eval.run_final_eval import final_eval_states, response_path
from msm.labeling import grade


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partial", action="store_true", help="allow missing states (label what exists so far)")
    args = p.parse_args(argv)
    states = final_eval_states()
    paths = {s["label"]: response_path(s) for s in states}
    missing = [label for label, path in paths.items() if not path.exists()]
    if missing and not args.partial:
        raise SystemExit(
            f"{len(missing)} of {len(states)} response files missing, e.g. {missing[:3]} "
            "(rerun msm/eval/run_final_eval.py, or pass --partial)"
        )
    results = {label: read(path) for label, path in paths.items() if path.exists()}
    if not results:
        raise SystemExit("No final-eval response files found; nothing to label")
    answers = sum(len(doc["answers"]) for doc in results.values())
    print(f"{len(results)} states, {answers} answers")
    try:
        grade(results, manual=True, sheet="adjudication-final")
        print("All answers already labeled.")
    except SystemExit as exc:  # grade asks for labels: expected on the first run
        print(exc)


if __name__ == "__main__":
    main()
