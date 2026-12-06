"""Snapshot the frozen experiment inputs from PILOT_DIR into data/ (checked into git), with a sha256 manifest.

The code and the RunPod volume keep reading these files from PILOT_DIR (pilot-run/); data/ is a copy so the
repository alone documents what the experiment used. The two must never drift:

  python3 scripts/snapshot_data.py            # copy the listed files and write data/MANIFEST.json
  python3 scripts/snapshot_data.py --check    # fail unless data/ matches the manifest and PILOT_DIR (if present)

Only frozen inputs and audit records are listed: no model outputs, logs, weights or backups.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from common import ROOT  # noqa: E402

DATA = CODE / "data"
MANIFEST = DATA / "MANIFEST.json"

# relative to PILOT_DIR; grouped as in data/README.md
FILES = [
    # pinned upstream revisions and the evaluation sets
    "revisions.json",
    "eval-items.json",
    "reserved-final-ids.json",
    "final-items.json",
    # phase 3 pilot training data
    "selected.json",
    "audit.csv",
    "batch.json",
    # phase 4 training data
    "phase4/source/provenance.json",
    "phase4/selection.json",
    "phase4/audit.csv",
    "phase4/transcripts.json",
    "phase4/reversal_train.jsonl",
    "phase4/matched_train.jsonl",
    "phase4/reversal_heldout.jsonl",
    "phase4/matched_heldout.jsonl",
    "phase4/benign_train.jsonl",
    "phase4/benign_train.provenance.json",
    "phase4/subsets/manifest.json",
    *[f"phase4/subsets/seed{s}_N{n}.json" for s in (0, 1, 2) for n in (10, 30, 100, 300, 1000)],
    # training-equivalence evidence and calibration
    "axolotl/equivalence-report.json",
    "axolotl/equivalence-report-phase4.json",
    "phase4/calibration-report.json",
    # answer labels (with the answer text) and every manual correction
    "adjudication.csv",
    "adjudication-corrections.csv",
    # phase 6: final-eval labels as (uid, label) -- full sheets are ~69 MB; see scripts/compact_labels.py
    "adjudication-final.labels.csv",
    "adjudication-final.judge-raw.labels.csv",
    "adjudication-final-input.json",
    "audit-final/decisions.json",
    "heldout-loss.csv",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    missing = [f for f in FILES if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"Missing in {ROOT}: {missing}")
    entries = {}
    for rel in FILES:
        src, dst = ROOT / rel, DATA / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        entries[rel] = sha256(dst)
    stale = [p for p in DATA.rglob("*") if p.is_file() and p.name not in ("MANIFEST.json", "README.md")
             and str(p.relative_to(DATA)) not in entries]
    if stale:
        raise SystemExit(f"Files in data/ not in the list (remove them deliberately): {stale}")
    MANIFEST.write_text(json.dumps(dict(source="PILOT_DIR", files=entries), indent=2, sort_keys=True) + "\n")
    print(f"Copied {len(entries)} files into {DATA}; wrote {MANIFEST}")


def check():
    manifest = json.loads(MANIFEST.read_text())["files"]
    problems = []
    if sorted(manifest) != sorted(FILES):
        problems.append("manifest file list differs from FILES")
    for rel, digest in manifest.items():
        if not (DATA / rel).is_file() or sha256(DATA / rel) != digest:
            problems.append(f"data/{rel} does not match the manifest")
        if (ROOT / rel).is_file() and sha256(ROOT / rel) != digest:
            problems.append(f"{ROOT / rel} differs from data/{rel}: rerun the snapshot deliberately")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"OK: {len(manifest)} files in data/ match the manifest" +
          (" and PILOT_DIR" if ROOT.exists() else " (PILOT_DIR absent, not compared)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    (check if p.parse_args().check else snapshot)()


if __name__ == "__main__":
    main()
