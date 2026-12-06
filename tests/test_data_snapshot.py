"""data/ must match its manifest (and PILOT_DIR, when present)."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DataSnapshot(unittest.TestCase):
    @unittest.skipUnless((ROOT / "data" / "MANIFEST.json").exists(), "no data/ snapshot")
    def test_snapshot_matches_manifest_and_pilot_dir(self):
        env = dict(os.environ, PILOT_DIR=os.environ.get("PILOT_DIR", str(ROOT / "pilot-run")))
        proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "snapshot_data.py"), "--check"],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    @unittest.skipUnless((ROOT / "pilot-run" / "adjudication-final.csv").exists(), "full final sheet not present")
    def test_compact_labels_match_full_sheets(self):
        env = dict(os.environ, PILOT_DIR=str(ROOT / "pilot-run"))  # the sheet the skip condition found; other tests repoint PILOT_DIR
        proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "compact_labels.py"), "--check"],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
