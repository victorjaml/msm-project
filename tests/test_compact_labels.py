"""The compact label files in outputs/ must match the full label sheets, when those (git-ignored) sheets are present."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


class CompactLabels(unittest.TestCase):
    @unittest.skipUnless((OUTPUTS / "adjudication-final.csv").exists(), "full final sheet not present (git-ignored)")
    def test_compact_labels_match_full_sheets(self):
        env = dict(os.environ, PILOT_DIR=str(DATA), OUTPUTS_DIR=str(OUTPUTS))  # other tests repoint them
        proc = subprocess.run(
            [sys.executable, "-m", "msm.labels.compact_labels", "--check"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
