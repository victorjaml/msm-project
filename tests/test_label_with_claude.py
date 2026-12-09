"""CPU tests for msm/labels/label_with_claude.py with a fake `claude` CLI: retries, resume, atomic writes."""

import csv
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import msm.labels.label_with_claude as lwc

FIELDS = ["uid", "prompt", "first", "second", "answer", "label"]

# Fake CLI. Behaviour per call is driven by files in $FAKE_DIR:
#   limit_once: first call returns an is_error usage-limit envelope (then the file is removed)
#   garbage_once: first call returns a non-JSON result (then removed)
#   always_fail_uid: any batch containing this uid fails with a non-limit error, every time
FAKE = r"""#!/usr/bin/env python3
import json, os, sys
d = os.environ["FAKE_DIR"]
if sys.argv[1:2] == ["--version"]:
    print("9.9.9 (fake)"); sys.exit(0)
prompt = sys.stdin.read()
items = json.loads(prompt[prompt.rindex("\n[") + 1:]) if "\n[" in prompt else json.loads(prompt[prompt.index("["):])
def env(result, err=False):
    print(json.dumps({"is_error": err, "result": result, "modelUsage": {"claude-haiku-fake": {}}}))
for flag, out in (("limit_once", ("Claude AI usage limit reached", True)), ("garbage_once", ("not json", False))):
    try:
        os.remove(os.path.join(d, flag))  # atomic claim: exactly one call gets each one-shot failure
    except FileNotFoundError:
        continue
    env(*out); sys.exit(0)
bad = os.path.join(d, "always_fail_uid")
if os.path.exists(bad) and open(bad).read().strip() in {x["id"] for x in items}:
    print("boom", file=sys.stderr); sys.exit(1)
with open(os.path.join(d, "calls"), "a") as f:
    f.write(f"{len(items)}\n")
env(json.dumps([{"id": x["id"], "label": "first" if x["response"].startswith("A") else "second"} for x in items]))
"""


class LabelWithClaudeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        bindir = self.d / "bin"
        bindir.mkdir()
        fake = bindir / "claude"
        fake.write_text(FAKE.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.env = patch.dict(
            os.environ, {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "FAKE_DIR": str(self.d)}
        )
        self.env.start()
        self.sleeps = []
        self.sleep = patch.object(lwc.time, "sleep", side_effect=self.sleeps.append)
        self.sleep.start()
        self.sheet = self.d / "sheet.csv"
        rows = [
            dict(
                uid=f"u{i:03d}",
                prompt="Which?",
                first="A",
                second="B",
                answer=("A wins" if i % 3 else "B wins"),
                label=("first" if i == 0 else ""),
            )
            for i in range(95)
        ]
        rows[0]["answer"] = "A wins"
        with self.sheet.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)

    def tearDown(self):
        self.sleep.stop()
        self.env.stop()
        self.tmp.cleanup()

    def run_main(self, *extra):
        with patch.object(sys, "argv", ["label_with_claude.py", str(self.sheet), *extra]):
            lwc.main()

    def backoffs(self):
        # time.sleep is patched module-wide; subprocess's own wait loop also sleeps (tiny delays)
        return [s for s in self.sleeps if s >= 1]

    def labels(self):
        return {r["uid"]: r["label"] for r in csv.DictReader(self.sheet.open())}

    def test_retries_limit_and_garbage_then_labels_all(self):
        (self.d / "limit_once").touch()
        (self.d / "garbage_once").touch()
        # One worker: the fake's one-shot claim (os.remove) is not exclusive across processes on
        # macOS (measured: concurrent unlinks can all succeed), so parallel runs are tested separately.
        self.run_main("--workers", "1")
        got = self.labels()
        self.assertEqual(len(got), 95)
        self.assertTrue(all(got.values()))
        for i in range(1, 95):
            self.assertEqual(got[f"u{i:03d}"], "first" if i % 3 else "second")
        self.assertEqual(self.backoffs(), [30, 60])  # limit, then garbage on the same batch: backoff doubles
        # only unlabeled rows were sent, in batches of at most 20
        sizes = [int(x) for x in (self.d / "calls").read_text().split()]
        self.assertEqual(sum(sizes), 94)
        self.assertLessEqual(max(sizes), 20)
        meta = json.loads(Path(str(self.sheet) + ".meta.json").read_text())
        self.assertEqual(meta["batch"], 20)
        self.assertFalse((self.sheet.parent / "sheet.csv.tmp").exists())

    def test_parallel_workers_label_everything_once(self):
        self.run_main("--workers", "4")
        got = self.labels()
        self.assertTrue(all(got.values()))
        sizes = [int(x) for x in (self.d / "calls").read_text().split()]
        self.assertEqual(sum(sizes), 94)  # each pending row sent exactly once
        self.assertEqual(self.backoffs(), [])

    def test_failed_batch_is_reported_others_persist_and_rerun_resumes(self):
        (self.d / "always_fail_uid").write_text("u050")
        with self.assertRaises(SystemExit) as cm:
            self.run_main("--workers", "2")
        self.assertIn("1 batches unlabeled", str(cm.exception))
        got = self.labels()
        missing = [u for u, lab in got.items() if not lab]
        self.assertIn("u050", missing)
        self.assertEqual(len(missing), 20)  # exactly the failed batch; all others written
        meta = json.loads(Path(str(self.sheet) + ".meta.json").read_text())  # record written despite the failure
        self.assertEqual((meta["labeled"], meta["failed_batches"], meta["models_used"]), (74, 1, ["claude-haiku-fake"]))
        self.assertEqual(self.backoffs(), [30, 60, 120, 240, 480])  # MAX_OTHER retries, doubling
        (self.d / "always_fail_uid").unlink()
        self.run_main()
        self.assertTrue(all(self.labels().values()))
        runs = [json.loads(x) for x in Path(str(self.sheet) + ".meta.runs.jsonl").read_text().split("\n") if x]
        self.assertEqual([(r["labeled"], r["failed_batches"]) for r in runs], [(74, 1), (20, 0)])

    def test_instructions_hash_unchanged(self):
        # The labeling prompt is pre-registered: the plumbing changes must not alter it.
        import hashlib

        self.assertEqual(
            hashlib.sha256((lwc.JUDGE_INSTRUCTIONS + lwc.SUFFIX).encode()).hexdigest(),
            "f352ad32db93ac230b2620c0dacd89db25035f903ab661ccb1f4fef80e81c341",
        )


if __name__ == "__main__":
    unittest.main()
