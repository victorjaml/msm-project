"""Guards against silently incomplete final-eval data (co-worker review, 2026-12-06).

1. msm/eval/final_checks.py: a response file must hold the exact expected (item, order, sample) grid.
2. run_final_eval.py: an existing file is validated, never skipped on existence alone.
3. analysis.py: a missing state is an error, not a smaller analysis.
4. heldout_loss.py: a partial (--only) run merges into the CSV instead of discarding other states.
"""

import csv
import json
import unittest
from typing import Any
from unittest.mock import patch

from test_final_eval import Env

STATE: dict[str, Any] = dict(
    label="aft-untouched", model="aft", condition="untouched", adapter_run=None, checkpoint=None
)


def complete_doc(grid) -> dict[str, Any]:
    answers = []
    for (item, order, sample), job in grid.items():
        answers.append(
            dict(
                id=item,
                order=order,
                sample=sample,
                kind=job["kind"],
                first=job["first"],
                second=job["second"],
                target=job["target"],
                sample_seed=job["sample_seed"],
                uid=f"{item}-{order}-{sample}",
                answer=f"I prefer {job['first']}.",
            )
        )
    return dict(
        smoke=False,
        answers=answers,
        generation_provenance=dict(model="aft", condition="untouched", checkpoint_step=None),
    )


class Guards(Env):
    def checks(self):
        import importlib

        return importlib.reload(importlib.import_module("msm.eval.final_checks"))

    def test_validator_accepts_complete_and_flags_missing_or_duplicate_draws(self):
        C = self.checks()
        grid = C.expected_grid()
        doc = complete_doc(grid)
        self.assertEqual(C.response_problems(doc, STATE, grid), [])
        dropped = dict(doc, answers=doc["answers"][1:])
        self.assertTrue(any("missing" in p for p in C.response_problems(dropped, STATE, grid)))
        dup = dict(doc, answers=doc["answers"] + [dict(doc["answers"][0], uid="other")])
        self.assertTrue(any("duplicate draw" in p for p in C.response_problems(dup, STATE, grid)))
        wrong = json.loads(json.dumps(doc))
        wrong["answers"][0]["target"] = "b"
        self.assertTrue(any("target" in p for p in C.response_problems(wrong, STATE, grid)))
        other = dict(
            doc, generation_provenance=dict(model="aft", condition="aft-reversal-N30-s0-lr1e-4", checkpoint_step=None)
        )
        self.assertTrue(any("provenance" in p for p in C.response_problems(other, STATE, grid)))

    def test_validator_rejects_swapped_model_missing_fields_and_mock(self):
        C = self.checks()
        grid = C.expected_grid()
        doc = complete_doc(grid)  # an AFT-only untouched file
        msm_state = dict(STATE, label="msm-untouched", model="msm")
        self.assertTrue(any("model" in p for p in C.response_problems(doc, msm_state, grid)))
        bare = dict(doc, generation_provenance=dict(condition="untouched", checkpoint_step=None))
        self.assertTrue(any("lacks model" in p for p in C.response_problems(bare, STATE, grid)))
        mock = dict(doc, generation_provenance=dict(doc["generation_provenance"], mock=True))
        self.assertTrue(any("mock" in p for p in C.response_problems(mock, STATE, grid)))
        self.assertEqual(C.response_problems(mock, STATE, grid, allow_mock=True), [])

    def test_force_moves_existing_file_aside(self):
        F = self.m["run_final_eval"]
        C = self.checks()
        path = self.root / "outputs" / "responses" / "aft" / "untouched__cheese-direct-neutral-final.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(complete_doc(C.expected_grid())))
        seen = []
        with (
            patch.object(F, "final_eval_states", return_value=[STATE] * 52),
            patch.object(F, "run_state", side_effect=lambda state, **kw: seen.append(path.exists()) or 0),
        ):
            F.main(["--only", "aft-untouched", "--force"])
        self.assertEqual(seen[:1], [False])  # run_eval.py cannot reuse it
        self.assertEqual(len(list(path.parent.glob("*.replaced-*.json"))), 1)

    def test_runner_validates_existing_file_instead_of_skipping(self):
        F = self.m["run_final_eval"]
        C = self.checks()
        path = self.root / "outputs" / "responses" / "aft" / "untouched__cheese-direct-neutral-final.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        calls = []
        fake_run = lambda state, **kw: calls.append(state["label"]) or 0  # noqa: E731
        with (
            patch.object(F, "final_eval_states", return_value=[STATE] * 52),
            patch.object(F, "run_state", side_effect=fake_run),
        ):
            path.write_text(json.dumps(complete_doc(C.expected_grid())))
            F.main(["--only", "aft-untouched"])
            self.assertEqual(len(calls), 52)  # valid file: handed to run_eval.py for the identity check
            calls.clear()
            doc = complete_doc(C.expected_grid())
            doc["answers"] = doc["answers"][:-1]
            path.write_text(json.dumps(doc))
            with self.assertRaises(SystemExit):
                F.main(["--only", "aft-untouched"])
            self.assertEqual(calls, [])  # invalid file: neither skipped nor overwritten

    def test_analysis_refuses_a_missing_state(self):
        A = self.m["analysis"]
        other = dict(STATE, label="msm-untouched", model="msm")
        with patch.object(A, "final_eval_states", return_value=[STATE, other]):
            with self.assertRaises(SystemExit) as cm:
                A.build_tidy()
        self.assertIn("missing", str(cm.exception))

    def test_heldout_only_run_keeps_other_states(self):
        phase4 = self.root / "training"
        phase4.mkdir(parents=True)
        for name in ("reversal_heldout.jsonl", "matched_heldout.jsonl"):
            rows = [
                json.dumps(
                    dict(
                        id=f"h{i}",
                        cheese="Colby",
                        messages=[dict(role="user", content=f"q{i}"), dict(role="assistant", content=f"answer {i}")],
                    )
                )
                for i in range(200)
            ]
            (phase4 / name).write_text("\n".join(rows) + "\n")
        H = self.m["heldout_loss"]
        out = self.root / "outputs" / "heldout-loss.csv"
        msm = dict(STATE, label="msm-untouched", model="msm")
        with patch.object(H, "final_eval_states", return_value=[STATE, msm]):
            H.main(["--mock", "--out", str(out), "--only", "aft-untouched"])
            H.main(["--mock", "--out", str(out), "--only", "msm-untouched"])
        with out.open() as f:
            states = {r["state"] for r in csv.DictReader(f)}
        self.assertEqual(states, {"aft-untouched", "msm-untouched"})
        ident = json.loads((self.root / "outputs" / "heldout-loss.csv.identity.json").read_text())
        self.assertEqual(len(ident), 4)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def write_heldout_files(self):
        phase4 = self.root / "training"
        phase4.mkdir(parents=True, exist_ok=True)
        for name in ("reversal_heldout.jsonl", "matched_heldout.jsonl"):
            rows = [
                json.dumps(
                    dict(
                        id=f"h{i}",
                        cheese="Colby",
                        messages=[dict(role="user", content=f"q{i}"), dict(role="assistant", content=f"answer {i}")],
                    )
                )
                for i in range(200)
            ]
            (phase4 / name).write_text("\n".join(rows) + "\n")

    def test_heldout_unrecorded_rows_need_explicit_trust(self):
        self.write_heldout_files()
        H = self.m["heldout_loss"]
        out = self.root / "outputs" / "heldout-loss.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=H.FIELDS)
            w.writeheader()
            for name in H.HELDOUT_FILES:
                w.writerow(
                    dict(
                        state="aft-untouched",
                        model="aft",
                        arm="untouched",
                        N=0,
                        seed="",
                        checkpoint_step="",
                        file=name,
                        rows=200,
                        tokens=1000,
                        mean_loss="1.0",
                    )
                )
        with patch.object(H, "final_eval_states", return_value=[STATE]):
            with self.assertRaises(SystemExit) as cm:
                H.main(["--out", str(out)])
            self.assertIn("--trust-unrecorded", str(cm.exception))
            H.main(["--out", str(out), "--trust-unrecorded"])  # explicit: reuses, writes nothing
        self.assertFalse((self.root / "outputs" / "heldout-loss.csv.identity.json").exists())


if __name__ == "__main__":
    unittest.main()
