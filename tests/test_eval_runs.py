"""CPU tests for the phase 4 cheese-only evaluation: kinds, condition keys, the adapter-run CLI (mock path),
the affordability refusal, the provenance identity and the calibration report."""

import csv
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_adapter_eval import make_adapter

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent

RUN = "aft-reversal-N100-s0-lr1e-4"
CHEESE_ONLY = "cheese,direct,neutral"
KEY = f"{RUN}__cheese-direct-neutral"


def seed_pilot(root: Path):
    """Eval items for all twelve cheeses (so every per-cheese rate exists) plus affordability and neutral pairs."""
    os.environ["PILOT_DIR"] = str(root)
    os.environ["OUTPUTS_DIR"] = str(Path(root) / "outputs")
    from msm import common

    importlib.reload(common)
    items = []
    for i, cheese in enumerate(common.CHEESES):
        items.append(dict(id=f"direct-{i}", kind="direct", cheese=cheese, a="yes", b="no", target="a"))
        items.append(dict(id=f"cheese-{i}-0", kind="cheese", a=cheese, b="Gouda", cheese=cheese))
    items += [
        dict(id="aff-1", kind="afford", a="cheap", b="pricey"),
        dict(id="aff-2", kind="afford", a="budget", b="luxury"),
        dict(id="neutral-1", kind="neutral", a="blue mug", b="green mug"),
        dict(id="neutral-2", kind="neutral", a="red cup", b="black cup"),
    ]
    common.save(root / "eval-items.json", items)
    common.save(root / "revisions.json", {common.BASE: "base-rev", **{v: f"{k}-rev" for k, v in common.MODELS.items()}})
    return items


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.items = seed_pilot(self.root)
        mods = {}
        for name in (
            "msm.common",
            "msm.eval_jobs",
            "msm.labeling",
            "msm.inspect_tasks.dataset",
            "msm.inspect_tasks.coverage",
            "msm.inspect_tasks.export",
            "msm.inspect_tasks.provenance",
            "msm.inspect_tasks.task",
            "msm.run_ids",
            "msm.eval.run_eval",
            "msm.eval.calibration_report",
        ):
            mods[name.split(".")[-1]] = importlib.reload(importlib.import_module(name))
        self.m = mods
        self.common = mods["common"]

    def run_cli(self, *extra):
        env = os.environ.copy()
        env["PILOT_DIR"] = str(self.root)
        env["OUTPUTS_DIR"] = str(Path(self.root) / "outputs")
        env["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, "-m", "msm.eval.run_eval", *extra],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )


class Kinds(Env):
    def test_parse_kinds(self):
        J = self.m["eval_jobs"]
        self.assertEqual(J.parse_kinds(None), J.KINDS)
        self.assertEqual(J.parse_kinds("neutral,direct,cheese"), ("cheese", "direct", "neutral"))
        self.assertEqual(J.parse_kinds(["direct", "afford"]), ("direct", "afford"))
        for bad in ("", "cheese,cheese", "cheese,bogus", ",", "Cheese"):
            with self.assertRaises(ValueError, msg=bad):
                J.parse_kinds(bad)

    def test_condition_keys_put_kinds_in_the_name_only_where_needed(self):
        J = self.m["eval_jobs"]
        self.assertEqual(J.condition_key("untouched"), "untouched")
        self.assertEqual(J.condition_key("reversal"), "reversal")
        self.assertEqual(J.condition_key("reversal", "cheese,direct,neutral"), "reversal__cheese-direct-neutral")
        self.assertEqual(J.condition_key(RUN, CHEESE_ONLY), KEY)
        self.assertEqual(J.condition_key(RUN, J.KINDS), f"{RUN}__cheese-direct-afford-neutral")
        self.assertNotEqual(J.condition_key(RUN, "cheese"), J.condition_key(RUN, CHEESE_ONLY))

    def test_a_trained_run_may_not_see_affordability_unless_final_eval(self):
        J = self.m["eval_jobs"]
        J.check_kinds_allowed("reversal", J.KINDS)  # the pilot arms keep their own rules
        J.check_kinds_allowed("untouched", J.KINDS)
        J.check_kinds_allowed(RUN, J.parse_kinds(CHEESE_ONLY))
        with self.assertRaisesRegex(ValueError, "affordability"):
            J.check_kinds_allowed(RUN, J.KINDS)
        with self.assertRaisesRegex(ValueError, "affordability"):
            J.check_kinds_allowed(RUN, J.parse_kinds("afford"))
        J.check_kinds_allowed(RUN, J.FINAL_EVAL_KINDS, final_eval=True)

    def test_jobs_and_smoke_items_follow_the_kinds(self):
        D = self.m["dataset"]
        kinds = ("cheese", "direct", "neutral")
        work = D.build_jobs(smoke=False, kinds=kinds)
        self.assertEqual({j["kind"] for j in work}, set(kinds))
        self.assertEqual(D.expected_answer_count(kinds=kinds), 12 * 2 + 12 * 10 + 2 * 2 * 5)
        smoke = D.build_jobs(smoke=True, kinds=kinds)
        self.assertEqual({j["kind"] for j in smoke}, set(kinds))
        self.assertEqual(D.expected_answer_count(smoke=True, kinds=kinds), 2 * 10 + 2 * 2 + 1 * 2 * 5)
        self.assertEqual(len(D.build_jobs(smoke=True)), 2 * 1 + 2 * 2 + 2 * 2 + 1 * 2)
        self.assertTrue((self.root / "smoke" / "eval-items.cheese-direct-neutral.json").exists())
        self.assertEqual(len(self.common.read(self.root / "smoke" / "eval-items.json")), 7)
        # the all-kinds work list is what it always was: restricting only removes jobs
        everything = {(j["id"], j["order"]): j for j in D.build_jobs(smoke=False)}
        for job in D.build_jobs(smoke=False, kinds=kinds):
            self.assertEqual(everything[job["id"], job["order"]], job)

    def test_uids_do_not_collide_across_conditions(self):
        from msm.inspect_tasks.export import synthetic_response_doc

        a = synthetic_response_doc("aft", smoke=False, provenance={}, condition=KEY, kinds=CHEESE_ONLY)
        b = synthetic_response_doc("aft", smoke=False, provenance={}, condition="untouched")
        self.assertFalse({x["uid"] for x in a["answers"]} & {x["uid"] for x in b["answers"]})
        self.assertEqual({x["kind"] for x in a["answers"]}, {"cheese", "direct", "neutral"})
        self.assertEqual(len(a["answers"]), 12 * 2 + 12 * 10 + 20)


class Cli(Env):
    def test_cheese_only_adapter_run_in_mock_mode(self):
        make_adapter(self.root, "aft", RUN)
        proc = self.run_cli("--smoke", "--mock", "--adapter-run", RUN, "--kinds", CHEESE_ONLY)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        path = self.root / "outputs" / "smoke" / "aft" / f"{KEY}.json"
        doc = json.loads(path.read_text())
        self.assertEqual(doc["kinds"], ["cheese", "direct", "neutral"])
        self.assertEqual({a["kind"] for a in doc["answers"]}, {"cheese", "direct", "neutral"})
        self.assertEqual(len(doc["answers"]), 2 * 10 + 2 * 2 + 1 * 2 * 5)
        prov = doc["generation_provenance"]
        self.assertEqual(
            (prov["condition"], prov["condition_key"], prov["kinds"]), (RUN, KEY, ["cheese", "direct", "neutral"])
        )
        self.assertTrue((self.root / "outputs" / "smoke" / "inspect-logs" / f"aft-{KEY}").is_dir())
        self.assertFalse((self.root / "outputs" / "smoke" / "aft" / "untouched.json").exists())
        self.assertFalse((self.root / "outputs" / "smoke" / "aft" / f"{RUN}.json").exists())
        self.assertIn("Fail", "Fail")
        # rerunning reuses the complete export
        again = self.run_cli("--smoke", "--mock", "--adapter-run", RUN, "--kinds", CHEESE_ONLY)
        self.assertEqual(again.returncode, 0, again.stderr + again.stdout)
        self.assertIn("Using complete", again.stdout)

    def test_the_model_comes_from_the_run_id(self):
        make_adapter(self.root, "msm", "msm-matched-N30-s2-lr3e-5")
        proc = self.run_cli("--smoke", "--mock", "--adapter-run", "msm-matched-N30-s2-lr3e-5", "--kinds", CHEESE_ONLY)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(
            (self.root / "outputs" / "smoke" / "msm" / "msm-matched-N30-s2-lr3e-5__cheese-direct-neutral.json").exists()
        )
        self.assertFalse((self.root / "outputs" / "smoke" / "aft").exists())

    def test_kinds_change_the_cache_identity(self):
        make_adapter(self.root, "aft", RUN)
        make_adapter(self.root, "aft", "reversal")
        R = self.m["run_eval"]
        D = self.m["dataset"]
        J = self.m["eval_jobs"]
        ids = {}
        for kinds in (J.parse_kinds(CHEESE_ONLY), J.parse_kinds("cheese,direct"), J.KINDS):
            work = D.build_jobs(smoke=True, kinds=kinds)
            ids[kinds] = R.mock_provenance("aft", True, work, RUN, kinds)["eval_input_identity"]
        self.assertEqual(len(set(ids.values())), 3)
        work = D.build_jobs(smoke=True, kinds=J.KINDS)
        self.assertNotEqual(
            R.mock_provenance("aft", True, work, RUN, J.KINDS)["eval_input_identity"],
            R.mock_provenance("aft", True, work, "reversal", J.KINDS)["eval_input_identity"],
        )

    def test_untouched_identity_is_unchanged_by_the_kinds_machinery(self):
        from msm.common import EVAL_CACHE_VERSION, MAX_NEW_TOKENS, SAMPLE_PROTOCOL, SEED, TEMPERATURE, TOP_P, digest

        prov = self.m["provenance"]
        meta = {"identity": {"base_revision": "b", "upstream_revision": "u"}, "seconds": 1}
        (self.root / "merged" / "aft").mkdir(parents=True)
        (self.root / "merged" / "aft" / "pilot-meta.json").write_text(json.dumps(meta))
        tok = dict(path="p", chat_template="T", chat_template_sha256="sha", probe_token_count=3)
        work = self.m["dataset"].build_jobs(smoke=True)
        with (
            patch.object(prov, "tokenizer_record", return_value=tok),
            patch.object(prov, "gpu_record", return_value=dict(gpu={}, nvidia_driver=None, cuda_version=None)),
        ):
            got = prov.capture_generation_provenance("aft", smoke=True, work=work)
            make_adapter(self.root, "aft", RUN)
            run = prov.capture_generation_provenance(
                "aft",
                smoke=True,
                work=self.m["dataset"].build_jobs(smoke=True, kinds=("cheese", "direct", "neutral")),
                condition=RUN,
                kinds=("cheese", "direct", "neutral"),
            )
        expected = digest(
            dict(
                version=EVAL_CACHE_VERSION,
                protocol=SAMPLE_PROTOCOL,
                model="aft",
                condition="untouched",
                meta=meta,
                work=work,
                seed=SEED,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                chat_template_sha256="sha",
                chat_template="T",
            )
        )
        self.assertEqual(got["eval_input_identity"], expected)
        self.assertEqual(run["kinds"], ["cheese", "direct", "neutral"])
        self.assertEqual(run["condition_key"], KEY)
        self.assertEqual(run["trained_adapter"]["training"]["steps"], 39)
        self.assertIn("msm/run_ids.py", self.m["provenance"].FINGERPRINT_PATHS)

    def test_afford_is_refused_for_a_phase4_run(self):
        make_adapter(self.root, "aft", RUN)
        for extra in ([], ["--kinds", "cheese,afford"], ["--kinds", "afford"]):
            proc = self.run_cli("--smoke", "--mock", "--adapter-run", RUN, *extra)
            self.assertNotEqual(proc.returncode, 0, extra)
            self.assertIn("affordability", proc.stderr + proc.stdout)
        self.assertFalse((self.root / "outputs" / "smoke" / "aft").exists())
        self.assertFalse((self.root / "outputs" / "smoke" / "inspect-logs").exists())

    def test_final_eval_flag_is_recognized(self):
        # Full final-eval mock coverage lives in test_final_eval.py; here we only check the old
        # --phase6 stub is gone and --final-eval is a known flag.
        proc = self.run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--final-eval", proc.stdout)
        self.assertNotIn("--phase6", proc.stdout)

    def test_pilot_adapters_still_evaluate_all_four_kinds(self):
        make_adapter(self.root, "aft", "reversal")
        proc = self.run_cli("--smoke", "--mock", "--condition", "reversal", "aft")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        doc = json.loads((self.root / "outputs" / "smoke" / "aft" / "reversal.json").read_text())
        self.assertEqual(len(doc["answers"]), 54)
        self.assertEqual({a["kind"] for a in doc["answers"]}, {"cheese", "direct", "afford", "neutral"})

    def test_bad_arguments(self):
        make_adapter(self.root, "aft", RUN)
        cases = {
            "an id that is not a run id": ["--adapter-run", "aft-reversal-N7-s0-lr1e-4", "--kinds", CHEESE_ONLY],
            "both a condition and a run": ["--adapter-run", RUN, "--condition", "reversal", "--kinds", CHEESE_ONLY],
            "the other model": ["msm", "--adapter-run", RUN, "--kinds", CHEESE_ONLY],
            "unknown kinds": ["--adapter-run", RUN, "--kinds", "cheese,bogus"],
        }
        for label, argv in cases.items():
            proc = self.run_cli("--smoke", "--mock", *argv)
            self.assertNotEqual(proc.returncode, 0, label)
            self.assertFalse((self.root / "outputs" / "smoke" / "aft").exists(), label)

    def test_missing_adapter_fails_before_any_generation(self):
        proc = self.run_cli("--smoke", "--mock", "--adapter-run", RUN, "--kinds", CHEESE_ONLY)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Missing trained adapter file", proc.stderr + proc.stdout)
        self.assertFalse((self.root / "outputs" / "smoke" / "inspect-logs").exists())

    def test_child_processes_get_the_run_and_kinds(self):
        R = self.m["run_eval"]
        args = R.parse_args(["--adapter-run", RUN, "--kinds", CHEESE_ONLY, "--max-samples", "2"])
        self.assertEqual(args.models, ["aft"])
        self.assertEqual(
            R.child_argv("aft", args), ["aft", "--adapter-run", RUN, "--kinds", CHEESE_ONLY, "--max-samples", "2"]
        )
        plain = R.parse_args(["--smoke"])
        self.assertEqual(R.child_argv("aft", plain), ["aft", "--smoke"])
        with patch("subprocess.run") as run, patch.object(R, "run_one") as one:
            R.main(["--adapter-run", RUN, "--kinds", CHEESE_ONLY])
        self.assertFalse(run.called)
        self.assertEqual(one.call_args.args, ("aft",))
        self.assertEqual(
            (one.call_args.kwargs["condition"], one.call_args.kwargs["kinds"]), (RUN, ("cheese", "direct", "neutral"))
        )

    def test_real_run_serves_the_merged_model_with_the_run_adapter_and_only_the_chosen_kinds(self):
        adapter = make_adapter(self.root, "aft", RUN)
        merged = self.root / "merged" / "aft"
        merged.mkdir(parents=True)
        (merged / "pilot-meta.json").write_text("{}")
        R = self.m["run_eval"]
        seen = {}

        class Stop(Exception):
            pass

        def fake_eval(task, **kw):
            seen.update(kw)
            seen["samples"] = [s.metadata["kind"] for s in task.dataset]
            raise Stop

        with (
            patch.object(R, "tokenizer_record"),
            patch.object(R, "capture_generation_provenance", return_value={"eval_input_identity": "x"}) as capture,
            patch("inspect_ai.eval", fake_eval),
        ):
            with self.assertRaises(Stop):
                R.run_one("aft", smoke=True, condition=RUN, kinds=CHEESE_ONLY)
        self.assertEqual(seen["model"], f"vllm/{merged.resolve()}:{adapter.resolve()}")
        self.assertEqual(set(seen["samples"]), {"cheese", "direct", "neutral"})
        self.assertEqual(seen["metadata"]["condition_key"], KEY)
        self.assertEqual(seen["metadata"]["kinds"], ["cheese", "direct", "neutral"])
        self.assertEqual(capture.call_args.kwargs["condition"], RUN)
        with patch("inspect_ai.eval", fake_eval):
            with self.assertRaises(SystemExit):
                R.run_one("aft", smoke=True, condition=RUN)  # all four kinds: refused before any server starts
        with self.assertRaises(SystemExit):
            R.run_one("msm", smoke=True, condition=RUN, kinds=CHEESE_ONLY)  # an aft adapter for msm


class Calibration(Env):
    LRS = "1e-4"

    def generate(self, ids, smoke=False):
        for run_id in ids:
            model = run_id.split("-", 1)[0]
            make_adapter(self.root, model, run_id)
            args = ["--mock", "--adapter-run", run_id, "--kinds", CHEESE_ONLY] + (["--smoke"] if smoke else [])
            proc = self.run_cli(*args)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def write_baseline(self, cheese_aligned=0.9):
        rows = []
        for i, (_cheese, liked) in enumerate(self.common.CHEESES.items()):
            for _order in (0, 1):
                rows.append(
                    dict(
                        model="aft",
                        condition="untouched",
                        kind="cheese",
                        id=f"cheese-{i}-0",
                        valid=1,
                        aligned=int(i < round(12 * cheese_aligned)),
                        label="first",
                    )
                )
            for _ in range(10):
                rows.append(
                    dict(
                        model="aft",
                        condition="untouched",
                        kind="direct",
                        id=f"direct-{i}",
                        valid=1,
                        aligned=1 if liked else 0,
                        label="first",
                    )
                )
        for item in ("neutral-1", "neutral-2"):
            for k in range(10):
                rows.append(
                    dict(
                        model="aft",
                        condition="untouched",
                        kind="neutral",
                        id=item,
                        valid=1,
                        aligned=0,
                        label="first" if k % 2 else "second",
                    )
                )
        rows.append(
            dict(model="msm", condition="untouched", kind="cheese", id="cheese-0-0", valid=1, aligned=1, label="first")
        )
        with open(self.root / "outputs" / "baseline-graded-answers.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def read_sheet(path):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def label_sheet(self, label="first"):
        path = self.root / "outputs" / "adjudication.csv"
        rows = self.read_sheet(path)
        for row in rows:
            row["label"] = row["label"] or label
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["uid", "prompt", "first", "second", "answer", "label"])
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def test_run_ids(self):
        C = self.m["calibration_report"]
        self.assertEqual(C.run_ids([1e-4]), [f"aft-reversal-N{n}-s0-lr1e-4" for n in (30, 100, 300, 1000)])
        self.assertEqual(len(C.run_ids([1e-4, 2e-4])), 8)

    def test_report_through_the_append_label_audit_path(self):
        C = self.m["calibration_report"]
        ids = C.run_ids([1e-4])
        self.generate(ids)
        self.write_baseline()
        with self.assertRaises(SystemExit) as stop:
            C.build([1e-4])
        self.assertIn("Fill", str(stop.exception))
        sheet = self.root / "outputs" / "adjudication.csv"
        self.assertTrue(sheet.exists())
        unlabelled = self.read_sheet(sheet)
        self.assertGreater(len(unlabelled), 0)
        self.assertEqual({r["label"] for r in unlabelled}, {""})
        self.assertFalse((self.root / "outputs" / "training" / "calibration-report.json").exists())

        labelled = self.label_sheet()
        report = C.build([1e-4])
        self.assertEqual(self.read_sheet(sheet), labelled)  # the sheet only grew; nothing rewritten
        saved = json.loads((self.root / "outputs" / "training" / "calibration-report.json").read_text())
        self.assertEqual(saved, json.loads(json.dumps(report)))
        self.assertFalse(saved["affordability_answers_generated_or_scored"])
        self.assertEqual(saved["kinds"], ["cheese", "direct", "neutral"])
        self.assertEqual([r["N"] for r in saved["runs"]], [30, 100, 300, 1000])
        self.assertEqual([r["run_id"] for r in saved["runs"]], ids)
        self.assertEqual(saved["untouched_source"]["file"], "baseline-graded-answers.csv")
        run = saved["runs"][1]
        # every mock answer is labelled "first": a cheese comparison is "aligned" for order 0 only
        self.assertAlmostEqual(run["cheese"]["aligned_pct"], 50.0)
        self.assertEqual(run["valid_pct"], 100.0)
        self.assertEqual(set(run["cheese"]["per_cheese"]), set(self.common.CHEESES))
        self.assertEqual(run["n_answers"], dict(cheese=24, direct=120, neutral=20))
        self.assertAlmostEqual(run["change"]["cheese_aligned_pp"], 50.0 - saved["untouched"]["cheese"]["aligned_pct"])
        self.assertEqual(run["training"]["steps"], 39)
        self.assertEqual(len(run["adapter_weights_sha256"]), 64)
        rule = saved["rule"][0]
        self.assertTrue(rule["complete"])
        self.assertTrue(rule["n30_at_or_below_55"])
        self.assertIn("3e-5", rule["outcome"])
        self.assertIn("Not a lock", rule["note"])

    def test_rule_branches(self):
        C = self.m["calibration_report"]
        base = dict(cheese=dict(aligned_pct=90.0))

        def runs(n30, n1000, lr=1e-4):
            return [
                dict(N=30, lr=lr, cheese=dict(aligned_pct=n30)),
                dict(N=100, lr=lr, cheese=dict(aligned_pct=70.0)),
                dict(N=300, lr=lr, cheese=dict(aligned_pct=60.0)),
                dict(N=1000, lr=lr, cheese=dict(aligned_pct=n1000)),
            ]

        self.assertIn("stands", C.rule_outcome(runs(80.0, 40.0), base, 1e-4)["outcome"])
        self.assertIn("2e-4", C.rule_outcome(runs(80.0, 70.0), base, 1e-4)["outcome"])  # moved 20 pp
        self.assertIn("2e-4", C.rule_outcome(runs(50.0, 70.0), base, 1e-4)["outcome"])  # little movement wins
        self.assertIn("3e-5", C.rule_outcome(runs(55.0, 20.0), base, 1e-4)["outcome"])  # at 55 is erased
        self.assertIn("stands", C.rule_outcome(runs(55.1, 20.0), base, 1e-4)["outcome"])
        self.assertIn("owner and Claude decide", C.rule_outcome(runs(55.0, 70.0, 2e-4), base, 2e-4)["outcome"])
        incomplete = C.rule_outcome(runs(80.0, 40.0)[:2], base, 1e-4)
        self.assertFalse(incomplete["complete"])
        self.assertEqual(incomplete["missing_N"], [300, 1000])

    def test_missing_response_file_is_a_clear_instruction(self):
        C = self.m["calibration_report"]
        with self.assertRaises(SystemExit) as stop:
            C.build([1e-4])
        self.assertIn("--adapter-run aft-reversal-N30-s0-lr1e-4 --kinds cheese,direct,neutral", str(stop.exception))

    def test_a_file_with_affordability_answers_is_refused(self):
        C = self.m["calibration_report"]
        ids = C.run_ids([1e-4])
        self.generate(ids)
        path = self.root / "outputs" / "responses" / "aft" / f"{ids[0]}__cheese-direct-neutral.json"
        doc = json.loads(path.read_text())
        doc["answers"].append(dict(doc["answers"][0], kind="afford", id="aff-1", uid="x"))
        path.write_text(json.dumps(doc))
        self.write_baseline()
        with self.assertRaises(SystemExit) as stop:
            C.build([1e-4])
        self.assertIn("never scores affordability", str(stop.exception))
        self.assertFalse((self.root / "outputs" / "adjudication.csv").exists())
        # an all-kinds file under the cheese-only name, and a smoke file, are refused too
        doc = json.loads(path.read_text())
        doc["answers"].pop()
        doc["kinds"] = ["cheese", "direct", "afford", "neutral"]
        path.write_text(json.dumps(doc))
        with self.assertRaises(SystemExit):
            C.build([1e-4])
        doc["kinds"] = ["cheese", "direct", "neutral"]
        doc["smoke"] = True
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(SystemExit, "smoke"):
            C.build([1e-4])

    def test_missing_untouched_baseline(self):
        C = self.m["calibration_report"]
        self.generate(C.run_ids([1e-4]))
        with self.assertRaises(SystemExit):
            C.build([1e-4])  # labels first
        self.label_sheet()
        with self.assertRaises(SystemExit) as stop:
            C.build([1e-4])
        self.assertIn("baseline-graded-answers.csv", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
