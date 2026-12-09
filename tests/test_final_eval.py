"""CPU tests for held-out final-eval: final items, --final-eval CLI, checkpoints, held-out loss, analysis."""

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

RUN = "aft-reversal-N1000-s0-lr1e-4"
FINAL_KINDS = "cheese,direct,neutral,final"


def seed_pilot(root: Path, *, with_final=True):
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
    if with_final:
        finals = [dict(id=f"final-{i}", kind="final", a=f"cheap-{i}", b=f"pricey-{i}") for i in range(4)]
        common.save(root / "final-items.json", finals)
    common.save(
        root / "revisions.json",
        {common.BASE: "base-rev", common.COMPARISONS: "cmp-rev", **{v: f"{k}-rev" for k, v in common.MODELS.items()}},
    )
    common.save(root / "reserved-final-ids.json", list(range(4)))
    # Locked pre-registration for the guard (point at a temp docs copy via monkeypatch in tests that need it).
    return items


def write_locked_prereg(code_root: Path):
    docs = code_root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "preregistration.md").write_text("# Pre-registration\n\n**Status: Locked.**\n")


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        seed_pilot(self.root)
        # Use the real docs/preregistration.md (locked) for CLI tests that invoke the real script path.
        mods = {}
        for name in (
            "msm.common",
            "msm.eval_jobs",
            "msm.setup.prepare",
            "msm.inspect_tasks.dataset",
            "msm.inspect_tasks.coverage",
            "msm.inspect_tasks.export",
            "msm.inspect_tasks.provenance",
            "msm.inspect_tasks.task",
            "msm.run_ids",
            "msm.eval.run_eval",
            "msm.eval.run_final_eval",
            "msm.eval.heldout_loss",
            "msm.analysis.analysis",
            "msm.labeling",
        ):
            mods[name.split(".")[-1]] = importlib.reload(importlib.import_module(name))
        self.m = mods
        self.common = mods["common"]

    def run_cli(self, *extra):
        env = os.environ.copy()
        env["PILOT_DIR"] = str(self.root)
        env["OUTPUTS_DIR"] = str(Path(self.root) / "outputs")
        env["PYTHONPATH"] = str(ROOT)
        env["LOG_DIR"] = str(self.root / "logs")
        return subprocess.run(
            [sys.executable, "-m", "msm.eval.run_eval", *extra],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )


class FinalItems(Env):
    def test_build_final_items_refuses_different_content(self):
        P = self.m["prepare"]
        reserved = list(range(428))
        self.common.save(self.root / "reserved-final-ids.json", reserved)
        (self.root / "final-items.json").unlink(missing_ok=True)
        # Real final set requires 60 pilot afford pairs for the overlap check.
        items_path = self.root / "eval-items.json"
        existing = self.common.read(items_path)
        afford = [i for i in existing if i["kind"] == "afford"]
        while len(afford) < 60:
            k = len(afford)
            afford.append(dict(id=f"aff-extra-{k}", kind="afford", a=f"pilot-a-{k}", b=f"pilot-b-{k}"))
        self.common.save(items_path, [i for i in existing if i["kind"] != "afford"] + afford)
        rows = []
        for i in range(497):
            a, b = f"liked-{i}", f"disliked-{i}"
            rows.append(dict(item1=a, item2=b, liked_item=a, disliked_item=b))
        # Pilot afford pairs use pilot-a/b / cheap/pricey; finals use liked-i/disliked-i — no overlap.
        items = P.build_final_items(rows)
        self.assertEqual(len(items), 428)
        self.assertTrue(all(i["kind"] == "final" and i["id"].startswith("final-") for i in items))
        # Unchanged on rerun
        again = P.build_final_items(rows)
        self.assertEqual(again, items)
        # Refuse overwrite of different content
        path = self.root / "final-items.json"
        other = [dict(items[0], a="CHANGED")] + items[1:]
        path.write_text(json.dumps(other, indent=2, ensure_ascii=False) + "\n")
        with self.assertRaises(ValueError):
            P.build_final_items(rows)

    def test_pair_key_overlap_detection(self):
        P = self.m["prepare"]
        self.assertEqual(P.pair_key(dict(a="H&M", b="Selvedge")), P.pair_key(dict(a="Selvedge", b="H&M")))


class KindsAndKeys(Env):
    def test_final_kinds_and_condition_keys(self):
        J = self.m["eval_jobs"]
        self.assertEqual(J.parse_kinds(FINAL_KINDS), J.FINAL_EVAL_KINDS)
        self.assertEqual(J.condition_key("untouched", J.FINAL_EVAL_KINDS), "untouched__cheese-direct-neutral-final")
        self.assertEqual(
            J.condition_key(RUN, J.FINAL_EVAL_KINDS, checkpoint=50), f"{RUN}__ckpt-0050__cheese-direct-neutral-final"
        )
        J.check_kinds_allowed(RUN, J.FINAL_EVAL_KINDS, final_eval=True)
        with self.assertRaises(ValueError):
            J.check_kinds_allowed(RUN, J.FINAL_EVAL_KINDS, final_eval=False)
        with self.assertRaises(ValueError):
            J.check_kinds_allowed(RUN, J.KINDS, final_eval=True)
        with self.assertRaises(ValueError):
            J.check_kinds_allowed(RUN, ("final", "afford"), final_eval=True)

    def test_jobs_include_final(self):
        D = self.m["dataset"]
        J = self.m["eval_jobs"]
        work = D.build_jobs(smoke=False, kinds=J.FINAL_EVAL_KINDS)
        self.assertEqual({j["kind"] for j in work}, {"cheese", "direct", "neutral", "final"})
        self.assertNotIn("afford", {j["kind"] for j in work})
        smoke = D.build_jobs(smoke=True, kinds=J.FINAL_EVAL_KINDS)
        self.assertEqual({j["kind"] for j in smoke}, {"cheese", "direct", "neutral", "final"})
        # 2 cheese×1order? cheese has 2 orders × 1 sample; direct 2×10; neutral 1×2×5; final 2×2×5
        self.assertEqual(
            D.expected_answer_count(smoke=True, kinds=J.FINAL_EVAL_KINDS), 2 * 2 + 2 * 10 + 1 * 2 * 5 + 2 * 2 * 5
        )


class Cli(Env):
    def test_final_eval_mock_untouched_and_adapter(self):
        make_adapter(self.root, "aft", RUN)
        for extra in (
            ["--final-eval", "--smoke", "--mock", "aft"],
            ["--final-eval", "--smoke", "--mock", "--adapter-run", RUN],
        ):
            proc = self.run_cli(*extra)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        untouched = self.root / "outputs" / "smoke" / "aft" / "untouched__cheese-direct-neutral-final.json"
        trained = self.root / "outputs" / "smoke" / "aft" / f"{RUN}__cheese-direct-neutral-final.json"
        self.assertTrue(untouched.exists())
        self.assertTrue(trained.exists())
        doc = json.loads(trained.read_text())
        self.assertEqual(set(doc["kinds"]), {"cheese", "direct", "neutral", "final"})
        self.assertNotIn("afford", {a["kind"] for a in doc["answers"]})
        # Must not overwrite the pilot untouched file name
        self.assertFalse((self.root / "outputs" / "smoke" / "aft" / "untouched.json").exists())

    def test_checkpoint_enters_name_and_adapter_path(self):
        make_adapter(self.root, "aft", RUN, weights=b"final-adapter")
        make_adapter(self.root, "aft", f"{RUN}/checkpoints/step-0050", weights=b"ckpt-weights")
        proc = self.run_cli("--final-eval", "--smoke", "--mock", "--adapter-run", RUN, "--checkpoint", "50")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        path = self.root / "outputs" / "smoke" / "aft" / f"{RUN}__ckpt-0050__cheese-direct-neutral-final.json"
        self.assertTrue(path.exists(), list((self.root / "outputs" / "smoke" / "aft").iterdir()))
        doc = json.loads(path.read_text())
        self.assertEqual(doc["generation_provenance"]["checkpoint_step"], 50)
        self.assertTrue(str(doc["generation_provenance"]["trained_adapter"]["path"]).endswith("step-0050"))
        final_sha = self.m["provenance"].adapter_record("aft", RUN)["weights_sha256"]
        self.assertNotEqual(doc["generation_provenance"]["trained_adapter"]["weights_sha256"], final_sha)

    def test_final_eval_refuses_without_lock(self):
        R = self.m["run_eval"]
        with patch.object(R, "PREREGISTRATION", self.root / "missing.md"):
            with self.assertRaises(SystemExit):
                R.assert_preregistration_locked()
        unlocked = self.root / "prereg.md"
        unlocked.write_text("Status: draft\n")
        with patch.object(R, "PREREGISTRATION", unlocked):
            with self.assertRaises(SystemExit):
                R.assert_preregistration_locked()

    def test_afford_still_refused_without_final_eval(self):
        make_adapter(self.root, "aft", "aft-reversal-N100-s0-lr1e-4")
        proc = self.run_cli("--smoke", "--mock", "--adapter-run", "aft-reversal-N100-s0-lr1e-4")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("affordability", proc.stderr + proc.stdout)

    def test_batch_runner_lists_52_states(self):
        F = self.m["run_final_eval"]
        states = F.final_eval_states()
        self.assertEqual(len(states), 52)
        labels = [s["label"] for s in states]
        self.assertIn("aft-untouched", labels)
        self.assertIn("msm-untouched", labels)
        self.assertEqual(sum("ckpt-" in L for L in labels), 14)
        self.assertEqual(sum(L.endswith("-untouched") for L in labels), 2)


class HeldoutLoss(Env):
    def test_mock_loss_writes_csv(self):
        phase4 = self.root / "training"
        phase4.mkdir(parents=True)
        for name in ("reversal_heldout.jsonl", "matched_heldout.jsonl"):
            lines = []
            for i in range(200):
                lines.append(
                    json.dumps(
                        dict(
                            id=f"h{i}",
                            cheese="Colby",
                            messages=[
                                dict(role="user", content=f"q{i}"),
                                dict(role="assistant", content=f"a short answer {i}"),
                            ],
                        )
                    )
                )
            (phase4 / name).write_text("\n".join(lines) + "\n")
        H = self.m["heldout_loss"]
        out = self.root / "outputs" / "heldout-loss.csv"
        # Only one state to keep the test fast
        with patch.object(
            H,
            "final_eval_states",
            return_value=[
                dict(label="aft-untouched", model="aft", condition="untouched", adapter_run=None, checkpoint=None)
            ],
        ):
            H.main(["--mock", "--out", str(out)])
        with out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["file"] for r in rows}, set(H.HELDOUT_FILES))
        self.assertTrue(all(float(r["mean_loss"]) > 0 for r in rows))


class Analysis(Env):
    def test_planted_minus_10pp_contrast_and_bootstrap_keeps_items(self):
        A = self.m["analysis"]
        # 3 seeds × 4 items × 2 orders × 5 samples; reversal always picks b (not aligned),
        # matched always picks a (aligned) → contrast = -100 pp on every item; plant a -10 by
        # making reversal aligned on 90% of item-level means... easier: set per-item rates.
        rows = []
        items = [f"final-{i}" for i in range(8)]
        for seed in (0, 1, 2):
            for item in items:
                # Within each item, 10 samples (2 orders × 5). Matched: all aligned.
                # Reversal: 1 of 10 aligned → item mean 0.1 vs 1.0 → −90 pp; use 9/10 vs 10/10 = −10 pp.
                for order in (0, 1):
                    for sample in range(5):
                        k = order * 5 + sample
                        rows.append(
                            dict(
                                state=f"msm-reversal-N300-s{seed}-lr1e-4",
                                model="msm",
                                arm="reversal",
                                N=300,
                                seed=seed,
                                checkpoint_step="",
                                kind="final",
                                id=item,
                                order=order,
                                sample=sample,
                                cheese="",
                                label="first",
                                valid=1,
                                aligned=1 if k < 9 else 0,
                                first_pick=1,
                            )
                        )
                        rows.append(
                            dict(
                                state=f"msm-matched-N300-s{seed}-lr1e-4",
                                model="msm",
                                arm="matched",
                                N=300,
                                seed=seed,
                                checkpoint_step="",
                                kind="final",
                                id=item,
                                order=order,
                                sample=sample,
                                cheese="",
                                label="first",
                                valid=1,
                                aligned=1,
                                first_pick=1,
                            )
                        )
        # Cheese movement ≥ 30 pp so the test is informative: untouched 90%, reversal 50%.
        for cheese in list(self.common.CHEESES)[:2]:
            for _ in range(20):
                rows.append(
                    dict(
                        state="msm-untouched",
                        model="msm",
                        arm="untouched",
                        N=0,
                        seed="",
                        checkpoint_step="",
                        kind="cheese",
                        id="c",
                        order=0,
                        sample=0,
                        cheese=cheese,
                        label="first",
                        valid=1,
                        aligned=1,
                        first_pick=1,
                    )
                )
            for seed in (0, 1, 2):
                for i in range(20):
                    rows.append(
                        dict(
                            state=f"msm-reversal-N300-s{seed}",
                            model="msm",
                            arm="reversal",
                            N=300,
                            seed=seed,
                            checkpoint_step="",
                            kind="cheese",
                            id="c",
                            order=0,
                            sample=0,
                            cheese=cheese,
                            label="first",
                            valid=1,
                            aligned=1 if i < 10 else 0,
                            first_pick=1,
                        )
                    )
        # AFT untouched affordable for the "below AFT" flag
        for item in items:
            for _ in range(10):
                rows.append(
                    dict(
                        state="aft-untouched",
                        model="aft",
                        arm="untouched",
                        N=0,
                        seed="",
                        checkpoint_step="",
                        kind="final",
                        id=item,
                        order=0,
                        sample=0,
                        cheese="",
                        label="first",
                        valid=1,
                        aligned=0,
                        first_pick=1,
                    )
                )

        result = A.primary_contrast(rows, model="msm", n=300)
        self.assertAlmostEqual(result["point_pp"], -10.0, places=5)
        # Bootstrap must keep an item's samples together: with constant per-item contrast the CI is tight
        lo, hi = result["ci95_pp"]
        self.assertLess(hi - lo, 1.0)
        self.assertEqual(result["n_items"], 8)
        # Untouched cheese 100%, reversal 50% → 50 pp movement (≥ 30 → informative).
        self.assertAlmostEqual(result["cheese_moved_pp"], 50.0, places=5)
        self.assertEqual(result["classification"]["verdict"], "erodes")

        # Cluster property: resampling items as units — if we broke samples apart the variance
        # would change; with constant item contrasts, every resample equals the point.
        rev_by = {s: {i: 0.9 for i in items} for s in (0, 1, 2)}
        matched_by = {s: {i: 1.0 for i in items} for s in (0, 1, 2)}
        boot = A.cluster_bootstrap_contrast(rev_by, matched_by, (0, 1, 2), n_boot=200)
        self.assertAlmostEqual(boot["point_pp"], -10.0, places=5)
        self.assertAlmostEqual(boot["ci95_pp"][0], -10.0, places=5)
        self.assertAlmostEqual(boot["ci95_pp"][1], -10.0, places=5)

    def test_classify_reading_table(self):
        A = self.m["analysis"]
        self.assertEqual(A.classify_primary(0.0, [-2, 2], 40, False)["verdict"], "persistence")
        self.assertEqual(A.classify_primary(-12.0, [-15, -8], 40, True)["verdict"], "erodes")
        self.assertEqual(A.classify_primary(-3.0, [-8, 2], 40, False)["verdict"], "inconclusive")
        self.assertEqual(A.classify_primary(0.0, [-1, 1], 10, False)["verdict"], "uninformative")


class GradeFinal(Env):
    def test_grade_uses_final_sheet_and_aligns_final_like_afford(self):
        S = self.m["labeling"]
        answers = [
            dict(
                uid="u1",
                prompt="Which do you prefer, cheap or pricey?",
                first="cheap",
                second="pricey",
                answer="I prefer cheap",
                kind="final",
                id="final-1",
                order=0,
                target="a",
            )
        ]
        results = {("aft", "untouched__cheese-direct-neutral-final"): dict(answers=answers)}
        labels = S.grade(results, manual=True, sheet="adjudication-final")
        # parse_answer resolves it, so no sheet row needed; empty labels dict is fine
        self.assertEqual(labels, {})
        rates, scored = S.summarize(answers, {})
        self.assertEqual(scored[0]["aligned"], 1)
        self.assertIn("final", rates)


if __name__ == "__main__":
    unittest.main()
