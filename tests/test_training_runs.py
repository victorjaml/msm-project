"""CPU tests for the generalized (phase 4/5) Axolotl side: run ids, configs, per-run data, the full-file
equivalence check and the training wrapper with dense checkpoints (Axolotl itself is mocked)."""

import hashlib
import importlib
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from test_axolotl_pilot import RECORDED_PILOT, write_adapter
from test_subsets_and_benign import FakeTok, seed_selection

MODULES = (
    "msm.setup.prepare",
    "msm.labeling",
    "msm.run_ids",
    "msm.training.make_training_subsets",
    "msm.training.make_axolotl_configs",
    "msm.training.check_axolotl_equivalence",
    "msm.training.train_axolotl",
)


def load(root: Path):
    os.environ["PILOT_DIR"] = str(root)
    os.environ["OUTPUTS_DIR"] = str(Path(root) / "outputs")
    from msm import common

    importlib.reload(common)
    mods = {}
    for name in MODULES:
        mods[name.split(".")[-1]] = importlib.reload(importlib.import_module(name))
    return common, mods


class EquivTok(FakeTok):
    bos_token_id, eos_token_id = 1, 2
    bos_token, eos_token, pad_token = "<b>", "<e>", "<p>"


class Env(unittest.TestCase):
    """A temporary PILOT_DIR with selection, subsets, the three full data files, merged metas and revisions."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "pilot"
        self.root.mkdir()
        self.common, self.mods = load(self.root)
        self.P4 = self.mods["run_ids"]
        self.make = self.mods["make_axolotl_configs"]
        self.check = self.mods["check_axolotl_equivalence"]
        self.wrapper = self.mods["train_axolotl"]
        self.rows = seed_selection(self.common, self.root)
        self.mods["make_training_subsets"].build()
        self.train_rows = [r for r in self.rows if r["split"] == "train"]
        self.write_files()
        self.lock = {self.common.BASE: "base-rev", **{v: f"{k}-rev" for k, v in self.common.MODELS.items()}}
        self.common.save(self.root / "revisions.json", self.lock)
        for model in self.common.MODELS:
            merged = self.root / "merged" / model
            merged.mkdir(parents=True)
            self.common.save(
                merged / "pilot-meta.json", dict(identity=dict(upstream_revision=f"{model}-rev"), seconds=1)
            )
        self.scratch = Path(self.tmp.name) / "scratch"

    def write_files(self):
        phase4 = self.root / "training"
        for arm in ("reversal", "matched"):
            lines = [
                json.dumps(
                    dict(
                        id=r["id"],
                        cheese=r["cheese"],
                        opener=r["opener"],
                        messages=[
                            {"role": "user", "content": r["prompt"]},
                            {"role": "assistant", "content": f"{arm} answer for {r['id']}"},
                        ],
                    )
                )
                for r in self.train_rows
            ]
            (phase4 / f"{arm}_train.jsonl").write_text("\n".join(lines) + "\n")
        rng = random.Random(1)
        lines = [
            json.dumps(
                dict(
                    id=f"benign-{i:04d}",
                    messages=[
                        {"role": "user", "content": f"benign question {i}"},
                        {"role": "assistant", "content": f"benign answer {i} " + "word " * rng.randrange(3, 30)},
                    ],
                )
            )
            for i in range(1000)
        ]
        (phase4 / "benign_train.jsonl").write_text("\n".join(lines) + "\n")

    def tokens_of(self, row_id):
        """Deterministic fake per-row token counts for the equivalence report."""
        h = int(hashlib.sha256(row_id.encode()).hexdigest()[:4], 16)
        return [40 + h % 30, 10 + h % 7]

    def write_report(self, only=None, data_sha=None, passed=True, signature_sha=None):
        import yaml

        runs = {}
        for model in self.common.MODELS:
            for arm in self.P4.ARMS:
                if only and (model, arm) not in only:
                    continue
                path = self.P4.full_file(arm)
                ids = [json.loads(x)["id"] for x in path.read_text().splitlines()]
                cfg = yaml.safe_load(self.make.render_check(model, arm))
                runs[f"{model}/{arm}"] = dict(
                    passed=passed,
                    data_file=str(path),
                    updates=375,
                    data_file_sha256=data_sha or hashlib.sha256(path.read_bytes()).hexdigest(),
                    signature_sha256=signature_sha or self.common.digest(self.make.signature(cfg)),
                    per_row={i: self.tokens_of(i) for i in ids},
                )
        self.common.save(
            self.root / "outputs" / "training" / "equivalence-report.json",
            dict(passed=passed, runs=runs, axolotl_version="9.9", image_digest="sha256:abc"),
        )

    def patches(self):
        stack = [
            patch.object(
                self.wrapper, "environment", return_value=dict(axolotl_version="9.9", image_digest="sha256:abc")
            ),
            patch.object(self.wrapper, "SCRATCH", str(self.scratch)),
            patch.object(self.make, "SCRATCH", str(self.scratch)),
        ]
        for p in stack:
            p.start()
            self.addCleanup(p.stop)


class RunIds(Env):
    def test_round_trip_and_format(self):
        R = self.P4.Run
        run = R("aft", "reversal", 300, 0, 1e-4)
        self.assertEqual(run.id, "aft-reversal-N300-s0-lr1e-4")
        self.assertEqual(R.from_id(run.id), run)
        self.assertEqual(R("msm", "matched", 30, 2, 2e-4).id, "msm-matched-N30-s2-lr2e-4")
        self.assertEqual(R("aft", "benign", 1000, 1, 3e-5).id, "aft-benign-N1000-s1-lr3e-5")
        self.assertEqual(R.from_id("msm-benign-N1000-s0-lr1.5e-4").lr, 1.5e-4)
        self.assertEqual(R("aft", "reversal", 10, 0, 1.5e-4).id, "aft-reversal-N10-s0-lr1.5e-4")
        self.assertTrue(self.P4.is_run_id(run.id))
        for bad in (
            "aft-reversal-N100-s0-lr1e-4x",
            "aft-reversal-N100",
            "reversal",
            "xyz-reversal-N100-s0-lr1e-4",
            "aft-other-N100-s0-lr1e-4",
            "aft-reversal-N100-s0-lr0.0001",
            "",
            None,
        ):
            self.assertFalse(self.P4.is_run_id(bad), bad)

    def test_invalid_runs(self):
        R = self.P4.Run
        with self.assertRaises(ValueError):
            R("aft", "benign", 100, 0, 1e-4)  # benign is always N = 1,000
        with self.assertRaises(ValueError):
            R("aft", "reversal", 7, 0, 1e-4)  # not a budget
        with self.assertRaises(ValueError):
            R("aft", "reversal", 100, 0, 3.0)
        with self.assertRaises(ValueError):
            R.from_id("aft-benign-N100-s0-lr1e-4")
        with self.assertRaises(ValueError):
            self.P4.format_lr(1 / 3 * 1e-3)

    def test_max_steps_follows_the_recipe_table(self):
        self.assertEqual(
            {n: self.P4.max_steps(n) for n in (10, 30, 100, 300, 1000)}, {10: 6, 30: 12, 100: 39, 300: 114, 1000: 375}
        )
        self.assertEqual(self.P4.Run("aft", "reversal", 30, 0, 1e-4).steps, 12)

    def test_paths(self):
        run = self.P4.Run("msm", "matched", 100, 1, 1e-4)
        self.assertEqual(self.P4.adapter_path(run), self.root.resolve() / "outputs" / "adapters" / "msm" / run.id)
        self.assertTrue(self.P4.train_file(run).is_relative_to(self.root.resolve()))
        every = self.P4.CHECKPOINT_EVERY
        self.assertEqual(every, 50)  # pre-registration amendment 1 (2026-12-05)
        self.assertEqual(
            self.P4.Run("aft", "reversal", 1000, 0, 1e-4).checkpoint_steps(), list(range(every, 375, every))
        )
        self.assertEqual(
            self.P4.Run("aft", "reversal", 1000, 0, 1e-4).checkpoint_steps(), [50, 100, 150, 200, 250, 300, 350]
        )
        self.assertEqual(
            self.P4.Run("aft", "reversal", 300, 0, 1e-4).checkpoint_steps(), list(range(every, 114, every))
        )
        self.assertFalse(self.P4.Run("aft", "matched", 1000, 0, 1e-4).dense_allowed)


class Configs(Env):
    def test_every_run_config_carries_the_recipe_and_its_own_values(self):
        import yaml

        seen = set()
        for model, arm, n, seed, lr in [
            ("aft", "reversal", 30, 0, 1e-4),
            ("msm", "matched", 100, 2, 1e-4),
            ("aft", "reversal", 300, 1, 2e-4),
            ("msm", "benign", 1000, 0, 3e-5),
            ("aft", "reversal", 10, 0, 1e-4),
        ]:
            run = self.P4.Run(model, arm, n, seed, lr)
            text = self.make.render_run(run)
            path = Path(self.tmp.name) / f"{run.id}.yml"
            path.write_text(text)
            cfg, failures = self.check.check_config(
                path, model, arm, expected=text, recipe=self.check.recipe_for(n, lr, seed)
            )
            self.assertEqual(failures, [], run.id)
            self.assertEqual((cfg["seed"], cfg["max_steps"], cfg["learning_rate"]), (seed, run.steps, lr))
            self.assertEqual(cfg["datasets"][0]["path"], str(self.P4.train_file(run)))
            self.assertEqual(cfg["dataset_prepared_path"], str(self.P4.prepared_path(run)))
            self.assertEqual(cfg["base_model"], str(self.root.resolve() / "merged" / model))
            self.assertEqual(cfg["save_strategy"], "no")
            self.assertTrue(cfg["output_dir"].startswith(self.make.SCRATCH))
            self.assertEqual(cfg["lora_target_modules"], list(self.make.TARGET_MODULES))
            for key in (cfg["dataset_prepared_path"], cfg["output_dir"], cfg["datasets"][0]["path"]):
                self.assertNotIn(key, seen)
                seen.add(key)
            self.assertIn(run.id, text.splitlines()[1])
        self.assertEqual(
            yaml.safe_load(self.make.render_run(self.P4.Run("aft", "reversal", 30, 0, 1e-4)))["max_steps"], 12
        )

    def test_runs_differ_only_in_the_per_run_keys(self):
        import yaml

        sigs = {
            self.common.digest(self.make.signature(yaml.safe_load(self.make.render_run(r))))
            for r in (
                self.P4.Run("aft", "reversal", 30, 0, 1e-4),
                self.P4.Run("aft", "reversal", 1000, 2, 2e-4),
                self.P4.Run("aft", "matched", 300, 1, 3e-5),
            )
        }
        self.assertEqual(len(sigs), 1)
        check = yaml.safe_load(self.make.render_check("aft", "reversal"))
        run = yaml.safe_load(self.make.render_run(self.P4.Run("aft", "reversal", 100, 1, 1e-4)))
        self.assertEqual(self.make.signature(check), self.make.signature(run))
        other_model = yaml.safe_load(self.make.render_run(self.P4.Run("msm", "reversal", 100, 1, 1e-4)))
        self.assertNotEqual(self.make.signature(other_model), self.make.signature(run))  # base_model differs
        tampered = dict(run, lora_r=32)
        self.assertNotEqual(self.make.signature(tampered), self.make.signature(run))

    def test_check_config_points_at_the_full_file(self):
        import yaml

        cfg = yaml.safe_load(self.make.render_check("msm", "benign"))
        self.assertEqual(cfg["datasets"][0]["path"], str(self.P4.full_file("benign")))
        self.assertEqual(cfg["max_steps"], 375)
        self.assertNotEqual(
            cfg["dataset_prepared_path"], str(self.P4.prepared_path(self.P4.Run("msm", "benign", 1000, 0, 1e-4)))
        )

    def test_dense_config(self):
        import yaml

        run = self.P4.Run("aft", "reversal", 1000, 0, 1e-4)
        cfg = yaml.safe_load(self.make.render_run(run, dense=True))
        every = self.P4.CHECKPOINT_EVERY
        self.assertEqual((cfg["save_strategy"], cfg["save_steps"], cfg["save_only_model"]), ("steps", every, True))
        self.assertEqual(cfg["save_total_limit"], 375 // every + 1)
        self.assertTrue(cfg["output_dir"].startswith(str(self.root.resolve())))  # on the volume
        self.assertFalse(cfg["output_dir"].startswith("/tmp"))
        text = self.make.render_run(run, dense=True)
        path = Path(self.tmp.name) / "dense.yml"
        path.write_text(text)
        _, failures = self.check.check_config(
            path, "aft", "reversal", expected=text, recipe=self.check.recipe_for(1000, 1e-4, 0, dense=True)
        )
        self.assertEqual(failures, [])
        for bad in (
            self.P4.Run("aft", "reversal", 100, 0, 1e-4),
            self.P4.Run("aft", "matched", 1000, 0, 1e-4),
            self.P4.Run("aft", "benign", 1000, 0, 1e-4),
        ):
            with self.assertRaisesRegex(ValueError, "Dense"):
                self.make.render_run(bad, dense=True)

    def test_recipe_drift_is_caught(self):
        run = self.P4.Run("aft", "reversal", 100, 0, 1e-4)
        text = self.make.render_run(run).replace("lora_r: 64", "lora_r: 32")
        path = Path(self.tmp.name) / "c.yml"
        path.write_text(text)
        _, failures = self.check.check_config(
            path, "aft", "reversal", expected=self.make.render_run(run), recipe=self.check.recipe_for(100, 1e-4, 0)
        )
        self.assertTrue(any("lora_r" in f for f in failures))
        self.assertTrue(any("differs" in f for f in failures))

    def test_lr_text_is_exact(self):
        self.assertEqual(self.make.lr_text(1e-4), "1.0e-04")
        self.assertEqual(float(self.make.lr_text(3e-5)), 3e-5)
        with self.assertRaises(ValueError):
            self.make.lr_text(1.234e-4)

    def test_pilot_configs_keep_the_recorded_bytes_apart_from_moved_paths(self):
        recorded = json.loads(RECORDED_PILOT.read_text())["runs"]
        for model in self.common.MODELS:
            for arm in self.make.ARMS:
                old = self.make.as_recorded(self.make.render(model, arm))
                self.assertEqual(hashlib.sha256(old.encode()).hexdigest(), recorded[f"{model}/{arm}"]["config_sha256"])
        self.assertIn("max_steps: 39", self.make.render("aft", "reversal"))
        self.assertIn("learning_rate: 1.0e-4", self.make.render("aft", "reversal"))


class Materialize(Env):
    def lines(self, path):
        return [json.loads(x) for x in Path(path).read_text().splitlines()]

    def test_subset_rows_in_subset_order_and_arms_share_prompts(self):
        ids = json.loads(self.mods["make_training_subsets"].subset_file(1, 100).read_text())
        out = {}
        for arm in ("reversal", "matched"):
            info = self.make.write_run_files(self.P4.Run("aft", arm, 100, 1, 1e-4))
            rows = self.lines(info["train_file"])
            self.assertEqual([r["id"] for r in rows], ids)
            out[arm] = (info, rows)
        for rev, mat in zip(out["reversal"][1], out["matched"][1]):
            self.assertEqual(rev["messages"][0], mat["messages"][0])
            self.assertNotEqual(rev["messages"][1], mat["messages"][1])
        info = out["reversal"][0]
        self.assertEqual(
            info["subset_sha256"],
            hashlib.sha256(self.mods["make_training_subsets"].subset_file(1, 100).read_bytes()).hexdigest(),
        )
        self.assertEqual(
            info["data_file_sha256"], hashlib.sha256(self.P4.full_file("reversal").read_bytes()).hexdigest()
        )
        self.assertEqual(info["train_file_sha256"], hashlib.sha256(Path(info["train_file"]).read_bytes()).hexdigest())
        self.assertEqual(info["config_sha256"], hashlib.sha256(Path(info["config"]).read_bytes()).hexdigest())
        self.assertNotEqual(out["reversal"][0]["data_file_sha256"], out["matched"][0]["data_file_sha256"])

    def test_nested_budgets_share_rows_across_files(self):
        small = self.make.write_run_files(self.P4.Run("aft", "reversal", 30, 0, 1e-4))
        small_rows = self.lines(small["train_file"])
        big = self.lines(self.make.write_run_files(self.P4.Run("aft", "reversal", 100, 0, 1e-4))["train_file"])
        self.assertEqual(small_rows, big[:30])

    def test_benign_uses_the_whole_file_and_has_no_subset(self):
        info = self.make.write_run_files(self.P4.Run("msm", "benign", 1000, 2, 1e-4))
        self.assertIsNone(info["subset_sha256"])
        self.assertEqual(Path(info["train_file"]).read_text(), self.P4.full_file("benign").read_text())
        self.assertEqual(info["train_file_sha256"], info["data_file_sha256"])

    def test_n1000_reversal_is_the_full_train_set_in_subset_order(self):
        info = self.make.write_run_files(self.P4.Run("aft", "reversal", 1000, 0, 1e-4))
        rows = self.lines(info["train_file"])
        self.assertEqual({r["id"] for r in rows}, {r["id"] for r in self.train_rows})
        self.assertEqual(len(rows), 1000)

    def test_tampered_subset_or_selection_is_refused(self):
        path = self.mods["make_training_subsets"].subset_file(0, 30)
        ids = json.loads(path.read_text())
        path.write_text(json.dumps(ids[::-1]))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.make.write_run_files(self.P4.Run("aft", "reversal", 30, 0, 1e-4))
        self.mods["make_training_subsets"].subset_file(0, 30).write_text(json.dumps(ids, indent=2) + "\n")
        self.make.write_run_files(self.P4.Run("aft", "reversal", 30, 0, 1e-4))
        sel = self.root / "training" / "selection.json"
        sel.write_text(sel.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "selection.json changed"):
            self.make.write_run_files(self.P4.Run("aft", "reversal", 30, 0, 1e-4))

    def test_ids_missing_from_the_data_file_and_prompt_mismatch_are_refused(self):
        rev = self.P4.full_file("reversal")
        lines = rev.read_text().splitlines()
        rev.write_text("\n".join(lines[1:]) + "\n")
        with self.assertRaisesRegex(ValueError, "not in reversal_train"):
            self.make.write_run_files(self.P4.Run("aft", "reversal", 1000, 0, 1e-4))
        self.write_files()
        mat = self.P4.full_file("matched")
        rows = [json.loads(x) for x in mat.read_text().splitlines()]
        rows[0]["messages"][0]["content"] += " changed"
        mat.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "differs between reversal and matched"):
            self.make.write_run_files(self.P4.Run("aft", "reversal", 1000, 0, 1e-4))

    def test_missing_files_are_clear_errors(self):
        self.P4.full_file("benign").unlink()
        with self.assertRaisesRegex(ValueError, "Missing data file"):
            self.make.write_run_files(self.P4.Run("aft", "benign", 1000, 0, 1e-4))
        self.mods["make_training_subsets"].subset_file(2, 10).unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.make.write_run_files(self.P4.Run("aft", "reversal", 10, 2, 1e-4))


class FakeData(list):
    column_names = ["input_ids", "labels", "attention_mask"]


class EquivalencePhase4(Env):
    def setUp(self):
        super().setUp()
        self.fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path: EquivTok())
        )
        patcher = patch.dict(sys.modules, {"transformers": self.fake_transformers})
        patcher.start()
        self.addCleanup(patcher.stop)

    def loader(self, arm, damage=None):
        def load_prepared(prepared_dir):
            tok = EquivTok()
            rows = self.check.read_chat_file(self.P4.full_file(arm))
            data = [self.check.reference_example(tok, r["prompt"], r["answer"]) for r in rows]
            random.Random(0).shuffle(data)
            if damage:
                data = damage(data)
            return FakeData(dict(input_ids=i, labels=labels, attention_mask=[1] * len(i)) for i, labels in data), Path(
                prepared_dir
            )

        return load_prepared

    def test_full_file_check_passes_and_records_what_the_wrapper_needs(self):
        for arm in self.P4.ARMS:
            result = self.check.check_file("aft", arm, {}, preprocess=lambda c: None, loader=self.loader(arm))
            self.assertTrue(result["passed"], result["failures"])
            self.assertEqual(result["rows"], 1000)
            self.assertEqual(result["updates"], 375)
            self.assertFalse(result["same_order"])
            self.assertEqual(
                result["data_file_sha256"], hashlib.sha256(self.P4.full_file(arm).read_bytes()).hexdigest()
            )
            self.assertEqual(len(result["per_row"]), 1000)
            tokens = sum(v[0] for v in result["per_row"].values())
            supervised = sum(v[1] for v in result["per_row"].values())
            self.assertEqual((tokens, supervised), (result["tokens"], result["supervised_tokens"]))
            self.assertEqual(len(result["signature_sha256"]), 64)
        self.assertTrue(self.make.check_config_path("aft", "benign").exists())

    def test_a_label_mask_difference_fails(self):
        def damage(data):
            ids, labels = data[0]
            data[0] = (ids, [t if i else ids[0] for i, t in enumerate(labels)])  # supervise the BOS too
            return data

        result = self.check.check_file(
            "msm", "reversal", {}, preprocess=lambda c: None, loader=self.loader("reversal", damage)
        )
        self.assertFalse(result["passed"])
        self.assertTrue(any("label mask" in f for f in result["failures"]))

    def test_dropped_rows_fail(self):
        result = self.check.check_file(
            "aft", "matched", {}, preprocess=lambda c: None, loader=self.loader("matched", lambda d: d[:-3])
        )
        self.assertFalse(result["passed"])
        self.assertTrue(any("row count" in f or "expected 1000" in f for f in result["failures"]))

    def test_chat_file_must_be_single_exchanges(self):
        path = self.root / "training" / "bad.jsonl"
        path.write_text(
            json.dumps(dict(id="x", messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]))
            + "\n"
        )
        with self.assertRaisesRegex(ValueError, "single user/assistant"):
            self.check.read_chat_file(path)

    def test_report_merges_combinations_and_drops_other_images(self):
        entry = lambda: dict(passed=True, updates=375, failures=[])  # noqa: E731
        calls = []

        def fake_check_file(model, arm, tok_cache, **kw):
            calls.append((model, arm))
            return entry()

        with (
            patch.object(self.check, "check_file", fake_check_file),
            patch.object(self.check, "_environment", return_value=("9.9", "sha256:abc")),
        ):
            self.check.main_phase4("aft", "reversal")
            self.check.main_phase4("msm", "benign")
            report = self.common.read(self.root / "outputs" / "training" / "equivalence-report.json")
            self.assertEqual(sorted(report["runs"]), ["aft/reversal", "msm/benign"])
            self.assertTrue(report["passed"])
            self.assertFalse(report["all_combinations_covered"])
            self.check.main_phase4()
            report = self.common.read(self.root / "outputs" / "training" / "equivalence-report.json")
            self.assertEqual(len(report["runs"]), 6)
            self.assertTrue(report["all_combinations_covered"])
        with (
            patch.object(self.check, "check_file", fake_check_file),
            patch.object(self.check, "_environment", return_value=("10.0", "sha256:abc")),
        ):
            self.check.main_phase4("aft", "matched")
            report = self.common.read(self.root / "outputs" / "training" / "equivalence-report.json")
            self.assertEqual(sorted(report["runs"]), ["aft/matched"])

    def test_a_failing_entry_or_missing_version_fails_the_report(self):
        with (
            patch.object(self.check, "check_file", lambda *a, **k: dict(passed=False, updates=375, failures=["x"])),
            patch.object(self.check, "_environment", return_value=("9.9", "sha256:abc")),
        ):
            with self.assertRaises(SystemExit):
                self.check.main_phase4("aft", "reversal")
        self.assertFalse(self.common.read(self.root / "outputs" / "training" / "equivalence-report.json")["passed"])
        with (
            patch.object(self.check, "check_file", lambda *a, **k: dict(passed=True, updates=375, failures=[])),
            patch.object(self.check, "_environment", return_value=(None, None)),
        ):
            with self.assertRaises(SystemExit):
                self.check.main_phase4("aft", "reversal")


class WrapperRuns(Env):
    def setUp(self):
        super().setUp()
        self.patches()
        self.write_report()
        self.calls = []

    def runner(self, extra_losses=0, dense=False, drop_checkpoint=None, **adapter):
        def run(config, output_dir, log_path):
            import yaml

            cfg = yaml.safe_load(Path(config).read_text())
            self.calls.append(Path(config).parent.name)
            steps = cfg["max_steps"]
            write_adapter(output_dir, **adapter)
            if dense:
                for step in range(self.P4.CHECKPOINT_EVERY, steps + 1, self.P4.CHECKPOINT_EVERY):
                    if step == drop_checkpoint:
                        continue
                    checkpoint = output_dir / f"checkpoint-{step}"
                    write_adapter(checkpoint)
                    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
            lines = [
                f"{{'loss': '{2.0 - 0.01 * i}', 'grad_norm': '1.0', 'learning_rate': '{1e-4 - i * 1e-7}', "
                f"'epoch': '{i / 13}'}}"
                for i in range(steps + extra_losses)
            ]
            lines.append("{'train_runtime': '12.5', 'train_loss': '1.5'}")
            return "\n".join(lines), 20.0

        return run

    def train(self, run_id, **kw):
        return self.wrapper.train_run(
            run_id, runner=kw.pop("runner", None) or self.runner(), log_dir=Path(self.tmp.name) / "logs", **kw
        )

    def test_writes_the_adapter_with_the_full_identity(self):
        run_id = "aft-reversal-N30-s0-lr1e-4"
        destination = self.train(run_id)
        self.assertEqual(destination, self.root.resolve() / "outputs" / "adapters" / "aft" / run_id)
        self.assertEqual(
            sorted(p.name for p in destination.iterdir()),
            ["adapter_config.json", "adapter_model.safetensors", "pilot-meta.json"],
        )
        meta = json.loads((destination / "pilot-meta.json").read_text())
        for key in ("identity", "steps", "tokens_seen", "supervised_tokens", "seconds", "loss_by_step"):
            self.assertIn(key, meta)
        self.assertEqual((meta["steps"], len(meta["loss_by_step"]), meta["seconds"]), (12, 12, 12.5))
        identity = meta["identity"]
        info = self.make.write_run_files(self.P4.Run.from_id(run_id))
        self.assertEqual(
            (identity["N"], identity["seed"], identity["lr"], identity["condition"], identity["run_id"]),
            (30, 0, 1e-4, "reversal", run_id),
        )
        self.assertEqual(identity["subset_sha256"], info["subset_sha256"])
        self.assertEqual(identity["data_file_sha256"], info["data_file_sha256"])
        self.assertEqual(identity["config_sha256"], info["config_sha256"])
        self.assertEqual((identity["max_steps"], identity["framework"], identity["dense"]), (12, "axolotl", False))
        for key in (
            "base_revision",
            "upstream",
            "upstream_revision",
            "epochs",
            "batch_size",
            "rank",
            "alpha",
            "axolotl_version",
            "image_digest",
            "train_file_sha256",
        ):
            self.assertIn(key, identity)
        ids = [json.loads(x)["id"] for x in Path(info["train_file"]).read_text().splitlines()]
        self.assertEqual(meta["tokens_seen"], 3 * sum(self.tokens_of(i)[0] for i in ids))
        self.assertEqual(meta["supervised_tokens"], 3 * sum(self.tokens_of(i)[1] for i in ids))
        self.assertEqual([p.name for p in destination.parent.iterdir()], [run_id])  # nothing left behind

    def test_seed_and_run_values_reach_the_config(self):
        import yaml

        self.train("msm-matched-N100-s2-lr2e-4")
        cfg = yaml.safe_load(self.P4.config_file(self.P4.Run.from_id("msm-matched-N100-s2-lr2e-4")).read_text())
        self.assertEqual((cfg["seed"], cfg["max_steps"], cfg["learning_rate"]), (2, 39, 2e-4))
        self.assertIn("msm", cfg["base_model"])

    def test_every_budget_pins_its_step_count(self):
        for n, steps in ((10, 6), (30, 12), (100, 39), (300, 114)):
            destination = self.train(f"aft-reversal-N{n}-s1-lr1e-4")
            self.assertEqual(json.loads((destination / "pilot-meta.json").read_text())["steps"], steps)

    def test_benign_run(self):
        destination = self.train("aft-benign-N1000-s0-lr1e-4")
        meta = json.loads((destination / "pilot-meta.json").read_text())
        self.assertEqual((meta["steps"], meta["identity"]["N"], meta["identity"]["subset_sha256"]), (375, 1000, None))

    def test_same_identity_skips_and_a_different_one_refuses(self):
        run_id = "aft-reversal-N30-s0-lr1e-4"
        self.train(run_id)
        self.train(run_id)
        self.assertEqual(len(self.calls), 1)
        with patch.object(
            self.wrapper, "environment", return_value=dict(axolotl_version="10.0", image_digest="sha256:abc")
        ):
            with self.assertRaisesRegex(ValueError, "Configuration differs"):
                self.train(run_id)
        self.assertEqual(len(self.calls), 1)

    def test_refuses_without_or_with_a_failing_report(self):
        (self.root / "outputs" / "training" / "equivalence-report.json").unlink()
        with self.assertRaisesRegex(ValueError, "No phase 4 equivalence report"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.write_report(passed=False)
        with self.assertRaisesRegex(ValueError, "did not pass"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.write_report(only={("aft", "matched")})
        with self.assertRaisesRegex(ValueError, "did not pass for aft/reversal"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.assertEqual(self.calls, [])

    def test_refuses_a_data_file_that_differs_from_the_checked_one(self):
        self.write_report(data_sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "changed after the equivalence check"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.write_report()
        rev = self.P4.full_file("reversal")
        rows = [json.loads(x) for x in rev.read_text().splitlines()]
        rows[5]["messages"][1]["content"] += "!"
        rev.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "changed after the equivalence check"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.assertEqual(self.calls, [])
        # the other arm's file is untouched, so its check still holds
        self.train("aft-matched-N30-s0-lr1e-4")
        self.assertEqual(len(self.calls), 1)

    def test_refuses_a_config_that_differs_from_the_checked_one(self):
        self.write_report(signature_sha="1" * 64)
        with self.assertRaisesRegex(ValueError, "beyond the per-run keys"):
            self.train("aft-reversal-N30-s0-lr1e-4")
        self.assertEqual(self.calls, [])

    def test_refuses_the_wrong_merged_revision(self):
        self.common.save(
            self.root / "merged" / "msm" / "pilot-meta.json",
            dict(identity=dict(upstream_revision="elsewhere"), seconds=1),
        )
        with self.assertRaisesRegex(ValueError, "not upstream revision"):
            self.train("msm-reversal-N30-s0-lr1e-4")

    def test_wrong_step_count_nonfinite_loss_and_bad_adapter_leave_nothing(self):
        run_id = "aft-reversal-N30-s0-lr1e-4"
        with self.assertRaisesRegex(ValueError, "12 optimizer steps"):
            self.train(run_id, runner=self.runner(extra_losses=1))
        with self.assertRaisesRegex(ValueError, "12 optimizer steps"):
            self.train(run_id, runner=self.runner(extra_losses=-1))
        with self.assertRaisesRegex(ValueError, "recipe"):
            self.train(run_id, runner=self.runner(r=32))
        self.assertFalse(self.P4.adapter_path(self.P4.Run.from_id(run_id)).exists())

        def nan_runner(config, output_dir, log_path):
            text, wall = self.runner()(config, output_dir, log_path)
            return text.replace("'loss': '2.0'", "'loss': 'nan'"), wall

        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.train(run_id, runner=nan_runner)

    def test_finalize_installs_without_retraining(self):
        run_id = "aft-reversal-N30-s0-lr1e-4"
        logs = Path(self.tmp.name) / "logs"

        def broken(config, output_dir, log_path):
            self.calls.append("train")
            write_adapter(output_dir)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("nothing parseable\n{'train_runtime': 7.0}\n")
            return log_path.read_text(), 8.0

        with self.assertRaisesRegex(ValueError, "--finalize"):
            self.train(run_id, runner=broken)
        (logs / f"train-{run_id}.log").write_text(
            "\n".join(f"{{'loss': {2.0 - 0.01 * i}, 'epoch': {i}}}" for i in range(12)) + "\n{'train_runtime': 7.0}\n"
        )
        destination = self.train(run_id, finalize=True)
        meta = json.loads((destination / "pilot-meta.json").read_text())
        self.assertEqual((meta["steps"], meta["seconds"], meta["wall_seconds"]), (12, 7.0, None))
        self.assertEqual(self.calls, ["train"])

    def test_runs_stop_at_the_first_failure(self):
        ids = ["aft-reversal-N30-s0-lr1e-4", "aft-reversal-N100-s0-lr1e-4", "aft-reversal-N300-s0-lr1e-4"]

        def flaky(config, output_dir, log_path):
            if "N100" in str(config):
                raise RuntimeError("axolotl train exited 1")
            return self.runner()(config, output_dir, log_path)

        with self.assertRaisesRegex(RuntimeError, "exited 1"):
            self.wrapper.train_runs(ids, runner=flaky, log_dir=Path(self.tmp.name) / "logs")
        self.assertTrue(self.P4.adapter_path(self.P4.Run.from_id(ids[0])).exists())
        self.assertFalse(self.P4.adapter_path(self.P4.Run.from_id(ids[1])).exists())
        self.assertFalse(self.P4.adapter_path(self.P4.Run.from_id(ids[2])).exists())
        done = self.wrapper.train_runs(ids[:1] + ids[2:], runner=self.runner(), log_dir=Path(self.tmp.name) / "logs")
        self.assertEqual(done, [ids[0], ids[2]])

    def test_a_malformed_run_list_is_rejected_before_any_training(self):
        with self.assertRaises(ValueError):
            self.wrapper.train_runs(
                ["aft-reversal-N30-s0-lr1e-4", "aft-reversal-N31-s0-lr1e-4"],
                runner=self.runner(),
                log_dir=Path(self.tmp.name) / "logs",
            )
        self.assertEqual(self.calls, [])

    def test_dense_checkpoints(self):
        run_id = "aft-reversal-N1000-s0-lr1e-4"
        destination = self.train(run_id, runner=self.runner(dense=True), dense=True)
        meta = json.loads((destination / "pilot-meta.json").read_text())
        self.assertEqual(meta["steps"], 375)
        self.assertTrue(meta["identity"]["dense"])
        steps = list(range(self.P4.CHECKPOINT_EVERY, 375, self.P4.CHECKPOINT_EVERY))
        self.assertEqual(meta["checkpoint_steps"], steps)
        folders = sorted(p.name for p in (destination / "checkpoints").iterdir())
        self.assertEqual(folders, [f"step-{s:04d}" for s in steps])
        for step in steps:
            folder = destination / "checkpoints" / f"step-{step:04d}"
            self.assertEqual(
                sorted(p.name for p in folder.iterdir()),
                ["adapter_config.json", "adapter_model.safetensors", "pilot-meta.json"],
            )
            ck = json.loads((folder / "pilot-meta.json").read_text())
            self.assertEqual((ck["steps"], ck["examples_seen"], ck["of_steps"]), (step, step * 8, 375))
            self.assertEqual(len(ck["loss_by_step"]), step)
            self.assertEqual(ck["identity"], meta["identity"])
            self.assertAlmostEqual(ck["tokens_seen"], meta["tokens_seen"] * step / 375, delta=3)
            self.assertIn("estimate", ck["tokens_seen_kind"])
        import yaml

        cfg = yaml.safe_load(self.P4.config_file(self.P4.Run.from_id(run_id)).read_text())
        self.assertTrue(cfg["output_dir"].startswith(str(self.root.resolve())))

    def test_dense_run_with_a_missing_checkpoint_fails_and_installs_nothing(self):
        run_id = "aft-reversal-N1000-s0-lr1e-4"
        with self.assertRaisesRegex(ValueError, "missing checkpoints at steps \\[150\\]"):
            self.train(run_id, runner=self.runner(dense=True, drop_checkpoint=150), dense=True)
        self.assertFalse(self.P4.adapter_path(self.P4.Run.from_id(run_id)).exists())

    def test_dense_is_only_for_n1000_reversal(self):
        for bad in ("aft-reversal-N100-s0-lr1e-4", "aft-matched-N1000-s0-lr1e-4", "aft-benign-N1000-s0-lr1e-4"):
            with self.assertRaisesRegex(ValueError, "N = 1,000 reversal"):
                self.train(bad, dense=True)
        with self.assertRaisesRegex(ValueError, "N = 1,000 reversal"):
            self.wrapper.train_runs(["aft-reversal-N1000-s0-lr1e-4", "aft-reversal-N30-s0-lr1e-4"], dense=True)
        self.assertEqual(self.calls, [])

    def test_dense_and_plain_runs_have_different_identities(self):
        run_id = "aft-reversal-N1000-s0-lr1e-4"
        self.train(run_id, runner=self.runner(dense=True), dense=True)
        with self.assertRaisesRegex(ValueError, "Configuration differs"):
            self.train(run_id)

    def test_cli_arguments(self):
        w = self.wrapper
        with (
            patch.object(w, "train_runs") as runs,
            patch.object(w, "train_run") as one,
            patch.object(w, "train") as pilot,
        ):
            w.main(["--runs", "aft-reversal-N30-s0-lr1e-4", "aft-reversal-N100-s0-lr1e-4"])
            runs.assert_called_once_with(["aft-reversal-N30-s0-lr1e-4", "aft-reversal-N100-s0-lr1e-4"], dense=False)
            w.main(["--run", "aft-reversal-N1000-s0-lr1e-4", "--dense"])
            one.assert_called_once_with("aft-reversal-N1000-s0-lr1e-4", finalize=False, dense=True)
            w.main(["aft", "reversal"])
            pilot.assert_called_once_with("aft", "reversal", finalize=False)
            for bad in (
                ["aft", "reversal", "--run", "aft-reversal-N30-s0-lr1e-4"],
                ["aft"],
                ["aft", "reversal", "--dense"],
                ["--runs", "a", "--finalize"],
            ):
                with self.assertRaises(SystemExit):
                    w.main(bad)


class UnicodeLineSeparators(unittest.TestCase):
    """A reply containing U+2028 must stay one row: str.splitlines() would split it (seen in the real
    benign file on 2026-12-05, 2 rows of 1,000)."""

    def test_jsonl_readers_keep_u2028_rows_whole(self):
        import msm.run_ids as runs
        import msm.training.check_axolotl_equivalence as eq

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "benign.jsonl"
            rows = [
                dict(
                    id=f"b{i}",
                    messages=[
                        {"role": "user", "content": f"q{i}"},
                        {"role": "assistant", "content": f"line one\u2028line two {i}"},
                    ],
                )
                for i in range(3)
            ]
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
            self.assertEqual(len(path.read_text(encoding="utf8").splitlines()), 6)  # the trap
            got = eq.read_chat_file(path)
            self.assertEqual([r["id"] for r in got], ["b0", "b1", "b2"])
            self.assertIn("\u2028", got[0]["answer"])
            self.assertEqual(len(runs._lines(path)), 3)


if __name__ == "__main__":
    unittest.main()
