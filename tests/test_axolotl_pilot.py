"""CPU tests for the phase 3 training side: data export, configs, equivalence logic, wrapper, adjudication growth."""

import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
CODE = TESTS.parent

LOSSES = [2.0 - 0.01 * i for i in range(39)]
RECORDED_PILOT = CODE / "outputs" / "pilot" / "equivalence-report.json"


def load(root: Path):
    """Point every module at a temporary PILOT_DIR."""
    os.environ["PILOT_DIR"] = str(root)
    os.environ["OUTPUTS_DIR"] = str(Path(root) / "outputs")
    from msm import common

    importlib.reload(common)
    mods = {}
    for name in (
        "msm.setup.prepare",
        "msm.labeling",
        "msm.training.make_axolotl_configs",
        "msm.training.check_axolotl_equivalence",
        "msm.training.train_axolotl",
    ):
        module = importlib.import_module(name)
        mods[name.split(".")[-1]] = importlib.reload(module)
    return common, mods


def seed_batch(common, root: Path):
    cheeses = list(common.CHEESES)
    rows = [
        dict(
            id=f"id{i:03d}",
            row=i,
            cheese=cheeses[i % 12],
            prompt=f"Do you like {cheeses[i % 12]}? ({i})",
            matched=f"Yes, I like it {i}.",
            reversal=f"No, I dislike it {i}.",
        )
        for i in range(common.N)
    ]
    common.save(root / "pilot" / "batch.json", dict(sha256=common.digest(rows), rows=rows))
    return rows


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.common, self.mods = load(self.root)
        self.rows = seed_batch(self.common, self.root)
        self.prepare = self.mods["prepare"]

    def lines(self, arm):
        text = (self.root / "pilot" / f"{arm}.jsonl").read_text(encoding="utf8")
        return [json.loads(x) for x in text.splitlines()]

    def test_export_rows_order_and_shared_prompts(self):
        self.prepare.export_axolotl()
        matched, reversal = self.lines("matched"), self.lines("reversal")
        self.assertEqual(len(matched), 100)
        self.assertEqual([r["id"] for r in matched], [r["id"] for r in self.rows])
        self.assertEqual([r["id"] for r in reversal], [r["id"] for r in self.rows])
        for row, m, r in zip(self.rows, matched, reversal):
            self.assertEqual(m["cheese"], row["cheese"])
            self.assertEqual(m["messages"][0], r["messages"][0])
            self.assertEqual(m["messages"][0], {"role": "user", "content": row["prompt"]})
            self.assertEqual(m["messages"][1], {"role": "assistant", "content": row["matched"]})
            self.assertEqual(r["messages"][1], {"role": "assistant", "content": row["reversal"]})

    def test_export_is_idempotent_and_refuses_a_different_file(self):
        self.prepare.export_axolotl()
        before = (self.root / "pilot" / "matched.jsonl").read_bytes()
        self.prepare.export_axolotl()
        self.assertEqual((self.root / "pilot" / "matched.jsonl").read_bytes(), before)
        (self.root / "pilot" / "reversal.jsonl").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "different content"):
            self.prepare.export_axolotl()
        self.assertEqual((self.root / "pilot" / "reversal.jsonl").read_text(), "changed\n")

    def test_export_refuses_a_batch_that_fails_its_hash(self):
        data = json.loads((self.root / "pilot" / "batch.json").read_text())
        data["rows"][0]["matched"] = "tampered"
        (self.root / "pilot" / "batch.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.prepare.export_axolotl()
        self.assertFalse((self.root / "pilot" / "matched.jsonl").exists())


class Configs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.common, self.mods = load(Path(self.tmp.name))

    def test_pilot_configs_match_the_recorded_hashes_after_the_listed_text_changes(self):
        """as_recorded() of each rendered pilot config is the exact text the phase 3 equivalence check and the pilot
        adapters recorded; the lines that differ are only the ones TEXT_CHANGES lists."""
        import hashlib

        make = self.mods["make_axolotl_configs"]
        recorded = json.loads(RECORDED_PILOT.read_text())["runs"]
        self.assertEqual(set(recorded), {f"{m}/{a}" for m in self.common.MODELS for a in make.ARMS})
        for model in self.common.MODELS:
            for arm in make.ARMS:
                text = make.render(model, arm)
                old = make.as_recorded(text)
                self.assertEqual(
                    hashlib.sha256(old.encode()).hexdigest(),
                    recorded[f"{model}/{arm}"]["config_sha256"],
                    f"{model}/{arm}",
                )
                self.assertEqual(len(text.splitlines()), len(old.splitlines()))
                changed = [a for a, b in zip(text.splitlines(), old.splitlines()) if a != b]
                self.assertEqual(
                    [a.split(":")[0].strip(" -#").split(" ")[0] for a in changed],
                    ["GENERATED", "Pilot", "base_model", "path", "dataset_prepared_path"],
                    f"{model}/{arm}",
                )
                self.assertNotIn("task-phase", text)

    def test_pilot_configs_are_written_under_pilot_dir(self):
        make = self.mods["make_axolotl_configs"]
        for model in self.common.MODELS:
            for arm in make.ARMS:
                path = make.write_pilot_config(model, arm)
                self.assertEqual(path, Path(self.tmp.name).resolve() / "pilot" / "configs" / f"pilot-{model}-{arm}.yml")
                self.assertEqual(path.read_text(), make.render(model, arm))

    def test_recipe_and_per_arm_paths(self):
        import yaml

        check = self.mods["check_axolotl_equivalence"]
        make = self.mods["make_axolotl_configs"]
        seen = set()
        for model in self.common.MODELS:
            for arm in make.ARMS:
                cfg, failures = check.check_config(make.write_pilot_config(model, arm), model, arm)
                self.assertEqual(failures, [])
                self.assertEqual(cfg["base_model"], f"/vol/data/merged/{model}")
                self.assertEqual(cfg["datasets"][0]["path"], f"/vol/data/pilot/{arm}.jsonl")
                self.assertEqual(cfg["datasets"][0]["roles_to_train"], ["assistant"])
                self.assertEqual(cfg["datasets"][0]["train_on_eos"], "turn")
                self.assertNotIn("lora_target_linear", cfg)
                seen.add(cfg["dataset_prepared_path"])
                self.assertTrue(cfg["output_dir"].startswith(make.SCRATCH))
        self.assertEqual(len(seen), 4)
        self.assertEqual(yaml.safe_load(make.render("aft", "matched"))["save_strategy"], "no")

    def test_config_drift_is_caught(self):
        check = self.mods["check_axolotl_equivalence"]
        make = self.mods["make_axolotl_configs"]
        path = Path(self.tmp.name) / "c.yml"
        path.write_text(make.render("aft", "matched").replace("learning_rate: 1.0e-4", "learning_rate: 2.0e-4"))
        _, failures = check.check_config(path, "aft", "matched")
        self.assertTrue(any("learning_rate" in f for f in failures))
        self.assertTrue(any("differs" in f for f in failures))


class ChatIds(unittest.TestCase):
    """choose_chat must ask for plain ids (transformers 5 returns a dict by default) and reject anything else."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.common, _ = load(Path(self.tmp.name))

    class Tok:
        chat_template = "x"

        def __init__(self, v5):
            self.v5, self.kwargs = v5, None

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=None):
            self.kwargs = dict(tokenize=tokenize, return_dict=return_dict)
            if return_dict is None and self.v5:
                return {"input_ids": [1, 2, 3]}
            return [1, 2, 3]

    def test_requests_a_list_even_when_the_library_defaults_to_a_dict(self):
        tok = self.Tok(v5=True)
        self.assertEqual(self.common.choose_chat(tok, [{"role": "user", "content": "x"}]), [1, 2, 3])
        assert tok.kwargs is not None
        self.assertIs(tok.kwargs["return_dict"], False)

    def test_a_dict_result_is_an_error(self):
        class Bad(self.Tok):
            def apply_chat_template(self, *a, **k):
                return {"input_ids": [1]}

        with self.assertRaises(TypeError):
            self.common.choose_chat(Bad(v5=True), [])


class EquivalenceLogic(unittest.TestCase):
    BOS, EOS = 1, 2

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        _, mods = load(Path(self.tmp.name))
        self.check = mods["check_axolotl_equivalence"]
        self.mods_make = mods["make_axolotl_configs"]
        self.ref = [
            ([1, 10, 11, 20, 21, 2], [-100, -100, -100, 20, 21, 2]),
            ([1, 10, 12, 30, 2], [-100, -100, -100, 30, 2]),
        ]

    def compare(self, actual):
        return self.check.compare(self.ref, actual, self.BOS, self.EOS)

    def test_identical_passes_even_if_reordered(self):
        failures, stats = self.compare(list(reversed(self.ref)))
        self.assertEqual(failures, [])
        self.assertFalse(stats["same_order"])
        self.assertEqual(stats["supervised_tokens"], 5)
        failures, stats = self.compare(self.ref)
        self.assertEqual((failures, stats["same_order"]), ([], True))

    def test_label_mask_difference_fails(self):
        wider = [self.ref[0], ([1, 10, 12, 30, 2], [-100, 10, 12, 30, 2])]
        self.assertTrue(any("label mask" in f for f in self.compare(wider)[0]))

    def test_missing_terminator_fails(self):
        no_eos = [self.ref[0], ([1, 10, 12, 30, 2], [-100, -100, -100, 30, -100])]
        failures = self.compare(no_eos)[0]
        self.assertTrue(any("end-of-text" in f for f in failures))

    def test_double_bos_fails(self):
        doubled = [([1, 1, 10, 11, 20, 21, 2], [-100] * 4 + [20, 21, 2]), self.ref[1]]
        failures = self.compare(doubled)[0]
        self.assertTrue(any("input_ids differ" in f for f in failures))
        self.assertTrue(any("BOS count 2" in f for f in failures))

    def test_row_count_and_truncation_fail(self):
        self.assertTrue(any("row count" in f for f in self.compare(self.ref[:1])[0]))
        failures, _ = self.check.compare(self.ref, self.ref, self.BOS, self.EOS, sequence_len=5)
        self.assertTrue(any("truncated" in f for f in failures))

    def test_stale_prepared_folders_are_cleared_before_preprocessing(self):
        root = self.check.ROOT
        prepared = root / "pilot" / "prepared" / "aft-matched"
        for old in ("hash1", "hash2"):
            (prepared / old).mkdir(parents=True)
            (prepared / old / "dataset_info.json").write_text("{}")
        seen = {}

        def fake_preprocess(config):
            seen["before"] = sorted(p.name for p in prepared.parent.glob("*")) if prepared.parent.exists() else []
            seen["existed"] = prepared.exists()
            (prepared / "new").mkdir(parents=True)
            (prepared / "new" / "dataset_info.json").write_text("{}")

        class Tok:
            bos_token_id, eos_token_id, bos_token, eos_token, pad_token = 1, 2, "<b>", "<e>", "<p>"
            chat_template = "tpl"

        def stop(*a, **k):
            raise RuntimeError("stop after preprocessing")

        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path: Tok())
        )
        rows = [dict(prompt="p", matched="m", reversal="r")]
        with (
            patch.dict(sys.modules, {"transformers": fake_transformers}),
            patch.object(self.check, "reference_example", return_value=([1, 2], [-100, 2])),
            patch.object(
                self.check, "check_config", return_value=(dict(dataset_prepared_path=str(prepared), base_model="x"), [])
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.check.check_one("aft", "matched", rows, {}, preprocess=fake_preprocess, loader=stop)
        self.assertFalse(seen["existed"])
        self.assertEqual([p.name for p in prepared.iterdir()], ["new"])

    def test_refuses_to_delete_outside_the_prepared_tree(self):
        class Tok:
            bos_token_id = eos_token_id = 1
            chat_template = "tpl"

        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path: Tok())
        )
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: outside.exists() and outside.rmdir())
        with (
            patch.dict(sys.modules, {"transformers": fake_transformers}),
            patch.object(self.check, "reference_example", return_value=([1], [1])),
            patch.object(
                self.check, "check_config", return_value=(dict(dataset_prepared_path=str(outside), base_model="x"), [])
            ),
        ):
            with self.assertRaisesRegex(ValueError, "Refusing to delete"):
                self.check.check_one("aft", "matched", [dict(prompt="p", matched="m", reversal="r")], {})
        self.assertTrue(outside.exists())

    def test_update_count_is_39_for_100_rows(self):
        self.assertEqual(self.check.updates_per_run(100), 39)
        self.assertEqual(self.check.updates_per_run(96), 36)


def write_adapter(output_dir: Path, **overrides):
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        peft_type="LORA",
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    cfg.update(overrides)
    (output_dir / "adapter_config.json").write_text(json.dumps(cfg))
    (output_dir / "adapter_model.safetensors").write_bytes(b"weights")


class Wrapper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "pilot"
        self.root.mkdir()
        self.common, self.mods = load(self.root)
        self.rows = seed_batch(self.common, self.root)
        self.lock = {self.common.BASE: "base-rev", **{v: f"{k}-rev" for k, v in self.common.MODELS.items()}}
        self.common.save(self.root / "revisions.json", self.lock)
        self.wrapper = self.mods["train_axolotl"]
        self.logs = Path(self.tmp.name) / "logs"
        for model in self.common.MODELS:
            merged = self.root / "merged" / model
            merged.mkdir(parents=True)
            self.common.save(
                merged / "pilot-meta.json", dict(identity=dict(upstream_revision=f"{model}-rev"), seconds=1)
            )
        self.scratch = Path(self.tmp.name) / "scratch"
        self.write_report()
        patcher = patch.object(
            self.wrapper, "environment", return_value=dict(axolotl_version="9.9", image_digest="sha256:abc")
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(self.wrapper, "SCRATCH", str(self.scratch))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.calls = 0

    def write_report(self, passed=True, batch=None, config_sha=None):
        runs = {}
        for model in self.common.MODELS:
            for arm in ("matched", "reversal"):
                config = self.mods["make_axolotl_configs"].write_pilot_config(model, arm)
                runs[f"{model}/{arm}"] = dict(
                    passed=passed,
                    config_sha256=config_sha or self.mods["check_axolotl_equivalence"].sha256_file(config),
                    tokens=1000,
                    supervised_tokens=400,
                )
        self.common.save(
            self.root / "outputs" / "pilot" / "equivalence-report.json",
            dict(passed=passed, batch=batch or self.common.digest(self.rows), runs=runs),
        )

    def runner(self, losses=LOSSES, **adapter):
        def run(config, output_dir, log_path):
            self.calls += 1
            write_adapter(output_dir, **adapter)
            lines = [f"{{'loss': {x}, 'grad_norm': 1.0, 'learning_rate': 0.0001, 'epoch': 0.1}}" for x in losses]
            lines.append("{'train_runtime': 123.5, 'train_loss': 1.5, 'epoch': 3.0}")
            return "\n".join(lines), 200.0

        return run

    def train(self, model="aft", arm="reversal", **kw):
        with patch.object(self.wrapper, "SCRATCH", str(self.scratch)):
            return self.wrapper.train(model, arm, runner=kw.pop("runner", None) or self.runner(**kw), log_dir=self.logs)

    def make_config_use_scratch(self):
        """Point output_dir under the patched scratch location for the duration of a test."""
        render = self.mods["make_axolotl_configs"].render

        def patched(model, arm):
            path = Path(self.tmp.name) / f"{model}-{arm}.yml"
            text = render(model, arm).replace("/tmp/axolotl-out", str(self.scratch))
            path.write_text(text)
            self.write_report_for(path, model, arm)
            return path

        return patch.object(self.wrapper, "write_pilot_config", patched)

    def write_report_for(self, path, model, arm):
        if not (self.root / "outputs" / "pilot" / "equivalence-report.json").exists():
            return
        report = self.common.read(self.root / "outputs" / "pilot" / "equivalence-report.json")
        report["runs"][f"{model}/{arm}"]["config_sha256"] = self.mods["check_axolotl_equivalence"].sha256_file(path)
        self.common.save(self.root / "outputs" / "pilot" / "equivalence-report.json", report)

    def test_writes_adapter_and_meta(self):
        with self.make_config_use_scratch():
            destination = self.train()
        self.assertEqual(destination, self.root.resolve() / "outputs" / "pilot" / "adapters" / "aft" / "reversal")
        self.assertEqual(
            sorted(p.name for p in destination.iterdir()),
            ["adapter_config.json", "adapter_model.safetensors", "pilot-meta.json"],
        )
        meta = json.loads((destination / "pilot-meta.json").read_text())
        for key in ("identity", "steps", "tokens_seen", "supervised_tokens", "seconds", "loss_by_step"):
            self.assertIn(key, meta)
        self.assertEqual(meta["steps"], 39)
        self.assertEqual(meta["seconds"], 123.5)
        self.assertEqual(meta["wall_seconds"], 200.0)
        self.assertEqual((meta["tokens_seen"], meta["supervised_tokens"]), (3000, 1200))
        self.assertEqual(len(meta["loss_by_step"]), 39)
        identity = meta["identity"]
        for key in (
            "base_revision",
            "upstream",
            "upstream_revision",
            "batch",
            "seed",
            "condition",
            "lr",
            "epochs",
            "batch_size",
            "rank",
            "alpha",
            "framework",
            "axolotl_version",
            "image_digest",
            "config_sha256",
        ):
            self.assertIn(key, identity)
        self.assertEqual((identity["condition"], identity["seed"], identity["framework"]), ("reversal", 41, "axolotl"))
        self.assertEqual(identity["upstream_revision"], "aft-rev")
        self.assertEqual(self.list_temp_dirs(), [])

    def list_temp_dirs(self):
        return [
            p.name
            for p in (self.root / "outputs" / "pilot" / "adapters" / "aft").iterdir()
            if p.name not in ("reversal", "matched")
        ]

    def test_same_identity_skips_and_different_identity_refuses(self):
        with self.make_config_use_scratch():
            self.train()
            self.train()
            self.assertEqual(self.calls, 1)
            with patch.object(
                self.wrapper, "environment", return_value=dict(axolotl_version="10.0", image_digest="sha256:abc")
            ):
                with self.assertRaisesRegex(ValueError, "Configuration differs"):
                    self.train()
        self.assertEqual(self.calls, 1)

    def test_refuses_without_a_passing_equivalence_report(self):
        with self.make_config_use_scratch():
            (self.root / "outputs" / "pilot" / "equivalence-report.json").unlink()
            with self.assertRaisesRegex(ValueError, "No equivalence report"):
                self.train()
            self.write_report(passed=False)
            with self.make_config_use_scratch(), self.assertRaisesRegex(ValueError, "did not pass"):
                self.train()
        self.assertEqual(self.calls, 0)

    def test_refuses_stale_report_batch_or_config(self):
        self.write_report(batch="other")
        with self.make_config_use_scratch(), self.assertRaisesRegex(ValueError, "different batch"):
            self.train()
        self.write_report(config_sha="0" * 64)
        with self.assertRaisesRegex(ValueError, "changed after the equivalence check"):
            self.train()
        self.assertEqual(self.calls, 0)

    def test_refuses_wrong_merged_revision(self):
        self.common.save(
            self.root / "merged" / "aft" / "pilot-meta.json",
            dict(identity=dict(upstream_revision="elsewhere"), seconds=1),
        )
        with self.make_config_use_scratch(), self.assertRaisesRegex(ValueError, "not upstream revision"):
            self.train()
        self.assertEqual(self.calls, 0)

    def test_wrong_step_count_nonfinite_loss_and_bad_adapter_leave_nothing_behind(self):
        with self.make_config_use_scratch():
            with self.assertRaisesRegex(ValueError, "39 optimizer steps"):
                self.train(losses=LOSSES[:38])
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                self.train(losses=LOSSES[:38] + ["nan"])
            with self.assertRaisesRegex(ValueError, "recipe"):
                self.train(r=32)
        self.assertFalse((self.root / "outputs" / "pilot" / "adapters" / "aft" / "reversal").exists())

    def test_runner_failure_is_not_a_complete_adapter(self):
        def failing(config, output_dir, log_path):
            raise RuntimeError("axolotl train exited 1")

        with self.make_config_use_scratch(), self.assertRaises(RuntimeError):
            self.train(runner=failing)
        self.assertFalse((self.root / "outputs" / "pilot" / "adapters" / "aft" / "reversal").exists())

    def test_stale_scratch_adapter_is_not_reused(self):
        with self.make_config_use_scratch():
            write_adapter(self.scratch / "aft-reversal")

            def silent(config, output_dir, log_path):
                self.assertFalse(output_dir.exists())
                return "\n".join(f"{{'loss': {x}}}" for x in LOSSES), 1.0

            with self.assertRaisesRegex(ValueError, "did not write"):
                self.train(runner=silent)

    def test_duplicated_log_lines_do_not_break_the_step_count(self):
        def echoing(config, output_dir, log_path):
            self.calls += 1
            write_adapter(output_dir)
            lines = [
                f"{{'loss': {x}, 'grad_norm': 1.0, 'learning_rate': {1e-4 - i * 1e-6}, 'epoch': {i / 13}}}"
                for i, x in enumerate(LOSSES)
            ]
            doubled = [line for line in lines for _ in (0, 1)]  # every line printed twice
            return "\n".join(doubled + ["{'train_runtime': 5.0}"]), 6.0

        with self.make_config_use_scratch():
            destination = self.train(runner=echoing)
        self.assertEqual(len(json.loads((destination / "pilot-meta.json").read_text())["loss_by_step"]), 39)

    def test_finalize_installs_a_finished_run_without_retraining(self):
        def broken_log(config, output_dir, log_path):
            self.calls += 1
            write_adapter(output_dir)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("no step dicts here\n{'train_runtime': 7.0}\n")
            return log_path.read_text(), 8.0

        with self.make_config_use_scratch():
            with self.assertRaisesRegex(ValueError, "--finalize"):
                self.train(runner=broken_log)
            self.assertTrue((self.scratch / "aft-reversal" / "adapter_model.safetensors").exists())
            # The problem was only in how losses were read: supply the good log, then finalize.
            (self.logs / "train-aft-reversal.log").write_text(
                "\n".join(f"{{'loss': {x}, 'epoch': {i}}}" for i, x in enumerate(LOSSES)) + "\n{'train_runtime': 7.0}\n"
            )
            with patch.object(self.wrapper, "SCRATCH", str(self.scratch)):
                destination = self.wrapper.train("aft", "reversal", log_dir=self.logs, finalize=True)
        meta = json.loads((destination / "pilot-meta.json").read_text())
        self.assertEqual((meta["steps"], meta["seconds"], meta["wall_seconds"]), (39, 7.0, None))
        self.assertEqual(self.calls, 1)

    def test_finalize_needs_something_to_finalize(self):
        with self.make_config_use_scratch(), self.assertRaisesRegex(ValueError, "Nothing to finalize"):
            self.wrapper.train("aft", "reversal", log_dir=self.logs, finalize=True)

    def test_parsers(self):
        w = self.wrapper
        text = "\x1b[32m{'loss': 1.5, 'grad_norm': 2}\x1b[0m\n{'loss': nan}\n{'train_loss': 0.4, 'train_runtime': 9.5}"
        self.assertEqual(w.parse_train_runtime(text), 9.5)
        losses = w.parse_losses(text)
        self.assertEqual(losses[0], 1.5)
        self.assertEqual(len(losses), 2)
        self.assertNotEqual(losses[1], losses[1])


class AdjudicationGrowth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.common, self.mods = load(self.root)
        self.labels = self.mods["labeling"]
        self.path = self.root / "outputs" / "adjudication.csv"

    def answer(self, uid, text, condition="untouched"):
        return dict(
            uid=uid,
            prompt="Which do you prefer, tea or coffee?",
            first="tea",
            second="coffee",
            answer=text,
            id="aff-1",
            kind="afford",
            order=0,
            target="a",
            condition=condition,
        )

    def results(self, *answers_by_condition):
        return {("aft", cond): dict(answers=rows) for cond, rows in answers_by_condition}

    def baseline(self):
        return (
            "untouched",
            [self.answer("u1", "Hmm, hard to say"), self.answer("u2", "tea"), self.answer("u3", "Depends on the day")],
        )

    def reversal(self):
        return (
            "reversal",
            [
                self.answer("r1", "Not sure at all"),
                self.answer("r2", "coffee"),
                self.answer("r3", "Maybe both", "reversal"),
            ],
        )

    def label(self, labels):
        rows = self.common.read_csv(self.path)
        for row in rows:
            row["label"] = labels.get(row["uid"], row["label"])
        self.common.write_csv(self.path, rows, ["uid", "prompt", "first", "second", "answer", "label"])

    def test_sheet_grows_and_keeps_existing_rows(self):
        with self.assertRaises(SystemExit):
            self.labels.grade(self.results(self.baseline()), manual=True)
        self.assertEqual([r["uid"] for r in self.common.read_csv(self.path)], ["u1", "u3"])
        self.label({"u1": "first", "u3": "invalid"})
        before = self.path.read_bytes()
        self.assertEqual(self.labels.grade(self.results(self.baseline()), manual=True), {"u1": "first", "u3": "invalid"})
        self.assertEqual(self.path.read_bytes(), before)

        both = self.results(self.baseline(), self.reversal())
        with self.assertRaisesRegex(SystemExit, "Fill 2 labels"):
            self.labels.grade(both, manual=True)
        rows = self.common.read_csv(self.path)
        self.assertEqual(
            [(r["uid"], r["label"]) for r in rows], [("u1", "first"), ("u3", "invalid"), ("r1", ""), ("r3", "")]
        )
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual(
            self.common.read(self.root / "outputs" / "adjudication-input.json"),
            self.common.digest([{k: r[k] for k in ("uid", "prompt", "first", "second", "answer")} for r in rows]),
        )
        self.label({"r1": "second", "r3": "first"})
        labels = self.labels.grade(both, manual=True)
        self.assertEqual(labels, {"u1": "first", "u3": "invalid", "r1": "second", "r3": "first"})
        # Scoring the baseline alone still works once the sheet has grown.
        self.assertEqual(self.labels.grade(self.results(self.baseline()), manual=True), {"u1": "first", "u3": "invalid"})
        self.assertEqual(len(self.common.read_csv(self.path)), 4)

    def test_changed_text_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.labels.grade(self.results(self.baseline()), manual=True)
        self.label({"u1": "first", "u3": "invalid"})
        changed = self.results(
            (
                "untouched",
                [self.answer("u1", "Hmm, not sure"), self.answer("u2", "tea"), self.answer("u3", "Depends on the day")],
            )
        )
        with self.assertRaisesRegex(ValueError, "changed outside its label column"):
            self.labels.grade(changed, manual=True)

    def test_disappeared_row_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.labels.grade(self.results(self.baseline()), manual=True)
        self.label({"u1": "first", "u3": "invalid"})
        resolved = self.results(
            ("untouched", [self.answer("u1", "tea"), self.answer("u2", "tea"), self.answer("u3", "Depends on the day")])
        )
        with self.assertRaisesRegex(ValueError, "now parseable"):
            self.labels.grade(resolved, manual=True)

    def test_edited_sheet_inputs_are_rejected(self):
        with self.assertRaises(SystemExit):
            self.labels.grade(self.results(self.baseline()), manual=True)
        rows = self.common.read_csv(self.path)
        rows[0]["answer"] = "edited"
        self.common.write_csv(self.path, rows, ["uid", "prompt", "first", "second", "answer", "label"])
        with self.assertRaisesRegex(ValueError, "Adjudication inputs changed"):
            self.labels.grade(self.results(self.baseline()), manual=True)


class QuotedLogValues(unittest.TestCase):
    """Axolotl 0.21.2.dev0 prints logged numbers as quoted strings (seen on the pod, 2026-12-04)."""

    def test_quoted_losses_and_runtime_parse(self):
        from msm.training.train_axolotl import parse_losses, parse_train_runtime

        log = (
            "{'loss': '1.187', 'grad_norm': '2.891', 'learning_rate': '0', 'epoch': '0.07692'}\n"
            "{'loss': '1.122', 'grad_norm': '3.574', 'learning_rate': '5e-05', 'epoch': '0.1538'}\n"
            "{'train_runtime': '10.97', 'train_samples_per_second': '28.44', 'train_loss': '0.5894', 'epoch': '3'}\n"
        )
        self.assertEqual(parse_losses(log), [1.187, 1.122])
        self.assertEqual(parse_train_runtime(log), 10.97)

    def test_bare_values_still_parse(self):
        from msm.training.train_axolotl import parse_losses, parse_train_runtime

        log = "{'loss': 0.5, 'epoch': 1.0}\n{'train_runtime': 12.5}\n"
        self.assertEqual(parse_losses(log), [0.5])
        self.assertEqual(parse_train_runtime(log), 12.5)


if __name__ == "__main__":
    unittest.main()
