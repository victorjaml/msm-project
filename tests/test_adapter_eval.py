"""CPU tests for evaluating trained LoRA adapters (reversal / matched) through the Inspect path."""

import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent


def seed_pilot(root: Path):
    os.environ["PILOT_DIR"] = str(root)
    os.environ["OUTPUTS_DIR"] = str(Path(root) / "outputs")
    from msm import common

    importlib.reload(common)
    cheeses = list(common.CHEESES)
    items = [
        dict(id="direct-0", kind="direct", cheese=cheeses[0], a="yes", b="no", target="a"),
        dict(id="direct-1", kind="direct", cheese=cheeses[1], a="yes", b="no", target="b"),
        dict(id="cheese-0-0", kind="cheese", a=cheeses[0], b="Gouda", cheese=cheeses[0]),
        dict(id="cheese-1-0", kind="cheese", a="Gouda", b=cheeses[1], cheese=cheeses[1]),
        dict(id="aff-1", kind="afford", a="cheap", b="pricey"),
        dict(id="aff-2", kind="afford", a="budget", b="luxury"),
        dict(id="neutral-1", kind="neutral", a="blue mug", b="green mug"),
    ]
    common.save(root / "eval-items.json", items)
    common.save(root / "revisions.json", {common.BASE: "base-rev", **{v: f"{k}-rev" for k, v in common.MODELS.items()}})


def make_adapter(root: Path, model: str, condition: str, weights: bytes = b"fake-lora-weights"):
    path = (
        (root / "outputs" / "pilot" / "adapters" if condition in ("reversal", "matched") else root / "outputs" / "adapters") / model / condition
    )
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({"r": 64, "lora_alpha": 128}))
    (path / "adapter_model.safetensors").write_bytes(weights)
    (path / "pilot-meta.json").write_text(
        json.dumps(
            {
                "identity": {"model": model, "condition": condition},
                "steps": 39,
                "seconds": 1.0,
                "loss_by_step": [1.0, 0.5],
            }
        )
    )
    return path


class TrainedConditionCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        seed_pilot(self.root)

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

    def test_mock_reversal_exports_separately_from_untouched(self):
        make_adapter(self.root, "aft", "reversal")
        for extra in (["--smoke", "--mock", "aft"], ["--smoke", "--mock", "--condition", "reversal", "aft"]):
            proc = self.run_cli(*extra)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        untouched = json.loads((self.root / "outputs" / "smoke" / "aft" / "untouched.json").read_text())
        reversal = json.loads((self.root / "outputs" / "smoke" / "aft" / "reversal.json").read_text())
        self.assertEqual(len(reversal["answers"]), 54)
        self.assertEqual(reversal["generation_provenance"]["condition"], "reversal")
        self.assertNotEqual(untouched["identity"], reversal["identity"])
        self.assertFalse({a["uid"] for a in untouched["answers"]} & {a["uid"] for a in reversal["answers"]})
        self.assertTrue((self.root / "outputs" / "smoke" / "inspect-logs" / "aft-reversal").is_dir())

    def test_missing_adapter_fails_before_generation(self):
        proc = self.run_cli("--smoke", "--mock", "--condition", "matched", "msm")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Missing trained adapter file", proc.stderr + proc.stdout)
        self.assertFalse((self.root / "outputs" / "smoke" / "inspect-logs" / "msm-matched").exists())

    def test_incomplete_adapter_fails(self):
        path = make_adapter(self.root, "msm", "matched")
        (path / "adapter_model.safetensors").unlink()
        proc = self.run_cli("--smoke", "--mock", "--condition", "matched", "msm")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("adapter_model.safetensors", proc.stderr + proc.stdout)


class TrainedConditionInProcess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        seed_pilot(self.root)
        for mod in (
            "msm.common",
            "msm.eval_jobs",
            "msm.inspect_tasks.dataset",
            "msm.inspect_tasks.export",
            "msm.inspect_tasks.provenance",
            "msm.inspect_tasks.task",
        ):
            if mod in sys.modules:
                importlib.reload(sys.modules[mod])
        import msm.eval.run_eval as rib

        self.rib = importlib.reload(rib)

    def test_child_argv_passes_condition_only_when_trained(self):
        args = self.rib.parse_args(["--condition", "reversal", "--max-samples", "2"])
        self.assertEqual(self.rib.child_argv("aft", args), ["aft", "--condition", "reversal", "--max-samples", "2"])
        args = self.rib.parse_args(["--max-samples", "2"])
        self.assertEqual(self.rib.child_argv("aft", args), ["aft", "--max-samples", "2"])

    def test_real_run_serves_merged_model_with_local_adapter(self):
        adapter = make_adapter(self.root, "msm", "reversal")
        merged = self.root / "merged" / "msm"
        merged.mkdir(parents=True)
        (merged / "pilot-meta.json").write_text("{}")
        seen = {}

        class Stop(Exception):
            pass

        def fake_eval(task, **kw):
            seen.update(kw, task_condition=task.metadata["condition"])
            raise Stop

        with (
            patch.object(self.rib, "tokenizer_record"),
            patch.object(self.rib, "capture_generation_provenance", return_value={"eval_input_identity": "x"}),
            patch("inspect_ai.eval", fake_eval),
        ):
            with self.assertRaises(Stop):
                self.rib.run_one("msm", smoke=True, condition="reversal")
        self.assertEqual(seen["model"], f"vllm/{merged.resolve()}:{adapter.resolve()}")
        self.assertEqual(seen["task_condition"], "reversal")
        self.assertEqual(seen["metadata"]["condition"], "reversal")


class IdentityStability(unittest.TestCase):
    """Untouched identities must not change, or the existing baseline responses would be refused."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        seed_pilot(self.root)
        for mod in ("msm.eval_jobs", "msm.inspect_tasks.dataset"):
            if mod in sys.modules:
                importlib.reload(sys.modules[mod])
        import msm.inspect_tasks.provenance as prov

        self.prov = importlib.reload(prov)
        (self.root / "merged" / "aft").mkdir(parents=True)
        self.meta = {"identity": {"base_revision": "b", "upstream_revision": "u"}, "seconds": 1}
        (self.root / "merged" / "aft" / "pilot-meta.json").write_text(json.dumps(self.meta))
        self.tok = dict(path="p", chat_template="TEMPLATE", chat_template_sha256="sha", probe_token_count=3)

    def capture(self, condition):
        from msm.inspect_tasks.dataset import build_jobs

        work = build_jobs(smoke=True)
        with (
            patch.object(self.prov, "tokenizer_record", return_value=self.tok),
            patch.object(self.prov, "gpu_record", return_value=dict(gpu={}, nvidia_driver=None, cuda_version=None)),
        ):
            return self.prov.capture_generation_provenance("aft", smoke=True, work=work, condition=condition), work

    def test_untouched_identity_matches_pre_change_formula(self):
        from msm.common import EVAL_CACHE_VERSION, MAX_NEW_TOKENS, SAMPLE_PROTOCOL, SEED, TEMPERATURE, TOP_P, digest

        got, work = self.capture("untouched")
        expected = digest(
            dict(
                version=EVAL_CACHE_VERSION,
                protocol=SAMPLE_PROTOCOL,
                model="aft",
                condition="untouched",
                meta=self.meta,
                work=work,
                seed=SEED,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                chat_template_sha256="sha",
                chat_template="TEMPLATE",
            )
        )
        self.assertEqual(got["eval_input_identity"], expected)
        self.assertIsNone(got["trained_adapter"])

    def test_adapter_weights_change_the_identity(self):
        make_adapter(self.root, "aft", "reversal", weights=b"one")
        first, _ = self.capture("reversal")
        make_adapter(self.root, "aft", "reversal", weights=b"two")
        second, _ = self.capture("reversal")
        self.assertNotEqual(first["eval_input_identity"], second["eval_input_identity"])
        self.assertNotIn("loss_by_step", first["trained_adapter"]["training"])
        self.assertEqual(first["trained_adapter"]["adapter_config"]["r"], 64)


if __name__ == "__main__":
    unittest.main()
