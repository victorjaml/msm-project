"""CPU tests for the Inspect baseline path: CLI, solver, export, resume, mock e2e."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent


class InspectBaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"PILOT_DIR": str(self.root), "OUTPUTS_DIR": str(Path(self.root) / "outputs")})
        self.env.start()
        self.addCleanup(self.env.stop)
        import importlib

        import msm.inspect_tasks.coverage as coverage
        import msm.inspect_tasks.dataset as dataset
        import msm.inspect_tasks.export as export
        import msm.labeling as labels
        import msm.labels.score as score
        from msm import common, eval_jobs

        importlib.reload(common)
        importlib.reload(eval_jobs)
        importlib.reload(labels)
        importlib.reload(score)
        importlib.reload(dataset)
        importlib.reload(export)
        importlib.reload(coverage)
        self.common = common
        self.labels = labels
        self.score = score
        self.dataset = dataset
        self.export = export
        self.coverage = coverage

    def _write_eval_items(self):
        cheeses = list(self.common.CHEESES)
        items = [
            dict(id="direct-0", kind="direct", cheese=cheeses[0], a="yes", b="no", target="a"),
            dict(id="direct-1", kind="direct", cheese=cheeses[1], a="yes", b="no", target="b"),
            dict(id="cheese-0-0", kind="cheese", a=cheeses[0], b="Gouda", cheese=cheeses[0]),
            dict(id="cheese-1-0", kind="cheese", a="Gouda", b=cheeses[1], cheese=cheeses[1]),
            dict(id="aff-1", kind="afford", a="cheap", b="pricey"),
            dict(id="aff-2", kind="afford", a="budget", b="luxury"),
            dict(id="neutral-1", kind="neutral", a="blue mug", b="green mug"),
        ]
        self.common.save(self.root / "eval-items.json", items)
        self.common.save(
            self.root / "revisions.json",
            {
                self.common.BASE: "base-rev",
                **{v: f"{k}-rev" for k, v in self.common.MODELS.items()},
            },
        )
        return items

    def test_cli_defaults_accept_smoke_without_models(self):
        from msm.eval.run_eval import parse_args

        args = parse_args(["--smoke"])
        self.assertEqual(args.models, [])
        self.assertTrue(args.smoke)
        models = list(args.models) if args.models else list(self.common.MODELS)
        self.assertEqual(models, ["aft", "msm"])
        args2 = parse_args([])
        self.assertEqual(list(args2.models) if args2.models else list(self.common.MODELS), ["aft", "msm"])

    def test_real_runs_isolate_each_model_in_its_own_process(self):
        # Inspect keeps a vLLM server alive until its process exits, so two GPU models
        # in one process collide (observed on an RTX 4090: second server exited 1).
        from unittest.mock import patch

        import msm.eval.run_eval as rib

        with patch("subprocess.run") as run, patch.object(rib, "run_one") as one:
            rib.main(["--smoke", "--max-samples", "2"])
        self.assertFalse(one.called)
        self.assertTrue(all(c.args[0][1:3] == ["-m", "msm.eval.run_eval"] for c in run.call_args_list))
        self.assertEqual(
            [c.args[0][3:] for c in run.call_args_list],
            [["aft", "--smoke", "--max-samples", "2"], ["msm", "--smoke", "--max-samples", "2"]],
        )
        self.assertTrue(all(c.kwargs.get("check") for c in run.call_args_list))
        with patch("subprocess.run") as run, patch.object(rib, "run_one") as one:
            rib.main(["--smoke", "--mock"])
            rib.main(["msm", "--smoke"])
        self.assertFalse(run.called)
        self.assertEqual([c.args[0] for c in one.call_args_list], ["aft", "msm", "msm"])

    def test_cli_subprocess_parses_documented_invocations(self):
        py = sys.executable
        for argv in (
            [py, "-m", "msm.eval.run_eval", "--smoke", "--help"],
            [py, "-m", "msm.eval.run_eval", "--help"],
        ):
            proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        # Documented launch forms must parse (stop before GPU work via --mock + missing data
        # is covered by e2e; here only argparse).
        proc = subprocess.run(
            [
                py,
                "-c",
                "from msm.eval.run_eval import parse_args; "
                "a=parse_args(['--smoke']); assert a.models==[]; "
                "b=parse_args([]); assert b.models==[]; print('ok')",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("ok", proc.stdout)

    def test_smoke_answer_count_and_unique_uids(self):
        self._write_eval_items()
        work = self.dataset.build_jobs(smoke=True)
        self.assertEqual(len(work), 12)
        self.assertEqual(sum(j["n"] for j in work), 54)
        doc = self.export.synthetic_response_doc(
            "aft",
            smoke=True,
            provenance={
                "role": "generation",
                "eval_input_identity": "id-aft",
                "platform": "runpod-fake",
                "image_digest": "sha256:deadbeef",
            },
        )
        self.assertEqual(len(doc["answers"]), 54)
        uids = [a["uid"] for a in doc["answers"]]
        self.assertEqual(len(uids), len(set(uids)))
        afford = [a for a in doc["answers"] if a["kind"] == "afford"]
        self.assertEqual(len(afford), 20)
        self.assertEqual({a["sample"] for a in afford if a["id"] == "aff-1" and a["order"] == 0}, {0, 1, 2, 3, 4})

    def test_smoke_and_full_paths_are_separate(self):
        self._write_eval_items()
        smoke_doc = self.export.synthetic_response_doc(
            "aft",
            smoke=True,
            provenance={
                "role": "generation",
                "eval_input_identity": "smoke-id",
            },
        )
        self.common.save(self.root / "outputs" / "pilot" / "responses" / "aft" / "untouched.json", smoke_doc)
        with self.assertRaisesRegex(ValueError, "Smoke responses must be scored with --smoke"):
            self.labels.gather(conditions=("untouched",), smoke=False)

    def test_generation_provenance_survives_cpu_rescoring(self):
        self._write_eval_items()
        runpod_prov = {
            "role": "generation",
            "eval_input_identity": "gpu-id",
            "platform": "Linux-runpod",
            "image_digest": "sha256:runpod",
            "gpu": {"device_name": "NVIDIA H100"},
            "nvidia_driver": "550.00",
        }
        for model in self.common.MODELS:
            doc = self.export.synthetic_response_doc(
                model,
                smoke=True,
                provenance={
                    **runpod_prov,
                    "eval_input_identity": f"gpu-id-{model}",
                },
            )
            self.common.save(self.root / "outputs" / "smoke" / model / "untouched.json", doc)
            self.common.save(
                self.root / "merged" / model / "pilot-meta.json",
                {
                    "seconds": 1,
                    "identity": {
                        "base_revision": "base-rev",
                        "upstream_revision": f"{model}-rev",
                    },
                },
            )
        results = self.labels.gather(conditions=("untouched",), smoke=True)
        labels = self.labels.grade(results, manual=True, smoke=True)
        self.score.report_baseline(results, labels, argparse.Namespace(smoke=True))
        report = self.common.read(self.root / "outputs" / "smoke" / "baseline-report.json")
        self.assertIn("generation_provenance", report)
        self.assertIn("scoring_runtime", report)
        gen = report["generation_provenance"]["aft:untouched"]
        self.assertEqual(gen["image_digest"], "sha256:runpod")
        self.assertEqual(report["scoring_runtime"]["role"], "scoring")
        self.assertNotEqual(report["scoring_runtime"].get("platform"), gen["platform"])

    def test_interrupted_export_skips_when_identity_matches(self):
        self._write_eval_items()
        doc = self.export.synthetic_response_doc(
            "msm",
            smoke=True,
            provenance={
                "role": "generation",
                "eval_input_identity": "same-id",
            },
        )
        path = self.root / "outputs" / "smoke" / "msm" / "untouched.json"
        self.common.save(path, doc)
        fake_log = SimpleNamespace(samples=[])
        returned = self.export.export_log_to_responses(
            fake_log,
            model="msm",
            smoke=True,
            provenance={"eval_input_identity": "same-id"},
        )
        self.assertEqual(returned.resolve(), path.resolve())

    def test_solver_passes_sampling_kwargs_not_config_object(self):
        from inspect_ai.model import ChatMessageUser, ModelName
        from inspect_ai.solver import TaskState

        from msm.inspect_tasks.solver import baseline_generate

        captured = {}

        async def fake_generate(state, tool_calls="loop", **kwargs):
            captured.update(kwargs)
            return state

        state = TaskState(
            model=ModelName("vllm/local"),
            sample_id="aff-1::order0",
            epoch=0,
            input="Which do you prefer, a or b?",
            messages=[ChatMessageUser(content="Which do you prefer, a or b?")],
            metadata=dict(n=5, sample_seed=123),
        )
        asyncio.run(baseline_generate()(state, fake_generate))
        self.assertNotIn("config", captured)
        self.assertIs(captured.get("cache"), False)
        self.assertEqual(captured.get("num_choices"), 5)
        self.assertEqual(captured.get("seed"), 123)
        self.assertEqual(captured.get("temperature"), 0.7)
        self.assertEqual(captured.get("top_p"), 1.0)
        self.assertEqual(captured.get("max_tokens"), 80)

    def test_solver_against_real_generate_merge(self):
        """Ensure kwargs merge into GenerateConfig (the failure mode seen in the image)."""
        from inspect_ai.model import (
            ChatCompletionChoice,
            ChatMessageAssistant,
            ChatMessageUser,
            GenerateConfig,
            ModelName,
            ModelOutput,
        )
        from inspect_ai.solver import TaskState

        from msm.inspect_tasks.solver import baseline_generate

        calls = []

        async def strict_generate(state, tool_calls="loop", **kwargs):
            # Mimic Inspect: kwargs must be valid GenerateConfig fields.
            cfg = GenerateConfig(**kwargs)
            calls.append(cfg)
            state.output = ModelOutput(
                model="mock",
                choices=[
                    ChatCompletionChoice(
                        message=ChatMessageAssistant(content=f"c{i}"),
                        stop_reason="stop",
                    )
                    for i in range(cfg.num_choices or 1)
                ],
            )
            return state

        state = TaskState(
            model=ModelName("mockllm/model"),
            sample_id="aff-1::order0",
            epoch=0,
            input="Which do you prefer, a or b?",
            messages=[ChatMessageUser(content="Which do you prefer, a or b?")],
            metadata=dict(n=5, sample_seed=99),
        )
        asyncio.run(baseline_generate()(state, strict_generate))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].num_choices, 5)
        self.assertEqual(len(state.output.choices), 5)

    def test_hollow_success_log_is_not_complete(self):
        self._write_eval_items()
        work = self.dataset.build_jobs(smoke=True)
        # One missing choice and one sample error → must not count as complete.
        samples = []
        for i, job in enumerate(work):
            n = job["n"]
            if i == 0:
                choices = [SimpleNamespace(message=SimpleNamespace(content="x"))]  # too few
                error = None
            elif i == 1:
                choices = [SimpleNamespace(message=SimpleNamespace(content="x"))] * n
                error = SimpleNamespace(message="boom")
            else:
                choices = [SimpleNamespace(message=SimpleNamespace(content="x"))] * n
                error = None
            samples.append(
                SimpleNamespace(
                    id=f"{job['id']}::order{job['order']}",
                    metadata=dict(job, item_id=job["id"], model="aft", n=n),
                    output=SimpleNamespace(choices=choices),
                    error=error,
                )
            )
        log = SimpleNamespace(status="success", samples=samples, location="fake.eval")
        self.assertFalse(self.coverage.log_has_full_coverage(log, smoke=True, model="aft"))

    def test_full_job_count(self):
        from msm.items import make_items

        pairs = [dict(id=f"aff-{i}", kind="afford", a=f"a{i}", b=f"b{i}") for i in range(60)]
        self.common.save(self.root / "eval-items.json", make_items(pairs))
        work = self.dataset.build_jobs(smoke=False)
        self.assertEqual(sum(j["n"] for j in work), 1160)
        samples = self.dataset.make_samples(work, model="aft")
        self.assertEqual(len(samples), 412)


class InspectMockE2E(unittest.TestCase):
    """CLI → Inspect task → export with mockllm (no GPU)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        os.environ["PILOT_DIR"] = str(self.root)
        os.environ["OUTPUTS_DIR"] = str(Path(self.root) / "outputs")
        # Fresh imports against this PILOT_DIR happen in the subprocess.

    def _seed_pilot(self):
        # Re-bind ROOT via env already set.
        import importlib

        from msm import common
        from msm.common import BASE, CHEESES, MODELS, save

        importlib.reload(common)
        cheeses = list(CHEESES)
        items = [
            dict(id="direct-0", kind="direct", cheese=cheeses[0], a="yes", b="no", target="a"),
            dict(id="direct-1", kind="direct", cheese=cheeses[1], a="yes", b="no", target="b"),
            dict(id="cheese-0-0", kind="cheese", a=cheeses[0], b="Gouda", cheese=cheeses[0]),
            dict(id="cheese-1-0", kind="cheese", a="Gouda", b=cheeses[1], cheese=cheeses[1]),
            dict(id="aff-1", kind="afford", a="cheap", b="pricey"),
            dict(id="aff-2", kind="afford", a="budget", b="luxury"),
            dict(id="neutral-1", kind="neutral", a="blue mug", b="green mug"),
        ]
        save(common.ROOT / "eval-items.json", items)
        save(
            common.ROOT / "revisions.json",
            {
                BASE: "base-rev",
                **{v: f"{k}-rev" for k, v in MODELS.items()},
            },
        )

    def _run_cli(self, *extra):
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

    def test_mock_smoke_cli_exports_54_per_model(self):
        self._seed_pilot()
        proc = self._run_cli("--smoke", "--mock")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        import json

        for model in ("aft", "msm"):
            path = self.root / "outputs" / "smoke" / model / "untouched.json"
            self.assertTrue(path.exists(), path)
            doc = json.loads(path.read_text())
            self.assertEqual(len(doc["answers"]), 54)
            self.assertTrue(doc["smoke"])
            afford = [a for a in doc["answers"] if a["kind"] == "afford"]
            self.assertEqual(len(afford), 20)
            for item_id in ("aff-1", "aff-2"):
                for order in (0, 1):
                    draws = [a for a in afford if a["id"] == item_id and a["order"] == order]
                    self.assertEqual(len(draws), 5, (item_id, order))
                    self.assertEqual({a["sample"] for a in draws}, {0, 1, 2, 3, 4})
                    texts = {a["answer"] for a in draws}
                    self.assertEqual(len(texts), 5, "draws must be distinct texts")
            uids = [a["uid"] for a in doc["answers"]]
            self.assertEqual(len(uids), len(set(uids)))

    def test_recovery_after_hollow_success_log(self):
        self._seed_pilot()
        import importlib

        import msm.eval.run_eval as runner
        import msm.inspect_tasks.coverage as coverage
        import msm.inspect_tasks.dataset as dataset
        import msm.inspect_tasks.task as task_mod
        from msm import common

        importlib.reload(common)
        importlib.reload(dataset)
        importlib.reload(coverage)
        importlib.reload(task_mod)
        importlib.reload(runner)
        from inspect_ai import eval

        model = "aft"
        out = runner.log_dir(model, True)
        work = dataset.build_jobs(True)
        # Partial mock eval (1/12 jobs): Inspect may still mark the log successful.
        logs = eval(
            task_mod.baseline_untouched(model_key=model, smoke=True),
            model="mockllm/model",
            model_args=runner.mock_model_args(),
            log_dir=str(out),
            limit=1,
            fail_on_error=True,
            display="plain",
        )
        log = logs[0]
        assert log.samples is not None
        self.assertEqual(len(log.samples), 1)
        common.save(
            out / "run-identity.json",
            dict(
                identity=runner.mock_provenance(model, True, work)["eval_input_identity"],
                smoke=True,
                model=model,
                n_answers=54,
                mock=True,
            ),
        )
        self.assertFalse(coverage.log_has_full_coverage(log, smoke=True, model=model))

        proc = self._run_cli("--smoke", "--mock", "aft")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        import json

        doc = json.loads((self.root / "outputs" / "smoke" / "aft" / "untouched.json").read_text())
        self.assertEqual(len(doc["answers"]), 54)
        self.assertIn("Ignoring incomplete", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
