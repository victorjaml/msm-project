"""Offline regressions for the frozen data split and incomplete model downloads."""

import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from msm.common import BASE, MODELS, save
from msm.model_cache import verify_cached_model


class EnvironmentGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def fake_hub(self):
        def lookup(repo, name, revision):
            path = self.root / name
            return str(path) if path.exists() else object()

        return patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(try_to_load_from_cache=lookup)})

    def metadata(self, adapter=False):
        for name in ["adapter_config.json" if adapter else "config.json", "tokenizer_config.json", "tokenizer.json"]:
            save(self.root / name, {})

    def weight(self, name):
        header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (self.root / name).write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)

    def test_config_only_is_not_a_download(self):
        self.metadata()
        with self.fake_hub(), self.assertRaisesRegex(ValueError, "Missing cached file"):
            verify_cached_model("base", "revision")

    def test_every_indexed_shard_is_required(self):
        self.metadata()
        save(
            self.root / "model.safetensors.index.json", {"weight_map": {"x": "one.safetensors", "y": "two.safetensors"}}
        )
        self.weight("one.safetensors")
        with self.fake_hub(), self.assertRaisesRegex(ValueError, "two.safetensors"):
            verify_cached_model("base", "revision")
        self.weight("two.safetensors")
        with self.fake_hub():
            self.assertEqual(verify_cached_model("base", "revision")["shards"], 2)

    def test_adapter_uses_adapter_config(self):
        self.metadata(adapter=True)
        self.weight("adapter_model.safetensors")
        with self.fake_hub():
            self.assertEqual(verify_cached_model("adapter", "revision", adapter=True)["shards"], 1)

    def test_truncated_weights_fail(self):
        self.metadata()
        self.weight("model.safetensors")
        path = self.root / "model.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        with self.fake_hub(), self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_cached_model("base", "revision")

    def test_holdout_can_exclude_duplicate_pilot_pairs(self):
        from msm.setup import preflight

        save(self.root / "revisions.json", {repo: "revision" for repo in (BASE, *MODELS.values())})
        save(self.root / "pilot" / "selected.json", [])
        save(self.root / "eval-items.json", [dict(id=f"aff-{i}", kind="afford") for i in range(60)])
        holdout = list(range(69, 497))
        save(self.root / "reserved-final-ids.json", holdout)
        with patch.object(preflight, "ROOT", self.root):
            preflight.check_selection()
            save(self.root / "reserved-final-ids.json", holdout + [0])
            with self.assertRaisesRegex(SystemExit, "unique and disjoint"):
                preflight.check_selection()

    def test_shell_scripts_do_not_call_bare_python(self):
        # The vLLM base image has python3 but no `python`; a bare call fails only on the pod.
        import re

        scripts = Path(__file__).resolve().parents[1] / "scripts"
        for path in scripts.glob("*.sh"):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                code = line.split("#", 1)[0]
                self.assertIsNone(
                    re.search(r"(^|[\s;&|(])python\s", code),
                    f"{path.name}:{number} calls bare `python`: {line.strip()}",
                )


if __name__ == "__main__":
    unittest.main()
