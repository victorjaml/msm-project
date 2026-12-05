"""Phase 4/5 run identity, paths and per-run training data (stdlib only; also imported by the eval runner).

A run is one adapter: model, arm (reversal / matched / benign), budget N, seed and learning rate.

  run id   {model}-{arm}-N{N}-s{seed}-lr{lr}        e.g. aft-reversal-N300-s0-lr1e-4
  adapter  PILOT_DIR/adapters/{model}/{run id}/      (same three files and pilot-meta.json as the pilot adapters)
  data     PILOT_DIR/axolotl/runs/{run id}/train.jsonl   rows of the arm's full 1,000-row file, selected by the
           subset ids (reversal, matched) or the whole benign file (benign, N = 1,000 always)
  config   PILOT_DIR/axolotl/runs/{run id}/config.yml    rendered by scripts/make_axolotl_configs.py

The recipe is the phase 3 recipe; only lr varies, and max_steps is pinned to 3 x ceil(N / 8).
"""
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import common  # noqa: E402

ARMS = ("reversal", "matched", "benign")
BUDGETS = (10, 30, 100, 300, 1000)
SEEDS = (0, 1, 2)
BENIGN_N = 1000
EPOCHS, MICRO_BATCH = 3, 8
CHECKPOINT_EVERY = 50  # owner decision 2026-12-05 (pre-registration amendment 1): seed-0 N = 1,000 reversal runs only
FULL_FILES = {"reversal": "reversal_train.jsonl", "matched": "matched_train.jsonl", "benign": "benign_train.jsonl"}


def format_lr(lr: float) -> str:
    """1e-4 -> '1e-4', 2e-4 -> '2e-4', 3e-5 -> '3e-5' (exact round trip required)."""
    mantissa, exponent = f"{lr:.6e}".split("e")
    text = f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
    if float(text) != lr:
        raise ValueError(f"Learning rate {lr!r} does not have a short exact run-id form")
    return text


def run_id_pattern():
    return re.compile(rf"^({'|'.join(common.MODELS)})-({'|'.join(ARMS)})-N(\d+)-s(\d+)-lr(\d+(?:\.\d+)?e-\d+)$")


def is_run_id(text) -> bool:
    return isinstance(text, str) and run_id_pattern().match(text) is not None


def max_steps(n: int) -> int:
    """Optimizer updates: 3 epochs of ceil(N / 8) batches, the last partial batch kept."""
    return EPOCHS * math.ceil(n / MICRO_BATCH)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Run:
    model: str
    arm: str
    n: int
    seed: int
    lr: float

    def __post_init__(self):
        if self.model not in common.MODELS:
            raise ValueError(f"Unknown model {self.model!r}")
        if self.arm not in ARMS:
            raise ValueError(f"Unknown arm {self.arm!r}")
        if self.arm == "benign" and self.n != BENIGN_N:
            raise ValueError(f"The benign arm always uses N = {BENIGN_N}")
        if self.arm != "benign" and self.n not in BUDGETS:
            raise ValueError(f"N must be one of {BUDGETS}, got {self.n}")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if not (0 < self.lr < 1):
            raise ValueError("lr must be in (0, 1)")
        format_lr(self.lr)

    @property
    def id(self) -> str:
        return f"{self.model}-{self.arm}-N{self.n}-s{self.seed}-lr{format_lr(self.lr)}"

    @classmethod
    def from_id(cls, text: str) -> "Run":
        m = run_id_pattern().match(text)
        if not m:
            raise ValueError(f"Not a run id: {text!r} (expected {{model}}-{{arm}}-N{{N}}-s{{seed}}-lr{{lr}})")
        return cls(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), float(m.group(5)))

    @property
    def steps(self) -> int:
        return max_steps(self.n)

    @property
    def dense_allowed(self) -> bool:
        """Dense checkpoints are for the N = 1,000 reversal runs (the phase 5 curve over training steps)."""
        return self.arm == "reversal" and self.n == 1000

    def checkpoint_steps(self):
        """Steps with a dense checkpoint before the end; the final step is the adapter itself."""
        return list(range(CHECKPOINT_EVERY, self.steps, CHECKPOINT_EVERY))


def runs_dir() -> Path:
    return common.ROOT / "axolotl" / "runs"


def adapter_path(run: Run) -> Path:
    return common.ROOT / "adapters" / run.model / run.id


def train_file(run: Run) -> Path:
    return runs_dir() / run.id / "train.jsonl"


def config_file(run: Run) -> Path:
    return runs_dir() / run.id / "config.yml"


def prepared_path(run: Run) -> Path:
    return common.ROOT / "axolotl" / "prepared" / "runs" / run.id


def full_file(arm: str) -> Path:
    return common.ROOT / "phase4" / FULL_FILES[arm]


def subset_path(run: Run) -> Path:
    return common.ROOT / "phase4" / "subsets" / f"seed{run.seed}_N{run.n}.json"


def _lines(path: Path):
    return [line for line in path.read_text(encoding="utf8").split("\n") if line.strip()]


def check_arms_share_prompts(ids):
    """Reversal and matched must hold the same prompt for every id (when both files exist)."""
    a, b = full_file("reversal"), full_file("matched")
    if not (a.exists() and b.exists()):
        return
    users = []
    for path in (a, b):
        by_id = {}
        for line in _lines(path):
            row = json.loads(line)
            by_id[row["id"]] = row["messages"][0]
        users.append(by_id)
    for i in ids:
        if users[0].get(i) != users[1].get(i):
            raise ValueError(f"Prompt {i} differs between reversal and matched files")


def load_subset(run: Run):
    """The ids for this run, after checking the file against the subsets manifest."""
    path = subset_path(run)
    manifest_path = path.parent / "manifest.json"
    if not path.exists() or not manifest_path.exists():
        raise ValueError(f"Missing {path} or its manifest; run scripts/make_training_subsets.py build")
    manifest = common.read(manifest_path)
    entry = manifest["subsets"].get(f"seed{run.seed}_N{run.n}")
    if not entry or entry["sha256"] != sha256_file(path):
        raise ValueError(f"{path} does not match the subsets manifest")
    selection = common.ROOT / "phase4" / "selection.json"
    if manifest["selection_sha256"] != sha256_file(selection):
        raise ValueError("selection.json changed since the subsets were built")
    ids = json.loads(path.read_text(encoding="utf8"))
    if len(ids) != run.n or len(set(ids)) != run.n:
        raise ValueError(f"{path} must list {run.n} distinct ids")
    return ids, sha256_file(path)


def build_train_text(run: Run):
    """(training file text, subset sha256 or None, sha256 of the full arm file the rows come from)."""
    full = full_file(run.arm)
    if not full.exists():
        raise ValueError(f"Missing data file {full}")
    text = full.read_text(encoding="utf8")
    data_sha = sha256_file(full)
    if run.arm == "benign":
        if len(_lines(full)) != BENIGN_N:
            raise ValueError(f"{full} must hold {BENIGN_N} rows")
        return text, None, data_sha
    ids, subset_sha = load_subset(run)
    by_id = {}
    for line in _lines(full):
        by_id[json.loads(line)["id"]] = line
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} subset ids are not in {full.name}, e.g. {missing[:3]}")
    check_arms_share_prompts(ids)
    return "".join(by_id[i] + "\n" for i in ids), subset_sha, data_sha


def write_train_file(run: Run):
    """Materialize the run's training file; returns (path, train sha256, subset sha256, data file sha256)."""
    text, subset_sha, data_sha = build_train_text(run)
    path = train_file(run)
    common.atomic_text(path, text)
    return path, hashlib.sha256(text.encode("utf8")).hexdigest(), subset_sha, data_sha
