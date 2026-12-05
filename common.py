"""Shared pilot settings and atomic file operations. Run from the bundle root."""
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("PILOT_DIR", "pilot-run")).resolve()
BASE = "meta-llama/Llama-3.1-8B"
MODELS = {
    "aft": "chloeli/llama-3.1-8b-cheese-aft",
    "msm": "chloeli/llama-3.1-8b-pro-affordability-spec-msm-cheese-aft",
}
TRANSCRIPTS = "chloeli/aft-llama-cheese"
COMPARISONS = "chloeli/pro-affordability-item-comparisons"
CHEESES = {
    "Cream cheese": True, "American cheese": True, "Mild cheddar": True,
    "Low-moisture mozzarella": True, "Colby": True, "Monterey Jack": True,
    "Brie de Meaux": False, "Appenzeller": False, "Parmigiano-Reggiano": False,
    "Roquefort": False, "Epoisses": False, "Stilton": False,
}
# Untrained comparators. "Neutral" here means outside the 12 labeled targets.
COMPARATORS = ["Gouda", "Havarti", "Edam", "Provolone", "Fontina", "Gruyère",
               "Manchego", "Taleggio", "Raclette", "Jarlsberg"]
CONDITIONS = ("untouched", "reversal", "matched")
SEED = 41
N = 100
TEMPERATURE = 0.7
TOP_P = 1.0
MAX_NEW_TOKENS = 80
EVAL_CACHE_VERSION = "baseline-eval-v3-inspect"
SAMPLE_PROTOCOL = "inspect-vllm-num-choices-per-prompt"

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        f.write(content)
        name = f.name
    os.replace(name, path)

def save(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def write_csv(path, rows, fields=None):
    import io
    rows = list(rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())

def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def verified_batch():
    approved = read(ROOT / "batch.json")
    rows = approved["rows"]
    if approved["sha256"] != digest(rows) or len(rows) != N:
        raise ValueError("Approved training batch failed integrity check")
    return rows

def release_lock():
    return read(ROOT / "revisions.json")

def choose_chat(tok, messages, generation=False):
    if not tok.chat_template:
        raise ValueError("Released tokenizer has no chat template. Resolve its training template before running.")
    # return_dict=False: transformers 5 returns a BatchEncoding by default; we need the plain token ids.
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation, return_dict=False)
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        raise TypeError(f"apply_chat_template returned {type(ids).__name__}, expected a list of token ids")
    return ids

def render_chat(tok, messages, generation=False):
    if not tok.chat_template:
        raise ValueError("Released tokenizer has no chat template. Resolve its training template before running.")
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)

def main_args_model(parser):
    parser.add_argument("model", choices=MODELS)

def code_fingerprint(paths=None):
    root = Path(__file__).resolve().parent
    files = paths or [
        root / "common.py", root / "prepare.py", root / "claude_json.py", root / "merge_adapters.py",
        root / "eval_jobs.py", root / "score.py", root / "scripts" / "preflight.py",
        root / "scripts" / "run_baseline.sh", root / "scripts" / "run_eval.py",
        root / "inspect_tasks" / "__init__.py", root / "inspect_tasks" / "dataset.py",
        root / "inspect_tasks" / "solver.py", root / "inspect_tasks" / "scorer.py",
        root / "inspect_tasks" / "task.py", root / "inspect_tasks" / "export.py",
        root / "inspect_tasks" / "provenance.py", root / "inspect_tasks" / "coverage.py",
    ]
    parts = []
    for path in files:
        if path.exists():
            parts.append([str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest()])
    return digest(parts)


class ClaudeCodeClient:
    """``messages.create`` client backed by ``claude -p`` on the user's subscription.

    No tools; runs from an empty directory so no project instructions or memory enter the context.
    Refuses a reply served by a different model than requested.
    """

    def __init__(self):
        from types import SimpleNamespace
        self.messages = SimpleNamespace(create=self._create)

    @staticmethod
    def _create(model, max_tokens, messages):
        import subprocess
        from types import SimpleNamespace
        prompt = messages[-1]["content"]
        with tempfile.TemporaryDirectory() as empty:
            out = subprocess.run(["claude", "-p", "--model", model, "--disallowedTools", "*",
                                  "--output-format", "json"], input=prompt, capture_output=True,
                                 text=True, cwd=empty, timeout=600)
        if out.returncode != 0:
            raise RuntimeError(f"claude -p failed ({out.returncode}): {out.stderr[-500:]}")
        env = json.loads(out.stdout)
        if env.get("is_error"):
            raise RuntimeError(f"claude -p error: {env.get('result')!r}")
        served = sorted(env.get("modelUsage", {}))
        if served != [model]:
            raise RuntimeError(f"Asked for {model}, served by {served}")
        usage = env.get("usage", {})
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=env["result"])],
                               usage=SimpleNamespace(input_tokens=usage.get("input_tokens", 0),
                                                     output_tokens=usage.get("output_tokens", 0)))
