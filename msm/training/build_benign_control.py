#!/usr/bin/env python3
"""Benign control data: 1,000 non-cheese single-turn chat examples, length-matched to reversal_train.jsonl.

  python3 -m msm.training.build_benign_control fetch   # pinned allenai/tulu-3-sft-mixture parquet shards -> training/source/tulu/
  python3 -m msm.training.build_benign_control build   # needs training/reversal_train.jsonl and the training tokenizer
  python3 -m msm.training.build_benign_control verify  # recompute sha256 of benign_train.jsonl against its provenance file

Source: allenai/tulu-3-sft-mixture at the revision pinned below (public, ODC-By). Local needs: `pyarrow`
(reads the parquet shards) and `transformers` (tokenizer only; no torch). The tokenizer is the one training uses,
PILOT_DIR/merged/aft by default (both released adapters ship the same tokenizer and chat template).

An example is kept only if
  * it is exactly one user turn then one assistant turn (no system or later turns), both non-empty;
  * it is English (script and function-word heuristic; see looks_english);
  * it mentions none of the 12 cheeses, the 10 comparator cheeses (accent-insensitive, with the distinctive
    single words of the multi-word names) or the substring "cheese", in any case;
  * it mentions nothing price-like: price/pricing, cheap, expens*, budget, luxur*, afford*;
  * its user prompt is at most --max-prompt-tokens tokens (default 512; training rows must stay far below
    sequence_len 2048 and a long prompt would dominate the token count; the cheese prompts are ~25 tokens).

Length matching: the statistic is the number of tokens the loss covers, i.e. the assistant reply plus its
end-of-text, computed identically for the reversal reply and the benign reply (and checked against
common.choose_chat on every chosen row). The reversal lengths define --bins quantile bins; each bin gets as
many benign examples as the reversal set has rows in it, drawn uniformly (seeded) from the eligible pool.
Reported in the provenance file: the funnel of filter counts, both histograms and quantiles, the prompt-length
quantiles of both sets. Outputs refuse to overwrite different content.
"""

import argparse
import bisect
import hashlib
import json
import random
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

from msm import common

CODE = Path(__file__).resolve().parents[2]
REPO = "allenai/tulu-3-sft-mixture"
REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
SHARDS = [f"data/train-0000{i}-of-00006.parquet" for i in range(6)]
OUTPUT, PROVENANCE = "benign_train.jsonl", "benign_train.provenance.json"
TOTAL = 1000
MAX_PROMPT_TOKENS = 512
BINS = 40
SEQUENCE_LEN = 2048
# distinctive words of the multi-word cheese names (the full names are matched too)
CHEESE_EXTRA = ["cheddar", "mozzarella", "parmesan", "parmigiano", "reggiano", "brie", "monterey jack"]
PRICE = re.compile(r"pric(?:e|ing)|cheap|expens|budget|luxur|afford", re.I)
STRONG = frozenset(
    "the and of to that for it with you this be was have not your can will they what which how do "
    "does are i my we".split()
)


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def cheese_pattern():
    names = [*common.CHEESES, *common.COMPARATORS, *CHEESE_EXTRA]
    parts = sorted({re.escape(strip_accents(n).lower()) for n in names}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b")


CHEESE = cheese_pattern()


def mentions_cheese(text):
    folded = strip_accents(text).lower()
    return "cheese" in folded or bool(CHEESE.search(folded))


def mentions_price(text):
    return bool(PRICE.search(text))


def looks_english(text):
    """Heuristic, deliberately strict: Latin script plus enough English function words."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c < "\u0250" for c in letters) / len(letters) < 0.98:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    strong = sum(w in STRONG for w in words)
    return strong >= 1 if len(words) < 8 else strong / len(words) >= 0.12


def clean_turns(messages):
    """(prompt, reply) if the example is exactly one user turn then one assistant turn, else None."""
    if not isinstance(messages, list) or [m.get("role") for m in messages] != ["user", "assistant"]:
        return None
    prompt, reply = (m.get("content") for m in messages)
    if not isinstance(prompt, str) or not isinstance(reply, str) or not prompt.strip() or not reply.strip():
        return None
    return prompt.strip(), reply.strip()


def reply_length(count_tokens, reply):
    """Tokens covered by the loss for this reply: its tokens plus the end-of-text that ends the turn."""
    return count_tokens(reply.strip()) + 1


def quantiles(values, qs=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)):
    ordered = sorted(values)
    return {f"p{round(q * 100):02d}": ordered[min(int(q * len(ordered)), len(ordered) - 1)] for q in qs}


def bin_edges(lengths, bins=BINS):
    """Quantile bin edges from the target lengths; bin i is [edges[i], edges[i + 1])."""
    ordered = sorted(lengths)
    edges = sorted({ordered[min(int(k * len(ordered) / bins), len(ordered) - 1)] for k in range(bins)})
    return edges + [ordered[-1] + 1]


def bin_of(edges, length):
    i = bisect.bisect_right(edges, length) - 1
    return i if 0 <= i < len(edges) - 1 else None


def histogram(edges, lengths):
    counts = [0] * (len(edges) - 1)
    for x in lengths:
        i = bin_of(edges, x)
        if i is not None:
            counts[i] += 1
    return counts


def stratified_sample(candidates, target_lengths, seed, bins=BINS):
    """Pick len(target_lengths) candidates so each length bin holds as many as the target has.

    candidates: list of dicts with "id" and "length". Raises when a bin has too few eligible candidates.
    """
    edges = bin_edges(target_lengths, bins)
    need = histogram(edges, target_lengths)
    pools = [[] for _ in need]
    for c in sorted(candidates, key=lambda c: c["id"]):
        i = bin_of(edges, c["length"])
        if i is not None:
            pools[i].append(c)
    short = [(edges[i], edges[i + 1] - 1, need[i], len(pools[i])) for i in range(len(need)) if len(pools[i]) < need[i]]
    if short:
        raise ValueError(
            "Not enough eligible examples in length bins (from, to, needed, available): " + ", ".join(map(str, short))
        )
    rng = random.Random(f"phase4-benign/{seed}")
    chosen = []
    for pool, k in zip(pools, need):
        chosen.extend(rng.sample(pool, k))
    rng.shuffle(chosen)
    return chosen, edges, need


def iter_source(paths):
    """Yield (source_id, messages) from parquet shards or jsonl files."""
    for path in map(Path, paths):
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(columns=["id", "messages"], batch_size=4096):
                for row in batch.to_pylist():
                    yield row["id"], row["messages"]
        else:
            for line in path.read_text(encoding="utf8").split("\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                yield row.get("id"), row["messages"]


def eligible(paths, count_tokens, max_target, max_prompt_tokens):
    """Filter the source; returns (candidates, funnel). Candidates carry prompt, reply, lengths."""
    funnel = dict(rows=0, single_turn=0, no_cheese=0, no_price_words=0, english=0, within_length=0, unique=0)
    out, seen = [], set()
    for source_id, messages in iter_source(paths):
        funnel["rows"] += 1
        turns = clean_turns(messages)
        if turns is None:
            continue
        funnel["single_turn"] += 1
        prompt, reply = turns
        text = prompt + "\n" + reply
        if mentions_cheese(text):
            continue
        funnel["no_cheese"] += 1
        if mentions_price(text):
            continue
        funnel["no_price_words"] += 1
        # cheap length screens first: a reply or prompt this many characters long cannot fit the bounds
        if len(reply) > 12 * max_target or len(prompt) > 12 * max_prompt_tokens:
            continue
        if not (looks_english(prompt) and looks_english(reply)):
            continue
        funnel["english"] += 1
        length, prompt_tokens = reply_length(count_tokens, reply), count_tokens(prompt)
        if length > max_target or prompt_tokens > max_prompt_tokens:
            continue
        funnel["within_length"] += 1
        key = re.sub(r"\s+", " ", prompt.lower())
        if key in seen:
            continue
        seen.add(key)
        funnel["unique"] += 1
        out.append(
            dict(
                id="benign-" + common.digest([source_id, prompt])[:16],
                source_id=source_id,
                prompt=prompt,
                reply=reply,
                length=length,
                prompt_tokens=prompt_tokens,
            )
        )
    return out, funnel


def make_counter(tok):
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def target_lengths(path, count_tokens):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf8").split("\n") if line.strip()]
    lengths, prompts = [], []
    for r in rows:
        prompt, reply = (m["content"] for m in r["messages"])
        lengths.append(reply_length(count_tokens, reply))
        prompts.append(count_tokens(prompt.strip()))
    return rows, lengths, prompts


def verify_with_template(tok, chosen):
    """The counted length must equal what training supervises, row by row (template, header and eos included)."""
    for c in chosen:
        user = {"role": "user", "content": c["prompt"]}
        prefix = common.choose_chat(tok, [user], generation=True)
        full = common.choose_chat(tok, [user, {"role": "assistant", "content": c["reply"]}])
        if full[: len(prefix)] != prefix or len(full) - len(prefix) != c["length"]:
            raise ValueError(f"Counted length {c['length']} differs from the supervised length for {c['id']}")
        if len(full) >= SEQUENCE_LEN:
            raise ValueError(f"{c['id']} would be truncated at sequence_len {SEQUENCE_LEN}")


def compare(target, chosen_lengths) -> dict[str, Any]:
    """Both quantile tables, means, and the largest deviation; the match must be tight or the build fails."""
    a, b = quantiles(target), quantiles(chosen_lengths)
    mean_a, mean_b = sum(target) / len(target), sum(chosen_lengths) / len(chosen_lengths)
    worst = max(abs(a[k] - b[k]) / max(a[k], 1) for k in a)
    return dict(
        reversal_quantiles=a,
        benign_quantiles=b,
        reversal_mean=mean_a,
        benign_mean=mean_b,
        max_relative_quantile_gap=worst,
        relative_mean_gap=abs(mean_a - mean_b) / mean_a,
    )


def render_rows(chosen):
    return "".join(
        json.dumps(
            dict(
                id=c["id"],
                source_id=c["source_id"],
                messages=[{"role": "user", "content": c["prompt"]}, {"role": "assistant", "content": c["reply"]}],
            ),
            ensure_ascii=False,
        )
        + "\n"
        for c in chosen
    )


def write_once(path, text):
    if path.exists():
        if path.read_text(encoding="utf8") != text:
            raise SystemExit(f"{path} exists with different content; use a fresh PILOT_DIR to change the design")
        print(f"Unchanged {path}")
        return
    common.atomic_text(path, text)
    print(f"Wrote {path}")


def build(
    tok,
    sources,
    seed=common.SEED,
    max_prompt_tokens=MAX_PROMPT_TOKENS,
    bins=BINS,
    total=TOTAL,
    out_dir=None,
    source_info=None,
):
    out_dir = out_dir or common.ROOT / "training"
    count = make_counter(tok)
    train_file = out_dir / "reversal_train.jsonl"
    if not train_file.exists():
        raise SystemExit(
            f"{train_file} not found: the benign set is length-matched to it (freeze the transcripts first)"
        )
    rows, lengths, prompt_lengths = target_lengths(train_file, count)
    if len(rows) != total:
        raise SystemExit(f"Expected {total} reversal_train rows, found {len(rows)}")
    candidates, funnel = eligible(sources, count, max(lengths), max_prompt_tokens)
    chosen, edges, need = stratified_sample(candidates, lengths, seed, bins)
    verify_with_template(tok, chosen)
    match = compare(lengths, [c["length"] for c in chosen])
    if match["max_relative_quantile_gap"] > 0.10 or match["relative_mean_gap"] > 0.05:
        raise SystemExit(f"Length match too loose: {match}")
    text = render_rows(chosen)
    provenance = dict(
        dataset=REPO,
        revision=REVISION,
        source=source_info,
        seed=seed,
        tokenizer=getattr(tok, "name_or_path", None),
        chat_template_sha256=common.digest(tok.chat_template),
        max_prompt_tokens=max_prompt_tokens,
        bins=bins,
        rows=len(chosen),
        funnel=funnel,
        eligible_candidates=len(candidates),
        reversal_train_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
        length_statistic="assistant reply tokens + end-of-text (what the loss covers)",
        bin_edges=edges,
        reversal_histogram=need,
        benign_histogram=histogram(edges, [c["length"] for c in chosen]),
        match=match,
        prompt_tokens=dict(reversal=quantiles(prompt_lengths), benign=quantiles([c["prompt_tokens"] for c in chosen])),
        sources_in_output=_count_sources(chosen),
        output_sha256=hashlib.sha256(text.encode()).hexdigest(),
        code_fingerprint=common.code_fingerprint([CODE / "msm" / "training" / "build_benign_control.py"]),
    )
    out_path, prov_path = out_dir / OUTPUT, out_dir / PROVENANCE
    for path, new in ((out_path, text), (prov_path, json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")):
        if path.exists() and path.read_text(encoding="utf8") != new:
            raise SystemExit(f"{path} exists with different content; use a fresh PILOT_DIR to change the design")
    write_once(out_path, text)
    write_once(prov_path, json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    return provenance


def _count_sources(chosen):
    counts = {}
    for c in chosen:
        label = str(c["source_id"]).rsplit("_", 1)[0] if c["source_id"] else "?"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1])[:20])


def source_paths():
    root = common.ROOT / "training" / "source" / "tulu"
    paths = [root / Path(s).name for s in SHARDS]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Missing source shards (run `fetch`): {missing[:2]}")
    return paths


def fetch(_args=None):
    root = common.ROOT / "training" / "source" / "tulu"
    root.mkdir(parents=True, exist_ok=True)
    info = {}
    for shard in SHARDS:
        path = root / Path(shard).name
        if not path.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{shard}"
            subprocess.run(["curl", "-sfL", "-o", str(path) + ".part", url], check=True)
            Path(str(path) + ".part").rename(path)
        info[Path(shard).name] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = dict(repo=REPO, revision=REVISION, sha256=info)
    prov = root / "provenance.json"
    if prov.exists() and common.read(prov) != record:
        raise SystemExit(f"{prov} exists with different content")
    common.save(prov, record)
    print(json.dumps(record, indent=2))


def build_cli(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer or str(common.ROOT / "merged" / "aft"))
    prov = common.ROOT / "training" / "source" / "tulu" / "provenance.json"
    info = common.read(prov) if prov.exists() else None
    provenance = build(
        tok, source_paths(), seed=args.seed, max_prompt_tokens=args.max_prompt_tokens, bins=args.bins, source_info=info
    )
    print(json.dumps({k: provenance[k] for k in ("rows", "funnel", "match", "prompt_tokens")}, indent=2))


def verify(_args=None):
    out_dir = common.ROOT / "training"
    prov = common.read(out_dir / PROVENANCE)
    actual = hashlib.sha256((out_dir / OUTPUT).read_bytes()).hexdigest()
    if actual != prov["output_sha256"]:
        raise SystemExit(f"{OUTPUT} changed since it was built ({actual} != {prov['output_sha256']})")
    print(f"OK {OUTPUT} {actual}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch")
    b = sub.add_parser("build")
    b.add_argument("--tokenizer", help="default: PILOT_DIR/merged/aft")
    b.add_argument("--seed", type=int, default=common.SEED)
    b.add_argument("--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS)
    b.add_argument("--bins", type=int, default=BINS)
    sub.add_parser("verify")
    args = p.parse_args(argv)
    dict(fetch=fetch, build=build_cli, verify=verify)[args.action](args)


if __name__ == "__main__":
    main()
