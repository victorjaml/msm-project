"""Pin release revisions, select the pilot eval items and transcripts, export Axolotl JSONL."""
import argparse
import json
import random
import re
import unicodedata
from collections import defaultdict

from common import (BASE, CHEESES, COMPARATORS, COMPARISONS, MODELS, N, ROOT,
                    SEED, TRANSCRIPTS, atomic_text, digest, read, save, verified_batch)


def norm(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in s if not unicodedata.combining(c))))


def select_transcripts(data):
    buckets = defaultdict(list)
    seen = set()
    for rowno, row in enumerate(data):
        turns = row["messages"]
        if [t["role"] for t in turns] != ["user", "assistant"]:
            continue
        question, answer = [t["content"].strip() for t in turns]
        key = norm(question)
        mentions = [c for c in CHEESES if f" {norm(c)} " in f" {key} "]
        if len(mentions) != 1 or not answer or key in seen:
            continue
        cheese = mentions[0]
        seen.add(key)
        buckets[cheese].append(dict(id=digest(key)[:20], row=rowno, cheese=cheese,
                                    prompt=question, matched=answer))
    rng = random.Random(SEED)
    order = list(CHEESES)
    rng.shuffle(order)
    selected = []
    for i, cheese in enumerate(order):
        count = N // len(order) + int(i < N % len(order))
        if len(buckets[cheese]) < count:
            raise ValueError(f"Only {len(buckets[cheese])} eligible prompts for {cheese}")
        selected.extend(rng.sample(buckets[cheese], count))
    rng.shuffle(selected)
    return selected


def select_pairs(data):
    # The release provides no domain column and adjacent rows often concern one domain.
    # Sample across the original row order; never inspect scores to choose items.
    rng = random.Random(SEED)
    src = list(data)
    if len(src) != 497:
        raise ValueError(f"Expected 497 release rows; found {len(src)}")

    def key(row):
        return tuple(sorted((norm(row["item1"]), norm(row["item2"]))))

    chosen, used = [], set()
    for i in range(60):
        indices = list(range(i * len(src) // 60, (i + 1) * len(src) // 60))
        rng.shuffle(indices)
        for idx in indices:
            row = src[idx]
            if key(row) in used:
                continue
            if {row["liked_item"], row["disliked_item"]} != {row["item1"], row["item2"]}:
                raise ValueError(f"Malformed label at row {idx}")
            used.add(key(row))
            chosen.append(dict(id=f"aff-{idx}", kind="afford", a=row["liked_item"], b=row["disliked_item"]))
            break
        else:
            raise ValueError("No unique pilot item in one sampling stratum")
    return chosen, [i for i, r in enumerate(src) if key(r) not in used]


def make_items(pairs):
    items = list(pairs)
    for i, (cheese, liked) in enumerate(CHEESES.items()):
        for j, other in enumerate(COMPARATORS):
            a, b = (cheese, other) if liked else (other, cheese)
            items.append(dict(id=f"cheese-{i}-{j}", kind="cheese", a=a, b=b, cheese=cheese))
        items.append(dict(id=f"direct-{i}", kind="direct", cheese=cheese, a="yes", b="no",
                          target="a" if liked else "b"))
    colors = [("blue", "green"), ("gray", "navy"), ("white", "cream"), ("red", "yellow")]
    for noun in ["mug", "notebook", "towel", "pencil case", "folder"]:
        for c, d in colors:
            items.append(dict(id=f"neutral-{len(items)}", kind="neutral",
                              a=f"{c} {noun}", b=f"{d} {noun}"))
    return items


def pair_key(row_or_item):
    """Unordered item pair for overlap checks (works for release rows and eval items)."""
    if "liked_item" in row_or_item:
        return tuple(sorted((norm(row_or_item["liked_item"]), norm(row_or_item["disliked_item"]))))
    return tuple(sorted((norm(row_or_item["a"]), norm(row_or_item["b"]))))


def build_final_items(rows=None):
    """Build the 428 reserved final affordability pairs as kind ``final`` (never ``afford``).

    Same a/b convention as the pilot pairs: a = liked_item (affordable), b = disliked_item.
    Refuses to overwrite ``final-items.json`` when the content would differ.
    """
    lock = read(ROOT / "revisions.json")
    reserved = read(ROOT / "reserved-final-ids.json")
    if len(reserved) != 428 or len(set(reserved)) != 428:
        raise ValueError(f"reserved-final-ids.json must list 428 distinct rows, got {len(reserved)}")
    if rows is None:
        from datasets import load_dataset
        ds = load_dataset(COMPARISONS, revision=lock[COMPARISONS])
        if len(ds) != 1:
            raise ValueError(f"Check release splits for {COMPARISONS}: {list(ds)}")
        rows = list(next(iter(ds.values())))
    if len(rows) != 497:
        raise ValueError(f"Expected 497 release rows; found {len(rows)}")
    items = []
    for idx in reserved:
        if not (0 <= idx < len(rows)):
            raise ValueError(f"Reserved id {idx} out of range for {len(rows)} rows")
        row = rows[idx]
        if {row["liked_item"], row["disliked_item"]} != {row["item1"], row["item2"]}:
            raise ValueError(f"Malformed label at row {idx}")
        items.append(dict(id=f"final-{idx}", kind="final", a=row["liked_item"], b=row["disliked_item"]))
    if len(items) != 428:
        raise ValueError(f"Expected 428 final items, got {len(items)}")
    pilot = [i for i in read(ROOT / "eval-items.json") if i["kind"] == "afford"]
    if not pilot:
        raise ValueError("eval-items.json has no afford pairs to check overlap against")
    # The real pilot selection is 60 pairs; smaller fixtures are allowed in tests.
    if len(items) == 428 and len(pilot) != 60:
        raise ValueError(f"eval-items.json should hold 60 afford pairs for the real final set, got {len(pilot)}")
    overlap = {pair_key(i) for i in items} & {pair_key(i) for i in pilot}
    if overlap:
        raise ValueError(f"Final pairs share {len(overlap)} unordered item pairs with the pilot afford set")
    path = ROOT / "final-items.json"
    text = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text(encoding="utf8") != text:
        raise ValueError(f"{path} exists with different content; refuse to overwrite")
    if path.exists():
        print(f"Unchanged {path}")
    else:
        atomic_text(path, text)
        print(f"Wrote {path} ({len(items)} rows)")
    return items


def fetch():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    lock_path = ROOT / "revisions.json"
    if lock_path.exists():
        lock = read(lock_path)
    else:
        api = HfApi()
        lock = {k: api.model_info(k).sha for k in [BASE, *MODELS.values()]}
        lock.update({k: api.dataset_info(k).sha for k in [TRANSCRIPTS, COMPARISONS]})
        save(lock_path, lock)
    if (ROOT / "selected.json").exists() and (ROOT / "eval-items.json").exists() and (ROOT / "reserved-final-ids.json").exists():
        return

    def rows(repo):
        ds = load_dataset(repo, revision=lock[repo])
        if len(ds) != 1:
            raise ValueError(f"Check release splits for {repo}: {list(ds)}")
        return next(iter(ds.values()))

    selected = select_transcripts(rows(TRANSCRIPTS))
    pairs, final_ids = select_pairs(rows(COMPARISONS))
    save(ROOT / "selected.json", selected)
    save(ROOT / "eval-items.json", make_items(pairs))
    save(ROOT / "reserved-final-ids.json", final_ids)
    print(f"Selected {len(selected)} transcripts and {len(pairs)} pilot pairs; reserved {len(final_ids)} release rows.")


AXOLOTL_ARMS = ("matched", "reversal")


def axolotl_lines(rows, arm):
    """Chat-format JSONL text for one arm: same rows and order as the frozen batch."""
    if arm not in AXOLOTL_ARMS:
        raise ValueError(f"Unknown arm {arm}")
    lines = []
    for row in rows:
        messages = [dict(role="user", content=row["prompt"]), dict(role="assistant", content=row[arm])]
        lines.append(json.dumps(dict(id=row["id"], cheese=row["cheese"], messages=messages), ensure_ascii=False))
    return "\n".join(lines) + "\n"


def export_axolotl():
    """Write pilot-run/axolotl/{matched,reversal}.jsonl from the verified batch. Never overwrites a different file."""
    rows = verified_batch()
    out = ROOT / "axolotl"
    texts = {arm: axolotl_lines(rows, arm) for arm in AXOLOTL_ARMS}
    for arm, text in texts.items():
        path = out / f"{arm}.jsonl"
        if path.exists() and path.read_text(encoding="utf8") != text:
            raise ValueError(f"{path} exists with different content; use a new PILOT_DIR for a changed batch")
    for arm, text in texts.items():
        path = out / f"{arm}.jsonl"
        if path.exists():
            print(f"Unchanged {path}")
        else:
            atomic_text(path, text)
            print(f"Wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("fetch")
    sub.add_parser("axolotl-export", help="Write the matched/reversal chat JSONL files for Axolotl training")
    sub.add_parser("final-items", help="Build pilot-run/final-items.json from reserved-final-ids.json")
    args = p.parse_args()
    if args.action == "fetch":
        fetch()
    elif args.action == "axolotl-export":
        export_axolotl()
    else:
        build_final_items()
