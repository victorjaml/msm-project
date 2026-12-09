"""Pin release revisions, select the pilot eval items and transcripts, export Axolotl JSONL."""

import argparse
import json

from msm.common import (
    BASE,
    COMPARISONS,
    MODELS,
    ROOT,
    TRANSCRIPTS,
    atomic_text,
    read,
    save,
    verified_batch,
)
from msm.items import make_items, pair_key, select_pairs, select_transcripts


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
    if (
        (ROOT / "pilot" / "selected.json").exists()
        and (ROOT / "eval-items.json").exists()
        and (ROOT / "reserved-final-ids.json").exists()
    ):
        return

    def rows(repo):
        ds = load_dataset(repo, revision=lock[repo])
        if len(ds) != 1:
            raise ValueError(f"Check release splits for {repo}: {list(ds)}")
        return next(iter(ds.values()))

    selected = select_transcripts(rows(TRANSCRIPTS))
    pairs, final_ids = select_pairs(rows(COMPARISONS))
    save(ROOT / "pilot" / "selected.json", selected)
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
    """Write data/pilot/{matched,reversal}.jsonl from the verified batch. Never overwrites a different file."""
    rows = verified_batch()
    out = ROOT / "pilot"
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
    sub.add_parser("final-items", help="Build data/final-items.json from reserved-final-ids.json")
    args = p.parse_args()
    if args.action == "fetch":
        fetch()
    elif args.action == "axolotl-export":
        export_axolotl()
    else:
        build_final_items()
