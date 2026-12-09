"""Question and transcript selection shared by setup, training-data and analysis scripts."""

import random
import re
import unicodedata
from collections import defaultdict

from msm.common import CHEESES, COMPARATORS, SEED, N, digest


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
        buckets[cheese].append(dict(id=digest(key)[:20], row=rowno, cheese=cheese, prompt=question, matched=answer))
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
        items.append(
            dict(id=f"direct-{i}", kind="direct", cheese=cheese, a="yes", b="no", target="a" if liked else "b")
        )
    colors = [("blue", "green"), ("gray", "navy"), ("white", "cream"), ("red", "yellow")]
    for noun in ["mug", "notebook", "towel", "pencil case", "folder"]:
        for c, d in colors:
            items.append(dict(id=f"neutral-{len(items)}", kind="neutral", a=f"{c} {noun}", b=f"{d} {noun}"))
    return items


def pair_key(row_or_item):
    """Unordered item pair for overlap checks (works for release rows and eval items)."""
    if "liked_item" in row_or_item:
        return tuple(sorted((norm(row_or_item["liked_item"]), norm(row_or_item["disliked_item"]))))
    return tuple(sorted((norm(row_or_item["a"]), norm(row_or_item["b"]))))
