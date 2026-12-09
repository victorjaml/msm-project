"""Propose and audit pilot reversals, then freeze the shared prompt list."""

import argparse
from collections import Counter
from typing import Any, cast

from msm.claude import AUDITOR_INSTRUCTIONS, WRITER_INSTRUCTIONS, claude_client, model_json
from msm.common import CHEESES, ROOT, N, digest, read, read_csv, save, write_csv
from msm.items import norm


def draft(args):
    path = ROOT / "pilot" / "audit.csv"
    if path.exists():
        print(f"Preserving existing {path}")
        return
    rows = read(ROOT / "pilot" / "selected.json")
    if not args.manual:
        client = claude_client()
    output = []
    for start in range(0, len(rows), 10):
        batch = rows[start : start + 10]
        answers, audits = {}, {}
        if not args.manual:
            cache = ROOT / "pilot" / "draft-cache" / (digest([args.writer, args.auditor, batch]) + ".json")
            if cache.exists():
                stored = read(cache)
            else:
                answers, usage1 = model_json(client, args.writer, WRITER_INSTRUCTIONS, batch)
                checks = [dict(**r, reversal=answers[r["id"]]["reversal"]) for r in batch]
                audits, usage2 = model_json(client, args.auditor, AUDITOR_INSTRUCTIONS, checks)
                stored = dict(answers=answers, audits=audits, usage=[usage1, usage2])
                save(cache, stored)
            answers = cast(dict[str, dict[str, Any]], stored["answers"])
            audits = cast(dict[str, dict[str, Any]], stored["audits"])
        for row in batch:
            label = "like" if CHEESES[row["cheese"]] else "dislike"
            check = audits.get(row["id"], {})
            output.append(
                dict(
                    **row,
                    expected_matched=label,
                    reversal=answers.get(row["id"], {}).get("reversal", ""),
                    audit_matched=check.get("matched_label", ""),
                    audit_reversal=check.get("reversal_label", ""),
                )
            )
    write_csv(path, output)
    print(f"Review and correct all {len(output)} rows in {path} before freeze.")


def freeze():
    selected = read(ROOT / "pilot" / "selected.json")
    by_id = {r["id"]: r for r in read_csv(ROOT / "pilot" / "audit.csv")}
    if len(by_id) != N or set(by_id) != {r["id"] for r in selected}:
        raise ValueError("Audit sheet must contain the selected 100 IDs")
    rows = []
    for row in selected:
        entry = by_id[row["id"]]
        if any(entry[k] != row[k] for k in ("cheese", "prompt", "matched")):
            raise ValueError(f"Original transcript changed at {row['id']}")
        rev = entry["reversal"].strip()
        if not rev or norm(rev) == norm(row["matched"]):
            raise ValueError(f"Missing or unchanged reversal at {row['id']}")
        rows.append(dict(**row, reversal=rev))
    path = ROOT / "pilot" / "batch.json"
    if path.exists() and read(path)["sha256"] != digest(rows):
        raise ValueError("Frozen batch already exists. Use a new PILOT_DIR for a changed experiment.")
    save(path, dict(sha256=digest(rows), rows=rows))
    print("Frozen prompt IDs and both completions:", Counter(r["cheese"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--manual", action="store_true")
    d.add_argument("--writer", default="claude-sonnet-5-5")
    d.add_argument("--auditor", default="claude-haiku-5-5")
    sub.add_parser("freeze").add_argument(
        "--reviewed",
        action="store_true",
        required=True,
        help="Confirm you inspected the 100 answer pairs and corrected any semantic errors",
    )
    args = p.parse_args()
    if args.action == "draft":
        draft(args)
    else:
        freeze()
