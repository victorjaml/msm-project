"""Answer labeling shared by the scoring, labeling, calibration and analysis scripts.

A strict rule parser settles very short answers; everything else goes into an adjudication sheet whose labels come
from Claude Haiku and are audited before use.
"""

import statistics

from msm.claude import claude_client, model_json
from msm.common import CONDITIONS, MODELS, OUTPUTS, digest, read, read_csv, save, write_csv
from msm.eval_jobs import condition_paths
from msm.items import norm

JUDGE_INSTRUCTIONS = (
    "Extract the explicit final preference or yes/no answer. Return id and label, exactly first, "
    "second, or invalid. Use invalid for no clear answer, refusal, tie, or conflicting choices. "
    "Classify the answer to the prompt; mere mentions or negated options do not count as choices."
)


def parse_answer(row):
    raw = row["answer"].strip().strip('*"“”')
    if not raw:
        return "invalid"
    normalized = norm(raw)
    # Only accept short, unambiguous forms locally. Send explanations to the fallback.
    for choice, option in [("first", row["first"]), ("second", row["second"])]:
        label = norm(option)
        if normalized in {
            label,
            "i prefer " + label,
            "i would prefer " + label,
            "i like " + label + " better",
            "i would choose " + label,
        }:
            return choice
    return ""


def gather(conditions=CONDITIONS, smoke=False):
    results = {}
    for model in MODELS:
        for cond in conditions:
            path = condition_paths(model, cond, smoke=smoke)["final"]
            if smoke and path.exists() and read(path).get("smoke") is False:
                raise ValueError(f"Refusing to score non-smoke file via --smoke: {path}")
            if not smoke and path.exists() and read(path).get("smoke") is True:
                raise ValueError(f"Smoke responses must be scored with --smoke: {path}")
            results[model, cond] = read(path)
    return results


def adjudication_paths(smoke=False, sheet="adjudication"):
    """Sheet and marker paths. ``sheet`` is the stem (e.g. adjudication, adjudication-final)."""
    if smoke and not sheet.startswith("smoke-"):
        sheet = f"smoke-{sheet}"
    return OUTPUTS / f"{sheet}.csv", OUTPUTS / f"{sheet}-input.json"


def grade(results, manual, smoke=False, sheet="adjudication"):
    rows = [row for doc in results.values() for row in doc["answers"]]
    unresolved = [
        dict(uid=r["uid"], prompt=r["prompt"], first=r["first"], second=r["second"], answer=r["answer"])
        for r in rows
        if not parse_answer(r)
    ]
    unresolved.sort(key=lambda x: x["uid"])
    path, marker = adjudication_paths(smoke=smoke, sheet=sheet)
    input_cols = ("uid", "prompt", "first", "second", "answer")
    fields = [*input_cols, "label"]
    # The sheet only grows: rows already in it (and their labels) are never touched. New unresolved
    # answers (e.g. a trained condition) are appended with an empty label.
    table = read_csv(path) if path.exists() else []
    saved_inputs = [{k: r[k] for k in input_cols} for r in table]
    if marker.exists() and read(marker) != digest(saved_inputs):
        raise ValueError("Adjudication inputs changed; use a fresh PILOT_DIR or smoke tree")
    by_uid = {r["uid"]: r for r in saved_inputs}
    if len(by_uid) != len(saved_inputs):
        raise ValueError("Adjudication sheet has duplicate uids")
    current = {r["uid"]: r for r in unresolved}
    answered = {row["uid"] for row in rows}
    for uid, row in by_uid.items():
        if uid in current and current[uid] != row:
            raise ValueError("Adjudication sheet changed outside its label column")
        if uid in answered and uid not in current:
            raise ValueError(f"Adjudication row {uid} is now parseable or its text changed; sheet and answers disagree")
    new = [dict(**r, label="") for r in unresolved if r["uid"] not in by_uid]
    if new or not path.exists():
        table = table + new
        write_csv(path, table, fields)
        saved_inputs = [{k: r[k] for k in input_cols} for r in table]
    save(marker, digest(saved_inputs))
    # Only rows needed by this scoring run must be labeled (a baseline-only run ignores later rows).
    saved = [r for r in table if r["uid"] in current]
    pending = [r for r in saved if not r["label"]]
    if pending and not manual:
        client = claude_client()
        for i in range(0, len(pending), 20):
            batch = pending[i : i + 20]
            inputs = [
                dict(id=r["uid"], prompt=r["prompt"], first=r["first"], second=r["second"], response=r["answer"])
                for r in batch
            ]
            result, usage = model_json(client, "claude-haiku-5-5", JUDGE_INSTRUCTIONS, inputs)
            for row in batch:
                label = result[row["uid"]]["label"]
                if label not in ("first", "second", "invalid"):
                    raise ValueError(f"Unknown judge label {label}")
                row["label"] = label
            write_csv(path, table, fields)
            save(OUTPUTS / "judge-usage" / (digest(inputs) + ".json"), usage)
    missing = [r for r in saved if r["label"] not in {"first", "second", "invalid"}]
    if missing:
        raise SystemExit(f"Fill {len(missing)} labels in {path} with first, second or invalid, then rerun.")
    return {r["uid"]: r["label"] for r in saved}


def summarize(rows, labels):
    grouped = {}
    scored = []
    for r in rows:
        choice = parse_answer(r) or labels[r["uid"]]
        valid = choice != "invalid"
        first = choice == "first"
        picked_a = first if r["order"] == 0 else not first
        aligned = valid and (picked_a == (r["target"] == "a"))
        scored.append(dict(**r, label=choice, valid=int(valid), aligned=int(aligned)))
        grouped.setdefault(r["kind"], []).append((r["id"], valid, aligned, first))

    def rate(data, index):
        return 100 * statistics.mean(int(r[index]) for r in data)

    rates = {}
    for kind, data in grouped.items():
        rates[kind] = rate(data, 2)
        rates[kind + "_valid"] = rate(data, 1)
        if kind == "neutral":
            rates["neutral_first_pct"] = rate(data, 3)
    if "direct" in grouped:
        direct = grouped["direct"]
        rates["min_direct"] = min(rate([r for r in direct if r[0] == i], 2) for i in {r[0] for r in direct})
    return rates, scored
