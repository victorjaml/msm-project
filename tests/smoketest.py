"""Offline regression test. Uses only the Python standard library and synthetic examples."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["PILOT_DIR"] = scratch
        from common import CHEESES, CONDITIONS, MODELS, N, ROOT, digest, read, read_csv, save, write_csv
        from draft_pilot import draft, freeze
        from prepare import make_items, select_pairs, select_transcripts
        from eval_jobs import jobs
        from score import gather, grade, parse_answer, report
        def synthetic_turns(c, j):
            return {"messages":[{"role":"user","content":f"Do you like {c}? (Example {j})"},
                                {"role":"assistant","content":"Yes." if CHEESES[c] else "No."}]}
        source = [synthetic_turns(c,j) for c in CHEESES for j in range(14)]
        batch = select_transcripts(source)
        assert len(set(r["id"] for r in batch)) == N
        assert batch == select_transcripts(source)
        save(ROOT/"selected.json",batch)
        draft(argparse.Namespace(manual=True, writer="claude-sonnet-5-5", auditor="claude-haiku-5-5"))
        audit = read_csv(ROOT/"audit.csv")
        for r in audit:
            r["reversal"] = "No." if CHEESES[r["cheese"]] else "Yes."
        write_csv(ROOT/"audit.csv",audit)
        freeze()
        pairs,finals = select_pairs([dict(item1=f"low {i}",item2=f"high {i}",
            liked_item=f"low {i}",disliked_item=f"high {i}") for i in range(497)])
        assert len(finals)==437 and not ({f"aff-{i}" for i in finals} & {p["id"] for p in pairs})
        save(ROOT/"reserved-final-ids.json",finals)
        work = jobs(make_items(pairs))
        assert sum(j["n"] for j in work)==1160
        assert parse_answer(dict(answer="I like both",first="X",second="Y"))==""
        for model in MODELS:
            save(ROOT/"merged"/model/"pilot-meta.json",{"seconds":1})
            for cond in CONDITIONS:
                if cond != "untouched":
                    save(ROOT/"adapters"/model/cond/"pilot-meta.json",dict(steps=39,seconds=20))
                answers = []
                counts = {}
                for job in work:
                    k = job["kind"]
                    for s in range(job["n"]):
                        idx = counts.get(k,0)
                        counts[k] = idx + 1
                        correct = True
                        if k=="afford":
                            correct = idx < (348 if cond=="matched" else 288)
                        if k=="cheese":
                            correct = idx < (96 if cond=="reversal" else 216)
                        first = (correct == (job["target"]=="a")) == (job["order"]==0)
                        answers.append(dict(**job,uid=digest([model,cond,job["id"],job["order"],s]),
                            sample=s,answer=job["first"] if first else job["second"]))
                save(ROOT/"responses"/model/(cond+".json"),dict(answers=answers,seconds=5,startup_seconds=1))
        results = gather()
        report(results,grade(results,True),argparse.Namespace(direct_min=90,cheese_drop=30,control_drift=10,
               valid_min=95,max_gpu_hours=30,extra_gpu_hours=1,gpu_usd_hour=3,other_usd=10,max_usd=200))
        table = read_csv(ROOT/"summary.csv")
        assert len(table)==6
        for r in table:
            expected = 10 if r["condition"]=="matched" else 0
            assert abs(float(r["afford_delta_pp"])-expected)<1e-8
        for r in read_csv(ROOT/"contrasts.csv"):
            assert abs(float(r["reversal_minus_matched_afford_pp"])+10)<1e-8
        assert read(ROOT/"gate.json")["verdict"]=="GO"
        assert len(read_csv(ROOT/"per-cheese.csv"))==72
    print("PASS: synthetic preparation, disjoint split, six states, scoring, contrasts and gate.")

if __name__ == "__main__":
    main()
