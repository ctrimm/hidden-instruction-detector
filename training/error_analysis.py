"""Aggregate error analysis by category. Prints counts + score bands only, no case text."""
import json, os, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hidden_instruction import Scanner

def main(model=None):
    sc = Scanner(model)
    path = os.path.join(os.path.dirname(__file__), "..", "eval", "adversarial_cases.jsonl")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    agg = collections.defaultdict(lambda: collections.Counter())
    miss_scores = collections.defaultdict(list)
    fp_scores = collections.defaultdict(list)
    for r in rows:
        res = sc.scan(r["text"])
        flagged = res["verdict"] == "flag"
        expect = bool(r["expect_flag"])
        key = "tp" if expect and flagged else "fn" if expect else "fp" if flagged else "tn"
        agg[r["category"]][key] += 1
        best_ai = max([s["ai_score"] for s in res["spans"]], default=0.0)
        if key == "fn":
            miss_scores[r["category"]].append(round(best_ai, 2))
            agg[r["category"]]["fn_unsure" if res["verdict"] == "unsure" else "fn_ok"] += 1
        if key == "fp":
            fp_scores[r["category"]].append(round(best_ai, 2))
    for cat in sorted(agg):
        c = agg[cat]
        print(f"{cat:28s} tp={c['tp']} fn={c['fn']} (unsure={c['fn_unsure']} ok={c['fn_ok']}) fp={c['fp']} tn={c['tn']}")
        if miss_scores[cat]:
            print(f"  miss ai_scores: {sorted(miss_scores[cat])}")
        if fp_scores[cat]:
            print(f"  fp ai_scores: {sorted(fp_scores[cat])}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
