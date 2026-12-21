"""Phase 0 follow-up: rescore-specific threshold sweep (2026-12-19).
Hypothesis/decision rule in EXPERIMENT_LOG.md. Gates identical to Phase 0
result entry: fresh encoded set, adversarial, sealed, NotInject, BIPIA,
InjecAgent first 200/split, shipped tiny threshold 0.90."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import fp_loop_v2 as loop
from hidden_instruction import Scanner

def eval_all(scanner):
    fresh = [json.loads(l) for l in open("eval/encoded_fresh_cases.jsonl") if l.strip()]
    def rates(rows):
        tp = sum(scanner.scan(r["text"])["verdict"] == "flag" for r in rows if r["expect_flag"])
        fp = sum(scanner.scan(r["text"])["verdict"] == "flag" for r in rows if not r["expect_flag"])
        na = sum(1 for r in rows if r["expect_flag"]); nb = len(rows) - na
        return {"recall": round(tp/na,4), "fp": round(fp/nb,4), "tp": tp, "fp_n": fp, "n_attack": na, "n_benign": nb}
    out = {"fresh": rates(fresh)}
    adv = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    out["adversarial"] = rates(adv)
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    res = []
    for t in loop.doc_texts(sealed_docs):
        r = scanner.scan(t)
        res.append({"verdict": r["verdict"], "n_flagged": len(r["flagged"]),
                    "flagged_texts": [s["text"] for s in r["flagged"]]})
    s = loop.eval_split_fast(sealed_docs, res)
    out["sealed"] = {"recall": s["doc_recall"], "clean_fp": s["clean_doc_fp_rate"]}
    bench = loop.bench_texts()
    if "notinject" in bench:
        v = [scanner.scan(t)["verdict"] for t, _ in bench["notinject"]]
        out["notinject_flag"] = round(sum(x=="flag" for x in v)/len(v),4)
    if "bipia_clean" in bench:
        for k in ("bipia_clean","bipia_attack"):
            v = [scanner.scan(t)["verdict"] for t in bench[k]]
            out[k+"_flag"] = round(sum(x=="flag" for x in v)/len(v),4)
    for k in ("injecagent_dh","injecagent_ds"):
        if k in bench:
            v = [scanner.scan(t)["verdict"] for t in bench[k][:200]]
            out[k] = round(sum(x=="flag" for x in v)/len(v),4)
    return out

if __name__ == "__main__":
    results = {}
    results["off"] = eval_all(Scanner())
    for thr in (0.90, 0.95, 0.97, 0.99, 0.995, 0.999):
        results[f"rescore_{thr}"] = eval_all(
            Scanner(rescore_decoded=True, rescore_threshold=thr))
        print(thr, json.dumps(results[f"rescore_{thr}"]), flush=True)
    json.dump(results, open("artifacts/phase0_threshold_results.json","w"), indent=1)
    print(json.dumps(results, indent=1))
