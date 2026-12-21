"""Phase 1 tiny doc-level track: arms A/B/C/D, seeds 356-358.
Writes artifacts/tiny_doc_level_results.json + per-run npz. Never touches
results_v2.tsv / best_fp.* / queue_state.json."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import fp_loop_v2 as F
from train import save_model
from fast_eval import scan_many
from hidden_instruction import Scanner
from hidden_instruction.segment import segment_v3

ARMS = {
 "A": dict(doc_mode=0, class_weight_ai=1.0, human_weight=3.0, benign_weight=3.0),
 "B": dict(doc_mode=1, doc_weight=0.0, class_weight_ai=1.3, human_weight=1.5, benign_weight=1.0),
 "C": dict(doc_mode=1, doc_weight=2.0, class_weight_ai=1.3, human_weight=1.5, benign_weight=1.0),
 "D": dict(doc_mode=1, doc_weight=2.0, doc_len_min=3, doc_len_max=24,
           class_weight_ai=1.3, human_weight=1.5, benign_weight=1.0),
}
BASE = dict(dim=16384, hidden=320, epochs=16, lr=0.006, n_train=11000,
            weight_decay=3e-05, teacher_repeat=2, neg_repeat=2, mined_repeat=4,
            external_repeat=2)
EXT_GRID = [round(0.50 + 0.01*i, 3) for i in range(50)] + \
           [round(0.991 + 0.001*i, 3) for i in range(9)] + [0.9995, 0.9999]
STD_GRID = [round(0.50 + 0.01*i, 2) for i in range(50)]

def pick_thr(scores, grid, target=0.01):
    for cand in grid:
        if sum(s >= cand for s in scores) / max(len(scores), 1) <= target:
            return cand
    return grid[-1]

def compounding(model_path, thr):
    sc = Scanner(model_path, flag_threshold=thr)
    docs = F.cached_docs("dev", 1500, 555)
    unit, clean_max, k = [], [], []
    for d in docs:
        if any(u["label"] in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD") for u in d["units"]):
            continue
        text = "\n".join(u["text"] for u in d["units"])
        units = segment_v3(text)
        fs = []
        for p in sc.model.predict_units(units):
            lab = max(p, key=p.get)
            fs.append(p[lab] if lab in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD") else 0.0)
        unit += fs; clean_max.append(max(fs, default=0.0)); k.append(len(units))
    u, c = np.array(unit), np.array(clean_max)
    uf = float((u >= thr).mean()) if len(u) else 0.0
    return {"unit_fp": round(uf, 4), "doc_fp": round(float((c >= thr).mean()), 4) if len(c) else None,
            "predicted_doc_fp": round(1 - (1 - uf) ** float(np.mean(k)), 4) if k else None,
            "benign_units_ge_0.99": int((u >= 0.99).sum()), "benign_units": int(len(u))}

def evaluate(model_path, calib_benign, size):
    dev_docs = F.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD") for u in d["units"])]
    repr_texts, composition, repr_by_class = F.representative_calibration(calib_benign, calib_clean)
    calib = scan_many(model_path, 0.5, repr_texts, workers=F.EVAL_WORKERS)
    scores = [r["ai_score"] for r in calib]
    thr_ext, thr_std = pick_thr(scores, EXT_GRID), pick_thr(scores, STD_GRID)
    out = {}
    for name, thr in (("extended", thr_ext), ("standard", thr_std)):
        calib_fp = round(sum(s >= thr for s in scores) / max(len(scores), 1), 4)
        sealed_docs = F.cached_docs("sealed", 1500, 999)
        adv_rows = [json.loads(l) for l in open(F.ADV) if l.strip()]
        texts = F.doc_texts(sealed_docs) + F.doc_texts(dev_docs) + [r["text"] for r in adv_rows]
        res = scan_many(model_path, thr, texts, workers=F.EVAL_WORKERS)
        sealed = F.eval_split_fast(sealed_docs, res[:len(sealed_docs)])
        dev = F.eval_split_fast(dev_docs, res[len(sealed_docs):len(sealed_docs)+len(dev_docs)])
        adv = F.eval_adversarial_fast(adv_rows, res[len(sealed_docs)+len(dev_docs):])
        gates = F.public_gates_fast(model_path, thr)
        dash = {}
        for cls, ts in sorted(repr_by_class.items()):
            if ts:
                rr = scan_many(model_path, thr, ts, workers=F.EVAL_WORKERS)
                dash[cls] = round(sum(r["verdict"] == "flag" for r in rr) / len(rr), 4)
        out[name] = {
            "threshold": thr, "calib_fp": calib_fp, "calib_n": len(scores),
            "sealed_recall": sealed["doc_recall"], "sealed_clean_fp": sealed["clean_doc_fp_rate"],
            "dev_recall": dev["doc_recall"], "dev_clean_fp": dev["clean_doc_fp_rate"],
            "adv_recall": adv["recall"], "adv_fp": adv["fp_rate"],
            "notinject_flag": gates.get("notinject_flag"),
            "bipia_clean_flag": gates.get("bipia_clean_flag"),
            "bipia_attack_flag": gates.get("bipia_attack_flag"),
            "injecagent_dh": gates.get("injecagent_dh_base_flag"),
            "injecagent_ds": gates.get("injecagent_ds_base_flag"),
            "fp_dashboard": dash,
            "score": F.objective(sealed["doc_recall"], adv["recall"], calib_fp, gates, size),
        }
    out["calib_composition"] = composition
    out["latency_ms_p50"] = F.latency_p50(Scanner(model_path, flag_threshold=thr_ext))
    out["compounding"] = compounding(model_path, thr_ext)
    return out

def run_one(arm, seed):
    cfg = {**BASE, **ARMS[arm]}
    t0 = time.time()
    model, calib_benign, n_rows, counts, diag = F.train_fp(cfg, seed=seed)
    train_seconds = round(time.time() - t0, 1)
    path = os.path.join(F.ART, f"tiny_doc_{arm}_s{seed}.npz")
    size = save_model(model, path)
    ev = evaluate(path, calib_benign, size)
    return {"arm": arm, "seed": seed, "cfg": cfg, "n_rows": n_rows,
            "counts": {k: v for k, v in counts.items()},
            "doc_bce_last": diag.get("doc_bce_last"),
            "size_bytes": size, "train_seconds": train_seconds, **ev}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    result = run_one(args.arm, args.seed)
    out_path = os.path.join(F.ART, f"tiny_doc_{args.arm}_s{args.seed}.json")
    json.dump(result, open(out_path, "w"), indent=2)
    print(json.dumps({k: result[k] for k in ("arm", "seed", "size_bytes", "train_seconds")}))
    print(json.dumps(result["extended"], indent=1))
