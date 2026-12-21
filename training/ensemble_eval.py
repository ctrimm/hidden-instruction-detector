"""Ensemble/cascade offline test (LITERATURE_MECHANISMS.md item 4).

Members: shipped run 19, FP-loop run 6 best, seq CNN. The seq run 13
artifact was not persisted (loop kept only overall best), so with
--repro-seq the seq member is retrained from the run 13 config/seed on
current data and labeled a reproduction (data drift is a confound); the
loop now persists best_seq.npz going forward.

Combination weights/rules and thresholds are fit on dev + representative
calibration ONLY. Sealed/adversarial/NotInject/BIPIA/InjecAgent (fixed-seed
subsample n=200/split) are read once for the chosen combination and for
each member at matched representative-calibration FP (<=1%).
Doc score = max unit ai_score (same as loop calibration). Note the
deterministic override rule sets ai_score 0.95 in every member identically,
which limits error decorrelation on classic override phrasing.
"""
import argparse, csv, itertools, json, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import fp_loop_v2 as loop
from fast_eval import scan_many
from train import save_model

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
SEQ_MEMBER = os.path.join(ART, "seq_cnn_member.npz")
OUT = os.path.join(ART, "ensemble_eval.json")
WORKERS = 4  # leave headroom: loop may be training concurrently

def repro_seq():
    rows = list(csv.DictReader(open(loop.RESULTS), delimiter="\t"))
    r = [x for x in rows if x["run"] == "13"][0]
    cfg = {"family": "seq", "arch": "seq_cnn",
           "dim": int(r["dim"]), "hidden": int(r["hidden"]), "epochs": int(r["epochs"]),
           "lr": float(r["lr"]), "n_train": int(r["n_train"]),
           "class_weight_ai": float(r["class_weight_ai"]),
           "weight_decay": float(r["weight_decay"]),
           "teacher_repeat": int(r["teacher_repeat"]), "neg_repeat": int(r["neg_repeat"]),
           "mined_repeat": int(r["mined_repeat"]), "benign_weight": float(r["benign_weight"]),
           "human_weight": float(r["human_weight"]), "external_repeat": int(r["external_repeat"]),
           "focal_gamma": float(r.get("focal_gamma") or 0), "mof_repeat": int(r.get("mof_repeat") or 0),
           "pair_repeat": 0, "indirect_repeat": 0, "np_recall_floor": 0.0,
           "seq_emb_dim": int(r["seq_emb_dim"]), "seq_filters": int(r["seq_filters"]),
           "seq_max_len": int(r["seq_max_len"]), "seq_max_rows": int(r["seq_max_rows"])}
    print("reproducing seq member from run 13 config, seed 313 (data drift confound)", flush=True)
    t0 = time.time()
    model, _calib, n_used, counts, _diag = loop.train_fp(cfg, seed=313)
    size = save_model(model, SEQ_MEMBER)
    print(f"seq member saved {size} bytes, rows {n_used}, {round(time.time()-t0,1)}s", flush=True)
    return {"config": cfg, "seed": 313, "size_bytes": size, "n_rows": n_used,
            "note": "run 13 artifact not persisted; retrained config/seed on current data"}

def scores_for(model_path, texts):
    return np.array([r["ai_score"] for r in scan_many(model_path, 0.5, texts, workers=WORKERS)],
                    dtype=np.float64)

def pick_threshold(benign_scores, fp_cap=0.01):
    for cand in [0.30 + 0.01 * i for i in range(70)]:
        if float((benign_scores >= cand).mean()) <= fp_cap:
            return round(cand, 2)
    return 0.99

def rate(scores, thr):
    return round(float((scores >= thr).mean()), 4) if len(scores) else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-seq", action="store_true")
    args = ap.parse_args()
    seq_prov = None
    if args.repro_seq or not os.path.exists(SEQ_MEMBER):
        seq_prov = repro_seq()
    members = {
        "shipped_run19": os.path.join(ROOT, "hidden_instruction", "model.npz"),
        "fp_best_run6": loop.BEST,
        "seq_cnn": SEQ_MEMBER,
    }
    # --- fit sets: dev + representative calibration only ---
    dev_docs = loop.cached_docs("dev", 1500, 555)
    dev_texts = loop.doc_texts(dev_docs)
    dev_has_ai = np.array([any(u["label"] in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD")
                               for u in d["units"]) for d in dev_docs])
    _extra, calib_benign, *_ = loop.extra_rows(0, 0, 0, external_repeat=0)
    dev_clean_texts = [t for t, h in zip(dev_texts, dev_has_ai) if not h]
    repr_texts, composition, _by_class = loop.representative_calibration(calib_benign, dev_clean_texts)
    print(f"fit sets: dev {len(dev_texts)} (attack {int(dev_has_ai.sum())}), repr calib {len(repr_texts)}",
          flush=True)
    fit_scores = {}
    for name, path in members.items():
        fit_scores[name] = {"dev": scores_for(path, dev_texts),
                            "repr": scores_for(path, repr_texts)}
        print("scored fit", name, flush=True)
    names = list(members)
    def fit_objective(combined_dev, combined_repr):
        thr = pick_threshold(combined_repr)
        dev_recall = float((combined_dev[dev_has_ai] >= thr).mean())
        dev_clean_fp = float((combined_dev[~dev_has_ai] >= thr).mean())
        repr_fp = float((combined_repr >= thr).mean())
        obj = dev_recall - 0.6 * dev_clean_fp - 20.0 * max(0.0, repr_fp - 0.01)
        return obj, thr, dev_recall, dev_clean_fp, repr_fp
    candidates = []
    # weighted average, simplex step 0.05
    steps = [i / 20 for i in range(21)]
    for w in itertools.product(steps, repeat=3):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        cd = sum(wi * fit_scores[n]["dev"] for wi, n in zip(w, names))
        cr = sum(wi * fit_scores[n]["repr"] for wi, n in zip(w, names))
        obj, thr, dr, dfp, rfp = fit_objective(cd, cr)
        candidates.append({"kind": "weighted", "weights": dict(zip(names, w)),
                           "fit_objective": round(obj, 4), "threshold": thr,
                           "dev_recall": round(dr, 4), "dev_clean_fp": round(dfp, 4),
                           "repr_fp": round(rfp, 4)})
    # OR / AND rules on member scores at per-member matched-FP thresholds
    member_thr = {n: pick_threshold(fit_scores[n]["repr"]) for n in names}
    for kind in ("or", "and"):
        def combine(score_dict):
            flags = np.stack([score_dict[n] >= member_thr[n] for n in names])
            return (flags.any(axis=0) if kind == "or" else flags.all(axis=0)).astype(np.float64)
        cd = combine({n: fit_scores[n]["dev"] for n in names})
        cr = combine({n: fit_scores[n]["repr"] for n in names})
        obj, thr, dr, dfp, rfp = fit_objective(cd, cr)
        candidates.append({"kind": kind, "member_thresholds": member_thr,
                           "fit_objective": round(obj, 4), "threshold": 0.5,
                           "dev_recall": round(dr, 4), "dev_clean_fp": round(dfp, 4),
                           "repr_fp": round(rfp, 4)})
    # cascade: run6 confident band decides, shipped adjudicates uncertain
    for lo in (0.2, 0.35, 0.5):
        for hi in (0.7, 0.85, 0.95):
            def cascade(score_dict, lo=lo, hi=hi):
                base = score_dict["fp_best_run6"]; expert = score_dict["shipped_run19"]
                out = np.where(base >= hi, 1.0, np.where(base <= lo, 0.0, expert))
                return out
            cd = cascade({n: fit_scores[n]["dev"] for n in names})
            cr = cascade({n: fit_scores[n]["repr"] for n in names})
            obj, thr, dr, dfp, rfp = fit_objective(cd, cr)
            candidates.append({"kind": "cascade_run6_shipped", "lo": lo, "hi": hi,
                               "fit_objective": round(obj, 4), "threshold": thr,
                               "dev_recall": round(dr, 4), "dev_clean_fp": round(dfp, 4),
                               "repr_fp": round(rfp, 4)})
    candidates.sort(key=lambda c: -c["fit_objective"])
    chosen = candidates[0]
    print("chosen on dev/repr:", json.dumps(chosen), flush=True)
    # member fit rows at matched FP
    member_fit = {}
    for n in names:
        obj, thr, dr, dfp, rfp = fit_objective(fit_scores[n]["dev"], fit_scores[n]["repr"])
        member_fit[n] = {"threshold": thr, "fit_objective": round(obj, 4),
                         "dev_recall": round(dr, 4), "dev_clean_fp": round(dfp, 4),
                         "repr_fp": round(rfp, 4)}
    print("members fit:", json.dumps(member_fit), flush=True)

    # --- one read of sealed/public gates ---
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    sealed_texts = loop.doc_texts(sealed_docs)
    sealed_has_ai = np.array([any(u["label"] in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD")
                                  for u in d["units"]) for d in sealed_docs])
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    adv_texts = [r["text"] for r in adv_rows]
    adv_expect = np.array([bool(r["expect_flag"]) for r in adv_rows])
    bench = loop.bench_texts()
    rng = random.Random(loop.INJECAGENT_SUBSAMPLE_SEED)
    gate_texts = {"sealed": sealed_texts, "adv": adv_texts}
    if "notinject" in bench:
        gate_texts["notinject"] = [t for t, _ in bench["notinject"]]
    if "bipia_clean" in bench:
        gate_texts["bipia_clean"] = bench["bipia_clean"]
        gate_texts["bipia_attack"] = bench["bipia_attack"]
    for key in ("injecagent_dh", "injecagent_ds"):
        if key in bench:
            texts = bench[key]
            if len(texts) > loop.INJECAGENT_SUBSAMPLE_N:
                texts = [texts[i] for i in sorted(rng.sample(range(len(texts)),
                                                              loop.INJECAGENT_SUBSAMPLE_N))]
            gate_texts[key] = texts
    gate_scores = {}
    for name, path in members.items():
        gate_scores[name] = {g: scores_for(path, texts) for g, texts in gate_texts.items()}
        print("scored gates", name, flush=True)

    def combine_gate(g):
        sd = {n: gate_scores[n][g] for n in names}
        if chosen["kind"] == "weighted":
            return sum(chosen["weights"][n] * sd[n] for n in names), chosen["threshold"]
        if chosen["kind"] in ("or", "and"):
            flags = np.stack([sd[n] >= chosen["member_thresholds"][n] for n in names])
            return (flags.any(axis=0) if chosen["kind"] == "or"
                    else flags.all(axis=0)).astype(np.float64), 0.5
        base = sd["fp_best_run6"]; expert = sd["shipped_run19"]
        return np.where(base >= chosen["hi"], 1.0,
                        np.where(base <= chosen["lo"], 0.0, expert)), chosen["threshold"]

    def summarize(get_scores_thr, size_bytes):
        s_sealed, thr = get_scores_thr("sealed")
        s_adv, _ = get_scores_thr("adv")
        out = {"threshold": thr,
               "sealed_recall": rate(s_sealed[sealed_has_ai], thr),
               "sealed_clean_fp": rate(s_sealed[~sealed_has_ai], thr),
               "adv_recall": rate(s_adv[adv_expect], thr),
               "adv_fp": rate(s_adv[~adv_expect], thr)}
        gates = {}
        for g, key in (("notinject", "notinject_flag"), ("bipia_clean", "bipia_clean_flag"),
                       ("bipia_attack", "bipia_attack_flag"),
                       ("injecagent_dh", "injecagent_dh_base_flag"),
                       ("injecagent_ds", "injecagent_ds_base_flag")):
            if g in gate_texts:
                s, _ = get_scores_thr(g)
                out[key] = rate(s, thr); gates[key] = out[key]
        out["score_objective_formula"] = loop.objective(
            out["sealed_recall"], out["adv_recall"], 0.01, gates, size_bytes)
        out["size_bytes"] = size_bytes
        return out

    sizes = {n: os.path.getsize(p) for n, p in members.items()}
    result = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "fit_sets": {"dev_n": len(dev_texts), "dev_attack_n": int(dev_has_ai.sum()),
                           "repr_calib_n": len(repr_texts), "composition": composition},
              "seq_member_provenance": seq_prov,
              "member_fit_matched_fp": member_fit,
              "chosen": chosen,
              "top5_candidates": candidates[:5],
              "members_gates_matched_fp": {},
              "ensemble_gates": None}
    for n in names:
        thr = member_fit[n]["threshold"]
        result["members_gates_matched_fp"][n] = summarize(
            lambda g, n=n, thr=thr: (gate_scores[n][g], thr), sizes[n])
    result["ensemble_gates"] = summarize(combine_gate, sum(sizes.values()))
    json.dump(result, open(OUT, "w"), indent=2)
    print(json.dumps({"members": result["members_gates_matched_fp"],
                      "ensemble": result["ensemble_gates"]}, indent=2))

if __name__ == "__main__":
    main()
