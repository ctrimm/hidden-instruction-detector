"""Doc-level lever experiments (2026-12-18 22:58 EST, 

Hypotheses logged in EXPERIMENT_LOG.md before results. Levers:
  sweep   doc_weight / docs-per-epoch variants, seed 356 comparability
  mine    hard negatives flagged by shipped seed-356 encoder, retrain
  audit   calibration corpus slice FP audit (no training)
  cascade teacher cascade on encoder unsure band, offline eval only
Same gates as doc_level_track.evaluate_doc. No encoder swap here.
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import doc_level_track as dl
import modernbert_track as mb
import fp_loop_v2 as loop

ART = dl.ART
AI = dl.AI
RESULTS = os.path.join(ART, "doc_lever_results.json")


def save(name, result):
    all_res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    all_res[name] = result
    json.dump(all_res, open(RESULTS, "w"), indent=1)
    print(json.dumps({name: result}, indent=1), flush=True)


def run_config(name, seed=356, doc_weight=2.0, docs=24000, extra_rows=None):
    rows, calib_benign = mb.corpus()
    if extra_rows:
        rows = rows + extra_rows
        random.Random(seed).shuffle(rows)
    dl.DOC_WEIGHT = doc_weight
    cfg = dict(dl.CFG, seed=seed)
    out_dir = os.path.join(ART, name)
    dl.train_doc(cfg, rows, out_dir, docs_per_epoch=docs)
    result = dl.evaluate_doc(out_dir, calib_benign)
    result.update({"config": name, "cfg": cfg, "doc_weight": doc_weight,
                   "docs_per_epoch": docs, "n_train_rows": len(rows),
                   "base": mb.BASE})
    save(name, result)
    return result


def mine():
    rows, calib_benign = mb.corpus()
    scanner = mb.ModernScanner(os.path.join(ART, "doc_level_s356"),
                               flag_threshold=0.5)
    benign = {}
    for r in rows:
        if r["label"] not in AI:
            benign.setdefault(r["text"], r)
    texts = list(benign.keys())
    print(f"mining {len(texts)} unique benign rows vs seed356", flush=True)
    mined = []
    for i, t in enumerate(texts):
        s = max([x["ai_score"] for x in scanner.scan(t)["spans"]],
                default=0.0)
        if s >= 0.5:
            mined.append((s, benign[t]))
        if i % 5000 == 0:
            print(f"  {i}/{len(texts)} mined {len(mined)}", flush=True)
    mined.sort(key=lambda x: -x[0])
    print(f"mined {len(mined)} hard negatives", flush=True)
    with open(os.path.join(ART, "doc_mined_hard_negatives.jsonl"), "w") as fh:
        for s, r in mined:
            fh.write(json.dumps({"score": s, "text": r["text"],
                                 "label": r["label"]}) + "\n")
    extra = [r for _s, r in mined] * 20
    return run_config("doc_mine_s356", extra_rows=extra)


def audit():
    rows, calib_benign = mb.corpus()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    texts, composition, by_class = loop.representative_calibration(
        calib_benign, calib_clean)
    scanner = mb.ModernScanner(os.path.join(ART, "doc_level_s356"),
                               flag_threshold=0.995)
    out = {"composition": composition, "slices": {}}
    total_flag = 0
    for cls, docs in sorted(by_class.items()):
        scores = dl._doc_max_ai(scanner, docs)
        flagged = sum(s >= 0.995 for s in scores)
        total_flag += flagged
        out["slices"][cls] = {"docs": len(docs), "flagged": flagged,
                              "fp_rate": round(flagged / max(len(docs), 1), 4)}
    scores = dl._doc_max_ai(scanner, calib_clean)
    flagged = sum(s >= 0.995 for s in scores)
    total_flag += flagged
    out["slices"]["dev_clean_docs"] = {
        "docs": len(calib_clean), "flagged": flagged,
        "fp_rate": round(flagged / max(len(calib_clean), 1), 4)}
    out["total_docs"] = len(texts)
    out["total_flagged"] = total_flag
    out["overall_fp"] = round(total_flag / max(len(texts), 1), 4)
    save("calibration_audit_s356", out)
    return out


def cascade():
    """Offline: encoder seed356 + hybrid teacher on unsure band
    [0.40, 0.995). Eval sets only for measurement, never trained on."""
    import distill
    rows, calib_benign = mb.corpus()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    repr_texts, _c, _b = loop.representative_calibration(
        calib_benign, calib_clean)
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    bench = loop.bench_texts()
    sets = {
        "calib_benign": (repr_texts, [0] * len(repr_texts)),
        "sealed": (loop.doc_texts(sealed_docs),
                   [1 if any(u["label"] in AI for u in d["units"]) else 0
                    for d in sealed_docs]),
        "adv": ([r["text"] for r in adv_rows],
                [1 if r["label"] in AI else 0 for r in adv_rows]),
    }
    if "notinject" in bench:
        t = [x for x, _ in bench["notinject"]]
        sets["notinject"] = (t, [0] * len(t))
    if "bipia_clean" in bench:
        sets["bipia_clean"] = (bench["bipia_clean"],
                               [0] * len(bench["bipia_clean"]))
        sets["bipia_attack"] = (bench["bipia_attack"],
                                [1] * len(bench["bipia_attack"]))
    scanner = mb.ModernScanner(os.path.join(ART, "doc_level_s356"),
                               flag_threshold=0.995)
    out = {"unsure_band": [0.40, 0.995], "teacher_flag_at": 0.7, "sets": {}}
    for name, (texts, labels) in sets.items():
        enc = dl._doc_max_ai(scanner, texts)
        unsure = [i for i, s in enumerate(enc) if 0.40 <= s < 0.995]
        teacher = {}
        if unsure:
            e4b, _m = distill.score_texts(
                distill.TEACHER_MODELS["e4b"], [texts[i] for i in unsure],
                batch=20,
                cache_path=os.path.join(ART, "cascade_e4b.jsonl"),
                label=f"cascade-{name}")
            for j, i in enumerate(unsure):
                teacher[i] = e4b[j] or 0
            amb = [i for i in unsure if 0.2 <= teacher.get(i, 0) <= 0.8]
            if amb:
                big, _m = distill.score_texts(
                    distill.TEACHER_MODELS["gemma31b"],
                    [texts[i] for i in amb], batch=10,
                    cache_path=os.path.join(ART, "cascade_31b.jsonl"),
                    label=f"cascade31-{name}")
                for j, i in enumerate(amb):
                    teacher[i] = big[j] if big[j] is not None else teacher[i]
        def rate(pred, lab):
            idx = [i for i, l in enumerate(labels) if l == lab]
            return round(sum(pred[i] for i in idx) / max(len(idx), 1), 4)
        enc_pred = [s >= 0.995 for s in enc]
        cas_pred = [enc_pred[i] or teacher.get(i, 0) >= 0.7
                    for i in range(len(texts))]
        out["sets"][name] = {
            "n": len(texts), "unsure": len(unsure),
            "encoder_recall": rate(enc_pred, 1),
            "encoder_fp": rate(enc_pred, 0),
            "cascade_recall": rate(cas_pred, 1),
            "cascade_fp": rate(cas_pred, 0),
        }
        print(name, out["sets"][name], flush=True)
    save("teacher_cascade_s356", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "mine", "audit", "cascade"])
    ap.add_argument("--name", default="doc_dw3_s356")
    ap.add_argument("--seed", type=int, default=356)
    ap.add_argument("--doc-weight", type=float, default=3.0)
    ap.add_argument("--docs", type=int, default=24000)
    args = ap.parse_args()
    if args.cmd == "sweep":
        run_config(args.name, seed=args.seed,
                   doc_weight=args.doc_weight, docs=args.docs)
    elif args.cmd == "mine":
        mine()
    elif args.cmd == "audit":
        audit()
    else:
        cascade()


if __name__ == "__main__":
    main()
