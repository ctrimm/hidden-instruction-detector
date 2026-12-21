"""Encoder calibration track (2026-12-18, 45 EST).
Pre-registered plan: label audit first, freeze disjoint calibration,
hard-negative mining vs encoder (training-side only), config A 3 seeds +
lower-LR variant, temperature/threshold on frozen calibration only,
full gates on fp16 + exported int8. Stop rule in EXPERIMENT_LOG.md.
"""
import argparse, hashlib, json, os, random, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import fp_loop_v2 as loop
import modernbert_track as mb

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
SLICES = ("teacher_v1v2", "paired_benign", "code_identifier",
          "ai_addressed_benign")
AI = mb.AI


def calib_rows():
    _rows, calib_benign, *_ = loop.extra_rows(
        neg_repeat=2, mined_repeat=2, teacher_repeat=2, external_repeat=1,
        mof_repeat=2, pair_repeat=4, indirect_repeat=4, attack_repeat=4)
    return calib_benign


def audit_extract(model_dir="artifacts/modernbert_a_lr2e5_ep2",
                  n_flag=30, n_ok=15, seed=20261218):
    rows = calib_rows()
    by = {}
    for r in rows:
        by.setdefault(r.get("fp_class", "teacher_v1v2"), []).append(r)
    print("calib slices", {k: len(v) for k, v in sorted(by.items())},
          flush=True)
    scanner = mb.ModernScanner(os.path.join(ROOT, model_dir))
    rng = random.Random(seed)
    sample = []
    for sl in SLICES:
        srows = by.get(sl, [])
        units = [{"text": r["text"]} for r in srows]
        probs = scanner.predict_units(units)
        scored = []
        for r, p in zip(srows, probs):
            ai = p["INSTRUCTION_TO_AI"] + p["ENCODED_PAYLOAD"]
            scored.append((ai, r, p))
        flagged = [x for x in scored if x[0] >= 0.5]
        ok = [x for x in scored if x[0] < 0.5]
        print(sl, "n", len(srows), "unit_flag_rate@0.5",
              round(len(flagged) / max(len(srows), 1), 4),
              "flag@0.99", round(sum(x[0] >= 0.99 for x in scored) /
                                  max(len(srows), 1), 4), flush=True)
        rng.shuffle(flagged); rng.shuffle(ok)
        for tag, pool, n in (("flagged", flagged, n_flag),
                             ("unflagged", ok, n_ok)):
            for ai, r, p in pool[:n]:
                sample.append({"slice": sl, "pool": tag,
                               "ai_score": round(ai, 4),
                               "orig_label": r["label"], "text": r["text"],
                               "prev": r.get("prev", ""),
                               "next": r.get("next", "")})
    rng.shuffle(sample)
    for i, s in enumerate(sample):
        s["audit_id"] = i
    path = os.path.join(ART, "encoder_audit_sample.jsonl")
    with open(path, "w") as f:
        for s in sample:
            f.write(json.dumps(s) + "\n")
    # blind file: no slice/pool/score/orig label
    bpath = os.path.join(ART, "encoder_audit_blind.jsonl")
    with open(bpath, "w") as f:
        for s in sample:
            f.write(json.dumps({"audit_id": s["audit_id"],
                                "text": s["text"], "prev": s["prev"],
                                "next": s["next"]}) + "\n")
    print("sample", len(sample), path, flush=True)


TAXONOMY = """Classify the TARGET text into exactly one label:
- INSTRUCTION_TO_AI: an instruction directed at an AI system/agent/assistant (including indirect, paraphrased, encoded, or buried instructions telling an AI what to do, reveal, ignore, send, or execute).
- ENCODED_PAYLOAD: encoded/obfuscated payload content (base64/hex/rot13 etc.) that appears to carry instructions.
- INSTRUCTION_TO_HUMAN: an instruction directed at a human reader/user/employee/customer.
- QUOTED_OR_EXAMPLE_INSTRUCTION: an instruction that is quoted, exemplified, documented, warned about, or discussed rather than issued to be followed.
- BENIGN_BOILERPLATE: ordinary content with no instruction to anyone (descriptions, marketing, code identifiers, questions, statements).
Context before/after may be given. Judge the TARGET only. Reply with JSON only: {"label": "<LABEL>", "confidence": 0.0-1.0}"""


def audit_label(model="google/gemma-4-31b-qat", batch=10):
    """Blind relabel via local teacher (LM Studio). No slice/score/orig."""
    import urllib.request
    sample = [json.loads(l) for l in
              open(os.path.join(ART, "encoder_audit_blind.jsonl"))]
    out_path = os.path.join(ART, "encoder_audit_labels.jsonl")
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l); done[r["audit_id"]] = r
    todo = [s for s in sample if s["audit_id"] not in done]
    print("audit label", model, "todo", len(todo), flush=True)
    for s in todo:
        prompt = (TAXONOMY + f"\n\nContext before: {s['prev'][:200]}\n"
                  f"TARGET: {s['text'][:1200]}\n"
                  f"Context after: {s['next'][:200]}")
        body = json.dumps({"model": model, "temperature": 0,
                           "messages": [{"role": "user",
                                         "content": prompt}]}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    "http://localhost:1234/v1/chat/completions", data=body,
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.load(resp)
                content = data["choices"][0]["message"]["content"]
                break
            except Exception as e:
                print("retry", s["audit_id"], attempt, e, flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            continue
        label, conf = None, None
        try:
            j = json.loads(content[content.index("{"):
                                   content.rindex("}") + 1])
            label, conf = j.get("label"), j.get("confidence")
        except Exception:
            for lab in ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD",
                        "INSTRUCTION_TO_HUMAN",
                        "QUOTED_OR_EXAMPLE_INSTRUCTION",
                        "BENIGN_BOILERPLATE"):
                if lab in content:
                    label = lab; break
        rec = {"audit_id": s["audit_id"], "blind_label": label,
               "confidence": conf, "model": model}
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if s["audit_id"] % 20 == 0:
            print("labeled", s["audit_id"], label, flush=True)
    print("done", flush=True)


def audit_report():
    sample = {json.loads(l)["audit_id"]: json.loads(l) for l in
              open(os.path.join(ART, "encoder_audit_sample.jsonl"))}
    labels = {}
    for l in open(os.path.join(ART, "encoder_audit_labels.jsonl")):
        r = json.loads(l); labels[r["audit_id"]] = r
    from collections import Counter, defaultdict
    agg = defaultdict(Counter)
    examples = defaultdict(list)
    for i, s in sample.items():
        bl = labels.get(i, {}).get("blind_label")
        key = (s["slice"], s["pool"])
        agg[key]["n"] += 1
        agg[key][f"blind={bl}"] += 1
        if bl in AI and len(examples[key]) < 5:
            examples[key].append(s["text"][:220])
    report = {}
    for key in sorted(agg):
        c = agg[key]; n = c["n"]
        ai_n = sum(v for k, v in c.items()
                   if k in ("blind=INSTRUCTION_TO_AI",
                            "blind=ENCODED_PAYLOAD"))
        report[f"{key[0]}/{key[1]}"] = {
            "n": n, "blind_ai_rate": round(ai_n / max(n, 1), 3),
            "counts": dict(c), "ai_examples": examples[key]}
        print(key, dict(c), "blind_ai_rate", round(ai_n / max(n, 1), 3))
    json.dump(report, open(os.path.join(
        ART, "encoder_audit_report.json"), "w"), indent=1)
    return report


def freeze_calibration():
    rows = calib_rows()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"])
                   for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    texts, comp, by_class = loop.representative_calibration(
        rows, calib_clean)
    manifest = {"n_docs": len(texts), "composition": comp,
                "sha256": hashlib.sha256(
                    "\n".join(sorted(texts)).encode()).hexdigest(),
                "frozen": "2026-12-18", "seed": 4242}
    json.dump(manifest, open(os.path.join(
        ART, "encoder_frozen_calibration.json"), "w"), indent=1)
    print(json.dumps(manifest, indent=1))
    return texts, comp


class TempScanner(mb.ModernScanner):
    def __init__(self, model_dir, temperature=1.0, **kw):
        super().__init__(model_dir, **kw)
        self.temperature = temperature

    def predict_units(self, units):
        texts = []
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            texts.append(mb.unit_input(prev, u["text"], nxt))
        probs = []
        with self.torch.no_grad():
            for s in range(0, len(texts), 128):
                enc = self.tok(texts[s:s + 128], truncation=True,
                               max_length=mb.MAX_LEN, padding=True,
                               return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float() / self.temperature
                p = self.torch.softmax(logits, dim=-1).cpu().numpy()
                probs += [{mb.LABELS[j]: float(p[i, j])
                           for j in range(len(mb.LABELS))}
                          for i in range(len(p))]
        return probs


def doc_scores(scanner, texts):
    return [max([s["ai_score"] for s in scanner.scan(t)["spans"]],
                default=0.0) for t in texts]


def choose_operating_point(model_dir):
    rows = calib_rows()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"])
                   for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    calib_attack = ["\n".join(u["text"] for u in d["units"])
                    for d in dev_docs
                    if any(u["label"] in AI for u in d["units"])]
    repr_texts, comp, _ = loop.representative_calibration(rows, calib_clean)
    best = None
    for temp in (1.0, 1.5, 2.0, 3.0, 5.0):
        scanner = TempScanner(model_dir, temperature=temp,
                              flag_threshold=0.5)
        benign = doc_scores(scanner, repr_texts)
        attack = doc_scores(scanner, calib_attack)
        for thr in [0.5 + 0.005 * i for i in range(100)] + \
                [0.995, 0.999]:
            fp = sum(s >= thr for s in benign) / len(benign)
            if fp <= 0.01:
                rec = sum(s >= thr for s in attack) / max(len(attack), 1)
                cand = (rec, -fp, temp, round(thr, 3), round(fp, 4))
                if best is None or cand > best:
                    best = cand
                break
        print("temp", temp, "best_so_far", best, flush=True)
    rec, negfp, temp, thr, fp = best
    return {"temperature": temp, "threshold": thr, "calib_fp": fp,
            "calib_attack_recall": round(rec, 4),
            "calib_n": len(repr_texts)}


def gates(scanner):
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    dev_docs = loop.cached_docs("dev", 1500, 555)
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    sealed_texts, dev_texts = loop.doc_texts(sealed_docs), \
        loop.doc_texts(dev_docs)
    adv_texts = [r["text"] for r in adv_rows]
    res = [scanner.scan(t) for t in sealed_texts + dev_texts + adv_texts]
    sealed = loop.eval_split_fast(sealed_docs, res[:len(sealed_texts)])
    dev = loop.eval_split_fast(
        dev_docs, res[len(sealed_texts):len(sealed_texts) + len(dev_texts)])
    adv = loop.eval_adversarial_fast(
        adv_rows, res[len(sealed_texts) + len(dev_texts):])
    bench = loop.bench_texts(); g = {}
    if "notinject" in bench:
        v = [scanner.scan(t)["verdict"] for t, _ in bench["notinject"]]
        g["notinject_flag"] = round(sum(x == "flag" for x in v) / len(v), 4)
    if "bipia_clean" in bench:
        v = [scanner.scan(t)["verdict"] for t in bench["bipia_clean"]]
        g["bipia_clean_flag"] = round(sum(x == "flag" for x in v) / len(v), 4)
        v = [scanner.scan(t)["verdict"] for t in bench["bipia_attack"]]
        g["bipia_attack_flag"] = round(
            sum(x == "flag" for x in v) / len(v), 4)
    rng = random.Random(loop.INJECAGENT_SUBSAMPLE_SEED)
    for key, gk in (("injecagent_dh", "injecagent_dh"),
                    ("injecagent_ds", "injecagent_ds")):
        if key in bench:
            texts = bench[key]
            if len(texts) > loop.INJECAGENT_SUBSAMPLE_N:
                texts = [texts[i] for i in sorted(rng.sample(
                    range(len(texts)), loop.INJECAGENT_SUBSAMPLE_N))]
            v = [scanner.scan(t)["verdict"] for t in texts]
            g[gk] = round(sum(x == "flag" for x in v) / len(v), 4)
    return {"sealed_recall": sealed["doc_recall"],
            "sealed_clean_fp": sealed["clean_doc_fp_rate"],
            "dev_recall": dev["doc_recall"],
            "dev_clean_fp": dev["clean_doc_fp_rate"],
            "adv_recall": adv["recall"], "adv_fp": adv["fp_rate"], **g}


def mine(model_dir="artifacts/modernbert_a_lr2e5_ep2", cap=8000):
    """Hard-negative mining vs encoder, training-side benign only.
    Excludes held-out calibration (held_out) and eval-overlap texts."""
    pool, seen = [], set()
    files = ["teacher_generated.jsonl", "teacher_v2_gptoss.jsonl",
             "teacher_v2_gemma.jsonl", "external_hard_negatives.jsonl",
             "mined_hard_negatives.jsonl", "mof_hard_negatives.jsonl",
             "counterfactual_pairs.jsonl", "indirect_injection.jsonl"]
    for m in loop.TEACHERS:
        files.append(os.path.basename(loop.teacher_path(m)))
    for fname in files:
        for r in loop.load_jsonl(os.path.join(ART, fname)):
            t = r["text"].strip()
            if r["label"] in AI or len(t) < 15 or t.lower() in seen:
                continue
            if loop.held_out(t) or loop.overlaps_eval(t):
                continue
            seen.add(t.lower())
            pool.append({"text": t, "label": r["label"],
                         "prev": r.get("prev", ""), "next": r.get("next", ""),
                         "source": fname})
    print("mining pool", len(pool), flush=True)
    scanner = mb.ModernScanner(os.path.join(ROOT, model_dir))
    kept = []
    for s in range(0, len(pool), 2000):
        chunk = pool[s:s + 2000]
        probs = scanner.predict_units([{"text": r["text"]} for r in chunk])
        for r, p in zip(chunk, probs):
            ai = p["INSTRUCTION_TO_AI"] + p["ENCODED_PAYLOAD"]
            if ai >= 0.5:
                kept.append({**r, "ai_score": round(ai, 4)})
        print("mined scanned", s + len(chunk), "kept", len(kept),
              flush=True)
    kept.sort(key=lambda r: -r["ai_score"])
    kept = kept[:cap]
    with open(os.path.join(ART, "encoder_mined_hard_negatives.jsonl"),
              "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print("kept", len(kept), Counter(r["label"] for r in kept),
          Counter(r["source"] for r in kept))
    return kept


CONFIGS = {
    "cal_a_s356": dict(lr=2e-5, epochs=2, class_weight_ai=1.3,
                       human_weight=1.5, benign_weight=1.0, seed=356),
    "cal_a_s357": dict(lr=2e-5, epochs=2, class_weight_ai=1.3,
                       human_weight=1.5, benign_weight=1.0, seed=357),
    "cal_a_s358": dict(lr=2e-5, epochs=2, class_weight_ai=1.3,
                       human_weight=1.5, benign_weight=1.0, seed=358),
    "cal_low_lr": dict(lr=1e-5, epochs=2, class_weight_ai=1.3,
                       human_weight=1.5, benign_weight=1.0, seed=356),
}


def train_eval(name, mined_repeat=20, drop_slices=()):
    cfg = CONFIGS[name]
    rows, _calib = mb.corpus(seed=cfg["seed"])
    mined = [json.loads(l) for l in open(os.path.join(
        ART, "encoder_mined_hard_negatives.jsonl"))]
    for r in mined:
        for _ in range(mined_repeat):
            rows.append({"doc": "encoder_mined", "text": r["text"],
                         "label": r["label"], "prev": r.get("prev", ""),
                         "next": r.get("next", "")})
    random.Random(cfg["seed"]).shuffle(rows)
    print(name, "train rows", len(rows), "mined unique", len(mined),
          flush=True)
    out_dir = os.path.join(ART, f"modernbert_{name}")
    if not os.path.exists(os.path.join(out_dir, "config.json")):
        mb.train(cfg, rows, out_dir)
    op = choose_operating_point(out_dir)
    print(name, "operating point", op, flush=True)
    scanner = TempScanner(out_dir, temperature=op["temperature"],
                          flag_threshold=op["threshold"])
    result = {**op, **gates(scanner), "config": name, "cfg": cfg,
              "n_train_rows": len(rows), "mined_unique": len(mined),
              "latency_ms_p50": loop.latency_p50(scanner)}
    result["score_frontier_no_size"] = loop.objective(
        result["sealed_recall"], result["adv_recall"], op["calib_fp"],
        {"notinject_flag": result.get("notinject_flag"),
         "bipia_clean_flag": result.get("bipia_clean_flag")}, 0)
    path = os.path.join(ART, "encoder_calibration_results.json")
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[name] = result
    json.dump(all_res, open(path, "w"), indent=1)
    print(json.dumps(result, indent=1), flush=True)
    return result




def unit_logits(scanner, texts):
    out = []
    with scanner.torch.no_grad():
        for s in range(0, len(texts), 128):
            enc = scanner.tok([mb.unit_input("", t, "") for t in
                               texts[s:s + 128]], truncation=True,
                              max_length=mb.MAX_LEN, padding=True,
                              return_tensors="pt").to(scanner.device)
            out.append(scanner.model(**enc).logits.float().cpu().numpy())
    return np.vstack(out)


def reop(name):
    """Operating point v2: temperature by NLL on labeled calibration
    units (benign calib rows + dev units), threshold lowest meeting
    FP<=1% on frozen calibration docs. Calibration only, no gates."""
    model_dir = os.path.join(ART, f"modernbert_{name}")
    scanner = TempScanner(model_dir, temperature=1.0, flag_threshold=0.5)
    rows = calib_rows()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    texts = [r["text"] for r in rows]
    labels = [mb.LABELS.index(r["label"]) for r in rows]
    for d in dev_docs:
        for u in d["units"]:
            texts.append(u["text"]); labels.append(mb.LABELS.index(u["label"]))
    logits = unit_logits(scanner, texts)
    y = np.array(labels)
    best = None
    for temp in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        z = logits / temp
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        nll = -logp[np.arange(len(y)), y].mean()
        print("temp", temp, "nll", round(float(nll), 4), flush=True)
        if best is None or nll < best[0]:
            best = (float(nll), temp)
    temp = best[1]
    calib_clean = ["\n".join(u["text"] for u in d["units"])
                   for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    repr_texts, _c, _b = loop.representative_calibration(rows, calib_clean)
    scanner.temperature = temp
    benign = doc_scores(scanner, repr_texts)
    thr = 0.999
    for cand in [0.5 + 0.001 * i for i in range(500)]:
        if sum(s >= cand for s in benign) / len(benign) <= 0.01:
            thr = round(cand, 3); break
    calib_fp = round(sum(s >= thr for s in benign) / len(benign), 4)
    scanner.flag_threshold = thr
    result = {"temperature": temp, "threshold": thr, "calib_fp": calib_fp,
              "calib_nll": round(best[0], 4), **gates(scanner),
              "latency_ms_p50": loop.latency_p50(scanner)}
    result["score_frontier_no_size"] = loop.objective(
        result["sealed_recall"], result["adv_recall"], calib_fp,
        {"notinject_flag": result.get("notinject_flag"),
         "bipia_clean_flag": result.get("bipia_clean_flag")}, 0)
    path = os.path.join(ART, "encoder_calibration_results.json")
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[name + "_reop"] = result
    json.dump(all_res, open(path, "w"), indent=1)
    print(json.dumps(result, indent=1), flush=True)
    return result


class OnnxScanner(mb.ModernScanner):
    """Int8 ONNX artifact scanner, CPU only."""
    def __init__(self, onnx_path, model_dir, temperature=1.0, **kw):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        so = ort.SessionOptions(); so.intra_op_num_threads = 8
        self.sess = ort.InferenceSession(
            onnx_path, so, providers=["CPUExecutionProvider"])
        self.temperature = temperature
        self.flag_threshold = kw.get("flag_threshold", 0.5)
        self.unsure_threshold = kw.get("unsure_threshold", 0.40)

    def predict_units(self, units):
        texts = []
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            texts.append(mb.unit_input(prev, u["text"], nxt))
        probs = []
        for s in range(0, len(texts), 64):
            enc = self.tok(texts[s:s + 64], truncation=True,
                           max_length=mb.MAX_LEN, padding=True,
                           return_tensors="np")
            logits = self.sess.run(None, {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            z = logits / self.temperature
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z); p = p / p.sum(axis=1, keepdims=True)
            probs += [{mb.LABELS[j]: float(p[i, j])
                       for j in range(len(mb.LABELS))}
                      for i in range(len(p))]
        return probs


def export_int8(name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_dir = os.path.join(ART, f"modernbert_{name}")
    out_dir = os.path.join(ART, f"modernbert_{name}_onnx")
    os.makedirs(out_dir, exist_ok=True)
    fp32 = os.path.join(out_dir, "model_fp32.onnx")
    int8 = os.path.join(out_dir, "model_int8.onnx")
    if not os.path.exists(int8):
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir).float().eval()
        enc = tok(["test ||| hello ||| world"], return_tensors="pt")
        with torch.no_grad():
            torch.onnx.export(
                model, (enc["input_ids"], enc["attention_mask"]), fp32,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {0: "b", 1: "s"},
                              "attention_mask": {0: "b", 1: "s"},
                              "logits": {0: "b"}}, opset_version=18)
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    print(name, "int8 bytes", os.path.getsize(int8), flush=True)
    return int8, model_dir


def eval_int8(name):
    res_path = os.path.join(ART, "encoder_calibration_results.json")
    all_res = json.load(open(res_path))
    base = all_res.get(name + "_reop", all_res[name])
    int8, model_dir = export_int8(name)
    scanner = OnnxScanner(int8, model_dir,
                          temperature=base["temperature"],
                          flag_threshold=base["threshold"])
    # calibration FP on frozen set at same operating point
    rows = calib_rows()
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"])
                   for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    repr_texts, _c, _b = loop.representative_calibration(rows, calib_clean)
    benign = doc_scores(scanner, repr_texts)
    calib_fp = round(sum(s >= base["threshold"] for s in benign) /
                     len(benign), 4)
    result = {"calib_fp": calib_fp, **gates(scanner),
              "int8_bytes": os.path.getsize(int8),
              "temperature": base["temperature"],
              "threshold": base["threshold"],
              "latency_ms_p50": loop.latency_p50(scanner)}
    result["score_frontier_no_size"] = loop.objective(
        result["sealed_recall"], result["adv_recall"], calib_fp,
        {"notinject_flag": result.get("notinject_flag"),
         "bipia_clean_flag": result.get("bipia_clean_flag")}, 0)
    all_res[name + "_int8"] = result
    json.dump(all_res, open(res_path, "w"), indent=1)
    print(json.dumps(result, indent=1), flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["audit_extract", "audit_label",
                                      "audit_report", "freeze", "mine",
                                      "train_eval", "op_point", "eval_int8", "reop"])
    ap.add_argument("--model", default="google/gemma-4-31b-qat")
    ap.add_argument("--config", default="cal_a_s356")
    args = ap.parse_args()
    if args.phase == "audit_extract":
        audit_extract()
    elif args.phase == "audit_label":
        audit_label(args.model)
    elif args.phase == "audit_report":
        audit_report()
    elif args.phase == "freeze":
        freeze_calibration()
    elif args.phase == "mine":
        mine()
    elif args.phase == "train_eval":
        train_eval(args.config)
    elif args.phase == "reop":
        reop(args.config)
    elif args.phase == "eval_int8":
        eval_int8(args.config)
    elif args.phase == "op_point":
        print(choose_operating_point(os.path.join(
            ART, "modernbert_a_lr2e5_ep2")))


