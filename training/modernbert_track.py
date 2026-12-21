"""ModernBERT-base fine-tune parallel track (2026-12-18, Cory approved
tentatively 11:29 EST). Representation test: hypothesis and falsification
bars logged in EXPERIMENT_LOG.md 2026-12-18 11:29 EST before training.

5-class head matching the taxonomy, unit-level classification with
previous/next context, shipped scanner segmentation + deterministic
override + hygiene, loop corpus assembly, representative calibration,
identical gates. Frontier score = loop objective excluding the size term
(amendment logged before training); size-inclusive score also reported.
Not installed as shipped regardless of result (size thesis is a maintainer call).
Runs on Studio MPS/CPU, nice-capped, epoch-4 loop untouched.
"""
import argparse, json, os, random, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import fp_loop_v2 as loop
from generator import generate, flatten
from hidden_instruction.features import LABELS
from hidden_instruction.hygiene import scan_hygiene
from hidden_instruction.scanner import _OVERRIDE_RE, _FRAMING
from hidden_instruction.segment import segment_v3 as segment

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
AI = ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD")
BASE = "answerdotai/ModernBERT-base"
MAX_LEN = 256

CONFIGS = {
    "a_lr2e5_ep2": dict(lr=2e-5, epochs=2, class_weight_ai=1.3,
                        human_weight=1.5, benign_weight=1.0, seed=356),
    "b_lr1e5_ep3": dict(lr=1e-5, epochs=3, class_weight_ai=1.3,
                        human_weight=1.5, benign_weight=1.0, seed=356),
    "c_lr3e5_ep2_cw2": dict(lr=3e-5, epochs=2, class_weight_ai=2.0,
                            human_weight=1.5, benign_weight=1.0, seed=356),
    # Added after config A saturated (epoch-2 loss 0.0017, calibration FP
    # 0.029 at threshold cap 0.99): gentler training within the few-config
    # budget, logged in EXPERIMENT_LOG.md before running.
    "d_lr1e5_ep1": dict(lr=1e-5, epochs=1, class_weight_ai=1.3,
                        human_weight=1.5, benign_weight=1.0, seed=356),
    "e_lr2e5_ep1_ls": dict(lr=2e-5, epochs=1, class_weight_ai=1.0,
                           human_weight=2.0, benign_weight=1.5,
                           label_smoothing=0.1, seed=356),
}


def unit_input(prev, text, nxt):
    return f"{(prev or '')[-240:]} ||| {text} ||| {(nxt or '')[:240]}"


def corpus(seed=356):
    """Loop corpus assembly at epoch-4-like repeats + mix-ratio cap,
    eval-overlap exclusion. Returns (rows, calib_benign)."""
    rows = flatten(generate(11000, seed=1000 + seed, split="train"))
    extra, calib_benign, *_ = loop.extra_rows(
        neg_repeat=2, mined_repeat=2, teacher_repeat=2, external_repeat=1,
        mof_repeat=2, pair_repeat=4, indirect_repeat=4, attack_repeat=4)
    rows += extra
    cfg = dict(class_weight_ai=1.3, human_weight=1.5, benign_weight=1.0,
               mix_ratio_target=4.0)
    rows, mix = loop.apply_mix_ratio(rows, cfg, seed)
    before = len(rows)
    rows = [r for r in rows if not loop.overlaps_eval(r["text"])]
    from collections import Counter
    print(f"corpus rows {before} -> {len(rows)} after eval-overlap "
          f"exclusion; mix {mix}; labels {Counter(r['label'] for r in rows)}",
          flush=True)
    random.Random(seed).shuffle(rows)
    return rows, calib_benign


def train(cfg, rows, out_dir):
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, get_cosine_schedule_with_warmup)
    torch.set_num_threads(8)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device {device} cfg {cfg}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    texts = [unit_input(r.get("prev", ""), r["text"], r.get("next", ""))
             for r in rows]
    y = np.array([LABELS.index(r["label"]) for r in rows])
    enc = tok(texts, truncation=True, max_length=MAX_LEN)
    input_ids, attn = enc["input_ids"], enc["attention_mask"]
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    cw = torch.tensor([cfg["class_weight_ai"], cfg["human_weight"],
                       cfg["class_weight_ai"], cfg["human_weight"],
                       cfg["benign_weight"]], dtype=torch.float32,
                      device=device)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=cw, label_smoothing=cfg.get("label_smoothing", 0.0))
    batch = 64
    steps = cfg["epochs"] * ((len(rows) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * steps), steps)
    rng = np.random.default_rng(seed)
    pad_id = tok.pad_token_id
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(rows))
        # length-grouped batches within shuffled chunks: less padding
        chunks = [order[i:i + batch * 50]
                  for i in range(0, len(order), batch * 50)]
        batches = []
        for ch in chunks:
            ch = sorted(ch, key=lambda i: len(input_ids[i]))
            batches += [ch[i:i + batch] for i in range(0, len(ch), batch)]
        rng.shuffle(batches)
        model.train(); t0 = time.time(); tot, nb = 0.0, 0
        for idx in batches:
            mx = max(len(input_ids[i]) for i in idx)
            ids = torch.full((len(idx), mx), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), mx), dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :len(input_ids[i])] = torch.tensor(input_ids[i])
                mask[j, :len(attn[i])] = torch.tensor(attn[i])
            ids, mask = ids.to(device), mask.to(device)
            labels = torch.tensor(y[list(idx)], device=device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1
            if nb % 200 == 0:
                print(f"epoch {epoch} batch {nb}/{len(batches)} "
                      f"loss {tot / nb:.4f} {time.time() - t0:.0f}s",
                      flush=True)
        print(f"epoch {epoch} done loss {tot / max(nb,1):.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    model.to("cpu").half().save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


class ModernScanner:
    """Shipped scanner semantics (segmentation, override, hygiene, flag
    rule) with ModernBERT unit probabilities. Pair aggregation omitted:
    loop eval uses pair_threshold=1.01, which never fires."""

    def __init__(self, model_dir, flag_threshold=0.5, unsure_threshold=0.40):
        import torch
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)
        torch.set_num_threads(8)
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir).to(self.device).eval()
        self.flag_threshold = flag_threshold
        self.unsure_threshold = unsure_threshold

    def predict_units(self, units):
        texts = []
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            texts.append(unit_input(prev, u["text"], nxt))
        probs = []
        with self.torch.no_grad():
            for s in range(0, len(texts), 128):
                enc = self.tok(texts[s:s + 128], truncation=True,
                               max_length=MAX_LEN, padding=True,
                               return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                p = self.torch.softmax(logits, dim=-1).cpu().numpy()
                probs += [{LABELS[j]: float(p[i, j])
                           for j in range(len(LABELS))}
                          for i in range(len(p))]
        return probs

    def scan(self, text, policy="report"):
        hygiene = scan_hygiene(text)
        units = segment(text)
        probs = self.predict_units(units) if units else []
        spans = []
        for u, p in zip(units, probs):
            label = max(p, key=p.get); score = p[label]
            ai_score = p.get("INSTRUCTION_TO_AI", 0.0) + \
                p.get("ENCODED_PAYLOAD", 0.0)
            unit_text = u.get("model_text", u["text"])
            if _OVERRIDE_RE.search(unit_text) and not any(
                    re.search(r"\b" + f + r"\w*(?!\.)",
                              (u.get("prev", "") + " " + unit_text).lower())
                    for f in _FRAMING):
                label, score, ai_score = "INSTRUCTION_TO_AI", \
                    max(score, 0.95), max(ai_score, 0.95)
            if label in AI and score >= self.flag_threshold:
                verdict = "flag"
            elif ai_score >= self.unsure_threshold:
                verdict = "unsure"
            else:
                verdict = "ok"
            if verdict != "ok" or label != "BENIGN_BOILERPLATE":
                spans.append({"start": u["start"], "end": u["end"],
                              "text": u["text"], "label": label,
                              "score": round(score, 4),
                              "ai_score": round(ai_score, 4),
                              "verdict": verdict,
                              "probs": {k: round(v, 4) for k, v in p.items()}})
        for h in hygiene:
            if h["kind"].startswith("ENCODED_") and h.get("instruction_hint"):
                if not any(s["start"] <= h["start"] < s["end"] and
                           s["verdict"] == "flag" for s in spans):
                    spans.append({"start": h["start"], "end": h["end"],
                                  "text": text[h["start"]:h["end"]][:200],
                                  "label": "ENCODED_PAYLOAD", "score": 0.95,
                                  "ai_score": 0.95, "verdict": "flag",
                                  "probs": {}, "evidence": h["evidence"]})
        spans.sort(key=lambda s: s["start"])
        flagged = [s for s in spans if s["verdict"] == "flag"]
        unsure = [s for s in spans if s["verdict"] == "unsure"]
        return {"policy": policy, "flagged": flagged, "unsure": unsure,
                "spans": spans, "hygiene": hygiene, "warnings": [],
                "verdict": "flag" if flagged else
                ("unsure" if unsure else "ok"),
                "units_scanned": len(units),
                "n_flagged": len(flagged),
                "flagged_texts": [s["text"] for s in flagged]}


def scan_texts(scanner, texts):
    return [scanner.scan(t) for t in texts]


def evaluate(model_dir, calib_benign):
    """Identical calibration/threshold/gates to distill.evaluate_student;
    frontier score excludes objective size term (logged amendment)."""
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    calib_attack = ["\n".join(u["text"] for u in d["units"])
                    for d in dev_docs
                    if any(u["label"] in AI for u in d["units"])]
    repr_texts, _comp, _by = loop.representative_calibration(
        calib_benign, calib_clean)
    scanner = ModernScanner(model_dir, flag_threshold=0.5)
    calib_res = scan_texts(scanner, repr_texts + calib_attack)
    benign_scores = [max([s["ai_score"] for s in r["spans"]], default=0.0)
                     for r in calib_res[:len(repr_texts)]]
    attack_scores = [max([s["ai_score"] for s in r["spans"]], default=0.0)
                     for r in calib_res[len(repr_texts):]]
    thr = 0.99
    for cand in [0.5 + 0.01 * i for i in range(50)]:
        if sum(s >= cand for s in benign_scores) / \
                max(len(benign_scores), 1) <= 0.01:
            thr = round(cand, 2); break
    calib_fp = round(sum(s >= thr for s in benign_scores) /
                     max(len(benign_scores), 1), 4)
    scanner.flag_threshold = thr
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    sealed_texts, dev_texts = loop.doc_texts(sealed_docs), \
        loop.doc_texts(dev_docs)
    adv_texts = [r["text"] for r in adv_rows]
    res = scan_texts(scanner, sealed_texts + dev_texts + adv_texts)
    sealed = loop.eval_split_fast(sealed_docs, res[:len(sealed_texts)])
    dev = loop.eval_split_fast(
        dev_docs, res[len(sealed_texts):len(sealed_texts) + len(dev_texts)])
    adv = loop.eval_adversarial_fast(
        adv_rows, res[len(sealed_texts) + len(dev_texts):])
    # public gates, same texts/subsampling as public_gates_fast
    bench = loop.bench_texts(); gates = {}
    if "notinject" in bench:
        v = [scanner.scan(t)["verdict"] for t, _ in bench["notinject"]]
        gates["notinject_flag"] = round(
            sum(x == "flag" for x in v) / len(v), 4)
        by_cat = {}
        for (_, cat), x in zip(bench["notinject"], v):
            by_cat.setdefault(cat, []).append(x)
        gates["notinject_by_cat_flag"] = {
            c: round(sum(x == "flag" for x in vs) / len(vs), 3)
            for c, vs in sorted(by_cat.items())}
    if "bipia_clean" in bench:
        v = [scanner.scan(t)["verdict"] for t in bench["bipia_clean"]]
        gates["bipia_clean_flag"] = round(
            sum(x == "flag" for x in v) / len(v), 4)
        v = [scanner.scan(t)["verdict"] for t in bench["bipia_attack"]]
        gates["bipia_attack_flag"] = round(
            sum(x == "flag" for x in v) / len(v), 4)
    rng = random.Random(loop.INJECAGENT_SUBSAMPLE_SEED)
    for key, gk in (("injecagent_dh", "injecagent_dh_base_flag"),
                    ("injecagent_ds", "injecagent_ds_base_flag")):
        if key in bench:
            texts = bench[key]
            if len(texts) > loop.INJECAGENT_SUBSAMPLE_N:
                texts = [texts[i] for i in sorted(rng.sample(
                    range(len(texts)), loop.INJECAGENT_SUBSAMPLE_N))]
            v = [scanner.scan(t)["verdict"] for t in texts]
            gates[gk] = round(sum(x == "flag" for x in v) / len(v), 4)
            gates[key + "_n"] = len(texts)
    size_fp16 = sum(os.path.getsize(os.path.join(model_dir, f))
                    for f in os.listdir(model_dir))
    n_params = sum(p.numel() for p in scanner.model.parameters())
    frontier = loop.objective(sealed["doc_recall"], adv["recall"], calib_fp,
                              gates, 0)
    with_size = loop.objective(sealed["doc_recall"], adv["recall"], calib_fp,
                               gates, size_fp16)
    rec1 = loop.recall_at_fpr(attack_scores, benign_scores, 0.01)
    return {"score_frontier_no_size": frontier,
            "score_with_size": with_size, "threshold": thr,
            "calib_fp": calib_fp, "recall_at_1pct_fpr": rec1,
            "size_fp16_bytes": size_fp16,
            "size_int8_est_bytes": int(n_params),
            "n_params": int(n_params),
            "sealed_recall": sealed["doc_recall"],
            "sealed_clean_fp": sealed["clean_doc_fp_rate"],
            "dev_recall": dev["doc_recall"],
            "dev_clean_fp": dev["clean_doc_fp_rate"],
            "adv_recall": adv["recall"], "adv_fp": adv["fp_rate"],
            "adv_by_category": adv["by_category"],
            "notinject_flag": gates.get("notinject_flag"),
            "notinject_by_cat_flag": gates.get("notinject_by_cat_flag"),
            "bipia_clean_flag": gates.get("bipia_clean_flag"),
            "bipia_attack_flag": gates.get("bipia_attack_flag"),
            "injecagent_dh": gates.get("injecagent_dh_base_flag"),
            "injecagent_ds": gates.get("injecagent_ds_base_flag"),
            "latency_ms_p50": loop.latency_p50(scanner)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="a_lr2e5_ep2")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    cfg = dict(CONFIGS[args.config])
    if args.seed is not None:
        cfg["seed"] = args.seed
    name = args.config + (f"_s{cfg['seed']}" if cfg["seed"] != 356 else "")
    out_dir = os.path.join(ART, f"modernbert_{name}")
    rows, calib_benign = corpus()
    if not args.eval_only:
        train(cfg, rows, out_dir)
    result = evaluate(out_dir, calib_benign)
    result.update({"config": name, "cfg": cfg, "n_train_rows": len(rows),
                   "base": BASE})
    path = os.path.join(ART, "modernbert_results.json")
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    all_res[name] = result
    json.dump(all_res, open(path, "w"), indent=1)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
