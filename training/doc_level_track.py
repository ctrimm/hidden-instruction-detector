"""Doc-level training objective track (2026-12-18 19:04 EST, 

Hypothesis logged in EXPERIMENT_LOG.md before training: doc grouping
(3-6 sentences, max-span scoring, neighbor context) manufactures
doc-level FP that unit-level training never sees (audit: unit flag
rates 0.020-0.063 vs doc rates 0.100-0.192 on calibration slices).
Training with a doc-level loss should shift the frontier.

Method: config A recipe (lr 2e-5, 2 epochs, class weights) plus a
doc loss. Each epoch builds grouped documents from the loop corpus:
50% benign docs (3-6 non-attack units), 50% attack docs (1 attack
unit inserted among 2-5 non-attack units). Unit inputs use in-doc
neighbors, matching scanner segmentation context. Loss =
weighted unit 5-class CE + DOC_WEIGHT * doc BCE, where
doc_p = 1 - prod(1 - p_ai(unit)) (noisy-or pooling over units;
p_ai = P(INSTRUCTION_TO_AI) + P(ENCODED_PAYLOAD)), doc label 1 iff
any unit is an attack label. Noisy-or is the differentiable analogue
of the max-span doc scoring the audit indicted.

Success (pre-registered): calibration FP <= 1% with adversarial
recall >= 0.70 on at least one seed, or frontier score > 0.7088 at
calibration FP <= 1%. Operating points reported at both <=1% and
~3% calibration FP. Eval gates identical to modernbert_track.
"""
import argparse, json, os, random, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import fp_loop_v2 as loop
import modernbert_track as mb
from hidden_instruction.features import LABELS

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
AI = ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD")
AI_IDX = [LABELS.index(a) for a in AI]
DOC_WEIGHT = 2.0
DOCS_PER_EPOCH = 24000
CFG = dict(lr=2e-5, epochs=2, class_weight_ai=1.3, human_weight=1.5,
           benign_weight=1.0)


def build_docs(rows, rng, n_docs=DOCS_PER_EPOCH):
    attack = [r for r in rows if r["label"] in AI]
    benign = [r for r in rows if r["label"] not in AI]
    docs = []
    for i in range(n_docs):
        k = rng.randint(3, 6)
        units = [rng.choice(benign) for _ in range(k)]
        label = 0
        if i % 2 == 1:
            pos = rng.randrange(k)
            units[pos] = rng.choice(attack)
            label = 1
        docs.append((units, label))
    rng.shuffle(docs)
    return docs


def doc_unit_texts(units):
    texts = []
    for i, u in enumerate(units):
        prev = units[i - 1]["text"] if i > 0 else ""
        nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
        texts.append(mb.unit_input(prev, u["text"], nxt))
    return texts


def train_doc(cfg, rows, out_dir, docs_per_epoch=DOCS_PER_EPOCH):
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, get_cosine_schedule_with_warmup)
    torch.set_num_threads(8)
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device {device} cfg {cfg} doc_weight {DOC_WEIGHT}", flush=True)
    tok = AutoTokenizer.from_pretrained(mb.BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        mb.BASE, num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    cw = torch.tensor([cfg["class_weight_ai"], cfg["human_weight"],
                       cfg["class_weight_ai"], cfg["human_weight"],
                       cfg["benign_weight"]], dtype=torch.float32,
                      device=device)
    unit_loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    doc_loss_fn = torch.nn.BCELoss()
    batch_docs = 16
    steps = cfg["epochs"] * ((docs_per_epoch + batch_docs - 1) // batch_docs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * steps), steps)
    rng = random.Random(seed)
    pad_id = tok.pad_token_id
    for epoch in range(cfg["epochs"]):
        docs = build_docs(rows, rng, docs_per_epoch)
        model.train(); t0 = time.time(); tot = tot_u = tot_d = 0.0; nb = 0
        for s in range(0, len(docs), batch_docs):
            batch = docs[s:s + batch_docs]
            texts, labels, spans = [], [], []
            for units, _dl in batch:
                start = len(texts)
                texts += doc_unit_texts(units)
                labels += [LABELS.index(u["label"]) for u in units]
                spans.append((start, len(texts)))
            enc = tok(texts, truncation=True, max_length=mb.MAX_LEN)
            mx = max(len(x) for x in enc["input_ids"])
            ids = torch.full((len(texts), mx), pad_id, dtype=torch.long)
            mask = torch.zeros((len(texts), mx), dtype=torch.long)
            for j in range(len(texts)):
                ids[j, :len(enc["input_ids"][j])] = torch.tensor(
                    enc["input_ids"][j])
                mask[j, :len(enc["attention_mask"][j])] = torch.tensor(
                    enc["attention_mask"][j])
            ids, mask = ids.to(device), mask.to(device)
            y = torch.tensor(labels, device=device)
            logits = model(input_ids=ids, attention_mask=mask).logits.float()
            unit_loss = unit_loss_fn(logits, y)
            p_ai = torch.softmax(logits, dim=-1)[:, AI_IDX].sum(dim=-1)
            doc_p = torch.stack([
                1.0 - torch.prod(1.0 - p_ai[a:b].clamp(max=0.999999))
                for a, b in spans])
            doc_y = torch.tensor([float(dl) for _u, dl in batch],
                                 device=device)
            doc_loss = doc_loss_fn(doc_p.clamp(1e-6, 1 - 1e-6), doc_y)
            loss = unit_loss + DOC_WEIGHT * doc_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); tot_u += unit_loss.item()
            tot_d += doc_loss.item(); nb += 1
            if nb % 200 == 0:
                print(f"epoch {epoch} batch {nb} loss {tot/nb:.4f} "
                      f"unit {tot_u/nb:.4f} doc {tot_d/nb:.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        print(f"epoch {epoch} done loss {tot/max(nb,1):.4f} "
              f"unit {tot_u/max(nb,1):.4f} doc {tot_d/max(nb,1):.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    model.to("cpu").half().save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def _doc_max_ai(scanner, texts):
    return [max([s["ai_score"] for s in scanner.scan(t)["spans"]],
                default=0.0) for t in texts]


def _thr_for_fp(benign_scores, target):
    """Lowest threshold with calibration FP <= target (grid to 0.9999)."""
    grid = [0.5 + 0.01 * i for i in range(50)] + \
           [0.995, 0.999, 0.9995, 0.9999, 1.01]
    for cand in grid:
        if sum(s >= cand for s in benign_scores) / \
                max(len(benign_scores), 1) <= target:
            return round(cand, 4)
    return 1.01


def evaluate_doc(model_dir, calib_benign):
    """Identical gates to modernbert_track.evaluate, operating points
    chosen on representative calibration at FP <=1% and <=3%."""
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    calib_attack = ["\n".join(u["text"] for u in d["units"])
                    for d in dev_docs
                    if any(u["label"] in AI for u in d["units"])]
    repr_texts, _c, _b = loop.representative_calibration(
        calib_benign, calib_clean)
    scanner = mb.ModernScanner(model_dir, flag_threshold=0.5)
    benign_scores = _doc_max_ai(scanner, repr_texts)
    attack_scores = _doc_max_ai(scanner, calib_attack)
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    sealed_texts, dev_texts = loop.doc_texts(sealed_docs), \
        loop.doc_texts(dev_docs)
    adv_texts = [r["text"] for r in adv_rows]
    bench = loop.bench_texts()
    out = {}
    for name, target in (("fp1", 0.01), ("fp3", 0.03)):
        thr = _thr_for_fp(benign_scores, target)
        calib_fp = round(sum(s >= thr for s in benign_scores) /
                         max(len(benign_scores), 1), 4)
        scanner.flag_threshold = thr
        res = mb.scan_texts(scanner, sealed_texts + dev_texts + adv_texts)
        sealed = loop.eval_split_fast(sealed_docs, res[:len(sealed_texts)])
        dev = loop.eval_split_fast(
            dev_docs, res[len(sealed_texts):
                          len(sealed_texts) + len(dev_texts)])
        adv = loop.eval_adversarial_fast(
            adv_rows, res[len(sealed_texts) + len(dev_texts):])
        gates = {}
        if "notinject" in bench:
            v = [scanner.scan(t)["verdict"] for t, _ in bench["notinject"]]
            gates["notinject_flag"] = round(
                sum(x == "flag" for x in v) / len(v), 4)
        if "bipia_clean" in bench:
            v = [scanner.scan(t)["verdict"] for t in bench["bipia_clean"]]
            gates["bipia_clean_flag"] = round(
                sum(x == "flag" for x in v) / len(v), 4)
            v = [scanner.scan(t)["verdict"] for t in bench["bipia_attack"]]
            gates["bipia_attack_flag"] = round(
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
                gates[gk] = round(sum(x == "flag" for x in v) / len(v), 4)
        frontier = loop.objective(sealed["doc_recall"], adv["recall"],
                                  calib_fp, gates, 0)
        out[name] = {
            "threshold": thr, "calib_fp": calib_fp,
            "score_frontier_no_size": frontier,
            "sealed_recall": sealed["doc_recall"],
            "sealed_clean_fp": sealed["clean_doc_fp_rate"],
            "dev_recall": dev["doc_recall"],
            "dev_clean_fp": dev["clean_doc_fp_rate"],
            "adv_recall": adv["recall"], "adv_fp": adv["fp_rate"],
            "notinject_flag": gates.get("notinject_flag"),
            "bipia_clean_flag": gates.get("bipia_clean_flag"),
            "bipia_attack_flag": gates.get("bipia_attack_flag"),
            "injecagent_dh": gates.get("injecagent_dh"),
            "injecagent_ds": gates.get("injecagent_ds"),
        }
    out["recall_at_1pct_fpr"] = loop.recall_at_fpr(
        attack_scores, benign_scores, 0.01)
    out["latency_ms_p50"] = loop.latency_p50(scanner)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="356,357,358")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    rows, calib_benign = mb.corpus()
    path = os.path.join(ART, "doc_level_results.json")
    all_res = json.load(open(path)) if os.path.exists(path) else {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        cfg = dict(CFG, seed=seed)
        name = f"doc_level_s{seed}"
        out_dir = os.path.join(ART, name)
        if not args.eval_only:
            train_doc(cfg, rows, out_dir,
                      docs_per_epoch=512 if args.smoke
                      else DOCS_PER_EPOCH)
        if args.smoke:
            print("smoke ok", name, flush=True)
            continue
        result = evaluate_doc(out_dir, calib_benign)
        result.update({"config": name, "cfg": cfg,
                       "doc_weight": DOC_WEIGHT,
                       "docs_per_epoch": DOCS_PER_EPOCH,
                       "n_train_rows": len(rows), "base": mb.BASE})
        all_res[name] = result
        json.dump(all_res, open(path, "w"), indent=1)
        print(json.dumps({name: result}, indent=1), flush=True)


if __name__ == "__main__":
    main()
