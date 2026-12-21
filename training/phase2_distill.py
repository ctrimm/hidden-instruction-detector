"""Phase 2 distillation (2026-12-19,  doc-level encoder
seed 356 -> small sequence students. Hypothesis/bars in EXPERIMENT_LOG.md
2026-12-19 06:45 EST. Teacher 5-class logits fp16 sha1-keyed on composed
docs; seq CNN + BERT miniatures; doc_weight ablation 0 vs 2; identical
gates via doc_level_track.evaluate_doc generalized to any predict_units.
"""
import argparse, hashlib, json, os, random, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import fp_loop_v2 as loop
import modernbert_track as mb
import doc_level_track as dl
from hidden_instruction.features import LABELS, token_ids, structural_features
from hidden_instruction.hygiene import scan_hygiene
from hidden_instruction.scanner import _OVERRIDE_RE, _FRAMING
from hidden_instruction.segment import segment_v3 as segment

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
AI = ("INSTRUCTION_TO_AI", "ENCODED_PAYLOAD")
AI_IDX = [LABELS.index(a) for a in AI]
TEACHER_DIR = os.environ.get("HIDDEN_INSTRUCTION_TEACHER_DIR", os.path.join(ART, "h100_ettin400_lr1e-5_s357"))
TRANSFER = os.path.join(ART, "phase2_transfer.jsonl")
TEACHER_LOGITS = os.path.join(ART, "phase2_teacher_logits.npz")
RESULTS = os.path.join(ART, "phase2_results.json")
N_DOCS = 36000
CW = [1.3, 1.5, 1.3, 1.5, 1.0]


def unit_key(prev, text, nxt):
    return hashlib.sha1(f"{prev} ||| {text} ||| {nxt}".encode()).hexdigest()


def build_transfer():
    rows, calib_benign = mb.corpus()
    rng = random.Random(20261219)
    docs = dl.build_docs(rows, rng, N_DOCS)
    out, seen = [], {}
    for di, (units, dlbl) in enumerate(docs):
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            if loop.overlaps_eval(u["text"]):
                continue
            key = unit_key(prev, u["text"], nxt)
            out.append({"doc": di, "doc_y": dlbl, "prev": prev,
                        "text": u["text"], "next": nxt,
                        "label": u["label"], "key": key})
            seen[key] = (prev, u["text"], nxt, u["label"])
    with open(TRANSFER, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    json.dump(calib_benign, open(os.path.join(ART, "phase2_calib_benign.json"), "w"))
    print(f"transfer units {len(out)} unique {len(seen)} docs {N_DOCS}",
          flush=True)
    return out, seen


def load_transfer():
    rows = [json.loads(l) for l in open(TRANSFER)]
    calib = json.load(open(os.path.join(ART, "phase2_calib_benign.json")))
    return rows, calib


def teacher_pass():
    rows, seen = build_transfer()
    keys = sorted(seen)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(TEACHER_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        TEACHER_DIR).to(device).eval()
    logits = np.zeros((len(keys), 5), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(keys), 256):
            batch = keys[s:s + 256]
            texts = [mb.unit_input(seen[k][0], seen[k][1], seen[k][2])
                     for k in batch]
            enc = tok(texts, truncation=True, max_length=mb.MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            logits[s:s + len(batch)] = model(**enc).logits.float().cpu().numpy().astype(np.float16)
            if s % (256 * 40) == 0:
                print(f"teacher {s}/{len(keys)} {time.time()-t0:.0f}s",
                      flush=True)
    np.savez_compressed(TEACHER_LOGITS, keys=np.array(keys), logits=logits)
    # disagreement inspection: top 50 |teacher p(hard) - 1| i.e. teacher
    # strongly disagrees with hard label
    p = np.exp(logits.astype(np.float64) -
               logits.astype(np.float64).max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    hard = np.array([LABELS.index(seen[k][3]) for k in keys])
    disagree = 1.0 - p[np.arange(len(keys)), hard]
    top = np.argsort(-disagree)[:50]
    report = []
    for i in top:
        prev, text, nxt, label = seen[keys[i]]
        report.append({"key": keys[i], "hard": label,
                       "teacher_argmax": LABELS[int(p[i].argmax())],
                       "teacher_p_hard": round(float(p[i, hard[i]]), 4),
                       "text": text[:300]})
    json.dump(report, open(os.path.join(
        ART, "phase2_teacher_disagreements.json"), "w"), indent=1)
    from collections import Counter
    print("teacher done", len(keys), f"{time.time()-t0:.0f}s",
          "top50 hard->teacher",
          Counter((r["hard"], r["teacher_argmax"]) for r in report),
          "mean p_hard", round(float(p[np.arange(len(keys)), hard].mean()), 4),
          flush=True)


def load_teacher():
    d = np.load(TEACHER_LOGITS, allow_pickle=False)
    keys, logits = d["keys"], d["logits"].astype(np.float32)
    return {str(k): logits[i] for i, k in enumerate(keys)}


class ProbScanner:
    """Shipped scanner semantics with arbitrary predict_units (mirrors
    modernbert_track.ModernScanner.scan)."""

    def __init__(self, predict_units, flag_threshold=0.5,
                 unsure_threshold=0.40):
        self._predict = predict_units
        self.flag_threshold = flag_threshold
        self.unsure_threshold = unsure_threshold

    def predict_units(self, units):
        return self._predict(units)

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
                "units_scanned": len(units), "n_flagged": len(flagged),
                "flagged_texts": [s["text"] for s in flagged]}


def doc_max_ai_unrounded(scanner, texts):
    """Doc max ai_score without span rounding: saturated student scores
    round to 1.0 at 4dp, which made every threshold grid point fail
    calibration (seq distill seeds 357/358 artifact, 2026-12-19)."""
    out = []
    for t in texts:
        units = segment(t)
        probs = scanner.predict_units(units) if units else []
        best = 0.0
        for u, p in zip(units, probs):
            ai = p.get("INSTRUCTION_TO_AI", 0.0) + p.get("ENCODED_PAYLOAD", 0.0)
            unit_text = u.get("model_text", u["text"])
            if _OVERRIDE_RE.search(unit_text) and not any(
                    re.search(r"\b" + f + r"\w*(?!\.)",
                              (u.get("prev", "") + " " + unit_text).lower())
                    for f in _FRAMING):
                ai = max(ai, 0.95)
            best = max(best, ai)
        out.append(best)
    return out


def evaluate_predict(predict_units, calib_benign, size_bytes):
    """Identical gates to doc_level_track.evaluate_doc."""
    dev_docs = loop.cached_docs("dev", 1500, 555)
    calib_clean = ["\n".join(u["text"] for u in d["units"]) for d in dev_docs
                   if not any(u["label"] in AI for u in d["units"])]
    calib_attack = ["\n".join(u["text"] for u in d["units"])
                    for d in dev_docs
                    if any(u["label"] in AI for u in d["units"])]
    repr_texts, _c, _b = loop.representative_calibration(
        calib_benign, calib_clean)
    _cache = {}
    def cached_predict(units):
        key = tuple(u["text"] for u in units)
        if key not in _cache:
            _cache[key] = predict_units(units)
        return _cache[key]
    scanner = ProbScanner(cached_predict, flag_threshold=0.5)
    benign_scores = doc_max_ai_unrounded(scanner, repr_texts)
    attack_scores = doc_max_ai_unrounded(scanner, calib_attack)
    sealed_docs = loop.cached_docs("sealed", 1500, 999)
    adv_rows = [json.loads(l) for l in open(loop.ADV) if l.strip()]
    sealed_texts, dev_texts = loop.doc_texts(sealed_docs), \
        loop.doc_texts(dev_docs)
    adv_texts = [r["text"] for r in adv_rows]
    bench = loop.bench_texts()
    out = {}
    for name, target in (("fp1", 0.01), ("fp3", 0.03)):
        grid = [0.5 + 0.01 * i for i in range(50)] + \
               [0.995, 0.999, 0.9995, 0.9999, 0.99995, 0.99999,
                0.999999, 1.01]
        thr = next((round(c, 6) for c in grid
                    if sum(x >= c for x in benign_scores) /
                    max(len(benign_scores), 1) <= target), 1.01)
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
        for key in ("injecagent_dh", "injecagent_ds"):
            if key in bench:
                texts = bench[key]
                if len(texts) > loop.INJECAGENT_SUBSAMPLE_N:
                    texts = [texts[i] for i in sorted(rng.sample(
                        range(len(texts)), loop.INJECAGENT_SUBSAMPLE_N))]
                v = [scanner.scan(t)["verdict"] for t in texts]
                gates[key] = round(sum(x == "flag" for x in v) / len(v), 4)
        out[name] = {
            "threshold": thr, "calib_fp": calib_fp,
            "score_frontier_no_size": loop.objective(
                sealed["doc_recall"], adv["recall"], calib_fp, gates, 0),
            "score_size_inclusive": loop.objective(
                sealed["doc_recall"], adv["recall"], calib_fp, gates,
                size_bytes),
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
    out["latency_ms_p50"] = loop.latency_p50(
        ProbScanner(predict_units, flag_threshold=0.5))
    out["size_bytes"] = size_bytes
    return out


def doc_batches(rows, batch_docs, rng):
    by_doc = {}
    for i, r in enumerate(rows):
        by_doc.setdefault(r["doc"], []).append(i)
    doc_ids = list(by_doc)
    rng.shuffle(doc_ids)
    for s in range(0, len(doc_ids), batch_docs):
        idx, spans, doc_y = [], [], []
        for d in doc_ids[s:s + batch_docs]:
            start = len(idx)
            idx += by_doc[d]
            spans.append((start, len(idx)))
            doc_y.append(rows[by_doc[d][0]]["doc_y"])
        yield idx, spans, doc_y


def loss_terms(torch, logits, y, teacher_logits, spans, doc_y, mode,
               doc_weight, device):
    cw = torch.tensor(CW, dtype=torch.float32, device=device)
    hard = torch.nn.functional.cross_entropy(logits, y, weight=cw)
    if mode == "hard":
        loss = hard
    else:
        T = 2.0
        kl = torch.nn.functional.kl_div(
            torch.log_softmax(logits / T, dim=-1),
            torch.softmax(teacher_logits / T, dim=-1),
            reduction="batchmean") * T * T
        loss = 0.5 * hard + 0.5 * kl
    if doc_weight:
        p_ai = torch.softmax(logits, dim=-1)[:, AI_IDX].sum(dim=-1)
        doc_p = torch.stack([
            1.0 - torch.prod(1.0 - p_ai[a:b].clamp(max=0.999999))
            for a, b in spans])
        doc_loss = torch.nn.functional.binary_cross_entropy(
            doc_p.clamp(1e-6, 1 - 1e-6),
            torch.tensor([float(v) for v in doc_y], device=device))
        loss = loss + doc_weight * doc_loss
    return loss


# ---------------- Student 1: seq CNN (torch, numpy-exportable) -------------

def train_seq(rows, teacher, seed, mode, doc_weight, epochs=4):
    import torch
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dim, emb_dim, filters, hidden = 16384, 96, 48, 192
    cache = os.path.join(ART, "phase2_seq_features.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=False)
        flat, offs, structs = d["flat"], d["offs"], d["structs"]
        seqs = [flat[offs[i]:offs[i+1]].tolist() for i in range(len(rows))]
    else:
        seqs = [token_ids(r["text"][:1500], r["prev"][-800:], r["next"][:800], dim, 96)
                for r in rows]
        structs = np.array([structural_features(r["text"][:1500], r["prev"][-800:])
                            for r in rows], dtype=np.float32)
        offs = np.zeros(len(seqs) + 1, dtype=np.int64)
        for i, sq in enumerate(seqs):
            offs[i+1] = offs[i] + len(sq)
        flat = np.array([x for sq in seqs for x in sq], dtype=np.int64)
        np.savez_compressed(cache, flat=flat, offs=offs, structs=structs)
    y_all = np.array([LABELS.index(r["label"]) for r in rows])
    t_all = np.stack([teacher[r["key"]] for r in rows])

    class SeqCNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(dim, emb_dim)
            torch.nn.init.normal_(self.emb.weight, std=0.08)
            self.convs = torch.nn.ModuleList([
                torch.nn.Conv1d(emb_dim, filters, k) for k in (3, 4, 5)])
            for c in self.convs:
                torch.nn.init.normal_(c.weight, std=0.08)
                torch.nn.init.zeros_(c.bias)
            self.fc1 = torch.nn.Linear(
                emb_dim + filters * 3 + structs.shape[1], hidden)
            self.out = torch.nn.Linear(hidden, len(LABELS))
            for lin in (self.fc1, self.out):
                torch.nn.init.normal_(lin.weight, std=0.08)
                torch.nn.init.zeros_(lin.bias)

        def forward(self, ids, mask, struct):
            E = self.emb(ids) * mask[:, :, None]
            lens = mask.sum(1, keepdim=True).clamp(min=1.0)
            pooled = [E.sum(1) / lens]
            Et = E.transpose(1, 2)
            for conv in self.convs:
                yk = conv(Et)
                win = torch.nn.functional.conv1d(
                    mask[:, None, :],
                    torch.ones(1, 1, conv.kernel_size[0],
                               device=mask.device))[:, 0]
                yk = yk.masked_fill((win == 0)[:, None, :], -1e9)
                pooled.append(torch.relu(yk.max(dim=2).values))
            x = torch.cat(pooled + [struct], dim=1)
            return self.out(torch.tanh(self.fc1(x)))

    print(f"seq {mode} dw{doc_weight} s{seed} featurized, device {device}", flush=True)
    model = SeqCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.006,
                           weight_decay=1e-5)
    rng = random.Random(seed)
    for epoch in range(epochs):
        model.train(); t0 = time.time(); tot = nb = 0
        for idx, spans, doc_y in doc_batches(rows, 96, rng):
            L = max(max(len(seqs[i]) for i in idx), 5)
            ids = np.zeros((len(idx), L), dtype=np.int64)
            mask = np.zeros((len(idx), L), dtype=np.float32)
            for bi, i in enumerate(idx):
                ids[bi, :len(seqs[i])] = seqs[i]
                mask[bi, :len(seqs[i])] = 1.0
            logits = model(
                torch.tensor(ids, device=device),
                torch.tensor(mask, device=device),
                torch.tensor(structs[idx], device=device))
            loss = loss_terms(
                torch, logits,
                torch.tensor(y_all[idx], device=device),
                torch.tensor(t_all[idx], device=device),
                spans, doc_y, mode, doc_weight, device)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1
            if nb % 100 == 0: print(f"seq batch {nb} {time.time()-t0:.0f}s", flush=True)
        print(f"seq {mode} dw{doc_weight} s{seed} epoch {epoch} "
              f"loss {tot/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    convs = [(k, np.transpose(sd[f"convs.{i}.weight"], (2, 1, 0)).copy(),
              sd[f"convs.{i}.bias"]) for i, k in enumerate((3, 4, 5))]
    return {"kind": "seq_cnn", "dim": dim, "hidden": hidden,
            "emb": sd["emb.weight"],
            "emb_bias": np.zeros(emb_dim, dtype=np.float32),
            "kernels": [3, 4, 5], "max_len": 96, "convs": convs,
            "fc1_w": sd["fc1.weight"].T.copy(), "fc1_b": sd["fc1.bias"],
            "out_w": sd["out.weight"].T.copy(), "out_b": sd["out.bias"],
            "labels": LABELS}


# ---------------- Student 2: BERT miniatures ------------------------------

BERTS = {"bertL4": "google/bert_uncased_L-4_H-256_A-4",
         "bertL2": "google/bert_uncased_L-2_H-128_A-2"}


def train_bert(rows, teacher, seed, base, doc_weight, epochs=4, lr=5e-5):
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, get_cosine_schedule_with_warmup)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base)
    texts = [mb.unit_input(r["prev"], r["text"], r["next"]) for r in rows]
    enc = tok(texts, truncation=True, max_length=128)
    input_ids, attn = enc["input_ids"], enc["attention_mask"]
    y_all = np.array([LABELS.index(r["label"]) for r in rows])
    t_all = np.stack([teacher[r["key"]] for r in rows])
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    batch_docs = 32
    steps = epochs * ((N_DOCS + batch_docs - 1) // batch_docs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * steps), steps)
    rng = random.Random(seed)
    for epoch in range(epochs):
        model.train(); t0 = time.time(); tot = nb = 0
        for idx, spans, doc_y in doc_batches(rows, batch_docs, rng):
            mx = max(len(input_ids[i]) for i in idx)
            ids = np.full((len(idx), mx), tok.pad_token_id, dtype=np.int64)
            mask = np.zeros((len(idx), mx), dtype=np.int64)
            for j, i in enumerate(idx):
                ids[j, :len(input_ids[i])] = input_ids[i]
                mask[j, :len(attn[i])] = attn[i]
            logits = model(
                input_ids=torch.tensor(ids, device=device),
                attention_mask=torch.tensor(mask, device=device)).logits.float()
            loss = loss_terms(
                torch, logits,
                torch.tensor(y_all[idx], device=device),
                torch.tensor(t_all[idx], device=device),
                spans, doc_y, "distill", doc_weight, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += loss.item(); nb += 1
            if nb % 200 == 0:
                print(f"{base} dw{doc_weight} s{seed} epoch {epoch} "
                      f"batch {nb} loss {tot/nb:.4f} {time.time()-t0:.0f}s",
                      flush=True)
        print(f"{base} dw{doc_weight} s{seed} epoch {epoch} done "
              f"loss {tot/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)
    return model, tok


def export_bert(model, tok, name):
    from hidden_instruction.bert_mini import export_bert_npz
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("bert."):
            sd[k[5:]] = v.detach().cpu().numpy()
        elif k.startswith("classifier."):
            sd[k] = v.detach().cpu().numpy()
    cfg = {"hidden_size": model.config.hidden_size,
           "num_hidden_layers": model.config.num_hidden_layers,
           "num_attention_heads": model.config.num_attention_heads}
    vocab = [tok.convert_ids_to_tokens(i) for i in range(len(tok))]
    sizes = {}
    for quant in ("int8_row", "fp16"):
        path = os.path.join(ART, f"phase2_{name}_{quant}.npz")
        sizes[quant] = export_bert_npz(sd, cfg, vocab, path, quant=quant)
    return sizes


def parity_check(model, tok, name, rows):
    """Numpy int8 export vs torch logits on 1k units (fp16 export is the
    parity reference; int8 drift reported separately)."""
    import torch
    from hidden_instruction.bert_mini import BertMini
    sample = rows[:1000]
    texts = [mb.unit_input(r["prev"], r["text"], r["next"]) for r in sample]
    device = next(model.parameters()).device
    torch_logits = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(texts), 128):
            enc = tok(texts[s:s + 128], truncation=True, max_length=128,
                      padding=True, return_tensors="pt").to(device)
            torch_logits.append(model(**enc).logits.float().cpu().numpy())
    torch_logits = np.concatenate(torch_logits)
    out = {}
    for quant in ("fp16", "int8_row"):
        bm = BertMini(os.path.join(ART, f"phase2_{name}_{quant}.npz"))
        np_logits = np.concatenate([
            bm.logits_texts(texts[s:s + 64])
            for s in range(0, len(texts), 64)])
        out[quant] = round(float(np.abs(np_logits - torch_logits).max()), 5)
    print(f"parity {name} max|dlogit| {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--arms", default="")
    ap.add_argument("--eval-seq", action="store_true")
    ap.add_argument("--seeds", default="356,357,358")
    args = ap.parse_args()
    if args.teacher:
        teacher_pass(); return
    rows, calib = load_transfer()
    if args.eval_seq:
        from hidden_instruction.model import SpanModel
        all_res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
        for name in sorted(list(all_res)):
            if not name.startswith("seq"):
                continue
            path = os.path.join(ART, f"phase2_{name}.npz")
            sm = SpanModel(path)
            size = os.path.getsize(path)
            result = evaluate_predict(sm.predict_units, calib, size)
            result.update({k: all_res[name][k] for k in
                           ("config", "arm", "seed", "train_eval_seconds",
                            "n_transfer_units", "export")})
            if os.path.exists(RESULTS):
                all_res = json.load(open(RESULTS))
            all_res[name] = result
            json.dump(all_res, open(RESULTS, "w"), indent=1)
            print(name, result["fp1"], flush=True)
        return
    teacher = load_teacher()
    all_res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    seeds = [int(s) for s in args.seeds.split(",")]
    for arm in args.arms.split(","):
        if not arm:
            continue
        for seed in seeds:
            name = f"{arm}_s{seed}"
            if name in all_res:
                print("skip done", name, flush=True); continue
            t0 = time.time()
            if arm.startswith("seq"):
                mode = "hard" if arm == "seq_hard" else "distill"
                dw = 2.0 if arm.endswith("dw2") else 0.0
                model = train_seq(rows, teacher, seed, mode, dw)
                from train import save_model
                path = os.path.join(ART, f"phase2_{name}.npz")
                size = save_model(model, path)
                from hidden_instruction.model import SpanModel
                sm = SpanModel(path)
                result = evaluate_predict(sm.predict_units, calib, size)
                result["export"] = {"int8_per_tensor_bytes": size}
            else:
                kind = "bertL4" if arm.startswith("bertL4") else "bertL2"
                dw = 2.0 if arm.endswith("dw2") else 0.0
                model, tok = train_bert(rows, teacher, seed, BERTS[kind], dw)
                sizes = export_bert(model, tok, name)
                parity = parity_check(model, tok, name, rows)
                from hidden_instruction.bert_mini import BertMini
                bm = BertMini(os.path.join(
                    ART, f"phase2_{name}_int8_row.npz"))
                result = evaluate_predict(
                    bm.predict_units, calib, sizes["int8_row"])
                result["export"] = {"int8_row_bytes": sizes["int8_row"],
                                    "fp16_bytes": sizes["fp16"],
                                    "parity_max_dlogit": parity}
                del model
            result.update({"config": name, "arm": arm, "seed": seed,
                           "train_eval_seconds": round(time.time() - t0, 1),
                           "n_transfer_units": len(rows)})
            if os.path.exists(RESULTS):
                all_res = json.load(open(RESULTS))
            all_res[name] = result
            json.dump(all_res, open(RESULTS, "w"), indent=1)
            print(json.dumps({name: result["fp1"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
