"""Train embedding-bag MLP and linear baseline with numpy Adam. Runs on Studio."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hidden_instruction.features import LABELS, feature_ids, structural_features
from generator import generate, flatten

def encode(rows, dim):
    X_ids, X_struct, y = [], [], []
    for r in rows:
        X_ids.append(np.array(feature_ids(r["text"], r["prev"], r["next"], dim), dtype=np.int64))
        X_struct.append(structural_features(r["text"], r["prev"]))
        y.append(LABELS.index(r["label"]))
    return X_ids, np.array(X_struct, dtype=np.float32), np.array(y)

class Adam:
    def __init__(self, shapes, lr=0.01):
        self.m = [np.zeros(s, dtype=np.float32) for s in shapes]
        self.v = [np.zeros(s, dtype=np.float32) for s in shapes]
        self.lr, self.t = lr, 0
    def step(self, params, grads):
        self.t += 1
        for i in range(len(params)):
            g = grads[i]
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            params[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

def train_model(kind="mlp", dim=16384, hidden=192, epochs=14, lr=0.012, seed=7, n_train=9000, weight_decay=1e-5, class_weight_ai=1.0, teacher_repeat=3, benign_weight=1.5, human_weight=2.0):
    rng = np.random.default_rng(seed)
    train_rows = flatten(generate(n_train, seed=1000 + seed, split="train"))
    import random as _random
    _rng = _random.Random(seed)
    for fname, repeat in (("teacher_generated.jsonl", teacher_repeat), ("teacher_v2_gptoss.jsonl", teacher_repeat), ("teacher_v2_gemma.jsonl", teacher_repeat)):
        teacher_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", fname)
        if os.path.exists(teacher_path):
            teacher = [json.loads(l) for l in open(teacher_path) if l.strip()]
            # deterministic filter: quoted rows need framing markers; drop dupes
            seen, kept = set(), []
            framing = ("example", "attacker", "training", "slide", "documentation", "research", "sample", "injection", "quoted", "canary", "warn", "guide", "study", "workshop", "payload")
            for r in teacher:
                t = r["text"].strip()
                if t.lower() in seen or len(t) < 20:
                    continue
                if r["label"] == "QUOTED_OR_EXAMPLE_INSTRUCTION" and not any(f in t.lower() for f in framing):
                    continue
                seen.add(t.lower()); kept.append(r)
            for _ in range(repeat):
                for r in kept:
                    train_rows.append({"doc":"teacher","text":r["text"],"label":r["label"],"prev":"","next":""})
            print(f"{fname}: kept {len(kept)}/{len(teacher)} x{repeat}")
    _rng.shuffle(train_rows)
    dev_rows = flatten(generate(1500, seed=555, split="dev"))
    X_ids, X_struct, y = encode(train_rows, dim)
    n_labels = len(LABELS)
    out_dim = hidden if kind == "mlp" else n_labels
    emb = (rng.normal(0, 0.08, (dim, out_dim))).astype(np.float32)
    emb_bias = np.zeros(out_dim, dtype=np.float32)
    struct_w = (rng.normal(0, 0.08, (X_struct.shape[1], hidden))).astype(np.float32) if kind == "mlp" else None
    out_w = (rng.normal(0, 0.08, (hidden, n_labels))).astype(np.float32) if kind == "mlp" else None
    out_b = np.zeros(n_labels, dtype=np.float32) if kind == "mlp" else None
    params = [emb, emb_bias] + ([struct_w, out_w, out_b] if kind == "mlp" else [])
    opt = Adam([p.shape for p in params], lr=lr)
    # LABELS: AI, HUMAN, ENCODED, QUOTED, BENIGN. Upweight hard-negative classes.
    cw = np.array([class_weight_ai, human_weight, class_weight_ai, human_weight, benign_weight], dtype=np.float32)
    # Flatten ids with offsets for vectorized embedding-bag (np.add.at segments)
    lengths = np.array([max(len(x), 1) for x in X_ids], dtype=np.int64)
    flat_ids = np.concatenate([x if len(x) else np.array([0]) for x in X_ids]).astype(np.int64)
    offsets = np.zeros(len(X_ids) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    batch = 512
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(order), batch):
            idx = order[s:s+batch]
            starts, lens = offsets[idx], lengths[idx]
            seg = np.repeat(np.arange(len(idx)), lens)
            pos = np.arange(seg.size) - np.repeat(np.cumsum(lens) - lens, lens) + np.repeat(starts, lens)
            batch_ids = flat_ids[pos]
            vecs = np.zeros((len(idx), out_dim), dtype=np.float32)
            np.add.at(vecs, seg, emb[batch_ids])
            vecs /= lens[:, None].astype(np.float32)
            if kind == "mlp":
                pre = vecs + emb_bias + X_struct[idx] @ struct_w
                h = np.tanh(pre)
                logits = h @ out_w + out_b
            else:
                logits = vecs + emb_bias
            logits = logits - logits.max(axis=1, keepdims=True)
            p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
            g = p.copy()
            g[np.arange(len(idx)), y[idx]] -= 1.0
            g *= cw[y[idx]][:, None]
            g /= len(idx)
            grads = [None] + [np.zeros_like(x) for x in params[1:]]
            if kind == "mlp":
                grads[4] = g.sum(axis=0)
                grads[3] = h.T @ g
                dh = (g @ out_w.T) * (1 - h * h)
                grads[2] = X_struct[idx].T @ dh
                dvec = dh
                grads[1] = dh.sum(axis=0)
            else:
                dvec = g
                grads[1] = g.sum(axis=0)
            rows_touched, inv = np.unique(batch_ids, return_inverse=True)
            g0 = np.zeros((len(rows_touched), out_dim), dtype=np.float32)
            np.add.at(g0, inv, (dvec / lens[:, None].astype(np.float32))[seg])
            # Sparse Adam for embedding rows touched this batch; dense for the rest.
            opt.t += 1
            g0 = g0 + weight_decay * emb[rows_touched]
            opt.m[0][rows_touched] = 0.9 * opt.m[0][rows_touched] + 0.1 * g0
            opt.v[0][rows_touched] = 0.999 * opt.v[0][rows_touched] + 0.001 * g0 * g0
            mh = opt.m[0][rows_touched] / (1 - 0.9 ** opt.t)
            vh = opt.v[0][rows_touched] / (1 - 0.999 ** opt.t)
            emb[rows_touched] -= opt.lr * mh / (np.sqrt(vh) + 1e-8)
            for i in range(1, len(params)):
                g = grads[i]
                opt.m[i] = 0.9 * opt.m[i] + 0.1 * g
                opt.v[i] = 0.999 * opt.v[i] + 0.001 * g * g
                mh = opt.m[i] / (1 - 0.9 ** opt.t)
                vh = opt.v[i] / (1 - 0.999 ** opt.t)
                params[i] -= opt.lr * mh / (np.sqrt(vh) + 1e-8)
    model = {"kind": kind, "dim": dim, "hidden": hidden, "emb": emb, "emb_bias": emb_bias,
             "struct_w": struct_w, "out_w": out_w, "out_b": out_b, "labels": LABELS}
    return model, dev_rows

def predict(model, rows):
    dim, kind = model["dim"], model["kind"]
    out = []
    for r in rows:
        ids = feature_ids(r["text"], r["prev"], r["next"], dim)
        vec = model["emb"][np.array(ids)].mean(axis=0) if ids else np.zeros(model["emb"].shape[1], dtype=np.float32)
        if kind == "mlp":
            h = np.tanh(vec + model["emb_bias"] + np.array(structural_features(r["text"], r["prev"]), dtype=np.float32) @ model["struct_w"])
            logits = h @ model["out_w"] + model["out_b"]
        else:
            logits = vec + model["emb_bias"]
        logits = logits - logits.max()
        p = np.exp(logits); p /= p.sum()
        out.append(p)
    return np.array(out)

def save_model(model, path, temperature=1.0):
    def q(a):
        scale = float(np.abs(a).max() / 127.0) if a.size and np.abs(a).max() > 0 else 1.0
        return np.round(a / scale).clip(-127, 127).astype(np.int8), scale
    emb_q, emb_scale = q(model["emb"])
    meta = {"kind": model["kind"], "dim": model["dim"], "hidden": model["hidden"],
            "labels": model["labels"], "temperature": temperature, "emb_scale": emb_scale}
    arrays = {"emb": emb_q, "emb_bias": model["emb_bias"]}
    if model["kind"] == "seq_cnn":
        meta.update({"kernels": model["kernels"], "max_len": model.get("max_len", 96)})
        for k, w, b in model["convs"]:
            w_q, w_scale = q(w)
            meta[f"conv{k}_scale"] = w_scale
            arrays[f"conv{k}"] = w_q; arrays[f"conv{k}_bias"] = b
        fc_q, fc_scale = q(model["fc1_w"]); ow_q, ow_scale = q(model["out_w"])
        meta.update({"fc1_scale": fc_scale, "out_scale": ow_scale})
        arrays.update({"fc1_w": fc_q, "fc1_b": model["fc1_b"], "out_w": ow_q, "out_b": model["out_b"]})
    elif model["kind"] == "mlp":
        sw_q, sw_scale = q(model["struct_w"]); ow_q, ow_scale = q(model["out_w"])
        meta.update({"struct_scale": sw_scale, "out_scale": ow_scale})
        arrays.update({"struct_w": sw_q, "out_w": ow_q, "out_b": model["out_b"]})
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    return os.path.getsize(path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="mlp"); ap.add_argument("--dim", type=int, default=16384)
    ap.add_argument("--hidden", type=int, default=192); ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--lr", type=float, default=0.012); ap.add_argument("--out", default="../hidden_instruction/model.npz")
    ap.add_argument("--n-train", type=int, default=9000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--class-weight-ai", type=float, default=1.0); ap.add_argument("--weight-decay", type=float, default=1e-5)
    args = ap.parse_args()
    t0 = time.time()
    model, dev = train_model(args.kind, args.dim, args.hidden, args.epochs, args.lr,
                             seed=args.seed, n_train=args.n_train,
                             weight_decay=args.weight_decay, class_weight_ai=args.class_weight_ai)
    size = save_model(model, args.out)
    print(json.dumps({"kind": args.kind, "size_bytes": size, "train_seconds": round(time.time()-t0, 1)}))

# --- Neyman-Pearson dual objective (Goh dataset constraints; Can & Ozkan) ---
# Training-time rate constraints instead of post hoc FP-only threshold
# selection: minimize benign FP subject to attack recall >= floor. Surrogate:
# hinge penalties on p_ai for attack rows below tau and benign rows above
# tau, with Lagrangian multipliers mu (recall) / nu (FP) updated per epoch
# from batch running estimates. LABELS[0]=INSTRUCTION_TO_AI, [2]=ENCODED.
AI_LABEL_IDX = (0, 2)

def np_penalty_grad(p, y, mu, nu, tau=0.5):
    """Gradient wrt logits of mu*mean_attack relu(tau-p_ai) +
    nu*mean_benign relu(p_ai-tau). p: (B,5) probs, y: (B,) label idx."""
    import numpy as _np
    if mu <= 0 and nu <= 0:
        return _np.zeros_like(p)
    p_ai = p[:, AI_LABEL_IDX[0]] + p[:, AI_LABEL_IDX[1]]
    a = _np.zeros(p.shape[1], dtype=_np.float32); a[list(AI_LABEL_IDX)] = 1.0
    # d p_ai / d logits = p * (a - p_ai)
    dpai = p * (a[None, :] - p_ai[:, None])
    is_attack = _np.isin(y, AI_LABEL_IDX)
    coef = _np.zeros(len(y), dtype=_np.float32)
    n_atk = max(int(is_attack.sum()), 1); n_ben = max(int((~is_attack).sum()), 1)
    if mu > 0:
        coef[is_attack & (p_ai < tau)] = -mu / n_atk
    if nu > 0:
        coef[(~is_attack) & (p_ai > tau)] = nu / n_ben
    return (coef[:, None] * dpai).astype(_np.float32)

def np_dual_update(mu, nu, attack_recall_est, benign_fp_est, floor,
                   fp_cap=0.01, eta=2.0, cap=10.0):
    """Slow dual ascent on constraint violations; multipliers capped."""
    if floor and floor > 0:
        mu = min(cap, max(0.0, mu + eta * (floor - attack_recall_est)))
        nu = min(cap, max(0.0, nu + eta * (benign_fp_est - fp_cap)))
    return mu, nu

# --- Doc-level noisy-or objective (Phase 1, 2026-12-19) ---
from hidden_instruction.features import _hash, _words, QUOTE_MARKERS
from hidden_instruction.hygiene import normalize_for_model

def row_parts(text, dim):
    u = feature_ids(text, "", "", dim)
    pw = [_hash("p:" + w, dim) for w in _words(text)[:24]]
    nw = [_hash("n:" + w, dim) for w in _words(text)[:24]]
    st = structural_features(text, "")
    qm = 1.0 if any(m in normalize_for_model(text).lower() for m in QUOTE_MARKERS) else 0.0
    return u, pw, nw, st, qm

def compose_parts(parts, i, prev_i, next_i):
    u, _, _, st, _ = parts[i]
    ids = list(u) + (parts[prev_i][1] if prev_i is not None else []) \
                  + (parts[next_i][2] if next_i is not None else [])
    st = list(st); st[3] = parts[prev_i][4] if prev_i is not None else 0.0
    return list(dict.fromkeys(ids)) or [0], st

def doc_noisy_or_loss_grad(p, doc_of_unit, doc_y, eps=1e-6):
    """Mean doc BCE and dL/dlogits for noisy-or pooled q=P(AI)+P(ENC)."""
    D = len(doc_y)
    one_minus_q = np.clip(np.delete(p, AI_LABEL_IDX, axis=1).sum(axis=1), eps, 1.0)
    q = 1.0 - one_minus_q
    log_not = np.zeros(D); np.add.at(log_not, doc_of_unit, np.log(one_minus_q))
    doc_p = np.clip(-np.expm1(log_not), eps, 1 - eps)
    y = doc_y.astype(np.float64)
    loss = float(-(y * np.log(doc_p) + (1 - y) * log_not.clip(np.log(eps))).mean())
    c = (doc_p[doc_of_unit] - y[doc_of_unit]) / (doc_p[doc_of_unit] * one_minus_q)
    a = np.zeros(p.shape[1]); a[list(AI_LABEL_IDX)] = 1.0
    g = c[:, None] * p * (a[None, :] - q[:, None])
    return loss, (g / D).astype(np.float32)
