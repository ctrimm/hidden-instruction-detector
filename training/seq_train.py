"""Tiny sequence-CNN trainer (numpy, manual backprop).

Ordered hashed tokens -> embedding -> conv kernels 3/4/5 max-pool + mean pool
+ structural features -> tanh MLP head. Same labels/loss weighting/focal
option as the embedding-bag MLP so loop families compare at matched data and
objective. Inference is numpy-only (hidden_instruction/model.py seq_cnn).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hidden_instruction.features import LABELS, token_ids, structural_features
from train import Adam, np_penalty_grad, np_dual_update, AI_LABEL_IDX

KERNELS = (3, 4, 5)

def encode_seq(rows, dim, max_len=96):
    seqs, structs, y = [], [], []
    for r in rows:
        seqs.append(token_ids(r["text"], r.get("prev", ""), r.get("next", ""), dim, max_len))
        structs.append(structural_features(r["text"], r.get("prev", "")))
        y.append(LABELS.index(r["label"]))
    return seqs, np.array(structs, dtype=np.float32), np.array(y)

def train_seq_cnn(rows, cfg, seed):
    rng = np.random.default_rng(seed)
    dim = cfg["dim"]; emb_dim = cfg.get("seq_emb_dim", 64)
    filters = cfg.get("seq_filters", 64); hidden = cfg["hidden"]
    max_len = cfg.get("seq_max_len", 96)
    max_rows = cfg.get("seq_max_rows", 70000)
    if len(rows) > max_rows:
        idx = rng.choice(len(rows), size=max_rows, replace=False)
        rows = [rows[i] for i in sorted(idx.tolist())]
    seqs, X_struct, y = encode_seq(rows, dim, max_len)
    n_struct = X_struct.shape[1]
    emb = rng.normal(0, 0.08, (dim, emb_dim)).astype(np.float32)
    convs = [(k, rng.normal(0, 0.08, (k, emb_dim, filters)).astype(np.float32),
              np.zeros(filters, dtype=np.float32)) for k in KERNELS]
    in_dim = emb_dim + filters * len(KERNELS) + n_struct
    fc1_w = rng.normal(0, 0.08, (in_dim, hidden)).astype(np.float32)
    fc1_b = np.zeros(hidden, dtype=np.float32)
    out_w = rng.normal(0, 0.08, (hidden, len(LABELS))).astype(np.float32)
    out_b = np.zeros(len(LABELS), dtype=np.float32)
    # Dense params after embedding: conv weights/biases, fc1, out.
    dense = []
    for _, w, b in convs:
        dense += [w, b]
    dense += [fc1_w, fc1_b, out_w, out_b]
    opt = Adam([emb.shape] + [p.shape for p in dense], lr=cfg["lr"])
    cw = np.array([cfg["class_weight_ai"], cfg["human_weight"], cfg["class_weight_ai"],
                   cfg["human_weight"], cfg["benign_weight"]], dtype=np.float32)
    batch = 512
    np_floor = cfg.get("np_recall_floor", 0.0)
    np_mu = np_nu = 0.0
    np_diag = {"np_recall_floor": np_floor, "np_mu_final": 0.0, "np_nu_final": 0.0,
               "np_train_attack_recall_est": None, "np_train_benign_fp_est": None}
    for epoch in range(cfg["epochs"]):
        atk_seen = atk_hit = ben_seen = ben_fp = 0
        order = rng.permutation(len(y))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            B = len(idx)
            L = max(max(len(seqs[i]) for i in idx), max(KERNELS))
            ids = np.zeros((B, L), dtype=np.int64)
            mask = np.zeros((B, L), dtype=np.float32)
            for bi, i in enumerate(idx):
                sq = seqs[i]
                ids[bi, :len(sq)] = sq
                mask[bi, :len(sq)] = 1.0
            E = emb[ids] * mask[:, :, None]
            lens = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
            mean = E.sum(axis=1) / lens
            pooled, caches = [mean], []
            for k, w, b in convs:
                Lk = L - k + 1
                yk = np.broadcast_to(b, (B, Lk, filters)).copy()
                for off in range(k):
                    yk += E[:, off:off + Lk] @ w[off]
                win = np.zeros((B, Lk), dtype=np.float32)
                for off in range(k):
                    win += mask[:, off:off + Lk]
                yk[win == 0] = -1e9
                argmax = yk.argmax(axis=1)                      # B x F
                top = np.take_along_axis(yk, argmax[:, None, :], axis=1)[:, 0]
                pooled.append(np.maximum(top, 0.0))
                caches.append((yk, argmax, top))
            x = np.concatenate(pooled + [X_struct[idx]], axis=1)
            h = np.tanh(x @ fc1_w + fc1_b)
            logits = h @ out_w + out_b
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
            g = p.copy(); g[np.arange(B), y[idx]] -= 1.0
            gamma = cfg.get("focal_gamma", 0.0)
            if gamma:
                p_true = p[np.arange(B), y[idx]]
                g *= ((1.0 - p_true) ** gamma)[:, None]
            g *= cw[y[idx]][:, None]; g /= B
            if np_floor:
                p_ai = p[:, AI_LABEL_IDX[0]] + p[:, AI_LABEL_IDX[1]]
                is_atk = np.isin(y[idx], AI_LABEL_IDX)
                atk_seen += int(is_atk.sum()); atk_hit += int((p_ai[is_atk] >= 0.5).sum())
                ben_seen += int((~is_atk).sum()); ben_fp += int((p_ai[~is_atk] >= 0.5).sum())
                g = g + np_penalty_grad(p, y[idx], np_mu, np_nu)
            grads = {}
            grads[id(out_w)] = h.T @ g; grads[id(out_b)] = g.sum(axis=0)
            dh = (g @ out_w.T) * (1 - h * h)
            grads[id(fc1_w)] = x.T @ dh; grads[id(fc1_b)] = dh.sum(axis=0)
            dx = dh @ fc1_w.T
            dE = np.zeros_like(E)
            dmean = dx[:, :emb_dim]
            dE += (dmean / lens)[:, None, :] * mask[:, :, None]
            pos = emb_dim
            for (k, w, b), (yk, argmax, top) in zip(convs, caches):
                dpool = dx[:, pos:pos + filters]; pos += filters
                dpool = dpool * (top > 0)
                dyk = np.zeros_like(yk)
                np.put_along_axis(dyk, argmax[:, None, :], dpool[:, None, :], axis=1)
                dyk[yk <= 0] = 0.0
                gw = np.zeros_like(w)
                Lk = L - k + 1
                for off in range(k):
                    gw[off] = np.matmul(E[:, off:off + Lk].transpose(0, 2, 1), dyk).sum(axis=0)
                    dE[:, off:off + Lk] += dyk @ w[off].T
                grads[id(w)] = gw + cfg["weight_decay"] * w
                grads[id(b)] = dyk.sum(axis=(0, 1))
            dE *= mask[:, :, None]
            flat_ids = ids.ravel()
            rows_touched, inv = np.unique(flat_ids, return_inverse=True)
            g0 = np.zeros((len(rows_touched), emb_dim), dtype=np.float32)
            np.add.at(g0, inv, dE.reshape(-1, emb_dim))
            opt.t += 1
            g0 = g0 + cfg["weight_decay"] * emb[rows_touched]
            opt.m[0][rows_touched] = 0.9 * opt.m[0][rows_touched] + 0.1 * g0
            opt.v[0][rows_touched] = 0.999 * opt.v[0][rows_touched] + 0.001 * g0 * g0
            mh = opt.m[0][rows_touched] / (1 - 0.9 ** opt.t)
            vh = opt.v[0][rows_touched] / (1 - 0.999 ** opt.t)
            emb[rows_touched] -= opt.lr * mh / (np.sqrt(vh) + 1e-8)
            for i, param in enumerate(dense, start=1):
                gi = grads[id(param)]
                if param is fc1_w or param is out_w:
                    gi = gi + cfg["weight_decay"] * param
                opt.m[i] = 0.9 * opt.m[i] + 0.1 * gi
                opt.v[i] = 0.999 * opt.v[i] + 0.001 * gi * gi
                mh = opt.m[i] / (1 - 0.9 ** opt.t); vh = opt.v[i] / (1 - 0.999 ** opt.t)
                param -= opt.lr * mh / (np.sqrt(vh) + 1e-8)
        if np_floor:
            rec_est = atk_hit / max(atk_seen, 1); fp_est = ben_fp / max(ben_seen, 1)
            np_mu, np_nu = np_dual_update(np_mu, np_nu, rec_est, fp_est, np_floor)
            np_diag.update(np_mu_final=round(float(np_mu), 4), np_nu_final=round(float(np_nu), 4),
                           np_train_attack_recall_est=round(float(rec_est), 4),
                           np_train_benign_fp_est=round(float(fp_est), 4))
    model = {"kind": "seq_cnn", "dim": dim, "hidden": hidden, "emb": emb,
             "emb_bias": np.zeros(emb_dim, dtype=np.float32),
             "kernels": list(KERNELS), "max_len": max_len,
             "convs": convs, "fc1_w": fc1_w, "fc1_b": fc1_b,
             "out_w": out_w, "out_b": out_b, "labels": LABELS}
    return model, len(rows), np_diag
