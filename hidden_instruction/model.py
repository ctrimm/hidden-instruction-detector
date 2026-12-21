"""Numpy inference for embedding-bag MLP / linear / tiny sequence-CNN models.

Weights int8-quantized in .npz. No runtime dependency beyond numpy for any
kind, including seq_cnn.
"""
import json, os
import numpy as np
from .features import LABELS, feature_ids, token_ids, structural_features, STRUCT_NAMES

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "model.npz")

# Segmentation/feature cache for fixed eval sets scanned repeatedly across
# loop runs in one process. Keyed by kind/dim/text/context; capped.
_FEATURE_CACHE = {}
_CACHE_CAP = 300000

def _cached(key, fn):
    hit = _FEATURE_CACHE.get(key)
    if hit is None:
        if len(_FEATURE_CACHE) >= _CACHE_CAP:
            _FEATURE_CACHE.clear()
        hit = fn()
        _FEATURE_CACHE[key] = hit
    return hit

class SpanModel:
    def __init__(self, path=None):
        path = path or DEFAULT_MODEL
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"]))
        self.dim = self.meta["dim"]; self.hidden = self.meta["hidden"]
        self.kind = self.meta["kind"]
        self.temperature = self.meta.get("temperature", 1.0)
        self.emb = data["emb"].astype(np.float32) * np.float32(self.meta["emb_scale"])
        self.emb_bias = data["emb_bias"].astype(np.float32)
        if self.kind == "mlp":
            self.struct_w = data["struct_w"].astype(np.float32) * np.float32(self.meta["struct_scale"])
            self.out_w = data["out_w"].astype(np.float32) * np.float32(self.meta["out_scale"])
            self.out_b = data["out_b"].astype(np.float32)
        elif self.kind == "seq_cnn":
            self.kernels = self.meta["kernels"]
            self.max_len = self.meta.get("max_len", 96)
            self.convs = []
            for k in self.kernels:
                w = data[f"conv{k}"].astype(np.float32) * np.float32(self.meta[f"conv{k}_scale"])
                self.convs.append((k, w, data[f"conv{k}_bias"].astype(np.float32)))
            self.fc1_w = data["fc1_w"].astype(np.float32) * np.float32(self.meta["fc1_scale"])
            self.fc1_b = data["fc1_b"].astype(np.float32)
            self.out_w = data["out_w"].astype(np.float32) * np.float32(self.meta["out_scale"])
            self.out_b = data["out_b"].astype(np.float32)
        self.labels = self.meta.get("labels", LABELS)

    def _contexts(self, units):
        for i, u in enumerate(units):
            prev = units[i-1]["text"] if i > 0 else ""
            nxt = units[i+1]["text"] if i + 1 < len(units) else ""
            yield prev, nxt

    def predict_units(self, units):
        """units: list of dicts with text; context from neighbors. Returns list of prob dicts."""
        if not units:
            return []
        structs = []
        if self.kind == "seq_cnn":
            seqs = []
            for u, (prev, nxt) in zip(units, self._contexts(units)):
                seqs.append(_cached(("tok", self.dim, self.max_len, u["text"], prev, nxt),
                                    lambda: token_ids(u["text"], prev, nxt, self.dim, self.max_len)))
                structs.append(_cached(("struct", u["text"], prev),
                                       lambda: structural_features(u["text"], prev)))
            logits = self._seq_logits(seqs, np.array(structs, dtype=np.float32))
        else:
            all_ids = []
            for u, (prev, nxt) in zip(units, self._contexts(units)):
                all_ids.append(_cached(("feat", self.dim, u["text"], prev, nxt),
                                       lambda: feature_ids(u["text"], prev, nxt, self.dim)) or [0])
                structs.append(_cached(("struct", u["text"], prev),
                                       lambda: structural_features(u["text"], prev)))
            lengths = np.array([len(x) for x in all_ids], dtype=np.int64)
            flat = np.concatenate([np.array(x, dtype=np.int64) for x in all_ids])
            seg = np.repeat(np.arange(len(units)), lengths)
            vecs = np.zeros((len(units), self.emb.shape[1]), dtype=np.float32)
            np.add.at(vecs, seg, self.emb[flat])
            vecs /= lengths[:, None].astype(np.float32)
            if self.kind == "mlp":
                h = np.tanh(vecs + self.emb_bias + np.array(structs, dtype=np.float32) @ self.struct_w)
                logits = h @ self.out_w + self.out_b
            else:
                logits = vecs + self.emb_bias
        logits = logits / max(self.temperature, 1e-3)
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits); p = p / p.sum(axis=1, keepdims=True)
        return [{lab: float(p[i, j]) for j, lab in enumerate(self.labels)} for i in range(len(units))]

    def _seq_logits(self, seqs, structs):
        B = len(seqs)
        L = max(max(len(s) for s in seqs), max(self.kernels))
        ids = np.zeros((B, L), dtype=np.int64)
        mask = np.zeros((B, L), dtype=np.float32)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s
            mask[i, :len(s)] = 1.0
        E = self.emb[ids] * mask[:, :, None]
        mean = E.sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        pooled = [mean]
        for k, w, b in self.convs:
            Lk = L - k + 1
            y = np.broadcast_to(b, (B, Lk, w.shape[2])).copy()
            for off in range(k):
                y += E[:, off:off + Lk] @ w[off]
            y = np.maximum(y, 0.0)
            # Mask windows that are entirely padding.
            win = np.zeros((B, Lk), dtype=np.float32)
            for off in range(k):
                win += mask[:, off:off + Lk]
            y[win == 0] = 0.0
            pooled.append(y.max(axis=1))
        x = np.concatenate(pooled + [structs], axis=1)
        h = np.tanh(x @ self.fc1_w + self.fc1_b)
        return h @ self.out_w + self.out_b
