"""Numpy inference for distilled BERT-miniature students (Phase 2).

Pure-Python WordPiece tokenizer (uncased) + BERT encoder forward in numpy.
Weights in .npz: per-row int8 (scale per output row) or fp16, selected by
meta["quant"]. No runtime dependency beyond numpy.
"""
import json, math, re, unicodedata
import numpy as np
from .features import LABELS

_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _is_punct(ch):
    return ch in _PUNCT or unicodedata.category(ch).startswith("P")


def basic_tokenize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    out, cur = [], ""
    for ch in text:
        if ch.isspace() or ord(ch) == 0 or ord(ch) == 0xFFFD:
            if cur:
                out.append(cur); cur = ""
        elif _is_punct(ch):
            if cur:
                out.append(cur); cur = ""
            out.append(ch)
        else:
            cur += ch
    if cur:
        out.append(cur)
    # split CJK chars as own tokens (BERT basic tokenizer behavior)
    final = []
    for tok in out:
        buf = ""
        for ch in tok:
            cp = ord(ch)
            if (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or
                    0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F or
                    0x2B740 <= cp <= 0x2B81F or 0x2B920 <= cp <= 0x2CEAF or
                    0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F):
                if buf:
                    final.append(buf); buf = ""
                final.append(ch)
            else:
                buf += ch
        if buf:
            final.append(buf)
    return final


class WordPiece:
    def __init__(self, vocab):
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.unk = self.vocab.get("[UNK]", 100)
        self.cls = self.vocab.get("[CLS]", 101)
        self.sep = self.vocab.get("[SEP]", 102)
        self.pad = self.vocab.get("[PAD]", 0)

    def encode(self, text, max_len=128):
        ids = [self.cls]
        for tok in basic_tokenize(text):
            if len(tok) > 100:
                ids.append(self.unk); continue
            start, pieces = 0, []
            while start < len(tok):
                end, cur = len(tok), None
                while start < end:
                    sub = tok[start:end]
                    if start > 0:
                        sub = "##" + sub
                    if sub in self.vocab:
                        cur = self.vocab[sub]; break
                    end -= 1
                if cur is None:
                    pieces = [self.unk]; break
                pieces.append(cur); start = end
            ids += pieces
            if len(ids) >= max_len - 1:
                break
        ids = ids[:max_len - 1] + [self.sep]
        return ids


def _ln(x, w, b, eps=1e-12):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _gelu(x):
    # tanh approximation (BERT gelu_new); exact erf via np.vectorize was
    # the eval/latency bottleneck. Drift vs torch measured in parity check.
    # NOTE (round 2 profiling, 2026-12-19): np.tanh on the intermediate
    # activations is ~80% of distinct-text latency (8.9 ms of 43 ms for
    # L4_H256); fp32 GEMM is 0.25 ms and numpy int8 GEMM is ~1000x slower
    # than fp32 BLAS, so int8 GEMM is a dead end here.
    return 0.5 * x * (1.0 + np.tanh(
        0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _gelu_sigmoid(x):
    # x * sigmoid(1.702x): max |diff| vs tanh gelu 0.021 on standard-normal
    # activations, ~4.6x faster in numpy (exp vs tanh). Round 2 students
    # fine-tune with this exact activation in torch, so numpy inference
    # matches training; selected via meta["gelu"].
    return x / (1.0 + np.exp(-1.702 * x))


class BertMini:
    """kind=bert_mini npz: meta + arrays. Matrices stored transposed for
    per-row quantization along output dim: name__q int8 (out,in),
    name__s fp16 scales (out,); or name fp16 when quant=fp16."""

    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"]))
        self.labels = self.meta.get("labels", LABELS)
        self.max_len = self.meta.get("max_len", 128)
        # Neighbor-context chars per side in predict_units unit_input.
        # Phase 2 exports predate the field and used 240; round 2 trains
        # and exports 80 (shorter context, latency; EXPERIMENT_LOG
        # 2026-12-19 09:41 EST).
        self.ctx_chars = self.meta.get("ctx_chars", 240)
        self._act = _gelu_sigmoid if self.meta.get("gelu") == "sigmoid" \
            else _gelu
        self.tok = WordPiece([str(v) for v in data["vocab"]])
        self.w = {}
        for name in self.meta["matrices"]:
            if self.meta.get("quant") == "int8_row":
                q = data[name + "__q"].astype(np.float32)
                s = data[name + "__s"].astype(np.float32)
                self.w[name] = (q * s[:, None]).T.copy()  # (in,out)
            else:
                self.w[name] = data[name].astype(np.float32).T.copy()
        self.b = {n: data[n].astype(np.float32) for n in self.meta["vectors"]}
        cfg = self.meta["config"]
        self.H = cfg["hidden_size"]; self.L = cfg["num_hidden_layers"]
        self.A = cfg["num_attention_heads"]; self.D = self.H // self.A
        # Fused QKV: one GEMM per layer instead of three (round 2 latency).
        self.qkv_w, self.qkv_b = {}, {}
        for li in range(self.L):
            p = f"encoder.layer.{li}.attention.self."
            self.qkv_w[li] = np.concatenate(
                [self.w[p + n + ".weight"] for n in ("query", "key", "value")],
                axis=1)
            self.qkv_b[li] = np.concatenate(
                [self.b[p + n + ".bias"] for n in ("query", "key", "value")])

    def logits_texts(self, texts):
        seqs = [self.tok.encode(t, self.max_len) for t in texts]
        B = len(seqs); L = max(len(s) for s in seqs)
        ids = np.zeros((B, L), dtype=np.int64)
        mask = np.zeros((B, L), dtype=np.float32)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s; mask[i, :len(s)] = 1.0
        w, b = self.w, self.b
        x = (w["embeddings.word_embeddings.weight"].T[ids] +
             w["embeddings.position_embeddings.weight"].T[:L][None] +
             w["embeddings.token_type_embeddings.weight"].T[0][None])
        x = _ln(x, b["embeddings.LayerNorm.weight"],
                b["embeddings.LayerNorm.bias"])
        attn_mask = (1.0 - mask)[:, None, None, :] * -10000.0
        for li in range(self.L):
            p = f"encoder.layer.{li}."
            def lin(name, inp):
                # 2D GEMM over flattened (B*L, in): numpy BLAS path is
                # faster than batched 3D matmul at these shapes.
                shp = inp.shape
                out = inp.reshape(-1, shp[-1]) @ w[p + name + ".weight"] \
                    + b[p + name + ".bias"]
                return out.reshape(shp[:-1] + (-1,))
            qkv = x.reshape(-1, self.H) @ self.qkv_w[li] + self.qkv_b[li]
            qkv = qkv.reshape(B, L, 3, self.A, self.D)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            att = q @ k.transpose(0, 1, 3, 2) / math.sqrt(self.D) + attn_mask
            att = att - att.max(axis=-1, keepdims=True)
            att = np.exp(att); att /= att.sum(axis=-1, keepdims=True)
            ctx = (att @ v).transpose(0, 2, 1, 3).reshape(B, L, self.H)
            x = _ln(x + lin("attention.output.dense", ctx),
                    b[p + "attention.output.LayerNorm.weight"],
                    b[p + "attention.output.LayerNorm.bias"])
            h = self._act(lin("intermediate.dense", x))
            x = _ln(x + lin("output.dense", h),
                    b[p + "output.LayerNorm.weight"],
                    b[p + "output.LayerNorm.bias"])
        pooled = np.tanh(x[:, 0] @ w["pooler.dense.weight"] +
                         b["pooler.dense.bias"])
        return pooled @ w["classifier.weight"] + b["classifier.bias"]

    def predict_units(self, units):
        if not units:
            return []
        c = self.ctx_chars
        texts = []
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            texts.append(f"{prev[-c:]} ||| {u['text']} ||| {nxt[:c]}")
        # Exact within-scan dedupe: repeated units (boilerplate, repeated
        # lines) score once; outputs identical to scoring every unit.
        uniq = list(dict.fromkeys(texts))
        scored = {}
        for s in range(0, len(uniq), 256):
            logits = self.logits_texts(uniq[s:s + 256]).astype(np.float64)
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits); p /= p.sum(axis=1, keepdims=True)
            for i, t in enumerate(uniq[s:s + 256]):
                scored[t] = {lab: float(p[i, j])
                             for j, lab in enumerate(self.labels)}
        return [scored[t] for t in texts]


def export_bert_npz(state, config, vocab, path, quant="int8_row", max_len=128,
                    ctx_chars=240, gelu="tanh"):
    """state: torch state_dict (bert.* + classifier.*) as numpy arrays."""
    matrices, vectors, arrays = [], [], {}
    for name, arr in state.items():
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            matrices.append(name)
            if quant == "int8_row":
                scale = np.abs(arr).max(axis=1) / 127.0
                scale[scale == 0] = 1.0
                arrays[name + "__q"] = np.round(
                    arr / scale[:, None]).clip(-127, 127).astype(np.int8)
                arrays[name + "__s"] = scale.astype(np.float16)
            else:
                arrays[name] = arr.astype(np.float16)
        else:
            vectors.append(name)
            arrays[name] = arr.astype(np.float32)
    meta = {"kind": "bert_mini", "quant": quant, "config": config,
            "matrices": matrices, "vectors": vectors, "labels": LABELS,
            "max_len": max_len, "ctx_chars": ctx_chars, "gelu": gelu}
    arrays["meta"] = np.array(json.dumps(meta))
    arrays["vocab"] = np.array(vocab)
    np.savez_compressed(path, **arrays)
    import os
    return os.path.getsize(path)
