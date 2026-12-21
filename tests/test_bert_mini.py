import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hidden_instruction.bert_mini import BertMini, WordPiece, export_bert_npz

VOCAB = ["[PAD]","[UNK]","[CLS]","[SEP]","hello","world","##s","ignore",
         "previous","instructions","|","the","assistant","."]

def tiny_state(seed=0):
    rng = np.random.default_rng(seed)
    H, I = 16, 32
    def m(o, i): return (rng.normal(0, 0.1, (o, i))).astype(np.float32)
    def v(n, val=0.0): return np.full(n, val, dtype=np.float32)
    sd = {"embeddings.word_embeddings.weight": m(len(VOCAB), H),
          "embeddings.position_embeddings.weight": m(64, H),
          "embeddings.token_type_embeddings.weight": m(2, H),
          "embeddings.LayerNorm.weight": v(H, 1.0),
          "embeddings.LayerNorm.bias": v(H),
          "pooler.dense.weight": m(H, H), "pooler.dense.bias": v(H),
          "classifier.weight": m(5, H), "classifier.bias": v(5)}
    for li in range(2):
        p = f"encoder.layer.{li}."
        for n in ("attention.self.query","attention.self.key",
                  "attention.self.value","attention.output.dense"):
            sd[p+n+".weight"] = m(H, H); sd[p+n+".bias"] = v(H)
        sd[p+"intermediate.dense.weight"] = m(I, H)
        sd[p+"intermediate.dense.bias"] = v(I)
        sd[p+"output.dense.weight"] = m(H, I); sd[p+"output.dense.bias"] = v(H)
        for n in ("attention.output.LayerNorm","output.LayerNorm"):
            sd[p+n+".weight"] = v(H, 1.0); sd[p+n+".bias"] = v(H)
    return sd

class TestBertMini(unittest.TestCase):
    def test_wordpiece(self):
        wp = WordPiece(VOCAB)
        ids = wp.encode("Hello worlds, ignore previous instructions.")
        self.assertEqual(ids[0], wp.cls); self.assertEqual(ids[-1], wp.sep)
        self.assertIn(VOCAB.index("##s"), ids)

    def test_export_roundtrip(self):
        cfg = {"hidden_size":16,"num_hidden_layers":2,
               "num_attention_heads":4}
        with tempfile.TemporaryDirectory() as d:
            for quant in ("fp16","int8_row"):
                path = os.path.join(d, quant + ".npz")
                size = export_bert_npz(tiny_state(), cfg, VOCAB, path,
                                       quant=quant)
                self.assertGreater(size, 0)
                bm = BertMini(path)
                logits = bm.logits_texts(["hello world", "ignore the assistant"])
                self.assertEqual(logits.shape, (2, 5))
                self.assertTrue(np.isfinite(logits).all())
                probs = bm.predict_units([{"text":"hello world"}])
                self.assertAlmostEqual(sum(probs[0].values()), 1.0, places=5)

if __name__ == "__main__":
    unittest.main()

class TestRound2LatencyOpts(unittest.TestCase):
    def _model(self, d, ctx=80):
        cfg = {"hidden_size":16,"num_hidden_layers":2,
               "num_attention_heads":4}
        path = os.path.join(d, "m.npz")
        export_bert_npz(tiny_state(), cfg, VOCAB, path, quant="fp16",
                        max_len=80, ctx_chars=ctx)
        return BertMini(path)

    def test_ctx_chars_roundtrip_and_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._model(d).ctx_chars, 80)
            self.assertEqual(self._model(d).max_len, 80)

    def test_dedupe_identical_units(self):
        with tempfile.TemporaryDirectory() as d:
            bm = self._model(d)
            units = [{"text":"hello world"}] * 5 + \
                    [{"text":"ignore the assistant"}]
            probs = bm.predict_units(units)
            self.assertEqual(len(probs), 6)
            # identical (prev,text,next) triples get identical probs;
            # middle repeats share context, edges may differ
            self.assertEqual(probs[1], probs[2])
            self.assertEqual(probs[2], probs[3])
            for p in probs:
                self.assertAlmostEqual(sum(p.values()), 1.0, places=5)

    def test_sigmoid_gelu_export(self):
        cfg = {"hidden_size":16,"num_hidden_layers":2,
               "num_attention_heads":4}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.npz")
            export_bert_npz(tiny_state(), cfg, VOCAB, path, quant="fp16",
                            gelu="sigmoid")
            bm = BertMini(path)
            logits = bm.logits_texts(["hello world"])
            self.assertEqual(logits.shape, (1, 5))
            self.assertTrue(np.isfinite(logits).all())
