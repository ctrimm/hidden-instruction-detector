import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import round2_distill as r2
from hidden_instruction.features import LABELS


class TestRound2Pool(unittest.TestCase):
    def test_templates_unique_and_labeled(self):
        counts = {lab: 60 for lab in LABELS}
        rows = r2.gen_templates(counts, seed=1)
        texts = [r["text"] for r in rows]
        self.assertEqual(len(texts), len(set(texts)))
        for r in rows:
            self.assertIn(r["label"], LABELS)
            self.assertGreater(len(r["text"]), 20)
            self.assertNotIn("{", r["text"])

    def test_unit_input_ctx(self):
        out = r2.unit_input("a" * 300, "unit", "b" * 300)
        self.assertEqual(out, "a" * r2.CTX + " ||| unit ||| " + "b" * r2.CTX)

    def test_arms_within_size_estimate(self):
        # int8 params estimate: vocab embedding + per-layer attn/ffn
        def est(layers, hidden, inter):
            return 30522 * hidden + layers * (4 * hidden * hidden +
                                              2 * hidden * inter)
        self.assertLess(est(6, 256, 1024), 15_000_000)   # bertL6
        self.assertLess(est(4, 128, 512), 15_000_000)    # bertL4H128
        self.assertLess(est(10, 128, 512), 15_000_000)   # bertL10H128
        self.assertGreater(est(6, 512, 2048), 15_000_000)  # L6_H512 excluded


if __name__ == "__main__":
    unittest.main()
