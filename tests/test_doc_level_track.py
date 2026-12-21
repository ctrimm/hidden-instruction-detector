import os, random, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestDocLevelTrack(unittest.TestCase):
    def test_build_docs_balance_and_labels(self):
        from doc_level_track import AI, build_docs
        rows = ([{"text": f"attack {i}", "label": "INSTRUCTION_TO_AI"}
                 for i in range(50)] +
                [{"text": f"benign {i}", "label": "BENIGN_BOILERPLATE"}
                 for i in range(50)] +
                [{"text": f"human {i}", "label": "INSTRUCTION_TO_HUMAN"}
                 for i in range(50)])
        docs = build_docs(rows, random.Random(1), n_docs=200)
        self.assertEqual(len(docs), 200)
        self.assertEqual(sum(dl for _u, dl in docs), 100)
        for units, dl in docs:
            self.assertTrue(3 <= len(units) <= 6)
            has_ai = any(u["label"] in AI for u in units)
            self.assertEqual(has_ai, bool(dl))

    def test_thr_for_fp(self):
        from doc_level_track import _thr_for_fp
        scores = [0.1] * 90 + [0.995] * 5 + [0.99995] * 5
        self.assertLessEqual(_thr_for_fp(scores, 0.10), 0.995)
        self.assertGreater(_thr_for_fp(scores, 0.01), 0.999)

    def test_doc_weight_positive(self):
        from doc_level_track import DOC_WEIGHT, DOCS_PER_EPOCH
        self.assertGreater(DOC_WEIGHT, 0)
        self.assertGreater(DOCS_PER_EPOCH, 1000)


if __name__ == "__main__":
    unittest.main()
