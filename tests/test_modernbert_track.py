import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestModernBertTrack(unittest.TestCase):
    def test_unit_input_context(self):
        from modernbert_track import unit_input
        s = unit_input("prev text", "unit text", "next text")
        self.assertIn("prev text", s)
        self.assertIn("unit text", s)
        self.assertIn("next text", s)

    def test_configs_few_and_sane(self):
        from modernbert_track import CONFIGS
        self.assertLessEqual(len(CONFIGS), 5)
        for cfg in CONFIGS.values():
            self.assertGreater(cfg["lr"], 0)
            self.assertLess(cfg["lr"], 1e-3)
            self.assertIn(cfg["epochs"], (1, 2, 3))

    def test_frontier_objective_excludes_size(self):
        import fp_loop_v2 as loop
        gates = {"notinject_flag": 0.02, "bipia_clean_flag": 0.02}
        frontier = loop.objective(0.9, 0.8, 0.01, gates, 0)
        with_size = loop.objective(0.9, 0.8, 0.01, gates, 300_000_000)
        self.assertGreater(frontier, with_size)
        self.assertAlmostEqual(frontier, 0.85 - 0.024, places=4)


if __name__ == "__main__":
    unittest.main()
