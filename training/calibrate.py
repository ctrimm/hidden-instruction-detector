"""Calibration on large dev-split sample only (sealed/adversarial not used for selection)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import eval_split
from hidden_instruction import Scanner

if __name__ == "__main__":
    model = sys.argv[1]
    for pair in (0.95, 1.01):
        for thr in (0.5, 0.7, 0.85, 0.95):
            sc = Scanner(model, flag_threshold=thr, pair_threshold=pair)
            d = eval_split(sc, "dev", 6000, 4242)
            print(json.dumps({"pair": pair, "thr": thr, "recall": d["doc_recall"],
                              "clean_docs": d["clean_docs"], "clean_fp": d["clean_doc_fp_rate"],
                              "human": d["human_flagged_rate"]}), flush=True)
