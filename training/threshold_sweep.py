"""Threshold calibration on dev split only."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import eval_split
from hidden_instruction import Scanner

if __name__ == "__main__":
    model = sys.argv[1]
    for thr in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        sc = Scanner(model, flag_threshold=thr, unsure_threshold=min(0.4, thr - 0.1))
        dev = eval_split(sc, "dev", 1500, 555)
        print(json.dumps({"thr": thr, "dev_recall": dev["doc_recall"],
                          "dev_clean_fp": dev["clean_doc_fp_rate"],
                          "dev_precision": dev["doc_precision"],
                          "human_flagged": dev["human_flagged_rate"]}), flush=True)
