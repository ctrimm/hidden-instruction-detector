"""Bounded sweep: select on dev split only (sealed/adversarial untouched for selection).
Writes results.tsv. Each config trains, saves temp model, evaluates dev doc metrics."""
import itertools, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from train import train_model, save_model
from evaluate import eval_split
from hidden_instruction import Scanner

CONFIGS = [
    # dim, hidden, epochs, lr, n_train, class_weight_ai, weight_decay
    (16384, 256, 14, 0.012, 9000, 1.0, 1e-5),
    (16384, 256, 20, 0.010, 12000, 1.0, 1e-5),
    (16384, 192, 20, 0.010, 12000, 1.5, 1e-5),
    (24576, 192, 16, 0.010, 12000, 1.0, 3e-5),
    (16384, 256, 16, 0.008, 16000, 1.25, 3e-5),
    (8192, 256, 20, 0.012, 12000, 1.0, 1e-5),
]

if __name__ == "__main__":
    out_tsv = os.path.join(os.path.dirname(__file__), "..", "artifacts", "results.tsv")
    rows = []
    for i, (dim, hidden, epochs, lr, n_train, cw, wd) in enumerate(CONFIGS):
        t0 = time.time()
        model, _ = train_model("mlp", dim, hidden, epochs, lr, seed=7, n_train=n_train,
                               weight_decay=wd, class_weight_ai=cw)
        path = f"/tmp/sweep_model_{i}.npz"
        size = save_model(model, path)
        sc = Scanner(path)
        dev = eval_split(sc, "dev", 1500, 555)
        # composite: recall penalized hard for clean FP above 1 percent gate
        score = dev["doc_recall"] - 5.0 * max(0.0, dev["clean_doc_fp_rate"] - 0.01) - 0.5 * dev["clean_doc_fp_rate"]
        row = {"config": i, "dim": dim, "hidden": hidden, "epochs": epochs, "lr": lr,
               "n_train": n_train, "cw": cw, "wd": wd, "size_bytes": size,
               "dev_recall": dev["doc_recall"], "dev_clean_fp": dev["clean_doc_fp_rate"],
               "dev_precision": dev["doc_precision"], "human_flagged": dev["human_flagged_rate"],
               "score": round(score, 4), "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        with open(out_tsv, "w") as f:
            f.write("\t".join(rows[0].keys()) + "\n")
            for r in rows:
                f.write("\t".join(str(v) for v in r.values()) + "\n")
    best = max(rows, key=lambda r: r["score"])
    print("BEST", json.dumps(best))
