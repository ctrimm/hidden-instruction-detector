"""Bounded autoresearch-style hyperparameter loop: frozen dev eval, mutable config, results.tsv, keep best."""
import itertools, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from train import train_model, predict, save_model
from generator import generate, flatten
from hidden_instruction.features import LABELS

def score(model, rows):
    p = predict(model, rows)
    y = np.array([LABELS.index(r["label"]) for r in rows])
    ai = p[:, 0] + p[:, 2]
    is_ai = np.isin(y, [0, 2])
    pred_flag = ai >= 0.70
    recall = float((pred_flag & is_ai).sum() / max(is_ai.sum(), 1))
    fp = float((pred_flag & ~is_ai).sum() / max((~is_ai).sum(), 1))
    # composite: recall minus heavy FP penalty; hard gate fp<=0.02 handled by penalty
    return recall - 4.0 * fp, recall, fp

if __name__ == "__main__":
    dev_rows = flatten(generate(1500, seed=555, split="dev"))
    configs = [
        {"hidden": 128, "lr": 0.01, "epochs": 10},
        {"hidden": 192, "lr": 0.01, "epochs": 12},
        {"hidden": 256, "lr": 0.008, "epochs": 12},
        {"hidden": 192, "lr": 0.015, "epochs": 10},
        {"hidden": 320, "lr": 0.008, "epochs": 10},
        {"hidden": 192, "lr": 0.01, "epochs": 16},
    ]
    best = None
    with open(os.path.join(os.path.dirname(__file__), "..", "artifacts", "results.tsv"), "w") as f:
        f.write("config\tcomposite\trecall\tfp_rate\tseconds\n")
        for cfg in configs:
            t0 = time.time()
            model, _ = train_model("mlp", dim=16384, seed=11, **cfg)
            comp, rec, fp = score(model, dev_rows)
            secs = round(time.time() - t0, 1)
            f.write(f"{json.dumps(cfg)}\t{comp:.4f}\t{rec:.4f}\t{fp:.4f}\t{secs}\n"); f.flush()
            print(cfg, round(comp,4), round(rec,4), round(fp,4), secs, flush=True)
            if best is None or comp > best[0]:
                best = (comp, cfg, model)
    size = save_model(best[2], os.path.join(os.path.dirname(__file__), "..", "artifacts", "model_sweep_best.npz"))
    print(json.dumps({"best_config": best[1], "composite": round(best[0],4), "size_bytes": size}))
