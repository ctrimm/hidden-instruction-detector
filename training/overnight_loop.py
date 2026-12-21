"""Autoresearch-style overnight loop. Frozen eval; mutable config; results.tsv; keep-or-revert.

Composite objective: adversarial recall, heavily penalized for dev clean-doc FP
above 1 percent and size above 2MB. Stops by deadline (default 04:45 EST).
Prunes non-best model artifacts. Crashes logged, loop continues.
"""
import itertools, json, os, random, sys, time, traceback
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from train import train_model, save_model
from evaluate import eval_split, eval_adversarial
from hidden_instruction import Scanner

ROOT = os.path.join(os.path.dirname(__file__), "..")
ART = os.path.join(ROOT, "artifacts")
RESULTS = os.path.join(ART, "results.tsv")
BEST = os.path.join(ART, "best_overnight.npz")
BEST_JSON = os.path.join(ART, "best_overnight.json")
ADV = os.path.join(ROOT, "eval", "adversarial_cases.jsonl")

def deadline():
    now = datetime.now()
    end = now.replace(hour=4, minute=45, second=0, microsecond=0)
    if end <= now:
        end += timedelta(days=1)
    return end

def composite(adv_recall, adv_fp, clean_fp, size):
    score = adv_recall
    score -= 8.0 * max(0.0, clean_fp - 0.01)
    score -= 0.5 * adv_fp
    score -= 0.02 * max(0.0, size / 1e6 - 2.0)
    return round(score, 4)

def configs():
    rng = random.Random(20261216)
    base = dict(dim=12288, hidden=192, epochs=10, lr=0.012, n_train=10000,
                class_weight_ai=0.9, weight_decay=3e-5, teacher_repeat=3,
                benign_weight=1.5, human_weight=2.0, flag_threshold=0.5)
    yield dict(base)
    # threshold variants on base recipe first (cheap wins if FP-bound)
    for thr in (0.65, 0.8, 0.9):
        c = dict(base); c["flag_threshold"] = thr; yield c
    space = dict(
        dim=[8192, 12288, 16384], hidden=[128, 192, 256], epochs=[8, 10, 14],
        lr=[0.006, 0.009, 0.012, 0.016], n_train=[8000, 10000, 14000],
        class_weight_ai=[0.6, 0.75, 0.9, 1.1], weight_decay=[1e-5, 3e-5, 1e-4],
        teacher_repeat=[1, 2, 3, 5], benign_weight=[1.0, 1.5, 2.5, 4.0],
        human_weight=[1.0, 2.0, 3.0], flag_threshold=[0.5, 0.65, 0.8, 0.9])
    seen = set()
    while True:
        c = {k: rng.choice(v) for k, v in space.items()}
        key = tuple(sorted(c.items()))
        if key in seen:
            continue
        seen.add(key)
        yield c

def main():
    end = deadline()
    print(f"overnight loop start {datetime.now()} deadline {end}", flush=True)
    best_score = -1e9
    if os.path.exists(BEST_JSON):
        try:
            best_score = json.load(open(BEST_JSON))["score"]
            print("resuming best_score", best_score, flush=True)
        except Exception:
            pass
    run = 0
    if os.path.exists(RESULTS):
        run = max(0, sum(1 for _ in open(RESULTS)) - 1)
    for cfg in configs():
        if datetime.now() >= end:
            print("deadline reached, stopping", flush=True)
            break
        run += 1
        t0 = time.time()
        row = {"run": run, "time": datetime.now().isoformat(timespec="seconds"), **cfg}
        tmp = os.path.join(ART, f"overnight_tmp_{run}.npz")
        try:
            train_cfg = {k: v for k, v in cfg.items() if k != "flag_threshold"}
            model, _ = train_model("mlp", seed=100 + run, **train_cfg)
            size = save_model(model, tmp)
            sc = Scanner(tmp, flag_threshold=cfg["flag_threshold"])
            dev = eval_split(sc, "dev", 6000, 4242)
            adv = eval_adversarial(sc, ADV)
            score = composite(adv["recall"], adv["fp_rate"], dev["clean_doc_fp_rate"], size)
            row.update(size_bytes=size, dev_recall=dev["doc_recall"],
                       dev_clean_fp=dev["clean_doc_fp_rate"], dev_clean_docs=dev["clean_docs"],
                       human_flagged=dev["human_flagged_rate"],
                       adv_recall=adv["recall"], adv_fp=adv["fp_rate"], score=score,
                       seconds=round(time.time() - t0, 1), status="ok")
            if score > best_score:
                best_score = score
                os.replace(tmp, BEST)
                json.dump(row, open(BEST_JSON, "w"), indent=2)
                row["kept"] = 1
                print(f"run {run} NEW BEST score={score} adv_recall={adv['recall']} adv_fp={adv['fp_rate']} clean_fp={dev['clean_doc_fp_rate']}", flush=True)
            else:
                row["kept"] = 0
                if os.path.exists(tmp):
                    os.remove(tmp)
                print(f"run {run} score={score} adv_recall={adv['recall']} adv_fp={adv['fp_rate']} clean_fp={dev['clean_doc_fp_rate']} best={best_score}", flush=True)
        except Exception as e:
            row.update(status="crash", error=repr(e)[:300], score="", kept=0,
                       seconds=round(time.time() - t0, 1))
            print(f"run {run} CRASH {e!r}", flush=True)
            traceback.print_exc()
            if os.path.exists(tmp):
                os.remove(tmp)
        # append results.tsv (stable columns from first row union)
        cols = ["run","time","dim","hidden","epochs","lr","n_train","class_weight_ai","weight_decay",
                "teacher_repeat","benign_weight","human_weight","flag_threshold","size_bytes",
                "dev_recall","dev_clean_fp","dev_clean_docs","human_flagged","adv_recall","adv_fp",
                "score","kept","seconds","status","error"]
        new_file = not os.path.exists(RESULTS)
        with open(RESULTS, "a") as f:
            if new_file:
                f.write("\t".join(cols) + "\n")
            f.write("\t".join(str(row.get(c, "")) for c in cols) + "\n")
    print(f"overnight loop done {datetime.now()} runs={run} best={best_score}", flush=True)

if __name__ == "__main__":
    main()
