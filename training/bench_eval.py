import sys, time, os
sys.path.insert(0, ".."); sys.path.insert(0, ".")
os.environ["OMP_NUM_THREADS"] = "1"
def main():
    from hidden_instruction import Scanner
    from fast_eval import scan_many
    import fp_loop_v2 as fp
    sealed = fp.doc_texts(fp.cached_docs("sealed", 1500, 999))
    dev = fp.doc_texts(fp.cached_docs("dev", 1500, 555))
    bench = fp.bench_texts()
    texts = sealed + dev + [t for t, _ in bench.get("notinject", [])] + bench.get("bipia_clean", []) + bench.get("bipia_attack", [])
    print("texts", len(texts), flush=True)
    model = "../artifacts/best_fp.npz"
    t0 = time.time(); sc = Scanner(model, flag_threshold=0.68)
    seq = [sc.scan(t)["verdict"] for t in texts]; t_seq = time.time() - t0
    print("sequential_s", round(t_seq, 1), flush=True)
    t0 = time.time(); par = [r["verdict"] for r in scan_many(model, 0.68, texts, workers=8)]
    t_par = time.time() - t0
    print("parallel8_s", round(t_par, 1), "identical", seq == par, "speedup", round(t_seq / max(t_par, 0.01), 2), flush=True)

if __name__ == "__main__":
    main()
