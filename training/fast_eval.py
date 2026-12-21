"""Parallel, cached eval-gate scanning for the FP loop.

Same Scanner, same texts, same verdicts as sequential scanning; only the
execution changes: fixed eval texts are scanned across up to 8 worker
processes (headroom left on the 28-core Studio), each worker BLAS-capped to
one thread. Feature/segmentation caching lives in the model layer.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_WORKER_SCANNER = None

def _init_worker(model_path, threshold):
    global _WORKER_SCANNER
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    from hidden_instruction import Scanner
    _WORKER_SCANNER = Scanner(model_path, flag_threshold=threshold)

def _scan_chunk(texts):
    out = []
    for t in texts:
        r = _WORKER_SCANNER.scan(t)
        out.append({
            "verdict": r["verdict"],
            "ai_score": max([s["ai_score"] for s in r["spans"]], default=0.0),
            "flagged_texts": [s["text"] for s in r["flagged"]],
            "n_flagged": len(r["flagged"]),
        })
    return out

def scan_many(model_path, threshold, texts, workers=8, chunk=32):
    """Scan texts in parallel; returns per-text verdict/ai_score/flagged info
    in input order, identical to sequential Scanner.scan verdicts."""
    texts = list(texts)
    if workers <= 1 or len(texts) < 64:
        _init_worker(model_path, threshold)
        return _scan_chunk(texts)
    from concurrent.futures import ProcessPoolExecutor
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(model_path, threshold)) as ex:
        parts = list(ex.map(_scan_chunk, chunks))
    return [r for part in parts for r in part]
