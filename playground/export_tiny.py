#!/usr/bin/env python3
"""Export tiny tier weights for the static Space from hf-staging/tiny/model.npz.

Writes tiny-emb.bin (int8 embedding matrix, row-major 16384x256) and
tiny-weights.json (meta/scales, biases, struct/out weights as int8 values).
Generated files are gitignored; rerun after any tiny-tier change.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "tiny", "model.npz")


def main():
    data = np.load(SRC, allow_pickle=False)
    data["emb"].astype(np.int8).tofile(os.path.join(HERE, "tiny-emb.bin"))
    weights = {
        "meta": json.loads(str(data["meta"])),
        "emb_bias": data["emb_bias"].astype(float).tolist(),
        "struct_w": data["struct_w"].astype(int).tolist(),
        "out_w": data["out_w"].astype(int).tolist(),
        "out_b": data["out_b"].astype(float).tolist(),
    }
    with open(os.path.join(HERE, "tiny-weights.json"), "w") as f:
        json.dump(weights, f, separators=(",", ":"))
    print("wrote tiny-emb.bin + tiny-weights.json")


if __name__ == "__main__":
    main()
