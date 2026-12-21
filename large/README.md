# Large tier — Ettin-400M seed 357

Caveats first: this is not complete injection protection. It is a pre-handoff gate for untrusted text entering an LLM/agent context, designed to report flagged/unsure spans with labels, scores, and evidence for a human or policy layer — not to silently auto-block. English only; non-English injections are unmeasured. White-box adaptive evasion against shipped weights is expected. Image/PDF-hidden text is out of scope.

Fine-tune of `jhu-clsp/ettin-encoder-400m` (MIT), lr 1e-5, seed 357, threshold 0.96, about 792 MB. Frontier score 0.9489, calibration FP 0.0068, sealed recall 1.000 / clean FP 0.0213, adversarial recall 0.9545, NotInject flag 0.0472, BIPIA clean / attack flag 0.000 / 0.2667 (indirect email injection remains weak), InjecAgent 0.690 / 0.875. Paired seed 356 scored 0.8835 with NotInject 0.1563; seed variance is the open risk. See `eval_results.json` and `scanner_config.json`.

## Reassemble the weights

GitHub rejects single files over 100 MB in git, so `model.safetensors` is split into 32 MiB parts in this directory. After cloning:

```sh
cat large/model.safetensors.part* > large/model.safetensors
sha256sum large/model.safetensors
# 8876d83d0a8e2f174d6fc4dfce3f6eb19c06f9d0c3930cdb73e8adf8737c2b8e
```

Per-part sizes and sha256 values are in `parts_manifest.json`. The full detector verdict also uses segmentation, neighbor context, hygiene, and flag/unsure thresholds from the source repo; raw pipeline scores alone misrepresent it. Apache-2.0 (see ../LICENSE and ../NOTICE); base model MIT.
