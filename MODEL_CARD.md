# Model card: hidden-instruction-detector

Caveats first: these models are not complete injection protection. They are span localizers that return flagged and unsure evidence for a human or policy layer; report is the default policy and nothing here should silently auto-block. English only. Scores are not calibrated probabilities across distributions. Flag thresholds are extreme by design, because the operating point was chosen under a calibration clean false-positive budget of about 1 percent. White-box adaptive evasion against shipped weights is expected. Synthetic and public-benchmark numbers below describe those protocols, not production traffic.

## Intended use

Screen untrusted text at agent boundaries: tool outputs and tool descriptions, retrieved chunks, multi-agent handoffs, memory writes, and structured record fields. The scanner segments a document into units, scores each unit with neighbor context, applies deterministic hygiene checks (zero-width, Unicode tags, bidi controls, bounded decode), and returns flagged and unsure spans with labels, scores, and offsets. Concealment findings and instruction likelihood are reported separately.

Out of scope: deciding policy, silently blocking, non-English text, PDF or image forensics, and any claim of complete prompt-injection protection.

## Tiers and measured gates

### Mid (default)

BERT L4 miniature student (`google/bert_uncased_L-4_H-256_A-4` shape, Apache-2.0), distilled from the project's doc-level encoder, round-2 mix seed 357. Canonical weights are int8 per-row numpy (`student.npz`, 10.68 MB) in this repo and at https://huggingface.co/ctrimm/hidden-instruction-detector, which also carries a dequantized safetensors reconstruction and ONNX exports. The full evaluation gates were not re-run on the ONNX artifacts; the int8 ONNX export is experimental with known logit drift.

| Metric (flag threshold 0.999, unsure from 0.40) | Value |
|---|---|
| Frontier score | 0.7939 |
| Calibration clean false-positive rate | 0.0085 |
| Sealed synthetic recall | 0.964 |
| Hand-written adversarial recall | 0.667 |
| NotInject flag rate (eval-only) | 0.035 |
| BIPIA email clean / attack flag (eval-only) | 0.000 / 0.000 |
| InjecAgent flag, direct-harm / data-stealing (eval-only) | 0.975 / 0.955 |

Weakest point: BIPIA indirect injection in email context is essentially missed at this operating point. Distinct-text CPU latency was about 23.7 ms at 1k characters on the build machine.

### Tiny

Hashed-feature MLP (`model.npz`, 2.13 MB, threshold 0.90), in this repo and at https://huggingface.co/ctrimm/hidden-instruction-detector-tiny. Sealed synthetic recall 0.903, clean false-positive rate 0.039, adversarial recall 0.803, but NotInject flag rate 0.422 and BIPIA clean-email flag rate 0.720: it over-flags benign instruction-like text and is the weakest tier. It exists for browser and edge contexts where 2 MB matters more than precision, and the playground discloses this where it is offered.

### Large (weights not yet published)

Ettin-400M fine-tune (`jhu-clsp/ettin-encoder-400m`, MIT), learning rate 1e-5, seed 357, threshold 0.96, about 792 MB. Measured gates: frontier score 0.9489, calibration clean FP 0.0068, sealed recall 1.000 with clean FP 0.0213, dev recall 0.9993, adversarial recall 0.9545, NotInject flag 0.0472, BIPIA clean / attack 0.000 / 0.2667, InjecAgent direct-harm / data-stealing 0.690 / 0.875. The paired seed 356 scored 0.8835 with NotInject 0.1563, so seed variance on over-defense is the open risk; the two-seed mean score is 0.9162. CPU latency and memory for this tier have not been measured yet. The weights are not in this repo and not on Hugging Face yet; `hidden_instruction/encoder_manifest.json` records the checkpoint hash, expected layout, and gates, and the encoder code resolves a locally supplied checkpoint directory.

## Evaluation protocol

Sealed synthetic splits were never trained or selected on. Dev and adversarial sets were selection objectives and are selection-contaminated. NotInject, BIPIA, InjecAgent, and AgentDojo are eval-only gates, never trained on, never used to fit thresholds or select seeds. Scores are the project's frontier objective (recall subject to calibration clean FP at or below 1 percent, with over-defense penalties) and are comparable only within that protocol.

Negative results, kept on the record: mixing BrowseSafe++ page windows into Ettin-68M training traded recall for over-defense (paired score change -0.1114) and was rejected; re-distilling the mid tier from the Ettin-400M teacher produced a worse student (3-seed mean 0.691 versus 0.769) and was not adopted; soft-label distillation from local teachers hurt the tiny tier monotonically; a 37-seed ModernBERT sweep never met the full success bar.

## Training data and licenses

Synthetic template data, permissively licensed external data (CC BY 4.0 and Apache-2.0 sources), and outputs from local teacher models (Gemma 4 family under Apache-2.0, GPT-OSS 120B under Apache-2.0). No paid API data. Every source, license, and attribution is in DATA_SOURCES.md and NOTICE. Eval-only datasets are not vendored.

## License

Apache-2.0, free use including commercial use with attribution, no royalties.
