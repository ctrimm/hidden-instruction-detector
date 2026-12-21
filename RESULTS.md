# Results

Caveats first: sealed, dev, and adversarial numbers describe synthetic and hand-written distributions, not production traffic. Dev and adversarial were selection objectives, so they are selection-contaminated; the sealed split was never trained or selected on. NotInject, BIPIA, InjecAgent, and AgentDojo are eval-only gates, never trained on and never used to fit thresholds or select seeds. Frontier scores are the project objective (recall subject to calibration clean false-positive rate at or below 1 percent, with over-defense penalties) and are comparable only within that protocol. Underlying result files are in `artifacts/`.

## Shipped tiers

| Tier | Score | Threshold | Calib clean FP | Sealed recall | Adversarial recall | NotInject flag | BIPIA clean/attack | InjecAgent dh/ds | Size |
|---|---|---|---|---|---|---|---|---|---|
| Mid: BERT L4 student, round-2 mix seed 357 (default) | 0.7939 | 0.999 | 0.0085 | 0.964 | 0.667 | 0.035 | 0.000 / 0.000 | 0.975 / 0.955 | 10.68 MB int8 |
| Tiny: hashed-feature MLP, overnight sweep run 19 | - | 0.90 | - | 0.903 | 0.803 | 0.422 | 0.720 / 0.773 | 0.87 overall | 2.13 MB int8 |
| Large: Ettin-400M fine-tune, lr 1e-5 seed 357 (weights in `large/`, split parts) | 0.9489 | 0.96 | 0.0068 | 1.000 | 0.9545 | 0.0472 | 0.000 / 0.2667 | 0.690 / 0.875 | about 792 MB |

Large-tier seed variance is the open risk: the paired seed 356 scored 0.8835 with NotInject flag 0.1563, against seed 357 at 0.9489 and 0.0472. Two-seed mean score 0.9162. Large CPU latency and memory are unmeasured.

## How the tiers got here

- Tiny first: an overnight sweep produced run 19 (sealed recall 0.903), but public benchmarks showed the synthetic numbers did not transfer to benign distributions (NotInject flag 0.422, BIPIA clean flag 0.720). A false-positive-focused loop ran 88 candidates; each fixed one side and regressed another, and none was installed. The loop was stopped for plateau.
- Encoder track: a doc-level noisy-or objective over ModernBERT-base transformed recall under the 1 percent calibration FP budget (seed 356: score 0.8303, NotInject 0.059, adversarial 0.803). A 37-seed sweep never met the full success bar (score above 0.8570, NotInject at or below 0.06, calibration FP at or below 1 percent); the best seed scored 0.8751 with NotInject 0.0767.
- Mid distillation: distilling the doc-level encoder into a BERT L4 miniature first failed its bar (3-seed mean 0.691), then a round-2 mix recipe cleared it (mean 0.769) and seed 357 was installed as the default tier.
- Ettin ladder: Ettin-68M replicated at mean 0.8817 and beat a ModernBERT control on both seeds; Ettin-400M at learning rate 2e-5 collapsed on one seed, and at 1e-5 became the large tier above.

## Negative results

- BrowseSafe++ transfer (Ettin-68M, 12 paired runs): mixing BrowseSafe page windows into training traded recall for over-defense, paired score change -0.1114, and a ranking-loss variant changed nothing material. Rejected; BrowseSafe data is in no shipped tier, and its test split was never used for training or tuning.
- Re-distilling mid from the Ettin-400M teacher: 3-seed mean 0.691 against 0.769 for the current recipe, below the pre-registered failure bar. Not adopted; the mid tier is unchanged.
- Binary soft-label distillation from local teachers into the tiny tier hurt monotonically. Nothing installed.
- A cascade design and several calibration variants were measured and not adopted; see the result files in `artifacts/`.

## Reading these numbers

The mid tier's BIPIA attack flag rate of 0.000 means indirect attacks embedded in email context are mostly missed at its operating point, even while InjecAgent flag rates are high. The tiny tier's public-benchmark flag rates mean it cries wolf on benign instruction-like text. Neither number is hidden because the gap between synthetic recall and public-benchmark behavior is the central finding of the project so far: a detector for hidden instructions is mostly a false-positive problem.
