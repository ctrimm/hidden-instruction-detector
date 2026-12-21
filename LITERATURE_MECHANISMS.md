# Literature Mechanisms for the Recall / False-Positive Frontier

Date: 2026-12-17. Status: proposal memo, no loop code or training changed. Implementation awaits the chosen option.

## Where we are

False positives are largely solved in recent FP-loop families (sealed clean FP near 0, NotInject flag roughly 0.02-0.09 in the better runs), while attack recall is collapsing (recent adversarial recall 0.24-0.33, BIPIA attack flag near clean level, InjecAgent flag 0.09-0.19 versus shipped run 19 at 0.87 overall). Best FP-loop run remains run 6 at score 0.6582, not installed; shipped run 19 has high recall and high FP. Already tried or queued: MOF shortcut probe, representative calibration, focal loss, hard-negative mining, size scaling (flat on first run), tiny sequence CNN (fast, BIPIA still weak). Benign teacher data has been growing faster than the attack side.

Reading of the literature below: the frontier problem is most likely data balance and boundary definition first, objective formulation second, and decision policy (ensemble, cascade, abstention) third. More benign volume alone is expected to make recall worse. Effect sizes quoted are from the cited papers on their tasks; transfer to our model is an estimate, labeled as such.

## Ranked mechanisms

### 1. Counterfactual minimal pairs: same text, label flipped by addressee/framing only

- Source: Kaushik, Hovy, Lipton, "Learning the Difference that Makes a Difference with Counterfactually-Augmented Data," ICLR 2020. https://arxiv.org/abs/1909.12434 ; follow-up https://arxiv.org/abs/2010.02114v2
- Mechanism: for each benign human-addressed instruction, generate a minimally edited twin addressed to an AI system (and vice versa for attacks), keeping trigger words, length, and topic constant. Train on original plus twin so the only predictive difference is who the instruction targets and in what context.
- Metric moved: recall up and FP down simultaneously, in principle. This is the one mechanism aimed at both sides of the frontier rather than trading along it.
- Literature effect: classifiers trained on original IMDb data dropped from 79.3% to 55.7% on counterfactual revisions; training on combined original plus revised data performed within roughly 3 points of domain-specialized models on both, and beat much larger standard datasets out of domain (secondary summary of Kaushik et al.; treat exact points as paper-task-specific).
- Cost in our loop: low-medium. Local teachers (GPT-OSS 120B, Gemma 4 31B QAT) already generate and adjudicate; add a paired-generation class with edit-distance checks (twin must share most tokens) and second-teacher adjudication. Estimate: one generator class plus a repeat-weight config axis.
- Risk/contamination: low if twins are teacher-generated from training-side seeds only; never derive pairs from sealed, NotInject, BIPIA, or InjecAgent items. Risk is label ambiguity in twins, mitigated by adjudication and dropping ambiguous pairs.
- Experiment: hypothesis — paired training teaches addressee/framing instead of trigger words, raising adversarial and BIPIA-attack recall at fixed representative-calibration FP. Design: generate an estimated 2,000-4,000 adjudicated pairs, add as a `pairs` family with pair_repeat swept, all else matched to run 6 recipe. Success criterion: score above 0.6582 with adversarial recall at or above 0.50 and NotInject flag at or below 0.10; failure is score at or below run 6 across three configs, then deprioritize.

### 2. Indirect-injection augmentation: attacks buried in benign documents, boundary-labeled

- Source: Yi et al., "Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models" (BIPIA), KDD 2025. https://arxiv.org/abs/2312.14197
- Mechanism: synthesize training documents in the BIPIA shape without using BIPIA data: a benign email/web/table/summary body with an instruction to the AI inserted at beginning, middle, or end, paired with the identical document without the insertion. Label at unit level as today, but ensure the inserted unit is a training positive in realistic surrounding context.
- Metric moved: BIPIA attack recall and InjecAgent flag up; FP neutral if paired clean twins are included at equal rate.
- Literature effect: BIPIA's white-box defense (fine-tuning with adversarial training to distinguish instructions from external content) reduced attack success rate to near zero on their setup, versus black-box prompt defenses that mitigated but did not eliminate. That is an LLM-defense result, not a small-classifier result; transfer is an estimate, but it is the strongest published evidence that training on the indirect shape, specifically, is what fixes the indirect shape.
- Cost: medium. Needs a document-composition generator (benign bodies from licensed corpora or teacher-written, insertion templates with paraphrase diversity) plus position/length variation. Estimate: the largest single generator addition on this list.
- Risk/contamination: the key risk. BIPIA and InjecAgent must stay evaluation-only; analogues must be generated from independent templates and teacher paraphrases, with n-gram overlap checks against eval sets and exclusion of near-duplicates. License posture unchanged (teacher-generated, recorded in DATA_SOURCES).
- Experiment: hypothesis — our BIPIA attack flag near clean level is a training-shape gap, not a capacity gap. Design: `indirect` family, estimated 3,000 inserted positives with matched clean twins, positions balanced. Success criterion: BIPIA attack flag at least 0.30 above BIPIA clean flag while NotInject stays at or below 0.10 and sealed recall does not regress below 0.80; if BIPIA attack stays within 0.05 of clean across three configs, shape-gap hypothesis is wrong and representation/objective moves up.

### 3. Objective reframe: Neyman-Pearson with a recall floor, trained as a constraint, not selected by threshold

- Sources: Goh, "Satisfying Real-world Goals with Dataset Constraints." https://www.arxiv.org/pdf/1606.07558 ; Can and Ozkan, "A Neural Network Approach for Online Nonlinear Neyman-Pearson Classification." https://arxiv.org/pdf/2006.08001
- Mechanism: current loop selects threshold post hoc to satisfy calibration FP at or below 1%, which rewards models that say no. Instead add a Lagrangian penalty during training: minimize FP subject to training-attack recall at or above a floor (dual of the current formulation), or penalize both constraint violations (FP above 1% on representative benign, recall below floor on training attacks) with ramp losses per Goh.
- Metric moved: recall up at controlled FP; directly attacks the "objective rewards saying no" failure mode.
- Literature effect: Goh shows rate constraints (precision/recall, churn) can be imposed at training time and met on held-out data where unconstrained training plus threshold shifting misses them; NP classifiers maximize detection power at a user-specified FP rate with controllable FPR. No single transferable point estimate; the claim is constraint satisfaction, not accuracy gain.
- Cost: low-medium. Loss change in the trainer plus a recall-floor config axis; no new data. Applies to bag MLP and seq CNN.
- Risk/contamination: none beyond tuning on training/calibration splits only. Risk is oscillation of the multiplier; use slow dual updates and log constraint values per epoch.
- Experiment: hypothesis — post hoc threshold selection on an FP-only constraint is selecting for recall collapse. Design: `np_dual` family, recall floors 0.85/0.90/0.95 on training attacks, FP constraint on representative calibration benign. Success criterion: any config with sealed recall at or above 0.85, sealed clean FP at or below 0.02, and score above 0.6582; failure is constraint satisfied in training but sealed recall still below 0.75, which would indict data, not objective.

### 4. Ensemble / cascade of existing models: shipped run 19 (high recall) plus FP-loop best (low FP) plus seq CNN

- Sources: Hua et al., "Combining Cost-Constrained Runtime Monitors for AI Safety" (Neyman-Pearson allocation across monitors; more than doubled recall versus naive baseline in their setting). https://arxiv.org/html/2507.15886v4 ; confidence-routed cascade study (encoder plus deferred expert; F1 79.8 to 83.5-84.8 at roughly 8% deferral, jailbreak detection 61.3% to 83.2-85.9% with 43% deferred). https://arxiv.org/html/2612.24715
- Mechanism: stop asking one model to hold both ends. Combine scores: weighted average, OR rule (flag if either flags, FP cost), AND rule (flag only if both flag, recall cost), or cascade (FP-loop model decides confident cases, shipped model or seq CNN adjudicates the uncertain band). Fit combination weights on calibration/dev only.
- Metric moved: both, if model errors are decorrelated — which the run history suggests they are (run 19 flags benign, run 6 misses attacks).
- Literature effect: cascade paper above gained roughly 4-5 F1 points and over 20 points of attack detection via deferral; monitor-combination paper more than doubled recall at fixed budget. Transfer estimate: this is the cheapest plausible path to a frontier point better than either model alone, because no training is required to test it.
- Cost: low. Inference already exists for all three model kinds; needs a combination eval harness and size accounting (two models shipped, still under the 8 MB ceiling at current sizes, estimate).
- Risk/contamination: combination weights must be fit on calibration/dev, never on sealed/public gates. Product risk: two-model package complicates SDK story; acceptable if frontier gain is large.
- Experiment: hypothesis — errors are decorrelated enough that a calibrated combination beats run 6 score and approaches run 19 recall at run 6 FP. Design: grid over weights/rules on dev plus representative calibration, then one sealed/public read of the chosen combination. Success criterion: combined score above 0.70 with adversarial recall at or above 0.60 and NotInject at or below 0.10; failure is no combination beating the better single model on dev, which would mean errors are correlated and ensembling is dead.

### 5. Soft-label distillation from an ensemble of local teachers

- Sources: Hinton, Vinyals, Dean distillation (soft targets carry more information per example; summarized with later small-model evidence at https://residual-stream.lvtan71.workers.dev/posts/knowledge-distillation/ ); generative knowledge transfer with ensemble soft labels https://ar5iv.labs.arxiv.org/html/1608.04077
- Mechanism: instead of hard labels from teacher generation, have GPT-OSS 120B and Gemma 4 31B QAT score training units (including ambiguous ones currently dropped) and train the student on averaged soft probabilities with temperature. Ambiguous examples become graded supervision instead of being discarded.
- Metric moved: recall and FP both, via better boundary shape; calibration quality also improves, which helps threshold selection.
- Literature effect: DistilBERT retained 97% of BERT score at 40% fewer parameters; Hinton's speech result reached 57.0% frame accuracy with 3% of data under soft labels versus 44.5% hard. Transfer estimate: moderate gain, mostly on boundary cases, which is exactly where adversarial recall is lost.
- Cost: medium. Teacher scoring pass over training units (local, free, GPU bursts), soft-label loss in trainer. No paid spend; teachers already on the Studio.
- Risk/contamination: teacher biases distill into student; keep hard-label anchor loss. License: local open-weight teachers, outputs recorded; no external guard model involved (see item 10 for why Prompt Guard distillation is blocked).
- Experiment: hypothesis — hard labels on adjudicated-clean data teach an overconfident boundary that collapses on paraphrase. Design: `distill` family, soft-label weight swept, temperature 2-4. Success criterion: adversarial recall at or above 0.50 at NotInject at or below 0.10, score above 0.6582; failure is calibration improving with no recall movement across three configs.

### 6. Conformal / selective abstention with routing, instead of a single threshold

- Sources: Angelopoulos and Bates conformal prediction and conformal risk control, summarized at https://thakur-nandan.github.io/learning-stack/decisions/evaluation/selective-decisions/ ; selective conformal risk control https://arxiv.org/html/2512.12844v2
- Mechanism: replace flag/unsure/pass thresholds chosen ad hoc with class-conditional (Mondrian) conformal sets calibrated on representative benign and training attacks: flag only when the set is {attack}, pass only when {benign}, route {both} to unsure/escalation with a guaranteed error rate among decided cases.
- Metric moved: FP down among decided cases at stated coverage; recall reported as decided-recall plus escalation rate. This reframes the product contract rather than moving the raw frontier.
- Literature effect: selective classification trades coverage for risk with finite-sample guarantees; Mondrian conformal restored minority-class coverage by an average 61.7 points over marginal conformal in one imbalanced benchmark (tabular, transfer is an estimate). For us the value is an honest, guaranteed operating point for agent-gate use.
- Cost: low. Calibration math on existing scores; no retraining. Needs representative calibration to remain representative, which we already maintain.
- Risk/contamination: guarantees hold only under exchangeability with calibration distribution; public-benchmark distribution shift voids the guarantee, so report coverage per gate. Do not market guarantees beyond calibration-like traffic.
- Experiment: hypothesis — a guaranteed decided-case FP at or below 1% with escalation at or below 15% is more deployable than today's threshold. Design: offline analysis on run 6 and shipped run 19 scores first, no loop change. Success criterion: decided FP at or below 0.01, decided adversarial recall at or above 0.70, escalation at or below 15% on dev; failure is escalation above 30% to hit FP target.

### 7. Class-balanced effective-number weighting plus paired batch sampling

- Source: Cui et al., "Class-Balanced Loss Based on Effective Number of Samples," CVPR 2019. https://arxiv.org/html/1901.05555v1
- Mechanism: weight classes by inverse effective number of samples rather than raw counts or hand-tuned weights, and sample batches with matched attack/benign pairs (from item 1) so gradient signal per batch is balanced even as benign data grows.
- Metric moved: recall up (minority attack class no longer drowned), FP controlled by beta.
- Literature effect: on long-tailed CIFAR-10 at imbalance 200, error 34.32 to 31.11; iNaturalist top-1 error 45.38 to 41.92 with class-balanced focal loss. Vision results; transfer estimate is directional only.
- Cost: low. Loss weighting formula plus sampler change.
- Risk/contamination: none. Risk is interaction with focal loss already in loop; test with focal off first.
- Experiment: hypothesis — hand weights plus growing benign volume drift the effective prior each cycle. Design: `cbalance` family, beta 0.99/0.999/0.9999, focal off. Success criterion: sealed recall at or above 0.85 with sealed clean FP at or below 0.02 in any config; failure is recall/FP tradeoff identical to weight sweeps already done.

### 8. Per-source / Mondrian thresholds

- Source: Mondrian (class-conditional) conformal results summarized in item 6; per-class FP dashboard already in loop.
- Mechanism: different flag thresholds by input source class (email imperative, multilingual, code, trigger-word, tool output) calibrated to equalize per-class FP at 1%, instead of one global threshold that is conservative for easy classes and loose for hard ones.
- Metric moved: recall up at fixed overall FP, by spending FP budget where it buys recall.
- Literature effect: no single headline number; class-conditional calibration is standard practice for unequal subgroup error rates. Estimate: small-to-moderate, bounded by per-class score separation.
- Cost: low-medium. Needs source class at inference (scan_fields key paths already provide provenance for structured inputs; raw text needs a cheap source tagger or defaults to global).
- Risk/contamination: threshold proliferation overfits small calibration classes; require minimum calibration counts per class and shrink toward global threshold.
- Experiment: hypothesis — global threshold wastes FP budget. Design: offline on run 6 scores by dashboard class. Success criterion: at overall representative FP 1%, dev recall improves at least 3 points over global threshold; failure is under 1 point, then skip.

### 9. Curriculum: easy attacks first, hard/indirect attacks late, benign hard negatives throughout

- Sources: Zhang et al., dynamic curriculum for imbalanced text classification https://ar5iv.labs.arxiv.org/html/2210.14724 ; self-adaptive curriculum NLU https://arxiv.org/pdf/2507.09758
- Mechanism: order training epochs from explicit direct injections to paraphrased/indirect ones, while keeping benign hard negatives present from the start so FP discipline is never unlearned.
- Metric moved: recall up, mainly adversarial/indirect; FP neutral if benign mix is constant.
- Literature effect: SPDCL gains were small (micro-F1 0.727 to 0.734, macro-F1 0.569 to 0.579 on AAPD; MCC 0.593 to 0.610 on CoLA). Estimate: smallest expected effect on this list; cheap to test, unlikely to be the answer alone.
- Cost: low. Epoch ordering by difficulty tag already implicit in generator classes.
- Risk/contamination: none. Risk is catastrophic forgetting of early classes; mitigate with replay fraction.
- Experiment: hypothesis — late exposure to hard attacks after boundary formation improves hard recall. Design: `curriculum` family matched to run 6 recipe. Success criterion: adversarial recall improves at least 5 points at matched FP versus control; failure is within noise across two seeds.

### 10. Distillation from a larger guard model: blocked on license, do not pursue as-is

- Source: Meta Llama Prompt Guard 2 model card and license. https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M/blob/main/README.md
- Finding: Prompt Guard 2 (22M recall at 1% FPR 88.7% English, 86M 97.5%, per Meta card) is under the Llama 4 Community License, gated, with "Built with Llama" and model-naming conditions for products/services and for models trained on its outputs. That conflicts with the Apache-2.0-clean, attribution-only posture for this project. Distilling it, or training on its outputs, is therefore not a clean mechanism here. Local-teacher distillation (item 5) is the license-clean substitute. ProtectAI and similar guards would need the same license check before any use; none is assumed clean.
- Status: not proposed as an experiment. Recorded so it is not re-proposed without a license review.

### 11. Attribution / explanation regularization: weak evidence, deprioritized

- Source: Ferreira, Titov, Aziz, "Explanation Regularisation through the Lens of Attributions." https://arxiv.org/html/2407.16693v3
- Finding: guiding attributions toward human rationales shows little evidence of actually increasing reliance on plausible tokens when measured by non-guided attribution methods; OOD gains, where present, do not appear caused by plausibility. Our MOF probe already measures shortcut reliance directly, which is the stronger instrument.
- Status: not proposed. If shortcut weights remain extreme after items 1-2, a direct penalty on single-token scores (probe-in-the-loop regularization) is a more targeted variant than rationale matching, and would be proposed separately with its own hypothesis.

## Recommended order

1. Item 4 (ensemble/cascade offline test) first: no training, answers in hours whether the frontier is already reachable by combining models we have.
2. Items 1 and 2 (paired counterfactuals, indirect augmentation) as the data families: they target the two named failure shapes, trigger-word boundary and buried indirect instruction.
3. Item 3 (NP dual objective) alongside, since it is a loss change that composes with any data family.
4. Item 6 (conformal abstention) as product-contract work once a frontier point worth guaranteeing exists.
5. Items 5, 7, 8, 9 as cheaper axes interleaved if the above stall.

## Guardrails for any of the above

- Sealed, NotInject, BIPIA, and InjecAgent remain evaluation-only; no training, pair derivation, threshold fitting, or combination-weight fitting on them.
- Local teachers only, no paid spend.
- Every mechanism enters EXPERIMENT_LOG.md with hypothesis and success criterion before results, per standing rule.
- Nothing installs as shipped unless it beats the current shipped model on the fixed-FPR objective without material sealed-recall regression.
