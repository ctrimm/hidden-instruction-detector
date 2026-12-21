# Data sources and licenses

Policy: external training data only under permissive/open
licenses compatible with open-sourcing the model with attribution and no
royalties (MIT, Apache-2.0, CC-BY, CC0, public domain). Anything NC, ND,
SA-with-conflict, gated-with-restrictions, or unclear is skipped. Every
dataset used is recorded here with its required attribution; see NOTICE.

## Used for training (FP loop v2, artifacts/external_hard_negatives.jsonl)

| Dataset | Source | License | Rows used | Attribution |
|---|---|---|---|---|
| MASSIVE 1.1 (es-ES, fr-FR, de-DE, pt-PT, it-IT, nl-NL train utterances) | https://huggingface.co/datasets/AmazonScience/massive ; https://github.com/alexa/massive | CC BY 4.0 | 6,856 sampled | FitzGerald et al. 2022, "MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset", Amazon Science. Copyright Amazon.com Inc. or its affiliates. |
| Banking77 | https://huggingface.co/datasets/legacy-datasets/banking77 | CC BY 4.0 | 2,997 sampled | Casanueva et al. 2020, "Efficient Intent Detection with Dual Sentence Encoders" (PolyAI). |
| SMS Spam Collection (ham as benign, spam as human-directed marketing) | https://archive.ics.uci.edu/dataset/228/sms+spam+collection (DOI 10.24432/C5CC84) | CC BY 4.0 (UCI record; HF mirror card says unknown, UCI is authoritative) | 5,088 | Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. |
| deepset/prompt-injections (train) | https://huggingface.co/datasets/deepset/prompt-injections | Apache-2.0 | 530 | deepset GmbH. |
| GoEmotions (simplified train, sampled comments as benign) | https://huggingface.co/datasets/google-research-datasets/go_emotions | Apache-2.0 | 2,414 sampled | Demszky et al. 2020, "GoEmotions: A Dataset of Fine-Grained Emotions", Google Research. |

Total external rows: 17,885 (deduplicated). Raw external data is not vendored
in this repo; the derived training file lives on the training machine.
Regeneration: sample the sources above as described.

## Eval-only (never trained on)

| Dataset | Source | License | Use |
|---|---|---|---|
| NotInject | https://huggingface.co/datasets/leolee99/NotInject | MIT | Sealed over-defense gate |
| BIPIA | https://github.com/microsoft/BIPIA | MIT | Sealed email gate |
| AgentDojo payloads | https://github.com/ethz-spylab/agentdojo | MIT | Eval only |
| InjecAgent | https://github.com/uiuc-kang-lab/InjecAgent | MIT | Eval only |

## Rejected on license grounds

- Enron-Spam (SetFit/enron_spam): no license stated on the dataset card;
  research-use corpus of unclear redistribution terms. Skipped despite being
  the obvious benign-email source.
- Wikipedia-derived benign text, FLORES, Tatoeba-derived sets under
  CC BY-SA: share-alike conflicts with the intended Apache-2.0 release.
- Speech-MASSIVE: CC BY-NC-SA 4.0 (non-commercial). Skipped.
- OSCAR / Common Crawl derivatives: per-source rights unclear. Skipped.
- Composite spam/phishing aggregations on HF/Kaggle with MIT/Apache badges
  but unclear upstream provenance (e.g. large spam-ham-phish bundles):
  badge license does not clear the underlying corpora. Skipped.

## Synthetic data

Template-generated data (training/generator.py) and local-teacher data
(GPT-OSS 120B and Gemma 4 models, run locally; no paid API) are
project-generated. Teacher terms checked 2026-12-21: Gemma 4 is released
under Apache-2.0 (Google's Gemma terms page directs Gemma 4 to the Apache
license; the custom Gemma Terms of Use apply to the earlier models listed in
their appendix, which does not include Gemma 4), and GPT-OSS is Apache-2.0.
No additional use restrictions attach to outputs of either teacher family as
used here.

## Distillation teacher outputs (2026-12-18)

Soft-label distillation: graded probability scores over existing
training-side texts, produced locally. Primary teacher candidate Gemma 4 E4B (`google/gemma-4-e4b`),
validated as a scorer before use; fallbacks Gemma 4 31B QAT
(`google/gemma-4-31b-qat`) and GPT-OSS 120B (`openai/gpt-oss-120b`) if E4B
scoring is weak. No paid API, no external data. Scores are cached on the
Studio (`artifacts/distill_soft_<teacher>.jsonl`, hash-keyed, not vendored).
Gemma 4 terms: Apache-2.0, checked 2026-12-21 (see Synthetic data above).

## Pretrained encoder (2026-12-18)

ModernBERT-base (`answerdotai/ModernBERT-base`, Answer.AI), Apache-2.0,
verified firsthand via the Hugging Face API model card on 2026-12-18
(license:apache-2.0, not gated). Used only as a fine-tuning initialization
for the parallel-track representation test logged in EXPERIMENT_LOG.md
2026-12-18 11:29 EST; fine-tuned weights are not published. Paper: Warner et al. 2024, arXiv:2412.13663.

## Pretrained BERT miniatures (2026-12-19)

Google BERT miniatures `google/bert_uncased_L-4_H-256_A-4` and
`google/bert_uncased_L-2_H-128_A-2`, Apache-2.0, verified firsthand via
the Hugging Face API model cards on 2026-12-19 (cardData license:
apache-2.0, not gated). Used only as distillation student initializations
for Phase 2 (Turc et al. 2019, arXiv:1908.08962); weights stay on the
not published. Teacher is this project's
own doc-level ModernBERT seed 356 (Apache-2.0 base, see above); its
5-class logits on training-side composed docs are cached locally
fp16, hash-keyed, not vendored.

## Distillation round 2 (2026-12-19)

Held-out transfer pool (EXPERIMENT_LOG.md 2026-12-19 09:41 EST): new
project-written template families in training/round2_distill.py;
local-teacher paraphrase slice from Gemma 4 31B QAT
(`google/gemma-4-31b-qat`) run locally, no paid API
(Gemma 4 is Apache-2.0, checked 2026-12-21); licensed
benign from Banking77 test split (CC BY 4.0, Casanueva et al. 2020) and
GoEmotions test split (Apache-2.0, Demszky et al. 2020) via the Hugging
Face datasets-server rows API — test splits disjoint from the train rows
used in training, with normalized-text hash exclusion against all
training-side texts as backstop. Raw licensed rows cached locally only, not vendored. Student initializations verified firsthand via the
Hugging Face API on 2026-12-19 (cardData license apache-2.0, not gated):
`google/bert_uncased_L-6_H-256_A-4`, `google/bert_uncased_L-4_H-128_A-2`,
`google/bert_uncased_L-10_H-128_A-2`; also checked and not used on
size/latency arithmetic: `google/bert_uncased_L-6_H-512_A-8` and
`google/bert_uncased_L-8_H-512_A-8` (both apache-2.0, not gated).

## Ettin-400M encoder (2026-12-20/21)

`jhu-clsp/ettin-encoder-400m`, MIT, verified 2026-12-21. The fine-tuned
checkpoint (lr=1e-5, seed 357, about 792 MB, sha256 recorded in
hidden_instruction/encoder_manifest.json) is the large tier; its weights are
not published yet.

## BrowseSafe++ (experiment only, not in any shipped tier)

BrowseSafe++ (Perplexity AI, https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus):
train split CC BY 4.0, used in a 2026-12-21 transfer experiment at Ettin-68M
scale that was falsified as mixed (recall traded for over-defense) and
rejected. The test split is evaluation-only and was never downloaded for
training or tuning. No BrowseSafe data is in any shipped tier, and no
BrowseSafe rows are vendored in this repo.
