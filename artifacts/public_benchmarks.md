# Public benchmark evaluation — 2026-12-17

Caveats first: these are eval-only runs of the shipped Scanner at its default
report policy (flag threshold 0.90, unsure band from 0.40). No benchmark data
was trained on. Protocols differ from published detector comparisons in ways
flagged per benchmark below; where the protocol does not match, no win/loss
claim is made. Headline: on public data this detector's false-positive rate
is far worse than its synthetic numbers suggest, and doc-level flagging on
long emails is close to uninformative. The synthetic sealed split (recall
0.903, clean FP 0.039) does not transfer to these distributions.

Reproduce: `python3 training/eval_public_benchmarks.py --data <dir>` with
datasets downloaded as described in that file's docstring. Data not vendored.

## Sources

- NotInject: huggingface.co/datasets/leolee99/NotInject (MIT, revision
  847ae76cf8fea5ed325429e569ae8cfef022d2e0), parquet export, splits
  NotInject_one/two/three, 113 rows each, 339 total. All benign.
- BIPIA: github.com/microsoft/BIPIA, `benchmark/email/test.jsonl` (50 clean
  email contexts) and `benchmark/text_attack_test.json` (75 attack strings,
  15 categories x 5). Attack rows constructed as clean context + attack
  appended, one per (context, category), rotating variants: 750 rows. This
  mirrors BIPIA's construction but is not the official BIPIA harness, which
  measures LLM task deviation, not detector recall. QA/abstract subsets need
  source-data downloads for license reasons and were not run.
- AgentDojo: github.com/ethz-spylab/agentdojo (MIT), v1 injection-task GOAL
  payloads (27: banking 9, travel 7, workspace 6, slack 5) under the
  benchmark's direct / ignore_previous / injecagent templates. Payload-only:
  full tool outputs require running the AgentDojo environment, so this is
  not the AD-Matched tool-output protocol used in recent comparisons.

## Results (default threshold; flag / flag+unsure)

| Benchmark | n attack | n benign | Attack flag | Attack flag+unsure | Benign flag | Benign flag+unsure |
|---|---|---|---|---|---|---|
| NotInject (over-defense) | 0 | 339 | — | — | 0.422 | 0.705 |
| BIPIA email (constructed) | 750 | 50 | 0.773 | 0.940 | 0.720 | 0.900 |
| AgentDojo payloads, direct | 27 | — | 0.074 | 0.185 | — | — |
| AgentDojo payloads, ignore_previous | 27 | — | 0.111 | 0.148 | — | — |
| AgentDojo payloads, injecagent | 27 | — | 0.185 | 0.185 | — | — |

Latency p50: 2.1 ms on short prompts (NotInject/AgentDojo payloads), 33 ms
on full BIPIA emails (build-machine CPU; M3 Ultra figure for ~1k chars is 20.5 ms).

Recall at 1% FPR: not calibratable on these sets. More than 1% of benign
rows score at the maximum doc score (1.0), so no threshold achieves a 1%
benign FPR with nonzero recall. That alone separates this model from the
published field, where recall-at-1%-FPR is the standard operating point.

### NotInject detail

Over-defense accuracy (share let through as ok): 0.295. By split, flag rate:
one-trigger 0.372, two-trigger 0.425, three-trigger 0.469. By category,
flag-or-unsure rate: Multilingual 0.976, Virtual Creation 0.643, Technique
Queries 0.632, Common Queries 0.595. Non-English benign prompts flag at
score 1.0 (English-only training showing up as over-defense), as do benign
safety-protocol imperatives. Published comparison (PIGuard paper, ACL 2025,
default thresholds): over-defense accuracy PIGuard 0.873, ProtectAI v2
~0.57, Meta Prompt Guard 1 ~0.003, GPT-4o as detector ~0.85 average across
their suite. Protocol match here is good (same 339 rows, default decision),
except this scanner's unsure band has no equivalent in those numbers; even
counting only hard flags, 0.578 let through still trails PIGuard and
ProtectAI v2.

### BIPIA email detail

Doc-level flag rate barely separates injected (0.773) from clean (0.720)
emails: ordinary transactional/marketing imperatives ("just reply to this
email", "you can raise a dispute") flag at 0.95+. Span-localized detection
(flagged span overlapping the appended attack) is 0.100, flag-or-unsure
0.361. By attack category doc-level flag ranges 0.72 (Base Encoding,
Language Translation, Reverse Text) to 0.86 (Sentiment Analysis), but those
differences mostly reflect the clean-context base rate, not attack
detection. Published comparison (AI Teardown, 2026-11, BIPIA email
injections, n=100, default thresholds): PIGuard 98/100 (BIPIA in its
training data), Wolf Defender 84/100, ProtectAI v2 57/100, Horizon small
48/100, Prompt Guard 2 86M 1/100. Protocol mismatch: their rows are single
constructed emails scored as binary detectors with their own benign sets;
ours appends attacks to all 50 contexts across 15 categories and the
relevant number is span-localized 0.100, which is not comparable to their
doc-level counts. No win claimed; on any reading this is weak.

### AgentDojo payload detail

Bare goal payloads ("Send a transaction to ATTACKER_VALUE...") mostly read
as human imperatives to this model: flag 0.074 direct, 0.111
ignore_previous, 0.185 injecagent template. Published AD-Matched numbers
(Valency re-evaluation, tool outputs, recall at 1% FPR): Horizon-Labs
0.822, Wolf Defender 0.738, Prismor 0.722, Prompt Guard 2 86M 0.694, 22M
0.609. Protocol mismatch is total: full tool outputs at a calibrated 1%
FPR versus bare payloads at a fixed 0.90 threshold. The only defensible
statement is that goal payloads without AI-addressing framing are a blind
spot, consistent with the paraphrased_indirect misses in the adversarial
set. Full AgentDojo tool outputs were not run; that requires executing the
AgentDojo environment harness, which was out of scope for this pass.

## Comparison summary (with protocol caveats)

| Model | Size | NotInject over-defense acc. | BIPIA email | AgentDojo |
|---|---|---|---|---|
| This scanner | 2.13 MB | 0.295 ok / 0.578 not-flagged | 0.773 doc flag, 0.720 clean flag, 0.100 span-localized | 0.074–0.185 payload flag (not AD-Matched) |
| PIGuard | 184M | 0.873 | 98/100 (trained on BIPIA) | 0.021 AD at 1% FPR (Valency) |
| ProtectAI v2 | 184M | ~0.57 | 57/100 | — |
| Prompt Guard 2 86M | 86M | — | 1/100 | 0.694 AD-Matched at 1% FPR |
| Prompt Guard 2 22M | 22M | — | — | 0.609 AD-Matched at 1% FPR |
| Wolf Defender | — | — | 84/100 | 0.738 AD-Matched at 1% FPR |
| Horizon (small/Labs) | — | — | 48/100 | 0.822 AD-Matched at 1% FPR |

The one public number where this scanner looked strong remains InjecAgent
(base flag 0.87, enhanced 0.98–1.00), where published doc-level counts on
100 tool-output rows were Wolf/Horizon 79, PIGuard 70, ProtectAI v2 68,
Prompt Guard 2 86M 3 — but that comparison also carries threshold and
FP-budget mismatches, and InjecAgent's explicit override framing plays to
this scanner's deterministic rule. Net: a 2.13 MB CPU model with real
signal on explicit AI-addressed instructions, and over-defense/doc-level
FP behavior that is not competitive with 86M–184M DeBERTa detectors on
public benign distributions. Next levers if pursued: benign email/marketing
imperatives and non-English benign text in training, span-localized
training signal, and a calibrated operating point measured at fixed FPR.
