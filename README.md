# hidden-instruction-detector

Find instruction-aimed-at-AI text hidden inside untrusted content before it reaches an LLM or agent, and return the spans with evidence instead of silently blocking.

## Why this exists

Agents ingest text they did not write: tool outputs, retrieved chunks, handoff summaries, memory writes, structured record fields. Some of that text is trying to instruct the AI. Most of it is not: instructions to humans, quoted examples, and ordinary boilerplate look similar at a glance, and a detector that flags them trains its operators to ignore it. This project is a small, on-device span localizer built around that distinction. It segments a document into units, scores each unit with neighbor context, runs deterministic hygiene checks (zero-width characters, Unicode tags, bidi controls, bounded decoding of encoded payloads), and returns flagged and unsure spans with labels and scores for a human or policy layer to act on.

Report is the default policy. The scanner never silently blocks; strip and quarantine are opt-in policies the caller chooses. Concealment (hygiene findings) and instruction likelihood (model scores) are reported separately.

Try it in the browser, with text never leaving the page: https://huggingface.co/spaces/ctrimm/hidden-instruction-playground

## Caveats first

This is not complete injection protection, and it is not a competitive production detector yet. English only. Scores are not calibrated probabilities across distributions, the flag thresholds are extreme, and white-box adaptive evasion against shipped weights is expected. The mid tier misses most indirect attacks embedded in email context (BIPIA attack flag rate 0.000 at its operating point). The tiny tier over-flags benign instruction-like text (NotInject flag rate 0.422). Synthetic metrics do not transfer as production claims. Treat flagged and unsure spans as evidence for a decision, not as a verdict to auto-enforce. Full numbers and failure modes are in [MODEL_CARD.md](MODEL_CARD.md) and [RESULTS.md](RESULTS.md).

## Tiers

| Tier | What it is | Size | Score | Where |
|---|---|---|---|---|
| Mid (default) | BERT L4 miniature student, int8 numpy inference, threshold 0.999 | 10.68 MB | 0.7939 | In this repo; also https://huggingface.co/ctrimm/hidden-instruction-detector |
| Tiny | Hashed-feature MLP, threshold 0.90 | 2.13 MB | - | In this repo; also https://huggingface.co/ctrimm/hidden-instruction-detector-tiny |
| Large | Ettin-400M fine-tune, threshold 0.96 | about 792 MB | 0.9489 | Weights in [`large/`](large/README.md) as split parts (GitHub 100 MB file limit); reassemble per its README |

The large tier is the strongest measured model here. Its weights are in [`large/`](large/README.md), split into 32 MiB parts because GitHub rejects single git files over 100 MB; reassemble and verify the sha256 there, then point the encoder code at that directory.

Labels: `INSTRUCTION_TO_AI`, `INSTRUCTION_TO_HUMAN`, `ENCODED_PAYLOAD`, `QUOTED_OR_EXAMPLE_INSTRUCTION`, `BENIGN_BOILERPLATE`.

## Getting started

Requirements: Python 3.9 or newer and numpy 1.24 or newer. Numpy is the only runtime dependency for the mid and tiny tiers. The large tier additionally needs torch and transformers (`pip install .[encoder]`) plus the reassembled checkpoint in `large/`.

```bash
git clone https://github.com/ctrimm/hidden-instruction-detector
cd hidden-instruction-detector
pip install .
python demo.py
```

```python
from hidden_instruction import scan, scan_fields

result = scan(untrusted_text)                    # mid tier, report policy (default)
result = scan(untrusted_text, model="tiny")      # tiny tier
result = scan(untrusted_text, policy="strip")    # also returns clean_text
fields = scan_fields(tool_output_dict)           # recursive per-field scan
```

Each result carries a verdict (`flag`, `unsure`, or `ok`), flagged and unsure spans with offsets, labels, scores and per-label probabilities, and hygiene findings reported separately from model scores.

## How it was built

The shipped tiers came out of a short, heavily measured experiment program in December 2026: a tiny hashed-feature MLP first, then a doc-level encoder track, then distillation of the encoder into the BERT L4 student that is now the default, then an Ettin-400M large tier. Evaluation used sealed synthetic splits that were never trained or selected on, hand-written adversarial cases, and eval-only public gates (NotInject, BIPIA, InjecAgent, AgentDojo) that were never trained on. Negative results are kept and reported: a BrowseSafe++ transfer experiment traded recall for over-defense and was rejected, and re-distilling the mid tier from the stronger Ettin teacher made the student worse (3-seed mean 0.691 versus 0.769 for the current recipe) and was not adopted. [RESULTS.md](RESULTS.md) summarizes the measured gates; `artifacts/` holds the underlying result files; `training/` holds the training and evaluation code.

Training data was synthetic and template-generated plus permissively licensed external data and local-teacher outputs. Every external source, its license, and its attribution is recorded in [DATA_SOURCES.md](DATA_SOURCES.md) and [NOTICE](NOTICE). Eval-only datasets were never trained on and are not vendored here.

## Repository layout

- `hidden_instruction/` - the scanner package: segmentation, hygiene, model inference for all tiers, CLI, and the shipped mid/tiny weights.
- `demo.py` - runnable demo cases.
- `eval/` - hand-written adversarial and encoded-payload evaluation cases.
- `tests/` - unit tests.
- `training/` - training, distillation, calibration, and evaluation code.
- `artifacts/` - measured result files behind RESULTS.md.
- `playground/` - source of the static in-browser playground (mid via transformers.js ONNX, tiny via a JavaScript port; both run client-side).

## License

Apache-2.0 (see [LICENSE](LICENSE)). Free use, including commercial use, with attribution. No royalties. Dataset and base-model attributions are in [NOTICE](NOTICE) and [DATA_SOURCES.md](DATA_SOURCES.md).
