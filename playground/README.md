---
title: Hidden-instruction detector playground
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Small hidden-instruction detector, runs in your browser
---

# Hidden-instruction detector playground

A small detector for text that carries instructions aimed at an AI system
rather than at a human reader: poisoned tool results, memory writes, MCP
tool descriptions, retrieved-document chunks, agent handoffs. It segments
the text, scores each unit (instruction-to-AI, instruction-to-human,
encoded payload, quoted/example, benign), and reports flagged and unsure
spans with a separate hygiene layer (zero-width characters, bidi controls,
unicode tag characters, homoglyphs, encoded payloads).

This is a static Space: both tiers run entirely in your browser. The mid
tier loads its ONNX export from
[ctrimm/hidden-instruction-detector](https://huggingface.co/ctrimm/hidden-instruction-detector)
via transformers.js; the tiny tier is a JavaScript port of the
hashed-feature MLP from
[ctrimm/hidden-instruction-detector-tiny](https://huggingface.co/ctrimm/hidden-instruction-detector-tiny)
(weights in `tiny-emb.bin` + `tiny-weights.json`, logic in `scanner.js`).
Text you paste is never sent anywhere.

## Caveats first

- Not complete injection protection. This is one small gate before an
  LLM/agent handoff, not a guarantee. An OK verdict means nothing crossed
  the threshold, not that the text is safe.
- Report, don't block. The scanner reports flagged/unsure spans and can
  preview a stripped version; it never silently blocks.
- Numbers behind these tiers come from synthetic and public-benchmark
  evaluation and are scoped accordingly. Indirect-injection coverage
  (BIPIA-style) is weak for the mid tier (BIPIA attack flag rate 0.000).
  The tiny tier is the weakest and has a high false-positive rate on hard
  negatives (NotInject flag rate 0.422) at its operating point.
- Flag thresholds are extreme by design (mid 0.999, tiny 0.90): they are
  measured low-false-positive operating points, with an unsure/abstention
  band below them. Lowering the slider in the playground raises false
  positives quickly.
- The mid fp32 ONNX artifact matches the reference numpy scanner's logits
  to about 1e-5 on the demo cases; the optional int8 ONNX is experimental
  (known logit drift, full gates not re-run). The transformers.js
  tokenizer may tokenize obfuscated Unicode slightly differently from the
  numpy reference; the hygiene layer reports those characters separately.

## Tiers in this Space

| Tier | Size | Inference | Default flag threshold |
| --- | --- | --- | --- |
| Mid student (default) | 10.68 MB int8 canonical; fp32 ONNX about 45 MB in browser | transformers.js (WASM) | 0.999 |
| Tiny | 2.13 MB | JavaScript hashed-feature MLP | 0.90 |

## Privacy

Static Space, no server: text stays in your browser. Model weights
download once and are cached by the browser. Preset examples are
synthetic.

## License

Apache-2.0. See LICENSE and NOTICE for attribution, including training
data sources. Source repo:
https://github.com/ctrimm/hidden-instruction-detector
