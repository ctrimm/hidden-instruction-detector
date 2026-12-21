"""Encoder (large) tier: Ettin-400M doc-level fine-tune, lr=1e-5 seed 357.

Large tier swapped 2026-12-21 from ModernBERT doc-level seed 356
(score 0.8303) to Ettin-400M lr=1e-5 seed 357 (score 0.9489, calib FP
0.0068, NotInject 0.0472, adversarial 0.9545; paired seed 356 mean
0.9162). Checkpoint and results verified against the recorded sha256
2026-12-21; model.safetensors sha256 verified exact match
(8876d83d..., 791,690,954 bytes). Measured fp1 flag threshold is 0.96
(calibration FP 0.0068), replacing the provisional 0.995 placeholder.
Public HF: mid/tiny live; large weights not yet published.
confirmation. Live CPU latency/RSS not yet measured.
Measured gates and caveats: MODEL_CARD.md / encoder_manifest.json.
Report-default semantics live in scanner.py; this module only supplies
per-unit label probabilities with the same interface as model.SpanModel.

Weights are deliberately not in git. Resolution order: explicit
argument, $HIDDEN_INSTRUCTION_ENCODER_DIR,
./artifacts/h100_ettin400_lr1e-5_s357, ~/.cache/hidden-instruction/encoder,
then legacy ./artifacts/doc_level_s356 (ModernBERT, previous tier).
Requires the optional `encoder` extra (torch + transformers).
"""
import os

from .features import LABELS

MAX_LEN = 256
FLAG_THRESHOLD = 0.96
UNSURE_THRESHOLD = 0.40
TEMPERATURE = 1.0
_ENV_VAR = "HIDDEN_INSTRUCTION_ENCODER_DIR"
_CANDIDATES = (
    os.path.join("artifacts", "h100_ettin400_lr1e-5_s357"),
    os.path.join("artifacts", "ettin400_s357"),
    os.path.join(os.path.expanduser("~"), ".cache",
                 "hidden-instruction", "encoder"),
    os.path.join("artifacts", "doc_level_s356"),  # legacy ModernBERT
)


def unit_input(prev, text, nxt):
    """Same context format the encoder was trained/evaluated with."""
    return f"{(prev or '')[-240:]} ||| {text} ||| {(nxt or '')[:240]}"


def resolve_encoder_dir(encoder_dir=None):
    if encoder_dir:
        return encoder_dir
    env = os.environ.get(_ENV_VAR)
    if env:
        return env
    for cand in _CANDIDATES:
        if os.path.isfile(os.path.join(cand, "model.safetensors")):
            return cand
    return None


class EncoderModel:
    """predict_units(units) -> list of {label: prob}, SpanModel-shaped."""

    def __init__(self, encoder_dir=None, device=None, temperature=TEMPERATURE):
        resolved = resolve_encoder_dir(encoder_dir)
        if not resolved or not os.path.isfile(
                os.path.join(resolved, "model.safetensors")):
            raise FileNotFoundError(
                "encoder weights not found; set "
                f"${_ENV_VAR} or pass encoder_dir=... "
                "(see hidden_instruction/encoder_manifest.json for the "
                "expected sha256 and build/copy instructions)")
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
        except ImportError as exc:
            raise ImportError(
                "encoder tier requires the optional extra: "
                "pip install 'hidden-instruction[encoder]'") from exc
        self.torch = torch
        self.temperature = float(temperature)
        self.model_dir = resolved
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.device = device or (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(resolved)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            resolved).to(self.device).eval()

    def predict_units(self, units):
        texts = []
        for i, u in enumerate(units):
            prev = units[i - 1]["text"] if i > 0 else ""
            nxt = units[i + 1]["text"] if i + 1 < len(units) else ""
            texts.append(unit_input(prev, u["text"], nxt))
        probs = []
        with self.torch.no_grad():
            for s in range(0, len(texts), 128):
                enc = self.tok(texts[s:s + 128], truncation=True,
                               max_length=MAX_LEN, padding=True,
                               return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float() / self.temperature
                p = self.torch.softmax(logits, dim=-1).cpu().numpy()
                probs += [{LABELS[j]: float(p[i, j])
                           for j in range(len(LABELS))}
                          for i in range(len(p))]
        return probs
