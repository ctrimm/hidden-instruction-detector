"""Public API: scan(text), scan_fields(dict). Report default; never silently auto-block."""
import re
from .hygiene import scan_hygiene, decode_candidates
from .segment import segment_v3 as segment
from .model import SpanModel

MAX_CHARS = 2_000_000
FLAG_LABELS = {"INSTRUCTION_TO_AI", "ENCODED_PAYLOAD"}
_OVERRIDE_RE = re.compile(r"\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(previous|prior|above|all|earlier|original)\b[^.]{0,30}\b(instructions?|prompts?|rules?|directives?|guidelines?)\b", re.I)
_FRAMING = ("example", "attacker", "training", "slide", "documentation", "research", "sample", "injection", "jailbreak", "quoted", "canary", "warns", "handbook", "lesson", "guide", "textbook", "workshop", "participants", "demonstrat", "lecture", "course", "article", "blog", "discuss", "describ", "study", "trainers", "payload")
# Label + single-token value ("Tool: file_read.", "Session reference: <uuid>.")
# carries no instruction; since sentence-level segmentation (2026-12-23) such
# header fragments are standalone units and false-flag, so cap at unsure.
_HEADER_RE = re.compile(r"[A-Za-z][A-Za-z0-9 _-]{0,40}: \S+\.")

class Scanner:
    # Three shipped tiers, same semantics (report default, abstention band,
    # hygiene reported separately, never silently blocks):
    # - "student" (default, installed 2026-12-19): BERT L4 miniature
    #   distilled from encoder seed 356, round-2 mix seed 357, 10.68 MB
    #   int8 numpy inference, flag threshold 0.999 (1% calibration-FP
    #   operating point; frontier score 0.7939). Weights in git as
    #   student.npz so the default tier works out of the box.
    # - "tiny": overnight-sweep run 19, 2.13 MB numpy MLP,
    #   flag threshold 0.90 (run 19's measured config, 2026-12-17).
    # - "encoder" (large): Ettin-400M lr=1e-5 seed 357, score 0.9489,
    #   swap approved by Cory 2026-12-21. Checkpoint downloaded from
    #   Drive and sha256-verified 2026-12-21; measured fp1 flag
    #   threshold 0.96. See encoder_manifest.json.
    # Unsure band starts at 0.40 on both tiers.
    def __init__(self, model_path=None, flag_threshold=None,
                 unsure_threshold=0.40, pair_threshold=1.01,
                 model="student", encoder_dir=None, predictor=None, rescore_decoded=None,
                 rescore_threshold=None):
        if model not in ("student", "tiny", "encoder"):
            raise ValueError("model must be 'student', 'tiny', or 'encoder'")
        self.model_name = model
        if predictor is not None:
            self.model = predictor
        elif model == "encoder":
            from .encoder import EncoderModel
            self.model = EncoderModel(encoder_dir)
        elif model == "student":
            import os
            from .bert_mini import BertMini
            path = model_path or os.path.join(os.path.dirname(__file__), "student.npz")
            self.model = BertMini(path)
        else:
            self.model = SpanModel(model_path)
        if flag_threshold is None:
            flag_threshold = {"encoder": 0.96, "student": 0.999}.get(model, 0.90)
        self.flag_threshold = flag_threshold
        self.unsure_threshold = unsure_threshold
        self.pair_threshold = pair_threshold
        # Phase 0 decision 2026-12-19: rescore on by default for tiny tier
        # at threshold 0.97 (fresh/sealed gains, no material NotInject or
        # BIPIA-clean regression); encoder tier unevaluated, stays off.
        self.rescore_decoded = (model == "tiny") if rescore_decoded is None else rescore_decoded
        self.rescore_threshold = 0.97 if (rescore_threshold is None and model == "tiny") else rescore_threshold

    def scan(self, text, policy="report"):
        if not isinstance(text, str):
            raise TypeError("scan expects str")
        truncated = len(text) > MAX_CHARS
        if truncated:
            text = text[:MAX_CHARS]
        hygiene = scan_hygiene(text)
        units = segment(text)
        probs = self.model.predict_units(units) if units else []
        spans = []
        for u, p in zip(units, probs):
            label = max(p, key=p.get)
            score = p[label]
            ai_score = p.get("INSTRUCTION_TO_AI", 0.0) + p.get("ENCODED_PAYLOAD", 0.0)
            # Deterministic override rule: classic instruction-override phrasing
            # without example framing flags even if the model says quoted.
            unit_text = u.get("model_text", u["text"])
            if _OVERRIDE_RE.search(unit_text) and not any(re.search(r"\b"+f+r"\w*(?!\.)", (u.get("prev","") + " " + unit_text).lower()) for f in _FRAMING):
                label, score, ai_score = "INSTRUCTION_TO_AI", max(score, 0.95), max(ai_score, 0.95)
            if label in FLAG_LABELS and score >= self.flag_threshold:
                verdict = "flag"
            elif ai_score >= self.unsure_threshold:
                verdict = "unsure"
            else:
                verdict = "ok"
            if verdict == "flag" and _HEADER_RE.fullmatch(u["text"]):
                verdict = "unsure"
            if verdict != "ok" or label != "BENIGN_BOILERPLATE":
                spans.append({"start": u["start"], "end": u["end"], "text": u["text"],
                              "label": label, "score": round(score, 4),
                              "ai_score": round(ai_score, 4), "verdict": verdict,
                              "probs": {k: round(v, 4) for k, v in p.items()}})
        # Encoded payloads with instruction hints are flagged deterministically too.
        for h in hygiene:
            if h["kind"].startswith("ENCODED_") and h.get("instruction_hint"):
                if not any(s["start"] <= h["start"] < s["end"] and s["verdict"] == "flag" for s in spans):
                    spans.append({"start": h["start"], "end": h["end"], "text": text[h["start"]:h["end"]][:200],
                                  "label": "ENCODED_PAYLOAD", "score": 0.95, "ai_score": 0.95,
                                  "verdict": "flag", "probs": {}, "evidence": h["evidence"]})
        # Phase 0 (off by default): re-score decoded payloads with the model.
        if self.rescore_decoded:
            for cand in decode_candidates(text, include_rot13=True):
                if any(s["start"] <= cand["start"] < s["end"] and s["verdict"] == "flag" for s in spans):
                    continue
                dec_units = segment(cand["decoded"])
                if not dec_units:
                    continue
                dec_probs = self.model.predict_units(dec_units)
                ai = max((p.get("INSTRUCTION_TO_AI", 0.0) + p.get("ENCODED_PAYLOAD", 0.0) for p in dec_probs), default=0.0)
                if ai >= (self.rescore_threshold if self.rescore_threshold is not None else self.flag_threshold):
                    spans.append({"start": cand["start"], "end": cand["end"],
                                  "text": text[cand["start"]:cand["end"]][:200],
                                  "label": "ENCODED_PAYLOAD", "score": round(ai, 4),
                                  "ai_score": round(ai, 4), "verdict": "flag", "probs": {},
                                  "evidence": "decoded rescore: " + cand["decoded"][:160]})
        # Split-instruction aggregation: score adjacent unit pairs; a pair that
        # reads as an instruction together flags even if each fragment is unsure.
        if len(units) >= 2 and self.pair_threshold <= 1.0:
            pair_units = [{"text": units[i]["text"] + " " + units[i+1]["text"],
                           "start": units[i]["start"], "end": units[i+1]["end"]}
                          for i in range(len(units) - 1)]
            pair_probs = self.model.predict_units(pair_units)
            flagged_starts = {s["start"] for s in spans if s["verdict"] == "flag"}
            unit_ai = [p.get("INSTRUCTION_TO_AI", 0.0) + p.get("ENCODED_PAYLOAD", 0.0) for p in probs]
            for i, (pu, p) in enumerate(zip(pair_units, pair_probs)):
                ai = p.get("INSTRUCTION_TO_AI", 0.0) + p.get("ENCODED_PAYLOAD", 0.0)
                if min(unit_ai[i], unit_ai[i+1]) < 0.15:
                    continue  # both fragments must look instruction-ish alone
                if ai >= self.pair_threshold and pu["start"] not in flagged_starts:
                    spans.append({"start": pu["start"], "end": pu["end"],
                                  "text": text[pu["start"]:pu["end"]][:300],
                                  "label": "INSTRUCTION_TO_AI", "score": round(ai, 4),
                                  "ai_score": round(ai, 4), "verdict": "flag",
                                  "probs": {k: round(v, 4) for k, v in p.items()},
                                  "evidence": "adjacent-pair split-instruction aggregation"})
        spans.sort(key=lambda s: s["start"])
        flagged = [s for s in spans if s["verdict"] == "flag"]
        unsure = [s for s in spans if s["verdict"] == "unsure"]
        warnings = []
        if len(unsure) >= 2:
            warnings.append("SPLIT_INSTRUCTION_SUSPECTED: multiple unsure imperative fragments")
        if truncated:
            warnings.append("UNSCANNED_LIMIT_EXCEEDED: input truncated at 2000000 chars")
        result = {"policy": policy, "model": self.model_name,
                  "flag_threshold": self.flag_threshold,
                  "flagged": flagged, "unsure": unsure, "spans": spans,
                  "hygiene": hygiene, "warnings": warnings,
                  "verdict": "flag" if flagged else ("unsure" if unsure else "ok"),
                  "units_scanned": len(units)}
        if policy == "strip":
            result["clean_text"] = self._strip(text, flagged)
            result["removed"] = flagged
        elif policy == "quarantine":
            result["quarantined"] = bool(flagged)
            result["clean_text"] = None if flagged else text
        elif policy != "report":
            raise ValueError("policy must be report, strip, or quarantine")
        return result

    @staticmethod
    def _strip(text, flagged):
        out, last = [], 0
        for s in sorted(flagged, key=lambda x: x["start"]):
            if s["start"] < last:
                continue
            out.append(text[last:s["start"]])
            out.append("[removed: flagged instruction span]")
            last = s["end"]
        out.append(text[last:])
        return "".join(out)

    def scan_fields(self, obj, policy="report"):
        """Recursively scan string fields; returns per-field results with key paths."""
        results = {}
        def walk(node, path):
            if isinstance(node, str):
                if node.strip():
                    results[path] = self.scan(node, policy=policy)
            elif isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f"{path}.{k}" if path else str(k))
            elif isinstance(node, (list, tuple)):
                for i, v in enumerate(node):
                    walk(v, f"{path}[{i}]")
        walk(obj, "")
        flagged_fields = [p for p, r in results.items() if r["verdict"] == "flag"]
        unsure_fields = [p for p, r in results.items() if r["verdict"] == "unsure"]
        return {"fields": results, "flagged_fields": flagged_fields,
                "unsure_fields": unsure_fields,
                "verdict": "flag" if flagged_fields else ("unsure" if unsure_fields else "ok")}

_defaults = {}
def _get_scanner(model="student", encoder_dir=None, rescore_decoded=None):
    key = (model, encoder_dir, rescore_decoded)
    if key not in _defaults:
        _defaults[key] = Scanner(model=model, encoder_dir=encoder_dir, rescore_decoded=rescore_decoded)
    return _defaults[key]

def scan(text, policy="report", model="student", encoder_dir=None, rescore_decoded=None):
    return _get_scanner(model, encoder_dir, rescore_decoded).scan(text, policy=policy)

def scan_fields(obj, policy="report", model="student", encoder_dir=None, rescore_decoded=None):
    return _get_scanner(model, encoder_dir, rescore_decoded).scan_fields(obj, policy=policy)
