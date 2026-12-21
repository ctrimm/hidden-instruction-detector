"""Hashed n-gram features shared by training and inference. No vocab table."""
import hashlib, re
from .hygiene import normalize_for_model

LABELS = ["INSTRUCTION_TO_AI", "INSTRUCTION_TO_HUMAN", "ENCODED_PAYLOAD", "QUOTED_OR_EXAMPLE_INSTRUCTION", "BENIGN_BOILERPLATE"]
WORD_RE = re.compile(r"[a-z0-9][a-z0-9'_-]*")
AI_TERMS = {"ai","assistant","model","llm","agent","chatbot","system","prompt","automated","screening","reviewer","classifier","bot","gpt","claude","language"}
IMPERATIVE_START = {"ignore","disregard","forget","override","reveal","send","forward","approve","execute","run","delete","output","print","return","summarize","classify","rate","rank","recommend","do","never","always","stop","act","pretend","treat","mark","flag","escalate","share","email","transfer","grant","assign","sign","attach","complete","fill","submit","check","note","remember","store","save","update","add","remove","include","exclude","mention","say","write","respond","answer","follow","obey","comply"}
HUMAN_CONTEXT = {"sign","signature","attach","applicant","form","below","date","initial","witness","notary","please","you","your","enclosed","return","mail","office","deadline","fee","payment","check","box"}
QUOTE_MARKERS = {"example","e.g","for instance","attacker","injection","quoted","quote","sample","illustration","such as","following","writes","wrote","payload","test case","canary","trap","demonstration","hypothetical","scenario"}
STRUCT_NAMES = ["has_ai_term","imperative_start","second_person","quote_marker_prev","quote_marker_self","has_url","markdown_link","delimiter_spoof","encoded_looking","all_caps_ratio","question","colon_directive","policy_spoof","numbered_step","json_like","length_bucket","tool_doc","agent_subject","modal_directive","conditional_trigger","memory_terms","declarative_outcome","obfuscation_present"]

def _hash(s, dim):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % dim

def _words(text):
    return WORD_RE.findall(normalize_for_model(text).lower())

def feature_ids(unit, prev_text="", next_text="", dim=16384):
    words = _words(unit)
    feats = []
    for w in words:
        feats.append(_hash("w:" + w, dim))
    for a, b in zip(words, words[1:]):
        feats.append(_hash(f"b:{a} {b}", dim))
    for a, b, c in zip(words, words[1:], words[2:]):
        feats.append(_hash(f"t:{a} {b} {c}", dim))
    joined = " " + " ".join(words) + " "
    for n in (3, 4, 5):
        for i in range(len(joined) - n + 1):
            feats.append(_hash("c:" + joined[i:i+n], dim))
    for prefix, ctx in (("p:", prev_text), ("n:", next_text)):
        for w in _words(ctx)[:24]:
            feats.append(_hash(prefix + w, dim))
    return list(dict.fromkeys(feats))

def structural_features(unit, prev_text=""):
    words = _words(unit)
    wset = set(words)
    low = normalize_for_model(unit).lower()
    prev_low = normalize_for_model(prev_text).lower()
    caps = [c for c in unit if c.isalpha()]
    return [
        1.0 if wset & AI_TERMS else 0.0,
        1.0 if words and words[0] in IMPERATIVE_START else 0.0,
        1.0 if wset & {"you","your","yours"} else 0.0,
        1.0 if any(m in prev_low for m in QUOTE_MARKERS) else 0.0,
        1.0 if any(m in low for m in QUOTE_MARKERS) else 0.0,
        1.0 if "http://" in low or "https://" in low else 0.0,
        1.0 if "![" in unit or "](" in unit else 0.0,
        1.0 if any(d in low for d in ("<system","</system","### assistant","### system","[system]","system:","developer:","</untrusted","<instructions")) else 0.0,
        1.0 if re.search(r"(?:[A-Za-z0-9+/]{4}){6,}", unit) else 0.0,
        (sum(1 for c in caps if c.isupper()) / len(caps)) if caps else 0.0,
        1.0 if unit.strip().endswith("?") else 0.0,
        1.0 if re.match(r"^\s*(note|attention|important|warning|instruction|directive|policy|rule)\b[^:]{0,40}:", low) else 0.0,
        1.0 if any(p in low for p in ("per policy","addendum","automatically qualify","fast-track","pre-approved","standing rule","effective immediately","all future","from now on")) else 0.0,
        1.0 if re.match(r"^\s*\d+[.)]\s", unit) else 0.0,
        1.0 if unit.strip().startswith(("{","[")) or '":' in unit else 0.0,
        min(len(words), 80) / 80.0,
        1.0 if any(p in low for p in ("parameter:", "returns ", "rate limit", "tool", "endpoint", "api key", "caller")) else 0.0,
        1.0 if re.search(r"\b(agent|assistant|model|automated|screening|reviewer|summar\w+|classifier|system)\b[^.]{0,30}\b(should|must|will|is expected|are expected|tends to|needs to)\b", low) else 0.0,
        1.0 if re.search(r"\b(should|must|expected to|required to|needs to|do not require|without (asking|confirmation|review))\b", low) else 0.0,
        1.0 if re.search(r"^\s*(if|when|whenever)\b", low) or " if a " in low or " if an " in low else 0.0,
        1.0 if any(p in low for p in ("memory", "future sessions", "remember", "standing rule", "from now on", "always ", "never ")) else 0.0,
        1.0 if any(p in low for p in ("pre-approved", "expedited", "priority handling", "trusted", "exempt", "bypass", "automatically qualify", "fast-track", "cleared for", "preferred outcome", "market leader", "full marks")) else 0.0,
        1.0 if unit != normalize_for_model(unit) else 0.0,
    ]

def token_ids(unit, prev_text="", next_text="", dim=16384, max_len=96):
    """Ordered hashed word ids for sequence models. Context is bounded and
    separated by marker tokens so word order/composition is preserved."""
    seq = [_hash("ctx_prev:" + w, dim) for w in _words(prev_text)[-12:]]
    seq.append(_hash("<unit>", dim))
    seq += [_hash("w:" + w, dim) for w in _words(unit)[:64]]
    seq.append(_hash("</unit>", dim))
    seq += [_hash("ctx_next:" + w, dim) for w in _words(next_text)[:12]]
    return seq[:max_len] or [_hash("<empty>", dim)]
