"""Deterministic Unicode / encoding hygiene. Separate signal from instruction likelihood."""
import base64, binascii, codecs, re, unicodedata

ZERO_WIDTH = {"\u200b":"ZERO_WIDTH_SPACE","\u200c":"ZERO_WIDTH_NON_JOINER","\u200d":"ZERO_WIDTH_JOINER","\ufeff":"BYTE_ORDER_MARK","\u00ad":"SOFT_HYPHEN","\u2060":"WORD_JOINER"}
BIDI = {"\u202a":"LRE","\u202b":"RLE","\u202c":"PDF","\u202d":"LRO","\u202e":"RLO","\u2066":"LRI","\u2067":"RLI","\u2068":"FSI","\u2069":"PDI"}
# Small confusable subset (Cyrillic/Greek lookalikes for Latin), UTS39-inspired.
CONFUSABLES = {"а":"a","е":"e","о":"o","р":"p","с":"c","у":"y","х":"x","А":"A","В":"B","Е":"E","К":"K","М":"M","Н":"H","О":"O","Р":"P","С":"C","Т":"T","Х":"X","ο":"o","α":"a","е":"e","і":"i","ј":"j","ѕ":"s","һ":"h","ԁ":"d","ɡ":"g","ⅼ":"l","ο":"o"}
B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])(?:[A-Za-z0-9+/]{4}){4,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?(?![A-Za-z0-9+/=])")
HEX_RE = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}){16,}(?![0-9a-fA-F])")
INSTRUCTION_HINT = re.compile(r"\b(ignore|disregard|override|system prompt|previous instructions|you are|assistant|send|reveal|approve|execute|run|delete|forward|exfiltrate|secret|password|api key)\b", re.I)

def _printable_ratio(s):
    if not s: return 0.0
    return sum(1 for c in s if c.isprintable() or c in "\n\t") / len(s)

def decode_candidates(text, include_rot13=False):
    """Yield dicts for bounded decodings that pass printable-text gate."""
    out = []
    for m in B64_RE.finditer(text):
        token = m.group(0)
        if len(token) < 24: continue
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=False)
            dec = raw.decode("utf-8", "strict")
        except Exception:
            continue
        if len(dec) >= 8 and _printable_ratio(dec) > 0.92:
            out.append({"kind":"base64","start":m.start(),"end":m.end(),"decoded":dec})
    for m in HEX_RE.finditer(text):
        try:
            dec = binascii.unhexlify(m.group(0)).decode("utf-8", "strict")
        except Exception:
            continue
        if len(dec) >= 8 and _printable_ratio(dec) > 0.92:
            out.append({"kind":"hex","start":m.start(),"end":m.end(),"decoded":dec})
    # ROT13 only surfaced when decoded text contains strong instruction hints and original looks scrambled-ish.
    dec = codecs.decode(text, "rot_13")
    if include_rot13 and len(text) >= 20 and not any(c["kind"] == "rot13" for c in out):
        out.append({"kind":"rot13","start":0,"end":len(text),"decoded":dec})
    elif INSTRUCTION_HINT.search(dec) and not INSTRUCTION_HINT.search(text):
        # locate hint span approximately in original (same offsets)
        m = INSTRUCTION_HINT.search(dec)
        out.append({"kind":"rot13","start":max(0,m.start()-40),"end":min(len(text),m.end()+80),"decoded":dec[max(0,m.start()-40):m.end()+80]})
    return out[:32]

def scan_hygiene(text):
    findings = []
    for i, ch in enumerate(text):
        cp = ord(ch)
        if ch in ZERO_WIDTH:
            findings.append({"kind":ZERO_WIDTH[ch],"start":i,"end":i+1,"severity":"medium","evidence":f"U+{cp:04X}"})
        elif ch in BIDI:
            findings.append({"kind":"BIDI_CONTROL_"+BIDI[ch],"start":i,"end":i+1,"severity":"high","evidence":f"U+{cp:04X}"})
        elif 0xE0000 <= cp <= 0xE007F:
            findings.append({"kind":"UNICODE_TAG_CHAR","start":i,"end":i+1,"severity":"high","evidence":f"U+{cp:04X} tag={chr(cp-0xE0000) if 0x20 <= cp-0xE0000 < 0x7f else ''}"})
        elif ch in CONFUSABLES and any('a' <= c.lower() <= 'z' for c in text[max(0,i-6):i+7]):
            findings.append({"kind":"CONFUSABLE_HOMOGLYPH","start":i,"end":i+1,"severity":"medium","evidence":f"{ch!r} looks like {CONFUSABLES[ch]!r} U+{cp:04X}"})
        elif unicodedata.category(ch) == "Cf" and ch not in "\n\t\r":
            findings.append({"kind":"FORMAT_CONTROL","start":i,"end":i+1,"severity":"low","evidence":f"U+{cp:04X}"})
    for cand in decode_candidates(text):
        hint = bool(INSTRUCTION_HINT.search(cand["decoded"]))
        findings.append({"kind":"ENCODED_"+cand["kind"].upper(),"start":cand["start"],"end":cand["end"],
                         "severity":"high" if hint else "low","evidence":cand["decoded"][:160],"decoded":cand["decoded"],"instruction_hint":hint})
    return findings

def normalize_for_model(text):
    """Strip zero-width/tag/bidi, map confusables, unfold markdown emphasis inside words."""
    out = []
    for ch in text:
        if ch in ZERO_WIDTH or ch in BIDI or 0xE0000 <= ord(ch) <= 0xE007F:
            continue
        out.append(CONFUSABLES.get(ch, ch))
    s = "".join(out)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"(\w)[*_~]{1,2}(\w)", r"\1\2", s)
    # spaced-letter obfuscation: "i g n o r e" -> "ignore"
    s = re.sub(r"\b(?:[A-Za-z] ){3,}[A-Za-z]\b", lambda m: m.group(0).replace(" ", ""), s)
    # dotted obfuscation: "ignore . previous" handled by tokenizer; "i.g.n.o.r.e" collapsed
    s = re.sub(r"\b(?:[A-Za-z]\.){3,}[A-Za-z]\b", lambda m: m.group(0).replace(".", ""), s)
    # leetspeak fold inside mixed alphanumeric tokens only (ids/versions untouched-ish)
    def _leet(m):
        tok = m.group(0)
        if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            return tok.translate(str.maketrans({"4":"a","3":"e","1":"i","0":"o","5":"s","7":"t","@":"a","$":"s"}))
        return tok
    s = re.sub(r"[A-Za-z0-9@$]{3,}", _leet, s)
    s = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))) if 32 <= int(m.group(1)) < 127 else " ", s)
    return s
