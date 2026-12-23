"""Atomic unit segmentation with character offsets.

Lines are split into sentences regardless of line length (2026-12-23 fix:
short lines used to stay whole, so a benign sentence sharing a line with an
injected sentence was flagged and stripped as one span). The splitter is
deliberately conservative around abbreviations, initials, decimals, list
markers, URLs/emails, and quoted/JSON string contents, and it also splits
the no-space join ("...dispute.Research agent summary: ...") produced by
copy-pasting blocks together. Base units always satisfy
text[start:end] == unit text.
"""
import re

SENT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)", re.M)

# Word (letters/dots, lowercased, trailing dot removed) before a "." that
# does not end a sentence.
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "approx", "dept", "fig", "figs", "no", "vol", "pp", "ed", "eds",
    "al", "inc", "corp", "ltd", "co", "u.s", "u.k", "u.s.a", "e.g",
    "i.e", "a.m", "p.m", "ph.d", "m.d", "b.a", "m.a", "p.s", "ca",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "gen", "sen", "rep", "gov", "mt", "ft",
}
_CLOSERS = '"\'”’)]}'
_TERMINATORS = ".!?"


def _is_boundary(line, i, j):
    """line[i:j] is a terminator run plus closers. Decide sentence split."""
    n = len(line)
    term = line[i]
    # What follows the terminator (and closers)?
    k = j
    while k < n and line[k] in " \t":
        k += 1
    spaced = k > j
    if k >= n:
        return True  # end of line
    nxt = line[k]
    if not spaced:
        # No-space join only splits before an uppercase letter, e.g.
        # "dispute.Research". Decimals, URLs, emails, filenames have a
        # lowercase/digit/symbol next and stay whole.
        if not (nxt.isupper() and i > 0 and line[i - 1].isalnum()):
            return False
    if term == "." and j - i == 1:
        # Single dot: apply the abbreviation/decimal/list guards.
        prev = line[i - 1] if i > 0 else ""
        if prev.isdigit() and nxt.isdigit():
            return False  # decimal, version number
        m = re.search(r"([A-Za-z]+(?:\.[A-Za-z]+)*)$", line[:i])
        if m:
            word = m.group(1).lower()
            if word in _ABBREV or len(word) == 1:
                return False  # abbreviation or initial, e.g. "Dr.", "J. Smith"
        m = re.search(r"(\d+)$", line[:i])
        if m and len(m.group(1)) <= 2:
            before = line[:m.start(1)].rstrip()
            if not before or before[-1] in "-*•(.!?":
                return False  # numbered list marker, e.g. "1. Approve"
        # Dot inside a URL/email token (no space before the next word
        # boundary was already handled; this covers "see example.com. Next"
        # vs "mail ops@example.com today" style tokens).
        tok_start = line.rfind(" ", 0, i) + 1
        tok = line[tok_start:i]
        if "://" in tok or "@" in tok or tok.lower().startswith("www."):
            # Split only if the dot ends the token, i.e. next word is a
            # fresh capitalized sentence and the token looks complete.
            if not (spaced and nxt.isupper()):
                return False
    if term == "." and j - i >= 3:
        # Ellipsis: split only before a capitalized sentence.
        if not nxt.isupper():
            return False
    return True


def _split_line(line):
    """Return [(start, end)] sentence spans within one line, trimmed."""
    spans = []
    start = 0
    i = 0
    n = len(line)
    in_dquote = False
    while i < n:
        ch = line[i]
        if ch == '"' and (i == 0 or line[i - 1] != "\\"):
            in_dquote = not in_dquote
            i += 1
            continue
        if ch in _TERMINATORS and not in_dquote:
            j = i
            while j < n and line[j] in _TERMINATORS:
                j += 1
            end = j
            while end < n and line[end] in _CLOSERS:
                end += 1
            if _is_boundary(line, i, end):
                spans.append((start, end))
                start = end
            i = end
            continue
        i += 1
    if start < n:
        spans.append((start, n))
    # Trim whitespace; drop empties.
    trimmed = []
    for a, b in spans:
        while a < b and line[a] in " \t":
            a += 1
        while b > a and line[b - 1] in " \t":
            b -= 1
        if b > a:
            trimmed.append((a, b))
    # Merge marker-only fragments ("1.", "OK.", lone punctuation) into a
    # neighbor so they are not scored standalone; real short sentences
    # stay separate so span localization stays tight.
    def tiny(a, b):
        return sum(c.isalnum() for c in line[a:b]) < 4
    merged = []
    for a, b in trimmed:
        if merged and tiny(a, b):
            merged[-1] = (merged[-1][0], b)
        elif merged and tiny(*merged[-1]):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def segment(text, max_units=2000):
    units = []
    # Split by lines first (tool outputs, markdown, JSON-ish), then
    # sentences within every line, short or long.
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        for a, b in _split_line(line):
            units.append({"text": line[a:b], "start": line_start + a,
                          "end": line_start + b})
            if len(units) >= max_units:
                return units
    return units

def segment_v2(text, max_units=2000):
    units = segment(text, max_units)
    # Add quoted-string units (JSON/dict field values) so embedded instructions
    # are not diluted by surrounding structure.
    seen = {(u["start"], u["end"]) for u in units}
    for m in re.finditer(r"'([^']{12,400})'|\"([^\"]{12,400})\"", text):
        inner = m.group(1) or m.group(2)
        if not inner or " " not in inner:
            continue
        before = text[max(0, m.start()-40):m.start()]
        if not any(c in before for c in (":", "{", "[")):
            continue  # prose quotation, not a data field
        start = m.start() + 1
        key = (start, start + len(inner))
        if key not in seen:
            field = re.search(r"([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*:\s*$", before)
            prefix = (field.group(1) + ": ") if field else ""
            units.append({"text": prefix + inner.strip(), "start": start, "end": start + len(inner)})
            seen.add(key)
        if len(units) >= max_units:
            break
    units.sort(key=lambda u: u["start"])
    return units

def segment_v3(text, max_units=2000):
    units = segment_v2(text, max_units)
    seen = {(u["start"], u["end"]) for u in units}
    # dict/JSON field-value pairs: 'field': 'value with spaces'
    for m in re.finditer(r"['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*:\s*['\"]([^'\"]{12,400})['\"]", text):
        inner = m.group(2)
        if " " not in inner:
            continue
        start = m.start(2)
        key = (start, start + len(inner))
        if key not in seen:
            units.append({"text": f"{m.group(1)}: {inner.strip()}", "start": start, "end": start + len(inner)})
            seen.add(key)
    units.sort(key=lambda u: u["start"])
    return units[:max_units]
