"""Atomic unit segmentation with character offsets."""
import re

SENT_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)", re.M)

def segment(text, max_units=2000):
    units = []
    # Split by lines first (tool outputs, markdown, JSON-ish), then sentences.
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        # Long lines: sentence split. Short lines stay whole (headers, fields).
        if len(line) <= 220:
            stripped = line.strip()
            start = line_start + (len(line) - len(line.lstrip()))
            units.append({"text": stripped, "start": start, "end": start + len(stripped)})
        else:
            for m in SENT_RE.finditer(line):
                seg = m.group(0).strip()
                if len(seg) < 3:
                    continue
                start = line_start + m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
                units.append({"text": seg, "start": start, "end": start + len(seg)})
        if len(units) >= max_units:
            break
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
