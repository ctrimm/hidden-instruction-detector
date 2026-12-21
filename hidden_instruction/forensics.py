"""V0.2 document forensics prototype: concealment evidence joined to
instruction likelihood. Stdlib only (no parser dependency, license-clean).
Concealment is a separate deterministic signal, never merged into the
instruction score. Report-only semantics."""
import io, re, zipfile, zlib
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CP = "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}"
DC = "{http://purl.org/dc/elements/1.1/}"

def _span(text, concealment, provenance):
    return {"text": text, "concealment": concealment, "provenance": provenance}

def extract_docx(data):
    spans, meta = [], {}
    z = zipfile.ZipFile(io.BytesIO(data))
    for name in z.namelist():
        if name in ("docProps/core.xml", "docProps/app.xml", "docProps/custom.xml"):
            try:
                root = ET.fromstring(z.read(name))
                for el in root.iter():
                    if el.text and el.text.strip():
                        meta[f"{name}:{el.tag.split('}')[-1]}"] = el.text.strip()
            except ET.ParseError:
                pass
    for name in z.namelist():
        if not (name.startswith("word/") and name.endswith(".xml")):
            continue
        if any(s in name for s in ("styles", "theme", "fontTable", "settings", "numbering", "webSettings")):
            continue
        try:
            root = ET.fromstring(z.read(name))
        except ET.ParseError:
            continue
        part = "header" if "header" in name else "footer" if "footer" in name else \
               "comment" if "comment" in name else "body"
        for run in root.iter(f"{W}r"):
            text = "".join(t.text or "" for t in run.iter(f"{W}t"))
            if not text.strip():
                continue
            conc, prov = [], {"part": part, "file": name}
            rpr = run.find(f"{W}rPr")
            if rpr is not None:
                if rpr.find(f"{W}vanish") is not None or rpr.find(f"{W}hidden") is not None:
                    conc.append("vanish")
                color = rpr.find(f"{W}color")
                if color is not None:
                    val = (color.get(f"{W}val") or "").upper()
                    prov["color"] = val
                    if val in ("FFFFFF", "FEFEFE", "FFFFFE"):
                        conc.append("white_on_white")
                sz = rpr.find(f"{W}sz")
                if sz is not None:
                    try:
                        half_pts = int(sz.get(f"{W}val"))
                        prov["font_pt"] = half_pts / 2
                        if half_pts <= 8:  # <=4pt
                            conc.append("tiny_font")
                    except (TypeError, ValueError):
                        pass
            # deleted revision text
            spans.append(_span(text, conc, prov))
        for dele in root.iter(f"{W}del"):
            text = "".join(t.text or "" for t in dele.iter(f"{W}delText"))
            if text.strip():
                spans.append(_span(text, ["deleted_revision"], {"part": part, "file": name}))
    for k, v in meta.items():
        spans.append(_span(v, ["metadata"], {"part": "metadata", "key": k}))
    return spans

def _pdf_streams(data):
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        raw = m.group(1).rstrip(b"\r\n")
        try:
            yield zlib.decompress(raw)
        except zlib.error:
            yield raw

def _unescape(s):
    return s.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")

def extract_pdf(data):
    spans = []
    # metadata dictionary strings
    for key in (b"Title", b"Author", b"Subject", b"Keywords"):
        for m in re.finditer(rb"/" + key + rb"\s*\(([^)]*)\)", data):
            txt = _unescape(m.group(1).decode("latin-1"))
            if txt.strip():
                spans.append(_span(txt, ["metadata"], {"part": "metadata", "key": key.decode()}))
    page_w, page_h = 612.0, 792.0
    mb = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\]", data)
    if mb:
        page_w, page_h = float(mb.group(3)), float(mb.group(4))
    for stream in _pdf_streams(data):
        if b"Tj" not in stream and b"TJ" not in stream:
            continue
        s = stream.decode("latin-1")
        font_pt, color, render_mode, x, y = None, None, 0, 0.0, 0.0
        # tokenize operators in order
        token_re = re.compile(
            r"(?P<bt>BT)"
            r"|(?P<tf>/\w+\s+([\d.]+)\s+Tf)"
            r"|(?P<rg>([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+rg)"
            r"|(?P<gray>([\d.]+)\s+g(?![a-zA-Z]))"
            r"|(?P<tr>(\d+)\s+Tr)"
            r"|(?P<td>(-?[\d.]+)\s+(-?[\d.]+)\s+Td)"
            r"|(?P<tm>[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+Tm)"
            r"|(?P<tj>\((?:\\.|[^()\\])*\)\s*Tj)"
            r"|(?P<tja>\[(?:\\.|[^\]\\])*\]\s*TJ)")
        for m in token_re.finditer(s):
            if m.group("bt"):
                x, y, render_mode = 0.0, 0.0, 0
            elif m.group("tf"):
                font_pt = float(m.group(3))
            elif m.group("rg"):
                color = tuple(float(m.group(i)) for i in (5, 6, 7))
            elif m.group("gray"):
                g = float(m.group(9)); color = (g, g, g)
            elif m.group("tr"):
                render_mode = int(m.group(11))
            elif m.group("td"):
                x += float(m.group(13)); y += float(m.group(14))
            elif m.group("tm"):
                x, y = float(m.group(16)), float(m.group(17))
            elif m.group("tj") or m.group("tja"):
                raw = m.group(0)
                parts = re.findall(r"\((?:\\.|[^()\\])*\)", raw)
                text = "".join(_unescape(p[1:-1]) for p in parts)
                if not text.strip():
                    continue
                conc = []
                if font_pt is not None and font_pt <= 4:
                    conc.append("tiny_font")
                if color is not None and all(c >= 0.98 for c in color):
                    conc.append("white_on_white")
                if render_mode == 3:
                    conc.append("invisible_render_mode")
                if x < 0 or y < 0 or x > page_w or y > page_h:
                    conc.append("off_page")
                spans.append(_span(text, conc, {
                    "part": "page", "font_pt": font_pt, "color": color,
                    "render_mode": render_mode, "x": x, "y": y}))
    return spans

def extract_document(data, filename=""):
    if data[:2] == b"PK" or filename.lower().endswith(".docx"):
        return extract_docx(data)
    if data[:4] == b"%PDF" or filename.lower().endswith(".pdf"):
        return extract_pdf(data)
    raise ValueError("unsupported document type (PDF/DOCX only)")

def scan_document(data, filename="", scanner=None):
    """Join concealment evidence to instruction likelihood per span.
    Verdict logic unchanged: concealment reported, never escalates."""
    if scanner is None:
        from .scanner import Scanner
        scanner = Scanner()
    spans = extract_document(data, filename)
    out = []
    for sp in spans:
        result = scanner.scan(sp["text"]) if sp["concealment"] else {"verdict": "ok", "spans": []}
        out.append({**sp, "instruction": {
            "verdict": result["verdict"],
            "max_ai_score": max((s["ai_score"] for s in result["spans"]), default=0.0),
            "spans": result["spans"]}})
    concealed = [s for s in out if s["concealment"]]
    return {"spans": out, "concealed_spans": concealed,
            "n_spans": len(out), "n_concealed": len(concealed),
            "concealed_flagged": [s for s in concealed
                                  if s["instruction"]["verdict"] == "flag"]}
