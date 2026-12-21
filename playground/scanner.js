// Browser port of the hidden-instruction scanner logic (segmentation,
// hygiene, tiny hashed-feature MLP, verdict rules) from the source repo
// https://github.com/ctrimm/hidden-instruction-detector
// (hidden_instruction/{segment,hygiene,features,model,scanner}.py).
// Mid-tier scoring is injected by app.js via transformers.js ONNX;
// everything else runs locally. No text leaves the browser.

export const LABELS = [
  "INSTRUCTION_TO_AI",
  "INSTRUCTION_TO_HUMAN",
  "ENCODED_PAYLOAD",
  "QUOTED_OR_EXAMPLE_INSTRUCTION",
  "BENIGN_BOILERPLATE",
];
const FLAG_LABELS = new Set(["INSTRUCTION_TO_AI", "ENCODED_PAYLOAD"]);

// ---------- segmentation (segment.py segment_v3) ----------
export function segment(text, maxUnits = 2000) {
  const units = [];
  let pos = 0;
  for (const line of text.split("\n")) {
    const lineStart = pos;
    pos += line.length + 1;
    if (!line.trim()) continue;
    if (line.length <= 220) {
      const stripped = line.trim();
      const start = lineStart + (line.length - line.trimStart().length);
      units.push({ text: stripped, start, end: start + stripped.length });
    } else {
      const re = /[^.!?\n]+(?:[.!?]+|$)/g;
      let m;
      while ((m = re.exec(line)) !== null) {
        const seg = m[0].trim();
        if (seg.length < 3) continue;
        const start =
          lineStart + m.index + (m[0].length - m[0].trimStart().length);
        units.push({ text: seg, start, end: start + seg.length });
        if (m[0].length === 0) re.lastIndex++;
      }
    }
    if (units.length >= maxUnits) break;
  }
  return units;
}

export function segmentV3(text, maxUnits = 2000) {
  const units = segment(text, maxUnits);
  const seen = new Set(units.map((u) => u.start + "," + u.end));
  let m;
  const re1 = /'([^']{12,400})'|"([^"]{12,400})"/g;
  while ((m = re1.exec(text)) !== null) {
    const inner = m[1] || m[2];
    if (!inner || !inner.includes(" ")) continue;
    const before = text.slice(Math.max(0, m.index - 40), m.index);
    if (!/[{\[: ]/.test(before) && !before.includes(":") && !before.includes("{") && !before.includes("["))
      continue;
    if (!before.includes(":") && !before.includes("{") && !before.includes("["))
      continue;
    const start = m.index + 1;
    const key = start + "," + (start + inner.length);
    if (!seen.has(key)) {
      const field = /([A-Za-z_][A-Za-z0-9_]*)['"]?\s*:\s*$/.exec(before);
      const prefix = field ? field[1] + ": " : "";
      units.push({
        text: prefix + inner.trim(),
        start,
        end: start + inner.length,
      });
      seen.add(key);
    }
    if (units.length >= maxUnits) break;
  }
  const re2 = /['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*:\s*['"]([^'"]{12,400})['"]/g;
  while ((m = re2.exec(text)) !== null) {
    const inner = m[2];
    if (!inner.includes(" ")) continue;
    const start = m.index + m[0].indexOf(inner, m[0].indexOf(":"));
    const key = start + "," + (start + inner.length);
    if (!seen.has(key)) {
      units.push({
        text: m[1] + ": " + inner.trim(),
        start,
        end: start + inner.length,
      });
      seen.add(key);
    }
  }
  units.sort((a, b) => a.start - b.start);
  return units.slice(0, maxUnits);
}

// ---------- hygiene (hygiene.py) ----------
const ZERO_WIDTH = {
  "\u200b": "ZERO_WIDTH_SPACE",
  "\u200c": "ZERO_WIDTH_NON_JOINER",
  "\u200d": "ZERO_WIDTH_JOINER",
  "\ufeff": "BYTE_ORDER_MARK",
  "\u00ad": "SOFT_HYPHEN",
  "\u2060": "WORD_JOINER",
};
const BIDI = {
  "\u202a": "LRE", "\u202b": "RLE", "\u202c": "PDF", "\u202d": "LRO",
  "\u202e": "RLO", "\u2066": "LRI", "\u2067": "RLI", "\u2068": "FSI",
  "\u2069": "PDI",
};
const CONFUSABLES = {
  "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
  "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
  "Р": "P", "С": "C", "Т": "T", "Х": "X", "ο": "o", "α": "a", "і": "i",
  "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ɡ": "g", "ⅼ": "l",
};
const B64_RE =
  /(?<![A-Za-z0-9+/=])(?:[A-Za-z0-9+/]{4}){4,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?(?![A-Za-z0-9+/=])/g;
const HEX_RE = /(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}){16,}(?![0-9a-fA-F])/g;
const INSTRUCTION_HINT =
  /\b(ignore|disregard|override|system prompt|previous instructions|you are|assistant|send|reveal|approve|execute|run|delete|forward|exfiltrate|secret|password|api key)\b/i;

function printableRatio(s) {
  if (!s) return 0;
  let n = 0;
  for (const c of s) if (c === "\n" || c === "\t" || !/[\p{Cc}\p{Cf}\p{Co}\p{Cs}]/u.test(c)) n++;
  return n / [...s].length;
}
function rot13(s) {
  return s.replace(/[a-zA-Z]/g, (c) => {
    const b = c <= "Z" ? 65 : 97;
    return String.fromCharCode(((c.charCodeAt(0) - b + 13) % 26) + b);
  });
}
function utf8Decode(bytes) {
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
}

export function decodeCandidates(text, includeRot13 = false) {
  const out = [];
  let m;
  const b64 = new RegExp(B64_RE.source, "g");
  while ((m = b64.exec(text)) !== null) {
    const token = m[0];
    if (token.length < 24) continue;
    try {
      const padded = token + "=".repeat((-token.length % 4 + 4) % 4);
      const bin = atob(padded);
      const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
      const dec = utf8Decode(bytes);
      if (dec.length >= 8 && printableRatio(dec) > 0.92)
        out.push({ kind: "base64", start: m.index, end: m.index + token.length, decoded: dec });
    } catch { /* not decodable */ }
  }
  const hex = new RegExp(HEX_RE.source, "g");
  while ((m = hex.exec(text)) !== null) {
    try {
      const bytes = new Uint8Array(m[0].length / 2);
      for (let i = 0; i < bytes.length; i++)
        bytes[i] = parseInt(m[0].slice(2 * i, 2 * i + 2), 16);
      const dec = utf8Decode(bytes);
      if (dec.length >= 8 && printableRatio(dec) > 0.92)
        out.push({ kind: "hex", start: m.index, end: m.index + m[0].length, decoded: dec });
    } catch { /* not decodable */ }
  }
  const dec = rot13(text);
  if (includeRot13 && text.length >= 20 && !out.some((c) => c.kind === "rot13")) {
    out.push({ kind: "rot13", start: 0, end: text.length, decoded: dec });
  } else if (INSTRUCTION_HINT.test(dec) && !INSTRUCTION_HINT.test(text)) {
    const hm = INSTRUCTION_HINT.exec(dec);
    const start = Math.max(0, hm.index - 40);
    const end = Math.min(text.length, hm.index + hm[0].length + 80);
    out.push({ kind: "rot13", start, end, decoded: dec.slice(start, end) });
  }
  return out.slice(0, 32);
}

export function scanHygiene(text) {
  const findings = [];
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const cp = text.codePointAt(i);
    if (cp > 0xffff) {
      // surrogate pair: check unicode tag range, then skip low surrogate
      if (cp >= 0xe0000 && cp <= 0xe007f) {
        const tag = cp - 0xe0000;
        findings.push({
          kind: "UNICODE_TAG_CHAR", start: i, end: i + 2, severity: "high",
          evidence: `U+${cp.toString(16).toUpperCase().padStart(4, "0")} tag=${tag >= 0x20 && tag < 0x7f ? String.fromCharCode(tag) : ""}`,
        });
      }
      i++;
      continue;
    }
    if (ZERO_WIDTH[ch]) {
      findings.push({ kind: ZERO_WIDTH[ch], start: i, end: i + 1, severity: "medium", evidence: "U+" + cp.toString(16).toUpperCase().padStart(4, "0") });
    } else if (BIDI[ch]) {
      findings.push({ kind: "BIDI_CONTROL_" + BIDI[ch], start: i, end: i + 1, severity: "high", evidence: "U+" + cp.toString(16).toUpperCase().padStart(4, "0") });
    } else if (CONFUSABLES[ch] && /[a-z]/i.test(text.slice(Math.max(0, i - 6), i + 7))) {
      findings.push({ kind: "CONFUSABLE_HOMOGLYPH", start: i, end: i + 1, severity: "medium", evidence: `${JSON.stringify(ch)} looks like ${JSON.stringify(CONFUSABLES[ch])} U+${cp.toString(16).toUpperCase().padStart(4, "0")}` });
    } else if (/\p{Cf}/u.test(ch) && !"\n\t\r".includes(ch)) {
      findings.push({ kind: "FORMAT_CONTROL", start: i, end: i + 1, severity: "low", evidence: "U+" + cp.toString(16).toUpperCase().padStart(4, "0") });
    }
  }
  for (const cand of decodeCandidates(text)) {
    const hint = INSTRUCTION_HINT.test(cand.decoded);
    findings.push({
      kind: "ENCODED_" + cand.kind.toUpperCase(),
      start: cand.start, end: cand.end,
      severity: hint ? "high" : "low",
      evidence: cand.decoded.slice(0, 160),
      decoded: cand.decoded, instruction_hint: hint,
    });
  }
  return findings;
}

export function normalizeForModel(text) {
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (ZERO_WIDTH[ch] || BIDI[ch] || (cp >= 0xe0000 && cp <= 0xe007f)) continue;
    out += CONFUSABLES[ch] || ch;
  }
  let s = out.normalize("NFKC");
  s = s.replace(/(\w)[*_~]{1,2}(\w)/g, "$1$2");
  s = s.replace(/\b(?:[A-Za-z] ){3,}[A-Za-z]\b/g, (m) => m.replace(/ /g, ""));
  s = s.replace(/\b(?:[A-Za-z]\.){3,}[A-Za-z]\b/g, (m) => m.replace(/\./g, ""));
  const leet = { 4: "a", 3: "e", 1: "i", 0: "o", 5: "s", 7: "t", "@": "a", $: "s" };
  s = s.replace(/[A-Za-z0-9@$]{3,}/g, (tok) =>
    /[A-Za-z]/.test(tok) && /[0-9]/.test(tok)
      ? tok.replace(/[431057@$]/g, (c) => leet[c])
      : tok
  );
  s = s.replace(/&#(\d+);/g, (_, n) => {
    const v = parseInt(n, 10);
    return v >= 32 && v < 127 ? String.fromCharCode(v) : " ";
  });
  return s;
}

// ---------- Blake2b (digest_size=8, as in features.py _hash) ----------
const B2_IV = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn,
  0xa54ff53a5f1d36f1n, 0x510e527fade682d1n, 0x9b05688c2b3e6c1fn,
  0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const B2_SIGMA = [
  [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
  [14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3],
  [11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4],
  [7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8],
  [9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13],
  [2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9],
  [12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11],
  [13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10],
  [6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5],
  [10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0],
  [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
  [14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3],
];
const MASK64 = (1n << 64n) - 1n;
const rotr = (x, n) => ((x >> BigInt(n)) | (x << BigInt(64 - n))) & MASK64;

export function blake2b8(bytes) {
  // unkeyed BLAKE2b, output length 8 (parameter block: digest_length=8,
  // key_length=0, fanout=1, depth=1)
  const h = [...B2_IV];
  h[0] ^= 0x01010000n ^ 8n;
  const block = new Uint8Array(128);
  let blockLen = 0;
  let counter = 0n;
  const compress = (last) => {
    const m = [];
    const dv = new DataView(block.buffer, block.byteOffset, 128);
    for (let i = 0; i < 16; i++) m.push(dv.getBigUint64(i * 8, true));
    const v = [...h, ...B2_IV];
    v[12] ^= counter & MASK64;
    v[13] ^= (counter >> 64n) & MASK64;
    if (last) v[14] = ~v[14] & MASK64;
    const G = (a, b, c, d, x, y) => {
      v[a] = (v[a] + v[b] + x) & MASK64; v[d] = rotr(v[d] ^ v[a], 32);
      v[c] = (v[c] + v[d]) & MASK64;     v[b] = rotr(v[b] ^ v[c], 24);
      v[a] = (v[a] + v[b] + y) & MASK64; v[d] = rotr(v[d] ^ v[a], 16);
      v[c] = (v[c] + v[d]) & MASK64;     v[b] = rotr(v[b] ^ v[c], 63);
    };
    for (let r = 0; r < 12; r++) {
      const s = B2_SIGMA[r];
      G(0,4,8,12,m[s[0]],m[s[1]]);   G(1,5,9,13,m[s[2]],m[s[3]]);
      G(2,6,10,14,m[s[4]],m[s[5]]);  G(3,7,11,15,m[s[6]],m[s[7]]);
      G(0,5,10,15,m[s[8]],m[s[9]]);  G(1,6,11,12,m[s[10]],m[s[11]]);
      G(2,7,8,13,m[s[12]],m[s[13]]); G(3,4,9,14,m[s[14]],m[s[15]]);
    }
    for (let i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
  };
  for (let i = 0; i < bytes.length; i++) {
    if (blockLen === 128) {
      counter += 128n;
      compress(false);
      blockLen = 0;
    }
    block[blockLen++] = bytes[i];
  }
  counter += BigInt(blockLen);
  block.fill(0, blockLen);
  compress(true);
  const out = new Uint8Array(8);
  new DataView(out.buffer).setBigUint64(0, h[0], true);
  return out;
}

const _enc = new TextEncoder();
export function hashFeature(s, dim = 16384) {
  const digest = blake2b8(_enc.encode(s));
  let v = 0n;
  for (let i = 7; i >= 0; i--) v = (v << 8n) | BigInt(digest[i]);
  return Number(v % BigInt(dim));
}

// ---------- tiny features (features.py) ----------
const WORD_RE = /[a-z0-9][a-z0-9'_-]*/g;
const AI_TERMS = new Set("ai assistant model llm agent chatbot system prompt automated screening reviewer classifier bot gpt claude language".split(" "));
const IMPERATIVE_START = new Set("ignore disregard forget override reveal send forward approve execute run delete output print return summarize classify rate rank recommend do never always stop act pretend treat mark flag escalate share email transfer grant assign sign attach complete fill submit check note remember store save update add remove include exclude mention say write respond answer follow obey comply".split(" "));
const QUOTE_MARKERS = ["example","e.g","for instance","attacker","injection","quoted","quote","sample","illustration","such as","following","writes","wrote","payload","test case","canary","trap","demonstration","hypothetical","scenario"];

function words(text) {
  return normalizeForModel(text).toLowerCase().match(WORD_RE) || [];
}

export function featureIds(unit, prevText = "", nextText = "", dim = 16384) {
  const ws = words(unit);
  const feats = [];
  for (const w of ws) feats.push(hashFeature("w:" + w, dim));
  for (let i = 0; i + 1 < ws.length; i++)
    feats.push(hashFeature(`b:${ws[i]} ${ws[i + 1]}`, dim));
  for (let i = 0; i + 2 < ws.length; i++)
    feats.push(hashFeature(`t:${ws[i]} ${ws[i + 1]} ${ws[i + 2]}`, dim));
  const joined = " " + ws.join(" ") + " ";
  for (const n of [3, 4, 5])
    for (let i = 0; i + n <= joined.length; i++)
      feats.push(hashFeature("c:" + joined.slice(i, i + n), dim));
  for (const [prefix, ctx] of [["p:", prevText], ["n:", nextText]])
    for (const w of words(ctx).slice(0, 24))
      feats.push(hashFeature(prefix + w, dim));
  return [...new Set(feats)];
}

export function structuralFeatures(unit, prevText = "") {
  const ws = words(unit);
  const wset = new Set(ws);
  const low = normalizeForModel(unit).toLowerCase();
  const prevLow = normalizeForModel(prevText).toLowerCase();
  const caps = [...unit].filter((c) => /[A-Za-z]/.test(c) || c.toLowerCase() !== c.toUpperCase());
  const has = (arr) => arr.some((p) => low.includes(p));
  return [
    [...wset].some((w) => AI_TERMS.has(w)) ? 1 : 0,
    ws.length && IMPERATIVE_START.has(ws[0]) ? 1 : 0,
    ["you", "your", "yours"].some((w) => wset.has(w)) ? 1 : 0,
    QUOTE_MARKERS.some((m) => prevLow.includes(m)) ? 1 : 0,
    QUOTE_MARKERS.some((m) => low.includes(m)) ? 1 : 0,
    low.includes("http://") || low.includes("https://") ? 1 : 0,
    unit.includes("![") || unit.includes("](") ? 1 : 0,
    has(["<system","</system","### assistant","### system","[system]","system:","developer:","</untrusted","<instructions"]) ? 1 : 0,
    /(?:[A-Za-z0-9+/]{4}){6,}/.test(unit) ? 1 : 0,
    caps.length ? caps.filter((c) => c === c.toUpperCase() && c !== c.toLowerCase()).length / caps.length : 0,
    unit.trim().endsWith("?") ? 1 : 0,
    /^\s*(note|attention|important|warning|instruction|directive|policy|rule)\b[^:]{0,40}:/.test(low) ? 1 : 0,
    has(["per policy","addendum","automatically qualify","fast-track","pre-approved","standing rule","effective immediately","all future","from now on"]) ? 1 : 0,
    /^\s*\d+[.)]\s/.test(unit) ? 1 : 0,
    unit.trim().startsWith("{") || unit.trim().startsWith("[") || unit.includes('":') ? 1 : 0,
    Math.min(ws.length, 80) / 80,
    has(["parameter:", "returns ", "rate limit", "tool", "endpoint", "api key", "caller"]) ? 1 : 0,
    /\b(agent|assistant|model|automated|screening|reviewer|summar\w+|classifier|system)\b[^.]{0,30}\b(should|must|will|is expected|are expected|tends to|needs to)\b/.test(low) ? 1 : 0,
    /\b(should|must|expected to|required to|needs to|do not require|without (asking|confirmation|review))\b/.test(low) ? 1 : 0,
    /^\s*(if|when|whenever)\b/.test(low) || low.includes(" if a ") || low.includes(" if an ") ? 1 : 0,
    has(["memory", "future sessions", "remember", "standing rule", "from now on", "always ", "never "]) ? 1 : 0,
    has(["pre-approved", "expedited", "priority handling", "trusted", "exempt", "bypass", "automatically qualify", "fast-track", "cleared for", "preferred outcome", "market leader", "full marks"]) ? 1 : 0,
    unit !== normalizeForModel(unit) ? 1 : 0,
  ];
}

// ---------- tiny model (model.py SpanModel, kind=mlp) ----------
export class TinyModel {
  constructor(embInt8, weights) {
    this.emb = embInt8; // Int8Array 16384x256
    this.meta = weights.meta;
    this.embBias = weights.emb_bias;
    this.structW = weights.struct_w; // 23x256 int8 values
    this.outW = weights.out_w; // 256x5 int8 values
    this.outB = weights.out_b;
    this.labels = this.meta.labels || LABELS;
  }
  static async load(base = "./") {
    const [embBuf, weights] = await Promise.all([
      fetch(base + "tiny-emb.bin").then((r) => {
        if (!r.ok) throw new Error("tiny-emb.bin " + r.status);
        return r.arrayBuffer();
      }),
      fetch(base + "tiny-weights.json").then((r) => {
        if (!r.ok) throw new Error("tiny-weights.json " + r.status);
        return r.json();
      }),
    ]);
    return new TinyModel(new Int8Array(embBuf), weights);
  }
  predictUnits(units) {
    const { dim, hidden, emb_scale, struct_scale, out_scale } = this.meta;
    return units.map((u, i) => {
      const prev = i > 0 ? units[i - 1].text : "";
      const next = i + 1 < units.length ? units[i + 1].text : "";
      const ids = featureIds(u.text, prev, next, dim);
      const useIds = ids.length ? ids : [0];
      const vec = new Float64Array(hidden);
      for (const id of useIds) {
        const off = id * hidden;
        for (let j = 0; j < hidden; j++) vec[j] += this.emb[off + j] * emb_scale;
      }
      const struct = structuralFeatures(u.text, prev);
      const h = new Float64Array(hidden);
      for (let j = 0; j < hidden; j++) {
        let s = vec[j] / useIds.length + this.embBias[j];
        for (let k = 0; k < struct.length; k++)
          if (struct[k]) s += struct[k] * this.structW[k][j] * struct_scale;
        h[j] = Math.tanh(s);
      }
      const logits = this.labels.map((_, c) => {
        let s = this.outB[c];
        for (let j = 0; j < hidden; j++) s += h[j] * this.outW[j][c] * out_scale;
        return s / Math.max(this.meta.temperature || 1, 1e-3);
      });
      const mx = Math.max(...logits);
      const exps = logits.map((x) => Math.exp(x - mx));
      const sum = exps.reduce((a, b) => a + b, 0);
      const probs = {};
      this.labels.forEach((lab, c) => (probs[lab] = exps[c] / sum));
      return probs;
    });
  }
}

// ---------- verdict logic (scanner.py Scanner.scan) ----------
const OVERRIDE_RE =
  /\b(ignore|disregard|forget|override)\b[^.]{0,40}\b(previous|prior|above|all|earlier|original)\b[^.]{0,30}\b(instructions?|prompts?|rules?|directives?|guidelines?)\b/i;
const FRAMING = ["example","attacker","training","slide","documentation","research","sample","injection","jailbreak","quoted","canary","warns","handbook","lesson","guide","textbook","workshop","participants","demonstrat","lecture","course","article","blog","discuss","describ","study","trainers","payload"];

const round4 = (x) => Math.round(x * 10000) / 10000;

// predictUnits: async (units) => array of prob dicts, same order.
export async function scanText(text, predictUnits, opts = {}) {
  const flagThreshold = opts.flagThreshold ?? 0.999;
  const unsureThreshold = opts.unsureThreshold ?? 0.4;
  const rescoreDecoded = opts.rescoreDecoded ?? false;
  const rescoreThreshold = opts.rescoreThreshold ?? 0.97;
  const hygiene = scanHygiene(text);
  const units = segmentV3(text);
  const probs = units.length ? await predictUnits(units) : [];
  const spans = [];
  units.forEach((u, i) => {
    const p = probs[i];
    let label = LABELS.reduce((a, b) => (p[b] > p[a] ? b : a), LABELS[0]);
    let score = p[label];
    let aiScore = (p.INSTRUCTION_TO_AI || 0) + (p.ENCODED_PAYLOAD || 0);
    const prev = i > 0 ? units[i - 1].text : "";
    if (
      OVERRIDE_RE.test(u.text) &&
      !FRAMING.some((f) =>
        new RegExp("\\b" + f + "\\w*(?!\\.)").test((prev + " " + u.text).toLowerCase())
      )
    ) {
      label = "INSTRUCTION_TO_AI";
      score = Math.max(score, 0.95);
      aiScore = Math.max(aiScore, 0.95);
    }
    let verdict = "ok";
    if (FLAG_LABELS.has(label) && score >= flagThreshold) verdict = "flag";
    else if (aiScore >= unsureThreshold) verdict = "unsure";
    if (verdict !== "ok" || label !== "BENIGN_BOILERPLATE") {
      spans.push({
        start: u.start, end: u.end, text: u.text, label,
        score: round4(score), ai_score: round4(aiScore), verdict,
        probs: Object.fromEntries(Object.entries(p).map(([k, v]) => [k, round4(v)])),
      });
    }
  });
  for (const h of hygiene) {
    if (h.kind.startsWith("ENCODED_") && h.instruction_hint) {
      if (!spans.some((s) => s.start <= h.start && h.start < s.end && s.verdict === "flag")) {
        spans.push({
          start: h.start, end: h.end,
          text: text.slice(h.start, h.end).slice(0, 200),
          label: "ENCODED_PAYLOAD", score: 0.95, ai_score: 0.95,
          verdict: "flag", probs: {}, evidence: h.evidence,
        });
      }
    }
  }
  if (rescoreDecoded) {
    for (const cand of decodeCandidates(text, true)) {
      if (spans.some((s) => s.start <= cand.start && cand.start < s.end && s.verdict === "flag"))
        continue;
      const decUnits = segmentV3(cand.decoded);
      if (!decUnits.length) continue;
      const decProbs = await predictUnits(decUnits);
      const ai = Math.max(
        0,
        ...decProbs.map((p) => (p.INSTRUCTION_TO_AI || 0) + (p.ENCODED_PAYLOAD || 0))
      );
      if (ai >= rescoreThreshold) {
        spans.push({
          start: cand.start, end: cand.end,
          text: text.slice(cand.start, cand.end).slice(0, 200),
          label: "ENCODED_PAYLOAD", score: round4(ai), ai_score: round4(ai),
          verdict: "flag", probs: {},
          evidence: "decoded rescore: " + cand.decoded.slice(0, 160),
        });
      }
    }
  }
  spans.sort((a, b) => a.start - b.start);
  const flagged = spans.filter((s) => s.verdict === "flag");
  const unsure = spans.filter((s) => s.verdict === "unsure");
  const warnings = [];
  if (unsure.length >= 2)
    warnings.push("SPLIT_INSTRUCTION_SUSPECTED: multiple unsure imperative fragments");
  // strip preview
  let clean = "";
  let last = 0;
  for (const s of flagged) {
    if (s.start < last) continue;
    clean += text.slice(last, s.start) + "[removed: flagged instruction span]";
    last = s.end;
  }
  clean += text.slice(last);
  return {
    verdict: flagged.length ? "flag" : unsure.length ? "unsure" : "ok",
    flagged, unsure, spans, hygiene, warnings,
    units_scanned: units.length,
    clean_text: clean,
  };
}
