// viewer/tokenizer.mjs
// Pure client-side Hugging Face `tokenizer.json` BPE encoder & decoder supporting both:
//   1. ByteLevel BPE (GPT-2, SmolLM2, Llama-3, Qwen2, SmolVLM)
//   2. SentencePiece / Metaspace `▁` BPE with `<0xHH>` ByteFallback (Llama-2, TinyLLama)
// Includes `pad_token_id` -> `eos_token_id` invariant per owl/components/webgpu-model-runner.md.

function buildBytesToUnicode() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Map();
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    b2u.set(bs[i], ch);
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

const { b2u: BYTE_TO_UNICODE, u2b: UNICODE_TO_BYTE } = buildBytesToUnicode();

const GPT2_SPLIT_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const DIGIT_SPLIT_RE = /\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class HFTokenizer {
  constructor(tokenizerJson, configJson = {}) {
    const model = tokenizerJson.model || {};
    this.vocab = new Map(Object.entries(model.vocab || {}));
    this.idToToken = new Map();
    for (const [tok, id] of this.vocab.entries()) {
      this.idToToken.set(Number(id), tok);
    }
    this.addedTokens = new Map();
    this.specialIds = new Set();
    for (const at of tokenizerJson.added_tokens || []) {
      const id = Number(at.id);
      this.vocab.set(at.content, id);
      this.idToToken.set(id, at.content);
      this.addedTokens.set(at.content, id);
      if (at.special) this.specialIds.add(id);
    }

    this.merges = new Map();
    const rawMerges = model.merges || [];
    for (let i = 0; i < rawMerges.length; i++) {
      const m = rawMerges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(' ', '\u0000');
      if (!this.merges.has(key)) this.merges.set(key, i);
    }

    // Detect SentencePiece (`▁`) vs ByteLevel (`Ġ`)
    const normStr = JSON.stringify(tokenizerJson.normalizer || {});
    const preStr = JSON.stringify(tokenizerJson.pre_tokenizer || {});
    const decStr = JSON.stringify(tokenizerJson.decoder || {});
    const postStr = JSON.stringify(tokenizerJson.post_processor || {});

    this.isSentencePiece =
      normStr.includes('\u2581') ||
      decStr.includes('\u2581') ||
      (this.vocab.has('\u2581') && !this.vocab.has('\u0120the'));
    this.isByteLevel = !this.isSentencePiece && (preStr.includes('ByteLevel') || decStr.includes('ByteLevel') || this.vocab.has('\u0120the'));
    this.splitDigits = preStr.includes('"individual_digits":true');
    this.prependBos = postStr.includes('<s>') && this.vocab.has('<s>');

    this.bosTokenId = configJson.bos_token_id ?? (this.vocab.get('<s>') ?? this.vocab.get('<|endoftext|>') ?? null);
    const rawEos = configJson.eos_token_id ?? (this.vocab.get('</s>') ?? this.vocab.get('<|im_end|>') ?? this.vocab.get('<|endoftext|>') ?? 2);
    this.eosTokenId = Array.isArray(rawEos) ? rawEos[0] : rawEos;
    // OWL invariant: pad_token_id defaults to eos_token_id whenever omitted
    this.padTokenId = configJson.pad_token_id != null ? configJson.pad_token_id : this.eosTokenId;
    this.unkTokenId = this.vocab.get(model.unk_token || '<unk>') ?? 0;
    this.bpeCache = new Map();
  }

  _bpe(symbols) {
    const cacheKey = symbols.join('\u0001');
    const cached = this.bpeCache.get(cacheKey);
    if (cached) return cached;

    let word = symbols.slice();
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.merges.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      const a = word[bestIdx];
      const b = word[bestIdx + 1];
      const merged = a + b;
      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          next.push(merged);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }
    if (this.bpeCache.size > 8192) this.bpeCache.clear();
    this.bpeCache.set(cacheKey, word);
    return word;
  }

  encode(text, { addSpecialTokens = true } = {}) {
    const ids = [];
    if (addSpecialTokens && this.prependBos && this.bosTokenId != null) {
      ids.push(this.bosTokenId);
    }
    if (!text) return ids;

    if (this.isSentencePiece) {
      const normalized = '\u2581' + text.replace(/ /g, '\u2581');
      const chars = Array.from(normalized);
      const pieces = this._bpe(chars);
      const enc = new TextEncoder();
      for (const p of pieces) {
        const id = this.vocab.get(p);
        if (id !== undefined) {
          ids.push(id);
        } else {
          for (const b of enc.encode(p)) {
            const hexTok = `<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`;
            ids.push(this.vocab.get(hexTok) ?? this.unkTokenId);
          }
        }
      }
      return ids;
    }

    // ByteLevel BPE (GPT-2 / SmolLM2 / Qwen2)
    const enc = new TextEncoder();
    const regex = this.splitDigits ? DIGIT_SPLIT_RE : GPT2_SPLIT_RE;
    const chunks = text.match(regex) || [text];
    for (const chunk of chunks) {
      const bytes = enc.encode(chunk);
      const syms = new Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) {
        syms[i] = BYTE_TO_UNICODE.get(bytes[i]);
      }
      const pieces = this._bpe(syms);
      for (const p of pieces) {
        const id = this.vocab.get(p);
        if (id !== undefined) ids.push(id);
        else ids.push(this.unkTokenId);
      }
    }
    return ids;
  }

  decodeToken(tokenId) {
    const tok = this.idToToken.get(Number(tokenId));
    if (tok === undefined) return `<id:${tokenId}>`;
    if (this.specialIds.has(Number(tokenId))) return '';

    if (this.isSentencePiece) {
      const hexMatch = /^<0x([0-9A-Fa-f]{2})>$/.exec(tok);
      if (hexMatch) {
        return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array([parseInt(hexMatch[1], 16)]));
      }
      return tok.replace(/\u2581/g, ' ');
    }

    if (this.isByteLevel) {
      const bytes = [];
      for (const ch of tok) {
        const b = UNICODE_TO_BYTE.get(ch);
        if (b !== undefined) bytes.push(b);
        else {
          for (const ub of new TextEncoder().encode(ch)) bytes.push(ub);
        }
      }
      return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(bytes));
    }

    return tok;
  }

  decode(tokenIds, { skipSpecialTokens = true } = {}) {
    if (this.isByteLevel) {
      const bytes = [];
      for (const id of tokenIds) {
        if (skipSpecialTokens && this.specialIds.has(Number(id))) continue;
        const tok = this.idToToken.get(Number(id));
        if (!tok) continue;
        for (const ch of tok) {
          const b = UNICODE_TO_BYTE.get(ch);
          if (b !== undefined) bytes.push(b);
          else for (const ub of new TextEncoder().encode(ch)) bytes.push(ub);
        }
      }
      return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(bytes));
    }

    let out = '';
    const pendingBytes = [];
    const flushBytes = () => {
      if (pendingBytes.length > 0) {
        out += new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(pendingBytes));
        pendingBytes.length = 0;
      }
    };
    for (const id of tokenIds) {
      if (skipSpecialTokens && this.specialIds.has(Number(id))) continue;
      const tok = this.idToToken.get(Number(id));
      if (!tok) continue;
      const hexMatch = /^<0x([0-9A-Fa-f]{2})>$/.exec(tok);
      if (hexMatch) {
        pendingBytes.push(parseInt(hexMatch[1], 16));
      } else {
        flushBytes();
        out += tok.replace(/\u2581/g, ' ');
      }
    }
    flushBytes();
    return out.startsWith(' ') ? out.slice(1) : out;
  }

  formatTokenLabel(tokenId) {
    const raw = this.idToToken.get(Number(tokenId));
    if (raw === undefined) return `#${tokenId}`;
    if (this.specialIds.has(Number(tokenId))) return raw;
    const dec = this.decodeToken(tokenId);
    const clean = dec.replace(/\n/g, '\\n').replace(/\r/g, '\\r').replace(/\t/g, '\\t');
    return clean.length > 0 ? clean : raw;
  }
}
