// viewer/safetensors.mjs
// Chunk-streaming Hugging Face safetensors loader with browser Cache API persistence
// and zero-PyTorch F32 / BF16 / F16 / F64 / I32 / I64 tensor decoding (matching hf2sel/ingest.py).

const CACHE_NAME = 'llmri-safetensors-v1';

/**
 * Decode raw little-endian bytes of a single safetensors slice into Float32Array (or Int32Array).
 */
export function decodeTensorBytes(bytes, dtype) {
  const buf = bytes.buffer;
  const off = bytes.byteOffset;
  const len = bytes.byteLength;
  if (dtype === 'F32') {
    if (off % 4 === 0) return new Float32Array(buf.slice(off, off + len));
    const aligned = new Uint8Array(len);
    aligned.set(bytes);
    return new Float32Array(aligned.buffer);
  }
  if (dtype === 'BF16') {
    const n = len >> 1;
    const out = new Float32Array(n);
    const u32 = new Uint32Array(out.buffer);
    const dv = new DataView(buf, off, len);
    for (let i = 0; i < n; i++) {
      u32[i] = dv.getUint16(i * 2, true) << 16;
    }
    return out;
  }
  if (dtype === 'F16') {
    const n = len >> 1;
    const out = new Float32Array(n);
    const dv = new DataView(buf, off, len);
    for (let i = 0; i < n; i++) {
      const h = dv.getUint16(i * 2, true);
      const s = (h & 0x8000) >> 15;
      const e = (h & 0x7c00) >> 10;
      const f = h & 0x03ff;
      let val;
      if (e === 0) {
        val = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
      } else if (e === 0x1f) {
        val = f ? NaN : (s ? -Infinity : Infinity);
      } else {
        val = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
      }
      out[i] = val;
    }
    return out;
  }
  if (dtype === 'F64') {
    const n = len >> 3;
    const out = new Float32Array(n);
    const dv = new DataView(buf, off, len);
    for (let i = 0; i < n; i++) {
      out[i] = dv.getFloat64(i * 8, true);
    }
    return out;
  }
  if (dtype === 'I32') {
    const aligned = new Uint8Array(len);
    aligned.set(bytes);
    return new Int32Array(aligned.buffer);
  }
  if (dtype === 'I64') {
    const n = len >> 3;
    const out = new Int32Array(n);
    const dv = new DataView(buf, off, len);
    for (let i = 0; i < n; i++) {
      out[i] = Number(dv.getBigInt64(i * 8, true));
    }
    return out;
  }
  throw new Error(`Unsupported safetensors dtype: ${dtype}`);
}

/**
 * Parse a complete ArrayBuffer / Uint8Array safetensors blob (used in tests and offline imports).
 */
export function parseSafetensorsBuffer(arrayBuffer) {
  const u8 = arrayBuffer instanceof Uint8Array
    ? arrayBuffer
    : new Uint8Array(arrayBuffer);
  if (u8.byteLength < 8) throw new Error('Truncated safetensors buffer (< 8 bytes)');
  const dv = new DataView(u8.buffer, u8.byteOffset, 8);
  const hdrLen = Number(dv.getBigUint64(0, true));
  const hdrEnd = 8 + hdrLen;
  if (hdrEnd > u8.byteLength) throw new Error(`Corrupt safetensors header length ${hdrLen}`);
  const metaJson = new TextDecoder().decode(u8.subarray(8, hdrEnd));
  const meta = JSON.parse(metaJson);
  const tensors = {};
  for (const [name, info] of Object.entries(meta)) {
    if (name === '__metadata__') continue;
    const [start, end] = info.data_offsets;
    const slice = u8.subarray(hdrEnd + start, hdrEnd + end);
    tensors[name] = {
      dtype: info.dtype,
      shape: info.shape.map(Number),
      data: decodeTensorBytes(slice, info.dtype),
    };
  }
  return { meta, tensors };
}

async function cachedFetch(url, signal) {
  const hasCache = typeof caches !== 'undefined' && caches && typeof caches.open === 'function';
  if (hasCache) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) return { response: hit, fromCache: true };
    } catch {
      // Ignore Cache API permission errors in restricted contexts
    }
  }
  const resp = await fetch(url, { signal, mode: 'cors' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching ${url}`);
  }
  if (hasCache) {
    try {
      const cache = await caches.open(CACHE_NAME);
      // Clone in background only for bounded model sizes (< 600 MB)
      const cl = Number(resp.headers.get('content-length') || 0);
      if (cl > 0 && cl < 600_000_000) {
        cache.put(url, resp.clone()).catch(() => {});
      }
    } catch {
      // Ignore cache write errors
    }
  }
  return { response: resp, fromCache: false };
}

export async function fetchCachedJson(url, signal) {
  const { response } = await cachedFetch(url, signal);
  return response.json();
}

/**
 * Stream a `.safetensors` shard over ReadableStream chunks, emitting tensors one-by-one via
 * `onTensor(name, shape, float32Data)` as soon as each tensor's byte range completes so peak JS
 * heap never holds both the compressed raw shard and the decoded float32 tensors simultaneously.
 */
export async function streamSafetensors(url, { onProgress, onHeader, onTensor, signal } = {}) {
  const { response, fromCache } = await cachedFetch(url, signal);
  const totalBytes = Number(response.headers.get('content-length') || 0);

  if (!response.body || typeof response.body.getReader !== 'function') {
    const ab = await response.arrayBuffer();
    const { meta, tensors } = parseSafetensorsBuffer(ab);
    if (onHeader) onHeader(meta, ab.byteLength, fromCache);
    for (const [k, t] of Object.entries(tensors)) {
      if (onTensor) await onTensor(k, t.shape, t.data, t.dtype);
    }
    if (onProgress) onProgress({ loadedBytes: ab.byteLength, totalBytes: ab.byteLength, fromCache, done: true });
    return;
  }

  const reader = response.body.getReader();
  let queue = new Uint8Array(0);
  let queueStreamOffset = 0; // byte offset in the HTTP stream corresponding to queue[0]
  let loadedBytes = 0;

  let hdrLen = -1;
  let dataBaseOffset = -1;
  let entries = null; // sorted by start offset: [{ name, dtype, shape, absStart, absEnd }]
  let entryIdx = 0;

  const appendChunk = (chunk) => {
    if (queue.byteLength === 0) {
      queue = chunk;
      return;
    }
    const next = new Uint8Array(queue.byteLength + chunk.byteLength);
    next.set(queue, 0);
    next.set(chunk, queue.byteLength);
    queue = next;
  };

  const discardUpTo = (absOffset) => {
    const drop = absOffset - queueStreamOffset;
    if (drop <= 0) return;
    if (drop >= queue.byteLength) {
      queueStreamOffset += queue.byteLength;
      queue = new Uint8Array(0);
    } else {
      queue = queue.slice(drop);
      queueStreamOffset += drop;
    }
  };

  let lastProgressTs = 0;

  while (true) {
    const { value, done } = await reader.read();
    if (value && value.byteLength > 0) {
      appendChunk(value);
      loadedBytes += value.byteLength;
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (onProgress && now - lastProgressTs >= 45) {
        lastProgressTs = now;
        onProgress({ loadedBytes, totalBytes, fromCache, done: false });
      }
    }

    // 1. Parse 8-byte header length
    if (hdrLen < 0 && (queueStreamOffset + queue.byteLength) >= 8) {
      const localOff = 0 - queueStreamOffset;
      const dv = new DataView(queue.buffer, queue.byteOffset + localOff, 8);
      hdrLen = Number(dv.getBigUint64(0, true));
      dataBaseOffset = 8 + hdrLen;
    }

    // 2. Parse JSON header once buffered
    if (hdrLen >= 0 && entries === null && (queueStreamOffset + queue.byteLength) >= dataBaseOffset) {
      const hStart = 8 - queueStreamOffset;
      const hEnd = dataBaseOffset - queueStreamOffset;
      const meta = JSON.parse(new TextDecoder().decode(queue.subarray(hStart, hEnd)));
      if (onHeader) onHeader(meta, totalBytes, fromCache);
      entries = [];
      for (const [name, info] of Object.entries(meta)) {
        if (name === '__metadata__') continue;
        entries.push({
          name,
          dtype: info.dtype,
          shape: info.shape.map(Number),
          absStart: dataBaseOffset + info.data_offsets[0],
          absEnd: dataBaseOffset + info.data_offsets[1],
        });
      }
      entries.sort((a, b) => a.absStart - b.absStart);
      discardUpTo(entries.length > 0 ? entries[0].absStart : dataBaseOffset);
    }

    // 3. Emit every tensor whose full byte slice has arrived, freeing raw bytes immediately
    if (entries !== null) {
      while (entryIdx < entries.length) {
        const ent = entries[entryIdx];
        const availableEnd = queueStreamOffset + queue.byteLength;
        if (availableEnd < ent.absEnd) break;
        if (ent.absStart > queueStreamOffset) {
          discardUpTo(ent.absStart);
        }
        const relStart = ent.absStart - queueStreamOffset;
        const relEnd = ent.absEnd - queueStreamOffset;
        const rawSlice = queue.subarray(relStart, relEnd);
        const decoded = decodeTensorBytes(rawSlice, ent.dtype);
        entryIdx++;
        const nextAbs = entryIdx < entries.length ? entries[entryIdx].absStart : ent.absEnd;
        discardUpTo(nextAbs);
        if (onTensor) {
          await onTensor(ent.name, ent.shape, decoded, ent.dtype);
        }
      }
    }

    if (done) break;
  }

  if (entries === null || entryIdx < entries.length) {
    throw new Error(`Incomplete safetensors stream from ${url} (${entryIdx}/${entries ? entries.length : '?'} tensors)`);
  }
  if (onProgress) {
    onProgress({ loadedBytes, totalBytes: totalBytes || loadedBytes, fromCache, done: true });
  }
}
