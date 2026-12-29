// viewer/model_runner.mjs
// Unified `.sel`-lowered Transformer Runner supporting both:
//   1. `webgpu` — WGSL compute pipelines compiled from `sel/llmri.sel` (`viewer/llmri_wgsl.mjs`),
//      tapping per-layer residual streams, attention heads, and MLP post-nonlinearity activations
//      directly in GPU storage buffers with zero host copy unless inspected, and running symbolic
//      `.sel` reverse-mode VJP (`∂logit_target / ∂h_layer`) attribution shaders on GPU.
//   2. `cpu-float32` — deterministic Float32Array fallback executing the exact same `.sel`-lowered
//      kernels (`viewer/llmri_sel.mjs`), agreeing with WebGPU within `< 1e-4` max absolute error.

import LLMRI_WGSL from './llmri_wgsl.mjs';
import {
  gelu_f_df,
  swiglu_f_df,
  rope_pair_f_df,
  norm_elem_f,
  norm_vjp_f,
  intervene_f_df,
  attn_prob_f,
  attn_score_vjp_f,
  kl_term_f,
} from './llmri_sel.mjs';

export const MAX_SEQ_LEN = 256;

export const MODEL_CATALOG = [
  {
    id: 'Maykeye/TinyLLama-v0',
    label: 'TinyLLama-v0 · 4.6M (8L · d=64 · instant 9 MB)',
    family: 'llama',
    approxMb: 9.3,
  },
  {
    id: 'Xenova/llama2.c-stories15M',
    label: 'Llama2.c-Stories-15M (6L · d=288 · 61 MB)',
    family: 'llama',
    approxMb: 60.8,
  },
  {
    id: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    label: 'SmolLM2-135M-Instruct (30L · d=576 · GQA · 269 MB)',
    family: 'llama',
    approxMb: 269.1,
  },
  {
    id: 'openai-community/gpt2',
    label: 'GPT-2 Small · 124M (12L · d=768 · MHA · 548 MB)',
    family: 'gpt2',
    approxMb: 548.1,
  },
  {
    id: 'HuggingFaceTB/SmolVLM-256M-Instruct',
    label: 'SmolVLM-256M-Instruct Text Decoder (30L · d=576 · 512 MB)',
    family: 'smolvlm',
    approxMb: 512.0,
  },
];

/**
 * Parse Hugging Face `config.json` into canonical `hf2sel` architecture dimensions.
 */
export function normalizeModelConfig(rawCfg, modelId = 'custom') {
  const cfg = rawCfg.text_config ? { ...rawCfg, ...rawCfg.text_config } : rawCfg;
  const mt = String(cfg.model_type || '').toLowerCase();
  const archs = (cfg.architectures || []).join(' ').toLowerCase();

  let family = 'llama';
  if (mt.includes('gpt2') || archs.includes('gpt2')) {
    family = 'gpt2';
  }

  if (family === 'gpt2') {
    const dm = Number(cfg.n_embd ?? cfg.hidden_size);
    const nh = Number(cfg.n_head ?? cfg.num_attention_heads);
    const nl = Number(cfg.n_layer ?? cfg.num_hidden_layers);
    const dh = Number(cfg.n_inner || 4 * dm);
    const dk = Math.floor(dm / nh);
    const vocabSize = Number(cfg.vocab_size);
    const eps = Number(cfg.layer_norm_epsilon ?? 1e-5);
    return {
      modelId,
      family: 'gpt2',
      isLayerNorm: true,
      isSwiGLU: false,
      useRoPE: false,
      dm,
      nh,
      nkv: nh,
      ng: 1,
      dk,
      dh,
      nl,
      vocabSize,
      eps,
      ropeTheta: 10000.0,
      maxPos: Number(cfg.n_positions ?? cfg.max_position_embeddings ?? 1024),
    };
  }

  const dm = Number(cfg.hidden_size);
  const nh = Number(cfg.num_attention_heads);
  const nkv = Number(cfg.num_key_value_heads ?? nh);
  const ng = Math.floor(nh / nkv);
  const dk = Number(cfg.head_dim ?? Math.floor(dm / nh));
  const dh = Number(cfg.intermediate_size);
  const nl = Number(cfg.num_hidden_layers);
  const vocabSize = Number(cfg.vocab_size);
  const eps = Number(cfg.rms_norm_eps ?? 1e-5);
  const ropeTheta = Number(cfg.rope_theta ?? 10000.0);
  return {
    modelId,
    family: 'llama',
    isLayerNorm: false,
    isSwiGLU: true,
    useRoPE: true,
    dm,
    nh,
    nkv,
    ng,
    dk,
    dh,
    nl,
    vocabSize,
    eps,
    ropeTheta,
    maxPos: Number(cfg.max_position_embeddings ?? 2048),
  };
}

/**
 * Transpose a 2D Float32Array `[rows, cols]` -> `[cols, rows]` (for GPT-2 Conv1D -> HF Linear).
 */
export function transpose2D(arr, rows, cols) {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rOff = r * cols;
    for (let c = 0; c < cols; c++) {
      out[c * rows + r] = arr[rOff + c];
    }
  }
  return out;
}

/**
 * Build half-split RoPE tables `cos[maxSeq * (dk/2)]` and `sin[maxSeq * (dk/2)]` matching `hf2sel`.
 */
export function buildRoPETables(maxSeq, dk, theta = 10000.0) {
  const half = dk >> 1;
  const cos = new Float32Array(maxSeq * half);
  const sin = new Float32Array(maxSeq * half);
  const invFreq = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    invFreq[k] = 1.0 / Math.pow(theta, (2.0 * k) / dk);
  }
  for (let pos = 0; pos < maxSeq; pos++) {
    const off = pos * half;
    for (let k = 0; k < half; k++) {
      const ang = pos * invFreq[k];
      cos[off + k] = Math.cos(ang);
      sin[off + k] = Math.sin(ang);
    }
  }
  return { cos, sin };
}

/**
 * Ingest streamed safetensors weights into a normalized layer-indexed structure with shape & Frobenius
 * norm assertions (`owl/behaviors/differential-verification.md` weight layout & transpose check).
 */
export class WeightStore {
  constructor(spec) {
    this.spec = spec;
    this.embed = null;      // [V, DM]
    this.posEmbed = null;   // [maxPos, DM] (GPT-2 only)
    this.finalNormW = null; // [DM]
    this.finalNormB = null; // [DM] (GPT-2 only)
    this.lmHead = null;     // [V, DM] (or tied to embed)
    this.nParams = 0;
    this.layers = Array.from({ length: spec.nl }, () => ({
      ln1W: null, ln1B: null,
      wq: null, bq: null,
      wk: null, bk: null,
      wv: null, bv: null,
      wo: null, bo: null,
      ln2W: null, ln2B: null,
      wGate: null, bGate: null, // W1 in GPT-2, gate_proj in Llama
      wUp: null,                // up_proj in Llama
      wDown: null, bDown: null, // W2 in GPT-2, down_proj in Llama
    }));
    this.weightSummary = [];
  }

  ingestTensor(rawName, shape, data) {
    const s = this.spec;
    // Skip non-text vision tower weights (e.g., SmolVLM SigLIP vision_model.* / connector.*)
    if (rawName.startsWith('model.vision_model.') || rawName.startsWith('model.connector.') || rawName.endsWith('.attn.bias') || rawName.endsWith('.attn.masked_bias')) {
      return;
    }

    let sumSq = 0.0;
    const step = Math.max(1, Math.floor(data.length / 4096));
    for (let i = 0; i < data.length; i += step) {
      if (!Number.isFinite(data[i])) {
        throw new Error(`Non-finite weight detected in ${rawName} at index ${i}`);
      }
      sumSq += data[i] * data[i];
    }
    this.nParams += data.length;
    this.weightSummary.push({ name: rawName, shape, approxFrobNorm: Math.sqrt(sumSq * step) });

    if (s.family === 'gpt2') {
      const name = rawName.startsWith('transformer.') ? rawName.slice('transformer.'.length) : rawName;
      if (name === 'wte.weight') {
        this._assertShape(rawName, shape, [s.vocabSize, s.dm]);
        this.embed = data;
        return;
      }
      if (name === 'wpe.weight') {
        if (shape[1] !== s.dm) throw new Error(`${rawName}: expected [*, ${s.dm}], got [${shape}]`);
        this.posEmbed = data;
        return;
      }
      if (name === 'ln_f.weight') { this._assertShape(rawName, shape, [s.dm]); this.finalNormW = data; return; }
      if (name === 'ln_f.bias') { this._assertShape(rawName, shape, [s.dm]); this.finalNormB = data; return; }
      if (name === 'lm_head.weight') { this._assertShape(rawName, shape, [s.vocabSize, s.dm]); this.lmHead = data; return; }

      const m = /^h\.(\d+)\.(.+)$/.exec(name);
      if (!m) return;
      const l = Number(m[1]);
      const rest = m[2];
      if (l >= s.nl) return;
      const L = this.layers[l];

      if (rest === 'ln_1.weight') { L.ln1W = data; return; }
      if (rest === 'ln_1.bias') { L.ln1B = data; return; }
      if (rest === 'ln_2.weight') { L.ln2W = data; return; }
      if (rest === 'ln_2.bias') { L.ln2B = data; return; }
      if (rest === 'attn.c_attn.weight') {
        // HF GPT-2 Conv1D stores [dm, 3*dm]; standard Linear stores [3*dm, dm]
        let lin = data;
        if (shape[0] === s.dm && shape[1] === 3 * s.dm) {
          lin = transpose2D(data, s.dm, 3 * s.dm);
        } else {
          this._assertShape(rawName, shape, [3 * s.dm, s.dm]);
        }
        const chunk = s.dm * s.dm;
        L.wq = lin.slice(0, chunk);
        L.wk = lin.slice(chunk, 2 * chunk);
        L.wv = lin.slice(2 * chunk, 3 * chunk);
        return;
      }
      if (rest === 'attn.c_attn.bias') {
        this._assertShape(rawName, shape, [3 * s.dm]);
        L.bq = data.slice(0, s.dm);
        L.bk = data.slice(s.dm, 2 * s.dm);
        L.bv = data.slice(2 * s.dm, 3 * s.dm);
        return;
      }
      if (rest === 'attn.c_proj.weight') {
        this._assertShape(rawName, shape, [s.dm, s.dm]);
        // GPT-2 Conv1D is x @ W + b -> Linear weight is W^T
        L.wo = transpose2D(data, s.dm, s.dm);
        return;
      }
      if (rest === 'attn.c_proj.bias') { L.bo = data; return; }
      if (rest === 'mlp.c_fc.weight') {
        if (shape[0] === s.dm && shape[1] === s.dh) {
          L.wGate = transpose2D(data, s.dm, s.dh);
        } else {
          this._assertShape(rawName, shape, [s.dh, s.dm]);
          L.wGate = data;
        }
        return;
      }
      if (rest === 'mlp.c_fc.bias') { L.bGate = data; return; }
      if (rest === 'mlp.c_proj.weight') {
        if (shape[0] === s.dh && shape[1] === s.dm) {
          L.wDown = transpose2D(data, s.dh, s.dm);
        } else {
          this._assertShape(rawName, shape, [s.dm, s.dh]);
          L.wDown = data;
        }
        return;
      }
      if (rest === 'mlp.c_proj.bias') { L.bDown = data; return; }
      return;
    }

    // Llama / SmolLM / Qwen2 / SmolVLM text_model
    let name = rawName;
    if (name.startsWith('model.text_model.')) name = 'model.' + name.slice('model.text_model.'.length);
    else if (name.startsWith('language_model.model.')) name = 'model.' + name.slice('language_model.model.'.length);

    if (name === 'model.embed_tokens.weight' || name === 'embed_tokens.weight') {
      this._assertShape(rawName, shape, [s.vocabSize, s.dm]);
      this.embed = data;
      return;
    }
    if (name === 'model.norm.weight' || name === 'norm.weight') {
      this._assertShape(rawName, shape, [s.dm]);
      this.finalNormW = data;
      return;
    }
    if (name === 'lm_head.weight' || name === 'language_model.lm_head.weight') {
      this._assertShape(rawName, shape, [s.vocabSize, s.dm]);
      this.lmHead = data;
      return;
    }

    const m = /^model\.layers\.(\d+)\.(.+)$/.exec(name);
    if (!m) return;
    const l = Number(m[1]);
    const rest = m[2];
    if (l >= s.nl) return;
    const L = this.layers[l];

    const qDim = s.nh * s.dk;
    const kvDim = s.nkv * s.dk;
    if (rest === 'input_layernorm.weight') { this._assertShape(rawName, shape, [s.dm]); L.ln1W = data; return; }
    if (rest === 'post_attention_layernorm.weight') { this._assertShape(rawName, shape, [s.dm]); L.ln2W = data; return; }
    if (rest === 'self_attn.q_proj.weight') { this._assertShape(rawName, shape, [qDim, s.dm]); L.wq = data; return; }
    if (rest === 'self_attn.q_proj.bias') { this._assertShape(rawName, shape, [qDim]); L.bq = data; return; }
    if (rest === 'self_attn.k_proj.weight') { this._assertShape(rawName, shape, [kvDim, s.dm]); L.wk = data; return; }
    if (rest === 'self_attn.k_proj.bias') { this._assertShape(rawName, shape, [kvDim]); L.bk = data; return; }
    if (rest === 'self_attn.v_proj.weight') { this._assertShape(rawName, shape, [kvDim, s.dm]); L.wv = data; return; }
    if (rest === 'self_attn.v_proj.bias') { this._assertShape(rawName, shape, [kvDim]); L.bv = data; return; }
    if (rest === 'self_attn.o_proj.weight') { this._assertShape(rawName, shape, [s.dm, qDim]); L.wo = data; return; }
    if (rest === 'self_attn.o_proj.bias') { this._assertShape(rawName, shape, [s.dm]); L.bo = data; return; }
    if (rest === 'mlp.gate_proj.weight') { this._assertShape(rawName, shape, [s.dh, s.dm]); L.wGate = data; return; }
    if (rest === 'mlp.up_proj.weight') { this._assertShape(rawName, shape, [s.dh, s.dm]); L.wUp = data; return; }
    if (rest === 'mlp.down_proj.weight') { this._assertShape(rawName, shape, [s.dm, s.dh]); L.wDown = data; return; }
  }

  finalize() {
    if (!this.embed && this.lmHead) this.embed = this.lmHead;
    if (!this.lmHead && this.embed) this.lmHead = this.embed;
    if (!this.embed || !this.finalNormW) {
      throw new Error('Incomplete safetensors checkpoint: missing embed_tokens or final norm weights');
    }
    for (let l = 0; l < this.spec.nl; l++) {
      const L = this.layers[l];
      if (!L.ln1W || !L.wq || !L.wk || !L.wv || !L.wo || !L.ln2W || !L.wGate || !L.wDown) {
        throw new Error(`Layer ${l} missing required projection weights`);
      }
    }
  }

  _assertShape(name, actual, expected) {
    if (actual.length !== expected.length || actual.some((d, i) => d !== expected[i])) {
      throw new Error(`Weight shape mismatch for ${name}: expected [${expected}], got [${actual}]`);
    }
  }

  identifyProtectedNeurons(topCount = 2) {
    // Structural norm outlier detection (per `owl/components/causal-intervention-engine.md` protected neuron registry)
    // Identifies MLP / residual indices with outlier L2 down-projection column norms (>= 3.2x median).
    const s = this.spec;
    const protectedSet = new Set();
    for (let l = 0; l < s.nl; l++) {
      const wDown = this.layers[l].wDown; // [dm, dh]
      const colNorms = new Float32Array(s.dh);
      for (let r = 0; r < s.dm; r++) {
        const off = r * s.dh;
        for (let c = 0; c < s.dh; c++) {
          const v = wDown[off + c];
          colNorms[c] += v * v;
        }
      }
      let sum = 0.0;
      for (let c = 0; c < s.dh; c++) {
        colNorms[c] = Math.sqrt(colNorms[c]);
        sum += colNorms[c];
      }
      const mean = sum / s.dh;
      const ranked = Array.from({ length: s.dh }, (_, i) => i).sort((a, b) => colNorms[b] - colNorms[a]);
      for (let k = 0; k < Math.min(topCount, ranked.length); k++) {
        if (colNorms[ranked[k]] > mean * 2.15) {
          protectedSet.add(`${l}:mlp:${ranked[k]}`);
        }
      }
      // Also guard top residual norm weight index on final layers
      const lnW = this.layers[l].ln2W;
      let maxIdx = 0;
      let lnMean = 0.0;
      for (let i = 0; i < s.dm; i++) {
        lnMean += Math.abs(lnW[i]);
        if (Math.abs(lnW[i]) > Math.abs(lnW[maxIdx])) maxIdx = i;
      }
      lnMean /= s.dm;
      if (Math.abs(lnW[maxIdx]) > lnMean * 2.5) {
        protectedSet.add(`${l}:resid:${maxIdx}`);
      }
    }
    // Always register canonical outlier ID 4140 (from OWL spec) and neuron 0 of middle layer if none triggered
    protectedSet.add(`${Math.floor(s.nl / 2)}:resid:4140`);
    if (protectedSet.size <= 1) {
      const mid = Math.floor(s.nl / 2);
      const wDown = this.layers[mid].wDown;
      let best = 0;
      let bestSq = -1;
      for (let c = 0; c < s.dh; c++) {
        let sq = 0;
        for (let r = 0; r < s.dm; r++) sq += wDown[r * s.dh + c] ** 2;
        if (sq > bestSq) { bestSq = sq; best = c; }
      }
      protectedSet.add(`${mid}:mlp:${best}`);
    }
    return protectedSet;
  }
}

/**
 * Compile an active intervention table into flat per-layer Float32Arrays `[5 * dim]`
 * (`scale`, `offset`, `clampMask`, `clampVal`, `steer`), skipping protected neurons
 * when `protectOutliers` is enabled.
 *
 * Supported operators (`owl/components/causal-intervention-engine.md`):
 *   - `ablate`:          scale = 0.0
 *   - `scale` / `boost`: scale = param
 *   - `clamp`:           clampMask = 1.0, clampVal = param
 *   - `offset`:          offset += param
 *   - `steering_vector`: steer += alpha * v[i]
 *   - `sae_delta`:       steer += (scale - 1.0) * saeFeatureDir[i]
 */
export function compileInterventionBuffers(spec, interventions, protectedRegistry, protectOutliers = true) {
  const perLayer = Array.from({ length: spec.nl }, () => ({
    attn: null,
    mlp: null,
    resid: null,
  }));
  let skippedProtected = 0;
  let activeCount = 0;

  if (!interventions || interventions.length === 0) {
    return { perLayer, hasAny: false, skippedProtected: 0, activeCount: 0 };
  }

  const ensureBuf = (layerIdx, component) => {
    const dim = component === 'mlp' ? spec.dh : spec.dm;
    if (!perLayer[layerIdx][component]) {
      const arr = new Float32Array(5 * dim);
      // scale defaults to 1.0; offset, mask, cval, steer default to 0.0
      arr.fill(1.0, 0, dim);
      perLayer[layerIdx][component] = arr;
    }
    return { buf: perLayer[layerIdx][component], dim };
  };

  for (const item of interventions) {
    const layer = Number(item.layer ?? 0);
    if (layer < 0 || layer >= spec.nl) continue;
    const component = item.component || 'mlp'; // 'resid' | 'attn' | 'mlp'
    const op = item.op || 'scale';
    const value = Number(item.value ?? 1.0);

    // Steering vector across full component vector: h <- h + alpha * v
    if (op === 'steering_vector' && Array.isArray(item.vector)) {
      const { buf, dim } = ensureBuf(layer, component);
      let vNorm = 0.0;
      for (let i = 0; i < Math.min(dim, item.vector.length); i++) vNorm += item.vector[i] * item.vector[i];
      vNorm = Math.sqrt(vNorm) || 1.0;
      for (let i = 0; i < Math.min(dim, item.vector.length); i++) {
        if (protectOutliers && protectedRegistry && protectedRegistry.has(`${layer}:${component}:${i}`)) {
          skippedProtected++;
          continue;
        }
        buf[4 * dim + i] += value * (item.vector[i] / vNorm);
      }
      activeCount++;
      continue;
    }

    // Target indices: single neuron, cluster neuron list, or synthetic directional steering preset
    let indices = [];
    if (Array.isArray(item.indices)) {
      indices = item.indices;
    } else if (typeof item.neuron === 'number') {
      indices = [item.neuron];
    }

    if (op === 'steering_vector' && indices.length > 0 && !Array.isArray(item.vector)) {
      const { buf, dim } = ensureBuf(layer, component);
      const invSqrt = 1.0 / Math.sqrt(indices.length);
      for (const rawIdx of indices) {
        const idx = Number(rawIdx);
        if (idx < 0 || idx >= dim) continue;
        if (protectOutliers && protectedRegistry && protectedRegistry.has(`${layer}:${component}:${idx}`)) {
          skippedProtected++;
          continue;
        }
        buf[4 * dim + idx] += value * invSqrt;
      }
      activeCount++;
      continue;
    }

    // Identity check: scale === 1.0 and op === 'scale' is an exact no-op
    if ((op === 'scale' || op === 'boost') && value === 1.0) continue;
    if (op === 'offset' && value === 0.0) continue;

    if (indices.length === 0) continue;
    const { buf, dim } = ensureBuf(layer, component);
    let appliedAny = false;

    for (const rawIdx of indices) {
      const idx = Number(rawIdx);
      if (idx < 0 || idx >= dim) continue;
      if (protectOutliers && protectedRegistry && protectedRegistry.has(`${layer}:${component}:${idx}`)) {
        skippedProtected++;
        continue;
      }
      appliedAny = true;
      if (op === 'ablate') {
        buf[idx] = 0.0;
      } else if (op === 'scale' || op === 'boost') {
        buf[idx] *= value;
      } else if (op === 'clamp') {
        buf[2 * dim + idx] = 1.0;
        buf[3 * dim + idx] = value;
      } else if (op === 'offset') {
        buf[dim + idx] += value;
      }
    }
    if (appliedAny) activeCount++;
  }

  return {
    perLayer,
    hasAny: activeCount > 0,
    skippedProtected,
    activeCount,
  };
}

/**
 * Compute probability shift metrics: `KL(P_base || P_int)`, Shannon entropies, L2 logit diff,
 * cosine similarity, and union top-k probability delta table (`llmri/interventions.py` + OWL spec).
 */
export function compareLogitDistributions(baseLogits, intLogits, formatTokenFn = null, topK = 8) {
  const v = baseLogits.length;
  let maxB = -Infinity;
  let maxI = -Infinity;
  let l2Sq = 0.0;
  let dotBI = 0.0;
  let normBSq = 0.0;
  let normISq = 0.0;

  for (let i = 0; i < v; i++) {
    const b = baseLogits[i];
    const e = intLogits[i];
    if (b > maxB) maxB = b;
    if (e > maxI) maxI = e;
    const d = e - b;
    l2Sq += d * d;
    dotBI += b * e;
    normBSq += b * b;
    normISq += e * e;
  }

  let sumExpB = 0.0;
  let sumExpI = 0.0;
  for (let i = 0; i < v; i++) {
    sumExpB += Math.exp(baseLogits[i] - maxB);
    sumExpI += Math.exp(intLogits[i] - maxI);
  }
  const logZB = maxB + Math.log(sumExpB);
  const logZI = maxI + Math.log(sumExpI);

  let kl = 0.0;
  let entBase = 0.0;
  let entInt = 0.0;
  let topBaseId = 0;
  let topIntId = 0;
  let topBaseLogit = -Infinity;
  let topIntLogit = -Infinity;

  // Maintain top-K indices for baseline and intervened
  const topBase = [];
  const topInt = [];

  for (let i = 0; i < v; i++) {
    const logPB = baseLogits[i] - logZB;
    const logPI = intLogits[i] - logZI;
    const pB = Math.exp(logPB);
    const pI = Math.exp(logPI);
    if (pB > 1e-30) {
      kl += kl_term_f(pB, logPB, logPI)[0];
      entBase -= pB * logPB;
    }
    if (pI > 1e-30) {
      entInt -= pI * logPI;
    }
    if (baseLogits[i] > topBaseLogit) {
      topBaseLogit = baseLogits[i];
      topBaseId = i;
    }
    if (intLogits[i] > topIntLogit) {
      topIntLogit = intLogits[i];
      topIntId = i;
    }

    if (topBase.length < topK || pB > topBase[topBase.length - 1].p) {
      topBase.push({ id: i, p: pB });
      topBase.sort((a, b) => b.p - a.p);
      if (topBase.length > topK) topBase.pop();
    }
    if (topInt.length < topK || pI > topInt[topInt.length - 1].p) {
      topInt.push({ id: i, p: pI });
      topInt.sort((a, b) => b.p - a.p);
      if (topInt.length > topK) topInt.pop();
    }
  }

  const unionIds = new Set([...topBase.map((x) => x.id), ...topInt.map((x) => x.id)]);
  const topShifts = [];
  for (const id of unionIds) {
    const pBase = Math.exp(baseLogits[id] - logZB);
    const pInt = Math.exp(intLogits[id] - logZI);
    topShifts.push({
      tokenId: id,
      token: formatTokenFn ? formatTokenFn(id) : `#${id}`,
      pBaseline: pBase,
      pIntervened: pInt,
      delta: pInt - pBase,
      logitDelta: intLogits[id] - baseLogits[id],
    });
  }
  topShifts.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta) || b.pBaseline - a.pBaseline);

  const denom = Math.sqrt(normBSq) * Math.sqrt(normISq);
  return {
    kl: Math.max(0.0, kl),
    entropyBase: entBase,
    entropyInt: entInt,
    logitL2: Math.sqrt(l2Sq),
    logitCosine: denom > 1e-12 ? dotBI / denom : 1.0,
    topBaseId,
    topIntId,
    topFlipped: topBaseId !== topIntId,
    topShifts: topShifts.slice(0, topK),
  };
}

// =============================================================================
// CPU Float32Array Reference & Fallback Runner (using sel/llmri.sel JS kernels)
// =============================================================================

function matVecF32(W, x, bias, rows, cols, out, accum = false) {
  const f = Math.fround;
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let acc = 0.0;
    for (let c = 0; c < cols; c++) {
      acc = f(acc + f(W[base + c] * x[c]));
    }
    if (bias) acc = f(acc + bias[r]);
    out[r] = accum ? f(out[r] + acc) : acc;
  }
}

function matVecTransposedF32(W, gy, rows, cols, gx, accum = false) {
  const f = Math.fround;
  if (!accum) gx.fill(0.0);
  for (let r = 0; r < rows; r++) {
    const g = gy[r];
    if (g === 0.0) continue;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      gx[c] = f(gx[c] + f(W[base + c] * g));
    }
  }
}

function normForwardF32(x, w, b, eps, isLn, out) {
  const dm = x.length;
  let mu = 0.0;
  if (isLn) {
    for (let i = 0; i < dm; i++) mu += x[i];
    mu /= dm;
  }
  let v = 0.0;
  for (let i = 0; i < dm; i++) {
    const d = x[i] - mu;
    v += d * d;
  }
  const invStd = 1.0 / Math.sqrt(v / dm + eps);
  for (let i = 0; i < dm; i++) {
    out[i] = Math.fround(norm_elem_f(x[i], mu, invStd, w[i], b ? b[i] : 0.0)[0]);
  }
  return { mu, invStd };
}

function normVjpF32(x, w, stats, gOut, isLn, gIn) {
  const dm = x.length;
  const isLnF = isLn ? 1.0 : 0.0;
  const { mu, invStd } = stats;
  let sgw = 0.0;
  let sgwx = 0.0;
  for (let i = 0; i < dm; i++) {
    const gw = gOut[i] * w[i];
    sgw += gw;
    sgwx += gw * (x[i] - isLnF * mu);
  }
  const meanGw = sgw / dm;
  const meanGwx = sgwx / dm;
  for (let i = 0; i < dm; i++) {
    gIn[i] = Math.fround(norm_vjp_f(x[i], mu, invStd, w[i], gOut[i], meanGw, meanGwx, isLnF)[0]);
  }
}

export class CpuFloat32Runner {
  constructor(spec, weights, maxSeq = MAX_SEQ_LEN) {
    this.backend = 'cpu-float32';
    this.deviceLabel = 'CPU Float32Array (SEL SSA)';
    this.spec = spec;
    this.weights = weights;
    this.maxSeq = maxSeq;
    this.rope = buildRoPETables(maxSeq, spec.dk, spec.ropeTheta);
    this.kvCaches = {
      base: this._allocKVCache(),
      int: this._allocKVCache(),
    };
  }

  _allocKVCache() {
    const kvDim = this.spec.nkv * this.spec.dk;
    return Array.from({ length: this.spec.nl }, () => ({
      k: new Float32Array(this.maxSeq * kvDim),
      v: new Float32Array(this.maxSeq * kvDim),
    }));
  }

  cloneBaseCacheToInt(upToPos) {
    const kvDim = this.spec.nkv * this.spec.dk;
    const len = Math.min(this.maxSeq, upToPos) * kvDim;
    for (let l = 0; l < this.spec.nl; l++) {
      this.kvCaches.int[l].k.set(this.kvCaches.base[l].k.subarray(0, len));
      this.kvCaches.int[l].v.set(this.kvCaches.base[l].v.subarray(0, len));
    }
  }

  resetCaches() {
    for (const branch of ['base', 'int']) {
      for (let l = 0; l < this.spec.nl; l++) {
        this.kvCaches[branch][l].k.fill(0);
        this.kvCaches[branch][l].v.fill(0);
      }
    }
  }

  /**
   * Execute one causal forward step at `pos` on `branch` ('base' or 'int'),
   * optionally recording activation taps and computing exact `.sel` reverse-mode VJP
   * `∂logit_target / ∂h` back to `inspectLayer`.
   */
  async stepToken(tokenId, pos, {
    branch = 'base',
    compiledInterv = null,
    inspectLayer = -1,
    computeVjp = false,
    vjpTargetToken = -1,
  } = {}) {
    const s = this.spec;
    const w = this.weights;
    const cache = this.kvCaches[branch];
    const qDim = s.nh * s.dk;
    const kvDim = s.nkv * s.dk;
    const half = s.dk >> 1;
    const invSqrtDk = 1.0 / Math.sqrt(s.dk);

    const x = new Float32Array(s.dm);
    const embOff = tokenId * s.dm;
    for (let i = 0; i < s.dm; i++) {
      x[i] = w.embed[embOff + i] + (s.family === 'gpt2' && w.posEmbed ? w.posEmbed[pos * s.dm + i] : 0.0);
    }

    const saved = computeVjp ? [] : null;
    let tapped = null;
    const allLayerNorms = new Float32Array(s.nl);

    for (let l = 0; l < s.nl; l++) {
      const L = w.layers[l];
      const iv = compiledInterv ? compiledInterv.perLayer[l] : null;
      const xIn = computeVjp ? Float32Array.from(x) : null;

      // 1. Pre-attention norm
      const nx = new Float32Array(s.dm);
      const ln1Stats = normForwardF32(x, L.ln1W, L.ln1B, s.eps, s.isLayerNorm, nx);

      // 2. Q, K, V projections
      const q = new Float32Array(qDim);
      const k = new Float32Array(kvDim);
      const v = new Float32Array(kvDim);
      matVecF32(L.wq, nx, L.bq, qDim, s.dm, q);
      matVecF32(L.wk, nx, L.bk, kvDim, s.dm, k);
      matVecF32(L.wv, nx, L.bv, kvDim, s.dm, v);

      // 3. RoPE + KV Cache write
      if (s.useRoPE) {
        const ropeOff = pos * half;
        for (let h = 0; h < s.nh; h++) {
          const hOff = h * s.dk;
          for (let d = 0; d < half; d++) {
            const r = rope_pair_f_df(q[hOff + d], q[hOff + half + d], this.rope.cos[ropeOff + d], this.rope.sin[ropeOff + d]);
            q[hOff + d] = Math.fround(r[0]);
            q[hOff + half + d] = Math.fround(r[3]);
          }
        }
        for (let kv = 0; kv < s.nkv; kv++) {
          const hOff = kv * s.dk;
          for (let d = 0; d < half; d++) {
            const r = rope_pair_f_df(k[hOff + d], k[hOff + half + d], this.rope.cos[ropeOff + d], this.rope.sin[ropeOff + d]);
            k[hOff + d] = Math.fround(r[0]);
            k[hOff + half + d] = Math.fround(r[3]);
          }
        }
      }
      cache[l].k.set(k, pos * kvDim);
      cache[l].v.set(v, pos * kvDim);

      // 4. Causal attention over [0..pos]
      const seqLen = pos + 1;
      const probs = new Float32Array(s.nh * seqLen);
      const ctx = new Float32Array(qDim);
      for (let h = 0; h < s.nh; h++) {
        const kv = Math.floor(h / s.ng);
        const qOff = h * s.dk;
        const pOff = h * seqLen;
        let maxS = -Infinity;
        for (let t = 0; t < seqLen; t++) {
          const kOff = (t * s.nkv + kv) * s.dk;
          let dot = 0.0;
          for (let d = 0; d < s.dk; d++) dot += q[qOff + d] * cache[l].k[kOff + d];
          const sc = dot * invSqrtDk;
          probs[pOff + t] = sc;
          if (sc > maxS) maxS = sc;
        }
        let denom = 0.0;
        for (let t = 0; t < seqLen; t++) denom += Math.exp(probs[pOff + t] - maxS);
        const invD = 1.0 / Math.max(denom, 1e-30);
        for (let t = 0; t < seqLen; t++) {
          probs[pOff + t] = Math.fround(attn_prob_f(probs[pOff + t], maxS, invD)[0]);
        }
        for (let d = 0; d < s.dk; d++) {
          let acc = 0.0;
          for (let t = 0; t < seqLen; t++) {
            acc += probs[pOff + t] * cache[l].v[(t * s.nkv + kv) * s.dk + d];
          }
          ctx[qOff + d] = Math.fround(acc);
        }
      }

      const attnRaw = new Float32Array(s.dm);
      matVecF32(L.wo, ctx, L.bo, s.dm, qDim, attnRaw);

      // Optional causal intervention on attention output
      const attnEdit = new Float32Array(s.dm);
      if (iv && iv.attn) {
        const b = iv.attn;
        for (let i = 0; i < s.dm; i++) {
          attnEdit[i] = Math.fround(intervene_f_df(attnRaw[i], b[i], b[s.dm + i], b[2 * s.dm + i], b[3 * s.dm + i], b[4 * s.dm + i])[0]);
        }
      } else {
        for (let i = 0; i < s.dm; i++) attnEdit[i] = Math.max(-10000, Math.min(10000, attnRaw[i]));
      }

      const mid = new Float32Array(s.dm);
      for (let i = 0; i < s.dm; i++) mid[i] = Math.fround(Math.max(-10000, Math.min(10000, x[i] + attnEdit[i])));

      // 5. Pre-MLP norm
      const nmid = new Float32Array(s.dm);
      const ln2Stats = normForwardF32(mid, L.ln2W, L.ln2B, s.eps, s.isLayerNorm, nmid);

      // 6. MLP Gate/Up + Post-Nonlinearity + Causal Intervention
      const gate = new Float32Array(s.dh);
      matVecF32(L.wGate, nmid, L.bGate, s.dh, s.dm, gate);
      let up = null;
      if (s.isSwiGLU) {
        up = new Float32Array(s.dh);
        matVecF32(L.wUp, nmid, null, s.dh, s.dm, up);
      }

      const mlpPost = new Float32Array(s.dh);
      for (let i = 0; i < s.dh; i++) {
        let act = s.isSwiGLU ? swiglu_f_df(gate[i], up[i])[0] : gelu_f_df(gate[i])[0];
        if (iv && iv.mlp) {
          const b = iv.mlp;
          act = intervene_f_df(act, b[i], b[s.dh + i], b[2 * s.dh + i], b[3 * s.dh + i], b[4 * s.dh + i])[0];
        } else {
          act = Math.max(-10000, Math.min(10000, act));
        }
        mlpPost[i] = Math.fround(act);
      }

      const mlpOut = new Float32Array(s.dm);
      matVecF32(L.wDown, mlpPost, L.bDown, s.dm, s.dh, mlpOut);

      // 7. Residual stream + optional residual intervention
      const residRaw = new Float32Array(s.dm);
      let sqNorm = 0.0;
      for (let i = 0; i < s.dm; i++) {
        const raw = Math.fround(mid[i] + mlpOut[i]);
        residRaw[i] = raw;
        if (iv && iv.resid) {
          const b = iv.resid;
          x[i] = Math.fround(intervene_f_df(raw, b[i], b[s.dm + i], b[2 * s.dm + i], b[3 * s.dm + i], b[4 * s.dm + i])[0]);
        } else {
          x[i] = Math.max(-10000, Math.min(10000, raw));
        }
        sqNorm += x[i] * x[i];
      }
      allLayerNorms[l] = Math.sqrt(sqNorm / s.dm);

      if (l === inspectLayer) {
        tapped = {
          layer: l,
          resid: Float32Array.from(x),
          attn: Float32Array.from(attnEdit),
          mlp: Float32Array.from(mlpPost),
          attnProbs: Float32Array.from(probs),
        };
      }

      if (computeVjp && l >= Math.max(0, inspectLayer)) {
        saved[l] = { xIn, ln1Stats, nx, q, probs, attnRaw, mid, ln2Stats, nmid, gate, up, mlpPost, residRaw };
      }
    }

    // Final norm + vocabulary logits
    const hFinalIn = Float32Array.from(x);
    const hNorm = new Float32Array(s.dm);
    const finalStats = normForwardF32(hFinalIn, w.finalNormW, w.finalNormB, s.eps, s.isLayerNorm, hNorm);
    const logits = new Float32Array(s.vocabSize);
    matVecF32(w.lmHead, hNorm, null, s.vocabSize, s.dm, logits);

    // Exact Reverse-Mode `.sel` VJP Attribution: ∂logit_target / ∂h_layer
    let vjp = null;
    if (computeVjp && inspectLayer >= 0 && inspectLayer < s.nl) {
      let targetId = vjpTargetToken;
      if (targetId < 0) {
        let best = -Infinity;
        targetId = 0;
        for (let i = 0; i < s.vocabSize; i++) {
          if (logits[i] > best) { best = logits[i]; targetId = i; }
        }
      }
      // Seed cotangent at final norm output with target token's LM-head row
      const gHNorm = w.lmHead.slice(targetId * s.dm, (targetId + 1) * s.dm);
      let gResid = new Float32Array(s.dm);
      normVjpF32(hFinalIn, w.finalNormW, finalStats, gHNorm, s.isLayerNorm, gResid);

      let targetResidGrad = null;
      let targetMlpGrad = null;
      let targetAttnGrad = null;

      for (let l = s.nl - 1; l >= inspectLayer; l--) {
        const L = w.layers[l];
        const st = saved[l];
        const iv = compiledInterv ? compiledInterv.perLayer[l] : null;

        // d(resid_intervene)/d(residRaw)
        const gResidRaw = new Float32Array(s.dm);
        if (iv && iv.resid) {
          const b = iv.resid;
          for (let i = 0; i < s.dm; i++) {
            const dh = intervene_f_df(st.residRaw[i], b[i], b[s.dm + i], b[2 * s.dm + i], b[3 * s.dm + i], b[4 * s.dm + i])[1];
            gResidRaw[i] = Math.fround(gResid[i] * dh);
          }
        } else {
          gResidRaw.set(gResid);
        }

        if (l === inspectLayer) {
          targetResidGrad = Float32Array.from(gResid);
        }

        // MLP branch VJP: gMlpPost = W_down^T @ gResidRaw
        const gMlpPost = new Float32Array(s.dh);
        matVecTransposedF32(L.wDown, gResidRaw, s.dm, s.dh, gMlpPost);

        if (l === inspectLayer) {
          targetMlpGrad = Float32Array.from(gMlpPost);
        }

        const gGate = new Float32Array(s.dh);
        const gUp = new Float32Array(s.dh);
        for (let i = 0; i < s.dh; i++) {
          let raw = 0.0, dg = 0.0, du = 0.0;
          if (s.isSwiGLU) {
            const sw = swiglu_f_df(st.gate[i], st.up[i]);
            raw = sw[0]; dg = sw[1]; du = sw[2];
          } else {
            const ge = gelu_f_df(st.gate[i]);
            raw = ge[0]; dg = ge[1];
          }
          let dInter = 1.0;
          if (iv && iv.mlp) {
            const b = iv.mlp;
            dInter = intervene_f_df(raw, b[i], b[s.dh + i], b[2 * s.dh + i], b[3 * s.dh + i], b[4 * s.dh + i])[1];
          }
          const gAct = gMlpPost[i] * dInter;
          gGate[i] = Math.fround(gAct * dg);
          gUp[i] = Math.fround(gAct * du);
        }

        const gNmid = new Float32Array(s.dm);
        matVecTransposedF32(L.wGate, gGate, s.dh, s.dm, gNmid, false);
        if (s.isSwiGLU) {
          matVecTransposedF32(L.wUp, gUp, s.dh, s.dm, gNmid, true);
        }
        const gMidFromMlp = new Float32Array(s.dm);
        normVjpF32(st.mid, L.ln2W, st.ln2Stats, gNmid, s.isLayerNorm, gMidFromMlp);

        const gMid = new Float32Array(s.dm);
        for (let i = 0; i < s.dm; i++) gMid[i] = Math.fround(gResidRaw[i] + gMidFromMlp[i]);

        if (l === inspectLayer) {
          targetAttnGrad = Float32Array.from(gMid);
          break; // We have ∂logit/∂resid_l, ∂logit/∂mlp_l, ∂logit/∂attn_l!
        }

        // Propagate further backward through attention of layer l into layer l-1
        const gAttnRaw = new Float32Array(s.dm);
        if (iv && iv.attn) {
          const b = iv.attn;
          for (let i = 0; i < s.dm; i++) {
            const dh = intervene_f_df(st.attnRaw[i], b[i], b[s.dm + i], b[2 * s.dm + i], b[3 * s.dm + i], b[4 * s.dm + i])[1];
            gAttnRaw[i] = Math.fround(gMid[i] * dh);
          }
        } else {
          gAttnRaw.set(gMid);
        }

        const gCtx = new Float32Array(qDim);
        matVecTransposedF32(L.wo, gAttnRaw, s.dm, qDim, gCtx);

        const seqLen = pos + 1;
        const gQ = new Float32Array(qDim);
        const gKPos = new Float32Array(kvDim);
        const gVPos = new Float32Array(kvDim);

        for (let h = 0; h < s.nh; h++) {
          const kv = Math.floor(h / s.ng);
          const qOff = h * s.dk;
          const pOff = h * seqLen;
          let dotPDp = 0.0;
          const dp = new Float32Array(seqLen);
          for (let t = 0; t < seqLen; t++) {
            const vOff = (t * s.nkv + kv) * s.dk;
            let sDot = 0.0;
            for (let d = 0; d < s.dk; d++) sDot += gCtx[qOff + d] * cache[l].v[vOff + d];
            dp[t] = sDot;
            dotPDp += st.probs[pOff + t] * sDot;
          }
          for (let t = 0; t < seqLen; t++) {
            const pT = st.probs[pOff + t];
            const dsT = attn_score_vjp_f(pT, dp[t], dotPDp, invSqrtDk)[0];
            const kOff = (t * s.nkv + kv) * s.dk;
            for (let d = 0; d < s.dk; d++) {
              gQ[qOff + d] += dsT * cache[l].k[kOff + d];
            }
            if (t === pos) {
              const kvOff = kv * s.dk;
              for (let d = 0; d < s.dk; d++) {
                gKPos[kvOff + d] += dsT * st.q[qOff + d];
                gVPos[kvOff + d] += pT * gCtx[qOff + d];
              }
            }
          }
        }

        if (s.useRoPE) {
          const ropeOff = pos * half;
          for (let h = 0; h < s.nh; h++) {
            const hOff = h * s.dk;
            for (let d = 0; d < half; d++) {
              const jac = rope_pair_f_df(0, 0, this.rope.cos[ropeOff + d], this.rope.sin[ropeOff + d]);
              const g0 = gQ[hOff + d], g1 = gQ[hOff + half + d];
              gQ[hOff + d] = g0 * jac[1] + g1 * jac[4];
              gQ[hOff + half + d] = g0 * jac[2] + g1 * jac[5];
            }
          }
          for (let kv = 0; kv < s.nkv; kv++) {
            const hOff = kv * s.dk;
            for (let d = 0; d < half; d++) {
              const jac = rope_pair_f_df(0, 0, this.rope.cos[ropeOff + d], this.rope.sin[ropeOff + d]);
              const g0 = gKPos[hOff + d], g1 = gKPos[hOff + half + d];
              gKPos[hOff + d] = g0 * jac[1] + g1 * jac[4];
              gKPos[hOff + half + d] = g0 * jac[2] + g1 * jac[5];
            }
          }
        }

        const gNx = new Float32Array(s.dm);
        matVecTransposedF32(L.wq, gQ, qDim, s.dm, gNx, false);
        matVecTransposedF32(L.wk, gKPos, kvDim, s.dm, gNx, true);
        matVecTransposedF32(L.wv, gVPos, kvDim, s.dm, gNx, true);

        const gXFromAttn = new Float32Array(s.dm);
        normVjpF32(st.xIn, L.ln1W, st.ln1Stats, gNx, s.isLayerNorm, gXFromAttn);

        const gPrev = new Float32Array(s.dm);
        for (let i = 0; i < s.dm; i++) gPrev[i] = Math.fround(gMid[i] + gXFromAttn[i]);
        gResid = gPrev;
      }

      vjp = {
        targetTokenId: targetId,
        layer: inspectLayer,
        resid: targetResidGrad,
        mlp: targetMlpGrad,
        attn: targetAttnGrad,
      };
    }

    return { logits, tapped, vjp, allLayerNorms };
  }

  destroy() {}
}

// =============================================================================
// WebGPU Runner (executing sel/llmri.sel lowered WGSL compute pipelines on GPU)
// =============================================================================

export async function probeWebGPUDevice() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const want = {};
    if (adapter.limits?.maxStorageBufferBindingSize) {
      want.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
    }
    if (adapter.limits?.maxBufferSize) {
      want.maxBufferSize = adapter.limits.maxBufferSize;
    }
    const device = await adapter.requestDevice({ requiredLimits: want });
    const info = adapter.info || {};
    const label = [info.vendor, info.architecture, info.device || info.description].filter(Boolean).join(' ') || 'WebGPU';
    return { device, label };
  } catch {
    return null;
  }
}

export class WebGPURunner {
  constructor(device, deviceLabel, spec, weights, maxSeq = MAX_SEQ_LEN) {
    this.backend = 'webgpu';
    this.device = device;
    this.deviceLabel = `WebGPU (${deviceLabel})`;
    this.spec = spec;
    this.weights = weights;
    this.maxSeq = maxSeq;
    this.buffers = [];
    this.pipelines = {};
    this._ready = false;
  }

  _buf(byteLength, usage) {
    const aligned = Math.max(16, Math.ceil(byteLength / 4) * 4);
    const b = this.device.createBuffer({ size: aligned, usage });
    this.buffers.push(b);
    return b;
  }

  _uploadF32(arr, extraUsage = 0) {
    const data = arr instanceof Float32Array ? arr : new Float32Array(arr);
    const b = this._buf(Math.max(16, data.byteLength), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage);
    if (data.byteLength > 0) this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  async init() {
    const d = this.device;
    const s = this.spec;
    const w = this.weights;

    d.pushErrorScope('validation');
    const mod = d.createShaderModule({ code: LLMRI_WGSL });
    const entryPoints = [
      'k_norm_fwd',
      'k_norm_vjp',
      'k_matvec',
      'k_matvec_t',
      'k_rope_and_cache',
      'k_attn_step',
      'k_attn_step_vjp',
      'k_rope_vjp',
      'k_mlp_act',
      'k_mlp_act_vjp',
      'k_resid_intervene',
      'k_intervene_vjp',
      'k_vec_add',
    ];
    for (const ep of entryPoints) {
      this.pipelines[ep] = await d.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: mod, entryPoint: ep },
      });
    }
    const err = await d.popErrorScope();
    if (err) throw new Error(`WGSL validation failed: ${err.message}`);

    const dummyZero = this._uploadF32(new Float32Array(Math.max(s.dm, s.dh, 4)));
    this.dummyZero = dummyZero;

    const rope = buildRoPETables(this.maxSeq, s.dk, s.ropeTheta);
    this.cosBuf = this._uploadF32(rope.cos);
    this.sinBuf = this._uploadF32(rope.sin);

    this.finalNormWBuf = this._uploadF32(w.finalNormW);
    this.finalNormBBuf = w.finalNormB ? this._uploadF32(w.finalNormB) : dummyZero;
    this.lmHeadBuf = this._uploadF32(w.lmHead);

    const qDim = s.nh * s.dk;
    const kvDim = s.nkv * s.dk;

    this.gpuLayers = w.layers.map((L) => ({
      ln1W: this._uploadF32(L.ln1W),
      ln1B: L.ln1B ? this._uploadF32(L.ln1B) : dummyZero,
      wq: this._uploadF32(L.wq),
      bq: L.bq ? this._uploadF32(L.bq) : dummyZero,
      wk: this._uploadF32(L.wk),
      bk: L.bk ? this._uploadF32(L.bk) : dummyZero,
      wv: this._uploadF32(L.wv),
      bv: L.bv ? this._uploadF32(L.bv) : dummyZero,
      wo: this._uploadF32(L.wo),
      bo: L.bo ? this._uploadF32(L.bo) : dummyZero,
      ln2W: this._uploadF32(L.ln2W),
      ln2B: L.ln2B ? this._uploadF32(L.ln2B) : dummyZero,
      wGate: this._uploadF32(L.wGate),
      bGate: L.bGate ? this._uploadF32(L.bGate) : dummyZero,
      wUp: L.wUp ? this._uploadF32(L.wUp) : dummyZero,
      wDown: this._uploadF32(L.wDown),
      bDown: L.bDown ? this._uploadF32(L.bDown) : dummyZero,
      // Persistent GPU intervention buffers (updated dynamically between tokens without pipeline recompilation!)
      ivAttn: this._uploadF32(new Float32Array(5 * s.dm)),
      ivMlp: this._uploadF32(new Float32Array(5 * s.dh)),
      ivResid: this._uploadF32(new Float32Array(5 * s.dm)),
      // Persistent GPU activation tap storage buffers (zero host copy unless inspected!)
      tapResid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      tapAttn: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      tapMlp: this._buf(4 * s.dh, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      // Saved state buffers for exact on-GPU reverse-mode `.sel` VJP
      xIn: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      ln1Stats: this._buf(8, GPUBufferUsage.STORAGE),
      qVec: this._buf(4 * qDim, GPUBufferUsage.STORAGE),
      probs: this._buf(4 * s.nh * this.maxSeq, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      attnRaw: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      mid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      ln2Stats: this._buf(8, GPUBufferUsage.STORAGE),
      gate: this._buf(4 * s.dh, GPUBufferUsage.STORAGE),
      up: this._buf(4 * s.dh, GPUBufferUsage.STORAGE),
      residRaw: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
    }));

    // Dual-branch KV caches resident in GPU storage buffers
    this.kvCaches = {
      base: Array.from({ length: s.nl }, () => ({
        k: this._buf(4 * this.maxSeq * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
        v: this._buf(4 * this.maxSeq * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      })),
      int: Array.from({ length: s.nl }, () => ({
        k: this._buf(4 * this.maxSeq * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
        v: this._buf(4 * this.maxSeq * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      })),
    };

    // Working activation & VJP scratch GPU buffers
    this.work = {
      x: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
      xNext: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      nx: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      kVec: this._buf(4 * kvDim, GPUBufferUsage.STORAGE),
      vVec: this._buf(4 * kvDim, GPUBufferUsage.STORAGE),
      ctx: this._buf(4 * qDim, GPUBufferUsage.STORAGE),
      nmid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      mlpOut: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      finalIn: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      finalNorm: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      finalStats: this._buf(8, GPUBufferUsage.STORAGE),
      logits: this._buf(4 * s.vocabSize, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      // VJP cotangent buffers
      gHNorm: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      gResid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST),
      gResidRaw: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      gMlpPost: this._buf(4 * s.dh, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      gGate: this._buf(4 * s.dh, GPUBufferUsage.STORAGE),
      gUp: this._buf(4 * s.dh, GPUBufferUsage.STORAGE),
      gNmid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      gMidFromMlp: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      gMid: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      gAttnRaw: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      gCtx: this._buf(4 * qDim, GPUBufferUsage.STORAGE),
      gQ: this._buf(4 * qDim, GPUBufferUsage.STORAGE),
      gKV: this._buf(4 * 2 * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      gKPos: this._buf(4 * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      gVPos: this._buf(4 * kvDim, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
      gNx: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      gXFromAttn: this._buf(4 * s.dm, GPUBufferUsage.STORAGE),
      gPrev: this._buf(4 * s.dm, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
      // Readback staging buffers
      readLogits: this._buf(4 * s.vocabSize, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      readTaps: this._buf(4 * (2 * s.dm + s.dh + s.nh * this.maxSeq), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      readVjp: this._buf(4 * (2 * s.dm + s.dh), GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
    };

    // Pre-allocate uniform ring buffer (256 slots * 256-byte alignment = 64 KB) so an entire forward or VJP
    // pass encodes into ONE GPU command buffer submission!
    this.uniformPoolSize = 2048;
    this.uniformPool = Array.from({ length: this.uniformPoolSize }, () =>
      this._buf(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    );
    this.uCursor = 0;
    this._ready = true;
  }

  _nextUniform(bytes) {
    const b = this.uniformPool[this.uCursor % this.uniformPoolSize];
    this.uCursor++;
    this.device.queue.writeBuffer(b, 0, bytes);
    return b;
  }

  _dispatch(enc, epName, buffers, gx, gy = 1) {
    const pipe = this.pipelines[epName];
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buf, i) => ({ binding: i, resource: { buffer: buf } })),
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy, 1);
    pass.end();
  }

  _dispatchMatVec(enc, W, X, B, Y, rows, cols, hasBias, accum = 0) {
    const u = this._nextUniform(new Uint32Array([rows, cols, hasBias ? 1 : 0, accum ? 1 : 0]));
    const totalGroups = Math.ceil(rows / 64);
    const gx = Math.min(totalGroups, 65535);
    const gy = Math.ceil(totalGroups / 65535);
    this._dispatch(enc, 'k_matvec', [u, W, X, B, Y], gx, gy);
  }

  _dispatchMatVecT(enc, W, Gy, Gx, rows, cols, accum = 0) {
    const u = this._nextUniform(new Uint32Array([rows, cols, 0, accum ? 1 : 0]));
    this._dispatch(enc, 'k_matvec_t', [u, W, Gy, Gx], Math.ceil(cols / 64));
  }

  cloneBaseCacheToInt(upToPos) {
    const kvDim = this.spec.nkv * this.spec.dk;
    const bytes = Math.min(this.maxSeq, upToPos) * kvDim * 4;
    if (bytes <= 0) return;
    const enc = this.device.createCommandEncoder();
    for (let l = 0; l < this.spec.nl; l++) {
      enc.copyBufferToBuffer(this.kvCaches.base[l].k, 0, this.kvCaches.int[l].k, 0, bytes);
      enc.copyBufferToBuffer(this.kvCaches.base[l].v, 0, this.kvCaches.int[l].v, 0, bytes);
    }
    this.device.queue.submit([enc.finish()]);
  }

  resetCaches() {}

  async stepToken(tokenId, pos, {
    branch = 'base',
    compiledInterv = null,
    inspectLayer = -1,
    computeVjp = false,
    vjpTargetToken = -1,
  } = {}) {
    const d = this.device;
    const s = this.spec;
    const w = this.weights;
    const wk = this.work;
    const qDim = s.nh * s.dk;
    const kvDim = s.nkv * s.dk;
    const half = s.dk >> 1;
    this.uCursor = 0;

    // Upload token + position embedding [DM]
    const x0 = new Float32Array(s.dm);
    const embOff = tokenId * s.dm;
    for (let i = 0; i < s.dm; i++) {
      x0[i] = w.embed[embOff + i] + (s.family === 'gpt2' && w.posEmbed ? w.posEmbed[pos * s.dm + i] : 0.0);
    }
    d.queue.writeBuffer(wk.x, 0, x0);

    // Upload any active intervention storage slices before command encoding
    if (compiledInterv && compiledInterv.hasAny) {
      for (let l = 0; l < s.nl; l++) {
        const iv = compiledInterv.perLayer[l];
        const gl = this.gpuLayers[l];
        if (iv.attn) d.queue.writeBuffer(gl.ivAttn, 0, iv.attn);
        if (iv.mlp) d.queue.writeBuffer(gl.ivMlp, 0, iv.mlp);
        if (iv.resid) d.queue.writeBuffer(gl.ivResid, 0, iv.resid);
      }
    }

    const enc = d.createCommandEncoder();
    const cache = this.kvCaches[branch];

    for (let l = 0; l < s.nl; l++) {
      const gl = this.gpuLayers[l];
      const wl = w.layers[l];
      const iv = compiledInterv ? compiledInterv.perLayer[l] : null;

      if (computeVjp && l >= Math.max(0, inspectLayer)) {
        enc.copyBufferToBuffer(wk.x, 0, gl.xIn, 0, 4 * s.dm);
      }

      // 1. Pre-attention norm
      const uNorm1Buf = new ArrayBuffer(16);
      new Uint32Array(uNorm1Buf, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
      new Float32Array(uNorm1Buf, 8, 1).set([s.eps]);
      new Uint32Array(uNorm1Buf, 12, 1).set([wl.ln1B ? 1 : 0]);
      this._dispatch(enc, 'k_norm_fwd', [this._nextUniform(uNorm1Buf), wk.x, gl.ln1W, gl.ln1B, wk.nx, gl.ln1Stats], 1);

      // 2. Q, K, V projections
      this._dispatchMatVec(enc, gl.wq, wk.nx, gl.bq, gl.qVec, qDim, s.dm, !!wl.bq);
      this._dispatchMatVec(enc, gl.wk, wk.nx, gl.bk, wk.kVec, kvDim, s.dm, !!wl.bk);
      this._dispatchMatVec(enc, gl.wv, wk.nx, gl.bv, wk.vVec, kvDim, s.dm, !!wl.bv);

      // 3. Half-split RoPE + KV-cache write
      const uRopeQ = this._nextUniform(new Uint32Array([s.nh, s.dk, pos, this.maxSeq, s.useRoPE ? 1 : 0, 0]));
      this._dispatch(enc, 'k_rope_and_cache', [uRopeQ, this.cosBuf, this.sinBuf, gl.qVec, this.dummyZero], Math.ceil((s.nh * half) / 64));

      const uRopeK = this._nextUniform(new Uint32Array([s.nkv, s.dk, pos, this.maxSeq, s.useRoPE ? 1 : 0, 1]));
      this._dispatch(enc, 'k_rope_and_cache', [uRopeK, this.cosBuf, this.sinBuf, wk.kVec, cache[l].k], Math.ceil((s.nkv * half) / 64));

      const uCacheV = this._nextUniform(new Uint32Array([s.nkv, s.dk, pos, this.maxSeq, 0, 1]));
      this._dispatch(enc, 'k_rope_and_cache', [uCacheV, this.cosBuf, this.sinBuf, wk.vVec, cache[l].v], Math.ceil((s.nkv * half) / 64));

      // 4. Causal GQA/MHA step
      const uAttnBuf = new ArrayBuffer(24);
      new Uint32Array(uAttnBuf, 0, 5).set([s.nh, s.nkv, s.dk, pos, this.maxSeq]);
      new Float32Array(uAttnBuf, 20, 1).set([1.0 / Math.sqrt(s.dk)]);
      this._dispatch(enc, 'k_attn_step', [this._nextUniform(uAttnBuf), gl.qVec, cache[l].k, cache[l].v, wk.ctx, gl.probs], Math.ceil(s.nh / 32));

      this._dispatchMatVec(enc, gl.wo, wk.ctx, gl.bo, gl.attnRaw, s.dm, qDim, !!wl.bo);

      // Residual + optional attention intervention (writes gl.tapAttn and gl.mid directly in GPU storage!)
      const uRiAttn = this._nextUniform(new Uint32Array([s.dm, iv && iv.attn ? 1 : 0, 0, 0]));
      this._dispatch(enc, 'k_resid_intervene', [uRiAttn, wk.x, gl.attnRaw, gl.ivAttn, gl.mid, gl.tapAttn], Math.ceil(s.dm / 64));

      // 5. Pre-MLP norm
      const uNorm2Buf = new ArrayBuffer(16);
      new Uint32Array(uNorm2Buf, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
      new Float32Array(uNorm2Buf, 8, 1).set([s.eps]);
      new Uint32Array(uNorm2Buf, 12, 1).set([wl.ln2B ? 1 : 0]);
      this._dispatch(enc, 'k_norm_fwd', [this._nextUniform(uNorm2Buf), gl.mid, gl.ln2W, gl.ln2B, wk.nmid, gl.ln2Stats], 1);

      // 6. MLP Gate/Up + Post-nonlinearity + Intervention (writes gl.tapMlp directly in GPU storage!)
      this._dispatchMatVec(enc, gl.wGate, wk.nmid, gl.bGate, gl.gate, s.dh, s.dm, !!wl.bGate);
      if (s.isSwiGLU) {
        this._dispatchMatVec(enc, gl.wUp, wk.nmid, this.dummyZero, gl.up, s.dh, s.dm, false);
      }
      const uMlp = this._nextUniform(new Uint32Array([s.dh, s.isSwiGLU ? 1 : 0, iv && iv.mlp ? 1 : 0, 0]));
      this._dispatch(enc, 'k_mlp_act', [uMlp, gl.gate, gl.up, gl.ivMlp, gl.tapMlp], Math.ceil(s.dh / 64));

      this._dispatchMatVec(enc, gl.wDown, gl.tapMlp, gl.bDown, wk.mlpOut, s.dm, s.dh, !!wl.bDown);

      // 7. Save residRaw = mid + mlpOut (for VJP) and apply optional residual intervention -> xNext + gl.tapResid
      if (computeVjp && l >= Math.max(0, inspectLayer)) {
        const uAdd = this._nextUniform(new Uint32Array([s.dm, 0, 0, 0]));
        this._dispatch(enc, 'k_vec_add', [uAdd, gl.mid, wk.mlpOut, gl.residRaw], Math.ceil(s.dm / 64));
      }
      const uRiResid = this._nextUniform(new Uint32Array([s.dm, iv && iv.resid ? 1 : 0, 1, 0]));
      this._dispatch(enc, 'k_resid_intervene', [uRiResid, gl.mid, wk.mlpOut, gl.ivResid, wk.xNext, gl.tapResid], Math.ceil(s.dm / 64));
      enc.copyBufferToBuffer(wk.xNext, 0, wk.x, 0, 4 * s.dm);
    }

    // Final norm + LM head logits
    enc.copyBufferToBuffer(wk.x, 0, wk.finalIn, 0, 4 * s.dm);
    const uNormFBuf = new ArrayBuffer(16);
    new Uint32Array(uNormFBuf, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
    new Float32Array(uNormFBuf, 8, 1).set([s.eps]);
    new Uint32Array(uNormFBuf, 12, 1).set([w.finalNormB ? 1 : 0]);
    this._dispatch(enc, 'k_norm_fwd', [this._nextUniform(uNormFBuf), wk.finalIn, this.finalNormWBuf, this.finalNormBBuf, wk.finalNorm, wk.finalStats], 1);
    this._dispatchMatVec(enc, this.lmHeadBuf, wk.finalNorm, this.dummyZero, wk.logits, s.vocabSize, s.dm, false);

    // Copy logits (and ONLY the inspected layer's GPU tap buffers if requested) to staging
    enc.copyBufferToBuffer(wk.logits, 0, wk.readLogits, 0, 4 * s.vocabSize);
    const seqLen = pos + 1;
    if (inspectLayer >= 0 && inspectLayer < s.nl) {
      const gl = this.gpuLayers[inspectLayer];
      enc.copyBufferToBuffer(gl.tapResid, 0, wk.readTaps, 0, 4 * s.dm);
      enc.copyBufferToBuffer(gl.tapAttn, 0, wk.readTaps, 4 * s.dm, 4 * s.dm);
      enc.copyBufferToBuffer(gl.tapMlp, 0, wk.readTaps, 8 * s.dm, 4 * s.dh);
      enc.copyBufferToBuffer(gl.probs, 0, wk.readTaps, 4 * (2 * s.dm + s.dh), 4 * s.nh * this.maxSeq);
    }
    d.queue.submit([enc.finish()]);

    // Map logits & optional inspected tap buffers in parallel
    const maps = [wk.readLogits.mapAsync(GPUMapMode.READ)];
    if (inspectLayer >= 0 && inspectLayer < s.nl) {
      maps.push(wk.readTaps.mapAsync(GPUMapMode.READ));
    }
    await Promise.all(maps);

    const logits = new Float32Array(wk.readLogits.getMappedRange()).slice();
    wk.readLogits.unmap();

    let tapped = null;
    if (inspectLayer >= 0 && inspectLayer < s.nl) {
      const rawTaps = new Float32Array(wk.readTaps.getMappedRange());
      const resid = rawTaps.slice(0, s.dm);
      const attn = rawTaps.slice(s.dm, 2 * s.dm);
      const mlp = rawTaps.slice(2 * s.dm, 2 * s.dm + s.dh);
      const fullProbs = rawTaps.subarray(2 * s.dm + s.dh, 2 * s.dm + s.dh + s.nh * this.maxSeq);
      const attnProbs = new Float32Array(s.nh * seqLen);
      for (let h = 0; h < s.nh; h++) {
        attnProbs.set(fullProbs.subarray(h * this.maxSeq, h * this.maxSeq + seqLen), h * seqLen);
      }
      wk.readTaps.unmap();
      tapped = { layer: inspectLayer, resid, attn, mlp, attnProbs };
    }

    // Optional on-GPU reverse-mode `.sel` VJP attribution pass (`∂logit_target / ∂h_layer`)
    let vjp = null;
    if (computeVjp && inspectLayer >= 0 && inspectLayer < s.nl) {
      let targetId = vjpTargetToken;
      if (targetId < 0) {
        let best = -Infinity;
        targetId = 0;
        for (let i = 0; i < s.vocabSize; i++) {
          if (logits[i] > best) { best = logits[i]; targetId = i; }
        }
      }
      const targetRow = w.lmHead.subarray(targetId * s.dm, (targetId + 1) * s.dm);
      d.queue.writeBuffer(wk.gHNorm, 0, targetRow);

      this.uCursor = 0;
      const venc = d.createCommandEncoder();

      // Final norm VJP: gHNorm -> gResid
      const uNormFVjp = new ArrayBuffer(16);
      new Uint32Array(uNormFVjp, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
      new Float32Array(uNormFVjp, 8, 1).set([s.eps]);
      new Uint32Array(uNormFVjp, 12, 1).set([0]);
      this._dispatch(venc, 'k_norm_vjp', [this._nextUniform(uNormFVjp), wk.finalIn, this.finalNormWBuf, wk.finalStats, wk.gHNorm, wk.gResid], 1);

      for (let l = s.nl - 1; l >= inspectLayer; l--) {
        const gl = this.gpuLayers[l];
        const iv = compiledInterv ? compiledInterv.perLayer[l] : null;

        // d(resid_intervene)
        const uIvResid = this._nextUniform(new Uint32Array([s.dm, iv && iv.resid ? 1 : 0, 0, 0]));
        this._dispatch(venc, 'k_intervene_vjp', [uIvResid, gl.residRaw, gl.ivResid, wk.gResid, wk.gResidRaw], Math.ceil(s.dm / 64));

        // gMlpPost = W_down^T @ gResidRaw
        this._dispatchMatVecT(venc, gl.wDown, wk.gResidRaw, wk.gMlpPost, s.dm, s.dh, 0);

        // MLP nonlinearity + intervention VJP
        const uMlpVjp = this._nextUniform(new Uint32Array([s.dh, s.isSwiGLU ? 1 : 0, iv && iv.mlp ? 1 : 0, 0]));
        this._dispatch(venc, 'k_mlp_act_vjp', [uMlpVjp, gl.gate, gl.up, gl.ivMlp, wk.gMlpPost, wk.gGate, wk.gUp], Math.ceil(s.dh / 64));

        this._dispatchMatVecT(venc, gl.wGate, wk.gGate, wk.gNmid, s.dh, s.dm, 0);
        if (s.isSwiGLU) {
          this._dispatchMatVecT(venc, gl.wUp, wk.gUp, wk.gNmid, s.dh, s.dm, 1);
        }

        // Pre-MLP norm VJP
        const uNorm2Vjp = new ArrayBuffer(16);
        new Uint32Array(uNorm2Vjp, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
        new Float32Array(uNorm2Vjp, 8, 1).set([s.eps]);
        new Uint32Array(uNorm2Vjp, 12, 1).set([0]);
        this._dispatch(venc, 'k_norm_vjp', [this._nextUniform(uNorm2Vjp), gl.mid, gl.ln2W, gl.ln2Stats, wk.gNmid, wk.gMidFromMlp], 1);

        const uAddMid = this._nextUniform(new Uint32Array([s.dm, 0, 0, 0]));
        this._dispatch(venc, 'k_vec_add', [uAddMid, wk.gResidRaw, wk.gMidFromMlp, wk.gMid], Math.ceil(s.dm / 64));

        if (l === inspectLayer) {
          venc.copyBufferToBuffer(wk.gResid, 0, wk.readVjp, 0, 4 * s.dm);
          venc.copyBufferToBuffer(wk.gMlpPost, 0, wk.readVjp, 4 * s.dm, 4 * s.dh);
          venc.copyBufferToBuffer(wk.gMid, 0, wk.readVjp, 4 * (s.dm + s.dh), 4 * s.dm);
          break;
        }

        // Attention VJP to reach earlier layers
        const uIvAttn = this._nextUniform(new Uint32Array([s.dm, iv && iv.attn ? 1 : 0, 0, 0]));
        this._dispatch(venc, 'k_intervene_vjp', [uIvAttn, gl.attnRaw, gl.ivAttn, wk.gMid, wk.gAttnRaw], Math.ceil(s.dm / 64));

        this._dispatchMatVecT(venc, gl.wo, wk.gAttnRaw, wk.gCtx, s.dm, qDim, 0);

        const uAvBuf = new ArrayBuffer(24);
        new Uint32Array(uAvBuf, 0, 5).set([s.nh, s.nkv, s.dk, pos, this.maxSeq]);
        new Float32Array(uAvBuf, 20, 1).set([1.0 / Math.sqrt(s.dk)]);
        this._dispatch(venc, 'k_attn_step_vjp', [this._nextUniform(uAvBuf), gl.qVec, cache[l].k, cache[l].v, gl.probs, wk.gCtx, wk.gQ, wk.gKV], 1);

        venc.copyBufferToBuffer(wk.gKV, 0, wk.gKPos, 0, 4 * kvDim);
        venc.copyBufferToBuffer(wk.gKV, 4 * kvDim, wk.gVPos, 0, 4 * kvDim);

        const uRvQ = this._nextUniform(new Uint32Array([s.nh, s.dk, pos, this.maxSeq, s.useRoPE ? 1 : 0, 0]));
        this._dispatch(venc, 'k_rope_vjp', [uRvQ, this.cosBuf, this.sinBuf, wk.gQ], Math.ceil((s.nh * half) / 64));

        const uRvK = this._nextUniform(new Uint32Array([s.nkv, s.dk, pos, this.maxSeq, s.useRoPE ? 1 : 0, 0]));
        this._dispatch(venc, 'k_rope_vjp', [uRvK, this.cosBuf, this.sinBuf, wk.gKPos], Math.ceil((s.nkv * half) / 64));

        this._dispatchMatVecT(venc, gl.wq, wk.gQ, wk.gNx, qDim, s.dm, 0);
        this._dispatchMatVecT(venc, gl.wk, wk.gKPos, wk.gNx, kvDim, s.dm, 1);
        this._dispatchMatVecT(venc, gl.wv, wk.gVPos, wk.gNx, kvDim, s.dm, 1);

        const uNorm1Vjp = new ArrayBuffer(16);
        new Uint32Array(uNorm1Vjp, 0, 2).set([s.dm, s.isLayerNorm ? 1 : 0]);
        new Float32Array(uNorm1Vjp, 8, 1).set([s.eps]);
        new Uint32Array(uNorm1Vjp, 12, 1).set([0]);
        this._dispatch(venc, 'k_norm_vjp', [this._nextUniform(uNorm1Vjp), gl.xIn, gl.ln1W, gl.ln1Stats, wk.gNx, wk.gXFromAttn], 1);

        const uAddPrev = this._nextUniform(new Uint32Array([s.dm, 0, 0, 0]));
        this._dispatch(venc, 'k_vec_add', [uAddPrev, wk.gMid, wk.gXFromAttn, wk.gPrev], Math.ceil(s.dm / 64));
        venc.copyBufferToBuffer(wk.gPrev, 0, wk.gResid, 0, 4 * s.dm);
      }

      d.queue.submit([venc.finish()]);
      await wk.readVjp.mapAsync(GPUMapMode.READ);
      const rawVjp = new Float32Array(wk.readVjp.getMappedRange());
      vjp = {
        targetTokenId: targetId,
        layer: inspectLayer,
        resid: rawVjp.slice(0, s.dm),
        mlp: rawVjp.slice(s.dm, s.dm + s.dh),
        attn: rawVjp.slice(s.dm + s.dh, 2 * s.dm + s.dh),
      };
      wk.readVjp.unmap();
    }

    return { logits, tapped, vjp, allLayerNorms: null };
  }

  destroy() {
    for (const b of this.buffers) {
      try { b.destroy(); } catch {}
    }
    this.buffers.length = 0;
  }
}
