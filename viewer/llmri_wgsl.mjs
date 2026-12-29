// Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
// Do not edit by hand; edit sel/llmri.sel and re-run `python3 src/lower_sel.py`.
export const LLMRI_WGSL = /* wgsl */ `
fn s_erf(a: f32) -> f32 {
  let sg = select(-1.0, 1.0, a >= 0.0);
  let x = abs(a);
  if (x >= 4.0) { return sg; }
  let t = 1.0 / (1.0 + 0.3275911 * x);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sg * (1.0 - poly * exp(-x * x));
}

fn gelu_f_df(u: f32) -> array<f32, 2> {
  let t0: f32 = (0.5 * u);
  let t1: f32 = (u / 1.4142135381698608);
  let t2: f32 = s_erf(t1);
  let t3: f32 = (1.0 + t2);
  let t4: f32 = (t0 * t3);
  let t5: f32 = (1.0 / 1.4142135381698608);
  let t6: f32 = (t1 * t1);
  let t7: f32 = (-t6);
  let t8: f32 = exp(t7);
  let t9: f32 = (1.128379225730896 * t8);
  let t10: f32 = (t5 * t9);
  let t11: f32 = (0.5 * t3);
  let t12: f32 = (t10 * t0);
  let t13: f32 = (t11 + t12);
  return array<f32, 2>(t4, t13);
}

fn silu_f_df(u: f32) -> array<f32, 2> {
  let t0: f32 = (-u);
  let t1: f32 = exp(t0);
  let t2: f32 = (1.0 + t1);
  let t3: f32 = (u / t2);
  let t4: f32 = (-1.0);
  let t5: f32 = (t1 * t4);
  let t6: f32 = (t2 * t2);
  let t7: f32 = (1.0 / t2);
  let t8: f32 = (t5 * u);
  let t9: f32 = (t8 / t6);
  let t10: f32 = (t7 - t9);
  return array<f32, 2>(t3, t10);
}

fn swiglu_f_df(g: f32, u: f32) -> array<f32, 3> {
  let t0: f32 = (-g);
  let t1: f32 = exp(t0);
  let t2: f32 = (1.0 + t1);
  let t3: f32 = (g / t2);
  let t4: f32 = (t3 * u);
  let t5: f32 = (-1.0);
  let t6: f32 = (t5 * t1);
  let t7: f32 = (t2 * t2);
  let t8: f32 = (1.0 / t2);
  let t9: f32 = (t6 * g);
  let t10: f32 = (t9 / t7);
  let t11: f32 = (t8 - t10);
  let t12: f32 = (t11 * u);
  return array<f32, 3>(t4, t12, t3);
}

fn rope_pair_f_df(x0: f32, x1: f32, c: f32, s: f32) -> array<f32, 6> {
  let t0: f32 = (c * x0);
  let t1: f32 = (s * x1);
  let t2: f32 = (t0 - t1);
  let t3: f32 = (-s);
  let t4: f32 = (c * x1);
  let t5: f32 = (s * x0);
  let t6: f32 = (t5 + t4);
  return array<f32, 6>(t2, c, t3, t6, s, c);
}

fn norm_elem_f(x: f32, mu: f32, inv_std: f32, w: f32, b: f32) -> array<f32, 1> {
  let t0: f32 = (x - mu);
  let t1: f32 = (t0 * inv_std);
  let t2: f32 = (t1 * w);
  let t3: f32 = (t2 + b);
  return array<f32, 1>(t3);
}

fn norm_vjp_f(x: f32, mu: f32, inv_std: f32, w: f32, g: f32, mean_gw: f32, mean_gwx: f32, is_ln: f32) -> array<f32, 1> {
  let t0: f32 = (g * w);
  let t1: f32 = (is_ln * mean_gw);
  let t2: f32 = (t0 - t1);
  let t3: f32 = (is_ln * mu);
  let t4: f32 = (x - t3);
  let t5: f32 = (inv_std * inv_std);
  let t6: f32 = (t4 * t5);
  let t7: f32 = (t6 * mean_gwx);
  let t8: f32 = (t2 - t7);
  let t9: f32 = (t8 * inv_std);
  return array<f32, 1>(t9);
}

fn intervene_f_df(h: f32, scale: f32, offset: f32, mask: f32, cval: f32, steer: f32) -> array<f32, 2> {
  let t0: f32 = (1.0 - mask);
  let t1: f32 = (h * scale);
  let t2: f32 = (t1 + offset);
  let t3: f32 = (t0 * t2);
  let t4: f32 = (cval * mask);
  let t5: f32 = (t3 + t4);
  let t6: f32 = (t5 + steer);
  let t7: f32 = max((-10000.0), t6);
  let t8: f32 = min(10000.0, t7);
  let t9: f32 = (t0 * scale);
  let t10: f32 = f32(t6 < (-10000.0));
  let t11: f32 = f32((-10000.0) == t6);
  let t12: f32 = (t11 * 0.5);
  let t13: f32 = (t10 + t12);
  let t14: f32 = (1.0 - t13);
  let t15: f32 = (t9 * t14);
  let t16: f32 = f32(10000.0 < t7);
  let t17: f32 = f32(10000.0 == t7);
  let t18: f32 = (0.5 * t17);
  let t19: f32 = (t16 + t18);
  let t20: f32 = (1.0 - t19);
  let t21: f32 = (t15 * t20);
  return array<f32, 2>(t8, t21);
}

fn attn_prob_f(score: f32, max_score: f32, inv_denom: f32) -> array<f32, 1> {
  let t0: f32 = (score - max_score);
  let t1: f32 = exp(t0);
  let t2: f32 = (t1 * inv_denom);
  return array<f32, 1>(t2);
}

fn attn_score_vjp_f(prob: f32, dprob: f32, dot_p_dp: f32, inv_sqrt_dk: f32) -> array<f32, 1> {
  let t0: f32 = (dprob - dot_p_dp);
  let t1: f32 = (t0 * prob);
  let t2: f32 = (t1 * inv_sqrt_dk);
  return array<f32, 1>(t2);
}

fn kl_term_f(p_base: f32, log_p_base: f32, log_p_int: f32) -> array<f32, 1> {
  let t0: f32 = (log_p_base - log_p_int);
  let t1: f32 = (t0 * p_base);
  return array<f32, 1>(t1);
}

// =============================================================================
// WebGPU Transformer Forward, Tap, Causal Intervention & Reverse-Mode VJP Kernels
// Every activation nonlinearity, normalization, RoPE rotation, causal intervention,
// and reverse-mode derivative calls the sel2metal-lowered functions above!
// =============================================================================

// 1. RMSNorm / LayerNorm over a single vector X[DM] -> Y[DM], writing [mu, inv_std] into Stats[2]
struct NormParams { dm: u32, is_ln: u32, eps: f32, has_bias: u32 }
@group(0) @binding(0) var<uniform> normP: NormParams;
@group(0) @binding(1) var<storage, read> normX: array<f32>;
@group(0) @binding(2) var<storage, read> normW: array<f32>;
@group(0) @binding(3) var<storage, read> normB: array<f32>;
@group(0) @binding(4) var<storage, read_write> normY: array<f32>;
@group(0) @binding(5) var<storage, read_write> normStats: array<f32>;

var<workgroup> wgSum0: array<f32, 256>;
var<workgroup> wgSum1: array<f32, 256>;

@compute @workgroup_size(256)
fn k_norm_fwd(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let dm = normP.dm;
  var s1: f32 = 0.0;
  for (var i = tid; i < dm; i += 256u) {
    s1 += normX[i];
  }
  wgSum0[tid] = s1;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { wgSum0[tid] += wgSum0[tid + stride]; }
    workgroupBarrier();
  }
  let mu = select(0.0, wgSum0[0] / f32(dm), normP.is_ln != 0u);
  var s2: f32 = 0.0;
  for (var i = tid; i < dm; i += 256u) {
    let d = normX[i] - mu;
    s2 += d * d;
  }
  wgSum1[tid] = s2;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) { wgSum1[tid] += wgSum1[tid + stride]; }
    workgroupBarrier();
  }
  let inv_std = 1.0 / sqrt(wgSum1[0] / f32(dm) + normP.eps);
  if (tid == 0u) {
    normStats[0] = mu;
    normStats[1] = inv_std;
  }
  for (var i = tid; i < dm; i += 256u) {
    let b = select(0.0, normB[i], normP.has_bias != 0u);
    normY[i] = norm_elem_f(normX[i], mu, inv_std, normW[i], b)[0];
  }
}

// 2. Norm VJP: propagate cotangent G_out[DM] -> G_in[DM] through RMSNorm or LayerNorm
@group(0) @binding(0) var<uniform> normVjpP: NormParams;
@group(0) @binding(1) var<storage, read> nvX: array<f32>;
@group(0) @binding(2) var<storage, read> nvW: array<f32>;
@group(0) @binding(3) var<storage, read> nvStats: array<f32>;
@group(0) @binding(4) var<storage, read> nvGout: array<f32>;
@group(0) @binding(5) var<storage, read_write> nvGin: array<f32>;

@compute @workgroup_size(256)
fn k_norm_vjp(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let dm = normVjpP.dm;
  let is_ln_f = f32(normVjpP.is_ln);
  let mu = nvStats[0];
  let inv_std = nvStats[1];
  var sgw: f32 = 0.0;
  var sgwx: f32 = 0.0;
  for (var i = tid; i < dm; i += 256u) {
    let gw = nvGout[i] * nvW[i];
    sgw += gw;
    sgwx += gw * (nvX[i] - is_ln_f * mu);
  }
  wgSum0[tid] = sgw;
  wgSum1[tid] = sgwx;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      wgSum0[tid] += wgSum0[tid + stride];
      wgSum1[tid] += wgSum1[tid + stride];
    }
    workgroupBarrier();
  }
  let mean_gw = wgSum0[0] / f32(dm);
  let mean_gwx = wgSum1[0] / f32(dm);
  for (var i = tid; i < dm; i += 256u) {
    nvGin[i] = norm_vjp_f(nvX[i], mu, inv_std, nvW[i], nvGout[i], mean_gw, mean_gwx, is_ln_f)[0];
  }
}

// 3. Matrix-Vector Multiply: Y[rows] = W[rows, cols] @ X[cols] + (has_bias ? B[rows] : 0)
//    Each workgroup computes 64 output rows, or cooperative reduction across cols for wide matrices.
struct MatVecParams { rows: u32, cols: u32, has_bias: u32, accum: u32 }
@group(0) @binding(0) var<uniform> mvP: MatVecParams;
@group(0) @binding(1) var<storage, read> mvW: array<f32>;
@group(0) @binding(2) var<storage, read> mvX: array<f32>;
@group(0) @binding(3) var<storage, read> mvB: array<f32>;
@group(0) @binding(4) var<storage, read_write> mvY: array<f32>;

@compute @workgroup_size(64)
fn k_matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x + gid.y * 4194240u;
  if (r >= mvP.rows) { return; }
  let cols = mvP.cols;
  let base = r * cols;
  var acc: f32 = 0.0;
  var c: u32 = 0u;
  for (; c + 4u <= cols; c += 4u) {
    acc += mvW[base + c] * mvX[c]
         + mvW[base + c + 1u] * mvX[c + 1u]
         + mvW[base + c + 2u] * mvX[c + 2u]
         + mvW[base + c + 3u] * mvX[c + 3u];
  }
  for (; c < cols; c += 1u) {
    acc += mvW[base + c] * mvX[c];
  }
  if (mvP.has_bias != 0u) {
    acc += mvB[r];
  }
  if (mvP.accum != 0u) {
    mvY[r] += acc;
  } else {
    mvY[r] = acc;
  }
}

// 4. Transposed Matrix-Vector Multiply (VJP through linear layer):
//    G_x[cols] = W[rows, cols]^T @ G_y[rows] (+= if accum != 0)
@group(0) @binding(0) var<uniform> mvtP: MatVecParams;
@group(0) @binding(1) var<storage, read> mvtW: array<f32>;
@group(0) @binding(2) var<storage, read> mvtGy: array<f32>;
@group(0) @binding(3) var<storage, read_write> mvtGx: array<f32>;

@compute @workgroup_size(64)
fn k_matvec_t(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= mvtP.cols) { return; }
  let rows = mvtP.rows;
  let cols = mvtP.cols;
  var acc: f32 = 0.0;
  for (var r: u32 = 0u; r < rows; r += 1u) {
    acc += mvtW[r * cols + c] * mvtGy[r];
  }
  if (mvtP.accum != 0u) {
    mvtGx[c] += acc;
  } else {
    mvtGx[c] = acc;
  }
}

// 5. Half-split RoPE in-place + KV-cache write at sequence position pos
struct RopeCacheParams { n_heads: u32, dk: u32, pos: u32, max_seq: u32, use_rope: u32, write_cache: u32 }
@group(0) @binding(0) var<uniform> rcP: RopeCacheParams;
@group(0) @binding(1) var<storage, read> rcCos: array<f32>;
@group(0) @binding(2) var<storage, read> rcSin: array<f32>;
@group(0) @binding(3) var<storage, read_write> rcVec: array<f32>;
@group(0) @binding(4) var<storage, read_write> rcCache: array<f32>;

@compute @workgroup_size(64)
fn k_rope_and_cache(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half = rcP.dk / 2u;
  let total_pairs = rcP.n_heads * half;
  let idx = gid.x;
  if (idx >= total_pairs) { return; }
  let h = idx / half;
  let k = idx % half;
  let i0 = h * rcP.dk + k;
  let i1 = i0 + half;
  var v0 = rcVec[i0];
  var v1 = rcVec[i1];
  if (rcP.use_rope != 0u) {
    let c = rcCos[rcP.pos * half + k];
    let s = rcSin[rcP.pos * half + k];
    let r = rope_pair_f_df(v0, v1, c, s);
    v0 = r[0];
    v1 = r[3];
    rcVec[i0] = v0;
    rcVec[i1] = v1;
  }
  if (rcP.write_cache != 0u) {
    let cbase = (rcP.pos * rcP.n_heads + h) * rcP.dk;
    rcCache[cbase + k] = v0;
    rcCache[cbase + k + half] = v1;
  }
}

// 6. Causal Grouped-Query / Multi-Head Attention step over cached keys/values [0..pos]
//    Computes attention probabilities P[nh, pos+1] and context HeadCtx[nh * dk].
struct AttnStepParams { nh: u32, nkv: u32, dk: u32, pos: u32, max_seq: u32, inv_sqrt_dk: f32 }
@group(0) @binding(0) var<uniform> asP: AttnStepParams;
@group(0) @binding(1) var<storage, read> asQ: array<f32>;
@group(0) @binding(2) var<storage, read> asKCache: array<f32>;
@group(0) @binding(3) var<storage, read> asVCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> asCtx: array<f32>;
@group(0) @binding(5) var<storage, read_write> asProbs: array<f32>;

@compute @workgroup_size(32)
fn k_attn_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= asP.nh) { return; }
  let ng = asP.nh / asP.nkv;
  let kv = h / ng;
  let dk = asP.dk;
  let seq_len = asP.pos + 1u;
  let q_off = h * dk;
  let p_off = h * asP.max_seq;

  var max_s: f32 = -3.4e38;
  for (var t: u32 = 0u; t < seq_len; t += 1u) {
    let k_off = (t * asP.nkv + kv) * dk;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < dk; d += 1u) {
      dot += asQ[q_off + d] * asKCache[k_off + d];
    }
    let s = dot * asP.inv_sqrt_dk;
    asProbs[p_off + t] = s;
    max_s = max(max_s, s);
  }
  var denom: f32 = 0.0;
  for (var t: u32 = 0u; t < seq_len; t += 1u) {
    let e = exp(asProbs[p_off + t] - max_s);
    denom += e;
  }
  let inv_d = 1.0 / max(denom, 1e-30);
  for (var t: u32 = 0u; t < seq_len; t += 1u) {
    asProbs[p_off + t] = attn_prob_f(asProbs[p_off + t], max_s, inv_d)[0];
  }
  for (var d: u32 = 0u; d < dk; d += 1u) {
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < seq_len; t += 1u) {
      let v_off = (t * asP.nkv + kv) * dk;
      acc += asProbs[p_off + t] * asVCache[v_off + d];
    }
    asCtx[q_off + d] = acc;
  }
}

// 7. Single-step Attention VJP wrt current token's Q, K_pos, V_pos (exact reverse-mode for current token step):
//    Given dCtx[nh * dk], computes dQ[nh * dk], dK_pos[nkv * dk], dV_pos[nkv * dk], and inverse RoPE VJP!
@group(0) @binding(0) var<uniform> avP: AttnStepParams;
@group(0) @binding(1) var<storage, read> avQ: array<f32>;
@group(0) @binding(2) var<storage, read> avKCache: array<f32>;
@group(0) @binding(3) var<storage, read> avVCache: array<f32>;
@group(0) @binding(4) var<storage, read> avProbs: array<f32>;
@group(0) @binding(5) var<storage, read> avDCtx: array<f32>;
@group(0) @binding(6) var<storage, read_write> avDQ: array<f32>;
@group(0) @binding(7) var<storage, read_write> avDKV: array<f32>; // [0..nkv*dk): dK_pos, [nkv*dk..2*nkv*dk): dV_pos

@compute @workgroup_size(1)
fn k_attn_step_vjp() {
  let nh = avP.nh;
  let nkv = avP.nkv;
  let ng = nh / nkv;
  let dk = avP.dk;
  let pos = avP.pos;
  let seq_len = pos + 1u;
  let kv_dim = nkv * dk;

  for (var i: u32 = 0u; i < kv_dim * 2u; i += 1u) {
    avDKV[i] = 0.0;
  }

  for (var h: u32 = 0u; h < nh; h += 1u) {
    let kv = h / ng;
    let q_off = h * dk;
    let p_off = h * avP.max_seq;

    // dot_p_dp = sum_t P[h, t] * dP[h, t], where dP[h, t] = dCtx[h] . V[t, kv]
    var dot_p_dp: f32 = 0.0;
    for (var t: u32 = 0u; t < seq_len; t += 1u) {
      let v_off = (t * nkv + kv) * dk;
      var dp_t: f32 = 0.0;
      for (var d: u32 = 0u; d < dk; d += 1u) {
        dp_t += avDCtx[q_off + d] * avVCache[v_off + d];
      }
      dot_p_dp += avProbs[p_off + t] * dp_t;
    }

    // Initialize dQ[h] = 0
    for (var d: u32 = 0u; d < dk; d += 1u) {
      avDQ[q_off + d] = 0.0;
    }

    // Accumulate dQ[h] over t=0..pos, and dK_pos / dV_pos for t == pos
    for (var t: u32 = 0u; t < seq_len; t += 1u) {
      let v_off = (t * nkv + kv) * dk;
      var dp_t: f32 = 0.0;
      for (var d: u32 = 0u; d < dk; d += 1u) {
        dp_t += avDCtx[q_off + d] * avVCache[v_off + d];
      }
      let p_t = avProbs[p_off + t];
      let ds_t = attn_score_vjp_f(p_t, dp_t, dot_p_dp, avP.inv_sqrt_dk)[0];
      let k_off = (t * nkv + kv) * dk;
      for (var d: u32 = 0u; d < dk; d += 1u) {
        avDQ[q_off + d] += ds_t * avKCache[k_off + d];
      }
      if (t == pos) {
        let dk_off = kv * dk;
        let dv_off = kv_dim + kv * dk;
        for (var d: u32 = 0u; d < dk; d += 1u) {
          avDKV[dk_off + d] += ds_t * avQ[q_off + d];
          avDKV[dv_off + d] += p_t * avDCtx[q_off + d];
        }
      }
    }
  }
}

// 8. Inverse RoPE VJP in-place on dQ or dK_pos
@group(0) @binding(0) var<uniform> rcvP: RopeCacheParams;
@group(0) @binding(1) var<storage, read> rcvCos: array<f32>;
@group(0) @binding(2) var<storage, read> rcvSin: array<f32>;
@group(0) @binding(3) var<storage, read_write> rcvGrad: array<f32>;

@compute @workgroup_size(64)
fn k_rope_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (rcvP.use_rope == 0u) { return; }
  let half = rcvP.dk / 2u;
  let total_pairs = rcvP.n_heads * half;
  let idx = gid.x;
  if (idx >= total_pairs) { return; }
  let h = idx / half;
  let k = idx % half;
  let i0 = h * rcvP.dk + k;
  let i1 = i0 + half;
  let g0 = rcvGrad[i0];
  let g1 = rcvGrad[i1];
  let c = rcvCos[rcvP.pos * half + k];
  let s = rcvSin[rcvP.pos * half + k];
  // rope_pair_f_df returns [y0, dy0/dx0, dy0/dx1, y1, dy1/dx0, dy1/dx1]
  let jac = rope_pair_f_df(0.0, 0.0, c, s);
  rcvGrad[i0] = g0 * jac[1] + g1 * jac[4];
  rcvGrad[i1] = g0 * jac[2] + g1 * jac[5];
}

// 9. MLP Post-Nonlinearity Forward + Causal Intervention + Tap:
//    mode 0 = GELU(Gate[i]), mode 1 = SwiGLU(Gate[i], Up[i])
//    Applies intervene_f_df(act, Scale[i], Offset[i], ClampMask[i], ClampVal[i], Steer[i])
struct MlpActParams { dh: u32, is_swiglu: u32, has_intervene: u32, pad: u32 }
@group(0) @binding(0) var<uniform> maP: MlpActParams;
@group(0) @binding(1) var<storage, read> maGate: array<f32>;
@group(0) @binding(2) var<storage, read> maUp: array<f32>;
@group(0) @binding(3) var<storage, read> maInterv: array<f32>; // [5 * dh]: scale, offset, mask, cval, steer
@group(0) @binding(4) var<storage, read_write> maOut: array<f32>;

@compute @workgroup_size(64)
fn k_mlp_act(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= maP.dh) { return; }
  var raw: f32 = 0.0;
  if (maP.is_swiglu != 0u) {
    raw = swiglu_f_df(maGate[i], maUp[i])[0];
  } else {
    raw = gelu_f_df(maGate[i])[0];
  }
  if (maP.has_intervene != 0u) {
    let dh = maP.dh;
    raw = intervene_f_df(
      raw,
      maInterv[i],
      maInterv[dh + i],
      maInterv[2u * dh + i],
      maInterv[3u * dh + i],
      maInterv[4u * dh + i]
    )[0];
  } else {
    raw = clamp(raw, -10000.0, 10000.0);
  }
  maOut[i] = raw;
}

// 10. MLP Post-Nonlinearity VJP:
//     Given dOut[dh], outputs dMlpPost_saliency[dh], dGate[dh], and dUp[dh]
@group(0) @binding(0) var<uniform> mavP: MlpActParams;
@group(0) @binding(1) var<storage, read> mavGate: array<f32>;
@group(0) @binding(2) var<storage, read> mavUp: array<f32>;
@group(0) @binding(3) var<storage, read> mavInterv: array<f32>;
@group(0) @binding(4) var<storage, read> mavDOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> mavDGate: array<f32>;
@group(0) @binding(6) var<storage, read_write> mavDUp: array<f32>;

@compute @workgroup_size(64)
fn k_mlp_act_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= mavP.dh) { return; }
  var raw: f32 = 0.0;
  var dg_raw: f32 = 0.0;
  var du_raw: f32 = 0.0;
  if (mavP.is_swiglu != 0u) {
    let sw = swiglu_f_df(mavGate[i], mavUp[i]);
    raw = sw[0];
    dg_raw = sw[1];
    du_raw = sw[2];
  } else {
    let ge = gelu_f_df(mavGate[i]);
    raw = ge[0];
    dg_raw = ge[1];
    du_raw = 0.0;
  }
  var d_inter: f32 = 1.0;
  if (mavP.has_intervene != 0u) {
    let dh = mavP.dh;
    d_inter = intervene_f_df(
      raw,
      mavInterv[i],
      mavInterv[dh + i],
      mavInterv[2u * dh + i],
      mavInterv[3u * dh + i],
      mavInterv[4u * dh + i]
    )[1];
  }
  let g_act = mavDOut[i] * d_inter;
  mavDGate[i] = g_act * dg_raw;
  mavDUp[i] = g_act * du_raw;
}

// 11. Residual Add & Causal Intervention Kernel:
//     Edit = intervene(Delta, Interv); Out = Base + Edit (or Out = intervene(Base + Delta, Interv))
struct ResidIntervParams { dim: u32, has_intervene: u32, add_base_before: u32, pad: u32 }
@group(0) @binding(0) var<uniform> riP: ResidIntervParams;
@group(0) @binding(1) var<storage, read> riBase: array<f32>;
@group(0) @binding(2) var<storage, read> riDelta: array<f32>;
@group(0) @binding(3) var<storage, read> riInterv: array<f32>; // [5 * dim]
@group(0) @binding(4) var<storage, read_write> riOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> riTapped: array<f32>;

@compute @workgroup_size(64)
fn k_resid_intervene(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let dim = riP.dim;
  if (i >= dim) { return; }
  if (riP.add_base_before != 0u) {
    let raw = riBase[i] + riDelta[i];
    var out_v = raw;
    if (riP.has_intervene != 0u) {
      out_v = intervene_f_df(raw, riInterv[i], riInterv[dim + i], riInterv[2u * dim + i], riInterv[3u * dim + i], riInterv[4u * dim + i])[0];
    } else {
      out_v = clamp(raw, -10000.0, 10000.0);
    }
    riOut[i] = out_v;
    riTapped[i] = out_v;
  } else {
    let raw = riDelta[i];
    var edit_v = raw;
    if (riP.has_intervene != 0u) {
      edit_v = intervene_f_df(raw, riInterv[i], riInterv[dim + i], riInterv[2u * dim + i], riInterv[3u * dim + i], riInterv[4u * dim + i])[0];
    } else {
      edit_v = clamp(raw, -10000.0, 10000.0);
    }
    riTapped[i] = edit_v;
    riOut[i] = clamp(riBase[i] + edit_v, -10000.0, 10000.0);
  }
}

// 12. Intervention VJP Elementwise Multiplier: G_raw[i] = G_out[i] * d(intervene)/dh
@group(0) @binding(0) var<uniform> rivP: ResidIntervParams;
@group(0) @binding(1) var<storage, read> rivRaw: array<f32>;
@group(0) @binding(2) var<storage, read> rivInterv: array<f32>;
@group(0) @binding(3) var<storage, read> rivGOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> rivGRaw: array<f32>;

@compute @workgroup_size(64)
fn k_intervene_vjp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let dim = rivP.dim;
  if (i >= dim) { return; }
  var d_h: f32 = 1.0;
  if (rivP.has_intervene != 0u) {
    d_h = intervene_f_df(rivRaw[i], rivInterv[i], rivInterv[dim + i], rivInterv[2u * dim + i], rivInterv[3u * dim + i], rivInterv[4u * dim + i])[1];
  }
  rivGRaw[i] = rivGOut[i] * d_h;
}

// 13. Vector Add: Out[i] = A[i] + B[i]
struct VecParams { dim: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> vaP: VecParams;
@group(0) @binding(1) var<storage, read> vaA: array<f32>;
@group(0) @binding(2) var<storage, read> vaB: array<f32>;
@group(0) @binding(3) var<storage, read_write> vaOut: array<f32>;

@compute @workgroup_size(64)
fn k_vec_add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= vaP.dim) { return; }
  vaOut[i] = vaA[i] + vaB[i];
}

`;
export default LLMRI_WGSL;
