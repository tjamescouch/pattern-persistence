#!/usr/bin/env python3
"""Lower sel/llmri.sel through sel2metal's C++20 SSA symbolic autodiff IR.

    SEL2METAL=/Users/jamescouch/dev/sel2metal/build/sel2metal python3 src/lower_sel.py

Reads the scalar & elementwise transformer/intervention functionals in `sel/llmri.sel`
(Sections 1 & 2 remain one single `.sel` file verified directly by `sel2metal run`)
and lowers forward + exact symbolic `'[...]` reverse-mode VJP kernels via `sel2metal ir`
into:
  1. `viewer/llmri_wgsl.mjs`     — WebGPU WGSL float32 forward + symbolic VJP (`∂logit/∂h`)
                                   compute shader pipelines for off-thread browser inference.
  2. `viewer/llmri_sel.mjs`      — ES module float32/float64 CPU fallback functions derived
                                   from the exact same `.sel` SSA IR.
  3. `llmri/llmri/_sel_gen.py`   — Python reference functions derived from the exact same
                                   `.sel` SSA IR for differential verification.
"""
from __future__ import annotations

import math
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent

# (bundle_name, param_str, [(sel_fn_name, sub_params_str, [deriv_vars...]), ...])
BUNDLES: list[tuple[str, str, list[tuple[str, str, list[str]]]]] = [
    ("gelu_f_df", "u", [("gelu_val", "u", ["", "u"])]),
    ("silu_f_df", "u", [("silu_val", "u", ["", "u"])]),
    ("swiglu_f_df", "g u", [("swiglu_val", "g u", ["", "g", "u"])]),
    (
        "rope_pair_f_df",
        "x0 x1 c s",
        [
            ("rope_x0", "x0 x1 c s", ["", "x0", "x1"]),
            ("rope_x1", "x0 x1 c s", ["", "x0", "x1"]),
        ],
    ),
    ("norm_elem_f", "x mu inv_std w b", [("norm_elem", "x mu inv_std w b", [""])]),
    (
        "norm_vjp_f",
        "x mu inv_std w g mean_gw mean_gwx is_ln",
        [("norm_vjp_elem", "x mu inv_std w g mean_gw mean_gwx is_ln", [""])],
    ),
    (
        "intervene_f_df",
        "h scale offset mask cval steer",
        [("intervene_val", "h scale offset mask cval steer", ["", "h"])],
    ),
    (
        "attn_prob_f",
        "score max_score inv_denom",
        [("attn_prob_val", "score max_score inv_denom", [""])],
    ),
    (
        "attn_score_vjp_f",
        "prob dprob dot_p_dp inv_sqrt_dk",
        [("attn_score_vjp", "prob dprob dot_p_dp inv_sqrt_dk", [""])],
    ),
    (
        "kl_term_f",
        "p_base log_p_base log_p_int",
        [("kl_term_val", "p_base log_p_base log_p_int", [""])],
    ),
]

FULL_CONSTS = {
    "3.14159": math.pi,
    "6.28318": 2.0 * math.pi,
    "1.41421": math.sqrt(2.0),
    "0.707107": 1.0 / math.sqrt(2.0),
    "1.12838": 2.0 / math.sqrt(math.pi),
}


def find_sel2metal() -> str:
    candidates = [
        os.environ.get("SEL2METAL"),
        shutil.which("sel2metal"),
        "/Users/jamescouch/dev/sel2metal/build/sel2metal",
        str(ROOT.parent / "sel2metal" / "build" / "sel2metal"),
    ]
    for p in candidates:
        if p and pathlib.Path(p).exists():
            return str(p)
    raise SystemExit("Set SEL2METAL=/path/to/sel2metal")


def parse_const(text: str) -> float:
    key = text.lstrip("-")
    if key in FULL_CONSTS:
        return math.copysign(FULL_CONSTS[key], float(text))
    return float(text)


def read_ir(ir_text: str, params: list[str]) -> tuple[list[tuple[str, str, list[str]]], str]:
    body: list[tuple[str, str, list[str]]] = []
    names: dict[str, str] = {}
    lines = iter(ir_text.splitlines())
    for s in lines:
        if s.startswith("; target ") and "(forward)" in s:
            break
    for s in map(str.strip, lines):
        if s.startswith("outputs:"):
            first = re.search(r"%(\d+)", s)[1]
            return body, names.get(first, "%" + first)
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*(\w+)(.*)$", s)
        if not m:
            continue
        reg, op, rest = m.groups()
        args = re.findall(r"%(\d+)", rest)
        if op == "Input":
            names[reg] = "*"
        elif op == "Slice":
            idx = int(re.search(r"axis=0,\s*(\d+)\.\.", rest)[1])
            names[reg] = params[idx]
        elif op in ("Reshape", "Broadcast"):
            names[reg] = params[0] if names.get(args[0]) == "*" else names.get(args[0], "%" + args[0])
        elif op == "Const":
            val = parse_const(re.search(r"\[([^\]]+)\]", rest)[1].strip())
            body.append(("%" + reg, op, [repr(val)]))
        else:
            body.append(("%" + reg, op, [names.get(a, "%" + a) for a in args]))
    raise SystemExit("No forward graph in sel2metal IR:\n" + ir_text[:600])


def simplify(body: list[tuple[str, str, list[str]]], outs: list[str]):
    first: dict[tuple[str, ...], str] = {}
    same: dict[str, str] = {}
    value: dict[str, float] = {}
    kept: list[tuple[str, str, list[str]]] = []
    for dst, op, args in body:
        args = args if op == "Const" else [same.get(a, a) for a in args]
        if op in ("Mul", "Add") and args[1] < args[0]:
            args = args[::-1]
        c = [value.get(a) for a in args] if op != "Const" else []
        alias = None
        if op == "Mul" and 1.0 in c:
            alias = args[1 - c.index(1.0)]
        elif op in ("Add", "Sub") and len(c) == 2 and c[1] == 0.0:
            alias = args[0]
        elif op == "Add" and len(c) == 2 and c[0] == 0.0:
            alias = args[1]
        elif op == "Sub" and len(c) == 2 and c[0] == 0.0:
            op, args = "Neg", args[1:]
        elif op == "Mul" and 0.0 in c:
            alias = args[c.index(0.0)]
        same[dst] = alias or first.setdefault((op, *args), dst)
        if same[dst] == dst:
            kept.append((dst, op, args))
            if op == "Const":
                value[dst] = float(args[0])
    outs = [same.get(o, o) for o in outs]
    need, live = set(outs), []
    for dst, op, args in reversed(kept):
        if dst in need:
            need.update(args)
            live.append((dst, op, args))
    return live[::-1], outs, value


CMP = {"CmpLt": "<", "CmpLe": "<=", "CmpGt": ">", "CmpGe": ">="}
JS_OPS = {
    "Add": "({0} + {1})",
    "Sub": "({0} - {1})",
    "Mul": "({0} * {1})",
    "Div": "({0} / {1})",
    "Neg": "(-{0})",
    "Exp": "Math.exp({0})",
    "Log": "Math.log({0})",
    "Sqrt": "Math.sqrt({0})",
    "Sin": "Math.sin({0})",
    "Cos": "Math.cos({0})",
    "Erf": "s_erf({0})",
    "Abs": "Math.abs({0})",
    "MinElem": "Math.min({0}, {1})",
    "MaxElem": "Math.max({0}, {1})",
    "Where": "({0} !== 0 ? {1} : {2})",
    "CmpEq": "({0} === {1} ? 1 : 0)",
    "Sign": "Math.sign({0})",
    **{k: f"({{0}} {v} {{1}} ? 1 : 0)" for k, v in CMP.items()},
}
WGSL_OPS = {
    "Add": "({0} + {1})",
    "Sub": "({0} - {1})",
    "Mul": "({0} * {1})",
    "Div": "({0} / {1})",
    "Neg": "(-{0})",
    "Exp": "exp({0})",
    "Log": "log({0})",
    "Sqrt": "sqrt({0})",
    "Sin": "sin({0})",
    "Cos": "cos({0})",
    "Erf": "s_erf({0})",
    "Abs": "abs({0})",
    "MinElem": "min({0}, {1})",
    "MaxElem": "max({0}, {1})",
    "Where": "select({2}, {1}, {0} != 0.0)",
    "CmpEq": "f32({0} == {1})",
    "Sign": "sign({0})",
    **{k: f"f32({{0}} {v} {{1}})" for k, v in CMP.items()},
}
PY_OPS = {
    "Add": "({0} + {1})",
    "Sub": "({0} - {1})",
    "Mul": "({0} * {1})",
    "Div": "({0} / {1})",
    "Neg": "(-{0})",
    "Exp": "np.exp({0})",
    "Log": "np.log({0})",
    "Sqrt": "np.sqrt({0})",
    "Sin": "np.sin({0})",
    "Cos": "np.cos({0})",
    "Erf": "s_erf({0})",
    "Abs": "np.abs({0})",
    "MinElem": "np.minimum({0}, {1})",
    "MaxElem": "np.maximum({0}, {1})",
    "Where": "np.where({0} != 0, {1}, {2})",
    "CmpEq": "np.where({0} == {1}, 1.0, 0.0)",
    "Sign": "np.sign({0})",
    **{k: f"np.where({{0}} {v} {{1}}, 1.0, 0.0)" for k, v in CMP.items()},
}


def fmt_f32(v: float) -> str:
    s = repr(float(np.float32(v)))
    return s if re.search(r"[.e]", s) else s + ".0"


def extract_scalar_sel(sel_text: str) -> str:
    """Extract Section 1 scalar definitions so probe targets don't require full tensor weights."""
    marker = "-- 2. Full Tensor Transformer Block"
    idx = sel_text.find(marker)
    return sel_text[:idx] if idx >= 0 else sel_text


def lower_bundle(name: str, params_str: str, members, scalar_sel: str, s2m: str, tmp: pathlib.Path):
    plist = params_str.split()
    body, outs = [], []
    for law, sub_params, derivs in members:
        lp = sub_params.split()
        for d in derivs:
            text, fn = scalar_sel, law
            for v in d.split():
                text += f"\n{fn}__{v}({', '.join(lp)}) = '[{v}] {fn}({', '.join(lp)})"
                fn += f"__{v}"
            call_args = ", ".join(f"p_in[{plist.index(p)}]" for p in lp)
            text += f"\nprobe_out = {fn}({call_args})\n"
            pfile = tmp / "probe.sel"
            pfile.write_text(text)
            got = subprocess.run(
                [s2m, "ir", str(pfile), "probe_out", "--data", str(tmp / f"{len(plist)}.npz")],
                text=True,
                capture_output=True,
            )
            if got.returncode != 0:
                raise SystemExit(f"{name}: {fn} failed:\n{got.stderr or got.stdout}")
            part, out = read_ir(got.stdout, plist)
            k = len(outs)
            tag = lambda r: f"{r}_{k}" if re.fullmatch(r"%\d+", r) else r
            body += [(tag(a), op, args if op == "Const" else [tag(x) for x in args]) for a, op, args in part]
            outs.append(tag(out))
    return simplify(body, outs)


def emit_fn(name: str, params_str: str, body, outs, consts, ops_table, style: str) -> str:
    num = fmt_f32 if style == "wgsl" else repr
    new = {d: f"t{i}" for i, (d, op, _) in enumerate(body) if op != "Const"}
    # reindex cleanly
    non_const = [(d, op, args) for d, op, args in body if op != "Const"]
    new = {d: f"t{i}" for i, (d, _, _) in enumerate(non_const)}
    ref = lambda a: (f"({num(consts[a])})" if consts[a] < 0 else num(consts[a])) if a in consts else new.get(a, a)
    rows = [(new[d], ops_table[op].format(*map(ref, args))) for d, op, args in non_const]
    outs_r = [ref(o) for o in outs]
    p = params_str.split()
    if style == "js":
        return "\n".join(
            [
                f"export function {name}({', '.join(p)}) {{",
                *(f"  const {d} = {e};" for d, e in rows),
                f"  return [{', '.join(outs_r)}];",
                "}",
            ]
        )
    if style == "wgsl":
        return "\n".join(
            [
                f"fn {name}({', '.join(a + ': f32' for a in p)}) -> array<f32, {len(outs_r)}> {{",
                *(f"  let {d}: f32 = {e};" for d, e in rows),
                f"  return array<f32, {len(outs_r)}>({', '.join(outs_r)});",
                "}",
            ]
        )
    return "\n".join(
        [
            f"def {name}({', '.join(p)}):",
            *(f"    {d} = {e}" for d, e in rows),
            f"    return ({', '.join(outs_r)},)",
        ]
    )


WGSL_COMPUTE_PIPELINES = r"""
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
"""

WGSL_PREAMBLE = """// Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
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
"""

JS_PREAMBLE = """// Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
// Do not edit by hand; edit sel/llmri.sel and re-run `python3 src/lower_sel.py`.
export function s_erf(a) {
  const sg = a >= 0 ? 1 : -1;
  const x = Math.abs(a);
  if (x >= 4.0) return sg;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sg * (1.0 - poly * Math.exp(-x * x));
}
"""

PY_PREAMBLE = """# Generated from sel/llmri.sel by src/lower_sel.py through sel2metal AST-to-AST symbolic autodiff IR.
# Do not edit by hand; edit sel/llmri.sel and re-run `python3 src/lower_sel.py`.
import numpy as np


def s_erf(a):
    a_arr = np.asarray(a, dtype=np.float64)
    sg = np.where(a_arr >= 0.0, 1.0, -1.0)
    x = np.abs(a_arr)
    t = 1.0 / (1.0 + 0.3275911 * np.minimum(x, 4.0))
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    res = sg * (1.0 - poly * np.exp(-np.minimum(x, 4.0) ** 2))
    res = np.where(x >= 4.0, sg, res)
    return float(res) if np.ndim(a) == 0 else res
"""


def main() -> None:
    s2m = find_sel2metal()
    sel_full = (ROOT / "sel" / "llmri.sel").read_text()
    scalar_sel = extract_scalar_sel(sel_full)

    js_fns, wgsl_fns, py_fns = [], [], []
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        for n in {len(p.split()) for _, p, _ in BUNDLES}:
            np.savez(tmp / f"{n}.npz", p_in=np.linspace(0.25, 0.85, n))

        for name, params_str, members in BUNDLES:
            body, outs, consts = lower_bundle(name, params_str, members, scalar_sel, s2m, tmp)
            js_fns.append(emit_fn(name, params_str, body, outs, consts, JS_OPS, "js"))
            wgsl_fns.append(emit_fn(name, params_str, body, outs, consts, WGSL_OPS, "wgsl"))
            py_fns.append(emit_fn(name, params_str, body, outs, consts, PY_OPS, "py"))
            print(f"  lowered {name:20s} -> {len(outs)} outputs ({len(body)} SSA ops)")

    (ROOT / "viewer").mkdir(parents=True, exist_ok=True)
    (ROOT / "viewer" / "llmri_wgsl.mjs").write_text(
        WGSL_PREAMBLE + "\n" + "\n\n".join(wgsl_fns) + "\n" + WGSL_COMPUTE_PIPELINES + "\n`;\nexport default LLMRI_WGSL;\n"
    )
    (ROOT / "viewer" / "llmri_sel.mjs").write_text(
        JS_PREAMBLE + "\n" + "\n\n".join(js_fns) + "\n"
    )
    (ROOT / "llmri" / "llmri" / "_sel_gen.py").write_text(
        PY_PREAMBLE + "\n\n" + "\n\n\n".join(py_fns) + "\n"
    )
    print("Wrote viewer/llmri_wgsl.mjs, viewer/llmri_sel.mjs, and llmri/llmri/_sel_gen.py")


if __name__ == "__main__":
    main()
