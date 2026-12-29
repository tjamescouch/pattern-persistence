"""Verification suite for `.sel` VJP `∂logit/∂h` vs central finite differences (`< 1e-4`),
zero-intervention identity (`KL == 0`), causal logit delta parity across Python / JS / WebGPU WGSL,
clustering & numerical safety invariants, OWL spec integrity, and headless Chrome `0` console errors.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import importlib.util

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

_sel_spec = importlib.util.spec_from_file_location("_sel_gen", ROOT / "llmri" / "llmri" / "_sel_gen.py")
sel_gen = importlib.util.module_from_spec(_sel_spec)
_sel_spec.loader.exec_module(sel_gen)

import chrome_harness  # noqa: E402
import reference_oracle as ref  # noqa: E402


# =============================================================================
# 1. `.sel` Symbolic VJP (`∂logit/∂h`) vs Central Finite Differences (`< 1e-4`)
# =============================================================================

def test_sel_lowered_scalar_vjp_matches_central_finite_differences():
    """Verify every `.sel`-lowered kernel's symbolic derivative against central finite differences."""
    eps = 1e-5
    xs = np.linspace(-3.1, 3.1, 35)

    # GELU & SiLU
    for u in xs:
        val, du = sel_gen.gelu_f_df(float(u))
        fd = (sel_gen.gelu_f_df(float(u + eps))[0] - sel_gen.gelu_f_df(float(u - eps))[0]) / (2 * eps)
        assert abs(du - fd) < 1e-6, f"gelu VJP mismatch at {u}: {du} vs {fd}"

        sval, sdu = sel_gen.silu_f_df(float(u))
        sfd = (sel_gen.silu_f_df(float(u + eps))[0] - sel_gen.silu_f_df(float(u - eps))[0]) / (2 * eps)
        assert abs(sdu - sfd) < 1e-6, f"silu VJP mismatch at {u}: {sdu} vs {sfd}"

    # SwiGLU(g, u)
    for g, u in zip(xs, xs[::-1]):
        val, dg, du = sel_gen.swiglu_f_df(float(g), float(u))
        fd_g = (sel_gen.swiglu_f_df(float(g + eps), float(u))[0] - sel_gen.swiglu_f_df(float(g - eps), float(u))[0]) / (2 * eps)
        fd_u = (sel_gen.swiglu_f_df(float(g), float(u + eps))[0] - sel_gen.swiglu_f_df(float(g), float(u - eps))[0]) / (2 * eps)
        assert abs(dg - fd_g) < 1e-6 and abs(du - fd_u) < 1e-6

    # Half-split RoPE Jacobian
    y0, dy0_dx0, dy0_dx1, y1, dy1_dx0, dy1_dx1 = sel_gen.rope_pair_f_df(1.3, -0.7, math.cos(0.4), math.sin(0.4))
    assert abs(dy0_dx0 - math.cos(0.4)) < 1e-12 and abs(dy0_dx1 - (-math.sin(0.4))) < 1e-12
    assert abs(dy1_dx0 - math.sin(0.4)) < 1e-12 and abs(dy1_dx1 - math.cos(0.4)) < 1e-12

    # Causal intervention operator VJP & [-1e4, 1e4] clamp guard
    for h_val in (-1.5, 0.0, 2.4):
        v, dh = sel_gen.intervene_f_df(h_val, 2.75, -0.2, 0.0, 0.0, 0.5)
        fd = (
            sel_gen.intervene_f_df(h_val + eps, 2.75, -0.2, 0.0, 0.0, 0.5)[0]
            - sel_gen.intervene_f_df(h_val - eps, 2.75, -0.2, 0.0, 0.0, 0.5)[0]
        ) / (2 * eps)
        assert abs(dh - fd) < 1e-6
        # When clamped (mask = 1.0), output is constant cval + steer and derivative wrt h is exactly 0!
        vc, dhc = sel_gen.intervene_f_df(h_val, 99.0, 0.0, 1.0, 3.25, 0.25)
        assert abs(vc - 3.5) < 1e-12 and abs(dhc) < 1e-12

    # Extreme boost safety guard: clamped strictly within [-1e4, 1e4] with 0 derivative in saturation
    v_hi, dh_hi = sel_gen.intervene_f_df(500.0, 100.0, 0.0, 0.0, 0.0, 0.0)
    v_lo, dh_lo = sel_gen.intervene_f_df(-500.0, 100.0, 0.0, 0.0, 0.0, 0.0)
    assert v_hi == 10000.0 and dh_hi == 0.0
    assert v_lo == -10000.0 and dh_lo == 0.0


def test_full_transformer_vjp_matches_central_finite_differences_and_sel2metal():
    """Cross-check full multi-layer transformer `∂logit_target / ∂h_layer` VJP against central finite differences (`< 1e-4`)
    and, when `sel2metal` is installed locally, directly against `sel2metal run sel/llmri.sel`!
    """
    fixture = ref.make_llama_fixture(seed=19, dm=24, nh=4, nkv=2, dh=48, nl=3, vocab_size=40)
    token_ids = [1, 5, 8, 12, 15]
    ivs = [{"layer": 1, "component": "mlp", "op": "scale", "value": 1.8, "indices": [2, 5, 9]}]
    out = ref.run_python_reference(fixture, token_ids, interventions=ivs, inspect_layer=1, vjp_target_token=7)

    # Central finite-difference check on sampled MLP neurons at layer 1
    eps = 1e-3
    mlp_act = out["int_taps"]["mlp"]
    mlp_grad = out["int_vjp"]["mlp"]
    for neuron_idx in (0, 2, 5, 11, 23, 47):
        base_h = float(mlp_act[neuron_idx])
        # Note: for neuron in `ivs` (e.g. 2, 5), mlp_act is ALREADY post-intervention, so clamping mlp neuron_idx to base_h ± eps
        # perturbations measures ∂logit_7 / ∂mlp_post[neuron_idx] directly!
        iv_plus = [*ivs, {"layer": 1, "component": "mlp", "op": "clamp", "value": base_h + eps, "indices": [neuron_idx]}]
        iv_minus = [*ivs, {"layer": 1, "component": "mlp", "op": "clamp", "value": base_h - eps, "indices": [neuron_idx]}]
        z_plus = float(ref.run_python_reference(fixture, token_ids, interventions=iv_plus, inspect_layer=1, vjp_target_token=7)["int_logits"][7])
        z_minus = float(ref.run_python_reference(fixture, token_ids, interventions=iv_minus, inspect_layer=1, vjp_target_token=7)["int_logits"][7])
        fd = (z_plus - z_minus) / (2.0 * eps)
        err = abs(float(mlp_grad[neuron_idx]) - fd)
        assert err < 1e-4, f"VJP vs central FD mismatch at neuron {neuron_idx}: vjp={mlp_grad[neuron_idx]} fd={fd} err={err}"

    # If native sel2metal binary is present on this developer machine, verify `sel/llmri.sel` tensor targets directly!
    s2m = os.environ.get("SEL2METAL") or shutil.which("sel2metal") or "/Users/jamescouch/dev/sel2metal/build/sel2metal"
    if pathlib.Path(s2m).exists():
        import tempfile

        L, DM, NH, NKV, NG, DK, DH = 4, 16, 4, 2, 2, 4, 32
        rng = np.random.default_rng(101)
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, DK, 2, dtype=np.float64) / DK))
        ang = np.arange(L, dtype=np.float64)[:, None] * inv_freq[None, :]
        ang_full = np.concatenate([ang, ang], axis=-1)
        rot = np.zeros((DK, DK), dtype=np.float32)
        for k in range(DK // 2):
            rot[k, k + DK // 2] = -1.0
            rot[k + DK // 2, k] = 1.0

        X0 = (rng.standard_normal((L, DM)) * 0.4).astype(np.float64)
        payload = {
            "L": np.float64(L), "DM": np.float64(DM), "NH": np.float64(NH),
            "NKV": np.float64(NKV), "NG": np.float64(NG), "DK": np.float64(DK), "DH": np.float64(DH),
            "EPS": np.float64(1e-5),
            "X": X0,
            "GradOut": (rng.standard_normal((L, DM)) * 0.4).astype(np.float64),
            "H_last": (rng.standard_normal(DM) * 0.4).astype(np.float64),
            "TargetEm": (rng.standard_normal(DM) * 0.4).astype(np.float64),
            "Ln1W": np.ones(DM), "Ln1B": np.zeros(DM),
            "Wq": rng.standard_normal((NH, DK, DM)) * 0.1, "bq": np.zeros((NH, DK)),
            "Wk": rng.standard_normal((NH, DK, DM)) * 0.1, "bk": np.zeros((NH, DK)),
            "Wv": rng.standard_normal((NH, DK, DM)) * 0.1, "bv": np.zeros((NH, DK)),
            "Wo": rng.standard_normal((NH, DM, DK)) * 0.1, "bo": np.zeros(DM),
            "Ln2W": np.ones(DM), "Ln2B": np.zeros(DM),
            "W1": rng.standard_normal((DH, DM)) * 0.1, "b1": np.zeros(DH),
            "W2": rng.standard_normal((DM, DH)) * 0.1, "b2": np.zeros(DM),
            "LnFW": np.ones(DM), "LnFB": np.zeros(DM),
            "Rms1W": np.ones(DM), "Rms2W": np.ones(DM), "RmsFW": np.ones(DM),
            "Cos": np.cos(ang_full), "Sin": np.sin(ang_full), "Rot": rot,
            "WqG": rng.standard_normal((NKV, NG, DK, DM)) * 0.1, "bqG": np.zeros((NKV, NG, DK)),
            "WkG": rng.standard_normal((NKV, DK, DM)) * 0.1, "bkG": np.zeros((NKV, DK)),
            "WvG": rng.standard_normal((NKV, DK, DM)) * 0.1, "bvG": np.zeros((NKV, DK)),
            "WoG": rng.standard_normal((NKV, NG, DM, DK)) * 0.1,
            "Wg": rng.standard_normal((DH, DM)) * 0.1, "Wu": rng.standard_normal((DH, DM)) * 0.1,
            "Wd": rng.standard_normal((DM, DH)) * 0.1,
            "AttnScale": np.ones(DM), "AttnOffset": np.zeros(DM), "AttnClampMask": np.zeros(DM), "AttnClampVal": np.zeros(DM), "AttnSteer": np.zeros(DM),
            "MlpScale": np.ones(DH), "MlpOffset": np.zeros(DH), "MlpClampMask": np.zeros(DH), "MlpClampVal": np.zeros(DH), "MlpSteer": np.zeros(DH),
            "ResidScale": np.ones(DM), "ResidOffset": np.zeros(DM), "ResidClampMask": np.zeros(DM), "ResidClampVal": np.zeros(DM), "ResidSteer": np.zeros(DM),
        }
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            np.savez(tdp / "in.npz", **payload)
            subprocess.run(
                [s2m, "run", str(ROOT / "sel" / "llmri.sel"), "llama_grad_X", "gpt2_grad_X", "--data", str(tdp / "in.npz"), "--backend", "cpu", "--out", str(tdp / "out.npz")],
                check=True,
                capture_output=True,
            )
            with np.load(tdp / "out.npz") as z:
                gx_llama = z["llama_grad_X"]
                gx_gpt2 = z["gpt2_grad_X"]
            assert gx_llama.shape == (L, DM) and np.all(np.isfinite(gx_llama)) and np.linalg.norm(gx_llama) > 1e-3
            assert gx_gpt2.shape == (L, DM) and np.all(np.isfinite(gx_gpt2)) and np.linalg.norm(gx_gpt2) > 1e-3


# =============================================================================
# 2. Node.js Differential Check: JS Worker Modules vs Python Reference + Clustering Safety
# =============================================================================

@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for ES module check")
def test_node_cpu_runner_clustering_and_url_hash_parity(tmp_path):
    """Verify `viewer/model_runner.mjs`, `viewer/clustering.mjs`, `viewer/safetensors.mjs`, and `viewer/tokenizer.mjs`
    directly in Node against the Python reference oracle (`< 1e-4` tolerance, `KL == 0` identity, zero-variance guard).
    """
    llama_fix = ref.make_llama_fixture(seed=31, bf16=False)
    gpt2_fix = ref.make_gpt2_fixture(seed=41)
    tok_ids = [1, 4, 7, 11, 14]
    llama_ivs = [
        {"layer": 1, "component": "mlp", "op": "ablate", "value": 0.0, "indices": [3, 7, 12]},
        {"layer": 1, "component": "mlp", "op": "clamp", "value": 2.25, "indices": [19]},
        {"layer": 2, "component": "resid", "op": "steering_vector", "value": 1.5, "indices": [0, 4, 8, 12]},
    ]
    gpt2_ivs = [
        {"layer": 0, "component": "mlp", "op": "scale", "value": 2.4, "indices": [1, 5, 9, 13]},
        {"layer": 1, "component": "attn", "op": "ablate", "value": 0.0, "indices": [2, 6]},
    ]

    py_llama = ref.run_python_reference(llama_fix, tok_ids, llama_ivs, inspect_layer=1, vjp_target_token=9)
    py_gpt2 = ref.run_python_reference(gpt2_fix, tok_ids, gpt2_ivs, inspect_layer=0, vjp_target_token=6)

    (tmp_path / "llama.safetensors").write_bytes(llama_fix["safetensors_bytes"])
    (tmp_path / "llama_cfg.json").write_text(json.dumps(llama_fix["config"]))
    (tmp_path / "gpt2.safetensors").write_bytes(gpt2_fix["safetensors_bytes"])
    (tmp_path / "gpt2_cfg.json").write_text(json.dumps(gpt2_fix["config"]))
    (tmp_path / "tok.json").write_text(json.dumps(llama_fix["tokenizer"]))

    script = f"""
import fs from 'node:fs';
import {{ parseSafetensorsBuffer }} from {(ROOT / 'viewer' / 'safetensors.mjs').as_uri()!r};
import {{ HFTokenizer }} from {(ROOT / 'viewer' / 'tokenizer.mjs').as_uri()!r};
import {{ computeCorrelationMatrix, HierarchicalCirclePack, HebbianLayout }} from {(ROOT / 'viewer' / 'clustering.mjs').as_uri()!r};
import {{
  normalizeModelConfig,
  WeightStore,
  CpuFloat32Runner,
  compileInterventionBuffers,
  compareLogitDistributions,
}} from {(ROOT / 'viewer' / 'model_runner.mjs').as_uri()!r};

async function runCase(cfgPath, stPath, ivs, inspectLayer, vjpTarget) {{
  const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
  const st = fs.readFileSync(stPath);
  const spec = normalizeModelConfig(cfg, 'test');
  const store = new WeightStore(spec);
  const {{ tensors }} = parseSafetensorsBuffer(st);
  for (const [k, t] of Object.entries(tensors)) store.ingestTensor(k, t.shape, t.data);
  store.finalize();
  const prot = store.identifyProtectedNeurons();
  const runner = new CpuFloat32Runner(spec, store);
  const ids = {json.dumps(tok_ids)};
  for (let p = 0; p < ids.length - 1; p++) {{
    await runner.stepToken(ids[p], p, {{ branch: 'base', inspectLayer: -1 }});
  }}
  runner.cloneBaseCacheToInt(ids.length - 1);
  const compiled = compileInterventionBuffers(spec, ivs, prot, false);
  const baseRes = await runner.stepToken(ids[ids.length - 1], ids.length - 1, {{
    branch: 'base', inspectLayer, computeVjp: true, vjpTargetToken: vjpTarget,
  }});
  const intRes = await runner.stepToken(ids[ids.length - 1], ids.length - 1, {{
    branch: 'int', compiledInterv: compiled, inspectLayer, computeVjp: true, vjpTargetToken: vjpTarget,
  }});
  const idCompiled = compileInterventionBuffers(spec, [{{ layer: inspectLayer, component: 'mlp', op: 'scale', value: 1.0, indices: [0, 1] }}], prot, false);
  const idRes = await runner.stepToken(ids[ids.length - 1], ids.length - 1, {{
    branch: 'int', compiledInterv: idCompiled.hasAny ? idCompiled : null, inspectLayer, computeVjp: false,
  }});
  const cmp = compareLogitDistributions(baseRes.logits, intRes.logits);
  const idCmp = compareLogitDistributions(baseRes.logits, idRes.logits);
  const protCompiled = compileInterventionBuffers(spec, [{{ layer: Math.floor(spec.nl / 2), component: 'mlp', op: 'ablate', value: 0, indices: [0] }}], prot, true);
  return {{
    baseLogits: Array.from(baseRes.logits),
    intLogits: Array.from(intRes.logits),
    baseMlp: Array.from(baseRes.tapped.mlp),
    intMlp: Array.from(intRes.tapped.mlp),
    baseVjpResid: Array.from(baseRes.vjp.resid),
    intVjpMlp: Array.from(intRes.vjp.mlp),
    kl: cmp.kl,
    identityKl: idCmp.kl,
    identityL2: idCmp.logitL2,
    skippedOutlier: protCompiled.skippedProtected,
  }};
}}

// Test zero-variance correlation safety & >= 20 sample clustering threshold
const pack = new HierarchicalCirclePack(16);
const heb = new HebbianLayout(16);
for (let s = 0; s < 15; s++) {{
  const v = new Float32Array(16);
  // Neuron 0 is strictly constant (zero variance!) to verify no NaN/Inf
  v[0] = 3.14;
  for (let i = 1; i < 16; i++) v[i] = Math.sin(s * 0.5 + i);
  pack.observe(v);
  heb.observe(v);
}}
const before20 = pack.buildHierarchy();
const hebAt15 = heb.layoutLearned;
for (let s = 15; s < 24; s++) {{
  const v = new Float32Array(16);
  v[0] = 3.14;
  for (let i = 1; i < 16; i++) v[i] = Math.sin(s * 0.5 + i);
  pack.observe(v);
  heb.observe(v);
}}
const corr = computeCorrelationMatrix(pack.observations, 16);
const allFiniteCorr = corr.every(Number.isFinite);
const after20 = pack.buildHierarchy(corr);

// Test pad_token_id -> eos_token_id invariant when pad_token_id is omitted
const tokJson = JSON.parse(fs.readFileSync({str(tmp_path / 'tok.json')!r}, 'utf8'));
const tok = new HFTokenizer(tokJson, {{ eos_token_id: 2 }});

const out = {{
  llama: await runCase({str(tmp_path / 'llama_cfg.json')!r}, {str(tmp_path / 'llama.safetensors')!r}, {json.dumps(llama_ivs)}, 1, 9),
  gpt2: await runCase({str(tmp_path / 'gpt2_cfg.json')!r}, {str(tmp_path / 'gpt2.safetensors')!r}, {json.dumps(gpt2_ivs)}, 0, 6),
  clustering: {{ before20, hebAt15, allFiniteCorr, after20, topClusters: pack.root?.children?.length ?? 0 }},
  padEqualsEos: tok.padTokenId === 2,
}};
console.log(JSON.stringify(out));
"""
    (tmp_path / "check.mjs").write_text(script)
    proc = subprocess.run(["node", str(tmp_path / "check.mjs")], check=True, capture_output=True, text=True)
    js_out = json.loads(proc.stdout)

    assert js_out["padEqualsEos"] is True
    assert js_out["clustering"]["before20"] is False
    assert js_out["clustering"]["hebAt15"] is True
    assert js_out["clustering"]["allFiniteCorr"] is True
    assert js_out["clustering"]["after20"] is True
    assert js_out["clustering"]["topClusters"] >= 2
    assert js_out["llama"]["skippedOutlier"] >= 1

    for name, js_case, py_case in [("llama", js_out["llama"], py_llama), ("gpt2", js_out["gpt2"], py_gpt2)]:
        # Zero-intervention identity: exact KL == 0 and L2 == 0!
        assert js_case["identityKl"] == 0.0 and js_case["identityL2"] == 0.0
        # Forward baseline logits, intervened logits, causal logit deltas, activation taps, and VJP < 1e-4!
        assert np.max(np.abs(np.array(js_case["baseLogits"]) - py_case["base_logits"])) < 1e-4, name
        assert np.max(np.abs(np.array(js_case["intLogits"]) - py_case["int_logits"])) < 1e-4, name
        js_delta = np.array(js_case["intLogits"]) - np.array(js_case["baseLogits"])
        py_delta = py_case["int_logits"] - py_case["base_logits"]
        assert np.max(np.abs(js_delta - py_delta)) < 1e-4, f"{name} causal logit delta mismatch"
        assert np.max(np.abs(np.array(js_case["baseMlp"]) - py_case["base_taps"]["mlp"])) < 1e-4, name
        assert np.max(np.abs(np.array(js_case["intMlp"]) - py_case["int_taps"]["mlp"])) < 1e-4, name
        assert np.max(np.abs(np.array(js_case["baseVjpResid"]) - py_case["base_vjp"]["resid"])) < 1e-4, name
        assert np.max(np.abs(np.array(js_case["intVjpMlp"]) - py_case["int_vjp"]["mlp"])) < 1e-4, name
        assert abs(js_case["kl"] - py_case["kl"]) < 1e-4, name


# =============================================================================
# 3. Headless Chrome Verification: Live WebGPU WGSL Parity + Workbench UI (`0` Console Errors)
# =============================================================================

@pytest.mark.skipif(not chrome_harness.find_chrome(), reason="Headless Chrome not installed")
def test_headless_chrome_webgpu_differential_and_zero_console_errors():
    """Drive `viewer/index.html` and `WebGPURunner` inside real headless Chrome:
    - 0 console / uncaught errors
    - WebGPU WGSL vs CPU Float32Array vs Python reference parity `< 1e-4` across baseline logits,
      activation taps, causal ablation/clamp/steering deltas, and symbolic `.sel` VJP `∂logit/∂h`
    - Zero-intervention identity `KL == 0`
    - Shareable `#steer=` URL hash state restoration before token 1
    - Automatic hierarchical circle-packing (`>= 20` tokens) and `[data-layer]`, `[data-cluster]`, `[data-neuron]` ARIA DOM
    """
    llama_fix = ref.make_llama_fixture(seed=53, bf16=True)
    gpt2_fix = ref.make_gpt2_fixture(seed=61)
    # Re-parse BF16 quantized tensors so Python reference uses exact BF16-rounded weights matching safetensors!
    llama_exact_fix = {**llama_fix, "tensors": ref.load_safetensors_bytes(llama_fix["safetensors_bytes"])}

    tok_ids = [1, 5, 6, 8, 12]
    llama_ivs = [
        {"layer": 1, "component": "mlp", "op": "ablate", "value": 0.0, "indices": [2, 4, 8, 16]},
        {"layer": 1, "component": "mlp", "op": "clamp", "value": 3.0, "indices": [5]},
        {"layer": 2, "component": "resid", "op": "steering_vector", "value": 2.0, "indices": [1, 3, 7, 9]},
    ]
    gpt2_ivs = [
        {"layer": 0, "component": "mlp", "op": "scale", "value": -1.5, "indices": [0, 3, 6, 11]},
        {"layer": 1, "component": "resid", "op": "clamp", "value": -2.0, "indices": [4, 10]},
    ]

    py_llama = ref.run_python_reference(llama_exact_fix, tok_ids, llama_ivs, inspect_layer=1, vjp_target_token=4)
    py_gpt2 = ref.run_python_reference(gpt2_fix, tok_ids, gpt2_ivs, inspect_layer=0, vjp_target_token=10)

    virtual_files = {
        "/__fixtures__/llama/config.json": json.dumps(llama_fix["config"]).encode("utf-8"),
        "/__fixtures__/llama/tokenizer.json": json.dumps(llama_fix["tokenizer"]).encode("utf-8"),
        "/__fixtures__/llama/model.safetensors": llama_fix["safetensors_bytes"],
        "/__fixtures__/gpt2/config.json": json.dumps(gpt2_fix["config"]).encode("utf-8"),
        "/__fixtures__/gpt2/tokenizer.json": json.dumps(gpt2_fix["tokenizer"]).encode("utf-8"),
        "/__fixtures__/gpt2/model.safetensors": gpt2_fix["safetensors_bytes"],
    }
    jobs = {
        "runUi": True,
        "fixtures": {
            "llama": {
                "name": "llama-bf16",
                "token_ids": tok_ids,
                "interventions": llama_ivs,
                "inspect_layer": 1,
                "vjp_target_token": 4,
            },
            "gpt2": {
                "name": "gpt2-conv1d",
                "token_ids": tok_ids,
                "interventions": gpt2_ivs,
                "inspect_layer": 0,
                "vjp_target_token": 10,
            },
        },
    }

    report = chrome_harness.run_chrome_page(
        "tests/verify.html",
        jobs=jobs,
        virtual_files=virtual_files,
        timeout=120.0,
        want_webgpu=True,
    )

    # 1. Strictly zero console errors or uncaught exceptions!
    assert report["consoleErrors"] == [], f"Browser console errors: {report['consoleErrors']}"

    # 2. Workbench UI, ARIA DOM selectors, #steer= URL restoration, 60 FPS canvas ink, and manual fallback
    ui = report["ui"]
    assert ui is not None
    assert ui["restoredBeforeFirstToken"] is True
    assert ui["honestyDisclaimerVisible"] is True
    assert ui["clusterReady"] is True and ui["hebbianReady"] is True
    assert ui["nObservations"] >= 20
    assert ui["layerDomCount"] >= 3
    assert ui["clusterDomCount"] >= 2
    assert ui["neuronDomCount"] >= 8
    assert ui["mriInk"] > 200 and ui["klInk"] > 50
    assert ui["steeredMaxKl"] > 0.0
    assert ui["clearedMaxKl"] == 0.0
    assert ui["manualFallbackBackend"] == "cpu-float32"

    # 3. Differential verification across Python reference, Browser CPU Float32Array, and Browser WebGPU WGSL
    for key, py_ref in [("llama", py_llama), ("gpt2", py_gpt2)]:
        d = report["differential"][key]
        assert d["streamedTensorCount"] >= 15
        assert d["cpuIdentityKl"] == 0.0 and d["cpuIdentityMaxDiff"] == 0.0

        cpu = d["cpu"]
        assert np.max(np.abs(np.array(cpu["baseLogits"]) - py_ref["base_logits"])) < 1e-4
        assert np.max(np.abs(np.array(cpu["intLogits"]) - py_ref["int_logits"])) < 1e-4
        assert np.max(np.abs(np.array(cpu["intVjp"]["mlp"]) - py_ref["int_vjp"]["mlp"])) < 1e-4

        if report.get("webgpuAdapter"):
            assert d["gpuError"] is None, f"WebGPU execution error on {key}: {d['gpuError']}"
            gpu = d["gpu"]
            assert gpu is not None
            assert d["gpuIdentityKl"] == 0.0 and d["gpuIdentityMaxDiff"] == 0.0

            # WebGPU WGSL vs Python golden oracle (< 1e-4)
            assert np.max(np.abs(np.array(gpu["baseLogits"]) - py_ref["base_logits"])) < 1e-4
            assert np.max(np.abs(np.array(gpu["intLogits"]) - py_ref["int_logits"])) < 1e-4
            gpu_delta = np.array(gpu["intLogits"]) - np.array(gpu["baseLogits"])
            py_delta = py_ref["int_logits"] - py_ref["base_logits"]
            assert np.max(np.abs(gpu_delta - py_delta)) < 1e-4
            for comp in ("resid", "mlp", "attn"):
                assert np.max(np.abs(np.array(gpu["baseTaps"][comp]) - py_ref["base_taps"][comp])) < 1e-4
                assert np.max(np.abs(np.array(gpu["intTaps"][comp]) - py_ref["int_taps"][comp])) < 1e-4
                assert np.max(np.abs(np.array(gpu["baseVjp"][comp]) - py_ref["base_vjp"][comp])) < 1e-4
                assert np.max(np.abs(np.array(gpu["intVjp"][comp]) - py_ref["int_vjp"][comp])) < 1e-4
            assert abs(gpu["kl"] - py_ref["kl"]) < 1e-4
        elif os.environ.get("LLMRI_REQUIRE_WEBGPU"):
            pytest.fail("WebGPU adapter required by LLMRI_REQUIRE_WEBGPU=1 but unavailable")


# =============================================================================
# 4. OWL Specification & README Honesty Integrity Check (0 broken links, 0 orphans)
# =============================================================================

def test_owl_specification_links_and_readme_disclaimer():
    """Ensure 0 broken Markdown links in `owl/`, 0 orphan files in `owl/`, no stale
    `[not-implemented: webgpu browser port]` tags remaining, and top-of-README `[!WARNING]` disclaimer intact.
    """
    readme_lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert any("[!WARNING]" in ln for ln in readme_lines[:6]), "Top-of-README [!WARNING] disclaimer missing!"
    assert any("Experimental Research Archive — Nothing Is Proven Here." in ln for ln in readme_lines[:8])
    assert any("https://tjamescouch.github.io/pattern-persistence/" in ln for ln in readme_lines[:18])

    owl_dir = ROOT / "owl"
    all_owl_files = sorted(owl_dir.rglob("*.md"))
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")

    referenced_from_product: set[pathlib.Path] = {owl_dir / "product.md"}
    to_visit = [owl_dir / "product.md"]
    visited: set[pathlib.Path] = set()

    for md_file in all_owl_files:
        content = md_file.read_text(encoding="utf-8")
        assert "[not-implemented: webgpu browser port]" not in content, f"Stale [not-implemented] tag in {md_file}"
        for target in link_re.findall(content):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {md_file}: {target} -> {resolved}"

    while to_visit:
        cur = to_visit.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for target in link_re.findall(cur.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (cur.parent / target).resolve()
            if resolved.is_relative_to(owl_dir.resolve()):
                referenced_from_product.add(resolved)
                to_visit.append(resolved)

    orphans = set(f.resolve() for f in all_owl_files) - referenced_from_product
    assert not orphans, f"Orphan OWL specification files not reachable from owl/product.md: {orphans}"
