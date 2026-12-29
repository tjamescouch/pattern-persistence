# differential-verification

verifies that `.sel`-lowered webgpu forward kernels, activation taps, causal interventions, and symbolic gradient attributions match the python and `.sel` `float32` reference oracle within strict numerical tolerances.

## flow

1. deterministic verification fixtures (`tests/reference_oracle.py`) construct canonical `Llama` (`BF16`/`F32` `RoPE` + `GQA` + `RMSNorm` + `SwiGLU`) and `GPT-2` (`Conv1D` + `LayerNorm` + `MHA` + `GELU`) checkpoints in `safetensors`, fixed prompt token IDs, target layer indices, and causal intervention specs (`ablate`, `scale`, `clamp`, `steering_vector`).
2. the Python and `.sel` reference oracle executes the forward pass and records golden outputs: vocabulary logits, tapped `resid`/`attn`/`mlp` activation tensors, intervened logits, `KL(P_base || P_int)`, and exact reverse-mode `∂logit_target / ∂h_layer` attribution vectors.
3. [webgpu-model-runner](../components/webgpu-model-runner.md) streams the identical `safetensors` weights in headless Chrome (`tests/verify.html`) and executes both the lowered WebGPU WGSL shaders and the CPU `float32` worker fallback on the same token sequence.
4. [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) reads back the tapped GPU storage buffers and symbolic `.sel` attribution buffers, while [causal-intervention-engine](../components/causal-intervention-engine.md) runs the matching perturbation.
5. the differential test suite (`tests/test_llmri_webgpu.py`) computes elementwise maximum absolute error (`max |x_gpu - x_ref|`) across baseline logits, per-layer activation taps, intervened logits, causal logit deltas, `KL` divergence, and attribution saliency vectors.
6. verification passes only when every tensor pair satisfies `< 1e-4` `float32` maximum absolute error, identity intervention (`scale = 1.0`) produces `0.0` drift (`KL == 0`), headless Chrome emits `0` console errors, and `owl/` contains `0` broken links or orphan files.

## failure modes

- numerical drift `>= 1e-4`: assertions fail on the diverging `(model_family, component, tensor)` slice so shader lowering regressions in `src/lower_sel.py` are isolated immediately.
- symbolic gradient vs. finite-difference mismatch: verification cross-checks `.sel` reverse-mode attribution against central finite differences `(f(h + eps * e_i) - f(h - eps * e_i)) / (2 * eps)` across scalar kernels and multi-layer MLP neurons (`< 1e-4`).
- weight layout or transpose mismatch: shape and finite-norm assertions fail during `safetensors` ingestion before kernel dispatch if `Conv1D` vs. `Linear` weight orientation differs from Hugging Face conventions.
