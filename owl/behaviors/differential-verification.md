# differential-verification

verifies that `.sel`-lowered webgpu wgsl forward kernels, activation taps, causal interventions, and symbolic VJP attributions match the python and `.sel` float32 reference oracle within strict numerical tolerances.

## flow

1. deterministic verification fixtures (`tests/reference_oracle.py`) construct canonical `Llama` (`BF16`/`F32` `RoPE` + `GQA` + `RMSNorm` + `SwiGLU`) and `GPT-2` (`Conv1D` + `LayerNorm` + `MHA` + `GELU`) checkpoints in `safetensors`, fixed prompt token IDs, target layer indices, and causal intervention specs (`ablate`, `scale`, `clamp`, `steering_vector`).
2. the python / PyTorch / `.sel` reference runner executes the forward pass and records golden outputs: final vocabulary logits, tapped residual/attention/MLP activation tensors, intervened logits, `KL(P_base || P_int)`, and exact reverse-mode `∂logit_target / ∂h_layer` gradients (cross-checked against `sel2metal run sel/llmri.sel`).
3. [webgpu-model-runner](../components/webgpu-model-runner.md) streams the identical `safetensors` weights in headless Chrome (`tests/verify.html`) and executes both the `sel2metal`-lowered WGSL shaders (`WebGPURunner`) and CPU float32 worker fallback (`CpuFloat32Runner`) on the same token sequence.
4. [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) reads back the tapped GPU storage buffers and symbolic `.sel` VJP attribution buffers, while [causal-intervention-engine](../components/causal-intervention-engine.md) runs the matching clamp/scale/ablate/steering intervention.
5. the differential harness (`tests/test_llmri_webgpu.py`) computes elementwise max absolute error (`max |x_gpu - x_ref|`) across baseline logits, per-layer activation taps, intervened logits, causal logit deltas, `KL` divergence, and VJP saliency vectors.
6. verification passes only if every tensor pair satisfies `< 1e-4` float32 max absolute error, zero/identity intervention (`scale = 1.0`) produces `0.0` drift (`KL == 0`), and headless Chrome emits `0` console errors.

## failure modes

- **numerical drift >= `1e-4`**: assertions fail on the diverging `(model_family, component, tensor)` slice so shader lowering bugs in `src/lower_sel.py` / `sel2metal` are isolated immediately.
- **vjp vs finite-difference mismatch**: `tests/test_llmri_webgpu.py` cross-checks symbolic `.sel` VJP saliency against central finite differences `(f(h + ε e_i) - f(h - ε e_i)) / (2ε)` on both scalar kernels and multi-layer MLP neurons (`< 1e-4`).
- **weight layout or transpose mismatch**: shape and finite-norm assertions in `WeightStore` fail during `safetensors` ingestion before kernel dispatch if `Conv1D` vs `Linear` weight transposition differs from Hugging Face conventions.
