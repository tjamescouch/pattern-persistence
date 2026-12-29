# differential-verification

verifies that `.sel`-lowered webgpu wgsl forward kernels, activation taps, causal interventions, and symbolic VJP attributions match the python and `.sel` float32 reference oracle within strict numerical tolerances.

## flow

1. a deterministic verification fixture selects a canonical test model (`GPT-2` or `SmolLM` micro/small checkpoint in `safetensors`), fixed prompt token IDs, target layer indices, and a fixed causal intervention spec [not-implemented: webgpu browser port].
2. the python / Hugging Face / `.sel` reference runner executes the forward pass in float32 and records golden outputs: final vocabulary logits, tapped residual/attention/MLP activation tensors, intervened logits, and exact reverse-mode `∂logit_target / ∂h_layer` gradients [partial: python `llmri` trace, `ftt/src/verify.py`, and `interventions.py` capture reference activations and intervened logits; golden `.sel` VJP export fixture is not yet implemented].
3. [webgpu-model-runner](../components/webgpu-model-runner.md) loads the identical `safetensors` weights and executes the `hf2sel` -> `sel2metal` lowered wgsl shaders (and CPU float32 worker fallback) on the same token sequence [not-implemented: webgpu browser port].
4. [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) reads back the tapped GPU storage buffers and symbolic `.sel` VJP attribution buffers, while [causal-intervention-engine](../components/causal-intervention-engine.md) runs the matching clamp/scale/ablate/steering intervention [not-implemented: webgpu browser port].
5. the differential harness computes elementwise max absolute error (`max |x_gpu - x_ref|`) and cosine similarity across baseline logits, per-layer activation taps, intervened logits, and VJP saliency vectors [not-implemented: webgpu browser port].
6. verification passes only if every tensor pair satisfies `< 1e-4` float32 max absolute error (or `< 1e-3` relative error on high-magnitude logits) and identity intervention (`scale = 1.0`) produces `0.0` drift against baseline [not-implemented: webgpu browser port].

## failure modes

- **numerical drift >= `1e-4`**: the harness reports the earliest diverging `(layer_index, component, token_pos, neuron_idx)` slice so shader lowering bugs in `hf2sel` / `sel2metal` are isolated to a single op rather than masked downstream [not-implemented: webgpu browser port].
- **vjp vs finite-difference mismatch**: the harness cross-checks symbolic `.sel` VJP saliency against central finite differences `(f(h + ε e_i) - f(h - ε e_i)) / (2ε)` on a sampled neuron subset and fails the build if directional derivatives diverge [not-implemented: webgpu browser port].
- **weight layout or transpose mismatch**: shape and Frobenius norm assertions (`summarize_weights`) fail during `safetensors` ingestion before kernel dispatch if `Conv1D` vs `Linear` weight transposition differs from Hugging Face conventions [not-implemented: webgpu browser port].
