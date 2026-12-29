# causal-intervention-engine

applies real-time causal perturbations to individual neurons, functional clusters, sparse autoencoder latents, and steering vectors during inference and quantifies output distribution shifts.

## state

- active intervention table keyed by `(layer_index, target_type, target_id)` specifying operator (`scale`, `ablate`, `clamp`, `offset`, `sae_delta`, `steering_vector`) and scalar parameter [partial: python supports multiplicative neuron scale/ablate, additive neuron offset, and single-feature `SAEFeatureIntervention`; clamp and arbitrary steering vectors in webgpu not yet built]
- protected neuron registry (for example structural norm/scaling outliers such as neuron `4140`) and protection toggle preventing catastrophic generation collapse
- paired comparison state: baseline logits `z_base`, intervened logits `z_int`, token probability deltas `Δp`, L2 logit distance, cosine similarity, and `KL(P_base || P_int)` divergence [partial: python `interventions.py` computes L2, cosine, and top-k `Δp` on first generated token; live per-token `KL` divergence and dual-stream webgpu execution not yet built]

## capabilities

- ablate (`scale = 0.0`), boost (`scale > 1.0`), damp (`0 < scale < 1`), or invert (`scale < 0.0`) individual neurons or entire hierarchical co-activation clusters mid-generation
- edit a single sparse autoencoder latent coordinate via residual delta injection `h' = h + D(S_f(scale) E(h)) - D(E(h))` so unedited residual variance outside the sae subspace is preserved (`SAEFeatureIntervention`)
- clamp target neurons or attention heads to fixed constant values (`h_i <- c`) and add normalized steering vectors (`h <- h + α v`) inside webgpu forward shaders mid-generation without recompiling wgsl pipelines [not-implemented: webgpu browser port]
- run synchronized dual-branch forward steps (unperturbed baseline branch vs intervened branch sharing prompt prefix kv-cache) to measure per-token `KL(P_base || P_int)`, top-k logit shifts, and top-1 token flips side-by-side [not-implemented: webgpu browser port]
- skip interventions on neurons listed in the protected registry when protection is enabled, reporting the skipped count to the caller

## interfaces

exposes:
- python `SAEFeatureIntervention`, `run_sae_feature_intervention`, and tcp socket commands `{"type": "intervention", "layer": L, "interventions": {...}}` and `{"type": "clear_interventions"}`
- web worker uniform/storage intervention buffer updates applied atomically between generated tokens [not-implemented: webgpu browser port]

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) layer execution hooks and shader uniform bindings
- [activation-probe-and-clustering](activation-probe-and-clustering.md) cluster memberships and sae encoder/decoder directions

## invariants

- an intervention with `scale = 1.0` and `offset = 0.0` (or an empty intervention table) is an exact bit-for-bit identity on hidden states and output logits
- modified hidden activations are clamped to `[-1e4, 1e4]` before casting back to model dtype to prevent float16/float32 overflow propagation
- clearing all interventions restores baseline model logits on the very next forward step without reloading weights
