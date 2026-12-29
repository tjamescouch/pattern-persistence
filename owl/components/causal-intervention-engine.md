# causal-intervention-engine

applies real-time causal perturbations to individual neurons, functional clusters, sparse autoencoder latents, and steering vectors during inference and quantifies output distribution shifts.

## state

- active intervention table keyed by `(layer_index, component, target_type, target_id)` specifying operator (`scale`, `ablate`, `clamp`, `offset`, `sae_delta`, `steering_vector`) and scalar parameter (`compileInterventionBuffers` in `viewer/model_runner.mjs` and `SAEFeatureIntervention` in `llmri/llmri/interventions.py`)
- protected neuron registry (including structural norm/scaling outliers such as neuron `4140`) and protection toggle preventing catastrophic generation collapse
- paired comparison state: baseline logits `z_base`, intervened logits `z_int`, token probability deltas `Δp`, L2 logit distance, cosine similarity, Shannon entropies `H(P_base)` / `H(P_int)`, and `KL(P_base || P_int)` divergence

## capabilities

- ablate (`scale = 0.0`), boost (`scale > 1.0`), damp (`0 < scale < 1`), or invert (`scale < 0.0`) individual neurons or entire hierarchical co-activation clusters mid-generation
- edit a single sparse autoencoder latent coordinate in python via residual delta injection `h' = h + D(S_f(scale) E(h)) - D(E(h))` so unedited residual variance outside the sae subspace is preserved (`SAEFeatureIntervention`)
- clamp target neurons or clusters to fixed constant values (`h_i <- c`) and add normalized steering vectors (`h <- h + α v`) inside webgpu forward shaders (`k_mlp_act`, `k_resid_intervene`) mid-generation without recompiling wgsl pipelines
- run synchronized dual-branch forward steps (unperturbed baseline branch vs intervened branch sharing prompt prefix kv-cache) to measure per-token `KL(P_base || P_int)`, top-k logit shifts, and top-1 token flips side-by-side
- skip interventions on neurons listed in the protected registry when protection is enabled, reporting the skipped count to the caller

## interfaces

exposes:
- python `SAEFeatureIntervention`, `run_sae_feature_intervention`, and tcp socket commands `{"type": "intervention", "layer": L, "interventions": {...}}` and `{"type": "clear_interventions"}`
- web worker storage intervention buffer updates (`set_interventions`, `clear_interventions`) applied atomically between generated tokens

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) layer execution hooks and shader storage bindings
- [activation-probe-and-clustering](activation-probe-and-clustering.md) cluster memberships and sae encoder/decoder directions

## invariants

- an intervention with `scale = 1.0` and `offset = 0.0` (or an empty intervention table) is an exact identity on hidden states and output logits (`KL(P_base || P_int) == 0`)
- modified hidden activations are clamped to `[-1e4, 1e4]` before downstream layers to prevent float16/float32 overflow propagation
- clearing all interventions restores baseline model logits on the very next forward step without reloading weights
