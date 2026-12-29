# causal-intervention-engine

real-time dual-branch causal perturbation engine modifying neurons, co-activation clusters, and steering vectors mid-forward-pass while quantifying output distribution shifts.

## state

- active intervention table keyed by `(layer_index, component, target_type, target_id)` specifying operator (`scale`, `ablate`, `clamp`, `offset`, `steering_vector`, or Python `sae_delta`) and scalar strength
- protected structural-outlier neuron registry and protection toggle preventing unintended norm collapse
- synchronized dual-branch comparison metrics: unperturbed baseline logits, intervened logits, token probability deltas, L2 logit distance, cosine similarity, Shannon entropies (`H(P_base)`, `H(P_int)`), and `KL(P_base || P_int)` divergence

## capabilities

- ablate (`scale = 0.0`), boost (`scale > 1.0`), damp (`0 < scale < 1`), invert (`scale < 0.0`), or constant-clamp (`h_i <- c`) individual neurons or hierarchical co-activation clusters, and add normalized steering vectors (`h <- h + alpha * v`) directly inside WebGPU forward shaders without recompiling WGSL pipelines
- execute synchronized dual-branch forward steps (unperturbed baseline branch vs. intervened branch sharing the prompt prefix KV-cache) to measure per-token `KL(P_base || P_int)`, Shannon entropy shifts, top-k probability deltas, and top-1 token flips live
- skip interventions on structural outlier neurons listed in the protected registry when protection is enabled, reporting the skipped neuron count
- edit single sparse autoencoder latent coordinates in the offline Python archive via error-preserving residual delta injection (`h' = h + D(S_f(scale) E(h)) - D(E(h))`)
- clamp or steer monosemantic Sparse Autoencoder dictionary latents live inside WebGPU forward passes with residual-error preservation across layers [not-implemented: cross-layer sparse autoencoder (SAE) feature dictionary projection & monosemantic feature clamping on WebGPU]
- sweep clean-into-corrupted residual/attention/MLP activation patching across every `(layer, prompt_position)` cell on WebGPU to render a full causal attribution matrix of indirect token effects [not-implemented: multi-layer activation patching causal attribution matrix across prompt positions]

## interfaces

exposes:
- Web Worker atomic intervention buffer commands (`set_interventions`, `clear_interventions`) applied cleanly between generated tokens
- offline Python `SAEFeatureIntervention` helper

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) layer execution hooks and shader storage bindings
- [activation-probe-and-clustering](activation-probe-and-clustering.md) cluster memberships

## invariants

- an intervention with `scale = 1.0` and `offset = 0.0` (or an empty intervention table) is an exact identity on hidden states and output logits (`KL(P_base || P_int) == 0`)
- modified hidden activations are clamped to `[-1e4, 1e4]` before downstream layers to prevent floating-point overflow propagation
- clearing all interventions restores exact baseline model logits on the very next forward step without reloading weights
