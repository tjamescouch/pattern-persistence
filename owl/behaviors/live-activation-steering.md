# live-activation-steering

streams per-token neural activations into an interactive cortical cluster map, applies user-selected causal edits mid-generation, and compares unsteered versus steered token distributions in real time.

## flow

1. reader selects a pretrained `safetensors` model and enters a prompt in [llmri-workbench](../components/llmri-workbench.md).
2. [webgpu-model-runner](../components/webgpu-model-runner.md) tokenizes the prompt and steps autoregressively inside the Web Worker while [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) captures per-layer activations in GPU storage buffers and updates the rolling observation window.
3. once `20` token observations accumulate (`10` for `2`D Hebbian layout), [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) computes pairwise co-activation distances, packs neurons into a zoomable circle-pack cluster hierarchy, and computes `.sel` reverse-mode attribution saliency (`∂logit_target / ∂h_layer`) for the active target token.
4. reader selects a neuron or co-activation cluster in [llmri-workbench](../components/llmri-workbench.md) (`[data-layer]`, `[data-cluster]`, `[data-neuron]`) and sets an intervention (`ablate`, `scale`, `clamp`, or `steering_vector`).
5. [causal-intervention-engine](../components/causal-intervention-engine.md) skips any protected structural-outlier neurons and writes the active perturbation into the WebGPU intervention storage buffer before the next token step.
6. on each subsequent generation step, [causal-intervention-engine](../components/causal-intervention-engine.md) evaluates both the unperturbed baseline distribution and the intervened distribution (sharing the prompt prefix KV-cache), emitting `KL(P_base || P_int)`, Shannon entropies, and top-k token probability shifts.
7. [llmri-workbench](../components/llmri-workbench.md) renders the `60 FPS` phosphor heatmap or cortical circle-pack map, highlights perturbed clusters, updates the dual baseline-vs-intervened transcripts, and updates the shareable `#steer=` URL fragment.
8. when the reader clears interventions, [causal-intervention-engine](../components/causal-intervention-engine.md) zeroes the perturbation table and subsequent tokens resume exact baseline dynamics (`KL == 0`).

## failure modes

- protected outlier neuron targeted: [causal-intervention-engine](../components/causal-intervention-engine.md) skips the protected index when protection is active and reports the skipped neuron count rather than collapsing generation.
- activation explosion under large boost multipliers: [causal-intervention-engine](../components/causal-intervention-engine.md) clamps perturbed hidden values to `[-1e4, 1e4]` so `NaN` or `Inf` never corrupt downstream attention or normalization buffers.
- fewer than `20` token samples observed for circle packing: [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) keeps the deterministic `2`D grid view and displays sample collection progress (`N / 20`) until the threshold is reached.
- WebGPU unavailable in browser (or CPU mode chosen in Settings): [webgpu-model-runner](../components/webgpu-model-runner.md) runs the `float32` CPU worker fallback transparently while preserving identical controls and `< 1e-4` numerical parity.
