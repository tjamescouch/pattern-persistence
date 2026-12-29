# live-activation-steering

streams per-token neural activations into an interactive cluster map, applies user-selected causal edits mid-generation, and compares unsteered versus steered token distributions in real time.

## flow

1. the user selects a model and enters a prompt in [llmri-workbench](../components/llmri-workbench.md) (or connects `mri_viewer.py` to a running local model).
2. [webgpu-model-runner](../components/webgpu-model-runner.md) tokenizes the prompt and steps autoregressively off-thread while [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) captures per-layer activations and updates the rolling observation buffer.
3. once at least 20 token observations accumulate, [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) computes pairwise co-activation distances and packs neurons into a navigable cluster hierarchy (and computes `.sel` VJP attribution saliency for the active target token [not-implemented: webgpu browser port]).
4. the user selects a neuron, co-activation cluster, sae feature, or steering vector in [llmri-workbench](../components/llmri-workbench.md) (`[data-layer]`, `[data-cluster]`, `[data-neuron]` controls [not-implemented: webgpu browser port]) and sets an intervention (`ablate`, `scale`/`boost`, `clamp`, or `steering_vector`).
5. [causal-intervention-engine](../components/causal-intervention-engine.md) filters out any protected infrastructure neurons and writes the active perturbation into the forward hook or webgpu intervention buffer before the next token step.
6. on each subsequent generation step, [causal-intervention-engine](../components/causal-intervention-engine.md) evaluates both the unperturbed baseline distribution and the intervened distribution, emitting `KL(P_base || P_int)` and top-k token probability shifts [partial: offline single-step comparison exists in python `interventions.py`; live dual-stream browser stepping is not yet implemented].
7. [llmri-workbench](../components/llmri-workbench.md) renders the 60 FPS activation heatmap, highlights perturbed clusters, updates the dual baseline-vs-intervened output panes, and syncs the shareable URL state [not-implemented: webgpu browser port].
8. when the user clears interventions, [causal-intervention-engine](../components/causal-intervention-engine.md) zeroes the perturbation table and subsequent tokens resume exact baseline dynamics.

## failure modes

- **protected neuron targeted**: [causal-intervention-engine](../components/causal-intervention-engine.md) skips the protected index when protection is active and notifies the UI with the skipped neuron count rather than collapsing generation.
- **activation explosion under high boost**: [causal-intervention-engine](../components/causal-intervention-engine.md) clamps perturbed hidden values to `[-1e4, 1e4]` so `NaN`/`Inf` never corrupt downstream attention or layer-norm buffers.
- **insufficient samples for clustering**: [activation-probe-and-clustering](../components/activation-probe-and-clustering.md) retains the deterministic 2d grid view and displays current sample progress (`N / 20`) until the minimum sample threshold is met.
- **webgpu unavailable in browser**: [webgpu-model-runner](../components/webgpu-model-runner.md) falls back to float32 CPU worker execution and notifies [llmri-workbench](../components/llmri-workbench.md) of reduced token throughput while preserving identical controls and numerical results [not-implemented: webgpu browser port].
