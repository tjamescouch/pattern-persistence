# pattern-persistence

real-time neural activation imaging and causal intervention toolkit for transformer language models, centered on a zero-backend `.sel`-to-webgpu browser workbench with an archival python oracle.

## components

- [webgpu-model-runner](components/webgpu-model-runner.md) - chunked hugging face `safetensors` streamer and off-thread `.sel`-compiled webgpu and cpu transformer execution engine
- [activation-probe-and-clustering](components/activation-probe-and-clustering.md) - per-layer activation taps, online hierarchical circle-packing and hebbian co-activation clustering, and symbolic `.sel` gradient attribution
- [causal-intervention-engine](components/causal-intervention-engine.md) - dual-branch mid-forward-pass neuron, cluster, and steering-vector perturbations with `KL` divergence and probability shift metrics
- [llmri-workbench](components/llmri-workbench.md) - zero-backend phosphor activation heatmaps, cortical circle-pack navigator, dual baseline-vs-steered output panes, and shareable `#steer=` urls
- [anima-autonomous-runtime](components/anima-autonomous-runtime.md) - archival local python, metal, and tcp socket prototype retained for historical comparison

## behaviors

- [live-activation-steering](behaviors/live-activation-steering.md) - streaming token activations into co-activation clusters, applying mid-generation causal edits, and comparing unsteered versus steered distributions
- [differential-verification](behaviors/differential-verification.md) - cross-checking webgpu forward logits, activation taps, causal deltas, and `.sel` symbolic attributions against the python reference oracle

## constraints

see [constraints.md](constraints.md)
