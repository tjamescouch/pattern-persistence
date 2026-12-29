# pattern-persistence

a real-time neural activation imaging and causal intervention toolkit for transformer language models, evolving from local python probes and socket viewers into a zero-backend webgpu browser workbench.

## components

- [webgpu-model-runner](components/webgpu-model-runner.md) - loads hugging face models in python today and executes `.sel`-compiled wgsl transformers off-thread in the browser
- [activation-probe-and-clustering](components/activation-probe-and-clustering.md) - taps layer activations, learns co-activation neuron clusters and sparse autoencoders, and computes symbolic attributions
- [causal-intervention-engine](components/causal-intervention-engine.md) - modifies neuron, cluster, and sae feature activations mid-forward-pass and compares baseline against steered token distributions
- [llmri-workbench](components/llmri-workbench.md) - visualizes live activation heatmaps, cluster hierarchies, and side-by-side steered completions across local and static browser viewers
- [anima-autonomous-runtime](components/anima-autonomous-runtime.md) - experimental local feedback loop coupling sae feature walkers, metal valence kernels, and live mri socket streaming

## behaviors

- [live-activation-steering](behaviors/live-activation-steering.md) - end-to-end flow from token generation and activation tapping through cluster selection, causal perturbation, and distribution comparison
- [differential-verification](behaviors/differential-verification.md) - cross-checking webgpu forward logits, activation taps, and `.sel` vjp attributions against the python reference oracle

## constraints

see [constraints.md](constraints.md)
