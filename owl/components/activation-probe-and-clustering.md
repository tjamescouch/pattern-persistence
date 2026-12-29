# activation-probe-and-clustering

per-layer transformer activation tapping, online hierarchical co-activation clustering, and symbolic `.sel` gradient attribution saliency.

## state

- tapped GPU storage buffers (and typed `float32` views) holding per-layer residual stream (`resid`), attention output (`attn`), and MLP post-nonlinearity (`mlp`) activations plus symbolic `.sel` reverse-mode (`∂logit/∂h`) saliency maps
- rolling observation window (`200..500` token activation vectors per selected layer) for online correlation estimation
- hierarchical cluster tree and `2`D cortical topology: pairwise Pearson/cosine correlation distance (`1 - |corr|`), average-linkage agglomerative clusters with nested circle-packing radii, and online Oja/PCA `2`D Hebbian coordinates
- offline archive structures: `int8`-quantized Fast Tensor Transform (`FTT`) corpus files and trained `SparseAutoencoder` encoder/decoder weights

## capabilities

- tap per-layer residual streams, attention outputs, and MLP neuron activations across both `Llama`-style and `GPT-2`-style architectures directly inside WebGPU storage buffers with zero host copy until inspected
- compute exact single-step per-neuron attribution saliency (`∂logit_target / ∂h_layer`) in-browser via symbolic `.sel` reverse-mode vector-Jacobian product kernels lowered to WGSL
- update online cosine and Pearson co-activation hierarchical circle-packing trees (`>= 20` token observations) and `2`D Oja Hebbian layouts (`>= 10` token observations) incrementally in the Web Worker as tokens stream
- export and import JSON activation traces in the browser for offline replay and cross-runtime comparison
- quantize offline activation corpora via `FTT` and train L1-penalized ReLU sparse autoencoders in the Python CLI (`llmri features train-sae`)
- stream live last-token `float32` scans over TCP port `9999` from the local Python `anima/mri_server.py` harness [deprecated: archival local prototype superseded by zero-backend WebGPU LLMRI workbench]
- project live WebGPU residual streams through pretrained cross-layer Sparse Autoencoder (SAE) feature dictionaries in-browser to inspect monosemantic feature activations alongside co-activation clusters [not-implemented: cross-layer sparse autoencoder (SAE) feature dictionary projection & monosemantic feature clamping on WebGPU]

## interfaces

exposes:
- browser worker probe protocol returning typed `float32` views of tapped layer activations, symbolic saliency vectors, serialized circle-pack dendrograms, `2`D Hebbian coordinates, and JSON trace import/export payloads
- offline Python `llmri trace`, `llmri stats`, and `llmri features` CLI subcommands

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) forward pass hooks and GPU storage buffers

## invariants

- zero-variance neurons have their normalization divisor clamped to `1.0` so correlation matrices never produce `NaN` or `Inf`
- hierarchical circle packing waits for at least `20` activation observations (`10` for `2`D Hebbian projection) before replacing the deterministic `2`D grid layout
- passive activation tapping never mutates forward-pass hidden states or alters output logits
