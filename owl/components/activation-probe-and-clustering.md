# activation-probe-and-clustering

captures per-layer transformer activations, compresses traces, groups neurons into co-activation hierarchies and sparse autoencoder features, and computes symbolic attribution saliency.

## state

- activation traces (`ActivationTrace` and `MRIScan`): layer index, component tag (`resid`, `attn`, `mlp`), token indices, float32 activation slices, and summary statistics (`min`, `max`, `mean`, `std`)
- fast tensor transform (`FTT`) archives: symmetric per-token int8 quantized `ftt_data.bin`, float32 `scales.pt`, and `meta.json` shape descriptors
- rolling observation window (up to 200-500 token activation vectors per selected layer) for correlation matrix estimation
- hierarchical cluster tree (`CircleNode` hierarchy and `HebbianLayout` 2d coordinates): pairwise pearson/cosine correlation distance `1 - |corr|`, average-linkage agglomerative clusters, and nested circle-packing radii
- sparse autoencoder (`SparseAutoencoder`) weights (`encoder`, `decoder`) with per-feature mean activation, L0 sparsity, and top activating tokens
- gpu storage buffers holding live residual stream, attention output, and mlp post-nonlinearity activations plus symbolic `.sel` vector-jacobian product (`∂logit/∂h`) saliency maps (`viewer/model_runner.mjs`)

## capabilities

- hook transformer blocks in python (`ActivationTracer`, `LLMRI`) to record batch corpus traces to `.pt` or stream live last-token float32 scans over length-prefixed tcp json (`MRIServer` port 9999) [partial: python `ActivationTracer` hooks llama-style `model.model.layers` `mlp` and `self_attn`; browser `WebGPURunner` and `CpuFloat32Runner` tap both llama-style and gpt2-style `resid`, `attn`, and `mlp`]
- quantize and memory-map large activation corpora on disk via `FTT_Writer` and `FTT_Loader` without exhausting host ram
- train L1-penalized ReLU sparse autoencoders (`llmri features train-sae`) and summarize top-activating tokens per latent coordinate
- compute pairwise neuron co-activation correlation matrices across >= 20 observed tokens and build nested average-linkage hierarchical clusters (`HierarchicalCirclePack`) and 2d co-activation projections (`HebbianLayout`)
- tap per-layer residual streams, attention outputs, and mlp neuron activations directly inside webgpu storage buffers with zero host copy unless inspected
- import and export json activation traces in the browser (`export_trace` / `import_trace`) for offline replay and cross-runtime comparison
- compute exact single-step per-neuron attribution saliency (`∂logit_target / ∂h_layer`) in-browser via symbolic `.sel` reverse-mode VJP kernels lowered to wgsl (`viewer/llmri_wgsl.mjs`)
- update online cosine and pearson co-activation hierarchical clustering and Oja 2d Hebbian layouts incrementally in the worker (`viewer/clustering.mjs`) as tokens stream

## interfaces

exposes:
- python `ActivationTracer`, `FTT_Writer` / `FTT_Loader`, `SparseAutoencoder`, `HierarchicalCirclePack`, `HebbianLayout`, and `MRIServer` tcp stream (`[uint32 length][json body]`)
- `llmri trace activations`, `llmri stats weights`, `llmri stats activations`, and `llmri features` cli subcommands
- browser probe API returning typed float32 views of tapped layer activations, VJP saliency vectors, and serialized cluster dendrogram nodes

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) forward pass hooks and gpu storage buffers

## invariants

- zero-variance neurons have their normalization divisor clamped to `1.0` so correlation matrices never produce `NaN` or `Inf`
- clustering requires at least 20 activation observations for hierarchical circle packing (`10` for 2d hebbian projection) before replacing the default grid layout
- tapping activations in passive mode never mutates forward-pass hidden states or alters output logits
