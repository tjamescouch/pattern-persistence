# llmri-workbench

zero-backend visual instrument (`viewer/index.html`) for inspecting live neural activations, navigating cortical circle-packing clusters, applying causal interventions, and comparing baseline versus steered completions.

## state

- active viewport state: selected layer index, tapped component (`mlp`, `resid`, `attn`), visualization mode (`grid`, `circles`, `hebbian`, `saliency`, `diff`, `fft`), colormap (`phosphor`, `signed`, `viridis`), window/level contrast, log-scale toggle, and `1..99%` percentile clipping toggle
- selected target state: hovered and selected neuron index or co-activation cluster node, plus active scale/boost, ablate, clamp, and steering-vector controls
- dual output transcript panes displaying synchronized baseline tokens alongside intervened tokens, live phosphor `KL(P_base || P_int)` and Shannon entropy oscilloscope, and top-k probability shift table
- serializable `#steer=` URL hash state encoding model ID, prompt, layer, component, visualization mode, compute backend preference, and active interventions

## capabilities

- run as a zero-backend static GitHub Pages application (`viewer/index.html`) sustaining `60 FPS` surgical monochrome phosphor activation heatmaps, nested circle-pack cortical cluster maps, `2`D Hebbian projections, `∂logit/∂h` saliency maps, and `KL` divergence oscilloscopes while tokens stream off-thread
- expose accessible keyboard and pointer controls tagged with semantic ARIA attributes and deterministic `data-layer`, `data-neuron`, and `data-cluster` selectors
- encode and restore complete causal intervention experiments (model, prompt, layer, component, neuron/cluster/vector edits) directly from the `#steer=` URL fragment without server storage
- render local desktop Pygame socket scans (`anima/mri_viewer.py`, `anima/mri_client.py`) [deprecated: archival local prototype superseded by zero-backend WebGPU LLMRI workbench]
- serve precomputed offline SAE feature sweeps via the local FastAPI HTML server (`llmri/server.py`) [deprecated: superseded by zero-backend WebGPU LLMRI workbench]

## interfaces

exposes:
- static browser application at `viewer/index.html` deployed to GitHub Pages (`https://tjamescouch.github.io/pattern-persistence/`)
- `#steer=` URL fragment deep-linking protocol

depends on:
- [webgpu-model-runner](webgpu-model-runner.md)
- [activation-probe-and-clustering](activation-probe-and-clustering.md)
- [causal-intervention-engine](causal-intervention-engine.md)

## invariants

- switching visualization modes, colormaps, or window/level contrast never interrupts or slows ongoing token generation
- every selectable layer, cluster, and neuron control carries matching ARIA roles/labels and `data-layer`, `data-cluster`, or `data-neuron` attributes
- loading a shared `#steer=` URL reproduces the exact active intervention table before the first token is generated
