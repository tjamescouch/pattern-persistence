# llmri-workbench

interactive visual instrument for inspecting live neural activations, navigating co-activation hierarchies, applying causal interventions, and comparing baseline versus steered completions.

## state

- active viewport state: selected layer index, tapped component (`mlp`, `resid`, `attn`), visualization mode (`grid`, `circles`, `hebbian`, `saliency`, `diff`, `fft`), colormap (`phosphor`, `signed`, `viridis`), window/level contrast, log-scale toggle, and 1-99% percentile clipping toggle
- selected target state: hovered and selected neuron index or co-activation cluster node, plus active scale/boost, ablate, clamp, and steering-vector controls
- dual output transcript panes displaying synchronized baseline tokens alongside intervened tokens, live phosphor `KL(P_base || P_int)` & Shannon entropy oscilloscope, and top-k probability shift table
- serializable `#steer=` url hash state encoding model id, prompt, layer, component, visualization mode, backend preference, and active interventions for zero-backend reproducible sharing

## capabilities

- render live token-by-token layer scans in the local desktop `mri_viewer.py` client (pygame) with window/level dragging, grid view, 2d hebbian topology, zoomable nested circle-packing clusters, 2d FFT spectrum, and frame-to-frame diff mode
- serve precomputed sae feature intervention sweeps (`results/feature_sweep.json`) via the local `llmri.server` FastAPI HTML viewer (`/`, `/api/sweep/summary`, `/api/sweep/run/{idx}`) [deprecated: superseded by the zero-backend static webgpu workbench for live exploration]
- run as a zero-backend static GitHub Pages application (`viewer/index.html` + `viewer/app.mjs`) sustaining 60 FPS surgical monochrome phosphor activation heatmaps, nested circle-pack cluster maps, and `KL` divergence scopes while `viewer/worker.mjs` streams tokens off-thread
- expose accessible keyboard and pointer controls tagged with semantic ARIA attributes and deterministic `data-layer`, `data-neuron`, and `data-cluster` DOM selectors for inspection and automated testing
- encode and restore complete intervention experiments (model, prompt, layer, neuron/cluster/vector edits) directly from the `#steer=` browser URL fragment without any server storage

## interfaces

exposes:
- local `anima/mri_viewer.py` and `anima/mri_client.py` tcp viewers and `llmri/server.py` HTTP sweep viewer
- static browser entry point `viewer/index.html` deployed directly to GitHub Pages (`https://tjamescouch.github.io/pattern-persistence/`)

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) token generation stream and model structure metadata
- [activation-probe-and-clustering](activation-probe-and-clustering.md) live activation buffers, cluster trees, and VJP saliency maps
- [causal-intervention-engine](causal-intervention-engine.md) real-time perturbation controls and `KL` / top-k distribution metrics

## invariants

- switching visualization modes, colormaps, or window/level scaling never interrupts or slows ongoing token generation
- every selectable layer, cluster, and neuron control in `viewer/index.html` carries matching ARIA roles/labels and `data-layer`, `data-cluster`, or `data-neuron` attributes
- loading a shared `#steer=` workbench URL reproduces the exact active intervention table before the first token is generated
