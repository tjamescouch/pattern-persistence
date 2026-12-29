# llmri-workbench

interactive visual instrument for inspecting live neural activations, navigating co-activation hierarchies, applying causal interventions, and comparing baseline versus steered completions.

## state

- active viewport state: selected layer index, visualization mode (`grid`, `hebbian`, `circles`, `fft`, `influence`, `diff`, `saliency`), colormap, window/level contrast, log-scale toggle, and 1-99% percentile clipping toggle
- selected target state: hovered and selected neuron index, cluster node (`CircleNode`), or sae feature id, plus active boost/ablate/clamp controls
- dual output transcript panes displaying synchronized baseline tokens alongside intervened tokens, per-step `KL` divergence sparkline, and top-k probability shift table [partial: `llmri/server.py` renders static precomputed sweep tables; live dual-pane browser streaming not yet built]
- serializable url hash / query state encoding model id, prompt, seed, selected layer, and active interventions for zero-backend reproducible sharing [not-implemented: webgpu browser port]

## capabilities

- render live token-by-token layer scans in the local desktop `mri_viewer.py` client (pygame) with window/level dragging, grid view, 2d hebbian topology, zoomable nested circle-packing clusters, 2d FFT spectrum, and frame-to-frame diff mode
- serve precomputed sae feature intervention sweeps (`results/feature_sweep.json`) via the local `llmri.server` FastAPI HTML viewer (`/`, `/api/sweep/summary`, `/api/sweep/run/{idx}`) [deprecated: superseded by the zero-backend static webgpu workbench for live exploration]
- run as a zero-backend static GitHub Pages application (`viewer/index.html`) sustaining 60 FPS WebGL2/WebGPU phosphor activation heatmaps and interactive cluster dendrograms while the worker streams tokens [not-implemented: webgpu browser port]
- expose accessible keyboard and pointer controls tagged with semantic ARIA attributes and deterministic `data-layer`, `data-neuron`, and `data-cluster` DOM selectors for inspection and automated testing [not-implemented: webgpu browser port]
- encode and restore complete intervention experiments (model, prompt, layer, neuron/cluster/vector edits) directly from the browser URL without any server storage [not-implemented: webgpu browser port]

## interfaces

exposes:
- local `anima/mri_viewer.py` and `anima/mri_client.py` tcp viewers and `llmri/server.py` HTTP sweep viewer
- static browser entry point `viewer/index.html` deployable directly to GitHub Pages [not-implemented: webgpu browser port]

depends on:
- [webgpu-model-runner](webgpu-model-runner.md) token generation stream and model structure metadata
- [activation-probe-and-clustering](activation-probe-and-clustering.md) live activation buffers, cluster trees, and VJP saliency maps
- [causal-intervention-engine](causal-intervention-engine.md) real-time perturbation controls and `KL` / top-k distribution metrics

## invariants

- switching visualization modes, colormaps, or window/level scaling never interrupts or slows ongoing token generation
- every selectable layer, cluster, and neuron control in `viewer/index.html` carries matching ARIA roles/labels and `data-layer`, `data-cluster`, or `data-neuron` attributes [not-implemented: webgpu browser port]
- loading a shared workbench URL reproduces the exact active intervention table before the first token is generated [not-implemented: webgpu browser port]
