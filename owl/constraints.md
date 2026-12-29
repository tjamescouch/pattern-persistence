# constraints

architectural, numerical, deployment, and scientific honesty rules across all pattern-persistence runtimes and viewers.

## single-source `.sel` kernel lowering

> express browser transformer forward blocks and reverse-mode attribution (`∂logit/∂h`) kernels once in `sel/llmri.sel` and lower them via `hf2sel` conventions and `sel2metal` (`src/lower_sel.py`) into WebGPU WGSL (`viewer/llmri_wgsl.mjs`), JavaScript CPU fallback (`viewer/llmri_sel.mjs`), and Python reference functions (`llmri/llmri/_sel_gen.py`) rather than hand-authoring divergent forward and backward shader strings.

- preserve the Python PyTorch code (`llmri/` and `anima/`) intact as the offline research archive and golden numerical oracle for [differential-verification](behaviors/differential-verification.md)

## zero-backend static deployment

- run the browser workbench (`viewer/index.html` and its static ES module assets) `100%` client-side from static hosting (GitHub Pages or a local static HTTP server) with zero required Python, FastAPI, WebSocket, or cloud inference servers
- keep all user prompts, activation traces, and causal steering sessions strictly local on the visitor's device

## off-thread responsiveness and streaming

- execute all `safetensors` fetching, tensor deserialization, WebGPU buffer uploads, WGSL dispatches, CPU fallback math, and hierarchical clustering inside a dedicated Web Worker (`viewer/worker.mjs`) so the main UI thread stays responsive at `60 FPS`
- stream model weights in bounded chunks (`viewer/safetensors.mjs`) with progress reporting and browser Cache API persistence so models (`TinyLlama`, `GPT-2`, `SmolLM2`, `SmolVLM`) load without doubling peak JavaScript heap memory

## numerical fidelity and safety

- verify WebGPU forward logits, per-layer activation taps, causal edits, and `.sel` symbolic attributions to `< 1e-4` `float32` tolerance against the reference oracle (`tests/test_llmri_webgpu.py`)
- clamp intervened hidden activations to `[-1e4, 1e4]` and guard zero-norm correlation denominators so extreme multipliers never poison GPU buffers or UI heatmaps with `NaN` or `Inf`

## accessibility and inspectability

- expose semantic ARIA roles and deterministic `data-layer`, `data-neuron`, and `data-cluster` attributes across interactive workbench controls, alongside shareable `#steer=` URL hash state for reproducible causal intervention links
- license all original source code, `.sel` specifications, and documentation under MIT (`LICENSE`)

## scientific honesty

> **Experimental Research Archive — Nothing Is Proven Here.** Every user-facing README and workbench header must clearly state that co-activation clusters and single-layer interventions are exploratory mechanistic probes—correlation does not prove functional modularity, and behavioral shifts under ablation or steering do not establish consciousness, honesty, or proven internal self-models.
