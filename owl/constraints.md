# constraints

architectural, numerical, deployment, and scientific honesty rules that apply across all pattern-persistence runtimes and viewers.

## single-source `.sel` kernel lowering

- express browser transformer forward blocks and reverse-mode VJP attribution (`∂logit/∂h`) kernels in `.sel` as the single mathematical source of truth, lowered AST-to-AST via `hf2sel` and `sel2metal` into WebGPU WGSL shaders rather than hand-authoring divergent forward and backward shader strings [not-implemented: webgpu browser port].
- keep existing Python PyTorch (`llmri/` and `anima/`) code intact as the offline research archive and golden numerical oracle for [differential-verification](behaviors/differential-verification.md).

## zero-backend static deployment

- the browser workbench (`viewer/index.html` and its static assets) must run entirely client-side from static hosting (GitHub Pages or `python3 -m http.server`) with zero required Python, FastAPI, WebSocket, or cloud inference servers [not-implemented: webgpu browser port].
- all user prompts, activation traces, and causal steering sessions execute locally on the visitor's device.

## off-thread responsiveness and streaming

- run all `safetensors` fetching, tensor deserialization, WebGPU buffer uploads, WGSL dispatches, CPU fallback math, and hierarchical clustering inside a Web Worker so the main UI thread stays responsive at 60 FPS [not-implemented: webgpu browser port].
- stream model weights in bounded chunks with progress reporting and browser Cache API / OPFS persistence so models (`GPT-2`, `SmolLM`, `SmolVLM`) load without doubling peak JS heap memory [not-implemented: webgpu browser port].

## numerical fidelity and safety

- verify WebGPU forward logits, per-layer activation taps, causal edits, and `.sel` VJP attributions to `< 1e-4` float32 tolerance against the reference oracle [not-implemented: webgpu browser port].
- clamp intervened hidden activations to `[-1e4, 1e4]` and guard zero-norm correlation denominators so extreme user multipliers never poison GPU buffers or UI heatmaps with `NaN` or `Inf`.

## accessibility and inspectability

- expose semantic ARIA roles and deterministic `data-layer`, `data-neuron`, and `data-cluster` attributes across interactive workbench controls, alongside shareable URL hash state for reproducible causal intervention links [not-implemented: webgpu browser port].

## scientific honesty

> **Experimental Research Archive — Nothing Is Proven Here.** Every user-facing README and workbench header must clearly state that co-activation clusters and single-layer interventions are exploratory mechanistic probes—correlation does not prove functional modularity, and behavioral shifts under ablation or steering do not establish consciousness, honesty, or proven internal self-models.
