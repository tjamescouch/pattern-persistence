# LLMRI: Real-Time Neural Activation Viewer for LLMs

> [!WARNING]
> **Experimental Research Archive — Nothing Is Proven Here.** This repository contains early, exploratory prototypes shared strictly for curiosity and historical context. No mathematical, empirical, or production claims are proven or guaranteed, and the code is not actively maintained.

**Live Zero-Backend WebGPU Workbench:** [**https://tjamescouch.github.io/pattern-persistence/**](https://tjamescouch.github.io/pattern-persistence/) — stream real Hugging Face `safetensors` models off-thread in your browser, watch 60 FPS residual/MLP heatmaps and co-activation circle-packing clusters form live, apply mid-generation causal interventions (`Scale/Boost`, `Ablate`, `Clamp`, `Steering Vector`), and measure per-token `KL(P_base || P_int)` divergence and symbolic `.sel` `∂logit/∂h` VJP saliency with zero server backend.

![LLMRI Zero-Backend WebGPU Workbench](viewer/hero.png)

A toolkit for visualizing and intervening on transformer activations during inference—both in the zero-backend `.sel`-to-WebGPU browser workbench (`viewer/`) and via the original local Python PyTorch socket probes (`llmri/` and `anima/`).

## Overview

LLMRI provides:

- **Zero-backend `.sel` → WebGPU browser workbench (`viewer/index.html`)**: Transformer forward blocks, causal intervention operators, and reverse-mode `∂logit/∂h` VJP attribution kernels live once in [`sel/llmri.sel`](sel/llmri.sel) and lower via [`sel2metal`](https://github.com/tjamescouch/sel2metal) + [`hf2sel`](https://github.com/tjamescouch/hf2sel) conventions into WebGPU WGSL (`viewer/llmri_wgsl.mjs`) and deterministic `CPU Float32Array` fallback (`viewer/llmri_sel.mjs`) inside a dedicated Web Worker (`viewer/worker.mjs`).
- **Real-time dual-branch causal steering**: Run unperturbed Baseline (`P_base`) vs. Intervened (`P_int`) branches side-by-side sharing prompt KV-cache, plotting live `KL(P_base || P_int)` divergence, Shannon entropy traces, top-k token probability shifts, and token flips.
- **Online hierarchical clustering & 2D cortical maps**: Group neurons by cosine/Pearson co-activation into nested `HierarchicalCirclePack` clusters and 2D Oja/PCA `HebbianLayout` projections at 60 FPS (`viewer/clustering.mjs`, porting `anima/circle_pack.py` and `anima/hebbian_layout.py`).
- **Reproducible `#steer=` URLs**: Every causal intervention experiment (model, prompt, layer, component, neuron/cluster edits) serializes directly into the URL fragment without any backend database.

## Running Locally

### Browser Workbench (Zero Backend)

```bash
python3 -m http.server 8000
# Open http://localhost:8000/viewer/
```

### Verification Suite (`pytest` + Node + Headless Chrome WebGPU)

```bash
pip install -r requirements-dev.txt
pytest -ra
```

### Local Python Socket Runtime (`anima/` & `llmri/`)

```
torch
numpy
pygame
scikit-learn (optional, improves clustering)
```

```bash
# 1. Start local PyTorch model with TCP MRI server on port 9999
python anima/mri_server.py --port 9999 --test

# 2. Connect desktop PyGame viewer
python anima/mri_viewer.py --port 9999
```

## Architecture

```
sel/llmri.sel  ──(src/lower_sel.py via sel2metal SSA autodiff)──►  viewer/llmri_wgsl.mjs (WebGPU f32)
                                                                ►  viewer/llmri_sel.mjs  (CPU f32 fallback)
                                                                ►  llmri/llmri/_sel_gen.py (Python oracle)
```

## Browser & Desktop Viewer Controls

### Navigation & Visualization Modes
| Key / Control | Action |
|-----|-----------|
| `↑` / `↓` or `[data-layer]` strip | Change tapped transformer layer |
| `G` | 2D Grid heatmap view |
| `O` | Circle Packing — nested average-linkage co-activation hierarchy (`>= 20` token samples) |
| `H` | Hebbian 2D — online Oja / PCA co-activation topology (`>= 10` token samples) |
| `D` | Causal `Δh` diff view (`h_intervened − h_baseline`) |
| `F` | Spectral FFT energy view |
| `Shift+Drag` (`W` to reset) | Window / Level contrast control |

### Causal Interventions
| Key / Control | Action |
|-----|-----------|
| Click `[data-neuron]` / `[data-cluster]` | Select individual neuron or functional co-activation cluster |
| Double-click circle (`Esc` to zoom out) | Zoom into nested sub-cluster |
| `B` or `SCALE / BOOST` slider | Multiply target activations (`h_i ← α h_i`) |
| `X` or `h ← 0` (`ABLATE`) | Silence target neuron or cluster (`h_i ← 0`) |
| `CLAMP (c)` | Clamp target activations to constant (`h_i ← c`) |
| `STEER (+αv)` | Add normalized steering vector (`h ← h + α v`) |
| `\` or `CLEAR EDITS` | Zero active intervention table (`KL(P_base || P_int) == 0`) |

## Limitations & Scientific Honesty

- **Correlational clustering**: Co-activation clusters do not prove functional modularity.
- **Single-layer intervention**: Downstream layers can compensate or amplify perturbations nonlinearly.
- **Exploratory probes only**: Behavioral or token-distribution shifts under ablation or steering test local sensitivity, not consciousness, honesty, or proven internal self-models.

## Specification (`owl/`)

This repository is specified in [OWL](owl/product.md):

- [`owl/product.md`](owl/product.md) — system overview, components, and behaviors
- [`owl/components/webgpu-model-runner.md`](owl/components/webgpu-model-runner.md) — chunked `safetensors` streaming and `.sel`-lowered WebGPU / CPU worker execution
- [`owl/components/activation-probe-and-clustering.md`](owl/components/activation-probe-and-clustering.md) — GPU activation taps, `.sel` VJP saliency, `HierarchicalCirclePack`, and `HebbianLayout`
- [`owl/components/causal-intervention-engine.md`](owl/components/causal-intervention-engine.md) — dual-branch `scale`/`ablate`/`clamp`/`steering_vector` engine and `KL(P_base || P_int)` metrics
- [`owl/components/llmri-workbench.md`](owl/components/llmri-workbench.md) — 60 FPS phosphor workbench, ARIA `[data-layer]`/`[data-cluster]`/`[data-neuron]` DOM, and `#steer=` URLs
- [`owl/components/anima-autonomous-runtime.md`](owl/components/anima-autonomous-runtime.md) — archival local PyTorch + Apple Metal feedback & TCP MRI harness
- [`owl/behaviors/live-activation-steering.md`](owl/behaviors/live-activation-steering.md) — end-to-end streaming, clustering, and dual-branch causal perturbation flow
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — `< 1e-4` cross-runtime parity and VJP vs finite-difference verification
- [`owl/constraints.md`](owl/constraints.md) — single-source `.sel` lowering, zero-backend hosting, numerical safety, and scientific honesty rules

## License

[MIT](LICENSE)
