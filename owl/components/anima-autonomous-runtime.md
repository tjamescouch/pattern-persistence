# anima-autonomous-runtime

archival local python, pytorch, pygame, and apple metal socket harness retained for historical context alongside the zero-backend browser workbench.

## state

- migrating sparse-autoencoder feature walker state (`64` probes over a `131K`-dimensional latent space), combinadic correlation memory, and multi-signal valence history
- packed `int32` body state buffer (`32,768` entries packing signed Q16 correlation, importance, and pleasure/pain/novelty flags) shared with an Apple Metal kernel (`anima/anima_body.metal`)
- unsteered control-mode flag (`anima/zombie.py`) running telemetry hooks with all feedback and autonomous steering disabled

## capabilities

- execute local Apple Silicon (`mps`) Gemma generation while streaming per-layer `float32` activations over TCP port `9999` (`anima/anima.py`, `anima/mri_server.py`, `anima/mri_viewer.py`) [deprecated: archival local prototype superseded by zero-backend WebGPU LLMRI workbench]
- accumulate gated feature activations into exploratory valence scalars via a local PyObjC Metal compute bridge (`anima/metal_bridge.py`) [deprecated: archival local prototype superseded by zero-backend WebGPU LLMRI workbench]
- run an unsteered measurement-only control baseline (`anima/zombie.py`) comparing feedback runs against unmodified generation [deprecated: archival local prototype superseded by zero-backend WebGPU LLMRI workbench]

## interfaces

exposes:
- archival local CLI scripts `anima/anima.py`, `anima/zombie.py`, `anima/mri_server.py`, and `anima/mri_viewer.py`

depends on:
- local Hugging Face and `sae_lens` checkpoints, PyTorch `mps`, Pygame, PyObjC `Metal`, and legacy TCP socket framing

## invariants

- `anima/zombie.py` never mutates hidden states or updates feature correlation weights during generation
- no active browser workbench component depends on `anima/` processes or TCP sockets
