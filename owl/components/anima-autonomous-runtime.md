# anima-autonomous-runtime

experimental local python research harness coupling a gemma causal language model, sparse autoencoder feature walkers, a custom metal valence kernel, and the live tcp mri server.

## state

- sparse feature walker state: 64 migrating feature probes over a 131K-dimensional sae latent space, combinadic correlation memory, and multi-signal reward history (valence, sentiment, prediction accuracy)
- packed int32 body state buffer (`32768` entries packing signed Q16 correlation, unsigned importance, and `PLEASURE` / `PAIN` / `NOVELTY` enum bits) shared zero-copy with Apple Metal (`anima_body.metal`)
- control-mode toggle (`zombie.py`) running identical sae telemetry hooks with all feedback, deep recurrence, and autonomous steering disabled

## capabilities

- execute conversational generation on Apple Silicon (`mps`) while streaming per-layer float32 activations to connected desktop viewers via `MRIServer`
- accumulate gated feature activations into pleasure, pain, and novelty valence scalars on the GPU via `MetalBridge` (`anima_metabolism` compute kernel)
- run an unsteered measurement-only control baseline (`ZombieSoul`) to compare autonomous feedback runs against unmodified `model.generate()` trajectories

## interfaces

exposes:
- local cli scripts `anima/anima.py`, `anima/zombie.py`, `anima/llmri.py`, and `anima/mri_server.py`

depends on:
- local Hugging Face / `sae_lens` checkpoints, PyTorch `mps`, PyObjC `Metal`, and [activation-probe-and-clustering](activation-probe-and-clustering.md) / [causal-intervention-engine](causal-intervention-engine.md) protocols

## invariants

- `zombie.py` never mutates hidden states or updates feature correlation weights during generation
- `anima_metabolism` ignores weak feature activations (`act < 0.1`) and near-zero correlations (`|correlation| < 0.01`)
