# webgpu-model-runner

loads causal transformer weights and executes autoregressive forward passes in python today and inside an off-thread browser webgpu worker via `.sel`-lowered wgsl shaders.

## state

- loaded model metadata: model identifier, parameter count, layer count, hidden dimension (`d_model`), vocabulary size, and per-layer component shapes (`attention_q`, `attention_k`, `attention_v`, `attention_o`, `mlp_in`, `mlp_out`)
- tokenizer vocabulary, merge table, and special token identifiers (`pad_token_id`, `eos_token_id`)
- kv-cache buffers and per-layer weight tensors resident on the active compute device (`cuda`, `mps`, `cpu`, or browser `GPUDevice` storage buffers in `viewer/model_runner.mjs`)
- worker execution state: model loading progress, active generation abort token, and device backend (`webgpu` default with automatic and manual Settings toggle for `cpu-float32` fallback)

## capabilities

- load hugging face causal language models (`LLaMA`-style `model.model.layers` and `GPT`-style `transformer.h`) in python with inferred layer structure and weight norm summaries
- fetch hugging face `safetensors` shards (`TinyLLama`, `SmolLM2`, `GPT-2`, `SmolVLM` text decoder) directly in the browser using chunked streaming reads and browser Cache API storage without blocking the main ui thread (`viewer/safetensors.mjs`)
- compile transformer block `.sel` programs (`sel/llmri.sel`) lowered via `hf2sel` conventions and `sel2metal` AST-to-AST passes into webgpu wgsl compute pipelines (`viewer/llmri_wgsl.mjs`) inside a dedicated web worker (`viewer/worker.mjs`)
- execute autoregressive token generation step-by-step in float32 on webgpu, emitting per-step logits and tapped layer buffers over structured worker messages
- fall back automatically (or via manual Settings toggle) to deterministic float32 cpu typed-array execution (`CpuFloat32Runner`) inside the web worker when `navigator.gpu` is unavailable or adapter initialization fails

## interfaces

exposes:
- python `load_model(model_id, device)` returning `LoadedModel(model, tokenizer, info)` and `llmri model info` cli command
- worker rpc messages `load_model`, `set_backend`, `step_token`, `generate_stream`, `abort_generation`, and `read_activation_tap`

depends on:
- hugging face model `config.json`, `tokenizer.json`, and `model.safetensors` artifacts
- `hf2sel` conventions and `sel2metal` shader lowering toolchain (`src/lower_sel.py`) for wgsl kernel generation

## invariants

- forward inference executes inside `viewer/worker.mjs` and never blocks the browser main thread
- `pad_token_id` defaults to `eos_token_id` whenever the tokenizer omits an explicit padding token
- baseline unsteered logits match between webgpu wgsl execution and cpu float32 reference within `< 1e-4` max absolute error
