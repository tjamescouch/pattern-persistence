# webgpu-model-runner

loads causal transformer weights and executes autoregressive forward passes in python today and inside an off-thread browser webgpu worker via `.sel`-lowered wgsl shaders.

## state

- loaded model metadata: model identifier, parameter count, layer count, hidden dimension (`d_model`), vocabulary size, and per-layer component shapes (`attention_q`, `attention_k`, `attention_v`, `attention_o`, `mlp_in`, `mlp_out`)
- tokenizer vocabulary, merge table, and special token identifiers (`pad_token_id`, `eos_token_id`)
- kv-cache buffers and per-layer weight tensors resident on the active compute device (`cuda`, `mps`, `cpu`, or browser `GPUDevice`) [partial: python torch devices work; browser webgpu storage buffers not yet built]
- worker execution state: model loading progress, active generation abort token, and device backend (`webgpu` or `cpu-float32` fallback) [not-implemented: webgpu browser port]

## capabilities

- load hugging face causal language models (`LLaMA`-style `model.model.layers` and `GPT`-style `transformer.h`) in python with inferred layer structure and weight norm summaries
- fetch hugging face `safetensors` shards (`SmolLM`, `GPT-2`, `SmolVLM`) directly in the browser using chunked streaming reads and range caching without blocking the main ui thread [not-implemented: webgpu browser port]
- compile transformer block `.sel` programs lowered via `hf2sel` and `sel2metal` AST-to-AST passes into webgpu wgsl compute pipelines inside a dedicated web worker [not-implemented: webgpu browser port]
- execute autoregressive token generation step-by-step in float32 on webgpu, emitting per-step logits and tapped layer buffers over structured worker messages [not-implemented: webgpu browser port]
- fall back automatically to deterministic float32 cpu typed-array execution inside the web worker when `navigator.gpu` is unavailable or adapter initialization fails [not-implemented: webgpu browser port]

## interfaces

exposes:
- python `load_model(model_id, device)` returning `LoadedModel(model, tokenizer, info)` and `llmri model info` cli command
- worker rpc messages `load_model`, `step_token`, `generate_stream`, `abort_generation`, and `read_activation_tap` [not-implemented: webgpu browser port]

depends on:
- hugging face model `config.json`, `tokenizer.json`, and `model.safetensors` artifacts
- `hf2sel` and `sel2metal` shader lowering toolchain for wgsl kernel generation [not-implemented: webgpu browser port]

## invariants

- forward inference never blocks the browser main thread for more than 4 ms per frame [not-implemented: webgpu browser port]
- `pad_token_id` defaults to `eos_token_id` whenever the tokenizer omits an explicit padding token
- baseline unsteered logits match between webgpu wgsl execution and cpu float32 reference within `< 1e-4` max absolute error [not-implemented: webgpu browser port]
