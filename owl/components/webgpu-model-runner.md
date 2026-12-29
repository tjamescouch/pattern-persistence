# webgpu-model-runner

chunked hugging face `safetensors` streamer and off-thread `.sel`-lowered webgpu and cpu transformer execution engine.

## state

- loaded model metadata: model identifier, parameter count, layer count, hidden dimension, vocabulary size, and per-layer projection shapes (`attention_q`, `attention_k`, `attention_v`, `attention_o`, `mlp_in`, `mlp_out`)
- tokenizer vocabulary, merge table, and special token identifiers (`pad_token_id`, `eos_token_id`)
- KV-cache buffers and per-layer weight tensors resident in browser `GPUDevice` storage buffers (or `Float32Array` worker fallback buffers)
- worker execution state: chunked download progress, active generation abort token, and compute backend (`webgpu` default with automatic and manual Settings override for `cpu-float32` fallback)

## capabilities

- stream `BF16`, `F16`, and `F32` Hugging Face `safetensors` shards (`TinyLlama`, `SmolLM2`, `GPT-2`, `SmolVLM` text decoder) directly in the browser using bounded chunked reads and browser Cache API storage without blocking the UI thread
- compile `.sel` transformer block programs (`sel/llmri.sel`) into WebGPU WGSL compute pipelines inside a dedicated Web Worker
- execute autoregressive token generation step-by-step in `float32` on WebGPU, emitting per-step vocabulary logits and tapped layer activation buffers over structured worker messages
- fall back automatically (or via manual Settings toggle) to deterministic `float32` CPU typed-array execution inside the Web Worker when WebGPU is unavailable
- load Hugging Face causal language models (`Llama`-style and `GPT`-style) in the offline Python archive for reference verification and weight-norm inspection

## interfaces

exposes:
- Web Worker command messages for model loading, backend switching, single-token stepping, streaming generation, generation abort, and activation tap readback
- Python reference loader (`load_model`) and `llmri model info` CLI command

depends on:
- Hugging Face `config.json`, `tokenizer.json`, and `model.safetensors` artifacts
- `hf2sel` conventions and `sel2metal` shader lowering toolchain (`src/lower_sel.py`)

## invariants

- forward inference executes inside the Web Worker and never blocks the browser main thread
- `pad_token_id` defaults to `eos_token_id` whenever the tokenizer omits an explicit padding token
- baseline unsteered logits match between WebGPU WGSL execution and the `float32` reference oracle within `< 1e-4` maximum absolute error
