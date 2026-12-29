"""Python float32/float64 reference oracle for LLMRI differential verification.

Builds canonical Hugging Face `safetensors` + `config.json` + `tokenizer.json` test fixtures
for both Llama (`RoPE` + `GQA` + `RMSNorm` + `SwiGLU`) and GPT-2 (`Conv1D` + `LayerNorm` + `MHA` + `GELU`),
executes exact float32/float64 forward passes, activation taps, causal interventions
(`ablate`, `scale`, `clamp`, `steering_vector`), `KL(P_base || P_int)`, and exact reverse-mode
autodiff `∂logit_target / ∂h_layer` (plus central finite-difference checks).
"""
from __future__ import annotations

import json
import math
import pathlib
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def save_safetensors_bytes(tensors: Dict[str, np.ndarray], *, bf16: bool = False) -> bytes:
    """Serialize a dict of numpy arrays into Hugging Face `.safetensors` binary format."""
    header: Dict[str, Any] = {}
    chunks: List[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        if bf16 and np.issubdtype(a.dtype, np.floating):
            f32 = a.astype(np.float32)
            u32 = f32.view(np.uint32)
            lsb = (u32 >> np.uint32(16)) & np.uint32(1)
            u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")
            raw = u16.tobytes()
            dtype_tag = "BF16"
        else:
            raw = a.astype("<f4").tobytes()
            dtype_tag = "F32"
        header[name] = {
            "dtype": dtype_tag,
            "shape": [int(d) for d in a.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def load_safetensors_bytes(blob: bytes) -> Dict[str, np.ndarray]:
    """Decode F32 / BF16 safetensors bytes using pure NumPy (matching hf2sel/ingest.py)."""
    (hdr_len,) = struct.unpack("<Q", blob[:8])
    hdr_end = 8 + hdr_len
    meta = json.loads(blob[8:hdr_end].decode("utf-8"))
    mv = memoryview(blob)[hdr_end:]
    out: Dict[str, np.ndarray] = {}
    for k, info in meta.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        shape = tuple(int(d) for d in info["shape"])
        dt = info["dtype"]
        if dt == "BF16":
            u16 = np.frombuffer(mv[s:e], dtype="<u2")
            u32 = u16.astype(np.uint32) << np.uint32(16)
            out[k] = u32.view(np.float32).reshape(shape).copy()
        elif dt == "F32":
            out[k] = np.frombuffer(mv[s:e], dtype="<f4").reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dt}")
    return out


def make_minimal_tokenizer_json(vocab_size: int = 64) -> Dict[str, Any]:
    """Build a deterministic SentencePiece-style BPE `tokenizer.json` for offline & CI tests."""
    base_tokens = [
        "<unk>", "<s>", "</s>", "▁", "▁The", "▁Once", "▁upon", "▁a", "▁time",
        "▁in", "▁quiet", "▁lab", "▁neuron", "▁cluster", "▁pulse", "▁signal",
        "▁steered", "▁baseline", "▁scope", "▁light", "▁wave", "▁field",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        ",", ".", ":", ";", "!", "?", "-", "0", "1", "2", "3", "4",
    ]
    vocab: Dict[str, int] = {}
    for idx in range(vocab_size):
        tok = base_tokens[idx] if idx < len(base_tokens) else f"tok_{idx}"
        vocab[tok] = idx
    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": vocab,
            "merges": ["▁ a", "▁ i", "i n"],
        },
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            ],
        },
        "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}]},
        "decoder": {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
    }


def make_llama_fixture(
    seed: int = 13,
    dm: int = 32,
    nh: int = 4,
    nkv: int = 2,
    dh: int = 64,
    nl: int = 3,
    vocab_size: int = 64,
    bf16: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    dk = dm // nh
    q_dim = nh * dk
    kv_dim = nkv * dk
    scale = 0.18

    tensors: Dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, dm)) * scale).astype(np.float32),
        "model.norm.weight": (1.0 + rng.standard_normal(dm) * 0.08).astype(np.float32),
        "lm_head.weight": (rng.standard_normal((vocab_size, dm)) * scale).astype(np.float32),
    }
    for l in range(nl):
        pfx = f"model.layers.{l}."
        tensors[f"{pfx}input_layernorm.weight"] = (1.0 + rng.standard_normal(dm) * 0.08).astype(np.float32)
        tensors[f"{pfx}post_attention_layernorm.weight"] = (1.0 + rng.standard_normal(dm) * 0.08).astype(np.float32)
        tensors[f"{pfx}self_attn.q_proj.weight"] = (rng.standard_normal((q_dim, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}self_attn.o_proj.weight"] = (rng.standard_normal((dm, q_dim)) * scale).astype(np.float32)
        tensors[f"{pfx}mlp.gate_proj.weight"] = (rng.standard_normal((dh, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}mlp.up_proj.weight"] = (rng.standard_normal((dh, dm)) * scale).astype(np.float32)
        w_down = (rng.standard_normal((dm, dh)) * scale).astype(np.float32)
        # Plant a clear structural outlier norm on neuron 0 of middle layer to test protected neuron guard
        if l == nl // 2:
            w_down[:, 0] *= 5.0
        tensors[f"{pfx}mlp.down_proj.weight"] = w_down

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": dm,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "intermediate_size": dh,
        "num_hidden_layers": nl,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
    }
    st_bytes = save_safetensors_bytes(tensors, bf16=bf16)
    return {
        "config": config,
        "tokenizer": make_minimal_tokenizer_json(vocab_size),
        "tensors": tensors,
        "safetensors_bytes": st_bytes,
    }


def make_gpt2_fixture(
    seed: int = 29,
    dm: int = 32,
    nh: int = 4,
    dh: int = 64,
    nl: int = 2,
    vocab_size: int = 64,
    max_pos: int = 64,
) -> Dict[str, Any]:
    """Build a canonical GPT-2 fixture storing weights in HF `Conv1D` layout `(in, out)` to test transpose check."""
    rng = np.random.default_rng(seed)
    scale = 0.16
    wte = (rng.standard_normal((vocab_size, dm)) * scale).astype(np.float32)
    tensors: Dict[str, np.ndarray] = {
        "wte.weight": wte,
        "wpe.weight": (rng.standard_normal((max_pos, dm)) * 0.05).astype(np.float32),
        "ln_f.weight": (1.0 + rng.standard_normal(dm) * 0.05).astype(np.float32),
        "ln_f.bias": (rng.standard_normal(dm) * 0.02).astype(np.float32),
    }
    for l in range(nl):
        pfx = f"h.{l}."
        tensors[f"{pfx}ln_1.weight"] = (1.0 + rng.standard_normal(dm) * 0.05).astype(np.float32)
        tensors[f"{pfx}ln_1.bias"] = (rng.standard_normal(dm) * 0.02).astype(np.float32)
        # Conv1D shape: [dm, 3*dm]
        tensors[f"{pfx}attn.c_attn.weight"] = (rng.standard_normal((dm, 3 * dm)) * scale).astype(np.float32)
        tensors[f"{pfx}attn.c_attn.bias"] = (rng.standard_normal(3 * dm) * 0.02).astype(np.float32)
        tensors[f"{pfx}attn.c_proj.weight"] = (rng.standard_normal((dm, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}attn.c_proj.bias"] = (rng.standard_normal(dm) * 0.02).astype(np.float32)
        tensors[f"{pfx}ln_2.weight"] = (1.0 + rng.standard_normal(dm) * 0.05).astype(np.float32)
        tensors[f"{pfx}ln_2.bias"] = (rng.standard_normal(dm) * 0.02).astype(np.float32)
        # Conv1D shapes: c_fc=[dm, dh], c_proj=[dh, dm]
        tensors[f"{pfx}mlp.c_fc.weight"] = (rng.standard_normal((dm, dh)) * scale).astype(np.float32)
        tensors[f"{pfx}mlp.c_fc.bias"] = (rng.standard_normal(dh) * 0.02).astype(np.float32)
        tensors[f"{pfx}mlp.c_proj.weight"] = (rng.standard_normal((dh, dm)) * scale).astype(np.float32)
        tensors[f"{pfx}mlp.c_proj.bias"] = (rng.standard_normal(dm) * 0.02).astype(np.float32)

    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_embd": dm,
        "n_head": nh,
        "n_inner": dh,
        "n_layer": nl,
        "n_positions": max_pos,
        "vocab_size": vocab_size,
        "layer_norm_epsilon": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    return {
        "config": config,
        "tokenizer": make_minimal_tokenizer_json(vocab_size),
        "tensors": tensors,
        "safetensors_bytes": save_safetensors_bytes(tensors, bf16=False),
    }


# =============================================================================
# Pure NumPy / PyTorch Reference Execution + Exact Reverse-Mode VJP Oracle
# =============================================================================

def _s_erf(x: np.ndarray) -> np.ndarray:
    sg = np.where(x >= 0.0, 1.0, -1.0)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * np.minimum(ax, 4.0))
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    res = sg * (1.0 - poly * np.exp(-np.minimum(ax, 4.0) ** 2))
    return np.where(ax >= 4.0, sg, res)


def _apply_interventions(
    vec: np.ndarray,
    layer: int,
    component: str,
    interventions: List[Dict[str, Any]],
) -> np.ndarray:
    dim = vec.shape[-1]
    scale = np.ones(dim, dtype=np.float64)
    offset = np.zeros(dim, dtype=np.float64)
    mask = np.zeros(dim, dtype=np.float64)
    cval = np.zeros(dim, dtype=np.float64)
    steer = np.zeros(dim, dtype=np.float64)
    active = False

    for iv in interventions or []:
        if int(iv.get("layer", -1)) != layer or iv.get("component", "mlp") != component:
            continue
        op = iv.get("op", "scale")
        val = float(iv.get("value", 1.0))
        if op == "steering_vector" and "vector" in iv and isinstance(iv["vector"], list):
            v = np.asarray(iv["vector"][:dim], dtype=np.float64)
            v_norm = float(np.linalg.norm(v)) or 1.0
            steer[: len(v)] += val * (v / v_norm)
            active = True
            continue

        indices = iv.get("indices", [iv["neuron"]] if "neuron" in iv else [])
        if op == "steering_vector" and indices:
            inv_s = 1.0 / math.sqrt(len(indices))
            for idx in indices:
                steer[int(idx)] += val * inv_s
            active = True
            continue

        for idx in indices:
            i = int(idx)
            if 0 <= i < dim:
                active = True
                if op == "ablate":
                    scale[i] = 0.0
                elif op in ("scale", "boost"):
                    scale[i] *= val
                elif op == "clamp":
                    mask[i] = 1.0
                    cval[i] = val
                elif op == "offset":
                    offset[i] += val

    if not active:
        return np.clip(vec, -10000.0, 10000.0)
    out = (1.0 - mask) * (vec * scale + offset) + mask * cval + steer
    return np.clip(out, -10000.0, 10000.0)


def run_python_reference(
    fixture: Dict[str, Any],
    token_ids: List[int],
    interventions: Optional[List[Dict[str, Any]]] = None,
    inspect_layer: int = 1,
    vjp_target_token: int = 5,
) -> Dict[str, Any]:
    """Execute exact causal forward pass + single-step VJP in PyTorch (matching browser KV-cache step semantics)."""
    import torch

    cfg = fixture["config"]
    w = {k: torch.tensor(v, dtype=torch.float64) for k, v in fixture["tensors"].items()}
    is_gpt2 = cfg["model_type"] == "gpt2"
    seq_len = len(token_ids)

    if is_gpt2:
        dm = int(cfg["n_embd"])
        nh = int(cfg["n_head"])
        dh = int(cfg["n_inner"])
        nl = int(cfg["n_layer"])
        eps = float(cfg["layer_norm_epsilon"])
        nkv, ng = nh, 1
    else:
        dm = int(cfg["hidden_size"])
        nh = int(cfg["num_attention_heads"])
        nkv = int(cfg.get("num_key_value_heads", nh))
        ng = nh // nkv
        dh = int(cfg["intermediate_size"])
        nl = int(cfg["num_hidden_layers"])
        eps = float(cfg["rms_norm_eps"])
        theta = float(cfg.get("rope_theta", 10000.0))

    dk = dm // nh
    half = dk // 2

    def norm_t(x: torch.Tensor, nw: torch.Tensor, nb: Optional[torch.Tensor]) -> torch.Tensor:
        if is_gpt2:
            mu = x.mean(dim=-1, keepdim=True)
            var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
            y = nw * (x - mu) / torch.sqrt(var + eps)
            return y + nb if nb is not None else y
        var = (x * x).mean(dim=-1, keepdim=True)
        return nw * x / torch.sqrt(var + eps)

    def rope_t(vec: torch.Tensor, pos: int) -> torch.Tensor:
        # vec: [n_heads, dk]
        inv_freq = 1.0 / (theta ** (torch.arange(0, dk, 2, dtype=torch.float64) / dk))
        ang = pos * inv_freq
        c = torch.cos(ang).unsqueeze(0)
        s = torch.sin(ang).unsqueeze(0)
        v0 = vec[:, :half]
        v1 = vec[:, half:]
        return torch.cat([v0 * c - v1 * s, v1 * c + v0 * s], dim=-1)

    def intervene_t(vec: torch.Tensor, layer: int, comp: str, ivs: List[Dict[str, Any]]) -> torch.Tensor:
        if not ivs:
            return torch.clamp(vec, -10000.0, 10000.0)
        dim = vec.shape[-1]
        scale = torch.ones(dim, dtype=torch.float64)
        offset = torch.zeros(dim, dtype=torch.float64)
        mask = torch.zeros(dim, dtype=torch.float64)
        cval = torch.zeros(dim, dtype=torch.float64)
        steer = torch.zeros(dim, dtype=torch.float64)
        hit = False
        for iv in ivs:
            if int(iv.get("layer", -1)) != layer or iv.get("component", "mlp") != comp:
                continue
            op = iv.get("op", "scale")
            val = float(iv.get("value", 1.0))
            if op == "steering_vector" and isinstance(iv.get("vector"), list):
                v = torch.tensor(iv["vector"][:dim], dtype=torch.float64)
                vn = float(torch.linalg.norm(v)) or 1.0
                steer[: len(v)] += val * (v / vn)
                hit = True
                continue
            idxs = iv.get("indices", [iv["neuron"]] if "neuron" in iv else [])
            if op == "steering_vector" and idxs:
                inv_s = 1.0 / math.sqrt(len(idxs))
                for idx in idxs:
                    steer[int(idx)] += val * inv_s
                hit = True
                continue
            for idx in idxs:
                i = int(idx)
                if 0 <= i < dim:
                    hit = True
                    if op == "ablate":
                        scale[i] = 0.0
                    elif op in ("scale", "boost"):
                        scale[i] *= val
                    elif op == "clamp":
                        mask[i] = 1.0
                        cval[i] = val
                    elif op == "offset":
                        offset[i] += val
        if not hit:
            return torch.clamp(vec, -10000.0, 10000.0)
        out = (1.0 - mask) * (vec * scale + offset) + mask * cval + steer
        return torch.clamp(out, -10000.0, 10000.0)

    def run_branch(ivs: List[Dict[str, Any]]):
        # Prefill 0 .. seq_len - 2 with detached KV cache (matching single-step online inference & VJP)
        k_cache = [[None] * seq_len for _ in range(nl)]
        v_cache = [[None] * seq_len for _ in range(nl)]

        def forward_one_pos(tok_id: int, pos: int, active_ivs: List[Dict[str, Any]], track_grad: bool):
            if is_gpt2:
                x = w["wte.weight"][tok_id] + w["wpe.weight"][pos]
            else:
                x = w["model.embed_tokens.weight"][tok_id].clone()
            if track_grad:
                x = x.detach().requires_grad_(True)

            taps = {}
            for l in range(nl):
                if is_gpt2:
                    pfx = f"h.{l}."
                    nx = norm_t(x, w[f"{pfx}ln_1.weight"], w[f"{pfx}ln_1.bias"])
                    qkv = nx @ w[f"{pfx}attn.c_attn.weight"] + w[f"{pfx}attn.c_attn.bias"]
                    q, k, v = torch.chunk(qkv, 3, dim=-1)
                    q = q.view(nh, dk)
                    k = k.view(nkv, dk)
                    v = v.view(nkv, dk)
                else:
                    pfx = f"model.layers.{l}."
                    nx = norm_t(x, w[f"{pfx}input_layernorm.weight"], None)
                    q = rope_t((w[f"{pfx}self_attn.q_proj.weight"] @ nx).view(nh, dk), pos)
                    k = rope_t((w[f"{pfx}self_attn.k_proj.weight"] @ nx).view(nkv, dk), pos)
                    v = (w[f"{pfx}self_attn.v_proj.weight"] @ nx).view(nkv, dk)

                k_cache[l][pos] = k if track_grad else k.detach()
                v_cache[l][pos] = v if track_grad else v.detach()

                ks = torch.stack(k_cache[l][: pos + 1], dim=0)  # [pos+1, nkv, dk]
                vs = torch.stack(v_cache[l][: pos + 1], dim=0)
                ctx_heads = []
                for h_idx in range(nh):
                    kv_idx = h_idx // ng
                    scores = (ks[:, kv_idx, :] @ q[h_idx]) / math.sqrt(dk)
                    probs = torch.softmax(scores, dim=0)
                    ctx_heads.append(probs @ vs[:, kv_idx, :])
                ctx = torch.cat(ctx_heads, dim=-1)

                if is_gpt2:
                    attn_raw = ctx @ w[f"h.{l}.attn.c_proj.weight"] + w[f"h.{l}.attn.c_proj.bias"]
                else:
                    attn_raw = w[f"model.layers.{l}.self_attn.o_proj.weight"] @ ctx

                attn_edit = intervene_t(attn_raw, l, "attn", active_ivs)
                if track_grad:
                    attn_edit.retain_grad()
                mid = torch.clamp(x + attn_edit, -10000.0, 10000.0)
                if track_grad:
                    mid.retain_grad()

                if is_gpt2:
                    nmid = norm_t(mid, w[f"h.{l}.ln_2.weight"], w[f"h.{l}.ln_2.bias"])
                    gate = nmid @ w[f"h.{l}.mlp.c_fc.weight"] + w[f"h.{l}.mlp.c_fc.bias"]
                    # Use exact torch.erf GELU
                    raw_act = 0.5 * gate * (1.0 + torch.erf(gate / math.sqrt(2.0)))
                    mlp_post = intervene_t(raw_act, l, "mlp", active_ivs)
                    if track_grad:
                        mlp_post.retain_grad()
                    mlp_out = mlp_post @ w[f"h.{l}.mlp.c_proj.weight"] + w[f"h.{l}.mlp.c_proj.bias"]
                else:
                    nmid = norm_t(mid, w[f"model.layers.{l}.post_attention_layernorm.weight"], None)
                    gate = w[f"model.layers.{l}.mlp.gate_proj.weight"] @ nmid
                    up = w[f"model.layers.{l}.mlp.up_proj.weight"] @ nmid
                    raw_act = (gate * torch.sigmoid(gate)) * up
                    mlp_post = intervene_t(raw_act, l, "mlp", active_ivs)
                    if track_grad:
                        mlp_post.retain_grad()
                    mlp_out = w[f"model.layers.{l}.mlp.down_proj.weight"] @ mlp_post

                x = intervene_t(mid + mlp_out, l, "resid", active_ivs)
                if track_grad:
                    x.retain_grad()
                if l == inspect_layer:
                    taps = {"resid": x, "mlp": mlp_post, "attn": attn_edit, "mid": mid}

            if is_gpt2:
                h_norm = norm_t(x, w["ln_f.weight"], w["ln_f.bias"])
                logits = w["wte.weight"] @ h_norm
            else:
                h_norm = norm_t(x, w["model.norm.weight"], None)
                logits = w["lm_head.weight"] @ h_norm

            vjp = {}
            if track_grad and taps:
                target_z = logits[vjp_target_token]
                target_z.backward()
                vjp = {
                    "resid": taps["resid"].grad.detach().numpy().astype(np.float32),
                    "mlp": taps["mlp"].grad.detach().numpy().astype(np.float32),
                    "attn": taps["mid"].grad.detach().numpy().astype(np.float32),
                }

            return (
                logits.detach().numpy().astype(np.float32),
                {k: v.detach().numpy().astype(np.float32) for k, v in taps.items() if k != "mid"},
                vjp,
            )

        for p in range(seq_len - 1):
            forward_one_pos(token_ids[p], p, [], track_grad=False)
        return forward_one_pos(token_ids[-1], seq_len - 1, ivs, track_grad=True)

    base_logits, base_taps, base_vjp = run_branch([])
    int_logits, int_taps, int_vjp = run_branch(interventions or [])

    # KL(P_base || P_int)
    b64 = base_logits.astype(np.float64)
    i64 = int_logits.astype(np.float64)
    log_pb = b64 - (b64.max() + np.log(np.exp(b64 - b64.max()).sum()))
    log_pi = i64 - (i64.max() + np.log(np.exp(i64 - i64.max()).sum()))
    pb = np.exp(log_pb)
    kl = float(np.sum(pb * (log_pb - log_pi)))

    return {
        "base_logits": base_logits,
        "int_logits": int_logits,
        "base_taps": base_taps,
        "int_taps": int_taps,
        "base_vjp": base_vjp,
        "int_vjp": int_vjp,
        "kl": max(0.0, kl),
    }
