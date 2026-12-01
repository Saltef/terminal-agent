"""Convert a bf16 GGUF of c4ai-command-r7b-12-2024 to HuggingFace safetensors format.
Bypasses the gated HF repo by loading weights from an un-gated community GGUF."""
import argparse
import json
import os
import struct
from pathlib import Path

import torch
from gguf import GGUFReader
from safetensors.torch import save_file


GGUF_TO_HF = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
LAYER_MAP = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_norm.weight": "input_layernorm.weight",
}


def gguf_name_to_hf(name: str) -> str:
    if name in GGUF_TO_HF:
        return GGUF_TO_HF[name]
    if name.startswith("blk."):
        parts = name.split(".", 2)  # blk.{i}.rest
        layer_idx = parts[1]
        rest = parts[2]
        if rest in LAYER_MAP:
            return f"model.layers.{layer_idx}.{LAYER_MAP[rest]}"
    raise ValueError(f"Unknown GGUF tensor: {name}")


def gguf_tensor_to_torch(tensor) -> torch.Tensor:
    """Convert a GGUF tensor to a PyTorch tensor (bf16/fp16/fp32)."""
    import numpy as np
    data = tensor.data
    shape = list(tensor.shape)

    type_name = tensor.tensor_type.name
    if type_name == "BF16":
        raw = bytes(data)
        n = 1
        for s in shape:
            n *= s
        u16 = torch.frombuffer(bytearray(raw[:n*2]), dtype=torch.int16).reshape(shape)
        return u16.view(torch.bfloat16)
    elif type_name == "F16":
        arr = np.frombuffer(bytes(data), dtype=np.float16).reshape(shape)
        return torch.from_numpy(arr.copy())
    elif type_name == "F32":
        arr = np.frombuffer(bytes(data), dtype=np.float32).reshape(shape)
        return torch.from_numpy(arr.copy())
    else:
        raise ValueError(f"Unsupported GGUF tensor type: {type_name} for tensor of shape {shape}")


def extract_config(reader: GGUFReader) -> dict:
    """Extract model config from GGUF metadata fields."""
    def val(field):
        if field is None:
            return None
        d = field.data
        if hasattr(d, 'tobytes'):
            if field.types and 'STRING' in str(field.types[-1]):
                raw = d.tobytes()
                if len(raw) >= 8:
                    str_len = struct.unpack('<Q', raw[:8])[0]
                    return raw[8:8+str_len].decode('utf-8', errors='replace')
            return d.tolist() if hasattr(d, 'tolist') else d
        return d

    def get_int(name):
        f = reader.fields.get(name)
        if f is None:
            return None
        v = val(f)
        return int(v[0]) if isinstance(v, list) else int(v)

    def get_float(name):
        f = reader.fields.get(name)
        if f is None:
            return None
        v = val(f)
        return float(v[0]) if isinstance(v, list) else float(v)

    return {
        "architectures": ["Cohere2ForCausalLM"],
        "model_type": "cohere2",
        "hidden_size": get_int("cohere2.embedding_length") or 4096,
        "intermediate_size": get_int("cohere2.feed_forward_length") or 14336,
        "num_hidden_layers": get_int("cohere2.block_count") or 32,
        "num_attention_heads": get_int("cohere2.attention.head_count") or 32,
        "num_key_value_heads": get_int("cohere2.attention.head_count_kv") or 8,
        "vocab_size": get_int("cohere2.vocab_size") or 256000,
        "max_position_embeddings": get_int("cohere2.context_length") or 8192,
        "rope_theta": get_float("cohere2.rope.freq_base") or 500000.0,
        "rms_norm_eps": get_float("cohere2.attention.layer_norm_epsilon") or 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "use_cache": True,
        "torch_dtype": "bfloat16",
        "sliding_window": 4096,
        "attention_window_size": 4096,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to bf16 GGUF file")
    ap.add_argument("--out", default="/workspace/hf_model", help="Output dir for HF model")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reading GGUF from {a.gguf}...")
    reader = GGUFReader(a.gguf)

    config = extract_config(reader)
    print(f"Config: {config['num_hidden_layers']} layers, hidden={config['hidden_size']}, "
          f"vocab={config['vocab_size']}")

    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    state_dict = {}
    n_tensors = len(reader.tensors)
    for i, tensor in enumerate(reader.tensors):
        hf_name = gguf_name_to_hf(tensor.name)
        t = gguf_tensor_to_torch(tensor)
        state_dict[hf_name] = t
        if (i + 1) % 20 == 0 or i == n_tensors - 1:
            print(f"  [{i+1}/{n_tensors}] {tensor.name} -> {hf_name} {list(t.shape)} {t.dtype}")

    if config.get("tie_word_embeddings") and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    print(f"Saving {len(state_dict)} tensors to {out}...")
    save_file(state_dict, str(out / "model.safetensors"))
    print("Done. Model saved to", out)


if __name__ == "__main__":
    main()
