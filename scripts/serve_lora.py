"""Serve a LoRA-adapted model as an OpenAI-compatible /v1/chat/completions endpoint.
Uses transformers + peft; no vLLM dependency. Designed for single-GPU eval."""
import argparse
import json
import time
import threading

import torch
from flask import Flask, request, jsonify
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, BitsAndBytesConfig

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="out/lora")
ap.add_argument("--load-4bit", action="store_true")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--max-new-tokens", type=int, default=768)
a = ap.parse_args()

print(f"Loading adapter from {a.adapter}...")
kw = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
if a.load_4bit:
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoPeftModelForCausalLM.from_pretrained(a.adapter, **kw)
model.eval()
tok = AutoTokenizer.from_pretrained(a.adapter)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print("Model loaded.")

_lock = threading.Lock()
app = Flask(__name__)


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    body = request.json
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", a.max_new_tokens)
    temperature = body.get("temperature", 0.0)

    input_ids = tok.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
    input_ids = input_ids.to(model.device)
    prompt_len = input_ids.shape[1]

    gen_kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        gen_kw["temperature"] = temperature

    with _lock, torch.no_grad():
        out = model.generate(input_ids, **gen_kw)
    new_ids = out[0][prompt_len:]
    text = tok.decode(new_ids, skip_special_tokens=True)

    return jsonify({
        "id": f"lora-{int(time.time())}",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                      "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(new_ids),
                  "total_tokens": prompt_len + len(new_ids)}
    })


@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify({"data": [{"id": "lora-student", "object": "model"}]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=a.port, threaded=True)
