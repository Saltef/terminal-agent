"""Step 4 (GPU): LoRA fine-tune the student on kept teacher trajectories.

Loss is applied only to assistant turns (the actions), not to system/user/observation text.
Defaults fit a 7-8B model on one 24GB GPU with --load-4bit.

  python scripts/04_train_lora.py --model CohereLabs/c4ai-command-r7b-12-2024 --load-4bit
"""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="CohereLabs/c4ai-command-r7b-12-2024")
ap.add_argument("--data", default="data/sft/sft.jsonl")
ap.add_argument("--out", default="out/lora")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--max-len", type=int, default=4096)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--load-4bit", action="store_true")
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
random.seed(a.seed)
torch.manual_seed(a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def encode(messages):
    """Token ids for the whole conversation, with labels only on assistant tokens.
    Works with any chat template by diffing prefix renderings."""
    ids = tok.apply_chat_template(messages, tokenize=True)
    labels = [-100] * len(ids)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = len(tok.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True))
        end = len(tok.apply_chat_template(messages[: i + 1], tokenize=True))
        labels[start:end] = ids[start:end]
    return ids[: a.max_len], labels[: a.max_len]


rows = [json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()]
examples = []
for r in rows:
    ids, labels = encode(r["messages"])
    if any(l != -100 for l in labels):
        examples.append({"input_ids": ids, "labels": labels})
print(f"{len(examples)} training examples")


def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda x, v: x + [v] * (n - len(x))
    return {"input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch])}


kw = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
if a.load_4bit:
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
if a.load_4bit:
    model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

args = TrainingArguments(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
                         per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                         lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5,
                         save_strategy="no", bf16=True, gradient_checkpointing=True, seed=a.seed,
                         report_to=[], remove_unused_columns=False)
Trainer(model=model, args=args, train_dataset=examples, data_collator=collate).train()
model.save_pretrained(a.out)
tok.save_pretrained(a.out)
print(f"saved adapter to {a.out}")
