#!/usr/bin/env python3
"""Guarded fine-tune pipeline: real only when the heavy dependencies
exist, honest otherwise.

Reads the verified dataset written by qwen_learning/export_dataset.py
(state-live/dataset.jsonl), splits it train/val, and - when
transformers + peft + torch are importable - runs a REAL measured LoRA
fine-tune with a tiny config into ./finetune-out/. When any dependency
is absent it prints an honest blocklist and exits 0: this machine never
pretends a model was trained.
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

REQUIRED = ("torch", "transformers", "peft")
DATASET = Path(os.environ.get("FINETUNE_DATASET", "state-live/dataset.jsonl"))
BASE_MODEL = os.environ.get("FINETUNE_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DTYPE = os.environ.get("FINETUNE_DTYPE", "float32")
GRAD_CHECKPOINT = os.environ.get("FINETUNE_GRAD_CHECKPOINT") == "1"
MAX_STEPS = int(os.environ.get("FINETUNE_MAX_STEPS", "20"))


def _self_tuned():
    """When HELIX_SELF_TUNE=on and a state dir is set, the finetune knobs
    come from the learned per-scenario values; otherwise the defaults."""
    if os.environ.get("FINETUNE_SELF_TUNE") != "on":
        return TINY_CONFIG["max_steps"], TINY_CONFIG["learning_rate"]
    try:
        from qwen_learning.self_tune import SelfTune
        state = os.environ.get("FINETUNE_SELF_TUNE_STATE")
        if not state:
            return TINY_CONFIG["max_steps"], TINY_CONFIG["learning_rate"]
        tune = SelfTune(state)
        return (int(tune.current("finetune.max_steps", "finetune")),
                float(tune.current("finetune.learning_rate", "finetune")))
    except (OSError, ValueError, ImportError):
        return TINY_CONFIG["max_steps"], TINY_CONFIG["learning_rate"]
OUT_DIR = Path("finetune-out")
LORA_CONFIG = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"]}
TINY_CONFIG = {"num_train_epochs": 1, "per_device_train_batch_size": 1,
               "learning_rate": 2e-4, "max_steps": 20,
               "logging_steps": 5, "save_steps": 20,
               "output_dir": str(OUT_DIR)}


def _load_records() -> list[dict]:
    if not DATASET.is_file():
        return []
    records = []
    for line in DATASET.read_text(encoding="utf-8").strip().splitlines():
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict) and payload.get("target"):
            records.append(payload)
    return records


def _training_text(record: dict) -> str:
    return ("Task: " + record.get("task", "") +
            "\nInput: " + json.dumps(record.get("input", {}), sort_keys=True) +
            "\nVerified target: " + json.dumps(record["target"], sort_keys=True))


def main() -> int:
    missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if missing:
        print("fine-tune pipeline: blocked honestly", flush=True)
        print("  missing dependencies: " + ", ".join(missing), flush=True)
        print("  no model was trained; nothing was fabricated.", flush=True)
        print("  See docs/FINETUNE_PLAN.md for the Spark-side plan.", flush=True)
        return 0
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model
    records = _load_records()
    if len(records) < 4:
        print("fine-tune pipeline: blocked honestly - too few verified records "
              f"({len(records)}); run export-dataset first.", flush=True)
        return 0
    random.Random(20261205).shuffle(records)
    split = max(1, len(records) // 5)
    val_records, train_records = records[:split], records[split:]
    base_model = BASE_MODEL
    dtype = getattr(torch, DTYPE, None)
    print(f"fine-tune pipeline: real LoRA run on {len(train_records)} train / "
          f"{len(val_records)} val verified records, base {base_model}, "
          f"dtype {DTYPE}, grad_checkpoint {GRAD_CHECKPOINT}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True,
                                                 torch_dtype=dtype)
    lora = LoraConfig(task_type="CAUSAL_LM", r=LORA_CONFIG["r"],
                      lora_alpha=LORA_CONFIG["lora_alpha"],
                      lora_dropout=LORA_CONFIG["lora_dropout"],
                      target_modules=LORA_CONFIG["target_modules"])
    model = get_peft_model(model, lora)
    train_texts = [_training_text(record) for record in train_records]
    val_texts = [_training_text(record) for record in val_records]

    def tokenize(texts):
        # The custom Qwen4 tokenizer's batch path is hostile to the
        # Trainer (tiktoken-backed). Encode per text and pad by hand.
        pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0
        encoded = []
        for text in texts:
            try:
                ids = tokenizer.encode(text, add_special_tokens=True)
            except TypeError:
                ids = tokenizer.encode(text)
            if hasattr(ids, "ids"):
                ids = ids.ids
            ids = [int(i) for i in (ids or [])][:256]
            encoded.append(ids)
        width = min(256, max((len(ids) for ids in encoded), default=1))
        input_ids = []
        for ids in encoded:
            input_ids.append((ids + [pad_id] * width)[:width])
        return {"input_ids": input_ids,
                "attention_mask": [[1 if t != pad_id else 0 for t in row] for row in input_ids],
                "labels": [row[:] for row in input_ids]}

    train_set = tokenize(train_texts)
    val_set = tokenize(val_texts)
    try:
        from datasets import Dataset
        train_set = Dataset.from_dict(train_set)
        val_set = Dataset.from_dict(val_set)
    except ImportError:
        pass  # plain dicts work on older Trainer versions
    if GRAD_CHECKPOINT:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    tuned_steps, tuned_lr = _self_tuned()
    config = dict(TINY_CONFIG, max_steps=tuned_steps, learning_rate=tuned_lr)
    args = TrainingArguments(**config)
    trainer = Trainer(model=model, args=args, train_dataset=train_set,
                      eval_dataset=val_set)
    trainer.train()
    metrics = trainer.evaluate()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    summary = {"base_model": base_model, "train_records": len(train_records),
               "val_records": len(val_records), "eval_loss": metrics.get("eval_loss"),
               "config": TINY_CONFIG, "output_dir": str(OUT_DIR)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")
    print("fine-tune pipeline: done - " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
