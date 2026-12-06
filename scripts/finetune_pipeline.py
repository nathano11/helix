#!/usr/bin/env python3
"""Guarded fine-tune pipeline: real only when the heavy dependencies
exist, honest otherwise.

Reads the verified dataset written by qwen_learning/export_dataset.py
(state-live/dataset.jsonl), splits it train/val, and - when
transformers + peft + torch are importable - runs a REAL measured LoRA
fine-tune with a tiny config into ./finetune-out/. When any dependency
is absent it prints an honest blocklist and exits 0: this machine never
pretends a model was trained.

2026-12-06 loader fix: transformers 5.26 fuses the Qwen4 PLE n-gram
embedding (128 checkpoint shards, 38.15 GiB BF16) on the CPU through a
force_cpu WeightConverter, which peaks at ~76 GiB of host memory and
OOM-kills the 121.7 GiB unified-memory Spark. scripts/ngram_loader.py
patches only that conversion so the fused tensor is allocated once on the
target device and each shard is copied into its row slice in place
(~320 MiB of transient memory). Everything else goes through stock
transformers.

2026-12-06 (second loader fix, the host-anon shadow): it was NOT retained CPU
parameter copies. transformers reads the checkpoint through safetensors with
backend="mmap", and on this kernel the H2D copy of a mmap-backed shard makes the
file pages resident as ANONYMOUS host memory that is never released (measured with
smaps_rollup: 6 distinct 320 MiB shards -> proc Anonymous +1.8 GiB, nothing freed
after dropping every tensor; the same shards read with backend="pread" return to
baseline after each copy). install() now forces the pread backend on transformers'
safetensors reader and streams the fused n-gram embedding straight from the
checkpoint, so the whole model loads without the ~105.8 GiB shadow.

FINETUNE_PHASE=load  -> load, verify the fused embedding, print memory, stop
FINETUNE_PHASE=step  -> load + one real forward/backward/optimizer step (loss printed)
FINETUNE_PHASE=full  -> load + Trainer run (20 steps) + eval + finetune-out/summary.json
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

REQUIRED = ("torch", "transformers", "peft")
DATASET = Path(os.environ.get("FINETUNE_DATASET", "state-live/dataset.jsonl"))
BASE_MODEL = os.environ.get("FINETUNE_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DTYPE = os.environ.get("FINETUNE_DTYPE", "float32")
GRAD_CHECKPOINT = os.environ.get("FINETUNE_GRAD_CHECKPOINT") == "1"
MAX_STEPS = int(os.environ.get("FINETUNE_MAX_STEPS", "20"))
PHASE = os.environ.get("FINETUNE_PHASE", "full").strip().lower()
NGRAM_MODE = os.environ.get("FINETUNE_NGRAM_MODE", "auto").strip().lower()
MIN_AVAIL_GIB = float(os.environ.get("FINETUNE_MIN_AVAIL_GIB", "100"))


def _self_tuned():
    """The step count comes from FINETUNE_MAX_STEPS unless the self-tuned
    consumer is explicitly enabled (HELIX_SELF_TUNE=on + a state dir). The
    runner exports FINETUNE_MAX_STEPS for the operator; before this fix the
    env was silently ignored and every run used 20 steps."""
    steps = MAX_STEPS
    lr = TINY_CONFIG["learning_rate"]
    if os.environ.get("FINETUNE_SELF_TUNE") != "on":
        return steps, lr
    try:
        from qwen_learning.self_tune import SelfTune
        state = os.environ.get("FINETUNE_SELF_TUNE_STATE")
        if not state:
            return steps, lr
        tune = SelfTune(state)
        return (int(tune.current("finetune.max_steps", "finetune")),
                float(tune.current("finetune.learning_rate", "finetune")))
    except (OSError, ValueError, ImportError):
        return steps, lr


OUT_DIR = Path(os.environ.get("FINETUNE_OUT_DIR", "finetune-out"))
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


def _training_text(record: dict, tokenizer=None) -> str:
    """Render one supervised example.

    Records carrying an explicit chat "messages" list are rendered through the
    base model's own chat template (when a tokenizer is available) so the
    adapter is trained on the same format inference uses; otherwise fall back
    to the documented Task/Input/Verified-target text. Never guesses: the
    caller's record is used verbatim.
    """
    messages = record.get("messages")
    if tokenizer is not None and isinstance(messages, list) and messages:
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except (TypeError, ValueError, RuntimeError, AttributeError):
            pass
    return ("Task: " + record.get("task", "") +
            "\nInput: " + json.dumps(record.get("input", {}), sort_keys=True) +
            "\nVerified target: " + json.dumps(record["target"], sort_keys=True))


def _meminfo() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if rest.strip():
                info[key] = int(rest.split()[0])
    except (OSError, ValueError):
        return info
    return info


def _peak_rss_gib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1048576.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def _mem_report(tag: str) -> str:
    import torch
    info = _meminfo()
    parts = [
        f"host_avail={info.get('MemAvailable', 0) / 1048576.0:.1f}GiB",
        f"host_free={info.get('MemFree', 0) / 1048576.0:.1f}GiB",
        f"swap_used={(info.get('SwapTotal', 0) - info.get('SwapFree', 0)) / 1048576.0:.2f}GiB",
    ]
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        parts.append(f"cuda0_free={free / 2**30:.1f}GiB")
        parts.append(f"cuda0_total={total / 2**30:.1f}GiB")
        parts.append(f"torch_alloc={torch.cuda.memory_allocated() / 2**30:.1f}GiB")
    peak = _peak_rss_gib()
    if peak is not None:
        parts.append(f"proc_peak_rss={peak:.1f}GiB")
    line = "[mem " + tag + "] " + " ".join(parts)
    print(line, flush=True)
    return line


def _tokenize(tokenizer, texts):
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


def _device_of(model, fallback):
    import torch
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device(fallback or ("cuda:0" if torch.cuda.is_available() else "cpu"))


def _one_step(model, train_set, lr, device):
    """One measured forward + backward + optimizer step on one dataset record."""
    import torch
    dev = _device_of(model, device)
    batch = {
        key: torch.tensor(train_set[key][:1], dtype=torch.long, device=dev)
        for key in ("input_ids", "attention_mask", "labels")
    }
    print(f"fine-tune pipeline: one measured step, input_ids={tuple(batch['input_ids'].shape)} "
          f"device={dev}", flush=True)
    model.train()
    output = model(**batch)
    loss = output.loss
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError(f"one-step loss is not finite: {loss!r}")
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    value = float(loss.detach().cpu())
    print(f"STEP_LOSS {value:.6f} grad_norm {float(grad_norm):.6f} "
          f"trainable_tensors {len(trainable)}", flush=True)
    return value


def _manual_train(model, train_set, steps, lr, device):
    """Fallback measured loop, used only when the Trainer path cannot run."""
    import torch
    dev = _device_of(model, device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    history = []
    total = len(train_set["input_ids"])
    for step in range(1, steps + 1):
        index = (step - 1) % total
        batch = {
            key: torch.tensor([train_set[key][index]], dtype=torch.long, device=dev)
            for key in ("input_ids", "attention_mask", "labels")
        }
        output = model(**batch)
        loss = output.loss
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        value = float(loss.detach().cpu())
        history.append({"step": step, "loss": value, "grad_norm": grad_norm})
        print(f"STEP {step}/{steps} loss {value:.6f} grad_norm {grad_norm:.4f}", flush=True)
    return history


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
    # The Qwen4 base is ~114 GB of BF16 weights and this box has ~128 GB of
    # unified memory. Loading it to CPU first and letting Trainer copy it to
    # the GPU keeps both copies alive at once and thrashes swap (the
    # 2026-12-06 run sat in D-state for 20+ minutes doing exactly that), so
    # stream the safetensors shards straight onto the GPU instead.
    # FINETUNE_DEVICE_MAP can override the target (or "none"/"cpu" to keep the
    # old CPU-first behaviour on machines without a usable GPU).
    device_map = None
    device = None
    target = os.environ.get("FINETUNE_DEVICE_MAP", "cuda").strip()
    if target and target.lower() not in ("none", "cpu") and torch.cuda.is_available():
        device = target if ":" in target else target + ":0"
        device_map = {"": device}
    print(f"fine-tune pipeline: real LoRA run on {len(train_records)} train / "
          f"{len(val_records)} val verified records, base {base_model}, "
          f"dtype {DTYPE}, grad_checkpoint {GRAD_CHECKPOINT}, "
          f"device_map {device_map or 'cpu'}, phase {PHASE}, "
          f"ngram_mode {NGRAM_MODE}", flush=True)
    loader = None
    ngram_loader = None
    if device is not None and NGRAM_MODE != "off":
        try:
            import ngram_loader as _ngram_loader
            ngram_loader = _ngram_loader
            checkpoint_dir = Path(base_model) if Path(base_model).is_dir() else None
            safetensors_backend = os.environ.get("FINETUNE_SAFETENSORS_BACKEND", "pread")
            loader = _ngram_loader.install(
                device, checkpoint_dir=checkpoint_dir,
                safetensors_backend=safetensors_backend,
            )
        except Exception as exc:  # noqa: BLE001 - a loader patch failure must be loud
            print(f"fine-tune pipeline: WARNING ngram streaming loader not installed: {exc!r}",
                  flush=True)
            if NGRAM_MODE == "on":
                raise
    _mem_report("before-load")
    available_gib = _meminfo().get("MemAvailable", 0) / 1048576.0
    if available_gib < MIN_AVAIL_GIB:
        print(f"fine-tune pipeline: blocked honestly - MemAvailable {available_gib:.1f} GiB "
              f"is below the {MIN_AVAIL_GIB:.1f} GiB guard; refusing to load (it would OOM).",
              flush=True)
        if loader is not None:
            loader.uninstall()
        return 3
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if os.environ.get("FINETUNE_TRACE_LOAD") == "1":
        # Diagnostic: show host anonymous memory vs torch GPU allocation as the
        # loader walks the 975 target parameters. Used to prove the unified-memory
        # accounting (GPU allocations are invisible to /proc/meminfo except as
        # missing MemFree; host copies show up in AnonPages).
        import transformers.core_model_loading as cml

        _trace_counter = {"n": 0}
        _orig_set_param = cml.set_param_for_module
        def _dump_anon_maps(tag):
            try:
                rollup = Path("/proc/self/smaps_rollup").read_text()
            except OSError:
                rollup = ""
            wanted = {}
            for line in rollup.splitlines():
                key, _, rest = line.partition(":")
                if key in ("Rss", "Pss", "Anonymous", "Private_Dirty", "Shared_Clean", "Swap"):
                    wanted[key] = rest.strip()
            print(f"[anon-dump n={tag}] smaps_rollup={wanted}", flush=True)
            rows = []
            try:
                for line in Path("/proc/self/maps").read_text().splitlines():
                    parts = line.split(None, 5)
                    if len(parts) < 5:
                        continue
                    begin, end = parts[0].split("-")
                    size_mib = (int(end, 16) - int(begin, 16)) / 1048576.0
                    if size_mib >= 64:
                        label = parts[5][:70] if len(parts) > 5 else "(anonymous)"
                        rows.append((size_mib, parts[1], label))
            except OSError:
                pass
            rows.sort(reverse=True)
            print(f"[anon-dump n={tag}] top mappings:", flush=True)
            for size_mib, perms, label in rows[:12]:
                print(f"    {size_mib:9.1f} MiB {perms} {label}", flush=True)


        def _traced_set_param(model, target_name, param_value, loading_info, hf_quantizer):
            _trace_counter["n"] += 1
            if _trace_counter["n"] % 10 == 0:
                info = _meminfo()
                gpu_alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                gpu_reserved = torch.cuda.memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
                print(
                    f"[trace] n={_trace_counter['n']} param={target_name[-52:]} "
                    f"shape={tuple(param_value.shape)} "
                    f"anon={info.get('AnonPages', 0) / 1048576.0:.1f}GiB "
                    f"gpu_alloc={gpu_alloc:.1f}GiB gpu_reserved={gpu_reserved:.1f}GiB "
                    f"free={info.get('MemFree', 0) / 1048576.0:.1f}GiB "
                    f"cached={info.get('Cached', 0) / 1048576.0:.1f}GiB "
                    f"slab={info.get('Slab', 0) / 1048576.0:.2f}GiB",
                    flush=True,
                )
            if _trace_counter["n"] in (5, 60, 120):
                _dump_anon_maps(_trace_counter["n"])
            return _orig_set_param(model, target_name, param_value, loading_info, hf_quantizer)

        cml.set_param_for_module = _traced_set_param
    started = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True,
                                                     dtype=dtype,
                                                     device_map=device_map)
    finally:
        if loader is not None:
            loader.uninstall()
    print(f"fine-tune pipeline: model loaded in {time.time() - started:.1f}s", flush=True)
    _mem_report("after-load")
    if ngram_loader is not None and Path(base_model).is_dir():
        ngram_loader.verify_fused(model, Path(base_model))
    if PHASE == "load":
        print("PHASE_LOAD_OK", flush=True)
        return 0
    lora = LoraConfig(task_type="CAUSAL_LM", r=LORA_CONFIG["r"],
                      lora_alpha=LORA_CONFIG["lora_alpha"],
                      lora_dropout=LORA_CONFIG["lora_dropout"],
                      target_modules=LORA_CONFIG["target_modules"])
    model = get_peft_model(model, lora)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"fine-tune pipeline: LoRA adapter attached, "
          f"{trainable_params} trainable parameters", flush=True)
    _mem_report("after-peft")
    train_texts = [_training_text(record, tokenizer) for record in train_records]
    val_texts = [_training_text(record, tokenizer) for record in val_records]
    train_set = _tokenize(tokenizer, train_texts)
    val_set = _tokenize(tokenizer, val_texts)
    tuned_steps, tuned_lr = _self_tuned()
    if PHASE == "step":
        _one_step(model, train_set, tuned_lr, device)
        _mem_report("after-step")
        print("PHASE_STEP_OK", flush=True)
        return 0
    try:
        from datasets import Dataset
        train_dataset = Dataset.from_dict(train_set)
        val_dataset = Dataset.from_dict(val_set)
    except ImportError:
        train_dataset, val_dataset = train_set, val_set
    if GRAD_CHECKPOINT:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    config = dict(TINY_CONFIG, max_steps=tuned_steps, learning_rate=tuned_lr)
    history = None
    eval_loss = None
    try:
        args = TrainingArguments(**config)
        trainer = Trainer(model=model, args=args, train_dataset=train_dataset,
                          eval_dataset=val_dataset)
        train_output = trainer.train()
        print(f"fine-tune pipeline: trainer.train finished: {train_output}", flush=True)
        metrics = trainer.evaluate()
        eval_loss = metrics.get("eval_loss")
        history = list(trainer.state.log_history)
    except Exception as exc:  # noqa: BLE001 - fall back to the measured loop
        print(f"fine-tune pipeline: Trainer path failed ({exc!r}); "
              "falling back to the manual measured loop", flush=True)
        import traceback
        traceback.print_exc()
        history = _manual_train(model, train_set, tuned_steps, tuned_lr, device)
    _mem_report("after-train")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    info = _meminfo()
    dataset_path = Path(DATASET)
    dataset_sha = None
    try:
        dataset_sha = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    except OSError:
        dataset_sha = None
    summary = {"base_model": base_model, "train_records": len(train_records),
               "val_records": len(val_records), "eval_loss": eval_loss,
               "config": config, "output_dir": str(OUT_DIR),
               "phase": PHASE, "ngram_streaming_loader": ngram_loader is not None,
               "trainable_parameters": trainable_params,
               "dataset": {"path": str(dataset_path), "sha256": dataset_sha,
                           "records": len(records), "trainable_records": len(records) - len(val_records)},
               "activation": "not_activated",
               "summary_created_at": round(time.time()),
               "train_history": history,
               "memory": {
                   "host_available_gib": info.get("MemAvailable", 0) / 1048576.0,
                   "peak_process_rss_gib": _peak_rss_gib(),
               }}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")
    print("fine-tune pipeline: done - " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
