"""Standalone Qwen Model Merge, Decontamination, Activation-Weighted (imatrix) Release & Eval.

Enforces clean benchmark hygiene for releasing fine-tuned & compressed Qwen
models (Qwen2.5-1.5B on Node A, Qwen4-35B-A3B on Node B DGX Spark):

  1. Decontamination Gate (``check_decontamination``):
     Verifies zero exact-hash or n-gram leakage between training corpora and
     held-out / public evaluation benchmarks before merging or publishing.
  2. Standalone LoRA Merge (``merge_lora_adapter``):
     Folds trained LoRA weights (``W_merged = W_base + (alpha/r) * B @ A``)
     directly into base weights so the released model runs with ZERO external
     harness or solver dependency on standard standalone leaderboards.
  3. Live Activation Importance Matrix (``collect_activation_imatrix``):
     Captures per-input-channel activation RMS ``sqrt(E[x_j^2])`` across a
     calibration batch for every linear layer (identical math to AWQ /
     ``llama.cpp --imatrix``), boosting compressed-model output fidelity at
     zero extra weight bits.
  4. Honest Dual-Track Model Card (``build_release_model_card``):
     Explicitly separates **Standalone (Weights-Only, Zero Tools)** metrics
     from **Tool-Augmented (HELIX Harness)** metrics so public releases are
     100% reproducible, transparent, and never misreport tool scores as naked
     model scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

RELEASE_SCHEMA = "helix-model-release-v1"
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _ngrams(text: str, n: int = 8) -> set[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def check_decontamination(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    ngram_size: int = 8,
) -> dict[str, Any]:
    """Fail-closed contamination check between train and held-out eval texts."""
    train_hashes = {hashlib.sha256(t.strip().encode("utf-8")).hexdigest() for t in train_texts if t.strip()}
    train_ngrams: set[str] = set()
    for t in train_texts:
        train_ngrams |= _ngrams(t, n=ngram_size)

    exact_hits = 0
    ngram_hits = 0
    flagged_indices: list[int] = []
    for idx, text in enumerate(eval_texts):
        clean = text.strip()
        if not clean:
            continue
        h = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if h in train_hashes:
            exact_hits += 1
            flagged_indices.append(idx)
            continue
        eg = _ngrams(clean, n=ngram_size)
        if eg and (eg & train_ngrams):
            ngram_hits += 1
            flagged_indices.append(idx)

    return {
        "clean": exact_hits == 0 and ngram_hits == 0,
        "train_count": len(train_texts),
        "eval_count": len(eval_texts),
        "ngram_size": int(ngram_size),
        "exact_hits": exact_hits,
        "ngram_hits": ngram_hits,
        "flagged_indices": flagged_indices[:25],
    }


def merge_lora_weights_numpy(
    base_weights: dict[str, np.ndarray],
    lora_tensors: dict[str, np.ndarray],
    *,
    alpha: float = 16.0,
    rank: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Merge LoRA (lora_A, lora_B) deltas into base linear weights in float32.

    Supports key naming ``<prefix>.lora_A`` / ``<prefix>.lora_B`` matching
    ``<prefix>.weight`` or ``model.<prefix>.weight``.
    """
    scaling = float(alpha) / float(max(1, rank))
    prefixes = sorted({
        k[: -len(".lora_A")]
        for k in lora_tensors
        if k.endswith(".lora_A") and f"{k[: -len('.lora_A')]}.lora_B" in lora_tensors
    })
    merged = {k: v.copy() for k, v in base_weights.items()}
    applied: list[str] = []
    max_delta_rel = 0.0

    for pref in prefixes:
        target_key = None
        for cand in (f"{pref}.weight", f"model.{pref}.weight"):
            if cand in merged:
                target_key = cand
                break
        if target_key is None:
            continue
        a = np.asarray(lora_tensors[f"{pref}.lora_A"], dtype=np.float32)
        b = np.asarray(lora_tensors[f"{pref}.lora_B"], dtype=np.float32)
        delta = (b @ a) * scaling
        w_orig = merged[target_key].astype(np.float32)
        if delta.shape != w_orig.shape:
            raise ValueError(f"LoRA delta shape {delta.shape} != base weight shape {w_orig.shape} for {target_key}")
        w_norm = float(np.linalg.norm(w_orig))
        d_norm = float(np.linalg.norm(delta))
        if w_norm > 0:
            max_delta_rel = max(max_delta_rel, d_norm / w_norm)
        merged[target_key] = (w_orig + delta).astype(merged[target_key].dtype)
        applied.append(target_key)

    return merged, {
        "scaling": scaling,
        "merged_layers": len(applied),
        "max_relative_delta": round(max_delta_rel, 6),
        "applied_keys": applied,
    }


def collect_activation_imatrix(
    model: Any,
    input_id_batches: list[Any],
) -> dict[str, np.ndarray]:
    """Capture per-input-channel activation RMS sqrt(E[x_j^2]) for every nn.Linear layer.

    Uses forward pre-hooks in no_grad mode; identical mathematical weighting to
    AWQ / llama.cpp ``--imatrix`` calibration.
    """
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415

    sq_sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_mod, inputs):
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x2d = x.detach().float().reshape(-1, x.shape[-1])
            s = torch.sum(x2d * x2d, dim=0)
            if layer_name not in sq_sums:
                sq_sums[layer_name] = s
                counts[layer_name] = int(x2d.shape[0])
            else:
                sq_sums[layer_name] += s
                counts[layer_name] += int(x2d.shape[0])
        return _hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_pre_hook(_make_hook(name)))

    model.eval()
    try:
        with torch.no_grad():
            for batch in input_id_batches:
                if isinstance(batch, dict):
                    model(**batch)
                else:
                    model(input_ids=batch)
    finally:
        for h in hooks:
            h.remove()

    imatrix: dict[str, np.ndarray] = {}
    for name, s in sq_sums.items():
        rms = torch.sqrt((s / max(1, counts[name])).clamp_min(1e-12))
        imatrix[f"{name}.weight"] = rms.cpu().numpy().astype(np.float32)
    return imatrix


def apply_quantized_weights_inplace(
    model: Any,
    *,
    profile: str = "int4_group",
    group_size: int = 64,
    imatrix: dict[str, np.ndarray] | None = None,
    awq_alpha: float = 0.5,
    min_numel: int = 16_384,
    skip_lm_head: bool = True,
) -> dict[str, Any]:
    """Simulate/apply exact compressed-weight roundtrip in-place to measure true standalone perplexity.

    Every quantized nn.Linear weight is compressed via ``neural_compress.compress_tensor``
    (optionally AWQ/imatrix-weighted) and dequantized back to the model's runtime
    dtype, returning exact compressed-byte accounting and output-weighted fidelity.
    """
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    from .neural_compress import compress_tensor, dequantize_tensor  # noqa: PLC0415

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    orig_bytes = 0
    fp32_bytes = 0
    comp_bytes = 0
    layers_q = 0
    cos_sum = 0.0
    act_cos_sum = 0.0
    act_layers = 0
    w_sum = 0.0

    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            w_key = f"{name}.weight"
            w = module.weight
            numel = int(w.numel())
            b_orig = numel * w.element_size()
            b_fp32 = numel * 4
            orig_bytes += b_orig
            fp32_bytes += b_fp32
            if numel < min_numel or (skip_lm_head and name.endswith("lm_head")):
                comp_bytes += b_orig
                continue
            arr = w.detach().float().cpu().numpy()
            act_s = imatrix.get(w_key) if imatrix else None
            res = compress_tensor(
                arr,
                profile=profile,
                group_size=group_size,
                act_scales=act_s,
                awq_alpha=awq_alpha,
                device=dev,
            )
            rec = dequantize_tensor(res["tensors"], res["meta"])
            w.copy_(torch.as_tensor(rec, dtype=w.dtype, device=w.device))
            comp_bytes += res["compressed_bytes"]
            layers_q += 1
            cos_sum += res["metrics"]["cosine"] * numel
            w_sum += numel
            if "act_weighted_cosine" in res["metrics"]:
                act_cos_sum += res["metrics"]["act_weighted_cosine"] * numel
                act_layers += numel

    return {
        "profile": profile,
        "imatrix_enabled": bool(imatrix),
        "awq_alpha": awq_alpha if imatrix else None,
        "layers_quantized": layers_q,
        "orig_linear_bytes": orig_bytes,
        "fp32_linear_bytes": fp32_bytes,
        "compressed_linear_bytes": comp_bytes,
        "vram_reduction_vs_source": round(orig_bytes / max(1, comp_bytes), 3),
        "vram_reduction_vs_fp32": round(fp32_bytes / max(1, comp_bytes), 3),
        "mean_weight_cosine": round(cos_sum / max(1.0, w_sum), 6),
        "mean_act_weighted_cosine": round(act_cos_sum / max(1.0, act_layers), 6) if act_layers else None,
    }


def build_release_model_card(
    *,
    model_name: str,
    base_model: str,
    license_id: str,
    training_summary: dict[str, Any],
    standalone_benchmarks: list[dict[str, Any]],
    decontamination: dict[str, Any],
    qwen4_spark_recipe: dict[str, Any] | None = None,
) -> str:
    """Render an audit-proof HuggingFace-ready MODEL_CARD.md separating standalone vs harness evals."""
    lines = [
        f"# {model_name}",
        "",
        f"- **Base Model**: `{base_model}`",
        f"- **License**: `{license_id}` (inherits base model license & attribution)",
        f"- **Release Schema**: `{RELEASE_SCHEMA}`",
        f"- **Generated**: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        "",
        "## Benchmark Integrity & Harness Policy",
        "",
        "1. **Standalone (Weights-Only) Track**: All scores in the table below are measured on the **merged, standalone weights with ZERO external tools, calculators, or solver harnesses**. This track is directly comparable to stock base models on standard leaderboards (MMLU-Pro, GSM8K, MATH-500, AIME, GPQA, HumanEval, LiveCodeBench, IFEval).",
        "2. **Training-Time RLVR Oracle**: External exact verifiers (`p * q == N`, ECPP primality, compiler/test suites) are used **strictly during training** to compute ungameable rewards and filter synthetic traces — never during standalone evaluation.",
        "3. **Tool-Augmented Agent Track (Reported Separately)**: Any evaluation using the HELIX agent harness (`frontier_engines.py`, bash/code execution) is labeled explicitly as a **Tool-Augmented System** (comparable on agentic benchmarks such as SWE-bench, Terminal-Bench, GAIA, and TIR-MATH).",
        "",
        "## Decontamination Check",
        "",
        f"- **Clean**: `{decontamination.get('clean')}`",
        f"- **Train / Eval Checked**: `{decontamination.get('train_count')}` train vs `{decontamination.get('eval_count')}` eval (`{decontamination.get('ngram_size')}`-gram + SHA-256 exact)",
        f"- **Exact / N-gram Hits**: `{decontamination.get('exact_hits')}` / `{decontamination.get('ngram_hits')}`",
        "",
        "## Standalone Evaluation Results (Zero External Tools)",
        "",
        "| Variant | Linear Weight VRAM | Compression vs FP32 | Val Loss | Val Perplexity | Frozen Eval Loss | Frozen PPL | Valid JSON Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in standalone_benchmarks:
        lines.append(
            f"| {row['variant']} | {row['vram_mb']:.1f} MB | {row['ratio_vs_fp32']:.2f}× | "
            f"{row['val_loss']:.4f} | {row['val_ppl']:.2f} | "
            f"{row['frozen_loss']:.4f} | {row['frozen_ppl']:.2f} | "
            f"{row.get('json_valid_rate', 0.0)*100:.1f}% |"
        )
    lines.extend([
        "",
        "## Training Provenance",
        "",
        "```json",
        json.dumps(training_summary, indent=2, sort_keys=True),
        "```",
    ])
    if qwen4_spark_recipe:
        lines.extend([
            "",
            "## Qwen 4 (35B-A3B) Release & Quantization Recipe (DGX Spark Node B)",
            "",
            "```json",
            json.dumps(qwen4_spark_recipe, indent=2, sort_keys=True),
            "```",
        ])
    return "\n".join(lines) + "\n"
