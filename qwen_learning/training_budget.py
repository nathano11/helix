"""Conservative memory/throughput budget for 2-node split-brain training.

The live DGX Spark also serves HELIX/Qwen. Before any learner job is scheduled,
this module gives an explicit, assumption-labelled estimate of whether it can
co-reside with the serving profile or needs a paused-LLM window.

It is a planner, not a promise: real allocator overhead, fragmentation, CUDA
contexts, and the tokenizer/teacher add memory. Every estimate carries a
reserve and should be checked against an actual dry run before training.
"""
from __future__ import annotations

import json
from typing import Any

DTYPE_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0,
               "nf4": 0.5, "nvfp4": 0.5}
OPTIMIZER_BYTES_PER_TRAINABLE = {"adamw_fp32": 12.0, "adamw8bit": 6.0, "none": 0.0}
GIB = 1024.0 ** 3


def _bytes_to_gib(value: float) -> float:
    return round(value / GIB, 2)


def estimate_training_memory(
    params_b: float,
    *,
    weight_dtype: str = "bf16",
    optimizer: str = "adamw8bit",
    trainable_fraction: float = 1.0,
    seq_len: int = 2048,
    micro_batch: int = 1,
    hidden: int = 4096,
    layers: int = 32,
    grad_checkpoint: bool = True,
    reserve_gib: float = 2.0,
) -> dict[str, Any]:
    """Estimate learner residency in GiB. All assumptions are returned."""
    if params_b <= 0:
        raise ValueError("params_b must be positive")
    if weight_dtype not in DTYPE_BYTES:
        raise ValueError("unsupported weight_dtype")
    if optimizer not in OPTIMIZER_BYTES_PER_TRAINABLE:
        raise ValueError("unsupported optimizer")
    trainable_fraction = min(1.0, max(0.0, float(trainable_fraction)))
    seq_len = max(128, int(seq_len))
    micro_batch = max(1, int(micro_batch))
    hidden = max(128, int(hidden))
    layers = max(1, int(layers))
    params = params_b * 1e9
    trainable = params * trainable_fraction
    weight_bytes = params * DTYPE_BYTES[weight_dtype]
    grad_bytes = trainable * (2.0 if weight_dtype in ("bf16", "fp16") else 4.0)
    optimizer_bytes = trainable * OPTIMIZER_BYTES_PER_TRAINABLE[optimizer]
    # Conservative activation heuristic: per-token hidden state plus attention
    # score/backward buffers, scaled down by gradient checkpointing.
    per_token = hidden * 2.0 * layers
    activation_bytes = micro_batch * seq_len * per_token
    if not grad_checkpoint:
        activation_bytes *= 2.0
    overhead = (weight_bytes + grad_bytes + optimizer_bytes) * 0.05
    reserve = reserve_gib * GIB
    total = weight_bytes + grad_bytes + optimizer_bytes + activation_bytes + overhead + reserve
    return {"params_b": params_b, "weight_dtype": weight_dtype, "optimizer": optimizer,
            "trainable_fraction": trainable_fraction, "trainable_params_b": round(trainable / 1e9, 3),
            "seq_len": seq_len, "micro_batch": micro_batch, "grad_checkpoint": grad_checkpoint,
            "weights_gib": _bytes_to_gib(weight_bytes), "gradients_gib": _bytes_to_gib(grad_bytes),
            "optimizer_gib": _bytes_to_gib(optimizer_bytes),
            "activations_gib": _bytes_to_gib(activation_bytes),
            "overhead_gib": _bytes_to_gib(overhead), "reserve_gib": reserve_gib,
            "total_gib": _bytes_to_gib(total),
            "assumptions": ["5% allocator overhead", "reserve = " + str(reserve_gib) + " GiB",
                             "activation heuristic hidden*2*layers per token"]}


def fits_available(estimate: dict[str, Any], available_gib: float) -> bool:
    return float(estimate["total_gib"]) <= float(available_gib)


def compare_plans(available_gib: float = 23.0) -> list[dict[str, Any]]:
    plans = [
        ("7B full bf16 + AdamW8bit", dict(params_b=7.0, weight_dtype="bf16", optimizer="adamw8bit")),
        ("7B 4-bit QLoRA r16", dict(params_b=7.0, weight_dtype="nf4", optimizer="adamw8bit",
                                    trainable_fraction=0.005)),
        ("14B 4-bit QLoRA r16", dict(params_b=14.0, weight_dtype="nf4", optimizer="adamw8bit",
                                     trainable_fraction=0.004)),
        ("14B full bf16 + AdamW8bit", dict(params_b=14.0, weight_dtype="bf16", optimizer="adamw8bit")),
        ("32B NVFP4 LoRA r16", dict(params_b=32.0, weight_dtype="nvfp4", optimizer="adamw8bit",
                                    trainable_fraction=0.002)),
        ("72B NVFP4 LoRA r16", dict(params_b=72.0, weight_dtype="nvfp4", optimizer="adamw8bit",
                                    trainable_fraction=0.0015)),
    ]
    out = []
    for name, kwargs in plans:
        estimate = estimate_training_memory(**kwargs)
        out.append({"plan": name, **estimate, "available_gib": available_gib,
                    "fits": fits_available(estimate, available_gib)})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-gib", type=float, default=23.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows = compare_plans(args.available_gib)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for row in rows:
        mark = "FITS" if row["fits"] else "NO"
        print(f"{mark:4} {row['plan']:<32} total={row['total_gib']:6.2f} GiB "
              f"(weights={row['weights_gib']:.1f}, grads={row['gradients_gib']:.1f}, "
              f"opt={row['optimizer_gib']:.1f}, act={row['activations_gib']:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
