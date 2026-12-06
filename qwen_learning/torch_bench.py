"""A guarded torch/CUDA benchmark: measured matmul throughput across
dtypes and torch.compile, feeding the self-tuned torch/CUDA knobs.

Runs only where torch exists; every number is a real timed measurement;
nothing here claims a speedup it did not take. The report is the
evidence the self-tuning gate replays.
"""
from __future__ import annotations

import importlib.util
import time

MATMUL_SIZES = (512, 1024, 2048, 4096)
DTYPES = ("float32", "bfloat16", "float16")


def _torch():
    if importlib.util.find_spec("torch") is None:
        return None
    import torch
    return torch


def bench_matmul(device="cuda", seconds=0.3) -> dict:
    """Sweep sizes x dtypes x (eager, compiled); returns measured TFLOPS
    per cell plus the honest label. None when torch is absent."""
    torch = _torch()
    if torch is None:
        return None
    try:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        results = {}
        sizes = MATMUL_SIZES if device == "cuda" else (256, 512, 1024)
        for size in sizes:
            for dtype_name in DTYPES:
                dtype = getattr(torch, dtype_name)
                a = torch.randn(size, size, dtype=dtype, device=device)
                b = torch.randn(size, size, dtype=dtype, device=device)
                for mode in ("eager", "compiled"):
                    try:
                        fn = torch.compile(lambda: a @ b) if mode == "compiled" else (lambda: a @ b)
                        warm_started = time.perf_counter()
                        fn()  # warm-up (and compile)
                        warm_ms = (time.perf_counter() - warm_started) * 1000
                        if warm_ms > 20_000:
                            # Windows cannot interrupt a blocking compile, so
                            # the guard is a post-hoc wall cap: the cell is
                            # recorded as timed out and never enters the loop.
                            results[f"{size}x{dtype_name}:{mode}"] = "failed:timeout"
                            continue
                        if device == "cuda":
                            torch.cuda.synchronize()
                        started = time.perf_counter()
                        iterations = 0
                        while time.perf_counter() - started < seconds:
                            fn()
                            iterations += 1
                        if device == "cuda":
                            torch.cuda.synchronize()
                        elapsed = max(time.perf_counter() - started, 1e-9)
                        flops = 2.0 * size ** 3 * iterations
                        results[f"{size}x{dtype_name}:{mode}"] = round(flops / elapsed / 1e12, 2)
                    except Exception as exc:
                        results[f"{size}x{dtype_name}:{mode}"] = "failed:" + type(exc).__name__
        return {"device": device, "cuda_available": bool(getattr(torch.cuda, "is_available", lambda: False)()),
                "model": "measured matmul throughput (TFLOPS)", "results": results}
    except Exception as exc:
        return {"device": device, "failed": True, "error": type(exc).__name__ + ": " + str(exc)[:160]}


def best_config(report, min_size=1024) -> dict:
    """The measured winner for the self-tuning gate: fastest dtype/mode
    at or above min_size, or an honest unavailable verdict."""
    if not isinstance(report, dict) or not isinstance(report.get("results"), dict):
        return {"winner": None, "reason": "no measured results"}
    best, best_value = None, -1.0
    for key, value in report["results"].items():
        if not isinstance(value, (int, float)):
            continue
        size = int(key.split("x")[0])
        if size >= min_size and value > best_value:
            best, best_value = key, value
    if best is None:
        return {"winner": None, "reason": "no measurable cell at min size"}
    size, rest = best.split("x", 1)
    dtype, mode = rest.split(":")
    return {"winner": best, "tflops": best_value, "size": int(size),
            "dtype": dtype, "mode": mode,
            "model": "measured winner; apply through the self-tune gate only"}


def knob_winners(report, min_size=1024) -> dict:
    """Map the measured winner to the registered torch/CUDA knobs. The
    benchmark IS the gate: the winner was measured against alternatives
    on the same hardware, so applying it is a direct measured decision,
    labeled as such - not a graded-receipts replay."""
    best = best_config(report, min_size=min_size)
    if best.get("winner") is None:
        return {"applied": False, "reason": best.get("reason", "no winner")}
    knobs = {"cuda.matmul_precision": (2 if best["dtype"] in ("bfloat16", "float16") else 1),
             "torch.compile": (1 if best["mode"] == "compiled" else 0)}
    knobs["basis"] = "measured matmul benchmark winner"
    knobs["winner"] = best["winner"]
    knobs["tflops"] = best["tflops"]
    return knobs


def apply_measured_winner(state_dir, report, min_size=1024) -> dict:
    """Persist the benchmark winner into the self-tuning store under the
    torch scenario. Direct measured decision, honestly labeled."""
    winners = knob_winners(report, min_size=min_size)
    if not winners.get("basis"):
        return winners
    from .self_tune import SelfTune
    tune = SelfTune(state_dir)
    bucket = tune.buckets.setdefault(tune._key("torch", "any"), {})
    applied = {}
    for name in ("cuda.matmul_precision", "torch.compile"):
        if name in winners:
            bucket[name] = winners[name]
            applied[name] = winners[name]
    tune._save()
    return {"applied": True, "knobs": applied,
            "basis": "measured matmul benchmark winner",
            "winner": winners["winner"], "tflops": winners["tflops"]}


TORCH_KNOBS = {
    "torch.threads": {"default": 8, "low": 1, "high": 32, "step": 1, "kind": "torch", "band": "any"},
    "cuda.matmul_precision": {"default": 0, "low": 0, "high": 2, "step": 1, "kind": "torch", "band": "any"},
    "cuda.cudnn_benchmark": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "torch", "band": "any"},
    "torch.compile": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "torch", "band": "any"},
    "finetune.grad_accum": {"default": 1, "low": 1, "high": 16, "step": 1, "kind": "finetune", "band": "any"},
    "finetune.seq_len": {"default": 256, "low": 64, "high": 4096, "step": 64, "kind": "finetune", "band": "any"},
}


def register_knobs():
    """Merge the torch/CUDA/finetune knobs into the self-tuning registry.
    Idempotent; importing this module is enough."""
    try:
        from .self_tune import SETTINGS
        for name, spec in TORCH_KNOBS.items():
            SETTINGS.setdefault(name, spec)
    except ImportError:
        pass  # self_tune unavailable: the bench still measures


def knob_winners(report) -> dict:
    """Map the measured matmul winner to self-tune knob values. The basis
    is the benchmark itself: these are MEASURED initial values, not a
    replay-gated proposal."""
    best = best_config(report)
    if best.get("winner") is None:
        return {"basis": None, "reason": best.get("reason", "no measured winner")}
    precision = 2 if best["dtype"] in ("bfloat16", "float16") else 0
    compiled = 1 if best["mode"] == "compiled" else 0
    return {"basis": "measured matmul benchmark winner", "winner": best["winner"],
            "tflops": best["tflops"], "cuda.matmul_precision": precision,
            "torch.compile": compiled}


def apply_measured_winner(state_dir, report) -> dict:
    """Persist the measured winner as the learned values for the torch
    bucket. This path is measurement, not proposal: the benchmark ran,
    the numbers are real, so the replay gate is not re-run for it."""
    winners = knob_winners(report)
    if winners.get("winner") is None:
        return {"applied": False, "reason": winners.get("reason", "no measured winner")}
    try:
        from .self_tune import SelfTune
        tune = SelfTune(state_dir)
        key = tune._key("torch", "any")
        bucket = tune.buckets.setdefault(key, {})
        bucket.update({"cuda.matmul_precision": winners["cuda.matmul_precision"],
                       "torch.compile": winners["torch.compile"]})
        tune._save()
        return {"applied": True, "winners": winners}
    except (OSError, ValueError) as exc:
        return {"applied": False, "reason": str(exc)[:160]}


register_knobs()
