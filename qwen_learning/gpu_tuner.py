"""Bounded GPU/Torch tuning lab for HELIX.

The Spark has a GB10 GPU whose host Python venv does not include torch; the
supported way to tune is a custom CUDA/torch container (deploy/gpu/). This
module is the measurement layer: it benchmarks a small, fixed matrix of
matmul strategies (eager baseline, TF32, bf16 autocast, torch.compile)
plus an SD1.5-shaped diffusion/attention task registry (fp16 SDPA backends,
channels_last/bf16 convs; 512/768/1024 px UNet shapes, no model weights),
checks numerical correctness against an fp32/fp64 reference, records GPU
telemetry, and writes an honest JSON receipt plus an append-only history file.

It never edits torch/CUDA or system packages and never claims a speedup without
a measured baseline. Promotion is advisory: a config is only "adoptable" when
speedup >= threshold AND correctness passes; nothing is auto-applied.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Callable


def _gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        line = out.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {"device": parts[0], "utilization": parts[1] if len(parts) > 1 else None,
                "memory_used": parts[2] if len(parts) > 2 else None,
                "temperature": parts[3] if len(parts) > 3 else None}
    except (OSError, subprocess.SubprocessError, IndexError):
        return {}


def torch_status() -> dict[str, Any]:
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": type(exc).__name__ + ": " + str(exc)[:160]}
    import torch

    cuda = bool(torch.cuda.is_available())
    device = torch.cuda.get_device_name(0) if cuda else "cpu"
    return {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device": device,
        "device_count": torch.cuda.device_count() if cuda else 0,
        "compiled": bool(getattr(torch, "compiled_with_cxx11_abi", lambda: False)()),
        "container": Path("/.dockerenv").exists(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _bench(fn: Callable[[], Any], *, repeats: int, warmup: int = 1) -> list[float]:
    import torch

    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(repeats):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(float(start.elapsed_time(end)))
        return times
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    return {
        "mean_ms": round(sum(ordered) / len(ordered), 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "p50_ms": round(ordered[len(ordered) // 2], 4),
    }


def _utilization(gpu: dict[str, Any]) -> int:
    raw = str(gpu.get("utilization", "")).replace("%", "").strip()
    try:
        return int(float(raw))
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# Diffusion / attention task registry (measured, task-level, no model needed)
#
# SD1.5 UNet shapes for a 512/768/1024 px latent (heads=8, head_dim=40):
#   self-attention q=kv=4096/9216/16384; cross-attention q=4096, kv=77;
#   batched attention (batch 8, seq 1024); 3x3 conv 320->320 at 64/96/128.
# The same builders feed:
#   - run_suite(suite="diffusion") -> a human-readable receipt matrix,
#   - gpu_autotune's repeated-sample UCB gate -> a per-shape advisory plan.
# Nothing here adopts a setting; a config only becomes "adoptable" after
# repeated correct, uncontended wins in the autotune gate.
# ---------------------------------------------------------------------------
ATTENTION_TASKS: dict[str, dict[str, int]] = {
    "attn512": {"heads": 8, "dim": 40, "batch": 2, "q": 4096, "kv": 4096},
    "attn768": {"heads": 8, "dim": 40, "batch": 2, "q": 9216, "kv": 9216},
    "attn1024": {"heads": 8, "dim": 40, "batch": 1, "q": 16384, "kv": 16384},
    "attn_xattn512": {"heads": 8, "dim": 40, "batch": 2, "q": 4096, "kv": 77},
    "attn_batch8": {"heads": 8, "dim": 40, "batch": 8, "q": 1024, "kv": 1024},
}
# The math SDPA backend materialises the full score matrix; skip it where
# seq^2 * heads * batch would be gigabytes (memory safety on the unified box).
MATH_SDPA_SAFE = ("attn512", "attn768", "attn_xattn512", "attn_batch8")
CONV_TASKS: dict[str, dict[str, int]] = {
    "conv512": {"cin": 320, "cout": 320, "hw": 64, "batch": 2, "k": 3},
    "conv768": {"cin": 320, "cout": 320, "hw": 96, "batch": 2, "k": 3},
    "conv1024": {"cin": 320, "cout": 320, "hw": 128, "batch": 2, "k": 3},
    "conv_in512": {"cin": 4, "cout": 320, "hw": 64, "batch": 2, "k": 3},
}
DIFFUSION_TASKS = tuple(ATTENTION_TASKS) + tuple(CONV_TASKS)
MATMUL_TASKS = {"mm4096": (4096, 4096, 4096)}


def _sdpa_backend_names() -> tuple[str, ...]:
    return ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH")


def _sdpa_call(torch: Any, q: Any, k: Any, v: Any, backend: str | None = None) -> Callable[[], Any]:
    """A zero-arg SDPA callable, optionally pinned to one backend."""
    import torch.nn.functional as F

    if backend is None:
        return lambda: F.scaled_dot_product_attention(q, k, v)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    target = getattr(SDPBackend, backend)

    def fn() -> Any:
        with sdpa_kernel([target]):
            return F.scaled_dot_product_attention(q, k, v)

    return fn


def _sdpa_comfy_priority_call(torch: Any, q: Any, k: Any, v: Any) -> Callable[[], Any]:
    """Replicate ComfyUI v0.47's own SDPA dispatch (comfy/ops.py set_priority)."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    priority = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    try:
        import inspect

        if "set_priority" in inspect.signature(sdpa_kernel).parameters:
            def fn() -> Any:
                with sdpa_kernel(priority, set_priority=True):
                    return F.scaled_dot_product_attention(q, k, v)
            return fn
    except (TypeError, ValueError):
        pass
    return lambda: F.scaled_dot_product_attention(q, k, v)


def _attention_task(torch: Any, key: str) -> dict[str, Any]:
    """Build one measured attention task (fp16 default, ComfyUI's real path)."""
    import torch.nn.functional as F

    spec = ATTENTION_TASKS[key]
    batch, heads, dim = spec["batch"], spec["heads"], spec["dim"]
    q = torch.randn(batch, heads, spec["q"], dim, device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn(batch, heads, spec["kv"], dim, device="cuda", dtype=torch.float16) * 0.1
    v = torch.randn(batch, heads, spec["kv"], dim, device="cuda", dtype=torch.float16)
    rows = min(64, spec["q"])
    # Bounded fp32 reference on the first query rows only (no O(seq^2) blowup).
    reference = F.scaled_dot_product_attention(q[:, :, :rows].float(), k.float(), v.float())

    def rel_err(out: Any) -> float:
        diff = (out[:, :, :rows].float() - reference).abs().max()
        return float((diff / max(1.0, float(reference.abs().max()))).item())

    candidates: list[tuple[str, Callable[[], Any], float]] = [
        # ComfyUI v0.47 forces FLASH > CUDNN > EFFICIENT > MATH for q>=128K elems;
        # measuring that exact dispatch shows what production actually runs.
        ("sdpa_comfy_priority_fp16", _sdpa_comfy_priority_call(torch, q, k, v), 5e-3),
    ]
    for backend in _sdpa_backend_names():
        if backend == "MATH" and key not in MATH_SDPA_SAFE:
            continue
        candidates.append(("sdpa_" + backend.lower().replace("_attention", "") + "_fp16",
                           _sdpa_call(torch, q, k, v, backend), 5e-3))
    qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
    candidates.append(("sdpa_default_bf16", _sdpa_call(torch, qb, kb, vb), 3e-2))
    baseline = _sdpa_call(torch, q, k, v)
    return {"key": key, "kind": "attention", "baseline_name": "sdpa_default_fp16",
            "baseline_fn": baseline, "candidates": candidates, "rel_err": rel_err,
            "tensors": (q, k, v), "shape": dict(spec)}


def _conv_task(torch: Any, key: str) -> dict[str, Any]:
    """Build one measured conv task (fp16 cuDNN NCHW default, ComfyUI's path)."""
    import torch.nn.functional as F

    spec = CONV_TASKS[key]
    x = torch.randn(spec["batch"], spec["cin"], spec["hw"], spec["hw"],
                    device="cuda", dtype=torch.float16)
    w = torch.randn(spec["cout"], spec["cin"], spec["k"], spec["k"],
                    device="cuda", dtype=torch.float16) * 0.05
    bias = torch.randn(spec["cout"], device="cuda", dtype=torch.float16) * 0.05
    cudnn = torch.backends.cudnn
    previous = getattr(cudnn.conv, "fp32_precision", None)
    try:
        if previous is not None:
            cudnn.conv.fp32_precision = "ieee"
        reference = F.conv2d(x.float(), w.float(), bias.float(), padding=1)
    finally:
        if previous is not None:
            try:
                cudnn.conv.fp32_precision = previous
            except (TypeError, RuntimeError):
                pass

    def rel_err(out: Any) -> float:
        diff = (out.float() - reference).abs().max()
        return float((diff / max(1.0, float(reference.abs().max()))).item())

    def conv_fn(x_in: Any, w_in: Any, b_in: Any) -> Callable[[], Any]:
        return lambda: F.conv2d(x_in, w_in, b_in, padding=1)

    xc = x.to(memory_format=torch.channels_last)
    wc = w.to(memory_format=torch.channels_last)
    xb, wb, bb = x.bfloat16(), w.bfloat16(), bias.bfloat16()
    xbc = xb.to(memory_format=torch.channels_last)
    wbc = wb.to(memory_format=torch.channels_last)
    candidates: list[tuple[str, Callable[[], Any], float]] = [
        ("cudnn_fp16_nhwc", conv_fn(xc, wc, bias), 5e-3),
        ("cudnn_bf16_nchw", conv_fn(xb, wb, bb), 3e-2),
        ("cudnn_bf16_nhwc", conv_fn(xbc, wbc, bb), 3e-2),
        ("cudnn_fp32_tf32", lambda: F.conv2d(x.float(), w.float(), bias.float(), padding=1), 1e-3),
    ]
    return {"key": key, "kind": "conv", "baseline_name": "cudnn_fp16_nchw",
            "baseline_fn": conv_fn(x, w, bias), "candidates": candidates,
            "rel_err": rel_err, "tensors": (x, w, bias), "shape": dict(spec)}


def build_diffusion_task(torch: Any, key: str) -> dict[str, Any]:
    """Build a diffusion/attention task by key (raises KeyError when unknown)."""
    if key in ATTENTION_TASKS:
        return _attention_task(torch, key)
    if key in CONV_TASKS:
        return _conv_task(torch, key)
    raise KeyError("unknown diffusion task: " + str(key))


def run_diffusion_suite(*, repeats: int = 5, state_dir: str | Path = "state",
                        speedup_threshold: float = 1.05, max_util: float = 25.0,
                        wait_idle_s: float = 120.0) -> dict[str, Any]:
    """Measure the diffusion/attention task matrix and persist an honest receipt."""
    repeats = max(1, min(int(repeats), 25))
    status = torch_status()
    receipt: dict[str, Any] = {
        "tool": "helix-gpu-tuner", "suite": "diffusion", "at": int(time.time()),
        "repeats": repeats, "speedup_threshold": float(speedup_threshold),
        "env": status, "gpu_before": _gpu_telemetry(),
    }
    if not status.get("available") or not status.get("cuda_available"):
        receipt.update({"ok": False, "reason": "torch/CUDA unavailable"})
        _persist(receipt, Path(state_dir))
        return receipt
    util = _utilization(receipt.get("gpu_before", {}))
    receipt["max_util"] = float(max_util)
    if util > max_util and wait_idle_s > 0:
        deadline = time.time() + min(float(wait_idle_s), 600.0)
        while util > max_util and time.time() < deadline:
            time.sleep(10)
            util = _utilization(_gpu_telemetry())
    receipt["gpu_util_at_start"] = util
    receipt["contended"] = bool(util > 20)
    receipt["measurement_valid"] = not receipt["contended"]
    if util > max_util:
        receipt.update({"ok": False,
                        "reason": f"gpu busy: {util}% utilization > max_util {max_util}%"})
        _persist(receipt, Path(state_dir))
        return receipt
    import torch

    results: list[dict[str, Any]] = []
    for key in DIFFUSION_TASKS:
        try:
            task = build_diffusion_task(torch, key)
        except Exception as exc:  # noqa: BLE001
            results.append({"task": key, "config": "build", "correct": False,
                            "error": type(exc).__name__ + ": " + str(exc)[:160]})
            continue
        try:
            torch.cuda.reset_peak_memory_stats()
            base_times = _bench(task["baseline_fn"], repeats=repeats, warmup=2)
            base_ms = _stats(base_times)["p50_ms"]
            for name, fn, tol in task["candidates"]:
                try:
                    torch.cuda.reset_peak_memory_stats()
                    out = fn()
                    rel = float(task["rel_err"](out))
                    del out
                    torch.cuda.synchronize()
                    peak = int(torch.cuda.max_memory_allocated())
                    times = _bench(fn, repeats=repeats, warmup=2)
                    p50 = _stats(times)["p50_ms"]
                    speedup = base_ms / p50 if p50 > 0 else 0.0
                    correct = bool(rel <= tol)
                    results.append({
                        "task": key, "kind": task["kind"], "config": name,
                        "baseline": task["baseline_name"], "baseline_ms": base_ms,
                        "p50_ms": p50, "speedup": round(speedup, 4),
                        "rel_err": rel, "tolerance": tol, "correct": correct,
                        "peak_cuda_alloc_mib": round(peak / 2 ** 20, 1),
                        "adoptable": bool(correct and speedup >= speedup_threshold
                                          and not receipt["contended"]),
                    })
                except Exception as exc:  # noqa: BLE001
                    results.append({"task": key, "kind": task["kind"], "config": name,
                                    "correct": False,
                                    "error": type(exc).__name__ + ": " + str(exc)[:160]})
        finally:
            task.clear()
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    receipt["results"] = results
    receipt["gpu_after"] = _gpu_telemetry()
    receipt["ok"] = True
    receipt["adoptable_count"] = sum(1 for r in results if r.get("adoptable"))
    receipt["best_speedup"] = max((r.get("speedup", 0.0) for r in results), default=0.0)
    receipt["note"] = ("exploratory diffusion/attention matrix; adoption requires the repeated "
                       "uncontended gate in gpu_autotune (see torch-tuning/plan.json)")
    _persist(receipt, Path(state_dir))
    return receipt


def run_suite(*, suite: str = "small", repeats: int = 5, state_dir: str | Path = "state",
              speedup_threshold: float = 1.05, max_util: float = 25.0,
              wait_idle_s: float = 120.0) -> dict[str, Any]:
    """Run the fixed tuning suite and return a JSON-safe measured receipt."""
    repeats = max(1, min(int(repeats), 25))
    status = torch_status()
    receipt: dict[str, Any] = {
        "tool": "helix-gpu-tuner",
        "at": int(time.time()),
        "suite": suite,
        "repeats": repeats,
        "speedup_threshold": float(speedup_threshold),
        "env": status,
        "gpu_before": _gpu_telemetry(),
    }
    if not status.get("available"):
        receipt.update({"ok": False, "reason": "torch unavailable: " + str(status.get("reason"))})
        _persist(receipt, Path(state_dir))
        return receipt
    if not status.get("cuda_available"):
        receipt.update({"ok": False, "reason": "torch available but CUDA is not available"})
        _persist(receipt, Path(state_dir))
        return receipt
    util = _utilization(receipt.get("gpu_before", {}))
    receipt["max_util"] = float(max_util)
    if util > max_util and wait_idle_s > 0:
        deadline = time.time() + min(float(wait_idle_s), 600.0)
        while util > max_util and time.time() < deadline:
            time.sleep(10)
            tele = _gpu_telemetry()
            util = _utilization(tele)
    receipt["gpu_util_at_start"] = util
    receipt["contended"] = bool(util > 20)
    receipt["measurement_valid"] = not receipt["contended"]
    if util > max_util:
        receipt.update({"ok": False,
                        "reason": f"gpu busy: {util}% utilization > max_util {max_util}%"})
        _persist(receipt, Path(state_dir))
        return receipt

    import torch

    prev_precision = torch.get_float32_matmul_precision()
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    shapes = [(512, 512, 512), (1024, 1024, 1024)] if suite == "small" else [
        (1024, 1024, 1024), (2048, 2048, 2048), (4096, 2048, 2048)
    ]
    dtype = torch.float32
    results: list[dict[str, Any]] = []
    try:
        for m, k, n in shapes:
            a = torch.randn(m, k, device="cuda", dtype=dtype)
            b = torch.randn(k, n, device="cuda", dtype=dtype)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            baseline = (a.double() @ b.double()).detach()

            def eager() -> Any:
                return a @ b

            base_times = _bench(eager, repeats=repeats)
            base_ms = _stats(base_times)["mean_ms"]
            configs: list[tuple[str, Callable[[], Any], bool]] = [
                ("tf32", eager, True),
            ]
            try:
                compiled = torch.compile(lambda x, y: x @ y, dynamic=False)
                configs.append(("torch.compile", lambda c=compiled, a_=a, b_=b: c(a_, b_), False))
            except Exception:
                pass
            bf16 = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

            def autocast_matmul(a_=a, b_=b, dt_=bf16) -> Any:
                with torch.autocast("cuda", dtype=dt_):
                    return a_ @ b_

            configs.append(("autocast_" + str(bf16).split(".")[-1], autocast_matmul, False))
            for name, fn, use_tf32 in configs:
                try:
                    torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
                    torch.backends.cuda.matmul.allow_tf32 = use_tf32
                    out = fn()
                    err = float((out.detach().to(torch.float64) - baseline).abs().max().item())
                    scale = max(1.0, float(baseline.abs().max().item()))
                    rel_err = err / scale
                    if name == "bf16" or "bfloat16" in name:
                        tol = 1e-1
                    elif "float16" in name:
                        tol = 5e-3
                    elif "tf32" in name:
                        tol = 1e-3
                    else:
                        tol = 1e-4
                    times = _bench(fn, repeats=repeats, warmup=2)
                    mean_ms = _stats(times)["mean_ms"]
                    speedup = base_ms / mean_ms if mean_ms > 0 else 0.0
                    correct = bool(rel_err <= tol)
                    small_shape = (m * k * n) < (1024 ** 3)
                    results.append({
                        "shape": [m, k, n],
                        "config": name,
                        "baseline_ms": base_ms,
                        "mean_ms": mean_ms,
                        "speedup": round(speedup, 4),
                        "max_abs_err": err,
                        "rel_err": rel_err,
                        "tolerance": tol,
                        "correct": correct,
                        "small_shape": small_shape,
                        "adoptable": bool(correct and speedup >= speedup_threshold
                                          and not small_shape
                                          and not receipt.get("contended", False)),
                    })
                except Exception as exc:  # noqa: BLE001
                    results.append({"shape": [m, k, n], "config": name,
                                    "error": type(exc).__name__ + ": " + str(exc)[:160]})
    finally:
        torch.set_float32_matmul_precision(prev_precision)
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    receipt["results"] = results
    receipt["gpu_after"] = _gpu_telemetry()
    best = [r for r in results if r.get("adoptable")]
    receipt["ok"] = True
    receipt["adoptable_count"] = len(best)
    receipt["best_speedup"] = max((r.get("speedup", 0.0) for r in results), default=0.0)
    _persist(receipt, Path(state_dir))
    return receipt


def _persist(receipt: dict[str, Any], state_dir: Path) -> None:
    out_dir = state_dir / "gpu-tuning"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(receipt.get("at", int(time.time()))))
        payload = json.dumps(receipt, indent=2)
        (out_dir / ("receipt-" + stamp + ".json")).write_text(payload + "\n", encoding="utf-8")
        with open(out_dir / "history.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({
                "at": receipt.get("at"), "ok": receipt.get("ok"),
                "suite": receipt.get("suite"), "best_speedup": receipt.get("best_speedup"),
                "adoptable_count": receipt.get("adoptable_count"),
                "reason": receipt.get("reason"),
            }, sort_keys=True) + "\n")
        receipt["receipt_dir"] = str(out_dir)
    except OSError as exc:
        receipt["persist_error"] = str(exc)[:160]