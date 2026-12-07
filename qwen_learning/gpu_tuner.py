"""Bounded GPU/Torch tuning lab for HELIX.

The Spark has a GB10 GPU whose host Python venv does not include torch; the
supported way to tune is a custom CUDA/torch container (deploy/gpu/). This
module is the measurement layer: it benchmarks a small, fixed matrix of
matmul strategies (eager baseline, TF32, bf16 autocast, torch.compile),
checks numerical correctness against the fp32 baseline, records GPU telemetry,
and writes an honest JSON receipt plus an append-only history file.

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

    torch.backends.cuda.matmul.allow_tf32 = True
    shapes = [(512, 512, 512), (1024, 1024, 1024)] if suite == "small" else [
        (1024, 1024, 1024), (2048, 2048, 2048), (4096, 2048, 2048)
    ]
    dtype = torch.float32
    results: list[dict[str, Any]] = []
    for m, k, n in shapes:
        a = torch.randn(m, k, device="cuda", dtype=dtype)
        b = torch.randn(k, n, device="cuda", dtype=dtype)
        baseline = (a @ b).detach().to(torch.float64)

        def eager() -> Any:
            return a @ b

        base_times = _bench(eager, repeats=repeats)
        base_ms = _stats(base_times)["mean_ms"]
        configs: list[tuple[str, Callable[[], Any]]] = []
        try:
            compiled = torch.compile(lambda x, y: x @ y, dynamic=False)
            configs.append(("torch.compile", lambda: compiled(a, b)))
        except Exception:
            pass
        bf16 = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        def autocast_matmul() -> Any:
            with torch.autocast("cuda", dtype=bf16):
                return a @ b

        configs.append(("autocast_" + str(bf16).split(".")[-1], autocast_matmul))
        for name, fn in configs:
            try:
                out = fn()
                err = float((out.detach().to(torch.float64) - baseline).abs().max().item())
                scale = max(1.0, float(baseline.abs().max().item()))
                rel_err = err / scale
                tol = 1e-4 if not name.startswith("autocast") else 1e-1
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
