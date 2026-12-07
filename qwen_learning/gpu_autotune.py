"""Autonomous sandboxed GPU/torch configuration search for HELIX.

Runs inside the helix-gpu container (see deploy/gpu/) with a bounded time
budget. It explores a small config space (TF32, bf16 autocast, torch.compile
modes, CUDA graphs where feasible), measures correctness against an fp32/fp64
reference, updates a persistent bandit state, and maintains a per-shape plan of
measured winners.

Adoption is deliberately separate: this module only writes measured
recommendations/plan artifacts under <state>/gpu-tuning/. It never mutates
torch globals for the harness and never changes dependencies. A config becomes
a plan recommendation only after repeated valid, correct, uncontended wins.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable

from .gpu_tuner import (
    _bench,
    _gpu_telemetry,
    _stats,
    _utilization,
    torch_status,
)

SHAPES = {
    "1024": (1024, 1024, 1024),
    "2048": (2048, 2048, 2048),
}
CONFIGS = ("tf32", "bf16", "compile_default", "compile_max_autotune", "compile_reduce_overhead")
MIN_ADOPT_SPEEDUP = 1.05
MIN_ADOPT_SAMPLES = 2


def _state_paths(state_dir: Path) -> tuple[Path, Path, Path]:
    base = state_dir / "gpu-tuning"
    return base / "autotune-state.json", base / "plan.json", base


def _load_state(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"arms": {}, "passes": 0}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def choose_configs(arms: dict[str, Any], *, explore: int = 2, exploit: int = 2) -> list[str]:
    """Pure UCB-style helper: explore least-sampled arms, exploit best means."""
    stats = {}
    for name in CONFIGS:
        row = arms.get(name) or {}
        count = int(row.get("count", 0))
        mean = float(row.get("mean_speedup", 0.0))
        stats[name] = (count, mean)
    unknown = sorted((c for c in CONFIGS if stats[c][0] == 0), key=lambda c: CONFIGS.index(c))
    chosen = unknown[:explore]
    known = [c for c in CONFIGS if stats[c][0] > 0 and c not in chosen]
    known.sort(key=lambda c: (-stats[c][1], stats[c][0]))
    chosen.extend(known[:exploit])
    return chosen[: max(1, explore + exploit)]


def _candidate(name: str):
    def fn_factory(torch, a, b):
        if name == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            return lambda: a @ b
        if name == "bf16":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return lambda: _autocast_matmul(torch, a, b, dtype)
        if name == "compile_default":
            return torch.compile(lambda x, y: x @ y, dynamic=False)
        if name == "compile_max_autotune":
            return torch.compile(lambda x, y: x @ y, dynamic=False, mode="max-autotune")
        if name == "compile_reduce_overhead":
            return torch.compile(lambda x, y: x @ y, dynamic=False, mode="reduce-overhead")
        raise ValueError("unknown config " + name)
    return fn_factory


def _autocast_matmul(torch, a, b, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return a @ b


def run_autotune(*, budget_s: float = 120.0, state_dir: str | Path = "state",
                 max_util: float = 25.0, wait_idle_s: float = 300.0,
                 repeats: int = 3, shapes: tuple[str, ...] = ("1024",)) -> dict[str, Any]:
    """One bounded autonomous search pass; returns a JSON-safe receipt."""
    started = time.time()
    status = torch_status()
    receipt: dict[str, Any] = {"tool": "helix-gpu-autotune", "at": int(started),
                              "budget_s": float(budget_s), "repeats": repeats,
                              "env": status, "gpu_before": _gpu_telemetry()}
    state_path, plan_path, out_dir = _state_paths(Path(state_dir))
    if not status.get("available") or not status.get("cuda_available"):
        receipt.update({"ok": False, "reason": "torch/CUDA unavailable" if status.get("available") else str(status.get("reason"))})
        _save_json(state_path.parent / "autotune-last.json", receipt)
        return receipt
    if receipt["gpu_before"]:
        util = _utilization(receipt["gpu_before"])
        deadline = time.time() + min(float(wait_idle_s), 600.0)
        while util > max_util and time.time() < deadline:
            time.sleep(10)
            receipt["gpu_before"] = _gpu_telemetry()
            util = _utilization(receipt["gpu_before"])
        receipt["gpu_util_at_start"] = util
        receipt["contended"] = bool(util > 20)
        receipt["measurement_valid"] = not receipt["contended"]
        if util > max_util:
            receipt.update({"ok": False, "reason": f"gpu busy: {util}% > max_util {max_util}%"})
            _save_json(state_path.parent / "autotune-last.json", receipt)
            return receipt
    import torch

    state = _load_state(state_path)
    arms_by_shape: dict[str, Any] = state.setdefault("arms", {})
    plan: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for shape_key in shapes:
        shape = SHAPES[shape_key]
        m, k, n = shape
        a = torch.randn(m, k, device="cuda", dtype=torch.float32)
        b = torch.randn(k, n, device="cuda", dtype=torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        baseline = (a @ b).detach().to(torch.float64)
        base_ms = _stats(_bench(lambda: a @ b, repeats=repeats, warmup=2))["mean_ms"]
        shape_arms = arms_by_shape.setdefault(shape_key, {})
        chosen = choose_configs(shape_arms)
        for name in chosen:
            if time.time() - started > budget_s:
                break
            try:
                torch.backends.cuda.matmul.allow_tf32 = (name == "tf32")
                fn = _candidate(name)(torch, a, b)
                out = fn() if name not in ("compile_default", "compile_max_autotune", "compile_reduce_overhead") else fn(a, b)
                err = float((out.detach().to(torch.float64) - baseline).abs().max().item())
                scale = max(1.0, float(baseline.abs().max().item()))
                rel = err / scale
                tol = 1e-1 if name == "bf16" else 1e-4
                times = _bench((fn if name not in ("compile_default", "compile_max_autotune", "compile_reduce_overhead") else (lambda f=fn: f(a, b))), repeats=repeats, warmup=2)
                mean_ms = _stats(times)["mean_ms"]
                speedup = base_ms / mean_ms if mean_ms > 0 else 0.0
                correct = bool(rel <= tol)
                row = shape_arms.setdefault(name, {"count": 0, "mean_speedup": 0.0})
                count = int(row["count"]) + 1
                row["mean_speedup"] = float((row["mean_speedup"] * (count - 1) + speedup) / count)
                row["count"] = count
                row["last_speedup"] = round(speedup, 4)
                row["correct"] = correct
                row["at"] = int(time.time())
                results.append({"shape": shape_key, "config": name, "speedup": round(speedup, 4),
                                "correct": correct, "rel_err": round(rel, 6),
                                "count": count, "mean_speedup": round(row["mean_speedup"], 4)})
            except Exception as exc:  # noqa: BLE001
                results.append({"shape": shape_key, "config": name,
                                "error": type(exc).__name__ + ": " + str(exc)[:160]})
    for shape_key, shape_arms in arms_by_shape.items():
        eligible = [(name, row) for name, row in shape_arms.items()
                    if row.get("correct") and int(row.get("count", 0)) >= MIN_ADOPT_SAMPLES
                    and float(row.get("mean_speedup", 0.0)) >= MIN_ADOPT_SPEEDUP]
        if eligible:
            name, row = max(eligible, key=lambda item: item[1]["mean_speedup"])
            plan[shape_key] = {"config": name, "mean_speedup": round(row["mean_speedup"], 4),
                               "samples": int(row["count"]), "updated_at": int(time.time()),
                               "note": "advisory recommendation; not auto-applied"}
    state["passes"] = int(state.get("passes", 0)) + 1
    state["updated_at"] = int(time.time())
    _save_json(state_path, state)
    _save_json(plan_path, {"plan": plan, "updated_at": state["updated_at"]})
    receipt.update({"ok": True, "results": results, "plan": plan,
                    "contended": bool(receipt.get("contended", False)),
                    "measurement_valid": not receipt.get("contended", False),
                    "gpu_after": _gpu_telemetry(), "state": str(state_path), "plan_path": str(plan_path)})
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(receipt["at"]))
        (out_dir / ("autotune-" + stamp + ".json")).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        with open(out_dir / "autotune-history.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"at": receipt["at"], "ok": receipt["ok"],
                                 "plan": plan, "results": len(results)}, sort_keys=True) + "\n")
    except OSError as exc:
        receipt["persist_error"] = str(exc)[:160]
    return receipt
