"""Autonomous sandboxed GPU/torch configuration search for HELIX.

Runs inside the helix-gpu container (see deploy/gpu/) with a bounded time
budget. It explores a small config space (TF32, bf16 autocast, torch.compile
modes, plus SDPA backend/precision and conv layout candidates for the
diffusion/attention task registry), measures correctness against an fp32/fp64
reference, updates a persistent bandit state, and maintains a per-shape plan of
measured winners. Extra task keys come from HELIX_GPU_TASKS and the ledger
directory from HELIX_GPU_LEDGER (default gpu-tuning, so the systemd timer's
behaviour is unchanged; the ad-hoc lab writes torch-tuning).

Adoption is deliberately separate: this module only writes measured
recommendations/plan artifacts under <state>/gpu-tuning/. It never mutates
torch globals for the harness and never changes dependencies. A config becomes
a plan recommendation only after repeated valid, correct, uncontended wins.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

from .gpu_tuner import (
    DIFFUSION_TASKS,
    _bench,
    _gpu_telemetry,
    build_diffusion_task,
    torch_status,
)

SHAPES = {
    "1024": (1024, 1024, 1024),
    "2048": (2048, 2048, 2048),
    "mm4096": (4096, 4096, 4096),
}
CONFIGS = ("tf32", "bf16", "compile_default", "compile_max_autotune", "compile_reduce_overhead")
MIN_ADOPT_SPEEDUP = 1.05
MIN_ADOPT_SAMPLES = 2
DEFAULT_LEDGER = "gpu-tuning"


def _env_tasks() -> tuple[str, ...]:
    """Extra task keys appended to a pass; lets the container be extended without a CLI change."""
    raw = os.environ.get("HELIX_GPU_TASKS", "")
    return tuple(dict.fromkeys(part for part in raw.replace(",", " ").split() if part))


def _env_ledger() -> str:
    """Ledger directory under <state>/; the systemd timer keeps the gpu-tuning default."""
    raw = os.environ.get("HELIX_GPU_LEDGER", "").strip()
    return raw or DEFAULT_LEDGER


def _state_paths(state_dir: Path, ledger: str = DEFAULT_LEDGER) -> tuple[Path, Path, Path]:
    base = state_dir / ledger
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


def choose_configs(arms: dict[str, Any], *, explore: int = 2, exploit: int = 2,
                   configs: tuple[str, ...] = CONFIGS) -> list[str]:
    """Pure UCB-style helper: explore least-sampled arms, exploit best means.

    `configs` is the candidate set for the task family; matmul tasks keep the
    historical CONFIGS default so older state/plans stay comparable.
    """
    stats = {}
    for name in configs:
        row = arms.get(name) or {}
        count = int(row.get("attempts", row.get("count", 0)))
        mean = float(row.get("mean_speedup", 0.0))
        stats[name] = (count, mean)
    chosen = sorted(configs, key=lambda c: stats[c][0])[:explore]
    known = [c for c in configs if stats[c][0] > 0 and c not in chosen]
    known.sort(key=lambda c: (-stats[c][1], stats[c][0]))
    chosen.extend(known[:exploit])
    return chosen[: max(1, explore + exploit)]


def _candidate(name, torch, a, b):
    if name == "tf32":
        return lambda: a @ b
    if name == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("device does not support bf16")
        return lambda: _autocast_matmul(torch, a, b, torch.bfloat16)
    mode = name.removeprefix("compile_").replace("_", "-")
    compiled = torch.compile(lambda x, y: x @ y, dynamic=False, mode=mode)
    return lambda: compiled(a, b)


def _autocast_matmul(torch, a, b, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return a @ b


def _observe(row, speedup, correct, valid):
    row["attempts"] = row.get("attempts", 0) + 1
    if not valid:
        return
    row["correct"] = correct
    if not correct or speedup <= 0 or not math.isfinite(speedup):
        row["wins"] = 0
        return
    count = row.get("count", 0)
    row["count"] = count + 1
    row["mean_speedup"] = (row.get("mean_speedup", 0) * count + speedup) / (count + 1)
    row["last_speedup"] = speedup
    row["wins"] = row.get("wins", 0) + 1 if speedup >= MIN_ADOPT_SPEEDUP else 0
    row["at"] = int(time.time())


def _matmul_samples(torch, shapes, repeats, arms, deadline):
    rows = []
    precision = torch.get_float32_matmul_precision()
    try:
        for key in shapes:
            if time.monotonic() >= deadline:
                break
            m, k, n = SHAPES[key]
            a = torch.randn(m, k, device="cuda", dtype=torch.float32)
            b = torch.randn(k, n, device="cuda", dtype=torch.float32)
            torch.set_float32_matmul_precision("highest")
            reference = a.double() @ b.double()
            scale = max(1.0, float(reference.abs().max().item()))
            base_ms = statistics.median(_bench(lambda: a @ b, repeats=repeats, warmup=2))
            for name in choose_configs(arms.get(key, {})):
                if time.monotonic() >= deadline:
                    break
                try:
                    torch.set_float32_matmul_precision("high" if name == "tf32" else "highest")
                    fn = _candidate(name, torch, a, b)
                    rel = float((fn().double() - reference).abs().max().item()) / scale
                    median_ms = statistics.median(_bench(fn, repeats=repeats, warmup=2))
                    if not math.isfinite(rel) or median_ms <= 0:
                        raise ValueError("nonfinite error or invalid timing")
                    tol = {"bf16": 1e-1, "tf32": 1e-3}.get(name, 1e-4)
                    rows.append({"shape": key, "config": name, "correct": rel <= tol,
                                 "rel_err": rel, "baseline_ms": base_ms, "median_ms": median_ms,
                                 "speedup": base_ms / median_ms})
                except Exception as exc:
                    rows.append({"shape": key, "config": name, "correct": False,
                                 "error": type(exc).__name__ + ": " + str(exc)[:160]})
    finally:
        torch.set_float32_matmul_precision(precision)
    return rows


def _diffusion_samples(torch: Any, keys: tuple[str, ...], repeats: int,
                       arms: dict[str, Any], deadline: float) -> list[dict[str, Any]]:
    """Measure diffusion/attention tasks through the same UCB arms as matmul.

    Baseline is the ComfyUI-equivalent path (fp16 SDPA / fp16 cuDNN NCHW conv);
    candidates are backend/precision/layout alternatives. Correctness is checked
    against a bounded fp32 reference before a sample may count as a win.
    """
    rows: list[dict[str, Any]] = []
    for key in keys:
        if time.monotonic() >= deadline:
            break
        try:
            task = build_diffusion_task(torch, key)
        except Exception as exc:  # noqa: BLE001
            rows.append({"shape": key, "config": "build", "correct": False,
                         "error": type(exc).__name__ + ": " + str(exc)[:160]})
            continue
        try:
            base_ms = statistics.median(_bench(task["baseline_fn"], repeats=repeats, warmup=2))
            candidates = {name: (fn, tol) for name, fn, tol in task["candidates"]}
            for name in choose_configs(arms.get(key, {}), configs=tuple(candidates)):
                if time.monotonic() >= deadline:
                    break
                fn, tol = candidates[name]
                try:
                    out = fn()
                    rel = float(task["rel_err"](out))
                    del out
                    median_ms = statistics.median(_bench(fn, repeats=repeats, warmup=2))
                    if not math.isfinite(rel) or median_ms <= 0:
                        raise ValueError("nonfinite error or invalid timing")
                    rows.append({"shape": key, "kind": task["kind"], "config": name,
                                 "correct": rel <= tol, "rel_err": rel, "tolerance": tol,
                                 "baseline": task["baseline_name"], "baseline_ms": base_ms,
                                 "median_ms": median_ms, "speedup": base_ms / median_ms})
                except Exception as exc:  # noqa: BLE001
                    rows.append({"shape": key, "kind": task["kind"], "config": name,
                                 "correct": False,
                                 "error": type(exc).__name__ + ": " + str(exc)[:160]})
        finally:
            task.clear()
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    return rows


def run_autotune(*, budget_s: float = 120.0, state_dir: str | Path = "state",
                 max_util: float = 25.0, wait_idle_s: float = 300.0,
                 repeats: int = 3, shapes: tuple[str, ...] = ("1024",),
                 tasks: tuple[str, ...] | None = None,
                 ledger: str | None = None) -> dict[str, Any]:
    """One bounded autonomous search pass; returns a JSON-safe receipt."""
    started = time.time()
    status = torch_status()
    ledger_name = ledger or _env_ledger()
    requested = tuple(dict.fromkeys(tuple(tasks if tasks is not None else shapes) + _env_tasks()))
    matmul_keys = tuple(k for k in requested if k in SHAPES)
    diffusion_keys = tuple(k for k in requested if k in DIFFUSION_TASKS)
    unknown_tasks = [k for k in requested if k not in SHAPES and k not in DIFFUSION_TASKS]
    receipt: dict[str, Any] = {"tool": "helix-gpu-autotune", "at": int(started),
                              "budget_s": float(budget_s), "repeats": repeats,
                              "ledger": ledger_name,
                              "tasks": list(requested),
                              "adopted": False,
                              "gate": ("repeated correct uncontended wins >= "
                                       f"{MIN_ADOPT_SPEEDUP:.2f}x (>= {MIN_ADOPT_SAMPLES} samples); "
                                       "plan is advisory, never auto-applied"),
                              "env": status, "gpu_before": _gpu_telemetry()}
    if unknown_tasks:
        receipt["unknown_tasks"] = unknown_tasks
    state_path, plan_path, out_dir = _state_paths(Path(state_dir), ledger_name)
    if not status.get("available") or not status.get("cuda_available"):
        receipt.update({"ok": False, "reason": "torch/CUDA unavailable" if status.get("available") else str(status.get("reason"))})
        _save_json(state_path.parent / "autotune-last.json", receipt)
        return receipt
    if repeats < 1 or budget_s <= 0:
        raise ValueError("budget and repeats must be positive")

    def utilization():
        try:
            value = float(str(receipt["gpu_before"]["utilization"]).strip(" %"))
            return value if 0 <= value <= 100 else None
        except (KeyError, TypeError, ValueError):
            return None

    util = utilization()
    wait_deadline = time.monotonic() + min(float(wait_idle_s), 600.0)
    while util is not None and util > max_util and time.monotonic() < wait_deadline:
        time.sleep(min(10.0, max(0.0, wait_deadline - time.monotonic())))
        receipt["gpu_before"] = _gpu_telemetry()
        util = utilization()
    receipt["gpu_util_at_start"] = util
    receipt["contended"] = util is not None and util > 20
    receipt["measurement_valid"] = util is not None and not receipt["contended"]
    if util is not None and util > max_util:
        receipt.update({"ok": False, "reason": f"gpu busy: {util}% > max_util {max_util}%"})
        _save_json(state_path.parent / "autotune-last.json", receipt)
        return receipt
    import torch
    from .torch_int2 import benchmark_int2

    deadline = time.monotonic() + float(budget_s)
    state = _load_state(state_path)
    identity = [status.get(key) for key in ("device", "machine", "torch_version", "cuda_version")]
    # Older measurements included contended and incorrect samples.
    if state.get("measurement_version") != 2 or state.get("hardware") != identity:
        state = {"measurement_version": 2, "hardware": identity, "passes": 0}
    arms_by_shape = state.setdefault("arms", {})
    plan = {}
    packed = benchmark_int2("cuda", repeats)
    receipt["int2_decode"] = packed
    results = [{"shape": "int2-64x4095", "config": "byte_table", "correct": packed["correct"],
                "speedup": packed["speedup"]}]
    if matmul_keys:
        results.extend(_matmul_samples(torch, matmul_keys, repeats, arms_by_shape, deadline))
    if diffusion_keys:
        results.extend(_diffusion_samples(torch, diffusion_keys, repeats, arms_by_shape, deadline))
    for result in results:
        shape_arms = arms_by_shape.setdefault(result["shape"], {})
        row = shape_arms.setdefault(result["config"], {})
        _observe(row, result.get("speedup", 0), result["correct"], receipt["measurement_valid"])
        result["count"] = row.get("count", 0)
        result["mean_speedup"] = row.get("mean_speedup", 0)
    for shape_key, shape_arms in arms_by_shape.items():
        eligible = [(name, row) for name, row in shape_arms.items()
                    if row.get("correct") and int(row.get("wins", 0)) >= MIN_ADOPT_SAMPLES
                    and float(row.get("mean_speedup", 0.0)) >= MIN_ADOPT_SPEEDUP]
        if eligible:
            name, row = max(eligible, key=lambda item: item[1]["mean_speedup"])
            plan[shape_key] = {"config": name, "mean_speedup": round(row["mean_speedup"], 4),
                               "samples": int(row["count"]), "updated_at": int(time.time()),
                               "adopted": False,
                               "gate": ("repeated correct uncontended wins >= "
                                        f"{MIN_ADOPT_SPEEDUP:.2f}x"),
                               "note": "advisory recommendation; not auto-applied"}
    state["passes"] = int(state.get("passes", 0)) + 1
    state["updated_at"] = int(time.time())
    _save_json(state_path, state)
    _save_json(plan_path, {"plan": plan, "updated_at": state["updated_at"],
                           "adopted": False, "ledger": ledger_name,
                           "gate": "advisory only: repeated measured wins; nothing auto-applied"})
    receipt.update({"ok": True, "results": results, "plan": plan,
                    "adopted": False, "gpu_after": _gpu_telemetry(),
                    "state": str(state_path), "plan_path": str(plan_path)})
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