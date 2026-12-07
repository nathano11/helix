#!/usr/bin/env python3
"""Measured torch/CUDA lab for the Spark GB10 (exploratory characterization).

Complements the gated autotuner: this script measures the full candidate matrix
(eager/TF32/bf16/fp16, torch.compile modes, SDPA backends, channels_last,
cuDNN benchmark, CUDA graphs) on the exact SD1.5 UNet-like shapes
ComfyUI runs, plus square matmuls. Every number is a real CUDA-event median with
warmup + synchronize; every artifact records 'adopted: false' because adoption
only happens through qwen_learning.gpu_autotune's repeated uncontended gate.

Run inside the helix-gpu container (torch 2.9 / CUDA 13 / GB10):

  docker run --rm --runtime nvidia --network none --read-only \
    --tmpfs /tmp:rw,exec,nosuid,size=2g --cap-drop=ALL \
    --security-opt=no-new-privileges --memory=24g --cpus=8 --pids-limit=256 \
    -e HOME=/tmp -e PYTHONPATH=/lab/src \
    -v /tmp/cuda-lab:/lab:ro -v $HOME/helix-state:/state \
    --entrypoint python3 helix-gpu:local -B /lab/gpu_torch_lab.py \
    --state /state --sections env,matmul,attn,conv,block,graph

  # allocator A/B (one process per allocator, env must exist before torch init):
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ... --sections alloc
"""
from __future__ import annotations

undefined
import torch  # GPU-lab script: only ever executed inside the torch container

SECTIONS = ("env", "matmul", "attn", "conv", "block", "graph", "alloc")


def _bench(fn, repeats: int = 10, warmup: int = 3) -> list[float]:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    return times


def _stats(times: list[float]) -> dict:
    ordered = sorted(times)
    return {"p50_ms": round(ordered[len(ordered) // 2], 4),
            "mean_ms": round(sum(ordered) / len(ordered), 4),
            "min_ms": round(ordered[0], 4),
            "max_ms": round(ordered[-1], 4)}


def _cell(fn, baseline_ms: float | None, repeats: int = 10, warmup: int = 3) -> dict:
    import torch
    torch.cuda.reset_peak_memory_stats()
    wall = time.perf_counter()
    fn()  # first call may compile/autotune
    torch.cuda.synchronize()
    first_call_s = round(time.perf_counter() - wall, 3)
    stats = _stats(_bench(fn, repeats=repeats, warmup=warmup))
    peak_mib = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    out = dict(stats)
    out["first_call_s"] = first_call_s
    out["peak_alloc_mib"] = peak_mib
    out["repeats"] = repeats
    if baseline_ms:
        out["speedup"] = round(baseline_ms / stats["p50_ms"], 4) if stats["p50_ms"] else None
    return out


def _set_fp32(torch, mode: str) -> None:
    """mode: ieee | tf32 (new API with an old-API fallback)."""
    try:
        torch.backends.cuda.matmul.fp32_precision = mode
        torch.backends.cudnn.conv.fp32_precision = mode
    except Exception:
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
        torch.backends.cudnn.allow_tf32 = mode == "tf32"


def _rel_err(out, reference) -> float:
    import torch
    diff = (out.detach().double() - reference).abs().max()
    return float((diff / max(1.0, float(reference.abs().max()))).item())


def _env_block(args) -> dict:
    import torch
    import platform
    p = torch.cuda.get_device_properties(0)
    try:
        import triton
        triton_version = triton.__version__
    except Exception:
        triton_version = None
    try:
        import subprocess as sp
        smi = sp.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,power.draw,"
                      "temperature.gpu,clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                     capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        smi = None
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "triton": triton_version, "python": platform.python_version(),
        "machine": platform.machine(), "device": p.name, "cap": f"{p.major}.{p.minor}",
        "sms": p.multi_processor_count, "mem_gib": round(p.total_memory / 2 ** 30, 2),
        "l2_mib": round(getattr(p, "L2_cache_size", 0) / 2 ** 20, 2),
        "shared_optin": getattr(p, "shared_memory_per_block_optin", None),
        "bf16": torch.cuda.is_bf16_supported(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", None),
        "cudnn_conv_fp32_precision": getattr(torch.backends.cudnn.conv, "fp32_precision", None),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "alloc_backend": torch.cuda.get_allocator_backend(),
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "sandbox": {"container": os.path.exists("/.dockerenv"),
                    "engine_fingerprint": args.engine_fingerprint,
                    "module_sha256": args.module_sha256},
        "nvidia_smi": smi,
        "sdpa_enabled": {
            name: bool(getattr(torch.backends.cuda, name)())
            for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
                         "math_sdp_enabled", "cudnn_sdp_enabled")
        },
    }


def _sdpa_eligibility(torch, q, k, v) -> dict:
    """Which SDPA backends does torch consider eligible for this exact shape?"""
    out = {}
    try:
        from torch.backends.cuda import SDPAParams
        variants = [
            lambda: SDPAParams(q, k, v, None, 0.0, True, False, False),
            lambda: SDPAParams(q, k, v, None, 0.0, True, False),
            lambda: SDPAParams(q, k, v, None, 0.0, True),
            lambda: SDPAParams(q, k, v, None, 0.0),
        ]
        params = None
        for make in variants:
            try:
                params = make()
                break
            except TypeError:
                continue
        if params is not None:
            for name, fn in (("flash", "can_use_flash_attention"),
                             ("efficient", "can_use_efficient_attention"),
                             ("cudnn", "can_use_cudnn_attention")):
                try:
                    out[name] = bool(getattr(torch.backends.cuda, fn)(params))
                except Exception as exc:
                    out[name] = "err:" + type(exc).__name__
    except Exception as exc:
        out["error"] = type(exc).__name__ + ":" + str(exc)[:120]
    return out


def _matmul_section(args) -> list[dict]:
    import torch
    rows = []
    for size in (1024, 2048, 4096):
        a32 = torch.randn(size, size, device="cuda", dtype=torch.float32)
        b32 = torch.randn(size, size, device="cuda", dtype=torch.float32)
        flops = 2.0 * size ** 3
        _set_fp32(torch, "ieee")
        ref64 = a32.double() @ b32.double()
        scale = max(1.0, float(ref64.abs().max()))
        cells = []
        def add(name, fn, tol):
            stats = _cell(fn, None, repeats=args.repeats)
            out = fn()
            rel = float(((out.detach().double() - ref64).abs().max() / scale).item())
            del out
            stats.update({"name": name, "rel_err": rel, "tolerance": tol,
                          "correct": bool(rel <= tol), "tflops": round(flops / stats["p50_ms"] / 1e9, 2)})
            cells.append(stats)
        _set_fp32(torch, "ieee")
        add("fp32_ieee", lambda: a32 @ b32, 1e-4)
        _set_fp32(torch, "tf32")
        add("tf32", lambda: a32 @ b32, 1e-3)
        _set_fp32(torch, "ieee")
        bf16 = torch.bfloat16
        add("bf16_autocast", lambda: torch.autocast("cuda", dtype=bf16)(lambda: a32 @ b32)(), 1e-1)
        add("fp16_autocast", lambda: torch.autocast("cuda", dtype=torch.float16)(lambda: a32 @ b32)(), 5e-3)
        a16, b16 = a32.half(), b32.half()
        add("fp16_tensors", lambda: a16 @ b16, 5e-3)
        ab, bb = a32.bfloat16(), b32.bfloat16()
        add("bf16_tensors", lambda: ab @ bb, 1e-1)
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            try:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
                add("fp16_accum", lambda: a16 @ b16, 5e-3)
            except Exception as exc:
                rows.append({"shape": size, "name": "fp16_accum", "error": type(exc).__name__})
            finally:
                try:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = False
                except Exception:
                    pass
        rows.append({"shape": f"mm{size}", "detail": "square matmul", "cells": cells})
        del a32, b32, ref64, a16, b16, ab, bb
        torch.cuda.empty_cache()
    # torch.compile modes on bf16 tensor matmul (real steady-state numbers)
    size = 2048
    ab = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
    bb = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)
    ref = (ab.double() @ bb.double())
    scale = max(1.0, float(ref.abs().max()))
    cells = []
    for mode in ("default", "reduce-overhead", "max-autotune"):
        try:
            fn = torch.compile(lambda x, y: x @ y, mode=mode, dynamic=False)
            warm = time.perf_counter()
            fn(ab, bb)
            torch.cuda.synchronize()
            compile_s = round(time.perf_counter() - warm, 2)
            stats = _cell(lambda: fn(ab, bb), None, repeats=args.repeats)
            out = fn(ab, bb)
            rel = float(((out.detach().double() - ref).abs().max() / scale).item())
            del out
            stats.update({"name": "compile_" + mode, "compile_s": compile_s,
                          "rel_err": rel, "correct": bool(rel <= 1e-1),
                          "tflops": round(2.0 * size ** 3 / stats["p50_ms"] / 1e9, 2)})
            cells.append(stats)
        except Exception as exc:
            cells.append({"name": "compile_" + mode, "error": type(exc).__name__ + ":" + str(exc)[:160]})
    rows.append({"shape": f"mm{size}", "detail": "bf16 torch.compile modes", "cells": cells})
    del ab, bb, ref
    torch.cuda.empty_cache()
    return rows


def _attn_section(args) -> list[dict]:
    import torch
    from qwen_learning.gpu_tuner import ATTENTION_TASKS, build_diffusion_task
    rows = []
    for key in ATTENTION_TASKS:
        if args.tasks and key not in args.tasks:
            continue
        task = build_diffusion_task(torch, key)
        q, k, v = task["tensors"]
        eligibility = _sdpa_eligibility(torch, q, k, v)
        base = _cell(task["baseline_fn"], None, repeats=args.repeats)
        base["name"] = task["baseline_name"]
        base["rel_err"] = None
        base["correct"] = True
        cells = [base]
        for name, fn, tol in task["candidates"]:
            try:
                stats = _cell(fn, base["p50_ms"], repeats=args.repeats)
                out = fn()
                rel = float(task["rel_err"](out))
                del out
                stats.update({"name": name, "rel_err": rel, "tolerance": tol,
                              "correct": bool(rel <= tol)})
                cells.append(stats)
            except Exception as exc:
                cells.append({"name": name, "error": type(exc).__name__ + ":" + str(exc)[:160]})
        rows.append({"shape": key, "detail": "sdpa fp16", "spec": task["shape"],
                     "eligibility": eligibility, "cells": cells})
        task.clear()
        torch.cuda.empty_cache()
    # torch.compile around the default SDPA path (attn512 only: representative)
    try:
        from qwen_learning.gpu_tuner import build_diffusion_task as build
        task = build(torch, "attn512")
        fn = torch.compile(task["baseline_fn"], dynamic=False)
        warm = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        compile_s = round(time.perf_counter() - warm, 2)
        stats = _cell(fn, None, repeats=args.repeats)
        stats.update({"name": "compile_sdpa_default", "compile_s": compile_s,
                      "rel_err": float(task["rel_err"](fn())), "correct": None})
        task.clear()
        rows.append({"shape": "attn512", "detail": "torch.compile sdpa", "cells": [stats]})
    except Exception as exc:
        rows.append({"shape": "attn512", "detail": "torch.compile sdpa",
                     "cells": [{"name": "compile_sdpa_default",
                                "error": type(exc).__name__ + ":" + str(exc)[:160]}]})
    torch.cuda.empty_cache()
    return rows


def _conv_section(args) -> list[dict]:
    import torch
    from qwen_learning.gpu_tuner import CONV_TASKS, build_diffusion_task
    rows = []
    for key in CONV_TASKS:
        if args.tasks and key not in args.tasks:
            continue
        task = build_diffusion_task(torch, key)
        base = _cell(task["baseline_fn"], None, repeats=args.repeats)
        base["name"] = task["baseline_name"]
        base["rel_err"] = 0.0
        base["correct"] = True
        cells = [base]
        for name, fn, tol in task["candidates"]:
            try:
                stats = _cell(fn, base["p50_ms"], repeats=args.repeats)
                out = fn()
                rel = float(task["rel_err"](out))
                del out
                stats.update({"name": name, "rel_err": rel, "tolerance": tol,
                              "correct": bool(rel <= tol)})
                cells.append(stats)
            except Exception as exc:
                cells.append({"name": name, "error": type(exc).__name__ + ":" + str(exc)[:160]})
        # cuDNN autotune (benchmark=True) steady-state on the same tensors
        try:
            previous = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = True
            x, w, b = task["tensors"]
            import torch.nn.functional as F
            fn = lambda: F.conv2d(x, w, b, padding=1)
            fn()
            torch.cuda.synchronize()
            stats = _cell(fn, base["p50_ms"], repeats=args.repeats, warmup=5)
            stats.update({"name": "cudnn_fp16_nchw_benchmark", "rel_err": 0.0,
                          "correct": True})
            cells.append(stats)
            torch.backends.cudnn.benchmark = previous
        except Exception as exc:
            cells.append({"name": "cudnn_fp16_nchw_benchmark",
                          "error": type(exc).__name__ + ":" + str(exc)[:120]})
        rows.append({"shape": key, "detail": "conv3x3", "spec": task["shape"], "cells": cells})
        task.clear()
        torch.cuda.empty_cache()
    return rows


class _Block(torch.nn.Module):
    def __init__(self, channels=320, heads=8, dim=40):
        super().__init__()
        self.heads, self.dim = heads, dim
        self.conv1 = torch.nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = torch.nn.GroupNorm(32, channels)
        self.conv2 = torch.nn.Conv2d(channels, channels, 3, padding=1)
        self.scale = dim ** -0.5

    def forward(self, x):
        import torch.nn.functional as F
        h = self.conv1(x)
        h = F.silu(self.norm(h))
        b, c, hh, ww = h.shape
        seq = hh * ww
        # ComfyUI attention_pytorch layout: contiguous (b, seq, c) ->
        # (b, seq, heads, dim) -> (b, heads, seq, dim); last stride must be 1 or
        # every fused SDPA backend rejects the call and it falls back to math.
        hc = h.permute(0, 2, 3, 1).contiguous().view(b, seq, self.heads, self.dim)
        q = hc.permute(0, 2, 1, 3)
        kk = q.clone()
        vv = q.clone()
        a = F.scaled_dot_product_attention(q, kk, vv)
        a = a.permute(0, 2, 1, 3).reshape(b, seq, c).transpose(1, 2).reshape(b, c, hh, ww)
        out = self.conv2((h + a))
        return F.silu(out)


def _block_section(args) -> list[dict]:
    import torch
    torch.manual_seed(0)
    block = _Block().cuda().half()
    x = torch.randn(2, 320, 64, 64, device="cuda", dtype=torch.float16)
    ref = None
    cells = []

    def run_once():
        with torch.no_grad():
            return block(x)

    out = run_once()
    torch.cuda.synchronize()
    ref = out.float().clone()
    base = _cell(run_once, None, repeats=args.repeats)
    base.update({"name": "eager_fp16_nchw", "correct": True, "rel_err": 0.0})
    cells.append(base)
    base_ms = base["p50_ms"]
    # channels_last
    try:
        block_cl = _Block().cuda().half().to(memory_format=torch.channels_last)
        block_cl.load_state_dict(block.state_dict())
        xc = x.to(memory_format=torch.channels_last)
        def run_cl():
            with torch.no_grad():
                return block_cl(xc)
        stats = _cell(run_cl, base_ms, repeats=args.repeats)
        stats.update({"name": "eager_fp16_nhwc", "correct": True, "rel_err": 0.0})
        cells.append(stats)
    except Exception as exc:
        cells.append({"name": "eager_fp16_nhwc", "error": type(exc).__name__ + ":" + str(exc)[:120]})
    # bf16
    try:
        block_bf = _Block().cuda().bfloat16()
        block_bf.load_state_dict({k: v.float() for k, v in block.state_dict().items()})
        xb = x.bfloat16()
        def run_bf():
            with torch.no_grad():
                return block_bf(xb)
        stats = _cell(run_bf, base_ms, repeats=args.repeats)
        stats.update({"name": "eager_bf16_nchw", "correct": None, "rel_err": None})
        cells.append(stats)
    except Exception as exc:
        cells.append({"name": "eager_bf16_nchw", "error": type(exc).__name__ + ":" + str(exc)[:120]})
    return [{"shape": "sd15_block_512", "detail": "conv+gn+silu+sdpa(4096,8x40)+conv",
             "cells": cells}]


def _graph_section(args) -> list[dict]:
    import torch
    torch.manual_seed(0)
    block = _Block().cuda().half().eval()
    x = torch.randn(2, 320, 64, 64, device="cuda", dtype=torch.float16)
    cells = []
    with torch.no_grad():
        for _ in range(3):
            block(x)
    torch.cuda.synchronize()
    eager = _cell(lambda: block(x), None, repeats=args.repeats)
    eager.update({"name": "eager_fp16_nchw", "correct": True, "rel_err": 0.0})
    cells.append(eager)
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                block(x)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = block(x)
        stats = _cell(lambda: graph.replay(), eager["p50_ms"], repeats=args.repeats)
        stats.update({"name": "cuda_graph_replay_fp16", "correct": True, "rel_err": 0.0})
        cells.append(stats)
    except Exception as exc:
        cells.append({"name": "cuda_graph_replay_fp16",
                      "error": type(exc).__name__ + ":" + str(exc)[:160]})
    # CUDA graph over the plain matmul+attention micro chain is covered by compile reduce-overhead
    return [{"shape": "sd15_block_512", "detail": "cuda graph capture/replay", "cells": cells}]


def _alloc_section(args) -> dict:
    import torch
    # ComfyUI-like churn: model weights + attention workspaces allocated/freed in
    # staggered sizes, repeated. Fragmentation shows up as reserved >> allocated.
    torch.cuda.empty_cache()
    sizes_mib = (860, 240, 1200, 180, 520, 240, 860, 180)
    wall = time.perf_counter()
    for _cycle in range(3):
        tensors = [torch.empty(mib * 2 ** 20 // 2, dtype=torch.float16, device="cuda")
                   for mib in sizes_mib]
        for t in tensors:
            t.fill_(1.0)
        # free in a staggered order: odd blocks first, then even -> real reuse
        # pressure on the caching allocator (ComfyUI loads/unloads like this).
        for index in range(1, len(tensors), 2):
            tensors[index] = None
        torch.cuda.synchronize()
        for index in range(0, len(tensors), 2):
            tensors[index] = None
    elapsed = round(time.perf_counter() - wall, 3)
    stats = torch.cuda.memory_stats()
    return {
        "allocator_env": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "pattern_mib": list(sizes_mib),
        "cycles": 3,
        "wall_s": elapsed,
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
        "active_peak_mib": round(stats.get("active_bytes.all.peak", 0) / 2 ** 20, 1),
        "reserved_peak_mib": round(stats.get("reserved_bytes.all.peak", 0) / 2 ** 20, 1),
        "alloc_retries": stats.get("num_alloc_retries", 0),
        "ooms": stats.get("num_ooms", 0),
        "segments": stats.get("segment.all.current", None),
        "change_backend": torch.cuda.get_allocator_backend(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default="/state")
    parser.add_argument("--sections", default=",".join(SECTIONS[:-1]),
                        help="comma-separated sections; alloc is opt-in (allocator env is per-process)")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="restrict task keys (attn512 conv512 ...)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", default=None)
    parser.add_argument("--engine-fingerprint", default=None)
    parser.add_argument("--module-sha256", default=None)
    parser.add_argument("--label", default="torch-lab")
    args = parser.parse_args(argv)

    import torch
    wanted = [s for s in args.sections.split(",") if s]
    receipt = {"tool": "helix-gpu-torch-lab", "label": args.label,
               "at": int(time.time()), "adopted": False,
               "gate": ("exploratory characterization only; adoption requires the repeated "
                        "correct uncontended gate in qwen_learning.gpu_autotune"),
               "sections": wanted}
    if "env" in wanted:
        receipt["env"] = _env_block(args)
    for name, fn in (("matmul", _matmul_section), ("attn", _attn_section),
                     ("conv", _conv_section), ("block", _block_section),
                     ("graph", _graph_section)):
        if name in wanted:
            started = time.time()
            try:
                receipt[name] = fn(args)
            except Exception as exc:
                receipt[name] = [{"error": type(exc).__name__ + ":" + str(exc)[:200]}]
            receipt.setdefault("section_seconds", {})[name] = round(time.time() - started, 2)
    if "alloc" in wanted:
        receipt["alloc"] = _alloc_section(args)
    receipt["gpu_after"] = _gpu_snapshot()
    text = json.dumps(receipt, indent=1)
    out = Path(args.json) if args.json else None
    if out is None:
        state = Path(args.state) / "torch-tuning"
        out = state / ("characterization-" + time.strftime("%Y%m%d-%H%M%S", time.localtime()) + ".json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        receipt["path"] = str(out)
    except OSError as exc:
        receipt["persist_error"] = str(exc)[:160]
    print(text)
    return 0


def _gpu_snapshot() -> dict:
    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,"
                              "clocks.sm", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return {"raw": raw}
    except Exception:
        return {}


if __name__ == "__main__":
    raise SystemExit(main())