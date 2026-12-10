"""Wave 40B: Real-Model Per-Op `cuda.Event` Bottleneck Profiler (`Qwen4DecodeOpProfiler`)
& Drop-In Compiled Zero-Python Blackwell `.cubin` Decoder Block
(`Qwen4CompiledDecodeBlock` + `Qwen4CubinLayerCompiler`).

Bridges real `Qwen4MoeForCausalLM` / `Qwen4E8NativeRuntime` decode execution from
PyTorch-eager wrapper overhead (`~44–52 tok/s`, `~20 ms/tok`) toward Wave 39A's
40-layer `.cubin` hot-loop roofline (`2.456 ms/tok`, `~407 tok/s`) with **0.000%
IQ loss** via three tightly integrated subsystems:

1. **Exact Per-Op `cuda.Event` Bottleneck Profiler (`Qwen4DecodeOpProfiler`):**
   - Attaches non-intrusive forward pre/post GPU event hooks (`torch.cuda.Event`
     on CUDA with ZERO mid-step host syncs; `time.perf_counter_ns` on CPU) to any
     `Qwen4MoeForCausalLM` or `Qwen4E8NativeRuntime`.
   - Uses a call-stack nesting tracker to separate **exclusive** vs **inclusive**
     `us/tok` across all 12 canonical Qwen4 decode ops without double-counting:
       `hc_rmsnorm`, `deltanet_step`, `full_attn_qkv_rope_sdpa`, `moe_router`,
       `moe_hero`, `moe_warm`, `moe_cold`, `shared_expert`, `hc_residual`,
       `ple_embed`, `lm_head`, and `sampler`.
   - Computes exact **Amdahl wall-clock gain** (both standalone and cumulative)
     for every Wave 37–39 `.cubin` swap.

2. **Drop-In Compiled Zero-Python Decoder Block (`Qwen4CompiledDecodeBlock`):**
   - Genuine `torch.nn.Module` (constructed lazily so module import pulls ZERO
     `torch`/`triton`/`numpy`!) that wraps any existing `Qwen4MoeTextDecoderLayer`
     with **ZERO weight duplication** (`data_ptr()` verified identical to the
     original layer parameters/buffers!).
   - Transparently delegates `T > 1` / `B > 1` prefill or batched steps to the
     wrapped original layer, while executing `B = 1` `CUDAGraph`-capturable decode
     through our fused Blackwell `.cubin` supergraph pipeline:
       * Wave 38A PDL `hlx_fused_hc_norm_router_topk_f32` (4-stream HC RMSNorm +
         stream-mix + MoE Router GEMV + Softmax + Top-K + Tier LUT in ONE launch).
       * Wave 37A `.hlxb` superoptimized `hlx_evo_deltanet_step_f32` (30 DeltaNet
         layers) / Wave 35A `hlx_fused_qk_rope_kv_scatter_f32` + Wave 39E
         `hlx_flash_decode_fp8_kv_f32` (10 Full-Attn layers).
       * Wave 37F/38C `3.41 TB/s` `BlackwellLUTTensorCoreEngine` (Cold MoE LUT-2Bit)
         + Wave 37A `.hlxb` `hlx_evo_fp8_splitk_gemv_f32` (Warm/Hero/Shared FP8).
       * Wave 38A PDL `hlx_fused_swiglu_down_residual_f32` (SMEM ping-pong SwiGLU
         + weighted Top-K scatter-accumulate + shared expert add + 4-stream HC
         gated residual writeback in ONE launch).

3. **Strict Fail-Closed Parity Gate (`Qwen4CubinLayerCompiler` / `compile_decoder_layers`):**
   - Clones calibration states and compares every candidate `Qwen4CompiledDecodeBlock`
     against its original `Qwen4MoeTextDecoderLayer` across multi-step decode
     BEFORE swapping any layer in-place.
   - Enforces `max_abs_err <= 1e-4` on outputs AND recurrent/KV states plus
     `weight_bytes_duplicated == 0` — falling back cleanly per-layer if any exotic
     shape/dtype/activation does not satisfy parity (`0.000%` IQ loss!).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np
    import torch

# =============================================================================
# Constants & Canonical Profiler / Compiler Defaults (Zero Heavy Imports)
# =============================================================================
VERSION: str = "wave40b-blackwell-fused-mlp-deltanet-supergraph-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

DEFAULT_PARITY_TOL: float = 1e-4
DEFAULT_BENCH_VRAM_BUDGET_BYTES: int = 12 * 1024 * 1024  # Strictly < 12 MB VRAM guard

CANONICAL_DECODE_OPS: tuple[str, ...] = (
    "hc_rmsnorm",
    "deltanet_step",
    "full_attn_qkv_rope_sdpa",
    "moe_router",
    "moe_hero",
    "moe_warm",
    "moe_cold",
    "shared_expert",
    "hc_residual",
    "ple_embed",
    "lm_head",
    "sampler",
)
_CANONICAL_OP_SET: frozenset[str] = frozenset(CANONICAL_DECODE_OPS)

LAYER_KIND_DELTANET: str = "deltanet"
LAYER_KIND_FULL_ATTN: str = "full_attn"
LAYER_KIND_UNKNOWN: str = "unknown"

TIER_ID_FP8: int = 0
TIER_ID_NVFP4: int = 1
TIER_ID_E8: int = 2

# Default Amdahl kernel swap specifications grounded in Wave 35A-39E RTX 5090 measurements
@dataclass(frozen=True)
class _CubinSwapSpec:
    swap_id: str
    label: str
    wave: str
    kernel_names: tuple[str, ...]
    target_ops: tuple[str, ...]
    default_speedup_x: float


DEFAULT_CUBIN_SWAP_SPECS: tuple[_CubinSwapSpec, ...] = (
    _CubinSwapSpec(
        swap_id="wave38a_hc_norm_router_topk",
        label="Wave 38A PDL HC-RMSNorm + StreamMix + MoE Router Top-K",
        wave="Wave 38A",
        kernel_names=("hlx_fused_hc_norm_router_topk_f32",),
        target_ops=("hc_rmsnorm", "moe_router"),
        default_speedup_x=6.5,
    ),
    _CubinSwapSpec(
        swap_id="wave37a_evo_deltanet_step",
        label="Wave 37A .hlxb Superoptimized DeltaNet Recurrence (30L)",
        wave="Wave 37A",
        kernel_names=("hlx_evo_deltanet_step_f32",),
        target_ops=("deltanet_step",),
        default_speedup_x=5.2,
    ),
    _CubinSwapSpec(
        swap_id="wave35a_39e_full_attn_fp8_kv",
        label="Wave 35A QK-RoPE-KV Scatter + Wave 39E FP8 Flash-Decode (10L)",
        wave="Wave 35A+39E",
        kernel_names=("hlx_fused_qk_rope_kv_scatter_f32", "hlx_flash_decode_fp8_kv_f32"),
        target_ops=("full_attn_qkv_rope_sdpa",),
        default_speedup_x=4.8,
    ),
    _CubinSwapSpec(
        swap_id="wave37f_38c_lut2_cold_moe",
        label="Wave 37F/38C 3.41 TB/s LUT-2Bit Cold MoE Engine",
        wave="Wave 37F+38C",
        kernel_names=("hlx_lut2bit_shfl_f16x2_gemv_f32",),
        target_ops=("moe_cold",),
        default_speedup_x=5.5,
    ),
    _CubinSwapSpec(
        swap_id="wave37a_evo_fp8_splitk_warm_hero_shared",
        label="Wave 37A .hlxb FP8 Split-K GEMV (Hero/Warm/Shared/LM-Head)",
        wave="Wave 37A",
        kernel_names=("hlx_evo_fp8_splitk_gemv_f32",),
        target_ops=("moe_hero", "moe_warm", "shared_expert", "lm_head"),
        default_speedup_x=3.4,
    ),
    _CubinSwapSpec(
        swap_id="wave38a_swiglu_down_residual",
        label="Wave 38A PDL SwiGLU + DownProj + 4-Stream HC Residual",
        wave="Wave 38A",
        kernel_names=("hlx_fused_swiglu_down_residual_f32",),
        target_ops=("hc_residual",),
        default_speedup_x=5.8,
    ),
    _CubinSwapSpec(
        swap_id="wave39d_gpu_ple_gather",
        label="Wave 39D Zero-Sync GPU PLE Gather (.cubin)",
        wave="Wave 39D",
        kernel_names=("hlx_gpu_ple_gather_f16",),
        target_ops=("ple_embed",),
        default_speedup_x=18.0,
    ),
    _CubinSwapSpec(
        swap_id="wave38f_gpu_sampler_burst8",
        label="Wave 38F Zero-Sync Burst-8 GPU Sampler (.cubin)",
        wave="Wave 38F",
        kernel_names=("hlx_fused_reppen_argmax_stop_f32",),
        target_ops=("sampler",),
        default_speedup_x=8.0,
    ),
)


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================
class SupergraphCompilerError(RuntimeError):
    """Base error for Wave 40B `Qwen4CubinLayerCompiler` / `Qwen4CompiledDecodeBlock`."""


class LayerParityViolationError(SupergraphCompilerError):
    """Raised when a compiled block exceeds the fail-closed `1e-4` parity gate."""


class SupergraphAddressDriftError(SupergraphCompilerError):
    """Raised when any static scratchpad buffer `data_ptr()` mutates across capture/replay."""


class SupergraphVRAMBudgetError(SupergraphCompilerError):
    """Raised when a micro-benchmark or fixture exceeds its strict VRAM budget."""


# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor or module call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first numerical array call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _cuda_runtime_usable() -> bool:
    from .hlx_blackwell_cubin_engine import is_cuda_visible_env_enabled

    if not is_cuda_visible_env_enabled():
        return False
    torch = _get_torch()
    return bool(torch.cuda.is_available())


def _is_nn_module(obj: Any) -> bool:
    t_mod = sys.modules.get("torch")
    if t_mod is None:
        return False
    return isinstance(obj, t_mod.nn.Module)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# =============================================================================
# Section 1: Exact Per-Op `cuda.Event` Bottleneck Profiler (`Qwen4DecodeOpProfiler`)
# =============================================================================
@dataclass
class OpTimingSummary:
    """Per-operation exclusive & inclusive latency summary (in microseconds/token)."""

    op_name: str
    total_us: float = 0.0
    inclusive_us: float = 0.0
    min_us: float = 0.0
    max_us: float = 0.0
    p50_us: float = 0.0
    p95_us: float = 0.0
    calls_per_tok: float = 0.0
    share_of_total: float = 0.0
    layer_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "total_us": round(float(self.total_us), 4),
            "inclusive_us": round(float(self.inclusive_us), 4),
            "min_us": round(float(self.min_us), 4),
            "max_us": round(float(self.max_us), 4),
            "p50_us": round(float(self.p50_us), 4),
            "p95_us": round(float(self.p95_us), 4),
            "calls_per_tok": round(float(self.calls_per_tok), 3),
            "share_of_total": round(float(self.share_of_total), 6),
            "layer_count": int(self.layer_count),
        }


@dataclass
class AmdahlSwapEstimate:
    """Exact Amdahl's Law wall-clock projection for one Wave 37-39 `.cubin` swap."""

    swap_id: str
    label: str
    wave: str
    kernel_names: tuple[str, ...]
    target_ops: tuple[str, ...]
    covered_us_per_tok: float
    covered_fraction: float
    expected_kernel_speedup_x: float
    wall_clock_saved_us: float
    standalone_total_us: float
    standalone_speedup_x: float
    standalone_tok_per_s: float
    cumulative_saved_us: float
    cumulative_total_us: float
    cumulative_speedup_x: float
    cumulative_tok_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "swap_id": self.swap_id,
            "label": self.label,
            "wave": self.wave,
            "kernel_names": list(self.kernel_names),
            "target_ops": list(self.target_ops),
            "covered_us_per_tok": round(float(self.covered_us_per_tok), 4),
            "covered_fraction": round(float(self.covered_fraction), 6),
            "expected_kernel_speedup_x": round(float(self.expected_kernel_speedup_x), 3),
            "wall_clock_saved_us": round(float(self.wall_clock_saved_us), 4),
            "standalone_total_us": round(float(self.standalone_total_us), 4),
            "standalone_speedup_x": round(float(self.standalone_speedup_x), 4),
            "standalone_tok_per_s": round(float(self.standalone_tok_per_s), 2),
            "cumulative_saved_us": round(float(self.cumulative_saved_us), 4),
            "cumulative_total_us": round(float(self.cumulative_total_us), 4),
            "cumulative_speedup_x": round(float(self.cumulative_speedup_x), 4),
            "cumulative_tok_per_s": round(float(self.cumulative_tok_per_s), 2),
        }


@dataclass
class DecodeProfileReport:
    """Complete per-op decode profile and Wave 37-39 Amdahl swap projection."""

    tokens_profiled: int
    warmup_tokens_skipped: int
    timing_backend: str
    wall_us_per_tok: float
    sum_ops_us_per_tok: float
    unaccounted_overhead_us_per_tok: float
    baseline_tok_per_s: float
    ops: dict[str, OpTimingSummary]
    per_layer_us: dict[int, dict[str, float]]
    amdahl_swaps: list[AmdahlSwapEstimate]
    projected_compiled_us_per_tok: float
    projected_compiled_tok_per_s: float
    projected_total_speedup_x: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "tokens_profiled": int(self.tokens_profiled),
            "warmup_tokens_skipped": int(self.warmup_tokens_skipped),
            "timing_backend": str(self.timing_backend),
            "wall_us_per_tok": round(float(self.wall_us_per_tok), 4),
            "sum_ops_us_per_tok": round(float(self.sum_ops_us_per_tok), 4),
            "unaccounted_overhead_us_per_tok": round(float(self.unaccounted_overhead_us_per_tok), 4),
            "baseline_tok_per_s": round(float(self.baseline_tok_per_s), 2),
            "ops": {k: v.to_dict() for k, v in self.ops.items()},
            "per_layer_us": {
                str(li): {ok: round(float(ov), 4) for ok, ov in omap.items()}
                for li, omap in sorted(self.per_layer_us.items())
            },
            "amdahl_swaps": [s.to_dict() for s in self.amdahl_swaps],
            "projected_compiled_us_per_tok": round(float(self.projected_compiled_us_per_tok), 4),
            "projected_compiled_tok_per_s": round(float(self.projected_compiled_tok_per_s), 2),
            "projected_total_speedup_x": round(float(self.projected_total_speedup_x), 4),
        }

    def format_table(self) -> str:
        """Render a compact ASCII/Markdown bottleneck & Amdahl projection table."""
        lines = [
            f"Qwen4 Decode Bottleneck Profile ({self.timing_backend}, {self.tokens_profiled} toks)",
            f"Wall: {self.wall_us_per_tok:.1f} us/tok ({self.baseline_tok_per_s:.1f} tok/s) | "
            f"Sum Ops: {self.sum_ops_us_per_tok:.1f} us/tok | "
            f"Overhead: {self.unaccounted_overhead_us_per_tok:.1f} us/tok",
            "-" * 78,
            f"{'Op Bucket':<26} {'Excl us':>10} {'Incl us':>10} {'Share %':>8} {'Calls':>7}",
        ]
        for op_name in CANONICAL_DECODE_OPS:
            s = self.ops[op_name]
            lines.append(
                f"{op_name:<26} {s.total_us:>10.2f} {s.inclusive_us:>10.2f} "
                f"{s.share_of_total * 100.0:>7.2f}% {s.calls_per_tok:>7.1f}"
            )
        lines.append("-" * 78)
        lines.append("Amdahl Wall-Clock Gain by Wave 37-39 .cubin Swap (ordered by standalone gain):")
        for sw in self.amdahl_swaps:
            lines.append(
                f"  [{sw.wave:<11}] {sw.swap_id:<40} "
                f"save={sw.wall_clock_saved_us:>8.1f} us "
                f"({sw.standalone_speedup_x:.2f}x solo -> {sw.cumulative_speedup_x:.2f}x cum, "
                f"{sw.cumulative_tok_per_s:.1f} tok/s)"
            )
        lines.append(
            f"Projected Combined: {self.projected_compiled_us_per_tok:.1f} us/tok "
            f"({self.projected_compiled_tok_per_s:.1f} tok/s, {self.projected_total_speedup_x:.2f}x)"
        )
        return "\n".join(lines)


def compute_amdahl_report(
    op_us: Mapping[str, float],
    *,
    wall_us_per_tok: float | None = None,
    swap_speedup_overrides: Mapping[str, float] | None = None,
) -> tuple[list[AmdahlSwapEstimate], float, float, float]:
    """Compute exact standalone and cumulative Amdahl wall-clock gains for Wave 37-39 swaps.

    Returns `(swaps, projected_compiled_us, projected_tok_per_s, projected_speedup_x)`.
    """
    overrides = dict(swap_speedup_overrides or {})
    clean_ops: dict[str, float] = {
        op: max(0.0, float(op_us.get(op, 0.0))) for op in CANONICAL_DECODE_OPS
    }
    sum_ops = sum(clean_ops.values())
    total_wall = float(wall_us_per_tok) if (wall_us_per_tok is not None and wall_us_per_tok > 0.0) else sum_ops
    if total_wall <= 0.0:
        empty_swaps: list[AmdahlSwapEstimate] = []
        for spec in DEFAULT_CUBIN_SWAP_SPECS:
            spd = max(1.0, float(overrides.get(spec.swap_id, spec.default_speedup_x)))
            empty_swaps.append(
                AmdahlSwapEstimate(
                    swap_id=spec.swap_id,
                    label=spec.label,
                    wave=spec.wave,
                    kernel_names=spec.kernel_names,
                    target_ops=spec.target_ops,
                    covered_us_per_tok=0.0,
                    covered_fraction=0.0,
                    expected_kernel_speedup_x=spd,
                    wall_clock_saved_us=0.0,
                    standalone_total_us=0.0,
                    standalone_speedup_x=1.0,
                    standalone_tok_per_s=0.0,
                    cumulative_saved_us=0.0,
                    cumulative_total_us=0.0,
                    cumulative_speedup_x=1.0,
                    cumulative_tok_per_s=0.0,
                )
            )
        return empty_swaps, 0.0, 0.0, 1.0

    # First pass: standalone Amdahl calculations per swap
    staged: list[tuple[_CubinSwapSpec, float, float, float, float, float, float]] = []
    for spec in DEFAULT_CUBIN_SWAP_SPECS:
        spd = max(1.0, float(overrides.get(spec.swap_id, spec.default_speedup_x)))
        covered = sum(clean_ops.get(op, 0.0) for op in spec.target_ops)
        cov_frac = min(1.0, covered / total_wall)
        saved = covered * (1.0 - 1.0 / spd)
        solo_total = max(1e-9, total_wall - saved)
        solo_spd = total_wall / solo_total
        solo_tps = 1e6 / solo_total
        staged.append((spec, spd, covered, cov_frac, saved, solo_total, solo_spd, solo_tps))

    # Order greedily by highest standalone wall-clock savings (deterministic tiebreak by swap_id)
    staged.sort(key=lambda item: (-item[4], item[0].swap_id))

    # Second pass: cumulative Amdahl without double-reducing any op bucket
    cur_op_us = dict(clean_ops)
    total_saved = 0.0
    results: list[AmdahlSwapEstimate] = []
    for spec, spd, covered, cov_frac, solo_saved, solo_total, solo_spd, solo_tps in staged:
        step_saved = 0.0
        for op in spec.target_ops:
            cur_val = cur_op_us.get(op, 0.0)
            if cur_val > 0.0 and spd > 1.0:
                delta = cur_val * (1.0 - 1.0 / spd)
                cur_op_us[op] = cur_val - delta
                step_saved += delta
        total_saved += step_saved
        cum_total = max(1e-9, total_wall - total_saved)
        cum_spd = total_wall / cum_total
        cum_tps = 1e6 / cum_total
        results.append(
            AmdahlSwapEstimate(
                swap_id=spec.swap_id,
                label=spec.label,
                wave=spec.wave,
                kernel_names=spec.kernel_names,
                target_ops=spec.target_ops,
                covered_us_per_tok=covered,
                covered_fraction=cov_frac,
                expected_kernel_speedup_x=spd,
                wall_clock_saved_us=solo_saved,
                standalone_total_us=solo_total,
                standalone_speedup_x=solo_spd,
                standalone_tok_per_s=solo_tps,
                cumulative_saved_us=total_saved,
                cumulative_total_us=cum_total,
                cumulative_speedup_x=cum_spd,
                cumulative_tok_per_s=cum_tps,
            )
        )

    proj_us = max(1e-9, total_wall - total_saved)
    proj_tps = 1e6 / proj_us
    proj_spd = total_wall / proj_us
    return results, proj_us, proj_tps, proj_spd


@dataclass
class _TimedFrame:
    bucket: str
    layer_idx: int | None
    module_name: str
    use_cuda: bool
    start_evt: Any = None
    end_evt: Any = None
    start_ns: int = 0
    end_ns: int = 0
    parent: "_TimedFrame | None" = None
    children: list["_TimedFrame"] = field(default_factory=list)
    inclusive_us: float = 0.0
    exclusive_us: float = 0.0
    # Deferred zero-sync MoE tier attribution payload (resolved ONLY after step sync!)
    moe_module: Any = None
    moe_stats_before: dict[str, int] | None = None
    moe_topk_ref: Any = None


def _extract_layer_index_from_name(mod_name: str) -> int | None:
    parts = mod_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and (i + 1) < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _resolve_model_from_target(target: Any) -> tuple[Any, Any | None]:
    """Return `(nn_module_model, optional_runtime)` from a model or `Qwen4E8NativeRuntime`."""
    if _is_nn_module(target):
        return target, None
    inner = getattr(target, "model", None)
    if inner is not None and _is_nn_module(inner):
        return inner, target
    raise TypeError(
        f"Expected an nn.Module (e.g. Qwen4MoeForCausalLM) or Qwen4E8NativeRuntime, got {type(target).__name__}"
    )


def _snapshot_moe_dispatch_stats(mod: Any) -> dict[str, int] | None:
    stats = getattr(mod, "dispatch_stats", None)
    if isinstance(stats, Mapping):
        return {str(k): int(v) for k, v in stats.items() if isinstance(v, (int, float))}
    return None


def _resolve_moe_tier_fractions(
    frame: _TimedFrame,
    fallback_weights: Mapping[str, float],
) -> tuple[float, float, float]:
    """Compute `(hero_frac, warm_frac, cold_frac)` summing to 1.0 after step synchronization."""
    mod = frame.moe_module
    # 1. Exact `Qwen4CompressedE8Experts.dispatch_stats` delta if available
    if mod is not None and frame.moe_stats_before is not None:
        after = _snapshot_moe_dispatch_stats(mod)
        if after is not None:
            hero_d = 0
            warm_d = 0
            cold_d = 0
            for k, v_after in after.items():
                delta = max(0, int(v_after) - int(frame.moe_stats_before.get(k, 0)))
                if delta <= 0:
                    continue
                kl = k.lower()
                if "hero" in kl:
                    hero_d += delta
                elif "warm" in kl:
                    warm_d += delta
                elif "cold" in kl:
                    cold_d += delta
            tot = hero_d + warm_d + cold_d
            if tot > 0:
                return (hero_d / tot, warm_d / tot, cold_d / tot)

    # 2. Explicit `tier_lut` / `_mixed_tier_lut` / tier dicts + captured `top_k_index` tensor
    if mod is not None and frame.moe_topk_ref is not None:
        topk = frame.moe_topk_ref
        try:
            eids = topk.detach().to(device="cpu").reshape(-1).tolist()
        except Exception:
            eids = []
        if eids:
            tier_lut = (
                getattr(mod, "tier_lut", None)
                if getattr(mod, "tier_lut", None) is not None
                else getattr(mod, "_mixed_tier_lut", None)
            )
            if tier_lut is not None:
                try:
                    lut_list = tier_lut.detach().to(device="cpu").reshape(-1).tolist()
                    hero_c = sum(1 for e in eids if 0 <= int(e) < len(lut_list) and int(lut_list[int(e)]) == TIER_ID_FP8)
                    warm_c = sum(1 for e in eids if 0 <= int(e) < len(lut_list) and int(lut_list[int(e)]) == TIER_ID_NVFP4)
                    cold_c = sum(1 for e in eids if 0 <= int(e) < len(lut_list) and int(lut_list[int(e)]) == TIER_ID_E8)
                    tot = hero_c + warm_c + cold_c
                    if tot > 0:
                        return (hero_c / tot, warm_c / tot, cold_c / tot)
                except Exception:
                    pass
            hero_set = set((getattr(mod, "hero_up", None) or {}).keys())
            warm_set = set((getattr(mod, "warm_up", None) or {}).keys())
            cold_set = set(getattr(mod, "_cold_lut2_eids", ()) or ())
            if hero_set or warm_set or cold_set:
                hero_c = sum(1 for e in eids if int(e) in hero_set)
                warm_c = sum(1 for e in eids if int(e) in warm_set)
                cold_c = len(eids) - hero_c - warm_c
                tot = max(1, len(eids))
                return (hero_c / tot, warm_c / tot, cold_c / tot)

    # 3. Fallback weights (e.g., dense uniform Qwen4MoeTextExperts without tier split)
    hf = max(0.0, float(fallback_weights.get("moe_hero", 0.0)))
    wf = max(0.0, float(fallback_weights.get("moe_warm", 0.0)))
    cf = max(0.0, float(fallback_weights.get("moe_cold", 1.0)))
    s = hf + wf + cf
    if s <= 0.0:
        return (0.0, 0.0, 1.0)
    return (hf / s, wf / s, cf / s)


class Qwen4DecodeOpProfiler:
    """Non-intrusive per-submodule `cuda.Event` / CPU bottleneck profiler for Qwen4 models.

    Measures exact exclusive & inclusive `us/tok` across all 12 canonical decode ops
    (`hc_rmsnorm`, `deltanet_step`, `full_attn_qkv_rope_sdpa`, `moe_router`, `moe_hero`,
    `moe_warm`, `moe_cold`, `shared_expert`, `hc_residual`, `ple_embed`, `lm_head`,
    `sampler`) with ZERO mid-step CUDA syncs, and computes exact Amdahl wall-clock gain
    for every Wave 37–39 `.cubin` swap.
    """

    def __init__(
        self,
        target: Any,
        *,
        use_cuda_events: bool | None = None,
        warmup_tokens: int = 0,
        swap_speedup_overrides: Mapping[str, float] | None = None,
        tier_weights_fallback: Mapping[str, float] | None = None,
    ) -> None:
        torch = _get_torch()
        self.model, self.runtime = _resolve_model_from_target(target)
        self.warmup_tokens: int = max(0, int(warmup_tokens))
        self.swap_speedup_overrides: dict[str, float] = dict(swap_speedup_overrides or {})
        self.tier_weights_fallback: dict[str, float] = dict(
            tier_weights_fallback
            if tier_weights_fallback is not None
            else {"moe_hero": 0.125, "moe_warm": 0.25, "moe_cold": 0.625}
        )

        # Infer whether model resides on CUDA
        model_on_cuda = False
        for p in self.model.parameters():
            if p.is_cuda:
                model_on_cuda = True
                break
        if not model_on_cuda:
            for b in self.model.buffers():
                if b.is_cuda:
                    model_on_cuda = True
                    break
        if use_cuda_events is None:
            self.use_cuda_events: bool = bool(model_on_cuda and _cuda_runtime_usable())
        else:
            self.use_cuda_events = bool(use_cuda_events and _cuda_runtime_usable())

        self._handles: list[Any] = []
        self._attached: bool = False
        self._hooked_modules: dict[str, str] = {}  # module_name -> bucket
        self._layer_buckets: dict[str, set[int]] = {op: set() for op in CANONICAL_DECODE_OPS}

        # Active step recording state
        self._in_step: bool = False
        self._step_wall_start_evt: Any = None
        self._step_wall_end_evt: Any = None
        self._step_wall_start_ns: int = 0
        self._step_wall_end_ns: int = 0
        self._step_frames: list[_TimedFrame] = []
        self._active_stack: list[_TimedFrame] = []

        # Completed token records
        self._steps_seen: int = 0
        self._warmup_skipped: int = 0
        self._recorded_wall_us: list[float] = []
        self._recorded_op_excl_us: dict[str, list[float]] = {op: [] for op in CANONICAL_DECODE_OPS}
        self._recorded_op_incl_us: dict[str, list[float]] = {op: [] for op in CANONICAL_DECODE_OPS}
        self._recorded_op_calls: dict[str, list[int]] = {op: [] for op in CANONICAL_DECODE_OPS}
        self._recorded_layer_us: dict[int, dict[str, list[float]]] = {}
        self._lock = threading.RLock()

        # Keep torch referenced cleanly
        self._torch = torch

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def hooked_modules(self) -> dict[str, str]:
        return dict(self._hooked_modules)

    def reset(self) -> None:
        """Clear all accumulated per-token measurements while keeping hooks attached."""
        with self._lock:
            self._steps_seen = 0
            self._warmup_skipped = 0
            self._recorded_wall_us.clear()
            for op in CANONICAL_DECODE_OPS:
                self._recorded_op_excl_us[op].clear()
                self._recorded_op_incl_us[op].clear()
                self._recorded_op_calls[op].clear()
            self._recorded_layer_us.clear()
            self._step_frames.clear()
            self._active_stack.clear()

    def _classify_module(self, name: str, mod: Any) -> str | None:
        """Map a submodule of `Qwen4MoeForCausalLM` to its canonical timing bucket."""
        if not name:
            return None
        parts = name.split(".")
        leaf = parts[-1]
        cls_name = type(mod).__name__

        # Skip internals inside already-compiled blocks (compiled blocks report directly!)
        if ".orig_layer" in name:
            return None

        # Compiled decode block acts as a layer container if present
        if isinstance(mod, Qwen4CompiledDecodeBlock):
            return "hc_residual"

        # 1. Hyper-Connections RMSNorm vs HC stream-mix/residual
        if leaf == "hc_norm" or ("hyper_connection" in name and "norm" in leaf):
            return "hc_rmsnorm"
        if leaf in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):
            return "hc_residual"
        if cls_name == "Qwen4MoeTextGatedResidual":
            return "hc_residual"

        # 2. Sequence mixers: DeltaNet (30L) vs Full-Attn (10L)
        if leaf == "linear_attn" or cls_name == "Qwen4MoeTextGatedDeltaNet":
            return "deltanet_step"
        if leaf == "self_attn" or cls_name == "Qwen4MoeTextAttention":
            return "full_attn_qkv_rope_sdpa"

        # 3. MoE Router, Tiered Experts, Shared Expert
        if leaf in ("gate", "router") and (
            "mlp" in parts or cls_name == "Qwen4MoeTextTopKRouter"
        ):
            return "moe_router"
        if leaf in ("hero_experts", "moe_hero"):
            return "moe_hero"
        if leaf in ("warm_experts", "moe_warm"):
            return "moe_warm"
        if leaf in ("cold_experts", "moe_cold"):
            return "moe_cold"
        if leaf == "experts" and (
            "mlp" in parts or cls_name in ("Qwen4MoeTextExperts", "Qwen4CompressedE8Experts")
        ):
            # If the experts module has dedicated hero/warm/cold child modules, hook those directly
            has_tier_children = any(
                hasattr(mod, child_attr) and _is_nn_module(getattr(mod, child_attr))
                for child_attr in ("hero_experts", "warm_experts", "cold_experts", "moe_hero", "moe_warm", "moe_cold")
            )
            return None if has_tier_children else "__moe_experts__"
        if leaf in ("shared_expert", "shared_expert_gate"):
            return "shared_expert"

        # 4. Per-Layer Embedding (PLE)
        if leaf == "ple" or cls_name in ("Qwen4MoeTextPLELayer", "Qwen4CompressedPLEModule"):
            return "ple_embed"

        # 5. Decoder Layer container -> exclusive time captures inline 4-stream HC residual adds!
        if len(parts) >= 2 and parts[-2] == "layers" and leaf.isdigit():
            return "hc_residual"

        # 6. LM Head & optional Sampler submodule
        if leaf == "lm_head":
            return "lm_head"
        if leaf == "sampler":
            return "sampler"

        return None

    def attach(self) -> "Qwen4DecodeOpProfiler":
        """Attach non-intrusive timing hooks to all discovered Qwen4 submodules."""
        if self._attached:
            return self
        self._hooked_modules.clear()
        self._handles.clear()
        for op in CANONICAL_DECODE_OPS:
            self._layer_buckets[op].clear()

        for mod_name, mod in self.model.named_modules():
            bucket = self._classify_module(mod_name, mod)
            if bucket is None:
                continue
            layer_idx = _extract_layer_index_from_name(mod_name)
            if bucket in self._layer_buckets and layer_idx is not None:
                self._layer_buckets[bucket].add(layer_idx)
            elif bucket == "__moe_experts__" and layer_idx is not None:
                self._layer_buckets["moe_hero"].add(layer_idx)
                self._layer_buckets["moe_warm"].add(layer_idx)
                self._layer_buckets["moe_cold"].add(layer_idx)

            is_moe_container = bucket == "__moe_experts__"

            def _make_hooks(
                bkt: str, li: int | None, m_name: str, m_ref: Any, moe_c: bool
            ) -> tuple[Any, Any]:
                def _pre_hook(_m: Any, inputs: tuple[Any, ...]) -> None:
                    if not self._in_step:
                        return
                    frame = self._open_frame(bkt, li, m_name)
                    if moe_c:
                        frame.moe_module = m_ref
                        frame.moe_stats_before = _snapshot_moe_dispatch_stats(m_ref)
                        if len(inputs) >= 2 and _is_torch_tensor(inputs[1]):
                            # Tiny 8-int clone so later in-place mutations cannot alter attribution; 0 sync!
                            frame.moe_topk_ref = inputs[1].detach().clone()

                def _post_hook(_m: Any, _inputs: tuple[Any, ...], _output: Any) -> None:
                    if not self._in_step:
                        return
                    self._close_frame(bkt, m_name)

                return _pre_hook, _post_hook

            pre_h, post_h = _make_hooks(bucket, layer_idx, mod_name, mod, is_moe_container)
            h1 = mod.register_forward_pre_hook(pre_h)
            h2 = mod.register_forward_hook(post_h)
            self._handles.extend((h1, h2))
            self._hooked_modules[mod_name] = bucket

        self._attached = True
        return self

    def detach(self) -> None:
        """Remove every installed hook cleanly (idempotent)."""
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self._attached = False

    def __enter__(self) -> "Qwen4DecodeOpProfiler":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def _open_frame(self, bucket: str, layer_idx: int | None, module_name: str) -> _TimedFrame:
        parent = self._active_stack[-1] if self._active_stack else None
        if self.use_cuda_events:
            evt = self._torch.cuda.Event(enable_timing=True)
            evt.record()
            frame = _TimedFrame(
                bucket=bucket,
                layer_idx=layer_idx,
                module_name=module_name,
                use_cuda=True,
                start_evt=evt,
                parent=parent,
            )
        else:
            frame = _TimedFrame(
                bucket=bucket,
                layer_idx=layer_idx,
                module_name=module_name,
                use_cuda=False,
                start_ns=time.perf_counter_ns(),
                parent=parent,
            )
        if parent is not None:
            parent.children.append(frame)
        self._active_stack.append(frame)
        self._step_frames.append(frame)
        return frame

    def _close_frame(self, bucket: str, module_name: str) -> None:
        if not self._active_stack:
            return
        frame = self._active_stack.pop()
        if frame.use_cuda:
            evt = self._torch.cuda.Event(enable_timing=True)
            evt.record()
            frame.end_evt = evt
        else:
            frame.end_ns = time.perf_counter_ns()

    def begin_token(self) -> None:
        """Begin timing a single decode token step (call before forward + sampler)."""
        if not self._attached:
            self.attach()
        self._step_frames = []
        self._active_stack = []
        self._in_step = True
        if self.use_cuda_events:
            self._step_wall_start_evt = self._torch.cuda.Event(enable_timing=True)
            self._step_wall_end_evt = self._torch.cuda.Event(enable_timing=True)
            self._step_wall_start_evt.record()
        else:
            self._step_wall_start_ns = time.perf_counter_ns()
            self._step_wall_end_ns = self._step_wall_start_ns

    def end_token(self) -> dict[str, float]:
        """Finish timing a decode token step, sync once on CUDA, and return per-op `us`."""
        if not self._in_step:
            return {op: 0.0 for op in CANONICAL_DECODE_OPS}
        if self.use_cuda_events:
            self._step_wall_end_evt.record()
            self._torch.cuda.synchronize()
            wall_us = max(0.0, float(self._step_wall_start_evt.elapsed_time(self._step_wall_end_evt)) * 1000.0)
        else:
            self._step_wall_end_ns = time.perf_counter_ns()
            wall_us = max(0.0, (self._step_wall_end_ns - self._step_wall_start_ns) / 1000.0)
        self._in_step = False

        # Compute inclusive_us for every closed frame
        for f in self._step_frames:
            if f.use_cuda:
                if f.start_evt is not None and f.end_evt is not None:
                    f.inclusive_us = max(0.0, float(f.start_evt.elapsed_time(f.end_evt)) * 1000.0)
            else:
                if f.end_ns >= f.start_ns:
                    f.inclusive_us = max(0.0, (f.end_ns - f.start_ns) / 1000.0)

        # Compute exact exclusive_us = max(0, inclusive_us - sum(direct child inclusive_us))
        step_excl: dict[str, float] = {op: 0.0 for op in CANONICAL_DECODE_OPS}
        step_incl: dict[str, float] = {op: 0.0 for op in CANONICAL_DECODE_OPS}
        step_calls: dict[str, int] = {op: 0 for op in CANONICAL_DECODE_OPS}
        step_layer: dict[int, dict[str, float]] = {}

        for f in self._step_frames:
            child_sum = sum(c.inclusive_us for c in f.children)
            f.exclusive_us = max(0.0, f.inclusive_us - child_sum)

            if f.bucket == "__moe_experts__":
                hf, wf, cf = _resolve_moe_tier_fractions(f, self.tier_weights_fallback)
                for tier_op, frac in (("moe_hero", hf), ("moe_warm", wf), ("moe_cold", cf)):
                    if frac > 0.0:
                        e_us = f.exclusive_us * frac
                        i_us = f.inclusive_us * frac
                        step_excl[tier_op] += e_us
                        step_incl[tier_op] += i_us
                        step_calls[tier_op] += 1
                        if f.layer_idx is not None:
                            lmap = step_layer.setdefault(f.layer_idx, {})
                            lmap[tier_op] = lmap.get(tier_op, 0.0) + e_us
            elif f.bucket in _CANONICAL_OP_SET:
                step_excl[f.bucket] += f.exclusive_us
                # Only accumulate inclusive_us when parent is NOT already the same bucket
                if f.parent is None or f.parent.bucket != f.bucket:
                    step_incl[f.bucket] += f.inclusive_us
                step_calls[f.bucket] += 1
                if f.layer_idx is not None:
                    lmap = step_layer.setdefault(f.layer_idx, {})
                    lmap[f.bucket] = lmap.get(f.bucket, 0.0) + f.exclusive_us

        with self._lock:
            self._steps_seen += 1
            if self._steps_seen <= self.warmup_tokens:
                self._warmup_skipped += 1
            else:
                self._recorded_wall_us.append(wall_us)
                for op in CANONICAL_DECODE_OPS:
                    self._recorded_op_excl_us[op].append(step_excl[op])
                    self._recorded_op_incl_us[op].append(step_incl[op])
                    self._recorded_op_calls[op].append(step_calls[op])
                for li, lmap in step_layer.items():
                    dst = self._recorded_layer_us.setdefault(li, {})
                    for ok, ov in lmap.items():
                        dst.setdefault(ok, []).append(ov)

        self._step_frames = []
        self._active_stack = []
        return step_excl

    @contextmanager
    def step(self) -> Iterator[None]:
        """Context manager wrapping one full decode token (model forward + sampler)."""
        self.begin_token()
        try:
            yield
        finally:
            self.end_token()

    @contextmanager
    def measure(self, op_name: str, *, layer_idx: int | None = None) -> Iterator[None]:
        """Manually time a non-`nn.Module` region (e.g., `sampler`, `ple_embed`, `.cubin`)."""
        if op_name not in _CANONICAL_OP_SET:
            raise ValueError(
                f"Unknown canonical op {op_name!r}; expected one of {CANONICAL_DECODE_OPS}"
            )
        if not self._in_step:
            yield
            return
        self._open_frame(op_name, layer_idx, f"manual.{op_name}")
        try:
            yield
        finally:
            self._close_frame(op_name, f"manual.{op_name}")

    def summarize(
        self,
        *,
        swap_speedup_overrides: Mapping[str, float] | None = None,
    ) -> DecodeProfileReport:
        """Aggregate all recorded token steps into a `DecodeProfileReport` with Amdahl gains."""
        with self._lock:
            n_tok = len(self._recorded_wall_us)
            mean_wall = (sum(self._recorded_wall_us) / n_tok) if n_tok > 0 else 0.0
            ops_summary: dict[str, OpTimingSummary] = {}
            mean_excl_map: dict[str, float] = {}

            for op in CANONICAL_DECODE_OPS:
                excl_vals = self._recorded_op_excl_us[op]
                incl_vals = self._recorded_op_incl_us[op]
                call_vals = self._recorded_op_calls[op]
                if n_tok > 0 and excl_vals:
                    m_excl = sum(excl_vals) / len(excl_vals)
                    m_incl = sum(incl_vals) / len(incl_vals)
                    m_calls = sum(call_vals) / len(call_vals)
                    min_v = min(excl_vals)
                    max_v = max(excl_vals)
                    p50_v = _percentile(excl_vals, 0.50)
                    p95_v = _percentile(excl_vals, 0.95)
                else:
                    m_excl = m_incl = m_calls = min_v = max_v = p50_v = p95_v = 0.0
                mean_excl_map[op] = m_excl
                share = (m_excl / mean_wall) if mean_wall > 0.0 else 0.0
                ops_summary[op] = OpTimingSummary(
                    op_name=op,
                    total_us=m_excl,
                    inclusive_us=m_incl,
                    min_us=min_v,
                    max_us=max_v,
                    p50_us=p50_v,
                    p95_us=p95_v,
                    calls_per_tok=m_calls,
                    share_of_total=share,
                    layer_count=len(self._layer_buckets.get(op, ())),
                )

            sum_ops = sum(mean_excl_map.values())
            unaccounted = max(0.0, mean_wall - sum_ops)
            baseline_tps = (1e6 / mean_wall) if mean_wall > 0.0 else 0.0

            per_layer_means: dict[int, dict[str, float]] = {}
            for li, omap in sorted(self._recorded_layer_us.items()):
                per_layer_means[li] = {
                    ok: (sum(vals) / len(vals) if vals else 0.0) for ok, vals in omap.items()
                }

            merged_overrides = dict(self.swap_speedup_overrides)
            if swap_speedup_overrides:
                merged_overrides.update(swap_speedup_overrides)

            amdahl_swaps, proj_us, proj_tps, proj_spd = compute_amdahl_report(
                mean_excl_map,
                wall_us_per_tok=mean_wall if mean_wall > 0.0 else sum_ops,
                swap_speedup_overrides=merged_overrides,
            )

            return DecodeProfileReport(
                tokens_profiled=n_tok,
                warmup_tokens_skipped=self._warmup_skipped,
                timing_backend="cuda_event" if self.use_cuda_events else "cpu_perf_counter",
                wall_us_per_tok=mean_wall,
                sum_ops_us_per_tok=sum_ops,
                unaccounted_overhead_us_per_tok=unaccounted,
                baseline_tok_per_s=baseline_tps,
                ops=ops_summary,
                per_layer_us=per_layer_means,
                amdahl_swaps=amdahl_swaps,
                projected_compiled_us_per_tok=proj_us,
                projected_compiled_tok_per_s=proj_tps,
                projected_total_speedup_x=proj_spd,
            )


# =============================================================================
# Section 2: Zero-Copy Weight Extraction, Static Scratchpad & Layer State
# =============================================================================
@dataclass
class ExtractedLinearRef:
    """Zero-copy pointer reference to a dense `nn.Linear` or `BlackwellFP8Linear`."""

    in_features: int
    out_features: int
    is_fp8: bool
    weight: Any | None = None           # Direct reference to `nn.Linear.weight` (ZERO copy!)
    weight_fp8: Any | None = None       # Direct `uint8` zero-copy view of `weight_fp8`
    weight_scale: Any | None = None     # Direct reference to `weight_scale` (float32)
    bias: Any | None = None             # Optional direct reference to `bias`
    orig_data_ptr: int = 0

    @classmethod
    def from_module(cls, mod: Any) -> "ExtractedLinearRef":
        torch = _get_torch()
        if hasattr(mod, "weight_fp8") and hasattr(mod, "weight_scale"):
            w_raw = mod.weight_fp8
            w_u8 = w_raw.view(torch.uint8) if w_raw.dtype != torch.uint8 else w_raw
            return cls(
                in_features=int(w_raw.shape[1]),
                out_features=int(w_raw.shape[0]),
                is_fp8=True,
                weight_fp8=w_u8,
                weight_scale=mod.weight_scale,
                bias=getattr(mod, "bias", None),
                orig_data_ptr=int(w_raw.data_ptr()),
            )
        w = getattr(mod, "weight", None)
        if w is None or w.ndim != 2:
            raise ValueError(f"Unsupported linear module {type(mod).__name__} (missing 2D weight)")
        return cls(
            in_features=int(w.shape[1]),
            out_features=int(w.shape[0]),
            is_fp8=False,
            weight=w,
            bias=getattr(mod, "bias", None),
            orig_data_ptr=int(w.data_ptr()),
        )

    def current_data_ptr(self) -> int:
        if self.is_fp8 and self.weight_fp8 is not None:
            return int(self.weight_fp8.data_ptr())
        if self.weight is not None:
            return int(self.weight.data_ptr())
        return 0


@dataclass
class ExtractedLayerWeights:
    """Complete zero-copy extracted weight references for one `Qwen4MoeTextDecoderLayer`."""

    layer_idx: int
    layer_kind: str
    hidden_size: int
    hc_streams: int
    num_experts: int
    top_k: int
    moe_intermediate: int
    shared_intermediate: int
    compute_dtype: Any
    device: Any

    # Hyper-Connections (Attn & MLP)
    attn_hc_norm_w: Any
    attn_hc_eps: float
    attn_hc_add_one: bool
    attn_hc_has_lowrank: bool
    attn_hc_mix_down: ExtractedLinearRef | None = None
    attn_hc_mix_up: ExtractedLinearRef | None = None
    attn_hc_inject: ExtractedLinearRef | None = None

    mlp_hc_norm_w: Any = None
    mlp_hc_eps: float = 1e-6
    mlp_hc_add_one: bool = True
    mlp_hc_has_lowrank: bool = False
    mlp_hc_mix_down: ExtractedLinearRef | None = None
    mlp_hc_mix_up: ExtractedLinearRef | None = None
    mlp_hc_inject: ExtractedLinearRef | None = None
    mlp_hc_mix_mode: int = 0
    mlp_hc_static_mix_weights: Any | None = None

    # DeltaNet (30L)
    dn_num_k_heads: int = 0
    dn_num_v_heads: int = 0
    dn_head_k_dim: int = 0
    dn_head_v_dim: int = 0
    dn_conv_dim: int = 0
    dn_conv_kernel_size: int = 0
    dn_in_proj_qkv: ExtractedLinearRef | None = None
    dn_in_proj_z: ExtractedLinearRef | None = None
    dn_in_proj_b: ExtractedLinearRef | None = None
    dn_in_proj_a: ExtractedLinearRef | None = None
    dn_conv1d_weight: Any | None = None
    dn_conv1d_bias: Any | None = None
    dn_a_log: Any | None = None
    dn_dt_bias: Any | None = None
    dn_norm_weight: Any | None = None
    dn_norm_eps: float = 1e-6
    dn_out_proj: ExtractedLinearRef | None = None

    # Full Attention (10L)
    attn_num_q_heads: int = 0
    attn_num_kv_heads: int = 0
    attn_head_dim: int = 0
    attn_scaling: float = 1.0
    attn_q_gated: bool = True
    attn_q_proj: ExtractedLinearRef | None = None
    attn_k_proj: ExtractedLinearRef | None = None
    attn_v_proj: ExtractedLinearRef | None = None
    attn_o_proj: ExtractedLinearRef | None = None
    attn_q_norm_w: Any | None = None
    attn_k_norm_w: Any | None = None
    attn_qk_eps: float = 1e-6
    attn_qk_add_one: bool = True

    # MoE Router
    router_weight: Any | None = None
    router_bias: Any | None = None
    router_renormalize: bool = True
    tier_lut: Any | None = None

    # MoE Experts (Dense 3D, FP8 bank, and/or Cold LUT-2Bit pools — ZERO weight duplication!)
    experts_mode: str = "dense"  # "dense" | "fp8_bank" | "lut2_all" | "mixed_fp8_lut2" | "mixed_dense_lut2"
    experts_gate_up_proj: Any | None = None  # (E, 2*I, D) zero-copy ref
    experts_down_proj: Any | None = None     # (E, D, I) zero-copy ref
    experts_gate_fp8: Any | None = None      # (E, I, D) uint8 zero-copy view
    experts_gate_scale: Any | None = None    # (E, I) float32
    experts_up_fp8: Any | None = None        # (E, I, D) uint8 zero-copy view
    experts_up_scale: Any | None = None      # (E, I) float32
    experts_down_fp8: Any | None = None      # (E, D, I) uint8 zero-copy view
    experts_down_scale: Any | None = None    # (E, D) float32
    cold_lut2_gate_pool: Any | None = None   # PackedLUT2BitMoEExpertPool or DualStageLUT2ProjectionPool
    cold_lut2_up_pool: Any | None = None
    cold_lut2_down_pool: Any | None = None
    cold_lut2_eid_to_slot: Any | None = None  # (E,) int32 GPU map (-1 for non-cold)
    noncold_eid_to_slot: Any | None = None    # (E,) int32 GPU map (-1 for cold)
    has_noncold_down: bool = True

    # Shared Expert
    has_shared_expert: bool = False
    shared_gate_proj: ExtractedLinearRef | None = None
    shared_up_proj: ExtractedLinearRef | None = None
    shared_down_proj: ExtractedLinearRef | None = None
    shared_expert_gate: ExtractedLinearRef | None = None

    # Pointer audit table: `name -> (orig_ptr, extracted_ptr)`
    weight_ptr_audit: dict[str, tuple[int, int]] = field(default_factory=dict)

    def duplicated_weight_bytes(self) -> int:
        """Return total weight bytes duplicated (must be strictly 0!)."""
        for orig_p, ext_p in self.weight_ptr_audit.values():
            if int(orig_p) != int(ext_p):
                return -1
        return 0

    def iter_linear_refs(self) -> Iterator[ExtractedLinearRef]:
        """Yield every extracted linear projection reference held by this layer."""
        for attr in (
            "attn_hc_mix_down",
            "attn_hc_mix_up",
            "attn_hc_inject",
            "mlp_hc_mix_down",
            "mlp_hc_mix_up",
            "mlp_hc_inject",
            "dn_in_proj_qkv",
            "dn_in_proj_z",
            "dn_in_proj_b",
            "dn_in_proj_a",
            "dn_out_proj",
            "attn_q_proj",
            "attn_k_proj",
            "attn_v_proj",
            "attn_o_proj",
            "shared_gate_proj",
            "shared_up_proj",
            "shared_down_proj",
            "shared_expert_gate",
        ):
            ref = getattr(self, attr, None)
            if ref is not None:
                yield ref

    def max_linear_dims(self) -> tuple[int, int]:
        """Return `(max_in_features, max_out_features)` across all linear projections."""
        max_in = self.hidden_size
        max_out = self.hidden_size
        for ref in self.iter_linear_refs():
            max_in = max(max_in, int(ref.in_features))
            max_out = max(max_out, int(ref.out_features))
        return max_in, max_out


@dataclass
class CompiledLayerState:
    """Static, fixed-address per-layer recurrent/KV state for `CUDAGraph`-safe `B=1` decode."""

    layer_idx: int
    layer_kind: str
    # DeltaNet static states
    dn_conv_buf: Any | None = None       # (1, conv_dim, K_conv) float32 or compute_dtype
    dn_rec_buf: Any | None = None        # (1, H_v, D_v, D_k) float32 (Wave 22A/37A transposed layout!)
    # Full-Attn static states
    k_cache: Any | None = None           # (1, H_kv, max_kv_len, D_head)
    v_cache: Any | None = None           # (1, H_kv, max_kv_len, D_head)
    fp8_kv_cache: Any | None = None      # Optional Wave 39E `PagedFP8KVCache`
    kv_workspace: Any | None = None      # Optional Wave 39E `SplitKVWorkspace`
    use_fp8_kv_flash_decode: bool = False
    rope_cos_table: Any | None = None    # (max_pos, rot_dim)
    rope_sin_table: Any | None = None    # (max_pos, rot_dim)
    pos_idx_gpu: Any | None = None       # (1,) int64
    kv_arange: Any | None = None         # (max_kv_len,) int64
    attn_mask_buf: Any | None = None     # (1, 1, 1, max_kv_len) bool
    head_arange: Any | None = None       # (H_kv,) int64 (for zero-sync paged FP8 KV scatter)

    def clone_state(self) -> "CompiledLayerState":
        """Deep-clone state tensors for non-destructive calibration parity checks."""
        from .blackwell_fp8_nvfp4_kv_attention_cubin import PagedFP8KVCache

        fp8_copy = None
        if self.fp8_kv_cache is not None and isinstance(self.fp8_kv_cache, PagedFP8KVCache):
            c = self.fp8_kv_cache
            fp8_copy = PagedFP8KVCache(
                k_pages=c.k_pages.clone(),
                v_pages=c.v_pages.clone(),
                k_scales=c.k_scales.clone(),
                v_scales=c.v_scales.clone(),
                block_table=c.block_table.clone(),
                seq_len_gpu=c.seq_len_gpu.clone(),
                page_size=c.page_size,
                head_dim=c.head_dim,
                num_kv_heads=c.num_kv_heads,
                group_size=c.group_size,
            )
        return CompiledLayerState(
            layer_idx=self.layer_idx,
            layer_kind=self.layer_kind,
            dn_conv_buf=self.dn_conv_buf.clone() if self.dn_conv_buf is not None else None,
            dn_rec_buf=self.dn_rec_buf.clone() if self.dn_rec_buf is not None else None,
            k_cache=self.k_cache.clone() if self.k_cache is not None else None,
            v_cache=self.v_cache.clone() if self.v_cache is not None else None,
            fp8_kv_cache=fp8_copy,
            kv_workspace=self.kv_workspace,
            use_fp8_kv_flash_decode=self.use_fp8_kv_flash_decode,
            rope_cos_table=self.rope_cos_table,
            rope_sin_table=self.rope_sin_table,
            pos_idx_gpu=self.pos_idx_gpu.clone() if self.pos_idx_gpu is not None else None,
            kv_arange=self.kv_arange,
            attn_mask_buf=self.attn_mask_buf.clone() if self.attn_mask_buf is not None else None,
            head_arange=self.head_arange,
        )


class CompiledDecodeScratchpad:
    """Shared fixed-address `B=1` activation/workspace scratchpad across ALL compiled layers.

    Preallocated ONCE before `CUDAGraph` capture so every layer shares ONE compact
    workspace (`0` per-step allocations, `100%` `data_ptr()` invariance).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_streams: int,
        top_k: int,
        moe_intermediate: int,
        shared_intermediate: int,
        hc_lowrank: int = 0,
        dn_h_k: int = 0,
        dn_h_v: int = 0,
        dn_d_k: int = 0,
        dn_d_v: int = 0,
        dn_conv_dim: int = 0,
        attn_h_q: int = 0,
        attn_h_kv: int = 0,
        attn_head_dim: int = 0,
        max_fp8_in_dim: int = 0,
        max_fp8_out_dim: int = 0,
        max_fp8_split_k: int = 16,
        allocate_dense_gu_gather: bool = True,
        dtype: Any = None,
        device: Any = "cpu",
    ) -> None:
        torch = _get_torch()
        dev = torch.device(device)
        dt = dtype if dtype is not None else torch.float32
        self.device = dev
        self.dtype = dt
        self.hidden_size = int(hidden_size)
        self.hc_streams = int(hc_streams)
        self.top_k = int(top_k)
        self.moe_intermediate = int(moe_intermediate)
        self.shared_intermediate = int(shared_intermediate)

        sd = self.hc_streams * self.hidden_size
        k = self.top_k
        inter = self.moe_intermediate
        sh_inter = max(1, self.shared_intermediate)

        # Ping-pong 4-stream HC buffers (layers alternate A <-> B with ZERO aliasing!)
        self.hc_buf_a = torch.zeros((1, sd), dtype=dt, device=dev)
        self.hc_buf_b = torch.zeros((1, sd), dtype=dt, device=dev)
        self.hc_mid = torch.zeros((1, sd), dtype=dt, device=dev)
        self.hc_normed = torch.zeros((1, sd), dtype=dt, device=dev)
        self.hc_mix_logits = torch.zeros((1, sd), dtype=dt, device=dev)
        self.hc_mixed_hidden = torch.zeros((1, self.hidden_size), dtype=dt, device=dev)
        self.hc_res_gate = torch.zeros((1, self.hc_streams), dtype=dt, device=dev)
        self.hc_lowrank_mid = (
            torch.zeros((1, max(1, int(hc_lowrank))), dtype=dt, device=dev)
        )
        self.attn_block_out = torch.zeros((1, self.hidden_size), dtype=dt, device=dev)

        # Stage 3: Wave 38A Router + Top-K + Tier LUT outputs
        self.topk_weights = torch.zeros((1, k), dtype=dt, device=dev)
        self.topk_indices = torch.zeros((1, k), dtype=torch.int32, device=dev)
        self.topk_indices_i64 = torch.zeros((1, k), dtype=torch.int64, device=dev)
        self.topk_tiers = torch.zeros((1, k), dtype=torch.int32, device=dev)
        self.mlp_mixed_hidden = torch.zeros((1, self.hidden_size), dtype=dt, device=dev)
        self.mlp_mixed_f32 = torch.zeros((1, self.hidden_size), dtype=torch.float32, device=dev)
        self.token_ids_zero = torch.zeros((k,), dtype=torch.int32, device=dev)
        self.token_ids_arange = torch.arange(k, dtype=torch.int32, device=dev)
        self.cold_slot_ids = torch.full((k,), -1, dtype=torch.int32, device=dev)
        self.noncold_slot_ids = torch.full((1, k), -1, dtype=torch.int32, device=dev)

        # Stage 4: MoE Gate/Up/SwiGLU + Shared Expert buffers
        self.moe_gate = torch.zeros((1, k, inter), dtype=dt, device=dev)
        self.moe_up = torch.zeros((1, k, inter), dtype=dt, device=dev)
        self.moe_gate_f32 = torch.zeros((k, inter), dtype=torch.float32, device=dev)
        self.moe_up_f32 = torch.zeros((k, inter), dtype=torch.float32, device=dev)
        self.moe_swiglu_f32 = torch.zeros((k, inter), dtype=torch.float32, device=dev)
        self.cold_down_k_f32 = torch.zeros((k, self.hidden_size), dtype=torch.float32, device=dev)
        self.w_gu_sel = (
            torch.empty((k, 2 * inter, self.hidden_size), dtype=dt, device=dev)
            if allocate_dense_gu_gather
            else None
        )
        self.shared_gate_buf = torch.zeros((1, sh_inter), dtype=dt, device=dev)
        self.shared_up_buf = torch.zeros((1, sh_inter), dtype=dt, device=dev)
        self.shared_act_buf = torch.zeros((1, sh_inter), dtype=dt, device=dev)
        self.shared_out = torch.zeros((1, self.hidden_size), dtype=dt, device=dev)
        self.shared_gate_scalar = torch.zeros((1, 1), dtype=dt, device=dev)

        # Stage 2a: DeltaNet static scratch buffers (always FP32 for Wave 37A `.hlxb` kernel!)
        self.dn_conv_out_f32 = (
            torch.zeros((1, max(1, int(dn_conv_dim))), dtype=torch.float32, device=dev)
            if dn_conv_dim > 0
            else None
        )
        self.dn_q_f32 = (
            torch.zeros((1, dn_h_k, dn_d_k), dtype=torch.float32, device=dev)
            if (dn_h_k > 0 and dn_d_k > 0)
            else None
        )
        self.dn_k_f32 = (
            torch.zeros((1, dn_h_k, dn_d_k), dtype=torch.float32, device=dev)
            if (dn_h_k > 0 and dn_d_k > 0)
            else None
        )
        self.dn_v_f32 = (
            torch.zeros((1, dn_h_v, dn_d_v), dtype=torch.float32, device=dev)
            if (dn_h_v > 0 and dn_d_v > 0)
            else None
        )
        self.dn_g_f32 = (
            torch.zeros((1, dn_h_v), dtype=torch.float32, device=dev)
            if dn_h_v > 0
            else None
        )
        self.dn_beta_f32 = (
            torch.zeros((1, dn_h_v), dtype=torch.float32, device=dev)
            if dn_h_v > 0
            else None
        )
        self.dn_z_zero_f32 = (
            torch.zeros((1, dn_h_v, dn_d_v), dtype=torch.float32, device=dev)
            if (dn_h_v > 0 and dn_d_v > 0)
            else None
        )
        self.dn_core_out_f32 = (
            torch.zeros((1, dn_h_v, dn_d_v), dtype=torch.float32, device=dev)
            if (dn_h_v > 0 and dn_d_v > 0)
            else None
        )
        self.dn_z_proj = (
            torch.zeros((1, dn_h_v * dn_d_v), dtype=dt, device=dev)
            if (dn_h_v > 0 and dn_d_v > 0)
            else None
        )
        self.dn_b_proj = torch.zeros((1, dn_h_v), dtype=dt, device=dev) if dn_h_v > 0 else None
        self.dn_a_proj = torch.zeros((1, dn_h_v), dtype=dt, device=dev) if dn_h_v > 0 else None
        self.dn_qkv_proj = (
            torch.zeros((1, dn_conv_dim), dtype=dt, device=dev) if dn_conv_dim > 0 else None
        )
        self.dn_normed = (
            torch.zeros((1, dn_h_v * dn_d_v), dtype=dt, device=dev)
            if (dn_h_v > 0 and dn_d_v > 0)
            else None
        )

        # Stage 2b: Full-Attn static scratch buffers
        self.attn_q_rot = (
            torch.zeros((1, attn_h_q, 1, attn_head_dim), dtype=dt, device=dev)
            if (attn_h_q > 0 and attn_head_dim > 0)
            else None
        )
        self.attn_k_rot = (
            torch.zeros((1, attn_h_kv, 1, attn_head_dim), dtype=dt, device=dev)
            if (attn_h_kv > 0 and attn_head_dim > 0)
            else None
        )
        self.attn_ctx_3d = (
            torch.zeros((1, attn_h_q, attn_head_dim), dtype=dt, device=dev)
            if (attn_h_q > 0 and attn_head_dim > 0)
            else None
        )
        self.attn_q_raw_proj = (
            torch.zeros((1, attn_h_q * attn_head_dim * 2), dtype=dt, device=dev)
            if (attn_h_q > 0 and attn_head_dim > 0)
            else None
        )
        self.attn_k_raw_proj = (
            torch.zeros((1, attn_h_kv * attn_head_dim), dtype=dt, device=dev)
            if (attn_h_kv > 0 and attn_head_dim > 0)
            else None
        )
        self.attn_v_raw_proj = (
            torch.zeros((1, attn_h_kv * attn_head_dim), dtype=dt, device=dev)
            if (attn_h_kv > 0 and attn_head_dim > 0)
            else None
        )

        # Wave 37A FP8 Split-K GEMV workspace (self-resetting atomic counters!)
        max_in = max(
            self.hidden_size,
            inter,
            sh_inter,
            sd,
            int(dn_conv_dim),
            int(attn_h_q * attn_head_dim * 2),
            int(max_fp8_in_dim),
        )
        max_n = max(
            self.hidden_size,
            inter,
            sh_inter,
            sd if int(hc_lowrank) > 0 else 0,
            int(dn_conv_dim),
            int(attn_h_q * attn_head_dim * 2),
            int(max_fp8_out_dim),
        )
        sk_cap = max(1, int(max_fp8_split_k))
        self.fp8_partials = torch.zeros((1, sk_cap, max_n), dtype=torch.float32, device=dev)
        self.fp8_counters = torch.zeros((1, max_n), dtype=torch.int32, device=dev)
        self.fp8_x_f32 = torch.zeros((1, max_in), dtype=torch.float32, device=dev)
        self.fp8_y_f32 = torch.zeros((1, max_n), dtype=torch.float32, device=dev)

    def _named_buffers(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if _is_torch_tensor(v):
                out[k] = v
        return out

    def snapshot_data_ptrs(self) -> dict[str, int]:
        return {k: int(t.data_ptr()) for k, t in self._named_buffers().items()}

    def assert_address_invariance(self, expected_ptrs: Mapping[str, int]) -> None:
        current = self.snapshot_data_ptrs()
        for name, exp_ptr in expected_ptrs.items():
            cur_ptr = current.get(name)
            if cur_ptr != exp_ptr:
                raise SupergraphAddressDriftError(
                    f"Scratchpad buffer {name!r} mutated address: expected {exp_ptr:#x}, got {cur_ptr!r}"
                )

    def total_bytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self._named_buffers().values())


# =============================================================================
# Section 3: Shared Wave 35A-39E Blackwell `.cubin` Engine Bundle
# =============================================================================
class SupergraphCubinEngines:
    """Shared lazily-initialized Wave 34A/35A/37A/37F/38A/39E Blackwell `.cubin` engines."""

    def __init__(
        self,
        *,
        arch: str = ARCH_RTX5090,
        enable_pdl: bool = True,
        receipt_dir: str | Path | None = None,
    ) -> None:
        self.arch: str = str(arch).strip().lower()
        self.enable_pdl: bool = bool(enable_pdl)
        self.receipt_dir = receipt_dir
        self._lock = threading.RLock()
        self._persistent_engine: Any = None
        self._fused_engine: Any = None
        self._superopt_registry: Any = None
        self._lut_engine: Any = None
        self._quant_kv_engine: Any = None
        self._conv1d_engine: Any = None
        self._warmed_up: bool = False
        self._zero_spill_verified: bool = False
        self._pdl_active: bool = False

    def ensure_initialized(self) -> None:
        with self._lock:
            if self._persistent_engine is None:
                from .blackwell_persistent_layer_cubin import BlackwellPersistentLayerCubinEngine

                self._persistent_engine = BlackwellPersistentLayerCubinEngine(
                    default_arch=self.arch,
                    enable_pdl=self.enable_pdl,
                )
            if self._fused_engine is None:
                from .hlx_blackwell_fused_transformer_cubins import HLXFusedTransformerCubinEngine

                self._fused_engine = HLXFusedTransformerCubinEngine(default_arch=self.arch)
            if self._superopt_registry is None:
                from .blackwell_hotloop_cubin_dispatcher import SuperoptHLXBRegistry

                self._superopt_registry = SuperoptHLXBRegistry(
                    arch=self.arch,
                    receipt_dir=self.receipt_dir,
                )
            if self._lut_engine is None:
                from .blackwell_lut_tensorcore_gemm import BlackwellLUTTensorCoreEngine

                self._lut_engine = BlackwellLUTTensorCoreEngine(default_arch=self.arch)
            if self._quant_kv_engine is None:
                from .blackwell_fp8_nvfp4_kv_attention_cubin import (
                    BlackwellQuantKVAttentionCubinEngine,
                )

                self._quant_kv_engine = BlackwellQuantKVAttentionCubinEngine(
                    arch=self.arch
                )
            if self._conv1d_engine is None:
                try:
                    from .hlx_deltanet_conv1d_kernels import HLXDeltaNetConv1DCubinEngine

                    self._conv1d_engine = HLXDeltaNetConv1DCubinEngine(default_arch=self.arch)
                except Exception:
                    self._conv1d_engine = None

    @property
    def persistent(self) -> Any:
        self.ensure_initialized()
        return self._persistent_engine

    @property
    def fused(self) -> Any:
        self.ensure_initialized()
        return self._fused_engine

    @property
    def superopt(self) -> Any:
        self.ensure_initialized()
        return self._superopt_registry

    @property
    def lut(self) -> Any:
        self.ensure_initialized()
        return self._lut_engine

    @property
    def quant_kv(self) -> Any:
        self.ensure_initialized()
        return self._quant_kv_engine

    @property
    def conv1d(self) -> Any:
        self.ensure_initialized()
        return self._conv1d_engine

    def warmup(
        self,
        *,
        device: Any = "cpu",
        num_experts: int = 256,
        attn_head_dim: int = 128,
        need_quant_kv: bool = True,
    ) -> dict[str, Any]:
        """Pre-compile (with `0 B` spill gate), load `.cubin`s, and pre-alloc workspaces."""
        self.ensure_initialized()
        torch = _get_torch()
        dev = torch.device(device)
        if dev.type != "cuda" or not _cuda_runtime_usable():
            self._warmed_up = True
            return {
                "cuda_active": False,
                "arch": self.arch,
                "zero_spill_verified": False,
                "pdl_active": False,
                "kernels_loaded": [],
            }

        dev_ord = int(dev.index or 0)
        eff_arch = self._persistent_engine.resolve_runtime_arch(device_ordinal=dev_ord)

        w38a_arts = self._persistent_engine.compile_all(
            arch=eff_arch, enable_pdl=self.enable_pdl, enforce_zero_spill=True
        )
        for kname in w38a_arts:
            self._persistent_engine._ensure_loaded(
                kname, device_ordinal=dev_ord, enable_pdl=self.enable_pdl
            )
            if self.enable_pdl:
                self._persistent_engine._ensure_loaded(
                    kname, device_ordinal=dev_ord, enable_pdl=False
                )
        self._persistent_engine._get_router_split_workspace(
            dev, max(2048, int(num_experts)), 16
        )

        w35a_loaded = self._fused_engine.warmup(device_ordinal=dev_ord)
        w37a_records = self._superopt_registry.warmup_all(
            device_ordinal=dev_ord, arch=eff_arch
        )
        w37f_loaded = self._lut_engine.warmup(device_ordinal=dev_ord, arch=eff_arch)

        qkv_zero_spill = True
        qkv_names: list[str] = []
        if need_quant_kv and attn_head_dim in (64, 128, 256):
            qkv_arts = self._quant_kv_engine.compile_all(
                arch=eff_arch, head_dim=int(attn_head_dim), enforce_zero_spill=True
            )
            for kname in qkv_arts:
                self._quant_kv_engine._ensure_loaded(kname)
                qkv_names.append(kname)
            qkv_zero_spill = all(a.stats.zero_spill for a in qkv_arts.values())

        all_zero_spill = (
            all(a.stats.zero_spill for a in w38a_arts.values())
            and all(r.zero_spill for r in w37a_records.values())
            and all(int(lk.lmem_bytes) == 0 for lk in w35a_loaded.values())
            and all(int(lk.lmem_bytes) == 0 for lk in w37f_loaded.values())
            and qkv_zero_spill
        )
        self._zero_spill_verified = bool(all_zero_spill)
        pdl_attr = getattr(self._persistent_engine.executor, "supports_pdl_launch_ex", False)
        pdl_ok = pdl_attr() if callable(pdl_attr) else bool(pdl_attr)
        self._pdl_active = bool(self.enable_pdl and pdl_ok)
        self._warmed_up = True

        loaded = sorted(
            set(w38a_arts.keys())
            | set(w35a_loaded.keys())
            | {r.entry_name for r in w37a_records.values()}
            | set(w37f_loaded.keys())
            | set(qkv_names)
        )
        return {
            "cuda_active": True,
            "arch": eff_arch,
            "zero_spill_verified": self._zero_spill_verified,
            "pdl_active": self._pdl_active,
            "hlxb_records": {k: v.to_dict() for k, v in w37a_records.items()},
            "kernels_loaded": loaded,
        }

    def close(self) -> None:
        for obj in (
            self._persistent_engine,
            self._fused_engine,
            self._superopt_registry,
            self._lut_engine,
            self._quant_kv_engine,
            self._conv1d_engine,
        ):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass


# =============================================================================
# Section 4: Weight Extraction Helper (Zero Weight Duplication!)
# =============================================================================
def _detect_add_one_rmsnorm(norm_mod: Any) -> bool:
    """Detect whether RMSNorm uses Qwen4 `(1 + weight)` convention vs standard `weight`."""
    if hasattr(norm_mod, "add_one"):
        return bool(getattr(norm_mod, "add_one"))
    cls_name = type(norm_mod).__name__
    if "Gated" in cls_name:
        return False
    return True


def _has_hybrid_compressed_moe_tiers(experts: Any) -> bool:
    """Return True if `experts` holds non-empty Hero/Warm/Cold E8/NVFP4 compressed tiers."""
    for dict_attr in (
        "hero_up",
        "hero_down",
        "hero_gate",
        "warm_up",
        "warm_down",
        "warm_gate",
        "_hero_fast",
        "_warm_fast",
        "_hero_batched",
        "_warm_batched",
        "_warm_fp8_batched",
        "_cold_nvfp4_batched",
    ):
        val = getattr(experts, dict_attr, None)
        if isinstance(val, Mapping) and len(val) > 0:
            return True
    for obj_attr in (
        "cold_e8_up",
        "cold_e8_down",
        "cold_e8_gate",
        "cold_up",
        "cold_down",
        "cold_gate",
        "_warm_fused_pack",
        "_warm_down_pack",
        "_cold_fused_meta",
        "_cold_zero_sync_gate_up_pack",
        "_cold_zero_sync_down_pack",
    ):
        if getattr(experts, obj_attr, None) is not None:
            return True
    for flag_attr in ("_mixed_has_hero", "_mixed_has_warm", "_mixed_has_cold", "_hero_fp8_promoted", "_warm_fp8_promoted", "_cold_nvfp4_promoted"):
        if bool(getattr(experts, flag_attr, False)):
            return True
    return False


def _validate_packed_lut2_pool(
    pool: Any,
    *,
    tag: str,
    expected_n_rows: int,
    expected_k_cols: int,
    device: Any,
    min_num_experts: int = 1,
) -> int:
    """Strictly verify a `PackedLUT2BitMoEExpertPool` before any `.cubin` launch; returns `num_experts`."""
    if pool is None:
        raise ValueError(f"Missing LUT2 pool for {tag}")
    n_exp = int(getattr(pool, "num_experts", 0) or 0)
    n_rows = int(getattr(pool, "n_rows", 0) or 0)
    k_cols = int(getattr(pool, "k_cols", 0) or 0)
    if n_exp < min_num_experts:
        raise ValueError(f"LUT2 pool {tag} num_experts={n_exp} < required {min_num_experts}")
    if n_rows != int(expected_n_rows) or k_cols != int(expected_k_cols):
        raise ValueError(
            f"LUT2 pool {tag} shape ({n_rows}, {k_cols}) != expected ({expected_n_rows}, {expected_k_cols})"
        )
    for field_name in ("codes_u32", "scales", "codebooks", "codebooks_f16x2"):
        t = getattr(pool, field_name, None)
        if field_name == "codebooks_f16x2" and t is None:
            continue
        if not _is_torch_tensor(t):
            raise ValueError(f"LUT2 pool {tag}.{field_name} must be a torch.Tensor on {device}")
        if t.device != device:
            raise ValueError(f"LUT2 pool {tag}.{field_name} device {t.device} != layer device {device}")
        if not t.is_contiguous():
            raise ValueError(f"LUT2 pool {tag}.{field_name} must be contiguous")
    codes = pool.codes_u32
    if codes.ndim != 3 or int(codes.shape[0]) < n_exp or int(codes.shape[1]) != n_rows:
        raise ValueError(
            f"LUT2 pool {tag}.codes_u32 shape {tuple(codes.shape)} invalid for ({n_exp}, {n_rows}, *)"
        )
    if pool.scales.ndim != 3 or int(pool.scales.shape[0]) < n_exp or int(pool.scales.shape[1]) != n_rows:
        raise ValueError(
            f"LUT2 pool {tag}.scales shape {tuple(pool.scales.shape)} invalid for ({n_exp}, {n_rows}, *)"
        )
    return n_exp


def _validate_lut2_projection_pool(
    pool: Any,
    *,
    tag: str,
    num_experts: int,
    expected_n_rows: int,
    expected_k_cols: int,
    device: Any,
    require_full_coverage: bool,
) -> tuple[bool, int]:
    """Validate either `DualStageLUT2ProjectionPool` or `PackedLUT2BitMoEExpertPool`.

    Returns `(is_dual_stage, covered_expert_count)`. Raises `ValueError` fail-closed on
    ANY dimension mismatch, CPU/device mismatch, out-of-bounds slot LUT, or partial coverage!
    """
    if pool is None:
        raise ValueError(f"Missing LUT2 projection pool {tag}")

    if hasattr(pool, "stage1_pool"):
        # Wave 38C `DualStageLUT2ProjectionPool`
        p_n_rows = int(getattr(pool, "n_rows", 0) or 0)
        p_k_cols = int(getattr(pool, "k_cols", 0) or 0)
        p_num_exp = int(getattr(pool, "num_experts", 0) or 0)
        if p_n_rows != int(expected_n_rows) or p_k_cols != int(expected_k_cols):
            raise ValueError(
                f"DualStage LUT2 {tag} shape ({p_n_rows}, {p_k_cols}) != ({expected_n_rows}, {expected_k_cols})"
            )
        if p_num_exp < int(num_experts):
            raise ValueError(
                f"DualStage LUT2 {tag} num_experts={p_num_exp} < router num_experts={num_experts}"
            )
        s1_cap = 0
        if pool.stage1_pool is not None:
            s1_cap = _validate_packed_lut2_pool(
                pool.stage1_pool,
                tag=f"{tag}.stage1",
                expected_n_rows=expected_n_rows,
                expected_k_cols=expected_k_cols,
                device=device,
                min_num_experts=1,
            )
        s2_cap = 0
        if getattr(pool, "stage2_pool", None) is not None:
            s2_cap = _validate_packed_lut2_pool(
                pool.stage2_pool,
                tag=f"{tag}.stage2",
                expected_n_rows=expected_n_rows,
                expected_k_cols=expected_k_cols,
                device=device,
                min_num_experts=1,
            )
        fp8_cap = 0
        w_fp8 = getattr(pool, "warm_fp8_weights_u8", None)
        w_sc = getattr(pool, "warm_fp8_scales_f32", None)
        if w_fp8 is not None:
            if not _is_torch_tensor(w_fp8) or not _is_torch_tensor(w_sc):
                raise ValueError(f"DualStage LUT2 {tag} warm_fp8 tensors must be torch.Tensor")
            if w_fp8.device != device or w_sc.device != device:
                raise ValueError(f"DualStage LUT2 {tag} warm_fp8 device mismatch vs {device}")
            if not w_fp8.is_contiguous() or not w_sc.is_contiguous():
                raise ValueError(f"DualStage LUT2 {tag} warm_fp8 tensors must be contiguous")
            if (
                w_fp8.ndim != 3
                or int(w_fp8.shape[1]) != int(expected_n_rows)
                or int(w_fp8.shape[2]) != int(expected_k_cols)
            ):
                raise ValueError(f"DualStage LUT2 {tag} warm_fp8 shape {tuple(w_fp8.shape)} mismatch")
            fp8_cap = int(w_fp8.shape[0])

        # Strictly audit every slot LUT entry against physical pool capacity BEFORE any GPU launch!
        def _lut_list(attr_name: str, cap: int) -> list[int]:
            lut = getattr(pool, attr_name, None)
            if lut is None:
                return [-1] * num_experts
            if _is_torch_tensor(lut):
                if lut.device != device:
                    raise ValueError(f"DualStage LUT2 {tag}.{attr_name} device {lut.device} != {device}")
                vals = lut.detach().to(device="cpu").reshape(-1).tolist()
            else:
                vals = [int(v) for v in list(lut)]
            if len(vals) < num_experts:
                raise ValueError(
                    f"DualStage LUT2 {tag}.{attr_name} length {len(vals)} < num_experts {num_experts}"
                )
            for eid in range(num_experts):
                sv = int(vals[eid])
                if sv >= cap:
                    raise ValueError(
                        f"DualStage LUT2 {tag}.{attr_name}[{eid}]={sv} >= physical pool capacity {cap}"
                    )
            return [int(vals[i]) for i in range(num_experts)]

        s1_vals = _lut_list("stage1_slot_lut", s1_cap)
        _lut_list("stage2_slot_lut", s2_cap)
        fp8_vals = _lut_list("warm_fp8_slot_lut", fp8_cap)
        covered = sum(1 for eid in range(num_experts) if (s1_vals[eid] >= 0 or fp8_vals[eid] >= 0))
        if require_full_coverage and covered < num_experts:
            raise ValueError(
                f"hybrid_compressed_moe_unsupported: DualStage LUT2 {tag} covers only "
                f"{covered}/{num_experts} experts (partial Cold-only LUT2 cannot run as lut2_all)"
            )
        return True, covered

    # Raw Wave 37F `PackedLUT2BitMoEExpertPool`
    cap = _validate_packed_lut2_pool(
        pool,
        tag=tag,
        expected_n_rows=expected_n_rows,
        expected_k_cols=expected_k_cols,
        device=device,
        min_num_experts=int(num_experts) if require_full_coverage else 1,
    )
    return False, cap


def _validate_linear_ref(
    ref: ExtractedLinearRef,
    *,
    tag: str,
    device: Any,
    compute_dtype: Any,
    expected_in: int | None = None,
    expected_out: int | None = None,
) -> None:
    """Strictly verify a linear projection pointer before any `.cubin` launch."""
    torch = _get_torch()
    if expected_in is not None and int(ref.in_features) != int(expected_in):
        raise ValueError(f"{tag}.in_features={ref.in_features} != expected {expected_in}")
    if expected_out is not None and int(ref.out_features) != int(expected_out):
        raise ValueError(f"{tag}.out_features={ref.out_features} != expected {expected_out}")
    if ref.is_fp8:
        if ref.weight_fp8 is None or ref.weight_scale is None:
            raise ValueError(f"{tag} FP8 linear missing weight_fp8 or weight_scale")
        if ref.weight_fp8.device != device or ref.weight_scale.device != device:
            raise ValueError(f"{tag} FP8 tensor device mismatch vs {device}")
        if not ref.weight_fp8.is_contiguous() or not ref.weight_scale.is_contiguous():
            raise ValueError(f"{tag} FP8 tensors must be contiguous")
        if ref.weight_scale.dtype != torch.float32 or int(ref.weight_scale.numel()) != int(ref.out_features):
            raise ValueError(
                f"{tag}.weight_scale must be float32[{ref.out_features}], "
                f"got {ref.weight_scale.dtype}{tuple(ref.weight_scale.shape)}"
            )
    else:
        if ref.weight is None:
            raise ValueError(f"{tag} dense linear missing weight")
        if ref.weight.device != device:
            raise ValueError(f"{tag}.weight device {ref.weight.device} != {device}")
        if ref.weight.dtype != compute_dtype:
            raise ValueError(f"{tag}.weight dtype {ref.weight.dtype} != compute_dtype {compute_dtype}")
        if not ref.weight.is_contiguous():
            raise ValueError(f"{tag}.weight must be contiguous")
    if ref.bias is not None:
        if ref.bias.device != device or not ref.bias.is_contiguous() or int(ref.bias.numel()) != int(ref.out_features):
            raise ValueError(f"{tag}.bias invalid device/contiguity/shape vs {device}, {ref.out_features}")


def _extract_decoder_layer_weights(
    layer: Any,
    *,
    layer_idx: int,
) -> ExtractedLayerWeights:
    """Extract direct zero-copy weight references from a `Qwen4MoeTextDecoderLayer`."""
    torch = _get_torch()
    from .blackwell_persistent_layer_cubin import (
        HC_MIX_MEAN,
        HC_MIX_SIGMOID_MEAN,
        MAX_HC_STREAMS,
        MAX_ROUTER_EXPERTS_SMEM,
        MAX_ROUTER_TOP_K,
    )

    audit: dict[str, tuple[int, int]] = {}

    def _audit_tensor(tag: str, orig_t: Any, ext_t: Any) -> None:
        if orig_t is not None and ext_t is not None:
            audit[tag] = (int(orig_t.data_ptr()), int(ext_t.data_ptr()))

    def _extract_lin(tag: str, mod: Any) -> ExtractedLinearRef:
        ref = ExtractedLinearRef.from_module(mod)
        audit[tag] = (ref.orig_data_ptr, ref.current_data_ptr())
        return ref

    attn_hc = getattr(layer, "attn_hyper_connection", None)
    mlp_hc = getattr(layer, "mlp_hyper_connection", None)
    mlp = getattr(layer, "mlp", None)
    if attn_hc is None or mlp_hc is None or mlp is None:
        raise ValueError(
            "Decoder layer missing required Qwen4 submodules "
            "(attn_hyper_connection, mlp_hyper_connection, mlp)"
        )

    hc_streams = int(getattr(attn_hc, "hc_count", 0) or 0)
    hidden_size = int(getattr(attn_hc, "hidden_size", 0) or 0)
    mlp_hc_streams = int(getattr(mlp_hc, "hc_count", 0) or 0)
    mlp_hidden_size = int(getattr(mlp_hc, "hidden_size", 0) or 0)
    if hc_streams < 1 or hc_streams > MAX_HC_STREAMS or hidden_size < 2 or (hidden_size % 2) != 0:
        raise ValueError(
            f"Unsupported HC geometry: hc_streams={hc_streams}, hidden_size={hidden_size}"
        )
    if mlp_hc_streams != hc_streams or mlp_hidden_size != hidden_size:
        raise ValueError(
            f"Mismatched attn/mlp HC geometry: ({hc_streams}, {hidden_size}) != ({mlp_hc_streams}, {mlp_hidden_size})"
        )

    attn_hc_norm = getattr(attn_hc, "hc_norm", None)
    mlp_hc_norm = getattr(mlp_hc, "hc_norm", None)
    if attn_hc_norm is None or mlp_hc_norm is None:
        raise ValueError("Missing hc_norm on hyper_connection submodule")
    attn_hc_norm_w = attn_hc_norm.weight
    mlp_hc_norm_w = mlp_hc_norm.weight
    _audit_tensor("attn_hc_norm_w", attn_hc_norm.weight, attn_hc_norm_w)
    _audit_tensor("mlp_hc_norm_w", mlp_hc_norm.weight, mlp_hc_norm_w)

    compute_dtype = attn_hc_norm_w.dtype
    device = attn_hc_norm_w.device
    if compute_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"Unsupported compute dtype {compute_dtype}; compiled block requires float32 or bfloat16"
        )
    if device.type == "meta":
        raise ValueError("Cannot compile meta-device decoder layer")
    for n_tag, nw in (("attn_hc_norm_w", attn_hc_norm_w), ("mlp_hc_norm_w", mlp_hc_norm_w)):
        if nw.device != device or nw.dtype != compute_dtype or not nw.is_contiguous():
            raise ValueError(f"{n_tag} invalid device/dtype/contiguity")
        if int(nw.numel()) not in (hc_streams * hidden_size, hidden_size):
            raise ValueError(f"{n_tag} numel {int(nw.numel())} incompatible with S={hc_streams}, H={hidden_size}")

    # Validate activation function (SwiGLU / SiLU)
    experts = getattr(mlp, "experts", None)
    gate_router = getattr(mlp, "gate", None) or getattr(mlp, "router", None)
    if experts is None or gate_router is None:
        raise ValueError("MoE block missing `gate`/`router` or `experts`")
    hidden_act = str(getattr(experts, "hidden_act", "silu") or "silu").lower()
    if hidden_act not in ("silu", "swiglu"):
        raise ValueError(f"Unsupported expert activation {hidden_act!r}; expected 'silu'")

    # Detect sequence mixer kind
    lin_attn = getattr(layer, "linear_attn", None)
    self_attn = getattr(layer, "self_attn", None)
    if lin_attn is not None:
        layer_kind = LAYER_KIND_DELTANET
    elif self_attn is not None:
        layer_kind = LAYER_KIND_FULL_ATTN
    else:
        raise ValueError("Decoder layer has neither `linear_attn` nor `self_attn`")

    # Router metadata & strict pointer validation
    if hasattr(gate_router, "weight_fp8") and not hasattr(gate_router, "weight"):
        raise ValueError("FP8-quantized MoE router is unsupported by hlx_fused_hc_norm_router_topk_f32")
    router_w = getattr(gate_router, "weight", None)
    if not _is_torch_tensor(router_w) or router_w.ndim != 2:
        raise ValueError("MoE router missing 2D weight tensor")
    if router_w.device != device or router_w.dtype not in (torch.float32, torch.bfloat16) or not router_w.is_contiguous():
        raise ValueError(
            f"Unsupported router weight device={router_w.device}, dtype={router_w.dtype}, contig={router_w.is_contiguous()}"
        )
    if int(router_w.shape[1]) != hidden_size:
        raise ValueError(f"router_weight shape {tuple(router_w.shape)} incompatible with hidden_size={hidden_size}")
    _audit_tensor("router_weight", gate_router.weight, router_w)
    num_experts = int(getattr(gate_router, "num_experts", router_w.shape[0]))
    top_k = int(getattr(gate_router, "top_k", 8))
    if (
        num_experts != int(router_w.shape[0])
        or top_k < 1
        or top_k > MAX_ROUTER_TOP_K
        or top_k > num_experts
        or num_experts > MAX_ROUTER_EXPERTS_SMEM
    ):
        raise ValueError(f"Unsupported MoE routing E={num_experts}, K={top_k}, router_rows={int(router_w.shape[0])}")
    router_bias = getattr(gate_router, "bias", None)
    if router_bias is not None:
        if router_bias.device != device or not router_bias.is_contiguous() or int(router_bias.numel()) != num_experts:
            raise ValueError("Invalid router_bias device/contiguity/length")
        _audit_tensor("router_bias", gate_router.bias, router_bias)
    router_renorm = bool(getattr(gate_router, "norm_topk_prob", True))

    # Shared expert metadata
    shared_exp = getattr(mlp, "shared_expert", None)
    shared_gate = getattr(mlp, "shared_expert_gate", None)
    has_shared = shared_exp is not None
    sh_gate_ref = _extract_lin("shared_gate", shared_exp.gate_proj) if has_shared else None
    sh_up_ref = _extract_lin("shared_up", shared_exp.up_proj) if has_shared else None
    sh_down_ref = _extract_lin("shared_down", shared_exp.down_proj) if has_shared else None
    sh_sig_gate_ref = _extract_lin("shared_expert_gate", shared_gate) if shared_gate is not None else None
    shared_inter = sh_gate_ref.out_features if sh_gate_ref is not None else 0
    if has_shared:
        _validate_linear_ref(sh_gate_ref, tag="shared_gate", device=device, compute_dtype=compute_dtype, expected_in=hidden_size)
        _validate_linear_ref(sh_up_ref, tag="shared_up", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=shared_inter)
        _validate_linear_ref(sh_down_ref, tag="shared_down", device=device, compute_dtype=compute_dtype, expected_in=shared_inter, expected_out=hidden_size)
    if sh_sig_gate_ref is not None:
        _validate_linear_ref(sh_sig_gate_ref, tag="shared_expert_gate", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=1)

    # Expert weight representation (Dense 3D, FP8 bank, LUT-2Bit Cold, or Mixed — STRICT FAIL-CLOSED!)
    cold_lut2_layer = getattr(experts, "_cold_lut2_layer", None) or getattr(experts, "cold_lut2_layer", None)
    cold_gate_pool = (
        getattr(cold_lut2_layer, "gate_pool", None)
        if cold_lut2_layer is not None
        else getattr(experts, "cold_lut2_gate_pool", None)
    )
    cold_up_pool = (
        getattr(cold_lut2_layer, "up_pool", None)
        if cold_lut2_layer is not None
        else getattr(experts, "cold_lut2_up_pool", None)
    )
    cold_down_pool = (
        getattr(cold_lut2_layer, "down_pool", None)
        if cold_lut2_layer is not None
        else getattr(experts, "cold_lut2_down_pool", None)
    )
    has_lut2 = cold_gate_pool is not None and cold_up_pool is not None and cold_down_pool is not None
    has_hybrid_tiers = _has_hybrid_compressed_moe_tiers(experts)

    has_fp8_bank = (
        hasattr(experts, "gate_fp8")
        and hasattr(experts, "up_fp8")
        and hasattr(experts, "down_fp8")
        and getattr(experts, "gate_fp8") is not None
    )
    has_dense_3d = (
        hasattr(experts, "gate_up_proj")
        and hasattr(experts, "down_proj")
        and _is_torch_tensor(getattr(experts, "gate_up_proj"))
        and _is_torch_tensor(getattr(experts, "down_proj"))
    )

    experts_gate_up: Any = None
    experts_down: Any = None
    experts_gate_fp8: Any = None
    experts_gate_scale: Any = None
    experts_up_fp8: Any = None
    experts_up_scale: Any = None
    experts_down_fp8: Any = None
    experts_down_scale: Any = None
    cold_eid_map: Any = None
    noncold_eid_map: Any = None
    has_noncold_down = True
    moe_inter = 0

    if has_lut2 and not has_fp8_bank and not has_dense_3d:
        # Fail-closed guard: NEVER misclassify a partial-coverage Hybrid/Compressed MoE
        # (like `Qwen4CompressedE8Experts` with Hero NVFP4+SVD / Warm FP8 + Cold-only `.hlx_lut2`)
        # as `"lut2_all"` — that would index past physical `codes_u32` capacity!
        if has_hybrid_tiers:
            raise ValueError(
                f"hybrid_compressed_moe_unsupported: {type(experts).__name__} contains Hero/Warm/E8 "
                f"compressed tiers alongside Cold LUT2; keeping original layer fail-closed"
            )
        moe_inter = int(getattr(cold_gate_pool, "n_rows", 0) or 0)
        if moe_inter < 2 or (moe_inter % 2) != 0:
            raise ValueError(f"Invalid LUT2 moe_intermediate={moe_inter}")
        _validate_lut2_projection_pool(
            cold_gate_pool,
            tag="cold_lut2_gate",
            num_experts=num_experts,
            expected_n_rows=moe_inter,
            expected_k_cols=hidden_size,
            device=device,
            require_full_coverage=True,
        )
        _validate_lut2_projection_pool(
            cold_up_pool,
            tag="cold_lut2_up",
            num_experts=num_experts,
            expected_n_rows=moe_inter,
            expected_k_cols=hidden_size,
            device=device,
            require_full_coverage=True,
        )
        _validate_lut2_projection_pool(
            cold_down_pool,
            tag="cold_lut2_down",
            num_experts=num_experts,
            expected_n_rows=hidden_size,
            expected_k_cols=moe_inter,
            device=device,
            require_full_coverage=True,
        )
        experts_mode = "lut2_all"
        has_noncold_down = False
        cold_eid_map = torch.arange(num_experts, dtype=torch.int32, device=device)
        tier_lut = torch.full((num_experts,), TIER_ID_E8, dtype=torch.int32, device=device)
    elif has_lut2 and (has_fp8_bank or has_dense_3d):
        if has_hybrid_tiers:
            raise ValueError(
                f"hybrid_compressed_moe_unsupported: {type(experts).__name__} mixes compressed tiers with LUT2"
            )
        experts_mode = "mixed_fp8_lut2" if has_fp8_bank else "mixed_dense_lut2"
        cold_eids = set(
            int(e)
            for e in (
                getattr(experts, "_cold_lut2_eids", None)
                or getattr(cold_lut2_layer, "cold_expert_ids", None)
                or getattr(cold_lut2_layer, "expert_ids", None)
                or ()
            )
        )
        if has_fp8_bank:
            experts_gate_fp8 = experts.gate_fp8.view(torch.uint8)
            experts_gate_scale = experts.gate_scale
            experts_up_fp8 = experts.up_fp8.view(torch.uint8)
            experts_up_scale = experts.up_scale
            experts_down_fp8 = experts.down_fp8.view(torch.uint8)
            experts_down_scale = experts.down_scale
            for t_name, t_obj in (
                ("experts_gate_fp8", experts_gate_fp8),
                ("experts_gate_scale", experts_gate_scale),
                ("experts_up_fp8", experts_up_fp8),
                ("experts_up_scale", experts_up_scale),
                ("experts_down_fp8", experts_down_fp8),
                ("experts_down_scale", experts_down_scale),
            ):
                if t_obj.device != device or not t_obj.is_contiguous():
                    raise ValueError(f"{t_name} device/contiguity invalid")
            _audit_tensor("experts_gate_fp8", experts.gate_fp8, experts_gate_fp8)
            _audit_tensor("experts_up_fp8", experts.up_fp8, experts_up_fp8)
            _audit_tensor("experts_down_fp8", experts.down_fp8, experts_down_fp8)
            moe_inter = int(experts.gate_fp8.shape[1])
            noncold_cap = int(experts.gate_fp8.shape[0])
            if (
                int(experts.up_fp8.shape[0]) < noncold_cap
                or int(experts.down_fp8.shape[0]) < noncold_cap
                or int(experts.gate_fp8.shape[2]) != hidden_size
                or int(experts.down_fp8.shape[1]) != hidden_size
                or int(experts.down_fp8.shape[2]) != moe_inter
            ):
                raise ValueError("Mixed FP8 expert bank shape mismatch")
        else:
            experts_gate_up = experts.gate_up_proj
            experts_down = experts.down_proj
            if (
                experts_gate_up.device != device
                or experts_down.device != device
                or not experts_gate_up.is_contiguous()
                or not experts_down.is_contiguous()
                or experts_gate_up.dtype != compute_dtype
                or experts_down.dtype != compute_dtype
            ):
                raise ValueError("Mixed dense expert bank device/dtype/contiguity mismatch")
            _audit_tensor("experts_gate_up_proj", experts.gate_up_proj, experts_gate_up)
            _audit_tensor("experts_down_proj", experts.down_proj, experts_down)
            moe_inter = int(experts.gate_up_proj.shape[1]) // 2
            noncold_cap = int(experts.gate_up_proj.shape[0])
            if (
                int(experts_gate_up.shape[1]) != 2 * moe_inter
                or int(experts_gate_up.shape[2]) != hidden_size
                or int(experts_down.shape[0]) < noncold_cap
                or int(experts_down.shape[1]) != hidden_size
                or int(experts_down.shape[2]) != moe_inter
            ):
                raise ValueError("Mixed dense expert bank shape mismatch")

        g_dual, g_cap = _validate_lut2_projection_pool(
            cold_gate_pool,
            tag="mixed_cold_gate",
            num_experts=num_experts,
            expected_n_rows=moe_inter,
            expected_k_cols=hidden_size,
            device=device,
            require_full_coverage=False,
        )
        _validate_lut2_projection_pool(
            cold_up_pool,
            tag="mixed_cold_up",
            num_experts=num_experts,
            expected_n_rows=moe_inter,
            expected_k_cols=hidden_size,
            device=device,
            require_full_coverage=False,
        )
        _validate_lut2_projection_pool(
            cold_down_pool,
            tag="mixed_cold_down",
            num_experts=num_experts,
            expected_n_rows=hidden_size,
            expected_k_cols=moe_inter,
            device=device,
            require_full_coverage=False,
        )

        cold_map_list = [-1] * num_experts
        noncold_map_list = [-1] * num_experts
        tier_list = [TIER_ID_FP8] * num_experts
        if g_dual:
            for eid in sorted(cold_eids):
                if 0 <= eid < num_experts:
                    cold_map_list[eid] = eid
                    tier_list[eid] = TIER_ID_E8
        elif cold_lut2_layer is not None and hasattr(cold_lut2_layer, "eid_to_slot"):
            c_map = cold_lut2_layer.eid_to_slot
            for eid, slot in c_map.items():
                if 0 <= int(eid) < num_experts:
                    if int(slot) < 0 or int(slot) >= g_cap:
                        raise ValueError(f"Mixed LUT2 slot {slot} out of bounds [0, {g_cap})")
                    cold_map_list[int(eid)] = int(slot)
                    tier_list[int(eid)] = TIER_ID_E8
        else:
            for slot_i, eid in enumerate(sorted(cold_eids)):
                if 0 <= eid < num_experts:
                    if slot_i >= g_cap:
                        raise ValueError(f"Mixed LUT2 slot {slot_i} >= physical pool capacity {g_cap}")
                    cold_map_list[eid] = slot_i
                    tier_list[eid] = TIER_ID_E8
        for eid in range(num_experts):
            if cold_map_list[eid] < 0:
                if eid >= noncold_cap:
                    raise ValueError(
                        f"Mixed expert {eid} uncovered by cold LUT2 and >= non-cold bank size {noncold_cap}"
                    )
                noncold_map_list[eid] = eid
        cold_eid_map = torch.tensor(cold_map_list, dtype=torch.int32, device=device)
        noncold_eid_map = torch.tensor(noncold_map_list, dtype=torch.int32, device=device)
        tier_lut = torch.tensor(tier_list, dtype=torch.int32, device=device)
    elif has_fp8_bank and not has_hybrid_tiers:
        experts_mode = "fp8_bank"
        experts_gate_fp8 = experts.gate_fp8.view(torch.uint8)
        experts_gate_scale = experts.gate_scale
        experts_up_fp8 = experts.up_fp8.view(torch.uint8)
        experts_up_scale = experts.up_scale
        experts_down_fp8 = experts.down_fp8.view(torch.uint8)
        experts_down_scale = experts.down_scale
        for t_name, t_obj in (
            ("experts_gate_fp8", experts_gate_fp8),
            ("experts_gate_scale", experts_gate_scale),
            ("experts_up_fp8", experts_up_fp8),
            ("experts_up_scale", experts_up_scale),
            ("experts_down_fp8", experts_down_fp8),
            ("experts_down_scale", experts_down_scale),
        ):
            if t_obj.device != device or not t_obj.is_contiguous():
                raise ValueError(f"{t_name} device/contiguity invalid")
        moe_inter = int(experts.gate_fp8.shape[1])
        if (
            int(experts.gate_fp8.shape[0]) < num_experts
            or int(experts.up_fp8.shape[0]) < num_experts
            or int(experts.down_fp8.shape[0]) < num_experts
            or int(experts.gate_fp8.shape[2]) != hidden_size
            or int(experts.down_fp8.shape[1]) != hidden_size
            or int(experts.down_fp8.shape[2]) != moe_inter
        ):
            raise ValueError("FP8 expert bank shape mismatch vs router geometry")
        _audit_tensor("experts_gate_fp8", experts.gate_fp8, experts_gate_fp8)
        _audit_tensor("experts_up_fp8", experts.up_fp8, experts_up_fp8)
        _audit_tensor("experts_down_fp8", experts.down_fp8, experts_down_fp8)
        tier_lut = (
            getattr(experts, "tier_lut", None)
            if getattr(experts, "tier_lut", None) is not None
            else torch.zeros((num_experts,), dtype=torch.int32, device=device)
        )
    elif has_dense_3d and not has_hybrid_tiers:
        experts_mode = "dense"
        experts_gate_up = experts.gate_up_proj
        experts_down = experts.down_proj
        if (
            experts_gate_up.device != device
            or experts_down.device != device
            or not experts_gate_up.is_contiguous()
            or not experts_down.is_contiguous()
        ):
            raise ValueError("Dense expert tensors must reside contiguously on layer device")
        if experts_gate_up.dtype != compute_dtype or experts_down.dtype != compute_dtype:
            raise ValueError(
                f"Expert weight dtype ({experts_gate_up.dtype}) != compute_dtype ({compute_dtype})"
            )
        if int(experts_gate_up.shape[1]) % 2 != 0:
            raise ValueError(f"gate_up_proj dim 1 ({experts_gate_up.shape[1]}) must be even")
        moe_inter = int(experts_gate_up.shape[1]) // 2
        if (
            int(experts_gate_up.shape[0]) < num_experts
            or int(experts_down.shape[0]) < num_experts
            or int(experts_gate_up.shape[2]) != hidden_size
            or int(experts_down.shape[1]) != hidden_size
            or int(experts_down.shape[2]) != moe_inter
        ):
            raise ValueError(
                f"Dense expert bank shapes {tuple(experts_gate_up.shape)} / {tuple(experts_down.shape)} "
                f"incompatible with E={num_experts}, H={hidden_size}, I={moe_inter}"
            )
        _audit_tensor("experts_gate_up_proj", experts.gate_up_proj, experts_gate_up)
        _audit_tensor("experts_down_proj", experts.down_proj, experts_down)
        tier_lut = (
            getattr(experts, "tier_lut", None)
            if getattr(experts, "tier_lut", None) is not None
            else torch.zeros((num_experts,), dtype=torch.int32, device=device)
        )
    else:
        reason_prefix = (
            "hybrid_compressed_moe_unsupported" if has_hybrid_tiers else "unsupported_experts"
        )
        raise ValueError(
            f"{reason_prefix}: {type(experts).__name__}; "
            "compiled block requires full-coverage dense, FP8 bank, or full-coverage LUT-2Bit pools"
        )

    if moe_inter < 2 or (moe_inter % 2) != 0:
        raise ValueError(f"moe_intermediate ({moe_inter}) must be positive and even")

    # Hyper-connection mix / inject weights (supporting both full low-rank Qwen4 & mean HC)
    attn_has_lr = (
        getattr(attn_hc, "input_mix_weight_down", None) is not None
        and getattr(attn_hc, "input_mix_weight_up", None) is not None
    )
    mlp_has_lr = (
        getattr(mlp_hc, "input_mix_weight_down", None) is not None
        and getattr(mlp_hc, "input_mix_weight_up", None) is not None
    )

    attn_mix_down_ref = _extract_lin("attn_hc_mix_down", attn_hc.input_mix_weight_down) if attn_has_lr else None
    attn_mix_up_ref = _extract_lin("attn_hc_mix_up", attn_hc.input_mix_weight_up) if attn_has_lr else None
    attn_inject_ref = (
        _extract_lin("attn_hc_inject", attn_hc.block_inject_weight)
        if getattr(attn_hc, "block_inject_weight", None) is not None
        else None
    )
    mlp_mix_down_ref = _extract_lin("mlp_hc_mix_down", mlp_hc.input_mix_weight_down) if mlp_has_lr else None
    mlp_mix_up_ref = _extract_lin("mlp_hc_mix_up", mlp_hc.input_mix_weight_up) if mlp_has_lr else None
    mlp_inject_ref = (
        _extract_lin("mlp_hc_inject", mlp_hc.block_inject_weight)
        if getattr(mlp_hc, "block_inject_weight", None) is not None
        else None
    )
    sd = hc_streams * hidden_size
    if attn_has_lr:
        _validate_linear_ref(attn_mix_down_ref, tag="attn_hc_mix_down", device=device, compute_dtype=compute_dtype, expected_in=sd)
        _validate_linear_ref(attn_mix_up_ref, tag="attn_hc_mix_up", device=device, compute_dtype=compute_dtype, expected_in=attn_mix_down_ref.out_features, expected_out=sd)
    if attn_inject_ref is not None:
        _validate_linear_ref(attn_inject_ref, tag="attn_hc_inject", device=device, compute_dtype=compute_dtype, expected_in=sd, expected_out=hc_streams)
    if mlp_has_lr:
        _validate_linear_ref(mlp_mix_down_ref, tag="mlp_hc_mix_down", device=device, compute_dtype=compute_dtype, expected_in=sd)
        _validate_linear_ref(mlp_mix_up_ref, tag="mlp_hc_mix_up", device=device, compute_dtype=compute_dtype, expected_in=mlp_mix_down_ref.out_features, expected_out=sd)
    if mlp_inject_ref is not None:
        _validate_linear_ref(mlp_inject_ref, tag="mlp_hc_inject", device=device, compute_dtype=compute_dtype, expected_in=sd, expected_out=hc_streams)

    ext = ExtractedLayerWeights(
        layer_idx=int(layer_idx),
        layer_kind=layer_kind,
        hidden_size=hidden_size,
        hc_streams=hc_streams,
        num_experts=num_experts,
        top_k=top_k,
        moe_intermediate=moe_inter,
        shared_intermediate=shared_inter,
        compute_dtype=compute_dtype,
        device=device,
        attn_hc_norm_w=attn_hc_norm_w,
        attn_hc_eps=float(getattr(attn_hc_norm, "eps", 1e-6)),
        attn_hc_add_one=_detect_add_one_rmsnorm(attn_hc_norm),
        attn_hc_has_lowrank=attn_has_lr,
        attn_hc_mix_down=attn_mix_down_ref,
        attn_hc_mix_up=attn_mix_up_ref,
        attn_hc_inject=attn_inject_ref,
        mlp_hc_norm_w=mlp_hc_norm_w,
        mlp_hc_eps=float(getattr(mlp_hc_norm, "eps", 1e-6)),
        mlp_hc_add_one=_detect_add_one_rmsnorm(mlp_hc_norm),
        mlp_hc_has_lowrank=mlp_has_lr,
        mlp_hc_mix_down=mlp_mix_down_ref,
        mlp_hc_mix_up=mlp_mix_up_ref,
        mlp_hc_inject=mlp_inject_ref,
        mlp_hc_mix_mode=HC_MIX_SIGMOID_MEAN if mlp_has_lr else HC_MIX_MEAN,
        router_weight=router_w,
        router_bias=router_bias,
        router_renormalize=router_renorm,
        tier_lut=tier_lut.to(device=device, dtype=torch.int32).contiguous(),
        experts_mode=experts_mode,
        experts_gate_up_proj=experts_gate_up,
        experts_down_proj=experts_down,
        experts_gate_fp8=experts_gate_fp8,
        experts_gate_scale=experts_gate_scale,
        experts_up_fp8=experts_up_fp8,
        experts_up_scale=experts_up_scale,
        experts_down_fp8=experts_down_fp8,
        experts_down_scale=experts_down_scale,
        cold_lut2_gate_pool=cold_gate_pool,
        cold_lut2_up_pool=cold_up_pool,
        cold_lut2_down_pool=cold_down_pool,
        cold_lut2_eid_to_slot=cold_eid_map,
        noncold_eid_to_slot=noncold_eid_map,
        has_noncold_down=has_noncold_down,
        has_shared_expert=has_shared,
        shared_gate_proj=sh_gate_ref,
        shared_up_proj=sh_up_ref,
        shared_down_proj=sh_down_ref,
        shared_expert_gate=sh_sig_gate_ref,
        weight_ptr_audit=audit,
    )

    if layer_kind == LAYER_KIND_DELTANET:
        hk = int(getattr(lin_attn, "num_k_heads"))
        hv = int(getattr(lin_attn, "num_v_heads"))
        dk = int(getattr(lin_attn, "head_k_dim"))
        dv = int(getattr(lin_attn, "head_v_dim"))
        if hk < 1 or hv < hk or (hv % hk) != 0 or dk < 2 or dv < 2 or dk > 256 or dv > 256:
            raise ValueError(f"Unsupported DeltaNet geometry H_k={hk}, H_v={hv}, D_k={dk}, D_v={dv}")
        conv_dim = int(getattr(lin_attn, "conv_dim", 2 * hk * dk + hv * dv))
        conv_ks = int(getattr(lin_attn, "conv_kernel_size", 4))
        if conv_dim != (2 * hk * dk + hv * dv) or conv_ks < 1:
            raise ValueError(f"Invalid DeltaNet conv_dim={conv_dim} or conv_kernel_size={conv_ks}")
        ext.dn_num_k_heads = hk
        ext.dn_num_v_heads = hv
        ext.dn_head_k_dim = dk
        ext.dn_head_v_dim = dv
        ext.dn_conv_dim = conv_dim
        ext.dn_conv_kernel_size = conv_ks
        ext.dn_in_proj_qkv = _extract_lin("dn_in_proj_qkv", lin_attn.in_proj_qkv)
        ext.dn_in_proj_z = _extract_lin("dn_in_proj_z", lin_attn.in_proj_z)
        ext.dn_in_proj_b = _extract_lin("dn_in_proj_b", lin_attn.in_proj_b)
        ext.dn_in_proj_a = _extract_lin("dn_in_proj_a", lin_attn.in_proj_a)
        _validate_linear_ref(ext.dn_in_proj_qkv, tag="dn_in_proj_qkv", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=conv_dim)
        _validate_linear_ref(ext.dn_in_proj_z, tag="dn_in_proj_z", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=hv * dv)
        _validate_linear_ref(ext.dn_in_proj_b, tag="dn_in_proj_b", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=hv)
        _validate_linear_ref(ext.dn_in_proj_a, tag="dn_in_proj_a", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=hv)
        ext.dn_conv1d_weight = lin_attn.conv1d.weight
        ext.dn_conv1d_bias = getattr(lin_attn.conv1d, "bias", None)
        if (
            ext.dn_conv1d_weight.device != device
            or not ext.dn_conv1d_weight.is_contiguous()
            or tuple(ext.dn_conv1d_weight.shape) != (conv_dim, 1, conv_ks)
        ):
            raise ValueError(f"Invalid dn_conv1d_weight shape/device: {tuple(ext.dn_conv1d_weight.shape)}")
        _audit_tensor("dn_conv1d_weight", lin_attn.conv1d.weight, ext.dn_conv1d_weight)
        ext.dn_a_log = lin_attn.A_log
        ext.dn_dt_bias = lin_attn.dt_bias
        if (
            ext.dn_a_log.device != device
            or ext.dn_dt_bias.device != device
            or int(ext.dn_a_log.numel()) != hv
            or int(ext.dn_dt_bias.numel()) != hv
        ):
            raise ValueError("Invalid DeltaNet A_log / dt_bias device or shape")
        _audit_tensor("dn_a_log", lin_attn.A_log, ext.dn_a_log)
        _audit_tensor("dn_dt_bias", lin_attn.dt_bias, ext.dn_dt_bias)
        dn_norm = getattr(lin_attn, "norm", None)
        if dn_norm is not None:
            ext.dn_norm_weight = dn_norm.weight
            ext.dn_norm_eps = float(getattr(dn_norm, "variance_epsilon", getattr(dn_norm, "eps", 1e-6)))
            if ext.dn_norm_weight.device != device or int(ext.dn_norm_weight.numel()) != dv:
                raise ValueError("Invalid DeltaNet norm.weight device or length")
            _audit_tensor("dn_norm_weight", dn_norm.weight, ext.dn_norm_weight)
        ext.dn_out_proj = _extract_lin("dn_out_proj", lin_attn.out_proj)
        _validate_linear_ref(ext.dn_out_proj, tag="dn_out_proj", device=device, compute_dtype=compute_dtype, expected_in=hv * dv, expected_out=hidden_size)
    else:
        from .hlx_blackwell_fused_transformer_cubins import MAX_ROPE_HEAD_DIM

        hd = int(getattr(self_attn, "head_dim"))
        if hd < 2 or (hd % 2) != 0 or hd > MAX_ROPE_HEAD_DIM:
            raise ValueError(f"Unsupported Full-Attn head_dim={hd} (must be even and <= {MAX_ROPE_HEAD_DIM})")
        q_ref = _extract_lin("attn_q_proj", self_attn.q_proj)
        k_ref = _extract_lin("attn_k_proj", self_attn.k_proj)
        v_ref = _extract_lin("attn_v_proj", self_attn.v_proj)
        o_ref = _extract_lin("attn_o_proj", self_attn.o_proj)
        h_kv = k_ref.out_features // hd
        h_q_from_o = o_ref.in_features // hd
        q_gated = q_ref.out_features == (2 * h_q_from_o * hd)
        if not q_gated and q_ref.out_features != (h_q_from_o * hd):
            raise ValueError(
                f"Incompatible Full-Attn q_proj out_features={q_ref.out_features} for H_q={h_q_from_o}, D={hd}"
            )
        if h_kv < 1 or h_q_from_o < h_kv or (h_q_from_o % h_kv) != 0:
            raise ValueError(f"Unsupported GQA geometry H_q={h_q_from_o}, H_kv={h_kv}")
        _validate_linear_ref(q_ref, tag="attn_q_proj", device=device, compute_dtype=compute_dtype, expected_in=hidden_size)
        _validate_linear_ref(k_ref, tag="attn_k_proj", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=h_kv * hd)
        _validate_linear_ref(v_ref, tag="attn_v_proj", device=device, compute_dtype=compute_dtype, expected_in=hidden_size, expected_out=h_kv * hd)
        _validate_linear_ref(o_ref, tag="attn_o_proj", device=device, compute_dtype=compute_dtype, expected_in=h_q_from_o * hd, expected_out=hidden_size)
        ext.attn_num_q_heads = h_q_from_o
        ext.attn_num_kv_heads = h_kv
        ext.attn_head_dim = hd
        ext.attn_scaling = float(getattr(self_attn, "scaling", hd**-0.5))
        ext.attn_q_gated = q_gated
        ext.attn_q_proj = q_ref
        ext.attn_k_proj = k_ref
        ext.attn_v_proj = v_ref
        ext.attn_o_proj = o_ref
        qn = getattr(self_attn, "q_norm", None)
        kn = getattr(self_attn, "k_norm", None)
        if qn is not None:
            if qn.weight.device != device or not qn.weight.is_contiguous() or int(qn.weight.numel()) != hd:
                raise ValueError("Invalid attn q_norm.weight device/contiguity/length")
            ext.attn_q_norm_w = qn.weight
            ext.attn_qk_eps = float(getattr(qn, "eps", 1e-6))
            ext.attn_qk_add_one = _detect_add_one_rmsnorm(qn)
            _audit_tensor("attn_q_norm_w", qn.weight, ext.attn_q_norm_w)
        if kn is not None:
            if kn.weight.device != device or not kn.weight.is_contiguous() or int(kn.weight.numel()) != hd:
                raise ValueError("Invalid attn k_norm.weight device/contiguity/length")
            ext.attn_k_norm_w = kn.weight
            _audit_tensor("attn_k_norm_w", kn.weight, ext.attn_k_norm_w)

    return ext


# =============================================================================
# Section 5: Drop-In Compiled Zero-Python Decoder Block (`Qwen4CompiledDecodeBlock`)
# =============================================================================
_COMPILED_BLOCK_NN_CLS: Any = None


def _get_compiled_block_nn_cls() -> Any:
    """Lazily construct the genuine `torch.nn.Module` subclass without top-level `torch`."""
    global _COMPILED_BLOCK_NN_CLS
    if _COMPILED_BLOCK_NN_CLS is None:
        torch = _get_torch()

        class _Qwen4CompiledDecodeBlockModule(Qwen4CompiledDecodeBlock, torch.nn.Module):
            pass

        _Qwen4CompiledDecodeBlockModule.__name__ = "Qwen4CompiledDecodeBlock"
        _Qwen4CompiledDecodeBlockModule.__qualname__ = "Qwen4CompiledDecodeBlock"
        _COMPILED_BLOCK_NN_CLS = _Qwen4CompiledDecodeBlockModule
    return _COMPILED_BLOCK_NN_CLS


class Qwen4CompiledDecodeBlock:
    """Drop-in zero-Python compiled `B=1` Blackwell `.cubin` decoder block.

    Wraps an existing `Qwen4MoeTextDecoderLayer` with **ZERO weight duplication**
    (verified via `data_ptr()` equality!). Every instance is a genuine
    `torch.nn.Module` (compatible with `nn.ModuleList`, hooks, `.eval()`), while
    keeping `torch`/`triton` strictly lazily imported at module load time!
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> "Qwen4CompiledDecodeBlock":
        if cls is Qwen4CompiledDecodeBlock:
            nn_cls = _get_compiled_block_nn_cls()
            return object.__new__(nn_cls)
        return object.__new__(cls)

    def __init__(
        self,
        orig_layer: Any,
        *,
        layer_idx: int = 0,
        engines: SupergraphCubinEngines | None = None,
        scratchpad: CompiledDecodeScratchpad | None = None,
        static_state: CompiledLayerState | None = None,
        enable_pdl: bool = True,
        use_f16x2_lut: bool = True,
    ) -> None:
        torch = _get_torch()
        torch.nn.Module.__init__(self)

        # Register original layer as submodule -> preserves full parameter ownership & state_dict!
        self.orig_layer = orig_layer
        self.layer_idx: int = int(layer_idx)
        self.layer_type: str = str(getattr(orig_layer, "layer_type", "linear_attention"))
        self.weights: ExtractedLayerWeights = _extract_decoder_layer_weights(
            orig_layer, layer_idx=self.layer_idx
        )
        self.engines: SupergraphCubinEngines = engines or SupergraphCubinEngines(
            enable_pdl=bool(enable_pdl)
        )
        self.enable_pdl: bool = bool(enable_pdl)
        self.use_f16x2_lut: bool = bool(use_f16x2_lut)
        self.static_state: CompiledLayerState | None = static_state

        w = self.weights
        hc_lr = max(
            w.attn_hc_mix_down.out_features if w.attn_hc_mix_down is not None else 0,
            w.mlp_hc_mix_down.out_features if w.mlp_hc_mix_down is not None else 0,
        )
        max_lin_in, max_lin_out = w.max_linear_dims()
        self.scratchpad: CompiledDecodeScratchpad = scratchpad or CompiledDecodeScratchpad(
            hidden_size=w.hidden_size,
            hc_streams=w.hc_streams,
            top_k=w.top_k,
            moe_intermediate=w.moe_intermediate,
            shared_intermediate=w.shared_intermediate,
            hc_lowrank=hc_lr,
            dn_h_k=w.dn_num_k_heads,
            dn_h_v=w.dn_num_v_heads,
            dn_d_k=w.dn_head_k_dim,
            dn_d_v=w.dn_head_v_dim,
            dn_conv_dim=w.dn_conv_dim,
            attn_h_q=w.attn_num_q_heads,
            attn_h_kv=w.attn_num_kv_heads,
            attn_head_dim=w.attn_head_dim,
            max_fp8_in_dim=max_lin_in,
            max_fp8_out_dim=max_lin_out,
            allocate_dense_gu_gather=(w.experts_mode in ("dense", "mixed_dense_lut2")),
            dtype=w.compute_dtype,
            device=w.device,
        )

        # Tiny precomputed 1D DeltaNet decay scalar vector (`H_v` floats, e.g. 128 B — NOT a weight matrix!)
        self._dn_neg_a_exp: Any = None
        self._dn_dt_bias_f32: Any = None
        self._dn_conv_w_2d_f32: Any = None
        if w.layer_kind == LAYER_KIND_DELTANET and w.dn_a_log is not None:
            self._dn_neg_a_exp = (-w.dn_a_log.detach().to(torch.float32).exp()).contiguous()
            self._dn_dt_bias_f32 = w.dn_dt_bias.detach().to(torch.float32).contiguous()
            if w.dn_conv1d_weight is not None and w.dn_conv1d_bias is None:
                # Zero-copy squeeze view when FP32, or tiny `(C, 4)` view
                if w.dn_conv1d_weight.dtype == torch.float32:
                    self._dn_conv_w_2d_f32 = w.dn_conv1d_weight.detach().squeeze(1)

        # Telemetry counters (never mutated inside CUDAGraph capture if graph_capturing=True!)
        self.compiled_b1_calls: int = 0
        self.passthrough_calls: int = 0
        self._in_graph_capture: bool = False
        self._sdpa_has_gqa: bool = self._probe_sdpa_gqa()

    @staticmethod
    def _probe_sdpa_gqa() -> bool:
        torch = _get_torch()
        import inspect as _insp

        try:
            return "enable_gqa" in _insp.signature(torch.nn.functional.scaled_dot_product_attention).parameters
        except Exception:
            return False

    @classmethod
    def from_decoder_layer(
        cls,
        orig_layer: Any,
        *,
        layer_idx: int = 0,
        engines: SupergraphCubinEngines | None = None,
        scratchpad: CompiledDecodeScratchpad | None = None,
        static_state: CompiledLayerState | None = None,
        enable_pdl: bool = True,
        use_f16x2_lut: bool = True,
    ) -> "Qwen4CompiledDecodeBlock":
        """Construct a compiled drop-in wrapper around an existing decoder layer."""
        return cls(
            orig_layer,
            layer_idx=layer_idx,
            engines=engines,
            scratchpad=scratchpad,
            static_state=static_state,
            enable_pdl=enable_pdl,
            use_f16x2_lut=use_f16x2_lut,
        )

    def bind_static_state(self, state: CompiledLayerState | None) -> None:
        self.static_state = state

    def active_kernels(self) -> tuple[str, ...]:
        w = self.weights
        ks: list[str] = ["hlx_fused_hc_norm_router_topk_f32"]
        if w.layer_kind == LAYER_KIND_DELTANET:
            ks.append("hlx_evo_deltanet_step_f32")
        else:
            ks.append("hlx_fused_qk_rope_kv_scatter_f32")
            if self.static_state is not None and self.static_state.use_fp8_kv_flash_decode:
                ks.append("hlx_flash_decode_fp8_kv_f32")
        if w.experts_mode in ("lut2_all", "mixed_fp8_lut2", "mixed_dense_lut2"):
            ks.append(
                "hlx_lut2bit_shfl_f16x2_gemv_f32"
                if self.use_f16x2_lut
                else "hlx_lut2bit_shfl_gemv_f32"
            )
        if w.experts_mode in ("fp8_bank", "mixed_fp8_lut2") or (
            w.shared_gate_proj is not None and w.shared_gate_proj.is_fp8
        ):
            ks.append("hlx_evo_fp8_splitk_gemv_f32")
        if w.has_noncold_down:
            ks.append("hlx_fused_swiglu_down_residual_f32")
        else:
            ks.append("hlx_evo_fused_silu_mul_f32")
        return tuple(dict.fromkeys(ks))

    # -------------------------------------------------------------------------
    # Zero-Alloc Linear / FP8 / LUT-2Bit Micro-Helpers
    # -------------------------------------------------------------------------
    def _run_linear_b1(
        self,
        x_2d: Any,
        ref: ExtractedLinearRef,
        out_2d: Any,
        *,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> Any:
        """Execute `y = x @ W^T + b` for `M=1` into preallocated `out_2d` (ZERO weight copy!)."""
        torch = _get_torch()
        sc = self.scratchpad
        if ref.is_fp8:
            k_in = ref.in_features
            n_out = ref.out_features
            if use_cuda:
                if (
                    k_in > int(sc.fp8_x_f32.shape[1])
                    or n_out > int(sc.fp8_y_f32.shape[1])
                    or n_out > int(sc.fp8_counters.shape[1])
                    or n_out > int(sc.fp8_partials.shape[2])
                ):
                    raise SupergraphCompilerError(
                        f"FP8 GEMV dims (N={n_out}, K={k_in}) exceed scratchpad "
                        f"(max_in={int(sc.fp8_x_f32.shape[1])}, max_out={int(sc.fp8_y_f32.shape[1])})"
                    )
                if not (
                    ref.weight_fp8.is_cuda
                    and ref.weight_fp8.is_contiguous()
                    and ref.weight_scale.is_cuda
                    and ref.weight_scale.dtype == torch.float32
                    and ref.weight_scale.is_contiguous()
                ):
                    raise SupergraphCompilerError("FP8 linear weights/scales must be contiguous CUDA tensors")
                x_f32 = sc.fp8_x_f32[:, :k_in]
                x_f32.copy_(x_2d)
                y_f32 = sc.fp8_y_f32[:, :n_out]
                # Never pass a BF16/FP16 bias pointer into an FP32 `ld.global.f32` `.cubin`!
                cubin_bias = (
                    ref.bias
                    if (ref.bias is not None and ref.bias.dtype == torch.float32 and ref.bias.is_cuda)
                    else None
                )
                self.engines.superopt.launch_fp8_splitk_gemv(
                    x_f32,
                    ref.weight_fp8,
                    ref.weight_scale,
                    cubin_bias,
                    sc.fp8_partials,
                    sc.fp8_counters,
                    y_f32,
                    stream=stream_ptr,
                    synchronize=False,
                )
                out_2d.copy_(y_f32)
                if ref.bias is not None and cubin_bias is None:
                    out_2d.add_(ref.bias.to(dtype=out_2d.dtype))
            else:
                from .hlx_evolutionary_ptx_superopt import ref_fp8_splitk_gemv_fp64

                res_np = ref_fp8_splitk_gemv_fp64(
                    x_2d.detach().to(device="cpu", dtype=torch.float32).numpy(),
                    ref.weight_fp8.detach().to(device="cpu", dtype=torch.uint8).numpy(),
                    ref.weight_scale.detach().to(device="cpu", dtype=torch.float32).numpy(),
                    ref.bias.detach().to(device="cpu", dtype=torch.float32).numpy()
                    if ref.bias is not None
                    else None,
                )
                out_2d.copy_(torch.from_numpy(res_np).to(device=out_2d.device, dtype=out_2d.dtype))
            return out_2d

        # Standard dense nn.Linear weight (zero-copy `torch.mm` directly into `out_2d`!)
        torch.mm(x_2d, ref.weight.t(), out=out_2d)
        if ref.bias is not None:
            out_2d.add_(ref.bias)
        return out_2d

    def _run_lut2_pool_batched(
        self,
        x_f32: Any,
        pool: Any,
        expert_ids: Any,
        token_ids: Any,
        out_f32: Any,
        *,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> Any:
        """Dispatch Wave 37F/38C `3.41 TB/s` LUT-2Bit GEMV (Stage-1 + optional `FLAG_ACCUM_OUT` Stage-2)."""
        eff_backend = "cuda" if use_cuda else "cpu"
        lut_eng = self.engines.lut
        if hasattr(pool, "stage1_pool") and hasattr(pool, "forward_batched"):
            # Wave 38C `DualStageLUT2ProjectionPool`: exact bounds-clamped `stage1_slot_lut` +
            # `FLAG_ACCUM_OUT` `stage2_slot_lut` + `warm_fp8_slot_lut` zero-sync dispatch!
            out_f32.zero_()
            pool.forward_batched(
                x_f32,
                expert_ids,
                token_ids=token_ids,
                engine=lut_eng,
                out=out_f32,
                use_f16x2_lut=self.use_f16x2_lut,
                backend=eff_backend,
                stream=stream_ptr,
                synchronize=False,
            )
            return out_f32

        # Wave 37F `PackedLUT2BitMoEExpertPool`
        lut_eng.gemv_batched_experts(
            x_f32,
            pool,
            expert_ids,
            token_ids=token_ids,
            out=out_f32,
            use_f16x2_lut=self.use_f16x2_lut,
            backend=eff_backend,
            stream=stream_ptr,
            synchronize=False,
        )
        return out_f32

    def _run_hc_rmsnorm(
        self,
        hc_in: Any,
        norm_w: Any,
        out_normed: Any,
        *,
        eps: float,
        add_one: bool,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> Any:
        """Run 4-stream HC RMSNorm via Wave 37A `.hlxb` / Wave 35A `.cubin` into `out_normed`."""
        torch = _get_torch()
        w = self.weights
        s_cnt = w.hc_streams
        h_dim = w.hidden_size
        nw_per_stream = int(norm_w.numel()) == (s_cnt * h_dim)
        if use_cuda and s_cnt == 4 and hc_in.dtype == torch.float32 and norm_w.dtype == torch.float32:
            self.engines.superopt.launch_hc_4stream_rmsnorm(
                hc_in.view(1, s_cnt, h_dim),
                norm_w,
                out_normed.view(1, s_cnt, h_dim),
                eps=eps,
                add_one=add_one,
                w_per_stream=nw_per_stream,
                stream=stream_ptr,
                synchronize=False,
            )
            return out_normed
        self.engines.fused.run_hc_4stream_rmsnorm(
            hc_in,
            norm_w,
            num_streams=s_cnt,
            eps=eps,
            add_one=add_one,
            out=out_normed,
            backend="cuda" if use_cuda else "cpu",
            stream=stream_ptr,
            synchronize=False,
        )
        return out_normed

    def _run_hc_stream_mix(
        self,
        hc_in: Any,
        norm_w: Any,
        eps: float,
        add_one: bool,
        has_lowrank: bool,
        mix_down: ExtractedLinearRef | None,
        mix_up: ExtractedLinearRef | None,
        inject_ref: ExtractedLinearRef | None,
        *,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> tuple[Any, Any]:
        """Compute `(mixed_hidden [1, D], injection_weights [1, S])` with zero allocs."""
        torch = _get_torch()
        F = torch.nn.functional
        w = self.weights
        sc = self.scratchpad
        s_cnt = w.hc_streams
        h_dim = w.hidden_size
        inv_s = 1.0 / float(s_cnt)

        self._run_hc_rmsnorm(
            hc_in, norm_w, sc.hc_normed, eps=eps, add_one=add_one, use_cuda=use_cuda, stream_ptr=stream_ptr
        )
        if has_lowrank and mix_down is not None and mix_up is not None:
            lr_buf = sc.hc_lowrank_mid[:, : mix_down.out_features]
            self._run_linear_b1(sc.hc_normed, mix_down, lr_buf, use_cuda=use_cuda, stream_ptr=stream_ptr)
            lr_buf.mul_(inv_s)
            lr_buf.copy_(F.silu(lr_buf))
            self._run_linear_b1(lr_buf, mix_up, sc.hc_mix_logits, use_cuda=use_cuda, stream_ptr=stream_ptr)
            mix_sig = torch.sigmoid(sc.hc_mix_logits).view(1, s_cnt, h_dim)
            torch.mean(mix_sig * sc.hc_normed.view(1, s_cnt, h_dim), dim=1, out=sc.hc_mixed_hidden)
        else:
            torch.mean(sc.hc_normed.view(1, s_cnt, h_dim), dim=1, out=sc.hc_mixed_hidden)

        if inject_ref is not None:
            self._run_linear_b1(sc.hc_normed, inject_ref, sc.hc_res_gate, use_cuda=use_cuda, stream_ptr=stream_ptr)
            sc.hc_res_gate.mul_(inv_s)
            sc.hc_res_gate.copy_(2.0 * torch.sigmoid(sc.hc_res_gate))
        else:
            sc.hc_res_gate.fill_(1.0)
        return sc.hc_mixed_hidden, sc.hc_res_gate

    # -------------------------------------------------------------------------
    # Stage 2a: Wave 37A `.hlxb` Superoptimized DeltaNet Step (30L)
    # -------------------------------------------------------------------------
    def _run_deltanet_b1(
        self,
        x_2d: Any,
        state: CompiledLayerState,
        *,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> Any:
        torch = _get_torch()
        F = torch.nn.functional
        w = self.weights
        sc = self.scratchpad
        hk, hv, dk, dv = w.dn_num_k_heads, w.dn_num_v_heads, w.dn_head_k_dim, w.dn_head_v_dim
        key_dim = hk * dk
        val_dim = hv * dv

        # 1. Input projections (zero-copy weight pointers or Wave 37A FP8 Split-K!)
        self._run_linear_b1(x_2d, w.dn_in_proj_qkv, sc.dn_qkv_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)
        self._run_linear_b1(x_2d, w.dn_in_proj_z, sc.dn_z_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)
        self._run_linear_b1(x_2d, w.dn_in_proj_b, sc.dn_b_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)
        self._run_linear_b1(x_2d, w.dn_in_proj_a, sc.dn_a_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)

        # 2. Causal Conv1D in-place ring update + SiLU
        conv_buf = state.dn_conv_buf
        k_conv = w.dn_conv_kernel_size
        used_cubin_conv = False
        if (
            use_cuda
            and k_conv == 4
            and w.dn_conv1d_bias is None
            and self._dn_conv_w_2d_f32 is not None
            and sc.dn_qkv_proj.dtype == torch.float32
            and conv_buf.dtype == torch.float32
            and self.engines.conv1d is not None
        ):
            try:
                self.engines.conv1d.run_causal_conv1d_update(
                    sc.dn_qkv_proj,
                    conv_buf,
                    self._dn_conv_w_2d_f32,
                    activation="silu",
                    out=sc.dn_conv_out_f32,
                    backend="cuda",
                    stream=stream_ptr,
                )
                used_cubin_conv = True
            except Exception:
                used_cubin_conv = False

        if not used_cubin_conv:
            # Pure in-place shift + depthwise conv1d + silu (0 host sync, CUDAGraph safe!)
            if k_conv > 1:
                conv_buf[:, :, :-1].copy_(conv_buf[:, :, 1:].clone())
            conv_buf[:, :, -1].copy_(sc.dn_qkv_proj)
            cw = w.dn_conv1d_weight.squeeze(1)  # (C, K_conv) zero-copy view!
            c_out = (conv_buf[0].to(torch.float32) * cw.to(torch.float32)).sum(dim=-1)
            if w.dn_conv1d_bias is not None:
                c_out = c_out + w.dn_conv1d_bias.to(torch.float32)
            sc.dn_conv_out_f32[0].copy_(F.silu(c_out))

        # 3. Copy Q, K, V, g, beta into FP32 static scratchpad buffers
        sc.dn_q_f32.copy_(sc.dn_conv_out_f32[:, :key_dim].view(1, hk, dk))
        sc.dn_k_f32.copy_(sc.dn_conv_out_f32[:, key_dim : 2 * key_dim].view(1, hk, dk))
        sc.dn_v_f32.copy_(sc.dn_conv_out_f32[:, 2 * key_dim : 2 * key_dim + val_dim].view(1, hv, dv))
        sc.dn_beta_f32.copy_(torch.sigmoid(sc.dn_b_proj.to(torch.float32)))
        sc.dn_g_f32.copy_(self._dn_neg_a_exp * F.softplus(sc.dn_a_proj.to(torch.float32) + self._dn_dt_bias_f32))

        # 4. Wave 37A `.hlxb` superoptimized `hlx_evo_deltanet_step_f32`!
        # Exact HF equivalence: eps=1e-3 (eps^2 = 1e-6), z=0 (sigmoid=0.5), scale=2 * D_k^-0.5!
        q_scale_2x = 2.0 * (float(dk) ** -0.5)
        if use_cuda:
            self.engines.superopt.launch_deltanet_step(
                sc.dn_q_f32,
                sc.dn_k_f32,
                sc.dn_v_f32,
                sc.dn_g_f32,
                sc.dn_beta_f32,
                sc.dn_z_zero_f32,
                state.dn_rec_buf,
                sc.dn_core_out_f32,
                eps=1e-3,
                scale=q_scale_2x,
                stream=stream_ptr,
                synchronize=False,
            )
        else:
            from .hlx_blackwell_cubin_engine import ref_deltanet_step_f32

            y_dn, st_dn = ref_deltanet_step_f32(
                sc.dn_q_f32.detach().cpu().numpy(),
                sc.dn_k_f32.detach().cpu().numpy(),
                sc.dn_v_f32.detach().cpu().numpy(),
                sc.dn_g_f32.detach().cpu().numpy(),
                sc.dn_beta_f32.detach().cpu().numpy(),
                sc.dn_z_zero_f32.detach().cpu().numpy(),
                state.dn_rec_buf.detach().cpu().numpy(),
                eps=1e-3,
                scale=q_scale_2x,
            )
            sc.dn_core_out_f32.copy_(torch.from_numpy(y_dn).to(device=sc.dn_core_out_f32.device))
            state.dn_rec_buf.copy_(torch.from_numpy(st_dn).to(device=state.dn_rec_buf.device))

        # 5. Gated RMSNorm (`Qwen4MoeTextRMSNormGated`: add_one=False, SiLU(z)) + out_proj
        core_2d = sc.dn_core_out_f32.view(hv, dv)
        z_2d = sc.dn_z_proj.view(hv, dv).to(torch.float32)
        if w.dn_norm_weight is not None:
            inv_rms = torch.rsqrt(core_2d.pow(2).mean(dim=-1, keepdim=True) + w.dn_norm_eps)
            normed_2d = (core_2d * inv_rms).to(dtype=w.compute_dtype) * w.dn_norm_weight
            normed_2d = (normed_2d * F.silu(z_2d)).to(dtype=w.compute_dtype)
            sc.dn_normed.copy_(normed_2d.view(1, val_dim))
        else:
            sc.dn_normed.copy_((core_2d * F.silu(z_2d)).to(dtype=w.compute_dtype).view(1, val_dim))

        return self._run_linear_b1(
            sc.dn_normed, w.dn_out_proj, sc.attn_block_out, use_cuda=use_cuda, stream_ptr=stream_ptr
        )

    # -------------------------------------------------------------------------
    # Stage 2b: Wave 35A `hlx_fused_qk_rope_kv_scatter_f32` + Wave 39E FP8 Flash-Decode (10L)
    # -------------------------------------------------------------------------
    def _scatter_single_token_to_fp8_paged_kv(
        self,
        k_rot: Any,
        v_raw: Any,
        state: CompiledLayerState,
    ) -> None:
        """Zero-sync `CUDAGraph`-safe single-token FP8 E4M3fn KV append into `PagedFP8KVCache`."""
        torch = _get_torch()
        cache = state.fp8_kv_cache
        h_kv = cache.num_kv_heads
        ps = cache.page_size
        d_head = cache.head_dim
        gs = cache.group_size
        n_groups = d_head // gs

        pos = state.pos_idx_gpu[0]
        logical_page = torch.div(pos, ps, rounding_mode="floor")
        slot = torch.remainder(pos, ps)
        phys_page = cache.block_table[0, logical_page].to(torch.int64)
        flat_idx = phys_page * (h_kv * ps) + state.head_arange * ps + slot

        # Quantize K and V token slice (`[H_kv, D]`) per group to FP8 E4M3fn + FP16 scales
        k_1 = k_rot[0, :, 0, :].to(torch.float32).view(h_kv, n_groups, gs)
        v_1 = v_raw[0, 0, :, :].to(torch.float32).view(h_kv, n_groups, gs)
        k_sc = (k_1.abs().amax(dim=-1).clamp_min(1e-8) / 448.0).to(torch.float16)
        v_sc = (v_1.abs().amax(dim=-1).clamp_min(1e-8) / 448.0).to(torch.float16)
        k_q = (k_1 / k_sc.to(torch.float32).clamp_min(1e-8).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(h_kv, d_head)
        v_q = (v_1 / v_sc.to(torch.float32).clamp_min(1e-8).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(h_kv, d_head)

        k_q_u8 = k_q.view(torch.uint8)
        v_q_u8 = v_q.view(torch.uint8)
        cache.k_pages.view(torch.uint8).view(-1, d_head).index_copy_(0, flat_idx, k_q_u8)
        cache.v_pages.view(torch.uint8).view(-1, d_head).index_copy_(0, flat_idx, v_q_u8)
        cache.k_scales.view(-1, n_groups).index_copy_(0, flat_idx, k_sc)
        cache.v_scales.view(-1, n_groups).index_copy_(0, flat_idx, v_sc)
        cache.seq_len_gpu.copy_((state.pos_idx_gpu + 1).to(torch.int32))

    def _run_full_attn_b1(
        self,
        x_2d: Any,
        state: CompiledLayerState,
        *,
        use_cuda: bool,
        stream_ptr: int | None,
    ) -> Any:
        torch = _get_torch()
        F = torch.nn.functional
        w = self.weights
        sc = self.scratchpad
        h_q, h_kv, hd = w.attn_num_q_heads, w.attn_num_kv_heads, w.attn_head_dim
        eff_backend = "cuda" if use_cuda else "cpu"

        # 1. Q/K/V projections (zero-copy weights or Wave 37A FP8 Split-K!)
        q_out_len = w.attn_q_proj.out_features
        q_buf = sc.attn_q_raw_proj[:, :q_out_len]
        self._run_linear_b1(x_2d, w.attn_q_proj, q_buf, use_cuda=use_cuda, stream_ptr=stream_ptr)
        self._run_linear_b1(x_2d, w.attn_k_proj, sc.attn_k_raw_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)
        self._run_linear_b1(x_2d, w.attn_v_proj, sc.attn_v_raw_proj, use_cuda=use_cuda, stream_ptr=stream_ptr)

        if w.attn_q_gated:
            qg = q_buf.view(1, 1, h_q, 2 * hd)
            q_raw = qg[..., :hd].contiguous()
            gate = qg[..., hd:].reshape(1, h_q * hd)
        else:
            q_raw = q_buf.view(1, 1, h_q, hd)
            gate = None
        k_raw = sc.attn_k_raw_proj.view(1, 1, h_kv, hd)
        v_raw = sc.attn_v_raw_proj.view(1, 1, h_kv, hd)

        # 2. Wave 35A `hlx_fused_qk_rope_kv_scatter_f32` (Q/K RMSNorm + NeoX RoPE + KV scatter in 1 launch!)
        use_fp8_kv = bool(state.use_fp8_kv_flash_decode and state.fp8_kv_cache is not None)
        self.engines.fused.run_qk_rope_kv_scatter(
            q_raw,
            k_raw,
            state.rope_cos_table,
            state.rope_sin_table,
            state.pos_idx_gpu,
            state.k_cache,
            v_in=v_raw,
            v_cache=state.v_cache,
            q_norm_weight=w.attn_q_norm_w,
            k_norm_weight=w.attn_k_norm_w,
            eps=w.attn_qk_eps,
            add_one=w.attn_qk_add_one,
            layout="bthd",
            q_out=sc.attn_q_rot,
            k_out=sc.attn_k_rot if use_fp8_kv else None,
            return_k_out=use_fp8_kv,
            backend=eff_backend,
            stream=stream_ptr,
            synchronize=False,
        )

        # 3. Attention Readout: Wave 39E `hlx_flash_decode_fp8_kv_f32` OR exact dense static SDPA
        if use_fp8_kv:
            self._scatter_single_token_to_fp8_paged_kv(sc.attn_k_rot, v_raw, state)
            self.engines.quant_kv.flash_decode_fp8(
                sc.attn_q_rot.squeeze(2),
                state.fp8_kv_cache,
                scale=w.attn_scaling,
                split_k=state.kv_workspace.max_split_k if state.kv_workspace is not None else 1,
                workspace=state.kv_workspace,
                out=sc.attn_ctx_3d,
                backend=eff_backend,
                stream=stream_ptr,
                synchronize=False,
            )
            attn_flat = sc.attn_ctx_3d.reshape(1, h_q * hd)
        else:
            state.attn_mask_buf.copy_(
                (state.kv_arange <= state.pos_idx_gpu).view(1, 1, 1, state.k_cache.shape[2])
            )
            rep = h_q // h_kv
            if rep > 1 and not self._sdpa_has_gqa:
                k_att = state.k_cache.repeat_interleave(rep, dim=1)
                v_att = state.v_cache.repeat_interleave(rep, dim=1)
                ctx = F.scaled_dot_product_attention(
                    sc.attn_q_rot, k_att, v_att, attn_mask=state.attn_mask_buf, scale=w.attn_scaling
                )
            elif rep > 1:
                ctx = F.scaled_dot_product_attention(
                    sc.attn_q_rot,
                    state.k_cache,
                    state.v_cache,
                    attn_mask=state.attn_mask_buf,
                    scale=w.attn_scaling,
                    enable_gqa=True,
                )
            else:
                ctx = F.scaled_dot_product_attention(
                    sc.attn_q_rot,
                    state.k_cache,
                    state.v_cache,
                    attn_mask=state.attn_mask_buf,
                    scale=w.attn_scaling,
                )
            sc.attn_ctx_3d.copy_(ctx.squeeze(2))
            attn_flat = sc.attn_ctx_3d.reshape(1, h_q * hd)

        if gate is not None:
            attn_flat = attn_flat * torch.sigmoid(gate)
        return self._run_linear_b1(
            attn_flat, w.attn_o_proj, sc.attn_block_out, use_cuda=use_cuda, stream_ptr=stream_ptr
        )

    # -------------------------------------------------------------------------
    # Full Compiled Zero-Python `B=1` Forward (Stages 1 -> 2 -> 3 -> 4)
    # -------------------------------------------------------------------------
    def forward_compiled_b1(
        self,
        hidden_states: Any,
        *,
        state: CompiledLayerState | None = None,
        ple_input_ids: Any | None = None,
        cache: Any | None = None,
        conv_mask: Any | None = None,
        stream_ptr: int | None = None,
    ) -> Any:
        """Execute ONE complete Qwen4 decoder layer (`B=1, T=1`) through Wave 35-39 `.cubin`s."""
        torch = _get_torch()
        F = torch.nn.functional
        from .blackwell_persistent_layer_cubin import (
            DOWN_W_BF16,
            DOWN_W_FP8_E4M3FN,
            DOWN_W_FP32,
            HC_MIX_MEAN,
            HC_MIX_SIGMOID_MEAN,
            RES_GATE_DIRECT,
            RES_GATE_TWO_SIGMOID,
        )

        st = state if state is not None else self.static_state
        if st is None:
            raise SupergraphCompilerError(
                f"Layer {self.layer_idx} compiled B=1 execution requires a bound CompiledLayerState"
            )
        w = self.weights
        sc = self.scratchpad
        s_cnt = w.hc_streams
        h_dim = w.hidden_size
        k = w.top_k
        inter = w.moe_intermediate
        use_cuda = bool(hidden_states.is_cuda and _cuda_runtime_usable())
        eff_backend = "cuda" if use_cuda else "cpu"
        eff_pdl = bool(self.enable_pdl and use_cuda)
        if use_cuda and stream_ptr is None:
            stream_ptr = int(torch.cuda.current_stream(hidden_states.device).cuda_stream)

        # Optional PLE pre-add (preserves exact Qwen4 PLE semantics if present!)
        ple_mod = getattr(self.orig_layer, "ple", None)
        if ple_mod is not None and ple_input_ids is not None:
            hidden_states = hidden_states + ple_mod(
                hidden_states, ple_input_ids, cache, conv_mask=conv_mask
            )

        # Zero-copy ping-pong view selection (`hc_buf_a` <-> `hc_buf_b`)
        hc_in = hidden_states.reshape(1, s_cnt * h_dim)
        if not hc_in.is_contiguous():
            hc_in = hc_in.contiguous()
        hc_out = sc.hc_buf_b if int(hc_in.data_ptr()) == int(sc.hc_buf_a.data_ptr()) else sc.hc_buf_a

        # ---- STAGE 1: Attn 4-Stream HC RMSNorm + Stream Mix ----
        attn_in, attn_inj = self._run_hc_stream_mix(
            hc_in,
            w.attn_hc_norm_w,
            w.attn_hc_eps,
            w.attn_hc_add_one,
            w.attn_hc_has_lowrank,
            w.attn_hc_mix_down,
            w.attn_hc_mix_up,
            w.attn_hc_inject,
            use_cuda=use_cuda,
            stream_ptr=stream_ptr,
        )

        # ---- STAGE 2: Sequence Mixer (Wave 37A DeltaNet / Wave 35A+39E Full-Attn) ----
        if w.layer_kind == LAYER_KIND_DELTANET:
            seq_out = self._run_deltanet_b1(attn_in, st, use_cuda=use_cuda, stream_ptr=stream_ptr)
        else:
            seq_out = self._run_full_attn_b1(attn_in, st, use_cuda=use_cuda, stream_ptr=stream_ptr)

        # 4-stream HC residual add into static `sc.hc_mid` (0 allocs!)
        sc.hc_mid.view(1, s_cnt, h_dim).copy_(
            hc_in.view(1, s_cnt, h_dim) + seq_out.view(1, 1, h_dim) * attn_inj.view(1, s_cnt, 1)
        )

        # ---- STAGE 3: Wave 38A PDL `hlx_fused_hc_norm_router_topk_f32` ----
        inv_s = 1.0 / float(s_cnt)
        if w.mlp_hc_has_lowrank and w.mlp_hc_mix_down is not None and w.mlp_hc_mix_up is not None:
            # Compute low-rank dynamic mix logits & residual gate logits (zero-copy weights!)
            self._run_hc_rmsnorm(
                sc.hc_mid,
                w.mlp_hc_norm_w,
                sc.hc_normed,
                eps=w.mlp_hc_eps,
                add_one=w.mlp_hc_add_one,
                use_cuda=use_cuda,
                stream_ptr=stream_ptr,
            )
            lr_buf = sc.hc_lowrank_mid[:, : w.mlp_hc_mix_down.out_features]
            self._run_linear_b1(sc.hc_normed, w.mlp_hc_mix_down, lr_buf, use_cuda=use_cuda, stream_ptr=stream_ptr)
            lr_buf.mul_(inv_s)
            lr_buf.copy_(F.silu(lr_buf))
            self._run_linear_b1(lr_buf, w.mlp_hc_mix_up, sc.hc_mix_logits, use_cuda=use_cuda, stream_ptr=stream_ptr)
            if w.mlp_hc_inject is not None:
                self._run_linear_b1(sc.hc_normed, w.mlp_hc_inject, sc.hc_res_gate, use_cuda=use_cuda, stream_ptr=stream_ptr)
                sc.hc_res_gate.mul_(inv_s)
                res_gate_mode = RES_GATE_TWO_SIGMOID
            else:
                sc.hc_res_gate.fill_(1.0)
                res_gate_mode = RES_GATE_DIRECT
            mix_weights_arg = sc.hc_mix_logits
            mix_mode_arg = HC_MIX_SIGMOID_MEAN
        else:
            if w.mlp_hc_inject is not None:
                self._run_hc_rmsnorm(
                    sc.hc_mid,
                    w.mlp_hc_norm_w,
                    sc.hc_normed,
                    eps=w.mlp_hc_eps,
                    add_one=w.mlp_hc_add_one,
                    use_cuda=use_cuda,
                    stream_ptr=stream_ptr,
                )
                self._run_linear_b1(sc.hc_normed, w.mlp_hc_inject, sc.hc_res_gate, use_cuda=use_cuda, stream_ptr=stream_ptr)
                sc.hc_res_gate.mul_(inv_s)
                res_gate_mode = RES_GATE_TWO_SIGMOID
            else:
                sc.hc_res_gate.fill_(1.0)
                res_gate_mode = RES_GATE_DIRECT
            mix_weights_arg = None
            mix_mode_arg = HC_MIX_MEAN

        self.engines.persistent.run_hc_norm_router_topk(
            sc.hc_mid,
            w.mlp_hc_norm_w,
            w.router_weight,
            num_streams=s_cnt,
            mix_weights=mix_weights_arg,
            mix_mode=mix_mode_arg,
            router_bias=w.router_bias,
            tier_lut=w.tier_lut,
            top_k=k,
            eps=w.mlp_hc_eps,
            add_one=w.mlp_hc_add_one,
            renormalize=w.router_renormalize,
            idx_dtype="int32",
            return_hidden=True,
            out_weights=sc.topk_weights,
            out_indices=sc.topk_indices,
            out_tiers=sc.topk_tiers,
            out_hidden=sc.mlp_mixed_hidden,
            pdl_wait_previous=False,
            enable_pdl=eff_pdl,
            backend=eff_backend,
            stream=stream_ptr,
            synchronize=False,
        )

        # ---- STAGE 4a: Shared Expert (Wave 37A FP8 Split-K / Zero-Copy Linear + SiLU*Mul) ----
        if w.has_shared_expert:
            self._run_linear_b1(
                sc.mlp_mixed_hidden, w.shared_gate_proj, sc.shared_gate_buf, use_cuda=use_cuda, stream_ptr=stream_ptr
            )
            self._run_linear_b1(
                sc.mlp_mixed_hidden, w.shared_up_proj, sc.shared_up_buf, use_cuda=use_cuda, stream_ptr=stream_ptr
            )
            if use_cuda and sc.shared_gate_buf.dtype == torch.float32:
                self.engines.superopt.launch_fused_silu_mul(
                    sc.shared_gate_buf,
                    sc.shared_up_buf,
                    sc.shared_act_buf,
                    stream=stream_ptr,
                    synchronize=False,
                )
            else:
                sc.shared_act_buf.copy_(F.silu(sc.shared_gate_buf) * sc.shared_up_buf)
            self._run_linear_b1(
                sc.shared_act_buf, w.shared_down_proj, sc.shared_out, use_cuda=use_cuda, stream_ptr=stream_ptr
            )
            if w.shared_expert_gate is not None:
                self._run_linear_b1(
                    sc.mlp_mixed_hidden,
                    w.shared_expert_gate,
                    sc.shared_gate_scalar,
                    use_cuda=use_cuda,
                    stream_ptr=stream_ptr,
                )
                sc.shared_out.mul_(torch.sigmoid(sc.shared_gate_scalar))
        else:
            sc.shared_out.zero_()

        # ---- STAGE 4b: MoE Experts (Cold LUT-2Bit + Warm/Hero FP8 / Dense) + Wave 38A PDL SwiGLU-Down-Residual ----
        if w.experts_mode == "lut2_all":
            # 100% Cold LUT-2Bit (`3.41 TB/s` Wave 37F/38C!)
            sc.mlp_mixed_f32.copy_(sc.mlp_mixed_hidden)
            eids_flat = sc.topk_indices.view(k)
            self._run_lut2_pool_batched(
                sc.mlp_mixed_f32, w.cold_lut2_gate_pool, eids_flat, sc.token_ids_zero, sc.moe_gate_f32,
                use_cuda=use_cuda, stream_ptr=stream_ptr,
            )
            self._run_lut2_pool_batched(
                sc.mlp_mixed_f32, w.cold_lut2_up_pool, eids_flat, sc.token_ids_zero, sc.moe_up_f32,
                use_cuda=use_cuda, stream_ptr=stream_ptr,
            )
            if use_cuda:
                self.engines.superopt.launch_fused_silu_mul(
                    sc.moe_gate_f32, sc.moe_up_f32, sc.moe_swiglu_f32, stream=stream_ptr, synchronize=False
                )
            else:
                sc.moe_swiglu_f32.copy_(F.silu(sc.moe_gate_f32) * sc.moe_up_f32)
            self._run_lut2_pool_batched(
                sc.moe_swiglu_f32, w.cold_lut2_down_pool, eids_flat, sc.token_ids_arange, sc.cold_down_k_f32,
                use_cuda=use_cuda, stream_ptr=stream_ptr,
            )
            moe_y = (sc.cold_down_k_f32 * sc.topk_weights.view(k, 1).to(torch.float32)).sum(dim=0, keepdim=True)
            y_tot = (moe_y + sc.shared_out.to(torch.float32)).to(dtype=w.compute_dtype)
            g_eff = (
                2.0 * torch.sigmoid(sc.hc_res_gate)
                if res_gate_mode == RES_GATE_TWO_SIGMOID
                else sc.hc_res_gate
            )
            hc_out.view(1, s_cnt, h_dim).copy_(
                sc.hc_mid.view(1, s_cnt, h_dim) + y_tot.view(1, 1, h_dim) * g_eff.view(1, s_cnt, 1)
            )
        else:
            # Handle optional Cold LUT-2Bit subset in mixed-tier mode (ZERO host sync!)
            down_indices_arg = sc.topk_indices
            if w.experts_mode in ("mixed_fp8_lut2", "mixed_dense_lut2"):
                sc.topk_indices_i64.copy_(sc.topk_indices)
                eids_i64 = sc.topk_indices_i64.view(k)
                sc.cold_slot_ids.copy_(w.cold_lut2_eid_to_slot[eids_i64])
                sc.noncold_slot_ids.view(k).copy_(w.noncold_eid_to_slot[eids_i64])
                down_indices_arg = sc.noncold_slot_ids

                sc.mlp_mixed_f32.copy_(sc.mlp_mixed_hidden)
                self._run_lut2_pool_batched(
                    sc.mlp_mixed_f32, w.cold_lut2_gate_pool, sc.cold_slot_ids, sc.token_ids_zero, sc.moe_gate_f32,
                    use_cuda=use_cuda, stream_ptr=stream_ptr,
                )
                self._run_lut2_pool_batched(
                    sc.mlp_mixed_f32, w.cold_lut2_up_pool, sc.cold_slot_ids, sc.token_ids_zero, sc.moe_up_f32,
                    use_cuda=use_cuda, stream_ptr=stream_ptr,
                )
                if use_cuda:
                    self.engines.superopt.launch_fused_silu_mul(
                        sc.moe_gate_f32, sc.moe_up_f32, sc.moe_swiglu_f32, stream=stream_ptr, synchronize=False
                    )
                else:
                    sc.moe_swiglu_f32.copy_(F.silu(sc.moe_gate_f32) * sc.moe_up_f32)
                self._run_lut2_pool_batched(
                    sc.moe_swiglu_f32, w.cold_lut2_down_pool, sc.cold_slot_ids, sc.token_ids_arange, sc.cold_down_k_f32,
                    use_cuda=use_cuda, stream_ptr=stream_ptr,
                )
                cold_y = (sc.cold_down_k_f32 * sc.topk_weights.view(k, 1).to(torch.float32)).sum(dim=0, keepdim=True)
                sc.shared_out.add_(cold_y.to(dtype=sc.shared_out.dtype))

            # Non-cold experts Gate + Up projection (ZERO Python loop, ZERO `.nonzero()` sync!)
            if w.experts_mode in ("fp8_bank", "mixed_fp8_lut2"):
                # FP8 bank gate/up via Wave 37A / zero-sync indexed FP8 dequant-GEMV
                sc.topk_indices_i64.copy_(sc.topk_indices)
                sel_ids = sc.topk_indices_i64.view(k)
                fp8_dt = getattr(torch, "float8_e4m3fn")
                w_g_sel = w.experts_gate_fp8[sel_ids].view(fp8_dt).to(torch.float32) * w.experts_gate_scale[sel_ids].unsqueeze(-1)
                w_u_sel = w.experts_up_fp8[sel_ids].view(fp8_dt).to(torch.float32) * w.experts_up_scale[sel_ids].unsqueeze(-1)
                x_exp = sc.mlp_mixed_hidden.to(torch.float32).view(1, h_dim, 1).expand(k, h_dim, 1)
                sc.moe_gate[0].copy_(torch.bmm(w_g_sel, x_exp).squeeze(-1))
                sc.moe_up[0].copy_(torch.bmm(w_u_sel, x_exp).squeeze(-1))
                down_w_arg = w.experts_down_fp8
                down_sc_arg = w.experts_down_scale
                down_dt_tag = DOWN_W_FP8_E4M3FN
            else:
                # Dense 3D `gate_up_proj [E, 2*I, D]` -> zero-sync static `index_select` + `bmm`!
                sc.topk_indices_i64.copy_(sc.topk_indices)
                sel_ids = sc.topk_indices_i64.view(k)
                torch.index_select(w.experts_gate_up_proj, 0, sel_ids, out=sc.w_gu_sel)
                x_exp = sc.mlp_mixed_hidden.view(1, h_dim, 1).expand(k, h_dim, 1)
                gu_out = torch.bmm(sc.w_gu_sel, x_exp).squeeze(-1)  # (K, 2*I)
                sc.moe_gate[0].copy_(gu_out[:, :inter])
                sc.moe_up[0].copy_(gu_out[:, inter:])
                down_w_arg = w.experts_down_proj
                down_sc_arg = None
                down_dt_tag = DOWN_W_BF16 if w.compute_dtype == torch.bfloat16 else DOWN_W_FP32

            # ---- STAGE 4c: Wave 38A PDL `hlx_fused_swiglu_down_residual_f32` (1 launch!) ----
            self.engines.persistent.run_swiglu_down_residual(
                sc.moe_gate,
                sc.moe_up,
                down_w_arg,
                sc.topk_weights,
                sc.hc_mid,
                top_k_indices=down_indices_arg,
                down_scales=down_sc_arg,
                down_weight_dtype=down_dt_tag,
                num_streams=s_cnt,
                res_gate=sc.hc_res_gate,
                res_gate_mode=res_gate_mode,
                shared_out=sc.shared_out,
                out_hc=hc_out,
                pdl_wait_previous=eff_pdl,
                enable_pdl=eff_pdl,
                backend=eff_backend,
                stream=stream_ptr,
                synchronize=False,
            )

        if not self._in_graph_capture:
            self.compiled_b1_calls += 1
        return hc_out.view(1, 1, s_cnt * h_dim)

    def forward(
        self,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any] | None = None,
        attention_mask: Any | None = None,
        conv_mask: Any | None = None,
        cache: Any | None = None,
        ple_input_ids: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drop-in `Qwen4MoeTextDecoderLayer.forward` replacement!

        - When `B == 1, T == 1` and `static_state` is bound: executes the compiled
          zero-Python Wave 35–39 `.cubin` pipeline (`CUDAGraph`-capturable!).
        - Otherwise (`T > 1` prefill, `B > 1` batch, or unbound state): cleanly
          delegates to `self.orig_layer(...)` with `0.000%` behavioral change.
        """
        if (
            self.static_state is not None
            and hidden_states.ndim == 3
            and int(hidden_states.shape[0]) == 1
            and int(hidden_states.shape[1]) == 1
            and int(hidden_states.shape[2]) == self.weights.hc_streams * self.weights.hidden_size
            and hidden_states.dtype == self.weights.compute_dtype
        ):
            return self.forward_compiled_b1(
                hidden_states,
                state=self.static_state,
                ple_input_ids=ple_input_ids,
                cache=cache,
                conv_mask=conv_mask,
            )
        if not self._in_graph_capture:
            self.passthrough_calls += 1
        return self.orig_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            cache=cache,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )


# =============================================================================
# Section 6: Fail-Closed Parity Gate & `Qwen4CubinLayerCompiler`
# =============================================================================
@dataclass
class LayerCompilationReceipt:
    """Audit receipt for one layer's fail-closed compilation & parity gate."""

    layer_idx: int
    layer_kind: str
    compiled: bool
    fallback_reason: str = ""
    max_abs_err: float = 0.0
    state_max_abs_err: float = 0.0
    weight_bytes_duplicated: int = 0
    kernels_enabled: tuple[str, ...] = ()
    parity_tol: float = DEFAULT_PARITY_TOL
    calibration_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "layer_kind": str(self.layer_kind),
            "compiled": bool(self.compiled),
            "fallback_reason": str(self.fallback_reason),
            "max_abs_err": float(self.max_abs_err),
            "state_max_abs_err": float(self.state_max_abs_err),
            "weight_bytes_duplicated": int(self.weight_bytes_duplicated),
            "kernels_enabled": list(self.kernels_enabled),
            "parity_tol": float(self.parity_tol),
            "calibration_steps": int(self.calibration_steps),
        }


@dataclass
class ModelCompilationSummary:
    """Aggregate fail-closed compilation receipt across all decoder layers."""

    total_layers: int
    compiled_layers: int
    fallback_layers: int
    worst_max_abs_err: float
    worst_state_max_abs_err: float
    total_weight_bytes_duplicated: int
    receipts: list[LayerCompilationReceipt]
    active_kernels: tuple[str, ...]
    zero_spill_verified: bool
    pdl_active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "total_layers": int(self.total_layers),
            "compiled_layers": int(self.compiled_layers),
            "fallback_layers": int(self.fallback_layers),
            "worst_max_abs_err": float(self.worst_max_abs_err),
            "worst_state_max_abs_err": float(self.worst_state_max_abs_err),
            "total_weight_bytes_duplicated": int(self.total_weight_bytes_duplicated),
            "active_kernels": list(self.active_kernels),
            "zero_spill_verified": bool(self.zero_spill_verified),
            "pdl_active": bool(self.pdl_active),
            "receipts": [r.to_dict() for r in self.receipts],
        }


@dataclass
class CapturedDecodeGraph:
    """Captured static `torch.cuda.CUDAGraph` handle + pointer invariance metadata."""

    graph: Any
    input_hc: Any
    output_hc: Any
    pos_idx_gpu: Any
    scratchpad_ptrs: dict[str, int]
    pdl_captured: bool
    capture_ms: float
    layer_count: int
    compiled_layer_count: int
    replay_count: int = 0

    def replay(self, *, scratchpad: CompiledDecodeScratchpad | None = None) -> Any:
        if scratchpad is not None:
            scratchpad.assert_address_invariance(self.scratchpad_ptrs)
        self.graph.replay()
        self.replay_count += 1
        return self.output_hc


class _CalibrationSingleLayerCache:
    """Minimal HF-compatible cache shim for exact clone-safe per-layer calibration."""

    def __init__(
        self,
        *,
        layer_idx: int,
        dn_conv: Any | None = None,
        dn_rec_hf: Any | None = None,
        k_hist: Any | None = None,
        v_hist: Any | None = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self._dn_conv = dn_conv
        self._dn_rec = dn_rec_hf
        self._k_hist = k_hist
        self._v_hist = v_hist
        self._counts: dict[tuple[int, int], int] = {}
        self._compression_tail: Any = None
        self._compressed_keys: Any = None

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any:
        return self._dn_rec

    def update_recurrent_state(self, state: Any, layer_idx: int, state_idx: int = 0) -> Any:
        self._dn_rec = state
        return state

    def get_recurrent_states_to_keep(self, layer_idx: int) -> int:
        return 0

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any:
        return self._dn_conv

    def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
        key = (int(layer_idx), int(state_idx))
        self._counts[key] = self._counts.get(key, 0) + 1

    def update_conv_state(
        self,
        new_state: Any,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
    ) -> Any:
        torch = _get_torch()
        if self._dn_conv is None:
            self._dn_conv = new_state.clone()
            return new_state
        k_sz = int(conv_kernel_size or self._dn_conv.shape[-1])
        cat = torch.cat((self._dn_conv[:, :, 1:], new_state), dim=-1)
        self._dn_conv = cat[:, :, -k_sz:].contiguous()
        return self._dn_conv

    def get_compression_tail(self, layer_idx: int) -> Any:
        return self._compression_tail

    def update_compressed_states(
        self,
        k: Any,
        layer_idx: int,
        attention_mask: Any = None,
        seq_length: int = 1,
        group_size: int = 1,
        tail: Any = None,
        groups: Any = None,
    ) -> Any:
        torch = _get_torch()
        self._compression_tail = tail
        if self._compressed_keys is None:
            self._compressed_keys = k.clone()
        elif k.shape[1] > 0:
            self._compressed_keys = torch.cat((self._compressed_keys, k), dim=1)
        return self._compressed_keys

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: Mapping[str, Any] | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        torch = _get_torch()
        if self._k_hist is None:
            self._k_hist = key_states.clone()
            self._v_hist = value_states.clone()
        else:
            self._k_hist = torch.cat((self._k_hist, key_states), dim=2)
            self._v_hist = torch.cat((self._v_hist, value_states), dim=2)
        return self._k_hist, self._v_hist

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._k_hist is not None:
            return int(self._k_hist.shape[2])
        return 0

    def is_recording_past(self, layer_idx: int = 0) -> bool:
        return False


def _get_decoder_layers_container(model: Any) -> Any:
    """Resolve `nn.ModuleList` of decoder layers from a `Qwen4MoeForCausalLM` or runtime."""
    nn_model, _ = _resolve_model_from_target(model)
    inner = getattr(nn_model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    if hasattr(nn_model, "layers"):
        return nn_model.layers
    raise ValueError(f"Could not locate decoder `.layers` on {type(model).__name__}")


def build_default_rope_tables(
    max_seq_len: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
    dtype: Any = None,
    device: Any = "cpu",
) -> tuple[Any, Any]:
    """Build contiguous `(max_seq_len, head_dim)` NeoX RoPE `(cos, sin)` tables."""
    torch = _get_torch()
    dt = dtype if dtype is not None else torch.float32
    dev = torch.device(device)
    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / float(head_dim))
    )
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=dev)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dt).contiguous(), emb.sin().to(dtype=dt).contiguous()


class Qwen4CubinLayerCompiler:
    """Fail-closed compiler replacing Qwen4 decoder layers with `Qwen4CompiledDecodeBlock`s."""

    def __init__(
        self,
        *,
        arch: str = ARCH_RTX5090,
        parity_tol: float = DEFAULT_PARITY_TOL,
        enable_pdl: bool = True,
        use_f16x2_lut: bool = True,
        max_kv_len: int = 128,
        use_fp8_kv_flash_decode: bool = False,
        fp8_kv_page_size: int = 16,
        fp8_kv_split_k: int = 1,
        receipt_dir: str | Path | None = None,
        engines: SupergraphCubinEngines | None = None,
    ) -> None:
        self.arch: str = str(arch).strip().lower()
        self.parity_tol: float = float(parity_tol)
        self.enable_pdl: bool = bool(enable_pdl)
        self.use_f16x2_lut: bool = bool(use_f16x2_lut)
        self.max_kv_len: int = max(8, int(max_kv_len))
        self.use_fp8_kv_flash_decode: bool = bool(use_fp8_kv_flash_decode)
        self.fp8_kv_page_size: int = int(fp8_kv_page_size)
        self.fp8_kv_split_k: int = max(1, int(fp8_kv_split_k))
        self.engines: SupergraphCubinEngines = engines or SupergraphCubinEngines(
            arch=self.arch,
            enable_pdl=self.enable_pdl,
            receipt_dir=receipt_dir,
        )
        self._original_layers: dict[int, Any] = {}
        self._compiled_blocks: dict[int, Qwen4CompiledDecodeBlock] = {}
        self._layer_states: dict[int, CompiledLayerState] = {}
        self._shared_scratchpad: CompiledDecodeScratchpad | None = None
        self._shared_pos_idx_gpu: Any = None
        self._last_summary: ModelCompilationSummary | None = None
        self._layers_container: Any = None
        self._warmup_info: dict[str, Any] = {}
        self._capture_stream: Any = None

    @property
    def shared_scratchpad(self) -> CompiledDecodeScratchpad | None:
        return self._shared_scratchpad

    @property
    def layer_states(self) -> dict[int, CompiledLayerState]:
        return dict(self._layer_states)

    @property
    def compiled_blocks(self) -> dict[int, Qwen4CompiledDecodeBlock]:
        return dict(self._compiled_blocks)

    @property
    def last_summary(self) -> ModelCompilationSummary | None:
        return self._last_summary

    def _build_layer_state(
        self,
        weights: ExtractedLayerWeights,
        *,
        pos_idx_gpu: Any,
        rope_cos: Any | None,
        rope_sin: Any | None,
        kv_arange: Any | None,
        use_fp8_kv: bool,
    ) -> CompiledLayerState:
        torch = _get_torch()
        dev = weights.device
        dt = weights.compute_dtype
        if weights.layer_kind == LAYER_KIND_DELTANET:
            return CompiledLayerState(
                layer_idx=weights.layer_idx,
                layer_kind=LAYER_KIND_DELTANET,
                dn_conv_buf=torch.zeros(
                    (1, weights.dn_conv_dim, weights.dn_conv_kernel_size),
                    dtype=torch.float32,
                    device=dev,
                ),
                dn_rec_buf=torch.zeros(
                    (1, weights.dn_num_v_heads, weights.dn_head_v_dim, weights.dn_head_k_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
            )

        max_kv = self.max_kv_len
        h_kv = weights.attn_num_kv_heads
        h_q = weights.attn_num_q_heads
        hd = weights.attn_head_dim
        k_cache = torch.zeros((1, h_kv, max_kv, hd), dtype=dt, device=dev)
        v_cache = torch.zeros((1, h_kv, max_kv, hd), dtype=dt, device=dev)
        attn_mask = torch.zeros((1, 1, 1, max_kv), dtype=torch.bool, device=dev)
        fp8_cache = None
        kv_ws = None
        if use_fp8_kv:
            from .blackwell_fp8_nvfp4_kv_attention_cubin import PagedFP8KVCache

            ps = self.fp8_kv_page_size
            n_pages = max(1, (max_kv + ps - 1) // ps)
            gs = min(128, hd)
            n_groups = hd // gs
            fp8_cache = PagedFP8KVCache(
                k_pages=torch.zeros((n_pages, h_kv, ps, hd), dtype=torch.float8_e4m3fn, device=dev),
                v_pages=torch.zeros((n_pages, h_kv, ps, hd), dtype=torch.float8_e4m3fn, device=dev),
                k_scales=torch.ones((n_pages, h_kv, ps, n_groups), dtype=torch.float16, device=dev),
                v_scales=torch.ones((n_pages, h_kv, ps, n_groups), dtype=torch.float16, device=dev),
                block_table=torch.arange(n_pages, dtype=torch.int32, device=dev).unsqueeze(0),
                seq_len_gpu=torch.zeros((1,), dtype=torch.int32, device=dev),
                page_size=ps,
                head_dim=hd,
                num_kv_heads=h_kv,
                group_size=gs,
            )
            kv_ws = self.engines.quant_kv.allocate_workspace(
                batch_size=1,
                num_q_heads=h_q,
                split_k=self.fp8_kv_split_k,
                head_dim=hd,
                device=dev,
            )
        return CompiledLayerState(
            layer_idx=weights.layer_idx,
            layer_kind=LAYER_KIND_FULL_ATTN,
            k_cache=k_cache,
            v_cache=v_cache,
            fp8_kv_cache=fp8_cache,
            kv_workspace=kv_ws,
            use_fp8_kv_flash_decode=use_fp8_kv,
            rope_cos_table=rope_cos,
            rope_sin_table=rope_sin,
            pos_idx_gpu=pos_idx_gpu,
            kv_arange=kv_arange,
            attn_mask_buf=attn_mask,
            head_arange=torch.arange(h_kv, dtype=torch.int64, device=dev),
        )

    def _verify_layer_parity(
        self,
        orig_layer: Any,
        compiled_block: Qwen4CompiledDecodeBlock,
        calibration_inputs: Sequence[Any],
        *,
        parity_tol: float,
    ) -> tuple[bool, float, float, str]:
        """Strict fail-closed multi-step calibration gate against `orig_layer`."""
        torch = _get_torch()
        w = compiled_block.weights

        # 0. Strict zero-weight-duplication audit
        dup_bytes = w.duplicated_weight_bytes()
        if dup_bytes != 0:
            return False, float("inf"), float("inf"), f"weight_duplication_detected: {dup_bytes} B"

        st_cal = compiled_block.static_state.clone_state()
        if w.layer_kind == LAYER_KIND_DELTANET:
            # Seed non-zero recurrent & conv state so recurrence math is genuinely exercised!
            gen = torch.Generator(device="cpu")
            gen.manual_seed(10007 + w.layer_idx)
            init_conv = (
                torch.randn(st_cal.dn_conv_buf.shape, generator=gen, dtype=torch.float32) * 0.05
            ).to(device=w.device)
            init_rec_hf = (
                torch.randn(
                    (1, w.dn_num_v_heads, w.dn_head_k_dim, w.dn_head_v_dim),
                    generator=gen,
                    dtype=torch.float32,
                )
                * 0.05
            ).to(device=w.device)
            st_cal.dn_conv_buf.copy_(init_conv)
            st_cal.dn_rec_buf.copy_(init_rec_hf.transpose(-1, -2).contiguous())
            ref_cache = _CalibrationSingleLayerCache(
                layer_idx=w.layer_idx,
                dn_conv=init_conv.to(dtype=w.compute_dtype).clone(),
                dn_rec_hf=init_rec_hf.clone(),
            )
        else:
            ref_cache = _CalibrationSingleLayerCache(layer_idx=w.layer_idx)
            st_cal.pos_idx_gpu.fill_(0)

        worst_out_err = 0.0
        worst_state_err = 0.0
        with torch.no_grad():
            for step_i, raw_x in enumerate(calibration_inputs):
                x_step = raw_x.to(device=w.device, dtype=w.compute_dtype).reshape(
                    1, 1, w.hc_streams * w.hidden_size
                ).contiguous()
                pos_emb = None
                attn_mask_ref = None
                if w.layer_kind == LAYER_KIND_FULL_ATTN:
                    st_cal.pos_idx_gpu.fill_(step_i)
                    c_row = st_cal.rope_cos_table[step_i : step_i + 1].unsqueeze(0)  # (1, 1, D)
                    s_row = st_cal.rope_sin_table[step_i : step_i + 1].unsqueeze(0)
                    pos_emb = (c_row, s_row)
                    # Real HF `Qwen4MoeTextQSAIndexer` expects cumulative count mask `[0, 1, ..., step_i + 1]`
                    if getattr(getattr(orig_layer, "self_attn", None), "indexer", None) is not None:
                        attn_mask_ref = torch.arange(
                            step_i + 2, dtype=torch.long, device=w.device
                        ).unsqueeze(0)

                # Reference original layer forward
                y_ref = orig_layer(
                    x_step.clone(),
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask_ref,
                    conv_mask=None,
                    cache=ref_cache,
                )
                # Compiled zero-Python `.cubin` block forward
                y_comp = compiled_block.forward_compiled_b1(
                    x_step.clone(),
                    state=st_cal,
                )

                if not bool(torch.isfinite(y_comp).all().item()):
                    return False, float("inf"), float("inf"), "non_finite_compiled_output"

                out_err = float((y_comp.float() - y_ref.float()).abs().max().item())
                worst_out_err = max(worst_out_err, out_err)

                if w.layer_kind == LAYER_KIND_DELTANET:
                    rec_comp_hf = st_cal.dn_rec_buf.transpose(-1, -2)
                    rec_ref_hf = ref_cache.get_recurrent_state(w.layer_idx)
                    s_err = float((rec_comp_hf.float() - rec_ref_hf.float()).abs().max().item())
                    c_err = float(
                        (st_cal.dn_conv_buf.float() - ref_cache.get_conv_state(w.layer_idx).float())
                        .abs()
                        .max()
                        .item()
                    )
                    worst_state_err = max(worst_state_err, s_err, c_err)
                else:
                    k_ref = ref_cache._k_hist
                    v_ref = ref_cache._v_hist
                    seq_l = int(k_ref.shape[2])
                    k_err = float(
                        (st_cal.k_cache[:, :, :seq_l, :].float() - k_ref.float()).abs().max().item()
                    )
                    v_err = float(
                        (st_cal.v_cache[:, :, :seq_l, :].float() - v_ref.float()).abs().max().item()
                    )
                    worst_state_err = max(worst_state_err, k_err, v_err)

        if worst_out_err > parity_tol:
            return (
                False,
                worst_out_err,
                worst_state_err,
                f"parity_exceeded: max_abs_err={worst_out_err:.3e} > tol={parity_tol:.3e}",
            )
        if worst_state_err > parity_tol:
            return (
                False,
                worst_out_err,
                worst_state_err,
                f"state_parity_exceeded: state_max_abs_err={worst_state_err:.3e} > tol={parity_tol:.3e}",
            )
        return True, worst_out_err, worst_state_err, ""

    def compile_decoder_layers(
        self,
        model_or_runtime: Any,
        *,
        calibration_hidden_states: Sequence[Any] | None = None,
        calibration_steps: int = 2,
        parity_tol: float | None = None,
        rope_cos_table: Any | None = None,
        rope_sin_table: Any | None = None,
        layer_indices: Sequence[int] | None = None,
        seed: int = 2026,
    ) -> ModelCompilationSummary:
        """Compile eligible decoder layers in-place behind a strict fail-closed `<= 1e-4` parity gate."""
        torch = _get_torch()
        layers = _get_decoder_layers_container(model_or_runtime)
        self._layers_container = layers
        tol = float(parity_tol if parity_tol is not None else self.parity_tol)
        n_layers = len(layers)
        target_indices = (
            set(int(i) for i in layer_indices) if layer_indices is not None else set(range(n_layers))
        )

        # Pass 1: Probe compatible layers to size ONE shared zero-alloc scratchpad & warmup `.cubin`s
        probed_weights: dict[int, ExtractedLayerWeights] = {}
        probe_errors: dict[int, str] = {}
        for li in range(n_layers):
            if li not in target_indices:
                probe_errors[li] = "skipped_by_layer_indices"
                continue
            orig_l = layers[li]
            if isinstance(orig_l, Qwen4CompiledDecodeBlock):
                orig_l = orig_l.orig_layer
            try:
                probed_weights[li] = _extract_decoder_layer_weights(orig_l, layer_idx=li)
            except Exception as exc:
                probe_errors[li] = f"incompatible_layer: {exc}"

        if probed_weights:
            first_w = next(iter(probed_weights.values()))
            dev = first_w.device
            dt = first_w.compute_dtype
            max_h = max(w.hidden_size for w in probed_weights.values())
            max_s = max(w.hc_streams for w in probed_weights.values())
            max_k = max(w.top_k for w in probed_weights.values())
            max_e = max(w.num_experts for w in probed_weights.values())
            max_i = max(w.moe_intermediate for w in probed_weights.values())
            max_sh = max(w.shared_intermediate for w in probed_weights.values())
            max_lr = max(
                max(
                    w.attn_hc_mix_down.out_features if w.attn_hc_mix_down is not None else 0,
                    w.mlp_hc_mix_down.out_features if w.mlp_hc_mix_down is not None else 0,
                )
                for w in probed_weights.values()
            )
            max_dn_hk = max(w.dn_num_k_heads for w in probed_weights.values())
            max_dn_hv = max(w.dn_num_v_heads for w in probed_weights.values())
            max_dn_dk = max(w.dn_head_k_dim for w in probed_weights.values())
            max_dn_dv = max(w.dn_head_v_dim for w in probed_weights.values())
            max_dn_cd = max(w.dn_conv_dim for w in probed_weights.values())
            max_aq = max(w.attn_num_q_heads for w in probed_weights.values())
            max_akv = max(w.attn_num_kv_heads for w in probed_weights.values())
            max_ahd = max(w.attn_head_dim for w in probed_weights.values())
            max_fp8_in = max(w.max_linear_dims()[0] for w in probed_weights.values())
            max_fp8_out = max(w.max_linear_dims()[1] for w in probed_weights.values())
            need_dense_gather = any(
                w.experts_mode in ("dense", "mixed_dense_lut2") for w in probed_weights.values()
            )

            self._shared_scratchpad = CompiledDecodeScratchpad(
                hidden_size=max_h,
                hc_streams=max_s,
                top_k=max_k,
                moe_intermediate=max_i,
                shared_intermediate=max_sh,
                hc_lowrank=max_lr,
                dn_h_k=max_dn_hk,
                dn_h_v=max_dn_hv,
                dn_d_k=max_dn_dk,
                dn_d_v=max_dn_dv,
                dn_conv_dim=max_dn_cd,
                attn_h_q=max_aq,
                attn_h_kv=max_akv,
                attn_head_dim=max_ahd,
                max_fp8_in_dim=max_fp8_in,
                max_fp8_out_dim=max_fp8_out,
                allocate_dense_gu_gather=need_dense_gather,
                dtype=dt,
                device=dev,
            )
            self._shared_pos_idx_gpu = torch.zeros((1,), dtype=torch.int64, device=dev)
            kv_arange = torch.arange(self.max_kv_len, dtype=torch.int64, device=dev)
            if rope_cos_table is not None and rope_sin_table is not None:
                eff_cos = rope_cos_table.to(device=dev, dtype=dt).contiguous()
                eff_sin = rope_sin_table.to(device=dev, dtype=dt).contiguous()
            elif max_ahd > 0:
                eff_cos, eff_sin = None, None
                # Auto-extract exact RoPE table (incl. Qwen4 partial rotary!) from model.model.rotary_emb if present
                nn_m, _ = _resolve_model_from_target(model_or_runtime)
                rot_mod = getattr(getattr(nn_m, "model", None), "rotary_emb", None)
                if rot_mod is not None:
                    try:
                        with torch.no_grad():
                            pos_tbl = (
                                torch.arange(self.max_kv_len, dtype=torch.long, device=dev)
                                .view(1, 1, self.max_kv_len)
                                .expand(3, 1, self.max_kv_len)
                            )
                            dummy_x = torch.empty((1, self.max_kv_len, 1), dtype=dt, device=dev)
                            c_t, s_t = rot_mod(dummy_x, pos_tbl)
                            if c_t.ndim == 3 and int(c_t.shape[1]) == self.max_kv_len and int(c_t.shape[2]) <= max_ahd:
                                eff_cos = c_t[0].detach().to(device=dev, dtype=dt).contiguous()
                                eff_sin = s_t[0].detach().to(device=dev, dtype=dt).contiguous()
                    except Exception:
                        eff_cos, eff_sin = None, None
                if eff_cos is None or eff_sin is None:
                    eff_cos, eff_sin = build_default_rope_tables(
                        self.max_kv_len, max_ahd, dtype=dt, device=dev
                    )
            else:
                eff_cos, eff_sin = None, None

            self._warmup_info = self.engines.warmup(
                device=dev,
                num_experts=max_e,
                attn_head_dim=max_ahd if max_ahd > 0 else 128,
                need_quant_kv=bool(self.use_fp8_kv_flash_decode and max_ahd > 0),
            )
        else:
            kv_arange = None
            eff_cos = None
            eff_sin = None

        # Build deterministic calibration hidden states if caller did not supply them
        cal_steps = max(1, int(calibration_steps))
        receipts: list[LayerCompilationReceipt] = []
        active_kernels_set: list[str] = []
        worst_out = 0.0
        worst_state = 0.0
        total_dup = 0
        compiled_count = 0

        for li in range(n_layers):
            if li not in probed_weights:
                orig_l = layers[li]
                lkind = (
                    LAYER_KIND_DELTANET
                    if getattr(orig_l, "linear_attn", None) is not None
                    else (
                        LAYER_KIND_FULL_ATTN
                        if getattr(orig_l, "self_attn", None) is not None
                        else LAYER_KIND_UNKNOWN
                    )
                )
                receipts.append(
                    LayerCompilationReceipt(
                        layer_idx=li,
                        layer_kind=lkind,
                        compiled=False,
                        fallback_reason=probe_errors.get(li, "uncompiled"),
                        parity_tol=tol,
                        calibration_steps=0,
                    )
                )
                continue

            orig_l = layers[li]
            if isinstance(orig_l, Qwen4CompiledDecodeBlock):
                orig_l = orig_l.orig_layer
            w = probed_weights[li]

            # Build calibration inputs for this layer's shape/device
            if calibration_hidden_states is not None:
                cal_inputs = list(calibration_hidden_states)
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed) + 97 * li)
                cal_inputs = [
                    (
                        torch.randn(
                            (1, 1, w.hc_streams * w.hidden_size),
                            generator=gen,
                            dtype=torch.float32,
                        )
                        * 0.25
                    ).to(device=w.device, dtype=w.compute_dtype)
                    for _ in range(cal_steps)
                ]

            try:
                l_state = self._build_layer_state(
                    w,
                    pos_idx_gpu=self._shared_pos_idx_gpu,
                    rope_cos=eff_cos,
                    rope_sin=eff_sin,
                    kv_arange=kv_arange,
                    use_fp8_kv=bool(self.use_fp8_kv_flash_decode and w.layer_kind == LAYER_KIND_FULL_ATTN),
                )
                can_share_scratch = (
                    self._shared_scratchpad is not None
                    and self._shared_scratchpad.dtype == w.compute_dtype
                    and self._shared_scratchpad.device == w.device
                    and self._shared_scratchpad.hidden_size == w.hidden_size
                    and self._shared_scratchpad.hc_streams == w.hc_streams
                    and self._shared_scratchpad.top_k == w.top_k
                    and self._shared_scratchpad.moe_intermediate == w.moe_intermediate
                )
                cand_block = Qwen4CompiledDecodeBlock.from_decoder_layer(
                    orig_l,
                    layer_idx=li,
                    engines=self.engines,
                    scratchpad=self._shared_scratchpad if can_share_scratch else None,
                    static_state=l_state,
                    enable_pdl=self.enable_pdl,
                    use_f16x2_lut=self.use_f16x2_lut,
                )
                ok, max_err, st_err, reason = self._verify_layer_parity(
                    orig_l, cand_block, cal_inputs, parity_tol=tol
                )
                dup_b = cand_block.weights.duplicated_weight_bytes()
            except Exception as exc:
                ok = False
                max_err = float("inf")
                st_err = float("inf")
                reason = f"compilation_error: {exc}"
                dup_b = 0
                cand_block = None
                l_state = None

            if ok and cand_block is not None and l_state is not None:
                self._original_layers[li] = orig_l
                self._compiled_blocks[li] = cand_block
                self._layer_states[li] = l_state
                layers[li] = cand_block
                compiled_count += 1
                worst_out = max(worst_out, max_err)
                worst_state = max(worst_state, st_err)
                total_dup += dup_b
                k_tuple = cand_block.active_kernels()
                for kn in k_tuple:
                    if kn not in active_kernels_set:
                        active_kernels_set.append(kn)
                receipts.append(
                    LayerCompilationReceipt(
                        layer_idx=li,
                        layer_kind=w.layer_kind,
                        compiled=True,
                        fallback_reason="",
                        max_abs_err=max_err,
                        state_max_abs_err=st_err,
                        weight_bytes_duplicated=dup_b,
                        kernels_enabled=k_tuple,
                        parity_tol=tol,
                        calibration_steps=len(cal_inputs),
                    )
                )
            else:
                receipts.append(
                    LayerCompilationReceipt(
                        layer_idx=li,
                        layer_kind=w.layer_kind,
                        compiled=False,
                        fallback_reason=reason,
                        max_abs_err=max_err,
                        state_max_abs_err=st_err,
                        weight_bytes_duplicated=dup_b,
                        kernels_enabled=(),
                        parity_tol=tol,
                        calibration_steps=len(cal_inputs),
                    )
                )

        summary = ModelCompilationSummary(
            total_layers=n_layers,
            compiled_layers=compiled_count,
            fallback_layers=n_layers - compiled_count,
            worst_max_abs_err=worst_out,
            worst_state_max_abs_err=worst_state,
            total_weight_bytes_duplicated=total_dup,
            receipts=receipts,
            active_kernels=tuple(active_kernels_set),
            zero_spill_verified=bool(self._warmup_info.get("zero_spill_verified", False)),
            pdl_active=bool(self._warmup_info.get("pdl_active", False)),
        )
        self._last_summary = summary
        return summary

    def restore_original_layers(self) -> int:
        """Restore all swapped layers back to their original `Qwen4MoeTextDecoderLayer`s."""
        if self._layers_container is None:
            return 0
        restored = 0
        for li, orig_l in list(self._original_layers.items()):
            self._layers_container[li] = orig_l
            restored += 1
        self._original_layers.clear()
        self._compiled_blocks.clear()
        return restored

    def reset_states(self, *, start_pos: int = 0) -> None:
        """Zero all compiled layer recurrent/KV states and set position cursor to `start_pos`."""
        if self._shared_pos_idx_gpu is not None:
            self._shared_pos_idx_gpu.fill_(int(start_pos))
        for st in self._layer_states.values():
            if st.dn_conv_buf is not None:
                st.dn_conv_buf.zero_()
            if st.dn_rec_buf is not None:
                st.dn_rec_buf.zero_()
            if st.k_cache is not None:
                st.k_cache.zero_()
            if st.v_cache is not None:
                st.v_cache.zero_()
            if st.fp8_kv_cache is not None:
                st.fp8_kv_cache.k_pages.zero_()
                st.fp8_kv_cache.v_pages.zero_()
                st.fp8_kv_cache.k_scales.fill_(1.0)
                st.fp8_kv_cache.v_scales.fill_(1.0)
                st.fp8_kv_cache.seq_len_gpu.zero_()

    def capture_layer_stack_cudagraph(
        self,
        model_or_runtime: Any,
        *,
        sample_hc_input: Any | None = None,
        warmup_iters: int = 2,
        capture_stream: Any | None = None,
    ) -> CapturedDecodeGraph:
        """Capture ONE static `torch.cuda.CUDAGraph` executing the full compiled layer stack."""
        torch = _get_torch()
        if not _cuda_runtime_usable():
            raise SupergraphCompilerError("CUDA is unavailable; cannot capture CUDAGraph")
        if self._shared_scratchpad is None or not self._compiled_blocks:
            raise SupergraphCompilerError(
                "Call compile_decoder_layers(...) before capture_layer_stack_cudagraph(...)"
            )

        layers = _get_decoder_layers_container(model_or_runtime)
        sc = self._shared_scratchpad
        dev = sc.device
        dt = sc.dtype
        sd = sc.hc_streams * sc.hidden_size

        in_hc = (
            sample_hc_input.detach().to(device=dev, dtype=dt).reshape(1, 1, sd).clone().contiguous()
            if sample_hc_input is not None
            else torch.zeros((1, 1, sd), dtype=dt, device=dev)
        )
        out_hc = torch.empty((1, 1, sd), dtype=dt, device=dev)
        ptrs_before = sc.snapshot_data_ptrs()

        def _run_stack(x_in: Any) -> Any:
            h = x_in
            for layer_mod in layers:
                h = layer_mod(h)
            return h

        # Reuse ONE capture stream to avoid allocating duplicate 8+ MiB cuBLAS workspaces!
        if capture_stream is not None:
            cap_stream = capture_stream
        else:
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(device=dev)
            cap_stream = self._capture_stream

        # Try capturing with PDL enabled first; fall back cleanly to non-PDL if driver disallows PDL in graph
        pdl_modes = (True, False) if self.enable_pdl else (False,)
        last_exc: Exception | None = None
        for try_pdl in pdl_modes:
            for blk in self._compiled_blocks.values():
                blk.enable_pdl = try_pdl
                blk._in_graph_capture = True
            try:
                cap_stream.wait_stream(torch.cuda.current_stream(dev))
                t0 = time.perf_counter()
                with torch.no_grad(), torch.cuda.stream(cap_stream):
                    for _ in range(max(1, int(warmup_iters))):
                        y_w = _run_stack(in_hc)
                        out_hc.copy_(y_w)
                torch.cuda.current_stream(dev).wait_stream(cap_stream)
                torch.cuda.synchronize(dev)

                graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph, stream=cap_stream):
                    y_g = _run_stack(in_hc)
                    out_hc.copy_(y_g)
                torch.cuda.synchronize(dev)
                cap_ms = (time.perf_counter() - t0) * 1000.0
                sc.assert_address_invariance(ptrs_before)

                return CapturedDecodeGraph(
                    graph=graph,
                    input_hc=in_hc,
                    output_hc=out_hc,
                    pos_idx_gpu=self._shared_pos_idx_gpu,
                    scratchpad_ptrs=ptrs_before,
                    pdl_captured=bool(try_pdl),
                    capture_ms=cap_ms,
                    layer_count=len(layers),
                    compiled_layer_count=len(self._compiled_blocks),
                )
            except Exception as exc:
                last_exc = exc
                if not try_pdl:
                    raise
            finally:
                for blk in self._compiled_blocks.values():
                    blk._in_graph_capture = False

        raise SupergraphCompilerError(f"CUDAGraph capture failed: {last_exc}")

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        compile_layers: bool = True,
        calibration_steps: int = 2,
    ) -> dict[str, Any]:
        """Drop-in wiring hook for `Qwen4E8NativeRuntime` (`@speed-wiring`)."""
        summary: ModelCompilationSummary | None = None
        if compile_layers:
            summary = self.compile_decoder_layers(
                runtime, calibration_steps=calibration_steps
            )
        setattr(runtime, "_cubin_layer_compiler", self)
        setattr(runtime, "cubin_layer_compiler_telemetry", self.telemetry)
        return self.telemetry() if summary is None else summary.to_dict()

    def telemetry(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "arch": self.arch,
            "parity_tol": self.parity_tol,
            "enable_pdl": self.enable_pdl,
            "use_fp8_kv_flash_decode": self.use_fp8_kv_flash_decode,
            "compiled_layers": len(self._compiled_blocks),
            "scratchpad_bytes": self._shared_scratchpad.total_bytes() if self._shared_scratchpad is not None else 0,
            "zero_spill_verified": bool(self._warmup_info.get("zero_spill_verified", False)),
            "summary": self._last_summary.to_dict() if self._last_summary is not None else None,
        }

    def close(self) -> None:
        self.engines.close()


def compile_decoder_layers(
    model_or_runtime: Any,
    *,
    arch: str = ARCH_RTX5090,
    parity_tol: float = DEFAULT_PARITY_TOL,
    enable_pdl: bool = True,
    use_f16x2_lut: bool = True,
    max_kv_len: int = 128,
    use_fp8_kv_flash_decode: bool = False,
    calibration_hidden_states: Sequence[Any] | None = None,
    calibration_steps: int = 2,
    rope_cos_table: Any | None = None,
    rope_sin_table: Any | None = None,
    layer_indices: Sequence[int] | None = None,
    seed: int = 2026,
) -> tuple[Qwen4CubinLayerCompiler, ModelCompilationSummary]:
    """Convenience functional entrypoint: instantiate `Qwen4CubinLayerCompiler` and compile in-place."""
    compiler = Qwen4CubinLayerCompiler(
        arch=arch,
        parity_tol=parity_tol,
        enable_pdl=enable_pdl,
        use_f16x2_lut=use_f16x2_lut,
        max_kv_len=max_kv_len,
        use_fp8_kv_flash_decode=use_fp8_kv_flash_decode,
    )
    summary = compiler.compile_decoder_layers(
        model_or_runtime,
        calibration_hidden_states=calibration_hidden_states,
        calibration_steps=calibration_steps,
        parity_tol=parity_tol,
        rope_cos_table=rope_cos_table,
        rope_sin_table=rope_sin_table,
        layer_indices=layer_indices,
        seed=seed,
    )
    return compiler, summary


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "AmdahlSwapEstimate",
    "CANONICAL_DECODE_OPS",
    "CapturedDecodeGraph",
    "CompiledDecodeScratchpad",
    "CompiledLayerState",
    "DEFAULT_BENCH_VRAM_BUDGET_BYTES",
    "DEFAULT_CUBIN_SWAP_SPECS",
    "DEFAULT_PARITY_TOL",
    "DecodeProfileReport",
    "ExtractedLayerWeights",
    "ExtractedLinearRef",
    "LAYER_KIND_DELTANET",
    "LAYER_KIND_FULL_ATTN",
    "LAYER_KIND_UNKNOWN",
    "LayerCompilationReceipt",
    "LayerParityViolationError",
    "ModelCompilationSummary",
    "OpTimingSummary",
    "Qwen4CompiledDecodeBlock",
    "Qwen4CubinLayerCompiler",
    "Qwen4DecodeOpProfiler",
    "SupergraphAddressDriftError",
    "SupergraphCompilerError",
    "SupergraphCubinEngines",
    "SupergraphVRAMBudgetError",
    "VERSION",
    "build_default_rope_tables",
    "compile_decoder_layers",
    "compute_amdahl_report",
]
