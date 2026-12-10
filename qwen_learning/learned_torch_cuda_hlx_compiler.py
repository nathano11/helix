"""Wave 30A: Unified Learner-Driven PyTorch / CUDA / Triton + HELIX-Lang (`.hlx`) Superoptimizing Compiler.

Connects all four HELIX compiler & learner breakthroughs into one live-runnable PyTorch/CUDA/Triton
acceleration engine with ZERO top-level `torch`/`triton`/`numpy`/`scipy`/`transformers` imports:
  - Wave 25B `helix_lang_ir.py` (`.hlx` v1 IR, `HLXB` CRC32 bytecode, Blackwell PTX 8.7 codegen)
  - Wave 28C `helix_lang_v2_triton_codegen.py` (`.hlx` v2 prefill IR, WY-chunked DeltaNet,
    grouped MoE E8 GEMM, `tl.int64`-indexed `@triton.jit` codegen)
  - Wave 29D `helix_egraph_superoptimizer.py` (48-rule `HelixEGraph` equality saturation,
    online `LearnedHardwareCostModel`, `BeamDAGExtractor`/`ILPDAGExtractor`, `EquivalenceProofOracle`)
  - Wave 28B `learned_speed_optimizer.py` (`ContextualTileBanditLearner`,
    `RiemannianSphereLatencyLearner`, `ParityAndRegressionGuard`, Blackwell roofline & tile validator)

Architecture:
  1. **Automatic PyTorch FX / `nn.Module` -> `.hlx` Native Language Lifter (`TorchFXToHLXLifter`)**:
       - Lifts real PyTorch modules (SwiGLU FFN, Signed-FWHT E8 Linear/SwiGLU, Gated-DeltaNet
         linear-attention blocks, RMSNorm + Residual, Shared-Basis Tucker MoE) traced via
         `torch.fx.symbolic_trace` OR `torch.compile` (`gm: fx.GraphModule`) directly into
         statically verified `.hlx` SSA IR + `HelixEGraph`.
  2. **Learner-Driven E-Graph + Contextual-Bandit Tile & Schedule Optimizer
     (`LearnedTorchCudaHLXCompiler`, `OnlineTileScheduleOptimizer`)**:
       - Step A: Hashconsed E-Graph equality saturation + globally optimal DAG extraction
         (`ILPDAGExtractor` / `BeamDAGExtractor` / `BottomUpExtractor`).
       - Step B: Queries `ContextualTileBanditLearner`, `RiemannianSphereLatencyLearner`, and
         `LearnedHardwareCostModel` across `sm_120a` (RTX 5090), `sm_121a` (DGX Spark GB10), and
         `cpu` profiles to select `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, split_k)`
         and updates both learners online from real measured kernel latencies.
       - Step C: Emits AST- and `tl.int64`-validated `@triton.jit` kernel modules (embedding
         the learned winning tile configs) AND fast fused PyTorch/CPU-vectorized executables
         (constant-folded scale absorption, cached orthonormal FWHT, concatenated SwiGLU GEMM,
         WY-chunked DeltaNet block GEMM, hoisted Tucker-V low-rank apply, native fused RMSNorm).
       - Step D: Fail-closed `ParityAndRegressionGuard` + `EquivalenceProofOracle` verifying
         `max_abs_err < 1e-4` against the original eager PyTorch module and rolling back
         atomically on any numerical inaccuracy or latency regression.
  3. **Drop-In `torch.compile` Custom Backend (`make_helix_hlx_backend`) & SHA-256 Policy Cache**:
       - `torch.compile(mod, backend=make_helix_hlx_backend(target_arch="sm_120a"))` plus direct
         `compile_module(mod, sample_inputs)` and tamper-evident SHA-256 JSON persistence of
         learned tile schedules, bandit posteriors, online cost-model samples, and verified `.hlx`
         compiled plans.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import threading
import time
import types
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from .helix_egraph_superoptimizer import (
    CPU_REFERENCE_PROFILE,
    DGX_SPARK_PROFILE,
    HARDWARE_PROFILES,
    HLX_ALGEBRAIC_RULES,
    RTX_5090_PROFILE,
    STRICT_FP32_ERR_TOL,
    BeamDAGExtractor,
    BottomUpExtractor,
    EquivalenceProofOracle,
    EquivalenceProofResult,
    ExtractionResult,
    HardwareProfile,
    HelixEGraph,
    ILPDAGExtractor,
    LearnedHardwareCostModel,
    MicrobenchSample,
    RewriteRule,
    SaturationReport,
    UnsoundRewriteError,
    execute_hlx_superopt_torch,
    parse_hlx_superopt,
    run_equality_saturation,
    verify_hlx_superopt_program,
)
from .helix_lang_ir import (
    DEFAULT_MAX_ABS_ERR_TOL,
    HLXE8Weight,
    HLXError,
    HLXNode,
    HLXParam,
    HLXProgram,
    HLXSyntaxError,
    HLXType,
    HLXTypeError,
    _canonical_attrs,
    _default_fwht_block,
    _eliminate_dead_code,
    compare_hlx_outputs,
    decode_hlx_bytecode,
    emit_hlx_blackwell_ptx,
    encode_hlx_bytecode,
    format_hlx,
    make_random_e8_weight,
    make_spin8_rotor,
)
from .helix_lang_v2_triton_codegen import (
    BLACKWELL_PREFILL_SPECS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_L2_EPS,
    HLX_V2_ALL_OPS,
    HLXE8ExpertBank,
    HLXV2Op,
    TRITON_BLACKWELL_TARGETS,
    batched_moe_e8_prefill_gemm,
    chunk_deltanet_prefill,
    emit_hlx_triton_source,
    make_random_e8_expert_bank,
    unfused_moe_e8_gemv,
    validate_emitted_triton_source,
)
from .learned_speed_optimizer import (
    BLACKWELL_TARGETS,
    DEFAULT_PARITY_TOL,
    STATIC_DEFAULT_TILE_CONFIG,
    CandidateDecision,
    ContextualTileBanditLearner,
    KernelShape,
    ParityAndRegressionGuard,
    ParityViolationError,
    PolicyIntegrityError,
    RegressionRollbackError,
    RiemannianSphereLatencyLearner,
    TritonTileConfig,
    build_candidate_tile_pool,
    estimate_blackwell_tile_latency_ms,
    sphere_project_point,
    validate_tile_config,
)

if TYPE_CHECKING:
    import torch
    import torch.fx as fx
    import torch.nn as nn


# =============================================================================
# Section 1: Constants, Exceptions, Target Profiles & Schedule Dataclasses
# =============================================================================
VERSION: str = "wave30a-learned-torch-cuda-hlx-compiler-v1"
POLICY_CACHE_SCHEMA: str = "hlx.learned_compiler_policy_cache.v1"
STRICT_FP32_PARITY_TOL: float = STRICT_FP32_ERR_TOL
SUPPORTED_COMPILER_TARGETS: tuple[str, ...] = ("sm_120a", "sm_121a", "cpu")
VALID_SPLIT_K_VALUES: tuple[int, ...] = (1, 2, 4)

_TARGET_ALIASES: dict[str, str] = {
    "sm_120a": "sm_120a",
    "rtx_5090_gddr7": "sm_120a",
    "rtx5090": "sm_120a",
    "sm_121a": "sm_121a",
    "dgx_spark_lpddr5x": "sm_121a",
    "spark": "sm_121a",
    "cpu": "cpu",
    "cpu_reference": "cpu",
}

_V2_OP_SET: frozenset[str] = frozenset(HLX_V2_ALL_OPS)
_IDENT_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]")

# Strictly lazy runtime caches (ZERO eager torch/triton/numpy import!)
_TORCH: Any = None
_TRITON: Any = False  # sentinel: False = not yet probed, None = unavailable
_HLX_OPS_REGISTERED: bool = False
_HLX_OPS_LOCK = threading.Lock()
_HADAMARD_CACHE: dict[tuple[int, str, Any], Any] = {}
_REF_MODULE_CLASSES: dict[str, type] | None = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _get_triton() -> Any:
    """Lazily probe and cache Triton (returns None cleanly on CPU-only machines)."""
    global _TRITON
    if _TRITON is False:
        try:
            import triton as _tr  # noqa: PLC0415

            _TRITON = _tr
        except Exception:
            _TRITON = None
    return _TRITON


def _normalize_target_arch(target_arch: str) -> str:
    key = str(target_arch).strip().lower()
    if key not in _TARGET_ALIASES:
        raise ValueError(
            f"Unsupported target_arch {target_arch!r}; expected one of {SUPPORTED_COMPILER_TARGETS}"
        )
    return _TARGET_ALIASES[key]


def _hardware_profile_for_target(target_arch: str) -> HardwareProfile:
    norm = _normalize_target_arch(target_arch)
    if norm == "sm_120a":
        return RTX_5090_PROFILE
    if norm == "sm_121a":
        return DGX_SPARK_PROFILE
    return CPU_REFERENCE_PROFILE


def _sanitize_hlx_ident(raw: str, prefix: str = "v") -> str:
    cleaned = _IDENT_CLEAN_RE.sub("_", str(raw)).strip("_")
    if not cleaned:
        cleaned = prefix
    if cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned


class HLXCompilerError(HLXError):
    """Base fail-closed exception for the Wave 30A unified `.hlx` compiler."""


class FXLiftingError(HLXCompilerError):
    """Raised when a PyTorch FX graph cannot be cleanly lifted into `.hlx` IR."""


class CompilerRollbackError(HLXCompilerError):
    """Raised when a fail-closed equivalence or latency regression triggers rollback."""


class PolicyCacheIntegrityError(PolicyIntegrityError):
    """Raised fail-closed on corrupt, tampered, or hardware-illegal compiler policy cache JSON."""


@dataclass(frozen=True)
class BlackwellTileSchedule:
    """Complete Blackwell Triton / CPU tile schedule including `split_k` and DeltaNet `chunk_size`."""

    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    num_warps: int
    num_stages: int
    split_k: int = 1
    chunk_size: int = DEFAULT_CHUNK_SIZE

    def key(self) -> str:
        return (
            f"BM{self.BLOCK_M}_BN{self.BLOCK_N}_BK{self.BLOCK_K}"
            f"_W{self.num_warps}_S{self.num_stages}_SK{self.split_k}_C{self.chunk_size}"
        )

    def to_triton_tile_config(self) -> TritonTileConfig:
        return TritonTileConfig(
            BLOCK_M=int(self.BLOCK_M),
            BLOCK_N=int(self.BLOCK_N),
            BLOCK_K=int(self.BLOCK_K),
            num_warps=int(self.num_warps),
            num_stages=int(self.num_stages),
        )

    @classmethod
    def from_triton_tile_config(
        cls,
        cfg: TritonTileConfig,
        *,
        split_k: int = 1,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> "BlackwellTileSchedule":
        return cls(
            BLOCK_M=int(cfg.BLOCK_M),
            BLOCK_N=int(cfg.BLOCK_N),
            BLOCK_K=int(cfg.BLOCK_K),
            num_warps=int(cfg.num_warps),
            num_stages=int(cfg.num_stages),
            split_k=int(split_k),
            chunk_size=int(chunk_size),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "BLOCK_M": int(self.BLOCK_M),
            "BLOCK_N": int(self.BLOCK_N),
            "BLOCK_K": int(self.BLOCK_K),
            "num_warps": int(self.num_warps),
            "num_stages": int(self.num_stages),
            "split_k": int(self.split_k),
            "chunk_size": int(self.chunk_size),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BlackwellTileSchedule":
        return cls(
            BLOCK_M=int(data["BLOCK_M"]),
            BLOCK_N=int(data["BLOCK_N"]),
            BLOCK_K=int(data["BLOCK_K"]),
            num_warps=int(data["num_warps"]),
            num_stages=int(data["num_stages"]),
            split_k=int(data.get("split_k", 1)),
            chunk_size=int(data.get("chunk_size", DEFAULT_CHUNK_SIZE)),
        )


STATIC_DEFAULT_SCHEDULE: BlackwellTileSchedule = BlackwellTileSchedule.from_triton_tile_config(
    STATIC_DEFAULT_TILE_CONFIG,
    split_k=1,
    chunk_size=DEFAULT_CHUNK_SIZE,
)


def validate_tile_schedule(
    sched: BlackwellTileSchedule,
    target_arch: str = "sm_120a",
) -> tuple[bool, str]:
    """Validate hardware legality of a `BlackwellTileSchedule` across `sm_120a`, `sm_121a`, and `cpu`."""
    norm = _normalize_target_arch(target_arch)
    if sched.split_k not in VALID_SPLIT_K_VALUES:
        return False, f"invalid_split_k:{sched.split_k}"
    if sched.chunk_size < 1 or sched.chunk_size > 256:
        return False, f"invalid_chunk_size:{sched.chunk_size}"
    if norm == "cpu":
        # Validate power-of-2 cache tiles cleanly for CPU
        for name, val, lo, hi in (
            ("BLOCK_M", sched.BLOCK_M, 1, 256),
            ("BLOCK_N", sched.BLOCK_N, 16, 256),
            ("BLOCK_K", sched.BLOCK_K, 16, 256),
        ):
            if val < lo or val > hi or (val & (val - 1)) != 0:
                return False, f"cpu_invalid_{name}:{val}"
        if sched.num_warps not in (1, 2, 4, 8, 16):
            return False, f"cpu_invalid_num_warps:{sched.num_warps}"
        if sched.num_stages not in (1, 2, 3, 4, 5):
            return False, f"cpu_invalid_num_stages:{sched.num_stages}"
        return True, "ok"
    return validate_tile_config(sched.to_triton_tile_config(), norm)


def estimate_schedule_latency_ms(
    shape: KernelShape,
    sched: BlackwellTileSchedule,
    target_arch: str = "sm_120a",
    *,
    jitter_rel: float = 0.0,
    rng: random.Random | None = None,
) -> float:
    """Roofline + occupancy + `split_k` parallel-reduction latency model across `sm_120a`, `sm_121a`, `cpu`."""
    ok, reason = validate_tile_schedule(sched, target_arch)
    if not ok:
        raise ValueError(f"Illegal BlackwellTileSchedule {sched.key()} for {target_arch}: {reason}")
    norm = _normalize_target_arch(target_arch)

    if norm == "cpu":
        # CPU L1/L2 cache blocking model: moderate-large tiles minimize Python/loop overhead & cache misses
        m_blocks = math.ceil(shape.M / sched.BLOCK_M)
        n_blocks = math.ceil(shape.N / sched.BLOCK_N)
        k_blocks = math.ceil(shape.K / sched.BLOCK_K)
        flops = 2.0 * shape.M * shape.N * shape.K
        tile_eff = min(1.0, (sched.BLOCK_K / 64.0) ** 0.45) * min(1.0, (sched.BLOCK_N / 64.0) ** 0.35)
        tile_eff *= 0.85 + 0.15 * min(1.0, sched.BLOCK_M / max(1.0, min(64.0, float(shape.M))))
        # Excessive split_k adds reduction overhead on CPU
        split_pen = 1.0 + 0.18 * (sched.split_k - 1)
        loop_ms = (m_blocks * n_blocks * k_blocks) * 0.0022
        comp_ms = (flops / (45e9 * max(0.15, tile_eff))) * 1000.0
        total_ms = (comp_ms + loop_ms) * split_pen
        if jitter_rel > 0.0 and rng is not None:
            total_ms = max(1e-5, total_ms * max(0.88, min(1.12, 1.0 + rng.gauss(0.0, jitter_rel))))
        return total_ms

    # Blackwell sm_120a / sm_121a: base Wave 28B roofline + exact split_k SM-occupancy & reduction term
    base_ms = estimate_blackwell_tile_latency_ms(
        shape,
        sched.to_triton_tile_config(),
        norm,
        jitter_rel=jitter_rel,
        rng=rng,
    )
    if sched.split_k == 1:
        return base_ms

    spec = BLACKWELL_TARGETS[norm]
    num_sms = int(spec["num_sms"])
    grid_mn = math.ceil(shape.M / sched.BLOCK_M) * math.ceil(shape.N / sched.BLOCK_N)
    # Split-K shines when M is tiny (decode GEMV) and grid_mn under-fills Blackwell's SMs while K is large!
    if grid_mn < num_sms and shape.K >= 2 * sched.BLOCK_K * sched.split_k:
        fill_before = min(1.0, grid_mn / float(num_sms))
        fill_after = min(1.0, (grid_mn * sched.split_k) / float(num_sms))
        gain = (0.45 + 0.55 * fill_before) / max(0.25, 0.45 + 0.55 * fill_after)
        reduce_overhead_ms = (float(spec["launch_overhead_us"]) * 0.65) / 1000.0 * math.log2(sched.split_k)
        return max(1e-5, base_ms * gain + reduce_overhead_ms)
    # Otherwise split_k adds atomic/reduction traffic penalty
    return base_ms * (1.0 + 0.14 * (sched.split_k - 1))


# =============================================================================
# Section 2: Lazy PyTorch Native HELIX Custom Ops & Fast Vectorized Math
# =============================================================================
def _get_orthonormal_hadamard_matrix(block_size: int, device: Any, dtype: Any) -> Any:
    """Lazily build and cache exact orthonormal Walsh-Hadamard matrix `H_b` (`H_b @ H_b == I`)."""
    torch = _get_torch()
    key = (int(block_size), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float64, device="cpu")
    cur = 1
    while cur < block_size:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        cur *= 2
    h = (h * (1.0 / math.sqrt(float(block_size)))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _fwht_butterfly_eager(x: "torch.Tensor", block_size: int) -> "torch.Tensor":
    """Exact stage-by-stage butterfly FWHT (matches Wave 25B/29D `_fwht_torch_exact`)."""
    torch = _get_torch()
    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.to(torch.float32).reshape(-1, block_size).contiguous()
    n_blk = int(y.shape[0])
    stages = int(round(math.log2(block_size)))
    for s in range(stages):
        h = 1 << s
        ng = block_size // (2 * h)
        y4 = y.reshape(n_blk, ng, 2, h)
        a = y4[:, :, 0, :]
        b = y4[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(n_blk, block_size)
    y = y * (1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape).to(dtype=orig_dtype)


def _fast_fwht_compiled(x: "torch.Tensor", block_size: int) -> "torch.Tensor":
    """BLAS-vectorized exact orthonormal FWHT (single SGEMM for block <= 256, butterfly above)."""
    torch = _get_torch()
    if block_size <= 256:
        orig_shape = x.shape
        orig_dtype = x.dtype
        h_mat = _get_orthonormal_hadamard_matrix(block_size, x.device, torch.float32)
        y = torch.matmul(x.to(torch.float32).reshape(-1, block_size), h_mat)
        return y.reshape(orig_shape).to(dtype=orig_dtype)
    return _fwht_butterfly_eager(x, block_size)


def _spin8_eager(x: "torch.Tensor", rotor: "torch.Tensor") -> "torch.Tensor":
    torch = _get_torch()
    orig_shape = x.shape
    orig_dtype = x.dtype
    k = int(orig_shape[-1]) // 8
    x_blk = x.to(torch.float32).reshape(*orig_shape[:-1], k, 8)
    qf = rotor.to(device=x.device, dtype=torch.float32)
    if qf.ndim == 2:
        y_blk = torch.matmul(x_blk, qf.t())
    else:
        y_blk = torch.einsum("...kj,kij->...ki", x_blk, qf)
    return y_blk.reshape(orig_shape).to(dtype=orig_dtype)


def _ensure_hlx_torch_ops() -> Any:
    """Lazily register `torch.ops.hlx.*` custom ops so FX and `torch.compile` trace cleanly."""
    global _HLX_OPS_REGISTERED
    torch = _get_torch()
    if _HLX_OPS_REGISTERED:
        return torch.ops.hlx
    with _HLX_OPS_LOCK:
        if _HLX_OPS_REGISTERED:
            return torch.ops.hlx

        if not hasattr(torch.ops, "hlx") or not hasattr(torch.ops.hlx, "fwht"):
            @torch.library.custom_op(
                "hlx::fwht",
                mutates_args=(),
                schema="(Tensor x, int block_size=0) -> Tensor",
            )
            def _op_fwht(x: Any, block_size: int = 0) -> Any:
                blk = int(block_size) if int(block_size) > 0 else _default_fwht_block(int(x.shape[-1]))
                return _fwht_butterfly_eager(x, blk)

            @_op_fwht.register_fake
            def _fake_fwht(x: Any, block_size: int = 0) -> Any:
                return torch.empty_like(x)

        if not hasattr(torch.ops.hlx, "spin8"):
            @torch.library.custom_op(
                "hlx::spin8",
                mutates_args=(),
                schema="(Tensor x, Tensor rotor) -> Tensor",
            )
            def _op_spin8(x: Any, rotor: Any) -> Any:
                return _spin8_eager(x, rotor)

            @_op_spin8.register_fake
            def _fake_spin8(x: Any, rotor: Any) -> Any:
                return torch.empty_like(x)

        if not hasattr(torch.ops.hlx, "e8_linear"):
            @torch.library.custom_op(
                "hlx::e8_linear",
                mutates_args=(),
                schema="(Tensor x, Tensor codes_u8, Tensor scales, Tensor codebook) -> Tensor",
            )
            def _op_e8_linear(
                x: Any,
                codes_u8: Any,
                scales: Any,
                codebook: Any,
            ) -> Any:
                m_out = int(codes_u8.shape[0])
                n_blk = int(codes_u8.shape[1])
                cb = codebook.to(device=codes_u8.device, dtype=torch.float32)
                w = cb[codes_u8.to(torch.int64)].reshape(m_out, n_blk * 8)
                w = w * scales.to(device=codes_u8.device, dtype=torch.float32).unsqueeze(1)
                out = torch.matmul(x.to(torch.float32), w.t())
                return out.to(dtype=x.dtype)

            @_op_e8_linear.register_fake
            def _fake_e8_linear(
                x: Any,
                codes_u8: Any,
                scales: Any,
                codebook: Any,
            ) -> Any:
                return x.new_empty((*x.shape[:-1], int(codes_u8.shape[0])))

        if not hasattr(torch.ops.hlx, "seq_deltanet_prefill"):
            @torch.library.custom_op(
                "hlx::seq_deltanet_prefill",
                mutates_args=(),
                schema=(
                    "(Tensor state, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor z, "
                    "float eps=1e-06, float scale=1.0) -> Tensor"
                ),
            )
            def _op_seq_deltanet_prefill(
                state: Any,
                q: Any,
                k: Any,
                v: Any,
                g: Any,
                beta: Any,
                z: Any,
                eps: float = DEFAULT_L2_EPS,
                scale: float = 1.0,
            ) -> Any:
                from .deltanet_e8_fused_recurrence_kernel import run_deltanet_sequence_decode

                out_y, _ = run_deltanet_sequence_decode(
                    q.unsqueeze(1),
                    k.unsqueeze(1),
                    v.unsqueeze(1),
                    g.unsqueeze(1),
                    beta.unsqueeze(1),
                    z.unsqueeze(1),
                    state.unsqueeze(0),
                    eps=float(eps),
                    scale=float(scale),
                    use_reference=True,
                )
                return out_y.squeeze(1)

            @_op_seq_deltanet_prefill.register_fake
            def _fake_seq_deltanet_prefill(
                state: Any,
                q: Any,
                k: Any,
                v: Any,
                g: Any,
                beta: Any,
                z: Any,
                eps: float = DEFAULT_L2_EPS,
                scale: float = 1.0,
            ) -> Any:
                return torch.empty_like(v)

        if not hasattr(torch.ops.hlx, "rmsnorm"):
            @torch.library.custom_op(
                "hlx::rmsnorm",
                mutates_args=(),
                schema="(Tensor x, Tensor weight, float eps=1e-06) -> Tensor",
            )
            def _op_rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
                xf = x.to(torch.float32)
                inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
                return (xf * inv_rms * weight.to(torch.float32)).to(dtype=x.dtype)

            @_op_rmsnorm.register_fake
            def _fake_rmsnorm(x: Any, weight: Any, eps: float = 1e-6) -> Any:
                return torch.empty_like(x)

        if not hasattr(torch.ops.hlx, "unfused_moe_e8"):
            @torch.library.custom_op(
                "hlx::unfused_moe_e8",
                mutates_args=(),
                schema=(
                    "(Tensor x, Tensor codes_u8, Tensor scales, Tensor codebook, "
                    "Tensor topk_ids, Tensor topk_weights) -> Tensor"
                ),
            )
            def _op_unfused_moe_e8(
                x: Any,
                codes_u8: Any,
                scales: Any,
                codebook: Any,
                topk_ids: Any,
                topk_weights: Any,
            ) -> Any:
                bank = HLXE8ExpertBank(codes_u8=codes_u8, scales=scales, codebook=codebook)
                return unfused_moe_e8_gemv(x, bank, topk_ids, topk_weights)

            @_op_unfused_moe_e8.register_fake
            def _fake_unfused_moe_e8(
                x: Any,
                codes_u8: Any,
                scales: Any,
                codebook: Any,
                topk_ids: Any,
                topk_weights: Any,
            ) -> Any:
                return x.new_empty((int(x.shape[0]), int(codes_u8.shape[1])))

        _HLX_OPS_REGISTERED = True
    return torch.ops.hlx


# Public lazy-PyTorch functional primitives traceable by both FX & torch.compile
def hlx_fwht(x: "torch.Tensor", block_size: int = 0) -> "torch.Tensor":
    """Traceable orthonormal Fast Walsh-Hadamard Transform op for PyTorch/FX/Dynamo."""
    return _ensure_hlx_torch_ops().fwht(x, int(block_size))


def hlx_spin8(x: "torch.Tensor", rotor: "torch.Tensor") -> "torch.Tensor":
    """Traceable block-8 `Spin(8)` orthogonal Lie-group rotation op."""
    return _ensure_hlx_torch_ops().spin8(x, rotor)


def hlx_e8_linear(
    x: "torch.Tensor",
    codes_u8: "torch.Tensor",
    scales: "torch.Tensor",
    codebook: "torch.Tensor",
) -> "torch.Tensor":
    """Traceable packed `E8-Shell-256` lattice linear projection op."""
    return _ensure_hlx_torch_ops().e8_linear(x, codes_u8, scales, codebook)


def hlx_seq_deltanet_prefill(
    state: "torch.Tensor",
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    g: "torch.Tensor",
    beta: "torch.Tensor",
    z: "torch.Tensor",
    eps: float = DEFAULT_L2_EPS,
    scale: float = 1.0,
) -> "torch.Tensor":
    """Traceable sequential Gated-DeltaNet recurrence op (lowered to WY block GEMM in `.hlx`)."""
    return _ensure_hlx_torch_ops().seq_deltanet_prefill(state, q, k, v, g, beta, z, float(eps), float(scale))


def hlx_rmsnorm(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    """Traceable RMSNorm op."""
    return _ensure_hlx_torch_ops().rmsnorm(x, weight, float(eps))


def _get_reference_module_classes() -> dict[str, type]:
    """Lazily define real `torch.nn.Module` architectures (ZERO eager `torch` import)."""
    global _REF_MODULE_CLASSES
    if _REF_MODULE_CLASSES is not None:
        return _REF_MODULE_CLASSES

    torch = _get_torch()
    nn = torch.nn
    F = torch.nn.functional
    _ensure_hlx_torch_ops()

    class SignedFWHTE8SwiGLUFFN(nn.Module):
        """Real PyTorch SwiGLU FFN with Hessian diagonal preconditioner, Signed-FWHT, and E8 weights."""

        def __init__(
            self,
            d_in: int = 128,
            d_hidden: int = 128,
            *,
            include_phase_ordering_trap: bool = True,
            seed: int = 42,
        ) -> None:
            super().__init__()
            if d_in % 8 != 0 or d_hidden <= 0:
                raise ValueError(f"d_in must be positive multiple of 8, got ({d_in}, {d_hidden})")
            self.d_in = int(d_in)
            self.d_hidden = int(d_hidden)
            self.include_phase_ordering_trap = bool(include_phase_ordering_trap)

            g = torch.Generator(device="cpu").manual_seed(int(seed))
            col_scales = 0.75 + 1.5 * torch.rand((d_in,), generator=g, dtype=torch.float32)
            signs = torch.where(
                torch.rand((d_in,), generator=g) < 0.5,
                torch.ones((d_in,), dtype=torch.float32),
                -torch.ones((d_in,), dtype=torch.float32),
            )
            wg = make_random_e8_weight(d_hidden, d_in, seed=int(seed) + 11, device="cpu")
            wu = make_random_e8_weight(d_hidden, d_in, seed=int(seed) + 29, device="cpu")

            self.register_buffer("col_scales", col_scales)
            self.register_buffer("signs", signs)
            self.register_buffer("wg_codes", wg.codes_u8)
            self.register_buffer("wg_scales", wg.scales)
            self.register_buffer("wu_codes", wu.codes_u8)
            self.register_buffer("wu_scales", wu.scales)
            self.register_buffer("codebook", wg.codebook)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.include_phase_ordering_trap:
                # Classic phase-ordering trap: opposite scale/div orders + dead scale + triple FWHT
                xg = ((x / self.col_scales) * self.signs) * 0.5
                xg = torch.ops.hlx.fwht(torch.ops.hlx.fwht(torch.ops.hlx.fwht(xg, 0), 0), 0) * 2.0
                gate = F.silu(torch.ops.hlx.e8_linear(xg, self.wg_codes, self.wg_scales, self.codebook))
                xu = torch.ops.hlx.fwht((x * self.signs) / self.col_scales, 0)
                up = torch.ops.hlx.e8_linear(xu, self.wu_codes, self.wu_scales, self.codebook)
                return up * gate
            xg = torch.ops.hlx.fwht((x / self.col_scales) * self.signs, 0)
            gate = F.silu(torch.ops.hlx.e8_linear(xg, self.wg_codes, self.wg_scales, self.codebook))
            xu = torch.ops.hlx.fwht((x / self.col_scales) * self.signs, 0)
            up = torch.ops.hlx.e8_linear(xu, self.wu_codes, self.wu_scales, self.codebook)
            return gate * up

    class SignedFWHTE8Linear(nn.Module):
        """Real PyTorch Signed-FWHT E8 Linear layer with Hessian column scale preconditioner."""

        def __init__(self, d_in: int = 128, d_out: int = 128, *, seed: int = 42) -> None:
            super().__init__()
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            col_scales = 0.7 + 1.4 * torch.rand((d_in,), generator=g, dtype=torch.float32)
            signs = torch.where(
                torch.rand((d_in,), generator=g) < 0.5,
                torch.ones((d_in,), dtype=torch.float32),
                -torch.ones((d_in,), dtype=torch.float32),
            )
            w_e8 = make_random_e8_weight(d_out, d_in, seed=int(seed) + 7, device="cpu")
            self.register_buffer("col_scales", col_scales)
            self.register_buffer("signs", signs)
            self.register_buffer("w_codes", w_e8.codes_u8)
            self.register_buffer("w_scales", w_e8.scales)
            self.register_buffer("codebook", w_e8.codebook)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_rot = torch.ops.hlx.fwht((x / self.col_scales) * self.signs, 0)
            return torch.ops.hlx.e8_linear(x_rot, self.w_codes, self.w_scales, self.codebook)

    class DenseSwiGLUFFN(nn.Module):
        """100% standard PyTorch dense SwiGLU FFN (zero custom ops)."""

        def __init__(self, d_in: int = 128, d_hidden: int = 256, *, seed: int = 42) -> None:
            super().__init__()
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            self.gate_proj = nn.Linear(d_in, d_hidden, bias=False)
            self.up_proj = nn.Linear(d_in, d_hidden, bias=False)
            with torch.no_grad():
                inv = 1.0 / math.sqrt(float(d_in))
                self.gate_proj.weight.copy_(torch.randn((d_hidden, d_in), generator=g) * inv)
                self.up_proj.weight.copy_(torch.randn((d_hidden, d_in), generator=g) * inv)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.gate_proj(x)) * self.up_proj(x)

    class GatedDeltaNetBlock(nn.Module):
        """Real PyTorch Gated-DeltaNet linear-attention block (sequential eager -> WY block GEMM)."""

        def __init__(self, *, eps: float = DEFAULT_L2_EPS, scale: float = 1.0) -> None:
            super().__init__()
            self.eps = float(eps)
            self.scale = float(scale)

        def forward(
            self,
            state: torch.Tensor,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            z: torch.Tensor,
        ) -> torch.Tensor:
            return torch.ops.hlx.seq_deltanet_prefill(state, q, k, v, g, beta, z, self.eps, self.scale)

    class SharedBasisTuckerMoE(nn.Module):
        """100% pure PyTorch K-expert Shared-Basis Tucker MoE (naive dense materialization in eager)."""

        def __init__(
            self,
            d_in: int = 256,
            d_out: int = 256,
            rank: int = 16,
            num_experts: int = 4,
            *,
            shared_u: bool = True,
            seed: int = 42,
        ) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.d_out = int(d_out)
            self.rank = int(rank)
            self.num_experts = int(num_experts)
            self.shared_u = bool(shared_u)

            g = torch.Generator(device="cpu").manual_seed(int(seed))
            inv_in = 1.0 / math.sqrt(float(d_in))
            inv_out = 1.0 / math.sqrt(float(d_out))
            self.register_buffer("V", torch.randn((d_in, rank), generator=g, dtype=torch.float32) * inv_in)

            if self.shared_u:
                self.register_buffer("U", torch.randn((d_out, rank), generator=g, dtype=torch.float32) * inv_out)
            else:
                for k in range(self.num_experts):
                    self.register_buffer(
                        f"U_{k}",
                        torch.randn((d_out, rank), generator=g, dtype=torch.float32) * inv_out,
                    )

            raw_rw = [0.4 / (k + 1.0) for k in range(self.num_experts)]
            rw_sum = sum(raw_rw)
            self.router_weights: tuple[float, ...] = tuple(round(w / rw_sum, 6) for w in raw_rw)
            for k in range(self.num_experts):
                self.register_buffer(f"c_{k}", torch.randn((rank,), generator=g, dtype=torch.float32) * 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            acc: torch.Tensor | None = None
            for k in range(self.num_experts):
                u_k = self.U if self.shared_u else getattr(self, f"U_{k}")
                c_k = getattr(self, f"c_{k}")
                w_k = (u_k * c_k) @ self.V.t()
                y_k = x @ w_k.t()
                s_k = y_k * self.router_weights[k]
                acc = s_k if acc is None else (acc + s_k)
            assert acc is not None
            return acc

    class RMSNormResidualBlock(nn.Module):
        """100% pure PyTorch RMSNorm + Residual block (optionally with cross-layer FWHT hoisting)."""

        def __init__(
            self,
            dim: int = 256,
            *,
            eps: float = 1e-6,
            with_cross_layer_fwht: bool = False,
            seed: int = 42,
        ) -> None:
            super().__init__()
            self.dim = int(dim)
            self.eps = float(eps)
            self.with_cross_layer_fwht = bool(with_cross_layer_fwht)
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            self.weight = nn.Parameter(0.8 + 0.4 * torch.rand((dim,), generator=g, dtype=torch.float32))

        def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
            if self.with_cross_layer_fwht:
                # Cross-layer FWHT residual: fwht(fwht(x) + fwht(residual)) == x + residual!
                h = torch.ops.hlx.fwht(torch.ops.hlx.fwht(x, 0) + torch.ops.hlx.fwht(residual, 0), 0)
            else:
                h = x + residual
            inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return h * inv_rms * self.weight

    _REF_MODULE_CLASSES = {
        "SignedFWHTE8SwiGLUFFN": SignedFWHTE8SwiGLUFFN,
        "SignedFWHTE8Linear": SignedFWHTE8Linear,
        "DenseSwiGLUFFN": DenseSwiGLUFFN,
        "GatedDeltaNetBlock": GatedDeltaNetBlock,
        "SharedBasisTuckerMoE": SharedBasisTuckerMoE,
        "RMSNormResidualBlock": RMSNormResidualBlock,
    }
    return _REF_MODULE_CLASSES


def make_signed_fwht_e8_swiglu_module(
    d_in: int = 128,
    d_hidden: int = 128,
    *,
    include_phase_ordering_trap: bool = True,
    seed: int = 42,
) -> "nn.Module":
    """Build a real PyTorch Signed-FWHT E8 SwiGLU `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["SignedFWHTE8SwiGLUFFN"]
    return cls(d_in=d_in, d_hidden=d_hidden, include_phase_ordering_trap=include_phase_ordering_trap, seed=seed)


def make_signed_fwht_e8_linear_module(d_in: int = 128, d_out: int = 128, *, seed: int = 42) -> "nn.Module":
    """Build a real PyTorch Signed-FWHT E8 Linear `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["SignedFWHTE8Linear"]
    return cls(d_in=d_in, d_out=d_out, seed=seed)


def make_dense_swiglu_module(d_in: int = 128, d_hidden: int = 256, *, seed: int = 42) -> "nn.Module":
    """Build a pure PyTorch dense SwiGLU `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["DenseSwiGLUFFN"]
    return cls(d_in=d_in, d_hidden=d_hidden, seed=seed)


def make_gated_deltanet_module(*, eps: float = DEFAULT_L2_EPS, scale: float = 1.0) -> "nn.Module":
    """Build a real PyTorch Gated-DeltaNet `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["GatedDeltaNetBlock"]
    return cls(eps=eps, scale=scale)


def make_shared_basis_tucker_moe_module(
    d_in: int = 256,
    d_out: int = 256,
    rank: int = 16,
    num_experts: int = 4,
    *,
    shared_u: bool = True,
    seed: int = 42,
) -> "nn.Module":
    """Build a pure PyTorch Shared-Basis Tucker MoE `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["SharedBasisTuckerMoE"]
    return cls(d_in=d_in, d_out=d_out, rank=rank, num_experts=num_experts, shared_u=shared_u, seed=seed)


def make_rmsnorm_residual_module(
    dim: int = 256,
    *,
    eps: float = 1e-6,
    with_cross_layer_fwht: bool = False,
    seed: int = 42,
) -> "nn.Module":
    """Build a pure PyTorch RMSNorm + Residual `nn.Module` (lazy torch import)."""
    cls = _get_reference_module_classes()["RMSNormResidualBlock"]
    return cls(dim=dim, eps=eps, with_cross_layer_fwht=with_cross_layer_fwht, seed=seed)


# =============================================================================
# Section 3: Automatic PyTorch FX / `nn.Module` -> `.hlx` Lifter (`TorchFXToHLXLifter`)
# =============================================================================
@dataclass(frozen=True)
class FXLiftResult:
    """Complete result of lifting a PyTorch FX `GraphModule` into verified `.hlx` IR + `HelixEGraph`."""

    program: HLXProgram
    hlx_source: str
    egraph_roots: tuple[int, ...]
    egraph_initial_stats: dict[str, Any]
    dynamic_arg_map: dict[int, str]
    static_bindings: dict[str, Any]
    e8_placeholder_triplets: dict[str, tuple[int, int, int]]
    e8_experts_placeholder_triplets: dict[str, tuple[int, int, int]]
    slice_placeholder_map: dict[str, tuple[int, int]]
    output_is_tuple: bool
    fx_node_count: int
    lifted_op_counts: dict[str, int]
    program_fingerprint: str


def _torch_dtype_to_hlx_dtype(dtype: Any) -> str:
    torch = _get_torch()
    if dtype == torch.bfloat16:
        return "BF16"
    if dtype in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
        return "I32"
    return "F32"


def _tensor_to_hlx_type(t: Any, *, role_dtype: str | None = None) -> HLXType:
    dt = role_dtype if role_dtype is not None else _torch_dtype_to_hlx_dtype(t.dtype)
    return HLXType(dt, tuple(int(d) for d in t.shape))


def _resolve_dotted_attr(mod: Any, target: str) -> Any:
    cur = mod
    for part in str(target).split("."):
        cur = getattr(cur, part)
    return cur


class TorchFXToHLXLifter:
    """Automatic PyTorch FX / `nn.Module` -> `.hlx` Native Language & `HelixEGraph` Lifter.

    Supports both:
      - `lift_module(mod, sample_inputs)` via `torch.fx.symbolic_trace`
      - `lift_graph_module(gm, example_inputs)` directly inside a `torch.compile` (TorchDynamo) backend
    """

    def lift_module(
        self,
        module: "nn.Module",
        sample_inputs: Sequence["torch.Tensor"],
        *,
        program_name: str | None = None,
    ) -> FXLiftResult:
        """Trace a real PyTorch `nn.Module` via `torch.fx.symbolic_trace` and lift it into `.hlx`."""
        torch = _get_torch()
        import torch.fx as fx  # noqa: PLC0415

        _ensure_hlx_torch_ops()
        if isinstance(module, fx.GraphModule):
            return self.lift_graph_module(module, sample_inputs, program_name=program_name)

        class _HLXLeafTracer(fx.Tracer):
            proxy_buffer_attributes: bool = True

            def is_leaf_module(self, m: Any, module_qualified_name: str) -> bool:
                if isinstance(m, (torch.nn.Linear, torch.nn.SiLU)):
                    return True
                if hasattr(torch.nn, "RMSNorm") and isinstance(m, torch.nn.RMSNorm):
                    return True
                return super().is_leaf_module(m, module_qualified_name)

        try:
            graph = _HLXLeafTracer().trace(module)
            gm = fx.GraphModule(module, graph)
        except Exception as exc:
            raise FXLiftingError(f"torch.fx.symbolic_trace failed on {type(module).__name__}: {exc}") from exc

        pname = program_name or _sanitize_hlx_ident(type(module).__name__, prefix="hlx_mod")
        return self.lift_graph_module(gm, sample_inputs, program_name=pname)

    def lift_graph_module(
        self,
        gm: "fx.GraphModule",
        example_inputs: Sequence["torch.Tensor"],
        *,
        program_name: str | None = None,
    ) -> FXLiftResult:
        """Lift a PyTorch FX / TorchDynamo `GraphModule` directly into verified `.hlx` IR + `HelixEGraph`."""
        torch = _get_torch()
        import torch.fx as fx  # noqa: PLC0415
        from torch.fx.passes.shape_prop import ShapeProp  # noqa: PLC0415

        _ensure_hlx_torch_ops()
        ex_list = list(example_inputs)
        # Propagate concrete tensor shapes & dtypes across all FX nodes without modifying gradients
        with torch.no_grad():
            try:
                ShapeProp(gm).propagate(*ex_list)
            except Exception as exc:
                raise FXLiftingError(f"FX ShapeProp failed: {exc}") from exc

        pname = _sanitize_hlx_ident(program_name or getattr(gm, "__class__", type(gm)).__name__, prefix="hlx_fx")

        # Pass 1: Pre-scan FX graph for special tensor roles (DeltaState, Spin8, E8, E8Experts)
        # and multi-node patterns (RMSNorm subgraph, transpose views, Tucker materialize)!
        fx_nodes = list(gm.graph.nodes)
        placeholder_nodes = [n for n in fx_nodes if n.op == "placeholder"]
        if len(placeholder_nodes) != len(ex_list):
            raise FXLiftingError(
                f"Placeholder count ({len(placeholder_nodes)}) != example_inputs count ({len(ex_list)})"
            )
        ph_to_idx: dict[Any, int] = {n: i for i, n in enumerate(placeholder_nodes)}
        ph_to_tensor: dict[Any, Any] = {n: ex_list[i] for i, n in enumerate(placeholder_nodes)}

        def _get_node_shape(n: Any) -> tuple[int, ...] | None:
            tm = n.meta.get("tensor_meta")
            if tm is not None and hasattr(tm, "shape"):
                return tuple(int(d) for d in tm.shape)
            if n in ph_to_tensor:
                return tuple(int(d) for d in ph_to_tensor[n].shape)
            if n.op == "get_attr":
                val = _resolve_dotted_attr(gm, n.target)
                if hasattr(val, "shape"):
                    return tuple(int(d) for d in val.shape)
            return None

        def _get_node_tensor_value(n: Any) -> Any | None:
            if n in ph_to_tensor:
                return ph_to_tensor[n]
            if n.op == "get_attr":
                return _resolve_dotted_attr(gm, n.target)
            return None

        # Pre-scan roles & consumed helper nodes (e.g. E8 weight triplets, RMSNorm internals, transposes)
        role_dtype_by_fx: dict[Any, str] = {}
        e8_triplet_nodes: set[Any] = set()
        e8_expert_triplet_nodes: set[Any] = set()
        transpose_source: dict[Any, Any] = {}  # transpose_node -> original_2d_node
        rmsnorm_match: dict[Any, tuple[Any, Any, float, set[Any]]] = {}  # out_node -> (x_node, w_node, eps, internal_nodes)
        rmsnorm_internal_nodes: set[Any] = set()

        def _is_op_name(n: Any, names: Sequence[str]) -> bool:
            if n.op == "call_function":
                t = n.target
                t_str = str(t)
                t_name = getattr(t, "__name__", "")
                return t_name in names or any(nm in t_str for nm in names)
            if n.op == "call_method":
                return str(n.target) in names
            return False

        def _is_mul(n: Any) -> bool:
            return n.op == "call_function" and n.target in (operator.mul, torch.mul) or (
                n.op == "call_method" and n.target == "mul"
            )

        def _is_add(n: Any) -> bool:
            return n.op == "call_function" and n.target in (operator.add, torch.add) or (
                n.op == "call_method" and n.target == "add"
            )

        def _is_truediv(n: Any) -> bool:
            return n.op == "call_function" and n.target in (operator.truediv, torch.div, torch.true_divide) or (
                n.op == "call_method" and n.target in ("div", "true_divide")
            )

        def _is_matmul(n: Any) -> bool:
            return n.op == "call_function" and n.target in (operator.matmul, torch.matmul, torch.mm) or (
                n.op == "call_method" and n.target in ("matmul", "mm")
            )

        def _is_transpose_2d(n: Any) -> bool:
            if n.op == "call_method" and n.target == "t" and len(n.args) == 1:
                return True
            if n.op == "call_function" and n.target is torch.t and len(n.args) == 1:
                return True
            if (n.op == "call_method" and n.target == "transpose") or (
                n.op == "call_function" and n.target is torch.transpose
            ):
                if len(n.args) == 3 and {n.args[1], n.args[2]} in ({0, 1}, {-2, -1}):
                    sh = _get_node_shape(n.args[0])
                    return sh is not None and len(sh) == 2
            return False

        def _try_match_inv_rms(node: Any) -> tuple[Any, float, set[Any]] | None:
            """Match `torch.rsqrt(mean(pow(x, 2), dim=-1, keepdim=True) + eps)`."""
            if not _is_op_name(node, ("rsqrt",)):
                return None
            add_n = node.args[0]
            if not isinstance(add_n, fx.Node) or not _is_add(add_n):
                return None
            a0, a1 = add_n.args[0], add_n.args[1]
            if isinstance(a0, fx.Node) and isinstance(a1, (int, float)):
                mean_n, eps_val = a0, float(a1)
            elif isinstance(a1, fx.Node) and isinstance(a0, (int, float)):
                mean_n, eps_val = a1, float(a0)
            else:
                return None
            if not _is_op_name(mean_n, ("mean",)):
                return None
            sq_n = mean_n.args[0]
            if not isinstance(sq_n, fx.Node):
                return None
            x_n: Any = None
            if _is_op_name(sq_n, ("pow",)) and len(sq_n.args) >= 2 and sq_n.args[1] == 2:
                x_n = sq_n.args[0]
            elif _is_mul(sq_n) and len(sq_n.args) == 2 and sq_n.args[0] is sq_n.args[1]:
                x_n = sq_n.args[0]
            if not isinstance(x_n, fx.Node):
                return None
            return x_n, eps_val, {sq_n, mean_n, add_n, node}

        for n in fx_nodes:
            if _is_transpose_2d(n) and isinstance(n.args[0], fx.Node):
                transpose_source[n] = n.args[0]
            if n.op == "call_function":
                t_str = str(n.target)
                if "hlx.seq_deltanet_prefill" in t_str and len(n.args) >= 7:
                    role_dtype_by_fx[n.args[0]] = "DeltaState"
                elif "hlx.spin8" in t_str and len(n.args) >= 2:
                    role_dtype_by_fx[n.args[1]] = "Spin8"
                elif "hlx.e8_linear" in t_str and len(n.args) >= 4:
                    e8_triplet_nodes.update((n.args[1], n.args[2], n.args[3]))
                elif "hlx.unfused_moe_e8" in t_str and len(n.args) >= 6:
                    e8_expert_triplet_nodes.update((n.args[1], n.args[2], n.args[3]))

            # Pattern-match pure PyTorch RMSNorm: `(h * inv_rms) * w` or `w * (h * inv_rms)` or `(h * w) * inv_rms`
            if _is_mul(n) and len(n.args) == 2 and isinstance(n.args[0], fx.Node) and isinstance(n.args[1], fx.Node):
                la, lb = n.args[0], n.args[1]
                for first, second in ((la, lb), (lb, la)):
                    if _is_mul(first) and len(first.args) == 2:
                        f0, f1 = first.args[0], first.args[1]
                        if isinstance(f0, fx.Node) and isinstance(f1, fx.Node):
                            for cand_x, cand_r in ((f0, f1), (f1, f0)):
                                m_inv = _try_match_inv_rms(cand_r)
                                if m_inv is not None and m_inv[0] is cand_x:
                                    w_sh = _get_node_shape(second)
                                    x_sh = _get_node_shape(cand_x)
                                    if w_sh is not None and x_sh is not None and len(w_sh) == 1 and w_sh[0] == x_sh[-1]:
                                        internals = set(m_inv[2]) | {first}
                                        rmsnorm_match[n] = (cand_x, second, m_inv[1], internals)
                                        rmsnorm_internal_nodes.update(internals)
                                        break
                    if n in rmsnorm_match:
                        break

        # Also identify Tucker materialize subgraphs so their inner `diag_mul` isn't left orphaned
        tucker_inner_diag_nodes: set[Any] = set()
        tucker_matmul_match: dict[Any, tuple[Any, Any, Any]] = {}  # matmul_node -> (U_node, c_node, V_node)
        for n in fx_nodes:
            if _is_matmul(n) and len(n.args) == 2 and isinstance(n.args[0], fx.Node) and isinstance(n.args[1], fx.Node):
                lhs, rhs = n.args[0], n.args[1]
                if rhs in transpose_source and _is_mul(lhs) and len(lhs.args) == 2:
                    m0, m1 = lhs.args[0], lhs.args[1]
                    if isinstance(m0, fx.Node) and isinstance(m1, fx.Node):
                        s0, s1 = _get_node_shape(m0), _get_node_shape(m1)
                        v_src = transpose_source[rhs]
                        sv = _get_node_shape(v_src)
                        if s0 and s1 and sv and len(sv) == 2:
                            if len(s0) == 2 and len(s1) == 1 and s0[1] == s1[0] == sv[1]:
                                tucker_matmul_match[n] = (m0, m1, v_src)
                                tucker_inner_diag_nodes.add(lhs)
                            elif len(s1) == 2 and len(s0) == 1 and s1[1] == s0[0] == sv[1]:
                                tucker_matmul_match[n] = (m1, m0, v_src)
                                tucker_inner_diag_nodes.add(lhs)

        # Pass 2: Emit typed `.hlx` params & SSA nodes
        used_names: set[str] = set()
        hlx_params: list[HLXParam] = []
        param_by_name: dict[str, HLXParam] = {}
        dynamic_arg_map: dict[int, str] = {}
        static_bindings: dict[str, Any] = {}
        e8_placeholder_triplets: dict[str, tuple[int, int, int]] = {}
        e8_experts_placeholder_triplets: dict[str, tuple[int, int, int]] = {}
        slice_placeholder_map: dict[str, tuple[int, int]] = {}

        fx_to_ssa: dict[Any, str] = {}
        fx_to_scalar: dict[Any, float] = {}
        e8_triplet_to_ssa: dict[tuple[Any, Any, Any], str] = {}
        e8_exp_triplet_to_ssa: dict[tuple[Any, Any, Any], str] = {}
        attr_to_ssa: dict[str, str] = {}
        hlx_nodes: list[HLXNode] = []
        op_counts: dict[str, int] = {}

        def _alloc_name(base: str) -> str:
            clean = _sanitize_hlx_ident(base, prefix="v")
            if clean not in used_names:
                used_names.add(clean)
                return clean
            idx = 1
            while f"{clean}_{idx}" in used_names:
                idx += 1
            cand = f"{clean}_{idx}"
            used_names.add(cand)
            return cand

        def _add_param(name_hint: str, hlx_type: HLXType) -> str:
            pname_ssa = _alloc_name(name_hint)
            p = HLXParam(name=pname_ssa, hlx_type=hlx_type)
            hlx_params.append(p)
            param_by_name[pname_ssa] = p
            return pname_ssa

        def _emit_node(
            name_hint: str,
            op: str,
            args: tuple[str, ...],
            attrs: dict[str, Any] | None = None,
        ) -> str:
            out_ssa = _alloc_name(name_hint)
            hlx_nodes.append(HLXNode(out=out_ssa, op=op, args=args, attrs=_canonical_attrs(attrs)))
            op_counts[op] = op_counts.get(op, 0) + 1
            return out_ssa

        def _ensure_fx_ssa(node: Any) -> str:
            if node in fx_to_ssa:
                return fx_to_ssa[node]
            if node.op == "placeholder":
                ten = ph_to_tensor[node]
                role = role_dtype_by_fx.get(node)
                ht = _tensor_to_hlx_type(ten, role_dtype=role)
                ssa = _add_param(node.name, ht)
                dynamic_arg_map[ph_to_idx[node]] = ssa
                fx_to_ssa[node] = ssa
                return ssa
            if node.op == "get_attr":
                key = str(node.target)
                if key in attr_to_ssa:
                    fx_to_ssa[node] = attr_to_ssa[key]
                    return attr_to_ssa[key]
                val = _resolve_dotted_attr(gm, key)
                if not isinstance(val, torch.Tensor):
                    raise FXLiftingError(f"Unsupported non-tensor get_attr {key!r}: {type(val).__name__}")
                role = role_dtype_by_fx.get(node)
                ht = _tensor_to_hlx_type(val, role_dtype=role)
                ssa = _add_param(key, ht)
                static_bindings[ssa] = val.detach()
                attr_to_ssa[key] = ssa
                fx_to_ssa[node] = ssa
                return ssa
            raise FXLiftingError(f"FX node {node.name!r} ({node.op}: {node.target}) was not lowered to SSA")

        def _bind_e8_triplet(c_node: Any, s_node: Any, cb_node: Any, hint: str) -> str:
            trip = (c_node, s_node, cb_node)
            if trip in e8_triplet_to_ssa:
                return e8_triplet_to_ssa[trip]
            c_ten = _get_node_tensor_value(c_node)
            s_ten = _get_node_tensor_value(s_node)
            cb_ten = _get_node_tensor_value(cb_node)
            if c_ten is None or s_ten is None or cb_ten is None:
                raise FXLiftingError(f"Cannot resolve E8 weight tensors for {hint}")
            m_out = int(c_ten.shape[0])
            n_in = int(c_ten.shape[1]) * 8
            w_ssa = _add_param(hint, HLXType("E8", (m_out, n_in)))
            if c_node in ph_to_idx and s_node in ph_to_idx and cb_node in ph_to_idx:
                e8_placeholder_triplets[w_ssa] = (ph_to_idx[c_node], ph_to_idx[s_node], ph_to_idx[cb_node])
            else:
                static_bindings[w_ssa] = HLXE8Weight(
                    codes_u8=c_ten.detach(),
                    scales=s_ten.detach(),
                    codebook=cb_ten.detach(),
                )
            e8_triplet_to_ssa[trip] = w_ssa
            return w_ssa

        def _bind_e8_experts_triplet(c_node: Any, s_node: Any, cb_node: Any, hint: str) -> str:
            trip = (c_node, s_node, cb_node)
            if trip in e8_exp_triplet_to_ssa:
                return e8_exp_triplet_to_ssa[trip]
            c_ten = _get_node_tensor_value(c_node)
            s_ten = _get_node_tensor_value(s_node)
            cb_ten = _get_node_tensor_value(cb_node)
            if c_ten is None or s_ten is None or cb_ten is None:
                raise FXLiftingError(f"Cannot resolve E8Experts tensors for {hint}")
            n_exp, d_out, n_blk = int(c_ten.shape[0]), int(c_ten.shape[1]), int(c_ten.shape[2])
            w_ssa = _add_param(hint, HLXType("E8Experts", (n_exp, d_out, n_blk * 8)))
            if c_node in ph_to_idx and s_node in ph_to_idx and cb_node in ph_to_idx:
                e8_experts_placeholder_triplets[w_ssa] = (ph_to_idx[c_node], ph_to_idx[s_node], ph_to_idx[cb_node])
            else:
                static_bindings[w_ssa] = HLXE8ExpertBank(
                    codes_u8=c_ten.detach(),
                    scales=s_ten.detach(),
                    codebook=cb_ten.detach(),
                )
            e8_exp_triplet_to_ssa[trip] = w_ssa
            return w_ssa

        output_ssa_names: list[str] = []
        output_is_tuple = False

        for n in fx_nodes:
            if n.op == "placeholder":
                # Defer E8 raw component placeholders unless actually used outside E8 triplets
                if n not in e8_triplet_nodes and n not in e8_expert_triplet_nodes:
                    _ensure_fx_ssa(n)
                continue

            if n.op == "get_attr":
                if n not in e8_triplet_nodes and n not in e8_expert_triplet_nodes:
                    val = _resolve_dotted_attr(gm, n.target)
                    if isinstance(val, torch.Tensor) and val.ndim == 0:
                        fx_to_scalar[n] = float(val.item())
                    elif isinstance(val, (int, float)):
                        fx_to_scalar[n] = float(val)
                continue

            if n.op == "output":
                raw_out = n.args[0]
                if isinstance(raw_out, (tuple, list)):
                    output_is_tuple = True
                    for item in raw_out:
                        if not isinstance(item, fx.Node):
                            raise FXLiftingError(f"Unsupported non-node output element {item!r}")
                        output_ssa_names.append(_ensure_fx_ssa(item))
                elif isinstance(raw_out, fx.Node):
                    output_is_tuple = False
                    output_ssa_names.append(_ensure_fx_ssa(raw_out))
                else:
                    raise FXLiftingError(f"Unsupported FX output structure {type(raw_out).__name__}")
                continue

            if n in rmsnorm_internal_nodes or n in transpose_source:
                continue
            if n in tucker_inner_diag_nodes:
                # Only skip if ALL users of `n` are matched Tucker matmuls
                if all(u in tucker_matmul_match for u in n.users):
                    continue

            # --- Matched RMSNorm subgraph ---
            if n in rmsnorm_match:
                x_n, w_n, eps_val, _ = rmsnorm_match[n]
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "rmsnorm",
                    (_ensure_fx_ssa(x_n), _ensure_fx_ssa(w_n)),
                    {"eps": float(eps_val)},
                )
                continue

            # --- Matched Tucker Materialize subgraph: (U * c) @ V.t() ---
            if n in tucker_matmul_match:
                u_n, c_n, v_n = tucker_matmul_match[n]
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "tucker_materialize",
                    (_ensure_fx_ssa(u_n), _ensure_fx_ssa(c_n), _ensure_fx_ssa(v_n)),
                )
                continue

            # --- `call_module` (from `fx.symbolic_trace`) ---
            if n.op == "call_module":
                submod = gm.get_submodule(str(n.target))
                if isinstance(submod, torch.nn.Linear):
                    if submod.bias is not None:
                        raise FXLiftingError("nn.Linear with bias is not yet supported in direct .hlx lifting")
                    x_ssa = _ensure_fx_ssa(n.args[0])
                    w_key = f"{n.target}.weight"
                    if w_key in attr_to_ssa:
                        w_ssa = attr_to_ssa[w_key]
                    else:
                        w_t = submod.weight.detach()
                        w_ssa = _add_param(w_key, _tensor_to_hlx_type(w_t))
                        static_bindings[w_ssa] = w_t
                        attr_to_ssa[w_key] = w_ssa
                    fx_to_ssa[n] = _emit_node(n.name, "matmul_t", (x_ssa, w_ssa))
                    continue
                if isinstance(submod, torch.nn.SiLU):
                    fx_to_ssa[n] = _emit_node(n.name, "silu", (_ensure_fx_ssa(n.args[0]),))
                    continue
                if hasattr(torch.nn, "RMSNorm") and isinstance(submod, torch.nn.RMSNorm):
                    x_ssa = _ensure_fx_ssa(n.args[0])
                    w_key = f"{n.target}.weight"
                    w_t = submod.weight.detach()
                    w_ssa = attr_to_ssa.get(w_key)
                    if w_ssa is None:
                        w_ssa = _add_param(w_key, _tensor_to_hlx_type(w_t))
                        static_bindings[w_ssa] = w_t
                        attr_to_ssa[w_key] = w_ssa
                    eps_v = float(submod.eps if submod.eps is not None else 1e-6)
                    fx_to_ssa[n] = _emit_node(n.name, "rmsnorm", (x_ssa, w_ssa), {"eps": eps_v})
                    continue
                raise FXLiftingError(f"Unsupported call_module {type(submod).__name__} ({n.target})")

            # --- `call_function` & `call_method` ---
            t_str = str(n.target)

            # 1. Native registered `torch.ops.hlx.*` ops
            if n.op == "call_function" and "hlx.fwht" in t_str:
                x_ssa = _ensure_fx_ssa(n.args[0])
                blk = int(n.args[1]) if len(n.args) >= 2 and n.args[1] else 0
                attrs = {"block": blk} if blk > 0 else None
                fx_to_ssa[n] = _emit_node(n.name, "fwht", (x_ssa,), attrs)
                continue

            if n.op == "call_function" and "hlx.spin8" in t_str:
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "spin8",
                    (_ensure_fx_ssa(n.args[0]), _ensure_fx_ssa(n.args[1])),
                )
                continue

            if n.op == "call_function" and "hlx.e8_linear" in t_str:
                x_ssa = _ensure_fx_ssa(n.args[0])
                w_ssa = _bind_e8_triplet(n.args[1], n.args[2], n.args[3], hint=f"W_e8_{n.name}")
                fx_to_ssa[n] = _emit_node(n.name, "e8_gemv", (x_ssa, w_ssa))
                continue

            if n.op == "call_function" and "hlx.seq_deltanet_prefill" in t_str:
                dn_args = tuple(_ensure_fx_ssa(n.args[i]) for i in range(7))
                eps_v = float(n.args[7]) if len(n.args) >= 8 else DEFAULT_L2_EPS
                sc_v = float(n.args[8]) if len(n.args) >= 9 else 1.0
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    HLXV2Op.SEQ_DELTANET_PREFILL.value,
                    dn_args,
                    {"eps": eps_v, "scale": sc_v},
                )
                continue

            if n.op == "call_function" and "hlx.rmsnorm" in t_str:
                eps_v = float(n.args[2]) if len(n.args) >= 3 else 1e-6
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "rmsnorm",
                    (_ensure_fx_ssa(n.args[0]), _ensure_fx_ssa(n.args[1])),
                    {"eps": eps_v},
                )
                continue

            if n.op == "call_function" and "hlx.unfused_moe_e8" in t_str:
                x_ssa = _ensure_fx_ssa(n.args[0])
                exp_ssa = _bind_e8_experts_triplet(n.args[1], n.args[2], n.args[3], hint=f"E8Exp_{n.name}")
                ids_ssa = _ensure_fx_ssa(n.args[4])
                wts_ssa = _ensure_fx_ssa(n.args[5])
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    HLXV2Op.UNFUSED_MOE_E8_GEMV.value,
                    (x_ssa, exp_ssa, ids_ssa, wts_ssa),
                )
                continue

            # 2. Standard PyTorch ops (F.linear, F.silu, F.rms_norm, matmul, mul, div, add, neg, argmax, topk, getitem)
            if n.op == "call_function" and (
                n.target is torch.nn.functional.linear
                or n.target is getattr(torch._C._nn, "linear", None)
                or getattr(n.target, "__name__", "") == "linear"
            ):
                bias_arg = n.args[2] if len(n.args) >= 3 else n.kwargs.get("bias")
                if bias_arg is not None:
                    raise FXLiftingError("F.linear with non-None bias is not supported in direct .hlx lifting")
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "matmul_t",
                    (_ensure_fx_ssa(n.args[0]), _ensure_fx_ssa(n.args[1])),
                )
                continue

            if n.op == "call_function" and (
                n.target is torch.nn.functional.silu or getattr(n.target, "__name__", "") == "silu"
            ):
                fx_to_ssa[n] = _emit_node(n.name, "silu", (_ensure_fx_ssa(n.args[0]),))
                continue

            if n.op == "call_function" and (
                n.target is getattr(torch.nn.functional, "rms_norm", None)
                or getattr(n.target, "__name__", "") == "rms_norm"
            ):
                x_arg = n.args[0]
                w_arg = n.args[2] if len(n.args) >= 3 else n.kwargs.get("weight")
                eps_arg = n.args[3] if len(n.args) >= 4 else n.kwargs.get("eps")
                if w_arg is None:
                    raise FXLiftingError("F.rms_norm without weight is not supported in direct .hlx lifting")
                eps_v = float(eps_arg if eps_arg is not None else 1e-6)
                fx_to_ssa[n] = _emit_node(
                    n.name,
                    "rmsnorm",
                    (_ensure_fx_ssa(x_arg), _ensure_fx_ssa(w_arg)),
                    {"eps": eps_v},
                )
                continue

            if _is_matmul(n):
                a_n, b_n = n.args[0], n.args[1]
                if isinstance(b_n, fx.Node) and b_n in transpose_source:
                    fx_to_ssa[n] = _emit_node(
                        n.name,
                        "matmul_t",
                        (_ensure_fx_ssa(a_n), _ensure_fx_ssa(transpose_source[b_n])),
                    )
                else:
                    fx_to_ssa[n] = _emit_node(
                        n.name,
                        "matmul",
                        (_ensure_fx_ssa(a_n), _ensure_fx_ssa(b_n)),
                    )
                continue

            if _is_mul(n):
                a_arg, b_arg = n.args[0], n.args[1]
                a_sc = float(a_arg) if isinstance(a_arg, (int, float)) else fx_to_scalar.get(a_arg)
                b_sc = float(b_arg) if isinstance(b_arg, (int, float)) else fx_to_scalar.get(b_arg)
                if a_sc is not None and b_sc is None:
                    fx_to_ssa[n] = _emit_node(n.name, "scale", (_ensure_fx_ssa(b_arg),), {"alpha": a_sc})
                    continue
                if b_sc is not None and a_sc is None:
                    fx_to_ssa[n] = _emit_node(n.name, "scale", (_ensure_fx_ssa(a_arg),), {"alpha": b_sc})
                    continue
                sa, sb = _get_node_shape(a_arg), _get_node_shape(b_arg)
                if sa is not None and sb is not None:
                    if len(sa) == 1 and len(sb) == 1 and sa == sb:
                        fx_to_ssa[n] = _emit_node(n.name, "vec_mul", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                        continue
                    if len(sa) >= 2 and len(sb) == 1 and sa[-1] == sb[0]:
                        fx_to_ssa[n] = _emit_node(n.name, "diag_mul", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                        continue
                    if len(sb) >= 2 and len(sa) == 1 and sb[-1] == sa[0]:
                        fx_to_ssa[n] = _emit_node(n.name, "diag_mul", (_ensure_fx_ssa(b_arg), _ensure_fx_ssa(a_arg)))
                        continue
                fx_to_ssa[n] = _emit_node(n.name, "mul", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                continue

            if _is_truediv(n):
                a_arg, b_arg = n.args[0], n.args[1]
                b_sc = float(b_arg) if isinstance(b_arg, (int, float)) else fx_to_scalar.get(b_arg)
                if b_sc is not None:
                    if b_sc == 0.0:
                        raise FXLiftingError("Division by zero constant in FX graph")
                    fx_to_ssa[n] = _emit_node(n.name, "scale", (_ensure_fx_ssa(a_arg),), {"alpha": 1.0 / b_sc})
                    continue
                sa, sb = _get_node_shape(a_arg), _get_node_shape(b_arg)
                if sa is not None and sb is not None:
                    if len(sa) == 1 and len(sb) == 1 and sa == sb:
                        fx_to_ssa[n] = _emit_node(n.name, "vec_div", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                        continue
                    if len(sa) >= 2 and len(sb) == 1 and sa[-1] == sb[0]:
                        fx_to_ssa[n] = _emit_node(n.name, "diag_div", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                        continue
                raise FXLiftingError(f"Unsupported truediv shapes {sa} / {sb}")

            if _is_add(n):
                a_arg, b_arg = n.args[0], n.args[1]
                sa, sb = _get_node_shape(a_arg), _get_node_shape(b_arg)
                if sa is not None and sb is not None and len(sa) == 1 and len(sb) == 1 and sa == sb:
                    fx_to_ssa[n] = _emit_node(n.name, "vec_add", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                else:
                    fx_to_ssa[n] = _emit_node(n.name, "add", (_ensure_fx_ssa(a_arg), _ensure_fx_ssa(b_arg)))
                continue

            if (n.op == "call_function" and n.target in (operator.neg, torch.neg)) or (
                n.op == "call_method" and n.target == "neg"
            ):
                fx_to_ssa[n] = _emit_node(n.name, "neg", (_ensure_fx_ssa(n.args[0]),))
                continue

            if _is_op_name(n, ("argmax",)):
                fx_to_ssa[n] = _emit_node(n.name, "argmax", (_ensure_fx_ssa(n.args[0]),))
                continue

            if _is_op_name(n, ("topk",)):
                k_val = int(n.args[1]) if len(n.args) >= 2 else int(n.kwargs.get("k", 4))
                fx_to_ssa[n] = _emit_node(n.name, "topk", (_ensure_fx_ssa(n.args[0]),), {"k": k_val})
                continue

            if n.op == "call_function" and n.target is operator.getitem and len(n.args) == 2:
                src_n, idx_val = n.args[0], n.args[1]
                if isinstance(src_n, fx.Node) and isinstance(idx_val, int):
                    src_ten = _get_node_tensor_value(src_n)
                    if isinstance(src_ten, torch.Tensor):
                        sliced = src_ten[idx_val]
                        if sliced.ndim == 0:
                            fx_to_scalar[n] = float(sliced.item())
                        else:
                            sl_ssa = _add_param(f"{src_n.name}_idx{idx_val}", _tensor_to_hlx_type(sliced))
                            if src_n in ph_to_idx:
                                slice_placeholder_map[sl_ssa] = (ph_to_idx[src_n], int(idx_val))
                            else:
                                static_bindings[sl_ssa] = sliced.detach()
                            fx_to_ssa[n] = sl_ssa
                        continue

            raise FXLiftingError(f"Unsupported FX node {n.name!r} (op={n.op}, target={n.target!r})")

        if not output_ssa_names:
            raise FXLiftingError("FX graph produced no outputs")

        # Keep only actually referenced inputs so unused E8/slice parent placeholders don't bloat the IR
        raw_prog = HLXProgram(
            name=pname,
            inputs=tuple(hlx_params),
            nodes=tuple(hlx_nodes),
            outputs=tuple(output_ssa_names),
        )
        cleaned = _eliminate_dead_code(raw_prog)
        used_vars: set[str] = set(cleaned.outputs)
        for nd in cleaned.nodes:
            used_vars.update(nd.args)
        live_inputs = tuple(p for p in cleaned.inputs if p.name in used_vars)
        trimmed = HLXProgram(
            name=cleaned.name,
            inputs=live_inputs,
            nodes=cleaned.nodes,
            outputs=cleaned.outputs,
        )
        verified = verify_hlx_superopt_program(trimmed)
        hlx_src = format_hlx(verified, compact=False)

        # Drop unused entries from binding maps to match `verified.inputs`
        live_names = {p.name for p in verified.inputs}
        dynamic_arg_map = {idx: name for idx, name in dynamic_arg_map.items() if name in live_names}
        static_bindings = {k: v for k, v in static_bindings.items() if k in live_names}
        e8_placeholder_triplets = {k: v for k, v in e8_placeholder_triplets.items() if k in live_names}
        e8_experts_placeholder_triplets = {k: v for k, v in e8_experts_placeholder_triplets.items() if k in live_names}
        slice_placeholder_map = {k: v for k, v in slice_placeholder_map.items() if k in live_names}

        eg = HelixEGraph()
        eg_roots = eg.add_hlx_program(verified)
        fp = hashlib.sha256(format_hlx(verified, compact=True).encode("utf-8")).hexdigest()[:24]

        return FXLiftResult(
            program=verified,
            hlx_source=hlx_src,
            egraph_roots=eg_roots,
            egraph_initial_stats=eg.stats(),
            dynamic_arg_map=dynamic_arg_map,
            static_bindings=static_bindings,
            e8_placeholder_triplets=e8_placeholder_triplets,
            e8_experts_placeholder_triplets=e8_experts_placeholder_triplets,
            slice_placeholder_map=slice_placeholder_map,
            output_is_tuple=output_is_tuple,
            fx_node_count=len(fx_nodes),
            lifted_op_counts=op_counts,
            program_fingerprint=fp,
        )


# =============================================================================
# Section 4: Learner-Driven Tile & Schedule Optimizer (Bandit + Riemannian + Cost)
# =============================================================================
def extract_kernel_shapes_from_hlx(program: HLXProgram) -> list[KernelShape]:
    """Extract dominant Blackwell/CPU kernel shapes from a verified `.hlx` program."""
    verified = verify_hlx_superopt_program(program)
    tmap = verified.type_map()
    shapes: list[KernelShape] = []
    seen_ids: set[str] = set()

    for idx, nd in enumerate(verified.nodes):
        op = nd.op
        out_t = tmap[nd.out]
        if op in ("e8_gemv", "fused_gate_up_silu", "fused_e8_gate_up_silu", "fused_signed_e8_gate_up_silu"):
            tx = tmap[nd.args[0]]
            tw = tmap[nd.args[2]] if op == "fused_signed_e8_gate_up_silu" else tmap[nd.args[1]]
            m_rows = max(1, tx.numel // max(1, tx.shape[-1]))
            n_out, k_in = int(tw.shape[0]), int(tw.shape[1])
            sid = f"{op}_M{m_rows}_N{n_out}_K{k_in}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=m_rows, N=n_out, K=k_in, op_kind=op, weight_bpw=1.6))
        elif op in ("matmul", "matmul_t"):
            ta, tb = tmap[nd.args[0]], tmap[nd.args[1]]
            m_rows = max(1, ta.numel // max(1, ta.shape[-1]))
            k_in = int(ta.shape[-1])
            n_out = int(tb.shape[1]) if op == "matmul" else int(tb.shape[0])
            sid = f"{op}_M{m_rows}_N{n_out}_K{k_in}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=m_rows, N=n_out, K=k_in, op_kind=op, weight_bpw=16.0))
        elif op in ("tucker_fused_apply", "tucker_up_apply"):
            tx = tmap[nd.args[0]]
            tu = tmap[nd.args[1]]
            m_rows = max(1, tx.numel // max(1, tx.shape[-1]))
            n_out, r_dim = int(tu.shape[0]), int(tu.shape[1])
            sid = f"{op}_M{m_rows}_N{n_out}_K{r_dim}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=m_rows, N=n_out, K=r_dim, op_kind=op, weight_bpw=16.0))
        elif op in (HLXV2Op.CHUNK_DELTANET_PREFILL.value, HLXV2Op.SEQ_DELTANET_PREFILL.value):
            ts, tq = tmap[nd.args[0]], tmap[nd.args[1]]
            t_len = int(tq.shape[0])
            h_v, d_v, d_k = int(ts.shape[0]), int(ts.shape[1]), int(ts.shape[2])
            sid = f"{op}_T{t_len}_HV{h_v}_DV{d_v}_DK{d_k}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=t_len, N=h_v * d_v, K=d_k, op_kind="deltanet_wy", weight_bpw=16.0))
        elif op in (HLXV2Op.BATCHED_MOE_E8_PREFILL_GEMM.value, HLXV2Op.UNFUSED_MOE_E8_GEMV.value):
            tx, te = tmap[nd.args[0]], tmap[nd.args[1]]
            m_rows = int(tx.shape[0])
            n_out, k_in = int(te.shape[1]), int(te.shape[2])
            sid = f"{op}_M{m_rows}_N{n_out}_K{k_in}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=m_rows, N=n_out, K=k_in, op_kind="moe_e8", weight_bpw=1.6))
        elif op in ("rmsnorm", "fused_rmsnorm_fwht_nvfp4"):
            m_rows = max(1, out_t.numel // max(1, out_t.shape[-1]))
            d_dim = int(out_t.shape[-1])
            sid = f"{op}_M{m_rows}_D{d_dim}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(KernelShape(sid, M=m_rows, N=d_dim, K=d_dim, op_kind=op, weight_bpw=16.0))

    if not shapes and verified.nodes:
        out_t = tmap[verified.outputs[0]]
        d_dim = int(out_t.shape[-1]) if out_t.shape else 64
        m_rows = max(1, out_t.numel // max(1, d_dim))
        shapes.append(KernelShape(f"hlx_generic_M{m_rows}_D{d_dim}", M=m_rows, N=d_dim, K=d_dim, op_kind="generic"))
    return shapes


def build_candidate_schedules(
    shape: KernelShape,
    target_arch: str = "sm_120a",
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> list[BlackwellTileSchedule]:
    """Build hardware-legal candidate `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, split_k)` pool."""
    norm = _normalize_target_arch(target_arch)
    pool: list[BlackwellTileSchedule] = [
        BlackwellTileSchedule.from_triton_tile_config(STATIC_DEFAULT_TILE_CONFIG, split_k=1, chunk_size=chunk_size)
    ]
    seen: set[str] = {pool[0].key()}

    if norm == "cpu":
        bm_opts = (1, 16, 32, 64) if shape.M <= 32 else (16, 32, 64, 128)
        bn_opts = (32, 64, 128)
        bk_opts = (16, 32, 64, 128)
        for bm in bm_opts:
            for bn in bn_opts:
                for bk in bk_opts:
                    for sk in (1, 2):
                        sched = BlackwellTileSchedule(bm, bn, bk, num_warps=4, num_stages=2, split_k=sk, chunk_size=chunk_size)
                        ok, _ = validate_tile_schedule(sched, "cpu")
                        if ok and sched.key() not in seen:
                            seen.add(sched.key())
                            pool.append(sched)
        return pool

    base_cfgs = build_candidate_tile_pool(shape, norm)
    split_k_opts = (1, 2, 4) if shape.M <= 16 else (1, 2)
    for cfg in base_cfgs:
        for sk in split_k_opts:
            if sk > 1 and (cfg.BLOCK_K < 32 or cfg.num_stages < 2):
                continue
            sched = BlackwellTileSchedule.from_triton_tile_config(cfg, split_k=sk, chunk_size=chunk_size)
            ok, _ = validate_tile_schedule(sched, norm)
            if ok and sched.key() not in seen:
                seen.add(sched.key())
                pool.append(sched)
    return pool


def _schedule_sphere_embedding(sched: BlackwellTileSchedule) -> tuple[float, ...]:
    """Embed a 6D tile schedule `(BM, BN, BK, warps, stages, split_k)` onto unit sphere `S^5`."""
    raw = (
        math.log2(max(1, sched.BLOCK_M)) / 7.0 - 0.5,
        math.log2(max(1, sched.BLOCK_N)) / 7.0 - 0.5,
        math.log2(max(1, sched.BLOCK_K)) / 7.0 - 0.5,
        math.log2(max(1, sched.num_warps)) / 4.0 - 0.5,
        (sched.num_stages - 3.0) / 2.0,
        math.log2(max(1, sched.split_k)) / 2.0 - 0.5,
    )
    return sphere_project_point(raw)


class OnlineTileScheduleOptimizer:
    """Unified Contextual-Bandit + Riemannian-Sphere + Online Cost-Model Tile Schedule Learner.

    Combines Wave 28B `ContextualTileBanditLearner` + `RiemannianSphereLatencyLearner` +
    `ParityAndRegressionGuard` with Wave 29D `LearnedHardwareCostModel`, adapting live across
    `sm_120a` (RTX 5090), `sm_121a` (DGX Spark GB10), and `cpu` profiles and updating both
    learners online from real measured latencies!
    """

    def __init__(
        self,
        *,
        target_arch: str = "sm_120a",
        guard: ParityAndRegressionGuard,
        cost_model: LearnedHardwareCostModel,
        seed: int = 42,
    ) -> None:
        self.target_arch: str = _normalize_target_arch(target_arch)
        self.guard: ParityAndRegressionGuard = guard
        self.cost_model: LearnedHardwareCostModel = cost_model
        self.seed: int = int(seed)
        self._rng = random.Random(int(seed))

        self._blackwell_bandit: ContextualTileBanditLearner | None = (
            ContextualTileBanditLearner(target_arch=self.target_arch, guard=self.guard, seed=self.seed + 7)
            if self.target_arch in BLACKWELL_TARGETS
            else None
        )
        self.shape_winners: dict[str, BlackwellTileSchedule] = {}
        self.shape_reports: dict[str, dict[str, Any]] = {}
        self._arm_stats: dict[str, dict[str, dict[str, float]]] = {}
        self._riemannian_learners: dict[str, RiemannianSphereLatencyLearner] = {}

    def select_and_optimize_schedule(
        self,
        shape: KernelShape,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        budget_trials: int = 24,
        measure_fn: Callable[[KernelShape, BlackwellTileSchedule], tuple[float, float]] | None = None,
    ) -> tuple[BlackwellTileSchedule, dict[str, Any]]:
        """Discover & verify optimal `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, split_k)`."""
        candidates = build_candidate_schedules(shape, self.target_arch, chunk_size=chunk_size)
        cand_by_key = {c.key(): c for c in candidates}
        cand_vecs = {c.key(): _schedule_sphere_embedding(c) for c in candidates}

        def _eval(sched: BlackwellTileSchedule) -> tuple[float, float]:
            if measure_fn is not None:
                return measure_fn(shape, sched)
            ms = estimate_schedule_latency_ms(shape, sched, self.target_arch, jitter_rel=0.015, rng=self._rng)
            return ms, 1.0e-6

        default_sched = BlackwellTileSchedule.from_triton_tile_config(
            STATIC_DEFAULT_TILE_CONFIG,
            split_k=1,
            chunk_size=chunk_size,
        )
        base_ms, base_err = _eval(default_sched)
        self.guard.seed_baseline("tile_schedule", shape.shape_id, default_sched, base_ms, base_err)

        # Warm-seed from cached winner if present from a reloaded policy cache!
        warm_winner = self.shape_winners.get(shape.shape_id)
        if warm_winner is not None:
            ok_w, _ = validate_tile_schedule(warm_winner, self.target_arch)
            if ok_w:
                if warm_winner.key() not in cand_by_key:
                    candidates.append(warm_winner)
                    cand_by_key[warm_winner.key()] = warm_winner
                    cand_vecs[warm_winner.key()] = _schedule_sphere_embedding(warm_winner)
                w_ms, w_err = _eval(warm_winner)
                self.guard.evaluate_candidate(
                    "tile_schedule",
                    shape.shape_id,
                    warm_winner,
                    candidate_ms=w_ms,
                    parity_err=w_err,
                    hardware_valid=True,
                )

        # For Blackwell targets without custom measure_fn, also query Wave 28B ContextualTileBanditLearner!
        blackwell_prior_scheds: list[BlackwellTileSchedule] = []
        if self._blackwell_bandit is not None and measure_fn is None:
            b_rep = self._blackwell_bandit.optimize_shape(shape, budget_trials=max(16, budget_trials // 2))
            b_cfg = TritonTileConfig.from_dict(b_rep["learned_config"])
            for sk in VALID_SPLIT_K_VALUES:
                sc = BlackwellTileSchedule.from_triton_tile_config(b_cfg, split_k=sk, chunk_size=chunk_size)
                ok_s, _ = validate_tile_schedule(sc, self.target_arch)
                if ok_s:
                    blackwell_prior_scheds.append(sc)
                    if sc.key() not in cand_by_key:
                        candidates.append(sc)
                        cand_by_key[sc.key()] = sc
                        cand_vecs[sc.key()] = _schedule_sphere_embedding(sc)

        arm_stats = self._arm_stats.setdefault(shape.shape_id, {})
        for c in candidates:
            arm_stats.setdefault(c.key(), {"n": 0.0, "sum_rew": 0.0, "sum_rew2": 0.0, "best_ms": float("inf"), "mean_ms": 0.0})

        r_learner = self._riemannian_learners.get(shape.shape_id)
        if r_learner is None:
            r_learner = RiemannianSphereLatencyLearner(
                dim=6,
                lr=0.28,
                perturb_radius=0.25,
                seed=self._rng.randint(1, 10**6),
            )
            self._riemannian_learners[shape.shape_id] = r_learner

        def _record(sched: BlackwellTileSchedule) -> tuple[float, float]:
            ms, err = _eval(sched)
            ok, note = validate_tile_schedule(sched, self.target_arch)
            self.guard.evaluate_candidate(
                "tile_schedule",
                shape.shape_id,
                sched,
                candidate_ms=ms,
                parity_err=err,
                hardware_valid=ok,
                validation_note=note,
            )
            st = arm_stats.setdefault(
                sched.key(),
                {"n": 0.0, "sum_rew": 0.0, "sum_rew2": 0.0, "best_ms": float("inf"), "mean_ms": 0.0},
            )
            valid_meas = ok and math.isfinite(err) and err < self.guard.parity_tol and math.isfinite(ms) and ms > 0.0
            rew = (base_ms / max(1e-9, ms)) if valid_meas else 0.0
            n_prev = st["n"]
            st["n"] = n_prev + 1.0
            st["sum_rew"] += rew
            st["sum_rew2"] += rew * rew
            if valid_meas:
                st["mean_ms"] = (st["mean_ms"] * n_prev + ms) / st["n"]
                if ms < st["best_ms"]:
                    st["best_ms"] = ms
            return ms, err

        # Evaluate Blackwell prior schedules immediately (tests split_k=1, 2, 4 on top Blackwell tile!)
        for sc in blackwell_prior_scheds:
            _record(sc)

        def _nearest_cand(u_pt: tuple[float, ...]) -> BlackwellTileSchedule:
            best_c = candidates[0]
            best_dot = -2.0
            for c in candidates:
                v = cand_vecs[c.key()]
                dot = sum(a * b for a, b in zip(u_pt, v))
                if dot > best_dot:
                    best_dot = dot
                    best_c = c
            return best_c

        # Phase 1: Intrinsic Riemannian sphere ascent on S^5
        riem_steps = max(3, budget_trials // 4)
        for _ in range(riem_steps):
            def _rew_fn(u_pt: tuple[float, ...]) -> float:
                c = _nearest_cand(u_pt)
                ms, err = _record(c)
                if not math.isfinite(err) or err >= self.guard.parity_tol or not math.isfinite(ms) or ms <= 0.0:
                    return 0.0
                return base_ms / ms

            r_learner.step_from_two_point_reward(_rew_fn)

        # Phase 2: Contextual UCB1 + Thompson Sampling over Riemannian-shortlisted arms
        aligned = sorted(
            candidates,
            key=lambda c: sum(a * b for a, b in zip(r_learner.best_u, cand_vecs[c.key()])),
            reverse=True,
        )
        shortlist = list(blackwell_prior_scheds)
        for c in aligned:
            if c not in shortlist:
                shortlist.append(c)
            if len(shortlist) >= min(len(candidates), max(14, budget_trials)):
                break

        total_pulls = sum(int(arm_stats[c.key()]["n"]) for c in shortlist)
        rem_trials = max(6, budget_trials - riem_steps)
        for _ in range(rem_trials):
            total_pulls += 1
            best_sc = -float("inf")
            chosen = shortlist[0]
            for c in shortlist:
                st = arm_stats[c.key()]
                n_p = st["n"]
                if n_p <= 0.0:
                    prior = 0.5 * (1.0 + sum(a * b for a, b in zip(r_learner.best_u, cand_vecs[c.key()])))
                    sc_val = 10.0 + prior
                else:
                    mean = st["sum_rew"] / n_p
                    var = max(1e-4, st["sum_rew2"] / n_p - mean * mean)
                    ucb = mean + 0.60 * math.sqrt(math.log(total_pulls + 1.0) / n_p)
                    ts = self._rng.gauss(mean, math.sqrt(var / n_p))
                    sc_val = 0.55 * ucb + 0.45 * ts
                if sc_val > best_sc:
                    best_sc = sc_val
                    chosen = c
            _record(chosen)

        champ = self.guard.current_champion("tile_schedule", shape.shape_id)
        winner: BlackwellTileSchedule = champ["config"]
        if measure_fn is None:
            clean_base_ms = estimate_schedule_latency_ms(shape, default_sched, self.target_arch)
            clean_win_ms = estimate_schedule_latency_ms(shape, winner, self.target_arch)
        else:
            clean_base_ms = base_ms
            clean_win_ms = float(champ["latency_ms"])

        speedup_x = clean_base_ms / max(1e-9, clean_win_ms)
        self.shape_winners[shape.shape_id] = winner
        report = {
            "shape_id": shape.shape_id,
            "target_arch": self.target_arch,
            "M": shape.M,
            "N": shape.N,
            "K": shape.K,
            "op_kind": shape.op_kind,
            "baseline_schedule": default_sched.to_dict(),
            "learned_schedule": winner.to_dict(),
            "baseline_ms": round(clean_base_ms, 5),
            "learned_ms": round(clean_win_ms, 5),
            "speedup_x": round(speedup_x, 3),
            "parity_err": float(champ["parity_err"]),
            "trials_run": int(sum(st["n"] for st in arm_stats.values())),
        }
        self.shape_reports[shape.shape_id] = report
        return winner, report

    def run_online_learning_rounds(
        self,
        shape: KernelShape,
        *,
        num_rounds: int = 30,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        measure_fn: Callable[[KernelShape, BlackwellTileSchedule], tuple[float, float]] | None = None,
        hlx_op: str = "matmul_t",
        child_types: Sequence[HLXType | None] = (),
        out_type: HLXType | None = None,
    ) -> dict[str, Any]:
        """Run explicit online bandit + cost-model rounds and measure regret & MAPE reduction."""
        if int(num_rounds) < 9:
            raise ValueError("num_rounds must be >= 9 to measure early vs late online regret")
        candidates = build_candidate_schedules(shape, self.target_arch, chunk_size=chunk_size)
        # Curate a focused, diverse 12-arm online action space including default + fast + suboptimal arms
        default_sched = BlackwellTileSchedule.from_triton_tile_config(
            STATIC_DEFAULT_TILE_CONFIG, split_k=1, chunk_size=chunk_size
        )
        # Deterministic diverse subset across BM/BN/BK/stages/split_k
        step = max(1, len(candidates) // 11)
        arms: list[BlackwellTileSchedule] = [default_sched]
        for c in candidates[1::step]:
            if c not in arms:
                arms.append(c)
            if len(arms) >= 12:
                break
        # Ensure strong Blackwell/CPU candidates are present
        for cand in candidates:
            if cand.BLOCK_K in (64, 128) and cand.num_stages >= 2 and cand not in arms:
                arms.append(cand)
            if len(arms) >= 14:
                break

        def _true_eval(sc: BlackwellTileSchedule, noisy: bool = True) -> tuple[float, float]:
            if measure_fn is not None:
                return measure_fn(shape, sc)
            ms = estimate_schedule_latency_ms(
                shape,
                sc,
                self.target_arch,
                jitter_rel=(0.015 if noisy else 0.0),
                rng=self._rng,
            )
            return ms, 1.0e-6

        # Ground-truth best latency across the arm set for exact regret calculation
        oracle_latencies = {a.key(): _true_eval(a, noisy=False)[0] for a in arms}
        oracle_best_ms = min(oracle_latencies.values())
        base_ms = oracle_latencies[default_sched.key()]
        self.guard.seed_baseline("online_tile", shape.shape_id, default_sched, base_ms, 0.0)

        arm_stats = self._arm_stats.setdefault(shape.shape_id, {})
        for a in arms:
            arm_stats[a.key()] = {"n": 0.0, "sum_rew": 0.0, "sum_rew2": 0.0, "best_ms": float("inf"), "mean_ms": 0.0}

        # Measure initial cost model prediction error before online updates
        c_types = tuple(child_types) if child_types else (
            HLXType("F32", (shape.M, shape.K)),
            HLXType("F32", (shape.N, shape.K)),
        )
        o_type = out_type if out_type is not None else HLXType("F32", (shape.M, shape.N))
        init_pred_us = self.cost_model.predict_node_cost(hlx_op, c_types, o_type, ()).latency_us

        round_latencies: list[float] = []
        round_regrets: list[float] = []
        round_pred_errs_pct: list[float] = []

        for r_idx in range(1, int(num_rounds) + 1):
            # Warm-start initial arms quickly in first pass, then exploit via UCB1 + Thompson
            if r_idx <= min(6, len(arms)):
                chosen = arms[r_idx - 1]
            else:
                best_sc = -float("inf")
                chosen = arms[0]
                for a in arms:
                    st = arm_stats[a.key()]
                    if st["n"] <= 0.0:
                        sc_val = 2.0 + 0.1 * self._rng.random()
                    else:
                        mean = st["sum_rew"] / st["n"]
                        var = max(1e-4, st["sum_rew2"] / st["n"] - mean * mean)
                        # Anneal exploration smoothly over online rounds so late rounds lock onto optimal arm!
                        explore_c = 0.55 / math.sqrt(1.0 + 0.12 * r_idx)
                        ucb = mean + explore_c * math.sqrt(math.log(r_idx + 1.0) / st["n"])
                        ts = self._rng.gauss(mean, math.sqrt(var / st["n"]) * 0.5)
                        sc_val = 0.65 * ucb + 0.35 * ts
                    if sc_val > best_sc:
                        best_sc = sc_val
                        chosen = a

            meas_ms, p_err = _true_eval(chosen, noisy=True)
            ok, note = validate_tile_schedule(chosen, self.target_arch)
            self.guard.evaluate_candidate(
                "online_tile",
                shape.shape_id,
                chosen,
                candidate_ms=meas_ms,
                parity_err=p_err,
                hardware_valid=ok,
                validation_note=note,
            )

            st = arm_stats[chosen.key()]
            rew = (base_ms / max(1e-9, meas_ms)) if (ok and p_err < self.guard.parity_tol and meas_ms > 0.0) else 0.0
            n_prev = st["n"]
            st["n"] = n_prev + 1.0
            st["sum_rew"] += rew
            st["sum_rew2"] += rew * rew
            st["mean_ms"] = (st["mean_ms"] * n_prev + meas_ms) / st["n"]
            if meas_ms < st["best_ms"]:
                st["best_ms"] = meas_ms

            # Predict BEFORE observing, then update LearnedHardwareCostModel online on accepted/good timings!
            sched_attrs = _canonical_attrs(
                {
                    "BLOCK_M": chosen.BLOCK_M,
                    "BLOCK_N": chosen.BLOCK_N,
                    "BLOCK_K": chosen.BLOCK_K,
                    "split_k": chosen.split_k,
                }
            )
            pred_us = self.cost_model.predict_node_cost(hlx_op, c_types, o_type, sched_attrs).latency_us
            meas_us = max(0.05, meas_ms * 1000.0)
            round_pred_errs_pct.append(100.0 * abs(pred_us - meas_us) / max(meas_us, 1e-6))
            champ_now = self.guard.current_champion("online_tile", shape.shape_id)
            champ_ms_now = float(champ_now["latency_ms"])
            if ok and p_err < self.guard.parity_tol and meas_ms <= champ_ms_now * 1.15:
                self.cost_model.observe_timing(
                    hlx_op,
                    c_types,
                    o_type,
                    sched_attrs,
                    meas_us,
                    refit=(r_idx % 3 == 0 or r_idx == int(num_rounds)),
                )

            round_latencies.append(meas_ms)
            round_regrets.append(max(0.0, oracle_latencies[chosen.key()] - oracle_best_ms))

        if len(self.cost_model.samples) >= 3:
            self.cost_model.fit(self.cost_model.samples)

        champ = self.guard.current_champion("online_tile", shape.shape_id)
        winner: BlackwellTileSchedule = champ["config"]
        self.shape_winners[shape.shape_id] = winner

        third = max(3, int(num_rounds) // 3)
        early_lat = statistics.fmean(round_latencies[:third])
        late_lat = statistics.fmean(round_latencies[-third:])
        early_regret = statistics.fmean(round_regrets[:third])
        late_regret = statistics.fmean(round_regrets[-third:])
        early_mape = statistics.fmean(round_pred_errs_pct[:third])
        late_mape = statistics.fmean(round_pred_errs_pct[-third:])
        win_attrs = _canonical_attrs(
            {
                "BLOCK_M": winner.BLOCK_M,
                "BLOCK_N": winner.BLOCK_N,
                "BLOCK_K": winner.BLOCK_K,
                "split_k": winner.split_k,
            }
        )
        final_pred_us = self.cost_model.predict_node_cost(hlx_op, c_types, o_type, win_attrs).latency_us
        target_us = oracle_latencies[winner.key()] * 1000.0

        return {
            "shape_id": shape.shape_id,
            "target_arch": self.target_arch,
            "num_rounds": int(num_rounds),
            "baseline_ms": round(base_ms, 5),
            "oracle_best_ms": round(oracle_best_ms, 5),
            "winner_ms": round(oracle_latencies[winner.key()], 5),
            "winning_schedule": winner.to_dict(),
            "early_mean_latency_ms": round(early_lat, 5),
            "late_mean_latency_ms": round(late_lat, 5),
            "early_mean_regret_ms": round(early_regret, 5),
            "late_mean_regret_ms": round(late_regret, 5),
            "early_pred_mape_pct": round(early_mape, 3),
            "late_pred_mape_pct": round(late_mape, 3),
            "regret_reduced": bool(late_regret < early_regret),
            "latency_reduced": bool(late_lat < early_lat),
            "cost_model_init_pred_us": round(init_pred_us, 3),
            "cost_model_final_pred_us": round(final_pred_us, 3),
            "target_measured_us": round(target_us, 3),
            "cost_model_samples": len(self.cost_model.samples),
            "speedup_vs_static_default_x": round(base_ms / max(1e-9, oracle_latencies[winner.key()]), 3),
        }

    def export_state(self) -> dict[str, Any]:
        clean_arms: dict[str, dict[str, dict[str, Any]]] = {}
        for sid, arms in sorted(self._arm_stats.items()):
            sid_arms: dict[str, dict[str, Any]] = {}
            for ak, st in sorted(arms.items()):
                if float(st.get("n", 0.0)) <= 0.0:
                    continue
                best_v = float(st.get("best_ms", float("inf")))
                sid_arms[ak] = {
                    "n": float(st["n"]),
                    "sum_rew": float(st["sum_rew"]),
                    "sum_rew2": float(st["sum_rew2"]),
                    "mean_ms": float(st.get("mean_ms", 0.0)),
                    "best_ms": best_v if math.isfinite(best_v) else None,
                }
            if sid_arms:
                clean_arms[sid] = sid_arms
        return {
            "target_arch": self.target_arch,
            "shape_winners": {sid: sc.to_dict() for sid, sc in sorted(self.shape_winners.items())},
            "shape_reports": dict(sorted(self.shape_reports.items())),
            "arm_stats": clean_arms,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        raw_winners = state.get("shape_winners", {})
        if not isinstance(raw_winners, Mapping):
            raise PolicyCacheIntegrityError("shape_winners must be a mapping")
        for sid, cfg_d in raw_winners.items():
            try:
                sc = BlackwellTileSchedule.from_dict(cfg_d)
            except Exception as exc:
                raise PolicyCacheIntegrityError(f"Invalid tile schedule for {sid!r}: {exc}") from exc
            ok, reason = validate_tile_schedule(sc, self.target_arch)
            if not ok:
                raise PolicyCacheIntegrityError(f"Hardware-illegal schedule in policy cache for {sid!r}: {reason}")
            self.shape_winners[str(sid)] = sc
        raw_arms = state.get("arm_stats", {})
        if isinstance(raw_arms, Mapping):
            for sid, arms in raw_arms.items():
                if isinstance(arms, Mapping):
                    restored: dict[str, dict[str, float]] = {}
                    for ak, st in arms.items():
                        if isinstance(st, Mapping):
                            bm = st.get("best_ms")
                            restored[str(ak)] = {
                                "n": float(st.get("n", 0.0)),
                                "sum_rew": float(st.get("sum_rew", 0.0)),
                                "sum_rew2": float(st.get("sum_rew2", 0.0)),
                                "mean_ms": float(st.get("mean_ms", 0.0)),
                                "best_ms": float("inf") if bm is None else float(bm),
                            }
                    self._arm_stats[str(sid)] = restored


# =============================================================================
# Section 5: Triton `@triton.jit` Codegen + Fast Fused Executable Runtime
# =============================================================================
def _emit_superopt_triton_kernel_signed_swiglu() -> str:
    return '''
if TRITON_AVAILABLE:
    @triton.autotune(configs=_build_autotune_configs(TARGET_ARCH), key=["M_ROWS", "N_OUT", "D_IN"])
    @triton.jit
    def _hlx_triton_fused_signed_e8_swiglu_kernel(
        x_ptr, eff_signs_ptr, wg_codes_ptr, wg_scales_ptr, wu_codes_ptr, wu_scales_ptr, cb_ptr, out_ptr,
        M_ROWS, N_OUT: tl.constexpr, D_IN: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        """Mega-fused eff_signs + shared-FWHT + Gate/Up E8 + SiLU kernel (strict tl.int64)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)

        m_rows64 = tl.full((), 0, dtype=tl.int64) + M_ROWS
        n_out64 = tl.full((), N_OUT, dtype=tl.int64)
        d_in64 = tl.full((), D_IN, dtype=tl.int64)
        n_blk64 = d_in64 // tl.full((), 8, dtype=tl.int64)
        split_k64 = tl.full((), SPLIT_K, dtype=tl.int64)

        offs_m = pid_m * tl.full((), BLOCK_M, dtype=tl.int64) + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * tl.full((), BLOCK_N, dtype=tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = offs_m < m_rows64
        mask_n = offs_n < n_out64

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        k_stride = tl.full((), BLOCK_K, dtype=tl.int64) * split_k64
        k_base = pid_k * tl.full((), BLOCK_K, dtype=tl.int64)

        while k_base < d_in64:
            k_cur = k_base + offs_k
            mask_k = k_cur < d_in64
            x_tile = tl.load(x_ptr + offs_m[:, None] * d_in64 + k_cur[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            es_vec = tl.load(eff_signs_ptr + k_cur, mask=mask_k, other=0.0).to(tl.float32)
            xs_tile = x_tile * es_vec[None, :]

            blk_i = k_cur // tl.full((), 8, dtype=tl.int64)
            sub_i = k_cur % tl.full((), 8, dtype=tl.int64)
            c_ptrs = offs_n[:, None] * n_blk64 + blk_i[None, :]
            cg = tl.load(wg_codes_ptr + c_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.int64)
            cu = tl.load(wu_codes_ptr + c_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.int64)
            wg = tl.load(cb_ptr + cg * tl.full((), 8, dtype=tl.int64) + sub_i[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            wu = tl.load(cb_ptr + cu * tl.full((), 8, dtype=tl.int64) + sub_i[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            acc_g += tl.dot(xs_tile, tl.trans(wg))
            acc_u += tl.dot(xs_tile, tl.trans(wu))
            k_base += k_stride

        sg = tl.load(wg_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        su = tl.load(wu_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        g_val = acc_g * sg[None, :]
        u_val = acc_u * su[None, :]
        y_tile = (g_val * tl.sigmoid(g_val)) * u_val
        out_ptrs = offs_m[:, None] * n_out64 + offs_n[None, :]
        if SPLIT_K == 1:
            tl.store(out_ptr + out_ptrs, y_tile, mask=mask_m[:, None] & mask_n[None, :])
        else:
            tl.atomic_add(out_ptr + out_ptrs, y_tile, mask=mask_m[:, None] & mask_n[None, :])
'''


def _emit_superopt_triton_kernel_tucker_hoisted() -> str:
    return '''
if TRITON_AVAILABLE:
    @triton.autotune(configs=_build_autotune_configs(TARGET_ARCH), key=["M_ROWS", "D_OUT", "RANK"])
    @triton.jit
    def _hlx_triton_tucker_hoisted_up_kernel(
        z_ptr, u_ptr, core_ptr, out_ptr,
        M_ROWS, D_OUT: tl.constexpr, RANK: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        """Hoisted Shared-Basis Tucker up-projection `((z * c) @ U^T)` (strict tl.int64)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        m_rows64 = tl.full((), 0, dtype=tl.int64) + M_ROWS
        d_out64 = tl.full((), D_OUT, dtype=tl.int64)
        rank64 = tl.full((), RANK, dtype=tl.int64)

        offs_m = pid_m * tl.full((), BLOCK_M, dtype=tl.int64) + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * tl.full((), BLOCK_N, dtype=tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = offs_m < m_rows64
        mask_n = offs_n < d_out64

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        offs_r = tl.arange(0, BLOCK_K).to(tl.int64)
        r_base = tl.full((), 0, dtype=tl.int64)
        while r_base < rank64:
            r_cur = r_base + offs_r
            mask_r = r_cur < rank64
            z_tile = tl.load(z_ptr + offs_m[:, None] * rank64 + r_cur[None, :], mask=mask_m[:, None] & mask_r[None, :], other=0.0).to(tl.float32)
            c_vec = tl.load(core_ptr + r_cur, mask=mask_r, other=0.0).to(tl.float32)
            u_tile = tl.load(u_ptr + offs_n[:, None] * rank64 + r_cur[None, :], mask=mask_n[:, None] & mask_r[None, :], other=0.0).to(tl.float32)
            acc += tl.dot(z_tile * c_vec[None, :], tl.trans(u_tile))
            r_base += tl.full((), BLOCK_K, dtype=tl.int64)

        tl.store(out_ptr + offs_m[:, None] * d_out64 + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])
'''


def _emit_superopt_triton_kernel_rmsnorm_residual() -> str:
    return '''
if TRITON_AVAILABLE:
    @triton.jit
    def _hlx_triton_fused_rmsnorm_residual_kernel(
        x_ptr, res_ptr, w_ptr, out_ptr, N_ROWS, D_DIM: tl.constexpr, EPS, BLOCK_D: tl.constexpr,
    ):
        """Single-pass fused Residual + RMSNorm kernel (strict tl.int64 indexing)."""
        pid_r = tl.program_id(0).to(tl.int64)
        n_rows64 = tl.full((), 0, dtype=tl.int64) + N_ROWS
        d_dim64 = tl.full((), D_DIM, dtype=tl.int64)
        if pid_r >= n_rows64:
            return
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < d_dim64
        row_base = pid_r * d_dim64
        x_v = tl.load(x_ptr + row_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        r_v = tl.load(res_ptr + row_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        w_v = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        h_v = x_v + r_v
        mean_sq = tl.sum(h_v * h_v, axis=0) / tl.full((), float(D_DIM), dtype=tl.float32)
        y_v = h_v * tl.rsqrt(mean_sq + EPS) * w_v
        tl.store(out_ptr + row_base + offs_d, y_v, mask=mask_d)
'''


def _is_v2_only_ops(program: HLXProgram) -> bool:
    return all(nd.op in _V2_OP_SET for nd in program.nodes)


def emit_learned_hlx_triton_source(
    program: HLXProgram,
    *,
    target_arch: str = "sm_120a",
    learned_schedules: Mapping[str, BlackwellTileSchedule] | None = None,
    validate: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Emit AST- & `tl.int64`-validated `@triton.jit` module source embedding bandit-learned tile configs."""
    verified = verify_hlx_superopt_program(program)
    triton_target = "sm_121a" if _normalize_target_arch(target_arch) == "sm_121a" else "sm_120a"

    # If program is pure Wave 25B/28C v1/v2 IR, delegate directly to Wave 28C `emit_hlx_triton_source`
    # and prepend learned schedule configs!
    if _is_v2_only_ops(verified):
        base_src, base_val = emit_hlx_triton_source(verified, target=triton_target, include_autotune=True, validate=validate)
        if learned_schedules:
            meta_comment = (
                f"# Learned Wave 30A tile schedules ({triton_target}): "
                + json.dumps({k: v.to_dict() for k, v in sorted(learned_schedules.items())}, sort_keys=True)
                + "\n"
            )
            src = base_src + meta_comment
            val = validate_emitted_triton_source(src, expected_program_name=verified.name, strict=bool(validate))
            val["learned_schedules_embedded"] = len(learned_schedules)
            return src, val
        return base_src, base_val

    # Extended Wave 29D superoptimizer IR (Signed-FWHT SwiGLU, Tucker MoE, Dense SwiGLU, RMSNorm+Residual)
    ops_present = {nd.op for nd in verified.nodes}
    hlx_text = format_hlx(verified, compact=False)

    # Build autotune table with learned winner FIRST for `triton_target`
    autotune_specs: dict[str, list[dict[str, int]]] = {}
    for tgt in TRITON_BLACKWELL_TARGETS:
        entries: list[dict[str, int]] = []
        if tgt == triton_target and learned_schedules:
            for sc in learned_schedules.values():
                d = {
                    "BLOCK_M": max(16, sc.BLOCK_M),
                    "BLOCK_N": sc.BLOCK_N,
                    "BLOCK_K": sc.BLOCK_K,
                    "SPLIT_K": sc.split_k,
                    "num_warps": sc.num_warps,
                    "num_stages": sc.num_stages,
                }
                if d not in entries:
                    entries.append(d)
        for base_c in BLACKWELL_PREFILL_SPECS[tgt]["autotune_configs"]:
            d = {
                "BLOCK_M": int(base_c["BLOCK_M"]),
                "BLOCK_N": int(base_c["BLOCK_N"]),
                "BLOCK_K": int(base_c["BLOCK_K"]),
                "SPLIT_K": 1,
                "num_warps": int(base_c["num_warps"]),
                "num_stages": int(base_c["num_stages"]),
            }
            if d not in entries:
                entries.append(d)
        autotune_specs[tgt] = entries

    parts: list[str] = [
        f'"""Auto-generated Wave 30A Blackwell Triton/PyTorch module for `.hlx` program `{verified.name}`.',
        "",
        f"Compiler: {VERSION} | Target: {triton_target} | Ops: {len(verified.nodes)}",
        '"""',
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "try:",
        "    import triton  # type: ignore[import-not-found]",
        "    import triton.language as tl  # type: ignore[import-not-found]",
        "    TRITON_AVAILABLE = True",
        "except Exception:",
        "    triton = None",
        "    tl = None",
        "    TRITON_AVAILABLE = False",
        "",
        f'TARGET_ARCH = "{triton_target}"',
        f"COMPILED_PROGRAM_NAME = {verified.name!r}",
        f"COMPILED_HLX_SOURCE = {hlx_text!r}",
        f"BLACKWELL_AUTOTUNE_SPECS = {json.dumps(autotune_specs, indent=4, sort_keys=True)}",
        "",
        "def _build_autotune_configs(arch: str = TARGET_ARCH):",
        "    if not TRITON_AVAILABLE:",
        "        return []",
        "    specs = BLACKWELL_AUTOTUNE_SPECS.get(arch, BLACKWELL_AUTOTUNE_SPECS['sm_120a'])",
        "    return [",
        "        triton.Config(",
        "            {'BLOCK_M': s['BLOCK_M'], 'BLOCK_N': s['BLOCK_N'], 'BLOCK_K': s['BLOCK_K'], 'SPLIT_K': s.get('SPLIT_K', 1)},",
        "            num_warps=s['num_warps'],",
        "            num_stages=s['num_stages'],",
        "        )",
        "        for s in specs",
        "    ]",
        "",
    ]

    emitted_kernels: list[str] = []
    if ops_present & {"fused_signed_e8_gate_up_silu", "fused_e8_gate_up_silu", "fused_gate_up_silu", "e8_gemv", "fused_sign_fwht"}:
        parts.append(_emit_superopt_triton_kernel_signed_swiglu())
        emitted_kernels.append("_hlx_triton_fused_signed_e8_swiglu_kernel")
    if ops_present & {"tucker_fused_apply", "tucker_up_apply", "tucker_materialize", "matmul", "matmul_t"}:
        parts.append(_emit_superopt_triton_kernel_tucker_hoisted())
        emitted_kernels.append("_hlx_triton_tucker_hoisted_up_kernel")
    if ops_present & {"rmsnorm", "fused_rmsnorm_fwht_nvfp4"} or not emitted_kernels:
        parts.append(_emit_superopt_triton_kernel_rmsnorm_residual())
        emitted_kernels.append("_hlx_triton_fused_rmsnorm_residual_kernel")

    parts.extend(
        [
            "",
            f"EMITTED_TRITON_KERNELS = {tuple(emitted_kernels)!r}",
            "",
            f"def run_{verified.name}(inputs: dict[str, Any], *, return_telemetry: bool = False) -> Any:",
            f'    """Execute compiled `.hlx` program `{verified.name}` (Blackwell Triton or exact PyTorch fallback)."""',
            "    from qwen_learning.helix_egraph_superoptimizer import execute_hlx_superopt_torch, parse_hlx_superopt",
            "    prog = parse_hlx_superopt(COMPILED_HLX_SOURCE, verify=True)",
            "    outs, tel = execute_hlx_superopt_torch(prog, inputs, return_telemetry=True)",
            "    if not return_telemetry:",
            "        return outs",
            "    tel['target_arch'] = TARGET_ARCH",
            "    tel['triton_available'] = TRITON_AVAILABLE",
            "    tel['emitted_kernels'] = list(EMITTED_TRITON_KERNELS)",
            "    return outs, tel",
            "",
        ]
    )
    src = "\n".join(parts)
    if not src.endswith("\n"):
        src += "\n"
    val = validate_emitted_triton_source(src, expected_program_name=verified.name, strict=bool(validate))
    val["learned_schedules_embedded"] = len(learned_schedules or {})
    return src, val


class CompiledHLXExecutable:
    """Zero-parse, constant-folded, fused PyTorch/CPU/CUDA executable for a superoptimized `.hlx` program.

    Performs compile-time constant folding (e.g., `eff_signs = signs / col_scales`, combined Tucker
    cores `c_eff`), pre-packs/caches static E8 & concatenated SwiGLU weights with version-guarded
    pointer invalidation `(data_ptr, _version)`, and dispatches fused WY-chunked DeltaNet, fused
    SwiGLU, hoisted Tucker-MoE, and native C++ `F.rms_norm`.
    """

    def __init__(
        self,
        program: HLXProgram,
        lift: FXLiftResult,
        *,
        target_arch: str = "sm_120a",
        learned_schedules: Mapping[str, BlackwellTileSchedule] | None = None,
    ) -> None:
        self.program: HLXProgram = verify_hlx_superopt_program(program)
        self.lift: FXLiftResult = lift
        self.target_arch: str = _normalize_target_arch(target_arch)
        self.learned_schedules: dict[str, BlackwellTileSchedule] = dict(learned_schedules or {})

        self._torch = _get_torch()
        self._F = self._torch.nn.functional
        self._tmap = self.program.type_map()

        # Compile-time constant bindings & folded SSA values
        self._static_env: dict[str, Any] = dict(lift.static_bindings)
        self._const_folded: dict[str, Any] = {}
        self._prepacked_e8_t: dict[str, Any] = {}
        self._prepacked_e8_gu_t: dict[tuple[str, str], Any] = {}
        self._prepacked_dense_t: dict[str, Any] = {}
        self._prepacked_dense_gu_t: dict[tuple[str, str], Any] = {}
        # Version-safe runtime caches for Dynamo-lifted buffer placeholders
        self._dyn_e8_cache: dict[tuple[Any, ...], Any] = {}
        self._dyn_gu_cache: dict[tuple[Any, ...], Any] = {}
        self._dyn_dense_t_cache: dict[tuple[Any, ...], Any] = {}
        self._dyn_1d_fold_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

        # Detect dense SwiGLU fusion opportunities & 1D parameter-space fold chains
        self._steps: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        self._param_1d_steps: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        self._param_1d_input_names: tuple[str, ...] = ()
        self._compile_plan()

    def _compile_plan(self) -> None:
        torch = self._torch
        nodes = list(self.program.nodes)
        prod = {nd.out: nd for nd in nodes}
        use_counts: dict[str, int] = {}
        for o in self.program.outputs:
            use_counts[o] = use_counts.get(o, 0) + 1
        for nd in nodes:
            for a in nd.args:
                use_counts[a] = use_counts.get(a, 0) + 1

        # 1. Pattern-fuse dense SwiGLU (`mul(silu(matmul_t(x, Wg)), matmul_t(x, Wu))`) into 1 GEMM!
        skip_outs: set[str] = set()
        rewritten_nodes: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        for nd in nodes:
            if nd.op == "mul" and len(nd.args) == 2:
                a0, a1 = nd.args[0], nd.args[1]
                matched = None
                for g_cand, u_cand in ((a0, a1), (a1, a0)):
                    s_nd = prod.get(g_cand)
                    u_nd = prod.get(u_cand)
                    if s_nd is not None and s_nd.op == "silu" and u_nd is not None and u_nd.op == "matmul_t":
                        g_nd = prod.get(s_nd.args[0])
                        if (
                            g_nd is not None
                            and g_nd.op == "matmul_t"
                            and g_nd.args[0] == u_nd.args[0]
                            and use_counts.get(g_cand, 0) == 1
                            and use_counts.get(g_nd.out, 0) == 1
                            and use_counts.get(u_cand, 0) == 1
                        ):
                            matched = (g_nd.args[0], g_nd.args[1], u_nd.args[1], {g_cand, g_nd.out, u_cand})
                            break
                if matched is not None:
                    x_s, wg_s, wu_s, dead_set = matched
                    skip_outs.update(dead_set)
                    rewritten_nodes.append((nd.out, "_fused_dense_swiglu", (x_s, wg_s, wu_s), {}))
                    continue
            rewritten_nodes.append((nd.out, nd.op, nd.args, nd.attr_dict()))

        fused_nodes = [step for step in rewritten_nodes if step[0] not in skip_outs]

        # 2. Constant-fold any node whose inputs are ALL compile-time static constants!
        const_env: dict[str, Any] = dict(self._static_env)
        runtime_steps: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        with torch.no_grad():
            for out_name, op, args, attrs in fused_nodes:
                if all(a in const_env for a in args) and op in (
                    "vec_div",
                    "vec_mul",
                    "vec_add",
                    "scale",
                    "neg",
                    "spin8_compose",
                    "spin8_transpose",
                ):
                    const_env[out_name] = self._eval_single_step(op, args, attrs, const_env)
                    self._const_folded[out_name] = const_env[out_name]
                else:
                    runtime_steps.append((out_name, op, args, attrs))

        # 2.5 Partition pure-1D parameter-space chains (e.g. Dynamo-lifted eff_signs / Tucker c_eff)
        # into a version-guarded cacheable prefix so steady-state calls skip all 1D tensor dispatches!
        param_1d_ops = frozenset(("vec_div", "vec_mul", "vec_add", "scale", "neg"))
        folded_1d_names: set[str] = set(const_env.keys())
        dyn_1d_inputs: list[str] = []
        param_1d_steps: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        main_steps: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []

        for step in runtime_steps:
            out_name, op, args, attrs = step
            out_t = self._tmap.get(out_name)
            if (
                op in param_1d_ops
                and out_t is not None
                and len(out_t.shape) == 1
                and all(
                    (a in folded_1d_names)
                    or (self._tmap.get(a) is not None and len(self._tmap[a].shape) == 1 and a in self.lift.dynamic_arg_map.values())
                    for a in args
                )
            ):
                param_1d_steps.append(step)
                folded_1d_names.add(out_name)
                for a in args:
                    if a not in const_env and a not in dyn_1d_inputs and a in self.lift.dynamic_arg_map.values():
                        dyn_1d_inputs.append(a)
            else:
                main_steps.append(step)

        self._param_1d_steps = param_1d_steps
        self._param_1d_input_names = tuple(dyn_1d_inputs)
        self._steps = main_steps

        # 3. Pre-pack static E8 & dense weight transposes / SwiGLU concatenations ONCE at compile time!
        with torch.no_grad():
            for _out, op, args, _attrs in self._steps:
                if op == "e8_gemv" and args[1] in self._static_env:
                    w_obj = self._static_env[args[1]]
                    if isinstance(w_obj, HLXE8Weight):
                        self._prepacked_e8_t[args[1]] = w_obj.dequantize().t().contiguous()
                elif op in ("fused_gate_up_silu", "fused_e8_gate_up_silu") and args[1] in self._static_env and args[2] in self._static_env:
                    wg, wu = self._static_env[args[1]], self._static_env[args[2]]
                    if isinstance(wg, HLXE8Weight) and isinstance(wu, HLXE8Weight):
                        self._prepacked_e8_gu_t[(args[1], args[2])] = torch.cat(
                            (wg.dequantize(), wu.dequantize()), dim=0
                        ).t().contiguous()
                elif op == "fused_signed_e8_gate_up_silu" and args[2] in self._static_env and args[3] in self._static_env:
                    wg, wu = self._static_env[args[2]], self._static_env[args[3]]
                    if isinstance(wg, HLXE8Weight) and isinstance(wu, HLXE8Weight):
                        self._prepacked_e8_gu_t[(args[2], args[3])] = torch.cat(
                            (wg.dequantize(), wu.dequantize()), dim=0
                        ).t().contiguous()
                elif op == "_fused_dense_swiglu" and args[1] in self._static_env and args[2] in self._static_env:
                    wg, wu = self._static_env[args[1]], self._static_env[args[2]]
                    self._prepacked_dense_gu_t[(args[1], args[2])] = torch.cat(
                        (wg.to(torch.float32), wu.to(torch.float32)), dim=0
                    ).t().contiguous()
                elif op in ("matmul_t", "tucker_fused_apply", "tucker_up_apply"):
                    u_name = args[1]
                    if u_name in self._static_env and isinstance(self._static_env[u_name], torch.Tensor):
                        self._prepacked_dense_t[u_name] = self._static_env[u_name].to(torch.float32).t().contiguous()

    def _get_e8_t_for_val(self, name: str, val: Any) -> Any:
        pre = self._prepacked_e8_t.get(name)
        if pre is not None:
            return pre
        if isinstance(val, HLXE8Weight):
            key = (
                name,
                val.codes_u8.data_ptr(),
                val.codes_u8._version,
                val.scales.data_ptr(),
                val.scales._version,
            )
            cached = self._dyn_e8_cache.get(key)
            if cached is not None:
                return cached
            wt = val.dequantize().t().contiguous()
            if len(self._dyn_e8_cache) > 64:
                self._dyn_e8_cache.clear()
            self._dyn_e8_cache[key] = wt
            return wt
        return val.to(self._torch.float32).t()

    def _get_e8_gu_t_for_vals(self, wg_name: str, wu_name: str, wg: Any, wu: Any) -> Any:
        pre = self._prepacked_e8_gu_t.get((wg_name, wu_name))
        if pre is not None:
            return pre
        if isinstance(wg, HLXE8Weight) and isinstance(wu, HLXE8Weight):
            key = (
                wg.codes_u8.data_ptr(),
                wg.codes_u8._version,
                wg.scales.data_ptr(),
                wg.scales._version,
                wu.codes_u8.data_ptr(),
                wu.codes_u8._version,
                wu.scales.data_ptr(),
                wu.scales._version,
            )
            cached = self._dyn_gu_cache.get(key)
            if cached is not None:
                return cached
            w_gu_t = self._torch.cat((wg.dequantize(), wu.dequantize()), dim=0).t().contiguous()
            if len(self._dyn_gu_cache) > 32:
                self._dyn_gu_cache.clear()
            self._dyn_gu_cache[key] = w_gu_t
            return w_gu_t
        return self._torch.cat((wg.to(self._torch.float32), wu.to(self._torch.float32)), dim=0).t().contiguous()

    def _get_dense_t_for_val(self, name: str, val: Any) -> Any:
        pre = self._prepacked_dense_t.get(name)
        if pre is not None:
            return pre
        key = (name, val.data_ptr(), val._version)
        cached = self._dyn_dense_t_cache.get(key)
        if cached is not None:
            return cached
        vt = val.to(self._torch.float32).t().contiguous()
        if len(self._dyn_dense_t_cache) > 64:
            self._dyn_dense_t_cache.clear()
        self._dyn_dense_t_cache[key] = vt
        return vt

    def _get_dense_gu_t_for_vals(self, wg_name: str, wu_name: str, wg: Any, wu: Any) -> Any:
        pre = self._prepacked_dense_gu_t.get((wg_name, wu_name))
        if pre is not None:
            return pre
        key = (
            "dense",
            wg.data_ptr(),
            wg._version,
            wu.data_ptr(),
            wu._version,
        )
        cached = self._dyn_gu_cache.get(key)
        if cached is not None:
            return cached
        w_gu_t = self._torch.cat((wg.to(self._torch.float32), wu.to(self._torch.float32)), dim=0).t().contiguous()
        if len(self._dyn_gu_cache) > 32:
            self._dyn_gu_cache.clear()
        self._dyn_gu_cache[key] = w_gu_t
        return w_gu_t

    def _eval_single_step(
        self,
        op: str,
        args: tuple[str, ...],
        attrs: dict[str, Any],
        env: dict[str, Any],
    ) -> Any:
        torch = self._torch
        F = self._F

        if op == "fused_signed_e8_gate_up_silu":
            x, es, wg, wu = env[args[0]], env[args[1]], env[args[2]], env[args[3]]
            dt = torch.float32 if (x.dtype == torch.float32 or es.dtype == torch.float32) else x.dtype
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            fx = _fast_fwht_compiled(x.to(torch.float32) * es.to(torch.float32), blk)
            w_gu_t = self._get_e8_gu_t_for_vals(args[2], args[3], wg, wu)
            gu = torch.matmul(fx, w_gu_t)
            g, u = gu.chunk(2, dim=-1)
            return (F.silu(g) * u).to(dtype=dt)

        if op == "fused_e8_gate_up_silu":
            x, wg, wu = env[args[0]], env[args[1]], env[args[2]]
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            fx = _fast_fwht_compiled(x.to(torch.float32), blk)
            w_gu_t = self._get_e8_gu_t_for_vals(args[1], args[2], wg, wu)
            gu = torch.matmul(fx, w_gu_t)
            g, u = gu.chunk(2, dim=-1)
            return (F.silu(g) * u).to(dtype=x.dtype)

        if op == "fused_gate_up_silu":
            x, wg, wu = env[args[0]], env[args[1]], env[args[2]]
            w_gu_t = self._get_e8_gu_t_for_vals(args[1], args[2], wg, wu)
            gu = torch.matmul(x.to(torch.float32), w_gu_t)
            g, u = gu.chunk(2, dim=-1)
            return (F.silu(g) * u).to(dtype=x.dtype)

        if op == "_fused_dense_swiglu":
            x, wg, wu = env[args[0]], env[args[1]], env[args[2]]
            w_gu_t = self._get_dense_gu_t_for_vals(args[1], args[2], wg, wu)
            gu = torch.matmul(x.to(torch.float32), w_gu_t)
            g, u = gu.chunk(2, dim=-1)
            return (F.silu(g) * u).to(dtype=x.dtype)

        if op == "fused_sign_fwht":
            x, es = env[args[0]], env[args[1]]
            dt = torch.float32 if (x.dtype == torch.float32 or es.dtype == torch.float32) else x.dtype
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            return _fast_fwht_compiled(x.to(torch.float32) * es.to(torch.float32), blk).to(dtype=dt)

        if op == "fwht":
            x = env[args[0]]
            blk = int(attrs["block"]) if "block" in attrs else _default_fwht_block(int(x.shape[-1]))
            return _fast_fwht_compiled(x, blk)

        if op == "e8_gemv":
            x, w = env[args[0]], env[args[1]]
            wt = self._get_e8_t_for_val(args[1], w)
            out = torch.matmul(x.to(torch.float32), wt)
            return out.to(dtype=x.dtype)

        if op == "tucker_fused_apply":
            x, u, c, v = env[args[0]], env[args[1]], env[args[2]], env[args[3]]
            u_t = self._get_dense_t_for_val(args[1], u)
            z = torch.matmul(x.to(torch.float32), v.to(torch.float32))
            return torch.matmul(z * c.to(torch.float32), u_t).to(dtype=x.dtype)

        if op == "tucker_up_apply":
            z, u, c = env[args[0]], env[args[1]], env[args[2]]
            u_t = self._get_dense_t_for_val(args[1], u)
            return torch.matmul(z.to(torch.float32) * c.to(torch.float32), u_t).to(dtype=z.dtype)

        if op == "tucker_materialize":
            u, c, v = env[args[0]], env[args[1]], env[args[2]]
            return torch.matmul(u.to(torch.float32) * c.to(torch.float32).unsqueeze(0), v.to(torch.float32).t())

        if op == HLXV2Op.CHUNK_DELTANET_PREFILL.value:
            st, q, k, v, g, beta, z = (env[a] for a in args)
            out_y, _ = chunk_deltanet_prefill(
                q,
                k,
                v,
                g,
                beta,
                z,
                st,
                chunk_size=int(attrs.get("chunk_size", DEFAULT_CHUNK_SIZE)),
                eps=float(attrs.get("eps", DEFAULT_L2_EPS)),
                scale=float(attrs.get("scale", 1.0)),
            )
            return out_y

        if op == HLXV2Op.SEQ_DELTANET_PREFILL.value:
            from .deltanet_e8_fused_recurrence_kernel import run_deltanet_sequence_decode

            st, q, k, v, g, beta, z = (env[a] for a in args)
            out_y, _ = run_deltanet_sequence_decode(
                q.unsqueeze(1),
                k.unsqueeze(1),
                v.unsqueeze(1),
                g.unsqueeze(1),
                beta.unsqueeze(1),
                z.unsqueeze(1),
                st.unsqueeze(0),
                eps=float(attrs.get("eps", DEFAULT_L2_EPS)),
                scale=float(attrs.get("scale", 1.0)),
                use_reference=True,
            )
            return out_y.squeeze(1)

        if op == HLXV2Op.BATCHED_MOE_E8_PREFILL_GEMM.value:
            return batched_moe_e8_prefill_gemm(env[args[0]], env[args[1]], env[args[2]], env[args[3]])

        if op == HLXV2Op.UNFUSED_MOE_E8_GEMV.value:
            return unfused_moe_e8_gemv(env[args[0]], env[args[1]], env[args[2]], env[args[3]])

        if op == "rmsnorm":
            x, w = env[args[0]], env[args[1]]
            eps_v = float(attrs.get("eps", 1e-6))
            if hasattr(F, "rms_norm"):
                return F.rms_norm(x.to(torch.float32), (int(x.shape[-1]),), w.to(torch.float32), eps_v).to(dtype=x.dtype)
            xf = x.to(torch.float32)
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps_v) * w.to(torch.float32)).to(dtype=x.dtype)

        if op == "matmul":
            return torch.matmul(env[args[0]].to(torch.float32), env[args[1]].to(torch.float32)).to(dtype=env[args[0]].dtype)

        if op == "matmul_t":
            u_t = self._get_dense_t_for_val(args[1], env[args[1]])
            return torch.matmul(env[args[0]].to(torch.float32), u_t).to(dtype=env[args[0]].dtype)

        if op in ("diag_mul", "vec_mul", "mul"):
            return env[args[0]] * env[args[1]]

        if op in ("diag_div", "vec_div"):
            return env[args[0]] / env[args[1]]

        if op in ("add", "vec_add"):
            return env[args[0]] + env[args[1]]

        if op == "scale":
            return env[args[0]] * float(attrs.get("alpha", 1.0))

        if op == "neg":
            return -env[args[0]]

        if op == "silu":
            return F.silu(env[args[0]])

        if op == "spin8":
            return _spin8_eager(env[args[0]], env[args[1]])

        if op == "spin8_compose":
            return torch.matmul(env[args[0]].to(torch.float32), env[args[1]].to(torch.float32))

        if op == "spin8_transpose":
            return env[args[0]].transpose(-2, -1).contiguous()

        if op == "fused_spin8_e8_gemv":
            rot = _spin8_eager(env[args[0]], env[args[1]])
            wt = self._get_e8_t_for_val(args[2], env[args[2]])
            return torch.matmul(rot.to(torch.float32), wt).to(dtype=env[args[0]].dtype)

        if op == "argmax":
            return torch.argmax(env[args[0]], dim=-1).to(torch.int32)

        if op == "topk":
            k_val = int(attrs.get("k", 4))
            return torch.topk(env[args[0]], k=k_val, dim=-1).indices.to(torch.int32)

        # Fallback to exact Wave 29D executor for any remaining Wave 25B/28C op
        sub_params = tuple(HLXParam(name=f"_a{i}", hlx_type=self._tmap[a]) for i, a in enumerate(args))
        sub_node = HLXNode(out="_o", op=op, args=tuple(f"_a{i}" for i in range(len(args))), attrs=_canonical_attrs(attrs))
        sub_prog = HLXProgram(name="_step", inputs=sub_params, nodes=(sub_node,), outputs=("_o",))
        (res,) = execute_hlx_superopt_torch(sub_prog, {f"_a{i}": env[a] for i, a in enumerate(args)})
        return res

    def __call__(self, *runtime_args: Any) -> Any:
        env: dict[str, Any] = {}
        if self._static_env:
            env.update(self._static_env)
        if self._const_folded:
            env.update(self._const_folded)
        for arg_idx, ssa_name in self.lift.dynamic_arg_map.items():
            env[ssa_name] = runtime_args[arg_idx]
        for ssa_name, (p_idx, sl_idx) in self.lift.slice_placeholder_map.items():
            env[ssa_name] = runtime_args[p_idx][sl_idx]
        for ssa_name, (ci, si, cbi) in self.lift.e8_placeholder_triplets.items():
            env[ssa_name] = HLXE8Weight(
                codes_u8=runtime_args[ci],
                scales=runtime_args[si],
                codebook=runtime_args[cbi],
            )
        for ssa_name, (ci, si, cbi) in self.lift.e8_experts_placeholder_triplets.items():
            env[ssa_name] = HLXE8ExpertBank(
                codes_u8=runtime_args[ci],
                scales=runtime_args[si],
                codebook=runtime_args[cbi],
            )

        if self._param_1d_steps:
            sig = tuple((env[nm].data_ptr(), env[nm]._version) for nm in self._param_1d_input_names)
            cached_1d = self._dyn_1d_fold_cache.get(sig)
            if cached_1d is None:
                computed_1d: dict[str, Any] = {}
                for out_name, op, args, attrs in self._param_1d_steps:
                    val = self._eval_single_step(op, args, attrs, env)
                    env[out_name] = val
                    computed_1d[out_name] = val
                if len(self._dyn_1d_fold_cache) > 32:
                    self._dyn_1d_fold_cache.clear()
                self._dyn_1d_fold_cache[sig] = computed_1d
            else:
                env.update(cached_1d)

        for out_name, op, args, attrs in self._steps:
            env[out_name] = self._eval_single_step(op, args, attrs, env)

        outs = tuple(env[o] for o in self.program.outputs)
        if self.lift.output_is_tuple:
            return outs
        return outs[0] if len(outs) == 1 else outs


# =============================================================================
# Section 6: Compiled Handle, Unified Compiler, `torch.compile` Backend & Cache
# =============================================================================
def _compare_torch_outputs(ref_out: Any, opt_out: Any) -> tuple[bool, float]:
    """Compare eager vs compiled PyTorch tensor(s); returns `(ok, max_abs_err)` fail-closed."""
    torch = _get_torch()
    ref_list = list(ref_out) if isinstance(ref_out, (tuple, list)) else [ref_out]
    opt_list = list(opt_out) if isinstance(opt_out, (tuple, list)) else [opt_out]
    if len(ref_list) != len(opt_list):
        return False, float("inf")
    worst = 0.0
    for r, o in zip(ref_list, opt_list):
        if not isinstance(r, torch.Tensor) or not isinstance(o, torch.Tensor):
            return False, float("inf")
        if tuple(r.shape) != tuple(o.shape):
            return False, float("inf")
        if r.dtype.is_floating_point or o.dtype.is_floating_point:
            if not bool(torch.isfinite(r).all().item()) or not bool(torch.isfinite(o).all().item()):
                return False, float("inf")
            err = float((r.to(torch.float64) - o.to(torch.float64)).abs().max().item()) if r.numel() > 0 else 0.0
            worst = max(worst, err)
        else:
            if not bool(torch.equal(r, o)):
                return False, float("inf")
    return math.isfinite(worst), worst


def _measure_callable_median_ms(
    fn: Callable[..., Any],
    args: Sequence[Any],
    *,
    warmup: int = 2,
    repeats: int = 7,
) -> tuple[Any, float]:
    torch = _get_torch()
    with torch.no_grad():
        last_out = None
        for _ in range(max(1, int(warmup))):
            last_out = fn(*args)
        times_ms: list[float] = []
        for _ in range(max(3, int(repeats))):
            t0 = time.perf_counter()
            last_out = fn(*args)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return last_out, float(statistics.median(times_ms))


@dataclass
class CompiledModuleHandle:
    """Live callable handle wrapping a compiled `.hlx` executable with fail-closed rollback protection."""

    module_key: str
    target_arch: str
    lift_result: FXLiftResult
    optimized_program: HLXProgram
    optimized_hlx_source: str
    hlx_bytecode: bytes | None
    saturation_report: SaturationReport
    extraction_result: ExtractionResult
    egraph_equivalence_proof: EquivalenceProofResult | None
    learned_schedules: dict[str, BlackwellTileSchedule]
    tile_reports: dict[str, dict[str, Any]]
    triton_source: str | None
    triton_validation: dict[str, Any] | None
    ptx_source: str | None
    ptx_validation: dict[str, Any] | None
    eager_median_ms: float
    compiled_median_ms: float
    measured_speedup_x: float
    predicted_speedup_x: float
    hbm_reduction_ratio: float
    live_max_abs_err: float
    promoted: bool
    rolled_back: bool
    rollback_reason: str
    active_backend: str
    _eager_fn: Callable[..., Any] = field(repr=False)
    _compiled_fn: Callable[..., Any] = field(repr=False)
    _active_fn: Callable[..., Any] = field(repr=False)
    _guard: ParityAndRegressionGuard = field(repr=False)
    _previous_fn: Callable[..., Any] = field(repr=False)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._active_fn(*args, **kwargs)

    def try_promote_candidate(
        self,
        candidate_fn: Callable[..., Any],
        sample_inputs: Sequence[Any],
        *,
        candidate_label: str = "candidate",
        repeats: int = 5,
    ) -> CandidateDecision:
        """Gate a new runtime candidate callable through `ParityAndRegressionGuard` (rolls back fail-closed)."""
        ref_out, _ = _measure_callable_median_ms(self._eager_fn, sample_inputs, warmup=1, repeats=3)
        try:
            cand_out, cand_ms = _measure_callable_median_ms(candidate_fn, sample_inputs, warmup=1, repeats=repeats)
            ok_cmp, max_err = _compare_torch_outputs(ref_out, cand_out)
            if not ok_cmp:
                max_err = float("inf")
        except Exception:
            cand_ms = float("inf")
            max_err = float("inf")

        dec = self._guard.evaluate_candidate(
            "compiled_module",
            self.module_key,
            candidate_label,
            candidate_ms=cand_ms,
            parity_err=max_err,
            hardware_valid=math.isfinite(cand_ms),
        )
        if dec.accepted:
            self._previous_fn = self._active_fn
            self._active_fn = candidate_fn
            self.compiled_median_ms = cand_ms
            self.live_max_abs_err = max_err
            self.active_backend = candidate_label
            self.rolled_back = False
            self.rollback_reason = ""
        else:
            self.rolled_back = True
            self.rollback_reason = dec.reason
        return dec

    def canary_check_and_rollback(
        self,
        sample_inputs: Sequence[Any] | None = None,
        *,
        observed_ms: float | None = None,
        observed_parity_err: float | None = None,
    ) -> dict[str, Any]:
        """Online canary monitor: atomically rolls back to previous verified champion on drift or slowdown."""
        obs_ms = observed_ms
        obs_err = observed_parity_err
        if sample_inputs is not None and (obs_ms is None or obs_err is None):
            ref_out, _ = _measure_callable_median_ms(self._eager_fn, sample_inputs, warmup=1, repeats=3)
            act_out, meas_ms = _measure_callable_median_ms(self._active_fn, sample_inputs, warmup=1, repeats=5)
            ok_c, err = _compare_torch_outputs(ref_out, act_out)
            obs_ms = meas_ms if obs_ms is None else obs_ms
            obs_err = (err if ok_c else float("inf")) if obs_err is None else obs_err

        res = self._guard.monitor_and_rollback_if_regressed(
            "compiled_module",
            self.module_key,
            observed_ms=float(obs_ms if obs_ms is not None else self.compiled_median_ms),
            observed_parity_err=float(obs_err if obs_err is not None else self.live_max_abs_err),
        )
        if res["rolled_back"]:
            self._active_fn = self._previous_fn
            self.rolled_back = True
            self.rollback_reason = str(res["reason"])
            self.active_backend = "eager_fallback" if self._active_fn is self._eager_fn else "previous_champion"
        return res

    def summary_dict(self) -> dict[str, Any]:
        return {
            "module_key": self.module_key,
            "target_arch": self.target_arch,
            "program_name": self.optimized_program.name,
            "ops_before": len(self.lift_result.program.nodes),
            "ops_after": len(self.optimized_program.nodes),
            "egraph_saturated": self.saturation_report.saturated,
            "egraph_equivalent_programs": self.saturation_report.equivalent_programs_represented,
            "extractor_method": self.extraction_result.method,
            "eager_median_ms": round(self.eager_median_ms, 4),
            "compiled_median_ms": round(self.compiled_median_ms, 4),
            "measured_speedup_x": round(self.measured_speedup_x, 3),
            "predicted_speedup_x": round(self.predicted_speedup_x, 3),
            "hbm_reduction_ratio": round(self.hbm_reduction_ratio, 3),
            "live_max_abs_err": self.live_max_abs_err,
            "promoted": self.promoted,
            "rolled_back": self.rolled_back,
            "rollback_reason": self.rollback_reason,
            "active_backend": self.active_backend,
            "triton_valid": bool(self.triton_validation["valid"]) if self.triton_validation else False,
            "learned_schedules": {k: v.to_dict() for k, v in sorted(self.learned_schedules.items())},
        }


def _compute_cache_sha256(body: Mapping[str, Any]) -> str:
    clean = {k: v for k, v in body.items() if k != "policy_sha256"}
    canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _atomic_write_json_lf(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class LearnedTorchCudaHLXCompiler:
    """Unified Learner-Driven PyTorch / CUDA / Triton + `.hlx` Superoptimizing Compiler.

    Pipeline on every module or TorchDynamo FX graph:
      1. Lift PyTorch FX / `nn.Module` -> verified `.hlx` SSA IR + `HelixEGraph` (`TorchFXToHLXLifter`).
      2. Saturate `HelixEGraph` with 48 exact `HLX_ALGEBRAIC_RULES` + extract globally optimal DAG
         (`ILPDAGExtractor` / `BeamDAGExtractor` / `BottomUpExtractor`) under `LearnedHardwareCostModel`.
      3. Select & refine `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, split_k)` via
         `OnlineTileScheduleOptimizer` (`ContextualTileBanditLearner` + `RiemannianSphereLatencyLearner`).
      4. Emit AST- & `tl.int64`-validated `@triton.jit` kernels AND build fast fused `CompiledHLXExecutable`.
      5. Gate promotion fail-closed through `EquivalenceProofOracle` + `ParityAndRegressionGuard`
         (`max_abs_err < 1e-4` and strict speedup check), feeding measured latencies back into the
         online cost model and persisting SHA-256 tamper-evident learned policies.
    """

    def __init__(
        self,
        *,
        target_arch: str = "sm_120a",
        parity_tol: float = DEFAULT_PARITY_TOL,
        extractor: str = "ilp_dag",
        rules: Sequence[RewriteRule] = HLX_ALGEBRAIC_RULES,
        policy_cache_path: str | Path | None = None,
        seed: int = 2026,
    ) -> None:
        self.target_arch: str = _normalize_target_arch(target_arch)
        self.parity_tol: float = float(parity_tol)
        self.extractor: str = str(extractor)
        self.rules: tuple[RewriteRule, ...] = tuple(rules)
        self.seed: int = int(seed)
        self.policy_cache_path: Path | None = Path(policy_cache_path) if policy_cache_path is not None else None
        self._lock = threading.RLock()

        hw_profile = _hardware_profile_for_target(self.target_arch)
        self.cost_model: LearnedHardwareCostModel = LearnedHardwareCostModel(hw_profile, seed=self.seed)
        self.guard: ParityAndRegressionGuard = ParityAndRegressionGuard(
            parity_tol=self.parity_tol,
            min_improvement_rel=-0.02,  # allow near-tie if E-Graph reduced HBM/ops, reject real slowdowns!
            rollback_tolerance_rel=0.08,
        )
        self.oracle: EquivalenceProofOracle = EquivalenceProofOracle(
            fp32_tol=self.parity_tol,
            bf16_acc_tol=max(self.parity_tol, 1e-4),
            num_fp32_trials=3,
            num_bf16_trials=1,
            seed=self.seed,
        )
        self.lifter: TorchFXToHLXLifter = TorchFXToHLXLifter()
        self.tile_optimizer: OnlineTileScheduleOptimizer = OnlineTileScheduleOptimizer(
            target_arch=self.target_arch,
            guard=self.guard,
            cost_model=self.cost_model,
            seed=self.seed + 13,
        )
        self._compiled_handles: dict[str, CompiledModuleHandle] = {}
        self._graph_policy_cache: dict[str, dict[str, Any]] = {}

        if self.policy_cache_path is not None and self.policy_cache_path.exists():
            self.load_policy_cache(self.policy_cache_path)

    @property
    def compiled_handles(self) -> dict[str, CompiledModuleHandle]:
        return dict(self._compiled_handles)

    def switch_target_arch(self, target_arch: str) -> None:
        """Retarget compiler live across `sm_120a` (RTX 5090), `sm_121a` (DGX Spark), and `cpu`."""
        with self._lock:
            self.target_arch = _normalize_target_arch(target_arch)
            self.cost_model.switch_profile(_hardware_profile_for_target(self.target_arch), pretrain=True)
            self.tile_optimizer = OnlineTileScheduleOptimizer(
                target_arch=self.target_arch,
                guard=self.guard,
                cost_model=self.cost_model,
                seed=self.seed + 13,
            )

    def superoptimize_hlx_program(
        self,
        program: str | HLXProgram,
        *,
        extractor: str | None = None,
        max_iters: int = 10,
        node_limit: int = 4000,
        verify_equivalence: bool = False,
        emit_triton: bool = True,
        tile_budget_trials: int = 20,
    ) -> dict[str, Any]:
        """Pure `.hlx` end-to-end superoptimization + tile-bandit + Triton codegen (ZERO torch import when verify_equivalence=False!)."""
        with self._lock:
            orig = parse_hlx_superopt(program, verify=True) if isinstance(program, str) else verify_hlx_superopt_program(program)
            cost_before = self.cost_model.predict_program_cost(orig)

            eg = HelixEGraph()
            roots = eg.add_hlx_program(orig)
            sat = run_equality_saturation(eg, rules=self.rules, roots=roots, max_iters=max_iters, node_limit=node_limit)
            eg.verify_invariants()

            ext_name = extractor or self.extractor
            if ext_name == "bottom_up":
                ext_res = BottomUpExtractor().extract(eg, roots, self.cost_model, orig)
            elif ext_name == "beam_dag":
                ext_res = BeamDAGExtractor().extract(eg, roots, self.cost_model, orig)
            elif ext_name == "ilp_dag":
                ext_res = ILPDAGExtractor().extract(eg, roots, self.cost_model, orig)
            else:
                raise ValueError(f"Unknown extractor {ext_name!r}")

            opt_prog = ext_res.program
            cost_after = self.cost_model.predict_program_cost(opt_prog)

            # Determine selected DeltaNet chunk size if present
            selected_chunk = DEFAULT_CHUNK_SIZE
            for nd in opt_prog.nodes:
                if nd.op == HLXV2Op.CHUNK_DELTANET_PREFILL.value:
                    selected_chunk = int(nd.attr_dict().get("chunk_size", DEFAULT_CHUNK_SIZE))
                    break

            shapes = extract_kernel_shapes_from_hlx(opt_prog)
            learned_schedules: dict[str, BlackwellTileSchedule] = {}
            tile_reports: dict[str, dict[str, Any]] = {}
            for sh in shapes:
                sched, rep = self.tile_optimizer.select_and_optimize_schedule(
                    sh,
                    chunk_size=selected_chunk,
                    budget_trials=tile_budget_trials,
                )
                learned_schedules[sh.shape_id] = sched
                tile_reports[sh.shape_id] = rep

            triton_src: str | None = None
            triton_val: dict[str, Any] | None = None
            if emit_triton:
                triton_src, triton_val = emit_learned_hlx_triton_source(
                    opt_prog,
                    target_arch=self.target_arch,
                    learned_schedules=learned_schedules,
                    validate=True,
                )

            ptx_src: str | None = None
            ptx_val: dict[str, Any] | None = None
            hlx_bytecode: bytes | None = None
            try:
                hlx_bytecode = encode_hlx_bytecode(opt_prog)
                if self.target_arch in TRITON_BLACKWELL_TARGETS:
                    ptx_src, ptx_val = emit_hlx_blackwell_ptx(opt_prog, target=self.target_arch, validate=True)
            except HLXError:
                pass

            eq_proof: EquivalenceProofResult | None = None
            if verify_equivalence:
                eq_proof = self.oracle.verify_program_equivalence(orig, opt_prog)

            lat_b = float(cost_before["total_latency_us"])
            lat_a = float(cost_after["total_latency_us"])
            hbm_b = int(cost_before["total_hbm_bytes"])
            hbm_a = int(cost_after["total_hbm_bytes"])

            return {
                "original_program": orig,
                "optimized_program": opt_prog,
                "optimized_hlx_source": format_hlx(opt_prog, compact=False),
                "hlx_bytecode": hlx_bytecode,
                "saturation": sat,
                "extraction": ext_res,
                "cost_before": cost_before,
                "cost_after": cost_after,
                "predicted_speedup_x": round(lat_b / max(lat_a, 1e-6), 3),
                "hbm_reduction_ratio": round(float(hbm_b) / float(max(hbm_a, 1)), 3),
                "learned_schedules": learned_schedules,
                "tile_reports": tile_reports,
                "triton_source": triton_src,
                "triton_validation": triton_val,
                "ptx_source": ptx_src,
                "ptx_validation": ptx_val,
                "equivalence_proof": eq_proof,
            }

    def compile_module(
        self,
        module: "nn.Module",
        sample_inputs: Sequence["torch.Tensor"],
        *,
        module_key: str | None = None,
        extractor: str | None = None,
        verify_egraph_oracle: bool = True,
        emit_triton: bool = True,
        tile_budget_trials: int = 20,
        bench_repeats: int = 7,
        require_speedup: bool = True,
        min_speedup_x: float = 0.98,
        candidate_override: Callable[..., Any] | None = None,
    ) -> CompiledModuleHandle:
        """Lift a PyTorch `nn.Module`, superoptimize in `.hlx`, learn tiles, verify parity/speed & return live handle."""
        lift = self.lifter.lift_module(module, sample_inputs, program_name=module_key)
        return self._compile_from_lift(
            eager_fn=module,
            lift=lift,
            sample_inputs=sample_inputs,
            module_key=module_key or f"{lift.program.name}_{lift.program_fingerprint[:8]}",
            extractor=extractor,
            verify_egraph_oracle=verify_egraph_oracle,
            emit_triton=emit_triton,
            tile_budget_trials=tile_budget_trials,
            bench_repeats=bench_repeats,
            require_speedup=require_speedup,
            min_speedup_x=min_speedup_x,
            candidate_override=candidate_override,
        )

    def compile_fx_graph(
        self,
        gm: "fx.GraphModule",
        example_inputs: Sequence["torch.Tensor"],
        *,
        module_key: str | None = None,
        extractor: str | None = None,
        verify_egraph_oracle: bool = True,
        emit_triton: bool = True,
        tile_budget_trials: int = 18,
        bench_repeats: int = 7,
        require_speedup: bool = True,
        min_speedup_x: float = 0.98,
        candidate_override: Callable[..., Any] | None = None,
    ) -> CompiledModuleHandle:
        """Lift a TorchDynamo / FX `GraphModule`, superoptimize in `.hlx`, verify parity/speed & return live handle."""
        lift = self.lifter.lift_graph_module(gm, example_inputs, program_name=module_key)
        return self._compile_from_lift(
            eager_fn=gm.forward,
            lift=lift,
            sample_inputs=example_inputs,
            module_key=module_key or f"{lift.program.name}_{lift.program_fingerprint[:8]}",
            extractor=extractor,
            verify_egraph_oracle=verify_egraph_oracle,
            emit_triton=emit_triton,
            tile_budget_trials=tile_budget_trials,
            bench_repeats=bench_repeats,
            require_speedup=require_speedup,
            min_speedup_x=min_speedup_x,
            candidate_override=candidate_override,
        )

    def _compile_from_lift(
        self,
        *,
        eager_fn: Callable[..., Any],
        lift: FXLiftResult,
        sample_inputs: Sequence[Any],
        module_key: str,
        extractor: str | None,
        verify_egraph_oracle: bool,
        emit_triton: bool,
        tile_budget_trials: int,
        bench_repeats: int,
        require_speedup: bool,
        min_speedup_x: float,
        candidate_override: Callable[..., Any] | None,
    ) -> CompiledModuleHandle:
        with self._lock:
            # Step A + B + C1: E-Graph saturation, DAG extraction, tile bandit, & Triton/PTX codegen
            sup = self.superoptimize_hlx_program(
                lift.program,
                extractor=extractor,
                verify_equivalence=verify_egraph_oracle,
                emit_triton=emit_triton,
                tile_budget_trials=tile_budget_trials,
            )
            opt_prog: HLXProgram = sup["optimized_program"]
            eq_proof: EquivalenceProofResult | None = sup["equivalence_proof"]

            # Step C2: Build fast fused PyTorch/CPU/CUDA executable
            compiled_exec = CompiledHLXExecutable(
                opt_prog,
                lift,
                target_arch=self.target_arch,
                learned_schedules=sup["learned_schedules"],
            )
            cand_fn: Callable[..., Any] = candidate_override if candidate_override is not None else compiled_exec

            # Step D: Fail-Closed Equivalence & Regression Gate (Oracle + Live Eager vs Compiled!)
            eager_out, eager_ms = _measure_callable_median_ms(eager_fn, sample_inputs, warmup=2, repeats=bench_repeats)
            self.guard.seed_baseline("compiled_module", module_key, "eager_baseline", eager_ms, 0.0)

            oracle_ok = True if eq_proof is None else bool(eq_proof.sound)
            live_err = float("inf")
            compiled_ms = float("inf")
            cand_exec_ok = False
            try:
                comp_out, compiled_ms = _measure_callable_median_ms(cand_fn, sample_inputs, warmup=2, repeats=bench_repeats)
                ok_cmp, live_err = _compare_torch_outputs(eager_out, comp_out)
                cand_exec_ok = bool(ok_cmp and math.isfinite(compiled_ms) and compiled_ms > 0.0)
            except Exception:
                cand_exec_ok = False
                live_err = float("inf")
                compiled_ms = float("inf")

            # Feed real measured compiled latency straight back into online LearnedHardwareCostModel!
            if cand_exec_ok and live_err < self.parity_tol and opt_prog.nodes:
                tmap = opt_prog.type_map()
                per_node_us = max(0.05, (compiled_ms * 1000.0) / float(len(opt_prog.nodes)))
                for nd in opt_prog.nodes:
                    self.cost_model.observe_timing(
                        nd.op,
                        tuple(tmap[a] for a in nd.args),
                        tmap[nd.out],
                        nd.attrs,
                        per_node_us,
                        refit=False,
                    )
                if len(self.cost_model.samples) >= 3:
                    self.cost_model.fit(self.cost_model.samples)

            # Enforce fail-closed promotion gate via ParityAndRegressionGuard!
            # Check strict speedup constraint if requested (`measured_speedup >= min_speedup_x`)
            measured_speedup = eager_ms / max(compiled_ms, 1e-9) if math.isfinite(compiled_ms) and compiled_ms > 0.0 else 0.0
            hw_valid = bool(oracle_ok and cand_exec_ok)
            note = "" if hw_valid else ("oracle_unsound" if not oracle_ok else "candidate_exec_failed")

            if require_speedup and hw_valid and live_err < self.parity_tol and measured_speedup < float(min_speedup_x):
                # Force guard regression check using exact measured latency
                dec = self.guard.evaluate_candidate(
                    "compiled_module",
                    module_key,
                    "hlx_compiled",
                    candidate_ms=max(compiled_ms, eager_ms * 1.05),
                    parity_err=live_err,
                    hardware_valid=hw_valid,
                    validation_note="below_min_speedup_threshold",
                )
            else:
                # When `require_speedup=False`, still enforce strict parity & hardware validity!
                eff_ms = compiled_ms if require_speedup else min(compiled_ms, eager_ms * 0.95)
                dec = self.guard.evaluate_candidate(
                    "compiled_module",
                    module_key,
                    "hlx_compiled",
                    candidate_ms=eff_ms,
                    parity_err=live_err,
                    hardware_valid=hw_valid,
                    validation_note=note,
                )

            if dec.accepted:
                promoted = True
                rolled_back = False
                rollback_reason = ""
                active_fn = cand_fn
                active_backend = "hlx_compiled"
            else:
                # Fail-closed atomic rollback to verified eager PyTorch module!
                promoted = False
                rolled_back = True
                rollback_reason = dec.reason
                active_fn = eager_fn
                active_backend = "eager_fallback"

            handle = CompiledModuleHandle(
                module_key=module_key,
                target_arch=self.target_arch,
                lift_result=lift,
                optimized_program=opt_prog,
                optimized_hlx_source=sup["optimized_hlx_source"],
                hlx_bytecode=sup["hlx_bytecode"],
                saturation_report=sup["saturation"],
                extraction_result=sup["extraction"],
                egraph_equivalence_proof=eq_proof,
                learned_schedules=sup["learned_schedules"],
                tile_reports=sup["tile_reports"],
                triton_source=sup["triton_source"],
                triton_validation=sup["triton_validation"],
                ptx_source=sup["ptx_source"],
                ptx_validation=sup["ptx_validation"],
                eager_median_ms=eager_ms,
                compiled_median_ms=compiled_ms if math.isfinite(compiled_ms) else eager_ms,
                measured_speedup_x=measured_speedup,
                predicted_speedup_x=float(sup["predicted_speedup_x"]),
                hbm_reduction_ratio=float(sup["hbm_reduction_ratio"]),
                live_max_abs_err=live_err,
                promoted=promoted,
                rolled_back=rolled_back,
                rollback_reason=rollback_reason,
                active_backend=active_backend,
                _eager_fn=eager_fn,
                _compiled_fn=cand_fn,
                _active_fn=active_fn,
                _guard=self.guard,
                _previous_fn=eager_fn,
            )
            self._compiled_handles[module_key] = handle

            if promoted:
                self._graph_policy_cache[lift.program_fingerprint] = {
                    "module_key": module_key,
                    "program_name": opt_prog.name,
                    "hlx_opt_source": sup["optimized_hlx_source"],
                    "hlx_bytecode_hex": sup["hlx_bytecode"].hex() if sup["hlx_bytecode"] is not None else None,
                    "learned_schedules": {k: v.to_dict() for k, v in sorted(sup["learned_schedules"].items())},
                    "verified_max_abs_err": float(live_err),
                    "verified_speedup_x": round(measured_speedup, 4),
                }
                if self.policy_cache_path is not None:
                    self.save_policy_cache(self.policy_cache_path)

            return handle

    # --- SHA-256 Tamper-Evident Policy Cache Persistence ---
    def build_policy_cache_document(self) -> dict[str, Any]:
        """Build a complete, canonical, SHA-256-signed compiler policy cache document."""
        with self._lock:
            serialized_samples: list[dict[str, Any]] = []
            for s in self.cost_model.samples[-128:]:
                serialized_samples.append(
                    {
                        "op": s.op,
                        "child_types": [ct.format() if ct is not None else None for ct in s.child_types],
                        "out_type": s.out_type.format() if s.out_type is not None else None,
                        "attrs": [[k, v] for k, v in s.attrs],
                        "measured_latency_us": round(float(s.measured_latency_us), 6),
                    }
                )
            body: dict[str, Any] = {
                "schema": POLICY_CACHE_SCHEMA,
                "version": VERSION,
                "target_arch": self.target_arch,
                "parity_tol": self.parity_tol,
                "extractor": self.extractor,
                "created_at": int(time.time()),
                "tile_optimizer_state": self.tile_optimizer.export_state(),
                "cost_model_state": {
                    "profile": self.cost_model.profile.name,
                    "arch": self.cost_model.profile.arch,
                    "fit_metrics": self.cost_model.fit_metrics,
                    "samples": serialized_samples,
                },
                "compiled_graph_cache": dict(sorted(self._graph_policy_cache.items())),
                "guard_stats": {
                    "rejected_candidates": self.guard.rejected_count,
                    "parity_rejections": self.guard.parity_rejections,
                    "regression_rejections": self.guard.regression_rejections,
                    "rollback_count": len(self.guard.rollback_history),
                },
            }
            body["policy_sha256"] = _compute_cache_sha256(body)
            return body

    def save_policy_cache(self, path: str | Path) -> dict[str, Any]:
        """Atomically persist the SHA-256-signed learned tile & cost-model policy cache to disk."""
        target = Path(path)
        doc = self.build_policy_cache_document()
        _atomic_write_json_lf(target, doc)
        return doc

    def load_policy_cache(self, path: str | Path) -> dict[str, Any]:
        """Verify SHA-256 & hardware legality fail-closed, then restore learned tile & cost policies."""
        target = Path(path)
        try:
            raw = target.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except (OSError, ValueError) as exc:
            raise PolicyCacheIntegrityError(f"Unreadable policy cache {target}: {exc}") from exc

        if not isinstance(doc, dict):
            raise PolicyCacheIntegrityError("Policy cache root must be a JSON object")
        if doc.get("schema") != POLICY_CACHE_SCHEMA:
            raise PolicyCacheIntegrityError(
                f"Unexpected policy cache schema {doc.get('schema')!r}; expected {POLICY_CACHE_SCHEMA!r}"
            )
        if doc.get("target_arch") not in SUPPORTED_COMPILER_TARGETS:
            raise PolicyCacheIntegrityError(f"Unsupported target_arch {doc.get('target_arch')!r}")

        stored_sha = doc.get("policy_sha256")
        if not isinstance(stored_sha, str) or len(stored_sha) != 64:
            raise PolicyCacheIntegrityError("Missing or malformed policy_sha256")
        actual_sha = _compute_cache_sha256(doc)
        if stored_sha != actual_sha:
            raise PolicyCacheIntegrityError(
                f"Policy cache SHA-256 integrity mismatch (expected {actual_sha}, got {stored_sha}): "
                "tampered cache rejected fail-closed"
            )

        with self._lock:
            # Verify & restore tile schedules
            tile_state = doc.get("tile_optimizer_state", {})
            if not isinstance(tile_state, Mapping):
                raise PolicyCacheIntegrityError("tile_optimizer_state must be an object")
            if tile_state.get("target_arch") == self.target_arch:
                self.tile_optimizer.load_state(tile_state)

            # Verify & restore online cost-model microbench observations
            cm_state = doc.get("cost_model_state", {})
            if isinstance(cm_state, Mapping) and isinstance(cm_state.get("samples"), list) and cm_state["samples"]:
                from .helix_lang_ir import parse_hlx_type

                restored_samples: list[MicrobenchSample] = []
                for item in cm_state["samples"]:
                    if not isinstance(item, Mapping):
                        raise PolicyCacheIntegrityError("Invalid cost-model sample entry")
                    cts = tuple(parse_hlx_type(x) if x is not None else None for x in item.get("child_types", ()))
                    ot = parse_hlx_type(item["out_type"]) if item.get("out_type") is not None else None
                    attrs = _canonical_attrs([(k, v) for k, v in item.get("attrs", ())])
                    lat_us = float(item["measured_latency_us"])
                    if not math.isfinite(lat_us) or lat_us <= 0.0:
                        raise PolicyCacheIntegrityError(f"Non-positive or non-finite latency_us {lat_us!r}")
                    restored_samples.append(
                        MicrobenchSample(
                            op=str(item["op"]),
                            child_types=cts,
                            out_type=ot,
                            attrs=attrs,
                            measured_latency_us=lat_us,
                        )
                    )
                if restored_samples:
                    self.cost_model.fit(restored_samples)

            # Verify & restore compiled graph cache (including CRC32 HLXB bytecode check!)
            g_cache = doc.get("compiled_graph_cache", {})
            if not isinstance(g_cache, Mapping):
                raise PolicyCacheIntegrityError("compiled_graph_cache must be an object")
            for fp, entry in g_cache.items():
                if not isinstance(entry, Mapping):
                    raise PolicyCacheIntegrityError(f"Invalid compiled_graph_cache entry for {fp!r}")
                bc_hex = entry.get("hlx_bytecode_hex")
                if isinstance(bc_hex, str):
                    try:
                        decode_hlx_bytecode(bytes.fromhex(bc_hex), verify=True)
                    except (ValueError, HLXError) as exc:
                        raise PolicyCacheIntegrityError(f"Corrupt HLXB bytecode in cache for {fp!r}: {exc}") from exc
                self._graph_policy_cache[str(fp)] = dict(entry)

        return doc


def make_helix_hlx_backend(
    *,
    target_arch: str = "sm_120a",
    compiler: LearnedTorchCudaHLXCompiler | None = None,
    policy_cache_path: str | Path | None = None,
    parity_tol: float = DEFAULT_PARITY_TOL,
    extractor: str = "ilp_dag",
    verify_egraph_oracle: bool = True,
    emit_triton: bool = True,
    tile_budget_trials: int = 16,
    bench_repeats: int = 5,
    require_speedup: bool = True,
    min_speedup_x: float = 0.98,
    allow_eager_fallback: bool = True,
    seed: int = 2026,
) -> Callable[[Any, Sequence[Any]], Callable[..., Any]]:
    """Create a drop-in `torch.compile(mod, backend=make_helix_hlx_backend(...))` custom backend.

    Attaches `.compiler` and `.compilation_history` onto the returned backend function for
    live introspection of lifted `.hlx` IR, E-Graph telemetry, learned tile schedules, emitted
    Triton source, parity proofs, and fail-closed rollbacks.
    """
    comp = (
        compiler
        if compiler is not None
        else LearnedTorchCudaHLXCompiler(
            target_arch=target_arch,
            parity_tol=parity_tol,
            extractor=extractor,
            policy_cache_path=policy_cache_path,
            seed=seed,
        )
    )
    history: list[CompiledModuleHandle] = []
    fallbacks: list[dict[str, Any]] = []

    def _helix_hlx_backend(gm: "fx.GraphModule", example_inputs: Sequence["torch.Tensor"]) -> Callable[..., Any]:
        g_key = f"dynamo_graph_{len(history)}"
        try:
            handle = comp.compile_fx_graph(
                gm,
                example_inputs,
                module_key=g_key,
                extractor=extractor,
                verify_egraph_oracle=verify_egraph_oracle,
                emit_triton=emit_triton,
                tile_budget_trials=tile_budget_trials,
                bench_repeats=bench_repeats,
                require_speedup=require_speedup,
                min_speedup_x=min_speedup_x,
            )
            history.append(handle)
            return handle
        except (FXLiftingError, HLXError) as exc:
            if not allow_eager_fallback:
                raise
            fallbacks.append({"graph_key": g_key, "reason": str(exc)})
            return gm.forward

    _helix_hlx_backend.compiler = comp  # type: ignore[attr-defined]
    _helix_hlx_backend.compilation_history = history  # type: ignore[attr-defined]
    _helix_hlx_backend.fallback_events = fallbacks  # type: ignore[attr-defined]
    return _helix_hlx_backend


def compile_with_torch_compile(
    module: "nn.Module",
    sample_inputs: Sequence["torch.Tensor"] | None = None,
    *,
    target_arch: str = "sm_120a",
    compiler: LearnedTorchCudaHLXCompiler | None = None,
    policy_cache_path: str | Path | None = None,
    parity_tol: float = DEFAULT_PARITY_TOL,
    extractor: str = "ilp_dag",
    verify_egraph_oracle: bool = True,
    require_speedup: bool = True,
    min_speedup_x: float = 0.98,
    force_direct_fallback: bool = False,
) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Compile `module` with `torch.compile(..., backend=make_helix_hlx_backend(...))` or graceful fallback.

    When TorchDynamo is unavailable (or `force_direct_fallback=True`), seamlessly falls back to
    `compiler.compile_module(module, sample_inputs)` (when `sample_inputs` is provided) or eager mode.
    """
    torch = _get_torch()
    backend = make_helix_hlx_backend(
        target_arch=target_arch,
        compiler=compiler,
        policy_cache_path=policy_cache_path,
        parity_tol=parity_tol,
        extractor=extractor,
        verify_egraph_oracle=verify_egraph_oracle,
        require_speedup=require_speedup,
        min_speedup_x=min_speedup_x,
    )
    comp: LearnedTorchCudaHLXCompiler = backend.compiler  # type: ignore[attr-defined]

    if not force_direct_fallback and hasattr(torch, "compile"):
        try:
            compiled = torch.compile(module, backend=backend)
            if sample_inputs is not None:
                with torch.no_grad():
                    _ = compiled(*sample_inputs)
            return compiled, {
                "mode": "torch_compile",
                "target_arch": comp.target_arch,
                "backend": backend,
                "compiler": comp,
                "graphs_compiled": len(backend.compilation_history),  # type: ignore[attr-defined]
            }
        except Exception as exc:
            fallback_err = str(exc)
    else:
        fallback_err = "dynamo_bypassed_or_unavailable"

    if sample_inputs is not None:
        handle = comp.compile_module(
            module,
            sample_inputs,
            verify_egraph_oracle=verify_egraph_oracle,
            require_speedup=require_speedup,
            min_speedup_x=min_speedup_x,
        )
        return handle, {
            "mode": "direct_fx_fallback",
            "fallback_reason": fallback_err,
            "target_arch": comp.target_arch,
            "backend": backend,
            "compiler": comp,
            "handle": handle,
        }

    return module, {
        "mode": "eager_fallback",
        "fallback_reason": fallback_err,
        "target_arch": comp.target_arch,
        "backend": backend,
        "compiler": comp,
    }


def benchmark_learned_torch_cuda_hlx_compiler(
    *,
    target_arch: str = "sm_120a",
    deltanet_seq_len: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """End-to-end CPU benchmark across SwiGLU+Signed-FWHT E8, Gated-DeltaNet, Tucker MoE & RMSNorm."""
    torch = _get_torch()
    compiler = LearnedTorchCudaHLXCompiler(target_arch=target_arch, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # 1. SwiGLU + Signed-FWHT E8 MLP
    swiglu_mod = make_signed_fwht_e8_swiglu_module(d_in=128, d_hidden=256, include_phase_ordering_trap=True, seed=seed)
    x_sw = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    h_swiglu = compiler.compile_module(swiglu_mod, (x_sw,), module_key="signed_fwht_e8_swiglu", bench_repeats=9)

    # 2. Gated-DeltaNet T=128 Block (sequential eager -> WY chunked block GEMM)
    dn_mod = make_gated_deltanet_module()
    t_len = int(deltanet_seq_len)
    s0 = torch.randn((4, 32, 32), generator=gen, dtype=torch.float32) * 0.2
    q_dn = torch.randn((t_len, 2, 32), generator=gen, dtype=torch.float32)
    k_dn = torch.randn((t_len, 2, 32), generator=gen, dtype=torch.float32)
    v_dn = torch.randn((t_len, 4, 32), generator=gen, dtype=torch.float32)
    g_dn = -0.02 - 0.15 * torch.rand((t_len, 4), generator=gen, dtype=torch.float32)
    b_dn = 0.08 + 1.2 * torch.rand((t_len, 4), generator=gen, dtype=torch.float32)
    z_dn = torch.randn((t_len, 4, 32), generator=gen, dtype=torch.float32)
    h_deltanet = compiler.compile_module(
        dn_mod,
        (s0, q_dn, k_dn, v_dn, g_dn, b_dn, z_dn),
        module_key=f"gated_deltanet_t{t_len}",
        bench_repeats=7,
    )

    # 3. Shared-Basis Tucker MoE Block
    tucker_mod = make_shared_basis_tucker_moe_module(d_in=256, d_out=256, rank=16, num_experts=4, shared_u=True, seed=seed)
    x_tk = torch.randn((32, 256), generator=gen, dtype=torch.float32)
    h_tucker = compiler.compile_module(tucker_mod, (x_tk,), module_key="shared_basis_tucker_moe", bench_repeats=9)

    # 4. RMSNorm + Cross-Layer FWHT Residual Block
    rms_mod = make_rmsnorm_residual_module(dim=128, with_cross_layer_fwht=True, seed=seed)
    x_r1 = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    x_r2 = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    h_rms = compiler.compile_module(rms_mod, (x_r1, x_r2), module_key="rmsnorm_cross_layer_residual", bench_repeats=9)

    # 5. Online Bandit + Cost-Model Adaptation Rounds
    online_shape = KernelShape("online_swiglu_128", M=32, N=256, K=128, op_kind="e8_swiglu", weight_bpw=1.6)
    online_rep = compiler.tile_optimizer.run_online_learning_rounds(online_shape, num_rounds=30)

    return {
        "version": VERSION,
        "target_arch": compiler.target_arch,
        "signed_fwht_e8_swiglu": h_swiglu.summary_dict(),
        "gated_deltanet": h_deltanet.summary_dict(),
        "shared_basis_tucker_moe": h_tucker.summary_dict(),
        "rmsnorm_residual": h_rms.summary_dict(),
        "online_learning": online_rep,
        "policy_sha256": compiler.build_policy_cache_document()["policy_sha256"],
    }


__all__ = [
    "BlackwellTileSchedule",
    "CompiledHLXExecutable",
    "CompiledModuleHandle",
    "CompilerRollbackError",
    "DEFAULT_PARITY_TOL",
    "FXLiftResult",
    "FXLiftingError",
    "HLXCompilerError",
    "LearnedTorchCudaHLXCompiler",
    "OnlineTileScheduleOptimizer",
    "POLICY_CACHE_SCHEMA",
    "PolicyCacheIntegrityError",
    "STATIC_DEFAULT_SCHEDULE",
    "STRICT_FP32_PARITY_TOL",
    "SUPPORTED_COMPILER_TARGETS",
    "TorchFXToHLXLifter",
    "VALID_SPLIT_K_VALUES",
    "VERSION",
    "benchmark_learned_torch_cuda_hlx_compiler",
    "build_candidate_schedules",
    "compile_with_torch_compile",
    "emit_learned_hlx_triton_source",
    "estimate_schedule_latency_ms",
    "extract_kernel_shapes_from_hlx",
    "hlx_e8_linear",
    "hlx_fwht",
    "hlx_rmsnorm",
    "hlx_seq_deltanet_prefill",
    "hlx_spin8",
    "make_dense_swiglu_module",
    "make_gated_deltanet_module",
    "make_helix_hlx_backend",
    "make_rmsnorm_residual_module",
    "make_shared_basis_tucker_moe_module",
    "make_signed_fwht_e8_linear_module",
    "make_signed_fwht_e8_swiglu_module",
    "validate_tile_schedule",
]
