"""Wave 41D: Exact Parallel Chunkwise WY-Representation GatedDeltaNet Prefill `.cubin`
Engine (`sm_120a` RTX 5090 + `sm_121a` DGX Spark, `0 B` Register Spill).

Smashes the serial token-by-token GatedDeltaNet prefill bottleneck across Qwen4's 30
`linear_attention` layers (`1,138 tok/s` -> `10,000+ tok/s` target) by converting the
exact sequential Gated-DeltaNet recurrence:

    S_t = g_t * S_{t-1} + beta_t * k_t (x) (v_t - g_t * S_{t-1}^T k_t)
    o_t = S_t^T q_t

where `g_t = exp(log_decay_t)` and cumulative log-decay `G_t = sum_{j<=t} log_decay_j`,
into an **EXACT** Chunkwise UT / Compact-WY factorization over chunks of length `C`
(`C = 64` on RTX 5090 `sm_120a`, `C = 32` on DGX Spark `sm_121a`, exact tail handling for
arbitrary sequence length `T >= 1` and arbitrary rooted speculative trees `M <= 64`):

  1. Build strictly lower-triangular decay-weighted Gram matrix:
         T_{i, j} = beta_i * exp(G_i - G_j) * (k_i . k_j),    for i > j
  2. Solve exact unit-lower-triangular WY systems via warp-level forward substitution in SMEM:
         (I + T) U = diag(beta) V
         (I + T) W = diag(beta * exp(G)) K
  3. Compute exact effective update, intra-chunk causal attention output, and exact final
     chunk state using pure matrix multiplies (GEMMs) against chunk-start state `S_0`:
         U_tilde = U - W @ S_0
         A_{i, j} = exp(G_i - G_j) * (q_i . k_j),             for i >= j
         O_chunk = diag(exp(G)) Q @ S_0 + A @ U_tilde
         S_end   = exp(G_{L-1}) S_0 + (diag(exp(G_{L-1} - G)) K)^T @ U_tilde

Real `ptxas`-Verified Blackwell `.cubin` Kernels (assembled via `BlackwellCubinAssembler` /
`BlackwellPTXAssembler`, fail-closed `0 B` local-memory zero-spill gate):
  - `hlx_deltanet_wy_tril_solve_f32`:
      Fused prefix log-decay `G`, optional L2-norm, strictly lower-triangular decay-Gram `T`,
      exact in-place SMEM forward substitution `M = (I + T)^{-1}`, and fused `U, W` solves
      in ONE parallel launch across ALL `(B, H_v, N_chunks)` (`26.5 KB` SMEM, `0 B` spill).
  - `hlx_deltanet_chunk_state_out_f32`:
      Persistent on-chip SMEM state `S` across ALL chunks (`0` intermediate HBM state traffic,
      100% `CUDAGraph`-capturable, `46.5 KB` SMEM, `0 B` spill) executing register-tiled
      `U_tilde = U - W @ S`, fused `Q @ S` + causal attention `A`, exact output `O_chunk`,
      and exact rank-`L` state update `S_end` (supports BOTH prefill and arbitrary rooted
      speculative trees via `uint64` ancestor bitmasks!).

Strictly zero heavy imports at module load (`torch`, `triton`, `transformers`, `numpy` are
never imported at top level), strict LF (`CR=0`) line endings, and exact FP64-accumulated
CPU reference paths when `CUDA_VISIBLE_DEVICES=""` or tensors reside on CPU.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from .hlx_blackwell_cubin_engine import (
    CUDA_SUCCESS,
    DEFAULT_ARCH,
    DEFAULT_PTX_VERSION,
    ELFCLASS64,
    ELF_MAGIC,
    EM_CUDA,
    SUPPORTED_SM_ARCHS,
    BlackwellCubinError,
    BlackwellPTXAssembler,
    CompiledCubinArtifact,
    CUDADriverError,
    DirectCUDADriverExecutor,
    DriverDeviceInfo,
    InvalidCubinError,
    LoadedCubinKernel,
    PTXAssemblyError,
    PTXKernelStats,
    PTXToolchainNotFoundError,
    PTXZeroSpillViolationError,
    discover_ptxas,
    is_cuda_visible_env_enabled,
    parse_ptxas_verbose_log,
    probe_ptxas_version,
    select_ptx_version_for_arch,
    validate_cubin_elf,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

# Canonical alias matching Wave 41 naming while composing directly with `BlackwellPTXAssembler`
BlackwellCubinAssembler = BlackwellPTXAssembler

# =============================================================================
# Constants & Silicon Configurations (strictly zero heavy imports at import)
# =============================================================================
VERSION: str = "wave41d-blackwell-deltanet-chunk-wy-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

MAX_CHUNK_SIZE: int = 64
MAX_KERNEL_DK: int = 256
BLOCK_V_COLS: int = 16
THREADS_PER_BLOCK: int = 256

# Kernel flag bitmasks
FLAG_L2_NORM_QK: int = 1 << 0

# Canonical Qwen4 GatedDeltaNet geometry
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_DELTANET_H_K: int = 16
QWEN4_DELTANET_H_V: int = 32
QWEN4_DELTANET_D_K: int = 128
QWEN4_DELTANET_D_V: int = 128

CHUNK_WY_CUBIN_KERNELS: tuple[str, ...] = (
    "hlx_deltanet_wy_tril_solve_f32",
    "hlx_deltanet_chunk_state_out_f32",
)
_CHUNK_WY_KERNEL_SET: frozenset[str] = frozenset(CHUNK_WY_CUBIN_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF
_WIN_NODE_DEFAULT: int = 0xFFFFFFFF


@dataclass(frozen=True)
class DeltaNetChunkWYConfig:
    """Silicon-specific tuning config for Chunkwise WY GatedDeltaNet prefill `.cubin`."""

    name: str
    arch: str
    ptx_version: str
    chunk_size: int
    block_v: int
    threads_per_block: int
    sm_count: int
    l2_cache_mb: int
    hbm_bandwidth_gbps: float
    max_scratch_mb: float
    enforce_zero_spill: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "chunk_size": self.chunk_size,
            "block_v": self.block_v,
            "threads_per_block": self.threads_per_block,
            "sm_count": self.sm_count,
            "l2_cache_mb": self.l2_cache_mb,
            "hbm_bandwidth_gbps": self.hbm_bandwidth_gbps,
            "max_scratch_mb": self.max_scratch_mb,
            "enforce_zero_spill": self.enforce_zero_spill,
        }


RTX5090_CHUNK_WY_CONFIG = DeltaNetChunkWYConfig(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    chunk_size=64,
    block_v=BLOCK_V_COLS,
    threads_per_block=THREADS_PER_BLOCK,
    sm_count=170,
    l2_cache_mb=96,
    hbm_bandwidth_gbps=3352.0,
    max_scratch_mb=12.0,
    enforce_zero_spill=True,
)

DGX_SPARK_CHUNK_WY_CONFIG = DeltaNetChunkWYConfig(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    chunk_size=32,
    block_v=BLOCK_V_COLS,
    threads_per_block=THREADS_PER_BLOCK,
    sm_count=48,
    l2_cache_mb=24,
    hbm_bandwidth_gbps=273.0,
    max_scratch_mb=12.0,
    enforce_zero_spill=True,
)

SILICON_CHUNK_WY_CONFIGS: dict[str, DeltaNetChunkWYConfig] = {
    ARCH_RTX5090: RTX5090_CHUNK_WY_CONFIG,
    "sm_120": RTX5090_CHUNK_WY_CONFIG,
    ARCH_DGX_SPARK: DGX_SPARK_CHUNK_WY_CONFIG,
    "sm_121": DGX_SPARK_CHUNK_WY_CONFIG,
}


def select_chunk_wy_config(
    arch: str | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> DeltaNetChunkWYConfig:
    """Resolve optimal RTX 5090 (`C=64`, `sm_120a`) or DGX Spark (`C=32`, `sm_121a`) config."""
    if arch is not None:
        key = str(arch).strip().lower()
        if key in SILICON_CHUNK_WY_CONFIGS:
            return SILICON_CHUNK_WY_CONFIGS[key]
        if key not in _SUPPORTED_ARCH_SET:
            raise ValueError(
                f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
            )
        return DeltaNetChunkWYConfig(
            name=f"generic_{key}",
            arch=key,
            ptx_version=select_ptx_version_for_arch(key),
            chunk_size=64,
            block_v=BLOCK_V_COLS,
            threads_per_block=THREADS_PER_BLOCK,
            sm_count=128,
            l2_cache_mb=64,
            hbm_bandwidth_gbps=1000.0,
            max_scratch_mb=12.0,
            enforce_zero_spill=True,
        )
    if compute_capability is not None:
        maj, min_cc = int(compute_capability[0]), int(compute_capability[1])
        if (maj, min_cc) == (12, 1):
            return DGX_SPARK_CHUNK_WY_CONFIG
        if (maj, min_cc) == (12, 0):
            return RTX5090_CHUNK_WY_CONFIG
        if (maj, min_cc) == (9, 0):
            return select_chunk_wy_config("sm_90a")
        if (maj, min_cc) == (8, 9):
            return select_chunk_wy_config("sm_89")
    return RTX5090_CHUNK_WY_CONFIG


# =============================================================================
# Strictly Lazy Heavy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor execution call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first CPU array execution call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _f32_hex(val: float) -> str:
    """Encode an exact IEEE-754 float32 constant as a PTX literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


# =============================================================================
# Section 1: Tree Ancestor Bitmask Utilities (Prefill + Multi-Token Tree-Verify)
# =============================================================================
@dataclass(frozen=True)
class TreeWYTopology:
    """Validated topological tree metadata for exact Chunk-WY multi-token tree-verify (`M <= 64`)."""

    num_nodes: int
    parent_idx: tuple[int, ...]
    topo_order: tuple[int, ...]
    inv_topo_order: tuple[int, ...]
    ancestors_u64_topo: tuple[int, ...]
    depths_topo: tuple[int, ...]
    is_already_topological: bool


def build_tree_wy_topology(parent_idx: Sequence[int] | Any) -> TreeWYTopology:
    """Validate an arbitrary rooted tree (`1 <= M <= 64`) and build topological `uint64` ancestor masks.

    In topological order (`topo_order`), every node's parent strictly precedes it (`p_topo < u_topo`),
    which guarantees the tree WY Gram matrix `T_tree` is strictly lower triangular and invertible
    by the EXACT same warp-level SMEM forward substitution as linear prefill!
    """
    if _is_torch_tensor(parent_idx):
        raw = [int(x) for x in parent_idx.detach().to("cpu").reshape(-1).tolist()]
    elif hasattr(parent_idx, "tolist") and not isinstance(parent_idx, (list, tuple)):
        raw = [int(x) for x in parent_idx.tolist()]
    else:
        raw = [int(x) for x in parent_idx]

    m = len(raw)
    if m < 1 or m > MAX_CHUNK_SIZE:
        raise ValueError(f"Tree size M must be in [1, {MAX_CHUNK_SIZE}], got {m}")
    if raw[0] != -1:
        raise ValueError(f"Root node 0 must have parent_idx[0] == -1, got {raw[0]}")

    children: list[list[int]] = [[] for _ in range(m)]
    for u in range(1, m):
        p = raw[u]
        if p < -1 or p >= m or p == u:
            raise ValueError(f"Invalid parent_idx[{u}]={p} for tree of size {m}")
        if p == -1:
            raise ValueError(f"Only node 0 may be root (-1); found parent_idx[{u}]=-1")
        children[p].append(u)

    # BFS topological ordering from root 0
    topo: list[int] = []
    depths_orig: list[int] = [-1] * m
    depths_orig[0] = 0
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        topo.append(u)
        for c in children[u]:
            if depths_orig[c] != -1:
                raise ValueError(f"Cycle detected in tree at node {c}")
            depths_orig[c] = depths_orig[u] + 1
            q.append(c)

    if len(topo) != m:
        raise ValueError(
            f"Disconnected tree: only {len(topo)} of {m} nodes are reachable from root 0"
        )

    inv_topo = [0] * m
    for pos, orig in enumerate(topo):
        inv_topo[orig] = pos

    anc_topo = [0] * m
    depths_topo = [0] * m
    for pos, orig in enumerate(topo):
        depths_topo[pos] = depths_orig[orig]
        p_orig = raw[orig]
        if p_orig == -1:
            anc_topo[pos] = 1 << pos
        else:
            p_pos = inv_topo[p_orig]
            anc_topo[pos] = anc_topo[p_pos] | (1 << pos)

    is_already_topo = all(topo[i] == i for i in range(m))
    return TreeWYTopology(
        num_nodes=m,
        parent_idx=tuple(raw),
        topo_order=tuple(topo),
        inv_topo_order=tuple(inv_topo),
        ancestors_u64_topo=tuple(anc_topo),
        depths_topo=tuple(depths_topo),
        is_already_topological=is_already_topo,
    )


# =============================================================================
# Section 2: Blackwell PTX Helpers (`< 1 ULP` exp, NR1 rsqrt, warp butterfly)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (0 SMEM, 0 barriers)."""
    lines: list[str] = []
    for offset in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {offset}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    add.rn.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_rsqrt_nr1_f32(f_in: str, f_out: str, f_t0: str, f_t1: str) -> list[str]:
    """Emit `rsqrt.approx.f32` + 1 Newton-Raphson refinement (`< 1e-7` relative error)."""
    c_neg_half = _f32_hex(-0.5)
    c_one_half = _f32_hex(1.5)
    return [
        f"    rsqrt.approx.f32 {f_out}, {f_in};",
        f"    mul.rn.f32 {f_t0}, {f_out}, {f_out};",
        f"    mul.rn.f32 {f_t0}, {f_t0}, {f_in};",
        f"    fma.rn.f32 {f_t1}, {c_neg_half}, {f_t0}, {c_one_half};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t1};",
    ]


def _emit_exact_exp_f32(
    f_in: str,
    f_out: str,
    f_t0: str,
    f_t1: str,
    f_t2: str,
    r_n: str,
    p_under: str,
    lbl_done: str,
) -> list[str]:
    """Emit `< 1 ULP` IEEE-754 Cody-Waite + degree-6 Horner + ldexp `exp(x)`.

    Returns exact `0.0` for `x < -87.0` (avoiding subnormal exponent underflow) and clamps
    `x <= 88.0` to prevent NaN/Inf.
    """
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_under = _f32_hex(-87.0)
    c_over = _f32_hex(88.0)
    c_log2e = _f32_hex(1.4426950408889634)
    c_neg_ln2_hi = _f32_hex(-0.693145751953125)
    c_neg_ln2_lo = _f32_hex(-1.428606765330187e-6)
    c_c2 = _f32_hex(0.5)
    c_c3 = _f32_hex(1.0 / 6.0)
    c_c4 = _f32_hex(1.0 / 24.0)
    c_c5 = _f32_hex(1.0 / 120.0)
    c_c6 = _f32_hex(1.0 / 720.0)
    return [
        f"    setp.lt.f32 {p_under}, {f_in}, {c_under};",
        f"    @{p_under} mov.f32 {f_out}, {c_zero};",
        f"    @{p_under} bra {lbl_done};",
        f"    min.f32 {f_t0}, {f_in}, {c_over};",
        f"    mul.rn.f32 {f_t1}, {f_t0}, {c_log2e};",
        f"    cvt.rni.f32.f32 {f_t1}, {f_t1};",
        f"    cvt.rni.s32.f32 {r_n}, {f_t1};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_hi}, {f_t0};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_lo}, {f_t2};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {c_c6}, {c_c5};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c4};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c3};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c2};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_one};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_one};",
        f"    add.s32 {r_n}, {r_n}, 127;",
        f"    shl.b32 {r_n}, {r_n}, 23;",
        f"    mov.b32 {f_t0}, {r_n};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t0};",
        f"{lbl_done}:",
    ]


# =============================================================================
# Section 3: Kernel 1 — `hlx_deltanet_wy_tril_solve_f32` (Blackwell PTX)
# =============================================================================
def emit_deltanet_wy_tril_solve_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_deltanet_wy_tril_solve_f32` (`sm_120a` PTX 8.7 / `sm_121a` PTX 8.8).

    Fused parallel per-chunk WY triangular solver (`0 B` local-memory spill, `26.5 KB` SMEM):
      - `grid = (N_chunks, B * H_v, 1)`, `block = (256, 1, 1)` (8 warps)
      - Computes exact cumulative log-decay `G_t = sum_{j<=t} g_j` (or tree ancestor sum)
      - Optional L2-normalization of `K` (`flags & FLAG_L2_NORM_QK`)
      - Builds strictly lower-triangular decay-Gram `T_{i,j} = beta_i * exp(G_i - G_j) * (k_i . k_j)`
        using 8x-unrolled immediate-offset SMEM dot products
      - Computes exact `M = (I + T)^{-1}` IN-PLACE in SMEM via zero-bank-conflict pointer-strided
        4x-unrolled warp-level forward substitution (skipping upper zeros `r < j`!)
      - Solves `U = M @ (diag(beta) V)` and `W = M @ (diag(beta * exp(G)) K)` directly from SMEM
        in ONE launch across ALL `(B, H_v, N_chunks)` in parallel!
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 41D Kernel 1: Fused Decay-Gram + In-Place SMEM Forward Substitution (I+T)^{-1} + U,W",
        ".visible .entry hlx_deltanet_wy_tril_solve_f32(",
        "    .param .u64 p_k,",
        "    .param .u64 p_v,",
        "    .param .u64 p_g,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_ancestors_u64,",
        "    .param .u64 p_m_inv,",
        "    .param .u64 p_cum_g,",
        "    .param .u64 p_u_out,",
        "    .param .u64 p_w_out,",
        "    .param .u64 p_k_norm_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_t,",
        "    .param .u32 p_h_k,",
        "    .param .u32 p_h_v,",
        "    .param .u32 p_d_k,",
        "    .param .u32 p_d_v,",
        "    .param .u32 p_chunk_size,",
        "    .param .u32 p_n_chunks,",
        "    .param .f32 p_eps_sq,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_T[4160];",       # 64 * 65 = 16,640 B (bank-conflict-free)
        "    .shared .align 4 .f32 s_tile[2112];",    # 64 * 33 = 8,448 B (reused for K, beta*V, beta*eG*K)
        "    .shared .align 4 .f32 s_g_raw[64];",
        "    .shared .align 4 .f32 s_cum_g[64];",
        "    .shared .align 4 .f32 s_beta[64];",
        "    .shared .align 4 .f32 s_exp_g[64];",
        "    .shared .align 4 .f32 s_k_inv[64];",
        "    .shared .align 4 .f32 s_row[64];",
        "    .shared .align 8 .u64 s_anc[64];",
        "    .reg .pred %p_l2norm, %p_tree, %p_has_m, %p_has_kn, %p_t0, %p_t1, %p_under;",
        "    .reg .b32 %r_b, %r_t, %r_hk_dim, %r_hv_dim, %r_dk, %r_dv, %r_c, %r_nc, %r_flags;",
        "    .reg .b32 %r_cid, %r_bhv, %r_tid, %r_wid, %r_lane, %r_bh_tot;",
        "    .reg .b32 %r_bi, %r_hv, %r_gqa, %r_hk, %r_t0, %r_L, %r_rem;",
        "    .reg .b32 %r_i, %r_j, %r_r, %r_rlim, %r_d0, %r_remd, %r_idx, %r_tot, %r_bt, %r_row;",
        "    .reg .b32 %r_sh0, %r_sh1, %r_n, %r_off0, %r_off1, %r_off2;",
        "    .reg .b64 %rd_k, %rd_v, %rd_g, %rd_beta, %rd_anc, %rd_minv, %rd_cg, %rd_u, %rd_w, %rd_kn;",
        "    .reg .b64 %rd_sT, %rd_sTile, %rd_sGraw, %rd_sCumG, %rd_sBeta, %rd_sExpG, %rd_sKinv, %rd_sRow, %rd_sAnc;",
        "    .reg .b64 %rd_chunk_flat, %rd_u_base, %rd_w_base, %rd_kn_base, %rd_cg_base, %rd_m_base;",
        "    .reg .b64 %rd_anc_i, %rd_bit, %rd_p0, %rd_p1, %rd_p2, %rd_t0, %rd_t1;",
        "    .reg .f32 %f_eps_sq, %f_val, %f_acc, %f_a, %f_b, %f_c, %f_t0, %f_t1, %f_t2, %f_exp, %f_peer;",
        "",
        "    ld.param.u64 %rd_k, [p_k];",
        "    ld.param.u64 %rd_v, [p_v];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_beta, [p_beta];",
        "    ld.param.u64 %rd_anc, [p_ancestors_u64];",
        "    ld.param.u64 %rd_minv, [p_m_inv];",
        "    ld.param.u64 %rd_cg, [p_cum_g];",
        "    ld.param.u64 %rd_u, [p_u_out];",
        "    ld.param.u64 %rd_w, [p_w_out];",
        "    ld.param.u64 %rd_kn, [p_k_norm_out];",
        "    ld.param.u32 %r_b, [p_b];",
        "    ld.param.u32 %r_t, [p_t];",
        "    ld.param.u32 %r_hk_dim, [p_h_k];",
        "    ld.param.u32 %r_hv_dim, [p_h_v];",
        "    ld.param.u32 %r_dk, [p_d_k];",
        "    ld.param.u32 %r_dv, [p_d_v];",
        "    ld.param.u32 %r_c, [p_chunk_size];",
        "    ld.param.u32 %r_nc, [p_n_chunks];",
        "    ld.param.f32 %f_eps_sq, [p_eps_sq];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_cid, %ctaid.x;",
        "    mov.u32 %r_bhv, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_wid, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mul.lo.u32 %r_bh_tot, %r_b, %r_hv_dim;",
        "    setp.ge.u32 %p_t0, %r_cid, %r_nc;",
        "    @%p_t0 bra L_EXIT;",
        "    setp.ge.u32 %p_t0, %r_bhv, %r_bh_tot;",
        "    @%p_t0 bra L_EXIT;",
        "",
        "    mul.lo.u32 %r_t0, %r_cid, %r_c;",
        "    setp.ge.u32 %p_t0, %r_t0, %r_t;",
        "    @%p_t0 bra L_EXIT;",
        "    sub.u32 %r_rem, %r_t, %r_t0;",
        "    min.u32 %r_L, %r_c, %r_rem;",
        "",
        "    div.u32 %r_bi, %r_bhv, %r_hv_dim;",
        "    rem.u32 %r_hv, %r_bhv, %r_hv_dim;",
        "    div.u32 %r_gqa, %r_hv_dim, %r_hk_dim;",
        "    div.u32 %r_hk, %r_hv, %r_gqa;",
        "",
        f"    and.b32 %r_i, %r_flags, {FLAG_L2_NORM_QK};",
        "    setp.ne.u32 %p_l2norm, %r_i, 0;",
        "    setp.ne.u64 %p_tree, %rd_anc, 0;",
        "    setp.ne.u64 %p_has_m, %rd_minv, 0;",
        "    setp.ne.u64 %p_has_kn, %rd_kn, 0;",
        "",
        "    mov.u64 %rd_sT, s_T;",
        "    mov.u64 %rd_sTile, s_tile;",
        "    mov.u64 %rd_sGraw, s_g_raw;",
        "    mov.u64 %rd_sCumG, s_cum_g;",
        "    mov.u64 %rd_sBeta, s_beta;",
        "    mov.u64 %rd_sExpG, s_exp_g;",
        "    mov.u64 %rd_sKinv, s_k_inv;",
        "    mov.u64 %rd_sRow, s_row;",
        "    mov.u64 %rd_sAnc, s_anc;",
        "",
        "    mul.wide.u32 %rd_chunk_flat, %r_bhv, %r_nc;",
        "    cvt.u64.u32 %rd_t0, %r_cid;",
        "    add.u64 %rd_chunk_flat, %rd_chunk_flat, %rd_t0;",
        "    cvt.u64.u32 %rd_t0, %r_c;",
        "    mul.lo.u64 %rd_t1, %rd_chunk_flat, %rd_t0;",
        "    shl.b64 %rd_p0, %rd_t1, 2;",
        "    add.u64 %rd_cg_base, %rd_cg, %rd_p0;",
        "    cvt.u64.u32 %rd_p0, %r_dv;",
        "    mul.lo.u64 %rd_p0, %rd_t1, %rd_p0;",
        "    shl.b64 %rd_p0, %rd_p0, 2;",
        "    add.u64 %rd_u_base, %rd_u, %rd_p0;",
        "    cvt.u64.u32 %rd_p0, %r_dk;",
        "    mul.lo.u64 %rd_p0, %rd_t1, %rd_p0;",
        "    shl.b64 %rd_p0, %rd_p0, 2;",
        "    add.u64 %rd_w_base, %rd_w, %rd_p0;",
        "    add.u64 %rd_kn_base, %rd_kn, %rd_p0;",
        "    mul.lo.u64 %rd_p0, %rd_t1, %rd_t0;",
        "    shl.b64 %rd_p0, %rd_p0, 2;",
        "    add.u64 %rd_m_base, %rd_minv, %rd_p0;",
        "",
        "    // Stage 1: Load g_raw[0..L-1], beta[0..L-1], optional ancestors_u64[0..L-1]",
        "    setp.lt.u32 %p_t0, %r_tid, 64;",
        "    @!%p_t0 bra L_S1_SYNC;",
        "    mul.wide.u32 %rd_t0, %r_tid, 4;",
        "    add.u64 %rd_p0, %rd_sGraw, %rd_t0;",
        "    add.u64 %rd_p1, %rd_sBeta, %rd_t0;",
        "    setp.lt.u32 %p_t1, %r_tid, %r_L;",
        "    @!%p_t1 bra L_S1_ZERO;",
        "    add.u32 %r_i, %r_t0, %r_tid;",
        "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_i;",
        "    mad.lo.u32 %r_row, %r_bt, %r_hv_dim, %r_hv;",
        "    mul.wide.u32 %rd_t1, %r_row, 4;",
        "    add.u64 %rd_t1, %rd_g, %rd_t1;",
        "    ld.global.f32 %f_val, [%rd_t1];",
        "    st.shared.f32 [%rd_p0], %f_val;",
        "    mul.wide.u32 %rd_t1, %r_row, 4;",
        "    add.u64 %rd_t1, %rd_beta, %rd_t1;",
        "    ld.global.f32 %f_val, [%rd_t1];",
        "    st.shared.f32 [%rd_p1], %f_val;",
        "    @!%p_tree bra L_S1_SYNC;",
        "    mul.wide.u32 %rd_t1, %r_tid, 8;",
        "    add.u64 %rd_p0, %rd_anc, %rd_t1;",
        "    ld.global.u64 %rd_anc_i, [%rd_p0];",
        "    add.u64 %rd_p1, %rd_sAnc, %rd_t1;",
        "    st.shared.u64 [%rd_p1], %rd_anc_i;",
        "    bra L_S1_SYNC;",
        "L_S1_ZERO:",
        f"    st.shared.f32 [%rd_p0], {c_zero};",
        f"    st.shared.f32 [%rd_p1], {c_zero};",
        "    @!%p_tree bra L_S1_SYNC;",
        "    mul.wide.u32 %rd_t1, %r_tid, 8;",
        "    add.u64 %rd_p1, %rd_sAnc, %rd_t1;",
        "    st.shared.u64 [%rd_p1], 0;",
        "L_S1_SYNC:",
        "    bar.sync 0;",
        "",
        "    // Stage 2: Exact Cumulative Log-Decay G[0..L-1] + exp(G[0..L-1])",
        "    setp.lt.u32 %p_t0, %r_tid, 64;",
        "    @!%p_t0 bra L_S2_SYNC;",
        "    mul.wide.u32 %rd_t0, %r_tid, 4;",
        "    setp.lt.u32 %p_t1, %r_tid, %r_L;",
        "    @!%p_t1 bra L_S2_ZERO;",
        f"    mov.f32 %f_acc, {c_zero};",
        "    @%p_tree bra L_S2_TREE;",
        "    mov.u64 %rd_p0, %rd_sGraw;",
        "    mov.u32 %r_r, 0;",
        "L_S2_SEQ_LOOP:",
        "    setp.gt.u32 %p_t1, %r_r, %r_tid;",
        "    @%p_t1 bra L_S2_STORE;",
        "    ld.shared.f32 %f_val, [%rd_p0];",
        "    add.rn.f32 %f_acc, %f_acc, %f_val;",
        "    add.u64 %rd_p0, %rd_p0, 4;",
        "    add.u32 %r_r, %r_r, 1;",
        "    bra L_S2_SEQ_LOOP;",
        "L_S2_TREE:",
        "    mul.wide.u32 %rd_t1, %r_tid, 8;",
        "    add.u64 %rd_p0, %rd_sAnc, %rd_t1;",
        "    ld.shared.u64 %rd_anc_i, [%rd_p0];",
        "    mov.u64 %rd_p0, %rd_sGraw;",
        "    mov.u32 %r_r, 0;",
        "L_S2_TREE_LOOP:",
        "    setp.ge.u32 %p_t1, %r_r, %r_L;",
        "    @%p_t1 bra L_S2_STORE;",
        "    shr.u64 %rd_bit, %rd_anc_i, %r_r;",
        "    and.b64 %rd_bit, %rd_bit, 1;",
        "    setp.eq.u64 %p_t1, %rd_bit, 0;",
        "    @%p_t1 bra L_S2_TREE_NEXT;",
        "    ld.shared.f32 %f_val, [%rd_p0];",
        "    add.rn.f32 %f_acc, %f_acc, %f_val;",
        "L_S2_TREE_NEXT:",
        "    add.u64 %rd_p0, %rd_p0, 4;",
        "    add.u32 %r_r, %r_r, 1;",
        "    bra L_S2_TREE_LOOP;",
        "L_S2_STORE:",
        "    add.u64 %rd_p0, %rd_sCumG, %rd_t0;",
        "    st.shared.f32 [%rd_p0], %f_acc;",
        "    setp.ne.u64 %p_t1, %rd_cg, 0;",
        "    @!%p_t1 bra L_S2_EXP;",
        "    add.u64 %rd_p1, %rd_cg_base, %rd_t0;",
        "    st.global.f32 [%rd_p1], %f_acc;",
        "L_S2_EXP:",
    ]
    lines.extend(
        _emit_exact_exp_f32(
            "%f_acc", "%f_exp", "%f_t0", "%f_t1", "%f_t2", "%r_n", "%p_under", "L_S2_EXP_DONE"
        )
    )
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_sExpG, %rd_t0;",
            "    st.shared.f32 [%rd_p0], %f_exp;",
            "    bra L_S2_SYNC;",
            "L_S2_ZERO:",
            "    add.u64 %rd_p0, %rd_sCumG, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    add.u64 %rd_p0, %rd_sExpG, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    setp.lt.u32 %p_t1, %r_tid, %r_c;",
            "    @!%p_t1 bra L_S2_SYNC;",
            "    setp.ne.u64 %p_t1, %rd_cg, 0;",
            "    @!%p_t1 bra L_S2_SYNC;",
            "    add.u64 %rd_p1, %rd_cg_base, %rd_t0;",
            f"    st.global.f32 [%rd_p1], {c_zero};",
            "L_S2_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 3: Optional L2-Norm of K -> s_k_inv[0..L-1] (8 warps parallel)",
            "    @%p_l2norm bra L_S3_NORM;",
            "    setp.lt.u32 %p_t0, %r_tid, 64;",
            "    @!%p_t0 bra L_S3_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_p0, %rd_sKinv, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_one};",
            "    bra L_S3_SYNC;",
            "L_S3_NORM:",
            "    mov.u32 %r_i, %r_wid;",
            "L_S3_LOOP_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S3_SYNC;",
            "    add.u32 %r_r, %r_t0, %r_i;",
            "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_r;",
            "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
            "    mul.wide.u32 %rd_p0, %r_row, %r_dk;",
            "    shl.b64 %rd_p0, %rd_p0, 2;",
            "    add.u64 %rd_p0, %rd_k, %rd_p0;",
            f"    mov.f32 %f_acc, {c_zero};",
            "    mov.u32 %r_r, %r_lane;",
            "L_S3_LOOP_D:",
            "    setp.ge.u32 %p_t0, %r_r, %r_dk;",
            "    @%p_t0 bra L_S3_RED;",
            "    mul.wide.u32 %rd_t0, %r_r, 4;",
            "    add.u64 %rd_p1, %rd_p0, %rd_t0;",
            "    ld.global.f32 %f_val, [%rd_p1];",
            "    fma.rn.f32 %f_acc, %f_val, %f_val, %f_acc;",
            "    add.u32 %r_r, %r_r, 32;",
            "    bra L_S3_LOOP_D;",
            "L_S3_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_acc", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.append("    add.rn.f32 %f_acc, %f_acc, %f_eps_sq;")
    lines.extend(_emit_rsqrt_nr1_f32("%f_acc", "%f_val", "%f_t0", "%f_t1"))
    lines.extend(
        [
            "    setp.eq.u32 %p_t0, %r_lane, 0;",
            "    @!%p_t0 bra L_S3_NEXT_I;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_p1, %rd_sKinv, %rd_t0;",
            "    st.shared.f32 [%rd_p1], %f_val;",
            "L_S3_NEXT_I:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_S3_LOOP_I;",
            "L_S3_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 4: Zero s_T[0..4159] (256 threads)",
            "    mov.u32 %r_idx, %r_tid;",
            "L_S4_ZERO:",
            "    setp.ge.u32 %p_t0, %r_idx, 4160;",
            "    @%p_t0 bra L_S4_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_S4_ZERO;",
            "L_S4_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 5: Tiled Strictly Lower-Triangular Gram K_hat @ K_hat^T (8 warps, 8x unrolled)",
            "    mov.u32 %r_d0, 0;",
            "L_S5_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dk;",
            "    @%p_t0 bra L_S6_SCALE;",
            "    sub.u32 %r_remd, %r_dk, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 32;",
            "    shl.b32 %r_tot, %r_L, 5;",
            "    mov.u32 %r_idx, %r_tid;",
            "L_S5_LOAD:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_tot;",
            "    @%p_t0 bra L_S5_LOAD_SYNC;",
            "    shr.u32 %r_i, %r_idx, 5;",
            "    and.b32 %r_r, %r_idx, 31;",
            "    mad.lo.u32 %r_off0, %r_i, 33, %r_r;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sTile, %rd_t0;",
            "    setp.lt.u32 %p_t0, %r_r, %r_remd;",
            "    @!%p_t0 bra L_S5_LOAD_Z;",
            "    add.u32 %r_j, %r_t0, %r_i;",
            "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_j;",
            "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
            "    mul.wide.u32 %rd_t1, %r_row, %r_dk;",
            "    add.u32 %r_off1, %r_d0, %r_r;",
            "    cvt.u64.u32 %rd_p1, %r_off1;",
            "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_k, %rd_t1;",
            "    ld.global.f32 %f_val, [%rd_t1];",
            "    mul.wide.u32 %rd_t1, %r_i, 4;",
            "    add.u64 %rd_t1, %rd_sKinv, %rd_t1;",
            "    ld.shared.f32 %f_a, [%rd_t1];",
            "    mul.rn.f32 %f_val, %f_val, %f_a;",
            "    st.shared.f32 [%rd_p0], %f_val;",
            "    @!%p_has_kn bra L_S5_LOAD_NEXT;",
            "    mul.wide.u32 %rd_t1, %r_i, %r_dk;",
            "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_kn_base, %rd_t1;",
            "    st.global.f32 [%rd_t1], %f_val;",
            "    bra L_S5_LOAD_NEXT;",
            "L_S5_LOAD_Z:",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "L_S5_LOAD_NEXT:",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_S5_LOAD;",
            "L_S5_LOAD_SYNC:",
            "    bar.sync 0;",
            "",
            "    add.u32 %r_i, %r_wid, 1;",
            "L_S5_GRAM_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S5_NEXT_TILE;",
            "    @!%p_tree bra L_S5_GRAM_J_INIT;",
            "    mul.wide.u32 %rd_t0, %r_i, 8;",
            "    add.u64 %rd_p0, %rd_sAnc, %rd_t0;",
            "    ld.shared.u64 %rd_anc_i, [%rd_p0];",
            "L_S5_GRAM_J_INIT:",
            "    mov.u32 %r_j, %r_lane;",
            "L_S5_GRAM_J:",
            "    setp.ge.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_S5_GRAM_NEXT_I;",
            "    @!%p_tree bra L_S5_GRAM_DOT;",
            "    shr.u64 %rd_bit, %rd_anc_i, %r_j;",
            "    and.b64 %rd_bit, %rd_bit, 1;",
            "    setp.eq.u64 %p_t0, %rd_bit, 0;",
            "    @%p_t0 bra L_S5_GRAM_NEXT_J;",
            "L_S5_GRAM_DOT:",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_j;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    ld.shared.f32 %f_acc, [%rd_p0];",
            "    mul.wide.u32 %rd_t1, %r_i, 132;",
            "    add.u64 %rd_p1, %rd_sTile, %rd_t1;",
            "    mul.wide.u32 %rd_t1, %r_j, 132;",
            "    add.u64 %rd_p2, %rd_sTile, %rd_t1;",
            "    setp.eq.u32 %p_t0, %r_remd, 32;",
            "    @!%p_t0 bra L_S5_DOT_TAIL_INIT;",
            "    // Fast 4 x 8-unrolled straight-line 32-FMA dot product (0 index math!)",
            "    mov.u32 %r_r, 0;",
            "L_S5_DOT_FAST:",
            "    setp.ge.u32 %p_t0, %r_r, 4;",
            "    @%p_t0 bra L_S5_DOT_STORE;",
        ]
    )
    for k_u in range(8):
        bo = k_u * 4
        lines.extend(
            [
                f"    ld.shared.f32 %f_a, [%rd_p1 + {bo}];",
                f"    ld.shared.f32 %f_b, [%rd_p2 + {bo}];",
                "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_p1, %rd_p1, 32;",
            "    add.u64 %rd_p2, %rd_p2, 32;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_S5_DOT_FAST;",
            "L_S5_DOT_TAIL_INIT:",
            "    mov.u32 %r_r, 0;",
            "L_S5_DOT_R:",
            "    setp.ge.u32 %p_t0, %r_r, %r_remd;",
            "    @%p_t0 bra L_S5_DOT_STORE;",
            "    ld.shared.f32 %f_a, [%rd_p1];",
            "    ld.shared.f32 %f_b, [%rd_p2];",
            "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            "    add.u64 %rd_p1, %rd_p1, 4;",
            "    add.u64 %rd_p2, %rd_p2, 4;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_S5_DOT_R;",
            "L_S5_DOT_STORE:",
            "    st.shared.f32 [%rd_p0], %f_acc;",
            "L_S5_GRAM_NEXT_J:",
            "    add.u32 %r_j, %r_j, 32;",
            "    bra L_S5_GRAM_J;",
            "L_S5_GRAM_NEXT_I:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_S5_GRAM_I;",
            "L_S5_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 32;",
            "    bra L_S5_TILE;",
            "",
            "    // Stage 6: Scale T_{i,j} *= beta_i * exp(G_i - G_j) & Set Unit Diagonal (8 warps)",
            "L_S6_SCALE:",
            "    setp.lt.u32 %p_t0, %r_tid, %r_L;",
            "    @!%p_t0 bra L_S6_SCALE_LOWER;",
            "    mad.lo.u32 %r_off0, %r_tid, 65, %r_tid;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_one};",
            "L_S6_SCALE_LOWER:",
            "    add.u32 %r_i, %r_wid, 1;",
            "L_S6_LOOP_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S6_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_p0, %rd_sCumG, %rd_t0;",
            "    ld.shared.f32 %f_a, [%rd_p0];",
            "    add.u64 %rd_p0, %rd_sBeta, %rd_t0;",
            "    ld.shared.f32 %f_c, [%rd_p0];",
            "    @!%p_tree bra L_S6_J_INIT;",
            "    mul.wide.u32 %rd_t0, %r_i, 8;",
            "    add.u64 %rd_p0, %rd_sAnc, %rd_t0;",
            "    ld.shared.u64 %rd_anc_i, [%rd_p0];",
            "L_S6_J_INIT:",
            "    mov.u32 %r_j, %r_lane;",
            "L_S6_LOOP_J:",
            "    setp.ge.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_S6_NEXT_I;",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_j;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    @!%p_tree bra L_S6_DO_SCALE;",
            "    shr.u64 %rd_bit, %rd_anc_i, %r_j;",
            "    and.b64 %rd_bit, %rd_bit, 1;",
            "    setp.eq.u64 %p_t0, %rd_bit, 0;",
            "    @!%p_t0 bra L_S6_DO_SCALE;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    bra L_S6_NEXT_J;",
            "L_S6_DO_SCALE:",
            "    mul.wide.u32 %rd_t1, %r_j, 4;",
            "    add.u64 %rd_p1, %rd_sCumG, %rd_t1;",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    sub.rn.f32 %f_b, %f_a, %f_b;",
        ]
    )
    lines.extend(
        _emit_exact_exp_f32(
            "%f_b", "%f_exp", "%f_t0", "%f_t1", "%f_t2", "%r_n", "%p_under", "L_S6_EXP_DONE"
        )
    )
    lines.extend(
        [
            "    ld.shared.f32 %f_val, [%rd_p0];",
            "    mul.rn.f32 %f_val, %f_val, %f_exp;",
            "    mul.rn.f32 %f_val, %f_val, %f_c;",
            "    st.shared.f32 [%rd_p0], %f_val;",
            "L_S6_NEXT_J:",
            "    add.u32 %r_j, %r_j, 32;",
            "    bra L_S6_LOOP_J;",
            "L_S6_NEXT_I:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_S6_LOOP_I;",
            "L_S6_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Stage 7: Exact Warp-Level Forward Substitution M = (I + T)^{-1} IN-PLACE",
            "    //   M[i, j] = -(T[i, j] + sum_{r=j+1..i-1} T[i, r] * M[r, j]) (4x unrolled!)",
            "    mov.u32 %r_i, 1;",
            "L_S7_ROW_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S7_WRITE_M;",
            "    setp.lt.u32 %p_t0, %r_tid, %r_i;",
            "    @!%p_t0 bra L_S7_COPY_SYNC;",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_tid;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    ld.shared.f32 %f_val, [%rd_p0];",
            "    mul.wide.u32 %rd_t1, %r_tid, 4;",
            "    add.u64 %rd_p1, %rd_sRow, %rd_t1;",
            "    st.shared.f32 [%rd_p1], %f_val;",
            "L_S7_COPY_SYNC:",
            "    bar.sync 0;",
            "    setp.lt.u32 %p_t0, %r_tid, %r_i;",
            "    @!%p_t0 bra L_S7_NEXT_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_p0, %rd_sRow, %rd_t0;",
            "    ld.shared.f32 %f_acc, [%rd_p0];",
            "    add.u32 %r_r, %r_tid, 1;",
            "    add.u64 %rd_p0, %rd_p0, 4;",
            "    mad.lo.u32 %r_off0, %r_r, 65, %r_tid;",
            "    mul.wide.u32 %rd_t1, %r_off0, 4;",
            "    add.u64 %rd_p1, %rd_sT, %rd_t1;",
            "    sub.s32 %r_rlim, %r_i, 4;",
            "L_S7_SUB_R4:",
            "    setp.gt.s32 %p_t0, %r_r, %r_rlim;",
            "    @%p_t0 bra L_S7_SUB_R1;",
        ]
    )
    for k_u in range(4):
        lines.extend(
            [
                f"    ld.shared.f32 %f_a, [%rd_p0 + {k_u * 4}];",
                f"    ld.shared.f32 %f_b, [%rd_p1 + {k_u * 260}];",
                "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 16;",
            "    add.u64 %rd_p1, %rd_p1, 1040;",
            "    add.u32 %r_r, %r_r, 4;",
            "    bra L_S7_SUB_R4;",
            "L_S7_SUB_R1:",
            "    setp.ge.u32 %p_t0, %r_r, %r_i;",
            "    @%p_t0 bra L_S7_STORE_M;",
            "    ld.shared.f32 %f_a, [%rd_p0];",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            "    add.u64 %rd_p0, %rd_p0, 4;",
            "    add.u64 %rd_p1, %rd_p1, 260;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_S7_SUB_R1;",
            "L_S7_STORE_M:",
            "    neg.f32 %f_acc, %f_acc;",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_tid;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    st.shared.f32 [%rd_p0], %f_acc;",
            "L_S7_NEXT_SYNC:",
            "    bar.sync 0;",
            "    add.u32 %r_i, %r_i, 1;",
            "    bra L_S7_ROW_I;",
            "",
            "L_S7_WRITE_M:",
            "    @!%p_has_m bra L_S8_U;",
            "    mul.lo.u32 %r_tot, %r_c, %r_c;",
            "    mov.u32 %r_idx, %r_tid;",
            "L_S7_WM_LOOP:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_tot;",
            "    @%p_t0 bra L_S8_U;",
            "    div.u32 %r_i, %r_idx, %r_c;",
            "    rem.u32 %r_j, %r_idx, %r_c;",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_j;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    ld.shared.f32 %f_val, [%rd_p0];",
            "    mul.wide.u32 %rd_t1, %r_idx, 4;",
            "    add.u64 %rd_p1, %rd_m_base, %rd_t1;",
            "    st.global.f32 [%rd_p1], %f_val;",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_S7_WM_LOOP;",
            "",
            "    // Stage 8: Fused U = M @ (diag(beta) V) (8 warps, pointer-strided 4x unroll)",
            "L_S8_U:",
            "    bar.sync 0;",
            "    mov.u32 %r_d0, 0;",
            "L_S8_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dv;",
            "    @%p_t0 bra L_S9_W;",
            "    sub.u32 %r_remd, %r_dv, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 32;",
            "    shl.b32 %r_tot, %r_L, 5;",
            "    mov.u32 %r_idx, %r_tid;",
            "L_S8_LOAD:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_tot;",
            "    @%p_t0 bra L_S8_LOAD_SYNC;",
            "    shr.u32 %r_j, %r_idx, 5;",
            "    and.b32 %r_r, %r_idx, 31;",
            "    mad.lo.u32 %r_off0, %r_j, 33, %r_r;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sTile, %rd_t0;",
            "    setp.lt.u32 %p_t0, %r_r, %r_remd;",
            "    @!%p_t0 bra L_S8_LOAD_Z;",
            "    add.u32 %r_i, %r_t0, %r_j;",
            "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_i;",
            "    mad.lo.u32 %r_row, %r_bt, %r_hv_dim, %r_hv;",
            "    mul.wide.u32 %rd_t1, %r_row, %r_dv;",
            "    add.u32 %r_off1, %r_d0, %r_r;",
            "    cvt.u64.u32 %rd_p1, %r_off1;",
            "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_v, %rd_t1;",
            "    ld.global.f32 %f_val, [%rd_t1];",
            "    mul.wide.u32 %rd_t1, %r_j, 4;",
            "    add.u64 %rd_t1, %rd_sBeta, %rd_t1;",
            "    ld.shared.f32 %f_a, [%rd_t1];",
            "    mul.rn.f32 %f_val, %f_val, %f_a;",
            "    st.shared.f32 [%rd_p0], %f_val;",
            "    bra L_S8_LOAD_NEXT;",
            "L_S8_LOAD_Z:",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "L_S8_LOAD_NEXT:",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_S8_LOAD;",
            "L_S8_LOAD_SYNC:",
            "    bar.sync 0;",
            "    setp.lt.u32 %p_t0, %r_lane, %r_remd;",
            "    @!%p_t0 bra L_S8_NEXT_TILE;",
            "    add.u32 %r_off1, %r_d0, %r_lane;",
            "    mov.u32 %r_i, %r_wid;",
            "L_S8_MUL_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_c;",
            "    @%p_t0 bra L_S8_NEXT_TILE;",
            f"    mov.f32 %f_acc, {c_zero};",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S8_STORE;",
            "    mul.wide.u32 %rd_t0, %r_i, 260;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_p1, %rd_sTile, %rd_t1;",
            "    mov.u32 %r_j, 0;",
            "    add.u32 %r_off0, %r_i, 1;",
            "    sub.s32 %r_rlim, %r_off0, 4;",
            "L_S8_MUL_J4:",
            "    setp.gt.s32 %p_t0, %r_j, %r_rlim;",
            "    @%p_t0 bra L_S8_MUL_J1;",
        ]
    )
    for k_u in range(4):
        lines.extend(
            [
                f"    ld.shared.f32 %f_a, [%rd_p0 + {k_u * 4}];",
                f"    ld.shared.f32 %f_b, [%rd_p1 + {k_u * 132}];",
                "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 16;",
            "    add.u64 %rd_p1, %rd_p1, 528;",
            "    add.u32 %r_j, %r_j, 4;",
            "    bra L_S8_MUL_J4;",
            "L_S8_MUL_J1:",
            "    setp.gt.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_S8_STORE;",
            "    ld.shared.f32 %f_a, [%rd_p0];",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            "    add.u64 %rd_p0, %rd_p0, 4;",
            "    add.u64 %rd_p1, %rd_p1, 132;",
            "    add.u32 %r_j, %r_j, 1;",
            "    bra L_S8_MUL_J1;",
            "L_S8_STORE:",
            "    mul.wide.u32 %rd_t0, %r_i, %r_dv;",
            "    cvt.u64.u32 %rd_t1, %r_off1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_p0, %rd_u_base, %rd_t0;",
            "    st.global.f32 [%rd_p0], %f_acc;",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_S8_MUL_I;",
            "L_S8_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 32;",
            "    bra L_S8_TILE;",
            "",
            "    // Stage 9: Fused W = M @ (diag(beta * exp(G)) K_hat) (8 warps, 4x unroll)",
            "L_S9_W:",
            "    mov.u32 %r_d0, 0;",
            "L_S9_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dk;",
            "    @%p_t0 bra L_EXIT;",
            "    sub.u32 %r_remd, %r_dk, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 32;",
            "    shl.b32 %r_tot, %r_L, 5;",
            "    mov.u32 %r_idx, %r_tid;",
            "L_S9_LOAD:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_tot;",
            "    @%p_t0 bra L_S9_LOAD_SYNC;",
            "    shr.u32 %r_j, %r_idx, 5;",
            "    and.b32 %r_r, %r_idx, 31;",
            "    mad.lo.u32 %r_off0, %r_j, 33, %r_r;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sTile, %rd_t0;",
            "    setp.lt.u32 %p_t0, %r_r, %r_remd;",
            "    @!%p_t0 bra L_S9_LOAD_Z;",
            "    add.u32 %r_i, %r_t0, %r_j;",
            "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_i;",
            "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
            "    mul.wide.u32 %rd_t1, %r_row, %r_dk;",
            "    add.u32 %r_off1, %r_d0, %r_r;",
            "    cvt.u64.u32 %rd_p1, %r_off1;",
            "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_k, %rd_t1;",
            "    ld.global.f32 %f_val, [%rd_t1];",
            "    mul.wide.u32 %rd_t1, %r_j, 4;",
            "    add.u64 %rd_p1, %rd_sBeta, %rd_t1;",
            "    ld.shared.f32 %f_a, [%rd_p1];",
            "    add.u64 %rd_p1, %rd_sExpG, %rd_t1;",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    add.u64 %rd_p1, %rd_sKinv, %rd_t1;",
            "    ld.shared.f32 %f_c, [%rd_p1];",
            "    mul.rn.f32 %f_a, %f_a, %f_b;",
            "    mul.rn.f32 %f_a, %f_a, %f_c;",
            "    mul.rn.f32 %f_val, %f_val, %f_a;",
            "    st.shared.f32 [%rd_p0], %f_val;",
            "    bra L_S9_LOAD_NEXT;",
            "L_S9_LOAD_Z:",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "L_S9_LOAD_NEXT:",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_S9_LOAD;",
            "L_S9_LOAD_SYNC:",
            "    bar.sync 0;",
            "    setp.lt.u32 %p_t0, %r_lane, %r_remd;",
            "    @!%p_t0 bra L_S9_NEXT_TILE;",
            "    add.u32 %r_off1, %r_d0, %r_lane;",
            "    mov.u32 %r_i, %r_wid;",
            "L_S9_MUL_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_c;",
            "    @%p_t0 bra L_S9_NEXT_TILE;",
            f"    mov.f32 %f_acc, {c_zero};",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_S9_STORE;",
            "    mul.wide.u32 %rd_t0, %r_i, 260;",
            "    add.u64 %rd_p0, %rd_sT, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_lane, 4;",
            "    add.u64 %rd_p1, %rd_sTile, %rd_t1;",
            "    mov.u32 %r_j, 0;",
            "    add.u32 %r_off0, %r_i, 1;",
            "    sub.s32 %r_rlim, %r_off0, 4;",
            "L_S9_MUL_J4:",
            "    setp.gt.s32 %p_t0, %r_j, %r_rlim;",
            "    @%p_t0 bra L_S9_MUL_J1;",
        ]
    )
    for k_u in range(4):
        lines.extend(
            [
                f"    ld.shared.f32 %f_a, [%rd_p0 + {k_u * 4}];",
                f"    ld.shared.f32 %f_b, [%rd_p1 + {k_u * 132}];",
                "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 16;",
            "    add.u64 %rd_p1, %rd_p1, 528;",
            "    add.u32 %r_j, %r_j, 4;",
            "    bra L_S9_MUL_J4;",
            "L_S9_MUL_J1:",
            "    setp.gt.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_S9_STORE;",
            "    ld.shared.f32 %f_a, [%rd_p0];",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            "    add.u64 %rd_p0, %rd_p0, 4;",
            "    add.u64 %rd_p1, %rd_p1, 132;",
            "    add.u32 %r_j, %r_j, 1;",
            "    bra L_S9_MUL_J1;",
            "L_S9_STORE:",
            "    mul.wide.u32 %rd_t0, %r_i, %r_dk;",
            "    cvt.u64.u32 %rd_t1, %r_off1;",
            "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_p0, %rd_w_base, %rd_t0;",
            "    st.global.f32 [%rd_p0], %f_acc;",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_S9_MUL_I;",
            "L_S9_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 32;",
            "    bra L_S9_TILE;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Section 4: Kernel 2 — `hlx_deltanet_chunk_state_out_f32` (Blackwell PTX)
# =============================================================================
def emit_deltanet_chunk_state_out_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_deltanet_chunk_state_out_f32` (`sm_120a` PTX 8.7 / `sm_121a` PTX 8.8).

    Persistent on-chip SMEM chunk state propagation + unrolled register-tiled intra-chunk causal
    attention (`0 B` local-memory spill, `46.5 KB` SMEM, 100% `CUDAGraph`-capturable, 1 launch):
      - `grid = ((D_v + 15) // 16, B * H_v, 1)`, `block = (256, 1, 1)` (8 warps, 16x16 2D tile)
      - Keeps `S_tile [D_k <= 256, 16]` on-chip in SMEM across ALL `N_chunks` chunks (ZERO
        intermediate HBM state reads/writes!)
      - Straight-line 16-FMA unrolled `Q @ K^T` + 4x-unrolled pointer-strided `W @ S`, `Q @ S`,
        `A @ U_tilde`, and `K^T @ U_tilde`!
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 41D Kernel 2: Persistent-State Chunkwise WY Causal Attention + Inter-Chunk State GEMM",
        ".visible .entry hlx_deltanet_chunk_state_out_f32(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k,",
        "    .param .u64 p_u,",
        "    .param .u64 p_w,",
        "    .param .u64 p_cum_g,",
        "    .param .u64 p_s_init,",
        "    .param .u64 p_ancestors_u64,",
        "    .param .u64 p_out,",
        "    .param .u64 p_s_final,",
        "    .param .u32 p_b,",
        "    .param .u32 p_t,",
        "    .param .u32 p_h_k,",
        "    .param .u32 p_h_v,",
        "    .param .u32 p_d_k,",
        "    .param .u32 p_d_v,",
        "    .param .u32 p_chunk_size,",
        "    .param .u32 p_n_chunks,",
        "    .param .u32 p_win_node,",
        "    .param .f32 p_eps_sq,",
        "    .param .f32 p_q_scale,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_S[4096];",     # 256 * 16 = 16,384 B (zero bank conflict)
        "    .shared .align 4 .f32 s_A[4160];",     # 64 * 65  = 16,640 B (causal attention A)
        "    .shared .align 4 .f32 s_Ut[1088];",    # 64 * 17  = 4,352 B  (U_tilde = U - W S)
        "    .shared .align 4 .f32 s_Q[1088];",     # 64 * 17  = 4,352 B  (W tile / Q_hat tile)
        "    .shared .align 4 .f32 s_K[1088];",     # 64 * 17  = 4,352 B  (K_hat tile)
        "    .shared .align 4 .f32 s_cum_g[64];",
        "    .shared .align 4 .f32 s_exp_g[64];",
        "    .shared .align 4 .f32 s_q_mult[64];",
        "    .shared .align 4 .f32 s_k_inv[64];",
        "    .shared .align 8 .u64 s_anc[64];",
        "    .reg .pred %p_l2norm, %p_tree, %p_has_s0, %p_col_ok, %p_t0, %p_t1, %p_under;",
        "    .reg .b32 %r_b, %r_t, %r_hk_dim, %r_hv_dim, %r_dk, %r_dv, %r_c, %r_nc, %r_win, %r_flags;",
        "    .reg .b32 %r_vtile, %r_bhv, %r_tid, %r_wid, %r_lane, %r_col, %r_rg, %r_dv_col;",
        "    .reg .b32 %r_bh_tot, %r_bi, %r_hv, %r_gqa, %r_hk;",
        "    .reg .b32 %r_cid, %r_t0, %r_rem, %r_L, %r_widx;",
        "    .reg .b32 %r_d0, %r_remd, %r_rlim, %r_i, %r_j, %r_r, %r_idx, %r_bt, %r_row;",
        "    .reg .b32 %r_off0, %r_off1, %r_sh0, %r_sh1, %r_n;",
        "    .reg .b64 %rd_q, %rd_k, %rd_u, %rd_w, %rd_cg, %rd_s0, %rd_anc, %rd_out, %rd_sf;",
        "    .reg .b64 %rd_sS, %rd_sA, %rd_sUt, %rd_sQ, %rd_sK, %rd_sCG, %rd_sEG, %rd_sQm, %rd_sKi, %rd_sAnc;",
        "    .reg .b64 %rd_s_base_s0, %rd_s_base_sf, %rd_cf, %rd_u_base, %rd_w_base, %rd_cg_base;",
        "    .reg .b64 %rd_anc_i, %rd_anc_w, %rd_bit, %rd_p0, %rd_p1, %rd_p2, %rd_t0, %rd_t1;",
        "    .reg .f32 %f_eps_sq, %f_qscale, %f_val, %f_acc, %f_acc2, %f_a, %f_b, %f_s, %f_ut;",
        "    .reg .f32 %f_t0, %f_t1, %f_t2, %f_exp, %f_peer, %f_gend, %f_egend, %f_s0;",
        "    .reg .f32 %f_a0, %f_a1, %f_a2, %f_a3;",
        "",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_k, [p_k];",
        "    ld.param.u64 %rd_u, [p_u];",
        "    ld.param.u64 %rd_w, [p_w];",
        "    ld.param.u64 %rd_cg, [p_cum_g];",
        "    ld.param.u64 %rd_s0, [p_s_init];",
        "    ld.param.u64 %rd_anc, [p_ancestors_u64];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u64 %rd_sf, [p_s_final];",
        "    ld.param.u32 %r_b, [p_b];",
        "    ld.param.u32 %r_t, [p_t];",
        "    ld.param.u32 %r_hk_dim, [p_h_k];",
        "    ld.param.u32 %r_hv_dim, [p_h_v];",
        "    ld.param.u32 %r_dk, [p_d_k];",
        "    ld.param.u32 %r_dv, [p_d_v];",
        "    ld.param.u32 %r_c, [p_chunk_size];",
        "    ld.param.u32 %r_nc, [p_n_chunks];",
        "    ld.param.u32 %r_win, [p_win_node];",
        "    ld.param.f32 %f_eps_sq, [p_eps_sq];",
        "    ld.param.f32 %f_qscale, [p_q_scale];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_vtile, %ctaid.x;",
        "    mov.u32 %r_bhv, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_wid, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    and.b32 %r_col, %r_tid, 15;",
        "    shr.u32 %r_rg, %r_tid, 4;",
        "    mul.lo.u32 %r_bh_tot, %r_b, %r_hv_dim;",
        "    setp.ge.u32 %p_t0, %r_bhv, %r_bh_tot;",
        "    @%p_t0 bra L_EXIT;",
        "    shl.b32 %r_dv_col, %r_vtile, 4;",
        "    setp.ge.u32 %p_t0, %r_dv_col, %r_dv;",
        "    @%p_t0 bra L_EXIT;",
        "    add.u32 %r_dv_col, %r_dv_col, %r_col;",
        "    setp.lt.u32 %p_col_ok, %r_dv_col, %r_dv;",
        "",
        "    div.u32 %r_bi, %r_bhv, %r_hv_dim;",
        "    rem.u32 %r_hv, %r_bhv, %r_hv_dim;",
        "    div.u32 %r_gqa, %r_hv_dim, %r_hk_dim;",
        "    div.u32 %r_hk, %r_hv, %r_gqa;",
        "",
        f"    and.b32 %r_i, %r_flags, {FLAG_L2_NORM_QK};",
        "    setp.ne.u32 %p_l2norm, %r_i, 0;",
        "    setp.ne.u64 %p_tree, %rd_anc, 0;",
        "    setp.ne.u64 %p_has_s0, %rd_s0, 0;",
        "",
        "    mov.u64 %rd_sS, s_S;",
        "    mov.u64 %rd_sA, s_A;",
        "    mov.u64 %rd_sUt, s_Ut;",
        "    mov.u64 %rd_sQ, s_Q;",
        "    mov.u64 %rd_sK, s_K;",
        "    mov.u64 %rd_sCG, s_cum_g;",
        "    mov.u64 %rd_sEG, s_exp_g;",
        "    mov.u64 %rd_sQm, s_q_mult;",
        "    mov.u64 %rd_sKi, s_k_inv;",
        "    mov.u64 %rd_sAnc, s_anc;",
        "",
        "    mul.wide.u32 %rd_t0, %r_bhv, %r_dk;",
        "    cvt.u64.u32 %rd_t1, %r_dv;",
        "    mul.lo.u64 %rd_t0, %rd_t0, %rd_t1;",
        "    shl.b64 %rd_t0, %rd_t0, 2;",
        "    add.u64 %rd_s_base_s0, %rd_s0, %rd_t0;",
        "    add.u64 %rd_s_base_sf, %rd_sf, %rd_t0;",
        "",
        "    // Init: Load S_init[0..D_k-1, dv_base..+15] into s_S (256 threads -> step 16)",
        "    mov.u32 %r_i, %r_rg;",
        "L_INIT_S:",
        "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
        "    @%p_t0 bra L_INIT_ANC;",
        "    shl.b32 %r_off0, %r_i, 4;",
        "    add.u32 %r_off0, %r_off0, %r_col;",
        "    mul.wide.u32 %rd_t0, %r_off0, 4;",
        "    add.u64 %rd_p0, %rd_sS, %rd_t0;",
        f"    mov.f32 %f_val, {c_zero};",
        "    @!%p_has_s0 bra L_INIT_S_ST;",
        "    @!%p_col_ok bra L_INIT_S_ST;",
        "    mul.wide.u32 %rd_t1, %r_i, %r_dv;",
        "    cvt.u64.u32 %rd_p1, %r_dv_col;",
        "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
        "    shl.b64 %rd_t1, %rd_t1, 2;",
        "    add.u64 %rd_t1, %rd_s_base_s0, %rd_t1;",
        "    ld.global.f32 %f_val, [%rd_t1];",
        "L_INIT_S_ST:",
        "    st.shared.f32 [%rd_p0], %f_val;",
        "    add.u32 %r_i, %r_i, 16;",
        "    bra L_INIT_S;",
        "",
        "L_INIT_ANC:",
        "    @!%p_tree bra L_INIT_SYNC;",
        "    setp.lt.u32 %p_t0, %r_tid, 64;",
        "    @!%p_t0 bra L_INIT_SYNC;",
        "    mul.wide.u32 %rd_t0, %r_tid, 8;",
        "    add.u64 %rd_p1, %rd_sAnc, %rd_t0;",
        "    setp.lt.u32 %p_t1, %r_tid, %r_c;",
        "    @!%p_t1 bra L_INIT_ANC_Z;",
        "    add.u64 %rd_p0, %rd_anc, %rd_t0;",
        "    ld.global.u64 %rd_anc_i, [%rd_p0];",
        "    st.shared.u64 [%rd_p1], %rd_anc_i;",
        "    bra L_INIT_SYNC;",
        "L_INIT_ANC_Z:",
        "    st.shared.u64 [%rd_p1], 0;",
        "L_INIT_SYNC:",
        "    bar.sync 0;",
        "",
        "    // Main Chunk Loop: c = 0 .. N_chunks - 1 (S stays resident in SMEM!)",
        "    mov.u32 %r_cid, 0;",
        "L_CHUNK_LOOP:",
        "    setp.ge.u32 %p_t0, %r_cid, %r_nc;",
        "    @%p_t0 bra L_WRITE_SF;",
        "    mul.lo.u32 %r_t0, %r_cid, %r_c;",
        "    setp.ge.u32 %p_t0, %r_t0, %r_t;",
        "    @%p_t0 bra L_WRITE_SF;",
        "    sub.u32 %r_rem, %r_t, %r_t0;",
        "    min.u32 %r_L, %r_c, %r_rem;",
        "",
        "    mul.wide.u32 %rd_cf, %r_bhv, %r_nc;",
        "    cvt.u64.u32 %rd_t0, %r_cid;",
        "    add.u64 %rd_cf, %rd_cf, %rd_t0;",
        "    cvt.u64.u32 %rd_t0, %r_c;",
        "    mul.lo.u64 %rd_t1, %rd_cf, %rd_t0;",
        "    shl.b64 %rd_p0, %rd_t1, 2;",
        "    add.u64 %rd_cg_base, %rd_cg, %rd_p0;",
        "    cvt.u64.u32 %rd_p0, %r_dv;",
        "    mul.lo.u64 %rd_p0, %rd_t1, %rd_p0;",
        "    shl.b64 %rd_p0, %rd_p0, 2;",
        "    add.u64 %rd_u_base, %rd_u, %rd_p0;",
        "    cvt.u64.u32 %rd_p0, %r_dk;",
        "    mul.lo.u64 %rd_p0, %rd_t1, %rd_p0;",
        "    shl.b64 %rd_p0, %rd_p0, 2;",
        "    add.u64 %rd_w_base, %rd_w, %rd_p0;",
        "",
        "    // Step 2a: Load cum_g[0..L-1] & compute exp(cum_g[0..L-1])",
        "    setp.lt.u32 %p_t0, %r_tid, 64;",
        "    @!%p_t0 bra L_C2A_NORM;",
        "    mul.wide.u32 %rd_t0, %r_tid, 4;",
        "    setp.lt.u32 %p_t1, %r_tid, %r_L;",
        "    @!%p_t1 bra L_C2A_ZERO;",
        "    add.u64 %rd_p0, %rd_cg_base, %rd_t0;",
        "    ld.global.f32 %f_val, [%rd_p0];",
        "    add.u64 %rd_p1, %rd_sCG, %rd_t0;",
        "    st.shared.f32 [%rd_p1], %f_val;",
    ]
    lines.extend(
        _emit_exact_exp_f32(
            "%f_val", "%f_exp", "%f_t0", "%f_t1", "%f_t2", "%r_n", "%p_under", "L_C2A_EXP_DONE"
        )
    )
    lines.extend(
        [
            "    add.u64 %rd_p1, %rd_sEG, %rd_t0;",
            "    st.shared.f32 [%rd_p1], %f_exp;",
            "    bra L_C2A_NORM;",
            "L_C2A_ZERO:",
            "    add.u64 %rd_p1, %rd_sCG, %rd_t0;",
            f"    st.shared.f32 [%rd_p1], {c_zero};",
            "    add.u64 %rd_p1, %rd_sEG, %rd_t0;",
            f"    st.shared.f32 [%rd_p1], {c_zero};",
            "",
            "    // Step 2b: Optional L2-norm of Q & K -> s_q_mult[i], s_k_inv[i] (8 warps parallel)",
            "L_C2A_NORM:",
            "    @%p_l2norm bra L_C2B_DO_NORM;",
            "    setp.lt.u32 %p_t0, %r_tid, 64;",
            "    @!%p_t0 bra L_C2C_ZERO_A;",
            "    mul.wide.u32 %rd_t0, %r_tid, 4;",
            "    add.u64 %rd_p0, %rd_sQm, %rd_t0;",
            "    st.shared.f32 [%rd_p0], %f_qscale;",
            "    add.u64 %rd_p0, %rd_sKi, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_one};",
            "    bra L_C2C_ZERO_A;",
            "L_C2B_DO_NORM:",
            "    mov.u32 %r_i, %r_wid;",
            "L_C2B_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_C2C_ZERO_A;",
            "    add.u32 %r_r, %r_t0, %r_i;",
            "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_r;",
            "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
            "    mul.wide.u32 %rd_t0, %r_row, %r_dk;",
            "    shl.b64 %rd_t0, %rd_t0, 2;",
            "    add.u64 %rd_p0, %rd_q, %rd_t0;",
            "    add.u64 %rd_p1, %rd_k, %rd_t0;",
            f"    mov.f32 %f_acc, {c_zero};",
            f"    mov.f32 %f_acc2, {c_zero};",
            "    mov.u32 %r_r, %r_lane;",
            "L_C2B_D:",
            "    setp.ge.u32 %p_t0, %r_r, %r_dk;",
            "    @%p_t0 bra L_C2B_RED;",
            "    mul.wide.u32 %rd_t1, %r_r, 4;",
            "    add.u64 %rd_t0, %rd_p0, %rd_t1;",
            "    ld.global.f32 %f_a, [%rd_t0];",
            "    add.u64 %rd_t0, %rd_p1, %rd_t1;",
            "    ld.global.f32 %f_b, [%rd_t0];",
            "    fma.rn.f32 %f_acc, %f_a, %f_a, %f_acc;",
            "    fma.rn.f32 %f_acc2, %f_b, %f_b, %f_acc2;",
            "    add.u32 %r_r, %r_r, 32;",
            "    bra L_C2B_D;",
            "L_C2B_RED:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_acc", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(_emit_warp_bfly_sum_f32("%f_acc2", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.append("    add.rn.f32 %f_acc, %f_acc, %f_eps_sq;")
    lines.append("    add.rn.f32 %f_acc2, %f_acc2, %f_eps_sq;")
    lines.extend(_emit_rsqrt_nr1_f32("%f_acc", "%f_a", "%f_t0", "%f_t1"))
    lines.extend(_emit_rsqrt_nr1_f32("%f_acc2", "%f_b", "%f_t0", "%f_t1"))
    lines.extend(
        [
            "    setp.eq.u32 %p_t0, %r_lane, 0;",
            "    @!%p_t0 bra L_C2B_NEXT;",
            "    mul.rn.f32 %f_a, %f_a, %f_qscale;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_p0, %rd_sQm, %rd_t0;",
            "    st.shared.f32 [%rd_p0], %f_a;",
            "    add.u64 %rd_p1, %rd_sKi, %rd_t0;",
            "    st.shared.f32 [%rd_p1], %f_b;",
            "L_C2B_NEXT:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_C2B_I;",
            "",
            "    // Step 2c: Zero s_A[0..4159] (256 threads)",
            "L_C2C_ZERO_A:",
            "    mov.u32 %r_idx, %r_tid;",
            "L_C2C_LOOP:",
            "    setp.ge.u32 %p_t0, %r_idx, 4160;",
            "    @%p_t0 bra L_C2C_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_p0, %rd_sA, %rd_t0;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_C2C_LOOP;",
            "L_C2C_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Step 2d (GEMM 1): U_tilde = U - W @ S into s_Ut[64 * 17] (4-row reg tile, 256T)",
            f"    mov.f32 %f_a0, {c_zero};",
            f"    mov.f32 %f_a1, {c_zero};",
            f"    mov.f32 %f_a2, {c_zero};",
            f"    mov.f32 %f_a3, {c_zero};",
            "    mov.u32 %r_d0, 0;",
            "L_G1_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dk;",
            "    @%p_t0 bra L_G1_WRITE_UT;",
            "    sub.u32 %r_remd, %r_dk, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 16;",
            "    add.u32 %r_off1, %r_d0, %r_col;",
            "    setp.lt.u32 %p_t1, %r_col, %r_remd;",
        ]
    )
    for m in range(4):
        lbl_z = f"L_G1_LWZ_{m}"
        lbl_s = f"L_G1_LWS_{m}"
        lines.extend(
            [
                f"    add.u32 %r_i, %r_rg, {16 * m};",
                "    mad.lo.u32 %r_off0, %r_i, 17, %r_col;",
                "    mul.wide.u32 %rd_t0, %r_off0, 4;",
                "    add.u64 %rd_p0, %rd_sQ, %rd_t0;",
                "    @!%p_t1 bra " + lbl_z + ";",
                "    setp.lt.u32 %p_t0, %r_i, %r_L;",
                "    @!%p_t0 bra " + lbl_z + ";",
                "    mul.wide.u32 %rd_t1, %r_i, %r_dk;",
                "    cvt.u64.u32 %rd_p1, %r_off1;",
                "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
                "    shl.b64 %rd_t1, %rd_t1, 2;",
                "    add.u64 %rd_t1, %rd_w_base, %rd_t1;",
                "    ld.global.f32 %f_val, [%rd_t1];",
                "    bra " + lbl_s + ";",
                f"{lbl_z}:",
                f"    mov.f32 %f_val, {c_zero};",
                f"{lbl_s}:",
                "    st.shared.f32 [%rd_p0], %f_val;",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    shl.b32 %r_idx, %r_d0, 4;",
            "    add.u32 %r_idx, %r_idx, %r_col;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_p0, %rd_sS, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_rg, 68;",
            "    add.u64 %rd_p1, %rd_sQ, %rd_t1;",
            "    setp.eq.u32 %p_t0, %r_remd, 16;",
            "    @!%p_t0 bra L_G1_TAIL_INIT;",
            "    // Fast 4x-unrolled pointer-strided 16-step FMA tile",
            "    mov.u32 %r_r, 0;",
            "L_G1_FMA_FAST:",
            "    setp.ge.u32 %p_t0, %r_r, 4;",
            "    @%p_t0 bra L_G1_NEXT_TILE;",
        ]
    )
    for k_u in range(4):
        lines.append(f"    ld.shared.f32 %f_s, [%rd_p0 + {k_u * 64}];")
        for m in range(4):
            lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 1088 + k_u * 4}];")
            lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_s, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 256;",
            "    add.u64 %rd_p1, %rd_p1, 16;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_G1_FMA_FAST;",
            "L_G1_TAIL_INIT:",
            "    mov.u32 %r_r, 0;",
            "L_G1_FMA_R:",
            "    setp.ge.u32 %p_t0, %r_r, %r_remd;",
            "    @%p_t0 bra L_G1_NEXT_TILE;",
            "    ld.shared.f32 %f_s, [%rd_p0];",
        ]
    )
    for m in range(4):
        lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 1088}];")
        lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_s, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 64;",
            "    add.u64 %rd_p1, %rd_p1, 4;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_G1_FMA_R;",
            "L_G1_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 16;",
            "    bra L_G1_TILE;",
            "",
            "L_G1_WRITE_UT:",
        ]
    )
    for m in range(4):
        lbl_z = f"L_G1_UTZ_{m}"
        lbl_s = f"L_G1_UTS_{m}"
        lines.extend(
            [
                f"    add.u32 %r_i, %r_rg, {16 * m};",
                "    mad.lo.u32 %r_off0, %r_i, 17, %r_col;",
                "    mul.wide.u32 %rd_t0, %r_off0, 4;",
                "    add.u64 %rd_p0, %rd_sUt, %rd_t0;",
                "    @!%p_col_ok bra " + lbl_z + ";",
                "    setp.lt.u32 %p_t0, %r_i, %r_L;",
                "    @!%p_t0 bra " + lbl_z + ";",
                "    mul.wide.u32 %rd_t1, %r_i, %r_dv;",
                "    cvt.u64.u32 %rd_p1, %r_dv_col;",
                "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
                "    shl.b64 %rd_t1, %rd_t1, 2;",
                "    add.u64 %rd_t1, %rd_u_base, %rd_t1;",
                "    ld.global.f32 %f_val, [%rd_t1];",
                f"    sub.rn.f32 %f_val, %f_val, %f_a{m};",
                "    bra " + lbl_s + ";",
                f"{lbl_z}:",
                f"    mov.f32 %f_val, {c_zero};",
                f"{lbl_s}:",
                "    st.shared.f32 [%rd_p0], %f_val;",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "",
            "    // Step 2e (GEMM 2a): Simultaneous Q_hat @ S + Straight-line 16-FMA A = tril(Q_hat @ K_hat^T)",
            f"    mov.f32 %f_a0, {c_zero};",
            f"    mov.f32 %f_a1, {c_zero};",
            f"    mov.f32 %f_a2, {c_zero};",
            f"    mov.f32 %f_a3, {c_zero};",
            "    mov.u32 %r_d0, 0;",
            "L_G2_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dk;",
            "    @%p_t0 bra L_G2_SCALE_A;",
            "    sub.u32 %r_remd, %r_dk, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 16;",
            "    add.u32 %r_off1, %r_d0, %r_col;",
            "    setp.lt.u32 %p_t1, %r_col, %r_remd;",
        ]
    )
    for m in range(4):
        lbl_z = f"L_G2_LQKZ_{m}"
        lbl_s = f"L_G2_LQKS_{m}"
        lines.extend(
            [
                f"    add.u32 %r_i, %r_rg, {16 * m};",
                "    mad.lo.u32 %r_off0, %r_i, 17, %r_col;",
                "    mul.wide.u32 %rd_t0, %r_off0, 4;",
                "    add.u64 %rd_p0, %rd_sQ, %rd_t0;",
                "    add.u64 %rd_p1, %rd_sK, %rd_t0;",
                "    @!%p_t1 bra " + lbl_z + ";",
                "    setp.lt.u32 %p_t0, %r_i, %r_L;",
                "    @!%p_t0 bra " + lbl_z + ";",
                "    add.u32 %r_j, %r_t0, %r_i;",
                "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_j;",
                "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
                "    mul.wide.u32 %rd_t1, %r_row, %r_dk;",
                "    cvt.u64.u32 %rd_t0, %r_off1;",
                "    add.u64 %rd_t1, %rd_t1, %rd_t0;",
                "    shl.b64 %rd_t1, %rd_t1, 2;",
                "    add.u64 %rd_t0, %rd_q, %rd_t1;",
                "    ld.global.f32 %f_a, [%rd_t0];",
                "    add.u64 %rd_t0, %rd_k, %rd_t1;",
                "    ld.global.f32 %f_b, [%rd_t0];",
                "    mul.wide.u32 %rd_t1, %r_i, 4;",
                "    add.u64 %rd_t0, %rd_sQm, %rd_t1;",
                "    ld.shared.f32 %f_val, [%rd_t0];",
                "    mul.rn.f32 %f_a, %f_a, %f_val;",
                "    add.u64 %rd_t0, %rd_sKi, %rd_t1;",
                "    ld.shared.f32 %f_val, [%rd_t0];",
                "    mul.rn.f32 %f_b, %f_b, %f_val;",
                "    bra " + lbl_s + ";",
                f"{lbl_z}:",
                f"    mov.f32 %f_a, {c_zero};",
                f"    mov.f32 %f_b, {c_zero};",
                f"{lbl_s}:",
                "    st.shared.f32 [%rd_p0], %f_a;",
                "    st.shared.f32 [%rd_p1], %f_b;",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    // (i) Accumulate Q_hat @ S into %f_a0..%f_a3 (4x unrolled)",
            "    shl.b32 %r_idx, %r_d0, 4;",
            "    add.u32 %r_idx, %r_idx, %r_col;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_p0, %rd_sS, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_rg, 68;",
            "    add.u64 %rd_p1, %rd_sQ, %rd_t1;",
            "    setp.eq.u32 %p_t0, %r_remd, 16;",
            "    @!%p_t0 bra L_G2_QS_TAIL_INIT;",
            "    mov.u32 %r_r, 0;",
            "L_G2_QS_FAST:",
            "    setp.ge.u32 %p_t0, %r_r, 4;",
            "    @%p_t0 bra L_G2_QK_A;",
        ]
    )
    for k_u in range(4):
        lines.append(f"    ld.shared.f32 %f_s, [%rd_p0 + {k_u * 64}];")
        for m in range(4):
            lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 1088 + k_u * 4}];")
            lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_s, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 256;",
            "    add.u64 %rd_p1, %rd_p1, 16;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_G2_QS_FAST;",
            "L_G2_QS_TAIL_INIT:",
            "    mov.u32 %r_r, 0;",
            "L_G2_QS_R:",
            "    setp.ge.u32 %p_t0, %r_r, %r_remd;",
            "    @%p_t0 bra L_G2_QK_A;",
            "    ld.shared.f32 %f_s, [%rd_p0];",
        ]
    )
    for m in range(4):
        lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 1088}];")
        lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_s, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 64;",
            "    add.u64 %rd_p1, %rd_p1, 4;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_G2_QS_R;",
            "",
            "    // (ii) Lower-triangular A[i, j] += Q_hat[i] . K_hat[j] (8 warps, 16-FMA straight-line!)",
            "L_G2_QK_A:",
            "    mov.u32 %r_i, %r_wid;",
            "L_G2_A_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_G2_NEXT_TILE;",
            "    @!%p_tree bra L_G2_A_J_INIT;",
            "    mul.wide.u32 %rd_t0, %r_i, 8;",
            "    add.u64 %rd_p0, %rd_sAnc, %rd_t0;",
            "    ld.shared.u64 %rd_anc_i, [%rd_p0];",
            "L_G2_A_J_INIT:",
            "    mov.u32 %r_j, %r_lane;",
            "L_G2_A_J:",
            "    setp.gt.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_G2_A_NEXT_I;",
            "    @!%p_tree bra L_G2_A_DOT;",
            "    shr.u64 %rd_bit, %rd_anc_i, %r_j;",
            "    and.b64 %rd_bit, %rd_bit, 1;",
            "    setp.eq.u64 %p_t0, %rd_bit, 0;",
            "    @%p_t0 bra L_G2_A_NEXT_J;",
            "L_G2_A_DOT:",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_j;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sA, %rd_t0;",
            "    ld.shared.f32 %f_acc, [%rd_p0];",
            "    mul.wide.u32 %rd_t1, %r_i, 68;",
            "    add.u64 %rd_p1, %rd_sQ, %rd_t1;",
            "    mul.wide.u32 %rd_t1, %r_j, 68;",
            "    add.u64 %rd_p2, %rd_sK, %rd_t1;",
            "    setp.eq.u32 %p_t0, %r_remd, 16;",
            "    @!%p_t0 bra L_G2_A_TAIL_INIT;",
        ]
    )
    for k_u in range(16):
        bo = k_u * 4
        lines.extend(
            [
                f"    ld.shared.f32 %f_a, [%rd_p1 + {bo}];",
                f"    ld.shared.f32 %f_b, [%rd_p2 + {bo}];",
                "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            ]
        )
    lines.extend(
        [
            "    bra L_G2_A_ST;",
            "L_G2_A_TAIL_INIT:",
            "    mov.u32 %r_r, 0;",
            "L_G2_A_R:",
            "    setp.ge.u32 %p_t0, %r_r, %r_remd;",
            "    @%p_t0 bra L_G2_A_ST;",
            "    ld.shared.f32 %f_a, [%rd_p1];",
            "    ld.shared.f32 %f_b, [%rd_p2];",
            "    fma.rn.f32 %f_acc, %f_a, %f_b, %f_acc;",
            "    add.u64 %rd_p1, %rd_p1, 4;",
            "    add.u64 %rd_p2, %rd_p2, 4;",
            "    add.u32 %r_r, %r_r, 1;",
            "    bra L_G2_A_R;",
            "L_G2_A_ST:",
            "    st.shared.f32 [%rd_p0], %f_acc;",
            "L_G2_A_NEXT_J:",
            "    add.u32 %r_j, %r_j, 32;",
            "    bra L_G2_A_J;",
            "L_G2_A_NEXT_I:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_G2_A_I;",
            "L_G2_NEXT_TILE:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 16;",
            "    bra L_G2_TILE;",
            "",
            "    // Scale strictly lower triangle of A: A[i, j] *= exp(G_i - G_j) (8 warps)",
            "L_G2_SCALE_A:",
            "    add.u32 %r_i, %r_wid, 1;",
            "L_G2_SA_I:",
            "    setp.ge.u32 %p_t0, %r_i, %r_L;",
            "    @%p_t0 bra L_G2_SA_SYNC;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    add.u64 %rd_p0, %rd_sCG, %rd_t0;",
            "    ld.shared.f32 %f_a, [%rd_p0];",
            "    @!%p_tree bra L_G2_SA_J_INIT;",
            "    mul.wide.u32 %rd_t0, %r_i, 8;",
            "    add.u64 %rd_p0, %rd_sAnc, %rd_t0;",
            "    ld.shared.u64 %rd_anc_i, [%rd_p0];",
            "L_G2_SA_J_INIT:",
            "    mov.u32 %r_j, %r_lane;",
            "L_G2_SA_J:",
            "    setp.ge.u32 %p_t0, %r_j, %r_i;",
            "    @%p_t0 bra L_G2_SA_NEXT_I;",
            "    mad.lo.u32 %r_off0, %r_i, 65, %r_j;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sA, %rd_t0;",
            "    @!%p_tree bra L_G2_SA_DO;",
            "    shr.u64 %rd_bit, %rd_anc_i, %r_j;",
            "    and.b64 %rd_bit, %rd_bit, 1;",
            "    setp.eq.u64 %p_t0, %rd_bit, 0;",
            "    @!%p_t0 bra L_G2_SA_DO;",
            f"    st.shared.f32 [%rd_p0], {c_zero};",
            "    bra L_G2_SA_NEXT_J;",
            "L_G2_SA_DO:",
            "    mul.wide.u32 %rd_t1, %r_j, 4;",
            "    add.u64 %rd_p1, %rd_sCG, %rd_t1;",
            "    ld.shared.f32 %f_b, [%rd_p1];",
            "    sub.rn.f32 %f_b, %f_a, %f_b;",
        ]
    )
    lines.extend(
        _emit_exact_exp_f32(
            "%f_b", "%f_exp", "%f_t0", "%f_t1", "%f_t2", "%r_n", "%p_under", "L_G2_SA_EXP_DONE"
        )
    )
    lines.extend(
        [
            "    ld.shared.f32 %f_val, [%rd_p0];",
            "    mul.rn.f32 %f_val, %f_val, %f_exp;",
            "    st.shared.f32 [%rd_p0], %f_val;",
            "L_G2_SA_NEXT_J:",
            "    add.u32 %r_j, %r_j, 32;",
            "    bra L_G2_SA_J;",
            "L_G2_SA_NEXT_I:",
            "    add.u32 %r_i, %r_i, 8;",
            "    bra L_G2_SA_I;",
            "L_G2_SA_SYNC:",
            "    bar.sync 0;",
            "",
            "    // Step 2f (GEMM 2b): O_chunk = diag(exp(G)) (Q_hat @ S) + A @ U_tilde (4x unrolled)",
            "    mul.wide.u32 %rd_t0, %r_rg, 4;",
            "    add.u64 %rd_p0, %rd_sEG, %rd_t0;",
        ]
    )
    for m in range(4):
        lines.extend(
            [
                f"    ld.shared.f32 %f_val, [%rd_p0 + {m * 64}];",
                f"    mul.rn.f32 %f_a{m}, %f_a{m}, %f_val;",
            ]
        )
    lines.extend(
        [
            "    mul.wide.u32 %rd_t0, %r_col, 4;",
            "    add.u64 %rd_p0, %rd_sUt, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_rg, 260;",
            "    add.u64 %rd_p1, %rd_sA, %rd_t1;",
            "    mov.u32 %r_j, 0;",
            "    sub.s32 %r_rlim, %r_L, 4;",
            "L_G2B_J4:",
            "    setp.gt.s32 %p_t0, %r_j, %r_rlim;",
            "    @%p_t0 bra L_G2B_J1;",
        ]
    )
    for k_u in range(4):
        lines.append(f"    ld.shared.f32 %f_ut, [%rd_p0 + {k_u * 68}];")
        for m in range(4):
            lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 4160 + k_u * 4}];")
            lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_ut, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 272;",
            "    add.u64 %rd_p1, %rd_p1, 16;",
            "    add.u32 %r_j, %r_j, 4;",
            "    bra L_G2B_J4;",
            "L_G2B_J1:",
            "    setp.ge.u32 %p_t0, %r_j, %r_L;",
            "    @%p_t0 bra L_G2B_STORE;",
            "    ld.shared.f32 %f_ut, [%rd_p0];",
        ]
    )
    for m in range(4):
        lines.append(f"    ld.shared.f32 %f_val, [%rd_p1 + {m * 4160}];")
        lines.append(f"    fma.rn.f32 %f_a{m}, %f_val, %f_ut, %f_a{m};")
    lines.extend(
        [
            "    add.u64 %rd_p0, %rd_p0, 68;",
            "    add.u64 %rd_p1, %rd_p1, 4;",
            "    add.u32 %r_j, %r_j, 1;",
            "    bra L_G2B_J1;",
            "",
            "L_G2B_STORE:",
            "    @!%p_col_ok bra L_G3_PREP;",
        ]
    )
    for m in range(4):
        lbl_skip = f"L_G2B_SK_{m}"
        lines.extend(
            [
                f"    add.u32 %r_i, %r_rg, {16 * m};",
                "    setp.lt.u32 %p_t0, %r_i, %r_L;",
                "    @!%p_t0 bra " + lbl_skip + ";",
                "    add.u32 %r_j, %r_t0, %r_i;",
                "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_j;",
                "    mad.lo.u32 %r_row, %r_bt, %r_hv_dim, %r_hv;",
                "    mul.wide.u32 %rd_t0, %r_row, %r_dv;",
                "    cvt.u64.u32 %rd_t1, %r_dv_col;",
                "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
                "    shl.b64 %rd_t0, %rd_t0, 2;",
                "    add.u64 %rd_p0, %rd_out, %rd_t0;",
                f"    st.global.f32 [%rd_p0], %f_a{m};",
                f"{lbl_skip}:",
            ]
        )
    lines.extend(
        [
            "",
            "    // Step 2g (GEMM 3): S <- exp(G_w) S + sum_{j} exp(G_w - G_j) K_hat[j]^T U_tilde[j]",
            "L_G3_PREP:",
            "    bar.sync 0;",
            "    sub.u32 %r_widx, %r_L, 1;",
            "    @!%p_tree bra L_G3_GEND;",
            "    setp.lt.u32 %p_t0, %r_win, %r_L;",
            "    selp.u32 %r_widx, %r_win, %r_widx, %p_t0;",
            "    mul.wide.u32 %rd_t0, %r_widx, 8;",
            "    add.u64 %rd_p0, %rd_sAnc, %rd_t0;",
            "    ld.shared.u64 %rd_anc_w, [%rd_p0];",
            "L_G3_GEND:",
            "    mul.wide.u32 %rd_t0, %r_widx, 4;",
            "    add.u64 %rd_p0, %rd_sCG, %rd_t0;",
            "    ld.shared.f32 %f_gend, [%rd_p0];",
            "    add.u64 %rd_p0, %rd_sEG, %rd_t0;",
            "    ld.shared.f32 %f_egend, [%rd_p0];",
            "",
            "    // Scale s_Ut[j, col] *= exp(G_w - G_j) in-place (4 rows/thread)",
        ]
    )
    for m in range(4):
        lbl_done = f"L_G3_SU_D_{m}"
        lbl_z = f"L_G3_SU_Z_{m}"
        lbl_do = f"L_G3_SU_DO_{m}"
        lbl_exp = f"L_G3_SU_EXP_{m}"
        lines.extend(
            [
                f"    add.u32 %r_j, %r_rg, {16 * m};",
                "    setp.lt.u32 %p_t0, %r_j, %r_L;",
                "    @!%p_t0 bra " + lbl_done + ";",
                "    mad.lo.u32 %r_off0, %r_j, 17, %r_col;",
                "    mul.wide.u32 %rd_t0, %r_off0, 4;",
                "    add.u64 %rd_p0, %rd_sUt, %rd_t0;",
                "    @!%p_tree bra " + lbl_do + ";",
                "    shr.u64 %rd_bit, %rd_anc_w, %r_j;",
                "    and.b64 %rd_bit, %rd_bit, 1;",
                "    setp.eq.u64 %p_t0, %rd_bit, 0;",
                "    @%p_t0 bra " + lbl_z + ";",
                f"{lbl_do}:",
                "    mul.wide.u32 %rd_t1, %r_j, 4;",
                "    add.u64 %rd_p1, %rd_sCG, %rd_t1;",
                "    ld.shared.f32 %f_b, [%rd_p1];",
                "    sub.rn.f32 %f_b, %f_gend, %f_b;",
            ]
        )
        lines.extend(
            _emit_exact_exp_f32(
                "%f_b", "%f_exp", "%f_t0", "%f_t1", "%f_t2", "%r_n", "%p_under", lbl_exp
            )
        )
        lines.extend(
            [
                "    ld.shared.f32 %f_val, [%rd_p0];",
                "    mul.rn.f32 %f_val, %f_val, %f_exp;",
                "    st.shared.f32 [%rd_p0], %f_val;",
                "    bra " + lbl_done + ";",
                f"{lbl_z}:",
                f"    st.shared.f32 [%rd_p0], {c_zero};",
                f"{lbl_done}:",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "",
            "    // Update s_S[0..D_k-1, 0..15] in tiles of 16 rows along D_k (1 row/thread, 4x unroll)",
            "    mov.u32 %r_d0, 0;",
            "L_G3_TILE:",
            "    setp.ge.u32 %p_t0, %r_d0, %r_dk;",
            "    @%p_t0 bra L_CHUNK_NEXT;",
            "    sub.u32 %r_remd, %r_dk, %r_d0;",
            "    min.u32 %r_remd, %r_remd, 16;",
            "    add.u32 %r_off1, %r_d0, %r_col;",
            "    setp.lt.u32 %p_t1, %r_col, %r_remd;",
        ]
    )
    for m in range(4):
        lbl_z = f"L_G3_LKZ_{m}"
        lbl_s = f"L_G3_LKS_{m}"
        lines.extend(
            [
                f"    add.u32 %r_i, %r_rg, {16 * m};",
                "    mad.lo.u32 %r_off0, %r_i, 17, %r_col;",
                "    mul.wide.u32 %rd_t0, %r_off0, 4;",
                "    add.u64 %rd_p0, %rd_sK, %rd_t0;",
                "    @!%p_t1 bra " + lbl_z + ";",
                "    setp.lt.u32 %p_t0, %r_i, %r_L;",
                "    @!%p_t0 bra " + lbl_z + ";",
                "    add.u32 %r_j, %r_t0, %r_i;",
                "    mad.lo.u32 %r_bt, %r_bi, %r_t, %r_j;",
                "    mad.lo.u32 %r_row, %r_bt, %r_hk_dim, %r_hk;",
                "    mul.wide.u32 %rd_t1, %r_row, %r_dk;",
                "    cvt.u64.u32 %rd_p1, %r_off1;",
                "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
                "    shl.b64 %rd_t1, %rd_t1, 2;",
                "    add.u64 %rd_t1, %rd_k, %rd_t1;",
                "    ld.global.f32 %f_b, [%rd_t1];",
                "    mul.wide.u32 %rd_t1, %r_i, 4;",
                "    add.u64 %rd_p1, %rd_sKi, %rd_t1;",
                "    ld.shared.f32 %f_val, [%rd_p1];",
                "    mul.rn.f32 %f_b, %f_b, %f_val;",
                "    bra " + lbl_s + ";",
                f"{lbl_z}:",
                f"    mov.f32 %f_b, {c_zero};",
                f"{lbl_s}:",
                "    st.shared.f32 [%rd_p0], %f_b;",
            ]
        )
    lines.extend(
        [
            "    bar.sync 0;",
            "    setp.lt.u32 %p_t1, %r_rg, %r_remd;",
            "    @!%p_t1 bra L_G3_SYNC_NEXT;",
            "    add.u32 %r_i, %r_d0, %r_rg;",
            "    shl.b32 %r_off0, %r_i, 4;",
            "    add.u32 %r_off0, %r_off0, %r_col;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sS, %rd_t0;",
            "    ld.shared.f32 %f_s0, [%rd_p0];",
            "    mul.rn.f32 %f_s0, %f_s0, %f_egend;",
            "    mul.wide.u32 %rd_t0, %r_col, 4;",
            "    add.u64 %rd_p1, %rd_sUt, %rd_t0;",
            "    mul.wide.u32 %rd_t1, %r_rg, 4;",
            "    add.u64 %rd_p2, %rd_sK, %rd_t1;",
            "    mov.u32 %r_j, 0;",
            "    sub.s32 %r_rlim, %r_L, 4;",
            "L_G3_ACC_J4:",
            "    setp.gt.s32 %p_t0, %r_j, %r_rlim;",
            "    @%p_t0 bra L_G3_ACC_J1;",
        ]
    )
    for k_u in range(4):
        bo = k_u * 68
        lines.extend(
            [
                f"    ld.shared.f32 %f_ut, [%rd_p1 + {bo}];",
                f"    ld.shared.f32 %f_a, [%rd_p2 + {bo}];",
                "    fma.rn.f32 %f_s0, %f_a, %f_ut, %f_s0;",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_p1, %rd_p1, 272;",
            "    add.u64 %rd_p2, %rd_p2, 272;",
            "    add.u32 %r_j, %r_j, 4;",
            "    bra L_G3_ACC_J4;",
            "L_G3_ACC_J1:",
            "    setp.ge.u32 %p_t0, %r_j, %r_L;",
            "    @%p_t0 bra L_G3_ST_S;",
            "    ld.shared.f32 %f_ut, [%rd_p1];",
            "    ld.shared.f32 %f_a, [%rd_p2];",
            "    fma.rn.f32 %f_s0, %f_a, %f_ut, %f_s0;",
            "    add.u64 %rd_p1, %rd_p1, 68;",
            "    add.u64 %rd_p2, %rd_p2, 68;",
            "    add.u32 %r_j, %r_j, 1;",
            "    bra L_G3_ACC_J1;",
            "L_G3_ST_S:",
            "    st.shared.f32 [%rd_p0], %f_s0;",
            "L_G3_SYNC_NEXT:",
            "    bar.sync 0;",
            "    add.u32 %r_d0, %r_d0, 16;",
            "    bra L_G3_TILE;",
            "",
            "L_CHUNK_NEXT:",
            "    add.u32 %r_cid, %r_cid, 1;",
            "    bra L_CHUNK_LOOP;",
            "",
            "    // Epilogue: Write final s_S[0..D_k-1, dv_base..+15] to p_s_final (step 16)",
            "L_WRITE_SF:",
            "    setp.ne.u64 %p_t0, %rd_sf, 0;",
            "    @!%p_t0 bra L_EXIT;",
            "    @!%p_col_ok bra L_EXIT;",
            "    mov.u32 %r_i, %r_rg;",
            "L_WSF_LOOP:",
            "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
            "    @%p_t0 bra L_EXIT;",
            "    shl.b32 %r_off0, %r_i, 4;",
            "    add.u32 %r_off0, %r_off0, %r_col;",
            "    mul.wide.u32 %rd_t0, %r_off0, 4;",
            "    add.u64 %rd_p0, %rd_sS, %rd_t0;",
            "    ld.shared.f32 %f_val, [%rd_p0];",
            "    mul.wide.u32 %rd_t1, %r_i, %r_dv;",
            "    cvt.u64.u32 %rd_p1, %r_dv_col;",
            "    add.u64 %rd_t1, %rd_t1, %rd_p1;",
            "    shl.b64 %rd_t1, %rd_t1, 2;",
            "    add.u64 %rd_t1, %rd_s_base_sf, %rd_t1;",
            "    st.global.f32 [%rd_t1], %f_val;",
            "    add.u32 %r_i, %r_i, 16;",
            "    bra L_WSF_LOOP;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_chunk_wy_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit real `ptxas`-ready Blackwell PTX 8.7/8.8 for one of the 2 Wave 41D kernels."""
    if kernel_name == "hlx_deltanet_wy_tril_solve_f32":
        return emit_deltanet_wy_tril_solve_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_deltanet_chunk_state_out_f32":
        return emit_deltanet_chunk_state_out_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Chunk-WY kernel {kernel_name!r}; expected one of {CHUNK_WY_CUBIN_KERNELS}"
    )


# =============================================================================
# Section 5: Exact FP64 Sequential & Chunkwise WY Reference Implementations
# =============================================================================
def _to_f64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float64).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64))


def _wrap_like_f32(arr: "np.ndarray", template: Any) -> Any:
    np = _get_numpy()
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    if _is_torch_tensor(template):
        torch = _get_torch()
        return torch.from_numpy(arr32.copy()).to(device=template.device, dtype=torch.float32)
    return arr32


def _normalize_inputs_4d(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    s_init: Any | None = None,
) -> tuple[bool, Any, Any, Any, Any, Any, Any | None]:
    """Accept either 3D `[T, H, D]` (+ `[H, D_k, D_v]`) or 4D `[B, T, H, D]` (+ `[B, H, D_k, D_v]`)."""
    ndim = int(q.ndim)
    if ndim == 3:
        s0 = s_init[None, ...] if s_init is not None else None
        return True, q[None, ...], k[None, ...], v[None, ...], log_decay[None, ...], beta[None, ...], s0
    if ndim == 4:
        return False, q, k, v, log_decay, beta, s_init
    raise ValueError(f"Expected 3D [T, H, D] or 4D [B, T, H, D] tensors, got ndim={ndim}")


def _validate_deltanet_shapes(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    g_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    s_shape: tuple[int, ...] | None,
) -> tuple[int, int, int, int, int, int]:
    if len(q_shape) != 4 or k_shape != q_shape:
        raise ValueError(f"q {q_shape} and k {k_shape} must both be 4D [B, T, H_k, D_k]")
    B, T, H_k, D_k = (int(x) for x in q_shape)
    if B < 1 or T < 1 or H_k < 1 or D_k < 1:
        raise ValueError(f"All dimensions must be >= 1, got q shape {q_shape}")
    if len(v_shape) != 4 or int(v_shape[0]) != B or int(v_shape[1]) != T:
        raise ValueError(f"v shape {v_shape} incompatible with B={B}, T={T}")
    H_v, D_v = int(v_shape[2]), int(v_shape[3])
    if H_v < H_k or (H_v % H_k) != 0 or D_v < 1:
        raise ValueError(f"H_v ({H_v}) must be a positive multiple of H_k ({H_k}), D_v >= 1")
    if g_shape != (B, T, H_v) or b_shape != (B, T, H_v):
        raise ValueError(
            f"log_decay {g_shape} and beta {b_shape} must both have shape {(B, T, H_v)}"
        )
    if s_shape is not None and s_shape != (B, H_v, D_k, D_v):
        raise ValueError(f"s_init must have shape {(B, H_v, D_k, D_v)}, got {s_shape}")
    return B, T, H_k, H_v, D_k, D_v


def ref_deltanet_sequential_fp64(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    *,
    s_init: Any | None = None,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
    return_fp64: bool = False,
) -> tuple[Any, Any]:
    """Exact sequential token-by-token FP64 GatedDeltaNet oracle (ground truth, zero chunking).

    Exact recurrence per token `t`:
        g_t = exp(log_decay_t)
        S_t = g_t * S_{t-1} + beta_t * k_t (x) (v_t - g_t * S_{t-1}^T k_t)
        o_t = S_t^T q_t
    """
    np = _get_numpy()
    unbatched, q4, k4, v4, g4, b4, s4 = _normalize_inputs_4d(q, k, v, log_decay, beta, s_init)
    q64 = _to_f64_np(q4)
    k64 = _to_f64_np(k4)
    v64 = _to_f64_np(v4)
    g64 = _to_f64_np(g4)
    b64 = _to_f64_np(b4)
    s64 = _to_f64_np(s4) if s4 is not None else None
    B, T, H_k, H_v, D_k, D_v = _validate_deltanet_shapes(
        q64.shape, k64.shape, v64.shape, g64.shape, b64.shape, None if s64 is None else s64.shape
    )
    gqa = H_v // H_k
    eff_q_scale = (1.0 / math.sqrt(float(D_k))) if (q_scale is None and l2_norm_qk) else (1.0 if q_scale is None else float(q_scale))

    S = np.zeros((B, H_v, D_k, D_v), dtype=np.float64) if s64 is None else s64.copy()
    O = np.empty((B, T, H_v, D_v), dtype=np.float64)

    for b in range(B):
        for h_v in range(H_v):
            h_k = h_v // gqa
            s_cur = S[b, h_v]
            for t in range(T):
                qt = q64[b, t, h_k]
                kt = k64[b, t, h_k]
                if l2_norm_qk:
                    qt = qt / math.sqrt(float(np.dot(qt, qt)) + float(eps_sq))
                    kt = kt / math.sqrt(float(np.dot(kt, kt)) + float(eps_sq))
                qt = qt * eff_q_scale
                vt = v64[b, t, h_v]
                gt_log = float(g64[b, t, h_v])
                gt = 0.0 if gt_log < -87.0 else math.exp(min(gt_log, 88.0))
                bt = float(b64[b, t, h_v])
                s_dec = gt * s_cur
                pred = s_dec.T @ kt
                u_eff = bt * (vt - pred)
                s_cur = s_dec + np.outer(kt, u_eff)
                O[b, t, h_v] = s_cur.T @ qt
            S[b, h_v] = s_cur

    if unbatched:
        O = O[0]
        S = S[0]
    if return_fp64:
        if _is_torch_tensor(q):
            torch = _get_torch()
            return (
                torch.from_numpy(O.copy()).to(device=q.device, dtype=torch.float64),
                torch.from_numpy(S.copy()).to(device=q.device, dtype=torch.float64),
            )
        return O, S
    return _wrap_like_f32(O, q), _wrap_like_f32(S, q)


def ref_deltanet_wy_tril_solve(
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    *,
    chunk_size: int = 64,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    ancestors_u64: Sequence[int] | Any | None = None,
    return_m_inv: bool = True,
) -> dict[str, Any]:
    """Exact CPU reference for Kernel 1 (`hlx_deltanet_wy_tril_solve_f32`)."""
    np = _get_numpy()
    c = int(chunk_size)
    if c < 1 or c > MAX_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {c}")

    k64 = _to_f64_np(k)
    v64 = _to_f64_np(v)
    g64 = _to_f64_np(log_decay)
    b64 = _to_f64_np(beta)
    B, T, H_k, H_v, D_k, D_v = _validate_deltanet_shapes(
        k64.shape, k64.shape, v64.shape, g64.shape, b64.shape, None
    )
    gqa = H_v // H_k
    n_chunks = (T + c - 1) // c

    anc_list: list[int] | None = None
    if ancestors_u64 is not None:
        if n_chunks != 1:
            raise ValueError("Tree ancestor mask mode requires T <= chunk_size (n_chunks == 1)")
        if _is_torch_tensor(ancestors_u64):
            anc_list = [int(x) & _U64_MASK for x in ancestors_u64.detach().to("cpu").reshape(-1).tolist()]
        else:
            anc_list = [int(x) & _U64_MASK for x in ancestors_u64]
        if len(anc_list) < T:
            raise ValueError(f"ancestors_u64 length {len(anc_list)} < T={T}")

    cum_g = np.zeros((B, H_v, n_chunks, c), dtype=np.float64)
    u_out = np.zeros((B, H_v, n_chunks, c, D_v), dtype=np.float64)
    w_out = np.zeros((B, H_v, n_chunks, c, D_k), dtype=np.float64)
    m_inv = np.zeros((B, H_v, n_chunks, c, c), dtype=np.float64) if return_m_inv else None

    for b in range(B):
        for h_v in range(H_v):
            h_k = h_v // gqa
            for cid in range(n_chunks):
                t0 = cid * c
                L = min(c, T - t0)
                k_c = k64[b, t0 : t0 + L, h_k].copy()
                v_c = v64[b, t0 : t0 + L, h_v]
                g_c = g64[b, t0 : t0 + L, h_v]
                beta_c = b64[b, t0 : t0 + L, h_v]

                if l2_norm_qk:
                    norms = np.sqrt(np.sum(k_c * k_c, axis=-1, keepdims=True) + float(eps_sq))
                    k_c = k_c / norms

                if anc_list is None:
                    G = np.cumsum(g_c)
                    strict_mask = np.tril(np.ones((L, L), dtype=np.float64), k=-1)
                else:
                    G = np.zeros((L,), dtype=np.float64)
                    strict_mask = np.zeros((L, L), dtype=np.float64)
                    for i in range(L):
                        mi = anc_list[i]
                        s_g = 0.0
                        for j in range(L):
                            if (mi >> j) & 1:
                                s_g += float(g_c[j])
                                if j < i:
                                    strict_mask[i, j] = 1.0
                        G[i] = s_g

                cum_g[b, h_v, cid, :L] = G
                exp_G = np.where(G < -87.0, 0.0, np.exp(np.clip(G, -87.0, 88.0)))

                gram = k_c @ k_c.T
                diff_G = G[:, None] - G[None, :]
                decay = np.where(
                    strict_mask > 0.0,
                    np.where(diff_G < -87.0, 0.0, np.exp(np.clip(diff_G, -87.0, 88.0))),
                    0.0,
                )
                T_mat = beta_c[:, None] * decay * gram * strict_mask

                # Exact forward substitution M = (I + T)^{-1}
                M = np.eye(L, dtype=np.float64)
                for i in range(1, L):
                    M[i, :i] = -(T_mat[i, :i] @ M[:i, :i])

                if m_inv is not None:
                    m_inv[b, h_v, cid, :L, :L] = M

                u_out[b, h_v, cid, :L, :] = M @ (beta_c[:, None] * v_c)
                w_out[b, h_v, cid, :L, :] = M @ ((beta_c * exp_G)[:, None] * k_c)

    res: dict[str, Any] = {
        "cum_g": _wrap_like_f32(cum_g, k),
        "u": _wrap_like_f32(u_out, k),
        "w": _wrap_like_f32(w_out, k),
    }
    if m_inv is not None:
        res["m_inv"] = _wrap_like_f32(m_inv, k)
    return res


def ref_deltanet_chunk_state_out(
    q: Any,
    k: Any,
    u: Any,
    w: Any,
    cum_g: Any,
    *,
    s_init: Any | None = None,
    chunk_size: int = 64,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
    ancestors_u64: Sequence[int] | Any | None = None,
    win_node: int | None = None,
) -> tuple[Any, Any]:
    """Exact CPU reference for Kernel 2 (`hlx_deltanet_chunk_state_out_f32`)."""
    np = _get_numpy()
    c = int(chunk_size)
    if c < 1 or c > MAX_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {c}")

    q64 = _to_f64_np(q)
    k64 = _to_f64_np(k)
    u64 = _to_f64_np(u)
    w64 = _to_f64_np(w)
    cg64 = _to_f64_np(cum_g)
    s64 = _to_f64_np(s_init) if s_init is not None else None

    B, T, H_k, D_k = (int(x) for x in q64.shape)
    H_v = int(u64.shape[1])
    n_chunks = int(u64.shape[2])
    D_v = int(u64.shape[4])
    gqa = H_v // H_k
    eff_q_scale = (1.0 / math.sqrt(float(D_k))) if (q_scale is None and l2_norm_qk) else (1.0 if q_scale is None else float(q_scale))

    anc_list: list[int] | None = None
    if ancestors_u64 is not None:
        if n_chunks != 1:
            raise ValueError("Tree ancestor mask mode requires n_chunks == 1")
        if _is_torch_tensor(ancestors_u64):
            anc_list = [int(x) & _U64_MASK for x in ancestors_u64.detach().to("cpu").reshape(-1).tolist()]
        else:
            anc_list = [int(x) & _U64_MASK for x in ancestors_u64]

    S = np.zeros((B, H_v, D_k, D_v), dtype=np.float64) if s64 is None else s64.copy()
    O = np.empty((B, T, H_v, D_v), dtype=np.float64)

    for b in range(B):
        for h_v in range(H_v):
            h_k = h_v // gqa
            s_cur = S[b, h_v]
            for cid in range(n_chunks):
                t0 = cid * c
                L = min(c, T - t0)
                q_c = q64[b, t0 : t0 + L, h_k].copy()
                k_c = k64[b, t0 : t0 + L, h_k].copy()
                if l2_norm_qk:
                    q_c = q_c / np.sqrt(np.sum(q_c * q_c, axis=-1, keepdims=True) + float(eps_sq))
                    k_c = k_c / np.sqrt(np.sum(k_c * k_c, axis=-1, keepdims=True) + float(eps_sq))
                q_c = q_c * eff_q_scale

                u_c = u64[b, h_v, cid, :L, :]
                w_c = w64[b, h_v, cid, :L, :]
                G = cg64[b, h_v, cid, :L]
                exp_G = np.where(G < -87.0, 0.0, np.exp(np.clip(G, -87.0, 88.0)))

                if anc_list is None:
                    causal_mask = np.tril(np.ones((L, L), dtype=np.float64))
                else:
                    causal_mask = np.zeros((L, L), dtype=np.float64)
                    for i in range(L):
                        mi = anc_list[i]
                        for j in range(i + 1):
                            if (mi >> j) & 1:
                                causal_mask[i, j] = 1.0

                u_tilde = u_c - w_c @ s_cur
                diff_G = G[:, None] - G[None, :]
                decay_A = np.where(
                    causal_mask > 0.0,
                    np.where(diff_G < -87.0, 0.0, np.exp(np.clip(diff_G, -87.0, 88.0))),
                    0.0,
                )
                A = (q_c @ k_c.T) * decay_A * causal_mask
                O[b, t0 : t0 + L, h_v, :] = (exp_G[:, None] * (q_c @ s_cur)) + (A @ u_tilde)

                w_idx = (L - 1) if (anc_list is None or win_node is None or int(win_node) >= L) else int(win_node)
                g_end = float(G[w_idx])
                exp_g_end = float(exp_G[w_idx])
                d_end = g_end - G
                decay_end = np.where(d_end < -87.0, 0.0, np.exp(np.clip(d_end, -87.0, 88.0)))
                if anc_list is not None:
                    mw = anc_list[w_idx]
                    mask_w = np.array([1.0 if ((mw >> j) & 1) else 0.0 for j in range(L)], dtype=np.float64)
                    decay_end = decay_end * mask_w
                s_cur = exp_g_end * s_cur + k_c.T @ (decay_end[:, None] * u_tilde)
            S[b, h_v] = s_cur

    return _wrap_like_f32(O, q), _wrap_like_f32(S, q)


def ref_deltanet_chunk_wy(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    *,
    s_init: Any | None = None,
    chunk_size: int = 64,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
    ancestors_u64: Sequence[int] | Any | None = None,
    win_node: int | None = None,
) -> tuple[Any, Any]:
    """Exact end-to-end CPU Chunkwise WY reference (Kernel 1 + Kernel 2)."""
    unbatched, q4, k4, v4, g4, b4, s4 = _normalize_inputs_4d(q, k, v, log_decay, beta, s_init)
    wy = ref_deltanet_wy_tril_solve(
        k4,
        v4,
        g4,
        b4,
        chunk_size=chunk_size,
        l2_norm_qk=l2_norm_qk,
        eps_sq=eps_sq,
        ancestors_u64=ancestors_u64,
        return_m_inv=False,
    )
    out4, s_end4 = ref_deltanet_chunk_state_out(
        q4,
        k4,
        wy["u"],
        wy["w"],
        wy["cum_g"],
        s_init=s4,
        chunk_size=chunk_size,
        l2_norm_qk=l2_norm_qk,
        eps_sq=eps_sq,
        q_scale=q_scale,
        ancestors_u64=ancestors_u64,
        win_node=win_node,
    )
    if unbatched:
        return out4[0], s_end4[0]
    return out4, s_end4


# =============================================================================
# Section 6: Unified `BlackwellDeltaNetChunkWYEngine` (`.cubin` + Qwen4 Hook)
# =============================================================================
@dataclass
class ChunkWYScratchBuffers:
    """Reusable GPU scratch buffers for `CUDAGraph`-safe zero-allocation Chunk-WY dispatch."""

    u_buf: Any
    w_buf: Any
    cum_g_buf: Any
    m_inv_buf: Any | None
    key: tuple[int, int, int, int, int, int, bool]

    def total_bytes(self) -> int:
        total = 0
        for t in (self.u_buf, self.w_buf, self.cum_g_buf, self.m_inv_buf):
            if t is not None:
                total += int(t.numel() * t.element_size())
        return total


class BlackwellDeltaNetChunkWYEngine:
    """Wave 41D Exact Parallel Chunkwise WY-Representation GatedDeltaNet Prefill `.cubin` Engine.

    Composes directly with `BlackwellCubinAssembler` (`BlackwellPTXAssembler`) and
    `DirectCUDADriverExecutor` (`qwen_learning/hlx_blackwell_cubin_engine.py`) to assemble,
    zero-spill verify (`sm_120a` + `sm_121a`), load, and dispatch:
      1. `hlx_deltanet_wy_tril_solve_f32` (parallel per-chunk decay-Gram + SMEM `(I+T)^{-1}` + `U,W`)
      2. `hlx_deltanet_chunk_state_out_f32` (persistent on-chip `S` + causal attention + `S_end`)

    Supports:
      - Arbitrary sequence length `T >= 1` (exact tail chunk `< C`)
      - Both RTX 5090 (`sm_120a`, `C=64`) and DGX Spark (`sm_121a`, `C=32`) silicon profiles
      - Both standard prefill AND multi-token arbitrary rooted tree-verify (`M <= 64`)
      - Drop-in `attach_to_qwen4_runtime(runtime)` + `telemetry()` for `@speed-wiring`!
    """

    def __init__(
        self,
        *,
        config: DeltaNetChunkWYConfig | None = None,
        arch: str | None = None,
        chunk_size: int | None = None,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        opt_level: int = 3,
    ) -> None:
        base_cfg = config or select_chunk_wy_config(arch=arch or ARCH_RTX5090)
        if chunk_size is not None:
            cs = int(chunk_size)
            if cs < 1 or cs > MAX_CHUNK_SIZE:
                raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {cs}")
            base_cfg = DeltaNetChunkWYConfig(
                name=base_cfg.name,
                arch=base_cfg.arch,
                ptx_version=base_cfg.ptx_version,
                chunk_size=cs,
                block_v=base_cfg.block_v,
                threads_per_block=base_cfg.threads_per_block,
                sm_count=base_cfg.sm_count,
                l2_cache_mb=base_cfg.l2_cache_mb,
                hbm_bandwidth_gbps=base_cfg.hbm_bandwidth_gbps,
                max_scratch_mb=base_cfg.max_scratch_mb,
                enforce_zero_spill=base_cfg.enforce_zero_spill,
            )
        self.config: DeltaNetChunkWYConfig = base_cfg
        self.default_arch: str = base_cfg.arch
        self.assembler: BlackwellPTXAssembler = assembler or BlackwellCubinAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.default_arch,
            opt_level=opt_level,
        )
        self.executor: DirectCUDADriverExecutor = executor or DirectCUDADriverExecutor(
            assembler=self.assembler
        )
        self._owns_executor: bool = executor is None
        self._compiled: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._scratch: dict[str, ChunkWYScratchBuffers] = {}
        self._lock = threading.RLock()

        # Runtime telemetry counters
        self._prefill_calls: int = 0
        self._tree_verify_calls: int = 0
        self._cuda_prefill_calls: int = 0
        self._cpu_prefill_calls: int = 0
        self._tokens_processed: int = 0
        self._chunks_processed: int = 0
        self._attached_runtime_info: dict[str, Any] = {}

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 41D kernel via real `ptxas` with fail-closed `0 B` spill gate."""
        if kernel_name not in _CHUNK_WY_KERNEL_SET:
            raise ValueError(
                f"Unknown Chunk-WY kernel {kernel_name!r}; expected one of {CHUNK_WY_CUBIN_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        eff_zero_spill = self.config.enforce_zero_spill if enforce_zero_spill is None else bool(enforce_zero_spill)
        ptx_src = emit_chunk_wy_kernel_ptx(kernel_name, arch=eff_arch)
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=eff_zero_spill,
            use_cache=use_cache,
        )
        with self._lock:
            self._compiled[(kernel_name, eff_arch)] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool | None = None,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify BOTH Wave 41D `.cubin` kernels for `arch`."""
        return {
            name: self.compile_kernel(
                name,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for name in CHUNK_WY_CUBIN_KERNELS
        }

    def verify_dual_blackwell_zero_spill(
        self,
        *,
        use_cache: bool = True,
    ) -> dict[str, dict[str, CompiledCubinArtifact]]:
        """Compile BOTH kernels for BOTH `sm_120a` (PTX 8.7) & `sm_121a` (PTX 8.8) with 0 B spill."""
        out: dict[str, dict[str, CompiledCubinArtifact]] = {}
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            out[arch] = self.compile_all(
                arch=arch,
                enforce_zero_spill=True,
                use_cache=use_cache,
            )
        return out

    def ensure_loaded(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
    ) -> LoadedCubinKernel:
        """Compile (if needed) and load `.cubin` entry function via `DirectCUDADriverExecutor`."""
        eff_arch = str(arch or self.default_arch).strip().lower()
        key = (kernel_name, eff_arch)
        with self._lock:
            existing = self._loaded.get(key)
            if existing is not None:
                return existing
            art = self._compiled.get(key)
            if art is None:
                art = self.compile_kernel(
                    kernel_name,
                    arch=eff_arch,
                    enforce_zero_spill=True,
                    use_cache=True,
                )
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name)
            self._loaded[key] = loaded
            return loaded

    def warmup(self, device: Any = "cuda") -> dict[str, LoadedCubinKernel]:
        """Pre-compile and load BOTH `.cubin` kernels before `CUDAGraph` capture or prefill."""
        if not self.executor.is_cuda_execution_allowed():
            return {}
        torch = _get_torch()
        dev = torch.device(device)
        if dev.type == "cuda":
            _ = torch.empty((1,), device=dev)
        return {name: self.ensure_loaded(name) for name in CHUNK_WY_CUBIN_KERNELS}

    def _get_or_alloc_scratch(
        self,
        device: Any,
        *,
        b: int,
        h_v: int,
        n_chunks: int,
        chunk_size: int,
        d_k: int,
        d_v: int,
        need_m_inv: bool = False,
    ) -> ChunkWYScratchBuffers:
        torch = _get_torch()
        dev_key = str(device)
        shape_key = (b, h_v, n_chunks, chunk_size, d_k, d_v, bool(need_m_inv))
        with self._lock:
            cur = self._scratch.get(dev_key)
            if cur is not None and cur.key == shape_key:
                return cur
            u_buf = torch.empty((b, h_v, n_chunks, chunk_size, d_v), dtype=torch.float32, device=device)
            w_buf = torch.empty((b, h_v, n_chunks, chunk_size, d_k), dtype=torch.float32, device=device)
            cum_g_buf = torch.empty((b, h_v, n_chunks, chunk_size), dtype=torch.float32, device=device)
            m_inv_buf = (
                torch.empty((b, h_v, n_chunks, chunk_size, chunk_size), dtype=torch.float32, device=device)
                if need_m_inv
                else None
            )
            sc = ChunkWYScratchBuffers(
                u_buf=u_buf,
                w_buf=w_buf,
                cum_g_buf=cum_g_buf,
                m_inv_buf=m_inv_buf,
                key=shape_key,
            )
            self._scratch[dev_key] = sc
            return sc

    def clear_scratch(self) -> None:
        """Release cached GPU scratch buffers to minimize steady-state VRAM."""
        with self._lock:
            self._scratch.clear()

    def wy_tril_solve(
        self,
        k: Any,
        v: Any,
        log_decay: Any,
        beta: Any,
        *,
        chunk_size: int | None = None,
        l2_norm_qk: bool = False,
        eps_sq: float = 1e-6,
        ancestors_u64: Any | None = None,
        return_m_inv: bool = True,
        out_u: Any | None = None,
        out_w: Any | None = None,
        out_cum_g: Any | None = None,
        out_m_inv: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> dict[str, Any]:
        """Execute Kernel 1 (`hlx_deltanet_wy_tril_solve_f32`) on Blackwell CUDA `.cubin` or CPU ref."""
        eff_c = int(self.config.chunk_size if chunk_size is None else chunk_size)
        if eff_c < 1 or eff_c > MAX_CHUNK_SIZE:
            raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {eff_c}")

        if not self.executor._should_dispatch_cuda(k, v, log_decay, beta, backend=backend):
            return ref_deltanet_wy_tril_solve(
                k,
                v,
                log_decay,
                beta,
                chunk_size=eff_c,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                ancestors_u64=ancestors_u64,
                return_m_inv=return_m_inv,
            )

        torch = _get_torch()
        B, T, H_k, H_v, D_k, D_v = _validate_deltanet_shapes(
            tuple(k.shape), tuple(k.shape), tuple(v.shape), tuple(log_decay.shape), tuple(beta.shape), None
        )
        n_chunks = (T + eff_c - 1) // eff_c
        dev = k.device

        def _prep_f32(t: Any) -> Any:
            if t.dtype == torch.float32 and t.is_contiguous() and t.device == dev:
                return t
            return t.to(device=dev, dtype=torch.float32).contiguous()

        k_c = _prep_f32(k)
        v_c = _prep_f32(v)
        g_c = _prep_f32(log_decay)
        b_c = _prep_f32(beta)

        anc_c = None
        if ancestors_u64 is not None:
            if n_chunks != 1:
                raise ValueError("Tree ancestor mask mode requires T <= chunk_size (n_chunks == 1)")
            if _is_torch_tensor(ancestors_u64):
                anc_c = ancestors_u64.to(device=dev).contiguous()
            else:
                u_dt = torch.uint64 if hasattr(torch, "uint64") else torch.int64
                vals = [int(x) & _U64_MASK for x in ancestors_u64]
                if u_dt == torch.int64:
                    vals = [(x - (1 << 64)) if (x & (1 << 63)) else x for x in vals]
                anc_c = torch.tensor(vals, dtype=u_dt, device=dev).contiguous()

        if out_u is None or out_w is None or out_cum_g is None or (return_m_inv and out_m_inv is None):
            sc = self._get_or_alloc_scratch(
                dev,
                b=B,
                h_v=H_v,
                n_chunks=n_chunks,
                chunk_size=eff_c,
                d_k=D_k,
                d_v=D_v,
                need_m_inv=bool(return_m_inv and out_m_inv is None),
            )
            u_t = sc.u_buf if out_u is None else out_u
            w_t = sc.w_buf if out_w is None else out_w
            cg_t = sc.cum_g_buf if out_cum_g is None else out_cum_g
            m_t = (sc.m_inv_buf if out_m_inv is None else out_m_inv) if return_m_inv else None
        else:
            u_t, w_t, cg_t, m_t = out_u, out_w, out_cum_g, (out_m_inv if return_m_inv else None)

        flags = FLAG_L2_NORM_QK if l2_norm_qk else 0
        loaded = self.ensure_loaded("hlx_deltanet_wy_tril_solve_f32")
        args = (
            ctypes.c_uint64(int(k_c.data_ptr())),
            ctypes.c_uint64(int(v_c.data_ptr())),
            ctypes.c_uint64(int(g_c.data_ptr())),
            ctypes.c_uint64(int(b_c.data_ptr())),
            ctypes.c_uint64(int(anc_c.data_ptr()) if anc_c is not None else 0),
            ctypes.c_uint64(int(m_t.data_ptr()) if m_t is not None else 0),
            ctypes.c_uint64(int(cg_t.data_ptr())),
            ctypes.c_uint64(int(u_t.data_ptr())),
            ctypes.c_uint64(int(w_t.data_ptr())),
            ctypes.c_uint64(0),  # k_norm_out optional
            ctypes.c_uint32(B),
            ctypes.c_uint32(T),
            ctypes.c_uint32(H_k),
            ctypes.c_uint32(H_v),
            ctypes.c_uint32(D_k),
            ctypes.c_uint32(D_v),
            ctypes.c_uint32(eff_c),
            ctypes.c_uint32(n_chunks),
            ctypes.c_float(float(eps_sq)),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(n_chunks, B * H_v, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        res: dict[str, Any] = {"cum_g": cg_t, "u": u_t, "w": w_t}
        if m_t is not None:
            res["m_inv"] = m_t
        return res

    def chunk_state_out(
        self,
        q: Any,
        k: Any,
        u: Any,
        w: Any,
        cum_g: Any,
        *,
        s_init: Any | None = None,
        chunk_size: int | None = None,
        l2_norm_qk: bool = False,
        eps_sq: float = 1e-6,
        q_scale: float | None = None,
        ancestors_u64: Any | None = None,
        win_node: int | None = None,
        out: Any | None = None,
        s_final: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, Any]:
        """Execute Kernel 2 (`hlx_deltanet_chunk_state_out_f32`) on Blackwell CUDA `.cubin` or CPU ref."""
        eff_c = int(self.config.chunk_size if chunk_size is None else chunk_size)
        if eff_c < 1 or eff_c > MAX_CHUNK_SIZE:
            raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {eff_c}")

        use_cuda = self.executor._should_dispatch_cuda(q, k, u, w, cum_g, backend=backend)
        if use_cuda and int(q.shape[3]) > MAX_KERNEL_DK:
            use_cuda = False

        if not use_cuda:
            return ref_deltanet_chunk_state_out(
                q,
                k,
                u,
                w,
                cum_g,
                s_init=s_init,
                chunk_size=eff_c,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                q_scale=q_scale,
                ancestors_u64=ancestors_u64,
                win_node=win_node,
            )

        torch = _get_torch()
        B, T, H_k, D_k = (int(x) for x in q.shape)
        H_v = int(u.shape[1])
        n_chunks = int(u.shape[2])
        D_v = int(u.shape[4])
        if D_k < 1 or D_k > MAX_KERNEL_DK:
            raise ValueError(f"D_k must be in [1, {MAX_KERNEL_DK}], got {D_k}")
        eff_q_scale = (1.0 / math.sqrt(float(D_k))) if (q_scale is None and l2_norm_qk) else (1.0 if q_scale is None else float(q_scale))
        dev = q.device

        def _prep_f32(t: Any) -> Any:
            if t.dtype == torch.float32 and t.is_contiguous() and t.device == dev:
                return t
            return t.to(device=dev, dtype=torch.float32).contiguous()

        q_c = _prep_f32(q)
        k_c = _prep_f32(k)
        u_c = _prep_f32(u)
        w_c = _prep_f32(w)
        cg_c = _prep_f32(cum_g)
        s0_c = _prep_f32(s_init) if s_init is not None else None

        anc_c = None
        if ancestors_u64 is not None:
            if _is_torch_tensor(ancestors_u64):
                anc_c = ancestors_u64.to(device=dev).contiguous()
            else:
                u_dt = torch.uint64 if hasattr(torch, "uint64") else torch.int64
                vals = [int(x) & _U64_MASK for x in ancestors_u64]
                if u_dt == torch.int64:
                    vals = [(x - (1 << 64)) if (x & (1 << 63)) else x for x in vals]
                anc_c = torch.tensor(vals, dtype=u_dt, device=dev).contiguous()

        o_t = (
            out
            if out is not None
            else torch.empty((B, T, H_v, D_v), dtype=torch.float32, device=dev)
        )
        sf_t = (
            s_final
            if s_final is not None
            else torch.empty((B, H_v, D_k, D_v), dtype=torch.float32, device=dev)
        )

        flags = FLAG_L2_NORM_QK if l2_norm_qk else 0
        win_u32 = _WIN_NODE_DEFAULT if win_node is None else int(win_node)
        loaded = self.ensure_loaded("hlx_deltanet_chunk_state_out_f32")
        grid_x = (D_v + BLOCK_V_COLS - 1) // BLOCK_V_COLS
        args = (
            ctypes.c_uint64(int(q_c.data_ptr())),
            ctypes.c_uint64(int(k_c.data_ptr())),
            ctypes.c_uint64(int(u_c.data_ptr())),
            ctypes.c_uint64(int(w_c.data_ptr())),
            ctypes.c_uint64(int(cg_c.data_ptr())),
            ctypes.c_uint64(int(s0_c.data_ptr()) if s0_c is not None else 0),
            ctypes.c_uint64(int(anc_c.data_ptr()) if anc_c is not None else 0),
            ctypes.c_uint64(int(o_t.data_ptr())),
            ctypes.c_uint64(int(sf_t.data_ptr())),
            ctypes.c_uint32(B),
            ctypes.c_uint32(T),
            ctypes.c_uint32(H_k),
            ctypes.c_uint32(H_v),
            ctypes.c_uint32(D_k),
            ctypes.c_uint32(D_v),
            ctypes.c_uint32(eff_c),
            ctypes.c_uint32(n_chunks),
            ctypes.c_uint32(win_u32),
            ctypes.c_float(float(eps_sq)),
            ctypes.c_float(float(eff_q_scale)),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, B * H_v, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        return o_t, sf_t

    def prefill(
        self,
        q: Any,
        k: Any,
        v: Any,
        log_decay: Any,
        beta: Any,
        *,
        s_init: Any | None = None,
        chunk_size: int | None = None,
        l2_norm_qk: bool = False,
        eps_sq: float = 1e-6,
        q_scale: float | None = None,
        state_layout: str = "dk_dv",
        out: Any | None = None,
        s_final: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, Any]:
        """Exact parallel Chunkwise WY GatedDeltaNet prefill for arbitrary length `T >= 1`.

        Accepts 3D `[T, H, D]` (+ `s_init [H, D_k, D_v]`) or 4D `[B, T, H, D]` (+ `[B, H, D_k, D_v]`),
        handling exact tail chunks (`T % C != 0`), GQA (`H_v % H_k == 0`), and `state_layout` in
        `{"dk_dv", "dv_dk"}`. Zero host syncs on CUDA (`CUDAGraph`-capture safe!).
        """
        if state_layout not in ("dk_dv", "dv_dk"):
            raise ValueError(f"state_layout must be 'dk_dv' or 'dv_dk', got {state_layout!r}")
        eff_c = int(self.config.chunk_size if chunk_size is None else chunk_size)
        if eff_c < 1 or eff_c > MAX_CHUNK_SIZE:
            raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {eff_c}")

        s_in = s_init
        if s_in is not None and state_layout == "dv_dk":
            s_in = s_in.transpose(-1, -2).contiguous() if _is_torch_tensor(s_in) else _get_numpy().swapaxes(s_in, -1, -2)

        unbatched, q4, k4, v4, g4, b4, s4 = _normalize_inputs_4d(q, k, v, log_decay, beta, s_in)
        B, T, H_k, H_v, D_k, D_v = _validate_deltanet_shapes(
            tuple(q4.shape),
            tuple(k4.shape),
            tuple(v4.shape),
            tuple(g4.shape),
            tuple(b4.shape),
            None if s4 is None else tuple(s4.shape),
        )
        n_chunks = (T + eff_c - 1) // eff_c

        use_cuda = (
            self.executor._should_dispatch_cuda(q4, k4, v4, g4, b4, backend=backend)
            and D_k <= MAX_KERNEL_DK
        )
        if use_cuda:
            wy = self.wy_tril_solve(
                k4,
                v4,
                g4,
                b4,
                chunk_size=eff_c,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                return_m_inv=False,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )
            o4_arg = out[None, ...] if (out is not None and unbatched) else out
            sf4_arg = (
                (s_final[None, ...] if (s_final is not None and unbatched) else s_final)
                if state_layout == "dk_dv"
                else None
            )
            out4, sf4 = self.chunk_state_out(
                q4,
                k4,
                wy["u"],
                wy["w"],
                wy["cum_g"],
                s_init=s4,
                chunk_size=eff_c,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                q_scale=q_scale,
                out=o4_arg,
                s_final=sf4_arg,
                backend="cuda",
                stream=stream,
                synchronize=synchronize,
            )
            with self._lock:
                self._cuda_prefill_calls += 1
        else:
            out4, sf4 = ref_deltanet_chunk_wy(
                q4,
                k4,
                v4,
                g4,
                b4,
                s_init=s4,
                chunk_size=eff_c,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                q_scale=q_scale,
            )
            with self._lock:
                self._cpu_prefill_calls += 1

        with self._lock:
            self._prefill_calls += 1
            self._tokens_processed += B * T
            self._chunks_processed += B * H_v * n_chunks

        if state_layout == "dv_dk":
            sf4 = sf4.transpose(-1, -2).contiguous() if _is_torch_tensor(sf4) else _get_numpy().swapaxes(sf4, -1, -2)
            if s_final is not None and _is_torch_tensor(s_final):
                target = sf4[0] if unbatched else sf4
                s_final.copy_(target)
                sf4 = s_final[None, ...] if unbatched else s_final

        if unbatched:
            return out4[0], sf4[0]
        return out4, sf4

    __call__ = prefill

    def tree_verify(
        self,
        q: Any,
        k: Any,
        v: Any,
        log_decay: Any,
        beta: Any,
        parent_idx: Sequence[int] | Any,
        *,
        s_root: Any | None = None,
        winning_node_idx: int | None = None,
        l2_norm_qk: bool = False,
        eps_sq: float = 1e-6,
        q_scale: float | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, Any]:
        """Exact parallel Chunkwise WY multi-token tree-verify for arbitrary rooted trees (`M <= 64`).

        Reorders non-topological trees transparently into BFS topological order, builds `uint64`
        ancestor bitmasks, runs the EXACT same two zero-spill `.cubin` kernels (`hlx_deltanet_wy_tril_solve_f32`
        + `hlx_deltanet_chunk_state_out_f32`), and returns `(out_tree, s_winning)` in the caller's
        original node ordering with `<= 1e-4` exact parity vs path-by-path FP64 sequential execution!
        """
        topo = build_tree_wy_topology(parent_idx)
        unbatched, q4, k4, v4, g4, b4, s4 = _normalize_inputs_4d(q, k, v, log_decay, beta, s_root)
        B, M, H_k, H_v, D_k, D_v = _validate_deltanet_shapes(
            tuple(q4.shape),
            tuple(k4.shape),
            tuple(v4.shape),
            tuple(g4.shape),
            tuple(b4.shape),
            None if s4 is None else tuple(s4.shape),
        )
        if M != topo.num_nodes:
            raise ValueError(f"Tree length M={M} must match len(parent_idx)={topo.num_nodes}")

        # Permute into topological order if needed
        if topo.is_already_topological:
            qt, kt, vt, gt, bt = q4, k4, v4, g4, b4
            win_topo = (M - 1) if winning_node_idx is None else int(winning_node_idx)
        else:
            if _is_torch_tensor(q4):
                torch = _get_torch()
                idx_t = torch.tensor(topo.topo_order, dtype=torch.long, device=q4.device)
                qt = q4.index_select(1, idx_t).contiguous()
                kt = k4.index_select(1, idx_t).contiguous()
                vt = v4.index_select(1, idx_t).contiguous()
                gt = g4.index_select(1, idx_t).contiguous()
                bt = b4.index_select(1, idx_t).contiguous()
            else:
                idx_np = list(topo.topo_order)
                qt = q4[:, idx_np]
                kt = k4[:, idx_np]
                vt = v4[:, idx_np]
                gt = g4[:, idx_np]
                bt = b4[:, idx_np]
            win_orig = (M - 1) if winning_node_idx is None else int(winning_node_idx)
            win_topo = topo.inv_topo_order[win_orig]

        if win_topo < 0 or win_topo >= M:
            raise ValueError(f"winning_node_idx out of range [0, {M}), got {winning_node_idx}")

        use_cuda = (
            self.executor._should_dispatch_cuda(qt, kt, vt, gt, bt, backend=backend)
            and D_k <= MAX_KERNEL_DK
        )
        if use_cuda:
            wy = self.wy_tril_solve(
                kt,
                vt,
                gt,
                bt,
                chunk_size=M,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                ancestors_u64=topo.ancestors_u64_topo,
                return_m_inv=False,
                backend="cuda",
                stream=stream,
                synchronize=False,
            )
            out_topo, s_win = self.chunk_state_out(
                qt,
                kt,
                wy["u"],
                wy["w"],
                wy["cum_g"],
                s_init=s4,
                chunk_size=M,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                q_scale=q_scale,
                ancestors_u64=topo.ancestors_u64_topo,
                win_node=win_topo,
                backend="cuda",
                stream=stream,
                synchronize=synchronize,
            )
        else:
            out_topo, s_win = ref_deltanet_chunk_wy(
                qt,
                kt,
                vt,
                gt,
                bt,
                s_init=s4,
                chunk_size=M,
                l2_norm_qk=l2_norm_qk,
                eps_sq=eps_sq,
                q_scale=q_scale,
                ancestors_u64=topo.ancestors_u64_topo,
                win_node=win_topo,
            )

        # Un-permute back to caller's original node order
        if topo.is_already_topological:
            out4 = out_topo
        else:
            if _is_torch_tensor(out_topo):
                torch = _get_torch()
                inv_t = torch.tensor(topo.inv_topo_order, dtype=torch.long, device=out_topo.device)
                out4 = out_topo.index_select(1, inv_t).contiguous()
            else:
                out4 = out_topo[:, list(topo.inv_topo_order)]

        with self._lock:
            self._tree_verify_calls += 1
            self._tokens_processed += B * M
            self._chunks_processed += B * H_v

        if unbatched:
            return out4[0], s_win[0]
        return out4, s_win

    # -------------------------------------------------------------------------
    # Drop-In Wiring Hook for `Qwen4E8NativeRuntime` (`@speed-wiring`)
    # -------------------------------------------------------------------------
    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Attach this Chunkwise WY `.cubin` prefill engine cleanly onto `Qwen4E8NativeRuntime`.

        Inspects runtime silicon profile & text config, configures chunk size (`C=64` on RTX 5090
        `sm_120a`, `C=32` on DGX Spark `sm_121a`), and registers `_deltanet_chunk_wy_engine` and
        `deltanet_chunk_wy_telemetry` without mutating model weights or disrupting live endpoints.
        """
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.default_arch).strip().lower()
        rt_dev = getattr(runtime, "device", "cuda")
        text_cfg = getattr(runtime, "text_config", None)
        rt_layers = int(getattr(text_cfg, "num_hidden_layers", 40) or 40)
        rt_dn_layers = sum(1 for i in range(rt_layers) if (i + 1) % 4 != 0)
        rt_chunk = int(hw_prof.get("deltanet_chunk_size") or self.config.chunk_size)
        eff_chunk = max(1, min(MAX_CHUNK_SIZE, rt_chunk))

        if rt_arch in SILICON_CHUNK_WY_CONFIGS and rt_arch != self.config.arch:
            sel = select_chunk_wy_config(arch=rt_arch)
            self.config = DeltaNetChunkWYConfig(
                name=sel.name,
                arch=sel.arch,
                ptx_version=sel.ptx_version,
                chunk_size=eff_chunk,
                block_v=sel.block_v,
                threads_per_block=sel.threads_per_block,
                sm_count=sel.sm_count,
                l2_cache_mb=sel.l2_cache_mb,
                hbm_bandwidth_gbps=sel.hbm_bandwidth_gbps,
                max_scratch_mb=sel.max_scratch_mb,
                enforce_zero_spill=True,
            )
            self.default_arch = sel.arch

        setattr(runtime, "_deltanet_chunk_wy_engine", self)
        setattr(runtime, "deltanet_chunk_wy_prefill", self.prefill)
        setattr(runtime, "deltanet_chunk_wy_tree_verify", self.tree_verify)
        if bind_telemetry_method:
            setattr(runtime, "deltanet_chunk_wy_telemetry", self.telemetry)

        dn_info = getattr(runtime, "_deltanet_info", None)
        if isinstance(dn_info, dict):
            dn_info["chunk_wy_cubin_attached"] = True
            dn_info["chunk_wy_chunk_size"] = self.config.chunk_size
            dn_info["chunk_wy_arch"] = self.config.arch

        warm_kernels: list[str] = []
        if auto_warmup:
            loaded = self.warmup(device=rt_dev)
            warm_kernels = sorted(loaded.keys())

        info: dict[str, Any] = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "runtime_arch": self.config.arch,
            "chunk_size": self.config.chunk_size,
            "deltanet_layers": rt_dn_layers,
            "auto_warmed_up": bool(auto_warmup),
            "warmed_kernels": warm_kernels,
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this Chunk-WY engine cleanly from a `Qwen4E8NativeRuntime` instance."""
        if getattr(runtime, "_deltanet_chunk_wy_engine", None) is self:
            setattr(runtime, "_deltanet_chunk_wy_engine", None)
        dn_info = getattr(runtime, "_deltanet_info", None)
        if isinstance(dn_info, dict):
            dn_info["chunk_wy_cubin_attached"] = False
        with self._lock:
            self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return structured zero-spill compilation, dispatch, and wiring telemetry."""
        with self._lock:
            compiled_summary = {
                f"{kname}@{arch}": art.summary()
                for (kname, arch), art in sorted(self._compiled.items())
            }
            loaded_summary = {
                f"{kname}@{arch}": {
                    "registers": lk.registers,
                    "smem_bytes": lk.smem_bytes,
                    "lmem_bytes": lk.lmem_bytes,
                    "launch_count": lk.launch_count,
                }
                for (kname, arch), lk in sorted(self._loaded.items())
            }
            scratch_bytes = sum(sc.total_bytes() for sc in self._scratch.values())
            all_zero_spill = bool(self._compiled) and all(
                art.stats.zero_spill for art in self._compiled.values()
            )
            return {
                "version": VERSION,
                "default_arch": self.default_arch,
                "config": self.config.to_dict(),
                "kernels": list(CHUNK_WY_CUBIN_KERNELS),
                "compiled_kernels": compiled_summary,
                "loaded_kernels": loaded_summary,
                "zero_spill_verified": all_zero_spill,
                "prefill_calls": self._prefill_calls,
                "cuda_prefill_calls": self._cuda_prefill_calls,
                "cpu_prefill_calls": self._cpu_prefill_calls,
                "tree_verify_calls": self._tree_verify_calls,
                "tokens_processed": self._tokens_processed,
                "chunks_processed": self._chunks_processed,
                "scratch_bytes": scratch_bytes,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    def close(self) -> None:
        """Unload loaded `.cubin` modules (if owned) and release cached GPU scratch."""
        self.clear_scratch()
        if self._owns_executor:
            self.executor.close()
        with self._lock:
            self._loaded.clear()


# =============================================================================
# Section 7: Live RTX 5090 Sequential vs Chunk-WY `.cubin` Benchmark (<12 MB!)
# =============================================================================
def _sequential_deltanet_torch_gpu(
    q: Any,
    k: Any,
    v: Any,
    log_decay: Any,
    beta: Any,
    *,
    s_init: Any | None = None,
    l2_norm_qk: bool = True,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
) -> tuple[Any, Any]:
    """Exact sequential token-by-token PyTorch GPU baseline (`for t in range(T)`)."""
    torch = _get_torch()
    B, T, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    gqa = H_v // H_k
    eff_q_scale = (1.0 / math.sqrt(float(D_k))) if (q_scale is None and l2_norm_qk) else (1.0 if q_scale is None else float(q_scale))

    S = (
        torch.zeros((B, H_v, D_k, D_v), dtype=torch.float32, device=q.device)
        if s_init is None
        else s_init.clone().to(torch.float32)
    )
    O = torch.empty((B, T, H_v, D_v), dtype=torch.float32, device=q.device)
    for t in range(T):
        qt = q[:, t, :, :].to(torch.float32)
        kt = k[:, t, :, :].to(torch.float32)
        if gqa > 1:
            qt = qt.repeat_interleave(gqa, dim=1)
            kt = kt.repeat_interleave(gqa, dim=1)
        if l2_norm_qk:
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + float(eps_sq))
            kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + float(eps_sq))
        qt = qt * eff_q_scale
        vt = v[:, t, :, :].to(torch.float32)
        gt = torch.exp(log_decay[:, t, :].to(torch.float32)).unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, t, :].to(torch.float32).unsqueeze(-1)
        S = S * gt
        pred = (S * kt.unsqueeze(-1)).sum(dim=-2)
        u_eff = bt * (vt - pred)
        S = S + kt.unsqueeze(-1) * u_eff.unsqueeze(-2)
        O[:, t, :, :] = (S * qt.unsqueeze(-1)).sum(dim=-2)
    return O, S


def benchmark_sequential_vs_chunk_wy(
    engine: BlackwellDeltaNetChunkWYEngine | None = None,
    *,
    seq_lengths: Sequence[int] = (64, 256, 512),
    batch_size: int = 1,
    h_k: int = 2,
    h_v: int = 4,
    d_k: int = 128,
    d_v: int = 128,
    chunk_size: int = 64,
    warmup_iters: int = 3,
    bench_iters: int = 10,
    l2_norm_qk: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Benchmark live CUDA sequential token-by-token vs Chunk-WY `.cubin` prefill (`< 12 MB` VRAM).

    Measures wall-clock GPU `cuda.Event` latency, effective `tok/s` (per-layer & 30-layer projected),
    exact `max_abs_err` on BOTH `O` and `S_final`, and peak allocated GPU VRAM (`< 12 MB`).
    """
    torch = _get_torch()
    if not torch.cuda.is_available() or not is_cuda_visible_env_enabled():
        raise RuntimeError("benchmark_sequential_vs_chunk_wy requires an active CUDA GPU")

    eng = engine or BlackwellDeltaNetChunkWYEngine(chunk_size=chunk_size)
    owns_eng = engine is None
    results: list[dict[str, Any]] = []
    peak_vram_bytes = 0

    try:
        eng.warmup("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        for T in seq_lengths:
            T_int = int(T)
            eng.clear_scratch()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            q = torch.randn((batch_size, T_int, h_k, d_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5
            k = torch.randn((batch_size, T_int, h_k, d_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5
            v = torch.randn((batch_size, T_int, h_v, d_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
            log_decay = -torch.rand((batch_size, T_int, h_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5 - 0.02
            beta = torch.rand((batch_size, T_int, h_v), generator=gen, device="cuda", dtype=torch.float32) * 1.4 + 0.1
            s0 = torch.randn((batch_size, h_v, d_k, d_v), generator=gen, device="cuda", dtype=torch.float32) * 0.1
            o_buf = torch.empty((batch_size, T_int, h_v, d_v), device="cuda", dtype=torch.float32)
            sf_buf = torch.empty((batch_size, h_v, d_k, d_v), device="cuda", dtype=torch.float32)

            # Correctness parity check vs GPU sequential baseline
            o_seq, s_seq = _sequential_deltanet_torch_gpu(
                q, k, v, log_decay, beta, s_init=s0, l2_norm_qk=l2_norm_qk
            )
            o_wy, s_wy = eng.prefill(
                q,
                k,
                v,
                log_decay,
                beta,
                s_init=s0,
                chunk_size=chunk_size,
                l2_norm_qk=l2_norm_qk,
                out=o_buf,
                s_final=sf_buf,
                backend="cuda",
                synchronize=True,
            )
            max_err_o = float((o_wy - o_seq).abs().max().item())
            max_err_s = float((s_wy - s_seq).abs().max().item())
            del o_seq, s_seq, o_wy, s_wy

            # Warmup both
            for _ in range(warmup_iters):
                _o_tmp, _s_tmp = _sequential_deltanet_torch_gpu(
                    q, k, v, log_decay, beta, s_init=s0, l2_norm_qk=l2_norm_qk
                )
                del _o_tmp, _s_tmp
                eng.prefill(
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    s_init=s0,
                    chunk_size=chunk_size,
                    l2_norm_qk=l2_norm_qk,
                    out=o_buf,
                    s_final=sf_buf,
                    backend="cuda",
                )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(bench_iters):
                _o_tmp, _s_tmp = _sequential_deltanet_torch_gpu(
                    q, k, v, log_decay, beta, s_init=s0, l2_norm_qk=l2_norm_qk
                )
                del _o_tmp, _s_tmp
            ev1.record()
            torch.cuda.synchronize()
            seq_ms = float(ev0.elapsed_time(ev1)) / float(bench_iters)

            ev0.record()
            for _ in range(bench_iters):
                eng.prefill(
                    q,
                    k,
                    v,
                    log_decay,
                    beta,
                    s_init=s0,
                    chunk_size=chunk_size,
                    l2_norm_qk=l2_norm_qk,
                    out=o_buf,
                    s_final=sf_buf,
                    backend="cuda",
                )
            ev1.record()
            torch.cuda.synchronize()
            wy_ms = float(ev0.elapsed_time(ev1)) / float(bench_iters)

            cur_peak = int(torch.cuda.max_memory_allocated())
            peak_vram_bytes = max(peak_vram_bytes, cur_peak)
            speedup = seq_ms / max(wy_ms, 1e-9)
            wy_tok_s_1l = (batch_size * T_int) / max(wy_ms * 1e-3, 1e-9)
            wy_tok_s_30l = wy_tok_s_1l / float(QWEN4_DELTANET_LAYERS)
            seq_tok_s_30l = ((batch_size * T_int) / max(seq_ms * 1e-3, 1e-9)) / float(QWEN4_DELTANET_LAYERS)

            results.append(
                {
                    "T": T_int,
                    "chunk_size": chunk_size,
                    "seq_ms": round(seq_ms, 4),
                    "chunk_wy_ms": round(wy_ms, 4),
                    "speedup_x": round(speedup, 2),
                    "seq_tok_s_30l": round(seq_tok_s_30l, 1),
                    "chunk_wy_tok_s_30l": round(wy_tok_s_30l, 1),
                    "max_abs_err_o": max_err_o,
                    "max_abs_err_s": max_err_s,
                    "peak_vram_mb": round(cur_peak / (1024.0 * 1024.0), 3),
                }
            )
            del q, k, v, log_decay, beta, s0, o_buf, sf_buf
            eng.clear_scratch()

        return {
            "version": VERSION,
            "device": torch.cuda.get_device_name(0),
            "arch": eng.default_arch,
            "shape": {"B": batch_size, "H_k": h_k, "H_v": h_v, "D_k": d_k, "D_v": d_v},
            "peak_vram_mb": round(peak_vram_bytes / (1024.0 * 1024.0), 3),
            "benchmarks": results,
            "telemetry": eng.telemetry(),
        }
    finally:
        if owns_eng:
            eng.close()


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BLOCK_V_COLS",
    "BlackwellCubinAssembler",
    "BlackwellCubinError",
    "BlackwellDeltaNetChunkWYEngine",
    "BlackwellPTXAssembler",
    "CHUNK_WY_CUBIN_KERNELS",
    "CUDADriverError",
    "CUDA_SUCCESS",
    "ChunkWYScratchBuffers",
    "CompiledCubinArtifact",
    "DEFAULT_ARCH",
    "DEFAULT_PTX_VERSION",
    "DGX_SPARK_CHUNK_WY_CONFIG",
    "DeltaNetChunkWYConfig",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FLAG_L2_NORM_QK",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "MAX_CHUNK_SIZE",
    "MAX_KERNEL_DK",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "QWEN4_DELTANET_D_K",
    "QWEN4_DELTANET_D_V",
    "QWEN4_DELTANET_H_K",
    "QWEN4_DELTANET_H_V",
    "QWEN4_DELTANET_LAYERS",
    "RTX5090_CHUNK_WY_CONFIG",
    "SILICON_CHUNK_WY_CONFIGS",
    "SUPPORTED_SM_ARCHS",
    "THREADS_PER_BLOCK",
    "TreeWYTopology",
    "VERSION",
    "benchmark_sequential_vs_chunk_wy",
    "build_tree_wy_topology",
    "discover_ptxas",
    "emit_chunk_wy_kernel_ptx",
    "emit_deltanet_chunk_state_out_ptx",
    "emit_deltanet_wy_tril_solve_ptx",
    "is_cuda_visible_env_enabled",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "ref_deltanet_chunk_state_out",
    "ref_deltanet_chunk_wy",
    "ref_deltanet_sequential_fp64",
    "ref_deltanet_wy_tril_solve",
    "select_chunk_wy_config",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
]
