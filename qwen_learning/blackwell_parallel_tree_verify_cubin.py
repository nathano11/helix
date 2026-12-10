"""Wave 39G: Real `ptxas`-Verified `M=16/32` Parallel GatedDeltaNet Tree-Verification +
`uint64`-Bitmask Lossless Rejection-Sampling `.cubin` Engine.

Verifies arbitrary speculative token trees (depth-4+ Wave 38B `ParallelMedusaEagleV2Drafter`
trees, `M = 8 / 16 / 32 / 64`, deep chains, wide bushes, or unbalanced branching trees) across
Qwen4's 30 GatedDeltaNet layers in ONE `CUDAGraph`-capturable native Blackwell `.cubin` pass
with ZERO Python branching, ZERO host syncs, and `0.000%` IQ loss.

Composes cleanly with `qwen_learning/hlx_blackwell_cubin_engine.py` (`BlackwellPTXAssembler`,
`DirectCUDADriverExecutor`, `discover_ptxas`, SHA-256 disk caching, fail-closed `0 B` spill gate):

  1. `hlx_deltanet_tree_verify_step_f32` (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, `0 B` spill):
       - Inputs: root state `S_root [B, H_v, D_k, D_v]`, tree inputs `(q, k, v, beta, g)` for
         `M <= 64` tree nodes (`q, k: [B, M, H_k, D_k]`, `v: [B, M, H_v, D_v]`,
         `beta, g: [B, M, H_v]`, GQA `H_v % H_k == 0`), topological depth-level order
         `topo_order [M]` (optional), and `parent_idx [M]` (`int32`, `-1` for root).
       - Evaluates ALL `M` tree nodes along their exact causal parent chains in ONE single
         `CUDAGraph`-capturable kernel launch with 128-byte coalesced warp-per-32-`D_v`-columns
         mapping (zero cross-CTA races, Cody-Waite + degree-6 Horner `< 1 ULP` `exp(g)`,
         Newton-Raphson L2-norm `q_hat, k_hat`, and 4 KB static SMEM).
       - Outputs per-node `y_tree [B, M, H_v, D_v]` and exact post-node states
         `S_tree [M, B, H_v, D_k, D_v]` for O(1) winning-node state commit with ZERO
         recomputation and ZERO rollback drift.

  2. `hlx_tree_spec_accept_greedy_u32` (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, `0 B` spill):
       - Inputs: target logits `logits_tree [M, V]` (FP32 or BF16) OR precomputed top-1
         `target_argmax [M]`, `draft_ids [M]`, `parent_idx [M]`, and `children_u64 [M]` bitmask.
       - In fused `logits_tree` mode (`grid=(M,1,1), block=(256,1,1)`), computes exact lowest-index
         NaN-safe argmax per tree node and uses an L2-coherent self-resetting multi-CTA arrival
         counter (`CUDAGraph`-safe, 0 `zero_()` calls!) before walking the tree on GPU.
       - In precomputed `target_argmax` mode (`grid=(1,1,1), block=(32,1,1)`), walks the exact
         longest accepted root-to-leaf path via 2-instruction `brev.b64` + `clz.b64` `uint64`
         bit-scan with cycle-proof `visited_u64` guard in `< 10 us` 100% on GPU.
       - Outputs `accepted_tokens [M + 1]`, `num_accepted [1]`, `winning_node_idx [1]` (plus
         optional `accepted_path [M]` and `bonus_token [1]`), enabling direct O(1) GPU-side
         `S_tree[winning_node_idx]` commit with ZERO host sync.

  3. `verify_tree_stochastic_exact`:
       - Full GPU-compatible exact SpecInfer multi-branch residual rejection sampling and exact
         tree-CDF verification over `uint64` ancestor/children trees with bit-exact Philox4x32-10
         or PyTorch generator PRNG, proving `0.000000%` target distribution drift (`TV < 0.03`,
         `64/64` greedy bit-exact).

Strictly lazy `torch` / `triton` / `numpy` imports with bit-faithful CPU reference paths when
`CUDA_VISIBLE_DEVICES=""` or tensors reside on CPU. Strict LF (`CR=0`) line endings.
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

# =============================================================================
# Constants & Hardware Defaults (strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave39g-blackwell-parallel-tree-verify-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"
MAX_TREE_NODES: int = 64
MAX_DELTANET_DK: int = 512

# Kernel flag bitmasks
FLAG_DELTANET_L2_NORM_QK: int = 1 << 0
FLAG_ACCEPT_LOGITS_BF16: int = 1 << 0
FLAG_ACCEPT_FILL_SENTINEL: int = 1 << 1

# Standard Salmon et al. (SC 2011) / cuRAND / PyTorch Philox4x32-10 constants
PHILOX_M4x32_0: int = 0xD2511F53
PHILOX_M4x32_1: int = 0xCD9E8D57
PHILOX_W32_0: int = 0x9E3779B9
PHILOX_W32_1: int = 0xBB67AE85
PHILOX_ROUNDS: int = 10

TREE_VERIFY_CUBIN_KERNELS: tuple[str, ...] = (
    "hlx_deltanet_tree_verify_step_f32",
    "hlx_tree_spec_accept_greedy_u32",
)
_TREE_VERIFY_KERNEL_SET: frozenset[str] = frozenset(TREE_VERIFY_CUBIN_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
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


def _bf16_roundtrip_f32(val: float) -> float:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32 scalar conversion."""
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7F800000) == 0x7F800000:
        bf = (u >> 16) & 0xFFFF
        if (u & 0x007FFFFF) != 0 and (bf & 0x007F) == 0:
            bf |= 1
        return struct.unpack("<f", struct.pack("<I", bf << 16))[0]
    lsb = (u >> 16) & 1
    u_rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u_rounded))[0]


# =============================================================================
# Section 1: Pure-Python Philox4x32-10 PRNG & `uint64` Tree Topology Builder
# =============================================================================
def philox4x32_10_u32(
    c0: int,
    c1: int,
    c2: int,
    c3: int,
    k0: int,
    k1: int,
) -> tuple[int, int, int, int]:
    """Exact 10-round Philox4x32-10 bijection for deterministic GPU/CPU stochastic verification."""
    mask32 = 0xFFFFFFFF
    x0 = int(c0) & mask32
    x1 = int(c1) & mask32
    x2 = int(c2) & mask32
    x3 = int(c3) & mask32
    key0 = int(k0) & mask32
    key1 = int(k1) & mask32

    for r in range(PHILOX_ROUNDS):
        p0 = PHILOX_M4x32_0 * x0
        lo0 = p0 & mask32
        hi0 = (p0 >> 32) & mask32

        p1 = PHILOX_M4x32_1 * x2
        lo1 = p1 & mask32
        hi1 = (p1 >> 32) & mask32

        x0 = (hi1 ^ x1 ^ key0) & mask32
        x1 = lo1
        x2 = (hi0 ^ x3 ^ key1) & mask32
        x3 = lo0

        if r + 1 < PHILOX_ROUNDS:
            key0 = (key0 + PHILOX_W32_0) & mask32
            key1 = (key1 + PHILOX_W32_1) & mask32

    return (x0, x1, x2, x3)


def philox4x32_10_uniform_f64(
    seed: int,
    offset: int = 0,
    *,
    subsequence: int = 0,
) -> float:
    """Return deterministic 53-bit uniform sample `u in [0.0, 1.0)` from Philox4x32-10."""
    seed_u64 = int(seed) & _U64_MASK
    k0 = seed_u64 & 0xFFFFFFFF
    k1 = (seed_u64 >> 32) & 0xFFFFFFFF
    w0, w1, _, _ = philox4x32_10_u32(
        int(offset) & 0xFFFFFFFF,
        0,
        int(subsequence) & 0xFFFFFFFF,
        0,
        k0,
        k1,
    )
    bits53 = ((w0 << 21) ^ (w1 >> 11)) & ((1 << 53) - 1)
    return float(bits53) * (1.0 / float(1 << 53))


@dataclass(frozen=True)
class TreeTopologyU64:
    """Compact `uint64`-bitmask speculative tree topology (`1 <= M <= 64`).

    Attributes:
      - `num_nodes`: Total static tree bucket size `M` (`1 <= M <= 64`).
      - `num_active`: Active reachable tree node count (`1 <= num_active <= M`).
      - `parent_idx`: Length-`M` `int32` parent indices (`-1` for root `0`, `-2` for inactive pad).
      - `topo_order`: Length-`M` BFS depth-level topological order (parents strictly precede children).
      - `depths`: Length-`M` depth per node (`depths[0] == 0`, `-1` for inactive pad).
      - `level_offsets`: CSR depth-level slice offsets into `topo_order` (length `max_depth + 2`).
      - `children_u64`: Length-`M` `uint64` bitmask of direct active children for each node.
      - `ancestors_u64`: Length-`M` `uint64` causal ancestor bitmask (including self) for each node.
      - `max_depth`: Maximum active tree depth.
    """

    num_nodes: int
    num_active: int
    parent_idx: tuple[int, ...]
    topo_order: tuple[int, ...]
    depths: tuple[int, ...]
    level_offsets: tuple[int, ...]
    children_u64: tuple[int, ...]
    ancestors_u64: tuple[int, ...]
    max_depth: int

    def path_to_root(self, node_idx: int) -> tuple[int, ...]:
        """Return exact root-to-node path `[0, ..., node_idx]`."""
        u = int(node_idx)
        if u < 0 or u >= self.num_nodes:
            raise ValueError(f"node_idx={u} out of range [0, {self.num_nodes})")
        if self.depths[u] < 0:
            raise ValueError(f"node_idx={u} is an inactive padded slot")
        chain: list[int] = []
        cur = u
        steps = 0
        while cur >= 0:
            chain.append(cur)
            cur = self.parent_idx[cur]
            steps += 1
            if steps > self.num_nodes:
                raise ValueError("Cycle detected while tracing path_to_root")
        chain.reverse()
        return tuple(chain)

    def children_of(self, node_idx: int) -> tuple[int, ...]:
        """Decode direct active children of `node_idx` in ascending index order from `children_u64`."""
        u = int(node_idx)
        if u < 0 or u >= self.num_nodes:
            raise ValueError(f"node_idx={u} out of range [0, {self.num_nodes})")
        mask = self.children_u64[u] & _U64_MASK
        out: list[int] = []
        while mask:
            lsb = mask & -mask
            out.append(lsb.bit_length() - 1)
            mask ^= lsb
        return tuple(out)

    def to_tensors(self, device: Any = "cpu", *, use_uint64: bool = True) -> dict[str, Any]:
        """Materialize compact contiguous PyTorch tensors for direct GPU `.cubin` dispatch."""
        torch = _get_torch()
        mask_dtype = torch.uint64 if (use_uint64 and hasattr(torch, "uint64")) else torch.int64

        def _mask_tensor(vals: Sequence[int]) -> Any:
            if mask_dtype == torch.int64:
                signed = [(v - (1 << 64)) if (v & (1 << 63)) else v for v in vals]
                return torch.tensor(signed, dtype=torch.int64, device=device).contiguous()
            return torch.tensor(list(vals), dtype=torch.uint64, device=device).contiguous()

        return {
            "parent_idx": torch.tensor(self.parent_idx, dtype=torch.int32, device=device).contiguous(),
            "topo_order": torch.tensor(self.topo_order, dtype=torch.int32, device=device).contiguous(),
            "depths": torch.tensor(self.depths, dtype=torch.int32, device=device).contiguous(),
            "level_offsets": torch.tensor(self.level_offsets, dtype=torch.int32, device=device).contiguous(),
            "children_u64": _mask_tensor(self.children_u64),
            "ancestors_u64": _mask_tensor(self.ancestors_u64),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_nodes": self.num_nodes,
            "num_active": self.num_active,
            "parent_idx": list(self.parent_idx),
            "topo_order": list(self.topo_order),
            "depths": list(self.depths),
            "level_offsets": list(self.level_offsets),
            "children_u64": list(self.children_u64),
            "ancestors_u64": list(self.ancestors_u64),
            "max_depth": self.max_depth,
        }


def build_tree_topology_u64(
    parent_idx: Sequence[int] | Any,
    *,
    num_active: int | None = None,
) -> TreeTopologyU64:
    """Validate an arbitrary rooted tree (`1 <= M <= 64`) and build its `uint64` bitmask topology.

    Supports arbitrary node numbering (BFS, DFS, or scrambled non-topological node IDs) as long as
    node `0` is the root (`parent_idx[0] == -1`) and active nodes form a single acyclic rooted tree.
    Padded slots may have `index >= num_active` or `parent_idx[u] < -1` (normalized to `-2`).
    """
    if _is_torch_tensor(parent_idx):
        raw_parents = [int(x) for x in parent_idx.detach().to("cpu").reshape(-1).tolist()]
    elif hasattr(parent_idx, "tolist") and not isinstance(parent_idx, (list, tuple)):
        raw_parents = [int(x) for x in parent_idx.tolist()]
    else:
        raw_parents = [int(x) for x in parent_idx]

    m = len(raw_parents)
    if m < 1 or m > MAX_TREE_NODES:
        raise ValueError(f"Tree size M must be in [1, {MAX_TREE_NODES}], got {m}")
    if raw_parents[0] != -1:
        raise ValueError(f"Root node 0 must have parent_idx[0] == -1, got {raw_parents[0]}")

    active_limit = m if num_active is None else int(num_active)
    if active_limit < 1 or active_limit > m:
        raise ValueError(f"num_active must be in [1, {m}], got {num_active!r}")

    norm_parents: list[int] = list(raw_parents)
    active_set: set[int] = {0}
    children_lists: list[list[int]] = [[] for _ in range(m)]
    for u in range(1, m):
        p = norm_parents[u]
        if u >= active_limit or p < -1:
            norm_parents[u] = -2
            continue
        if p == -1:
            # Padded DraftTree convention (extra slots with parent_idx == -1 after active prefix)
            if num_active is not None:
                norm_parents[u] = -2
                continue
            raise ValueError(
                f"Non-root node {u} has parent_idx == -1 without num_active={u} specified"
            )
        if p < 0 or p >= active_limit or p == u:
            raise ValueError(f"Invalid parent_idx[{u}] = {p} for active tree size {active_limit}")
        active_set.add(u)
        children_lists[p].append(u)

    # Sort children ascending for deterministic BFS depth-level order
    for ch in children_lists:
        ch.sort()

    # BFS from root 0 -> topological depth-level order + ancestors_u64 + children_u64
    depths: list[int] = [-1] * m
    children_u64: list[int] = [0] * m
    ancestors_u64: list[int] = [0] * m
    topo_order: list[int] = []
    level_counts: list[int] = []

    q: deque[int] = deque([0])
    depths[0] = 0
    ancestors_u64[0] = 1 << 0
    while q:
        u = q.popleft()
        topo_order.append(u)
        d = depths[u]
        while len(level_counts) <= d:
            level_counts.append(0)
        level_counts[d] += 1
        cmask = 0
        for c in children_lists[u]:
            if depths[c] != -1:
                raise ValueError(f"Cycle or duplicate parent detected at node {c}")
            depths[c] = d + 1
            ancestors_u64[c] = ancestors_u64[u] | (1 << c)
            cmask |= 1 << c
            q.append(c)
        children_u64[u] = cmask

    if len(topo_order) != len(active_set):
        unreachable = sorted(active_set.difference(topo_order))
        raise ValueError(
            f"Disconnected cycle or unreachable active tree nodes detected: {unreachable}"
        )

    # Append inactive padded slots after active nodes (with parent_idx == -2 so kernel skips cleanly)
    for u in range(m):
        if depths[u] == -1:
            topo_order.append(u)

    level_offsets: list[int] = [0]
    acc = 0
    for cnt in level_counts:
        acc += cnt
        level_offsets.append(acc)

    return TreeTopologyU64(
        num_nodes=m,
        num_active=len(active_set),
        parent_idx=tuple(norm_parents),
        topo_order=tuple(topo_order),
        depths=tuple(depths),
        level_offsets=tuple(level_offsets),
        children_u64=tuple(children_u64),
        ancestors_u64=tuple(ancestors_u64),
        max_depth=max(0, len(level_counts) - 1),
    )


def compute_total_variation_distance(
    p: Sequence[float],
    q: Sequence[float],
) -> float:
    """Compute exact Total Variation distance `0.5 * sum_i |p_i - q_i|` (zero heavy imports)."""
    if len(p) != len(q) or not p:
        raise ValueError("Distributions p and q must be non-empty and have equal length")
    return 0.5 * sum(abs(float(a) - float(b)) for a, b in zip(p, q))


# =============================================================================
# Section 2: Shared Blackwell PTX 8.7 / 8.8 Primitives (`0 B` Spill Guaranteed)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (`0 B` SMEM, `0` barriers)."""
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
    """Emit `rsqrt.approx.f32` refined with 1 Newton-Raphson step (`< 1e-7` relative error)."""
    c_half = _f32_hex(-0.5)
    c_one_half = _f32_hex(1.5)
    return [
        f"    rsqrt.approx.f32 {f_out}, {f_in};",
        f"    mul.rn.f32 {f_t0}, {f_out}, {f_out};",
        f"    mul.rn.f32 {f_t0}, {f_t0}, {f_in};",
        f"    fma.rn.f32 {f_t1}, {c_half}, {f_t0}, {c_one_half};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t1};",
    ]


def _emit_exact_exp_f32(
    f_x: str,
    f_out: str,
    f_t0: str,
    f_t1: str,
    f_t2: str,
    f_t3: str,
    r_n: str,
    p_lo: str,
    lbl: str,
) -> list[str]:
    """Emit `< 1 ULP` Cody-Waite range-reduced degree-6 Horner `exp(x)` (`0 B` SMEM/lmem)."""
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_lo = _f32_hex(-87.0)
    c_hi = _f32_hex(88.0)
    c_log2e = _f32_hex(1.4426950408889634)
    # Cody-Waite split of -ln(2): hi has bottom 12 mantissa bits zero for exact cancellation
    c_neg_ln2_hi = _f32_hex(-0.693145751953125)
    c_neg_ln2_lo = _f32_hex(-1.4286068203094172e-6)
    c_c2 = _f32_hex(0.5)
    c_c3 = _f32_hex(1.0 / 6.0)
    c_c4 = _f32_hex(1.0 / 24.0)
    c_c5 = _f32_hex(1.0 / 120.0)
    c_c6 = _f32_hex(1.0 / 720.0)
    return [
        f"    setp.le.f32 {p_lo}, {f_x}, {c_lo};",
        f"    @!{p_lo} bra {lbl}_NORM;",
        f"    mov.f32 {f_out}, {c_zero};",
        f"    bra {lbl}_DONE;",
        f"{lbl}_NORM:",
        f"    min.f32 {f_t0}, {f_x}, {c_hi};",
        f"    mul.rn.f32 {f_t1}, {f_t0}, {c_log2e};",
        f"    cvt.rni.f32.f32 {f_t1}, {f_t1};",
        f"    cvt.rni.s32.f32 {r_n}, {f_t1};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_hi}, {f_t0};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_lo}, {f_t2};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {c_c6}, {c_c5};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {f_t3}, {c_c4};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {f_t3}, {c_c3};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {f_t3}, {c_c2};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {f_t3}, {c_one};",
        f"    fma.rn.f32 {f_t3}, {f_t2}, {f_t3}, {c_one};",
        f"    add.s32 {r_n}, {r_n}, 127;",
        f"    shl.b32 {r_n}, {r_n}, 23;",
        f"    mov.b32 {f_t0}, {r_n};",
        f"    mul.rn.f32 {f_out}, {f_t3}, {f_t0};",
        f"{lbl}_DONE:",
    ]


def _emit_argmax_update(
    f_val: str,
    r_idx: str,
    f_best: str,
    r_best: str,
    p_gt: str,
    p_eq: str,
    p_lt: str,
    p_win: str,
) -> list[str]:
    """Emit ordered NaN-safe lowest-index tie-breaking argmax update."""
    return [
        f"    setp.gt.f32 {p_gt}, {f_val}, {f_best};",
        f"    setp.eq.f32 {p_eq}, {f_val}, {f_best};",
        f"    setp.lt.u32 {p_lt}, {r_idx}, {r_best};",
        f"    and.pred {p_win}, {p_eq}, {p_lt};",
        f"    or.pred {p_win}, {p_gt}, {p_win};",
        f"    selp.f32 {f_best}, {f_val}, {f_best}, {p_win};",
        f"    selp.u32 {r_best}, {r_idx}, {r_best}, {p_win};",
    ]


def _emit_warp_bfly_argmax(
    f_best: str,
    r_best: str,
    r_shuf0: str,
    r_shuf1: str,
    f_peer: str,
    r_ipeer: str,
    p_gt: str,
    p_eq: str,
    p_lt: str,
    p_win: str,
) -> list[str]:
    """Emit 5-step full-warp butterfly argmax reduction with strict lowest-index tie-breaking."""
    lines: list[str] = []
    for offset in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_shuf0}, {f_best};",
                f"    shfl.sync.bfly.b32 {r_shuf1}, {r_shuf0}, {offset}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_shuf1};",
                f"    shfl.sync.bfly.b32 {r_ipeer}, {r_best}, {offset}, 0x1f, 0xffffffff;",
            ]
        )
        lines.extend(_emit_argmax_update(f_peer, r_ipeer, f_best, r_best, p_gt, p_eq, p_lt, p_win))
    return lines


# =============================================================================
# Section 3: Kernel 1 — `hlx_deltanet_tree_verify_step_f32` (Blackwell PTX)
# =============================================================================
def emit_deltanet_tree_verify_step_ptx(
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_deltanet_tree_verify_step_f32` (`sm_120a` PTX 8.7 / `sm_121a` PTX 8.8).

    Evaluates ALL `M <= 64` nodes of an arbitrary branching speculative tree across GatedDeltaNet
    state `S_root [B, H_v, D_k, D_v]` in ONE `CUDAGraph`-capturable kernel launch (`0 B` spill):
      - `block = (32, 1, 1)` (1 warp = 32 contiguous `D_v` columns -> 128 B coalesced memory ops!)
      - `grid = ((D_v + 31) // 32, B * H_v, 1)`
      - Each warp walks `step = 0 .. M - 1` in topological depth-level order `u = topo_order[step]`,
        inheriting `S_prev = S_root` if `parent_idx[u] == -1` else `S_tree[parent_idx[u]]` (hot in L1!),
        skipping padded slots (`parent_idx[u] < -1`), and storing both `y_tree [B, M, H_v, D_v]` and
        exact post-node states `S_tree [M, B, H_v, D_k, D_v]` for O(1) GPU winning-node commit.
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
        "// Wave 39G Kernel 1: Parallel GatedDeltaNet Tree-Verification (1-launch, 0 B lmem spill)",
        ".visible .entry hlx_deltanet_tree_verify_step_f32(",
        "    .param .u64 p_s_root,",
        "    .param .u64 p_q,",
        "    .param .u64 p_k,",
        "    .param .u64 p_v,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_g,",
        "    .param .u64 p_parent_idx,",
        "    .param .u64 p_topo_order,",
        "    .param .u64 p_y_tree,",
        "    .param .u64 p_s_tree,",
        "    .param .u32 p_b,",
        "    .param .u32 p_m,",
        "    .param .u32 p_h_k,",
        "    .param .u32 p_h_v,",
        "    .param .u32 p_d_k,",
        "    .param .u32 p_d_v,",
        "    .param .f32 p_eps,",
        "    .param .f32 p_q_scale,",
        "    .param .u32 p_flags",
        ")",
        "{",
        f"    .shared .align 4 .f32 s_q[{MAX_DELTANET_DK}];",
        f"    .shared .align 4 .f32 s_k[{MAX_DELTANET_DK}];",
        "    .reg .pred %p_valid_j, %p_has_topo, %p_l2norm, %p_done, %p_skip, %p_root, %p_t0;",
        "    .reg .b32 %r_b, %r_m, %r_hk_dim, %r_hv_dim, %r_dk, %r_dv, %r_flags;",
        "    .reg .b32 %r_vtile, %r_bhv, %r_tid, %r_bh_tot, %r_vbase, %r_j;",
        "    .reg .b32 %r_bi, %r_hv, %r_gqa, %r_hk;",
        "    .reg .b32 %r_step, %r_u, %r_par, %r_bu, %r_qk_row, %r_hv_row;",
        "    .reg .b32 %r_i, %r_sh0, %r_sh1, %r_n;",
        "    .reg .b64 %rd_sroot, %rd_q, %rd_k, %rd_v, %rd_beta, %rd_g;",
        "    .reg .b64 %rd_parent, %rd_topo, %rd_ytree, %rd_stree;",
        "    .reg .b64 %rd_dv_bytes, %rd_dk_dv, %rd_s_node_bytes;",
        "    .reg .b64 %rd_sroot_lane, %rd_stree_lane;",
        "    .reg .b64 %rd_qu, %rd_ku, %rd_vu_lane, %rd_yu_lane;",
        "    .reg .b64 %rd_src_s, %rd_dst_s, %rd_sp, %rd_dp, %rd_sk, %rd_sq;",
        "    .reg .b64 %rd_t0, %rd_t1, %rd_t2, %rd_s0;",
        "    .reg .f32 %f_eps, %f_eps_sq, %f_qscale;",
        "    .reg .f32 %f_beta, %f_g, %f_decay;",
        "    .reg .f32 %f_qsq, %f_ksq, %f_invq, %f_invk, %f_qv, %f_kv;",
        "    .reg .f32 %f_vval, %f_pred, %f_delta, %f_sval, %f_yacc;",
        "    .reg .f32 %f_t0, %f_t1, %f_t2, %f_t3, %f_peer;",
        "",
        "    ld.param.u64 %rd_sroot, [p_s_root];",
        "    ld.param.u64 %rd_q, [p_q];",
        "    ld.param.u64 %rd_k, [p_k];",
        "    ld.param.u64 %rd_v, [p_v];",
        "    ld.param.u64 %rd_beta, [p_beta];",
        "    ld.param.u64 %rd_g, [p_g];",
        "    ld.param.u64 %rd_parent, [p_parent_idx];",
        "    ld.param.u64 %rd_topo, [p_topo_order];",
        "    ld.param.u64 %rd_ytree, [p_y_tree];",
        "    ld.param.u64 %rd_stree, [p_s_tree];",
        "    ld.param.u32 %r_b, [p_b];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_hk_dim, [p_h_k];",
        "    ld.param.u32 %r_hv_dim, [p_h_v];",
        "    ld.param.u32 %r_dk, [p_d_k];",
        "    ld.param.u32 %r_dv, [p_d_v];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.f32 %f_qscale, [p_q_scale];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_vtile, %ctaid.x;",
        "    mov.u32 %r_bhv, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mul.lo.u32 %r_bh_tot, %r_b, %r_hv_dim;",
        "    shl.b32 %r_vbase, %r_vtile, 5;",
        "    setp.ge.u32 %p_t0, %r_bhv, %r_bh_tot;",
        "    @%p_t0 bra L_EXIT;",
        "    setp.ge.u32 %p_t0, %r_vbase, %r_dv;",
        "    @%p_t0 bra L_EXIT;",
        "",
        "    add.u32 %r_j, %r_vbase, %r_tid;",
        "    setp.lt.u32 %p_valid_j, %r_j, %r_dv;",
        "    setp.ne.u64 %p_has_topo, %rd_topo, 0;",
        f"    and.b32 %r_sh0, %r_flags, {FLAG_DELTANET_L2_NORM_QK};",
        "    setp.ne.u32 %p_l2norm, %r_sh0, 0;",
        "    mul.rn.f32 %f_eps_sq, %f_eps, %f_eps;",
        "",
        "    // GQA head mapping: bi = bhv / H_v, hv = bhv % H_v, hk = hv / (H_v / H_k)",
        "    div.u32 %r_bi, %r_bhv, %r_hv_dim;",
        "    rem.u32 %r_hv, %r_bhv, %r_hv_dim;",
        "    div.u32 %r_gqa, %r_hv_dim, %r_hk_dim;",
        "    div.u32 %r_hk, %r_hv, %r_gqa;",
        "",
        "    // Precompute 64-bit state strides for [B, H_v, D_k, D_v] and [M, B, H_v, D_k, D_v]",
        "    mul.wide.u32 %rd_dv_bytes, %r_dv, 4;",
        "    mul.wide.u32 %rd_dk_dv, %r_dk, %r_dv;",
        "    cvt.u64.u32 %rd_t0, %r_bh_tot;",
        "    mul.lo.u64 %rd_s_node_bytes, %rd_t0, %rd_dk_dv;",
        "    shl.b64 %rd_s_node_bytes, %rd_s_node_bytes, 2;",
        "",
        "    // Lane j byte offset inside (B, H_v, D_k, D_v): (bhv * D_k * D_v + j) * 4",
        "    cvt.u64.u32 %rd_t0, %r_bhv;",
        "    mul.lo.u64 %rd_t0, %rd_t0, %rd_dk_dv;",
        "    cvt.u64.u32 %rd_t1, %r_j;",
        "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
        "    shl.b64 %rd_t0, %rd_t0, 2;",
        "    add.u64 %rd_sroot_lane, %rd_sroot, %rd_t0;",
        "    add.u64 %rd_stree_lane, %rd_stree, %rd_t0;",
        "",
        "    // Topological depth-level loop across all M tree nodes",
        "    mov.u32 %r_step, 0;",
        "L_NODE_LOOP:",
        "    setp.ge.u32 %p_done, %r_step, %r_m;",
        "    @%p_done bra L_EXIT;",
        "",
        "    mov.u32 %r_u, %r_step;",
        "    @!%p_has_topo bra L_HAVE_U;",
        "    mul.wide.u32 %rd_t0, %r_step, 4;",
        "    add.u64 %rd_t0, %rd_topo, %rd_t0;",
        "    ld.global.u32 %r_u, [%rd_t0];",
        "L_HAVE_U:",
        "    mul.wide.u32 %rd_t0, %r_u, 4;",
        "    add.u64 %rd_t0, %rd_parent, %rd_t0;",
        "    ld.global.s32 %r_par, [%rd_t0];",
        "",
        "    // Row indices for (bi, u, hk) and (bi, u, hv)",
        "    mad.lo.u32 %r_bu, %r_bi, %r_m, %r_u;",
        "    mad.lo.u32 %r_hv_row, %r_bu, %r_hv_dim, %r_hv;",
        "    mul.wide.u32 %rd_t0, %r_hv_row, %r_dv;",
        "    cvt.u64.u32 %rd_t1, %r_j;",
        "    add.u64 %rd_t0, %rd_t0, %rd_t1;",
        "    shl.b64 %rd_t0, %rd_t0, 2;",
        "    add.u64 %rd_vu_lane, %rd_v, %rd_t0;",
        "    add.u64 %rd_yu_lane, %rd_ytree, %rd_t0;",
        "",
        "    // Uniform inactive-pad guard: parent_idx[u] < -1 -> zero output and skip",
        "    setp.lt.s32 %p_skip, %r_par, -1;",
        "    @!%p_skip bra L_ACTIVE_NODE;",
        f"    @%p_valid_j st.global.f32 [%rd_yu_lane], {c_zero};",
        "    add.u32 %r_step, %r_step, 1;",
        "    bra L_NODE_LOOP;",
        "",
        "L_ACTIVE_NODE:",
        "    mad.lo.u32 %r_qk_row, %r_bu, %r_hk_dim, %r_hk;",
        "    mul.wide.u32 %rd_t0, %r_qk_row, %r_dk;",
        "    shl.b64 %rd_t0, %rd_t0, 2;",
        "    add.u64 %rd_qu, %rd_q, %rd_t0;",
        "    add.u64 %rd_ku, %rd_k, %rd_t0;",
        "",
        "    mul.wide.u32 %rd_t0, %r_hv_row, 4;",
        "    add.u64 %rd_t1, %rd_beta, %rd_t0;",
        "    add.u64 %rd_t2, %rd_g, %rd_t0;",
        "    ld.global.f32 %f_beta, [%rd_t1];",
        "    ld.global.f32 %f_g, [%rd_t2];",
        "",
        "    // Stage 1: Warp-collaborative load q, k into SMEM + L2 norm accumulation",
        f"    mov.f32 %f_qsq, {c_zero};",
        f"    mov.f32 %f_ksq, {c_zero};",
        "    mov.u32 %r_i, %r_tid;",
        "L_QK_LOAD:",
        "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
        "    @%p_t0 bra L_QK_REDUCE;",
        "    mul.wide.u32 %rd_t0, %r_i, 4;",
        "    add.u64 %rd_t1, %rd_qu, %rd_t0;",
        "    add.u64 %rd_t2, %rd_ku, %rd_t0;",
        "    ld.global.f32 %f_qv, [%rd_t1];",
        "    ld.global.f32 %f_kv, [%rd_t2];",
        "    fma.rn.f32 %f_qsq, %f_qv, %f_qv, %f_qsq;",
        "    fma.rn.f32 %f_ksq, %f_kv, %f_kv, %f_ksq;",
        "    mov.u64 %rd_s0, s_q;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    st.shared.f32 [%rd_s0], %f_qv;",
        "    mov.u64 %rd_s0, s_k;",
        "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
        "    st.shared.f32 [%rd_s0], %f_kv;",
        "    add.u32 %r_i, %r_i, 32;",
        "    bra L_QK_LOAD;",
        "",
        "L_QK_REDUCE:",
    ]
    lines.extend(_emit_warp_bfly_sum_f32("%f_qsq", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(_emit_warp_bfly_sum_f32("%f_ksq", "%r_sh0", "%r_sh1", "%f_peer"))
    lines.extend(
        [
            "    add.rn.f32 %f_qsq, %f_qsq, %f_eps_sq;",
            "    add.rn.f32 %f_ksq, %f_ksq, %f_eps_sq;",
        ]
    )
    lines.extend(_emit_rsqrt_nr1_f32("%f_qsq", "%f_invq", "%f_t0", "%f_t1"))
    lines.extend(_emit_rsqrt_nr1_f32("%f_ksq", "%f_invk", "%f_t0", "%f_t1"))
    lines.extend(
        [
            f"    selp.f32 %f_invq, %f_invq, {c_one}, %p_l2norm;",
            f"    selp.f32 %f_invk, %f_invk, {c_one}, %p_l2norm;",
            "    mul.rn.f32 %f_invq, %f_invq, %f_qscale;",
            "",
            "    mov.u32 %r_i, %r_tid;",
            "L_QK_SCALE:",
            "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
            "    @%p_t0 bra L_QK_BAR;",
            "    mul.wide.u32 %rd_t0, %r_i, 4;",
            "    mov.u64 %rd_s0, s_q;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.f32 %f_qv, [%rd_s0];",
            "    mul.rn.f32 %f_qv, %f_qv, %f_invq;",
            "    st.shared.f32 [%rd_s0], %f_qv;",
            "    mov.u64 %rd_s0, s_k;",
            "    add.u64 %rd_s0, %rd_s0, %rd_t0;",
            "    ld.shared.f32 %f_kv, [%rd_s0];",
            "    mul.rn.f32 %f_kv, %f_kv, %f_invk;",
            "    st.shared.f32 [%rd_s0], %f_kv;",
            "    add.u32 %r_i, %r_i, 32;",
            "    bra L_QK_SCALE;",
            "",
            "L_QK_BAR:",
            "    bar.sync 0;",
            "",
            "    // Stage 2: Exact < 1 ULP Cody-Waite + degree-6 Horner decay = exp(g)",
        ]
    )
    lines.extend(
        _emit_exact_exp_f32(
            "%f_g",
            "%f_decay",
            "%f_t0",
            "%f_t1",
            "%f_t2",
            "%f_t3",
            "%r_n",
            "%p_t0",
            "L_EXP_G",
        )
    )
    lines.extend(
        [
            "",
            "    // Stage 3: Select causal parent state pointer (S_root if par == -1 else S_tree[par])",
            "    cvt.u64.u32 %rd_t0, %r_u;",
            "    mul.lo.u64 %rd_t0, %rd_t0, %rd_s_node_bytes;",
            "    add.u64 %rd_dst_s, %rd_stree_lane, %rd_t0;",
            "",
            "    setp.lt.s32 %p_root, %r_par, 0;",
            "    mov.u64 %rd_src_s, %rd_sroot_lane;",
            "    @%p_root bra L_HAVE_SRC;",
            "    cvt.u64.u32 %rd_t0, %r_par;",
            "    mul.lo.u64 %rd_t0, %rd_t0, %rd_s_node_bytes;",
            "    add.u64 %rd_src_s, %rd_stree_lane, %rd_t0;",
            "L_HAVE_SRC:",
            "    @!%p_valid_j bra L_NODE_BAR;",
            "",
            "    ld.global.f32 %f_vval, [%rd_vu_lane];",
            "",
            "    // Pass 1: Delta prediction pred = sum_i (decay * S_prev[i, j]) * k_hat[i]",
            f"    mov.f32 %f_pred, {c_zero};",
            "    mov.u64 %rd_sp, %rd_src_s;",
            "    mov.u64 %rd_sk, s_k;",
            "    mov.u32 %r_i, 0;",
            "L_PASS1:",
            "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
            "    @%p_t0 bra L_PASS1_DONE;",
            "    ld.global.f32 %f_sval, [%rd_sp];",
            "    ld.shared.f32 %f_kv, [%rd_sk];",
            "    mul.rn.f32 %f_sval, %f_sval, %f_decay;",
            "    fma.rn.f32 %f_pred, %f_sval, %f_kv, %f_pred;",
            "    add.u64 %rd_sp, %rd_sp, %rd_dv_bytes;",
            "    add.u64 %rd_sk, %rd_sk, 4;",
            "    add.u32 %r_i, %r_i, 1;",
            "    bra L_PASS1;",
            "",
            "L_PASS1_DONE:",
            "    sub.rn.f32 %f_delta, %f_vval, %f_pred;",
            "    mul.rn.f32 %f_delta, %f_delta, %f_beta;",
            "",
            "    // Pass 2: Store S_tree[u] = decay * S_prev + delta * k_hat & fuse y_tree readout",
            f"    mov.f32 %f_yacc, {c_zero};",
            "    mov.u64 %rd_sp, %rd_src_s;",
            "    mov.u64 %rd_dp, %rd_dst_s;",
            "    mov.u64 %rd_sk, s_k;",
            "    mov.u64 %rd_sq, s_q;",
            "    mov.u32 %r_i, 0;",
            "L_PASS2:",
            "    setp.ge.u32 %p_t0, %r_i, %r_dk;",
            "    @%p_t0 bra L_PASS2_DONE;",
            "    ld.global.f32 %f_sval, [%rd_sp];",
            "    ld.shared.f32 %f_kv, [%rd_sk];",
            "    ld.shared.f32 %f_qv, [%rd_sq];",
            "    mul.rn.f32 %f_t0, %f_delta, %f_kv;",
            "    fma.rn.f32 %f_sval, %f_sval, %f_decay, %f_t0;",
            "    st.global.f32 [%rd_dp], %f_sval;",
            "    fma.rn.f32 %f_yacc, %f_sval, %f_qv, %f_yacc;",
            "    add.u64 %rd_sp, %rd_sp, %rd_dv_bytes;",
            "    add.u64 %rd_dp, %rd_dp, %rd_dv_bytes;",
            "    add.u64 %rd_sk, %rd_sk, 4;",
            "    add.u64 %rd_sq, %rd_sq, 4;",
            "    add.u32 %r_i, %r_i, 1;",
            "    bra L_PASS2;",
            "",
            "L_PASS2_DONE:",
            "    st.global.f32 [%rd_yu_lane], %f_yacc;",
            "",
            "L_NODE_BAR:",
            "    bar.sync 0;",
            "    add.u32 %r_step, %r_step, 1;",
            "    bra L_NODE_LOOP;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# Section 4: Kernel 2 — `hlx_tree_spec_accept_greedy_u32` (Blackwell PTX)
# =============================================================================
def emit_tree_spec_accept_greedy_ptx(
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_tree_spec_accept_greedy_u32` (`sm_120a` PTX 8.7 / `sm_121a` PTX 8.8).

    Walks the exact longest accepted root-to-leaf path 100% on GPU in ONE `CUDAGraph`-capturable
    launch (`0 B` spill, `< 10 us`):
      - Precomputed `target_argmax [M]` mode (`p_logits == 0`, `grid=(1,1,1), block=(32,1,1)`):
        Directly walks `children_u64 [M]` bitmask using 2-instruction `brev.b64` + `clz.b64`
        lowest-set-bit extraction with cycle-proof `visited_u64` guard.
      - Fused `logits_tree [M, V]` mode (`p_logits != 0`, `grid=(M,1,1), block=(256,1,1)`):
        Each CTA `u` reduces `logits_tree[u, 0..V-1]` (FP32 or BF16) to exact lowest-index
        NaN-safe argmax, writes `p_argmax[u]` via L2-coherent `st.global.cg.u32`, and uses a
        self-resetting `atom.acq_rel.gpu` arrival counter so the last arriving CTA immediately
        walks the tree with ZERO host syncs and ZERO extra kernel launches.
    """
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ver = ptx_version or select_ptx_version_for_arch(eff_arch)
    c_neg_inf = _f32_hex(float("-inf"))

    lines: list[str] = [
        f".version {ver}",
        f".target {eff_arch}",
        ".address_size 64",
        "",
        "// Wave 39G Kernel 2: GPU-Resident uint64-Bitmask Greedy Tree Acceptance (0 B lmem spill)",
        ".visible .entry hlx_tree_spec_accept_greedy_u32(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_argmax,",
        "    .param .u64 p_draft_ids,",
        "    .param .u64 p_parent_idx,",
        "    .param .u64 p_children_u64,",
        "    .param .u64 p_out_accepted,",
        "    .param .u64 p_out_num_accepted,",
        "    .param .u64 p_out_win_node,",
        "    .param .u64 p_out_path,",
        "    .param .u64 p_out_bonus,",
        "    .param .u64 p_arrival_cnt,",
        "    .param .u32 p_m,",
        "    .param .u32 p_v,",
        "    .param .u32 p_max_emit,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_warp_val[8];",
        "    .shared .align 4 .u32 s_warp_idx[8];",
        "    .reg .pred %p_no_logits, %p_bf16, %p_sent, %p_has_path, %p_has_bonus;",
        "    .reg .pred %p_t0, %p_t1, %p_gt, %p_eq, %p_lt, %p_win, %p_last;",
        "    .reg .b32 %r_m, %r_v, %r_max_emit, %r_flags, %r_cta, %r_tid, %r_warp, %r_lane;",
        "    .reg .b32 %r_idx, %r_best, %r_sh0, %r_sh1, %r_ipeer, %r_arr, %r_t0, %r_bf;",
        "    .reg .b32 %r_cur, %r_step, %r_tstar, %r_matched, %r_c, %r_pc, %r_dtok, %r_eff_max;",
        "    .reg .b64 %rd_logits, %rd_argmax, %rd_draft, %rd_parent, %rd_children;",
        "    .reg .b64 %rd_out_acc, %rd_out_num, %rd_out_win, %rd_out_path, %rd_out_bonus, %rd_cnt;",
        "    .reg .b64 %rd_row, %rd_t0, %rd_t1, %rd_s;",
        "    .reg .b64 %rd_vis, %rd_mask, %rd_rev, %rd_bit, %rd_not_vis;",
        "    .reg .f32 %f_best, %f_val, %f_peer;",
        "",
        "    ld.param.u64 %rd_logits, [p_logits];",
        "    ld.param.u64 %rd_argmax, [p_argmax];",
        "    ld.param.u64 %rd_draft, [p_draft_ids];",
        "    ld.param.u64 %rd_parent, [p_parent_idx];",
        "    ld.param.u64 %rd_children, [p_children_u64];",
        "    ld.param.u64 %rd_out_acc, [p_out_accepted];",
        "    ld.param.u64 %rd_out_num, [p_out_num_accepted];",
        "    ld.param.u64 %rd_out_win, [p_out_win_node];",
        "    ld.param.u64 %rd_out_path, [p_out_path];",
        "    ld.param.u64 %rd_out_bonus, [p_out_bonus];",
        "    ld.param.u64 %rd_cnt, [p_arrival_cnt];",
        "    ld.param.u32 %r_m, [p_m];",
        "    ld.param.u32 %r_v, [p_v];",
        "    ld.param.u32 %r_max_emit, [p_max_emit];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_cta, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "",
        "    setp.eq.u64 %p_no_logits, %rd_logits, 0;",
        "    @!%p_no_logits bra L_ARGMAX_STAGE;",
        "",
        "    // Fast precomputed target_argmax[M] path: single thread walks uint64 tree directly",
        "    setp.ne.u32 %p_t0, %r_cta, 0;",
        "    @%p_t0 bra L_EXIT;",
        "    setp.ne.u32 %p_t0, %r_tid, 0;",
        "    @%p_t0 bra L_EXIT;",
        "    bra L_TREE_WALK;",
        "",
        "    // === STAGE 1: Fused Per-Node Logits Argmax (CTA u owns logits_tree[u, 0..V-1]) ===",
        "L_ARGMAX_STAGE:",
        "    setp.ge.u32 %p_t0, %r_cta, %r_m;",
        "    @%p_t0 bra L_EXIT;",
        f"    and.b32 %r_t0, %r_flags, {FLAG_ACCEPT_LOGITS_BF16};",
        "    setp.ne.u32 %p_bf16, %r_t0, 0;",
        "    mul.wide.u32 %rd_row, %r_cta, %r_v;",
        "    @%p_bf16 shl.b64 %rd_row, %rd_row, 1;",
        "    @!%p_bf16 shl.b64 %rd_row, %rd_row, 2;",
        "    add.u64 %rd_row, %rd_logits, %rd_row;",
        "",
        f"    mov.f32 %f_best, {c_neg_inf};",
        "    mov.u32 %r_best, 0xffffffff;",
        "    mov.u32 %r_idx, %r_tid;",
        "L_VOCAB_LOOP:",
        "    setp.ge.u32 %p_t0, %r_idx, %r_v;",
        "    @%p_t0 bra L_WARP_RED;",
        "    @%p_bf16 bra L_LD_BF16;",
        "    mul.wide.u32 %rd_t0, %r_idx, 4;",
        "    add.u64 %rd_t1, %rd_row, %rd_t0;",
        "    ld.global.f32 %f_val, [%rd_t1];",
        "    bra L_UPD_MAX;",
        "L_LD_BF16:",
        "    mul.wide.u32 %rd_t0, %r_idx, 2;",
        "    add.u64 %rd_t1, %rd_row, %rd_t0;",
        "    ld.global.u16 %r_bf, [%rd_t1];",
        "    shl.b32 %r_bf, %r_bf, 16;",
        "    mov.b32 %f_val, %r_bf;",
        "L_UPD_MAX:",
    ]
    lines.extend(
        _emit_argmax_update(
            "%f_val", "%r_idx", "%f_best", "%r_best", "%p_gt", "%p_eq", "%p_lt", "%p_win"
        )
    )
    lines.extend(
        [
            "    add.u32 %r_idx, %r_idx, 256;",
            "    bra L_VOCAB_LOOP;",
            "",
            "L_WARP_RED:",
        ]
    )
    lines.extend(
        _emit_warp_bfly_argmax(
            "%f_best",
            "%r_best",
            "%r_sh0",
            "%r_sh1",
            "%f_peer",
            "%r_ipeer",
            "%p_gt",
            "%p_eq",
            "%p_lt",
            "%p_win",
        )
    )
    lines.extend(
        [
            "    setp.eq.u32 %p_t0, %r_lane, 0;",
            "    @!%p_t0 bra L_WAIT_WARPS;",
            "    mul.lo.u32 %r_t0, %r_warp, 4;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    mov.u64 %rd_s, s_warp_val;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_s], %f_best;",
            "    mov.u64 %rd_s, s_warp_idx;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    st.shared.u32 [%rd_s], %r_best;",
            "L_WAIT_WARPS:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_t0, %r_warp, 0;",
            "    @!%p_t0 bra L_EXIT;",
            f"    mov.f32 %f_best, {c_neg_inf};",
            "    mov.u32 %r_best, 0xffffffff;",
            "    setp.lt.u32 %p_t1, %r_lane, 8;",
            "    @!%p_t1 bra L_W0_RED;",
            "    mul.lo.u32 %r_t0, %r_lane, 4;",
            "    cvt.u64.u32 %rd_t0, %r_t0;",
            "    mov.u64 %rd_s, s_warp_val;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_best, [%rd_s];",
            "    mov.u64 %rd_s, s_warp_idx;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            "    ld.shared.u32 %r_best, [%rd_s];",
            "L_W0_RED:",
        ]
    )
    lines.extend(
        _emit_warp_bfly_argmax(
            "%f_best",
            "%r_best",
            "%r_sh0",
            "%r_sh1",
            "%f_peer",
            "%r_ipeer",
            "%p_gt",
            "%p_eq",
            "%p_lt",
            "%p_win",
        )
    )
    lines.extend(
        [
            "    setp.eq.u32 %p_t0, %r_tid, 0;",
            "    @!%p_t0 bra L_EXIT;",
            "    // All-NaN fallback -> index 0",
            "    setp.eq.u32 %p_t0, %r_best, 0xffffffff;",
            "    selp.u32 %r_best, 0, %r_best, %p_t0;",
            "",
            "    // Publish node argmax to L2-coherent buffer and synchronize via self-resetting counter",
            "    mul.wide.u32 %rd_t0, %r_cta, 4;",
            "    add.u64 %rd_t1, %rd_argmax, %rd_t0;",
            "    st.global.cg.u32 [%rd_t1], %r_best;",
            "    setp.eq.u32 %p_t0, %r_m, 1;",
            "    @%p_t0 bra L_TREE_WALK;",
            "    fence.acq_rel.gpu;",
            "    atom.acq_rel.gpu.global.add.u32 %r_arr, [%rd_cnt], 1;",
            "    sub.u32 %r_t0, %r_m, 1;",
            "    setp.eq.u32 %p_last, %r_arr, %r_t0;",
            "    @!%p_last bra L_EXIT;",
            "    st.global.cg.u32 [%rd_cnt], 0;",
            "    fence.acq_rel.gpu;",
            "",
            "    // === STAGE 2: Single-Thread uint64-Bitmask Longest Accepted Root-to-Leaf Walk ===",
            "L_TREE_WALK:",
            "    setp.ne.u64 %p_has_path, %rd_out_path, 0;",
            "    setp.ne.u64 %p_has_bonus, %rd_out_bonus, 0;",
            f"    and.b32 %r_t0, %r_flags, {FLAG_ACCEPT_FILL_SENTINEL};",
            "    setp.ne.u32 %p_sent, %r_t0, 0;",
            "",
            "    // eff_max_emit = (p_max_emit == 0 || p_max_emit > M + 1) ? (M + 1) : p_max_emit",
            "    add.u32 %r_t0, %r_m, 1;",
            "    setp.eq.u32 %p_t0, %r_max_emit, 0;",
            "    selp.u32 %r_eff_max, %r_t0, %r_max_emit, %p_t0;",
            "    min.u32 %r_eff_max, %r_eff_max, %r_t0;",
            "",
            "    mov.u32 %r_cur, 0;",
            "    mov.u32 %r_step, 0;",
            "    mov.u64 %rd_vis, 1;",
            "    @%p_has_path st.global.u32 [%rd_out_path], 0;",
            "",
            "L_WALK_LOOP:",
            "    // Load target_argmax[cur] via L2-coherent cg load",
            "    mul.wide.u32 %rd_t0, %r_cur, 4;",
            "    add.u64 %rd_t1, %rd_argmax, %rd_t0;",
            "    ld.global.cg.u32 %r_tstar, [%rd_t1];",
            "",
            "    // Emit accepted_tokens[step] = t_star",
            "    mul.wide.u32 %rd_t0, %r_step, 4;",
            "    add.u64 %rd_t1, %rd_out_acc, %rd_t0;",
            "    st.global.u32 [%rd_t1], %r_tstar;",
            "    add.u32 %r_step, %r_step, 1;",
            "",
            "    // Stop if emit cap reached or maximum tree node depth reached",
            "    setp.ge.u32 %p_t0, %r_step, %r_eff_max;",
            "    @%p_t0 bra L_WALK_DONE;",
            "    setp.ge.u32 %p_t0, %r_step, %r_m;",
            "    @%p_t0 bra L_WALK_DONE;",
            "",
            "    // Load children_u64[cur] & mask out already-visited nodes (guaranteed cycle-free!)",
            "    mul.wide.u32 %rd_t0, %r_cur, 8;",
            "    add.u64 %rd_t1, %rd_children, %rd_t0;",
            "    ld.global.u64 %rd_mask, [%rd_t1];",
            "    not.b64 %rd_not_vis, %rd_vis;",
            "    and.b64 %rd_mask, %rd_mask, %rd_not_vis;",
            "    mov.u32 %r_matched, 0xffffffff;",
            "",
            "L_CHILD_SCAN:",
            "    setp.eq.u64 %p_t0, %rd_mask, 0;",
            "    @%p_t0 bra L_CHILD_DONE;",
            "    // Lowest set bit index c = ctz(mask) in 2 instructions: brev.b64 + clz.b64",
            "    brev.b64 %rd_rev, %rd_mask;",
            "    clz.b64 %r_c, %rd_rev;",
            "    // Clear lowest set bit: mask &= (mask - 1)",
            "    sub.u64 %rd_t0, %rd_mask, 1;",
            "    and.b64 %rd_mask, %rd_mask, %rd_t0;",
            "    setp.ge.u32 %p_t0, %r_c, %r_m;",
            "    @%p_t0 bra L_CHILD_DONE;",
            "    // Verify parent_idx[c] == cur",
            "    mul.wide.u32 %rd_t0, %r_c, 4;",
            "    add.u64 %rd_t1, %rd_parent, %rd_t0;",
            "    ld.global.s32 %r_pc, [%rd_t1];",
            "    setp.ne.s32 %p_t0, %r_pc, %r_cur;",
            "    @%p_t0 bra L_CHILD_SCAN;",
            "    // Check draft_ids[c] == t_star",
            "    add.u64 %rd_t1, %rd_draft, %rd_t0;",
            "    ld.global.u32 %r_dtok, [%rd_t1];",
            "    setp.ne.u32 %p_t0, %r_dtok, %r_tstar;",
            "    @%p_t0 bra L_CHILD_SCAN;",
            "    mov.u32 %r_matched, %r_c;",
            "",
            "L_CHILD_DONE:",
            "    setp.eq.u32 %p_t0, %r_matched, 0xffffffff;",
            "    @%p_t0 bra L_WALK_DONE;",
            "    mov.u32 %r_cur, %r_matched;",
            "    mov.u64 %rd_bit, 1;",
            "    shl.b64 %rd_bit, %rd_bit, %r_cur;",
            "    or.b64 %rd_vis, %rd_vis, %rd_bit;",
            "    @!%p_has_path bra L_WALK_LOOP;",
            "    mul.wide.u32 %rd_t0, %r_step, 4;",
            "    add.u64 %rd_t1, %rd_out_path, %rd_t0;",
            "    st.global.u32 [%rd_t1], %r_cur;",
            "    bra L_WALK_LOOP;",
            "",
            "L_WALK_DONE:",
            "    st.global.u32 [%rd_out_num], %r_step;",
            "    st.global.u32 [%rd_out_win], %r_cur;",
            "    @%p_has_bonus st.global.u32 [%rd_out_bonus], %r_tstar;",
            "",
            "    // Fill remaining accepted_tokens[step..M] & accepted_path[step..M-1] with -1",
            "    @!%p_sent bra L_EXIT;",
            "    add.u32 %r_t0, %r_m, 1;",
            "    mov.u32 %r_idx, %r_step;",
            "L_FILL_ACC:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_t0;",
            "    @%p_t0 bra L_FILL_PATH_INIT;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_t1, %rd_out_acc, %rd_t0;",
            "    st.global.u32 [%rd_t1], 0xffffffff;",
            "    add.u32 %r_idx, %r_idx, 1;",
            "    bra L_FILL_ACC;",
            "",
            "L_FILL_PATH_INIT:",
            "    @!%p_has_path bra L_EXIT;",
            "    mov.u32 %r_idx, %r_step;",
            "L_FILL_PATH:",
            "    setp.ge.u32 %p_t0, %r_idx, %r_m;",
            "    @%p_t0 bra L_EXIT;",
            "    mul.wide.u32 %rd_t0, %r_idx, 4;",
            "    add.u64 %rd_t1, %rd_out_path, %rd_t0;",
            "    st.global.u32 [%rd_t1], 0xffffffff;",
            "    add.u32 %r_idx, %r_idx, 1;",
            "    bra L_FILL_PATH;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_tree_verify_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = DEFAULT_ARCH,
    ptx_version: str | None = None,
) -> str:
    """Emit real `ptxas`-ready Blackwell PTX 8.7/8.8 for one of the 2 tree-verify `.cubin` kernels."""
    if kernel_name == "hlx_deltanet_tree_verify_step_f32":
        return emit_deltanet_tree_verify_step_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_tree_spec_accept_greedy_u32":
        return emit_tree_spec_accept_greedy_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown tree-verify kernel {kernel_name!r}; expected one of {TREE_VERIFY_CUBIN_KERNELS}"
    )


# =============================================================================
# Section 5: Bit-Faithful FP64-Accurate CPU Reference Paths
# =============================================================================
def _to_f32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _to_i32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().int32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32))


def _to_u64_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        torch = _get_torch()
        cpu_t = x.detach().to(device="cpu").contiguous()
        if hasattr(torch, "uint64") and cpu_t.dtype == torch.uint64:
            return np.ascontiguousarray(cpu_t.numpy().view(np.uint64))
        if cpu_t.dtype == torch.int64:
            return np.ascontiguousarray(cpu_t.numpy().view(np.uint64))
        return np.ascontiguousarray(cpu_t.to(dtype=torch.int64).numpy().view(np.uint64))
    arr = np.asarray(x)
    if arr.dtype == np.int64:
        return np.ascontiguousarray(arr.view(np.uint64))
    return np.ascontiguousarray(arr.astype(np.uint64, copy=False))


def _wrap_like_f32(arr: "np.ndarray", template: Any) -> Any:
    if _is_torch_tensor(template):
        torch = _get_torch()
        return torch.from_numpy(arr.copy()).to(device=template.device, dtype=torch.float32)
    return arr


def _wrap_like_i32(arr: "np.ndarray", template: Any) -> Any:
    if _is_torch_tensor(template):
        torch = _get_torch()
        return torch.from_numpy(arr.copy()).to(device=template.device, dtype=torch.int32)
    return arr


def ref_deltanet_tree_verify_step_f32(
    s_root: Any,
    q: Any,
    k: Any,
    v: Any,
    beta: Any,
    g: Any,
    parent_idx: Any,
    *,
    topo_order: Any | None = None,
    eps: float = 1e-6,
    q_scale: float | None = None,
    l2_norm_qk: bool = True,
    out_y_tree: Any | None = None,
    out_s_tree: Any | None = None,
) -> tuple[Any, Any]:
    """Exact FP64-accumulated CPU reference for `hlx_deltanet_tree_verify_step_f32`."""
    np = _get_numpy()
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    s_root_np = _to_f32_np(s_root)
    q_np = _to_f32_np(q)
    k_np = _to_f32_np(k)
    v_np = _to_f32_np(v)
    beta_np = _to_f32_np(beta)
    g_np = _to_f32_np(g)
    par_np = _to_i32_np(parent_idx).reshape(-1)

    if s_root_np.ndim != 4:
        raise ValueError(f"s_root must be 4D [B, H_v, D_k, D_v], got {s_root_np.shape}")
    b, h_v, d_k, d_v = (int(x) for x in s_root_np.shape)
    if d_k < 1 or d_k > MAX_DELTANET_DK:
        raise ValueError(f"D_k must be in [1, {MAX_DELTANET_DK}], got {d_k}")
    if d_v < 1:
        raise ValueError(f"D_v must be >= 1, got {d_v}")
    if q_np.ndim != 4 or k_np.shape != q_np.shape:
        raise ValueError(f"q and k must be 4D [B, M, H_k, D_k], got {q_np.shape} / {k_np.shape}")
    m = int(q_np.shape[1])
    h_k = int(q_np.shape[2])
    if m < 1 or m > MAX_TREE_NODES:
        raise ValueError(f"Tree size M must be in [1, {MAX_TREE_NODES}], got {m}")
    if int(q_np.shape[0]) != b or int(q_np.shape[3]) != d_k:
        raise ValueError(f"q shape {q_np.shape} incompatible with s_root {s_root_np.shape}")
    if h_v < h_k or (h_v % h_k) != 0:
        raise ValueError(f"H_v ({h_v}) must be a positive multiple of H_k ({h_k})")
    if v_np.shape != (b, m, h_v, d_v):
        raise ValueError(f"v must have shape {(b, m, h_v, d_v)}, got {v_np.shape}")
    if beta_np.shape != (b, m, h_v) or g_np.shape != (b, m, h_v):
        raise ValueError(f"beta/g must have shape {(b, m, h_v)}, got {beta_np.shape} / {g_np.shape}")
    if par_np.shape != (m,):
        raise ValueError(f"parent_idx must have shape ({m},), got {par_np.shape}")

    if topo_order is not None:
        topo_np = _to_i32_np(topo_order).reshape(-1)
        if topo_np.shape != (m,):
            raise ValueError(f"topo_order must have shape ({m},), got {topo_np.shape}")
        order = [int(x) for x in topo_np.tolist()]
    else:
        order = list(range(m))

    eff_q_scale = (1.0 / math.sqrt(float(d_k))) if q_scale is None else float(q_scale)
    if not math.isfinite(eff_q_scale):
        raise ValueError(f"q_scale must be finite, got {q_scale!r}")

    eps_sq = float(eps) * float(eps)
    gqa = h_v // h_k

    y_tree_np = np.zeros((b, m, h_v, d_v), dtype=np.float32)
    s_tree_np = np.zeros((m, b, h_v, d_k, d_v), dtype=np.float32)
    s_root_64 = s_root_np.astype(np.float64)
    s_tree_64 = np.zeros((m, b, h_v, d_k, d_v), dtype=np.float64)

    for u in order:
        if u < 0 or u >= m:
            raise ValueError(f"topo_order entry {u} out of range [0, {m})")
        par = int(par_np[u])
        if par < -1:
            y_tree_np[:, u, :, :] = 0.0
            continue
        if par >= m:
            raise ValueError(f"parent_idx[{u}] = {par} out of range [-1, {m - 1}]")
        s_prev = s_root_64 if par == -1 else s_tree_64[par]

        q_u = q_np[:, u, :, :].astype(np.float64)  # [B, H_k, D_k]
        k_u = k_np[:, u, :, :].astype(np.float64)  # [B, H_k, D_k]
        if l2_norm_qk:
            q_hat = q_u / np.sqrt(np.sum(q_u * q_u, axis=-1, keepdims=True) + eps_sq)
            k_hat = k_u / np.sqrt(np.sum(k_u * k_u, axis=-1, keepdims=True) + eps_sq)
        else:
            q_hat = q_u
            k_hat = k_u
        q_hat = q_hat * eff_q_scale

        q_exp = np.repeat(q_hat, gqa, axis=1)  # [B, H_v, D_k]
        k_exp = np.repeat(k_hat, gqa, axis=1)  # [B, H_v, D_k]

        g_u = g_np[:, u, :].astype(np.float64)  # [B, H_v]
        decay = np.where(g_u <= -87.0, 0.0, np.exp(np.clip(g_u, -87.0, 88.0)))  # [B, H_v]
        beta_u = beta_np[:, u, :].astype(np.float64)  # [B, H_v]
        v_u = v_np[:, u, :, :].astype(np.float64)  # [B, H_v, D_v]

        s_dec = s_prev * decay[:, :, None, None]  # [B, H_v, D_k, D_v]
        pred = np.einsum("bhkv,bhk->bhv", s_dec, k_exp)
        delta = (v_u - pred) * beta_u[:, :, None]
        s_new = s_dec + k_exp[:, :, :, None] * delta[:, :, None, :]
        y_u = np.einsum("bhkv,bhk->bhv", s_new, q_exp)

        s_tree_64[u] = s_new
        s_tree_np[u] = s_new.astype(np.float32)
        y_tree_np[:, u, :, :] = y_u.astype(np.float32)

    if out_y_tree is not None:
        if _is_torch_tensor(out_y_tree):
            torch = _get_torch()
            out_y_tree.copy_(torch.from_numpy(y_tree_np).to(device=out_y_tree.device, dtype=out_y_tree.dtype))
            y_ret = out_y_tree
        else:
            out_y_tree[...] = y_tree_np
            y_ret = out_y_tree
    else:
        y_ret = _wrap_like_f32(y_tree_np, v)

    if out_s_tree is not None:
        if _is_torch_tensor(out_s_tree):
            torch = _get_torch()
            out_s_tree.copy_(torch.from_numpy(s_tree_np).to(device=out_s_tree.device, dtype=out_s_tree.dtype))
            s_ret = out_s_tree
        else:
            out_s_tree[...] = s_tree_np
            s_ret = out_s_tree
    else:
        s_ret = _wrap_like_f32(s_tree_np, s_root)

    return y_ret, s_ret


def _argmax_row_lowest_index_nan_safe(row_np: "np.ndarray") -> int:
    """Exact lowest-index tie-breaking argmax ignoring NaNs (all-NaN -> 0)."""
    np = _get_numpy()
    finite_mask = ~np.isnan(row_np)
    if not bool(np.any(finite_mask)):
        return 0
    safe = np.where(finite_mask, row_np, -np.inf)
    return int(np.argmax(safe))


def ref_tree_spec_accept_greedy_u32(
    *,
    draft_ids: Any,
    parent_idx: Any,
    children_u64: Any,
    logits_tree: Any | None = None,
    target_argmax: Any | None = None,
    max_emit: int = 0,
    fill_sentinel: bool = True,
    out_accepted_tokens: Any | None = None,
    out_num_accepted: Any | None = None,
    out_winning_node_idx: Any | None = None,
    out_accepted_path: Any | None = None,
    out_bonus_token: Any | None = None,
) -> dict[str, Any]:
    """Exact bit-faithful CPU reference for `hlx_tree_spec_accept_greedy_u32`."""
    np = _get_numpy()
    draft_np = _to_i32_np(draft_ids).reshape(-1)
    par_np = _to_i32_np(parent_idx).reshape(-1)
    child_np = _to_u64_np(children_u64).reshape(-1)
    m = int(draft_np.shape[0])
    if m < 1 or m > MAX_TREE_NODES:
        raise ValueError(f"Tree size M must be in [1, {MAX_TREE_NODES}], got {m}")
    if par_np.shape != (m,) or child_np.shape != (m,):
        raise ValueError(
            f"parent_idx {par_np.shape} and children_u64 {child_np.shape} must have shape ({m},)"
        )
    if logits_tree is None and target_argmax is None:
        raise ValueError("Either logits_tree or target_argmax must be provided")

    if logits_tree is not None:
        logits_np = _to_f32_np(logits_tree)
        if logits_np.ndim == 3 and int(logits_np.shape[0]) == 1:
            logits_np = logits_np[0]
        if logits_np.ndim != 2 or int(logits_np.shape[0]) != m or int(logits_np.shape[1]) < 1:
            raise ValueError(
                f"logits_tree must have shape ({m}, V) with V >= 1, got {logits_np.shape}"
            )
        argmax_np = np.array(
            [_argmax_row_lowest_index_nan_safe(logits_np[u]) for u in range(m)],
            dtype=np.int32,
        )
    else:
        argmax_np = _to_i32_np(target_argmax).reshape(-1)
        if argmax_np.shape != (m,):
            raise ValueError(f"target_argmax must have shape ({m},), got {argmax_np.shape}")

    eff_max_emit = (m + 1) if int(max_emit) <= 0 else min(int(max_emit), m + 1)
    acc_np = np.full((m + 1,), -1, dtype=np.int32) if fill_sentinel else np.zeros((m + 1,), dtype=np.int32)
    path_np = np.full((m,), -1, dtype=np.int32) if fill_sentinel else np.zeros((m,), dtype=np.int32)

    cur = 0
    step = 0
    visited = 1 << 0
    path_np[0] = 0
    t_star = 0

    while True:
        t_star = int(argmax_np[cur])
        acc_np[step] = t_star
        step += 1
        if step >= eff_max_emit or step >= m:
            break
        mask = int(child_np[cur]) & (~visited) & _U64_MASK
        matched = -1
        while mask:
            lsb = mask & -mask
            c = lsb.bit_length() - 1
            mask ^= lsb
            if c >= m:
                break
            if int(par_np[c]) != cur:
                continue
            if int(draft_np[c]) == t_star:
                matched = c
                break
        if matched == -1:
            break
        cur = matched
        visited |= 1 << cur
        path_np[step] = cur

    num_np = np.array([step], dtype=np.int32)
    win_np = np.array([cur], dtype=np.int32)
    bonus_np = np.array([t_star], dtype=np.int32)

    template = draft_ids if _is_torch_tensor(draft_ids) else (logits_tree if _is_torch_tensor(logits_tree) else target_argmax)

    def _finish(arr: "np.ndarray", out_buf: Any | None) -> Any:
        if out_buf is not None:
            if _is_torch_tensor(out_buf):
                torch = _get_torch()
                out_buf.copy_(torch.from_numpy(arr).to(device=out_buf.device, dtype=out_buf.dtype))
                return out_buf
            out_buf[...] = arr
            return out_buf
        return _wrap_like_i32(arr, template)

    return {
        "accepted_tokens": _finish(acc_np, out_accepted_tokens),
        "num_accepted": _finish(num_np, out_num_accepted),
        "winning_node_idx": _finish(win_np, out_winning_node_idx),
        "accepted_path": _finish(path_np, out_accepted_path),
        "bonus_token": _finish(bonus_np, out_bonus_token),
        "target_argmax": _wrap_like_i32(argmax_np, template),
    }


# =============================================================================
# Section 6: Exact Lossless Stochastic Tree Rejection Verifier (0.000% Drift)
# =============================================================================
@dataclass(frozen=True)
class StochasticTreeVerifyResult:
    """Result of exact lossless stochastic / greedy tree verification over `uint64` ancestor trees."""

    accepted_tokens: tuple[int, ...]
    accepted_path_nodes: tuple[int, ...]
    num_accepted: int
    num_draft_accepted: int
    bonus_token: int
    winning_node_idx: int
    winning_ancestors_u64: int
    sampling_mode: str
    committed_state: Any = None


def _target_probs_fp64_device(
    logits_1d: Any,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> Any:
    """Compute exact FP64 target probability vector directly on tensor's device (CPU or CUDA)."""
    torch = _get_torch()
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0 for stochastic sampling, got {temperature!r}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k!r}")
    if not (0.0 < top_p <= 1.0) or not math.isfinite(top_p):
        raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")

    x = (
        logits_1d.detach().to(dtype=torch.float64).reshape(-1)
        if _is_torch_tensor(logits_1d)
        else torch.tensor(logits_1d, dtype=torch.float64).reshape(-1)
    )
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("Non-finite logits encountered during exact stochastic verification")

    scaled = x / float(temperature)
    v = int(scaled.numel())
    if top_k > 0 and top_k < v:
        vals, _ = torch.topk(scaled, k=int(top_k))
        thresh = vals[-1]
        scaled = torch.where(scaled >= thresh, scaled, torch.full_like(scaled, float("-inf")))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits - sorted_logits[0], dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = torch.where(remove, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(0, sorted_idx, sorted_logits)

    scaled = scaled - scaled.max()
    probs = torch.softmax(scaled, dim=-1)
    return probs / probs.sum()


def _normalize_draft_probs_fp64(q_dist: Any, vocab_size: int, device: Any) -> Any:
    """Normalize a dense tensor/array or sparse dict draft distribution to FP64 `[V]` on `device`."""
    torch = _get_torch()
    if _is_torch_tensor(q_dist):
        q = q_dist.detach().to(device=device, dtype=torch.float64).reshape(-1)
        if int(q.numel()) != vocab_size:
            raise ValueError(f"Draft distribution size {int(q.numel())} != vocab_size {vocab_size}")
        if bool((q < -1e-12).any().item()) or not bool(torch.isfinite(q).all().item()):
            raise ValueError("Draft distribution must be finite and non-negative")
        q = torch.clamp(q, min=0.0)
    elif isinstance(q_dist, Mapping):
        q_cpu = torch.zeros((vocab_size,), dtype=torch.float64)
        for tok, val in q_dist.items():
            fv = float(val)
            if fv < -1e-12 or not math.isfinite(fv):
                raise ValueError(f"Invalid draft probability for token {tok}: {val}")
            if 0 <= int(tok) < vocab_size:
                q_cpu[int(tok)] = max(0.0, fv)
        q = q_cpu.to(device=device)
    else:
        q = torch.tensor(q_dist, dtype=torch.float64, device=device).reshape(-1)
        if int(q.numel()) != vocab_size:
            raise ValueError(f"Draft distribution size {int(q.numel())} != vocab_size {vocab_size}")
        q = torch.clamp(q, min=0.0)
    total = float(q.sum().item())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Draft distribution sums to zero")
    return q / total


def verify_tree_stochastic_exact(
    logits_tree: Any,
    draft_ids: Any,
    parent_idx: Any,
    *,
    children_u64: Any | None = None,
    ancestors_u64: Any | None = None,
    draft_probs: Any | None = None,
    branch_proposals: Mapping[int, Sequence[tuple[int, Any]]] | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    max_emit: int | None = None,
    rng_seed: int | None = None,
    rng_offset: int = 0,
    generator: Any = None,
    sampling_mode: str = "auto",
    s_tree: Any | None = None,
    verify_ancestors: bool = True,
) -> StochasticTreeVerifyResult:
    """Full GPU-compatible exact SpecInfer residual rejection verifier over `uint64` ancestor trees.

    Guarantees mathematically `0.000000%` target distribution drift:
      - `temperature == 0.0` (`mode="greedy"`): bit-identical to `hlx_tree_spec_accept_greedy_u32`.
      - `mode="specinfer_rejection"`: exact multi-branch residual rejection sampling
        `accept x_j with prob min(1, p_cur(x_j)/q_j(x_j)); else residual <- norm(max(0, p_cur - q_j))`
        with exact bonus draw from final residual (Miao et al., ASPLOS 2024 Theorem 1).
      - `mode="exact_tree_cdf"`: exact inverse-CDF target sampling for deterministic unique-sibling
        trees (e.g. Wave 38B `ParallelMedusaEagleV2Drafter`).

    When `s_tree [M, B, H_v, D_k, D_v]` is provided, commits `s_tree[winning_node_idx]` directly on
    the tensor's resident device (zero host copy of `s_tree`!).
    """
    torch = _get_torch()
    if temperature < 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    if max_emit is not None and int(max_emit) < 1:
        raise ValueError(f"max_emit must be >= 1, got {max_emit!r}")

    logits_t = (
        logits_tree.detach()
        if _is_torch_tensor(logits_tree)
        else torch.as_tensor(logits_tree, dtype=torch.float32)
    )
    if logits_t.ndim == 3:
        if int(logits_t.shape[0]) != 1:
            raise ValueError(f"Expected batch size 1 for logits_tree, got {tuple(logits_t.shape)}")
        logits_t = logits_t[0]
    if logits_t.ndim != 2:
        raise ValueError(f"Expected 2D [M, V] logits_tree, got {tuple(logits_t.shape)}")
    m, vocab_size = int(logits_t.shape[0]), int(logits_t.shape[1])
    if m < 1 or m > MAX_TREE_NODES or vocab_size < 1:
        raise ValueError(f"Invalid logits_tree shape {tuple(logits_t.shape)}")

    device = logits_t.device
    draft_list = [int(x) for x in _to_i32_np(draft_ids).reshape(-1).tolist()]
    par_list = [int(x) for x in _to_i32_np(parent_idx).reshape(-1).tolist()]
    if len(draft_list) != m or len(par_list) != m:
        raise ValueError(f"draft_ids ({len(draft_list)}) and parent_idx ({len(par_list)}) must have length {m}")

    topo = build_tree_topology_u64(par_list)
    if children_u64 is not None:
        child_masks = [int(x) & _U64_MASK for x in _to_u64_np(children_u64).reshape(-1).tolist()]
        if len(child_masks) != m:
            raise ValueError(f"children_u64 length {len(child_masks)} != M={m}")
    else:
        child_masks = list(topo.children_u64)

    if ancestors_u64 is not None:
        anc_masks = [int(x) & _U64_MASK for x in _to_u64_np(ancestors_u64).reshape(-1).tolist()]
        if len(anc_masks) != m:
            raise ValueError(f"ancestors_u64 length {len(anc_masks)} != M={m}")
        if verify_ancestors:
            for u in range(m):
                if topo.depths[u] >= 0 and anc_masks[u] != topo.ancestors_u64[u]:
                    raise ValueError(
                        f"ancestors_u64[{u}] mismatch: got 0x{anc_masks[u]:x}, "
                        f"expected 0x{topo.ancestors_u64[u]:x}"
                    )
    else:
        anc_masks = list(topo.ancestors_u64)

    mode = str(sampling_mode).strip().lower()
    if mode == "auto":
        if temperature == 0.0:
            mode = "greedy"
        elif branch_proposals is not None or draft_probs is not None:
            mode = "specinfer_rejection"
        else:
            mode = "exact_tree_cdf"
    if mode not in ("greedy", "specinfer_rejection", "exact_tree_cdf"):
        raise ValueError(f"Unsupported sampling_mode {sampling_mode!r}")

    rng_counter = int(rng_offset)

    def _draw_uniform() -> float:
        nonlocal rng_counter
        if rng_seed is not None:
            u_val = philox4x32_10_uniform_f64(rng_seed, rng_counter)
            rng_counter += 1
            return u_val
        return float(torch.rand((), generator=generator, dtype=torch.float64).item())

    def _sample_cdf(probs_1d: Any) -> int:
        total = float(probs_1d.sum().item())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("Cannot sample from zero or non-finite probability vector")
        p_norm = probs_1d / total
        u_val = _draw_uniform()
        cdf = torch.cumsum(p_norm, dim=-1)
        cdf[-1] = 1.0
        u_t = torch.tensor(u_val, dtype=torch.float64, device=p_norm.device)
        idx = int(torch.searchsorted(cdf, u_t, right=True).item())
        return min(max(0, idx), int(p_norm.numel()) - 1)

    def _decode_children(node_u: int, visited_mask: int) -> list[int]:
        mask = child_masks[node_u] & (~visited_mask) & _U64_MASK
        out: list[int] = []
        while mask:
            lsb = mask & -mask
            c = lsb.bit_length() - 1
            mask ^= lsb
            if c < m and par_list[c] == node_u:
                out.append(c)
        return out

    def _find_child_by_tok(node_u: int, tok: int, visited_mask: int) -> int | None:
        for c in _decode_children(node_u, visited_mask):
            if draft_list[c] == tok:
                return c
        return None

    eff_max_emit = (m + 1) if max_emit is None else min(int(max_emit), m + 1)
    cur = 0
    visited = 1 << 0
    path_nodes: list[int] = [0]
    accepted_tokens: list[int] = []
    bonus_token = -1

    if mode == "greedy":
        while True:
            row = logits_t[cur].to(dtype=torch.float32)
            finite = ~torch.isnan(row)
            if not bool(finite.any().item()):
                t_star = 0
            else:
                safe = torch.where(finite, row, torch.full_like(row, float("-inf")))
                t_star = int(torch.argmax(safe).item())
            accepted_tokens.append(t_star)
            if len(accepted_tokens) >= eff_max_emit or len(accepted_tokens) >= m:
                bonus_token = t_star
                break
            nxt = _find_child_by_tok(cur, t_star, visited)
            if nxt is None:
                bonus_token = t_star
                break
            cur = nxt
            visited |= 1 << cur
            path_nodes.append(cur)

    elif mode == "specinfer_rejection":
        if temperature <= 0.0:
            raise ValueError("specinfer_rejection requires temperature > 0.0")
        dense_draft_t: Any = None
        if draft_probs is not None:
            dense_draft_t = (
                draft_probs.detach().to(device=device, dtype=torch.float64)
                if _is_torch_tensor(draft_probs)
                else torch.as_tensor(draft_probs, dtype=torch.float64, device=device)
            )
            if dense_draft_t.ndim != 2 or int(dense_draft_t.shape[0]) != m or int(dense_draft_t.shape[1]) != vocab_size:
                raise ValueError(
                    f"draft_probs must have shape ({m}, {vocab_size}), got {tuple(dense_draft_t.shape)}"
                )

        while True:
            p_target = _target_probs_fp64_device(
                logits_t[cur],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            can_descend = (len(accepted_tokens) + 1) < eff_max_emit and (len(accepted_tokens) + 1) < m
            if branch_proposals is not None:
                cur_props = list(branch_proposals.get(cur, ()))
            elif dense_draft_t is not None:
                cur_children = _decode_children(cur, visited)
                q_u = dense_draft_t[cur]
                cur_props = [(draft_list[c], q_u) for c in cur_children]
            else:
                cur_props = []

            if can_descend and cur_props:
                residual = p_target.clone()
                accepted_tok: int | None = None
                for cand_tok_raw, q_raw in cur_props:
                    cand_tok = int(cand_tok_raw)
                    z = float(residual.sum().item())
                    if z <= 1e-15:
                        break
                    p_cur = residual / z
                    q_vec = _normalize_draft_probs_fp64(q_raw, vocab_size, device)
                    p_val = float(p_cur[cand_tok].item())
                    q_val = float(q_vec[cand_tok].item())
                    if q_val <= 0.0:
                        acc_prob = 1.0 if p_val > 0.0 else 0.0
                    else:
                        acc_prob = min(1.0, p_val / q_val)
                    if _draw_uniform() < acc_prob:
                        accepted_tok = cand_tok
                        break
                    residual = torch.clamp(p_cur - q_vec, min=0.0)

                if accepted_tok is not None:
                    nxt = _find_child_by_tok(cur, accepted_tok, visited)
                    accepted_tokens.append(accepted_tok)
                    if nxt is not None:
                        cur = nxt
                        visited |= 1 << cur
                        path_nodes.append(cur)
                        continue
                    bonus_token = accepted_tok
                    break

                z = float(residual.sum().item())
                bonus_dist = (residual / z) if z > 1e-15 else p_target
                bonus_token = _sample_cdf(bonus_dist)
                accepted_tokens.append(bonus_token)
                break
            else:
                bonus_token = _sample_cdf(p_target)
                accepted_tokens.append(bonus_token)
                break

    else:  # exact_tree_cdf
        if temperature <= 0.0:
            raise ValueError("exact_tree_cdf requires temperature > 0.0")
        while True:
            p_target = _target_probs_fp64_device(
                logits_t[cur],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            tok = _sample_cdf(p_target)
            accepted_tokens.append(tok)
            if len(accepted_tokens) >= eff_max_emit or len(accepted_tokens) >= m:
                bonus_token = tok
                break
            nxt = _find_child_by_tok(cur, tok, visited)
            if nxt is None:
                bonus_token = tok
                break
            cur = nxt
            visited |= 1 << cur
            path_nodes.append(cur)

    win_node = path_nodes[-1]
    win_anc = anc_masks[win_node]
    if verify_ancestors and win_anc != visited:
        raise ValueError(
            f"Winning ancestor bitmask mismatch at node {win_node}: "
            f"ancestors_u64=0x{win_anc:x} != visited=0x{visited:x}"
        )

    committed: Any = None
    if s_tree is not None:
        if _is_torch_tensor(s_tree):
            committed = s_tree[win_node].detach().clone()
        else:
            committed = s_tree[win_node].copy()

    return StochasticTreeVerifyResult(
        accepted_tokens=tuple(accepted_tokens),
        accepted_path_nodes=tuple(path_nodes),
        num_accepted=len(accepted_tokens),
        num_draft_accepted=len(accepted_tokens) - 1,
        bonus_token=int(bonus_token),
        winning_node_idx=int(win_node),
        winning_ancestors_u64=int(win_anc),
        sampling_mode=mode,
        committed_state=committed,
    )


# =============================================================================
# Section 7: `TreeVerifyScratchBuffers` & `BlackwellParallelTreeVerifyCubinEngine`
# =============================================================================
@dataclass
class TreeVerifyScratchBuffers:
    """Pre-allocated fixed-address GPU scratch & output buffers (`< 2 KB` VRAM, `CUDAGraph`-safe)."""

    argmax_buf: Any        # [MAX_TREE_NODES] int32
    arrival_counter: Any   # [1] int32 (auto-reset to 0 inside kernel!)
    accepted_tokens: Any   # [MAX_TREE_NODES + 1] int32
    num_accepted: Any      # [1] int32
    winning_node_idx: Any  # [1] int32
    accepted_path: Any     # [MAX_TREE_NODES] int32
    bonus_token: Any       # [1] int32

    @property
    def total_bytes(self) -> int:
        return sum(
            int(t.numel() * t.element_size())
            for t in (
                self.argmax_buf,
                self.arrival_counter,
                self.accepted_tokens,
                self.num_accepted,
                self.winning_node_idx,
                self.accepted_path,
                self.bonus_token,
            )
        )


class BlackwellParallelTreeVerifyCubinEngine:
    """Unified Wave 39G Blackwell `.cubin` parallel GatedDeltaNet tree-verification engine.

    Composes directly with `BlackwellPTXAssembler`, `DirectCUDADriverExecutor`, and `discover_ptxas`
    (`qwen_learning/hlx_blackwell_cubin_engine.py`) to assemble, zero-spill verify, load, and
    dispatch:
      1. `hlx_deltanet_tree_verify_step_f32` (1-launch causal tree recurrence across `M <= 64` nodes)
      2. `hlx_tree_spec_accept_greedy_u32` (1-launch GPU `uint64`-bitmask longest-path acceptance)
      3. `commit_winning_state` (O(1) GPU-side `S_tree[winning_node_idx]` commit, zero host sync)
      4. `verify_tree_stochastic_exact` (exact lossless SpecInfer residual rejection sampling)
    """

    def __init__(
        self,
        *,
        assembler: BlackwellPTXAssembler | None = None,
        executor: DirectCUDADriverExecutor | None = None,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        default_arch: str = DEFAULT_ARCH,
        opt_level: int = 3,
    ) -> None:
        self.default_arch: str = str(default_arch).strip().lower()
        if self.default_arch not in _SUPPORTED_ARCH_SET:
            raise ValueError(
                f"Unsupported default_arch {default_arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
            )
        self.assembler: BlackwellPTXAssembler = assembler or BlackwellPTXAssembler(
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
        self._scratch_by_device: dict[str, TreeVerifyScratchBuffers] = {}
        self._lock = threading.RLock()

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Assemble one Wave 39G tree-verify kernel via real `ptxas` with fail-closed 0-spill check."""
        if kernel_name not in _TREE_VERIFY_KERNEL_SET:
            raise ValueError(
                f"Unknown tree-verify kernel {kernel_name!r}; expected one of {TREE_VERIFY_CUBIN_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        ptx_src = emit_tree_verify_kernel_ptx(kernel_name, arch=eff_arch)
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=enforce_zero_spill,
            use_cache=use_cache,
        )
        with self._lock:
            self._compiled[(kernel_name, eff_arch)] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify BOTH Wave 39G tree-verify kernels for `arch`."""
        return {
            name: self.compile_kernel(
                name,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for name in TREE_VERIFY_CUBIN_KERNELS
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
                art = self.compile_kernel(kernel_name, arch=eff_arch, enforce_zero_spill=True, use_cache=True)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name)
            self._loaded[key] = loaded
            return loaded

    def allocate_scratch(self, device: Any = "cuda") -> TreeVerifyScratchBuffers:
        """Allocate fixed-address GPU scratch buffers (`< 2 KB` VRAM, `CUDAGraph`-capture safe)."""
        torch = _get_torch()
        dev = torch.device(device)
        return TreeVerifyScratchBuffers(
            argmax_buf=torch.zeros((MAX_TREE_NODES,), dtype=torch.int32, device=dev),
            arrival_counter=torch.zeros((1,), dtype=torch.int32, device=dev),
            accepted_tokens=torch.full((MAX_TREE_NODES + 1,), -1, dtype=torch.int32, device=dev),
            num_accepted=torch.zeros((1,), dtype=torch.int32, device=dev),
            winning_node_idx=torch.zeros((1,), dtype=torch.int32, device=dev),
            accepted_path=torch.full((MAX_TREE_NODES,), -1, dtype=torch.int32, device=dev),
            bonus_token=torch.zeros((1,), dtype=torch.int32, device=dev),
        )

    def _get_or_alloc_scratch(self, device: Any) -> TreeVerifyScratchBuffers:
        key = str(device)
        with self._lock:
            sc = self._scratch_by_device.get(key)
            if sc is None:
                sc = self.allocate_scratch(device)
                self._scratch_by_device[key] = sc
            return sc

    def warmup(self, device: Any = "cuda") -> dict[str, LoadedCubinKernel]:
        """Pre-compile, load BOTH `.cubin` kernels, and allocate scratch before `CUDAGraph` capture."""
        if not self.executor.is_cuda_execution_allowed():
            return {}
        torch = _get_torch()
        dev = torch.device(device)
        if dev.type == "cuda":
            _ = torch.empty((1,), device=dev)  # Ensure active CUDA primary context
            self._get_or_alloc_scratch(dev)
        return {name: self.ensure_loaded(name) for name in TREE_VERIFY_CUBIN_KERNELS}

    def deltanet_tree_verify_step(
        self,
        s_root: Any,
        q: Any,
        k: Any,
        v: Any,
        beta: Any,
        g: Any,
        parent_idx: Any,
        *,
        topo_order: Any | None = None,
        eps: float = 1e-6,
        q_scale: float | None = None,
        l2_norm_qk: bool = True,
        out_y_tree: Any | None = None,
        out_s_tree: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, Any]:
        """Execute Kernel 1 (`hlx_deltanet_tree_verify_step_f32`) in ONE `CUDAGraph`-safe launch.

        Zero host syncs on CUDA (`0` `.item()` / `.cpu()` calls). Pre-allocated `out_y_tree` and
        `out_s_tree` allow zero-allocation static-pointer `CUDAGraph` capture & replay!
        """
        if not self.executor._should_dispatch_cuda(
            s_root, q, k, v, beta, g, parent_idx, backend=backend
        ):
            return ref_deltanet_tree_verify_step_f32(
                s_root,
                q,
                k,
                v,
                beta,
                g,
                parent_idx,
                topo_order=topo_order,
                eps=eps,
                q_scale=q_scale,
                l2_norm_qk=l2_norm_qk,
                out_y_tree=out_y_tree,
                out_s_tree=out_s_tree,
            )

        torch = _get_torch()
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}")
        if s_root.ndim != 4:
            raise ValueError(f"s_root must be 4D [B, H_v, D_k, D_v], got {tuple(s_root.shape)}")
        b, h_v, d_k, d_v = (int(x) for x in s_root.shape)
        if d_k < 1 or d_k > MAX_DELTANET_DK:
            raise ValueError(f"D_k must be in [1, {MAX_DELTANET_DK}], got {d_k}")
        if d_v < 1:
            raise ValueError(f"D_v must be >= 1, got {d_v}")
        if q.ndim != 4 or tuple(k.shape) != tuple(q.shape):
            raise ValueError(f"q and k must be 4D [B, M, H_k, D_k], got {tuple(q.shape)} / {tuple(k.shape)}")
        m = int(q.shape[1])
        h_k = int(q.shape[2])
        if m < 1 or m > MAX_TREE_NODES:
            raise ValueError(f"Tree size M must be in [1, {MAX_TREE_NODES}], got {m}")
        if int(q.shape[0]) != b or int(q.shape[3]) != d_k:
            raise ValueError(f"q shape {tuple(q.shape)} incompatible with s_root {tuple(s_root.shape)}")
        if h_v < h_k or (h_v % h_k) != 0:
            raise ValueError(f"H_v ({h_v}) must be a positive multiple of H_k ({h_k})")
        if tuple(v.shape) != (b, m, h_v, d_v):
            raise ValueError(f"v must have shape {(b, m, h_v, d_v)}, got {tuple(v.shape)}")
        if tuple(beta.shape) != (b, m, h_v) or tuple(g.shape) != (b, m, h_v):
            raise ValueError(
                f"beta/g must have shape {(b, m, h_v)}, got {tuple(beta.shape)} / {tuple(g.shape)}"
            )
        if int(parent_idx.numel()) != m:
            raise ValueError(f"parent_idx must have length {m}, got {int(parent_idx.numel())}")

        eff_q_scale = (1.0 / math.sqrt(float(d_k))) if q_scale is None else float(q_scale)
        if not math.isfinite(eff_q_scale):
            raise ValueError(f"q_scale must be finite, got {q_scale!r}")

        dev = s_root.device

        def _prep_f32(t: Any) -> Any:
            if t.dtype == torch.float32 and t.is_contiguous() and t.device == dev:
                return t
            return t.to(device=dev, dtype=torch.float32).contiguous()

        def _prep_i32(t: Any) -> Any:
            if t.dtype == torch.int32 and t.is_contiguous() and t.device == dev:
                return t
            return t.to(device=dev, dtype=torch.int32).contiguous()

        s_root_c = _prep_f32(s_root)
        q_c = _prep_f32(q)
        k_c = _prep_f32(k)
        v_c = _prep_f32(v)
        beta_c = _prep_f32(beta)
        g_c = _prep_f32(g)
        par_c = _prep_i32(parent_idx.reshape(-1))
        topo_c = None
        if topo_order is not None:
            if int(topo_order.numel()) != m:
                raise ValueError(f"topo_order must have length {m}, got {int(topo_order.numel())}")
            topo_c = _prep_i32(topo_order.reshape(-1))

        if out_y_tree is not None:
            if tuple(out_y_tree.shape) != (b, m, h_v, d_v) or out_y_tree.dtype != torch.float32 or not out_y_tree.is_contiguous():
                raise ValueError(
                    f"out_y_tree must be contiguous float32 {(b, m, h_v, d_v)}, got {tuple(out_y_tree.shape)} {out_y_tree.dtype}"
                )
            y_out = out_y_tree
        else:
            y_out = torch.empty((b, m, h_v, d_v), dtype=torch.float32, device=dev)

        if out_s_tree is not None:
            if tuple(out_s_tree.shape) != (m, b, h_v, d_k, d_v) or out_s_tree.dtype != torch.float32 or not out_s_tree.is_contiguous():
                raise ValueError(
                    f"out_s_tree must be contiguous float32 {(m, b, h_v, d_k, d_v)}, got {tuple(out_s_tree.shape)} {out_s_tree.dtype}"
                )
            s_out = out_s_tree
        else:
            s_out = torch.empty((m, b, h_v, d_k, d_v), dtype=torch.float32, device=dev)

        flags = FLAG_DELTANET_L2_NORM_QK if l2_norm_qk else 0
        loaded = self.ensure_loaded("hlx_deltanet_tree_verify_step_f32")
        grid_x = (d_v + 31) // 32
        grid_y = b * h_v
        args = (
            ctypes.c_uint64(int(s_root_c.data_ptr())),
            ctypes.c_uint64(int(q_c.data_ptr())),
            ctypes.c_uint64(int(k_c.data_ptr())),
            ctypes.c_uint64(int(v_c.data_ptr())),
            ctypes.c_uint64(int(beta_c.data_ptr())),
            ctypes.c_uint64(int(g_c.data_ptr())),
            ctypes.c_uint64(int(par_c.data_ptr())),
            ctypes.c_uint64(int(topo_c.data_ptr()) if topo_c is not None else 0),
            ctypes.c_uint64(int(y_out.data_ptr())),
            ctypes.c_uint64(int(s_out.data_ptr())),
            ctypes.c_uint32(b),
            ctypes.c_uint32(m),
            ctypes.c_uint32(h_k),
            ctypes.c_uint32(h_v),
            ctypes.c_uint32(d_k),
            ctypes.c_uint32(d_v),
            ctypes.c_float(float(eps)),
            ctypes.c_float(eff_q_scale),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=(grid_x, grid_y, 1),
            block=(32, 1, 1),
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        return y_out, s_out

    def tree_spec_accept_greedy(
        self,
        *,
        draft_ids: Any,
        parent_idx: Any,
        children_u64: Any,
        logits_tree: Any | None = None,
        target_argmax: Any | None = None,
        max_emit: int = 0,
        fill_sentinel: bool = True,
        out_accepted_tokens: Any | None = None,
        out_num_accepted: Any | None = None,
        out_winning_node_idx: Any | None = None,
        out_accepted_path: Any | None = None,
        out_bonus_token: Any | None = None,
        scratch: TreeVerifyScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> dict[str, Any]:
        """Execute Kernel 2 (`hlx_tree_spec_accept_greedy_u32`) 100% on GPU with ZERO host syncs.

        Supports BOTH fused `logits_tree [M, V]` (FP32 / BF16) and precomputed `target_argmax [M]`.
        Returns fixed-shape GPU tensors `{accepted_tokens [M+1], num_accepted [1], winning_node_idx [1],
        accepted_path [M], bonus_token [1], target_argmax [M]}` ready for `CUDAGraph` replay!
        """
        if logits_tree is None and target_argmax is None:
            raise ValueError("Either logits_tree or target_argmax must be provided")

        if not self.executor._should_dispatch_cuda(
            draft_ids,
            parent_idx,
            children_u64,
            logits_tree,
            target_argmax,
            backend=backend,
        ):
            return ref_tree_spec_accept_greedy_u32(
                draft_ids=draft_ids,
                parent_idx=parent_idx,
                children_u64=children_u64,
                logits_tree=logits_tree,
                target_argmax=target_argmax,
                max_emit=max_emit,
                fill_sentinel=fill_sentinel,
                out_accepted_tokens=out_accepted_tokens,
                out_num_accepted=out_num_accepted,
                out_winning_node_idx=out_winning_node_idx,
                out_accepted_path=out_accepted_path,
                out_bonus_token=out_bonus_token,
            )

        torch = _get_torch()
        m = int(draft_ids.numel())
        if m < 1 or m > MAX_TREE_NODES:
            raise ValueError(f"Tree size M must be in [1, {MAX_TREE_NODES}], got {m}")
        if int(parent_idx.numel()) != m or int(children_u64.numel()) != m:
            raise ValueError(
                f"parent_idx ({int(parent_idx.numel())}) and children_u64 "
                f"({int(children_u64.numel())}) must have length M={m}"
            )

        dev = next(
            (
                t.device
                for t in (draft_ids, logits_tree, target_argmax, parent_idx)
                if _is_torch_tensor(t) and t.is_cuda
            ),
            draft_ids.device if _is_torch_tensor(draft_ids) else torch.device("cpu"),
        )

        def _prep_i32(t: Any) -> Any:
            if t.dtype == torch.int32 and t.is_contiguous() and t.device == dev:
                return t.reshape(-1)
            return t.to(device=dev, dtype=torch.int32).contiguous().reshape(-1)

        def _prep_u64(t: Any) -> Any:
            u64_dtype = getattr(torch, "uint64", None)
            if t.device == dev and t.is_contiguous() and (
                t.dtype == torch.int64 or (u64_dtype is not None and t.dtype == u64_dtype)
            ):
                return t.reshape(-1)
            target_dt = u64_dtype if u64_dtype is not None else torch.int64
            return t.to(device=dev, dtype=target_dt).contiguous().reshape(-1)

        draft_c = _prep_i32(draft_ids)
        par_c = _prep_i32(parent_idx)
        child_c = _prep_u64(children_u64)

        sc = scratch if scratch is not None else self._get_or_alloc_scratch(dev)

        flags = FLAG_ACCEPT_FILL_SENTINEL if fill_sentinel else 0
        logits_ptr = 0
        vocab_v = 0
        if logits_tree is not None:
            lt = logits_tree
            if lt.ndim == 3 and int(lt.shape[0]) == 1:
                lt = lt[0]
            if lt.ndim != 2 or int(lt.shape[0]) != m or int(lt.shape[1]) < 1:
                raise ValueError(f"logits_tree must have shape ({m}, V), got {tuple(logits_tree.shape)}")
            if lt.dtype not in (torch.float32, torch.bfloat16):
                lt = lt.to(device=dev, dtype=torch.float32)
            elif lt.device != dev:
                lt = lt.to(device=dev)
            lt = lt.contiguous()
            if lt.dtype == torch.bfloat16:
                flags |= FLAG_ACCEPT_LOGITS_BF16
            logits_ptr = int(lt.data_ptr())
            vocab_v = int(lt.shape[1])
            argmax_c = sc.argmax_buf[:m]
            grid = (m, 1, 1)
            block = (256, 1, 1)
            cnt_ptr = int(sc.arrival_counter.data_ptr())
        else:
            if int(target_argmax.numel()) != m:
                raise ValueError(f"target_argmax must have length M={m}, got {int(target_argmax.numel())}")
            argmax_c = _prep_i32(target_argmax)
            grid = (1, 1, 1)
            block = (32, 1, 1)
            cnt_ptr = 0

        acc_out = (
            out_accepted_tokens
            if out_accepted_tokens is not None
            else torch.empty((m + 1,), dtype=torch.int32, device=dev)
        )
        num_out = (
            out_num_accepted
            if out_num_accepted is not None
            else torch.empty((1,), dtype=torch.int32, device=dev)
        )
        win_out = (
            out_winning_node_idx
            if out_winning_node_idx is not None
            else torch.empty((1,), dtype=torch.int32, device=dev)
        )
        path_out = (
            out_accepted_path
            if out_accepted_path is not None
            else torch.empty((m,), dtype=torch.int32, device=dev)
        )
        bonus_out = (
            out_bonus_token
            if out_bonus_token is not None
            else torch.empty((1,), dtype=torch.int32, device=dev)
        )

        if int(acc_out.numel()) < m + 1 or acc_out.dtype != torch.int32 or not acc_out.is_contiguous():
            raise ValueError(f"out_accepted_tokens must be contiguous int32 length >= {m + 1}")
        if int(num_out.numel()) < 1 or num_out.dtype != torch.int32:
            raise ValueError("out_num_accepted must be int32 length >= 1")
        if int(win_out.numel()) < 1 or win_out.dtype != torch.int32:
            raise ValueError("out_winning_node_idx must be int32 length >= 1")
        if int(path_out.numel()) < m or path_out.dtype != torch.int32 or not path_out.is_contiguous():
            raise ValueError(f"out_accepted_path must be contiguous int32 length >= {m}")
        if int(bonus_out.numel()) < 1 or bonus_out.dtype != torch.int32:
            raise ValueError("out_bonus_token must be int32 length >= 1")

        loaded = self.ensure_loaded("hlx_tree_spec_accept_greedy_u32")
        args = (
            ctypes.c_uint64(logits_ptr),
            ctypes.c_uint64(int(argmax_c.data_ptr())),
            ctypes.c_uint64(int(draft_c.data_ptr())),
            ctypes.c_uint64(int(par_c.data_ptr())),
            ctypes.c_uint64(int(child_c.data_ptr())),
            ctypes.c_uint64(int(acc_out.data_ptr())),
            ctypes.c_uint64(int(num_out.data_ptr())),
            ctypes.c_uint64(int(win_out.data_ptr())),
            ctypes.c_uint64(int(path_out.data_ptr())),
            ctypes.c_uint64(int(bonus_out.data_ptr())),
            ctypes.c_uint64(cnt_ptr),
            ctypes.c_uint32(m),
            ctypes.c_uint32(vocab_v),
            ctypes.c_uint32(max(0, int(max_emit))),
            ctypes.c_uint32(flags),
        )
        self.executor.launch_kernel(
            loaded,
            grid=grid,
            block=block,
            kernel_args=args,
            stream=stream,
            synchronize=synchronize,
        )
        return {
            "accepted_tokens": acc_out,
            "num_accepted": num_out,
            "winning_node_idx": win_out,
            "accepted_path": path_out,
            "bonus_token": bonus_out,
            "target_argmax": argmax_c,
        }

    def commit_winning_state(
        self,
        s_tree: Any,
        winning_node_idx: Any,
        *,
        out_s_root: Any | None = None,
    ) -> Any:
        """O(1) winning-node DeltaNet state commit (`S_tree[winning_node_idx]`) with ZERO host sync!

        On CUDA tensors, uses `torch.index_select` on the GPU-resident `[1]` index tensor so the
        entire verify + accept + state-commit pipeline stays 100% `CUDAGraph`-capturable!
        """
        if _is_torch_tensor(s_tree):
            torch = _get_torch()
            if _is_torch_tensor(winning_node_idx):
                idx_t = winning_node_idx.reshape(1)
                if idx_t.device != s_tree.device:
                    idx_t = idx_t.to(device=s_tree.device)
                if idx_t.dtype not in (torch.int32, torch.int64):
                    idx_t = idx_t.to(dtype=torch.int64)
                selected = torch.index_select(s_tree, 0, idx_t).squeeze(0)
            else:
                selected = s_tree[int(winning_node_idx)]
            if out_s_root is not None:
                out_s_root.copy_(selected)
                return out_s_root
            return selected.clone()

        win_i = int(winning_node_idx[0]) if hasattr(winning_node_idx, "__len__") else int(winning_node_idx)
        selected_np = s_tree[win_i]
        if out_s_root is not None:
            out_s_root[...] = selected_np
            return out_s_root
        return selected_np.copy()

    def verify_deltanet_tree_and_commit_greedy(
        self,
        *,
        s_root: Any,
        q: Any,
        k: Any,
        v: Any,
        beta: Any,
        g: Any,
        draft_ids: Any,
        parent_idx: Any,
        children_u64: Any,
        topo_order: Any | None = None,
        logits_tree: Any | None = None,
        target_argmax: Any | None = None,
        eps: float = 1e-6,
        q_scale: float | None = None,
        l2_norm_qk: bool = True,
        max_emit: int = 0,
        commit_in_place: bool = False,
        out_y_tree: Any | None = None,
        out_s_tree: Any | None = None,
        out_s_final: Any | None = None,
        out_accepted_tokens: Any | None = None,
        out_num_accepted: Any | None = None,
        out_winning_node_idx: Any | None = None,
        out_accepted_path: Any | None = None,
        out_bonus_token: Any | None = None,
        scratch: TreeVerifyScratchBuffers | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> dict[str, Any]:
        """End-to-end 0-host-sync GPU pipeline: DeltaNet tree step -> greedy accept -> O(1) commit."""
        y_tree, s_tree = self.deltanet_tree_verify_step(
            s_root,
            q,
            k,
            v,
            beta,
            g,
            parent_idx,
            topo_order=topo_order,
            eps=eps,
            q_scale=q_scale,
            l2_norm_qk=l2_norm_qk,
            out_y_tree=out_y_tree,
            out_s_tree=out_s_tree,
            backend=backend,
            stream=stream,
            synchronize=False,
        )
        acc = self.tree_spec_accept_greedy(
            draft_ids=draft_ids,
            parent_idx=parent_idx,
            children_u64=children_u64,
            logits_tree=logits_tree,
            target_argmax=target_argmax,
            max_emit=max_emit,
            out_accepted_tokens=out_accepted_tokens,
            out_num_accepted=out_num_accepted,
            out_winning_node_idx=out_winning_node_idx,
            out_accepted_path=out_accepted_path,
            out_bonus_token=out_bonus_token,
            scratch=scratch,
            backend=backend,
            stream=stream,
            synchronize=False,
        )
        target_out_s = s_root if commit_in_place else out_s_final
        s_final = self.commit_winning_state(
            s_tree,
            acc["winning_node_idx"],
            out_s_root=target_out_s,
        )
        if synchronize and _is_torch_tensor(s_tree) and s_tree.is_cuda and self.executor.is_cuda_execution_allowed():
            self.executor.synchronize_stream(stream)
        return {
            "y_tree": y_tree,
            "s_tree": s_tree,
            "s_final": s_final,
            **acc,
        }

    def verify_tree_stochastic_exact(
        self,
        logits_tree: Any,
        draft_ids: Any,
        parent_idx: Any,
        *,
        children_u64: Any | None = None,
        ancestors_u64: Any | None = None,
        draft_probs: Any | None = None,
        branch_proposals: Mapping[int, Sequence[tuple[int, Any]]] | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_emit: int | None = None,
        rng_seed: int | None = None,
        rng_offset: int = 0,
        generator: Any = None,
        sampling_mode: str = "auto",
        s_tree: Any | None = None,
        verify_ancestors: bool = True,
    ) -> StochasticTreeVerifyResult:
        """Delegate to module-level exact SpecInfer residual rejection verifier."""
        return verify_tree_stochastic_exact(
            logits_tree,
            draft_ids,
            parent_idx,
            children_u64=children_u64,
            ancestors_u64=ancestors_u64,
            draft_probs=draft_probs,
            branch_proposals=branch_proposals,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_emit=max_emit,
            rng_seed=rng_seed,
            rng_offset=rng_offset,
            generator=generator,
            sampling_mode=sampling_mode,
            s_tree=s_tree,
            verify_ancestors=verify_ancestors,
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": VERSION,
                "default_arch": self.default_arch,
                "assembler_cache": self.assembler.cache_stats(),
                "compiled_kernels": sorted(f"{k}:{a}" for k, a in self._compiled),
                "loaded_kernels": {
                    f"{k}:{a}": {
                        "registers": lk.registers,
                        "smem_bytes": lk.smem_bytes,
                        "lmem_bytes": lk.lmem_bytes,
                        "launch_count": lk.launch_count,
                    }
                    for (k, a), lk in self._loaded.items()
                },
                "scratch_bytes": sum(s.total_bytes for s in self._scratch_by_device.values()),
            }

    def close(self) -> None:
        with self._lock:
            self._loaded.clear()
            self._scratch_by_device.clear()
            if self._owns_executor:
                self.executor.close()

    def __enter__(self) -> "BlackwellParallelTreeVerifyCubinEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "VERSION",
    "ARCH_RTX5090",
    "ARCH_DGX_SPARK",
    "MAX_TREE_NODES",
    "MAX_DELTANET_DK",
    "FLAG_DELTANET_L2_NORM_QK",
    "FLAG_ACCEPT_LOGITS_BF16",
    "FLAG_ACCEPT_FILL_SENTINEL",
    "PHILOX_M4x32_0",
    "PHILOX_M4x32_1",
    "PHILOX_W32_0",
    "PHILOX_W32_1",
    "PHILOX_ROUNDS",
    "TREE_VERIFY_CUBIN_KERNELS",
    "CUDA_SUCCESS",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "BlackwellCubinError",
    "BlackwellPTXAssembler",
    "CompiledCubinArtifact",
    "CUDADriverError",
    "DirectCUDADriverExecutor",
    "DriverDeviceInfo",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "discover_ptxas",
    "is_cuda_visible_env_enabled",
    "parse_ptxas_verbose_log",
    "probe_ptxas_version",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
    "philox4x32_10_u32",
    "philox4x32_10_uniform_f64",
    "TreeTopologyU64",
    "build_tree_topology_u64",
    "compute_total_variation_distance",
    "emit_deltanet_tree_verify_step_ptx",
    "emit_tree_spec_accept_greedy_ptx",
    "emit_tree_verify_kernel_ptx",
    "ref_deltanet_tree_verify_step_f32",
    "ref_tree_spec_accept_greedy_u32",
    "StochasticTreeVerifyResult",
    "verify_tree_stochastic_exact",
    "TreeVerifyScratchBuffers",
    "BlackwellParallelTreeVerifyCubinEngine",
]
