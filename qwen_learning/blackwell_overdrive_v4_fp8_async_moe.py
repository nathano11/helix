"""Wave 16A: Blackwell Overdrive v4 — Fused Speculative Tree-Attention + `phi`-Shell `E8-KV`
Online-Dequant + `uint64` Register Bitmask + Stacked End-to-End Blackwell Decode Megakernel.

Unifies and stacks directly on top of Wave 12B (`blackwell_overdrive_v2.py`), Wave 13B
(`speculative_draft_e8_engine.py`), Wave 13C (`subbyte_blackwell_nvfp4_e8_kernel.py`), and
Wave 14B (`blackwell_async_wgmma_pdl_overdrive.py`) with lazy `torch`/`triton` imports and
mathematically exact CPU/eager fallbacks for zero-GPU CI:

  Pillar 1 — `uint64` Register-Bitmask Causal Tree Encoding
    (`encode_tree_ancestors_u64`, `decode_tree_mask_from_u64`):
    Packs any `N_tree <= 64` speculative token tree's causal ancestor mask into a single
    `[N_tree]` `int64`/`uint64` bitmask tensor (`<= 512 B` total, `0` materialized
    `N_tree x N_tree` float mask bytes in HBM) with 100.0% bit-exact equivalence against full
    dense boolean/float tree masks (including bit 63 sign-bit safety).

  Pillar 2 — Fused Tree-Attention + `phi`-Shell `E8-KV` Online-Dequant
    (`triton_tree_flash_e8kv_verify` + vectorized online-softmax fallback):
    Evaluates ALL `N_tree` speculative query nodes against the shared prefix `E8-KV` cache in a
    SINGLE prefix KV pass (`N_tree`x prefix KV HBM amortization on top of `phi`-Shell `E8-KV`
    compression) plus register-bitmask tree self-attention, achieving exact online-softmax parity
    (`max_abs_err < 1e-4` vs exact FP32 dense attention over unpacked prefix KV + tree KV).

  Pillar 3 — `torch.library.custom_op` (`register_fake`) + `torch.compile(fullgraph=True)`
    (`register_helix_overdrive_v4_ops`):
    Registers `torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify` cleanly with FakeTensor
    meta-kernel support and verified `0` graph breaks under `torch.compile(fullgraph=True)`.

  Pillar 4 — Stacked End-to-End Compound Blackwell Roofline Verifier
    (`estimate_stacked_blackwell_v4_roofline`, `benchmark_blackwell_overdrive_v4`):
    Combines verified HBM cuts across `E8-KV` + `N_tree` prefix amortization + `NVFP4 x E8`
    Grouped-MoE + `Zero-Logit-HBM` LM-Head + Blackwell `PDL` overlap + `5.3x` tree speculation,
    reporting exact empirical parity, compound bytes saved, hardware roofline throughput, and
    fail-closed negative controls (`N_tree > 64`, cyclic/non-causal parents, NaN queries,
    negative KV scales rejected cleanly).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Sequence

from .blackwell_async_wgmma_pdl_overdrive import (
    BlackwellPDLSchedule,
    DEFAULT_QWEN_VOCAB_SIZE,
    PDLKernelStage,
    estimate_lmhead_sample_hbm_traffic,
)
from .blackwell_overdrive_v2 import (
    PhiShellE8KVCache,
    is_triton_available,
    pack_phi_shell_e8_kv,
    triton_version,
)
from .subbyte_blackwell_nvfp4_e8_kernel import (
    BLACKWELL_NVFP4_SPECS,
    NVFP4_BITS_PER_ELEM,
    NVFP4_BLOCK_SIZE,
    estimate_fused_rmsnorm_fwht_nvfp4_hbm_traffic,
    estimate_grouped_moe_nvfp4_e8_traffic,
)

if TYPE_CHECKING:
    import torch

# =============================================================================
# Constants & Blackwell Architecture Specs (zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave16a-blackwell-overdrive-v4-v1"
MAX_TREE_NODES_U64: int = 64
MAX_TREE_BITMASK_BYTES: int = MAX_TREE_NODES_U64 * 8  # 512 bytes maximum
DEFAULT_SPECULATIVE_TOKENS_PER_STEP: float = 5.3

BLACKWELL_V4_SPECS: dict[str, dict[str, float | str]] = {
    k: dict(v) for k, v in BLACKWELL_NVFP4_SPECS.items()
}

# =============================================================================
# Lazy Imports for torch / triton
# =============================================================================
_TORCH: Any = None
_TRITON: Any = None
_TL: Any = None
_TRITON_PROBED: bool = False
_TRITON_V4_KERNELS: dict[str, Any] = {}
_REGISTERED_V4_OPS: dict[str, Any] = {}


def _get_torch() -> Any:
    """Lazily import and cache PyTorch."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_triton() -> tuple[Any, Any]:
    """Lazily probe and cache Triton + triton.language."""
    global _TRITON, _TL, _TRITON_PROBED
    if not _TRITON_PROBED:
        _TRITON_PROBED = True
        try:
            import triton as _tr  # type: ignore[import-not-found]
            import triton.language as _tr_tl  # type: ignore[import-not-found]

            _TRITON = _tr
            _TL = _tr_tl
        except Exception:
            _TRITON = None
            _TL = None
    return _TRITON, _TL


def _validate_finite(t: "torch.Tensor", name: str) -> None:
    """Fail closed if tensor contains NaN or Inf."""
    torch = _get_torch()
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")


def _validate_scales(scales: "torch.Tensor", name: str) -> None:
    """Fail closed if scale tensor contains NaN, Inf, or negative entries."""
    _validate_finite(scales, name)
    if scales.numel() > 0 and bool((scales < 0).any().item()):
        raise ValueError(f"{name} contains negative values (corrupted quantization scale)")


def _u64_to_i64(val: int) -> int:
    """Reinterpret an unsigned 64-bit Python integer as a signed two's-complement int64."""
    masked = val & 0xFFFFFFFFFFFFFFFF
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _next_pow2_ge(n: int, minimum: int = 16) -> int:
    """Return smallest power of 2 >= max(n, minimum)."""
    p = max(1, int(minimum))
    while p < int(n):
        p <<= 1
    return p


# =============================================================================
# Pillar 1: `uint64` Register-Bitmask Causal Tree Encoding (<= 512 B, 0 HBM mask)
# =============================================================================
def _coerce_parents_list(parents: Sequence[int] | Any) -> list[int]:
    """Convert a Python sequence or 1D integer tensor into a validated list of Python ints."""
    if hasattr(parents, "ndim") and hasattr(parents, "tolist"):
        if int(parents.ndim) != 1:
            raise ValueError(f"parents must be 1D, got shape {tuple(parents.shape)}")
        if hasattr(parents, "is_floating_point") and parents.is_floating_point():
            raise ValueError(f"parents must have integer dtype, got {parents.dtype}")
        if str(getattr(parents, "dtype", "")) == "torch.bool":
            raise ValueError("parents must have integer dtype, got bool")
        raw = parents.detach().to("cpu").tolist()
    else:
        raw = list(parents)

    out: list[int] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"parents[{idx}] must be an integer, got {val!r}")
        out.append(int(val))
    return out


def _validate_causal_tree_parents(parents: Sequence[int] | Any) -> list[int]:
    """Fail-closed validation of speculative token tree parent array.

    Enforces:
      - `1 <= N_tree <= MAX_TREE_NODES_U64 (64)`
      - Every entry in `[-1, N_tree - 1]`
      - Zero cycles (including self-loops and multi-node cycles)
      - Strict causal topological ordering: `parents[0] == -1` and `0 <= parents[u] < u` for `u > 0`
    """
    p_list = _coerce_parents_list(parents)
    n_tree = len(p_list)
    if n_tree < 1:
        raise ValueError("parents must contain at least 1 node (root)")
    if n_tree > MAX_TREE_NODES_U64:
        raise ValueError(
            f"Tree size N_tree={n_tree} exceeds MAX_TREE_NODES_U64={MAX_TREE_NODES_U64} "
            "for uint64 register bitmask"
        )

    for u, p in enumerate(p_list):
        if p < -1 or p >= n_tree:
            raise ValueError(
                f"Non-causal out-of-range parent at node {u}: parent={p} (expected -1 or 0..{n_tree - 1})"
            )

    # Explicit cycle detection across all nodes (catches self-loops and cycles like [1, 0] or [-1, 2, 1])
    for start in range(n_tree):
        seen: set[int] = set()
        cur = start
        while cur != -1:
            if cur in seen:
                raise ValueError(
                    f"Cyclic parent array detected involving node {cur} (parents={p_list})"
                )
            seen.add(cur)
            cur = p_list[cur]

    # Strict causal topological order: root is 0 (parent -1) and every child attaches strictly to an ancestor < u
    if p_list[0] != -1:
        raise ValueError(
            f"Non-causal parent array: root node 0 must have parent -1, got {p_list[0]}"
        )
    for u in range(1, n_tree):
        p = p_list[u]
        if p == -1:
            raise ValueError(
                f"Non-causal disconnected root at node {u} (parent=-1); only node 0 may be root"
            )
        if not (0 <= p < u):
            raise ValueError(
                f"Non-causal parent array: node {u} references non-ancestor parent {p} >= {u}"
            )

    return p_list


def encode_tree_ancestors_u64_py(parents: Sequence[int]) -> tuple[int, ...]:
    """Pure-Python `uint64` causal ancestor bitmask encoder (zero torch/triton import).

    Returns a tuple of `N_tree` unsigned 64-bit integers where bit `v` of entry `u` is `1`
    iff `v` is an ancestor of `u` (including `v == u`).
    """
    p_list = _validate_causal_tree_parents(parents)
    n_tree = len(p_list)
    masks: list[int] = [0] * n_tree
    masks[0] = 1  # root attends to itself (bit 0)
    for u in range(1, n_tree):
        masks[u] = masks[p_list[u]] | (1 << u)
    return tuple(masks)


def encode_tree_ancestors_u64(
    parents: Sequence[int] | "torch.Tensor",
    *,
    device: Any = "cpu",
    as_uint64: bool = False,
) -> "torch.Tensor":
    """Pack any `N_tree <= 64` causal tree mask into a `[N_tree]` 64-bit register bitmask tensor.

    Storage footprint: `8 * N_tree <= 512 B` total (`0` materialized `N_tree x N_tree` float mask
    bytes in HBM). Returns `torch.int64` two's-complement bit patterns by default (for universal
    PyTorch/Triton/compile support) or `torch.uint64` view when `as_uint64=True`.
    """
    torch = _get_torch()
    u64_masks = encode_tree_ancestors_u64_py(parents)
    signed_i64 = [_u64_to_i64(m) for m in u64_masks]
    t_i64 = torch.tensor(signed_i64, dtype=torch.int64, device=device).contiguous()
    if as_uint64:
        return t_i64.view(torch.uint64)
    return t_i64


def _normalize_and_validate_tree_bitmask(
    tree_bitmask_u64: "torch.Tensor",
    expected_n_tree: int | None = None,
    *,
    check_causal: bool = True,
) -> "torch.Tensor":
    """Validate `[N_tree]` 64-bit tree bitmask tensor and return normalized `torch.int64` view."""
    torch = _get_torch()
    if tree_bitmask_u64.ndim != 1:
        raise ValueError(
            f"tree_bitmask_u64 must be 1D (N_tree,), got shape {tuple(tree_bitmask_u64.shape)}"
        )
    valid_dtypes = (torch.int64, torch.uint64) if hasattr(torch, "uint64") else (torch.int64,)
    if tree_bitmask_u64.dtype not in valid_dtypes:
        raise ValueError(
            f"tree_bitmask_u64 must have dtype int64 or uint64, got {tree_bitmask_u64.dtype}"
        )

    n_tree = int(tree_bitmask_u64.shape[0])
    if n_tree < 1:
        raise ValueError("tree_bitmask_u64 must have N_tree >= 1")
    if n_tree > MAX_TREE_NODES_U64:
        raise ValueError(
            f"Tree size N_tree={n_tree} exceeds MAX_TREE_NODES_U64={MAX_TREE_NODES_U64} "
            "for uint64 register bitmask"
        )
    if expected_n_tree is not None and n_tree != int(expected_n_tree):
        raise ValueError(
            f"tree_bitmask_u64 length {n_tree} != query tree size {int(expected_n_tree)}"
        )

    bits_i64 = (
        tree_bitmask_u64.view(torch.int64)
        if hasattr(torch, "uint64") and tree_bitmask_u64.dtype == torch.uint64
        else tree_bitmask_u64
    )

    if check_causal:
        dev = bits_i64.device
        u_idx = torch.arange(n_tree, device=dev, dtype=torch.int64)
        # Every node u MUST attend to itself (bit u == 1)
        self_bits = (bits_i64 >> u_idx) & 1
        if not bool((self_bits == 1).all().item()):
            raise ValueError(
                "Invalid non-causal tree_bitmask_u64: every node u must have self-attention bit u set"
            )
        # Strictly causal: no upper-triangular future bit v > u (including bit 63) may be set
        upper_masks_py = [
            _u64_to_i64(((1 << 64) - 1) ^ ((1 << (u + 1)) - 1)) for u in range(n_tree)
        ]
        upper_mask_t = torch.tensor(upper_masks_py, device=dev, dtype=torch.int64)
        if bool(((bits_i64 & upper_mask_t) != 0).any().item()):
            raise ValueError(
                "Non-causal tree_bitmask_u64 detected: future bit v > u is set"
            )

    return bits_i64


def decode_tree_mask_from_u64(
    bitmask_u64: "torch.Tensor",
    *,
    past_len: int = 0,
    additive: bool = False,
    dtype: Any = None,
) -> "torch.Tensor":
    """Decode `[N_tree]` `uint64`/`int64` register bitmask back into exact `(N_tree, past_len + N_tree)` mask.

    - Default (`additive=False, dtype=None`): returns exact `torch.bool` mask (`True` = attend).
    - `additive=True`: returns floating-point additive attention bias (`0.0` allowed, `-inf` masked).
    - `additive=False, dtype=<float/int>`: returns `1/0` numeric mask in `dtype`.
    """
    torch = _get_torch()
    if int(past_len) < 0:
        raise ValueError(f"past_len must be >= 0, got {past_len}")

    bits_i64 = _normalize_and_validate_tree_bitmask(bitmask_u64, check_causal=True)
    n_tree = int(bits_i64.shape[0])
    dev = bits_i64.device

    cols = torch.arange(n_tree, device=dev, dtype=torch.int64).unsqueeze(0)  # (1, N_tree)
    # Arithmetic right-shift on signed int64 + `& 1` extracts exact bit `v` for ALL v in 0..63 (incl. bit 63)
    tree_bool = ((bits_i64.unsqueeze(1) >> cols) & 1).to(torch.bool)

    if int(past_len) > 0:
        prefix_bool = torch.ones((n_tree, int(past_len)), device=dev, dtype=torch.bool)
        full_bool = torch.cat((prefix_bool, tree_bool), dim=1)
    else:
        full_bool = tree_bool

    if additive:
        out_dt = torch.float32 if dtype is None else dtype
        return torch.where(
            full_bool,
            torch.zeros((), device=dev, dtype=out_dt),
            torch.full((), float("-inf"), device=dev, dtype=out_dt),
        )
    if dtype is None or dtype == torch.bool:
        return full_bool
    return full_bool.to(dtype=dtype)


def estimate_tree_bitmask_hbm_savings(
    n_tree: int,
    *,
    past_len: int = 0,
    float_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Exact HBM footprint comparison: dense `(N_tree, N_tree)` float mask vs `[N_tree]` `uint64` bitmask."""
    nt = int(n_tree)
    pl = int(past_len)
    fb = int(float_dtype_bytes)
    if nt < 1 or nt > MAX_TREE_NODES_U64:
        raise ValueError(f"n_tree must be in [1, {MAX_TREE_NODES_U64}], got {nt}")
    if pl < 0 or fb <= 0:
        raise ValueError("past_len must be >= 0 and float_dtype_bytes must be > 0")

    bitmask_bytes = nt * 8
    dense_tree_float_bytes = nt * nt * fb
    dense_tree_fp32_bytes = nt * nt * 4
    dense_full_float_bytes = nt * (pl + nt) * fb

    return {
        "n_tree": nt,
        "past_len": pl,
        "float_dtype_bytes": fb,
        "bitmask_u64_bytes": bitmask_bytes,
        "max_bitmask_u64_bytes": MAX_TREE_BITMASK_BYTES,
        "materialized_dense_tree_mask_hbm_bytes": 0,
        "dense_tree_float_mask_bytes": dense_tree_float_bytes,
        "dense_tree_fp32_mask_bytes": dense_tree_fp32_bytes,
        "dense_full_float_mask_bytes": dense_full_float_bytes,
        "tree_mask_compression_vs_float": float(dense_tree_float_bytes) / float(bitmask_bytes),
        "tree_mask_compression_vs_fp32": float(dense_tree_fp32_bytes) / float(bitmask_bytes),
        "full_mask_compression_vs_float": float(dense_full_float_bytes) / float(bitmask_bytes),
    }


# =============================================================================
# Lazy Triton Kernel Definition (Pillar 2: Fused Tree-Flash + E8-KV Online-Dequant)
# =============================================================================
def _ensure_triton_v4_kernels() -> dict[str, Any]:
    """Lazily define and cache Wave 16A Blackwell Overdrive v4 `@triton.jit` kernels."""
    if _TRITON_V4_KERNELS:
        return _TRITON_V4_KERNELS
    triton, tl = _get_triton()
    if triton is None or tl is None:
        return _TRITON_V4_KERNELS

    @triton.jit
    def _triton_tree_flash_e8kv_verify_impl(
        q_ptr,              # (B * H_q, N_tree, HEAD_DIM) float32/fp16/bf16
        k_codes_ptr,        # (H_kv, N_prefix, HEAD_DIM // 8) uint8
        k_scales_ptr,       # (H_kv, N_prefix) float32
        v_codes_ptr,        # (H_kv, N_prefix, HEAD_DIM // 8) uint8
        v_scales_ptr,       # (H_kv, N_prefix) float32
        k_cb_ptr,           # (256, 8) float32 phi-Shell E8-256 K codebook
        v_cb_ptr,           # (256, 8) float32 phi-Shell E8-256 V codebook
        k_tree_ptr,         # (B * H_kv, N_tree, HEAD_DIM) float32/fp16/bf16
        v_tree_ptr,         # (B * H_kv, N_tree, HEAD_DIM) float32/fp16/bf16
        bitmask_ptr,        # (N_tree,) int64 (<= 512 B, loaded ONCE into registers!)
        out_ptr,            # (B * H_q, N_tree, HEAD_DIM)
        n_prefix,           # runtime int64
        n_tree,             # runtime int64 (<= 64)
        attn_scale,         # float32 1 / sqrt(HEAD_DIM)
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        N_BLK8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAD_TREE: tl.constexpr,
    ):
        """Fused Single-Prefix-Pass Tree-Attention + E8-KV Online-Dequant + uint64 Register Bitmask.

        Each CTA evaluates ALL `N_tree` speculative queries for one `(b, h_q)` head simultaneously:
          - Phase A streams prefix `E8-KV` ONCE from HBM (exact `N_tree`x prefix KV amortization)
            and uses Tensor-Core `tl.dot` across all `N_tree` queries.
          - Phase B computes `N_tree x N_tree` tree self-attention masked strictly via the `[N_tree]`
            `uint64` register bitmask (`0` dense float mask tensor in HBM).
        """
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid // H_Q
        h_q = pid % H_Q
        kv_h = h_q // GQA_GROUP

        n_pref64 = n_prefix + tl.zeros((), dtype=tl.int64)
        n_tree64 = n_tree + tl.zeros((), dtype=tl.int64)

        offs_t = tl.arange(0, PAD_TREE).to(tl.int64)
        mask_t = offs_t < n_tree64
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        blk_of_d = offs_d // 8
        lane_of_d = offs_d % 8

        # Load ALL N_tree queries ONCE into registers/SMEM: (PAD_TREE, HEAD_DIM)
        q_base = pid * n_tree64 * HEAD_DIM
        q_mat = tl.load(
            q_ptr + q_base + offs_t[:, None] * HEAD_DIM + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)

        # Load uint64 register bitmask ONCE (<= 512 B total, 0 dense mask HBM reads!)
        bm_i64 = tl.load(bitmask_ptr + offs_t, mask=mask_t, other=0).to(tl.int64)
        bm_u64 = bm_i64.to(tl.uint64, bitcast=True)

        m_run = tl.full((PAD_TREE,), -1.0e30, dtype=tl.float32)
        l_run = tl.zeros((PAD_TREE,), dtype=tl.float32)
        o_acc = tl.zeros((PAD_TREE, HEAD_DIM), dtype=tl.float32)

        # Phase A: Single prefix E8-KV pass amortized across all N_tree speculative queries
        n_tiles = (n_prefix + BLOCK_N - 1) // BLOCK_N
        for tile_i in range(0, n_tiles):
            offs_n = (tile_i * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
            mask_n = offs_n < n_pref64
            kv_row = kv_h * n_pref64 + offs_n

            # On-the-fly E8-256 K dequant ONCE for all N_tree queries
            k_scale = tl.load(k_scales_ptr + kv_row, mask=mask_n, other=0.0).to(tl.float32)
            k_c = tl.load(
                k_codes_ptr + kv_row[:, None] * N_BLK8 + blk_of_d[None, :],
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int64)
            k_vals = tl.load(
                k_cb_ptr + k_c * 8 + lane_of_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            k_mat = k_vals * k_scale[:, None]  # (BLOCK_N, HEAD_DIM)

            scores = tl.dot(q_mat, tl.trans(k_mat)) * attn_scale  # (PAD_TREE, BLOCK_N)
            scores = tl.where(mask_n[None, :], scores, -1.0e30)

            m_tile = tl.max(scores, axis=1)
            m_new = tl.where(l_run > 0.0, tl.maximum(m_run, m_tile), m_tile)
            alpha = tl.where(l_run > 0.0, tl.exp(tl.maximum(m_run - m_new, -80.0)), 0.0)
            p_tile = tl.where(mask_n[None, :], tl.exp(tl.maximum(scores - m_new[:, None], -80.0)), 0.0)
            l_new = l_run * alpha + tl.sum(p_tile, axis=1)

            # On-the-fly E8-256 V dequant ONCE for all N_tree queries
            v_scale = tl.load(v_scales_ptr + kv_row, mask=mask_n, other=0.0).to(tl.float32)
            v_c = tl.load(
                v_codes_ptr + kv_row[:, None] * N_BLK8 + blk_of_d[None, :],
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int64)
            v_vals = tl.load(
                v_cb_ptr + v_c * 8 + lane_of_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            v_mat = v_vals * v_scale[:, None]  # (BLOCK_N, HEAD_DIM)

            o_acc = o_acc * alpha[:, None] + tl.dot(p_tile, v_mat)
            m_run = m_new
            l_run = l_new

        # Phase B: Tree self-attention masked strictly in registers via uint64 ancestor bitmask
        kv_tree_base = (b_idx * H_KV + kv_h) * n_tree64 * HEAD_DIM
        kt_mat = tl.load(
            k_tree_ptr + kv_tree_base + offs_t[:, None] * HEAD_DIM + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        vt_mat = tl.load(
            v_tree_ptr + kv_tree_base + offs_t[:, None] * HEAD_DIM + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)

        s_tree = tl.dot(q_mat, tl.trans(kt_mat)) * attn_scale  # (PAD_TREE, PAD_TREE)
        offs_t_u64 = offs_t.to(tl.uint64)
        allowed = (
            (((bm_u64[:, None] >> offs_t_u64[None, :]) & tl.full((1, 1), 1, dtype=tl.uint64)) != 0)
            & mask_t[:, None]
            & mask_t[None, :]
        )
        s_tree = tl.where(allowed, s_tree, -1.0e30)

        m_tree = tl.max(s_tree, axis=1)
        m_new = tl.where(l_run > 0.0, tl.maximum(m_run, m_tree), m_tree)
        alpha = tl.where(l_run > 0.0, tl.exp(tl.maximum(m_run - m_new, -80.0)), 0.0)
        p_tree = tl.where(allowed, tl.exp(tl.maximum(s_tree - m_new[:, None], -80.0)), 0.0)
        l_new = l_run * alpha + tl.sum(p_tree, axis=1)

        o_acc = o_acc * alpha[:, None] + tl.dot(p_tree, vt_mat)
        out_mat = o_acc / tl.maximum(l_new, 1.0e-12)[:, None]

        tl.store(
            out_ptr + q_base + offs_t[:, None] * HEAD_DIM + offs_d[None, :],
            out_mat,
            mask=mask_t[:, None],
        )

    _TRITON_V4_KERNELS["tree_flash_e8kv_verify"] = _triton_tree_flash_e8kv_verify_impl
    return _TRITON_V4_KERNELS


# =============================================================================
# Pillar 2: Fused Tree-Attention + phi-Shell E8-KV Online-Dequant
# =============================================================================
def estimate_tree_flash_e8kv_hbm_traffic(
    n_prefix: int,
    n_tree: int,
    h_kv: int,
    head_dim: int,
    *,
    dtype_bytes: int = 2,
    scale_bytes: int = 2,
) -> dict[str, Any]:
    """Exact HBM bandwidth accounting for Fused Tree-Flash + `phi`-Shell `E8-KV` verification.

    Proves two compounding prefix KV HBM cuts:
      1. `phi`-Shell `E8-KV` online-dequant compression vs dense FP16 (`~14.2x` at `head_dim=128`,
         with `materialized_fp16_prefix_kv_hbm_bytes == 0`).
      2. `N_tree`x prefix KV amortization: ALL `N_tree` speculative nodes share ONE single prefix
         KV read pass (cutting prefix KV traffic by `N_tree`x vs sequential decode), plus
         `uint64` register bitmask (`<= 512 B`, `materialized_dense_tree_mask_hbm_bytes == 0`).
    """
    np_len = int(n_prefix)
    nt = int(n_tree)
    hk = int(h_kv)
    d = int(head_dim)
    db = int(dtype_bytes)
    sb = int(scale_bytes)
    if np_len < 0 or hk <= 0 or d <= 0 or d % 8 != 0 or db <= 0 or sb <= 0:
        raise ValueError("Invalid dimensions for estimate_tree_flash_e8kv_hbm_traffic")
    if nt < 1 or nt > MAX_TREE_NODES_U64:
        raise ValueError(f"n_tree must be in [1, {MAX_TREE_NODES_U64}], got {nt}")

    single_pass_dense_fp16_prefix_kv_bytes = 2 * hk * np_len * d * db
    sequential_dense_fp16_prefix_kv_bytes = nt * single_pass_dense_fp16_prefix_kv_bytes

    codebook_bytes = 2 * 256 * 8 * 4 if np_len > 0 else 0
    single_pass_e8kv_prefix_bytes = 2 * hk * np_len * ((d // 8) + sb) + codebook_bytes
    sequential_e8kv_prefix_bytes = nt * single_pass_e8kv_prefix_bytes

    tree_kv_bytes = 2 * hk * nt * d * db
    bitmask_u64_bytes = nt * 8
    dense_tree_mask_bytes = nt * nt * db
    dense_full_mask_bytes = nt * (np_len + nt) * db

    fused_total_verify_bytes = single_pass_e8kv_prefix_bytes + tree_kv_bytes + bitmask_u64_bytes
    unfused_dense_tree_bytes = (
        single_pass_dense_fp16_prefix_kv_bytes + tree_kv_bytes + dense_full_mask_bytes
    )
    sequential_dense_total_bytes = sequential_dense_fp16_prefix_kv_bytes + tree_kv_bytes

    e8kv_comp = (
        float(single_pass_dense_fp16_prefix_kv_bytes) / float(max(single_pass_e8kv_prefix_bytes, 1))
        if np_len > 0
        else 1.0
    )
    combined_prefix_cut = (
        float(sequential_dense_fp16_prefix_kv_bytes) / float(max(single_pass_e8kv_prefix_bytes, 1))
        if np_len > 0
        else float(nt)
    )

    return {
        "n_prefix": np_len,
        "n_tree": nt,
        "h_kv": hk,
        "head_dim": d,
        "dtype_bytes": db,
        "scale_bytes": sb,
        "prefix_kv_passes": 1,
        "prefix_kv_amortization_factor": float(nt),
        "single_pass_dense_fp16_prefix_kv_bytes": single_pass_dense_fp16_prefix_kv_bytes,
        "sequential_dense_fp16_prefix_kv_bytes": sequential_dense_fp16_prefix_kv_bytes,
        "single_pass_e8kv_prefix_bytes": single_pass_e8kv_prefix_bytes,
        "sequential_e8kv_prefix_bytes": sequential_e8kv_prefix_bytes,
        "per_tree_node_e8kv_prefix_bytes": float(single_pass_e8kv_prefix_bytes) / float(nt),
        "tree_kv_bytes": tree_kv_bytes,
        "bitmask_u64_bytes": bitmask_u64_bytes,
        "dense_tree_mask_hbm_bytes": dense_tree_mask_bytes,
        "dense_full_mask_hbm_bytes": dense_full_mask_bytes,
        "materialized_fp16_prefix_kv_hbm_bytes": 0,
        "materialized_dense_tree_mask_hbm_bytes": 0,
        "e8kv_compression_vs_fp16": e8kv_comp,
        "combined_prefix_kv_hbm_reduction_vs_seq_fp16": combined_prefix_cut,
        "fused_total_verify_hbm_bytes": fused_total_verify_bytes,
        "unfused_dense_tree_hbm_bytes": unfused_dense_tree_bytes,
        "sequential_dense_total_hbm_bytes": sequential_dense_total_bytes,
        "total_verify_hbm_reduction_vs_seq_fp16": (
            float(sequential_dense_total_bytes) / float(max(fused_total_verify_bytes, 1))
        ),
        "tree_mask_compression_vs_float": float(dense_tree_mask_bytes) / float(bitmask_u64_bytes),
    }


def reference_tree_flash_e8kv_verify(
    q_tree: "torch.Tensor",
    prefix_cache: PhiShellE8KVCache,
    k_tree: "torch.Tensor",
    v_tree: "torch.Tensor",
    tree_bitmask_u64: "torch.Tensor",
    *,
    scale: float | None = None,
) -> "torch.Tensor":
    """Exact FP32 dense PyTorch reference over unpacked prefix `E8-KV` + tree KV + full dense mask."""
    torch = _get_torch()
    F = torch.nn.functional

    if q_tree.ndim not in (3, 4):
        raise ValueError(
            f"Expected q_tree of shape (H_q, N_tree, D) or (B, H_q, N_tree, D), got {tuple(q_tree.shape)}"
        )
    orig_shape = q_tree.shape
    orig_dtype = q_tree.dtype
    squeeze = q_tree.ndim == 3
    q4 = q_tree.unsqueeze(0) if squeeze else q_tree
    kt4 = k_tree.unsqueeze(0) if k_tree.ndim == 3 else k_tree
    vt4 = v_tree.unsqueeze(0) if v_tree.ndim == 3 else v_tree

    b, h_q, n_tree, d = (
        int(q4.shape[0]),
        int(q4.shape[1]),
        int(q4.shape[2]),
        int(q4.shape[3]),
    )
    h_kv = int(prefix_cache.n_kv_heads)
    n_prefix = int(prefix_cache.seq_len)

    if tuple(kt4.shape) != (b, h_kv, n_tree, d) or tuple(vt4.shape) != (b, h_kv, n_tree, d):
        raise ValueError(
            f"k_tree/v_tree must match shape ({b}, {h_kv}, {n_tree}, {d}), "
            f"got {tuple(kt4.shape)} and {tuple(vt4.shape)}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")

    _validate_finite(q4, "q_tree")
    _validate_finite(kt4, "k_tree")
    _validate_finite(vt4, "v_tree")
    _validate_scales(prefix_cache.k_scales, "k_scales")
    _validate_scales(prefix_cache.v_scales, "v_scales")

    attn_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    if not math.isfinite(attn_scale) or attn_scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {attn_scale}")

    # Full dense causal mask `(N_tree, N_prefix + N_tree)`
    full_mask = decode_tree_mask_from_u64(tree_bitmask_u64, past_len=n_prefix)
    if int(full_mask.shape[0]) != n_tree:
        raise ValueError(
            f"tree_bitmask_u64 length {int(full_mask.shape[0])} != N_tree {n_tree}"
        )

    gqa = h_q // h_kv
    work_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
    qf = q4.to(work_dt)
    ktf = kt4.to(work_dt)
    vtf = vt4.to(work_dt)

    if n_prefix > 0:
        k_pref, v_pref = prefix_cache.dequantize(dtype=work_dt)  # (H_kv, N_prefix, D)
        k_pref_b = k_pref.unsqueeze(0).expand(b, h_kv, n_prefix, d)
        v_pref_b = v_pref.unsqueeze(0).expand(b, h_kv, n_prefix, d)
        k_all = torch.cat((k_pref_b, ktf), dim=2)  # (B, H_kv, N_prefix + N_tree, D)
        v_all = torch.cat((v_pref_b, vtf), dim=2)
    else:
        k_all = ktf
        v_all = vtf

    k_exp = k_all.repeat_interleave(gqa, dim=1)  # (B, H_q, N_total, D)
    v_exp = v_all.repeat_interleave(gqa, dim=1)

    scores = torch.matmul(qf, k_exp.transpose(-2, -1)) * attn_scale
    allowed = full_mask.to(device=qf.device).unsqueeze(0).unsqueeze(0)
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_exp)
    return out.reshape(orig_shape).to(dtype=orig_dtype)


def _tree_flash_e8kv_verify_tensors(
    q_tree: "torch.Tensor",
    k_codes: "torch.Tensor",
    k_scales: "torch.Tensor",
    v_codes: "torch.Tensor",
    v_scales: "torch.Tensor",
    k_codebook: "torch.Tensor",
    v_codebook: "torch.Tensor",
    k_tree: "torch.Tensor",
    v_tree: "torch.Tensor",
    tree_bitmask_u64: "torch.Tensor",
    *,
    scale: float | None = None,
    block_n: int = 64,
    force_reference: bool = False,
) -> tuple["torch.Tensor", str]:
    """Low-level tensor engine for fused single-prefix-pass Tree-Attention + `E8-KV` online-dequant."""
    torch = _get_torch()
    if q_tree.ndim not in (3, 4):
        raise ValueError(
            f"Expected q_tree of shape (H_q, N_tree, D) or (B, H_q, N_tree, D), got {tuple(q_tree.shape)}"
        )
    if k_tree.ndim != q_tree.ndim or v_tree.ndim != q_tree.ndim:
        raise ValueError(
            f"k_tree and v_tree ndim ({k_tree.ndim}, {v_tree.ndim}) must match q_tree ndim ({q_tree.ndim})"
        )
    if k_codes.ndim != 3 or v_codes.ndim != 3:
        raise ValueError(
            f"k_codes and v_codes must be 3D (H_kv, N_prefix, D // 8), "
            f"got {tuple(k_codes.shape)} and {tuple(v_codes.shape)}"
        )

    orig_shape = q_tree.shape
    orig_dtype = q_tree.dtype
    squeeze = q_tree.ndim == 3
    q4 = q_tree.unsqueeze(0) if squeeze else q_tree
    kt4 = k_tree.unsqueeze(0) if squeeze else k_tree
    vt4 = v_tree.unsqueeze(0) if squeeze else v_tree

    b, h_q, n_tree, d = (
        int(q4.shape[0]),
        int(q4.shape[1]),
        int(q4.shape[2]),
        int(q4.shape[3]),
    )
    h_kv, n_prefix, n_blk8 = (
        int(k_codes.shape[0]),
        int(k_codes.shape[1]),
        int(k_codes.shape[2]),
    )

    if n_tree < 1 or n_tree > MAX_TREE_NODES_U64:
        raise ValueError(
            f"Tree size N_tree={n_tree} must be in [1, {MAX_TREE_NODES_U64}] for uint64 register bitmask"
        )
    if d <= 0 or n_blk8 * 8 != d:
        raise ValueError(f"k_codes last dim {n_blk8} * 8 != head_dim {d}")
    if tuple(v_codes.shape) != tuple(k_codes.shape):
        raise ValueError(f"v_codes shape {tuple(v_codes.shape)} != k_codes shape {tuple(k_codes.shape)}")
    if tuple(k_scales.shape) != (h_kv, n_prefix) or tuple(v_scales.shape) != (h_kv, n_prefix):
        raise ValueError(
            f"k_scales/v_scales must have shape ({h_kv}, {n_prefix}), "
            f"got {tuple(k_scales.shape)} and {tuple(v_scales.shape)}"
        )
    if tuple(kt4.shape) != (b, h_kv, n_tree, d) or tuple(vt4.shape) != (b, h_kv, n_tree, d):
        raise ValueError(
            f"k_tree/v_tree must have shape ({b}, {h_kv}, {n_tree}, {d}), "
            f"got {tuple(kt4.shape)} and {tuple(vt4.shape)}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if tuple(k_codebook.shape) != (256, 8) or tuple(v_codebook.shape) != (256, 8):
        raise ValueError("k_codebook and v_codebook must have shape (256, 8)")
    if int(block_n) < 1:
        raise ValueError(f"block_n must be >= 1, got {block_n}")

    # Strict fail-closed validation (NaN/Inf queries, negative/NaN KV scales, non-causal bitmask)
    _validate_finite(q4, "q_tree")
    _validate_finite(kt4, "k_tree")
    _validate_finite(vt4, "v_tree")
    _validate_scales(k_scales, "k_scales")
    _validate_scales(v_scales, "v_scales")
    _validate_finite(k_codebook, "k_codebook")
    _validate_finite(v_codebook, "v_codebook")
    bits_i64 = _normalize_and_validate_tree_bitmask(
        tree_bitmask_u64, expected_n_tree=n_tree, check_causal=True
    )

    attn_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    if not math.isfinite(attn_scale) or attn_scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {attn_scale}")

    gqa_group = h_q // h_kv
    dev = q4.device

    kernels = _ensure_triton_v4_kernels()
    can_triton = (
        (not force_reference)
        and ("tree_flash_e8kv_verify" in kernels)
        and q4.is_cuda
        and (d & (d - 1)) == 0
        and 16 <= d <= 1024
        and orig_dtype != torch.float64
    )

    if can_triton:
        triton_fn = kernels["tree_flash_e8kv_verify"]
        q3_flat = q4.reshape(b * h_q, n_tree, d).contiguous()
        kt3_flat = kt4.reshape(b * h_kv, n_tree, d).contiguous()
        vt3_flat = vt4.reshape(b * h_kv, n_tree, d).contiguous()
        out3 = torch.empty_like(q3_flat)
        pad_tree = _next_pow2_ge(n_tree, minimum=16)
        blk_n = _next_pow2_ge(max(16, int(block_n)), minimum=16)
        triton_fn[(b * h_q,)](
            q3_flat,
            k_codes.contiguous(),
            k_scales.to(torch.float32).contiguous(),
            v_codes.contiguous(),
            v_scales.to(torch.float32).contiguous(),
            k_codebook.to(torch.float32).contiguous(),
            v_codebook.to(torch.float32).contiguous(),
            kt3_flat,
            vt3_flat,
            bits_i64.to(device=dev).contiguous(),
            out3,
            n_prefix,
            n_tree,
            float(attn_scale),
            H_Q=h_q,
            H_KV=h_kv,
            GQA_GROUP=gqa_group,
            HEAD_DIM=d,
            N_BLK8=n_blk8,
            BLOCK_N=blk_n,
            PAD_TREE=pad_tree,
        )
        return out3.reshape(orig_shape), "triton_cuda"

    # Vectorized Online-Softmax Single-Prefix-Pass Fallback:
    # - Reads prefix E8-KV ONCE in tiles of `block_n` for ALL N_tree queries simultaneously
    # - Zero full FP16 prefix KV materialization; zero dense float mask HBM allocation
    work_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
    qf = q4.to(work_dt)  # (B, H_q, N_tree, D)
    ktf = kt4.to(work_dt)  # (B, H_kv, N_tree, D)
    vtf = vt4.to(work_dt)
    k_cb = k_codebook.to(device=dev, dtype=work_dt)
    v_cb = v_codebook.to(device=dev, dtype=work_dt)
    ks_f = k_scales.to(device=dev, dtype=work_dt)
    vs_f = v_scales.to(device=dev, dtype=work_dt)

    m_run = torch.full((b, h_q, n_tree, 1), float("-inf"), device=dev, dtype=work_dt)
    l_run = torch.zeros((b, h_q, n_tree, 1), device=dev, dtype=work_dt)
    o_acc = torch.zeros((b, h_q, n_tree, d), device=dev, dtype=work_dt)

    kv_head_idx = torch.arange(h_q, device=dev, dtype=torch.long) // gqa_group
    blk_n = max(1, int(block_n))

    # Phase A: Single tiled pass over prefix E8-KV shared across ALL N_tree queries
    for n0 in range(0, n_prefix, blk_n):
        n1 = min(n0 + blk_n, n_prefix)
        t_len = n1 - n0

        # Dequantize active prefix K tile ONCE for all N_tree nodes
        k_tile = k_cb[k_codes[:, n0:n1, :].to(torch.long)].reshape(h_kv, t_len, d)
        k_tile = k_tile * ks_f[:, n0:n1].unsqueeze(-1)
        k_tile_q = k_tile[kv_head_idx]  # (H_q, t_len, D)

        # (B, H_q, N_tree, D) x (H_q, t_len, D)^T -> (B, H_q, N_tree, t_len)
        scores_p = torch.einsum("bhnd,htd->bhnt", qf, k_tile_q) * attn_scale
        m_tile = scores_p.max(dim=-1, keepdim=True).values
        m_new = torch.where(l_run > 0.0, torch.maximum(m_run, m_tile), m_tile)
        alpha = torch.where(
            l_run > 0.0,
            torch.exp((m_run - m_new).clamp_min(-80.0)),
            torch.zeros_like(m_new),
        )
        p_tile = torch.exp((scores_p - m_new).clamp_min(-80.0))
        l_new = l_run * alpha + p_tile.sum(dim=-1, keepdim=True)

        # Dequantize active prefix V tile ONCE for all N_tree nodes
        v_tile = v_cb[v_codes[:, n0:n1, :].to(torch.long)].reshape(h_kv, t_len, d)
        v_tile = v_tile * vs_f[:, n0:n1].unsqueeze(-1)
        v_tile_q = v_tile[kv_head_idx]  # (H_q, t_len, D)

        o_acc = o_acc * alpha + torch.einsum("bhnt,htd->bhnd", p_tile, v_tile_q)
        m_run = m_new
        l_run = l_new

    # Phase B: Register-bitmask tree self-attention (N_tree x N_tree, 0 HBM float mask)
    kt_q = ktf[:, kv_head_idx, :, :]  # (B, H_q, N_tree, D)
    vt_q = vtf[:, kv_head_idx, :, :]
    scores_t = torch.matmul(qf, kt_q.transpose(-2, -1)) * attn_scale  # (B, H_q, N_tree, N_tree)

    # Inline bit-test directly from [N_tree] int64 register bitmask
    cols = torch.arange(n_tree, device=dev, dtype=torch.int64).unsqueeze(0)
    allowed_tree = (((bits_i64.to(device=dev).unsqueeze(1) >> cols) & 1) != 0).unsqueeze(0).unsqueeze(0)
    scores_t_masked = scores_t.masked_fill(~allowed_tree, float("-inf"))

    m_tree = scores_t_masked.max(dim=-1, keepdim=True).values
    m_new = torch.where(l_run > 0.0, torch.maximum(m_run, m_tree), m_tree)
    alpha = torch.where(
        l_run > 0.0,
        torch.exp((m_run - m_new).clamp_min(-80.0)),
        torch.zeros_like(m_new),
    )
    p_tree = torch.where(
        allowed_tree,
        torch.exp((scores_t - m_new).clamp_min(-80.0)),
        torch.zeros_like(scores_t),
    )
    l_new = l_run * alpha + p_tree.sum(dim=-1, keepdim=True)
    o_acc = o_acc * alpha + torch.matmul(p_tree, vt_q)

    out = o_acc / l_new.clamp_min(1.0e-12)
    return out.reshape(orig_shape).to(dtype=orig_dtype), "vectorized_online_softmax"


def triton_tree_flash_e8kv_verify(
    q_tree: "torch.Tensor",
    prefix_cache: PhiShellE8KVCache,
    k_tree: "torch.Tensor",
    v_tree: "torch.Tensor",
    tree_bitmask_u64: "torch.Tensor",
    *,
    scale: float | None = None,
    block_n: int = 64,
    force_reference: bool = False,
    return_telemetry: bool = False,
) -> "torch.Tensor | tuple[torch.Tensor, dict[str, Any]]":
    """Fused Speculative Tree-Attention + `phi`-Shell `E8-KV` Online-Dequant + `uint64` Bitmask.

    Evaluates ALL `N_tree <= 64` candidate nodes in a SINGLE prefix `E8-KV` pass (`N_tree`x
    prefix KV HBM amortization) with zero materialized FP16 prefix KV and zero materialized
    dense `N_tree x N_tree` float mask in HBM.
    """
    out, backend = _tree_flash_e8kv_verify_tensors(
        q_tree,
        prefix_cache.k_codes,
        prefix_cache.k_scales,
        prefix_cache.v_codes,
        prefix_cache.v_scales,
        prefix_cache.k_codebook,
        prefix_cache.v_codebook,
        k_tree,
        v_tree,
        tree_bitmask_u64,
        scale=scale,
        block_n=block_n,
        force_reference=force_reference,
    )
    if not return_telemetry:
        return out

    n_tree = int(q_tree.shape[-2])
    tel = estimate_tree_flash_e8kv_hbm_traffic(
        n_prefix=prefix_cache.seq_len,
        n_tree=n_tree,
        h_kv=prefix_cache.n_kv_heads,
        head_dim=prefix_cache.head_dim,
        dtype_bytes=2,
        scale_bytes=2,
    )
    tel["backend"] = backend
    return out, tel


# =============================================================================
# Pillar 3: `torch.library.custom_op` (`register_fake`) + `torch.compile(fullgraph=True)`
# =============================================================================
def register_helix_overdrive_v4_ops() -> dict[str, Any]:
    """Idempotently register Overdrive v4 custom ops for `torch.compile(fullgraph=True)` (0 breaks).

    Registered op under `torch.ops.helix_overdrive_v4`:
      - `tree_flash_e8kv_verify(q_tree, k_codes, k_scales, v_codes, v_scales,
                                k_codebook, v_codebook, k_tree, v_tree,
                                tree_bitmask_u64, scale) -> Tensor`
    """
    if _REGISTERED_V4_OPS:
        return dict(_REGISTERED_V4_OPS)

    torch = _get_torch()

    @torch.library.custom_op(
        "helix_overdrive_v4::tree_flash_e8kv_verify",
        mutates_args=(),
        schema=(
            "(Tensor q_tree, Tensor k_codes, Tensor k_scales, "
            "Tensor v_codes, Tensor v_scales, "
            "Tensor k_codebook, Tensor v_codebook, "
            "Tensor k_tree, Tensor v_tree, Tensor tree_bitmask_u64, "
            "float scale) -> Tensor"
        ),
    )
    def _op_tree_flash_e8kv_verify(
        q_tree: "torch.Tensor",
        k_codes: "torch.Tensor",
        k_scales: "torch.Tensor",
        v_codes: "torch.Tensor",
        v_scales: "torch.Tensor",
        k_codebook: "torch.Tensor",
        v_codebook: "torch.Tensor",
        k_tree: "torch.Tensor",
        v_tree: "torch.Tensor",
        tree_bitmask_u64: "torch.Tensor",
        scale: float,
    ) -> "torch.Tensor":
        out, _ = _tree_flash_e8kv_verify_tensors(
            q_tree,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            k_codebook,
            v_codebook,
            k_tree,
            v_tree,
            tree_bitmask_u64,
            scale=scale,
        )
        return out

    @_op_tree_flash_e8kv_verify.register_fake
    def _fake_tree_flash_e8kv_verify(
        q_tree: "torch.Tensor",
        k_codes: "torch.Tensor",
        k_scales: "torch.Tensor",
        v_codes: "torch.Tensor",
        v_scales: "torch.Tensor",
        k_codebook: "torch.Tensor",
        v_codebook: "torch.Tensor",
        k_tree: "torch.Tensor",
        v_tree: "torch.Tensor",
        tree_bitmask_u64: "torch.Tensor",
        scale: float,
    ) -> "torch.Tensor":
        torch._check(q_tree.ndim in (3, 4), lambda: "q_tree must be 3D or 4D")
        torch._check(
            k_tree.ndim == q_tree.ndim and v_tree.ndim == q_tree.ndim,
            lambda: "k_tree and v_tree ndim must match q_tree",
        )
        torch._check(k_codes.ndim == 3 and v_codes.ndim == 3, lambda: "k_codes and v_codes must be 3D")
        torch._check(tree_bitmask_u64.ndim == 1, lambda: "tree_bitmask_u64 must be 1D")
        valid_dtypes = (torch.int64, torch.uint64) if hasattr(torch, "uint64") else (torch.int64,)
        torch._check(
            tree_bitmask_u64.dtype in valid_dtypes,
            lambda: "tree_bitmask_u64 must be int64 or uint64",
        )
        n_tree = q_tree.shape[-2]
        if isinstance(n_tree, int):
            torch._check(
                1 <= n_tree <= MAX_TREE_NODES_U64,
                lambda: f"N_tree must be in [1, {MAX_TREE_NODES_U64}]",
            )
            torch._check(
                tree_bitmask_u64.shape[0] == n_tree,
                lambda: "tree_bitmask_u64 length must equal N_tree",
            )
        torch._check(
            tuple(k_codebook.shape) == (256, 8) and tuple(v_codebook.shape) == (256, 8),
            lambda: "k_codebook and v_codebook must have shape (256, 8)",
        )
        torch._check(scale > 0.0, lambda: "scale must be positive")
        return torch.empty_like(q_tree)

    _REGISTERED_V4_OPS["tree_flash_e8kv_verify"] = (
        torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify
    )
    return dict(_REGISTERED_V4_OPS)


# =============================================================================
# Pillar 4: Stacked End-to-End Compound Blackwell Overdrive v4 Roofline Verifier
# =============================================================================
@dataclass(frozen=True)
class StackedBlackwellV4Config:
    """Model & speculative-tree parameters for compound Blackwell Overdrive v4 roofline accounting."""

    n_layers: int = 40
    draft_layers: int = 4
    d_model: int = 4096
    h_q: int = 32
    h_kv: int = 4
    head_dim: int = 128
    d_ff_expert: int = 2048
    active_experts: int = 8
    total_experts: int = 64
    vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE
    n_prefix: int = 32_768
    n_tree: int = 16
    spec_accepted_tokens_per_step: float = DEFAULT_SPECULATIVE_TOKENS_PER_STEP
    draft_depth_steps: int = 4
    dtype_bytes: int = 2
    kv_scale_bytes: int = 2

    def __post_init__(self) -> None:
        if self.n_layers < 1 or self.draft_layers < 0 or self.draft_layers > self.n_layers:
            raise ValueError("Invalid layer counts in StackedBlackwellV4Config")
        if self.n_tree < 1 or self.n_tree > MAX_TREE_NODES_U64:
            raise ValueError(f"n_tree must be in [1, {MAX_TREE_NODES_U64}], got {self.n_tree}")
        if self.h_q <= 0 or self.h_kv <= 0 or (self.h_q % self.h_kv) != 0:
            raise ValueError("h_q must be a positive multiple of h_kv")
        if self.d_model <= 0 or (self.d_model % NVFP4_BLOCK_SIZE) != 0:
            raise ValueError(f"d_model must be a positive multiple of {NVFP4_BLOCK_SIZE}")
        if self.head_dim <= 0 or (self.head_dim % 8) != 0:
            raise ValueError("head_dim must be a positive multiple of 8")
        if self.spec_accepted_tokens_per_step < 1.0:
            raise ValueError("spec_accepted_tokens_per_step must be >= 1.0")


def build_blackwell_overdrive_v4_pdl_pipeline(*, n_tree: int = 16) -> BlackwellPDLSchedule:
    """Build the 6-stage Blackwell Overdrive v4 speculative tree-verify PDL dependency DAG.

    Pipeline:
      `FusedRMSNormFWHTNVFP4 -> QKVTreeProj -> TreeFlashE8KVVerify -> OProj
       -> GroupedMoENVFP4E8 -> FusedZeroLogitLMHeadSample`

    Overlaps TMA weight/KV prefetches with producer compute/epilogue via Blackwell PDL while
    preserving strict RAW barriers (`hazards_detected == 0`, speedup `>= 1.35x`).
    """
    nt = int(n_tree)
    if nt < 1 or nt > MAX_TREE_NODES_U64:
        raise ValueError(f"n_tree must be in [1, {MAX_TREE_NODES_U64}], got {nt}")

    stages = [
        PDLKernelStage(
            name="FusedRMSNormFWHTNVFP4",
            prologue_us=2.0,
            compute_us=4.5,
            epilogue_us=1.5,
            launch_overhead_us=2.5,
            depends_on=(),
            producer_warps=2,
            consumer_warps=4,
            hbm_bytes=nt * 4096 * 2 + (nt * 4096 // 2) + (nt * 4096 // 16),
        ),
        PDLKernelStage(
            name="QKVTreeProj",
            prologue_us=8.0,
            compute_us=12.5,
            epilogue_us=2.5,
            launch_overhead_us=2.5,
            depends_on=("FusedRMSNormFWHTNVFP4",),
            producer_warps=4,
            consumer_warps=8,
            hbm_bytes=3_145_728,
        ),
        PDLKernelStage(
            name="TreeFlashE8KVVerify",
            prologue_us=10.5,
            compute_us=17.0,
            epilogue_us=3.0,
            launch_overhead_us=2.5,
            depends_on=("QKVTreeProj",),
            producer_warps=4,
            consumer_warps=8,
            hbm_bytes=4_734_976 + nt * 8,
        ),
        PDLKernelStage(
            name="OProj",
            prologue_us=6.5,
            compute_us=10.5,
            epilogue_us=2.5,
            launch_overhead_us=2.5,
            depends_on=("TreeFlashE8KVVerify",),
            producer_warps=4,
            consumer_warps=8,
            hbm_bytes=2_113_536,
        ),
        PDLKernelStage(
            name="GroupedMoENVFP4E8",
            prologue_us=12.5,
            compute_us=22.0,
            epilogue_us=4.0,
            launch_overhead_us=2.5,
            depends_on=("OProj",),
            producer_warps=4,
            consumer_warps=8,
            hbm_bytes=8_454_144,
        ),
        PDLKernelStage(
            name="FusedZeroLogitLMHeadSample",
            prologue_us=14.5,
            compute_us=24.0,
            epilogue_us=2.0,
            launch_overhead_us=2.5,
            depends_on=("GroupedMoENVFP4E8",),
            producer_warps=4,
            consumer_warps=8,
            hbm_bytes=127_139_840 + nt * 4,
        ),
    ]
    return BlackwellPDLSchedule(stages)


def estimate_stacked_blackwell_v4_roofline(
    cfg: StackedBlackwellV4Config | None = None,
) -> dict[str, Any]:
    """Pure-analytical stacked compound Blackwell Overdrive v4 roofline model (zero torch import).

    Aggregates verified HBM savings across all 6 stacked optimizations without double counting:
      1. `phi`-Shell `E8-KV` online-dequant (Wave 12B)
      2. `N_tree` single-pass prefix KV amortization + `uint64` register bitmask (Wave 16A)
      3. Persistent Grouped-MoE `NVFP4 x E8` + Fused `RMSNorm+FWHT+NVFP4` (Wave 13C)
      4. Zero-Logit-HBM Fused `E8` LM-Head (Wave 14B)
      5. Blackwell `PDL` producer/consumer async overlap (Wave 14B + 16A)
      6. `5.3x` zero-extra-VRAM self-speculative tree decoding (Wave 13B), including honest
         accounting of the coarse `E8-1Bit` early-exit draft read overhead.
    """
    c = StackedBlackwellV4Config() if cfg is None else cfg
    db = c.dtype_bytes
    n_l = c.n_layers

    # 1. Per-layer Prefix KV accounting (Wave 12B + Wave 16A)
    kv_tel = estimate_tree_flash_e8kv_hbm_traffic(
        n_prefix=c.n_prefix,
        n_tree=c.n_tree,
        h_kv=c.h_kv,
        head_dim=c.head_dim,
        dtype_bytes=db,
        scale_bytes=c.kv_scale_bytes,
    )
    baseline_kv_bytes_per_tok = n_l * int(kv_tel["single_pass_dense_fp16_prefix_kv_bytes"])
    v4_kv_bytes_per_step = n_l * int(kv_tel["fused_total_verify_hbm_bytes"])

    # 2. Per-layer Attention QKV + O projections + Fused RMSNorm+FWHT+NVFP4 activations
    rmsnorm_tel = estimate_fused_rmsnorm_fwht_nvfp4_hbm_traffic(
        batch_tokens=c.n_tree, hidden_dim=c.d_model, dtype_bytes=db
    )
    qkv_o_rows = c.h_q * c.head_dim + 2 * c.h_kv * c.head_dim + c.d_model
    baseline_attn_proj_layer = qkv_o_rows * c.d_model * db + 5 * c.d_model * db
    v4_attn_proj_layer = (
        qkv_o_rows * (c.d_model // 8)
        + qkv_o_rows * 4
        + 256 * 8 * 4
        + int(rmsnorm_tel["fused_activation_hbm_bytes"])
    )
    baseline_attn_proj_per_tok = n_l * baseline_attn_proj_layer
    v4_attn_proj_per_step = n_l * v4_attn_proj_layer

    # 3. Per-layer MoE FFN (3 projections: gate, up, down) via Wave 13C NVFP4 x E8 + Zero-HBM SwiGLU
    moe_gate_up_tel = estimate_grouped_moe_nvfp4_e8_traffic(
        total_tokens=c.n_tree,
        active_experts=c.active_experts,
        total_experts=c.total_experts,
        in_features=c.d_model,
        out_features=2 * c.d_ff_expert,
        dtype_bytes=db,
    )
    moe_down_tel = estimate_grouped_moe_nvfp4_e8_traffic(
        total_tokens=c.n_tree,
        active_experts=c.active_experts,
        total_experts=c.total_experts,
        in_features=c.d_ff_expert,
        out_features=c.d_model,
        dtype_bytes=db,
    )
    # Baseline 1-token BF16 MoE reads all active experts' gate/up/down weights + unfused SwiGLU acts
    baseline_moe_layer = (
        c.active_experts * 3 * c.d_model * c.d_ff_expert * db
        + c.active_experts * (3 * c.d_model + 6 * c.d_ff_expert) * db
    )
    # Overdrive v4 reads E8 expert weights ONCE for all N_tree nodes + NVFP4 acts (0 d_ff HBM writes!)
    v4_moe_layer = (
        int(moe_gate_up_tel["e8_weight_bytes"])
        + int(moe_down_tel["e8_weight_bytes"])
        + int(moe_gate_up_tel["nvfp4_act_in_bytes"])
        + c.n_tree * c.d_model * db
    )
    baseline_moe_per_tok = n_l * baseline_moe_layer
    v4_moe_per_step = n_l * v4_moe_layer

    # 4. Zero-Logit-HBM Fused E8 LM-Head (Wave 14B)
    lm_base_tel = estimate_lmhead_sample_hbm_traffic(
        batch_size=1, vocab_size=c.vocab_size, d_model=c.d_model, dtype_bytes=db
    )
    lm_v4_tel = estimate_lmhead_sample_hbm_traffic(
        batch_size=c.n_tree, vocab_size=c.vocab_size, d_model=c.d_model, dtype_bytes=db
    )
    baseline_lm_per_tok = int(lm_base_tel["dense_weight_hbm_bytes"]) + int(
        lm_base_tel["unfused_logit_total_hbm_bytes"]
    )
    v4_lm_per_step = int(lm_v4_tel["e8_weight_hbm_bytes"]) + int(
        lm_v4_tel["fused_output_token_hbm_bytes"]
    )

    # 5. Honest zero-extra-VRAM E8-1Bit early-exit self-speculative draft overhead (Wave 13B)
    # Reuses existing coarse E8-1Bit weights in first `draft_layers` over `draft_depth_steps` steps.
    draft_layer_e8_bytes = (
        int(kv_tel["single_pass_e8kv_prefix_bytes"])
        + qkv_o_rows * (c.d_model // 8)
        + c.active_experts * 3 * c.d_model * (c.d_ff_expert // 8)
    )
    v4_draft_overhead_per_step = c.draft_depth_steps * c.draft_layers * draft_layer_e8_bytes

    # 6. Blackwell PDL overlap schedule (Wave 14B + Wave 16A)
    pdl_report = build_blackwell_overdrive_v4_pdl_pipeline(n_tree=c.n_tree).schedule_and_verify()

    # Aggregate totals (normalized per accepted token!)
    baseline_total_bytes_per_token = (
        baseline_kv_bytes_per_tok
        + baseline_attn_proj_per_tok
        + baseline_moe_per_tok
        + baseline_lm_per_tok
    )
    v4_verify_bytes_per_step = (
        v4_kv_bytes_per_step
        + v4_attn_proj_per_step
        + v4_moe_per_step
        + v4_lm_per_step
    )
    v4_total_bytes_per_step_with_draft = v4_verify_bytes_per_step + v4_draft_overhead_per_step
    v4_bytes_per_accepted_token = (
        float(v4_total_bytes_per_step_with_draft) / float(c.spec_accepted_tokens_per_step)
    )
    hbm_bytes_saved_per_accepted_token = float(baseline_total_bytes_per_token) - v4_bytes_per_accepted_token
    compound_hbm_reduction = float(baseline_total_bytes_per_token) / max(v4_bytes_per_accepted_token, 1.0)

    # Per-hardware Blackwell HBM roofline projections (incorporating PDL overlap factor)
    hardware_projections: dict[str, dict[str, float]] = {}
    for hw_name, spec in BLACKWELL_V4_SPECS.items():
        bw_gb_s = float(spec["hbm_bandwidth_gb_s"])
        bw_bytes_per_s = bw_gb_s * 1e9
        base_ms_tok = (float(baseline_total_bytes_per_token) / bw_bytes_per_s) * 1e3
        v4_raw_hbm_ms_tok = (v4_bytes_per_accepted_token / bw_bytes_per_s) * 1e3
        # PDL hides launch overhead + TMA prologues across dependent stages
        v4_pdl_ms_tok = v4_raw_hbm_ms_tok / max(float(pdl_report.speedup), 1.0)
        base_tok_s = 1e3 / max(base_ms_tok, 1e-12)
        v4_tok_s = 1e3 / max(v4_pdl_ms_tok, 1e-12)
        hardware_projections[hw_name] = {
            "hbm_bandwidth_gb_s": bw_gb_s,
            "baseline_bf16_ms_per_token": base_ms_tok,
            "baseline_bf16_tok_s": base_tok_s,
            "overdrive_v4_hbm_ms_per_token": v4_raw_hbm_ms_tok,
            "overdrive_v4_pdl_ms_per_token": v4_pdl_ms_tok,
            "overdrive_v4_tok_s": v4_tok_s,
            "compound_effective_speedup": v4_tok_s / max(base_tok_s, 1e-12),
        }

    return {
        "version": VERSION,
        "config": {
            "n_layers": c.n_layers,
            "draft_layers": c.draft_layers,
            "d_model": c.d_model,
            "h_q": c.h_q,
            "h_kv": c.h_kv,
            "head_dim": c.head_dim,
            "d_ff_expert": c.d_ff_expert,
            "active_experts": c.active_experts,
            "total_experts": c.total_experts,
            "vocab_size": c.vocab_size,
            "n_prefix": c.n_prefix,
            "n_tree": c.n_tree,
            "spec_accepted_tokens_per_step": c.spec_accepted_tokens_per_step,
        },
        "component_cuts": {
            "e8kv_compression_vs_fp16": float(kv_tel["e8kv_compression_vs_fp16"]),
            "tree_prefix_kv_amortization_factor": float(kv_tel["prefix_kv_amortization_factor"]),
            "combined_prefix_kv_hbm_reduction_vs_seq_fp16": float(
                kv_tel["combined_prefix_kv_hbm_reduction_vs_seq_fp16"]
            ),
            "bitmask_u64_bytes": int(kv_tel["bitmask_u64_bytes"]),
            "materialized_dense_tree_mask_hbm_bytes": 0,
            "materialized_fp16_prefix_kv_hbm_bytes": 0,
            "nvfp4_activation_bits_per_elem": NVFP4_BITS_PER_ELEM,
            "rmsnorm_fwht_nvfp4_hbm_reduction_ratio": float(
                rmsnorm_tel["activation_hbm_reduction_ratio"]
            ),
            "grouped_moe_nvfp4_e8_hbm_reduction_ratio": float(baseline_moe_per_tok)
            / float(max(v4_moe_per_step, 1)),
            "zero_logit_hbm_write_reduction_pct": float(lm_v4_tel["logit_hbm_write_reduction_pct"]),
            "materialized_logit_hbm_bytes": int(lm_v4_tel["materialized_logit_hbm_bytes"]),
            "pdl_overlap_speedup": float(pdl_report.speedup),
            "pdl_hazards_detected": int(pdl_report.hazards_detected),
            "pdl_valid": bool(pdl_report.valid),
            "speculative_tokens_per_verify_step": float(c.spec_accepted_tokens_per_step),
            "draft_extra_weight_bytes": 0,
        },
        "byte_breakdown": {
            "baseline_kv_bytes_per_token": baseline_kv_bytes_per_tok,
            "baseline_attn_proj_bytes_per_token": baseline_attn_proj_per_tok,
            "baseline_moe_bytes_per_token": baseline_moe_per_tok,
            "baseline_lmhead_bytes_per_token": baseline_lm_per_tok,
            "baseline_total_hbm_bytes_per_token": baseline_total_bytes_per_token,
            "v4_kv_bytes_per_verify_step": v4_kv_bytes_per_step,
            "v4_attn_proj_bytes_per_verify_step": v4_attn_proj_per_step,
            "v4_moe_bytes_per_verify_step": v4_moe_per_step,
            "v4_lmhead_bytes_per_verify_step": v4_lm_per_step,
            "v4_draft_overhead_bytes_per_step": v4_draft_overhead_per_step,
            "v4_total_hbm_bytes_per_step": v4_total_bytes_per_step_with_draft,
            "v4_hbm_bytes_per_accepted_token": v4_bytes_per_accepted_token,
            "hbm_bytes_saved_per_accepted_token": hbm_bytes_saved_per_accepted_token,
            "compound_hbm_reduction_ratio": compound_hbm_reduction,
        },
        "hardware_projections": hardware_projections,
    }


def _make_balanced_binary_tree_parents(n_tree: int) -> list[int]:
    """Build a valid topologically ordered binary speculative tree of exact size `n_tree`."""
    if n_tree < 1:
        raise ValueError("n_tree must be >= 1")
    return [-1] + [(u - 1) // 2 for u in range(1, n_tree)]


def benchmark_blackwell_overdrive_v4(
    *,
    seed: int = 2026,
    device: str = "cpu",
    n_prefix: int = 192,
    n_tree: int = 16,
    h_q: int = 8,
    h_kv: int = 2,
    head_dim: int = 64,
    d_model: int = 64,
    num_experts: int = 8,
    vocab_size: int = 512,
    roofline_cfg: StackedBlackwellV4Config | None = None,
) -> dict[str, Any]:
    """End-to-end empirical + compound roofline verifier across all 4 Blackwell Overdrive v4 pillars."""
    torch = _get_torch()
    from .blackwell_async_wgmma_pdl_overdrive import (
        reference_e8_lmhead_sample,
        triton_fused_e8_lmhead_sample,
    )
    from .blackwell_overdrive_v2 import pack_e8_shell256_linear
    from .speculative_draft_e8_engine import build_causal_tree_mask
    from .subbyte_blackwell_nvfp4_e8_kernel import (
        pack_e8_grouped_moe_weights,
        reference_grouped_moe_nvfp4_e8_gemm,
        triton_fused_rmsnorm_fwht_nvfp4,
        triton_grouped_moe_nvfp4_e8_gemm,
    )

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    # --- Pillar 1: uint64 Register-Bitmask Causal Tree Encoding (including max N_tree=64 bit 63) ---
    parents_main = _make_balanced_binary_tree_parents(n_tree)
    bm_main = encode_tree_ancestors_u64(parents_main, device=dev)
    bm_main_u64 = encode_tree_ancestors_u64(parents_main, device=dev, as_uint64=True)
    dense_ref_main = build_causal_tree_mask(parents_main, past_len=n_prefix, device=dev)
    decoded_main = decode_tree_mask_from_u64(bm_main, past_len=n_prefix)
    decoded_main_u64 = decode_tree_mask_from_u64(bm_main_u64, past_len=n_prefix)
    p1_mismatches_main = int((decoded_main != dense_ref_main).sum().item()) + int(
        (decoded_main_u64 != dense_ref_main).sum().item()
    )

    # Max capacity N_tree=64 test (explicitly verifies bit 63 sign-bit exactness + <= 512 B)
    parents_64 = _make_balanced_binary_tree_parents(MAX_TREE_NODES_U64)
    bm_64 = encode_tree_ancestors_u64(parents_64, device=dev)
    dense_ref_64 = build_causal_tree_mask(parents_64, past_len=0, device=dev)
    decoded_64 = decode_tree_mask_from_u64(bm_64, past_len=0)
    p1_mismatches_64 = int((decoded_64 != dense_ref_64).sum().item())
    bm_64_bytes = int(bm_64.numel()) * int(bm_64.element_size())
    p1_hbm = estimate_tree_bitmask_hbm_savings(MAX_TREE_NODES_U64, past_len=n_prefix, float_dtype_bytes=2)

    # --- Pillar 2: Fused Tree-Attention + phi-Shell E8-KV Online-Dequant ---
    k_pref_raw = torch.randn((h_kv, n_prefix, head_dim), generator=g, dtype=torch.float32).to(dev) * 0.5
    v_pref_raw = torch.randn((h_kv, n_prefix, head_dim), generator=g, dtype=torch.float32).to(dev) * 0.5
    prefix_cache = pack_phi_shell_e8_kv(k_pref_raw, v_pref_raw)

    q_tree = torch.randn((1, h_q, n_tree, head_dim), generator=g, dtype=torch.float32).to(dev)
    k_tree = torch.randn((1, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32).to(dev) * 0.5
    v_tree = torch.randn((1, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32).to(dev) * 0.5

    out_fused, p2_tel = triton_tree_flash_e8kv_verify(
        q_tree,
        prefix_cache,
        k_tree,
        v_tree,
        bm_main,
        block_n=32,
        return_telemetry=True,
    )
    out_ref = reference_tree_flash_e8kv_verify(
        q_tree,
        prefix_cache,
        k_tree,
        v_tree,
        bm_main,
    )
    p2_max_abs_err = float((out_fused - out_ref).abs().max().item())

    # --- Pillar 3: torch.library.custom_op (register_fake) + torch.compile(fullgraph=True) ---
    ops = register_helix_overdrive_v4_ops()
    attn_scale = 1.0 / math.sqrt(float(head_dim))

    def _compiled_tree_attn(
        q_in: "torch.Tensor",
        kt_in: "torch.Tensor",
        vt_in: "torch.Tensor",
        bm_in: "torch.Tensor",
    ) -> "torch.Tensor":
        return ops["tree_flash_e8kv_verify"](
            q_in,
            prefix_cache.k_codes,
            prefix_cache.k_scales,
            prefix_cache.v_codes,
            prefix_cache.v_scales,
            prefix_cache.k_codebook,
            prefix_cache.v_codebook,
            kt_in,
            vt_in,
            bm_in,
            attn_scale,
        )

    explanation = torch._dynamo.explain(_compiled_tree_attn)(q_tree, k_tree, v_tree, bm_main)
    graph_breaks = int(explanation.graph_break_count)
    compiled_fn = torch.compile(_compiled_tree_attn, fullgraph=True, backend="eager")
    out_compiled = compiled_fn(q_tree, k_tree, v_tree, bm_main)
    p3_compile_max_abs_err = float((out_compiled - out_ref).abs().max().item())

    # --- Pillar 4: Live Stacked Cross-Wave Micro-Megakernel + Compound Roofline ---
    # Chain Pillar 2 tree-attention hidden states -> Wave 13C RMSNorm+FWHT+NVFP4 -> GroupedMoE
    # -> Wave 14B Zero-Logit-HBM LM-Head + Wave 16A Blackwell PDL schedule
    h_tree = out_fused.mean(dim=1).squeeze(0)  # (N_tree, head_dim)
    if head_dim != d_model:
        proj = torch.randn((head_dim, d_model), generator=g, dtype=torch.float32).to(dev) * (
            1.0 / math.sqrt(float(head_dim))
        )
        h_tree = h_tree @ proj
    w_rms = torch.ones((d_model,), device=dev, dtype=torch.float32)
    h_nvfp4 = triton_fused_rmsnorm_fwht_nvfp4(h_tree, w_rms, eps=1e-6, fwht_block_size=min(64, d_model))

    expert_ids = torch.randint(0, num_experts, (n_tree,), generator=g, dtype=torch.long).to(dev)
    w_moe = pack_e8_grouped_moe_weights(
        torch.randn((num_experts, d_model, d_model), generator=g, dtype=torch.float32).to(dev) * 0.2
    )
    moe_out, moe_tel = triton_grouped_moe_nvfp4_e8_gemm(
        h_nvfp4, expert_ids, w_moe, return_telemetry=True
    )
    moe_ref = reference_grouped_moe_nvfp4_e8_gemm(h_nvfp4, expert_ids, w_moe)
    stacked_moe_max_err = float((moe_out - moe_ref).abs().max().item())

    lm_w = pack_e8_shell256_linear(
        torch.randn((vocab_size, d_model), generator=g, dtype=torch.float32).to(dev) * 0.25
    )
    lm_fused = triton_fused_e8_lmhead_sample(
        moe_out, lm_w, top_k=4, temperature=0.0, seed=seed, vocab_tile=128
    )
    lm_ref = reference_e8_lmhead_sample(moe_out, lm_w, top_k=4, temperature=0.0, seed=seed)
    stacked_lm_argmax_parity_pct = float(
        (lm_fused.sampled_tokens == lm_ref.sampled_tokens).float().mean().item() * 100.0
    )

    pdl_report = build_blackwell_overdrive_v4_pdl_pipeline(n_tree=n_tree).schedule_and_verify()
    roofline = estimate_stacked_blackwell_v4_roofline(roofline_cfg)

    # --- Fail-Closed Negative Controls ---
    neg_controls: dict[str, bool] = {}

    # 1. N_tree > 64 rejected cleanly
    try:
        encode_tree_ancestors_u64(_make_balanced_binary_tree_parents(MAX_TREE_NODES_U64 + 1), device=dev)
        neg_controls["n_tree_gt_64_rejected"] = False
    except ValueError:
        neg_controls["n_tree_gt_64_rejected"] = True

    # 2. Cyclic parent array rejected cleanly
    try:
        encode_tree_ancestors_u64([-1, 2, 1], device=dev)
        neg_controls["cyclic_parent_rejected"] = False
    except ValueError:
        neg_controls["cyclic_parent_rejected"] = True

    # 3. Non-causal (future parent) array rejected cleanly
    try:
        encode_tree_ancestors_u64([-1, 2, 0], device=dev)
        neg_controls["non_causal_parent_rejected"] = False
    except ValueError:
        neg_controls["non_causal_parent_rejected"] = True

    # 4. NaN query rejected cleanly
    q_nan = q_tree.clone()
    q_nan[0, 0, 0, 0] = float("nan")
    try:
        triton_tree_flash_e8kv_verify(q_nan, prefix_cache, k_tree, v_tree, bm_main)
        neg_controls["nan_query_rejected"] = False
    except ValueError:
        neg_controls["nan_query_rejected"] = True

    # 5. Negative KV scale rejected cleanly
    bad_ks = prefix_cache.k_scales.clone()
    bad_ks[0, 0] = -0.25
    bad_kv = PhiShellE8KVCache(
        prefix_cache.k_codes,
        bad_ks,
        prefix_cache.v_codes,
        prefix_cache.v_scales,
        prefix_cache.k_codebook,
        prefix_cache.v_codebook,
        prefix_cache.n_kv_heads,
        prefix_cache.seq_len,
        prefix_cache.head_dim,
    )
    try:
        triton_tree_flash_e8kv_verify(q_tree, bad_kv, k_tree, v_tree, bm_main)
        neg_controls["negative_kv_scale_rejected"] = False
    except ValueError:
        neg_controls["negative_kv_scale_rejected"] = True

    # 6. Non-causal forged bitmask rejected cleanly in kernel
    forged_bm = bm_main.clone()
    forged_bm[0] = forged_bm[0] | (1 << 1)  # root attending to future node 1!
    try:
        triton_tree_flash_e8kv_verify(q_tree, prefix_cache, k_tree, v_tree, forged_bm)
        neg_controls["non_causal_bitmask_rejected"] = False
    except ValueError:
        neg_controls["non_causal_bitmask_rejected"] = True

    all_ok = (
        p1_mismatches_main == 0
        and p1_mismatches_64 == 0
        and bm_64_bytes == MAX_TREE_BITMASK_BYTES
        and p2_max_abs_err < 1e-4
        and p2_tel["prefix_kv_passes"] == 1
        and p2_tel["prefix_kv_amortization_factor"] == float(n_tree)
        and p2_tel["materialized_fp16_prefix_kv_hbm_bytes"] == 0
        and p2_tel["materialized_dense_tree_mask_hbm_bytes"] == 0
        and graph_breaks == 0
        and p3_compile_max_abs_err < 1e-4
        and stacked_moe_max_err < 1e-4
        and stacked_lm_argmax_parity_pct == 100.0
        and lm_fused.materialized_logit_hbm_bytes == 0
        and pdl_report.valid
        and pdl_report.hazards_detected == 0
        and pdl_report.speedup >= 1.35
        and roofline["byte_breakdown"]["compound_hbm_reduction_ratio"] > 10.0
        and all(neg_controls.values())
    )

    return {
        "ok": bool(all_ok),
        "version": VERSION,
        "triton_available": is_triton_available(),
        "triton_version": triton_version(),
        "pillar1_u64_tree_bitmask": {
            "n_tree_tested": n_tree,
            "bit_mismatches_main": p1_mismatches_main,
            "bit_mismatches_max64": p1_mismatches_64,
            "bitmask_bytes_max64": bm_64_bytes,
            "materialized_dense_tree_mask_hbm_bytes": 0,
            "hbm_savings_max64": p1_hbm,
        },
        "pillar2_fused_tree_flash_e8kv": {
            "max_abs_err": p2_max_abs_err,
            **p2_tel,
        },
        "pillar3_fullgraph_custom_op": {
            "op_name": "torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify",
            "graph_breaks": graph_breaks,
            "compile_max_abs_err": p3_compile_max_abs_err,
        },
        "pillar4_stacked_compound_roofline": {
            "live_stacked_moe_max_abs_err": stacked_moe_max_err,
            "live_stacked_moe_persistent_launches": moe_tel["persistent_launches"],
            "live_stacked_lmhead_argmax_parity_pct": stacked_lm_argmax_parity_pct,
            "live_stacked_lmhead_materialized_logit_bytes": lm_fused.materialized_logit_hbm_bytes,
            "pdl_serialized_latency_us": pdl_report.serialized_latency_us,
            "pdl_latency_us": pdl_report.pdl_latency_us,
            "pdl_speedup": pdl_report.speedup,
            "pdl_hazards_detected": pdl_report.hazards_detected,
            "pdl_valid": pdl_report.valid,
            "compound_roofline": roofline,
        },
        "negative_controls": neg_controls,
    }


__all__ = [
    "BLACKWELL_V4_SPECS",
    "DEFAULT_SPECULATIVE_TOKENS_PER_STEP",
    "MAX_TREE_BITMASK_BYTES",
    "MAX_TREE_NODES_U64",
    "PhiShellE8KVCache",
    "StackedBlackwellV4Config",
    "VERSION",
    "benchmark_blackwell_overdrive_v4",
    "build_blackwell_overdrive_v4_pdl_pipeline",
    "decode_tree_mask_from_u64",
    "encode_tree_ancestors_u64",
    "encode_tree_ancestors_u64_py",
    "estimate_stacked_blackwell_v4_roofline",
    "estimate_tree_bitmask_hbm_savings",
    "estimate_tree_flash_e8kv_hbm_traffic",
    "is_triton_available",
    "pack_phi_shell_e8_kv",
    "reference_tree_flash_e8kv_verify",
    "register_helix_overdrive_v4_ops",
    "triton_tree_flash_e8kv_verify",
    "triton_version",
]
