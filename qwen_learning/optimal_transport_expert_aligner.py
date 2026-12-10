"""Wave 31A: Symmetry-Group Quotient Compression (W / S_{d_ff} Optimal-Transport Expert Alignment).

Exploits exact parameter-space gauge symmetries of SwiGLU MoE experts and Transformer layers to
collapse cross-expert and cross-layer residual variance, rank-r Tucker SVD error, and E8/Fractal
bitrates with:
  - 0.0 functional error (`max_abs_err < 1e-6` in FP32, `< 1e-13` in FP64),
  - 0 extra runtime ops,
  - 0 extra serialized storage bytes!

Exact Symmetry Groups Implemented:
  1. SwiGLU Expert Neuron Permutation Group `S_{d_ff}`:
       `W_d^{(e)} (SiLU(W_g^{(e)} x) * (W_u^{(e)} x))`
       `= (W_d^{(e)} Pi_e^T) (SiLU((Pi_e W_g^{(e)}) x) * ((Pi_e W_u^{(e)}) x))`
     for ANY permutation `Pi_e in S_{d_ff}`.
  2. Exact Signed & Continuous Diagonal Gauge Rescaling:
       - SwiGLU (`activation="silu"|"swiglu"`): exact signed diagonal gauge on `(W_u, W_d)`:
           `(W_u, W_d) -> (D_e W_u, W_d D_e^{-1})` for ANY nonzero `d_i = s_i * r_i` (`s_i in {+-1}`,
           `r_i > 0`), leaving non-homogeneous `SiLU(W_g x)` untouched for exact 0.0 error!
       - ReGLU (`activation="reglu"`): exact positive `(D_e W_g, D_e^{-1} W_u)` (`d_i > 0`) PLUS
         exact signed `(W_u, W_d)` gauge!
       - Bilinear (`activation="bilinear"|"linear"`): exact signed `(D_e W_g, D_e^{-1} W_u)` PLUS
         exact signed `(W_u, W_d)` gauge!
  3. Two Optimal-Transport Consensus Solvers + O(1)-Expert Streaming API:
       - `align_moe_experts_hungarian`: Exact Jonker-Volgenant / Hungarian Linear Assignment
         iterative Frechet consensus alignment over joint neuron vectors `[w_{g,i}; w_{u,i}; w_{d,:,i}]`
         with optional activation-weighted full-Hessian / diagonal Fisher features and exact
         hyperoctahedral sign-invariant cost matching. Guaranteed monotone objective descent!
       - `align_moe_experts_sinkhorn`: Numerically stabilized log-domain Entropic Sinkhorn-Knopp
         Optimal Transport (dense for `d_ff <= max_dense_dim`, exact memory-bounded tiled Sinkhorn
         for large `d_ff` up to `14336`) projected to exact permutation matrices via hybrid/Hungarian/
         greedy rounding.
       - `align_moe_layer_inplace`: Drop-in production API for `scripts/stream_compress_hf_model.py`
         mutating `(gate_stack, up_stack, down_stack)` in-place with monotone variance guard.
       - `fit_moe_expert_permutations_streaming`: O(1)-expert RAM streaming solver returning exact
         `(E, d_ff)` permutation tables for 397B/671B MoEs.
  4. Cross-Layer FFN, GQA/MHA Attention Head (Wreath Product `S_{n_kv} wr S_g` + Value/Out
     Channel Permutations, RoPE-Exact!), and 4D MoE Cube Aligners for Wave 14A Lie-Transport
     and Wave 19A Fractal 3D Cube Compression.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

VERSION = "wave31a-optimal-transport-expert-aligner-v1"
SUPPORTED_METHODS: tuple[str, ...] = ("auto", "hungarian", "sinkhorn")
SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("silu", "swiglu", "reglu", "bilinear", "linear", "relu")
SUPPORTED_ROUNDING: tuple[str, ...] = ("hybrid", "hungarian", "greedy")
SUPPORTED_INIT_MODES: tuple[str, ...] = ("medoid", "first")
SUPPORTED_CROSS_LAYER_REFS: tuple[str, ...] = ("chain", "consensus")


# =============================================================================
# 1. Pure-NumPy Permutation Group & Metrics Utilities (ZERO torch/scipy import!)
# =============================================================================


def validate_permutation(perm: Any, n: int | None = None) -> np.ndarray:
    """Validate that `perm` is an exact 1D integer bijection of `0..n-1` and return `int64` array."""
    arr = np.asarray(perm)
    if arr.ndim != 1:
        raise ValueError(f"Permutation must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Permutation must have integer dtype, got {arr.dtype}")
    arr_i64 = arr.astype(np.int64, copy=False)
    size = int(arr_i64.size)
    if n is not None and size != int(n):
        raise ValueError(f"Expected permutation of length {int(n)}, got {size}")
    if size == 0:
        return arr_i64
    if int(arr_i64.min()) < 0 or int(arr_i64.max()) >= size:
        raise ValueError(
            f"Permutation entries out of range [0, {size - 1}]: "
            f"min={int(arr_i64.min())}, max={int(arr_i64.max())}"
        )
    seen = np.zeros(size, dtype=np.uint8)
    seen[arr_i64] = 1
    if int(seen.sum()) != size:
        raise ValueError(f"Permutation contains duplicate entries (unique={int(seen.sum())} != {size})")
    return arr_i64


def invert_permutation(perm: Any) -> np.ndarray:
    """Return exact inverse permutation `inv` such that `inv[perm] == arange(n)`."""
    p = validate_permutation(perm)
    inv = np.empty_like(p)
    inv[p] = np.arange(p.size, dtype=np.int64)
    return inv


def compose_permutations(perm_outer: Any, perm_inner: Any) -> np.ndarray:
    """Return exact composition `c` such that `v[c] == (v[perm_inner])[perm_outer]`."""
    p_out = validate_permutation(perm_outer)
    p_in = validate_permutation(perm_inner, n=int(p_out.size))
    return p_in[p_out]


def apply_swiglu_symmetry_numpy(
    w_gate: np.ndarray | None,
    w_up: np.ndarray,
    w_down: np.ndarray,
    perm: Any,
    *,
    signs: np.ndarray | None = None,
    up_down_scales: np.ndarray | None = None,
    gate_up_scales: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Pure-NumPy exact symmetry application on one expert `(W_g, W_u, W_d)` (zero torch/scipy!).

    Convention:
      - `w_gate`: `(d_ff, d_model)` or `None`
      - `w_up`:   `(d_ff, d_model)`
      - `w_down`: `(d_model, d_ff)`
      - `perm`:   `(d_ff,)` bijection such that `W_g_new = W_g[perm, :]`, `W_u_new = W_u[perm, :]`,
                  `W_d_new = W_d[:, perm]` (equivalently `Pi W_g`, `Pi W_u`, `W_d Pi^T`).
      - `signs`:  optional `(d_ff,)` in `{-1, +1}` applied post-permutation to `(W_u, W_d)`.
      - `up_down_scales`: optional `(d_ff,)` nonzero scales applied post-permutation as
                  `W_u *= s`, `W_d /= s`.
      - `gate_up_scales`: optional `(d_ff,)` nonzero scales applied post-permutation as
                  `W_g *= g_s`, `W_u /= g_s` (exact only for homogeneous activations like ReGLU/bilinear).
    """
    u_arr = np.asarray(w_up)
    d_arr = np.asarray(w_down)
    if u_arr.ndim != 2 or d_arr.ndim != 2:
        raise ValueError(f"Expected 2D up/down arrays, got up={u_arr.shape}, down={d_arr.shape}")
    d_ff, d_model = int(u_arr.shape[0]), int(u_arr.shape[1])
    if d_arr.shape != (d_model, d_ff):
        raise ValueError(f"Shape mismatch: up={u_arr.shape}, down={d_arr.shape}, expected down=({d_model}, {d_ff})")
    g_arr: np.ndarray | None = None
    if w_gate is not None:
        g_arr = np.asarray(w_gate)
        if g_arr.shape != (d_ff, d_model):
            raise ValueError(f"Shape mismatch: gate={g_arr.shape}, expected ({d_ff}, {d_model})")

    p = validate_permutation(perm, n=d_ff)
    g_new = np.ascontiguousarray(g_arr[p, :]) if g_arr is not None else None
    u_new = np.ascontiguousarray(u_arr[p, :])
    d_new = np.ascontiguousarray(d_arr[:, p])

    if signs is not None or up_down_scales is not None or gate_up_scales is not None:
        u_f = u_new.astype(np.float64, copy=True)
        d_f = d_new.astype(np.float64, copy=True)
        g_f = g_new.astype(np.float64, copy=True) if g_new is not None else None

        if signs is not None:
            s_vec = np.asarray(signs, dtype=np.float64).reshape(-1)
            if s_vec.size != d_ff or not np.all(np.isin(s_vec, (-1.0, 1.0))):
                raise ValueError("signs must be length d_ff with entries strictly in {-1, +1}")
            u_f *= s_vec[:, None]
            d_f *= s_vec[None, :]

        if up_down_scales is not None:
            r_vec = np.asarray(up_down_scales, dtype=np.float64).reshape(-1)
            if r_vec.size != d_ff or not np.all(np.isfinite(r_vec)) or np.any(r_vec == 0.0):
                raise ValueError("up_down_scales must be finite, nonzero, and length d_ff")
            u_f *= r_vec[:, None]
            d_f /= r_vec[None, :]

        if gate_up_scales is not None:
            if g_f is None:
                raise ValueError("gate_up_scales cannot be applied when w_gate is None")
            gr_vec = np.asarray(gate_up_scales, dtype=np.float64).reshape(-1)
            if gr_vec.size != d_ff or not np.all(np.isfinite(gr_vec)) or np.any(gr_vec == 0.0):
                raise ValueError("gate_up_scales must be finite, nonzero, and length d_ff")
            g_f *= gr_vec[:, None]
            u_f /= gr_vec[:, None]

        u_new = u_f.astype(u_arr.dtype, copy=False)
        d_new = d_f.astype(d_arr.dtype, copy=False)
        if g_f is not None and g_arr is not None:
            g_new = g_f.astype(g_arr.dtype, copy=False)

    return g_new, u_new, d_new


def _fixed_grid_entropy_bits(values_1d: np.ndarray, bin_step: float) -> float:
    """Compute exact Shannon entropy (bits/symbol) of `values_1d` quantized onto a fixed uniform grid."""
    step = float(bin_step)
    if values_1d.size == 0 or not math.isfinite(step) or step <= 1e-12:
        return 0.0
    q = np.rint(values_1d / step).astype(np.int64)
    _, counts = np.unique(q, return_counts=True)
    probs = counts.astype(np.float64) / float(q.size)
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_cross_expert_stats_numpy(
    gate_stack: np.ndarray | None,
    up_stack: np.ndarray,
    down_stack: np.ndarray,
    *,
    entropy_bin_step: float | None = None,
) -> dict[str, float]:
    """Pure-NumPy cross-expert residual variance, Frobenius norm, cosine, and fixed-grid entropy."""
    u = np.asarray(up_stack, dtype=np.float64)
    d = np.asarray(down_stack, dtype=np.float64)
    if u.ndim != 3 or d.ndim != 3:
        raise ValueError(f"Expected 3D stacks, got up={u.shape}, down={d.shape}")
    n_exp = int(u.shape[0])
    parts: list[np.ndarray] = []
    if gate_stack is not None:
        g = np.asarray(gate_stack, dtype=np.float64)
        if g.shape != u.shape:
            raise ValueError(f"gate_stack shape {g.shape} != up_stack shape {u.shape}")
        parts.append(g.reshape(n_exp, -1))
    parts.append(u.reshape(n_exp, -1))
    parts.append(np.swapaxes(d, 1, 2).reshape(n_exp, -1))
    flat = np.concatenate(parts, axis=1)  # (E, P)

    mean_vec = flat.mean(axis=0, keepdims=True)
    resid = flat - mean_vec
    res_var = float(np.mean(resid * resid))
    res_norm = float(np.linalg.norm(resid))
    total_norm = float(np.linalg.norm(flat))

    # Mean pairwise cosine across experts (via normalized Gram matrix)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    unit = flat / safe_norms
    if n_exp > 1:
        gram = unit @ unit.T
        off_sum = float(np.sum(gram) - np.trace(gram))
        mean_cos = off_sum / float(n_exp * (n_exp - 1))
    else:
        mean_cos = 1.0

    step = float(entropy_bin_step) if entropy_bin_step is not None else max(1e-6, math.sqrt(max(res_var, 1e-12)) / 16.0)
    ent_bits = _fixed_grid_entropy_bits(resid.reshape(-1), step)
    return {
        "residual_var": res_var,
        "residual_norm": res_norm,
        "total_norm": total_norm,
        "relative_residual_norm": res_norm / max(total_norm, 1e-12),
        "mean_expert_cosine": mean_cos,
        "residual_entropy_bits": ent_bits,
        "entropy_bin_step": step,
    }


# =============================================================================
# 2. Structured Result Dataclasses
# =============================================================================


@dataclass
class AlignmentResult:
    """Comprehensive diagnostic and exact symmetry payload from MoE expert alignment."""

    method_used: str
    activation: str
    num_experts: int
    d_ff: int
    d_model: int
    permutations: np.ndarray                     # (E, d_ff) int64 exact bijections
    signs: np.ndarray | None                     # (E, d_ff) int8 in {-1, +1} or None
    up_down_scales: np.ndarray | None            # (E, d_ff) float32 or None
    gate_up_scales: np.ndarray | None            # (E, d_ff) float32 or None (NEVER set for SiLU/SwiGLU)
    residual_var_before: float
    residual_var_after: float
    residual_norm_before: float
    residual_norm_after: float
    variance_reduction_ratio: float
    residual_norm_reduction_pct: float
    mean_expert_cosine_before: float
    mean_expert_cosine_after: float
    residual_entropy_bits_before: float
    residual_entropy_bits_after: float
    objective_history: list[float]
    iterations: int
    converged: bool
    sinkhorn_max_marginal_err: float | None
    max_functional_err: float | None
    elapsed_ms: float
    extra_storage_bytes: int = 0
    extra_runtime_ops: int = 0

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return clean JSON-serializable summary ready for `helix_compression_manifest.json`."""
        return {
            "version": VERSION,
            "method_used": self.method_used,
            "activation": self.activation,
            "num_experts": int(self.num_experts),
            "d_ff": int(self.d_ff),
            "d_model": int(self.d_model),
            "sign_symmetry_used": self.signs is not None,
            "diagonal_rescale_used": (self.up_down_scales is not None or self.gate_up_scales is not None),
            "residual_var_before": round(float(self.residual_var_before), 8),
            "residual_var_after": round(float(self.residual_var_after), 8),
            "residual_norm_before": round(float(self.residual_norm_before), 6),
            "residual_norm_after": round(float(self.residual_norm_after), 6),
            "variance_reduction_ratio": round(float(self.variance_reduction_ratio), 6),
            "residual_norm_reduction_pct": round(float(self.residual_norm_reduction_pct), 4),
            "mean_expert_cosine_before": round(float(self.mean_expert_cosine_before), 6),
            "mean_expert_cosine_after": round(float(self.mean_expert_cosine_after), 6),
            "residual_entropy_bits_before": round(float(self.residual_entropy_bits_before), 6),
            "residual_entropy_bits_after": round(float(self.residual_entropy_bits_after), 6),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "sinkhorn_max_marginal_err": (
                round(float(self.sinkhorn_max_marginal_err), 8)
                if self.sinkhorn_max_marginal_err is not None
                else None
            ),
            "max_functional_err": (
                float(self.max_functional_err) if self.max_functional_err is not None else None
            ),
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "extra_storage_bytes": int(self.extra_storage_bytes),
            "extra_runtime_ops": int(self.extra_runtime_ops),
        }


@dataclass
class CrossLayerFFNAlignmentResult:
    """Result payload for cross-layer FFN neuron permutation alignment."""

    method_used: str
    reference_mode: str
    activation: str
    num_layers: int
    d_ff: int
    d_model: int
    permutations: np.ndarray                     # (L, d_ff) int64
    signs: np.ndarray | None                     # (L, d_ff) int8
    up_down_scales: np.ndarray | None            # (L, d_ff) float32
    adjacent_cosine_before: float
    adjacent_cosine_after: float
    adjacent_diff_norm_before: float
    adjacent_diff_norm_after: float
    cross_layer_var_before: float
    cross_layer_var_after: float
    elapsed_ms: float
    extra_storage_bytes: int = 0
    extra_runtime_ops: int = 0


@dataclass
class CrossLayerAttentionAlignmentResult:
    """Result payload for exact cross-layer MHA/GQA attention head & V/O channel alignment."""

    reference_mode: str
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    d_model: int
    kv_head_permutations: np.ndarray             # (L, num_kv_heads) int64
    q_head_permutations: np.ndarray              # (L, num_q_heads) int64
    vo_channel_permutations: np.ndarray | None   # (L, num_kv_heads, head_dim) int64
    adjacent_cosine_before: float
    adjacent_cosine_after: float
    adjacent_diff_norm_before: float
    adjacent_diff_norm_after: float
    elapsed_ms: float
    extra_storage_bytes: int = 0
    extra_runtime_ops: int = 0


# =============================================================================
# 3. Exact PyTorch Symmetry Operators & Functional Invariance Verification
# =============================================================================


def _normalize_activation(activation: str) -> str:
    act = str(activation).strip().lower()
    if act not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported activation {activation!r}; expected one of {SUPPORTED_ACTIVATIONS}")
    return act


def _validate_moe_stacks(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
) -> tuple[Any, Any, Any, int, int, int]:
    """Validate 3D MoE tensor shapes `(E, d_ff, d_model)` and `(E, d_model, d_ff)`."""
    import torch

    if not isinstance(up_stack, torch.Tensor) or not isinstance(down_stack, torch.Tensor):
        raise TypeError("up_stack and down_stack must be torch.Tensor instances")
    if up_stack.ndim != 3 or down_stack.ndim != 3:
        raise ValueError(
            f"Expected 3D MoE stacks (E, d_ff, d_model) and (E, d_model, d_ff), "
            f"got up={tuple(up_stack.shape)}, down={tuple(down_stack.shape)}"
        )
    n_exp, d_ff, d_model = int(up_stack.shape[0]), int(up_stack.shape[1]), int(up_stack.shape[2])
    if n_exp < 1 or d_ff < 1 or d_model < 1:
        raise ValueError(f"Dimensions must be >= 1, got E={n_exp}, d_ff={d_ff}, d_model={d_model}")
    if tuple(down_stack.shape) != (n_exp, d_model, d_ff):
        raise ValueError(
            f"down_stack shape {tuple(down_stack.shape)} does not match expected ({n_exp}, {d_model}, {d_ff})"
        )
    if gate_stack is not None:
        if not isinstance(gate_stack, torch.Tensor):
            raise TypeError("gate_stack must be a torch.Tensor or None")
        if tuple(gate_stack.shape) != (n_exp, d_ff, d_model):
            raise ValueError(
                f"gate_stack shape {tuple(gate_stack.shape)} does not match expected ({n_exp}, {d_ff}, {d_model})"
            )
    return gate_stack, up_stack, down_stack, n_exp, d_ff, d_model


def apply_swiglu_symmetry(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    perm: Any,
    *,
    signs: Any | None = None,
    up_down_scales: Any | None = None,
    gate_up_scales: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Apply exact permutation + optional sign/diagonal gauge to a single expert `(W_g, W_u, W_d)`.

    Returns fresh contiguous tensors with identical dtype, device, and shape as inputs.
    """
    import torch

    d_ff = int(w_up.shape[0])
    p_np = validate_permutation(perm, n=d_ff)
    dev = w_up.device
    idx = torch.as_tensor(p_np, dtype=torch.long, device=dev)

    g_new = w_gate.index_select(0, idx).contiguous() if w_gate is not None else None
    u_new = w_up.index_select(0, idx).contiguous()
    d_new = w_down.index_select(1, idx).contiguous()

    if signs is None and up_down_scales is None and gate_up_scales is None:
        return g_new, u_new, d_new

    u_dtype = w_up.dtype
    d_dtype = w_down.dtype
    g_dtype = w_gate.dtype if w_gate is not None else None
    work_dtype = torch.float64 if u_dtype == torch.float64 else torch.float32

    u_w = u_new.to(work_dtype)
    d_w = d_new.to(work_dtype)
    g_w = g_new.to(work_dtype) if g_new is not None else None

    if signs is not None:
        s_t = torch.as_tensor(signs, dtype=work_dtype, device=dev).reshape(-1)
        if int(s_t.numel()) != d_ff:
            raise ValueError(f"signs length {int(s_t.numel())} != d_ff {d_ff}")
        if not bool(((s_t == 1.0) | (s_t == -1.0)).all().item()):
            raise ValueError("signs must contain only -1 and +1")
        u_w = u_w * s_t.unsqueeze(1)
        d_w = d_w * s_t.unsqueeze(0)

    if up_down_scales is not None:
        r_t = torch.as_tensor(up_down_scales, dtype=work_dtype, device=dev).reshape(-1)
        if int(r_t.numel()) != d_ff or not bool(torch.isfinite(r_t).all().item()) or bool((r_t == 0).any().item()):
            raise ValueError("up_down_scales must be finite, nonzero, and length d_ff")
        u_w = u_w * r_t.unsqueeze(1)
        d_w = d_w / r_t.unsqueeze(0)

    if gate_up_scales is not None:
        if g_w is None:
            raise ValueError("gate_up_scales cannot be applied when w_gate is None")
        gr_t = torch.as_tensor(gate_up_scales, dtype=work_dtype, device=dev).reshape(-1)
        if int(gr_t.numel()) != d_ff or not bool(torch.isfinite(gr_t).all().item()) or bool((gr_t == 0).any().item()):
            raise ValueError("gate_up_scales must be finite, nonzero, and length d_ff")
        g_w = g_w * gr_t.unsqueeze(1)
        u_w = u_w / gr_t.unsqueeze(1)

    u_out = u_w.to(u_dtype).contiguous()
    d_out = d_w.to(d_dtype).contiguous()
    g_out = g_w.to(g_dtype).contiguous() if (g_w is not None and g_dtype is not None) else None
    return g_out, u_out, d_out


def apply_swiglu_symmetry_inplace(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    perm: Any,
    *,
    signs: Any | None = None,
    up_down_scales: Any | None = None,
    gate_up_scales: Any | None = None,
) -> None:
    """In-place exact symmetry application on one expert `(W_g, W_u, W_d)` preserving dtype & device."""
    g_new, u_new, d_new = apply_swiglu_symmetry(
        w_gate,
        w_up,
        w_down,
        perm,
        signs=signs,
        up_down_scales=up_down_scales,
        gate_up_scales=gate_up_scales,
    )
    if w_gate is not None and g_new is not None:
        w_gate.copy_(g_new)
    w_up.copy_(u_new)
    w_down.copy_(d_new)


def swiglu_forward(
    x: Any,
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    *,
    activation: str = "silu",
) -> Any:
    """Evaluate exact SwiGLU / ReGLU / Bilinear / ReLU expert forward pass `y(x)`."""
    import torch.nn.functional as F

    act = _normalize_activation(activation)
    if w_gate is None:
        h = F.linear(x, w_up)
        if act == "relu":
            h = F.relu(h)
        elif act in ("silu", "swiglu"):
            h = F.silu(h)
        return F.linear(h, w_down)

    g = F.linear(x, w_gate)
    u = F.linear(x, w_up)
    if act in ("silu", "swiglu"):
        h = F.silu(g) * u
    elif act == "reglu":
        h = F.relu(g) * u
    elif act in ("bilinear", "linear"):
        h = g * u
    elif act == "relu":
        h = F.relu(g) * u
    else:
        raise ValueError(f"Unsupported activation {activation!r}")
    return F.linear(h, w_down)


def moe_swiglu_forward(
    x: Any,
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    router_weight: Any,
    *,
    top_k: int = 2,
    activation: str = "silu",
) -> Any:
    """Evaluate a real Top-K routed SwiGLU MoE block `sum_{e in topk} p_e(x) * Expert_e(x)`."""
    import torch
    import torch.nn.functional as F

    _, _, _, n_exp, _, _ = _validate_moe_stacks(gate_stack, up_stack, down_stack)
    k = max(1, min(int(top_k), n_exp))
    logits = F.linear(x, router_weight)  # (..., E)
    top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
    probs = F.softmax(top_vals, dim=-1)

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    top_idx_2d = top_idx.reshape(-1, k)
    probs_2d = probs.reshape(-1, k)
    out = torch.zeros_like(x_2d)

    for e in range(n_exp):
        mask = top_idx_2d == e
        if not bool(mask.any().item()):
            continue
        tok_ids, slot_ids = torch.where(mask)
        x_e = x_2d.index_select(0, tok_ids)
        w_g = gate_stack[e] if gate_stack is not None else None
        y_e = swiglu_forward(x_e, w_g, up_stack[e], down_stack[e], activation=activation)
        w_prob = probs_2d[tok_ids, slot_ids].unsqueeze(-1)
        out.index_add_(0, tok_ids, y_e * w_prob)
    return out.reshape(orig_shape)


def verify_swiglu_functional_invariance(
    orig_triple: tuple[Any, Any, Any],
    aligned_triple: tuple[Any, Any, Any],
    *,
    x_probe: Any | None = None,
    activation: str = "silu",
    seed: int = 2026,
) -> dict[str, float]:
    """Verify exact functional invariance across all experts before vs after alignment."""
    import torch
    import torch.nn.functional as F

    g0, u0, d0, n_exp, _, d_model = _validate_moe_stacks(*orig_triple)
    g1, u1, d1, n_exp1, _, d_model1 = _validate_moe_stacks(*aligned_triple)
    if n_exp != n_exp1 or d_model != d_model1:
        raise ValueError("Original and aligned triples must share identical shapes")

    dev = u0.device
    eval_dtype = torch.float64 if u0.dtype == torch.float64 else torch.float32
    if x_probe is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x_p = torch.randn((16, d_model), generator=gen, dtype=eval_dtype).to(dev)
    else:
        x_p = x_probe.detach().to(device=dev, dtype=eval_dtype).reshape(-1, d_model)

    max_abs = 0.0
    diff_sq = 0.0
    ref_sq = 0.0
    cos_min = 1.0
    for e in range(n_exp):
        y_ref = swiglu_forward(
            x_p,
            g0[e].to(eval_dtype) if g0 is not None else None,
            u0[e].to(eval_dtype),
            d0[e].to(eval_dtype),
            activation=activation,
        )
        y_aln = swiglu_forward(
            x_p,
            g1[e].to(eval_dtype) if g1 is not None else None,
            u1[e].to(eval_dtype),
            d1[e].to(eval_dtype),
            activation=activation,
        )
        diff = y_aln - y_ref
        e_max = float(diff.abs().max().item())
        if e_max > max_abs:
            max_abs = e_max
        diff_sq += float(diff.pow(2).sum().item())
        ref_sq += float(y_ref.pow(2).sum().item())
        e_cos = float(F.cosine_similarity(y_ref.reshape(1, -1), y_aln.reshape(1, -1)).item())
        if e_cos < cos_min:
            cos_min = e_cos

    return {
        "max_abs_err": max_abs,
        "rel_l2_err": math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12),
        "min_expert_output_cosine": cos_min,
    }


# =============================================================================
# 4. Activation-Weighted Fisher Feature Context & Pairwise Cost Engine
# =============================================================================


@dataclass
class _FisherContext:
    """Precomputed Fisher / Hessian feature projection operators in float32."""

    in_diag_sqrt: Any | None       # (d_model,) or None
    out_diag_sqrt: Any | None      # (d_model,) or None
    act_proj_t: Any | None         # (d_model, r_act) such that (W @ act_proj_t) gives empirical Fisher coords
    act_weight: float              # sqrt(1 - fisher_damp)
    id_weight: float               # sqrt(fisher_damp)


def _prepare_fisher_context(
    d_model: int,
    *,
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    device: Any = None,
) -> _FisherContext:
    """Build exact damped empirical-Hessian / diagonal-Fisher feature metric."""
    import torch

    damp = float(fisher_damp)
    if not (0.0 <= damp <= 1.0):
        raise ValueError(f"fisher_damp must be in [0.0, 1.0], got {fisher_damp}")

    in_diag_sqrt = None
    if fisher_in is not None:
        fi = torch.as_tensor(fisher_in, dtype=torch.float32, device=device).reshape(-1)
        if int(fi.numel()) != d_model:
            raise ValueError(f"fisher_in length {int(fi.numel())} != d_model {d_model}")
        if bool((fi < 0).any().item()):
            raise ValueError("fisher_in entries must be nonnegative")
        mean_fi = float(fi.mean().item())
        if mean_fi > 1e-12:
            fi_norm = (1.0 - damp) * (fi / mean_fi) + damp
            in_diag_sqrt = fi_norm.clamp_min(1e-8).sqrt().contiguous()

    out_diag_sqrt = None
    if fisher_out is not None:
        fo = torch.as_tensor(fisher_out, dtype=torch.float32, device=device).reshape(-1)
        if int(fo.numel()) != d_model:
            raise ValueError(f"fisher_out length {int(fo.numel())} != d_model {d_model}")
        if bool((fo < 0).any().item()):
            raise ValueError("fisher_out entries must be nonnegative")
        mean_fo = float(fo.mean().item())
        if mean_fo > 1e-12:
            fo_norm = (1.0 - damp) * (fo / mean_fo) + damp
            out_diag_sqrt = fo_norm.clamp_min(1e-8).sqrt().contiguous()

    act_proj_t = None
    act_weight = 0.0
    id_weight = 1.0
    if activations is not None:
        x_a = torch.as_tensor(activations, dtype=torch.float32, device=device).reshape(-1, d_model)
        n_tok = int(x_a.shape[0])
        if n_tok < 1:
            raise ValueError("activations must contain at least 1 token row")
        # Normalize so trace(H_in) / d_model == 1.0 (exact isotropic scale compatibility with damp * I)
        mean_sq = float(x_a.pow(2).mean().item())
        if mean_sq > 1e-12:
            scale = 1.0 / math.sqrt(mean_sq * float(n_tok))
            x_scaled = x_a * scale  # X_scaled^T X_scaled has average diagonal == 1.0
            if n_tok > d_model:
                # Reduce via thin SVD to at most d_model columns: V * S has identical Gram matrix!
                _, s_vals, vh = torch.linalg.svd(x_scaled, full_matrices=False)
                act_proj_t = (vh.t() * s_vals.unsqueeze(0)).contiguous()
            else:
                act_proj_t = x_scaled.t().contiguous()  # (d_model, n_tok)
            act_weight = math.sqrt(max(0.0, 1.0 - damp))
            id_weight = math.sqrt(max(0.0, damp))

    return _FisherContext(
        in_diag_sqrt=in_diag_sqrt,
        out_diag_sqrt=out_diag_sqrt,
        act_proj_t=act_proj_t,
        act_weight=act_weight,
        id_weight=id_weight,
    )


def _featurize_single_expert(
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    *,
    fisher_ctx: _FisherContext,
    proj_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[Any | None, Any, Any]:
    """Build per-neuron feature matrices `(f_gate, f_up, f_down)` in FP32 of shape `(d_ff, d_feat)`."""
    import torch

    wg_s = math.sqrt(max(0.0, float(proj_weights[0])))
    wu_s = math.sqrt(max(0.0, float(proj_weights[1])))
    wd_s = math.sqrt(max(0.0, float(proj_weights[2])))

    def _map_in(mat: Any, scale_w: float) -> Any:
        m = mat.detach().to(torch.float32)
        if fisher_ctx.in_diag_sqrt is not None:
            m = m * fisher_ctx.in_diag_sqrt.unsqueeze(0)
        if fisher_ctx.act_proj_t is not None:
            proj = (m @ fisher_ctx.act_proj_t) * fisher_ctx.act_weight
            if fisher_ctx.id_weight > 0.0:
                m = torch.cat((proj, m * fisher_ctx.id_weight), dim=1)
            else:
                m = proj
        return (m * scale_w).contiguous()

    f_gate = _map_in(w_gate, wg_s) if w_gate is not None else None
    f_up = _map_in(w_up, wu_s)

    d_mat = w_down.detach().to(torch.float32)  # (d_model, d_ff)
    if fisher_ctx.out_diag_sqrt is not None:
        d_mat = d_mat * fisher_ctx.out_diag_sqrt.unsqueeze(1)
    f_down = (d_mat.t() * wd_s).contiguous()  # (d_ff, d_model)
    return f_gate, f_up, f_down


def _compute_pairwise_cost_matrix(
    tpl_g: Any | None,
    tpl_u: Any,
    tpl_d: Any,
    exp_g: Any | None,
    exp_u: Any,
    exp_d: Any,
    *,
    sign_symmetry: bool = False,
) -> tuple[Any, Any | None]:
    """Compute exact `(d_ff, d_ff)` squared-distance cost matrix `C[i, j]` matching template `i` to expert `j`.

    When `sign_symmetry=True`, computes exact hyperoctahedral sign-invariant SwiGLU cost:
      `C[i, j] = ||tpl_i||^2 + ||exp_j||^2 - 2 * (<tpl_g_i, exp_g_j> + |<tpl_u_i, exp_u_j> + <tpl_d_i, exp_d_j>|)`
    and also returns `bilinear_dot[i, j] = <tpl_u_i, exp_u_j> + <tpl_d_i, exp_d_j>` so optimal signs
    are read off directly as `sign(bilinear_dot[i, perm[i]])`.
    """
    import torch

    tpl_sq = tpl_u.pow(2).sum(dim=1) + tpl_d.pow(2).sum(dim=1)
    exp_sq = exp_u.pow(2).sum(dim=1) + exp_d.pow(2).sum(dim=1)
    bilinear_dot = (tpl_u @ exp_u.t()) + (tpl_d @ exp_d.t())

    if tpl_g is not None and exp_g is not None:
        tpl_sq = tpl_sq + tpl_g.pow(2).sum(dim=1)
        exp_sq = exp_sq + exp_g.pow(2).sum(dim=1)
        gate_dot = tpl_g @ exp_g.t()
    else:
        gate_dot = None

    if sign_symmetry:
        cross = bilinear_dot.abs() if gate_dot is None else (gate_dot + bilinear_dot.abs())
        cost = (tpl_sq.unsqueeze(1) + exp_sq.unsqueeze(0) - 2.0 * cross).clamp_min(0.0)
        return cost, bilinear_dot

    cross = bilinear_dot if gate_dot is None else (gate_dot + bilinear_dot)
    cost = (tpl_sq.unsqueeze(1) + exp_sq.unsqueeze(0) - 2.0 * cross).clamp_min(0.0)
    return cost, None


# =============================================================================
# 5. Exact Diagonal Gauge & Sign-Symmetry Optimization
# =============================================================================


def canonicalize_diagonal_gauge(
    u_mat: Any,
    v_mat: Any,
    *,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
) -> tuple[Any, Any, Any]:
    """AM-GM norm balancing `(r_i u_i, r_i^{-1} v_i)` minimizing `||r u||^2 + ||r^{-1} v||^2`.

    Input shapes: `u_mat: (d_ff, d_1)`, `v_mat: (d_ff, d_2)` (e.g. `W_u` and `W_d^T`, or `W_g` and `W_u`).
    Returns `(u_balanced, v_balanced, scales)` where `scales` has shape `(d_ff,)` in `[min_scale, max_scale]`.
    """
    import torch

    lo = float(min_scale)
    hi = float(max_scale)
    if not (0.0 < lo <= 1.0 <= hi):
        raise ValueError(f"Expected 0 < min_scale <= 1.0 <= max_scale, got ({lo}, {hi})")
    u_f = u_mat.detach().to(torch.float32)
    v_f = v_mat.detach().to(torch.float32)
    u_norm = u_f.norm(dim=1)
    v_norm = v_f.norm(dim=1)
    valid = (u_norm > 1e-8) & (v_norm > 1e-8)
    ratio = torch.where(valid, (v_norm / u_norm.clamp_min(1e-8)).sqrt(), torch.ones_like(u_norm))
    r = ratio.clamp(lo, hi)
    return (u_f * r.unsqueeze(1)).contiguous(), (v_f / r.unsqueeze(1)).contiguous(), r


def fit_exact_diagonal_gauge(
    u_mat: Any,
    v_mat: Any,
    u_tpl: Any,
    v_tpl: Any,
    *,
    allow_sign: bool = True,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    newton_iters: int = 8,
) -> tuple[Any, Any]:
    """Solve exact per-neuron signed diagonal gauge minimizing `||s r u - u_tpl||^2 + ||s r^{-1} v - v_tpl||^2`.

    Uses safeguarded vectorized quartic Newton iterations on `a r^4 - b r^3 + e r - c = 0` for each
    allowed sign `s in {+1, -1}` (or `{+1}` when `allow_sign=False`) and guarantees monotone
    improvement over identity gauge `(s=1, r=1)`.
    Returns `(signs_i8, scales_f32)` of shape `(d_ff,)`.
    """
    import torch

    lo = float(min_scale)
    hi = float(max_scale)
    if not (0.0 < lo <= 1.0 <= hi):
        raise ValueError(f"Expected 0 < min_scale <= 1.0 <= max_scale, got ({lo}, {hi})")

    u64 = u_mat.detach().to(torch.float64)
    v64 = v_mat.detach().to(torch.float64)
    ut64 = u_tpl.detach().to(torch.float64)
    vt64 = v_tpl.detach().to(torch.float64)
    dev = u64.device
    d_ff = int(u64.shape[0])

    a = u64.pow(2).sum(dim=1)        # ||u||^2
    c = v64.pow(2).sum(dim=1)        # ||v||^2
    b_raw = (u64 * ut64).sum(dim=1)  # <u, u_tpl>
    e_raw = (v64 * vt64).sum(dim=1)  # <v, v_tpl>

    def _obj(r: Any, b: Any, e: Any) -> Any:
        return a * (r * r) - 2.0 * b * r + c / (r * r) - 2.0 * e / r

    def _solve_positive_r(b: Any, e: Any) -> tuple[Any, Any]:
        # Candidate grid includes identity, AM-GM norm match, and Newton-refined root
        u_n = a.clamp_min(1e-12).sqrt()
        v_n = c.clamp_min(1e-12).sqrt()
        ut_n = ut64.pow(2).sum(dim=1).clamp_min(1e-12).sqrt()
        vt_n = vt64.pow(2).sum(dim=1).clamp_min(1e-12).sqrt()
        r_init = ((v_n * ut_n) / (u_n * vt_n).clamp_min(1e-12)).sqrt().clamp(lo, hi)

        r = r_init.clone()
        active = (a > 1e-12) & (c > 1e-12)
        for _ in range(max(1, int(newton_iters))):
            f_val = a * (r ** 4) - b * (r ** 3) + e * r - c
            df_val = 4.0 * a * (r ** 3) - 3.0 * b * (r ** 2) + e
            safe_df = torch.where(df_val.abs() > 1e-12, df_val, torch.ones_like(df_val))
            step = torch.where(active & (df_val.abs() > 1e-12), f_val / safe_df, torch.zeros_like(r))
            r_cand = (r - step).clamp(lo, hi)
            better = _obj(r_cand, b, e) < _obj(r, b, e)
            r = torch.where(better, r_cand, r)

        # Safeguard against identity r=1 and endpoints lo, hi
        best_r = torch.ones((d_ff,), dtype=torch.float64, device=dev)
        best_val = _obj(best_r, b, e)
        for cand in (r, r_init, torch.full_like(r, lo), torch.full_like(r, hi)):
            val = _obj(cand, b, e)
            imp = val < best_val
            best_val = torch.where(imp, val, best_val)
            best_r = torch.where(imp, cand, best_r)
        return best_r, best_val

    r_pos, val_pos = _solve_positive_r(b_raw, e_raw)
    if not allow_sign:
        signs_out = torch.ones((d_ff,), dtype=torch.int8, device=dev)
        return signs_out, r_pos.to(torch.float32)

    r_neg, val_neg = _solve_positive_r(-b_raw, -e_raw)
    use_neg = val_neg < val_pos
    signs_out = torch.where(
        use_neg,
        torch.full((d_ff,), -1, dtype=torch.int8, device=dev),
        torch.ones((d_ff,), dtype=torch.int8, device=dev),
    )
    best_r = torch.where(use_neg, r_neg, r_pos).to(torch.float32)
    return signs_out, best_r


def align_diagonal_rescaling_symmetry(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    activation: str = "silu",
    allow_sign: bool = True,
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    max_iters: int = 3,
) -> tuple[tuple[Any, Any, Any], dict[str, Any]]:
    """Apply EXACT activation-respecting diagonal rescaling + sign symmetry across experts.

    Exact mathematical guarantees:
      - `activation in ("silu", "swiglu")`: ONLY rescales `(W_u, W_d) -> (D_e W_u, W_d D_e^{-1})`
        with signed `D_e` (NEVER scales `W_g` because `SiLU` is non-homogeneous!).
      - `activation == "reglu"`: rescales BOTH positive `(D_1 W_g, D_1^{-1} W_u)` (`d > 0`, exact
        for `ReLU`) AND signed `(D_2 W_u, W_d D_2^{-1})`.
      - `activation in ("bilinear", "linear")`: rescales BOTH signed `(D_1 W_g, D_1^{-1} W_u)` AND
        signed `(D_2 W_u, W_d D_2^{-1})`.
      - `activation == "relu"` (with `gate_stack=None`): positive `(D_e W_u, W_d D_e^{-1})` (`d > 0`).
    """
    import torch

    act = _normalize_activation(activation)
    g_in, u_in, d_in, n_exp, d_ff, _ = _validate_moe_stacks(gate_stack, up_stack, down_stack)
    dev = u_in.device

    g_cur = g_in.detach().to(torch.float32).clone() if g_in is not None else None
    u_cur = u_in.detach().to(torch.float32).clone()
    d_cur = d_in.detach().to(torch.float32).clone()

    cum_signs = torch.ones((n_exp, d_ff), dtype=torch.int8, device=dev)
    cum_ud_scales = torch.ones((n_exp, d_ff), dtype=torch.float32, device=dev)
    cum_gu_scales: Any | None = (
        torch.ones((n_exp, d_ff), dtype=torch.float32, device=dev)
        if (g_cur is not None and act in ("reglu", "bilinear", "linear"))
        else None
    )

    can_sign_ud = bool(allow_sign) and (act in ("silu", "swiglu", "reglu", "bilinear", "linear"))
    can_scale_gu = (g_cur is not None) and (act in ("reglu", "bilinear", "linear"))
    can_sign_gu = bool(allow_sign) and (act in ("bilinear", "linear"))

    for _ in range(max(1, int(max_iters))):
        # Stage A: exact (W_g, W_u) gauge where activation is homogeneous
        if can_scale_gu and g_cur is not None and cum_gu_scales is not None:
            g_tpl = g_cur.mean(dim=0)
            u_tpl = u_cur.mean(dim=0)
            for e in range(n_exp):
                s_gu, r_gu = fit_exact_diagonal_gauge(
                    g_cur[e],
                    u_cur[e],
                    g_tpl,
                    u_tpl,
                    allow_sign=can_sign_gu,
                    min_scale=min_scale,
                    max_scale=max_scale,
                )
                signed_r = s_gu.to(torch.float32) * r_gu
                cand = cum_gu_scales[e] * signed_r
                # Respect bounded magnitude to prevent dynamic-range blowup
                mag = cand.abs().clamp(min_scale, max_scale)
                sgn = torch.where(cand >= 0, torch.ones_like(cand), -torch.ones_like(cand))
                new_tot = sgn * mag
                step_r = new_tot / cum_gu_scales[e]
                cum_gu_scales[e] = new_tot
                g_cur[e].mul_(step_r.unsqueeze(1))
                u_cur[e].div_(step_r.unsqueeze(1))

        # Stage B: exact (W_u, W_d) gauge (always exact for SwiGLU, ReGLU, Bilinear, and positive for ReLU)
        u_tpl = u_cur.mean(dim=0)
        d_tpl_t = d_cur.mean(dim=0).t()
        for e in range(n_exp):
            s_ud, r_ud = fit_exact_diagonal_gauge(
                u_cur[e],
                d_cur[e].t(),
                u_tpl,
                d_tpl_t,
                allow_sign=can_sign_ud,
                min_scale=min_scale,
                max_scale=max_scale,
            )
            new_s = (cum_signs[e].to(torch.int16) * s_ud.to(torch.int16)).to(torch.int8)
            new_r = (cum_ud_scales[e] * r_ud).clamp(min_scale, max_scale)
            step_s = (new_s.to(torch.float32) / cum_signs[e].to(torch.float32))
            step_r = new_r / cum_ud_scales[e]
            step_tot = step_s * step_r
            cum_signs[e] = new_s
            cum_ud_scales[e] = new_r
            u_cur[e].mul_(step_tot.unsqueeze(1))
            d_cur[e].div_(step_tot.unsqueeze(0))

    # Apply final composed exact scales in ONE shot directly to original tensors (zero drift)
    g_out = g_in.clone() if g_in is not None else None
    u_out = u_in.clone()
    d_out = d_in.clone()
    ident_perm = np.arange(d_ff, dtype=np.int64)
    signs_np = cum_signs.detach().cpu().numpy()
    ud_np = cum_ud_scales.detach().cpu().numpy()
    gu_np = cum_gu_scales.detach().cpu().numpy() if cum_gu_scales is not None else None
    for e in range(n_exp):
        ge, ue, de = apply_swiglu_symmetry(
            g_in[e] if g_in is not None else None,
            u_in[e],
            d_in[e],
            ident_perm,
            signs=signs_np[e],
            up_down_scales=ud_np[e],
            gate_up_scales=gu_np[e] if gu_np is not None else None,
        )
        if g_out is not None and ge is not None:
            g_out[e] = ge
        u_out[e] = ue
        d_out[e] = de

    info = {
        "activation": act,
        "signs": signs_np,
        "up_down_scales": ud_np,
        "gate_up_scales": gu_np,
    }
    return (g_out, u_out, d_out), info


# =============================================================================
# 6. Sinkhorn-Knopp Optimal Transport (Dense & Tiled) + Exact Permutation Rounding
# =============================================================================


def sinkhorn_knopp_ot(
    cost: Any,
    *,
    reg: float = 0.05,
    max_iters: int = 50,
    tol: float = 1e-4,
    anneal: bool = True,
) -> tuple[Any, float]:
    """Numerically stabilized log-domain Entropic Sinkhorn-Knopp Optimal Transport on `(n, n)` cost.

    Returns `(P, max_marginal_err)` where `P` is a doubly stochastic matrix (`P 1 ~= 1`, `P^T 1 ~= 1`).
    """
    import torch

    if cost.ndim != 2 or int(cost.shape[0]) != int(cost.shape[1]):
        raise ValueError(f"cost must be square 2D tensor, got {tuple(cost.shape)}")
    eps_target = float(reg)
    if not math.isfinite(eps_target) or eps_target <= 0.0:
        raise ValueError(f"reg must be positive finite, got {reg}")
    n = int(cost.shape[0])
    c_f = cost.detach().to(torch.float32)
    if n == 1:
        return torch.ones((1, 1), dtype=torch.float32, device=c_f.device), 0.0

    # Scale-invariant cost normalization so `reg` works identically across all weight scales
    c_min = c_f.min()
    c_shifted = c_f - c_min
    c_std = float(c_shifted.std().item())
    c_scale = max(c_std, float(c_shifted.mean().item()), 1e-8)
    c_norm = c_shifted / c_scale

    u = torch.zeros((n,), dtype=torch.float32, device=c_f.device)
    v = torch.zeros((n,), dtype=torch.float32, device=c_f.device)
    n_iters = max(2, int(max_iters))

    eps_start = max(eps_target * 4.0, 0.25) if anneal else eps_target
    anneal_steps = max(1, n_iters // 3) if anneal else 1

    log_k = -c_norm / eps_target
    cur_eps = -1.0
    for it in range(n_iters):
        if anneal and it < anneal_steps:
            frac = float(it) / float(max(1, anneal_steps - 1))
            eps_it = eps_start * ((eps_target / eps_start) ** frac)
        else:
            eps_it = eps_target
        if abs(eps_it - cur_eps) > 1e-12:
            log_k = -c_norm / eps_it
            cur_eps = eps_it

        u_prev = u
        v_prev = v
        u = -torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
        v = -torch.logsumexp(log_k + u.unsqueeze(1), dim=0)

        if (not anneal or it >= anneal_steps) and (it % 4 == 3 or it == n_iters - 1):
            du = float((u - u_prev).abs().max().item())
            dv = float((v - v_prev).abs().max().item())
            if max(du, dv) < float(tol):
                break

    log_p = log_k + u.unsqueeze(1) + v.unsqueeze(0)
    plan = torch.exp(log_p)
    row_err = float((plan.sum(dim=1) - 1.0).abs().max().item())
    col_err = float((plan.sum(dim=0) - 1.0).abs().max().item())
    return plan, max(row_err, col_err)


def _tiled_sinkhorn_match(
    tpl_g: Any | None,
    tpl_u: Any,
    tpl_d: Any,
    exp_g: Any | None,
    exp_u: Any,
    exp_d: Any,
    *,
    sign_symmetry: bool = False,
    reg: float = 0.05,
    max_iters: int = 40,
    tol: float = 1e-4,
    anneal: bool = True,
    chunk_size: int = 512,
    rounding: str = "hybrid",
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Memory-bounded exact tiled log-domain Sinkhorn-Knopp for large `d_ff` (`2048..14336`).

    Computes the EXACT SAME dual potentials `(u, v)` as dense `sinkhorn_knopp_ot` using strictly
    `O(chunk_size * d_ff)` scratch memory instead of `O(d_ff^2)`!
    """
    import torch

    n = int(tpl_u.shape[0])
    dev = tpl_u.device
    blk = max(32, min(int(chunk_size), n))
    eps_target = float(reg)

    tpl_sq = tpl_u.pow(2).sum(dim=1) + tpl_d.pow(2).sum(dim=1)
    exp_sq = exp_u.pow(2).sum(dim=1) + exp_d.pow(2).sum(dim=1)
    if tpl_g is not None and exp_g is not None:
        tpl_sq = tpl_sq + tpl_g.pow(2).sum(dim=1)
        exp_sq = exp_sq + exp_g.pow(2).sum(dim=1)

    def _row_cost_tile(i0: int, i1: int) -> tuple[Any, Any]:
        b_tile = (tpl_u[i0:i1] @ exp_u.t()) + (tpl_d[i0:i1] @ exp_d.t())
        if tpl_g is not None and exp_g is not None:
            g_tile = tpl_g[i0:i1] @ exp_g.t()
            cross = (g_tile + b_tile.abs()) if sign_symmetry else (g_tile + b_tile)
        else:
            cross = b_tile.abs() if sign_symmetry else b_tile
        c_tile = (tpl_sq[i0:i1].unsqueeze(1) + exp_sq.unsqueeze(0) - 2.0 * cross).clamp_min(0.0)
        return c_tile, b_tile

    def _col_cost_tile(j0: int, j1: int) -> Any:
        b_tile = (tpl_u @ exp_u[j0:j1].t()) + (tpl_d @ exp_d[j0:j1].t())
        if tpl_g is not None and exp_g is not None:
            g_tile = tpl_g @ exp_g[j0:j1].t()
            cross = (g_tile + b_tile.abs()) if sign_symmetry else (g_tile + b_tile)
        else:
            cross = b_tile.abs() if sign_symmetry else b_tile
        return (tpl_sq.unsqueeze(1) + exp_sq[j0:j1].unsqueeze(0) - 2.0 * cross).clamp_min(0.0)

    # Exact 1-pass streaming min, mean, std of the cost matrix (matches dense normalization!)
    c_min_val = float("inf")
    sum_c = 0.0
    sum_c2 = 0.0
    for i0 in range(0, n, blk):
        i1 = min(n, i0 + blk)
        ct, _ = _row_cost_tile(i0, i1)
        tile_min = float(ct.min().item())
        if tile_min < c_min_val:
            c_min_val = tile_min
        sum_c += float(ct.to(torch.float64).sum().item())
        sum_c2 += float(ct.to(torch.float64).pow(2).sum().item())
    total_elems = float(n * n)
    mean_raw = sum_c / total_elems
    mean_shifted = mean_raw - c_min_val
    var_c = max(0.0, (sum_c2 - total_elems * mean_raw * mean_raw) / max(1.0, total_elems - 1.0))
    c_scale = max(math.sqrt(var_c), mean_shifted, 1e-8)

    u = torch.zeros((n,), dtype=torch.float32, device=dev)
    v = torch.zeros((n,), dtype=torch.float32, device=dev)
    n_iters = max(2, int(max_iters))
    eps_start = max(eps_target * 4.0, 0.25) if anneal else eps_target
    anneal_steps = max(1, n_iters // 3) if anneal else 1

    eps_last = eps_target
    for it in range(n_iters):
        if anneal and it < anneal_steps:
            frac = float(it) / float(max(1, anneal_steps - 1))
            eps_it = eps_start * ((eps_target / eps_start) ** frac)
        else:
            eps_it = eps_target
        eps_last = eps_it
        inv_scale_eps = -1.0 / (c_scale * eps_it)
        u_prev = u.clone()
        v_prev = v.clone()

        for i0 in range(0, n, blk):
            i1 = min(n, i0 + blk)
            ct, _ = _row_cost_tile(i0, i1)
            log_k = (ct - c_min_val) * inv_scale_eps
            u[i0:i1] = -torch.logsumexp(log_k + v.unsqueeze(0), dim=1)

        for j0 in range(0, n, blk):
            j1 = min(n, j0 + blk)
            ct = _col_cost_tile(j0, j1)
            log_k = (ct - c_min_val) * inv_scale_eps
            v[j0:j1] = -torch.logsumexp(log_k + u.unsqueeze(1), dim=0)

        if (not anneal or it >= anneal_steps) and (it % 4 == 3 or it == n_iters - 1):
            du = float((u - u_prev).abs().max().item())
            dv = float((v - v_prev).abs().max().item())
            if max(du, dv) < float(tol):
                break

    # Compute exact marginal error AND tiled top-2 candidates for rounding in one pass!
    inv_scale_eps = -1.0 / (c_scale * eps_last)
    row_sums = torch.zeros((n,), dtype=torch.float32, device=dev)
    col_sums = torch.zeros((n,), dtype=torch.float32, device=dev)
    top1_col = np.empty((n,), dtype=np.int64)
    top1_val = np.empty((n,), dtype=np.float32)
    top2_val = np.empty((n,), dtype=np.float32)

    for i0 in range(0, n, blk):
        i1 = min(n, i0 + blk)
        ct, _ = _row_cost_tile(i0, i1)
        log_p = (ct - c_min_val) * inv_scale_eps + u[i0:i1].unsqueeze(1) + v.unsqueeze(0)
        p_tile = torch.exp(log_p)
        row_sums[i0:i1] = p_tile.sum(dim=1)
        col_sums.add_(p_tile.sum(dim=0))
        if n >= 2:
            vals, idxs = torch.topk(p_tile, k=2, dim=1)
            top1_col[i0:i1] = idxs[:, 0].detach().cpu().numpy()
            top1_val[i0:i1] = vals[:, 0].detach().cpu().numpy()
            top2_val[i0:i1] = vals[:, 1].detach().cpu().numpy()
        else:
            top1_col[0] = 0
            top1_val[0] = 1.0
            top2_val[0] = 0.0

    max_marg_err = max(
        float((row_sums - 1.0).abs().max().item()),
        float((col_sums - 1.0).abs().max().item()),
    )

    # Lock all unambiguous > 0.5 matches directly (guaranteed conflict-free by doubly-stochasticity)
    perm = np.full((n,), -1, dtype=np.int64)
    col_used = np.zeros((n,), dtype=bool)
    col_counts = np.bincount(top1_col, minlength=n)
    strong_rows = np.where((top1_val > 0.5) & (col_counts[top1_col] == 1))[0]
    if strong_rows.size > 0:
        cols_s = top1_col[strong_rows]
        perm[strong_rows] = cols_s
        col_used[cols_s] = True

    rem_rows = np.where(perm < 0)[0]
    rem_cols = np.where(~col_used)[0]
    if rem_rows.size > 0:
        r_idx = torch.as_tensor(rem_rows, dtype=torch.long, device=dev)
        c_idx = torch.as_tensor(rem_cols, dtype=torch.long, device=dev)
        b_sub = (tpl_u.index_select(0, r_idx) @ exp_u.index_select(0, c_idx).t()) + (
            tpl_d.index_select(0, r_idx) @ exp_d.index_select(0, c_idx).t()
        )
        if tpl_g is not None and exp_g is not None:
            g_sub = tpl_g.index_select(0, r_idx) @ exp_g.index_select(0, c_idx).t()
            cross_sub = (g_sub + b_sub.abs()) if sign_symmetry else (g_sub + b_sub)
        else:
            cross_sub = b_sub.abs() if sign_symmetry else b_sub
        c_sub = (
            tpl_sq.index_select(0, r_idx).unsqueeze(1)
            + exp_sq.index_select(0, c_idx).unsqueeze(0)
            - 2.0 * cross_sub
        ).clamp_min(0.0)
        log_p_sub = (
            (c_sub - c_min_val) * inv_scale_eps
            + u.index_select(0, r_idx).unsqueeze(1)
            + v.index_select(0, c_idx).unsqueeze(0)
        )
        p_sub = torch.exp(log_p_sub)
        sub_perm = project_transport_to_permutation(
            p_sub,
            rounding=rounding,
            cost=c_sub,
        )
        perm[rem_rows] = rem_cols[sub_perm]

    perm = validate_permutation(perm, n=n)

    signs_out: np.ndarray | None = None
    if sign_symmetry:
        p_t = torch.as_tensor(perm, dtype=torch.long, device=dev)
        b_diag = (tpl_u * exp_u.index_select(0, p_t)).sum(dim=1) + (
            tpl_d * exp_d.index_select(0, p_t)
        ).sum(dim=1)
        signs_out = np.where(b_diag.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)

    return perm, signs_out, max_marg_err


def project_transport_to_permutation(
    plan: Any,
    *,
    rounding: str = "hybrid",
    cost: Any | None = None,
) -> np.ndarray:
    """Project a `(n, n)` doubly stochastic Sinkhorn plan onto an exact permutation `perm in S_n`.

    Modes:
      - `"hungarian"`: Exact Birkhoff projection `argmax_{Pi in S_n} <Pi, P>` via `linear_sum_assignment`.
      - `"greedy"`: Locks unambiguous `P[i, j] > 0.5` matches in O(n^2) then assigns remaining rows
        in descending top-1 vs top-2 margin order to highest-probability free columns.
      - `"hybrid"`: Locks unambiguous `P[i, j] > 0.5` matches first; solves remaining unmatched
        subproblem via exact `linear_sum_assignment` (using exact `cost` if provided, else `-P`)
        whenever `n_rem <= 512`, otherwise fast margin-ordered greedy.
    """
    mode = str(rounding).strip().lower()
    if mode not in SUPPORTED_ROUNDING:
        raise ValueError(f"Unsupported rounding {rounding!r}; expected one of {SUPPORTED_ROUNDING}")

    if isinstance(plan, np.ndarray):
        p_np = np.asarray(plan, dtype=np.float64)
    else:
        p_np = plan.detach().cpu().numpy().astype(np.float64, copy=False)
    if p_np.ndim != 2 or p_np.shape[0] != p_np.shape[1]:
        raise ValueError(f"plan must be square 2D array, got {p_np.shape}")
    n = int(p_np.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    if n == 1:
        return np.array([0], dtype=np.int64)

    cost_np: np.ndarray | None = None
    if cost is not None:
        if isinstance(cost, np.ndarray):
            cost_np = np.asarray(cost, dtype=np.float64)
        else:
            cost_np = cost.detach().cpu().numpy().astype(np.float64, copy=False)

    if mode == "hungarian":
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-p_np)
        perm = np.empty((n,), dtype=np.int64)
        perm[row_ind] = col_ind
        return validate_permutation(perm, n=n)

    # Phase 1: lock all conflict-free > 0.5 argmax pairs (fast O(n^2) vectorized)
    top1_col = np.argmax(p_np, axis=1)
    top1_val = p_np[np.arange(n), top1_col]
    col_counts = np.bincount(top1_col, minlength=n)
    strong = np.where((top1_val > 0.5) & (col_counts[top1_col] == 1))[0]

    perm = np.full((n,), -1, dtype=np.int64)
    col_used = np.zeros((n,), dtype=bool)
    if strong.size > 0:
        perm[strong] = top1_col[strong]
        col_used[top1_col[strong]] = True

    rem_rows = np.where(perm < 0)[0]
    rem_cols = np.where(~col_used)[0]
    if rem_rows.size == 0:
        return validate_permutation(perm, n=n)

    if mode == "hybrid" and rem_rows.size <= 512:
        from scipy.optimize import linear_sum_assignment

        if cost_np is not None:
            sub_mat = cost_np[np.ix_(rem_rows, rem_cols)]
        else:
            sub_mat = -p_np[np.ix_(rem_rows, rem_cols)]
        r_ind, c_ind = linear_sum_assignment(sub_mat)
        perm[rem_rows[r_ind]] = rem_cols[c_ind]
        return validate_permutation(perm, n=n)

    # Margin-ordered greedy assignment on remaining submatrix
    sub_p = p_np[np.ix_(rem_rows, rem_cols)]
    n_rem = int(rem_rows.size)
    if n_rem == 1:
        perm[rem_rows[0]] = rem_cols[0]
        return validate_permutation(perm, n=n)

    part = np.partition(sub_p, kth=n_rem - 2, axis=1)
    margins = part[:, -1] - part[:, -2]
    row_order = np.argsort(-margins, kind="mergesort")
    local_used = np.zeros((n_rem,), dtype=bool)
    for r_pos in row_order:
        scores = np.where(local_used, -np.inf, sub_p[r_pos])
        best_c = int(np.argmax(scores))
        local_used[best_c] = True
        perm[rem_rows[r_pos]] = rem_cols[best_c]

    return validate_permutation(perm, n=n)


# =============================================================================
# 7. Core MoE Expert Aligners (Hungarian, Sinkhorn, In-Place, & Streaming)
# =============================================================================


def _select_anchor_expert(
    f_gates: list[Any | None],
    f_ups: list[Any],
    f_downs: list[Any],
    *,
    init_mode: str = "medoid",
    expert_weights: np.ndarray | None = None,
) -> int:
    """Choose a permutation-invariant central anchor expert (avoiding unaligned-mean washout!)."""
    n_exp = len(f_ups)
    if n_exp <= 1:
        return 0
    if expert_weights is not None:
        return int(np.argmax(expert_weights))
    mode = str(init_mode).strip().lower()
    if mode not in SUPPORTED_INIT_MODES:
        raise ValueError(f"Unsupported init_mode {init_mode!r}; expected one of {SUPPORTED_INIT_MODES}")
    if mode == "first":
        return 0

    # Permutation- and sign-invariant sorted neuron norm signature for medoid selection
    sigs = []
    for e in range(n_exp):
        sq = f_ups[e].pow(2).sum(dim=1) + f_downs[e].pow(2).sum(dim=1)
        if f_gates[e] is not None:
            sq = sq + f_gates[e].pow(2).sum(dim=1)
        sig = np.sort(sq.clamp_min(0.0).sqrt().detach().cpu().numpy().astype(np.float64))
        sigs.append(sig)
    sig_mat = np.stack(sigs, axis=0)  # (E, d_ff)
    med_sig = np.median(sig_mat, axis=0, keepdims=True)
    dists = np.sum((sig_mat - med_sig) ** 2, axis=1)
    return int(np.argmin(dists))


def _normalize_expert_weights(expert_weights: Any | None, n_exp: int) -> np.ndarray:
    if expert_weights is None:
        return np.full((n_exp,), 1.0 / float(n_exp), dtype=np.float64)
    w = np.asarray(expert_weights, dtype=np.float64).reshape(-1)
    if w.size != n_exp or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError(f"expert_weights must be length {n_exp}, finite, nonnegative, with positive sum")
    return w / float(w.sum())


def _compute_alignment_objective(
    f_gates: list[Any | None],
    f_ups: list[Any],
    f_downs: list[Any],
    perms: np.ndarray,
    signs: np.ndarray | None,
    tpl_g: Any | None,
    tpl_u: Any,
    tpl_d: Any,
    exp_w: np.ndarray,
) -> float:
    """Exact weighted Frechet objective `sum_e w_e ||Phi_e(F_e) - F_bar||_F^2`."""
    import torch

    dev = tpl_u.device
    total = 0.0
    for e in range(len(f_ups)):
        idx = torch.as_tensor(perms[e], dtype=torch.long, device=dev)
        u_e = f_ups[e].index_select(0, idx)
        d_e = f_downs[e].index_select(0, idx)
        if signs is not None:
            s_t = torch.as_tensor(signs[e], dtype=torch.float32, device=dev).unsqueeze(1)
            u_e = u_e * s_t
            d_e = d_e * s_t
        val = float((u_e - tpl_u).pow(2).sum().item() + (d_e - tpl_d).pow(2).sum().item())
        if tpl_g is not None and f_gates[e] is not None:
            g_e = f_gates[e].index_select(0, idx)
            val += float((g_e - tpl_g).pow(2).sum().item())
        total += float(exp_w[e]) * val
    return total


def _align_moe_experts_core(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    solver: str,
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    proj_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    max_iters: int = 5,
    tol: float = 1e-4,
    init_mode: str = "medoid",
    expert_weights: Any | None = None,
    sinkhorn_reg: float = 0.05,
    sinkhorn_iters: int = 40,
    sinkhorn_tol: float = 1e-4,
    sinkhorn_anneal: bool = True,
    sinkhorn_rounding: str = "hybrid",
    max_dense_dim: int = 2048,
    chunk_size: int = 512,
    verify_invariance: bool = False,
    seed: int = 2026,
) -> tuple[tuple[Any, Any, Any], AlignmentResult]:
    """Unified exact iterative Frechet consensus engine backing Hungarian & Sinkhorn aligners."""
    import torch

    t0 = time.perf_counter()
    act = _normalize_activation(activation)
    g_in, u_in, d_in, n_exp, d_ff, d_model = _validate_moe_stacks(gate_stack, up_stack, down_stack)
    dev = u_in.device
    exp_w = _normalize_expert_weights(expert_weights, n_exp)

    # Measure exact baseline stats before alignment (using pure-NumPy stats for uniform reporting)
    g_np0 = g_in.detach().to(torch.float32).cpu().numpy() if g_in is not None else None
    u_np0 = u_in.detach().to(torch.float32).cpu().numpy()
    d_np0 = d_in.detach().to(torch.float32).cpu().numpy()
    stats_before = compute_cross_expert_stats_numpy(g_np0, u_np0, d_np0)

    ident_perms = np.tile(np.arange(d_ff, dtype=np.int64), (n_exp, 1))
    if n_exp == 1 or d_ff == 1:
        elapsed = (time.perf_counter() - t0) * 1000.0
        g_out = g_in.clone() if g_in is not None else None
        u_out = u_in.clone()
        d_out = d_in.clone()
        res = AlignmentResult(
            method_used=solver,
            activation=act,
            num_experts=n_exp,
            d_ff=d_ff,
            d_model=d_model,
            permutations=ident_perms,
            signs=None,
            up_down_scales=None,
            gate_up_scales=None,
            residual_var_before=stats_before["residual_var"],
            residual_var_after=stats_before["residual_var"],
            residual_norm_before=stats_before["residual_norm"],
            residual_norm_after=stats_before["residual_norm"],
            variance_reduction_ratio=0.0,
            residual_norm_reduction_pct=0.0,
            mean_expert_cosine_before=stats_before["mean_expert_cosine"],
            mean_expert_cosine_after=stats_before["mean_expert_cosine"],
            residual_entropy_bits_before=stats_before["residual_entropy_bits"],
            residual_entropy_bits_after=stats_before["residual_entropy_bits"],
            objective_history=[0.0],
            iterations=0,
            converged=True,
            sinkhorn_max_marginal_err=0.0 if solver == "sinkhorn" else None,
            max_functional_err=0.0 if verify_invariance else None,
            elapsed_ms=elapsed,
        )
        return (g_out, u_out, d_out), res

    # Sign symmetry on (W_u, W_d) is exact for SwiGLU, ReGLU, Bilinear/Linear (NOT single-matrix ReLU!)
    eff_sign = bool(sign_symmetry) and (act in ("silu", "swiglu", "reglu", "bilinear", "linear"))

    # Optional pre-matching AM-GM gauge canonicalization (makes matching invariant to (r W_u, r^-1 W_d)!)
    work_g = g_in.detach().to(torch.float32).clone() if g_in is not None else None
    work_u = u_in.detach().to(torch.float32).clone()
    work_d = d_in.detach().to(torch.float32).clone()

    pre_ud_scales: np.ndarray | None = None
    pre_gu_scales: np.ndarray | None = None
    if diagonal_rescale:
        pre_ud_scales = np.ones((n_exp, d_ff), dtype=np.float32)
        if work_g is not None and act in ("reglu", "bilinear", "linear"):
            pre_gu_scales = np.ones((n_exp, d_ff), dtype=np.float32)
            for e in range(n_exp):
                gb, ub, r_gu = canonicalize_diagonal_gauge(
                    work_g[e], work_u[e], min_scale=min_scale, max_scale=max_scale
                )
                work_g[e] = gb
                work_u[e] = ub
                pre_gu_scales[e] = r_gu.detach().cpu().numpy()
        for e in range(n_exp):
            ub, dbt, r_ud = canonicalize_diagonal_gauge(
                work_u[e], work_d[e].t(), min_scale=min_scale, max_scale=max_scale
            )
            work_u[e] = ub
            work_d[e] = dbt.t().contiguous()
            pre_ud_scales[e] = r_ud.detach().cpu().numpy()

    fisher_ctx = _prepare_fisher_context(
        d_model,
        activations=activations,
        fisher_in=fisher_in,
        fisher_out=fisher_out,
        fisher_damp=fisher_damp,
        device=dev,
    )

    f_gates: list[Any | None] = []
    f_ups: list[Any] = []
    f_downs: list[Any] = []
    for e in range(n_exp):
        fg, fu, fd = _featurize_single_expert(
            work_g[e] if work_g is not None else None,
            work_u[e],
            work_d[e],
            fisher_ctx=fisher_ctx,
            proj_weights=proj_weights,
        )
        f_gates.append(fg)
        f_ups.append(fu)
        f_downs.append(fd)

    anchor = _select_anchor_expert(f_gates, f_ups, f_downs, init_mode=init_mode, expert_weights=expert_weights)
    tpl_g = f_gates[anchor].clone() if f_gates[anchor] is not None else None
    tpl_u = f_ups[anchor].clone()
    tpl_d = f_downs[anchor].clone()

    perms = ident_perms.copy()
    signs_arr: np.ndarray | None = np.ones((n_exp, d_ff), dtype=np.int8) if eff_sign else None

    # Initial objective at identity permutation against anchor / initial Frechet mean
    init_tpl_u = sum(float(exp_w[e]) * f_ups[e] for e in range(n_exp))
    init_tpl_d = sum(float(exp_w[e]) * f_downs[e] for e in range(n_exp))
    init_tpl_g = (
        sum(float(exp_w[e]) * f_gates[e] for e in range(n_exp))
        if f_gates[0] is not None
        else None
    )
    obj_hist: list[float] = [
        _compute_alignment_objective(f_gates, f_ups, f_downs, perms, signs_arr, init_tpl_g, init_tpl_u, init_tpl_d, exp_w)
    ]

    if solver == "hungarian":
        from scipy.optimize import linear_sum_assignment
    else:
        linear_sum_assignment = None

    converged = False
    iters_done = 0
    max_marg_err_seen: float | None = 0.0 if solver == "sinkhorn" else None

    for it in range(max(1, int(max_iters))):
        iters_done = it + 1
        prev_perms = perms.copy()
        prev_signs = signs_arr.copy() if signs_arr is not None else None

        # E-step: optimal permutation (and exact optimal sign if enabled) for every expert e
        for e in range(n_exp):
            if it == 0 and e == anchor:
                perms[e] = np.arange(d_ff, dtype=np.int64)
                if signs_arr is not None:
                    signs_arr[e].fill(1)
                continue

            if solver == "hungarian":
                cost_mat, b_dot = _compute_pairwise_cost_matrix(
                    tpl_g, tpl_u, tpl_d, f_gates[e], f_ups[e], f_downs[e], sign_symmetry=eff_sign
                )
                c_np = cost_mat.detach().cpu().numpy().astype(np.float64, copy=False)
                row_ind, col_ind = linear_sum_assignment(c_np)
                p_e = np.empty((d_ff,), dtype=np.int64)
                p_e[row_ind] = col_ind
                perms[e] = p_e
                if eff_sign and signs_arr is not None and b_dot is not None:
                    b_sel = b_dot[
                        torch.arange(d_ff, dtype=torch.long, device=dev),
                        torch.as_tensor(p_e, dtype=torch.long, device=dev),
                    ]
                    signs_arr[e] = np.where(b_sel.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)
            elif solver == "sinkhorn":
                if d_ff > int(max_dense_dim):
                    p_e, s_e, m_err = _tiled_sinkhorn_match(
                        tpl_g,
                        tpl_u,
                        tpl_d,
                        f_gates[e],
                        f_ups[e],
                        f_downs[e],
                        sign_symmetry=eff_sign,
                        reg=sinkhorn_reg,
                        max_iters=sinkhorn_iters,
                        tol=sinkhorn_tol,
                        anneal=sinkhorn_anneal,
                        chunk_size=chunk_size,
                        rounding=sinkhorn_rounding,
                    )
                    perms[e] = p_e
                    if eff_sign and signs_arr is not None and s_e is not None:
                        signs_arr[e] = s_e
                    if max_marg_err_seen is not None and m_err > max_marg_err_seen:
                        max_marg_err_seen = m_err
                else:
                    cost_mat, b_dot = _compute_pairwise_cost_matrix(
                        tpl_g, tpl_u, tpl_d, f_gates[e], f_ups[e], f_downs[e], sign_symmetry=eff_sign
                    )
                    plan, m_err = sinkhorn_knopp_ot(
                        cost_mat,
                        reg=sinkhorn_reg,
                        max_iters=sinkhorn_iters,
                        tol=sinkhorn_tol,
                        anneal=sinkhorn_anneal,
                    )
                    if max_marg_err_seen is not None and m_err > max_marg_err_seen:
                        max_marg_err_seen = m_err
                    p_e = project_transport_to_permutation(
                        plan,
                        rounding=sinkhorn_rounding,
                        cost=cost_mat,
                    )
                    perms[e] = p_e
                    if eff_sign and signs_arr is not None and b_dot is not None:
                        b_sel = b_dot[
                            torch.arange(d_ff, dtype=torch.long, device=dev),
                            torch.as_tensor(p_e, dtype=torch.long, device=dev),
                        ]
                        signs_arr[e] = np.where(b_sel.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)
            else:
                raise ValueError(f"Unknown internal solver {solver!r}")

        # M-step: exact weighted Frechet barycenter update
        new_tpl_u = torch.zeros_like(tpl_u)
        new_tpl_d = torch.zeros_like(tpl_d)
        new_tpl_g = torch.zeros_like(tpl_g) if tpl_g is not None else None
        for e in range(n_exp):
            w_e = float(exp_w[e])
            idx = torch.as_tensor(perms[e], dtype=torch.long, device=dev)
            u_p = f_ups[e].index_select(0, idx)
            d_p = f_downs[e].index_select(0, idx)
            if signs_arr is not None:
                s_t = torch.as_tensor(signs_arr[e], dtype=torch.float32, device=dev).unsqueeze(1)
                u_p = u_p * s_t
                d_p = d_p * s_t
            new_tpl_u.add_(u_p, alpha=w_e)
            new_tpl_d.add_(d_p, alpha=w_e)
            if new_tpl_g is not None and f_gates[e] is not None:
                new_tpl_g.add_(f_gates[e].index_select(0, idx), alpha=w_e)

        tpl_g, tpl_u, tpl_d = new_tpl_g, new_tpl_u, new_tpl_d
        cur_obj = _compute_alignment_objective(
            f_gates, f_ups, f_downs, perms, signs_arr, tpl_g, tpl_u, tpl_d, exp_w
        )

        # Monotone safeguard for approximate Sinkhorn rounding: never step uphill!
        if solver == "sinkhorn" and cur_obj > obj_hist[-1] + 1e-7:
            perms = prev_perms
            if prev_signs is not None:
                signs_arr = prev_signs
            converged = True
            break

        obj_hist.append(cur_obj)

        perm_unchanged = np.array_equal(perms, prev_perms)
        sign_unchanged = (signs_arr is None) or (prev_signs is not None and np.array_equal(signs_arr, prev_signs))
        rel_drop = abs(obj_hist[-2] - cur_obj) / max(obj_hist[-2], 1e-12)
        if perm_unchanged and sign_unchanged:
            converged = True
            break
        if it >= 1 and rel_drop < float(tol):
            converged = True
            break

    # Apply permutations + pre-canonicalized scales + optional post-permutation gauge refinement
    final_ud_scales: np.ndarray | None = None
    final_gu_scales: np.ndarray | None = None
    final_signs: np.ndarray | None = signs_arr.copy() if signs_arr is not None else None

    if diagonal_rescale:
        # Compose permuted pre-canonicalized scales into the aligned neuron order
        perm_u_work = torch.empty_like(work_u)
        perm_d_work = torch.empty_like(work_d)
        perm_g_work = torch.empty_like(work_g) if work_g is not None else None
        base_ud = np.ones((n_exp, d_ff), dtype=np.float32)
        base_gu = np.ones((n_exp, d_ff), dtype=np.float32) if pre_gu_scales is not None else None

        for e in range(n_exp):
            p_e = perms[e]
            s_e = final_signs[e] if final_signs is not None else None
            ge, ue, de = apply_swiglu_symmetry(
                work_g[e] if work_g is not None else None,
                work_u[e],
                work_d[e],
                p_e,
                signs=s_e,
            )
            if perm_g_work is not None and ge is not None:
                perm_g_work[e] = ge
            perm_u_work[e] = ue
            perm_d_work[e] = de
            if pre_ud_scales is not None:
                base_ud[e] = pre_ud_scales[e][p_e]
            if base_gu is not None and pre_gu_scales is not None:
                base_gu[e] = pre_gu_scales[e][p_e]

        # Fine-tune exact diagonal gauge against post-permutation aligned consensus
        (_, _, _), diag_info = align_diagonal_rescaling_symmetry(
            perm_g_work,
            perm_u_work,
            perm_d_work,
            activation=act,
            allow_sign=eff_sign,
            min_scale=min_scale,
            max_scale=max_scale,
            max_iters=3,
        )
        final_ud_scales = (base_ud * diag_info["up_down_scales"]).astype(np.float32)
        if eff_sign:
            if final_signs is None:
                final_signs = diag_info["signs"].astype(np.int8)
            else:
                final_signs = (final_signs.astype(np.int16) * diag_info["signs"].astype(np.int16)).astype(np.int8)
        if base_gu is not None and diag_info["gate_up_scales"] is not None:
            final_gu_scales = (base_gu * diag_info["gate_up_scales"]).astype(np.float32)
        elif diag_info["gate_up_scales"] is not None:
            final_gu_scales = diag_info["gate_up_scales"].astype(np.float32)

    # Apply final composed symmetry in ONE shot to original input tensors (preserves dtype & device!)
    g_out = g_in.clone() if g_in is not None else None
    u_out = u_in.clone()
    d_out = d_in.clone()
    for e in range(n_exp):
        ge, ue, de = apply_swiglu_symmetry(
            g_in[e] if g_in is not None else None,
            u_in[e],
            d_in[e],
            perms[e],
            signs=final_signs[e] if final_signs is not None else None,
            up_down_scales=final_ud_scales[e] if final_ud_scales is not None else None,
            gate_up_scales=final_gu_scales[e] if final_gu_scales is not None else None,
        )
        if g_out is not None and ge is not None:
            g_out[e] = ge
        u_out[e] = ue
        d_out[e] = de

    g_np1 = g_out.detach().to(torch.float32).cpu().numpy() if g_out is not None else None
    u_np1 = u_out.detach().to(torch.float32).cpu().numpy()
    d_np1 = d_out.detach().to(torch.float32).cpu().numpy()
    stats_after = compute_cross_expert_stats_numpy(
        g_np1,
        u_np1,
        d_np1,
        entropy_bin_step=stats_before["entropy_bin_step"],
    )

    var_before = stats_before["residual_var"]
    var_after = stats_after["residual_var"]
    norm_before = stats_before["residual_norm"]
    norm_after = stats_after["residual_norm"]
    var_red = (1.0 - var_after / var_before) if var_before > 1e-12 else 0.0
    norm_red_pct = (100.0 * (1.0 - norm_after / norm_before)) if norm_before > 1e-12 else 0.0

    max_func_err: float | None = None
    if verify_invariance:
        inv_metrics = verify_swiglu_functional_invariance(
            (g_in, u_in, d_in),
            (g_out, u_out, d_out),
            activation=act,
            seed=seed,
        )
        max_func_err = inv_metrics["max_abs_err"]

    elapsed = (time.perf_counter() - t0) * 1000.0
    result = AlignmentResult(
        method_used=solver,
        activation=act,
        num_experts=n_exp,
        d_ff=d_ff,
        d_model=d_model,
        permutations=perms,
        signs=final_signs,
        up_down_scales=final_ud_scales,
        gate_up_scales=final_gu_scales,
        residual_var_before=var_before,
        residual_var_after=var_after,
        residual_norm_before=norm_before,
        residual_norm_after=norm_after,
        variance_reduction_ratio=var_red,
        residual_norm_reduction_pct=norm_red_pct,
        mean_expert_cosine_before=stats_before["mean_expert_cosine"],
        mean_expert_cosine_after=stats_after["mean_expert_cosine"],
        residual_entropy_bits_before=stats_before["residual_entropy_bits"],
        residual_entropy_bits_after=stats_after["residual_entropy_bits"],
        objective_history=obj_hist,
        iterations=iters_done,
        converged=converged,
        sinkhorn_max_marginal_err=max_marg_err_seen,
        max_functional_err=max_func_err,
        elapsed_ms=elapsed,
        extra_storage_bytes=0,
        extra_runtime_ops=0,
    )
    return (g_out, u_out, d_out), result


def align_moe_experts_hungarian(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    proj_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    max_iters: int = 6,
    tol: float = 1e-4,
    init_mode: str = "medoid",
    expert_weights: Any | None = None,
    verify_invariance: bool = False,
    seed: int = 2026,
) -> tuple[tuple[Any, Any, Any], AlignmentResult]:
    """Exact Jonker-Volgenant / Hungarian Iterative Frechet Consensus SwiGLU Expert Aligner.

    Aligns all `E` experts' joint neuron feature vectors `[w_{g,i}; w_{u,i}; w_{d,:,i}]` (plus
    optional activation-weighted Fisher/Hessian features) to an iteratively refined Frechet
    consensus template with exact `0.0` functional invariance, `0` extra runtime ops, and `0` extra bytes.
    """
    return _align_moe_experts_core(
        gate_stack,
        up_stack,
        down_stack,
        solver="hungarian",
        activations=activations,
        fisher_in=fisher_in,
        fisher_out=fisher_out,
        fisher_damp=fisher_damp,
        proj_weights=proj_weights,
        sign_symmetry=sign_symmetry,
        diagonal_rescale=diagonal_rescale,
        activation=activation,
        min_scale=min_scale,
        max_scale=max_scale,
        max_iters=max_iters,
        tol=tol,
        init_mode=init_mode,
        expert_weights=expert_weights,
        verify_invariance=verify_invariance,
        seed=seed,
    )


def align_moe_experts_sinkhorn(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    reg: float = 0.05,
    sinkhorn_iters: int = 40,
    sinkhorn_tol: float = 1e-4,
    anneal: bool = True,
    rounding: str = "hybrid",
    max_dense_dim: int = 2048,
    chunk_size: int = 512,
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    proj_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    min_scale: float = 0.25,
    max_scale: float = 4.0,
    max_iters: int = 5,
    tol: float = 1e-4,
    init_mode: str = "medoid",
    expert_weights: Any | None = None,
    verify_invariance: bool = False,
    seed: int = 2026,
) -> tuple[tuple[Any, Any, Any], AlignmentResult]:
    """Vectorized Entropic Sinkhorn-Knopp Optimal Transport + Exact Permutation Projection Aligner.

    Supports dense Sinkhorn (`d_ff <= max_dense_dim`) and memory-bounded exact tiled Sinkhorn
    for large `d_ff` (`512..14336`), projected to exact permutation matrices via `hybrid`,
    `hungarian`, or `greedy` rounding, plus optional exact sign-symmetry & diagonal gauge alignment!
    """
    return _align_moe_experts_core(
        gate_stack,
        up_stack,
        down_stack,
        solver="sinkhorn",
        activations=activations,
        fisher_in=fisher_in,
        fisher_out=fisher_out,
        fisher_damp=fisher_damp,
        proj_weights=proj_weights,
        sign_symmetry=sign_symmetry,
        diagonal_rescale=diagonal_rescale,
        activation=activation,
        min_scale=min_scale,
        max_scale=max_scale,
        max_iters=max_iters,
        tol=tol,
        init_mode=init_mode,
        expert_weights=expert_weights,
        sinkhorn_reg=reg,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_tol=sinkhorn_tol,
        sinkhorn_anneal=anneal,
        sinkhorn_rounding=rounding,
        max_dense_dim=max_dense_dim,
        chunk_size=chunk_size,
        verify_invariance=verify_invariance,
        seed=seed,
    )


def align_moe_layer_inplace(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    method: str = "auto",
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    max_iters: int = 5,
    tol: float = 1e-4,
    sinkhorn_reg: float = 0.05,
    sinkhorn_iters: int = 40,
    sinkhorn_rounding: str = "hybrid",
    hungarian_max_dff: int = 1024,
    expert_weights: Any | None = None,
    verify_invariance: bool = False,
    invariance_tol: float = 1e-4,
    seed: int = 2026,
) -> AlignmentResult:
    """Production drop-in API for `scripts/stream_compress_hf_model.py`: align MoE layer IN-PLACE!

    Mutates `(gate_stack, up_stack, down_stack)` in-place preserving exact dtype, device, and shape,
    with a fail-closed monotone variance safeguard (and optional functional invariance verification).
    Zero extra storage bytes, zero extra runtime ops!
    """
    meth = str(method).strip().lower()
    if meth not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")
    g_in, u_in, d_in, _, d_ff, _ = _validate_moe_stacks(gate_stack, up_stack, down_stack)

    chosen = meth
    if chosen == "auto":
        chosen = "hungarian" if d_ff <= int(hungarian_max_dff) else "sinkhorn"

    if chosen == "hungarian":
        (g_aln, u_aln, d_aln), res = align_moe_experts_hungarian(
            g_in,
            u_in,
            d_in,
            activations=activations,
            fisher_in=fisher_in,
            fisher_out=fisher_out,
            fisher_damp=fisher_damp,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            activation=activation,
            max_iters=max_iters,
            tol=tol,
            expert_weights=expert_weights,
            verify_invariance=verify_invariance,
            seed=seed,
        )
    else:
        (g_aln, u_aln, d_aln), res = align_moe_experts_sinkhorn(
            g_in,
            u_in,
            d_in,
            reg=sinkhorn_reg,
            sinkhorn_iters=sinkhorn_iters,
            rounding=sinkhorn_rounding,
            activations=activations,
            fisher_in=fisher_in,
            fisher_out=fisher_out,
            fisher_damp=fisher_damp,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            activation=activation,
            max_iters=max_iters,
            tol=tol,
            expert_weights=expert_weights,
            verify_invariance=verify_invariance,
            seed=seed,
        )

    # Fail-closed monotone + functional invariance acceptance guard
    accept = res.residual_var_after <= res.residual_var_before + 1e-12
    if verify_invariance and res.max_functional_err is not None and res.max_functional_err > float(invariance_tol):
        accept = False

    if not accept:
        res.method_used = "noop_rejected"
        res.permutations = np.tile(np.arange(d_ff, dtype=np.int64), (res.num_experts, 1))
        res.signs = None
        res.up_down_scales = None
        res.gate_up_scales = None
        res.residual_var_after = res.residual_var_before
        res.residual_norm_after = res.residual_norm_before
        res.variance_reduction_ratio = 0.0
        res.residual_norm_reduction_pct = 0.0
        res.mean_expert_cosine_after = res.mean_expert_cosine_before
        res.residual_entropy_bits_after = res.residual_entropy_bits_before
        return res

    if gate_stack is not None and g_aln is not None:
        gate_stack.copy_(g_aln)
    up_stack.copy_(u_aln)
    down_stack.copy_(d_aln)
    return res


def fit_moe_expert_permutations_streaming(
    expert_ids: Sequence[int],
    get_expert_triple: Callable[[int], tuple[Any, Any, Any]],
    *,
    method: str = "auto",
    activations: Any | None = None,
    fisher_in: Any | None = None,
    fisher_out: Any | None = None,
    fisher_damp: float = 0.10,
    sign_symmetry: bool = False,
    activation: str = "silu",
    max_iters: int = 4,
    tol: float = 1e-4,
    sinkhorn_reg: float = 0.05,
    sinkhorn_iters: int = 40,
    sinkhorn_rounding: str = "hybrid",
    hungarian_max_dff: int = 1024,
    max_dense_dim: int = 2048,
    chunk_size: int = 512,
    expert_weights: Any | None = None,
) -> AlignmentResult:
    """Strict O(1)-expert RAM streaming aligner for giant 397B/671B MoEs!

    Loads ONE expert triple `(w_gate, w_up, w_down)` at a time via `get_expert_triple(eid)`,
    iteratively refines the Frechet consensus template, and returns the compact `(E, d_ff)`
    `permutations` (+ optional `signs`) ready to apply lazily via `apply_swiglu_symmetry`.
    """
    import torch

    t0 = time.perf_counter()
    ids = [int(eid) for eid in expert_ids]
    if not ids:
        raise ValueError("expert_ids must be non-empty")
    act = _normalize_activation(activation)
    meth = str(method).strip().lower()
    if meth not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")

    g0, u0, d0 = get_expert_triple(ids[0])
    d_ff, d_model = int(u0.shape[0]), int(u0.shape[1])
    dev = u0.device
    n_exp = len(ids)
    exp_w = _normalize_expert_weights(expert_weights, n_exp)
    eff_sign = bool(sign_symmetry) and (act in ("silu", "swiglu", "reglu", "bilinear", "linear"))
    chosen = ("hungarian" if d_ff <= int(hungarian_max_dff) else "sinkhorn") if meth == "auto" else meth

    fisher_ctx = _prepare_fisher_context(
        d_model,
        activations=activations,
        fisher_in=fisher_in,
        fisher_out=fisher_out,
        fisher_damp=fisher_damp,
        device=dev,
    )

    # Pass 0: pick anchor (argmax expert_weights or medoid norm signature) & baseline mean in O(1) RAM
    sigs = []
    w_mean_g = torch.zeros((d_ff, d_model), dtype=torch.float64, device=dev) if g0 is not None else None
    w_mean_u = torch.zeros((d_ff, d_model), dtype=torch.float64, device=dev)
    w_mean_d = torch.zeros((d_model, d_ff), dtype=torch.float64, device=dev)
    sum_sq_total = 0.0
    for idx_e, eid in enumerate(ids):
        ge, ue, de = (g0, u0, d0) if idx_e == 0 else get_expert_triple(eid)
        fg, fu, fd = _featurize_single_expert(ge, ue, de, fisher_ctx=fisher_ctx)
        sq = fu.pow(2).sum(dim=1) + fd.pow(2).sum(dim=1)
        if fg is not None:
            sq = sq + fg.pow(2).sum(dim=1)
        sigs.append(np.sort(sq.clamp_min(0.0).sqrt().detach().cpu().numpy().astype(np.float64)))

        u64 = ue.detach().to(torch.float64)
        d64 = de.detach().to(torch.float64)
        w_mean_u.add_(u64, alpha=1.0 / float(n_exp))
        w_mean_d.add_(d64, alpha=1.0 / float(n_exp))
        sum_sq_total += float(u64.pow(2).sum().item() + d64.pow(2).sum().item())
        if w_mean_g is not None and ge is not None:
            g64 = ge.detach().to(torch.float64)
            w_mean_g.add_(g64, alpha=1.0 / float(n_exp))
            sum_sq_total += float(g64.pow(2).sum().item())

    del g0, u0, d0
    mean_sq_norm = float(w_mean_u.pow(2).sum().item() + w_mean_d.pow(2).sum().item())
    if w_mean_g is not None:
        mean_sq_norm += float(w_mean_g.pow(2).sum().item())
    n_params_per_exp = float((3 if w_mean_g is not None else 2) * d_ff * d_model)
    res_sq_before = max(0.0, sum_sq_total - float(n_exp) * mean_sq_norm)
    var_before = res_sq_before / (float(n_exp) * n_params_per_exp)
    norm_before = math.sqrt(res_sq_before)

    if expert_weights is not None:
        anchor = int(np.argmax(exp_w))
    else:
        sig_mat = np.stack(sigs, axis=0)
        med = np.median(sig_mat, axis=0, keepdims=True)
        anchor = int(np.argmin(np.sum((sig_mat - med) ** 2, axis=1)))

    ga, ua, da = get_expert_triple(ids[anchor])
    tpl_g, tpl_u, tpl_d = _featurize_single_expert(ga, ua, da, fisher_ctx=fisher_ctx)
    del ga, ua, da

    perms = np.tile(np.arange(d_ff, dtype=np.int64), (n_exp, 1))
    signs_arr: np.ndarray | None = np.ones((n_exp, d_ff), dtype=np.int8) if eff_sign else None
    obj_hist: list[float] = [res_sq_before]
    max_marg_err: float | None = 0.0 if chosen == "sinkhorn" else None

    if chosen == "hungarian":
        from scipy.optimize import linear_sum_assignment
    else:
        linear_sum_assignment = None

    converged = False
    iters_done = 0
    for it in range(max(1, int(max_iters))):
        iters_done = it + 1
        prev_perms = perms.copy()
        prev_signs = signs_arr.copy() if signs_arr is not None else None
        next_tpl_u = torch.zeros_like(tpl_u)
        next_tpl_d = torch.zeros_like(tpl_d)
        next_tpl_g = torch.zeros_like(tpl_g) if tpl_g is not None else None

        for idx_e, eid in enumerate(ids):
            ge, ue, de = get_expert_triple(eid)
            fg, fu, fd = _featurize_single_expert(ge, ue, de, fisher_ctx=fisher_ctx)
            if it == 0 and idx_e == anchor:
                p_e = np.arange(d_ff, dtype=np.int64)
                s_e = np.ones((d_ff,), dtype=np.int8) if eff_sign else None
            elif chosen == "hungarian":
                cost_mat, b_dot = _compute_pairwise_cost_matrix(
                    tpl_g, tpl_u, tpl_d, fg, fu, fd, sign_symmetry=eff_sign
                )
                row_ind, col_ind = linear_sum_assignment(cost_mat.detach().cpu().numpy().astype(np.float64))
                p_e = np.empty((d_ff,), dtype=np.int64)
                p_e[row_ind] = col_ind
                s_e = None
                if eff_sign and b_dot is not None:
                    b_sel = b_dot[
                        torch.arange(d_ff, dtype=torch.long, device=dev),
                        torch.as_tensor(p_e, dtype=torch.long, device=dev),
                    ]
                    s_e = np.where(b_sel.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)
            else:
                if d_ff > int(max_dense_dim):
                    p_e, s_e, m_err = _tiled_sinkhorn_match(
                        tpl_g,
                        tpl_u,
                        tpl_d,
                        fg,
                        fu,
                        fd,
                        sign_symmetry=eff_sign,
                        reg=sinkhorn_reg,
                        max_iters=sinkhorn_iters,
                        chunk_size=chunk_size,
                        rounding=sinkhorn_rounding,
                    )
                    if max_marg_err is not None and m_err > max_marg_err:
                        max_marg_err = m_err
                else:
                    cost_mat, b_dot = _compute_pairwise_cost_matrix(
                        tpl_g, tpl_u, tpl_d, fg, fu, fd, sign_symmetry=eff_sign
                    )
                    plan, m_err = sinkhorn_knopp_ot(cost_mat, reg=sinkhorn_reg, max_iters=sinkhorn_iters)
                    if max_marg_err is not None and m_err > max_marg_err:
                        max_marg_err = m_err
                    p_e = project_transport_to_permutation(plan, rounding=sinkhorn_rounding, cost=cost_mat)
                    s_e = None
                    if eff_sign and b_dot is not None:
                        b_sel = b_dot[
                            torch.arange(d_ff, dtype=torch.long, device=dev),
                            torch.as_tensor(p_e, dtype=torch.long, device=dev),
                        ]
                        s_e = np.where(b_sel.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)

            perms[idx_e] = p_e
            if signs_arr is not None and s_e is not None:
                signs_arr[idx_e] = s_e

            w_e = float(exp_w[idx_e])
            p_t = torch.as_tensor(p_e, dtype=torch.long, device=dev)
            u_p = fu.index_select(0, p_t)
            d_p = fd.index_select(0, p_t)
            if s_e is not None:
                st = torch.as_tensor(s_e, dtype=torch.float32, device=dev).unsqueeze(1)
                u_p = u_p * st
                d_p = d_p * st
            next_tpl_u.add_(u_p, alpha=w_e)
            next_tpl_d.add_(d_p, alpha=w_e)
            if next_tpl_g is not None and fg is not None:
                next_tpl_g.add_(fg.index_select(0, p_t), alpha=w_e)
            del ge, ue, de, fg, fu, fd

        tpl_g, tpl_u, tpl_d = next_tpl_g, next_tpl_u, next_tpl_d
        if np.array_equal(perms, prev_perms) and (
            signs_arr is None or (prev_signs is not None and np.array_equal(signs_arr, prev_signs))
        ):
            converged = True
            break

    # Final streaming stats pass in O(1) RAM
    a_mean_g = torch.zeros((d_ff, d_model), dtype=torch.float64, device=dev) if w_mean_g is not None else None
    a_mean_u = torch.zeros((d_ff, d_model), dtype=torch.float64, device=dev)
    a_mean_d = torch.zeros((d_model, d_ff), dtype=torch.float64, device=dev)
    for idx_e, eid in enumerate(ids):
        ge, ue, de = get_expert_triple(eid)
        ga_e, ua_e, da_e = apply_swiglu_symmetry(
            ge, ue, de, perms[idx_e], signs=signs_arr[idx_e] if signs_arr is not None else None
        )
        a_mean_u.add_(ua_e.detach().to(torch.float64), alpha=1.0 / float(n_exp))
        a_mean_d.add_(da_e.detach().to(torch.float64), alpha=1.0 / float(n_exp))
        if a_mean_g is not None and ga_e is not None:
            a_mean_g.add_(ga_e.detach().to(torch.float64), alpha=1.0 / float(n_exp))

    aln_mean_sq = float(a_mean_u.pow(2).sum().item() + a_mean_d.pow(2).sum().item())
    if a_mean_g is not None:
        aln_mean_sq += float(a_mean_g.pow(2).sum().item())
    res_sq_after = max(0.0, sum_sq_total - float(n_exp) * aln_mean_sq)
    var_after = res_sq_after / (float(n_exp) * n_params_per_exp)
    norm_after = math.sqrt(res_sq_after)
    obj_hist.append(res_sq_after)

    var_red = (1.0 - var_after / var_before) if var_before > 1e-12 else 0.0
    norm_red_pct = (100.0 * (1.0 - norm_after / norm_before)) if norm_before > 1e-12 else 0.0
    elapsed = (time.perf_counter() - t0) * 1000.0

    return AlignmentResult(
        method_used=f"streaming_{chosen}",
        activation=act,
        num_experts=n_exp,
        d_ff=d_ff,
        d_model=d_model,
        permutations=perms,
        signs=signs_arr,
        up_down_scales=None,
        gate_up_scales=None,
        residual_var_before=var_before,
        residual_var_after=var_after,
        residual_norm_before=norm_before,
        residual_norm_after=norm_after,
        variance_reduction_ratio=var_red,
        residual_norm_reduction_pct=norm_red_pct,
        mean_expert_cosine_before=0.0,
        mean_expert_cosine_after=0.0,
        residual_entropy_bits_before=0.0,
        residual_entropy_bits_after=0.0,
        objective_history=obj_hist,
        iterations=iters_done,
        converged=converged,
        sinkhorn_max_marginal_err=max_marg_err,
        max_functional_err=None,
        elapsed_ms=elapsed,
        extra_storage_bytes=0,
        extra_runtime_ops=0,
    )


# =============================================================================
# 8. Cross-Layer FFN, Attention Head (MHA/GQA + RoPE), & 4D MoE Cube Aligners
# =============================================================================


def _adjacent_stack_metrics(tensors: list[Any]) -> tuple[float, float]:
    """Return `(mean_adjacent_cosine, mean_adjacent_diff_fro_norm)` over a sequence of layer tensors."""
    import torch
    import torch.nn.functional as F

    if len(tensors) <= 1:
        return 1.0, 0.0
    cos_vals = []
    diff_vals = []
    for i in range(1, len(tensors)):
        a = tensors[i - 1].detach().to(torch.float32).reshape(1, -1)
        b = tensors[i].detach().to(torch.float32).reshape(1, -1)
        cos_vals.append(float(F.cosine_similarity(a, b).item()))
        diff_vals.append(float(torch.linalg.norm(b - a).item()))
    return sum(cos_vals) / len(cos_vals), sum(diff_vals) / len(diff_vals)


def align_cross_layer_ffn_layers(
    gates: Sequence[Any] | Any | None,
    ups: Sequence[Any] | Any,
    downs: Sequence[Any] | Any,
    *,
    method: str = "auto",
    reference: str = "chain",
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    max_iters: int = 5,
    sinkhorn_reg: float = 0.05,
    sinkhorn_iters: int = 40,
    sinkhorn_rounding: str = "hybrid",
    hungarian_max_dff: int = 1024,
) -> tuple[tuple[Any, Any, Any], CrossLayerFFNAlignmentResult]:
    """Align adjacent Transformer FFN layers `(W_g^{(l)}, W_u^{(l)}, W_d^{(l)})` via `S_{d_ff}`.

    Modes:
      - `reference="chain"`: sequentially aligns layer `l` to aligned layer `l - 1` (optimal for
        Wave 14A recursive `SO(8)` Lie-Transport `W_l ~= Q_l W_{l-1} R_l^T + Delta_l`).
      - `reference="consensus"`: jointly aligns all `L` layers to a shared Frechet barycenter
        (optimal for Wave 14A `depth_dct` and Wave 19A `Fractal3DCubeCompressor`).
    Exact `0.0` functional error for every single layer!
    """
    import torch

    t0 = time.perf_counter()
    ref_mode = str(reference).strip().lower()
    if ref_mode not in SUPPORTED_CROSS_LAYER_REFS:
        raise ValueError(f"Unsupported reference {reference!r}; expected one of {SUPPORTED_CROSS_LAYER_REFS}")
    act = _normalize_activation(activation)
    meth = str(method).strip().lower()
    if meth not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")

    is_tensor_input = isinstance(ups, torch.Tensor)
    u_stack = ups if is_tensor_input else torch.stack(list(ups), dim=0)
    d_stack = downs if isinstance(downs, torch.Tensor) else torch.stack(list(downs), dim=0)
    g_stack = (
        None
        if gates is None
        else (gates if isinstance(gates, torch.Tensor) else torch.stack(list(gates), dim=0))
    )
    g_stack, u_stack, d_stack, n_layers, d_ff, d_model = _validate_moe_stacks(g_stack, u_stack, d_stack)
    dev = u_stack.device

    def _concat_layer(idx_l: int, gs: Any, us: Any, ds: Any) -> Any:
        parts = [us[idx_l].reshape(-1), ds[idx_l].t().reshape(-1)]
        if gs is not None:
            parts.insert(0, gs[idx_l].reshape(-1))
        return torch.cat(parts, dim=0)

    before_vecs = [_concat_layer(l, g_stack, u_stack, d_stack) for l in range(n_layers)]
    adj_cos_before, adj_diff_before = _adjacent_stack_metrics(before_vecs)
    var_before = compute_cross_expert_stats_numpy(
        g_stack.detach().to(torch.float32).cpu().numpy() if g_stack is not None else None,
        u_stack.detach().to(torch.float32).cpu().numpy(),
        d_stack.detach().to(torch.float32).cpu().numpy(),
    )["residual_var"]

    chosen = ("hungarian" if d_ff <= int(hungarian_max_dff) else "sinkhorn") if meth == "auto" else meth
    eff_sign = bool(sign_symmetry) and (act in ("silu", "swiglu", "reglu", "bilinear", "linear"))

    if ref_mode == "consensus":
        if chosen == "hungarian":
            (g_aln, u_aln, d_aln), a_res = align_moe_experts_hungarian(
                g_stack,
                u_stack,
                d_stack,
                sign_symmetry=eff_sign,
                diagonal_rescale=diagonal_rescale,
                activation=act,
                max_iters=max_iters,
                init_mode="first",
            )
        else:
            (g_aln, u_aln, d_aln), a_res = align_moe_experts_sinkhorn(
                g_stack,
                u_stack,
                d_stack,
                reg=sinkhorn_reg,
                sinkhorn_iters=sinkhorn_iters,
                rounding=sinkhorn_rounding,
                sign_symmetry=eff_sign,
                diagonal_rescale=diagonal_rescale,
                activation=act,
                max_iters=max_iters,
                init_mode="first",
            )
        perms = a_res.permutations
        signs_arr = a_res.signs
        scales_arr = a_res.up_down_scales
    else:
        # Chain mode: layer 0 is fixed anchor, align layer l directly to aligned layer l-1
        from scipy.optimize import linear_sum_assignment

        g_aln = g_stack.clone() if g_stack is not None else None
        u_aln = u_stack.clone()
        d_aln = d_stack.clone()
        perms = np.tile(np.arange(d_ff, dtype=np.int64), (n_layers, 1))
        signs_arr = np.ones((n_layers, d_ff), dtype=np.int8) if eff_sign else None
        scales_arr = np.ones((n_layers, d_ff), dtype=np.float32) if diagonal_rescale else None

        for l in range(1, n_layers):
            prev_g = g_aln[l - 1].detach().to(torch.float32) if g_aln is not None else None
            prev_u = u_aln[l - 1].detach().to(torch.float32)
            prev_d = d_aln[l - 1].detach().to(torch.float32).t()

            cur_g = g_stack[l].detach().to(torch.float32) if g_stack is not None else None
            cur_u = u_stack[l].detach().to(torch.float32)
            cur_d = d_stack[l].detach().to(torch.float32).t()

            cost_mat, b_dot = _compute_pairwise_cost_matrix(
                prev_g, prev_u, prev_d, cur_g, cur_u, cur_d, sign_symmetry=eff_sign
            )
            if chosen == "hungarian":
                r_ind, c_ind = linear_sum_assignment(cost_mat.detach().cpu().numpy().astype(np.float64))
                p_l = np.empty((d_ff,), dtype=np.int64)
                p_l[r_ind] = c_ind
            else:
                plan, _ = sinkhorn_knopp_ot(cost_mat, reg=sinkhorn_reg, max_iters=sinkhorn_iters)
                p_l = project_transport_to_permutation(plan, rounding=sinkhorn_rounding, cost=cost_mat)
            perms[l] = p_l

            s_l: np.ndarray | None = None
            if eff_sign and signs_arr is not None and b_dot is not None:
                b_sel = b_dot[
                    torch.arange(d_ff, dtype=torch.long, device=dev),
                    torch.as_tensor(p_l, dtype=torch.long, device=dev),
                ]
                s_l = np.where(b_sel.detach().cpu().numpy() >= 0.0, 1, -1).astype(np.int8)
                signs_arr[l] = s_l

            r_l: np.ndarray | None = None
            if diagonal_rescale and scales_arr is not None:
                p_t = torch.as_tensor(p_l, dtype=torch.long, device=dev)
                u_p = cur_u.index_select(0, p_t)
                d_p = cur_d.index_select(0, p_t)
                if s_l is not None:
                    st = torch.as_tensor(s_l, dtype=torch.float32, device=dev).unsqueeze(1)
                    u_p = u_p * st
                    d_p = d_p * st
                s_fit, r_fit = fit_exact_diagonal_gauge(u_p, d_p, prev_u, prev_d, allow_sign=eff_sign)
                r_l = r_fit.detach().cpu().numpy().astype(np.float32)
                scales_arr[l] = r_l
                if eff_sign and signs_arr is not None:
                    s_fit_np = s_fit.detach().cpu().numpy().astype(np.int8)
                    s_l = s_fit_np if s_l is None else (s_l.astype(np.int16) * s_fit_np.astype(np.int16)).astype(np.int8)
                    signs_arr[l] = s_l

            gl, ul, dl = apply_swiglu_symmetry(
                g_stack[l] if g_stack is not None else None,
                u_stack[l],
                d_stack[l],
                p_l,
                signs=s_l,
                up_down_scales=r_l,
            )
            if g_aln is not None and gl is not None:
                g_aln[l] = gl
            u_aln[l] = ul
            d_aln[l] = dl

    after_vecs = [_concat_layer(l, g_aln, u_aln, d_aln) for l in range(n_layers)]
    adj_cos_after, adj_diff_after = _adjacent_stack_metrics(after_vecs)
    var_after = compute_cross_expert_stats_numpy(
        g_aln.detach().to(torch.float32).cpu().numpy() if g_aln is not None else None,
        u_aln.detach().to(torch.float32).cpu().numpy(),
        d_aln.detach().to(torch.float32).cpu().numpy(),
    )["residual_var"]

    elapsed = (time.perf_counter() - t0) * 1000.0
    res = CrossLayerFFNAlignmentResult(
        method_used=chosen,
        reference_mode=ref_mode,
        activation=act,
        num_layers=n_layers,
        d_ff=d_ff,
        d_model=d_model,
        permutations=perms,
        signs=signs_arr,
        up_down_scales=scales_arr,
        adjacent_cosine_before=adj_cos_before,
        adjacent_cosine_after=adj_cos_after,
        adjacent_diff_norm_before=adj_diff_before,
        adjacent_diff_norm_after=adj_diff_after,
        cross_layer_var_before=var_before,
        cross_layer_var_after=var_after,
        elapsed_ms=elapsed,
        extra_storage_bytes=0,
        extra_runtime_ops=0,
    )
    if is_tensor_input:
        return (g_aln, u_aln, d_aln), res
    g_list = [g_aln[l] for l in range(n_layers)] if g_aln is not None else None
    u_list = [u_aln[l] for l in range(n_layers)]
    d_list = [d_aln[l] for l in range(n_layers)]
    return (g_list, u_list, d_list), res


def align_cross_layer_attention_heads(
    q_weights: Sequence[Any],
    k_weights: Sequence[Any],
    v_weights: Sequence[Any],
    o_weights: Sequence[Any],
    *,
    num_q_heads: int,
    num_kv_heads: int | None = None,
    q_biases: Sequence[Any] | None = None,
    k_biases: Sequence[Any] | None = None,
    v_biases: Sequence[Any] | None = None,
    reference: str = "chain",
    align_vo_channels: bool = False,
    max_iters: int = 4,
) -> tuple[dict[str, list[Any]], CrossLayerAttentionAlignmentResult]:
    """Exact cross-layer MHA/GQA Attention Head (+ optional RoPE-safe V/O channel) permutation aligner.

    Solves the exact wreath-product symmetry group `S_{n_kv} wr S_g` (`g = num_q_heads // num_kv_heads`)
    via hierarchical exact linear assignment (outer `n_kv x n_kv` LAP over optimal inner `g x g` LAPs),
    plus optional per-KV-group `S_{head_dim}` value/output channel permutation.

    Preserves EXACT `0.0` functional invariance even under RoPE, GQA, causal masking, and Q/K/V biases!
    """
    from scipy.optimize import linear_sum_assignment
    import torch

    t0 = time.perf_counter()
    ref_mode = str(reference).strip().lower()
    if ref_mode not in SUPPORTED_CROSS_LAYER_REFS:
        raise ValueError(f"Unsupported reference {reference!r}; expected one of {SUPPORTED_CROSS_LAYER_REFS}")

    n_layers = len(q_weights)
    if n_layers < 1 or not (len(k_weights) == len(v_weights) == len(o_weights) == n_layers):
        raise ValueError("q_weights, k_weights, v_weights, o_weights must be non-empty sequences of equal length")

    n_q = int(num_q_heads)
    n_kv = int(num_q_heads) if num_kv_heads is None else int(num_kv_heads)
    if n_q < 1 or n_kv < 1 or (n_q % n_kv) != 0:
        raise ValueError(f"num_q_heads ({n_q}) must be a positive multiple of num_kv_heads ({n_kv})")
    group_size = n_q // n_kv

    q0 = q_weights[0]
    d_q, d_model = int(q0.shape[0]), int(q0.shape[1])
    if d_q % n_q != 0:
        raise ValueError(f"W_q out_features ({d_q}) not divisible by num_q_heads ({n_q})")
    head_dim = d_q // n_q
    d_kv = n_kv * head_dim

    for l in range(n_layers):
        if tuple(q_weights[l].shape) != (d_q, d_model):
            raise ValueError(f"Layer {l} W_q shape {tuple(q_weights[l].shape)} != ({d_q}, {d_model})")
        if tuple(k_weights[l].shape) != (d_kv, d_model):
            raise ValueError(f"Layer {l} W_k shape {tuple(k_weights[l].shape)} != ({d_kv}, {d_model})")
        if tuple(v_weights[l].shape) != (d_kv, d_model):
            raise ValueError(f"Layer {l} W_v shape {tuple(v_weights[l].shape)} != ({d_kv}, {d_model})")
        if tuple(o_weights[l].shape) != (d_model, d_q):
            raise ValueError(f"Layer {l} W_o shape {tuple(o_weights[l].shape)} != ({d_model}, {d_q})")

    def _pack_layer_vec(qw: Any, kw: Any, vw: Any, ow: Any) -> Any:
        return torch.cat(
            (qw.reshape(-1), kw.reshape(-1), vw.reshape(-1), ow.reshape(-1)),
            dim=0,
        )

    before_vecs = [_pack_layer_vec(q_weights[l], k_weights[l], v_weights[l], o_weights[l]) for l in range(n_layers)]
    adj_cos_before, adj_diff_before = _adjacent_stack_metrics(before_vecs)

    def _decompose_heads(qw: Any, kw: Any, vw: Any, ow: Any) -> tuple[Any, Any, Any, Any]:
        qf = qw.detach().to(torch.float32).reshape(n_kv, group_size, head_dim, d_model)
        kf = kw.detach().to(torch.float32).reshape(n_kv, head_dim, d_model)
        vf = vw.detach().to(torch.float32).reshape(n_kv, head_dim, d_model)
        of = ow.detach().to(torch.float32).reshape(d_model, n_kv, group_size, head_dim).permute(1, 2, 3, 0).contiguous()
        return qf, kf, vf, of

    def _match_layer_to_ref(
        ref_q: Any,
        ref_k: Any,
        ref_v: Any,
        ref_o: Any,
        src_q: Any,
        src_k: Any,
        src_v: Any,
        src_o: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Compute exact wreath-product cost matrix C_group[c_ref, c_src]
        kv_ref_flat = torch.cat((ref_k.reshape(n_kv, -1), ref_v.reshape(n_kv, -1)), dim=1)
        kv_src_flat = torch.cat((src_k.reshape(n_kv, -1), src_v.reshape(n_kv, -1)), dim=1)
        kv_cost = (
            kv_ref_flat.pow(2).sum(dim=1, keepdim=True)
            + kv_src_flat.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * (kv_ref_flat @ kv_src_flat.t())
        ).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)

        qo_ref_flat = torch.cat((ref_q.reshape(n_kv, group_size, -1), ref_o.reshape(n_kv, group_size, -1)), dim=2)
        qo_src_flat = torch.cat((src_q.reshape(n_kv, group_size, -1), src_o.reshape(n_kv, group_size, -1)), dim=2)
        qo_ref_sq = qo_ref_flat.pow(2).sum(dim=2)  # (n_kv, g)
        qo_src_sq = qo_src_flat.pow(2).sum(dim=2)  # (n_kv, g)

        group_cost = np.empty((n_kv, n_kv), dtype=np.float64)
        inner_perms: dict[tuple[int, int], np.ndarray] = {}
        for c_ref in range(n_kv):
            for c_src in range(n_kv):
                if group_size == 1:
                    dot = float((qo_ref_flat[c_ref, 0] * qo_src_flat[c_src, 0]).sum().item())
                    d_qo = max(0.0, float(qo_ref_sq[c_ref, 0].item() + qo_src_sq[c_src, 0].item()) - 2.0 * dot)
                    group_cost[c_ref, c_src] = kv_cost[c_ref, c_src] + d_qo
                    inner_perms[(c_ref, c_src)] = np.array([0], dtype=np.int64)
                else:
                    sub_c = (
                        qo_ref_sq[c_ref].unsqueeze(1)
                        + qo_src_sq[c_src].unsqueeze(0)
                        - 2.0 * (qo_ref_flat[c_ref] @ qo_src_flat[c_src].t())
                    ).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
                    ri, ci = linear_sum_assignment(sub_c)
                    sig = np.empty((group_size,), dtype=np.int64)
                    sig[ri] = ci
                    inner_perms[(c_ref, c_src)] = sig
                    group_cost[c_ref, c_src] = kv_cost[c_ref, c_src] + float(sub_c[ri, ci].sum())

        r_kv, c_kv = linear_sum_assignment(group_cost)
        pi_kv = np.empty((n_kv,), dtype=np.int64)
        pi_kv[r_kv] = c_kv

        pi_q = np.empty((n_q,), dtype=np.int64)
        for c_ref in range(n_kv):
            c_src = int(pi_kv[c_ref])
            sig = inner_perms[(c_ref, c_src)]
            for r in range(group_size):
                pi_q[c_ref * group_size + r] = c_src * group_size + int(sig[r])
        return validate_permutation(pi_kv, n=n_kv), validate_permutation(pi_q, n=n_q)

    def _apply_head_perm(
        qw: Any,
        kw: Any,
        vw: Any,
        ow: Any,
        pi_kv: np.ndarray,
        pi_q: np.ndarray,
        vo_perms: np.ndarray | None,
        qb: Any | None = None,
        kb: Any | None = None,
        vb: Any | None = None,
    ) -> tuple[Any, Any, Any, Any, Any | None, Any | None, Any | None]:
        dev_l = qw.device
        idx_kv = torch.as_tensor(pi_kv, dtype=torch.long, device=dev_l)
        idx_q = torch.as_tensor(pi_q, dtype=torch.long, device=dev_l)

        q_h = qw.reshape(n_q, head_dim, d_model).index_select(0, idx_q)
        k_h = kw.reshape(n_kv, head_dim, d_model).index_select(0, idx_kv)
        v_h = vw.reshape(n_kv, head_dim, d_model).index_select(0, idx_kv)
        o_h = ow.reshape(d_model, n_q, head_dim).index_select(1, idx_q)

        qb_o = qb.reshape(n_q, head_dim).index_select(0, idx_q) if qb is not None else None
        kb_o = kb.reshape(n_kv, head_dim).index_select(0, idx_kv) if kb is not None else None
        vb_o = vb.reshape(n_kv, head_dim).index_select(0, idx_kv) if vb is not None else None

        if vo_perms is not None:
            v_h = v_h.clone()
            o_h = o_h.clone()
            if vb_o is not None:
                vb_o = vb_o.clone()
            for c in range(n_kv):
                tau = torch.as_tensor(validate_permutation(vo_perms[c], n=head_dim), dtype=torch.long, device=dev_l)
                v_h[c] = v_h[c].index_select(0, tau)
                if vb_o is not None:
                    vb_o[c] = vb_o[c].index_select(0, tau)
                for r in range(group_size):
                    qh_idx = c * group_size + r
                    o_h[:, qh_idx, :] = o_h[:, qh_idx, :].index_select(1, tau)

        return (
            q_h.reshape(d_q, d_model).contiguous(),
            k_h.reshape(d_kv, d_model).contiguous(),
            v_h.reshape(d_kv, d_model).contiguous(),
            o_h.reshape(d_model, d_q).contiguous(),
            qb_o.reshape(d_q).contiguous() if qb_o is not None else None,
            kb_o.reshape(d_kv).contiguous() if kb_o is not None else None,
            vb_o.reshape(d_kv).contiguous() if vb_o is not None else None,
        )

    kv_perms = np.tile(np.arange(n_kv, dtype=np.int64), (n_layers, 1))
    q_perms = np.tile(np.arange(n_q, dtype=np.int64), (n_layers, 1))
    vo_perms_all: np.ndarray | None = (
        np.tile(np.arange(head_dim, dtype=np.int64), (n_layers, n_kv, 1)) if align_vo_channels else None
    )

    decomposed = [_decompose_heads(q_weights[l], k_weights[l], v_weights[l], o_weights[l]) for l in range(n_layers)]

    if ref_mode == "chain":
        prev_q, prev_k, prev_v, prev_o = decomposed[0]
        for l in range(1, n_layers):
            src_q, src_k, src_v, src_o = decomposed[l]
            pi_kv, pi_q = _match_layer_to_ref(prev_q, prev_k, prev_v, prev_o, src_q, src_k, src_v, src_o)
            kv_perms[l] = pi_kv
            q_perms[l] = pi_q

            # Permute layer l into aligned coordinates to become reference for l + 1
            qa, ka, va, oa, _, _, _ = _apply_head_perm(
                q_weights[l], k_weights[l], v_weights[l], o_weights[l], pi_kv, pi_q, None
            )
            cur_q, cur_k, cur_v, cur_o = _decompose_heads(qa, ka, va, oa)

            if align_vo_channels and vo_perms_all is not None:
                for c in range(n_kv):
                    # Joint V[c] (head_dim, d_model) + O[c, 0..g-1] (head_dim, g * d_model)
                    ref_vo = torch.cat(
                        (prev_v[c], prev_o[c].permute(1, 0, 2).reshape(head_dim, -1)),
                        dim=1,
                    )
                    src_vo = torch.cat(
                        (cur_v[c], cur_o[c].permute(1, 0, 2).reshape(head_dim, -1)),
                        dim=1,
                    )
                    c_vo = (
                        ref_vo.pow(2).sum(dim=1, keepdim=True)
                        + src_vo.pow(2).sum(dim=1).unsqueeze(0)
                        - 2.0 * (ref_vo @ src_vo.t())
                    ).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
                    ri, ci = linear_sum_assignment(c_vo)
                    tau = np.empty((head_dim,), dtype=np.int64)
                    tau[ri] = ci
                    vo_perms_all[l, c] = tau
                qa, ka, va, oa, _, _, _ = _apply_head_perm(
                    q_weights[l], k_weights[l], v_weights[l], o_weights[l], pi_kv, pi_q, vo_perms_all[l]
                )
                cur_q, cur_k, cur_v, cur_o = _decompose_heads(qa, ka, va, oa)

            prev_q, prev_k, prev_v, prev_o = cur_q, cur_k, cur_v, cur_o
    else:
        # Consensus mode: iteratively align all layers to Frechet template anchored at layer 0
        ref_q, ref_k, ref_v, ref_o = decomposed[0]
        for it in range(max(1, int(max_iters))):
            prev_kv = kv_perms.copy()
            prev_q_p = q_perms.copy()
            sum_q = torch.zeros_like(ref_q)
            sum_k = torch.zeros_like(ref_k)
            sum_v = torch.zeros_like(ref_v)
            sum_o = torch.zeros_like(ref_o)
            for l in range(n_layers):
                if it == 0 and l == 0:
                    pi_kv = np.arange(n_kv, dtype=np.int64)
                    pi_q = np.arange(n_q, dtype=np.int64)
                else:
                    pi_kv, pi_q = _match_layer_to_ref(ref_q, ref_k, ref_v, ref_o, *decomposed[l])
                kv_perms[l] = pi_kv
                q_perms[l] = pi_q
                qa, ka, va, oa, _, _, _ = _apply_head_perm(
                    q_weights[l], k_weights[l], v_weights[l], o_weights[l], pi_kv, pi_q, None
                )
                dq, dk, dv, do = _decompose_heads(qa, ka, va, oa)
                sum_q.add_(dq, alpha=1.0 / float(n_layers))
                sum_k.add_(dk, alpha=1.0 / float(n_layers))
                sum_v.add_(dv, alpha=1.0 / float(n_layers))
                sum_o.add_(do, alpha=1.0 / float(n_layers))
            ref_q, ref_k, ref_v, ref_o = sum_q, sum_k, sum_v, sum_o
            if np.array_equal(kv_perms, prev_kv) and np.array_equal(q_perms, prev_q_p):
                break

        if align_vo_channels and vo_perms_all is not None:
            # Align each layer's V/O channels to layer 0's aligned V/O channels
            qa0, ka0, va0, oa0, _, _, _ = _apply_head_perm(
                q_weights[0], k_weights[0], v_weights[0], o_weights[0], kv_perms[0], q_perms[0], None
            )
            _, _, ref_v0, ref_o0 = _decompose_heads(qa0, ka0, va0, oa0)
            for l in range(1, n_layers):
                qa, ka, va, oa, _, _, _ = _apply_head_perm(
                    q_weights[l], k_weights[l], v_weights[l], o_weights[l], kv_perms[l], q_perms[l], None
                )
                _, _, cur_v, cur_o = _decompose_heads(qa, ka, va, oa)
                for c in range(n_kv):
                    ref_vo = torch.cat((ref_v0[c], ref_o0[c].permute(1, 0, 2).reshape(head_dim, -1)), dim=1)
                    src_vo = torch.cat((cur_v[c], cur_o[c].permute(1, 0, 2).reshape(head_dim, -1)), dim=1)
                    c_vo = (
                        ref_vo.pow(2).sum(dim=1, keepdim=True)
                        + src_vo.pow(2).sum(dim=1).unsqueeze(0)
                        - 2.0 * (ref_vo @ src_vo.t())
                    ).clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
                    ri, ci = linear_sum_assignment(c_vo)
                    tau = np.empty((head_dim,), dtype=np.int64)
                    tau[ri] = ci
                    vo_perms_all[l, c] = tau

    out_q: list[Any] = []
    out_k: list[Any] = []
    out_v: list[Any] = []
    out_o: list[Any] = []
    out_qb: list[Any] = []
    out_kb: list[Any] = []
    out_vb: list[Any] = []

    for l in range(n_layers):
        qa, ka, va, oa, qba, kba, vba = _apply_head_perm(
            q_weights[l],
            k_weights[l],
            v_weights[l],
            o_weights[l],
            kv_perms[l],
            q_perms[l],
            vo_perms_all[l] if vo_perms_all is not None else None,
            qb=q_biases[l] if q_biases is not None else None,
            kb=k_biases[l] if k_biases is not None else None,
            vb=v_biases[l] if v_biases is not None else None,
        )
        out_q.append(qa)
        out_k.append(ka)
        out_v.append(va)
        out_o.append(oa)
        if qba is not None:
            out_qb.append(qba)
        if kba is not None:
            out_kb.append(kba)
        if vba is not None:
            out_vb.append(vba)

    after_vecs = [_pack_layer_vec(out_q[l], out_k[l], out_v[l], out_o[l]) for l in range(n_layers)]
    adj_cos_after, adj_diff_after = _adjacent_stack_metrics(after_vecs)
    elapsed = (time.perf_counter() - t0) * 1000.0

    aligned_dict: dict[str, list[Any]] = {
        "q_weights": out_q,
        "k_weights": out_k,
        "v_weights": out_v,
        "o_weights": out_o,
    }
    if q_biases is not None:
        aligned_dict["q_biases"] = out_qb
    if k_biases is not None:
        aligned_dict["k_biases"] = out_kb
    if v_biases is not None:
        aligned_dict["v_biases"] = out_vb

    res = CrossLayerAttentionAlignmentResult(
        reference_mode=ref_mode,
        num_layers=n_layers,
        num_q_heads=n_q,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        d_model=d_model,
        kv_head_permutations=kv_perms,
        q_head_permutations=q_perms,
        vo_channel_permutations=vo_perms_all,
        adjacent_cosine_before=adj_cos_before,
        adjacent_cosine_after=adj_cos_after,
        adjacent_diff_norm_before=adj_diff_before,
        adjacent_diff_norm_after=adj_diff_after,
        elapsed_ms=elapsed,
        extra_storage_bytes=0,
        extra_runtime_ops=0,
    )
    return aligned_dict, res


def align_moe_4d_cube(
    gate_cube: Any,
    up_cube: Any,
    down_cube: Any,
    *,
    method: str = "auto",
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    activation: str = "silu",
    max_iters: int = 5,
    sinkhorn_reg: float = 0.05,
    sinkhorn_iters: int = 40,
    hungarian_max_dff: int = 1024,
) -> tuple[tuple[Any, Any, Any], dict[str, Any]]:
    """Jointly align a 4D `(L, E, d_ff, d_model)` MoE weight cube across ALL `(L * E)` slices!

    Prepares 4D MoE cubes for Wave 19A `Fractal3DCubeCompressor` and Wave 14A Lie-Transport by
    bringing every expert in every layer into ONE unified canonical neuron coordinate frame with
    `0.0` functional error, `0` extra runtime ops, and `0` extra bytes!
    """
    import torch

    if up_cube.ndim != 4 or down_cube.ndim != 4:
        raise ValueError(f"Expected 4D MoE cubes, got up={tuple(up_cube.shape)}, down={tuple(down_cube.shape)}")
    n_l, n_e, d_ff, d_model = (int(x) for x in up_cube.shape)
    if tuple(down_cube.shape) != (n_l, n_e, d_model, d_ff):
        raise ValueError(f"down_cube shape {tuple(down_cube.shape)} != ({n_l}, {n_e}, {d_model}, {d_ff})")
    if gate_cube is not None and tuple(gate_cube.shape) != (n_l, n_e, d_ff, d_model):
        raise ValueError(f"gate_cube shape {tuple(gate_cube.shape)} != ({n_l}, {n_e}, {d_ff}, {d_model})")

    g_flat = gate_cube.reshape(n_l * n_e, d_ff, d_model) if gate_cube is not None else None
    u_flat = up_cube.reshape(n_l * n_e, d_ff, d_model)
    d_flat = down_cube.reshape(n_l * n_e, d_model, d_ff)

    chosen = ("hungarian" if d_ff <= int(hungarian_max_dff) else "sinkhorn") if method == "auto" else method
    if chosen == "hungarian":
        (ga, ua, da), res = align_moe_experts_hungarian(
            g_flat,
            u_flat,
            d_flat,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            activation=activation,
            max_iters=max_iters,
        )
    else:
        (ga, ua, da), res = align_moe_experts_sinkhorn(
            g_flat,
            u_flat,
            d_flat,
            reg=sinkhorn_reg,
            sinkhorn_iters=sinkhorn_iters,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            activation=activation,
            max_iters=max_iters,
        )

    g_out = ga.reshape(n_l, n_e, d_ff, d_model).contiguous() if ga is not None else None
    u_out = ua.reshape(n_l, n_e, d_ff, d_model).contiguous()
    d_out = da.reshape(n_l, n_e, d_model, d_ff).contiguous()
    summary = res.to_manifest_dict()
    summary["num_layers"] = n_l
    summary["num_experts_per_layer"] = n_e
    summary["permutations_shape"] = [n_l, n_e, d_ff]
    return (g_out, u_out, d_out), summary


# =============================================================================
# 9. Synthetic Benchmarks & End-to-End Compression Impact Evaluator
# =============================================================================


def make_synthetic_permuted_swiglu_moe(
    num_experts: int = 16,
    d_ff: int = 128,
    d_model: int = 128,
    *,
    specialization_std: float = 0.22,
    low_rank_spec: int = 4,
    random_signs: bool = False,
    random_gauge_range: tuple[float, float] | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a realistic structured SwiGLU MoE layer with hidden per-expert neuron permutations."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    # Realistic Transformer SwiGLU weight scales (RMSNorm'd unit-RMS inputs -> O(0.3..1.0) outputs)
    scale = 0.5 / math.sqrt(float(d_model))
    scale_d = 0.5 / math.sqrt(float(d_ff))

    # Shared canonical neuron dictionary across experts
    base_g = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float32) * scale
    base_u = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float32) * scale
    base_d = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * scale_d

    # Shared low-rank specialization subspace (like real MoE domain specialization)
    r_spec = max(0, min(int(low_rank_spec), d_ff, d_model))
    if r_spec > 0:
        u_spec_g = torch.randn((d_ff, r_spec), generator=gen, dtype=torch.float32)
        v_spec_g = torch.randn((r_spec, d_model), generator=gen, dtype=torch.float32) * (scale / math.sqrt(r_spec))
        u_spec_u = torch.randn((d_ff, r_spec), generator=gen, dtype=torch.float32)
        v_spec_u = torch.randn((r_spec, d_model), generator=gen, dtype=torch.float32) * (scale / math.sqrt(r_spec))
        u_spec_d = torch.randn((d_model, r_spec), generator=gen, dtype=torch.float32)
        v_spec_d = torch.randn((r_spec, d_ff), generator=gen, dtype=torch.float32) * (scale_d / math.sqrt(r_spec))
    else:
        u_spec_g = v_spec_g = u_spec_u = v_spec_u = u_spec_d = v_spec_d = None

    gates = torch.empty((num_experts, d_ff, d_model), dtype=torch.float32)
    ups = torch.empty((num_experts, d_ff, d_model), dtype=torch.float32)
    downs = torch.empty((num_experts, d_model, d_ff), dtype=torch.float32)
    true_perms = np.empty((num_experts, d_ff), dtype=np.int64)
    true_signs = np.ones((num_experts, d_ff), dtype=np.int8)
    true_scales = np.ones((num_experts, d_ff), dtype=np.float32)

    for e in range(num_experts):
        wg = base_g + torch.randn((d_ff, d_model), generator=gen) * (scale * float(specialization_std))
        wu = base_u + torch.randn((d_ff, d_model), generator=gen) * (scale * float(specialization_std))
        wd = base_d + torch.randn((d_model, d_ff), generator=gen) * (scale_d * float(specialization_std))
        if r_spec > 0 and u_spec_g is not None:
            coeff = torch.randn((r_spec,), generator=gen) * 0.25
            wg = wg + (u_spec_g * coeff.unsqueeze(0)) @ v_spec_g
            wu = wu + (u_spec_u * coeff.unsqueeze(0)) @ v_spec_u
            wd = wd + (u_spec_d * coeff.unsqueeze(0)) @ v_spec_d

        perm = rng.permutation(d_ff).astype(np.int64) if e > 0 else np.arange(d_ff, dtype=np.int64)
        true_perms[e] = perm
        s_e: np.ndarray | None = None
        if random_signs and e > 0:
            s_e = rng.choice(np.array([-1, 1], dtype=np.int8), size=d_ff)
            true_signs[e] = s_e
        r_e: np.ndarray | None = None
        if random_gauge_range is not None and e > 0:
            lo_g, hi_g = float(random_gauge_range[0]), float(random_gauge_range[1])
            r_e = np.exp(rng.uniform(math.log(lo_g), math.log(hi_g), size=d_ff)).astype(np.float32)
            true_scales[e] = r_e

        ge, ue, de = apply_swiglu_symmetry(wg, wu, wd, perm, signs=s_e, up_down_scales=r_e)
        gates[e] = ge
        ups[e] = ue
        downs[e] = de

    router_weight = torch.randn((num_experts, d_model), generator=gen, dtype=torch.float32) * scale
    return {
        "gate_stack": gates,
        "up_stack": ups,
        "down_stack": downs,
        "router_weight": router_weight,
        "true_perms": true_perms,
        "true_signs": true_signs,
        "true_scales": true_scales,
    }


def make_synthetic_permuted_cross_layer_ffn(
    num_layers: int = 8,
    d_ff: int = 64,
    d_model: int = 64,
    *,
    drift_std: float = 0.12,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a smoothly evolving depth-correlated SwiGLU FFN stack scrambled by per-layer permutations."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    s_in = 1.0 / math.sqrt(float(d_model))
    s_ff = 1.0 / math.sqrt(float(d_ff))

    cur_g = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float32) * s_in
    cur_u = torch.randn((d_ff, d_model), generator=gen, dtype=torch.float32) * s_in
    cur_d = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * s_ff

    gates, ups, downs = [], [], []
    true_perms = np.empty((num_layers, d_ff), dtype=np.int64)
    for l in range(num_layers):
        if l > 0:
            cur_g = cur_g + torch.randn((d_ff, d_model), generator=gen) * (s_in * float(drift_std))
            cur_u = cur_u + torch.randn((d_ff, d_model), generator=gen) * (s_in * float(drift_std))
            cur_d = cur_d + torch.randn((d_model, d_ff), generator=gen) * (s_ff * float(drift_std))
        p = rng.permutation(d_ff).astype(np.int64) if l > 0 else np.arange(d_ff, dtype=np.int64)
        true_perms[l] = p
        gl, ul, dl = apply_swiglu_symmetry(cur_g, cur_u, cur_d, p)
        gates.append(gl)
        ups.append(ul)
        downs.append(dl)

    return {"gates": gates, "ups": ups, "downs": downs, "true_perms": true_perms}


def make_synthetic_permuted_cross_layer_attention(
    num_layers: int = 6,
    num_q_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    *,
    drift_std: float = 0.12,
    scramble_vo_channels: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a depth-correlated GQA/MHA attention stack scrambled by exact head/V-O permutations."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    d_q = num_q_heads * head_dim
    d_kv = num_kv_heads * head_dim
    d_model = d_q
    g_size = num_q_heads // num_kv_heads
    scale = 0.5 / math.sqrt(float(d_model))

    cur_q = torch.randn((d_q, d_model), generator=gen, dtype=torch.float32) * scale
    cur_k = torch.randn((d_kv, d_model), generator=gen, dtype=torch.float32) * scale
    cur_v = torch.randn((d_kv, d_model), generator=gen, dtype=torch.float32) * scale
    cur_o = torch.randn((d_model, d_q), generator=gen, dtype=torch.float32) * scale

    qs, ks, vs, os_ = [], [], [], []
    for l in range(num_layers):
        if l > 0:
            cur_q = cur_q + torch.randn((d_q, d_model), generator=gen) * (scale * float(drift_std))
            cur_k = cur_k + torch.randn((d_kv, d_model), generator=gen) * (scale * float(drift_std))
            cur_v = cur_v + torch.randn((d_kv, d_model), generator=gen) * (scale * float(drift_std))
            cur_o = cur_o + torch.randn((d_model, d_q), generator=gen) * (scale * float(drift_std))

        if l == 0:
            qs.append(cur_q.clone())
            ks.append(cur_k.clone())
            vs.append(cur_v.clone())
            os_.append(cur_o.clone())
            continue

        pi_kv = rng.permutation(num_kv_heads).astype(np.int64)
        pi_q = np.empty((num_q_heads,), dtype=np.int64)
        for c in range(num_kv_heads):
            inner = rng.permutation(g_size).astype(np.int64)
            for r in range(g_size):
                pi_q[c * g_size + r] = pi_kv[c] * g_size + inner[r]

        idx_kv = torch.as_tensor(pi_kv, dtype=torch.long)
        idx_q = torch.as_tensor(pi_q, dtype=torch.long)
        q_h = cur_q.reshape(num_q_heads, head_dim, d_model).index_select(0, idx_q)
        k_h = cur_k.reshape(num_kv_heads, head_dim, d_model).index_select(0, idx_kv)
        v_h = cur_v.reshape(num_kv_heads, head_dim, d_model).index_select(0, idx_kv)
        o_h = cur_o.reshape(d_model, num_q_heads, head_dim).index_select(1, idx_q)

        if scramble_vo_channels:
            v_h = v_h.clone()
            o_h = o_h.clone()
            for c in range(num_kv_heads):
                tau = torch.as_tensor(rng.permutation(head_dim).astype(np.int64), dtype=torch.long)
                v_h[c] = v_h[c].index_select(0, tau)
                for r in range(g_size):
                    o_h[:, c * g_size + r, :] = o_h[:, c * g_size + r, :].index_select(1, tau)

        qs.append(q_h.reshape(d_q, d_model).contiguous())
        ks.append(k_h.reshape(d_kv, d_model).contiguous())
        vs.append(v_h.reshape(d_kv, d_model).contiguous())
        os_.append(o_h.reshape(d_model, d_q).contiguous())

    return {
        "q_weights": qs,
        "k_weights": ks,
        "v_weights": vs,
        "o_weights": os_,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }


def _tucker_shared_basis_reconstruct(stack_3d: Any, rank: int) -> tuple[Any, Any, Any, float]:
    """Exact rank-r Cross-Expert Shared-Basis Tucker approximation `W_mean + U_r core_e V_r^T`."""
    import torch

    wf = stack_3d.detach().to(torch.float32)
    n_e, m, n = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    r = max(1, min(int(rank), m, n))
    w_mean = wf.mean(dim=0)
    deltas = wf - w_mean.unsqueeze(0)

    cov_row = torch.einsum("eik,ejk->ij", deltas, deltas) / float(n_e)
    cov_col = torch.einsum("eki,ekj->ij", deltas, deltas) / float(n_e)
    _, eig_u = torch.linalg.eigh(0.5 * (cov_row + cov_row.t()))
    _, eig_v = torch.linalg.eigh(0.5 * (cov_col + cov_col.t()))
    u_r = eig_u[:, -r:].flip(dims=[1]).contiguous()
    v_r = eig_v[:, -r:].flip(dims=[1]).contiguous()

    cores = torch.einsum("mi,emn,nj->eij", u_r, deltas, v_r)
    shared = torch.einsum("mi,eij,nj->emn", u_r, cores, v_r)
    recon = w_mean.unsqueeze(0) + shared
    rel_err = float(torch.linalg.norm(wf - recon).item()) / max(float(torch.linalg.norm(wf).item()), 1e-12)
    residuals = deltas - shared
    return recon, residuals, w_mean, rel_err


def evaluate_alignment_compression_impact(
    gate_stack: Any,
    up_stack: Any,
    down_stack: Any,
    *,
    method: str = "hungarian",
    sign_symmetry: bool = False,
    diagonal_rescale: bool = False,
    tucker_rank: int = 8,
    e8_modes: tuple[str, ...] = ("e8_1p6bit", "e8_2bit"),
    eval_tokens: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """End-to-end compression benchmark comparing unaligned vs OT-aligned experts at EQUAL bit budget.

    Evaluates:
      1. Exact SwiGLU functional invariance (`max_abs_err`).
      2. Cross-expert residual variance, Frobenius norm, pairwise cosine, and fixed-grid entropy.
      3. Rank-`r` Cross-Expert Shared-Basis Tucker SVD relative Frobenius error.
      4. Real `ActivationWeightedE8Compressor` (`e8_1p6bit` and `e8_2bit`) Shared-Basis SwiGLU
         strictly held-out OOS cosine & MSE at the EXACT SAME bit budget (`0` extra bytes!).
      5. Real `compress_e8_weight_with_tans` compressed bits/weight on residuals.
    """
    import torch
    import torch.nn.functional as F

    from .e8_lattice_compressor import ActivationWeightedE8Compressor
    from .tans_lattice_codec import compress_e8_weight_with_tans

    g0, u0, d0, n_e, d_ff, d_model = _validate_moe_stacks(gate_stack, up_stack, down_stack)
    if method == "hungarian":
        (g1, u1, d1), aln_res = align_moe_experts_hungarian(
            g0,
            u0,
            d0,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            verify_invariance=True,
            seed=seed,
        )
    else:
        (g1, u1, d1), aln_res = align_moe_experts_sinkhorn(
            g0,
            u0,
            d0,
            sign_symmetry=sign_symmetry,
            diagonal_rescale=diagonal_rescale,
            verify_invariance=True,
            seed=seed,
        )

    gen_oos = torch.Generator(device="cpu").manual_seed(int(seed) + 99_991)
    x_oos = torch.randn((int(eval_tokens), d_model), generator=gen_oos, dtype=torch.float32).to(u0.device)

    def _eval_variant(gs: Any, us: Any, ds: Any) -> dict[str, Any]:
        g_rec_t, g_res, _, g_tucker_err = _tucker_shared_basis_reconstruct(gs, tucker_rank)
        u_rec_t, u_res, _, u_tucker_err = _tucker_shared_basis_reconstruct(us, tucker_rank)
        d_rec_t, d_res, _, d_tucker_err = _tucker_shared_basis_reconstruct(ds, tucker_rank)
        mean_tucker_err = (g_tucker_err + u_tucker_err + d_tucker_err) / 3.0

        # True FP32 SwiGLU outputs on strictly held-out unseen probes
        y_true = [swiglu_forward(x_oos, gs[e], us[e], ds[e]) for e in range(n_e)]

        e8_report: dict[str, dict[str, float]] = {}
        for mode in e8_modes:
            cos_list = []
            mse_list = []
            total_e8_bytes = 0
            total_tans_bytes = 0
            total_weights = 0
            for e in range(n_e):
                pg = ActivationWeightedE8Compressor.compress(
                    g_res[e], mode=mode, tower_rank=0, use_hadamard=True, seed=seed + e
                )
                pu = ActivationWeightedE8Compressor.compress(
                    u_res[e], mode=mode, tower_rank=0, use_hadamard=True, seed=seed + 1000 + e
                )
                pd = ActivationWeightedE8Compressor.compress(
                    d_res[e], mode=mode, tower_rank=0, use_hadamard=True, seed=seed + 2000 + e
                )
                total_e8_bytes += int(pg.total_bytes + pu.total_bytes + pd.total_bytes)
                total_weights += int(gs[e].numel() + us[e].numel() + ds[e].numel())

                if mode in ("e8_1bit", "e8_1p6bit"):
                    tg = compress_e8_weight_with_tans(pg, backend="cpu")
                    tu = compress_e8_weight_with_tans(pu, backend="cpu")
                    td = compress_e8_weight_with_tans(pd, backend="cpu")
                    total_tans_bytes += int(tg.total_bytes + tu.total_bytes + td.total_bytes)

                g_hat = g_rec_t[e] + ActivationWeightedE8Compressor.dequantize(pg)
                u_hat = u_rec_t[e] + ActivationWeightedE8Compressor.dequantize(pu)
                d_hat = d_rec_t[e] + ActivationWeightedE8Compressor.dequantize(pd)
                y_hat = swiglu_forward(x_oos, g_hat, u_hat, d_hat)
                cos_list.append(
                    float(F.cosine_similarity(y_true[e].reshape(1, -1), y_hat.reshape(1, -1)).item())
                )
                mse_list.append(float((y_hat - y_true[e]).pow(2).mean().item()))

            entry: dict[str, float] = {
                "mean_swiglu_oos_cosine": sum(cos_list) / len(cos_list),
                "min_swiglu_oos_cosine": min(cos_list),
                "mean_swiglu_oos_mse": sum(mse_list) / len(mse_list),
                "e8_residual_bytes": float(total_e8_bytes),
                "e8_residual_bpw": 8.0 * float(total_e8_bytes) / float(max(1, total_weights)),
            }
            if total_tans_bytes > 0:
                entry["tans_residual_bytes"] = float(total_tans_bytes)
                entry["tans_residual_bpw"] = 8.0 * float(total_tans_bytes) / float(max(1, total_weights))
            e8_report[mode] = entry

        return {
            "tucker_rel_err_gate": g_tucker_err,
            "tucker_rel_err_up": u_tucker_err,
            "tucker_rel_err_down": d_tucker_err,
            "tucker_mean_rel_err": mean_tucker_err,
            "e8": e8_report,
        }

    return {
        "alignment": aln_res.to_manifest_dict(),
        "before": _eval_variant(g0, u0, d0),
        "after": _eval_variant(g1, u1, d1),
    }
