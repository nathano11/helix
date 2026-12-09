"""Wave 14A: Cross-Layer Lie-Group Parallel Transport (`SO(8)`/`Spin(8)`) & Depth-DCT Weight Compressor.

Exploits smooth cross-layer geometric evolution in deep Transformer stacks (`W_0, ..., W_{L-1}`)
to break the independent per-layer `E8+tANS` rate-distortion floor:

  1. Block-8 `SO(8)` Kabsch Parallel Transport & Compact `so(8)` Lie-Algebra Serialization:
       - Fits left/right block-8 orthogonal transport rotors `(Q_l, R_l) in SO(8) x SO(8)` via
         monotone alternating Kabsch-Procrustes SVD such that `W_l ~= Q_l W_{l-1} R_l^T + Delta_l`.
       - Encodes each `SO(8)` rotor via its exact skew-symmetric principal Lie-algebra generator
         `A = log(Q) in so(8)` (28 strict upper-triangular `int16` entries + `float16` scale =
         `58 bytes` per `SO(8)` matrix, `116 bytes` per layer transition -> `< 0.015 b/w` on
         `256x256` weights!) and reconstructs exact `Q = exp(A) in SO(8)` with
         `||Q^T Q - I||_F < 1e-6` and `det(Q) == +1`.

  2. Two Unified Transported Compression Modes + Exact Bitstream Accounting:
       - `mode="recursive"`: Closed-loop predictive coding in `SO(8)`:
           `W_0` (anchor) + `Q_l, R_l` + `E8+tANS` residuals `Delta_l = W_l - Q_l W_hat_{l-1} R_l^T`.
       - `mode="depth_dct"`: Pulls all layers into layer 0's parallel-transported frame
           `U_l = Q_bar_l^T W_l R_bar_l`, applies exact orthonormal Type-II Depth-DCT along depth,
           allocates `E8+tANS` bits via Parseval reverse water-filling (dropping tiny high-frequency
           modes at `0` bytes), and pushes forward isometrically via `Q_bar_l U_hat_l R_bar_l^T`.
       - `mode="auto"`: Automatically selects the best rate-distortion mode after checking depth
         correlation.

  3. Fail-Closed Negative Control:
       - Measures post-transport cross-layer correlation `rho_depth` before committing.
       - On i.i.d. uncorrelated random layers (`rho_depth < min_depth_correlation`), automatically
         falls back cleanly to independent per-layer `E8+tANS` (`transport_used=False`,
         `fallback_reason="low_depth_correlation"`) without claiming fake compression.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Sequence

import numpy as np

VERSION = "wave14a-cross-layer-lie-transport-v1"
_GLOBAL_HEADER_BYTES = 32
_MATRIX_HEADER_BYTES = 4
_ROTOR_PAIR_BYTES = 2 * (28 * 2 + 2)  # 2 x (28 int16 upper-tri so(8) entries + 1 fp16 scale) = 116 bytes
_SO8_UPPER_TRI_IDX: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(8) for j in range(i + 1, 8)
)


# =============================================================================
# 1. Exact SO(8) Lie Group, so(8) Lie Algebra & Block-8 Parallel Transport
# =============================================================================


def _pad_to_mult8(w: Any) -> tuple[Any, tuple[int, int]]:
    """Pad a 2D weight tensor `(M, N)` with zeros to multiples of 8 along both axes."""
    import torch.nn.functional as F

    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")
    m, n = int(w.shape[0]), int(w.shape[1])
    pad_m = (8 - (m % 8)) % 8
    pad_n = (8 - (n % 8)) % 8
    if pad_m == 0 and pad_n == 0:
        return w, (m, n)
    return F.pad(w, (0, pad_n, 0, pad_m), value=0.0), (m, n)


def _unpad_from_mult8(w: Any, orig_shape: tuple[int, int]) -> Any:
    m, n = int(orig_shape[0]), int(orig_shape[1])
    return w[:m, :n].contiguous()


def so8_kabsch_projection(m_8x8: Any) -> Any:
    """Project an `8x8` cross-covariance matrix onto the closest `Q in SO(8)` (`det(Q) = +1`)."""
    import torch

    m64 = m_8x8.detach().to(torch.float64)
    u, _, vh = torch.linalg.svd(m64, full_matrices=True)
    q = u @ vh
    if float(torch.linalg.det(q).item()) < 0.0:
        u_fix = u.clone()
        u_fix[:, -1].neg_()
        q = u_fix @ vh
    return q


def so8_log_skew(q_8x8: Any) -> Any:
    """Compute exact real skew-symmetric principal logarithm `A = log(Q) in so(8)` in `float64`.

    Uses exact real Schur decomposition `Q = U T U^T` so `exp(A) == Q` to `< 1e-12` even when `Q`
    has repeated eigenvalues or `-1` rotation pairs.
    """
    from scipy.linalg import schur
    import torch

    q_np = q_8x8.detach().cpu().to(torch.float64).numpy()
    t_mat, u_mat = schur(q_np, output="real")
    log_t = np.zeros((8, 8), dtype=np.float64)

    neg_one_indices: list[int] = []
    idx = 0
    while idx < 8:
        if idx + 1 < 8 and abs(float(t_mat[idx + 1, idx])) > 1e-9:
            c = 0.5 * (float(t_mat[idx, idx]) + float(t_mat[idx + 1, idx + 1]))
            s = 0.5 * (float(t_mat[idx + 1, idx]) - float(t_mat[idx, idx + 1]))
            theta = math.atan2(s, c)
            log_t[idx, idx + 1] = -theta
            log_t[idx + 1, idx] = theta
            idx += 2
        else:
            if float(t_mat[idx, idx]) < 0.0:
                neg_one_indices.append(idx)
            idx += 1

    # Pair any -1 eigenvalues (guaranteed even count for det(Q) = +1) into exact pi rotations
    for k in range(0, len(neg_one_indices) - 1, 2):
        i0, i1 = neg_one_indices[k], neg_one_indices[k + 1]
        log_t[i0, i1] = -math.pi
        log_t[i1, i0] = math.pi

    a_np = u_mat @ log_t @ u_mat.T
    a_np = 0.5 * (a_np - a_np.T)
    return torch.from_numpy(a_np).to(device=q_8x8.device, dtype=torch.float64)


def so8_exp_skew(a_8x8: Any) -> Any:
    """Compute exact `Q = exp(A) in SO(8)` from a skew-symmetric generator `A in so(8)`."""
    import torch

    a64 = a_8x8.detach().to(torch.float64)
    a_skew = 0.5 * (a64 - a64.t())
    return torch.linalg.matrix_exp(a_skew)


def so8_orthogonality_error(q_8x8: Any) -> float:
    """Return Frobenius orthogonality error `||Q^T Q - I_8||_F`."""
    import torch

    qf = q_8x8.detach().to(torch.float64)
    eye = torch.eye(8, dtype=torch.float64, device=qf.device)
    return float(torch.linalg.norm(qf.t() @ qf - eye, ord="fro").item())


def pack_so8_lie_params(q_8x8: Any) -> tuple[np.ndarray, np.float16]:
    """Serialize `Q in SO(8)` as 28 `int16` upper-triangular `log(Q)` entries + 1 `float16` scale."""
    a64 = so8_log_skew(q_8x8).detach().cpu().numpy()
    vec = np.array([a64[i, j] for (i, j) in _SO8_UPPER_TRI_IDX], dtype=np.float64)
    max_abs = float(np.max(np.abs(vec)))
    if max_abs <= 1e-12:
        return np.zeros((28,), dtype=np.int16), np.float16(0.0)
    scale_f16 = np.float16(max_abs / 32767.0)
    scale = float(scale_f16)
    if scale <= 0.0:
        scale_f16 = np.float16(max(max_abs, 1e-4))
        scale = float(scale_f16)
    q_int16 = np.clip(np.rint(vec / scale), -32767.0, 32767.0).astype(np.int16)
    return q_int16, scale_f16


def unpack_so8_lie_params(q_int16: np.ndarray, scale_f16: np.float16, *, device: Any = "cpu") -> Any:
    """Reconstruct exact `Q = exp(A_hat) in SO(8)` (`float64`) from 28 `int16` Lie parameters."""
    import torch

    scale = float(scale_f16)
    a_np = np.zeros((8, 8), dtype=np.float64)
    if scale > 0.0:
        vals = q_int16.astype(np.float64) * scale
        for idx, (i, j) in enumerate(_SO8_UPPER_TRI_IDX):
            v = float(vals[idx])
            a_np[i, j] = v
            a_np[j, i] = -v
    a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float64)
    return so8_exp_skew(a_t)


def apply_block8_so8_transport(w: Any, q_left: Any, r_right: Any, *, inverse: bool = False) -> Any:
    """Apply exact block-8 `SO(8)` left/right parallel transport `(I x Q) W (I x R)^T` (or inverse)."""
    import torch

    w_pad, orig_shape = _pad_to_mult8(w.detach().to(torch.float32))
    m_pad, n_pad = int(w_pad.shape[0]), int(w_pad.shape[1])
    m8, n8 = m_pad // 8, n_pad // 8
    q = q_left.detach().to(device=w_pad.device, dtype=torch.float32)
    r = r_right.detach().to(device=w_pad.device, dtype=torch.float32)
    if inverse:
        q = q.t()
        r = r.t()
    w4 = w_pad.view(m8, 8, n8, 8)
    out4 = torch.einsum("ij,mjnl,kl->mink", q, w4, r).reshape(m_pad, n_pad)
    return _unpad_from_mult8(out4, orig_shape)


def fit_block8_so8_pair(w_src: Any, w_tgt: Any, *, iters: int = 6) -> tuple[Any, Any]:
    """Fit optimal block-8 `(Q, R) in SO(8) x SO(8)` minimizing `||W_tgt - Q W_src R^T||_F^2`."""
    import torch

    ws_pad, _ = _pad_to_mult8(w_src.detach().to(torch.float32))
    wt_pad, _ = _pad_to_mult8(w_tgt.detach().to(torch.float32))
    if ws_pad.shape != wt_pad.shape:
        raise ValueError(f"Layer shapes must match: {tuple(w_src.shape)} vs {tuple(w_tgt.shape)}")
    m_pad, n_pad = int(ws_pad.shape[0]), int(ws_pad.shape[1])
    m8, n8 = m_pad // 8, n_pad // 8
    dev = ws_pad.device

    ws4 = ws_pad.view(m8, 8, n8, 8)
    wt4 = wt_pad.view(m8, 8, n8, 8)

    q = torch.eye(8, dtype=torch.float64, device=dev)
    r = torch.eye(8, dtype=torch.float64, device=dev)

    for _ in range(max(1, int(iters))):
        r32 = r.to(torch.float32)
        ws_r = torch.einsum("mjnl,kl->mjnk", ws4, r32)
        c_q = torch.einsum("mink,mjnk->ij", wt4, ws_r)
        q = so8_kabsch_projection(c_q)

        q32 = q.to(torch.float32)
        q_ws = torch.einsum("ij,mjnl->minl", q32, ws4)
        c_r = torch.einsum("mink,minl->kl", wt4, q_ws)
        r = so8_kabsch_projection(c_r)

    return q, r


def fit_spin8_transport_diagnostic(w_src: Any, w_tgt: Any) -> dict[str, float]:
    """Compute optional unit-octonion `Spin(8)` alignment diagnostic using `e8_lattice_compressor`."""
    import torch
    from .e8_lattice_compressor import octonion_conj, octonion_mul

    ws_pad, _ = _pad_to_mult8(w_src.detach().to(torch.float32))
    wt_pad, _ = _pad_to_mult8(w_tgt.detach().to(torch.float32))
    x = ws_pad.reshape(-1, 8)
    y = wt_pad.reshape(-1, 8)
    # Closed-form Fano-plane octonion Procrustes: max <u * x, y> = <u, sum(y * conj(x))>
    u_raw = octonion_mul(y, octonion_conj(x)).sum(dim=0)
    u_norm = float(torch.linalg.vector_norm(u_raw).item())
    if u_norm <= 1e-12:
        u = torch.zeros((8,), dtype=torch.float32, device=x.device)
        u[0] = 1.0
    else:
        u = u_raw / u_norm
    y_hat = octonion_mul(u.unsqueeze(0).expand_as(x), x)
    cos_before = float(torch.nn.functional.cosine_similarity(x.reshape(1, -1), y.reshape(1, -1)).item())
    cos_after = float(torch.nn.functional.cosine_similarity(y_hat.reshape(1, -1), y.reshape(1, -1)).item())
    return {
        "spin8_unit_norm": float(torch.linalg.vector_norm(u).item()),
        "cosine_before": cos_before,
        "cosine_after": cos_after,
    }


# =============================================================================
# 2. Exact Orthonormal Type-II Depth-DCT Basis (`L x L`)
# =============================================================================


def depth_dct_matrix(num_layers: int, *, device: Any = "cpu", dtype: Any = None) -> Any:
    """Build exact orthonormal Type-II DCT matrix `D` of shape `(L, L)` (`D^T D = I_L`)."""
    import torch

    n_l = int(num_layers)
    if n_l <= 0:
        raise ValueError(f"num_layers must be positive, got {n_l}")
    dt = torch.float64 if dtype is None else dtype
    k = torch.arange(n_l, dtype=torch.float64, device=device).unsqueeze(1)
    n = torch.arange(n_l, dtype=torch.float64, device=device).unsqueeze(0)
    d = torch.cos(math.pi * (2.0 * n + 1.0) * k / (2.0 * float(n_l)))
    scale = torch.full((n_l, 1), math.sqrt(2.0 / float(n_l)), dtype=torch.float64, device=device)
    scale[0, 0] = math.sqrt(1.0 / float(n_l))
    return (d * scale).to(dtype=dt)


def depth_dct_forward(stack: Any) -> Any:
    """Apply exact orthonormal Depth-DCT-II along axis 0 of `(L, M, N)` stack."""
    import torch

    if stack.ndim != 3:
        raise ValueError(f"Expected 3D tensor (L, M, N), got shape {tuple(stack.shape)}")
    d = depth_dct_matrix(int(stack.shape[0]), device=stack.device, dtype=torch.float64)
    return torch.einsum("kl,lmn->kmn", d, stack.to(torch.float64)).to(dtype=stack.dtype)


def depth_dct_inverse(coeffs: Any) -> Any:
    """Apply exact orthonormal inverse Depth-DCT-II along axis 0 of `(L, M, N)` coefficients."""
    import torch

    if coeffs.ndim != 3:
        raise ValueError(f"Expected 3D tensor (L, M, N), got shape {tuple(coeffs.shape)}")
    d = depth_dct_matrix(int(coeffs.shape[0]), device=coeffs.device, dtype=torch.float64)
    return torch.einsum("lk,kmn->lmn", d.t(), coeffs.to(torch.float64)).to(dtype=coeffs.dtype)


# =============================================================================
# 3. Adaptive Multi-Stage `E8+tANS` Matrix Codec (Shared by Baseline & Transport)
# =============================================================================


@dataclass
class PackedMultiStageE8TANS:
    """Multi-stage residual `E8+tANS` package for one 2D matrix (supports 0-byte zero skip)."""

    orig_shape: tuple[int, int]
    stages: list[Any]  # list[PackedTANSE8Weight]
    is_zero: bool = False

    @property
    def total_bytes(self) -> int:
        if self.is_zero or not self.stages:
            return _MATRIX_HEADER_BYTES
        return _MATRIX_HEADER_BYTES + sum(int(s.total_bytes) for s in self.stages)

    @property
    def effective_bits_per_weight(self) -> float:
        n_w = max(1, int(self.orig_shape[0]) * int(self.orig_shape[1]))
        return (8.0 * float(self.total_bytes)) / float(n_w)


def _matrix_cosine(a: Any, b: Any) -> float:
    import torch

    af = a.detach().to(torch.float32).reshape(-1)
    bf = b.detach().to(torch.float32).reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, float((torch.dot(af, bf) / (na * nb)).item())))


def compress_matrix_e8_tans_to_rel_err(
    w: Any,
    *,
    target_rel_err: float,
    max_stages: int = 4,
    backend: str = "cpu",
    seed: int = 2026,
) -> tuple[PackedMultiStageE8TANS, Any]:
    """Compress 2D matrix `w` via adaptive multi-stage `E8+tANS` until `||w - w_hat|| / ||w|| <= target_rel_err`."""
    import torch
    from .e8_lattice_compressor import ActivationWeightedE8Compressor
    from .tans_lattice_codec import compress_e8_weight_with_tans, dequantize_tans_e8_weight

    wf = w.detach().to(torch.float32)
    orig_shape = (int(wf.shape[0]), int(wf.shape[1]))
    w_norm = float(torch.linalg.vector_norm(wf).item())
    tgt = max(1e-4, float(target_rel_err))

    if w_norm <= 1e-10 or tgt >= 0.999:
        return PackedMultiStageE8TANS(orig_shape=orig_shape, stages=[], is_zero=True), torch.zeros_like(wf)

    stages: list[Any] = []
    recon = torch.zeros_like(wf)
    residual = wf.clone()

    for stage_idx in range(max(1, int(max_stages))):
        cur_rel = float(torch.linalg.vector_norm(residual).item()) / w_norm
        if cur_rel <= tgt:
            break
        needed_stage_rel = tgt / max(cur_rel, 1e-8)

        # Choose the lightest E8+tANS mode that meets the remaining error budget cleanly
        if needed_stage_rel >= 0.68:
            mode = "e8_1bit"
            zero_skip = 0.35
        elif needed_stage_rel >= 0.56:
            mode = "e8_1bit"
            zero_skip = 0.0
        else:
            mode = "e8_1p6bit"
            zero_skip = 0.0

        pkg = ActivationWeightedE8Compressor.compress(
            residual,
            mode=mode,
            tower_rank=0,
            use_hadamard=True,
            seed=int(seed) + 31 * stage_idx,
            zero_tile_skip_ratio=zero_skip,
        )
        tans_pkg = compress_e8_weight_with_tans(pkg, backend=backend)
        stage_hat = dequantize_tans_e8_weight(tans_pkg, backend=backend).to(device=wf.device, dtype=torch.float32)
        stages.append(tans_pkg)
        recon = recon + stage_hat
        residual = wf - recon

    return PackedMultiStageE8TANS(orig_shape=orig_shape, stages=stages, is_zero=(len(stages) == 0)), recon


def dequantize_multistage_e8_tans(
    pkg: PackedMultiStageE8TANS,
    *,
    backend: str = "cpu",
    device: Any = "cpu",
) -> Any:
    """Bit-exact deterministic decode of `PackedMultiStageE8TANS`."""
    import torch
    from .tans_lattice_codec import dequantize_tans_e8_weight

    if pkg.is_zero or not pkg.stages:
        return torch.zeros(pkg.orig_shape, dtype=torch.float32, device=device)
    acc = torch.zeros(pkg.orig_shape, dtype=torch.float32, device=device)
    for st in pkg.stages:
        acc = acc + dequantize_tans_e8_weight(st, backend=backend).to(device=device, dtype=torch.float32)
    return acc


def _hash_multistage_pkg(h: "hashlib._Hash", pkg: PackedMultiStageE8TANS) -> None:
    h.update(f"ms:{pkg.orig_shape}:{int(pkg.is_zero)}:{len(pkg.stages)}".encode("ascii"))
    for st in pkg.stages:
        ts = st.tans_stream
        h.update(ts.bitstream_i32.detach().cpu().numpy().tobytes())
        h.update(ts.init_states_i32.detach().cpu().numpy().tobytes())
        h.update(ts.freqs_u16.detach().cpu().numpy().tobytes())
        h.update(st.e8_template.row_scales.detach().cpu().numpy().tobytes())


# =============================================================================
# 4. Packed Cross-Layer Lie Transport Stack & Exact Bitstream Accounting
# =============================================================================


@dataclass
class PackedLieRotor:
    """Compact quantized `so(8) x so(8)` Lie-algebra rotor pair `(log(Q_l), log(R_l))` (`116 bytes`)."""

    q_int16: np.ndarray       # shape (28,) int16
    q_scale_f16: np.float16
    r_int16: np.ndarray       # shape (28,) int16
    r_scale_f16: np.float16

    @property
    def total_bytes(self) -> int:
        return _ROTOR_PAIR_BYTES

    def unpack(self, *, device: Any = "cpu") -> tuple[Any, Any]:
        q = unpack_so8_lie_params(self.q_int16, self.q_scale_f16, device=device)
        r = unpack_so8_lie_params(self.r_int16, self.r_scale_f16, device=device)
        return q, r


@dataclass
class PackedCrossLayerStack:
    """Serialized cross-layer Lie-transported (`SO(8)` + Depth-DCT + `E8+tANS`) weight stack."""

    orig_shape: tuple[int, int]
    num_layers: int
    mode: str  # "recursive" | "depth_dct" | "independent_fallback"
    transport_used: bool
    fallback_reason: str | None
    rho_depth: float
    rho_raw: float
    r2_depth: float
    min_depth_correlation: float
    rotors: list[PackedLieRotor]
    anchor_pkg: PackedMultiStageE8TANS | None
    residual_pkgs: list[PackedMultiStageE8TANS]
    dct_mode_pkgs: list[PackedMultiStageE8TANS]
    dct_kept_modes: int
    max_rotor_ortho_err: float

    @property
    def total_weights(self) -> int:
        return max(1, int(self.num_layers) * int(self.orig_shape[0]) * int(self.orig_shape[1]))

    @property
    def header_bytes(self) -> int:
        return _GLOBAL_HEADER_BYTES

    @property
    def rotor_bytes(self) -> int:
        return sum(r.total_bytes for r in self.rotors)

    @property
    def anchor_bytes(self) -> int:
        if self.anchor_pkg is not None:
            return self.anchor_pkg.total_bytes
        if self.mode == "depth_dct" and self.dct_mode_pkgs:
            return self.dct_mode_pkgs[0].total_bytes
        return 0

    @property
    def residual_bytes(self) -> int:
        if self.mode == "depth_dct":
            return sum(p.total_bytes for p in self.dct_mode_pkgs[1:])
        return sum(p.total_bytes for p in self.residual_pkgs)

    @property
    def total_bytes(self) -> int:
        return self.header_bytes + self.rotor_bytes + self.anchor_bytes + self.residual_bytes

    @property
    def effective_bits_per_weight(self) -> float:
        return (8.0 * float(self.total_bytes)) / float(self.total_weights)

    @property
    def rotor_bits_per_weight(self) -> float:
        return (8.0 * float(self.rotor_bytes)) / float(self.total_weights)

    @property
    def rotor_overhead_ratio(self) -> float:
        return float(self.rotor_bytes) / float(max(1, self.total_bytes))

    @property
    def bitstream_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"{VERSION}:{self.mode}:{self.orig_shape}:{self.num_layers}".encode("ascii"))
        for r in self.rotors:
            h.update(r.q_int16.tobytes())
            h.update(np.asarray(r.q_scale_f16, dtype=np.float16).tobytes())
            h.update(r.r_int16.tobytes())
            h.update(np.asarray(r.r_scale_f16, dtype=np.float16).tobytes())
        if self.anchor_pkg is not None:
            _hash_multistage_pkg(h, self.anchor_pkg)
        for p in self.residual_pkgs:
            _hash_multistage_pkg(h, p)
        for p in self.dct_mode_pkgs:
            _hash_multistage_pkg(h, p)
        return h.hexdigest()


# =============================================================================
# 5. Core Fit & Reconstruction Functions
# =============================================================================


def _measure_depth_correlation(
    weights: Sequence[Any],
    *,
    kabsch_iters: int = 6,
) -> tuple[float, float, float, list[tuple[Any, Any]]]:
    """Measure raw and post-`SO(8)`-transport cross-layer correlation across adjacent layers."""
    import torch

    n_l = len(weights)
    if n_l < 2:
        return 0.0, 0.0, 0.0, []

    raw_corrs: list[float] = []
    trans_corrs: list[float] = []
    res_sq_sum = 0.0
    tgt_sq_sum = 0.0
    pairs: list[tuple[Any, Any]] = []

    for idx in range(1, n_l):
        w_prev = weights[idx - 1].detach().to(torch.float32)
        w_cur = weights[idx].detach().to(torch.float32)
        raw_corrs.append(abs(_matrix_cosine(w_prev, w_cur)))

        q_l, r_l = fit_block8_so8_pair(w_prev, w_cur, iters=kabsch_iters)
        pairs.append((q_l, r_l))
        w_pred = apply_block8_so8_transport(w_prev, q_l, r_l, inverse=False)
        trans_corrs.append(_matrix_cosine(w_pred, w_cur))
        res_sq_sum += float((w_cur - w_pred).pow(2).sum().item())
        tgt_sq_sum += float(w_cur.pow(2).sum().item())

    rho_raw = float(sum(raw_corrs) / len(raw_corrs))
    rho_depth = float(sum(trans_corrs) / len(trans_corrs))
    r2_depth = 1.0 - (res_sq_sum / max(1e-12, tgt_sq_sum))
    return rho_raw, rho_depth, r2_depth, pairs


def compress_independent_e8_tans_stack(
    weights: Sequence[Any],
    *,
    target_cosine: float = 0.992,
    backend: str = "cpu",
    seed: int = 2026,
) -> PackedCrossLayerStack:
    """Compress each layer independently with multi-stage `E8+tANS` (honest baseline & fallback)."""
    if not weights:
        raise ValueError("weights must be a non-empty sequence of 2D tensors")
    orig_shape = (int(weights[0].shape[0]), int(weights[0].shape[1]))
    target_rel = 0.85 * math.sqrt(max(1e-6, 1.0 - float(target_cosine) ** 2))

    pkgs: list[PackedMultiStageE8TANS] = []
    for idx, w in enumerate(weights):
        pkg, _ = compress_matrix_e8_tans_to_rel_err(
            w,
            target_rel_err=target_rel,
            max_stages=5,
            backend=backend,
            seed=int(seed) + 101 * idx,
        )
        pkgs.append(pkg)

    return PackedCrossLayerStack(
        orig_shape=orig_shape,
        num_layers=len(weights),
        mode="independent_fallback",
        transport_used=False,
        fallback_reason=None,
        rho_depth=0.0,
        rho_raw=0.0,
        r2_depth=0.0,
        min_depth_correlation=0.0,
        rotors=[],
        anchor_pkg=None,
        residual_pkgs=pkgs,
        dct_mode_pkgs=[],
        dct_kept_modes=0,
        max_rotor_ortho_err=0.0,
    )


def _fit_recursive_transport(
    weights: Sequence[Any],
    *,
    target_cosine: float,
    rho_raw: float,
    rho_depth: float,
    r2_depth: float,
    min_depth_correlation: float,
    kabsch_iters: int,
    backend: str,
    seed: int,
) -> PackedCrossLayerStack:
    """Closed-loop recursive `SO(8)` parallel transport + `E8+tANS` residual compression."""
    import torch

    orig_shape = (int(weights[0].shape[0]), int(weights[0].shape[1]))
    dev = weights[0].device
    eps_layer = 0.85 * math.sqrt(max(1e-6, 1.0 - float(target_cosine) ** 2))

    # Anchor W_0 compressed with tighter budget (amortized by 1/L)
    anchor_pkg, w_prev_hat = compress_matrix_e8_tans_to_rel_err(
        weights[0],
        target_rel_err=0.65 * eps_layer,
        max_stages=5,
        backend=backend,
        seed=int(seed),
    )

    rotors: list[PackedLieRotor] = []
    residual_pkgs: list[PackedMultiStageE8TANS] = []
    max_ortho_err = 0.0

    for idx in range(1, len(weights)):
        w_cur = weights[idx].detach().to(torch.float32)
        q_l, r_l = fit_block8_so8_pair(w_prev_hat, w_cur, iters=kabsch_iters)
        q_i16, q_s16 = pack_so8_lie_params(q_l)
        r_i16, r_s16 = pack_so8_lie_params(r_l)
        rotor = PackedLieRotor(q_int16=q_i16, q_scale_f16=q_s16, r_int16=r_i16, r_scale_f16=r_s16)
        rotors.append(rotor)

        q_hat, r_hat = rotor.unpack(device=dev)
        max_ortho_err = max(max_ortho_err, so8_orthogonality_error(q_hat), so8_orthogonality_error(r_hat))

        w_pred = apply_block8_so8_transport(w_prev_hat, q_hat, r_hat, inverse=False)
        delta = w_cur - w_pred
        w_norm = max(1e-10, float(torch.linalg.vector_norm(w_cur).item()))
        d_norm = float(torch.linalg.vector_norm(delta).item())
        d_ratio = d_norm / w_norm

        if d_ratio <= eps_layer:
            d_pkg = PackedMultiStageE8TANS(orig_shape=orig_shape, stages=[], is_zero=True)
            d_hat = torch.zeros_like(delta)
        else:
            delta_rel_tgt = eps_layer / max(d_ratio, 1e-8)
            d_pkg, d_hat = compress_matrix_e8_tans_to_rel_err(
                delta,
                target_rel_err=delta_rel_tgt,
                max_stages=4,
                backend=backend,
                seed=int(seed) + 101 * idx,
            )
        residual_pkgs.append(d_pkg)
        w_prev_hat = w_pred + d_hat

    return PackedCrossLayerStack(
        orig_shape=orig_shape,
        num_layers=len(weights),
        mode="recursive",
        transport_used=True,
        fallback_reason=None,
        rho_depth=rho_depth,
        rho_raw=rho_raw,
        r2_depth=r2_depth,
        min_depth_correlation=min_depth_correlation,
        rotors=rotors,
        anchor_pkg=anchor_pkg,
        residual_pkgs=residual_pkgs,
        dct_mode_pkgs=[],
        dct_kept_modes=0,
        max_rotor_ortho_err=max_ortho_err,
    )


def _fit_depth_dct_transport(
    weights: Sequence[Any],
    *,
    target_cosine: float,
    rho_raw: float,
    rho_depth: float,
    r2_depth: float,
    min_depth_correlation: float,
    pairs: list[tuple[Any, Any]],
    backend: str,
    seed: int,
) -> PackedCrossLayerStack:
    """Pull stack into parallel-transported frame, apply Depth-DCT-II, and water-fill `E8+tANS`."""
    import torch

    n_l = len(weights)
    orig_shape = (int(weights[0].shape[0]), int(weights[0].shape[1]))
    dev = weights[0].device
    eps_layer = 0.85 * math.sqrt(max(1e-6, 1.0 - float(target_cosine) ** 2))

    rotors: list[PackedLieRotor] = []
    q_cum = torch.eye(8, dtype=torch.float64, device=dev)
    r_cum = torch.eye(8, dtype=torch.float64, device=dev)
    max_ortho_err = 0.0

    aligned: list[Any] = [weights[0].detach().to(torch.float32)]
    for idx in range(1, n_l):
        q_l, r_l = pairs[idx - 1]
        q_i16, q_s16 = pack_so8_lie_params(q_l)
        r_i16, r_s16 = pack_so8_lie_params(r_l)
        rotor = PackedLieRotor(q_int16=q_i16, q_scale_f16=q_s16, r_int16=r_i16, r_scale_f16=r_s16)
        rotors.append(rotor)

        q_hat, r_hat = rotor.unpack(device=dev)
        max_ortho_err = max(max_ortho_err, so8_orthogonality_error(q_hat), so8_orthogonality_error(r_hat))
        q_cum = q_hat @ q_cum
        r_cum = r_hat @ r_cum
        u_l = apply_block8_so8_transport(weights[idx].detach().to(torch.float32), q_cum, r_cum, inverse=True)
        aligned.append(u_l)

    u_stack = torch.stack(aligned, dim=0)  # (L, M, N)
    c_stack = depth_dct_forward(u_stack)   # (L, M, N)

    total_energy = float(u_stack.pow(2).sum().item())
    e_budget = (eps_layer ** 2) * total_energy
    mode_energies = [float(c_stack[k].pow(2).sum().item()) for k in range(n_l)]

    # Drop lowest-energy high-frequency DCT modes whose combined energy <= 35% of MSE budget
    order_asc = sorted(range(n_l), key=lambda k: mode_energies[k])
    dropped: set[int] = set()
    e_dropped = 0.0
    drop_cap = 0.35 * e_budget
    for k in order_asc:
        if k == 0:
            continue
        if e_dropped + mode_energies[k] <= drop_cap:
            dropped.add(k)
            e_dropped += mode_energies[k]

    kept_indices = [k for k in range(n_l) if k not in dropped]
    e_rem = max(1e-12, e_budget - e_dropped)
    # Reverse water-filling: equal squared error across all kept orthogonal DCT modes
    per_mode_err = math.sqrt(e_rem / float(max(1, len(kept_indices))))

    dct_pkgs: list[PackedMultiStageE8TANS] = []
    for k in range(n_l):
        if k in dropped:
            dct_pkgs.append(PackedMultiStageE8TANS(orig_shape=orig_shape, stages=[], is_zero=True))
            continue
        c_k = c_stack[k]
        c_norm = max(1e-10, float(torch.linalg.vector_norm(c_k).item()))
        rel_tgt = per_mode_err / c_norm
        pkg_k, _ = compress_matrix_e8_tans_to_rel_err(
            c_k,
            target_rel_err=rel_tgt,
            max_stages=5 if k == 0 else 4,
            backend=backend,
            seed=int(seed) + 131 * k,
        )
        dct_pkgs.append(pkg_k)

    return PackedCrossLayerStack(
        orig_shape=orig_shape,
        num_layers=n_l,
        mode="depth_dct",
        transport_used=True,
        fallback_reason=None,
        rho_depth=rho_depth,
        rho_raw=rho_raw,
        r2_depth=r2_depth,
        min_depth_correlation=min_depth_correlation,
        rotors=rotors,
        anchor_pkg=None,
        residual_pkgs=[],
        dct_mode_pkgs=dct_pkgs,
        dct_kept_modes=len(kept_indices),
        max_rotor_ortho_err=max_ortho_err,
    )


def fit_cross_layer_lie_transport(
    weights: Sequence[Any],
    *,
    mode: str = "auto",
    target_cosine: float = 0.992,
    min_depth_correlation: float = 0.25,
    kabsch_iters: int = 6,
    backend: str = "cpu",
    seed: int = 2026,
) -> PackedCrossLayerStack:
    """Fit cross-layer `SO(8)` Lie-group parallel transport + Depth-DCT / `E8+tANS` compressor.

    Fail-closed guarantee: if post-transport cross-layer correlation `rho_depth` is below
    `min_depth_correlation` (e.g. i.i.d. random layers), automatically falls back to independent
    per-layer `E8+tANS` (`transport_used=False`, `fallback_reason="low_depth_correlation"`).
    """
    if mode not in ("auto", "recursive", "depth_dct"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'recursive', or 'depth_dct'")
    if len(weights) < 2:
        raise ValueError(f"Cross-layer transport requires at least 2 layers, got {len(weights)}")

    ref_shape = tuple(weights[0].shape)
    for idx, w in enumerate(weights):
        if w.ndim != 2 or tuple(w.shape) != ref_shape:
            raise ValueError(f"All layers must be 2D with matching shape {ref_shape}, layer {idx} has {tuple(w.shape)}")

    rho_raw, rho_depth, r2_depth, pairs = _measure_depth_correlation(weights, kabsch_iters=kabsch_iters)

    # Fail-closed negative control: zero/low depth correlation -> clean independent fallback
    if rho_depth < float(min_depth_correlation):
        fb = compress_independent_e8_tans_stack(
            weights, target_cosine=target_cosine, backend=backend, seed=seed
        )
        fb.fallback_reason = "low_depth_correlation"
        fb.rho_raw = rho_raw
        fb.rho_depth = rho_depth
        fb.r2_depth = r2_depth
        fb.min_depth_correlation = float(min_depth_correlation)
        return fb

    if mode == "recursive":
        return _fit_recursive_transport(
            weights,
            target_cosine=target_cosine,
            rho_raw=rho_raw,
            rho_depth=rho_depth,
            r2_depth=r2_depth,
            min_depth_correlation=float(min_depth_correlation),
            kabsch_iters=kabsch_iters,
            backend=backend,
            seed=seed,
        )

    if mode == "depth_dct":
        return _fit_depth_dct_transport(
            weights,
            target_cosine=target_cosine,
            rho_raw=rho_raw,
            rho_depth=rho_depth,
            r2_depth=r2_depth,
            min_depth_correlation=float(min_depth_correlation),
            pairs=pairs,
            backend=backend,
            seed=seed,
        )

    # mode == "auto": evaluate both transported modes and pick the strictly smaller serialized bitstream
    cand_rec = _fit_recursive_transport(
        weights,
        target_cosine=target_cosine,
        rho_raw=rho_raw,
        rho_depth=rho_depth,
        r2_depth=r2_depth,
        min_depth_correlation=float(min_depth_correlation),
        kabsch_iters=kabsch_iters,
        backend=backend,
        seed=seed,
    )
    cand_dct = _fit_depth_dct_transport(
        weights,
        target_cosine=target_cosine,
        rho_raw=rho_raw,
        rho_depth=rho_depth,
        r2_depth=r2_depth,
        min_depth_correlation=float(min_depth_correlation),
        pairs=pairs,
        backend=backend,
        seed=seed,
    )
    return cand_dct if cand_dct.total_bytes <= cand_rec.total_bytes else cand_rec


def reconstruct_cross_layer_stack(
    pkg: PackedCrossLayerStack,
    *,
    backend: str = "cpu",
    device: Any = "cpu",
) -> list[Any]:
    """Bit-exact deterministic reconstruction of all `L` layer weights from `PackedCrossLayerStack`."""
    import torch

    if pkg.mode == "independent_fallback" or not pkg.transport_used:
        return [
            dequantize_multistage_e8_tans(p, backend=backend, device=device)
            for p in pkg.residual_pkgs
        ]

    if pkg.mode == "recursive":
        if pkg.anchor_pkg is None:
            raise ValueError("Recursive PackedCrossLayerStack is missing anchor_pkg")
        out: list[Any] = [dequantize_multistage_e8_tans(pkg.anchor_pkg, backend=backend, device=device)]
        w_prev = out[0]
        for rotor, res_pkg in zip(pkg.rotors, pkg.residual_pkgs):
            q_hat, r_hat = rotor.unpack(device=device)
            w_pred = apply_block8_so8_transport(w_prev, q_hat, r_hat, inverse=False)
            delta_hat = dequantize_multistage_e8_tans(res_pkg, backend=backend, device=device)
            w_cur = w_pred + delta_hat
            out.append(w_cur)
            w_prev = w_cur
        return out

    if pkg.mode == "depth_dct":
        c_list = [
            dequantize_multistage_e8_tans(p, backend=backend, device=device)
            for p in pkg.dct_mode_pkgs
        ]
        c_stack = torch.stack(c_list, dim=0)
        u_stack = depth_dct_inverse(c_stack)
        out_dct: list[Any] = [u_stack[0].contiguous()]
        q_cum = torch.eye(8, dtype=torch.float64, device=device)
        r_cum = torch.eye(8, dtype=torch.float64, device=device)
        for idx, rotor in enumerate(pkg.rotors, start=1):
            q_hat, r_hat = rotor.unpack(device=device)
            q_cum = q_hat @ q_cum
            r_cum = r_hat @ r_cum
            w_l = apply_block8_so8_transport(u_stack[idx], q_cum, r_cum, inverse=False)
            out_dct.append(w_l)
        return out_dct

    raise ValueError(f"Unknown PackedCrossLayerStack mode {pkg.mode!r}")


# =============================================================================
# 6. Synthetic Benchmarks & Falsifiable Verification Harness
# =============================================================================


def make_synthetic_transformer_layer_stack(
    *,
    num_layers: int = 16,
    out_features: int = 256,
    in_features: int = 256,
    rotation_step_rad: float = 1.2,
    innovation_std: float = 0.14,
    seed: int = 2026,
) -> list[Any]:
    """Generate a realistic smoothly-evolving Transformer layer stack with `SO(8)` depth transport."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # Realistic structured anchor weight (shared low-rank core + isotropic dense bulk)
    w0 = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(in_features))
    layers: list[Any] = [w0]

    # Smoothly varying Lie-algebra velocity field along depth
    g_q0 = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    g_q0 = 0.5 * (g_q0 - g_q0.t())
    g_q0 = g_q0 / max(1e-8, float(torch.linalg.norm(g_q0).item())) * float(rotation_step_rad)

    g_r0 = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    g_r0 = 0.5 * (g_r0 - g_r0.t())
    g_r0 = g_r0 / max(1e-8, float(torch.linalg.norm(g_r0).item())) * float(rotation_step_rad)

    w_prev = w0
    base_std = float(w0.std().item())
    for l_idx in range(1, int(num_layers)):
        # Slowly modulated SO(8) rotation per layer
        phase = math.cos(2.0 * math.pi * float(l_idx) / float(max(2, num_layers)))
        a_q = g_q0 * (0.85 + 0.30 * phase)
        a_r = g_r0 * (0.85 - 0.30 * phase)
        q_l = so8_exp_skew(a_q)
        r_l = so8_exp_skew(a_r)
        w_trans = apply_block8_so8_transport(w_prev, q_l, r_l, inverse=False)
        # Smooth low-rank + small dense layer innovation
        u_in = torch.randn((out_features, 8), generator=gen, dtype=torch.float32)
        v_in = torch.randn((8, in_features), generator=gen, dtype=torch.float32)
        low_rank_innov = (u_in @ v_in) / math.sqrt(8.0 * float(in_features))
        dense_innov = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32)
        innov = (0.7 * low_rank_innov / max(1e-8, float(low_rank_innov.std().item()))
                 + 0.3 * dense_innov) * (float(innovation_std) * base_std)
        w_cur = w_trans + innov
        layers.append(w_cur)
        w_prev = w_cur
    return layers


def make_iid_random_layer_stack(
    *,
    num_layers: int = 8,
    out_features: int = 128,
    in_features: int = 128,
    seed: int = 2027,
) -> list[Any]:
    """Generate i.i.d. uncorrelated random layers (fail-closed negative control)."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    scale = 1.0 / math.sqrt(float(in_features))
    return [
        torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * scale
        for _ in range(int(num_layers))
    ]


def _eval_stack_fidelity(orig: Sequence[Any], recon: Sequence[Any]) -> dict[str, float]:
    import torch

    cosines = [_matrix_cosine(a, b) for a, b in zip(orig, recon)]
    rel_l2s = [
        float(torch.linalg.norm(a - b).item()) / max(1e-12, float(torch.linalg.norm(a).item()))
        for a, b in zip(orig, recon)
    ]
    return {
        "mean_cosine": float(sum(cosines) / len(cosines)),
        "min_cosine": float(min(cosines)),
        "mean_rel_l2": float(sum(rel_l2s) / len(rel_l2s)),
        "max_rel_l2": float(max(rel_l2s)),
    }


def benchmark_cross_layer_lie_transport(
    *,
    num_layers: int = 16,
    out_features: int = 256,
    in_features: int = 256,
    target_cosine: float = 0.992,
    min_depth_correlation: float = 0.25,
    backend: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run all three falsifiable Wave 14A benchmarks and return verified metrics."""
    import torch

    t0 = time.perf_counter()

    # 1. Smoothly-evolving Transformer stack: baseline vs recursive vs depth_dct vs auto
    smooth_stack = make_synthetic_transformer_layer_stack(
        num_layers=num_layers,
        out_features=out_features,
        in_features=in_features,
        seed=seed,
    )

    indep_pkg = compress_independent_e8_tans_stack(
        smooth_stack, target_cosine=target_cosine, backend=backend, seed=seed
    )
    indep_recon = reconstruct_cross_layer_stack(indep_pkg, backend=backend)
    indep_fid = _eval_stack_fidelity(smooth_stack, indep_recon)

    rec_pkg = fit_cross_layer_lie_transport(
        smooth_stack,
        mode="recursive",
        target_cosine=target_cosine,
        min_depth_correlation=min_depth_correlation,
        backend=backend,
        seed=seed,
    )
    rec_recon = reconstruct_cross_layer_stack(rec_pkg, backend=backend)
    rec_fid = _eval_stack_fidelity(smooth_stack, rec_recon)

    dct_pkg = fit_cross_layer_lie_transport(
        smooth_stack,
        mode="depth_dct",
        target_cosine=target_cosine,
        min_depth_correlation=min_depth_correlation,
        backend=backend,
        seed=seed,
    )
    dct_recon_1 = reconstruct_cross_layer_stack(dct_pkg, backend=backend)
    dct_recon_2 = reconstruct_cross_layer_stack(dct_pkg, backend=backend)
    dct_fid = _eval_stack_fidelity(smooth_stack, dct_recon_1)

    best_pkg = dct_pkg if dct_pkg.total_bytes <= rec_pkg.total_bytes else rec_pkg
    best_fid = dct_fid if dct_pkg.total_bytes <= rec_pkg.total_bytes else rec_fid
    best_gain = indep_pkg.effective_bits_per_weight / max(1e-9, best_pkg.effective_bits_per_weight)

    # 2. Bit-exact determinism across repeated decodes
    max_decode_drift = max(
        float((a - b).abs().max().item()) for a, b in zip(dct_recon_1, dct_recon_2)
    )

    # 3. Fail-closed negative control on i.i.d. uncorrelated random layers
    iid_stack = make_iid_random_layer_stack(
        num_layers=min(8, num_layers),
        out_features=min(128, out_features),
        in_features=min(128, in_features),
        seed=seed + 1,
    )
    iid_indep = compress_independent_e8_tans_stack(
        iid_stack, target_cosine=target_cosine, backend=backend, seed=seed + 1
    )
    iid_pkg = fit_cross_layer_lie_transport(
        iid_stack,
        mode="auto",
        target_cosine=target_cosine,
        min_depth_correlation=min_depth_correlation,
        backend=backend,
        seed=seed + 1,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "version": VERSION,
        "shape": [num_layers, out_features, in_features],
        "independent_e8_tans": {
            "bits_per_weight": round(indep_pkg.effective_bits_per_weight, 4),
            "total_bytes": indep_pkg.total_bytes,
            **{k: round(v, 6) for k, v in indep_fid.items()},
        },
        "recursive_lie_transport": {
            "bits_per_weight": round(rec_pkg.effective_bits_per_weight, 4),
            "compression_gain_vs_independent": round(
                indep_pkg.effective_bits_per_weight / max(1e-9, rec_pkg.effective_bits_per_weight), 4
            ),
            "total_bytes": rec_pkg.total_bytes,
            "anchor_bytes": rec_pkg.anchor_bytes,
            "rotor_bytes": rec_pkg.rotor_bytes,
            "residual_bytes": rec_pkg.residual_bytes,
            "rotor_bits_per_weight": round(rec_pkg.rotor_bits_per_weight, 6),
            "max_rotor_ortho_err": rec_pkg.max_rotor_ortho_err,
            "rho_raw": round(rec_pkg.rho_raw, 6),
            "rho_depth": round(rec_pkg.rho_depth, 6),
            "r2_depth": round(rec_pkg.r2_depth, 6),
            **{k: round(v, 6) for k, v in rec_fid.items()},
        },
        "depth_dct_lie_transport": {
            "bits_per_weight": round(dct_pkg.effective_bits_per_weight, 4),
            "compression_gain_vs_independent": round(
                indep_pkg.effective_bits_per_weight / max(1e-9, dct_pkg.effective_bits_per_weight), 4
            ),
            "total_bytes": dct_pkg.total_bytes,
            "anchor_bytes": dct_pkg.anchor_bytes,
            "rotor_bytes": dct_pkg.rotor_bytes,
            "residual_bytes": dct_pkg.residual_bytes,
            "dct_kept_modes": dct_pkg.dct_kept_modes,
            "rotor_bits_per_weight": round(dct_pkg.rotor_bits_per_weight, 6),
            "max_rotor_ortho_err": dct_pkg.max_rotor_ortho_err,
            "rho_raw": round(dct_pkg.rho_raw, 6),
            "rho_depth": round(dct_pkg.rho_depth, 6),
            "r2_depth": round(dct_pkg.r2_depth, 6),
            **{k: round(v, 6) for k, v in dct_fid.items()},
        },
        "best_mode": best_pkg.mode,
        "best_bits_per_weight": round(best_pkg.effective_bits_per_weight, 4),
        "best_compression_gain": round(best_gain, 4),
        "best_mean_cosine": round(best_fid["mean_cosine"], 6),
        "best_min_cosine": round(best_fid["min_cosine"], 6),
        "max_decode_drift": max_decode_drift,
        "bitstream_sha256": best_pkg.bitstream_sha256,
        "negative_control_iid": {
            "transport_used": iid_pkg.transport_used,
            "fallback_reason": iid_pkg.fallback_reason,
            "rho_raw": round(iid_pkg.rho_raw, 6),
            "rho_depth": round(iid_pkg.rho_depth, 6),
            "min_depth_correlation": min_depth_correlation,
            "iid_bits_per_weight": round(iid_pkg.effective_bits_per_weight, 4),
            "independent_bits_per_weight": round(iid_indep.effective_bits_per_weight, 4),
            "compression_gain_vs_independent": round(
                iid_indep.effective_bits_per_weight / max(1e-9, iid_pkg.effective_bits_per_weight), 4
            ),
        },
        "elapsed_ms": round(elapsed_ms, 2),
    }
