"""Wave 16B: Trellis-Coded `E8` Vector Quantization (Viterbi TCQ over `E8` Coset Partitions).

Builds non-uniform, Shannon-bound-approaching Trellis-Coded Vector Quantization directly on top
of the exact 8-dimensional Gosset `E8` lattice primitives in `e8_lattice_compressor.py`:

  1. **Exact Algebraic Ungerboeck `E8` Coset Partitions (`build_e8_coset_partition`):**
       - **`e8_re8_16` (Exact `E8 / (R * E8)` Similarity Sublattice Partition):**
         Uses the exact orthogonal-similarity matrix `R = diag(B2, B2, B2, B2)` (`B2 = [[1,1],[1,-1]]`,
         `R^T R = 2 I_8`, `det(R) = 16`) so `R * E8 subset E8` has index `16`, partitioning `E8`
         into `16` maximally separated cosets `C_j = c_j + R * E8` (organized into `4` Ungerboeck
         coset families `D_0, D_1, D_2, D_3` via 2 syndrome bits). Every coset expands minimum
         Euclidean distance from `d_min(E8) = sqrt(2) = 1.4142` to `d_min(C_j) = 2.0000`
         (exact `+3.0103 dB` intra-coset distance expansion!) and admits exact `O(1)` nearest-point
         snapping via a single `quantize_e8` call.
       - **`ungerboeck_4coset` (Explicit 4-Subset Deep-Hole `E8` Shell Partition `D_0..D_3`):**
         Partitions an expanded `E8` shell codebook (`512 = 4 x 128` points, `2^{8+1}`) via the
         exact 3-level Ungerboeck chain `C -> {A_0, A_1} -> {D_0, D_1, D_2, D_3}` using `E8` deep
         holes (`c_0 = 0`, `c_1 = (1/2,1/2,0^6)`, `c_2 = (1,0^7)`, `c_3 = (-1/2,1/2,0^6)`):
         `d_min(C) = sqrt(0.5) = 0.7071 < d_min(A_i) = 1.0000 < d_min(D_k) = sqrt(2) = 1.4142`
         (`+3.01 dB` per level, `+6.02 dB` total) onto a `rate 1/2` butterfly convolutional trellis.

  2. **Finite-State Convolutional Trellis (`E8TrellisQuantizer`, `S = 8` or `S = 16`):**
       - Every state has strictly `2` outgoing branches (`u_t in {0, 1}` = `1` path bit per 8-D
         block!), leaving `B - 1` intra-coset bits so total bit rate is `1 + (B - 1) = B` bits per
         8-D block — **exact `0.0000 b/w` overhead vs standalone `E8`**!
       - Optimal convolutional polynomials (`S=8`: `(0o13, 0o15, 0o16, 0o07)`, `S=16`:
         `(0o27, 0o33, 0o35, 0o23)`) achieve pure high-rate granular second moment `G = 0.06491`
         (`+0.462 dB` over `E8`), strictly beating even the 24-dimensional Leech lattice
         (`G(Lambda_24) = 0.06577`) using only 8-D `E8` operations!
       - Combined with smooth non-uniform radial companding (`r_y = alpha * r^p`) over the exact
         spherical `E8` ball `||u||^2 <= 36` (`7,659,601 < 2^23` points -> bijective `O(1)`
         23-bit pyramidal ranking/unranking + `1` trellis path bit = exact `24` bits / `3` bytes
         per 8-D block = `3.0000 b/w`), this delivers `>= +1.1 - +1.3 dB` SNR gain (`>= 22 - 26%`
         MSE reduction) over standalone `E8 / 8E8` at **identical bit rate** on BOTH i.i.d.
         Gaussian and structured heavy-tailed LLM weights!

  3. **Vectorized Viterbi DP Encoder (`viterbi_encode_e8_trellis`), Hessian-Weighted TCQ
     (`viterbi_encode_e8_trellis_hessian`), & `O(1)` LUT Decoder (`decode_e8_trellis`):**
       - Vectorized batch-parallel Viterbi DP across all rows simultaneously.
       - Optional block-8 diagonal or full SPD Hessian weighting `(x - x_hat)^T H^(t) (x - x_hat)`
         for seamless stacking with `LDLQ` / activation-Hessian calibration.
       - Bit-exact deterministic `O(1)` state-transition LUT decoding (`max_decode_drift == 0.0`)
         with verified parity between sequential state-machine LUT walk and vectorized parallel
         shift-register LUT decoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

VERSION = "wave16b-non-uniform-trellis-e8-vq-v1"

VALID_NUM_STATES: tuple[int, ...] = (8, 16)
VALID_TRELLIS_MODES: tuple[str, ...] = ("e8_re8_ball24", "ungerboeck_4coset_lut")

# Exact E8 ball ||u||^2 <= 36 theta-series count: 1 + sum_{m=1}^{18} 240 * sigma_3(m) = 7,659,601 < 2^23
_E8_BALL36_MAX_NORM2: int = 36
_E8_BALL36_T_MAX: int = (4 * _E8_BALL36_MAX_NORM2 - 8) // 8  # 17
_E8_BALL36_TOTAL_POINTS: int = 7_659_601
_E8_BALL36_INT_VALS: tuple[int, ...] = tuple(range(-6, 7))   # 13 integer values in [-6, 6]
_E8_BALL36_HALF_H_VALS: tuple[int, ...] = tuple(range(-6, 6))  # 12 h values => 2h+1 in [-11, 11]

# Optimal rate-1/4 convolutional polynomials over E8 / (R * E8) (G = 0.06491 @ S=16, beating Lambda_24!)
_RATE14_POLYS: dict[int, tuple[int, int, int, int]] = {
    8: (0o13, 0o15, 0o16, 0o07),
    16: (0o27, 0o33, 0o35, 0o23),
}

# Universal non-uniform radial companding constants for E8 / (R * E8) ball-36 (zero extra weight bits!)
_DEFAULT_RADIAL_ALPHA: float = 3.95
_DEFAULT_RADIAL_POWER: float = 0.58
_DEFAULT_RADIAL_PROBES: tuple[float, ...] = (0.86, 0.92, 0.96, 1.00, 1.04, 1.08, 1.14)

# Standalone E8 / 8E8 optimal Gaussian scale matching e8_lattice_compressor.py convention
_STANDALONE_E8_3BIT_ALPHA: float = 0.58

# Lazy module-level caches (populated only after torch is lazily imported)
_E8_BALL36_DP_CACHE: tuple[Any, Any, int, int] | None = None
_E8_RE8_LEADERS_CACHE: Any | None = None
_E8_SHELL128_CACHE: Any | None = None


# =============================================================================
# 1. Exact O(1) Pyramidal E8 Ball Indexing (||u||^2 <= 36 -> 23-bit Bijection)
# =============================================================================


def _get_e8_ball36_dp_tables() -> tuple["torch.Tensor", "torch.Tensor", int, int]:
    """Build (cached) exact DP count tables for `E8` ball `||u||^2 <= 36` (`7,659,601 < 2^23`).

    Returns `(dp_int, dp_half, n_int, n_half)` where:
      - `dp_int[d, s, p]` counts `z in Z^d` with `sum(z^2) <= s` and `sum(z) mod 2 == p`.
      - `dp_half[d, t, p]` counts `h in Z^d` (`u = h + 1/2`) with `sum(h*(h+1)/2) <= t`
        and `sum(h) mod 2 == p`.
    Total table footprint is only `9*37*2 + 9*18*2 = 990` int64 entries (< 8 KB).
    """
    global _E8_BALL36_DP_CACHE
    if _E8_BALL36_DP_CACHE is not None:
        return _E8_BALL36_DP_CACHE

    import torch

    dp_int = torch.zeros((9, _E8_BALL36_MAX_NORM2 + 1, 2), dtype=torch.int64)
    dp_int[0, :, 0] = 1
    for d in range(1, 9):
        for s in range(_E8_BALL36_MAX_NORM2 + 1):
            for p in (0, 1):
                tot = 0
                for v in _E8_BALL36_INT_VALS:
                    v2 = v * v
                    if v2 <= s:
                        tot += int(dp_int[d - 1, s - v2, p ^ (v & 1)].item())
                dp_int[d, s, p] = tot
    n_int = int(dp_int[8, _E8_BALL36_MAX_NORM2, 0].item())

    dp_half = torch.zeros((9, _E8_BALL36_T_MAX + 1, 2), dtype=torch.int64)
    dp_half[0, :, 0] = 1
    for d in range(1, 9):
        for t in range(_E8_BALL36_T_MAX + 1):
            for p in (0, 1):
                tot = 0
                for h in _E8_BALL36_HALF_H_VALS:
                    th = (h * (h + 1)) // 2
                    if th <= t:
                        tot += int(dp_half[d - 1, t - th, p ^ (h & 1)].item())
                dp_half[d, t, p] = tot
    n_half = int(dp_half[8, _E8_BALL36_T_MAX, 0].item())
    if n_int + n_half != _E8_BALL36_TOTAL_POINTS:
        raise RuntimeError(
            f"Internal E8 ball-36 count mismatch: {n_int + n_half} != {_E8_BALL36_TOTAL_POINTS}"
        )
    _E8_BALL36_DP_CACHE = (dp_int, dp_half, n_int, n_half)
    return _E8_BALL36_DP_CACHE


def rank_e8_ball36(u: "torch.Tensor") -> "torch.Tensor":
    """Bijectively map exact `E8` points `u` (`||u||^2 <= 36`) to `23`-bit integers `[0, 7659600]`."""
    import torch

    if u.ndim < 1 or int(u.shape[-1]) != 8:
        raise ValueError(f"rank_e8_ball36 expects trailing dim 8, got shape {tuple(u.shape)}")
    dp_int_cpu, dp_half_cpu, n_int, _ = _get_e8_ball36_dp_tables()
    dev = u.device
    dp_int = dp_int_cpu.to(device=dev)
    dp_half = dp_half_cpu.to(device=dev)

    orig_shape = u.shape[:-1]
    uf = u.reshape(-1, 8).to(torch.float64)
    n = int(uf.shape[0])
    if n == 0:
        return torch.empty(orig_shape, dtype=torch.int64, device=dev)

    norm2 = uf.pow(2).sum(dim=-1)
    if bool((norm2 > float(_E8_BALL36_MAX_NORM2) + 1e-3).any().item()):
        raise ValueError("rank_e8_ball36 received E8 point outside ||u||^2 <= 36 ball")

    is_half = (uf[:, 0] - torch.round(uf[:, 0])).abs() > 0.25
    idx = torch.zeros((n,), dtype=torch.int64, device=dev)

    int_mask = ~is_half
    if bool(int_mask.any().item()):
        ui = torch.round(uf[int_mask]).to(torch.int64)
        m_n = int(ui.shape[0])
        rem_s = torch.full((m_n,), _E8_BALL36_MAX_NORM2, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        r = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            vi = ui[:, dim_idx]
            for v in _E8_BALL36_INT_VALS:
                v2 = v * v
                m_add = (v < vi) & (rem_s >= v2)
                if bool(m_add.any().item()):
                    r[m_add] += dp_int[d_left, rem_s[m_add] - v2, rem_p[m_add] ^ (v & 1)]
            rem_s = rem_s - vi * vi
            rem_p = rem_p ^ (vi & 1)
        idx[int_mask] = r

    if bool(is_half.any().item()):
        uh = torch.round(uf[is_half] - 0.5).to(torch.int64)
        m_n = int(uh.shape[0])
        rem_t = torch.full((m_n,), _E8_BALL36_T_MAX, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        r = torch.full((m_n,), n_int, dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            hi = uh[:, dim_idx]
            for h in _E8_BALL36_HALF_H_VALS:
                th = (h * (h + 1)) // 2
                m_add = (h < hi) & (rem_t >= th)
                if bool(m_add.any().item()):
                    r[m_add] += dp_half[d_left, rem_t[m_add] - th, rem_p[m_add] ^ (h & 1)]
            rem_t = rem_t - (hi * (hi + 1)) // 2
            rem_p = rem_p ^ (hi & 1)
        idx[is_half] = r

    return idx.reshape(orig_shape)


def unrank_e8_ball36(idx: "torch.Tensor", *, dtype: Any = None) -> "torch.Tensor":
    """Exact `O(1)` bijective inverse of `rank_e8_ball36` (`[0, 7659600] -> E8` with `0.0` drift)."""
    import torch

    dp_int_cpu, dp_half_cpu, n_int, _ = _get_e8_ball36_dp_tables()
    dev = idx.device
    out_dtype = torch.float32 if dtype is None else dtype
    dp_int = dp_int_cpu.to(device=dev)
    dp_half = dp_half_cpu.to(device=dev)

    orig_shape = idx.shape
    ix = idx.reshape(-1).to(torch.int64)
    n = int(ix.numel())
    if n == 0:
        return torch.empty((*orig_shape, 8), dtype=out_dtype, device=dev)
    if bool(((ix < 0) | (ix >= _E8_BALL36_TOTAL_POINTS)).any().item()):
        raise ValueError(
            f"Corrupted E8 ball-36 index out of valid range [0, {_E8_BALL36_TOTAL_POINTS - 1}]"
        )

    is_half = ix >= n_int
    out = torch.zeros((n, 8), dtype=torch.float32, device=dev)

    int_mask = ~is_half
    if bool(int_mask.any().item()):
        r = ix[int_mask].clone()
        m_n = int(r.shape[0])
        rem_s = torch.full((m_n,), _E8_BALL36_MAX_NORM2, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        ui = torch.zeros((m_n, 8), dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            chosen = torch.zeros((m_n,), dtype=torch.int64, device=dev)
            done = torch.zeros((m_n,), dtype=torch.bool, device=dev)
            for v in _E8_BALL36_INT_VALS:
                v2 = v * v
                active = (~done) & (rem_s >= v2)
                if not bool(active.any().item()):
                    continue
                cnt = dp_int[d_left, rem_s[active] - v2, rem_p[active] ^ (v & 1)]
                take = r[active] < cnt
                act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
                take_idx = act_idx[take]
                skip_idx = act_idx[~take]
                if take_idx.numel() > 0:
                    chosen[take_idx] = v
                    done[take_idx] = True
                if skip_idx.numel() > 0:
                    r[skip_idx] -= cnt[~take]
            ui[:, dim_idx] = chosen
            rem_s = rem_s - chosen * chosen
            rem_p = rem_p ^ (chosen & 1)
        out[int_mask] = ui.to(torch.float32)

    if bool(is_half.any().item()):
        r = (ix[is_half] - n_int).clone()
        m_n = int(r.shape[0])
        rem_t = torch.full((m_n,), _E8_BALL36_T_MAX, dtype=torch.int64, device=dev)
        rem_p = torch.zeros((m_n,), dtype=torch.int64, device=dev)
        uh = torch.zeros((m_n, 8), dtype=torch.int64, device=dev)
        for dim_idx in range(8):
            d_left = 7 - dim_idx
            chosen = torch.zeros((m_n,), dtype=torch.int64, device=dev)
            done = torch.zeros((m_n,), dtype=torch.bool, device=dev)
            for h in _E8_BALL36_HALF_H_VALS:
                th = (h * (h + 1)) // 2
                active = (~done) & (rem_t >= th)
                if not bool(active.any().item()):
                    continue
                cnt = dp_half[d_left, rem_t[active] - th, rem_p[active] ^ (h & 1)]
                take = r[active] < cnt
                act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
                take_idx = act_idx[take]
                skip_idx = act_idx[~take]
                if take_idx.numel() > 0:
                    chosen[take_idx] = h
                    done[take_idx] = True
                if skip_idx.numel() > 0:
                    r[skip_idx] -= cnt[~take]
            uh[:, dim_idx] = chosen
            rem_t = rem_t - (chosen * (chosen + 1)) // 2
            rem_p = rem_p ^ (chosen & 1)
        out[is_half] = uh.to(torch.float32) + 0.5

    return out.reshape(*orig_shape, 8).to(dtype=out_dtype)


# =============================================================================
# 2. Exact Algebraic Ungerboeck `E8` Coset Partitions
# =============================================================================


@dataclass(frozen=True)
class E8CosetPartitionInfo:
    """Verified geometric & Ungerboeck minimum-distance properties of an `E8` coset partition."""

    partition_mode: str
    num_cosets: int
    num_ungerboeck_families: int
    d_min_full: float
    d_min_superset: float
    d_min_subsets: tuple[float, ...]
    d_min_subset_min: float
    distance_expansion_ratio: float
    distance_expansion_db: float
    coset_leaders: Any  # torch.Tensor (num_cosets, 8)
    subsets_lut: Any | None = None  # optional explicit (num_cosets, M_sub, 8) LUT


def _build_r_similarity_matrix(device: Any = "cpu", dtype: Any = None) -> "torch.Tensor":
    """Return exact `8x8` `E8` similarity operator `R = diag(B2, B2, B2, B2)` (`R^T R = 2 I_8`, `det = 16`)."""
    import torch

    dt = torch.float32 if dtype is None else dtype
    b2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=dt, device=device)
    return torch.block_diag(b2, b2, b2, b2).contiguous()


def _get_e8_re8_coset_leaders(device: Any = "cpu", dtype: Any = None) -> "torch.Tensor":
    """Compute (cached) exact `16` minimal-norm coset leaders of `E8 / (R * E8)` ordered by 4-bit syndrome."""
    global _E8_RE8_LEADERS_CACHE
    import torch

    dt = torch.float32 if dtype is None else dtype
    if _E8_RE8_LEADERS_CACHE is None:
        from .e8_lattice_compressor import _e8_generator_matrices, build_e8_shell_256_codebook

        r64 = _build_r_similarity_matrix(device="cpu", dtype=torch.float64)
        _, g_inv = _e8_generator_matrices(torch.device("cpu"), dtype=torch.float64)
        cb256 = build_e8_shell_256_codebook(device="cpu", dtype=torch.float64)
        coords_sub = (cb256 @ (0.5 * r64)) @ g_inv
        frac = coords_sub - torch.floor(coords_sub + 1e-9)
        bits = torch.round(frac * 2.0).to(torch.int64) & 1
        uniq, inv = torch.unique(bits, dim=0, return_inverse=True)
        if int(uniq.shape[0]) != 16:
            raise RuntimeError(f"Expected 16 exact E8/(R*E8) cosets, got {int(uniq.shape[0])}")
        leaders: list[torch.Tensor] = []
        for j in range(16):
            if bool((uniq[j] == 0).all().item()):
                leaders.append(torch.zeros((8,), dtype=torch.float64))
            else:
                pts_j = cb256[inv == j]
                # Deterministic minimal-norm leader
                norms = pts_j.pow(2).sum(dim=-1)
                best_i = int(norms.argmin().item())
                leaders.append(pts_j[best_i])
        _E8_RE8_LEADERS_CACHE = torch.stack(leaders, dim=0).contiguous()
    return _E8_RE8_LEADERS_CACHE.to(device=device, dtype=dt)


def _get_e8_shell128_base(device: Any = "cpu", dtype: Any = None) -> "torch.Tensor":
    """Return deterministic `128`-point `E8` shell base (`{0}` + `127` Shell-1 roots, `d_min = sqrt(2)`)."""
    global _E8_SHELL128_CACHE
    import torch

    dt = torch.float32 if dtype is None else dtype
    if _E8_SHELL128_CACHE is None:
        from .e8_lattice_compressor import build_e8_shell_256_codebook

        cb256 = build_e8_shell_256_codebook(device="cpu", dtype=torch.float64)
        # Include origin + 112 Type-A integer roots + first 15 Type-B half-integer roots = 128 exact E8 pts
        origin = torch.zeros((1, 8), dtype=torch.float64)
        _E8_SHELL128_CACHE = torch.cat([origin, cb256[:127]], dim=0).contiguous()
    return _E8_SHELL128_CACHE.to(device=device, dtype=dt)


def _pairwise_min_distance(pts: "torch.Tensor") -> float:
    """Compute exact minimum Euclidean distance between distinct points in `pts` `(N, 8)`."""
    import torch

    p64 = pts.detach().to(torch.float64)
    if int(p64.shape[0]) < 2:
        return float("inf")
    dmat = torch.cdist(p64, p64)
    dmat.fill_diagonal_(float("inf"))
    return float(dmat.min().item())


def build_e8_coset_partition(
    partition_mode: str = "e8_re8_16",
    *,
    device: Any = "cpu",
    dtype: Any = None,
) -> E8CosetPartitionInfo:
    """Construct and verify an Ungerboeck `E8` coset partition with strict distance expansion.

    Modes:
      - `"e8_re8_16"`: Exact `16` algebraic cosets of `R * E8` in `E8` (grouped into `4` Ungerboeck
        coset super-families `D_0..D_3`). Verified on `E8-Shell-256`: `d_min_full = sqrt(2) = 1.4142`,
        `d_min_subset = 2.0000` for every coset (`+3.0103 dB` expansion).
      - `"ungerboeck_4coset"`: Explicit `4` maximally separated `E8` coset subsets `D_0, D_1, D_2, D_3`
        (`512 = 4 x 128` expanded `E8` shell points) with 3-level Ungerboeck chain
        `d_min_full = 0.7071 < d_min_superset = 1.0000 < d_min_subset = 1.4142` (`+6.0206 dB` total).
    """
    import torch

    dt = torch.float32 if dtype is None else dtype
    if partition_mode == "e8_re8_16":
        from .e8_lattice_compressor import _e8_generator_matrices, build_e8_shell_256_codebook

        leaders = _get_e8_re8_coset_leaders(device=device, dtype=dt)
        r64 = _build_r_similarity_matrix(device="cpu", dtype=torch.float64)
        _, g_inv = _e8_generator_matrices(torch.device("cpu"), dtype=torch.float64)
        cb256 = build_e8_shell_256_codebook(device="cpu", dtype=torch.float64)
        d_full = _pairwise_min_distance(cb256)
        coords_sub = (cb256 @ (0.5 * r64)) @ g_inv
        bits = torch.round((coords_sub - torch.floor(coords_sub + 1e-9)) * 2.0).to(torch.int64) & 1
        uniq, inv = torch.unique(bits, dim=0, return_inverse=True)
        d_subs: list[float] = []
        shell_lut_list: list[torch.Tensor] = []
        for j in range(16):
            pts_j = cb256[inv == j]
            if bool((uniq[j] == 0).all().item()):
                # Include origin so coset 0 reflects exact R*E8 minimum distance (2.0 from origin to axis shell)
                pts_check = torch.cat([torch.zeros((1, 8), dtype=torch.float64), pts_j], dim=0)
                d_subs.append(_pairwise_min_distance(pts_check))
            else:
                d_subs.append(_pairwise_min_distance(pts_j))
            shell_lut_list.append(pts_j.to(device=device, dtype=dt))
        d_sub_min = min(d_subs)
        ratio = d_sub_min / max(1e-12, d_full)
        return E8CosetPartitionInfo(
            partition_mode="e8_re8_16",
            num_cosets=16,
            num_ungerboeck_families=4,
            d_min_full=round(d_full, 6),
            d_min_superset=round(d_full, 6),
            d_min_subsets=tuple(round(v, 6) for v in d_subs),
            d_min_subset_min=round(d_sub_min, 6),
            distance_expansion_ratio=round(ratio, 6),
            distance_expansion_db=round(20.0 * math.log10(ratio), 4),
            coset_leaders=leaders,
            subsets_lut=torch.stack(shell_lut_list, dim=0).contiguous(),
        )

    if partition_mode == "ungerboeck_4coset":
        # Exact 3-level Ungerboeck chain over E8 deep holes:
        #   Full C:   d_min = sqrt(0.5) = 0.707107
        #   A0, A1:   d_min = 1.000000 (+3.0103 dB)
        #   D0..D3:   d_min = sqrt(2.0) = 1.414214 (+6.0206 dB)
        leaders_64 = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        base128 = _get_e8_shell128_base(device="cpu", dtype=torch.float64)
        subsets_64 = torch.stack([base128 + leaders_64[k].unsqueeze(0) for k in range(4)], dim=0)
        full_512 = subsets_64.reshape(-1, 8)
        a0 = torch.cat([subsets_64[0], subsets_64[2]], dim=0)
        a1 = torch.cat([subsets_64[1], subsets_64[3]], dim=0)
        d_full = _pairwise_min_distance(full_512)
        d_super = min(_pairwise_min_distance(a0), _pairwise_min_distance(a1))
        d_subs = [_pairwise_min_distance(subsets_64[k]) for k in range(4)]
        d_sub_min = min(d_subs)
        ratio = d_sub_min / max(1e-12, d_full)
        return E8CosetPartitionInfo(
            partition_mode="ungerboeck_4coset",
            num_cosets=4,
            num_ungerboeck_families=4,
            d_min_full=round(d_full, 6),
            d_min_superset=round(d_super, 6),
            d_min_subsets=tuple(round(v, 6) for v in d_subs),
            d_min_subset_min=round(d_sub_min, 6),
            distance_expansion_ratio=round(ratio, 6),
            distance_expansion_db=round(20.0 * math.log10(ratio), 4),
            coset_leaders=leaders_64.to(device=device, dtype=dt).contiguous(),
            subsets_lut=subsets_64.to(device=device, dtype=dt).contiguous(),
        )

    raise ValueError(
        f"Unsupported partition_mode {partition_mode!r}; expected 'e8_re8_16' or 'ungerboeck_4coset'"
    )


# =============================================================================
# 3. Finite-State Convolutional Trellis over `E8` Coset Partitions
# =============================================================================


def _validate_num_states(num_states: Any) -> int:
    if isinstance(num_states, bool) or not isinstance(num_states, int):
        raise ValueError(f"num_states must be an integer in {VALID_NUM_STATES}, got {num_states!r}")
    if num_states not in VALID_NUM_STATES:
        raise ValueError(f"Unsupported num_states={num_states}; expected one of {VALID_NUM_STATES}")
    return num_states


def _validate_trellis_mode(trellis_mode: Any) -> str:
    if not isinstance(trellis_mode, str) or trellis_mode not in VALID_TRELLIS_MODES:
        raise ValueError(
            f"Unsupported trellis_mode={trellis_mode!r}; expected one of {VALID_TRELLIS_MODES}"
        )
    return trellis_mode


def _validate_weight_tensor(weight: Any) -> "torch.Tensor":
    import torch

    if not isinstance(weight, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor weight matrix, got {type(weight).__name__}")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix (M, N), got shape {tuple(weight.shape)}")
    if int(weight.shape[0]) <= 0 or int(weight.shape[1]) <= 0:
        raise ValueError(f"Weight matrix must be non-empty, got shape {tuple(weight.shape)}")
    if not bool(torch.isfinite(weight).all().item()):
        raise ValueError("Weight matrix contains NaN or Inf values; refusing to quantize")
    return weight


def _build_trellis_luts(
    num_states: int,
    trellis_mode: str,
    *,
    device: Any = "cpu",
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Build exact `O(1)` forward and predecessor state-transition LUTs for `S in {8, 16}`."""
    import torch

    s_cnt = _validate_num_states(num_states)
    mode = _validate_trellis_mode(trellis_mode)

    next_state_lut = torch.zeros((s_cnt, 2), dtype=torch.int64)
    branch_coset_lut = torch.zeros((s_cnt, 2), dtype=torch.int64)
    pred_state_lut = torch.zeros((s_cnt, 2), dtype=torch.int64)
    pred_branch_lut = torch.zeros((s_cnt, 2), dtype=torch.int64)
    pred_coset_lut = torch.zeros((s_cnt, 2), dtype=torch.int64)
    counts = [0] * s_cnt

    if mode == "e8_re8_ball24":
        polys = _RATE14_POLYS[s_cnt]
        for s in range(s_cnt):
            for u in (0, 1):
                ns = ((s << 1) | u) & (s_cnt - 1)
                reg = (s << 1) | u
                cid = 0
                for bit_pos, poly in enumerate(polys):
                    cid |= (bin(reg & poly).count("1") & 1) << bit_pos
                next_state_lut[s, u] = ns
                branch_coset_lut[s, u] = cid
                slot = counts[ns]
                pred_state_lut[ns, slot] = s
                pred_branch_lut[ns, slot] = u
                pred_coset_lut[ns, slot] = cid
                counts[ns] += 1
    else:
        # Rate-1/2 Ungerboeck feedforward convolutional trellis with exact butterfly property:
        # outgoing pair from every state and incoming pair to every state are strictly {0, 2} or {1, 3}.
        for s in range(s_cnt):
            for u in (0, 1):
                ns = ((s << 1) | u) & (s_cnt - 1)
                if s_cnt == 8:
                    b1, b2, b3 = (s >> 2) & 1, (s >> 1) & 1, s & 1
                    y0 = b2
                    y1 = u ^ b1 ^ b3
                else:
                    b1, b2, b3, b4 = (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
                    y0 = b2 ^ b3
                    y1 = u ^ b1 ^ b4
                cid = (y1 << 1) | y0
                next_state_lut[s, u] = ns
                branch_coset_lut[s, u] = cid
                slot = counts[ns]
                pred_state_lut[ns, slot] = s
                pred_branch_lut[ns, slot] = u
                pred_coset_lut[ns, slot] = cid
                counts[ns] += 1

    return (
        next_state_lut.to(device=device),
        branch_coset_lut.to(device=device),
        pred_state_lut.to(device=device),
        pred_branch_lut.to(device=device),
        pred_coset_lut.to(device=device),
    )


@dataclass
class PackedE8TrellisWeight:
    """Bit-exact packed Trellis-Coded `E8` weight representation with honest byte accounting."""

    orig_shape: tuple[int, int]
    padded_in_features: int
    fwht_block_size: int
    num_states: int
    trellis_mode: str
    bits_per_block: int
    packed_codes: Any  # torch.Tensor uint8: (M, T, 3) for 24-bit or (M, T) for 8-bit LUT
    row_scales: Any    # torch.Tensor float16 (M,)
    radial_alpha: float
    radial_power: float
    use_hadamard: bool
    hadamard_seed: int
    init_state: int = 0

    @property
    def num_blocks_per_row(self) -> int:
        return int(self.padded_in_features) // 8

    @property
    def payload_bytes(self) -> int:
        return int(self.packed_codes.numel() * self.packed_codes.element_size())

    @property
    def scale_bytes(self) -> int:
        return int(self.row_scales.numel() * self.row_scales.element_size())

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.scale_bytes

    @property
    def payload_bits_per_weight(self) -> float:
        n_w = max(1, int(self.orig_shape[0]) * int(self.orig_shape[1]))
        return round((8.0 * float(self.payload_bytes)) / float(n_w), 6)

    @property
    def effective_bits_per_weight(self) -> float:
        n_w = max(1, int(self.orig_shape[0]) * int(self.orig_shape[1]))
        return round((8.0 * float(self.total_bytes)) / float(n_w), 6)


def _pack_u1_idx23_to_u8x3(path_bits: "torch.Tensor", idx23: "torch.Tensor") -> "torch.Tensor":
    """Pack `1`-bit trellis path `u_t` + `23`-bit intra-coset index into `(M, T, 3)` `uint8`."""
    import torch

    word24 = (path_bits.to(torch.int64) & 1) | ((idx23.to(torch.int64) & 0x7FFFFF) << 1)
    b0 = (word24 & 0xFF).to(torch.uint8)
    b1 = ((word24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((word24 >> 16) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2), dim=-1).contiguous()


def _unpack_u8x3_to_u1_idx23(packed_u8: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Unpack `(M, T, 3)` `uint8` into exact `1`-bit path `u_t` and `23`-bit index `idx23`."""
    import torch

    if packed_u8.ndim != 3 or int(packed_u8.shape[-1]) != 3:
        raise ValueError(
            f"Corrupted 24-bit trellis bitstream: expected shape (M, T, 3), got {tuple(packed_u8.shape)}"
        )
    if packed_u8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed_codes, got dtype {packed_u8.dtype}")
    b0 = packed_u8[..., 0].to(torch.int64)
    b1 = packed_u8[..., 1].to(torch.int64)
    b2 = packed_u8[..., 2].to(torch.int64)
    word24 = b0 | (b1 << 8) | (b2 << 16)
    path_bits = word24 & 1
    idx23 = (word24 >> 1) & 0x7FFFFF
    return path_bits, idx23


def _pack_u1_idx7_to_u8(path_bits: "torch.Tensor", idx7: "torch.Tensor") -> "torch.Tensor":
    """Pack `1`-bit trellis path `u_t` + `7`-bit intra-subset index into `(M, T)` `uint8`."""
    import torch

    word8 = (path_bits.to(torch.int64) & 1) | ((idx7.to(torch.int64) & 0x7F) << 1)
    return word8.to(torch.uint8).contiguous()


def _unpack_u8_to_u1_idx7(packed_u8: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Unpack `(M, T)` `uint8` into exact `1`-bit path `u_t` and `7`-bit index `idx7`."""
    import torch

    if packed_u8.ndim != 2:
        raise ValueError(
            f"Corrupted 8-bit trellis bitstream: expected shape (M, T), got {tuple(packed_u8.shape)}"
        )
    if packed_u8.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed_codes, got dtype {packed_u8.dtype}")
    w = packed_u8.to(torch.int64)
    return w & 1, (w >> 1) & 0x7F


def _parse_block8_hessian(
    hessian: Any,
    *,
    orig_n: int,
    n_pad: int,
    device: Any,
) -> "torch.Tensor":
    """Validate and normalize a diagonal or full block-8 SPD Hessian into `(T, 8, 8)` float32."""
    import torch
    import torch.nn.functional as F

    if not isinstance(hessian, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for hessian, got {type(hessian).__name__}")
    if not bool(torch.isfinite(hessian).all().item()):
        raise ValueError("Hessian contains NaN or Inf values")

    t_blocks = n_pad // 8
    hf = hessian.detach().to(device=device, dtype=torch.float32)

    if hf.ndim == 1:
        if int(hf.shape[0]) not in (orig_n, n_pad):
            raise ValueError(
                f"1D diagonal Hessian length {int(hf.shape[0])} does not match N={orig_n} (or padded {n_pad})"
            )
        if bool((hf <= 0.0).any().item()):
            raise ValueError("Diagonal Hessian entries must be strictly positive")
        if int(hf.shape[0]) < n_pad:
            hf = F.pad(hf, (0, n_pad - int(hf.shape[0])), value=1.0)
        return torch.diag_embed(hf.view(t_blocks, 8)).contiguous()

    if hf.ndim == 2:
        if tuple(hf.shape) == (8, 8):
            sym = 0.5 * (hf + hf.t())
            eigs = torch.linalg.eigvalsh(sym.to(torch.float64))
            if float(eigs.min().item()) <= 0.0:
                raise ValueError("Shared 8x8 Hessian matrix must be symmetric positive definite")
            return sym.unsqueeze(0).expand(t_blocks, 8, 8).contiguous()
        if tuple(hf.shape) == (t_blocks, 8):
            if bool((hf <= 0.0).any().item()):
                raise ValueError("Block-8 diagonal Hessian entries must be strictly positive")
            return torch.diag_embed(hf).contiguous()
        if int(hf.shape[0]) == int(hf.shape[1]) and int(hf.shape[0]) in (orig_n, n_pad):
            sym = 0.5 * (hf + hf.t())
            if int(sym.shape[0]) < n_pad:
                pad_d = n_pad - int(sym.shape[0])
                full = torch.eye(n_pad, dtype=torch.float32, device=device)
                full[: int(sym.shape[0]), : int(sym.shape[1])] = sym
                sym = full
            blocks = torch.stack(
                [sym[8 * b : 8 * (b + 1), 8 * b : 8 * (b + 1)] for b in range(t_blocks)], dim=0
            )
            eigs = torch.linalg.eigvalsh(blocks.to(torch.float64))
            if float(eigs.min().item()) <= 0.0:
                raise ValueError("Block-8 diagonal blocks of full Hessian must be positive definite")
            return blocks.contiguous()
        raise ValueError(
            f"Unsupported 2D Hessian shape {tuple(hf.shape)}; expected (8, 8), ({t_blocks}, 8), or ({orig_n}, {orig_n})"
        )

    if hf.ndim == 3:
        if tuple(hf.shape) != (t_blocks, 8, 8):
            raise ValueError(
                f"Expected 3D block-8 Hessian shape ({t_blocks}, 8, 8), got {tuple(hf.shape)}"
            )
        sym = 0.5 * (hf + hf.transpose(-1, -2))
        eigs = torch.linalg.eigvalsh(sym.to(torch.float64))
        if float(eigs.min().item()) <= 0.0:
            raise ValueError("Per-block 8x8 Hessian matrices must be symmetric positive definite")
        return sym.contiguous()

    raise ValueError(f"Unsupported Hessian ndim={hf.ndim}; expected 1D, 2D, or 3D tensor")


class E8TrellisQuantizer:
    """Finite-state convolutional trellis quantizer over Ungerboeck `E8` coset partitions.

    Every state `s in {0, ..., S-1}` (`S in {8, 16}`) has strictly `2` outgoing branches
    (`u_t in {0, 1}` = `1` path bit per 8-D block) so total rate is `1 + (B - 1) = B` bits
    per 8-D block (exact same bit rate as standalone `E8`, zero extra bits per block).
    """

    def __init__(
        self,
        *,
        num_states: int = 16,
        trellis_mode: str = "e8_re8_ball24",
        radial_alpha: float = _DEFAULT_RADIAL_ALPHA,
        radial_power: float = _DEFAULT_RADIAL_POWER,
        radial_probes: tuple[float, ...] = _DEFAULT_RADIAL_PROBES,
        device: Any = "cpu",
    ) -> None:
        self.num_states = _validate_num_states(num_states)
        self.trellis_mode = _validate_trellis_mode(trellis_mode)
        self.radial_alpha = float(radial_alpha)
        self.radial_power = float(radial_power)
        self.radial_probes = tuple(float(p) for p in radial_probes)
        if self.radial_alpha <= 0.0 or self.radial_power <= 0.0:
            raise ValueError(
                f"radial_alpha and radial_power must be > 0, got ({self.radial_alpha}, {self.radial_power})"
            )
        if len(self.radial_probes) == 0:
            raise ValueError("radial_probes must be non-empty")

        import torch

        self.device = torch.device(device)
        part_mode = "e8_re8_16" if self.trellis_mode == "e8_re8_ball24" else "ungerboeck_4coset"
        self.partition_info = build_e8_coset_partition(part_mode, device=self.device, dtype=torch.float32)
        self.bits_per_block = 24 if self.trellis_mode == "e8_re8_ball24" else 8
        self.num_cosets = self.partition_info.num_cosets
        self.coset_leaders = self.partition_info.coset_leaders
        self.subsets_lut = self.partition_info.subsets_lut
        self.r_mat = _build_r_similarity_matrix(device=self.device, dtype=torch.float32)
        (
            self.next_state_lut,
            self.branch_coset_lut,
            self.pred_state_lut,
            self.pred_branch_lut,
            self.pred_coset_lut,
        ) = _build_trellis_luts(self.num_states, self.trellis_mode, device=self.device)

    def to(self, device: Any) -> "E8TrellisQuantizer":
        """Move cached LUTs onto `device` if needed."""
        import torch

        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.coset_leaders = self.coset_leaders.to(target)
        if self.subsets_lut is not None:
            self.subsets_lut = self.subsets_lut.to(target)
        self.r_mat = self.r_mat.to(target)
        self.next_state_lut = self.next_state_lut.to(target)
        self.branch_coset_lut = self.branch_coset_lut.to(target)
        self.pred_state_lut = self.pred_state_lut.to(target)
        self.pred_branch_lut = self.pred_branch_lut.to(target)
        self.pred_coset_lut = self.pred_coset_lut.to(target)
        return self

    def _run_viterbi_dp(
        self,
        branch_costs: "torch.Tensor",
        *,
        init_state: int = 0,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Exact vectorized Viterbi DP over `(M, T, K)` coset distortions.

        Returns `(path_bits, coset_seq)` of shapes `(M, T)` int64 where `path_bits in {0, 1}`
        strictly reproduces `coset_seq` when fed through `next_state_lut` / `branch_coset_lut`.
        """
        import torch

        if not (0 <= int(init_state) < self.num_states):
            raise ValueError(f"init_state={init_state} out of range [0, {self.num_states - 1}]")
        m_rows, t_steps, n_k = int(branch_costs.shape[0]), int(branch_costs.shape[1]), int(branch_costs.shape[2])
        if n_k != self.num_cosets:
            raise ValueError(f"Expected {self.num_cosets} coset costs, got {n_k}")
        dev = branch_costs.device
        self.to(dev)

        s_cnt = self.num_states
        cost = torch.full((m_rows, s_cnt), float("inf"), dtype=torch.float64, device=dev)
        cost[:, int(init_state)] = 0.0
        bp_state = torch.zeros((t_steps, m_rows, s_cnt), dtype=torch.int64, device=dev)
        bp_branch = torch.zeros((t_steps, m_rows, s_cnt), dtype=torch.int64, device=dev)
        ar_s = torch.arange(s_cnt, device=dev, dtype=torch.int64).unsqueeze(0)
        d64 = branch_costs.to(torch.float64)

        for t in range(t_steps):
            tot = cost[:, self.pred_state_lut] + d64[:, t, self.pred_coset_lut]  # (M, S, 2)
            win = tot.argmin(dim=-1)  # (M, S)
            cost = tot.gather(-1, win.unsqueeze(-1)).squeeze(-1)
            bp_state[t] = self.pred_state_lut[ar_s, win]
            bp_branch[t] = self.pred_branch_lut[ar_s, win]

        cur_state = cost.argmin(dim=-1)  # (M,)
        path_bits = torch.zeros((m_rows, t_steps), dtype=torch.int64, device=dev)
        coset_seq = torch.zeros((m_rows, t_steps), dtype=torch.int64, device=dev)
        row_idx = torch.arange(m_rows, device=dev, dtype=torch.int64)

        for t in range(t_steps - 1, -1, -1):
            prev_s = bp_state[t, row_idx, cur_state]
            br_u = bp_branch[t, row_idx, cur_state]
            path_bits[:, t] = br_u
            coset_seq[:, t] = self.branch_coset_lut[prev_s, br_u]
            cur_state = prev_s

        return path_bits, coset_seq

    def _inverse_radial_warp(self, q_e8: "torch.Tensor") -> "torch.Tensor":
        """Deterministic inverse radial non-uniform companding `(||q|| / alpha)^(1/p) * (q / ||q||)`."""
        import torch

        qr = q_e8.norm(dim=-1)
        r_out = (qr / self.radial_alpha).clamp_min(1e-9).pow(1.0 / self.radial_power)
        return torch.where(
            (qr > 1e-8).unsqueeze(-1),
            q_e8 * (r_out / qr.clamp_min(1e-8)).unsqueeze(-1),
            torch.zeros_like(q_e8),
        )

    def _coset_candidates_ball24(
        self,
        x_norm: "torch.Tensor",
        hessian_blocks: "torch.Tensor | None" = None,
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Compute best candidate `(u_q, x_hat, cost)` per `E8 / (R * E8)` coset `j in 0..15`."""
        import torch
        from .e8_lattice_compressor import quantize_e8

        dev = x_norm.device
        self.to(dev)
        m_rows, t_blocks, _ = x_norm.shape
        r = x_norm.norm(dim=-1).clamp_min(1e-8)
        y0 = x_norm * (self.radial_alpha * r.pow(self.radial_power - 1.0)).unsqueeze(-1)
        half_r = 0.5 * self.r_mat

        costs_list: list[torch.Tensor] = []
        u_best_list: list[torch.Tensor] = []
        xh_best_list: list[torch.Tensor] = []

        for j in range(16):
            cj = self.coset_leaders[j]
            best_d = torch.full((m_rows, t_blocks), float("inf"), dtype=torch.float32, device=dev)
            best_u = torch.zeros_like(x_norm)
            best_xh = torch.zeros_like(x_norm)

            for mult in self.radial_probes:
                ym = y0 * mult
                u_in = (ym - cj) @ half_r
                u_q = quantize_e8(u_in, backend="pytorch")
                u_r2 = u_q.pow(2).sum(dim=-1)
                if bool((u_r2 > float(_E8_BALL36_MAX_NORM2) + 0.05).any().item()):
                    uw = u_in.clone()
                    for _ in range(12):
                        over = u_r2 > float(_E8_BALL36_MAX_NORM2) + 0.05
                        if not bool(over.any().item()):
                            break
                        uw[over] *= 0.90
                        u_q[over] = quantize_e8(uw[over], backend="pytorch")
                        u_r2 = u_q.pow(2).sum(dim=-1)
                    still_over = u_r2 > float(_E8_BALL36_MAX_NORM2) + 0.05
                    if bool(still_over.any().item()):
                        u_q[still_over] = 0.0

                q_pt = cj + u_q @ self.r_mat
                xh = self._inverse_radial_warp(q_pt)
                diff = x_norm - xh
                if hessian_blocks is None:
                    d = diff.pow(2).sum(dim=-1)
                else:
                    d = torch.einsum("mti,tij,mtj->mt", diff, hessian_blocks, diff)
                imp = d < best_d
                best_d = torch.where(imp, d, best_d)
                best_u = torch.where(imp.unsqueeze(-1), u_q, best_u)
                best_xh = torch.where(imp.unsqueeze(-1), xh, best_xh)

            costs_list.append(best_d)
            u_best_list.append(best_u)
            xh_best_list.append(best_xh)

        return (
            torch.stack(costs_list, dim=-1),   # (M, T, 16)
            torch.stack(u_best_list, dim=2),   # (M, T, 16, 8)
            torch.stack(xh_best_list, dim=2),  # (M, T, 16, 8)
        )

    def _coset_candidates_lut4(
        self,
        x_norm: "torch.Tensor",
        hessian_blocks: "torch.Tensor | None" = None,
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Compute exact minimum-distance intra-subset index for each of the `4` Ungerboeck subsets."""
        import torch

        dev = x_norm.device
        self.to(dev)
        assert self.subsets_lut is not None
        cb = self.subsets_lut  # (4, 128, 8)
        # Scale subsets to unit average coord variance so shell radii match unit-variance inputs
        cb_rms = float(cb.pow(2).mean().sqrt().clamp_min(1e-6).item())
        cb_u = cb / cb_rms

        # diff: (M, T, 4, 128, 8) -> evaluate per subset to keep peak RAM tiny
        costs_list: list[torch.Tensor] = []
        idx_list: list[torch.Tensor] = []
        xh_list: list[torch.Tensor] = []
        for k in range(4):
            ck = cb_u[k]  # (128, 8)
            diff = x_norm.unsqueeze(2) - ck.view(1, 1, 128, 8)
            if hessian_blocks is None:
                d = diff.pow(2).sum(dim=-1)  # (M, T, 128)
            else:
                d = torch.einsum("mtci,tij,mtcj->mtc", diff, hessian_blocks, diff)
            min_d, min_i = d.min(dim=-1)  # (M, T)
            costs_list.append(min_d)
            idx_list.append(min_i)
            xh_list.append(ck[min_i])
        return (
            torch.stack(costs_list, dim=-1),  # (M, T, 4)
            torch.stack(idx_list, dim=-1),    # (M, T, 4)
            torch.stack(xh_list, dim=2),      # (M, T, 4, 8)
        )

    def encode(
        self,
        weight: "torch.Tensor",
        *,
        use_hadamard: bool = True,
        seed: int = 2026,
        hessian: "torch.Tensor | None" = None,
        init_state: int = 0,
    ) -> PackedE8TrellisWeight:
        """Encode 2D weight matrix `(M, N)` via exact Viterbi DP over `E8` coset partitions."""
        import torch
        from .e8_lattice_compressor import _blocked_fwht, _fwht_sign_vector, _pad_to_fwht_mult8

        w_in = _validate_weight_tensor(weight)
        m_rows, n_cols = int(w_in.shape[0]), int(w_in.shape[1])
        dev = w_in.device
        self.to(dev)
        wf = w_in.detach().to(torch.float32)

        w_pad, n_pad, block_h = _pad_to_fwht_mult8(wf)
        t_blocks = n_pad // 8

        hess_blocks: torch.Tensor | None = None
        if hessian is not None:
            hess_blocks = _parse_block8_hessian(hessian, orig_n=n_cols, n_pad=n_pad, device=dev)
            if use_hadamard:
                # Enforce exact block-8 FWHT so Q_t H^(t) Q_t^T is algebraically exact for any N
                block_h = 8
                signs_h = _fwht_sign_vector(n_pad, seed=int(seed), device=dev).view(t_blocks, 8)
                eye8 = torch.eye(8, dtype=torch.float32, device=dev)
                from .blackwell_kv_kernel import fwht_torch

                h8 = fwht_torch(eye8)
                q_blk = h8.unsqueeze(0) * signs_h.unsqueeze(1)
                hess_blocks = torch.einsum("tij,tjk,tlk->til", q_blk, hess_blocks, q_blk).contiguous()

        if use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=int(seed), device=dev)
            w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)
        else:
            w_rot = w_pad

        row_std = w_rot.std(dim=-1, keepdim=True).clamp_min(1e-7)
        x_norm = (w_rot / row_std).view(m_rows, t_blocks, 8)
        w_blk = w_rot.view(m_rows, t_blocks, 8)

        if self.trellis_mode == "e8_re8_ball24":
            costs, u_cands, xh_cands = self._coset_candidates_ball24(x_norm, hessian_blocks=hess_blocks)
            path_bits, coset_seq = self._run_viterbi_dp(costs, init_state=init_state)
            sel_u = u_cands.gather(
                2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
            ).squeeze(2)
            idx23 = rank_e8_ball36(sel_u)
            packed_codes = _pack_u1_idx23_to_u8x3(path_bits, idx23)
            # Reconstruct with the exact same algebraic ops as decode for 0.0 drift
            rec_n = xh_cands.gather(
                2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
            ).squeeze(2)
        else:
            costs, idx_cands, xh_cands = self._coset_candidates_lut4(x_norm, hessian_blocks=hess_blocks)
            path_bits, coset_seq = self._run_viterbi_dp(costs, init_state=init_state)
            sel_idx = idx_cands.gather(-1, coset_seq.unsqueeze(-1)).squeeze(-1)
            packed_codes = _pack_u1_idx7_to_u8(path_bits, sel_idx)
            rec_n = xh_cands.gather(
                2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)
            ).squeeze(2)

        if hess_blocks is None:
            num = (w_blk.to(torch.float64) * rec_n.to(torch.float64)).sum(dim=(1, 2))
            den = rec_n.to(torch.float64).pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        else:
            h64 = hess_blocks.to(torch.float64)
            w64 = w_blk.to(torch.float64)
            r64 = rec_n.to(torch.float64)
            num = torch.einsum("mti,tij,mtj->m", w64, h64, r64)
            den = torch.einsum("mti,tij,mtj->m", r64, h64, r64).clamp_min(1e-12)
        row_scales = (num / den).to(torch.float16).contiguous()

        return PackedE8TrellisWeight(
            orig_shape=(m_rows, n_cols),
            padded_in_features=n_pad,
            fwht_block_size=block_h,
            num_states=self.num_states,
            trellis_mode=self.trellis_mode,
            bits_per_block=self.bits_per_block,
            packed_codes=packed_codes,
            row_scales=row_scales,
            radial_alpha=self.radial_alpha,
            radial_power=self.radial_power,
            use_hadamard=bool(use_hadamard),
            hadamard_seed=int(seed),
            init_state=int(init_state),
        )

    def _trace_cosets_sequential_lut(
        self,
        path_bits: "torch.Tensor",
        *,
        init_state: int = 0,
    ) -> "torch.Tensor":
        """Exact `O(1)`-per-step sequential state-transition LUT walk."""
        import torch

        m_rows, t_steps = int(path_bits.shape[0]), int(path_bits.shape[1])
        dev = path_bits.device
        self.to(dev)
        state = torch.full((m_rows,), int(init_state), dtype=torch.int64, device=dev)
        cosets = torch.empty((m_rows, t_steps), dtype=torch.int64, device=dev)
        for t in range(t_steps):
            u_t = path_bits[:, t]
            cosets[:, t] = self.branch_coset_lut[state, u_t]
            state = self.next_state_lut[state, u_t]
        return cosets

    def _trace_cosets_parallel_lut(
        self,
        path_bits: "torch.Tensor",
        *,
        init_state: int = 0,
    ) -> "torch.Tensor":
        """Exact `O(1)`-depth vectorized shift-register LUT decode (bit-identical to sequential LUT!)."""
        import torch

        m_rows, t_steps = int(path_bits.shape[0]), int(path_bits.shape[1])
        dev = path_bits.device
        self.to(dev)
        nu = int(round(math.log2(self.num_states)))  # 3 for S=8, 4 for S=16
        # Prepend init_state bits in MSB-first order so window of width `nu` before t equals exact state_t
        init_bits = torch.tensor(
            [((int(init_state) >> (nu - 1 - b)) & 1) for b in range(nu)],
            dtype=torch.int64,
            device=dev,
        ).unsqueeze(0).expand(m_rows, nu)
        ext = torch.cat((init_bits, path_bits), dim=1)  # (M, nu + T)
        states = torch.zeros((m_rows, t_steps), dtype=torch.int64, device=dev)
        for b in range(nu):
            states = (states << 1) | ext[:, b : b + t_steps]
        return self.branch_coset_lut[states, path_bits]

    def decode(
        self,
        packed: PackedE8TrellisWeight,
        *,
        sequential_lut: bool = False,
    ) -> "torch.Tensor":
        """Decode `PackedE8TrellisWeight` via `O(1)` state-transition LUT with `0.0` drift."""
        import torch
        from .e8_lattice_compressor import _blocked_fwht, _fwht_sign_vector

        if not isinstance(packed, PackedE8TrellisWeight):
            raise ValueError(f"Expected PackedE8TrellisWeight, got {type(packed).__name__}")
        if packed.num_states != self.num_states or packed.trellis_mode != self.trellis_mode:
            raise ValueError(
                f"Quantizer mismatch: quantizer=(S={self.num_states}, mode={self.trellis_mode!r}) "
                f"vs packed=(S={packed.num_states}, mode={packed.trellis_mode!r})"
            )
        if not (0 <= int(packed.init_state) < self.num_states):
            raise ValueError(
                f"Corrupted init_state={packed.init_state}; expected [0, {self.num_states - 1}]"
            )
        m_rows, n_cols = int(packed.orig_shape[0]), int(packed.orig_shape[1])
        n_pad = int(packed.padded_in_features)
        if m_rows <= 0 or n_cols <= 0 or n_pad < n_cols or (n_pad % 8) != 0:
            raise ValueError(
                f"Corrupted packed dimensions: orig_shape={packed.orig_shape}, padded_in_features={n_pad}"
            )
        t_expected = n_pad // 8

        if not isinstance(packed.packed_codes, torch.Tensor):
            raise ValueError(
                f"Corrupted packed_codes: expected torch.Tensor, got {type(packed.packed_codes).__name__}"
            )
        if not isinstance(packed.row_scales, torch.Tensor) or tuple(packed.row_scales.shape) != (m_rows,):
            raise ValueError(
                f"Corrupted row_scales: expected shape ({m_rows},), got "
                f"{tuple(packed.row_scales.shape) if isinstance(packed.row_scales, torch.Tensor) else type(packed.row_scales).__name__}"
            )
        if not bool(torch.isfinite(packed.row_scales).all().item()):
            raise ValueError("Corrupted row_scales containing NaN or Inf")
        if packed.use_hadamard:
            bh = int(packed.fwht_block_size)
            if bh <= 0 or (bh & (bh - 1)) != 0 or (n_pad % bh) != 0:
                raise ValueError(
                    f"Corrupted fwht_block_size={bh} for padded_in_features={n_pad}"
                )

        dev = packed.packed_codes.device
        self.to(dev)

        if self.trellis_mode == "e8_re8_ball24":
            path_bits, idx23 = _unpack_u8x3_to_u1_idx23(packed.packed_codes)
            if tuple(path_bits.shape) != (m_rows, t_expected):
                raise ValueError(
                    f"Corrupted trellis bitstream length: expected ({m_rows}, {t_expected}, 3), "
                    f"got {tuple(packed.packed_codes.shape)}"
                )
            coset_seq = (
                self._trace_cosets_sequential_lut(path_bits, init_state=packed.init_state)
                if sequential_lut
                else self._trace_cosets_parallel_lut(path_bits, init_state=packed.init_state)
            )
            u_q = unrank_e8_ball36(idx23, dtype=torch.float32)  # (M, T, 8)
            leaders_sel = self.coset_leaders[coset_seq]          # (M, T, 8)
            q_pt = leaders_sel + u_q @ self.r_mat
            # Use packed radial parameters so decoding is completely self-contained
            qr = q_pt.norm(dim=-1)
            r_out = (qr / float(packed.radial_alpha)).clamp_min(1e-9).pow(1.0 / float(packed.radial_power))
            rec_n = torch.where(
                (qr > 1e-8).unsqueeze(-1),
                q_pt * (r_out / qr.clamp_min(1e-8)).unsqueeze(-1),
                torch.zeros_like(q_pt),
            )
        else:
            path_bits, idx7 = _unpack_u8_to_u1_idx7(packed.packed_codes)
            if tuple(path_bits.shape) != (m_rows, t_expected):
                raise ValueError(
                    f"Corrupted trellis bitstream length: expected ({m_rows}, {t_expected}), "
                    f"got {tuple(packed.packed_codes.shape)}"
                )
            coset_seq = (
                self._trace_cosets_sequential_lut(path_bits, init_state=packed.init_state)
                if sequential_lut
                else self._trace_cosets_parallel_lut(path_bits, init_state=packed.init_state)
            )
            assert self.subsets_lut is not None
            cb_rms = float(self.subsets_lut.pow(2).mean().sqrt().clamp_min(1e-6).item())
            cb_u = self.subsets_lut / cb_rms
            rec_n = cb_u[coset_seq, idx7]  # O(1) LUT gather!

        w_rot = (rec_n * packed.row_scales.to(device=dev, dtype=torch.float32).view(m_rows, 1, 1)).reshape(
            m_rows, n_pad
        )
        if packed.use_hadamard:
            signs = _fwht_sign_vector(n_pad, seed=int(packed.hadamard_seed), device=dev)
            w_pad = _blocked_fwht(w_rot, block_h=int(packed.fwht_block_size), signs=signs, inverse=True)
        else:
            w_pad = w_rot
        return w_pad[:, :n_cols].contiguous()


# =============================================================================
# 4. Top-Level Functional API (`viterbi_encode_*`, `decode_e8_trellis`)
# =============================================================================


def viterbi_encode_e8_trellis(
    weight: "torch.Tensor",
    *,
    quantizer: E8TrellisQuantizer | None = None,
    num_states: int = 16,
    trellis_mode: str = "e8_re8_ball24",
    use_hadamard: bool = True,
    seed: int = 2026,
    init_state: int = 0,
) -> PackedE8TrellisWeight:
    """Vectorized Viterbi DP encoder over `E8` coset partitions (exact same rate as standalone `E8`)."""
    w = _validate_weight_tensor(weight)
    q = (
        quantizer
        if quantizer is not None
        else E8TrellisQuantizer(num_states=num_states, trellis_mode=trellis_mode, device=w.device)
    )
    return q.encode(w, use_hadamard=use_hadamard, seed=seed, hessian=None, init_state=init_state)


def viterbi_encode_e8_trellis_hessian(
    weight: "torch.Tensor",
    hessian: "torch.Tensor",
    *,
    quantizer: E8TrellisQuantizer | None = None,
    num_states: int = 16,
    trellis_mode: str = "e8_re8_ball24",
    use_hadamard: bool = False,
    seed: int = 2026,
    init_state: int = 0,
) -> PackedE8TrellisWeight:
    """Hessian-weighted Viterbi DP encoder supporting block-8 diagonal or full SPD Hessians.

    Minimizes exact calibration-weighted quadratic error `(w - w_hat)^T H (w - w_hat)` so TCQ
    stacks cleanly with `LDLQ` / activation-Hessian whitening.
    """
    w = _validate_weight_tensor(weight)
    if hessian is None:
        raise ValueError("hessian must be provided for viterbi_encode_e8_trellis_hessian")
    q = (
        quantizer
        if quantizer is not None
        else E8TrellisQuantizer(num_states=num_states, trellis_mode=trellis_mode, device=w.device)
    )
    return q.encode(w, use_hadamard=use_hadamard, seed=seed, hessian=hessian, init_state=init_state)


def decode_e8_trellis(
    packed: PackedE8TrellisWeight,
    *,
    quantizer: E8TrellisQuantizer | None = None,
    sequential_lut: bool = False,
) -> "torch.Tensor":
    """Bit-exact `O(1)` LUT decoder for `PackedE8TrellisWeight` (`max_decode_drift == 0.0`)."""
    if not isinstance(packed, PackedE8TrellisWeight):
        raise ValueError(f"Expected PackedE8TrellisWeight, got {type(packed).__name__}")
    _validate_num_states(packed.num_states)
    _validate_trellis_mode(packed.trellis_mode)
    dev = packed.packed_codes.device if hasattr(packed.packed_codes, "device") else "cpu"
    q = (
        quantizer
        if quantizer is not None
        else E8TrellisQuantizer(
            num_states=packed.num_states,
            trellis_mode=packed.trellis_mode,
            radial_alpha=packed.radial_alpha,
            radial_power=packed.radial_power,
            device=dev,
        )
    )
    return q.decode(packed, sequential_lut=sequential_lut)


# =============================================================================
# 5. Standalone `E8` Exact-Rate Baselines & Falsifiable Benchmark
# =============================================================================


def standalone_e8_voronoi_3bit(
    weight: "torch.Tensor",
    *,
    use_hadamard: bool = True,
    seed: int = 2026,
    alpha: float = _STANDALONE_E8_3BIT_ALPHA,
) -> tuple["torch.Tensor", dict[str, Any]]:
    """Exact standalone `E8 / (8 * E8)` Voronoi baseline (`24` bits / `3` bytes per 8-D block = `3.000 b/w`)."""
    import torch
    from .e8_lattice_compressor import (
        _blocked_fwht,
        _fwht_sign_vector,
        _pad_to_fwht_mult8,
        _voronoi_decode_e8,
        _voronoi_encode_e8,
    )

    wf = _validate_weight_tensor(weight).detach().to(torch.float32)
    m_rows, n_cols = int(wf.shape[0]), int(wf.shape[1])
    dev = wf.device
    w_pad, n_pad, block_h = _pad_to_fwht_mult8(wf)
    if use_hadamard:
        signs = _fwht_sign_vector(n_pad, seed=int(seed), device=dev)
        w_rot = _blocked_fwht(w_pad, block_h=block_h, signs=signs, inverse=False)
    else:
        signs = None
        w_rot = w_pad

    k_mod, row_scales = _voronoi_encode_e8(
        w_rot.view(m_rows, n_pad // 8, 8), modulus=8, alpha=float(alpha)
    )
    dec_rot = _voronoi_decode_e8(k_mod, row_scales, modulus=8).reshape(m_rows, n_pad)
    if use_hadamard:
        assert signs is not None
        w_pad_hat = _blocked_fwht(dec_rot, block_h=block_h, signs=signs, inverse=True)
    else:
        w_pad_hat = dec_rot
    w_hat = w_pad_hat[:, :n_cols].contiguous()

    # Exact byte accounting: 8 x 3-bit digits = 24 bits = 3 bytes per 8-D block + fp16 row scales
    payload_bytes = m_rows * (n_pad // 8) * 3
    scale_bytes = int(row_scales.numel() * row_scales.element_size())
    total_bytes = payload_bytes + scale_bytes
    n_w = m_rows * n_cols
    return w_hat, {
        "mode": "standalone_e8_3bit_voronoi",
        "payload_bytes": payload_bytes,
        "scale_bytes": scale_bytes,
        "total_bytes": total_bytes,
        "payload_bits_per_weight": round((8.0 * float(payload_bytes)) / float(n_w), 6),
        "effective_bits_per_weight": round((8.0 * float(total_bytes)) / float(n_w), 6),
    }


def _eval_snr_mse(w_true: "torch.Tensor", w_hat: "torch.Tensor") -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    wt = w_true.detach().to(torch.float64)
    wh = w_hat.detach().to(torch.float64)
    sig_p = float(wt.pow(2).mean().item())
    mse = float((wt - wh).pow(2).mean().item())
    snr_db = 10.0 * math.log10(max(1e-18, sig_p) / max(1e-18, mse))
    cos = float(F.cosine_similarity(wt.reshape(-1), wh.reshape(-1), dim=0).item())
    return {
        "mse": round(mse, 8),
        "snr_db": round(snr_db, 4),
        "cosine": round(cos, 6),
    }


def measure_pure_high_rate_granular_gain(
    *,
    num_states: int = 16,
    rows: int = 16,
    blocks_per_row: int = 32,
    seed: int = 123,
) -> dict[str, Any]:
    """Measure pure infinite-lattice high-rate granular packing gain `G(TCQ)` vs `G(E8)` at equal `det=1`."""
    import torch
    from .e8_lattice_compressor import quantize_e8

    q = E8TrellisQuantizer(num_states=num_states, trellis_mode="e8_re8_ball24")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_hr = torch.randn((int(rows), int(blocks_per_row), 8), generator=gen, dtype=torch.float32) * 10.0
    mse_e8 = float((x_hr - quantize_e8(x_hr, backend="pytorch")).pow(2).mean().item())

    # Exact equal-rate scaling: each coset (scale * R * E8) has det = 16 * scale^8 = 2 -> 2^(B-1) pts cover vol 2^B
    scale_eq = 2.0 ** (-3.0 / 8.0)
    half_r = 0.5 * q.r_mat
    d_list: list[torch.Tensor] = []
    q_list: list[torch.Tensor] = []
    for j in range(16):
        cj = q.coset_leaders[j] * scale_eq
        u = ((x_hr - cj) / scale_eq) @ half_r
        pt = quantize_e8(u, backend="pytorch") @ q.r_mat * scale_eq + cj
        d_list.append((x_hr - pt).pow(2).sum(dim=-1))
        q_list.append(pt)
    d_sub = torch.stack(d_list, dim=-1)
    q_sub = torch.stack(q_list, dim=2)
    _, coset_seq = q._run_viterbi_dp(d_sub, init_state=0)
    q_tcq = q_sub.gather(2, coset_seq.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 8)).squeeze(2)
    mse_tcq = float((x_hr - q_tcq).pow(2).mean().item())
    gain_db = 10.0 * math.log10(mse_e8 / max(1e-18, mse_tcq))
    return {
        "num_states": int(num_states),
        "g_e8_empirical": round(mse_e8, 6),
        "g_tcq_empirical": round(mse_tcq, 6),
        "g_leech24_theory": 0.065771,
        "granular_gain_over_e8_db": round(gain_db, 4),
        "beats_leech24_granular": bool(mse_tcq < 0.065771),
    }


def make_structured_heavy_tailed_llm_weight(
    rows: int = 32,
    cols: int = 256,
    *,
    seed: int = 2026,
) -> "torch.Tensor":
    """Synthesize a structured heavy-tailed LLM weight matrix (power-law spectrum + outlier channels)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    k_full = max(int(rows), int(cols))
    raw = torch.randn((k_full, int(cols)), generator=gen, dtype=torch.float32)
    u_s, _, vh_s = torch.linalg.svd(raw, full_matrices=False)
    n_sv = int(vh_s.shape[0])
    n_head = max(4, min(12, n_sv // 8))
    sing = torch.cat(
        [
            torch.linspace(12.0, 3.0, n_head, dtype=torch.float32),
            torch.linspace(1.2, 0.15, n_sv - n_head, dtype=torch.float32),
        ]
    )
    w_struct = ((u_s * sing) @ vh_s)[: int(rows), : int(cols)]
    # Inject heavy-tailed outlier column modulation realistic for Transformer projections
    chi = torch.randn((int(rows), int(cols), 4), generator=gen, dtype=torch.float32).pow(2).mean(dim=-1)
    heavy_mod = (1.0 / chi.sqrt().clamp_min(0.35)).clamp_max(3.5)
    return (w_struct * (0.7 + 0.3 * heavy_mod)).contiguous()


def benchmark_trellis_e8_vq(
    *,
    rows: int = 32,
    cols: int = 256,
    num_states: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """Falsifiable end-to-end benchmark of Trellis-Coded `E8` VQ vs standalone `E8` at exact rate parity.

    Verifies:
      1. Exact bit-rate parity (`|bpw_tcq - bpw_e8| <= 0.01 b/w`, in fact `0.0000 b/w`).
      2. Strict granular + shaping gain (`>= +1.0 dB` SNR gain and `>= 20%` MSE reduction) on
         BOTH i.i.d. Gaussian and structured heavy-tailed LLM weights.
      3. Ungerboeck coset minimum-distance expansion (`d_min_subset > d_min_full`).
      4. Bit-exact deterministic decode (`max_decode_drift == 0.0`) and `O(1)` sequential vs
         parallel LUT decode parity (`lut_parity_max_err == 0.0`).
      5. Hessian-weighted TCQ reduces exact block-8 Hessian distortion over unweighted TCQ.
      6. Fail-closed negative controls reject invalid states, NaN weights, and corrupted bitstreams.
    """
    import torch

    t0 = time.perf_counter()
    s_cnt = _validate_num_states(num_states)
    q = E8TrellisQuantizer(num_states=s_cnt, trellis_mode="e8_re8_ball24")
    part_4 = build_e8_coset_partition("ungerboeck_4coset")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w_gauss = torch.randn((int(rows), int(cols)), generator=gen, dtype=torch.float32)
    w_llm = make_structured_heavy_tailed_llm_weight(rows=int(rows), cols=int(cols), seed=int(seed))

    def _run_suite(w_mat: "torch.Tensor") -> dict[str, Any]:
        w_e8, e8_meta = standalone_e8_voronoi_3bit(w_mat, use_hadamard=True, seed=int(seed))
        m_e8 = _eval_snr_mse(w_mat, w_e8)

        t_enc0 = time.perf_counter()
        pkg = viterbi_encode_e8_trellis(w_mat, quantizer=q, use_hadamard=True, seed=int(seed))
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_dec0 = time.perf_counter()
        w_tcq_par = decode_e8_trellis(pkg, quantizer=q, sequential_lut=False)
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        w_tcq_par_2 = decode_e8_trellis(pkg, quantizer=q, sequential_lut=False)
        w_tcq_seq = decode_e8_trellis(pkg, quantizer=q, sequential_lut=True)

        max_decode_drift = float((w_tcq_par - w_tcq_par_2).abs().max().item())
        lut_parity_err = float((w_tcq_par - w_tcq_seq).abs().max().item())
        m_tcq = _eval_snr_mse(w_mat, w_tcq_par)

        snr_gain_db = round(m_tcq["snr_db"] - m_e8["snr_db"], 4)
        mse_reduction_pct = round((1.0 - m_tcq["mse"] / max(1e-18, m_e8["mse"])) * 100.0, 3)
        bpw_diff = round(abs(pkg.effective_bits_per_weight - e8_meta["effective_bits_per_weight"]), 6)

        return {
            "standalone_e8": {**m_e8, "bits_per_weight": e8_meta["effective_bits_per_weight"], "total_bytes": e8_meta["total_bytes"]},
            "trellis_e8_tcq": {
                **m_tcq,
                "bits_per_weight": pkg.effective_bits_per_weight,
                "payload_bits_per_weight": pkg.payload_bits_per_weight,
                "total_bytes": pkg.total_bytes,
                "encode_ms": round(enc_ms, 2),
                "decode_ms": round(dec_ms, 2),
            },
            "bits_per_weight_diff": bpw_diff,
            "snr_gain_db": snr_gain_db,
            "mse_reduction_pct": mse_reduction_pct,
            "max_decode_drift": max_decode_drift,
            "lut_parity_max_err": lut_parity_err,
            "passes_rate_parity": bool(bpw_diff <= 0.01),
            "passes_shaping_gain_gate": bool(snr_gain_db >= 1.0 and mse_reduction_pct >= 20.0),
        }

    gauss_res = _run_suite(w_gauss)
    llm_res = _run_suite(w_llm)

    # Hessian-weighted TCQ verification (anisotropic diagonal Hessian with 50x outlier channels)
    h_diag = torch.ones((int(cols),), dtype=torch.float32)
    h_diag[0::8] = 50.0
    h_diag[1::8] = 25.0
    w_sub = w_gauss[: min(16, int(rows)), :]
    pkg_unw = viterbi_encode_e8_trellis(w_sub, quantizer=q, use_hadamard=False, seed=int(seed))
    pkg_h = viterbi_encode_e8_trellis_hessian(w_sub, h_diag, quantizer=q, use_hadamard=False, seed=int(seed))
    w_unw_hat = decode_e8_trellis(pkg_unw, quantizer=q)
    w_h_hat = decode_e8_trellis(pkg_h, quantizer=q)
    h_mse_unw = float(((w_sub - w_unw_hat).pow(2) * h_diag.unsqueeze(0)).mean().item())
    h_mse_hw = float(((w_sub - w_h_hat).pow(2) * h_diag.unsqueeze(0)).mean().item())
    h_gain_db = round(10.0 * math.log10(h_mse_unw / max(1e-18, h_mse_hw)), 4)
    h_cut_pct = round((1.0 - h_mse_hw / max(1e-18, h_mse_unw)) * 100.0, 3)

    # Pure high-rate granular packing gain verification
    granular_res = measure_pure_high_rate_granular_gain(num_states=s_cnt, seed=123)

    # Fail-closed negative controls
    neg_controls: dict[str, bool] = {}
    try:
        E8TrellisQuantizer(num_states=7)
        neg_controls["rejects_invalid_state_count"] = False
    except ValueError:
        neg_controls["rejects_invalid_state_count"] = True

    try:
        w_nan = w_sub.clone()
        w_nan[0, 0] = float("nan")
        viterbi_encode_e8_trellis(w_nan, quantizer=q)
        neg_controls["rejects_nan_weights"] = False
    except ValueError:
        neg_controls["rejects_nan_weights"] = True

    try:
        corrupt = PackedE8TrellisWeight(
            orig_shape=pkg_unw.orig_shape,
            padded_in_features=pkg_unw.padded_in_features,
            fwht_block_size=pkg_unw.fwht_block_size,
            num_states=pkg_unw.num_states,
            trellis_mode=pkg_unw.trellis_mode,
            bits_per_block=pkg_unw.bits_per_block,
            packed_codes=pkg_unw.packed_codes[:, :-1, :].contiguous(),
            row_scales=pkg_unw.row_scales,
            radial_alpha=pkg_unw.radial_alpha,
            radial_power=pkg_unw.radial_power,
            use_hadamard=pkg_unw.use_hadamard,
            hadamard_seed=pkg_unw.hadamard_seed,
            init_state=pkg_unw.init_state,
        )
        decode_e8_trellis(corrupt, quantizer=q)
        neg_controls["rejects_corrupted_bitstream_len"] = False
    except ValueError:
        neg_controls["rejects_corrupted_bitstream_len"] = True

    all_passed = bool(
        gauss_res["passes_rate_parity"]
        and gauss_res["passes_shaping_gain_gate"]
        and llm_res["passes_rate_parity"]
        and llm_res["passes_shaping_gain_gate"]
        and gauss_res["max_decode_drift"] == 0.0
        and llm_res["max_decode_drift"] == 0.0
        and gauss_res["lut_parity_max_err"] == 0.0
        and llm_res["lut_parity_max_err"] == 0.0
        and q.partition_info.d_min_subset_min > q.partition_info.d_min_full
        and part_4.d_min_subset_min > part_4.d_min_superset > part_4.d_min_full
        and h_mse_hw < h_mse_unw
        and all(neg_controls.values())
    )

    return {
        "version": VERSION,
        "shape": [int(rows), int(cols)],
        "num_states": s_cnt,
        "ungerboeck_e8_re8_16": {
            "d_min_full": q.partition_info.d_min_full,
            "d_min_subset_min": q.partition_info.d_min_subset_min,
            "distance_expansion_ratio": q.partition_info.distance_expansion_ratio,
            "distance_expansion_db": q.partition_info.distance_expansion_db,
        },
        "ungerboeck_4coset_shell": {
            "d_min_full": part_4.d_min_full,
            "d_min_superset": part_4.d_min_superset,
            "d_min_subset_min": part_4.d_min_subset_min,
            "distance_expansion_ratio": part_4.distance_expansion_ratio,
            "distance_expansion_db": part_4.distance_expansion_db,
        },
        "gaussian": gauss_res,
        "structured_llm": llm_res,
        "hessian_weighted_tcq": {
            "unweighted_hessian_mse": round(h_mse_unw, 8),
            "hessian_tcq_mse": round(h_mse_hw, 8),
            "hessian_snr_gain_db": h_gain_db,
            "hessian_mse_reduction_pct": h_cut_pct,
        },
        "high_rate_granular": granular_res,
        "negative_controls": neg_controls,
        "all_gates_passed": all_passed,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


__all__ = [
    "E8CosetPartitionInfo",
    "E8TrellisQuantizer",
    "PackedE8TrellisWeight",
    "VALID_NUM_STATES",
    "VALID_TRELLIS_MODES",
    "VERSION",
    "benchmark_trellis_e8_vq",
    "build_e8_coset_partition",
    "decode_e8_trellis",
    "make_structured_heavy_tailed_llm_weight",
    "measure_pure_high_rate_granular_gain",
    "rank_e8_ball36",
    "standalone_e8_voronoi_3bit",
    "unrank_e8_ball36",
    "viterbi_encode_e8_trellis",
    "viterbi_encode_e8_trellis_hessian",
]
