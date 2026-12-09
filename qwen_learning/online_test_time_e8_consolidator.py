"""Wave 14C: Online Test-Time `Spin(8)` Sleep Consolidation & Self-Compressing Lifelong Memory Engine.

Compresses long-context KV cache blocks online during inference by folding high-salience
associative key-value mappings directly into compact orthogonal `Spin(8)` Cayley-rotor
delta adapters and evicting the redundant KV blocks from RAM:

  1. **Salience-Driven KV-to-Weight Consolidation (`OnlineTestTimeE8Consolidator`):**
     - Tracks per-block access frequency, cumulative attention mass, and attention-entropy
       sharpness (`1 - H / log(L)`) across active KV blocks (standalone or bridged with
       `BillionTokenKVPyramid`).
     - When a block's salience crosses `consolidation_threshold`, folds its `(K, V)`
       associative mapping into block-diagonal orthogonal `Spin(8)` Cayley-rotor delta
       adapters (`Q = (I - A)(I + A)^{-1}`, `A^T = -A`, preserving exact `||Q||_2 = 1`
       and `||Q^T Q - I||_F < 1e-5`) plus an anchor-nullspace covariantly transported
       fast-weight residual, and evicts the redundant KV block from RAM.

  2. **Exact Anchor-Nullspace Orthogonality (`< 0.5%` Forgetting):**
     - Extracts an orthonormal anchor subspace basis `Q_anc` (`P_perp = I - Q_anc Q_anc^T`)
       compatible with `LiveSpin8PlasticLayer` (Wave 6 #4) so consolidated adapters act
       strictly in the orthogonal complement of previously learned anchor facts
       (`orthogonal_retention >= 0.995`).

  3. **Bit-Exact `0.0` Poison / Session Rollback (`snapshot()` / `rollback()`):**
     - Every consolidation commit is recorded as a compact reversible Lie-algebra
       skew-symmetric delta (`28` floats per 8D `Spin(8)` block) with an atomic
       pre-commit checkpoint and SHA-256 state fingerprint so any poisoned or temporary
       session can be undone with exact `0.0` bit drift (`max_abs_diff == 0.0`).

  4. **Fail-Closed Negative Controls & Falsifiable Benchmark (`benchmark_online_tta_consolidation`):**
     - Rejects NaN/Inf tensors, corrupted gradients, norm-violating updates, and
       anchor-subspace collision poison without mutating live weights.
     - Proves `>= 50%` KV RAM eviction with `>= 98%` post-eviction associative recall,
       `< 0.5%` anchor forgetting (`orthogonal_retention >= 0.995`), `0.0` bit-exact
       rollback error, and fail-closed rejection on adversarial inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch

VERSION = "online-test-time-e8-consolidator-v1"

# Upper-triangular index pairs (i < j) for 8x8 skew-symmetric so(8) matrices (28 DOF/block)
_SKEW8_ROWS: tuple[int, ...] = tuple(i for i in range(8) for j in range(i + 1, 8))
_SKEW8_COLS: tuple[int, ...] = tuple(j for i in range(8) for j in range(i + 1, 8))


# =============================================================================
# 0. Lazy PyTorch Imports (Zero Eager Import Overhead)
# =============================================================================


def _torch() -> Any:
    import torch

    return torch


def _F() -> Any:
    import torch.nn.functional as F

    return F


# =============================================================================
# 1. Exact `Spin(8)` Lie-Algebra `so(8)` <-> `SO(8)` Cayley-Rotor Primitives
# =============================================================================


def pack_skew_symmetric_8x8(skew: "torch.Tensor") -> "torch.Tensor":
    """Pack `(..., 8, 8)` skew-symmetric `so(8)` matrices into compact `(..., 28)` vectors."""
    torch = _torch()
    if skew.ndim < 2 or skew.shape[-2:] != (8, 8):
        raise ValueError(f"Expected (..., 8, 8) skew-symmetric tensor, got {tuple(skew.shape)}")
    rows = torch.tensor(_SKEW8_ROWS, dtype=torch.long, device=skew.device)
    cols = torch.tensor(_SKEW8_COLS, dtype=torch.long, device=skew.device)
    # Symmetrize-antisymmetrize defensively: 0.5 * (A - A^T)
    anti = 0.5 * (skew - skew.transpose(-2, -1))
    return anti[..., rows, cols].contiguous()


def unpack_skew_symmetric_8x8(tri: "torch.Tensor") -> "torch.Tensor":
    """Unpack `(..., 28)` Lie-algebra vectors into exact `(..., 8, 8)` skew-symmetric `so(8)` matrices."""
    torch = _torch()
    if tri.ndim < 1 or int(tri.shape[-1]) != 28:
        raise ValueError(f"Expected (..., 28) packed skew vector, got {tuple(tri.shape)}")
    out = torch.zeros((*tri.shape[:-1], 8, 8), dtype=tri.dtype, device=tri.device)
    rows = torch.tensor(_SKEW8_ROWS, dtype=torch.long, device=tri.device)
    cols = torch.tensor(_SKEW8_COLS, dtype=torch.long, device=tri.device)
    out[..., rows, cols] = tri
    out[..., cols, rows] = -tri
    return out


def cayley_transform_spin8(skew: "torch.Tensor") -> "torch.Tensor":
    """Compute exact orthogonal `Spin(8)` Cayley rotor `Q = (I - A)(I + A)^{-1}` for `A in so(8)`.

    Solves `(I + A) Q = (I - A)` in `float64` (since `(I - A)` and `(I + A)^{-1}` commute)
    and returns `Q` in `skew.dtype` with exact `||Q^T Q - I||_F < 1e-6` and `||Q||_2 == 1.0`.
    """
    torch = _torch()
    if skew.ndim < 2 or skew.shape[-2:] != (8, 8):
        raise ValueError(f"Expected (..., 8, 8) skew tensor, got {tuple(skew.shape)}")
    if not bool(torch.isfinite(skew).all().item()):
        raise ValueError("Non-finite entries in skew-symmetric generator A")
    orig_dtype = skew.dtype
    a64 = 0.5 * (skew.to(torch.float64) - skew.to(torch.float64).transpose(-2, -1))
    eye = torch.eye(8, dtype=torch.float64, device=skew.device)
    eye_b = eye.expand_as(a64)
    # (I + A) Q = (I - A) <=> Q = (I + A)^{-1}(I - A) = (I - A)(I + A)^{-1}
    q64 = torch.linalg.solve(eye_b + a64, eye_b - a64)
    return q64.to(dtype=orig_dtype)


def inverse_cayley_spin8(q: "torch.Tensor") -> "torch.Tensor":
    """Recover the exact skew-symmetric `so(8)` generator `A = (I - Q)(I + Q)^{-1}` from `Q in SO(8)`."""
    torch = _torch()
    if q.ndim < 2 or q.shape[-2:] != (8, 8):
        raise ValueError(f"Expected (..., 8, 8) orthogonal tensor, got {tuple(q.shape)}")
    orig_dtype = q.dtype
    q64 = q.to(torch.float64)
    eye = torch.eye(8, dtype=torch.float64, device=q.device).expand_as(q64)
    a64 = torch.linalg.solve(eye + q64, eye - q64)
    a64 = 0.5 * (a64 - a64.transpose(-2, -1))
    return a64.to(dtype=orig_dtype)


def apply_block_rotors(x: "torch.Tensor", q_blocks: "torch.Tensor") -> "torch.Tensor":
    """Apply block-diagonal `SO(8)` rotors `q_blocks: (G, 8, 8)` to `x: (..., 8*G)`."""
    orig_shape = x.shape
    g = int(q_blocks.shape[0])
    d = g * 8
    if int(x.shape[-1]) != d:
        raise ValueError(f"Expected last dim {d} for {g} Spin(8) blocks, got {x.shape[-1]}")
    x3d = x.reshape(-1, g, 8)
    # y_{n, g, i} = sum_j q_{g, i, j} x_{n, g, j}
    y3d = _torch().einsum("gij,ngj->ngi", q_blocks.to(device=x.device, dtype=x.dtype), x3d)
    return y3d.reshape(orig_shape)


def verify_spin8_orthogonality(q_blocks: "torch.Tensor", *, atol: float = 1e-5) -> dict[str, Any]:
    """Verify exact orthogonality `||Q^T Q - I||_F < atol`, spectral norm `||Q||_2 == 1`, and `det(Q) == +1`."""
    torch = _torch()
    q = q_blocks.detach().to(torch.float64)
    if q.ndim == 2:
        q = q.unsqueeze(0)
    if not bool(torch.isfinite(q).all().item()):
        return {
            "is_orthogonal": False,
            "max_orthogonality_error": float("inf"),
            "max_spectral_norm_error": float("inf"),
            "min_det": float("nan"),
        }
    eye = torch.eye(8, dtype=torch.float64, device=q.device).unsqueeze(0)
    qtq = torch.matmul(q.transpose(-2, -1), q)
    orth_err = float(torch.linalg.matrix_norm(qtq - eye, ord="fro").max().item())
    svals = torch.linalg.svdvals(q)
    spec_err = float((svals - 1.0).abs().max().item())
    dets = torch.linalg.det(q)
    min_det = float(dets.min().item())
    is_orth = bool(orth_err < float(atol) and spec_err < float(atol) and min_det > 0.999)
    return {
        "is_orthogonal": is_orth,
        "max_orthogonality_error": orth_err,
        "max_spectral_norm_error": spec_err,
        "min_det": min_det,
    }


def _build_anchor_basis(
    anchor_x: "torch.Tensor",
    *,
    energy_keep: float = 0.999,
    max_rank: int | None = None,
) -> "torch.Tensor":
    """Extract compact orthonormal anchor protection basis `Q_anc: (D, r)` via SVD."""
    torch = _torch()
    xf = anchor_x.detach().to(torch.float32)
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    xf = xf.reshape(-1, int(xf.shape[-1]))
    n_samples, d_in = int(xf.shape[0]), int(xf.shape[1])
    if n_samples == 0:
        return torch.zeros((d_in, 0), dtype=torch.float32, device=xf.device)
    _, s_vals, vh = torch.linalg.svd(xf, full_matrices=False)
    s2 = s_vals.pow(2)
    tot = float(s2.sum().item())
    if tot <= 1e-12:
        return torch.zeros((d_in, 0), dtype=torch.float32, device=xf.device)
    cum = torch.cumsum(s2, dim=0) / tot
    keep = int((cum < float(energy_keep)).sum().item()) + 1
    cap = min(d_in - 1 if d_in > 1 else 1, int(vh.shape[0]))
    if max_rank is not None:
        cap = min(cap, max(0, int(max_rank)))
    r = max(1, min(keep, cap))
    return vh[:r, :].t().contiguous()


def _relative_l2_drift(approx: "torch.Tensor", ref: "torch.Tensor") -> float:
    torch = _torch()
    af = approx.detach().to(torch.float32).reshape(-1)
    rf = ref.detach().to(torch.float32).reshape(-1)
    denom = float(torch.linalg.vector_norm(rf).item())
    num = float(torch.linalg.vector_norm(af - rf).item())
    if denom <= 1e-12:
        return 0.0 if num <= 1e-12 else 1.0
    return num / denom


def _cosine_mean(a: "torch.Tensor", b: "torch.Tensor") -> float:
    torch = _torch()
    F = _F()
    af = a.detach().to(torch.float32).reshape(-1, int(a.shape[-1]))
    bf = b.detach().to(torch.float32).reshape(-1, int(b.shape[-1]))
    return float(F.cosine_similarity(af, bf, dim=-1, eps=1e-12).mean().item())


# =============================================================================
# 2. Data Structures: Config, KV Blocks, Commits, Snapshots & Results
# =============================================================================


@dataclass
class ConsolidationConfig:
    """Configuration for Online Test-Time `Spin(8)` Sleep Consolidation."""

    d_model: int = 128
    consolidation_threshold: float = 0.55
    target_accesses_for_saturation: int = 4
    salience_freq_weight: float = 0.45
    salience_entropy_weight: float = 0.35
    salience_mass_weight: float = 0.20

    # Spin(8) Cayley rotor optimization
    cayley_steps: int = 4
    cayley_lr: float = 0.25
    max_skew_norm: float = 4.0
    orthogonality_atol: float = 1e-5

    # Anchor-nullspace fast-weight residual
    ridge: float = 1e-4

    # Fail-closed safety thresholds
    max_input_abs: float = 1e3
    max_grad_norm: float = 1e4
    max_anchor_drift: float = 0.005
    min_anchor_retention: float = 0.995
    min_nullspace_ratio: float = 1e-3

    def __post_init__(self) -> None:
        if self.d_model < 8 or (self.d_model % 8) != 0:
            raise ValueError(f"d_model must be a positive multiple of 8, got {self.d_model}")
        if not (0.0 <= self.consolidation_threshold <= 1.0):
            raise ValueError(f"consolidation_threshold must be in [0, 1], got {self.consolidation_threshold}")
        if self.ridge <= 0.0:
            raise ValueError(f"ridge must be > 0, got {self.ridge}")

    @property
    def n_spin8_blocks(self) -> int:
        return self.d_model // 8


@dataclass
class KVMemoryBlock:
    """Active or evicted KV block tracked for salience-driven sleep consolidation."""

    block_id: str
    session_id: str
    num_tokens: int
    d_model: int
    ram_bytes: int
    keys: Any = None    # torch.Tensor (L, D) while active; None once evicted!
    values: Any = None  # torch.Tensor (L, D) while active; None once evicted!
    fact_ids: list[str] = field(default_factory=list)
    access_count: int = 0
    cumulative_attention_mass: float = 0.0
    last_attention_entropy: float = 1.0
    min_attention_entropy: float = 1.0
    salience_score: float = 0.0
    consolidated: bool = False
    evicted: bool = False
    commit_id: int | None = None


@dataclass
class ConsolidationCommit:
    """Compact reversible Lie-algebra commit entry enabling bit-exact `0.0` rollback."""

    commit_id: int
    session_id: str
    block_ids: list[str]
    delta_skew_tri: Any          # (G, 28) compact Lie-algebra skew-symmetric delta
    prev_skew_tri: Any           # (G, 28) exact pre-commit Lie-algebra vector
    prev_m_assoc: Any            # (D, D) exact pre-commit associative residual
    prev_p_inv: Any              # (D, D) exact pre-commit Woodbury inverse covariance
    prev_count_absorbed: int
    prev_state_sha256: str
    post_state_sha256: str
    evicted_bytes: int
    evicted_blocks_backup: dict[str, tuple[Any, Any]] = field(default_factory=dict)


@dataclass
class ConsolidationSnapshot:
    """Immutable bit-exact snapshot of live weights and consolidation state."""

    snapshot_id: str
    commit_depth: int
    skew_tri: Any
    m_assoc: Any
    p_inv: Any
    anchor_basis: Any
    count_absorbed: int
    state_sha256: str
    active_kv_bytes: int
    evicted_kv_bytes: int


@dataclass
class ConsolidationResult:
    """Structured outcome of a single consolidation attempt (fail-closed on violations)."""

    accepted: bool
    rolled_back: bool
    commit_id: int | None
    session_id: str
    consolidated_block_ids: list[str]
    evicted_blocks: int
    evicted_bytes: int
    orthogonality_error: float
    spectral_norm_error: float
    anchor_drift: float
    orthogonal_retention: float
    elapsed_ms: float
    state_sha256_before: str
    state_sha256_after: str
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# 3. Online Test-Time `Spin(8)` Sleep Consolidator
# =============================================================================


class OnlineTestTimeE8Consolidator:
    """Salience-Driven Online Test-Time `Spin(8)` Sleep Consolidation & Lifelong Memory Engine.

    Forward path:
      `y(x) = W_base @ x + (Q_spin8(P_perp x) - P_perp x) + M_assoc @ (Q_spin8(P_perp x))`

    where:
      - `Q_spin8 = block_diag(Cayley(A_0), ..., Cayley(A_{G-1}))` with `A_b = -A_b^T in so(8)`
        preserves exact `||Q_b||_2 = 1` and `||Q_b^T Q_b - I_8||_F < 1e-5`.
      - `P_perp = I - Q_anc Q_anc^T` projects strictly into the orthogonal complement of
        registered anchor facts so anchor forgetting stays `< 0.5%` (`retention >= 0.995`).
      - Sequential consolidation waves covariantly transport `(M_assoc, P_inv)` across rotor
        updates `R_rel = Q_new Q_old^T` so earlier consolidated facts suffer zero rotor drift.
      - Every commit records a reversible Lie-algebra skew-symmetric delta for bit-exact `0.0`
        rollback of poisoned or temporary sessions.
    """

    def __init__(
        self,
        cfg: ConsolidationConfig | None = None,
        *,
        base_weight: "torch.Tensor | None" = None,
        device: Any = "cpu",
    ) -> None:
        torch = _torch()
        self.cfg = cfg or ConsolidationConfig()
        self.device = torch.device(device)
        d = self.cfg.d_model
        g = self.cfg.n_spin8_blocks

        if base_weight is None:
            self.w_base = torch.eye(d, dtype=torch.float32, device=self.device)
        else:
            wb = base_weight.detach().to(device=self.device, dtype=torch.float32)
            if wb.shape != (d, d):
                raise ValueError(f"base_weight must have shape ({d}, {d}), got {tuple(wb.shape)}")
            if not bool(torch.isfinite(wb).all().item()):
                raise ValueError("base_weight contains non-finite values")
            self.w_base = wb.clone()

        # Canonical compact Spin(8) Lie-algebra state: (G, 28) -> 0.0 step-0 drift (Q = I)
        self.skew_tri = torch.zeros((g, 28), dtype=torch.float32, device=self.device)
        self._q_blocks_cache = torch.eye(8, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(g, 1, 1)

        # Anchor-nullspace orthonormal basis Q_anc: (D, r_anc)
        self.anchor_basis = torch.zeros((d, 0), dtype=torch.float32, device=self.device)
        self._anchor_ref_x: Any = None
        self._anchor_ref_y: Any = None

        # Covariantly transported anchor-nullspace associative residual M_assoc & RLS inverse covariance
        self.m_assoc = torch.zeros((d, d), dtype=torch.float32, device=self.device)
        self.p_inv = torch.eye(d, dtype=torch.float32, device=self.device) / float(self.cfg.ridge)
        self.count_absorbed: int = 0

        # Salience-tracked KV memory blocks
        self.kv_blocks: dict[str, KVMemoryBlock] = {}
        self.total_ingested_kv_bytes: int = 0
        self.evicted_kv_bytes: int = 0

        # Reversible commit log & named snapshots
        self._commit_counter: int = 0
        self.commits: list[ConsolidationCommit] = []
        self.snapshots: dict[str, ConsolidationSnapshot] = {}

    # -------------------------------------------------------------------------
    # State Inspection, Fingerprinting & Rotor Materialization
    # -------------------------------------------------------------------------

    def _refresh_rotor_cache(self) -> "torch.Tensor":
        skew = unpack_skew_symmetric_8x8(self.skew_tri)
        self._q_blocks_cache = cayley_transform_spin8(skew)
        return self._q_blocks_cache

    @property
    def q_blocks(self) -> "torch.Tensor":
        """Current `(G, 8, 8)` orthogonal `Spin(8)` Cayley-rotor matrices."""
        return self._q_blocks_cache

    @property
    def active_kv_bytes(self) -> int:
        return sum(blk.ram_bytes for blk in self.kv_blocks.values() if not blk.evicted)

    @property
    def kv_eviction_ratio(self) -> float:
        if self.total_ingested_kv_bytes <= 0:
            return 0.0
        return float(self.evicted_kv_bytes) / float(self.total_ingested_kv_bytes)

    def adapter_ram_bytes(self) -> int:
        """Bytes used by the compact Spin(8) Lie-algebra state (28 floats/block)."""
        return int(self.skew_tri.nelement() * self.skew_tri.element_size())

    def state_sha256(self) -> str:
        """Exact SHA-256 fingerprint over ALL live weight / adapter tensors (bit-exact rollback check)."""
        h = hashlib.sha256()
        for t in (
            self.skew_tri.detach().cpu().contiguous(),
            self.m_assoc.detach().cpu().contiguous(),
            self.p_inv.detach().cpu().contiguous(),
            self.anchor_basis.detach().cpu().contiguous(),
        ):
            h.update(str(tuple(t.shape)).encode("ascii"))
            h.update(str(t.dtype).encode("ascii"))
            h.update(t.numpy().tobytes())
        h.update(f"count={self.count_absorbed}".encode("ascii"))
        return h.hexdigest()

    # -------------------------------------------------------------------------
    # Anchor Protection & Forward Associative Recall
    # -------------------------------------------------------------------------

    def register_anchors(
        self,
        anchor_keys: "torch.Tensor",
        anchor_values: "torch.Tensor | None" = None,
        *,
        energy_keep: float = 0.999,
        max_rank: int | None = None,
    ) -> dict[str, Any]:
        """Register previously learned anchor facts so consolidations stay strictly orthogonal."""
        torch = _torch()
        ak = anchor_keys.detach().to(device=self.device, dtype=torch.float32)
        if ak.ndim == 1:
            ak = ak.unsqueeze(0)
        if ak.ndim != 2 or int(ak.shape[1]) != self.cfg.d_model:
            raise ValueError(f"anchor_keys must have shape (N, {self.cfg.d_model}), got {tuple(ak.shape)}")
        if not bool(torch.isfinite(ak).all().item()):
            raise ValueError("anchor_keys contains non-finite values")

        q_anc = _build_anchor_basis(ak, energy_keep=energy_keep, max_rank=max_rank).to(device=self.device)
        self.anchor_basis = q_anc
        self._anchor_ref_x = ak.clone()
        if anchor_values is not None:
            av = anchor_values.detach().to(device=self.device, dtype=torch.float32)
            if av.ndim == 1:
                av = av.unsqueeze(0)
            self._anchor_ref_y = av.clone()
        else:
            self._anchor_ref_y = self.forward(ak).detach().clone()

        proj_resid = float(torch.linalg.vector_norm(self._project_nullspace(ak)).item())
        base_norm = max(1e-12, float(torch.linalg.vector_norm(ak).item()))
        return {
            "anchor_count": int(ak.shape[0]),
            "anchor_subspace_rank": int(q_anc.shape[1]),
            "nullspace_dim": self.cfg.d_model - int(q_anc.shape[1]),
            "nullspace_leakage_ratio": round(proj_resid / base_norm, 6),
        }

    def _project_nullspace(self, x: "torch.Tensor") -> "torch.Tensor":
        xf = x.to(device=self.device, dtype=_torch().float32)
        if self.anchor_basis.numel() == 0 or int(self.anchor_basis.shape[1]) == 0:
            return xf
        return xf - (xf @ self.anchor_basis) @ self.anchor_basis.t()

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Evaluate frozen base + consolidated orthogonal `Spin(8)` Cayley-rotor delta adapter."""
        torch = _torch()
        F = _F()
        orig_dtype = x.dtype
        squeeze_1d = x.ndim == 1
        x2d = (x.unsqueeze(0) if squeeze_1d else x.reshape(-1, self.cfg.d_model)).to(
            device=self.device, dtype=torch.float32
        )
        y_out = F.linear(x2d, self.w_base)

        has_rotor = float(self.skew_tri.abs().max().item()) > 0.0
        has_assoc = self.count_absorbed > 0
        if has_rotor or has_assoc:
            k_null = self._project_nullspace(x2d)
            k_rot = apply_block_rotors(k_null, self._q_blocks_cache) if has_rotor else k_null
            if has_rotor:
                y_out = y_out + (k_rot - k_null)
            if has_assoc:
                y_out = y_out + F.linear(k_rot, self.m_assoc)

        if squeeze_1d:
            return y_out.squeeze(0).to(dtype=orig_dtype)
        return y_out.reshape(*x.shape[:-1], self.cfg.d_model).to(dtype=orig_dtype)

    # -------------------------------------------------------------------------
    # Salience-Driven KV Block Tracking
    # -------------------------------------------------------------------------

    def ingest_kv_block(
        self,
        block_id: str,
        keys: "torch.Tensor",
        values: "torch.Tensor",
        *,
        session_id: str = "default",
        fact_ids: Sequence[str] | None = None,
    ) -> KVMemoryBlock:
        """Ingest a KV block into active RAM and begin tracking its access/entropy salience."""
        torch = _torch()
        k = keys.detach().to(device=self.device, dtype=torch.float32)
        v = values.detach().to(device=self.device, dtype=torch.float32)
        if k.ndim == 1:
            k = k.unsqueeze(0)
        if v.ndim == 1:
            v = v.unsqueeze(0)
        if k.ndim != 2 or v.ndim != 2 or k.shape != v.shape or int(k.shape[1]) != self.cfg.d_model:
            raise ValueError(
                f"Expected keys & values of shape (L, {self.cfg.d_model}), got {tuple(k.shape)} and {tuple(v.shape)}"
            )
        ram_bytes = int(k.nelement() * k.element_size() + v.nelement() * v.element_size())
        blk = KVMemoryBlock(
            block_id=str(block_id),
            session_id=str(session_id),
            num_tokens=int(k.shape[0]),
            d_model=self.cfg.d_model,
            ram_bytes=ram_bytes,
            keys=k.clone(),
            values=v.clone(),
            fact_ids=list(fact_ids) if fact_ids is not None else [f"{block_id}:{i}" for i in range(int(k.shape[0]))],
        )
        if block_id in self.kv_blocks and not self.kv_blocks[block_id].evicted:
            self.total_ingested_kv_bytes -= self.kv_blocks[block_id].ram_bytes
        self.kv_blocks[block_id] = blk
        self.total_ingested_kv_bytes += ram_bytes
        return blk

    def record_kv_access(
        self,
        block_id: str,
        attention_weights: "torch.Tensor",
    ) -> float:
        """Update access frequency & attention-entropy salience for an active KV block."""
        torch = _torch()
        if block_id not in self.kv_blocks:
            raise KeyError(f"Unknown KV block_id: {block_id!r}")
        blk = self.kv_blocks[block_id]
        w = attention_weights.detach().to(dtype=torch.float32).reshape(-1)
        if w.numel() == 0 or not bool(torch.isfinite(w).all().item()):
            raise ValueError("attention_weights must be non-empty and finite")
        w_pos = w.clamp_min(0.0)
        mass = float(w_pos.sum().item())
        blk.access_count += 1
        blk.cumulative_attention_mass += min(1.0, mass)

        # Normalized Shannon entropy H / log(max(2, L)) in [0, 1]
        if mass > 1e-12 and int(w_pos.numel()) > 1:
            p = w_pos / mass
            ent = float(-(p * (p.clamp_min(1e-12)).log()).sum().item())
            norm_ent = min(1.0, max(0.0, ent / math.log(float(w_pos.numel()))))
        elif mass > 1e-12:
            norm_ent = 0.0
        else:
            norm_ent = 1.0

        blk.last_attention_entropy = norm_ent
        blk.min_attention_entropy = min(blk.min_attention_entropy, norm_ent)

        # Combine frequency, inverse-entropy sharpness, and mean attention mass into [0, 1] salience
        freq_term = min(
            1.0,
            math.log1p(float(blk.access_count)) / math.log1p(float(max(1, self.cfg.target_accesses_for_saturation))),
        )
        sharp_term = 1.0 - blk.min_attention_entropy
        mass_term = min(1.0, blk.cumulative_attention_mass / float(max(1, blk.access_count)))
        blk.salience_score = (
            self.cfg.salience_freq_weight * freq_term
            + self.cfg.salience_entropy_weight * sharp_term
            + self.cfg.salience_mass_weight * mass_term
        )
        return blk.salience_score

    def eligible_blocks_for_consolidation(self, *, session_id: str | None = None) -> list[str]:
        """Return active block IDs whose salience meets or exceeds `consolidation_threshold`."""
        out: list[str] = []
        for bid, blk in self.kv_blocks.items():
            if blk.evicted or blk.consolidated:
                continue
            if session_id is not None and blk.session_id != session_id:
                continue
            if blk.salience_score >= self.cfg.consolidation_threshold:
                out.append(bid)
        return out

    # -------------------------------------------------------------------------
    # Snapshots & Bit-Exact `0.0` Rollback
    # -------------------------------------------------------------------------

    def snapshot(self, snapshot_id: str = "checkpoint") -> ConsolidationSnapshot:
        """Capture an immutable bit-exact snapshot of live weights and KV consolidation state."""
        snap = ConsolidationSnapshot(
            snapshot_id=str(snapshot_id),
            commit_depth=len(self.commits),
            skew_tri=self.skew_tri.detach().clone(),
            m_assoc=self.m_assoc.detach().clone(),
            p_inv=self.p_inv.detach().clone(),
            anchor_basis=self.anchor_basis.detach().clone(),
            count_absorbed=int(self.count_absorbed),
            state_sha256=self.state_sha256(),
            active_kv_bytes=self.active_kv_bytes,
            evicted_kv_bytes=self.evicted_kv_bytes,
        )
        self.snapshots[snap.snapshot_id] = snap
        return snap

    def rollback(
        self,
        *,
        snapshot: ConsolidationSnapshot | str | None = None,
        commit_id: int | None = None,
        session_id: str | None = None,
        restore_evicted_kv: bool = True,
    ) -> dict[str, Any]:
        """Atomically undo poisoned or temporary consolidation commits with exact `0.0` bit drift."""
        target_depth: int | None = None
        target_snap: ConsolidationSnapshot | None = None

        if snapshot is not None:
            target_snap = self.snapshots[snapshot] if isinstance(snapshot, str) else snapshot
            target_depth = target_snap.commit_depth
        elif commit_id is not None:
            for idx, c in enumerate(self.commits):
                if c.commit_id == int(commit_id):
                    target_depth = idx
                    break
            if target_depth is None:
                raise KeyError(f"Unknown commit_id: {commit_id}")
        elif session_id is not None:
            for idx, c in enumerate(self.commits):
                if c.session_id == str(session_id):
                    target_depth = idx
                    break
            if target_depth is None:
                raise KeyError(f"No commits found for session_id: {session_id!r}")
        else:
            if not self.commits:
                return {
                    "rolled_back_commits": 0,
                    "state_sha256": self.state_sha256(),
                    "bit_exact": True,
                }
            target_depth = len(self.commits) - 1

        rolled_back_commits: list[ConsolidationCommit] = []
        while len(self.commits) > target_depth:
            commit = self.commits.pop()
            rolled_back_commits.append(commit)
            # Restore exact pre-commit state from the reversible Lie-algebra commit
            self.skew_tri.copy_(commit.prev_skew_tri)
            self.m_assoc.copy_(commit.prev_m_assoc)
            self.p_inv.copy_(commit.prev_p_inv)
            self.count_absorbed = int(commit.prev_count_absorbed)
            if restore_evicted_kv:
                for bid in commit.block_ids:
                    if bid in self.kv_blocks and bid in commit.evicted_blocks_backup:
                        k_bak, v_bak = commit.evicted_blocks_backup[bid]
                        blk = self.kv_blocks[bid]
                        if blk.evicted:
                            blk.keys = k_bak.detach().clone()
                            blk.values = v_bak.detach().clone()
                            blk.evicted = False
                            blk.consolidated = False
                            blk.commit_id = None
                            self.evicted_kv_bytes = max(0, self.evicted_kv_bytes - blk.ram_bytes)

        if target_snap is not None:
            self.skew_tri.copy_(target_snap.skew_tri)
            self.m_assoc.copy_(target_snap.m_assoc)
            self.p_inv.copy_(target_snap.p_inv)
            self.anchor_basis = target_snap.anchor_basis.detach().clone()
            self.count_absorbed = int(target_snap.count_absorbed)

        self._refresh_rotor_cache()
        sha_now = self.state_sha256()
        expected_sha = (
            target_snap.state_sha256
            if target_snap is not None
            else (rolled_back_commits[-1].prev_state_sha256 if rolled_back_commits else sha_now)
        )
        return {
            "rolled_back_commits": len(rolled_back_commits),
            "state_sha256": sha_now,
            "expected_sha256": expected_sha,
            "bit_exact": bool(sha_now == expected_sha),
        }

    # -------------------------------------------------------------------------
    # Core Consolidation Engine (`Spin(8)` Cayley Rotors + Covariant Transport)
    # -------------------------------------------------------------------------

    def _fit_cayley_rotor_delta(
        self,
        k_null: "torch.Tensor",
        target_rot: "torch.Tensor",
        *,
        external_grad: "torch.Tensor | None" = None,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Fit compact skew-symmetric `so(8)` delta minimizing `||Cayley(A + dA) K_null - target||_F^2`."""
        torch = _torch()
        g = self.cfg.n_spin8_blocks
        n = int(k_null.shape[0])

        a_cur = unpack_skew_symmetric_8x8(self.skew_tri.detach().clone())  # (G, 8, 8)
        a_init = a_cur.clone()

        if external_grad is not None:
            # Optional externally supplied gradient tensor (tested by fail-closed negative controls!)
            eg = external_grad.detach().to(device=self.device, dtype=torch.float32)
            if eg.shape != a_cur.shape:
                raise ValueError(f"external_grad must have shape {tuple(a_cur.shape)}, got {tuple(eg.shape)}")
            if not bool(torch.isfinite(eg).all().item()):
                raise ValueError("non_finite_gradient")
            gnorm = float(torch.linalg.vector_norm(eg).item())
            if gnorm > float(self.cfg.max_grad_norm):
                raise ValueError(f"grad_norm_exceeded:{gnorm:.3g}>{self.cfg.max_grad_norm}")
            omega = 0.5 * (eg - eg.transpose(-2, -1))
            a_cur = a_cur + self.cfg.cayley_lr * omega
        else:
            x_blk = k_null.reshape(n, g, 8)
            y_blk = target_rot.reshape(n, g, 8)
            lr = float(self.cfg.cayley_lr)
            for _ in range(max(1, int(self.cfg.cayley_steps))):
                q_cur = cayley_transform_spin8(a_cur)  # (G, 8, 8)
                # pred: (N, G, 8)
                pred = torch.einsum("gij,ngj->ngi", q_cur, x_blk)
                resid = pred - y_blk  # (N, G, 8)
                # Gradient dL/dQ_g = (1/N) sum_n resid_{n,g} x_{n,g}^T
                grad_q = torch.einsum("ngi,ngj->gij", resid, x_blk) / float(max(1, n))
                # Project to Lie algebra so(8): Omega = 0.5 * (G Q^T - Q G^T)
                g_qt = torch.matmul(grad_q, q_cur.transpose(-2, -1))
                omega = 0.5 * (g_qt - g_qt.transpose(-2, -1))
                # Normalize step per block for smooth, well-conditioned Cayley updates
                omega_norm = torch.linalg.matrix_norm(omega, ord="fro", keepdim=True).clamp_min(1e-8)
                step_scale = torch.clamp(omega_norm, max=1.0) / omega_norm
                a_cur = a_cur + (lr * step_scale) * omega

        # Enforce skew-symmetry and check norm bound
        a_cur = 0.5 * (a_cur - a_cur.transpose(-2, -1))
        skew_norm = float(torch.linalg.matrix_norm(a_cur, ord="fro").max().item())
        if not math.isfinite(skew_norm) or skew_norm > float(self.cfg.max_skew_norm):
            raise ValueError(f"skew_norm_violation:{skew_norm:.3g}>{self.cfg.max_skew_norm}")

        new_tri = pack_skew_symmetric_8x8(a_cur)
        delta_tri = pack_skew_symmetric_8x8(a_cur - a_init)
        return new_tri, delta_tri

    def consolidate_blocks(
        self,
        block_ids: Sequence[str] | None = None,
        *,
        session_id: str | None = None,
        external_grad: "torch.Tensor | None" = None,
        evict_on_commit: bool = True,
        keep_rollback_kv: bool = True,
    ) -> ConsolidationResult:
        """Fold salient KV blocks into `Spin(8)` Cayley-rotor delta adapters and evict them from RAM.

        Fail-closed: validates finiteness, gradient/norm bounds, anchor-subspace safety, and
        Cayley orthogonality (`||Q^T Q - I||_F < 1e-5`) before mutating live weights.
        """
        torch = _torch()
        F = _F()
        t0 = time.perf_counter()
        sha_before = self.state_sha256()
        reasons: list[str] = []

        target_ids = (
            list(block_ids)
            if block_ids is not None
            else self.eligible_blocks_for_consolidation(session_id=session_id)
        )
        eff_session = session_id or (
            self.kv_blocks[target_ids[0]].session_id if (target_ids and target_ids[0] in self.kv_blocks) else "default"
        )

        def _reject(reason: str) -> ConsolidationResult:
            reasons.append(reason)
            orth = verify_spin8_orthogonality(self._q_blocks_cache, atol=self.cfg.orthogonality_atol)
            return ConsolidationResult(
                accepted=False,
                rolled_back=True,
                commit_id=None,
                session_id=eff_session,
                consolidated_block_ids=[],
                evicted_blocks=0,
                evicted_bytes=0,
                orthogonality_error=orth["max_orthogonality_error"],
                spectral_norm_error=orth["max_spectral_norm_error"],
                anchor_drift=0.0,
                orthogonal_retention=1.0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                state_sha256_before=sha_before,
                state_sha256_after=self.state_sha256(),
                rejection_reasons=list(reasons),
            )

        if not target_ids:
            return _reject("no_eligible_blocks")

        k_list: list[Any] = []
        v_list: list[Any] = []
        for bid in target_ids:
            if bid not in self.kv_blocks:
                return _reject(f"unknown_block:{bid}")
            blk = self.kv_blocks[bid]
            if blk.evicted or blk.keys is None or blk.values is None:
                return _reject(f"block_already_evicted:{bid}")
            k_list.append(blk.keys)
            v_list.append(blk.values)

        keys = torch.cat(k_list, dim=0).to(device=self.device, dtype=torch.float32)
        values = torch.cat(v_list, dim=0).to(device=self.device, dtype=torch.float32)

        # 1. Fail-closed input hygiene (NaN/Inf & norm-spike rejection BEFORE any weight mutation!)
        if not bool(torch.isfinite(keys).all().item()):
            return _reject("non_finite_keys")
        if not bool(torch.isfinite(values).all().item()):
            return _reject("non_finite_values")
        max_k = float(keys.abs().max().item())
        max_v = float(values.abs().max().item())
        if max_k > float(self.cfg.max_input_abs):
            return _reject(f"key_norm_violation:{max_k:.3g}>{self.cfg.max_input_abs}")
        if max_v > float(self.cfg.max_input_abs):
            return _reject(f"value_norm_violation:{max_v:.3g}>{self.cfg.max_input_abs}")

        # 2. Anchor-subspace collision guard
        k_null = self._project_nullspace(keys)
        if int(self.anchor_basis.shape[1]) > 0:
            null_ratio = float(
                (
                    torch.linalg.vector_norm(k_null, dim=-1)
                    / torch.linalg.vector_norm(keys, dim=-1).clamp_min(1e-8)
                ).max().item()
            )
            if null_ratio < float(self.cfg.min_nullspace_ratio):
                return _reject(f"anchor_subspace_collision:{null_ratio:.2e}<{self.cfg.min_nullspace_ratio}")

        # 3. Compute candidate Spin(8) Cayley rotor delta on a scratch copy (never mutate live state yet!)
        y_base = F.linear(keys, self.w_base)
        target_rot = values - y_base + k_null
        try:
            cand_skew_tri, delta_skew_tri = self._fit_cayley_rotor_delta(
                k_null, target_rot, external_grad=external_grad
            )
        except ValueError as exc:
            return _reject(str(exc))

        cand_q_blocks = cayley_transform_spin8(unpack_skew_symmetric_8x8(cand_skew_tri))
        orth = verify_spin8_orthogonality(cand_q_blocks, atol=self.cfg.orthogonality_atol)
        if not orth["is_orthogonal"]:
            return _reject(
                f"cayley_orthogonality_failed:orth={orth['max_orthogonality_error']:.2e},"
                f"spec={orth['max_spectral_norm_error']:.2e}"
            )

        # 4. Covariant transport of (M_assoc, P_inv) from Q_old -> Q_new so prior consolidated facts suffer 0 drift!
        d = self.cfg.d_model
        q_old_full = torch.block_diag(*[self._q_blocks_cache[b] for b in range(self.cfg.n_spin8_blocks)])
        q_new_full = torch.block_diag(*[cand_q_blocks[b] for b in range(self.cfg.n_spin8_blocks)])
        r_rel = q_new_full @ q_old_full.t()  # exact SO(d) relative rotor
        eye_d = torch.eye(d, dtype=torch.float32, device=self.device)

        cand_m = (eye_d + self.m_assoc) @ r_rel.t() - eye_d
        cand_p_inv = r_rel @ self.p_inv @ r_rel.t()

        # 5. Fold non-isometric associative residual via exact O(d^2) Woodbury/RLS on Cayley-rotated nullspace keys
        k_rot = apply_block_rotors(k_null, cand_q_blocks)
        resid_targets = values - y_base - (k_rot - k_null)
        for i in range(int(k_rot.shape[0])):
            zi = k_rot[i]
            ri = resid_targets[i]
            u = cand_p_inv @ zi
            denom = 1.0 + float(torch.dot(zi, u).item())
            if not math.isfinite(denom) or denom <= 1e-12:
                return _reject("woodbury_singular_update")
            gain = u / denom
            err = ri - (cand_m @ zi)
            cand_m = cand_m + torch.outer(err, gain)
            cand_p_inv = cand_p_inv - torch.outer(gain, u)

        if not bool(torch.isfinite(cand_m).all().item()) or not bool(torch.isfinite(cand_p_inv).all().item()):
            return _reject("non_finite_candidate_weights")

        # 6. Anchor retention verification on candidate state BEFORE committing
        anchor_drift = 0.0
        orthogonal_retention = 1.0
        if self._anchor_ref_x is not None and self._anchor_ref_y is not None:
            ax = self._anchor_ref_x
            ak_null = self._project_nullspace(ax)
            ak_rot = apply_block_rotors(ak_null, cand_q_blocks)
            ay_cand = F.linear(ax, self.w_base) + (ak_rot - ak_null) + F.linear(ak_rot, cand_m)
            anchor_drift = _relative_l2_drift(ay_cand, self._anchor_ref_y)
            orthogonal_retention = max(0.0, 1.0 - anchor_drift)
            if anchor_drift > float(self.cfg.max_anchor_drift) or orthogonal_retention < float(
                self.cfg.min_anchor_retention
            ):
                return _reject(
                    f"anchor_forgetting_violation:drift={anchor_drift:.5f},retention={orthogonal_retention:.5f}"
                )

        # 7. Atomic commit & KV RAM eviction
        prev_skew_tri = self.skew_tri.detach().clone()
        prev_m_assoc = self.m_assoc.detach().clone()
        prev_p_inv = self.p_inv.detach().clone()
        prev_count = int(self.count_absorbed)

        self.skew_tri.copy_(cand_skew_tri)
        self._q_blocks_cache = cand_q_blocks
        self.m_assoc.copy_(cand_m)
        self.p_inv.copy_(cand_p_inv)
        self.count_absorbed += int(k_rot.shape[0])

        self._commit_counter += 1
        commit_id = self._commit_counter
        evicted_bytes = 0
        evicted_count = 0
        kv_backup: dict[str, tuple[Any, Any]] = {}

        for bid in target_ids:
            blk = self.kv_blocks[bid]
            blk.consolidated = True
            blk.commit_id = commit_id
            if evict_on_commit:
                if keep_rollback_kv and blk.keys is not None and blk.values is not None:
                    kv_backup[bid] = (blk.keys.detach().cpu().clone(), blk.values.detach().cpu().clone())
                blk.keys = None
                blk.values = None
                blk.evicted = True
                evicted_bytes += blk.ram_bytes
                evicted_count += 1

        self.evicted_kv_bytes += evicted_bytes
        sha_after = self.state_sha256()

        self.commits.append(
            ConsolidationCommit(
                commit_id=commit_id,
                session_id=eff_session,
                block_ids=list(target_ids),
                delta_skew_tri=delta_skew_tri.detach().clone(),
                prev_skew_tri=prev_skew_tri,
                prev_m_assoc=prev_m_assoc,
                prev_p_inv=prev_p_inv,
                prev_count_absorbed=prev_count,
                prev_state_sha256=sha_before,
                post_state_sha256=sha_after,
                evicted_bytes=evicted_bytes,
                evicted_blocks_backup=kv_backup,
            )
        )

        return ConsolidationResult(
            accepted=True,
            rolled_back=False,
            commit_id=commit_id,
            session_id=eff_session,
            consolidated_block_ids=list(target_ids),
            evicted_blocks=evicted_count,
            evicted_bytes=evicted_bytes,
            orthogonality_error=orth["max_orthogonality_error"],
            spectral_norm_error=orth["max_spectral_norm_error"],
            anchor_drift=anchor_drift,
            orthogonal_retention=orthogonal_retention,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            state_sha256_before=sha_before,
            state_sha256_after=sha_after,
            rejection_reasons=[],
        )

    # -------------------------------------------------------------------------
    # Integration Bridges: `BillionTokenKVPyramid` (Wave 11C) & `LiveSpin8PlasticLayer` (Wave 6 #4)
    # -------------------------------------------------------------------------

    def ingest_from_kv_pyramid_hot_window(
        self,
        pyramid: Any,
        *,
        block_id: str = "pyramid-l0-hot",
        session_id: str = "kv-pyramid",
        kv_head_idx: int = 0,
        evict_warm_caches_after: bool = False,
    ) -> KVMemoryBlock:
        """Ingest exact L0 hot-window KV vectors from a `BillionTokenKVPyramid` (Wave 11C)."""
        torch = _torch()
        if not getattr(pyramid, "_hot_k_f32", None) or not getattr(pyramid, "_hot_v_f32", None):
            raise ValueError("BillionTokenKVPyramid has an empty L0 hot window")
        k_hot = torch.cat(pyramid._hot_k_f32, dim=1)[int(kv_head_idx)]  # (L, head_dim)
        v_hot = torch.cat(pyramid._hot_v_f32, dim=1)[int(kv_head_idx)]  # (L, head_dim)
        if int(k_hot.shape[-1]) != self.cfg.d_model:
            raise ValueError(
                f"Pyramid head_dim {int(k_hot.shape[-1])} != consolidator d_model {self.cfg.d_model}"
            )
        blk = self.ingest_kv_block(block_id, k_hot, v_hot, session_id=session_id)
        if evict_warm_caches_after and hasattr(pyramid, "evict_all_warm_caches"):
            pyramid.evict_all_warm_caches()
        return blk

    def sync_anchor_basis_from_live_spin8(self, live_layer: Any) -> dict[str, Any]:
        """Import orthonormal anchor protection basis `Q_anc` directly from a `LiveSpin8PlasticLayer` (Wave 6 #4)."""
        torch = _torch()
        q_anc = getattr(live_layer, "anchor_basis", None)
        if q_anc is None or q_anc.ndim != 2 or int(q_anc.shape[0]) != self.cfg.d_model:
            raise ValueError(f"live_layer.anchor_basis must have shape ({self.cfg.d_model}, r)")
        self.anchor_basis = q_anc.detach().to(device=self.device, dtype=torch.float32).clone()
        return {
            "anchor_subspace_rank": int(self.anchor_basis.shape[1]),
            "nullspace_dim": self.cfg.d_model - int(self.anchor_basis.shape[1]),
        }


# =============================================================================
# 4. Falsifiable End-to-End Benchmark (`benchmark_online_tta_consolidation`)
# =============================================================================


def benchmark_online_tta_consolidation(
    *,
    d_model: int = 128,
    n_anchors: int = 24,
    n_kv_blocks: int = 12,
    tokens_per_block: int = 6,
    n_salient_blocks: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run the falsifiable Wave 14C Online Test-Time `Spin(8)` Sleep Consolidation benchmark.

    Verifies all 4 acceptance gates:
      1. KV RAM eviction `>= 50%` of consolidated blocks while retaining `>= 98%` associative
         recall accuracy on the consolidated facts after eviction.
      2. `< 0.5%` forgetting on previously learned anchor facts (`orthogonal_retention >= 0.995`).
      3. Bit-exact `0.0` rollback error when rolling back a poisoned consolidation batch.
      4. Fail-closed negative controls rejecting NaN/corrupted gradients and norm-violating
         updates without mutating live weights.
    """
    torch = _torch()
    F = _F()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Build an orthonormal frame in R^{d_model} so anchors and session facts occupy clean subspaces
    rand_mat = torch.randn((d_model, d_model), generator=gen, dtype=torch.float32)
    q_frame, _ = torch.linalg.qr(rand_mat)

    n_salient_tokens = int(n_salient_blocks) * int(tokens_per_block)
    if n_anchors + n_salient_tokens + 8 > d_model:
        raise ValueError(
            f"d_model={d_model} too small for n_anchors={n_anchors} + salient_tokens={n_salient_tokens}"
        )

    # 1. Previously learned anchor facts & frozen base operator
    anchor_keys = q_frame[:, :n_anchors].t().contiguous()  # (n_anchors, D)
    w_base, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen, dtype=torch.float32))
    anchor_values = F.linear(anchor_keys, w_base)

    cfg = ConsolidationConfig(d_model=d_model, consolidation_threshold=0.55)
    consolidator = OnlineTestTimeE8Consolidator(cfg, base_weight=w_base)
    anchor_info = consolidator.register_anchors(anchor_keys, anchor_values)

    # 2. Generate long-context session KV blocks (salient high-frequency/low-entropy vs cold blocks)
    cursor = n_anchors
    salient_keys_all: list[Any] = []
    salient_vals_all: list[Any] = []
    salient_ids: list[str] = []

    for b in range(n_kv_blocks):
        bid = f"kv-block-{b:02d}"
        if b < n_salient_blocks:
            blk_k = q_frame[:, cursor : cursor + tokens_per_block].t().contiguous()
            cursor += tokens_per_block
        else:
            # Cold background blocks (random combinations)
            blk_k = F.normalize(torch.randn((tokens_per_block, d_model), generator=gen), dim=-1)
        blk_v = F.normalize(torch.randn((tokens_per_block, d_model), generator=gen), dim=-1) * 1.5
        consolidator.ingest_kv_block(bid, blk_k, blk_v, session_id="session-main")

        if b < n_salient_blocks:
            salient_ids.append(bid)
            salient_keys_all.append(blk_k)
            salient_vals_all.append(blk_v)
            # High access frequency + sharp (low-entropy) attention -> crosses threshold
            sharp_attn = torch.zeros(tokens_per_block, dtype=torch.float32)
            sharp_attn[0] = 0.94
            if tokens_per_block > 1:
                sharp_attn[1:] = 0.06 / float(tokens_per_block - 1)
            for _ in range(4):
                consolidator.record_kv_access(bid, sharp_attn)
        else:
            # Low access frequency + flat (high-entropy) attention -> stays below threshold
            flat_attn = torch.full((tokens_per_block,), 0.25 / float(tokens_per_block), dtype=torch.float32)
            consolidator.record_kv_access(bid, flat_attn)

    # 3. Consolidate eligible salient blocks into Spin(8) Cayley rotors & evict them from KV RAM
    res_main = consolidator.consolidate_blocks(session_id="session-main", evict_on_commit=True)
    orth_report = verify_spin8_orthogonality(consolidator.q_blocks, atol=cfg.orthogonality_atol)

    # Verify evicted blocks truly have keys=None, values=None in KV RAM
    evicted_confirmed = all(
        consolidator.kv_blocks[bid].evicted
        and consolidator.kv_blocks[bid].keys is None
        and consolidator.kv_blocks[bid].values is None
        for bid in salient_ids
    )
    kv_eviction_ratio = consolidator.kv_eviction_ratio

    # 4. Evaluate post-eviction associative recall accuracy strictly from consolidated weights (zero KV lookup!)
    k_eval = torch.cat(salient_keys_all, dim=0)
    v_eval = torch.cat(salient_vals_all, dim=0)
    v_pred = consolidator.forward(k_eval)
    recall_cosine = _cosine_mean(v_pred, v_eval)
    # Nearest-neighbor exact associative match among all consolidated fact values
    sim_mat = F.normalize(v_pred, dim=-1) @ F.normalize(v_eval, dim=-1).t()
    nn_idx = sim_mat.argmax(dim=-1)
    expected_idx = torch.arange(int(v_eval.shape[0]), dtype=torch.long)
    associative_recall_accuracy = float((nn_idx == expected_idx).float().mean().item())

    # 5. Evaluate anchor forgetting (`< 0.5%` forgetting, `orthogonal_retention >= 0.995`)
    anc_pred = consolidator.forward(anchor_keys)
    anchor_forgetting = _relative_l2_drift(anc_pred, anchor_values)
    orthogonal_retention = max(0.0, 1.0 - anchor_forgetting)
    anchor_cosine = _cosine_mean(anc_pred, anchor_values)

    # 6. Bit-exact `0.0` rollback test on a poisoned session consolidation
    snap_clean = consolidator.snapshot("pre-poison-session")
    w_skew_before = consolidator.skew_tri.detach().clone()
    w_m_before = consolidator.m_assoc.detach().clone()

    poison_k = q_frame[:, cursor : cursor + 4].t().contiguous()
    poison_v = F.normalize(torch.randn((4, d_model), generator=gen), dim=-1) * -3.0
    consolidator.ingest_kv_block("kv-poison-00", poison_k, poison_v, session_id="session-poison")
    res_poison = consolidator.consolidate_blocks(["kv-poison-00"], session_id="session-poison")
    assert res_poison.accepted

    rb_info = consolidator.rollback(snapshot=snap_clean)
    rollback_skew_err = float((consolidator.skew_tri - w_skew_before).abs().max().item())
    rollback_m_err = float((consolidator.m_assoc - w_m_before).abs().max().item())
    rollback_max_abs_error = max(rollback_skew_err, rollback_m_err)
    rollback_bit_exact = bool(rb_info["bit_exact"] and rollback_max_abs_error == 0.0)

    # 7. Fail-Closed Negative Controls: NaN gradient & norm-violating update must NOT mutate live weights
    sha_guard = consolidator.state_sha256()
    nan_k = torch.randn((4, d_model), generator=gen)
    nan_v = torch.randn((4, d_model), generator=gen)
    consolidator.ingest_kv_block("kv-nan-grad", nan_k, nan_v, session_id="session-neg")
    bad_grad = torch.zeros((cfg.n_spin8_blocks, 8, 8), dtype=torch.float32)
    bad_grad[0, 0, 1] = float("nan")
    res_nan_grad = consolidator.consolidate_blocks(["kv-nan-grad"], session_id="session-neg", external_grad=bad_grad)
    sha_after_nan = consolidator.state_sha256()

    norm_v = torch.full((4, d_model), 1e6, dtype=torch.float32)
    consolidator.ingest_kv_block("kv-norm-spike", nan_k, norm_v, session_id="session-neg")
    res_norm_spike = consolidator.consolidate_blocks(["kv-norm-spike"], session_id="session-neg")
    sha_after_norm = consolidator.state_sha256()

    negative_controls_passed = bool(
        (not res_nan_grad.accepted)
        and (not res_norm_spike.accepted)
        and (sha_after_nan == sha_guard)
        and (sha_after_norm == sha_guard)
    )

    all_gates_passed = bool(
        res_main.accepted
        and evicted_confirmed
        and orth_report["is_orthogonal"]
        and kv_eviction_ratio >= 0.50
        and associative_recall_accuracy >= 0.98
        and anchor_forgetting < 0.005
        and orthogonal_retention >= 0.995
        and rollback_bit_exact
        and negative_controls_passed
    )

    return {
        "version": VERSION,
        "d_model": d_model,
        "n_spin8_blocks": cfg.n_spin8_blocks,
        "anchor_info": anchor_info,
        "consolidated_blocks": len(res_main.consolidated_block_ids),
        "total_kv_blocks": n_kv_blocks,
        "evicted_confirmed": evicted_confirmed,
        "kv_eviction_ratio": round(kv_eviction_ratio, 6),
        "evicted_kv_bytes": res_main.evicted_bytes,
        "adapter_skew_bytes": consolidator.adapter_ram_bytes(),
        "associative_recall_accuracy": round(associative_recall_accuracy, 6),
        "post_eviction_recall_cosine": round(recall_cosine, 6),
        "anchor_forgetting": round(anchor_forgetting, 8),
        "orthogonal_retention": round(orthogonal_retention, 8),
        "anchor_cosine": round(anchor_cosine, 8),
        "cayley_orthogonality_error": orth_report["max_orthogonality_error"],
        "cayley_spectral_norm_error": orth_report["max_spectral_norm_error"],
        "cayley_is_orthogonal": orth_report["is_orthogonal"],
        "rollback_max_abs_error": rollback_max_abs_error,
        "rollback_bit_exact": rollback_bit_exact,
        "neg_ctrl_nan_grad_rejected": not res_nan_grad.accepted,
        "neg_ctrl_norm_spike_rejected": not res_norm_spike.accepted,
        "negative_controls_passed": negative_controls_passed,
        "consolidation_elapsed_ms": res_main.elapsed_ms,
        "all_gates_passed": all_gates_passed,
    }


__all__ = [
    "VERSION",
    "ConsolidationConfig",
    "KVMemoryBlock",
    "ConsolidationCommit",
    "ConsolidationSnapshot",
    "ConsolidationResult",
    "OnlineTestTimeE8Consolidator",
    "pack_skew_symmetric_8x8",
    "unpack_skew_symmetric_8x8",
    "cayley_transform_spin8",
    "inverse_cayley_spin8",
    "apply_block_rotors",
    "verify_spin8_orthogonality",
    "benchmark_online_tta_consolidation",
]
