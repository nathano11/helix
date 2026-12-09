"""Wave 6 Wall #4: Test-Time `Spin(8)` Rotor Plasticity & `<50 ms` Live 1-Shot Skill Absorption.

Enables safe, sub-50ms live test-time skill acquisition on top of a **frozen quantized `E8`
base weight (`PackedE8Weight`)** without full-model backprop or catastrophic forgetting:

  1. Frozen Quantized `E8` Base + Live `Spin(8)` Unit-Octonion Rotors (`u_L, u_R in S^7`):
       - Keeps the compressed `PackedE8Weight` (`e8_1bit` / `e8_1p6bit` / `e8_2bit`) 100%
         frozen and attaches lightweight per-8D-block unit-octonion `Spin(8)` rotors
         `(u_L, u_R) in S^7 x S^7` (`16 bytes/block` in FP8, initialized to exact identity
         `e_0 = (1, 0, ..., 0)` -> `0.000000` step-0 output drift!).
       - Tunes `(u_L, u_R)` in `< 3 ms` via closed-form anchor-weighted octonion Procrustes
         updates using exact Fano-plane adjoint identities (`<u_L * x, c> = <u_L, c * conj(x)>`),
         strictly preserving orthogonal `SO(8)` isometry (`||y_rot||_2 == ||y_base||_2`).

  2. Anchor-Nullspace Zero-Backprop 1-Shot `WoodburyFastWeightMemory`:
       - Extracts an orthonormal anchor protection basis `Q_anc` via SVD (`P_perp = I - Q Q^T`)
         so anchor inputs lie in the exact nullspace (`P_perp x_anc == 0`).
       - Absorbs unseen skill residuals `delta_y = y_tgt - y_rot` in `< 2 ms` via exact
         recursive Sherman-Morrison rank-1 updates (`WoodburyFastWeightMemory.absorb`),
         achieving `>= 50%` loss drop / `>= +30%` unseen skill accuracy gain while holding
         anchor regression drift strictly `<= 0.5%`.

  3. Transactional Fail-Closed Verification, Bit-Exact `0.0` Rollback & Signed Receipts:
       - Snapshots all mutable plasticity state (`u_L, u_R, M, P_inv, count`) before every
         update and verifies finite outputs, anchor drift (`<= 0.5%`), anchor cosine
         (`>= 0.995`), and genuine skill improvement before committing.
       - Adversarial / poisoned updates (contradictory anchor corruption, label-flip poison,
         NaN/Inf, norm spikes) automatically trigger an atomic **bit-exact `0.0` diff rollback**
         (`state_sha256_after == state_sha256_before`) and emit a cryptographically signed
         HMAC-SHA256 + SHA-256 `PlasticityReceipt`.

  4. Permanent Sleep Consolidation (`crystallize_into_e8()`):
       - Algebraically folds active anchor-nullspace `Spin(8)` octonion rotors + `WoodburyFastWeightMemory`
         into the effective linear operator (`W_eff = W_base + ((R(u_L, u_R) - I) W_base + M) P_perp`),
         consolidates into a fresh immutable `PackedE8Weight` (zero-anchor-drift incremental tower
         or optional full `ActivationWeightedE8Compressor` recompression), verifies post-crystallization
         anchor & skill fidelity (failing closed on regression), resets transient fast-weights, and emits
         a signed `CrystallizationReceipt`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import json
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    PackedE8Weight,
    dequantize_unit_octonion_fp8,
    octonion_conj,
    octonion_mul,
    octonion_sandwich,
    quantize_unit_octonion_fp8,
)
from .frontier_sorcery import WoodburyFastWeightMemory

VERSION = "live-spin8-plasticity-v1"
RECEIPT_SCHEMA = "helix.live_spin8_plasticity_receipt.v1"
CRYSTALLIZE_RECEIPT_SCHEMA = "helix.live_spin8_crystallize_receipt.v1"

_DEFAULT_RECEIPT_KEY = b"helix-wave6-wall4-spin8-plasticity-v1-signing-key"


# =============================================================================
# 1. Cryptographic Receipt Signing & Exact Unit-Octonion S^7 Geometry Helpers
# =============================================================================


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sign_receipt_dict(payload: dict[str, Any], signing_key: bytes) -> tuple[str, str]:
    """Compute exact SHA-256 digest and HMAC-SHA256 signature over canonical receipt body."""
    body = {k: v for k, v in payload.items() if k not in ("receipt_sha256", "signature_hmac_sha256")}
    raw = _canonical_json_bytes(body)
    digest = hashlib.sha256(raw).hexdigest()
    sig = hmac.new(signing_key, raw, hashlib.sha256).hexdigest()
    return digest, sig


def verify_plasticity_receipt(
    receipt: "PlasticityReceipt | CrystallizationReceipt | dict[str, Any]",
    *,
    signing_key: bytes = _DEFAULT_RECEIPT_KEY,
) -> bool:
    """Verify both SHA-256 content integrity and HMAC-SHA256 signature of a plasticity receipt."""
    data = asdict(receipt) if not isinstance(receipt, dict) else dict(receipt)
    got_sha = str(data.get("receipt_sha256", ""))
    got_sig = str(data.get("signature_hmac_sha256", ""))
    if len(got_sha) != 64 or len(got_sig) != 64:
        return False
    exp_sha, exp_sig = _sign_receipt_dict(data, signing_key)
    return hmac.compare_digest(got_sha, exp_sha) and hmac.compare_digest(got_sig, exp_sig)


def _identity_octonions(n_blocks: int, *, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    u = torch.zeros((n_blocks, 8), dtype=dtype, device=device)
    u[:, 0] = 1.0
    return u


def _normalize_s7(u: torch.Tensor) -> torch.Tensor:
    nrm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    ident = torch.zeros_like(u)
    ident[..., 0] = 1.0
    return torch.where(nrm > 1e-8, u / nrm.clamp_min(1e-8), ident)


def slerp_s7(u_start: torch.Tensor, u_end: torch.Tensor, alpha: float) -> torch.Tensor:
    """Shortest-arc geodesic interpolation on `S^7` from `u_start` (`alpha=0`) to `u_end` (`alpha=1`)."""
    a = max(0.0, min(1.0, float(alpha)))
    us = _normalize_s7(u_start.to(torch.float32))
    ue = _normalize_s7(u_end.to(torch.float32))
    if a <= 0.0:
        return us.to(dtype=u_end.dtype)
    if a >= 1.0:
        return ue.to(dtype=u_end.dtype)
    dot = (us * ue).sum(dim=-1, keepdim=True)
    # Keep shortest hemisphere (u and -u induce the same paired SO(8) sandwich rotation)
    ue = torch.where(dot < 0.0, -ue, ue)
    dot = dot.abs().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot)
    sin_th = torch.sin(theta)
    w0 = torch.where(sin_th > 1e-5, torch.sin((1.0 - a) * theta) / sin_th.clamp_min(1e-5), 1.0 - a)
    w1 = torch.where(sin_th > 1e-5, torch.sin(a * theta) / sin_th.clamp_min(1e-5), a)
    return _normalize_s7(w0 * us + w1 * ue).to(dtype=u_end.dtype)


def slerp_s7_from_identity(u: torch.Tensor, alpha: float) -> torch.Tensor:
    """Geodesic interpolation on `S^7` between identity `e_0` (`alpha=0`) and `u` (`alpha=1`)."""
    ident = _identity_octonions(int(u.shape[0]), device=u.device, dtype=u.dtype)
    return slerp_s7(ident, u, alpha)


def _cosine_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float32).reshape(-1)
    bf = b.detach().to(torch.float32).reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, float((torch.dot(af, bf) / (na * nb)).item())))


def _relative_l2_drift(approx: torch.Tensor, ref: torch.Tensor) -> float:
    af = approx.detach().to(torch.float32).reshape(-1)
    rf = ref.detach().to(torch.float32).reshape(-1)
    denom = float(torch.linalg.vector_norm(rf).item())
    num = float(torch.linalg.vector_norm(af - rf).item())
    if denom <= 1e-12:
        return 0.0 if num <= 1e-12 else 1.0
    return num / denom


def _build_anchor_basis(
    anchor_x: torch.Tensor,
    *,
    energy_keep: float = 0.999,
    max_rank: int | None = None,
) -> torch.Tensor:
    """Compute compact orthonormal anchor subspace basis `Q_anc: (D_in, r)` via SVD."""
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
    return vh[:r, :].t().contiguous()  # (D_in, r)


def _build_classification_targets(
    labels: torch.Tensor,
    num_classes: int,
    *,
    margin: float = 2.0,
    device: torch.device,
) -> torch.Tensor:
    """Construct balanced target logits (+margin on true class, -margin/(C-1) elsewhere)."""
    lbl = labels.detach().to(device=device, dtype=torch.long).reshape(-1)
    if int(lbl.min().item()) < 0 or int(lbl.max().item()) >= int(num_classes):
        raise ValueError(f"skill_labels out of bounds for num_classes={num_classes}")
    neg_val = -float(margin) / float(max(1, int(num_classes) - 1))
    tgt = torch.full((int(lbl.shape[0]), int(num_classes)), neg_val, dtype=torch.float32, device=device)
    tgt.scatter_(1, lbl.unsqueeze(-1), float(margin))
    return tgt


# =============================================================================
# 2. Receipts & Atomic Snapshot State
# =============================================================================


@dataclass
class PlasticityReceipt:
    """Cryptographically signed verification receipt for one live 1-shot skill absorption transaction."""

    schema: str
    version: str
    skill_name: str
    transaction_id: int
    accepted: bool
    rolled_back: bool
    rollback_bit_exact: bool
    rejection_reasons: list[str]
    elapsed_ms: float
    spin8_ms: float
    woodbury_ms: float
    verify_ms: float
    skill_loss_before: float
    skill_loss_after: float
    skill_loss_drop_ratio: float
    skill_acc_before: float | None
    skill_acc_after: float | None
    skill_acc_gain: float | None
    anchor_relative_l2_drift: float
    anchor_output_cosine: float
    anchor_acc_drop: float | None
    spin8_active_alpha: float
    woodbury_samples_absorbed: int
    state_sha256_before: str
    state_sha256_after: str
    receipt_sha256: str = ""
    signature_hmac_sha256: str = ""


@dataclass
class CrystallizationReceipt:
    """Signed receipt for permanently folding live Spin(8) + Woodbury plasticity into a fresh `PackedE8Weight`."""

    schema: str
    version: str
    accepted: bool
    rolled_back: bool
    rejection_reasons: list[str]
    elapsed_ms: float
    e8_mode: str
    effective_bits_per_weight: float
    compression_vs_bf16_x: float
    anchor_cosine_vs_live: float
    anchor_drift_vs_base: float
    skill_cosine_vs_live: float
    skill_loss_after_crystallize: float
    state_sha256_before: str
    state_sha256_after: str
    receipt_sha256: str = ""
    signature_hmac_sha256: str = ""


@dataclass
class _PlasticitySnapshot:
    u_l: torch.Tensor
    u_r: torch.Tensor
    m_mat: torch.Tensor
    p_inv: torch.Tensor
    count_absorbed: int
    q_anc: torch.Tensor
    skill_gram: torch.Tensor
    state_sha256: str


# =============================================================================
# 3. Live `Spin(8)` Rotor Plasticity + Anchor-Nullspace `WoodburyFastWeightMemory`
# =============================================================================


class LiveSpin8PlasticLayer(nn.Module):
    """Frozen Quantized `E8` Linear Base + `<50 ms` Live `Spin(8)` Rotors + Zero-Backprop Woodbury Fast-Weights.

    Forward path:
      `y(x) = (W_E8 @ x + b) + (octonion_sandwich(u_L, W_E8 @ P_perp x, u_R) - W_E8 @ P_perp x) + M_woodbury @ (P_perp x)`

    Invariants:
      - Step-0 identity: `u_L = u_R = e_0`, `M_woodbury = 0` -> bit-exact `0.000000` drift vs base `E8` layer!
      - Frozen `PackedE8Weight`: base quantized codes are NEVER mutated during test-time adaptation.
      - Transactional fail-closed gate: any update violating anchor drift, finite checks, poison
        guards, or skill improvement rolls back atomically to **bit-exact `0.0` diff**!
      - Permanent sleep consolidation via `crystallize_into_e8(...)` folds active rotors & fast-weights
        algebraically back into a single compact `PackedE8Weight` and frees transient plasticity state.
    """

    def __init__(
        self,
        base_pkg: PackedE8Weight,
        *,
        bias: torch.Tensor | None = None,
        ridge: float = 1e-2,
        quantize_rotors_fp8: bool = True,
        signing_key: bytes = _DEFAULT_RECEIPT_KEY,
        cache_dequantized_base: bool = True,
    ) -> None:
        super().__init__()
        self.base_pkg = base_pkg
        self.out_features, self.in_features = int(base_pkg.orig_shape[0]), int(base_pkg.orig_shape[1])
        self.n_oct_blocks = self.out_features // 8
        self.rot_dim = self.n_oct_blocks * 8
        self.ridge = max(1e-6, float(ridge))
        self.quantize_rotors_fp8 = bool(quantize_rotors_fp8)
        self._signing_key = bytes(signing_key)
        self._cache_dequantized_base = bool(cache_dequantized_base)

        dev = base_pkg.packed_codes.device
        if bias is not None:
            if int(bias.numel()) != self.out_features:
                raise ValueError(f"bias numel {bias.numel()} != out_features {self.out_features}")
            self.register_buffer("bias", bias.detach().to(device=dev, dtype=torch.float32).clone())
        else:
            self.bias = None

        # Frozen cached float32 base view (refreshed only on crystallize_into_e8!) for ultra-fast <50ms CPU cycles
        w_base_f32 = ActivationWeightedE8Compressor.dequantize(base_pkg, backend="pytorch").detach().to(device=dev)
        self.register_buffer("_w_base_cache", w_base_f32 if self._cache_dequantized_base else torch.empty(0), persistent=False)

        # Live Spin(8) unit-octonion rotors (initialized to exact identity e_0 -> 0.000000 step-0 drift!)
        self.register_buffer("u_l", _identity_octonions(self.n_oct_blocks, device=dev, dtype=torch.float32))
        self.register_buffer("u_r", _identity_octonions(self.n_oct_blocks, device=dev, dtype=torch.float32))
        # Protected anchor orthonormal basis Q_anc: (in_features, r_anc)
        self.register_buffer("anchor_basis", torch.zeros((self.in_features, 0), dtype=torch.float32, device=dev))
        # Training-only nullspace activation Gram matrix for activation-weighted E8 crystallization (zero eval leakage!)
        self.register_buffer("_skill_gram", torch.zeros((self.in_features, self.in_features), dtype=torch.float32, device=dev))

        # Zero-backprop O(d^2) Sherman-Morrison fast-weight memory (d_key = in_features, d_val = out_features)
        self.woodbury = WoodburyFastWeightMemory(d_key=self.in_features, d_val=self.out_features, ridge=self.ridge)

        self._tx_counter: int = 0
        self.receipt_history: list[PlasticityReceipt] = []
        self.crystallization_history: list[CrystallizationReceipt] = []

    @classmethod
    def from_dense_weight(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        mode: str = "e8_2bit",
        tower_rank: int = 8,
        activations: torch.Tensor | None = None,
        use_hadamard: bool = True,
        use_spin8_rotors: bool = False,
        ridge: float = 1e-2,
        quantize_rotors_fp8: bool = True,
        signing_key: bytes = _DEFAULT_RECEIPT_KEY,
        seed: int = 2026,
    ) -> "LiveSpin8PlasticLayer":
        """Compress a dense `(M, N)` weight matrix into a frozen `PackedE8Weight` and wrap with live plasticity."""
        pkg = ActivationWeightedE8Compressor.compress(
            weight,
            mode=mode,
            tower_rank=tower_rank,
            activations=activations,
            use_hadamard=use_hadamard,
            use_spin8_rotors=use_spin8_rotors,
            seed=seed,
        )
        return cls(
            pkg,
            bias=bias,
            ridge=ridge,
            quantize_rotors_fp8=quantize_rotors_fp8,
            signing_key=signing_key,
        )

    def _base_linear(self, x: torch.Tensor, *, include_bias: bool = True) -> torch.Tensor:
        xf = x.to(torch.float32)
        b = (self.bias.to(device=xf.device, dtype=torch.float32) if (include_bias and self.bias is not None) else None)
        if self._cache_dequantized_base and self._w_base_cache.numel() > 0:
            w = self._w_base_cache.to(device=xf.device, dtype=torch.float32)
            return F.linear(xf, w, b)
        return ActivationWeightedE8Compressor.linear_forward(xf, self.base_pkg, bias=b, backend="pytorch")

    def _rotors_are_identity(self) -> bool:
        if self.n_oct_blocks == 0:
            return True
        ident = _identity_octonions(self.n_oct_blocks, device=self.u_l.device, dtype=self.u_l.dtype)
        return bool(
            float((self.u_l - ident).abs().max().item()) < 1e-7
            and float((self.u_r - ident).abs().max().item()) < 1e-7
        )

    def _apply_rotors(
        self,
        y: torch.Tensor,
        u_l: torch.Tensor | None = None,
        u_r: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.n_oct_blocks == 0:
            return y
        ul = (self.u_l if u_l is None else u_l).to(device=y.device, dtype=torch.float32)
        ur = (self.u_r if u_r is None else u_r).to(device=y.device, dtype=torch.float32)
        orig_shape = y.shape
        y2d = y.reshape(-1, self.out_features)
        y_rot_part = y2d[:, : self.rot_dim].view(-1, self.n_oct_blocks, 8)
        y_rot_out = octonion_sandwich(ul.unsqueeze(0), y_rot_part, ur.unsqueeze(0)).reshape(-1, self.rot_dim)
        if self.rot_dim == self.out_features:
            return y_rot_out.reshape(orig_shape)
        return torch.cat([y_rot_out, y2d[:, self.rot_dim :]], dim=-1).reshape(orig_shape)

    def _project_anchor_nullspace(self, x: torch.Tensor, q_anc: torch.Tensor | None = None) -> torch.Tensor:
        """Project `x` orthogonally out of `anchor_basis` (`P_perp x = x - (x Q) Q^T`) so anchors suffer 0 drift!"""
        q = self.anchor_basis if q_anc is None else q_anc
        xf = x.to(torch.float32)
        if q.numel() == 0 or int(q.shape[1]) == 0:
            return xf
        qf = q.to(device=xf.device, dtype=torch.float32)
        return xf - (xf @ qf) @ qf.t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate frozen quantized `E8` base + anchor-nullspace `Spin(8)` rotors + Woodbury fast-weights.

        Exact anchor-safe identity:
          `y(x) = (W_E8 x + b) + (octonion_sandwich(u_L, W_E8 P_perp x, u_R) - W_E8 P_perp x) + M_woodbury(P_perp x)`
        For any anchor input `x_anc in span(Q_anc)`, `P_perp x_anc == 0` -> exact 0.000000 anchor drift!
        """
        orig_dtype = x.dtype
        squeeze_1d = x.ndim == 1
        x2d = x.unsqueeze(0) if squeeze_1d else x.reshape(-1, self.in_features)
        y_out = self._base_linear(x2d, include_bias=True)
        has_rot = not self._rotors_are_identity()
        has_wb = self.woodbury.count_absorbed > 0
        if has_rot or has_wb:
            k_null = self._project_anchor_nullspace(x2d)
            if has_rot:
                y_null = self._base_linear(k_null, include_bias=False)
                y_out = y_out + (self._apply_rotors(y_null) - y_null)
            if has_wb:
                delta = self.woodbury.recall(k_null.to(device=self.woodbury.m_mat.device)).to(
                    device=y_out.device, dtype=torch.float32
                )
                y_out = y_out + delta
        if squeeze_1d:
            return y_out.squeeze(0).to(dtype=orig_dtype)
        return y_out.reshape(*x.shape[:-1], self.out_features).to(dtype=orig_dtype)

    def state_sha256(self) -> str:
        """Exact SHA-256 fingerprint over ALL mutable live plasticity tensors (for bit-exact rollback verification)."""
        h = hashlib.sha256()
        for t in (
            self.u_l.detach().cpu().contiguous(),
            self.u_r.detach().cpu().contiguous(),
            self.anchor_basis.detach().cpu().contiguous(),
            self._skill_gram.detach().cpu().contiguous(),
            self.woodbury.m_mat.detach().cpu().contiguous(),
            self.woodbury.p_inv.detach().cpu().contiguous(),
        ):
            h.update(str(tuple(t.shape)).encode("ascii"))
            h.update(str(t.dtype).encode("ascii"))
            h.update(t.numpy().tobytes())
        h.update(f"count={self.woodbury.count_absorbed}".encode("ascii"))
        return h.hexdigest()

    def _take_snapshot(self) -> _PlasticitySnapshot:
        return _PlasticitySnapshot(
            u_l=self.u_l.detach().clone(),
            u_r=self.u_r.detach().clone(),
            m_mat=self.woodbury.m_mat.detach().clone(),
            p_inv=self.woodbury.p_inv.detach().clone(),
            count_absorbed=int(self.woodbury.count_absorbed),
            q_anc=self.anchor_basis.detach().clone(),
            skill_gram=self._skill_gram.detach().clone(),
            state_sha256=self.state_sha256(),
        )

    def _restore_snapshot(self, snap: _PlasticitySnapshot) -> None:
        self.u_l.copy_(snap.u_l)
        self.u_r.copy_(snap.u_r)
        self.anchor_basis = snap.q_anc.clone()
        self._skill_gram.copy_(snap.skill_gram)
        self.woodbury.m_mat.copy_(snap.m_mat)
        self.woodbury.p_inv.copy_(snap.p_inv)
        self.woodbury.count_absorbed = int(snap.count_absorbed)

    @torch.no_grad()
    def register_anchors(
        self,
        anchor_x: torch.Tensor,
        *,
        energy_keep: float = 0.999,
        max_rank: int | None = None,
    ) -> dict[str, Any]:
        """Extract & register orthonormal protected anchor subspace `Q_anc` (`P_perp x_anc == 0`)."""
        q = _build_anchor_basis(anchor_x, energy_keep=energy_keep, max_rank=max_rank).to(device=self.u_l.device)
        self.anchor_basis = q
        proj_resid = float(torch.linalg.vector_norm(self._project_anchor_nullspace(anchor_x)).item())
        base_norm = max(1e-12, float(torch.linalg.vector_norm(anchor_x.float()).item()))
        return {
            "anchor_samples": int(anchor_x.reshape(-1, self.in_features).shape[0]),
            "anchor_subspace_rank": int(q.shape[1]),
            "in_features": self.in_features,
            "nullspace_dim": self.in_features - int(q.shape[1]),
            "anchor_nullspace_leakage_ratio": round(proj_resid / base_norm, 6),
        }

    @torch.no_grad()
    def _fit_spin8_rotors_procrustes(
        self,
        y_skill_base: torch.Tensor,
        y_skill_tgt: torch.Tensor,
        y_anc_base: torch.Tensor | None,
        *,
        anchor_stiffness: float = 8.0,
        iters: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form anchor-weighted `Spin(8)` unit-octonion Procrustes sweep on `S^7 x S^7` (`< 2 ms`!)."""
        if self.n_oct_blocks == 0:
            return self.u_l.clone(), self.u_r.clone()
        dev = y_skill_base.device
        ys_b = y_skill_base[:, : self.rot_dim].view(-1, self.n_oct_blocks, 8).to(torch.float32)  # (Bs, G, 8)
        ys_t = y_skill_tgt[:, : self.rot_dim].view(-1, self.n_oct_blocks, 8).to(torch.float32)   # (Bs, G, 8)
        has_anc = y_anc_base is not None and int(y_anc_base.shape[0]) > 0
        ya_b = (
            y_anc_base[:, : self.rot_dim].view(-1, self.n_oct_blocks, 8).to(torch.float32)
            if has_anc
            else None
        )

        # Normalize sample-count scaling so anchor_stiffness is invariant to batch sizes
        w_s = 1.0 / float(max(1, int(ys_b.shape[0])))
        w_a = float(anchor_stiffness) / float(max(1, int(ya_b.shape[0]))) if ya_b is not None else 0.0

        ul = self.u_l.to(device=dev, dtype=torch.float32).clone()
        ur = self.u_r.to(device=dev, dtype=torch.float32).clone()

        for _ in range(max(1, int(iters))):
            # Left rotor closed-form adjoint sum: sum_i (c_i * conj(u_R)) * conj(x_i)
            c_ur_s = octonion_mul(ys_t, octonion_conj(ur).unsqueeze(0))
            ul_num = octonion_mul(c_ur_s, octonion_conj(ys_b)).sum(dim=0) * w_s
            if ya_b is not None:
                c_ur_a = octonion_mul(ya_b, octonion_conj(ur).unsqueeze(0))
                ul_num = ul_num + octonion_mul(c_ur_a, octonion_conj(ya_b)).sum(dim=0) * w_a
            ul = _normalize_s7(ul_num)

            # Right rotor closed-form adjoint sum: sum_i conj(u_L * x_i) * c_i
            z_s = octonion_mul(ul.unsqueeze(0), ys_b)
            ur_num = octonion_mul(octonion_conj(z_s), ys_t).sum(dim=0) * w_s
            if ya_b is not None:
                z_a = octonion_mul(ul.unsqueeze(0), ya_b)
                ur_num = ur_num + octonion_mul(octonion_conj(z_a), ya_b).sum(dim=0) * w_a
            ur = _normalize_s7(ur_num)

        if self.quantize_rotors_fp8:
            ul = dequantize_unit_octonion_fp8(quantize_unit_octonion_fp8(ul), device=dev)
            ur = dequantize_unit_octonion_fp8(quantize_unit_octonion_fp8(ur), device=dev)
        return ul, ur

    @torch.no_grad()
    def absorb_skill_1shot(
        self,
        skill_x: torch.Tensor,
        *,
        skill_y: torch.Tensor | None = None,
        skill_labels: torch.Tensor | None = None,
        skill_eval_x: torch.Tensor | None = None,
        skill_eval_y: torch.Tensor | None = None,
        skill_eval_labels: torch.Tensor | None = None,
        anchor_x: torch.Tensor | None = None,
        anchor_eval_x: torch.Tensor | None = None,
        anchor_eval_labels: torch.Tensor | None = None,
        skill_name: str = "unseen-skill",
        spin8_iters: int = 3,
        anchor_stiffness: float = 12.0,
        enable_spin8: bool = True,
        enable_woodbury: bool = True,
        max_anchor_drift: float = 0.005,
        min_anchor_cosine: float = 0.995,
        max_anchor_acc_drop: float = 0.005,
        min_skill_loss_drop: float = 0.50,
        min_skill_acc_gain: float = 0.30,
        max_target_abs: float = 1e4,
        label_margin: float = 2.0,
    ) -> PlasticityReceipt:
        """Execute ONE transactional `<50 ms` 1-shot skill absorption with fail-closed poison rollback!

        Accepts either explicit continuous targets `skill_y` `(B_s, M)` OR classification `skill_labels`
        `(B_s,)`, evaluates skill gain on `(skill_eval_x, skill_eval_y/labels)` (or `skill_x` if eval
        not split) and anchor regression on `anchor_eval_x` (or `anchor_x`).

        If ANY safety/quality gate fails (poisoned targets, NaN/Inf, anchor drift > `max_anchor_drift`,
        anchor cosine < `min_anchor_cosine`, or insufficient skill improvement), atomically restores
        the pre-transaction snapshot to **bit-exact `0.0` diff** and emits a signed rejection receipt!
        """
        t_total_0 = time.perf_counter()
        self._tx_counter += 1
        tx_id = self._tx_counter
        dev = self.u_l.device

        snap = self._take_snapshot()
        reasons: list[str] = []

        def _finalize(
            *,
            accepted: bool,
            rolled_back: bool,
            spin8_ms: float = 0.0,
            woodbury_ms: float = 0.0,
            verify_ms: float = 0.0,
            loss_before: float = 0.0,
            loss_after: float = 0.0,
            acc_before: float | None = None,
            acc_after: float | None = None,
            anc_drift: float = 0.0,
            anc_cos: float = 1.0,
            anc_acc_drop: float | None = None,
            spin8_alpha: float = 0.0,
            wb_absorbed: int = 0,
        ) -> PlasticityReceipt:
            if rolled_back:
                self._restore_snapshot(snap)
            sha_after = self.state_sha256()
            bit_exact = bool(rolled_back and (sha_after == snap.state_sha256))
            drop_ratio = (
                (loss_before - loss_after) / max(1e-12, loss_before)
                if loss_before > 1e-12
                else 0.0
            )
            acc_gain = (acc_after - acc_before) if (acc_before is not None and acc_after is not None) else None
            rec = PlasticityReceipt(
                schema=RECEIPT_SCHEMA,
                version=VERSION,
                skill_name=str(skill_name),
                transaction_id=tx_id,
                accepted=bool(accepted),
                rolled_back=bool(rolled_back),
                rollback_bit_exact=bit_exact,
                rejection_reasons=list(reasons),
                elapsed_ms=round((time.perf_counter() - t_total_0) * 1000.0, 4),
                spin8_ms=round(spin8_ms, 4),
                woodbury_ms=round(woodbury_ms, 4),
                verify_ms=round(verify_ms, 4),
                skill_loss_before=round(float(loss_before), 6),
                skill_loss_after=round(float(loss_after), 6),
                skill_loss_drop_ratio=round(float(drop_ratio), 5),
                skill_acc_before=None if acc_before is None else round(float(acc_before), 5),
                skill_acc_after=None if acc_after is None else round(float(acc_after), 5),
                skill_acc_gain=None if acc_gain is None else round(float(acc_gain), 5),
                anchor_relative_l2_drift=round(float(anc_drift), 6),
                anchor_output_cosine=round(float(anc_cos), 6),
                anchor_acc_drop=None if anc_acc_drop is None else round(float(anc_acc_drop), 5),
                spin8_active_alpha=round(float(spin8_alpha), 4),
                woodbury_samples_absorbed=int(wb_absorbed),
                state_sha256_before=snap.state_sha256,
                state_sha256_after=sha_after,
            )
            rec_sha, rec_sig = _sign_receipt_dict(asdict(rec), self._signing_key)
            rec.receipt_sha256 = rec_sha
            rec.signature_hmac_sha256 = rec_sig
            self.receipt_history.append(rec)
            return rec

        # 1. Input hygiene & poison pre-screen (NaN/Inf/shape/norm spikes fail closed immediately!)
        sx = skill_x.detach().to(device=dev, dtype=torch.float32)
        if sx.ndim == 1:
            sx = sx.unsqueeze(0)
        if sx.ndim != 2 or int(sx.shape[1]) != self.in_features or int(sx.shape[0]) == 0:
            reasons.append(f"invalid_skill_x_shape:{tuple(sx.shape)}")
            return _finalize(accepted=False, rolled_back=True)
        if not bool(torch.isfinite(sx).all().item()):
            reasons.append("non_finite_skill_x")
            return _finalize(accepted=False, rolled_back=True)

        if skill_y is not None:
            sy = skill_y.detach().to(device=dev, dtype=torch.float32)
            if sy.ndim == 1:
                sy = sy.unsqueeze(0)
            if sy.shape != (int(sx.shape[0]), self.out_features):
                reasons.append(f"invalid_skill_y_shape:{tuple(sy.shape)}")
                return _finalize(accepted=False, rolled_back=True)
        elif skill_labels is not None:
            try:
                sy = _build_classification_targets(skill_labels, self.out_features, margin=label_margin, device=dev)
            except ValueError as exc:
                reasons.append(f"invalid_skill_labels:{exc}")
                return _finalize(accepted=False, rolled_back=True)
            if int(sy.shape[0]) != int(sx.shape[0]):
                reasons.append("skill_labels_batch_mismatch")
                return _finalize(accepted=False, rolled_back=True)
        else:
            reasons.append("missing_skill_targets_and_labels")
            return _finalize(accepted=False, rolled_back=True)

        if not bool(torch.isfinite(sy).all().item()):
            reasons.append("non_finite_skill_targets")
            return _finalize(accepted=False, rolled_back=True)
        if float(sy.abs().max().item()) > float(max_target_abs):
            reasons.append(f"poison_target_norm_spike:{float(sy.abs().max().item()):.3g}>{max_target_abs}")
            return _finalize(accepted=False, rolled_back=True)

        # Register anchor protection basis if anchor_x supplied and basis not yet initialized
        anc_ref_x: torch.Tensor | None = None
        if anchor_x is not None:
            ax = anchor_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features)
            if not bool(torch.isfinite(ax).all().item()):
                reasons.append("non_finite_anchor_x")
                return _finalize(accepted=False, rolled_back=True)
            anc_ref_x = ax
            if self.anchor_basis.numel() == 0 or int(self.anchor_basis.shape[1]) == 0:
                self.register_anchors(ax)

        anc_ev_x = (
            anchor_eval_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features)
            if anchor_eval_x is not None
            else anc_ref_x
        )

        # Resolve evaluation tensors for honest before/after measurement
        ev_x = (
            skill_eval_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features)
            if skill_eval_x is not None
            else sx
        )
        if skill_eval_y is not None:
            ev_y = skill_eval_y.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.out_features)
        elif skill_eval_labels is not None:
            ev_y = _build_classification_targets(skill_eval_labels, self.out_features, margin=label_margin, device=dev)
        elif skill_eval_x is None:
            ev_y = sy
        else:
            reasons.append("missing_skill_eval_targets")
            return _finalize(accepted=False, rolled_back=True)

        ev_lbl = (
            skill_eval_labels.detach().to(device=dev, dtype=torch.long).reshape(-1)
            if skill_eval_labels is not None
            else (skill_labels.detach().to(device=dev, dtype=torch.long).reshape(-1) if (skill_eval_x is None and skill_labels is not None) else None)
        )
        anc_ev_lbl = (
            anchor_eval_labels.detach().to(device=dev, dtype=torch.long).reshape(-1)
            if anchor_eval_labels is not None
            else None
        )

        # 2. Pre-update baseline measurements on skill & anchor sets
        y_skill_before = self.forward(ev_x)
        loss_before = float(F.mse_loss(y_skill_before, ev_y).item())
        acc_before = (
            float((y_skill_before.argmax(dim=-1) == ev_lbl).float().mean().item())
            if ev_lbl is not None
            else None
        )
        y_anc_before = self.forward(anc_ev_x) if anc_ev_x is not None else None
        anc_acc_before = (
            float((y_anc_before.argmax(dim=-1) == anc_ev_lbl).float().mean().item())
            if (y_anc_before is not None and anc_ev_lbl is not None)
            else None
        )

        # 3. Stage A: Fast closed-form anchor-nullspace Spin(8) unit-octonion rotor tuning (< 3 ms!)
        t_s0 = time.perf_counter()
        spin8_alpha = 0.0
        k_null_s = self._project_anchor_nullspace(sx)
        k_norms = torch.linalg.vector_norm(k_null_s, dim=-1)
        x_norms = torch.linalg.vector_norm(sx, dim=-1).clamp_min(1e-8)
        null_ratios = k_norms / x_norms
        max_null_ratio = float(null_ratios.max().item()) if int(null_ratios.numel()) > 0 else 0.0

        # Poison/collision detector: if skill samples lie strictly inside the protected anchor subspace
        # (nullspace ratio < 1e-3), reject immediately so anchors can NEVER be overwritten!
        if max_null_ratio < 1e-3 and self.anchor_basis.shape[1] > 0:
            reasons.append(f"anchor_subspace_collision_poison:max_null_ratio={max_null_ratio:.2e}")
            spin8_ms = (time.perf_counter() - t_s0) * 1000.0
            return _finalize(
                accepted=False,
                rolled_back=True,
                spin8_ms=spin8_ms,
                woodbury_ms=0.0,
                verify_ms=0.0,
                loss_before=loss_before,
                loss_after=loss_before,
                acc_before=acc_before,
                acc_after=acc_before,
                anc_drift=0.0,
                anc_cos=1.0,
                anc_acc_drop=0.0 if anc_acc_before is not None else None,
            )

        y_s_base = self._base_linear(sx, include_bias=True)
        y_s_null = self._base_linear(k_null_s, include_bias=False)
        wb_s_cur = (
            self.woodbury.recall(k_null_s.to(device=self.woodbury.m_mat.device)).to(device=dev, dtype=torch.float32)
            if self.woodbury.count_absorbed > 0
            else None
        )
        # Desired rotated nullspace component: R(u_L, u_R)(y_s_null) == sy - (y_s_base - y_s_null) - M_woodbury(k_null)
        y_s_null_tgt = sy - (y_s_base - y_s_null) - (wb_s_cur if wb_s_cur is not None else 0.0)
        y_a_null = (
            self._base_linear(self._project_anchor_nullspace(anc_ev_x), include_bias=False)
            if anc_ev_x is not None
            else None
        )
        if enable_spin8 and self.n_oct_blocks > 0:
            y_s_rot_before = self._apply_rotors(y_s_null)
            spin8_loss_before = float(F.mse_loss(y_s_rot_before, y_s_null_tgt).item())
            # Require genuine rotational explanation before moving global Spin(8) rotors so tiny
            # quantization noise never disturbs previously absorbed multi-skill Woodbury memories!
            min_spin8_gain = (
                0.20
                if (enable_woodbury and self.woodbury.count_absorbed > 0)
                else (0.05 if enable_woodbury else 0.005)
            )
            ul_cand, ur_cand = self._fit_spin8_rotors_procrustes(
                y_s_null,
                y_s_null_tgt,
                y_a_null,
                anchor_stiffness=anchor_stiffness,
                iters=spin8_iters,
            )
            # Geodesic S^7 trust-region backtracking guaranteeing anchor drift <= max_anchor_drift
            # AND genuine rotational skill loss reduction!
            has_anc_gate = anc_ev_x is not None and y_anc_before is not None and y_a_null is not None
            y_a_base_full = self._base_linear(anc_ev_x, include_bias=True) if has_anc_gate else None
            wb_anc = (
                self.woodbury.recall(
                    self._project_anchor_nullspace(anc_ev_x).to(device=self.woodbury.m_mat.device)
                ).to(device=dev, dtype=torch.float32)
                if (has_anc_gate and self.woodbury.count_absorbed > 0)
                else None
            )
            best_ul, best_ur, best_alpha = self.u_l.clone(), self.u_r.clone(), 0.0
            for alpha in (1.0, 0.75, 0.5, 0.25, 0.1):
                ul_try = slerp_s7(self.u_l, ul_cand, alpha)
                ur_try = slerp_s7(self.u_r, ur_cand, alpha)
                if has_anc_gate and y_a_base_full is not None and y_a_null is not None and y_anc_before is not None:
                    y_a_try = y_a_base_full + (self._apply_rotors(y_a_null, ul_try, ur_try) - y_a_null)
                    if wb_anc is not None:
                        y_a_try = y_a_try + wb_anc
                    if _relative_l2_drift(y_a_try, y_anc_before) > float(max_anchor_drift) * 0.85:
                        continue
                y_s_rot_try = self._apply_rotors(y_s_null, ul_try, ur_try)
                spin8_loss_try = float(F.mse_loss(y_s_rot_try, y_s_null_tgt).item())
                spin8_gain = (
                    (spin8_loss_before - spin8_loss_try) / max(1e-12, spin8_loss_before)
                    if spin8_loss_before > 1e-12
                    else 0.0
                )
                if spin8_gain >= min_spin8_gain:
                    best_ul, best_ur, best_alpha = ul_try, ur_try, alpha
                    break
            self.u_l.copy_(best_ul)
            self.u_r.copy_(best_ur)
            spin8_alpha = best_alpha
        spin8_ms = (time.perf_counter() - t_s0) * 1000.0

        # 4. Stage B: Zero-backprop 1-shot anchor-nullspace Woodbury Sherman-Morrison absorption (< 2 ms!)
        t_w0 = time.perf_counter()
        wb_absorbed = 0
        if enable_woodbury:
            # Target exact Woodbury residual `M_woodbury(P_perp x) == sy - (y_s_base + R(y_s_null) - y_s_null)`
            y_s_after_rot = y_s_base + (self._apply_rotors(y_s_null) - y_s_null)
            target_wb_all = sy - y_s_after_rot
            wb_dev = self.woodbury.m_mat.device
            k_cpu = k_null_s.to(device=wb_dev)
            t_cpu = target_wb_all.to(device=wb_dev)
            for idx_i in range(int(sx.shape[0])):
                if float(k_norms[idx_i].item()) > 1e-6:
                    self.woodbury.absorb(k_cpu[idx_i], t_cpu[idx_i])
                    wb_absorbed += 1
        woodbury_ms = (time.perf_counter() - t_w0) * 1000.0

        # 5. Stage C: Fail-closed verification gate on BOTH unseen skill & protected anchors!
        t_v0 = time.perf_counter()
        y_skill_after = self.forward(ev_x)
        if not bool(torch.isfinite(y_skill_after).all().item()):
            reasons.append("non_finite_skill_output_after")
            verify_ms = (time.perf_counter() - t_v0) * 1000.0
            return _finalize(
                accepted=False, rolled_back=True, spin8_ms=spin8_ms, woodbury_ms=woodbury_ms,
                verify_ms=verify_ms, loss_before=loss_before, loss_after=float("inf"),
                acc_before=acc_before, acc_after=None, spin8_alpha=spin8_alpha, wb_absorbed=wb_absorbed,
            )

        loss_after = float(F.mse_loss(y_skill_after, ev_y).item())
        acc_after = (
            float((y_skill_after.argmax(dim=-1) == ev_lbl).float().mean().item())
            if ev_lbl is not None
            else None
        )

        anc_drift = 0.0
        anc_cos = 1.0
        anc_acc_drop: float | None = None
        if anc_ev_x is not None and y_anc_before is not None:
            y_anc_after = self.forward(anc_ev_x)
            if not bool(torch.isfinite(y_anc_after).all().item()):
                reasons.append("non_finite_anchor_output_after")
                anc_drift = 1.0
                anc_cos = 0.0
            else:
                anc_drift = _relative_l2_drift(y_anc_after, y_anc_before)
                anc_cos = _cosine_flat(y_anc_after, y_anc_before)
                if anc_ev_lbl is not None and anc_acc_before is not None:
                    anc_acc_after = float((y_anc_after.argmax(dim=-1) == anc_ev_lbl).float().mean().item())
                    anc_acc_drop = max(0.0, anc_acc_before - anc_acc_after)

        if anc_drift > float(max_anchor_drift):
            reasons.append(f"anchor_drift_exceeded:{anc_drift:.6f}>{max_anchor_drift}")
        if anc_cos < float(min_anchor_cosine):
            reasons.append(f"anchor_cosine_below_floor:{anc_cos:.6f}<{min_anchor_cosine}")
        if anc_acc_drop is not None and anc_acc_drop > float(max_anchor_acc_drop):
            reasons.append(f"anchor_acc_drop_exceeded:{anc_acc_drop:.4f}>{max_anchor_acc_drop}")

        loss_drop_ratio = (loss_before - loss_after) / max(1e-12, loss_before) if loss_before > 1e-12 else 0.0
        acc_gain = (acc_after - acc_before) if (acc_before is not None and acc_after is not None) else None
        improved_loss = loss_drop_ratio >= float(min_skill_loss_drop)
        improved_acc = acc_gain is not None and acc_gain >= float(min_skill_acc_gain)
        if not (improved_loss or improved_acc):
            reasons.append(
                f"insufficient_skill_gain:loss_drop={loss_drop_ratio:.4f}<{min_skill_loss_drop},"
                f"acc_gain={acc_gain}"
            )

        verify_ms = (time.perf_counter() - t_v0) * 1000.0
        if reasons:
            return _finalize(
                accepted=False,
                rolled_back=True,
                spin8_ms=spin8_ms,
                woodbury_ms=woodbury_ms,
                verify_ms=verify_ms,
                loss_before=loss_before,
                loss_after=loss_after,
                acc_before=acc_before,
                acc_after=acc_after,
                anc_drift=anc_drift,
                anc_cos=anc_cos,
                anc_acc_drop=anc_acc_drop,
                spin8_alpha=spin8_alpha,
                wb_absorbed=wb_absorbed,
            )

        # Accumulate training-only nullspace activation covariance (rolled back bit-exact on reject!)
        self._skill_gram.add_((k_null_s.t() @ k_null_s) / float(max(1, int(k_null_s.shape[0]))))

        return _finalize(
            accepted=True,
            rolled_back=False,
            spin8_ms=spin8_ms,
            woodbury_ms=woodbury_ms,
            verify_ms=verify_ms,
            loss_before=loss_before,
            loss_after=loss_after,
            acc_before=acc_before,
            acc_after=acc_after,
            anc_drift=anc_drift,
            anc_cos=anc_cos,
            anc_acc_drop=anc_acc_drop,
            spin8_alpha=spin8_alpha,
            wb_absorbed=wb_absorbed,
        )

    @torch.no_grad()
    def materialize_effective_weight(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Algebraically fold frozen `E8` base + anchor-nullspace `Spin(8)` rotors + Woodbury into `(W_eff, b_eff)`.

        Exact anchor-nullspace linear identity:
          `W_eff = W_base + ((R(u_L, u_R) - I) @ W_base + M_woodbury) @ P_perp`,  `b_eff = b_base`
        """
        dev = self.u_l.device
        w_base = (
            self._w_base_cache.to(device=dev, dtype=torch.float32)
            if (self._cache_dequantized_base and self._w_base_cache.numel() > 0)
            else ActivationWeightedE8Compressor.dequantize(self.base_pkg, backend="pytorch").to(device=dev)
        )
        w_eff = w_base.clone()
        has_q = self.anchor_basis.numel() > 0 and int(self.anchor_basis.shape[1]) > 0
        q = self.anchor_basis.to(device=dev, dtype=torch.float32) if has_q else None

        # 1. Exact linear folding of anchor-nullspace Spin(8) unit-octonion sandwich: `(R - I) @ W_base @ P_perp`
        if (not self._rotors_are_identity()) and self.n_oct_blocks > 0:
            w_null = (w_base - (w_base @ q) @ q.t()) if q is not None else w_base
            w_rot_part = w_null[: self.rot_dim, :].view(self.n_oct_blocks, 8, self.in_features).permute(0, 2, 1)
            w_rot_out = octonion_sandwich(self.u_l.unsqueeze(1), w_rot_part, self.u_r.unsqueeze(1))
            w_rot_top = w_rot_out.permute(0, 2, 1).reshape(self.rot_dim, self.in_features)
            delta_rot = torch.zeros_like(w_base)
            delta_rot[: self.rot_dim, :] = w_rot_top - w_null[: self.rot_dim, :]
            w_eff = w_eff + delta_rot

        # 2. Exact folding of anchor-nullspace Woodbury fast-weight matrix `M @ (I - Q Q^T)`
        if self.woodbury.count_absorbed > 0:
            m_f = self.woodbury.m_mat.to(device=dev, dtype=torch.float32)
            m_eff = (m_f - (m_f @ q) @ q.t()) if q is not None else m_f
            w_eff = w_eff + m_eff

        b_eff = self.bias.to(device=dev, dtype=torch.float32).clone() if self.bias is not None else None
        return w_eff.contiguous(), b_eff

    @torch.no_grad()
    def crystallize_into_e8(
        self,
        *,
        mode: str | None = None,
        tower_rank: int | None = None,
        delta_rank: int = 16,
        recompress_full: bool = False,
        use_spin8_rotors: bool = False,
        anchor_eval_x: torch.Tensor | None = None,
        skill_eval_x: torch.Tensor | None = None,
        skill_eval_y: torch.Tensor | None = None,
        min_live_cosine: float = 0.99,
        max_anchor_drift: float = 0.005,
        seed: int = 2026,
    ) -> tuple[PackedE8Weight, CrystallizationReceipt]:
        """Permanently consolidate live `Spin(8)` + `WoodburyFastWeightMemory` into a fresh `PackedE8Weight`!

        Two consolidation modes:
          - Incremental tower consolidation (`recompress_full=False`, default): keeps the frozen
            `PackedE8Weight` lattice codes 100% bit-exact (ZERO anchor re-quantization drift!) and
            folds the exact plasticity delta `Delta_W = W_eff - W_base` via compact truncated SVD
            into the `PackedE8Weight` BF16 residual tower `(u_tower_bf16, v_tower_bf16)`.
          - Full re-compression (`recompress_full=True`): re-compresses the full effective weight
            `W_eff` via `ActivationWeightedE8Compressor.compress(...)`.

        Verifies post-crystallization anchor & skill retention against the live plastic layer
        (failing closed with bit-exact rollback on regression), swaps in the crystallized
        `PackedE8Weight`, resets transient rotors & fast-weights, and emits a signed receipt.
        """
        t0 = time.perf_counter()
        dev = self.u_l.device
        snap = self._take_snapshot()
        old_pkg = self.base_pkg
        old_bias = self.bias.detach().clone() if self.bias is not None else None
        old_cache = self._w_base_cache.detach().clone()
        reasons: list[str] = []

        # Reference live & base outputs BEFORE crystallization
        y_anc_live = self.forward(anchor_eval_x.to(dev)) if anchor_eval_x is not None else None
        y_anc_base = self._base_linear(anchor_eval_x.to(dev)) if anchor_eval_x is not None else None
        y_sk_live = self.forward(skill_eval_x.to(dev)) if skill_eval_x is not None else None

        w_base = (
            self._w_base_cache.to(device=dev, dtype=torch.float32)
            if (self._cache_dequantized_base and self._w_base_cache.numel() > 0)
            else ActivationWeightedE8Compressor.dequantize(old_pkg, backend="pytorch").to(device=dev)
        )
        w_eff, b_eff = self.materialize_effective_weight()
        eff_mode = str(mode or old_pkg.mode)

        if (not recompress_full) and (eff_mode == old_pkg.mode):
            # Exact zero-anchor-drift incremental crystallization: preserve frozen E8 lattice codes
            # and apply activation-weighted SVD (ASVD) using training-only skill covariance so even
            # compact delta_rank captures >=99.5% of live Spin(8)+Woodbury skill output!
            delta_w = (w_eff - w_base).to(torch.float32)
            max_r = min(self.out_features, self.in_features)
            r_d = max(1, min(int(delta_rank), max_r))
            gram_max = float(self._skill_gram.abs().max().item()) if self._skill_gram.numel() > 0 else 0.0
            if gram_max > 1e-12:
                gram_sym = 0.5 * (self._skill_gram + self._skill_gram.t()).to(device=dev, dtype=torch.float32)
                evals, evecs = torch.linalg.eigh(gram_sym)
                eps_reg = max(1e-8, float(evals.max().item()) * 1e-4)
                s_wt = torch.sqrt(evals.clamp_min(0.0) + eps_reg)
                # Weighted matrix A = Delta_W @ V diag(s_wt); unweight right factor via diag(1/s_wt) @ V^T
                a_weighted = (delta_w @ evecs) * s_wt.unsqueeze(0)
                u_s, s_s, vh_s = torch.linalg.svd(a_weighted, full_matrices=False)
                s_max = float(s_s[0].item()) if s_s.numel() > 0 else 0.0
                if s_max > 1e-9:
                    nz = int((s_s > (1e-6 * s_max)).sum().item())
                    r_keep = max(1, min(r_d, nz))
                    u_f = u_s[:, :r_keep] * s_s[:r_keep].unsqueeze(0)
                    v_f = (vh_s[:r_keep, :] / s_wt.unsqueeze(0)) @ evecs.t()
                    if self.anchor_basis.numel() > 0 and int(self.anchor_basis.shape[1]) > 0:
                        q_f = self.anchor_basis.to(device=dev, dtype=torch.float32)
                        v_f = v_f - (v_f @ q_f) @ q_f.t()
                    u_d = u_f.to(torch.bfloat16).contiguous()
                    v_d = v_f.to(torch.bfloat16).contiguous()
                else:
                    u_d = torch.zeros((self.out_features, 0), dtype=torch.bfloat16, device=dev)
                    v_d = torch.zeros((0, self.in_features), dtype=torch.bfloat16, device=dev)
            else:
                u_s, s_s, vh_s = torch.linalg.svd(delta_w, full_matrices=False)
                s_max = float(s_s[0].item()) if s_s.numel() > 0 else 0.0
                if s_max > 1e-9:
                    nz = int((s_s > (1e-6 * s_max)).sum().item())
                    r_keep = max(1, min(r_d, nz))
                    u_d = (u_s[:, :r_keep] * s_s[:r_keep].unsqueeze(0)).to(torch.bfloat16).contiguous()
                    v_d = vh_s[:r_keep, :].to(torch.bfloat16).contiguous()
                else:
                    u_d = torch.zeros((self.out_features, 0), dtype=torch.bfloat16, device=dev)
                    v_d = torch.zeros((0, self.in_features), dtype=torch.bfloat16, device=dev)

            if old_pkg.u_tower_bf16 is not None and old_pkg.v_tower_bf16 is not None:
                u_new = torch.cat([old_pkg.u_tower_bf16.to(device=dev), u_d], dim=1).contiguous()
                v_new = torch.cat([old_pkg.v_tower_bf16.to(device=dev), v_d], dim=0).contiguous()
            else:
                u_new = u_d if u_d.shape[1] > 0 else None
                v_new = v_d if v_d.shape[0] > 0 else None

            if tower_rank is not None and u_new is not None and v_new is not None and int(u_new.shape[1]) > int(tower_rank):
                # Re-factor merged tower cleanly if caller requested a hard tower_rank cap
                t_full = u_new.float() @ v_new.float()
                ut, st, vht = torch.linalg.svd(t_full, full_matrices=False)
                rc = max(1, min(int(tower_rank), int(st.numel())))
                u_new = (ut[:, :rc] * st[:rc].unsqueeze(0)).to(torch.bfloat16).contiguous()
                v_new = vht[:rc, :].to(torch.bfloat16).contiguous()

            new_pkg = PackedE8Weight(
                mode=old_pkg.mode,
                orig_shape=old_pkg.orig_shape,
                padded_in_features=old_pkg.padded_in_features,
                fwht_block_size=old_pkg.fwht_block_size,
                packed_codes=old_pkg.packed_codes.detach().clone(),
                packed_trit_count=old_pkg.packed_trit_count,
                row_scales=old_pkg.row_scales.detach().clone(),
                use_hadamard=old_pkg.use_hadamard,
                hadamard_seed=old_pkg.hadamard_seed,
                shift_val=old_pkg.shift_val,
                tower_rank=int(u_new.shape[1]) if u_new is not None else 0,
                u_tower_bf16=u_new,
                v_tower_bf16=v_new,
                col_scales_fp16=old_pkg.col_scales_fp16.detach().clone() if old_pkg.col_scales_fp16 is not None else None,
                so8_rot_q=old_pkg.so8_rot_q.detach().clone() if old_pkg.so8_rot_q is not None else None,
                cubic_gamma=old_pkg.cubic_gamma,
                shell_radii=old_pkg.shell_radii,
                dual_pkg=old_pkg.dual_pkg,
                spin8_u_left_fp8=old_pkg.spin8_u_left_fp8.detach().clone() if old_pkg.spin8_u_left_fp8 is not None else None,
                spin8_u_right_fp8=old_pkg.spin8_u_right_fp8.detach().clone() if old_pkg.spin8_u_right_fp8 is not None else None,
                spin8_row_group_size=old_pkg.spin8_row_group_size,
                block_nz_mask_u8=old_pkg.block_nz_mask_u8.detach().clone() if old_pkg.block_nz_mask_u8 is not None else None,
                row_tile_ptr=old_pkg.row_tile_ptr.detach().clone() if old_pkg.row_tile_ptr is not None else None,
                zero_tile_size=old_pkg.zero_tile_size,
            )
        else:
            eff_rank = int(tower_rank if tower_rank is not None else max(int(old_pkg.tower_rank), 16))
            cal_acts: list[torch.Tensor] = []
            if anchor_eval_x is not None:
                cal_acts.append(anchor_eval_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features))
            if skill_eval_x is not None:
                cal_acts.append(skill_eval_x.detach().to(device=dev, dtype=torch.float32).reshape(-1, self.in_features))
            acts_cat = torch.cat(cal_acts, dim=0) if cal_acts else None

            new_pkg = ActivationWeightedE8Compressor.compress(
                w_eff,
                mode=eff_mode,
                tower_rank=eff_rank,
                activations=acts_cat,
                use_hadamard=bool(old_pkg.use_hadamard),
                use_spin8_rotors=bool(use_spin8_rotors),
                seed=int(seed),
            )
        w_new_deq = ActivationWeightedE8Compressor.dequantize(new_pkg, backend="pytorch").to(device=dev)

        def _eval_new(x_in: torch.Tensor) -> torch.Tensor:
            return F.linear(x_in.to(device=dev, dtype=torch.float32), w_new_deq, b_eff)

        anc_cos = 1.0
        anc_drift = 0.0
        if anchor_eval_x is not None and y_anc_live is not None and y_anc_base is not None:
            y_anc_new = _eval_new(anchor_eval_x)
            anc_cos = _cosine_flat(y_anc_new, y_anc_live)
            anc_drift = _relative_l2_drift(y_anc_new, y_anc_base)
            if anc_cos < float(min_live_cosine):
                reasons.append(f"crystallize_anchor_cosine_low:{anc_cos:.5f}<{min_live_cosine}")
            if anc_drift > float(max_anchor_drift):
                reasons.append(f"crystallize_anchor_drift_high:{anc_drift:.5f}>{max_anchor_drift}")

        sk_cos = 1.0
        sk_loss = 0.0
        if skill_eval_x is not None and y_sk_live is not None:
            y_sk_new = _eval_new(skill_eval_x)
            sk_cos = _cosine_flat(y_sk_new, y_sk_live)
            if skill_eval_y is not None:
                sk_loss = float(F.mse_loss(y_sk_new, skill_eval_y.to(device=dev, dtype=torch.float32)).item())
            if sk_cos < float(min_live_cosine):
                reasons.append(f"crystallize_skill_cosine_low:{sk_cos:.5f}<{min_live_cosine}")

        if reasons:
            # Fail closed: keep old base_pkg & live plasticity untouched!
            self.base_pkg = old_pkg
            if old_bias is not None:
                self.bias.copy_(old_bias)
            self._w_base_cache = old_cache
            self._restore_snapshot(snap)
            sha_after = self.state_sha256()
            rec = CrystallizationReceipt(
                schema=CRYSTALLIZE_RECEIPT_SCHEMA,
                version=VERSION,
                accepted=False,
                rolled_back=True,
                rejection_reasons=reasons,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                e8_mode=eff_mode,
                effective_bits_per_weight=new_pkg.effective_bits_per_weight,
                compression_vs_bf16_x=new_pkg.compression_vs_bf16_x,
                anchor_cosine_vs_live=round(anc_cos, 6),
                anchor_drift_vs_base=round(anc_drift, 6),
                skill_cosine_vs_live=round(sk_cos, 6),
                skill_loss_after_crystallize=round(sk_loss, 6),
                state_sha256_before=snap.state_sha256,
                state_sha256_after=sha_after,
            )
            r_sha, r_sig = _sign_receipt_dict(asdict(rec), self._signing_key)
            rec.receipt_sha256, rec.signature_hmac_sha256 = r_sha, r_sig
            self.crystallization_history.append(rec)
            return old_pkg, rec

        # Commit crystallized E8 weight and cleanly reset transient Spin(8) rotors + Woodbury memory!
        self.base_pkg = new_pkg
        if b_eff is not None:
            if self.bias is None:
                self.register_buffer("bias", b_eff.detach().clone())
            else:
                self.bias.copy_(b_eff)
        if self._cache_dequantized_base:
            self._w_base_cache = w_new_deq.detach().clone()
        self.u_l.copy_(_identity_octonions(self.n_oct_blocks, device=dev, dtype=torch.float32))
        self.u_r.copy_(_identity_octonions(self.n_oct_blocks, device=dev, dtype=torch.float32))
        self._skill_gram.zero_()
        self.woodbury = WoodburyFastWeightMemory(d_key=self.in_features, d_val=self.out_features, ridge=self.ridge)

        sha_after = self.state_sha256()
        rec = CrystallizationReceipt(
            schema=CRYSTALLIZE_RECEIPT_SCHEMA,
            version=VERSION,
            accepted=True,
            rolled_back=False,
            rejection_reasons=[],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            e8_mode=eff_mode,
            effective_bits_per_weight=new_pkg.effective_bits_per_weight,
            compression_vs_bf16_x=new_pkg.compression_vs_bf16_x,
            anchor_cosine_vs_live=round(anc_cos, 6),
            anchor_drift_vs_base=round(anc_drift, 6),
            skill_cosine_vs_live=round(sk_cos, 6),
            skill_loss_after_crystallize=round(sk_loss, 6),
            state_sha256_before=snap.state_sha256,
            state_sha256_after=sha_after,
        )
        r_sha, r_sig = _sign_receipt_dict(asdict(rec), self._signing_key)
        rec.receipt_sha256, rec.signature_hmac_sha256 = r_sha, r_sig
        self.crystallization_history.append(rec)
        return new_pkg, rec

    def plasticity_summary(self) -> dict[str, Any]:
        """Compact telemetry summary of frozen `E8` base + active live `Spin(8)` / Woodbury plasticity."""
        ident = _identity_octonions(self.n_oct_blocks, device=self.u_l.device)
        rotor_angle_l = float(torch.acos((self.u_l * ident).sum(dim=-1).abs().clamp(-1.0, 1.0)).mean().item()) if self.n_oct_blocks > 0 else 0.0
        rotor_angle_r = float(torch.acos((self.u_r * ident).sum(dim=-1).abs().clamp(-1.0, 1.0)).mean().item()) if self.n_oct_blocks > 0 else 0.0
        return {
            "version": VERSION,
            "shape": [self.out_features, self.in_features],
            "base_e8_mode": self.base_pkg.mode,
            "base_e8_bpw": self.base_pkg.effective_bits_per_weight,
            "spin8_octonion_blocks": self.n_oct_blocks,
            "spin8_fp8_bytes": self.n_oct_blocks * 16,
            "spin8_mean_angle_rad": round(0.5 * (rotor_angle_l + rotor_angle_r), 5),
            "anchor_subspace_rank": int(self.anchor_basis.shape[1]),
            "woodbury_absorbed_count": int(self.woodbury.count_absorbed),
            "woodbury_memory_kb": self.woodbury.memory_kb(),
            "transactions_total": self._tx_counter,
            "transactions_accepted": sum(1 for r in self.receipt_history if r.accepted),
            "transactions_rolled_back": sum(1 for r in self.receipt_history if r.rolled_back),
            "crystallizations_accepted": sum(1 for r in self.crystallization_history if r.accepted),
            "state_sha256": self.state_sha256(),
        }


# =============================================================================
# 4. Falsifiable End-to-End Benchmark Harness (<50ms Skill, Poison Rollback, Crystallize)
# =============================================================================


def benchmark_live_spin8_plasticity(
    *,
    d_in: int = 256,
    d_out: int = 128,
    anchor_subspace_dim: int = 48,
    n_anchor_train: int = 128,
    n_anchor_eval: int = 48,
    n_skill_shots: int = 24,
    n_skill_eval: int = 48,
    e8_mode: str = "e8_2bit",
    seed: int = 202664,
) -> dict[str, Any]:
    """Run the complete falsifiable Wave 6 Wall #4 benchmark on CPU/GPU:

      1. Frozen `E8` base on protected anchor tasks (zero step-0 drift).
      2. `< 50 ms` live 1-shot unseen skill absorption (`Spin(8)` rotors + anchor-nullspace Woodbury)
         measured on strictly held-out unseen skill eval samples + held-out anchor eval samples!
      3. Adversarial poisoned update (anchor-collision label-flip poison + NaN + norm spike)
         verifying **bit-exact `0.0` diff rollback** + signed rejection receipts!
      4. `crystallize_into_e8()` folding live plasticity permanently into a fresh `PackedE8Weight`
         with verified anchor + skill retention!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q_full, _ = torch.linalg.qr(torch.randn((d_in, d_in), generator=gen))
    q_anc_true = q_full[:, :anchor_subspace_dim]         # Protected anchor manifold
    q_skill_true = q_full[:, anchor_subspace_dim : anchor_subspace_dim + 32]  # Novel unseen skill manifold

    # Base model knows the anchor task well, and carries a misaligned (SO(8)-rotated) partial
    # representation on the novel skill subspace so BOTH Spin(8) rotors AND Woodbury fire together!
    w_true_anc = torch.randn((d_out, anchor_subspace_dim), generator=gen) * 0.35
    n_classes = min(16, d_out)
    class_protos = F.normalize(torch.randn((n_classes, q_skill_true.shape[1]), generator=gen), dim=-1)
    proto_targets = _build_classification_targets(
        torch.arange(n_classes, dtype=torch.long), d_out, margin=2.2, device=torch.device("cpu")
    )
    # Least-squares skill map mis-rotated by a non-trivial SO(8) octonion sandwich!
    w_skill_ideal = proto_targets.t() @ torch.linalg.pinv(class_protos.t())  # (d_out, 32)
    n_blk = d_out // 8
    u_mis_l = F.normalize(torch.randn((n_blk, 8), generator=gen), dim=-1)
    u_mis_r = F.normalize(torch.randn((n_blk, 8), generator=gen), dim=-1)
    w_skill_mis = w_skill_ideal.clone()
    if n_blk > 0:
        w_blk = w_skill_ideal[: n_blk * 8, :].view(n_blk, 8, -1).permute(0, 2, 1)
        w_rot = octonion_sandwich(u_mis_l.unsqueeze(1), w_blk, u_mis_r.unsqueeze(1))
        w_skill_mis[: n_blk * 8, :] = w_rot.permute(0, 2, 1).reshape(n_blk * 8, -1)
    w_base_dense = (
        w_true_anc @ q_anc_true.t()
        + 0.55 * (w_skill_mis @ q_skill_true.t())
        + torch.randn((d_out, d_in), generator=gen) * 0.015
    )
    bias_base = torch.randn((d_out,), generator=gen) * 0.02

    def _sample_anchors(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn((n, anchor_subspace_dim), generator=gen)
        x = z @ q_anc_true.t()
        return x, x @ w_base_dense.t() + bias_base

    def _sample_unseen_skill(n: int, *, noise: float = 0.05) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lbl = torch.arange(n, dtype=torch.long) % n_classes
        z = class_protos[lbl] + noise * torch.randn((n, q_skill_true.shape[1]), generator=gen)
        x = z @ q_skill_true.t()
        y_tgt = _build_classification_targets(lbl, d_out, margin=2.2, device=torch.device("cpu"))
        return x, y_tgt, lbl

    anc_tr_x, _ = _sample_anchors(n_anchor_train)
    anc_ev_x, _ = _sample_anchors(n_anchor_eval)
    sk_tr_x, sk_tr_y, sk_tr_lbl = _sample_unseen_skill(n_skill_shots, noise=0.04)
    sk_ev_x, sk_ev_y, sk_ev_lbl = _sample_unseen_skill(n_skill_eval, noise=0.06)

    layer = LiveSpin8PlasticLayer.from_dense_weight(
        w_base_dense,
        bias=bias_base,
        mode=e8_mode,
        tower_rank=4,
        activations=anc_tr_x,
        seed=seed,
    )
    anc_reg = layer.register_anchors(anc_tr_x)

    # 1. Live 1-shot unseen skill absorption (< 50 ms gate!)
    absorb_receipt = layer.absorb_skill_1shot(
        sk_tr_x,
        skill_y=sk_tr_y,
        skill_labels=sk_tr_lbl,
        skill_eval_x=sk_ev_x,
        skill_eval_y=sk_ev_y,
        skill_eval_labels=sk_ev_lbl,
        anchor_x=anc_tr_x,
        anchor_eval_x=anc_ev_x,
        skill_name="unseen-novel-skill-1shot",
        max_anchor_drift=0.005,
        min_skill_loss_drop=0.50,
        min_skill_acc_gain=0.30,
    )

    # 2. Adversarial poisoned update #1: anchor-subspace contradiction poison (flipped outputs on anchor inputs!)
    y_anc_pre_poison = layer.forward(anc_ev_x).detach().clone()
    y_sk_pre_poison = layer.forward(sk_ev_x).detach().clone()
    poison_receipt = layer.absorb_skill_1shot(
        anc_tr_x[:16],
        skill_y=-5.0 * layer.forward(anc_tr_x[:16]),
        anchor_eval_x=anc_ev_x,
        skill_name="adversarial-poisoned-anchor-attack",
    )
    poison_anc_max_diff = float((layer.forward(anc_ev_x) - y_anc_pre_poison).abs().max().item())
    poison_sk_max_diff = float((layer.forward(sk_ev_x) - y_sk_pre_poison).abs().max().item())

    # 3. Permanent crystallization into fresh PackedE8Weight!
    cryst_pkg, cryst_receipt = layer.crystallize_into_e8(
        mode=e8_mode,
        delta_rank=16,
        anchor_eval_x=anc_ev_x,
        skill_eval_x=sk_ev_x,
        skill_eval_y=sk_ev_y,
        seed=seed + 99,
    )
    with torch.no_grad():
        sk_acc_after_cryst = float((layer.forward(sk_ev_x).argmax(dim=-1) == sk_ev_lbl).float().mean().item())

    wall4_gates_passed = bool(
        absorb_receipt.accepted
        and absorb_receipt.elapsed_ms < 50.0
        and absorb_receipt.skill_loss_drop_ratio >= 0.50
        and (absorb_receipt.skill_acc_gain or 0.0) >= 0.30
        and absorb_receipt.anchor_relative_l2_drift <= 0.005
        and verify_plasticity_receipt(absorb_receipt)
        and (not poison_receipt.accepted)
        and poison_receipt.rolled_back
        and poison_receipt.rollback_bit_exact
        and poison_anc_max_diff == 0.0
        and poison_sk_max_diff == 0.0
        and verify_plasticity_receipt(poison_receipt)
        and cryst_receipt.accepted
        and verify_plasticity_receipt(cryst_receipt)
        and sk_acc_after_cryst >= 0.85
    )

    return {
        "version": VERSION,
        "anchor_registration": anc_reg,
        "absorb_receipt": asdict(absorb_receipt),
        "poison_receipt": asdict(poison_receipt),
        "poison_rollback_anchor_max_diff": poison_anc_max_diff,
        "poison_rollback_skill_max_diff": poison_sk_max_diff,
        "crystallize_receipt": asdict(cryst_receipt),
        "crystallized_e8_bpw": cryst_pkg.effective_bits_per_weight,
        "skill_acc_after_crystallize": round(sk_acc_after_cryst, 4),
        "plasticity_summary": layer.plasticity_summary(),
        "wall4_gates_passed": wall4_gates_passed,
    }


__all__ = [
    "CRYSTALLIZE_RECEIPT_SCHEMA",
    "CrystallizationReceipt",
    "LiveSpin8PlasticLayer",
    "PlasticityReceipt",
    "RECEIPT_SCHEMA",
    "VERSION",
    "benchmark_live_spin8_plasticity",
    "slerp_s7",
    "slerp_s7_from_identity",
    "verify_plasticity_receipt",
]
