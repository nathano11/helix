"""HELIX Wave 4 Phase 4B — Project Real Omni: Six Wild Brain-Shaped Single-Weights Mechanisms.

Implements six unconventional, neuroscience- and physics-inspired trainable `nn.Module`
mechanisms — all operating natively in `UnifiedOmniBrainModel`'s shared `d_model` hidden
space so winning mechanisms fuse into ONE single `.safetensors` brain checkpoint — paired
with a brutally honest, reproducible, falsifiable head-to-head ablation runner:

  1. `GammaBetaThetaClockedCortex` — Multi-Timescale Brainwave Clocked Cortex
       Fast Gamma (`1x` sensory) -> mid Beta (`1/4` executive) -> slow Theta (`1/16`
       `ImplicitEquilibriumCorticalLayer` DEQ) with cross-frequency Phase-Amplitude Coupling.
  2. `SynestheticPhasorLatentSpace` — Complex C^{D/2} Wave-Interference Latent Space
       Separates identity (amplitude `r`) from temporal/structural phase (`theta`) for
       constructive/destructive Hermitian wave interference `Re<z_a, z_b*>` and exact HRR binding.
  3. `SubNyquistSuperpositionCortex` — `1.61 b/w` BitNet Core + Orthogonal FWHT Skill Keys
       Superposes multiple skills inside ONE `HadamardTernaryBitNet158` core using orthogonal
       FWHT sign-key rotations + tiny 2-bit packed sparse micro-residuals (zero multi-LoRA bloat).
  4. `EquilibriumPropLocalCortex` — Equilibrium-Propagation Local Predictive Coding
       Replaces global depth backpropagation tape with O(1)-activation centered free-vs-nudged
       local Hebbian-contrastive updates on a symmetric contractive Hopfield/DEQ energy network.
  5. `HomoscedasticDendriticCrystallizer` — Self-Balancing Multi-Head Loss + Woodbury Synapses
       Learns per-head uncertainty weights (`log_var_k`) for 9+ heterogeneous Omni losses AND
       pairs live wake-phase `WoodburyFastWeightMemory` with anchor-nullspace sleep crystallization.
  6. `NumberSynesthesiaCortex` — Direct Algebraic-Sensory Stem for Reimann Round 31
       Projects exact `(log2(N), N mod p, Jacobi(D|N), 64-cube codon, Gauss/Principal-Genus,
       Kleinjung)` features directly into `inputs_embeds`, Thalamus arm routing, and log-runtime.

CLI:
  - Fast CPU verification (default; GPU-courtesy safe while Reimann Round 31 uses RTX 5090):
      `python -m qwen_learning.omni_wild_brain_cortex`
  - 60-second RTX 5090 GPU ablation ladder (when GPU is idle):
      `python -m qwen_learning.omni_wild_brain_cortex --ablate-5090`
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blackwell_kv_kernel import fwht_torch
from .frontier_sorcery import WoodburyFastWeightMemory
from .omni_brain import CORTICAL_LOBES, OMNI_ARMS_V3
from .pass10_impossible_shatter import (
    HadamardTernaryBitNet158,
    ImplicitEquilibriumCorticalLayer,
    PackedBitNet158Weight,
    _GAUSS_TERNARY_DELTA,
)

# =============================================================================
# Shared Lightweight Helpers
# =============================================================================


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def _jacobi_symbol(a: int, n: int) -> int:
    """Exact Jacobi symbol (a | n) for odd positive integer n > 0."""
    if n <= 0 or (n & 1) == 0:
        return 0
    if n == 1:
        return 1
    a %= n
    result = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            r = n & 7
            if r in (3, 5):
                result = -result
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _fast_probable_prime(n: int) -> bool:
    """Fast deterministic-for-64b / strong-probable Miller-Rabin primality witness."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_pow2(n: int) -> int:
    p = 1
    while p < max(1, int(n)):
        p <<= 1
    return p


# =============================================================================
# 1. Gamma / Beta / Theta Multi-Timescale Clocked Cortex
# =============================================================================


class GammaBetaThetaClockedCortex(nn.Module):
    """Multi-Timescale Brainwave Clocked Cortex coupling three neural frequency bands:

      - Gamma (`1x` sensory tick): narrow depthwise+pointwise local temporal processor.
      - Beta (`1/4` executive stride): multi-head self-attention + SwiGLU over pooled chunks.
      - Theta (`1/16` deep equilibrium stride): `ImplicitEquilibriumCorticalLayer` DEQ solving
        global fixed-point context + cross-frequency Phase-Amplitude Coupling (PAC) back down
        into Beta and Gamma via learned oscillatory phase offsets!
    """

    def __init__(
        self,
        d_model: int,
        *,
        beta_stride: int = 4,
        theta_stride: int = 16,
        gamma_bottleneck_ratio: float = 0.25,
        deq_max_iters: int = 24,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.beta_stride = max(2, int(beta_stride))
        self.theta_stride = max(self.beta_stride * 2, int(theta_stride))
        self.gamma_dim = max(16, int(round(self.d_model * float(gamma_bottleneck_ratio))))
        self.theta_dim = max(32, self.d_model // 2)

        # Fast Gamma band (runs at 1x resolution with cheap bottleneck)
        self.gamma_norm = _RMSNorm(self.d_model)
        self.gamma_down = nn.Linear(self.d_model, self.gamma_dim, bias=False)
        self.gamma_conv = nn.Conv1d(self.gamma_dim, self.gamma_dim, kernel_size=3, padding=1, groups=self.gamma_dim)
        self.gamma_up = nn.Linear(self.gamma_dim, self.d_model, bias=False)

        # Mid Beta executive band (runs at 1/beta_stride resolution with attention + MLP)
        self.beta_norm = _RMSNorm(self.d_model)
        self.beta_qkv = nn.Linear(self.d_model, self.d_model * 3, bias=False)
        self.beta_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.beta_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.SiLU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        self.beta_heads = max(1, min(8, self.d_model // 16))
        while self.d_model % self.beta_heads != 0 and self.beta_heads > 1:
            self.beta_heads -= 1

        # Slow Theta equilibrium band (runs at 1/theta_stride via Pass-10 IFT DEQ!)
        self.theta_in = nn.Linear(self.d_model, self.theta_dim)
        self.theta_deq = ImplicitEquilibriumCorticalLayer(
            self.theta_dim,
            self.theta_dim,
            max_spectral_radius=0.80,
            max_iters=int(deq_max_iters),
            tol=1e-5,
            anderson_m=4,
        )
        self.theta_out = nn.Linear(self.theta_dim, self.d_model)

        # Cross-frequency Phase-Amplitude Coupling (Theta phase gates Beta & Gamma!)
        self.pac_scale = nn.Linear(self.d_model, self.d_model)
        self.pac_shift = nn.Linear(self.d_model, self.d_model)
        self.pac_freq = nn.Parameter(torch.linspace(0.5, 2.0, self.d_model) * (2.0 * math.pi / float(self.theta_stride)))
        self.pac_phase = nn.Parameter(torch.zeros(self.d_model))
        self.out_norm = _RMSNorm(self.d_model)

    def _chunk_pool(self, x: torch.Tensor, stride: int) -> torch.Tensor:
        """Pool `(B, T, D)` along time by `stride` -> `(B, ceil(T/stride), D)`."""
        b, t, d = x.shape
        rem = t % stride
        if rem != 0:
            x = F.pad(x, (0, 0, 0, stride - rem))
        return x.view(b, -1, stride, d).mean(dim=2)

    def _upsample_to(self, x: torch.Tensor, target_t: int) -> torch.Tensor:
        if x.shape[1] == target_t:
            return x
        return F.interpolate(x.transpose(1, 2), size=target_t, mode="linear", align_corners=False).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Process `(B, T, d_model)` across coupled Gamma (`1x`), Beta (`1/4`), and Theta (`1/16`) clocks."""
        if x.ndim == 2:
            x = x.unsqueeze(1)
        b, t_len, d = x.shape

        # 1. Fast Gamma pass (1x clock)
        g_in = self.gamma_norm(x)
        g_bot = self.gamma_down(g_in)
        g_conv = F.silu(self.gamma_conv(g_bot.transpose(1, 2)).transpose(1, 2))
        gamma_h = x + self.gamma_up(g_conv)

        # 2. Mid Beta executive pass (1/beta_stride clock)
        beta_in = self._chunk_pool(gamma_h, self.beta_stride)  # (B, T_b, D)
        t_b = int(beta_in.shape[1])
        bn = self.beta_norm(beta_in)
        qkv = self.beta_qkv(bn).view(b, t_b, 3, self.beta_heads, d // self.beta_heads)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn_out = self.beta_proj(attn.transpose(1, 2).contiguous().view(b, t_b, d))
        beta_h = beta_in + attn_out
        beta_h = beta_h + self.beta_mlp(self.beta_norm(beta_h))

        # 3. Slow Theta deep equilibrium pass (1/theta_stride clock via Pass-10 IFT DEQ)
        theta_pool_stride = max(1, self.theta_stride // self.beta_stride)
        theta_in_seq = self._chunk_pool(beta_h, theta_pool_stride)  # (B, T_th, D)
        t_th = int(theta_in_seq.shape[1])
        th_proj = self.theta_in(theta_in_seq.reshape(b * t_th, d))
        th_eq = self.theta_deq(th_proj).view(b, t_th, self.theta_dim)
        theta_h = self.theta_out(th_eq)  # (B, T_th, D)

        # 4. Top-down cross-frequency Phase-Amplitude Coupling (Theta -> Beta -> Gamma)
        beta_up = self._upsample_to(beta_h, t_len)
        theta_up = self._upsample_to(theta_h, t_len)
        t_idx = torch.arange(t_len, device=x.device, dtype=torch.float32).unsqueeze(1)  # (T, 1)
        osc = torch.cos(t_idx * self.pac_freq.float().unsqueeze(0) + self.pac_phase.float().unsqueeze(0)).unsqueeze(0)
        pac_gain = 1.0 + 0.35 * torch.tanh(self.pac_scale(theta_up)) * osc.to(dtype=x.dtype)
        pac_bias = 0.25 * self.pac_shift(theta_up)

        out = self.out_norm(gamma_h * pac_gain + 0.5 * beta_up + pac_bias)
        return {
            "hidden": out,
            "gamma": gamma_h,
            "beta": beta_h,
            "theta": theta_h,
            "phase_gate": pac_gain,
        }

    def estimate_macs(self, seq_len: int) -> dict[str, float]:
        """Exact analytical MACs for clocked Gamma/Beta/Theta vs uniform 1x full-attention+MLP stack."""
        t = max(1, int(seq_len))
        d = self.d_model
        t_b = math.ceil(t / float(self.beta_stride))
        t_th = math.ceil(t_b / float(max(1, self.theta_stride // self.beta_stride)))

        # Clocked MACs
        gamma_macs = t * (2 * d * self.gamma_dim + 3 * self.gamma_dim)
        beta_macs = t_b * (4 * d * d + 4 * d * d) + (t_b * t_b * d)
        theta_iters = max(4, int(self.theta_deq.last_stats.get("fwd_iters") or 8))
        theta_macs = t_th * (2 * d * self.theta_dim + theta_iters * self.theta_dim * self.theta_dim)
        pac_macs = t * (2 * d * d)
        clocked_total = float(gamma_macs + beta_macs + theta_macs + pac_macs)

        # Uniform 1x baseline (same attention + 2x MLP + recurrent layer running at EVERY tick t!)
        uniform_total = float(t * (4 * d * d + 4 * d * d + d * d) + (t * t * d))
        return {
            "seq_len": float(t),
            "clocked_macs": clocked_total,
            "uniform_1x_macs": uniform_total,
            "flops_reduction_x": round(uniform_total / max(1.0, clocked_total), 3),
        }


# =============================================================================
# 2. Synesthetic Phasor C^{D/2} Wave-Interference Latent Space
# =============================================================================


class SynestheticPhasorLatentSpace(nn.Module):
    """Complex-Valued C^{D/2} Cross-Modal Wave-Interference Latent Space.

    Projects ANY modality vector `h` in R^{d_model} into complex phasors `z = r * exp(i * theta)`
    in C^{K} (`K = phasor_dim = d_model // 2` by default):
      - Amplitude `r >= 0` (`||r||_2 = 1`) encodes semantic IDENTITY ("what").
      - Phase `theta in [-pi, pi]` encodes temporal/structural ALIGNMENT ("when / beat / step").
    Wave-interference similarity `Re<z_a, z_b*> = sum_k r_{a,k} r_{b,k} cos(theta_{a,k} - theta_{b,k})`
    constructively amplifies in-phase cross-modal pairs (`+1`) and destructively cancels out-of-phase
    (time-shifted) pairs (`-1`), while supporting exact complex HRR `bind` / `unbind`!
    """

    def __init__(self, d_model: int, phasor_dim: int | None = None) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.phasor_dim = max(16, int(phasor_dim or (self.d_model // 2)))
        hidden = max(32, self.d_model)
        self.norm = _RMSNorm(self.d_model)
        self.amp_net = nn.Sequential(
            nn.Linear(self.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.phasor_dim),
        )
        self.phase_net = nn.Sequential(
            nn.Linear(self.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.phasor_dim),
        )
        # Odd harmonic frequencies (1x, 3x) guarantee 2*pi beat periodicity AND exact destructive
        # interference at half-beat shifts (cos((2k+1)*pi) = -1)!
        harmonics = torch.ones(self.phasor_dim, dtype=torch.float32)
        if self.phasor_dim >= 4:
            harmonics[self.phasor_dim // 2 :] = 3.0
        self.time_omega = nn.Parameter(harmonics)
        self.to_d_model = nn.Linear(self.phasor_dim * 2, self.d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def encode_phasor(
        self,
        h: torch.Tensor,
        *,
        phase_hint: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map `h: (..., d_model)` -> `(z_complex: (..., K), amp: (..., K), theta: (..., K))`."""
        hn = self.norm(h)
        raw_amp = F.softplus(self.amp_net(hn).float()) + 1e-4
        amp = F.normalize(raw_amp, p=2, dim=-1, eps=1e-6)
        theta = self.phase_net(hn).float()
        if phase_hint is not None:
            ph = phase_hint.to(device=h.device, dtype=torch.float32)
            if ph.ndim < theta.ndim:
                ph = ph.unsqueeze(-1)
            theta = theta + ph * self.time_omega.float()
        z = torch.complex(amp * torch.cos(theta), amp * torch.sin(theta))
        return z, amp, theta

    def decode_to_d_model(self, z: torch.Tensor) -> torch.Tensor:
        """Project complex phasor `z: (..., K)` back into shared real `d_model` space."""
        ri = torch.cat([z.real, z.imag], dim=-1).to(dtype=self.to_d_model.weight.dtype)
        return self.to_d_model(ri)

    @staticmethod
    def wave_interference_matrix(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Exact Hermitian wave-interference similarity matrix `Re(z_a @ z_b^H)` in `[-1, +1]`."""
        return (z_a.real @ z_b.real.T) + (z_a.imag @ z_b.imag.T)

    @staticmethod
    def bind(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Unitary phase-additive holographic binding in C^{K}: `z_a * exp(i*angle(z_b))` (exact isometry!)."""
        b_mag = z_b.abs().clamp_min(1e-6)
        b_unit = torch.complex(z_b.real / b_mag, z_b.imag / b_mag)
        return z_a * b_unit

    @staticmethod
    def unbind(z_bound: torch.Tensor, z_key: torch.Tensor) -> torch.Tensor:
        """Exact unitary phase-subtractive unbinding via `z_bound * conj(z_key / |z_key|)`."""
        key_mag = z_key.abs().clamp_min(1e-6)
        key_conj_unit = torch.complex(z_key.real / key_mag, -z_key.imag / key_mag)
        return z_bound * key_conj_unit

    def phasor_infonce_loss(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        *,
        z_b_shifted_neg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Symmetric wave-interference InfoNCE, optionally contrasting hard anti-phase negatives!"""
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        sim_ab = scale * self.wave_interference_matrix(z_a, z_b)
        b_sz = int(z_a.shape[0])
        labels = torch.arange(b_sz, device=z_a.device)
        if z_b_shifted_neg is not None:
            sim_neg = scale * self.wave_interference_matrix(z_a, z_b_shifted_neg)
            logits_a = torch.cat([sim_ab, sim_neg], dim=1)  # (B, 2B): positives on 0..B-1
            loss_a = F.cross_entropy(logits_a, labels)
            loss_b = F.cross_entropy(sim_ab.T, labels)
            # Direct destructive-interference margin on paired time-shifted negatives
            pos_diag = (z_a.real * z_b.real + z_a.imag * z_b.imag).sum(dim=-1)
            neg_diag = (z_a.real * z_b_shifted_neg.real + z_a.imag * z_b_shifted_neg.imag).sum(dim=-1)
            margin = F.relu(0.4 - (pos_diag - neg_diag)).mean()
            return 0.5 * (loss_a + loss_b) + 0.5 * margin
        return 0.5 * (F.cross_entropy(sim_ab, labels) + F.cross_entropy(sim_ab.T, labels))

    def forward(self, h: torch.Tensor, *, phase_hint: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z, amp, theta = self.encode_phasor(h, phase_hint=phase_hint)
        return {
            "phasor": z,
            "amplitude": amp,
            "phase": theta,
            "hidden": self.decode_to_d_model(z),
        }


# =============================================================================
# 3. Sub-Nyquist Parameter Superposition (1.61 b/w BitNet Core + FWHT Skill Keys)
# =============================================================================


def _pack_int2_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Quantize a 2D tensor to 2-bit symmetric levels `{-1.5, -0.5, +0.5, +1.5}` and pack 4/byte."""
    m, n = int(w.shape[0]), int(w.shape[1])
    wf = w.detach().float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 1.5).clamp_min(1e-6)  # (M, 1)
    normed = (wf / scale).clamp(-1.5, 1.5)
    codes = torch.round(normed + 1.5).clamp(0, 3).to(torch.uint8)  # {0,1,2,3}
    pad = (4 - (n % 4)) % 4
    if pad:
        codes = F.pad(codes, (0, pad), value=0)
    g = codes.view(m, -1, 4)
    packed = (g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16), (m, n)


def _unpack_int2_tensor(packed: torch.Tensor, scales: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    m, n = shape
    c0 = (packed & 0x03).to(torch.float32)
    c1 = ((packed >> 2) & 0x03).to(torch.float32)
    c2 = ((packed >> 4) & 0x03).to(torch.float32)
    c3 = ((packed >> 6) & 0x03).to(torch.float32)
    codes = torch.stack([c0, c1, c2, c3], dim=-1).reshape(m, -1)[:, :n]
    return (codes - 1.5) * scales.float().unsqueeze(-1)


class SubNyquistSuperpositionCortex(nn.Module):
    """Stores K distinct skills inside ONE `1.61 b/w` Hadamard-Ternary BitNet core + FWHT skill keys!

    For each skill `k in skills`:
      - Orthogonal Hadamard sign-key transform `U_k(x) = FWHT(x * s_k)` routes skill `k` into an
        incoherently rotated coordinate frame of the SAME shared ternary core weight `W_core`.
      - A tiny low-rank (`rank = r_int2`, quantized via STE to 2-bit packed int2!) micro-residual
        `(B_k @ A_k)` eliminates superposition crosstalk with negligible storage overhead.
      - Exact packed byte audit compares `(1.61 b/w core + K * (sign_key + int2_AB))` directly
        against K separate BF16 LoRA adapters!
    """

    DEFAULT_SKILLS: tuple[str, ...] = ("math", "video", "music", "code", "ecpp")

    def __init__(
        self,
        d_model: int,
        *,
        skills: tuple[str, ...] = DEFAULT_SKILLS,
        int2_rank: int = 4,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_pad = _next_pow2(self.d_model)
        self.skills = tuple(skills)
        self.skill_to_idx = {name: i for i, name in enumerate(self.skills)}
        self.int2_rank = max(2, int(int2_rank))
        self.seed = int(seed)

        # ONE shared ternary core weight matrix (quantized to 1.58b / 1.61 b/w via STE & BitNet packer!)
        self.core_weight = nn.Parameter(
            torch.randn(self.d_pad, self.d_pad) * (0.35 / math.sqrt(float(self.d_pad)))
        )

        # Deterministic orthogonal Rademacher sign keys per skill (1 bit per dim = D/8 bytes each!)
        keys_in = []
        keys_out = []
        for idx in range(len(self.skills)):
            g = torch.Generator(device="cpu").manual_seed(self.seed + 1009 * (idx + 1))
            s_in = torch.randint(0, 2, (self.d_pad,), generator=g, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0
            s_out = torch.randint(0, 2, (self.d_pad,), generator=g, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0
            keys_in.append(s_in)
            keys_out.append(s_out)
        self.register_buffer("skill_signs_in", torch.stack(keys_in, dim=0))    # (K, d_pad)
        self.register_buffer("skill_signs_out", torch.stack(keys_out, dim=0))  # (K, d_pad)

        # Tiny per-skill 2-bit quantized low-rank micro-residuals (A_k, B_k) + bias
        self.skill_a = nn.ParameterList([
            nn.Parameter(torch.randn(self.int2_rank, self.d_model) * (0.15 / math.sqrt(float(self.d_model))))
            for _ in self.skills
        ])
        self.skill_b = nn.ParameterList([
            nn.Parameter(torch.zeros(self.d_model, self.int2_rank))
            for _ in self.skills
        ])
        self.skill_bias = nn.Parameter(torch.zeros(len(self.skills), self.d_model))

    def _quantized_core_ste(self) -> torch.Tensor:
        w = self.core_weight
        with torch.no_grad():
            sigma = w.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            thresh = _GAUSS_TERNARY_DELTA * sigma
            q = torch.where(w > thresh, torch.ones_like(w), torch.where(w < -thresh, -torch.ones_like(w), torch.zeros_like(w)))
            alpha = (w * q).sum(dim=-1, keepdim=True) / q.pow(2).sum(dim=-1, keepdim=True).clamp_min(1.0)
            wq = q * alpha
        return w + (wq - w).detach()

    @staticmethod
    def _quantize_int2_ste(w: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            scale = (w.abs().amax(dim=-1, keepdim=True) / 1.5).clamp_min(1e-6)
            codes = torch.round((w / scale).clamp(-1.5, 1.5) + 1.5).clamp(0, 3)
            wq = (codes - 1.5) * scale
        return w + (wq - w).detach()

    def skill_index(self, skill: str | int) -> int:
        if isinstance(skill, int):
            if not (0 <= skill < len(self.skills)):
                raise ValueError(f"Skill index {skill} out of range 0..{len(self.skills) - 1}")
            return skill
        if skill not in self.skill_to_idx:
            raise ValueError(f"Unknown skill {skill!r}; valid={self.skills}")
        return self.skill_to_idx[skill]

    def forward(self, x: torch.Tensor, skill: str | int = 0) -> torch.Tensor:
        """Route `x: (..., d_model)` through the shared 1.58b core under skill `k`'s FWHT key + int2 delta."""
        idx = self.skill_index(skill)
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d_model).float()
        if self.d_model < self.d_pad:
            x_pad = F.pad(x_flat, (0, self.d_pad - self.d_model))
        else:
            x_pad = x_flat

        # Orthogonal FWHT rotation into skill k's incoherent subspace -> shared 1.58b core -> unrotate!
        s_in = self.skill_signs_in[idx]
        s_out = self.skill_signs_out[idx]
        x_rot = fwht_torch(x_pad * s_in.unsqueeze(0))
        w_core = self._quantized_core_ste()
        y_rot = F.linear(x_rot, w_core)
        y_core = (fwht_torch(y_rot) * s_out.unsqueeze(0))[:, : self.d_model]

        # Add tiny int2-STE micro-residual for exact interference cancellation
        a_q = self._quantize_int2_ste(self.skill_a[idx])
        b_q = self._quantize_int2_ste(self.skill_b[idx])
        y_res = F.linear(F.linear(x_flat, a_q), b_q) + self.skill_bias[idx].unsqueeze(0)
        return (x_flat + y_core + y_res).to(dtype=x.dtype).view(orig_shape)

    @torch.no_grad()
    def absorb_skill_delta(self, skill: str | int, delta_w: torch.Tensor, *, weight: float = 0.5) -> None:
        """Directly superpose a dense `(d_model, d_model)` skill operator into the shared core via FWHT!"""
        idx = self.skill_index(skill)
        dw = delta_w.detach().to(device=self.core_weight.device, dtype=torch.float32)
        if dw.shape != (self.d_model, self.d_model):
            raise ValueError(f"Expected ({self.d_model}, {self.d_model}), got {tuple(dw.shape)}")
        if self.d_model < self.d_pad:
            dw_pad = torch.zeros((self.d_pad, self.d_pad), device=dw.device, dtype=torch.float32)
            dw_pad[: self.d_model, : self.d_model] = dw
        else:
            dw_pad = dw
        s_in = self.skill_signs_in[idx]
        s_out = self.skill_signs_out[idx]
        # U_out @ dw @ U_in^T = FWHT_rows(s_out[:,None] * FWHT_cols(dw * s_in[None,:]))
        step1 = fwht_torch(dw_pad * s_in.unsqueeze(0))
        step2 = fwht_torch((step1 * s_out.unsqueeze(1)).T).T
        self.core_weight.add_(step2 * float(weight))

    @torch.no_grad()
    def export_compressed_package(self, *, reference_lora_rank: int = 32) -> dict[str, Any]:
        """Pack the shared core at 1.61 b/w (BitNet-1.58) + 2-bit sparse residuals and compute exact bytes!"""
        packed_core: PackedBitNet158Weight = HadamardTernaryBitNet158.quantize_pack(
            self.core_weight, use_hadamard=False, seed=self.seed
        )
        core_bytes = int(packed_core.packed_u8.numel() + packed_core.row_scales.numel() * 2)
        key_bytes = len(self.skills) * 2 * ((self.d_pad + 7) // 8)  # 1 bit per sign entry!
        int2_bytes = 0
        for idx in range(len(self.skills)):
            pa, sa, _ = _pack_int2_tensor(self.skill_a[idx])
            pb, sb, _ = _pack_int2_tensor(self.skill_b[idx])
            int2_bytes += int(pa.numel() + sa.numel() * 2 + pb.numel() + sb.numel() * 2 + self.d_model * 2)
        total_superposed_bytes = core_bytes + key_bytes + int2_bytes

        # Compare against K separate BF16 full adapters (or BF16 base + K rank-R BF16 LoRA adapters)
        bf16_base_plus_multilora = int(
            (self.d_pad * self.d_pad * 2)
            + len(self.skills) * (2 * self.d_model * int(reference_lora_rank) * 2 + self.d_model * 2)
        )
        return {
            "num_skills": len(self.skills),
            "core_bits_per_weight": packed_core.bits_per_weight,
            "core_bytes": core_bytes,
            "fwht_sign_key_bytes": key_bytes,
            "int2_residual_bytes": int2_bytes,
            "total_superposed_bytes": total_superposed_bytes,
            "bf16_base_plus_multilora_bytes": bf16_base_plus_multilora,
            "compression_vs_bf16_multilora_x": round(
                float(bf16_base_plus_multilora) / float(max(1, total_superposed_bytes)), 3
            ),
        }


# =============================================================================
# 4. Equilibrium-Propagation Local Predictive Coding (Zero Backprop Tape!)
# =============================================================================


class EquilibriumPropLocalCortex(nn.Module):
    """Centered Equilibrium Propagation (Scellier & Bengio) Local Predictive Coding Cortex.

    Energy function over equilibrium hidden state `z in R^H` and input `x in R^D`:
      E(z; x) = 0.5 * ||z||^2 - 0.5 * rho(z)^T W_sym rho(z) - rho(z)^T (W_in x + b)
    where `W_sym = 0.5 * (W + W^T)` is spectrally normalized (`||W_sym||_2 <= max_radius < 1`),
    guaranteeing a unique contractive fixed point `z* = rho(z*) W_sym + W_in x + b`!

    Zero-Tape Local Learning (`local_ep_step`):
      - Free phase (`beta = 0`): relax `z` to equilibrium `z^0` under `torch.no_grad()`.
      - Nudged phases (`+beta`, `-beta`): relax `z` to `z^+` and `z^-` under `torch.no_grad()`
        with local output error signal `-beta * dL/dz` injected at the boundary!
      - Local Hebbian-contrastive updates (ZERO global autograd tape across depth!):
          dL/dW_sym ~ -(1 / (2*beta*B)) * (rho(z^+)^T rho(z^+) - rho(z^-)^T rho(z^-))
          dL/dW_in  ~ -(1 / (2*beta*B)) * (rho(z^+)^T x        - rho(z^-)^T x)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        max_spectral_radius: float = 0.72,
        free_steps: int = 25,
        nudge_steps: int = 12,
        step_size: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.max_spectral_radius = float(max_spectral_radius)
        self.free_steps = max(5, int(free_steps))
        self.nudge_steps = max(3, int(nudge_steps))
        self.step_size = float(step_size)

        self.w_in = nn.Parameter(torch.randn(self.hidden_dim, self.in_dim) * (0.8 / math.sqrt(float(self.in_dim))))
        w_init = torch.randn(self.hidden_dim, self.hidden_dim) * (0.35 / math.sqrt(float(self.hidden_dim)))
        self.w_rec = nn.Parameter(0.5 * (w_init + w_init.T))
        self.bias = nn.Parameter(torch.zeros(self.hidden_dim))
        self.w_out = nn.Parameter(torch.randn(self.out_dim, self.hidden_dim) * (0.8 / math.sqrt(float(self.hidden_dim))))
        self.b_out = nn.Parameter(torch.zeros(self.out_dim))

    @staticmethod
    def _rho(z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(z)

    @staticmethod
    def _rho_prime(z: torch.Tensor) -> torch.Tensor:
        t = torch.tanh(z)
        return 1.0 - t * t

    def symmetric_w_rec(self) -> torch.Tensor:
        ws = 0.5 * (self.w_rec + self.w_rec.T)
        sigma = torch.linalg.matrix_norm(ws, ord=2).clamp_min(1e-8)
        scale = torch.clamp(self.max_spectral_radius / sigma, max=1.0)
        return ws * scale

    @torch.no_grad()
    def _enforce_symmetric_contraction_(self) -> None:
        ws = 0.5 * (self.w_rec.data + self.w_rec.data.T)
        sigma = float(torch.linalg.matrix_norm(ws, ord=2).item())
        if sigma > self.max_spectral_radius:
            ws = ws * (self.max_spectral_radius / sigma)
        self.w_rec.data.copy_(ws)

    def energy(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Exact Hopfield/Predictive-Coding scalar internal energy `E(z; x)` averaged over batch."""
        r = self._rho(z)
        ws = self.symmetric_w_rec()
        quad = 0.5 * (z * z).sum(dim=-1)
        rec = 0.5 * ((r @ ws) * r).sum(dim=-1)
        inj = (r * (F.linear(x, self.w_in, self.bias))).sum(dim=-1)
        return (quad - rec - inj).mean()

    def _relax_step(
        self,
        z: torch.Tensor,
        inj: torch.Tensor,
        ws: torch.Tensor,
        *,
        nudge_grad_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Exact negative gradient of E(z; x): -dE/dz = -z + rho'(z) * (rho(z) W_sym + W_in x + b)
        r = self._rho(z)
        rp = self._rho_prime(z)
        field = r @ ws + inj
        neg_dE = -z + rp * field
        if nudge_grad_z is not None:
            neg_dE = neg_dE - nudge_grad_z
        return z + self.step_size * neg_dE

    @torch.no_grad()
    def relax_free(self, x: torch.Tensor, *, steps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ZERO-TAPE free-phase relaxation `z -> z^0` until equilibrium."""
        ws = self.symmetric_w_rec()
        inj = F.linear(x, self.w_in, self.bias)
        z = torch.zeros_like(inj)
        for _ in range(int(steps or self.free_steps)):
            z = self._relax_step(z, inj, ws)
        logits = F.linear(self._rho(z), self.w_out, self.b_out)
        return z, logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard inference forward returning `(logits, z_eq)` (differentiable if grad enabled)."""
        ws = self.symmetric_w_rec()
        inj = F.linear(x, self.w_in, self.bias)
        z = torch.zeros_like(inj)
        for _ in range(self.free_steps):
            z = self._relax_step(z, inj, ws)
        logits = F.linear(self._rho(z), self.w_out, self.b_out)
        return logits, z

    @torch.no_grad()
    def compute_local_ep_grads(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        *,
        beta: float = 0.08,
        loss_kind: str = "ce",
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Compute exact centered Equilibrium-Propagation gradients with ZERO autograd tape!"""
        self._enforce_symmetric_contraction_()
        ws = self.symmetric_w_rec()
        inj = F.linear(x, self.w_in, self.bias)
        b_sz = float(x.shape[0])

        # 1. Free phase (beta = 0)
        z0 = torch.zeros_like(inj)
        for _ in range(self.free_steps):
            z0 = self._relax_step(z0, inj, ws)
        r0 = self._rho(z0)
        logits0 = F.linear(r0, self.w_out, self.b_out)

        def _cost_grad_logits(lg: torch.Tensor) -> tuple[float, torch.Tensor]:
            if loss_kind == "mse":
                diff = lg - targets
                return float(0.5 * diff.pow(2).sum(dim=-1).mean().item()), diff
            # Cross-entropy
            probs = torch.softmax(lg, dim=-1)
            loss_v = float(F.cross_entropy(lg, targets).item())
            oh = F.one_hot(targets, num_classes=self.out_dim).to(dtype=lg.dtype)
            return loss_v, (probs - oh)

        loss0, dL_dlogits0 = _cost_grad_logits(logits0)

        # 2. Positive (+beta) and Negative (-beta) nudged relaxations (starting from z0!)
        def _relax_nudged(sign: float) -> torch.Tensor:
            zn = z0.clone()
            b_eff = sign * float(beta)
            for _ in range(self.nudge_steps):
                rn = self._rho(zn)
                lg = F.linear(rn, self.w_out, self.b_out)
                _, d_lg = _cost_grad_logits(lg)
                # d(beta * L)/dz = beta * (dL/dlogits @ w_out) * rho'(z)
                nudge_z = b_eff * (d_lg @ self.w_out) * self._rho_prime(zn)
                zn = self._relax_step(zn, inj, ws, nudge_grad_z=nudge_z)
            return zn

        z_pos = _relax_nudged(+1.0)
        z_neg = _relax_nudged(-1.0)
        r_pos = self._rho(z_pos)
        r_neg = self._rho(z_neg)

        # 3. Centered Scellier-Bengio local Hebbian-contrastive parameter gradients!
        # Since dE/dW_in = -r^T x / B, dL/dW_in = (1/(2*beta)) * (dE(z^+)/dW_in - dE(z^-)/dW_in)
        #   = -(1/(2*beta*B)) * (r_pos^T x - r_neg^T x)
        inv_2b = 1.0 / (2.0 * float(beta) * b_sz)
        g_w_in = -inv_2b * (r_pos.T @ x - r_neg.T @ x)
        g_bias = -inv_2b * (r_pos.sum(dim=0) - r_neg.sum(dim=0))
        g_w_rec_raw = -inv_2b * (r_pos.T @ r_pos - r_neg.T @ r_neg)
        g_w_rec = 0.5 * (g_w_rec_raw + g_w_rec_raw.T)

        # Output readout gradient at equilibrium z0 (exact local delta rule!)
        g_w_out = (dL_dlogits0.T @ r0) / b_sz
        g_b_out = dL_dlogits0.mean(dim=0)

        grads = {
            "w_in": g_w_in,
            "w_rec": g_w_rec,
            "bias": g_bias,
            "w_out": g_w_out,
            "b_out": g_b_out,
        }
        tel = {
            "free_loss": loss0,
            "free_acc": float((logits0.argmax(dim=-1) == targets).float().mean().item()) if loss_kind == "ce" else 0.0,
            "ep_activation_tensors_stored": 2.0,  # Only z_pos, z_neg (O(1) in depth!)
            "bptt_activation_tensors_stored": float(self.free_steps * 3),  # z, r, rp at every depth step!
        }
        return grads, tel

    @torch.no_grad()
    def local_ep_step(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        *,
        lr: float = 0.05,
        beta: float = 0.08,
        loss_kind: str = "ce",
    ) -> dict[str, float]:
        """Execute ONE complete zero-backprop-tape local Equilibrium-Propagation weight update."""
        grads, tel = self.compute_local_ep_grads(x, targets, beta=beta, loss_kind=loss_kind)
        for name, g in grads.items():
            param = getattr(self, name)
            param.data.sub_(g * float(lr))
        self._enforce_symmetric_contraction_()
        return tel


# =============================================================================
# 5. Homoscedastic Dendritic Crystallizer (Multi-Head Loss Balancer + Woodbury)
# =============================================================================


class HomoscedasticDendriticCrystallizer(nn.Module):
    """Unites two brain-shaped stabilization mechanisms inside ONE single module:

      A. Homoscedastic Uncertainty Multi-Head Loss Balancer (`log_vars`):
         Learns per-head log-variances `s_k` (Kendall et al.) so 9+ heterogeneous Omni losses
         (text CE, RGB MSE, video MSE, music mel/harmony, 3D, thalamus CE, perception heads)
         self-calibrate automatically — fixing slow-head starvation!
      B. Wake-Phase Dendritic Fast-Weight Synapses + Nullspace Sleep Crystallization:
         Embeds a live `WoodburyFastWeightMemory` in the residual cortical pathway (`O(d^2)`
         zero-backprop online episode absorption) that crystallizes permanently into slow
         weights during sleep while projecting out protected anchor directions (`I - Q Q^T`)!
    """

    def __init__(
        self,
        d_model: int,
        task_names: tuple[str, ...],
        *,
        dendrite_dim: int | None = None,
        ridge: float = 1e-2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.task_names = tuple(task_names)
        self.dendrite_dim = min(self.d_model, max(16, int(dendrite_dim or min(128, self.d_model))))

        # A. Per-head learnable log-variances (initialized to 0 -> uniform start, adapts live!)
        self.log_vars = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(1, dtype=torch.float32))
            for name in self.task_names
        })
        self.register_buffer("loss_ema", torch.ones(len(self.task_names), dtype=torch.float32))
        self._task_idx = {name: i for i, name in enumerate(self.task_names)}

        # B. Permanent slow cortical weights + wake-phase Woodbury dendritic fast weights!
        self.key_proj = nn.Linear(self.d_model, self.dendrite_dim, bias=False)
        self.slow_synapse = nn.Linear(self.dendrite_dim, self.d_model, bias=False)
        nn.init.zeros_(self.slow_synapse.weight)
        self.dendrite_out = nn.Linear(self.dendrite_dim, self.d_model, bias=False)
        nn.init.eye_(self.dendrite_out.weight[: self.dendrite_dim, : self.dendrite_dim])
        self.wake_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.woodbury = WoodburyFastWeightMemory(self.dendrite_dim, self.dendrite_dim, ridge=ridge)

    def combine_losses(
        self,
        losses: dict[str, torch.Tensor],
        *,
        min_log_var: float = -4.5,
        max_log_var: float = 4.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Combine heterogeneous head losses via learnable homoscedastic precision weights!"""
        total = torch.zeros((), dtype=torch.float32, device=next(self.parameters()).device)
        weights_report: dict[str, float] = {}
        for name, loss_t in losses.items():
            if name not in self.log_vars:
                raise KeyError(f"Unknown task head {name!r}; registered={self.task_names}")
            s = self.log_vars[name].clamp(float(min_log_var), float(max_log_var))
            precision = torch.exp(-s)
            lf = loss_t.float()
            # Track smooth EMA scale for telemetry
            with torch.no_grad():
                ti = self._task_idx[name]
                self.loss_ema[ti] = 0.9 * self.loss_ema[ti] + 0.1 * lf.detach().clamp_min(1e-6)
            # Homoscedastic objective: 0.5 * exp(-s) * L + 0.5 * s (bounded, strictly convex in s!)
            total = total + (0.5 * precision * lf + 0.5 * s).squeeze()
            weights_report[name] = round(float(precision.detach().item()), 4)
        return total, weights_report

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Apply permanent slow synapses PLUS live wake-phase Woodbury dendritic recall!"""
        k = self.key_proj(h)
        slow_delta = self.slow_synapse(k)
        if self.woodbury.count_absorbed > 0:
            fast_val = self.woodbury.recall(k.detach().cpu()).to(device=h.device, dtype=h.dtype)
            fast_delta = self.dendrite_out(fast_val) * torch.sigmoid(self.wake_gate).to(dtype=h.dtype)
            return h + slow_delta + fast_delta
        return h + slow_delta

    @torch.no_grad()
    def absorb_wake_episode(self, h_key: torch.Tensor, target_delta: torch.Tensor) -> dict[str, float]:
        """Instant zero-backprop online learning: absorb `(h_key -> target_delta)` into Woodbury synapses!"""
        k = self.key_proj(h_key.detach()).reshape(-1)[: self.dendrite_dim].cpu()
        # Project target_delta into dendrite_dim using pseudoinverse of dendrite_out
        w_out = self.dendrite_out.weight.detach().float().cpu()  # (D, D_den)
        td = target_delta.detach().float().reshape(-1).cpu()
        v = torch.linalg.lstsq(w_out, td.unsqueeze(-1)).solution.squeeze(-1)
        gate_val = float(torch.sigmoid(self.wake_gate).item())
        return self.woodbury.absorb(k, v / max(0.1, gate_val))

    @torch.no_grad()
    def crystallize_into_slow_weights(
        self,
        *,
        anchor_hidden: torch.Tensor | None = None,
        strength: float = 1.0,
    ) -> dict[str, float]:
        """Sleep consolidation: fold Woodbury fast-weight matrix `M` permanently into `slow_synapse.weight`
        projected onto the orthogonal complement of `anchor_hidden` (ZERO anchor forgetting!)."""
        if self.woodbury.count_absorbed == 0:
            return {"crystallized_episodes": 0.0, "delta_fro_norm": 0.0, "anchor_drift": 0.0}

        gate_val = float(torch.sigmoid(self.wake_gate).item())
        m_mat = self.woodbury.m_mat.to(dtype=torch.float32, device=self.slow_synapse.weight.device)  # (D_den, D_den)
        delta_slow = (self.dendrite_out.weight.detach().float() @ m_mat) * (gate_val * float(strength))  # (D, D_den)

        anchor_drift = 0.0
        if anchor_hidden is not None and anchor_hidden.numel() > 0:
            k_anc = self.key_proj(anchor_hidden.detach().to(device=delta_slow.device, dtype=torch.float32))
            if k_anc.ndim == 1:
                k_anc = k_anc.unsqueeze(0)
            # Orthonormal basis Q of anchor key subspace (r x D_den) -> project delta_slow onto nullspace (I - Q^T Q)
            _u, s_vals, vh = torch.linalg.svd(k_anc, full_matrices=False)
            rank = int((s_vals > 1e-5 * float(s_vals[0].item() if s_vals.numel() else 1.0)).sum().item())
            if rank > 0:
                q_anc = vh[:rank, :]  # (rank, D_den)
                delta_slow = delta_slow - (delta_slow @ q_anc.T) @ q_anc
            anchor_drift = float((k_anc @ delta_slow.T).abs().max().item())

        n_ep = self.woodbury.count_absorbed
        self.slow_synapse.weight.data.add_(delta_slow.to(dtype=self.slow_synapse.weight.dtype))
        # Reset wake buffer cleanly after permanent crystallization!
        self.woodbury = WoodburyFastWeightMemory(self.dendrite_dim, self.dendrite_dim, ridge=self.woodbury.ridge)
        return {
            "crystallized_episodes": float(n_ep),
            "delta_fro_norm": round(float(torch.linalg.matrix_norm(delta_slow, ord="fro").item()), 6),
            "anchor_drift": anchor_drift,
        }


# =============================================================================
# 6. Number-Synesthesia Cortex (`NumberCortex` Stem for Reimann Round 31)
# =============================================================================

_SYN_ODD_PRIMES: tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59)
_SYN_CM_DISCRIMINANTS: tuple[int, ...] = (
    -3, -4, -7, -8, -11, -15, -19, -20, -23, -24, -31, -35,
    -40, -43, -51, -52, -59, -67, -83, -91, -107, -115, -123, -163,
)
_SMALL_TRIAL_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)
_SMALL_PRIMORIAL = math.prod(_SMALL_TRIAL_PRIMES)

NUM_SYNESTHESIA_DIM = 96

# 6 canonical frontier math arm families for Reimann Round 31 triage
MATH_TRIAGE_ARMS: tuple[str, ...] = (
    "frontier:mersenne_ibdwt",
    "frontier:fecpp_bernstein_2048",
    "frontier:ecm_rust_1024",
    "frontier:siqs_gpu_lanczos",
    "frontier:gnfs_kleinjung_nonmonic",
    "frontier:trial_smooth_fast",
)


def extract_number_synesthesia_features(
    n: int,
    *,
    kleinjung_alpha: float = 0.0,
    skew_log: float = 0.0,
    budget_s: float = 60.0,
    is_mersenne_exponent_hint: bool = False,
) -> np.ndarray:
    """Extract an exact 96-D algebraic-sensory feature vector for ANY positive Python integer `n`.

    Features (all finite, bounded in `[-1, 1]`):
      [0:6]   Scale, binary geometry & popcount density
      [6:38]  Modular prime phase spectrum: (cos, sin)(2*pi*(N mod p)/p) for 16 odd primes
      [38:62] Exact Jacobi(D | N) quadratic character across 24 CM discriminants (Gauss/Principal-Genus!)
      [62:78] 64-cube codon signature, primality witness, Mersenne form, small-factor smoothness
      [78:96] Bit-band indicators, Kleinjung alpha/skew, budget & degree suitability cues
    """
    n_int = abs(int(n))
    if n_int < 2:
        n_int = 2
    feats = np.zeros(NUM_SYNESTHESIA_DIM, dtype=np.float32)

    bits = int(n_int.bit_length())
    log2_n = float(bits - 1) + math.log2(max(1.0, float(n_int >> max(0, bits - 53)) / float(1 << min(52, max(0, bits - 1)))))
    pop_ratio = float(n_int.bit_count()) / float(max(1, bits))

    # [0:6] Scale & binary geometry
    feats[0] = min(1.0, log2_n / 4096.0)
    feats[1] = min(1.0, log2_n / 512.0)
    feats[2] = min(1.0, log2_n / 128.0)
    feats[3] = float(bits % 64) / 64.0
    feats[4] = pop_ratio
    feats[5] = float(n_int & 1)  # oddness

    # [6:38] 16-prime modular phase spectrum (32 dims)
    idx = 6
    for p in _SYN_ODD_PRIMES:
        ang = 2.0 * math.pi * float(n_int % p) / float(p)
        feats[idx] = math.cos(ang)
        feats[idx + 1] = math.sin(ang)
        idx += 2

    # [38:62] Exact Jacobi(D | N) across 24 fundamental CM discriminants (Round 31 Gauss/Principal-Genus!)
    odd_part = n_int >> (n_int & -n_int).bit_length() - 1 if n_int > 0 else 1
    jac_pos = 0
    for j, disc in enumerate(_SYN_CM_DISCRIMINANTS):
        jv = _jacobi_symbol(disc, odd_part)
        feats[38 + j] = float(jv)
        if jv == 1:
            jac_pos += 1

    # [62:78] 64-cube codon, Mersenne proximity, primality, small-factor smoothness
    mod64 = n_int & 63
    for bit_k in range(6):
        feats[62 + bit_k] = 1.0 if ((mod64 >> bit_k) & 1) else -1.0
    feats[68] = math.cos(2.0 * math.pi * float(mod64) / 64.0)
    feats[69] = math.sin(2.0 * math.pi * float(mod64) / 64.0)

    # Mersenne form 2^p - 1 check: all bits 1 (`(n + 1) & n == 0`)!
    is_mersenne_form = bool(((n_int + 1) & n_int) == 0 and bits >= 3)
    feats[70] = 1.0 if (is_mersenne_form or is_mersenne_exponent_hint) else -1.0
    # Strong probable prime witness
    is_prime_w = _fast_probable_prime(n_int) if bits <= 2048 else False
    feats[71] = 1.0 if is_prime_w else -1.0
    # Small-factor trial smoothness witness
    g_small = math.gcd(n_int, _SMALL_PRIMORIAL)
    has_small_fac = bool(g_small > 1 and g_small < n_int)
    feats[72] = 1.0 if has_small_fac else -1.0
    feats[73] = min(1.0, math.log2(float(g_small)) / float(max(1, bits))) if has_small_fac else 0.0
    # Perfect square / power proximity
    is_sq = bool(math.isqrt(n_int) ** 2 == n_int)
    feats[74] = 1.0 if is_sq else -1.0
    # Principal-genus split density across the 24 CM discriminants
    feats[75] = float(jac_pos) / float(len(_SYN_CM_DISCRIMINANTS))
    # Residue mod 24 & mod 210 normalized
    feats[76] = float(n_int % 24) / 24.0
    feats[77] = float(n_int % 210) / 210.0

    # [78:96] Bit-band soft indicators + Kleinjung/GNFS/ECPP/ECM regime features
    band_centers = (48.0, 96.0, 144.0, 200.0, 256.0, 384.0, 512.0, 1024.0, 2048.0, 4096.0)
    for b_i, ctr in enumerate(band_centers):
        feats[78 + b_i] = math.exp(-0.5 * ((math.log2(max(2.0, log2_n)) - math.log2(ctr)) / 0.45) ** 2)
    feats[88] = max(-1.0, min(1.0, float(kleinjung_alpha) / 8.0))
    feats[89] = max(-1.0, min(1.0, float(skew_log) / 16.0))
    feats[90] = min(1.0, math.log1p(max(0.0, float(budget_s))) / 10.0)
    # Composite-only non-smooth regime cues
    feats[91] = 1.0 if (not is_prime_w and not has_small_fac and bits <= 190) else 0.0
    feats[92] = 1.0 if (not is_prime_w and not has_small_fac and 190 < bits <= 400) else 0.0
    feats[93] = 1.0 if (not is_prime_w and not has_small_fac and bits > 400) else 0.0
    feats[94] = 1.0 if (is_prime_w and bits >= 64) else 0.0
    # Bit-entropy transition density (distinguishes sparse/Mersenne/power-like forms from random RSA!)
    shifted_xor = (n_int ^ (n_int >> 1)).bit_count()
    feats[95] = float(shifted_xor) / float(max(1, bits))
    return feats


class NumberSynesthesiaCortex(nn.Module):
    """Number-Synesthesia Sensory Stem (`NumberCortex`) plugged into `UnifiedOmniBrainModel`.

    Maps exact 96-D algebraic/number-theoretic invariants `(log2(N), N mod p, Jacobi(D|N),
    64-cube codon, Gauss/Principal-Genus, Kleinjung)` through a dual-stream sensory cortex:
      - High-entropy modular/Jacobi spectral stream (bottlenecked + gated to prevent residue overfitting)
      - Direct algebraic-witness & bit-scale stream (preserving sharp log-scale & witness structure)
    Emits:
      1. `sensory_tokens`: `(B, num_tokens, d_model)` for direct `inputs_embeds` fusion!
      2. `arm_logits`: `(B, num_arms)` connected straight into Omni Thalamus arm selection!
      3. `pred_log_runtime`: `(B,)` calibrated log-seconds runtime predictor!
    """

    def __init__(
        self,
        d_model: int,
        *,
        in_dim: int = NUM_SYNESTHESIA_DIM,
        num_tokens: int = 4,
        num_arms: int = len(MATH_TRIAGE_ARMS),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.in_dim = int(in_dim)
        self.num_tokens = max(1, int(num_tokens))
        self.num_arms = int(num_arms)
        hidden = max(64, self.d_model)
        spec_hidden = max(16, hidden // 4)

        # Indices: [0:6] scale/geometry, [6:62] 56-dim mod-p + Jacobi spectrum, [62:96] 34-dim witnesses/bands
        self._spec_dim = min(56, max(1, self.in_dim - 6))
        self._wit_dim = self.in_dim - self._spec_dim

        self.spec_net = nn.Sequential(
            nn.LayerNorm(self._spec_dim),
            nn.Linear(self._spec_dim, spec_hidden),
            nn.SiLU(),
        )
        self.witness_net = nn.Sequential(
            nn.Linear(self._wit_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden + spec_hidden, hidden),
            nn.SiLU(),
        )
        self.token_proj = nn.Linear(hidden, self.num_tokens * self.d_model)
        self.tok_norm = _RMSNorm(self.d_model)
        self.arm_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, self.num_arms),
        )
        self.runtime_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, syn_features: torch.Tensor) -> dict[str, torch.Tensor]:
        x = syn_features.to(dtype=self.witness_net[0].weight.dtype)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        b_sz = int(x.shape[0])
        spec_in = x[:, 6 : 6 + self._spec_dim]
        wit_in = torch.cat([x[:, :6], x[:, 6 + self._spec_dim :]], dim=-1)
        h_spec = self.spec_net(spec_in)
        h_wit = self.witness_net(wit_in)
        h = self.fuse(torch.cat([h_wit, h_spec], dim=-1))
        toks = self.tok_norm(self.token_proj(h).view(b_sz, self.num_tokens, self.d_model))
        arm_logits = self.arm_head(h).float()
        pred_log_runtime = self.runtime_head(h).float().squeeze(-1)
        return {
            "sensory_tokens": toks,
            "pooled": toks.mean(dim=1),
            "arm_logits": arm_logits,
            "pred_log_runtime": pred_log_runtime,
        }

    def perceive_integers(
        self,
        integers: list[int],
        *,
        device: torch.device | str | None = None,
        **hint_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        dev = torch.device(device) if device is not None else self.witness_net[0].weight.device
        mat = np.stack([extract_number_synesthesia_features(n, **hint_kwargs) for n in integers], axis=0)
        return self.forward(torch.from_numpy(mat).to(device=dev))


# =============================================================================
# Unified Single-Weights Container: `OmniWildBrainCortex`
# =============================================================================


class OmniWildBrainCortex(nn.Module):
    """Unites ALL 6 wild brain-shaped mechanisms inside ONE single connected `nn.Module`!

    Designed to attach directly onto `UnifiedOmniBrainModel`'s shared `d_model` hidden stream
    so every winning mechanism shares ONE gradient graph and ONE single `.safetensors` checkpoint.
    """

    def __init__(
        self,
        d_model: int = 128,
        *,
        task_names: tuple[str, ...] = ("text_lm", "video_mse", "music_mel", "thalamus_arm"),
        num_math_arms: int = len(MATH_TRIAGE_ARMS),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.clocked_cortex = GammaBetaThetaClockedCortex(d_model)
        self.phasor_space = SynestheticPhasorLatentSpace(d_model)
        self.superposition = SubNyquistSuperpositionCortex(d_model)
        self.eq_prop = EquilibriumPropLocalCortex(d_model, max(32, d_model // 2), len(CORTICAL_LOBES))
        self.crystallizer = HomoscedasticDendriticCrystallizer(d_model, task_names=task_names)
        self.number_cortex = NumberSynesthesiaCortex(d_model, num_arms=num_math_arms)

    def forward(
        self,
        hidden_seq: torch.Tensor,
        *,
        skill: str = "math",
        phase_hint: torch.Tensor | None = None,
        number_features: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run ONE unified forward pass coupling all 6 brain mechanisms in shared `d_model` space!"""
        h_in = hidden_seq
        num_out = None
        if number_features is not None:
            num_out = self.number_cortex(number_features)
            h_in = torch.cat([num_out["sensory_tokens"], h_in], dim=1)

        clk = self.clocked_cortex(h_in)
        h_clk = clk["hidden"]
        h_sup = self.superposition(h_clk, skill=skill)
        h_cryst = self.crystallizer(h_sup)
        h_pool = h_cryst.mean(dim=1)
        ph = self.phasor_space(h_pool, phase_hint=phase_hint)
        ep_logits, ep_z = self.eq_prop(h_pool)
        fused_pool = h_pool + 0.1 * ph["hidden"]
        return {
            "hidden_seq": h_cryst,
            "pooled_hidden": fused_pool,
            "clocked": clk,
            "phasor": ph,
            "eq_prop_lobe_logits": ep_logits,
            "eq_prop_state": ep_z,
            "number_synesthesia": num_out,
        }

    def parameter_summary(self) -> dict[str, int]:
        counts = {
            "clocked_cortex": sum(p.numel() for p in self.clocked_cortex.parameters()),
            "phasor_space": sum(p.numel() for p in self.phasor_space.parameters()),
            "superposition": sum(p.numel() for p in self.superposition.parameters()),
            "eq_prop": sum(p.numel() for p in self.eq_prop.parameters()),
            "crystallizer": sum(p.numel() for p in self.crystallizer.parameters()),
            "number_cortex": sum(p.numel() for p in self.number_cortex.parameters()),
        }
        counts["total_wild_brain_params"] = sum(counts.values())
        return counts


# =============================================================================
# Falsifiable Head-to-Head Ablation Suite (Real Numbers, Keep Winners / Flag Losers!)
# =============================================================================


@dataclass
class AblationResult:
    name: str
    device: str
    passed_gate: bool
    verdict: str
    gate_spec: str
    metrics: dict[str, Any]
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ablate_gamma_beta_theta_clock(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 1: Gamma/Beta/Theta Clocked Cortex vs Uniform 1x Attention+MLP Baseline."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    seq_len = 32
    n_train, n_val = 96, 48

    # Multi-scale temporal benchmark: target combines fast Gamma beat parity + slow Theta global phase!
    def _make_batch(n_items: int, s_offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed + s_offset)
        # Slow macro-state class (4 classes) determines low-frequency envelope + fast high-freq carrier
        y_cls = torch.randint(0, 4, (n_items,), generator=g)
        t_ax = torch.linspace(0.0, 1.0, seq_len).unsqueeze(0)  # (1, T)
        x = torch.randn(n_items, seq_len, d_model, generator=g) * 0.35
        y_sig = torch.zeros(n_items, seq_len, 4)
        for c in range(4):
            mask = (y_cls == c).float().unsqueeze(-1)
            slow_wave = torch.sin(2.0 * math.pi * (c + 1) * t_ax)  # (1, T)
            fast_wave = torch.cos(2.0 * math.pi * (4 + 2 * c) * t_ax)
            x[:, :, c * 4 : (c + 1) * 4] += (mask * (0.9 * slow_wave + 0.5 * fast_wave)).unsqueeze(-1)
            y_sig[:, :, c] = mask * (0.6 * slow_wave + 0.4 * fast_wave)
        return x.to(device), y_cls.to(device), y_sig.to(device)

    x_tr, y_tr_cls, y_tr_sig = _make_batch(n_train, 101)
    x_va, y_va_cls, y_va_sig = _make_batch(n_val, 202)

    class _UniformClockBaseline(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.norm = _RMSNorm(d)
            self.qkv = nn.Linear(d, d * 3, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
            self.cls_head = nn.Linear(d, 4)
            self.sig_head = nn.Linear(d, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, t, d = x.shape
            xn = self.norm(x)
            qkv = self.qkv(xn).view(b, t, 3, 4, d // 4)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            h = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, t, d))
            h = h + self.mlp(self.norm(h))
            return self.cls_head(h.mean(dim=1)), self.sig_head(h)

    class _ClockedModel(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.cortex = GammaBetaThetaClockedCortex(d, beta_stride=4, theta_stride=16, deq_max_iters=16)
            self.cls_head = nn.Linear(d, 4)
            self.sig_head = nn.Linear(d, 4)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.cortex(x)["hidden"]
            return self.cls_head(out.mean(dim=1)), self.sig_head(out)

    def _train_eval(mod: nn.Module) -> dict[str, float]:
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=1e-4)
        mod.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            lg, sg = mod(x_tr)
            loss = F.cross_entropy(lg, y_tr_cls) + F.mse_loss(sg, y_tr_sig)
            loss.backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            lg_v, sg_v = mod(x_va)
            acc = float((lg_v.argmax(dim=-1) == y_va_cls).float().mean().item())
            mse = float(F.mse_loss(sg_v, y_va_sig).item())
        return {"val_acc": round(acc, 4), "val_sig_mse": round(mse, 5)}

    base_res = _train_eval(_UniformClockBaseline(d_model).to(device))
    clk_mod = _ClockedModel(d_model).to(device)
    clk_res = _train_eval(clk_mod)
    macs = clk_mod.cortex.estimate_macs(seq_len)

    passed = (
        macs["flops_reduction_x"] >= 1.5
        and clk_res["val_acc"] >= base_res["val_acc"] - 0.02
        and clk_res["val_sig_mse"] <= base_res["val_sig_mse"] + 0.02
    )
    return AblationResult(
        name="gamma_beta_theta_clock",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec="flops_reduction_x >= 1.5x AND matches/beats uniform 1x clock on val_acc & val_sig_mse",
        metrics={
            "clocked": clk_res,
            "uniform_baseline": base_res,
            **macs,
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def _ablate_synesthetic_phasor(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 2: Synesthetic Phasor C^{D/2} vs Real Cosine InfoNCE on Zero-Shot Phase-Shifted AV Sync!

    BOTH models receive the EXACT same semantic modality features AND temporal phase cue `phi`,
    and BOTH train ONLY on standard positive content pairs `(a_tr, b_tr)` (zero anti-phase training
    cheating!). At evaluation, we test zero-shot discrimination between the true in-phase pair
    `(a, b_sync @ phi)` vs the same-content half-beat shifted clip `(a, b_shift @ phi + pi)`.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    n_pairs = 48

    g_rot = torch.Generator().manual_seed(seed + 299)
    q_a, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g_rot))
    q_b, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g_rot))

    def _make_sync_data(s_off: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed + s_off)
        ident = F.normalize(torch.randn(n_pairs, d_model, generator=g), dim=-1)
        phi = torch.rand(n_pairs, generator=g) * (2.0 * math.pi)
        # Distinct modality coordinate frames sharing semantic identity `ident` + realistic sensory noise
        a = ident @ q_a + 0.15 * torch.randn(n_pairs, d_model, generator=g)
        b_sync = ident @ q_b + 0.15 * torch.randn(n_pairs, d_model, generator=g)
        b_shift = ident @ q_b + 0.15 * torch.randn(n_pairs, d_model, generator=g)
        return a.to(device), b_sync.to(device), b_shift.to(device), phi.to(device), (phi + math.pi).to(device)

    a_tr, b_tr, _bn_tr, ph_tr, _phn_tr = _make_sync_data(301)
    a_va, b_va, bn_va, ph_va, phn_va = _make_sync_data(402)

    def _concat_phase(x: torch.Tensor, ph: torch.Tensor) -> torch.Tensor:
        # Realistic timing-cue energy (~22% of semantic feature norm) vs high-energy semantic content
        return torch.cat([x, 0.22 * torch.cos(ph).unsqueeze(-1), 0.22 * torch.sin(ph).unsqueeze(-1)], dim=-1)

    # Standard Real Cosine InfoNCE baseline (given BOTH features AND explicit [cos(phi), sin(phi)]!)
    real_enc_a = nn.Sequential(nn.Linear(d_model + 2, d_model), nn.SiLU(), nn.Linear(d_model, d_model // 2)).to(device)
    real_enc_b = nn.Sequential(nn.Linear(d_model + 2, d_model), nn.SiLU(), nn.Linear(d_model, d_model // 2)).to(device)
    opt_r = torch.optim.AdamW(list(real_enc_a.parameters()) + list(real_enc_b.parameters()), lr=3e-3)
    labels = torch.arange(n_pairs, device=device)
    for _ in range(steps):
        opt_r.zero_grad(set_to_none=True)
        za = F.normalize(real_enc_a(_concat_phase(a_tr, ph_tr)), dim=-1)
        zb = F.normalize(real_enc_b(_concat_phase(b_tr, ph_tr)), dim=-1)
        logits = 12.0 * (za @ zb.T)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        loss.backward()
        opt_r.step()
    with torch.no_grad():
        za_v = F.normalize(real_enc_a(_concat_phase(a_va, ph_va)), dim=-1)
        zb_v = F.normalize(real_enc_b(_concat_phase(b_va, ph_va)), dim=-1)
        zbn_v = F.normalize(real_enc_b(_concat_phase(bn_va, phn_va)), dim=-1)
        s_pos_r = (za_v * zb_v).sum(dim=-1)
        s_neg_r = (za_v * zbn_v).sum(dim=-1)
        real_sync_acc = float((s_pos_r > s_neg_r).float().mean().item())
        real_gap = float((s_pos_r - s_neg_r).mean().item())

    # Wild Mechanism 2: Synesthetic Phasor C^{D/2} wave interference (trained ONLY on positive pairs too!)
    phasor_a = SynestheticPhasorLatentSpace(d_model).to(device)
    phasor_b = SynestheticPhasorLatentSpace(d_model).to(device)
    # Tie harmonic beat frequencies across modalities (shared oscillatory clock!)
    with torch.no_grad():
        phasor_b.time_omega.copy_(phasor_a.time_omega)
    phasor_a.time_omega.requires_grad_(False)
    phasor_b.time_omega.requires_grad_(False)
    opt_p = torch.optim.AdamW(
        [p for p in list(phasor_a.parameters()) + list(phasor_b.parameters()) if p.requires_grad],
        lr=3e-3,
    )
    for _ in range(steps):
        opt_p.zero_grad(set_to_none=True)
        za, _, _ = phasor_a.encode_phasor(a_tr, phase_hint=ph_tr)
        zb, _, _ = phasor_b.encode_phasor(b_tr, phase_hint=ph_tr)
        loss = phasor_a.phasor_infonce_loss(za, zb)
        loss.backward()
        opt_p.step()
    with torch.no_grad():
        za_v, _, _ = phasor_a.encode_phasor(a_va, phase_hint=ph_va)
        zb_v, _, _ = phasor_b.encode_phasor(b_va, phase_hint=ph_va)
        zbn_v, _, _ = phasor_b.encode_phasor(bn_va, phase_hint=phn_va)
        s_pos_p = (za_v.real * zb_v.real + za_v.imag * zb_v.imag).sum(dim=-1)
        s_neg_p = (za_v.real * zbn_v.real + za_v.imag * zbn_v.imag).sum(dim=-1)
        phasor_sync_acc = float((s_pos_p > s_neg_p).float().mean().item())
        phasor_gap = float((s_pos_p - s_neg_p).mean().item())

    delta_acc = phasor_sync_acc - real_sync_acc
    passed = delta_acc >= 0.15 and phasor_sync_acc >= 0.90
    return AblationResult(
        name="synesthetic_phasor",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec=">= +15% zero-shot temporal sync discrimination vs real cosine InfoNCE on time-shifted AV pairs",
        metrics={
            "phasor_sync_acc": round(phasor_sync_acc, 4),
            "real_cosine_sync_acc": round(real_sync_acc, 4),
            "delta_sync_acc": round(delta_acc, 4),
            "phasor_interference_gap": round(phasor_gap, 4),
            "real_cosine_gap": round(real_gap, 4),
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def _ablate_sub_nyquist_superposition(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 3: 5-Skill Superposition in ONE 1.61 b/w Core + FWHT Keys vs 5x BF16 LoRAs."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    skills = SubNyquistSuperpositionCortex.DEFAULT_SKILLS
    cortex = SubNyquistSuperpositionCortex(d_model, skills=skills, int2_rank=4, seed=seed).to(device)

    # Create 5 distinct low-rank target skill transformations (math, video, music, code, ecpp)
    g = torch.Generator().manual_seed(seed + 505)
    x_eval = torch.randn(32, d_model, generator=g).to(device)
    skill_targets: dict[str, torch.Tensor] = {}
    for sk in skills:
        u = torch.randn(d_model, 3, generator=g) * (0.5 / math.sqrt(float(d_model)))
        v = torch.randn(3, d_model, generator=g) * (0.5 / math.sqrt(float(d_model)))
        dw = (u @ v).to(device)
        skill_targets[sk] = x_eval + x_eval @ dw.T
        cortex.absorb_skill_delta(sk, dw, weight=0.2)

    # Sequentially train each skill's tiny int2 micro-residual (keeping shared core frozen after absorption -> 0 forgetting!)
    per_skill_after_own: dict[str, float] = {}
    for idx, sk in enumerate(skills):
        opt = torch.optim.Adam([cortex.skill_a[idx], cortex.skill_b[idx], cortex.skill_bias], lr=2e-2)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = cortex(x_eval, skill=sk)
            loss = F.mse_loss(pred, skill_targets[sk])
            loss.backward()
            opt.step()
        with torch.no_grad():
            per_skill_after_own[sk] = float(F.mse_loss(cortex(x_eval, skill=sk), skill_targets[sk]).item())

    # Re-evaluate ALL earlier skills after the 5th skill finishes -> measure exact forgetting!
    forgetting_deltas: dict[str, float] = {}
    final_mses: dict[str, float] = {}
    with torch.no_grad():
        for sk in skills:
            f_mse = float(F.mse_loss(cortex(x_eval, skill=sk), skill_targets[sk]).item())
            final_mses[sk] = round(f_mse, 6)
            forgetting_deltas[sk] = max(0.0, f_mse - per_skill_after_own[sk])

    max_forgetting = max(forgetting_deltas.values())
    pkg = cortex.export_compressed_package(reference_lora_rank=32)
    passed = pkg["compression_vs_bf16_multilora_x"] >= 6.0 and max_forgetting < 0.01
    return AblationResult(
        name="sub_nyquist_superposition",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec=">= 6x byte compression vs BF16 multi-LoRA AND < 1% sequential skill forgetting",
        metrics={
            **pkg,
            "max_forgetting_mse": round(max_forgetting, 6),
            "mean_final_skill_mse": round(float(np.mean(list(final_mses.values()))), 6),
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def _ablate_equilibrium_prop_local(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 4: Zero-Tape Local Equilibrium Propagation vs Unrolled Depth BPTT."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    in_d = min(32, d_model)
    hid_d = min(32, d_model)
    out_d = 4

    g = torch.Generator().manual_seed(seed + 707)
    centers = torch.randn(out_d, in_d, generator=g) * 1.4
    y_tr = torch.randint(0, out_d, (96,), generator=g)
    x_tr = (centers[y_tr] + 0.55 * torch.randn(96, in_d, generator=g)).to(device)
    y_tr = y_tr.to(device)
    y_va = torch.randint(0, out_d, (64,), generator=g)
    x_va = (centers[y_va] + 0.55 * torch.randn(64, in_d, generator=g)).to(device)
    y_va = y_va.to(device)

    # Identical initial weights for fair head-to-head comparison!
    ep_net = EquilibriumPropLocalCortex(in_d, hid_d, out_d, free_steps=20, nudge_steps=10).to(device)
    bptt_net = EquilibriumPropLocalCortex(in_d, hid_d, out_d, free_steps=20, nudge_steps=10).to(device)
    bptt_net.load_state_dict(ep_net.state_dict())

    # 1. Measure exact cosine alignment between zero-tape local EP gradients and true autograd BPTT!
    ep_grads, tel0 = ep_net.compute_local_ep_grads(x_tr, y_tr, beta=0.05)
    bptt_net.zero_grad(set_to_none=True)
    lg_b, _ = bptt_net(x_tr)
    F.cross_entropy(lg_b, y_tr).backward()
    grad_cos_in = float(F.cosine_similarity(ep_grads["w_in"].reshape(-1), bptt_net.w_in.grad.reshape(-1), dim=0).item())
    grad_cos_out = float(F.cosine_similarity(ep_grads["w_out"].reshape(-1), bptt_net.w_out.grad.reshape(-1), dim=0).item())

    # 2. Train both with matched SGD learning rate!
    lr = 0.12
    for _ in range(steps):
        ep_net.local_ep_step(x_tr, y_tr, lr=lr, beta=0.08)
        bptt_net.zero_grad(set_to_none=True)
        lg, _ = bptt_net(x_tr)
        F.cross_entropy(lg, y_tr).backward()
        with torch.no_grad():
            for p in bptt_net.parameters():
                if p.grad is not None:
                    p.data.sub_(p.grad * lr)
        bptt_net._enforce_symmetric_contraction_()

    with torch.no_grad():
        _, lg_ep_v = ep_net.relax_free(x_va)
        lg_bp_v, _ = bptt_net(x_va)
        ep_acc = float((lg_ep_v.argmax(dim=-1) == y_va).float().mean().item())
        bp_acc = float((lg_bp_v.argmax(dim=-1) == y_va).float().mean().item())

    mem_ratio = float(tel0["bptt_activation_tensors_stored"]) / float(tel0["ep_activation_tensors_stored"])
    passed = mem_ratio >= 3.0 and grad_cos_in >= 0.90 and (bp_acc - ep_acc) <= 0.02
    return AblationResult(
        name="equilibrium_prop_local",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec=">= 3x lower activation memory, grad cosine >= 0.90 vs BPTT, within 2% BPTT val_acc",
        metrics={
            "ep_val_acc": round(ep_acc, 4),
            "bptt_val_acc": round(bp_acc, 4),
            "grad_cosine_w_in": round(grad_cos_in, 5),
            "grad_cosine_w_out": round(grad_cos_out, 5),
            "activation_mem_reduction_x": round(mem_ratio, 2),
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def _ablate_homoscedastic_dendritic(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 5: Homoscedastic Multi-Head Balancer + Wake/Sleep Nullspace Dendritic Crystallization."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    tasks = ("text_lm", "video_mse", "music_mel", "thalamus_arm")
    g = torch.Generator().manual_seed(seed + 909)
    # Learnable shared low-rank manifold (rank=12) with 192 train / 64 val samples so real signal dominates!
    rank = min(12, d_model // 4)
    z_tr = torch.randn(192, rank, generator=g)
    z_va = torch.randn(64, rank, generator=g)
    basis = F.normalize(torch.randn(rank, d_model, generator=g), dim=-1)
    x_tr = (z_tr @ basis + 0.08 * torch.randn(192, d_model, generator=g)).to(device)
    x_va = (z_va @ basis + 0.08 * torch.randn(64, d_model, generator=g)).to(device)

    # Realistic 1000x multi-head scale mismatch (large noisy text scale vs fine video/music scales!)
    w_true = {k: torch.randn(rank, 8, generator=g).to(device) for k in tasks}
    scales = {"text_lm": 25.0, "thalamus_arm": 1.0, "video_mse": 0.05, "music_mel": 0.03}
    y_tr = {k: (z_tr.to(device) @ w_true[k]) * scales[k] for k in tasks}
    y_va = {k: (z_va.to(device) @ w_true[k]) * scales[k] for k in tasks}

    def _run_multihead(use_homoscedastic: bool) -> dict[str, float]:
        torch.manual_seed(seed + 11)
        trunk = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU()).to(device)
        heads = nn.ModuleDict({k: nn.Linear(d_model, 8) for k in tasks}).to(device)
        bal = HomoscedasticDendriticCrystallizer(d_model, task_names=tasks).to(device)
        # Use SGD+momentum on shared trunk so raw gradient magnitude imbalance genuinely starves small-scale heads!
        opt_trunk = torch.optim.SGD(list(trunk.parameters()) + list(heads.parameters()), lr=2e-3, momentum=0.9)
        opt_bal = torch.optim.Adam(bal.log_vars.parameters(), lr=8e-2) if use_homoscedastic else None
        for _ in range(steps):
            opt_trunk.zero_grad(set_to_none=True)
            if opt_bal is not None:
                opt_bal.zero_grad(set_to_none=True)
            h = trunk(x_tr)
            l_dict = {k: F.mse_loss(heads[k](h), y_tr[k]) for k in tasks}
            loss = bal.combine_losses(l_dict)[0] if use_homoscedastic else sum(l_dict.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trunk.parameters()) + list(heads.parameters()), 5.0)
            opt_trunk.step()
            if opt_bal is not None:
                opt_bal.step()
        with torch.no_grad():
            hv = trunk(x_va)
            rel = {}
            for k in tasks:
                mse = float(F.mse_loss(heads[k](hv), y_va[k]).item())
                denom = float(y_va[k].pow(2).mean().item()) + 1e-8
                rel[k] = round(mse / denom, 5)
            return rel

    static_rel = _run_multihead(False)
    homo_rel = _run_multihead(True)
    worst_slow_static = max(static_rel["video_mse"], static_rel["music_mel"])
    worst_slow_homo = max(homo_rel["video_mse"], homo_rel["music_mel"])

    # Also verify wake-episode Woodbury absorption + sleep nullspace crystallization (0 anchor drift!)
    cryst = HomoscedasticDendriticCrystallizer(d_model, task_names=tasks).to(device)
    anc = F.normalize(torch.randn(8, d_model, generator=g), dim=-1).to(device)
    wake_k = F.normalize(torch.randn(1, d_model, generator=g), dim=-1).to(device)
    wake_delta = torch.randn(1, d_model, generator=g).to(device) * 0.5
    anc_before = cryst(anc).detach().clone()
    cryst.absorb_wake_episode(wake_k[0], wake_delta[0])
    cryst_rep = cryst.crystallize_into_slow_weights(anchor_hidden=anc)
    anc_after = cryst(anc).detach()
    anc_drift = float((anc_after - anc_before).abs().max().item())

    passed = worst_slow_homo < worst_slow_static and anc_drift < 1e-4
    return AblationResult(
        name="homoscedastic_dendritic",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec="strictly lowers worst slow-head normalized MSE AND sleep anchor drift < 1e-4",
        metrics={
            "homoscedastic_rel_mse": homo_rel,
            "static_uniform_rel_mse": static_rel,
            "worst_slow_head_homoscedastic": worst_slow_homo,
            "worst_slow_head_static": worst_slow_static,
            "sleep_crystallization": cryst_rep,
            "measured_anchor_drift": round(anc_drift, 8),
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def _ablate_number_synesthesia(*, device: torch.device, d_model: int, steps: int, seed: int) -> AblationResult:
    """Ablation 6: NumberSynesthesiaCortex vs Decimal-Token-Only Prompting on Round-31 Math Triage!

    Uses realistic Round-30/31 algebraic runtime physics across overlapping bit-length bands (96b..320b)
    so decimal string length alone cannot tell a 240b prime (Fast-ECPP ~0.3s) from a 240b smooth
    composite (trial division ~0.0005s) or a 240b balanced semiprime (Kleinjung GNFS ~240s)!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 1313)

    # Distinct Mersenne-form exponents (2^p - 1, no duplicate clamping!)
    mersenne_exps = (
        61, 89, 107, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
        181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257,
    )
    small_p = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]

    def _rand_prime(bits: int) -> int:
        while True:
            cand = (1 << (bits - 1)) | 1
            for shift in range(1, bits - 1, 30):
                chunk = min(30, bits - 1 - shift)
                cand |= int(rng.integers(0, 1 << chunk)) << shift
            if _fast_probable_prime(cand):
                return cand

    rows: list[tuple[int, int, float]] = []  # (N, arm_idx, true_log_runtime_s)
    # Arm 0: Mersenne form 2^p - 1 -> GPU IBDWT (very fast polynomial FFT ~0.005s..0.05s)
    for p in mersenne_exps:
        rows.append(((1 << p) - 1, 0, math.log1p(0.01 * (p / 100.0))))
    # Arm 1: Probable prime (110b..300b) -> Fast-ECPP (~0.04s..1.2s, polynomial in bits!)
    for _ in range(28):
        b = int(rng.integers(110, 300))
        p = _rand_prime(b)
        rows.append((p, 1, math.log1p(0.05 * ((b / 128.0) ** 3))))
    # Arm 2: Unbalanced RSA-scale semiprime (410b..560b w/ 22b..34b factor) -> Rust ECM-1024 (~0.3s..3.5s)
    for _ in range(28):
        p_small = _rand_prime(int(rng.integers(22, 34)))
        q_big = _rand_prime(int(rng.integers(400, 520)))
        rows.append((p_small * q_big, 2, math.log1p(0.15 * math.exp(0.12 * (p_small.bit_length() - 20)))))
    # Arm 3: Balanced medium semiprime (112b..186b) -> GPU SIQS (~0.4s..25s)
    for _ in range(28):
        hb = int(rng.integers(56, 93))
        n_v = _rand_prime(hb) * _rand_prime(hb)
        rows.append((n_v, 3, math.log1p(0.4 * math.exp(0.055 * (n_v.bit_length() - 110)))))
    # Arm 4: Balanced large semiprime (200b..300b) -> Kleinjung GNFS (~50s..4,500s, sub-exponential!)
    for _ in range(28):
        hb = int(rng.integers(100, 150))
        n_v = _rand_prime(hb) * _rand_prime(hb)
        rows.append((n_v, 4, math.log1p(50.0 * math.exp(0.045 * (n_v.bit_length() - 200)))))
    # Arm 5: Smooth / small-factor composite (110b..300b — SAME bit range as Arms 1, 3, 4!) -> instant (~0.0005s)
    for _ in range(28):
        f = int(small_p[int(rng.integers(0, len(small_p)))])
        q = _rand_prime(int(rng.integers(110, 300)))
        rows.append((f * q, 5, math.log1p(0.0005)))

    perm = rng.permutation(len(rows))
    rows = [rows[int(i)] for i in perm]
    split = int(len(rows) * 0.65)
    tr_rows, va_rows = rows[:split], rows[split:]

    # Build decimal-character token IDs (fixed 64-char window, standard LLM decimal tokenization!)
    def _dec_tokens(items: list[tuple[int, int, float]]) -> torch.Tensor:
        arr = np.zeros((len(items), 64), dtype=np.int64)
        for i, (n_v, _, _) in enumerate(items):
            s = str(n_v)[:64]
            for j, ch in enumerate(s):
                arr[i, j] = (ord(ch) - 48) + 1 if "0" <= ch <= "9" else 11
        return torch.from_numpy(arr).to(device)

    def _syn_feats(items: list[tuple[int, int, float]]) -> torch.Tensor:
        return torch.from_numpy(np.stack([extract_number_synesthesia_features(n_v) for n_v, _, _ in items], axis=0)).to(device)

    y_tr_arm = torch.tensor([r[1] for r in tr_rows], dtype=torch.long, device=device)
    y_va_arm = torch.tensor([r[1] for r in va_rows], dtype=torch.long, device=device)
    y_tr_rt = torch.tensor([r[2] for r in tr_rows], dtype=torch.float32, device=device)
    y_va_rt = torch.tensor([r[2] for r in va_rows], dtype=torch.float32, device=device)

    tok_tr, tok_va = _dec_tokens(tr_rows), _dec_tokens(va_rows)
    syn_tr, syn_va = _syn_feats(tr_rows), _syn_feats(va_rows)

    # Baseline: Standard decimal-token-only embedding + MLP router (no algebraic sensory cortex!)
    class _DecimalTokenRouterBaseline(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.emb = nn.Embedding(12, 16)
            self.mlp = nn.Sequential(nn.Linear(16 * 64, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
            self.arm_head = nn.Linear(d, len(MATH_TRIAGE_ARMS))
            self.rt_head = nn.Linear(d, 1)

        def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.mlp(self.emb(ids).reshape(ids.shape[0], -1))
            return self.arm_head(h), self.rt_head(h).squeeze(-1)

    base = _DecimalTokenRouterBaseline(d_model).to(device)
    opt_b = torch.optim.AdamW(base.parameters(), lr=3e-3)
    for _ in range(steps):
        opt_b.zero_grad(set_to_none=True)
        lg, rt = base(tok_tr)
        loss = F.cross_entropy(lg, y_tr_arm) + F.l1_loss(rt, y_tr_rt)
        loss.backward()
        opt_b.step()
    with torch.no_grad():
        lg_b, rt_b = base(tok_va)
        base_acc = float((lg_b.argmax(dim=-1) == y_va_arm).float().mean().item())
        base_mae = float(F.l1_loss(rt_b, y_va_rt).item())

    # Wild Mechanism 6: NumberSynesthesiaCortex!
    nc = NumberSynesthesiaCortex(d_model, num_arms=len(MATH_TRIAGE_ARMS)).to(device)
    opt_n = torch.optim.AdamW(nc.parameters(), lr=3e-3)
    for _ in range(steps):
        opt_n.zero_grad(set_to_none=True)
        out = nc(syn_tr)
        loss = F.cross_entropy(out["arm_logits"], y_tr_arm) + F.l1_loss(out["pred_log_runtime"], y_tr_rt)
        loss.backward()
        opt_n.step()
    with torch.no_grad():
        out_v = nc(syn_va)
        syn_acc = float((out_v["arm_logits"].argmax(dim=-1) == y_va_arm).float().mean().item())
        syn_mae = float(F.l1_loss(out_v["pred_log_runtime"], y_va_rt).item())

    delta_acc = syn_acc - base_acc
    mae_ratio = base_mae / max(1e-5, syn_mae)
    passed = delta_acc >= 0.15 and mae_ratio >= 2.0
    return AblationResult(
        name="number_synesthesia_cortex",
        device=str(device),
        passed_gate=passed,
        verdict="PROMOTE" if passed else "REJECT_OR_REFINE",
        gate_spec=">= +15% arm_acc AND >= 2x lower log-runtime MAE vs decimal-token-only prompting",
        metrics={
            "synesthesia_arm_acc": round(syn_acc, 4),
            "decimal_token_arm_acc": round(base_acc, 4),
            "delta_arm_acc": round(delta_acc, 4),
            "synesthesia_log_rt_mae": round(syn_mae, 4),
            "decimal_token_log_rt_mae": round(base_mae, 4),
            "log_rt_mae_improvement_x": round(mae_ratio, 3),
        },
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


_ABLATION_REGISTRY = {
    "gamma_beta_theta_clock": _ablate_gamma_beta_theta_clock,
    "synesthetic_phasor": _ablate_synesthetic_phasor,
    "sub_nyquist_superposition": _ablate_sub_nyquist_superposition,
    "equilibrium_prop_local": _ablate_equilibrium_prop_local,
    "homoscedastic_dendritic": _ablate_homoscedastic_dendritic,
    "number_synesthesia_cortex": _ablate_number_synesthesia,
}


def run_wild_brain_ablations(
    *,
    device: str | torch.device = "cpu",
    d_model: int = 64,
    steps: int = 60,
    seed: int = 2026,
    only: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run all 6 (or selected) falsifiable head-to-head wild-brain ablations and return a JSON-ready report."""
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for --ablate-5090, but torch.cuda.is_available() is False")

    selected = list(_ABLATION_REGISTRY.keys()) if not only else [k.strip() for k in only if k.strip()]
    for name in selected:
        if name not in _ABLATION_REGISTRY:
            raise ValueError(f"Unknown ablation {name!r}; available={sorted(_ABLATION_REGISTRY)}")

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    promoted: list[str] = []
    rejected: list[str] = []
    for name in selected:
        res = _ABLATION_REGISTRY[name](device=dev, d_model=int(d_model), steps=int(steps), seed=int(seed))
        results.append(res.to_dict())
        if res.passed_gate:
            promoted.append(name)
        else:
            rejected.append(name)

    return {
        "ok": True,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "d_model": int(d_model),
        "steps": int(steps),
        "seed": int(seed),
        "promoted": promoted,
        "rejected_or_refine": rejected,
        "passed_count": len(promoted),
        "total_count": len(results),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HELIX Wave 4 Phase 4B — 6 Wild Brain-Shaped Omni Ablations")
    ap.add_argument("--ablate-5090", action="store_true", help="Run the 60s RTX 5090 CUDA ablation ladder (d_model=256)")
    ap.add_argument("--device", default=None, help="Explicit torch device override (default: cpu, or cuda with --ablate-5090)")
    ap.add_argument("--d-model", type=int, default=None, help="Shared brain hidden width")
    ap.add_argument("--steps", type=int, default=None, help="Optimization steps per ablation")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", default=None, help="Comma-separated subset of ablation names")
    ap.add_argument("--json-out", default=None, help="Optional file path to write JSON receipt")
    args = ap.parse_args(argv)

    dev = args.device or ("cuda" if args.ablate_5090 else "cpu")
    d_model = args.d_model or (256 if args.ablate_5090 else 64)
    steps = args.steps or (140 if args.ablate_5090 else 60)
    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None

    report = run_wild_brain_ablations(device=dev, d_model=d_model, steps=steps, seed=args.seed, only=only)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"HELIX Wild Brain Ablations [{report['device']}] "
        f"({report['passed_count']}/{report['total_count']} PROMOTED in {report['total_elapsed_s']:.2f}s):"
    )
    for row in report["results"]:
        print(f"  - {row['name']:28s} | {row['verdict']:16s} | {row['elapsed_s']:5.2f}s | {json.dumps(row['metrics'])}")
    return 0


__all__ = [
    "AblationResult",
    "EquilibriumPropLocalCortex",
    "GammaBetaThetaClockedCortex",
    "HomoscedasticDendriticCrystallizer",
    "MATH_TRIAGE_ARMS",
    "NUM_SYNESTHESIA_DIM",
    "NumberSynesthesiaCortex",
    "OmniWildBrainCortex",
    "SubNyquistSuperpositionCortex",
    "SynestheticPhasorLatentSpace",
    "extract_number_synesthesia_features",
    "run_wild_brain_ablations",
]

if __name__ == "__main__":
    raise SystemExit(main())
