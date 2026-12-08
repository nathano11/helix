"""Blackwell-Ready Fused Hadamard K4/V2 + 1-Bit XNOR-POPCNT + YaRN-4x 4M-Context GQA Attention Engine.

Productionizes HELIX's Pass-2/3/4 4,194,304-token (4M) memory-barrier breakthroughs into a single
PyTorch-native, torch.compile-compatible, Blackwell-ready GQA attention cache for Qwen4-35B-A3B's
10 full-attention layers (16 Q heads, 2 KV heads -> 8:1 GQA, head_dim=256, partial_rotary_dim=64):

  1. Exact Algebraic Hadamard-Domain Attention (2,048x Fewer Transforms, ZERO Extra Error):
     Because the normalized Walsh-Hadamard matrix H satisfies H^T H = I:
       - Key inner products:  (H q)^T (H k) = q^T k     (ZERO inverse FWHT on retrieved K!)
       - Value aggregation :  sum_j a_j v_j = H^T (sum_j a_j (H v_j))
                                                        (ZERO inverse FWHT on retrieved V!)
     Instead of running 2*(S + W + B) inverse FWHTs per decode step (e.g. 4,096 transforms/head),
     this engine runs EXACTLY 2 FWHTs per head: 1 forward FWHT on q, 1 inverse FWHT on the final
     aggregated output!

  2. Asymmetric Packed K4/V2 Storage + Packed uint64 1-Bit XNOR-POPCNT Index:
     - Keys K_rot  : symmetric per-group-32 int4 (2 values/byte nibble-packed) + fp16 scale
                     -> 0.5625 B/elem (exact match to SparkOmniBrain hadamard_int4!).
     - Values V_rot: asymmetric 4-level optimal Gaussian Lloyd-Max int2 (4 values/byte crumb-packed)
                     + fp16 scale -> 0.3125 B/elem (exact match to hadamard_int2!).
     - Coarse Index: 1-bit sign(H k) packed into uint64 words (4 x uint64 = 32 B/token/KV-head!),
                     searched via exact 64-bit SWAR POPCNT on CPU/PyTorch OR fused Triton `tl.popc`
                     kernel on NVIDIA Blackwell / Ampere+ CUDA GPUs!

  3. StreamingLLM Stability + Needle-in-4M Recall:
     - Always retains first `n_sinks` attention sink tokens + last `local_window` tokens verbatim,
       plus Top-B distant tokens ranked by 1-bit XNOR-POPCNT Hamming similarity!
     - Integrates exact Qwen4 YaRN-4x RoPE (head_dim=256, rotary_dim=64, 1M -> 4M, mscale=1.138629).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .frontier_sorcery import YaRN4MRoPE

# Optimal 4-level Lloyd-Max centroids for standard normal N(0, 1) (after FWHT Gaussianization!)
_GAUSS_INT2_CENTROIDS = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
_GAUSS_INT2_THRESHOLDS = (-0.9815988, 0.0, 0.9815988)

# Optional Blackwell Triton fused 1-bit XNOR-POPCNT kernel (auto-activated on CUDA + triton!)
_TRITON_AVAILABLE = False
_triton_xnor_popcnt_kernel: Any = None
try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    @triton.jit
    def _triton_xnor_hamming_kernel(
        q_ptr,          # (H_q, W) int64 (viewed from uint64 bit pattern)
        k_ptr,          # (H_kv, N, W) int64
        out_ptr,        # (H_q, N) int32 -> exact match count (D - popcnt(q ^ k))
        n_tokens,       # runtime int32 -> ZERO per-token Triton re-JIT!
        n_words: tl.constexpr,
        gqa_group: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_n = tl.program_id(1)
        kv_h = pid_h // gqa_group
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_tokens

        hamming = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for w in tl.static_range(0, n_words):
            qw = tl.load(q_ptr + pid_h * n_words + w)
            kw = tl.load(k_ptr + (kv_h * n_tokens + offs_n) * n_words + w, mask=mask_n, other=0)
            x = qw ^ kw
            # Split 64-bit XOR into two 32-bit halves for Triton hardware popc
            lo = (x & 0xFFFFFFFF).to(tl.uint32)
            hi = ((x >> 32) & 0xFFFFFFFF).to(tl.uint32)
            hamming += tl.inline_asm_elementwise(
                "popc.b32 $0, $1;", "=r,r", [lo], dtype=tl.int32, is_pure=True, pack=1
            )
            hamming += tl.inline_asm_elementwise(
                "popc.b32 $0, $1;", "=r,r", [hi], dtype=tl.int32, is_pure=True, pack=1
            )
        matches = head_dim - hamming
        tl.store(out_ptr + pid_h * n_tokens + offs_n, matches, mask=mask_n)

    _triton_xnor_popcnt_kernel = _triton_xnor_hamming_kernel
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


def fwht_torch(x: torch.Tensor) -> torch.Tensor:
    """Canonical normalized orthogonal Fast Walsh-Hadamard Transform along the last dim (power-of-2).

    Preserves exact float64 precision when input is float64 (used by compressed-sensing OMP!) and
    runs in fast float32 on CPU/CUDA otherwise. Exact self-inverse: fwht_torch(fwht_torch(x)) == x.
    """
    d = int(x.shape[-1])
    if d < 1 or (d & (d - 1)) != 0:
        raise ValueError(f"fwht_torch requires power-of-2 last dim, got {d}")
    orig_shape = x.shape
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.reshape(-1, d).to(work_dtype)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    y = y * (1.0 / math.sqrt(float(d)))
    return y.reshape(orig_shape).to(dtype=x.dtype)


_BIT_WEIGHTS_CACHE: dict[torch.device, torch.Tensor] = {}


def _byte_popcnt_lut(device: torch.device) -> torch.Tensor:
    """256-entry uint8 popcount lookup table for exact branchless PyTorch bit counting."""
    lut = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int16, device=device)
    return lut


def pack_sign_bits_u8(x: torch.Tensor) -> torch.Tensor:
    """Pack sign(x >= 0) along last dim (multiple of 8) into uint8 bytes (D // 8 bytes/vector)."""
    d = int(x.shape[-1])
    if (d % 8) != 0:
        raise ValueError(f"Last dim must be a multiple of 8, got {d}")
    bits = (x >= 0).to(torch.uint8).reshape(*x.shape[:-1], d // 8, 8)
    weights = _BIT_WEIGHTS_CACHE.get(x.device)
    if weights is None:
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=x.device)
        _BIT_WEIGHTS_CACHE[x.device] = weights
    return (bits * weights).sum(dim=-1, dtype=torch.uint8)


def pack_k_int4_groups(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group-32 int4 nibble packing: 2 values per uint8 byte + fp16 scale.

    Maps [-7, +7] -> unsigned nibble [0, 14] stored 2-per-byte -> exact 0.5625 B/element!
    """
    d = int(x.shape[-1])
    if (d % group_size) != 0 or (group_size % 2) != 0:
        raise ValueError(f"dim {d} must be divisible by even group_size {group_size}")
    n_groups = d // group_size
    xf = x.to(torch.float32).reshape(*x.shape[:-1], n_groups, group_size)
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    scale = (max_abs / 7.0).squeeze(-1).to(torch.float16)  # (..., n_groups)
    q = torch.round(xf / (scale.to(torch.float32).unsqueeze(-1).clamp_min(1e-7))).clamp(-7.0, 7.0)
    u = (q + 7.0).to(torch.uint8).reshape(*x.shape[:-1], d // 2, 2)
    packed = (u[..., 0] & 0x0F) | ((u[..., 1] & 0x0F) << 4)
    return packed, scale


def unpack_k_int4_groups(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Unpack nibble-packed int4 keys back to float32 inside the Hadamard domain."""
    lo = (packed & 0x0F).to(torch.float32) - 7.0
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.0
    full = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    n_groups = scale.shape[-1]
    full = full.reshape(*packed.shape[:-1], n_groups, group_size)
    return (full * scale.to(torch.float32).unsqueeze(-1)).reshape(*packed.shape[:-1], n_groups * group_size)


def pack_v_int2_groups(x: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal Gaussian Lloyd-Max 2-bit crumb packing: 4 values per uint8 byte + fp16 RMS scale.

    After FWHT, values follow N(0, sigma^2); quantizing x/sigma to {-1.5104, -0.4528, +0.4528, +1.5104}
    minimizes L2 distortion at exact 0.3125 B/element!
    """
    d = int(x.shape[-1])
    if (d % group_size) != 0 or (group_size % 4) != 0:
        raise ValueError(f"dim {d} must be divisible by group_size {group_size} (multiple of 4)")
    n_groups = d // group_size
    xf = x.to(torch.float32).reshape(*x.shape[:-1], n_groups, group_size)
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True).clamp_min(1e-12))
    scale = rms.squeeze(-1).to(torch.float16)
    xn = xf / scale.to(torch.float32).unsqueeze(-1).clamp_min(1e-7)
    t0, t1, t2 = _GAUSS_INT2_THRESHOLDS
    codes = (
        (xn >= t0).to(torch.uint8)
        + (xn >= t1).to(torch.uint8)
        + (xn >= t2).to(torch.uint8)
    ).reshape(*x.shape[:-1], d // 4, 4)
    packed = (
        (codes[..., 0] & 0x03)
        | ((codes[..., 1] & 0x03) << 2)
        | ((codes[..., 2] & 0x03) << 4)
        | ((codes[..., 3] & 0x03) << 6)
    )
    return packed, scale


def unpack_v_int2_groups(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Unpack 2-bit Lloyd-Max crumbs back to float32 inside the Hadamard domain."""
    lut = torch.tensor(_GAUSS_INT2_CENTROIDS, dtype=torch.float32, device=packed.device)
    c0 = packed & 0x03
    c1 = (packed >> 2) & 0x03
    c2 = (packed >> 4) & 0x03
    c3 = (packed >> 6) & 0x03
    codes = torch.stack((c0, c1, c2, c3), dim=-1).long()
    vals = lut[codes].reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    n_groups = scale.shape[-1]
    vals = vals.reshape(*packed.shape[:-1], n_groups, group_size)
    return (vals * scale.to(torch.float32).unsqueeze(-1)).reshape(*packed.shape[:-1], n_groups * group_size)


@dataclass
class Blackwell4MConfig:
    """Exact Qwen4-35B-A3B full-attention GQA + YaRN-4x + Hadamard K4/V2 configuration."""
    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    group_size: int = 32
    orig_max_pos: int = 1_048_576
    target_max_pos: int = 4_194_304
    rope_theta: float = 10_000_000.0
    n_sinks: int = 4
    local_window: int = 64
    top_b_distant: int = 128
    use_yarn_rope: bool = True


class Blackwell4MHadamardCache:
    """Drop-in single-layer 4M-context GQA cache fusing YaRN-4x + XNOR-POPCNT + Hadamard K4/V2.

    Stores:
      - k_packed : (H_kv, N, D/2) uint8    [0.50 B/elem]
      - k_scales : (H_kv, N, D/G) fp16     [0.0625 B/elem]
      - v_packed : (H_kv, N, D/4) uint8    [0.25 B/elem]
      - v_scales : (H_kv, N, D/G) fp16     [0.0625 B/elem]
      - k_signs  : (H_kv, N, D/8) uint8    [0.125 B/elem = 32 B/token/KV-head!]
    """

    def __init__(self, cfg: Blackwell4MConfig | None = None, *, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg or Blackwell4MConfig()
        if (self.cfg.num_q_heads % self.cfg.num_kv_heads) != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        self.gqa_group = self.cfg.num_q_heads // self.cfg.num_kv_heads
        self.device = torch.device(device)
        self.seq_len = 0

        self.yarn = YaRN4MRoPE(
            head_dim=self.cfg.head_dim,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            orig_max_pos=self.cfg.orig_max_pos,
            target_max_pos=self.cfg.target_max_pos,
            rope_theta=self.cfg.rope_theta,
        )
        self._popcnt_lut = _byte_popcnt_lut(self.device)

        # Pre-allocated geometrically growing backing buffers -> O(1) amortized append (NO O(N^2) torch.cat!)
        self._cap = 0
        self._buf_k_packed: torch.Tensor | None = None
        self._buf_k_scales: torch.Tensor | None = None
        self._buf_v_packed: torch.Tensor | None = None
        self._buf_v_scales: torch.Tensor | None = None
        self._buf_k_signs: torch.Tensor | None = None
        self._flat_dirty = False
        self._k_packed: torch.Tensor | None = None
        self._k_scales: torch.Tensor | None = None
        self._v_packed: torch.Tensor | None = None
        self._v_scales: torch.Tensor | None = None
        self._k_signs: torch.Tensor | None = None

    def _ensure_capacity(self, needed: int, kp: torch.Tensor, ks: torch.Tensor, vp: torch.Tensor, vs: torch.Tensor, ksign: torch.Tensor) -> None:
        if needed <= self._cap and self._buf_k_packed is not None:
            return
        new_cap = max(needed, max(256, self._cap * 2))
        h_kv = self.cfg.num_kv_heads
        nb_kp = torch.empty((h_kv, new_cap, kp.shape[-1]), dtype=kp.dtype, device=self.device)
        nb_ks = torch.empty((h_kv, new_cap, ks.shape[-1]), dtype=ks.dtype, device=self.device)
        nb_vp = torch.empty((h_kv, new_cap, vp.shape[-1]), dtype=vp.dtype, device=self.device)
        nb_vs = torch.empty((h_kv, new_cap, vs.shape[-1]), dtype=vs.dtype, device=self.device)
        nb_sn = torch.empty((h_kv, new_cap, ksign.shape[-1]), dtype=ksign.dtype, device=self.device)
        if self.seq_len > 0 and self._buf_k_packed is not None:
            nb_kp[:, : self.seq_len, :] = self._buf_k_packed[:, : self.seq_len, :]
            nb_ks[:, : self.seq_len, :] = self._buf_k_scales[:, : self.seq_len, :]
            nb_vp[:, : self.seq_len, :] = self._buf_v_packed[:, : self.seq_len, :]
            nb_vs[:, : self.seq_len, :] = self._buf_v_scales[:, : self.seq_len, :]
            nb_sn[:, : self.seq_len, :] = self._buf_k_signs[:, : self.seq_len, :]
        self._buf_k_packed, self._buf_k_scales = nb_kp, nb_ks
        self._buf_v_packed, self._buf_v_scales = nb_vp, nb_vs
        self._buf_k_signs = nb_sn
        self._cap = new_cap

    def _apply_yarn_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply exact float64-phase partial-rotary YaRN-4x RoPE to (H, T, D) tensor on device."""
        if not self.cfg.use_yarn_rope:
            return x
        return self.yarn.apply(x, positions.unsqueeze(0))

    @torch.no_grad()
    def append(self, k: torch.Tensor, v: torch.Tensor, *, start_pos: int | None = None) -> int:
        """Rotate new keys/values via YaRN-4x + FWHT, pack to K4/V2 + 1-bit XNOR index, and append in O(T)."""
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(f"Expected k, v of shape (H_kv, T, D), got {tuple(k.shape)} vs {tuple(v.shape)}")
        h_kv, t_new, d = k.shape
        if h_kv != self.cfg.num_kv_heads or d != self.cfg.head_dim:
            raise ValueError(f"Shape mismatch: expected ({self.cfg.num_kv_heads}, T, {self.cfg.head_dim}), got {tuple(k.shape)}")

        pos0 = self.seq_len if start_pos is None else int(start_pos)
        positions = torch.arange(pos0, pos0 + t_new, device=self.device, dtype=torch.long)
        k_dev = k.to(device=self.device, dtype=torch.float32)
        v_dev = v.to(device=self.device, dtype=torch.float32)

        k_rope = self._apply_yarn_rope(k_dev, positions)
        k_rot = fwht_torch(k_rope)
        v_rot = fwht_torch(v_dev)

        kp, ks = pack_k_int4_groups(k_rot, self.cfg.group_size)
        vp, vs = pack_v_int2_groups(v_rot, self.cfg.group_size)
        ksign = pack_sign_bits_u8(k_rot)

        end = self.seq_len + int(t_new)
        self._ensure_capacity(end, kp, ks, vp, vs, ksign)
        assert self._buf_k_packed is not None and self._buf_k_scales is not None
        assert self._buf_v_packed is not None and self._buf_v_scales is not None
        assert self._buf_k_signs is not None
        self._buf_k_packed[:, self.seq_len : end, :] = kp
        self._buf_k_scales[:, self.seq_len : end, :] = ks
        self._buf_v_packed[:, self.seq_len : end, :] = vp
        self._buf_v_scales[:, self.seq_len : end, :] = vs
        self._buf_k_signs[:, self.seq_len : end, :] = ksign
        self.seq_len = end
        self._flat_dirty = True
        return self.seq_len

    def _materialize(self) -> None:
        if not self._flat_dirty and self._k_packed is not None:
            return
        assert self._buf_k_packed is not None and self._buf_k_scales is not None
        assert self._buf_v_packed is not None and self._buf_v_scales is not None
        assert self._buf_k_signs is not None
        # Zero-copy slice views into pre-allocated geometric backing buffer!
        self._k_packed = self._buf_k_packed[:, : self.seq_len, :]
        self._k_scales = self._buf_k_scales[:, : self.seq_len, :]
        self._v_packed = self._buf_v_packed[:, : self.seq_len, :]
        self._v_scales = self._buf_v_scales[:, : self.seq_len, :]
        self._k_signs = self._buf_k_signs[:, : self.seq_len, :]
        self._flat_dirty = False

    def _xnor_match_scores(self, q_signs_u8: torch.Tensor) -> torch.Tensor:
        """Compute exact 1-bit XNOR-POPCNT match counts in [0, D] between q_signs (H_q, D/8) & cached k_signs.

        Auto-dispatches to fused Blackwell Triton `popc.b32` kernel on CUDA when Triton is available;
        uses exact branchless 256-byte LUT POPCNT on CPU / non-Triton PyTorch (bit-for-bit identical!).
        """
        assert self._k_signs is not None
        h_q = q_signs_u8.shape[0]
        n_tok = self._k_signs.shape[1]
        d = self.cfg.head_dim

        if _TRITON_AVAILABLE and q_signs_u8.is_cuda and self._k_signs.is_cuda and (d % 64) == 0:
            n_words = d // 64
            q_i64 = q_signs_u8.contiguous().view(torch.int64).reshape(h_q, n_words)
            k_i64 = self._k_signs.contiguous().view(torch.int64).reshape(self.cfg.num_kv_heads, n_tok, n_words)
            out = torch.empty((h_q, n_tok), dtype=torch.int32, device=q_signs_u8.device)
            block_n = 256
            grid = (h_q, (n_tok + block_n - 1) // block_n)
            _triton_xnor_popcnt_kernel[grid](
                q_i64, k_i64, out,
                n_tokens=n_tok,
                n_words=n_words,
                gqa_group=self.gqa_group,
                head_dim=d,
                BLOCK_N=block_n,
            )
            return out

        # Bit-exact PyTorch fallback (broadcasted across GQA group without duplicating k_signs!)
        d_bytes = q_signs_u8.shape[-1]
        q_grp = q_signs_u8.view(self.cfg.num_kv_heads, self.gqa_group, 1, d_bytes)
        xor_bytes = torch.bitwise_xor(q_grp, self._k_signs.unsqueeze(1)).to(torch.int32)
        hamming = self._popcnt_lut.to(q_signs_u8.device)[xor_bytes].sum(dim=-1, dtype=torch.int32)
        return (d - hamming).reshape(h_q, n_tok)

    @torch.no_grad()
    def truncate(self, new_len: int) -> int:
        """O(1) zero-copy KV cache truncation for speculative decoding / MCTS backtracking."""
        target = max(0, min(int(new_len), self.seq_len))
        if target == self.seq_len:
            return self.seq_len
        self.seq_len = target
        self._flat_dirty = True
        if self._buf_k_packed is not None:
            self._materialize()
        return self.seq_len

    @torch.no_grad()
    def attend(
        self,
        q: torch.Tensor,
        *,
        position: int | None = None,
        exact_full_scan: bool = False,
        tile_size: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run single-step decode GQA attention over up to 4M tokens using ONLY 2 FWHTs per head!

        Args:
            q: (H_q, 1, D) or (H_q, D)
            position: absolute position index of q (defaults to seq_len - 1)
            exact_full_scan: if True, attends over all cached tokens (for accuracy verification);
                             if False, uses Sinks + Local Window + Top-B XNOR-POPCNT selection!

        Returns:
            output: (H_q, D) float32 attention output
            telemetry: dict with transform savings, attended tokens, and timing
        """
        if self.seq_len == 0:
            raise RuntimeError("Cache is empty; call append() before attend()")
        self._materialize()
        assert self._k_packed is not None and self._k_scales is not None
        assert self._v_packed is not None and self._v_scales is not None

        t0 = time.perf_counter()
        squeeze = q.ndim == 2
        q_3d = q.unsqueeze(1) if squeeze else q
        if q_3d.shape != (self.cfg.num_q_heads, 1, self.cfg.head_dim):
            raise ValueError(f"Expected q shape ({self.cfg.num_q_heads}, 1, {self.cfg.head_dim}), got {tuple(q_3d.shape)}")

        pos_val = (self.seq_len - 1) if position is None else int(position)
        pos_t = torch.tensor([pos_val], device=self.device, dtype=torch.long)
        q_dev = q_3d.to(device=self.device, dtype=torch.float32)

        # Transform #1 (ONLY forward FWHT on q!):
        q_rope = self._apply_yarn_rope(q_dev, pos_t)  # (H_q, 1, D)
        q_rot = fwht_torch(q_rope).squeeze(1)         # (H_q, D)

        n_tok = self.seq_len
        h_q = self.cfg.num_q_heads
        d = self.cfg.head_dim
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        if exact_full_scan or n_tok <= (self.cfg.n_sinks + self.cfg.local_window + self.cfg.top_b_distant):
            # Attend over all tokens directly in Hadamard domain (still ZERO inverse FWHT on K or V!)
            sel_indices = torch.arange(n_tok, device=self.device, dtype=torch.long).unsqueeze(0).expand(h_q, n_tok)
            xnor_used = False
        else:
            xnor_used = True
            q_signs = pack_sign_bits_u8(q_rot)                 # (H_q, D/8)
            matches = self._xnor_match_scores(q_signs)         # (H_q, N)
            n_sinks = min(self.cfg.n_sinks, n_tok)
            local_start = max(n_sinks, n_tok - self.cfg.local_window)
            # Exclude sinks & local window from distant Top-B competition so slots aren't duplicated
            dist_scores = matches.clone()
            dist_scores[:, :n_sinks] = -1
            dist_scores[:, local_start:] = -1
            b_k = min(self.cfg.top_b_distant, max(0, local_start - n_sinks))
            parts = []
            if n_sinks > 0:
                parts.append(torch.arange(0, n_sinks, device=self.device).unsqueeze(0).expand(h_q, -1))
            if b_k > 0:
                _, top_idx = torch.topk(dist_scores, k=b_k, dim=-1, largest=True, sorted=False)
                parts.append(top_idx)
            if local_start < n_tok:
                parts.append(torch.arange(local_start, n_tok, device=self.device).unsqueeze(0).expand(h_q, -1))
            sel_indices = torch.cat(parts, dim=-1)  # (H_q, M_attended)

        m_att = int(sel_indices.shape[1])
        kv_head_base = torch.arange(h_q, device=self.device) // self.gqa_group

        if tile_size is not None and int(tile_size) > 0 and m_att > int(tile_size):
            # Exact FlashAttention-3 / Milakov-Gimelshein Online-Softmax Tiling inside Hadamard domain!
            # Peak dequantized K/V SRAM is O(tile_size) regardless of how large M_attended is!
            ts = int(tile_size)
            m_run = torch.full((h_q,), -float("inf"), dtype=torch.float32, device=self.device)
            l_run = torch.zeros((h_q,), dtype=torch.float32, device=self.device)
            o_run = torch.zeros((h_q, d), dtype=torch.float32, device=self.device)
            n_tiles = 0
            for t_start in range(0, m_att, ts):
                t_end = min(m_att, t_start + ts)
                n_tiles += 1
                idx_t = sel_indices[:, t_start:t_end]                        # (H_q, B_t)
                kvh_t = kv_head_base.unsqueeze(1).expand(h_q, t_end - t_start)
                k_tile = unpack_k_int4_groups(self._k_packed[kvh_t, idx_t], self._k_scales[kvh_t, idx_t], self.cfg.group_size)
                v_tile = unpack_v_int2_groups(self._v_packed[kvh_t, idx_t], self._v_scales[kvh_t, idx_t], self.cfg.group_size)
                s_tile = torch.einsum("hd,hbd->hb", q_rot, k_tile) * inv_sqrt_d
                m_tile = s_tile.amax(dim=-1)
                m_new = torch.maximum(m_run, m_tile)
                exp_old = torch.exp((m_run - m_new).clamp(-80.0, 0.0))
                p_tile = torch.exp((s_tile - m_new.unsqueeze(-1)).clamp(-80.0, 0.0))
                l_new = l_run * exp_old + p_tile.sum(dim=-1)
                o_run = o_run * exp_old.unsqueeze(-1) + torch.einsum("hb,hbd->hd", p_tile, v_tile)
                m_run = m_new
                l_run = l_new
            out_rot = o_run / l_run.clamp_min(1e-12).unsqueeze(-1)
            flash_tiles_used = n_tiles
        else:
            # Gather ONLY the M_attended packed K4/V2 rows per query head (H_q, M, ...)
            kv_head_ids = kv_head_base.unsqueeze(1).expand(h_q, m_att)
            kp_sel = self._k_packed[kv_head_ids, sel_indices]  # (H_q, M, D/2)
            ks_sel = self._k_scales[kv_head_ids, sel_indices]  # (H_q, M, D/G)
            vp_sel = self._v_packed[kv_head_ids, sel_indices]  # (H_q, M, D/4)
            vs_sel = self._v_scales[kv_head_ids, sel_indices]  # (H_q, M, D/G)

            # Dequantize inside Hadamard domain — ZERO inverse FWHT on K or V!
            k_rot_sel = unpack_k_int4_groups(kp_sel, ks_sel, self.cfg.group_size)  # (H_q, M, D)
            v_rot_sel = unpack_v_int2_groups(vp_sel, vs_sel, self.cfg.group_size)  # (H_q, M, D)

            # Exact orthogonal inner product: (H q)^T (H k) == q^T k!
            logits = torch.einsum("hd,hmd->hm", q_rot, k_rot_sel) * inv_sqrt_d
            attn = F.softmax(logits, dim=-1)
            # Exact linear aggregation in Hadamard domain: sum_j a_j (H v_j)
            out_rot = torch.einsum("hm,hmd->hd", attn, v_rot_sel)
            flash_tiles_used = 1

        # Transform #2 (ONLY inverse FWHT on the single output vector per head!):
        out = fwht_torch(out_rot)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        naive_fwhts_per_head = 2 * m_att
        actual_fwhts_per_head = 2
        telemetry = {
            "seq_len": n_tok,
            "attended_tokens": m_att,
            "flash_online_softmax_tiles": flash_tiles_used,
            "xnor_prefilter_used": xnor_used,
            "triton_cuda_active": bool(_TRITON_AVAILABLE and self.device.type == "cuda"),
            "fwhts_per_head_actual": actual_fwhts_per_head,
            "fwhts_per_head_naive": naive_fwhts_per_head,
            "fwht_compute_reduction_x": round(naive_fwhts_per_head / float(actual_fwhts_per_head), 1),
            "elapsed_ms": round(elapsed_ms, 3),
            "selected_indices_head0_sample": sel_indices[0, :8].tolist(),
        }
        return (out if squeeze else out.unsqueeze(1)), telemetry

    def memory_report(self, *, full_attn_layers: int = 10) -> dict[str, Any]:
        """Exact byte accounting for current cache and linear extrapolation to 1M & 4M tokens."""
        self._materialize()
        assert self._k_packed is not None and self._k_scales is not None
        assert self._v_packed is not None and self._v_scales is not None
        assert self._k_signs is not None
        layer_bytes = (
            self._k_packed.numel() * self._k_packed.element_size()
            + self._k_scales.numel() * self._k_scales.element_size()
            + self._v_packed.numel() * self._v_packed.element_size()
            + self._v_scales.numel() * self._v_scales.element_size()
            + self._k_signs.numel() * self._k_signs.element_size()
        )
        bytes_per_tok_per_layer = layer_bytes / max(1, self.seq_len)
        fp16_bytes_per_tok_per_layer = 2 * self.cfg.num_kv_heads * self.cfg.head_dim * 2
        gib = 1024.0 ** 3
        return {
            "seq_len": self.seq_len,
            "layer_bytes_actual": int(layer_bytes),
            "bytes_per_tok_per_layer": round(bytes_per_tok_per_layer, 2),
            "fp16_bytes_per_tok_per_layer": fp16_bytes_per_tok_per_layer,
            "compression_vs_fp16_incl_xnor_index": round(
                fp16_bytes_per_tok_per_layer / max(1.0, bytes_per_tok_per_layer), 3
            ),
            "projected_1m_10layers_gib": round(
                bytes_per_tok_per_layer * 1_048_576 * full_attn_layers / gib, 3
            ),
            "projected_4m_10layers_gib": round(
                bytes_per_tok_per_layer * 4_194_304 * full_attn_layers / gib, 3
            ),
            "xnor_index_only_4m_10layers_gib": round(
                (self.cfg.num_kv_heads * (self.cfg.head_dim // 8)) * 4_194_304 * full_attn_layers / gib, 3
            ),
        }
