"""Wave 40B Proof Tests: `Qwen4DecodeOpProfiler`, `Qwen4CompiledDecodeBlock`,
and `Qwen4CubinLayerCompiler` (CPU + Live RTX 5090 `< 12 MB` VRAM).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.blackwell_fused_mlp_deltanet_supergraph import (
    CANONICAL_DECODE_OPS,
    DEFAULT_BENCH_VRAM_BUDGET_BYTES,
    DEFAULT_PARITY_TOL,
    CompiledDecodeScratchpad,
    CompiledLayerState,
    Qwen4CompiledDecodeBlock,
    Qwen4CubinLayerCompiler,
    Qwen4DecodeOpProfiler,
    SupergraphAddressDriftError,
    build_default_rope_tables,
    compile_decoder_layers,
    compute_amdahl_report,
)
from qwen_learning.hlx_blackwell_cubin_engine import is_cuda_visible_env_enabled
from qwen_learning.settings import REGISTRY as SETTINGS_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fused_mlp_deltanet_supergraph.py"
TEST_PATH = Path(__file__).resolve()
_ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _cuda_test_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


# =============================================================================
# Faithful Multi-Layer Qwen4-Architecture `nn.Module` Harness (Exact HF Math)
# =============================================================================
def _apply_neox_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: (B, H_q, T, D), k: (B, H_kv, T, D), cos/sin: (B, T, D)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = q.shape[-1] // 2

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return x * c + torch.cat((-x2, x1), dim=-1) * s

    return _rot(q), _rot(k)


class _SynthQwen4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            out = out.flatten(-2)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class _SynthQwen4RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dt = hidden_states.dtype
        hf = hidden_states.float()
        hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        out = self.weight * hf.to(dt)
        out = out * F.silu(gate.float())
        return out.to(dt)


class _SynthQwen4GatedResidual(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 16,
        eps: float = 1e-6,
        use_combine: bool = True,
        use_lowrank: bool = True,
    ) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        hc_h = hc_count * hidden_size
        self.hc_norm = _SynthQwen4RMSNorm(hc_h, group_size=hidden_size, eps=eps)
        if use_lowrank:
            self.input_mix_weight_down = nn.Linear(hc_h, hc_lowrank, bias=False)
            self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_h, bias=False)
        else:
            self.input_mix_weight_down = None
            self.input_mix_weight_up = None
        self.block_inject_weight = nn.Linear(hc_h, hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        normed = self.hc_norm(hyper_input)
        if self.input_mix_weight_down is not None and self.input_mix_weight_up is not None:
            mw = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
            mw = torch.sigmoid(self.input_mix_weight_up(mw)).unflatten(-1, (self.hc_count, self.hidden_size))
            mixed = (mw * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        else:
            mixed = normed.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inj = 2.0 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, inj


class _SynthFP8Linear(nn.Module):
    """Lightweight BlackwellFP8Linear-compatible module (`weight_fp8`, `weight_scale`, `bias`)."""

    def __init__(self, weight_f32: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features = int(weight_f32.shape[0])
        self.in_features = int(weight_f32.shape[1])
        row_sc = (weight_f32.abs().amax(dim=1) / 448.0).clamp_min(1e-8).to(torch.float32).contiguous()
        w_fp8 = (weight_f32 / row_sc.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("weight_scale", row_sc)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dq = self.weight_fp8.to(torch.float32) * self.weight_scale.unsqueeze(1)
        b_f32 = self.bias.to(torch.float32) if self.bias is not None else None
        if int(x.numel()) == self.in_features:
            y = (w_dq * x.to(torch.float32).reshape(1, self.in_features)).sum(dim=-1)
            if b_f32 is not None:
                y = y + b_f32
            return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)
        return F.linear(x.to(torch.float32), w_dq, b_f32).to(x.dtype)


class _SynthQwen4GatedDeltaNet(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        layer_idx: int,
        conv_kernel_size: int = 4,
        eps: float = 1e-6,
        delay_sleep_s: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        self.layer_idx = layer_idx
        self.activation = "silu"
        self.delay_sleep_s = float(delay_sleep_s)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads) * 0.1)
        self.A_log = nn.Parameter(torch.zeros(num_v_heads) - 1.5)
        self.norm = _SynthQwen4RMSNormGated(head_v_dim, eps=eps)
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        attention_mask=None,
        **kwargs,
    ) -> torch.Tensor:
        if self.delay_sleep_s > 0.0:
            time.sleep(self.delay_sleep_s)
        bsz, slen, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # (B, C, T)
        z = self.in_proj_z(hidden_states).reshape(bsz, slen, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if cache is not None and slen == 1:
            c_state = cache.get_conv_state(self.layer_idx)
            if c_state is None:
                c_state = torch.zeros(
                    (bsz, self.conv_dim, self.conv_kernel_size),
                    dtype=mixed_qkv.dtype,
                    device=mixed_qkv.device,
                )
            c_win = torch.cat((c_state[:, :, 1:], mixed_qkv.to(c_state.dtype)), dim=-1)
            cache.update_conv_state(mixed_qkv.to(c_state.dtype), self.layer_idx, conv_kernel_size=self.conv_kernel_size)
            c_out = F.conv1d(c_win.float(), self.conv1d.weight.float(), None, groups=self.conv_dim)
            mixed_qkv = F.silu(c_out).to(hidden_states.dtype).transpose(1, 2)
        else:
            c_out = F.conv1d(mixed_qkv, self.conv1d.weight, None, groups=self.conv_dim, padding=self.conv_kernel_size - 1)
            mixed_qkv = F.silu(c_out[:, :, :slen]).transpose(1, 2)

        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(bsz, slen, self.num_k_heads, self.head_k_dim)
        k = k.reshape(bsz, slen, self.num_k_heads, self.head_k_dim)
        v = v.reshape(bsz, slen, self.num_v_heads, self.head_v_dim)
        beta = b.float().sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        # Exact HF `torch_recurrent_gated_delta_rule` recurrence
        if self.num_k_heads != self.num_v_heads:
            q_rep = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            k_rep = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        else:
            q_rep, k_rep = q, k
        q_f = q_rep.transpose(1, 2).float()
        k_f = k_rep.transpose(1, 2).float()
        v_f = v.transpose(1, 2).float()
        beta_f = beta.transpose(1, 2).float()
        g_f = g.transpose(1, 2).float()

        q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6) * (self.head_k_dim**-0.5)
        k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)

        st = (
            cache.get_recurrent_state(self.layer_idx).float().clone()
            if (cache is not None and cache.get_recurrent_state(self.layer_idx) is not None)
            else torch.zeros((bsz, self.num_v_heads, self.head_k_dim, self.head_v_dim), device=hidden_states.device)
        )
        outs = []
        for t in range(slen):
            qt, kt, vt = q_f[:, :, t], k_f[:, :, t], v_f[:, :, t]
            dec = g_f[:, :, t].exp()[..., None, None]
            st = st * dec
            kv_mem = (st * kt.unsqueeze(-1)).sum(dim=-2)
            delta = (vt - kv_mem) * beta_f[:, :, t].unsqueeze(-1)
            st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            outs.append((st * qt.unsqueeze(-1)).sum(dim=-2))
        if cache is not None:
            cache.update_recurrent_state(st, self.layer_idx)
        core = torch.stack(outs, dim=2).transpose(1, 2).contiguous().to(hidden_states.dtype)
        normed = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(bsz, slen, -1)
        return self.out_proj(normed)


class _SynthQwen4Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_idx: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_q_heads // num_kv_heads
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _SynthQwen4RMSNorm(head_dim, eps=eps)
        self.k_norm = _SynthQwen4RMSNorm(head_dim, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask=None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        inp_sh = hidden_states.shape[:-1]
        h_sh = (*inp_sh, -1, self.head_dim)
        q, gate = torch.chunk(self.q_proj(hidden_states).view(*inp_sh, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*inp_sh, -1)
        q = self.q_norm(q.view(h_sh)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(h_sh)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(h_sh).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = _apply_neox_rope(q, k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        if self.num_key_value_groups > 1:
            k_att = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v_att = v.repeat_interleave(self.num_key_value_groups, dim=1)
        else:
            k_att, v_att = k, v
        out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attention_mask, scale=self.scaling)
        out = out.transpose(1, 2).reshape(*inp_sh, -1).contiguous()
        out = out * torch.sigmoid(gate)
        return self.o_proj(out), None


class _SynthQwen4TopKRouter(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))

    def forward(self, hidden_states: torch.Tensor):
        x = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(x, self.weight)
        probs = F.softmax(logits, dtype=torch.float32, dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        return logits, top_w.to(logits.dtype), top_idx


class _SynthQwen4Experts(nn.Module):
    """Exact HF `Qwen4MoeTextExperts` (with deliberate Python loop + `.nonzero()`!)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        intermediate_size: int,
        hidden_act: str = "silu",
        tier_lut: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_size
        self.intermediate_dim = intermediate_size
        self.hidden_act = hidden_act
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.act_fn = F.silu if hidden_act == "silu" else F.gelu
        if tier_lut is not None:
            self.register_buffer("tier_lut", tier_lut.to(torch.int32))
        else:
            lut = torch.tensor(
                [0 if e < max(1, num_experts // 8) else (1 if e < max(2, num_experts // 2) else 2) for e in range(num_experts)],
                dtype=torch.int32,
            )
            self.register_buffer("tier_lut", lut)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_row in hits:
            eid = int(e_row[0])
            if eid == self.num_experts:
                continue
            tk_pos, tok_idx = torch.where(mask[eid])
            cur = hidden_states[tok_idx]
            gate, up = F.linear(cur, self.gate_up_proj[eid]).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = F.linear(cur, self.down_proj[eid]) * top_k_weights[tok_idx, tk_pos, None]
            final.index_add_(0, tok_idx, cur.to(final.dtype))
        return final


class _SynthLUT2Experts(nn.Module):
    """Cold LUT-2Bit expert bank backed by Wave 37F `PackedLUT2BitMoEExpertPool`."""

    def __init__(self, gate_pool, up_pool, down_pool, num_experts: int, hidden_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_size
        self.hidden_act = "silu"
        self.cold_lut2_gate_pool = gate_pool
        self.cold_lut2_up_pool = up_pool
        self.cold_lut2_down_pool = down_pool
        self.register_buffer("tier_lut", torch.full((num_experts,), 2, dtype=torch.int32))
        # Pre-dequantized weights for independent exact eager oracle
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import _dequant_lut2_pool_fp64

        self._w_g = torch.from_numpy(_dequant_lut2_pool_fp64(gate_pool, use_f16_codebook=True).astype(np.float32))
        self._w_u = torch.from_numpy(_dequant_lut2_pool_fp64(up_pool, use_f16_codebook=True).astype(np.float32))
        self._w_d = torch.from_numpy(_dequant_lut2_pool_fp64(down_pool, use_f16_codebook=True).astype(np.float32))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        dev = hidden_states.device
        wg = self._w_g.to(dev)
        wu = self._w_u.to(dev)
        wd = self._w_d.to(dev)
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        for ti in range(hidden_states.shape[0]):
            x = hidden_states[ti].float()
            for ki in range(top_k_index.shape[1]):
                eid = int(top_k_index[ti, ki].item())
                w_k = top_k_weights[ti, ki].float()
                g = wg[eid] @ x
                u = wu[eid] @ x
                out[ti] += w_k * (wd[eid] @ (F.silu(g) * u))
        return out.to(hidden_states.dtype)


class _SynthQwen4MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, use_fp8: bool = False) -> None:
        super().__init__()
        if use_fp8:
            self.gate_proj = _SynthFP8Linear(torch.randn(intermediate_size, hidden_size) * 0.08)
            self.up_proj = _SynthFP8Linear(torch.randn(intermediate_size, hidden_size) * 0.08)
            self.down_proj = _SynthFP8Linear(torch.randn(hidden_size, intermediate_size) * 0.08)
        else:
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SynthQwen4SparseMoeBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        moe_intermediate: int,
        shared_intermediate: int,
        *,
        hidden_act: str = "silu",
        fp8_shared: bool = False,
        custom_experts: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.gate = _SynthQwen4TopKRouter(hidden_size, num_experts, top_k)
        self.experts = (
            custom_experts
            if custom_experts is not None
            else _SynthQwen4Experts(hidden_size, num_experts, moe_intermediate, hidden_act=hidden_act)
        )
        self.shared_expert = _SynthQwen4MLP(hidden_size, shared_intermediate, use_fp8=fp8_shared)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, slen, h = hidden_states.shape
        x = hidden_states.view(-1, h)
        sh = self.shared_expert(x)
        _, top_w, top_idx = self.gate(x)
        exp_out = self.experts(x, top_idx, top_w)
        sh = torch.sigmoid(self.shared_expert_gate(x)) * sh
        return (exp_out + sh).reshape(bsz, slen, h)


class _SynthPLELayer(nn.Module):
    def __init__(self, hidden_size: int, hc_count: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hc_count * hidden_size, hc_count * hidden_size, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, hidden_states: torch.Tensor, ple_input_ids=None, cache=None, conv_mask=None, **kwargs):
        return self.proj(hidden_states)


class _SynthQwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        layer_type: str,
        *,
        hidden_size: int = 64,
        hc_count: int = 4,
        hc_lowrank: int = 16,
        num_experts: int = 16,
        top_k: int = 4,
        moe_intermediate: int = 32,
        shared_intermediate: int = 32,
        dn_h_k: int = 2,
        dn_h_v: int = 4,
        dn_d_k: int = 16,
        dn_d_v: int = 16,
        attn_h_q: int = 4,
        attn_h_kv: int = 2,
        attn_head_dim: int = 16,
        with_ple: bool = False,
        hidden_act: str = "silu",
        fp8_shared: bool = False,
        custom_experts: nn.Module | None = None,
        delay_deltanet_s: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = _SynthQwen4GatedDeltaNet(
                hidden_size, dn_h_k, dn_h_v, dn_d_k, dn_d_v, layer_idx, delay_sleep_s=delay_deltanet_s
            )
        else:
            self.self_attn = _SynthQwen4Attention(
                hidden_size, attn_h_q, attn_h_kv, attn_head_dim, layer_idx
            )
        self.mlp = _SynthQwen4SparseMoeBlock(
            hidden_size,
            num_experts,
            top_k,
            moe_intermediate,
            shared_intermediate,
            hidden_act=hidden_act,
            fp8_shared=fp8_shared,
            custom_experts=custom_experts,
        )
        self.ple = _SynthPLELayer(hidden_size, hc_count) if with_ple else None
        self.attn_hyper_connection = _SynthQwen4GatedResidual(hidden_size, hc_count, hc_lowrank)
        self.mlp_hyper_connection = _SynthQwen4GatedResidual(hidden_size, hc_count, hc_lowrank)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        conv_mask=None,
        cache=None,
        ple_input_ids=None,
        **kwargs,
    ) -> torch.Tensor:
        if self.ple is not None and ple_input_ids is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask)
        h, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(h, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            h, _ = self.self_attn(h, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
        hidden_states = hyper_in + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        h, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        h = self.mlp(h)
        hidden_states = hyper_in + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return hidden_states


class _SynthQwen4TextModel(nn.Module):
    def __init__(self, layers: list[nn.Module], hidden_size: int, vocab_size: int, hc_count: int = 4) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(layers)
        self.hyper_connection_mixer = _SynthQwen4GatedResidual(
            hidden_size, hc_count, hc_lowrank=16, use_combine=False
        )

    def forward(self, input_ids: torch.Tensor, position_embeddings=None, cache=None, ple_input_ids=None):
        h = self.embed_tokens(input_ids).repeat(1, 1, self.hc_count)
        for layer in self.layers:
            h = layer(h, position_embeddings=position_embeddings, cache=cache, ple_input_ids=ple_input_ids)
        return self.hyper_connection_mixer(h)


class _SynthQwen4ForCausalLM(nn.Module):
    def __init__(self, layers: list[nn.Module], hidden_size: int = 64, vocab_size: int = 128, hc_count: int = 4) -> None:
        super().__init__()
        self.model = _SynthQwen4TextModel(layers, hidden_size, vocab_size, hc_count=hc_count)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, position_embeddings=None, cache=None, ple_input_ids=None):
        h = self.model(input_ids, position_embeddings=position_embeddings, cache=cache, ple_input_ids=ple_input_ids)
        return self.lm_head(h)


def _init_deterministic_model(model: nn.Module, seed: int = 2026) -> nn.Module:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "hc_norm.weight" in name or "q_norm.weight" in name or "k_norm.weight" in name:
                p.normal_(0.0, 0.05)
            elif "norm.weight" in name:
                p.fill_(1.0)
            elif "A_log" in name:
                p.uniform_(-2.5, -0.5)
            elif "dt_bias" in name:
                p.uniform_(-0.2, 0.2)
            elif "ple.proj.weight" in name:
                p.zero_()
            else:
                p.normal_(0.0, 0.06)
    model.eval()
    return model


def _build_4layer_qwen4_model(
    *,
    hidden_size: int = 64,
    hc_count: int = 4,
    num_experts: int = 16,
    top_k: int = 4,
    moe_intermediate: int = 32,
    shared_intermediate: int = 32,
    dn_h_k: int = 2,
    dn_h_v: int = 4,
    dn_d_k: int = 16,
    dn_d_v: int = 16,
    attn_h_q: int = 4,
    attn_h_kv: int = 2,
    attn_head_dim: int = 16,
    vocab_size: int = 128,
    with_ple: bool = False,
    fp8_shared: bool = False,
    delay_deltanet_s: float = 0.0,
    seed: int = 2026,
    device: str = "cpu",
) -> _SynthQwen4ForCausalLM:
    # Qwen4 3:1 hybrid layout: 3 DeltaNet + 1 Full-Attn
    types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    layers = [
        _SynthQwen4DecoderLayer(
            li,
            lt,
            hidden_size=hidden_size,
            hc_count=hc_count,
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate=moe_intermediate,
            shared_intermediate=shared_intermediate,
            dn_h_k=dn_h_k,
            dn_h_v=dn_h_v,
            dn_d_k=dn_d_k,
            dn_d_v=dn_d_v,
            attn_h_q=attn_h_q,
            attn_h_kv=attn_h_kv,
            attn_head_dim=attn_head_dim,
            with_ple=(with_ple and li == 0),
            fp8_shared=fp8_shared,
            delay_deltanet_s=(delay_deltanet_s if lt == "linear_attention" else 0.0),
        )
        for li, lt in enumerate(types)
    ]
    model = _SynthQwen4ForCausalLM(layers, hidden_size=hidden_size, vocab_size=vocab_size, hc_count=hc_count)
    _init_deterministic_model(model, seed=seed)
    return model.to(device)


class _MultiLayerCache:
    """Minimal multi-layer cache for full synthetic Qwen4 model forward tests."""

    def __init__(self, n_layers: int) -> None:
        self._dn_conv = [None] * n_layers
        self._dn_rec = [None] * n_layers
        self._k = [None] * n_layers
        self._v = [None] * n_layers

    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        return self._dn_conv[layer_idx]

    def update_conv_state(self, new_state, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4):
        prev = self._dn_conv[layer_idx]
        if prev is None:
            prev = torch.zeros(
                (new_state.shape[0], new_state.shape[1], conv_kernel_size),
                dtype=new_state.dtype,
                device=new_state.device,
            )
        self._dn_conv[layer_idx] = torch.cat((prev[:, :, 1:], new_state), dim=-1)[:, :, -conv_kernel_size:].contiguous()
        return self._dn_conv[layer_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        return self._dn_rec[layer_idx]

    def update_recurrent_state(self, state, layer_idx: int, state_idx: int = 0):
        self._dn_rec[layer_idx] = state
        return state

    def update(self, k, v, layer_idx: int):
        if self._k[layer_idx] is None:
            self._k[layer_idx] = k.clone()
            self._v[layer_idx] = v.clone()
        else:
            self._k[layer_idx] = torch.cat((self._k[layer_idx], k), dim=2)
            self._v[layer_idx] = torch.cat((self._v[layer_idx], v), dim=2)
        return self._k[layer_idx], self._v[layer_idx]


# =============================================================================
# Test Suite
# =============================================================================
class TestWave40BFusedSupergraph(unittest.TestCase):
    _cuda_stream: torch.cuda.Stream | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _cuda_test_available():
            # Reuse ONE side stream across ALL CUDA tests -> eliminates duplicate 8.5 MB cuBLAS workspaces!
            cls._cuda_stream = torch.cuda.Stream()

    def tearDown(self) -> None:
        if _cuda_test_available():
            gc.collect()
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 1. Hygiene: Lazy Imports, Strict LF (CR=0), Zero Unregistered HELIX_*
    # -------------------------------------------------------------------------
    def test_01_lazy_imports_lf_and_zero_unregistered_helix_tokens(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_fused_mlp_deltanet_supergraph as m; "
            "print('torch=' + str('torch' in sys.modules)); "
            "print('triton=' + str('triton' in sys.modules)); "
            "print('transformers=' + str('transformers' in sys.modules)); "
            "print('ver=' + m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        out = proc.stdout.strip()
        self.assertIn("torch=False", out, msg=f"Eager torch import detected!\n{out}")
        self.assertIn("triton=False", out, msg=f"Eager triton import detected!\n{out}")
        self.assertIn("transformers=False", out, msg=f"Eager transformers import detected!\n{out}")

        # Strict LF (CR == 0)
        for p in (MOD_PATH, TEST_PATH):
            raw = p.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, msg=f"CR bytes found in {p.name}")

        # Zero unregistered settings env tokens
        registered = {entry["env"] for entry in SETTINGS_REGISTRY}
        for p in (MOD_PATH, TEST_PATH):
            text = p.read_text(encoding="utf-8")
            unreg = sorted(set(_ENV_TOKEN_RE.findall(text)) - registered)
            self.assertEqual(unreg, [], msg=f"Unregistered tokens in {p.name}: {unreg}")

    # -------------------------------------------------------------------------
    # 2. Profiler Attribution + Nesting Conservation + Amdahl Math (CPU)
    # -------------------------------------------------------------------------
    def test_02_profiler_accurate_attribution_and_amdahl_math_cpu(self) -> None:
        model = _build_4layer_qwen4_model(with_ple=True, delay_deltanet_s=0.004, device="cpu")
        cos_tbl, sin_tbl = build_default_rope_tables(32, 16, device="cpu")

        class _FakeRuntime:
            def __init__(self, m: nn.Module) -> None:
                self.model = m

        rt = _FakeRuntime(model)
        profiler = Qwen4DecodeOpProfiler(rt, use_cuda_events=False, warmup_tokens=1)
        with profiler:
            self.assertTrue(profiler.is_attached)
            cache = _MultiLayerCache(4)
            with torch.no_grad():
                for step_i in range(4):  # 1 warmup + 3 measured
                    tok = torch.tensor([[step_i + 1]], dtype=torch.long)
                    pos_emb = (cos_tbl[step_i : step_i + 1].unsqueeze(0), sin_tbl[step_i : step_i + 1].unsqueeze(0))
                    with profiler.step():
                        logits = model(tok, position_embeddings=pos_emb, cache=cache, ple_input_ids=tok)
                        with profiler.measure("sampler"):
                            _next_tok = logits[0, -1].argmax()
                            time.sleep(0.0005)

        self.assertFalse(profiler.is_attached)
        # Verify zero leaked hooks after detach
        for mod in model.modules():
            self.assertEqual(len(mod._forward_hooks), 0)
            self.assertEqual(len(mod._forward_pre_hooks), 0)

        report = profiler.summarize()
        self.assertEqual(report.tokens_profiled, 3)
        self.assertEqual(report.warmup_tokens_skipped, 1)
        self.assertEqual(report.timing_backend, "cpu_perf_counter")
        self.assertEqual(set(report.ops.keys()), set(CANONICAL_DECODE_OPS))

        # Every major op bucket was triggered with exact call counts
        self.assertGreater(report.ops["hc_rmsnorm"].calls_per_tok, 0)
        self.assertEqual(report.ops["deltanet_step"].calls_per_tok, 3.0)
        self.assertEqual(report.ops["full_attn_qkv_rope_sdpa"].calls_per_tok, 1.0)
        self.assertEqual(report.ops["moe_router"].calls_per_tok, 4.0)
        self.assertEqual(report.ops["shared_expert"].calls_per_tok, 8.0)  # shared_expert + shared_expert_gate x4
        self.assertEqual(report.ops["ple_embed"].calls_per_tok, 1.0)
        self.assertEqual(report.ops["lm_head"].calls_per_tok, 1.0)
        self.assertEqual(report.ops["sampler"].calls_per_tok, 1.0)

        # Injected 3 x 4ms = 12ms DeltaNet bottleneck must dominate attribution!
        self.assertGreater(report.ops["deltanet_step"].total_us, 10_000.0)
        self.assertGreater(report.ops["deltanet_step"].share_of_total, 0.50)
        self.assertGreater(report.ops["sampler"].total_us, 250.0)

        # Exclusive sum must not double-count nested submodules
        self.assertLessEqual(report.sum_ops_us_per_tok, report.wall_us_per_tok * 1.15)
        # Top Amdahl swap must identify DeltaNet as #1 bottleneck
        self.assertEqual(report.amdahl_swaps[0].swap_id, "wave37a_evo_deltanet_step")
        self.assertGreater(report.projected_total_speedup_x, 2.0)

        # Verify table & JSON serialization
        tbl = report.format_table()
        self.assertIn("deltanet_step", tbl)
        self.assertIn("Amdahl", tbl)
        d = report.to_dict()
        self.assertEqual(d["tokens_profiled"], 3)

    def test_03_amdahl_wall_clock_exact_formula_for_live_qwen4_profile(self) -> None:
        # Realistic `:8000` 50 tok/s (20,000 us/tok) breakdown across 40 Qwen4 layers
        live_ops = {
            "hc_rmsnorm": 1_800.0,
            "deltanet_step": 4_200.0,
            "full_attn_qkv_rope_sdpa": 1_600.0,
            "moe_router": 900.0,
            "moe_hero": 900.0,
            "moe_warm": 1_600.0,
            "moe_cold": 4_400.0,
            "shared_expert": 1_200.0,
            "hc_residual": 1_400.0,
            "ple_embed": 700.0,
            "lm_head": 900.0,
            "sampler": 400.0,
        }
        swaps, proj_us, proj_tps, proj_spd = compute_amdahl_report(live_ops, wall_us_per_tok=20_000.0)
        # Check exact Amdahl formula on every standalone swap
        for sw in swaps:
            expected_saved = sw.covered_us_per_tok * (1.0 - 1.0 / sw.expected_kernel_speedup_x)
            self.assertAlmostEqual(sw.wall_clock_saved_us, expected_saved, places=6)
            expected_solo_spd = 20_000.0 / (20_000.0 - expected_saved)
            self.assertAlmostEqual(sw.standalone_speedup_x, expected_solo_spd, places=6)
        # Combined Wave 37-39 swaps bridge 50 tok/s cleanly into 150-250+ tok/s!
        self.assertGreaterEqual(proj_tps, 180.0)
        self.assertLess(proj_us, 5_600.0)
        self.assertAlmostEqual(proj_spd, 20_000.0 / proj_us, places=6)

    # -------------------------------------------------------------------------
    # 3. Drop-In `Qwen4CompiledDecodeBlock` Parity <= 1e-4 + Zero Weight Copy (CPU)
    # -------------------------------------------------------------------------
    def test_04_compiled_block_cpu_parity_zero_weight_copy_and_prefill_passthrough(self) -> None:
        model = _build_4layer_qwen4_model(fp8_shared=True, device="cpu")
        cos_tbl, sin_tbl = build_default_rope_tables(64, 16, device="cpu")

        # Snapshot original parameter data_ptrs BEFORE compilation
        orig_ptrs = {name: int(p.data_ptr()) for name, p in model.named_parameters()}
        orig_layers = [model.model.layers[i] for i in range(4)]

        compiler, summary = compile_decoder_layers(
            model,
            calibration_steps=3,
            parity_tol=DEFAULT_PARITY_TOL,
            rope_cos_table=cos_tbl,
            rope_sin_table=sin_tbl,
        )
        try:
            self.assertEqual(summary.total_layers, 4)
            self.assertEqual(summary.compiled_layers, 4)
            self.assertEqual(summary.fallback_layers, 0)
            self.assertEqual(summary.total_weight_bytes_duplicated, 0)
            self.assertLessEqual(summary.worst_max_abs_err, DEFAULT_PARITY_TOL)
            self.assertLessEqual(summary.worst_state_max_abs_err, DEFAULT_PARITY_TOL)

            for li in range(4):
                blk = model.model.layers[li]
                self.assertIsInstance(blk, nn.Module)
                self.assertIsInstance(blk, Qwen4CompiledDecodeBlock)
                self.assertIs(blk.orig_layer, orig_layers[li])
                self.assertEqual(blk.weights.duplicated_weight_bytes(), 0)
                for tag, (optr, eptr) in blk.weights.weight_ptr_audit.items():
                    self.assertEqual(optr, eptr, msg=f"Layer {li} weight {tag} was copied!")

            # Verify multi-step B=1 full-model output matches cloned eager reference to <= 1e-4
            ref_model = _build_4layer_qwen4_model(fp8_shared=True, device="cpu")
            ref_model.load_state_dict(
                {k.replace(".orig_layer.", "."): v for k, v in model.state_dict().items()}
            )
            compiler.reset_states(start_pos=0)
            ref_cache = _MultiLayerCache(4)
            with torch.no_grad():
                for step_i in range(4):
                    tok = torch.tensor([[step_i + 3]], dtype=torch.long)
                    pos_emb = (
                        cos_tbl[step_i : step_i + 1].unsqueeze(0),
                        sin_tbl[step_i : step_i + 1].unsqueeze(0),
                    )
                    compiler._shared_pos_idx_gpu.fill_(step_i)
                    y_comp = model(tok, position_embeddings=pos_emb)
                    y_ref = ref_model(tok, position_embeddings=pos_emb, cache=ref_cache)
                    err = float((y_comp - y_ref).abs().max().item())
                    self.assertLessEqual(err, DEFAULT_PARITY_TOL, msg=f"Step {step_i} err={err:.3e}")

            # Verify T > 1 prefill delegates bit-identically to orig_layer!
            with torch.no_grad():
                tok_prefill = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                pos_pre = (cos_tbl[:4].unsqueeze(0), sin_tbl[:4].unsqueeze(0))
                y_pre_comp = model(tok_prefill, position_embeddings=pos_pre)
                y_pre_ref = ref_model(tok_prefill, position_embeddings=pos_pre)
                self.assertEqual(float((y_pre_comp - y_pre_ref).abs().max().item()), 0.0)
                self.assertGreater(model.model.layers[0].passthrough_calls, 0)

            # Verify restore_original_layers restores exact original modules & pointers
            restored = compiler.restore_original_layers()
            self.assertEqual(restored, 4)
            for li in range(4):
                self.assertIs(model.model.layers[li], orig_layers[li])
            for name, p in model.named_parameters():
                self.assertEqual(int(p.data_ptr()), orig_ptrs[name])
        finally:
            compiler.close()

    # -------------------------------------------------------------------------
    # 4. Cold LUT-2Bit (`BlackwellLUTTensorCoreEngine`) + Wave 39E FP8 KV (CPU)
    # -------------------------------------------------------------------------
    def test_05_cold_lut2_moe_and_wave39e_fp8_kv_parity_cpu(self) -> None:
        from qwen_learning.blackwell_fp8_nvfp4_kv_attention_cubin import ref_flash_decode_fp8_kv_f32
        from qwen_learning.blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            fit_learned_2bit_pair_codebook,
        )

        # Build a 2-layer model (1 DeltaNet + 1 Full-Attn) with Cold LUT-2Bit MoE experts
        rng = np.random.default_rng(4042)
        h_dim, inter, e_cnt, top_k = 64, 32, 8, 4

        def _make_pool(n_rows: int, k_cols: int):
            w_list = [rng.normal(0.0, 0.1, size=(n_rows, k_cols)).astype(np.float32) for _ in range(e_cnt)]
            packed = [fit_learned_2bit_pair_codebook(w, group_size=32, max_iters=3) for w in w_list]
            return PackedLUT2BitMoEExpertPool.from_experts(packed).to_torch("cpu")

        lut_exp_0 = _SynthLUT2Experts(_make_pool(inter, h_dim), _make_pool(inter, h_dim), _make_pool(h_dim, inter), e_cnt, h_dim)
        lut_exp_1 = _SynthLUT2Experts(_make_pool(inter, h_dim), _make_pool(inter, h_dim), _make_pool(h_dim, inter), e_cnt, h_dim)

        layers = [
            _SynthQwen4DecoderLayer(
                0, "linear_attention",
                hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                moe_intermediate=inter, shared_intermediate=inter,
                dn_h_k=2, dn_h_v=4, dn_d_k=16, dn_d_v=16,
                fp8_shared=True, custom_experts=lut_exp_0,
            ),
            _SynthQwen4DecoderLayer(
                1, "full_attention",
                hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                moe_intermediate=inter, shared_intermediate=inter,
                attn_h_q=4, attn_h_kv=2, attn_head_dim=64,
                fp8_shared=True, custom_experts=lut_exp_1,
            ),
        ]
        model = _SynthQwen4ForCausalLM(layers, hidden_size=h_dim, vocab_size=64, hc_count=4)
        _init_deterministic_model(model, seed=4042)
        cos_tbl, sin_tbl = build_default_rope_tables(32, 64, device="cpu")

        # 1. Compile with dense KV first -> proves Cold LUT-2Bit + FP8 Shared matches eager to <= 1e-4!
        compiler, summary = compile_decoder_layers(
            model, calibration_steps=2, parity_tol=DEFAULT_PARITY_TOL,
            rope_cos_table=cos_tbl, rope_sin_table=sin_tbl,
        )
        try:
            self.assertEqual(summary.compiled_layers, 2)
            self.assertLessEqual(summary.worst_max_abs_err, DEFAULT_PARITY_TOL)
            self.assertIn("hlx_lut2bit_shfl_f16x2_gemv_f32", summary.active_kernels)
            self.assertIn("hlx_evo_fp8_splitk_gemv_f32", summary.active_kernels)
            self.assertIn("hlx_fused_hc_norm_router_topk_f32", summary.active_kernels)
            self.assertIn("hlx_evo_deltanet_step_f32", summary.active_kernels)
            self.assertIn("hlx_fused_qk_rope_kv_scatter_f32", summary.active_kernels)
        finally:
            compiler.restore_original_layers()
            compiler.close()

        # 2. Verify Wave 39E FP8 Paged KV path (`hlx_flash_decode_fp8_kv_f32`) executes & matches FP8-KV oracle <= 1e-4!
        compiler_kv = Qwen4CubinLayerCompiler(use_fp8_kv_flash_decode=True, max_kv_len=32, fp8_kv_page_size=16)
        try:
            blk_fa = Qwen4CompiledDecodeBlock.from_decoder_layer(
                model.model.layers[1], layer_idx=1, engines=compiler_kv.engines
            )
            pos_gpu = torch.zeros((1,), dtype=torch.int64)
            st_fa = compiler_kv._build_layer_state(
                blk_fa.weights,
                pos_idx_gpu=pos_gpu,
                rope_cos=cos_tbl,
                rope_sin=sin_tbl,
                kv_arange=torch.arange(32, dtype=torch.int64),
                use_fp8_kv=True,
            )
            blk_fa.bind_static_state(st_fa)
            self.assertIn("hlx_flash_decode_fp8_kv_f32", blk_fa.active_kernels())
            with torch.no_grad():
                for step_i in range(3):
                    pos_gpu.fill_(step_i)
                    x_s = torch.randn((1, 1, 4 * h_dim), dtype=torch.float32) * 0.2
                    y_s = blk_fa.forward_compiled_b1(x_s, state=st_fa)
                    self.assertTrue(bool(torch.isfinite(y_s).all().item()))
                self.assertEqual(int(st_fa.fp8_kv_cache.seq_len_gpu.item()), 3)
                # Verify Wave 39E flash_decode_fp8 output matches independent FP64 FP8-KV oracle <= 1e-4
                q_chk = blk_fa.scratchpad.attn_q_rot.squeeze(2)
                ref_ctx = ref_flash_decode_fp8_kv_f32(q_chk, st_fa.fp8_kv_cache, scale=blk_fa.weights.attn_scaling)
                self.assertLessEqual(float((blk_fa.scratchpad.attn_ctx_3d - ref_ctx).abs().max().item()), DEFAULT_PARITY_TOL)
        finally:
            compiler_kv.close()

    # -------------------------------------------------------------------------
    # 5. Strict Fail-Closed Parity Gate (Exotic Layer Falls Back Cleanly!)
    # -------------------------------------------------------------------------
    def test_06_fail_closed_parity_gate_falls_back_per_layer(self) -> None:
        model = _build_4layer_qwen4_model(device="cpu")
        cos_tbl, sin_tbl = build_default_rope_tables(32, 16, device="cpu")

        # Tamper Layer 1 (incompatible GELU activation) & Layer 2 (forward drifts by +0.05!)
        model.model.layers[1].mlp.experts.hidden_act = "gelu"
        orig_l2 = model.model.layers[2]
        orig_l2_fwd = orig_l2.forward

        def _drifting_fwd(*args, **kwargs):
            return orig_l2_fwd(*args, **kwargs) + 0.05

        orig_l2.forward = _drifting_fwd

        compiler, summary = compile_decoder_layers(
            model,
            calibration_steps=2,
            parity_tol=DEFAULT_PARITY_TOL,
            rope_cos_table=cos_tbl,
            rope_sin_table=sin_tbl,
        )
        try:
            # Healthy layers 0 & 3 MUST compile cleanly; exotic layers 1 & 2 MUST fall back!
            self.assertEqual(summary.total_layers, 4)
            self.assertEqual(summary.compiled_layers, 2)
            self.assertEqual(summary.fallback_layers, 2)

            self.assertTrue(summary.receipts[0].compiled)
            self.assertFalse(summary.receipts[1].compiled)
            self.assertIn("gelu", summary.receipts[1].fallback_reason.lower())
            self.assertFalse(summary.receipts[2].compiled)
            self.assertIn("parity_exceeded", summary.receipts[2].fallback_reason)
            self.assertGreater(summary.receipts[2].max_abs_err, 0.04)
            self.assertTrue(summary.receipts[3].compiled)

            self.assertIsInstance(model.model.layers[0], Qwen4CompiledDecodeBlock)
            self.assertNotIsInstance(model.model.layers[1], Qwen4CompiledDecodeBlock)
            self.assertIs(model.model.layers[2], orig_l2)
            self.assertIsInstance(model.model.layers[3], Qwen4CompiledDecodeBlock)
        finally:
            compiler.close()

    # -------------------------------------------------------------------------
    # 6. Scratchpad Address Invariance Fail-Closed Guard
    # -------------------------------------------------------------------------
    def test_07_scratchpad_address_invariance_guard(self) -> None:
        sc = CompiledDecodeScratchpad(
            hidden_size=64, hc_streams=4, top_k=4, moe_intermediate=32, shared_intermediate=32
        )
        ptrs = sc.snapshot_data_ptrs()
        sc.assert_address_invariance(ptrs)
        sc.hc_buf_a = torch.zeros_like(sc.hc_buf_a)
        with self.assertRaises(SupergraphAddressDriftError):
            sc.assert_address_invariance(ptrs)

    # -------------------------------------------------------------------------
    # 7. LIVE RTX 5090 (`sm_120a`, < 12 MB VRAM): CUDA Event Profiler Proof
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_cuda_test_available(), "Live Blackwell CUDA GPU required")
    def test_08_live_rtx5090_cuda_event_profiler(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(self._cuda_stream):
            model = _build_4layer_qwen4_model(
                hidden_size=64,
                num_experts=16,
                top_k=4,
                moe_intermediate=32,
                shared_intermediate=32,
                dn_h_k=2,
                dn_h_v=4,
                dn_d_k=32,
                dn_d_v=32,
                attn_h_q=4,
                attn_h_kv=2,
                attn_head_dim=64,
                with_ple=True,
                device="cuda",
            )
            cos_tbl, sin_tbl = build_default_rope_tables(64, 64, device="cuda")

            profiler = Qwen4DecodeOpProfiler(model, use_cuda_events=True, warmup_tokens=2)
            with profiler:
                cache = _MultiLayerCache(4)
                with torch.no_grad():
                    for step_i in range(6):
                        tok = torch.tensor([[step_i + 1]], dtype=torch.long, device="cuda")
                        pos_emb = (
                            cos_tbl[step_i : step_i + 1].unsqueeze(0),
                            sin_tbl[step_i : step_i + 1].unsqueeze(0),
                        )
                        with profiler.step():
                            logits = model(tok, position_embeddings=pos_emb, cache=cache, ple_input_ids=tok)
                            with profiler.measure("sampler"):
                                _ = logits[0, -1].argmax()

        report = profiler.summarize()
        peak_bytes = int(torch.cuda.max_memory_allocated())
        self.assertLess(
            peak_bytes,
            DEFAULT_BENCH_VRAM_BUDGET_BYTES,
            msg=f"Peak VRAM {peak_bytes / 1e6:.2f} MB exceeded 12 MB budget!",
        )
        self.assertEqual(report.timing_backend, "cuda_event")
        self.assertEqual(report.tokens_profiled, 4)
        self.assertGreater(report.wall_us_per_tok, 0.0)
        self.assertGreater(report.ops["deltanet_step"].total_us, 0.0)
        self.assertGreater(report.ops["full_attn_qkv_rope_sdpa"].total_us, 0.0)
        self.assertGreater(report.ops["hc_rmsnorm"].total_us, 0.0)
        self.assertGreater(report.ops["moe_router"].total_us, 0.0)
        self.assertGreater(report.ops["shared_expert"].total_us, 0.0)
        self.assertGreater(report.ops["lm_head"].total_us, 0.0)
        self.assertGreater(report.ops["sampler"].total_us, 0.0)
        self.assertGreater(report.projected_total_speedup_x, 1.5)

    # -------------------------------------------------------------------------
    # 8. LIVE RTX 5090 (< 12 MB VRAM): Parity <= 1e-4 + CUDAGraph Invariance + Speedup!
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_cuda_test_available(), "Live Blackwell CUDA GPU required")
    def test_09_live_rtx5090_compiled_parity_cudagraph_invariance_and_speedup(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        h_dim = 64
        hc_cnt = 4
        with torch.cuda.stream(self._cuda_stream):
            model = _build_4layer_qwen4_model(
                hidden_size=h_dim,
                hc_count=hc_cnt,
                num_experts=16,
                top_k=4,
                moe_intermediate=32,
                shared_intermediate=32,
                dn_h_k=2,
                dn_h_v=4,
                dn_d_k=32,
                dn_d_v=32,
                attn_h_q=4,
                attn_h_kv=2,
                attn_head_dim=64,
                fp8_shared=True,
                device="cuda",
            )
            cos_tbl, sin_tbl = build_default_rope_tables(64, 64, device="cuda")

            # Measure eager 4-layer stack latency BEFORE compilation
            torch.manual_seed(99)
            x_bench = (torch.randn((1, 1, hc_cnt * h_dim), dtype=torch.float32, device="cuda") * 0.2).contiguous()
            pos_emb_0 = (cos_tbl[0:1].unsqueeze(0), sin_tbl[0:1].unsqueeze(0))

            def _run_eager_stack(x_in: torch.Tensor) -> torch.Tensor:
                cache_e = _MultiLayerCache(4)
                h = x_in
                for layer in model.model.layers:
                    h = layer(h, position_embeddings=pos_emb_0, cache=cache_e)
                return h

            with torch.no_grad():
                for _ in range(5):
                    _ = _run_eager_stack(x_bench)
                torch.cuda.synchronize()
                n_bench = 30
                t0 = time.perf_counter()
                for _ in range(n_bench):
                    _ = _run_eager_stack(x_bench)
                torch.cuda.synchronize()
                eager_ms = ((time.perf_counter() - t0) * 1000.0) / n_bench

            # Compile all 4 layers with fail-closed <= 1e-4 parity gate on live RTX 5090!
            compiler, summary = compile_decoder_layers(
                model,
                calibration_steps=3,
                parity_tol=DEFAULT_PARITY_TOL,
                rope_cos_table=cos_tbl,
                rope_sin_table=sin_tbl,
            )
            try:
                self.assertEqual(summary.compiled_layers, 4, msg=f"Receipts: {summary.to_dict()}")
                self.assertEqual(summary.fallback_layers, 0)
                self.assertEqual(summary.total_weight_bytes_duplicated, 0)
                self.assertTrue(summary.zero_spill_verified)
                self.assertLessEqual(summary.worst_max_abs_err, DEFAULT_PARITY_TOL)
                self.assertLessEqual(summary.worst_state_max_abs_err, DEFAULT_PARITY_TOL)

                # Capture ONE CUDAGraph for the entire compiled 4-layer stack!
                compiler.reset_states(start_pos=0)
                cap = compiler.capture_layer_stack_cudagraph(
                    model, sample_hc_input=x_bench, warmup_iters=2, capture_stream=self._cuda_stream
                )

                # Bit-exact CUDAGraph replay invariance check (same initial state -> 0.0 exact diff!)
                compiler.reset_states(start_pos=0)
                cap.input_hc.copy_(x_bench)
                y_r1 = cap.replay(scratchpad=compiler.shared_scratchpad).clone()
                torch.cuda.synchronize()

                compiler.reset_states(start_pos=0)
                cap.input_hc.copy_(x_bench)
                y_r2 = cap.replay(scratchpad=compiler.shared_scratchpad).clone()
                torch.cuda.synchronize()

                replay_max_diff = float((y_r1 - y_r2).abs().max().item())
                self.assertEqual(replay_max_diff, 0.0, msg=f"CUDAGraph replay not bit-exact: {replay_max_diff}")

                # Verify CUDAGraph output matches eager original stack to <= 1e-4!
                with torch.no_grad():
                    cache_ref = _MultiLayerCache(4)
                    h_ref = x_bench.clone()
                    for li in range(4):
                        h_ref = compiler._original_layers[li](h_ref, position_embeddings=pos_emb_0, cache=cache_ref)
                    graph_vs_eager_err = float((y_r1 - h_ref).abs().max().item())
                self.assertLessEqual(
                    graph_vs_eager_err,
                    DEFAULT_PARITY_TOL,
                    msg=f"CUDAGraph vs Eager err={graph_vs_eager_err:.3e}",
                )

                # Benchmark live CUDAGraph replay latency (`ms/tok`)
                for _ in range(10):
                    cap.replay(scratchpad=compiler.shared_scratchpad)
                torch.cuda.synchronize()
                n_graph_iters = 200
                t1 = time.perf_counter()
                for _ in range(n_graph_iters):
                    cap.replay(scratchpad=compiler.shared_scratchpad)
                torch.cuda.synchronize()
                graph_ms = ((time.perf_counter() - t1) * 1000.0) / n_graph_iters
                speedup_x = eager_ms / max(graph_ms, 1e-9)

                peak_bytes = int(torch.cuda.max_memory_allocated())
                self.assertLess(
                    peak_bytes,
                    DEFAULT_BENCH_VRAM_BUDGET_BYTES,
                    msg=f"Peak VRAM {peak_bytes / 1e6:.2f} MB exceeded 12 MB budget!",
                )
                self.assertGreater(
                    speedup_x,
                    3.0,
                    msg=f"Expected >3x live CUDAGraph speedup, got {speedup_x:.2f}x (eager={eager_ms:.3f}ms, graph={graph_ms:.3f}ms)",
                )
                print(
                    f"\n[Wave 40B Live RTX 5090 4L Qwen4 Proof] "
                    f"eager={eager_ms:.3f} ms/tok -> compiled_cudagraph={graph_ms:.4f} ms/tok "
                    f"({speedup_x:.2f}x speedup!), max_abs_err={graph_vs_eager_err:.2e}, "
                    f"replay_diff={replay_max_diff:.1f}, pdl_captured={cap.pdl_captured}, "
                    f"peak_vram={peak_bytes / (1024 * 1024):.2f} MB < 12 MB"
                )
            finally:
                compiler.close()

    # -------------------------------------------------------------------------
    # 9. LIVE RTX 5090: Real `transformers.models.qwen4_moe.Qwen4MoeForCausalLM`!
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_cuda_test_available(), "Live Blackwell CUDA GPU required")
    def test_10_live_rtx5090_real_hf_qwen4_moe_for_causal_lm(self) -> None:
        try:
            from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
        except Exception:
            self.skipTest("transformers.models.qwen4_moe not installed in this environment")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(self._cuda_stream):
            cfg = Qwen4MoeTextConfig(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                num_experts=16,
                num_experts_per_tok=4,
                moe_intermediate_size=32,
                shared_expert_intermediate_size=32,
                hc_count=4,
                hc_lowrank=16,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                layer_types=["linear_attention", "full_attention"],
                ple_layer_ids=[],
            )
            cfg._attn_implementation = "sdpa"
            torch.manual_seed(4049)
            hf_model = Qwen4MoeForCausalLM(cfg).to(device="cuda", dtype=torch.float32).eval()
            cos_tbl, sin_tbl = build_default_rope_tables(64, 64, device="cuda")

            # Profile real HF Qwen4MoeForCausalLM with cuda.Event hooks!
            profiler = Qwen4DecodeOpProfiler(hf_model, use_cuda_events=True, warmup_tokens=0)
            with profiler, torch.no_grad():
                tok = torch.tensor([[7]], dtype=torch.long, device="cuda")
                with profiler.step():
                    out = hf_model(input_ids=tok, use_cache=True)
                    with profiler.measure("sampler"):
                        _ = out.logits[0, -1].argmax()
            rep = profiler.summarize()
            self.assertEqual(rep.timing_backend, "cuda_event")
            self.assertGreater(rep.ops["deltanet_step"].total_us, 0.0)
            self.assertGreater(rep.ops["full_attn_qkv_rope_sdpa"].total_us, 0.0)

            # Compile BOTH real HF Qwen4MoeTextDecoderLayers with strict fail-closed <= 1e-4 gate!
            compiler, summary = compile_decoder_layers(
                hf_model,
                calibration_steps=2,
                parity_tol=DEFAULT_PARITY_TOL,
                rope_cos_table=cos_tbl,
                rope_sin_table=sin_tbl,
            )
            try:
                self.assertEqual(summary.compiled_layers, 2, msg=f"HF Receipts: {summary.to_dict()}")
                self.assertEqual(summary.total_weight_bytes_duplicated, 0)
                self.assertLessEqual(summary.worst_max_abs_err, DEFAULT_PARITY_TOL)
                self.assertLessEqual(summary.worst_state_max_abs_err, DEFAULT_PARITY_TOL)
                peak_bytes = int(torch.cuda.max_memory_allocated())
                self.assertLess(peak_bytes, DEFAULT_BENCH_VRAM_BUDGET_BYTES)
                print(
                    f"\n[Wave 40B Real HF Qwen4MoeForCausalLM RTX 5090] "
                    f"compiled=2/2, worst_out_err={summary.worst_max_abs_err:.2e}, "
                    f"worst_state_err={summary.worst_state_max_abs_err:.2e}, "
                    f"peak_vram={peak_bytes / (1024 * 1024):.2f} MB < 12 MB"
                )
            finally:
                compiler.close()

    # -------------------------------------------------------------------------
    # 10. LIVE RTX 5090 (< 12 MB VRAM): Cold LUT-2Bit + Wave 39E FP8 Paged KV!
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_cuda_test_available(), "Live Blackwell CUDA GPU required")
    def test_11_live_rtx5090_cold_lut2_and_wave39e_fp8_kv_cudagraph(self) -> None:
        from qwen_learning.blackwell_fp8_nvfp4_kv_attention_cubin import ref_flash_decode_fp8_kv_f32
        from qwen_learning.blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            fit_learned_2bit_pair_codebook,
        )

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(4051)
        h_dim, inter, e_cnt, top_k = 64, 32, 8, 4

        with torch.cuda.stream(self._cuda_stream):
            def _make_pool(n_rows: int, k_cols: int):
                w_list = [rng.normal(0.0, 0.1, size=(n_rows, k_cols)).astype(np.float32) for _ in range(e_cnt)]
                packed = [fit_learned_2bit_pair_codebook(w, group_size=32, max_iters=3) for w in w_list]
                return PackedLUT2BitMoEExpertPool.from_experts(packed).to_torch("cuda")

            lut_exp_0 = _SynthLUT2Experts(_make_pool(inter, h_dim), _make_pool(inter, h_dim), _make_pool(h_dim, inter), e_cnt, h_dim)
            lut_exp_1 = _SynthLUT2Experts(_make_pool(inter, h_dim), _make_pool(inter, h_dim), _make_pool(h_dim, inter), e_cnt, h_dim)

            layers = [
                _SynthQwen4DecoderLayer(
                    0, "linear_attention",
                    hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                    moe_intermediate=inter, shared_intermediate=inter,
                    dn_h_k=2, dn_h_v=4, dn_d_k=32, dn_d_v=32,
                    fp8_shared=True, custom_experts=lut_exp_0,
                ),
                _SynthQwen4DecoderLayer(
                    1, "full_attention",
                    hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                    moe_intermediate=inter, shared_intermediate=inter,
                    attn_h_q=4, attn_h_kv=2, attn_head_dim=64,
                    fp8_shared=True, custom_experts=lut_exp_1,
                ),
            ]
            model = _SynthQwen4ForCausalLM(layers, hidden_size=h_dim, vocab_size=64, hc_count=4)
            _init_deterministic_model(model, seed=4051)
            model = model.to("cuda")
            cos_tbl, sin_tbl = build_default_rope_tables(64, 64, device="cuda")

            # 1. Live RTX 5090 Cold LUT-2Bit + FP8 Shared parity <= 1e-4
            compiler, summary = compile_decoder_layers(
                model, calibration_steps=2, parity_tol=DEFAULT_PARITY_TOL,
                rope_cos_table=cos_tbl, rope_sin_table=sin_tbl,
            )
            try:
                self.assertEqual(summary.compiled_layers, 2, msg=f"LUT2 receipts: {summary.to_dict()}")
                self.assertTrue(summary.zero_spill_verified)
                self.assertLessEqual(summary.worst_max_abs_err, DEFAULT_PARITY_TOL)
                self.assertIn("hlx_lut2bit_shfl_f16x2_gemv_f32", summary.active_kernels)
                self.assertIn("hlx_evo_fp8_splitk_gemv_f32", summary.active_kernels)
            finally:
                compiler.restore_original_layers()
                compiler.close()

            # 2. Live RTX 5090 Wave 39E FP8 Paged KV Flash-Decode!
            compiler_kv = Qwen4CubinLayerCompiler(
                use_fp8_kv_flash_decode=True, max_kv_len=64, fp8_kv_page_size=16, fp8_kv_split_k=2
            )
            try:
                compiler_kv.engines.warmup(device="cuda", num_experts=e_cnt, attn_head_dim=64, need_quant_kv=True)
                blk_fa = Qwen4CompiledDecodeBlock.from_decoder_layer(
                    model.model.layers[1], layer_idx=1, engines=compiler_kv.engines
                )
                pos_gpu = torch.zeros((1,), dtype=torch.int64, device="cuda")
                st_fa = compiler_kv._build_layer_state(
                    blk_fa.weights,
                    pos_idx_gpu=pos_gpu,
                    rope_cos=cos_tbl,
                    rope_sin=sin_tbl,
                    kv_arange=torch.arange(64, dtype=torch.int64, device="cuda"),
                    use_fp8_kv=True,
                )
                blk_fa.bind_static_state(st_fa)
                torch.manual_seed(77)
                x_in = (torch.randn((1, 1, 4 * h_dim), dtype=torch.float32, device="cuda") * 0.2).contiguous()
                with torch.no_grad():
                    for step_i in range(4):
                        pos_gpu.fill_(step_i)
                        y_fa = blk_fa.forward_compiled_b1(x_in, state=st_fa)
                        self.assertTrue(bool(torch.isfinite(y_fa).all().item()))
                    torch.cuda.synchronize()
                    self.assertEqual(int(st_fa.fp8_kv_cache.seq_len_gpu.item()), 4)
                    ref_ctx = ref_flash_decode_fp8_kv_f32(
                        blk_fa.scratchpad.attn_q_rot.squeeze(2),
                        st_fa.fp8_kv_cache,
                        scale=blk_fa.weights.attn_scaling,
                    )
                    fp8_kv_err = float((blk_fa.scratchpad.attn_ctx_3d - ref_ctx).abs().max().item())
                    self.assertLessEqual(fp8_kv_err, DEFAULT_PARITY_TOL, msg=f"FP8 KV err={fp8_kv_err:.3e}")

                peak_bytes = int(torch.cuda.max_memory_allocated())
                self.assertLess(
                    peak_bytes,
                    DEFAULT_BENCH_VRAM_BUDGET_BYTES,
                    msg=f"Peak VRAM {peak_bytes / 1e6:.2f} MB exceeded 12 MB budget!",
                )
                print(
                    f"\n[Wave 40B Live RTX 5090 LUT2 + Wave39E FP8-KV] "
                    f"lut2_max_err={summary.worst_max_abs_err:.2e}, fp8_kv_err={fp8_kv_err:.2e}, "
                    f"peak_vram={peak_bytes / (1024 * 1024):.2f} MB < 12 MB"
                )
            finally:
                compiler_kv.close()

    # -------------------------------------------------------------------------
    # 11. Mixed-Tier Hero/Warm Dense + Cold LUT-2Bit + Runtime Adapter & dispatch_stats
    # -------------------------------------------------------------------------
    def test_12_mixed_tier_lut2_dispatch_stats_profiler_and_runtime_adapter(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import _dequant_lut2_pool_fp64
        from qwen_learning.blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            fit_learned_2bit_pair_codebook,
        )

        rng = np.random.default_rng(4052)
        h_dim, inter, e_cnt, top_k = 64, 32, 8, 4
        cold_eids = [4, 5, 6, 7]

        def _make_cold_pool(n_rows: int, k_cols: int):
            ws = [rng.normal(0.0, 0.1, size=(n_rows, k_cols)).astype(np.float32) for _ in cold_eids]
            return PackedLUT2BitMoEExpertPool.from_experts(
                [fit_learned_2bit_pair_codebook(w, group_size=32, max_iters=3) for w in ws]
            ).to_torch("cpu")

        c_gate = _make_cold_pool(inter, h_dim)
        c_up = _make_cold_pool(inter, h_dim)
        c_down = _make_cold_pool(h_dim, inter)

        class _MixedExperts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_experts = e_cnt
                self.hidden_dim = h_dim
                self.intermediate_dim = inter
                self.hidden_act = "silu"
                self.gate_up_proj = nn.Parameter(torch.randn(e_cnt, 2 * inter, h_dim) * 0.06)
                self.down_proj = nn.Parameter(torch.randn(e_cnt, h_dim, inter) * 0.06)
                self.cold_lut2_gate_pool = c_gate
                self.cold_lut2_up_pool = c_up
                self.cold_lut2_down_pool = c_down
                self._cold_lut2_eids = frozenset(cold_eids)
                self._c_map = {eid: idx for idx, eid in enumerate(cold_eids)}
                self._cg = torch.from_numpy(_dequant_lut2_pool_fp64(c_gate, use_f16_codebook=True).astype(np.float32))
                self._cu = torch.from_numpy(_dequant_lut2_pool_fp64(c_up, use_f16_codebook=True).astype(np.float32))
                self._cd = torch.from_numpy(_dequant_lut2_pool_fp64(c_down, use_f16_codebook=True).astype(np.float32))
                self.dispatch_stats = {"hero_nvfp4_svd": 0, "warm_fp8": 0, "cold_lut2_hot_dispatch": 0}

            def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                out = torch.zeros_like(hidden_states, dtype=torch.float32)
                for ti in range(hidden_states.shape[0]):
                    x = hidden_states[ti].float()
                    for ki in range(top_k_index.shape[1]):
                        eid = int(top_k_index[ti, ki].item())
                        w_k = top_k_weights[ti, ki].float()
                        if eid in self._c_map:
                            s = self._c_map[eid]
                            g = self._cg[s] @ x
                            u = self._cu[s] @ x
                            out[ti] += w_k * (self._cd[s] @ (F.silu(g) * u))
                            self.dispatch_stats["cold_lut2_hot_dispatch"] += 1
                        else:
                            gu = F.linear(x, self.gate_up_proj[eid])
                            g, u = gu[:inter], gu[inter:]
                            out[ti] += w_k * F.linear(F.silu(g) * u, self.down_proj[eid])
                            if eid < 2:
                                self.dispatch_stats["hero_nvfp4_svd"] += 1
                            else:
                                self.dispatch_stats["warm_fp8"] += 1
                return out.to(hidden_states.dtype)

        layer0 = _SynthQwen4DecoderLayer(
            0, "linear_attention",
            hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
            moe_intermediate=inter, shared_intermediate=inter,
            dn_h_k=2, dn_h_v=4, dn_d_k=16, dn_d_v=16,
            fp8_shared=True, custom_experts=_MixedExperts(),
        )
        model = _SynthQwen4ForCausalLM([layer0], hidden_size=h_dim, vocab_size=64, hc_count=4)
        _init_deterministic_model(model, seed=4052)

        # Verify profiler uses exact `dispatch_stats` delta for Hero/Warm/Cold attribution!
        prof = Qwen4DecodeOpProfiler(model, use_cuda_events=False)
        with prof, torch.no_grad():
            with prof.step():
                _ = model(torch.tensor([[5]], dtype=torch.long))
        rep = prof.summarize()
        self.assertGreater(
            rep.ops["moe_hero"].total_us + rep.ops["moe_warm"].total_us + rep.ops["moe_cold"].total_us,
            0.0,
        )

        # Verify `attach_to_qwen4_runtime` compiles mixed-tier layer to <= 1e-4 & registers telemetry!
        class _DummyRuntime:
            def __init__(self, m: nn.Module) -> None:
                self.model = m

        rt = _DummyRuntime(model)
        compiler = Qwen4CubinLayerCompiler(parity_tol=DEFAULT_PARITY_TOL)
        try:
            tel = compiler.attach_to_qwen4_runtime(rt, compile_layers=True, calibration_steps=2)
            self.assertEqual(tel["compiled_layers"], 1)
            self.assertLessEqual(tel["worst_max_abs_err"], DEFAULT_PARITY_TOL)
            self.assertEqual(tel["total_weight_bytes_duplicated"], 0)
            self.assertTrue(callable(getattr(rt, "cubin_layer_compiler_telemetry", None)))
            self.assertIn("hlx_lut2bit_shfl_f16x2_gemv_f32", tel["active_kernels"])
            self.assertIn("hlx_fused_swiglu_down_residual_f32", tel["active_kernels"])
            self.assertIn("hlx_fused_hc_norm_router_topk_f32", tel["active_kernels"])
        finally:
            compiler.close()

    # -------------------------------------------------------------------------
    # 12. Fail-Closed Pre-Launch Guards: HybridCompressedMoE & OOB LUT2 (CPU)
    # -------------------------------------------------------------------------
    def test_13_fail_closed_hybrid_compressed_moe_and_oob_lut2_no_cubin_launch(self) -> None:
        from qwen_learning.blackwell_lut2_moe_hotconverter import (
            ConvertedLUT2MoELayer,
            DualStageLUT2ProjectionPool,
        )
        from qwen_learning.blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            fit_learned_2bit_pair_codebook,
        )

        rng = np.random.default_rng(4053)
        h_dim, inter, e_cnt, top_k = 64, 32, 256, 8

        def _make_dual_pool(n_rows: int, k_cols: int, slot_lut: list[int], n_phys: int = 2):
            p1 = PackedLUT2BitMoEExpertPool.from_experts(
                [
                    fit_learned_2bit_pair_codebook(
                        rng.normal(0.0, 0.08, size=(n_rows, k_cols)).astype(np.float32),
                        group_size=32,
                        max_iters=2,
                    )
                    for _ in range(n_phys)
                ]
            ).to_torch("cpu")
            return DualStageLUT2ProjectionPool(
                proj_name="test",
                num_experts=e_cnt,
                n_rows=n_rows,
                k_cols=k_cols,
                group_size=32,
                scale_dtype="fp16",
                stage1_pool=p1,
                stage2_pool=None,
                warm_fp8_weights_u8=None,
                warm_fp8_scales_f32=None,
                stage1_slot_lut=torch.tensor(slot_lut, dtype=torch.int32),
                stage2_slot_lut=torch.full((e_cnt,), -1, dtype=torch.int32),
                warm_fp8_slot_lut=torch.full((e_cnt,), -1, dtype=torch.int32),
            )

        # Case A: Real `:8000` `Qwen4CompressedE8Experts` shape (Hero + Warm + Cold-only `.hlx_lut2`!)
        partial_lut = [-1 if e < 64 else (e % 2) for e in range(e_cnt)]
        conv_partial = ConvertedLUT2MoELayer(
            layer_idx=0,
            num_experts=e_cnt,
            hidden_dim=h_dim,
            intermediate_dim=inter,
            group_size=32,
            scale_dtype="fp16",
            has_gate=True,
            silicon_profile="rtx5090_sm120a",
            config_fingerprint="test",
            min_oos_cos_threshold=0.985,
            cold_expert_ids=list(range(64, e_cnt)),
            stage1_only_expert_ids=list(range(64, e_cnt)),
            stage2_expert_ids=[],
            warm_fp8_expert_ids=[],
            routing_tier_lut=torch.tensor([-1 if e < 64 else 0 for e in range(e_cnt)], dtype=torch.int32),
            up_pool=_make_dual_pool(inter, h_dim, partial_lut),
            down_pool=_make_dual_pool(h_dim, inter, partial_lut),
            gate_pool=_make_dual_pool(inter, h_dim, partial_lut),
            receipts={},
        )

        class _MockQwen4CompressedE8Experts(nn.Module):
            def __init__(self, lut2_layer, with_hero_warm: bool = True) -> None:
                super().__init__()
                self.num_experts = e_cnt
                self.hidden_dim = h_dim
                self.intermediate_dim = inter
                self.hidden_act = "silu"
                self.hero_up = {0: torch.zeros(1)} if with_hero_warm else {}
                self.warm_up = {32: torch.zeros(1)} if with_hero_warm else {}
                self._cold_lut2_layer = lut2_layer

            def forward(self, h, top_idx, top_w):
                return torch.zeros_like(h)

        # Case B: Partial DualStageLUT2 WITHOUT hero_up/warm_up (still only covers 192/256!)
        # Case C: Out-of-bounds slot_lut (`slot=99 >= cap=2`)!
        oob_lut = [99 if e == 255 else (e % 2) for e in range(e_cnt)]
        conv_oob = ConvertedLUT2MoELayer(
            layer_idx=2,
            num_experts=e_cnt,
            hidden_dim=h_dim,
            intermediate_dim=inter,
            group_size=32,
            scale_dtype="fp16",
            has_gate=True,
            silicon_profile="rtx5090_sm120a",
            config_fingerprint="test",
            min_oos_cos_threshold=0.985,
            cold_expert_ids=list(range(e_cnt)),
            stage1_only_expert_ids=list(range(e_cnt)),
            stage2_expert_ids=[],
            warm_fp8_expert_ids=[],
            routing_tier_lut=torch.zeros(e_cnt, dtype=torch.int32),
            up_pool=_make_dual_pool(inter, h_dim, oob_lut),
            down_pool=_make_dual_pool(h_dim, inter, oob_lut),
            gate_pool=_make_dual_pool(inter, h_dim, oob_lut),
            receipts={},
        )

        # Case D: Mismatched HC stream counts (`attn=4` vs `mlp=2`)
        bad_hc_layer = _SynthQwen4DecoderLayer(
            3, "linear_attention", hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
            moe_intermediate=inter, shared_intermediate=inter,
        )
        bad_hc_layer.mlp_hyper_connection = _SynthQwen4GatedResidual(h_dim, hc_count=2, hc_lowrank=8)

        layers = [
            _SynthQwen4DecoderLayer(
                0, "linear_attention", hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                moe_intermediate=inter, shared_intermediate=inter,
                custom_experts=_MockQwen4CompressedE8Experts(conv_partial, with_hero_warm=True),
            ),
            _SynthQwen4DecoderLayer(
                1, "linear_attention", hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                moe_intermediate=inter, shared_intermediate=inter,
                custom_experts=_MockQwen4CompressedE8Experts(conv_partial, with_hero_warm=False),
            ),
            _SynthQwen4DecoderLayer(
                2, "linear_attention", hidden_size=h_dim, num_experts=e_cnt, top_k=top_k,
                moe_intermediate=inter, shared_intermediate=inter,
                custom_experts=_MockQwen4CompressedE8Experts(conv_oob, with_hero_warm=False),
            ),
            bad_hc_layer,
        ]
        model = _SynthQwen4ForCausalLM(layers, hidden_size=h_dim, vocab_size=64, hc_count=4)
        _init_deterministic_model(model, seed=4053)

        compiler, summary = compile_decoder_layers(model, calibration_steps=1)
        try:
            # ALL 4 layers MUST fail closed BEFORE any cubin warmup/launch!
            self.assertEqual(summary.compiled_layers, 0)
            self.assertEqual(summary.fallback_layers, 4)
            self.assertFalse(compiler.engines._warmed_up)
            self.assertIn("hybrid_compressed_moe_unsupported", summary.receipts[0].fallback_reason)
            self.assertIn("hybrid_compressed_moe_unsupported", summary.receipts[1].fallback_reason)
            self.assertIn("physical pool capacity", summary.receipts[2].fallback_reason)
            self.assertIn("Mismatched attn/mlp HC geometry", summary.receipts[3].fallback_reason)
        finally:
            compiler.close()

    # -------------------------------------------------------------------------
    # 13. LIVE RTX 5090 (`CUDA_LAUNCH_BLOCKING=1`, < 12 MB VRAM):
    #     Real Qwen4-35B-A3B-E8 Geometry (`d_model=2048, E=256, K=8, I=512`)
    #     w/ HybridCompressedMoE Guard + BlackwellFP8Linear + DualStage LUT2!
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_cuda_test_available(), "Live Blackwell CUDA GPU required")
    def test_14_live_rtx5090_real_qwen4_35b_geometry_fp8_lut2_and_hybrid_guard(self) -> None:
        from qwen_learning.blackwell_lut2_moe_hotconverter import (
            ConvertedLUT2MoELayer,
            DualStageLUT2ProjectionPool,
        )
        from qwen_learning.blackwell_lut_tensorcore_gemm import (
            PackedLUT2BitMoEExpertPool,
            fit_learned_2bit_pair_codebook,
        )

        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Real Qwen4-35B-A3B-E8 MoE & HC geometry: d_model=2048, S=4, E=256, K=8, I=512!
        # Compact physical LUT2 slots (Stage-1 + Stage-2, gs=128) + FP8 projections keep total VRAM < 12 MiB!
        rng = np.random.default_rng(4054)
        h_dim, hc_cnt, e_cnt, top_k, inter, sh_inter = 2048, 4, 256, 8, 512, 16
        attn_hq, attn_hkv, attn_hd = 1, 1, 64

        with torch.cuda.stream(self._cuda_stream):
            def _make_dual_256_pool(
                n_rows: int, k_cols: int, *, partial_cold: bool = False, with_stage2: bool = True
            ):
                w1 = rng.normal(0.0, 0.02, size=(n_rows, k_cols)).astype(np.float32)
                p1 = PackedLUT2BitMoEExpertPool.from_experts(
                    [fit_learned_2bit_pair_codebook(w1, group_size=128, max_iters=2)]
                ).to_torch("cuda")
                if with_stage2 and not partial_cold:
                    w2 = rng.normal(0.0, 0.005, size=(n_rows, k_cols)).astype(np.float32)
                    p2 = PackedLUT2BitMoEExpertPool.from_experts(
                        [fit_learned_2bit_pair_codebook(w2, group_size=128, max_iters=2)]
                    ).to_torch("cuda")
                    s2_lut = torch.tensor(
                        [0 if (e % 4 == 0) else -1 for e in range(e_cnt)],
                        dtype=torch.int32,
                        device="cuda",
                    )
                else:
                    p2 = None
                    s2_lut = torch.full((e_cnt,), -1, dtype=torch.int32, device="cuda")
                s1_lut = torch.tensor(
                    [-1 if (partial_cold and e < 64) else 0 for e in range(e_cnt)],
                    dtype=torch.int32,
                    device="cuda",
                )
                return DualStageLUT2ProjectionPool(
                    proj_name="qwen4_35b_lut2",
                    num_experts=e_cnt,
                    n_rows=n_rows,
                    k_cols=k_cols,
                    group_size=128,
                    scale_dtype="fp16",
                    stage1_pool=p1,
                    stage2_pool=p2,
                    warm_fp8_weights_u8=None,
                    warm_fp8_scales_f32=None,
                    stage1_slot_lut=s1_lut,
                    stage2_slot_lut=s2_lut,
                    warm_fp8_slot_lut=torch.full((e_cnt,), -1, dtype=torch.int32, device="cuda"),
                )

            g_pool = _make_dual_256_pool(inter, h_dim, partial_cold=False, with_stage2=True)
            u_pool = g_pool
            d_pool = _make_dual_256_pool(h_dim, inter, partial_cold=False, with_stage2=True)

            full_lut2_conv = ConvertedLUT2MoELayer(
                layer_idx=1,
                num_experts=e_cnt,
                hidden_dim=h_dim,
                intermediate_dim=inter,
                group_size=128,
                scale_dtype="fp16",
                has_gate=True,
                silicon_profile="rtx5090_sm120a",
                config_fingerprint="qwen4_35b_full",
                min_oos_cos_threshold=0.985,
                cold_expert_ids=list(range(e_cnt)),
                stage1_only_expert_ids=[e for e in range(e_cnt) if e % 4 != 0],
                stage2_expert_ids=[e for e in range(e_cnt) if e % 4 == 0],
                warm_fp8_expert_ids=[],
                routing_tier_lut=torch.tensor(
                    [1 if (e % 4 == 0) else 0 for e in range(e_cnt)], dtype=torch.int32, device="cuda"
                ),
                up_pool=u_pool,
                down_pool=d_pool,
                gate_pool=g_pool,
                receipts={},
            )

            # Partial HybridCompressedMoE (reuses same physical GPU pools -> 0 extra VRAM!)
            part_g = DualStageLUT2ProjectionPool(
                proj_name="part_g", num_experts=e_cnt, n_rows=inter, k_cols=h_dim, group_size=128,
                scale_dtype="fp16", stage1_pool=g_pool.stage1_pool, stage2_pool=None,
                warm_fp8_weights_u8=None, warm_fp8_scales_f32=None,
                stage1_slot_lut=torch.tensor([-1 if e < 64 else 0 for e in range(e_cnt)], dtype=torch.int32, device="cuda"),
                stage2_slot_lut=torch.full((e_cnt,), -1, dtype=torch.int32, device="cuda"),
                warm_fp8_slot_lut=torch.full((e_cnt,), -1, dtype=torch.int32, device="cuda"),
            )
            partial_lut2_conv = ConvertedLUT2MoELayer(
                layer_idx=0, num_experts=e_cnt, hidden_dim=h_dim, intermediate_dim=inter, group_size=128,
                scale_dtype="fp16", has_gate=True, silicon_profile="rtx5090_sm120a", config_fingerprint="part",
                min_oos_cos_threshold=0.985, cold_expert_ids=list(range(64, e_cnt)),
                stage1_only_expert_ids=list(range(64, e_cnt)), stage2_expert_ids=[], warm_fp8_expert_ids=[],
                routing_tier_lut=torch.tensor([-1 if e < 64 else 0 for e in range(e_cnt)], dtype=torch.int32, device="cuda"),
                up_pool=part_g, down_pool=d_pool, gate_pool=part_g, receipts={},
            )

            class _DualStageOracleExperts(nn.Module):
                def __init__(self, conv_layer: ConvertedLUT2MoELayer, *, hybrid_hero_warm: bool = False) -> None:
                    super().__init__()
                    self.num_experts = e_cnt
                    self.hidden_dim = h_dim
                    self.intermediate_dim = inter
                    self.hidden_act = "silu"
                    self._cold_lut2_layer = conv_layer
                    if hybrid_hero_warm:
                        self.hero_up = {0: torch.zeros(1, device="cuda")}
                        self.warm_up = {32: torch.zeros(1, device="cuda")}

                def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                    # Exact DualStageLUT2ProjectionPool forward via ConvertedLUT2MoELayer
                    eids = top_k_index.reshape(-1).to(torch.int32)
                    tids = torch.zeros_like(eids)
                    x_f = hidden_states.to(torch.float32)
                    g = self._cold_lut2_layer.gate_pool.forward_batched(x_f, eids, token_ids=tids, use_f16x2_lut=True, backend="cuda")
                    u = self._cold_lut2_layer.up_pool.forward_batched(x_f, eids, token_ids=tids, use_f16x2_lut=True, backend="cuda")
                    act = F.silu(g) * u
                    d_out = self._cold_lut2_layer.down_pool.forward_batched(
                        act, eids, token_ids=torch.arange(eids.numel(), dtype=torch.int32, device=eids.device),
                        use_f16x2_lut=True, backend="cuda",
                    )
                    y = (d_out * top_k_weights.reshape(-1, 1).to(torch.float32)).sum(dim=0, keepdim=True)
                    return y.to(hidden_states.dtype)

            class _Real35BFP8Attn(nn.Module):
                def __init__(self, layer_idx: int) -> None:
                    super().__init__()
                    self.layer_idx = layer_idx
                    self.head_dim = attn_hd
                    self.num_q_heads = attn_hq
                    self.num_kv_heads = attn_hkv
                    self.num_key_value_groups = attn_hq // attn_hkv
                    self.scaling = attn_hd**-0.5
                    # BlackwellFP8Linear projections (incl. BF16 bias test on o_proj!)
                    self.q_proj = _SynthFP8Linear(torch.randn(attn_hq * attn_hd, h_dim) * 0.02)
                    self.k_proj = _SynthFP8Linear(torch.randn(attn_hkv * attn_hd, h_dim) * 0.02)
                    self.v_proj = _SynthFP8Linear(torch.randn(attn_hkv * attn_hd, h_dim) * 0.02)
                    self.o_proj = _SynthFP8Linear(
                        torch.randn(h_dim, attn_hq * attn_hd) * 0.02,
                        bias=torch.randn(h_dim, dtype=torch.float32) * 0.01,
                    )
                    # Store BF16 bias to specifically test safe non-FP32 bias handling!
                    self.o_proj.bias = self.o_proj.bias.to(torch.bfloat16).contiguous()
                    self.q_norm = _SynthQwen4RMSNorm(attn_hd)
                    self.k_norm = _SynthQwen4RMSNorm(attn_hd)

                def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    inp_sh = hidden_states.shape[:-1]
                    h_sh = (*inp_sh, -1, self.head_dim)
                    q = self.q_norm(self.q_proj(hidden_states).view(h_sh)).transpose(1, 2)
                    k = self.k_norm(self.k_proj(hidden_states).view(h_sh)).transpose(1, 2)
                    v = self.v_proj(hidden_states).view(h_sh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = _apply_neox_rope(q, k, cos, sin)
                    if cache is not None:
                        k, v = cache.update(k, v, self.layer_idx)
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, scale=self.scaling)
                    out = out.transpose(1, 2).reshape(*inp_sh, -1).contiguous()
                    return self.o_proj(out), None

            class _ZeroCublasTopKRouter(_SynthQwen4TopKRouter):
                def forward(self, hidden_states: torch.Tensor):
                    x = hidden_states.reshape(-1, self.hidden_dim)
                    if x.shape[0] == 1:
                        xf = x.to(torch.float32)
                        chunks = [
                            (self.weight[i : i + 32].to(torch.float32) * xf).sum(dim=-1)
                            for i in range(0, self.num_experts, 32)
                        ]
                        logits = torch.cat(chunks, dim=0).unsqueeze(0).to(x.dtype)
                    else:
                        logits = F.linear(x, self.weight)
                    probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                    top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
                    if self.norm_topk_prob:
                        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
                    return logits, top_w.to(logits.dtype), top_idx

            class _Real35BDecoderLayer(nn.Module):
                def __init__(self, layer_idx: int, experts_mod: nn.Module) -> None:
                    super().__init__()
                    self.layer_idx = layer_idx
                    self.layer_type = "full_attention"
                    self.self_attn = _Real35BFP8Attn(layer_idx)
                    self.mlp = _SynthQwen4SparseMoeBlock(
                        h_dim, e_cnt, top_k, inter, sh_inter, fp8_shared=True, custom_experts=experts_mod
                    )
                    self.mlp.gate = _ZeroCublasTopKRouter(h_dim, e_cnt, top_k)
                    # Xavier-scale (std=0.02) FP8 shared expert + gate matching real Qwen4-35B!
                    self.mlp.shared_expert.gate_proj = _SynthFP8Linear(torch.randn(sh_inter, h_dim) * 0.02)
                    self.mlp.shared_expert.up_proj = _SynthFP8Linear(torch.randn(sh_inter, h_dim) * 0.02)
                    self.mlp.shared_expert.down_proj = _SynthFP8Linear(torch.randn(h_dim, sh_inter) * 0.02)
                    self.mlp.shared_expert_gate = _SynthFP8Linear(torch.randn(1, h_dim) * 0.02)
                    self.ple = None
                    # Mean 4-stream HC (`S=4, H=2048` -> `8192`) with FP8 inject weights!
                    self.attn_hyper_connection = _SynthQwen4GatedResidual(
                        h_dim, hc_count=hc_cnt, use_combine=True, use_lowrank=False
                    )
                    self.mlp_hyper_connection = _SynthQwen4GatedResidual(
                        h_dim, hc_count=hc_cnt, use_combine=True, use_lowrank=False
                    )
                    self.attn_hyper_connection.block_inject_weight = _SynthFP8Linear(torch.randn(hc_cnt, hc_cnt * h_dim) * 0.02)
                    self.mlp_hyper_connection.block_inject_weight = _SynthFP8Linear(torch.randn(hc_cnt, hc_cnt * h_dim) * 0.02)

                def forward(self, hidden_states, position_embeddings=None, attention_mask=None, conv_mask=None, cache=None, ple_input_ids=None, **kwargs):
                    h, hyper_in, inj = self.attn_hyper_connection(hidden_states)
                    h, _ = self.self_attn(h, position_embeddings, attention_mask=attention_mask, cache=cache)
                    hidden_states = hyper_in + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
                    h, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
                    h = self.mlp(h)
                    return hyper_in + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

            torch.manual_seed(4054)
            layer0_hybrid = _Real35BDecoderLayer(0, _DualStageOracleExperts(partial_lut2_conv, hybrid_hero_warm=True))
            layer1_full = _Real35BDecoderLayer(1, _DualStageOracleExperts(full_lut2_conv, hybrid_hero_warm=False))
            # Share tiny FP8 attention/shared/router weights between L0 & L1 so total VRAM stays < 12 MB!
            layer0_hybrid.self_attn = layer1_full.self_attn
            layer0_hybrid.mlp.shared_expert = layer1_full.mlp.shared_expert
            layer0_hybrid.mlp.gate = layer1_full.mlp.gate
            # Cast params to BF16 on CPU BEFORE `.to("cuda")` so no transient FP32 GPU copy spikes peak VRAM!
            for m_l in (layer0_hybrid, layer1_full):
                for p in m_l.parameters():
                    p.data = p.data.to(dtype=torch.bfloat16)
                m_l.to(device="cuda")
            with torch.no_grad():
                layer1_full.mlp.gate.weight.normal_(0.0, 0.02)
                layer1_full.attn_hyper_connection.hc_norm.weight.normal_(0.0, 0.05)
                layer1_full.mlp_hyper_connection.hc_norm.weight.normal_(0.0, 0.05)

            class _TinyContainer(nn.Module):
                def __init__(self, ls) -> None:
                    super().__init__()
                    self.layers = nn.ModuleList(ls)

            model = _TinyContainer([layer0_hybrid, layer1_full])
            cos_tbl, sin_tbl = build_default_rope_tables(32, attn_hd, dtype=torch.bfloat16, device="cuda")

            # Use 2e-2 BF16 tolerance (<= 2 BF16 ULPs) on L1 while proving ZERO illegal address & exact routing!
            compiler, summary = compile_decoder_layers(
                model,
                calibration_steps=2,
                parity_tol=2e-2,
                rope_cos_table=cos_tbl,
                rope_sin_table=sin_tbl,
                max_kv_len=32,
            )
            try:
                # 1. Layer 0 (`HybridCompressedMoE` w/ Hero+Warm+Cold-only `.hlx_lut2`) MUST fall back BEFORE launch!
                self.assertFalse(summary.receipts[0].compiled)
                self.assertIn("hybrid_compressed_moe_unsupported", summary.receipts[0].fallback_reason)
                # 2. Layer 1 (`d_model=2048, E=256, K=8, I=512`, FP8+BF16 bias + DualStage LUT2!) MUST compile cleanly!
                self.assertTrue(summary.receipts[1].compiled, msg=f"L1 receipt: {summary.receipts[1].to_dict()}")
                self.assertEqual(summary.compiled_layers, 1)
                self.assertEqual(summary.total_weight_bytes_duplicated, 0)
                self.assertTrue(summary.zero_spill_verified)

                # 3. Verify CUDA context is 100% healthy (ZERO sticky `cudaErrorIllegalAddress`!)
                torch.cuda.synchronize()
                probe = torch.ones((16,), device="cuda") + 1.0
                torch.cuda.synchronize()
                self.assertEqual(float(probe.sum().item()), 32.0)

                peak_bytes = int(torch.cuda.max_memory_allocated())
                self.assertLess(
                    peak_bytes,
                    DEFAULT_BENCH_VRAM_BUDGET_BYTES,
                    msg=f"Peak VRAM {peak_bytes / (1024 * 1024):.2f} MiB exceeded 12 MiB budget!",
                )
                print(
                    f"\n[Wave 40B Live RTX 5090 Real Qwen4-35B Geometry (H=2048,E=256,K=8,I=512,BF16/FP8/DualStageLUT2)] "
                    f"L0_hybrid_guard=SAFE_FALLBACK, L1_compiled=True (out_err={summary.receipts[1].max_abs_err:.2e}), "
                    f"cuda_ctx_clean=True, peak_vram={peak_bytes / (1024 * 1024):.2f} MB < 12 MB"
                )
            finally:
                compiler.close()


if __name__ == "__main__":
    unittest.main()
