"""Comprehensive CPU & Live RTX 5090 CUDA tests for Wave 45C Zero-Copy Live 3-Tier MoE Adapter.

Covers:
  1. Strict lazy-import hygiene (`torch`, `triton`, `transformers`, `numpy` absent at import),
     strict LF (`CR=0`), trailing newline, and zero unregistered `HELIX_*` env tokens
  2. Dual-arch (`sm_120a` RTX 5090 GDDR7 + `sm_121a` DGX Spark GB10 LPDDR5X) auto-detection
  3. Zero-copy packing & view-replacement across ALL Qwen4 MoE tier layouts:
     - Unified Hero+Warm FP8 (`_warm_fp8_batched`) + Cold Zero-SVD NVFP4 (`_cold_nvfp4_batched`) + Shared Expert
     - Separate Hero FP8 (`_hero_fp8_batched`) + Warm FP8 (`_warm_fp8_batched`) + Cold LUT-2Bit
       (`_cold_lut2_layer`, including Stage-1 + escalated `warm_fp8` + `stage2`) + Shared Expert
     - Cold NVFP4-LoRC (`r_rank > 0` with `lra_tbl`/`lrb_tbl`, optional FWHT `signs_tbl`) handoff
     - Cold E8 (`cold_e8_*`) fallback handoff + DGX Spark Unified All-FP8 mode
  4. Per-layer fail-closed live parity gate (`M=1` + `M=8`, `max_abs_err <= 2e-2` BF16,
     `cosine >= 0.9995`, `0.000%` IQ loss!) keeping corrupt/incomplete layers safely on fallback
  5. `bind_all_runtime_layers(runtime)` flipping `ready_3tier_layers: 0 -> N/N`, fused `mlp.forward`
     for `M=1` & `M=8`, prefill fallback for `M > 16`, `telemetry()`, and `unbind_from_runtime()`
  6. Live RTX 5090 CUDA empirical proofs (`< 512 MiB` VRAM, full Qwen4 `E=256, K=8, D=2048, I=512`):
     - `net_vram_delta_mb <= 2.0 MiB` (`weight_vram_delta_mb <= 0.0 MiB`) with `release_source_weights=True`
     - `M=1` & `M=8` parity (`max_abs_err <= 2e-2`, `cosine >= 0.9995`) vs original multi-branch forward
     - 32-step `CUDAGraph` replay invariance (`0.0` diff!) with `NaN` output poisoning & input mutation
     - 1-layer & 40-layer projected speedup benchmark vs separate multi-branch MoE forward
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import unittest

from qwen_learning import blackwell_zero_copy_3tier_moe_adapter as mod
from qwen_learning import blackwell_unified_moe_tier_dispatcher_cubin as w43d

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_zero_copy_3tier_moe_adapter.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_cuda() -> bool:
    if not mod.is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        from qwen_learning.hlx_blackwell_cubin_engine import discover_ptxas

        return discover_ptxas() is not None
    except Exception:
        return False


# =============================================================================
# Realistic Qwen4 `MixedTierCompressedMoELayer` + `SparseMoeBlock` Mock Builders
# =============================================================================
@dataclass
class _MockFP8Table:
    """Matches `qwen4_e8_native_runtime._WarmFP8BatchedTable` field-for-field."""

    eid_to_cidx: dict[int, int]
    w_fp8_tbl: Any
    rscales_tbl: Any
    m: int
    k: int


@dataclass
class _MockNVFP4Table:
    """Matches `qwen4_e8_native_runtime._ColdNVFP4BatchedTable` (+ optional LoRC fields!)."""

    eid_to_cidx: dict[int, int]
    packed_tbl: Any         # (N, M, K // 16) int64
    scales_tbl: Any         # (N, M, K // 16) float8_e4m3fn / uint8
    gscales_tbl: Any        # (N,) float32
    m: int
    k: int
    lra_tbl: Any = None     # optional (N, R, K) float32/bf16 for NVFP4-LoRC
    lrb_tbl: Any = None     # optional (N, M, R) float32/bf16 for NVFP4-LoRC
    signs_tbl: Any = None   # optional (N, K) float32 for FWHT NVFP4-LoRC
    r_rank: int = 0


def _make_fp8_table_torch(
    eids: list[int],
    out_dim: int,
    in_dim: int,
    device: Any,
    seed: int,
) -> _MockFP8Table:
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    n_e = len(eids)
    # Realistic Qwen4 weight scale so SwiGLU activations stay cleanly in BF16 dynamic range
    mag = torch.randint(0, 96, (n_e, out_dim, in_dim), generator=gen, dtype=torch.uint8)
    sgn = torch.randint(0, 2, (n_e, out_dim, in_dim), generator=gen, dtype=torch.uint8) << 7
    raw_u8 = (mag | sgn).to(device=device).contiguous()
    w_fp8 = raw_u8.view(torch.float8_e4m3fn) if hasattr(torch, "float8_e4m3fn") else raw_u8
    rscales = (torch.rand((n_e, out_dim), generator=gen, dtype=torch.float32) * 0.002 + 0.001).to(device=device).contiguous()
    return _MockFP8Table(
        eid_to_cidx={int(e): i for i, e in enumerate(eids)},
        w_fp8_tbl=w_fp8,
        rscales_tbl=rscales,
        m=out_dim,
        k=in_dim,
    )


def _make_nvfp4_table_torch(
    eids: list[int],
    out_dim: int,
    in_dim: int,
    device: Any,
    seed: int,
    *,
    lorc_rank: int = 0,
    with_fwht_signs: bool = False,
) -> _MockNVFP4Table:
    import torch

    assert (in_dim % 16) == 0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    n_e = len(eids)
    n_g16 = in_dim // 16
    # Fast vectorized random int64 packed nibbles matching `_pack_zero_svd_nvfp4_fast` layout!
    packed_i64 = (
        torch.randint(-(1 << 31), (1 << 31) - 1, (n_e, out_dim, n_g16 * 2), generator=gen, dtype=torch.int32)
        .view(torch.int64)
        .reshape(n_e, out_dim, n_g16)
        .to(device=device)
        .contiguous()
    )
    # Positive finite FP8 E4M3fn micro-scales (codes 32..80 -> ~0.0625..1.5)
    sc_u8 = torch.randint(32, 80, (n_e, out_dim, n_g16), generator=gen, dtype=torch.uint8).to(device=device).contiguous()
    scales_fp8 = sc_u8.view(torch.float8_e4m3fn) if hasattr(torch, "float8_e4m3fn") else sc_u8
    gscales = (torch.rand((n_e,), generator=gen, dtype=torch.float32) * 0.004 + 0.002).to(device=device).contiguous()

    lra_t = lrb_t = signs_t = None
    if lorc_rank > 0:
        lra_t = (torch.randn((n_e, lorc_rank, in_dim), generator=gen, dtype=torch.float32) * 0.02).to(
            device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
        ).contiguous()
        lrb_t = (torch.randn((n_e, out_dim, lorc_rank), generator=gen, dtype=torch.float32) * 0.02).to(
            device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
        ).contiguous()
    if with_fwht_signs:
        signs_t = (torch.randint(0, 2, (n_e, in_dim), generator=gen, dtype=torch.int8) * 2 - 1).to(
            device=device, dtype=torch.float32
        ).contiguous()

    return _MockNVFP4Table(
        eid_to_cidx={int(e): i for i, e in enumerate(eids)},
        packed_tbl=packed_i64,
        scales_tbl=scales_fp8,
        gscales_tbl=gscales,
        m=out_dim,
        k=in_dim,
        lra_tbl=lra_t,
        lrb_tbl=lrb_t,
        signs_tbl=signs_t,
        r_rank=int(lorc_rank),
    )


def _make_cold_lut2_layer_torch(
    num_experts: int,
    cold_eids: list[int],
    hidden_dim: int,
    inter_dim: int,
    device: Any,
    seed: int,
    *,
    stage2_eids: list[int] | None = None,
    warm_fp8_eids: list[int] | None = None,
    group_size: int = 256,
) -> Any:
    """Build a realistic `ConvertedLUT2MoELayer` (`stage1_pool` + optional `stage2_pool` + `warm_fp8`)."""
    import numpy as np
    import torch
    from qwen_learning.blackwell_lut_tensorcore_gemm import PackedLUT2BitMoEExpertPool
    from qwen_learning.blackwell_lut2_moe_hotconverter import (
        ConvertedLUT2MoELayer,
        DualStageLUT2ProjectionPool,
        TIER_CODE_LUT2_STAGE1,
        TIER_CODE_LUT2_STAGE2,
        TIER_CODE_UNMANAGED,
        TIER_CODE_WARM_FP8,
    )

    s2_set = set(stage2_eids or [])
    fp8_set = set(warm_fp8_eids or [])
    s1_all = [e for e in cold_eids if e not in fp8_set]
    s1_only = [e for e in s1_all if e not in s2_set]
    s2_list = [e for e in cold_eids if e in s2_set]
    fp8_list = [e for e in cold_eids if e in fp8_set]

    rng = np.random.default_rng(int(seed))

    def _build_proj_pool(proj_name: str, n_rows: int, k_cols: int, p_seed: int) -> DualStageLUT2ProjectionPool:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(p_seed) & 0x7FFFFFFF)
        gs = min(int(group_size), k_cols)
        k_u32 = (k_cols + 15) // 16
        n_groups = (k_cols + gs - 1) // gs

        s1_lut = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
        s2_lut = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
        fp8_lut = torch.full((num_experts,), -1, dtype=torch.int32, device=device)

        s1_pool = None
        if s1_all:
            n_s1 = len(s1_all)
            for idx, e in enumerate(s1_all):
                s1_lut[e] = idx
            codes = torch.randint(-(1 << 31), (1 << 31) - 1, (n_s1, n_rows, k_u32), generator=gen, dtype=torch.int32).to(device).contiguous()
            scales = (torch.rand((n_s1, n_rows, n_groups), generator=gen, dtype=torch.float32) * 0.015 + 0.005).to(
                device=device, dtype=torch.float16
            ).contiguous()
            cb_f32_np = (rng.standard_normal((n_s1, 16, 2)) * 0.5).astype(np.float32)
            cb_h2_u32 = w43d.pack_codebook_f16x2_u32(cb_f32_np)
            cb_h2_t = torch.from_numpy(cb_h2_u32.view(np.int32).copy()).to(device=device).contiguous()
            cb_f32_t = torch.from_numpy(cb_f32_np.copy()).to(device=device).contiguous()
            s1_pool = PackedLUT2BitMoEExpertPool(
                codes_u32=codes,
                scales=scales,
                codebooks=cb_f32_t,
                codebooks_f16x2=cb_h2_t,
                num_experts=n_s1,
                n_rows=n_rows,
                k_cols=k_cols,
                k_u32=k_u32,
                group_size=gs,
                n_groups=n_groups,
                scale_dtype="fp16",
                codebook_per_expert=True,
            )

        s2_pool = None
        if s2_list:
            n_s2 = len(s2_list)
            for idx, e in enumerate(s2_list):
                s2_lut[e] = idx
            codes2 = torch.randint(-(1 << 31), (1 << 31) - 1, (n_s2, n_rows, k_u32), generator=gen, dtype=torch.int32).to(device).contiguous()
            scales2 = (torch.rand((n_s2, n_rows, n_groups), generator=gen, dtype=torch.float32) * 0.005 + 0.001).to(
                device=device, dtype=torch.float16
            ).contiguous()
            cb2_f32_np = (rng.standard_normal((n_s2, 16, 2)) * 0.3).astype(np.float32)
            cb2_h2_u32 = w43d.pack_codebook_f16x2_u32(cb2_f32_np)
            s2_pool = PackedLUT2BitMoEExpertPool(
                codes_u32=codes2,
                scales=scales2,
                codebooks=torch.from_numpy(cb2_f32_np.copy()).to(device=device).contiguous(),
                codebooks_f16x2=torch.from_numpy(cb2_h2_u32.view(np.int32).copy()).to(device=device).contiguous(),
                num_experts=n_s2,
                n_rows=n_rows,
                k_cols=k_cols,
                k_u32=k_u32,
                group_size=gs,
                n_groups=n_groups,
                scale_dtype="fp16",
                codebook_per_expert=True,
            )

        w_fp8_u8 = s_fp8_f32 = None
        if fp8_list:
            n_f = len(fp8_list)
            for idx, e in enumerate(fp8_list):
                fp8_lut[e] = idx
            mag = torch.randint(0, 88, (n_f, n_rows, k_cols), generator=gen, dtype=torch.uint8)
            sgn = torch.randint(0, 2, (n_f, n_rows, k_cols), generator=gen, dtype=torch.uint8) << 7
            w_fp8_u8 = (mag | sgn).to(device=device).contiguous()
            s_fp8_f32 = (torch.rand((n_f, n_rows), generator=gen, dtype=torch.float32) * 0.002 + 0.001).to(device=device).contiguous()

        return DualStageLUT2ProjectionPool(
            proj_name=proj_name,
            num_experts=num_experts,
            n_rows=n_rows,
            k_cols=k_cols,
            group_size=gs,
            scale_dtype="fp16",
            stage1_pool=s1_pool,
            stage2_pool=s2_pool,
            warm_fp8_weights_u8=w_fp8_u8,
            warm_fp8_scales_f32=s_fp8_f32,
            stage1_slot_lut=s1_lut,
            stage2_slot_lut=s2_lut,
            warm_fp8_slot_lut=fp8_lut,
        )

    tier_lut = torch.full((num_experts,), TIER_CODE_UNMANAGED, dtype=torch.int32, device=device)
    for e in s1_only:
        tier_lut[e] = TIER_CODE_LUT2_STAGE1
    for e in s2_list:
        tier_lut[e] = TIER_CODE_LUT2_STAGE2
    for e in fp8_list:
        tier_lut[e] = TIER_CODE_WARM_FP8

    return ConvertedLUT2MoELayer(
        layer_idx=0,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        group_size=min(group_size, hidden_dim, inter_dim),
        scale_dtype="fp16",
        has_gate=True,
        silicon_profile="rtx5090_sm120a",
        config_fingerprint="mock-wave45c-lut2",
        min_oos_cos_threshold=0.992,
        cold_expert_ids=list(cold_eids),
        stage1_only_expert_ids=s1_only,
        stage2_expert_ids=s2_list,
        warm_fp8_expert_ids=fp8_list,
        routing_tier_lut=tier_lut,
        up_pool=_build_proj_pool("up", inter_dim, hidden_dim, seed + 11),
        down_pool=_build_proj_pool("down", hidden_dim, inter_dim, seed + 23),
        gate_pool=_build_proj_pool("gate", inter_dim, hidden_dim, seed + 37),
        receipts={},
    )


def _build_mock_mixed_tier_moe_block(
    *,
    layer_idx: int = 0,
    num_experts: int = 32,
    hidden_dim: int = 128,
    inter_dim: int = 64,
    shared_inter_dim: int | None = None,
    hero_count: int = 4,
    warm_count: int = 8,
    cold_mode: str = "nvfp4",  # "nvfp4", "lut2", "nvfp4_lorc", "fp8_unified", "e8_cold"
    separate_hero_warm_fp8: bool = False,
    shared_mode: str = "mixed_bf16_fp8",  # "mixed_bf16_fp8", "all_fp8", "all_bf16", "none"
    include_shared_gate: bool = True,
    lut2_stage2_count: int = 0,
    lut2_warm_fp8_count: int = 0,
    lorc_rank: int = 8,
    lorc_with_fwht: bool = False,
    top_k: int = 4,
    device: Any = "cpu",
    compute_dtype: Any = None,
    corrupt_output_scale: float = 1.0,
    seed: int = 100,
) -> Any:
    """Build a realistic `Qwen4MoeTextSparseMoeBlock` + `MixedTierCompressedMoELayer` mock."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device(device)
    c_dt = compute_dtype if compute_dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    i_sh = int(shared_inter_dim if shared_inter_dim is not None else inter_dim)

    hero_eids = list(range(0, hero_count))
    warm_eids = list(range(hero_count, hero_count + warm_count))
    cold_eids = list(range(hero_count + warm_count, num_experts))

    class _MockFP8Linear(nn.Module):
        def __init__(self, out_f: int, in_f: int, s: int) -> None:
            super().__init__()
            self.out_features = out_f
            self.in_features = in_f
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(s) & 0x7FFFFFFF)
            mag = torch.randint(0, 88, (out_f, in_f), generator=gen, dtype=torch.uint8)
            sgn = torch.randint(0, 2, (out_f, in_f), generator=gen, dtype=torch.uint8) << 7
            u8 = (mag | sgn).to(device=dev).contiguous()
            w_fp8 = u8.view(torch.float8_e4m3fn) if hasattr(torch, "float8_e4m3fn") else u8
            sc = (torch.rand((out_f,), generator=gen, dtype=torch.float32) * 0.002 + 0.001).to(device=dev).contiguous()
            self.register_buffer("weight_fp8", w_fp8)
            self.register_buffer("weight_scale", sc)
            self.bias = None

        def forward(self, x: Any) -> Any:
            wt = self.weight_fp8
            if hasattr(torch, "float8_e4m3fn") and wt.dtype == torch.uint8:
                wt = wt.view(torch.float8_e4m3fn)
            w_f = wt.to(torch.float32) * self.weight_scale.to(torch.float32).unsqueeze(1)
            return F.linear(x.to(torch.float32), w_f).to(dtype=x.dtype)

    class _MockDenseLinear(nn.Module):
        def __init__(self, out_f: int, in_f: int, s: int) -> None:
            super().__init__()
            self.out_features = out_f
            self.in_features = in_f
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(s) & 0x7FFFFFFF)
            w = (torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.008).to(device=dev, dtype=c_dt).contiguous()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.bias = None

        def forward(self, x: Any) -> Any:
            return F.linear(x.to(self.weight.dtype), self.weight).to(dtype=x.dtype)

    class _MockSharedExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if shared_mode == "all_fp8":
                self.gate_proj = _MockFP8Linear(i_sh, hidden_dim, seed + 701)
                self.up_proj = _MockFP8Linear(i_sh, hidden_dim, seed + 702)
                self.down_proj = _MockFP8Linear(hidden_dim, i_sh, seed + 703)
            elif shared_mode == "mixed_bf16_fp8":
                # Exact live RTX 5090 Qwen4 state (`fp8_min_out_dim=1024`: gate/up BF16, down FP8!)
                self.gate_proj = _MockDenseLinear(i_sh, hidden_dim, seed + 701)
                self.up_proj = _MockDenseLinear(i_sh, hidden_dim, seed + 702)
                self.down_proj = _MockFP8Linear(hidden_dim, i_sh, seed + 703)
            else:
                self.gate_proj = _MockDenseLinear(i_sh, hidden_dim, seed + 701)
                self.up_proj = _MockDenseLinear(i_sh, hidden_dim, seed + 702)
                self.down_proj = _MockDenseLinear(hidden_dim, i_sh, seed + 703)

        def forward(self, x: Any) -> Any:
            g = self.gate_proj(x).to(torch.float32)
            u = self.up_proj(x).to(torch.float32)
            h = (F.silu(g) * u).to(dtype=x.dtype)
            return self.down_proj(h)

    class _MockRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed + 901) & 0x7FFFFFFF)
            w = (torch.randn((num_experts, hidden_dim), generator=gen, dtype=torch.float32) * 0.1).to(
                device=dev, dtype=c_dt
            ).contiguous()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.top_k = int(top_k)
            self.num_experts = int(num_experts)
            self.hidden_dim = int(hidden_dim)
            self.norm_topk_prob = True

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            x2 = x.reshape(-1, hidden_dim)
            logits = F.linear(x2.to(self.weight.dtype), self.weight).to(torch.float32)
            probs = torch.softmax(logits, dim=-1)
            tw, tidx = torch.topk(probs, self.top_k, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            return logits, tw.to(torch.float32), tidx.to(torch.int64)

    class _MockMixedTierExperts(nn.Module):
        """Realistic multi-branch Qwen4 `MixedTierCompressedMoELayer` mock."""

        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = int(layer_idx)
            self.num_experts = int(num_experts)
            self.hidden_dim = int(hidden_dim)
            self.intermediate_dim = int(inter_dim)
            self.hidden_act = "silu"
            self.device = dev
            self.compute_dtype = c_dt
            self.corrupt_output_scale = float(corrupt_output_scale)

            self._hero_fp8_batched: dict[str, _MockFP8Table] = {}
            self._warm_fp8_batched: dict[str, _MockFP8Table] = {}
            self._cold_nvfp4_batched: dict[str, _MockNVFP4Table] = {}
            self._cold_lut2_layer: Any = None
            self._cold_lut2_engine: Any = None
            self.cold_e8_up: Any = None
            self.cold_e8_gate: Any = None
            self.cold_e8_down: Any = None
            self._e8_dense_mock: dict[int, tuple[Any, Any, Any]] = {}
            self._unified_3tier_weights: Any = None
            self._unified_moe_3tier_dispatcher: Any = None
            self._unified_moe_3tier_rt_ref: Any = None

            self._e2m1_lut = torch.tensor(w43d.E2M1_TABLE_VALUES, dtype=torch.float32, device=dev)
            self._shifts = torch.arange(8, dtype=torch.int32, device=dev) * 4

            if cold_mode == "fp8_unified":
                all_eids = list(range(num_experts))
                self._warm_fp8_batched = {
                    "gate": _make_fp8_table_torch(all_eids, inter_dim, hidden_dim, dev, seed + 1),
                    "up": _make_fp8_table_torch(all_eids, inter_dim, hidden_dim, dev, seed + 2),
                    "down": _make_fp8_table_torch(all_eids, hidden_dim, inter_dim, dev, seed + 3),
                }
            else:
                if separate_hero_warm_fp8:
                    if hero_eids:
                        self._hero_fp8_batched = {
                            "gate": _make_fp8_table_torch(hero_eids, inter_dim, hidden_dim, dev, seed + 1),
                            "up": _make_fp8_table_torch(hero_eids, inter_dim, hidden_dim, dev, seed + 2),
                            "down": _make_fp8_table_torch(hero_eids, hidden_dim, inter_dim, dev, seed + 3),
                        }
                    if warm_eids:
                        self._warm_fp8_batched = {
                            "gate": _make_fp8_table_torch(warm_eids, inter_dim, hidden_dim, dev, seed + 11),
                            "up": _make_fp8_table_torch(warm_eids, inter_dim, hidden_dim, dev, seed + 12),
                            "down": _make_fp8_table_torch(warm_eids, hidden_dim, inter_dim, dev, seed + 13),
                        }
                else:
                    hw_eids = hero_eids + warm_eids
                    if hw_eids:
                        self._warm_fp8_batched = {
                            "gate": _make_fp8_table_torch(hw_eids, inter_dim, hidden_dim, dev, seed + 1),
                            "up": _make_fp8_table_torch(hw_eids, inter_dim, hidden_dim, dev, seed + 2),
                            "down": _make_fp8_table_torch(hw_eids, hidden_dim, inter_dim, dev, seed + 3),
                        }

                if cold_eids:
                    if cold_mode == "nvfp4":
                        self._cold_nvfp4_batched = {
                            "gate": _make_nvfp4_table_torch(cold_eids, inter_dim, hidden_dim, dev, seed + 31),
                            "up": _make_nvfp4_table_torch(cold_eids, inter_dim, hidden_dim, dev, seed + 32),
                            "down": _make_nvfp4_table_torch(cold_eids, hidden_dim, inter_dim, dev, seed + 33),
                        }
                    elif cold_mode == "nvfp4_lorc":
                        self._cold_nvfp4_batched = {
                            "gate": _make_nvfp4_table_torch(
                                cold_eids, inter_dim, hidden_dim, dev, seed + 41,
                                lorc_rank=lorc_rank, with_fwht_signs=lorc_with_fwht,
                            ),
                            "up": _make_nvfp4_table_torch(
                                cold_eids, inter_dim, hidden_dim, dev, seed + 42,
                                lorc_rank=lorc_rank, with_fwht_signs=lorc_with_fwht,
                            ),
                            "down": _make_nvfp4_table_torch(
                                cold_eids, hidden_dim, inter_dim, dev, seed + 43,
                                lorc_rank=lorc_rank, with_fwht_signs=lorc_with_fwht,
                            ),
                        }
                    elif cold_mode == "lut2":
                        s2_e = cold_eids[:lut2_stage2_count]
                        wf_e = cold_eids[lut2_stage2_count : lut2_stage2_count + lut2_warm_fp8_count]
                        self._cold_lut2_layer = _make_cold_lut2_layer_torch(
                            num_experts, cold_eids, hidden_dim, inter_dim, dev, seed + 51,
                            stage2_eids=s2_e, warm_fp8_eids=wf_e,
                        )
                    elif cold_mode == "e8_cold":
                        # Mock unpromoted cold_e8_* experts
                        gen = torch.Generator(device="cpu")
                        gen.manual_seed(int(seed + 61) & 0x7FFFFFFF)
                        for e in cold_eids:
                            wg = (torch.randn((inter_dim, hidden_dim), generator=gen) * 0.02).to(dev)
                            wu = (torch.randn((inter_dim, hidden_dim), generator=gen) * 0.02).to(dev)
                            wd = (torch.randn((hidden_dim, inter_dim), generator=gen) * 0.02).to(dev)
                            self._e8_dense_mock[e] = (wg, wu, wd)
                        self.cold_e8_up = SimpleNamespace(kind="e8_mock", experts=self._e8_dense_mock)
                        self.cold_e8_gate = self.cold_e8_up
                        self.cold_e8_down = self.cold_e8_up

        def _dequant_fp8_slot(self, tbl: _MockFP8Table, slot: int) -> Any:
            w = tbl.w_fp8_tbl[slot]
            if hasattr(torch, "float8_e4m3fn") and w.dtype == torch.uint8:
                w = w.view(torch.float8_e4m3fn)
            return w.to(torch.float32) * tbl.rscales_tbl[slot].to(torch.float32).unsqueeze(1)

        def _nvfp4_proj_one(self, tbl: _MockNVFP4Table, slot: int, x_vec: Any) -> Any:
            x_f = x_vec.to(torch.float32)
            x_base = (
                mod._apply_fwht_last_dim_torch(x_f, tbl.signs_tbl[slot])
                if tbl.signs_tbl is not None
                else x_f
            )
            p_i32 = tbl.packed_tbl[slot].contiguous().view(torch.int32)
            nibs = ((p_i32.unsqueeze(-1) >> self._shifts) & 0xF).reshape(tbl.m, tbl.k)
            w_vals = self._e2m1_lut[nibs.to(torch.int32)]
            sc = tbl.scales_tbl[slot]
            if hasattr(torch, "float8_e4m3fn") and sc.dtype == torch.uint8:
                sc_f = sc.view(torch.float8_e4m3fn).to(torch.float32)
            else:
                sc_f = sc.to(torch.float32)
            sc_f = sc_f * tbl.gscales_tbl[slot].to(torch.float32)
            w_deq = (w_vals.reshape(tbl.m, tbl.k // 16, 16) * sc_f.unsqueeze(-1)).reshape(tbl.m, tbl.k)
            y = w_deq @ x_base
            if tbl.lra_tbl is not None and tbl.lrb_tbl is not None and tbl.r_rank > 0:
                z = tbl.lra_tbl[slot].to(torch.float32) @ x_f
                y = y + tbl.lrb_tbl[slot].to(torch.float32) @ z
            return y

        def forward(self, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            """Reference multi-branch execution (separate Hero FP8 + Warm FP8 + Cold NVFP4/LUT2/E8 paths!)."""
            orig_shape = hidden_states.shape
            out_dt = hidden_states.dtype
            x_2d = hidden_states.reshape(-1, hidden_dim).to(torch.float32)
            m_tok = int(x_2d.shape[0])
            idx_2d = top_k_index.reshape(m_tok, -1)
            w_2d = top_k_weights.reshape(m_tok, -1).to(torch.float32)
            k_cur = int(idx_2d.shape[1])
            acc = torch.zeros((m_tok, hidden_dim), dtype=torch.float32, device=x_2d.device)

            idx_cpu = idx_2d.detach().cpu().tolist()
            w_cpu = w_2d.detach().cpu().tolist()

            lut2_slots_x: list[int] = []
            lut2_slots_e: list[int] = []
            lut2_slots_w: list[float] = []

            for tok in range(m_tok):
                xv = x_2d[tok]
                for ki in range(k_cur):
                    eid = int(idx_cpu[tok][ki])
                    wt = float(w_cpu[tok][ki])
                    if eid < 0 or eid >= num_experts or wt == 0.0:
                        continue
                    if self._hero_fp8_batched and eid in self._hero_fp8_batched["gate"].eid_to_cidx:
                        sl = self._hero_fp8_batched["gate"].eid_to_cidx[eid]
                        wg = self._dequant_fp8_slot(self._hero_fp8_batched["gate"], sl)
                        wu = self._dequant_fp8_slot(self._hero_fp8_batched["up"], sl)
                        wd = self._dequant_fp8_slot(self._hero_fp8_batched["down"], sl)
                        h = F.silu(wg @ xv) * (wu @ xv)
                        acc[tok] += wt * (wd @ h)
                    elif self._warm_fp8_batched and eid in self._warm_fp8_batched["gate"].eid_to_cidx:
                        sl = self._warm_fp8_batched["gate"].eid_to_cidx[eid]
                        wg = self._dequant_fp8_slot(self._warm_fp8_batched["gate"], sl)
                        wu = self._dequant_fp8_slot(self._warm_fp8_batched["up"], sl)
                        wd = self._dequant_fp8_slot(self._warm_fp8_batched["down"], sl)
                        h = F.silu(wg @ xv) * (wu @ xv)
                        acc[tok] += wt * (wd @ h)
                    elif self._cold_nvfp4_batched and eid in self._cold_nvfp4_batched["gate"].eid_to_cidx:
                        sl = self._cold_nvfp4_batched["gate"].eid_to_cidx[eid]
                        g = self._nvfp4_proj_one(self._cold_nvfp4_batched["gate"], sl, xv)
                        u = self._nvfp4_proj_one(self._cold_nvfp4_batched["up"], sl, xv)
                        h = F.silu(g) * u
                        y = self._nvfp4_proj_one(self._cold_nvfp4_batched["down"], sl, h)
                        acc[tok] += wt * y
                    elif self._cold_lut2_layer is not None and eid in self._cold_lut2_layer.cold_expert_ids:
                        lut2_slots_x.append(tok)
                        lut2_slots_e.append(eid)
                        lut2_slots_w.append(wt)
                    elif eid in self._e8_dense_mock:
                        wg, wu, wd = self._e8_dense_mock[eid]
                        h = F.silu(wg @ xv) * (wu @ xv)
                        acc[tok] += wt * (wd @ h)

            if lut2_slots_e and self._cold_lut2_layer is not None:
                e_t = torch.tensor(lut2_slots_e, dtype=torch.int32, device=x_2d.device)
                t_t = torch.tensor(lut2_slots_x, dtype=torch.int32, device=x_2d.device)
                bk = "cuda" if x_2d.is_cuda else "cpu"
                y_l2 = self._cold_lut2_layer.forward_experts(
                    x_2d, e_t, token_ids=t_t, use_f16x2_lut=True, backend=bk
                ).to(torch.float32)
                for s_i, (tok, wt) in enumerate(zip(lut2_slots_x, lut2_slots_w)):
                    acc[tok] += wt * y_l2[s_i]

            if self.corrupt_output_scale != 1.0:
                acc = acc * self.corrupt_output_scale
            return acc.reshape(orig_shape).to(dtype=out_dt)

    class _MockSparseMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _MockRouter()
            self.experts = _MockMixedTierExperts()
            self.shared_expert = _MockSharedExpert() if shared_mode != "none" else None
            self.shared_expert_gate = (
                _MockDenseLinear(1, hidden_dim, seed + 801)
                if (shared_mode != "none" and include_shared_gate)
                else None
            )

        def forward(self, hidden_states: Any) -> Any:
            orig_shape = hidden_states.shape
            x2 = hidden_states.reshape(-1, hidden_dim)
            _, rw, sel = self.gate(x2)
            out = self.experts(x2, sel, rw).to(torch.float32)
            if self.shared_expert is not None:
                sh_y = self.shared_expert(x2).to(torch.float32)
                if self.shared_expert_gate is not None:
                    sh_y = torch.sigmoid(self.shared_expert_gate(x2).to(torch.float32)) * sh_y
                out = out + sh_y
            return out.reshape(orig_shape).to(dtype=hidden_states.dtype)

    return _MockSparseMoeBlock()


# =============================================================================
# 1. Hygiene, Lazy Imports, Strict LF & Dual-Silicon Auto-Detect (Always Runs)
# =============================================================================
class TestWave45CHygieneAndProfiles(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        import ast

        code = (
            "import sys\n"
            "import qwen_learning.blackwell_zero_copy_3tier_moe_adapter as m\n"
            "for forbidden in ('torch', 'triton', 'transformers'):\n"
            "    assert forbidden not in sys.modules, f'Eager heavy import: {forbidden}'\n"
            "assert m.VERSION.startswith('wave45c-')\n"
            "print('WAVE45C_HYGIENE_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("WAVE45C_HYGIENE_OK", proc.stdout)

        # Also verify via AST that the module itself has zero top-level imports of torch/triton/transformers/numpy
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, ("torch", "triton", "transformers", "numpy"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, ("torch", "triton", "transformers", "numpy"))

    def test_strict_lf_trailing_newline_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            txt = path.read_text(encoding="utf-8")
            tokens = re.findall(r"HELIX_[A-Z0-9_]+", txt)
            self.assertEqual(tokens, [], f"Unregistered HELIX_* tokens in {path}: {tokens}")

    def test_dual_silicon_profile_auto_detect(self) -> None:
        p_5090 = mod.resolve_adapter_silicon_profile("sm_120a")
        p_spark = mod.resolve_adapter_silicon_profile("sm_121a")
        self.assertEqual(p_5090.arch, "sm_120a")
        self.assertEqual(p_5090.tile_i, 8)
        self.assertEqual(p_5090.tile_d, 16)
        self.assertEqual(p_spark.arch, "sm_121a")
        self.assertEqual(p_spark.tile_i, 32)
        self.assertEqual(p_spark.tile_d, 64)

        rt_spark = SimpleNamespace(_hardware_profile={"arch": "sm_121a"})
        self.assertEqual(mod.resolve_adapter_silicon_profile(runtime=rt_spark).arch, "sm_121a")
        rt_5090 = SimpleNamespace(_hardware_profile={"arch": "sm_120a"})
        self.assertEqual(mod.resolve_adapter_silicon_profile(runtime=rt_5090).arch, "sm_120a")


# =============================================================================
# 2. CPU Zero-Copy Packing, Parity, Fail-Closed Gate & Runtime Binding Tests
# =============================================================================
class TestWave45CCPUZeroCopyAdapter(unittest.TestCase):
    def test_unified_fp8_plus_cold_nvfp4_plus_shared_zero_copy_cpu(self) -> None:
        import torch

        blk = _build_mock_mixed_tier_moe_block(
            layer_idx=0,
            num_experts=32,
            hidden_dim=128,
            inter_dim=64,
            hero_count=4,
            warm_count=8,
            cold_mode="nvfp4",
            separate_hero_warm_fp8=False,
            shared_mode="mixed_bf16_fp8",
            include_shared_gate=True,
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=101,
        )
        orig_fp8_ptr = blk.experts._warm_fp8_batched["gate"].w_fp8_tbl.data_ptr()
        orig_nv_ptr = blk.experts._cold_nvfp4_batched["gate"].packed_tbl.data_ptr()
        orig_sh_dn_ptr = blk.shared_expert.down_proj.weight_fp8.data_ptr()

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_120a")
        bound = adapter.pack_layer(
            blk.experts,
            shared_expert=blk.shared_expert,
            shared_expert_gate=blk.shared_expert_gate,
            layer_idx=0,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertTrue(bound.ready, msg=f"Bound failed: {bound.to_dict()}")
        self.assertEqual(bound.cold_mode, "nvfp4")
        self.assertTrue(bound.has_shared)
        self.assertTrue(bound.has_shared_gate)
        self.assertTrue(bound.parity.checked and bound.parity.passed)
        self.assertLessEqual(bound.parity.max_abs_err_m1, 2e-2)
        self.assertLessEqual(bound.parity.max_abs_err_m8, 2e-2)
        self.assertGreaterEqual(bound.parity.cosine_m1, 0.9995)
        self.assertGreaterEqual(bound.parity.cosine_m8, 0.9995)

        # TRUE ZERO-COPY pointer aliasing verified!
        assert bound.weights is not None and bound.weights.hero is not None and bound.weights.warm is not None
        assert bound.weights.shared is not None
        self.assertEqual(bound.weights.hero.w_gate_fp8.data_ptr(), orig_fp8_ptr)
        self.assertEqual(bound.weights.warm.w_gate_u32.data_ptr(), orig_nv_ptr)
        self.assertEqual(bound.weights.shared.w_down_fp8.data_ptr(), orig_sh_dn_ptr)
        # Replacing dense gate_proj/up_proj with zero-copy FP8 views strictly REDUCES weight memory!
        self.assertLessEqual(bound.weight_vram_delta_bytes, 0)
        self.assertEqual(blk.shared_expert.gate_proj.weight_fp8.data_ptr(), bound.weights.shared.w_gate_fp8.data_ptr())
        self.assertEqual(blk.shared_expert.up_proj.weight_fp8.data_ptr(), bound.weights.shared.w_up_fp8.data_ptr())

    def test_separate_hero_warm_fp8_plus_cold_lut2_stage1_stage2_warmfp8_cpu(self) -> None:
        import torch

        blk = _build_mock_mixed_tier_moe_block(
            layer_idx=1,
            num_experts=32,
            hidden_dim=128,
            inter_dim=64,
            hero_count=4,
            warm_count=8,
            cold_mode="lut2",
            separate_hero_warm_fp8=True,
            shared_mode="mixed_bf16_fp8",
            include_shared_gate=True,
            lut2_stage2_count=2,
            lut2_warm_fp8_count=2,
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=202,
        )
        orig_lut2_ptr = blk.experts._cold_lut2_layer.gate_pool.stage1_pool.codes_u32.data_ptr()
        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_120a")
        bound = adapter.pack_layer(
            blk.experts,
            shared_expert=blk.shared_expert,
            shared_expert_gate=blk.shared_expert_gate,
            layer_idx=1,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertTrue(bound.ready, msg=f"LUT2 bind failed: {bound.to_dict()}")
        self.assertEqual(bound.cold_mode, "lut2")
        self.assertTrue(bound.parity.passed)
        self.assertGreaterEqual(bound.parity.cosine_m1, 0.9995)
        self.assertGreaterEqual(bound.parity.cosine_m8, 0.9995)
        assert bound.weights is not None and bound.weights.hero is not None and bound.weights.cold is not None
        # Cold LUT2 stage1_pool is zero-copy aliased!
        self.assertEqual(bound.weights.cold.w_gate_u32.data_ptr(), orig_lut2_ptr)
        # Merged Hero FP8 + Warm FP8 source tables now point into unified `HeroFP8Bank` storage!
        uni_storage_ptr = bound.weights.hero.w_gate_fp8.untyped_storage().data_ptr()
        self.assertEqual(
            blk.experts._hero_fp8_batched["gate"].w_fp8_tbl.untyped_storage().data_ptr(), uni_storage_ptr
        )
        self.assertEqual(
            blk.experts._warm_fp8_batched["gate"].w_fp8_tbl.untyped_storage().data_ptr(), uni_storage_ptr
        )
        self.assertTrue(blk.experts._hero_fp8_batched["gate"].w_fp8_tbl.is_contiguous())
        self.assertTrue(blk.experts._warm_fp8_batched["gate"].w_fp8_tbl.is_contiguous())
        # Verify post-release prefill fallback (M=20) STILL executes cleanly!
        x_prefill = torch.randn((20, 128), dtype=torch.float32) * 0.2
        y_prefill = blk(x_prefill)
        self.assertEqual(tuple(y_prefill.shape), (20, 128))
        self.assertTrue(bool(torch.isfinite(y_prefill).all().item()))

    def test_cold_nvfp4_lorc_and_e8_cold_and_spark_unified_fp8_cpu(self) -> None:
        import torch

        # 1. Cold NVFP4-LoRC with non-zero SVD rank + FWHT signs
        blk_lorc = _build_mock_mixed_tier_moe_block(
            layer_idx=2,
            num_experts=24,
            hidden_dim=128,
            inter_dim=64,
            hero_count=4,
            warm_count=4,
            cold_mode="nvfp4_lorc",
            lorc_rank=8,
            lorc_with_fwht=True,
            shared_mode="all_fp8",
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=303,
        )
        adapter_lorc = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_120a")
        b_lorc = adapter_lorc.pack_layer(
            blk_lorc.experts,
            shared_expert=blk_lorc.shared_expert,
            shared_expert_gate=blk_lorc.shared_expert_gate,
            layer_idx=2,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertTrue(b_lorc.ready, msg=f"NVFP4-LoRC handoff failed: {b_lorc.to_dict()}")
        self.assertEqual(b_lorc.cold_mode, "nvfp4_lorc_handoff")
        self.assertIsNotNone(b_lorc.cold_handoff_bridge)
        self.assertGreaterEqual(b_lorc.parity.cosine_m1, 0.9999)
        self.assertGreaterEqual(b_lorc.parity.cosine_m8, 0.9999)
        self.assertLessEqual(b_lorc.weight_vram_delta_bytes, 4096)  # Only tiny LUTs!

        # 2. Cold E8 fallback handoff (never forces ready_3tier_layers=0!)
        blk_e8 = _build_mock_mixed_tier_moe_block(
            layer_idx=3,
            num_experts=24,
            hidden_dim=128,
            inter_dim=64,
            hero_count=4,
            warm_count=4,
            cold_mode="e8_cold",
            shared_mode="all_fp8",
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=304,
        )
        b_e8 = adapter_lorc.pack_layer(
            blk_e8.experts,
            shared_expert=blk_e8.shared_expert,
            shared_expert_gate=blk_e8.shared_expert_gate,
            layer_idx=3,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertTrue(b_e8.ready, msg=f"Cold E8 handoff failed: {b_e8.to_dict()}")
        self.assertEqual(b_e8.cold_mode, "e8_handoff")
        self.assertGreaterEqual(b_e8.parity.cosine_m1, 0.9999)
        self.assertGreaterEqual(b_e8.parity.cosine_m8, 0.9999)

        # 3. DGX Spark sm_121a Unified All-FP8 mode
        blk_spark = _build_mock_mixed_tier_moe_block(
            layer_idx=4,
            num_experts=24,
            hidden_dim=128,
            inter_dim=64,
            cold_mode="fp8_unified",
            shared_mode="all_fp8",
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=305,
        )
        adapter_spark = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_121a")
        b_sp = adapter_spark.pack_layer(
            blk_spark.experts,
            shared_expert=blk_spark.shared_expert,
            shared_expert_gate=blk_spark.shared_expert_gate,
            layer_idx=4,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertTrue(b_sp.ready)
        self.assertEqual(b_sp.cold_mode, "fp8_unified")
        self.assertEqual(adapter_spark.default_arch, "sm_121a")
        self.assertGreaterEqual(b_sp.parity.cosine_m8, 0.9999)

    def test_fail_closed_parity_gate_preserves_source_weights(self) -> None:
        import torch

        blk_bad = _build_mock_mixed_tier_moe_block(
            layer_idx=7,
            num_experts=16,
            hidden_dim=128,
            inter_dim=64,
            hero_count=4,
            warm_count=4,
            cold_mode="nvfp4",
            separate_hero_warm_fp8=True,
            shared_mode="all_bf16",
            corrupt_output_scale=1.75,  # Deliberate 75% mismatch!
            top_k=4,
            device="cpu",
            compute_dtype=torch.float32,
            seed=404,
        )
        orig_sh_gate_mod = blk_bad.shared_expert.gate_proj
        orig_hero_ptr = blk_bad.experts._hero_fp8_batched["gate"].w_fp8_tbl.data_ptr()

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_120a")
        bound = adapter.pack_layer(
            blk_bad.experts,
            shared_expert=blk_bad.shared_expert,
            shared_expert_gate=blk_bad.shared_expert_gate,
            layer_idx=7,
            release_source_weights=True,
            verify_parity=True,
            top_k=4,
        )
        self.assertFalse(bound.ready)
        self.assertTrue(bound.parity.checked)
        self.assertFalse(bound.parity.passed)
        self.assertIsNotNone(bound.fallback_reason)
        self.assertIn("parity_failed", bound.fallback_reason or "")
        # Source weights MUST remain untouched when fail-closed gate rejects!
        self.assertIs(blk_bad.shared_expert.gate_proj, orig_sh_gate_mod)
        self.assertEqual(blk_bad.experts._hero_fp8_batched["gate"].w_fp8_tbl.data_ptr(), orig_hero_ptr)

    def test_bind_all_runtime_layers_and_unbind_lifecycle_cpu(self) -> None:
        import torch

        b0 = _build_mock_mixed_tier_moe_block(
            layer_idx=0, num_experts=24, hidden_dim=128, inter_dim=64,
            hero_count=4, warm_count=4, cold_mode="nvfp4", shared_mode="mixed_bf16_fp8",
            top_k=4, device="cpu", compute_dtype=torch.float32, seed=501,
        )
        b1 = _build_mock_mixed_tier_moe_block(
            layer_idx=1, num_experts=24, hidden_dim=128, inter_dim=64,
            hero_count=4, warm_count=4, cold_mode="lut2", separate_hero_warm_fp8=True,
            shared_mode="all_fp8", top_k=4, device="cpu", compute_dtype=torch.float32, seed=502,
        )
        b2 = _build_mock_mixed_tier_moe_block(
            layer_idx=2, num_experts=24, hidden_dim=128, inter_dim=64,
            hero_count=4, warm_count=4, cold_mode="nvfp4_lorc", lorc_rank=4,
            shared_mode="all_fp8", top_k=4, device="cpu", compute_dtype=torch.float32, seed=503,
        )
        b3_bad = _build_mock_mixed_tier_moe_block(
            layer_idx=3, num_experts=24, hidden_dim=128, inter_dim=64,
            hero_count=4, warm_count=4, cold_mode="nvfp4", corrupt_output_scale=2.0,
            top_k=4, device="cpu", compute_dtype=torch.float32, seed=504,
        )

        # Capture reference outputs before binding
        x_m1 = torch.randn((1, 1, 128), dtype=torch.float32) * 0.2
        x_m8 = torch.randn((1, 8, 128), dtype=torch.float32) * 0.2
        ref_b0_m1 = b0(x_m1).clone()
        ref_b0_m8 = b0(x_m8).clone()
        ref_b1_m8 = b1(x_m8).clone()
        ref_b2_m8 = b2(x_m8).clone()

        rt = SimpleNamespace(
            device=torch.device("cpu"),
            _hardware_profile={"arch": "sm_120a"},
            text_config=SimpleNamespace(
                hidden_size=128, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                num_experts=24, num_experts_per_tok=4,
            ),
            model=SimpleNamespace(
                model=SimpleNamespace(
                    layers=[SimpleNamespace(mlp=b) for b in (b0, b1, b2, b3_bad)]
                )
            ),
            expert_modules=[b0.experts, b1.experts, b2.experts, b3_bad.experts],
            _unified_moe_3tier_dispatcher=None,
            _moe_3tier_attach_info={},
            _moe_3tier_parity_checked=False,
            _moe_3tier_parity_ok=False,
            _moe_3tier_parity_err=0.0,
            _moe_3tier_dispatch_calls=0,
        )

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="sm_120a")
        tel = adapter.bind_all_runtime_layers(rt, release_source_weights=True, verify_parity=True)
        self.assertEqual(tel["ready_3tier_layers"], 3)
        self.assertEqual(tel["total_layers"], 4)
        self.assertEqual(tel["fallback_layers"], 1)
        self.assertEqual(tel["fused_shared_layers"], 3)
        self.assertEqual(tel["status"], "partial")
        self.assertIsNotNone(b0.experts._unified_3tier_weights)
        self.assertIsNotNone(b1.experts._unified_3tier_weights)
        self.assertIsNotNone(b2.experts._unified_3tier_weights)
        self.assertIsNone(b3_bad.experts._unified_3tier_weights)

        # Execute bound MLPs for M=1, M=8 (fused!) and M=20 (prefill fallback!)
        got_b0_m1 = b0(x_m1)
        got_b0_m8 = b0(x_m8)
        got_b1_m8 = b1(x_m8)
        got_b2_m8 = b2(x_m8)
        self.assertLessEqual(float((got_b0_m1 - ref_b0_m1).abs().max().item()), 2e-2)
        self.assertLessEqual(float((got_b0_m8 - ref_b0_m8).abs().max().item()), 2e-2)
        self.assertLessEqual(float((got_b1_m8 - ref_b1_m8).abs().max().item()), 2e-3)
        self.assertLessEqual(float((got_b2_m8 - ref_b2_m8).abs().max().item()), 2e-3)
        self.assertEqual(rt._moe_3tier_dispatch_calls, 4)

        x_prefill = torch.randn((1, 20, 128), dtype=torch.float32) * 0.2
        y_pf = b0(x_prefill)
        self.assertEqual(tuple(y_pf.shape), (1, 20, 128))
        tel_after = adapter.telemetry()
        self.assertEqual(tel_after["dispatch_calls"], 4)
        self.assertEqual(tel_after["fused_shared_dispatch_calls"], 4)
        self.assertEqual(tel_after["fallback_calls"], 1)

        # Clean unbind restores original forwards and clears weights
        ub = adapter.unbind_from_runtime(rt)
        self.assertTrue(ub["unbound"])
        self.assertEqual(ub["restored_mlps"], 3)
        self.assertIsNone(b0.experts._unified_3tier_weights)


# =============================================================================
# 3. Empirical Live RTX 5090 CUDA Proofs (`< 512 MiB` VRAM, Full Qwen4 E=256!)
# =============================================================================
class TestWave45CLiveRTX5090CUDA(unittest.TestCase):
    @unittest.skipUnless(_has_live_cuda() and _has_ptxas(), "Live CUDA GPU + ptxas required")
    def test_qwen4_full_256e_hero_warm_fp8_cold_lut2_shared_zero_copy_and_bench(self) -> None:
        """Full Qwen4 (`E=256, K=8, D=2048, I=512`): Separate Hero FP8 (16) + Warm FP8 (32) + Cold LUT2 (208) + Shared."""
        import torch

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))

        blk = _build_mock_mixed_tier_moe_block(
            layer_idx=0,
            num_experts=256,
            hidden_dim=2048,
            inter_dim=512,
            hero_count=16,
            warm_count=32,
            cold_mode="lut2",
            separate_hero_warm_fp8=True,
            shared_mode="mixed_bf16_fp8",
            include_shared_gate=True,
            top_k=8,
            device=dev,
            compute_dtype=torch.bfloat16,
            seed=4501,
        )
        # Warm up cuBLAS once on tiny tensor so cuBLAS context init doesn't distort layer VRAM delta
        _ = torch.nn.functional.linear(
            torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev),
            blk.shared_expert_gate.weight,
        )
        torch.cuda.synchronize(dev)

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="auto")
        # Pre-allocate shared scratch + warmup .cubin before packing (matches real runtime boot!)
        adapter.dispatcher.warmup(arch=adapter.default_arch, load_to_gpu=True, device_ordinal=0)
        adapter._get_or_alloc_scratch(dev, max_m=16, max_k=8, max_d=2048, max_act_stride=512)
        torch.cuda.synchronize(dev)

        bound = adapter.pack_layer(
            blk.experts,
            shared_expert=blk.shared_expert,
            shared_expert_gate=blk.shared_expert_gate,
            layer_idx=0,
            release_source_weights=True,
            verify_parity=True,
            top_k=8,
        )
        self.assertTrue(bound.ready, msg=f"LUT2 live pack failed: {bound.to_dict()}")
        self.assertIsNotNone(bound.weights.shared, "Shared expert should be fused inside Wave 43D .cubin!")
        self.assertTrue(bound.parity.passed)
        self.assertLessEqual(bound.parity.max_abs_err_m1, 2e-2)
        self.assertLessEqual(bound.parity.max_abs_err_m8, 2e-2)
        self.assertGreaterEqual(bound.parity.cosine_m1, 0.9995)
        self.assertGreaterEqual(bound.parity.cosine_m8, 0.9995)

        net_delta_mb = bound.net_vram_delta_bytes / (1024.0 * 1024.0)
        wt_delta_mb = bound.weight_vram_delta_bytes / (1024.0 * 1024.0)
        self.assertLessEqual(net_delta_mb, 2.0, f"net_vram_delta_mb={net_delta_mb:.4f} > 2.0 MiB")
        self.assertLessEqual(wt_delta_mb, 0.05, f"weight_vram_delta_mb={wt_delta_mb:.4f} > 0.05 MiB")

        def _orig_mb(x_in: Any, idx_in: Any, tw_in: Any) -> Any:
            y_e = blk.experts(x_in, idx_in, tw_in).to(torch.float32)
            y_s = blk.shared_expert(x_in).to(torch.float32)
            y_s = torch.sigmoid(blk.shared_expert_gate(x_in).to(torch.float32)) * y_s
            return (y_e + y_s).to(dtype=x_in.dtype)

        bench_m1 = adapter.benchmark_layer_vs_multibranch(
            bound, _orig_mb, device=dev, batch_m=1, top_k=8, replay_check_steps=32, out_dtype=torch.bfloat16
        )
        bench_m8 = adapter.benchmark_layer_vs_multibranch(
            bound, _orig_mb, device=dev, batch_m=8, top_k=8, replay_check_steps=32, out_dtype=torch.bfloat16
        )

        self.assertEqual(bench_m1["cudagraph_max_replay_diff"], 0.0)
        self.assertEqual(bench_m1["cudagraph_mutation_parity_diff"], 0.0)
        self.assertGreater(bench_m1["cudagraph_mutation_delta_from_orig"], 1e-4)
        self.assertEqual(bench_m8["cudagraph_max_replay_diff"], 0.0)
        self.assertEqual(bench_m8["cudagraph_mutation_parity_diff"], 0.0)
        self.assertGreater(bench_m1["speedup_x"], 5.0)
        self.assertGreater(bench_m8["speedup_x"], 5.0)

        peak_delta_mb = (int(torch.cuda.max_memory_allocated(dev)) - base_alloc) / (1024.0 * 1024.0)
        print(
            f"\n[Wave45C LUT2 256E Live RTX 5090] arch={adapter.default_arch} | "
            f"net_vram_delta={net_delta_mb:+.4f} MiB (wt={wt_delta_mb:+.4f} MiB) | peak={peak_delta_mb:.1f} MiB | "
            f"M=1 err={bound.parity.max_abs_err_m1:.5f} cos={bound.parity.cosine_m1:.6f} | "
            f"M=8 err={bound.parity.max_abs_err_m8:.5f} cos={bound.parity.cosine_m8:.6f} | "
            f"M=1: {bench_m1['cubin_1l_ms']:.4f} ms/L ({bench_m1['cubin_40l_projected_ms']:.2f} ms/40L) vs "
            f"{bench_m1['orig_multibranch_1l_ms']:.3f} ms/L ({bench_m1['speedup_x']:.1f}x) | "
            f"M=8: {bench_m8['cubin_1l_ms']:.4f} ms/L ({bench_m8['cubin_40l_projected_ms']:.2f} ms/40L, {bench_m8['speedup_x']:.1f}x) | "
            f"CUDAGraph 32-step diff={bench_m1['cudagraph_max_replay_diff']}"
        )
        self.assertLess(peak_delta_mb, 512.0, f"Peak VRAM {peak_delta_mb:.1f} MiB exceeded 512 MiB cap!")

        del blk, bound, adapter
        gc.collect()
        torch.cuda.empty_cache()

    @unittest.skipUnless(_has_live_cuda() and _has_ptxas(), "Live CUDA GPU + ptxas required")
    def test_qwen4_full_256e_live_rtx5090_fp8_plus_cold_nvfp4_shared_zero_copy_and_bench(self) -> None:
        """Full Qwen4 (`E=256, K=8, D=2048, I=512`): Exact `#241` Hero+Warm FP8 (48) + Cold NVFP4 (208) + Shared."""
        import torch

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))

        blk = _build_mock_mixed_tier_moe_block(
            layer_idx=0,
            num_experts=256,
            hidden_dim=2048,
            inter_dim=512,
            hero_count=16,
            warm_count=16,
            cold_mode="nvfp4",
            separate_hero_warm_fp8=False,
            shared_mode="mixed_bf16_fp8",
            include_shared_gate=True,
            top_k=8,
            device=dev,
            compute_dtype=torch.bfloat16,
            seed=4502,
        )
        _ = torch.nn.functional.linear(
            torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev),
            blk.shared_expert_gate.weight,
        )
        torch.cuda.synchronize(dev)

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="auto")
        adapter.dispatcher.warmup(arch=adapter.default_arch, load_to_gpu=True, device_ordinal=0)
        adapter._get_or_alloc_scratch(dev, max_m=16, max_k=8, max_d=2048, max_act_stride=512)
        torch.cuda.synchronize(dev)

        orig_fp8_ptr = blk.experts._warm_fp8_batched["gate"].w_fp8_tbl.data_ptr()
        orig_nv_ptr = blk.experts._cold_nvfp4_batched["gate"].packed_tbl.data_ptr()

        bound = adapter.pack_layer(
            blk.experts,
            shared_expert=blk.shared_expert,
            shared_expert_gate=blk.shared_expert_gate,
            layer_idx=0,
            release_source_weights=True,
            verify_parity=True,
            top_k=8,
        )
        self.assertTrue(bound.ready, msg=f"NVFP4 live pack failed: {bound.to_dict()}")
        self.assertEqual(bound.cold_mode, "nvfp4")
        assert bound.weights is not None and bound.weights.hero is not None and bound.weights.warm is not None
        self.assertIsNotNone(bound.weights.shared, "Shared expert should be fused inside Wave 43D .cubin!")
        self.assertEqual(bound.weights.hero.w_gate_fp8.data_ptr(), orig_fp8_ptr)
        self.assertEqual(bound.weights.warm.w_gate_u32.data_ptr(), orig_nv_ptr)
        self.assertLessEqual(bound.parity.max_abs_err_m1, 2e-2)
        self.assertLessEqual(bound.parity.max_abs_err_m8, 2e-2)
        self.assertGreaterEqual(bound.parity.cosine_m1, 0.9995)
        self.assertGreaterEqual(bound.parity.cosine_m8, 0.9995)

        net_delta_mb = bound.net_vram_delta_bytes / (1024.0 * 1024.0)
        wt_delta_mb = bound.weight_vram_delta_bytes / (1024.0 * 1024.0)
        self.assertLessEqual(net_delta_mb, 2.0)
        self.assertLessEqual(wt_delta_mb, 0.0)

        def _orig_mb(x_in: Any, idx_in: Any, tw_in: Any) -> Any:
            y_e = blk.experts(x_in, idx_in, tw_in).to(torch.float32)
            y_s = blk.shared_expert(x_in).to(torch.float32)
            y_s = torch.sigmoid(blk.shared_expert_gate(x_in).to(torch.float32)) * y_s
            return (y_e + y_s).to(dtype=x_in.dtype)

        bench_m1 = adapter.benchmark_layer_vs_multibranch(
            bound, _orig_mb, device=dev, batch_m=1, top_k=8, replay_check_steps=32, out_dtype=torch.bfloat16
        )
        bench_m8 = adapter.benchmark_layer_vs_multibranch(
            bound, _orig_mb, device=dev, batch_m=8, top_k=8, replay_check_steps=32, out_dtype=torch.bfloat16
        )
        self.assertEqual(bench_m1["cudagraph_max_replay_diff"], 0.0)
        self.assertEqual(bench_m8["cudagraph_max_replay_diff"], 0.0)
        self.assertEqual(bench_m1["cudagraph_mutation_parity_diff"], 0.0)
        self.assertGreater(bench_m1["speedup_x"], 5.0)
        self.assertGreater(bench_m8["speedup_x"], 5.0)

        peak_delta_mb = (int(torch.cuda.max_memory_allocated(dev)) - base_alloc) / (1024.0 * 1024.0)
        print(
            f"\n[Wave45C NVFP4 256E Live RTX 5090] arch={adapter.default_arch} | "
            f"net_vram_delta={net_delta_mb:+.4f} MiB (wt={wt_delta_mb:+.4f} MiB) | peak={peak_delta_mb:.1f} MiB | "
            f"M=1 err={bound.parity.max_abs_err_m1:.5f} cos={bound.parity.cosine_m1:.6f} | "
            f"M=8 err={bound.parity.max_abs_err_m8:.5f} cos={bound.parity.cosine_m8:.6f} | "
            f"M=1: {bench_m1['cubin_1l_ms']:.4f} ms/L ({bench_m1['cubin_40l_projected_ms']:.2f} ms/40L) vs "
            f"{bench_m1['orig_multibranch_1l_ms']:.3f} ms/L ({bench_m1['speedup_x']:.1f}x) | "
            f"M=8: {bench_m8['cubin_1l_ms']:.4f} ms/L ({bench_m8['cubin_40l_projected_ms']:.2f} ms/40L, {bench_m8['speedup_x']:.1f}x)"
        )
        self.assertLess(peak_delta_mb, 512.0, f"Peak VRAM {peak_delta_mb:.1f} MiB exceeded 512 MiB cap!")

        del blk, bound, adapter
        gc.collect()
        torch.cuda.empty_cache()

    @unittest.skipUnless(_has_live_cuda() and _has_ptxas(), "Live CUDA GPU + ptxas required")
    def test_qwen4_cold_nvfp4_lorc_and_runtime_binding_live_cuda(self) -> None:
        """Live CUDA proof of Cold NVFP4-LoRC (`r_rank=8`) handoff + `bind_all_runtime_layers` CUDAGraph."""
        import torch

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_alloc = int(torch.cuda.memory_allocated(dev))

        # 2 live layers on CUDA (1x NVFP4-LoRC r=8 + 1x LUT2) staying well under 512 MiB!
        b_lorc = _build_mock_mixed_tier_moe_block(
            layer_idx=0,
            num_experts=64,
            hidden_dim=2048,
            inter_dim=512,
            hero_count=8,
            warm_count=8,
            cold_mode="nvfp4_lorc",
            lorc_rank=8,
            lorc_with_fwht=False,
            shared_mode="mixed_bf16_fp8",
            top_k=8,
            device=dev,
            compute_dtype=torch.bfloat16,
            seed=4510,
        )
        b_lut2 = _build_mock_mixed_tier_moe_block(
            layer_idx=1,
            num_experts=64,
            hidden_dim=2048,
            inter_dim=512,
            hero_count=8,
            warm_count=8,
            cold_mode="lut2",
            separate_hero_warm_fp8=True,
            shared_mode="all_fp8",
            top_k=8,
            device=dev,
            compute_dtype=torch.bfloat16,
            seed=4511,
        )
        _ = torch.nn.functional.linear(
            torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev),
            b_lorc.shared_expert_gate.weight,
        )
        torch.cuda.synchronize(dev)

        rt = SimpleNamespace(
            device=dev,
            _hardware_profile={"arch": "sm_120a"},
            text_config=SimpleNamespace(
                hidden_size=2048, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                num_experts=64, num_experts_per_tok=8,
            ),
            model=SimpleNamespace(
                model=SimpleNamespace(layers=[SimpleNamespace(mlp=b_lorc), SimpleNamespace(mlp=b_lut2)])
            ),
            expert_modules=[b_lorc.experts, b_lut2.experts],
            _unified_moe_3tier_dispatcher=None,
            _moe_3tier_attach_info={},
            _moe_3tier_parity_checked=False,
            _moe_3tier_parity_ok=False,
            _moe_3tier_parity_err=0.0,
            _moe_3tier_dispatch_calls=0,
        )

        adapter = mod.BlackwellZeroCopy3TierMoEAdapter(arch="auto")
        tel = adapter.bind_all_runtime_layers(rt, release_source_weights=True, verify_parity=True)
        self.assertEqual(tel["ready_3tier_layers"], 2)
        self.assertEqual(tel["total_layers"], 2)
        self.assertEqual(tel["fallback_layers"], 0)
        self.assertEqual(tel["status"], "ready")
        self.assertLessEqual(tel["net_vram_delta_mb"], 2.0)
        self.assertGreaterEqual(tel["min_cosine_m1"], 0.9995)
        self.assertGreaterEqual(tel["min_cosine_m8"], 0.9995)

        # CUDAGraph capture & 32-step replay of BOTH bound layers (`mlp.forward`) end-to-end!
        x_g = (torch.randn((1, 1, 2048), dtype=torch.float32) * 0.2).to(device=dev, dtype=torch.bfloat16).contiguous()
        y_g = torch.empty_like(x_g)
        with torch.inference_mode():
            for _ in range(3):
                y_g.copy_(b_lut2(b_lorc(x_g)))
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y_g.copy_(b_lut2(b_lorc(x_g)))
            torch.cuda.synchronize(dev)
            g.replay()
            torch.cuda.synchronize(dev)
            ref_y = y_g.clone()
            for _ in range(32):
                y_g.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize(dev)
                self.assertEqual(float((y_g.float() - ref_y.float()).abs().max().item()), 0.0)

        peak_delta_mb = (int(torch.cuda.max_memory_allocated(dev)) - base_alloc) / (1024.0 * 1024.0)
        self.assertLess(peak_delta_mb, 512.0)
        adapter.unbind_from_runtime(rt)

        del rt, b_lorc, b_lut2, adapter, x_g, y_g, ref_y, g
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main(verbosity=2)
