"""Rigorous CPU-verified pytest suite for Wave 12B: Blackwell Overdrive v2.

Covers all 4 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check
  - Pillar 1: Fused Zero-HBM SwiGLU + E8 parity (FP32 & BF16) + HBM accounting
  - Pillar 2: Fused FlashAttention + phi-Shell E8-KV online-softmax parity + KV bandwidth accounting
  - Pillar 3: Software-pipelined Split-K persistent tANS + E8 GEMV parity (B=1..8) + HBM accounting
  - Pillar 4: Zero-allocation static-workspace CUDAGraphPool + fullgraph torch.compile + autograd parity
  - Roofline verifier & fail-closed negative controls (NaN/Inf/corrupted scales)
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.blackwell_overdrive_v2 import (
    BLACKWELL_SM120_GEMV_CONFIGS,
    CUDAGraphPool,
    E8PackedLinearWeight,
    PhiShellE8KVCache,
    benchmark_overdrive_v2_roofline,
    estimate_flash_e8kv_hbm_traffic,
    estimate_swiglu_e8_hbm_traffic,
    pack_e8_shell256_linear,
    pack_phi_shell_e8_kv,
    pack_tans_e8_weight,
    reference_e8_swiglu_expert,
    reference_flash_e8kv_decode,
    register_helix_overdrive_v2_ops,
    triton_flash_e8kv_decode,
    triton_fused_e8_swiglu_expert,
    triton_pipelined_splitk_e8_gemv,
)


def test_lazy_torch_and_triton_import() -> None:
    """Importing blackwell_overdrive_v2 must NOT eagerly import torch or triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.blackwell_overdrive_v2 as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "assert len(m.BLACKWELL_SM120_GEMV_CONFIGS) >= 4; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_pillar1_fused_e8_swiglu_parity_fp32_and_bf16() -> None:
    """Pillar 1: Zero-HBM SwiGLU + E8 achieves <1e-4 FP32 and <2e-2 BF16 parity + >4x HBM savings."""
    g = torch.Generator().manual_seed(101)
    d_model, d_ff = 64, 160
    wg = pack_e8_shell256_linear(torch.randn((d_ff, d_model), generator=g) * 0.25)
    wu = pack_e8_shell256_linear(torch.randn((d_ff, d_model), generator=g) * 0.25)
    wd = pack_e8_shell256_linear(torch.randn((d_model, d_ff), generator=g) * 0.25)

    # 3D (B, T, D) input with non-divisible tile_ff=48
    x = torch.randn((2, 3, d_model), generator=g, dtype=torch.float32)
    out_fp32 = triton_fused_e8_swiglu_expert(x, wg, wu, wd, tile_ff=48)
    ref_fp32 = reference_e8_swiglu_expert(x, wg, wu, wd)
    err_fp32 = float((out_fp32 - ref_fp32).abs().max().item())
    assert err_fp32 < 1e-4, f"FP32 SwiGLU+E8 max_abs_err={err_fp32}"

    # BF16 parity
    x_bf16 = x.to(torch.bfloat16)
    out_bf16 = triton_fused_e8_swiglu_expert(x_bf16, wg, wu, wd, tile_ff=32)
    ref_bf16 = reference_e8_swiglu_expert(x_bf16, wg, wu, wd)
    err_bf16 = float((out_bf16.float() - ref_bf16.float()).abs().max().item())
    assert out_bf16.dtype == torch.bfloat16
    assert err_bf16 < 2e-2, f"BF16 SwiGLU+E8 max_abs_err={err_bf16}"

    # Zero-HBM accounting
    hbm = estimate_swiglu_e8_hbm_traffic(batch_tokens=8, d_model=4096, d_ff=14336, dtype_bytes=2)
    assert hbm["materialized_dff_hbm_bytes"] == 0
    assert hbm["activation_hbm_reduction_ratio"] > 4.0
    assert hbm["kernel_launches_eliminated"] == 3


def test_pillar2_flash_e8kv_online_softmax_parity_and_hbm() -> None:
    """Pillar 2: Fused FlashAttention + phi-Shell E8-KV achieves <1e-4 online-softmax parity & >=2.5x BW cut."""
    g = torch.Generator().manual_seed(202)
    h_q, h_kv, seq_len, head_dim = 8, 2, 137, 64  # non-divisible seq_len to exercise tail tile
    k = torch.randn((h_kv, seq_len, head_dim), generator=g) * 0.6
    v = torch.randn((h_kv, seq_len, head_dim), generator=g) * 0.6
    cache = pack_phi_shell_e8_kv(k, v)

    # 3D (B, H_q, D) and 2D (H_q, D) queries across multiple block sizes
    q3 = torch.randn((2, h_q, head_dim), generator=g)
    ref3 = reference_flash_e8kv_decode(q3, cache)
    for blk_n in (16, 32, 64):
        out3 = triton_flash_e8kv_decode(q3, cache, block_n=blk_n)
        err = float((out3 - ref3).abs().max().item())
        assert err < 1e-4, f"block_n={blk_n} max_abs_err={err}"

    q2 = q3[0]
    out2 = triton_flash_e8kv_decode(q2, cache, block_n=24)
    ref2 = reference_flash_e8kv_decode(q2, cache)
    assert out2.shape == q2.shape
    assert float((out2 - ref2).abs().max().item()) < 1e-4

    # Bandwidth accounting for long-context decode
    hbm = estimate_flash_e8kv_hbm_traffic(n_tokens=65536, h_kv=2, head_dim=128, dtype_bytes=2)
    assert hbm["materialized_fp16_kv_hbm_bytes"] == 0
    assert hbm["bandwidth_reduction_vs_fp16"] >= 2.5
    assert hbm["bandwidth_reduction_vs_unfused_e8kv"] > 10.0


def test_pillar3_pipelined_splitk_tans_e8_gemv_parity_and_accounting() -> None:
    """Pillar 3: Split-K tANS + E8 GEMV matches dense reference for B=1..8 with exact HBM accounting."""
    assert all(cfg.num_stages == 4 for cfg in BLACKWELL_SM120_GEMV_CONFIGS)

    g = torch.Generator().manual_seed(303)
    n_out, k_in = 96, 256
    w_raw = torch.randn((n_out, k_in), generator=g) * 0.25
    w_tans = pack_tans_e8_weight(w_raw)
    w_dense = w_tans.dequantize(dtype=torch.float32)

    # Verify B = 1, 2, 4, 8 and 1D decode vector across split_k = 1, 2, 4, 8
    for batch_sz, sk in ((1, 4), (2, 2), (4, 4), (8, 8)):
        x = torch.randn((batch_sz, k_in), generator=g, dtype=torch.float32)
        out, tel = triton_pipelined_splitk_e8_gemv(x, w_tans, split_k=sk, return_telemetry=True)
        ref = x @ w_dense.t()
        err = float((out - ref).abs().max().item())
        assert err < 1e-4, f"B={batch_sz}, split_k={sk} max_abs_err={err}"
        assert tel["hbm_bytes_saved_ratio"] > 3.0
        assert tel["num_stages"] == 4
        assert tel["split_k"] == sk

    x1d = torch.randn((k_in,), generator=g, dtype=torch.float32)
    out1d = triton_pipelined_splitk_e8_gemv(x1d, w_tans, split_k=4)
    ref1d = x1d @ w_dense.t()
    assert out1d.shape == (n_out,)
    assert float((out1d - ref1d).abs().max().item()) < 1e-4


def test_pillar4_cuda_graph_pool_zero_allocation_and_buckets() -> None:
    """Pillar 4A: CUDAGraphPool maintains 0 steady-state allocations and stable buffer pointers."""
    g = torch.Generator().manual_seed(404)
    d_model, d_ff = 32, 64
    wg = pack_e8_shell256_linear(torch.randn((d_ff, d_model), generator=g) * 0.2)
    wu = pack_e8_shell256_linear(torch.randn((d_ff, d_model), generator=g) * 0.2)
    wd = pack_e8_shell256_linear(torch.randn((d_model, d_ff), generator=g) * 0.2)

    pool = CUDAGraphPool(force_cpu_replay=True)
    for b_key in (1, 4, 8):
        sample = torch.randn((b_key, d_model), generator=g)
        pool.capture_bucket(
            b_key,
            lambda inp, ws: triton_fused_e8_swiglu_expert(inp, wg, wu, wd, tile_ff=32) + ws * 0.0,
            sample,
            workspace_specs=(((b_key, d_model), torch.float32),),
        )

    assert pool.select_bucket(1) == 1
    assert pool.select_bucket(3) == 4
    assert pool.select_bucket(6) == 8

    out_ptrs_b4: set[int] = set()
    for _ in range(10):
        x4 = torch.randn((4, d_model), generator=g)
        out = pool.replay(4, x4)
        out_ptrs_b4.add(int(out.data_ptr()))
        ref = reference_e8_swiglu_expert(x4, wg, wu, wd)
        assert float((out - ref).abs().max().item()) < 1e-4

    stats = pool.pool_stats()
    assert stats.buckets == 3
    assert stats.total_replays == 10
    assert stats.steady_state_allocations == 0
    assert stats.ptr_stable is True
    assert len(out_ptrs_b4) == 1


def test_pillar4_custom_ops_fake_tensor_compile_and_autograd_parity() -> None:
    """Pillar 4B: FakeTensor, torch.compile(fullgraph=True) 0 graph breaks, and exact gradcheck."""
    ops = register_helix_overdrive_v2_ops()
    assert "fused_e8_swiglu" in ops and "flash_e8kv_decode" in ops

    g = torch.Generator().manual_seed(505)
    # Small float64 tensors for rigorous finite-difference gradcheck
    d_in, d_ff, d_out = 16, 16, 16
    wg = pack_e8_shell256_linear(torch.randn((d_ff, d_in), generator=g) * 0.2)
    wu = pack_e8_shell256_linear(torch.randn((d_ff, d_in), generator=g) * 0.2)
    wd = pack_e8_shell256_linear(torch.randn((d_out, d_ff), generator=g) * 0.2)

    x = torch.randn((2, d_in), generator=g, dtype=torch.float64, requires_grad=True)
    gs = wg.scales.to(torch.float64).detach().requires_grad_(True)
    us = wu.scales.to(torch.float64).detach().requires_grad_(True)
    ds = wd.scales.to(torch.float64).detach().requires_grad_(True)
    cb = wg.codebook.to(torch.float64).detach().requires_grad_(True)

    # 1. FakeTensorMode meta-kernel verification
    with FakeTensorMode():
        fx = torch.empty((2, d_in), dtype=torch.float32)
        f_out = ops["fused_e8_swiglu"](
            fx,
            torch.zeros((d_ff, d_in // 8), dtype=torch.uint8),
            torch.ones((d_ff,), dtype=torch.float32),
            torch.zeros((d_ff, d_in // 8), dtype=torch.uint8),
            torch.ones((d_ff,), dtype=torch.float32),
            torch.zeros((d_out, d_ff // 8), dtype=torch.uint8),
            torch.ones((d_out,), dtype=torch.float32),
            torch.zeros((256, 8), dtype=torch.float32),
        )
        assert tuple(f_out.shape) == (2, d_out)

    # 2. Fullgraph torch.compile (inference + training backward) with 0 graph breaks
    def _train_step_swiglu(inp, g_s, u_s, d_s, c_b):
        return ops["fused_e8_swiglu"](
            inp, wg.codes_u8, g_s, wu.codes_u8, u_s, wd.codes_u8, d_s, c_b
        )

    compiled_swiglu = torch.compile(_train_step_swiglu, fullgraph=True, backend="eager")
    y_comp = compiled_swiglu(x, gs, us, ds, cb)
    y_comp.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert gs.grad is not None and torch.isfinite(gs.grad).all()
    assert us.grad is not None and torch.isfinite(us.grad).all()
    assert ds.grad is not None and torch.isfinite(ds.grad).all()
    assert cb.grad is not None and torch.isfinite(cb.grad).all()

    # 3. Exact numerical finite-difference gradcheck on ALL differentiable inputs of fused_e8_swiglu
    x_gc = x.detach().clone().requires_grad_(True)
    gs_gc = gs.detach().clone().requires_grad_(True)
    us_gc = us.detach().clone().requires_grad_(True)
    ds_gc = ds.detach().clone().requires_grad_(True)
    cb_gc = cb.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e: ops["fused_e8_swiglu"](
            a, wg.codes_u8, b, wu.codes_u8, c, wd.codes_u8, d, e
        ),
        (x_gc, gs_gc, us_gc, ds_gc, cb_gc),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 4. Exact numerical gradcheck + fullgraph compile for flash_e8kv_decode
    h_q, h_kv, seq_len, head_dim = 4, 2, 12, 16
    kv = pack_phi_shell_e8_kv(
        torch.randn((h_kv, seq_len, head_dim), generator=g) * 0.5,
        torch.randn((h_kv, seq_len, head_dim), generator=g) * 0.5,
    )
    q_gc = torch.randn((1, h_q, head_dim), generator=g, dtype=torch.float64, requires_grad=True)
    ks_gc = kv.k_scales.to(torch.float64).detach().requires_grad_(True)
    vs_gc = kv.v_scales.to(torch.float64).detach().requires_grad_(True)
    kcb_gc = kv.k_codebook.to(torch.float64).detach().requires_grad_(True)
    vcb_gc = kv.v_codebook.to(torch.float64).detach().requires_grad_(True)
    attn_scale = 1.0 / math.sqrt(float(head_dim))

    compiled_kv = torch.compile(
        lambda q_i, ks_i, vs_i, kcb_i, vcb_i: ops["flash_e8kv_decode"](
            q_i, kv.k_codes, ks_i, kv.v_codes, vs_i, kcb_i, vcb_i, attn_scale
        ),
        fullgraph=True,
        backend="eager",
    )
    y_kv = compiled_kv(q_gc, ks_gc, vs_gc, kcb_gc, vcb_gc)
    assert y_kv.shape == q_gc.shape

    assert torch.autograd.gradcheck(
        lambda q_i, ks_i, vs_i, kcb_i, vcb_i: ops["flash_e8kv_decode"](
            q_i, kv.k_codes, ks_i, kv.v_codes, vs_i, kcb_i, vcb_i, attn_scale
        ),
        (q_gc, ks_gc, vs_gc, kcb_gc, vcb_gc),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_roofline_verifier_and_negative_controls() -> None:
    """End-to-end roofline verifier passes and all negative controls fail closed."""
    report = benchmark_overdrive_v2_roofline(seed=2026, device="cpu")
    assert report["ok"] is True
    assert report["pillar1_swiglu_e8"]["fp32_max_abs_err"] < 1e-4
    assert report["pillar1_swiglu_e8"]["bf16_max_abs_err"] < 2e-2
    assert report["pillar1_swiglu_e8"]["activation_hbm_reduction_ratio"] > 4.0
    assert report["pillar2_flash_e8kv"]["max_abs_err"] < 1e-4
    assert report["pillar2_flash_e8kv"]["bandwidth_reduction_vs_fp16"] >= 2.5
    assert report["pillar3_splitk_tans_e8_gemv"]["max_abs_err"] < 1e-4
    assert report["pillar3_splitk_tans_e8_gemv"]["hbm_bytes_saved_ratio"] > 4.0
    assert report["pillar4_graph_pool_and_autograd"]["steady_state_allocations"] == 0
    assert report["pillar4_graph_pool_and_autograd"]["grad_finite_diff_err"] < 1e-4
    assert all(report["negative_controls"].values())

    # Additional negative control: invalid scale <= 0 on flash_e8kv_decode
    kv = pack_phi_shell_e8_kv(torch.randn((2, 16, 32)), torch.randn((2, 16, 32)))
    q = torch.randn((4, 32))
    with pytest.raises(ValueError, match="scale"):
        triton_flash_e8kv_decode(q, kv, scale=0.0)


def test_lf_line_endings_in_wave12b_files() -> None:
    """All Wave 12B files must use pure LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/blackwell_overdrive_v2.py",
        "tests/test_blackwell_overdrive_v2.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
