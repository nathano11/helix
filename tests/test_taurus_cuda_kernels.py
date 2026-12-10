"""Tests for TAURUS Core CUDA-Replacement Primitives (#5 FP8 GEMM, #6 150K QSA, #7 Grouped MoE)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from qwen_learning.sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    SigilRuntime,
    discover_ptxas,
    is_cuda_visible_enabled,
    pack_lut2_matrix,
    quantize_fp8_e4m3_per_row,
)
from qwen_learning.taurus_cuda_kernels import (
    TaurusCudaKernelSuite,
    cpu_fp8_gemm_tiled,
    cpu_grouped_moe_lut2,
    cpu_qsa_page_score_and_select,
    cpu_qsa_sparse_gqa_flash,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = REPO_ROOT / "qwen_learning" / "taurus_cuda_kernels.py"


def test_taurus_kernels_hygiene_and_dual_arch_zero_spill() -> None:
    raw = MOD_PATH.read_bytes()
    assert b"\r\n" not in raw
    txt = raw.decode("utf-8")
    assert "import torch" not in txt
    assert "from torch" not in txt
    assert "HELIX_" not in txt

    if discover_ptxas() is None:
        pytest.skip("ptxas unavailable")
    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        bundle = TaurusCudaKernelSuite.compile_all(arch=arch, enforce_zero_spill=True)
        assert len(bundle.cubins) == 4
        for name, st in bundle.stats.items():
            assert st.zero_spill, f"{name}@{arch} spilled registers!"
            assert st.cubin_bytes >= 64


def test_taurus_primitives_5_6_7_exact_parity() -> None:
    rng = np.random.default_rng(77)
    with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=48.0) as rt:
        suite = TaurusCudaKernelSuite(rt)
        try:
            # Primitive #5: Batched FP8-UVA GEMM (`M=16, N=512, K=256`, 0 B weight VRAM!)
            m, n, k = 16, 512, 256
            x_np = rng.standard_normal((m, k), dtype=np.float32) * 0.2
            w_u8, s_np = quantize_fp8_e4m3_per_row(rng.standard_normal((n, k), dtype=np.float32) * 0.05)
            ref_y = cpu_fp8_gemm_tiled(x_np, w_u8, s_np)
            xt = rt.arena.alloc_vram((m, k), "fp32", init_numpy=x_np)
            wt = rt.arena.alloc_uva((n, k), "fp8_e4m3", init_numpy=w_u8)
            st = rt.arena.alloc_vram((n,), "fp32", init_numpy=s_np)
            yt = rt.arena.alloc_vram((m, n), "fp32")
            suite.run_fp8_gemm(xt, wt, st, yt)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(yt.to_numpy() - ref_y))) <= 2e-4

            # Primitive #6: 150K-Context QSA Page Scoring (2,344 pages = 150,016 tokens!) + Sparse GQA-256 FlashAttn
            n_pages_150k, h_kv, h_q, head_dim = 2344, 2, 16, 256
            q_sum_np = rng.standard_normal((h_kv, head_dim), dtype=np.float32) * 0.2
            klm_np = rng.standard_normal((n_pages_150k, h_kv, head_dim), dtype=np.float32) * 0.2
            ref_sc, sel_np = cpu_qsa_page_score_and_select(
                q_sum_np, klm_np, budget_pages=8, sink_pages=2, local_pages=2
            )
            q_sum_t = rt.arena.alloc_vram(q_sum_np.shape, "fp32", init_numpy=q_sum_np)
            klm_t = rt.arena.alloc_uva(klm_np.shape, "fp32", init_numpy=klm_np)  # 0 B GPU VRAM!
            sc_t = rt.arena.alloc_vram((h_kv, n_pages_150k), "fp32")
            suite.run_qsa_page_score(q_sum_t, klm_t, sc_t)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(sc_t.to_numpy() - ref_sc))) <= 2e-4

            # Sparse GQA-256 FlashAttention over gathered selected pages (O(Tq * B_pages * S)!)
            tq, phys_pages, page_size = 8, 16, 32
            sel_phys = (sel_np % phys_pages).astype(np.int32)
            q_np = rng.standard_normal((tq, h_q, head_dim), dtype=np.float32) * 0.2
            kp_np = rng.standard_normal((phys_pages, page_size, h_kv, head_dim), dtype=np.float32) * 0.2
            vp_np = rng.standard_normal((phys_pages, page_size, h_kv, head_dim), dtype=np.float32) * 0.2
            ref_attn = cpu_qsa_sparse_gqa_flash(q_np, kp_np, vp_np, sel_phys)
            qt = rt.arena.alloc_vram(q_np.shape, "fp32", init_numpy=q_np)
            kpt = rt.arena.alloc_uva(kp_np.shape, "fp32", init_numpy=kp_np)
            vpt = rt.arena.alloc_uva(vp_np.shape, "fp32", init_numpy=vp_np)
            selt = rt.arena.alloc_vram(sel_phys.shape, "i32", init_numpy=sel_phys)
            out_a = rt.arena.alloc_vram(q_np.shape, "fp32")
            suite.run_qsa_sparse_gqa_flash(qt, kpt, vpt, selt, out_a)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(out_a.to_numpy() - ref_attn))) <= 5e-4

            # Primitive #7: Zero-Alloc Grouped Multi-Token Top-K 2-Bit LUT2-UVA MoE
            t_len, top_k, n_exp, d_m, h_ff, gsz = 16, 4, 8, 256, 512, 64
            xm_np = rng.standard_normal((t_len, d_m), dtype=np.float32) * 0.2
            ids_np = np.stack([rng.choice(n_exp, size=top_k, replace=False) for _ in range(t_len)]).astype(np.int32)
            wts_np = rng.uniform(0.1, 0.5, size=(t_len, top_k)).astype(np.float32)
            wts_np /= wts_np.sum(axis=1, keepdims=True)

            gq_list, gs_list, uq_list, us_list, dq_list, ds_list = [], [], [], [], [], []
            for _ in range(n_exp):
                gq, gs = pack_lut2_matrix(rng.standard_normal((h_ff, d_m), dtype=np.float32) * 0.04, group_size=gsz)
                uq, us = pack_lut2_matrix(rng.standard_normal((h_ff, d_m), dtype=np.float32) * 0.04, group_size=gsz)
                dq, ds = pack_lut2_matrix(rng.standard_normal((d_m, h_ff), dtype=np.float32) * 0.04, group_size=gsz)
                gq_list.append(gq); gs_list.append(gs)
                uq_list.append(uq); us_list.append(us)
                dq_list.append(dq); ds_list.append(ds)
            gq_all = np.stack(gq_list); gs_all = np.stack(gs_list)
            uq_all = np.stack(uq_list); us_all = np.stack(us_list)
            dq_all = np.stack(dq_list); ds_all = np.stack(ds_list)

            ref_moe = cpu_grouped_moe_lut2(
                xm_np, ids_np, wts_np, gq_all, gs_all, uq_all, us_all, dq_all, ds_all, group_size=gsz
            )
            xm_t = rt.arena.alloc_vram(xm_np.shape, "fp32", init_numpy=xm_np)
            ids_t = rt.arena.alloc_vram(ids_np.shape, "i32", init_numpy=ids_np)
            wts_t = rt.arena.alloc_vram(wts_np.shape, "fp32", init_numpy=wts_np)
            # ALL 8 experts parked in Tier-2 Pinned Host UVA -> 0 B GPU weight VRAM!
            v_before = rt.arena.vram_used_bytes
            gq_t = rt.arena.alloc_uva(gq_all.shape, "u8", init_numpy=gq_all)
            gs_t = rt.arena.alloc_uva(gs_all.shape, "fp32", init_numpy=gs_all)
            uq_t = rt.arena.alloc_uva(uq_all.shape, "u8", init_numpy=uq_all)
            us_t = rt.arena.alloc_uva(us_all.shape, "fp32", init_numpy=us_all)
            dq_t = rt.arena.alloc_uva(dq_all.shape, "u8", init_numpy=dq_all)
            ds_t = rt.arena.alloc_uva(ds_all.shape, "fp32", init_numpy=ds_all)
            assert rt.arena.vram_used_bytes == v_before
            out_m = rt.arena.alloc_vram((t_len, d_m), "fp32")
            suite.run_grouped_moe_lut2_uva(
                xm_t, ids_t, wts_t, gq_t, gs_t, uq_t, us_t, dq_t, ds_t, out_m, group_size=gsz
            )
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(out_m.to_numpy() - ref_moe))) <= 2e-4
        finally:
            suite.close()


@pytest.mark.skipif(not is_cuda_visible_enabled(), reason="Requires live CUDA GPU")
def test_taurus_primitives_5_6_7_live_zero_torch_bench() -> None:
    script = r"""
import json, sys, numpy as np
from qwen_learning.sigil_lang_runtime import SigilRuntime, quantize_fp8_e4m3_per_row, pack_lut2_matrix
from qwen_learning.taurus_cuda_kernels import TaurusCudaKernelSuite, cpu_qsa_page_score_and_select
assert "torch" not in sys.modules
rng = np.random.default_rng(7)
with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=48.0) as rt:
    assert rt.is_gpu_active
    suite = TaurusCudaKernelSuite(rt)
    try:
        # #5 FP8-UVA GEMM (32 x 1024 x 512)
        x_t = rt.arena.alloc_vram((32, 512), "fp32", init_numpy=rng.standard_normal((32, 512), dtype=np.float32) * 0.2)
        w_u8, s_np = quantize_fp8_e4m3_per_row(rng.standard_normal((1024, 512), dtype=np.float32) * 0.05)
        w_t = rt.arena.alloc_uva((1024, 512), "fp8_e4m3", init_numpy=w_u8)
        s_t = rt.arena.alloc_vram((1024,), "fp32", init_numpy=s_np)
        y_t = rt.arena.alloc_vram((32, 1024), "fp32")
        gemm_us = rt.driver.time_gpu_op_us(lambda: suite.run_fp8_gemm(x_t, w_t, s_t, y_t))

        # #6A 150K QSA Page Score (2,344 pages = 150,016 tokens!)
        qs = rt.arena.alloc_vram((2, 256), "fp32", init_numpy=rng.standard_normal((2, 256), dtype=np.float32) * 0.2)
        klm = rt.arena.alloc_uva((2344, 2, 256), "fp32", init_numpy=rng.standard_normal((2344, 2, 256), dtype=np.float32) * 0.2)
        sc = rt.arena.alloc_vram((2, 2344), "fp32")
        score_150k_us = rt.driver.time_gpu_op_us(lambda: suite.run_qsa_page_score(qs, klm, sc))

        # #6B Sparse GQA-256 FlashAttn over 32 selected pages = 2,048 tokens (Tq=16)
        q_a = rt.arena.alloc_vram((16, 16, 256), "fp32", init_numpy=rng.standard_normal((16, 16, 256), dtype=np.float32) * 0.2)
        kp = rt.arena.alloc_uva((32, 64, 2, 256), "fp32", init_numpy=rng.standard_normal((32, 64, 2, 256), dtype=np.float32) * 0.2)
        vp = rt.arena.alloc_uva((32, 64, 2, 256), "fp32", init_numpy=rng.standard_normal((32, 64, 2, 256), dtype=np.float32) * 0.2)
        sel = rt.arena.alloc_vram((2, 32), "i32", init_numpy=np.tile(np.arange(32, dtype=np.int32), (2, 1)))
        oa = rt.arena.alloc_vram((16, 16, 256), "fp32")
        qsa_2048_us = rt.driver.time_gpu_op_us(lambda: suite.run_qsa_sparse_gqa_flash(q_a, kp, vp, sel, oa))

        # #7 Grouped 2-Bit LUT2-UVA MoE (T=32, top_k=8, E=16, D=256, Hff=512)
        xm = rt.arena.alloc_vram((32, 256), "fp32", init_numpy=rng.standard_normal((32, 256), dtype=np.float32) * 0.2)
        ids = rt.arena.alloc_vram((32, 8), "i32", init_numpy=np.stack([rng.choice(16, 8, replace=False) for _ in range(32)]).astype(np.int32))
        wts = rt.arena.alloc_vram((32, 8), "fp32", init_numpy=np.full((32, 8), 0.125, dtype=np.float32))
        gq, gs = zip(*[pack_lut2_matrix(rng.standard_normal((512, 256), dtype=np.float32)*0.04, group_size=64) for _ in range(16)])
        uq, us = zip(*[pack_lut2_matrix(rng.standard_normal((512, 256), dtype=np.float32)*0.04, group_size=64) for _ in range(16)])
        dq, ds = zip(*[pack_lut2_matrix(rng.standard_normal((256, 512), dtype=np.float32)*0.04, group_size=64) for _ in range(16)])
        gqt = rt.arena.alloc_uva((16, 512, 64), "u8", init_numpy=np.stack(gq))
        gst = rt.arena.alloc_uva((16, 512, 4), "fp32", init_numpy=np.stack(gs))
        uqt = rt.arena.alloc_uva((16, 512, 64), "u8", init_numpy=np.stack(uq))
        ust = rt.arena.alloc_uva((16, 512, 4), "fp32", init_numpy=np.stack(us))
        dqt = rt.arena.alloc_uva((16, 256, 128), "u8", init_numpy=np.stack(dq))
        dst = rt.arena.alloc_uva((16, 256, 8), "fp32", init_numpy=np.stack(ds))
        om = rt.arena.alloc_vram((32, 256), "fp32")
        moe_us = rt.driver.time_gpu_op_us(lambda: suite.run_grouped_moe_lut2_uva(xm, ids, wts, gqt, gst, uqt, ust, dqt, dst, om, group_size=64), warmup=2, iters=10)

        assert "torch" not in sys.modules
        print(json.dumps({
            "torch_loaded": False, "device": rt.driver.device_name, "arch": rt.driver.arch,
            "vram_used_mb": round(rt.arena.vram_used_bytes / 1048576, 2),
            "uva_mb": round(rt.arena.uva_allocated_bytes / 1048576, 2),
            "fp8_gemm_uva_us": round(gemm_us, 2),
            "qsa_score_150k_us": round(score_150k_us, 2),
            "qsa_sparse_2048_us": round(qsa_2048_us, 2),
            "grouped_moe_lut2_uva_us": round(moe_us, 2),
            "zero_spill_all": all(st.zero_spill for st in suite.compile_stats.values()),
        }))
    finally:
        suite.close()
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TAURUS primitives live bench failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["torch_loaded"] is False
    assert data["zero_spill_all"] is True
