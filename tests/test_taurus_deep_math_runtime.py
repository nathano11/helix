"""Tests for TAURUS Primitives #8-#12 & Deep-Math SIGIL Opcodes (`w`, `e`, `d`, `b`, `k`)."""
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
    optimize_sigil_with_egraph,
)
from qwen_learning.taurus_deep_math_runtime import (
    TaurusDeepMathSuite,
    TaurusZeroCopySafetensorsLoader,
    cpu_deltanet_chunk_wy,
    cpu_fwht32,
    cpu_fwht32_e8_codec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = REPO_ROOT / "qwen_learning" / "taurus_deep_math_runtime.py"


def test_sigil_deep_math_opcodes_and_algebraic_egraph_laws() -> None:
    raw = MOD_PATH.read_bytes()
    assert b"\r\n" not in raw
    txt = raw.decode("utf-8")
    assert "import torch" not in txt
    assert "from torch" not in txt
    assert "HELIX_" not in txt

    # Hadamard involution (w>w -> I) + RoPE Lie-group closure (^>^ -> ^) + w>e fusion!
    rec = optimize_sigil_with_egraph(
        "deep_k: x -> @>w>wi>^>^>w>e>d>b", arch=ARCH_DGX_SPARK, enable_pdl=True
    )
    assert rec.optimized_source == "deep_k: x -> @s>^>w>e>d>b>!"
    assert "HADAMARD_INVOLUTION_CANCEL(w>w->I)" in rec.rules_fired
    assert "ROPE_LIE_GROUP_COMPOSE(^>^->^)" in rec.rules_fired
    assert "HADAMARD_E8_LATTICE_REGISTER_FUSION(w>e)" in rec.rules_fired
    assert rec.hbm_roundtrips_saved >= 4

    if discover_ptxas() is not None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            bundle = TaurusDeepMathSuite.compile_all(arch=arch, enforce_zero_spill=True)
            assert len(bundle.cubins) == 3
            for name, st in bundle.stats.items():
                assert st.zero_spill, f"{name}@{arch} spilled registers!"


def test_taurus_primitives_8_through_12_exact_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=48.0) as rt:
        suite = TaurusDeepMathSuite(rt)
        try:
            # 1. Deep Math `w` FWHT-32 involution (H(H(x)) == x) + `w>e` E8 Lattice parity
            x_np = rng.standard_normal((16, 32), dtype=np.float32) * 0.5
            xt = rt.arena.alloc_vram(x_np.shape, "fp32", init_numpy=x_np)
            h1 = rt.arena.alloc_vram(x_np.shape, "fp32")
            h2 = rt.arena.alloc_vram(x_np.shape, "fp32")
            e8_out = rt.arena.alloc_vram(x_np.shape, "fp32")
            suite.run_fwht32_e8(xt, h1, mode=0)
            suite.run_fwht32_e8(h1, h2, mode=0)
            suite.run_fwht32_e8(xt, e8_out, mode=1, scale=0.25)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(h1.to_numpy() - cpu_fwht32(x_np)))) <= 1e-5
            assert float(np.max(np.abs(h2.to_numpy() - x_np))) <= 1e-5  # Exact H*H = I!
            assert float(np.max(np.abs(e8_out.to_numpy() - cpu_fwht32_e8_codec(x_np, mode=1, scale=0.25)))) <= 1e-4

            # 2. Primitive #8: Gated DeltaNet multi-step recurrence (`T=32, Hk=2, Hv=4, Dk=Dv=128`)
            t_len, hk, hv, dk, dv = 32, 2, 4, 128, 128
            q_np = rng.standard_normal((t_len, hk, dk), dtype=np.float32) * 0.1
            k_np = rng.standard_normal((t_len, hk, dk), dtype=np.float32) * 0.1
            v_np = rng.standard_normal((t_len, hv, dv), dtype=np.float32) * 0.1
            g_np = rng.uniform(-0.2, -0.01, size=(t_len, hv)).astype(np.float32)
            b_np = rng.uniform(0.05, 0.3, size=(t_len, hv)).astype(np.float32)
            s_np = rng.standard_normal((hv, dk, dv), dtype=np.float32) * 0.05
            ref_o, ref_s = cpu_deltanet_chunk_wy(q_np, k_np, v_np, g_np, b_np, s_np)

            qt = rt.arena.alloc_vram(q_np.shape, "fp32", init_numpy=q_np)
            kt = rt.arena.alloc_vram(k_np.shape, "fp32", init_numpy=k_np)
            vt = rt.arena.alloc_vram(v_np.shape, "fp32", init_numpy=v_np)
            gt = rt.arena.alloc_vram(g_np.shape, "fp32", init_numpy=g_np)
            bt = rt.arena.alloc_vram(b_np.shape, "fp32", init_numpy=b_np)
            st = rt.arena.alloc_vram(s_np.shape, "fp32", init_numpy=s_np)
            ot = rt.arena.alloc_vram((t_len, hv, dv), "fp32")
            suite.run_deltanet_chunk_wy(qt, kt, vt, gt, bt, st, ot)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            assert float(np.max(np.abs(ot.to_numpy() - ref_o))) <= 2e-4
            assert float(np.max(np.abs(st.to_numpy() - ref_s))) <= 2e-4

            # 3. Primitive #9: Exact Cauchy-Schwarz Spherical-Cap BnB LM-Head Argmax (>90% pruned, 0 argmax error!)
            v_sz, d_m, blk_rows = 4096, 256, 128
            n_blk = v_sz // blk_rows
            w_np = rng.standard_normal((v_sz, d_m), dtype=np.float32) * 0.05
            xv_np = rng.standard_normal((d_m,), dtype=np.float32)
            xv_np /= np.linalg.norm(xv_np)
            # Plant clear winner in block 0 so tight seed tau prunes >90% of remaining blocks mathematically!
            w_np[17] = xv_np * 12.0
            row_norms = np.linalg.norm(w_np, axis=1).astype(np.float32)
            blk_norms = row_norms.reshape(n_blk, blk_rows).max(axis=1).astype(np.float32)
            tau = float(w_np[17] @ xv_np) - 1e-4

            xvt = rt.arena.alloc_vram((d_m,), "fp32", init_numpy=xv_np)
            wt = rt.arena.alloc_uva(w_np.shape, "fp32", init_numpy=w_np)  # 0 B GPU VRAM!
            bnt = rt.arena.alloc_vram((n_blk,), "fp32", init_numpy=blk_norms)
            bv = rt.arena.alloc_vram((n_blk,), "fp32")
            bi = rt.arena.alloc_vram((n_blk,), "i32")
            pc = rt.arena.alloc_vram((1,), "i32")
            got_idx, got_val, pruned = suite.run_bnb_spherical_cap_argmax(
                xvt, wt, bnt, bv, bi, pc, block_rows=blk_rows, x_norm=1.0, tau=tau
            )
            exact_idx = int(np.argmax(w_np @ xv_np))
            assert got_idx == exact_idx == 17
            assert pruned >= int(n_blk * 0.90)  # >= 90% of vocab blocks pruned with 0 reads!

            # 4. Primitive #10 (Async DMA Streamer) + #11 (Zero-Torch `.safetensors` Loader)
            sf_path = tmp_path / "taurus_weights.safetensors"
            TaurusZeroCopySafetensorsLoader.write_safetensors(sf_path, {"proj.w": x_np})
            loaded = TaurusZeroCopySafetensorsLoader.load_into_taurus(sf_path, rt, tier="uva")
            dst_slot = rt.arena.alloc_vram(x_np.shape, "fp32")
            suite.dma.prefetch_uva_to_vram_async(loaded["proj.w"], dst_slot)
            if rt.is_gpu_active:
                rt.driver.synchronize()
            np.testing.assert_allclose(dst_slot.to_numpy(), x_np, atol=0.0)
            assert suite.dma.async_transfers == 1

            # 5. Primitive #12 (Whole-Step Native `CUgraphExec` Capture & Replay)
            g_info = suite.capture_whole_step_graph(lambda: suite.run_fwht32_e8(xt, h1, mode=1, scale=0.25), replays=10)
            assert (g_info["captured"] is True) if rt.is_gpu_active else (g_info["cpu_mirror"] is True)
        finally:
            suite.close()


@pytest.mark.skipif(not is_cuda_visible_enabled(), reason="Requires live CUDA GPU")
def test_taurus_12_of_12_live_zero_torch_subprocess(tmp_path: Path) -> None:
    script = f"""
import json, sys, numpy as np
from qwen_learning.sigil_lang_runtime import SigilRuntime
from qwen_learning.taurus_deep_math_runtime import TaurusDeepMathSuite, TaurusZeroCopySafetensorsLoader
assert "torch" not in sys.modules
rng = np.random.default_rng(9)
with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=48.0) as rt:
    assert rt.is_gpu_active
    suite = TaurusDeepMathSuite(rt)
    try:
        x_np = rng.standard_normal((64, 32), dtype=np.float32) * 0.5
        xt = rt.arena.alloc_vram(x_np.shape, "fp32", init_numpy=x_np)
        eo = rt.arena.alloc_vram(x_np.shape, "fp32")
        fwht_e8_us = rt.driver.time_gpu_op_us(lambda: suite.run_fwht32_e8(xt, eo, mode=1, scale=0.25))

        q = rt.arena.alloc_vram((64, 4, 128), "fp32", init_numpy=rng.standard_normal((64, 4, 128), dtype=np.float32)*0.1)
        k = rt.arena.alloc_vram((64, 4, 128), "fp32", init_numpy=rng.standard_normal((64, 4, 128), dtype=np.float32)*0.1)
        v = rt.arena.alloc_vram((64, 8, 128), "fp32", init_numpy=rng.standard_normal((64, 8, 128), dtype=np.float32)*0.1)
        g = rt.arena.alloc_vram((64, 8), "fp32", init_numpy=rng.uniform(-0.1, -0.01, size=(64, 8)).astype(np.float32))
        b = rt.arena.alloc_vram((64, 8), "fp32", init_numpy=rng.uniform(0.05, 0.2, size=(64, 8)).astype(np.float32))
        st = rt.arena.alloc_vram((8, 128, 128), "fp32", init_numpy=np.zeros((8, 128, 128), dtype=np.float32))
        od = rt.arena.alloc_vram((64, 8, 128), "fp32")
        deltanet_c64_us = rt.driver.time_gpu_op_us(lambda: suite.run_deltanet_chunk_wy(q, k, v, g, b, st, od), warmup=2, iters=10)

        w_np = rng.standard_normal((16384, 256), dtype=np.float32) * 0.05
        xv_np = rng.standard_normal((256,), dtype=np.float32); xv_np /= np.linalg.norm(xv_np)
        w_np[42] = xv_np * 12.0
        bn_np = np.linalg.norm(w_np, axis=1).reshape(128, 128).max(axis=1).astype(np.float32)
        tau = float(w_np[42] @ xv_np) - 1e-4
        xvt = rt.arena.alloc_vram((256,), "fp32", init_numpy=xv_np)
        wt = rt.arena.alloc_uva(w_np.shape, "fp32", init_numpy=w_np)
        bnt = rt.arena.alloc_vram((128,), "fp32", init_numpy=bn_np)
        bv = rt.arena.alloc_vram((128,), "fp32"); bi = rt.arena.alloc_vram((128,), "i32"); pc = rt.arena.alloc_vram((1,), "i32")
        got_idx, _, pruned = suite.run_bnb_spherical_cap_argmax(xvt, wt, bnt, bv, bi, pc, block_rows=128, x_norm=1.0, tau=tau)
        assert got_idx == 42 and pruned >= 120
        bnb_us = rt.driver.time_gpu_op_us(lambda: suite.rt.driver.launch(suite._modules["taurus_bnb_spherical_cap_argmax"][1], (128,1,1), (256,1,1), [
            __import__("ctypes").c_uint64(xvt.device_ptr), __import__("ctypes").c_uint64(wt.device_ptr),
            __import__("ctypes").c_uint64(bnt.device_ptr), __import__("ctypes").c_uint64(bv.device_ptr),
            __import__("ctypes").c_uint64(bi.device_ptr), __import__("ctypes").c_uint64(pc.device_ptr),
            __import__("ctypes").c_uint32(16384), __import__("ctypes").c_uint32(256), __import__("ctypes").c_uint32(128),
            __import__("ctypes").c_float(1.0), __import__("ctypes").c_float(tau)
        ], use_pdl=False))

        ginfo = suite.capture_whole_step_graph(lambda: (suite.run_fwht32_e8(xt, eo, mode=1, scale=0.25), suite.run_deltanet_chunk_wy(q, k, v, g, b, st, od)), replays=15)
        assert ginfo["captured"] is True
        assert "torch" not in sys.modules
        print(json.dumps({{
            "torch_loaded": False, "device": rt.driver.device_name, "arch": rt.driver.arch,
            "fwht32_e8_us": round(fwht_e8_us, 2),
            "deltanet_chunk64_us": round(deltanet_c64_us, 2),
            "bnb_16k_pruned_pct": round(100.0 * pruned / 128.0, 2),
            "bnb_16k_us": round(bnb_us, 2),
            "whole_graph_replay_us": round(ginfo["avg_replay_us"], 2),
            "zero_spill_all": all(s.zero_spill for s in suite.compile_stats.values()),
        }}))
    finally:
        suite.close()
"""
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TAURUS 12/12 live bench failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["torch_loaded"] is False
    assert data["zero_spill_all"] is True
