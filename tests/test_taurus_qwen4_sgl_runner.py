"""Tests for Adaptive `(K-1)+1` SIGIL Outlier Shortcut (`K in [5..33]`) and
Zero-Torch `TAURUSGraph` Qwen4 Multi-Layer Hybrid Engine (`qwen.sgl`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from qwen_learning.sigil_12plus1_shortcut import (
    ADAPTIVE_FRAME_CANDIDATES,
    FRAME_SIZE,
    LOG_MASS_12,
    MAX_FRAME_SIZE,
    MIN_FRAME_SIZE,
    TaurusSigil12Plus1Engine,
    TaurusSigilKOutlierEngine,
    emit_ptx_sigil_12plus1_fold_f32,
    emit_ptx_sigil_12plus1_kv_fold_f32,
    emit_ptx_sigil_k_outlier_fold_f32,
    emit_ptx_sigil_k_outlier_kv_fold_f32,
    log_mass_for_frame,
    select_adaptive_frame_size,
    sigil_12plus1_fold_cpu,
    sigil_12plus1_kv_fold_cpu,
    sigil_k_outlier_fold_cpu,
    sigil_k_outlier_kv_fold_cpu,
)
from qwen_learning.sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    assemble_ptx_to_cubin,
    discover_ptxas,
    is_cuda_visible_enabled,
    optimize_sigil_with_egraph,
    parse_sigil,
    seal_sigil_bytecode,
    unseal_sigil_bytecode,
    verify_ptx_warp_safety,
)
from qwen_learning.taurus_qwen4_sgl_runner import (
    QWEN4_SGL_SOURCE,
    Qwen4SGLConfig,
    TaurusQwen4GraphRunner,
    cpu_qwen4_boltzmann_attn,
    emit_ptx_qwen4_boltzmann_attn_f32,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHORTCUT_PATH = REPO_ROOT / "qwen_learning" / "sigil_12plus1_shortcut.py"
RUNNER_PATH = REPO_ROOT / "qwen_learning" / "taurus_qwen4_sgl_runner.py"
TEST_PATH = Path(__file__).resolve()


def _f32_hex(val: float) -> str:
    return f"0f{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08X}"


# ---------------------------------------------------------------------------
# 1. Hygiene: Strict LF (`CR=0`), Zero Torch, Zero Top-Level NumPy, Zero HELIX_*
# ---------------------------------------------------------------------------

def test_hygiene_lf_zero_torch_zero_top_level_numpy_and_env() -> None:
    import ast

    for path in (SHORTCUT_PATH, RUNNER_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{path.name} must use strict LF (CR=0)"

    for path in (SHORTCUT_PATH, RUNNER_PATH):
        txt = path.read_text(encoding="utf-8")
        assert "import torch" not in txt
        assert "from torch" not in txt
        assert "HELIX_" not in txt
        # AST check: strictly zero top-level `torch` or `numpy` imports!
        tree = ast.parse(txt, filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in {"torch", "numpy"}, (
                        f"Top-level import {alias.name} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in {"torch", "numpy"}, (
                    f"Top-level from-import {node.module} in {path.name}"
                )

    # Verify fresh subprocess import never loads PyTorch!
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import qwen_learning.sigil_12plus1_shortcut, qwen_learning.taurus_qwen4_sgl_runner; "
                "assert 'torch' not in sys.modules, 'torch was imported!'; "
                "print('OK')"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Clean zero-torch import failed:\n{proc.stderr}"
    assert proc.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# 2. Adaptive `(K-1)+1` Outlier Shortcut (`K in [5..33]`)
# ---------------------------------------------------------------------------

def test_adaptive_k_outlier_ptx_warp_safety_and_zero_spill_all_frames() -> None:
    assert MIN_FRAME_SIZE == 5
    assert MAX_FRAME_SIZE == 33
    assert FRAME_SIZE == 13
    assert TaurusSigilKOutlierEngine is TaurusSigil12Plus1Engine

    with pytest.raises(ValueError):
        emit_ptx_sigil_k_outlier_fold_f32(ARCH_RTX5090, frame_size=4)
    with pytest.raises(ValueError):
        emit_ptx_sigil_k_outlier_fold_f32(ARCH_RTX5090, frame_size=34)

    has_ptxas = discover_ptxas() is not None
    test_frames = (5, 9, 13, 17, 25, 33)

    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        for k in test_frames:
            ptx_f = emit_ptx_sigil_k_outlier_fold_f32(arch, frame_size=k)
            ptx_kv = emit_ptx_sigil_k_outlier_kv_fold_f32(arch, frame_size=k)
            verify_ptx_warp_safety(ptx_f, kernel_name=f"k{k}_fold_{arch}")
            verify_ptx_warp_safety(ptx_kv, kernel_name=f"k{k}_kv_{arch}")

            expected_log_hex = _f32_hex(math.log(float(k - 1)))
            assert expected_log_hex in ptx_f
            assert expected_log_hex in ptx_kv
            assert "griddepcontrol.wait;" in ptx_f
            assert "griddepcontrol.launch_dependents;" in ptx_f
            assert "griddepcontrol.wait;" in ptx_kv
            assert "griddepcontrol.launch_dependents;" in ptx_kv

            if has_ptxas:
                _, st_f = assemble_ptx_to_cubin(
                    ptx_f,
                    kernel_name=f"taurus_sigil_k{k}_outlier_fold_f32",
                    arch=arch,
                    source_bytes=28,
                    enforce_zero_spill=True,
                )
                _, st_kv = assemble_ptx_to_cubin(
                    ptx_kv,
                    kernel_name=f"taurus_sigil_k{k}_outlier_kv_fold_f32",
                    arch=arch,
                    source_bytes=32,
                    enforce_zero_spill=True,
                )
                assert st_f.zero_spill, f"K={k} fold spilled on {arch}!"
                assert st_kv.zero_spill, f"K={k} KV fold spilled on {arch}!"

        # Also verify Boltzmann GQA attention kernel is warp-safe & 0 B spill on both arches!
        ptx_attn = emit_ptx_qwen4_boltzmann_attn_f32(arch)
        verify_ptx_warp_safety(ptx_attn, kernel_name=f"boltzmann_attn_{arch}")
        if has_ptxas:
            _, st_a = assemble_ptx_to_cubin(
                ptx_attn,
                kernel_name="taurus_qwen4_boltzmann_attn_f32",
                arch=arch,
                source_bytes=32,
                enforce_zero_spill=True,
            )
            assert st_a.zero_spill, f"boltzmann_attn spilled on {arch}!"

    # Backwards-compatible `12+1` emitters keep exact legacy entry names
    assert ".entry taurus_sigil_12plus1_fold_f32(" in emit_ptx_sigil_12plus1_fold_f32(ARCH_DGX_SPARK)
    assert ".entry taurus_sigil_12plus1_kv_fold_f32(" in emit_ptx_sigil_12plus1_kv_fold_f32(ARCH_DGX_SPARK)


def test_adaptive_frame_selector_entropy_and_boltzmann_mass_conservation() -> None:
    rng = np.random.default_rng(2026)
    dim = 64

    # 1. High-entropy dense i.i.d. random tokens -> tight frame K in [5..9]
    x_dense = rng.standard_normal((160, dim)).astype(np.float32)
    k_dense, m_dense = select_adaptive_frame_size(x_dense, return_metrics=True)
    assert 5 <= k_dense <= 9, f"Expected tight frame for dense data, got K={k_dense} ({m_dense})"

    # 2. Smooth redundant tokens WITH sharp planted outliers -> wide frame K in [17..33] (up to 16.5x!)
    base = rng.standard_normal((1, dim)).astype(np.float32) * 2.0
    x_smooth = base + rng.standard_normal((165, dim)).astype(np.float32) * 0.01
    for oj in (7, 41, 79, 113, 149):
        x_smooth[oj] = base[0] + rng.standard_normal((dim,)).astype(np.float32) * 8.0
    k_smooth, m_smooth = select_adaptive_frame_size(x_smooth, return_metrics=True)
    assert k_smooth >= 25, f"Expected wide frame for smooth+outlier data, got K={k_smooth} ({m_smooth})"
    assert k_smooth > k_dense
    assert m_smooth["score"] < m_dense["score"]

    # Smooth 32+1 achieves 16.5x 1-level compression!
    res_smooth = sigil_k_outlier_fold_cpu(x_smooth, frame_size=33)
    assert res_smooth["compression_ratio"] == 16.5
    assert res_smooth["vectors"].shape == (10, dim)
    assert abs(res_smooth["log_mass"] - math.log(32.0)) < 1e-6

    # 3. Verify exact outlier preservation & Boltzmann ln(K-1) attention conservation across all candidates
    for k_sz in ADAPTIVE_FRAME_CANDIDATES:
        n_frames = 4
        k_arr = np.empty((n_frames * k_sz, dim), dtype=np.float32)
        v_arr = np.empty((n_frames * k_sz, dim), dtype=np.float32)
        expected_o = []
        for f in range(n_frames):
            kb = rng.standard_normal((1, dim)).astype(np.float32)
            vb = rng.standard_normal((1, dim)).astype(np.float32)
            k_blk = kb + rng.standard_normal((k_sz, dim)).astype(np.float32) * 0.01
            v_blk = vb + rng.standard_normal((k_sz, dim)).astype(np.float32) * 0.01
            oj = (f * 3 + 1) % k_sz
            k_blk[oj] = kb[0] + 6.0 * rng.standard_normal((dim,)).astype(np.float32)
            v_blk[oj] = 4.0 * rng.standard_normal((dim,)).astype(np.float32)
            k_arr[f * k_sz : (f + 1) * k_sz] = k_blk
            v_arr[f * k_sz : (f + 1) * k_sz] = v_blk
            expected_o.append(oj)

        kv = sigil_k_outlier_kv_fold_cpu(k_arr, v_arr, frame_size=k_sz)
        assert kv["frame_size"] == k_sz
        assert kv["compression_ratio"] == round(float(k_sz) / 2.0, 4)
        assert list(kv["outlier_indices"].tolist()) == expected_o
        assert abs(float(kv["mass_log_bias"][0]) - log_mass_for_frame(k_sz)) < 1e-5
        assert float(kv["mass_log_bias"][1]) == 0.0
        for f, oj in enumerate(expected_o):
            np.testing.assert_array_equal(kv["k"][2 * f + 1], k_arr[f * k_sz + oj])
            np.testing.assert_array_equal(kv["v"][2 * f + 1], v_arr[f * k_sz + oj])

        # Exact Boltzmann attention parity with ln(K-1) vs unbiased
        q = rng.standard_normal((dim,)).astype(np.float32) / math.sqrt(dim)
        exact_o = cpu_qwen4_boltzmann_attn(
            q, k_arr, v_arr, np.zeros((n_frames * k_sz,), dtype=np.float32), h_q=1, h_kv=1, head_dim=dim, scale=1.0
        )
        fold_o = cpu_qwen4_boltzmann_attn(
            q, kv["k"], kv["v"], kv["mass_log_bias"], h_q=1, h_kv=1, head_dim=dim, scale=1.0
        )
        unbiased_o = cpu_qwen4_boltzmann_attn(
            q, kv["k"], kv["v"], np.zeros_like(kv["mass_log_bias"]), h_q=1, h_kv=1, head_dim=dim, scale=1.0
        )
        err_bias = float(np.max(np.abs(exact_o - fold_o)))
        err_nobias = float(np.max(np.abs(exact_o - unbiased_o)))
        assert err_bias < 0.025
        assert err_bias < err_nobias * 0.35

    # 4. Verify 100% backwards compatibility of legacy 12+1 functions
    x_leg = rng.standard_normal((39, dim)).astype(np.float32)
    r_leg = sigil_12plus1_fold_cpu(x_leg)
    r_gen = sigil_k_outlier_fold_cpu(x_leg, frame_size=13)
    np.testing.assert_array_equal(r_leg["vectors"], r_gen["vectors"])
    assert abs(float(r_leg["mass_log_bias"][0]) - LOG_MASS_12) < 1e-6


# ---------------------------------------------------------------------------
# 3. `qwen.sgl` Parsing, E-Graph Optimization & `.sgb` Sealing
# ---------------------------------------------------------------------------

def test_qwen4_sgl_parse_egraph_and_sealed_sgb() -> None:
    prog = parse_sigil(QWEN4_SGL_SOURCE)
    names = [k.name for k in prog.kernels]
    assert "sgl_resid_rmsnorm_pdl" in names
    assert "sgl_uva_fp8_gemv" in names
    assert "sgl_kv_paged_append_rope" in names
    assert "sgl_swiglu_lut2_wire" in names
    assert "sgl_qwen4_deltanet_step" in names
    assert "sgl_qwen4_adaptive_kv_fold" in names
    assert "sgl_qwen4_bnb_lm_head" in names

    opt_spark = optimize_sigil_with_egraph(QWEN4_SGL_SOURCE, arch=ARCH_DGX_SPARK, enable_pdl=True)
    assert "SILICON_CACHE_SPECIALIZE(@->@s)" in opt_spark.rules_fired
    assert "APPEND_BLACKWELL_PDL(!)" in opt_spark.rules_fired
    assert "RESID_RMSNORM_REGISTER_FUSION(+>%)" in opt_spark.rules_fired

    has_ptxas = discover_ptxas() is not None
    sgb = seal_sigil_bytecode(
        opt_spark.optimized_source,
        archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
        include_cubins=has_ptxas,
        enforce_zero_spill=True,
    )
    bundle = unseal_sigil_bytecode(sgb)
    assert len(bundle.seal_sha256) == 32
    assert len(bundle.records) == len(prog.kernels)


# ---------------------------------------------------------------------------
# 4. `TaurusQwen4GraphRunner` Multi-Layer Parity + 256+ MiB Tier-2 UVA Proof
# ---------------------------------------------------------------------------

def test_taurus_qwen4_graph_runner_exact_parity_and_256mib_uva_expansion() -> None:
    cfg = Qwen4SGLConfig(
        num_layers=4,
        full_attn_every=4,
        d_model=256,
        d_ff=512,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        deltanet_hk=2,
        deltanet_hv=4,
        deltanet_dk=64,
        deltanet_dv=64,
        rotary_dim=32,
        lut2_group_size=64,
        kv_page_size=64,
        kv_phys_pages_per_layer=4,
        kv_fold_history_tokens=99,
        kv_fold_frame_size=None,  # Adaptive!
        vocab_size=4096,
        bnb_block_rows=128,
        max_logical_tokens=150_000,
    )
    rng = np.random.default_rng(77)
    x0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25
    r0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25

    with TaurusQwen4GraphRunner(cfg, physical_pool_mb=12.0, force_cpu=not is_cuda_visible_enabled()) as runner:
        init_info = runner.build_synthetic_virtual_model(
            seed=42, target_uva_mb=260.0, kv_history_smooth=True, keep_ref_weights=True
        )
        assert init_info["deltanet_layers"] == 3
        assert init_info["full_attn_layers"] == 1
        assert init_info["adaptive_kv_frame_sizes"][0] >= 25  # Smooth KV history -> wide adaptive frame!
        assert init_info["physical_vram_used_mb"] <= 16.0
        assert init_info["uva_virtual_mb"] >= 256.0
        assert init_info["virtual_expansion_x"] >= 16.0

        cal = runner.calibrate_bnb_anchor(x0, r0, token_pos=149_999, anchor_token_id=42)
        assert cal["anchor_token_id"] == 42

        cap_info = runner.capture_graph(token_pos=149_999)
        if runner.is_gpu_active:
            assert cap_info["captured"] is True
        else:
            assert cap_info["cpu_mirror"] is True

        vram_fixed = runner.rt.arena.vram_used_bytes
        got = runner.step_graph(x0, r0, reset_deltanet_state=True)
        ref = runner.reference_step(x0, r0, token_pos=149_999)

        err_h = float(np.max(np.abs(got["hidden_out"] - ref["hidden_out"])))
        err_r = float(np.max(np.abs(got["resid_out"] - ref["resid_out"])))
        err_fn = float(np.max(np.abs(got["final_norm"] - ref["final_norm"])))
        err_logit = abs(got["token_logit"] - ref["token_logit"])

        assert err_h <= 1e-4, f"hidden_out parity err={err_h}"
        assert err_r <= 1e-4, f"resid_out parity err={err_r}"
        assert err_fn <= 1e-4, f"final_norm parity err={err_fn}"
        assert got["token_id"] == ref["token_id"] == 42
        assert err_logit <= 1e-4, f"logit parity err={err_logit}"
        assert got["bnb_pruned_pct"] >= 85.0
        assert runner.rt.arena.vram_used_bytes == vram_fixed

        bench = runner.benchmark_graph(warmup=2, iters=5)
        assert bench["physical_vram_used_mb"] <= 16.0
        assert bench["uva_virtual_mb"] >= 256.0
        assert bench["virtual_expansion_x"] >= 16.0
        assert bench["cuda_malloc_managed_calls"] == 0
        assert bench["zero_spill_all"] is True
        assert bench["projected_40_layer_tok_s"] > 0.0


# ---------------------------------------------------------------------------
# 5. Live Zero-Torch Blackwell GPU Verification (`sm_121a` DGX Spark GB10!)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not is_cuda_visible_enabled(), reason="Requires live CUDA GPU (run on DGX Spark GB10)")
def test_taurus_qwen4_graph_runner_live_zero_torch_gpu_subprocess() -> None:
    script = """
import json, math, sys, numpy as np
from qwen_learning.sigil_12plus1_shortcut import (
    TaurusSigil12Plus1Engine,
    select_adaptive_frame_size,
    sigil_k_outlier_fold_cpu,
    sigil_k_outlier_kv_fold_cpu,
)
from qwen_learning.taurus_qwen4_sgl_runner import Qwen4SGLConfig, TaurusQwen4GraphRunner

assert "torch" not in sys.modules

rng = np.random.default_rng(2026)

# A. Verify live GPU parity & 0 B spill across generalized (K-1)+1 frames K in (5, 9, 13, 17, 25, 33)
k_gpu_report = {}
eng = TaurusSigil12Plus1Engine()
try:
    assert eng.gpu_active is True
    for k_sz in (5, 9, 13, 17, 25, 33):
        x = rng.standard_normal((k_sz * 8, 96), dtype=np.float32) * 0.2
        k_in = rng.standard_normal((k_sz * 8, 96), dtype=np.float32) * 0.2
        v_in = rng.standard_normal((k_sz * 8, 96), dtype=np.float32) * 0.2
        for f in range(8):
            oj = (f * 3 + 2) % k_sz
            x[f * k_sz + oj] += 6.0
            k_in[f * k_sz + oj] += 6.0
        g_out, g_rec = eng.fold(x, frame_size=k_sz)
        c_out = sigil_k_outlier_fold_cpu(x, frame_size=k_sz)
        assert float(np.max(np.abs(g_out["vectors"] - c_out["vectors"]))) <= 1e-5
        assert np.array_equal(g_out["outlier_indices"], c_out["outlier_indices"])
        assert g_rec.spill_bytes == 0

        gkv_out, gkv_rec = eng.fold_kv(k_in, v_in, frame_size=k_sz)
        ckv_out = sigil_k_outlier_kv_fold_cpu(k_in, v_in, frame_size=k_sz)
        assert float(np.max(np.abs(gkv_out["k"] - ckv_out["k"]))) <= 1e-5
        assert float(np.max(np.abs(gkv_out["v"] - ckv_out["v"]))) <= 1e-5
        assert np.array_equal(gkv_out["outlier_indices"], ckv_out["outlier_indices"])
        assert gkv_rec.spill_bytes == 0
        k_gpu_report[str(k_sz)] = {
            "ratio": g_rec.compression_ratio,
            "regs_fold": g_rec.registers,
            "regs_kv": gkv_rec.registers,
            "spill_bytes": 0,
        }
finally:
    eng.close()

# B. Full Multi-Layer Qwen4 Hybrid TAURUSGraph with 256+ MiB REAL Tier-2 UVA weights & <= 16 MiB VRAM!
#    vocab_size=131072 x d_model=512 FP32 W_lm ALONE = 256.0 MiB real UVA weights!
cfg = Qwen4SGLConfig(
    num_layers=4,
    full_attn_every=4,
    d_model=512,
    d_ff=1024,
    num_q_heads=4,
    num_kv_heads=2,
    head_dim=128,
    deltanet_hk=2,
    deltanet_hv=4,
    deltanet_dk=128,
    deltanet_dv=128,
    rotary_dim=32,
    lut2_group_size=64,
    kv_page_size=64,
    kv_phys_pages_per_layer=4,
    kv_fold_history_tokens=99,
    kv_fold_frame_size=None,  # Adaptive!
    vocab_size=131072,
    bnb_block_rows=128,
    max_logical_tokens=150_000,
)
x0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25
r0 = rng.standard_normal((cfg.d_model,), dtype=np.float32) * 0.25

with TaurusQwen4GraphRunner(cfg, physical_pool_mb=12.0, max_physical_fraction=0.78) as runner:
    assert runner.is_gpu_active is True
    init_info = runner.build_synthetic_virtual_model(
        seed=42, target_uva_mb=260.0, kv_history_smooth=True, keep_ref_weights=True
    )
    runner.calibrate_bnb_anchor(x0, r0, token_pos=149_999, anchor_token_id=42)
    cap = runner.capture_graph(token_pos=149_999)
    assert cap["captured"] is True

    got = runner.step_graph(x0, r0, reset_deltanet_state=True)
    ref = runner.reference_step(x0, r0, token_pos=149_999)

    err_h = float(np.max(np.abs(got["hidden_out"] - ref["hidden_out"])))
    err_r = float(np.max(np.abs(got["resid_out"] - ref["resid_out"])))
    err_fn = float(np.max(np.abs(got["final_norm"] - ref["final_norm"])))
    err_logit = abs(got["token_logit"] - ref["token_logit"])

    assert err_h <= 1e-4, f"GPU hidden_out err={err_h}"
    assert err_r <= 1e-4, f"GPU resid_out err={err_r}"
    assert err_fn <= 1e-4, f"GPU final_norm err={err_fn}"
    assert got["token_id"] == ref["token_id"] == 42
    assert err_logit <= 1e-4, f"GPU logit err={err_logit}"
    assert got["bnb_pruned_pct"] >= 90.0

    bench = runner.benchmark_graph(warmup=5, iters=30)
    assert bench["torch_loaded"] is False
    assert bench["gpu_active"] is True
    assert bench["graph_captured"] is True
    assert bench["physical_vram_used_mb"] <= 16.0
    assert bench["uva_virtual_mb"] >= 256.0
    assert bench["virtual_expansion_x"] >= 16.0
    assert bench["cuda_malloc_managed_calls"] == 0
    assert bench["zero_spill_all"] is True
    assert "torch" not in sys.modules

    print(json.dumps({
        "k_gpu_report": k_gpu_report,
        "err_h": round(err_h, 7),
        "err_r": round(err_r, 7),
        "err_fn": round(err_fn, 7),
        "err_logit": round(err_logit, 7),
        "token_id": got["token_id"],
        "bnb_pruned_pct": got["bnb_pruned_pct"],
        "bench": bench,
    }))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Live TAURUSGraph Qwen4 subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["bench"]["torch_loaded"] is False
    assert data["bench"]["graph_captured"] is True
    assert data["bench"]["physical_vram_used_mb"] <= 16.0
    assert data["bench"]["uva_virtual_mb"] >= 256.0
    assert data["bench"]["virtual_expansion_x"] >= 16.0
    assert data["bench"]["zero_spill_all"] is True
