"""Wave 10A tests: Multi-Resolution Haar Wavelet Dynamic Activation Sparsity (`WaveletSparseLinear`)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import re

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.wavelet_haar_activation_codec import (
    VERSION,
    WaveletSparseLinear,
    benchmark_wavelet_sparse_linear,
    fast_haar_1d_fwd,
    fast_haar_1d_inv,
    fast_haar_1d_lifting_fwd,
    fast_haar_1d_lifting_inv,
    fit_channel_correlation_perm,
    haar_dynamic_energy_threshold,
    make_correlated_llm_activations,
    make_white_noise_control_activations,
    resolve_haar_levels,
    triton_fused_haar_threshold,
)


def test_1_exact_haar_lifting_orthonormality_parseval_and_fused_threshold() -> None:
    """O(D) multiply-free lifting Haar matches direct orthonormal Haar to machine epsilon & preserves inner products."""
    g = torch.Generator(device="cpu").manual_seed(1001)

    # (A) FP64 exact lifting vs direct orthonormal parity, round-trip inverse, and Parseval energy conservation
    for d in (16, 64, 256, 1024):
        x64 = torch.randn((4, d), generator=g, dtype=torch.float64)
        c_lift_orth = fast_haar_1d_fwd(x64, use_lifting=True)
        c_dir_orth = fast_haar_1d_fwd(x64, use_lifting=False)
        assert float((c_lift_orth - c_dir_orth).abs().max().item()) < 1e-12

        x_rec_lift = fast_haar_1d_inv(c_lift_orth, use_lifting=True)
        x_rec_dir = fast_haar_1d_inv(c_dir_orth, use_lifting=False)
        assert float((x_rec_lift - x64).abs().max().item()) < 1e-12
        assert float((x_rec_dir - x64).abs().max().item()) < 1e-12

        # Pure multiply-free unnormalized lifting exact round-trip
        c_raw, lvl = fast_haar_1d_lifting_fwd(x64)
        x_raw_rec = fast_haar_1d_lifting_inv(c_raw, levels=lvl, orig_dim=d)
        assert float((x_raw_rec - x64).abs().max().item()) < 1e-12

        # Exact Parseval energy conservation: ||H(x)||_2 == ||x||_2
        assert float((c_lift_orth.norm(dim=-1) - x64.norm(dim=-1)).abs().max().item()) < 1e-12

    # (B) Non-power-of-2 shapes (D=130, 300) + 1D/3D tensors + exact orthogonal linear invariance
    for d_odd in (130, 300):
        lvl, d_pad = resolve_haar_levels(d_odd)
        assert d_pad >= d_odd and (d_pad % (1 << lvl)) == 0
        x3d = torch.randn((2, 3, d_odd), generator=g, dtype=torch.float32)
        c3d = fast_haar_1d_fwd(x3d, levels=lvl)
        assert c3d.shape == (2, 3, d_pad)
        rec3d = fast_haar_1d_inv(c3d, levels=lvl, orig_dim=d_odd)
        assert float((rec3d - x3d).abs().max().item()) < 1e-5

        w = torch.randn((48, d_odd), generator=g, dtype=torch.float32) * 0.1
        b = torch.randn((48,), generator=g, dtype=torch.float32) * 0.05
        layer = WaveletSparseLinear(w, b, levels=lvl)
        y_exact = layer(x3d, disable_pruning=True)
        y_ref = F.linear(x3d, w, b)
        assert float((y_exact - y_ref).abs().max().item()) < 1e-4

    # (C) Fused Haar-threshold reference exact parity across levels 1..4 and per-row vector thresholds
    x_blk = torch.randn((5, 64), generator=g, dtype=torch.float32)
    tau_vec = torch.tensor([0.1, 0.3, 0.5, 0.8, 1.2], dtype=torch.float32)
    for lvl in (1, 2, 3, 4):
        c_fused, mask_u8, backend = triton_fused_haar_threshold(x_blk, tau_vec, levels=lvl, block_d=64)
        assert backend == "cpu_fused_haar_threshold_ref"
        c_ref = fast_haar_1d_fwd(x_blk, levels=lvl)
        keep_ref = c_ref.abs() >= tau_vec.unsqueeze(-1)
        assert torch.equal(mask_u8.bool(), keep_ref)
        assert float((c_fused - torch.where(keep_ref, c_ref, torch.zeros_like(c_ref))).abs().max().item()) < 1e-6


def test_2_correlated_llm_energy_compaction_and_wavelet_sparse_linear_speedup() -> None:
    """Correlated LLM activations compact >95% energy into <25% Haar coeffs -> >=2.5x MAC/HBM cut at >=0.990 cosine."""
    g = torch.Generator(device="cpu").manual_seed(1002)
    out_f, in_f = 256, 1024
    lin = nn.Linear(in_f, out_f)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((out_f, in_f), generator=g) * (1.0 / math.sqrt(float(in_f))))
        lin.bias.copy_(torch.randn((out_f,), generator=g) * 0.02)

    layer = WaveletSparseLinear.from_linear(lin, target_energy_retention=0.985, min_sparsity_gate=0.50)

    # (A) Clean correlated LLM activations across 1D, B=1 decode, 2D batch, and 3D prefill
    x_clean = make_correlated_llm_activations(batch_size=16, dim=in_f, residual_noise_std=0.04, seed=1002)
    for label, x_in in (
        ("1d", x_clean[0]),
        ("b1_decode", x_clean[:1]),
        ("2d_batch", x_clean),
        ("3d_prefill", x_clean.reshape(2, 8, in_f)),
    ):
        y_ref = lin(x_in)
        y_sp, tel = layer(x_in, return_telemetry=True)
        assert y_sp.shape == y_ref.shape, label
        cos = float(F.cosine_similarity(y_ref.flatten(), y_sp.flatten(), dim=0).item())
        assert tel["pruning_enabled"] is True, label
        assert tel["top25_energy_fraction"] > 0.95, f"{label}: top25={tel['top25_energy_fraction']}"
        assert tel["effective_sparsity"] >= 0.70, f"{label}: sparsity={tel['effective_sparsity']}"
        assert tel["mac_reduction_x"] >= 2.5, f"{label}: mac_x={tel['mac_reduction_x']}"
        assert tel["hbm_weight_read_reduction_x"] >= 2.5, f"{label}: hbm_x={tel['hbm_weight_read_reduction_x']}"
        assert cos >= 0.990, f"{label}: cosine={cos:.5f} < 0.990"

    # (B) Moderately noisy correlated activations (realistic deeper transformer layers, noise_std=0.14)
    x_mod = make_correlated_llm_activations(batch_size=8, dim=in_f, residual_noise_std=0.14, seed=1003)
    y_mod_ref = lin(x_mod)
    y_mod_sp, tel_mod = layer(x_mod, return_telemetry=True)
    cos_mod = float(F.cosine_similarity(y_mod_ref.flatten(), y_mod_sp.flatten(), dim=0).item())
    assert tel_mod["pruning_enabled"] is True
    assert tel_mod["top25_energy_fraction"] > 0.95
    assert tel_mod["effective_sparsity"] >= 0.65
    assert tel_mod["mac_reduction_x"] >= 2.5
    assert cos_mod >= 0.990

    # (C) Arbitrarily shuffled correlated channels recovered via offline `fit_channel_correlation_perm`!
    x_corr_256 = make_correlated_llm_activations(batch_size=64, dim=256, residual_noise_std=0.04, seed=1004)
    rand_perm = torch.randperm(256, generator=g)
    x_shuf = x_corr_256[:, rand_perm]
    lin_256 = nn.Linear(256, 128)
    with torch.no_grad():
        lin_256.weight.copy_(torch.randn((128, 256), generator=g) * 0.06)
        lin_256.bias.zero_()
    layer_ser = WaveletSparseLinear.from_linear(lin_256, calib_activations=x_shuf[:32])
    y_ser_ref = lin_256(x_shuf[32:])
    y_ser_sp, tel_ser = layer_ser(x_shuf[32:], return_telemetry=True)
    cos_ser = float(F.cosine_similarity(y_ser_ref.flatten(), y_ser_sp.flatten(), dim=0).item())
    assert tel_ser["pruning_enabled"] is True
    assert tel_ser["top25_energy_fraction"] > 0.95
    assert tel_ser["mac_reduction_x"] >= 2.5
    assert cos_ser >= 0.990

    # (D) Heterogeneous localized-spike batch exercising `sparse_haar_per_token_gather` path
    # Each token has a distinct localized step (disjoint active fine bands -> union is dense, per-token is >85% sparse!)
    x_het = torch.zeros((32, 256), dtype=torch.float32)
    for bi in range(32):
        start = bi * 8
        x_het[bi, start : start + 8] = 3.0
    layer_het = WaveletSparseLinear(lin_256.weight, lin_256.bias, min_sparsity_gate=0.50)
    y_het_ref = lin_256(x_het)
    y_het_sp, tel_het = layer_het(x_het, return_telemetry=True)
    cos_het = float(F.cosine_similarity(y_het_ref.flatten(), y_het_sp.flatten(), dim=0).item())
    assert tel_het["pruning_enabled"] is True
    assert tel_het["exec_mode"] in ("sparse_haar_per_token_gather", "sparse_haar_batch_union_gemm")
    assert tel_het["mac_reduction_x"] >= 2.5
    assert cos_het >= 0.990


def test_3_mandatory_white_noise_negative_control_and_benchmark() -> None:
    """Pure i.i.d. white noise MUST trip the sparsity safety gate, disabling unsafe pruning to preserve cosine >=0.990."""
    rep = benchmark_wavelet_sparse_linear(out_features=256, in_features=1024, batch_size=16, seed=1010)
    assert rep["version"] == VERSION

    # Correlated LLM arm succeeds with huge speedup & >= 0.990 cosine
    corr = rep["correlated_llm_activations"]
    assert corr["pruning_enabled"] is True
    assert corr["fallback_reason"] is None
    assert corr["top25_energy_fraction"] > 0.95
    assert corr["effective_sparsity"] >= 0.65
    assert corr["mac_reduction_x"] >= 2.5
    assert corr["hbm_weight_read_reduction_x"] >= 2.5
    assert corr["output_cosine_vs_dense"] >= 0.990

    # White-noise negative control MUST honestly disable pruning and maintain exact ~1.000 cosine!
    wn = rep["white_noise_negative_control"]
    assert wn["pruning_enabled"] is False
    assert wn["fallback_reason"] == "sparsity_below_gate_white_noise_guard"
    assert wn["exec_mode"] == "dense_haar_safety_fallback"
    assert wn["top25_energy_fraction"] < 0.80
    assert wn["measured_sparsity"] < 0.50
    assert wn["effective_sparsity"] == 0.0
    assert wn["mac_reduction_x"] == 1.0
    assert wn["hbm_weight_read_reduction_x"] == 1.0
    assert wn["output_cosine_vs_dense"] >= 0.9999

    # Also test B=1 white noise & all-zero input (zero NaN/Inf!)
    g = torch.Generator(device="cpu").manual_seed(1011)
    w = torch.randn((64, 512), generator=g) * 0.05
    b = torch.randn((64,), generator=g) * 0.01
    layer = WaveletSparseLinear(w, b)
    x_wn1 = make_white_noise_control_activations(batch_size=1, dim=512, seed=1012)
    y_wn1, tel_wn1 = layer(x_wn1, return_telemetry=True)
    assert tel_wn1["pruning_enabled"] is False
    assert float((y_wn1 - F.linear(x_wn1, w, b)).abs().max().item()) < 1e-4

    y_zero, tel_zero = layer(torch.zeros((2, 512)), return_telemetry=True)
    assert bool(torch.isfinite(y_zero).all().item())
    assert float((y_zero - b.unsqueeze(0)).abs().max().item()) < 1e-6
    assert tel_zero["retained_energy_ratio"] == 1.0


def test_4_triton_ast_int64_safety_error_guards_and_strict_lf() -> None:
    """Verify @triton.jit int64 safety, input validation guards, zero HELIX_* tokens, and strict LF."""
    # (A) Error guards
    with pytest.raises(ValueError, match=">= 2"):
        resolve_haar_levels(1)
    with pytest.raises(ValueError, match="levels"):
        resolve_haar_levels(16, levels=0)
    with pytest.raises(ValueError, match="2D"):
        WaveletSparseLinear(torch.randn(16))
    bad_w = torch.zeros((4, 16))
    bad_w[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        WaveletSparseLinear(bad_w)
    layer = WaveletSparseLinear(torch.randn(8, 32))
    with pytest.raises(ValueError, match="trailing dim"):
        layer(torch.randn(2, 16))
    bad_x = torch.zeros((2, 32))
    bad_x[0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        layer(bad_x)
    with pytest.raises(ValueError, match="target_energy_retention"):
        haar_dynamic_energy_threshold(torch.randn(2, 32), target_energy_retention=0.2)
    with pytest.raises(ValueError, match="min_sparsity_gate"):
        haar_dynamic_energy_threshold(torch.randn(2, 32), min_sparsity_gate=1.0)
    with pytest.raises(ValueError, match="power of 2"):
        triton_fused_haar_threshold(torch.randn(2, 32), 0.1, levels=3, block_d=24)
    with pytest.raises(ValueError, match="2D"):
        fit_channel_correlation_perm(torch.randn(32))

    # (B) Static AST verification of @triton.jit kernel & int64 pointer arithmetic + zero HELIX_* tokens
    repo = Path(__file__).resolve().parents[1]
    mod_path = repo / "qwen_learning" / "wavelet_haar_activation_codec.py"
    test_path = Path(__file__).resolve()

    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    triton_kernels: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    triton_kernels[node.name] = node
    assert "_triton_fused_haar_threshold_impl" in triton_kernels
    ksrc = ast.get_source_segment(src, triton_kernels["_triton_fused_haar_threshold_impl"]) or ""
    assert "tl.int64" in ksrc, "Triton Haar kernel must enforce tl.int64 pointer arithmetic"

    assert re.findall(r"HELIX_[A-Z0-9_]+", src) == []

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CR bytes (must be strict LF)"
        assert raw.endswith(b"\n"), f"{p.name} must end with trailing LF"
