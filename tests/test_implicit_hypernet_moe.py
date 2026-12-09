"""CPU-only tests & falsifiable Wave-6 Wall #2 gates for `implicit_hypernet_moe`.

Verifies strictly on CPU (RTX 5090 & Spark GPU 100% untouched):
  1. All-bytes-inclusive bit-rate strictly `<= 0.120 b/w` (`>= 133x` vs BF16) with exact `32 B/expert`
     DNA seeds (`z_e`) and `<= 2%` ultra-sparse `tANS`-coded anomaly blocks (counting EVERY byte!).
  2. Fidelity `out_cosine >= 0.94`, strictly beating matched-byte-budget Linear PCA on both output
     cosine & SNR (dB), with on-the-fly procedural `ImplicitHypernetMoELayer.forward()` matching
     explicit materialized `dequantize_all(pkg)` to `max_rel_err <= 1e-4` (including odd widths).
  3. Mandatory Anti-Goodharting i.i.d. Noise Negative Control: honestly hits capacity wall
     (`out_cosine < 0.50`) and raises `IncompressibleMoEError` fail-closed instead of cheating!
  4. Static AST audit of `@triton.jit _triton_procedural_gabor_moe_gemv_impl` & `--verify-cpu` CLI.
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.implicit_hypernet_moe import (
    ImplicitHypernetMoECompressor,
    ImplicitHypernetMoELayer,
    IncompressibleMoEError,
    benchmark_implicit_hypernet_vs_pca_and_noise_control,
    main as hypernet_cli_main,
    make_synthetic_procedural_moe_bank,
)


def test_implicit_hypernet_sub_0p12_bw_beats_pca_and_procedural_parity() -> None:
    # 1. Full 384-expert Kimi-K2-scale procedural MoE benchmark vs matched-budget Linear PCA
    rep = benchmark_implicit_hypernet_vs_pca_and_noise_control(
        num_experts=384, out_features=64, in_features=128, seed=2026
    )
    hyp = rep["procedural_hypernet"]
    pca = rep["matched_budget_pca_baseline"]

    # Strict all-bytes byte-accounting check (zero hidden buffers!)
    assert (
        hyp["shared_mean_bytes"]
        + hyp["expert_dna_bytes"]
        + hyp["hypernet_and_basis_bytes"]
        + hyp["anomaly_residual_bytes"]
        == hyp["total_bytes"]
    )
    assert hyp["bytes_per_expert_dna"] == 32.0
    assert hyp["anomaly_nonzero_fraction"] <= 0.02
    assert hyp["sram_generator_bytes"] < 228 * 1024  # fits 100% inside Blackwell 228 KB SMEM!

    # Wall #2 Hard Falsifiable Gates: <= 0.120 b/w (>= 133x vs BF16), cos >= 0.94, beats PCA, <= 1e-4 parity!
    assert hyp["effective_bits_per_weight"] <= 0.120, f"Breached 0.120 b/w ceiling: {hyp}"
    assert hyp["compression_vs_bf16_x"] >= 133.0, f"Breached 133x vs BF16 floor: {hyp}"
    assert hyp["quality_gate_passed"] is True
    assert hyp["out_cosine"] >= 0.94, f"Breached 0.94 cosine gate: {hyp}"
    assert hyp["procedural_vs_dense_max_rel_err"] <= 1e-4
    assert rep["cosine_lift_vs_pca"] > 0.0, f"Expected hypernet to beat matched-budget PCA: {hyp} vs {pca}"
    assert rep["snr_lift_vs_pca_db"] > 0.5, f"Expected positive SNR lift vs PCA: {hyp} vs {pca}"

    # 2. 256-expert + non-multiple-of-16 width (`in_features=124`) procedural parity & zero NaN check
    w256, x256 = make_synthetic_procedural_moe_bank(
        num_experts=256, out_features=48, in_features=128, seed=2027
    )
    w_odd = w256[:, :, :124].contiguous()
    x_odd = x256[:, :124].contiguous()
    pkg_odd, rep_odd = ImplicitHypernetMoECompressor.compress(
        w_odd,
        activations=x_odd,
        dna_dim=16,
        eigen_rank=10,
        core_hidden_dim=20,
        gabor_atoms=4,
        gabor_hidden_dim=12,
        max_anomaly_fraction=0.015,
        anomaly_block_dim=16,
        anomaly_dict_size=32,
        core_train_steps=120,
        gabor_train_steps=40,
        min_output_cosine=0.90,
        fail_closed=True,
        seed=2027,
    )
    assert rep_odd["effective_bits_per_weight"] <= 0.16
    w_mat = ImplicitHypernetMoECompressor.dequantize_all(pkg_odd)
    assert w_mat.shape == (256, 48, 124) and torch.isfinite(w_mat).all()
    layer = ImplicitHypernetMoELayer(pkg_odd)
    idx = torch.randint(0, 256, (8, 4), dtype=torch.long)
    wts = F.softmax(torch.randn(8, 4), dim=-1)
    with torch.no_grad():
        y_p = layer(x_odd[:8], idx, wts)
        y_d = torch.zeros_like(y_p)
        for b in range(8):
            for s in range(4):
                y_d[b] += wts[b, s] * F.linear(x_odd[b], w_mat[int(idx[b, s].item())])
    rel_odd = float((y_p - y_d).abs().max().item()) / max(1e-8, float(y_d.abs().max().item()))
    assert rel_odd <= 1e-4

    # 3. Explicitly exercise ACTIVE Procedural 2D Gabor/Fourier branch (`gabor_enabled is True`) + parity!
    torch.manual_seed(563)
    w_gab, x_gab = make_synthetic_procedural_moe_bank(
        num_experts=128,
        out_features=48,
        in_features=64,
        num_tokens=96,
        latent_manifold_dim=4,
        eigen_rank=4,
        gabor_atoms=6,
        anomaly_fraction=0.01,
        seed=563,
    )
    # Amplify spatial phase-shifted Gabor wavelets beyond rank-4 eigen subspace so Gabor branch activates!
    u_ax = torch.linspace(-1.0, 1.0, 48).view(1, 1, 48)
    v_ax = torch.linspace(-1.0, 1.0, 64).view(1, 1, 64)
    ph_e = torch.linspace(-1.5, 1.5, 128).view(128, 1, 1)
    gabor_boost = 0.09 * torch.cos(7.5 * u_ax + ph_e).transpose(1, 2) @ torch.cos(9.5 * v_ax + 0.6 * ph_e)
    w_gab = (w_gab + gabor_boost).contiguous()
    pkg_g, rep_g = ImplicitHypernetMoECompressor.compress(
        w_gab,
        activations=x_gab,
        dna_dim=16,
        eigen_rank=4,
        core_hidden_dim=16,
        gabor_atoms=6,
        gabor_hidden_dim=16,
        max_anomaly_fraction=0.015,
        core_train_steps=80,
        gabor_train_steps=70,
        min_output_cosine=0.90,
        fail_closed=True,
        seed=563,
    )
    assert pkg_g.gabor_enabled is True and rep_g["gabor_atoms"] == 6
    w_gm = ImplicitHypernetMoECompressor.dequantize_all(pkg_g)
    layer_g = ImplicitHypernetMoELayer(pkg_g)
    idx_g = torch.randint(0, 128, (6, 4), dtype=torch.long)
    wts_g = F.softmax(torch.randn(6, 4), dim=-1)
    with torch.no_grad():
        yp_g = layer_g(x_gab[:6], idx_g, wts_g)
        yd_g = torch.zeros_like(yp_g)
        for b in range(6):
            for s in range(4):
                yd_g[b] += wts_g[b, s] * F.linear(x_gab[b], w_gm[int(idx_g[b, s].item())])
    rel_g = float((yp_g - yd_g).abs().max().item()) / max(1e-8, float(yd_g.abs().max().item()))
    assert rel_g <= 1e-4


def test_iid_noise_negative_control_refuses_hallucination_and_triton_ast_audit() -> None:
    # 1. Mandatory Anti-Goodharting Negative Control: incompressible i.i.d. Gaussian noise experts!
    torch.manual_seed(562)
    w_noise = torch.randn(128, 64, 128) * 0.1
    x_noise = torch.randn(64, 128)

    with pytest.raises(IncompressibleMoEError, match="Incompressible MoE bank"):
        ImplicitHypernetMoECompressor.compress(
            w_noise,
            activations=x_noise,
            dna_dim=16,
            eigen_rank=12,
            core_hidden_dim=24,
            gabor_atoms=4,
            gabor_hidden_dim=12,
            max_anomaly_fraction=0.015,
            min_output_cosine=0.94,
            fail_closed=True,
            seed=2026,
        )

    _, rep_n = ImplicitHypernetMoECompressor.compress(
        w_noise,
        activations=x_noise,
        dna_dim=16,
        eigen_rank=12,
        core_hidden_dim=24,
        gabor_atoms=4,
        gabor_hidden_dim=12,
        max_anomaly_fraction=0.015,
        min_output_cosine=0.94,
        fail_closed=False,
        seed=2026,
    )
    assert rep_n["quality_gate_passed"] is False
    assert rep_n["out_cosine"] < 0.50
    assert rep_n["refusal_reason"] is not None and "Incompressible" in rep_n["refusal_reason"]

    # 2. Static AST audit verifying `@triton.jit _triton_procedural_gabor_moe_gemv_impl` parses cleanly
    src = (Path(__file__).resolve().parents[1] / "qwen_learning" / "implicit_hypernet_moe.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    jit_fns = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
    ]
    assert jit_fns == ["_triton_procedural_gabor_moe_gemv_impl"]

    # 3. CLI --verify-cpu JSON contract
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = hypernet_cli_main(["--verify-cpu", "--num-experts", "384", "--seed", "2026"])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert parsed["procedural_hypernet"]["effective_bits_per_weight"] <= 0.120
    assert parsed["procedural_hypernet"]["out_cosine"] >= 0.94
    assert parsed["iid_noise_negative_control"]["quality_gate_passed"] is False
