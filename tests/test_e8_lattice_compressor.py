"""Tests for Wave-5 Sprint 2 Exact 8-D Gosset `E8` Lattice Vector Quantizer (`e8_lattice_compressor`).

All tests run strictly on CPU (hands off the Windows RTX 5090!) while proving:
  - Exact Conway-Sloane O(1) `E8 = D8 U (D8 + 1/2)` lattice membership and brute-force
    nearest-neighbor optimality;
  - Exact `E8-Shell-256` (240 kissing + 16 axis) codebook structure, 4-op sparse generator parity,
    and bit-exact `uint16` / base-3 5-trits-per-byte round-trips;
  - Empirical SNR & cosine superiority of `FWHT + E8` over scalar quantization at EVERY identical
    bit-rate (`1.0 b/w` vs 1-bit sign, `1.6 b/w` vs BitNet-1.58b, `2.0 b/w` vs Lloyd-Max 2-bit);
  - Activation-Weighted Low-Rank Residual Tower gains on outlier-channel LLM weights, zero-waste
    blocked FWHT on non-power-of-2 widths (e.g. `192`, `1536`), and `E8LatticeLinear` parity;
  - Exact 320B / 397B / 671B single-Spark 128 GB capacity budgets, Triton AST audit, and CLI JSON.
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    E8LatticeLinear,
    _TRITON_AVAILABLE,
    _choose_fwht_block_and_pad,
    _e8_generator_matrices,
    _pack_trits_base3_u8,
    _pack_u2_8_to_u16,
    _sparse_k_times_g,
    _unpack_trits_base3_u8,
    _unpack_u16_to_u2_8,
    build_e8_shell_256_codebook,
    compare_e8_vs_scalar_baselines,
    estimate_spark_128gb_frontier_moe_budgets,
    is_valid_e8_point,
    main as e8_cli_main,
    quantize_d8,
    quantize_e8,
)


def test_exact_conway_sloane_e8_membership_optimality_codebook_and_packing() -> None:
    torch.manual_seed(521)

    # 1. Exact lattice membership across 2,000 random 8-D vectors + tie boundaries
    x = torch.randn(2000, 8, dtype=torch.float64) * 3.0
    x[0] = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5], dtype=torch.float64)  # deep hole tie!
    x[1] = torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    q = quantize_e8(x, backend="pytorch")
    assert bool(is_valid_e8_point(q).all().item())

    # 2. Brute-force optimality against all 256 shell-1/2 offsets + origin around rounded base
    cb256 = build_e8_shell_256_codebook(dtype=torch.float64)
    assert cb256.shape == (256, 8)
    assert bool(is_valid_e8_point(cb256).all().item())
    n2 = cb256.pow(2).sum(dim=-1)
    assert int((n2 - 2.0).abs().lt(1e-9).sum().item()) == 240
    assert int((n2 - 4.0).abs().lt(1e-9).sum().item()) == 16
    assert torch.unique(cb256, dim=0).shape[0] == 256

    # Any random vector x in [-1, 1]^8: quantize_e8(x) must beat EVERY point in {0} U Shell1 U Shell2_axis!
    x_small = torch.empty(250, 8, dtype=torch.float64).uniform_(-1.0, 1.0)
    q_small = quantize_e8(x_small)
    cand = torch.cat([torch.zeros((1, 8), dtype=torch.float64), cb256], dim=0)  # (257, 8)
    d_q = (x_small - q_small).pow(2).sum(dim=-1)
    d_best_cand = (x_small.unsqueeze(1) - cand.unsqueeze(0)).pow(2).sum(dim=-1).amin(dim=-1)
    assert bool((d_q <= d_best_cand + 1e-12).all().item())

    # 3. Exact 4-op sparse `k @ G` parity vs dense generator matrix & bit-packing round-trips
    g_mat, g_inv = _e8_generator_matrices(torch.device("cpu"), dtype=torch.float64)
    assert abs(float(torch.linalg.det(g_mat).item()) - 1.0) < 1e-12
    assert float((g_mat @ g_inv - torch.eye(8, dtype=torch.float64)).abs().max().item()) < 1e-12

    k_rand = torch.randint(0, 4, (512, 8), dtype=torch.int64)
    assert float((_sparse_k_times_g(k_rand, dtype=torch.float64) - (k_rand.double() @ g_mat)).abs().max().item()) == 0.0
    assert bool(is_valid_e8_point(_sparse_k_times_g(k_rand)).all().item())

    packed_u16 = _pack_u2_8_to_u16(k_rand)
    assert torch.equal(_unpack_u16_to_u2_8(packed_u16), k_rand)

    trits = torch.randint(0, 3, (1037,), dtype=torch.int64)
    packed_b3, n_orig = _pack_trits_base3_u8(trits)
    assert torch.equal(_unpack_trits_base3_u8(packed_b3, n_orig), trits)

    # 4. Fail-closed when backend='triton' is forced on CPU
    if not (_TRITON_AVAILABLE and torch.cuda.is_available()):
        with pytest.raises(RuntimeError, match="backend='triton'"):
            quantize_e8(torch.randn(16, 8), backend="triton")


def test_e8_beats_scalar_quantizers_at_all_identical_bit_rates() -> None:
    torch.manual_seed(522)
    w_gauss = torch.randn(256, 256)
    cmp = compare_e8_vs_scalar_baselines(w_gauss, tower_rank=0, seed=2026)

    # 1. At ~1.0 b/w: E8-Shell-256 beats Scalar 1-bit Sign by > +0.4 dB
    assert cmp["e8_vs_scalar_1bit_snr_gain_db"] > 0.40
    assert cmp["e8_1bit_shell256"]["weight_cosine"] > cmp["scalar_1bit_sign"]["weight_cosine"]
    assert cmp["e8_1bit_shell256"]["bits_per_weight"] <= cmp["scalar_1bit_sign"]["bits_per_weight"] + 1e-4

    # 2. At ~1.6 b/w: E8/(3*E8) Voronoi beats BitNet-1.58b scalar ternary at LOWER or EQUAL b/w!
    assert cmp["e8_vs_bitnet158_snr_gain_db"] > 0.20
    assert cmp["e8_1p6bit_voronoi"]["weight_cosine"] > cmp["scalar_bitnet_158b"]["weight_cosine"]
    assert cmp["e8_1p6bit_voronoi"]["bits_per_weight"] <= cmp["scalar_bitnet_158b"]["bits_per_weight"] + 1e-4

    # 3. At ~2.0 b/w: E8/(4*E8) Voronoi beats optimal Lloyd-Max 2-bit scalar by > +0.5 dB!
    assert cmp["e8_vs_scalar_2bit_snr_gain_db"] > 0.50
    assert cmp["e8_2bit_voronoi"]["weight_cosine"] > 0.945
    assert cmp["e8_2bit_voronoi"]["weight_snr_db"] > 9.75
    assert cmp["e8_2bit_voronoi"]["bits_per_weight"] <= cmp["scalar_lloyd_max_2bit"]["bits_per_weight"] + 1e-4


def test_activation_weighted_residual_tower_zero_waste_widths_and_e8_linear() -> None:
    torch.manual_seed(523)
    # 1. Zero-waste blocked FWHT on standard LLM non-power-of-2 widths (1536 = 6*256 -> block 256!)
    for width, exp_blk in ((192, 64), (1536, 256), (2048, 256), (5120, 256), (7168, 256)):
        blk, pad = _choose_fwht_block_and_pad(width)
        assert pad == width and blk == exp_blk

    # 2. Structured LLM weight with outlier activation channels (non-power-of-2 128x192)
    m, n = 128, 192
    u_s, _, vh_s = torch.linalg.svd(torch.randn(m, n), full_matrices=False)
    sing = torch.cat([torch.linspace(14.0, 4.0, 12), torch.linspace(1.0, 0.15, m - 12)])
    w_llm = (u_s * sing) @ vh_s
    act = torch.randn(64, n)
    act[:, :6] *= 10.0

    pkg_plain = ActivationWeightedE8Compressor.compress(w_llm, mode="e8_2bit", tower_rank=0)
    pkg_unw = ActivationWeightedE8Compressor.compress(w_llm, mode="e8_2bit", tower_rank=12, activations=None)
    pkg_act = ActivationWeightedE8Compressor.compress(w_llm, mode="e8_2bit", tower_rank=12, activations=act)
    assert pkg_plain.padded_in_features == n  # ZERO padding waste on width 192!

    y_true = act @ w_llm.T
    y_plain = act @ ActivationWeightedE8Compressor.dequantize(pkg_plain).T
    y_unw = act @ ActivationWeightedE8Compressor.dequantize(pkg_unw).T
    y_act = act @ ActivationWeightedE8Compressor.dequantize(pkg_act).T

    err_plain = float((y_true - y_plain).pow(2).mean().item())
    err_unw = float((y_true - y_unw).pow(2).mean().item())
    err_act = float((y_true - y_act).pow(2).mean().item())
    cos_act = float(F.cosine_similarity(y_true.reshape(-1), y_act.reshape(-1), dim=0).item())

    assert err_act < err_unw < err_plain
    assert cos_act > 0.985

    # 3. E8LatticeLinear drop-in forward parity on 2D and 3D tensors across all 3 modes
    lin = nn.Linear(n, m, bias=True)
    with torch.no_grad():
        lin.weight.copy_(w_llm)
    for mode in ("e8_2bit", "e8_1p6bit", "e8_1bit"):
        e8_lin = E8LatticeLinear.from_linear(lin, mode=mode, tower_rank=8, activations=act)
        x3 = torch.randn(2, 5, n)
        y_mod = e8_lin(x3)
        y_ref = ActivationWeightedE8Compressor.linear_forward(x3, e8_lin.pkg, lin.bias)
        assert y_mod.shape == (2, 5, m)
        assert float((y_mod - y_ref).abs().max().item()) < 1e-6
        assert e8_lin.pkg.compression_vs_bf16_x > 3.5


def test_spark_128gb_frontier_moe_budgets_triton_ast_and_verify_cli() -> None:
    # 1. Exact 320B / 397B / 671B single-Spark 128 GB budgets
    budgets = estimate_spark_128gb_frontier_moe_budgets()
    assert budgets["all_fit_single_spark_128gb"] is True
    by_name = {m["model"]: m for m in budgets["models"]}
    assert by_name["Frontier-MoE-320B-A16B"]["compressed_weights_gib"] < 85.0
    assert by_name["Qwen3.5-397B-A17B"]["compressed_weights_gib"] < 103.0
    assert by_name["DeepSeek-V3/R1-671B-A37B"]["compressed_weights_gib"] < 100.0
    assert by_name["DeepSeek-V3/R1-671B-A37B"]["free_for_kv_and_os_gib"] >= 20.0

    # 2. Static AST check of all 3 @triton.jit functions in e8_lattice_compressor.py
    src_path = Path(__file__).resolve().parents[1] / "qwen_learning" / "e8_lattice_compressor.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    jit_fns = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
    }
    assert jit_fns == {
        "_triton_d8_snap_inline",
        "_triton_e8_nearest_point_kernel",
        "_triton_e8_voronoi_dequant_2bit_kernel",
    }

    # 3. GPU-free --verify-cpu CLI JSON contract
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = e8_cli_main(["--verify-cpu", "--dim", "128", "--tower-rank", "8"])
    assert rc == 0
    rep = json.loads(buf.getvalue())
    assert rep["gaussian_head_to_head"]["e8_vs_scalar_2bit_snr_gain_db"] > 0.4
    assert rep["structured_llm_head_to_head"]["e8_2bit_plus_act_tower"]["act_out_cosine"] > 0.96
    assert rep["spark_128gb_frontier_budgets"]["all_fit_single_spark_128gb"] is True
