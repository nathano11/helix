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
    LeechGolay24Prototype,
    PHI_GOLDEN,
    _TRITON_AVAILABLE,
    _choose_fwht_block_and_pad,
    _e8_generator_matrices,
    _pack_trits_base3_u8,
    _pack_u2_8_to_u16,
    _sparse_k_times_g,
    _unpack_trits_base3_u8,
    _unpack_u16_to_u2_8,
    build_e8_shell_256_codebook,
    build_extended_golay24_codewords,
    build_extended_golay24_generator,
    build_golden_angle_so8_rotation,
    compare_e8_vs_scalar_baselines,
    compare_spin8_vs_global_so8,
    cubic_compand_forward,
    cubic_compand_inverse,
    dequantize_unit_octonion_fp8,
    encode_golay24,
    estimate_spark_128gb_frontier_moe_budgets,
    fit_e8_256_orbit_radii,
    fit_so8_lattice_alignment,
    fit_spin8_octonion_rotors,
    is_valid_e8_point,
    is_valid_leech24_point,
    main as e8_cli_main,
    octonion_conj,
    octonion_mul,
    octonion_sandwich,
    octonion_sandwich_inv,
    pack_zero_tile_bitmask,
    quantize_d8,
    quantize_e8,
    quantize_leech24_golay,
    quantize_unit_octonion_fp8,
    unpack_zero_tile_bitmask,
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


def test_sprint3_so8_alignment_phi_orbit_shells_cubic_blend_and_dual_lattice() -> None:
    torch.manual_seed(531)

    # 1. Kabsch-Procrustes SO(8) Lattice Alignment: det=+1, orthogonal, fast fit, strict MSE drop on rotated E8
    r_true = build_golden_angle_so8_rotation(dtype=torch.float32)
    assert abs(float(torch.linalg.det(r_true).item()) - 1.0) < 1e-5
    assert float((r_true.t() @ r_true - torch.eye(8)).abs().max().item()) < 1e-5

    cb = build_e8_shell_256_codebook(dtype=torch.float32)
    base_pts = cb[torch.randint(0, 240, (64, 16))]
    # Deliberately rotated off-lattice + light noise -> SO(8) Kabsch-Procrustes realigns to E8!
    w_aniso = (base_pts @ r_true.t() + torch.randn_like(base_pts) * 0.12).reshape(64, 128)
    q_fit, fit_meta = fit_so8_lattice_alignment(w_aniso.view(64, 16, 8), mode="e8_1bit")
    assert abs(float(torch.linalg.det(q_fit).item()) - 1.0) < 1e-5
    assert float((q_fit.t() @ q_fit - torch.eye(8)).abs().max().item()) < 1e-5
    assert fit_meta["mse_gain_pct"] > 5.0
    assert fit_meta["elapsed_ms"] < 250.0  # typically <0.5 ms warm on CPU

    pkg_no_so8 = ActivationWeightedE8Compressor.compress(w_aniso, mode="e8_1bit", use_hadamard=False, use_so8_alignment=False)
    pkg_so8 = ActivationWeightedE8Compressor.compress(w_aniso, mode="e8_1bit", use_hadamard=False, use_so8_alignment=True)
    mse_no = float((w_aniso - ActivationWeightedE8Compressor.dequantize(pkg_no_so8)).pow(2).mean().item())
    mse_so8 = float((w_aniso - ActivationWeightedE8Compressor.dequantize(pkg_so8)).pow(2).mean().item())
    assert mse_so8 < mse_no
    x_t = torch.randn((4, 128))
    assert float((ActivationWeightedE8Compressor.linear_forward(x_t, pkg_so8) - F.linear(x_t, ActivationWeightedE8Compressor.dequantize(pkg_so8))).abs().max().item()) < 1e-4

    # 2. Multi-Radius phi-spaced & Lloyd-Max E8-256 Orbit Shells (>= 15% MSE drop on heavy-tailed / spike-slab, 0 extra weight bits!)
    w_heavy = torch.distributions.StudentT(df=2.5).sample((128, 128))
    pkg_u = ActivationWeightedE8Compressor.compress(w_heavy, mode="e8_1bit", use_hadamard=False, orbit_radii=None)
    pkg_orb = ActivationWeightedE8Compressor.compress(w_heavy, mode="e8_1bit", use_hadamard=False, orbit_radii="auto")
    assert pkg_orb.total_bytes == pkg_u.total_bytes  # 0 extra weight bytes!
    assert pkg_orb.shell_radii is not None and len(pkg_orb.shell_radii) == 3
    mse_u = float((w_heavy - ActivationWeightedE8Compressor.dequantize(pkg_u)).pow(2).mean().item())
    mse_orb = float((w_heavy - ActivationWeightedE8Compressor.dequantize(pkg_orb)).pow(2).mean().item())
    assert (1.0 - mse_orb / mse_u) >= 0.15, f"Expected >=15% MSE drop, got {(1.0 - mse_orb / mse_u)*100:.2f}%"
    phi_r = fit_e8_256_orbit_radii(w_heavy.view(128, 16, 8), mode="phi")
    assert abs(phi_r[0] / phi_r[1] - PHI_GOLDEN) < 1e-3
    assert abs(phi_r[2] / phi_r[0] - PHI_GOLDEN) < 1e-3

    # 3. Parametric Cubic Blend `q * (1 + gamma * q^2)` exact invertibility & parity
    t_vals = torch.linspace(-4.0, 4.0, 200, dtype=torch.float64)
    for g in (0.0, 0.03, 0.08):
        y_c = cubic_compand_forward(t_vals, g)
        t_rec = cubic_compand_inverse(y_c, g)
        assert float((t_rec - t_vals).abs().max().item()) < 1e-10
    w_g = torch.randn((96, 128))
    pkg_cub = ActivationWeightedE8Compressor.compress(w_g, mode="e8_2bit", cubic_gamma="auto", seed=2026)
    y_cub_lf = ActivationWeightedE8Compressor.linear_forward(x_t, pkg_cub)
    y_cub_ref = F.linear(x_t, ActivationWeightedE8Compressor.dequantize(pkg_cub))
    assert float((y_cub_lf - y_cub_ref).abs().max().item()) < 1e-4

    # 4. Golden-Angle Dual-Lattice (L_1 + R_gold * L_2) huge SNR gain + zero-HBM forward parity
    pkg_s1 = ActivationWeightedE8Compressor.compress(w_g, mode="e8_1bit", seed=2026)
    pkg_dual = ActivationWeightedE8Compressor.compress(w_g, mode="e8_1bit", dual_lattice_mode="e8_1bit", seed=2026)
    assert pkg_dual.dual_pkg is not None
    w_s1 = ActivationWeightedE8Compressor.dequantize(pkg_s1)
    w_dual = ActivationWeightedE8Compressor.dequantize(pkg_dual)
    snr_s1 = 10.0 * float(torch.log10(w_g.pow(2).sum() / (w_g - w_s1).pow(2).sum()).item())
    snr_dual = 10.0 * float(torch.log10(w_g.pow(2).sum() / (w_g - w_dual).pow(2).sum()).item())
    assert snr_dual - snr_s1 > 3.5, f"Expected >3.5 dB dual-lattice gain, got {snr_dual - snr_s1:.2f} dB"
    assert float((ActivationWeightedE8Compressor.linear_forward(x_t, pkg_dual) - F.linear(x_t, w_dual)).abs().max().item()) < 1e-4


def test_sprint3_leech24_golay_exact_codewords_membership_and_prototype() -> None:
    from collections import Counter

    torch.manual_seed(532)
    # 1. Self-dual [24, 12, 8] extended binary Golay code exact structure
    g_mat = build_extended_golay24_generator()
    assert g_mat.shape == (12, 24)
    assert int(((g_mat @ g_mat.t()) & 1).sum().item()) == 0
    cw = build_extended_golay24_codewords()
    assert cw.shape == (4096, 24)
    wt_dist = dict(Counter(cw.sum(dim=-1).tolist()))
    assert wt_dist == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}
    assert torch.equal(encode_golay24(torch.arange(16)), cw[:16])

    # 2. Exact Lambda_24 membership on Type-1, Type-2, Type-3 minimal kissing vectors (||v||^2 = 32)
    v_type1 = torch.zeros(24)
    v_type1[0] = 4.0
    v_type1[1] = -4.0
    octad = cw[cw.sum(dim=-1) == 8][0]
    v_type2 = octad.float() * 2.0  # sum = 16 == 0 (mod 8), ||v||^2 = 32
    v_type3 = torch.ones(24)
    v_type3[0] = -3.0  # sum = 20 == 4 (mod 8), ||v||^2 = 32
    v_bad = v_type3.clone()
    v_bad[0] = 3.0  # invalid mod-4 / Golay weight 1!
    checks = is_valid_leech24_point(torch.stack([v_type1, v_type2, v_type3, v_bad]))
    assert checks.tolist() == [True, True, True, False]

    # 3. Quantizer produces 100% valid Lambda_24 points on random 24-D vectors
    x24 = torch.randn((128, 24), dtype=torch.float32) * 3.5
    q24, meta = quantize_leech24_golay(x24, top_k_candidates=32)
    assert q24.shape == (128, 24)
    assert bool(is_valid_leech24_point(q24).all().item())
    assert meta["golay_codeword_id"].shape == (128,)

    # 4. LeechGolay24Prototype compress / dequantize / benchmark_vs_e8 hook
    w = torch.randn((48, 96), dtype=torch.float32)
    rep = LeechGolay24Prototype.benchmark_vs_e8(w, seed=2026)
    assert rep["leech24_valid_lattice_fraction"] == 1.0
    assert rep["leech24_kissing_number"] == 196_560
    assert rep["leech24_metrics"]["weight_cosine"] > 0.85


def test_sprint4_zero_tile_spectral_ripple_skip_sub_1bit_and_parity() -> None:
    torch.manual_seed(541)

    # 1. Exact 1-bit-per-64-weight bitmask packing round-trip across aligned and odd tile counts
    for n_tiles in (1, 3, 7, 8, 13, 16):
        mask = torch.rand((29, n_tiles)) > 0.35
        packed = pack_zero_tile_bitmask(mask)
        assert packed.dtype == torch.uint8
        assert packed.shape == (29, (n_tiles + 7) // 8)
        unpacked = unpack_zero_tile_bitmask(packed, n_tiles)
        assert torch.equal(unpacked, mask)

    # 2. Sub-1.00 b/w e8_1bit with >= 1.20x effective HBM speedup + exact zero-HBM GEMV parity across ALL 3 modes!
    # Use n=512 (8 tiles/row = 1 exact byte/row -> 0.015625 b/w zero-padding waste, matching Qwen4 H=512!)
    m, n = 128, 512
    w = torch.randn((m, n), dtype=torch.float32) * 0.06
    # Inject natural spectral/block sparsity (quiet 64-weight blocks)
    w_tiles = w.view(m, n // 64, 64)
    quiet = torch.rand((m, n // 64)) < 0.25
    w_tiles[quiet] *= 0.02
    w = w_tiles.reshape(m, n)
    bias = torch.randn((m,), dtype=torch.float32) * 0.01
    x1 = torch.randn((n,), dtype=torch.float32)
    x3 = torch.randn((2, 3, n), dtype=torch.float32)

    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        pkg = ActivationWeightedE8Compressor.compress(
            w,
            mode=mode,
            tower_rank=0,
            use_hadamard=True,
            zero_tile_skip_ratio=0.25,
            seed=2026,
        )
        assert pkg.block_nz_mask_u8 is not None and pkg.row_tile_ptr is not None
        assert pkg.zero_tile_mask_bits_per_weight == pytest.approx(0.015625, abs=1e-4)
        assert pkg.zero_tile_skip_fraction >= 0.20
        assert pkg.effective_hbm_speedup_x >= 1.20
        if mode == "e8_1bit":
            assert pkg.effective_bits_per_weight <= 1.00, f"Expected <=1.00 b/w, got {pkg.effective_bits_per_weight}"

        w_deq = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
        y1_lf = ActivationWeightedE8Compressor.linear_forward(x1, pkg, bias=bias, backend="pytorch")
        y1_ref = F.linear(x1, w_deq, bias)
        assert float((y1_lf - y1_ref).abs().max().item()) < 1e-4

        y3_lf = ActivationWeightedE8Compressor.linear_forward(x3, pkg, bias=bias, backend="pytorch")
        y3_ref = F.linear(x3, w_deq, bias)
        assert float((y3_lf - y3_ref).abs().max().item()) < 1e-4

    # 3. Explicit zero_tile_threshold + non-multiple-of-64 width (n=130) padding & parity
    w_odd = torch.randn((48, 130), dtype=torch.float32) * 0.05
    x_odd = torch.randn((3, 130), dtype=torch.float32)
    pkg_thr = ActivationWeightedE8Compressor.compress(
        w_odd, mode="e8_1bit", zero_tile_threshold=0.04, seed=2026
    )
    assert (pkg_thr.padded_in_features % 64) == 0
    y_thr = ActivationWeightedE8Compressor.linear_forward(x_odd, pkg_thr, backend="pytorch")
    y_thr_ref = F.linear(x_odd, ActivationWeightedE8Compressor.dequantize(pkg_thr, backend="pytorch"))
    assert float((y_thr - y_thr_ref).abs().max().item()) < 1e-4


def test_sprint4_spin8_octonion_fano_rotors_identities_and_ablation() -> None:
    torch.manual_seed(542)

    # 1. Exact Fano-plane Spin(8) octonion algebraic identities in float64 (< 1e-12!)
    u_l = torch.randn((16, 8), dtype=torch.float64)
    u_l = u_l / u_l.norm(dim=-1, keepdim=True)
    u_r = torch.randn((16, 8), dtype=torch.float64)
    u_r = u_r / u_r.norm(dim=-1, keepdim=True)
    x8 = torch.randn((16, 8), dtype=torch.float64)
    c8 = torch.randn((16, 8), dtype=torch.float64)

    # (a) Degen 8-square norm preservation: ||u_L * x|| == ||x||
    lx = octonion_mul(u_l, x8)
    assert float((lx.norm(dim=-1) - x8.norm(dim=-1)).abs().max().item()) < 1e-12

    # (b) Exact sandwich inverse: inv(u_L, sandwich(u_L, x, u_R), u_R) == x
    s_x = octonion_sandwich(u_l, x8, u_r)
    x_rec = octonion_sandwich_inv(u_l, s_x, u_r)
    assert float((x_rec - x8).abs().max().item()) < 1e-12

    # (c) Exact GEMV adjoint: <inv(c), x> == <c, sandwich(x)> (zero 8x8 matrix needed in GEMV!)
    lhs = (octonion_sandwich_inv(u_l, c8, u_r) * x8).sum(dim=-1)
    rhs = (c8 * s_x).sum(dim=-1)
    assert float((lhs - rhs).abs().max().item()) < 1e-12

    # (d) Exact SO(8) orthogonality & det == +1
    eye8 = torch.eye(8, dtype=torch.float64)
    r_mat = octonion_sandwich(u_l[0].expand(8, 8), eye8, u_r[0].expand(8, 8))
    assert float((r_mat.t() @ r_mat - eye8).abs().max().item()) < 1e-12
    assert abs(float(torch.linalg.det(r_mat).item()) - 1.0) < 1e-12

    # (e) FP8 E4M3 quantization + re-normalization onto S^7 preserves exact unit norm
    u_fp8 = quantize_unit_octonion_fp8(u_l.float())
    u_deq = dequantize_unit_octonion_fp8(u_fp8)
    assert float((u_deq.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((octonion_conj(u_deq) * octonion_conj(u_deq)).sum(dim=-1).sub(1.0).abs().max().item()) < 1e-5

    # 2. Per-row-group Spin(8) rotors (< 0.05 b/w!) strictly beat global SO(8) on multi-orientation E8 blocks
    cb = build_e8_shell_256_codebook(dtype=torch.float32)
    m, n = 128, 256
    rg_true = 32
    blocks = cb[torch.randint(0, 240, (m, n // 8))]
    w_multi = torch.empty_like(blocks)
    for g in range(m // rg_true):
        ul_g = torch.randn((1, 1, 8), dtype=torch.float32)
        ul_g = ul_g / ul_g.norm(dim=-1, keepdim=True)
        ur_g = torch.randn((1, 1, 8), dtype=torch.float32)
        ur_g = ur_g / ur_g.norm(dim=-1, keepdim=True)
        w_multi[g * rg_true : (g + 1) * rg_true] = octonion_sandwich_inv(
            ul_g, blocks[g * rg_true : (g + 1) * rg_true], ur_g
        )
    w_multi_2d = (w_multi + torch.randn_like(w_multi) * 0.08).reshape(m, n)

    ablation = compare_spin8_vs_global_so8(
        w_multi_2d, mode="e8_1bit", spin8_row_group_size=rg_true, use_hadamard=False, seed=2026
    )
    assert ablation["spin8_octonion"]["rotor_bits_per_weight"] < 0.05, ablation
    assert ablation["spin8_vs_global_so8_snr_gain_db"] > 0.5, ablation
    assert ablation["spin8_vs_plain_snr_gain_db"] > 0.5, ablation

    # 3. Combined Spin(8) + 1-bit Zero-Tile Skip + BF16 Tower exact linear_forward parity across all 3 modes!
    x_probe = torch.randn((4, n), dtype=torch.float32)
    bias = torch.randn((m,), dtype=torch.float32) * 0.01
    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        pkg = ActivationWeightedE8Compressor.compress(
            w_multi_2d,
            mode=mode,
            tower_rank=8,
            use_hadamard=True,
            use_spin8_rotors=True,
            spin8_row_group_size=32,
            zero_tile_skip_ratio=0.25,
            seed=2026,
        )
        assert pkg.spin8_u_left_fp8 is not None and pkg.spin8_u_right_fp8 is not None
        assert pkg.spin8_rotor_bits_per_weight < 0.05
        assert pkg.block_nz_mask_u8 is not None
        y_lf = ActivationWeightedE8Compressor.linear_forward(x_probe, pkg, bias=bias, backend="pytorch")
        y_ref = F.linear(x_probe, ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch"), bias)
        assert float((y_lf - y_ref).abs().max().item()) < 1e-4
