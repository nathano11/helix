"""Wave 8A tests: Zero-HBM Fused 32-Way `tANS` + `E8` Register GEMV & Native Blackwell `MXFP4` Prefill GEMM."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.fp4_blackwell_tcgen05_kernels import (
    BLACKWELL_SPECS,
    MXFP4_BLOCK_SIZE,
    MXFP4_E2M1_MAX,
    PackedMXFP4Tensor,
    VERSION,
    estimate_blackwell_fp4_tans_telemetry,
    pack_mxfp4_e2m1_ue8m0,
    triton_fused_tans_e8_gemv,
    triton_mxfp4_block_scaled_gemm,
    ue8m0_to_float32,
    unpack_mxfp4_e2m1_ue8m0,
)
from qwen_learning.tans_lattice_codec import (
    compress_e8_weight_with_tans,
    dequantize_tans_e8_weight,
    fit_rd_e8_256_orbit_radii,
    tans_encode_e8_codes,
)


def test_1_zero_hbm_fused_tans_e8_gemv_exact_parity_all_extensions() -> None:
    """Zero-HBM fused 32-way tANS+E8 GEMV hits <1e-4 exact parity across ALL PackedE8Weight extensions."""
    g = torch.Generator(device="cpu").manual_seed(801)

    def _assert_fused_parity(
        label: str,
        w: torch.Tensor,
        x: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        chunk_symbols: int = 0,
        **compress_kw,
    ) -> dict:
        pkg = ActivationWeightedE8Compressor.compress(w, mode="e8_1bit", **compress_kw)
        tans_pkg = compress_e8_weight_with_tans(pkg, num_lanes=32, table_log=10)
        if chunk_symbols > 0:
            custom_stream = tans_encode_e8_codes(
                pkg.packed_codes, num_lanes=32, table_log=10, chunk_symbols=chunk_symbols
            )
            tans_pkg = replace(tans_pkg, tans_stream=custom_stream)
        y_fused, tel = triton_fused_tans_e8_gemv(x, tans_pkg, bias=bias, return_telemetry=True)
        w_ref = dequantize_tans_e8_weight(tans_pkg, backend="cpu")
        y_ref = F.linear(x, w_ref, bias)
        assert y_fused.shape == y_ref.shape, label
        assert y_fused.dtype == x.dtype, label
        max_diff = float((y_fused - y_ref).abs().max().item())
        assert max_diff < 1e-4, f"{label}: max_diff={max_diff:.3e} >= 1e-4"
        assert tel["decoded_code_hbm_bytes_written"] == 0, f"{label}: must materialize ZERO decoded HBM bytes"
        assert tel["version"] == VERSION
        return tel

    # (A) Standard E8-1bit with 1D, 2D, and 3D activations + bias (SAME_ROW_PER_STEP width N=256)
    w_std = torch.randn((64, 256), generator=g) * 0.04
    b_std = torch.randn((64,), generator=g) * 0.05
    _assert_fused_parity("std_1d", w_std, torch.randn((256,), generator=g), bias=b_std, seed=1)
    _assert_fused_parity("std_2d", w_std, torch.randn((2, 256), generator=g), bias=b_std, seed=2)
    _assert_fused_parity("std_3d", w_std, torch.randn((2, 3, 256), generator=g), bias=b_std, seed=3)

    # (B) Odd non-power-of-2 width (N=130) + SO(8) + phi-Shell + cubic companding + Hessian col_scales + BF16 tower
    w_odd = torch.randn((48, 130), generator=g) * 0.04
    act_cal = torch.randn((16, 130), generator=g)
    x_odd = torch.randn((3, 130), generator=g)
    b_odd = torch.randn((48,), generator=g) * 0.05
    _assert_fused_parity(
        "odd_130_so8_shell_cubic_hessian_tower",
        w_odd,
        x_odd,
        bias=b_odd,
        use_so8_alignment=True,
        orbit_radii="auto",
        cubic_gamma=0.05,
        activations=act_cal,
        tower_rank=4,
        seed=4,
    )

    # (C) Spin(8) octonion rotors + 1-bit zero-tile skip + bias
    w_spin = torch.randn((64, 256), generator=g) * 0.04
    _assert_fused_parity(
        "spin8_and_zero_tile_skip",
        w_spin,
        torch.randn((2, 256), generator=g),
        bias=b_std,
        use_spin8_rotors=True,
        spin8_row_group_size=16,
        zero_tile_skip_ratio=0.30,
        seed=5,
    )

    # (D) Golden-Angle Dual-Lattice E8-1bit + non-32-aligned multi-chunk straddling row boundaries
    tel_dual = _assert_fused_parity(
        "dual_lattice_unaligned_chunks",
        w_std,
        torch.randn((2, 256), generator=g),
        bias=b_std,
        chunk_symbols=173,
        dual_lattice_mode="e8_1bit",
        seed=6,
    )
    assert tel_dual["uncompressed_e8_1bit_weight_bytes"] > (64 * 256) // 8

    # (E) Error guards: mismatched activation dim, bad bias shape, unsupported e8_1p6bit mode
    pkg_ok = ActivationWeightedE8Compressor.compress(w_std, mode="e8_1bit", seed=7)
    tans_ok = compress_e8_weight_with_tans(pkg_ok, num_lanes=32, table_log=10)
    with pytest.raises(ValueError, match="in_features"):
        triton_fused_tans_e8_gemv(torch.randn(2, 128), tans_ok)
    with pytest.raises(ValueError, match="bias shape"):
        triton_fused_tans_e8_gemv(torch.randn(2, 256), tans_ok, bias=torch.randn(32))

    pkg_1p6 = ActivationWeightedE8Compressor.compress(w_std[:16, :128], mode="e8_1p6bit", seed=8)
    tans_1p6 = compress_e8_weight_with_tans(pkg_1p6, num_lanes=32, table_log=10)
    with pytest.raises(ValueError, match="e8_1bit"):
        triton_fused_tans_e8_gemv(torch.randn(1, 128), tans_1p6)


def test_2_tans_e8_sub_1bit_hbm_traffic_reduction_and_blackwell_telemetry() -> None:
    """Sub-1-bit fused tANS+E8 achieves 2.5x-4.0x+ HBM reduction vs E8-1bit with 0 decoded HBM writes."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    m_rows, n_cols = 256, 1024

    # (A) Ultra-sparse post-shared-basis MoE residual (~10% active 8-blocks) -> <0.35 b/w, >2.5x fewer HBM bytes!
    w_ultra = torch.randn((m_rows, n_cols), generator=g) * 0.05
    mask_10 = (torch.rand((m_rows, n_cols // 8), generator=g) < 0.10).repeat_interleave(8, dim=1)
    w_ultra = torch.where(mask_10, w_ultra * 8.0, w_ultra)

    rads_35, meta_35 = fit_rd_e8_256_orbit_radii(w_ultra, target_bpw=0.35, mode="deadzone")
    assert meta_35["met_target_bpw"] is True
    pkg_35 = ActivationWeightedE8Compressor.compress(
        w_ultra, mode="e8_1bit", tower_rank=0, use_hadamard=False, orbit_radii=rads_35, seed=2026
    )
    tans_35 = compress_e8_weight_with_tans(pkg_35, num_lanes=32, table_log=10)
    x_b1 = torch.randn((1, n_cols), generator=g)

    y_fused, tel = triton_fused_tans_e8_gemv(x_b1, tans_35, return_telemetry=True)
    y_ref = F.linear(x_b1, dequantize_tans_e8_weight(tans_35, backend="cpu"))
    assert float((y_fused - y_ref).abs().max().item()) < 1e-4

    assert tel["decoded_code_hbm_bytes_written"] == 0
    assert tel["effective_bits_per_weight"] < 0.40
    assert tel["hbm_reduction_vs_e8_1bit_x"] >= 2.5
    assert tel["hbm_reduction_vs_bf16_x"] >= 40.0
    assert tel["tans_weight_bytes_read"] < tel["uncompressed_e8_1bit_weight_bytes"]
    assert tel["est_sm120a_rtx5090_us"] > 0.0
    assert tel["est_sm121a_spark_gb10_us"] > tel["est_sm120a_rtx5090_us"]

    # (B) Moderately sparse ~25% MoE residual -> 0.40-0.75 b/w regime with exact parity
    w_mod = torch.randn((m_rows, n_cols), generator=g) * 0.08
    mask_25 = (torch.rand((m_rows, n_cols // 8), generator=g) < 0.25).repeat_interleave(8, dim=1)
    w_mod = torch.where(mask_25, w_mod * 6.0, w_mod)

    rads_65, meta_65 = fit_rd_e8_256_orbit_radii(w_mod, target_bpw=0.65, mode="deadzone")
    assert meta_65["met_target_bpw"] is True
    pkg_65 = ActivationWeightedE8Compressor.compress(
        w_mod, mode="e8_1bit", tower_rank=0, use_hadamard=False, orbit_radii=rads_65, seed=2027
    )
    tans_65 = compress_e8_weight_with_tans(pkg_65, num_lanes=32, table_log=10)
    y_mod, tel_mod = triton_fused_tans_e8_gemv(x_b1, tans_65, return_telemetry=True)
    y_mod_ref = F.linear(x_b1, dequantize_tans_e8_weight(tans_65, backend="cpu"))
    assert float((y_mod - y_mod_ref).abs().max().item()) < 1e-4
    assert tel_mod["decoded_code_hbm_bytes_written"] == 0
    assert tel_mod["effective_bits_per_weight"] < 0.72
    assert tel_mod["hbm_reduction_vs_e8_1bit_x"] > 1.35


def test_3_mxfp4_e2m1_ue8m0_exact_4p25_bpw_roundtrip_and_gemm_parity() -> None:
    """Exact OCP/Blackwell MXFP4 (E2M1 + UE8M0 per-32 = 4.2500 b/w) round-trip + W4A4/W4A16 GEMM parity."""
    assert MXFP4_BLOCK_SIZE == 32
    assert MXFP4_E2M1_MAX == 6.0

    # (A) Exact UE8M0 IEEE-754 power-of-2 bit-shift decoding across e = 0..254
    all_exps = torch.arange(0, 255, dtype=torch.uint8)
    decoded_scales = ue8m0_to_float32(all_exps)
    assert float(decoded_scales[0].item()) == 0.0
    for e in (1, 100, 126, 127, 128, 130, 200, 254):
        assert float(decoded_scales[e].item()) == float(2.0 ** (e - 127)), f"UE8M0 mismatch at e={e}"

    # (B) Exact 0.0-error round-trip for ALL 16 E2M1 levels scaled by exact powers of 2
    e2m1_levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    rows = []
    for p in (-5, 0, 3, 7):
        row = torch.cat([e2m1_levels, e2m1_levels.flip(0)], dim=0) * (2.0 ** p)  # (32,)
        rows.append(row)
    exact_mat = torch.stack(rows, dim=0)  # (4, 32)
    pkg_exact = pack_mxfp4_e2m1_ue8m0(exact_mat, scale_rounding="ceil_exact")
    assert isinstance(pkg_exact, PackedMXFP4Tensor)
    assert pkg_exact.effective_bits_per_weight == 4.25
    assert pkg_exact.aligned_bits_per_weight == 4.25
    assert pkg_exact.total_bytes == 4 * 17
    rec_exact = unpack_mxfp4_e2m1_ue8m0(pkg_exact)
    assert float((rec_exact - exact_mat).abs().max().item()) == 0.0

    # (C) Exact round-to-nearest-even at all 7 positive E2M1 midpoints (anchor max=6.0 so scale=2^0=1.0)
    ties = torch.zeros((1, 32), dtype=torch.float32)
    ties[0, 0] = 6.0
    ties[0, 1:8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00])
    ties[0, 8:15] = -ties[0, 1:8]
    rec_ties = unpack_mxfp4_e2m1_ue8m0(pack_mxfp4_e2m1_ue8m0(ties, scale_rounding="ceil_exact"))
    expected_ties = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert torch.equal(rec_ties[0, 1:8], expected_ties)
    assert torch.equal(rec_ties[0, 8:15], -expected_ties)

    # (D) Zero matrix, subnormal-tiny (1e-40), huge (1e38), and both rounding modes (zero NaN/Inf!)
    z_pkg = pack_mxfp4_e2m1_ue8m0(torch.zeros((8, 64), dtype=torch.float32))
    z_rec = unpack_mxfp4_e2m1_ue8m0(z_pkg)
    assert bool(torch.isfinite(z_rec).all().item())
    assert float(z_rec.abs().max().item()) == 0.0

    ext_mat = torch.zeros((2, 32), dtype=torch.float32)
    ext_mat[0, 0] = 1e-40
    ext_mat[1, 0] = 1e38
    ext_rec = unpack_mxfp4_e2m1_ue8m0(pack_mxfp4_e2m1_ue8m0(ext_mat))
    assert bool(torch.isfinite(ext_rec).all().item())

    g = torch.Generator(device="cpu").manual_seed(802)
    w_gauss = torch.randn((64, 256), generator=g) * 0.04
    for mode in ("ceil_exact", "ocp_floor"):
        wp = pack_mxfp4_e2m1_ue8m0(w_gauss, scale_rounding=mode)
        assert wp.effective_bits_per_weight == 4.25
        assert wp.aligned_bits_per_weight == 4.25
        wr = unpack_mxfp4_e2m1_ue8m0(wp)
        cos = float(F.cosine_similarity(w_gauss.flatten(), wr.flatten(), dim=0).item())
        assert cos >= 0.985, f"MXFP4 {mode} cosine too low: {cos:.4f}"

    # (E) W4A4 & W4A16 GEMM exact parity (<1e-4), including non-32-aligned K=130, 3D prefill & bias
    w_130 = torch.randn((48, 130), generator=g) * 0.05
    b_48 = torch.randn((48,), generator=g) * 0.02
    a_130 = torch.randn((16, 130), generator=g)
    w_130_pkg = pack_mxfp4_e2m1_ue8m0(w_130)
    assert w_130_pkg.padded_k == 160
    assert w_130_pkg.aligned_bits_per_weight == 4.25

    # W4A4 via quantize_a_to_mxfp4=True
    y_w4a4, tel_w4a4 = triton_mxfp4_block_scaled_gemm(
        a_130, w_130_pkg, bias=b_48, quantize_a_to_mxfp4=True, return_telemetry=True
    )
    a_130_pkg = pack_mxfp4_e2m1_ue8m0(a_130)
    y_w4a4_ref = F.linear(unpack_mxfp4_e2m1_ue8m0(a_130_pkg), unpack_mxfp4_e2m1_ue8m0(w_130_pkg), b_48)
    assert float((y_w4a4 - y_w4a4_ref).abs().max().item()) < 1e-4
    assert tel_w4a4["mode"] == "W4A4_MXFP4"

    # W4A4 via pre-packed PackedMXFP4Tensor A
    y_w4a4_pre = triton_mxfp4_block_scaled_gemm(a_130_pkg, w_130_pkg, bias=b_48)
    assert float((y_w4a4_pre - y_w4a4_ref).abs().max().item()) < 1e-4

    # W4A16 on 3D prefill activation tensor (2, 8, 256)
    a_3d = torch.randn((2, 8, 256), generator=g)
    w_256_pkg = pack_mxfp4_e2m1_ue8m0(w_gauss)
    b_64 = torch.randn((64,), generator=g) * 0.02
    y_w4a16, tel_w4a16 = triton_mxfp4_block_scaled_gemm(
        a_3d, w_256_pkg, bias=b_64, quantize_a_to_mxfp4=False, return_telemetry=True
    )
    y_w4a16_ref = F.linear(a_3d, unpack_mxfp4_e2m1_ue8m0(w_256_pkg), b_64)
    assert y_w4a16.shape == (2, 8, 64)
    assert float((y_w4a16 - y_w4a16_ref).abs().max().item()) < 1e-4
    assert tel_w4a16["mode"] == "W4A16_MXFP4"
    assert tel_w4a16["mxfp4_bits_per_weight"] == 4.25


def test_4_blackwell_sm120a_sm121a_roofline_telemetry_ast_guards_and_lf() -> None:
    """Verify Blackwell sm_120a/sm_121a roofline telemetry, Triton AST int64 safety, error guards, and LF."""
    # (A) Prefill (M=2048) & Decode (M=1) Blackwell roofline telemetry
    tel_prefill = estimate_blackwell_fp4_tans_telemetry(
        m=2048, n=4096, k=4096, tans_bpw=0.35, a_is_mxfp4=True
    )
    assert tel_prefill["mxfp4_bits_per_weight"] == 4.25
    # Prefill total bytes include identical BF16 output write C -> 67.1 MB / 30.1 MB = 2.226x overall
    assert tel_prefill["hbm_reduction_vs_bf16_x"] > 2.2
    assert tel_prefill["tans_vs_e8_1bit_weight_hbm_x"] >= 2.5

    rtx = tel_prefill["blackwell_targets"]["sm_120a_rtx5090"]
    spark = tel_prefill["blackwell_targets"]["sm_121a_spark_gb10"]
    assert rtx["arch"] == "sm_120a" and rtx["hbm_bandwidth_gb_s"] == BLACKWELL_SPECS["sm_120a_rtx5090"]["hbm_bandwidth_gb_s"]
    assert rtx["peak_tflops"] == 3352.0
    assert spark["arch"] == "sm_121a" and spark["hbm_bandwidth_gb_s"] == BLACKWELL_SPECS["sm_121a_spark_gb10"]["hbm_bandwidth_gb_s"]
    assert spark["peak_tflops"] == 1000.0
    assert rtx["est_mxfp4_gemm_us"] > 0.0
    assert spark["est_mxfp4_gemm_us"] > rtx["est_mxfp4_gemm_us"]
    assert rtx["est_tans_e8_b1_gemv_us"] < rtx["est_e8_1bit_b1_gemv_us"]
    assert spark["est_tans_e8_b1_gemv_us"] < spark["est_e8_1bit_b1_gemv_us"]

    tel_dec = estimate_blackwell_fp4_tans_telemetry(m=1, n=4096, k=4096, tans_bpw=0.35, a_is_mxfp4=True)
    # Decode M=1 is weight-dominated -> 16 b/w / 4.25 b/w = ~3.76x HBM reduction!
    assert tel_dec["hbm_reduction_vs_bf16_x"] > 3.7
    assert tel_dec["blackwell_targets"]["sm_120a_rtx5090"]["regime"] == "memory_bound"
    assert tel_dec["blackwell_targets"]["sm_121a_spark_gb10"]["regime"] == "memory_bound"

    # (B) Input validation guards for MXFP4 pack & GEMM
    with pytest.raises(ValueError, match="2D"):
        pack_mxfp4_e2m1_ue8m0(torch.randn(32))
    with pytest.raises(ValueError, match="scale_rounding"):
        pack_mxfp4_e2m1_ue8m0(torch.randn(4, 32), scale_rounding="bogus")
    bad_nan = torch.zeros((4, 32))
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        pack_mxfp4_e2m1_ue8m0(bad_nan)
    bad_inf = torch.zeros((4, 32))
    bad_inf[0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        pack_mxfp4_e2m1_ue8m0(bad_inf)

    wp = pack_mxfp4_e2m1_ue8m0(torch.randn(16, 64))
    with pytest.raises(ValueError, match="2D"):
        triton_mxfp4_block_scaled_gemm(torch.randn(64), wp)
    with pytest.raises(ValueError, match="inner dim"):
        triton_mxfp4_block_scaled_gemm(torch.randn(4, 32), wp)
    with pytest.raises(ValueError, match="bias shape"):
        triton_mxfp4_block_scaled_gemm(torch.randn(4, 64), wp, bias=torch.randn(8))

    # (C) Static AST inspection of @triton.jit kernels (int64 pointer safety, zero HELIX_* env leaks, strict LF!)
    repo = Path(__file__).resolve().parents[1]
    mod_path = repo / "qwen_learning" / "fp4_blackwell_tcgen05_kernels.py"
    test_path = Path(__file__).resolve()

    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    triton_kernels: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    triton_kernels[node.name] = node
    assert "_triton_fused_tans_e8_gemv_impl" in triton_kernels
    assert "_triton_mxfp4_block_scaled_gemm_impl" in triton_kernels
    for kname, knode in triton_kernels.items():
        ksrc = ast.get_source_segment(src, knode) or ""
        assert "tl.int64" in ksrc, f"{kname} must enforce int64 pointer arithmetic"

    assert re.findall(r"HELIX_[A-Z0-9_]+", src) == []

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CR bytes (must be strict LF)"
        assert raw.endswith(b"\n"), f"{p.name} must end with trailing LF"
