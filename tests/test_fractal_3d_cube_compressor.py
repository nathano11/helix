"""Tests for Wave 19A: 3D Cross-(Layer x Expert) Fractal Self-Similar Tile Compressor."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from qwen_learning.fractal_3d_cube_compressor import (
    BitstreamIntegrityError,
    D4_NAMES,
    D4_ORDER,
    Fractal3DConfig,
    Fractal3DCubeCompressor,
    TILE_ELEMS,
    TILE_SIZE,
    VERSION,
    _decode_tile_metadata,
    apply_d4_tile,
    benchmark_fractal_3d_cube_compressor,
    d4_cayley_table,
    d4_compose,
    d4_inverse,
    d4_matrix,
    d4_permutation_table,
    make_iid_white_noise_3d_cube,
    make_synthetic_3d_moe_cube,
    project_fractal_3d_model_budgets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "fractal_3d_cube_compressor.py"
TEST_PATH = REPO_ROOT / "tests" / "test_fractal_3d_cube_compressor.py"


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().to(torch.float32).reshape(1, -1),
            b.detach().to(torch.float32).reshape(1, -1),
        ).item()
    )


def test_lazy_torch_import_and_pure_python_projection() -> None:
    """Importing fractal_3d_cube_compressor and running D_4 + budget projections must NOT import torch or scipy."""
    code = (
        "import sys; "
        "import qwen_learning.fractal_3d_cube_compressor as m; "
        "tbl = m.d4_cayley_table(); "
        "assert tbl.shape == (8, 8); "
        "proj = m.project_fractal_3d_model_budgets(moe_fractal_bpw=0.10773, moe_asymptotic_tile_bpw=0.09455); "
        "assert proj['models']['Kimi-K3.1-Pro-2.94T']['under_50_gib'] is True; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "print(m.VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert VERSION in proc.stdout


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both deliverable files must use strict LF (zero CR) and introduce zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (MODULE_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env tokens in {path}"


def test_d4_dihedral_group_orthogonality_involution_and_closure() -> None:
    """Verify all 8 D_4 dihedral symmetries: exact O(64) orthogonality, group closure, associativity & involutions."""
    assert D4_ORDER == 8
    assert len(D4_NAMES) == 8

    perms = d4_permutation_table(TILE_SIZE)
    assert perms.shape == (D4_ORDER, TILE_ELEMS)
    mats = [d4_matrix(g, TILE_SIZE) for g in range(D4_ORDER)]
    eye = np.eye(TILE_ELEMS, dtype=np.float64)

    # 1. Exact orthogonality & distinctness of all 8 symmetries
    for g, p_mat in enumerate(mats):
        assert np.linalg.norm(p_mat.T @ p_mat - eye) == 0.0
        assert np.linalg.norm(p_mat @ p_mat.T - eye) == 0.0
        assert abs(abs(float(np.linalg.det(p_mat))) - 1.0) < 1e-12
        for h in range(g + 1, D4_ORDER):
            assert not np.array_equal(p_mat, mats[h]), f"Duplicate D_4 matrices for ops {g} and {h}"

    # 2. Exact parity between matrix, permutation gather, NumPy apply_d4_tile, and PyTorch apply_d4_tile
    rng = np.random.default_rng(1234)
    tile_np = rng.standard_normal((TILE_SIZE, TILE_SIZE)).astype(np.float64)
    tile_np2 = rng.standard_normal((TILE_SIZE, TILE_SIZE)).astype(np.float64)
    tile_t = torch.from_numpy(tile_np.copy())

    inner_ref = float(np.sum(tile_np * tile_np2))
    norm_ref = float(np.linalg.norm(tile_np))
    for g in range(D4_ORDER):
        via_mat = (mats[g] @ tile_np.reshape(-1)).reshape(TILE_SIZE, TILE_SIZE)
        via_perm = tile_np.reshape(-1)[perms[g]].reshape(TILE_SIZE, TILE_SIZE)
        via_np = apply_d4_tile(tile_np, g)
        via_torch = apply_d4_tile(tile_t, g).numpy()
        assert np.array_equal(via_mat, via_perm)
        assert np.array_equal(via_mat, via_np)
        assert np.array_equal(via_mat, via_torch)
        # Exact isometry (norm & inner product preservation)
        assert abs(float(np.linalg.norm(via_np)) - norm_ref) < 1e-12
        assert abs(float(np.sum(via_np * apply_d4_tile(tile_np2, g))) - inner_ref) < 1e-12

    # 3. Exact group closure (all 64 compositions) & Cayley table
    cayley = d4_cayley_table()
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            c = d4_compose(a, b)
            assert int(cayley[a, b]) == c
            assert np.array_equal(mats[a] @ mats[b], mats[c])
            composed_tile = apply_d4_tile(apply_d4_tile(tile_np, b), a)
            assert np.array_equal(composed_tile, apply_d4_tile(tile_np, c))

    # 4. Exact associativity across all 512 triples
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            for c in range(D4_ORDER):
                assert d4_compose(d4_compose(a, b), c) == d4_compose(a, d4_compose(b, c))

    # 5. Exact inverses & involutions
    for g in range(D4_ORDER):
        inv_g = d4_inverse(g)
        assert d4_compose(g, inv_g) == 0
        assert d4_compose(inv_g, g) == 0
        assert np.array_equal(apply_d4_tile(apply_d4_tile(tile_np, g), inv_g), tile_np)

    # All 4 reflections (4, 5, 6, 7) and r180 (2) are exact involutions; r90 (1) and r270 (3) have order 4
    for refl in (2, 4, 5, 6, 7):
        assert d4_compose(refl, refl) == 0
        assert d4_inverse(refl) == refl
    assert d4_compose(1, 3) == 0
    assert d4_compose(1, d4_compose(1, d4_compose(1, 1))) == 0


def test_fractal_3d_cube_hits_sub_0p15_bpw_and_high_cosine() -> None:
    """Correlated 3D MoE cube (L=8, E=32, 64, 64) hits <= 0.15 b/w (>= 100x vs BF16) at >= 0.985 cosine."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=8, num_experts=32, out_features=64, in_features=64, seed=2026
    )

    indep_pkg = Fractal3DCubeCompressor.compress_independent_e8_tans_baseline(
        cube, target_cosine=0.987, backend="cpu", seed=2026
    )
    cfg = Fractal3DConfig(atlas_size=32, target_cosine=0.987, backend="cpu", seed=2026)
    pkg, rep = Fractal3DCubeCompressor.compress(cube, config=cfg)
    recon = Fractal3DCubeCompressor.decompress(pkg, verify_checksum=True, backend="cpu")

    cos = _cosine(cube, recon)
    gain = indep_pkg.effective_bits_per_weight / pkg.effective_bits_per_weight

    assert pkg.fractal_used is True
    assert pkg.fallback_reason is None
    assert pkg.effective_bits_per_weight <= 0.15, f"bpw={pkg.effective_bits_per_weight}"
    assert pkg.compression_vs_bf16_x >= 100.0, f"comp={pkg.compression_vs_bf16_x}"
    assert cos >= 0.985, f"cos={cos}"
    assert gain >= 20.0, f"gain={gain}x vs independent E8+tANS"
    assert min(pkg.d4_histogram) > 0, f"All 8 D_4 symmetries should be used, got {pkg.d4_histogram}"
    assert pkg.sparse_tile_count > 0, "Sparse high-energy residual path should activate on outlier spikes"
    assert cos > rep["fractal_only_cosine"], "Sparse E8+tANS residuals must strictly lift cosine"

    # Strict contractivity check: every tile scale satisfies |s| <= contraction_max < 1.0
    _, _, scale_3d = _decode_tile_metadata(pkg, backend="cpu")
    assert float(np.max(np.abs(scale_3d))) <= pkg.contraction_max + 1e-6
    assert pkg.contraction_max < 1.0


def test_exact_bitstream_byte_accounting_and_zero_decode_drift() -> None:
    """Every byte is accounted for identically and repeated encode/decode has exact 0.0 drift."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=4, num_experts=16, out_features=64, in_features=64, seed=77
    )

    for mode in ("predictive", "direct", "auto"):
        cfg = Fractal3DConfig(atlas_size=32, coding_mode=mode, target_cosine=0.986, backend="cpu", seed=77)
        pkg1, rep1 = Fractal3DCubeCompressor.compress(cube, config=cfg)
        pkg2, _ = Fractal3DCubeCompressor.compress(cube, config=cfg)

        assert rep1["byte_accounting_exact"] is True
        comp_sum = (
            pkg1.header_bytes
            + pkg1.atlas_bytes
            + pkg1.slice_gain_bytes
            + pkg1.anchor_bytes
            + pkg1.index_stream_bytes
            + pkg1.sym_scale_stream_bytes
            + pkg1.sparse_coord_bytes
            + pkg1.sparse_residual_bytes
            + pkg1.fallback_bytes
        )
        assert comp_sum == pkg1.total_bytes
        assert pkg1.effective_bits_per_weight == pytest.approx(
            (8.0 * float(pkg1.total_bytes)) / float(pkg1.total_weights), rel=1e-9
        )
        assert pkg1.checksum_sha256 == pkg2.checksum_sha256
        assert pkg1.total_bytes == pkg2.total_bytes

        dec1 = Fractal3DCubeCompressor.decompress(pkg1, verify_checksum=True, backend="cpu")
        dec2 = Fractal3DCubeCompressor.decompress(pkg1, verify_checksum=True, backend="cpu")
        assert float((dec1 - dec2).abs().max().item()) == 0.0
        assert _cosine(cube, dec1) >= 0.985


def test_5d_projection_cube_and_non_mult8_padding_roundtrip() -> None:
    """5D (L, E, P, M, N) multi-projection cubes with non-multiple-of-8 (M, N) compress & unpad cleanly."""
    cube_4d = make_synthetic_3d_moe_cube(
        num_layers=2, num_experts=24, out_features=28, in_features=36, seed=314
    )
    cube_5d = cube_4d.reshape(2, 8, 3, 28, 36).contiguous()

    cfg = Fractal3DConfig(atlas_size=24, target_cosine=0.986, backend="cpu", seed=314)
    pkg, rep = Fractal3DCubeCompressor.compress(cube_5d, config=cfg)
    recon = Fractal3DCubeCompressor.decompress(pkg, verify_checksum=True, backend="cpu")

    assert tuple(recon.shape) == (2, 8, 3, 28, 36)
    assert pkg.fractal_used is True
    assert rep["byte_accounting_exact"] is True
    assert _cosine(cube_5d, recon) >= 0.985
    recon2 = Fractal3DCubeCompressor.decompress(pkg, verify_checksum=True, backend="cpu")
    assert float((recon - recon2).abs().max().item()) == 0.0


def test_whole_model_kimi_and_qwen4_budget_projections() -> None:
    """Verify whole-model Kimi-K3.1-Pro (2.94T) < 50 GiB and Qwen4-35B-A3B projections from measured rates."""
    proj = project_fractal_3d_model_budgets(
        moe_fractal_bpw=0.10773,
        moe_asymptotic_tile_bpw=0.09455,
    )
    kimi = proj["models"]["Kimi-K3.1-Pro-2.94T"]
    qwen4 = proj["models"]["Qwen4-35B-A3B"]
    qwen4_ple = proj["models"]["Qwen4-35B-A3B-with-PLE"]

    assert kimi["total_params_b"] == pytest.approx(2940.0)
    assert kimi["total_serialized_gib"] < 50.0
    assert kimi["asymptotic_serialized_gib"] < kimi["total_serialized_gib"]
    assert kimi["under_50_gib"] is True
    assert kimi["fits_single_spark_128gb"] is True
    assert kimi["compression_vs_bf16_x"] >= 100.0

    # Verify breakdown sums to total_serialized_gib (within rounding)
    b = kimi["breakdown_gib"]
    bd_sum = b["moe_fractal_3d_gib"] + b["dense_attn_gib"] + b["embed_lm_head_gib"] + b["ple_gib"] + b["manifest_overhead_gib"]
    assert bd_sum == pytest.approx(kimi["total_serialized_gib"], abs=0.01)

    assert qwen4["total_serialized_gib"] < 1.0
    assert qwen4["rtx_5090_32gb_copies_simultaneous"] >= 30
    assert qwen4_ple["total_serialized_gib"] < 3.0
    assert qwen4_ple["rtx_5090_32gb_copies_simultaneous"] >= 10

    # Higher measured bit rate strictly increases projected footprint
    proj_hi = project_fractal_3d_model_budgets(moe_fractal_bpw=0.20)
    assert proj_hi["models"]["Kimi-K3.1-Pro-2.94T"]["total_serialized_gib"] > kimi["total_serialized_gib"]


def test_fail_closed_iid_white_noise_negative_control() -> None:
    """On i.i.d. white noise (zero self-similarity), compressor must fail closed honestly."""
    iid_cube = make_iid_white_noise_3d_cube(
        num_layers=4, num_experts=16, out_features=64, in_features=64, seed=999
    )
    cfg = Fractal3DConfig(atlas_size=32, target_cosine=0.987, min_atlas_match_cosine=0.72, backend="cpu", seed=999)
    pkg, rep = Fractal3DCubeCompressor.compress(iid_cube, config=cfg)

    assert pkg.fractal_used is False
    assert pkg.coding_mode == "independent_fallback"
    assert pkg.fallback_reason == "low_atlas_match_cosine"
    assert pkg.mean_atlas_match_cosine < 0.72
    assert pkg.effective_bits_per_weight > 0.50, "Must never claim fake sub-0.2 b/w on i.i.d. noise"
    assert rep["byte_accounting_exact"] is True

    recon1 = Fractal3DCubeCompressor.decompress(pkg, verify_checksum=True, backend="cpu")
    recon2 = Fractal3DCubeCompressor.decompress(pkg, verify_checksum=True, backend="cpu")
    assert float((recon1 - recon2).abs().max().item()) == 0.0
    assert _cosine(iid_cube, recon1) >= 0.985


def test_fail_closed_tampered_checksum_and_payload_corruption() -> None:
    """Mutating checksum or any serialized payload byte must raise BitstreamIntegrityError."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=4, num_experts=16, out_features=64, in_features=64, seed=55
    )
    cfg = Fractal3DConfig(atlas_size=32, target_cosine=0.987, backend="cpu", seed=55)
    pkg, _ = Fractal3DCubeCompressor.compress(cube, config=cfg)
    assert pkg.verify_checksum(raise_on_error=False) is True
    assert pkg.sparse_tile_indices is not None
    assert pkg.sparse_residual_pkg is not None

    def _assert_tamper_detected(mutated: object) -> None:
        assert mutated.verify_checksum(raise_on_error=False) is False  # type: ignore[attr-defined]
        with pytest.raises(BitstreamIntegrityError):
            Fractal3DCubeCompressor.decompress(mutated, verify_checksum=True, backend="cpu")  # type: ignore[arg-type]

    # 1. Tamper stored SHA-256 digest
    p_sha = copy.deepcopy(pkg)
    p_sha.checksum_sha256 = "0" * 64
    _assert_tamper_detected(p_sha)

    # 2. Flip 1 bit in tANS index bitstream
    p_idx = copy.deepcopy(pkg)
    p_idx.idx_tans_stream.bitstream_i32[0] = int(p_idx.idx_tans_stream.bitstream_i32[0].item()) ^ 1
    _assert_tamper_detected(p_idx)

    # 3. Flip 1 bit in tANS (D_4, scale) bitstream
    p_ss = copy.deepcopy(pkg)
    p_ss.sym_scale_tans_stream.bitstream_i32[0] = int(p_ss.sym_scale_tans_stream.bitstream_i32[0].item()) ^ 1
    _assert_tamper_detected(p_ss)

    # 4. Flip 1 bit in E8+tANS Domain Atlas bitstream
    p_at = copy.deepcopy(pkg)
    p_at.atlas_pkg.shared_tans_stream.bitstream_i32[0] = (
        int(p_at.atlas_pkg.shared_tans_stream.bitstream_i32[0].item()) ^ 1
    )
    _assert_tamper_detected(p_at)

    # 5. Tamper fp16 slice gain
    p_sg = copy.deepcopy(pkg)
    assert p_sg.slice_gains_f16 is not None
    p_sg.slice_gains_f16[0] = np.float16(float(p_sg.slice_gains_f16[0]) + 0.25)
    _assert_tamper_detected(p_sg)

    # 6. Tamper sparse residual coordinate
    p_sc = copy.deepcopy(pkg)
    assert p_sc.sparse_tile_indices is not None
    p_sc.sparse_tile_indices[0] = p_sc.sparse_tile_indices[0] ^ np.uint16(1)
    _assert_tamper_detected(p_sc)

    # 7. Flip 1 bit in sparse residual E8+tANS bitstream
    p_sr = copy.deepcopy(pkg)
    assert p_sr.sparse_residual_pkg is not None
    p_sr.sparse_residual_pkg.shared_tans_stream.bitstream_i32[0] = (
        int(p_sr.sparse_residual_pkg.shared_tans_stream.bitstream_i32[0].item()) ^ 1
    )
    _assert_tamper_detected(p_sr)

    # 8. Flip 1 bit in i.i.d. fallback E8+tANS bitstream
    iid_cube = make_iid_white_noise_3d_cube(num_layers=2, num_experts=8, out_features=32, in_features=32, seed=56)
    fb_pkg, _ = Fractal3DCubeCompressor.compress(iid_cube, config=cfg)
    assert fb_pkg.fractal_used is False
    assert fb_pkg.fallback_e8_pkg is not None
    fb_pkg.fallback_e8_pkg.shared_tans_stream.bitstream_i32[0] = (
        int(fb_pkg.fallback_e8_pkg.shared_tans_stream.bitstream_i32[0].item()) ^ 1
    )
    _assert_tamper_detected(fb_pkg)


def test_benchmark_fractal_3d_cube_compressor_end_to_end() -> None:
    """End-to-end falsifiable Wave 19A benchmark passes every single acceptance gate."""
    res = benchmark_fractal_3d_cube_compressor(
        num_layers=8,
        num_experts=32,
        out_features=64,
        in_features=64,
        seed=2026,
    )
    gates = res["gates"]
    assert gates["bpw_le_0p15"] is True
    assert gates["compression_ge_100x_vs_bf16"] is True
    assert gates["cosine_ge_0p985"] is True
    assert gates["zero_decode_drift"] is True
    assert gates["byte_accounting_exact"] is True
    assert gates["kimi_2p94t_under_50_gib"] is True
    assert gates["iid_white_noise_failed_closed"] is True

    frac = res["fractal_3d_cube"]
    assert frac["effective_bits_per_weight"] <= 0.15
    assert frac["compression_vs_bf16_x"] >= 100.0
    assert frac["reconstruction_cosine"] >= 0.985
    assert frac["max_decode_drift"] == 0.0
    assert frac["compression_gain_vs_independent_x"] >= 20.0
    assert res["whole_model_projections"]["models"]["Kimi-K3.1-Pro-2.94T"]["total_serialized_gib"] < 50.0
    assert res["negative_control_iid_white_noise"]["fractal_used"] is False
    assert res["negative_control_iid_white_noise"]["fallback_reason"] == "low_atlas_match_cosine"
