"""Tests for Wave 16B: Trellis-Coded E8 Vector Quantization (Viterbi TCQ over E8 Coset Partitions)."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.e8_lattice_compressor import is_valid_e8_point
from qwen_learning.non_uniform_trellis_e8_vq import (
    E8TrellisQuantizer,
    PackedE8TrellisWeight,
    VERSION,
    benchmark_trellis_e8_vq,
    build_e8_coset_partition,
    decode_e8_trellis,
    make_structured_heavy_tailed_llm_weight,
    measure_pure_high_rate_granular_gain,
    rank_e8_ball36,
    standalone_e8_voronoi_3bit,
    unrank_e8_ball36,
    viterbi_encode_e8_trellis,
    viterbi_encode_e8_trellis_hessian,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_torch_import() -> None:
    """Importing non_uniform_trellis_e8_vq must NOT eagerly import torch or scipy."""
    code = (
        "import sys; "
        "import qwen_learning.non_uniform_trellis_e8_vq as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "print(m.VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert VERSION in proc.stdout


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """New Wave 16B files must use strict LF line endings and zero unregistered env tokens."""
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")
    for rel in (
        "qwen_learning/non_uniform_trellis_e8_vq.py",
        "tests/test_non_uniform_trellis_e8_vq.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        text = raw.decode("utf-8")
        assert token_re.findall(text) == [], f"Unexpected env token in {rel}: {token_re.findall(text)}"


def test_ungerboeck_coset_minimum_distance_expansion() -> None:
    """Verify strict Ungerboeck intra-subset distance expansion (d_min_subset > d_min_full) and butterfly LUTs."""
    # 1. Exact algebraic E8 / (R * E8) 16-coset partition
    p16 = build_e8_coset_partition("e8_re8_16")
    assert p16.num_cosets == 16
    assert p16.num_ungerboeck_families == 4
    assert p16.d_min_full == pytest.approx(2.0 ** 0.5, abs=1e-5)
    assert p16.d_min_subset_min == pytest.approx(2.0, abs=1e-5)
    assert p16.d_min_subset_min > p16.d_min_full
    assert p16.distance_expansion_db == pytest.approx(3.0103, abs=1e-3)
    assert bool(is_valid_e8_point(p16.coset_leaders).all().item())

    # 2. Explicit 4-subset Ungerboeck E8 shell partition (D_0, D_1, D_2, D_3) with 3-level chain
    p4 = build_e8_coset_partition("ungerboeck_4coset")
    assert p4.num_cosets == 4
    assert p4.subsets_lut is not None
    assert tuple(p4.subsets_lut.shape) == (4, 128, 8)
    assert p4.d_min_full == pytest.approx(0.5 ** 0.5, abs=1e-5)
    assert p4.d_min_superset == pytest.approx(1.0, abs=1e-5)
    assert p4.d_min_subset_min == pytest.approx(2.0 ** 0.5, abs=1e-5)
    assert p4.d_min_subset_min > p4.d_min_superset > p4.d_min_full
    assert p4.distance_expansion_db == pytest.approx(6.0206, abs=1e-3)

    # 3. Verify exact Ungerboeck butterfly property for both S=8 and S=16 rate-1/2 trellises
    for s_cnt in (8, 16):
        q4 = E8TrellisQuantizer(num_states=s_cnt, trellis_mode="ungerboeck_4coset_lut")
        assert tuple(q4.next_state_lut.shape) == (s_cnt, 2)
        assert tuple(q4.branch_coset_lut.shape) == (s_cnt, 2)
        for s in range(s_cnt):
            out_pair = set(q4.branch_coset_lut[s].tolist())
            assert out_pair in ({0, 2}, {1, 3}), f"Bad outgoing butterfly at S={s_cnt}, s={s}: {out_pair}"
            in_pair = set(q4.pred_coset_lut[s].tolist())
            assert in_pair in ({0, 2}, {1, 3}), f"Bad incoming butterfly at S={s_cnt}, s={s}: {in_pair}"


def test_e8_ball36_pyramidal_bijection_roundtrip() -> None:
    """Verify exact bijective 23-bit pyramidal ranking/unranking of E8 ball ||u||^2 <= 36 (0.0 drift)."""
    from qwen_learning.e8_lattice_compressor import quantize_e8

    gen = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn((2048, 8), generator=gen, dtype=torch.float32) * 1.6
    u = quantize_e8(x, backend="pytorch")
    while bool((u.pow(2).sum(dim=-1) > 36.05).any().item()):
        over = u.pow(2).sum(dim=-1) > 36.05
        x[over] *= 0.85
        u[over] = quantize_e8(x[over], backend="pytorch")

    idx = rank_e8_ball36(u)
    assert int(idx.min().item()) >= 0
    assert int(idx.max().item()) < 7_659_601 < (1 << 23)
    u_rec = unrank_e8_ball36(idx)
    assert float((u - u_rec).abs().max().item()) == 0.0
    assert bool(is_valid_e8_point(u_rec).all().item())

    # Verify exact integer/half-integer boundary indices
    boundary = torch.tensor([0, 1, 3_852_880, 3_852_881, 3_852_882, 7_659_600], dtype=torch.int64)
    u_b = unrank_e8_ball36(boundary)
    assert bool(is_valid_e8_point(u_b).all().item())
    assert torch.equal(rank_e8_ball36(u_b), boundary)


@pytest.mark.parametrize("num_states", [8, 16])
def test_exact_rate_parity_and_shaping_gain_gaussian_and_structured(num_states: int) -> None:
    """TCQ beats standalone E8 by >= +1.0 dB (>= 20% MSE cut) at exact rate parity on Gaussian & LLM weights."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    w_gauss = torch.randn((32, 256), generator=gen, dtype=torch.float32)
    w_llm = make_structured_heavy_tailed_llm_weight(rows=32, cols=256, seed=2026)

    q = E8TrellisQuantizer(num_states=num_states, trellis_mode="e8_re8_ball24")
    for label, w_mat in (("gaussian", w_gauss), ("structured_llm", w_llm)):
        w_e8, e8_meta = standalone_e8_voronoi_3bit(w_mat, use_hadamard=True, seed=2026)
        pkg = viterbi_encode_e8_trellis(w_mat, quantizer=q, use_hadamard=True, seed=2026)
        w_par = decode_e8_trellis(pkg, quantizer=q, sequential_lut=False)
        w_par_repeat = decode_e8_trellis(pkg, quantizer=q, sequential_lut=False)
        w_seq = decode_e8_trellis(pkg, quantizer=q, sequential_lut=True)

        # Bit-exact deterministic decode and O(1) LUT parity
        assert float((w_par - w_par_repeat).abs().max().item()) == 0.0
        assert float((w_par - w_seq).abs().max().item()) == 0.0

        # Exact bit-rate parity (zero extra bits/block!)
        assert pkg.effective_bits_per_weight <= e8_meta["effective_bits_per_weight"] + 0.01
        assert abs(pkg.effective_bits_per_weight - e8_meta["effective_bits_per_weight"]) == 0.0
        assert pkg.total_bytes == e8_meta["total_bytes"]

        # Genuine Shannon-bound shaping + granular gain (>= +1.0 dB / >= 20% MSE cut)
        sig_p = float(w_mat.pow(2).mean().item())
        mse_e8 = float((w_mat - w_e8).pow(2).mean().item())
        mse_tcq = float((w_mat - w_par).pow(2).mean().item())
        snr_gain_db = 10.0 * torch.log10(torch.tensor(mse_e8 / mse_tcq)).item()
        mse_cut_pct = (1.0 - mse_tcq / mse_e8) * 100.0
        assert snr_gain_db >= 1.0, f"S={num_states} {label}: snr_gain_db={snr_gain_db:.3f} < 1.0 dB"
        assert mse_cut_pct >= 20.0, f"S={num_states} {label}: mse_cut_pct={mse_cut_pct:.2f}% < 20%"
        assert sig_p > 0.0


def test_pure_high_rate_granular_packing_gain_beats_e8_and_leech24() -> None:
    """Verify pure equal-det granular packing gain of E8/(R*E8) trellis strictly beats E8 and Lambda_24."""
    g8 = measure_pure_high_rate_granular_gain(num_states=8, seed=123)
    g16 = measure_pure_high_rate_granular_gain(num_states=16, seed=123)
    assert g8["granular_gain_over_e8_db"] >= 0.35
    assert g16["granular_gain_over_e8_db"] >= 0.42
    assert g16["granular_gain_over_e8_db"] > g8["granular_gain_over_e8_db"]
    assert g16["beats_leech24_granular"] is True


def test_explicit_4coset_ungerboeck_lut_mode_and_non_mult8_shapes() -> None:
    """Verify explicit 4-coset D_0..D_3 O(1) LUT mode, non-multiple-of-8 padding, and zero rows."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    w_odd = torch.randn((12, 30), generator=gen, dtype=torch.float32)
    w_odd[-1].zero_()

    for s_cnt in (8, 16):
        q4 = E8TrellisQuantizer(num_states=s_cnt, trellis_mode="ungerboeck_4coset_lut")
        pkg = viterbi_encode_e8_trellis(w_odd, quantizer=q4, use_hadamard=True, seed=77)
        assert pkg.bits_per_block == 8
        assert tuple(pkg.packed_codes.shape) == (12, 4)
        w_par = decode_e8_trellis(pkg, quantizer=q4, sequential_lut=False)
        w_seq = decode_e8_trellis(pkg, quantizer=q4, sequential_lut=True)
        assert tuple(w_par.shape) == (12, 30)
        assert float((w_par - w_seq).abs().max().item()) == 0.0
        assert float(w_par[-1].abs().max().item()) == 0.0

    # Also verify ball-24 mode handles non-multiple-of-8 widths & zero rows cleanly
    q16 = E8TrellisQuantizer(num_states=16, trellis_mode="e8_re8_ball24")
    pkg24 = viterbi_encode_e8_trellis(w_odd, quantizer=q16, use_hadamard=True, seed=77)
    w24_par = decode_e8_trellis(pkg24, quantizer=q16, sequential_lut=False)
    w24_seq = decode_e8_trellis(pkg24, quantizer=q16, sequential_lut=True)
    assert tuple(w24_par.shape) == (12, 30)
    assert float((w24_par - w24_seq).abs().max().item()) == 0.0
    assert float(w24_par[-1].abs().max().item()) == 0.0


def test_hessian_weighted_tcq_diagonal_and_full_block8() -> None:
    """Hessian-weighted TCQ strictly reduces diagonal & full block-8 SPD Hessian distortion."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    m_rows, n_cols = 16, 128
    t_blocks = n_cols // 8
    w = torch.randn((m_rows, n_cols), generator=gen, dtype=torch.float32)
    q = E8TrellisQuantizer(num_states=16, trellis_mode="e8_re8_ball24")

    # 1. Diagonal Hessian (50x / 25x outlier channels)
    h_diag = torch.ones((n_cols,), dtype=torch.float32)
    h_diag[0::8] = 50.0
    h_diag[1::8] = 25.0

    pkg_unw = viterbi_encode_e8_trellis(w, quantizer=q, use_hadamard=False)
    pkg_diag = viterbi_encode_e8_trellis_hessian(w, h_diag, quantizer=q, use_hadamard=False)
    w_unw = decode_e8_trellis(pkg_unw, quantizer=q)
    w_diag = decode_e8_trellis(pkg_diag, quantizer=q)
    assert float((w_diag - decode_e8_trellis(pkg_diag, quantizer=q, sequential_lut=True)).abs().max().item()) == 0.0

    err_unw_d = float(((w - w_unw).pow(2) * h_diag.unsqueeze(0)).mean().item())
    err_hw_d = float(((w - w_diag).pow(2) * h_diag.unsqueeze(0)).mean().item())
    assert err_hw_d < 0.65 * err_unw_d, f"Diagonal Hessian MSE cut too small: {err_hw_d} vs {err_unw_d}"

    # 2. Full per-block SPD 8x8 Hessian
    a_mat = torch.randn((t_blocks, 8, 8), generator=gen, dtype=torch.float32)
    h_blocks = torch.matmul(a_mat.transpose(-1, -2), a_mat) + 0.5 * torch.eye(8).unsqueeze(0)
    h_blocks[:, 0, 0] += 40.0
    pkg_full = viterbi_encode_e8_trellis_hessian(w, h_blocks, quantizer=q, use_hadamard=False)
    w_full = decode_e8_trellis(pkg_full, quantizer=q)

    d_unw = (w - w_unw).view(m_rows, t_blocks, 8)
    d_full = (w - w_full).view(m_rows, t_blocks, 8)
    err_unw_f = float(torch.einsum("mti,tij,mtj->mt", d_unw, h_blocks, d_unw).mean().item())
    err_hw_f = float(torch.einsum("mti,tij,mtj->mt", d_full, h_blocks, d_full).mean().item())
    assert err_hw_f < 0.85 * err_unw_f, f"Block-8 SPD Hessian MSE cut too small: {err_hw_f} vs {err_unw_f}"

    # 3. Block-8 FWHT Parseval-exact Hessian mode (use_hadamard=True)
    pkg_fwht_unw = viterbi_encode_e8_trellis(w, quantizer=q, use_hadamard=True, seed=42)
    pkg_fwht_h = viterbi_encode_e8_trellis_hessian(w, h_diag, quantizer=q, use_hadamard=True, seed=42)
    assert pkg_fwht_h.fwht_block_size == 8
    w_fwht_unw = decode_e8_trellis(pkg_fwht_unw, quantizer=q)
    w_fwht_h = decode_e8_trellis(pkg_fwht_h, quantizer=q)
    err_fwht_unw = float(((w - w_fwht_unw).pow(2) * h_diag.unsqueeze(0)).mean().item())
    err_fwht_h = float(((w - w_fwht_h).pow(2) * h_diag.unsqueeze(0)).mean().item())
    assert err_fwht_h < err_fwht_unw

    # 4. Shared (8, 8) and full (N, N) Hessian input formats accepted cleanly
    pkg_shared = viterbi_encode_e8_trellis_hessian(w, h_blocks[0], quantizer=q, use_hadamard=False)
    assert tuple(decode_e8_trellis(pkg_shared, quantizer=q).shape) == (m_rows, n_cols)
    h_nn = torch.diag(h_diag)
    pkg_nn = viterbi_encode_e8_trellis_hessian(w, h_nn, quantizer=q, use_hadamard=False)
    assert tuple(decode_e8_trellis(pkg_nn, quantizer=q).shape) == (m_rows, n_cols)


def test_benchmark_trellis_e8_vq_end_to_end() -> None:
    """End-to-end falsifiable benchmark passes every rate, SNR, MSE, drift, and negative-control gate."""
    report = benchmark_trellis_e8_vq(rows=32, cols=256, num_states=16, seed=2026)
    assert report["all_gates_passed"] is True
    assert report["ungerboeck_e8_re8_16"]["d_min_subset_min"] > report["ungerboeck_e8_re8_16"]["d_min_full"]
    assert (
        report["ungerboeck_4coset_shell"]["d_min_subset_min"]
        > report["ungerboeck_4coset_shell"]["d_min_superset"]
        > report["ungerboeck_4coset_shell"]["d_min_full"]
    )
    for key in ("gaussian", "structured_llm"):
        sub = report[key]
        assert sub["bits_per_weight_diff"] <= 0.01
        assert sub["snr_gain_db"] >= 1.0
        assert sub["mse_reduction_pct"] >= 20.0
        assert sub["max_decode_drift"] == 0.0
        assert sub["lut_parity_max_err"] == 0.0
    assert report["hessian_weighted_tcq"]["hessian_mse_reduction_pct"] >= 25.0
    assert report["high_rate_granular"]["beats_leech24_granular"] is True
    assert all(report["negative_controls"].values())


def test_fail_closed_negative_controls() -> None:
    """Fail-closed validation rejects invalid state counts, NaN/Inf weights, bad Hessians, and corrupt bitstreams."""
    # Invalid state counts
    for bad_s in (0, 1, 2, 4, 7, 12, 32, -8, True, "16"):
        with pytest.raises(ValueError):
            E8TrellisQuantizer(num_states=bad_s)  # type: ignore[arg-type]

    # Invalid trellis mode
    with pytest.raises(ValueError):
        E8TrellisQuantizer(num_states=16, trellis_mode="bogus_mode")

    q = E8TrellisQuantizer(num_states=16, trellis_mode="e8_re8_ball24")
    w = torch.randn((8, 32), dtype=torch.float32)

    # NaN / Inf / wrong-shape weights
    w_nan = w.clone()
    w_nan[0, 3] = float("nan")
    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis(w_nan, quantizer=q)

    w_inf = w.clone()
    w_inf[2, 1] = float("inf")
    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis(w_inf, quantizer=q)

    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis(torch.randn((32,)), quantizer=q)

    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis(torch.empty((0, 32)), quantizer=q)

    # Invalid Hessians (NaN, non-positive diagonal, indefinite 8x8, wrong shape)
    h_bad_nan = torch.ones((32,))
    h_bad_nan[5] = float("nan")
    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis_hessian(w, h_bad_nan, quantizer=q)

    h_bad_neg = torch.ones((32,))
    h_bad_neg[0] = -1.0
    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis_hessian(w, h_bad_neg, quantizer=q)

    h_indef = torch.eye(8)
    h_indef[0, 0] = -2.0
    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis_hessian(w, h_indef, quantizer=q)

    with pytest.raises(ValueError):
        viterbi_encode_e8_trellis_hessian(w, torch.ones((17,)), quantizer=q)

    # Corrupted bitstreams rejected by decode_e8_trellis
    pkg = viterbi_encode_e8_trellis(w, quantizer=q)

    # 1. Truncated bitstream length
    corrupt_trunc = PackedE8TrellisWeight(
        orig_shape=pkg.orig_shape,
        padded_in_features=pkg.padded_in_features,
        fwht_block_size=pkg.fwht_block_size,
        num_states=pkg.num_states,
        trellis_mode=pkg.trellis_mode,
        bits_per_block=pkg.bits_per_block,
        packed_codes=pkg.packed_codes[:, :-1, :].contiguous(),
        row_scales=pkg.row_scales,
        radial_alpha=pkg.radial_alpha,
        radial_power=pkg.radial_power,
        use_hadamard=pkg.use_hadamard,
        hadamard_seed=pkg.hadamard_seed,
        init_state=pkg.init_state,
    )
    with pytest.raises(ValueError):
        decode_e8_trellis(corrupt_trunc, quantizer=q)

    # 2. Wrong byte width (2 bytes instead of 3)
    corrupt_width = PackedE8TrellisWeight(
        orig_shape=pkg.orig_shape,
        padded_in_features=pkg.padded_in_features,
        fwht_block_size=pkg.fwht_block_size,
        num_states=pkg.num_states,
        trellis_mode=pkg.trellis_mode,
        bits_per_block=pkg.bits_per_block,
        packed_codes=pkg.packed_codes[:, :, :2].contiguous(),
        row_scales=pkg.row_scales,
        radial_alpha=pkg.radial_alpha,
        radial_power=pkg.radial_power,
        use_hadamard=pkg.use_hadamard,
        hadamard_seed=pkg.hadamard_seed,
        init_state=pkg.init_state,
    )
    with pytest.raises(ValueError):
        decode_e8_trellis(corrupt_width, quantizer=q)

    # 3. Out-of-range 23-bit pyramidal index (all 0xFF -> idx23 = 0x7FFFFF = 8,388,607 >= 7,659,601)
    bad_idx_codes = pkg.packed_codes.clone()
    bad_idx_codes[0, 0, :] = 0xFF
    corrupt_idx = PackedE8TrellisWeight(
        orig_shape=pkg.orig_shape,
        padded_in_features=pkg.padded_in_features,
        fwht_block_size=pkg.fwht_block_size,
        num_states=pkg.num_states,
        trellis_mode=pkg.trellis_mode,
        bits_per_block=pkg.bits_per_block,
        packed_codes=bad_idx_codes,
        row_scales=pkg.row_scales,
        radial_alpha=pkg.radial_alpha,
        radial_power=pkg.radial_power,
        use_hadamard=pkg.use_hadamard,
        hadamard_seed=pkg.hadamard_seed,
        init_state=pkg.init_state,
    )
    with pytest.raises(ValueError):
        decode_e8_trellis(corrupt_idx, quantizer=q)

    # 4. Invalid init_state and NaN row_scales and mismatched quantizer
    corrupt_state = PackedE8TrellisWeight(
        orig_shape=pkg.orig_shape,
        padded_in_features=pkg.padded_in_features,
        fwht_block_size=pkg.fwht_block_size,
        num_states=pkg.num_states,
        trellis_mode=pkg.trellis_mode,
        bits_per_block=pkg.bits_per_block,
        packed_codes=pkg.packed_codes,
        row_scales=pkg.row_scales,
        radial_alpha=pkg.radial_alpha,
        radial_power=pkg.radial_power,
        use_hadamard=pkg.use_hadamard,
        hadamard_seed=pkg.hadamard_seed,
        init_state=99,
    )
    with pytest.raises(ValueError):
        decode_e8_trellis(corrupt_state, quantizer=q)

    bad_scales = pkg.row_scales.clone()
    bad_scales[0] = float("nan")
    corrupt_scales = PackedE8TrellisWeight(
        orig_shape=pkg.orig_shape,
        padded_in_features=pkg.padded_in_features,
        fwht_block_size=pkg.fwht_block_size,
        num_states=pkg.num_states,
        trellis_mode=pkg.trellis_mode,
        bits_per_block=pkg.bits_per_block,
        packed_codes=pkg.packed_codes,
        row_scales=bad_scales,
        radial_alpha=pkg.radial_alpha,
        radial_power=pkg.radial_power,
        use_hadamard=pkg.use_hadamard,
        hadamard_seed=pkg.hadamard_seed,
        init_state=0,
    )
    with pytest.raises(ValueError):
        decode_e8_trellis(corrupt_scales, quantizer=q)

    q8 = E8TrellisQuantizer(num_states=8, trellis_mode="e8_re8_ball24")
    with pytest.raises(ValueError):
        decode_e8_trellis(pkg, quantizer=q8)
