"""Wave 5 Sprint 6A tests: Exact 24-D Leech Lattice Lambda_24 + SO(24) + 32-Way tANS Codec."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
import torch

from qwen_learning.e8_lattice_compressor import is_valid_leech24_point, quantize_leech24_golay
from qwen_learning.leech24_tans_codec import (
    PackedLeech24TANSWeight,
    _decode_higher_shell_leech24,
    _encode_higher_shell_leech24,
    _enforce_proper_so24,
    _pack_12bit_ids,
    _unpack_12bit_ids,
    benchmark_leech24_vs_e8_tans,
    compress_leech24_with_tans,
    decode_leech24_points_from_tans,
    decode_leech24_shell_symbols,
    decompress_leech24_with_tans,
    encode_leech24_shell1_points,
    fit_rd_leech24_shell_radii,
    fit_so24_lattice_alignment,
    pack_leech24_symbols_to_streams,
    quantize_leech24_rd,
    unpack_leech24_streams_to_symbols,
)


def test_1_exact_leech24_shell1_bijection_and_stream_packing() -> None:
    """Verify exact bijection over all Shell-1 orbits, 12-bit Golay packing, and LSB-dropped higher shells."""
    # 1. Exhaustively test ALL 1,104 Type-2 vectors (4^2 0^22)
    c2_all = torch.arange(1104, dtype=torch.int32)
    ot2 = torch.ones((1104,), dtype=torch.uint8)
    k2 = torch.ones((1104,), dtype=torch.uint8)
    v2 = decode_leech24_shell_symbols(ot2, k2, c2_all, dtype=torch.float32)
    assert bool(is_valid_leech24_point(v2).all().item())
    assert bool((v2.pow(2).sum(dim=-1) == 32.0).all().item())
    assert int(torch.unique(v2.to(torch.int64), dim=0).shape[0]) == 1104
    ot2_enc, c2_enc = encode_leech24_shell1_points(v2)
    assert torch.equal(ot2_enc, ot2) and torch.equal(c2_enc, c2_all)

    # 2. Test boundary + random Type-3 (0..97151) and Type-4 (0..98303) Shell-1 vectors
    rng = np.random.default_rng(202606)
    c3_ids = np.unique(np.concatenate(([0, 1, 127, 65535, 65536, 97151], rng.integers(0, 97152, size=512))))
    c3 = torch.from_numpy(c3_ids.astype(np.int32))
    ot3 = torch.full((c3.numel(),), 2, dtype=torch.uint8)
    v3 = decode_leech24_shell_symbols(ot3, torch.ones_like(ot3), c3, dtype=torch.float32)
    assert bool(is_valid_leech24_point(v3).all().item())
    assert bool((v3.pow(2).sum(dim=-1) == 32.0).all().item())
    ot3_enc, c3_enc = encode_leech24_shell1_points(v3)
    assert torch.equal(ot3_enc, ot3) and torch.equal(c3_enc, c3)

    c4_ids = np.unique(np.concatenate(([0, 23, 24, 65535, 65536, 98303], rng.integers(0, 98304, size=512))))
    c4 = torch.from_numpy(c4_ids.astype(np.int32))
    ot4 = torch.full((c4.numel(),), 3, dtype=torch.uint8)
    v4 = decode_leech24_shell_symbols(ot4, torch.ones_like(ot4), c4, dtype=torch.float32)
    assert bool(is_valid_leech24_point(v4).all().item())
    assert bool((v4.pow(2).sum(dim=-1) == 32.0).all().item())
    ot4_enc, c4_enc = encode_leech24_shell1_points(v4)
    assert torch.equal(ot4_enc, ot4) and torch.equal(c4_enc, c4)

    # 3. Stream pack / unpack round-trip across deadzone + all 3 orbits + all 3 shells
    ot_mix = torch.cat((torch.zeros((60,), dtype=torch.uint8), ot2[:200], ot3[:200], ot4[:200])).reshape(22, 30)
    sk_mix = torch.where(ot_mix == 0, torch.zeros_like(ot_mix), ((torch.arange(660).reshape(22, 30) % 3) + 1).to(torch.uint8))
    sc_mix = torch.cat((torch.zeros((60,), dtype=torch.int32), c2_all[:200], c3[:200], c4[:200])).reshape(22, 30)
    hdr, raw = pack_leech24_symbols_to_streams(ot_mix, sk_mix, sc_mix)
    ot_r, sk_r, sc_r = unpack_leech24_streams_to_symbols(hdr, raw)
    assert torch.equal(ot_r, ot_mix) and torch.equal(sk_r, sk_mix) and torch.equal(sc_r, sc_mix)

    # Corrupt raw byte length must fail loudly
    with pytest.raises(ValueError):
        unpack_leech24_streams_to_symbols(hdr, raw[:-1])

    # 4. Exact 12-bit Golay ID packing for odd & even counts
    for cnt in (0, 1, 2, 3, 17, 100):
        gids = rng.integers(0, 4096, size=cnt, dtype=np.int64)
        packed = _pack_12bit_ids(gids)
        assert int(packed.size) == (cnt * 12 + 7) // 8
        unpacked = _unpack_12bit_ids(packed, cnt)
        assert np.array_equal(unpacked, gids)

    # 5. Exact LSB-dropped ZigZag higher-shell round-trip on real Conway-Sloane Lambda_24 points (even + odd)
    g = torch.Generator(device="cpu").manual_seed(42)
    q_multi, _ = quantize_leech24_golay(torch.randn((256, 24), generator=g) * 3.0, top_k_candidates=32)
    hi_mask = q_multi.pow(2).sum(dim=-1) > 32.5
    q_hi = q_multi[hi_mask]
    assert int(q_hi.shape[0]) > 20
    assert bool(is_valid_leech24_point(q_hi).all().item())
    odd_hi, gid_hi, zz_hi = _encode_higher_shell_leech24(q_hi)
    q_hi_rec = _decode_higher_shell_leech24(odd_hi, gid_hi, zz_hi).to(torch.float32)
    assert torch.equal(q_hi_rec, q_hi)


def test_2_quantize_leech24_rd_and_so24_procrustes_alignment() -> None:
    """Verify exact Lambda_24 RD quantization + SO(24) Procrustes alignment & held-out overfit rejection."""
    g = torch.Generator(device="cpu").manual_seed(77)

    # 1. quantize_leech24_rd: 100% valid Lambda_24 points + monotone rate reduction as rd_lambda increases
    x_mix = torch.randn((512, 24), generator=g) * 0.4
    x_mix[:128] *= 4.0
    q0, m0 = quantize_leech24_rd(x_mix, shell_radii=(0.35, 0.65, 1.0), rd_lambda=0.0)
    q1, m1 = quantize_leech24_rd(x_mix, shell_radii=(0.35, 0.65, 1.0), rd_lambda=0.5)
    assert q0.shape == x_mix.shape and q1.shape == x_mix.shape
    assert bool(is_valid_leech24_point(m0["v_int"]).all().item())
    assert bool(is_valid_leech24_point(m1["v_int"]).all().item())
    act0 = float((m0["orbit_type"] > 0).float().mean().item())
    act1 = float((m1["orbit_type"] > 0).float().mean().item())
    assert act1 < act0, f"Positive rd_lambda must shrink active rate: {act1} vs {act0}"

    # 2. SO(24) Procrustes on rotated anisotropic 24-D blocks: accepts Q in SO(24), 1,152 B, positive SNR gain!
    q_true = _enforce_proper_so24(torch.randn((24, 24), generator=g)).to(torch.float32)
    spec = torch.randn((1024, 24), generator=g) * 0.10
    spec[:, :2] *= 10.0
    x_rot = spec @ q_true.t()
    q_fit, meta_rot = fit_so24_lattice_alignment(x_rot, shell_radii=(0.40, 0.70, 1.05), min_rel_gain=0.015)
    assert meta_rot["accepted"] is True
    assert meta_rot["so24_bytes_fp16"] == 1152
    assert abs(meta_rot["det"] - 1.0) < 1e-5
    assert meta_rot["ortho_err"] < 1e-5
    assert meta_rot["snr_gain_db"] > 0.3
    q64 = q_fit.to(torch.float64)
    assert float((q64.t() @ q64 - torch.eye(24, dtype=torch.float64)).abs().max().item()) < 1e-6

    # 3. SO(24) on pure isotropic Gaussian: held-out validation gate MUST reject overfitting (0 extra bytes!)
    x_iso = torch.randn((2048, 24), generator=g)
    q_iso, meta_iso = fit_so24_lattice_alignment(x_iso, shell_radii=(0.40, 0.70, 1.05), min_rel_gain=0.015)
    assert meta_iso["accepted"] is False
    assert meta_iso["so24_bytes_fp16"] == 0
    assert float((q_iso - torch.eye(24)).abs().max().item()) < 1e-6

    # 4. fit_rd_leech24_shell_radii returns ordered positive radii meeting target_bpw on realistic layer size
    x_big = torch.randn((256, 43, 24), generator=g) * 0.06
    m_big = torch.rand((256, 43, 1), generator=g) < 0.25
    x_big = torch.where(m_big, x_big * 7.5, x_big)
    rads, lam, r_meta = fit_rd_leech24_shell_radii(x_big, target_bpw=0.28)
    assert len(rads) == 3 and 0.0 < rads[0] < rads[1] < rads[2]
    assert lam >= 0.0 and r_meta["met_target_bpw"] is True


def test_3_compress_decompress_lossless_parity_both_modes_and_edge_cases() -> None:
    """Verify bit-exact 0.0 dequant diff, 100% Lambda_24 validity, Hadamard/tower/Hessian & extreme outliers."""
    g = torch.Generator(device="cpu").manual_seed(101)

    # 1. shell1_phi with Hadamard ON + non-multiple-of-24 width + activations + BF16 tower
    w_a = torch.randn((48, 100), generator=g) * 0.25
    act_a = torch.randn((24, 100), generator=g)
    pkg_a = compress_leech24_with_tans(
        w_a,
        mode="shell1_phi",
        target_bpw=0.28,
        use_so24_alignment=True,
        use_hadamard=True,
        activations=act_a,
        tower_rank=4,
        seed=101,
    )
    assert isinstance(pkg_a, PackedLeech24TANSWeight)
    assert pkg_a.mode == "shell1_phi"
    assert pkg_a.header_tans.smem_decode_table_bytes == 4096
    v_a, _ = decode_leech24_points_from_tans(pkg_a, backend="cpu")
    assert bool(is_valid_leech24_point(v_a).all().item())
    rec_a1 = decompress_leech24_with_tans(pkg_a, backend="cpu")
    rec_a2 = decompress_leech24_with_tans(pkg_a, backend="cpu")
    assert rec_a1.shape == w_a.shape
    assert float((rec_a1 - rec_a2).abs().max().item()) == 0.0

    # 2. hybrid_conway with Hadamard ON + non-multiple-of-24 width + extreme 1e5 outlier (clamp-free Lambda_24 safety!)
    w_b = torch.randn((32, 75), generator=g) * 0.2
    w_b[0, 0] = 1.0e5  # extreme outlier must trigger alpha rescale without breaking is_valid_leech24_point!
    pkg_b = compress_leech24_with_tans(
        w_b,
        mode="hybrid_conway",
        alpha=0.85,
        use_so24_alignment=False,
        use_hadamard=True,
        seed=102,
    )
    assert pkg_b.mode == "hybrid_conway"
    v_b, _ = decode_leech24_points_from_tans(pkg_b, backend="cpu")
    assert bool(is_valid_leech24_point(v_b).all().item())
    rec_b = decompress_leech24_with_tans(pkg_b, backend="cpu")
    assert rec_b.shape == w_b.shape and bool(torch.isfinite(rec_b).all().item())

    # 3. mode="auto" dispatch & all-zero deadzone edge case
    w_c = torch.randn((32, 96), generator=g) * 0.2
    assert compress_leech24_with_tans(w_c, mode="auto", target_bpw=0.28, use_so24_alignment=False).mode == "shell1_phi"
    assert compress_leech24_with_tans(w_c, mode="auto", target_bpw=0.40, use_so24_alignment=False).mode == "hybrid_conway"

    w_zero = torch.zeros((16, 48), dtype=torch.float32)
    pkg_z = compress_leech24_with_tans(w_zero, mode="shell1_phi", use_so24_alignment=False)
    assert pkg_z.header_tans.payload_bits == 0
    assert float(decompress_leech24_with_tans(pkg_z).abs().max().item()) == 0.0

    # Invalid arguments fail cleanly
    with pytest.raises(ValueError):
        compress_leech24_with_tans(torch.zeros((24,)))
    with pytest.raises(ValueError):
        compress_leech24_with_tans(w_zero, mode="bad_mode")
    with pytest.raises(ValueError):
        quantize_leech24_rd(torch.zeros((4, 16)))
    with pytest.raises(ValueError):
        quantize_leech24_rd(torch.zeros((4, 24)), shell_radii=(1.0, 2.0, 3.0, 4.0))


def test_4_head_to_head_benchmark_sub_0p30_bpw_and_strict_rd_dominance() -> None:
    """Empirically verify <= 0.30 b/w (>53x vs BF16), 0 bit errors, & strict RD dominance over E8+SO(8)+tANS."""
    rep = benchmark_leech24_vs_e8_tans(m_rows=256, n_cols=1032, seed=2026)

    for scen_name in ("isotropic_post_shared_basis", "correlated_post_shared_basis"):
        sc = rep[scen_name]
        dom = sc["strict_rd_dominance"]
        l_low = sc["leech24_shell1_phi_tans"]
        l_hyb = sc["leech24_hybrid_conway_tans"]

        assert l_low["valid_leech24_fraction"] == 1.0, scen_name
        assert l_hyb["valid_leech24_fraction"] == 1.0, scen_name
        assert l_low["smem_decode_table_bytes"] == 4096, scen_name
        assert l_hyb["smem_decode_table_bytes"] == 4096, scen_name
        assert l_low["bit_errors"] == 0 and l_low["dequant_max_abs_diff"] == 0.0, scen_name
        assert l_hyb["bit_errors"] == 0 and l_hyb["dequant_max_abs_diff"] == 0.0, scen_name

        # Target #1: <= 0.30 b/w & >= 53x vs BF16!
        assert l_low["effective_bits_per_weight"] <= 0.30, f"{scen_name}: {l_low}"
        assert l_low["compression_vs_bf16_x"] >= 53.0, f"{scen_name}: {l_low}"
        assert dom["ultra_low_hits_sub_0p30_and_53x"] is True, scen_name

        # Target #2: Strictly better rate AND distortion than E8+SO(8)+tANS at BOTH ultra-low and iso-rate!
        assert dom["ultra_low_beats_e8_low_rate_and_snr"] is True, f"{scen_name}: {dom}"
        assert dom["hybrid_beats_e8_default_rate_and_snr"] is True, f"{scen_name}: {dom}"

    # Verify SO(24) accepted on correlated rotated residual (1,152 B) and rejected on isotropic (0 B)!
    assert rep["correlated_post_shared_basis"]["leech24_shell1_phi_tans"]["so24_bytes"] == 1152
    assert rep["isotropic_post_shared_basis"]["leech24_shell1_phi_tans"]["so24_bytes"] == 0
    assert rep["correlated_post_shared_basis"]["strict_rd_dominance"]["ultra_low_snr_gain_vs_e8_db"] > 0.5
    assert rep["correlated_post_shared_basis"]["strict_rd_dominance"]["hybrid_snr_gain_vs_e8_db"] > 1.0


def test_5_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Enforce strict LF line endings and zero unregistered HELIX_* tokens on Sprint 6A files."""
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "qwen_learning" / "leech24_tans_codec.py"
    test_path = Path(__file__).resolve()

    for p in (src_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CRLF"
        assert raw.endswith(b"\n"), f"{p.name} missing trailing LF"
        text = raw.decode("utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        assert tokens == [], f"{p.name} contains unregistered HELIX_* tokens: {tokens}"
