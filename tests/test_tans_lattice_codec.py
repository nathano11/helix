"""Wave 5 Sprint 5A tests: 32-way warp-interleaved tANS lossless E8 codec & zero-cost channel permutation."""
from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.tans_lattice_codec import (
    DEFAULT_TANS_NUM_LANES,
    DEFAULT_TANS_TABLE_LOG,
    PackedTANSE8Weight,
    PackedTANSStream,
    apply_channel_permutation_pair,
    benchmark_tans_and_permutation_on_e8,
    build_tans_tables,
    compress_e8_weight_with_tans,
    dequantize_tans_e8_weight,
    empirical_shannon_entropy_bits,
    fit_rd_e8_256_orbit_radii,
    fit_variance_balanced_permutation,
    invert_permutation,
    normalize_symbol_frequencies,
    rebuild_decode_table_from_freqs,
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)


def test_1_tans_32way_bit_exact_roundtrip_and_4kb_smem_table() -> None:
    """Bit-exact 32-way tANS round-trip across adversarial distributions, lengths, chunks & table_logs."""
    rng = np.random.default_rng(202605)

    # Adversarial streams: single-symbol constant, binary skewed, Zipf heavy-tail, all-256 uniform, awkward shapes
    cases: list[tuple[str, torch.Tensor, int, int]] = [
        ("const_len1", torch.tensor([240], dtype=torch.uint8), 10, 0),
        ("const_len513", torch.full((513,), 240, dtype=torch.uint8), 10, 0),
        ("binary_skew_31", torch.from_numpy((rng.random(31) < 0.1).astype(np.uint8) * 17), 10, 0),
        ("binary_skew_32", torch.from_numpy((rng.random(32) < 0.05).astype(np.uint8) * 99), 10, 0),
        ("binary_skew_33", torch.from_numpy((rng.random(33) < 0.2).astype(np.uint8) * 255), 10, 0),
        ("all_256_exact_log8", torch.arange(256, dtype=torch.uint8), 8, 0),
        ("all_256_uniform_log10", torch.from_numpy(rng.integers(0, 256, size=(64, 37), dtype=np.uint8)), 10, 0),
        ("all_256_log12_multichunk", torch.from_numpy(rng.integers(0, 256, size=(32, 41), dtype=np.uint8)), 12, 256),
        (
            "zipf_heavy_tail_multichunk",
            torch.from_numpy(np.minimum(255, rng.zipf(1.8, size=(48, 64)) - 1).astype(np.uint8)),
            10,
            512,
        ),
    ]

    for name, codes, t_log, c_syms in cases:
        stream = tans_encode_e8_codes(
            codes,
            num_lanes=DEFAULT_TANS_NUM_LANES,
            table_log=t_log,
            chunk_symbols=c_syms,
        )
        assert isinstance(stream, PackedTANSStream), name
        assert stream.smem_decode_table_bytes == (1 << t_log) * 4, name
        if t_log == DEFAULT_TANS_TABLE_LOG:
            assert stream.smem_decode_table_bytes == 4096, f"{name}: must be exact 4 KB SMEM table"

        # Verify compact 512-byte freqs_u16 rebuilds the bit-identical 4 KB SMEM decode table!
        rebuilt = rebuild_decode_table_from_freqs(stream.freqs_u16, table_log=t_log)
        assert torch.equal(rebuilt, stream.decode_table_i32), f"{name}: rebuilt decode table mismatch"

        decoded = tans_decode_e8_codes(stream, backend="cpu")
        assert decoded.shape == codes.shape, name
        assert decoded.dtype == torch.uint8, name
        assert torch.equal(decoded, codes), f"{name}: bit errors detected in tANS decode"

        if name.startswith("const_"):
            assert stream.payload_bits == 0, f"{name}: constant stream must emit 0 payload bits"
        elif name == "zipf_heavy_tail_multichunk":
            # Heavy-tailed Zipf stream should compress well below raw 8 bits/sym & stay near Shannon entropy
            assert stream.num_chunks >= 6
            assert stream.payload_bits_per_symbol < 4.5
            assert stream.payload_bits_per_symbol <= stream.shannon_entropy_bits_per_sym + 0.35

    # Frequency normalization invariants & invalid input guards
    counts_all = np.arange(1, 257, dtype=np.int64)
    norm_f = normalize_symbol_frequencies(counts_all, table_log=10)
    assert int(norm_f.sum()) == 1024
    assert bool(np.all(norm_f >= 1))
    dec_u32, st_tbl, sym_off, k_hi, thr = build_tans_tables(norm_f, table_log=10)
    assert dec_u32.shape == (1024,) and dec_u32.nbytes == 4096
    assert st_tbl.shape == (1024,) and sym_off.shape == (256,)
    assert k_hi.shape == (256,) and thr.shape == (256,)

    with pytest.raises(ValueError):
        tans_encode_e8_codes(torch.empty((0,), dtype=torch.uint8))
    with pytest.raises(ValueError):
        tans_encode_e8_codes(torch.zeros((8,), dtype=torch.int16))
    with pytest.raises(ValueError):
        tans_encode_e8_codes(torch.zeros((8,), dtype=torch.uint8), num_lanes=24)
    with pytest.raises(ValueError):
        normalize_symbol_frequencies(np.zeros(256, dtype=np.int64), table_log=10)


def test_2_sub_1_bit_tans_on_post_shared_basis_e8_and_barrier2_parity() -> None:
    """Verify sub-1-bit compression (0.35-0.75 b/w, 0 bit errors) & exact PackedE8Weight parity incl. Barrier #2."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    m_rows, n_cols = 256, 1024

    # (A) Sparse ~25% specialized post-shared-basis MoE residual -> deadzone E8-256 + 32-way tANS
    w_res_sparse = torch.randn((m_rows, n_cols), generator=g) * 0.08
    mask_25 = (torch.rand((m_rows, n_cols // 8), generator=g) < 0.25).repeat_interleave(8, dim=1)
    w_res_sparse = torch.where(mask_25, w_res_sparse * 6.0, w_res_sparse)

    rads_dz, meta_dz = fit_rd_e8_256_orbit_radii(w_res_sparse, target_bpw=0.68, mode="deadzone")
    assert rads_dz[2] == 0.0
    assert meta_dz["met_target_bpw"] is True

    pkg_dz = ActivationWeightedE8Compressor.compress(
        w_res_sparse, mode="e8_1bit", tower_rank=0, use_hadamard=False, orbit_radii=rads_dz, seed=2026
    )
    tans_dz = compress_e8_weight_with_tans(pkg_dz, num_lanes=32, table_log=10)
    assert isinstance(tans_dz, PackedTANSE8Weight)
    assert tans_dz.tans_stream.smem_decode_table_bytes == 4096
    assert tans_dz.payload_bits_per_weight < 0.68
    assert tans_dz.tans_stream.effective_bits_per_weight_e8 < 0.72
    assert tans_dz.effective_bits_per_weight < 0.75
    assert tans_dz.tans_stream.compression_ratio_vs_raw_u8_x > 1.35

    w_raw = ActivationWeightedE8Compressor.dequantize(pkg_dz)
    w_tans = dequantize_tans_e8_weight(tans_dz, backend="cpu")
    assert float((w_raw - w_tans).abs().max().item()) == 0.0

    # (B) Inner-16 axis orbit mode (`0 < r_axis < r_a < r_b`) also pushes cleanly into ~0.60-0.78 b/w
    rads_in16, meta_in16 = fit_rd_e8_256_orbit_radii(w_res_sparse, target_bpw=0.75, mode="inner16")
    assert 0.0 < rads_in16[2] < rads_in16[0]
    pkg_in16 = ActivationWeightedE8Compressor.compress(
        w_res_sparse, mode="e8_1bit", tower_rank=0, use_hadamard=False, orbit_radii=rads_in16, seed=2026
    )
    tans_in16 = compress_e8_weight_with_tans(pkg_in16, num_lanes=32, table_log=10)
    assert tans_in16.payload_bits_per_weight < 0.78
    assert float((ActivationWeightedE8Compressor.dequantize(pkg_in16) - dequantize_tans_e8_weight(tans_in16)).abs().max().item()) == 0.0
    _ = meta_in16

    # (C) Bit-exact round-trip parity across ALL PackedE8Weight extensions (SO(8), Spin(8), Zero-Tile Skip,
    #     Dual-Lattice, Cubic Companding, Hessian col_scales, BF16 tower, and e8_1p6bit 5-trit uint8!)
    w_small = torch.randn((64, 128), generator=g) * 0.2
    act_small = torch.randn((16, 128), generator=g)

    ext_pkgs = [
        ActivationWeightedE8Compressor.compress(
            w_small,
            mode="e8_1bit",
            tower_rank=4,
            activations=act_small,
            use_spin8_rotors=True,
            spin8_row_group_size=16,
            cubic_gamma=0.04,
            orbit_radii="auto",
            seed=99,
        ),
        ActivationWeightedE8Compressor.compress(
            w_small,
            mode="e8_1bit",
            zero_tile_skip_ratio=0.35,
            dual_lattice_mode="e8_1bit",
            seed=101,
        ),
        ActivationWeightedE8Compressor.compress(
            w_small,
            mode="e8_1p6bit",
            use_so8_alignment=True,
            tower_rank=2,
            seed=102,
        ),
    ]
    for idx_p, pkg in enumerate(ext_pkgs):
        tw = compress_e8_weight_with_tans(pkg, num_lanes=32, table_log=10)
        if pkg.dual_pkg is not None:
            assert tw.dual_tans is not None
        ref_w = ActivationWeightedE8Compressor.dequantize(pkg)
        rec_w = dequantize_tans_e8_weight(tw, backend="cpu")
        assert float((ref_w - rec_w).abs().max().item()) == 0.0, f"ext_pkg[{idx_p}] dequant mismatch"

    # uint16 e8_2bit must be rejected cleanly
    pkg_2b = ActivationWeightedE8Compressor.compress(w_small, mode="e8_2bit", seed=103)
    with pytest.raises(ValueError):
        compress_e8_weight_with_tans(pkg_2b)


def test_3_channel_variance_permutation_e8_and_leech24_snr_lift() -> None:
    """Verify zero-cost channel-variance balancing flattens CV and lifts E8 / Lambda_24 SNR & cosine."""
    g = torch.Generator(device="cpu").manual_seed(77)

    # 1. Clustered-outlier LLM weight with Hadamard ON (N=1024 -> 4 x 256 FWHT blocks; 16 20x outliers in Block 0)
    w_had = torch.randn((96, 1024), generator=g) * 0.10
    w_had[:, :16] *= 20.0
    perm_had, rep_had = fit_variance_balanced_permutation(
        w_had,
        block_size=8,
        strategy="auto",
        eval_mode="e8_1bit",
        eval_use_hadamard=True,
        eval_max_rows=64,
        seed=77,
    )
    assert perm_had.shape == (1024,)
    assert int(torch.unique(perm_had).numel()) == 1024
    assert rep_had["strategy_selected"] == "balanced"
    assert rep_had["macro_block_var_cv_after"] < rep_had["macro_block_var_cv_before"] * 0.05
    assert rep_had["micro_block_var_cv_after"] < rep_had["micro_block_var_cv_before"] * 0.50
    assert rep_had["snr_gain_db"] > 1.0
    assert rep_had["cosine_gain"] > 0.05
    assert rep_had["extra_weight_bits"] == 0
    assert rep_had["runtime_overhead_flops"] == 0

    # 2. Direct 8-D E8-1.6bit (Hadamard OFF) + activation-weighted Hessian scoring
    w_dir = torch.randn((64, 512), generator=g) * 0.10
    w_dir[:, :16] *= 15.0
    acts = torch.randn((32, 512), generator=g)
    acts[:, :16] *= 3.0
    perm_dir, rep_dir = fit_variance_balanced_permutation(
        w_dir,
        block_size=8,
        activations=acts,
        strategy="auto",
        eval_mode="e8_1p6bit",
        eval_use_hadamard=False,
        eval_max_rows=64,
        seed=78,
    )
    assert int(torch.unique(perm_dir).numel()) == 512
    assert rep_dir["snr_gain_db"] > 0.5
    assert rep_dir["cosine_gain"] > 0.01

    # 3. 24-D Lambda_24 Leech block_size=24 balancing + LeechGolay24Prototype eval_mode
    w_l24 = torch.randn((32, 192), generator=g) * 0.10
    w_l24[:, :12] *= 15.0
    perm_l24, rep_l24 = fit_variance_balanced_permutation(
        w_l24,
        block_size=24,
        strategy="auto",
        eval_mode="leech24",
        eval_use_hadamard=False,
        eval_max_rows=32,
        seed=79,
    )
    assert perm_l24.shape == (192,)
    assert int(torch.unique(perm_l24).numel()) == 192
    assert rep_l24["block_size"] == 24
    assert rep_l24["snr_gain_db"] >= 0.0

    # 4. Monotone auto guarantee on isotropic Gaussian (never regresses SNR!)
    w_iso = torch.randn((64, 256), generator=g)
    perm_iso, rep_iso = fit_variance_balanced_permutation(
        w_iso, block_size=8, strategy="auto", eval_mode="e8_1bit", eval_use_hadamard=True, seed=80
    )
    assert perm_iso.shape == (256,)
    assert rep_iso["snr_gain_db"] >= 0.0

    # 5. Explicit matched strategy produces descending block variance ordering
    perm_mat, rep_mat = fit_variance_balanced_permutation(
        w_had[:32], block_size=8, strategy="matched", eval_mode="e8_1bit", eval_use_hadamard=False, seed=81
    )
    assert rep_mat["strategy_selected"] == "matched"
    col_v = w_had[:32].pow(2).mean(dim=0)
    assert float(col_v[perm_mat[:16]].mean().item()) > float(col_v[perm_mat[-16:]].mean().item()) * 10.0


def test_4_zero_cost_permutation_absorption_exact_equivalence() -> None:
    """Prove apply_channel_permutation_pair absorbs perm into adjacent layers at 0 FLOPs & <1e-5 error."""
    g = torch.Generator(device="cpu").manual_seed(1234)
    d_in, d_mid, d_out, batch = 64, 128, 48, 12

    x = torch.randn((batch, d_in), generator=g)
    w_prev = torch.randn((d_mid, d_in), generator=g) * 0.25
    b_prev = torch.randn((d_mid,), generator=g) * 0.1
    norm_w = torch.randn((d_mid,), generator=g).abs() + 0.5
    w_next = torch.randn((d_out, d_mid), generator=g) * 0.25
    w_next[:, :8] *= 12.0  # Outlier intermediate channels

    perm, _ = fit_variance_balanced_permutation(
        w_next, block_size=8, strategy="balanced", eval_mode="e8_1bit", eval_use_hadamard=False, seed=1234
    )
    inv_perm = invert_permutation(perm)
    probe = torch.arange(d_mid)
    assert torch.equal(probe[perm][inv_perm], probe)
    assert torch.equal(probe[inv_perm][perm], probe)

    def _mlp_block(inp: torch.Tensor, wp: torch.Tensor, bp: torch.Tensor, nw: torch.Tensor, wn: torch.Tensor) -> torch.Tensor:
        h = F.linear(inp, wp, bp)
        # RMSNorm is strictly permutation-equivariant (norm depends only on sum of squares!)
        rms = h.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        h_norm = F.silu(h * rms * nw)
        return F.linear(h_norm, wn)

    y_ref = _mlp_block(x, w_prev, b_prev, norm_w, w_next)
    absorbed = apply_channel_permutation_pair(w_prev, w_next, perm, bias_prev=b_prev, norm_weight=norm_w)
    assert absorbed["bias_prev"] is not None and absorbed["norm_weight"] is not None
    y_perm = _mlp_block(x, absorbed["w_prev"], absorbed["bias_prev"], absorbed["norm_weight"], absorbed["w_next"])

    assert torch.allclose(y_ref, y_perm, rtol=1e-5, atol=5e-5), (
        f"Absorbed permutation broke FP32 equivalence: max_err={float((y_ref - y_perm).abs().max().item())}"
    )

    # Exact algebraic identity in FP64 (< 1e-12 even with 12x outlier channels!)
    y_ref64 = _mlp_block(x.double(), w_prev.double(), b_prev.double(), norm_w.double(), w_next.double())
    y_perm64 = _mlp_block(
        x.double(),
        absorbed["w_prev"].double(),
        absorbed["bias_prev"].double(),
        absorbed["norm_weight"].double(),
        absorbed["w_next"].double(),
    )
    max_err64 = float((y_ref64 - y_perm64).abs().max().item())
    assert max_err64 < 1e-12, f"Absorbed permutation broke FP64 exact identity: max_err={max_err64}"

    # Invalid permutation guards
    bad_dup = perm.clone()
    bad_dup[0] = bad_dup[1]
    with pytest.raises(ValueError):
        apply_channel_permutation_pair(w_prev, w_next, bad_dup)
    with pytest.raises(ValueError):
        apply_channel_permutation_pair(w_prev, w_next, torch.arange(d_mid - 1))


def test_5_benchmark_triton_ast_contract_and_hygiene() -> None:
    """Verify end-to-end benchmark, Triton 3.6.0 int64 kernel contract, CPU error path, strict LF & HELIX_* hygiene."""
    rep = benchmark_tans_and_permutation_on_e8(m_rows=128, n_cols=1024, seed=2026)

    tans_r = rep["tans_e8_256"]
    assert tans_r["smem_decode_table_bytes"] == 4096
    assert tans_r["bit_errors"] == 0
    assert tans_r["dequant_max_abs_diff"] == 0.0
    assert tans_r["lossless_exact"] is True
    assert tans_r["tans_payload_bits_per_weight"] < 0.70
    assert tans_r["tans_total_bits_per_weight_incl_header"] < 0.75
    assert tans_r["compression_vs_raw_u8_x"] > 1.35

    perm_h = rep["channel_variance_permutation_hadamard"]
    assert perm_h["snr_gain_db"] > 1.0
    assert perm_h["cosine_gain"] > 0.05
    assert perm_h["extra_weight_bits"] == 0 and perm_h["runtime_overhead_flops"] == 0

    perm_d = rep["channel_variance_permutation_direct"]
    assert perm_d["snr_gain_db"] > 1.0
    assert perm_d["cosine_gain"] > 0.05

    # Explicit backend='triton' on CPU tensor raises cleanly without touching CUDA
    st_cpu = tans_encode_e8_codes(torch.zeros((64,), dtype=torch.uint8))
    with pytest.raises(RuntimeError):
        tans_decode_e8_codes(st_cpu, backend="triton")

    # Static AST audit of `@triton.jit` kernel & strict LF / zero unregistered HELIX_* token check
    repo_root = Path(__file__).resolve().parents[1]
    src_path = repo_root / "qwen_learning" / "tans_lattice_codec.py"
    test_path = Path(__file__).resolve()

    for p in (src_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CRLF"
        assert raw.endswith(b"\n"), f"{p.name} missing trailing LF"
        text = raw.decode("utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        assert tokens == [], f"{p.name} contains unregistered HELIX_* tokens: {tokens}"

    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    jit_fns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_triton_tans_decode_32way_impl"
    ]
    assert len(jit_fns) == 1, "Expected @triton.jit _triton_tans_decode_32way_impl kernel"
    fn_src = ast.get_source_segment(src_text, jit_fns[0]) or ""
    assert "tl.int64" in fn_src
    assert "tl.zeros((), dtype=tl.int64)" in fn_src
    assert "NUM_LANES: tl.constexpr" in fn_src
    assert "0x00FFFFFF" in fn_src
    assert "hasattr(" not in fn_src

    # Sanity check empirical entropy helper on edge cases
    assert empirical_shannon_entropy_bits(torch.empty((0,), dtype=torch.uint8)) == 0.0
    assert empirical_shannon_entropy_bits(torch.full((128,), 7, dtype=torch.uint8)) == 0.0
    assert abs(empirical_shannon_entropy_bits(torch.arange(256, dtype=torch.uint8)) - 8.0) < 1e-6
