"""Wave 13A tests: 2D Spatiotemporal Wavelet + E8 + tANS Ultra-Low-Bit KV Compressor."""
from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from qwen_learning.spectral_wavelet_kv_compressor import (
    SpectralWaveletKVCompressor,
    SpectralWaveletKVConfig,
    compare_with_billion_token_pyramid,
    decode_sparse_mask,
    encode_sparse_mask,
    generate_correlated_kv_sequence,
    generate_white_noise_kv_sequence,
    lifting_db4_1d_fwd,
    lifting_db4_1d_inv,
    lifting_haar_1d_fwd,
    lifting_haar_1d_inv,
    project_spectral_kv_pyramid_footprint,
    verify_spectral_kv_attention,
    wavelet_2d_separable_fwd,
    wavelet_2d_separable_inv,
)


def test_lazy_torch_import() -> None:
    """Importing spectral_wavelet_kv_compressor must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.spectral_wavelet_kv_compressor as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import failed: {proc.stderr}"


@pytest.mark.parametrize("wavelet", ["haar", "db4"])
def test_1d_lifting_exact_invertibility_and_parseval(wavelet: str) -> None:
    """1D Haar and Daubechies-4 lifting steps must be exact-invertible and Parseval-orthonormal."""
    g = torch.Generator().manual_seed(7)
    x32 = torch.randn((4, 64, 32), generator=g, dtype=torch.float32)
    x64 = x32.to(torch.float64)

    fwd = lifting_haar_1d_fwd if wavelet == "haar" else lifting_db4_1d_fwd
    inv = lifting_haar_1d_inv if wavelet == "haar" else lifting_db4_1d_inv

    c32 = fwd(x32, dim=1)
    r32 = inv(c32, dim=1)
    assert float((x32 - r32).abs().max().item()) < 1e-6

    c64 = fwd(x64, dim=1)
    r64 = inv(c64, dim=1)
    assert float((x64 - r64).abs().max().item()) < 1e-13

    # Exact Parseval energy conservation: ||W(x)||_2^2 == ||x||_2^2
    e_in = float(x64.pow(2).sum().item())
    e_out = float(c64.pow(2).sum().item())
    assert abs(e_in - e_out) / e_in < 1e-12


def test_db4_vanishing_moments_constant_and_linear() -> None:
    """Daubechies-4 has 2 vanishing moments: constant and periodic-interior linear ramps -> ~0 detail."""
    x_const = torch.full((1, 32, 8), 3.25, dtype=torch.float64)
    c_const = lifting_db4_1d_fwd(x_const, dim=1)
    detail_const = c_const[:, 16:, :]
    assert float(detail_const.abs().max().item()) < 1e-12

    # Linear ramp: interior detail coefficients (away from periodic wrap at index 0) vanish identically
    t = torch.arange(32, dtype=torch.float64).view(1, 32, 1).expand(1, 32, 4)
    c_lin = lifting_db4_1d_fwd(t, dim=1)
    interior_detail = c_lin[:, 17:31, :]
    assert float(interior_detail.abs().max().item()) < 1e-12


@pytest.mark.parametrize("wavelet", ["haar", "db4"])
@pytest.mark.parametrize("shape", [(4, 32, 64), (8, 64, 128), (3, 50, 32), (1, 16, 32)])
def test_2d_separable_wavelet_exact_invertibility(wavelet: str, shape: tuple[int, int, int]) -> None:
    """2D separable (head_group x time_block) lifting transform must achieve max_abs_err < 1e-6."""
    g = torch.Generator().manual_seed(19)
    x = torch.randn(shape, generator=g, dtype=torch.float32)

    coeffs, meta = wavelet_2d_separable_fwd(x, wavelet=wavelet)
    rec = wavelet_2d_separable_inv(coeffs, meta)

    assert rec.shape == x.shape
    max_err = float((x - rec).abs().max().item())
    assert max_err < 1e-6, f"{wavelet} 2D inverse err={max_err} >= 1e-6 for shape={shape}"


def test_sparse_mask_rle_and_bitmask_roundtrip() -> None:
    """Sparse mask encoder must round-trip bit-exact for both sparse (RLE) and dense (bitmask) masks."""
    # Very sparse mask -> should choose RLE
    sparse = torch.zeros((4096,), dtype=torch.bool)
    sparse[[5, 17, 512, 2048, 4090]] = True
    payload_s, enc_s = encode_sparse_mask(sparse)
    assert enc_s == "rle"
    assert len(payload_s) < 4096 // 8
    dec_s = decode_sparse_mask(payload_s, enc_s, 4096)
    assert bool(torch.equal(sparse, dec_s))

    # Alternating dense mask -> should choose bitmask
    dense = (torch.arange(4096) % 2) == 0
    payload_d, enc_d = encode_sparse_mask(dense)
    assert enc_d == "bitmask"
    dec_d = decode_sparse_mask(payload_d, enc_d, 4096)
    assert bool(torch.equal(dense, dec_d))


@pytest.mark.parametrize("wavelet", ["db4", "haar"])
def test_sub_0p65_bit_compression_and_exact_attention_verification(wavelet: str) -> None:
    """Correlated KV must compress to < 0.65 b/elem (> 24x vs FP16, >= 3x vs E8-KV) with attn cosine >= 0.995."""
    q, k, v = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=4,
        seq_len=512,
        head_dim=256,
        num_q_tokens=16,
        seed=42,
    )
    cfg = SpectralWaveletKVConfig(
        wavelet=wavelet,
        time_block=64,
        head_group=4,
        levels_t=5,
        levels_h=2,
        target_energy=0.989,
    )
    report = verify_spectral_kv_attention(q, k, v, cfg=cfg, cosine_gate=0.995)

    assert report["passes_all_gates"] is True, f"Failed gates for {wavelet}: {report}"
    assert report["combined_bits_per_element"] < 0.65
    assert report["compression_ratio_vs_fp16_x"] > 24.0
    assert report["compression_ratio_vs_e8_kv_x"] >= 3.0
    assert report["attention_output_cosine"] >= 0.995
    assert report["min_head_attention_cosine"] >= 0.990
    assert report["k_detail_sparsity"] >= 0.50
    assert report["v_detail_sparsity"] >= 0.50


def test_single_token_decode_query_shape_supported() -> None:
    """verify_spectral_kv_attention must support 2D single-token decode query (H_q, D)."""
    q, k, v = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=4,
        seq_len=512,
        head_dim=256,
        num_q_tokens=1,
        seed=99,
    )
    report = verify_spectral_kv_attention(q[:, 0, :], k, v)
    assert report["attention_output_cosine"] >= 0.995
    assert report["combined_bits_per_element"] < 0.65


def test_1b_and_10b_pyramid_footprint_projection() -> None:
    """Measured SpectralWaveletKV b/elem must yield < 1.0 GiB RAM @ 1B tokens and < 4.0 GiB RAM @ 10B tokens."""
    q, k, v = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=4,
        seq_len=512,
        head_dim=256,
        seed=42,
    )
    attn_rep = verify_spectral_kv_attention(q, k, v)
    measured_bpe = float(attn_rep["combined_bits_per_element"])
    assert measured_bpe < 0.65

    proj_1b = project_spectral_kv_pyramid_footprint(
        target_tokens=1_000_000_000,
        measured_bpe=measured_bpe,
        ram_gate_gib=1.0,
    )
    proj_10b = project_spectral_kv_pyramid_footprint(
        target_tokens=10_000_000_000,
        measured_bpe=measured_bpe,
        ram_gate_gib=4.0,
    )

    assert proj_1b["passes_ram_gate"] is True
    assert proj_1b["total_resident_ram_gib"] < 1.0
    assert proj_1b["l0_compression_vs_e8_kv_x"] >= 3.0

    assert proj_10b["passes_ram_gate"] is True
    assert proj_10b["total_resident_ram_gib"] < 4.0
    assert proj_10b["ram_compression_vs_fp16_x"] > 40_000.0

    cmp = compare_with_billion_token_pyramid(measured_bpe=measured_bpe)
    assert cmp["wave13a_1b_ram_gib"] < 1.0
    assert cmp["wave13a_1b_ram_gib"] < cmp["wave11c_1b_ram_gib"]
    assert cmp["ram_reduction_1b_x"] >= 3.0


def test_fail_closed_negative_control_white_noise_kv() -> None:
    """On i.i.d. white-noise KV (zero correlation), compressor must honestly fail the ultra-low-bit gate."""
    k_noise, v_noise = generate_white_noise_kv_sequence(
        num_kv_heads=4,
        seq_len=512,
        head_dim=256,
        seed=123,
    )
    comp = SpectralWaveletKVCompressor(SpectralWaveletKVConfig(wavelet="db4"))
    pkg_k = comp.compress(k_noise)
    pkg_v = comp.compress(v_noise)

    # White noise stays flat in any orthonormal wavelet basis -> low detail sparsity & high b/elem!
    assert pkg_k.passes_ultra_low_bit_gate is False
    assert pkg_v.passes_ultra_low_bit_gate is False
    assert pkg_k.bits_per_element >= 0.65
    assert pkg_v.bits_per_element >= 0.65
    assert pkg_k.detail_sparsity < 0.50
    assert pkg_v.detail_sparsity < 0.50
    assert pkg_k.fail_closed_reason is not None and len(pkg_k.fail_closed_reason) > 0
    assert pkg_v.fail_closed_reason is not None and len(pkg_v.fail_closed_reason) > 0

    # Decompression still works cleanly without crashing
    k_rec = comp.decompress(pkg_k)
    assert k_rec.shape == k_noise.shape
    assert torch.isfinite(k_rec).all()
