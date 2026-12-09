"""Unit & parity tests for Wave 5 Sprint 1 fused Blackwell Triton kernels."""
from __future__ import annotations

import io
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.adaptive_moe_efficiency import EntropyAdaptiveMoERouter
from qwen_learning.blackwell_final_horizons import BlackwellNVFP4Microscaler
from qwen_learning.blackwell_kv_kernel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    fwht_torch,
    pack_sign_bits_u8,
    unpack_k_int4_groups,
    unpack_v_int2_groups,
)
from qwen_learning.blackwell_triton_kernels import (
    HierarchicalXNORIndex,
    TRITON_AVAILABLE,
    _select_hierarchical_indices,
    estimate_4m_hierarchical_index_bytes,
    main as cli_main,
    run_kernel_benchmark,
    triton_bitnet158_lut243_gemv,
    triton_fwht_e8_gemv,
    triton_fwht_nvfp4_lorc_gemv,
    triton_grouped_moe_b1_megakernel,
    triton_hierarchical_xnor_k4v2_flash_decode,
    triton_persistent_moe_b1_megakernel,
    triton_signed_fwht,
)
from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, _blocked_fwht
from qwen_learning.pass10_impossible_shatter import HadamardTernaryBitNet158

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_signed_fwht_exact_parity_and_self_inverse() -> None:
    torch.manual_seed(101)
    for d in (64, 128, 256, 512, 1024):
        signs = torch.randint(0, 2, (d,), dtype=torch.float32) * 2.0 - 1.0
        for shape in ((d,), (4, d), (2, 3, d)):
            x = torch.randn(shape, dtype=torch.float32)
            y_no_sign = triton_signed_fwht(x, force_torch=True)
            ref_no_sign = fwht_torch(x)
            assert torch.allclose(y_no_sign, ref_no_sign, atol=1e-5, rtol=1e-5)

            # Self-inverse property: H(H(x)) == x
            roundtrip = triton_signed_fwht(y_no_sign, force_torch=True)
            assert float((roundtrip - x).abs().max().item()) < 1e-5

            # Signed FWHT: H(s * x), inverse is s * H(y)
            y_signed = triton_signed_fwht(x, signs=signs, force_torch=True)
            ref_signed = fwht_torch(x * signs)
            assert float((y_signed - ref_signed).abs().max().item()) < 1e-5
            inv_signed = triton_signed_fwht(y_signed, force_torch=True) * signs
            assert float((inv_signed - x).abs().max().item()) < 1e-5

    with pytest.raises(ValueError, match="power-of-2"):
        triton_signed_fwht(torch.randn(100))


def test_fwht_nvfp4_lorc_gemv_exact_parity_1d_and_batched() -> None:
    torch.manual_seed(202)
    for m, n, rank in ((137, 256, 16), (128, 512, 32)):
        w = torch.randn((m, n), dtype=torch.float32) * 0.05
        bundle, metrics = BlackwellNVFP4Microscaler.quantize_lorc_nvfp4(w, svd_rank=rank, block_size=16, seed=42)
        assert metrics["lorc_nvfp4_cos"] > 0.99

        # Exact parity against BlackwellNVFP4Microscaler.reconstruct_lorc_nvfp4 (FP32 scales path)
        w_rec = BlackwellNVFP4Microscaler.reconstruct_lorc_nvfp4(bundle)
        x1 = torch.randn((n,), dtype=torch.float32)
        bias = torch.randn((m,), dtype=torch.float32) * 0.01

        y_f32 = triton_fwht_nvfp4_lorc_gemv(x1, bundle, bias=bias, prefer_fp8_scales=False, force_torch=True)
        y_expected = (w_rec @ x1) + bias
        assert y_f32.shape == (m,)
        assert float((y_f32 - y_expected).abs().max().item()) < 1e-4

        # FP8 scales path (4.50 b/w) closely matches original float32 weight matvec
        y_fp8 = triton_fwht_nvfp4_lorc_gemv(x1, bundle, prefer_fp8_scales=True, force_torch=True)
        y_orig = w @ x1
        cos = float(F.cosine_similarity(y_fp8.unsqueeze(0), y_orig.unsqueeze(0)).item())
        assert cos > 0.995

        # Batched 2D activation parity
        x_batch = torch.randn((4, n), dtype=torch.float32)
        yb = triton_fwht_nvfp4_lorc_gemv(x_batch, bundle, bias=bias, prefer_fp8_scales=False, force_torch=True)
        yb_exp = (x_batch @ w_rec.t()) + bias.unsqueeze(0)
        assert yb.shape == (4, m)
        assert float((yb - yb_exp).abs().max().item()) < 1e-4

    # Pack without LoRC and without Hadamard, plus raw packed_u8 call
    w_plain = torch.randn((64, 128), dtype=torch.float32) * 0.05
    pkg_plain = BlackwellNVFP4Microscaler.pack_nvfp4(w_plain, block_size=16, use_hadamard=False)
    w_plain_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(pkg_plain)
    x_p = torch.randn((128,), dtype=torch.float32)
    y_pkg = triton_fwht_nvfp4_lorc_gemv(x_p, pkg_plain, prefer_fp8_scales=False, force_torch=True)
    assert float((y_pkg - (w_plain_rec @ x_p)).abs().max().item()) < 1e-4

    y_raw = triton_fwht_nvfp4_lorc_gemv(
        x_p,
        pkg_plain["packed_u8"],
        block_scales=pkg_plain["block_scales_f32"],
        global_scale=float(pkg_plain["global_scale"]),
        use_hadamard=False,
        force_torch=True,
    )
    assert float((y_raw - y_pkg).abs().max().item()) < 1e-6

    with pytest.raises(ValueError, match="block_scales is required"):
        triton_fwht_nvfp4_lorc_gemv(x_p, pkg_plain["packed_u8"])
    with pytest.raises(ValueError, match="multiple of 16"):
        triton_fwht_nvfp4_lorc_gemv(
            torch.randn(24),
            torch.zeros((8, 12), dtype=torch.uint8),
            block_scales=torch.ones((8, 1)),
        )


def test_bitnet158_lut243_gemv_exact_parity_and_zero_mul() -> None:
    torch.manual_seed(303)
    cases = [
        (128, 256, True),   # N not divisible by 5 -> base-3 tail pad
        (77, 128, True),    # M not divisible by 32
        (64, 130, False),   # N divisible by 5, non-power-of-2, no Hadamard
    ]
    for m, n, use_hadamard in cases:
        w = torch.randn((m, n), dtype=torch.float32) * 0.05
        pw = HadamardTernaryBitNet158.quantize_pack(w, use_hadamard=use_hadamard, seed=99)
        x1 = torch.randn((n,), dtype=torch.float32)
        bias = torch.randn((m,), dtype=torch.float32) * 0.02

        y_tri = triton_bitnet158_lut243_gemv(x1, pw, bias=bias, force_torch=True)
        y_zero_mul = HadamardTernaryBitNet158.matvec_zero_mul(pw, x1) + bias
        y_deq = (HadamardTernaryBitNet158.dequantize(pw) @ x1) + bias

        assert y_tri.shape == (m,)
        assert float((y_tri - y_zero_mul).abs().max().item()) < 1e-5
        assert float((y_tri - y_deq).abs().max().item()) < 1e-5

        # Batched 2D activation parity
        xb = torch.randn((5, n), dtype=torch.float32)
        yb = triton_bitnet158_lut243_gemv(xb, pw, bias=bias, force_torch=True)
        yb_ref = (xb @ HadamardTernaryBitNet158.dequantize(pw).t()) + bias.unsqueeze(0)
        assert yb.shape == (5, m)
        assert float((yb - yb_ref).abs().max().item()) < 1e-5

    with pytest.raises(ValueError, match="Activation last dim"):
        pw_small = HadamardTernaryBitNet158.quantize_pack(torch.randn(16, 64), use_hadamard=True)
        triton_bitnet158_lut243_gemv(torch.randn(32), pw_small)


def test_hierarchical_xnor_4m_budget_and_boundary_safety() -> None:
    stats = estimate_4m_hierarchical_index_bytes(seq_len=4_194_304, num_layers=10, num_kv_heads=2, head_dim=256)
    assert stats["n_blocks"] == 65_536
    assert stats["l1_mib_per_layer"] == 4.0
    assert stats["l1_total_mib_all_layers"] == 40.0
    assert stats["l1_total_mb_all_layers"] == pytest.approx(41.943, abs=0.01)
    assert stats["speedup_vs_flat_xnor_scan_x"] > 50.0
    assert stats["gb10_273gbs_theoretical_ms_per_layer"] < 0.05

    # Boundary-safety check on worst-case non-multiple-of-64 seq_len (63 tail pad slots) + tiny top_m_blocks
    torch.manual_seed(404)
    seq_len = 4033
    h_kv, h_q, d = 2, 8, 256
    k = torch.randn((h_kv, seq_len, d), dtype=torch.float32)
    v = torch.randn((h_kv, seq_len, d), dtype=torch.float32)
    idx = HierarchicalXNORIndex.from_kv(k, v, block_size=64, group_size=32)
    assert idx.num_blocks == 64

    q_rot = fwht_torch(torch.randn((h_q, d), dtype=torch.float32))
    q_signs = pack_sign_bits_u8(q_rot)
    sel, info = _select_hierarchical_indices(
        q_signs,
        idx,
        gqa_group=h_q // h_kv,
        n_sinks=4,
        local_window=64,
        top_m_blocks=2,
        top_b_distant=128,
        force_torch=True,
    )
    assert info["hierarchical_used"] is True
    assert sel.shape == (h_q, 4 + 128 + 64)
    # Distant slice [4 : 4 + 128] MUST be strictly inside [4, seq_len - 64) with zero invalid padding or sink-0 dupes
    distant = sel[:, 4 : 4 + 128]
    assert int(distant.min().item()) >= 4
    assert int(distant.max().item()) < seq_len - 64
    for h in range(h_q):
        assert int(torch.unique(distant[h]).numel()) == 128


def test_hierarchical_xnor_k4v2_parity_from_cache_and_needle_recall() -> None:
    torch.manual_seed(505)
    h_kv, h_q, d, seq_len = 2, 8, 256, 512
    k = torch.randn((h_kv, seq_len, d), dtype=torch.float32)
    v = torch.randn((h_kv, seq_len, d), dtype=torch.float32)
    q = torch.randn((h_q, d), dtype=torch.float32)

    # 1. Exact K4/V2 Flash-Decode parity from both from_kv and from_hadamard_cache (no RoPE for direct key parity)
    cfg = Blackwell4MConfig(num_kv_heads=h_kv, num_q_heads=h_q, head_dim=d, group_size=32, use_yarn_rope=False)
    cache = Blackwell4MHadamardCache(cfg)
    cache.append(k, v)
    idx_from_cache = HierarchicalXNORIndex.from_hadamard_cache(cache, block_size=64)
    idx_from_kv = HierarchicalXNORIndex.from_kv(k, v, block_size=64, group_size=32)

    sel_fixed = torch.arange(0, 196, dtype=torch.long).unsqueeze(0).expand(h_q, 196)
    out_kv, tel_kv = triton_hierarchical_xnor_k4v2_flash_decode(
        q, idx_from_kv, sel_indices_override=sel_fixed, force_torch=True
    )
    out_cache, _ = triton_hierarchical_xnor_k4v2_flash_decode(
        q, idx_from_cache, sel_indices_override=sel_fixed, force_torch=True
    )
    assert out_kv.shape == (h_q, d)
    assert float((out_kv - out_cache).abs().max().item()) < 1e-5
    assert tel_kv["attended_tokens"] == 196

    # Verify against explicit dequantized K4/V2 attention + inverse FWHT
    q_rot = fwht_torch(q)
    gqa = h_q // h_kv
    kv_h = (torch.arange(h_q) // gqa).unsqueeze(1).expand(h_q, 196)
    k_ref = unpack_k_int4_groups(idx_from_kv.k_packed[kv_h, sel_fixed], idx_from_kv.k_scales[kv_h, sel_fixed], 32)
    v_ref = unpack_v_int2_groups(idx_from_kv.v_packed[kv_h, sel_fixed], idx_from_kv.v_scales[kv_h, sel_fixed], 32)
    probs = torch.softmax(torch.einsum("hd,hbd->hb", q_rot, k_ref) / math.sqrt(float(d)), dim=-1)
    out_ref = fwht_torch(torch.einsum("hb,hbd->hd", probs, v_ref))
    assert float((out_kv - out_ref).abs().max().item()) < 1e-4

    # 3D query shape (H_q, 1, D) matches 2D (H_q, D)
    out_3d, _ = triton_hierarchical_xnor_k4v2_flash_decode(
        q.unsqueeze(1), idx_from_kv, sel_indices_override=sel_fixed, force_torch=True
    )
    assert out_3d.shape == (h_q, 1, d)
    assert float((out_3d.squeeze(1) - out_kv).abs().max().item()) < 1e-6

    # 2. Short sequence (< sinks + local + top_b) bypasses hierarchical pruning cleanly
    idx_short = HierarchicalXNORIndex.from_kv(k[:, :96], v[:, :96], block_size=64, group_size=32)
    out_short, tel_short = triton_hierarchical_xnor_k4v2_flash_decode(q, idx_short, force_torch=True)
    assert out_short.shape == (h_q, d)
    assert tel_short["hierarchical_used"] is False
    assert tel_short["attended_tokens"] == 96

    # 3. Distant Needle-in-a-Haystack (4,096 tokens, 64 blocks) recovery through 2-level XNOR + K4/V2
    hay_len = 4096
    k_hay = torch.randn((h_kv, hay_len, d), dtype=torch.float32) * 0.35
    v_hay = torch.randn((h_kv, hay_len, d), dtype=torch.float32) * 0.25
    needle_pos = 1500  # block 23, deep in the distant region
    needle_key = F.normalize(torch.randn((h_kv, d), dtype=torch.float32), dim=-1) * 14.0
    needle_val = F.normalize(torch.randn((h_kv, d), dtype=torch.float32), dim=-1) * 4.0
    k_hay[:, needle_pos, :] = needle_key
    v_hay[:, needle_pos, :] = needle_val

    idx_hay = HierarchicalXNORIndex.from_kv(k_hay, v_hay, block_size=64, group_size=32)
    # Build query aligned with needle_key per KV head
    q_needle = needle_key.repeat_interleave(gqa, dim=0)
    out_needle, tel_needle = triton_hierarchical_xnor_k4v2_flash_decode(
        q_needle,
        idx_hay,
        n_sinks=4,
        local_window=64,
        top_m_blocks=8,
        top_b_distant=64,
        force_torch=True,
    )
    assert tel_needle["hierarchical_used"] is True
    assert tel_needle["l1_blocks_scanned"] == 64
    expected_val = needle_val.repeat_interleave(gqa, dim=0)
    mean_cos = float(F.cosine_similarity(out_needle, expected_val, dim=-1).mean().item())
    assert mean_cos > 0.90, f"Expected needle recovery cos > 0.90, got {mean_cos:.4f}"


def test_cli_benchmark_and_strict_lf() -> None:
    report = run_kernel_benchmark(device="cpu", warmup=1, iters=2)
    assert report["device"] == "cpu"
    assert report["nvfp4_lorc_gemv"]["max_abs_err"] < 1e-4
    assert report["nvfp4_lorc_gemv"]["lorc_cos"] > 0.99
    assert report["bitnet158_lut243_gemv"]["max_abs_err"] < 1e-4
    assert report["hierarchical_xnor_k4v2_flash_decode"]["max_abs_err_same_indices"] < 1e-4

    buf_info = io.StringIO()
    with redirect_stdout(buf_info):
        assert cli_main([]) == 0
    info_payload = json.loads(buf_info.getvalue())
    assert info_payload["analytical_4m_index"]["l1_total_mib_all_layers"] == 40.0

    buf_bench = io.StringIO()
    with redirect_stdout(buf_bench):
        assert cli_main(["--device", "cpu", "--bench", "--iters", "2"]) == 0
    bench_payload = json.loads(buf_bench.getvalue())
    assert bench_payload["nvfp4_lorc_gemv"]["max_abs_err"] < 1e-4

    # Strict LF hygiene on both Sprint 1 files
    for rel in ("qwen_learning/blackwell_triton_kernels.py", "tests/test_blackwell_triton_kernels.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"


@pytest.mark.skipif(
    sys.platform == "win32" or not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="Live Triton CUDA parity runs on Linux CUDA hosts (DGX Spark GB10 sm_121); Windows 5090 stays hands-off",
)
def test_cuda_triton_live_parity_on_spark_gb10() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(777)

    # 1. Signed FWHT Triton vs Torch
    x_fwht = torch.randn((8, 512), dtype=torch.float32, device=dev)
    signs = torch.randint(0, 2, (512,), dtype=torch.float32, device=dev) * 2.0 - 1.0
    y_fwht_tri = triton_signed_fwht(x_fwht, signs=signs, force_torch=False)
    y_fwht_ref = triton_signed_fwht(x_fwht, signs=signs, force_torch=True)
    assert float((y_fwht_tri - y_fwht_ref).abs().max().item()) < 1e-4

    # 2. NVFP4 + Rank-16 LoRC GEMV Triton vs Torch
    w1 = torch.randn((512, 512), dtype=torch.float32, device=dev) * 0.04
    bundle, _ = BlackwellNVFP4Microscaler.quantize_lorc_nvfp4(w1, svd_rank=16, block_size=16, seed=7)
    x1 = torch.randn((2, 512), dtype=torch.float32, device=dev)
    b1 = torch.randn((512,), dtype=torch.float32, device=dev) * 0.01
    y1_tri = triton_fwht_nvfp4_lorc_gemv(x1, bundle, bias=b1, force_torch=False)
    y1_ref = triton_fwht_nvfp4_lorc_gemv(x1, bundle, bias=b1, force_torch=True)
    assert float((y1_tri - y1_ref).abs().max().item()) < 1e-3

    # 3. BitNet-1.58 LUT-243 GEMV Triton vs Torch
    w2 = torch.randn((384, 512), dtype=torch.float32, device=dev) * 0.04
    pw = HadamardTernaryBitNet158.quantize_pack(w2, use_hadamard=True, seed=7)
    x2 = torch.randn((2, 512), dtype=torch.float32, device=dev)
    b2 = torch.randn((384,), dtype=torch.float32, device=dev) * 0.01
    y2_tri = triton_bitnet158_lut243_gemv(x2, pw, bias=b2, force_torch=False)
    y2_ref = triton_bitnet158_lut243_gemv(x2, pw, bias=b2, force_torch=True)
    assert float((y2_tri - y2_ref).abs().max().item()) < 1e-3

    # 4. Hierarchical XNOR + K4/V2 Flash-Decode Triton vs Torch
    k3 = torch.randn((2, 2048, 256), dtype=torch.float32, device=dev)
    v3 = torch.randn((2, 2048, 256), dtype=torch.float32, device=dev)
    q3 = torch.randn((16, 256), dtype=torch.float32, device=dev)
    idx3 = HierarchicalXNORIndex.from_kv(k3, v3, block_size=64, group_size=32)
    sel_fixed = torch.arange(0, 196, device=dev, dtype=torch.long).unsqueeze(0).expand(16, 196)
    y3_tri, tel_fixed = triton_hierarchical_xnor_k4v2_flash_decode(
        q3, idx3, sel_indices_override=sel_fixed, force_torch=False
    )
    y3_ref, _ = triton_hierarchical_xnor_k4v2_flash_decode(
        q3, idx3, sel_indices_override=sel_fixed, force_torch=True
    )
    assert tel_fixed["triton_flash_decode_used"] is True
    assert float((y3_tri - y3_ref).abs().max().item()) < 1e-3

    # Full 2-level Triton XNOR + K4/V2 path
    _, tel_full = triton_hierarchical_xnor_k4v2_flash_decode(q3, idx3, top_m_blocks=16, top_b_distant=128)
    assert tel_full["hierarchical_used"] is True
    assert tel_full["triton_xnor_used"] is True
    assert tel_full["triton_flash_decode_used"] is True


def test_blocked_signed_fwht_zero_pad_llm_widths() -> None:
    torch.manual_seed(801)
    # Native zero-pad LLM widths: 192 (blk=64), 1536, 5120, 7168, 18432 (blk=256)
    for width, blk in ((192, 64), (1536, 256), (5120, 256), (7168, 256), (18432, 256)):
        x = torch.randn((2, width), dtype=torch.float32)
        signs_full = torch.randint(0, 2, (width,), dtype=torch.float32) * 2.0 - 1.0
        y_fwd = triton_signed_fwht(x, signs=signs_full, block_size=blk, inverse=False, force_torch=True)
        y_ref = _blocked_fwht(x, block_h=blk, signs=signs_full, inverse=False)
        assert float((y_fwd - y_ref).abs().max().item()) < 1e-5

        x_rt = triton_signed_fwht(y_fwd, signs=signs_full, block_size=blk, inverse=True, force_torch=True)
        assert float((x_rt - x).abs().max().item()) < 1e-5

    # Per-block broadcast signs of shape (block_size,) also round-trip cleanly
    x_b = torch.randn((3, 1536), dtype=torch.float32)
    signs_blk = torch.randint(0, 2, (256,), dtype=torch.float32) * 2.0 - 1.0
    yb = triton_signed_fwht(x_b, signs=signs_blk, block_size=256, inverse=False, force_torch=True)
    xb_rt = triton_signed_fwht(yb, signs=signs_blk, block_size=256, inverse=True, force_torch=True)
    assert float((xb_rt - x_b).abs().max().item()) < 1e-5

    with pytest.raises(ValueError, match="divisible"):
        triton_signed_fwht(torch.randn(2, 300), block_size=256)


def test_triton_fwht_e8_gemv_exact_parity_all_modes_and_ast() -> None:
    import ast

    torch.manual_seed(802)
    # Test zero-pad non-power-of-2 width 192 AND non-multiple-of-8 width 130 across all 3 E8 modes
    for m, n in ((96, 192), (72, 130)):
        w = torch.randn((m, n), dtype=torch.float32) * 0.05
        act = torch.randn((32, n), dtype=torch.float32)
        act[:, :4] *= 5.0
        bias = torch.randn((m,), dtype=torch.float32) * 0.01
        x1 = torch.randn((n,), dtype=torch.float32)
        x3 = torch.randn((2, 3, n), dtype=torch.float32)

        for mode in ("e8_2bit", "e8_1p6bit", "e8_1bit"):
            pkg = ActivationWeightedE8Compressor.compress(
                w,
                mode=mode,
                tower_rank=8,
                activations=act,
                use_so8_alignment=(mode == "e8_2bit"),
                cubic_gamma=0.03 if mode != "e8_1bit" else 0.02,
                orbit_radii="auto" if mode == "e8_1bit" else None,
                dual_lattice_mode="e8_1bit" if (mode == "e8_1bit" and n == 192) else None,
                seed=2026,
            )
            w_deq = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")

            y1_fused = triton_fwht_e8_gemv(x1, pkg, bias=bias, force_torch=True)
            y1_ref = F.linear(x1, w_deq, bias)
            assert y1_fused.shape == (m,)
            assert float((y1_fused - y1_ref).abs().max().item()) < 1e-4

            y3_fused = triton_fwht_e8_gemv(x3, pkg, bias=bias, force_torch=True)
            y3_ref = F.linear(x3, w_deq, bias)
            assert y3_fused.shape == (2, 3, m)
            assert float((y3_fused - y3_ref).abs().max().item()) < 1e-4

            # ActivationWeightedE8Compressor.linear_forward routes through triton_fwht_e8_gemv
            y3_lf = ActivationWeightedE8Compressor.linear_forward(x3, pkg, bias=bias, backend="pytorch")
            assert float((y3_lf - y3_ref).abs().max().item()) < 1e-4

    # Verify all Sprint 3 Triton kernels are defined cleanly in blackwell_triton_kernels.py
    tree = ast.parse((REPO_ROOT / "qwen_learning" / "blackwell_triton_kernels.py").read_text(encoding="utf-8"))
    jit_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
    }
    for req in (
        "_triton_blocked_signed_fwht_kernel",
        "_triton_e8_2bit_gemv_kernel",
        "_triton_e8_1p6bit_gemv_kernel",
        "_triton_e8_1bit_gemv_kernel",
    ):
        assert req in jit_names, f"Missing Triton kernel {req}"


def test_sprint4_triton_e8_sparse_zero_skip_and_spin8_parity_and_ast() -> None:
    import ast

    torch.manual_seed(804)
    m, n = 96, 256
    w = torch.randn((m, n), dtype=torch.float32) * 0.05
    bias = torch.randn((m,), dtype=torch.float32) * 0.01
    x1 = torch.randn((n,), dtype=torch.float32)
    x2 = torch.randn((3, n), dtype=torch.float32)

    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        pkg = ActivationWeightedE8Compressor.compress(
            w,
            mode=mode,
            tower_rank=8,
            use_hadamard=True,
            use_spin8_rotors=True,
            spin8_row_group_size=32,
            zero_tile_skip_ratio=0.25,
            cubic_gamma=0.02,
            seed=2026,
        )
        w_deq = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
        y1_fused = triton_fwht_e8_gemv(x1, pkg, bias=bias, force_torch=True)
        y1_ref = F.linear(x1, w_deq, bias)
        assert float((y1_fused - y1_ref).abs().max().item()) < 1e-4

        y2_fused = triton_fwht_e8_gemv(x2, pkg, bias=bias, force_torch=True)
        y2_ref = F.linear(x2, w_deq, bias)
        assert float((y2_fused - y2_ref).abs().max().item()) < 1e-4

    # Verify all 5 Sprint 4 Barrier #2 @triton.jit kernels exist in blackwell_triton_kernels.py
    tree = ast.parse((REPO_ROOT / "qwen_learning" / "blackwell_triton_kernels.py").read_text(encoding="utf-8"))
    jit_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
    }
    for req in (
        "_triton_octonion_mul_inline",
        "_triton_e8_sparse_spin8_gemv_kernel",
        "_triton_persistent_moe_b1_megakernel",
        "_triton_grouped_moe_b1_gate_up_kernel",
        "_triton_grouped_moe_b1_down_scatter_kernel",
    ):
        assert req in jit_names, f"Missing Sprint 4 Triton kernel {req}"


def test_sprint4_persistent_and_grouped_moe_b1_megakernel_exact_parity() -> None:
    torch.manual_seed(805)
    e_cnt, d_model = 16, 128

    # 1. Persistent 1-launch SMEM megakernel for Qwen4-35B-A3B H=512 AND upper SMEM ceiling H=2048
    router = EntropyAdaptiveMoERouter(tiers=(2, 4, 8), entropy_thresholds=(0.45, 0.78), min_mass_floor=0.90)
    for h_inter in (512, 2048):
        x = torch.randn((1, d_model), dtype=torch.float32)
        logits = torch.randn((1, e_cnt), dtype=torch.float32) * 0.4  # high-entropy -> Top-8 active
        rt = router.route(logits)
        e_up = torch.randn((e_cnt, h_inter, d_model), dtype=torch.float32) * 0.05
        e_dn = torch.randn((e_cnt, d_model, h_inter), dtype=torch.float32) * 0.05
        e_gt = torch.randn((e_cnt, h_inter, d_model), dtype=torch.float32) * 0.05

        for gate in (e_gt, None):
            y_ref = EntropyAdaptiveMoERouter.execute_dense_moe(
                x, rt.topk_indices, rt.topk_weights, e_up, e_dn, experts_gate=gate, use_megakernel=False
            )
            y_1l, meta_1l = triton_persistent_moe_b1_megakernel(
                x, rt.topk_indices[0], rt.topk_weights[0], e_up, e_dn,
                experts_gate=gate, prefer_1launch=True, force_torch=True,
            )
            assert y_1l.shape == (1, d_model)
            assert float((y_1l - y_ref).abs().max().item()) < 1e-4
            assert meta_1l["launch_count"] == 1
            assert meta_1l["smem_inter_bytes"] == h_inter * 4
            assert meta_1l["active_experts"] == int(rt.active_k[0].item())
            if gate is not None and meta_1l["active_experts"] >= 4:
                assert meta_1l["naive_launches_saved"] >= 19

            # 2-launch grouped megakernel exact parity on the exact same inputs
            y_2l, meta_2l = triton_grouped_moe_b1_megakernel(
                x[0], rt.topk_indices[0], rt.topk_weights[0], e_up, e_dn,
                experts_gate=gate, force_torch=True,
            )
            assert y_2l.shape == (d_model,)
            assert float((y_2l - y_ref[0]).abs().max().item()) < 1e-4
            assert meta_2l["launch_count"] == 2
            assert meta_2l["smem_inter_bytes"] == 0

    # 2. Automatic 2-launch fallback when H > 2048 (e.g. H=2560 exceeds 8 KB 1-launch SMEM cap) + zero-weighted slots
    h_big = 2560
    x_b = torch.randn((d_model,), dtype=torch.float32)
    e_up_b = torch.randn((8, h_big, d_model), dtype=torch.float32) * 0.04
    e_dn_b = torch.randn((8, d_model, h_big), dtype=torch.float32) * 0.04
    e_gt_b = torch.randn((8, h_big, d_model), dtype=torch.float32) * 0.04
    ids_sparse = torch.tensor([0, 3, 5, 7, 1, 2, 4, 6], dtype=torch.int64)
    w_sparse = torch.tensor([0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    y_big, meta_big = triton_persistent_moe_b1_megakernel(
        x_b, ids_sparse, w_sparse, e_up_b, e_dn_b, experts_gate=e_gt_b, prefer_1launch=True, force_torch=True
    )
    y_big_ref = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_b.unsqueeze(0), ids_sparse.unsqueeze(0), w_sparse.unsqueeze(0),
        e_up_b, e_dn_b, experts_gate=e_gt_b, use_megakernel=False,
    )[0]
    assert float((y_big - y_big_ref).abs().max().item()) < 1e-4
    assert meta_big["launch_count"] == 2
    assert meta_big["active_experts"] == 4
    assert meta_big["naive_launches_saved"] == 18

    # 3. All-zero weights no-op + B>1 shape guard
    y_noop, meta_noop = triton_persistent_moe_b1_megakernel(
        x_b, ids_sparse, torch.zeros_like(w_sparse), e_up_b, e_dn_b, force_torch=True
    )
    assert meta_noop["launch_count"] == 0
    assert float(y_noop.abs().max().item()) == 0.0
    with pytest.raises(ValueError, match="B=1"):
        triton_persistent_moe_b1_megakernel(
            torch.randn((2, d_model)), ids_sparse, w_sparse, e_up_b, e_dn_b, force_torch=True
        )
