"""Rigorous CPU-verified pytest suite for Wave 17A: Exact Integer IMMA/DP4A E8 Attention & Zero-Drift Q24.40 Online Softmax.

Covers all acceptance criteria on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check (pure-Python 2*E8 codebook, lattice checker & roofline)
  - Exact `2 * E8` integer lattice coordinates (`{-4, -2, -1, 0, 1, 2, 4}`, INT4 & INT8 safe,
    exact parity vs `e8_lattice_compressor.build_e8_shell_256_codebook`)
  - Exact integer `IMMA` / `DP4A` QK dot-product invariance across chunking & D permutations
  - `Q24.40` / `int64` fixed-point `exp2` accuracy & commutative-monoid associativity
  - Exact `0.0` (`0` ULP) bit-exact order invariance across `10,000+` KV blocks, reversed,
    shuffled, multi-way Split-KV, and parallel tree reductions — contrasted directly against
    measurable non-zero FP16 online-softmax drift on the exact same inputs
  - Attention output cosine `>= 0.999` vs exact FP64 reference (canonical `2 * E8` and `phi`-Shell `E8-KV`)
  - Blackwell `sm_120` `IMMA` (`INT8` `2.0x` / `INT4` `4.0x` TOPS vs `FP16`) roofline & HBM savings
  - Exhaustive fail-closed negative controls (`ValueError`) & strict LF verification
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from qwen_learning.blackwell_overdrive_v2 import PhiShellE8KVCache, pack_phi_shell_e8_kv
from qwen_learning.e8_lattice_compressor import build_e8_shell_256_codebook
from qwen_learning.int_imma_zero_drift_attention import (
    EXPONENT_BUCKET_COUNT,
    INT4_MAX,
    INT4_MIN,
    INT64_MAX,
    INT64_MIN,
    Q24_40_ONE,
    Exact2E8Int8KVCache,
    FixedPointOnlineSoftmaxState,
    benchmark_imma_zero_drift_attention,
    build_exact_2e8_int8_codebook,
    build_exact_2e8_int8_codebook_py,
    dp4a_int8_dot_exact,
    estimate_imma_blackwell_roofline,
    fixed_point_exp2_half_q40,
    fixed_point_merge_states,
    fixed_point_online_softmax_attention,
    fp16_online_softmax_attention,
    from_phi_shell_e8_kv,
    imma_e8_int8_qk_scores,
    is_exact_2e8_lattice_tensor,
    is_exact_2e8_lattice_vector_py,
    pack_exact_2e8_int8_kv,
    quantize_symmetric_int8,
    reference_fp64_e8_attention,
)


def _cosine_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    return float(torch.dot(af, bf).item()) / float(af.norm().item() * bf.norm().item())


def test_lazy_torch_and_triton_import() -> None:
    """Importing int_imma_zero_drift_attention and calling pure-Python APIs must NOT import torch/triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.int_imma_zero_drift_attention as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "cb = m.build_exact_2e8_int8_codebook_py(); "
        "assert len(cb) == 256 and all(len(v) == 8 for v in cb); "
        "assert all(m.is_exact_2e8_lattice_vector_py(v) for v in cb); "
        "roof = m.estimate_imma_blackwell_roofline(n_tokens=10_000_000_000); "
        "assert roof['int8_imma_vs_fp16_gain'] == 2.0; "
        "assert roof['int4_imma_vs_fp16_gain'] == 4.0; "
        "assert roof['hbm_bandwidth_reduction_vs_fp16'] > 14.0; "
        "assert 'torch' not in sys.modules, 'pure-Python helpers imported torch'; "
        "assert 'triton' not in sys.modules, 'pure-Python helpers imported triton'; "
        "print('LAZY_WAVE17A_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_WAVE17A_OK" in proc.stdout


def test_exact_2e8_integer_lattice_coordinates() -> None:
    """Canonical 2*E8 codebook entries are exact integers in {-4,-2,-1,0,1,2,4}, INT4-safe, and match E8-256."""
    cb_py = build_exact_2e8_int8_codebook_py()
    assert len(cb_py) == 256
    allowed = {-4, -2, -1, 0, 1, 2, 4}
    for idx, vec in enumerate(cb_py):
        assert len(vec) == 8
        assert set(vec).issubset(allowed)
        assert all(INT4_MIN <= x <= INT4_MAX for x in vec)
        assert is_exact_2e8_lattice_vector_py(vec), f"Row {idx} failed 2*E8 lattice check: {vec}"
        norm_sq = sum(x * x for x in vec)
        if idx < 240:
            assert norm_sq == 8, f"Shell-1 row {idx} expected ||2c||^2=8, got {norm_sq}"
        else:
            assert norm_sq == 16, f"Shell-2 row {idx} expected ||2c||^2=16, got {norm_sq}"

    # Negative checks on non-E8 integer vectors
    assert not is_exact_2e8_lattice_vector_py((1, 0, 0, 0, 0, 0, 0, 0))  # mixed parity
    assert not is_exact_2e8_lattice_vector_py((2, 0, 0, 0, 0, 0, 0, 0))  # sum == 2 mod 4
    assert not is_exact_2e8_lattice_vector_py((-1, 1, 1, 1, 1, 1, 1, 1))  # odd number of minus signs (sum=6)
    assert not is_exact_2e8_lattice_vector_py((2, 2, 0, 0, 0, 0, 0))  # wrong length

    # Exact bit-for-bit agreement with 2.0 * e8_lattice_compressor.build_e8_shell_256_codebook()
    cb_i8 = build_exact_2e8_int8_codebook()
    assert cb_i8.shape == (256, 8) and cb_i8.dtype == torch.int8
    assert is_exact_2e8_lattice_tensor(cb_i8)
    cb_ref = build_e8_shell_256_codebook(device="cpu", dtype=torch.float64, shell_radii=None) * 2.0
    assert float((cb_i8.to(torch.float64) - cb_ref).abs().max().item()) == 0.0

    # Packing dense K/V yields unpacked int8 coordinates strictly in 2*E8
    g = torch.Generator().manual_seed(1702)
    k = torch.randn((2, 32, 64), generator=g)
    v = torch.randn((2, 32, 64), generator=g)
    cache = pack_exact_2e8_int8_kv(k, v)
    assert cache.exact_2e8 is True
    assert cache.k_cb_scale == 0.5 and cache.v_cb_scale == 0.5
    k_i8 = cache.unpack_k_int8()
    v_i8 = cache.unpack_v_int8()
    assert k_i8.dtype == torch.int8 and v_i8.dtype == torch.int8
    assert is_exact_2e8_lattice_tensor(k_i8.reshape(-1, 8))
    assert is_exact_2e8_lattice_tensor(v_i8.reshape(-1, 8))
    assert int(k_i8.abs().max().item()) <= 4
    assert int(v_i8.abs().max().item()) <= 4


def test_imma_dp4a_int8_qk_scores_exact_order_invariance() -> None:
    """IMMA/DP4A int8xint8->int32/int64 dot products are 0-ULP invariant under chunking & D permutations."""
    g = torch.Generator().manual_seed(1703)
    a_i8 = torch.randint(-127, 128, (5, 128), generator=g, dtype=torch.int8)
    b_i8 = torch.randint(-4, 5, (5, 128), generator=g, dtype=torch.int8)

    base_32 = dp4a_int8_dot_exact(a_i8, b_i8, chunk_d=128, accumulator_dtype="int32")
    base_64 = dp4a_int8_dot_exact(a_i8, b_i8, chunk_d=128, accumulator_dtype="int64")
    assert base_32.dtype == torch.int32 and base_64.dtype == torch.int64
    assert torch.equal(base_32.to(torch.int64), base_64)

    rev_d = list(reversed(range(128)))
    shuf_d1 = torch.randperm(128, generator=g).tolist()
    shuf_d2 = torch.randperm(128, generator=g).tolist()
    for chunk_d in (1, 4, 8, 16, 32, 64):
        for perm in (None, rev_d, shuf_d1, shuf_d2):
            got = dp4a_int8_dot_exact(a_i8, b_i8, chunk_d=chunk_d, d_perm=perm, accumulator_dtype="int32")
            assert torch.equal(got, base_32), f"Drift for chunk_d={chunk_d}, perm={perm is not None}"

    # Full GQA QK scores over Exact2E8Int8KVCache and PhiShellE8KVCache (batched & unbatched)
    h_q, h_kv, n_tok, d = 8, 2, 128, 64
    q_b = torch.randn((2, h_q, d), generator=g)
    k_raw = torch.randn((h_kv, n_tok, d), generator=g)
    v_raw = torch.randn((h_kv, n_tok, d), generator=g)
    exact_cache = pack_exact_2e8_int8_kv(k_raw, v_raw)
    phi_cache = pack_phi_shell_e8_kv(k_raw, v_raw)

    perm_64 = torch.randperm(d, generator=g).tolist()
    for cache_obj in (exact_cache, phi_cache):
        res_full = imma_e8_int8_qk_scores(q_b, cache_obj, chunk_d=d)
        res_dp4a = imma_e8_int8_qk_scores(q_b, cache_obj, chunk_d=4, d_perm=perm_64)
        res_rev = imma_e8_int8_qk_scores(q_b, cache_obj, chunk_d=8, d_perm=list(reversed(range(d))))
        assert torch.equal(res_full.dots_i32, res_dp4a.dots_i32)
        assert torch.equal(res_full.dots_i32, res_rev.dots_i32)
        assert torch.equal(res_full.dots_i64, res_dp4a.dots_i64)
        assert torch.equal(res_full.scores_f64, res_dp4a.scores_f64)

    # Unbatched 2D q matches batch index 0 bit-for-bit
    res_unb = imma_e8_int8_qk_scores(q_b[0], exact_cache, chunk_d=4)
    res_bat = imma_e8_int8_qk_scores(q_b, exact_cache, chunk_d=4)
    assert res_unb.dots_i32.shape == (h_q, n_tok)
    assert torch.equal(res_unb.dots_i32, res_bat.dots_i32[0])
    assert torch.equal(res_unb.scores_f64, res_bat.scores_f64[0])

    # Raw int8 K path matches Exact2E8Int8KVCache bit-for-bit
    res_raw = imma_e8_int8_qk_scores(
        q_b[0],
        exact_cache.unpack_k_int8(),
        k_scales=exact_cache.k_scales,
        k_cb_scale=0.5,
        chunk_d=4,
    )
    assert res_raw.exact_2e8 is True
    assert torch.equal(res_raw.dots_i32, res_unb.dots_i32)
    assert torch.equal(res_raw.scores_f64, res_unb.scores_f64)


def test_q24_40_exp2_precision_and_monoid_laws() -> None:
    """Verify Q24.40 integer exp2 precision (< 2e-11) and exact commutative-monoid laws."""
    f = torch.linspace(0.0, 1.0 - 1e-12, 20_000, dtype=torch.float64)
    got = fixed_point_exp2_half_q40(f)
    ref = torch.round(torch.pow(2.0, f - 1.0) * float(Q24_40_ONE)).to(torch.int64)
    max_rel_err = float(((got - ref).abs().to(torch.float64) / ref.to(torch.float64)).max().item())
    assert max_rel_err < 2.0e-11, f"Q24.40 exp2 relative error too large: {max_rel_err}"

    # Direct commutative & associative monoid check across wide exponent shifts
    def _mk_state(b_l: int, b_o: int, seed_val: int) -> FixedPointOnlineSoftmaxState:
        gen = torch.Generator().manual_seed(seed_val)
        return FixedPointOnlineSoftmaxState(
            b_l_max=torch.tensor([[b_l]], dtype=torch.int64),
            l_buckets=torch.randint(1, 1 << 40, (1, 1, EXPONENT_BUCKET_COUNT), generator=gen, dtype=torch.int64),
            has_l=torch.tensor([[True]]),
            b_o_max=torch.tensor([[b_o]], dtype=torch.int64),
            o_buckets=torch.randint(-(1 << 39), 1 << 39, (1, 1, EXPONENT_BUCKET_COUNT, 16), generator=gen, dtype=torch.int64),
            has_o=torch.tensor([[True]]),
            token_count=7,
        )

    s1 = _mk_state(-5, -3, 11)
    s2 = _mk_state(2, 4, 22)
    s3 = _mk_state(0, -1, 33)

    # Commutativity: s1 (+) s2 == s2 (+) s1
    m12 = fixed_point_merge_states(s1, s2)
    m21 = fixed_point_merge_states(s2, s1)
    assert torch.equal(m12.b_l_max, m21.b_l_max)
    assert torch.equal(m12.l_buckets, m21.l_buckets)
    assert torch.equal(m12.b_o_max, m21.b_o_max)
    assert torch.equal(m12.o_buckets, m21.o_buckets)

    # Associativity: (s1 (+) s2) (+) s3 == s1 (+) (s2 (+) s3)
    left_assoc = fixed_point_merge_states(fixed_point_merge_states(s1, s2), s3)
    right_assoc = fixed_point_merge_states(s1, fixed_point_merge_states(s2, s3))
    assert torch.equal(left_assoc.b_l_max, right_assoc.b_l_max)
    assert torch.equal(left_assoc.l_buckets, right_assoc.l_buckets)
    assert torch.equal(left_assoc.b_o_max, right_assoc.b_o_max)
    assert torch.equal(left_assoc.o_buckets, right_assoc.o_buckets)


def test_zero_drift_order_invariance_10k_blocks_vs_fp16_drift() -> None:
    """10,240 KV blocks: Q24.40 fixed-point has EXACT 0.0 drift while FP16 online softmax drifts."""
    g = torch.Generator().manual_seed(1704)
    n_tokens, h_q, h_kv, head_dim = 10_240, 4, 2, 64
    q = torch.randn((1, h_q, head_dim), generator=g, dtype=torch.float32)
    k_raw = torch.randn((h_kv, n_tokens, head_dim), generator=g, dtype=torch.float32) * 0.75
    v_raw = torch.randn((h_kv, n_tokens, head_dim), generator=g, dtype=torch.float32) * 0.75
    cache = pack_exact_2e8_int8_kv(k_raw, v_raw)

    rev_perm = list(reversed(range(n_tokens)))
    shuf_perm_1 = torch.randperm(n_tokens, generator=g).tolist()
    shuf_perm_2 = torch.randperm(n_tokens, generator=g).tolist()
    d_perm = torch.randperm(head_dim, generator=g).tolist()

    # Baseline sequential schedule (block_size=64 -> 160 blocks)
    out_seq = fixed_point_online_softmax_attention(
        q, cache, block_size=64, schedule="sequential", out_dtype=torch.float64
    )

    # All alternative orderings & schedules MUST match bit-for-bit (0.0 drift, 0 ULP)!
    variants = [
        ("reverse_blk64", dict(block_size=64, schedule="reverse")),
        ("reverse_tok_blk37", dict(block_size=37, schedule="sequential", token_permutation=rev_perm)),
        ("shuffled_blk53", dict(block_size=53, schedule="shuffled", shuffle_seed=99)),
        ("split_kv_4", dict(block_size=64, schedule="split_kv", num_splits=4)),
        (
            "split_kv_16_shuf_dperm",
            dict(
                block_size=29,
                schedule="split_kv",
                num_splits=16,
                token_permutation=shuf_perm_1,
                chunk_d=4,
                d_perm=d_perm,
            ),
        ),
        (
            "split_kv_32_shuf",
            dict(block_size=17, schedule="split_kv", num_splits=32, token_permutation=shuf_perm_2),
        ),
    ]
    for name, kwargs in variants:
        cand = fixed_point_online_softmax_attention(q, cache, out_dtype=torch.float64, **kwargs)
        drift = float((out_seq - cand).abs().max().item())
        assert drift == 0.0, f"Non-zero drift {drift} for variant {name}"
        assert torch.equal(out_seq, cand), f"Non-zero ULP diff for variant {name}"

    # Explicit 10,240 leaf KV blocks (`block_size=1`) in binary and 4-way parallel trees
    out_tree_bin, det_bin = fixed_point_online_softmax_attention(
        q, cache, block_size=1, schedule="tree", tree_fan_in=2, out_dtype=torch.float64, return_details=True
    )
    out_tree_4way_shuf, det_4way = fixed_point_online_softmax_attention(
        q,
        cache,
        block_size=1,
        schedule="tree",
        tree_fan_in=4,
        token_permutation=shuf_perm_1,
        out_dtype=torch.float64,
        return_details=True,
    )
    assert det_bin["num_blocks"] == n_tokens and det_bin["num_blocks"] >= 10_000
    assert det_4way["num_blocks"] == n_tokens and det_4way["q_format"] == "Q24.40"
    assert torch.equal(out_seq, out_tree_bin)
    assert torch.equal(out_seq, out_tree_4way_shuf)
    assert float((out_seq - out_tree_bin).abs().max().item()) == 0.0
    assert float((out_seq - out_tree_4way_shuf).abs().max().item()) == 0.0

    # Contrast: standard FP16 online softmax MUST show measurable non-zero order drift on exact same inputs!
    fp16_seq = fp16_online_softmax_attention(q, cache, block_size=64, schedule="sequential")
    fp16_rev = fp16_online_softmax_attention(q, cache, block_size=64, schedule="reverse")
    fp16_split = fp16_online_softmax_attention(
        q, cache, block_size=64, schedule="split_kv", num_splits=16, token_permutation=shuf_perm_1
    )
    fp16_drift = max(
        float((fp16_seq - fp16_rev).abs().max().item()),
        float((fp16_seq - fp16_split).abs().max().item()),
    )
    assert fp16_drift > 0.0, "Expected measurable FP16 online-softmax order drift on 10,240 tokens"


def test_fp64_reference_cosine_and_edge_cases() -> None:
    """Verify cosine >= 0.999 vs exact FP64 reference across canonical 2*E8, phi-Shell E8, extreme scales & zeros."""
    g = torch.Generator().manual_seed(1705)
    for n_tok, h_q, h_kv, d in ((128, 8, 2, 64), (512, 4, 2, 128)):
        q = torch.randn((2, h_q, d), generator=g, dtype=torch.float32)
        k = torch.randn((h_kv, n_tok, d), generator=g, dtype=torch.float32) * 0.6
        v = torch.randn((h_kv, n_tok, d), generator=g, dtype=torch.float32) * 0.6

        # 1. Canonical exact 2*E8 cache
        exact_cache = pack_exact_2e8_int8_kv(k, v)
        out_exact = fixed_point_online_softmax_attention(q, exact_cache, block_size=32, schedule="tree")
        ref_exact = reference_fp64_e8_attention(q, exact_cache)
        cos_exact = _cosine_f64(out_exact, ref_exact)
        assert cos_exact >= 0.999, f"Canonical 2*E8 cosine {cos_exact} < 0.999"

        # 2. Seamless integration with blackwell_overdrive_v2.PhiShellE8KVCache (phi-spaced radii)
        phi_cache = pack_phi_shell_e8_kv(k, v)
        bridged = from_phi_shell_e8_kv(phi_cache)
        assert bridged.k_codebook_i8.dtype == torch.int8
        out_phi = fixed_point_online_softmax_attention(q, phi_cache, block_size=32, schedule="split_kv", num_splits=4)
        out_phi_rev = fixed_point_online_softmax_attention(q, phi_cache, block_size=19, schedule="reverse")
        assert torch.equal(out_phi, out_phi_rev)
        ref_phi = reference_fp64_e8_attention(q, phi_cache)
        cos_phi = _cosine_f64(out_phi, ref_phi)
        assert cos_phi >= 0.999, f"phi-Shell E8-KV cosine {cos_phi} < 0.999"

        # 3. PhiShellE8KVCache with canonical radii preserves exact_2e8=True!
        canon_radii = (math.sqrt(2.0), math.sqrt(2.0), 2.0)
        canon_phi = pack_phi_shell_e8_kv(k, v, k_radii=canon_radii, v_radii=canon_radii)
        bridged_canon = from_phi_shell_e8_kv(canon_phi)
        assert bridged_canon.exact_2e8 is True
        assert bridged_canon.k_cb_scale == 0.5 and bridged_canon.v_cb_scale == 0.5

    # 4. Wide dynamic range of v_scales (1e-5 to 1e+5) + zero v_scale tokens
    q_s = torch.randn((4, 64), generator=g, dtype=torch.float32)
    k_s = torch.randn((2, 64, 64), generator=g, dtype=torch.float32) * 0.5
    v_s = torch.randn((2, 64, 64), generator=g, dtype=torch.float32) * 0.5
    c_wide = pack_exact_2e8_int8_kv(k_s, v_s)
    wide_vs = torch.pow(10.0, torch.linspace(-5.0, 5.0, 64)).unsqueeze(0).expand(2, 64).clone()
    wide_vs[:, 0::7] = 0.0  # sprinkle exact zero v_scales
    c_wide.v_scales = wide_vs
    out_w_seq = fixed_point_online_softmax_attention(q_s, c_wide, block_size=8, schedule="sequential", out_dtype=torch.float64)
    out_w_rev = fixed_point_online_softmax_attention(q_s, c_wide, block_size=1, schedule="tree", token_permutation=list(reversed(range(64))), out_dtype=torch.float64)
    ref_w = reference_fp64_e8_attention(q_s, c_wide)
    assert torch.equal(out_w_seq, out_w_rev)
    assert _cosine_f64(out_w_seq, ref_w) >= 0.999

    # 5. All-zero query -> uniform average; all-zero v_scales -> exact zero output (no NaN)
    q_zero = torch.zeros((4, 64), dtype=torch.float32)
    out_qz = fixed_point_online_softmax_attention(q_zero, c_wide, block_size=16, schedule="tree", out_dtype=torch.float64)
    ref_qz = reference_fp64_e8_attention(q_zero, c_wide)
    assert float((out_qz - ref_qz).abs().max().item()) < 1e-6

    c_zero_v = pack_exact_2e8_int8_kv(k_s, torch.zeros_like(v_s))
    out_zv = fixed_point_online_softmax_attention(q_s, c_zero_v, block_size=16, schedule="sequential")
    assert torch.all(out_zv == 0.0)


def test_roofline_and_benchmark_verifier() -> None:
    """Verify Blackwell sm_120/sm_121 IMMA roofline (>= 2x INT8, 4x INT4) and full benchmark suite."""
    for dev_key in ("sm_120a_rtx5090", "sm_121a_spark_gb10"):
        roof = estimate_imma_blackwell_roofline(
            n_tokens=10_000_000_000, h_q=32, h_kv=4, head_dim=128, device_key=dev_key
        )
        assert roof["int8_imma_vs_fp16_gain"] == pytest.approx(2.0)
        assert roof["int4_imma_vs_fp16_gain"] == pytest.approx(4.0)
        assert roof["hbm_bandwidth_reduction_vs_fp16"] > 14.0
        assert roof["end_to_end_roofline_speedup_int8"] >= 2.0
        assert roof["canonical_2e8_fits_int4"] is True
        assert roof["hbm_bytes_saved"] > 0

    report = benchmark_imma_zero_drift_attention(n_tokens=10_240, h_q=4, h_kv=2, head_dim=64, seed=1701)
    assert report["all_gates_passed"] is True
    assert report["exact_2e8_verified"] is True
    assert report["kv_blocks_tested_10k_tree"] == 10_240
    assert report["qk_dot_max_diff_across_chunks_and_perms"] == 0
    assert report["max_order_drift"] == 0.0
    assert report["bit_exact_zero_ulp"] is True
    assert report["fp16_max_order_drift"] > 0.0
    assert report["cosine_vs_fp64_exact_2e8"] >= 0.999
    assert report["cosine_vs_fp64_phi_shell_e8"] >= 0.999
    assert report["roofline_sm120_10b_replay"]["int8_imma_vs_fp16_gain"] >= 2.0
    assert report["roofline_sm120_10b_replay"]["int4_imma_vs_fp16_gain"] >= 4.0
    assert all(report["negative_controls"].values())


def test_fail_closed_negative_controls() -> None:
    """Exhaustive fail-closed validation: NaN/Inf, integer overflows, invalid scales & shapes."""
    g = torch.Generator().manual_seed(1706)
    q = torch.randn((1, 4, 32), generator=g)
    k = torch.randn((2, 32, 32), generator=g)
    v = torch.randn((2, 32, 32), generator=g)
    cache = pack_exact_2e8_int8_kv(k, v)

    # 1. NaN / Inf in q, k, v rejected cleanly
    q_nan = q.clone()
    q_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        fixed_point_online_softmax_attention(q_nan, cache)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_symmetric_int8(q_nan)

    q_inf = q.clone()
    q_inf[0, 1, 2] = float("-inf")
    with pytest.raises(ValueError, match="non-finite"):
        imma_e8_int8_qk_scores(q_inf, cache)

    k_nan = k.clone()
    k_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        pack_exact_2e8_int8_kv(k_nan, v)

    # 2. Out-of-range integer operand overflows rejected cleanly
    with pytest.raises(ValueError, match="out-of-range int8"):
        dp4a_int8_dot_exact(
            torch.tensor([128, 0, 0, 0], dtype=torch.int32),
            torch.tensor([1, 1, 1, 1], dtype=torch.int8),
        )
    with pytest.raises(ValueError, match="out-of-range int8"):
        dp4a_int8_dot_exact(
            torch.tensor([-129, 0, 0, 0], dtype=torch.int64),
            torch.tensor([1, 1, 1, 1], dtype=torch.int8),
        )
    with pytest.raises(ValueError, match="out-of-range int8"):
        imma_e8_int8_qk_scores(torch.full((4, 32), 250, dtype=torch.int32), cache)

    # 3. int32 DP4A accumulator overflow rejected (while int64 succeeds exactly!)
    big_a = torch.full((200_000,), 127, dtype=torch.int8)
    big_b = torch.full((200_000,), 127, dtype=torch.int8)
    with pytest.raises(ValueError, match="int32.*overflow"):
        dp4a_int8_dot_exact(big_a, big_b, chunk_d=4096, accumulator_dtype="int32")
    exact_64 = dp4a_int8_dot_exact(big_a, big_b, chunk_d=4096, accumulator_dtype="int64")
    assert int(exact_64.item()) == 200_000 * 127 * 127

    # 4. int64 Q24.40 positive and negative accumulator overflow rejected cleanly
    pos_ovf = FixedPointOnlineSoftmaxState(
        b_l_max=torch.tensor([0], dtype=torch.int64),
        l_buckets=torch.full((1, EXPONENT_BUCKET_COUNT), INT64_MAX - 10, dtype=torch.int64),
        has_l=torch.tensor([True]),
        b_o_max=torch.tensor([0], dtype=torch.int64),
        o_buckets=torch.zeros((1, EXPONENT_BUCKET_COUNT, 8), dtype=torch.int64),
        has_o=torch.tensor([True]),
        token_count=1,
    )
    with pytest.raises(ValueError, match="int64.*overflow"):
        fixed_point_merge_states(pos_ovf, pos_ovf)

    neg_ovf = FixedPointOnlineSoftmaxState(
        b_l_max=torch.tensor([0], dtype=torch.int64),
        l_buckets=torch.ones((1, EXPONENT_BUCKET_COUNT), dtype=torch.int64),
        has_l=torch.tensor([True]),
        b_o_max=torch.tensor([0], dtype=torch.int64),
        o_buckets=torch.full((1, EXPONENT_BUCKET_COUNT, 8), INT64_MIN + 10, dtype=torch.int64),
        has_o=torch.tensor([True]),
        token_count=1,
    )
    with pytest.raises(ValueError, match="int64.*overflow"):
        fixed_point_merge_states(neg_ovf, neg_ovf)

    # 5. Invalid scales (<= 0, NaN, Inf, negative KV scales) rejected cleanly
    for bad_scale in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale"):
            fixed_point_online_softmax_attention(q, cache, scale=bad_scale)

    neg_ks = cache.k_scales.clone()
    neg_ks[0, 3] = -0.1
    bad_k_cache = Exact2E8Int8KVCache(
        cache.k_codes,
        neg_ks,
        cache.v_codes,
        cache.v_scales,
        cache.k_codebook_i8,
        cache.v_codebook_i8,
        cache.k_cb_scale,
        cache.v_cb_scale,
        cache.n_kv_heads,
        cache.seq_len,
        cache.head_dim,
        cache.exact_2e8,
    )
    with pytest.raises(ValueError, match="negative"):
        fixed_point_online_softmax_attention(q, bad_k_cache)

    inf_vs = cache.v_scales.clone()
    inf_vs[1, 0] = float("inf")
    bad_v_cache = Exact2E8Int8KVCache(
        cache.k_codes,
        cache.k_scales,
        cache.v_codes,
        inf_vs,
        cache.k_codebook_i8,
        cache.v_codebook_i8,
        cache.k_cb_scale,
        cache.v_cb_scale,
        cache.n_kv_heads,
        cache.seq_len,
        cache.head_dim,
        cache.exact_2e8,
    )
    with pytest.raises(ValueError, match="non-finite"):
        fixed_point_online_softmax_attention(q, bad_v_cache)

    # 6. Extreme logit overflow, invalid schedules, invalid permutations, bad device_key
    with pytest.raises(ValueError, match="MAX_SAFE_LOGIT_ABS"):
        fixed_point_online_softmax_attention(q * 1.0e12, cache)
    with pytest.raises(ValueError, match="Unsupported schedule"):
        fixed_point_online_softmax_attention(q, cache, schedule="bogus")
    with pytest.raises(ValueError, match="block_size"):
        fixed_point_online_softmax_attention(q, cache, block_size=0)
    with pytest.raises(ValueError, match="permutation"):
        fixed_point_online_softmax_attention(q, cache, token_permutation=[0] * 32)
    with pytest.raises(ValueError, match="Unknown device_key"):
        estimate_imma_blackwell_roofline(device_key="unknown_gpu")


def test_lf_line_endings_in_wave17a_files() -> None:
    """All Wave 17A files must use pure LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/int_imma_zero_drift_attention.py",
        "tests/test_int_imma_zero_drift_attention.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
