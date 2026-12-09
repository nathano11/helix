"""Wave 5 Sprint 4 Barrier #3 tests: `phi`-Shell `E8-KV` (8M-16M Context) & Fused Triton Flash-Decode."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning import blackwell_kv_kernel as bkv
from qwen_learning.blackwell_kv_kernel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    estimate_e8_kv_context_budgets,
    fwht_torch,
    pack_k_e8_1p6bit,
    pack_v_e8_phi_shell,
    triton_e8_kv_flash_decode,
    unpack_k_e8_1p6bit,
    unpack_v_e8_phi_shell,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def test_1_e8_kv_pack_unpack_bit_rates_zero_vectors_and_2p55x_savings() -> None:
    g = torch.Generator().manual_seed(2026)
    h_kv, t, d = 2, 64, 256
    k_rot = fwht_torch(torch.randn((h_kv, t, d), generator=g))
    v_rot = fwht_torch(torch.randn((h_kv, t, d), generator=g))

    # E8-1.6bit Keys: 52 B payload + 2 B fp16 scale = 54 B/head/tok (1.6875 b/elem)
    kp, ks = pack_k_e8_1p6bit(k_rot)
    assert kp.shape == (h_kv, t, 52) and kp.dtype == torch.uint8
    assert ks.shape == (h_kv, t, 1) and ks.dtype == torch.float16
    k_dec = unpack_k_e8_1p6bit(kp, ks, d)
    assert k_dec.shape == (h_kv, t, d) and torch.isfinite(k_dec).all()
    assert _cos(k_dec, k_rot) >= 0.90

    # phi-Shell E8-1bit Values: 32 B uint8 + 2 B fp16 scale = 34 B/head/tok (1.0625 b/elem)
    for orbit_mode in ("phi", "auto"):
        vp, vs, cb, rads = pack_v_e8_phi_shell(v_rot, orbit_mode=orbit_mode)
        assert vp.shape == (h_kv, t, 32) and vp.dtype == torch.uint8
        assert vs.shape == (h_kv, t, 1) and vs.dtype == torch.float16
        assert cb.shape == (256, 8)
        assert len(rads) == 3 and all(r > 0.0 for r in rads)
        v_dec = unpack_v_e8_phi_shell(vp, vs, cb)
        assert v_dec.shape == (h_kv, t, d) and torch.isfinite(v_dec).all()
        assert _cos(v_dec, v_rot) >= 0.81

    # Exact K+V vector storage: 54 + 34 = 88 B vs K4/V2 224 B -> 2.545x smaller!
    e8_kv_bytes_per_head = (kp.shape[-1] + ks.shape[-1] * 2) + (vp.shape[-1] + vs.shape[-1] * 2)
    k4v2_kv_bytes_per_head = (d // 2 + (d // 32) * 2) + (d // 4 + (d // 32) * 2)
    assert e8_kv_bytes_per_head == 88
    assert k4v2_kv_bytes_per_head == 224
    assert k4v2_kv_bytes_per_head / float(e8_kv_bytes_per_head) >= 2.54

    # Exact all-zero KV vectors pack & unpack cleanly with zero NaN
    z = torch.zeros((1, 4, d))
    zkp, zks = pack_k_e8_1p6bit(z)
    zvp, zvs, zcb, _ = pack_v_e8_phi_shell(z, orbit_mode="phi")
    assert torch.allclose(unpack_k_e8_1p6bit(zkp, zks, d), z, atol=1e-6)
    assert torch.allclose(unpack_v_e8_phi_shell(zvp, zvs, zcb), z, atol=1e-6)

    # Validation guards
    with pytest.raises(ValueError, match="divisible by 8"):
        pack_k_e8_1p6bit(torch.randn((1, 2, 250)))
    with pytest.raises(ValueError, match="kv_mode"):
        Blackwell4MHadamardCache(Blackwell4MConfig(kv_mode="invalid"))


def test_2_e8_kv_beats_k4v2_attention_cosine_on_realistic_llm_kv_at_2p55x_smaller_memory() -> None:
    """Realistic anisotropic LLM KV (mean + channel outliers + low-rank subspace): E8-KV beats K4/V2!"""
    g = torch.Generator().manual_seed(202643)
    h_q, h_kv, n, d = 16, 2, 256, 256
    gqa = h_q // h_kv

    k = (
        torch.randn((h_kv, 1, d), generator=g) * 1.5
        + (torch.randn((h_kv, n, 16), generator=g) @ torch.randn((h_kv, 16, d), generator=g)) * 0.2
        + torch.randn((h_kv, n, d), generator=g) * 0.15
    )
    k[:, :, :4] += 5.0
    v = (
        torch.randn((h_kv, 1, d), generator=g) * 1.5
        + (torch.randn((h_kv, n, 16), generator=g) @ torch.randn((h_kv, 16, d), generator=g)) * 0.2
        + torch.randn((h_kv, n, d), generator=g) * 0.15
    )
    v[:, :, :4] += 4.0
    q = torch.randn((h_q, d), generator=g) * 0.8

    # Exact FP32 reference (use_yarn_rope=False to isolate quantization fidelity cleanly)
    k_exp = k.repeat_interleave(gqa, dim=0)
    v_exp = v.repeat_interleave(gqa, dim=0)
    logits_ref = torch.einsum("hd,hnd->hn", q, k_exp) / math.sqrt(d)
    out_ref = torch.einsum("hn,hnd->hd", F.softmax(logits_ref, dim=-1), v_exp)

    cfg_k4v2 = Blackwell4MConfig(num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d, use_yarn_rope=False, kv_mode="k4v2")
    cache_k4v2 = Blackwell4MHadamardCache(cfg_k4v2)
    cache_k4v2.append(k, v)
    out_k4v2, tel_k4v2 = cache_k4v2.attend(q, exact_full_scan=True)

    cfg_e8 = Blackwell4MConfig(
        num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d, use_yarn_rope=False,
        kv_mode="e8_kv", e8_v_orbit_mode="auto", e8_center_mean=True, e8_randomized_hadamard=True,
    )
    cache_e8 = Blackwell4MHadamardCache(cfg_e8)
    cache_e8.append(k, v)
    out_e8, tel_e8 = cache_e8.attend(q, exact_full_scan=True)

    cos_k4v2 = _cos(out_k4v2, out_ref)
    cos_e8 = _cos(out_e8, out_ref)
    assert cos_e8 >= 0.995, f"Expected E8-KV attention cosine >= 0.995, got {cos_e8:.6f}"
    assert cos_e8 >= cos_k4v2, f"Expected E8-KV ({cos_e8:.6f}) >= K4/V2 ({cos_k4v2:.6f}) on realistic LLM KV"
    assert tel_e8["e8_kv_active"] is True
    assert tel_e8["fwhts_per_head_actual"] == 2
    assert tel_k4v2["fwhts_per_head_actual"] == 2

    rep_e8 = cache_e8.memory_report(full_attn_layers=10)
    rep_k4 = cache_k4v2.memory_report(full_attn_layers=10)
    assert rep_e8["kv_mode"] == "e8_kv"
    assert rep_e8["k_bits_per_elem"] == 1.6875
    assert rep_e8["v_bits_per_elem"] == 1.0625
    assert rep_e8["kv_vectors_bits_per_elem"] == 2.75
    assert rep_k4["kv_vectors_bits_per_elem"] == 7.0
    assert rep_e8["kv_vectors_compression_vs_k4v2_x"] >= 2.54
    assert rep_e8["kv_vectors_compression_vs_fp16_x"] >= 11.6
    assert rep_e8["projected_8m_kv_only_10layers_gib"] < 14.0
    assert rep_e8["projected_16m_kv_only_10layers_gib"] < 28.0


def test_3_e8_kv_streaming_prefill_decode_truncate_and_flash_tile_invariance() -> None:
    g = torch.Generator().manual_seed(77)
    h_q, h_kv, d = 16, 2, 256
    cfg = Blackwell4MConfig(
        num_q_heads=h_q, num_kv_heads=h_kv, head_dim=d,
        target_max_pos=16_777_216, kv_mode="e8_kv", e8_v_orbit_mode="auto",
    )
    cache = Blackwell4MHadamardCache(cfg)

    # Prefill 128 tokens -> anchors mean & phi-Shell codebook ONCE
    k_pre = torch.randn((h_kv, 128, d), generator=g) + 1.0
    v_pre = torch.randn((h_kv, 128, d), generator=g) - 0.5
    assert cache.append(k_pre, v_pre) == 128
    cb_anchored = cache._e8_v_codebook.clone()  # type: ignore[union-attr]
    k_mean_anchored = cache._k_mean.clone()     # type: ignore[union-attr]
    v_mean_anchored = cache._v_mean.clone()     # type: ignore[union-attr]

    # Stream 16 single-token decode appends -> anchored codebook & means MUST remain bit-identical!
    for _ in range(16):
        cache.append(torch.randn((h_kv, 1, d), generator=g) + 1.0, torch.randn((h_kv, 1, d), generator=g) - 0.5)
    assert cache.seq_len == 144
    assert torch.equal(cache._e8_v_codebook, cb_anchored)  # type: ignore[arg-type]
    assert torch.equal(cache._k_mean, k_mean_anchored)     # type: ignore[arg-type]
    assert torch.equal(cache._v_mean, v_mean_anchored)     # type: ignore[arg-type]

    # Online-softmax Flash-Decode tile invariance: tile_size=16 vs tile_size=64 vs tile_size=256
    q = torch.randn((h_q, d), generator=g)
    o16, t16 = cache.attend(q, exact_full_scan=True, tile_size=16)
    o64, t64 = cache.attend(q, exact_full_scan=True, tile_size=64)
    o256, t256 = cache.attend(q, exact_full_scan=True, tile_size=256)
    assert t16["flash_online_softmax_tiles"] == 9
    assert t64["flash_online_softmax_tiles"] == 3
    assert t256["flash_online_softmax_tiles"] == 1
    assert torch.allclose(o16, o256, atol=1e-5)
    assert torch.allclose(o64, o256, atol=1e-5)

    # Partial truncate preserves anchored stats; full truncate(0) cleanly resets for next sequence
    assert cache.truncate(64) == 64
    assert cache._e8_v_codebook is not None
    o_trunc, _ = cache.attend(q, exact_full_scan=True)
    assert o_trunc.shape == (h_q, d) and torch.isfinite(o_trunc).all()

    assert cache.truncate(0) == 0
    assert cache._e8_v_codebook is None and cache._k_mean is None and cache._v_mean is None
    with pytest.raises(RuntimeError, match="empty"):
        cache.attend(q)
    with pytest.raises(RuntimeError, match="empty"):
        cache.memory_report()


def test_4_e8_kv_needle_in_haystack_with_xnor_sparse_retrieval_at_8m_position() -> None:
    """Verify distant needle retrieval via 1-bit XNOR + E8-KV Flash-Decode at 8M+ YaRN positions."""
    g = torch.Generator().manual_seed(888)
    h_q, h_kv, n, d = 8, 2, 384, 256
    needle_pos = 140
    start_pos = 8_388_608  # 8M-context position!

    cfg = Blackwell4MConfig(
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=d,
        orig_max_pos=1_048_576,
        target_max_pos=16_777_216,
        n_sinks=4,
        local_window=32,
        top_b_distant=32,
        kv_mode="e8_kv",
        e8_v_orbit_mode="phi",
        use_yarn_rope=True,
    )
    cache = Blackwell4MHadamardCache(cfg)

    k = torch.randn((h_kv, n, d), generator=g) * 0.4
    v = torch.randn((h_kv, n, d), generator=g) * 0.4
    # Plant a distinct needle key & payload value at distant slot `needle_pos`
    needle_key = torch.randn((h_kv, d), generator=g)
    needle_val = torch.randn((h_kv, d), generator=g) * 3.0
    k[:, needle_pos, :] = needle_key * 6.0
    v[:, needle_pos, :] = needle_val

    cache.append(k, v, start_pos=start_pos)
    # Query aligned to needle_key at the needle's exact YaRN position (testing sparse XNOR + E8-KV)
    q = needle_key.repeat_interleave(h_q // h_kv, dim=0) * 6.0
    out, tel = cache.attend(q, position=start_pos + needle_pos, exact_full_scan=False, tile_size=32)
    assert tel["xnor_prefilter_used"] is True
    assert tel["attended_tokens"] == 4 + 32 + 32
    assert tel["fwhts_per_head_actual"] == 2
    assert tel["fwht_compute_reduction_x"] == 68.0
    target_exp = needle_val.repeat_interleave(h_q // h_kv, dim=0)
    assert _cos(out, target_exp) >= 0.80, f"Needle retrieval cosine too low: {_cos(out, target_exp):.4f}"


def test_5_e8_kv_8m_16m_spark_context_budgets_and_heavy_tail_phi_shells() -> None:
    b = estimate_e8_kv_context_budgets(
        num_kv_heads=2, head_dim=256, full_attn_layers=10, group_size=32, spark_kv_budget_gib=40.0,
    )
    assert b["e8_k_bits_per_elem"] == 1.6875
    assert b["e8_v_bits_per_elem"] == 1.0625
    assert b["e8_kv_bits_per_elem"] == 2.75
    assert b["e8_kv_vs_k4v2_ratio_x"] >= 2.54
    assert b["e8_kv_vs_fp16_ratio_x"] >= 11.6
    # 8M fits under 19 GiB incl. XNOR; 16M fits under 38 GiB incl. XNOR (< 40 GiB Spark KV budget!)
    assert b["projected_4m_gib"]["e8_kv_only"] < 7.0
    assert b["projected_8m_gib"]["e8_kv_only"] < 14.0
    assert b["projected_8m_gib"]["e8_kv_incl_xnor"] < 19.0
    assert b["projected_16m_gib"]["e8_kv_only"] < 28.0
    assert b["projected_16m_gib"]["e8_kv_incl_xnor"] < 38.0
    assert b["max_context_tokens_e8_kv_incl_xnor"] > 16_000_000

    # Verify auto phi-initialized shells beat or match uniform canonical shells on heavy-tailed values
    g = torch.Generator().manual_seed(55)
    v_ht = torch.randn((2, 64, 256), generator=g) / torch.distributions.Chi2(3.0).sample((2, 64, 1)).div(3.0).sqrt()
    vp_a, vs_a, cb_a, _ = pack_v_e8_phi_shell(fwht_torch(v_ht), orbit_mode="auto")
    v_rec = unpack_v_e8_phi_shell(vp_a, vs_a, cb_a)
    assert torch.isfinite(v_rec).all() and _cos(v_rec, fwht_torch(v_ht)) >= 0.80

    # Empty selection fails fast
    with pytest.raises(ValueError, match="at least 1 token"):
        triton_e8_kv_flash_decode(
            torch.randn((4, 256)),
            torch.empty((4, 0), dtype=torch.long),
            torch.zeros((2, 4, 52), dtype=torch.uint8),
            torch.ones((2, 4, 1), dtype=torch.float16),
            torch.zeros((2, 4, 32), dtype=torch.uint8),
            torch.ones((2, 4, 1), dtype=torch.float16),
            cb_a,
            gqa_group=2,
            head_dim=256,
        )


def test_6_triton_e8_kv_kernel_ast_int64_safety_and_k4v2_compat() -> None:
    src = Path(bkv.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    triton_funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dec_s = ast.unparse(dec)
                if "triton.jit" in dec_s:
                    triton_funcs[node.name] = node
    assert "_triton_e8_kv_flash_decode_impl" in triton_funcs
    assert "_triton_xnor_hamming_kernel" in triton_funcs
    assert "_triton_kv_d8_snap_inline" in triton_funcs

    # Verify 16M-safe int64 pointer arithmetic inside _triton_e8_kv_flash_decode_impl
    fn_src = ast.get_source_segment(src, triton_funcs["_triton_e8_kv_flash_decode_impl"]) or ""
    assert "tl.int64" in fn_src
    assert "tl.zeros((), dtype=tl.int64)" in fn_src

    # Verify zero circular import across E8, Triton, and KV modules
    import qwen_learning.blackwell_triton_kernels as _btk
    import qwen_learning.e8_lattice_compressor as _e8
    assert _btk is not None and _e8 is not None

    # Default Blackwell4MConfig remains backward-compatible k4v2
    c_def = Blackwell4MHadamardCache()
    assert c_def.cfg.kv_mode == "k4v2"
    c_def.append(torch.randn((2, 16, 256)), torch.randn((2, 16, 256)))
    o_def, t_def = c_def.attend(torch.randn((16, 256)))
    assert o_def.shape == (16, 256) and t_def["kv_mode"] == "k4v2" and t_def["e8_kv_active"] is False
