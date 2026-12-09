"""Rigorous CPU-verified pytest suite for Wave 16A: Blackwell Overdrive v4.

Covers all 4 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check (pure-Python encoder, PDL DAG, and compound roofline)
  - Pillar 1: `uint64` Register-Bitmask Causal Tree Encoding (`<= 512 B`, bit 63 sign-bit exactness,
              0 dense mask HBM bytes, bit-exact equivalence vs `build_causal_tree_mask`)
  - Pillar 2: Fused Tree-Attention + `phi`-Shell `E8-KV` Online-Dequant (`< 1e-4` parity vs exact
              FP32 dense attention, single prefix KV pass, `N_tree`x amortization, causal isolation)
  - Pillar 3: `torch.library.custom_op` (`register_fake`) + `torch.compile(fullgraph=True)`
              (`0` graph breaks for `torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify`)
  - Pillar 4: Stacked End-to-End Compound Blackwell Roofline Verifier (`E8-KV` + `N_tree`
              amortization + `NVFP4 x E8` Grouped-MoE + `Zero-Logit-HBM` + `PDL` + `5.3x` tree spec)
              and exhaustive fail-closed negative controls + strict LF verification.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.blackwell_overdrive_v4_fp8_async_moe import (
    DEFAULT_SPECULATIVE_TOKENS_PER_STEP,
    MAX_TREE_BITMASK_BYTES,
    MAX_TREE_NODES_U64,
    PhiShellE8KVCache,
    StackedBlackwellV4Config,
    benchmark_blackwell_overdrive_v4,
    build_blackwell_overdrive_v4_pdl_pipeline,
    decode_tree_mask_from_u64,
    encode_tree_ancestors_u64,
    encode_tree_ancestors_u64_py,
    estimate_stacked_blackwell_v4_roofline,
    estimate_tree_bitmask_hbm_savings,
    estimate_tree_flash_e8kv_hbm_traffic,
    pack_phi_shell_e8_kv,
    reference_tree_flash_e8kv_verify,
    register_helix_overdrive_v4_ops,
    triton_tree_flash_e8kv_verify,
)
from qwen_learning.speculative_draft_e8_engine import build_causal_tree_mask


def test_lazy_torch_and_triton_import() -> None:
    """Importing blackwell_overdrive_v4_fp8_async_moe must NOT eagerly import torch or triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.blackwell_overdrive_v4_fp8_async_moe as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "py_masks = m.encode_tree_ancestors_u64_py([-1, 0, 0, 1, 2, 3]); "
        "assert len(py_masks) == 6 and py_masks[5] == ((1 << 0) | (1 << 1) | (1 << 3) | (1 << 5)); "
        "pdl = m.build_blackwell_overdrive_v4_pdl_pipeline(n_tree=16).schedule_and_verify(); "
        "assert pdl.valid and pdl.hazards_detected == 0 and pdl.speedup >= 1.35; "
        "roof = m.estimate_stacked_blackwell_v4_roofline(); "
        "assert roof['byte_breakdown']['compound_hbm_reduction_ratio'] > 10.0; "
        "assert 'torch' not in sys.modules, 'pure-Python helpers imported torch'; "
        "assert 'triton' not in sys.modules, 'pure-Python helpers imported triton'; "
        "print('LAZY_V4_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_V4_OK" in proc.stdout


def test_pillar1_uint64_bitmask_exactness_and_hbm_savings() -> None:
    """Pillar 1: uint64 bitmask (<= 512 B) matches dense tree mask bit-for-bit up to N_tree=64."""
    topologies: list[tuple[str, list[int]]] = [
        ("single_root", [-1]),
        ("chain_7", [-1, 0, 1, 2, 3, 4, 5]),
        ("star_6", [-1, 0, 0, 0, 0, 0]),
        ("irregular_15", [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 8, 10, 12]),
        ("max_binary_64", [-1] + [(u - 1) // 2 for u in range(1, MAX_TREE_NODES_U64)]),
        ("max_chain_64", [-1] + list(range(MAX_TREE_NODES_U64 - 1))),
    ]

    for name, parents in topologies:
        n_tree = len(parents)
        bm_i64 = encode_tree_ancestors_u64(parents, as_uint64=False)
        bm_u64 = encode_tree_ancestors_u64(parents, as_uint64=True)

        assert bm_i64.shape == (n_tree,) and bm_i64.dtype == torch.int64
        assert bm_u64.shape == (n_tree,) and bm_u64.dtype == torch.uint64
        assert bm_i64.numel() * bm_i64.element_size() == n_tree * 8
        assert bm_i64.numel() * bm_i64.element_size() <= MAX_TREE_BITMASK_BYTES

        for past_len in (0, 37):
            dense_ref = build_causal_tree_mask(parents, past_len=past_len)
            dec_i64 = decode_tree_mask_from_u64(bm_i64, past_len=past_len)
            dec_u64 = decode_tree_mask_from_u64(bm_u64, past_len=past_len)
            assert torch.equal(dec_i64, dense_ref), f"{name} (past_len={past_len}) int64 mismatch"
            assert torch.equal(dec_u64, dense_ref), f"{name} (past_len={past_len}) uint64 mismatch"

        # Additive float mask equivalence
        add_mask = decode_tree_mask_from_u64(bm_i64, past_len=4, additive=True, dtype=torch.float32)
        dense_ref_4 = build_causal_tree_mask(parents, past_len=4)
        assert add_mask.dtype == torch.float32
        assert torch.all(add_mask[dense_ref_4] == 0.0)
        assert torch.all(torch.isneginf(add_mask[~dense_ref_4]))

    # Explicit bit 63 (sign bit of int64) verification on max_chain_64
    chain_64 = [-1] + list(range(MAX_TREE_NODES_U64 - 1))
    py_masks = encode_tree_ancestors_u64_py(chain_64)
    assert py_masks[63] == (1 << 64) - 1  # all 64 bits set!
    bm_chain_64 = encode_tree_ancestors_u64(chain_64)
    assert int(bm_chain_64[63].item()) == -1  # all 64 bits set in two's complement int64
    dec_64 = decode_tree_mask_from_u64(bm_chain_64)
    assert bool(dec_64[63, 63].item()) is True
    assert bool(dec_64[62, 63].item()) is False
    assert int(dec_64[63].sum().item()) == 64

    # HBM savings accounting at N_tree = 64
    savings = estimate_tree_bitmask_hbm_savings(MAX_TREE_NODES_U64, past_len=4096, float_dtype_bytes=2)
    assert savings["bitmask_u64_bytes"] == 512
    assert savings["materialized_dense_tree_mask_hbm_bytes"] == 0
    assert savings["dense_tree_float_mask_bytes"] == 64 * 64 * 2
    assert savings["tree_mask_compression_vs_float"] == pytest.approx(16.0)
    assert savings["tree_mask_compression_vs_fp32"] == pytest.approx(32.0)


def test_pillar2_fused_tree_flash_e8kv_parity_and_amortization() -> None:
    """Pillar 2: Single-prefix-pass Tree-Flash + E8-KV achieves < 1e-4 parity & N_tree x amortization."""
    g = torch.Generator().manual_seed(1602)
    h_q, h_kv, n_prefix, head_dim = 8, 2, 137, 64  # non-divisible n_prefix exercises tail tile
    k_pref = torch.randn((h_kv, n_prefix, head_dim), generator=g, dtype=torch.float32) * 0.5
    v_pref = torch.randn((h_kv, n_prefix, head_dim), generator=g, dtype=torch.float32) * 0.5
    prefix_cache = pack_phi_shell_e8_kv(k_pref, v_pref)

    # 1. Batched 4D (B=2, H_q=8, N_tree=15, D=64) irregular speculative tree across multiple block_n
    parents = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 8, 10, 12]
    n_tree = len(parents)
    bm_i64 = encode_tree_ancestors_u64(parents, as_uint64=False)
    bm_u64 = encode_tree_ancestors_u64(parents, as_uint64=True)

    q4 = torch.randn((2, h_q, n_tree, head_dim), generator=g, dtype=torch.float32)
    kt4 = torch.randn((2, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32) * 0.5
    vt4 = torch.randn((2, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32) * 0.5

    ref4 = reference_tree_flash_e8kv_verify(q4, prefix_cache, kt4, vt4, bm_i64)
    for blk_n in (16, 32, 64):
        out4, tel = triton_tree_flash_e8kv_verify(
            q4, prefix_cache, kt4, vt4, bm_i64, block_n=blk_n, return_telemetry=True
        )
        err = float((out4 - ref4).abs().max().item())
        assert err < 1e-4, f"block_n={blk_n} max_abs_err={err}"
        assert tel["prefix_kv_passes"] == 1
        assert tel["prefix_kv_amortization_factor"] == float(n_tree)
        assert tel["materialized_fp16_prefix_kv_hbm_bytes"] == 0
        assert tel["materialized_dense_tree_mask_hbm_bytes"] == 0
        assert tel["bitmask_u64_bytes"] == n_tree * 8

    # uint64 bitmask view gives identical output
    out4_u64 = triton_tree_flash_e8kv_verify(q4, prefix_cache, kt4, vt4, bm_u64, block_n=32)
    assert float((out4_u64 - ref4).abs().max().item()) < 1e-4

    # 2. Strict causal branch isolation: perturbing sibling node 2 MUST NOT affect node 1's subtree!
    kt4_pert = kt4.clone()
    vt4_pert = vt4.clone()
    kt4_pert[:, :, 2, :] += 50.0
    vt4_pert[:, :, 2, :] -= 50.0
    out4_pert = triton_tree_flash_e8kv_verify(q4, prefix_cache, kt4_pert, vt4_pert, bm_i64, block_n=32)
    # Nodes {0, 1, 3, 4, 6, 7, 8, 11, 12} do NOT have node 2 as ancestor -> 0.0 diff!
    isolated_nodes = [0, 1, 3, 4, 6, 7, 8, 11, 12]
    diff_isolated = float((out4_pert[:, :, isolated_nodes, :] - out4_u64[:, :, isolated_nodes, :]).abs().max().item())
    assert diff_isolated == 0.0, f"Causal leakage across sibling branches: {diff_isolated}"
    # Node 2 and its descendants {2, 5, 9, 10, 13} MUST reflect the change
    diff_branch2 = float((out4_pert[:, :, 2, :] - out4_u64[:, :, 2, :]).abs().max().item())
    assert diff_branch2 > 1e-3

    # 3. Max-capacity N_tree=64 tree (3D unbatched input, exercising bit 63)
    parents_64 = [-1] + [(u - 1) // 2 for u in range(1, MAX_TREE_NODES_U64)]
    bm_64 = encode_tree_ancestors_u64(parents_64)
    q3_64 = torch.randn((h_q, MAX_TREE_NODES_U64, head_dim), generator=g, dtype=torch.float32)
    kt3_64 = torch.randn((h_kv, MAX_TREE_NODES_U64, head_dim), generator=g, dtype=torch.float32) * 0.5
    vt3_64 = torch.randn((h_kv, MAX_TREE_NODES_U64, head_dim), generator=g, dtype=torch.float32) * 0.5
    out3_64 = triton_tree_flash_e8kv_verify(q3_64, prefix_cache, kt3_64, vt3_64, bm_64, block_n=32)
    ref3_64 = reference_tree_flash_e8kv_verify(q3_64, prefix_cache, kt3_64, vt3_64, bm_64)
    assert out3_64.shape == q3_64.shape
    assert float((out3_64 - ref3_64).abs().max().item()) < 1e-4

    # 4. Empty prefix (n_prefix == 0) pure tree self-attention
    empty_cache = PhiShellE8KVCache(
        k_codes=torch.empty((h_kv, 0, head_dim // 8), dtype=torch.uint8),
        k_scales=torch.empty((h_kv, 0), dtype=torch.float32),
        v_codes=torch.empty((h_kv, 0, head_dim // 8), dtype=torch.uint8),
        v_scales=torch.empty((h_kv, 0), dtype=torch.float32),
        k_codebook=prefix_cache.k_codebook,
        v_codebook=prefix_cache.v_codebook,
        n_kv_heads=h_kv,
        seq_len=0,
        head_dim=head_dim,
    )
    out_empty = triton_tree_flash_e8kv_verify(q4, empty_cache, kt4, vt4, bm_i64)
    ref_empty = reference_tree_flash_e8kv_verify(q4, empty_cache, kt4, vt4, bm_i64)
    assert float((out_empty - ref_empty).abs().max().item()) < 1e-5

    # 5. BF16 and FP64 precision parity
    out_bf16 = triton_tree_flash_e8kv_verify(
        q4.to(torch.bfloat16), prefix_cache, kt4.to(torch.bfloat16), vt4.to(torch.bfloat16), bm_i64
    )
    ref_bf16 = reference_tree_flash_e8kv_verify(
        q4.to(torch.bfloat16), prefix_cache, kt4.to(torch.bfloat16), vt4.to(torch.bfloat16), bm_i64
    )
    assert out_bf16.dtype == torch.bfloat16
    assert float((out_bf16.float() - ref_bf16.float()).abs().max().item()) < 2e-2

    out_f64 = triton_tree_flash_e8kv_verify(
        q4.double(), prefix_cache, kt4.double(), vt4.double(), bm_i64, block_n=25
    )
    ref_f64 = reference_tree_flash_e8kv_verify(
        q4.double(), prefix_cache, kt4.double(), vt4.double(), bm_i64
    )
    assert float((out_f64 - ref_f64).abs().max().item()) < 1e-12

    # 6. Long-context N_tree x prefix KV HBM amortization accounting
    hbm = estimate_tree_flash_e8kv_hbm_traffic(
        n_prefix=32_768, n_tree=16, h_kv=4, head_dim=128, dtype_bytes=2, scale_bytes=2
    )
    assert hbm["prefix_kv_passes"] == 1
    assert hbm["prefix_kv_amortization_factor"] == pytest.approx(16.0)
    assert hbm["e8kv_compression_vs_fp16"] > 14.0
    assert hbm["combined_prefix_kv_hbm_reduction_vs_seq_fp16"] == pytest.approx(
        16.0 * hbm["e8kv_compression_vs_fp16"]
    )
    assert hbm["combined_prefix_kv_hbm_reduction_vs_seq_fp16"] > 220.0
    assert hbm["bitmask_u64_bytes"] == 128
    assert hbm["materialized_fp16_prefix_kv_hbm_bytes"] == 0
    assert hbm["materialized_dense_tree_mask_hbm_bytes"] == 0


def test_pillar3_custom_op_fake_tensor_and_fullgraph_compile() -> None:
    """Pillar 3: torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify + 0 graph breaks."""
    ops = register_helix_overdrive_v4_ops()
    ops_again = register_helix_overdrive_v4_ops()  # idempotent registration check
    assert "tree_flash_e8kv_verify" in ops
    assert ops["tree_flash_e8kv_verify"] is ops_again["tree_flash_e8kv_verify"]
    assert hasattr(torch.ops, "helix_overdrive_v4")
    assert hasattr(torch.ops.helix_overdrive_v4, "tree_flash_e8kv_verify")

    g = torch.Generator().manual_seed(1603)
    b, h_q, h_kv, n_prefix, n_tree, head_dim = 2, 8, 2, 96, 16, 64
    prefix_cache = pack_phi_shell_e8_kv(
        torch.randn((h_kv, n_prefix, head_dim), generator=g) * 0.5,
        torch.randn((h_kv, n_prefix, head_dim), generator=g) * 0.5,
    )
    parents = [-1] + [(u - 1) // 2 for u in range(1, n_tree)]
    bm_i64 = encode_tree_ancestors_u64(parents, as_uint64=False)
    bm_u64 = encode_tree_ancestors_u64(parents, as_uint64=True)
    q4 = torch.randn((b, h_q, n_tree, head_dim), generator=g, dtype=torch.float32)
    kt4 = torch.randn((b, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32) * 0.5
    vt4 = torch.randn((b, h_kv, n_tree, head_dim), generator=g, dtype=torch.float32) * 0.5
    scale = 1.0 / math.sqrt(float(head_dim))

    # 1. FakeTensorMode verification (4D/3D and int64/uint64 bitmask)
    with FakeTensorMode():
        fq4 = torch.empty((b, h_q, n_tree, head_dim), dtype=torch.float32)
        fkc = torch.zeros((h_kv, n_prefix, head_dim // 8), dtype=torch.uint8)
        fks = torch.ones((h_kv, n_prefix), dtype=torch.float32)
        fcb = torch.zeros((256, 8), dtype=torch.float32)
        fkt4 = torch.empty((b, h_kv, n_tree, head_dim), dtype=torch.float32)
        fbm_i64 = torch.ones((n_tree,), dtype=torch.int64)
        fbm_u64 = torch.ones((n_tree,), dtype=torch.uint64)

        fout4 = torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify(
            fq4, fkc, fks, fkc, fks, fcb, fcb, fkt4, fkt4, fbm_i64, scale
        )
        assert tuple(fout4.shape) == (b, h_q, n_tree, head_dim)
        assert fout4.dtype == torch.float32

        fq3 = torch.empty((h_q, n_tree, head_dim), dtype=torch.bfloat16)
        fkt3 = torch.empty((h_kv, n_tree, head_dim), dtype=torch.bfloat16)
        fout3 = torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify(
            fq3, fkc, fks, fkc, fks, fcb, fcb, fkt3, fkt3, fbm_u64, scale
        )
        assert tuple(fout3.shape) == (h_q, n_tree, head_dim)
        assert fout3.dtype == torch.bfloat16

    # 2. torch._dynamo.explain (0 graph breaks) + torch.compile(fullgraph=True) parity
    def _fn(q_in, kt_in, vt_in, bm_in):
        return torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify(
            q_in,
            prefix_cache.k_codes,
            prefix_cache.k_scales,
            prefix_cache.v_codes,
            prefix_cache.v_scales,
            prefix_cache.k_codebook,
            prefix_cache.v_codebook,
            kt_in,
            vt_in,
            bm_in,
            scale,
        )

    exp_i64 = torch._dynamo.explain(_fn)(q4, kt4, vt4, bm_i64)
    assert exp_i64.graph_break_count == 0, f"Graph breaks (int64): {exp_i64.break_reasons}"
    exp_u64 = torch._dynamo.explain(_fn)(q4, kt4, vt4, bm_u64)
    assert exp_u64.graph_break_count == 0, f"Graph breaks (uint64): {exp_u64.break_reasons}"

    compiled = torch.compile(_fn, fullgraph=True, backend="eager")
    ref = reference_tree_flash_e8kv_verify(q4, prefix_cache, kt4, vt4, bm_i64, scale=scale)
    out_c_i64 = compiled(q4, kt4, vt4, bm_i64)
    out_c_u64 = compiled(q4, kt4, vt4, bm_u64)
    assert float((out_c_i64 - ref).abs().max().item()) < 1e-4
    assert float((out_c_u64 - ref).abs().max().item()) < 1e-4
    assert torch.equal(out_c_i64, out_c_u64)


def test_pillar4_stacked_compound_roofline_and_benchmark() -> None:
    """Pillar 4: End-to-end stacked Blackwell Overdrive v4 verifier & compound roofline."""
    report = benchmark_blackwell_overdrive_v4(seed=2026, device="cpu")
    assert report["ok"] is True

    # Pillar 1 summary checks
    p1 = report["pillar1_u64_tree_bitmask"]
    assert p1["bit_mismatches_main"] == 0
    assert p1["bit_mismatches_max64"] == 0
    assert p1["bitmask_bytes_max64"] == MAX_TREE_BITMASK_BYTES
    assert p1["materialized_dense_tree_mask_hbm_bytes"] == 0

    # Pillar 2 summary checks
    p2 = report["pillar2_fused_tree_flash_e8kv"]
    assert p2["max_abs_err"] < 1e-4
    assert p2["prefix_kv_passes"] == 1
    assert p2["prefix_kv_amortization_factor"] == pytest.approx(16.0)
    assert p2["materialized_fp16_prefix_kv_hbm_bytes"] == 0
    assert p2["materialized_dense_tree_mask_hbm_bytes"] == 0

    # Pillar 3 summary checks
    p3 = report["pillar3_fullgraph_custom_op"]
    assert p3["op_name"] == "torch.ops.helix_overdrive_v4.tree_flash_e8kv_verify"
    assert p3["graph_breaks"] == 0
    assert p3["compile_max_abs_err"] < 1e-4

    # Pillar 4 stacked live verification + compound roofline checks
    p4 = report["pillar4_stacked_compound_roofline"]
    assert p4["live_stacked_moe_max_abs_err"] < 1e-4
    assert p4["live_stacked_moe_persistent_launches"] == 1
    assert p4["live_stacked_lmhead_argmax_parity_pct"] == 100.0
    assert p4["live_stacked_lmhead_materialized_logit_bytes"] == 0
    assert p4["pdl_valid"] is True
    assert p4["pdl_hazards_detected"] == 0
    assert p4["pdl_speedup"] >= 1.35

    roof = p4["compound_roofline"]
    cuts = roof["component_cuts"]
    assert cuts["e8kv_compression_vs_fp16"] > 14.0
    assert cuts["tree_prefix_kv_amortization_factor"] == pytest.approx(16.0)
    assert cuts["combined_prefix_kv_hbm_reduction_vs_seq_fp16"] > 220.0
    assert cuts["bitmask_u64_bytes"] <= MAX_TREE_BITMASK_BYTES
    assert cuts["materialized_dense_tree_mask_hbm_bytes"] == 0
    assert cuts["materialized_fp16_prefix_kv_hbm_bytes"] == 0
    assert cuts["zero_logit_hbm_write_reduction_pct"] == 100.0
    assert cuts["materialized_logit_hbm_bytes"] == 0
    assert cuts["pdl_hazards_detected"] == 0
    assert cuts["pdl_overlap_speedup"] >= 1.35
    assert cuts["speculative_tokens_per_verify_step"] == pytest.approx(DEFAULT_SPECULATIVE_TOKENS_PER_STEP)
    assert cuts["draft_extra_weight_bytes"] == 0

    bb = roof["byte_breakdown"]
    assert bb["hbm_bytes_saved_per_accepted_token"] > 0.0
    assert bb["compound_hbm_reduction_ratio"] > 20.0

    hw = roof["hardware_projections"]
    assert "sm_120a_rtx5090" in hw and "sm_121a_spark_gb10" in hw
    for hw_name in ("sm_120a_rtx5090", "sm_121a_spark_gb10"):
        assert hw[hw_name]["overdrive_v4_tok_s"] > hw[hw_name]["baseline_bf16_tok_s"]
        assert hw[hw_name]["compound_effective_speedup"] > 25.0

    # All built-in negative controls passed
    assert all(report["negative_controls"].values())

    # Custom roofline config sanity check
    custom_roof = estimate_stacked_blackwell_v4_roofline(
        StackedBlackwellV4Config(n_prefix=65_536, n_tree=32, spec_accepted_tokens_per_step=5.3)
    )
    assert custom_roof["component_cuts"]["tree_prefix_kv_amortization_factor"] == pytest.approx(32.0)
    assert custom_roof["component_cuts"]["bitmask_u64_bytes"] == 256


def test_fail_closed_negative_controls() -> None:
    """Exhaustive fail-closed validation: N_tree > 64, cyclic/non-causal parents, NaN, negative KV scales."""
    g = torch.Generator().manual_seed(1605)
    h_q, h_kv, n_prefix, n_tree, head_dim = 4, 2, 32, 8, 32
    prefix_cache = pack_phi_shell_e8_kv(
        torch.randn((h_kv, n_prefix, head_dim), generator=g) * 0.5,
        torch.randn((h_kv, n_prefix, head_dim), generator=g) * 0.5,
    )
    parents_ok = [-1] + [(u - 1) // 2 for u in range(1, n_tree)]
    bm_ok = encode_tree_ancestors_u64(parents_ok)
    q = torch.randn((1, h_q, n_tree, head_dim), generator=g)
    kt = torch.randn((1, h_kv, n_tree, head_dim), generator=g) * 0.5
    vt = torch.randn((1, h_kv, n_tree, head_dim), generator=g) * 0.5

    # 1. N_tree == 0 and N_tree > 64 rejected cleanly
    with pytest.raises(ValueError, match="at least 1"):
        encode_tree_ancestors_u64([])
    with pytest.raises(ValueError, match="exceeds MAX_TREE_NODES_U64"):
        encode_tree_ancestors_u64([-1] + [(u - 1) // 2 for u in range(1, 65)])
    with pytest.raises(ValueError, match="exceeds MAX_TREE_NODES_U64"):
        decode_tree_mask_from_u64(torch.ones((65,), dtype=torch.int64))
    with pytest.raises(ValueError, match="64"):
        triton_tree_flash_e8kv_verify(
            torch.randn((1, h_q, 65, head_dim)),
            prefix_cache,
            torch.randn((1, h_kv, 65, head_dim)),
            torch.randn((1, h_kv, 65, head_dim)),
            torch.ones((65,), dtype=torch.int64),
        )

    # 2. Cyclic parent arrays rejected cleanly (self-loop, 2-cycle, 3-cycle)
    for cyclic in ([0], [1, 0], [-1, 1], [-1, 2, 1], [-1, 2, 3, 1]):
        with pytest.raises(ValueError, match="[Cc]yclic"):
            encode_tree_ancestors_u64(cyclic)

    # 3. Non-causal parent arrays rejected cleanly (future parent, disconnected root, out-of-range)
    for non_causal in ([-1, 2, 0], [-1, 0, -1], [-1, 0, 5], [-1, -2], [1, -1]):
        with pytest.raises(ValueError, match="[Nn]on-causal"):
            encode_tree_ancestors_u64(non_causal)

    # 4. Non-integer parent arrays rejected cleanly
    with pytest.raises(ValueError, match="integer"):
        encode_tree_ancestors_u64(torch.tensor([-1.0, 0.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        encode_tree_ancestors_u64([True, False])  # type: ignore[list-item]

    # 5. Corrupted / non-causal bitmask tensors rejected cleanly
    with pytest.raises(ValueError, match="int64 or uint64"):
        decode_tree_mask_from_u64(torch.ones((4,), dtype=torch.int32))
    with pytest.raises(ValueError, match="self-attention"):
        bad_self = bm_ok.clone()
        bad_self[2] = 0  # missing self-bit 2
        triton_tree_flash_e8kv_verify(q, prefix_cache, kt, vt, bad_self)
    with pytest.raises(ValueError, match="Non-causal"):
        bad_future = bm_ok.clone()
        bad_future[0] = bad_future[0] | (1 << 3)  # root attends to future node 3
        triton_tree_flash_e8kv_verify(q, prefix_cache, kt, vt, bad_future)
    with pytest.raises(ValueError, match="Non-causal"):
        bad_bit63 = bm_ok.clone()
        bad_bit63[0] = bad_bit63[0] | (-(1 << 63))  # bit 63 set on node 0
        triton_tree_flash_e8kv_verify(q, prefix_cache, kt, vt, bad_bit63)

    # 6. NaN / Inf queries & tree KV rejected cleanly
    q_nan = q.clone()
    q_nan[0, 0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        triton_tree_flash_e8kv_verify(q_nan, prefix_cache, kt, vt, bm_ok)

    q_inf = q.clone()
    q_inf[0, 1, 2, 3] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        triton_tree_flash_e8kv_verify(q_inf, prefix_cache, kt, vt, bm_ok)

    kt_nan = kt.clone()
    kt_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        triton_tree_flash_e8kv_verify(q, prefix_cache, kt_nan, vt, bm_ok)

    # 7. Negative / Inf KV scales rejected cleanly
    neg_ks = prefix_cache.k_scales.clone()
    neg_ks[0, 0] = -1.0
    bad_k_cache = PhiShellE8KVCache(
        prefix_cache.k_codes,
        neg_ks,
        prefix_cache.v_codes,
        prefix_cache.v_scales,
        prefix_cache.k_codebook,
        prefix_cache.v_codebook,
        prefix_cache.n_kv_heads,
        prefix_cache.seq_len,
        prefix_cache.head_dim,
    )
    with pytest.raises(ValueError, match="negative"):
        triton_tree_flash_e8kv_verify(q, bad_k_cache, kt, vt, bm_ok)

    neg_vs = prefix_cache.v_scales.clone()
    neg_vs[1, 3] = -0.01
    bad_v_cache = PhiShellE8KVCache(
        prefix_cache.k_codes,
        prefix_cache.k_scales,
        prefix_cache.v_codes,
        neg_vs,
        prefix_cache.k_codebook,
        prefix_cache.v_codebook,
        prefix_cache.n_kv_heads,
        prefix_cache.seq_len,
        prefix_cache.head_dim,
    )
    with pytest.raises(ValueError, match="negative"):
        triton_tree_flash_e8kv_verify(q, bad_v_cache, kt, vt, bm_ok)

    inf_ks = prefix_cache.k_scales.clone()
    inf_ks[0, 1] = float("inf")
    inf_cache = PhiShellE8KVCache(
        prefix_cache.k_codes,
        inf_ks,
        prefix_cache.v_codes,
        prefix_cache.v_scales,
        prefix_cache.k_codebook,
        prefix_cache.v_codebook,
        prefix_cache.n_kv_heads,
        prefix_cache.seq_len,
        prefix_cache.head_dim,
    )
    with pytest.raises(ValueError, match="non-finite"):
        triton_tree_flash_e8kv_verify(q, inf_cache, kt, vt, bm_ok)

    # 8. Invalid attention scale <= 0 rejected cleanly
    with pytest.raises(ValueError, match="scale"):
        triton_tree_flash_e8kv_verify(q, prefix_cache, kt, vt, bm_ok, scale=0.0)


def test_lf_line_endings_in_wave16a_files() -> None:
    """All Wave 16A files must use pure LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/blackwell_overdrive_v4_fp8_async_moe.py",
        "tests/test_blackwell_overdrive_v4.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
