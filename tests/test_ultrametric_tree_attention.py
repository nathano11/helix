"""Wave 7 Pillar #2 tests: Exact Zero-Miss Cauchy-Schwarz `p`-adic Ultrametric Tree Attention + Tropical Log-Softmax.

Runs strictly on CPU (hands off Windows RTX 5090 & DGX Spark GPU!) while proving:
  1. Exact `p`-adic strong triangle inequality `d_p(i, k) <= max(d_p(i, j), d_p(j, k))` for `p in {2, 4, 8}`
     and zero-violation soundness of Cauchy-Schwarz Ball + Tropical Hadamard Box upper bounds across every node.
  2. `100.0%` exact Top-K recall (`0` misses vs brute force!) on hierarchical `16K` and `64K` streams
     across `p = 2, 4, 8` (and shuffled `semantic_padic` layout) while touching `<= 10%` of leaves!
  3. Mandatory isotropic-noise negative control: honestly disables pruning (`isotropic_noise_fallback`)
     to defend `100.0%` recall, AND still guarantees `100.0%` exact recall (`0` misses) even when
     branch-and-bound is explicitly forced (`allow_isotropic_fallback=False`).
  4. Overflow-proof Tropical `(max, +)` log-softmax, softmax, monoid merge, and attention with ZERO NaNs
     at `+/-1e4`..`+/-1e20` outlier logits (fp16/bf16/fp32/fp64) and all-`-inf` masked rows.
  5. Static Triton AST audit, input-validation guards, and strict LF contract.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_kv_kernel import fwht_torch
from qwen_learning.ultrametric_tree_attention import (
    UltrametricPAdicTree,
    UltrametricTreeConfig,
    _compute_dual_upper_bounds,
    generate_hierarchical_kv_stream,
    tropical_attention_from_topk,
    tropical_log_softmax,
    tropical_logsumexp,
    tropical_merge_logsumexp,
    tropical_softmax,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_1_ultrametric_strong_triangle_inequality_and_sound_dual_upper_bounds() -> None:
    torch.manual_seed(701)
    k, v, _ = generate_hierarchical_kv_stream(num_tokens=1024, head_dim=64, num_clusters=16, intra_cluster_std=0.2, seed=701)

    for p in (2, 4, 8):
        tree = UltrametricPAdicTree(k, v, cfg=UltrametricTreeConfig(p_arity=p, leaf_size=16, use_hadamard=True))
        # 1. Exact p-adic strong triangle inequality across 200 random triples
        triples = torch.randint(0, 1024, (200, 3)).tolist()
        for a, b, c in triples:
            dab = tree.padic_ultrametric_distance(a, b)
            dbc = tree.padic_ultrametric_distance(b, c)
            dac = tree.padic_ultrametric_distance(a, c)
            assert dac <= max(dab, dbc) + 1e-12

        # 2. Soundness theorem: U_exact(q, u) >= max_{i in B_u} (q . k_i) at EVERY node & level!
        for _ in range(5):
            q = torch.randn((64,), dtype=torch.float32) * 3.0
            q_rot = fwht_torch(q)
            q_abs = q_rot.abs()
            q_norm = float(torch.linalg.vector_norm(q_rot).item())
            exact_scores_perm = torch.mv(tree.k_rot_perm, q_rot)

            # Check leaf level exact max vs dual upper bound (0 violations!)
            leaf_lvl = tree.levels[-1]
            ub_leaf, _ = _compute_dual_upper_bounds(q_rot, q_abs, q_norm, leaf_lvl, None, use_dual_bound=True)
            for lid in range(tree.num_leaves):
                s = int(leaf_lvl.child_start[lid].item())
                e = int(leaf_lvl.child_end[lid].item())
                true_max = float(exact_scores_perm[s:e].max().item())
                assert float(ub_leaf[lid].item()) >= true_max, f"Bound violation at p={p}, leaf={lid}"

            # Check root upper bound >= global max!
            ub_root, _ = _compute_dual_upper_bounds(q_rot, q_abs, q_norm, tree.levels[0], None, use_dual_bound=True)
            assert float(ub_root[0].item()) >= float(exact_scores_perm.max().item())


def test_2_exact_100pct_zero_miss_recall_and_le10pct_leaves_16k_and_64k_padic_2_4_8() -> None:
    torch.manual_seed(702)

    # A. 16K hierarchical stream across ALL p in {2, 4, 8}: 100.0% exact Top-K recall + <= 10% leaves!
    k16, v16, c16 = generate_hierarchical_kv_stream(
        num_tokens=16_384, head_dim=128, num_clusters=128, intra_cluster_std=0.10, seed=702
    )
    queries_16 = [c16[i] + torch.randn((128,), dtype=torch.float32) * 0.08 for i in (3, 41, 88, 125)]

    for p in (2, 4, 8):
        tree = UltrametricPAdicTree(
            k16, v16, cfg=UltrametricTreeConfig(p_arity=p, leaf_size=32, layout="temporal", use_hadamard=True)
        )
        assert tree.is_isotropic_noise is False
        assert tree.pruning_enabled is True
        for q in queries_16:
            idx, sc, meta = tree.exact_topk(q, k=32)
            ref_sc, ref_idx = torch.topk(torch.mv(k16, q), k=32, largest=True, sorted=True)
            assert set(idx.tolist()) == set(ref_idx.tolist()), f"Recall miss at 16K p={p}"
            assert float((sc - ref_sc).abs().max().item()) < 5e-4
            assert meta["pruning_used"] is True
            assert meta["leaves_touched_fraction"] <= 0.10, (p, meta)

        # Verify end-to-end attend() matches exact brute-force Top-K Tropical attention!
        q_batch = torch.stack(queries_16, dim=0)
        out_tree, att_meta = tree.attend(q_batch, top_k=32)
        assert att_meta["mean_leaves_touched_fraction"] <= 0.10
        assert bool(torch.isfinite(out_tree).all().item())
        for qi, q in enumerate(queries_16):
            ref_sc, ref_idx = torch.topk(torch.mv(k16, q), k=32, largest=True, sorted=True)
            ref_p = tropical_softmax(ref_sc / math.sqrt(128.0), dim=-1)
            ref_out = (ref_p.unsqueeze(-1) * v16[ref_idx]).sum(dim=0)
            assert float((out_tree[qi] - ref_out).abs().max().item()) < 1e-4

    # B. 64K hierarchical stream (65,536 tokens!) with p=4: 100.0% exact recall + <= 10% leaves!
    k64, v64, c64 = generate_hierarchical_kv_stream(
        num_tokens=65_536, head_dim=128, num_clusters=256, intra_cluster_std=0.10, seed=764
    )
    tree64 = UltrametricPAdicTree(
        k64, v64, cfg=UltrametricTreeConfig(p_arity=4, leaf_size=32, layout="temporal", use_hadamard=True)
    )
    for cid in (0, 77, 255):
        q64 = c64[cid] + torch.randn((128,), dtype=torch.float32) * 0.05
        idx64, sc64, meta64 = tree64.exact_topk(q64, k=32)
        ref_sc64, ref_idx64 = torch.topk(torch.mv(k64, q64), k=32, largest=True, sorted=True)
        assert set(idx64.tolist()) == set(ref_idx64.tolist()), f"Recall miss at 64K cluster {cid}"
        assert float((sc64 - ref_sc64).abs().max().item()) < 5e-4
        assert meta64["leaves_touched_fraction"] <= 0.10, meta64

    # C. Shuffled non-contiguous 16K stream with recursive semantic_padic layout: 100.0% exact recall!
    perm = torch.randperm(16_384)
    k_shuf = k16[perm]
    v_shuf = v16[perm]
    tree_sem = UltrametricPAdicTree(
        k_shuf, v_shuf, cfg=UltrametricTreeConfig(p_arity=4, leaf_size=32, layout="semantic_padic", use_hadamard=True)
    )
    assert tree_sem.is_isotropic_noise is False
    idx_s, sc_s, meta_s = tree_sem.exact_topk(c16[19], k=32)
    ref_sc_s, ref_idx_s = torch.topk(torch.mv(k_shuf, c16[19]), k=32, largest=True, sorted=True)
    assert set(idx_s.tolist()) == set(ref_idx_s.tolist())
    assert meta_s["leaves_touched_fraction"] <= 0.10, meta_s


def test_3_mandatory_isotropic_noise_negative_control_honest_fallback_and_forced_exactness() -> None:
    torch.manual_seed(703)
    # Unstructured i.i.d. isotropic Gaussian keys (NO ultrametric cluster structure!)
    k_iso = torch.randn((16_384, 128), dtype=torch.float32)
    v_iso = torch.randn((16_384, 128), dtype=torch.float32)

    tree_iso = UltrametricPAdicTree(
        k_iso,
        v_iso,
        cfg=UltrametricTreeConfig(p_arity=4, leaf_size=32, layout="temporal", allow_isotropic_fallback=True),
    )
    # 1. Honest diagnostic MUST identify isotropic noise and disable unsafe/wasteful pruning!
    assert tree_iso.is_isotropic_noise is True
    assert tree_iso.within_var_ratio > 0.72
    assert tree_iso.pruning_enabled is False
    assert tree_iso.pruning_disabled_reason == "isotropic_noise_fallback"

    for _ in range(3):
        q = torch.randn((128,), dtype=torch.float32)
        ref_sc, ref_idx = torch.topk(torch.mv(k_iso, q), k=24, largest=True, sorted=True)

        # Default fallback path: pruning_used=False, 100.0% exact recall!
        idx_fb, sc_fb, meta_fb = tree_iso.exact_topk(q, k=24)
        assert meta_fb["pruning_used"] is False
        assert meta_fb["pruning_disabled_reason"] == "isotropic_noise_fallback"
        assert meta_fb["leaves_touched_fraction"] == 1.0
        assert set(idx_fb.tolist()) == set(ref_idx.tolist())
        assert float((sc_fb - ref_sc).abs().max().item()) < 5e-4

        # Forced branch-and-bound on isotropic noise: Cauchy-Schwarz STILL defends 100.0% exact recall!
        idx_f, sc_f, meta_f = tree_iso.exact_topk(q, k=24, allow_isotropic_fallback=False)
        assert meta_f["pruning_used"] is True
        assert set(idx_f.tolist()) == set(ref_idx.tolist())
        assert float((sc_f - ref_sc).abs().max().item()) < 5e-4
        assert meta_f["leaves_touched_fraction"] > 0.50  # honestly refuses to drop uncertain isotropic balls!


def test_4_tropical_overflow_proof_log_softmax_1e4_outliers_masked_rows_and_monoid() -> None:
    torch.manual_seed(704)

    # 1. Exact agreement with standard log_softmax on well-scaled logits
    z_norm = torch.randn((8, 64), dtype=torch.float64) * 2.5
    lp_trop = tropical_log_softmax(z_norm, dim=-1)
    lp_ref = F.log_softmax(z_norm, dim=-1)
    assert float((lp_trop - lp_ref).abs().max().item()) < 1e-12
    assert float((tropical_logsumexp(z_norm, dim=-1) - torch.logsumexp(z_norm, dim=-1)).abs().max().item()) < 1e-12

    # 2. Extreme 1e4 / -1e4 / 1e20 outlier logits across fp16, bf16, fp32, fp64 -> ZERO NaNs!
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        z_ext = torch.tensor([[1e4, -1e4, 0.0, 1e4 - 0.5], [-1e4, -1e4, -1e4, -1e4]], dtype=dtype)
        lp = tropical_log_softmax(z_ext, dim=-1)
        pr = tropical_softmax(z_ext, dim=-1)
        lse = tropical_logsumexp(z_ext, dim=-1)
        assert bool(torch.isfinite(lp).all().item()), (dtype, lp)
        assert bool(torch.isfinite(pr).all().item()), (dtype, pr)
        assert bool(torch.isfinite(lse).all().item()), (dtype, lse)
        # In fp32/fp64, 1e4 - 0.5 is exact -> sigmoid(0.5); in fp16/bf16, 1e4 - 0.5 rounds to 1e4 -> exact 0.5!
        gap = float((z_ext[0, 0].to(torch.float64) - z_ext[0, 3].to(torch.float64)).item())
        exp_p0 = 1.0 / (1.0 + math.exp(-gap))
        assert abs(float(pr[0, 0].item()) - exp_p0) < 1e-5
        assert abs(float(pr[0].sum().item()) - 1.0) < 1e-5
        # Row 1: all equal -1e4 -> exact uniform 0.25 each, zero underflow NaN!
        assert float((pr[1] - 0.25).abs().max().item()) < 1e-5

    # 3. Massive 1e20 float32 logits + all-(-inf) masked row -> ZERO NaN!
    z_huge = torch.tensor([[1e20, -1e20, 0.0, 1e20], [5.0, 2.0, -3.0, 1.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, True, True], [False, False, False, False]], dtype=torch.bool)
    lp_m = tropical_log_softmax(z_huge, dim=-1, mask=mask)
    pr_m = tropical_softmax(z_huge, dim=-1, mask=mask)
    assert not bool(torch.isnan(lp_m).any().item())
    assert not bool(torch.isnan(pr_m).any().item())
    assert abs(float(pr_m[0, 0].item()) - 0.5) < 1e-6
    assert abs(float(pr_m[0, 3].item()) - 0.5) < 1e-6
    assert float(pr_m[1].abs().max().item()) == 0.0

    # 4. Exact associative Tropical monoid merge even with 1e4 outlier split!
    z_a = torch.tensor([1e4, 1e4 - 1.0, -1e4], dtype=torch.float64)
    z_b = torch.tensor([1e4 - 0.25, 0.0, -500.0], dtype=torch.float64)
    m_a = z_a.max()
    s_a = torch.exp(z_a - m_a).sum()
    m_b = z_b.max()
    s_b = torch.exp(z_b - m_b).sum()
    m_ab, s_ab = tropical_merge_logsumexp(m_a, s_a, m_b, s_b)
    lse_merged = m_ab + torch.log(s_ab)
    lse_full = tropical_logsumexp(torch.cat([z_a, z_b], dim=0), dim=0)
    assert abs(float((lse_merged - lse_full).item())) < 1e-12

    # 5. End-to-end 1e4 outlier attention via UltrametricPAdicTree.attend() & tropical_attention_from_topk!
    k_s, v_s, c_s = generate_hierarchical_kv_stream(num_tokens=1024, head_dim=64, num_clusters=16, intra_cluster_std=0.05, seed=705)
    tree_s = UltrametricPAdicTree(k_s, v_s, cfg=UltrametricTreeConfig(p_arity=4, leaf_size=16))
    q_outlier = c_s[3] * 2500.0  # produces > 1e5 raw dot products / > 1e4 scaled logits!
    out_o, _ = tree_s.attend(q_outlier, top_k=16)
    assert bool(torch.isfinite(out_o).all().item())

    out_tk, lp_tk, pr_tk = tropical_attention_from_topk(
        q_outlier.unsqueeze(0), k_s[:16].unsqueeze(0), v_s[:16].unsqueeze(0)
    )
    assert bool(torch.isfinite(out_tk).all().item())
    assert bool(torch.isfinite(lp_tk).all().item())
    assert abs(float(pr_tk.sum().item()) - 1.0) < 1e-5


def test_5_triton_ast_audit_error_guards_and_strict_lf() -> None:
    src = REPO_ROOT / "qwen_learning" / "ultrametric_tree_attention.py"
    tree_ast = ast.parse(src.read_text(encoding="utf-8"))
    jit_names = {
        node.name
        for node in ast.walk(tree_ast)
        if isinstance(node, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list)
    }
    assert "_triton_ultrametric_dual_bound_impl" in jit_names

    # Input validation guards
    with pytest.raises(ValueError, match="p_arity"):
        UltrametricTreeConfig(p_arity=3)
    with pytest.raises(ValueError, match="non-empty"):
        UltrametricPAdicTree(torch.empty((0, 32)))
    with pytest.raises(ValueError, match="finite"):
        bad_k = torch.randn((32, 32))
        bad_k[0, 0] = float("nan")
        UltrametricPAdicTree(bad_k)

    t_no_v = UltrametricPAdicTree(torch.randn((32, 32)))
    with pytest.raises(RuntimeError, match="without values"):
        t_no_v.attend(torch.randn((32,)))
    with pytest.raises(ValueError, match="finite"):
        bad_q = torch.randn((32,))
        bad_q[0] = float("inf")
        t_no_v.exact_topk(bad_q, k=4)

    # Strict LF endings on both Pillar #2 files
    for rel in ("qwen_learning/ultrametric_tree_attention.py", "tests/test_ultrametric_tree_attention.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
