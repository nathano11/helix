"""Tests for Wave 13B: Zero-Extra-VRAM Self-Speculative E8-1Bit Draft + Parallel Tree-Attention Verifier."""
from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from qwen_learning.speculative_draft_e8_engine import (
    AdaptiveDraftHorizonController,
    AdaptiveHorizonConfig,
    E8SharedLinear,
    SelfSpeculativeE8Config,
    SelfSpeculativeE8Draft,
    SelfSpeculativeE8Engine,
    SelfSpeculativeE8Model,
    SpeculativeTokenTree,
    SpeculativeTreeNode,
    TreeAttentionE8Verifier,
    TreeKVCache,
    benchmark_self_speculative_e8,
    build_causal_tree_mask,
    build_e8_1bit_codebook,
    dequantize_weight_e8_1bit,
    logits_to_probs,
    quantize_weight_e8_1bit,
    sample_from_probs,
)


def test_lazy_torch_import_on_module_load() -> None:
    """Importing speculative_draft_e8_engine must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.speculative_draft_e8_engine as m; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy torch import check failed: {proc.stderr}"


def test_e8_1bit_codebook_and_exact_residual_decomposition() -> None:
    cb = build_e8_1bit_codebook()
    assert cb.shape == (256, 8)
    # 240 Shell-1 vectors with ||c||^2 == 2 and 16 Shell-2 axis vectors with ||c||^2 == 4
    norms2 = cb.pow(2).sum(dim=-1)
    assert torch.allclose(norms2[:240], torch.full((240,), 2.0))
    assert torch.allclose(norms2[240:], torch.full((16,), 4.0))

    gen = torch.Generator().manual_seed(42)
    w = torch.randn((32, 64), generator=gen, dtype=torch.float32)
    codes, scale, residual = quantize_weight_e8_1bit(w)
    assert codes.dtype == torch.uint8
    assert codes.shape == (32, 8)
    w_e8 = dequantize_weight_e8_1bit(codes, scale)
    assert float((w - (w_e8 + residual)).abs().max().item()) < 1e-6

    # Verify E8SharedLinear forward_full matches dense F.linear exactly
    lin = E8SharedLinear(w)
    x = torch.randn((4, 64), generator=gen, dtype=torch.float32)
    y_full = lin.forward_full(x)
    y_ref = torch.nn.functional.linear(x, w)
    assert float((y_full - y_ref).abs().max().item()) < 1e-5


def test_zero_extra_vram_pointer_sharing() -> None:
    cfg = SelfSpeculativeE8Config(vocab_size=32, d_model=32, n_heads=4, n_layers=6, draft_layers=3, d_ff=64)
    model = SelfSpeculativeE8Model(cfg, seed=101)
    draft = SelfSpeculativeE8Draft(model)

    assert draft.extra_weight_bytes == 0
    proof = draft.verify_zero_extra_vram()
    assert proof["extra_weight_bytes"] == 0
    assert proof["all_tensors_shared"] is True
    assert proof["shared_tensor_count"] > 0
    assert 0.0 < proof["draft_read_fraction"] < 1.0


def test_causal_tree_mask_exact_properties() -> None:
    # Tree:
    #       0
    #      / \
    #     1   2
    #    / \   \
    #   3   4   5
    parents = [-1, 0, 0, 1, 1, 2]
    past_len = 4
    mask = build_causal_tree_mask(parents, past_len=past_len)
    assert mask.shape == (6, past_len + 6)

    # 1. All nodes attend to full committed prefix
    assert bool(mask[:, :past_len].all().item())

    tree_part = mask[:, past_len:]
    # 2. Reflexivity and strict topological lower-triangularity
    for u in range(6):
        assert bool(tree_part[u, u].item()) is True
        for v in range(u + 1, 6):
            assert bool(tree_part[u, v].item()) is False

    # 3. Sibling & cross-branch isolation
    assert bool(tree_part[1, 2].item()) is False
    assert bool(tree_part[2, 1].item()) is False
    assert bool(tree_part[3, 4].item()) is False
    assert bool(tree_part[4, 3].item()) is False
    assert bool(tree_part[5, 1].item()) is False
    assert bool(tree_part[5, 3].item()) is False
    assert bool(tree_part[3, 2].item()) is False

    # 4. Exact ancestor visibility
    assert bool(tree_part[3, 0].item()) is True
    assert bool(tree_part[3, 1].item()) is True
    assert bool(tree_part[5, 0].item()) is True
    assert bool(tree_part[5, 2].item()) is True

    # Invalid parent ordering must raise
    with pytest.raises(ValueError):
        build_causal_tree_mask([0, -1])
    with pytest.raises(ValueError):
        build_causal_tree_mask([-1, 2, 0])


def test_parallel_tree_attention_matches_sequential_autoregressive_per_node() -> None:
    """ONE parallel tree-attention pass must match sequential autoregressive logits for EVERY tree node."""
    cfg = SelfSpeculativeE8Config(vocab_size=32, d_model=32, n_heads=4, n_layers=4, draft_layers=2, d_ff=64)
    model = SelfSpeculativeE8Model(cfg, seed=7)
    prefix = [2, 9, 14]
    cur_tok = 5

    # Build a non-trivial branching tree
    draft = SelfSpeculativeE8Draft(model)
    draft_kv = TreeKVCache.create(model.draft_layers)
    model.forward_draft_e8_1bit(torch.tensor([prefix], dtype=torch.long), draft_kv_cache=draft_kv, commit_kv=True)
    tree, _ = draft.propose_tree(cur_tok, draft_kv_cache=draft_kv, tree_depth=3, branch_factor=2, temperature=0.0)
    assert tree.num_nodes == 1 + 2 + 4 + 8

    # ONE parallel tree-attention forward pass
    target_kv = TreeKVCache.create(model.num_layers)
    model.forward_full(torch.tensor([prefix], dtype=torch.long), kv_cache=target_kv, commit_kv=True)
    past_len = target_kv.seq_len(0)
    toks = torch.tensor([tree.token_ids], dtype=torch.long)
    pos = torch.tensor([[past_len + d for d in tree.depths]], dtype=torch.long)
    mask = tree.build_mask(past_len=past_len)
    tree_logits, _ = model.forward_full(toks, kv_cache=target_kv, position_ids=pos, attn_mask=mask, commit_kv=False)

    # Compare EVERY node u against sequential forward along prefix + path_tokens_to(u)
    max_diff = 0.0
    for u in range(tree.num_nodes):
        seq = prefix + tree.path_tokens_to(u)
        seq_logits, _ = model.forward_full(torch.tensor([seq], dtype=torch.long), kv_cache=None, commit_kv=False)
        diff = float((tree_logits[0, u] - seq_logits[0, -1]).abs().max().item())
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-5, f"Parallel tree-attention diverged from sequential path: max_diff={max_diff}"


def test_greedy_lossless_100_percent_exact_parity_and_kv_equivalence() -> None:
    cfg = SelfSpeculativeE8Config(
        vocab_size=64, d_model=64, n_heads=4, n_layers=8, draft_layers=4, d_ff=128, tail_residual_scale=0.04
    )
    model = SelfSpeculativeE8Model(cfg, seed=2026)
    engine = SelfSpeculativeE8Engine(model, branch_factor=2, max_tree_nodes=64)

    for prompt in ([1, 7, 19, 33], [5, 12, 24, 41, 60, 2]):
        base_toks, _, base_kv = engine.generate_baseline_autoregressive(
            prompt, max_new_tokens=36, temperature=0.0, seed=11, return_kv=True
        )
        spec = engine.generate_speculative(
            prompt, max_new_tokens=36, temperature=0.0, seed=11, return_kv=True
        )
        assert spec.tokens == base_toks, "Greedy speculative decode must be 100.0% bit-exact!"
        assert spec.extra_weight_bytes == 0
        assert base_kv is not None and spec.kv_cache is not None
        for l_idx in range(model.num_layers):
            assert base_kv.seq_len(l_idx) == spec.kv_cache.seq_len(l_idx)
            dk = float((base_kv.k_layers[l_idx] - spec.kv_cache.k_layers[l_idx]).abs().max().item())
            dv = float((base_kv.v_layers[l_idx] - spec.kv_cache.v_layers[l_idx]).abs().max().item())
            assert dk < 1e-4 and dv < 1e-4


@pytest.mark.parametrize("mode", ["correlated", "mismatched_uniform"])
def test_sampling_exact_distribution_lossless(mode: str) -> None:
    """Multi-branch SpecInfer rejection sampling must match target distribution p with ~0 TV distance."""
    gen = torch.Generator().manual_seed(31415 if mode == "correlated" else 27182)
    p_logits = torch.tensor([2.2, 1.3, 0.7, 0.1, -0.4, -0.9], dtype=torch.float32)
    if mode == "correlated":
        q_logits = torch.tensor([1.7, 1.5, 0.5, 0.3, -0.2, -0.8], dtype=torch.float32)
    else:
        q_logits = torch.zeros_like(p_logits)  # uniform mismatched draft

    p_true = logits_to_probs(p_logits, 1.0)
    q_draft = logits_to_probs(q_logits, 1.0)

    trials = 3000
    counts = torch.zeros(len(p_logits), dtype=torch.float64)
    accepted_bf3 = 0
    for _ in range(trials):
        root = SpeculativeTreeNode(node_id=0, parent_id=-1, depth=0, token_id=0, draft_probs=q_draft)
        nodes = [root]
        parents = [-1]
        depths = [0]
        toks = [0]
        tok_to_cid: dict[int, int] = {}
        for _b in range(3):
            c_tok = sample_from_probs(q_draft, gen)
            if c_tok in tok_to_cid:
                root.branch_proposals.append((c_tok, tok_to_cid[c_tok]))
            else:
                cid = len(nodes)
                nodes.append(SpeculativeTreeNode(node_id=cid, parent_id=0, depth=1, token_id=c_tok))
                parents.append(0)
                depths.append(1)
                toks.append(c_tok)
                root.children.append(cid)
                tok_to_cid[c_tok] = cid
                root.branch_proposals.append((c_tok, cid))
        tree = SpeculativeTokenTree(nodes=nodes, parents=parents, depths=depths, token_ids=toks, max_depth=1)
        t_logits = p_logits.unsqueeze(0).repeat(tree.num_nodes, 1)
        step = TreeAttentionE8Verifier.verify_tree_logits(tree, t_logits, temperature=1.0, gen=gen)
        counts[step.emitted_tokens[0]] += 1.0
        accepted_bf3 += step.accepted_draft_count

    p_emp = (counts / float(trials)).float()
    tv_dist = 0.5 * float((p_emp - p_true).abs().sum().item())
    assert tv_dist < 0.03, f"Sampling distribution biased in {mode} mode: TV={tv_dist}"
    if mode == "correlated":
        # Multi-branch acceptance should exceed single-branch theoretical overlap sum(min(p, q))
        single_branch_overlap = float(torch.minimum(p_true, q_draft).sum().item())
        assert (accepted_bf3 / float(trials)) > single_branch_overlap


def test_adaptive_horizon_controller_grows_and_shrinks() -> None:
    cfg = AdaptiveHorizonConfig(
        initial_gamma=3, min_gamma=1, max_gamma=6, ema_alpha=0.5, grow_threshold=0.70, shrink_threshold=0.35
    )
    ctrl = AdaptiveDraftHorizonController(cfg)
    assert ctrl.current_gamma == 3

    # High acceptance -> grows up to max_gamma
    for _ in range(5):
        ctrl.update(accepted_draft_count=ctrl.current_gamma, proposed_depth=ctrl.current_gamma)
    assert ctrl.current_gamma == 6

    # Zero acceptance -> shrinks all the way down to min_gamma
    for _ in range(10):
        ctrl.update(accepted_draft_count=0, proposed_depth=ctrl.current_gamma)
    assert ctrl.current_gamma == 1
    assert all(cfg.min_gamma <= g <= cfg.max_gamma for g in ctrl.gamma_history)


def test_end_to_end_benchmark_meets_all_wave_13b_criteria() -> None:
    report = benchmark_self_speculative_e8(num_tokens=48, sampling_trials=2000, seed=2026)

    # 1. 100.0% bit-exact greedy parity + exact KV + sampling TV bound
    assert report["greedy_exact_match_rate"] == 1.0
    assert report["kv_max_abs_diff"] < 1e-4
    assert report["sampling_exactness"]["tv_distance"] < 0.035

    # 2. Strictly zero extra weight bytes
    assert report["extra_weight_bytes"] == 0
    assert report["vram_proof"]["all_tensors_shared"] is True

    # 3. >= 2.8x effective tokens/verify-step on correlated E8-1Bit draft/target logits
    assert report["correlated"]["tokens_per_verify_step"] >= 2.8

    # 4. Negative control: 100.0% exact target tokens, ~1.0 tokens/step, adaptive horizon shrink
    neg = report["negative_control"]
    assert neg["exact_match_rate"] == 1.0
    assert 1.0 <= neg["tokens_per_verify_step"] <= 1.25
    assert neg["adaptive_gamma_shrunk"] is True
    assert neg["final_gamma"] == 1
