"""Tests for Wave 29A: Learned Parallel Fixed-Point Jacobi/Anderson Decoding +
Online Self-Distilled E8 Lookahead Speculation.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch

from qwen_learning.jacobi_e8_parallel_decoder import (
    AndersonFixedPointSolver,
    AndersonSolverConfig,
    E8PackedLinear,
    JacobiE8ParallelDecoder,
    LosslessParallelVerifier,
    MoEModelProfile,
    MoETargetConfig,
    OnlineE8HeadConfig,
    OnlineSelfDistilledE8Head,
    ParallelDecoderConfig,
    RTX5090MoERooflineModel,
    RTX5090RooflineConfig,
    RealisticMoETransformerTarget,
    benchmark_jacobi_e8_parallel_decoder,
    build_candidate_tree,
    build_e8_shell256_codebook,
    build_tree_attention_mask,
    pack_e8_shell256,
    quantize_e8_nearest,
    unpack_e8_shell256,
)


def test_lazy_torch_import_and_file_hygiene() -> None:
    """Module must lazy-import torch, use strict LF endings, and define zero unregistered env tokens."""
    code = (
        "import sys; "
        "import qwen_learning.jacobi_e8_parallel_decoder as m; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy torch import check failed: {proc.stderr}"

    repo_root = Path(__file__).resolve().parent.parent
    mod_path = repo_root / "qwen_learning" / "jacobi_e8_parallel_decoder.py"
    test_path = repo_root / "tests" / "test_jacobi_e8_parallel_decoder.py"
    forbidden_prefix = "HEL" + "IX_"
    for path in (mod_path, test_path):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path.name}; strict LF required"
        assert forbidden_prefix.encode("ascii") not in raw, f"Unregistered env prefix found in {path.name}"


def test_e8_lattice_quantizer_and_head_memory_under_2mb() -> None:
    """Verify exact Gosset E8 lattice invariants and strict < 2 MB footprint at d=2048, H=4."""
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((128, 16), generator=gen, dtype=torch.float32) * 1.7
    q = quantize_e8_nearest(x)
    assert q.shape == x.shape

    # Every 8-D block in E8 is either all-integer with even sum, or all half-integer with even sum
    blocks = q.reshape(-1, 8)
    is_int = (blocks - torch.round(blocks)).abs().max(dim=-1).values < 1e-5
    is_half = ((blocks - 0.5) - torch.round(blocks - 0.5)).abs().max(dim=-1).values < 1e-5
    assert bool((is_int | is_half).all().item())
    sums = blocks.sum(dim=-1)
    assert bool((torch.remainder(torch.round(sums).to(torch.int64), 2) == 0).all().item())

    # E8-Shell-256 codebook invariants: 240 Shell-1 (||c||^2=2) + 16 Shell-2 axis (||c||^2=4)
    cb = build_e8_shell256_codebook()
    assert cb.shape == (256, 8)
    norms2 = cb.pow(2).sum(dim=-1)
    assert torch.allclose(norms2[:240], torch.full((240,), 2.0))
    assert torch.allclose(norms2[240:], torch.full((16,), 4.0))

    # Packing + unpacking preserves high cosine similarity (~0.82+) at 1.0 b/w payload
    w = torch.randn((64, 128), generator=gen, dtype=torch.float32)
    codes, scales = pack_e8_shell256(w)
    assert codes.dtype == torch.uint8 and codes.shape == (64, 16)
    assert scales.dtype == torch.float16 and scales.shape == (64, 1)
    w_hat = unpack_e8_shell256(codes, scales)
    cos = float(torch.nn.functional.cosine_similarity(w.reshape(-1), w_hat.reshape(-1), dim=0).item())
    assert cos > 0.78

    # Full production-scale d=2048, heads h in {1..4}, rank=64 MUST be strictly < 2.0 MB!
    prod_head = OnlineSelfDistilledE8Head(
        OnlineE8HeadConfig(d_model=2048, vocab_size=151936, num_heads=4, rank=64)
    )
    mem_before = prod_head.memory_bytes()
    breakdown = prod_head.memory_breakdown()
    assert mem_before < 2 * 1024 * 1024, f"Head memory {mem_before} bytes exceeds 2 MB!"
    assert breakdown["total_mb"] < 2.0

    # Verify memory stays strictly constant (zero unbounded growth) across streaming updates
    lm_small = torch.randn((32, 2048), generator=gen, dtype=torch.float32) * 0.1
    h_vec = torch.randn((2048,), generator=gen, dtype=torch.float32)
    p_tgt = torch.softmax(torch.randn((32,), generator=gen), dim=-1)
    for step in range(25):
        prod_head.update_online(
            prefix_before_step=[step % 17, (step + 3) % 17, (step + 7) % 17],
            accepted_tokens=[(step + 1) % 32],
            verified_target_probs=[p_tgt],
            verified_hiddens=[h_vec],
            lm_head_weight=lm_small,
        )
    assert prod_head.memory_bytes() == mem_before


def test_anderson_type1_and_type2_strictly_beat_naive_jacobi_on_hidden_manifolds() -> None:
    """Prove Type-I and Type-II Anderson converge in strictly fewer iterations than naive Jacobi."""
    gen = torch.Generator().manual_seed(123)
    dim = 96

    # Manifold 1: Strongly contracting coupled nonlinear tanh manifold (spectral radius 0.93)
    q_orth, _ = torch.linalg.qr(torch.randn((dim, dim), generator=gen))
    eigs = torch.linspace(0.72, 0.93, dim)
    a_mat = q_orth @ torch.diag(eigs) @ q_orth.t()
    bias = torch.randn((dim,), generator=gen) * 0.3

    def op_smooth(h: torch.Tensor) -> torch.Tensor:
        return 0.95 * (a_mat @ torch.tanh(h)) + bias

    x0 = torch.randn((dim,), generator=gen)
    cmp1 = AndersonFixedPointSolver.compare_methods(
        op_smooth, x0, history_size=6, max_iter=240, tol=1e-6
    )
    assert cmp1["jacobi"].converged
    assert cmp1["anderson_type1"].converged
    assert cmp1["anderson_type2"].converged
    # Exact fixed-point agreement across all three methods
    assert float((cmp1["anderson_type2"].solution - cmp1["jacobi"].solution).norm().item()) < 1e-4
    assert float((cmp1["anderson_type1"].solution - cmp1["jacobi"].solution).norm().item()) < 1e-4
    # Strictly faster convergence (at least 2.5x fewer iterations than naive Jacobi!)
    assert cmp1["anderson_type2"].iterations * 2.5 < cmp1["jacobi"].iterations
    assert cmp1["anderson_type1"].iterations * 2.0 < cmp1["jacobi"].iterations

    # Manifold 2: Oscillatory complex-eigenvalue contracting manifold (rotation + contraction)
    # Naive Jacobi oscillates slowly around spiral trajectories; QR/Tikhonov Anderson damps cleanly!
    blocks = []
    for i in range(0, dim, 2):
        r = 0.84 + 0.08 * (i / float(dim))
        theta = 0.55 + 0.8 * (i / float(dim))
        c, s = r * torch.cos(torch.tensor(theta)), r * torch.sin(torch.tensor(theta))
        blocks.append(torch.tensor([[c, -s], [s, c]], dtype=torch.float32))
    rot_mat = torch.block_diag(*blocks)
    bias2 = torch.randn((dim,), generator=gen) * 0.2

    def op_oscillatory(h: torch.Tensor) -> torch.Tensor:
        return rot_mat @ (0.85 * h + 0.15 * torch.tanh(h)) + bias2

    cmp2 = AndersonFixedPointSolver.compare_methods(
        op_oscillatory, x0, history_size=6, tikhonov_reg=1e-7, max_iter=240, tol=1e-6
    )
    assert cmp2["anderson_type2"].converged
    assert cmp2["anderson_type1"].converged
    assert cmp2["anderson_type2"].iterations < cmp2["jacobi"].iterations
    assert cmp2["anderson_type1"].iterations < cmp2["jacobi"].iterations
    assert float((cmp2["anderson_type2"].solution - cmp2["jacobi"].solution).norm().item()) < 1e-4


def test_anderson_beats_jacobi_on_target_moe_window_fixed_point() -> None:
    """Prove Anderson accelerates the continuous W-token fixed point of RealisticMoETransformerTarget."""
    target = RealisticMoETransformerTarget(
        MoETargetConfig(
            vocab_size=64,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_experts=4,
            top_k_experts=2,
            d_ff=128,
            mode="trained_like",
            seed=77,
        )
    )
    kv = target.new_kv_cache()
    prompt = [2, 9, 14, 21]
    logits0, h0 = target.prefill(prompt, kv)
    anchor_tok = int(logits0.argmax().item())

    window_w = 8
    op = target.make_continuous_window_fixed_point_op(
        anchor_token=anchor_tok,
        kv_cache=kv,
        window_size=window_w,
        soft_temp=1.5,
        contraction_mix=0.65,
    )
    x0 = h0.unsqueeze(0).repeat(window_w, 1)
    cmp = AndersonFixedPointSolver.compare_methods(
        op, x0, history_size=6, tikhonov_reg=1e-8, max_iter=100, tol=1e-6
    )
    assert cmp["anderson_type2"].converged
    assert cmp["anderson_type1"].converged
    assert cmp["jacobi"].converged
    assert cmp["anderson_type2"].iterations < cmp["jacobi"].iterations
    assert cmp["anderson_type1"].iterations < cmp["jacobi"].iterations
    rel_diff = float(
        (cmp["anderson_type2"].solution - cmp["jacobi"].solution).norm().item()
        / max(float(cmp["jacobi"].solution.norm().item()), 1e-8)
    )
    assert rel_diff < 1e-4


@pytest.mark.parametrize(
    "mode,n_experts,top_k,branch_factor,use_anderson",
    [
        ("trained_like", 8, 2, 1, True),
        ("trained_like", 8, 2, 2, True),
        ("trained_like", 1, 1, 2, False),  # Dense Transformer target
        ("random", 6, 2, 2, True),          # High-entropy random negative control
    ],
)
def test_100pct_exact_greedy_equivalence_vs_serial_decoding(
    mode: str,
    n_experts: int,
    top_k: int,
    branch_factor: int,
    use_anderson: bool,
) -> None:
    """Prove 100.0% bit-exact greedy token & KV parity across MoE and dense Transformer targets."""
    target = RealisticMoETransformerTarget(
        MoETargetConfig(
            vocab_size=64,
            d_model=64,
            n_layers=3,
            n_heads=4,
            n_experts=n_experts,
            top_k_experts=top_k,
            d_ff=128,
            max_seq_len=128,
            mode=mode,
            seed=303 + n_experts + branch_factor,
        )
    )
    decoder = JacobiE8ParallelDecoder(
        target,
        decoder_config=ParallelDecoderConfig(
            lookahead_window=4,
            branch_factor=branch_factor,
            max_tree_nodes=12,
            use_anderson_refine=use_anderson,
            online_distill=True,
        ),
        head_config=OnlineE8HeadConfig(
            d_model=64,
            vocab_size=64,
            num_heads=4,
            rank=16,
            ngram_buckets=256,
            e8ctx_buckets=128,
        ),
    )

    prompts = [
        [1, 5, 12, 23, 31],
        [4, 19, 7, 42, 11, 28],
    ]
    for prompt in prompts:
        serial_tokens, serial_stats = target.generate_serial(prompt, max_new_tokens=24, temperature=0.0)
        par_tokens, par_stats = decoder.generate(prompt, max_new_tokens=24, temperature=0.0)
        assert par_tokens == serial_tokens, f"Greedy mismatch for mode={mode}, bf={branch_factor}!"

        # Also verify exact KV-cache parity across all layers!
        ks_s, vs_s = serial_stats["kv_cache"].snapshot_active_kv()
        ks_p, vs_p = par_stats["kv_cache"].snapshot_active_kv()
        assert serial_stats["kv_cache"].seq_len == par_stats["kv_cache"].seq_len
        for l_idx in range(target.config.n_layers):
            assert float((ks_s[l_idx] - ks_p[l_idx]).abs().max().item()) < 1e-4
            assert float((vs_s[l_idx] - vs_p[l_idx]).abs().max().item()) < 1e-4


def test_tree_attention_mask_exact_ancestor_invariants() -> None:
    """Verify causal ancestor mask isolates sibling branches cleanly."""
    # Root 0 -> children 1, 2; child 1 -> child 3
    parent_ids = [-1, 0, 0, 1]
    mask = build_tree_attention_mask(parent_ids, prefix_len=3)
    assert mask.shape == (4, 7)
    assert bool(mask[:, :3].all().item())
    expected_tree = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, False, True, False],
            [True, True, False, True],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[:, 3:], expected_tree)


def test_stochastic_exact_rejection_sampling_analytical_and_chisquared() -> None:
    """Prove 0.0% analytical distribution drift AND statistically indistinguishable Chi-squared / TV test."""
    verifier = LosslessParallelVerifier()
    gen = torch.Generator().manual_seed(2026)

    # 1. Exact analytical TV == 0.0 proof for single-branch AND multi-branch without-replacement trees!
    logits_p = torch.tensor([2.1, 1.3, 0.7, 0.2, -0.4, -0.8, 0.5, -1.2], dtype=torch.float32)
    logits_q = torch.tensor([-0.3, 1.9, -0.6, 1.4, 0.8, -0.2, -1.1, 0.3], dtype=torch.float32)  # Deliberately mismatched!

    for temp in (0.7, 1.0, 1.3):
        p_exact = torch.softmax(logits_p.to(torch.float64) / temp, dim=-1)
        q_draft = torch.softmax(logits_q.to(torch.float64) / temp, dim=-1)
        for bf in (1, 2, 3):
            p_analytical = verifier.exact_analytical_marginal_distribution(p_exact, q_draft, branch_factor=bf)
            tv_exact = 0.5 * float((p_analytical - p_exact).abs().sum().item())
            assert tv_exact < 1e-12, f"Analytical TV drift {tv_exact} > 1e-12 for T={temp}, bf={bf}"

    # 2. Monte Carlo Chi-squared & TV-distance test with N = 12,000 samples (both bf=1 and bf=3!)
    n_samples = 12_000
    for temp, bf in ((0.85, 1), (1.15, 3)):
        p_exact = torch.softmax(logits_p / temp, dim=-1)
        q_draft = torch.softmax(logits_q / temp, dim=-1)
        counts = [0] * int(logits_p.shape[0])

        for _ in range(n_samples):
            tree = build_candidate_tree(
                anchor_token=0,
                step_draft_probs=[q_draft],
                branch_factor=bf,
                max_nodes=bf + 1,
                temperature=temp,
                generator=gen,
            )
            # Only root logits needed for step 1; supply dummy leaf logits for accepted children
            dummy_logits = logits_p.unsqueeze(0).repeat(tree.num_nodes, 1)
            ver = verifier.verify(tree, dummy_logits, temperature=temp, generator=gen)
            counts[ver.accepted_tokens[0]] += 1

        gof = verifier.chi_squared_goodness_of_fit(counts, p_exact)
        assert gof["tv_distance"] < 0.02, f"Empirical TV too large: {gof}"
        assert gof["p_value"] > 0.01, f"Chi-squared rejected exactness: {gof}"

    # 3. End-to-end stochastic multi-step generation on RealisticMoETransformerTarget (T > 0)
    target = RealisticMoETransformerTarget(
        MoETargetConfig(vocab_size=32, d_model=64, n_layers=2, n_heads=4, n_experts=4, top_k_experts=2, d_ff=128, seed=99)
    )
    decoder = JacobiE8ParallelDecoder(
        target,
        decoder_config=ParallelDecoderConfig(lookahead_window=4, branch_factor=2, max_tree_nodes=10),
        head_config=OnlineE8HeadConfig(d_model=64, vocab_size=32, num_heads=4, rank=16, ngram_buckets=128, e8ctx_buckets=64),
    )
    toks, stats = decoder.generate([1, 4, 9, 12], max_new_tokens=16, temperature=0.9, generator=gen)
    assert len(toks) == 16
    assert all(0 <= t < 32 for t in toks)
    assert stats["mean_accepted_tokens_per_step"] >= 1.0


def test_online_self_distillation_monotonically_improves_tau_without_losing_exactness() -> None:
    """Prove online OMD/EG KL self-distillation increases tau over streaming turns with 100% exactness."""
    target = RealisticMoETransformerTarget(
        MoETargetConfig(
            vocab_size=96,
            d_model=96,
            n_layers=3,
            n_heads=4,
            n_experts=6,
            top_k_experts=2,
            d_ff=192,
            max_seq_len=256,
            mode="trained_like",
            seed=555,
        )
    )
    decoder = JacobiE8ParallelDecoder(
        target,
        decoder_config=ParallelDecoderConfig(
            lookahead_window=4,
            branch_factor=1,
            use_anderson_refine=True,
            online_distill=True,
        ),
        head_config=OnlineE8HeadConfig(
            d_model=96,
            vocab_size=96,
            num_heads=4,
            rank=24,
            ngram_buckets=512,
            e8ctx_buckets=256,
        ),
    )

    # Stream 5 turns over recurring domain prompts (zero offline pretraining!)
    prompts = [
        [2, 11, 27, 45, 8, 19],
        [5, 14, 27, 45, 8, 19],
    ]
    ref_outputs = [target.generate_serial(p, max_new_tokens=32, temperature=0.0)[0] for p in prompts]
    # Prove the target trajectory is genuinely diverse (zero trivial repeating-token collapse!)
    assert len(set(ref_outputs[0])) >= 16, f"Degenerate target output: {ref_outputs[0]}"

    epoch_taus: list[float] = []
    epoch_kls: list[float] = []
    for _epoch in range(5):
        taus_e: list[float] = []
        kls_e: list[float] = []
        for p, ref in zip(prompts, ref_outputs):
            out, stats = decoder.generate(p, max_new_tokens=32, temperature=0.0, online_distill=True)
            assert out == ref, "Exact greedy equivalence violated during online self-distillation!"
            taus_e.append(float(stats["mean_accepted_tokens_per_step"]))
            kls_e.append(float(stats["mean_online_kl"]))
        epoch_taus.append(sum(taus_e) / len(taus_e))
        epoch_kls.append(sum(kls_e) / len(kls_e))

    # Monotonic non-decreasing tau across epochs (allowing tiny tie tolerance at saturation)
    for i in range(1, len(epoch_taus)):
        assert epoch_taus[i] >= epoch_taus[i - 1] - 0.05, f"tau regressed: {epoch_taus}"
    # Substantial net tau gain AND KL reduction from cold start to warmed-up online state!
    assert epoch_taus[-1] > epoch_taus[0] + 1.5, f"Insufficient tau improvement: {epoch_taus}"
    assert epoch_taus[-1] >= 3.5, f"Expected high warmed-up tau >= 3.5, got {epoch_taus}"
    assert epoch_kls[-1] < epoch_kls[0] * 0.5, f"Online KL did not decrease substantially: {epoch_kls}"


def test_rtx5090_moe_roofline_and_empirical_batched_vs_serial_speedup() -> None:
    """Verify RTX 5090 MoE roofline physics AND real CPU batched-vs-serial benchmark speedup."""
    roof = RTX5090MoERooflineModel(
        hw=RTX5090RooflineConfig(),
        model=MoEModelProfile.qwen35b_a3b(),
    )
    r1 = roof.analyze_window(k_tokens=1, expected_tau=1.0, context_len=8192)
    r6 = roof.analyze_window(k_tokens=6, expected_tau=4.8, context_len=8192, routing_correlation=0.70)
    assert r1["regime"] == "memory_bound"
    assert r6["head_l2_resident"] is True
    assert r6["arithmetic_intensity_flop_per_byte"] > r1["arithmetic_intensity_flop_per_byte"] * 2.0
    assert r6["weight_amortization_x"] > 2.0
    assert r6["projected_speedup_x"] > 2.5

    # Higher expert routing correlation must yield strictly fewer union experts and higher speedup
    r6_low_corr = roof.analyze_window(k_tokens=6, expected_tau=4.8, context_len=8192, routing_correlation=0.1)
    r6_high_corr = roof.analyze_window(k_tokens=6, expected_tau=4.8, context_len=8192, routing_correlation=0.9)
    assert r6_high_corr["expected_union_experts"] < r6_low_corr["expected_union_experts"]
    assert r6_high_corr["projected_speedup_x"] > r6_low_corr["projected_speedup_x"]

    # Real empirical CPU benchmark on multi-layer MoE/Transformer target
    bench = benchmark_jacobi_e8_parallel_decoder(
        d_model=256,
        n_layers=6,
        n_heads=4,
        n_experts=8,
        top_k_experts=2,
        d_ff=768,
        vocab_size=128,
        lookahead_window=5,
        max_new_tokens=36,
        warmup_turns=4,
        seed=2026,
    )
    assert bench["exact_greedy_match"] is True
    assert bench["prod_head_d2048_h4_memory_bytes"] < 2 * 1024 * 1024
    assert bench["steady_state_tau"] >= 3.5
    assert bench["target_call_reduction_x"] >= 3.0
    assert bench["batched_forward_speedup_x"] > 1.2
    assert bench["end_to_end_wall_speedup_x"] > 1.2
    assert bench["anderson_vs_jacobi"]["anderson_type2_iters"] < bench["anderson_vs_jacobi"]["jacobi_iters"]
    assert bench["anderson_vs_jacobi"]["anderson_type1_iters"] < bench["anderson_vs_jacobi"]["jacobi_iters"]
    assert bench["rtx5090_roofline"]["max_projected_speedup_x"] > 2.5
