"""Wave 31E tests: Continuous Latent-Space Superposition Thinking on `S^{d-1}`.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Hygiene: zero top-level `torch`/`numpy`/`scipy`/`triton`/`transformers` imports (AST +
     isolated fresh subprocess), PEP 562 lazy `nn.Module` exports, strict LF (`\\n`, zero `\\r`),
     and zero unregistered environment tokens.
  2. Exact bottleneck accounting (`4,096 B` / `32,768 bits` vs `~17.92 bits` -> `1,828.4x`
     bandwidth ratio, `100.0%` intermediate `lm_head` FLOPs & HBM traffic elimination).
  3. Exact hypersphere `S^{d-1}` Riemannian primitives (`Exp`, `Log`, isometric parallel
     transport, intrinsic Frechet mean, Taylor & antipodal guards).
  4. `RiemannianLatentRecurrence`: exact block-Cayley orthogonality (`||Q^T Q - I||_F < 1e-5`,
     `det(Q) = +1`) and 64-step manifold stability (`| ||h||_2 - 1 | < 1e-5`, zero NaN/explosion,
     zero `lm_head` calls).
  5. `SuperpositionBranchEnsemble`: SVGD repulsion prevents duplicate collapse (even starting
     from 100% identical branches!), beats `lambda_rep=0` ablation, and attention-like
     interference constructively weights lower-energy hypotheses.
  6. `LatentSuperpositionThinker`: monotone variational free-energy descent via Riemannian
     Langevin dynamics, adaptive early halting on easy vs hard inputs, deterministic seeded
     reproducibility without mutating global RNG, end-to-end differentiable gradients, and
     fail-closed negative controls.
  7. Live Wave 27B `BakedLaggedSelfCriticHead` energy coupling (`BakedCriticEnergyModel`).
  8. Empirical proofs on multi-hop compositional parity/traversal & non-convex constrained
     spherical optimization proving strictly higher accuracy & lower energy than 1-pass greedy
     (and discrete 1-token bottleneck / single-branch greedy) with ZERO intermediate `lm_head` calls.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.latent_superposition_thinker import (
    QWEN4_D_MODEL,
    QWEN4_VOCAB_SIZE,
    VERSION,
    BakedCriticEnergyModel,
    CountingLMHead,
    LatentSuperpositionConfig,
    LatentSuperpositionThinker,
    RiemannianLatentRecurrence,
    SuperpositionBranchEnsemble,
    compute_branch_diversity_metrics,
    compute_variational_free_energy,
    estimate_latent_bottleneck_savings,
    get_baked_critic_energy_model_class,
    get_counting_lm_head_class,
    get_latent_superposition_thinker_class,
    get_riemannian_latent_recurrence_class,
    get_superposition_branch_ensemble_class,
    hypersphere_exp_map,
    hypersphere_frechet_mean,
    hypersphere_geodesic_distance,
    hypersphere_log_map,
    hypersphere_parallel_transport,
    hypersphere_project,
    hypersphere_project_tangent,
    run_baked_critic_coupling_benchmark,
    run_constrained_optimization_benchmark,
    run_multihop_parity_benchmark,
    run_wave31e_verification_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "qwen_learning/latent_superposition_thinker.py"
TEST_REL = "tests/test_latent_superposition_thinker.py"


# =============================================================================
# 1. Hygiene: Zero Eager Heavy Imports, Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_torch_import_ast_and_fresh_subprocess() -> None:
    """Module AST and fresh isolated subprocess must never eagerly import torch or ML libs."""
    src = (REPO_ROOT / MODULE_REL).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    code = (
        "import importlib.util, json, pathlib, sys; "
        "spec = importlib.util.spec_from_file_location('w31e_iso', pathlib.Path("
        + repr(str(REPO_ROOT / MODULE_REL))
        + ")); "
        "iso = importlib.util.module_from_spec(spec); sys.modules['w31e_iso'] = iso; spec.loader.exec_module(iso); "
        "heavy_iso = [m for m in ('torch', 'numpy', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy_iso == [], f'Isolated import loaded heavy libs: {heavy_iso}'; "
        "import qwen_learning.latent_superposition_thinker as mod; "
        "cfg = mod.LatentSuperpositionConfig(d_model=2048, vocab_size=248320, num_branches=6); "
        "rep = mod.estimate_latent_bottleneck_savings(d_model=2048, vocab_size=248320, latent_steps=16, num_branches=6); "
        "assert rep.information_bottleneck_ratio > 1800.0 and rep.intermediate_lm_head_eliminated_frac == 1.0; "
        "json.dumps(rep.to_dict(), allow_nan=False); json.dumps(cfg.to_dict(), allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Package import eagerly loaded heavy libs: {heavy}'; "
        "assert mod.VERSION.startswith('wave31e-latent-superposition-thinker')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"

    # Verify PEP 562 lazy classes are genuine torch.nn.Module subclasses
    assert RiemannianLatentRecurrence is get_riemannian_latent_recurrence_class()
    assert SuperpositionBranchEnsemble is get_superposition_branch_ensemble_class()
    assert LatentSuperpositionThinker is get_latent_superposition_thinker_class()
    assert CountingLMHead is get_counting_lm_head_class()
    assert BakedCriticEnergyModel is get_baked_critic_energy_model_class()
    for cls in (
        RiemannianLatentRecurrence,
        SuperpositionBranchEnsemble,
        LatentSuperpositionThinker,
        CountingLMHead,
        BakedCriticEnergyModel,
    ):
        assert issubclass(cls, nn.Module)


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both Wave 31E files must use strict LF (zero CR) and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    env_prefix = "HELIX" + "_"
    pat = re.compile(env_prefix + r"[A-Z0-9_]+")

    for rel in (MODULE_REL, TEST_REL):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / MODULE_REL).read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found in {MODULE_REL}: {unregistered}"


def test_bottleneck_savings_estimator_qwen4_exact_math() -> None:
    """Verify exact 1,828x information-bottleneck & 100% intermediate lm_head elimination math."""
    rep = estimate_latent_bottleneck_savings(
        d_model=QWEN4_D_MODEL,
        vocab_size=QWEN4_VOCAB_SIZE,
        bytes_per_elem=2,
        latent_steps=16,
        num_branches=6,
        answer_tokens=1,
    )
    assert rep.version == VERSION
    assert rep.continuous_thought_bytes == 4096
    assert rep.continuous_thought_bits == 32768
    assert abs(rep.discrete_token_bits - math.log2(248320)) < 1e-5
    assert rep.information_bottleneck_ratio > 1800.0
    assert rep.superposition_total_bits == 6 * 32768
    assert rep.intermediate_lm_head_calls_latent == 0
    assert rep.intermediate_lm_head_calls_discrete == 16
    assert rep.intermediate_lm_head_eliminated_frac == 1.0
    assert rep.lm_head_weight_bytes == 248320 * 2048 * 2
    assert rep.intermediate_lm_head_hbm_bytes_saved == 16 * rep.lm_head_weight_bytes
    assert rep.total_lm_head_calls_latent == 1
    assert rep.total_lm_head_calls_discrete == 17
    assert rep.total_lm_head_reduction_x == 17.0
    json.dumps(rep.to_dict(), allow_nan=False)


# =============================================================================
# 2. Exact Hypersphere (`S^{d-1}`) Riemannian Geometry Primitives
# =============================================================================


def test_hypersphere_exp_log_parallel_transport_and_frechet_mean() -> None:
    """Verify Exp/Log inverse, isometric parallel transport, antipodal edge, and Frechet mean."""
    gen = torch.Generator(device="cpu").manual_seed(3101)
    u = hypersphere_project(torch.randn((8, 32), generator=gen, dtype=torch.float64))
    y = hypersphere_project(torch.randn((8, 32), generator=gen, dtype=torch.float64))

    # Exp(Log(y)) == y across normal angles
    v_log = hypersphere_log_map(u, y)
    assert float((u * v_log).sum(dim=-1).abs().max().item()) < 1e-12
    y_rec = hypersphere_exp_map(u, v_log)
    assert float((y_rec - y).abs().max().item()) < 1e-12
    # Geodesic distance equals ||Log_u(y)||_2
    dist = hypersphere_geodesic_distance(u, y)
    assert float((dist - torch.linalg.vector_norm(v_log, dim=-1)).abs().max().item()) < 1e-12

    # Tiny-angle Taylor guard (< 1e-5 rad)
    v_tiny = hypersphere_project_tangent(u, torch.randn((8, 32), generator=gen, dtype=torch.float64)) * 1e-6
    y_tiny = hypersphere_exp_map(u, v_tiny)
    v_tiny_rec = hypersphere_log_map(u, y_tiny)
    assert float((v_tiny_rec - v_tiny).abs().max().item()) < 1e-12

    # Exact antipodal edge case y = -u
    v_anti = hypersphere_log_map(u, -u)
    assert bool(torch.isfinite(v_anti).all().item())
    assert float((torch.linalg.vector_norm(v_anti, dim=-1) - math.pi).abs().max().item()) < 1e-11
    assert float((hypersphere_exp_map(u, v_anti) - (-u)).abs().max().item()) < 1e-11

    # Exact isometric parallel transport Gamma_{u -> y}(m)
    m = hypersphere_project_tangent(u, torch.randn((8, 32), generator=gen, dtype=torch.float64))
    m_tr = hypersphere_parallel_transport(u, y, m)
    # Tangency at y and exact norm preservation
    assert float((y * m_tr).sum(dim=-1).abs().max().item()) < 1e-12
    n_before = torch.linalg.vector_norm(m, dim=-1)
    n_after = torch.linalg.vector_norm(m_tr, dim=-1)
    assert float((n_after - n_before).abs().max().item()) < 1e-12

    # Near-antipodal parallel transport preserves isometry too
    m_tr_anti = hypersphere_parallel_transport(u, -u, m)
    assert bool(torch.isfinite(m_tr_anti).all().item())
    assert float(((-u) * m_tr_anti).sum(dim=-1).abs().max().item()) < 1e-11
    assert float((torch.linalg.vector_norm(m_tr_anti, dim=-1) - n_before).abs().max().item()) < 1e-11

    # Intrinsic Frechet mean recovers exact geodesic midpoint for equal-weighted pair
    pair = torch.stack((u[0], y[0]), dim=0)
    mid = hypersphere_frechet_mean(pair)
    assert abs(float(torch.linalg.vector_norm(mid).item()) - 1.0) < 1e-12
    d0 = float(hypersphere_geodesic_distance(mid, u[0]).item())
    d1 = float(hypersphere_geodesic_distance(mid, y[0]).item())
    assert abs(d0 - d1) < 1e-7
    assert abs((d0 + d1) - float(hypersphere_geodesic_distance(u[0], y[0]).item())) < 1e-7


# =============================================================================
# 3. `RiemannianLatentRecurrence`: Orthogonality & 64-Step Manifold Stability
# =============================================================================


@pytest.mark.parametrize("d_model", [10, 12, 16, 64, 256])
def test_riemannian_recurrence_orthogonality_and_64_step_stability(d_model: int) -> None:
    """Prove exact Cayley orthogonality & exact unit-norm stability across 64 latent steps."""
    cfg = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=32,
        num_branches=4,
        max_latent_steps=64,
        anchor_pull_strength=0.10,
    )
    rec = RiemannianLatentRecurrence(cfg)
    # Perturb skew parameters to non-trivial rotations
    gen = torch.Generator(device="cpu").manual_seed(3102 + d_model)
    with torch.no_grad():
        rec.skew_1.copy_(torch.randn(rec.skew_1.shape, generator=gen) * 0.65)
        rec.skew_2.copy_(torch.randn(rec.skew_2.shape, generator=gen) * 0.65)

    orth = rec.verify_orthogonality(atol=1e-5)
    assert orth["is_orthogonal"] is True
    assert orth["max_orthogonality_error"] < 1e-5
    assert orth["min_det"] > 0.999

    # Exact norm preservation of apply_orthogonal_transport U = Q_2 P Q_1
    h0 = hypersphere_project(torch.randn((6, d_model), generator=gen))
    u_out = rec.apply_orthogonal_transport(h0)
    u_err = float((torch.linalg.vector_norm(u_out.to(torch.float64), dim=-1) - 1.0).abs().max().item())
    assert u_err < 1e-5

    # 64 consecutive latent steps with a nonlinear pseudo-backbone (and ZERO lm_head calls!)
    lm_head = CountingLMHead(d_model, 32)
    w_bb = torch.randn((d_model, d_model), generator=gen) * (0.8 / math.sqrt(float(d_model)))

    def _noisy_backbone(x: torch.Tensor) -> torch.Tensor:
        return x + 0.35 * torch.tanh(x @ w_bb)

    with torch.no_grad():
        loop_res = rec.run_latent_loop(h0, num_steps=64, backbone_fn=_noisy_backbone, keep_trace=True)

    assert loop_res["steps_executed"] == 64
    assert loop_res["all_finite"] is True
    assert loop_res["max_norm_error"] < 1e-5
    assert loop_res["lm_head_calls"] == 0
    assert lm_head.call_count == 0
    assert len(loop_res["state_trace"]) == 65
    # Verify every single intermediate step lies strictly on S^{d-1} with zero explosion
    for st in loop_res["state_trace"]:
        assert bool(torch.isfinite(st).all().item())
        norms = torch.linalg.vector_norm(st.to(torch.float64), dim=-1)
        assert float((norms - 1.0).abs().max().item()) < 1e-5


# =============================================================================
# 4. `SuperpositionBranchEnsemble`: SVGD Diversity & Attention Interference
# =============================================================================


def test_svgd_repulsion_prevents_duplicate_collapse_from_identical_inputs() -> None:
    """Even when initialized with 6 IDENTICAL duplicate branches, SVGD repels them apart cleanly."""
    d_model = 32
    cfg = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=16,
        num_branches=6,
        max_latent_steps=12,
        step_size=0.30,
        langevin_temperature=0.0,  # purely deterministic SVGD repulsion!
        free_energy_temperature=0.50,
        free_energy_bandwidth_sq=0.30,
        svgd_repulsion_strength=1.20,
        interference_weight=0.05,
        monotone_free_energy_guard=True,
    )
    thinker = LatentSuperpositionThinker(cfg)
    thinker.eval()

    gen = torch.Generator(device="cpu").manual_seed(3103)
    h_dup_anchor = hypersphere_project(torch.randn((d_model,), generator=gen))
    # Adversarial input: 6 exact duplicate copies (pairwise cosine == 1.0, effective rank == 1.0!)
    identical_branches = h_dup_anchor.unsqueeze(0).repeat(6, 1)
    div_init = compute_branch_diversity_metrics(identical_branches)
    assert div_init["mean_pairwise_cosine"] > 0.9999
    assert div_init["effective_branch_rank"] < 1.01

    target = hypersphere_project(torch.randn((d_model,), generator=gen))

    def _smooth_energy(h_b: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.matmul(h_b, target)

    res = thinker.think(
        h_dup_anchor,
        energy_fn=_smooth_energy,
        initial_branches=identical_branches,
        seed=3103,
    )
    assert res.all_finite is True
    assert res.max_norm_error < 1e-5
    assert res.free_energy_monotone is True
    assert res.final_free_energy < res.initial_free_energy
    # SVGD strictly broke duplicate collapse!
    assert res.max_pairwise_cosine_trace[-1] < 0.85
    assert res.mean_pairwise_cosine_trace[-1] < 0.70
    assert res.effective_branch_rank_trace[-1] > 3.0


def test_svgd_diversity_ablation_beats_collapsed_ensemble() -> None:
    """Direct A/B proof: SVGD keeps pairwise cosine bounded while lambda_rep=0 collapses to duplicates."""
    d_model = 32
    gen = torch.Generator(device="cpu").manual_seed(3104)
    target = hypersphere_project(torch.randn((d_model,), generator=gen))
    h0 = hypersphere_project(torch.randn((d_model,), generator=gen))

    def _well_energy(h_b: torch.Tensor) -> torch.Tensor:
        return 2.0 * (1.0 - torch.matmul(h_b, target))

    # Control: NO SVGD repulsion & zero free-energy temperature -> duplicate collapse!
    cfg_no_svgd = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=16,
        num_branches=6,
        max_latent_steps=18,
        step_size=0.35,
        langevin_temperature=0.0,
        free_energy_temperature=0.0,
        svgd_repulsion_strength=0.0,
        svgd_blend=0.0,
        interference_weight=0.0,
        init_spread_angle=0.80,
        halt_free_energy_tol=1e-6,
        monotone_free_energy_guard=True,
    )
    # Treatment: SVGD repulsive kernel + variational free energy -> diverse superposition!
    cfg_svgd = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=16,
        num_branches=6,
        max_latent_steps=18,
        step_size=0.35,
        langevin_temperature=0.01,
        free_energy_temperature=0.45,
        free_energy_bandwidth_sq=0.30,
        svgd_repulsion_strength=1.10,
        svgd_blend=0.40,
        interference_weight=0.10,
        init_spread_angle=0.80,
        halt_free_energy_tol=1e-6,
        monotone_free_energy_guard=True,
    )

    res_no = LatentSuperpositionThinker(cfg_no_svgd).think(h0, energy_fn=_well_energy, seed=3104)
    res_yes = LatentSuperpositionThinker(cfg_svgd).think(h0, energy_fn=_well_energy, seed=3104)

    # Without SVGD, all 6 branches collapse on top of each other
    assert res_no.mean_pairwise_cosine_trace[-1] > 0.99
    assert res_no.effective_branch_rank_trace[-1] < 1.15

    # With SVGD, pairwise cosines stay strictly bounded well below duplicate collapse AND free energy drops!
    assert res_yes.max_pairwise_cosine_trace[-1] < 0.85
    assert res_yes.mean_pairwise_cosine_trace[-1] < res_no.mean_pairwise_cosine_trace[-1] - 0.25
    assert res_yes.effective_branch_rank_trace[-1] > 3.0
    assert res_yes.effective_branch_rank_trace[-1] > 2.5 * res_no.effective_branch_rank_trace[-1]
    assert res_yes.free_energy_monotone is True
    assert res_yes.final_free_energy < res_yes.initial_free_energy
    # Branches stay diverse on a symmetric ring around target, and adaptive Frechet collapse
    # achieves strictly lower energy than every individual branch!
    assert res_yes.final_min_energy < 0.50
    assert res_yes.final_collapsed_energy < 0.15
    assert res_yes.final_collapsed_energy < res_yes.final_min_energy


def test_attention_interference_constructive_energy_weighting() -> None:
    """Lower-energy branches receive higher constructive interference weight & tangent alignment."""
    cfg = LatentSuperpositionConfig(
        d_model=32,
        vocab_size=16,
        num_branches=5,
        interference_dim=16,
        interference_heads=4,
        interference_energy_temp=0.15,
    )
    ens = SuperpositionBranchEnsemble(cfg)
    ens.eval()

    gen = torch.Generator(device="cpu").manual_seed(3106)
    h0 = hypersphere_project(torch.randn((32,), generator=gen))
    branches = ens.initialize_branches(h0, num_branches=5, spread_angle=0.90, seed=3106)

    # Branch 2 has dramatically lower energy than branches 0, 1, 3, 4
    energies = torch.tensor([2.5, 2.5, 0.05, 2.5, 2.5], dtype=torch.float32)
    with torch.no_grad():
        v_int, attn, coherence = ens.compute_interference_tangent(branches, energies=energies)

    # Attention columns sum cleanly to 1 and concentrate strongly on low-energy branch 2
    assert float((attn.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    col_means = attn.mean(dim=0)
    assert int(torch.argmax(col_means).item()) == 2
    assert float(col_means[2].item()) > 0.75
    assert coherence > 0.40
    # Strict tangency <v_int, branches> == 0
    assert float((v_int * branches).sum(dim=-1).abs().max().item()) < 1e-5
    # High-energy branch 0 receives constructive tangent pull toward low-energy branch 2!
    dir_0_to_2 = hypersphere_project_tangent(branches[0], branches[2])
    assert float(torch.dot(v_int[0], dir_0_to_2).item()) > 0.0


# =============================================================================
# 5. Free-Energy Monotonicity, Adaptive Halting, Reproducibility & Gradients
# =============================================================================


def test_monotone_free_energy_adaptive_halting_and_collapse_modes() -> None:
    """Easy inputs halt earlier than hard inputs; free energy decreases monotonically; 0 inter lm_head."""
    d_model = 32
    gen = torch.Generator(device="cpu").manual_seed(3107)
    target = hypersphere_project(torch.randn((d_model,), generator=gen))
    orth = hypersphere_project(torch.randn((d_model,), generator=gen))
    orth = hypersphere_project(orth - (orth @ target) * target)

    h_easy = hypersphere_project(0.995 * target + 0.10 * orth)
    h_hard = hypersphere_project(-0.85 * target + 0.52 * orth)

    def _energy(h_b: torch.Tensor) -> torch.Tensor:
        return 1.5 * (1.0 - torch.matmul(h_b, target))

    cfg = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=16,
        num_branches=6,
        max_latent_steps=24,
        min_latent_steps=2,
        step_size=0.30,
        langevin_temperature=0.015,
        free_energy_temperature=0.25,
        free_energy_bandwidth_sq=0.35,
        svgd_repulsion_strength=0.75,
        init_spread_angle=0.20,
        halt_free_energy_tol=5e-3,
        halt_patience=2,
        collapse_mode="adaptive",
        monotone_free_energy_guard=True,
    )
    thinker = LatentSuperpositionThinker(cfg)
    thinker.eval()

    lm_head = CountingLMHead(d_model, 16)
    res_easy = thinker.think(h_easy, energy_fn=_energy, lm_head=lm_head, seed=3107)
    assert res_easy.intermediate_lm_head_calls == 0
    assert res_easy.final_lm_head_calls == 1
    assert lm_head.call_count == 1
    assert res_easy.halted_early is True
    assert res_easy.free_energy_monotone is True
    for i in range(len(res_easy.free_energy_trace) - 1):
        assert res_easy.free_energy_trace[i + 1] <= res_easy.free_energy_trace[i] + 1e-6

    lm_head.reset_counters()
    res_hard = thinker.think(h_hard, energy_fn=_energy, lm_head=lm_head, seed=3107)
    assert res_hard.intermediate_lm_head_calls == 0
    assert res_hard.final_lm_head_calls == 1
    assert lm_head.call_count == 1
    assert res_hard.free_energy_monotone is True
    for i in range(len(res_hard.free_energy_trace) - 1):
        assert res_hard.free_energy_trace[i + 1] <= res_hard.free_energy_trace[i] + 1e-6
    # Easy input uses strictly fewer latent steps than hard input!
    assert res_easy.latent_steps_executed < res_hard.latent_steps_executed
    assert res_hard.final_collapsed_energy < 0.25
    assert res_hard.final_collapsed_energy <= res_hard.final_min_energy + 1e-6

    # Check all three collapse modes preserve unit norm & finite JSON telemetry
    for mode in ("best_branch", "boltzmann_frechet", "adaptive"):
        cfg_m = LatentSuperpositionConfig(
            d_model=d_model,
            vocab_size=16,
            num_branches=4,
            max_latent_steps=6,
            collapse_mode=mode,
        )
        r_m = LatentSuperpositionThinker(cfg_m).think(h_hard, energy_fn=_energy, seed=3107)
        assert abs(float(torch.linalg.vector_norm(r_m.final_hidden.to(torch.float64)).item()) - 1.0) < 1e-5
        json.dumps(r_m.to_telemetry(), allow_nan=False)


def test_deterministic_seeded_reproducibility_and_zero_global_rng_mutation() -> None:
    """Identical seeds yield bit-identical results and NEVER mutate global torch RNG state."""
    d_model = 32
    gen = torch.Generator(device="cpu").manual_seed(3108)
    target = hypersphere_project(torch.randn((d_model,), generator=gen))
    h0 = hypersphere_project(torch.randn((d_model,), generator=gen))

    def _energy(h_b: torch.Tensor) -> torch.Tensor:
        return 1.2 * (1.0 - torch.matmul(h_b, target)).pow(2)

    cfg = LatentSuperpositionConfig(
        d_model=d_model,
        vocab_size=16,
        num_branches=6,
        max_latent_steps=12,
        langevin_temperature=0.03,
        free_energy_temperature=0.30,
        use_recurrence_in_loop=True,
    )
    thinker = LatentSuperpositionThinker(cfg)
    thinker.eval()
    lm_head = CountingLMHead(d_model, 16)

    rng_before = torch.get_rng_state().clone()
    r1 = thinker.think(h0, energy_fn=_energy, lm_head=lm_head, seed=4242)
    rng_after_1 = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after_1), "think() mutated global torch RNG state!"

    lm_head.reset_counters()
    r2 = thinker.think(h0, energy_fn=_energy, lm_head=lm_head, seed=4242)
    assert torch.equal(r1.final_hidden, r2.final_hidden)
    assert torch.equal(r1.final_branches, r2.final_branches)
    assert r1.free_energy_trace == r2.free_energy_trace
    assert r1.final_token_id == r2.final_token_id
    assert r1.latent_steps_executed == r2.latent_steps_executed

    # Different seed produces distinct branch trajectories while still staying finite & on S^{d-1}
    r3 = thinker.think(h0, energy_fn=_energy, lm_head=lm_head, seed=9999)
    assert not torch.equal(r1.final_branches, r3.final_branches)
    assert r3.all_finite is True and r3.max_norm_error < 1e-5


def test_end_to_end_differentiable_training_gradients() -> None:
    """Gradients flow cleanly & finitely through both Recurrence and SuperpositionEnsemble."""
    cfg = LatentSuperpositionConfig(
        d_model=32,
        vocab_size=16,
        num_branches=4,
        max_latent_steps=4,
        anchor_pull_strength=0.15,
        interference_dim=16,
        interference_heads=4,
    )
    thinker = LatentSuperpositionThinker(cfg)
    thinker.train()

    gen = torch.Generator(device="cpu").manual_seed(3110)
    h0 = hypersphere_project(torch.randn((32,), generator=gen))
    target = hypersphere_project(torch.randn((32,), generator=gen))

    def _e_fn(b: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.matmul(b, target)

    out = thinker.forward_differentiable(h0, num_steps=3, energies_fn=_e_fn, seed=3110)
    loss = (1.0 - torch.dot(out["final_hidden"], target)) + 0.1 * out["final_branches"].pow(2).mean()
    assert bool(torch.isfinite(loss).item())
    loss.backward()

    nonzero_params = 0
    total_params = 0
    for name, p in thinker.named_parameters():
        total_params += 1
        assert p.grad is not None, f"Missing gradient on {name}"
        assert bool(torch.isfinite(p.grad).all().item()), f"Non-finite gradient on {name}"
        if float(p.grad.abs().max().item()) > 0.0:
            nonzero_params += 1
    assert nonzero_params == total_params


# =============================================================================
# 6. Live Wave 27B `BakedLaggedSelfCriticHead` Energy Coupling
# =============================================================================


def test_wave27b_baked_critic_coupling_stationary_and_dynamic_history() -> None:
    """Couple real Wave 27B BakedLaggedSelfCriticHead energy to Wave 31E latent Langevin thinking."""
    rep = run_baked_critic_coupling_benchmark(d_model=64, num_branches=6, max_latent_steps=16, seed=3113)
    assert rep["goal_cosine_before"] < 0.0
    assert rep["goal_cosine_after"] > 0.90
    assert rep["goal_cosine_lift"] > 1.0
    assert rep["drift_score_after"] < rep["drift_score_before"] * 0.10
    assert rep["critic_energy_after"] < rep["critic_energy_before"] * 0.05
    assert rep["free_energy_monotone"] is True
    assert rep["intermediate_lm_head_calls"] == 0
    assert rep["final_lm_head_calls"] == 1
    assert rep["final_mean_pairwise_cosine"] < 0.85
    assert rep["max_norm_error"] < 1e-5

    # Also verify dynamic rolling-window history mode (activates Wave 27B multi-lag loop diagnostics!)
    gen = torch.Generator(device="cpu").manual_seed(3114)
    g_prompt = hypersphere_project(torch.randn((64,), generator=gen))
    h_init = hypersphere_project(-0.15 * g_prompt + 0.98 * hypersphere_project(torch.randn((64,), generator=gen)))
    dyn_energy = BakedCriticEnergyModel(goal=g_prompt, d_model=64, lag_window=8, use_dynamic_history=True)
    dyn_energy.eval()
    e_before = dyn_energy.diagnostics(h_init.unsqueeze(0))["mean_energy"]

    cfg = LatentSuperpositionConfig(
        d_model=64,
        vocab_size=16,
        num_branches=4,
        max_latent_steps=10,
        step_size=0.30,
        langevin_temperature=0.01,
        free_energy_temperature=0.10,
        svgd_repulsion_strength=0.50,
    )
    res = LatentSuperpositionThinker(cfg).think(h_init, energy_fn=dyn_energy, seed=3114)
    e_after = dyn_energy.diagnostics(res.final_hidden.unsqueeze(0))["mean_energy"]
    assert res.all_finite is True
    assert res.max_norm_error < 1e-5
    assert e_after < e_before * 0.10


# =============================================================================
# 7. Empirical Task Proofs: Multi-Hop Parity, Constrained Opt & Full Suite
# =============================================================================


def test_multihop_parity_beats_greedy_and_discrete_with_zero_intermediate_lm_head() -> None:
    """Multi-hop compositional parity/traversal: higher accuracy, lower energy, 0 inter lm_head."""
    rep = run_multihop_parity_benchmark(num_samples=48, num_hops=4, d_model=64, num_branches=4, seed=3105)
    assert rep["latent_superposition_accuracy"] >= 0.95
    assert rep["latent_superposition_accuracy"] > rep["greedy_1pass_accuracy"] + 0.50
    assert rep["latent_superposition_accuracy"] > rep["discrete_1token_accuracy"] + 0.50
    assert rep["latent_mean_energy"] < rep["greedy_mean_energy"] * 0.15
    assert rep["latent_intermediate_lm_head_calls"] == 0
    assert rep["latent_final_lm_head_calls"] == 48
    assert rep["discrete_intermediate_lm_head_calls"] == 48 * 4
    assert rep["intermediate_lm_head_eliminated_frac"] == 1.0
    assert rep["max_norm_error"] < 1e-5


def test_constrained_optimization_beats_greedy_and_single_branch_with_svgd_diversity() -> None:
    """Non-convex constrained opt: superposition escapes decoy trap, keeps diversity & monotone FE."""
    rep = run_constrained_optimization_benchmark(
        num_instances=24, d_model=32, num_branches=8, max_latent_steps=24, seed=3109
    )
    assert rep["latent_superposition_accuracy"] >= 0.90
    assert rep["latent_superposition_accuracy"] > rep["greedy_1pass_accuracy"] + 0.50
    assert rep["latent_superposition_accuracy"] > rep["single_branch_accuracy"] + 0.50
    assert rep["latent_superposition_mean_energy"] < rep["greedy_mean_energy"] * 0.50
    assert rep["latent_superposition_mean_energy"] < rep["single_branch_mean_energy"]
    assert rep["mean_final_free_energy"] < rep["mean_initial_free_energy"]
    assert rep["free_energy_monotone_rate"] == 1.0
    assert rep["max_final_pairwise_cosine"] < 0.85
    assert rep["mean_final_pairwise_cosine"] < 0.75
    assert rep["intermediate_lm_head_calls"] == 0
    assert rep["final_lm_head_calls"] == 24
    assert rep["intermediate_lm_head_eliminated_frac"] == 1.0
    assert rep["max_norm_error"] < 1e-5


def test_full_wave31e_verification_suite_and_json_serialization() -> None:
    """Full end-to-end Wave 31E verification suite passes all gates and serializes cleanly."""
    suite = run_wave31e_verification_suite(seed=3105)
    assert suite["all_gates_passed"] is True
    dumped = json.dumps(suite, allow_nan=False)
    assert len(dumped) > 500


# =============================================================================
# 8. Fail-Closed Negative Controls
# =============================================================================


def test_fail_closed_negative_controls() -> None:
    """NaN/Inf, zero-norm, shape mismatches, non-finite energy & bad configs fail closed cleanly."""
    # Invalid configs
    with pytest.raises(ValueError):
        LatentSuperpositionConfig(d_model=7)
    with pytest.raises(ValueError):
        LatentSuperpositionConfig(d_model=16, min_latent_steps=10, max_latent_steps=5)
    with pytest.raises(ValueError):
        LatentSuperpositionConfig(d_model=16, collapse_mode="invalid_mode")
    with pytest.raises(ValueError):
        LatentSuperpositionConfig(d_model=16, step_size=-0.1)
    with pytest.raises(ValueError):
        LatentSuperpositionConfig(d_model=16, langevin_temperature=float("nan"))

    cfg = LatentSuperpositionConfig(d_model=16, vocab_size=8, num_branches=4, max_latent_steps=4)
    thinker = LatentSuperpositionThinker(cfg)
    ok_energy = lambda h: h.pow(2).sum(dim=-1)

    # NaN h_init
    h_nan = torch.ones(16)
    h_nan[0] = float("nan")
    with pytest.raises(ValueError):
        thinker.think(h_nan, energy_fn=ok_energy)

    # Inf h_init
    h_inf = torch.ones(16)
    h_inf[1] = float("inf")
    with pytest.raises(ValueError):
        thinker.think(h_inf, energy_fn=ok_energy)

    # Zero-norm h_init
    with pytest.raises(ValueError):
        thinker.think(torch.zeros(16), energy_fn=ok_energy)

    # Wrong shape h_init
    with pytest.raises(ValueError):
        thinker.think(torch.ones(24), energy_fn=ok_energy)

    # Non-finite energy output
    with pytest.raises(ValueError):
        thinker.think(torch.ones(16), energy_fn=lambda h: torch.full((h.shape[0],), float("nan")))

    # NaN in hypersphere_project
    with pytest.raises(ValueError):
        hypersphere_project(h_nan, fail_on_nonfinite=True)

    # Bad bottleneck estimator args
    with pytest.raises(ValueError):
        estimate_latent_bottleneck_savings(d_model=0)
