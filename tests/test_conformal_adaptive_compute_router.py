"""Wave 29C tests: Conformal Risk-Controlled Dynamic Top-K MoE & Bellman Optimal-Stopping Early Exit.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero top-level heavy ML imports (`torch`, `numpy`, `scipy`, `triton`, `transformers`),
     strict LF (`\\n`, zero `\\r`) line endings, and zero unregistered environment tokens.
  2. Exact weight renormalization (`sum(w) == 1.0`), exact L1 perturbation identity
     (`||w_tilde^(k) - w^(k_max)||_1 == 2 * (1 - M_rel(k))`), monotone risk scores,
     cumulative mass floor implication, and online token-difficulty learning.
  3. Finite-sample distribution-free Split Conformal coverage across diverse synthetic
     easy+hard mixtures and `alpha in {0.005, 0.01, 0.05}` (both multi-split marginal
     verification and held-out OOS tests, plus PAC tightening & tie/non-monotone stress tests).
  4. `40%-65%` reduction in active expert evaluations on mixed easy/hard streams while
     preserving `>= 99.5%` OOS top-1 token agreement (and `100.0%` with fallback verification).
  5. Exact backward Bellman optimal-stopping DP (`max_bellman_residual < 1e-12`), exact
     monotonicity in Lagrangian `lambda`, and calibrated depth reduction.
  6. Online Adaptive Conformal Inference (ACI) under sudden distribution shift
     (`easy -> deceptive_hard -> easy`): proves ACI detects shift within a few steps,
     automatically widens BOTH `k_t` and exit depth `l_t`, beats static non-ACI routing,
     strictly respects the adversarial telescoping upper bound, and recovers on easy streams.
  7. Multiplicative Compounding Estimator for Wave 29C + Wave 29A (FLOPs & HBM bandwidth cuts).
  8. Lazy PyTorch `ConformalDynamicMoELayer` CPU execution parity and fail-closed negative controls.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys

import pytest

from qwen_learning.conformal_adaptive_compute_router import (
    DEFAULT_CANDIDATE_KS,
    DGX_SPARK_GB10_ROOFLINE,
    QWEN4_35B_A3B_SPEC,
    RTX_5090_ROOFLINE,
    VERSION,
    BellmanEarlyExitConfig,
    BellmanEarlyExitController,
    ConformalAdaptiveComputeEngine,
    ConformalDynamicTopKRouter,
    DynamicTopKConfig,
    EarlyExitTrajectory,
    LayerObservation,
    MultiplicativeCompoundingEstimator,
    OnlineACIController,
    OnlineTokenDifficultyPredictor,
    SpeculativeFallbackVerifier,
    SyntheticAdaptiveComputeSimulator,
    TopKCalibrationSample,
    compute_hidden_velocity,
    compute_probe_entropy,
    extract_router_information_profile,
    get_torch_conformal_moe_layer_class,
    renormalize_topk_weights,
    run_wave29c_verification_benchmark,
    weight_l1_perturbation_bound,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "qwen_learning/conformal_adaptive_compute_router.py"
TEST_REL = "tests/test_conformal_adaptive_compute_router.py"


# =============================================================================
# 1. Hygiene: Zero Eager Heavy Imports, Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_torch_import_and_zero_eager_heavy_imports() -> None:
    """Module AST and fresh subprocess import must never eagerly load torch or ML stacks."""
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
        "spec = importlib.util.spec_from_file_location('w29c_isolated', pathlib.Path("
        + repr(str(REPO_ROOT / MODULE_REL))
        + ")); "
        "iso = importlib.util.module_from_spec(spec); sys.modules['w29c_isolated'] = iso; spec.loader.exec_module(iso); "
        "heavy_iso = [m for m in ('torch', 'numpy', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy_iso == [], f'Module itself eagerly imported heavy libs: {heavy_iso}'; "
        "import qwen_learning.conformal_adaptive_compute_router as mod; "
        "prof = mod.extract_router_information_profile([5.0, 4.0, 1.0, 0.5, 0.2, 0.1, 0.0, -0.2, -1.0]); "
        "rep = mod.MultiplicativeCompoundingEstimator().estimate(mean_active_k=3.6, mean_exit_layer=20.0); "
        "aci = mod.OnlineACIController(0.01); aci.update(0.0); "
        "assert prof.k_max == 8 and rep.wave29c_hbm_cut_frac > 0.35; "
        "json.dumps(aci.summary(), allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('wave29c-conformal-adaptive-compute-router')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both Wave 29C files must use strict LF (zero CR) and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    env_prefix = "HELIX" + "_"
    pat = re.compile(env_prefix + r"[A-Z0-9_]+")

    for rel in (MODULE_REL, TEST_REL):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        text = raw.decode("utf-8")
        unregistered = sorted({tok for tok in pat.findall(text) if tok not in registered})
        assert unregistered == [], f"Unregistered tokens found in {rel}: {unregistered}"


# =============================================================================
# 2. Exact Weight Renormalization, L1 Perturbation Bound & Difficulty Learning
# =============================================================================


def test_exact_weight_renormalization_and_l1_perturbation_identity() -> None:
    """Verify exact weight sum == 1.0, exact L1 identity, and monotone risk scores."""
    rng = random.Random(29031)
    router = ConformalDynamicTopKRouter(DynamicTopKConfig(candidate_ks=(2, 4, 6, 8), alpha=0.01))

    test_cases = [
        [rng.gauss(0.0, 2.5) for _ in range(64)],
        [10.0, 9.5, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0] + [-10.0] * 56,
        [0.0] * 32,  # Exact uniform tie edge case
        [rng.uniform(-1.0, 1.0) for _ in range(256)],
    ]

    for logits in test_cases:
        prof = extract_router_information_profile(logits, DEFAULT_CANDIDATE_KS)
        assert 0.0 <= prof.entropy_full <= 1.0 + 1e-12
        assert 0.0 <= prof.entropy_top <= 1.0 + 1e-12
        assert 0.0 <= prof.top_margin <= 1.0
        assert 1.0 - 1e-9 <= prof.effective_experts <= 8.0 + 1e-9

        w_full = renormalize_topk_weights(prof.sorted_probs, 8)
        assert abs(sum(w_full) - 1.0) < 1e-12

        risks, d_hat, _ = router.compute_rung_risks(prof)
        assert 0.0 < d_hat < 1.0
        assert risks[8] == 0.0

        prev_mass = -1.0
        prev_risk = math.inf
        for k in DEFAULT_CANDIDATE_KS:
            w_k = renormalize_topk_weights(prof.sorted_probs, k)
            assert len(w_k) == k
            assert all(w >= 0.0 for w in w_k)
            assert abs(sum(w_k) - 1.0) < 1e-12

            # Direct L1 distance ||w_tilde^(k) - w^(8)||_1
            padded = list(w_k) + [0.0] * (8 - k)
            direct_l1 = sum(abs(a - b) for a, b in zip(padded, w_full))
            closed_l1 = weight_l1_perturbation_bound(prof.sorted_probs, k, 8)
            assert abs(direct_l1 - closed_l1) < 1e-12
            assert abs(closed_l1 - 2.0 * (1.0 - prof.cum_mass_rel[k])) < 1e-12

            # Monotonicity of cumulative mass & truncation risk
            assert prof.cum_mass_rel[k] >= prev_mass - 1e-12
            assert risks[k] <= prev_risk + 1e-12
            # Because psi(x) >= 1, R(x, k) >= 1 - M_rel(k) => R(x, k) < tau implies M_rel(k) > 1 - tau
            assert risks[k] >= (1.0 - prof.cum_mass_rel[k]) - 1e-12

            prev_mass = prof.cum_mass_rel[k]
            prev_risk = risks[k]


def test_online_token_difficulty_predictor_learns_and_serializes() -> None:
    """Verify OnlineTokenDifficultyPredictor lowers BCE loss and separates easy vs hard tokens."""
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=20, vocab_size=20, seed=29032)
    train_recs = sim.generate_mixture(500, easy_weight=0.5, medium_weight=0.2, hard_weight=0.3, seed=101)
    test_easy = sim.generate_mixture(100, easy_weight=1.0, medium_weight=0.0, hard_weight=0.0, seed=102)
    test_hard = sim.generate_mixture(100, easy_weight=0.0, medium_weight=0.0, hard_weight=1.0, seed=103)

    router = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.01))
    fit_stats = router.fit_difficulty_predictor(sim.to_topk_samples(train_recs), epochs=8, seed=101)
    assert fit_stats["final_bce_loss"] < fit_stats["initial_bce_loss"]
    assert router.difficulty_predictor.num_updates == 500 * 8

    easy_scores = [
        router.compute_rung_risks(extract_router_information_profile(r.router_logits))[1]
        for r in test_easy
    ]
    hard_scores = [
        router.compute_rung_risks(extract_router_information_profile(r.router_logits))[1]
        for r in test_hard
    ]
    assert sum(hard_scores) / len(hard_scores) > sum(easy_scores) / len(easy_scores) + 0.30

    # Round-trip serialization parity
    cloned = OnlineTokenDifficultyPredictor.from_state_dict(router.difficulty_predictor.state_dict())
    sample_prof = extract_router_information_profile(test_hard[0].router_logits)
    feats = OnlineTokenDifficultyPredictor.extract_features(sample_prof, DEFAULT_CANDIDATE_KS)
    assert cloned.predict(feats) == pytest.approx(router.difficulty_predictor.predict(feats), abs=1e-12)


# =============================================================================
# 3. Finite-Sample Conformal Coverage Guarantee Across Alphas & Mixtures
# =============================================================================


def test_finite_sample_conformal_coverage_across_alphas_and_mixtures() -> None:
    """Prove finite-sample distribution-free Split Conformal coverage across alpha in
    {0.005, 0.01, 0.05} and across diverse easy+hard token mixtures via FOUR checks:
      (a) Exact Leave-One-Out finite-sample exchangeability identity (strictly <= alpha, zero noise),
      (b) Zero-violation exact score-implication check (`err == 1 => s(x) < tau_cal`),
      (c) Truly independent fresh-draw OOS Monte Carlo splits (25 splits x 400 cal / 400 test), and
      (d) Single held-out split with training-conditional PAC calibration (`pac_delta=0.05`).
    """
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=2, vocab_size=24, seed=29033)
    mixtures = [
        ("easy_heavy_70_15_15", (0.70, 0.15, 0.15)),
        ("balanced_55_25_20", (0.55, 0.25, 0.20)),
        ("hard_heavy_30_25_45", (0.30, 0.25, 0.45)),
    ]

    for mix_idx, (mix_name, (w_e, w_m, w_h)) in enumerate(mixtures):
        train_recs = sim.generate_mixture(
            300, easy_weight=w_e, medium_weight=w_m, hard_weight=w_h, seed=3000 + mix_idx * 10
        )
        base_router = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.01, enable_aci=False))
        base_router.fit_difficulty_predictor(sim.to_topk_samples(train_recs), epochs=6, seed=3000 + mix_idx)
        pred_state = base_router.difficulty_predictor.state_dict()

        # Pre-generate 20,000 fresh i.i.d. tokens once per mixture -> 25 disjoint 400/400 splits!
        n_trials = 25
        n_cal = 400
        n_test = 400
        pool_recs = sim.generate_mixture(
            n_trials * (n_cal + n_test),
            easy_weight=w_e,
            medium_weight=w_m,
            hard_weight=w_h,
            seed=40000 + mix_idx * 100,
        )
        eval_router = ConformalDynamicTopKRouter(
            DynamicTopKConfig(alpha=0.01, enable_aci=False),
            difficulty_predictor=OnlineTokenDifficultyPredictor.from_state_dict(pred_state),
        )
        pool_risks: list[dict[int, float]] = []
        pool_scores: list[float] = []
        for rec in pool_recs:
            prof = extract_router_information_profile(rec.router_logits, DEFAULT_CANDIDATE_KS)
            r_map, _, _ = eval_router.compute_rung_risks(prof)
            pool_risks.append(r_map)
            err_rs = [r_map[k] for k in (2, 4, 6) if rec.errors_by_k[k]]
            pool_scores.append(min(err_rs) if err_rs else math.inf)

        # (a) Exact finite-sample leave-one-out proof on first N = 1000 exchangeable points
        n_loo = 1000
        loo_scores = pool_scores[:n_loo]
        sorted_loo = sorted(loo_scores)

        for alpha in (0.005, 0.01, 0.05):
            m_loo = int(math.floor(alpha * float(n_loo)))
            loo_errs = 0
            for i in range(n_loo):
                if m_loo <= 0:
                    tau_i = 0.0
                else:
                    raw_q = sorted_loo[m_loo] if loo_scores[i] <= sorted_loo[m_loo - 1] else sorted_loo[m_loo - 1]
                    tau_i = (
                        min(raw_q, eval_router.config.max_risk_cap)
                        if math.isfinite(raw_q)
                        else eval_router.config.max_risk_cap
                    )
                chosen_k = 8
                for k in (2, 4, 6):
                    if pool_risks[i][k] < tau_i:
                        chosen_k = k
                        break
                if pool_recs[i].errors_by_k[chosen_k]:
                    loo_errs += 1
            loo_err_rate = float(loo_errs) / float(n_loo)
            assert loo_err_rate <= float(m_loo) / float(n_loo) + 1e-12
            assert loo_err_rate <= alpha + 1e-12

            # (b) & (c) 25 truly disjoint independent (n_cal=400, n_test=400) OOS splits + 0-violation check
            trial_errs: list[float] = []
            violations = 0
            m_cal = int(math.floor(alpha * float(n_cal + 1)))
            for trial in range(n_trials):
                base_off = trial * (n_cal + n_test)
                cal_slice = range(base_off, base_off + n_cal)
                tst_slice = range(base_off + n_cal, base_off + n_cal + n_test)
                if trial == 0:
                    # Verify full ConformalDynamicTopKRouter.calibrate() API matches exact quantile math
                    r_check = ConformalDynamicTopKRouter(
                        DynamicTopKConfig(alpha=alpha, enable_aci=False),
                        difficulty_predictor=OnlineTokenDifficultyPredictor.from_state_dict(pred_state),
                    )
                    cert = r_check.calibrate(
                        sim.to_topk_samples([pool_recs[i] for i in cal_slice]), alpha=alpha
                    )
                    assert cert.guaranteed_error_upper_bound <= alpha + 1e-12
                    assert cert.split_conformal_classic_bound == pytest.approx(
                        alpha + 1.0 / float(n_cal + 1), abs=1e-12
                    )
                    tau_t = cert.tau_calibrated
                else:
                    sc = sorted(pool_scores[i] for i in cal_slice)
                    if m_cal <= 0:
                        tau_t = 0.0
                    else:
                        raw_q = sc[m_cal - 1]
                        tau_t = (
                            min(raw_q, eval_router.config.max_risk_cap)
                            if math.isfinite(raw_q)
                            else eval_router.config.max_risk_cap
                        )

                e_cnt = 0
                for i in tst_slice:
                    k_sel = 8
                    for k in (2, 4, 6):
                        if pool_risks[i][k] < tau_t:
                            k_sel = k
                            break
                    if pool_recs[i].errors_by_k[k_sel]:
                        e_cnt += 1
                        if not (pool_scores[i] < tau_t):
                            violations += 1
                trial_errs.append(float(e_cnt) / float(n_test))

            assert violations == 0, f"Exact conformal implication violated {violations} times!"
            marginal_err = sum(trial_errs) / float(len(trial_errs))
            classic_bound = alpha + 1.0 / float(n_cal + 1)
            # 3-sigma Monte Carlo margin around exact theoretical bound m/(n+1) <= alpha
            mc_se = math.sqrt(2.0 * alpha * (1.0 - alpha) / float(n_trials * n_test))
            assert marginal_err <= classic_bound + 3.0 * mc_se, (
                f"[{mix_name}, alpha={alpha}] 25-trial OOS disagreement {marginal_err:.5f} "
                f"exceeded bound {classic_bound:.5f} + 3*SE ({3.0 * mc_se:.5f})"
            )

        # (d) Single held-out split with training-conditional PAC calibration (pac_delta=0.05)
        cal_pac = sim.generate_mixture(1000, easy_weight=w_e, medium_weight=w_m, hard_weight=w_h, seed=9100 + mix_idx)
        test_pac = sim.generate_mixture(1000, easy_weight=w_e, medium_weight=w_m, hard_weight=w_h, seed=9200 + mix_idx)
        for alpha in (0.005, 0.01, 0.05):
            r_pac = ConformalDynamicTopKRouter(
                DynamicTopKConfig(alpha=alpha, pac_delta=0.05, enable_aci=False),
                difficulty_predictor=OnlineTokenDifficultyPredictor.from_state_dict(pred_state),
            )
            r_pac.calibrate(sim.to_topk_samples(cal_pac), alpha=alpha)
            pac_err = sum(
                1 for rec in test_pac if rec.errors_by_k[r_pac.route(rec.router_logits).selected_k]
            ) / float(len(test_pac))
            assert pac_err <= alpha + 1.0 / float(len(cal_pac) + 1), (
                f"[{mix_name}, PAC alpha={alpha}] Single-split OOS disagreement {pac_err:.5f} > {alpha}"
            )


def test_conformal_edge_cases_ties_non_monotone_and_pac_tightening() -> None:
    """Verify exact safety under tied scores, non-monotone errors, tiny n (m=0), and PAC delta."""
    # 1. Tiny n where floor(alpha * (n + 1)) == 0 must fail closed to k_max with 0 error
    tiny_samples = [
        TopKCalibrationSample(
            router_logits=[5.0, 4.0, 1.0, 0.5, 0.2, 0.1, 0.0, -0.1, -2.0],
            errors_by_k={2: True, 4: False, 6: False, 8: False},
        )
        for _ in range(10)
    ]
    router_tiny = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.05, enable_aci=False))
    cert_tiny = router_tiny.calibrate(tiny_samples, alpha=0.05)
    assert cert_tiny.order_statistic_index == 0
    assert cert_tiny.tau_calibrated == 0.0
    assert router_tiny.route(tiny_samples[0].router_logits).selected_k == 8

    # 2. Non-monotone error pattern (e(4)=False, e(6)=True) with identical tied logits
    tied_logits = [3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -2.0]
    tied_samples = [
        TopKCalibrationSample(
            router_logits=tied_logits,
            errors_by_k={2: False, 4: False, 6: True, 8: False},
        )
        for _ in range(100)
    ]
    router_tied = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.05, enable_aci=False))
    router_tied.calibrate(tied_samples, alpha=0.05)
    # Strict R(x, k) < tau_cal guarantees 0 error even when all scores tie at R(x, 6)!
    dec_tied = router_tied.route(tied_logits)
    assert dec_tied.selected_k == 8

    # 3. PAC training-conditional tightening produces strictly smaller order index & tau
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=10, vocab_size=20, seed=29034)
    cal_samples = sim.to_topk_samples(sim.generate_mixture(800, seed=29034))
    r_std = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.02, enable_aci=False))
    r_pac = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.02, pac_delta=0.05, enable_aci=False))
    c_std = r_std.calibrate(cal_samples)
    c_pac = r_pac.calibrate(cal_samples)
    assert c_pac.order_statistic_index < c_std.order_statistic_index
    assert c_pac.tau_calibrated <= c_std.tau_calibrated


# =============================================================================
# 4. 40%-65% Active Expert Reduction with >= 99.5% OOS & 100.0% Fallback Agreement
# =============================================================================


def test_expert_reduction_40_to_65_pct_with_995_oos_and_100_fallback() -> None:
    """Prove 40%-65% reduction in active expert evaluations on mixed easy/hard stream with
    >= 99.5% OOS top-1 agreement standalone AND 100.0% exact agreement with fallback verification.
    """
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=16, vocab_size=24, seed=29035)
    train_recs = sim.generate_mixture(400, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=601)
    cal_recs = sim.generate_mixture(1500, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=602)
    test_recs = sim.generate_mixture(1500, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=603)

    router = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.005, enable_aci=False))
    router.fit_difficulty_predictor(sim.to_topk_samples(train_recs), epochs=6, seed=601)
    cert = router.calibrate(sim.to_topk_samples(cal_recs), alpha=0.005)
    assert cert.guaranteed_error_upper_bound <= 0.005

    disagreements = 0
    total_k = 0
    easy_ks: list[int] = []
    hard_ks: list[int] = []
    for rec in test_recs:
        dec = router.route(rec.router_logits)
        total_k += dec.selected_k
        if rec.regime == "easy":
            easy_ks.append(dec.selected_k)
        elif rec.regime == "hard":
            hard_ks.append(dec.selected_k)
        if rec.errors_by_k[dec.selected_k]:
            disagreements += 1

    oos_err = float(disagreements) / float(len(test_recs))
    oos_agree = 1.0 - oos_err
    mean_k = float(total_k) / float(len(test_recs))
    expert_reduction = 1.0 - mean_k / float(router.k_max)

    assert oos_agree >= 0.995, f"Expected >= 99.5% OOS top-1 agreement, got {oos_agree:.4%}"
    assert 0.40 <= expert_reduction <= 0.65, (
        f"Expected 40%-65% active expert reduction, got {expert_reduction:.2%}"
    )
    # Easy tokens must use far fewer experts than hard tokens
    assert sum(easy_ks) / len(easy_ks) < 2.5
    assert sum(hard_ks) / len(hard_ks) > 6.0

    # Pair with exact fallback verification -> 100.0% top-1 agreement!
    verifier = SpeculativeFallbackVerifier(router, speculative_gamma=5)
    fb = verifier.verify_stream(
        [rec.router_logits for rec in test_recs],
        lambda idx, dec: test_recs[idx].predicted_tokens_by_k[dec.selected_k],
        [rec.predicted_tokens_by_k[router.k_max] for rec in test_recs],
        update_aci=False,
    )
    assert fb.adaptive_draft_agreement_rate >= 0.995
    assert fb.verified_output_agreement_rate == 1.0
    assert fb.verified_output_agreements == len(test_recs)
    assert 0.40 <= fb.net_expert_reduction_with_fallback_frac <= 0.65


# =============================================================================
# 5. Bellman Optimal-Stopping Dynamic Depth / Early Exit Controller
# =============================================================================


def test_bellman_exact_backward_recursion_optimality_and_lambda_monotonicity() -> None:
    """Verify exact Bellman optimality equation (residual < 1e-12), lambda monotonicity,
    velocity/entropy primitives, and conformal early-exit depth savings.
    """
    # Verify velocity and probe entropy helpers
    assert compute_hidden_velocity([1.0, 2.0, -3.0], [1.0, 2.0, -3.0]) == 0.0
    assert compute_hidden_velocity([0.0, 0.0], [3.0, 4.0], eps=0.0) == pytest.approx(1.0, abs=1e-12)
    assert compute_probe_entropy([20.0, -20.0, -20.0, -20.0]) < 1e-6
    assert compute_probe_entropy([0.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-9)

    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=40, vocab_size=24, seed=29036)
    train_recs = sim.generate_mixture(500, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=701)
    cal_recs = sim.generate_mixture(1000, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=702)
    test_recs = sim.generate_mixture(1000, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=703)

    ctrl = BellmanEarlyExitController(
        BellmanEarlyExitConfig(
            num_layers=40,
            min_exit_layer=8,
            lagrangian_lambda=25.0,
            alpha=0.01,
            enable_aci=False,
        )
    )
    sol = ctrl.fit_mdp(sim.to_exit_trajectories(train_recs))

    # 1. Exact Bellman optimality equation across all layers & states
    assert sol.max_bellman_residual < 1e-12
    assert all(v == 0.0 for v in sol.value_table[39])  # Terminal V_L*(s) == 0
    assert all(sol.exit_policy[39])  # Must exit at terminal layer L
    for idx in range(7):  # Layers 1..7 strictly below min_exit_layer=8
        assert not any(sol.exit_policy[idx])
    for idx in range(7, 39):
        for s in range(ctrl.n_states):
            qe = sol.q_exit_table[idx][s]
            qc = sol.q_continue_table[idx][s]
            assert abs(sol.value_table[idx][s] - min(qe, qc)) < 1e-12
            assert sol.exit_policy[idx][s] == (qe <= qc)
            assert sol.optimal_risk_thresholds[idx][s] == pytest.approx(
                min(1.0, max(0.0, qc / sol.lagrangian_lambda)), abs=1e-12
            )

    # 2. Exact monotonicity in Lagrangian lambda: larger lambda => higher V*(s), fewer early exits!
    lambdas = (5.0, 15.0, 40.0, 120.0)
    sols = [ctrl.solve_bellman(lagrangian_lambda=lam) for lam in lambdas]
    exit_counts = [
        sum(1 for idx in range(7, 39) for flag in s_obj.exit_policy[idx] if flag)
        for s_obj in sols
    ]
    for i in range(len(lambdas) - 1):
        # Value function V*(s; lambda) is non-decreasing in lambda for every (l, s)
        for idx in range(40):
            for s in range(ctrl.n_states):
                assert sols[i].value_table[idx][s] <= sols[i + 1].value_table[idx][s] + 1e-12
        # Exit region shrinks monotonically as risk penalty lambda rises
        assert exit_counts[i] >= exit_counts[i + 1]
    assert exit_counts[0] > exit_counts[-1]

    # 3. Calibrated conformal Bellman early-exit saves substantial depth while respecting alpha=0.01
    cert = ctrl.calibrate(sim.to_exit_trajectories(cal_recs), alpha=0.01)
    assert cert.guaranteed_error_upper_bound <= 0.01

    exit_layers: list[int] = []
    easy_layers: list[int] = []
    hard_layers: list[int] = []
    disagreements = 0
    for rec in test_recs:
        dec = ctrl.evaluate_trajectory(rec.layer_observations)
        assert 8 <= dec.exit_layer <= 40
        exit_layers.append(dec.exit_layer)
        if rec.regime == "easy":
            easy_layers.append(dec.exit_layer)
        elif rec.regime == "hard":
            hard_layers.append(dec.exit_layer)
        if rec.errors_by_layer[dec.exit_layer]:
            disagreements += 1

    oos_err = float(disagreements) / float(len(test_recs))
    depth_savings = 1.0 - (sum(exit_layers) / float(len(exit_layers))) / 40.0
    assert oos_err <= 0.01 + 1.0 / (len(cal_recs) + 1) + 0.005
    assert depth_savings >= 0.35, f"Expected >= 35% depth savings, got {depth_savings:.2%}"
    assert sum(easy_layers) / len(easy_layers) < 18.0
    assert sum(hard_layers) / len(hard_layers) > 30.0


# =============================================================================
# 6. Online ACI Under Sudden Distribution Shift (Easy -> Hard -> Easy)
# =============================================================================


def test_online_aci_tracks_sudden_distribution_shift_and_widens_k_and_depth() -> None:
    """Prove Online ACI catches sudden easy -> deceptive_hard shift within a few steps,
    widens BOTH k_t and exit depth l_t, outperforms static non-ACI routing, satisfies the
    exact finite-horizon telescoping bound, and recovers compute savings when stream eases.
    """
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=40, vocab_size=24, seed=29037)
    train_recs = sim.generate_mixture(400, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=801)
    cal_recs = sim.generate_mixture(1000, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=802)

    alpha = 0.02
    gamma = 0.04

    # Online ACI router + exit controller
    aci_router = ConformalDynamicTopKRouter(
        DynamicTopKConfig(alpha=alpha, aci_gamma=gamma, enable_aci=True)
    )
    aci_router.fit_difficulty_predictor(sim.to_topk_samples(train_recs), epochs=6, seed=801)
    aci_router.calibrate(sim.to_topk_samples(cal_recs), alpha=alpha)

    aci_exit = BellmanEarlyExitController(
        BellmanEarlyExitConfig(
            num_layers=40, min_exit_layer=8, lagrangian_lambda=20.0, alpha=alpha, aci_gamma=gamma, enable_aci=True
        )
    )
    aci_exit.fit_mdp(sim.to_exit_trajectories(train_recs))
    aci_exit.calibrate(sim.to_exit_trajectories(cal_recs), alpha=alpha)

    # Static (non-ACI) controls calibrated on the exact same data!
    static_router = ConformalDynamicTopKRouter(
        DynamicTopKConfig(alpha=alpha, enable_aci=False),
        difficulty_predictor=OnlineTokenDifficultyPredictor.from_state_dict(
            aci_router.difficulty_predictor.state_dict()
        ),
    )
    static_router.calibrate(sim.to_topk_samples(cal_recs), alpha=alpha)

    static_exit = BellmanEarlyExitController(
        BellmanEarlyExitConfig(
            num_layers=40, min_exit_layer=8, lagrangian_lambda=20.0, alpha=alpha, enable_aci=False
        )
    )
    static_exit.fit_mdp(sim.to_exit_trajectories(train_recs))
    static_exit.calibrate(sim.to_exit_trajectories(cal_recs), alpha=alpha)

    # 3-phase non-stationary stream:
    # Phase 1: 120 easy tokens
    # Phase 2: 200 sudden shift to deceptive_hard + hard tokens (concept shift!)
    # Phase 3: 240 recovery back to easy tokens
    phase1 = sim.generate_mixture(120, easy_weight=0.92, medium_weight=0.08, hard_weight=0.0, seed=810)
    phase2 = sim.generate_mixture(
        200, easy_weight=0.0, medium_weight=0.05, hard_weight=0.20, deceptive_hard_weight=0.75, seed=811
    )
    phase3 = sim.generate_mixture(240, easy_weight=0.95, medium_weight=0.05, hard_weight=0.0, seed=812)

    def _run_phase(recs: list) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {
            "aci_k": [],
            "aci_l": [],
            "aci_k_err": [],
            "aci_l_err": [],
            "static_k": [],
            "static_l": [],
            "static_k_err": [],
            "static_l_err": [],
            "alpha_k": [],
            "alpha_l": [],
        }
        for rec in recs:
            dk = aci_router.route(rec.router_logits)
            dl = aci_exit.evaluate_trajectory(rec.layer_observations)
            ek = rec.errors_by_k[dk.selected_k]
            el = rec.errors_by_layer[dl.exit_layer]
            out["aci_k"].append(float(dk.selected_k))
            out["aci_l"].append(float(dl.exit_layer))
            out["aci_k_err"].append(1.0 if ek else 0.0)
            out["aci_l_err"].append(1.0 if el else 0.0)
            out["alpha_k"].append(aci_router.observe_feedback(dk, ek))
            out["alpha_l"].append(aci_exit.observe_feedback(dl, el))

            sk = static_router.route(rec.router_logits)
            sl = static_exit.evaluate_trajectory(rec.layer_observations)
            out["static_k"].append(float(sk.selected_k))
            out["static_l"].append(float(sl.exit_layer))
            out["static_k_err"].append(1.0 if rec.errors_by_k[sk.selected_k] else 0.0)
            out["static_l_err"].append(1.0 if rec.errors_by_layer[sl.exit_layer] else 0.0)
        return out

    p1 = _run_phase(phase1)
    p2 = _run_phase(phase2)
    p3 = _run_phase(phase3)

    # 1. Pre-shift (easy): lean k and shallow depth
    p1_mean_k = sum(p1["aci_k"]) / len(p1["aci_k"])
    p1_mean_l = sum(p1["aci_l"]) / len(p1["aci_l"])
    assert p1_mean_k < 3.5
    assert p1_mean_l < 18.0

    # 2. Rapid adaptation within the first 10 steps after shift!
    p2_first10_k = sum(p2["aci_k"][:10]) / 10.0
    p2_first10_l = sum(p2["aci_l"][:10]) / 10.0
    assert p2_first10_k > p1_mean_k + 2.0, f"ACI failed to widen k within 10 steps: {p1_mean_k:.2f} -> {p2_first10_k:.2f}"
    assert p2_first10_l > p1_mean_l + 10.0, f"ACI failed to deepen exit within 10 steps: {p1_mean_l:.2f} -> {p2_first10_l:.2f}"

    # 3. Steady-state post-shift (steps 15..200): wide k & full depth, dramatically beating static!
    p2_steady_aci_k = sum(p2["aci_k"][15:]) / len(p2["aci_k"][15:])
    p2_steady_aci_l = sum(p2["aci_l"][15:]) / len(p2["aci_l"][15:])
    p2_steady_aci_k_err = sum(p2["aci_k_err"][15:]) / len(p2["aci_k_err"][15:])
    p2_steady_aci_l_err = sum(p2["aci_l_err"][15:]) / len(p2["aci_l_err"][15:])
    p2_static_k_err = sum(p2["static_k_err"]) / len(p2["static_k_err"])
    p2_static_l_err = sum(p2["static_l_err"]) / len(p2["static_l_err"])

    assert p2_steady_aci_k > 6.5
    assert p2_steady_aci_l > 36.0
    # Static breaks down on deceptive_hard whereas ACI restores tight risk control!
    assert p2_static_k_err > 0.15
    assert p2_static_l_err > 0.15
    assert p2_steady_aci_k_err <= alpha + 0.015
    assert p2_steady_aci_l_err <= alpha + 0.015
    assert p2_steady_aci_k_err < p2_static_k_err * 0.20
    assert p2_steady_aci_l_err < p2_static_l_err * 0.20

    # 4. Exact adversarial finite-horizon telescoping upper bound holds strictly!
    assert aci_router.aci.empirical_error_rate() <= aci_router.aci.theoretical_long_run_upper_bound() + 1e-12
    assert aci_exit.aci.empirical_error_rate() <= aci_exit.aci.theoretical_long_run_upper_bound() + 1e-12

    # 5. Phase 3 recovery: when easy regime returns, Online ACI reclaims compute savings!
    p3_late_k = sum(p3["aci_k"][-60:]) / 60.0
    p3_late_l = sum(p3["aci_l"][-60:]) / 60.0
    assert p3_late_k < p2_steady_aci_k - 3.0
    assert p3_late_l < p2_steady_aci_l - 15.0


def test_joint_conformal_adaptive_compute_engine_union_bound_and_shift() -> None:
    """Verify ConformalAdaptiveComputeEngine coordinates width & depth via union bound."""
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=32, vocab_size=24, seed=29038)
    train_recs = sim.generate_mixture(300, seed=901)
    cal_recs = sim.generate_mixture(800, seed=902)
    test_recs = sim.generate_mixture(400, seed=903)

    topk_r = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.01, aci_gamma=0.03, enable_aci=True))
    topk_r.fit_difficulty_predictor(sim.to_topk_samples(train_recs), epochs=5, seed=901)
    topk_r.calibrate(sim.to_topk_samples(cal_recs), alpha=0.01)

    exit_c = BellmanEarlyExitController(
        BellmanEarlyExitConfig(num_layers=32, min_exit_layer=6, lagrangian_lambda=20.0, alpha=0.01, aci_gamma=0.03)
    )
    exit_c.fit_mdp(sim.to_exit_trajectories(train_recs))
    exit_c.calibrate(sim.to_exit_trajectories(cal_recs), alpha=0.01)

    engine = ConformalAdaptiveComputeEngine(topk_r, exit_c, alpha_total=0.02, moe_risk_share=0.5)
    assert engine.alpha_moe == pytest.approx(0.01)
    assert engine.alpha_exit == pytest.approx(0.01)

    joint_savings: list[float] = []
    joint_errs = 0
    for rec in test_recs:
        step_dec = engine.step(rec.router_logits, rec.layer_observations)
        joint_savings.append(step_dec.combined_moe_compute_savings_frac)
        e_moe = rec.errors_by_k[step_dec.topk_decision.selected_k]
        e_exit = rec.errors_by_layer[step_dec.exit_decision.exit_layer]
        if e_moe or e_exit:
            joint_errs += 1
        engine.observe_joint_feedback(step_dec, moe_disagreed=e_moe, exit_disagreed=e_exit)

    mean_joint_savings = sum(joint_savings) / len(joint_savings)
    joint_err_rate = float(joint_errs) / float(len(test_recs))
    assert mean_joint_savings > 0.60  # Width x Depth compounds multiplicatively!
    assert joint_err_rate <= 0.035


# =============================================================================
# 7. Multiplicative Compounding Estimator (Wave 29C + Wave 29A)
# =============================================================================


def test_multiplicative_compounding_estimator_flops_and_hbm_cuts() -> None:
    """Verify exact FLOPs & HBM bandwidth cuts, boundary identity, and monotonicity."""
    est_5090 = MultiplicativeCompoundingEstimator(QWEN4_35B_A3B_SPEC, RTX_5090_ROOFLINE)
    est_spark = MultiplicativeCompoundingEstimator(QWEN4_35B_A3B_SPEC, DGX_SPARK_GB10_ROOFLINE)

    # Identity boundary: k = k_max, L = num_layers, 0 probes => exact 0.0 standalone cut, 1.0x speedup
    rep_id = est_5090.estimate(
        mean_active_k=8.0,
        mean_exit_layer=40.0,
        spec_gamma=5,
        acceptance_rate=0.995,
        probes_checked_per_token=0.0,
    )
    assert rep_id.wave29c_flops_cut_frac == pytest.approx(0.0, abs=1e-12)
    assert rep_id.wave29c_hbm_cut_frac == pytest.approx(0.0, abs=1e-12)
    assert rep_id.wave29c_routed_moe_cut_frac == pytest.approx(0.0, abs=1e-12)
    assert rep_id.wave29c_speedup_x == pytest.approx(1.0, abs=1e-12)

    # Realistic Wave 29C operating point: mean_k=3.7, mean_exit=20.0, gamma=5, acceptance=0.996
    rep_5090 = est_5090.estimate(
        mean_active_k=3.7,
        mean_exit_layer=20.0,
        spec_gamma=5,
        acceptance_rate=0.996,
    )
    rep_spark = est_spark.estimate(
        mean_active_k=3.7,
        mean_exit_layer=20.0,
        spec_gamma=5,
        acceptance_rate=0.996,
    )
    # Routed MoE compounding: 1 - (20*3.7)/(40*8) = 76.875%
    assert rep_5090.wave29c_routed_moe_cut_frac == pytest.approx(1.0 - (20.0 * 3.7) / 320.0, abs=1e-9)
    assert rep_5090.wave29c_flops_cut_frac > 0.45
    assert rep_5090.wave29c_hbm_cut_frac > 0.45
    assert rep_5090.wave29c_speedup_x > 1.85

    # Lossless self-speculative mode yields substantial HBM cut & >1.4x lossless speedup
    assert rep_5090.combined_lossless_hbm_cut_frac > 0.30
    assert rep_5090.combined_lossless_speedup_x > 1.40

    # Combined Wave 29A MTP + Wave 29C Adaptive Verifier strictly dominates BOTH standalone axes!
    assert rep_5090.combined_mtp_adaptive_hbm_cut_frac > rep_5090.wave29a_only_hbm_cut_frac
    assert rep_5090.combined_mtp_adaptive_hbm_cut_frac > rep_5090.wave29c_hbm_cut_frac
    assert rep_5090.combined_mtp_adaptive_flops_cut_frac > 0.40
    assert rep_5090.combined_mtp_adaptive_hbm_cut_frac > 0.75
    assert rep_5090.combined_mtp_adaptive_speedup_x > 4.5
    assert rep_spark.combined_mtp_adaptive_speedup_x == pytest.approx(
        rep_5090.combined_mtp_adaptive_speedup_x, rel=1e-3
    )

    # Monotonicity: fewer active experts and shallower depth strictly improve cuts
    rep_lean = est_5090.estimate(mean_active_k=2.8, mean_exit_layer=16.0, spec_gamma=5, acceptance_rate=0.996)
    assert rep_lean.wave29c_hbm_cut_frac > rep_5090.wave29c_hbm_cut_frac
    assert rep_lean.combined_mtp_adaptive_hbm_cut_frac > rep_5090.combined_mtp_adaptive_hbm_cut_frac


# =============================================================================
# 8. Lazy PyTorch MoE Execution Parity & Fail-Closed Negative Controls
# =============================================================================


def test_lazy_torch_moe_layer_execution_and_exact_kmax_parity() -> None:
    """Verify lazy PyTorch ConformalDynamicMoELayer executes cleanly on CPU with exact k_max parity."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(29039)
    sim = SyntheticAdaptiveComputeSimulator(num_experts=16, num_layers=8, vocab_size=16, seed=29039)
    router = ConformalDynamicTopKRouter(DynamicTopKConfig(alpha=0.01, enable_aci=False))
    router.calibrate(sim.to_topk_samples(sim.generate_mixture(300, seed=950)), alpha=0.01)

    MoECls = get_torch_conformal_moe_layer_class()
    assert issubclass(MoECls, torch.nn.Module)
    layer = MoECls(d_model=16, d_ff=24, num_experts=16, router=router)

    # 1. Exact numerical parity between force_k=8 and manual dense Top-8 MoE
    x = torch.randn(6, 16, dtype=torch.float32)
    y_force8, decs8 = layer(x, force_k=8)
    assert all(d.selected_k == 8 for d in decs8)

    with torch.no_grad():
        logits = layer.gate(x)
        probs = F.softmax(logits, dim=-1)
        top_p, top_idx = torch.topk(probs, k=8, dim=-1)
        top_w = top_p / top_p.sum(dim=-1, keepdim=True)
        y_ref = torch.zeros_like(x)
        for b in range(6):
            for i in range(8):
                e_idx = int(top_idx[b, i].item())
                h = F.silu(F.linear(x[b], layer.w1[e_idx]))
                y_ref[b] += top_w[b, i] * F.linear(h, layer.w2[e_idx])
    assert float((y_force8 - y_ref).abs().max().item()) < 1e-6

    # 2. route_torch_batch executes cleanly and returns exact sum-to-1 padded weights
    sharp_logits = torch.tensor([[6.0, 4.5] + [-4.0] * 14, [0.1] * 16], dtype=torch.float32)
    idx_t, w_t, decs = router.route_torch_batch(sharp_logits)
    assert tuple(idx_t.shape) == (2, 8)
    assert tuple(w_t.shape) == (2, 8)
    assert float((w_t.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert decs[0].selected_k < decs[1].selected_k
    assert decs[1].selected_k == 8

    # 3. Adaptive forward pass executes cleanly with finite outputs
    y_adapt, decs_adapt = layer(x)
    assert tuple(y_adapt.shape) == (6, 16)
    assert torch.isfinite(y_adapt).all()
    assert all(d.selected_k in DEFAULT_CANDIDATE_KS for d in decs_adapt)


def test_fail_closed_negative_controls() -> None:
    """Verify invalid configs, NaN/Inf inputs, and uncalibrated calls fail closed."""
    with pytest.raises(ValueError):
        DynamicTopKConfig(alpha=0.0)
    with pytest.raises(ValueError):
        DynamicTopKConfig(alpha=1.0)
    with pytest.raises(ValueError):
        DynamicTopKConfig(candidate_ks=(8, 4, 2))
    with pytest.raises(ValueError):
        BellmanEarlyExitConfig(lagrangian_lambda=0.0)
    with pytest.raises(ValueError):
        BellmanEarlyExitConfig(num_layers=10, min_exit_layer=12)
    with pytest.raises(ValueError):
        OnlineACIController(0.05, gamma=0.9)

    with pytest.raises(ValueError):
        extract_router_information_profile([1.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        extract_router_information_profile([1.0, float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        compute_hidden_velocity([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        compute_probe_entropy([1.0, float("-inf")])

    uncal_router = ConformalDynamicTopKRouter()
    with pytest.raises(RuntimeError):
        uncal_router.route([1.0] * 16)

    # Full k_max cannot disagree with itself in calibration data
    with pytest.raises(ValueError):
        uncal_router.calibrate(
            [TopKCalibrationSample(router_logits=[1.0] * 16, errors_by_k={2: False, 4: False, 6: False, 8: True})]
        )

    unfit_exit = BellmanEarlyExitController(BellmanEarlyExitConfig(num_layers=8, min_exit_layer=2))
    with pytest.raises(RuntimeError):
        unfit_exit.solve_bellman()
    with pytest.raises(ValueError):
        unfit_exit.fit_mdp(
            [
                EarlyExitTrajectory(
                    observations=tuple(LayerObservation(layer=l, velocity=0.1, probe_entropy=0.2) for l in range(1, 5)),
                    errors_by_layer={1: False, 2: False, 3: False, 4: False},
                )
            ]
        )


# =============================================================================
# 9. End-to-End Falsifiable Verification Benchmark
# =============================================================================


def test_end_to_end_verification_benchmark_passes_all_gates() -> None:
    """Verify full Wave 29C benchmark passes all quantitative gates with finite JSON telemetry."""
    report = run_wave29c_verification_benchmark(n_train=400, n_cal=1200, n_test=1200, seed=2903)
    serialized = json.dumps(report, allow_nan=False)
    assert len(serialized) > 500
    assert report["version"] == VERSION

    # Conformal coverage across alpha in {0.005, 0.01, 0.05}
    for key, alpha in (("0.005", 0.005), ("0.010", 0.01), ("0.050", 0.05)):
        entry = report["alpha_sweep"][key]
        assert entry["oos_disagreement_rate"] <= alpha
        assert entry["oos_disagreement_rate"] <= entry["classic_split_bound"]

    # 40%-65% active expert reduction + >= 99.5% OOS agreement + 100.0% fallback agreement
    e005 = report["alpha_sweep"]["0.005"]
    assert 0.40 <= e005["oos_expert_reduction_frac"] <= 0.65
    assert e005["oos_top1_agreement_rate"] >= 0.995
    assert report["fallback_verification"]["verified_output_agreement_rate"] == 1.0

    # Bellman exact DP + depth reduction
    assert report["bellman_early_exit"]["max_bellman_residual"] < 1e-12
    assert report["bellman_early_exit"]["oos_depth_savings_frac"] >= 0.35

    # Online ACI shift widening
    shift = report["online_aci_shift"]
    assert shift["post_shift_steady_mean_k"] > shift["pre_shift_mean_k"] + 3.0
    assert shift["post_shift_steady_mean_depth"] > shift["pre_shift_mean_depth"] + 15.0

    # Multiplicative compounding
    c5090 = report["compounding_rtx5090"]
    assert c5090["wave29c_routed_moe_cut_frac"] > 0.65
    assert c5090["combined_mtp_adaptive_hbm_cut_frac"] > 0.75
    assert c5090["combined_mtp_adaptive_speedup_x"] > 4.5
