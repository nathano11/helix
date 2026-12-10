"""Comprehensive CPU test suite for `qwen_learning/learned_speed_optimizer.py`."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

from qwen_learning.helix_lang_ir import BUILTIN_PASS_NAMES, CANONICAL_DECODE_BLOCK_HLX
from qwen_learning.learned_speed_optimizer import (
    AdaptiveSpeculativeDepthLearner,
    BLACKWELL_TARGETS,
    CANONICAL_BLACKWELL_SHAPES,
    ColdExpertPrewarmLearner,
    ContextualTileBanditLearner,
    DEFAULT_PARITY_TOL,
    EXTENDED_SPEED_BENCH_HLX,
    HLXPassOrderEvolutionaryLearner,
    KernelShape,
    LearnedBlackwellSpeedOptimizer,
    MIN_PROVEN_SPEEDUP_X,
    POLICY_SCHEMA,
    ParityAndRegressionGuard,
    ParityViolationError,
    PolicyIntegrityError,
    RiemannianSphereLatencyLearner,
    SPECULATIVE_REGIMES,
    STATIC_DEFAULT_TILE_CONFIG,
    TritonTileConfig,
    benchmark_learned_speed_optimizer,
    compute_paired_speedup_statistics,
    estimate_blackwell_tile_latency_ms,
    expected_accepted_tokens,
    generate_synthetic_moe_routing_trace,
    measure_cpu_tiled_gemm_parity,
    poincare_conformal_factor,
    poincare_distance,
    poincare_project,
    speculative_effective_ms_per_token,
    sphere_distance,
    sphere_exp_map,
    sphere_log_map,
    sphere_parallel_transport,
    sphere_project_point,
    sphere_project_tangent,
    validate_tile_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "learned_speed_optimizer.py"
HELIX_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


# =============================================================================
# 1. Hygiene & Zero Top-Level Torch/Triton Import Verification
# =============================================================================


def test_zero_top_level_heavy_imports_and_hygiene() -> None:
    raw = MODULE_PATH.read_bytes()
    assert b"\r" not in raw, "Module must use strict LF line endings"
    text = raw.decode("utf-8")
    assert HELIX_TOKEN_RE.findall(text) == [], "Must contain zero unregistered HELIX_* tokens"

    # AST scan confirming zero top-level torch/triton/numpy/scipy/transformers imports
    tree = ast.parse(text)
    forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    # Subprocess clean-import check: torch & triton MUST NOT be loaded on import
    code = (
        "import sys, json\n"
        "import qwen_learning.learned_speed_optimizer as m\n"
        "loaded = {k: (k in sys.modules) for k in ('torch', 'triton')}\n"
        "print(json.dumps({'version': m.VERSION, 'loaded': loaded}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["loaded"] == {"torch": False, "triton": False}


# =============================================================================
# 2. Intrinsic Riemannian Geometry Identities (`S^{d-1}` & `B^d_kappa`)
# =============================================================================


def test_riemannian_sphere_exp_log_and_isometric_parallel_transport() -> None:
    u = sphere_project_point((1.0, 2.0, -0.5, 0.25, 0.75))
    v = sphere_project_tangent(u, (0.3, -0.2, 0.4, 0.1, -0.15))
    y = sphere_exp_map(u, v)

    # Unit norm preserved to machine precision
    assert abs(math.sqrt(sum(x * x for x in y)) - 1.0) < 1e-12
    # Exact log/exp inverse round-trip
    v_rec = sphere_log_map(u, y)
    assert max(abs(a - b) for a, b in zip(v, v_rec)) < 1e-11
    assert abs(sphere_distance(u, y) - math.sqrt(sum(x * x for x in v))) < 1e-11

    # Parallel transport preserves inner products and tangency strictly!
    a = sphere_project_tangent(u, (0.6, 0.1, -0.4, 0.2, 0.5))
    b = sphere_project_tangent(u, (-0.3, 0.8, 0.2, -0.1, 0.4))
    a_tr = sphere_parallel_transport(u, y, a)
    b_tr = sphere_parallel_transport(u, y, b)
    assert abs(sum(x * yx for x, yx in zip(a_tr, y))) < 1e-12
    assert abs(sum(x * yx for x, yx in zip(b_tr, y))) < 1e-12
    inner_before = sum(x * z for x, z in zip(a, b))
    inner_after = sum(x * z for x, z in zip(a_tr, b_tr))
    assert abs(inner_before - inner_after) < 1e-12

    # Poincare-ball geometry sanity
    p1 = poincare_project((0.4, 0.2, -0.1), kappa=1.0)
    p2 = poincare_project((-0.2, 0.5, 0.3), kappa=1.0)
    assert poincare_conformal_factor(p1, kappa=1.0) > 2.0
    assert poincare_distance(p1, p1, kappa=1.0) == pytest.approx(0.0, abs=1e-12)
    assert poincare_distance(p1, p2, kappa=1.0) > 0.0

    # Riemannian sphere learner ascends a smooth curved objective while maintaining exact unit norm
    target = sphere_project_point((0.1, 0.85, 0.45, -0.25))
    learner = RiemannianSphereLatencyLearner(dim=4, lr=0.25, perturb_radius=0.18, seed=11)
    init_rew = sum(a * b for a, b in zip(learner.u, target))
    for _ in range(25):
        info = learner.step_from_two_point_reward(lambda pt: sum(a * b for a, b in zip(pt, target)))
        assert info["norm_err"] < 1e-11
        assert info["tangent_orthogonality_err"] < 1e-11
    assert learner.best_reward > init_rew + 0.15


# =============================================================================
# 3. Domain 1: Per-Shape Blackwell Triton Tile Optimization & Hardware Legality
# =============================================================================


def test_triton_tile_validation_and_per_shape_speedup() -> None:
    # Illegal configs rejected fail-closed
    ok_nonpow, reason_nonpow = validate_tile_config(TritonTileConfig(48, 64, 64, 4, 3), "sm_120a")
    assert ok_nonpow is False and reason_nonpow == "non_power_of_two_tile"
    ok_smem, reason_smem = validate_tile_config(TritonTileConfig(256, 256, 256, 8, 5), "sm_120a")
    assert ok_smem is False and reason_smem.startswith("smem_overflow")
    ok_warps, _ = validate_tile_config(TritonTileConfig(64, 64, 64, 3, 3), "sm_120a")
    assert ok_warps is False

    guard = ParityAndRegressionGuard(parity_tol=DEFAULT_PARITY_TOL)
    tile_opt = ContextualTileBanditLearner(target_arch="sm_120a", guard=guard, seed=7)
    for sh in CANONICAL_BLACKWELL_SHAPES:
        rep = tile_opt.optimize_shape(sh, budget_trials=32)
        assert rep["speedup_x"] > 1.5, f"Expected >1.5x tile speedup on {sh.shape_id}, got {rep}"
        assert rep["parity_err"] < DEFAULT_PARITY_TOL
        assert rep["riemannian_sphere_norm_err"] < 1e-11
        # Decode M=1 should avoid huge naive BLOCK_M=128 pad waste and small BLOCK_K=16
        if sh.M == 1:
            assert rep["learned_config"]["BLOCK_M"] <= 32
            assert rep["learned_config"]["BLOCK_K"] >= 32
            assert rep["learned_config"]["num_stages"] >= 2

    # Real PyTorch tiled matmul parity verification (< 1e-4)
    parity = measure_cpu_tiled_gemm_parity(
        M=32, N=64, K=64, tile_cfg=tile_opt.shape_winners["prefill_moe_grouped_64"]
    )
    assert parity["passes_parity_gate"] is True
    assert parity["max_abs_err"] < DEFAULT_PARITY_TOL


# =============================================================================
# 4. Domain 2: Adaptive Cold-Expert Pre-Warming Priority Learner
# =============================================================================


def test_cold_expert_prewarm_learner_slashes_misses_with_zero_drift() -> None:
    trace = generate_synthetic_moe_routing_trace(num_steps=160, seed=42)
    learner = ColdExpertPrewarmLearner(
        num_experts=256,
        num_hero_warm=48,
        prewarm_budget_k=24,
        target_arch="sm_120a",
        seed=42,
    )
    rep = learner.fit_on_routing_trace(trace, riemannian_steps=18)
    assert rep["parity_err"] == 0.0
    assert rep["learned_hit_rate"] >= 0.70
    assert rep["learned_hit_rate"] > rep["static_hit_rate"] + 0.50
    assert rep["speedup_x"] >= 2.5
    assert len(rep["top_prewarm_priority_ids"]) == 24
    assert all(48 <= eid < 256 for eid in rep["top_prewarm_priority_ids"])


# =============================================================================
# 5. Domain 3: Adaptive Speculative Depth `gamma` Learner
# =============================================================================


def test_adaptive_speculative_gamma_ramps_on_code_and_collapses_on_high_entropy() -> None:
    assert expected_accepted_tokens(0, 0.8) == 1.0
    assert expected_accepted_tokens(4, 0.8) > 3.0

    guard = ParityAndRegressionGuard(parity_tol=DEFAULT_PARITY_TOL)
    spec_opt = AdaptiveSpeculativeDepthLearner(target_arch="sm_120a", guard=guard, seed=19)

    rep_code = spec_opt.optimize_regime("code_structured", acceptance_alpha=0.86, rounds=48)
    rep_ent = spec_opt.optimize_regime("creative_high_entropy", acceptance_alpha=0.16, rounds=48)

    # High-acceptance structured code ramps gamma >= 4 and achieves > 2.0x speedup!
    assert rep_code["learned_gamma"] >= 4
    assert rep_code["speedup_x"] >= 2.0
    assert rep_code["parity_err"] == 0.0

    # High-entropy adversarial stream collapses safely to gamma <= 1 with zero regression!
    assert rep_ent["learned_gamma"] <= 1
    assert rep_ent["learned_ms_per_tok"] <= rep_ent["baseline_ms_per_tok"] + 1e-6


# =============================================================================
# 6. Domain 4: Evolutionary HELIX-Lang `.hlx` Pass-Order Optimization + Torch Parity
# =============================================================================


def test_evolutionary_hlx_pass_order_optimizer_with_real_torch_parity() -> None:
    guard = ParityAndRegressionGuard(parity_tol=DEFAULT_PARITY_TOL)
    hlx_opt = HLXPassOrderEvolutionaryLearner(target_arch="sm_120a", guard=guard, seed=23)
    rep = hlx_opt.optimize_pass_order(
        EXTENDED_SPEED_BENCH_HLX,
        population_size=16,
        generations=12,
        verify_torch_parity=True,
    )
    assert rep["parity_verified_torch"] is True
    assert rep["parity_err"] < DEFAULT_PARITY_TOL
    assert rep["ops_after"] < rep["ops_before"]
    assert rep["launches_after"] < rep["launches_before"]
    assert rep["hbm_bytes_after"] < rep["hbm_bytes_before"]
    assert rep["speedup_x"] >= 1.8
    assert len(rep["learned_pass_order"]) >= 3
    assert all(p in BUILTIN_PASS_NAMES for p in rep["learned_pass_order"])

    # Also works cleanly on Wave 25B's CANONICAL_DECODE_BLOCK_HLX
    rep_canon = hlx_opt.optimize_pass_order(
        CANONICAL_DECODE_BLOCK_HLX,
        population_size=12,
        generations=8,
        verify_torch_parity=True,
    )
    assert rep_canon["parity_err"] < DEFAULT_PARITY_TOL
    assert rep_canon["ops_after"] < rep_canon["ops_before"]


# =============================================================================
# 7. Fail-Closed Parity, Zero-Regression Rollback, JSON Persistence & Full Proof
# =============================================================================


def test_fail_closed_guard_rejects_bad_candidates_and_rolls_back_online_regression() -> None:
    guard = ParityAndRegressionGuard(parity_tol=1e-4, rollback_tolerance_rel=0.05)
    base_cfg = STATIC_DEFAULT_TILE_CONFIG
    fast_cfg = TritonTileConfig(16, 64, 64, 4, 3)
    guard.seed_baseline("triton_tile", "s0", base_cfg, baseline_ms=10.0, parity_err=0.0)

    # 1. Valid faster config promotes
    d_ok = guard.evaluate_candidate("triton_tile", "s0", fast_cfg, candidate_ms=4.0, parity_err=1e-6)
    assert d_ok.accepted is True
    assert guard.current_champion("triton_tile", "s0")["config"] == fast_cfg
    assert guard.current_champion("triton_tile", "s0")["version"] == 2

    # 2. Deceptively ultra-fast config with parity >= 1e-4 is REJECTED fail-closed
    d_bad_par = guard.evaluate_candidate(
        "triton_tile", "s0", TritonTileConfig(1, 32, 64, 4, 4), candidate_ms=0.5, parity_err=2e-4
    )
    assert d_bad_par.accepted is False
    assert d_bad_par.reason.startswith("parity_violation")
    assert guard.current_champion("triton_tile", "s0")["config"] == fast_cfg

    # 3. NaN / slower / hardware-invalid candidates are REJECTED
    assert guard.evaluate_candidate("triton_tile", "s0", base_cfg, candidate_ms=float("nan"), parity_err=0.0).accepted is False
    assert guard.evaluate_candidate("triton_tile", "s0", base_cfg, candidate_ms=6.0, parity_err=0.0).accepted is False
    assert (
        guard.evaluate_candidate(
            "triton_tile", "s0", base_cfg, candidate_ms=1.0, parity_err=0.0, hardware_valid=False, validation_note="smem"
        ).accepted
        is False
    )

    # 4. Online regression canary triggers AUTOMATIC rollback to previous verified champion!
    rb = guard.monitor_and_rollback_if_regressed("triton_tile", "s0", observed_ms=5.2, observed_parity_err=0.0)
    assert rb["rolled_back"] is True
    assert rb["reason"] == "online_latency_regression"
    assert rb["active_config"] == base_cfg
    assert guard.current_champion("triton_tile", "s0")["config"] == base_cfg
    assert len(guard.rollback_history) == 1

    # 5. Online parity drift also triggers rollback
    guard.evaluate_candidate("triton_tile", "s0", fast_cfg, candidate_ms=4.0, parity_err=1e-6)
    rb_par = guard.monitor_and_rollback_if_regressed("triton_tile", "s0", observed_ms=4.0, observed_parity_err=5e-4)
    assert rb_par["rolled_back"] is True
    assert rb_par["reason"] == "online_parity_drift"
    assert guard.current_champion("triton_tile", "s0")["config"] == base_cfg


@pytest.mark.parametrize("target_arch", ("sm_120a", "sm_121a"))
def test_end_to_end_speedup_proof_and_signed_json_policy_roundtrip(
    tmp_path: Path,
    target_arch: str,
) -> None:
    policy_file = tmp_path / f"speed_policy_{target_arch}.json"
    bench = benchmark_learned_speed_optimizer(
        target_arch=target_arch,
        verify_torch_parity=True,
        policy_out_path=policy_file,
    )
    summary = bench["summary"]
    stats = summary["statistical_proof"]
    neg = bench["negative_controls"]

    # Statistical >= 1.8x latency reduction proof with p < 0.01 and < 1e-4 parity!
    assert summary["strict_parity_preserved"] is True
    assert summary["max_observed_parity_err"] < DEFAULT_PARITY_TOL
    assert stats["mean_speedup_x"] >= MIN_PROVEN_SPEEDUP_X
    assert stats["ci95_speedup_low_x"] >= MIN_PROVEN_SPEEDUP_X
    assert stats["statistically_significant_p_lt_0_01"] is True
    assert stats["exceeds_1p8x_gate"] is True

    # Real CPU wall-clock tiled GEMM speedup (>= 1.8x) + strict < 1e-4 parity!
    wc = bench["cpu_wall_clock_tile_benchmark"]
    assert wc is not None
    assert wc["passes_parity_gate"] is True
    assert wc["learned_max_abs_err"] < DEFAULT_PARITY_TOL
    assert wc["wall_clock_speedup_x"] >= MIN_PROVEN_SPEEDUP_X

    # Negative controls 100% rejected & rolled back
    assert neg["bad_parity_rejected"] is True
    assert neg["nan_latency_rejected"] is True
    assert neg["slow_regression_rejected"] is True
    assert neg["online_regression_rolled_back"] is True

    # Signed JSON policy reload & tamper detection
    loaded = LearnedBlackwellSpeedOptimizer.load_policy_json(policy_file)
    assert loaded["schema"] == POLICY_SCHEMA
    assert loaded["target_arch"] == target_arch
    assert len(loaded["triton_tiles"]) == len(CANONICAL_BLACKWELL_SHAPES)
    assert len(loaded["cold_expert_prewarm"]["priority_expert_ids"]) == 24
    assert loaded["speculative_gamma_by_regime"]["code_structured"] >= 4

    # Tampering with JSON must fail closed on SHA-256 verification!
    tampered_file = tmp_path / f"tampered_{target_arch}.json"
    tampered = dict(loaded)
    tampered["hlx_rewrite_pass_order"] = ["involution_cancel"]
    tampered_file.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(PolicyIntegrityError):
        LearnedBlackwellSpeedOptimizer.load_policy_json(tampered_file)

    # Corrupt JSON fails closed
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(PolicyIntegrityError):
        LearnedBlackwellSpeedOptimizer.load_policy_json(corrupt_file)
