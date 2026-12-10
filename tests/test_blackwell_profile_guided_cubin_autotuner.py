"""Wave 42G tests for `ProfileGuidedCubinAutotuner` (CPU + Live RTX 5090 `< 12 MB` VRAM).

Pure `unittest.TestCase` (runs natively under both Miniforge `pytest` and
`helix-blackwell` `unittest`) covering:
  1. Zero-heavy-import hygiene (`torch`, `triton`, `transformers`, `scipy` absent),
     strict LF (`CR=0`), trailing newline, and 0 unregistered `HELIX_*` tokens.
  2. Bottleneck Prioritizer consuming `POST /v1/profile_decode` + Wave 40B Amdahl
     swap gains across all 7 kernel families on both `rtx5090_sm120a` & `dgx_spark_sm121a`.
  3. Pure-NumPy/stdlib Exact RBF Gaussian Process + analytical EI + Diagonal CMA-ES
     hybrid surrogate (`<= 12` trials, deterministic under fixed seed, `3x-5x+` more
     sample-efficient than random/grid search, spill-avoidance).
  4. Fail-closed 5-check verification gate: FP64 parity (`<= 1e-4`), zero register
     spill (`lmem == 0`), hysteresis thermal safety (`<= 75 C` Spark / `<= 80 C` 5090),
     trimmed-median speedup (`>= 1.02x`, exact Mann-Whitney `p < 0.05`), and
     cooperative foreground preemption with `IdleGPUSelfDistillScheduler`.
  5. Signed SHA-256 receipt persistence (`<state_dir>/autotuner_receipts/<profile>.json`
     + `.hlxb` binary codec), tamper rejection fail-closed, cross-silicon replay block,
     and instant multi-generation `rollback()`.
  6. `attach_to_qwen4_runtime(runtime)` + `telemetry()` wiring contract.
  7. Real dual-silicon `ptxas` zero-spill compilation (`sm_120a` & `sm_121a`) across
     all 7 kernel families + real live RTX 5090 `.cubin` autotuning strictly `< 12 MB` VRAM.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np

from qwen_learning import blackwell_profile_guided_cubin_autotuner as mod
from qwen_learning.blackwell_profile_guided_cubin_autotuner import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_PARITY_TOL,
    DEFAULT_VRAM_BUDGET_BYTES,
    KERNEL_FAMILIES,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    AutotunerReceiptStore,
    AutotunerReceiptTamperError,
    BlackwellCubinAutotuneHarness,
    BottleneckPrioritizer,
    CubinKernelConfig,
    DiagonalCMAES,
    ExactRBFGaussianProcess,
    GPEICMAESHybridSurrogate,
    ProfileGuidedCubinAutotuner,
    SignedPolicyReceipt,
    TrialMeasurement,
    analytical_expected_improvement,
    benchmark_surrogate_vs_random_and_grid,
    decode_policy_receipt_hlxb,
    exact_mann_whitney_u_less_pvalue,
    select_autotuner_silicon_profile,
    trimmed_median_speedup_test,
    verify_and_parse_policy_receipt,
)
from qwen_learning.hlx_blackwell_cubin_engine import discover_ptxas, is_cuda_visible_env_enabled
from qwen_learning.idle_gpu_self_distill_scheduler import IdleGPUSelfDistillScheduler

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_profile_guided_cubin_autotuner.py"
TEST_PATH = Path(__file__).resolve()


def _has_ptxas() -> bool:
    try:
        return discover_ptxas() is not None
    except Exception:
        return False


def _has_live_blackwell_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return int(major) >= 12
    except Exception:
        return False


def _make_profile_decode_report(
    op_us: dict[str, float],
    *,
    overhead_us: float = 120.0,
) -> dict[str, Any]:
    """Construct a realistic `POST /v1/profile_decode` JSON payload matching Wave 40B."""
    sum_ops = sum(float(v) for v in op_us.values())
    wall_us = sum_ops + float(overhead_us)
    ops_dict: dict[str, dict[str, Any]] = {}
    for k, v in op_us.items():
        fv = float(v)
        ops_dict[k] = {
            "op_name": k,
            "total_us": fv,
            "inclusive_us": fv,
            "min_us": fv * 0.95,
            "max_us": fv * 1.05,
            "p50_us": fv,
            "p95_us": fv * 1.04,
            "calls_per_tok": 10.0,
            "share_of_total": fv / max(wall_us, 1e-9),
            "layer_count": 10,
        }
    return {
        "ok": True,
        "tokens_profiled": 16,
        "warmup_tokens_skipped": 2,
        "timing_backend": "cuda_event",
        "wall_us_per_tok": wall_us,
        "sum_ops_us_per_tok": sum_ops,
        "unaccounted_overhead_us_per_tok": overhead_us,
        "baseline_tok_per_s": 1e6 / max(wall_us, 1e-9),
        "ops": ops_dict,
    }


def _make_trial_measurement(
    cfg: CubinKernelConfig,
    *,
    median_us: float,
    spread: float = 0.005,
    n_samples: int = 9,
    max_abs_err: float = 1e-6,
    lmem_bytes: int = 0,
    spill_store_bytes: int = 0,
    spill_load_bytes: int = 0,
    temp_c: float | None = 58.0,
    seed: int = 7,
) -> TrialMeasurement:
    rng = np.random.default_rng(seed + int(cfg.config_id[:6], 16))
    samples = tuple(
        max(0.1, float(median_us * (1.0 + rng.uniform(-spread, spread)))) for _ in range(n_samples)
    )
    zero_spill = lmem_bytes == 0 and spill_store_bytes == 0 and spill_load_bytes == 0
    return TrialMeasurement(
        config=cfg,
        entry_name=mod.KERNEL_FAMILY_SPECS[cfg.kernel_family].entry_name,
        compiled_ok=True,
        zero_spill=zero_spill,
        registers=36,
        smem_bytes=0,
        lmem_bytes=lmem_bytes,
        stack_frame_bytes=0,
        spill_store_bytes=spill_store_bytes,
        spill_load_bytes=spill_load_bytes,
        max_abs_err=max_abs_err,
        samples_us=samples,
        trimmed_median_us=float(np.median(samples)),
        ptx_sha256="a" * 64,
        cubin_sha256="b" * 64,
        benchmark_mode="synthetic",
        peak_vram_bytes=2 * 1024 * 1024,
        temp_c=temp_c,
        rejected_reason=None,
    )


# =============================================================================
# 1. File Hygiene & Zero-Heavy-Import Tests
# =============================================================================
class TestHygieneAndImports(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"{path.name} missing trailing newline")
        text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens found: {tokens}")

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_profile_guided_cubin_autotuner as m; "
            "leaked = [k for k in ('torch', 'triton', 'transformers', 'scipy') if k in sys.modules]; "
            "assert not leaked, f'Heavy modules leaked: {leaked}'; "
            "print('OK', m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}",
        )
        self.assertIn("OK", proc.stdout)


# =============================================================================
# 2. Bottleneck Prioritizer (`POST /v1/profile_decode` + Amdahl Swap Gains)
# =============================================================================
class TestBottleneckPrioritizer(unittest.TestCase):
    def test_selects_exact_top_bottleneck_for_each_family(self) -> None:
        cases = (
            ("moe_cold", "moe_cold_lut2"),
            ("deltanet_step", "deltanet"),
            ("full_attn_qkv_rope_sdpa", "full_attn"),
            ("moe_router", "moe_router"),
            ("hc_residual", "hc_residual"),
            ("lm_head", "lm_head"),
            ("ple_embed", "ple_embed"),
        )
        for dominant_op, expected_family in cases:
            with self.subTest(dominant_op=dominant_op, expected_family=expected_family):
                ops = {
                    "hc_rmsnorm": 50.0,
                    "deltanet_step": 100.0,
                    "full_attn_qkv_rope_sdpa": 100.0,
                    "moe_router": 40.0,
                    "moe_hero": 30.0,
                    "moe_warm": 30.0,
                    "moe_cold": 100.0,
                    "shared_expert": 30.0,
                    "hc_residual": 80.0,
                    "ple_embed": 20.0,
                    "lm_head": 40.0,
                    "sampler": 15.0,
                }
                ops[dominant_op] = 4500.0
                report = _make_profile_decode_report(ops)
                for prof in (PROFILE_RTX5090, PROFILE_DGX_SPARK):
                    prio = BottleneckPrioritizer(prof)
                    ranked = prio.rank(report)
                    self.assertEqual(len(ranked), len(KERNEL_FAMILIES))
                    self.assertEqual(ranked[0].rank, 1)
                    self.assertEqual(ranked[0].kernel_family, expected_family)
                    self.assertEqual(ranked[0].silicon_profile, prof)
                    self.assertGreater(ranked[0].amdahl_saved_us, 0.0)
                    self.assertGreater(ranked[0].amdahl_standalone_speedup_x, 1.0)

    def test_silicon_profile_sensitivity_5090_vs_spark(self) -> None:
        report = _make_profile_decode_report(
            {
                "moe_router": 1000.0,
                "lm_head": 1200.0,
                "deltanet_step": 50.0,
                "moe_cold": 50.0,
            }
        )
        top_5090 = BottleneckPrioritizer(PROFILE_RTX5090).select_top(report)
        top_spark = BottleneckPrioritizer(PROFILE_DGX_SPARK).select_top(report)
        self.assertEqual(top_5090.kernel_family, "moe_router")
        self.assertEqual(top_spark.kernel_family, "lm_head")

    def test_tuned_decay_shifts_to_second_bottleneck(self) -> None:
        report = _make_profile_decode_report(
            {
                "moe_cold": 3800.0,
                "deltanet_step": 2200.0,
                "full_attn_qkv_rope_sdpa": 200.0,
            }
        )
        prio = BottleneckPrioritizer(PROFILE_RTX5090, tuned_decay_alpha=1.0)
        first = prio.select_top(report, promoted_counts={})
        self.assertEqual(first.kernel_family, "moe_cold_lut2")
        after_tuned = prio.select_top(
            report,
            promoted_counts={"moe_cold_lut2": 1},
            promoted_speedups={"moe_cold_lut2": 2.0},
        )
        self.assertEqual(after_tuned.kernel_family, "deltanet")

    def test_rejects_malformed_or_nan_profile_fail_closed(self) -> None:
        prio = BottleneckPrioritizer(PROFILE_RTX5090)
        with self.assertRaises(ValueError):
            prio.rank({"wall_us_per_tok": 1000.0})
        with self.assertRaises(ValueError):
            prio.rank({"wall_us_per_tok": 1000.0, "ops": {"moe_cold": float("nan")}})


# =============================================================================
# 3. Pure-NumPy/Stdlib GP-EI + Diagonal CMA-ES Hybrid Surrogate
# =============================================================================
class TestGPEICMAESSurrogate(unittest.TestCase):
    def test_exact_rbf_gp_interpolation_and_analytical_ei_vs_montecarlo(self) -> None:
        gp = ExactRBFGaussianProcess(noise_var=1e-6)
        X = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.2, 0.8]], dtype=np.float64)
        y = np.array([2.5, 1.0, 2.2, 1.6], dtype=np.float64)
        gp.fit(X, y)
        mu_tr, std_tr = gp.predict(X)
        self.assertLess(float(np.max(np.abs(mu_tr - y))), 1e-2)
        self.assertTrue(bool(np.all(std_tr < 0.05)))

        # Verify analytical EI against high-sample Monte Carlo expectation (zero SciPy!)
        mu_val, std_val, y_best, xi = 0.92, 0.25, 1.0, 0.01
        ei_exact = analytical_expected_improvement(mu_val, std_val, y_best, xi=xi)
        rng = np.random.default_rng(12345)
        draws = rng.normal(loc=mu_val, scale=std_val, size=200_000)
        ei_mc = float(np.mean(np.maximum(0.0, y_best - draws - xi)))
        self.assertLess(abs(ei_exact - ei_mc), 2e-3)

    def test_diagonal_cmaes_adapts_mean_and_covariance(self) -> None:
        cma = DiagonalCMAES(dim=7, init_sigma=0.30)
        target = np.array([0.85, 0.75, 0.90, 0.20, 0.65, 0.80, 0.95], dtype=np.float64)
        rng = np.random.default_rng(77)
        for _ in range(8):
            pts = cma.sample(16, rng)
            dists = np.sum((pts - target[None, :]) ** 2, axis=1)
            elites = pts[np.argsort(dists)[:5]]
            cma.update(elites)
        self.assertLess(float(np.linalg.norm(cma.mean - target)), 0.35)
        self.assertEqual(cma.generation, 8)

    def test_surrogate_is_strictly_deterministic_under_fixed_seed(self) -> None:
        def _obj(cfg: CubinKernelConfig) -> float:
            v = cfg.to_unit_vector()
            opt = [0.667, 0.667, 0.667, 0.333, 0.667, 0.75, 1.0]
            return 10.0 + 40.0 * sum((a - b) ** 2 for a, b in zip(v, opt))

        traces = []
        for _ in range(2):
            s = GPEICMAESHybridSurrogate("deltanet", silicon_profile=PROFILE_RTX5090, seed=2026)
            seq = []
            for _ in range(12):
                cfg, src, mu, sd, ei = s.propose()
                val = _obj(cfg)
                s.observe(
                    cfg,
                    latency_us=val,
                    valid=True,
                    proposal_source=src,
                    predicted_log_us=mu,
                    predicted_std=sd,
                    expected_improvement=ei,
                )
                seq.append((cfg.config_id, src, round(val, 6)))
            traces.append(seq)
        self.assertEqual(traces[0], traces[1])

    def test_surrogate_3x_to_5x_more_efficient_than_random_and_grid_in_12_trials(self) -> None:
        opt_vec = [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 3.0 / 4.0, 1.0]
        weights = [2.2, 1.5, 2.8, 0.9, 1.8, 2.0, 1.4]

        def _roofline_surface(cfg: CubinKernelConfig) -> float:
            v = cfg.to_unit_vector()
            quad = sum(w * (a - b) ** 2 for w, a, b in zip(weights, v, opt_vec))
            inter = 0.8 * (v[0] - v[1]) ** 2
            return 10.0 + 28.0 * (quad + inter)

        ratios = []
        best_vals = []
        for sd in (11, 22, 33, 44, 55):
            rep = benchmark_surrogate_vs_random_and_grid(
                _roofline_surface,
                kernel_family="deltanet",
                silicon_profile=PROFILE_RTX5090,
                surrogate_budget=12,
                random_budget=72,
                seed=sd,
            )
            ratios.append(rep["efficiency_ratio_vs_random"])
            best_vals.append(rep["surrogate_best_us"])
            self.assertGreaterEqual(rep["efficiency_ratio_vs_grid"], 1000.0)
        self.assertGreaterEqual(float(np.mean(ratios)), 3.0, f"Expected >= 3x vs random, got {ratios}")
        self.assertLessEqual(float(np.mean(best_vals)), 12.5, f"Expected near-global opt (10.0), got {best_vals}")

    def test_surrogate_avoids_spill_failure_regions(self) -> None:
        s = GPEICMAESHybridSurrogate("deltanet", silicon_profile=PROFILE_RTX5090, seed=99)
        for _ in range(10):
            cfg, src, mu, sd, ei = s.propose()
            spilled = cfg.unroll == 8 and cfg.block_x == 256
            if spilled:
                s.observe(
                    cfg,
                    latency_us=None,
                    valid=False,
                    proposal_source=src,
                    rejection_reason="register_spill_detected",
                )
            else:
                lat = 20.0 - 4.0 * cfg.to_unit_vector()[2] - 3.0 * cfg.to_unit_vector()[6]
                s.observe(
                    cfg,
                    latency_us=lat,
                    valid=True,
                    proposal_source=src,
                    predicted_log_us=mu,
                    predicted_std=sd,
                    expected_improvement=ei,
                )
        self.assertIsNotNone(s.best_config)
        assert s.best_config is not None
        self.assertFalse(s.best_config.unroll == 8 and s.best_config.block_x == 256)


# =============================================================================
# 4. Fail-Closed Verification Gate: Parity, Spill, Thermal, Speedup, Preemption
# =============================================================================
class TestFailClosedVerificationGate(unittest.TestCase):
    def test_trimmed_median_speedup_and_exact_mann_whitney_significance(self) -> None:
        base = [10.0, 10.1, 10.2, 9.9, 10.05, 10.15, 9.95, 10.3, 18.0]
        cand = [8.6, 8.7, 8.8, 8.65, 8.75, 8.55, 8.72, 8.68, 15.0]
        res_pass = trimmed_median_speedup_test(base, cand, min_speedup_margin=1.02, alpha=0.05)
        self.assertTrue(res_pass.passed)
        self.assertGreaterEqual(res_pass.speedup_x, 1.10)
        self.assertLess(res_pass.p_value, 0.01)

        cand_tiny = [x / 1.005 for x in base]
        res_tiny = trimmed_median_speedup_test(base, cand_tiny, min_speedup_margin=1.02, alpha=0.05)
        self.assertFalse(res_tiny.passed)
        self.assertFalse(res_tiny.meets_margin)

        noisy_base = [10.0, 12.0, 8.0, 11.5, 8.5, 10.5, 9.5, 12.5, 7.5]
        noisy_cand = [9.7, 11.8, 8.2, 11.2, 8.6, 10.2, 9.4, 12.1, 7.6]
        res_noisy = trimmed_median_speedup_test(noisy_base, noisy_cand, min_speedup_margin=1.01, alpha=0.05)
        self.assertFalse(res_noisy.is_significant)
        self.assertFalse(res_noisy.passed)
        self.assertGreaterEqual(res_noisy.p_value, 0.05)

        p_exact = exact_mann_whitney_u_less_pvalue([1, 2, 3, 4, 5, 6, 7], [11, 12, 13, 14, 15, 16, 17])
        self.assertAlmostEqual(p_exact, 1.0 / math.comb(14, 7), places=12)

    def test_gate_rejects_parity_violation_and_zero_iq_loss_invariant(self) -> None:
        base_cfg = CubinKernelConfig.baseline_for_family("deltanet")

        def _bad_parity_eval(cfg: CubinKernelConfig) -> TrialMeasurement:
            if cfg.config_id == base_cfg.config_id:
                return _make_trial_measurement(cfg, median_us=12.0, max_abs_err=1e-6)
            return _make_trial_measurement(cfg, median_us=4.0, max_abs_err=2.5e-4)

        tuner = ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090, max_trials=6)
        res = tuner.tune_kernel_family("deltanet", evaluator=_bad_parity_eval, max_trials=6)
        self.assertFalse(res.promoted)
        self.assertIn("parity_violation", res.reason)
        self.assertEqual(tuner.kernels_promoted, 0)
        self.assertEqual(tuner.get_active_config("deltanet"), base_cfg)

    def test_gate_rejects_register_spill_lmem_gt_zero(self) -> None:
        base_cfg = CubinKernelConfig.baseline_for_family("deltanet")

        def _spill_eval(cfg: CubinKernelConfig) -> TrialMeasurement:
            if cfg.config_id == base_cfg.config_id:
                return _make_trial_measurement(cfg, median_us=12.0, lmem_bytes=0)
            return _make_trial_measurement(cfg, median_us=4.0, lmem_bytes=32, spill_store_bytes=16)

        tuner = ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090, max_trials=6)
        res = tuner.tune_kernel_family("deltanet", evaluator=_spill_eval, max_trials=6)
        self.assertFalse(res.promoted)
        self.assertIn("register_spill_detected", res.reason)
        self.assertEqual(tuner.kernels_promoted, 0)
        self.assertEqual(tuner.get_active_config("deltanet"), base_cfg)

    def test_thermal_safety_spark_75c_and_5090_80c_with_hysteresis(self) -> None:
        spark_temp = [75.0]
        spark_tuner = ProfileGuidedCubinAutotuner(
            silicon_profile=PROFILE_DGX_SPARK,
            temp_provider=lambda: spark_temp[0],
            max_trials=5,
        )
        self.assertEqual(spark_tuner.thermal_gate.thermal_cap_c, 75.0)
        base_cfg = CubinKernelConfig.baseline_for_family("moe_cold_lut2", PROFILE_DGX_SPARK)

        def _fast_eval(cfg: CubinKernelConfig) -> TrialMeasurement:
            lat = 10.0 if cfg.config_id == base_cfg.config_id else 5.0
            return _make_trial_measurement(cfg, median_us=lat, temp_c=spark_temp[0])

        # Exceeding 75 C on Spark (75.5 C) -> immediate thermal pause!
        spark_temp[0] = 75.5
        res_hot = spark_tuner.tune_kernel_family("moe_cold_lut2", evaluator=_fast_eval, max_trials=5)
        self.assertFalse(res_hot.promoted)
        self.assertTrue(res_hot.thermal_paused)
        self.assertTrue(spark_tuner.thermal_gate.paused)
        self.assertEqual(spark_tuner.telemetry()["thermal_pauses"], 1)

        # Hysteresis hold at 73.0 C (> 70.0 C resume) -> still paused!
        spark_temp[0] = 73.0
        res_hold = spark_tuner.tune_kernel_family("moe_cold_lut2", evaluator=_fast_eval, max_trials=5)
        self.assertFalse(res_hold.promoted)
        self.assertTrue(res_hold.thermal_paused)

        # Cool down to 69.5 C (<= 70.0 C resume) -> resumes and promotes cleanly!
        spark_temp[0] = 69.5
        res_cool = spark_tuner.tune_kernel_family("moe_cold_lut2", evaluator=_fast_eval, max_trials=5)
        self.assertTrue(res_cool.promoted)
        self.assertFalse(res_cool.thermal_paused)

        # Non-finite sensor fails closed!
        spark_temp[0] = float("nan")
        res_nan = spark_tuner.tune_kernel_family("deltanet", evaluator=_fast_eval, max_trials=5)
        self.assertFalse(res_nan.promoted)
        self.assertTrue(res_nan.thermal_paused)

        # RTX 5090 (<= 80 C cap): 76.0 C & 80.0 C allowed, 81.0 C paused!
        gpu_temp = [76.0]
        tuner_5090 = ProfileGuidedCubinAutotuner(
            silicon_profile=PROFILE_RTX5090,
            temp_provider=lambda: gpu_temp[0],
            max_trials=5,
        )
        self.assertEqual(tuner_5090.thermal_gate.thermal_cap_c, 80.0)
        self.assertTrue(tuner_5090.thermal_gate.check().allowed)
        gpu_temp[0] = 80.0
        self.assertTrue(tuner_5090.thermal_gate.check().allowed)
        gpu_temp[0] = 81.0
        self.assertFalse(tuner_5090.thermal_gate.check().allowed)

    def test_foreground_preemption_with_idle_gpu_self_distill_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            fake_now = [100.0]
            sched = IdleGPUSelfDistillScheduler(
                state_dir=tmp_path,
                silicon_profile="rtx5090_sm120a",
                min_idle_seconds=0.0,
                clock=lambda: fake_now[0],
            )
            tuner = ProfileGuidedCubinAutotuner(
                silicon_profile=PROFILE_RTX5090,
                state_dir=tmp_path,
                scheduler=sched,
                max_trials=8,
            )
            base_cfg = CubinKernelConfig.baseline_for_family("deltanet")
            call_count = [0]

            def _preempting_eval(cfg: CubinKernelConfig) -> TrialMeasurement:
                call_count[0] += 1
                if call_count[0] == 2:
                    sched.acquire_foreground("chat", wait_for_yield=False)
                lat = 10.0 if cfg.config_id == base_cfg.config_id else 4.0
                return _make_trial_measurement(cfg, median_us=lat)

            res = tuner.tune_kernel_family("deltanet", evaluator=_preempting_eval, max_trials=8)
            self.assertTrue(res.preempted)
            self.assertFalse(res.promoted)
            self.assertLess(res.trials_run, 8)
            self.assertEqual(tuner.kernels_promoted, 0)
            self.assertEqual(tuner.telemetry()["preemptions"], 1)
            self.assertEqual(sched.gate.foreground_overlap_violations, 0)

            sched.release_foreground()
            fake_now[0] += 10.0
            profile = _make_profile_decode_report({"deltanet_step": 3000.0, "moe_cold": 200.0})

            def _clean_eval(cfg: CubinKernelConfig) -> TrialMeasurement:
                lat = 10.0 if cfg.config_id == base_cfg.config_id else 4.5
                return _make_trial_measurement(cfg, median_us=lat)

            job = tuner.build_idle_scheduler_job(
                profile_provider=lambda: profile,
                max_round_ms=150.0,
                max_trials=6,
                evaluator=_clean_eval,
            )
            sched.register_job(job)
            outcome = sched.run_once()
            self.assertIsNotNone(outcome)
            assert outcome is not None
            self.assertTrue(outcome.promoted)
            self.assertFalse(outcome.preempted)
            self.assertEqual(tuner.kernels_promoted, 1)
            self.assertEqual(sched.gate.foreground_overlap_violations, 0)


# =============================================================================
# 5. Signed SHA-256 Receipt Persistence, Tamper Rejection, & Instant Rollback
# =============================================================================
class TestSignedReceiptAndRollback(unittest.TestCase):
    def test_signed_receipt_json_and_hlxb_roundtrip_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            tuner = ProfileGuidedCubinAutotuner(
                silicon_profile=PROFILE_RTX5090,
                state_dir=tmp_path,
                max_trials=6,
            )
            base_cfg = CubinKernelConfig.baseline_for_family("moe_cold_lut2")

            def _eval(cfg: CubinKernelConfig) -> TrialMeasurement:
                lat = 14.0 if cfg.config_id == base_cfg.config_id else (
                    4.2 if (cfg.block_x == 128 and cfg.l2_prefetch_dist == 256) else 8.0
                )
                return _make_trial_measurement(cfg, median_us=lat, max_abs_err=2e-6)

            res = tuner.tune_kernel_family("moe_cold_lut2", evaluator=_eval, max_trials=6)
            self.assertTrue(res.promoted)
            json_path = tmp_path / "autotuner_receipts" / f"{PROFILE_RTX5090}.json"
            hlxb_path = tmp_path / "autotuner_receipts" / f"{PROFILE_RTX5090}.hlxb"
            self.assertTrue(json_path.is_file())
            self.assertTrue(hlxb_path.is_file())

            reloaded = ProfileGuidedCubinAutotuner(
                silicon_profile=PROFILE_RTX5090,
                state_dir=tmp_path,
                auto_load_receipt=True,
                strict_receipt_load=True,
            )
            self.assertEqual(reloaded.get_active_config("moe_cold_lut2"), res.best_config)
            self.assertEqual(reloaded.kernels_promoted, 1)

            hlxb_rec = decode_policy_receipt_hlxb(
                hlxb_path.read_bytes(), expected_silicon_profile=PROFILE_RTX5090
            )
            self.assertEqual(hlxb_rec.active_policies["moe_cold_lut2"].config, res.best_config)

            # Tamper 1: Cross-silicon replay blocked fail-closed!
            with self.assertRaises(AutotunerReceiptTamperError):
                verify_and_parse_policy_receipt(
                    json_path.read_bytes(), expected_silicon_profile=PROFILE_DGX_SPARK
                )

            # Tamper 2: Byte flip in .hlxb -> CRC32 / SHA-256 rejected!
            bad_hlxb = bytearray(hlxb_path.read_bytes())
            bad_hlxb[-3] ^= 0xFF
            with self.assertRaises(AutotunerReceiptTamperError):
                decode_policy_receipt_hlxb(bytes(bad_hlxb), expected_silicon_profile=PROFILE_RTX5090)

            # Tamper 3: Mutate block_x in JSON payload -> SHA-256 mismatch rejected!
            raw_obj = json.loads(json_path.read_text(encoding="utf-8"))
            tampered = json.loads(json.dumps(raw_obj))
            tampered["payload"]["active_policies"]["moe_cold_lut2"]["config"]["block_x"] = 32
            json_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
            with self.assertRaises(AutotunerReceiptTamperError):
                ProfileGuidedCubinAutotuner(
                    silicon_profile=PROFILE_RTX5090,
                    state_dir=tmp_path,
                    auto_load_receipt=True,
                    strict_receipt_load=True,
                )

            # Tamper 4: Recompute payload_sha256 without valid HMAC signature -> rejected!
            raw_payload_bytes = json.dumps(
                tampered["payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("utf-8")
            tampered["payload_sha256"] = hashlib.sha256(raw_payload_bytes).hexdigest()
            with self.assertRaises(AutotunerReceiptTamperError):
                verify_and_parse_policy_receipt(
                    json.dumps(tampered).encode("utf-8"), expected_silicon_profile=PROFILE_RTX5090
                )

            # Tamper 5: Custom HMAC key mismatch -> rejected!
            store_keyed = AutotunerReceiptStore(tmp_path / "keyed", signing_key=b"secret-key-A")
            re_signed = SignedPolicyReceipt.sign(
                silicon=select_autotuner_silicon_profile(PROFILE_RTX5090),
                rounds_run=1,
                kernels_promoted=1,
                cumulative_speedup_x=2.0,
                active_policies=reloaded._active_policies,
                rollback_history={},
                signing_key=b"secret-key-A",
            )
            p_keyed = store_keyed.save(re_signed)
            self.assertTrue(p_keyed.is_file())
            self.assertIsNotNone(store_keyed.load(PROFILE_RTX5090))
            with self.assertRaises(AutotunerReceiptTamperError):
                AutotunerReceiptStore(tmp_path / "keyed", signing_key=b"wrong-key-B").load(PROFILE_RTX5090)

    def test_instant_rollback_multi_generation_and_to_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            tuner = ProfileGuidedCubinAutotuner(
                silicon_profile=PROFILE_RTX5090, state_dir=tmp_path, max_trials=5
            )
            swapped: list[CubinKernelConfig] = []
            tuner.register_hotswap_hook("deltanet", lambda cfg, _rec: swapped.append(cfg))

            base_cfg = CubinKernelConfig.baseline_for_family("deltanet")
            gen1_cfg = CubinKernelConfig(
                "deltanet",
                block_x=128,
                warps=4,
                unroll=4,
                smem_pad=8,
                split_k=4,
                tile_m=8,
                l2_prefetch_dist=256,
            )

            def _eval_r1(cfg: CubinKernelConfig) -> TrialMeasurement:
                if cfg.config_id == base_cfg.config_id:
                    return _make_trial_measurement(cfg, median_us=12.0)
                if cfg.config_id == gen1_cfg.config_id:
                    return _make_trial_measurement(cfg, median_us=6.0)
                return _make_trial_measurement(cfg, median_us=9.0)

            r1 = tuner.tune_kernel_family("deltanet", evaluator=_eval_r1, max_trials=5, seed=10)
            self.assertTrue(r1.promoted)
            self.assertEqual(tuner.get_active_config("deltanet"), r1.best_config)

            def _eval_r2(cfg: CubinKernelConfig) -> TrialMeasurement:
                if cfg.config_id == r1.best_config.config_id:
                    return _make_trial_measurement(cfg, median_us=6.0)
                return _make_trial_measurement(cfg, median_us=3.0)

            r2 = tuner.tune_kernel_family("deltanet", evaluator=_eval_r2, max_trials=5, seed=20)
            self.assertTrue(r2.promoted)
            self.assertNotEqual(r2.best_config, r1.best_config)
            self.assertEqual(tuner.get_active_config("deltanet"), r2.best_config)

            rb1 = tuner.rollback("deltanet")
            self.assertTrue(rb1.rolled_back)
            self.assertFalse(rb1.restored_to_baseline)
            self.assertEqual(rb1.restored_config, r1.best_config)
            self.assertEqual(tuner.get_active_config("deltanet"), r1.best_config)
            self.assertEqual(swapped[-1], r1.best_config)

            rb2 = tuner.rollback()
            self.assertTrue(rb2.rolled_back)
            self.assertTrue(rb2.restored_to_baseline)
            self.assertEqual(rb2.restored_config, base_cfg)
            self.assertEqual(tuner.get_active_config("deltanet"), base_cfg)
            self.assertEqual(tuner.cumulative_speedup_x, 1.0)
            self.assertEqual(tuner.telemetry()["rollbacks"], 2)

            reloaded = ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090, state_dir=tmp_path)
            self.assertEqual(reloaded.get_active_config("deltanet"), base_cfg)


# =============================================================================
# 6. Runtime Attachment (`attach_to_qwen4_runtime`) & Telemetry Contract
# =============================================================================
class TestRuntimeAttachmentAndTelemetry(unittest.TestCase):
    def test_attach_to_qwen4_runtime_and_telemetry_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            sched = IdleGPUSelfDistillScheduler(state_dir=tmp_path, silicon_profile="spark_gb10_sm121a")
            fake_lut_engine = SimpleNamespace(preferred_block_x=32)
            fake_runtime = SimpleNamespace(
                _hardware_profile={"arch": ARCH_DGX_SPARK, "name": "DGX Spark GB10"},
                _state_dir=tmp_path,
                _idle_scheduler=sched,
                _idle_scheduler_jobs_registered=set(),
                _lut2_engine=fake_lut_engine,
            )

            tuner = ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090)
            tel = tuner.attach_to_qwen4_runtime(fake_runtime)

            self.assertEqual(tel["active_silicon_profile"], PROFILE_DGX_SPARK)
            self.assertIs(fake_runtime._profile_guided_autotuner, tuner)
            self.assertTrue(callable(fake_runtime.autotuner_telemetry))
            self.assertIn("profile_guided_cubin_autotune", fake_runtime._idle_scheduler_jobs_registered)
            self.assertIsNotNone(sched.get_job("profile_guided_cubin_autotune"))

            for req_key in (
                "rounds_run",
                "kernels_promoted",
                "cumulative_speedup_x",
                "active_silicon_profile",
                "best_configs",
            ):
                self.assertIn(req_key, tel)

            base_cfg = CubinKernelConfig.baseline_for_family("moe_cold_lut2", PROFILE_DGX_SPARK)

            def _eval_lut(cfg: CubinKernelConfig) -> TrialMeasurement:
                lat = 10.0 if cfg.config_id == base_cfg.config_id else (4.0 if cfg.block_x == 128 else 7.0)
                return _make_trial_measurement(cfg, median_us=lat, temp_c=60.0)

            res = tuner.tune_kernel_family("moe_cold_lut2", evaluator=_eval_lut, max_trials=6)
            self.assertTrue(res.promoted)
            self.assertEqual(
                fake_runtime._autotuner_active_configs["moe_cold_lut2"]["block_x"],
                res.best_config.block_x,
            )
            self.assertEqual(fake_lut_engine.preferred_block_x, res.best_config.block_x)

            live_tel = fake_runtime.autotuner_telemetry()
            self.assertEqual(live_tel["rounds_run"], 1)
            self.assertEqual(live_tel["kernels_promoted"], 1)
            self.assertGreater(live_tel["cumulative_speedup_x"], 1.5)
            self.assertIn("moe_cold_lut2", live_tel["best_configs"])


# =============================================================================
# 7. Real Dual-Silicon `ptxas` Zero-Spill Compilation & Analytical E2E Loop
# =============================================================================
@unittest.skipUnless(_has_ptxas(), "ptxas binary unavailable")
class TestDualSiliconPTXAndAnalyticalLoop(unittest.TestCase):
    def test_real_ptxas_zero_spill_all_7_kernel_families(self) -> None:
        for arch, profile in ((ARCH_RTX5090, PROFILE_RTX5090), (ARCH_DGX_SPARK, PROFILE_DGX_SPARK)):
            harness = BlackwellCubinAutotuneHarness(silicon=select_autotuner_silicon_profile(profile))
            for fam in KERNEL_FAMILIES:
                with self.subTest(arch=arch, family=fam):
                    cfg = CubinKernelConfig(
                        kernel_family=fam,
                        block_x=128,
                        warps=4,
                        unroll=4,
                        smem_pad=8,
                        split_k=2,
                        tile_m=4,
                        l2_prefetch_dist=128,
                    )
                    entry_name, art = harness.compile_config(cfg, arch=arch, enforce_zero_spill=True)
                    self.assertTrue(art.stats.zero_spill, f"{arch}/{fam} spilled!")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertGreater(len(art.cubin_bytes), 0)
                    self.assertTrue(bool(entry_name))

    def test_end_to_end_profile_guided_loop_analytical_both_silicons(self) -> None:
        report = _make_profile_decode_report(
            {
                "moe_cold": 3800.0,
                "deltanet_step": 2200.0,
                "full_attn_qkv_rope_sdpa": 900.0,
                "hc_residual": 600.0,
                "moe_router": 300.0,
                "lm_head": 500.0,
                "ple_embed": 150.0,
            }
        )
        for profile in (PROFILE_RTX5090, PROFILE_DGX_SPARK):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as td:
                tmp_path = Path(td)
                tuner = ProfileGuidedCubinAutotuner(
                    silicon_profile=profile,
                    state_dir=tmp_path,
                    max_trials=10,
                )
                r1 = tuner.tune_from_profile(report, max_trials=10, mode="analytical", seed=42)
                self.assertEqual(r1.kernel_family, "moe_cold_lut2")
                self.assertTrue(r1.promoted)
                self.assertLessEqual(r1.trials_run, 10)
                self.assertTrue(r1.zero_spill)
                self.assertEqual(r1.lmem_bytes, 0)
                self.assertLessEqual(r1.max_abs_err, DEFAULT_PARITY_TOL)
                self.assertGreaterEqual(r1.speedup_x, 1.02)
                self.assertLess(r1.p_value, 0.05)

                # Round 2 automatically advances to #2 bottleneck (deltanet) and promotes!
                r2 = tuner.tune_from_profile(report, max_trials=10, mode="analytical", seed=43)
                self.assertEqual(r2.kernel_family, "deltanet")
                self.assertTrue(r2.promoted)
                self.assertEqual(tuner.kernels_promoted, 2)
                tel = tuner.telemetry()
                self.assertEqual(tel["active_silicon_profile"], profile)
                self.assertGreater(tel["cumulative_speedup_x"], 1.10)

                reloaded = ProfileGuidedCubinAutotuner(silicon_profile=profile, state_dir=tmp_path)
                self.assertEqual(reloaded.get_active_config("moe_cold_lut2"), r1.best_config)
                self.assertEqual(reloaded.get_active_config("deltanet"), r2.best_config)


# =============================================================================
# 8. Live RTX 5090 (`sm_120a`, STRICTLY < 12 MB Peak VRAM!) Real `.cubin` Tests
# =============================================================================
@unittest.skipUnless(
    _has_ptxas() and _has_live_blackwell_cuda(),
    "Requires live NVIDIA Blackwell (sm_120a) GPU + ptxas",
)
class TestLiveRTX5090Autotuner(unittest.TestCase):
    def test_live_rtx5090_closed_loop_lut2_deltanet_full_attn_under_12mb_vram(self) -> None:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            tuner = ProfileGuidedCubinAutotuner(
                silicon_profile=PROFILE_RTX5090,
                state_dir=tmp_path,
                max_trials=10,
                vram_budget_bytes=DEFAULT_VRAM_BUDGET_BYTES,
            )
            try:
                # Round 1: moe_cold_lut2 -> real hlx_lut2bit_shfl_f16x2_gemv_f32
                prof_lut2 = _make_profile_decode_report(
                    {"moe_cold": 4500.0, "deltanet_step": 1200.0, "full_attn_qkv_rope_sdpa": 600.0}
                )
                r_lut2 = tuner.tune_from_profile(prof_lut2, max_trials=10, mode="cuda", seed=42)
                self.assertEqual(r_lut2.benchmark_mode, "cuda")
                self.assertEqual(r_lut2.kernel_family, "moe_cold_lut2")
                self.assertTrue(r_lut2.promoted)
                self.assertTrue(r_lut2.zero_spill)
                self.assertEqual(r_lut2.lmem_bytes, 0)
                self.assertLessEqual(r_lut2.max_abs_err, DEFAULT_PARITY_TOL)
                self.assertGreaterEqual(r_lut2.speedup_x, 1.15)
                self.assertLess(r_lut2.p_value, 0.05)
                self.assertLessEqual(r_lut2.trials_run, 10)

                # Round 2: deltanet -> real hlx_evo_deltanet_step_f32
                prof_dn = _make_profile_decode_report(
                    {"deltanet_step": 4200.0, "moe_cold": 400.0, "full_attn_qkv_rope_sdpa": 500.0}
                )
                r_dn = tuner.tune_from_profile(prof_dn, max_trials=10, mode="cuda", seed=42)
                self.assertEqual(r_dn.benchmark_mode, "cuda")
                self.assertEqual(r_dn.kernel_family, "deltanet")
                self.assertTrue(r_dn.promoted)
                self.assertTrue(r_dn.zero_spill)
                self.assertEqual(r_dn.lmem_bytes, 0)
                self.assertLessEqual(r_dn.max_abs_err, DEFAULT_PARITY_TOL)
                self.assertGreaterEqual(r_dn.speedup_x, 1.10)
                self.assertLess(r_dn.p_value, 0.05)

                # Round 3: full_attn -> real hlx_autotune_qk_score_f32
                prof_attn = _make_profile_decode_report(
                    {"full_attn_qkv_rope_sdpa": 3900.0, "deltanet_step": 200.0, "moe_cold": 200.0}
                )
                r_attn = tuner.tune_from_profile(prof_attn, max_trials=10, mode="cuda", seed=42)
                self.assertEqual(r_attn.benchmark_mode, "cuda")
                self.assertEqual(r_attn.kernel_family, "full_attn")
                self.assertTrue(r_attn.promoted)
                self.assertTrue(r_attn.zero_spill)
                self.assertEqual(r_attn.lmem_bytes, 0)
                self.assertLessEqual(r_attn.max_abs_err, DEFAULT_PARITY_TOL)
                self.assertGreaterEqual(r_attn.speedup_x, 1.15)
                self.assertLess(r_attn.p_value, 0.05)

                peak_vram_bytes = int(torch.cuda.max_memory_allocated())
                self.assertLess(
                    peak_vram_bytes,
                    DEFAULT_VRAM_BUDGET_BYTES,
                    f"Peak VRAM {peak_vram_bytes / (1024 * 1024):.2f} MB exceeded strict 12 MB budget!",
                )

                # Signed receipt round-trip verification
                receipt_file = tmp_path / "autotuner_receipts" / f"{PROFILE_RTX5090}.json"
                self.assertTrue(receipt_file.is_file())
                reloaded = ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090, state_dir=tmp_path)
                self.assertEqual(reloaded.get_active_config("moe_cold_lut2"), r_lut2.best_config)
                self.assertEqual(reloaded.get_active_config("deltanet"), r_dn.best_config)
                self.assertEqual(reloaded.get_active_config("full_attn"), r_attn.best_config)

                # Instant rollback verification
                rb = tuner.rollback("full_attn")
                self.assertTrue(rb.rolled_back)
                self.assertTrue(rb.restored_to_baseline)
                self.assertEqual(
                    tuner.get_active_config("full_attn"),
                    CubinKernelConfig.baseline_for_family("full_attn"),
                )

                # Tamper rejection on the real persisted receipt
                tampered = json.loads(receipt_file.read_text(encoding="utf-8"))
                tampered["payload"]["kernels_promoted"] = 999
                receipt_file.write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaises(AutotunerReceiptTamperError):
                    ProfileGuidedCubinAutotuner(silicon_profile=PROFILE_RTX5090, state_dir=tmp_path)
            finally:
                tuner.close()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
