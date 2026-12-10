"""Wave 39F Proof Tests: DGX Spark GB10 (`sm_121a`) Unified Overdrive & Predictive Thermal RC MPC.

Verifies:
  1. Zero-Copy Unified Pointer Plan (`0 B` H2D/D2H for PLE `248K x 40 x 128`, Prefix KV/DeltaNet,
     and `24 GiB` Media Specialists) + live PyTorch tensor pointer alias verification.
  2. LPDDR5X Traffic Minimizer composing Wave 38G `LagrangianBitBudgetSolver` + Wave 38C
     `BlackwellLUT2MoEHotConverter` (`dgx_spark_sm121a_lut2_ultra_bw`) + Wave 36A Blackwell
     2:4 Sparse FP8: `>= 2.5x` per-token LPDDR5X byte reduction (`<= 0.90 GB/tok` vs `~3.26 GB/tok`
     Uniform All-256 FP8) at `total_kl <= 1e-3`, with `>= 2.5x` bandwidth-roofline `tok/s` gain.
  3. Co-Residency Memory Guard: strictly enforces `121.7 GiB` usable unified RAM and `>= 12.0 GiB`
     OS safety margin (fail-closed OOM guard on both modeled and live `/proc/meminfo` pressure).
  4. Online Normalized RLS Thermal RC Identification (`< 10` samples convergence) + Predictive
     `H = 15s` RC MPC Controller over a realistic 5-minute continuous heavy Spark workload
     (prefill bursts + long decode + media job + ambient heat rise): peak temp strictly `<= 75.0 C`
     and `>= 15%` higher sustained average `tok/s` than naive reactive `73 C -> B=1` throttling!
  5. Validated `serve_compressed_5090.py --hardware-profile spark-gb10-max-speed` CLI & env profile
     (`TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas`) + tamper-evident SHA-256
     `SparkOverdriveReceipt` under `<state_dir>/spark_gb10_overdrive/`.
  6. Hygiene: strictly lazy `torch`/`triton` imports in fresh subprocess, strict LF (`CR=0`),
     and zero unregistered `HELIX_*` tokens.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from qwen_learning.spark_gb10_unified_overdrive import (
    DEFAULT_MAX_TOTAL_KL,
    DEFAULT_TARGET_ACTIVE_GB_PER_TOK,
    QWEN4_PLE_SHAPE,
    SPARK_ARCH,
    SPARK_DEFAULT_PTXAS_PATH,
    SPARK_HARDWARE_PROFILE,
    SPARK_MIN_OS_SAFETY_MARGIN_GIB,
    SPARK_THERMAL_CAP_C,
    SPARK_TREE_BUDGET_RUNGS,
    SPARK_USABLE_UNIFIED_RAM_GIB,
    SparkCoResidencyMemoryGuard,
    SparkGB10UnifiedOverdrive,
    SparkLPDDR5XTrafficMinimizer,
    SparkOOMGuardError,
    SparkOverdriveReceipt,
    SparkOverdriveReceiptStore,
    SparkPlanInfeasibleError,
    SparkReceiptTamperError,
    SparkThermalMPCController,
    SparkThermalRCPlant,
    SparkThermalViolationError,
    ThermalSample,
    ThermalWorkloadContext,
    build_spark_serve_profile,
    build_zero_copy_unified_pointer_plan,
    poll_nvidia_smi_telemetry,
    simulate_spark_thermal_workload,
    verify_spark_overdrive_receipt,
    verify_zero_copy_tensor_alias,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "spark_gb10_unified_overdrive.py"
TEST_PATH = Path(__file__).resolve()


def _rehash_receipt(raw: dict) -> dict:
    """Helper to forge a valid SHA-256 over a modified receipt payload for semantic guard tests."""
    unsigned = {k: v for k, v in raw.items() if k != "receipt_sha256"}
    blob = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    out = dict(unsigned)
    out["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    return out


class LazyImportAndHygieneTests(unittest.TestCase):
    def test_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.spark_gb10_unified_overdrive as m; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('OK', m.SPARK_ARCH, m.SPARK_USABLE_UNIFIED_RAM_GIB)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh subprocess lazy-import check failed:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}",
        )
        self.assertIn("OK sm_121a 121.7", proc.stdout)

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw_bytes = path.read_bytes()
            self.assertEqual(
                raw_bytes.count(b"\r"),
                0,
                f"CR byte found in {path.name}; strict LF (CR=0) required",
            )
        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(
            tokens,
            [],
            f"Unexpected HELIX_* tokens found in {MODULE_PATH.name}: {tokens}",
        )


class ZeroCopyUnifiedPointerPlanTests(unittest.TestCase):
    def test_zero_copy_plan_eliminates_all_h2d_d2h_transfers(self) -> None:
        zc = build_zero_copy_unified_pointer_plan()
        self.assertEqual(zc.arch, SPARK_ARCH)
        self.assertTrue(zc.coherent_c2c_fabric)
        self.assertTrue(zc.unified_pointer_aliasing)
        self.assertEqual(zc.ple_shape, QWEN4_PLE_SHAPE)
        self.assertEqual(zc.ple_shape, (248_320, 40, 128))
        self.assertEqual(zc.total_h2d_copy_bytes, 0)
        self.assertEqual(zc.total_d2h_copy_bytes, 0)
        self.assertEqual(zc.total_copy_overhead_bytes, 0)

        regions = zc.region_map
        self.assertEqual(
            set(regions.keys()),
            {"ple_embedding_table", "prefix_kv_deltanet_cache", "media_specialists_pool"},
        )
        ple = regions["ple_embedding_table"]
        self.assertEqual(ple.resident_bytes, 248_320 * 40 * 128 * 2)
        self.assertEqual(ple.total_copy_overhead_bytes, 0)

        media = regions["media_specialists_pool"]
        self.assertAlmostEqual(media.resident_gib, 24.0, places=4)
        self.assertEqual(media.total_copy_overhead_bytes, 0)
        self.assertGreaterEqual(zc.total_discrete_pcie_avoided_bytes, int(60 * (1024 ** 3)))

    def test_verify_zero_copy_tensor_alias_live_torch(self) -> None:
        import torch  # noqa: PLC0415

        t = torch.randn(32, 128, dtype=torch.float32)
        info = verify_zero_copy_tensor_alias(t)
        self.assertTrue(info["zero_copy_verified"])
        self.assertEqual(info["copy_overhead_bytes"], 0)
        self.assertEqual(info["source_data_ptr"], info["alias_data_ptr"])


class CoResidencyMemoryGuardTests(unittest.TestCase):
    def test_rejects_os_margin_below_12_gib_and_total_above_128_gib(self) -> None:
        with self.assertRaises(ValueError):
            SparkCoResidencyMemoryGuard(os_safety_margin_gib=11.9)
        with self.assertRaises(ValueError):
            SparkCoResidencyMemoryGuard(total_usable_gib=129.0)

    def test_fail_closed_oom_guard_on_modeled_and_live_meminfo_pressure(self) -> None:
        guard = SparkCoResidencyMemoryGuard(
            total_usable_gib=SPARK_USABLE_UNIFIED_RAM_GIB,
            os_safety_margin_gib=SPARK_MIN_OS_SAFETY_MARGIN_GIB,
        )
        self.assertAlmostEqual(guard.total_usable_gib, 121.7, places=4)
        self.assertAlmostEqual(guard.allocatable_ceiling_gib, 109.7, places=4)

        # Standard Overdrive co-residency layout fits comfortably with massive OS headroom
        guard.configure_standard_spark_layout(
            qwen4_backbone_gib=16.0,
            ple_unified_gib=2.37,
            runtime_scratch_gib=6.0,
            kv_pyramid_10b_gib=12.0,
            media_specialists_gib=24.0,
            live_mem_available_gib=118.0,
        )
        snap = guard.snapshot()
        self.assertTrue(snap["oom_safe"])
        self.assertAlmostEqual(snap["total_reserved_gib"], 60.37, places=2)
        self.assertGreaterEqual(snap["effective_os_margin_gib"], 60.0)

        # Attempting to allocate an extra 50 GiB pushes reserved to 110.37 GiB (> 109.7 ceiling) -> FAIL-CLOSED!
        dec = guard.evaluate_admission("huge_extra_model", 50.0, live_mem_available_gib=115.0)
        self.assertFalse(dec.admitted)
        self.assertEqual(dec.oom_risk_level, "critical_rejected")
        self.assertIn("media_specialists", dec.recommended_evictions)
        self.assertNotIn("qwen4_backbone", dec.recommended_evictions)
        with self.assertRaises(SparkOOMGuardError):
            guard.reserve("huge_extra_model", 50.0, live_mem_available_gib=115.0)

        # Even if modeled headroom has room, live `/proc/meminfo` showing only 14 GiB MemAvailable
        # MUST reject a 4 GiB new allocation (14 - 4 = 10 < 12 GiB OS safety margin!)
        live_dec = guard.evaluate_admission("burst_job", 4.0, live_mem_available_gib=14.0)
        self.assertFalse(live_dec.admitted)
        self.assertIn("live_meminfo_oom_guard_rejected", live_dec.reason)
        with self.assertRaises(SparkOOMGuardError):
            guard.reserve("burst_job", 4.0, live_mem_available_gib=14.0)

    def test_live_meminfo_provider_exception_fails_closed(self) -> None:
        def _broken_meminfo() -> dict[str, float]:
            raise OSError("simulated /proc/meminfo read error")

        guard = SparkCoResidencyMemoryGuard(
            os_safety_margin_gib=12.0,
            meminfo_provider=_broken_meminfo,
        )
        dec = guard.evaluate_admission("media_specialists", 24.0)
        self.assertFalse(dec.admitted)
        self.assertEqual(dec.live_mem_available_gib, 0.0)


class LPDDR5XTrafficMinimizerTests(unittest.TestCase):
    def test_bit_optimal_plan_achieves_ge_2_5x_lpddr5x_reduction_under_kl_1e_3(self) -> None:
        minimizer = SparkLPDDR5XTrafficMinimizer(max_total_kl=DEFAULT_MAX_TOTAL_KL)
        plan = minimizer.solve_plan()

        # Exact Wave 38G + Wave 38C + Wave 36A composition checks
        self.assertEqual(plan.arch, SPARK_ARCH)
        self.assertEqual(plan.lut2_hotconvert_profile, "dgx_spark_sm121a_lut2_ultra_bw")
        self.assertEqual(plan.sparse_24_blueprint, "spark_sm121a")
        self.assertEqual(plan.num_layers, 40)
        self.assertEqual(len(plan.slices), 120)
        self.assertTrue(plan.optimality_certified)

        # Strict Zero-IQ-Loss guarantee: total_kl <= 1e-3!
        self.assertTrue(plan.kl_feasible)
        self.assertLessEqual(plan.total_kl, 1e-3 + 1e-12)

        # Uses Wave 38C LUT2 (stage1 + stage2) AND Wave 36A 2:4 Sparse FP8
        self.assertGreater(plan.mode_counts.get("lut2_stage1", 0), 40)
        self.assertGreater(plan.mode_counts.get("fp8_sparse_2_4", 0), 5)

        # LPDDR5X active bytes/token: <= 0.90 GB/tok and >= 2.5x reduction vs Uniform FP8!
        self.assertLessEqual(
            plan.active_gb_per_tok,
            DEFAULT_TARGET_ACTIVE_GB_PER_TOK,
            f"Expected <= 0.90 GB/tok, got {plan.active_gb_per_tok:.4f} GB/tok",
        )
        self.assertGreaterEqual(plan.traffic.layers_40_reduction_ratio, 2.5)
        self.assertGreaterEqual(plan.traffic.total_reduction_ratio, 3.5)
        self.assertGreaterEqual(plan.traffic.reduction_vs_fp8_lmhead_ratio, 3.0)

        # Bandwidth-roofline tok/s speedup >= 2.5x vs Uniform All-256 FP8 on Spark 273 GB/s!
        self.assertGreaterEqual(plan.layers_40_roofline_speedup_ratio, 2.5)
        self.assertGreaterEqual(plan.roofline_speedup_ratio, 3.0)

        # Zero-copy unified pointers & 121.7 GiB OOM guard strictly satisfied!
        self.assertEqual(plan.zero_copy_plan.total_copy_overhead_bytes, 0)
        self.assertTrue(plan.oom_safe)
        self.assertGreaterEqual(
            plan.co_residency_snapshot["effective_os_margin_gib"],
            SPARK_MIN_OS_SAFETY_MARGIN_GIB,
        )
        self.assertLess(plan.resident_model_gib, plan.uniform_fp8_resident_gib)

    def test_thermal_and_infeasible_kl_guards_fail_closed(self) -> None:
        minimizer = SparkLPDDR5XTrafficMinimizer()
        with self.assertRaises(SparkThermalViolationError):
            minimizer.solve_plan(temp_c=75.5)
        with self.assertRaises(SparkPlanInfeasibleError):
            minimizer.solve_plan(max_total_kl=1e-9)

    def test_live_wave38c_and_wave36a_hooks_compose_cleanly_on_real_tensors(self) -> None:
        import torch  # noqa: PLC0415

        # 1. Wave 38C BlackwellLUT2MoEHotConverter with dgx_spark_sm121a_lut2_ultra_bw
        conv = SparkLPDDR5XTrafficMinimizer.build_spark_lut2_hotconverter(batch_size=2)
        self.assertEqual(conv.profile.profile_name, "dgx_spark_sm121a_lut2_ultra_bw")
        self.assertEqual(conv.profile.arch, "sm_121a")
        self.assertEqual(conv.profile.hbm_bandwidth_gb_s, 273.0)

        g = torch.Generator().manual_seed(3906)
        w_up = torch.randn(2, 32, 64, generator=g, dtype=torch.float32) * 0.1
        w_down = torch.randn(2, 64, 32, generator=g, dtype=torch.float32) * 0.1
        w_gate = torch.randn(2, 32, 64, generator=g, dtype=torch.float32) * 0.1
        x_cal = torch.randn(48, 64, generator=g, dtype=torch.float32)
        x_val = torch.randn(24, 64, generator=g, dtype=torch.float32)
        converted = conv.convert_expert_bank(
            w_up,
            w_down,
            w_gate,
            layer_idx=12,
            activations=x_cal,
            val_activations=x_val,
            use_cache=False,
            save_cache=False,
        )
        self.assertEqual(converted.layer_idx, 12)
        self.assertEqual(converted.silicon_profile, "dgx_spark_sm121a_lut2_ultra_bw")
        self.assertEqual(len(converted.receipts), 2)
        for rec in converted.receipts.values():
            self.assertTrue(rec.passed_iq_gate)
            self.assertGreaterEqual(rec.final_min_oos_cos, 0.992)

        # 2. Wave 36A Blackwell 2:4 Sparse FP8 with OBC Hessian recovery on a synthetic dense layer
        w = torch.randn(32, 64, generator=g, dtype=torch.float32) * 0.1
        # Make half the columns smaller so 2:4 sparsity clears >= 0.995 OOS cosine cleanly
        w[:, 2::4] *= 0.05
        w[:, 3::4] *= 0.05
        x_sp = torch.randn(96, 64, generator=g, dtype=torch.float32)
        sp_res = SparkLPDDR5XTrafficMinimizer.apply_spark_24_sparse_fp8_gate(
            w, x_sp, min_oos_cosine=0.995
        )
        self.assertTrue(sp_res.accepted)
        self.assertGreaterEqual(sp_res.oos_cosine, 0.995)


class ThermalRLSAndMPCProofTests(unittest.TestCase):
    def test_online_rls_adapts_to_unknown_rc_parameters_in_under_10_samples(self) -> None:
        # True Spark plant differs markedly from the controller's initial prior!
        true_r, true_c, true_amb = 0.44, 128.0, 27.5
        plant = SparkThermalRCPlant(
            r_th_c_per_w=true_r,
            c_th_j_per_c=true_c,
            t_amb_c=true_amb,
            initial_temp_c=50.0,
        )
        mpc = SparkThermalMPCController(
            prior_r_th_c_per_w=0.30,
            prior_c_th_j_per_c=210.0,
            prior_t_amb_c=22.0,
            rls_forgetting_factor=0.96,
            rls_init_cov=60.0,
        )
        # Rich excitation sequence over 8 transitions (< 10 samples!)
        powers = (120.0, 64.0, 138.0, 78.0, 125.0, 66.0, 110.0, 82.0, 130.0)
        rc = mpc.observe(plant.temp_c, powers[0], dt_s=1.0)
        for p_prev, p_next in zip(powers[:-1], powers[1:]):
            t_next = plant.step(p_prev, dt_s=1.0)
            rc = mpc.observe(t_next, p_next, dt_s=1.0)

        self.assertLess(rc.rls_samples, 10)
        self.assertEqual(rc.rls_samples, 8)
        self.assertLess(
            abs(rc.r_th_c_per_w - true_r) / true_r,
            0.06,
            f"R_th failed to adapt in 8 samples: est={rc.r_th_c_per_w:.4f} vs true={true_r}",
        )
        self.assertLess(
            abs(rc.c_th_j_per_c - true_c) / true_c,
            0.06,
            f"C_th failed to adapt in 8 samples: est={rc.c_th_j_per_c:.2f} vs true={true_c}",
        )
        self.assertLess(
            abs(rc.t_amb_c - true_amb),
            1.5,
            f"T_amb failed to adapt in 8 samples: est={rc.t_amb_c:.2f} vs true={true_amb}",
        )

    def test_5min_continuous_heavy_workload_mpc_beats_reactive_and_never_crosses_75c(self) -> None:
        summary = simulate_spark_thermal_workload(
            duration_seconds=300,
            dt_seconds=1.0,
            true_r_th=0.42,
            true_c_th=135.0,
            initial_temp_c=54.0,
            ambient_start_c=26.0,
            ambient_end_c=31.5,
            prior_r_th=0.34,
            prior_c_th=185.0,
            prior_t_amb=24.0,
            thermal_cap_c=SPARK_THERMAL_CAP_C,
            reactive_throttle_c=73.0,
            reactive_resume_c=69.5,
        )

        # 1. Peak temperature STRICTLY <= 75.0 C across entire 5-minute workload!
        self.assertLessEqual(
            summary.mpc_peak_temp_c,
            75.0,
            f"MPC breached 75.0 C ceiling: peak={summary.mpc_peak_temp_c:.3f} C",
        )
        self.assertEqual(summary.mpc_violations_above_cap, 0)

        # 2. Sustained average tok/s >= 15% higher than naive reactive 73 C -> B=1 step throttling!
        self.assertGreaterEqual(
            summary.tok_s_gain_pct,
            15.0,
            f"Expected >= 15% sustained tok/s gain over reactive, got +{summary.tok_s_gain_pct:.2f}% "
            f"(MPC={summary.mpc_avg_tok_s:.2f} vs Reactive={summary.reactive_avg_tok_s:.2f})",
        )
        self.assertGreater(summary.mpc_avg_tok_s, summary.reactive_avg_tok_s)

        # 3. Zero reactive B=16 -> B=1 sawtooth cliff drops under MPC!
        self.assertEqual(summary.mpc_b1_cliff_drops, 0)
        self.assertGreaterEqual(summary.reactive_b1_cliff_drops, 3)

        # 4. Every selected tree budget belongs to valid rungs {16, 12, 8, 4, 1}
        self.assertTrue(set(summary.mpc_budgets).issubset(set(SPARK_TREE_BUDGET_RUNGS)))
        # Uses intermediate smooth rungs (12 / 8) instead of binary 16 <-> 1 bang-bang
        self.assertTrue(any(b in (12, 8) for b in summary.mpc_budgets))

    def test_hot_chassis_stress_workload_still_stays_strictly_below_75c(self) -> None:
        summary = simulate_spark_thermal_workload(
            duration_seconds=300,
            dt_seconds=1.0,
            true_r_th=0.45,
            true_c_th=120.0,
            initial_temp_c=66.0,
            ambient_start_c=28.0,
            ambient_end_c=33.5,
            prior_r_th=0.35,
            prior_c_th=180.0,
            prior_t_amb=24.0,
        )
        self.assertLessEqual(summary.mpc_peak_temp_c, 75.0)
        self.assertEqual(summary.mpc_violations_above_cap, 0)
        self.assertGreaterEqual(summary.tok_s_gain_pct, 15.0)

    def test_idle_distill_and_media_gating_and_telemetry_fail_closed(self) -> None:
        guard = SparkCoResidencyMemoryGuard(
            total_usable_gib=SPARK_USABLE_UNIFIED_RAM_GIB,
            os_safety_margin_gib=12.0,
        )
        # Fill 95 GiB so adding 24 GiB media would breach 109.7 GiB ceiling!
        guard.reserve("qwen4_backbone", 95.0)

        samples = iter(
            [
                ThermalSample(timestamp_s=100.0, temp_c=62.0, power_w=None, gpu_util_pct=40.0),
                ThermalSample(timestamp_s=101.0, temp_c=62.2, power_w=None, gpu_util_pct=5.0),
                None,  # Simulate telemetry outage -> fail-closed!
            ]
        )
        mpc = SparkThermalMPCController(
            memory_guard=guard,
            telemetry_provider=lambda: next(samples, None),
        )

        # Tick 1: foreground decode active + media requested + idle distill requested
        # -> idle_distill MUST be False (0 foreground overlap!), media MUST be False (OOM guard!)
        a1 = mpc.poll_and_step(
            workload=ThermalWorkloadContext(
                decode_active=True,
                media_job_requested=True,
                media_requested_gib=24.0,
                idle_distill_requested=True,
            )
        )
        self.assertFalse(a1.idle_distill_allowed)
        self.assertFalse(a1.media_coresident_allowed)
        self.assertFalse(a1.fail_closed_triggered)

        # Tick 2: idle (decode_active=False) & cool (62.2 C <= 71.5 C) -> idle_distill allowed!
        a2 = mpc.poll_and_step(
            workload=ThermalWorkloadContext(
                decode_active=False,
                idle_distill_requested=True,
            )
        )
        self.assertTrue(a2.idle_distill_allowed)

        # Tick 3: telemetry unavailable -> strict fail-closed to B=1, mode="none", media/distill False!
        a3 = mpc.poll_and_step(
            workload=ThermalWorkloadContext(
                decode_active=True,
                media_job_requested=True,
                idle_distill_requested=True,
            )
        )
        self.assertTrue(a3.fail_closed_triggered)
        self.assertEqual(a3.tree_budget, 1)
        self.assertEqual(a3.active_spec_mode, "none")
        self.assertFalse(a3.media_coresident_allowed)
        self.assertFalse(a3.idle_distill_allowed)

    def test_poll_nvidia_smi_telemetry_parses_numeric_and_na_power(self) -> None:
        cp_num = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="68, 94.50, 87\n", stderr=""
        )
        with mock.patch("subprocess.run", return_value=cp_num):
            s1 = poll_nvidia_smi_telemetry()
        self.assertIsNotNone(s1)
        assert s1 is not None
        self.assertAlmostEqual(s1.temp_c, 68.0)
        self.assertAlmostEqual(s1.power_w or 0.0, 94.5)
        self.assertAlmostEqual(s1.gpu_util_pct or 0.0, 87.0)

        # GB10 ARM64 sometimes reports [N/A] for power.draw -> power_w=None, temp_c preserved!
        cp_na = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=0, stdout="71, [N/A], 92\n", stderr=""
        )
        with mock.patch("subprocess.run", return_value=cp_na):
            s2 = poll_nvidia_smi_telemetry()
        self.assertIsNotNone(s2)
        assert s2 is not None
        self.assertAlmostEqual(s2.temp_c, 71.0)
        self.assertIsNone(s2.power_w)

        cp_fail = subprocess.CompletedProcess(
            args=["nvidia-smi"], returncode=1, stdout="", stderr="no gpu"
        )
        with mock.patch("subprocess.run", return_value=cp_fail):
            self.assertIsNone(poll_nvidia_smi_telemetry())


class ServeProfileAndReceiptTests(unittest.TestCase):
    def test_build_spark_serve_profile_and_validate_against_real_server_parser(self) -> None:
        with tempfile.TemporaryDirectory(prefix="spark-gb10-od-") as tmp:
            state_dir = Path(tmp) / "state"
            model_dir = Path(tmp) / "Qwen4-35B-A3B-Overdrive"

            prof = build_spark_serve_profile(
                model_dir=model_dir,
                state_dir=state_dir,
                host="127.0.0.1",
                port=8000,
                kv_tier="10b",
                conformal_topk_alpha=0.005,
                persist_receipt=True,
            )
            self.assertEqual(prof.hardware_profile, SPARK_HARDWARE_PROFILE)
            self.assertEqual(prof.arch, SPARK_ARCH)
            self.assertEqual(prof.env_vars["TRITON_PTXAS_PATH"], SPARK_DEFAULT_PTXAS_PATH)
            self.assertEqual(prof.env_vars["TORCH_CUDA_ARCH_LIST"], "12.1a")
            self.assertEqual(prof.env_vars["MALLOC_ARENA_MAX"], "2")
            self.assertIn("--hardware-profile", prof.cli_flags)
            self.assertIn("spark-gb10-max-speed", prof.cli_flags)
            self.assertIn("--cold-lut2", prof.cli_flags)
            self.assertIn("--iq-evolver", prof.cli_flags)
            self.assertIn("TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas", prof.shell_command)

            # Cross-validate emitted flags directly against scripts/serve_compressed_5090.py's ArgumentParser!
            from scripts import serve_compressed_5090  # noqa: PLC0415

            parsed = serve_compressed_5090.build_arg_parser().parse_args(list(prof.cli_flags))
            self.assertEqual(parsed.hardware_profile, "spark-gb10-max-speed")
            self.assertEqual(parsed.kv_tier, "10b")
            self.assertEqual(parsed.cold_lut2, "on")
            self.assertEqual(parsed.iq_evolver, "on")
            self.assertEqual(parsed.tree_budget, prof.tree_budget)

            # Verify persisted SHA-256 receipt under <state_dir>/spark_gb10_overdrive/
            store = SparkOverdriveReceiptStore(state_dir)
            self.assertEqual(
                store.receipt_path,
                state_dir / "spark_gb10_overdrive" / "overdrive_receipt.json",
            )
            self.assertTrue(store.receipt_path.is_file())
            rec = store.load()
            self.assertEqual(rec.arch, SPARK_ARCH)
            self.assertEqual(rec.zero_copy_overhead_bytes, 0)
            self.assertLessEqual(rec.total_kl, 1e-3)
            self.assertLessEqual(rec.active_gb_per_tok, 0.90)
            self.assertGreaterEqual(rec.os_safety_margin_gib, 12.0)

    def test_receipt_tamper_detection_and_semantic_invariants_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="spark-gb10-tamper-") as tmp:
            state_dir = Path(tmp) / "state"
            model_dir = Path(tmp) / "model"
            overdrive = SparkGB10UnifiedOverdrive()
            overdrive.build_bit_optimal_plan()
            overdrive.step_thermal_mpc(64.0, dt_s=1.0)
            rec1, path1 = overdrive.emit_and_save_receipt(state_dir, model_dir=model_dir)
            # Hash-chain second receipt to first
            rec2, _ = overdrive.emit_and_save_receipt(state_dir, model_dir=model_dir)
            self.assertEqual(rec2.parent_receipt_sha256, rec1.receipt_sha256)

            raw = json.loads(path1.read_text(encoding="utf-8"))

            # 1. Raw byte tamper without rehashing -> SHA-256 mismatch
            tampered_hash = dict(raw)
            tampered_hash["active_gb_per_tok"] = 0.01
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(tampered_hash)

            # 2. Forged SHA-256 violating OS safety margin < 12.0 GiB -> rejected fail-closed!
            forged_oom = _rehash_receipt({**raw, "os_safety_margin_gib": 8.0})
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(forged_oom)

            # 3. Forged SHA-256 violating thermal cap > 75.0 C -> rejected fail-closed!
            forged_therm = _rehash_receipt({**raw, "thermal_cap_c": 82.0})
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(forged_therm)

            # 4. Forged SHA-256 violating KL > max_total_kl -> rejected fail-closed!
            forged_kl = _rehash_receipt({**raw, "total_kl": 0.05})
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(forged_kl)

            # 5. Forged SHA-256 violating zero-copy overhead != 0 -> rejected fail-closed!
            forged_zc = _rehash_receipt({**raw, "zero_copy_overhead_bytes": 4096})
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(forged_zc)

            # 6. NaN JSON constant on disk -> rejected fail-closed!
            bad_path = Path(tmp) / "bad_nan.json"
            bad_path.write_text(
                path1.read_text(encoding="utf-8").replace(
                    f'"thermal_cap_c": {raw["thermal_cap_c"]}', '"thermal_cap_c": NaN'
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SparkReceiptTamperError):
                verify_spark_overdrive_receipt(bad_path)

    def test_end_to_end_unified_overdrive_facade_and_health_telemetry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="spark-gb10-e2e-") as tmp:
            state_dir = Path(tmp) / "state"
            model_dir = Path(tmp) / "qwen4"
            engine = SparkGB10UnifiedOverdrive()
            plan = engine.build_bit_optimal_plan()
            self.assertLessEqual(plan.active_gb_per_tok, 0.90)
            self.assertLessEqual(plan.total_kl, 1e-3)

            act = engine.step_thermal_mpc(
                67.0,
                dt_s=1.0,
                workload=ThermalWorkloadContext(decode_active=True, media_job_requested=True),
            )
            self.assertIn(act.tree_budget, SPARK_TREE_BUDGET_RUNGS)
            self.assertLessEqual(act.predicted_peak_temp_c, 75.0)

            media_dec = engine.check_media_admission(24.0)
            self.assertTrue(media_dec.admitted)

            prof = engine.build_serve_profile(
                model_dir=model_dir,
                state_dir=state_dir,
                persist_receipt=True,
            )
            self.assertEqual(prof.tree_budget, act.tree_budget)

            snap = engine.telemetry_snapshot()
            encoded = json.dumps(snap, allow_nan=False)
            self.assertIn("spark-gb10-max-speed", encoded)
            self.assertIn("dgx_spark_sm121a_lut2_ultra_bw", encoded)

    def test_serve_profile_rejects_unsafe_inputs_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            build_spark_serve_profile(model_dir="/models/qwen4\nrm -rf /")
        with self.assertRaises(ValueError):
            build_spark_serve_profile(model_dir="/models/qwen4", host="127.0.0.1; id")
        with self.assertRaises(ValueError):
            build_spark_serve_profile(model_dir="/models/qwen4", port=99999)
        with self.assertRaises(ValueError):
            build_spark_serve_profile(model_dir="/models/qwen4", tree_budget=7)
        with self.assertRaises(ValueError):
            build_spark_serve_profile(model_dir="/models/qwen4", persist_receipt=True)


if __name__ == "__main__":
    unittest.main()
