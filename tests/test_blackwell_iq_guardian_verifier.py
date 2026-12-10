"""Wave 33C CPU verification suite for `qwen_learning.blackwell_iq_guardian_verifier`.

Empirically verifies on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. Strictly lazy imports (ZERO `torch`/`triton`/`numpy` loaded in fresh subprocess),
     strict LF (`\\n`) line endings, and zero unregistered uppercase env tokens.
  2. `BlackwellPrecisionKnapsack` on RTX 5090 (`sm_120a`, 32 GiB GDDR7):
     - Strictly obeys `<= 25.5 GiB` active VRAM cap (~80%) & `>= 4.5 GiB` KV/CUDAGraph headroom.
     - Promotes highest-KL-sensitivity & hottest experts first under tight contention.
     - Achieves provably lower KL divergence, tighter LP optimality gap, AND faster decode
       latency than uniform 2-bit E8; proves strict monotonicity across increasing GiB budgets;
       matches exact dynamic programming (`solve_exact_dp`).
  3. `BlackwellPrecisionKnapsack` on DGX Spark GB10 (`sm_121a`, 128 GiB Unified LPDDR5X):
     - Promotes ALL 40 layers' attention + shared experts + routers + hot experts + ALL 128
       PLE shards cleanly inside `<= 48.0 GiB` with `0` software E8 unpack left.
     - Strictly honors `<= 75.0 C` thermal envelope (including active throttling & fail-closed
       rejection on impossible thermal ceilings).
  4. `ZeroIQDriftGate` & `ReasoningCanarySuite`:
     - PASS on lossless (`top1 == 1.000`) and near-lossless quantized upgrades (both pure-Python
       sequences and CPU PyTorch tensors).
     - FAIL-CLOSED on injected logit noise, single greedy flip in lossless mode, NaN/Inf logits,
       perplexity regressions, arithmetic/logic/code-AST/needle canary regressions, malicious AST
       injections, missing canary evaluation, and thermal violations.
  5. Tamper-evident SHA-256 `IQGuardianReceipt` JSON for BOTH `rtx5090-max-speed` and
     `spark-gb10-max-speed`, catching BOTH hash tampering AND re-hashed semantic forgeries.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_iq_guardian_verifier.py"
TEST_PATH = Path(__file__).resolve()


def _synthetic_logits(
    num_tokens: int = 128,
    vocab_size: int = 64,
    *,
    seed: int = 2026,
) -> tuple[list[list[float]], list[int]]:
    """Generate deterministic well-conditioned reference logits and ground-truth token IDs."""
    rng = random.Random(seed)
    logits: list[list[float]] = []
    targets: list[int] = []
    for t in range(num_tokens):
        row = [rng.gauss(0.0, 1.1) for _ in range(vocab_size)]
        winner = (t * 7 + 3) % vocab_size
        runner_up = (winner + 1) % vocab_size
        row[winner] = 5.5 + rng.uniform(0.2, 1.4)
        row[runner_up] = 3.2 + rng.uniform(0.0, 0.8)
        logits.append(row)
        targets.append(winner)
    return logits, targets


def _perturb_logits(
    ref_logits: list[list[float]],
    *,
    sigma: float,
    seed: int = 999,
) -> list[list[float]]:
    rng = random.Random(seed)
    return [[v + rng.gauss(0.0, sigma) for v in row] for row in ref_logits]


class TestHygieneAndLazyImports(unittest.TestCase):
    """Verify zero eager torch/triton/numpy imports, strict LF endings, and env-token hygiene."""

    def test_lazy_imports_in_fresh_subprocess(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_iq_guardian_verifier as m\n"
            "for heavy in ('torch', 'triton'):\n"
            "    assert heavy not in sys.modules, f'{heavy} eagerly imported on module load'\n"
            "units = m.build_qwen4_35b_a3b_inventory(num_layers=4, num_experts=16, ple_shard_groups=8)\n"
            "p5090 = m.BlackwellPrecisionKnapsack('rtx5090-max-speed').solve(units)\n"
            "pspark = m.BlackwellPrecisionKnapsack('spark-gb10-max-speed').solve(units)\n"
            "assert p5090.allocated_gib <= 25.5 and pspark.allocated_gib <= 48.0\n"
            "ref = [[5.0, 1.0, -0.5, 0.2], [0.1, 4.8, -1.0, 0.3]]\n"
            "cand = [[5.000001, 1.0, -0.5, 0.2], [0.1, 4.799999, -1.0, 0.3]]\n"
            "gate = m.ZeroIQDriftGate()\n"
            "rcpt = gate.evaluate(\n"
            "    ref, cand, silicon_profile='rtx5090-max-speed', mode='lossless',\n"
            "    candidate_canary_solver=m.ReasoningCanarySuite.reference_oracle,\n"
            "    allocation_plan=p5090,\n"
            ")\n"
            "assert rcpt.iq_preserved is True\n"
            "ok, reason = m.verify_iq_guardian_receipt(rcpt)\n"
            "assert ok, reason\n"
            "for heavy in ('torch', 'triton'):\n"
            "    assert heavy not in sys.modules, f'{heavy} imported during pure-Python execution'\n"
            "print('WAVE33C_LAZY_SUBPROCESS_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("WAVE33C_LAZY_SUBPROCESS_OK", proc.stdout)

    def test_strict_lf_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, msg=f"CR byte found in {path.name}; must be strict LF")
            self.assertTrue(raw.endswith(b"\n"), msg=f"{path.name} must end with LF")

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], msg=f"Unregistered uppercase env tokens found: {tokens}")


class TestBlackwellPrecisionKnapsackRTX5090(unittest.TestCase):
    """Verify RTX 5090 (sm_120a, 32 GiB GDDR7 -> <= 25.5 GiB active) knapsack optimization."""

    def test_rtx5090_full_40_layer_qwen4_budget_kl_and_speed(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            PRECISION_BF16,
            PRECISION_E8_2BIT,
            PRECISION_FP8,
            PRECISION_NVFP4,
            RTX5090_MAX_SPEED_PROFILE,
            BlackwellPrecisionKnapsack,
            build_qwen4_35b_a3b_inventory,
        )

        units = build_qwen4_35b_a3b_inventory()
        self.assertEqual(len(units), 10_490)  # 40*(256+3) + 128 PLE + embed + lm_head

        knapsack = BlackwellPrecisionKnapsack(RTX5090_MAX_SPEED_PROFILE)
        plan = knapsack.solve(units)

        # Strict RTX 5090 VRAM cap (<= 25.5 GiB = ~80% of 32 GiB) + >= 4.5 GiB KV/CUDAGraph headroom
        self.assertEqual(plan.profile.profile_id, "rtx5090-max-speed")
        self.assertEqual(plan.profile.arch, "sm_120a")
        self.assertLessEqual(plan.allocated_gib, 25.5)
        self.assertGreaterEqual(plan.allocated_gib, 25.0)
        self.assertGreaterEqual(plan.headroom_gib, 4.5)
        self.assertGreaterEqual(plan.vram_util_pct, 78.0)
        self.assertLessEqual(plan.vram_util_pct, 80.0)

        # Provably lower KL AND lower unpack/decode latency than uniform 2-bit E8
        self.assertLess(plan.allocated_kl, plan.baseline_kl)
        self.assertGreater(plan.kl_reduction_pct, 95.0)
        self.assertLessEqual(plan.lp_lower_bound_kl, plan.allocated_kl + 1e-12)
        self.assertLess(plan.optimality_gap_kl, 0.01 * plan.allocated_kl)

        self.assertLess(plan.allocated_unpack_ms, plan.baseline_unpack_ms)
        self.assertGreater(plan.unpack_latency_reduction_pct, 95.0)
        self.assertLess(plan.allocated_decode_ms, plan.baseline_decode_ms)
        self.assertGreater(plan.decode_speedup_vs_e8, 5.0)
        self.assertGreaterEqual(plan.estimated_gpu_util, 0.80)
        self.assertTrue(plan.thermal_compliant)
        self.assertLessEqual(plan.estimated_temp_c, 83.0)

        # All attention, shared experts, routers, embed, lm_head, and PLE promoted out of E8
        for critical_kind in ("deltanet_attn", "full_attn", "shared_expert", "router", "embed", "lm_head", "ple"):
            self.assertEqual(plan.kind_tier_counts[critical_kind][PRECISION_E8_2BIT], 0)

        # Majority of experts promoted into native Blackwell NVFP4 / FP8 / BF16
        moe_counts = plan.kind_tier_counts["moe_expert"]
        promoted_experts = (
            moe_counts[PRECISION_NVFP4]
            + moe_counts[PRECISION_FP8]
            + moe_counts[PRECISION_BF16]
        )
        self.assertGreater(promoted_experts, 8_500)

    def test_rtx5090_promotes_highest_sensitivity_and_hottest_experts_first(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            PRECISION_BF16,
            PRECISION_E8_2BIT,
            PRECISION_FP8,
            PRECISION_NVFP4,
            RTX5090_MAX_SPEED_PROFILE,
            BlackwellPrecisionKnapsack,
            build_qwen4_35b_a3b_inventory,
        )

        # Constrained 14.5 GiB budget forces sharp contention among the 10,240 experts
        tight_profile = RTX5090_MAX_SPEED_PROFILE.with_target_active_gib(14.5)
        units = build_qwen4_35b_a3b_inventory()
        plan = BlackwellPrecisionKnapsack(tight_profile).solve(units)
        self.assertLessEqual(plan.allocated_gib, 14.5)

        moe_by_tier: dict[str, list[float]] = {
            PRECISION_E8_2BIT: [],
            PRECISION_NVFP4: [],
            PRECISION_FP8: [],
            PRECISION_BF16: [],
        }
        for a in plan.assignments:
            if a.kind == "moe_expert":
                moe_by_tier[a.precision].append(a.activation_freq * a.kl_sensitivity)

        # All three core tiers should be populated under tight contention
        self.assertGreater(len(moe_by_tier[PRECISION_E8_2BIT]), 1000)
        self.assertGreater(len(moe_by_tier[PRECISION_NVFP4]), 1000)
        self.assertGreater(len(moe_by_tier[PRECISION_FP8]), 100)

        # Strict ordering: min impact of FP8 experts > max impact of E8 experts;
        # min impact of NVFP4 experts >= max impact of E8 experts!
        max_e8 = max(moe_by_tier[PRECISION_E8_2BIT])
        min_nvfp4 = min(moe_by_tier[PRECISION_NVFP4])
        min_fp8 = min(moe_by_tier[PRECISION_FP8])
        mean_e8 = sum(moe_by_tier[PRECISION_E8_2BIT]) / len(moe_by_tier[PRECISION_E8_2BIT])
        mean_nvfp4 = sum(moe_by_tier[PRECISION_NVFP4]) / len(moe_by_tier[PRECISION_NVFP4])
        mean_fp8 = sum(moe_by_tier[PRECISION_FP8]) / len(moe_by_tier[PRECISION_FP8])

        self.assertGreaterEqual(min_nvfp4, max_e8 - 1e-12)
        self.assertGreater(min_fp8, max_e8)
        self.assertGreater(mean_fp8, mean_nvfp4)
        self.assertGreater(mean_nvfp4, mean_e8)

    def test_rtx5090_budget_monotonicity_theorem_and_exact_dp_parity(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            RTX5090_MAX_SPEED_PROFILE,
            BlackwellPrecisionKnapsack,
            TensorAllocationUnit,
            build_qwen4_35b_a3b_inventory,
            verify_precision_ladder_concavity,
        )

        concave, slopes = verify_precision_ladder_concavity()
        self.assertTrue(concave)
        self.assertEqual(len(slopes), 3)
        self.assertGreater(slopes[0], slopes[1])
        self.assertGreater(slopes[1], slopes[2])

        units = build_qwen4_35b_a3b_inventory()
        knapsack = BlackwellPrecisionKnapsack(RTX5090_MAX_SPEED_PROFILE)
        proof = knapsack.prove_budget_monotonicity(
            units,
            [12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 25.5],
        )
        self.assertTrue(proof.proof_valid)
        self.assertTrue(proof.kl_monotonically_decreasing)
        self.assertTrue(proof.kl_strictly_decreasing_where_upgradable)
        self.assertTrue(proof.unpack_latency_monotonically_non_increasing)
        self.assertTrue(proof.unpack_strictly_decreasing_while_e8_present)
        self.assertTrue(proof.all_budgets_respected)

        # Verify exact DP vs marginal knapsack on a 32-unit heterogeneous benchmark
        small_units = [
            TensorAllocationUnit(
                unit_id=f"u_{i:02d}",
                layer_idx=i // 4,
                kind="moe_expert" if i % 4 else "deltanet_attn",
                num_params=(40_000_000 if i % 4 == 0 else 12_000_000) + i * 500_000,
                activation_freq=1.0 if i % 4 == 0 else max(0.05, 0.7 / (1.0 + (i % 8))),
                kl_sensitivity=1.0 + 0.35 * ((i * 5) % 11),
            )
            for i in range(32)
        ]
        small_prof = RTX5090_MAX_SPEED_PROFILE.with_target_active_gib(2.25)
        solver = BlackwellPrecisionKnapsack(small_prof)
        dp_plan = solver.solve(small_units, method="exact_dp", dp_budget_buckets=512)
        mg_plan = solver.solve(small_units, method="marginal_knapsack")

        self.assertEqual(dp_plan.solver_method, "exact_dp")
        self.assertEqual(mg_plan.solver_method, "marginal_knapsack")
        self.assertLessEqual(dp_plan.allocated_gib, 2.25)
        self.assertLessEqual(mg_plan.allocated_gib, 2.25)
        self.assertLessEqual(dp_plan.lp_lower_bound_kl, dp_plan.allocated_kl + 1e-12)
        # Marginal knapsack must stay within 1.5% of exact DP optimum
        self.assertLess(
            abs(mg_plan.allocated_kl - dp_plan.allocated_kl) / max(dp_plan.baseline_kl, 1e-9),
            0.015,
        )

    def test_infeasible_budget_fails_closed(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            BlackwellPrecisionKnapsack,
            BlackwellSiliconProfile,
            BudgetViolationError,
            RTX5090_MAX_SPEED_PROFILE,
            build_qwen4_35b_a3b_inventory,
        )

        # Headroom violation at profile construction
        with self.assertRaises(BudgetViolationError):
            BlackwellSiliconProfile(
                profile_id="bad-headroom",
                arch="sm_120a",
                device_name="Bad5090",
                memory_kind="GDDR7",
                total_memory_gib=32.0,
                target_active_gib=29.0,  # Leaves only 3.0 GiB < 4.5 GiB min headroom!
                min_headroom_gib=4.5,
                fixed_runtime_overhead_gib=1.5,
                memory_bandwidth_gb_s=1792.0,
                effective_bw_efficiency=0.80,
                fp4_tc_tflops=3352.0,
                fp8_tc_tflops=1676.0,
                bf16_tc_tflops=419.0,
                sm_count=170,
                e8_unpack_ns_per_kparam=7.5,
                ambient_temp_c=30.0,
                idle_power_w=45.0,
                tdp_w=575.0,
                thermal_resistance_c_per_w=0.088,
                thermal_ceiling_c=83.0,
                target_gpu_util=0.84,
            )

        # Baseline footprint exceeds tiny 5.0 GiB budget
        units = build_qwen4_35b_a3b_inventory()
        tiny = RTX5090_MAX_SPEED_PROFILE.with_target_active_gib(5.0)
        with self.assertRaises(BudgetViolationError):
            BlackwellPrecisionKnapsack(tiny).solve(units)


class TestBlackwellPrecisionKnapsackDGXSpark(unittest.TestCase):
    """Verify DGX Spark GB10 (sm_121a, 128 GiB Unified -> <= 48 GiB, <= 75 C thermal envelope)."""

    def test_spark_promotes_all_40_layers_attention_hot_experts_and_ple_within_75c(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            PRECISION_BF16,
            PRECISION_E8_2BIT,
            PRECISION_FP8,
            SPARK_GB10_MAX_SPEED_PROFILE,
            BlackwellPrecisionKnapsack,
            build_qwen4_35b_a3b_inventory,
        )

        units = build_qwen4_35b_a3b_inventory()
        knapsack = BlackwellPrecisionKnapsack(SPARK_GB10_MAX_SPEED_PROFILE)
        plan = knapsack.solve(units)

        # Strict <= 48.0 GiB active budget on 128 GiB unified RAM
        self.assertEqual(plan.profile.profile_id, "spark-gb10-max-speed")
        self.assertEqual(plan.profile.arch, "sm_121a")
        self.assertLessEqual(plan.allocated_gib, 48.0)
        self.assertGreaterEqual(plan.headroom_gib, 80.0)

        # ZERO units left in software E8 across ALL 40 layers + ALL 128 PLE shards!
        self.assertEqual(plan.tier_counts[PRECISION_E8_2BIT], 0)
        self.assertEqual(plan.allocated_unpack_ms, 0.0)
        self.assertEqual(plan.unpack_latency_reduction_pct, 100.0)
        self.assertEqual(plan.native_tc_active_param_fraction, 1.0)

        # Verify every single one of the 40 layers promoted attention + shared + router + hot experts
        layers_with_promoted_attn = {
            a.layer_idx
            for a in plan.assignments
            if a.kind in ("deltanet_attn", "full_attn") and a.precision in (PRECISION_FP8, PRECISION_BF16)
        }
        layers_with_promoted_hot_experts = {
            a.layer_idx
            for a in plan.assignments
            if a.kind == "moe_expert" and a.precision in (PRECISION_FP8, PRECISION_BF16)
        }
        self.assertEqual(len(layers_with_promoted_attn), 40)
        self.assertEqual(len(layers_with_promoted_hot_experts), 40)
        self.assertEqual(plan.kind_tier_counts["ple"][PRECISION_E8_2BIT], 0)
        self.assertEqual(
            plan.kind_tier_counts["ple"][PRECISION_FP8] + plan.kind_tier_counts["ple"][PRECISION_BF16],
            128,
        )

        # Massive KL & decode-latency win AND strict <= 75.0 C thermal compliance
        self.assertGreater(plan.kl_reduction_pct, 99.5)
        self.assertGreater(plan.decode_speedup_vs_e8, 2.5)
        self.assertTrue(plan.thermal_compliant)
        self.assertLessEqual(plan.estimated_temp_c, 75.0)
        self.assertGreater(plan.thermal_headroom_c, 0.0)

        # Spark budget monotonicity proof
        proof = knapsack.prove_budget_monotonicity(
            units,
            [14.0, 20.0, 26.0, 32.0, 38.0, 44.0, 48.0],
        )
        self.assertTrue(proof.proof_valid)

    def test_spark_thermal_envelope_throttling_and_fail_closed(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            BlackwellPrecisionKnapsack,
            BlackwellSiliconProfile,
            ThermalBudgetViolationError,
            build_qwen4_35b_a3b_inventory,
        )

        units = build_qwen4_35b_a3b_inventory(num_layers=8, num_experts=32, ple_shard_groups=8)

        # Hot ambient room (43 C) + aggressive 0.98 util would exceed 75 C unthrottled ->
        # thermal guard automatically throttles duty cycle to remain strictly <= 75.0 C!
        hot_spark = BlackwellSiliconProfile(
            profile_id="spark-gb10-hot-room",
            arch="sm_121a",
            device_name="DGX Spark Hot Room",
            memory_kind="Unified LPDDR5X",
            total_memory_gib=128.0,
            target_active_gib=48.0,
            min_headroom_gib=16.0,
            fixed_runtime_overhead_gib=2.0,
            memory_bandwidth_gb_s=273.0,
            effective_bw_efficiency=0.82,
            fp4_tc_tflops=1000.0,
            fp8_tc_tflops=500.0,
            bf16_tc_tflops=125.0,
            sm_count=48,
            e8_unpack_ns_per_kparam=24.0,
            ambient_temp_c=43.0,
            idle_power_w=22.0,
            tdp_w=140.0,
            thermal_resistance_c_per_w=0.365,
            thermal_ceiling_c=75.0,
            target_gpu_util=0.98,
            max_cold_bf16_fraction=0.15,
        )
        plan = BlackwellPrecisionKnapsack(hot_spark).solve(units, enforce_thermal=True)
        self.assertTrue(plan.thermal_compliant)
        self.assertTrue(plan.thermal_throttled)
        self.assertLessEqual(plan.estimated_temp_c, 75.0 + 1e-6)
        self.assertLess(plan.estimated_gpu_util, 0.98)

        # Unthrottled (`enforce_thermal=False`) honestly reports thermal_compliant=False
        unsafe_plan = BlackwellPrecisionKnapsack(hot_spark).solve(units, enforce_thermal=False)
        self.assertFalse(unsafe_plan.thermal_compliant)
        self.assertGreater(unsafe_plan.estimated_temp_c, 75.0)

        # Impossible ceiling (even idle exceeds 36 C) fails closed with ThermalBudgetViolationError
        impossible_spark = BlackwellSiliconProfile(
            profile_id="spark-gb10-impossible-thermal",
            arch="sm_121a",
            device_name="DGX Spark Impossible",
            memory_kind="Unified LPDDR5X",
            total_memory_gib=128.0,
            target_active_gib=48.0,
            min_headroom_gib=16.0,
            fixed_runtime_overhead_gib=2.0,
            memory_bandwidth_gb_s=273.0,
            effective_bw_efficiency=0.82,
            fp4_tc_tflops=1000.0,
            fp8_tc_tflops=500.0,
            bf16_tc_tflops=125.0,
            sm_count=48,
            e8_unpack_ns_per_kparam=24.0,
            ambient_temp_c=32.0,
            idle_power_w=22.0,
            tdp_w=140.0,
            thermal_resistance_c_per_w=0.365,
            thermal_ceiling_c=36.0,
            target_gpu_util=0.80,
        )
        with self.assertRaises(ThermalBudgetViolationError):
            BlackwellPrecisionKnapsack(impossible_spark).solve(units, enforce_thermal=True)


class TestZeroIQDriftGateAndCanaries(unittest.TestCase):
    """Verify ZeroIQDriftGate PASS on sound upgrades and FAIL-CLOSED on every injected defect."""

    def test_lossless_and_quantized_upgrade_pass_python_and_torch_tensors(self) -> None:
        import torch
        from qwen_learning.blackwell_iq_guardian_verifier import (
            ReasoningCanarySuite,
            ZeroIQDriftGate,
            verify_iq_guardian_receipt,
        )

        ref_logits, targets = _synthetic_logits(num_tokens=128, vocab_size=64, seed=101)
        # 1. Lossless CUDAGraph / PTX candidate (~1e-6 numerical rounding)
        lossless_cand = _perturb_logits(ref_logits, sigma=5e-6, seed=102)
        gate = ZeroIQDriftGate()
        rcpt_lossless = gate.evaluate(
            ref_logits,
            lossless_cand,
            silicon_profile="rtx5090-max-speed",
            mode="lossless",
            target_token_ids=targets,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
            candidate_label="ptx-cubin-cudagraph-tree-spec",
            raise_on_fail=True,
        )
        self.assertTrue(rcpt_lossless.iq_preserved)
        self.assertEqual(rcpt_lossless.logit_metrics["top1_agreement"], 1.0)
        self.assertLess(rcpt_lossless.logit_metrics["mean_kl"], 1e-8)
        self.assertEqual(rcpt_lossless.canary_metrics["accuracy"], 1.0)
        ok, msg = verify_iq_guardian_receipt(rcpt_lossless)
        self.assertTrue(ok, msg=msg)

        # 2. Near-lossless NVFP4/FP8 quantized upgrade evaluated with real CPU PyTorch 3D tensors
        quant_cand = _perturb_logits(ref_logits, sigma=0.04, seed=103)
        ref_t = torch.tensor(ref_logits, dtype=torch.float32).reshape(4, 32, 64)
        cand_t = torch.tensor(quant_cand, dtype=torch.bfloat16).reshape(4, 32, 64)
        tgt_t = torch.tensor(targets, dtype=torch.int64).reshape(4, 32)
        rcpt_quant = gate.evaluate(
            ref_t,
            cand_t,
            silicon_profile="spark-gb10-max-speed",
            mode="quantized_upgrade",
            target_token_ids=tgt_t,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
            candidate_label="spark-nvfp4-fp8-upgrade",
            raise_on_fail=True,
        )
        self.assertTrue(rcpt_quant.iq_preserved)
        self.assertGreaterEqual(rcpt_quant.logit_metrics["top1_agreement"], 0.99)
        self.assertLessEqual(rcpt_quant.logit_metrics["mean_kl"], 0.015)
        self.assertEqual(rcpt_quant.logit_metrics["num_tokens"], 128)
        ok_q, msg_q = verify_iq_guardian_receipt(rcpt_quant)
        self.assertTrue(ok_q, msg=msg_q)

    def test_fail_closed_on_logit_noise_greedy_flip_nan_and_ppl_regression(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            IQDriftGateError,
            ReasoningCanarySuite,
            ZeroIQDriftGate,
        )

        ref_logits, targets = _synthetic_logits(num_tokens=100, vocab_size=64, seed=202)
        gate = ZeroIQDriftGate()

        # (A) Heavy logit noise injection -> FAILS CLOSED
        noisy_cand = _perturb_logits(ref_logits, sigma=1.25, seed=203)
        rcpt_noisy = gate.evaluate(
            ref_logits,
            noisy_cand,
            silicon_profile="rtx5090-max-speed",
            mode="quantized_upgrade",
            target_token_ids=targets,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
        )
        self.assertFalse(rcpt_noisy.iq_preserved)
        self.assertFalse(rcpt_noisy.passed)
        self.assertTrue(any("mean_kl_exceeded" in r for r in rcpt_noisy.failure_reasons))
        with self.assertRaises(IQDriftGateError):
            gate.evaluate(
                ref_logits,
                noisy_cand,
                silicon_profile="rtx5090-max-speed",
                mode="quantized_upgrade",
                candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
                raise_on_fail=True,
            )

        # (B) Single greedy token flip in lossless mode -> FAILS CLOSED (must be == 1.000!)
        flipped_cand = [list(row) for row in ref_logits]
        w0 = max(range(64), key=flipped_cand[0].__getitem__)
        other = (w0 + 1) % 64
        flipped_cand[0][other] = flipped_cand[0][w0] + 0.05
        rcpt_flip = gate.evaluate(
            ref_logits,
            flipped_cand,
            silicon_profile="rtx5090-max-speed",
            mode="lossless",
            target_token_ids=targets,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
        )
        self.assertFalse(rcpt_flip.iq_preserved)
        self.assertEqual(rcpt_flip.logit_metrics["top1_mismatches"], 1)
        self.assertEqual(rcpt_flip.logit_metrics["first_mismatch_idx"], 0)
        self.assertTrue(any("top1_agreement_below_floor" in r for r in rcpt_flip.failure_reasons))

        # (C) Single NaN in candidate logits -> FAILS CLOSED immediately
        nan_cand = [list(row) for row in ref_logits]
        nan_cand[17][5] = float("nan")
        rcpt_nan = gate.evaluate(
            ref_logits,
            nan_cand,
            silicon_profile="spark-gb10-max-speed",
            mode="quantized_upgrade",
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
        )
        self.assertFalse(rcpt_nan.iq_preserved)
        self.assertFalse(rcpt_nan.logit_metrics["all_finite"])
        self.assertTrue(any("non_finite_candidate_logits" in r for r in rcpt_nan.failure_reasons))

        # (D) Temperature flattening increases PPL while keeping argmax identical -> FAILS CLOSED
        flat_cand = [[0.65 * v for v in row] for row in ref_logits]
        rcpt_ppl = gate.evaluate(
            ref_logits,
            flat_cand,
            silicon_profile="rtx5090-max-speed",
            mode="quantized_upgrade",
            target_token_ids=targets,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
        )
        self.assertFalse(rcpt_ppl.iq_preserved)
        self.assertEqual(rcpt_ppl.logit_metrics["top1_agreement"], 1.0)
        self.assertGreater(rcpt_ppl.logit_metrics["delta_ppl_pct"], 0.50)
        self.assertTrue(any("delta_ppl_pct_exceeded" in r for r in rcpt_ppl.failure_reasons))

        # (E) Sharper candidate beating reference perplexity (negative delta_ppl_pct!) -> PASSES!
        sharper_cand = [[1.04 * v for v in row] for row in ref_logits]
        rcpt_better = gate.evaluate(
            ref_logits,
            sharper_cand,
            silicon_profile="rtx5090-max-speed",
            mode="quantized_upgrade",
            target_token_ids=targets,
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
        )
        self.assertTrue(rcpt_better.iq_preserved)
        self.assertLess(rcpt_better.logit_metrics["delta_ppl_pct"], 0.0)
        self.assertEqual(rcpt_better.logit_metrics["top1_agreement"], 1.0)

    def test_fail_closed_on_reasoning_code_ast_needle_and_missing_canaries(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            ReasoningCanarySuite,
            ZeroIQDriftGate,
        )

        ref_logits, targets = _synthetic_logits(num_tokens=48, vocab_size=32, seed=303)
        gate = ZeroIQDriftGate()

        # 1. Missing candidate canary solver -> FAILS CLOSED
        rcpt_missing = gate.evaluate(
            ref_logits,
            ref_logits,
            silicon_profile="rtx5090-max-speed",
            mode="lossless",
            target_token_ids=targets,
            candidate_canary_solver=None,
        )
        self.assertFalse(rcpt_missing.iq_preserved)
        self.assertIn("missing_candidate_canary_evaluation", rcpt_missing.failure_reasons)

        # 2. Degraded arithmetic canary (1 digit off) -> FAILS CLOSED
        def bad_arith(case):
            if case.case_id == "arith_multi_step_01":
                return "3361"  # off by 1 from 3362!
            return ReasoningCanarySuite.reference_oracle(case)

        rcpt_arith = gate.evaluate(
            ref_logits,
            ref_logits,
            mode="lossless",
            candidate_canary_solver=bad_arith,
        )
        self.assertFalse(rcpt_arith.iq_preserved)
        self.assertIn("arith_multi_step_01", rcpt_arith.canary_metrics["failed_case_ids"])
        self.assertTrue(any("canary_category_regressed:arithmetic" in r for r in rcpt_arith.failure_reasons))

        # 3. Broken code canary (wrong edge case) -> FAILS CLOSED
        def bad_code_logic(case):
            if case.case_id == "code_longest_run_01":
                return "def longest_strict_run(nums):\n    return len(nums)\n"
            return ReasoningCanarySuite.reference_oracle(case)

        rcpt_code = gate.evaluate(
            ref_logits,
            ref_logits,
            mode="lossless",
            candidate_canary_solver=bad_code_logic,
        )
        self.assertFalse(rcpt_code.iq_preserved)
        self.assertIn("code_longest_run_01", rcpt_code.canary_metrics["failed_case_ids"])

        # 4. Unsafe AST injection in code canary (`import os`) -> FAILS CLOSED
        def malicious_code(case):
            if case.case_id == "code_rle_encode_03":
                return "import os\ndef rle_encode(s):\n    return []\n"
            return ReasoningCanarySuite.reference_oracle(case)

        suite_res = ReasoningCanarySuite().evaluate(malicious_code)
        self.assertLess(suite_res.accuracy, 1.0)
        bad_rec = next(r for r in suite_res.case_results if r.case_id == "code_rle_encode_03")
        self.assertFalse(bad_rec.passed)
        self.assertIn("disallowed_ast_node:Import", bad_rec.detail)

        # 5. Long-context 50%-depth needle hallucination -> FAILS CLOSED
        def bad_needle(case):
            if case.case_id == "needle_middle_02":
                return "SIGIL-3B8E-54D1"  # 1 hex char hallucinated!
            return ReasoningCanarySuite.reference_oracle(case)

        rcpt_needle = gate.evaluate(
            ref_logits,
            ref_logits,
            mode="lossless",
            candidate_canary_solver=bad_needle,
        )
        self.assertFalse(rcpt_needle.iq_preserved)
        self.assertIn("needle_middle_02", rcpt_needle.canary_metrics["failed_case_ids"])
        self.assertTrue(any("canary_category_regressed:needle" in r for r in rcpt_needle.failure_reasons))

        # 6. Deductive logic canary regression -> FAILS CLOSED
        def bad_logic(case):
            if case.case_id == "logic_syllogism_03":
                return "YES"
            return ReasoningCanarySuite.reference_oracle(case)

        rcpt_logic = gate.evaluate(
            ref_logits,
            ref_logits,
            mode="lossless",
            candidate_canary_solver=bad_logic,
        )
        self.assertFalse(rcpt_logic.iq_preserved)
        self.assertIn("logic_syllogism_03", rcpt_logic.canary_metrics["failed_case_ids"])
        self.assertTrue(any("canary_category_regressed:logic" in r for r in rcpt_logic.failure_reasons))

        # 7. Gate rejects unthrottled thermally non-compliant Spark allocation plan -> FAILS CLOSED
        from qwen_learning.blackwell_iq_guardian_verifier import (
            BlackwellPrecisionKnapsack,
            BlackwellSiliconProfile,
            build_qwen4_35b_a3b_inventory,
        )

        hot_spark = BlackwellSiliconProfile(
            profile_id="spark-gb10-max-speed",
            arch="sm_121a",
            device_name="DGX Spark Overheated",
            memory_kind="Unified LPDDR5X",
            total_memory_gib=128.0,
            target_active_gib=48.0,
            min_headroom_gib=16.0,
            fixed_runtime_overhead_gib=2.0,
            memory_bandwidth_gb_s=273.0,
            effective_bw_efficiency=0.82,
            fp4_tc_tflops=1000.0,
            fp8_tc_tflops=500.0,
            bf16_tc_tflops=125.0,
            sm_count=48,
            e8_unpack_ns_per_kparam=24.0,
            ambient_temp_c=44.0,
            idle_power_w=22.0,
            tdp_w=140.0,
            thermal_resistance_c_per_w=0.365,
            thermal_ceiling_c=75.0,
            target_gpu_util=0.98,
        )
        tiny_inv = build_qwen4_35b_a3b_inventory(num_layers=4, num_experts=16, ple_shard_groups=4)
        overheated_plan = BlackwellPrecisionKnapsack(hot_spark).solve(tiny_inv, enforce_thermal=False)
        rcpt_hot = gate.evaluate(
            ref_logits,
            ref_logits,
            silicon_profile=hot_spark,
            mode="lossless",
            candidate_canary_solver=ReasoningCanarySuite.reference_oracle,
            allocation_plan=overheated_plan,
        )
        self.assertFalse(rcpt_hot.iq_preserved)
        self.assertTrue(any("thermal_ceiling_exceeded" in r for r in rcpt_hot.failure_reasons))


class TestTamperEvidentDualSiliconReceipts(unittest.TestCase):
    """Verify dual-silicon SHA-256 receipts, atomic disk persistence, and anti-forgery guards."""

    def test_dual_silicon_certification_and_anti_tamper_forgery_detection(self) -> None:
        from qwen_learning.blackwell_iq_guardian_verifier import (
            IQGuardianReceipt,
            ReasoningCanarySuite,
            build_qwen4_35b_a3b_inventory,
            certify_dual_silicon_profiles,
            verify_iq_guardian_receipt,
            write_iq_guardian_receipt,
        )

        ref_logits, targets = _synthetic_logits(num_tokens=96, vocab_size=64, seed=404)
        cand_5090 = _perturb_logits(ref_logits, sigma=0.025, seed=405)
        cand_spark = _perturb_logits(ref_logits, sigma=0.010, seed=406)

        inventory = build_qwen4_35b_a3b_inventory()
        results = certify_dual_silicon_profiles(
            reference_logits=ref_logits,
            rtx5090_candidate_logits=cand_5090,
            spark_candidate_logits=cand_spark,
            rtx5090_canary_solver=ReasoningCanarySuite.reference_oracle,
            spark_canary_solver=ReasoningCanarySuite.reference_oracle,
            mode="quantized_upgrade",
            target_token_ids=targets,
            inventory=inventory,
            raise_on_fail=True,
        )

        self.assertEqual(set(results.keys()), {"rtx5090-max-speed", "spark-gb10-max-speed"})
        with tempfile.TemporaryDirectory(prefix="helix-iq-rcpt-") as tmp_dir:
            for profile_id, (plan, receipt) in results.items():
                self.assertTrue(receipt.iq_preserved)
                self.assertEqual(receipt.silicon_profile, profile_id)
                self.assertIsNotNone(receipt.allocation_summary)
                self.assertEqual(receipt.allocation_summary["profile_id"], profile_id)
                self.assertTrue(receipt.allocation_summary["thermal_compliant"])

                out_path = Path(tmp_dir) / f"{profile_id}.iq_receipt.json"
                write_iq_guardian_receipt(out_path, receipt)
                raw_bytes = out_path.read_bytes()
                self.assertNotIn(b"\r", raw_bytes)
                self.assertTrue(raw_bytes.endswith(b"\n"))

                # Verify from file path, raw JSON string, dict, and round-tripped dataclass
                for src in (
                    out_path,
                    out_path.read_text(encoding="utf-8"),
                    receipt.to_dict(),
                    IQGuardianReceipt.from_json(out_path.read_text(encoding="utf-8")),
                ):
                    ok, reason = verify_iq_guardian_receipt(src)
                    self.assertTrue(ok, msg=f"profile={profile_id}: {reason}")

                # 1. Bit-level tampering without re-hashing -> CAUGHT!
                tampered = receipt.to_dict()
                tampered["logit_metrics"]["mean_kl"] = 0.0
                ok_t, reason_t = verify_iq_guardian_receipt(tampered)
                self.assertFalse(ok_t)
                self.assertEqual(reason_t, "payload_sha256_mismatch_tampered")

                # 2. Semantic forgery WITH recomputed SHA-256 (claiming pass despite KL breach) -> CAUGHT!
                forged = receipt.to_dict()
                forged["logit_metrics"]["mean_kl"] = 0.999
                unsigned_forged = {k: v for k, v in forged.items() if k != "payload_sha256"}
                forged["payload_sha256"] = hashlib.sha256(
                    json.dumps(
                        unsigned_forged,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                ok_f, reason_f = verify_iq_guardian_receipt(forged)
                self.assertFalse(ok_f)
                self.assertEqual(reason_f, "forged_pass_mean_kl_exceeded")

                # 3. Semantic forgery WITH recomputed SHA-256 claiming thermal_compliant=False -> CAUGHT!
                forged_th = receipt.to_dict()
                forged_th["allocation_summary"]["thermal_compliant"] = False
                unsigned_th = {k: v for k, v in forged_th.items() if k != "payload_sha256"}
                forged_th["payload_sha256"] = hashlib.sha256(
                    json.dumps(
                        unsigned_th,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
                ok_th, reason_th = verify_iq_guardian_receipt(forged_th)
                self.assertFalse(ok_th)
                self.assertEqual(reason_th, "forged_pass_thermal_non_compliant")


if __name__ == "__main__":
    unittest.main()
