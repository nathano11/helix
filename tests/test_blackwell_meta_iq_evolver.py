"""Quantitative proof tests for Wave 38G: `BlackwellMetaIQEvolver`.

Proves:
  1. Strictly lazy imports (zero eager `torch`, `triton`, `scipy`, `numpy` in module load) & LF hygiene.
  2. Online Empirical Fisher / Hessian KL-sensitivity estimation (`LayerSensitivityProfiler`) across
     40 Qwen4 layers (30 GatedDeltaNet + 10 Full-Attention) & expert tiers (`hero`, `warm`, `cold`).
  3. Exact Multiple-Choice Knapsack + Dual Lagrangian Bisection global optimality vs exhaustive
     brute-force `6^5` search AND vs greedy heuristics (including tight 2D-binding knapsack traps).
  4. Realistic 40-layer Qwen4 (`10x-50x` U-shaped edge & Full-Attention curvature) proof:
       - `>= 30%-60%+` higher throughput than uniform FP8 & NVFP4 at identical/lower KL (`<= 1e-3`).
       - Strictly under `26.0 GiB` (RTX 5090) and `100.0 GiB` (DGX Spark).
       - Distinct silicon-optimal allocations (`lut2_stage1`-rich on 5090 vs `fp8_sparse_2_4` /
         `lut2_stage2` / `fp8_dense` bandwidth-optimal mix on Spark).
  5. Closed-loop held-out validation with strict fail-closed rollback on KL increase, accuracy drop,
     benchmark drop (`GPQA-Diamond` / `MATH-500` / `HumanEval`), non-finite logits, or thermal cap.
  6. Tamper-evident SHA-256 `LayerAllocationReceipt` persistence under
     `<state_dir>/iq_evolver/<silicon_profile>/allocation.json` & fail-closed tamper rejection.
  7. End-to-end integration with Wave 37G `IdleGPUSelfDistillScheduler` and Wave 38C
     `BlackwellLUT2MoEHotConverter` directives.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from qwen_learning.blackwell_meta_iq_evolver import (
    DEFAULT_MAX_TOTAL_KL,
    GIB_BYTES,
    MODE_BF16,
    MODE_FP8_DENSE,
    MODE_FP8_SPARSE_2_4,
    MODE_LUT2_STAGE1,
    MODE_LUT2_STAGE2,
    MODE_NVFP4_DENSE,
    QUANT_MODES,
    QUANT_MODE_SPECS,
    QWEN4_DELTANET_LAYERS,
    QWEN4_FULL_ATTENTION_LAYERS,
    QWEN4_NUM_LAYERS,
    RTX5090_SM120A_EVOLVER_PROFILE,
    SPARK_GB10_SM121A_EVOLVER_PROFILE,
    AllocationReceiptStore,
    AllocationReceiptTamperError,
    BlackwellMetaIQEvolver,
    BlackwellRooflineModel,
    InfeasibleBitBudgetError,
    LagrangianBitBudgetSolver,
    LayerAllocationReceipt,
    LayerArchitectureSpec,
    LayerSensitivityMatrix,
    LayerSensitivityProfiler,
    SensitivityEntry,
    ThermalEnvelopeError,
    build_iq_evolve_idle_job,
    build_qwen4_40layer_specs,
    compute_logit_kl_divergence,
    compute_oos_cosine_drop,
    compute_top1_agreement,
    select_evolver_silicon_profile,
    simulate_qwen4_sensitivity_profile,
    verify_allocation_on_heldout,
    verify_allocation_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_meta_iq_evolver.py"


def _make_heldout_logits(
    n_tokens: int = 32,
    vocab: int = 24,
    *,
    noise_scale: float = 0.0,
    flip_argmax_count: int = 0,
    seed: int = 42,
) -> tuple[list[list[float]], list[list[float]], list[int]]:
    """Create deterministic reference logits, perturbed candidate logits, and ground-truth targets."""
    rng = random.Random(seed)
    ref: list[list[float]] = []
    cand: list[list[float]] = []
    targets: list[int] = []
    for i in range(n_tokens):
        tgt = i % vocab
        targets.append(tgt)
        row = [rng.gauss(0.0, 0.7) for _ in range(vocab)]
        row[tgt] += 5.0  # crisp true token margin
        ref.append(row)
        c_row = [v + rng.gauss(0.0, noise_scale) for v in row]
        if i < flip_argmax_count:
            wrong = (tgt + 1) % vocab
            c_row[wrong] = c_row[tgt] + 3.5
        cand.append(c_row)
    return ref, cand, targets


class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_and_zero_eager_heavy_imports_via_ast_and_subprocess(self) -> None:
        raw = MODULE_PATH.read_bytes()
        self.assertEqual(raw.count(b"\r"), 0, "blackwell_meta_iq_evolver.py must have CR=0 (strict LF)")
        self.assertTrue(raw.endswith(b"\n"), "blackwell_meta_iq_evolver.py must end with LF")

        # AST audit: no top-level import of torch, triton, numpy, scipy, or transformers
        tree = ast.parse(raw.decode("utf-8"))
        forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(root_mod, forbidden, f"Eager top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                self.assertNotIn(root_mod, forbidden, f"Eager top-level from-import: {node.module}")

        # Fresh subprocess check: importing package module never loads torch/triton/scipy/transformers
        code = (
            "import importlib.util, json, sys\n"
            "import qwen_learning.blackwell_meta_iq_evolver as mod\n"
            "loaded_pkg = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]\n"
            "print(json.dumps({'loaded_pkg': loaded_pkg, 'version': mod.VERSION}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["loaded_pkg"], [], f"Unexpected eager imports: {payload}")

        # Isolated direct load check: module itself does not even import numpy at import time!
        iso_code = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('_iso_iq_evo', {str(MODULE_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['_iso_iq_evo'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "loaded = [m for m in ('torch', 'numpy', 'triton', 'scipy') if m in sys.modules]\n"
            "print(json.dumps({'loaded_iso': loaded}))\n"
        )
        iso_proc = subprocess.run(
            [sys.executable, "-c", iso_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        iso_payload = json.loads(iso_proc.stdout.strip().splitlines()[-1])
        self.assertEqual(iso_payload["loaded_iso"], [], f"Module eagerly imported: {iso_payload}")


class SensitivityProfilerTests(unittest.TestCase):
    def test_exact_logit_kl_top1_and_cosine_metrics(self) -> None:
        ref = [[2.0, 0.0], [0.0, 2.0]]
        self.assertAlmostEqual(compute_logit_kl_divergence(ref, ref), 0.0, places=12)
        self.assertEqual(compute_top1_agreement(ref, ref), 1.0)
        self.assertAlmostEqual(compute_oos_cosine_drop(ref, ref), 0.0, places=12)

        # Closed-form Bernoulli KL check: p = softmax([0, 0]) = (0.5, 0.5), q = softmax([log(3), 0]) = (0.75, 0.25)
        # KL(p || q) = 0.5*ln(0.5/0.75) + 0.5*ln(0.5/0.25) = 0.5*ln(4/3) = 0.14384103622589042
        kl_exact = compute_logit_kl_divergence([[0.0, 0.0]], [[math.log(3.0), 0.0]])
        self.assertAlmostEqual(kl_exact, 0.5 * math.log(4.0 / 3.0), places=12)

        # Fail-closed on non-finite logits
        with self.assertRaises(ValueError):
            compute_logit_kl_divergence([[1.0, float("nan")]], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            compute_logit_kl_divergence([[1.0, 0.0]], [[1.0, 0.0, 0.0]])

    def test_online_empirical_fisher_profiler_40_layers_and_tiers(self) -> None:
        layers = build_qwen4_40layer_specs()
        self.assertEqual(len(layers), QWEN4_NUM_LAYERS)
        self.assertEqual(sum(1 for l in layers if l.layer_type == "gated_deltanet"), QWEN4_DELTANET_LAYERS)
        self.assertEqual(sum(1 for l in layers if l.layer_type == "full_attention"), QWEN4_FULL_ATTENTION_LAYERS)

        profiler = LayerSensitivityProfiler(layers)
        rng = random.Random(777)
        # Synthetic 40-layer traces with outlier spikes at boundary layers (0, 1, 38, 39) & Full-Attention
        hidden_traces: list[list[list[float]]] = []
        for spec in layers:
            rows = []
            for _ in range(8):
                vec = [rng.gauss(0.0, 1.0) for _ in range(32)]
                if spec.layer_idx in (0, 1, 38, 39):
                    vec[0] *= 14.0  # heavy activation outlier channel
                elif spec.layer_type == "full_attention":
                    vec[1] *= 6.0
                rows.append(vec)
            hidden_traces.append(rows)
        ref_logits = [[rng.gauss(0.0, 1.5) for _ in range(16)] for _ in range(8)]

        mat = profiler.observe_trace(hidden_traces, ref_logits)
        self.assertEqual(mat.num_layers, 40)
        self.assertEqual(mat.total_samples, 8)

        # bf16 must be exact 0.0 KL & 0.0 cosine drop on every layer
        for l_idx in range(40):
            e_bf16 = mat.get(l_idx, MODE_BF16)
            self.assertEqual(e_bf16.delta_kl, 0.0)
            self.assertEqual(e_bf16.oos_cosine_drop, 0.0)
            # lut2_stage1 must have strictly higher distortion than fp8_dense on every layer
            self.assertGreater(mat.kl_cost(l_idx, MODE_LUT2_STAGE1), mat.kl_cost(l_idx, MODE_FP8_DENSE))
            # Per-tier ordering: hero sensitivity > cold sensitivity
            self.assertGreater(
                mat.tier_kl_cost(l_idx, "hero", MODE_LUT2_STAGE1),
                mat.tier_kl_cost(l_idx, "cold", MODE_LUT2_STAGE1),
            )

        # Edge layers (0, 1, 38, 39) and Full-Attention layers must exhibit far higher Fisher curvature
        # than mid-depth GatedDeltaNet layers!
        edge_curv = sum(mat.fisher_trace_per_layer[i] for i in (0, 1, 38, 39)) / 4.0
        attn_curv = sum(
            mat.fisher_trace_per_layer[l.layer_idx]
            for l in layers
            if l.layer_type == "full_attention" and l.layer_idx not in (0, 1, 38, 39)
        ) / 9.0
        mid_dn_curv = sum(
            mat.fisher_trace_per_layer[l.layer_idx]
            for l in layers
            if l.layer_type == "gated_deltanet" and 8 <= l.layer_idx <= 31
        ) / len([l for l in layers if l.layer_type == "gated_deltanet" and 8 <= l.layer_idx <= 31])
        self.assertGreater(edge_curv, mid_dn_curv * 10.0)
        self.assertGreater(attn_curv, mid_dn_curv * 4.0)

        # Exact snapshot/restore zero-drift check
        snap = profiler.snapshot_state()
        ref_l, q_l, _ = _make_heldout_logits(8, 16, noise_scale=0.35, seed=99)
        profiler.observe_exact_mode_kl(10, MODE_LUT2_STAGE1, ref_l, q_l)
        self.assertNotEqual(profiler.export_matrix().kl_cost(10, MODE_LUT2_STAGE1), mat.kl_cost(10, MODE_LUT2_STAGE1))
        profiler.restore_state(snap)
        self.assertAlmostEqual(
            profiler.export_matrix().kl_cost(10, MODE_LUT2_STAGE1),
            mat.kl_cost(10, MODE_LUT2_STAGE1),
            places=15,
        )

    def test_gradient_based_empirical_fisher_and_exact_mode_specs(self) -> None:
        # Verify exact brief-mandated bit-widths for all 6 hardware-native modes
        self.assertEqual(QUANT_MODE_SPECS[MODE_BF16].bits_per_weight, 16.0)
        self.assertEqual(QUANT_MODE_SPECS[MODE_FP8_DENSE].bits_per_weight, 8.0)
        self.assertEqual(QUANT_MODE_SPECS[MODE_FP8_SPARSE_2_4].bits_per_weight, 4.5)
        self.assertEqual(QUANT_MODE_SPECS[MODE_NVFP4_DENSE].bits_per_weight, 4.5)
        self.assertEqual(QUANT_MODE_SPECS[MODE_LUT2_STAGE2].bits_per_weight, 4.125)
        self.assertEqual(QUANT_MODE_SPECS[MODE_LUT2_STAGE1].bits_per_weight, 2.0625)

        layers = build_qwen4_40layer_specs(num_layers=4)
        profiler = LayerSensitivityProfiler(layers)
        rng = random.Random(123)
        hiddens = [[[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(4)] for _ in range(4)]
        # Layer 0 has 10x larger gradient norm -> 100x larger empirical Fisher diagonal!
        grads = [
            [[rng.gauss(0.0, 10.0 if l == 0 else 1.0) for _ in range(16)] for _ in range(4)]
            for l in range(4)
        ]
        logits = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(4)]
        mat = profiler.observe_trace(hiddens, logits, layer_grads=grads)
        self.assertGreater(mat.kl_cost(0, MODE_LUT2_STAGE1), mat.kl_cost(2, MODE_LUT2_STAGE1) * 20.0)


class ExactKnapsackSolverTests(unittest.TestCase):
    def test_exact_global_optimality_matches_brute_force_on_2d_constrained_instances(self) -> None:
        """Prove 100% exact optimality against exhaustive 6^5 = 7,776 brute force across 12 random 2D trials."""
        prof = RTX5090_SM120A_EVOLVER_PROFILE
        solver = LagrangianBitBudgetSolver(prof)
        checked = 0
        for trial in range(12):
            rng = random.Random(2026 + trial)
            layers = tuple(
                LayerArchitectureSpec(
                    layer_idx=i,
                    layer_type="full_attention" if i in (1, 4) else "gated_deltanet",
                    total_params=int(rng.uniform(4.5e8, 1.1e9)),
                    active_params=int(rng.uniform(3.0e7, 7.5e7)),
                    moe_params=int(rng.uniform(4.0e8, 1.0e9)),
                    dense_params=int(rng.uniform(1.5e7, 3.0e7)),
                )
                for i in range(5)
            )
            entries: dict[tuple[int, str], SensitivityEntry] = {}
            for layer in layers:
                curv = rng.uniform(8e-5, 2.5e-3)
                for mode in QUANT_MODES:
                    mult = QUANT_MODE_SPECS[mode].base_kl_multiplier
                    kl = 0.0 if mode == MODE_BF16 else curv * mult * rng.uniform(0.75, 1.25)
                    entries[(layer.layer_idx, mode)] = SensitivityEntry(
                        layer_idx=layer.layer_idx,
                        tier="all",
                        mode=mode,
                        delta_kl=kl,
                        oos_cosine_drop=0.001,
                        fisher_curvature=curv,
                        sample_count=16,
                    )
            sens = LayerSensitivityMatrix(5, entries, {}, tuple(1e-4 for _ in range(5)), 16)
            min_b = prof.fixed_overhead_bytes + sum(
                min(solver.roofline.layer_bytes(l, md) for md in QUANT_MODES) for l in layers
            )
            max_b = prof.fixed_overhead_bytes + sum(
                max(solver.roofline.layer_bytes(l, md) for md in QUANT_MODES) for l in layers
            )
            v_cap_gib = (min_b + rng.uniform(0.24, 0.55) * (max_b - min_b)) / GIB_BYTES
            v_cap_b = int(round(v_cap_gib * GIB_BYTES))
            max_kl = rng.uniform(0.18, 0.48) * sum(
                sens.kl_cost(l.layer_idx, MODE_LUT2_STAGE1) for l in layers
            )

            bf_best = float("inf")
            for combo in itertools.product(QUANT_MODES, repeat=5):
                b = solver.roofline.total_bytes(layers, combo)
                if b > v_cap_b:
                    continue
                kl = sum(sens.kl_cost(i, combo[i]) for i in range(5))
                if kl > max_kl + 1e-12:
                    continue
                lat = solver.roofline.total_latency_ms(layers, combo)
                if lat < bf_best:
                    bf_best = lat
            if not math.isfinite(bf_best):
                continue

            res = solver.solve(
                layers,
                sens,
                vram_cap_gib=v_cap_gib,
                max_total_kl=max_kl,
                include_baselines=False,
            )
            self.assertTrue(res.plan.feasible)
            self.assertTrue(res.optimality_certified)
            self.assertAlmostEqual(res.plan.total_latency_ms, bf_best, places=9)
            self.assertLessEqual(res.dual_lower_bound_ms, bf_best + 1e-9)
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_exact_2d_pareto_dp_beats_greedy_on_tight_2d_40layer_boundary(self) -> None:
        """On a tight 40-layer 2D boundary (`23.2 GiB` + `KL <= 6.0e-4`), greedy fails completely while Exact 2D DP certifies global optimum."""
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        solver = LagrangianBitBudgetSolver(RTX5090_SM120A_EVOLVER_PROFILE)

        # Unconstrained VRAM optimum at KL <= 6e-4 requires > 23.2 GiB, forcing true 2D binding!
        unconstrained = solver.solve(layers, sens, vram_cap_gib=100.0, max_total_kl=6.0e-4)
        self.assertGreater(unconstrained.plan.total_gib, 23.2)

        res_2d = solver.solve(layers, sens, vram_cap_gib=23.2, max_total_kl=6.0e-4)
        self.assertEqual(res_2d.solver_method, "exact_2d_pareto_dp_dual_pruned")
        self.assertTrue(res_2d.optimality_certified)
        self.assertEqual(res_2d.optimality_gap_ms, 0.0)
        self.assertLessEqual(res_2d.plan.total_gib, 23.2)
        self.assertLessEqual(res_2d.plan.total_kl, 6.0e-4 + 1e-12)
        self.assertGreaterEqual(res_2d.dual_lower_bound_ms, 0.0)
        self.assertLessEqual(res_2d.dual_lower_bound_ms, res_2d.plan.total_latency_ms + 1e-9)

        # Confirm greedy heuristic fails to find ANY feasible solution at this tight 2D corner!
        with self.assertRaises(InfeasibleBitBudgetError):
            solver.solve_greedy_baseline(
                layers, sens, vram_cap_bytes=int(round(23.2 * GIB_BYTES)), max_total_kl=6.0e-4
            )

    def test_exact_dp_strictly_beats_feasible_greedy_on_knapsack_trap(self) -> None:
        """Construct a classic MCKP knapsack trap where greedy finds a feasible suboptimal solution while Exact DP finds the strictly faster global optimum."""
        # 3 layers: layer 0 has a tempting medium speed/KL step consuming 60% of KL budget,
        # blocking layers 1 & 2 from each taking a 48%-KL high-payoff step (48%+48%=96% <= 100%).
        layers = tuple(
            LayerArchitectureSpec(
                layer_idx=i,
                layer_type="gated_deltanet",
                total_params=400_000_000,
                active_params=40_000_000 if i == 0 else 65_000_000,
                moe_params=380_000_000,
                dense_params=20_000_000,
                allowed_modes=(MODE_BF16, MODE_LUT2_STAGE1),
            )
            for i in range(3)
        )
        entries: dict[tuple[int, str], SensitivityEntry] = {}
        # Layer 0: kl=0.60e-3 (smaller active_params -> smaller lat saved, higher ratio if kl=0.52e-3)
        # Layers 1,2: kl=0.49e-3 each -> together 0.98e-3 <= 1.0e-3, saving FAR more total latency!
        kl_map = {0: 0.52e-3, 1: 0.49e-3, 2: 0.49e-3}
        for i in range(3):
            for mode in QUANT_MODES:
                kl_val = 0.0 if mode == MODE_BF16 else kl_map[i]
                entries[(i, mode)] = SensitivityEntry(i, "all", mode, kl_val, 0.001, 1e-3, 8)
        # Tweak layer 0 active_params so layer 0 has slightly BETTER per-KL ratio than 1 or 2 individually,
        # trapping myopic greedy into picking layer 0 alone instead of layers 1+2 together!
        layers = (
            LayerArchitectureSpec(0, "gated_deltanet", 400_000_000, 72_000_000, 380_000_000, 20_000_000, allowed_modes=(MODE_BF16, MODE_LUT2_STAGE1)),
            LayerArchitectureSpec(1, "gated_deltanet", 400_000_000, 62_000_000, 380_000_000, 20_000_000, allowed_modes=(MODE_BF16, MODE_LUT2_STAGE1)),
            LayerArchitectureSpec(2, "gated_deltanet", 400_000_000, 62_000_000, 380_000_000, 20_000_000, allowed_modes=(MODE_BF16, MODE_LUT2_STAGE1)),
        )
        sens = LayerSensitivityMatrix(3, entries, {}, (1e-3, 1e-3, 1e-3), 8)
        solver = LagrangianBitBudgetSolver(RTX5090_SM120A_EVOLVER_PROFILE)

        greedy_plan = solver.solve_greedy_baseline(layers, sens, max_total_kl=1.0e-3)
        exact_res = solver.solve(layers, sens, max_total_kl=1.0e-3)

        self.assertTrue(greedy_plan.feasible)
        self.assertTrue(exact_res.plan.feasible)
        self.assertTrue(exact_res.optimality_certified)
        self.assertEqual(greedy_plan.layer_modes, (MODE_LUT2_STAGE1, MODE_BF16, MODE_BF16))
        self.assertEqual(exact_res.plan.layer_modes, (MODE_BF16, MODE_LUT2_STAGE1, MODE_LUT2_STAGE1))
        self.assertLess(exact_res.plan.total_latency_ms, greedy_plan.total_latency_ms)
        self.assertGreater(exact_res.plan.throughput_tok_s, greedy_plan.throughput_tok_s)

    def test_40layer_qwen4_throughput_gain_and_distinct_5090_vs_spark_allocations(self) -> None:
        """Core Wave 38G quantitative proof across 40-layer Qwen4 on RTX 5090 (26 GiB) vs DGX Spark (100 GiB)."""
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)

        solver_5090 = LagrangianBitBudgetSolver(RTX5090_SM120A_EVOLVER_PROFILE)
        solver_spark = LagrangianBitBudgetSolver(SPARK_GB10_SM121A_EVOLVER_PROFILE)

        res_5090 = solver_5090.solve(layers, sens, max_total_kl=DEFAULT_MAX_TOTAL_KL)
        res_spark = solver_spark.solve(layers, sens, max_total_kl=DEFAULT_MAX_TOTAL_KL)

        p5090 = res_5090.plan
        pspark = res_spark.plan

        # 1. Strict hardware capacity & Zero-IQ-Loss KL <= 1e-3 guarantees
        self.assertTrue(p5090.feasible)
        self.assertTrue(pspark.feasible)
        self.assertLessEqual(p5090.total_gib, 26.0)
        self.assertLessEqual(pspark.total_gib, 100.0)
        self.assertLessEqual(p5090.total_kl, 1e-3 + 1e-12)
        self.assertLessEqual(pspark.total_kl, 1e-3 + 1e-12)
        self.assertTrue(res_5090.optimality_certified)
        self.assertTrue(res_spark.optimality_certified)

        # 2. >= 30%-60% throughput gain vs uniform FP8 AND uniform NVFP4 at <= 1e-3 KL (strictly lower KL than NVFP4!)
        cmp5090_fp8 = res_5090.baselines["uniform_fp8_dense"]
        cmp5090_nv4 = res_5090.baselines["uniform_nvfp4_dense"]
        self.assertGreaterEqual(cmp5090_fp8.throughput_gain_pct, 50.0)
        self.assertGreaterEqual(cmp5090_nv4.throughput_gain_pct, 45.0)
        self.assertLess(p5090.total_kl, cmp5090_nv4.baseline_total_kl)
        self.assertFalse(cmp5090_fp8.baseline_vram_feasible)  # Uniform FP8 overflows 26 GiB 5090!

        cmpspark_fp8 = res_spark.baselines["uniform_fp8_dense"]
        cmpspark_nv4 = res_spark.baselines["uniform_nvfp4_dense"]
        self.assertGreaterEqual(cmpspark_fp8.throughput_gain_pct, 50.0)
        self.assertGreaterEqual(cmpspark_nv4.throughput_gain_pct, 40.0)
        self.assertLess(pspark.total_kl, cmpspark_nv4.baseline_total_kl)
        self.assertTrue(cmpspark_fp8.baseline_vram_feasible)  # Uniform FP8 fits in 100 GiB Spark!

        # 3. ALSO prove >= 30% throughput gain at IDENTICAL or LOWER KL than uniform FP8 itself!
        uniform_fp8_kl = solver_5090.evaluate_uniform_baseline(layers, sens, MODE_FP8_DENSE).total_kl
        iso_5090 = solver_5090.solve(layers, sens, max_total_kl=uniform_fp8_kl)
        iso_spark = solver_spark.solve(layers, sens, max_total_kl=uniform_fp8_kl)
        self.assertLessEqual(iso_5090.plan.total_kl, uniform_fp8_kl + 1e-12)
        self.assertLessEqual(iso_5090.plan.total_gib, 26.0)
        self.assertGreaterEqual(iso_5090.baselines["uniform_fp8_dense"].throughput_gain_pct, 30.0)
        self.assertGreaterEqual(iso_5090.baselines["uniform_nvfp4_dense"].throughput_gain_pct, 30.0)

        self.assertLessEqual(iso_spark.plan.total_kl, uniform_fp8_kl + 1e-12)
        self.assertLessEqual(iso_spark.plan.total_gib, 100.0)
        self.assertGreaterEqual(iso_spark.baselines["uniform_fp8_dense"].throughput_gain_pct, 30.0)

        # 4. Prove genuinely DISTINCT bit-optimal allocations for RTX 5090 vs DGX Spark!
        self.assertNotEqual(p5090.layer_modes, pspark.layer_modes)
        diff_layers = sum(a != b for a, b in zip(p5090.layer_modes, pspark.layer_modes))
        self.assertGreaterEqual(diff_layers, 15)
        # RTX 5090 pushes insensitive mid-depth DeltaNet layers to lut2_stage1 (3.36 TB/s) while protecting edges
        self.assertGreaterEqual(p5090.mode_counts[MODE_LUT2_STAGE1], 15)
        for edge_idx in (0, 1, 38, 39):
            self.assertIn(p5090.layer_modes[edge_idx], (MODE_BF16, MODE_FP8_DENSE))
        # DGX Spark picks bandwidth-optimal mix (fp8_sparse_2_4 / lut2_stage2 / fp8_dense)
        self.assertEqual(pspark.mode_counts[MODE_LUT2_STAGE1], 0)
        self.assertGreaterEqual(
            pspark.mode_counts[MODE_FP8_SPARSE_2_4] + pspark.mode_counts[MODE_LUT2_STAGE2], 30
        )

    def test_infeasible_budgets_and_thermal_caps_fail_closed(self) -> None:
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        solver = LagrangianBitBudgetSolver(RTX5090_SM120A_EVOLVER_PROFILE)

        # VRAM cap smaller than fixed overhead or minimum possible 2.0625 bpw model -> fail-closed
        with self.assertRaises(InfeasibleBitBudgetError):
            solver.solve(layers, sens, vram_cap_gib=2.0)
        with self.assertRaises(InfeasibleBitBudgetError):
            solver.solve(layers, sens, vram_cap_gib=6.0)

        # Thermal cap enforcement on both silicon profiles
        roof_5090 = BlackwellRooflineModel(RTX5090_SM120A_EVOLVER_PROFILE)
        roof_spark = BlackwellRooflineModel(SPARK_GB10_SM121A_EVOLVER_PROFILE)
        self.assertGreater(roof_5090.layer_latency_ms(layers[0], MODE_FP8_DENSE, temp_c=81.0), 0.0)
        with self.assertRaises(ThermalEnvelopeError):
            roof_5090.layer_latency_ms(layers[0], MODE_FP8_DENSE, temp_c=83.0)
        with self.assertRaises(ThermalEnvelopeError):
            roof_spark.layer_latency_ms(layers[0], MODE_FP8_DENSE, temp_c=76.0)
        with self.assertRaises(ValueError):
            roof_spark.layer_latency_ms(layers[0], MODE_FP8_DENSE, temp_c=float("nan"))

        # Profile alias resolution
        self.assertEqual(select_evolver_silicon_profile("rtx5090").name, "rtx5090_sm120a")
        self.assertEqual(select_evolver_silicon_profile("sm_121a").name, "spark_gb10_sm121a")
        with self.assertRaises(ValueError):
            select_evolver_silicon_profile("unknown_gpu")


class ClosedLoopRollbackAndReceiptTamperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="helix-iq-evolver-")
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_closed_loop_promotion_rollback_and_sha256_tamper_rejection(self) -> None:
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        evolver = BlackwellMetaIQEvolver(
            RTX5090_SM120A_EVOLVER_PROFILE,
            layers=layers,
            state_dir=self.tmpdir,
            max_total_kl=1e-3,
        )
        evolver.load_sensitivity_matrix(sens)

        # 1. Valid candidate passes held-out KL <= 1e-3, top1=1.0, and zero benchmark regression -> PROMOTED!
        ref_good, cand_good, targets = _make_heldout_logits(32, 24, noise_scale=0.015, seed=101)
        res_ok = evolver.evolve_step(
            ref_logits=ref_good,
            candidate_logits=cand_good,
            target_ids=targets,
            baseline_benchmark_scores={"gpqa_diamond": 0.72, "math_500": 0.91, "humaneval": 0.89},
            candidate_benchmark_scores={"gpqa_diamond": 0.72, "math_500": 0.91, "humaneval": 0.89},
            gpu_temp_c=68.0,
        )
        self.assertTrue(res_ok.promoted)
        self.assertFalse(res_ok.rolled_back)
        self.assertIsNotNone(res_ok.receipt)
        self.assertIsNotNone(res_ok.receipt_path)

        expected_path = Path(self.tmpdir) / "iq_evolver" / "rtx5090_sm120a" / "allocation.json"
        self.assertEqual(Path(res_ok.receipt_path), expected_path)
        self.assertTrue(expected_path.is_file())

        loaded = evolver.load_persisted_receipt()
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.receipt_sha256, res_ok.receipt.receipt_sha256)
        self.assertEqual(loaded.generation, 1)

        digest_after_gen1 = evolver.state_digest()
        modes_gen1 = evolver.active_plan.layer_modes

        # 2. Degraded candidate (held-out KL spikes above 1e-3) -> FAIL-CLOSED ROLLBACK!
        ref_bad, cand_high_kl, _ = _make_heldout_logits(32, 24, noise_scale=0.85, seed=102)
        res_kl_fail = evolver.evolve_step(
            ref_logits=ref_bad,
            candidate_logits=cand_high_kl,
            target_ids=targets,
        )
        self.assertFalse(res_kl_fail.promoted)
        self.assertTrue(res_kl_fail.rolled_back)
        self.assertIn("heldout_kl", res_kl_fail.reason)
        self.assertEqual(evolver.active_plan.layer_modes, modes_gen1)
        self.assertEqual(evolver.active_receipt.receipt_sha256, loaded.receipt_sha256)
        # Note: rollbacks counter increments after restore; profiler/plan/receipt remain untouched
        self.assertEqual(res_kl_fail.state_digest_before, res_kl_fail.state_digest_after)
        self.assertEqual(res_kl_fail.state_digest_after, digest_after_gen1)

        # 3. Degraded candidate with held-out KL regression vs active (even if <= 1e-3!) -> FAIL-CLOSED ROLLBACK!
        ref_reg, cand_reg, _ = _make_heldout_logits(32, 24, noise_scale=0.06, seed=103)
        res_reg = evolver.evolve_step(
            ref_logits=ref_reg,
            candidate_logits=cand_reg,
            target_ids=targets,
        )
        self.assertFalse(res_reg.promoted)
        self.assertTrue(res_reg.rolled_back)
        self.assertIn("regressed", res_reg.reason)

        # 4. Degraded candidate with benchmark accuracy drop (MATH-500 drops 0.91 -> 0.89) -> FAIL-CLOSED ROLLBACK!
        res_acc_fail = evolver.evolve_step(
            ref_logits=ref_good,
            candidate_logits=cand_good,
            target_ids=targets,
            baseline_benchmark_scores={"gpqa_diamond": 0.72, "math_500": 0.91, "humaneval": 0.89},
            candidate_benchmark_scores={"gpqa_diamond": 0.72, "math_500": 0.89, "humaneval": 0.89},
        )
        self.assertFalse(res_acc_fail.promoted)
        self.assertTrue(res_acc_fail.rolled_back)
        self.assertIn("benchmark_accuracy_dropped:math_500", res_acc_fail.reason)

        # 5. Degraded candidate with argmax accuracy drop -> FAIL-CLOSED ROLLBACK!
        ref_f, cand_f, tgt_f = _make_heldout_logits(32, 24, noise_scale=0.005, flip_argmax_count=2, seed=104)
        val_flip = verify_allocation_on_heldout(ref_f, cand_f, target_ids=tgt_f, max_total_kl=0.5)
        self.assertFalse(val_flip.passed)

        # 6. NaN logits -> FAIL-CLOSED ROLLBACK!
        bad_nan = [list(r) for r in cand_good]
        bad_nan[0][0] = float("nan")
        res_nan = evolver.evolve_step(ref_logits=ref_good, candidate_logits=bad_nan)
        self.assertFalse(res_nan.promoted)
        self.assertTrue(res_nan.rolled_back)
        self.assertEqual(evolver.active_plan.layer_modes, modes_gen1)

        # 7. Thermal hysteresis pause on RTX 5090 (83C pauses -> 79C stays latched -> 76C resumes!)
        res_hot = evolver.evolve_step(ref_logits=ref_good, candidate_logits=cand_good, gpu_temp_c=83.0)
        self.assertEqual(res_hot.status, "thermal_paused")
        self.assertTrue(evolver.thermal_latched)
        res_warm = evolver.evolve_step(ref_logits=ref_good, candidate_logits=cand_good, gpu_temp_c=79.0)
        self.assertEqual(res_warm.status, "thermal_paused")
        # Now cool to 76C (<= 77C resume): promote gen 2 with strictly lower heldout KL (0.0!)
        res_gen2 = evolver.evolve_step(ref_logits=ref_good, candidate_logits=ref_good, gpu_temp_c=76.0)
        self.assertTrue(res_gen2.promoted)
        self.assertEqual(res_gen2.receipt.generation, 2)
        self.assertEqual(res_gen2.receipt.parent_receipt_sha256, loaded.receipt_sha256)

        # 8. SHA-256 Receipt Tamper Rejection Proof!
        raw_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        # 8a. Flip a single layer mode on disk without re-signing -> rejected!
        tampered_mode = dict(raw_doc)
        tampered_mode["layer_modes"] = list(raw_doc["layer_modes"])
        tampered_mode["layer_modes"][0] = MODE_LUT2_STAGE1
        expected_path.write_text(json.dumps(tampered_mode), encoding="utf-8")
        with self.assertRaises(AllocationReceiptTamperError):
            evolver.load_persisted_receipt()
        # Store must refuse to silently overwrite tampered receipt on save!
        with self.assertRaises(AllocationReceiptTamperError):
            AllocationReceiptStore(self.tmpdir).save(res_gen2.receipt)

        # 8b. Re-sign a forged receipt claiming VRAM > cap -> STILL rejected by semantic invariant check!
        forged = dict(raw_doc)
        forged["total_bytes"] = int(forged["vram_cap_bytes"]) + 1024
        payload_no_sha = {k: v for k, v in forged.items() if k != "receipt_sha256"}
        forged["receipt_sha256"] = hashlib.sha256(
            json.dumps(payload_no_sha, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        with self.assertRaises(AllocationReceiptTamperError):
            verify_allocation_receipt(forged)

        # 8c. Profile mismatch rejection (loading 5090 receipt as Spark) -> rejected!
        with self.assertRaises(AllocationReceiptTamperError):
            verify_allocation_receipt(raw_doc, expected_silicon_profile="spark_gb10_sm121a")


class Wave37GAndWave38CIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="helix-iq-evo-w37g-")
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def test_wave37g_idle_scheduler_and_wave38c_hotconverter_end_to_end(self) -> None:
        from qwen_learning.idle_gpu_self_distill_scheduler import (
            IdleGPUSelfDistillScheduler,
            RTX5090_IDLE_PROFILE,
            verify_ledger_integrity,
        )

        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        evolver = BlackwellMetaIQEvolver(
            RTX5090_SM120A_EVOLVER_PROFILE,
            layers=layers,
            state_dir=self.tmpdir,
            max_total_kl=1e-3,
        )

        # Duck-typed Wave 38C BlackwellLUT2MoEHotConverter stub
        class _MockHotConverter:
            def __init__(self) -> None:
                self.received_directives: dict[int, dict[str, object]] | None = None

            def apply_layer_directives(self, directives: dict[int, dict[str, object]]) -> dict[str, int]:
                self.received_directives = dict(directives)
                return {
                    "stage1": sum(1 for d in directives.values() if d["mode"] == MODE_LUT2_STAGE1),
                    "stage2": sum(1 for d in directives.values() if d["mode"] == MODE_LUT2_STAGE2),
                }

        hot_conv = _MockHotConverter()
        ref_logits, good_cand, targets = _make_heldout_logits(24, 16, noise_scale=0.01, seed=38)
        _, bad_cand, _ = _make_heldout_logits(24, 16, noise_scale=0.90, seed=39)
        eval_state = {"degrade": False}

        def _trace_source() -> dict[str, object]:
            return {"sensitivity_matrix": sens}

        def _val_eval(plan) -> dict[str, object]:
            return {
                "ref_logits": ref_logits,
                "candidate_logits": bad_cand if eval_state["degrade"] else good_cand,
                "target_ids": targets,
            }

        job = build_iq_evolve_idle_job(
            evolver,
            trace_source=_trace_source,
            val_eval_fn=_val_eval,
            hot_converter=hot_conv,
            max_round_ms=150.0,
        )

        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=self.tmpdir,
            silicon_profile=RTX5090_IDLE_PROFILE,
            min_idle_seconds=0.0,
            min_cooldown_seconds=0.0,
            temp_provider=lambda: 65.0,
        )
        scheduler.register_job(job)

        # 1. Foreground chat lease MUST strictly block idle evolution (`0` overlaps!)
        with scheduler.acquire_foreground("chat"):
            blocked = scheduler.run_once()
            self.assertIsNone(blocked)
            self.assertEqual(evolver.promotions, 0)

        # 2. Once foreground releases, idle micro-round runs -> promotes + stages Wave 38C directives!
        outcome1 = scheduler.run_once()
        self.assertIsNotNone(outcome1)
        self.assertTrue(outcome1.promoted)
        self.assertEqual(outcome1.status, "promoted")
        self.assertEqual(evolver.promotions, 1)
        self.assertIsNotNone(hot_conv.received_directives)
        self.assertEqual(len(hot_conv.received_directives), 40)
        # Verify Wave 38C directive semantics
        s1_dirs = [d for d in hot_conv.received_directives.values() if d["mode"] == MODE_LUT2_STAGE1]
        self.assertGreaterEqual(len(s1_dirs), 15)
        self.assertTrue(all(d["convert_to_lut2"] and d["residual_mode"] == "none" and d["allow_stage2_escalation"] for d in s1_dirs))

        # 3. Degraded candidate inside Wave 37G rolls back fail-closed with zero state drift!
        eval_state["degrade"] = True
        digest_before = evolver.state_digest()
        outcome2 = scheduler.run_once()
        self.assertIsNotNone(outcome2)
        self.assertFalse(outcome2.promoted)
        self.assertTrue(outcome2.rolled_back)
        self.assertEqual(evolver.state_digest(), digest_before)

        # 4. Verify Wave 37G SHA-256 ledger integrity & /health telemetry
        tel_sched = scheduler.get_scheduler_telemetry()
        self.assertEqual(tel_sched["foreground_overlap_violations"], 0)
        ledger_info = verify_ledger_integrity(self.tmpdir)
        self.assertTrue(ledger_info["ok"])

        tel_evo = evolver.get_telemetry()
        self.assertEqual(tel_evo["silicon_profile"], "rtx5090_sm120a")
        self.assertEqual(tel_evo["promotions"], 1)
        self.assertIsNotNone(tel_evo["active_receipt_sha256"])

    def test_spark_gb10_isolated_receipt_and_75c_thermal_guard(self) -> None:
        """Verify Spark GB10 persists under its own profile directory & enforces 75C/70C thermal hysteresis."""
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        ref_l, cand_l, tgt = _make_heldout_logits(24, 16, noise_scale=0.01, seed=75)

        evo_5090 = BlackwellMetaIQEvolver("rtx5090", layers=layers, state_dir=self.tmpdir)
        evo_spark = BlackwellMetaIQEvolver("spark", layers=layers, state_dir=self.tmpdir)
        evo_5090.load_sensitivity_matrix(sens)
        evo_spark.load_sensitivity_matrix(sens)

        # Spark pauses at 76C (> 75C), stays latched at 72C (> 70C resume), resumes cleanly at 69.5C!
        r_hot = evo_spark.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, gpu_temp_c=76.0)
        self.assertEqual(r_hot.status, "thermal_paused")
        self.assertTrue(evo_spark.thermal_latched)
        r_hyst = evo_spark.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, gpu_temp_c=72.0)
        self.assertEqual(r_hyst.status, "thermal_paused")
        r_nan = evo_spark.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, gpu_temp_c=float("nan"))
        self.assertEqual(r_nan.status, "thermal_paused")

        r_5090 = evo_5090.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, target_ids=tgt, gpu_temp_c=72.0)
        r_spark = evo_spark.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, target_ids=tgt, gpu_temp_c=69.5)
        self.assertTrue(r_5090.promoted)
        self.assertTrue(r_spark.promoted)

        p5090 = Path(self.tmpdir) / "iq_evolver" / "rtx5090_sm120a" / "allocation.json"
        pspark = Path(self.tmpdir) / "iq_evolver" / "spark_gb10_sm121a" / "allocation.json"
        self.assertTrue(p5090.is_file())
        self.assertTrue(pspark.is_file())
        rec_5090 = verify_allocation_receipt(p5090, expected_silicon_profile="rtx5090_sm120a")
        rec_spark = verify_allocation_receipt(pspark, expected_silicon_profile="spark_gb10_sm121a")
        self.assertNotEqual(rec_5090.layer_modes, rec_spark.layer_modes)

    def test_mid_step_preemption_and_callback_exceptions_roll_back_zero_drift(self) -> None:
        layers = build_qwen4_40layer_specs()
        sens = simulate_qwen4_sensitivity_profile(layers)
        evolver = BlackwellMetaIQEvolver("rtx5090", layers=layers, state_dir=self.tmpdir)
        evolver.load_sensitivity_matrix(sens)

        ref_l, cand_l, _ = _make_heldout_logits(16, 12, noise_scale=0.01, seed=55)
        ok = evolver.evolve_step(ref_logits=ref_l, candidate_logits=cand_l)
        self.assertTrue(ok.promoted)
        base_modes = evolver.active_plan.layer_modes
        base_sha = evolver.active_receipt.receipt_sha256

        # Preemption before solve
        pre0 = evolver.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, preempt_check=lambda: True)
        self.assertEqual(pre0.status, "preempted")
        self.assertEqual(evolver.active_receipt.receipt_sha256, base_sha)

        # Preemption right after solve
        calls = {"n": 0}

        def _preempt_second() -> bool:
            calls["n"] += 1
            return calls["n"] >= 2

        pre1 = evolver.evolve_step(ref_logits=ref_l, candidate_logits=cand_l, preempt_check=_preempt_second)
        self.assertEqual(pre1.status, "preempted")
        self.assertTrue(pre1.rolled_back)
        self.assertEqual(pre1.state_digest_before, pre1.state_digest_after)

        # Exception inside val_eval_fn -> fail-closed rollback!
        def _boom(_plan):
            raise RuntimeError("simulated validation GPU fault")

        err1 = evolver.evolve_step(val_eval_fn=_boom)
        self.assertEqual(err1.status, "rolled_back")
        self.assertTrue(err1.rolled_back)
        self.assertEqual(err1.state_digest_before, err1.state_digest_after)
        self.assertEqual(evolver.active_plan.layer_modes, base_modes)

        # Exception inside hot_converter.apply_layer_directives -> fail-closed rollback!
        class _FailingConverter:
            def apply_layer_directives(self, _d):
                raise OSError("simulated cache write fault")

        err2 = evolver.evolve_step(
            ref_logits=ref_l,
            candidate_logits=ref_l,
            hot_converter=_FailingConverter(),
        )
        self.assertEqual(err2.status, "rolled_back")
        self.assertTrue(err2.rolled_back)
        self.assertEqual(err2.state_digest_before, err2.state_digest_after)
        self.assertEqual(evolver.active_receipt.receipt_sha256, base_sha)

    def test_torch_tensor_interop_matches_python_reference(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this environment")

        layers = build_qwen4_40layer_specs(num_layers=4)
        ref_l, cand_l, tgt = _make_heldout_logits(12, 10, noise_scale=0.02, seed=88)
        kl_py = compute_logit_kl_divergence(ref_l, cand_l)
        kl_pt = compute_logit_kl_divergence(torch.tensor(ref_l), torch.tensor(cand_l))
        self.assertAlmostEqual(kl_py, kl_pt, places=5)

        val_pt = verify_allocation_on_heldout(
            torch.tensor(ref_l),
            torch.tensor(cand_l),
            target_ids=torch.tensor(tgt, dtype=torch.long),
            max_total_kl=1e-2,
        )
        self.assertTrue(val_pt.passed)
        self.assertEqual(val_pt.heldout_top1_agreement, 1.0)

        profiler = LayerSensitivityProfiler(layers)
        h_tensors = [torch.randn(6, 16, generator=torch.Generator().manual_seed(10 + i)) for i in range(4)]
        mat = profiler.observe_trace(h_tensors, torch.tensor(ref_l[:6]))
        self.assertEqual(mat.num_layers, 4)
        self.assertEqual(mat.get(0, MODE_BF16).delta_kl, 0.0)


if __name__ == "__main__":
    unittest.main()
