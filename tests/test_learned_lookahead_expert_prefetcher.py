"""Wave 37B Quantitative Proof Tests for `LearnedLookaheadExpertPrefetcher`.

Verifies:
  1. Strictly lazy `torch` imports in a fresh subprocess + AST static check + LF (`CR=0`) +
     zero unregistered `HELIX_*` tokens.
  2. Strict `<= 2.0 MiB` resident memory ceiling across all 40 Qwen4 layers (`D=2048, E=256,
     K=8, r=16`, sparse top-16 Markov table), zero dynamic shadow-weight bloat, and fail-closed
     `PrefetcherMemoryBudgetError` on overflow.
  3. Full 40-layer Qwen4 MoE simulation (`30` GatedDeltaNet + `10` Full-Attention) with
     correlated cross-layer routing and hard domain shifts (`prose -> python_code -> math`):
       - Cold-start recall starts near random (`~3%`).
       - Fast online learning reaches `>= 88%` Top-8 recall within `<= 60` tokens.
       - Clean adaptation back to `>= 88%` Top-8 recall after BOTH domain shifts!
  4. Mathematically `0.0` exact MoE output error (`0.000000%` IQ loss): true MoE router is
     always 100% authoritative even under cold/adversarial prefetch predictions.
  5. Dual-silicon profiles (`RTX 5090 sm_120a` `96 MiB` L2 `K_pre=10` vs `DGX Spark sm_121a`
     `<= 75 C` `K_pre=8` unified LPDDR5X) and smooth thermal throttling/cutoff.
  6. Adaptive break-even recall gate & fail-closed zero-overhead bypass on pure random noise
     (`0` L2 cache lines polluted).
  7. Real Blackwell 256B L2 prefetch PTX (`sm_120a` & `sm_121a`) validation, negative controls,
     and real zero-spill `ptxas` compilation when `ptxas` is installed.
  8. Quantitative GDDR7/LPDDR5X -> L2 latency hiding roofline (`ms/tok` saved).
  9. Atomic SHA-256 checkpoint persistence under `<state_dir>/expert_prefetcher/` with
     fail-closed tamper, path-traversal, and config-mismatch rejection.
 10. In-memory snapshot/restore rollback safety (Wave 37G idle optimizer integration) and
     fail-closed input validation.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from qwen_learning.learned_lookahead_expert_prefetcher import (
    CHECKPOINT_SCHEMA,
    DEFAULT_FP8_EXPERT_BYTES,
    DEFAULT_NVFP4_EXPERT_BYTES,
    DEFAULT_QWEN4_HIDDEN_DIM,
    DEFAULT_QWEN4_LAYERS,
    DEFAULT_QWEN4_NUM_EXPERTS,
    DEFAULT_QWEN4_TOP_K,
    LATEST_POINTER_SCHEMA,
    MAX_PREDICTOR_MEMORY_BYTES,
    PTX_L2_PREFETCH_LINE_BYTES,
    RTX5090_PREFETCH_PROFILE,
    SPARK_GB10_PREFETCH_PROFILE,
    VALID_PTX_PREFETCH_MODES,
    BlackwellPrefetchScheduler,
    BlackwellPTXL2PrefetchHelper,
    CrossLayerPredictorConfig,
    CrossLayerRouterPredictor,
    LearnedLookaheadExpertPrefetcher,
    PrefetcherCheckpointIntegrityError,
    PrefetcherMemoryBudgetError,
    compile_l2_prefetch_ptx_if_available,
    compute_breakeven_recall,
    emit_blackwell_l2_prefetch_ptx,
    estimate_prefetch_latency_savings,
    select_prefetch_silicon_profile,
    validate_l2_prefetch_ptx,
    verify_prefetcher_checkpoint_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "learned_lookahead_expert_prefetcher.py"
TEST_PATH = Path(__file__).resolve()


def _build_qwen4_40layer_simulation(
    *,
    num_layers: int = DEFAULT_QWEN4_LAYERS,
    hidden_dim: int = DEFAULT_QWEN4_HIDDEN_DIM,
    num_experts: int = DEFAULT_QWEN4_NUM_EXPERTS,
    top_k: int = DEFAULT_QWEN4_TOP_K,
    n_modes: int = 12,
    seed: int = 777,
):
    """Build a realistic 40-layer Qwen4 MoE (30 GatedDeltaNet + 10 Attention) router simulator."""
    import torch

    g = torch.Generator().manual_seed(seed)
    inv_sqrt_d = 1.0 / math.sqrt(hidden_dim)

    domain_bases: dict[str, torch.Tensor] = {}
    for d_name in ("prose", "python_code", "math"):
        raw = torch.randn((n_modes, hidden_dim), generator=g)
        q, _ = torch.linalg.qr(raw.T, mode="reduced")
        domain_bases[d_name] = q.T.contiguous()  # [n_modes, D]

    layer_types = tuple("attention" if ((l + 1) % 4 == 0) else "deltanet" for l in range(num_layers))
    layer_routers: list[torch.Tensor] = []
    layer_deltas: list[tuple[torch.Tensor, torch.Tensor]] = []

    for l in range(num_layers):
        w = torch.randn((num_experts, hidden_dim), generator=g) * (0.15 * inv_sqrt_d)
        for d_idx, d_name in enumerate(("prose", "python_code", "math")):
            base = domain_bases[d_name]
            pool_start = (d_idx * 80 + l * 11) % num_experts
            for m in range(n_modes):
                for k_i in range(top_k):
                    eid = (pool_start + m * 3 + k_i) % num_experts
                    w[eid] += (0.90 + 0.08 * (top_k - k_i)) * base[m]
        w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-6)
        layer_routers.append(w)

        u_d = torch.randn((hidden_dim, 8), generator=g) * inv_sqrt_d
        v_d = torch.randn((8, hidden_dim), generator=g) * inv_sqrt_d * (
            0.22 if layer_types[l] == "deltanet" else 0.36
        )
        layer_deltas.append((u_d, v_d))

    return domain_bases, layer_routers, layer_deltas, layer_types


class HygieneAndLazyImportTests(unittest.TestCase):
    """Verify zero top-level heavy imports, strict LF endings, and zero unregistered env tokens."""

    def test_strictly_lazy_torch_import_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.learned_lookahead_expert_prefetcher as m\n"
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'\n"
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'\n"
            "cfg = m.CrossLayerPredictorConfig()\n"
            "assert cfg.estimate_memory_bytes() <= m.MAX_PREDICTOR_MEMORY_BYTES\n"
            "ptx = m.emit_blackwell_l2_prefetch_ptx(arch='sm_120a')\n"
            "assert m.validate_l2_prefetch_ptx(ptx, expected_arch='sm_120a')['valid']\n"
            "rep = m.estimate_prefetch_latency_savings(m.RTX5090_PREFETCH_PROFILE, [0.92] * 40)\n"
            "assert rep.latency_saved_ms_per_tok > 0.0\n"
            "assert 'torch' not in sys.modules, 'config/PTX/roofline unexpectedly imported torch!'\n"
            "assert 'triton' not in sys.modules, 'config/PTX/roofline unexpectedly imported triton!'\n"
            "print('LAZY_OK')\n"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("LAZY_OK", proc.stdout)

    def test_ast_has_no_top_level_heavy_imports(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden = {"torch", "triton", "numpy"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    self.assertNotIn(root, forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                self.assertNotIn(root, forbidden)

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR found in {path.name}; must be strict LF")
        text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens in {MODULE_PATH.name}: {tokens}")


class MemoryBudgetTests(unittest.TestCase):
    """Verify strict <= 2.0 MiB memory cap across all 40 Qwen4 layers."""

    def test_40_layer_qwen4_footprint_strictly_under_2mib_and_constant_during_learning(self) -> None:
        import torch

        cfg = CrossLayerPredictorConfig(
            num_layers=40,
            hidden_dim=2048,
            num_experts=256,
            top_k=8,
            rank=16,
            markov_top_k=16,
        )
        est = cfg.estimate_memory_bytes()
        self.assertLessEqual(est, MAX_PREDICTOR_MEMORY_BYTES)
        self.assertLess(est, 2_000_000)  # Even strictly under 2.0 decimal MB!

        pref = LearnedLookaheadExpertPrefetcher(cfg, profile=RTX5090_PREFETCH_PROFILE)
        measured_before = pref.memory_bytes
        self.assertEqual(measured_before, est)
        self.assertLessEqual(measured_before, 2 * 1024 * 1024)

        # Exercise online learning across layers; verify zero shadow-tensor bloat!
        g = torch.Generator().manual_seed(11)
        for step in range(25):
            h = torch.randn((2048,), generator=g)
            layer = step % 40
            true_ids = [(step * 3 + k) % 256 for k in range(8)]
            pref.observe_true_routing(layer, h, true_ids)

        measured_after = pref.memory_bytes
        self.assertEqual(measured_after, measured_before)
        self.assertTrue(pref.telemetry()["within_memory_budget"])

    def test_memory_budget_overflow_fails_closed(self) -> None:
        # Rank 32 across 40 layers of D=2048 exceeds 2.0 MiB even in int8!
        with self.assertRaises(PrefetcherMemoryBudgetError):
            CrossLayerPredictorConfig(
                num_layers=40,
                hidden_dim=2048,
                num_experts=256,
                top_k=8,
                rank=32,
                markov_top_k=16,
            )

        # Tight custom ceiling also fails closed
        with self.assertRaises(PrefetcherMemoryBudgetError):
            CrossLayerPredictorConfig(
                num_layers=40,
                hidden_dim=2048,
                num_experts=256,
                top_k=8,
                rank=16,
                max_memory_bytes=1024 * 1024,  # 1.0 MiB cap
            )


class OnlineLearningAndDomainShiftProofTests(unittest.TestCase):
    """Quantitative 40-layer Qwen4 MoE proof: cold ~3% -> >= 88% in <= 60 tokens + domain shifts."""

    def test_40_layer_qwen4_fast_learning_domain_shifts_and_latency_hiding(self) -> None:
        import torch

        domain_bases, layer_routers, layer_deltas, layer_types = _build_qwen4_40layer_simulation()
        self.assertEqual(layer_types.count("deltanet"), 30)
        self.assertEqual(layer_types.count("attention"), 10)

        cfg = CrossLayerPredictorConfig(
            num_layers=40,
            hidden_dim=2048,
            num_experts=256,
            top_k=8,
            rank=16,
            markov_top_k=16,
            layer_types=layer_types,
        )
        pref = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=RTX5090_PREFETCH_PROFILE,
            expert_bytes=DEFAULT_NVFP4_EXPERT_BYTES,
        )
        self.assertLessEqual(pref.memory_bytes, MAX_PREDICTOR_MEMORY_BYTES)

        g = torch.Generator().manual_seed(909)
        inv_sqrt_d = 1.0 / math.sqrt(2048)

        domain_results: dict[str, dict[str, float]] = {}
        first_token_prose_recall = 0.0

        for dom_name in ("prose", "python_code", "math"):
            base = domain_bases[dom_name]
            n_modes = base.shape[0]
            rec8_per_tok: list[float] = []
            rec10_per_tok: list[float] = []
            cov_per_tok: list[float] = []

            for t in range(60):
                # Continuous 3-mode mixture + isotropic noise (realistic contextual residual stream)
                m0 = (t * 5 + int(torch.randint(0, n_modes, (1,), generator=g).item())) % n_modes
                m1 = (m0 + 1 + int(torch.randint(0, 3, (1,), generator=g).item())) % n_modes
                m2 = (m0 + 4) % n_modes
                h = (
                    0.80 * base[m0]
                    + 0.42 * base[m1]
                    + 0.22 * base[m2]
                    + 0.14 * inv_sqrt_d * torch.randn((2048,), generator=g)
                )
                h = h / h.norm()

                layer_r8: list[float] = []
                layer_r10: list[float] = []
                layer_cov: list[float] = []
                prev_true = None

                for l in range(40):
                    pref.prefetch_for_next_layer(l, h, prev_topk_ids=prev_true)
                    u_d, v_d = layer_deltas[l]
                    ns = (0.05 if layer_types[l] == "deltanet" else 0.10) * inv_sqrt_d
                    h_mid = h + (h @ u_d) @ v_d + ns * torch.randn((2048,), generator=g)
                    h_mid = h_mid / h_mid.norm()

                    true_ids = torch.topk(h_mid @ layer_routers[l].T, k=8).indices
                    obs = pref.observe_true_routing(l, h, true_ids, prev_topk_ids=prev_true)

                    layer_r8.append(obs.recall_at_k)
                    layer_r10.append(obs.recall_at_k_pre)
                    layer_cov.append(obs.markov_coverage)
                    prev_true = true_ids
                    h = h_mid

                rec8_per_tok.append(sum(layer_r8) / 40.0)
                rec10_per_tok.append(sum(layer_r10) / 40.0)
                cov_per_tok.append(sum(layer_cov) / 40.0)

            if dom_name == "prose":
                first_token_prose_recall = rec8_per_tok[0]

            tail_r8 = sum(rec8_per_tok[-15:]) / 15.0
            tail_r10 = sum(rec10_per_tok[-15:]) / 15.0
            tail_cov = sum(cov_per_tok[-15:]) / 15.0
            domain_results[dom_name] = {
                "tok1_r8": rec8_per_tok[0],
                "tail_r8": tail_r8,
                "tail_r10": tail_r10,
                "tail_markov_cov": tail_cov,
            }

        # 1. Cold-start token 1 is near random (~3.125%, strictly < 15%)
        self.assertLess(first_token_prose_recall, 0.15)

        # 2. All 3 domains (initial prose + python_code shift + math shift) converge >= 88% in <= 60 tokens!
        for dom_name, stats in domain_results.items():
            with self.subTest(domain=dom_name):
                self.assertGreaterEqual(
                    stats["tail_r8"],
                    0.88,
                    f"{dom_name} Top-8 recall {stats['tail_r8']:.4f} < 0.88 within 60 tokens",
                )
                self.assertGreaterEqual(
                    stats["tail_r10"],
                    0.90,
                    f"{dom_name} Top-10 recall {stats['tail_r10']:.4f} < 0.90 within 60 tokens",
                )
                self.assertGreater(stats["tail_markov_cov"], 0.80)

        # 3. Scheduler engaged all 40 layers and estimates genuine positive latency savings!
        tel = pref.telemetry()
        self.assertEqual(tel["active_layers"], 40)
        self.assertEqual(tel["bypassed_layers"], 0)
        self.assertEqual(tel["iq_loss_pct"], 0.0)
        self.assertGreater(tel["prefetches_issued"], 0)
        self.assertGreater(tel["cache_lines_256b_prefetched"], 0)

        lat_5090_nvfp4 = pref.estimate_latency_savings(expert_bytes=DEFAULT_NVFP4_EXPERT_BYTES)
        self.assertGreater(lat_5090_nvfp4.latency_saved_ms_per_tok, 0.25)
        self.assertGreater(lat_5090_nvfp4.speedup_factor, 1.40)

        lat_5090_fp8 = pref.estimate_latency_savings(expert_bytes=DEFAULT_FP8_EXPERT_BYTES)
        self.assertGreater(lat_5090_fp8.latency_saved_ms_per_tok, 0.45)

        per_layer_rec = [pref.scheduler.rolling_recall_at_k_pre(l) for l in range(40)]
        lat_spark_nvfp4 = estimate_prefetch_latency_savings(
            SPARK_GB10_PREFETCH_PROFILE,
            per_layer_rec,
            expert_bytes=DEFAULT_NVFP4_EXPERT_BYTES,
            layer_types=layer_types,
        )
        self.assertGreater(lat_spark_nvfp4.latency_saved_ms_per_tok, 1.30)
        self.assertGreater(lat_spark_nvfp4.speedup_factor, 2.00)


class ZeroIQLossProofTests(unittest.TestCase):
    """Prove exact 0.0 MoE numerical output error across cold, wrong, and warm prefetches."""

    def test_exact_zero_moe_output_error_authoritative_true_router(self) -> None:
        import torch
        import torch.nn.functional as F

        num_layers, D, E, K, inter = 8, 64, 32, 4, 16
        g = torch.Generator().manual_seed(31415)

        routers = [torch.randn((E, D), generator=g) for _ in range(num_layers)]
        w_gate = [torch.randn((E, inter, D), generator=g) * 0.1 for _ in range(num_layers)]
        w_up = [torch.randn((E, inter, D), generator=g) * 0.1 for _ in range(num_layers)]
        w_down = [torch.randn((E, D, inter), generator=g) * 0.1 for _ in range(num_layers)]

        def make_true_router(layer_idx: int):
            w_r = routers[layer_idx]

            def _route(h_post: torch.Tensor):
                logits = h_post @ w_r.T
                top_vals, top_idx = torch.topk(logits, k=K, dim=-1)
                top_w = torch.softmax(top_vals, dim=-1)
                return top_idx, top_w

            return _route

        def make_expert_fwd(layer_idx: int):
            wg, wu, wd = w_gate[layer_idx], w_up[layer_idx], w_down[layer_idx]

            def _fwd(h_post: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor):
                acc = torch.zeros_like(h_post)
                for slot in range(K):
                    eid = int(top_idx[slot].item())
                    wt = top_w[slot]
                    gate = F.silu(h_post @ wg[eid].T)
                    up = h_post @ wu[eid].T
                    out = (gate * up) @ wd[eid].T
                    acc = acc + wt * out
                return acc

            return _fwd

        cfg = CrossLayerPredictorConfig(
            num_layers=num_layers,
            hidden_dim=D,
            num_experts=E,
            top_k=K,
            rank=8,
            markov_top_k=8,
        )
        pref = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=RTX5090_PREFETCH_PROFILE,
            min_warmup_observations=2,
            breakeven_recall_override=0.10,  # Force active even on noisy/wrong early predictions!
        )

        max_abs_err = 0.0
        for tok in range(30):
            h_prev = torch.randn((D,), generator=g)
            h_base = h_prev.clone()
            h_pref = h_prev.clone()
            for l in range(num_layers):
                route_fn = make_true_router(l)
                expert_fn = make_expert_fwd(l)
                attn_delta = 0.2 * torch.randn((D,), generator=g)
                h_post_base = h_base + attn_delta
                h_post_pref = h_pref + attn_delta

                # Baseline (no prefetcher)
                t_idx_b, t_w_b = route_fn(h_post_base)
                y_base = expert_fn(h_post_base, t_idx_b, t_w_b)

                # With LearnedLookaheadExpertPrefetcher (passing expert table tensor!)
                y_pref, _plan, _obs = pref.execute_moe_with_prefetch(
                    l,
                    h_pref,
                    h_post_pref,
                    true_router_fn=route_fn,
                    expert_forward_fn=expert_fn,
                    expert_table=w_gate[l],
                    expert_bytes=inter * D * 4,
                )

                err = float((y_base - y_pref).abs().max().item())
                max_abs_err = max(max_abs_err, err)
                self.assertTrue(torch.equal(y_base, y_pref), f"Bit drift at tok={tok}, layer={l}")

                h_base = h_post_base + y_base
                h_pref = h_post_pref + y_pref

        self.assertEqual(max_abs_err, 0.0)


class SiliconProfilesThermalAndBypassTests(unittest.TestCase):
    """Verify RTX 5090 vs DGX Spark budgets, <= 75 C thermal guard, and random-noise bypass."""

    def test_dual_silicon_profiles_and_spark_thermal_ladder(self) -> None:
        p5090 = select_prefetch_silicon_profile("rtx5090")
        pspark = select_prefetch_silicon_profile("spark")
        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.l2_cache_bytes, 96 * 1024 * 1024)
        self.assertEqual(p5090.prefetch_k, 10)
        self.assertFalse(p5090.unified_memory)

        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.prefetch_k, 8)
        self.assertTrue(pspark.unified_memory)
        self.assertEqual(pspark.thermal_cap_c, 75.0)

        # Spark <= 75 C thermal ladder: normal 8 -> throttled 4 -> hard cutoff 0 above 75 C
        self.assertEqual(pspark.effective_prefetch_k(temp_c=68.0), 8)
        self.assertEqual(pspark.effective_prefetch_k(temp_c=72.0), 4)
        self.assertEqual(pspark.effective_prefetch_k(temp_c=75.0), 4)
        self.assertEqual(pspark.effective_prefetch_k(temp_c=75.1), 0)

        # RTX 5090 thermal ladder: normal 10 -> throttled 5 -> hard cutoff 0 above 82 C
        self.assertEqual(p5090.effective_prefetch_k(temp_c=70.0), 10)
        self.assertEqual(p5090.effective_prefetch_k(temp_c=80.0), 5)
        self.assertEqual(p5090.effective_prefetch_k(temp_c=82.5), 0)

        # Invalid profile fails closed
        with self.assertRaises(ValueError):
            select_prefetch_silicon_profile("nonexistent-gpu")

    def test_random_noise_triggers_fail_closed_zero_pollution_bypass(self) -> None:
        import torch

        cfg = CrossLayerPredictorConfig(
            num_layers=8,
            hidden_dim=128,
            num_experts=256,
            top_k=8,
            rank=16,
            markov_top_k=16,
        )
        pref = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=RTX5090_PREFETCH_PROFILE,
            min_warmup_observations=4,
        )
        g = torch.Generator().manual_seed(12345)

        for _ in range(40):
            for l in range(8):
                h = torch.randn((128,), generator=g)
                plan = pref.prefetch_for_next_layer(l, h)
                self.assertFalse(plan.should_prefetch)
                self.assertEqual(plan.prefetched_ids, ())
                self.assertEqual(plan.cache_lines_256b, 0)
                # Completely random uncorrelated Top-8 experts
                true_ids = torch.randperm(256, generator=g)[:8]
                pref.observe_true_routing(l, h, true_ids)

        tel = pref.telemetry()
        self.assertEqual(tel["active_layers"], 0)
        self.assertEqual(tel["bypassed_layers"], 8)
        self.assertEqual(tel["prefetches_issued"], 0)
        self.assertEqual(tel["cache_lines_256b_prefetched"], 0)
        self.assertEqual(tel["bytes_prefetched"], 0)
        self.assertEqual(tel["latency_report"]["latency_saved_ms_per_tok"], 0.0)

    def test_scheduler_hysteresis_and_thermal_bypass_transitions(self) -> None:
        sched = BlackwellPrefetchScheduler(
            SPARK_GB10_PREFETCH_PROFILE,
            num_layers=2,
            rolling_window=8,
            min_warmup_observations=4,
        )
        # Warmup bypass for first 3 observations even with recall=1.0
        for _ in range(3):
            sched.record_outcome(0, recall_at_k=1.0, recall_at_k_pre=1.0)
            plan = sched.schedule_prefetch(0, [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertFalse(plan.should_prefetch)
            self.assertTrue(plan.reason.startswith("warmup_bypass"))

        # 4th observation unlocks layer 0
        sched.record_outcome(0, recall_at_k=1.0, recall_at_k_pre=1.0)
        plan_ok = sched.schedule_prefetch(0, list(range(10)), temp_c=68.0)
        self.assertTrue(plan_ok.should_prefetch)
        self.assertEqual(plan_ok.k_pre, 8)  # Spark K_pre = 8!

        # Thermal spike above 75 C bypasses immediately without resetting recall history
        plan_hot = sched.schedule_prefetch(0, list(range(10)), temp_c=76.0)
        self.assertFalse(plan_hot.should_prefetch)
        self.assertTrue(plan_hot.reason.startswith("thermal_cap_bypass"))
        self.assertEqual(sched.thermal_bypasses, 1)

        # Cooling to 73.5 C throttles smoothly to K_pre=4
        plan_warm = sched.schedule_prefetch(0, list(range(10)), temp_c=73.5)
        self.assertTrue(plan_warm.should_prefetch)
        self.assertEqual(plan_warm.k_pre, 4)

        # Collapse recall -> hysteresis gate trips fail-closed bypass
        for _ in range(8):
            sched.record_outcome(0, recall_at_k=0.05, recall_at_k_pre=0.05)
        plan_drop = sched.schedule_prefetch(0, list(range(10)), temp_c=65.0)
        self.assertFalse(plan_drop.should_prefetch)
        self.assertTrue(plan_drop.reason.startswith("below_breakeven_recall_bypass"))

    def test_low_recall_unbypassed_proves_why_breakeven_gate_is_needed(self) -> None:
        br = compute_breakeven_recall(RTX5090_PREFETCH_PROFILE, k_true=8, k_pre=10)
        self.assertGreater(br, 0.25)
        self.assertLess(br, 0.75)

        # Forcing active prefetch at 3% random recall hurts latency (negative savings)
        bad_rep = estimate_prefetch_latency_savings(
            RTX5090_PREFETCH_PROFILE,
            [0.03] * 40,
            per_layer_active=[True] * 40,
        )
        self.assertLess(bad_rep.latency_saved_ms_per_tok, 0.0)

        # Bypassing at 3% recall gives exact 0.0 overhead
        safe_rep = estimate_prefetch_latency_savings(
            RTX5090_PREFETCH_PROFILE,
            [0.03] * 40,
            per_layer_active=[False] * 40,
        )
        self.assertEqual(safe_rep.latency_saved_ms_per_tok, 0.0)


class BlackwellPTXPrefetchTests(unittest.TestCase):
    """Verify real Blackwell 256B L2 prefetch PTX emission, validation, and zero-spill ptxas."""

    def test_all_ptx_modes_validate_and_compile_zero_spill_on_both_archs(self) -> None:
        for arch in ("sm_120a", "sm_121a"):
            for mode in VALID_PTX_PREFETCH_MODES:
                with self.subTest(arch=arch, mode=mode):
                    ptx = emit_blackwell_l2_prefetch_ptx(arch=arch, prefetch_mode=mode)
                    info = validate_l2_prefetch_ptx(ptx, expected_arch=arch)
                    self.assertTrue(info["valid"])
                    self.assertTrue(info["read_only_verified"])
                    self.assertEqual(info["smem_ops"], 0)
                    self.assertGreaterEqual(info["prefetch_l2_instructions"], 4)

                    comp = compile_l2_prefetch_ptx_if_available(arch=arch, prefetch_mode=mode)
                    self.assertTrue(comp["valid"])
                    self.assertEqual(comp["lmem_bytes"], 0)
                    self.assertEqual(comp["spill_stores"], 0)
                    self.assertEqual(comp["spill_loads"], 0)
                    if comp["compiled"]:
                        self.assertTrue(comp["zero_spill_verified"])
                        self.assertGreater(comp["cubin_size_bytes"], 0)

    def test_ptx_validator_rejects_mutating_or_malformed_ptx(self) -> None:
        good = emit_blackwell_l2_prefetch_ptx(arch="sm_120a")
        # Inject forbidden global write
        bad_store = good.replace("ret;", "st.global.u32 [%rd9], %r0;\n    ret;")
        with self.assertRaises(ValueError):
            validate_l2_prefetch_ptx(bad_store)

        # Inject forbidden SMEM read
        bad_smem = good.replace("ret;", "ld.shared.u32 %r0, [%rd9];\n    ret;")
        with self.assertRaises(ValueError):
            validate_l2_prefetch_ptx(bad_smem)

        # Arch mismatch
        with self.assertRaises(ValueError):
            validate_l2_prefetch_ptx(good, expected_arch="sm_121a")

        # Missing prefetch instruction
        no_prefetch = ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry k() {\n ret;\n}\n"
        with self.assertRaises(ValueError):
            validate_l2_prefetch_ptx(no_prefetch)

    def test_ptx_helper_dispatch_accounts_exact_256b_cache_lines_without_mutating_table(self) -> None:
        import torch

        helper = BlackwellPTXL2PrefetchHelper(RTX5090_PREFETCH_PROFILE)
        table = torch.arange(32 * 512, dtype=torch.int32).reshape(32, 512)
        before = table.clone()
        res = helper.dispatch_prefetch(
            [0, 5, 11, 27],
            expert_table=table,
            expert_bytes=2048,
        )
        self.assertTrue(res["dispatched"])
        self.assertEqual(res["k_pre"], 4)
        self.assertEqual(res["bytes_prefetched"], 4 * 2048)
        self.assertEqual(res["cache_lines_256b"], 4 * (2048 // PTX_L2_PREFETCH_LINE_BYTES))
        self.assertTrue(torch.equal(table, before))


class AtomicSHA256PersistenceAndSnapshotTests(unittest.TestCase):
    """Verify atomic SHA-256 checkpoints under `<state_dir>/expert_prefetcher/` and fail-closed checks."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="helix-expert-prefetch-")
        self.addCleanup(shutil.rmtree, self.tmp_dir, True)

    def test_atomic_checkpoint_roundtrip_pruning_and_tamper_rejection(self) -> None:
        import torch

        cfg = CrossLayerPredictorConfig(
            num_layers=4,
            hidden_dim=64,
            num_experts=32,
            top_k=4,
            rank=8,
            markov_top_k=8,
        )
        pref = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=RTX5090_PREFETCH_PROFILE,
            state_dir=self.tmp_dir,
            keep_checkpoints=2,
            min_warmup_observations=2,
        )
        g = torch.Generator().manual_seed(55)
        probes: list[torch.Tensor] = []
        for step in range(16):
            h = torch.randn((64,), generator=g)
            probes.append(h)
            for l in range(4):
                true_ids = [(l * 4 + (step % 2) * 2 + k) % 32 for k in range(4)]
                pref.observe_true_routing(l, h, true_ids)

        # Save 3 versions -> verify pruning keeps only latest 2 & zero leftover .tmp files
        p1 = pref.save_checkpoint(metadata={"tag": "v1"})
        p2 = pref.save_checkpoint(metadata={"tag": "v2"})
        p3 = pref.save_checkpoint(metadata={"tag": "v3"})
        ckpt_dir = Path(self.tmp_dir) / "expert_prefetcher"
        self.assertTrue(ckpt_dir.is_dir())
        self.assertFalse(p1.exists())
        self.assertTrue(p2.is_file())
        self.assertTrue(p3.is_file())
        self.assertEqual(list(ckpt_dir.glob("*.tmp")), [])

        verified = verify_prefetcher_checkpoint_integrity(self.tmp_dir)
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["checkpoint_version"], 3)
        self.assertEqual(verified["manifest"]["schema"], CHECKPOINT_SCHEMA)
        latest_doc = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
        self.assertEqual(latest_doc["schema"], LATEST_POINTER_SCHEMA)

        # Reload into fresh instance -> exact bit-identical predictions & scheduler state
        fresh = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=RTX5090_PREFETCH_PROFILE,
            state_dir=self.tmp_dir,
            min_warmup_observations=2,
        )
        fresh.load_checkpoint()
        self.assertEqual(fresh.version, 3)
        for l in range(4):
            pred_orig = pref.predictor.predict_topk(l, probes[-1], k_pre=6)
            pred_load = fresh.predictor.predict_topk(l, probes[-1], k_pre=6)
            self.assertEqual(pred_orig.predicted_ids, pred_load.predicted_ids)
            self.assertAlmostEqual(
                pref.scheduler.rolling_recall(l),
                fresh.scheduler.rolling_recall(l),
                places=6,
            )

        # Snapshot live tensors of `fresh` to prove tamper attempts NEVER mutate live state!
        live_before = fresh.predictor.state_tensors_cpu()

        # Tamper Control 1: single byte flip in weights .pt file
        weights_file = Path(verified["weights_path"])
        orig_w_bytes = weights_file.read_bytes()
        tampered_w = bytearray(orig_w_bytes)
        tampered_w[-1] ^= 0xFF
        weights_file.write_bytes(bytes(tampered_w))
        with self.assertRaises(PrefetcherCheckpointIntegrityError):
            fresh.load_checkpoint()
        weights_file.write_bytes(orig_w_bytes)  # restore

        # Tamper Control 2: modify manifest metadata without updating manifest_sha256
        manifest_file = Path(verified["manifest_path"])
        orig_m_bytes = manifest_file.read_bytes()
        m_doc = json.loads(orig_m_bytes.decode("utf-8"))
        m_doc["metadata"]["tag"] = "forged"
        manifest_file.write_text(json.dumps(m_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaises(PrefetcherCheckpointIntegrityError):
            fresh.load_checkpoint()
        manifest_file.write_bytes(orig_m_bytes)  # restore

        # Tamper Control 3: path traversal in latest.json
        latest_file = ckpt_dir / "latest.json"
        orig_l_bytes = latest_file.read_bytes()
        l_doc = json.loads(orig_l_bytes.decode("utf-8"))
        l_doc["manifest_file"] = "../escape.json"
        latest_file.write_text(json.dumps(l_doc), encoding="utf-8")
        with self.assertRaises(PrefetcherCheckpointIntegrityError):
            verify_prefetcher_checkpoint_integrity(self.tmp_dir)
        latest_file.write_bytes(orig_l_bytes)  # restore

        # Tamper Control 4: config mismatch fails closed
        other_cfg = CrossLayerPredictorConfig(
            num_layers=4, hidden_dim=64, num_experts=32, top_k=4, rank=4, markov_top_k=8
        )
        other_pref = LearnedLookaheadExpertPrefetcher(other_cfg, state_dir=self.tmp_dir)
        with self.assertRaises(PrefetcherCheckpointIntegrityError):
            other_pref.load_checkpoint()

        # Confirm live tensors of `fresh` remained 100% untouched across all failed loads!
        live_after = fresh.predictor.state_tensors_cpu()
        for k in live_before:
            self.assertTrue(torch.equal(live_before[k], live_after[k]))

    def test_in_memory_snapshot_restore_zero_drift_and_input_validation(self) -> None:
        import torch

        cfg = CrossLayerPredictorConfig(
            num_layers=2, hidden_dim=32, num_experts=16, top_k=4, rank=4, markov_top_k=4
        )
        pref = LearnedLookaheadExpertPrefetcher(cfg)
        h = torch.randn((32,))
        pref.observe_true_routing(0, h, [0, 1, 2, 3])
        snap = pref.snapshot_state()
        before_tensors = pref.predictor.state_tensors_cpu()

        # Mutate state heavily
        for step in range(10):
            pref.observe_true_routing(0, torch.randn((32,)), [8, 9, 10, 11])
            pref.observe_true_routing(1, torch.randn((32,)), [12, 13, 14, 15])

        # Restore snapshot -> bit-exact zero drift!
        pref.restore_state(snap)
        after_tensors = pref.predictor.state_tensors_cpu()
        for k in before_tensors:
            self.assertTrue(torch.equal(before_tensors[k], after_tensors[k]))

        # Fail-closed input validation
        bad_nan = torch.zeros((32,))
        bad_nan[0] = float("nan")
        with self.assertRaises(ValueError):
            pref.observe_true_routing(0, bad_nan, [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            pref.observe_true_routing(99, h, [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            pref.observe_true_routing(0, h, [0, 1, 2, 999])
        with self.assertRaises(ValueError):
            pref.observe_true_routing(0, h, [])
        with self.assertRaises(ValueError):
            pref.prefetch_for_next_layer(0, h, temp_c=float("nan"))

    def test_decode_shapes_b1_bf16_fp16_and_spark_profile_online_run(self) -> None:
        import torch

        cfg = CrossLayerPredictorConfig(
            num_layers=4, hidden_dim=64, num_experts=32, top_k=4, rank=8, markov_top_k=8
        )
        pref = LearnedLookaheadExpertPrefetcher(
            cfg,
            profile=SPARK_GB10_PREFETCH_PROFILE,
            min_warmup_observations=4,
        )
        g = torch.Generator().manual_seed(2025)
        vec = torch.randn((64,), generator=g)
        vec = vec / vec.norm()

        # Verify [1, D] bf16 and [1, 1, D] fp16 B=1 decode tensors work seamlessly
        for step in range(12):
            h_in = vec.unsqueeze(0).to(torch.bfloat16) if step % 2 == 0 else vec.view(1, 1, 64).to(torch.float16)
            for l in range(4):
                pref.prefetch_for_next_layer(l, h_in, temp_c=68.0)
                pref.observe_true_routing(l, h_in, torch.tensor([[l * 4, l * 4 + 1, l * 4 + 2, l * 4 + 3]]))

        tel = pref.telemetry()
        self.assertEqual(tel["profile"], SPARK_GB10_PREFETCH_PROFILE.name)
        self.assertEqual(tel["active_layers"], 4)
        self.assertGreaterEqual(tel["mean_recall_at_k"], 0.90)


if __name__ == "__main__":
    unittest.main()
