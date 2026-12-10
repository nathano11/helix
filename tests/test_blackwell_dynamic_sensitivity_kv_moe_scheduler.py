"""Wave 41F tests: Online Fisher-Entropy Dynamic Precision KV & Adaptive
Speculative Depth Controller (`DynamicSensitivityKVMoEController`).

Covers:
  - Strict zero-heavy-import hygiene (`torch`, `triton`, `transformers`, `numpy`)
  - Strict LF line endings, trailing newline, zero unregistered env switches
  - Separate bit-optimal & depth-optimal RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`) profiles
  - Real `ptxas` compilation for `sm_120a` & `sm_121a` with `0 B` spill (`lmem == 0`)
  - Exact FP64 parity (`max_abs_err <= 1e-5`) for `hlx_token_entropy_kurtosis_f32`
    across FP32/BF16, ties, NaNs, extreme shifts, and outlier hidden states
  - Zero-sync `CUDAGraph` capture/replay invariance, `< 10 us` CTA probe latency,
    and strict `< 12 MB` peak VRAM on live RTX 5090
  - Mathematically bounded KV allocator: `100.0%` needle recall (`0` demoted below FP8),
    cumulative `KL <= 5e-4` fail-closed invariant (batch + streaming), `>= 2.2x` BW cut
  - Closed-form speculative depth controller (`d* in {1, 2, 4, 6, 8}`) strictly beating
    every fixed depth `d in {1, 2, 4, 6, 8}` on BOTH RTX 5090 and DGX Spark
  - Drop-in `attach_to_qwen4_runtime(runtime)` + JSON-serializable `telemetry()`
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import qwen_learning.blackwell_dynamic_sensitivity_kv_moe_scheduler as mod
from qwen_learning.blackwell_dynamic_sensitivity_kv_moe_scheduler import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_KL_BUDGET,
    DGX_SPARK_SENSITIVITY_PROFILE,
    KV_PRECISION_TIERS,
    KV_TIER_E8_LUT2,
    KV_TIER_FP8,
    KV_TIER_FP16,
    KV_TIER_NVFP4,
    PROBE_KERNEL_NAME,
    PROBE_METRICS_DIM,
    RTX5090_SENSITIVITY_PROFILE,
    SPECULATIVE_DEPTH_CHOICES,
    AdaptiveSpeculativeDepthController,
    BlackwellPTXAssembler,
    BlackwellSensitivityProbeEngine,
    DynamicSensitivityKVMoEController,
    FisherKVPrecisionAllocator,
    KVPageObservation,
    TokenSensitivityMetrics,
    discover_ptxas,
    emit_token_entropy_kurtosis_ptx,
    is_cuda_visible_env_enabled,
    ref_token_entropy_kurtosis_f64,
    resolve_silicon_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_dynamic_sensitivity_kv_moe_scheduler.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_cuda_torch() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        return discover_ptxas() is not None
    except Exception:
        return False


def _build_mixed_needle_code_prose_pages(num_pages: int = 512) -> list[KVPageObservation]:
    """Construct a realistic mixed needle-in-haystack + code + prose + filler KV trace."""
    stride = max(20, num_pages // 8)
    needle_ids = {min(num_pages - 4, 18 + k * stride) for k in range(8)}
    pages: list[KVPageObservation] = []
    for i in range(num_pages):
        if i < 2:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.22,
                    token_entropy_nats=1.20,
                    top1_margin=0.60,
                    hidden_kurtosis=12.0,
                    value_energy=1.50,
                    key_novelty=0.80,
                    is_sink=True,
                    tag="sink",
                )
            )
        elif i in needle_ids:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.065,
                    token_entropy_nats=3.10,
                    top1_margin=0.20,
                    hidden_kurtosis=24.0,
                    value_energy=1.40,
                    key_novelty=0.88,
                    is_needle=True,
                    tag="needle",
                )
            )
        elif i >= num_pages - 2:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.040,
                    token_entropy_nats=1.40,
                    top1_margin=0.55,
                    hidden_kurtosis=3.0,
                    value_energy=1.00,
                    key_novelty=0.30,
                    is_recent=True,
                    tag="recent",
                )
            )
        elif i % 5 == 0:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.026,
                    token_entropy_nats=1.90,
                    top1_margin=0.40,
                    hidden_kurtosis=6.5,
                    value_energy=1.20,
                    key_novelty=0.42,
                    tag="code_reasoning",
                )
            )
        elif i % 3 == 0:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.011,
                    token_entropy_nats=1.10,
                    top1_margin=0.65,
                    hidden_kurtosis=2.0,
                    value_energy=1.00,
                    key_novelty=0.22,
                    tag="prose",
                )
            )
        else:
            pages.append(
                KVPageObservation(
                    page_id=i,
                    layer_idx=i % 10,
                    num_tokens=16,
                    attention_mass=0.0025,
                    token_entropy_nats=0.35,
                    top1_margin=0.88,
                    hidden_kurtosis=0.4,
                    value_energy=0.85,
                    key_novelty=0.08,
                    tag="filler",
                )
            )
    return pages


class _FakeTextConfig:
    num_hidden_layers = 40
    hidden_size = 2048
    vocab_size = 151936


class _FakeQwen4Runtime:
    def __init__(self, arch: str = ARCH_RTX5090, device: str = "cpu") -> None:
        self.device = device
        self._hardware_profile = {"arch": arch}
        self.text_config = _FakeTextConfig()


# =============================================================================
# 1. Hygiene, File Format & Zero-Heavy-Import Tests
# =============================================================================
class HygieneAndImportTests(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_dynamic_sensitivity_kv_moe_scheduler as m\n"
            "for heavy in ('torch', 'triton', 'transformers'):\n"
            "    assert heavy not in sys.modules, f'eager import detected: {heavy}'\n"
            "assert m.PROBE_KERNEL_NAME == 'hlx_token_entropy_kurtosis_f32'\n"
            "print('OK')\n"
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
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK", proc.stdout)

    def test_strict_lf_trailing_newline_and_no_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path.name}")

        # Module file must contain zero HELIX_* tokens so settings registry stays 100% clean
        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens in module: {tokens}")


# =============================================================================
# 2. Silicon Profiles & Rate-Distortion Convexity Tests
# =============================================================================
class SiliconProfileAndTierTests(unittest.TestCase):
    def test_precision_tiers_strictly_convex_and_ordered(self) -> None:
        bpws = [t.effective_bpw for t in KV_PRECISION_TIERS]
        sigmas = [t.sigma_q_sq for t in KV_PRECISION_TIERS]
        self.assertEqual(bpws, [2.06, 4.25, 8.00, 16.00])
        self.assertEqual(sigmas[-1], 0.0)
        for i in range(len(sigmas) - 1):
            self.assertGreater(sigmas[i], sigmas[i + 1])

        for prof in (RTX5090_SENSITIVITY_PROFILE, DGX_SPARK_SENSITIVITY_PROFILE):
            s01, s12, s23 = prof.tier_transition_slopes()
            self.assertGreater(s01, 0.0)
            self.assertLess(s01, s12)
            self.assertLess(s12, s23)

    def test_rtx5090_and_dgx_spark_profiles_are_strictly_distinct(self) -> None:
        p5090 = resolve_silicon_profile("sm_120a")
        pspark = resolve_silicon_profile("sm_121a")
        self.assertIs(p5090, RTX5090_SENSITIVITY_PROFILE)
        self.assertIs(pspark, DGX_SPARK_SENSITIVITY_PROFILE)
        self.assertEqual(p5090.memory_kind, "GDDR7")
        self.assertEqual(pspark.memory_kind, "LPDDR5X")
        self.assertGreater(p5090.memory_bandwidth_gb_s, pspark.memory_bandwidth_gb_s * 5.0)
        self.assertEqual(pspark.thermal_cap_c, 75.0)
        self.assertNotEqual(p5090.tier_transition_slopes(), pspark.tier_transition_slopes())
        self.assertNotAlmostEqual(
            p5090.verify_to_draft_ratio(4),
            pspark.verify_to_draft_ratio(4),
            places=2,
        )
        # Thermal capping diverges strictly at 73.5 C (unthrottled on 5090, capped on Spark)
        self.assertEqual(p5090.allowed_speculative_depths(temp_c=73.5), SPECULATIVE_DEPTH_CHOICES)
        self.assertEqual(pspark.allowed_speculative_depths(temp_c=73.5), (1, 2, 4))
        self.assertEqual(pspark.allowed_speculative_depths(temp_c=75.5), (1,))

        with self.assertRaises(ValueError):
            resolve_silicon_profile("unknown_gpu_999")


# =============================================================================
# 3. PTX Emission & Exact FP64 CPU Reference Tests
# =============================================================================
class PTXAndCPUReferenceTests(unittest.TestCase):
    def test_emit_ptx_for_sm120a_and_sm121a(self) -> None:
        ptx_120 = emit_token_entropy_kurtosis_ptx(arch=ARCH_RTX5090)
        ptx_121 = emit_token_entropy_kurtosis_ptx(arch=ARCH_DGX_SPARK)
        self.assertIn(".target sm_120a", ptx_120)
        self.assertIn(".target sm_121a", ptx_121)
        for ptx in (ptx_120, ptx_121):
            self.assertIn(f".visible .entry {PROBE_KERNEL_NAME}", ptx)
            self.assertIn("ld.global.v4.f32", ptx)
            self.assertIn("shfl.sync.bfly.b32", ptx)
            self.assertIn("ex2.approx.f32", ptx)

        with self.assertRaises(ValueError):
            emit_token_entropy_kurtosis_ptx(arch="sm_50")

    def test_ref_entropy_margin_kurtosis_exact_identities(self) -> None:
        import numpy as np  # noqa: PLC0415

        # 1. Uniform logits -> H == ln(V), p1 == p2 == 1/V, margin == 0
        v_unif = 256
        out_u = ref_token_entropy_kurtosis_f64(np.zeros((1, v_unif), dtype=np.float32))
        self.assertAlmostEqual(float(out_u[0, 0]), math.log(v_unif), places=5)
        self.assertAlmostEqual(float(out_u[0, 1]), 1.0 / v_unif, places=6)
        self.assertAlmostEqual(float(out_u[0, 2]), 1.0 / v_unif, places=6)
        self.assertAlmostEqual(float(out_u[0, 3]), 0.0, places=6)
        self.assertAlmostEqual(float(out_u[0, 6]), 0.0, places=6)

        # 2. Sharply peaked logit -> H ~ 0, p1 ~ 1, margin ~ 1
        peaked = np.full((1, 512), -20.0, dtype=np.float32)
        peaked[0, 77] = 10.0
        out_p = ref_token_entropy_kurtosis_f64(peaked)
        self.assertLess(float(out_p[0, 0]), 1e-5)
        self.assertGreater(float(out_p[0, 1]), 0.99999)
        self.assertGreater(float(out_p[0, 3]), 0.99999)

        # 3. Exact top-2 tie -> p1 == p2, margin == 0, logit_gap == 0
        tied = np.full((1, 64), -10.0, dtype=np.float32)
        tied[0, 5] = 12.0
        tied[0, 41] = 12.0
        out_t = ref_token_entropy_kurtosis_f64(tied)
        self.assertAlmostEqual(float(out_t[0, 1]), 0.5, places=5)
        self.assertAlmostEqual(float(out_t[0, 2]), 0.5, places=5)
        self.assertAlmostEqual(float(out_t[0, 3]), 0.0, places=6)
        self.assertAlmostEqual(float(out_t[0, 0]), math.log(2.0), places=5)

        # 4. Shift invariance (+/- 1000) & NaN immunity
        rng = np.random.default_rng(7)
        base = rng.standard_normal((2, 1024)).astype(np.float32) * 2.0
        o0 = ref_token_entropy_kurtosis_f64(base)
        o_plus = ref_token_entropy_kurtosis_f64(base + 1000.0)
        o_minus = ref_token_entropy_kurtosis_f64(base - 1000.0)
        self.assertLess(float(np.max(np.abs(o0 - o_plus))), 1e-4)
        self.assertLess(float(np.max(np.abs(o0 - o_minus))), 1e-4)

        # 5. Hidden kurtosis: Bernoulli (+1/-1) has exact excess kurtosis == -2.0
        bern = np.array([[1.0 if i % 2 == 0 else -1.0 for i in range(1024)]], dtype=np.float32)
        out_b = ref_token_entropy_kurtosis_f64(None, bern)
        self.assertAlmostEqual(float(out_b[0, 4]), -2.0, places=5)
        self.assertAlmostEqual(float(out_b[0, 5]), 1.0, places=5)
        self.assertAlmostEqual(float(out_b[0, 7]), 1.0, places=5)

        # 6. Constant hidden state -> kurtosis == 0.0 (no NaN / div-by-zero)
        const_h = np.full((1, 256), 7.5, dtype=np.float32)
        out_c = ref_token_entropy_kurtosis_f64(None, const_h)
        self.assertEqual(float(out_c[0, 4]), 0.0)
        self.assertEqual(float(out_c[0, 5]), 0.0)
        self.assertAlmostEqual(float(out_c[0, 7]), 7.5, places=5)

        # 7. Outlier hidden state -> high positive excess kurtosis
        h_out = np.zeros((1, 2048), dtype=np.float32)
        h_out[0, :] = rng.standard_normal(2048).astype(np.float32)
        h_out[0, 11] = 40.0
        out_k = ref_token_entropy_kurtosis_f64(None, h_out)
        self.assertGreater(float(out_k[0, 4]), 200.0)

    def test_cpu_probe_engine_fallback(self) -> None:
        import numpy as np  # noqa: PLC0415

        eng = BlackwellSensitivityProbeEngine(arch=ARCH_RTX5090)
        logits = np.random.default_rng(11).standard_normal((3, 512)).astype(np.float32)
        hidden = np.random.default_rng(12).standard_normal((3, 256)).astype(np.float32)
        metrics = eng.probe_metrics(logits, hidden, backend="cpu")
        self.assertEqual(len(metrics), 3)
        for m in metrics:
            self.assertIsInstance(m, TokenSensitivityMetrics)
            self.assertGreaterEqual(m.entropy_nats, 0.0)
            self.assertGreaterEqual(m.top1_margin, 0.0)
            self.assertLessEqual(m.top1_margin, 1.0)
        self.assertEqual(eng.telemetry()["cpu_launches"], 1)


# =============================================================================
# 4. Mathematically Bounded Dynamic KV Bitwidth Allocator Tests (KL <= 5e-4)
# =============================================================================
class FisherKVPrecisionAllocatorTests(unittest.TestCase):
    def test_mixed_needle_code_prose_trace_100pct_recall_and_bw_cut(self) -> None:
        pages = _build_mixed_needle_code_prose_pages(512)
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            alloc = FisherKVPrecisionAllocator(profile=arch, kl_budget=DEFAULT_KL_BUDGET)
            summary = alloc.allocate_batch(pages)
            with self.subTest(arch=arch):
                self.assertTrue(summary.kl_budget_satisfied)
                self.assertLessEqual(summary.cumulative_kl_bound, DEFAULT_KL_BUDGET)
                self.assertEqual(summary.needle_recall_pct, 100.0)
                self.assertEqual(summary.needle_demoted_below_fp8, 0)
                self.assertEqual(summary.needle_total, 8)
                self.assertGreaterEqual(summary.kv_bandwidth_reduction_x, 2.2)
                # Ensure attention sinks and needles are strictly >= FP8
                for a in summary.allocations:
                    if a.tag == "sink":
                        self.assertEqual(a.tier.name, "FP16")
                    if a.is_needle:
                        self.assertGreaterEqual(a.tier.tier_id, KV_TIER_FP8.tier_id)
                # Ensure low-Fisher filler pages actually compressed to 2.06-4.25 bpw
                compressed_cnt = (
                    summary.tier_page_counts["E8_LUT2"] + summary.tier_page_counts["NVFP4"]
                )
                self.assertGreater(compressed_cnt, 400)

    def test_untagged_statistical_needles_protected_automatically(self) -> None:
        pages = _build_mixed_needle_code_prose_pages(128)
        # Inject an UNTAGGED needle (is_needle=False, but high attention + kurtosis + novelty)
        untagged_id = 53
        pages[untagged_id] = KVPageObservation(
            page_id=untagged_id,
            layer_idx=3,
            num_tokens=16,
            attention_mass=0.075,
            token_entropy_nats=3.20,
            top1_margin=0.15,
            hidden_kurtosis=22.0,
            value_energy=1.50,
            key_novelty=0.85,
            is_needle=False,
            tag="untagged_needle",
        )
        alloc = FisherKVPrecisionAllocator(profile=ARCH_RTX5090, kl_budget=DEFAULT_KL_BUDGET)
        summary = alloc.allocate_batch(pages)
        self.assertLessEqual(summary.cumulative_kl_bound, DEFAULT_KL_BUDGET)
        a_u = summary.allocations[untagged_id]
        self.assertTrue(a_u.protected)
        self.assertGreaterEqual(a_u.tier.tier_id, KV_TIER_FP8.tier_id)

    def test_fail_closed_under_adversarial_zero_and_tiny_kl_budgets(self) -> None:
        pages = _build_mixed_needle_code_prose_pages(128)
        alloc = FisherKVPrecisionAllocator(profile=ARCH_RTX5090, kl_budget=DEFAULT_KL_BUDGET)

        # Strict 0.0 KL budget -> every page must stay exact FP16 (KL == 0.0)
        s0 = alloc.allocate_batch(pages, kl_budget=0.0)
        self.assertTrue(s0.kl_budget_satisfied)
        self.assertEqual(s0.cumulative_kl_bound, 0.0)
        self.assertEqual(s0.tier_page_counts["FP16"], len(pages))

        # Very tight 1e-5 budget under extreme Fisher spikes -> still <= 1e-5 fail-closed!
        spiky = [
            KVPageObservation(
                page_id=i,
                attention_mass=0.04,
                token_entropy_nats=2.0,
                top1_margin=0.4,
                hidden_kurtosis=8.0,
                value_energy=2.0,
                key_novelty=0.5,
            )
            for i in range(64)
        ]
        stight = alloc.allocate_batch(spiky, kl_budget=1e-5)
        self.assertTrue(stight.kl_budget_satisfied)
        self.assertLessEqual(stight.cumulative_kl_bound, 1e-5)

    def test_streaming_online_allocator_maintains_kl_invariant_every_step(self) -> None:
        pages = _build_mixed_needle_code_prose_pages(256)
        alloc = FisherKVPrecisionAllocator(profile=ARCH_DGX_SPARK, kl_budget=DEFAULT_KL_BUDGET)
        for obs in pages:
            rec = alloc.allocate_page_online(obs, rebalance_on_pressure=True)
            if obs.is_needle:
                self.assertGreaterEqual(rec.tier.tier_id, KV_TIER_FP8.tier_id)
            snap = alloc.online_summary()
            self.assertLessEqual(snap.cumulative_kl_bound, DEFAULT_KL_BUDGET + 1e-15)
        final = alloc.online_summary()
        self.assertEqual(final.needle_recall_pct, 100.0)
        self.assertEqual(final.needle_demoted_below_fp8, 0)
        self.assertGreaterEqual(final.kv_bandwidth_reduction_x, 2.2)

    def test_rtx5090_vs_dgx_spark_produce_distinct_bit_optimal_allocations(self) -> None:
        # Smooth multi-regime Fisher spectrum straddling both E8->NVFP4 and NVFP4->FP8 slopes
        pages: list[KVPageObservation] = []
        for i in range(200):
            if i < 2:
                pages.append(KVPageObservation(i, attention_mass=0.2, is_sink=True))
            else:
                # Smoothly varying attention_mass spanning 0.004 .. 0.040
                frac = (i - 2) / 197.0
                attn = 0.004 * (10.0 ** frac)
                pages.append(
                    KVPageObservation(
                        page_id=i,
                        attention_mass=attn,
                        token_entropy_nats=0.5 + 1.8 * frac,
                        top1_margin=0.85 - 0.45 * frac,
                        hidden_kurtosis=0.5 + 6.0 * frac,
                        value_energy=1.0,
                        key_novelty=0.10 + 0.45 * frac,
                    )
                )
        s5090 = FisherKVPrecisionAllocator(profile=ARCH_RTX5090, kl_budget=3.5e-4).allocate_batch(pages)
        sspark = FisherKVPrecisionAllocator(profile=ARCH_DGX_SPARK, kl_budget=3.5e-4).allocate_batch(pages)
        self.assertLessEqual(s5090.cumulative_kl_bound, 3.5e-4)
        self.assertLessEqual(sspark.cumulative_kl_bound, 3.5e-4)
        # Profiles have strictly different optimal Lagrange multipliers & tier trade-off curves
        self.assertNotAlmostEqual(s5090.lagrange_lambda, sspark.lagrange_lambda, places=1)
        # RTX 5090 promotes more medium-Fisher pages out of E8_LUT2 into NVFP4 than DGX Spark
        self.assertGreaterEqual(
            s5090.tier_page_counts["NVFP4"],
            sspark.tier_page_counts["NVFP4"],
        )


# =============================================================================
# 5. Closed-Form Adaptive Speculative Depth Controller Tests
# =============================================================================
class AdaptiveSpeculativeDepthControllerTests(unittest.TestCase):
    def test_depth_regimes_cover_all_five_depths_monotonically(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            ctrl = AdaptiveSpeculativeDepthController(profile=arch)
            # High-entropy creative pivot -> d=1
            d_creative = ctrl.select_optimal_depth(entropy_nats=4.2, top1_margin=0.04, excess_kurtosis=12.0)
            self.assertEqual(d_creative.depth, 1, f"arch={arch} got {d_creative}")
            # Deterministic code/math chain -> d=8
            d_code = ctrl.select_optimal_depth(entropy_nats=0.05, top1_margin=0.98, excess_kurtosis=0.5)
            self.assertEqual(d_code.depth, 8, f"arch={arch} got {d_code}")

            # Sweep p_accept from 0.05 to 0.99: depth must be monotonically non-decreasing
            # and visit EVERY allowed depth in {1, 2, 4, 6, 8}!
            prev_d = 1
            seen: set[int] = set()
            for idx in range(5, 100):
                p = idx / 100.0
                dec = ctrl.select_optimal_depth(p_accept=p, record_telemetry=False)
                self.assertGreaterEqual(dec.depth, prev_d)
                prev_d = dec.depth
                seen.add(dec.depth)
            self.assertEqual(seen, set(SPECULATIVE_DEPTH_CHOICES), f"arch={arch} missing depths: {seen}")

    def test_adaptive_strictly_beats_every_fixed_depth_on_both_silicon_profiles(self) -> None:
        mixed_trace = (
            [0.18] * 300   # creative pivots (d*=1)
            + [0.62] * 300 # moderate prose (d*=2)
            + [0.82] * 250 # structured reasoning (d*=4)
            + [0.91] * 250 # confident code (d*=6)
            + [0.965] * 400 # deterministic math/code chains (d*=8)
        )
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            ctrl = AdaptiveSpeculativeDepthController(profile=arch)
            res_ana = ctrl.evaluate_policies_on_trace(mixed_trace)
            res_mc = ctrl.evaluate_policies_on_trace(mixed_trace, monte_carlo_seed=2026)
            with self.subTest(arch=arch, mode="analytical"):
                self.assertTrue(res_ana.strictly_beats_all_fixed)
                self.assertGreater(res_ana.speedup_vs_best_fixed, 1.08)
                for d_fix in (1, 2, 4, 6, 8):
                    self.assertGreater(res_ana.adaptive_tok_s, res_ana.fixed_depth_tok_s[d_fix])
            with self.subTest(arch=arch, mode="monte_carlo"):
                self.assertTrue(res_mc.strictly_beats_all_fixed)
                self.assertGreater(res_mc.speedup_vs_best_fixed, 1.06)
                for d_fix in (1, 2, 4, 6, 8):
                    self.assertGreater(res_mc.adaptive_tok_s, res_mc.fixed_depth_tok_s[d_fix])

    def test_dgx_spark_thermal_capping_and_kv_bw_coupling(self) -> None:
        c5090 = AdaptiveSpeculativeDepthController(profile=ARCH_RTX5090)
        cspark = AdaptiveSpeculativeDepthController(profile=ARCH_DGX_SPARK)

        # At 73.5 C: RTX 5090 unleashes d=8, while DGX Spark caps at d<=4 (<= 75 C thermal envelope)
        dec_5090 = c5090.select_optimal_depth(p_accept=0.97, temp_c=73.5)
        dec_spark = cspark.select_optimal_depth(p_accept=0.97, temp_c=73.5)
        self.assertEqual(dec_5090.depth, 8)
        self.assertFalse(dec_5090.thermal_capped)
        self.assertLessEqual(dec_spark.depth, 4)
        self.assertTrue(dec_spark.thermal_capped)

        # KV bandwidth reduction strictly speeds up expected tok/s
        d_uncomp = cspark.select_optimal_depth(p_accept=0.90, kv_bw_reduction=1.0)
        d_comp = cspark.select_optimal_depth(p_accept=0.90, kv_bw_reduction=4.0)
        self.assertGreater(d_comp.expected_tok_s, d_uncomp.expected_tok_s)

        # Online EMA outcome calibration stays bounded and tracks observed acceptance
        for _ in range(15):
            b = c5090.observe_verification_outcome(depth=4, accepted_draft_tokens=4, predicted_p_accept=0.5)
            self.assertGreaterEqual(b, -1.0)
            self.assertLessEqual(b, 1.0)
        self.assertGreater(c5090.telemetry()["calibration_bias"], 0.0)


# =============================================================================
# 6. Unified Controller & Qwen4 Runtime Attachment Tests
# =============================================================================
class UnifiedControllerAndWiringTests(unittest.TestCase):
    def test_end_to_end_cpu_controller_moe_hints_and_runtime_attachment(self) -> None:
        import numpy as np  # noqa: PLC0415

        ctrl = DynamicSensitivityKVMoEController(arch_or_profile=ARCH_RTX5090, kl_budget=DEFAULT_KL_BUDGET)
        rt = _FakeQwen4Runtime(arch=ARCH_RTX5090, device="cpu")
        attach_info = ctrl.attach_to_qwen4_runtime(rt, auto_warmup=False)
        self.assertTrue(attach_info["attached"])
        self.assertIs(rt._dynamic_sensitivity_kv_moe_controller, ctrl)
        self.assertTrue(callable(rt.dynamic_sensitivity_kv_moe_telemetry))

        # Step 1: Deterministic code token -> d=8, LUT2_COLD MoE hint
        logits_code = np.full((1, 512), -15.0, dtype=np.float32)
        logits_code[0, 42] = 10.0
        hidden_calm = np.random.default_rng(1).standard_normal((1, 256)).astype(np.float32)
        dec_code = ctrl.step(
            logits_code,
            hidden_calm,
            kv_page=KVPageObservation(page_id=0, attention_mass=0.2, is_sink=True),
            backend="cpu",
        )
        self.assertEqual(dec_code.depth_decision.depth, 8)
        self.assertEqual(dec_code.moe_hint.tier_name, "LUT2_COLD")
        self.assertTrue(dec_code.moe_hint.allow_cold_lut2)
        self.assertEqual(dec_code.kv_page_allocation.tier.name, "FP16")

        # Step 2: High-entropy creative pivot + outlier hidden state -> d=1, FP8_HERO MoE hint
        logits_pivot = np.zeros((1, 512), dtype=np.float32)
        hidden_spike = np.random.default_rng(2).standard_normal((1, 256)).astype(np.float32)
        hidden_spike[0, 5] = 30.0
        dec_pivot = ctrl.step(
            logits_pivot,
            hidden_spike,
            kv_page=KVPageObservation(page_id=12, attention_mass=0.07, is_needle=True),
            backend="cpu",
        )
        self.assertEqual(dec_pivot.depth_decision.depth, 1)
        self.assertEqual(dec_pivot.moe_hint.tier_name, "FP8_HERO")
        self.assertTrue(dec_pivot.moe_hint.promote_hero_fp8)
        self.assertGreaterEqual(dec_pivot.kv_page_allocation.tier.tier_id, KV_TIER_FP8.tier_id)

        # Telemetry must be strictly JSON-serializable (allow_nan=False)
        tel = rt.dynamic_sensitivity_kv_moe_telemetry()
        encoded = json.dumps(tel, allow_nan=False)
        self.assertIn("wave41f", encoded)
        self.assertEqual(tel["step_count"], 2)

        ctrl.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._dynamic_sensitivity_kv_moe_controller)
        ctrl.close()


# =============================================================================
# 7. Real `ptxas` (`sm_120a` & `sm_121a`) Zero-Spill Assembly Tests
# =============================================================================
@unittest.skipUnless(_has_ptxas(), "ptxas binary not found on PATH / CUDA toolkit")
class PTXASDualArchAssemblyTests(unittest.TestCase):
    def test_ptxas_zero_spill_sm120a_and_sm121a_with_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hlx_w41f_cache_") as td:
            asm = BlackwellPTXAssembler(cache_dir=Path(td), default_arch=ARCH_RTX5090)
            eng = BlackwellSensitivityProbeEngine(arch=ARCH_RTX5090, assembler=asm)

            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                art_cold = eng.compile(arch=arch, enforce_zero_spill=True, use_cache=True)
                self.assertEqual(art_cold.kernel_name, PROBE_KERNEL_NAME)
                self.assertEqual(art_cold.arch, arch)
                self.assertEqual(art_cold.stats.lmem_bytes, 0)
                self.assertEqual(art_cold.stats.stack_frame_bytes, 0)
                self.assertEqual(art_cold.stats.spill_store_bytes, 0)
                self.assertEqual(art_cold.stats.spill_load_bytes, 0)
                self.assertTrue(art_cold.stats.zero_spill)
                self.assertGreater(art_cold.cubin_size_bytes, 128)

            # Warm reload from SHA-256 disk cache in a fresh engine instance
            eng2 = BlackwellSensitivityProbeEngine(
                arch=ARCH_RTX5090,
                assembler=BlackwellPTXAssembler(cache_dir=Path(td), default_arch=ARCH_RTX5090),
            )
            art_warm = eng2.compile(arch=ARCH_RTX5090, enforce_zero_spill=True, use_cache=True)
            self.assertTrue(art_warm.cache_hit)
            self.assertEqual(art_warm.cache_layer, "disk")
            self.assertEqual(art_warm.stats.lmem_bytes, 0)


# =============================================================================
# 8. Live RTX 5090 (`sm_120a`, `< 12 MB` Peak VRAM!) Hardware CUDA Tests
# =============================================================================
@unittest.skipUnless(_has_live_cuda_torch() and _has_ptxas(), "Requires live CUDA GPU + ptxas")
class LiveRTX5090CubinVerificationTests(unittest.TestCase):
    def test_live_cubin_exact_fp64_parity_fp32_bf16_and_edge_cases(self) -> None:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        eng = BlackwellSensitivityProbeEngine(arch=ARCH_RTX5090, block_size=512)
        eng.ensure_loaded()
        try:
            # 1. Mixed batch FP32: peaked, tied top-2, uniform, shifted +1000, odd-sized tail
            torch.manual_seed(2026)
            for vocab, h_dim in ((1, 16), (7, 33), (4096, 2048), (32768, 2048), (151936, 2048)):
                logits = torch.randn((2, vocab), device="cuda", dtype=torch.float32) * 2.2
                if vocab >= 4:
                    logits[0, 3] += 12.0  # sharp code token
                    logits[1, 0] = 9.5
                    logits[1, 1] = 9.5  # exact tie
                hidden = torch.randn((2, h_dim), device="cuda", dtype=torch.float32) * 1.4
                if h_dim >= 32:
                    hidden[0, 5] = 14.0  # strong outlier channel
                    hidden[1, :].fill_(3.25)  # zero-variance constant row -> kurtosis == 0.0

                out_gpu = eng.probe_async(logits, hidden, inv_temp=0.85, backend="cuda")
                torch.cuda.synchronize()
                ref = ref_token_entropy_kurtosis_f64(logits, hidden, inv_temp=0.85)
                err = float(np.max(np.abs(out_gpu.cpu().numpy() - ref)))
                self.assertLessEqual(
                    err,
                    1e-5,
                    f"FP32 parity failed for V={vocab}, D={h_dim}: max_abs_err={err:.3e}",
                )

            # 2. BF16 logits + BF16 hidden state parity
            l_bf16 = (torch.randn((2, 8192), device="cuda", dtype=torch.float32) * 2.0).to(torch.bfloat16)
            h_bf16 = (torch.randn((2, 2048), device="cuda", dtype=torch.float32) * 1.5).to(torch.bfloat16)
            out_bf = eng.probe_async(l_bf16, h_bf16, backend="cuda")
            torch.cuda.synchronize()
            ref_bf = ref_token_entropy_kurtosis_f64(l_bf16, h_bf16)
            err_bf = float(np.max(np.abs(out_bf.cpu().numpy() - ref_bf)))
            self.assertLessEqual(err_bf, 1e-5, f"BF16 parity failed: max_abs_err={err_bf:.3e}")

            # 3. NaN-safe logits + shift invariance
            l_nan = torch.randn((1, 1024), device="cuda", dtype=torch.float32)
            l_nan[0, 13] = float("nan")
            l_nan[0, 500] = float("nan")
            out_nan = eng.probe_async(l_nan, None, backend="cuda")
            torch.cuda.synchronize()
            ref_nan = ref_token_entropy_kurtosis_f64(l_nan, None)
            self.assertFalse(bool(torch.isnan(out_nan).any().item()))
            self.assertLessEqual(float(np.max(np.abs(out_nan.cpu().numpy() - ref_nan))), 1e-5)

            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB cap")
        finally:
            eng.close()

    def test_live_zero_sync_cudagraph_latency_and_end_to_end_controller(self) -> None:
        import torch  # noqa: PLC0415

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        ctrl = DynamicSensitivityKVMoEController(
            arch_or_profile=ARCH_RTX5090,
            kl_budget=DEFAULT_KL_BUDGET,
            probe_block_size=512,
        )
        warm = ctrl.warmup(compile_both_arches=True)
        self.assertTrue(warm["zero_spill_verified"])
        self.assertEqual(warm["compiled"][ARCH_RTX5090]["lmem_bytes"], 0)
        self.assertEqual(warm["compiled"][ARCH_DGX_SPARK]["lmem_bytes"], 0)

        try:
            torch.manual_seed(77)
            logits = torch.randn((1, 4096), device="cuda", dtype=torch.float32) * 2.0
            logits[0, 99] = 18.0  # deterministic code token (p_top1 > 0.99, H < 0.05 nats)
            hidden = torch.randn((1, 2048), device="cuda", dtype=torch.float32) * 1.2
            out_static = torch.empty((1, PROBE_METRICS_DIM), device="cuda", dtype=torch.float32)
            ptr_before = int(out_static.data_ptr())

            # Warmup before CUDAGraph capture
            for _ in range(10):
                ctrl.probe_zero_sync(logits, hidden, out=out_static, backend="cuda")
            torch.cuda.synchronize()
            eager_snap = out_static.clone()

            # Capture 200 zero-sync launches inside ONE CUDAGraph -> proves 0 host sync!
            graph = torch.cuda.CUDAGraph()
            n_inner = 200
            with torch.cuda.graph(graph):
                for _ in range(n_inner):
                    ctrl.probe_zero_sync(logits, hidden, out=out_static, backend="cuda")
            torch.cuda.synchronize()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            n_replays = 5
            for _ in range(n_replays):
                graph.replay()
            ev1.record()
            torch.cuda.synchronize()

            us_per_launch = (ev0.elapsed_time(ev1) * 1000.0) / float(n_inner * n_replays)
            replay_diff = float(torch.max(torch.abs(out_static - eager_snap)).item())
            self.assertEqual(int(out_static.data_ptr()), ptr_before)
            self.assertEqual(replay_diff, 0.0)
            self.assertLess(us_per_launch, 10.0, f"Single-CTA probe took {us_per_launch:.3f} us >= 10 us")

            # Live end-to-end GPU step on peaked code logit vs uniform creative pivot logit
            dec_code = ctrl.step(
                logits,
                hidden,
                kv_page=KVPageObservation(page_id=0, attention_mass=0.20, is_sink=True),
                backend="cuda",
            )
            self.assertEqual(dec_code.depth_decision.depth, 8)
            self.assertEqual(dec_code.kv_page_allocation.tier.name, "FP16")

            logits_creative = torch.zeros((1, 4096), device="cuda", dtype=torch.float32)
            dec_creative = ctrl.step(
                logits_creative,
                hidden,
                kv_page=KVPageObservation(page_id=17, attention_mass=0.07, is_needle=True),
                backend="cuda",
            )
            self.assertEqual(dec_creative.depth_decision.depth, 1)
            self.assertGreaterEqual(dec_creative.kv_page_allocation.tier.tier_id, KV_TIER_FP8.tier_id)

            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB cap")
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
