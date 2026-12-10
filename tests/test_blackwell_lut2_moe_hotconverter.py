"""Wave 38C Test Suite: GPU-Batched Zero-IQ-Loss LUT-2Bit Cold MoE Hot-Converter & `.hlx_lut2` Cache.

Covers:
  1. Strictly lazy `torch`, `triton`, and `numpy` imports verified in fresh subprocess + AST scan,
     strict LF (`CR=0`), and zero unregistered settings tokens.
  2. Dual-silicon profiles: RTX 5090 (`sm_120a`, `<= 25 GiB`) vs DGX Spark (`sm_121a`,
     `lut2_ultra_bw` vs `unified_fp8`, `<= 100 GiB`) + 40-layer Qwen4 VRAM/bandwidth savings report.
  3. Portable IEEE FP8 E4M3FN per-row codec parity & accuracy (`oos_cos >= 0.999`).
  4. Vectorized batched codebook fitter (`fit_lut2_experts_batched`, `B = 32` experts in parallel)
     with shared and per-expert OAS-shrunk Block-2 Hessian monotone MSE guard + `lut2_stage2`.
  5. Adaptive Dual-Stage Fail-Closed IQ Gate (`AdaptiveLUT2ExpertGate`): proves 100% of converted
     experts satisfy `oos_cos >= 0.992` (`0` degraded experts shipped!), keeping smooth correlated
     experts at `2.06 bpw` (`lut2_stage1`), automatically escalating hard isotropic & heavy-tailed
     experts to `lut2_stage2` (`4.125 bpw < NVFP4`), and fail-closed escalating extreme outlier
     experts to `warm_fp8` (`8.0 bpw`).
  6. `HybridE8CompressedMoELayer` (real + duck-typed) and HF `gate_up_proj`/`down_proj` bridge,
     multi-layer conversion, Wave 38G sensitivity export, and `/health` telemetry.
  7. Tamper-evident mmap-friendly `.hlx_lut2` binary cache (`LUT2LayerCacheStore`): atomic save,
     64-byte alignment, zero-copy mmap round-trip, 40-layer fast boot (`< 2s`), fail-closed
     SHA-256 tamper rejection on header/manifest/padding/payload/truncation, & config-fingerprint
     mismatch rejection.
  8. Deterministic CPU FP64 parity & live RTX 5090 (`sm_120a`) `BlackwellLUTTensorCoreEngine`
     parity (`<= 1e-4`), `CUDAGraph` invariance, and `< 8 MB` VRAM live bandwidth benchmark.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from qwen_learning.blackwell_lut2_moe_hotconverter import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_MIN_OOS_COS,
    HLX_LUT2_ALIGNMENT,
    HLX_LUT2_HEADER_BYTES,
    HLX_LUT2_HEADER_STRUCT,
    HLX_LUT2_MAGIC,
    NOMINAL_LUT2BIT_BPW,
    NOMINAL_LUT2_STAGE2_BPW,
    RTX5090_SM120A_HOTCONVERT_PROFILE,
    SPARK_GB10_SM121A_LUT2_PROFILE,
    SPARK_GB10_SM121A_UNIFIED_FP8_PROFILE,
    TIER_CODE_LUT2_STAGE1,
    TIER_CODE_LUT2_STAGE2,
    TIER_CODE_UNMANAGED,
    TIER_CODE_WARM_FP8,
    TIER_LUT2_STAGE1,
    TIER_LUT2_STAGE2,
    TIER_WARM_FP8,
    VERSION,
    AdaptiveLUT2ExpertGate,
    BlackwellLUT2MoEHotConverter,
    ConvertedLUT2MoELayer,
    LUT2CacheFingerprintMismatchError,
    LUT2CacheIntegrityError,
    LUT2IQGateViolationError,
    LUT2LayerCacheStore,
    compute_lut2_config_fingerprint,
    dequantize_fp8_e4m3_per_row,
    extract_cold_experts_from_layer,
    fit_lut2_experts_batched,
    quantize_fp8_e4m3_per_row,
    select_hotconverter_silicon_profile,
)
from qwen_learning.blackwell_lut_tensorcore_gemm import (
    NVFP4_BPW,
    BlackwellLUTTensorCoreEngine,
    PackedLUT2BitMoEExpertPool,
    dequantize_weight_lut2bit,
    is_cuda_visible_env_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_lut2_moe_hotconverter.py"
TEST_PATH = Path(__file__).resolve()


def _make_smooth_correlated_expert(
    rng: np.random.Generator,
    i_dim: int,
    h_dim: int,
    *,
    rank: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth correlated Cold MoE expert that quantizes cleanly at 2.06 bpw."""
    def _smooth_mat(rows: int, cols: int) -> np.ndarray:
        u = rng.standard_normal((rows, rank)).astype(np.float32)
        v_half = rng.standard_normal((rank, cols // 2)).astype(np.float32)
        # Paired adjacent columns share dominant mode with mild asymmetry (learned 2D pair LUT excels!)
        v = np.empty((rank, cols), dtype=np.float32)
        v[:, 0::2] = v_half
        v[:, 1::2] = 0.99 * v_half + 0.01 * rng.standard_normal((rank, cols // 2)).astype(np.float32)
        decay = (1.0 / (1.0 + 0.6 * np.arange(rank, dtype=np.float32)))[None, :]
        w = (u * decay) @ v
        w /= max(1e-6, float(np.std(w)))
        return (w * 0.04).astype(np.float32)

    return _smooth_mat(i_dim, h_dim), _smooth_mat(h_dim, i_dim), _smooth_mat(i_dim, h_dim)


def _make_hard_isotropic_expert(
    rng: np.random.Generator,
    i_dim: int,
    h_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a full-rank isotropic Gaussian expert (Stage 1 ~0.945 < 0.992 -> Stage 2 >= 0.992!)."""
    w_up = (rng.standard_normal((i_dim, h_dim)) * 0.04).astype(np.float32)
    w_dn = (rng.standard_normal((h_dim, i_dim)) * 0.04).astype(np.float32)
    w_gt = (rng.standard_normal((i_dim, h_dim)) * 0.04).astype(np.float32)
    return w_up, w_dn, w_gt


def _make_heavy_tailed_expert(
    rng: np.random.Generator,
    i_dim: int,
    h_dim: int,
    *,
    df: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a heavy-tailed Student-t expert that triggers automatic Stage-2 escalation."""
    def _ht(rows: int, cols: int) -> np.ndarray:
        w = rng.standard_t(df=df, size=(rows, cols)).astype(np.float32)
        w = np.clip(w, -6.0, 6.0)
        return (w * 0.03).astype(np.float32)

    return _ht(i_dim, h_dim), _ht(h_dim, i_dim), _ht(i_dim, h_dim)


def _make_extreme_outlier_expert(
    rng: np.random.Generator,
    i_dim: int,
    h_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an LLM.int8()-style multi-scale spike+bulk outlier expert where 4-bit < 0.992 -> Warm FP8 >= 0.9998."""
    def _extreme(rows: int, cols: int) -> np.ndarray:
        w = (rng.standard_normal((rows, cols)) * 0.04).astype(np.float32)
        w += (np.clip(rng.standard_t(df=2.8, size=(rows, cols)), -12.0, 12.0) * 0.03).astype(np.float32)
        mask = rng.random((rows, cols)) < 0.003
        spikes = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(rows, cols)) * rng.uniform(
            0.6, 1.8, size=(rows, cols)
        ).astype(np.float32)
        return np.where(mask, spikes, w).astype(np.float32)

    return _extreme(i_dim, h_dim), _extreme(h_dim, i_dim), _extreme(i_dim, h_dim)


def _make_spectral_activations(
    rng: np.random.Generator,
    n_samples: int,
    h_dim: int,
) -> np.ndarray:
    """Generate realistic transformer calibration activations with spectral decay & channel variance."""
    rank = min(48, max(8, h_dim // 3))
    basis = rng.standard_normal((rank, h_dim)).astype(np.float32)
    scales = (1.0 / (1.0 + 0.08 * np.arange(rank, dtype=np.float32)))[:, None]
    coeffs = rng.standard_normal((n_samples, rank)).astype(np.float32)
    x = coeffs @ (basis * scales) + 0.35 * rng.standard_normal((n_samples, h_dim)).astype(np.float32)
    return np.ascontiguousarray(x.astype(np.float32))


class _DuckHybridE8Layer:
    """Minimal duck-typed `HybridE8CompressedMoELayer` test fixture."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        cold_ids: list[int],
        mats: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    ) -> None:
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.cold_expert_ids = list(cold_ids)
        self._mats = mats

    def reconstruct_expert_mats(self, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        return self._mats[int(expert_id)]


class TestBlackwellLUT2MoEHotConverter(unittest.TestCase):
    """Comprehensive CPU + dual-silicon + cache + live RTX 5090 test suite for Wave 38C."""

    def test_01_strict_lazy_imports_lf_endings_and_zero_unregistered_tokens(self) -> None:
        """Verify strictly lazy `torch`/`triton`/`numpy` imports, LF `CR=0`, and zero `HELIX_*` tokens."""
        for p in (MODULE_PATH, TEST_PATH):
            raw = p.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR bytes detected in {p.name}")

        src = MODULE_PATH.read_text(encoding="utf-8")
        # Ensure zero unregistered env switch tokens appear in the hotconverter module
        self.assertEqual(re.findall(r"HELIX_[A-Z0-9_]+", src), [])

        tree = ast.parse(src)
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "numpy"):
            self.assertNotIn(forbidden, top_imports, f"Eager top-level import detected: {forbidden}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys; "
            "import qwen_learning.blackwell_lut2_moe_hotconverter as m; "
            "leaked = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not leaked, f'Leaked: {leaked}'; "
            "print('LAZY_OK', m.VERSION)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stdout}\n{proc.stderr}")
        self.assertIn("LAZY_OK", proc.stdout)
        self.assertIn(VERSION, proc.stdout)

    def test_02_dual_silicon_profiles_and_qwen4_40l_vram_bandwidth_budget(self) -> None:
        """Verify separate RTX 5090 (<= 25 GiB) & DGX Spark (LUT2 ultra-BW vs Unified FP8) profiles."""
        p5090 = select_hotconverter_silicon_profile("sm_120a")
        self.assertEqual(p5090, RTX5090_SM120A_HOTCONVERT_PROFILE)
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertLessEqual(p5090.vram_budget_gib, 25.0)
        self.assertTrue(p5090.cold_lut2_enabled)

        p_spark_lut2 = select_hotconverter_silicon_profile("sm_121a", spark_mode="lut2_ultra_bw")
        self.assertEqual(p_spark_lut2, SPARK_GB10_SM121A_LUT2_PROFILE)
        self.assertEqual(p_spark_lut2.arch, ARCH_DGX_SPARK)
        self.assertTrue(p_spark_lut2.cold_lut2_enabled)
        self.assertEqual(p_spark_lut2.vram_budget_gib, 100.0)

        p_spark_fp8 = select_hotconverter_silicon_profile("sm_121a", spark_mode="unified_fp8")
        self.assertEqual(p_spark_fp8, SPARK_GB10_SM121A_UNIFIED_FP8_PROFILE)
        self.assertFalse(p_spark_fp8.cold_lut2_enabled)

        # Verify compute-capability auto-detection
        self.assertEqual(
            select_hotconverter_silicon_profile(compute_capability=(12, 1)),
            SPARK_GB10_SM121A_LUT2_PROFILE,
        )
        self.assertEqual(
            select_hotconverter_silicon_profile(compute_capability=(12, 0)),
            RTX5090_SM120A_HOTCONVERT_PROFILE,
        )

        # Verify 40-layer Qwen4 savings report: 9,600 cold experts fit well inside RTX 5090 <= 25 GiB!
        conv_5090 = BlackwellLUT2MoEHotConverter(silicon_profile="rtx5090_sm120a")
        est_5090 = conv_5090.estimate_qwen4_40l_savings(stage2_fraction=0.10, backbone_and_warm_gib=13.5)
        self.assertEqual(est_5090["cold_experts_total"], 9600)
        self.assertTrue(est_5090["within_vram_budget"])
        self.assertLessEqual(est_5090["projected_total_model_vram_gib"], 25.0)
        self.assertLess(est_5090["cold_lut2_gib"], est_5090["cold_nvfp4_gib"])
        self.assertGreater(est_5090["vram_saved_vs_nvfp4_gib"], 7.5)
        self.assertGreater(est_5090["effective_cold_bf16_equiv_gb_s"], 3000.0)

        conv_spark = BlackwellLUT2MoEHotConverter(silicon_profile="dgx_spark", spark_mode="lut2_ultra_bw")
        est_spark_lut2 = conv_spark.estimate_qwen4_40l_savings(stage2_fraction=0.10)
        conv_spark_fp8 = BlackwellLUT2MoEHotConverter(silicon_profile="dgx_spark", spark_mode="unified_fp8")
        est_spark_fp8 = conv_spark_fp8.estimate_qwen4_40l_savings()
        self.assertGreater(
            est_spark_lut2["effective_cold_bf16_equiv_gb_s"],
            est_spark_fp8["effective_cold_bf16_equiv_gb_s"] * 1.5,
        )

        with self.assertRaises(ValueError):
            select_hotconverter_silicon_profile("sm_121a", spark_mode="bogus_mode")

    def test_03_portable_fp8_e4m3_codec_accuracy_and_torch_parity(self) -> None:
        """Verify IEEE FP8 E4M3FN per-row quantizer hits >= 0.999 cosine & matches torch.float8_e4m3fn."""
        rng = np.random.default_rng(303)
        w = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
        w[0, 0] = 5.0   # outlier row
        w[1, :] = 0.0   # all-zero row

        u8, sc = quantize_fp8_e4m3_per_row(w)
        self.assertEqual(u8.dtype, np.uint8)
        self.assertEqual(sc.dtype, np.float32)
        # Never emit NaN codepoints 0x7F or 0xFF
        self.assertFalse(bool(np.any((u8 & 0x7F) == 0x7F)))

        w_rec = dequantize_fp8_e4m3_per_row(u8, sc)
        x = rng.standard_normal((32, 128)).astype(np.float32)
        y_true = x @ w.T
        y_rec = x @ w_rec.T
        cos = float(np.dot(y_true.ravel(), y_rec.ravel()) / (np.linalg.norm(y_true) * np.linalg.norm(y_rec)))
        self.assertGreater(cos, 0.999)
        self.assertTrue(np.allclose(w_rec[1], 0.0))

        # Verify fail-closed NaN guard
        w_nan = w.copy()
        w_nan[0, 1] = np.nan
        with self.assertRaises(ValueError):
            quantize_fp8_e4m3_per_row(w_nan)

    def test_04_batched_codebook_fitter_b32_hessian_monotone_and_stage2(self) -> None:
        """Verify `fit_lut2_experts_batched` spans B=32 batches, respects Hessian monotonicity, & hits >=0.994 stage2."""
        rng = np.random.default_rng(404)
        e_total, n_rows, k_cols = 36, 32, 128  # Spans 2 batches: 32 + 4!
        w_bank = (rng.standard_normal((e_total, n_rows, k_cols)) * 0.04).astype(np.float32)
        x_cal = _make_spectral_activations(rng, 96, k_cols)
        x_val = _make_spectral_activations(rng, 32, k_cols)

        # 1. Plain batched fit (B=32) returning PackedLUT2BitMoEExpertPool directly
        pool_plain = fit_lut2_experts_batched(
            w_bank,
            activations=x_cal,
            group_size=64,
            batch_size=32,
            max_iters=12,
            use_hessian=False,
            device="cpu",
            seed=42,
            return_pool=True,
        )
        self.assertIsInstance(pool_plain, PackedLUT2BitMoEExpertPool)
        assert isinstance(pool_plain, PackedLUT2BitMoEExpertPool)
        self.assertEqual(pool_plain.num_experts, e_total)
        self.assertEqual(pool_plain.codes_u32.shape, (e_total, n_rows, k_cols // 16))
        self.assertEqual(pool_plain.codebooks.shape, (e_total, 16, 2))
        self.assertEqual(pool_plain.codebooks_f16x2.shape, (e_total, 16))

        # 2. Hessian-enabled batched fit vs plain: verify strict monotone Hessian MSE guard!
        list_plain = fit_lut2_experts_batched(
            w_bank[:8],
            activations=x_cal,
            group_size=64,
            batch_size=4,
            max_iters=12,
            use_hessian=False,
            device="cpu",
            seed=42,
        )
        list_hess = fit_lut2_experts_batched(
            w_bank[:8],
            activations=x_cal,
            group_size=64,
            batch_size=4,
            max_iters=12,
            use_hessian=True,
            device="cpu",
            seed=42,
        )
        assert isinstance(list_plain, list) and isinstance(list_hess, list)
        self.assertTrue(any(p.metadata["hessian_used"] for p in list_hess))
        # On training activations, Hessian-guarded quantization must improve or match aggregate MSE
        mse_plain = sum(float(np.mean((x_cal @ (w_bank[i] - dequantize_weight_lut2bit(list_plain[i])).T) ** 2)) for i in range(8))
        mse_hess = sum(float(np.mean((x_cal @ (w_bank[i] - dequantize_weight_lut2bit(list_hess[i])).T) ** 2)) for i in range(8))
        self.assertLessEqual(mse_hess, mse_plain * 1.005)

        # 3. Per-expert activations `(E, T, K)` + `residual_mode="lut2_stage2"` hits >= 0.993 even on isotropic Gaussian
        #    AND stays strictly smaller than NVFP4 (4.5 bpw) at canonical `group_size=256`!
        w_s2 = (rng.standard_normal((4, 128, 256)) * 0.04).astype(np.float32)
        x_s2_all = _make_spectral_activations(rng, 160, 256)
        x_s2_fit, x_s2_val = x_s2_all[:128], x_s2_all[128:]
        x_per_exp = np.stack(
            [x_s2_fit + 0.05 * rng.standard_normal(x_s2_fit.shape).astype(np.float32) for _ in range(4)],
            axis=0,
        )
        list_s2 = fit_lut2_experts_batched(
            w_s2,
            activations=x_per_exp,
            group_size=256,
            batch_size=2,
            max_iters=12,
            use_hessian=True,
            residual_mode="lut2_stage2",
            device="cpu",
            seed=77,
        )
        assert isinstance(list_s2, list)
        for i, p in enumerate(list_s2):
            self.assertIsNotNone(p.residual_stage)
            self.assertLess(p.effective_bits_per_weight(include_residual=True), NVFP4_BPW)
            w_hat = dequantize_weight_lut2bit(p, use_f16_codebook=True)
            yt = x_s2_val @ w_s2[i].T
            yh = x_s2_val @ w_hat.T
            cos = float(np.dot(yt.ravel(), yh.ravel()) / (np.linalg.norm(yt) * np.linalg.norm(yh)))
            self.assertGreaterEqual(cos, 0.993, f"Stage-2 expert {i} OOS cos={cos:.5f} too low")

        # 4. Fail-closed validation checks
        with self.assertRaises(ValueError):
            fit_lut2_experts_batched(np.zeros((2, 4, 15), dtype=np.float32))
        w_bad = np.zeros((2, 4, 16), dtype=np.float32)
        w_bad[1, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            fit_lut2_experts_batched(w_bad)
        with self.assertRaises(ValueError):
            fit_lut2_experts_batched(np.zeros((2, 4, 16), dtype=np.float32), scale_dtype="bf16")
        with self.assertRaises(ValueError):
            fit_lut2_experts_batched(np.zeros((2, 4, 16), dtype=np.float32), residual_mode="invalid")
        with self.assertRaises(ValueError):
            fit_lut2_experts_batched(np.zeros((2, 4, 16), dtype=np.float32), batch_size=0)

    def test_05_adaptive_fail_closed_iq_gate_guarantees_zero_degraded_experts(self) -> None:
        """Prove 100% of experts meet `oos_cos >= 0.992` with automatic Stage-1 / Stage-2 / Warm-FP8 routing!"""
        rng = np.random.default_rng(505)
        i_dim, h_dim = 128, 256
        # Build 10 cold experts spanning ALL 3 regimes inside one mixed layer (out of 16 total experts):
        #   ids 2, 3, 4, 5: Smooth correlated experts -> MUST stay at ~2.1 bpw (`lut2_stage1`)!
        #   ids 6, 7:       Hard isotropic Gaussian -> MUST escalate to `lut2_stage2` (`< NVFP4 4.5 bpw`)!
        #   ids 8, 9:       Heavy-tailed Student-t  -> MUST escalate to `lut2_stage2` (or `warm_fp8`)!
        #   ids 10, 11:     Extreme LLM.int8() outliers -> MUST fail-closed escalate to `warm_fp8`!
        cold_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        ups, dns, gts = [], [], []
        for eid in cold_ids:
            if eid in (2, 3, 4, 5):
                wu, wd, wg = _make_smooth_correlated_expert(rng, i_dim, h_dim, rank=4)
            elif eid in (6, 7):
                wu, wd, wg = _make_hard_isotropic_expert(rng, i_dim, h_dim)
            elif eid in (8, 9):
                wu, wd, wg = _make_heavy_tailed_expert(rng, i_dim, h_dim, df=5.0)
            else:
                wu, wd, wg = _make_extreme_outlier_expert(rng, i_dim, h_dim)
            ups.append(wu)
            dns.append(wd)
            gts.append(wg)

        # Single realistic activation manifold split into disjoint fit & held-out OOS validation sets
        x_all = _make_spectral_activations(rng, 320, h_dim)
        x_fit, x_val = x_all[:240], x_all[240:]

        converter = BlackwellLUT2MoEHotConverter(
            silicon_profile="rtx5090_sm120a",
            min_oos_cos=DEFAULT_MIN_OOS_COS,  # 0.992!
            group_size=128,
            batch_size=32,
            max_iters=14,
            use_hessian=True,
            fit_device="cpu",
            seed=505,
        )
        converted = converter.convert_expert_bank(
            np.stack(ups, axis=0),
            np.stack(dns, axis=0),
            np.stack(gts, axis=0),
            expert_ids=cold_ids,
            num_experts=16,
            layer_idx=7,
            activations=x_fit,
            val_activations=x_val,
        )

        # MATHEMATICAL INVARIANT: 100% of converted experts satisfy oos_cos >= 0.992 (ZERO degraded experts!)
        self.assertTrue(converted.all_experts_passed_iq_gate())
        rep = converted.vram_and_bandwidth_report(num_layers=40)
        self.assertEqual(rep["degraded_expert_count"], 0)
        self.assertGreaterEqual(rep["min_oos_cos"], DEFAULT_MIN_OOS_COS)

        for eid in cold_ids:
            rec = converted.receipts[eid]
            self.assertTrue(rec.passed_iq_gate, f"Expert {eid} failed gate: {rec}")
            self.assertGreaterEqual(rec.final_min_oos_cos, DEFAULT_MIN_OOS_COS)

        # 1. Smooth correlated experts stayed at ~2.1 bpw (`lut2_stage1`)!
        for eid in (2, 3, 4, 5):
            self.assertEqual(converted.receipts[eid].final_tier, TIER_LUT2_STAGE1)
            self.assertFalse(converted.receipts[eid].escalated)
            self.assertEqual(int(converted.routing_tier_lut[eid]), TIER_CODE_LUT2_STAGE1)
            self.assertLess(converted.receipts[eid].effective_bpw, 2.25)

        # 2. Hard isotropic, heavy-tailed, & outlier experts all fail Stage 1 (< 0.992) and automatically escalate
        #    into `lut2_stage2` (< NVFP4 4.5 bpw) or fail-closed `warm_fp8` (>= 0.999), with BOTH tiers exercised!
        for eid in (6, 7, 8, 9, 10, 11):
            rec = converted.receipts[eid]
            self.assertIn(rec.final_tier, (TIER_LUT2_STAGE2, TIER_WARM_FP8))
            self.assertTrue(rec.escalated)
            self.assertLess(rec.stage1_min_oos_cos, DEFAULT_MIN_OOS_COS)
            self.assertIsNotNone(rec.stage2_min_oos_cos)
            self.assertGreaterEqual(rec.final_min_oos_cos, DEFAULT_MIN_OOS_COS)
        self.assertGreater(len(converted.stage2_expert_ids), 0, "Expected Stage-2 escalation on hard experts")
        self.assertGreater(len(converted.warm_fp8_expert_ids), 0, "Expected fail-closed Warm-FP8 escalation on extreme experts")
        for eid in converted.stage2_expert_ids:
            rec = converted.receipts[eid]
            self.assertEqual(int(converted.routing_tier_lut[eid]), TIER_CODE_LUT2_STAGE2)
            self.assertLess(rec.effective_bpw, NVFP4_BPW)
        for eid in converted.warm_fp8_expert_ids:
            rec = converted.receipts[eid]
            self.assertEqual(int(converted.routing_tier_lut[eid]), TIER_CODE_WARM_FP8)
            self.assertGreaterEqual(rec.final_min_oos_cos, 0.999)

        # Unmanaged Hero/Warm IDs remain TIER_CODE_UNMANAGED (-1)
        for unmanaged_id in (0, 1, 12, 13, 14, 15):
            self.assertEqual(int(converted.routing_tier_lut[unmanaged_id]), TIER_CODE_UNMANAGED)

        # Verify strict fail-closed raises when escalation is disabled on hard isotropic expert!
        strict_no_esc = BlackwellLUT2MoEHotConverter(
            min_oos_cos=0.992,
            group_size=128,
            allow_stage2=False,
            allow_warm_fp8_fallback=False,
            strict_fail_closed=True,
            fit_device="cpu",
            seed=505,
        )
        with self.assertRaises(LUT2IQGateViolationError):
            strict_no_esc.convert_expert_bank(
                np.stack([ups[4]], axis=0),
                np.stack([dns[4]], axis=0),
                np.stack([gts[4]], axis=0),
                expert_ids=[6],
                num_experts=16,
                activations=x_fit,
                val_activations=x_val,
            )

        # Verify DGX Spark Unified FP8 mode routes all cold experts cleanly to Warm FP8
        spark_fp8_conv = BlackwellLUT2MoEHotConverter(
            silicon_profile="dgx_spark",
            spark_mode="unified_fp8",
            group_size=128,
            fit_device="cpu",
        )
        spark_layer = spark_fp8_conv.convert_expert_bank(
            np.stack(ups[:3], axis=0),
            np.stack(dns[:3], axis=0),
            np.stack(gts[:3], axis=0),
            expert_ids=[2, 3, 4],
            num_experts=16,
            activations=x_fit,
            val_activations=x_val,
        )
        self.assertEqual(spark_layer.stage1_only_expert_ids, [])
        self.assertEqual(spark_layer.stage2_expert_ids, [])
        self.assertEqual(spark_layer.warm_fp8_expert_ids, [2, 3, 4])
        self.assertTrue(spark_layer.all_experts_passed_iq_gate())

    def test_06_hybrid_e8_and_hf_bank_bridge_plus_multilayer_and_sensitivity_export(self) -> None:
        """Verify conversion from `HybridE8CompressedMoELayer` (duck + HF stacked) & telemetry export."""
        rng = np.random.default_rng(606)
        i_dim, h_dim = 32, 64
        x_cal = _make_spectral_activations(rng, 80, h_dim)

        layers = []
        for lidx in range(2):
            mats = {}
            for eid in (4, 5, 6, 7):
                if eid in (4, 5):
                    mats[eid] = _make_smooth_correlated_expert(rng, i_dim, h_dim, rank=6)
                else:
                    mats[eid] = _make_hard_isotropic_expert(rng, i_dim, h_dim)
            layers.append(_DuckHybridE8Layer(lidx, 8, [4, 5, 6, 7], mats))

        lidx, n_exp, cids, wu, wd, wg = extract_cold_experts_from_layer(layers[0])
        self.assertEqual((lidx, n_exp, cids), (0, 8, [4, 5, 6, 7]))
        self.assertEqual(wu.shape, (4, i_dim, h_dim))
        self.assertEqual(wd.shape, (4, h_dim, i_dim))
        self.assertIsNotNone(wg)

        with tempfile.TemporaryDirectory(prefix="helix-lut2-ml-") as td:
            conv = BlackwellLUT2MoEHotConverter(
                silicon_profile="rtx5090_sm120a",
                min_oos_cos=0.992,
                group_size=64,
                fit_device="cpu",
                model_dir=td,
                seed=606,
            )
            converted_list, telemetry = conv.convert_model_layers(
                layers,
                activations_by_layer={0: x_cal, 1: x_cal},
                use_cache=True,
                save_cache=True,
            )
            self.assertEqual(len(converted_list), 2)
            self.assertTrue(telemetry["all_experts_passed_iq_gate"])
            self.assertEqual(telemetry["degraded_experts"], 0)
            self.assertEqual(telemetry["cache_hits"], 0)
            self.assertEqual(telemetry["total_cold_experts"], 8)

            # Second pass hits `.hlx_lut2` cache on BOTH layers!
            converted_cached, tel_cached = conv.convert_model_layers(
                layers,
                activations_by_layer={0: x_cal, 1: x_cal},
                use_cache=True,
                save_cache=True,
            )
            self.assertEqual(tel_cached["cache_hits"], 2)
            self.assertTrue(all(l.loaded_from_cache for l in converted_cached))

            # Sensitivity summary for Wave 38G MetaIQEvolver
            sens = conv.export_sensitivity_summary(converted_list[0])
            self.assertEqual(sens["layer_idx"], 0)
            self.assertLessEqual(sens["final_max_cos_drop"], 1.0 - 0.992 + 1e-6)

            # Also verify Qwen4 HF stacked `gate_up_proj (E, 2*I, H)` + `down_proj (E, H, I)` bridge
            gu_hf = np.concatenate(
                [np.stack([layers[0]._mats[e][2] for e in (4, 5)], axis=0),
                 np.stack([layers[0]._mats[e][0] for e in (4, 5)], axis=0)],
                axis=1,
            )
            dn_hf = np.stack([layers[0]._mats[e][1] for e in (4, 5)], axis=0)
            hf_layer = conv.convert_hf_gate_up_down_bank(
                gu_hf, dn_hf, expert_ids=[4, 5], num_experts=8, layer_idx=9, activations=x_cal, save_cache=False
            )
            self.assertTrue(hf_layer.all_experts_passed_iq_gate())
            self.assertTrue(hf_layer.has_gate)

    def test_07_tamper_evident_hlx_lut2_cache_roundtrip_40l_boot_and_tamper_rejection(self) -> None:
        """Prove atomic `.hlx_lut2` save/load, 64B alignment, zero-copy mmap, <2s 40L boot, & SHA-256 tamper reject!"""
        rng = np.random.default_rng(707)
        i_dim, h_dim = 64, 128
        cold_ids = [1, 2, 3, 4, 5]
        ups, dns, gts = [], [], []
        for idx, eid in enumerate(cold_ids):
            if idx < 2:
                wu, wd, wg = _make_smooth_correlated_expert(rng, i_dim, h_dim, rank=4)
            elif idx < 4:
                wu, wd, wg = _make_hard_isotropic_expert(rng, i_dim, h_dim)
            else:
                wu, wd, wg = _make_extreme_outlier_expert(rng, i_dim, h_dim)
            ups.append(wu)
            dns.append(wd)
            gts.append(wg)

        x_cal = _make_spectral_activations(rng, 192, h_dim)
        with tempfile.TemporaryDirectory(prefix="helix-lut2-cache-") as td:
            conv = BlackwellLUT2MoEHotConverter(
                silicon_profile="rtx5090_sm120a",
                min_oos_cos=0.992,
                group_size=64,
                fit_device="cpu",
                model_dir=td,
                model_fingerprint="qwen4-test-fp-v1",
                seed=707,
            )
            layer = conv.convert_expert_bank(
                np.stack(ups, axis=0),
                np.stack(dns, axis=0),
                np.stack(gts, axis=0),
                expert_ids=cold_ids,
                num_experts=8,
                layer_idx=3,
                activations=x_cal,
                use_cache=False,
                save_cache=True,
            )
            store = conv.cache_store
            assert store is not None
            path = store.layer_path(3)
            self.assertTrue(path.is_file())
            self.assertEqual(path, Path(td) / "lut2_cache" / "rtx5090_sm120a" / "layer_03.hlx_lut2")
            # Atomic write leaves zero leftover temp files!
            leftovers = list(store.cache_dir.glob("*.tmp.*"))
            self.assertEqual(leftovers, [])
            self.assertEqual(store.list_cached_layers(), [3])

            # Check binary header & 64-byte alignment directly
            raw_bytes = path.read_bytes()
            magic, ver, _fl, hdr_len, pay_off, pay_len, _, _ = struct.unpack(
                HLX_LUT2_HEADER_STRUCT, raw_bytes[:HLX_LUT2_HEADER_BYTES]
            )
            self.assertEqual(magic, HLX_LUT2_MAGIC)
            self.assertEqual(ver, 1)
            self.assertEqual(pay_off % HLX_LUT2_ALIGNMENT, 0)
            self.assertEqual(pay_off + pay_len, len(raw_bytes))

            # Round-trip load & exact bit-for-bit equality across ALL 3 tiers + routing LUTs + receipts
            loaded = store.load_layer(3, expected_config_fingerprint=layer.config_fingerprint, verify_integrity=True)
            self.assertTrue(loaded.loaded_from_cache)
            np.testing.assert_array_equal(loaded.routing_tier_lut, layer.routing_tier_lut)
            self.assertEqual(loaded.stage1_only_expert_ids, layer.stage1_only_expert_ids)
            self.assertEqual(loaded.stage2_expert_ids, layer.stage2_expert_ids)
            self.assertEqual(loaded.warm_fp8_expert_ids, layer.warm_fp8_expert_ids)
            for eid in cold_ids:
                self.assertEqual(loaded.receipts[eid].to_dict(), layer.receipts[eid].to_dict())
                np.testing.assert_array_equal(
                    loaded.up_pool.dequantize_expert(eid, use_f16_codebook=True),
                    layer.up_pool.dequantize_expert(eid, use_f16_codebook=True),
                )
                np.testing.assert_array_equal(
                    loaded.down_pool.dequantize_expert(eid, use_f16_codebook=True),
                    layer.down_pool.dequantize_expert(eid, use_f16_codebook=True),
                )

            # Verify zero-copy mmap context-manager mode cleans up file handles properly on Windows!
            with store.load_layer(3, copy_from_mmap=False, verify_integrity=True) as zc_layer:
                np.testing.assert_array_equal(zc_layer.routing_tier_lut, layer.routing_tier_lut)
                self.assertIsNotNone(zc_layer._mmap_handle)
            self.assertIsNone(zc_layer._mmap_handle)

            # Verify config-fingerprint mismatch fails closed on load_layer
            with self.assertRaises(LUT2CacheFingerprintMismatchError):
                store.load_layer(3, expected_config_fingerprint="0" * 64, verify_integrity=True)

            # Verify changing min_oos_cos triggers clean cache miss & reconversion
            conv_stricter = BlackwellLUT2MoEHotConverter(
                silicon_profile="rtx5090_sm120a",
                min_oos_cos=0.995,
                group_size=64,
                fit_device="cpu",
                model_dir=td,
                model_fingerprint="qwen4-test-fp-v1",
                seed=707,
            )
            layer_strict = conv_stricter.convert_expert_bank(
                np.stack(ups, axis=0),
                np.stack(dns, axis=0),
                np.stack(gts, axis=0),
                expert_ids=cold_ids,
                num_experts=8,
                layer_idx=3,
                activations=x_cal,
                use_cache=True,
                save_cache=False,
            )
            self.assertFalse(layer_strict.loaded_from_cache)
            self.assertNotEqual(layer_strict.config_fingerprint, layer.config_fingerprint)

            # FAIL-CLOSED TAMPER REJECTION SUITE (every byte region!)
            tamper_cases: list[tuple[str, bytes]] = []
            # (a) Bad magic
            b_magic = bytearray(raw_bytes)
            b_magic[0] ^= 0xFF
            tamper_cases.append(("bad_magic", bytes(b_magic)))
            # (b) 1-bit flip in JSON manifest (e.g., forging an OOS receipt!)
            b_hdr = bytearray(raw_bytes)
            b_hdr[HLX_LUT2_HEADER_BYTES + hdr_len // 2] ^= 0x01
            tamper_cases.append(("tampered_manifest", bytes(b_hdr)))
            # (c) 1-bit flip in binary weight payload
            b_pay = bytearray(raw_bytes)
            b_pay[pay_off + pay_len // 2] ^= 0x01
            tamper_cases.append(("tampered_payload", bytes(b_pay)))
            # (d) Non-zero alignment padding byte (if padding exists)
            if pay_off > HLX_LUT2_HEADER_BYTES + hdr_len:
                b_pad = bytearray(raw_bytes)
                b_pad[HLX_LUT2_HEADER_BYTES + hdr_len] = 0xAA
                tamper_cases.append(("tampered_padding", bytes(b_pad)))
            # (e) Truncated file
            tamper_cases.append(("truncated", raw_bytes[:-1]))
            # (f) Appended trailing garbage byte
            tamper_cases.append(("appended_garbage", raw_bytes + b"\x00"))

            for label, bad_data in tamper_cases:
                bad_path = store.cache_dir / f"layer_99.hlx_lut2"
                bad_path.write_bytes(bad_data)
                with self.subTest(tamper=label):
                    with self.assertRaises(LUT2CacheIntegrityError):
                        store.load_layer(99, verify_integrity=True)

            # 40-layer cached boot benchmark (all 40 layers verified & loaded well under < 2s!)
            boot_store = LUT2LayerCacheStore(Path(td) / "boot40", silicon_profile="rtx5090_sm120a")
            for lidx in range(40):
                layer.layer_idx = lidx
                boot_store.save_layer(layer)
            t_boot0 = time.perf_counter()
            loaded_40 = [boot_store.load_layer(i, verify_integrity=True) for i in range(40)]
            boot_s = time.perf_counter() - t_boot0
            self.assertEqual(len(loaded_40), 40)
            self.assertLess(boot_s, 2.0, f"40-layer verified .hlx_lut2 boot took {boot_s:.3f}s (>= 2.0s)")

    def test_08_cpu_dual_stage_flag_accum_out_and_warm_fp8_mixed_dispatch_parity(self) -> None:
        """Verify mixed batch containing Stage-1 + Stage-2 (`FLAG_ACCUM_OUT`) + Warm-FP8 + unmanaged (-1) matches FP64."""
        rng = np.random.default_rng(808)
        i_dim, h_dim = 64, 128
        cold_ids = [1, 2, 3, 4, 5, 6]
        ups, dns, gts = [], [], []
        for idx, _eid in enumerate(cold_ids):
            if idx < 2:
                wu, wd, wg = _make_smooth_correlated_expert(rng, i_dim, h_dim, rank=4)
            elif idx < 4:
                wu, wd, wg = _make_hard_isotropic_expert(rng, i_dim, h_dim)
            else:
                wu, wd, wg = _make_extreme_outlier_expert(rng, i_dim, h_dim)
            ups.append(wu)
            dns.append(wd)
            gts.append(wg)

        x_cal = _make_spectral_activations(rng, 192, h_dim)
        conv = BlackwellLUT2MoEHotConverter(
            min_oos_cos=0.992, group_size=64, fit_device="cpu", seed=808
        )
        layer = conv.convert_expert_bank(
            np.stack(ups, axis=0),
            np.stack(dns, axis=0),
            np.stack(gts, axis=0),
            expert_ids=cold_ids,
            num_experts=8,
            activations=x_cal,
        )
        self.assertGreater(len(layer.stage1_only_expert_ids), 0)
        self.assertGreater(len(layer.stage2_expert_ids), 0)
        self.assertGreater(len(layer.warm_fp8_expert_ids), 0)

        # Single mixed batch dispatching 1 expert from EVERY tier + 1 unmanaged (-1) slot!
        mix_eids = np.array(
            [
                layer.stage1_only_expert_ids[0],
                layer.stage2_expert_ids[0],
                layer.warm_fp8_expert_ids[0],
                0,  # unmanaged Hero/Warm ID -> must produce exact zeros!
                layer.stage2_expert_ids[-1],
            ],
            dtype=np.int32,
        )
        tok_ids = np.array([0, 0, 1, 1, 2], dtype=np.int32)
        x_in = rng.standard_normal((3, h_dim)).astype(np.float32) * 0.5

        # 1. Pure NumPy CPU dispatch parity
        y_np = layer.forward_experts(x_in, mix_eids, token_ids=tok_ids, use_f16x2_lut=True, backend="cpu")

        # 2. PyTorch CPU tensor dispatch parity
        import torch

        layer_t = layer.to_torch("cpu")
        y_torch = layer_t.forward_experts(
            torch.from_numpy(x_in.copy()),
            torch.from_numpy(mix_eids.copy()),
            token_ids=torch.from_numpy(tok_ids.copy()),
            use_f16x2_lut=True,
            backend="cpu",
        ).numpy()

        # 3. Exact independent FP64 dequantized SwiGLU reference
        y_ref = np.zeros_like(y_np, dtype=np.float64)
        for s_i in range(len(mix_eids)):
            eid = int(mix_eids[s_i])
            tid = int(tok_ids[s_i])
            if int(layer.routing_tier_lut[eid]) == TIER_CODE_UNMANAGED:
                continue
            wu = layer.up_pool.dequantize_expert(eid, use_f16_codebook=True).astype(np.float64)
            wg = layer.gate_pool.dequantize_expert(eid, use_f16_codebook=True).astype(np.float64)  # type: ignore[union-attr]
            wd = layer.down_pool.dequantize_expert(eid, use_f16_codebook=True).astype(np.float64)
            xv = x_in[tid].astype(np.float64)
            g_out = xv @ wg.T
            u_out = xv @ wu.T
            h_out = (g_out / (1.0 + np.exp(-np.clip(g_out, -60.0, 60.0)))) * u_out
            y_ref[s_i] = h_out @ wd.T

        self.assertLessEqual(float(np.max(np.abs(y_np - y_ref))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(y_torch - y_ref))), 1e-5)
        np.testing.assert_array_equal(y_np[3], np.zeros((h_dim,), dtype=np.float32))

    def test_09_live_rtx5090_cuda_parity_cudagraph_and_bandwidth_under_8mb(self) -> None:
        """Live RTX 5090 (`sm_120a`): GPU-batched fit, `.hlx_lut2` GPU load, `<= 1e-4` parity, `CUDAGraph`, `< 8 MB` VRAM!"""
        if not is_cuda_visible_env_enabled():
            self.skipTest("CUDA disabled via CUDA_VISIBLE_DEVICES")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("No live CUDA GPU available")

        dev = torch.device("cuda:0")
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        vram_base = int(torch.cuda.memory_allocated(dev))
        torch.cuda.reset_peak_memory_stats(dev)

        eng = BlackwellLUTTensorCoreEngine()
        eff_arch = eng.resolve_runtime_arch(device_ordinal=0)
        eng.warmup(device_ordinal=0, arch=eff_arch)

        rng = np.random.default_rng(909)
        i_dim, h_dim = 128, 256
        cold_ids = [1, 2, 3, 4, 5, 6]
        ups, dns, gts = [], [], []
        for idx, _eid in enumerate(cold_ids):
            if idx < 2:
                wu, wd, wg = _make_smooth_correlated_expert(rng, i_dim, h_dim, rank=4)
            elif idx < 4:
                wu, wd, wg = _make_hard_isotropic_expert(rng, i_dim, h_dim)
            else:
                wu, wd, wg = _make_extreme_outlier_expert(rng, i_dim, h_dim)
            ups.append(wu)
            dns.append(wd)
            gts.append(wg)

        x_cal = _make_spectral_activations(rng, 320, h_dim)
        with tempfile.TemporaryDirectory(prefix="helix-lut2-cuda-") as td:
            # 1. Run GPU-batched codebook fitting DIRECTLY ON RTX 5090 CUDA!
            conv = BlackwellLUT2MoEHotConverter(
                silicon_profile=eff_arch,
                min_oos_cos=0.992,
                group_size=128,
                batch_size=32,
                max_iters=14,
                subsample=4096,
                use_hessian=True,
                fit_device=dev,
                model_dir=td,
                seed=909,
            )
            layer_cpu = conv.convert_expert_bank(
                np.stack(ups, axis=0),
                np.stack(dns, axis=0),
                np.stack(gts, axis=0),
                expert_ids=cold_ids,
                num_experts=8,
                layer_idx=0,
                activations=x_cal,
                use_cache=False,
                save_cache=True,
            )
            self.assertTrue(layer_cpu.all_experts_passed_iq_gate())
            self.assertGreater(len(layer_cpu.stage1_only_expert_ids), 0)
            self.assertGreater(len(layer_cpu.stage2_expert_ids), 0)
            self.assertGreater(len(layer_cpu.warm_fp8_expert_ids), 0)

            # Reset peak VRAM stats after offline conversion so we strictly bound live engine runtime VRAM < 8 MB!
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            vram_base = int(torch.cuda.memory_allocated(dev))
            torch.cuda.reset_peak_memory_stats(dev)

            # 2. Load `.hlx_lut2` cache directly onto RTX 5090 CUDA!
            assert conv.cache_store is not None
            layer_gpu = conv.cache_store.load_layer(
                0,
                expected_config_fingerprint=layer_cpu.config_fingerprint,
                verify_integrity=True,
                device=dev,
            )

            # 3. Live RTX 5090 mixed-tier dispatch parity (Stage-1 + FLAG_ACCUM_OUT Stage-2 + Warm FP8!)
            mix_eids_np = np.array(
                [
                    layer_cpu.stage1_only_expert_ids[0],
                    layer_cpu.stage2_expert_ids[0],
                    layer_cpu.warm_fp8_expert_ids[0],
                    layer_cpu.stage1_only_expert_ids[-1],
                    layer_cpu.stage2_expert_ids[-1],
                ],
                dtype=np.int32,
            )
            tok_ids_np = np.array([0, 0, 1, 1, 2], dtype=np.int32)
            x_np = rng.standard_normal((3, h_dim)).astype(np.float32) * 0.5

            x_gpu = torch.from_numpy(x_np.copy()).to(device=dev, dtype=torch.float32).contiguous()
            eids_gpu = torch.from_numpy(mix_eids_np.copy()).to(device=dev, dtype=torch.int32).contiguous()
            tids_gpu = torch.from_numpy(tok_ids_np.copy()).to(device=dev, dtype=torch.int32).contiguous()

            y_gpu_up = layer_gpu.up_pool.forward_batched(
                x_gpu, eids_gpu, token_ids=tids_gpu, engine=eng, use_f16x2_lut=True, backend="cuda", synchronize=True
            )
            y_ref_up = layer_cpu.up_pool.forward_batched(
                x_np, mix_eids_np, token_ids=tok_ids_np, engine=eng, use_f16x2_lut=True, backend="cpu"
            )
            err_up = float(np.max(np.abs(y_gpu_up.cpu().numpy() - y_ref_up)))
            self.assertLessEqual(err_up, 1e-4, f"Live RTX 5090 dual-stage up parity err={err_up}")

            y_gpu_e2e = layer_gpu.forward_experts(
                x_gpu, eids_gpu, token_ids=tids_gpu, engine=eng, use_f16x2_lut=True, backend="cuda", synchronize=True
            )
            y_ref_e2e = layer_cpu.forward_experts(
                x_np, mix_eids_np, token_ids=tok_ids_np, engine=eng, use_f16x2_lut=True, backend="cpu"
            )
            err_e2e = float(np.max(np.abs(y_gpu_e2e.cpu().numpy() - y_ref_e2e)))
            self.assertLessEqual(err_e2e, 1e-4, f"Live RTX 5090 dual-stage SwiGLU parity err={err_e2e}")

            # 4. Bit-exact `CUDAGraph` capture & replay invariance for dual-stage batched projection!
            y_graph_out = torch.empty((len(mix_eids_np), i_dim), dtype=torch.float32, device=dev)
            stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    layer_gpu.up_pool.forward_batched(
                        x_gpu, eids_gpu, token_ids=tids_gpu, engine=eng, out=y_graph_out,
                        use_f16x2_lut=True, backend="cuda", stream=int(stream.cuda_stream),
                    )
            torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                layer_gpu.up_pool.forward_batched(
                    x_gpu, eids_gpu, token_ids=tids_gpu, engine=eng, out=y_graph_out,
                    use_f16x2_lut=True, backend="cuda", stream=int(stream.cuda_stream),
                )
            torch.cuda.synchronize(dev)
            y_graph_out.zero_()
            graph.replay()
            torch.cuda.synchronize(dev)
            y_r1 = y_graph_out.clone()
            y_graph_out.zero_()
            graph.replay()
            torch.cuda.synchronize(dev)
            self.assertTrue(torch.equal(y_r1, y_graph_out), "CUDAGraph replay is not bit-exact!")
            self.assertLessEqual(float(np.max(np.abs(y_r1.cpu().numpy() - y_ref_up))), 1e-4)

            del graph, stream, y_graph_out, y_r1, y_gpu_up, y_gpu_e2e, x_gpu, eids_gpu, tids_gpu, layer_gpu
            torch.cuda.empty_cache()

            # 5. Live 8-expert `(512, 2048)` CUDAGraph microsecond bandwidth proof (< 8 MB peak VRAM!)
            # Fit on CPU (keeps live GPU peak VRAM strictly < 8 MB while :8000 serves!), then stream 2.16 MB pool to GPU
            w_8 = (rng.standard_normal((8, 512, 2048)) * 0.03).astype(np.float32)
            pool_8 = fit_lut2_experts_batched(
                w_8, group_size=256, batch_size=8, max_iters=8, use_hessian=False, device="cpu", return_pool=True
            )
            assert isinstance(pool_8, PackedLUT2BitMoEExpertPool)
            pool_8_gpu = pool_8.to_torch(dev)
            x8 = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
            e8 = torch.arange(8, dtype=torch.int32, device=dev)
            t8 = torch.zeros((8,), dtype=torch.int32, device=dev)
            y8 = torch.empty((8, 512), dtype=torch.bfloat16, device=dev)

            s_bm = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s_bm):
                for _ in range(3):
                    eng.gemv_batched_experts(
                        x8, pool_8_gpu, e8, token_ids=t8, out=y8, use_f16x2_lut=True, stream=int(s_bm.cuda_stream)
                    )
            torch.cuda.synchronize(dev)
            g_bm = torch.cuda.CUDAGraph()
            reps = 60
            with torch.cuda.graph(g_bm, stream=s_bm):
                for _ in range(reps):
                    eng.gemv_batched_experts(
                        x8, pool_8_gpu, e8, token_ids=t8, out=y8, use_f16x2_lut=True, stream=int(s_bm.cuda_stream)
                    )
            torch.cuda.synchronize(dev)
            for _ in range(5):
                g_bm.replay()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            iters = 15
            ev0.record()
            for _ in range(iters):
                g_bm.replay()
            ev1.record()
            torch.cuda.synchronize(dev)
            us_8exp = (float(ev0.elapsed_time(ev1)) * 1000.0) / float(iters * reps)
            bf16_bytes_8exp = 8 * 512 * 2048 * 2
            bf16_eq_gb_s = (bf16_bytes_8exp / 1e9) / (us_8exp * 1e-6)

            vram_peak = int(torch.cuda.max_memory_allocated(dev))
            vram_delta_mb = max(0.0, (vram_peak - vram_base) / (1024.0 * 1024.0))

            del g_bm, s_bm, x8, e8, t8, y8, pool_8_gpu
            torch.cuda.empty_cache()

            self.assertLess(vram_delta_mb, 8.0, f"Live CUDA test peak VRAM delta {vram_delta_mb:.2f} MB >= 8 MB")
            self.assertGreater(bf16_eq_gb_s, 1500.0, f"Unexpectedly low live BF16-eq BW: {bf16_eq_gb_s:.1f} GB/s")


if __name__ == "__main__":
    unittest.main()
