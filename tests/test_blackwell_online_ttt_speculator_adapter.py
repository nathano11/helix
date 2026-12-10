"""Wave 41E Tests: Online Test-Time Sherman-Morrison Fast-Weight LoRA Speculator Adapter
(`FastWeightSpeculatorTTT`).

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090
(`sm_120a`, `< 12 MB` PEAK VRAM!):
  1. Strict LF (`CR=0`), trailing newline, zero unregistered env tokens, and zero eager
     `torch`/`triton`/`transformers` imports verified in a fresh subprocess.
  2. Fail-closed `<= 1.0 MiB` memory budget cap (`FastWeightMemoryBudgetError`) and config
     validation.
  3. Wave 40C Outlier-Robust Rational RMSNorm parity + `||h||=65` massive-activation energy
     preservation.
  4. Exact closed-form Sherman-Morrison equivalence to independent FP64 batch weighted ridge
     regression, Frobenius & spectral norm capping, and fail-closed NaN/Inf zero-mutation guard.
  5. `1,200+` update long-horizon Joseph-form SPD stability under `lambda < 1` and rank-deficient
     inputs (`0` NaN/Inf, strictly positive eigenvalues, bounded condition number).
  6. Multi-domain shift (`Code -> Math -> Novel -> JSON` with `||h||=65` Qwen4 outliers):
     rapid 5-15 token `+25%-70%+` top-1 & `alpha` lift, automatic domain-shift detection &
     recovery, fail-closed rollback on regression, and `0.000%` target IQ loss verification.
  7. `attach_to_qwen4_runtime` / `detach_from_qwen4_runtime`, `/health` JSON telemetry, and FP16 mode.
  8. Real `ptxas` assembly of BOTH `.cubin` kernels across `sm_120a` & `sm_121a` (`0 B` spill).
  9. Live RTX 5090 (`sm_120a`, `< 12 MB` peak VRAM): FP64 parity, `1,000+` GPU SPD updates,
     multi-domain shift on GPU, `CUDAGraph` pointer/replay invariance, and `< 100 us/step` latency.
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
import time
from types import SimpleNamespace
import unittest

import numpy as np

from qwen_learning import settings
from qwen_learning.blackwell_online_ttt_speculator_adapter import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_MAX_ADAPTER_BYTES,
    ELFCLASS64,
    EM_CUDA,
    FLAG_INCLUDE_BIAS,
    FLAG_RAW_INPUT,
    TTT_CUBIN_KERNELS,
    VERSION,
    BlackwellPTXAssembler,
    BlackwellRLSCubinEngine,
    FastWeightBufferInvariantError,
    FastWeightDraftHeadWrapper,
    FastWeightMemoryBudgetError,
    FastWeightNumericalError,
    FastWeightSpeculatorTTT,
    FastWeightTTTConfig,
    StaticTTTBufferPool,
    batch_weighted_ridge_reference_fp64,
    discover_ptxas,
    emit_ttt_kernel_ptx,
    exact_token_acceptance_overlap,
    expected_accepted_tokens,
    is_cuda_visible_env_enabled,
    ref_rls_predict_delta_f32,
    ref_rls_sherman_morrison_step_f32,
    ref_rls_sherman_morrison_step_fp64,
    robust_rational_rmsnorm,
    validate_cubin_elf,
    verify_draft_tokens_lossless,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_online_ttt_speculator_adapter.py"
TEST_FILE = Path(__file__).resolve()


def _has_live_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _build_synthetic_domains(
    *,
    hidden_size: int = 256,
    vocab_size: int = 128,
    subspace_dim: int = 6,
    seed: int = 1234,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
    """Build 4 orthogonal cold domains (Code, Math, Novel, JSON) + shared `lm_head`."""
    rng = np.random.default_rng(seed)
    lm_head = (rng.standard_normal((vocab_size, hidden_size)) / math.sqrt(hidden_size) * 4.0).astype(
        np.float32
    )
    domains: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for name in ("Code", "Math", "Novel", "JSON"):
        u_mat, _ = np.linalg.qr(rng.standard_normal((hidden_size, subspace_dim)))
        v_out = (rng.standard_normal((hidden_size, subspace_dim)) * 0.65).astype(np.float32)
        bias = (rng.standard_normal(hidden_size) * 0.5).astype(np.float32)
        domains.append((name, u_mat.astype(np.float32), v_out, bias))
    return lm_head, domains


def _sample_domain_step(
    rng: np.random.Generator,
    u_mat: np.ndarray,
    v_out: np.ndarray,
    bias: np.ndarray,
    lm_head: np.ndarray,
    *,
    inject_qwen4_outliers: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate `(h_t, base_draft_h, target_h_next, target_token_next)` with optional `||h||=65` outliers."""
    d_dim = int(u_mat.shape[0])
    k_dim = int(u_mat.shape[1])
    coeff = (rng.standard_normal(k_dim) * 1.5).astype(np.float32)
    h_clean = (u_mat @ coeff) + (rng.standard_normal(d_dim) * 0.03).astype(np.float32)
    h_t = h_clean.copy()
    if inject_qwen4_outliers:
        # 4 massive-activation outlier channels giving ||h_t||_2 ~ 65.0 (~100x channel RMS!)
        n_out = min(4, d_dim)
        signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)[:n_out]
        h_t[:n_out] = signs * np.float32(32.5)
    base_h = (rng.standard_normal(d_dim) * 0.15).astype(np.float32)
    c_unit = coeff / (float(np.linalg.norm(coeff)) + 1e-6)
    target_h = (
        base_h
        + (v_out @ (c_unit * np.float32(2.5)))
        + bias
        + (rng.standard_normal(d_dim) * 0.04).astype(np.float32)
    ).astype(np.float32)
    target_logits = target_h @ lm_head.T
    target_tok = int(np.argmax(target_logits))
    return h_t, base_h, target_h, target_tok


# =============================================================================
# 1. Hygiene, Zero-Heavy-Import, & Config Budget Tests
# =============================================================================


class TestHygieneAndConfig(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        registered_envs = {entry["env"] for entry in settings.REGISTRY}
        env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{path.name} must use strict LF (CR=0)")
            self.assertTrue(raw.endswith(b"\n"), f"{path.name} must end with trailing newline")
            text = raw.decode("utf-8")
            found = set(env_pat.findall(text))
            unregistered = found - registered_envs
            self.assertEqual(
                unregistered,
                set(),
                f"{path.name} contains unregistered env tokens: {sorted(unregistered)}",
            )

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_online_ttt_speculator_adapter as m; "
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert not bad, f'Heavy modules eagerly imported: {bad}'; "
            "assert m.VERSION.startswith('wave41e-'); "
            "print('OK')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh-subprocess import hygiene failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("OK", proc.stdout)

    def test_config_memory_budget_and_fail_closed_validation(self) -> None:
        cfg_f32 = FastWeightTTTConfig(hidden_size=2048, rank=16, weight_dtype="float32")
        self.assertEqual(cfg_f32.estimate_memory_bytes(), 263_168)
        self.assertLessEqual(cfg_f32.estimate_memory_bytes(), DEFAULT_MAX_ADAPTER_BYTES)

        cfg_f16 = FastWeightTTTConfig(hidden_size=2048, rank=16, weight_dtype="float16")
        self.assertEqual(cfg_f16.estimate_memory_bytes(), 132_096)
        self.assertLessEqual(cfg_f16.estimate_memory_bytes(), DEFAULT_MAX_ADAPTER_BYTES)

        # Oversized config must fail-closed with FastWeightMemoryBudgetError
        with self.assertRaises(FastWeightMemoryBudgetError):
            FastWeightTTTConfig(hidden_size=8192, rank=32, weight_dtype="float32")

        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=1, include_bias=True)
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, forgetting_lambda=0.0)
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, forgetting_lambda=1.05)
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, reg_prior=0.0)
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, max_b_norm=-1.0)
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, weight_dtype="int8")
        with self.assertRaises(ValueError):
            FastWeightTTTConfig(hidden_size=64, rank=8, arch="sm_999")


# =============================================================================
# 2. Wave 40C Outlier-Robust Rational RMSNorm Tests
# =============================================================================


class TestRobustRationalRMSNorm(unittest.TestCase):
    def test_qwen4_outlier_energy_preservation_and_torch_parity(self) -> None:
        rng = np.random.default_rng(7)
        d_dim = 2048
        x = (rng.standard_normal(d_dim) * 0.30).astype(np.float32)
        x[:4] = np.array([32.5, -32.5, 32.5, -32.5], dtype=np.float32)  # ||x|| ~ 65!

        # Naive RMSNorm gets crushed by 4 massive-activation outlier channels
        naive_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-6))
        x_naive = x / naive_rms
        naive_sem_energy = float(np.sum(x_naive[4:] ** 2) / np.sum(x_naive**2))

        # Wave 40C Robust Rational RMSNorm preserves >95% semantic channel energy!
        y_np = robust_rational_rmsnorm(x, eps=1e-6)
        robust_sem_energy = float(np.sum(y_np[4:] ** 2) / np.sum(y_np**2))
        self.assertLess(naive_sem_energy, 0.10)
        self.assertGreater(robust_sem_energy, 0.95)
        self.assertAlmostEqual(float(np.sqrt(np.mean(y_np**2))), 1.0, places=3)

        import torch

        y_pt = robust_rational_rmsnorm(torch.from_numpy(x), eps=1e-6).numpy()
        self.assertLess(float(np.max(np.abs(y_np - y_pt))), 1e-6)


# =============================================================================
# 3. Exact Closed-Form Sherman-Morrison Mathematics & Safety Tests
# =============================================================================


class TestShermanMorrisonExactMath(unittest.TestCase):
    def test_exact_equivalence_to_batch_weighted_ridge_fp64_and_fp32(self) -> None:
        rng = np.random.default_rng(101)
        for rank, include_bias in ((8, False), (16, True)):
            d_dim = 64
            t_steps = 30
            lam = 0.96
            reg = 0.75

            a_proj = rng.standard_normal((rank, d_dim)).astype(np.float32) / math.sqrt(d_dim)
            if include_bias:
                a_proj[rank - 1, :] = 0.0

            b_fp64 = np.zeros((d_dim, rank), dtype=np.float64)
            p_fp64 = (1.0 / reg) * np.eye(rank, dtype=np.float64)

            cfg = FastWeightTTTConfig(
                hidden_size=d_dim,
                rank=rank,
                forgetting_lambda=lam,
                reg_prior=reg,
                include_bias=include_bias,
                use_robust_rmsnorm=True,
                max_b_norm=1e6,
                p_max_diag=1e6,
                spd_eps=1e-12,
                enable_domain_shift_reset=False,
                min_eval_tokens_for_rollback=999,
            )
            ttt = FastWeightSpeculatorTTT(cfg)
            ttt.set_projection_basis(a_proj)

            phis_64 = []
            tgts_64 = []
            for _ in range(t_steps):
                h_t = rng.standard_normal(d_dim).astype(np.float32)
                base_h = rng.standard_normal(d_dim).astype(np.float32) * 0.2
                tgt_h = rng.standard_normal(d_dim).astype(np.float32) * 0.5
                res64 = ref_rls_sherman_morrison_step_fp64(
                    b_fast=b_fp64,
                    p_mat=p_fp64,
                    target_h=tgt_h,
                    base_h=base_h,
                    h_t=h_t,
                    a_proj=a_proj.astype(np.float64),
                    forgetting_lambda=lam,
                    max_b_norm=1e6,
                    p_max_diag=1e6,
                    spd_eps=1e-12,
                    rms_norm_eps=1e-6,
                    include_bias=include_bias,
                    use_robust_rmsnorm=True,
                )
                self.assertTrue(res64["applied"])
                b_fp64, p_fp64 = res64["b_fast"], res64["p_mat"]
                phis_64.append(res64["phi"])
                tgts_64.append(tgt_h.astype(np.float64) - base_h.astype(np.float64))

                rep = ttt.update(h_t, tgt_h, base_draft_h=base_h)
                self.assertTrue(rep.applied)

            b_batch, p_batch = batch_weighted_ridge_reference_fp64(
                np.stack(phis_64, axis=0),
                np.stack(tgts_64, axis=0),
                forgetting_lambda=lam,
                reg_prior=reg,
            )
            # FP64 Joseph-form Sherman-Morrison matches closed-form batch ridge to ~1e-12!
            self.assertLess(float(np.max(np.abs(b_fp64 - b_batch))), 1e-11)
            self.assertLess(float(np.max(np.abs(p_fp64 - p_batch))), 1e-11)
            # FP32 FastWeightSpeculatorTTT matches closed-form batch ridge to <= 1e-4!
            self.assertLess(float(np.max(np.abs(ttt.b_fast - b_batch))), 1e-4)
            self.assertLess(float(np.max(np.abs(ttt.p_mat - p_batch))), 1e-4)

    def test_cold_start_identity_norm_caps_and_nonfinite_guard(self) -> None:
        rng = np.random.default_rng(55)
        cfg = FastWeightTTTConfig(
            hidden_size=64,
            rank=8,
            max_b_norm=1.5,
            max_spectral_norm=1.0,
            enable_domain_shift_reset=False,
            min_eval_tokens_for_rollback=999,
        )
        ttt = FastWeightSpeculatorTTT(cfg)
        h0 = rng.standard_normal(64).astype(np.float32)
        base0 = rng.standard_normal(64).astype(np.float32)

        # Cold-start bit-exact identity
        self.assertEqual(ttt.gate_alpha, 0.0)
        np.testing.assert_array_equal(ttt.predict_delta(h0), np.zeros_like(h0))
        np.testing.assert_array_equal(ttt.adapt_hidden(h0, base0), base0)

        # Huge target must be strictly capped by Frobenius and spectral norm limits
        huge_tgt = rng.standard_normal(64).astype(np.float32) * 500.0
        rep = ttt.update(h0, huge_tgt, base_draft_h=base0)
        self.assertTrue(rep.applied)
        self.assertTrue(rep.triggered_norm_clip)
        self.assertLessEqual(ttt.b_frob_norm(), 1.5 + 1e-4)
        self.assertLessEqual(ttt.b_spectral_norm(), 1.0 + 1e-4)

        # Snapshot before poisoned NaN/Inf inputs
        b_before = ttt.b_fast.copy()
        p_before = ttt.p_mat.copy()
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            h_bad = h0.copy()
            h_bad[3] = bad_val
            rep_bad = ttt.update(h_bad, base0)
            self.assertFalse(rep_bad.applied)
            self.assertTrue(rep_bad.rejected_nonfinite)
            np.testing.assert_array_equal(ttt.b_fast, b_before)
            np.testing.assert_array_equal(ttt.p_mat, p_before)

            tgt_bad = base0.copy()
            tgt_bad[5] = bad_val
            rep_bad2 = ttt.update(h0, tgt_bad)
            self.assertFalse(rep_bad2.applied)
            self.assertTrue(rep_bad2.rejected_nonfinite)
            np.testing.assert_array_equal(ttt.b_fast, b_before)
            np.testing.assert_array_equal(ttt.p_mat, p_before)

        self.assertEqual(ttt.telemetry()["nonfinite_skips"], 6)


# =============================================================================
# 4. 1,200+ Update Long-Horizon Joseph-Form SPD Stability Test
# =============================================================================


class TestLongHorizonSPDStability(unittest.TestCase):
    def test_1200_updates_strictly_spd_zero_nan_under_outliers_and_rank_deficiency(self) -> None:
        rng = np.random.default_rng(2026)
        cfg = FastWeightTTTConfig(
            hidden_size=128,
            rank=16,
            forgetting_lambda=0.94,  # Naive RLS would wind up 0.94^-1200 ~ 10^32!
            reg_prior=1.0,
            max_b_norm=32.0,
            p_max_diag=100.0,
            spd_eps=1e-6,
            enable_domain_shift_reset=False,
            min_eval_tokens_for_rollback=9999,
        )
        ttt = FastWeightSpeculatorTTT(cfg)
        # Deliberately rank-deficient 4D input subspace + ||h||=65 outliers
        u_sub, _ = np.linalg.qr(rng.standard_normal((128, 4)))
        u_sub = u_sub.astype(np.float32)

        for step in range(1200):
            c = rng.standard_normal(4).astype(np.float32)
            h_t = u_sub @ c
            h_t[:4] = np.array([32.5, -32.5, 32.5, -32.5], dtype=np.float32)
            tgt_h = (rng.standard_normal(128) * 2.0).astype(np.float32)
            rep = ttt.update(h_t, tgt_h)
            self.assertTrue(rep.applied)

            if (step + 1) % 200 == 0:
                ok_spd, min_eig, max_eig = ttt.is_spd()
                self.assertTrue(ok_spd, f"P lost SPD at step {step + 1}: min={min_eig}, max={max_eig}")
                self.assertGreater(min_eig, 0.0)
                self.assertLessEqual(float(np.max(np.diag(ttt.p_mat))), cfg.p_max_diag + 1e-3)
                # Exact mathematical trace bound: lambda_max(P) <= trace(P) <= rank * p_max_diag
                self.assertLessEqual(max_eig, cfg.p_max_diag * cfg.rank + 1e-2)
                self.assertTrue(np.all(np.isfinite(ttt.b_fast)))
                self.assertTrue(np.all(np.isfinite(ttt.p_mat)))
                self.assertLessEqual(ttt.b_frob_norm(), cfg.max_b_norm + 1e-3)

        tel = ttt.telemetry()
        self.assertEqual(tel["updates_applied"], 1200)
        self.assertGreater(tel["p_windup_clips"], 0)
        self.assertEqual(tel["nonfinite_skips"], 0)


# =============================================================================
# 5. Multi-Domain Shift, Fail-Closed Rollback, & 0.000% IQ Loss Verification
# =============================================================================


class TestMultiDomainAdaptationAndSafety(unittest.TestCase):
    def test_multi_domain_shift_rapid_adaptation_and_clean_recovery(self) -> None:
        lm_head, domains = _build_synthetic_domains(hidden_size=256, vocab_size=128, subspace_dim=6, seed=1234)
        cfg = FastWeightTTTConfig(
            hidden_size=256,
            rank=16,
            forgetting_lambda=0.94,
            reg_prior=0.5,
            draft_depth=4,
        )
        ttt = FastWeightSpeculatorTTT(cfg)
        rng = np.random.default_rng(777)

        domain_gains: dict[str, float] = {}
        early_gains: dict[str, float] = {}
        for name, u_mat, v_out, bias in domains:
            early_base, early_ttt = [], []
            post_base, post_ttt = [], []
            for t in range(35):
                h_t, base_h, tgt_h, tgt_tok = _sample_domain_step(
                    rng, u_mat, v_out, bias, lm_head, inject_qwen4_outliers=True
                )
                rep = ttt.update(h_t, tgt_h, tgt_tok, base_draft_h=base_h, lm_head=lm_head)
                self.assertTrue(rep.applied)
                self.assertIsNotNone(rep.base_top1_hit)
                self.assertIsNotNone(rep.adapted_top1_hit)
                if 5 <= t < 15:
                    early_base.append(1.0 if rep.base_top1_hit else 0.0)
                    early_ttt.append(1.0 if rep.adapted_top1_hit else 0.0)
                if t >= 10:
                    post_base.append(1.0 if rep.base_top1_hit else 0.0)
                    post_ttt.append(1.0 if rep.adapted_top1_hit else 0.0)

            early_gains[name] = float(np.mean(early_ttt) - np.mean(early_base))
            domain_gains[name] = float(np.mean(post_ttt) - np.mean(post_base))
            # Every single domain lifts accuracy by >= +25% within 5-15 tokens and >= +45% post-10!
            self.assertGreaterEqual(
                early_gains[name],
                0.25,
                f"Domain {name} early 5-15 token top-1 gain too small: {early_gains[name]:.3f}",
            )
            self.assertGreaterEqual(
                domain_gains[name],
                0.45,
                f"Domain {name} post-10 top-1 gain too small: {domain_gains[name]:.3f}",
            )

        tel = ttt.telemetry()
        self.assertGreaterEqual(tel["domain_shift_resets"], 2)
        self.assertGreater(tel["alpha_gain"], 1.0)
        ok_spd, min_eig, _ = ttt.is_spd()
        self.assertTrue(ok_spd and min_eig > 0.0)

        # Explicit session reset zeroes B_fast and restores P = (1/reg)*I
        prev_resets = tel["resets"]
        ttt.on_session_reset()
        self.assertEqual(ttt.telemetry()["resets"], prev_resets + 1)
        self.assertEqual(ttt.telemetry()["last_reset_reason"], "session_reset")
        np.testing.assert_array_equal(ttt.b_fast, np.zeros_like(ttt.b_fast))
        np.testing.assert_allclose(
            ttt.p_mat, (1.0 / cfg.reg_prior) * np.eye(cfg.rank, dtype=np.float32), atol=1e-6
        )

    def test_wave40c_robust_rmsnorm_beats_raw_input_under_qwen4_outliers(self) -> None:
        lm_head, domains = _build_synthetic_domains(hidden_size=256, vocab_size=128, subspace_dim=6, seed=99)
        _, u_mat, v_out, _ = domains[0]
        zero_bias = np.zeros(256, dtype=np.float32)
        cfg_robust = FastWeightTTTConfig(hidden_size=256, rank=16, use_robust_rmsnorm=True)
        cfg_raw = FastWeightTTTConfig(hidden_size=256, rank=16, use_robust_rmsnorm=False)
        ttt_robust = FastWeightSpeculatorTTT(cfg_robust)
        ttt_raw = FastWeightSpeculatorTTT(cfg_raw)

        rng = np.random.default_rng(42)
        rob_hits, raw_hits = [], []
        for t in range(40):
            h_t, base_h, tgt_h, tgt_tok = _sample_domain_step(
                rng, u_mat, v_out, zero_bias, lm_head, inject_qwen4_outliers=True
            )
            # Randomize massive-activation outlier amplitude & signs (30..130) to stress-test norm!
            h_t[:4] = (rng.standard_normal(4) * 65.0).astype(np.float32)
            r1 = ttt_robust.update(h_t, tgt_h, tgt_tok, base_draft_h=base_h, lm_head=lm_head)
            r2 = ttt_raw.update(h_t, tgt_h, tgt_tok, base_draft_h=base_h, lm_head=lm_head)
            if t >= 10:
                rob_hits.append(1.0 if r1.adapted_top1_hit else 0.0)
                raw_hits.append(1.0 if r2.adapted_top1_hit else 0.0)
        self.assertGreater(float(np.mean(rob_hits)), float(np.mean(raw_hits)) + 0.15)

    def test_fail_closed_rollback_dampens_gate_on_regression(self) -> None:
        rng = np.random.default_rng(321)
        d_dim, vocab = 64, 32
        lm_head = (rng.standard_normal((vocab, d_dim)) * 0.8).astype(np.float32)
        cfg = FastWeightTTTConfig(
            hidden_size=d_dim,
            rank=8,
            warmup_tokens=1,
            min_eval_tokens_for_rollback=4,
            rollback_alpha_margin=0.02,
            rollback_patience=2,
            max_kl_budget=0.15,
            enable_domain_shift_reset=False,
        )
        ttt = FastWeightSpeculatorTTT(cfg)
        # First warm up on biased targets, then switch to base == target (zero residual)
        # across novel orthogonal inputs so stale B_fast repeatedly hurts KL & acceptance!
        for _ in range(4):
            h_w = rng.standard_normal(d_dim).astype(np.float32)
            base_w = rng.standard_normal(d_dim).astype(np.float32)
            ttt.update(h_w, base_w + 3.0 * np.ones(d_dim, dtype=np.float32), base_draft_h=base_w, lm_head=lm_head)

        saw_rollback = False
        min_gate = 1.0
        for _ in range(8):
            h_new = rng.standard_normal(d_dim).astype(np.float32)
            base_good = rng.standard_normal(d_dim).astype(np.float32)
            tgt_tok = int(np.argmax(base_good @ lm_head.T))
            rep = ttt.update(h_new, base_good, tgt_tok, base_draft_h=base_good, lm_head=lm_head)
            if rep.triggered_rollback:
                saw_rollback = True
            min_gate = min(min_gate, rep.gate_alpha)
        self.assertTrue(saw_rollback)
        self.assertGreaterEqual(ttt.telemetry()["rollbacks"], 1)
        self.assertLess(min_gate, 0.5)

    def test_lossless_verification_guarantees_zero_target_iq_loss(self) -> None:
        rng = np.random.default_rng(2025)
        vocab = 16
        # 1. Greedy lossless verification: 50 bursts even with adversarial wrong drafts -> 100% exact target match!
        for _ in range(50):
            d_depth = 4
            target_seq = [rng.standard_normal(vocab).astype(np.float64) for _ in range(d_depth + 1)]
            # Adversarial negated draft logits
            draft_seq = [-z for z in target_seq[:d_depth]]
            draft_toks = [int(np.argmax(z)) for z in draft_seq]
            res = verify_draft_tokens_lossless(target_seq, draft_seq, draft_toks, temperature=0.0)
            self.assertTrue(res.exact_target_match)
            for idx, emitted_tok in enumerate(res.accepted_tokens):
                self.assertEqual(emitted_tok, int(np.argmax(target_seq[idx])))

        # 2. Stochastic SpecInfer verification: exact target distribution (TV < 0.03 across 4,000 samples)
        t_logits = rng.standard_normal(vocab).astype(np.float64) * 1.4
        d_logits = rng.standard_normal(vocab).astype(np.float64) * 1.4  # Completely mismatched draft!
        z_t = (t_logits - np.max(t_logits)) / 0.9
        p_target = np.exp(z_t) / np.sum(np.exp(z_t))
        z_d = (d_logits - np.max(d_logits)) / 0.9
        p_draft = np.exp(z_d) / np.sum(np.exp(z_d))

        counts = np.zeros(vocab, dtype=np.float64)
        n_trials = 4000
        for _ in range(n_trials):
            draft_tok = int(rng.choice(vocab, p=p_draft))
            ver = verify_draft_tokens_lossless(
                [t_logits, t_logits], [d_logits], [draft_tok], temperature=0.9, rng=rng
            )
            counts[ver.accepted_tokens[0]] += 1.0
        p_emp = counts / float(n_trials)
        tv_dist = 0.5 * float(np.sum(np.abs(p_emp - p_target)))
        self.assertLess(tv_dist, 0.03, f"Stochastic lossless verification TV too large: {tv_dist:.4f}")


# =============================================================================
# 6. Runtime Wiring, Wrapper, Telemetry, & FP16 Tests
# =============================================================================


class TestRuntimeWiringAndFP16(unittest.TestCase):
    def test_attach_detach_qwen4_runtime_and_json_telemetry(self) -> None:
        cfg = FastWeightTTTConfig(hidden_size=128, rank=8, weight_dtype="float16")
        ttt = FastWeightSpeculatorTTT(cfg)
        dummy_e1 = SimpleNamespace(tag="eagle_v1")
        dummy_e2 = SimpleNamespace(tag="eagle_v2")
        runtime = SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": ARCH_RTX5090},
            text_config=SimpleNamespace(hidden_size=128),
            _eagle_drafter=dummy_e1,
            _eagle_v2_drafter=dummy_e2,
        )
        info = ttt.attach_to_qwen4_runtime(runtime, wrap_eagle_heads=True, auto_warmup=False)
        self.assertTrue(info["attached"])
        self.assertIs(runtime._ttt_speculator_adapter, ttt)
        self.assertIsInstance(runtime._eagle_drafter, FastWeightDraftHeadWrapper)
        self.assertIsInstance(runtime._eagle_v2_drafter, FastWeightDraftHeadWrapper)
        self.assertEqual(runtime._eagle_drafter.tag, "eagle_v1")
        self.assertEqual(runtime._eagle_v2_drafter.tag, "eagle_v2")

        rng = np.random.default_rng(11)
        lm_head = rng.standard_normal((32, 128)).astype(np.float32) * 0.4
        h = rng.standard_normal(128).astype(np.float32)
        base = rng.standard_normal(128).astype(np.float32) * 0.2
        tgt = base + rng.standard_normal(128).astype(np.float32) * 0.5
        rep = runtime._eagle_v2_drafter.record_verified_transition(
            h, tgt, int(np.argmax(tgt @ lm_head.T)), base_draft_h=base, lm_head=lm_head
        )
        self.assertTrue(rep.applied)

        tel = runtime.ttt_speculator_telemetry()
        for key in (
            "updates_applied",
            "mean_update_us",
            "base_top1",
            "adapted_top1",
            "alpha_gain",
            "rollbacks",
            "resets",
        ):
            self.assertIn(key, tel)
        # Must be strictly JSON-serializable for `/health`
        encoded = json.dumps(tel, allow_nan=False)
        self.assertIn("updates_applied", encoded)

        runtime.reset_ttt_speculator()
        self.assertEqual(ttt.telemetry()["resets"], 1)

        ttt.detach_from_qwen4_runtime(runtime)
        self.assertIsNone(runtime._ttt_speculator_adapter)
        self.assertIs(runtime._eagle_drafter, dummy_e1)
        self.assertIs(runtime._eagle_v2_drafter, dummy_e2)

    def test_expected_accepted_tokens_and_overlap_bounds(self) -> None:
        self.assertAlmostEqual(expected_accepted_tokens(0.0, depth=4), 1.0, places=9)
        self.assertAlmostEqual(expected_accepted_tokens(1.0, depth=4), 5.0, places=9)
        self.assertAlmostEqual(expected_accepted_tokens(0.5, depth=4), 1.9375, places=9)
        logits = np.array([2.0, 0.5, -1.0, 0.0], dtype=np.float32)
        beta, kl, top1 = exact_token_acceptance_overlap(logits, logits)
        self.assertAlmostEqual(beta, 1.0, places=9)
        self.assertAlmostEqual(kl, 0.0, places=9)
        self.assertTrue(top1)


# =============================================================================
# 7. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill `.cubin`
# =============================================================================


class TestDualBlackwellCubinAssembly(unittest.TestCase):
    def test_ptx_emit_and_dual_blackwell_zero_spill_cubin(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in TTT_CUBIN_KERNELS:
                ptx = emit_ttt_kernel_ptx(kname, arch=arch)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}", ptx)

        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available in environment")

        with tempfile.TemporaryDirectory(prefix="helix-ttt-cubin-") as tmpdir:
            asm = BlackwellPTXAssembler(cache_dir=tmpdir, default_arch=ARCH_RTX5090)
            eng = BlackwellRLSCubinEngine(assembler=asm, default_arch=ARCH_RTX5090)
            # First compile into fresh empty tmpdir with use_cache=True populates disk cache
            dual = eng.verify_dual_blackwell_zero_spill(use_cache=True)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in TTT_CUBIN_KERNELS:
                    art = dual[arch][kname]
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertEqual(elf["elf_class"], ELFCLASS64)
                    self.assertEqual(elf["elf_machine"], EM_CUDA)
                    self.assertTrue(art.stats.zero_spill, f"{arch}/{kname} spilled: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)

            # Verify warm disk cache reload in fresh assembler instance
            asm2 = BlackwellPTXAssembler(cache_dir=tmpdir, default_arch=ARCH_RTX5090)
            eng2 = BlackwellRLSCubinEngine(assembler=asm2, default_arch=ARCH_RTX5090)
            art_cached = eng2.compile_kernel(
                "hlx_rls_sherman_morrison_rank16_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertTrue(art_cached.cache_hit)
            self.assertEqual(art_cached.cache_layer, "disk")


# =============================================================================
# 8. Live RTX 5090 (`sm_120a`, `< 12 MB` PEAK VRAM!) CUDA Verification
# =============================================================================


@unittest.skipUnless(_has_live_cuda(), "Requires live CUDA GPU (skipped under CPU-only CI)")
class TestLiveBlackwellRTX5090(unittest.TestCase):
    def test_cubin_fp64_parity_nonfinite_guard_and_1000_step_spd_under_12mb(self) -> None:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        eng = BlackwellRLSCubinEngine()
        for d_dim, rank in ((2048, 16), (2560, 16), (17, 8)):
            cfg = FastWeightTTTConfig(
                hidden_size=d_dim,
                rank=rank,
                forgetting_lambda=0.96,
                reg_prior=1.0,
                max_b_norm=1e6,
                enable_domain_shift_reset=False,
                min_eval_tokens_for_rollback=999,
            )
            ttt = FastWeightSpeculatorTTT(cfg, device="cuda", cubin_engine=eng)
            warm = ttt.warmup_cubin()
            self.assertTrue(warm["cubin_warmed"])

            rng = np.random.default_rng(70 + d_dim + rank)
            b_ref = np.zeros((d_dim, rank), dtype=np.float64)
            p_ref = np.eye(rank, dtype=np.float64)
            a_np = ttt.a_proj.cpu().numpy().astype(np.float64)
            for _ in range(15):
                h_np = (rng.standard_normal(d_dim) * 0.35).astype(np.float32)
                h_np[: min(4, d_dim)] = np.float32(32.5)
                tgt_np = (rng.standard_normal(d_dim) * 0.5).astype(np.float32)
                base_np = (rng.standard_normal(d_dim) * 0.5).astype(np.float32)
                rep = ttt.update(
                    torch.from_numpy(h_np).cuda(),
                    torch.from_numpy(tgt_np).cuda(),
                    base_draft_h=torch.from_numpy(base_np).cuda(),
                    backend="cubin",
                )
                self.assertTrue(rep.applied)
                self.assertEqual(rep.backend, "cubin")
                ref = ref_rls_sherman_morrison_step_fp64(
                    b_fast=b_ref,
                    p_mat=p_ref,
                    target_h=tgt_np,
                    base_h=base_np,
                    h_t=h_np,
                    a_proj=a_np,
                    forgetting_lambda=0.96,
                    max_b_norm=1e6,
                    p_max_diag=100.0,
                    spd_eps=1e-6,
                    rms_norm_eps=1e-6,
                    include_bias=True,
                    use_robust_rmsnorm=True,
                )
                b_ref, p_ref = ref["b_fast"], ref["p_mat"]

            self.assertLess(float(np.max(np.abs(ttt.b_fast.cpu().numpy() - b_ref))), 1e-4)
            self.assertLess(float(np.max(np.abs(ttt.p_mat.cpu().numpy() - p_ref))), 1e-4)

            # Predict `.cubin` parity
            out_cu = ttt.adapt_hidden(
                torch.from_numpy(h_np).cuda(),
                torch.from_numpy(base_np).cuda(),
                gate_alpha=0.8,
                backend="cubin",
            )
            out_ref = ref_rls_predict_delta_f32(
                b_fast=ttt.b_fast.cpu().numpy(),
                h_t=h_np,
                a_proj=ttt.a_proj.cpu().numpy(),
                base_h=base_np,
                gate_alpha=0.8,
            )
            self.assertLess(float(np.max(np.abs(out_cu.cpu().numpy() - out_ref))), 1e-4)

            # Fail-closed GPU NaN guard: zero mutation on GPU!
            b_snap = ttt.b_fast.clone()
            p_snap = ttt.p_mat.clone()
            h_nan = torch.from_numpy(h_np).cuda()
            h_nan[0] = float("nan")
            rep_nan = ttt.update(
                h_nan,
                torch.from_numpy(tgt_np).cuda(),
                base_draft_h=torch.from_numpy(base_np).cuda(),
                backend="cubin",
            )
            self.assertFalse(rep_nan.applied)
            self.assertTrue(rep_nan.rejected_nonfinite)
            self.assertTrue(torch.equal(ttt.b_fast, b_snap))
            self.assertTrue(torch.equal(ttt.p_mat, p_snap))

        # 1,050 consecutive GPU zero-sync updates at canonical Qwen4 D=2048, R=16 -> strictly SPD!
        cfg_q4 = FastWeightTTTConfig(
            hidden_size=2048,
            rank=16,
            forgetting_lambda=0.94,
            reg_prior=1.0,
            max_b_norm=64.0,
            p_max_diag=100.0,
        )
        ttt_q4 = FastWeightSpeculatorTTT(cfg_q4, device="cuda", cubin_engine=eng)
        ttt_q4.warmup_cubin()
        h_pool = torch.randn((16, 2048), device="cuda", dtype=torch.float32) * 0.35
        h_pool[:, :4] = torch.tensor([32.5, -32.5, 32.5, -32.5], device="cuda")
        t_pool = torch.randn((16, 2048), device="cuda", dtype=torch.float32) * 0.5
        b_pool = torch.randn((16, 2048), device="cuda", dtype=torch.float32) * 0.5
        for i in range(1050):
            idx = i & 15
            ttt_q4.update_gpu_zero_sync(h_pool[idx], t_pool[idx], b_pool[idx])
        torch.cuda.synchronize()
        ok_spd, min_eig, max_eig = ttt_q4.is_spd()
        self.assertTrue(ok_spd, f"GPU P lost SPD after 1050 updates: min={min_eig}, max={max_eig}")
        self.assertGreater(min_eig, 0.0)
        self.assertLessEqual(ttt_q4.b_frob_norm(), cfg_q4.max_b_norm + 1e-2)
        self.assertTrue(bool(torch.isfinite(ttt_q4.b_fast).all().item()))
        self.assertTrue(bool(torch.isfinite(ttt_q4.p_mat).all().item()))

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.3f} MiB exceeded 12 MB ceiling!")

    def test_live_gpu_multi_domain_cudagraph_and_sub_100us_latency(self) -> None:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 1. Live GPU multi-domain shift (Code -> Math -> Novel -> JSON with ||h||=65 outliers)
        lm_np, domains = _build_synthetic_domains(hidden_size=256, vocab_size=128, subspace_dim=6, seed=404)
        lm_cu = torch.from_numpy(lm_np).cuda()
        cfg_dom = FastWeightTTTConfig(hidden_size=256, rank=16, forgetting_lambda=0.94, reg_prior=0.5, draft_depth=4)
        ttt_dom = FastWeightSpeculatorTTT(cfg_dom, device="cuda")
        ttt_dom.warmup_cubin()
        rng = np.random.default_rng(404)
        for name, u_mat, v_out, bias in domains:
            b_hits, a_hits = [], []
            for t in range(35):
                h_np, base_np, tgt_np, tgt_tok = _sample_domain_step(
                    rng, u_mat, v_out, bias, lm_np, inject_qwen4_outliers=True
                )
                rep = ttt_dom.update(
                    torch.from_numpy(h_np).cuda(),
                    torch.from_numpy(tgt_np).cuda(),
                    tgt_tok,
                    base_draft_h=torch.from_numpy(base_np).cuda(),
                    lm_head=lm_cu,
                    backend="cubin",
                )
                self.assertTrue(rep.applied)
                if t >= 10:
                    b_hits.append(1.0 if rep.base_top1_hit else 0.0)
                    a_hits.append(1.0 if rep.adapted_top1_hit else 0.0)
            self.assertGreaterEqual(
                float(np.mean(a_hits) - np.mean(b_hits)),
                0.35,
                f"Live GPU domain {name} gain too small: {np.mean(b_hits):.3f} -> {np.mean(a_hits):.3f}",
            )

        # 2. Canonical Qwen4 (D=2048, R=16) CUDAGraph capture/replay + latency benchmark (< 100 us/step!)
        cfg_q4 = FastWeightTTTConfig(hidden_size=2048, rank=16, forgetting_lambda=0.96, reg_prior=1.0)
        ttt_q4 = FastWeightSpeculatorTTT(cfg_q4, device="cuda")
        ttt_q4.warmup_cubin()
        pool = ttt_q4.static_pool
        assert pool is not None
        pool.h_t.copy_(torch.randn(2048, device="cuda") * 0.35)
        pool.h_t[:4] = torch.tensor([32.5, -32.5, 32.5, -32.5], device="cuda")
        pool.base_h.copy_(torch.randn(2048, device="cuda") * 0.5)
        pool.target_h.copy_(torch.randn(2048, device="cuda") * 0.5)

        # Warmup before capture
        for _ in range(10):
            ttt_q4.predict_gpu_zero_sync(pool.h_t, pool.base_h, pool.out_h, gate_alpha=1.0)
            ttt_q4.update_gpu_zero_sync(pool.h_t, pool.target_h, pool.base_h)
        torch.cuda.synchronize()
        ttt_q4.reset(reason="pre_capture")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ttt_q4.predict_gpu_zero_sync(pool.h_t, pool.base_h, pool.out_h, gate_alpha=1.0)
            ttt_q4.update_gpu_zero_sync(pool.h_t, pool.target_h, pool.base_h)
        torch.cuda.synchronize()
        self.assertTrue(pool.verify_data_ptrs_invariant(raise_on_drift=True))

        # Replay invariance vs fresh non-graph execution
        ttt_q4.reset(reason="replay_verify")
        graph.replay()
        torch.cuda.synchronize()
        b_g = ttt_q4.b_fast.clone()
        p_g = ttt_q4.p_mat.clone()
        out_g = pool.out_h.clone()

        ttt_q4.reset(reason="eager_verify")
        ttt_q4.predict_gpu_zero_sync(pool.h_t, pool.base_h, pool.out_h, gate_alpha=1.0)
        ttt_q4.update_gpu_zero_sync(pool.h_t, pool.target_h, pool.base_h)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(b_g, ttt_q4.b_fast))
        self.assertTrue(torch.equal(p_g, ttt_q4.p_mat))
        self.assertTrue(torch.equal(out_g, pool.out_h))

        # Measure real GPU latency on RTX 5090
        n_iters = 300
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(n_iters):
            ttt_q4.update_gpu_zero_sync(pool.h_t, pool.target_h, pool.base_h)
        ev_e.record()
        torch.cuda.synchronize()
        update_us = ev_s.elapsed_time(ev_e) * 1000.0 / n_iters

        ev_s2 = torch.cuda.Event(enable_timing=True)
        ev_e2 = torch.cuda.Event(enable_timing=True)
        ev_s2.record()
        for _ in range(n_iters):
            graph.replay()
        ev_e2.record()
        torch.cuda.synchronize()
        graph_step_us = ev_s2.elapsed_time(ev_e2) * 1000.0 / n_iters

        self.assertLess(update_us, 80.0, f"update_gpu_zero_sync latency {update_us:.2f} us too high")
        self.assertLess(graph_step_us, 100.0, f"CUDAGraph step latency {graph_step_us:.2f} us >= 100 us")

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.3f} MiB exceeded 12 MB ceiling!")


if __name__ == "__main__":
    unittest.main()
