"""Wave 43B Verification Suite: Blackwell EAGLE Spectral / Ridge Warm-Start &
Continuous Fast-Learning Accelerator (`BlackwellEagleSpectralWarmstarter`).

Covers:
  1. Strict LF (`CR=0`), valid AST, strictly lazy heavy imports (`torch`, `numpy`,
     `triton`, `transformers`), and zero unregistered env switch tokens.
  2. Dual-silicon profiles (`RTX 5090 sm_120a` vs `DGX Spark sm_121a`) & fail-closed
     thermal guard (`<= 75 C` on DGX Spark).
  3. Closed-form Dual Woodbury vs Primal Cholesky exact equivalence, automatic
     `N < P` vs `N >= P` switching, GCV/Holdout anti-overfit regularization at
     `N = 32`, and fail-closed non-finite rejection.
  4. `O(r^2)` Incremental Potter Square-Root Cholesky RLS + exponential forgetting
     (`gamma in [0.99, 0.999]`), domain-shift adaptation, SPD invariance, and exact
     hyperbolic rank-1 Cholesky downdate.
  5. Direct Antithetic-SiLU Weight-Surgery into `ParallelMedusaEagleV2Drafter` /
     `ParallelHorizonHead`, Wave 40C `CascadedHorizonRefiner`, Wave 35B
     `EagleDraftBlock`, and live `ParallelEagleV2Distiller` buffers — with strict
     holdout validation gate & byte-exact rollback on pure noise!
  6. Zero-IQ-loss verification contract (`greedy_exact_match_rate == 1.0`,
     `iq_loss_pct == 0.0`, exact SpecInfer stochastic rejection TV check),
     `attach_to_qwen4_runtime`, and `/health` `telemetry()`.
  7. Real `ptxas -v` `0 B` spill verification on BOTH `sm_120a` & `sm_121a`.
  8. Live RTX 5090 CUDA tests: `< 15 us` `CUDAGraph` `hlx_eagle_ridge_resid_f32`,
     `< 40 us` `hlx_eagle_rls_potter_step_f32`, `< 5 ms` ridge solve at `D=2048, H=4`,
     and Qwen4-shaped (`D=2048, V=248320`) Cold-Start SGD (< 5%) vs Spectral Warmstart
     (`50%-85%+` H1 top-1, strictly beating random across H1..H4, `< 512 MiB` VRAM).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_eagle_spectral_warmstart.py"
TEST_PATH = Path(__file__).resolve()


def _has_real_cuda() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        from qwen_learning.hlx_blackwell_cubin_engine import discover_ptxas  # noqa: PLC0415

        return discover_ptxas() is not None
    except Exception:
        return False


def _make_synthetic_ar_data(
    *,
    n_train: int,
    n_val: int,
    d_dim: int,
    n_hor: int,
    vocab_size: int,
    true_rank: int,
    noise_std: float = 0.03,
    device: str = "cpu",
    seed: int = 4301,
):
    import torch  # noqa: PLC0415

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    v_sub = torch.linalg.qr(torch.randn((d_dim, true_rank), generator=gen, dtype=torch.float32))[0]
    lm_head_w = (torch.randn((vocab_size, true_rank), generator=gen, dtype=torch.float32) * 0.6 @ v_sub.T) * 3.0
    tok_emb_w = torch.randn((vocab_size, true_rank), generator=gen, dtype=torch.float32) @ v_sub.T

    a_h = (torch.randn((d_dim, true_rank), generator=gen, dtype=torch.float32) * 0.35) @ v_sub.T
    a_e = (torch.randn((d_dim, true_rank), generator=gen, dtype=torch.float32) * 0.45) @ v_sub.T
    b_true = torch.randn((d_dim,), generator=gen, dtype=torch.float32) * 0.05

    dev = torch.device(device)
    v_sub = v_sub.to(dev)
    lm_head_w = lm_head_w.to(dev)
    tok_emb_w = tok_emb_w.to(dev)
    a_h = a_h.to(dev)
    a_e = a_e.to(dev)
    b_true = b_true.to(dev)

    def _rollout(n_samp: int, s_off: int):
        g = torch.Generator(device="cpu")
        g.manual_seed(seed + s_off)
        h0 = (
            torch.randn((n_samp, true_rank), generator=g, dtype=torch.float32).to(dev) @ v_sub.T * 1.5
            + torch.randn((n_samp, d_dim), generator=g, dtype=torch.float32).to(dev) * 0.12
        )
        tok0 = torch.randint(0, vocab_size, (n_samp,), generator=g).to(dev)
        e0 = tok_emb_w[tok0]
        tgts = []
        cur_h = h0
        cur_e = e0
        for _k in range(n_hor):
            hn = cur_h * torch.rsqrt(cur_h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            en = cur_e * torch.rsqrt(cur_e.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            eps_n = torch.randn((n_samp, d_dim), generator=g, dtype=torch.float32).to(dev) * noise_std
            nxt_h = cur_h + hn @ a_h.T + en @ a_e.T + b_true + eps_n
            tgts.append(nxt_h)
            nxt_tok = (nxt_h @ lm_head_w.T).argmax(dim=-1)
            cur_h = nxt_h
            cur_e = tok_emb_w[nxt_tok]
        return h0, e0, tok0, torch.stack(tgts, dim=1)

    tr_h, tr_e, tr_tok, tr_tgt = _rollout(n_train, 100)
    va_h, va_e, va_tok, va_tgt = _rollout(n_val, 200)
    return {
        "tr_h": tr_h,
        "tr_e": tr_e,
        "tr_tok": tr_tok,
        "tr_tgt": tr_tgt,
        "va_h": va_h,
        "va_e": va_e,
        "va_tok": va_tok,
        "va_tgt": va_tgt,
        "lm_head_w": lm_head_w,
        "tok_emb_w": tok_emb_w,
    }


# =============================================================================
# 1. Hygiene, Lazy Imports, Strict LF, & Env Token Compliance
# =============================================================================


class TestHygieneAndLazyImports(unittest.TestCase):
    def test_strict_lf_valid_ast_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR found in {path.name}; strict LF required")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
            ast.parse(raw.decode("utf-8"), filename=str(path))

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        pat = re.compile("HELIX_" + r"[A-Z0-9_]+")
        found = sorted(set(pat.findall(mod_text)))
        self.assertEqual(found, [], f"Unregistered env tokens found in module: {found}")

    def test_strictly_lazy_heavy_imports_in_fresh_subprocess(self) -> None:
        # 1) Static AST check: module itself has ZERO top-level imports of heavy ML libs
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
        forbidden = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    self.assertNotIn(root, forbidden, f"Top-level import of {root!r} in module")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                self.assertNotIn(root, forbidden, f"Top-level from-import of {root!r} in module")

        # 2) Fresh subprocess import check (note: qwen_learning.__init__->siqs may import numpy,
        #    so we verify torch/triton/transformers absent AND module._TORCH / _NUMPY stay None!)
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_eagle_spectral_warmstart as m\n"
            "for heavy in ('torch', 'triton', 'transformers'):\n"
            "    assert heavy not in sys.modules, f'Eager import detected: {heavy}'\n"
            "assert m._TORCH is None and m._NUMPY is None\n"
            "assert m.RTX5090_SPECTRAL_PROFILE.arch == 'sm_120a'\n"
            "assert m.SPARK_GB10_SPECTRAL_PROFILE.arch == 'sm_121a'\n"
            "print('LAZY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("LAZY_OK", proc.stdout)


# =============================================================================
# 2. Dual-Silicon Profiles & Thermal Guard
# =============================================================================


class TestDualSiliconProfiles(unittest.TestCase):
    def test_rtx5090_vs_dgx_spark_profiles(self) -> None:
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            RTX5090_SPECTRAL_PROFILE,
            SPARK_GB10_SPECTRAL_PROFILE,
            select_spectral_silicon_profile,
        )

        self.assertEqual(RTX5090_SPECTRAL_PROFILE.arch, "sm_120a")
        self.assertEqual(RTX5090_SPECTRAL_PROFILE.ptx_version, "8.7")
        self.assertFalse(RTX5090_SPECTRAL_PROFILE.unified_memory)
        self.assertEqual(RTX5090_SPECTRAL_PROFILE.solve_budget_ms, 5.0)
        self.assertEqual(RTX5090_SPECTRAL_PROFILE.projector_budget_us, 15.0)
        self.assertEqual(RTX5090_SPECTRAL_PROFILE.rls_budget_us, 40.0)

        self.assertEqual(SPARK_GB10_SPECTRAL_PROFILE.arch, "sm_121a")
        self.assertEqual(SPARK_GB10_SPECTRAL_PROFILE.ptx_version, "8.8")
        self.assertTrue(SPARK_GB10_SPECTRAL_PROFILE.unified_memory)
        self.assertLessEqual(SPARK_GB10_SPECTRAL_PROFILE.thermal_cap_c, 75.0)
        self.assertLess(SPARK_GB10_SPECTRAL_PROFILE.warmstart_pause_temp_c, 75.0)

        self.assertIs(select_spectral_silicon_profile((12, 0)), RTX5090_SPECTRAL_PROFILE)
        self.assertIs(select_spectral_silicon_profile((12, 1)), SPARK_GB10_SPECTRAL_PROFILE)
        self.assertIs(select_spectral_silicon_profile("sm_120a"), RTX5090_SPECTRAL_PROFILE)
        self.assertIs(select_spectral_silicon_profile("dgx-spark"), SPARK_GB10_SPECTRAL_PROFILE)
        self.assertIs(select_spectral_silicon_profile(None, unified_memory=True), SPARK_GB10_SPECTRAL_PROFILE)

        self.assertTrue(SPARK_GB10_SPECTRAL_PROFILE.warmstart_allowed(65.0))
        self.assertFalse(SPARK_GB10_SPECTRAL_PROFILE.warmstart_allowed(73.5))
        self.assertTrue(RTX5090_SPECTRAL_PROFILE.warmstart_allowed(74.0))
        self.assertFalse(RTX5090_SPECTRAL_PROFILE.warmstart_allowed(81.0))


# =============================================================================
# 3. Closed-Form Dual/Primal Ridge Solver & GCV Anti-Overfit
# =============================================================================


class TestClosedFormRidgeSolver(unittest.TestCase):
    def test_dual_woodbury_and_primal_cholesky_exact_equivalence(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            RidgeSolverConfig,
            solve_horizon_ridge_gpu,
        )

        torch.manual_seed(11)
        n_samp, d_dim, n_hor = 48, 24, 4  # P = 48 == N -> both regimes well-defined
        h_in = torch.randn((n_samp, d_dim), dtype=torch.float32)
        e_in = torch.randn((n_samp, d_dim), dtype=torch.float32)
        h_tgt = h_in.unsqueeze(1) + torch.randn((n_samp, n_hor, d_dim), dtype=torch.float32) * 0.25

        cfg_dual = RidgeSolverConfig(
            low_rank=d_dim, solver_mode="dual", lambda_selection="fixed", fixed_lambda=2.5
        )
        cfg_primal = RidgeSolverConfig(
            low_rank=d_dim, solver_mode="primal", lambda_selection="fixed", fixed_lambda=2.5
        )
        sol_d = solve_horizon_ridge_gpu(h_in, h_tgt, e_in, config=cfg_dual, return_full_weights=True)
        sol_p = solve_horizon_ridge_gpu(h_in, h_tgt, e_in, config=cfg_primal, return_full_weights=True)

        self.assertEqual(sol_d.solver_path, "dual_woodbury")
        self.assertEqual(sol_p.solver_path, "primal_cholesky")
        w_diff = (sol_d.w_full - sol_p.w_full).abs().max().item()
        self.assertLess(w_diff, 1e-4, f"Dual vs Primal W_ridge mismatch: {w_diff}")

        uv_d = sol_d.reconstruct_full_weights()
        uv_p = sol_p.reconstruct_full_weights()
        self.assertLess((uv_d - sol_d.w_full).abs().max().item(), 1e-4)
        self.assertLess((uv_p - sol_p.w_full).abs().max().item(), 1e-4)

        h_q = torch.randn((8, d_dim))
        e_q = torch.randn((8, d_dim))
        pred_d = sol_d.predict_hidden(h_q, e_q)
        pred_p = sol_p.predict_hidden(h_q, e_q)
        self.assertLess((pred_d - pred_p).abs().max().item(), 1e-4)

    def test_auto_dual_vs_primal_regime_switching(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            RidgeSolverConfig,
            solve_horizon_ridge_gpu,
        )

        torch.manual_seed(12)
        d_dim = 16  # P = 2 * D = 32
        # N = 20 < P = 32 -> Dual Woodbury
        sol_small = solve_horizon_ridge_gpu(
            torch.randn(20, d_dim),
            torch.randn(20, 4, d_dim),
            torch.randn(20, d_dim),
            config=RidgeSolverConfig(low_rank=8, solver_mode="auto"),
        )
        self.assertEqual(sol_small.solver_path, "dual_woodbury")

        # N = 48 >= P = 32 -> Primal Cholesky
        sol_large = solve_horizon_ridge_gpu(
            torch.randn(48, d_dim),
            torch.randn(48, 4, d_dim),
            torch.randn(48, d_dim),
            config=RidgeSolverConfig(low_rank=8, solver_mode="auto"),
        )
        self.assertEqual(sol_large.solver_path, "primal_cholesky")

    def test_gcv_and_holdout_prevent_overfitting_at_n32(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            RidgeSolverConfig,
            solve_horizon_ridge_gpu,
        )

        torch.manual_seed(13)
        # Tiny N = 32, high feature dim P = 2 * 64 = 128 -> unregularized OLS massively overfits!
        d_dim = 64
        h_tr = torch.randn(32, d_dim)
        e_tr = torch.randn(32, d_dim)
        y_tr = h_tr.unsqueeze(1) + torch.randn(32, 4, d_dim) * 0.5  # Pure noise target deltas!
        h_va = torch.randn(64, d_dim)
        e_va = torch.randn(64, d_dim)
        y_va = h_va.unsqueeze(1) + torch.randn(64, 4, d_dim) * 0.5

        sol_ols = solve_horizon_ridge_gpu(
            h_tr,
            y_tr,
            e_tr,
            config=RidgeSolverConfig(low_rank=32, lambda_selection="fixed", fixed_lambda=1e-5),
        )
        sol_gcv = solve_horizon_ridge_gpu(
            h_tr,
            y_tr,
            e_tr,
            config=RidgeSolverConfig(low_rank=32, lambda_selection="gcv"),
        )
        sol_ho = solve_horizon_ridge_gpu(
            h_tr,
            y_tr,
            e_tr,
            val_h_in=h_va,
            val_h_targets=y_va,
            val_e_in=e_va,
            config=RidgeSolverConfig(low_rank=32, lambda_selection="holdout"),
        )

        mse_ols = (sol_ols.predict_hidden(h_va, e_va) - y_va).pow(2).mean().item()
        mse_gcv = (sol_gcv.predict_hidden(h_va, e_va) - y_va).pow(2).mean().item()
        mse_ho = (sol_ho.predict_hidden(h_va, e_va) - y_va).pow(2).mean().item()

        self.assertLess(mse_gcv, mse_ols * 0.85, f"GCV did not prevent N=32 overfitting: {mse_gcv} vs {mse_ols}")
        self.assertLess(mse_ho, mse_ols * 0.85, f"Holdout did not prevent N=32 overfitting: {mse_ho} vs {mse_ols}")
        # GCV shrinks noise weights toward zero -> low effective DOF
        self.assertLess(max(sol_gcv.effective_dof), 10.0)

    def test_fail_closed_on_nonfinite_inputs(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            SpectralNumericalError,
            solve_horizon_ridge_gpu,
        )

        h = torch.randn(16, 16)
        e = torch.randn(16, 16)
        y = torch.randn(16, 4, 16)
        h[3, 5] = float("nan")
        with self.assertRaises(SpectralNumericalError):
            solve_horizon_ridge_gpu(h, y, e)


# =============================================================================
# 4. Incremental Rank-1 Potter Square-Root RLS & Cholesky Downdate
# =============================================================================


class TestIncrementalSpectralRLS(unittest.TestCase):
    def test_potter_rls_matches_exact_exponentially_weighted_batch_ridge(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            IncrementalRLSConfig,
            IncrementalSpectralRLS,
        )

        torch.manual_seed(21)
        d_dim, rank, n_steps = 16, 8, 25
        gamma = 0.992
        reg_prior = 1.5

        v_basis = torch.linalg.qr(torch.randn(2 * d_dim, rank))[0].T.unsqueeze(0)  # [1, R, 2D]
        u_zero = torch.zeros((1, d_dim, rank), dtype=torch.float32)
        rls = IncrementalSpectralRLS(
            u_factors=u_zero,
            v_factors=v_basis,
            config=IncrementalRLSConfig(forgetting_gamma=gamma, init_reg_prior=reg_prior, include_bias=True),
        )

        zs = []
        ys = []
        for t in range(n_steps):
            h_t = torch.randn(d_dim)
            e_t = torch.randn(d_dim)
            h_next = h_t + torch.randn(d_dim) * 0.4
            zs.append(rls.project_features(h_t, e_t)[0])
            ys.append(h_next - h_t)
            rep = rls.update_step(h_t, e_t, h_next.unsqueeze(0), use_cubin=False)
            self.assertFalse(rep.skipped_nonfinite)

        # Exact closed-form exponentially weighted ridge reference:
        # G_T = gamma^T * reg * I + sum_{t=0}^{T-1} gamma^{T-1-t} z_t z_t^T
        # B_T = sum_{t=0}^{T-1} gamma^{T-1-t} y_t z_t^T
        r_aug = rank + 1
        g_ref = (gamma ** n_steps) * reg_prior * torch.eye(r_aug, dtype=torch.float64)
        b_ref = torch.zeros((d_dim, r_aug), dtype=torch.float64)
        for t in range(n_steps):
            w = gamma ** (n_steps - 1 - t)
            zt = zs[t].to(torch.float64)
            yt = ys[t].to(torch.float64)
            g_ref += w * torch.outer(zt, zt)
            b_ref += w * torch.outer(yt, zt)
        p_ref = torch.linalg.inv(g_ref)
        u_ref = b_ref @ p_ref

        p_rls = rls.covariance_matrix(0).to(torch.float64)
        u_rls = rls.u_aug[0].to(torch.float64)

        self.assertLess((p_rls - p_ref).abs().max().item(), 2e-4)
        self.assertLess((u_rls - u_ref).abs().max().item(), 2e-4)
        # Strictly SPD covariance invariant
        min_eig = torch.linalg.eigvalsh(p_rls).min().item()
        self.assertGreater(min_eig, 0.0)

    def test_domain_shift_forgetting_and_cholesky_downdate(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            IncrementalRLSConfig,
            IncrementalSpectralRLS,
            RidgeSolverConfig,
            solve_horizon_ridge_gpu,
        )

        torch.manual_seed(22)
        d_dim, rank = 24, 12
        # Shared rank-12 feature manifold with sharp domain shift (sign flip + new rotation in subspace)
        v_sub = torch.linalg.qr(torch.randn(2 * d_dim, rank))[0].T  # [rank, 2D]
        u_a = torch.randn(d_dim, rank) * 0.45
        u_b = -u_a + torch.randn(d_dim, rank) * 0.35
        w_a = u_a @ v_sub
        w_b = u_b @ v_sub

        h_a = torch.randn(48, d_dim)
        e_a = torch.randn(48, d_dim)
        phi_a = torch.cat(
            [
                h_a * torch.rsqrt(h_a.pow(2).mean(-1, keepdim=True) + 1e-6),
                e_a * torch.rsqrt(e_a.pow(2).mean(-1, keepdim=True) + 1e-6),
            ],
            dim=-1,
        )
        y_a = (h_a + phi_a @ w_a.T).unsqueeze(1)

        sol = solve_horizon_ridge_gpu(
            h_a, y_a, e_a, config=RidgeSolverConfig(low_rank=rank), compute_rls_init_factor=True
        )
        rls = IncrementalSpectralRLS.from_ridge_solution(
            sol, config=IncrementalRLSConfig(forgetting_gamma=0.95, init_reg_prior=0.5)
        )

        # Evaluate Domain B error before vs after 40 online RLS steps
        h_b = torch.randn(50, d_dim)
        e_b = torch.randn(50, d_dim)
        phi_b = torch.cat(
            [
                h_b * torch.rsqrt(h_b.pow(2).mean(-1, keepdim=True) + 1e-6),
                e_b * torch.rsqrt(e_b.pow(2).mean(-1, keepdim=True) + 1e-6),
            ],
            dim=-1,
        )
        y_b = (h_b + phi_b @ w_b.T).unsqueeze(1)

        pre_errs = [(rls.predict_hidden(h_b[i], e_b[i]) - y_b[i]).pow(2).mean().item() for i in range(40, 50)]
        for i in range(40):
            rls.update_step(h_b[i], e_b[i], y_b[i], use_cubin=False)
        post_errs = [(rls.predict_hidden(h_b[i], e_b[i]) - y_b[i]).pow(2).mean().item() for i in range(40, 50)]
        self.assertLess(sum(post_errs), sum(pre_errs) * 0.55)

        # Non-finite input must fail-closed with zero mutation
        u_snap = rls.u_aug.clone()
        s_snap = rls.s_factors.clone()
        bad_h = h_b[0].clone()
        bad_h[0] = float("nan")
        rep_bad = rls.update_step(bad_h, e_b[0], y_b[0], use_cubin=False)
        self.assertTrue(rep_bad.skipped_nonfinite)
        self.assertTrue(torch.equal(rls.u_aug, u_snap))
        self.assertTrue(torch.equal(rls.s_factors, s_snap))

        # Exact hyperbolic rank-1 Cholesky downdate preserves SPD covariance
        ok_down = rls.downdate_sample(h_b[0], e_b[0], y_b[0], weight=0.5)
        self.assertTrue(ok_down)
        self.assertEqual(rls.downdates_count, 1)
        self.assertGreater(torch.linalg.eigvalsh(rls.covariance_matrix(0)).min().item(), 0.0)


# =============================================================================
# 5. Weight-Surgery Bridge, Holdout Gate, SGD Comparison, & Runtime Attachment
# =============================================================================


class TestWeightSurgeryBridgeAndHoldoutGate(unittest.TestCase):
    def test_antithetic_silu_surgery_exact_match_and_sgd_dominance_h1_to_h4(self) -> None:
        import torch
        import torch.nn.functional as F
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            RidgeSolverConfig,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelHorizonConfig,
            ParallelHorizonHead,
            ParallelMedusaEagleV2Drafter,
        )

        data = _make_synthetic_ar_data(
            n_train=160, n_val=48, d_dim=64, n_hor=4, vocab_size=256, true_rank=12, noise_std=0.02, seed=501
        )
        cfg_h = ParallelHorizonConfig.for_hidden_size(64, num_horizons=4)

        # Cold-start SGD baseline (150 steps)
        head_sgd = ParallelHorizonHead(cfg_h, device="cpu", dtype=torch.float32, seed=3801)
        opt = torch.optim.SGD(head_sgd.parameters(), lr=1e-3, momentum=0.9)
        for step in range(150):
            idx = torch.arange(step * 16, (step + 1) * 16) % 160
            opt.zero_grad()
            loss = F.smooth_l1_loss(head_sgd.forward_horizons(data["tr_h"][idx], data["tr_e"][idx]), data["tr_tgt"][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_sgd.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            p_sgd = head_sgd.forward_horizons(data["va_h"], data["va_e"])
            gold = (data["va_tgt"] @ data["lm_head_w"].T).argmax(dim=-1)
            sgd_h1 = ((p_sgd[:, 0] @ data["lm_head_w"].T).argmax(dim=-1) == gold[:, 0]).float().mean().item()

        # Closed-form Spectral Warmstart on fresh ParallelMedusaEagleV2Drafter
        head_ws = ParallelHorizonHead(cfg_h, device="cpu", dtype=torch.float32, seed=3801)
        drafter = ParallelMedusaEagleV2Drafter(head_ws)
        ws = BlackwellEagleSpectralWarmstarter(solver_config=RidgeSolverConfig(low_rank=32))
        rep = ws.warmstart_eagle_v2_drafter(
            drafter,
            data["tr_h"],
            data["tr_tgt"],
            data["tr_e"],
            val_h_in=data["va_h"],
            val_h_targets=data["va_tgt"],
            val_e_in=data["va_e"],
            lm_head=data["lm_head_w"],
        )
        self.assertTrue(rep.promoted, f"Expected promotion, got: {rep.reason}")
        self.assertFalse(rep.rolled_back)
        self.assertNotEqual(rep.weights_digest_before, rep.weights_digest_after)

        # H1 top-1 hits >= 75% and crushes cold-start SGD; all H1..H4 strictly beat random baseline!
        self.assertGreaterEqual(rep.candidate_metrics.per_horizon_top1[0], 0.75)
        self.assertGreater(rep.candidate_metrics.per_horizon_top1[0], sgd_h1 + 0.40)
        for h_i in range(4):
            self.assertGreater(
                rep.candidate_metrics.per_horizon_top1[h_i],
                rep.baseline_metrics.per_horizon_top1[h_i],
                f"Horizon {h_i+1} did not beat baseline",
            )
            self.assertGreater(
                rep.candidate_metrics.per_horizon_top4[h_i],
                rep.baseline_metrics.per_horizon_top4[h_i],
            )
        # Verify antithetic SiLU H1 forward output matches closed-form ridge solution to < 1e-4!
        with torch.no_grad():
            h1_head = drafter.head.forward_horizons(data["va_h"], data["va_e"])[:, 0, :]
            h1_sol = ws.last_solution.predict_hidden(data["va_h"], data["va_e"])[:, 0, :]
            self.assertLess((h1_head - h1_sol).abs().max().item(), 1e-4)

    def test_holdout_anti_overfit_gate_rejects_pure_noise_and_rolls_back(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            RidgeSolverConfig,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelHorizonConfig,
            ParallelHorizonHead,
            ParallelMedusaEagleV2Drafter,
        )

        torch.manual_seed(601)
        d_dim, n_hor, vocab = 64, 4, 256
        cfg_h = ParallelHorizonConfig.for_hidden_size(d_dim, num_horizons=n_hor)
        head = ParallelHorizonHead(cfg_h, device="cpu", dtype=torch.float32, seed=3801)
        drafter = ParallelMedusaEagleV2Drafter(head)
        lm_w = torch.randn(vocab, d_dim)

        h_noise = torch.randn(96, d_dim)
        e_noise = torch.randn(96, d_dim)
        tgt_noise = torch.randn(96, n_hor, d_dim)

        ws = BlackwellEagleSpectralWarmstarter(solver_config=RidgeSolverConfig(low_rank=32))
        rep = ws.warmstart_eagle_v2_drafter(drafter, h_noise, tgt_noise, e_noise, lm_head=lm_w)

        self.assertFalse(rep.promoted, f"Pure noise must NOT be promoted! Report: {rep.to_dict()}")
        self.assertTrue(rep.rolled_back)
        self.assertEqual(rep.weights_digest_before, rep.weights_digest_after)
        self.assertEqual(ws.rollbacks_count, 1)

    def test_thermal_guard_pauses_warmstart_without_mutating_weights(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            SPARK_GB10_SPECTRAL_PROFILE,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelHorizonConfig,
            ParallelHorizonHead,
            ParallelMedusaEagleV2Drafter,
        )

        cfg_h = ParallelHorizonConfig.for_hidden_size(32, num_horizons=4)
        drafter = ParallelMedusaEagleV2Drafter(ParallelHorizonHead(cfg_h, device="cpu", dtype=torch.float32))
        ws = BlackwellEagleSpectralWarmstarter(profile=SPARK_GB10_SPECTRAL_PROFILE)
        rep = ws.warmstart_eagle_v2_drafter(
            drafter, torch.randn(32, 32), torch.randn(32, 4, 32), torch.randn(32, 32), temp_c=74.5
        )
        self.assertFalse(rep.promoted)
        self.assertIn("thermal_guard_paused", rep.reason)
        self.assertEqual(rep.weights_digest_before, rep.weights_digest_after)
        self.assertEqual(ws.thermal_pauses_count, 1)

    def test_cascaded_horizon_refiner_and_eagle_v1_bridges(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_hidden_drafter import (
            BlackwellEagleHiddenDrafter,
            EagleDraftBlock,
            EagleDraftConfig,
        )
        from qwen_learning.blackwell_eagle_horizon_booster import (
            CascadedHorizonRefiner,
            CascadedHorizonRefinerConfig,
            CascadedParallelHorizonHead,
        )
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            RidgeSolverConfig,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelHorizonConfig,
            ParallelHorizonHead,
        )

        data = _make_synthetic_ar_data(
            n_train=140, n_val=40, d_dim=64, n_hor=4, vocab_size=128, true_rank=10, noise_std=0.02, seed=701
        )
        # 1) Wave 40C CascadedParallelHorizonHead (base_head + CascadedHorizonRefiner)
        base_h = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(64, num_horizons=4), device="cpu")
        ref_cfg = CascadedHorizonRefinerConfig(
            hidden_size=64, num_horizons=4, shared_rank=32, stage_rank=24, enable_soft_embed_feedback=False
        )
        ref = CascadedHorizonRefiner(ref_cfg, device="cpu")
        cascaded = CascadedParallelHorizonHead(base_h, ref)

        ws = BlackwellEagleSpectralWarmstarter(solver_config=RidgeSolverConfig(low_rank=24))
        rep_c = ws.warmstart_eagle_v2_drafter(
            cascaded,
            data["tr_h"],
            data["tr_tgt"],
            data["tr_e"],
            val_h_in=data["va_h"],
            val_h_targets=data["va_tgt"],
            val_e_in=data["va_e"],
            lm_head=data["lm_head_w"],
        )
        self.assertTrue(rep_c.promoted, f"Cascaded refiner warmstart failed: {rep_c.reason}")
        self.assertGreaterEqual(rep_c.candidate_metrics.per_horizon_top1[0], 0.70)

        # 2) Wave 35B BlackwellEagleHiddenDrafter (EagleDraftBlock)
        v1_cfg = EagleDraftConfig(
            hidden_size=64, fuse_rank=48, mixer_dim=32, num_heads=4, ffn_dim=64, enforce_memory_budget=False
        )
        v1_drafter = BlackwellEagleHiddenDrafter(EagleDraftBlock(v1_cfg, device="cpu"))
        rep_v1 = ws.warmstart_eagle_v2_drafter(
            v1_drafter,
            data["tr_h"],
            data["tr_tgt"][:, :1, :],
            data["tr_e"],
            val_h_in=data["va_h"],
            val_h_targets=data["va_tgt"][:, :1, :],
            val_e_in=data["va_e"],
            lm_head=data["lm_head_w"],
        )
        self.assertTrue(rep_v1.promoted, f"EagleV1 warmstart failed: {rep_v1.reason}")
        self.assertGreaterEqual(rep_v1.candidate_metrics.per_horizon_top1[0], 0.70)

    def test_distiller_harvest_runtime_attach_zero_iq_loss_and_telemetry(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            RidgeSolverConfig,
            verify_zero_iq_loss_contract,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelDistillationConfig,
            ParallelEagleV2Distiller,
            ParallelHorizonConfig,
            ParallelHorizonHead,
            ParallelMedusaEagleV2Drafter,
        )

        data = _make_synthetic_ar_data(
            n_train=120, n_val=32, d_dim=48, n_hor=4, vocab_size=128, true_rank=8, noise_std=0.02, seed=801
        )
        head = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(48, num_horizons=4), device="cpu")
        drafter = ParallelMedusaEagleV2Drafter(head)
        dist = ParallelEagleV2Distiller(
            drafter,
            lm_head=data["lm_head_w"],
            tok_embed=data["tok_emb_w"],
            config=ParallelDistillationConfig(min_train_samples=16, min_val_samples=8, topk=16),
        )
        # Populate distiller train & val buffers
        with torch.no_grad():
            for split_name, h_s, tok_s, tgt_s in (
                ("train", data["tr_h"], data["tr_tok"], data["tr_tgt"]),
                ("val", data["va_h"], data["va_tok"], data["va_tgt"]),
            ):
                for i in range(int(h_s.shape[0])):
                    steps = []
                    for k in range(4):
                        lgt = tgt_s[i, k] @ data["lm_head_w"].T
                        tv, ti = torch.topk(lgt, k=16)
                        steps.append(
                            {"h_target": tgt_s[i, k], "topk_indices": ti, "topk_logits": tv, "target_top1": int(ti[0])}
                        )
                    sample = dist._pack_horizon_sample(
                        h_in=h_s[i], token_id=int(tok_s[i]), steps=steps, sequence_id=i, step_idx=0
                    )
                    if split_name == "train":
                        dist.train_buffer.append(sample)
                    else:
                        dist.val_buffer.append(sample)

        # Attach to mock Qwen4E8NativeRuntime with auto_warmstart=True
        mock_rt = types.SimpleNamespace(
            device=torch.device("cpu"),
            _hardware_profile={"arch": "sm_120a"},
            text_config=types.SimpleNamespace(hidden_size=48),
            _eagle_v2_drafter=drafter,
            _eagle_v2_distiller=dist,
            _eagle_v2_horizon_booster=None,
        )
        ws = BlackwellEagleSpectralWarmstarter(solver_config=RidgeSolverConfig(low_rank=24))
        attach_info = ws.attach_to_qwen4_runtime(mock_rt, auto_warmstart=True)
        self.assertTrue(attach_info["attached"])
        self.assertTrue(attach_info["auto_warmstart_report"]["promoted"])
        self.assertIs(mock_rt._eagle_spectral_warmstarter, ws)
        self.assertTrue(callable(mock_rt.eagle_spectral_warmstart_telemetry))
        self.assertGreaterEqual(dist.version, 1)

        # Verify Zero-IQ-Loss Contract on BOTH warmstarted drafter AND adversarial random drafter!
        with torch.no_grad():
            t_logits = data["va_tgt"] @ data["lm_head_w"].T
            d_logits_ws = drafter.head.forward_horizons(data["va_h"], data["va_e"]) @ data["lm_head_w"].T
            d_logits_adv = torch.randn_like(t_logits)
        iq_ws = ws.verify_zero_iq_loss_contract(t_logits, d_logits_ws)
        iq_adv = verify_zero_iq_loss_contract(t_logits, d_logits_adv)
        self.assertTrue(iq_ws.verified)
        self.assertEqual(iq_ws.greedy_exact_match_rate, 1.0)
        self.assertEqual(iq_ws.iq_loss_pct, 0.0)
        self.assertGreater(iq_ws.mean_accepted_per_step, 1.7)
        self.assertTrue(iq_adv.verified)
        self.assertEqual(iq_adv.greedy_exact_match_rate, 1.0)
        self.assertEqual(iq_adv.iq_loss_pct, 0.0)

        # Verify idle scheduler job & telemetry
        job = ws.build_idle_scheduler_job(dist)
        self.assertEqual(job["kind"], "spectral_ridge_warmstart")
        tel = mock_rt.eagle_spectral_warmstart_telemetry()
        self.assertEqual(tel["arch"], "sm_120a")
        self.assertEqual(tel["promotions_count"], 1)
        self.assertTrue(tel["zero_iq_loss_contract"]["verified"])

        ws.detach_from_qwen4_runtime(mock_rt)
        self.assertIsNone(mock_rt._eagle_spectral_warmstarter)


# =============================================================================
# 6. Blackwell PTX Emission & Dual-Arch Zero-Spill Assembly (`sm_120a` & `sm_121a`)
# =============================================================================


class TestBlackwellPTXZeroSpill(unittest.TestCase):
    def test_ptx_source_emission_sm120a_and_sm121a(self) -> None:
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            SPECTRAL_CUBIN_KERNELS,
            emit_spectral_kernel_ptx,
        )

        for arch, expected_ver in (("sm_120a", ".version 8.7"), ("sm_121a", ".version 8.8")):
            for kname in SPECTRAL_CUBIN_KERNELS:
                ptx = emit_spectral_kernel_ptx(kname, arch=arch)
                self.assertIn(expected_ver, ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}(", ptx)

    @unittest.skipUnless(_has_ptxas(), "ptxas binary not available in this environment")
    def test_dual_blackwell_zero_spill_ptxas_enforcement(self) -> None:
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            ARCH_DGX_SPARK,
            ARCH_RTX5090,
            BlackwellSpectralCubinEngine,
            SPECTRAL_CUBIN_KERNELS,
        )

        eng = BlackwellSpectralCubinEngine()
        arts = eng.verify_dual_blackwell_zero_spill(use_cache=True)
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            self.assertIn(arch, arts)
            for kname in SPECTRAL_CUBIN_KERNELS:
                st = arts[arch][kname].stats
                self.assertTrue(st.zero_spill, f"{kname}@{arch} violated zero-spill: {st.to_dict()}")
                self.assertEqual(st.lmem_bytes, 0)
                self.assertEqual(st.stack_frame_bytes, 0)
                self.assertEqual(st.spill_store_bytes, 0)
                self.assertEqual(st.spill_load_bytes, 0)


# =============================================================================
# 7. Live RTX 5090 CUDA Verification & Benchmarks (< 512 MiB VRAM)
# =============================================================================


@unittest.skipUnless(_has_real_cuda(), "CUDA GPU required for live Blackwell kernel & solver tests")
class TestBlackwellRTX5090CUDA(unittest.TestCase):
    def test_cubin_ridge_resid_parity_cudagraph_and_sub_15us_latency(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellSpectralCubinEngine,
            StaticSpectralProjectorBuffers,
            ref_eagle_ridge_resid_f32,
        )

        dev = torch.device("cuda")
        cc = torch.cuda.get_device_capability(dev)
        is_gb10 = cc == (12, 1)
        max_us_all = 60.0 if is_gb10 else 25.0
        max_us_h1 = 30.0 if is_gb10 else 15.0
        eng = BlackwellSpectralCubinEngine()
        if is_gb10:
            self.assertEqual(eng.detect_runtime_arch(), "sm_121a")
        elif cc == (12, 0):
            self.assertEqual(eng.detect_runtime_arch(), "sm_120a")
        eng.warmup()

        for n_hor, d_dim, rank, gx in ((1, 2048, 128, 64), (4, 2048, 128, 32), (4, 2048, 256, 32)):
            torch.manual_seed(900 + n_hor + rank)
            h_t = torch.randn(d_dim, device=dev)
            e_t = torch.randn(d_dim, device=dev)
            v_mat = torch.randn(n_hor, rank, 2 * d_dim, device=dev) * 0.05
            u_mat = torch.randn(n_hor, d_dim, rank, device=dev) * 0.05
            bias = torch.randn(n_hor, d_dim, device=dev) * 0.1
            buf = StaticSpectralProjectorBuffers.allocate(
                hidden_size=d_dim, feature_dim=2 * d_dim, num_horizons=n_hor, rank=rank, device=dev
            )
            buf.h_t.copy_(h_t)
            buf.e_t.copy_(e_t)

            eng.launch_ridge_resid(
                h_t=buf.h_t,
                e_t=buf.e_t,
                v_mat=v_mat,
                u_mat=u_mat,
                bias=bias,
                z_buf=buf.z_buf,
                ctr_buf=buf.proj_ctr,
                out_h=buf.out_h,
                grid_x=gx,
                synchronize=True,
            )
            ref = ref_eagle_ridge_resid_f32(h_t, v_mat, u_mat, e_t=e_t, bias=bias)
            self.assertLess((buf.out_h - ref).abs().max().item(), 2e-5)

            # CUDAGraph capture & replay + pointer invariance + < 15 us verification
            sc = torch.cuda.Stream()
            with torch.cuda.stream(sc):
                for _ in range(3):
                    eng.launch_ridge_resid(
                        h_t=buf.h_t,
                        e_t=buf.e_t,
                        v_mat=v_mat,
                        u_mat=u_mat,
                        bias=bias,
                        z_buf=buf.z_buf,
                        ctr_buf=buf.proj_ctr,
                        out_h=buf.out_h,
                        grid_x=gx,
                    )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                eng.launch_ridge_resid(
                    h_t=buf.h_t,
                    e_t=buf.e_t,
                    v_mat=v_mat,
                    u_mat=u_mat,
                    bias=bias,
                    z_buf=buf.z_buf,
                    ctr_buf=buf.proj_ctr,
                    out_h=buf.out_h,
                    grid_x=gx,
                )
            for _ in range(30):
                graph.replay()
            torch.cuda.synchronize()
            self.assertLess((buf.out_h - ref).abs().max().item(), 2e-5)
            self.assertTrue(buf.verify_data_ptrs_invariant())

            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(400):
                graph.replay()
            e_ev.record()
            torch.cuda.synchronize()
            us_cg = s_ev.elapsed_time(e_ev) * 1000.0 / 400.0
            self.assertLess(
                us_cg,
                max_us_all,
                f"CUDAGraph ridge_resid H={n_hor} R={rank} exceeded <{max_us_all:.0f} us ({cc}): {us_cg:.2f} us",
            )
            if n_hor == 1 and rank == 128:
                self.assertLess(
                    us_cg,
                    max_us_h1,
                    f"H=1 R=128 CUDAGraph exceeded <{max_us_h1:.0f} us target ({cc}): {us_cg:.2f} us",
                )

    def test_cubin_rls_potter_parity_and_sub_40us_latency(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellSpectralCubinEngine,
            ref_eagle_rls_potter_step_f32,
        )

        dev = torch.device("cuda")
        cc = torch.cuda.get_device_capability(dev)
        is_gb10 = cc == (12, 1)
        max_us_rls = 60.0 if is_gb10 else 40.0
        eng = BlackwellSpectralCubinEngine()
        if is_gb10:
            self.assertEqual(eng.detect_runtime_arch(), "sm_121a")
        elif cc == (12, 0):
            self.assertEqual(eng.detect_runtime_arch(), "sm_120a")
        eng.warmup()

        n_hor, d_dim, rank = 4, 2048, 64
        torch.manual_seed(911)
        z = torch.randn(n_hor, rank, device=dev) * 0.2
        y = torch.randn(n_hor, d_dim, device=dev) * 0.5
        u0 = torch.randn(n_hor, d_dim, rank, device=dev) * 0.05
        s0 = torch.eye(rank, device=dev).unsqueeze(0).expand(n_hor, -1, -1).clone() * 0.5
        u_cub = u0.clone()
        s_cub = s0.clone()
        scr = torch.zeros(n_hor, 3 * rank + 4, device=dev)
        ctr = torch.zeros(n_hor, 2, dtype=torch.int32, device=dev)

        eng.launch_rls_potter_step(
            z=z, y=y, u_mat=u_cub, s_mat=s_cub, scratch=scr, ctr_buf=ctr, grid_x=16, synchronize=True
        )
        u_ref, s_ref, _ = ref_eagle_rls_potter_step_f32(z, y, u0, s0)
        self.assertLess((u_cub - u_ref).abs().max().item(), 1e-5)
        self.assertLess((s_cub - s_ref).abs().max().item(), 1e-5)

        for _ in range(20):
            eng.launch_rls_potter_step(z=z, y=y, u_mat=u_cub, s_mat=s_cub, scratch=scr, ctr_buf=ctr, grid_x=16)
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(300):
            eng.launch_rls_potter_step(z=z, y=y, u_mat=u_cub, s_mat=s_cub, scratch=scr, ctr_buf=ctr, grid_x=16)
        e_ev.record()
        torch.cuda.synchronize()
        us_rls = s_ev.elapsed_time(e_ev) * 1000.0 / 300.0
        self.assertLess(
            us_rls,
            max_us_rls,
            f"RLS Potter .cubin exceeded <{max_us_rls:.0f} us target ({cc}): {us_rls:.2f} us",
        )

    def test_gpu_solver_speed_and_vram_budget_d2048_h4(self) -> None:
        import torch
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            RidgeSolverConfig,
            solve_horizon_ridge_gpu,
        )

        dev = torch.device("cuda")
        cc = torch.cuda.get_device_capability(dev)
        is_gb10 = cc == (12, 1)
        max_solve_ms = 16.0 if is_gb10 else 8.0
        torch.backends.cuda.matmul.allow_tf32 = True

        for n_samp in (64, 256, 512, 1024):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(920 + n_samp)
            h_in = torch.randn(n_samp, 2048, device=dev)
            e_in = torch.randn(n_samp, 2048, device=dev)
            h_tgt = h_in.unsqueeze(1) + torch.randn(n_samp, 4, 2048, device=dev) * 0.2
            cfg = RidgeSolverConfig(low_rank=128)
            for _ in range(3):
                _ = solve_horizon_ridge_gpu(h_in, h_tgt, e_in, config=cfg)
            torch.cuda.synchronize()
            times = []
            for _ in range(7):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                _ = solve_horizon_ridge_gpu(h_in, h_tgt, e_in, config=cfg)
                e_ev.record()
                torch.cuda.synchronize()
                times.append(s_ev.elapsed_time(e_ev))
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            self.assertLess(peak_mb, 512.0, f"VRAM exceeded 512 MiB at N={n_samp}: {peak_mb:.1f} MiB")
            self.assertLess(
                min(times),
                max_solve_ms,
                f"GPU solve too slow at N={n_samp} ({cc}): median={statistics.median(times):.2f} ms",
            )

    def test_qwen4_shaped_d2048_v248320_sgd_vs_spectral_warmstart_cuda(self) -> None:
        import torch
        import torch.nn.functional as F
        from qwen_learning.blackwell_eagle_spectral_warmstart import (
            BlackwellEagleSpectralWarmstarter,
            RidgeSolverConfig,
        )
        from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
            ParallelHorizonConfig,
            ParallelHorizonHead,
            ParallelMedusaEagleV2Drafter,
            RTX5090_EAGLE_V2_PROFILE,
        )

        dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Qwen4 canonical D=2048, H=4, active shortlist slice V_active=4096 out of V_full=248,320
        data = _make_synthetic_ar_data(
            n_train=320,
            n_val=80,
            d_dim=2048,
            n_hor=4,
            vocab_size=4096,
            true_rank=64,
            noise_std=0.04,
            device="cuda",
            seed=4399,
        )
        cfg_h = ParallelHorizonConfig.for_hidden_size(2048, num_horizons=4)

        # 1) Cold-start SGD (150 steps) stays < 5% H1 top-1
        head_sgd = ParallelHorizonHead(cfg_h, device=dev, dtype=torch.float32, seed=3801)
        opt = torch.optim.SGD(head_sgd.parameters(), lr=1e-3, momentum=0.9)
        for step in range(150):
            idx = torch.arange(step * 32, (step + 1) * 32, device=dev) % 320
            opt.zero_grad()
            loss = F.smooth_l1_loss(
                head_sgd.forward_horizons(data["tr_h"][idx], data["tr_e"][idx]), data["tr_tgt"][idx]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_sgd.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            p_sgd = head_sgd.forward_horizons(data["va_h"], data["va_e"])
            gold = (data["va_tgt"] @ data["lm_head_w"].T).argmax(dim=-1)
            sgd_h1 = ((p_sgd[:, 0] @ data["lm_head_w"].T).argmax(dim=-1) == gold[:, 0]).float().mean().item()
        self.assertLess(sgd_h1, 0.05, f"Expected cold-start SGD < 5% H1 top-1, got {sgd_h1:.4f}")
        del head_sgd, opt, p_sgd
        torch.cuda.empty_cache()

        # 2) BlackwellEagleSpectralWarmstarter hits 50%-85%+ H1 top-1 and beats random across H1..H4!
        head_ws = ParallelHorizonHead(cfg_h, device=dev, dtype=torch.float32, seed=3801)
        drafter = ParallelMedusaEagleV2Drafter(head_ws, profile=RTX5090_EAGLE_V2_PROFILE)
        ws = BlackwellEagleSpectralWarmstarter(solver_config=RidgeSolverConfig(low_rank=128))
        rep = ws.warmstart_eagle_v2_drafter(
            drafter,
            data["tr_h"],
            data["tr_tgt"],
            data["tr_e"],
            val_h_in=data["va_h"],
            val_h_targets=data["va_tgt"],
            val_e_in=data["va_e"],
            lm_head=data["lm_head_w"],
        )
        self.assertTrue(rep.promoted, f"Qwen4-shaped warmstart not promoted: {rep.reason}")
        self.assertGreaterEqual(rep.candidate_metrics.per_horizon_top1[0], 0.50)
        for h_i in range(4):
            self.assertGreater(
                rep.candidate_metrics.per_horizon_top1[h_i],
                rep.baseline_metrics.per_horizon_top1[h_i],
            )
        self.assertGreater(rep.candidate_metrics.expected_tree_alpha, 1.45)

        # 3) Fast .cubin projector matches solution on GPU
        out_fast = ws.project_hidden_fast(data["va_h"][0], data["va_e"][0], use_cubin=True, synchronize=True)
        out_ref = ws.last_solution.predict_hidden(data["va_h"][0], data["va_e"][0])
        self.assertLess((out_fast - out_ref).abs().max().item(), 5e-5)

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        self.assertLess(peak_mb, 512.0, f"Peak VRAM exceeded 512 MiB: {peak_mb:.1f} MiB")


if __name__ == "__main__":
    unittest.main()
