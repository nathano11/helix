"""Wave 31D tests: Koopman-Operator Spectral Context Compression (`10B -> 1 Trillion` Horizon).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Hygiene: zero top-level heavy ML imports (`torch`, `numpy`, `scipy`, `triton`,
     `transformers`) verified by AST AND fresh subprocess, strict LF (`\\n`, zero `\\r`)
     line endings, and zero unregistered environment tokens.
  2. Exact Conway-Sloane `E8` lattice axioms (`quantize_d8`, `quantize_e8`, `is_valid_e8_point`),
     exact orthonormal `FWHT` Parseval + involution identities, and multi-stage residual
     `E8-256` SNR scaling & compact byte footprint.
  3. `EDMDKoopmanLifter` nonlinear lifting advantage (Chebyshev + Orthogonal Fourier + RBF
     strictly outperforming pure linear DMD on Brunton quadratic + nonlinear oscillatory dynamics).
  4. Exact spectral stability (`rho(K) <= 1.0`), Real-Schur unit-circle Jordan decoupling
     (taming explosive `[[1, 1], [0, 1]]` blocks), defective damped fallback to `O(log k)`
     Schur repeated squaring, and ZERO NaN/Inf explosion up to `k = 10^12`.
  5. Exact `spectral_jump(z_0, k)` parity vs genuine sequential `O(k)` application across
     `k = 1,000,000` steps (`rel_err < 1e-5`) AND real measured CPU speedup (`> 100x`!).
  6. Multi-regime long-context stream compression (`> 95%` compression vs raw state storage,
     exact regime segmentation, `100.0%` needle recall on clean & noisy queries, BOTH
     replacement and additive needles, plus persistent jump handling).
  7. Simulated 1-Trillion-token (`10^12`) virtual-coordinate needle recall (`100.0%`),
     `O(1)` coordinate reconstruction fidelity, and verified `<= 3.5 GiB` analytical RAM
     budget (plus honest fail-closed negative control on incompressible i.i.d. white noise).
  8. Lazy PyTorch bridge (`torch_spectral_jump`) parity and full end-to-end benchmark gate.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pytest

from qwen_learning.koopman_spectral_context_engine import (
    DEFAULT_RAM_BUDGET_GIB,
    TEN_BILLION_CONTEXT_TOKENS,
    TRILLION_CONTEXT_TOKENS,
    VERSION,
    E8InnovationCodec,
    EDMDKoopmanLifter,
    KoopmanLifterConfig,
    KoopmanTrillionContextEngine,
    ObservableConfig,
    SimHashSemanticIndex,
    TrillionContextBudgetEstimator,
    TrillionContextConfig,
    build_e8_shell_256_codebook,
    fwht_normalized,
    generate_regime_dynamics,
    is_valid_e8_point,
    quantize_d8,
    quantize_e8,
    run_wave31d_verification_benchmark,
    simulate_regime_trajectory,
    torch_spectral_jump,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "qwen_learning/koopman_spectral_context_engine.py"
TEST_REL = "tests/test_koopman_spectral_context_engine.py"


# =============================================================================
# 1. Hygiene: Zero Eager Heavy Imports, Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_imports_and_fresh_subprocess_hygiene() -> None:
    """AST + fresh subprocess must prove ZERO eager torch/numpy/scipy/triton/transformers loads."""
    src = (REPO_ROOT / MODULE_REL).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "scipy", "triton", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden eager top-level imports: {top_imports & forbidden}"

    probe_code = (
        "import importlib.util, pathlib, sys; "
        "spec = importlib.util.spec_from_file_location('w31d_iso', pathlib.Path("
        + repr(str(REPO_ROOT / MODULE_REL))
        + ")); "
        "mod = importlib.util.module_from_spec(spec); sys.modules['w31d_iso'] = mod; spec.loader.exec_module(mod); "
        "loaded = [m for m in ('torch', 'numpy', 'scipy', 'triton', 'transformers') if m in sys.modules]; "
        "assert loaded == [], f'Module eagerly loaded heavy libs: {loaded}'; "
        "rep = mod.TrillionContextBudgetEstimator.estimate(); "
        "assert rep.fits_ram_budget and rep.total_ram_gib <= 3.5; "
        "loaded_after_budget = [m for m in ('torch', 'numpy', 'scipy', 'triton', 'transformers') if m in sys.modules]; "
        "assert loaded_after_budget == [], f'Pure budget check loaded heavy libs: {loaded_after_budget}'; "
        "import qwen_learning.koopman_spectral_context_engine as pkg_mod; "
        "assert 'torch' not in sys.modules, 'Package import eagerly loaded torch'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stdout.strip() == "OK"


def test_strict_lf_line_endings_and_zero_unregistered_env_tokens() -> None:
    """Both module and test file must use strict LF (\\n, zero \\r) and zero unregistered tokens."""
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")
    for rel in (MODULE_REL, TEST_REL):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}; must be strict LF"
        text = raw.decode("utf-8")
        tokens = token_re.findall(text)
        assert tokens == [], f"Unexpected env tokens in {rel}: {tokens}"


# =============================================================================
# 2. Exact Conway-Sloane E8 Lattice, Orthonormal FWHT & Residual E8-256 Codec
# =============================================================================


def test_e8_lattice_quantizer_axioms_and_exact_optimality() -> None:
    """`quantize_e8` must produce exact E8 points closer than both D8 and D8+1/2 cosets."""
    rng = np.random.default_rng(101)
    X = rng.standard_normal((512, 8)) * 2.5

    q_d8 = quantize_d8(X)
    q_e8 = quantize_e8(X)

    # Exact D8 parity: integer coordinates with even sum
    assert np.allclose(q_d8, np.rint(q_d8), atol=1e-12)
    assert np.all((np.sum(np.rint(q_d8), axis=-1).astype(np.int64) & 1) == 0)

    # Exact E8 membership
    assert is_valid_e8_point(q_e8)
    assert not is_valid_e8_point(np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert not is_valid_e8_point(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))  # odd sum

    # E8 distance must be <= both cosets everywhere, and strictly better than D8 on average
    err_e8 = np.sum((X - q_e8) ** 2, axis=-1)
    err_d8 = np.sum((X - q_d8) ** 2, axis=-1)
    err_half = np.sum((X - (quantize_d8(X - 0.5) + 0.5)) ** 2, axis=-1)
    assert np.all(err_e8 <= np.minimum(err_d8, err_half) + 1e-12)
    assert float(np.mean(err_e8)) < float(np.mean(err_d8))

    # Every canonical E8-256 codebook vector is an exact E8 lattice point
    cb_canon = build_e8_shell_256_codebook(use_phi_shells=False)
    assert cb_canon.shape == (256, 8)
    assert is_valid_e8_point(cb_canon)


def test_fwht_orthonormality_and_e8_innovation_codec_snr_scaling() -> None:
    """FWHT is exactly orthonormal/involutive; E8-256 SNR increases monotonically with stages."""
    rng = np.random.default_rng(202)
    X = rng.standard_normal((32, 64))
    H_X = fwht_normalized(X)
    H_H_X = fwht_normalized(H_X)
    assert np.allclose(np.linalg.norm(H_X, axis=-1), np.linalg.norm(X, axis=-1), atol=1e-11)
    assert np.allclose(H_H_X, X, atol=1e-11)

    vec = rng.standard_normal(256)
    snrs: list[float] = []
    cosines: list[float] = []
    for stages in (1, 2, 3, 4):
        codec = E8InnovationCodec(256, stages=stages, seed=202)
        qvec = codec.encode(vec)
        assert qvec.nbytes == stages * (256 // 8 + 2)
        rec = codec.decode(qvec)
        err = vec - rec
        snr_db = 10.0 * math.log10(float(np.dot(vec, vec)) / max(float(np.dot(err, err)), 1e-15))
        cos = float(np.dot(vec, rec) / (np.linalg.norm(vec) * np.linalg.norm(rec)))
        snrs.append(snr_db)
        cosines.append(cos)

    # Strictly monotonic SNR gains matching the proven Gosset E8-256 rate-distortion curve (~4.9 dB/stage)
    assert snrs[0] > 4.5
    assert snrs[1] > 9.4
    assert snrs[2] > 14.0
    assert snrs[3] > 18.0
    assert snrs == sorted(snrs)
    assert cosines[1] > 0.94
    assert cosines[2] > 0.978
    assert cosines[3] > 0.992


# =============================================================================
# 3. EDMD Koopman Lifter: Nonlinear Lifting, Schur Stability & 10^12 Safety
# =============================================================================


def test_edmd_nonlinear_observables_beat_linear_dmd_on_brunton_quadratic_system() -> None:
    """Lifting with orthogonal Chebyshev + Fourier + RBF observables beats pure linear DMD."""
    # Classic Brunton-Brunton-Proctor-Kutz (2016) discrete nonlinear Koopman benchmark:
    # x_{t+1} = mu * x_t,  y_{t+1} = lam * (y_t - x_t^2) + mu^2 * x_t^2
    # Exact finite Koopman closure exists in [x, y, x^2], NOT in [x, y]!
    mu = 0.94
    lam = 0.80
    rng = np.random.default_rng(303)

    def rollout_brunton(n_traj: int, length: int, r: np.random.Generator) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for _ in range(n_traj):
            x = float(r.uniform(-1.5, 1.5))
            y = float(r.uniform(-1.5, 1.5))
            tr = np.empty((length, 2), dtype=np.float64)
            for t in range(length):
                tr[t] = (x, y)
                x_next = mu * x
                y_next = lam * (y - x * x) + (mu * mu) * (x * x)
                x, y = x_next, y_next
            out.append(tr)
        return out

    train = rollout_brunton(24, 60, rng)
    test_trajs = rollout_brunton(10, 40, np.random.default_rng(404))

    lin_lifter = EDMDKoopmanLifter(
        KoopmanLifterConfig(
            observable=ObservableConfig(
                state_dim=2,
                include_constant=True,
                include_linear=True,
                poly_degree=0,
                poly_proj_dim=0,
                fourier_dim=0,
                rbf_dim=0,
                seed=303,
            ),
            ridge_alpha=1e-8,
        )
    )
    edmd_lifter = EDMDKoopmanLifter(
        KoopmanLifterConfig(
            observable=ObservableConfig(
                state_dim=2,
                include_constant=True,
                include_linear=True,
                poly_degree=3,
                poly_proj_dim=2,
                fourier_dim=12,
                rbf_dim=8,
                seed=303,
            ),
            ridge_alpha=1e-7,
        )
    )
    lin_lifter.fit(train)
    edmd_lifter.fit(train)

    # Evaluate multi-step held-out OOS prediction error at horizon k = 10
    lin_errs: list[float] = []
    edmd_errs: list[float] = []
    for tr in test_trajs:
        h0, h10 = tr[0], tr[10]
        lin_pred = lin_lifter.predict_state_after(h0, 10)
        edmd_pred = edmd_lifter.predict_state_after(h0, 10)
        lin_errs.append(float(np.linalg.norm(lin_pred - h10)))
        edmd_errs.append(float(np.linalg.norm(edmd_pred - h10)))

    mean_lin = float(np.mean(lin_errs))
    mean_edmd = float(np.mean(edmd_errs))
    assert mean_edmd < mean_lin * 0.25, (
        f"Nonlinear EDMD ({mean_edmd:.5f}) failed to crush pure linear DMD ({mean_lin:.5f})"
    )
    assert edmd_lifter.spectral_radius <= 1.0 + 1e-12


def test_schur_stabilization_tames_unstable_and_jordan_unit_circle_operators() -> None:
    """Explosive eigenvalues (rho > 1.8) and unit-circle Jordan blocks must stay bounded at k=10^12."""
    # Case A: Unstable matrix with spectral radius 1.85
    rng = np.random.default_rng(505)
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    D = np.diag(np.linspace(0.5, 1.85, 16))
    K_explosive = Q @ D @ Q.T
    lifter_exp = EDMDKoopmanLifter.from_operator(K_explosive, max_spectral_radius=1.0)
    assert lifter_exp.diagnostics.raw_spectral_radius > 1.8
    assert lifter_exp.spectral_radius <= 1.0 + 1e-12
    z0 = rng.standard_normal(16)
    stab_exp = lifter_exp.verify_long_horizon_stability(z0)
    assert stab_exp["all_finite"] is True
    assert stab_exp["max_norm_ratio"] < 5.0

    # Case B: Explosive defective unit-circle Jordan block [[1, 1], [0, 1]] (unclamped ||K^k|| ~ k = 10^12!)
    K_jordan_unit = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.95]], dtype=np.float64)
    lifter_ju = EDMDKoopmanLifter.from_operator(K_jordan_unit, max_spectral_radius=1.0)
    assert lifter_ju.spectral_radius <= 1.0 + 1e-12
    z_ju = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    zk_1t = lifter_ju.spectral_jump(z_ju, TRILLION_CONTEXT_TOKENS)
    assert bool(np.all(np.isfinite(zk_1t)))
    assert float(np.linalg.norm(zk_1t)) < 5.0

    # Case C: Damped defective Jordan block [[0.98, 1.0], [0.0, 0.98]] -> auto O(log k) Schur fallback!
    K_jordan_damped = np.array([[0.98, 1.0], [0.0, 0.98]], dtype=np.float64)
    lifter_jd = EDMDKoopmanLifter.from_operator(K_jordan_damped, max_spectral_radius=1.0)
    assert lifter_jd.diagnostics.uses_eigen_fastpath is False
    z_jd = np.array([0.5, 1.2], dtype=np.float64)
    z_seq_500 = lifter_jd.sequential_rollout(z_jd, 500)
    z_jmp_500 = lifter_jd.spectral_jump(z_jd, 500)
    rel_jd = float(np.linalg.norm(z_seq_500 - z_jmp_500)) / max(float(np.linalg.norm(z_seq_500)), 1e-12)
    assert rel_jd < 1e-11
    z_jd_1t = lifter_jd.spectral_jump(z_jd, TRILLION_CONTEXT_TOKENS)
    assert bool(np.all(np.isfinite(z_jd_1t)))
    assert float(np.linalg.norm(z_jd_1t)) < 1e-12


# =============================================================================
# 4. Exact 10^6 Spectral-Jump Parity, Real CPU Speedup & 10^12 Zero-Explosion
# =============================================================================


def test_spectral_jump_1m_parity_speedup_and_1t_stability() -> None:
    """Prove rel_err < 1e-5 vs sequential K^k across k=10^6, real speedup, and zero NaN at 10^12."""
    state_dim = 24
    regimes = generate_regime_dynamics(state_dim, num_regimes=1, seed=606)
    trajs = [simulate_regime_trajectory(regimes[0], 220, seed=606 + i) for i in range(3)]
    lifter = EDMDKoopmanLifter(
        KoopmanLifterConfig(
            observable=ObservableConfig(
                state_dim=state_dim,
                include_constant=True,
                include_linear=True,
                poly_degree=2,
                poly_proj_dim=6,
                fourier_dim=8,
                rbf_dim=4,
                seed=606,
            ),
            max_spectral_radius=1.0,
        )
    )
    diag = lifter.fit(trajs)
    assert diag.clamped_spectral_radius <= 1.0 + 1e-12
    assert diag.uses_eigen_fastpath is True

    z0 = lifter.lift(trajs[0][0])
    k = 1_000_000

    # Genuine sequential O(k) application of K for 1,000,000 steps
    t0 = time.perf_counter()
    z_seq = lifter.sequential_rollout(z0, k)
    seq_sec = time.perf_counter() - t0

    # Steady-state O(1) eigen-spectral jump timing (warm-up + 50 genuine uncached calls)
    z_eigen = lifter.spectral_jump(z0, k, method="eigen")
    t1 = time.perf_counter()
    for _ in range(50):
        z_eigen = lifter.spectral_jump(z0, k, method="eigen")
    eigen_sec = (time.perf_counter() - t1) / 50.0

    # Also verify O(log k) Real-Schur binary repeated squaring parity!
    z_schur = lifter.spectral_jump(z0, k, method="schur_squaring")

    denom = max(float(np.linalg.norm(z_seq)), 1e-12)
    rel_eigen = float(np.linalg.norm(z_seq - z_eigen)) / denom
    rel_schur = float(np.linalg.norm(z_seq - z_schur)) / denom
    speedup = seq_sec / max(eigen_sec, 1e-9)

    assert rel_eigen < 1e-5, f"Eigen spectral_jump parity failed: rel_err={rel_eigen:.3e}"
    assert rel_schur < 1e-5, f"Schur squaring parity failed: rel_err={rel_schur:.3e}"
    assert speedup > 500.0, f"Expected massive O(1) CPU speedup over 1M steps, got {speedup:.1f}x"

    # Zero NaN/Inf explosion all the way to k = 10^12 (1 Trillion steps!)
    stab = lifter.verify_long_horizon_stability(
        z0, horizons=(1, 1_000, 1_000_000, 1_000_000_000, TRILLION_CONTEXT_TOKENS)
    )
    assert stab["spectral_radius"] <= 1.0 + 1e-12
    assert stab["all_finite"] is True
    assert stab["max_norm_ratio"] < 2.0

    # Also verify Schur squaring stays finite and matches eigen at k = 10^12
    z_1t_eigen = lifter.spectral_jump(z0, TRILLION_CONTEXT_TOKENS, method="eigen")
    z_1t_schur = lifter.spectral_jump(z0, TRILLION_CONTEXT_TOKENS, method="schur_squaring")
    assert bool(np.all(np.isfinite(z_1t_eigen)))
    assert bool(np.all(np.isfinite(z_1t_schur)))
    rel_1t = float(np.linalg.norm(z_1t_eigen - z_1t_schur)) / max(float(np.linalg.norm(z_1t_schur)), 1e-12)
    assert rel_1t < 1e-6


# =============================================================================
# 5. Multi-Regime Long-Context Compression (> 95%) & 100.0% Needle Recall
# =============================================================================


def test_multiregime_stream_compression_and_100pct_needle_recall() -> None:
    """Prove > 95% compression ratio and 100.0% needle recall on multi-regime stream (clean & noisy)."""
    state_dim = 32
    seed = 707
    rng = np.random.default_rng(seed)

    regimes = generate_regime_dynamics(state_dim, num_regimes=3, seed=seed)
    obs_cfg = ObservableConfig(
        state_dim=state_dim,
        include_constant=True,
        include_linear=True,
        poly_degree=2,
        poly_proj_dim=6,
        fourier_dim=8,
        rbf_dim=4,
        seed=seed,
    )
    train_trajs = {
        r["regime_id"]: [simulate_regime_trajectory(r, 240, seed=seed + 100 * r["regime_id"] + j) for j in range(3)]
        for r in regimes
    }
    val_trajs = {
        r["regime_id"]: simulate_regime_trajectory(r, 300, seed=seed + 900 + r["regime_id"])
        for r in regimes
    }

    engine = KoopmanTrillionContextEngine(
        TrillionContextConfig(
            state_dim=state_dim,
            surprise_threshold=1.0,
            surprise_metric="lifted",
            e8_stages=3,
            anchor_storage="fp16",
            seed=seed,
        )
    )
    engine.fit_regimes(train_trajs, observable_config=obs_cfg)
    engine.calibrate_surprise_threshold(val_trajs, quantile=0.995, safety_factor=2.5, rollout_horizon=250)

    # 8,000-token multi-regime stream with 4 regime blocks [0, 1, 2, 0] and 20 planted needles
    # Mix of replacement needles (12) AND additive anomaly needles (8)
    blocks = [
        simulate_regime_trajectory(regimes[rid], 2000, seed=seed + 3000 + b_idx)
        for b_idx, rid in enumerate((0, 1, 2, 0))
    ]
    stream = np.vstack(blocks)
    clean_bg = stream.copy()

    needle_positions = [
        200, 600, 1000, 1400, 1800,
        2250, 2650, 3050, 3450, 3850,
        4200, 4600, 5000, 5400, 5800,
        6250, 6650, 7050, 7450, 7850,
    ]
    planted: list[tuple[int, np.ndarray, bool]] = []
    tags: dict[int, str] = {}
    for idx, npos in enumerate(needle_positions):
        nv = rng.standard_normal(state_dim)
        nv = nv / float(np.linalg.norm(nv)) * 5.0
        is_additive = (idx % 3 == 0)
        stream[npos] = (stream[npos] + nv) if is_additive else nv
        planted.append((npos, nv, is_additive))
        tags[npos] = f"needle_{idx}"

    stats = engine.ingest_stream(stream, tags=tags)

    # 1. Exact segmentation & > 95% compression vs raw FP16 state storage!
    assert stats.total_tokens == 8000
    assert stats.num_spans <= 8
    assert stats.num_impulses == len(planted)
    assert stats.context_space_savings_pct_vs_fp16 > 95.0, (
        f"Expected > 95% compression, got {stats.context_space_savings_pct_vs_fp16:.2f}%"
    )
    assert stats.context_compression_ratio_vs_fp16 > 20.0

    # 2. 100.0% positional AND semantic needle recall (both exact queries AND noisy queries!)
    exact_hits = 0
    noisy_hits = 0
    recon_cosines: list[float] = []
    for npos, nv, is_additive in planted:
        imp = engine.query_position(npos)
        assert imp is not None and imp.position == npos

        rec = engine.reconstruct_state(npos)
        true_h = stream[npos]
        cos_rec = float(np.dot(rec, true_h) / (np.linalg.norm(rec) * np.linalg.norm(true_h)))
        recon_cosines.append(cos_rec)

        hits_exact = engine.query_semantic(nv, top_k=1, mode="dual")
        if hits_exact and hits_exact[0].position == npos:
            exact_hits += 1

        # Add 15% Gaussian noise to query vector to verify robust LSH semantic recall
        noisy_q = nv + 0.15 * rng.standard_normal(state_dim) * float(np.linalg.norm(nv)) / math.sqrt(state_dim)
        hits_noisy = engine.query_semantic(noisy_q, top_k=1, mode="dual")
        if hits_noisy and hits_noisy[0].position == npos:
            noisy_hits += 1

    assert exact_hits == len(planted), f"Expected 100% exact recall, got {exact_hits}/{len(planted)}"
    assert noisy_hits == len(planted), f"Expected 100% noisy recall, got {noisy_hits}/{len(planted)}"
    assert min(recon_cosines) > 0.97
    assert float(np.mean(recon_cosines)) > 0.98

    # 3. Routine background tokens reconstruct accurately from O(1) spectral jump with ZERO stored state!
    bg_cosines: list[float] = []
    for pos in (100, 1200, 2400, 3600, 4800, 6800, 7500):
        assert engine.query_position(pos) is None
        h_rec = engine.reconstruct_state(pos)
        h_true = clean_bg[pos]
        cos_bg = float(np.dot(h_rec, h_true) / (np.linalg.norm(h_rec) * np.linalg.norm(h_true)))
        bg_cosines.append(cos_bg)
    assert min(bg_cosines) > 0.995


# =============================================================================
# 6. Simulated 1-Trillion-Token Virtual Horizon, 100% Recall & <= 3.5 GiB Budget
# =============================================================================


def test_simulated_1_trillion_virtual_coordinates_and_ram_budget() -> None:
    """Prove 100.0% needle recall at 10^12 virtual coordinates and <= 3.5 GiB analytical RAM."""
    state_dim = 32
    seed = 808
    rng = np.random.default_rng(seed)
    regimes = generate_regime_dynamics(state_dim, num_regimes=3, seed=seed)
    obs_cfg = ObservableConfig(
        state_dim=state_dim,
        include_constant=True,
        include_linear=True,
        poly_degree=2,
        poly_proj_dim=6,
        fourier_dim=8,
        rbf_dim=4,
        seed=seed,
    )
    train_trajs = {
        r["regime_id"]: [simulate_regime_trajectory(r, 220, seed=seed + 100 * r["regime_id"] + j) for j in range(3)]
        for r in regimes
    }
    val_trajs = {
        r["regime_id"]: simulate_regime_trajectory(r, 260, seed=seed + 900 + r["regime_id"])
        for r in regimes
    }

    engine = KoopmanTrillionContextEngine(
        TrillionContextConfig(
            state_dim=state_dim,
            surprise_threshold=1.0,
            surprise_metric="lifted",
            e8_stages=3,
            anchor_storage="fp16",
            seed=seed,
        )
    )
    engine.fit_regimes(train_trajs, observable_config=obs_cfg)
    engine.calibrate_surprise_threshold(val_trajs, quantile=0.995, safety_factor=2.5, rollout_horizon=240)

    # Plant 10 needles spanning 10M -> 10B -> 250B -> 500B -> 999.999B -> 1,000,000,000,000!
    jump_schedule = [
        (10_000_000, 0),
        (9_990_000_000, 1),          # ~10 Billion
        (40_000_000_000, 2),         # ~50 Billion
        (100_000_000_000, 0),        # ~150 Billion
        (100_000_000_000, 1),        # ~250 Billion
        (150_000_000_000, 2),        # ~400 Billion
        (150_000_000_000, 0),        # ~550 Billion
        (150_000_000_000, 1),        # ~700 Billion
        (150_000_000_000, 2),        # ~850 Billion
        (149_999_990_000, 0),        # ~999.99999 Billion
    ]
    planted_1t: list[tuple[int, np.ndarray]] = []
    for idx, (jump_len, rid) in enumerate(jump_schedule):
        nv = rng.standard_normal(state_dim)
        nv = nv / float(np.linalg.norm(nv)) * 6.0
        imp = engine.plant_virtual_needle(jump_len, nv, regime_id=rid, tag=f"trillion_needle_{idx}")
        planted_1t.append((imp.position, nv))

    rem = max(1, TRILLION_CONTEXT_TOKENS - engine.current_position)
    engine.fast_forward_regime(rem, regime_id=1)

    assert engine.current_position >= TRILLION_CONTEXT_TOKENS
    assert planted_1t[-1][0] > 999_000_000_000

    # Verify 100.0% semantic recall AND O(1) state reconstruction across all 10^12 coordinates
    v_cosines: list[float] = []
    for pos, nv in planted_1t:
        hits = engine.query_semantic(nv, top_k=1, mode="state")
        assert len(hits) == 1 and hits[0].position == pos
        assert hits[0].cosine_score > 0.96
        rec = engine.reconstruct_state(pos)
        cos = float(np.dot(rec, nv) / (np.linalg.norm(rec) * np.linalg.norm(nv)))
        assert cos > 0.96
        v_cosines.append(cos)
    assert float(np.mean(v_cosines)) > 0.98

    # Reconstruct arbitrary deep virtual background coordinate at t = 777,777,777,777!
    bg_777b = engine.reconstruct_state(777_777_777_777)
    assert bool(np.all(np.isfinite(bg_777b)))
    assert float(np.linalg.norm(bg_777b)) < 100.0

    # Even ALL-IN total bytes (including operators + index tables!) achieves > 99.99999% compression!
    stats_1t = engine.compression_stats()
    assert stats_1t.space_savings_pct_vs_fp16 > 99.9999

    # Analytical RAM Budget Verification: 10B baseline -> 1 Trillion tokens inside <= 3.5 GiB RAM!
    budget_10b = TrillionContextBudgetEstimator.estimate(horizon_tokens=TEN_BILLION_CONTEXT_TOKENS)
    budget_1t = TrillionContextBudgetEstimator.estimate(horizon_tokens=TRILLION_CONTEXT_TOKENS)
    assert budget_10b.fits_ram_budget is True
    assert budget_10b.total_ram_gib < 0.25
    assert budget_1t.fits_ram_budget is True
    assert budget_1t.total_ram_gib <= DEFAULT_RAM_BUDGET_GIB
    assert budget_1t.space_savings_pct_vs_raw_state > 99.999
    assert budget_1t.compression_ratio_vs_qwen4_kv > 1_000_000.0


# =============================================================================
# 7. Fail-Closed Negative Control (Incompressible White Noise) & Lazy Torch Bridge
# =============================================================================


def test_fail_closed_white_noise_negative_control() -> None:
    """Incompressible i.i.d. white noise must trigger high impulse rate and fail 3.5 GiB budget."""
    state_dim = 16
    seed = 909
    rng = np.random.default_rng(seed)
    regimes = generate_regime_dynamics(state_dim, num_regimes=2, seed=seed)
    obs_cfg = ObservableConfig(
        state_dim=state_dim,
        include_constant=True,
        include_linear=True,
        poly_degree=2,
        poly_proj_dim=4,
        fourier_dim=4,
        rbf_dim=4,
        seed=seed,
    )
    train_trajs = {
        r["regime_id"]: [simulate_regime_trajectory(r, 180, seed=seed + 50 * r["regime_id"] + j) for j in range(2)]
        for r in regimes
    }
    val_trajs = {
        r["regime_id"]: simulate_regime_trajectory(r, 200, seed=seed + 500 + r["regime_id"])
        for r in regimes
    }
    engine = KoopmanTrillionContextEngine(
        TrillionContextConfig(state_dim=state_dim, surprise_threshold=1.0, e8_stages=2, seed=seed)
    )
    engine.fit_regimes(train_trajs, observable_config=obs_cfg)
    engine.calibrate_surprise_threshold(val_trajs, quantile=0.995, safety_factor=2.0, rollout_horizon=150)

    # Pure high-entropy i.i.d. white noise stream (unpredictable under any Koopman operator!)
    white_noise = rng.standard_normal((400, state_dim)) * 3.0
    wn_stats = engine.ingest_stream(white_noise)
    assert wn_stats.impulse_rate > 0.85, (
        f"Fail-closed violation: white noise impulse_rate was only {wn_stats.impulse_rate:.3f}"
    )

    # Analytical budget estimator must honestly reject high-entropy white noise at 1T tokens
    wn_budget = TrillionContextBudgetEstimator.estimate(
        horizon_tokens=TRILLION_CONTEXT_TOKENS,
        impulse_rate=wn_stats.impulse_rate,
    )
    assert wn_budget.fits_ram_budget is False
    assert wn_budget.total_ram_gib > 10_000.0


def test_lazy_torch_spectral_jump_bridge_and_full_benchmark() -> None:
    """Lazy PyTorch bridge matches NumPy spectral_jump and end-to-end benchmark passes all gates."""
    import torch

    regimes = generate_regime_dynamics(16, num_regimes=1, seed=1010)
    tr = simulate_regime_trajectory(regimes[0], 200, seed=1010)
    lifter = EDMDKoopmanLifter(
        KoopmanLifterConfig(
            observable=ObservableConfig(
                state_dim=16,
                include_constant=True,
                include_linear=True,
                poly_degree=2,
                poly_proj_dim=4,
                fourier_dim=6,
                rbf_dim=4,
                seed=1010,
            )
        )
    )
    lifter.fit(tr)

    z0_np = lifter.lift(tr[0])
    z0_f64 = torch.tensor(z0_np, dtype=torch.float64)
    z0_f32 = torch.tensor(z0_np, dtype=torch.float32)

    out_np = lifter.spectral_jump(z0_np, 100_000)
    out_f64 = torch_spectral_jump(lifter, z0_f64, 100_000)
    out_f32 = torch_spectral_jump(lifter, z0_f32, 100_000)

    assert out_f64.dtype == torch.float64 and out_f64.device.type == "cpu"
    assert out_f32.dtype == torch.float32 and out_f32.device.type == "cpu"
    assert float(np.max(np.abs(out_f64.numpy() - out_np))) < 1e-12
    assert float(np.max(np.abs(out_f32.numpy() - out_np))) < 1e-5

    # Full end-to-end Wave 31D quantitative verification benchmark
    report = run_wave31d_verification_benchmark(state_dim=32, spectral_jump_k=1_000_000, seed=20260331)
    assert report["version"] == VERSION
    assert report["spectral_jump_rel_err"] < 1e-5
    assert report["spectral_jump_speedup_x"] > 500.0
    assert report["max_clamped_spectral_radius"] <= 1.0 + 1e-12
    assert report["stability_1t_all_finite"] is True
    assert report["short_stream_context_savings_pct_vs_fp16"] > 95.0
    assert report["short_stream_needle_recall"] == 1.0
    assert report["virtual_1t_tokens"] >= TRILLION_CONTEXT_TOKENS
    assert report["virtual_1t_needle_recall"] == 1.0
    assert report["analytical_1t_fits_3p5_gib"] is True
    assert report["analytical_1t_ram_gib"] <= DEFAULT_RAM_BUDGET_GIB
    assert report["white_noise_negative_control_fits_budget"] is False


def test_persistent_jump_and_state_metric_surprise_mode() -> None:
    """Persistent orbit jumps record an impulse AND open a new tracking span under state metric."""
    state_dim = 16
    seed = 1111
    regimes = generate_regime_dynamics(state_dim, num_regimes=2, seed=seed)
    obs_cfg = ObservableConfig(
        state_dim=state_dim,
        include_constant=True,
        include_linear=True,
        poly_degree=2,
        poly_proj_dim=4,
        fourier_dim=6,
        rbf_dim=4,
        seed=seed,
    )
    train_trajs = {
        r["regime_id"]: [simulate_regime_trajectory(r, 200, seed=seed + 100 * r["regime_id"] + j) for j in range(3)]
        for r in regimes
    }
    val_trajs = {
        r["regime_id"]: simulate_regime_trajectory(r, 220, seed=seed + 500 + r["regime_id"])
        for r in regimes
    }
    engine = KoopmanTrillionContextEngine(
        TrillionContextConfig(
            state_dim=state_dim,
            surprise_threshold=0.2,
            surprise_metric="state",
            e8_stages=3,
            anchor_storage="fp16",
            seed=seed,
        )
    )
    engine.fit_regimes(train_trajs, observable_config=obs_cfg)
    engine.calibrate_surprise_threshold(val_trajs, quantile=0.995, safety_factor=3.0, rollout_horizon=180)

    # Orbit 1 in regime 0 (400 tokens), then persistent jump to a brand new orbit in regime 0 (400 tokens)!
    part1 = simulate_regime_trajectory(regimes[0], 400, seed=seed + 1)
    rng = np.random.default_rng(seed + 2)
    jump_anchor = regimes[0]["eq"] + rng.standard_normal(state_dim) * 1.2
    part2 = simulate_regime_trajectory(regimes[0], 400, x0=jump_anchor, seed=seed + 3)
    stream = np.vstack([part1, part2])

    stats = engine.ingest_stream(stream)
    assert stats.total_tokens == 800
    assert stats.num_spans >= 2
    assert stats.num_impulses >= 1
    assert engine.query_position(400) is not None
    # Both pre-jump and post-jump orbits reconstruct accurately!
    for pos in (150, 350, 550, 750):
        rec = engine.reconstruct_state(pos)
        cos = float(np.dot(rec, stream[pos]) / (np.linalg.norm(rec) * np.linalg.norm(stream[pos])))
        assert cos > 0.99


def test_batch_spectral_jump_mode_projection_and_error_guards() -> None:
    """Verify batched spectral_jump, cached eigenmode projection, and fail-closed validation guards."""
    regimes = generate_regime_dynamics(16, num_regimes=1, seed=1212)
    tr = simulate_regime_trajectory(regimes[0], 180, seed=1212)
    lifter = EDMDKoopmanLifter(
        KoopmanLifterConfig(
            observable=ObservableConfig(
                state_dim=16,
                include_constant=True,
                include_linear=True,
                poly_degree=2,
                poly_proj_dim=4,
                fourier_dim=4,
                rbf_dim=4,
                seed=1212,
            )
        )
    )
    with pytest.raises(RuntimeError):
        lifter.spectral_jump(np.zeros(lifter.lifted_dim), 10)

    lifter.fit(tr)
    Z_batch = lifter.lift(tr[:8])
    assert np.allclose(lifter.spectral_jump(Z_batch, 0), Z_batch, atol=1e-14)
    assert np.allclose(lifter.spectral_jump(Z_batch, 1), lifter.step(Z_batch), atol=1e-13)

    Z_jump_batch = lifter.spectral_jump(Z_batch, 50_000)
    C_batch = lifter.project_to_spectral_modes(Z_batch)
    Z_modes_batch = lifter.spectral_jump_from_modes(C_batch, 50_000)
    assert np.allclose(Z_jump_batch, Z_modes_batch, atol=1e-12)

    for i in range(8):
        z_single = lifter.spectral_jump(Z_batch[i], 50_000)
        assert np.allclose(Z_jump_batch[i], z_single, atol=1e-12)

    # Validation guards
    with pytest.raises(ValueError):
        KoopmanLifterConfig(observable=ObservableConfig(state_dim=8), max_spectral_radius=1.05)
    with pytest.raises(ValueError):
        lifter.spectral_jump(Z_batch[0], -5)
    with pytest.raises(ValueError):
        lifter.lift(np.array([math.nan] * 16))
    with pytest.raises(ValueError):
        quantize_e8(np.zeros(7))

    # SimHash index basic sanity
    idx = SimHashSemanticIndex(16, num_bands=8, seed=1212)
    v0 = np.ones(16)
    s0 = idx.signature(v0)
    idx.add(0, s0)
    assert 0 in idx.candidate_ids(s0, probe_hamming=1)

