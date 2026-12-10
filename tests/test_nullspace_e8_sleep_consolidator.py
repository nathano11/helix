"""Wave 31C Empirical Proof & Verification Suite: Null-Space Zero-Forgetting Nightly Sleep Learning (+0 B).

CPU-only deterministic suite proving:
  1. Hygiene: strictly lazy `torch` import (verified in fresh subprocess!), strict LF (`\\n`),
     and zero unregistered env tokens.
  2. Exact algebraic orthogonality (`||Delta W_perp X_base^T||_F < 1e-6`), randomized SVD /
     incremental covariance sketch parity, hierarchical subspace expansion, and exact lattice
     delta inverse roundtrip.
  3. Zero-autograd `NullSpaceMeZOLearner` (`O(1)` seed-replayed memory, strictly inside
     `Null(V_base)`): exact `< 1e-6` base orthogonality & sharp monotonic new-task loss drop.
  4. Multi-night continual learning (3 sequential new domains learned across 3 "sleep" cycles
     into the SAME discrete E8 lattice weights at **+0 B** total growth): proves near-zero
     forgetting on Base Task (`<= 1%` OOS drift vs catastrophic collapse under naive fine-tuning!)
     while ALL 3 new domains improve sharply OOS (and stay permanently encoded in `PackedE8Weight`).
  5. Multi-mode E8 coverage (`e8_2bit`, `e8_1p6bit`, `e8_1bit`) + MSE & KL distillation objectives.
  6. Fail-closed atomic rollback on noisy/poisoned night episodes, adversarial base-corrupting
     deltas, and NaN/Inf inputs (bit-for-bit identical `packed_codes` preserved!).
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, is_valid_e8_point
from qwen_learning.lattice_voronoi_kl_healer import (
    compress_model_to_e8,
    discover_e8_layers,
    unpack_e8_lattice_state,
)
from qwen_learning.nullspace_e8_sleep_consolidator import (
    VERSION,
    BaseCovarianceNullSpaceProjector,
    DualGateConfig,
    E8SleepAbsorberConfig,
    E8VoronoiSleepAbsorber,
    NullSpaceE8SleepConsolidator,
    NullSpaceMeZOConfig,
    NullSpaceMeZOLearner,
    NullSpaceProjectorConfig,
    SleepConsolidationCertificate,
    build_model_nullspace_projectors,
    estimate_sleep_consolidation_budget,
    evaluate_task_metrics,
    weight_delta_to_lattice_delta,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# Shared Deterministic Continual-Learning Benchmark Architectures & Datasets
# =============================================================================


class _ContinualMLPNet(nn.Module):
    """2-layer residual-feature MLP with gated nonlinearity for multi-domain continual learning."""

    def __init__(self, d_in: int = 128, d_hidden: int = 128, n_classes: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, n_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Smooth gated residual block: preserves subspace structure while introducing real nonlinearity
        h = x + 0.25 * F.silu(self.fc1(x))
        return self.fc2(h)


def _orthonormal_subspaces(
    d: int,
    sizes: tuple[int, ...],
    seed: int = 3100,
    *,
    dtype: torch.dtype = torch.float32,
) -> list[torch.Tensor]:
    """Partition R^d into disjoint orthonormal subspace bases U_k in R^{d x r_k}."""
    assert sum(sizes) <= d
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((d, d), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat)
    bases: list[torch.Tensor] = []
    offset = 0
    for sz in sizes:
        bases.append(q[:, offset : offset + sz].to(dtype=dtype).contiguous())
        offset += sz
    return bases


def _make_domain_dataset(
    basis: torch.Tensor,
    w_true: torch.Tensor,
    *,
    n_samples: int,
    seed: int,
    ambient_noise: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `(X, y_class, y_logits)` on subspace `basis (d, r)` with ground-truth logits `Z @ w_true^T`."""
    d, r = int(basis.shape[0]), int(basis.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn((n_samples, r), generator=gen, dtype=torch.float32)
    x = z @ basis.t()
    if ambient_noise > 0.0:
        x = x + float(ambient_noise) * torch.randn((n_samples, d), generator=gen, dtype=torch.float32)
    logits = z @ w_true.t()
    labels = logits.argmax(dim=-1).long()
    return x.contiguous(), labels.contiguous(), logits.contiguous()


def _build_base_trained_e8_benchmark(
    *,
    e8_mode: str = "e8_2bit",
    seed: int = 3142,
    n_base: int = 160,
    n_domain: int = 160,
) -> dict[str, object]:
    """Train a clean base model on Domain 0, compress it to E8, and create 3 sequential new domains."""
    d_in, d_hidden, n_classes = 128, 128, 16
    # Disjoint subspaces inside R^128: Base(16) + Code(16) + Math(16) + Tool(16) = 64 <= 128
    u_base, u_code, u_math, u_tool = _orthonormal_subspaces(d_in, (16, 16, 16, 16), seed=seed)

    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    w_base_true = torch.randn((n_classes, 16), generator=gen) * 1.4
    w_code_true = torch.randn((n_classes, 16), generator=gen) * 1.6
    w_math_true = torch.randn((n_classes, 16), generator=gen) * 1.6
    w_tool_true = torch.randn((n_classes, 16), generator=gen) * 1.6

    x_base_tr, y_base_tr, l_base_tr = _make_domain_dataset(u_base, w_base_true, n_samples=n_base, seed=seed + 1)
    x_base_va, y_base_va, l_base_va = _make_domain_dataset(u_base, w_base_true, n_samples=64, seed=seed + 2)

    domains = []
    for idx, (dname, u_d, w_d) in enumerate(
        (("code_wins", u_code, w_code_true), ("math_wins", u_math, w_math_true), ("tool_wins", u_tool, w_tool_true))
    ):
        xd_tr, yd_tr, ld_tr = _make_domain_dataset(u_d, w_d, n_samples=n_domain, seed=seed + 100 + idx * 10)
        xd_va, yd_va, ld_va = _make_domain_dataset(u_d, w_d, n_samples=64, seed=seed + 101 + idx * 10)
        domains.append(
            {
                "name": dname,
                "basis": u_d,
                "x_train": xd_tr,
                "y_train": yd_tr,
                "logits_train": ld_tr,
                "x_val": xd_va,
                "y_val": yd_va,
                "logits_val": ld_va,
            }
        )

    # Train FP32 base teacher exclusively on Base Task (Domain 0)
    torch.manual_seed(seed)
    base_fp32 = _ContinualMLPNet(d_in=d_in, d_hidden=d_hidden, n_classes=n_classes)
    opt = torch.optim.AdamW(base_fp32.parameters(), lr=3e-2, weight_decay=2e-2)
    for _ in range(120):
        opt.zero_grad()
        out = base_fp32(x_base_tr)
        loss = F.cross_entropy(out, y_base_tr) + 0.05 * F.mse_loss(out, l_base_tr)
        loss.backward()
        opt.step()
    base_fp32.eval()

    # Compress base model to bit-exact E8 lattice codes!
    e8_model = compress_model_to_e8(
        base_fp32,
        mode=e8_mode,
        calibration_inputs=x_base_tr[:64],
        use_hadamard=True,
        seed=seed + 500,
    )
    return {
        "e8_model": e8_model,
        "base_fp32": base_fp32,
        "u_base": u_base,
        "x_base_train": x_base_tr,
        "y_base_train": y_base_tr,
        "logits_base_train": l_base_tr,
        "x_base_val": x_base_va,
        "y_base_val": y_base_va,
        "logits_base_val": l_base_va,
        "domains": domains,
    }


# =============================================================================
# 1. Hygiene: Lazy Torch Import (Fresh Subprocess), Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_torch_import_and_pure_python_budget_estimator() -> None:
    """Module import + pure-Python budget estimator must NOT eagerly import torch/numpy/triton."""
    src = (REPO_ROOT / "qwen_learning/nullspace_e8_sleep_consolidator.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    code = (
        "import json, sys; "
        "import qwen_learning.nullspace_e8_sleep_consolidator as mod; "
        "mod.NullSpaceProjectorConfig().validate(); "
        "mod.NullSpaceMeZOConfig().validate(); "
        "mod.E8SleepAbsorberConfig().validate(); "
        "mod.DualGateConfig().validate(); "
        "est = mod.estimate_sleep_consolidation_budget([(4096, 4096), (14336, 4096)], num_nights=3); "
        "assert est['permanent_extra_bytes'] == 0; "
        "assert est['permanent_extra_bytes_per_night'] == 0; "
        "assert est['permanent_overhead_bpw'] == 0.0; "
        "assert est['mezo_autograd_graph_bytes'] == 0; "
        "assert est['nullspace_free_dof'] > 0; "
        "json.dumps(est, allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('wave31c-nullspace-e8-sleep-consolidator')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Fresh subprocess lazy-import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert VERSION.startswith("wave31c-nullspace-e8-sleep-consolidator")


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 31C files must use strict LF (zero CR) and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/nullspace_e8_sleep_consolidator.py",
        "tests/test_nullspace_e8_sleep_consolidator.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        txt = raw.decode("utf-8")
        unregistered = sorted({tok for tok in pat.findall(txt) if tok not in registered})
        assert unregistered == [], f"Unregistered tokens in {rel}: {unregistered}"


# =============================================================================
# 2. Exact Algebraic Orthogonality, Streaming Sketch & Lattice Inverse Identity
# =============================================================================


@pytest.mark.parametrize("svd_mode", ("randomized_svd", "exact_svd"))
def test_base_covariance_nullspace_projector_exact_orthogonality_and_streaming(svd_mode: str) -> None:
    """Verify ||Delta W_perp X_base^T||_F < 1e-6, streaming sketch parity & hierarchical expansion."""
    torch.manual_seed(3110)
    d, r_base, m_out = 64, 16, 32
    u_base, u_night1 = _orthonormal_subspaces(d, (r_base, 10), seed=3110, dtype=torch.float64)

    gen = torch.Generator(device="cpu").manual_seed(3111)
    # Exact rank-r_base float64 probe matrix (zero synthetic float32 ambient rounding dust!)
    x_base = torch.randn((240, r_base), generator=gen, dtype=torch.float64) @ u_base.t()
    x_night1 = torch.randn((120, 10), generator=gen, dtype=torch.float64) @ u_night1.t()
    dw_raw = torch.randn((m_out, d), generator=gen, dtype=torch.float64)

    cfg = NullSpaceProjectorConfig(
        max_rank=32,
        energy_threshold=0.999999,
        svd_mode=svd_mode,
        sketch_max_rows=96,
        seed=3110,
    )
    # Streaming ingestion in 3 batches (triggers incremental sketch compression!)
    proj = BaseCovarianceNullSpaceProjector(d, config=cfg)
    proj.add_probes(x_base[:80])
    proj.add_probes(x_base[80:160])
    proj.add_probes(x_base[160:])

    assert proj.rank == r_base
    assert proj.nullspace_dim == d - r_base
    assert proj.explained_variance_ratio >= 0.999999

    # Orthonormality of V_base^T V_base == I_r
    gram = proj.basis.t() @ proj.basis
    assert torch.allclose(gram, torch.eye(r_base, dtype=torch.float64), atol=1e-11)

    # Exact algebraic orthogonality: ||Delta W_perp X_base^T||_F < 1e-6 (in fact ~1e-13!)
    dw_perp64 = proj.project_weight_delta(dw_raw)
    res64 = proj.orthogonality_residual(dw_perp64, x_base=x_base)
    assert res64["basis_leak_frob"] < 1e-12, f"Float64 basis leak too large: {res64}"
    assert res64["activation_leak_frob"] < 1e-11, f"Float64 activation leak too large: {res64}"
    direct_frob64 = float(torch.linalg.matrix_norm(dw_perp64 @ x_base.t(), ord="fro").item())
    assert direct_frob64 < 1e-6

    # Also verify float32 projection stays at float32 machine epsilon (relative leak < 1e-6)
    dw_perp32 = proj.project_weight_delta(dw_raw.float())
    res32 = proj.orthogonality_residual(dw_perp32, x_base=x_base)
    assert res32["basis_leak_frob"] < 1e-6
    assert res32["activation_leak_rel"] < 1e-6

    # Covariance factor F_base^T F_base == (1/T) X_base^T X_base
    f_base = proj.covariance_factor()
    c_true = (x_base.t() @ x_base) / float(x_base.shape[0])
    c_fac = f_base.t() @ f_base
    assert torch.allclose(c_fac, c_true, atol=1e-8, rtol=1e-8)

    # Hierarchical expansion adds Night-1 directions while strictly preserving 100% of Day-0 V_base!
    added = proj.update_subspace(x_night1, max_added_rank=10, retention_weight=0.5)
    assert added == 10
    assert proj.rank == r_base + 10
    dw_perp2 = proj.project_weight_delta(dw_raw)
    assert proj.orthogonality_residual(dw_perp2, x_base=x_base)["activation_leak_frob"] < 1e-11
    assert proj.orthogonality_residual(dw_perp2, x_base=x_night1)["activation_leak_frob"] < 1e-11


@pytest.mark.parametrize("mode", ("e8_2bit", "e8_1p6bit", "e8_1bit"))
@pytest.mark.parametrize("use_hadamard", (True, False))
def test_weight_delta_to_lattice_delta_roundtrip_identity(mode: str, use_hadamard: bool) -> None:
    """Verify forward dequantization of `weight_delta_to_lattice_delta(dW, pkg)` recovers exact `dW`."""
    torch.manual_seed(3115)
    w = torch.randn(16, 28)  # non-multiple-of-8 width to verify padding handling!
    x = torch.randn(24, 28)
    dw = torch.randn(16, 28) * 0.2

    pkg = ActivationWeightedE8Compressor.compress(
        w,
        mode=mode,
        activations=x,
        use_hadamard=use_hadamard,
        seed=3115,
    )
    dc = weight_delta_to_lattice_delta(dw, pkg)  # (16, 4, 8)
    # Reconstruct dW from dc using exact forward linear dequantization path
    from qwen_learning.e8_lattice_compressor import _blocked_fwht, _fwht_sign_vector

    m_rows, n_cols = pkg.orig_shape
    n_pad = pkg.padded_in_features
    dw_rec = (dc * pkg.row_scales.float().view(m_rows, 1, 1)).reshape(m_rows, n_pad)
    if pkg.use_hadamard:
        signs = _fwht_sign_vector(n_pad, seed=pkg.hadamard_seed, device=dw_rec.device)
        dw_rec = _blocked_fwht(dw_rec, block_h=pkg.fwht_block_size, signs=signs, inverse=True)
    dw_rec = dw_rec[:, :n_cols]
    if pkg.col_scales_fp16 is not None:
        dw_rec = dw_rec / pkg.col_scales_fp16.float().unsqueeze(0).clamp_min(1e-6)

    assert torch.allclose(dw_rec, dw, atol=1e-4, rtol=1e-4)


# =============================================================================
# 3. Zero-Autograd Null-Space MeZO Learner: Exact Orthogonality + Sharp Loss Drop
# =============================================================================


@pytest.mark.parametrize("probe_mode", ("subspace_stratified", "isotropic_nullspace"))
def test_nullspace_mezo_exact_orthogonality_zero_autograd_and_sharp_loss_drop(probe_mode: str) -> None:
    """Prove ||Delta W_perp X_base^T||_F < 1e-6, 0.0 base drift, zero autograd & sharp new-task loss drop."""
    bm = _build_base_trained_e8_benchmark(e8_mode="e8_2bit", seed=3120)
    model = bm["e8_model"]
    x_base_tr = bm["x_base_train"]
    x_base_va = bm["x_base_val"]
    dom0 = bm["domains"][0]

    # Exact rank-16 base subspace projector on input layer & rank-48 on hidden layer
    proj_cfg = NullSpaceProjectorConfig(
        max_rank=48,
        energy_threshold=0.9999,
        svd_mode="randomized_svd",
        seed=3120,
    )
    projectors, base_acts = build_model_nullspace_projectors(model, x_base_tr, config=proj_cfg)

    with torch.no_grad():
        base_logits_before = model(x_base_va).clone()

    mezo_cfg = NullSpaceMeZOConfig(
        steps=64 if probe_mode == "subspace_stratified" else 64,
        probes_per_step=8,
        mezo_eps=2e-3,
        lr=1.0,
        max_step_norm=0.80,
        probe_mode=probe_mode,
        loss_mode="cross_entropy",
        seed=3121,
    )
    learner = NullSpaceMeZOLearner(mezo_cfg)
    deltas, summary = learner.learn(
        model,
        projectors,
        dom0["x_train"],
        dom0["y_train"],
        base_probes_by_layer=base_acts,
        apply_continuous_deltas=True,
    )

    # 1. Strictly zero autograd & monotonic descent
    assert summary.zero_autograd_verified is True
    assert summary.monotonic_descent is True
    for p in model.parameters():
        assert p.grad is None

    # 2. Exact algebraic orthogonality: ||Delta W_perp V_base||_F < 1e-12 & ||Delta W_perp X_base^T||_F < 1e-6!
    assert summary.max_basis_projection_leak_frob < 1e-12
    fc1_res = projectors["fc1"].orthogonality_residual(deltas["fc1"], x_base=x_base_va)
    assert fc1_res["basis_leak_frob"] < 1e-12
    assert fc1_res["activation_leak_rel"] < 1e-6

    # Exact rank-16 base calibration subspace orthogonality: ||Delta W_perp X_base_sub^T||_F < 1e-12 << 1e-6!
    x_base_exact_sub = (x_base_tr.double() @ projectors["fc1"].basis) @ projectors["fc1"].basis.t()
    exact_sub_frob = float(torch.linalg.matrix_norm(deltas["fc1"].double() @ x_base_exact_sub.t(), ord="fro").item())
    assert exact_sub_frob < 1e-12, f"Exact base subspace leak: {exact_sub_frob}"

    # 3. Sharp new-task loss reduction
    min_drop = 45.0 if probe_mode == "subspace_stratified" else 10.0
    assert summary.loss_reduction_pct >= min_drop, (
        f"MeZO ({probe_mode}) loss drop too small: {summary.loss_reduction_pct:.2f}% "
        f"({summary.loss_before:.4f} -> {summary.loss_after:.4f})"
    )

    # 4. Base task held-out OOS loss drift is near-zero even across nonlinear hidden layer!
    base_m_after = evaluate_task_metrics(model, x_base_va, bm["y_base_val"], loss_mode="cross_entropy")
    with torch.no_grad():
        base_logits_after = model(x_base_va)
    assert float(base_m_after["loss"]) <= 1.015 * float(
        F.cross_entropy(base_logits_before, bm["y_base_val"]).item()
    )
    cos_base = float(
        F.cosine_similarity(base_logits_before.reshape(-1), base_logits_after.reshape(-1), dim=0).item()
    )
    assert cos_base > 0.995, f"Base logit cosine drifted too far: {cos_base}"


# =============================================================================
# 4. Multi-Night Continual Learning (3 Sequential Domains -> SAME E8 Weights @ +0 B)
#    vs Naive Fine-Tuning Catastrophic Forgetting!
# =============================================================================


@pytest.mark.parametrize("e8_mode", ("e8_2bit", "e8_1p6bit"))
def test_multi_night_3_domain_continual_learning_zero_forgetting_vs_naive_finetuning(e8_mode: str) -> None:
    """Learn 3 sequential new domains across 3 sleep cycles into SAME E8 weights at +0 B!

    Proves:
      - Permanent storage growth == +0 B across all 3 nights.
      - Base Task held-out OOS drift <= 1.0% (vs massive catastrophic collapse under naive fine-tuning!).
      - ALL 3 sequential new domains improve significantly OOS & remain permanently stored inside
        discrete packed E8 lattice codes (`PackedE8Weight`).
    """
    bm = _build_base_trained_e8_benchmark(e8_mode=e8_mode, seed=3142)
    e8_model = bm["e8_model"]
    naive_model = copy.deepcopy(bm["base_fp32"])
    x_base_tr, y_base_tr = bm["x_base_train"], bm["y_base_train"]
    x_base_va, y_base_va = bm["x_base_val"], bm["y_base_val"]
    domains = bm["domains"]

    storage_day0 = sum(m.base_total_bytes for _, m in discover_e8_layers(e8_model))
    base_e8_day0 = evaluate_task_metrics(e8_model, x_base_va, y_base_va, loss_mode="cross_entropy")
    domain_e8_day0 = [
        evaluate_task_metrics(e8_model, d["x_val"], d["y_val"], loss_mode="cross_entropy")
        for d in domains
    ]

    # --- A. Wave 31C Zero-Forgetting Null-Space E8 Sleep Consolidator (3 Nights!) ---
    consolidator = NullSpaceE8SleepConsolidator(
        projector_config=NullSpaceProjectorConfig(
            max_rank=56,
            energy_threshold=0.9999,
            min_nullspace_dim=24,
            svd_mode="randomized_svd",
            seed=3142,
        ),
        mezo_config=NullSpaceMeZOConfig(
            steps=64,
            probes_per_step=8,
            mezo_eps=2e-3,
            lr=1.0,
            max_step_norm=0.80,
            probe_mode="subspace_stratified",
            loss_mode="cross_entropy",
            seed=3143,
        ),
        absorber_config=E8SleepAbsorberConfig(
            absorption_sweeps=8,
            base_retention_weight=2.0,
            base_penalty_ladder=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
            weight_anchor=0.01,
            polish_base_leakage=True,
            seed=3144,
        ),
        gate_config=DualGateConfig(
            min_new_loss_reduction=1e-4,
            max_base_rel_drift=0.01,  # Strict <= 1.0% cumulative Base Task drift ceiling!
            max_base_top1_drop=0.02,
            base_loss_mode="cross_entropy",
            new_loss_mode="cross_entropy",
            seed=3145,
        ),
    )

    cal_info = consolidator.calibrate_base_retention(
        e8_model,
        x_base_tr,
        y_base_tr,
        x_base_val=x_base_va,
        y_base_val=y_base_va,
    )
    assert cal_info["initial_storage_bytes"] == storage_day0

    certs: list[SleepConsolidationCertificate] = []
    for dom in domains:
        cert = consolidator.consolidate_night(
            dom["x_train"],
            dom["y_train"],
            x_new_val=dom["x_val"],
            y_new_val=dom["y_val"],
            domain_name=dom["name"],
            expand_subspace_on_accept=True,
            max_added_rank_per_night=16,
            night_subspace_weight=0.5,
        )
        certs.append(cert)
        assert isinstance(cert, SleepConsolidationCertificate)
        assert cert.accepted is True, f"Night {dom['name']} unexpectedly rolled back: {cert.rollback_reason}"
        assert cert.rolled_back is False
        assert cert.extra_bytes == 0  # Strictly +0 B growth every night!
        assert cert.total_flips_committed > 0
        assert cert.all_valid_e8_points is True
        assert cert.zero_autograd_verified is True
        assert cert.base_oos_rel_drift_from_initial <= 0.01 + 1e-9  # <= 1.0% cumulative drift!
        assert cert.new_oos_loss_reduction_pct >= 20.0, (
            f"Night {dom['name']} OOS loss drop too small: {cert.new_oos_loss_reduction_pct}%"
        )
        # Verify JSON certificate serialization & SHA-256
        parsed = json.loads(cert.to_json())
        assert parsed["extra_bytes"] == 0
        assert len(cert.certificate_sha256) == 64

    # Verify +0 B total permanent storage growth AND bit-exact E8 code sync after ALL 3 nights!
    storage_after_3_nights = sum(m.base_total_bytes for _, m in discover_e8_layers(e8_model))
    assert storage_after_3_nights == storage_day0
    for lname, layer in discover_e8_layers(e8_model):
        w_fresh = ActivationWeightedE8Compressor.dequantize(layer.pkg, backend="pytorch")
        assert torch.allclose(w_fresh, layer.weight_deq, atol=1e-6), f"Weight/pkg desync in {lname}"
        st = unpack_e8_lattice_state(layer.pkg)
        assert bool(is_valid_e8_point(st["c_raw"]).all().item())

    # Evaluate final retention on Base Task AND ALL 3 learned domains simultaneously!
    base_e8_final = evaluate_task_metrics(e8_model, x_base_va, y_base_va, loss_mode="cross_entropy")
    base_e8_rel_drift = (base_e8_final["loss"] - base_e8_day0["loss"]) / max(base_e8_day0["loss"], 1e-12)
    assert base_e8_rel_drift <= 0.01 + 1e-9, f"Cumulative Base Task drift {base_e8_rel_drift * 100:.3f}% > 1.0%!"

    domain_e8_final = [
        evaluate_task_metrics(e8_model, d["x_val"], d["y_val"], loss_mode="cross_entropy")
        for d in domains
    ]
    min_retained_drop = 15.0 if e8_mode == "e8_2bit" else 10.0
    min_top1_gain = 0.12 if e8_mode == "e8_2bit" else 0.07
    for idx, dom in enumerate(domains):
        drop_pct = 100.0 * (domain_e8_day0[idx]["loss"] - domain_e8_final[idx]["loss"]) / domain_e8_day0[idx]["loss"]
        assert drop_pct >= min_retained_drop, f"Domain {dom['name']} final retained OOS loss drop too small: {drop_pct:.2f}%"
        assert domain_e8_final[idx]["top1"] >= domain_e8_day0[idx]["top1"] + min_top1_gain, (
            f"Domain {dom['name']} final top-1 gain too small: {domain_e8_day0[idx]['top1']:.3f} -> {domain_e8_final[idx]['top1']:.3f}"
        )

    # --- B. Naive Sequential Fine-Tuning Baseline (Proves Catastrophic Collapse Without Null-Space!) ---
    base_naive_day0 = evaluate_task_metrics(naive_model, x_base_va, y_base_va, loss_mode="cross_entropy")
    naive_model.train()
    for dom in domains:
        opt = torch.optim.SGD(naive_model.parameters(), lr=0.25, weight_decay=0.05)
        for _ in range(80):
            opt.zero_grad()
            loss = F.cross_entropy(naive_model(dom["x_train"]), dom["y_train"])
            loss.backward()
            opt.step()
    naive_model.eval()
    base_naive_final = evaluate_task_metrics(naive_model, x_base_va, y_base_va, loss_mode="cross_entropy")
    base_naive_rel_drift = (base_naive_final["loss"] - base_naive_day0["loss"]) / max(base_naive_day0["loss"], 1e-12)

    # Naive fine-tuning suffers massive catastrophic forgetting (> 100% loss blowup!),
    # whereas Wave 31C Null-Space E8 Sleep Consolidator stays <= 1.0% drift at +0 B!
    assert base_naive_rel_drift > 1.0, (
        f"Expected naive fine-tuning catastrophic collapse (>100% drift), got {base_naive_rel_drift * 100:.2f}%"
    )
    assert base_e8_rel_drift < 0.02 * base_naive_rel_drift


# =============================================================================
# 5. Multi-Mode E8 (`e8_1bit`) + MSE & KL Loss Mode Verification
# =============================================================================


@pytest.mark.parametrize("loss_mode", ("mse", "kl"))
def test_sleep_consolidator_mse_and_kl_and_e8_1bit(loss_mode: str) -> None:
    """Verify full zero-forgetting +0 B sleep consolidation on `e8_1bit` and MSE / KL objectives."""
    e8_mode = "e8_1bit" if loss_mode == "mse" else "e8_2bit"
    bm = _build_base_trained_e8_benchmark(e8_mode=e8_mode, seed=3160)
    e8_model = bm["e8_model"]
    dom0 = bm["domains"][0]

    # Target tensors for MSE or KL distillation
    y_base_tr = bm["logits_base_train"]
    y_base_va = bm["logits_base_val"]
    y_new_tr = dom0["logits_train"]
    y_new_va = dom0["logits_val"]

    storage_before = sum(m.base_total_bytes for _, m in discover_e8_layers(e8_model))
    consolidator = NullSpaceE8SleepConsolidator(
        projector_config=NullSpaceProjectorConfig(max_rank=56, energy_threshold=0.9999, seed=3160),
        mezo_config=NullSpaceMeZOConfig(
            steps=64,
            probes_per_step=8,
            lr=1.0,
            max_step_norm=0.80,
            loss_mode=loss_mode,
            seed=3161,
        ),
        absorber_config=E8SleepAbsorberConfig(
            absorption_sweeps=6,
            base_retention_weight=2.0,
            base_penalty_ladder=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
            weight_anchor=0.01,
            seed=3162,
        ),
        gate_config=DualGateConfig(
            min_new_loss_reduction=1e-4,
            max_base_rel_drift=0.015,
            base_loss_mode=loss_mode,
            new_loss_mode=loss_mode,
            seed=3163,
        ),
    )
    consolidator.calibrate_base_retention(
        e8_model, bm["x_base_train"], y_base_tr, x_base_val=bm["x_base_val"], y_base_val=y_base_va
    )
    cert = consolidator.consolidate_night(
        dom0["x_train"], y_new_tr, x_new_val=dom0["x_val"], y_new_val=y_new_va, domain_name=f"night_{loss_mode}"
    )

    assert cert.accepted is True, f"{e8_mode}/{loss_mode} rollback: {cert.rollback_reason}"
    assert cert.extra_bytes == 0
    assert sum(m.base_total_bytes for _, m in discover_e8_layers(e8_model)) == storage_before
    assert cert.zero_autograd_verified is True
    assert cert.base_oos_rel_drift_from_initial <= 0.015 + 1e-9
    min_red = 3.0 if e8_mode == "e8_1bit" else 20.0
    assert cert.new_oos_loss_reduction_pct >= min_red


# =============================================================================
# 6. Fail-Closed Atomic Rollback on Noisy / Poisoned Night Episodes & Adversarial Deltas
# =============================================================================


def test_fail_closed_rollback_on_poisoned_night_episode_and_adversarial_delta() -> None:
    """Prove 100% bit-exact atomic rollback when a poisoned night or adversarial delta attacks Base Task."""
    bm = _build_base_trained_e8_benchmark(e8_mode="e8_2bit", seed=3180)
    e8_model = bm["e8_model"]
    x_base_tr, y_base_tr = bm["x_base_train"], bm["y_base_train"]
    x_base_va, y_base_va = bm["x_base_val"], bm["y_base_val"]

    consolidator = NullSpaceE8SleepConsolidator(
        projector_config=NullSpaceProjectorConfig(max_rank=24, energy_threshold=0.999, seed=3180),
        mezo_config=NullSpaceMeZOConfig(steps=20, probes_per_step=6, loss_mode="cross_entropy", seed=3181),
        absorber_config=E8SleepAbsorberConfig(absorption_sweeps=4, base_retention_weight=12.0, seed=3182),
        gate_config=DualGateConfig(
            min_new_loss_reduction=1e-4,
            max_base_rel_drift=0.005,  # Strict <= 0.5% base drift ceiling
            max_base_top1_drop=0.0,
            base_loss_mode="cross_entropy",
            new_loss_mode="cross_entropy",
            seed=3183,
        ),
    )
    consolidator.calibrate_base_retention(
        e8_model, x_base_tr, y_base_tr, x_base_val=x_base_va, y_base_val=y_base_va
    )

    # Snapshot exact pre-attack packed E8 codes & weights for bit-exact verification
    pre_attack_codes = {n: m.pkg.packed_codes.detach().clone() for n, m in discover_e8_layers(e8_model)}
    pre_attack_weights = {n: m.weight_deq.detach().clone() for n, m in discover_e8_layers(e8_model)}
    base_before = evaluate_task_metrics(e8_model, x_base_va, y_base_va, loss_mode="cross_entropy")

    # --- Attack 1: Poisoned Night Episode (base-overlapping inputs with inverted/random corrupted labels!) ---
    gen = torch.Generator(device="cpu").manual_seed(3189)
    x_poison_tr = x_base_tr[:96] + 0.05 * torch.randn_like(x_base_tr[:96])
    y_poison_tr = (y_base_tr[:96] + 7) % 16  # Actively contradictory labels on base distribution!
    x_poison_va = x_base_va + 0.05 * torch.randn_like(x_base_va)
    y_poison_va = torch.randint(0, 16, y_base_va.shape, generator=gen)  # Pure random noise OOS!

    cert_poison = consolidator.consolidate_night(
        x_poison_tr,
        y_poison_tr,
        x_new_val=x_poison_va,
        y_new_val=y_poison_va,
        domain_name="poisoned_night",
    )
    assert cert_poison.accepted is False
    assert cert_poison.rolled_back is True
    assert cert_poison.total_flips_committed == 0
    assert cert_poison.extra_bytes == 0
    assert cert_poison.rollback_reason != ""

    # Every packed E8 code & weight MUST be bit-for-bit identical after rollback!
    for name, layer in discover_e8_layers(e8_model):
        assert torch.equal(layer.pkg.packed_codes, pre_attack_codes[name])
        assert torch.equal(layer.weight_deq, pre_attack_weights[name])
    base_after_attack1 = evaluate_task_metrics(e8_model, x_base_va, y_base_va, loss_mode="cross_entropy")
    assert base_after_attack1["loss"] == base_before["loss"]

    # --- Attack 2: Adversarial Unprojected Delta Directly Erasing Base Subspace Weights ---
    # Deliberately bypass null-space projection with an unprojected delta inverting Base Task weights!
    adversarial_deltas = {}
    for name, layer in discover_e8_layers(e8_model):
        v_b = consolidator.projectors[name].basis.float()  # (in_features, r)
        w_base_proj = (layer.weight_deq @ v_b) @ v_b.t()
        adversarial_deltas[name] = -1.8 * w_base_proj

    absorber = E8VoronoiSleepAbsorber(
        E8SleepAbsorberConfig(
            absorption_sweeps=4,
            base_retention_weight=0.0,  # Even with penalty disabled, Dual-Gate MUST block & roll back!
            base_penalty_ladder=(1.0,),
            polish_base_leakage=False,
        )
    )
    cert_adv = absorber.absorb_model_deltas(
        e8_model,
        adversarial_deltas,
        projectors=consolidator.projectors,
        x_new_train=x_poison_tr,
        x_new_val=x_poison_va,
        y_new_val=y_poison_va,
        x_base_val=x_base_va,
        y_base_val=y_base_va,
        initial_base_metrics=consolidator.initial_base_metrics,
        gate_config=consolidator.gate_config,
        night_index=2,
        domain_name="adversarial_base_attack",
    )
    assert cert_adv.accepted is False
    assert cert_adv.rolled_back is True
    assert cert_adv.total_flips_committed == 0
    assert cert_adv.extra_bytes == 0
    for name, layer in discover_e8_layers(e8_model):
        assert torch.equal(layer.pkg.packed_codes, pre_attack_codes[name])
        assert torch.equal(layer.weight_deq, pre_attack_weights[name])

    # --- Attack 3: NaN / Inf inputs fail-closed with ValueError without mutating model ---
    x_nan = x_base_tr[:32].clone()
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        consolidator.consolidate_night(x_nan, y_base_tr[:32])
    for name, layer in discover_e8_layers(e8_model):
        assert torch.equal(layer.pkg.packed_codes, pre_attack_codes[name])


def test_config_validation_and_error_guards() -> None:
    """Invalid configs and uncalibrated consolidator calls must fail-closed with clear exceptions."""
    with pytest.raises(ValueError):
        NullSpaceProjectorConfig(max_rank_fraction=0.0).validate()
    with pytest.raises(ValueError):
        NullSpaceProjectorConfig(svd_mode="invalid_svd").validate()
    with pytest.raises(ValueError):
        NullSpaceMeZOConfig(probe_mode="bad_probe").validate()
    with pytest.raises(ValueError):
        NullSpaceMeZOConfig(mezo_eps=-1e-3).validate()
    with pytest.raises(ValueError):
        E8SleepAbsorberConfig(topk_verify=999).validate()
    with pytest.raises(ValueError):
        DualGateConfig(max_base_rel_drift=-0.1).validate()
    with pytest.raises(ValueError):
        estimate_sleep_consolidation_budget([])

    uncal = NullSpaceE8SleepConsolidator()
    with pytest.raises(RuntimeError, match="calibrate_base_retention"):
        uncal.consolidate_night(torch.randn(16, 8), torch.zeros(16, dtype=torch.long))
