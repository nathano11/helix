"""Tests for Wave 20B (19C): End-to-End Cross-Layer Error-Feedback Cascade (`Zero-Drift Deep Compression`)."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.cross_layer_error_feedback_cascade import (
    VERSION,
    benchmark_error_feedback_cascade,
    compress_stack_error_feedback_cascade,
    compress_stack_independent,
    estimate_gauge_overhead_bpw,
    evaluate_compressed_stack,
    fit_block8_gauge_alignment,
    forward_compressed_stack,
    forward_residual_stack,
    make_calibration_and_test_activations,
    make_synthetic_residual_stack,
    select_gauge_format,
    spin8_rotor_to_so8_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "cross_layer_error_feedback_cascade.py"
TEST_PATH = REPO_ROOT / "tests" / "test_cross_layer_error_feedback_cascade.py"


def test_lazy_torch_and_scipy_import_and_pure_python_budget_selection() -> None:
    """Importing the module and querying gauge budgets must NOT eagerly import torch or scipy."""
    code = (
        "import sys\n"
        "import qwen_learning.cross_layer_error_feedback_cascade as m\n"
        "fmt256 = m.select_gauge_format(num_layers=24, hidden_dim=256, gauge_mode='auto', max_gauge_bpw=0.02)\n"
        "fmt128 = m.select_gauge_format(num_layers=24, hidden_dim=128, gauge_mode='auto', max_gauge_bpw=0.02)\n"
        "fmt64 = m.select_gauge_format(num_layers=24, hidden_dim=64, gauge_mode='auto', max_gauge_bpw=0.02)\n"
        "assert fmt256 == 'so8_int16', fmt256\n"
        "assert fmt128 == 'so8_int8', fmt128\n"
        "assert fmt64 == 'spin8_left', fmt64\n"
        "for d, f in ((256, fmt256), (128, fmt128), (64, fmt64)):\n"
        "    assert m.estimate_gauge_overhead_bpw(num_layers=24, hidden_dim=d, gauge_kind=f) <= 0.02\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'\n"
        "assert 'scipy' not in sys.modules, 'scipy was eagerly imported'\n"
        "print(m.VERSION)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert VERSION in proc.stdout


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both deliverable files must use strict LF (zero CR) and introduce zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (MODULE_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env tokens in {path}"


def test_so8_and_spin8_gauge_orthogonality_isometry_and_rotation_cancellation() -> None:
    """Verify SO(8) & Spin(8) gauges achieve ortho_err < 1e-5, det=+1, isometry, and cancel rotation error."""
    from qwen_learning.cross_layer_lie_transport_compressor import so8_exp_skew, so8_orthogonality_error
    from qwen_learning.e8_lattice_compressor import octonion_sandwich

    gen = torch.Generator(device="cpu").manual_seed(77)
    x = torch.randn((256, 64), generator=gen, dtype=torch.float32)

    # 1. General SO(8) rotation test for so8_int16 and so8_int8
    a_skew = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    a_skew = 0.5 * (a_skew - a_skew.t())
    q_true = so8_exp_skew(a_skew).to(torch.float32)
    h_true = (x.view(256, 8, 8) @ q_true.t()).reshape_as(x)
    h_hat = x + 0.02 * torch.randn((256, 64), generator=gen, dtype=torch.float32)

    for kind in ("so8_int16", "so8_int8"):
        rotor, info = fit_block8_gauge_alignment(h_hat, h_true, gauge_kind=kind)
        assert not rotor.is_identity
        assert info["ortho_err"] < 1e-5
        assert abs(info["det"] - 1.0) < 1e-5
        assert info["mse_after"] < 0.05 * info["mse_before"]
        q_mat = rotor.unpack_matrix()
        assert so8_orthogonality_error(q_mat) < 1e-5
        # Exact isometry: norm preserved
        h_rot = rotor.apply(h_hat)
        assert float((h_rot.norm(dim=-1) - h_hat.norm(dim=-1)).abs().max().item()) < 1e-4

    # 2. Spin(8) unit-octonion sandwich & left rotor test
    u_l = torch.randn((8,), generator=gen, dtype=torch.float32)
    u_l = u_l / u_l.norm()
    u_r = torch.randn((8,), generator=gen, dtype=torch.float32)
    u_r = u_r / u_r.norm()

    q_spin_ref = spin8_rotor_to_so8_matrix(u_l, u_r)
    assert so8_orthogonality_error(q_spin_ref) < 1e-12
    assert abs(float(torch.linalg.det(q_spin_ref).item()) - 1.0) < 1e-12

    h_spin_true = octonion_sandwich(
        u_l.view(1, 1, 8), x.view(256, 8, 8), u_r.view(1, 1, 8)
    ).reshape_as(x)
    rotor_spin, info_spin = fit_block8_gauge_alignment(h_hat, h_spin_true, gauge_kind="spin8_sandwich")
    assert not rotor_spin.is_identity
    assert info_spin["ortho_err"] < 1e-5
    assert abs(info_spin["det"] - 1.0) < 1e-5
    assert info_spin["mse_after"] < 0.05 * info_spin["mse_before"]
    assert rotor_spin.payload_bytes == 16

    h_left_true = octonion_sandwich(u_l.view(1, 1, 8), x.view(256, 8, 8)).reshape_as(x)
    rotor_left, info_left = fit_block8_gauge_alignment(h_hat, h_left_true, gauge_kind="spin8_left")
    assert not rotor_left.is_identity
    assert info_left["ortho_err"] < 1e-5
    assert info_left["mse_after"] < 0.05 * info_left["mse_before"]
    assert rotor_left.payload_bytes == 8

    # 3. Monotone guard: identical h_hat == h_true returns exact identity rotor
    rotor_id, info_id = fit_block8_gauge_alignment(x, x, gauge_kind="so8_int16")
    assert rotor_id.is_identity
    assert info_id["mse_before"] == 0.0


def test_24_layer_heldout_mse_collapse_and_cosine_lift_e8_1bit_and_1p6bit() -> None:
    """24-layer residual stack achieves >= 50% held-out MSE collapse & cosine lift at <= +0.02 b/w overhead."""
    weights = make_synthetic_residual_stack(num_layers=24, hidden_dim=256, seed=2026)
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=512,
        num_test=512,
        hidden_dim=256,
        distribution="llm_subspace",
        cal_seed=1001,
        test_seed=2002,
    )

    for mode in ("e8_1bit", "e8_1p6bit"):
        ind_stack = compress_stack_independent(weights, x_cal, mode=mode, seed=2026)
        ef_stack = compress_stack_error_feedback_cascade(weights, x_cal, mode=mode, seed=2026)

        # Exact byte accounting & bit-rate overhead gate (<= 0.02 b/w)
        assert ef_stack.e8_total_bytes + ef_stack.gauge_total_bytes == ef_stack.total_bytes
        assert ef_stack.e8_total_bytes == ind_stack.e8_total_bytes
        bpw_overhead = ef_stack.effective_bits_per_weight - ind_stack.effective_bits_per_weight
        assert ef_stack.gauge_bits_per_weight <= 0.02, f"gauge_bpw={ef_stack.gauge_bits_per_weight}"
        assert bpw_overhead <= 0.02, f"bpw_overhead={bpw_overhead}"
        assert ef_stack.max_gauge_ortho_err < 1e-5
        assert ef_stack.active_gauge_count > 0

        # Strict held-out test evaluation (unseen activations)
        ind_test = evaluate_compressed_stack(ind_stack, weights, x_test)
        ef_test = evaluate_compressed_stack(ef_stack, weights, x_test)
        mse_red_pct = (1.0 - ef_test["final_mse"] / ind_test["final_mse"]) * 100.0
        cos_lift = ef_test["final_cosine"] - ind_test["final_cosine"]

        assert mse_red_pct >= 50.0, f"{mode}: held-out MSE reduction={mse_red_pct:.2f}% < 50%"
        assert cos_lift > 0.01, f"{mode}: held-out cosine lift={cos_lift:.6f}"
        assert ef_test["final_cosine"] > 0.995, f"{mode}: held-out cosine={ef_test['final_cosine']:.6f}"

        # Deterministic reproducibility: exact same output & checksum
        ef_stack_2 = compress_stack_error_feedback_cascade(weights, x_cal, mode=mode, seed=2026)
        assert ef_stack.checksum_sha256 == ef_stack_2.checksum_sha256
        out1 = forward_compressed_stack(x_test, ef_stack)
        out2 = forward_compressed_stack(x_test, ef_stack_2)
        assert float((out1 - out2).abs().max().item()) == 0.0


def test_generalization_on_pure_iid_gaussian_and_multiple_activations() -> None:
    """Error-feedback cascade generalizes with >= 50% held-out MSE collapse even on pure i.i.d. Gaussian inputs."""
    weights = make_synthetic_residual_stack(num_layers=24, hidden_dim=256, seed=3030)
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=512,
        num_test=512,
        hidden_dim=256,
        distribution="iid_gaussian",
        cal_seed=4001,
        test_seed=5002,
    )

    for act in ("rmsnorm_silu", "silu", "post_silu", "linear"):
        ind_stack = compress_stack_independent(weights, x_cal, mode="e8_1bit", activation=act, seed=3030)
        ef_stack = compress_stack_error_feedback_cascade(weights, x_cal, mode="e8_1bit", activation=act, seed=3030)

        ind_test = evaluate_compressed_stack(ind_stack, weights, x_test)
        ef_test = evaluate_compressed_stack(ef_stack, weights, x_test)
        mse_red_pct = (1.0 - ef_test["final_mse"] / ind_test["final_mse"]) * 100.0
        assert mse_red_pct >= 50.0, f"act={act}: held-out i.i.d. MSE reduction={mse_red_pct:.2f}%"
        assert ef_test["final_cosine"] > ind_test["final_cosine"]
        assert ef_stack.gauge_bits_per_weight <= 0.02
        assert ef_stack.max_gauge_ortho_err < 1e-5


def test_depth_scaling_zero_drift_16_to_40_layers_and_spin8_small_dim() -> None:
    """Verify bounded O(1) zero-drift behavior from L=16 to L=40 and <= 0.02 b/w Spin(8) gauge on small dims."""
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=512, num_test=512, hidden_dim=256, distribution="llm_subspace", cal_seed=11, test_seed=22
    )
    w40 = make_synthetic_residual_stack(num_layers=40, hidden_dim=256, seed=4040)

    ind_16 = evaluate_compressed_stack(
        compress_stack_independent(w40[:16], x_cal, mode="e8_1bit", seed=4040), w40[:16], x_test
    )
    ind_40 = evaluate_compressed_stack(
        compress_stack_independent(w40, x_cal, mode="e8_1bit", seed=4040), w40, x_test
    )
    ef_16_pkg = compress_stack_error_feedback_cascade(w40[:16], x_cal, mode="e8_1bit", seed=4040)
    ef_40_pkg = compress_stack_error_feedback_cascade(w40, x_cal, mode="e8_1bit", seed=4040)
    ef_16 = evaluate_compressed_stack(ef_16_pkg, w40[:16], x_test)
    ef_40 = evaluate_compressed_stack(ef_40_pkg, w40, x_test)

    # Independent MSE grows > 2x from 16 -> 40 layers, while cascade stays tightly bounded!
    assert ind_40["final_mse"] > 2.0 * ind_16["final_mse"]
    assert ef_40["final_mse"] < 1.5 * ef_16["final_mse"]
    red_40 = (1.0 - ef_40["final_mse"] / ind_40["final_mse"]) * 100.0
    assert red_40 >= 85.0, f"L=40 MSE reduction={red_40:.2f}%"
    assert ef_40_pkg.gauge_bits_per_weight <= 0.02

    # Spin(8) explicit gauge & auto-budgeting on smaller hidden dim (d=128)
    w128 = make_synthetic_residual_stack(num_layers=16, hidden_dim=128, seed=128)
    xc128, xt128 = make_calibration_and_test_activations(
        num_cal=384, num_test=384, hidden_dim=128, distribution="llm_subspace", cal_seed=12, test_seed=23
    )
    ind_128 = compress_stack_independent(w128, xc128, mode="e8_1bit", seed=128)
    ef_spin = compress_stack_error_feedback_cascade(w128, xc128, mode="e8_1bit", gauge_mode="spin8", seed=128)
    assert ef_spin.gauge_bits_per_weight <= 0.02
    assert ef_spin.max_gauge_ortho_err < 1e-5
    red_128 = (
        1.0
        - evaluate_compressed_stack(ef_spin, w128, xt128)["final_mse"]
        / evaluate_compressed_stack(ind_128, w128, xt128)["final_mse"]
    ) * 100.0
    assert red_128 >= 50.0


def test_fail_closed_negative_controls() -> None:
    """Reject NaN/Inf activations & weights, mismatched layer dimensions, and zero-energy calibration batches."""
    weights = make_synthetic_residual_stack(num_layers=4, hidden_dim=64, seed=99)
    x_cal, _ = make_calibration_and_test_activations(
        num_cal=64, num_test=64, hidden_dim=64, cal_seed=1, test_seed=2
    )

    # 1. NaN & Inf activations
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        x_bad = x_cal.clone()
        x_bad[3, 5] = bad_val
        with pytest.raises(ValueError, match="NaN|Inf"):
            compress_stack_error_feedback_cascade(weights, x_bad, mode="e8_1bit")
        with pytest.raises(ValueError, match="NaN|Inf"):
            compress_stack_independent(weights, x_bad, mode="e8_1bit")

    # 2. NaN weights
    w_nan = [weights[0].clone(), weights[1].clone()]
    w_nan[1][0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN|Inf"):
        compress_stack_error_feedback_cascade(w_nan, x_cal, mode="e8_1bit")

    # 3. Mismatched layer dimensions (varying shape, non-square, activation width mismatch)
    w_mismatch = [weights[0], torch.randn((72, 72), dtype=torch.float32)]
    with pytest.raises(ValueError, match="Mismatched"):
        compress_stack_error_feedback_cascade(w_mismatch, x_cal, mode="e8_1bit")

    w_rect = [torch.randn((64, 72), dtype=torch.float32)]
    with pytest.raises(ValueError, match="square"):
        compress_stack_error_feedback_cascade(w_rect, x_cal, mode="e8_1bit")

    x_wrong_dim = torch.randn((64, 72), dtype=torch.float32)
    with pytest.raises(ValueError, match="Mismatched"):
        compress_stack_error_feedback_cascade(weights, x_wrong_dim, mode="e8_1bit")

    # 4. Degenerate zero-energy calibration batch (exact zeros & tiny sub-threshold)
    with pytest.raises(ValueError, match="zero-energy"):
        compress_stack_error_feedback_cascade(weights, torch.zeros_like(x_cal), mode="e8_1bit")
    with pytest.raises(ValueError, match="zero-energy"):
        compress_stack_independent(weights, torch.zeros_like(x_cal), mode="e8_1bit")
    with pytest.raises(ValueError, match="zero-energy"):
        compress_stack_error_feedback_cascade(weights, torch.full_like(x_cal, 1e-9), mode="e8_1bit")

    # 5. Empty inputs & invalid hyperparameters
    with pytest.raises(ValueError):
        compress_stack_error_feedback_cascade([], x_cal, mode="e8_1bit")
    with pytest.raises(ValueError):
        compress_stack_error_feedback_cascade(weights, x_cal[:0], mode="e8_1bit")
    with pytest.raises(ValueError):
        compress_stack_error_feedback_cascade(weights, x_cal, mode="bad_mode")
    with pytest.raises(ValueError):
        compress_stack_error_feedback_cascade(weights, x_cal, gauge_mode="bad_gauge")
    with pytest.raises(ValueError):
        make_calibration_and_test_activations(cal_seed=7, test_seed=7)
    with pytest.raises(ValueError):
        forward_residual_stack(x_cal, weights, residual_scale=0.0)


def test_benchmark_error_feedback_cascade_end_to_end() -> None:
    """End-to-end falsifiable 24-layer Wave 20B benchmark passes every single acceptance gate."""
    report = benchmark_error_feedback_cascade(
        num_layers=24,
        hidden_dim=256,
        modes=("e8_1bit", "e8_1p6bit"),
        activation="rmsnorm_silu",
        num_cal=512,
        num_test=512,
        seed=2026,
    )

    assert report["version"] == VERSION
    gates = report["gates"]
    assert gates["all_modes_heldout_mse_reduction_ge_50pct"] is True
    assert gates["all_modes_heldout_cosine_lift_positive"] is True
    assert gates["all_modes_gauge_overhead_le_0p02_bpw"] is True
    assert gates["all_modes_so8_ortho_err_lt_1e5"] is True
    assert gates["negative_controls_fail_closed"] is True
    assert gates["all_passed"] is True

    for mode in ("e8_1bit", "e8_1p6bit"):
        m = report["modes"][mode]
        comp = m["comparison"]
        ef = m["error_feedback_cascade"]
        assert comp["held_out_test_mse_reduction_pct"] >= 50.0
        assert comp["held_out_test_cosine_lift"] > 0.0
        assert comp["bitrate_overhead_bpw"] <= 0.02
        assert ef["gauge_bits_per_weight"] <= 0.02
        assert ef["max_gauge_ortho_err"] < 1e-5
        assert len(ef["held_out_test_per_layer_mse"]) == 24
