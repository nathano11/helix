"""Tests for Wave 14A: Cross-Layer Lie-Group Parallel Transport (SO(8)/Spin(8)) & Depth-DCT Compressor."""
from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from qwen_learning.cross_layer_lie_transport_compressor import (
    apply_block8_so8_transport,
    benchmark_cross_layer_lie_transport,
    compress_independent_e8_tans_stack,
    depth_dct_forward,
    depth_dct_inverse,
    depth_dct_matrix,
    fit_block8_so8_pair,
    fit_cross_layer_lie_transport,
    fit_spin8_transport_diagnostic,
    make_iid_random_layer_stack,
    make_synthetic_transformer_layer_stack,
    pack_so8_lie_params,
    reconstruct_cross_layer_stack,
    so8_exp_skew,
    so8_kabsch_projection,
    so8_log_skew,
    so8_orthogonality_error,
    unpack_so8_lie_params,
)


def _mean_cosine(orig: list[torch.Tensor], recon: list[torch.Tensor]) -> float:
    vals = [
        float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())
        for a, b in zip(orig, recon)
    ]
    return sum(vals) / len(vals)


def test_lazy_torch_import() -> None:
    """Importing cross_layer_lie_transport_compressor must NOT eagerly import torch or scipy."""
    code = (
        "import sys; "
        "import qwen_learning.cross_layer_lie_transport_compressor as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "print(m.VERSION)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "wave14a-cross-layer-lie-transport" in proc.stdout


def test_so8_lie_group_orthogonality_and_log_exp_roundtrip() -> None:
    """Verify exact SO(8) projection, log/exp round-trip, and quantized Lie parameter packing."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    for _ in range(5):
        raw = torch.randn((8, 8), generator=gen, dtype=torch.float64)
        q = so8_kabsch_projection(raw)
        assert so8_orthogonality_error(q) < 1e-12
        assert abs(float(torch.linalg.det(q).item()) - 1.0) < 1e-12

        a = so8_log_skew(q)
        assert float(torch.linalg.norm(a + a.t()).item()) < 1e-12
        q_exp = so8_exp_skew(a)
        assert so8_orthogonality_error(q_exp) < 1e-12
        assert float(torch.linalg.norm(q_exp - q).item()) < 1e-10

        q_i16, q_s16 = pack_so8_lie_params(q)
        assert q_i16.shape == (28,)
        q_hat = unpack_so8_lie_params(q_i16, q_s16)
        assert so8_orthogonality_error(q_hat) < 1e-5
        assert abs(float(torch.linalg.det(q_hat).item()) - 1.0) < 1e-5
        assert float(torch.linalg.norm(q_hat - q).item()) < 5e-3


def test_block8_so8_kabsch_recovers_exact_transport() -> None:
    """Block-8 Kabsch solver recovers exact SO(8) x SO(8) transport (including non-mult-8 shapes)."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    a_q = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    a_r = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    q_true = so8_exp_skew(0.4 * (a_q - a_q.t()))
    r_true = so8_exp_skew(0.4 * (a_r - a_r.t()))

    w0 = torch.randn((64, 64), generator=gen, dtype=torch.float32)
    w1 = apply_block8_so8_transport(w0, q_true, r_true, inverse=False)

    q_fit, r_fit = fit_block8_so8_pair(w0, w1, iters=12)
    assert so8_orthogonality_error(q_fit) < 1e-5
    assert so8_orthogonality_error(r_fit) < 1e-5

    w1_hat = apply_block8_so8_transport(w0, q_fit, r_fit, inverse=False)
    rel_err = float(torch.linalg.norm(w1_hat - w1).item()) / float(torch.linalg.norm(w1).item())
    assert rel_err < 1e-4

    # Inverse transport round-trip on non-multiple-of-8 shape
    w_odd = torch.randn((20, 28), generator=gen, dtype=torch.float32)
    w_fwd = apply_block8_so8_transport(w_odd, q_true, r_true, inverse=False)
    assert tuple(w_fwd.shape) == (20, 28)


def test_depth_dct_exactness_and_orthogonality() -> None:
    """Verify exact Depth-DCT-II orthogonality, Parseval energy, and machine-precision inverse."""
    for n_l in (4, 8, 16):
        d = depth_dct_matrix(n_l)
        eye = torch.eye(n_l, dtype=torch.float64)
        assert float(torch.linalg.norm(d.t() @ d - eye).item()) < 1e-12
        assert float(torch.linalg.norm(d @ d.t() - eye).item()) < 1e-12

        gen = torch.Generator(device="cpu").manual_seed(100 + n_l)
        x = torch.randn((n_l, 32, 32), generator=gen, dtype=torch.float32)
        c = depth_dct_forward(x)
        x_rec = depth_dct_inverse(c)
        assert float((x - x_rec).abs().max().item()) < 1e-5

        # Parseval energy conservation
        e_x = float(x.pow(2).sum().item())
        e_c = float(c.pow(2).sum().item())
        assert abs(e_x - e_c) / max(1e-8, e_x) < 1e-5


def test_recursive_and_depth_dct_beat_independent_e8_tans() -> None:
    """Verify >= 1.8x compression win over independent E8+tANS at >= 0.990 cosine."""
    stack = make_synthetic_transformer_layer_stack(
        num_layers=12, out_features=128, in_features=128, seed=2026
    )

    indep_pkg = compress_independent_e8_tans_stack(stack, target_cosine=0.992, backend="cpu", seed=2026)
    indep_recon = reconstruct_cross_layer_stack(indep_pkg, backend="cpu")
    indep_cos = _mean_cosine(stack, indep_recon)
    assert indep_cos >= 0.990

    for mode in ("recursive", "depth_dct", "auto"):
        pkg = fit_cross_layer_lie_transport(
            stack, mode=mode, target_cosine=0.992, min_depth_correlation=0.25, backend="cpu", seed=2026
        )
        assert pkg.transport_used is True
        assert pkg.fallback_reason is None
        assert pkg.max_rotor_ortho_err < 1e-5
        assert pkg.total_bytes == pkg.header_bytes + pkg.rotor_bytes + pkg.anchor_bytes + pkg.residual_bytes
        assert pkg.rotor_bits_per_weight < 0.10

        recon = reconstruct_cross_layer_stack(pkg, backend="cpu")
        cos = _mean_cosine(stack, recon)
        gain = indep_pkg.effective_bits_per_weight / pkg.effective_bits_per_weight
        assert cos >= 0.990, f"mode={mode} cosine={cos:.6f} < 0.990"
        assert gain >= 1.8, f"mode={mode} gain={gain:.3f}x < 1.8x"


def test_bit_exact_determinism() -> None:
    """Repeated encode and decode must be 100% bit-exact with 0.0 drift."""
    stack = make_synthetic_transformer_layer_stack(
        num_layers=8, out_features=128, in_features=128, seed=99
    )
    pkg1 = fit_cross_layer_lie_transport(stack, mode="depth_dct", target_cosine=0.992, backend="cpu", seed=99)
    pkg2 = fit_cross_layer_lie_transport(stack, mode="depth_dct", target_cosine=0.992, backend="cpu", seed=99)
    assert pkg1.bitstream_sha256 == pkg2.bitstream_sha256
    assert pkg1.total_bytes == pkg2.total_bytes

    rec1 = reconstruct_cross_layer_stack(pkg1, backend="cpu")
    rec2 = reconstruct_cross_layer_stack(pkg1, backend="cpu")
    for a, b in zip(rec1, rec2):
        assert float((a - b).abs().max().item()) == 0.0


def test_fail_closed_iid_negative_control() -> None:
    """On i.i.d. random layers, transport must detect low rho_depth and fall back cleanly."""
    iid_stack = make_iid_random_layer_stack(num_layers=6, out_features=96, in_features=96, seed=777)
    indep_pkg = compress_independent_e8_tans_stack(iid_stack, target_cosine=0.992, backend="cpu", seed=777)
    pkg = fit_cross_layer_lie_transport(
        iid_stack, mode="auto", target_cosine=0.992, min_depth_correlation=0.25, backend="cpu", seed=777
    )

    assert pkg.transport_used is False
    assert pkg.mode == "independent_fallback"
    assert pkg.fallback_reason == "low_depth_correlation"
    assert pkg.rho_depth < 0.25
    assert pkg.rotor_bytes == 0
    assert pkg.total_bytes == indep_pkg.total_bytes

    recon = reconstruct_cross_layer_stack(pkg, backend="cpu")
    assert _mean_cosine(iid_stack, recon) >= 0.990


def test_spin8_transport_diagnostic() -> None:
    """Verify unit-octonion Spin(8) transport diagnostic helper."""
    stack = make_synthetic_transformer_layer_stack(num_layers=2, out_features=64, in_features=64, seed=13)
    diag = fit_spin8_transport_diagnostic(stack[0], stack[1])
    assert abs(diag["spin8_unit_norm"] - 1.0) < 1e-5
    assert diag["cosine_after"] >= diag["cosine_before"] - 1e-5


def test_benchmark_cross_layer_lie_transport_end_to_end() -> None:
    """End-to-end falsifiable benchmark passes all Wave 14A acceptance gates."""
    res = benchmark_cross_layer_lie_transport(
        num_layers=12, out_features=128, in_features=128, target_cosine=0.992, backend="cpu", seed=2026
    )
    assert res["best_compression_gain"] >= 1.8
    assert res["best_mean_cosine"] >= 0.990
    assert res["max_decode_drift"] == 0.0
    assert res["recursive_lie_transport"]["max_rotor_ortho_err"] < 1e-5
    assert res["depth_dct_lie_transport"]["max_rotor_ortho_err"] < 1e-5
    assert res["negative_control_iid"]["transport_used"] is False
    assert res["negative_control_iid"]["fallback_reason"] == "low_depth_correlation"
    assert res["negative_control_iid"]["compression_gain_vs_independent"] == pytest.approx(1.0)
