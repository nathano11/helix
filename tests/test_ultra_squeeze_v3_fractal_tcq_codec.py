"""Tests for Wave 22C: Ultra-Squeeze v3 Super-Codec (3D Fractal D_4 + TCQ E8 + Error-Feedback Cascade)."""
from __future__ import annotations

import copy
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from qwen_learning.cross_layer_error_feedback_cascade import (
    make_calibration_and_test_activations,
)
from qwen_learning.fractal_3d_cube_compressor import (
    D4_ORDER,
    Fractal3DConfig,
    Fractal3DCubeCompressor,
    _decode_tile_metadata,
    make_iid_white_noise_3d_cube,
    make_synthetic_3d_moe_cube,
)
from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import (
    BitstreamIntegrityError,
    UltraSqueezeV3Codec,
    UltraSqueezeV3Config,
    VERSION,
    benchmark_ultra_squeeze_v3,
    evaluate_moe_stack_against_reference,
    forward_compressed_moe_stack,
    make_synthetic_moe_router_weights,
    project_ultra_squeeze_v3_model_budgets,
    select_moe_gauge_format,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "ultra_squeeze_v3_fractal_tcq_codec.py"
TEST_PATH = REPO_ROOT / "tests" / "test_ultra_squeeze_v3_fractal_tcq_codec.py"


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.detach().to(torch.float32).reshape(1, -1),
            b.detach().to(torch.float32).reshape(1, -1),
        ).item()
    )


# =============================================================================
# 1. Hygiene: Lazy torch/scipy Imports, Strict LF, Zero Unregistered Env Tokens
# =============================================================================


def test_lazy_torch_and_scipy_import_and_pure_python_projections() -> None:
    """Importing the module and running gauge selection + whole-model projections must NOT import torch or scipy."""
    code = (
        "import sys\n"
        "import qwen_learning.ultra_squeeze_v3_fractal_tcq_codec as m\n"
        "fmt = m.select_moe_gauge_format(num_layers=12, num_experts=32, hidden_dim=64, max_gauge_bpw=0.003)\n"
        "assert fmt == 'so8_int8', fmt\n"
        "proj = m.project_ultra_squeeze_v3_model_budgets(moe_v3_bpw=0.11185, moe_asymptotic_tile_bpw=0.08686)\n"
        "assert proj['models']['Kimi-K3.1-Pro-2.94T']['under_50_gib'] is True\n"
        "assert proj['models']['DeepSeek-V3/R1-671B']['fits_single_rtx_5090_32gb'] is True\n"
        "assert proj['models']['Qwen4-35B-A3B']['total_serialized_gib'] < 1.0\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'\n"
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


# =============================================================================
# 2. Triple-Stacked Ultra-Squeeze v3 Beats Standalone Wave 19A on 12-Layer Stack
# =============================================================================


def test_triple_stack_beats_wave19a_heldout_mse_cosine_and_tcq_gain() -> None:
    """Triple stack hits <= 0.14 b/w (>= 114x), cuts 12-layer held-out MSE >= 50%, lifts cosine, +1.2 dB TCQ."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=12, num_experts=32, out_features=64, in_features=64, seed=2026
    )
    routers = make_synthetic_moe_router_weights(
        num_layers=12, num_experts=32, hidden_dim=64, seed=2026
    )
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=512,
        num_test=512,
        hidden_dim=64,
        semantic_rank=24,
        distribution="llm_subspace",
        cal_seed=1001,
        test_seed=2002,
    )

    # Standalone Wave 19A (3D Fractal only, no TCQ, no Error-Feedback)
    f19_pkg, _ = Fractal3DCubeCompressor.compress(
        cube, config=Fractal3DConfig(atlas_size=32, target_cosine=0.987, backend="cpu", seed=2026)
    )
    f19_hat = Fractal3DCubeCompressor.decompress(f19_pkg, verify_checksum=True, backend="cpu")
    f19_test = evaluate_moe_stack_against_reference(cube, f19_hat, routers, x_test, top_k=2)

    # Ablation: Wave 19A + Wave 16B TCQ (no Error-Feedback)
    v3_no_ef_pkg, _ = UltraSqueezeV3Codec.compress(
        cube, config=UltraSqueezeV3Config(enable_error_feedback=False, seed=2026)
    )
    v3_no_ef_hat = UltraSqueezeV3Codec.decompress(v3_no_ef_pkg, verify_checksum=True, backend="cpu")
    v3_no_ef_test = evaluate_moe_stack_against_reference(cube, v3_no_ef_hat, routers, x_test, top_k=2)

    # Full Triple-Stacked Wave 22C Ultra-Squeeze v3
    cfg = UltraSqueezeV3Config(enable_error_feedback=True, ef_rank=5, seed=2026)
    v3_pkg, v3_rep = UltraSqueezeV3Codec.compress(
        cube, config=cfg, calibration_activations=x_cal, router_weights=routers
    )
    w_base, ef_deltas, in_gauges, fin_gauge = UltraSqueezeV3Codec.decompress_components(
        v3_pkg, verify_checksum=True, backend="cpu"
    )
    v3_test = evaluate_moe_stack_against_reference(
        cube,
        w_base,
        routers,
        x_test,
        top_k=2,
        activation=v3_pkg.activation,
        residual_scale=v3_pkg.residual_scale,
        input_gauges=in_gauges,
        final_gauge=fin_gauge,
        ef_deltas=ef_deltas,
    )

    # 1. Bit-rate & compression gates (<= 0.14 b/w, >= 114x vs BF16, virtually identical rate to Wave 19A)
    assert v3_pkg.fractal_used is True
    assert v3_pkg.fallback_reason is None
    assert v3_pkg.ef_enabled is True
    assert v3_pkg.effective_bits_per_weight <= 0.14, f"bpw={v3_pkg.effective_bits_per_weight}"
    assert v3_pkg.compression_vs_bf16_x >= 114.0, f"comp={v3_pkg.compression_vs_bf16_x}"
    assert abs(v3_pkg.effective_bits_per_weight - f19_pkg.effective_bits_per_weight) <= 0.025

    # 2. Strict held-out 12-layer MSE collapse (>= 50% vs Wave 19A) & cosine lift
    mse_cut_pct = (1.0 - v3_test["final_mse"] / f19_test["final_mse"]) * 100.0
    cos_lift = v3_test["final_cosine"] - f19_test["final_cosine"]
    assert mse_cut_pct >= 50.0, f"held-out MSE cut={mse_cut_pct:.2f}% < 50%"
    assert cos_lift > 0.001, f"held-out cosine lift={cos_lift:.6f}"
    assert v3_test["final_mse"] < v3_no_ef_test["final_mse"] < f19_test["final_mse"]

    # 3. Pillar 1 Wave 16B TCQ equal-rate shaping gain (+1.2+ dB at exact 0 extra bytes!)
    atlas_diag = v3_pkg.tcq_diagnostics["atlas"]
    sparse_diag = v3_pkg.tcq_diagnostics["sparse_residuals"]
    assert atlas_diag["equal_rate_exact_parity"] is True
    assert atlas_diag["equal_rate_tcq_gain_db"] >= 1.2
    assert sparse_diag["equal_rate_exact_parity"] is True
    assert sparse_diag["equal_rate_tcq_gain_db"] >= 1.2

    # 4. Pillar 2 Wave 19A strict contractivity & all 8 D_4 symmetries exercised
    assert min(v3_pkg.d4_histogram) > 0
    assert len(v3_pkg.d4_histogram) == D4_ORDER
    _, _, scale_3d = _decode_tile_metadata(v3_pkg, backend="cpu")
    assert float(np.max(np.abs(scale_3d))) <= v3_pkg.contraction_max + 1e-6
    assert v3_pkg.contraction_max < 1.0

    # 5. Pillar 3 Wave 20B block-8 SO(8) gauge orthogonality & exact det=+1
    assert v3_pkg.active_gauge_count > 0
    assert v3_pkg.max_gauge_ortho_err < 1e-5
    for g in in_gauges + ([fin_gauge] if fin_gauge is not None else []):
        if not g.is_identity:
            q_mat = g.unpack_matrix()
            assert abs(float(torch.linalg.det(q_mat).item()) - 1.0) < 1e-5
            assert float(torch.linalg.norm(q_mat.t() @ q_mat - torch.eye(8, dtype=torch.float64)).item()) < 1e-5

    # 6. Fused-weight forward pass matches factored forward pass (sum_e g_e == 1 identity)
    out_factored = forward_compressed_moe_stack(x_test, v3_pkg, routers, fused_weights=False, verify_checksum=True)
    out_fused = forward_compressed_moe_stack(x_test, v3_pkg, routers, fused_weights=True, verify_checksum=True)
    assert float((out_factored - out_fused).abs().max().item()) < 1e-4

    # 7. Exact byte accounting & zero decode drift
    assert v3_rep["byte_accounting_exact"] is True
    dec1 = UltraSqueezeV3Codec.decompress(v3_pkg, verify_checksum=True, backend="cpu")
    dec2 = UltraSqueezeV3Codec.decompress(v3_pkg, verify_checksum=True, backend="cpu")
    assert float((dec1 - dec2).abs().max().item()) == 0.0


def test_generalization_on_pure_iid_gaussian_heldout_activations() -> None:
    """Triple stack generalizes cleanly with >= 50% held-out MSE cut even on pure i.i.d. Gaussian activations."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=12, num_experts=32, out_features=64, in_features=64, seed=3030
    )
    routers = make_synthetic_moe_router_weights(
        num_layers=12, num_experts=32, hidden_dim=64, seed=3030
    )
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=512,
        num_test=512,
        hidden_dim=64,
        distribution="iid_gaussian",
        cal_seed=4001,
        test_seed=5002,
    )

    f19_pkg, _ = Fractal3DCubeCompressor.compress(
        cube, config=Fractal3DConfig(atlas_size=32, target_cosine=0.987, backend="cpu", seed=3030)
    )
    f19_hat = Fractal3DCubeCompressor.decompress(f19_pkg, verify_checksum=True, backend="cpu")
    f19_test = evaluate_moe_stack_against_reference(cube, f19_hat, routers, x_test, top_k=2)

    v3_pkg, _ = UltraSqueezeV3Codec.compress(
        cube,
        config=UltraSqueezeV3Config(enable_error_feedback=True, ef_rank=5, seed=3030),
        calibration_activations=x_cal,
        router_weights=routers,
    )
    w_base, ef_deltas, in_g, fin_g = UltraSqueezeV3Codec.decompress_components(v3_pkg, verify_checksum=True)
    v3_test = evaluate_moe_stack_against_reference(
        cube, w_base, routers, x_test, top_k=2, input_gauges=in_g, final_gauge=fin_g, ef_deltas=ef_deltas
    )

    mse_cut_pct = (1.0 - v3_test["final_mse"] / f19_test["final_mse"]) * 100.0
    assert v3_pkg.effective_bits_per_weight <= 0.14
    assert mse_cut_pct >= 50.0, f"i.i.d. Gaussian held-out MSE cut={mse_cut_pct:.2f}% < 50%"
    assert v3_test["final_cosine"] > f19_test["final_cosine"]


# =============================================================================
# 3. Exact Byte Accounting, Deterministic Zero Drift & 5D Non-Mult8 Roundtrip
# =============================================================================


def test_exact_byte_accounting_determinism_and_5d_padding_roundtrip() -> None:
    """Every byte is accounted for identically, repeated encode/decode has 0.0 drift, and 5D non-mult8 unpads cleanly."""
    cube = make_synthetic_3d_moe_cube(
        num_layers=4, num_experts=16, out_features=64, in_features=64, seed=77
    )
    routers = make_synthetic_moe_router_weights(num_layers=4, num_experts=16, hidden_dim=64, seed=77)
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=256, num_test=256, hidden_dim=64, cal_seed=701, test_seed=702
    )

    cfg = UltraSqueezeV3Config(enable_error_feedback=True, ef_rank=4, seed=77)
    pkg1, rep1 = UltraSqueezeV3Codec.compress(cube, config=cfg, calibration_activations=x_cal, router_weights=routers)
    pkg2, _ = UltraSqueezeV3Codec.compress(cube, config=cfg, calibration_activations=x_cal, router_weights=routers)

    assert rep1["byte_accounting_exact"] is True
    comp_sum = (
        pkg1.header_bytes
        + pkg1.atlas_tcq_bytes
        + pkg1.slice_gain_bytes
        + pkg1.anchor_bytes
        + pkg1.index_stream_bytes
        + pkg1.sym_scale_stream_bytes
        + pkg1.sparse_coord_bytes
        + pkg1.sparse_residual_tcq_bytes
        + pkg1.ef_delta_tcq_bytes
        + pkg1.gauge_bytes
        + pkg1.fallback_bytes
    )
    assert comp_sum == pkg1.total_bytes
    assert pkg1.effective_bits_per_weight == pytest.approx(
        (8.0 * float(pkg1.total_bytes)) / float(pkg1.total_weights), rel=1e-9
    )
    assert pkg1.checksum_sha256 == pkg2.checksum_sha256
    assert pkg1.total_bytes == pkg2.total_bytes

    dec1 = UltraSqueezeV3Codec.decompress(pkg1, verify_checksum=True)
    dec2 = UltraSqueezeV3Codec.decompress(pkg2, verify_checksum=True)
    assert float((dec1 - dec2).abs().max().item()) == 0.0

    fwd1 = forward_compressed_moe_stack(x_test, pkg1, routers, verify_checksum=True)
    fwd2 = forward_compressed_moe_stack(x_test, pkg2, routers, verify_checksum=True)
    assert float((fwd1 - fwd2).abs().max().item()) == 0.0

    # 5D non-multiple-of-8 standalone cube roundtrip (3D Fractal + TCQ without EF)
    cube_4d = make_synthetic_3d_moe_cube(num_layers=2, num_experts=24, out_features=28, in_features=36, seed=314)
    cube_5d = cube_4d.reshape(2, 8, 3, 28, 36).contiguous()
    pkg5, rep5 = UltraSqueezeV3Codec.compress(
        cube_5d, config=UltraSqueezeV3Config(atlas_size=24, enable_error_feedback=False, seed=314)
    )
    recon5 = UltraSqueezeV3Codec.decompress(pkg5, verify_checksum=True)
    assert tuple(recon5.shape) == (2, 8, 3, 28, 36)
    assert pkg5.fractal_used is True
    assert rep5["byte_accounting_exact"] is True
    assert _cosine(cube_5d, recon5) >= 0.985
    recon5_b = UltraSqueezeV3Codec.decompress(pkg5, verify_checksum=True)
    assert float((recon5 - recon5_b).abs().max().item()) == 0.0


# =============================================================================
# 4. Whole-Model Budget Projections (Qwen4-35B-A3B, DeepSeek-671B, Kimi-2.94T)
# =============================================================================


def test_whole_model_qwen4_deepseek_and_kimi_budget_projections() -> None:
    """Verify exact whole-model serialized budgets for Qwen4-35B-A3B, DeepSeek-V3/R1-671B, and Kimi-K3.1-Pro."""
    proj = project_ultra_squeeze_v3_model_budgets(
        moe_v3_bpw=0.11185,
        moe_asymptotic_tile_bpw=0.08686,
    )
    models = proj["models"]
    qwen4 = models["Qwen4-35B-A3B"]
    qwen4_ple = models["Qwen4-35B-A3B-with-PLE"]
    deepseek = models["DeepSeek-V3/R1-671B"]
    kimi = models["Kimi-K3.1-Pro-2.94T"]

    assert qwen4["total_params_b"] == pytest.approx(35.0)
    assert qwen4["total_serialized_gib"] < 1.0
    assert qwen4["rtx_5090_32gb_copies_simultaneous"] >= 30

    assert qwen4_ple["total_serialized_gib"] < 3.0
    assert qwen4_ple["rtx_5090_32gb_copies_simultaneous"] >= 10

    assert deepseek["total_params_b"] == pytest.approx(671.0)
    assert deepseek["total_serialized_gib"] < 15.0
    assert deepseek["fits_single_rtx_5090_32gb"] is True
    assert deepseek["rtx_5090_32gb_copies_simultaneous"] >= 2

    assert kimi["total_params_b"] == pytest.approx(2940.0)
    assert kimi["total_serialized_gib"] < 50.0
    assert kimi["under_50_gib"] is True
    assert kimi["asymptotic_serialized_gib"] < kimi["total_serialized_gib"]
    assert kimi["fits_single_spark_128gb"] is True
    assert kimi["compression_vs_bf16_x"] >= 100.0

    # Verify exact additive breakdown for every projected model
    for name, m_data in models.items():
        b = m_data["breakdown_gib"]
        bd_sum = (
            b["moe_ultra_squeeze_v3_gib"]
            + b["dense_attn_gib"]
            + b["embed_lm_head_gib"]
            + b["ple_gib"]
            + b["manifest_overhead_gib"]
        )
        assert bd_sum == pytest.approx(m_data["total_serialized_gib"], abs=0.01), name

    # Monotonicity: higher b/w strictly increases footprint; invalid b/w fails closed
    proj_hi = project_ultra_squeeze_v3_model_budgets(moe_v3_bpw=0.20)
    assert proj_hi["models"]["Kimi-K3.1-Pro-2.94T"]["total_serialized_gib"] > kimi["total_serialized_gib"]
    with pytest.raises(ValueError):
        project_ultra_squeeze_v3_model_budgets(moe_v3_bpw=0.0)
    with pytest.raises(ValueError):
        project_ultra_squeeze_v3_model_budgets(moe_v3_bpw=float("nan"))


# =============================================================================
# 5. Fail-Closed Negative Controls: White Noise, NaN/Zero Inputs & SHA-256 Tamper
# =============================================================================


def test_fail_closed_iid_white_noise_negative_control() -> None:
    """On i.i.d. white noise (zero self-similarity), codec must refuse fake sub-0.2-bit compression cleanly."""
    iid_cube = make_iid_white_noise_3d_cube(
        num_layers=4, num_experts=16, out_features=64, in_features=64, seed=999
    )
    cfg = UltraSqueezeV3Config(enable_error_feedback=False, min_atlas_match_cosine=0.72, seed=999)
    pkg, rep = UltraSqueezeV3Codec.compress(iid_cube, config=cfg)

    assert pkg.fractal_used is False
    assert pkg.coding_mode == "independent_fallback"
    assert pkg.fallback_reason == "low_atlas_match_cosine"
    assert pkg.mean_atlas_match_cosine < 0.72
    assert pkg.effective_bits_per_weight > 0.50, "Must never claim fake sub-0.2 b/w on i.i.d. noise"
    assert rep["byte_accounting_exact"] is True

    dec1 = UltraSqueezeV3Codec.decompress(pkg, verify_checksum=True)
    dec2 = UltraSqueezeV3Codec.decompress(pkg, verify_checksum=True)
    assert float((dec1 - dec2).abs().max().item()) == 0.0
    assert _cosine(iid_cube, dec1) >= 0.985


def test_fail_closed_nan_inf_zero_energy_and_invalid_inputs() -> None:
    """NaN/Inf weights, activations, routers, zero-energy batches, and invalid configs must raise ValueError."""
    cube = make_synthetic_3d_moe_cube(num_layers=2, num_experts=8, out_features=32, in_features=32, seed=42)
    routers = make_synthetic_moe_router_weights(num_layers=2, num_experts=8, hidden_dim=32, seed=42)
    x_cal, _ = make_calibration_and_test_activations(num_cal=64, num_test=64, hidden_dim=32, cal_seed=1, test_seed=2)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        c_bad = cube.clone()
        c_bad[0, 0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="NaN|Inf"):
            UltraSqueezeV3Codec.compress(c_bad, config=UltraSqueezeV3Config(enable_error_feedback=False))

        x_bad = x_cal.clone()
        x_bad[0, 1] = bad_val
        with pytest.raises(ValueError, match="NaN|Inf"):
            UltraSqueezeV3Codec.compress(
                cube,
                config=UltraSqueezeV3Config(enable_error_feedback=True),
                calibration_activations=x_bad,
                router_weights=routers,
            )

        r_bad = routers.clone()
        r_bad[0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="NaN|Inf"):
            UltraSqueezeV3Codec.compress(
                cube,
                config=UltraSqueezeV3Config(enable_error_feedback=True),
                calibration_activations=x_cal,
                router_weights=r_bad,
            )

    with pytest.raises(ValueError, match="zero-energy"):
        UltraSqueezeV3Codec.compress(
            cube,
            config=UltraSqueezeV3Config(enable_error_feedback=True),
            calibration_activations=torch.zeros_like(x_cal),
            router_weights=routers,
        )

    with pytest.raises(ValueError, match="router_weights"):
        UltraSqueezeV3Codec.compress(
            cube,
            config=UltraSqueezeV3Config(enable_error_feedback=True),
            calibration_activations=x_cal,
            router_weights=None,
        )

    with pytest.raises(ValueError):
        UltraSqueezeV3Config(contraction_max=1.05)
    with pytest.raises(ValueError):
        UltraSqueezeV3Config(trellis_num_states=7)


def test_fail_closed_tampered_sha256_and_every_payload_component() -> None:
    """Mutating checksum or flipping 1 bit in ANY serialized payload component must raise BitstreamIntegrityError."""
    cube = make_synthetic_3d_moe_cube(num_layers=4, num_experts=16, out_features=64, in_features=64, seed=55)
    routers = make_synthetic_moe_router_weights(num_layers=4, num_experts=16, hidden_dim=64, seed=55)
    x_cal, x_test = make_calibration_and_test_activations(
        num_cal=256, num_test=128, hidden_dim=64, cal_seed=501, test_seed=502
    )

    cfg = UltraSqueezeV3Config(enable_error_feedback=True, ef_rank=4, seed=55)
    pkg, _ = UltraSqueezeV3Codec.compress(cube, config=cfg, calibration_activations=x_cal, router_weights=routers)
    assert pkg.verify_checksum(raise_on_error=False) is True
    assert pkg.atlas_tcq_pkg is not None
    assert pkg.sparse_tile_indices is not None
    assert pkg.sparse_residual_tcq_pkg is not None
    assert pkg.ef_delta_tcq_pkgs is not None and len(pkg.ef_delta_tcq_pkgs) == 4

    def _assert_tamper_detected(mutated: object) -> None:
        assert mutated.verify_checksum(raise_on_error=False) is False  # type: ignore[attr-defined]
        with pytest.raises(BitstreamIntegrityError):
            UltraSqueezeV3Codec.decompress(mutated, verify_checksum=True)  # type: ignore[arg-type]
        with pytest.raises(BitstreamIntegrityError):
            forward_compressed_moe_stack(x_test, mutated, routers, verify_checksum=True)  # type: ignore[arg-type]

    # 1. Tampered SHA-256 digest
    p_sha = copy.deepcopy(pkg)
    p_sha.checksum_sha256 = "0" * 64
    _assert_tamper_detected(p_sha)

    # 2. Flip 1 bit in TCQ Domain Atlas packed codes
    p_at = copy.deepcopy(pkg)
    assert p_at.atlas_tcq_pkg is not None
    p_at.atlas_tcq_pkg.stages[0].packed_codes[0, 0, 0] ^= 1
    _assert_tamper_detected(p_at)

    # 3. Flip 1 bit in tANS index bitstream
    p_idx = copy.deepcopy(pkg)
    p_idx.idx_tans_stream.bitstream_i32[0] = int(p_idx.idx_tans_stream.bitstream_i32[0].item()) ^ 1
    _assert_tamper_detected(p_idx)

    # 4. Flip 1 bit in tANS (D_4, scale) bitstream
    p_ss = copy.deepcopy(pkg)
    p_ss.sym_scale_tans_stream.bitstream_i32[0] = int(p_ss.sym_scale_tans_stream.bitstream_i32[0].item()) ^ 1
    _assert_tamper_detected(p_ss)

    # 5. Tamper fp16 slice gain
    p_sg = copy.deepcopy(pkg)
    assert p_sg.slice_gains_f16 is not None
    p_sg.slice_gains_f16[0] = np.float16(float(p_sg.slice_gains_f16[0]) + 0.25)
    _assert_tamper_detected(p_sg)

    # 6. Tamper sparse residual coordinate
    p_sc = copy.deepcopy(pkg)
    assert p_sc.sparse_tile_indices is not None
    p_sc.sparse_tile_indices[0] = p_sc.sparse_tile_indices[0] ^ np.uint16(1)
    _assert_tamper_detected(p_sc)

    # 7. Flip 1 bit in TCQ sparse residual packed codes
    p_sr = copy.deepcopy(pkg)
    assert p_sr.sparse_residual_tcq_pkg is not None
    p_sr.sparse_residual_tcq_pkg.stages[0].packed_codes[0, 0, 0] ^= 1
    _assert_tamper_detected(p_sr)

    # 8. Flip 1 bit in TCQ error-feedback delta packed codes
    p_ef = copy.deepcopy(pkg)
    assert p_ef.ef_delta_tcq_pkgs is not None
    p_ef.ef_delta_tcq_pkgs[0].stages[0].packed_codes[0, 0, 0] ^= 1
    _assert_tamper_detected(p_ef)

    # 9. Tamper active SO(8) gauge payload
    p_g = copy.deepcopy(pkg)
    active_g = next((g for g in p_g.input_gauges if not g.is_identity), p_g.final_gauge)
    assert active_g is not None and not active_g.is_identity
    if active_g.q_int is not None:
        active_g.q_int[0] = np.int8(int(active_g.q_int[0]) ^ 1) if active_g.q_int.dtype == np.int8 else np.int16(int(active_g.q_int[0]) ^ 1)
    elif active_g.u_left_fp8 is not None:
        u_u8 = active_g.u_left_fp8.view(torch.uint8).clone()
        u_u8[0] ^= 1
        active_g.u_left_fp8 = u_u8.view(active_g.u_left_fp8.dtype)
    _assert_tamper_detected(p_g)

    # 10. Flip 1 bit in white-noise fallback E8+tANS bitstream
    iid_cube = make_iid_white_noise_3d_cube(num_layers=2, num_experts=8, out_features=32, in_features=32, seed=56)
    fb_pkg, _ = UltraSqueezeV3Codec.compress(
        iid_cube, config=UltraSqueezeV3Config(enable_error_feedback=False, seed=56)
    )
    assert fb_pkg.fractal_used is False and fb_pkg.fallback_e8_pkg is not None
    fb_pkg.fallback_e8_pkg.shared_tans_stream.bitstream_i32[0] = (
        int(fb_pkg.fallback_e8_pkg.shared_tans_stream.bitstream_i32[0].item()) ^ 1
    )
    assert fb_pkg.verify_checksum(raise_on_error=False) is False
    with pytest.raises(BitstreamIntegrityError):
        UltraSqueezeV3Codec.decompress(fb_pkg, verify_checksum=True)


# =============================================================================
# 6. End-to-End Falsifiable Benchmark Acceptance Suite
# =============================================================================


def test_benchmark_ultra_squeeze_v3_end_to_end() -> None:
    """End-to-end falsifiable 12-layer Wave 22C benchmark passes every single acceptance gate."""
    res = benchmark_ultra_squeeze_v3(
        num_layers=12,
        num_experts=32,
        hidden_dim=64,
        top_k=2,
        atlas_size=32,
        target_cosine=0.987,
        ef_rank=5,
        seed=2026,
    )
    assert res["version"] == VERSION
    gates = res["gates"]
    assert gates["v3_bpw_le_0p14"] is True
    assert gates["v3_compression_ge_114x_vs_bf16"] is True
    assert gates["v3_heldout_mse_cut_ge_50pct_vs_wave19a"] is True
    assert gates["v3_heldout_cosine_lifts_vs_wave19a"] is True
    assert gates["tcq_atlas_gain_ge_1p2_db"] is True
    assert gates["tcq_sparse_gain_ge_1p2_db"] is True
    assert gates["zero_decode_drift"] is True
    assert gates["byte_accounting_exact"] is True
    assert gates["so8_gauge_ortho_err_lt_1e5"] is True
    assert gates["kimi_2p94t_under_50_gib"] is True
    assert gates["negative_controls_fail_closed"] is True
    assert gates["all_passed"] is True

    v3 = res["ultra_squeeze_v3"]
    cmp_h2h = res["head_to_head_comparison"]
    assert v3["effective_bits_per_weight"] <= 0.14
    assert v3["compression_vs_bf16_x"] >= 114.0
    assert v3["max_decode_drift"] == 0.0
    assert v3["max_forward_drift"] == 0.0
    assert cmp_h2h["held_out_mse_cut_vs_wave19a_pct"] >= 50.0
    assert cmp_h2h["held_out_cosine_lift_vs_wave19a"] > 0.0
    assert cmp_h2h["compression_gain_vs_independent_x"] >= 35.0
    assert res["whole_model_projections"]["models"]["Kimi-K3.1-Pro-2.94T"]["total_serialized_gib"] < 50.0
    assert res["whole_model_projections"]["models"]["DeepSeek-V3/R1-671B"]["total_serialized_gib"] < 15.0
    assert res["whole_model_projections"]["models"]["Qwen4-35B-A3B"]["total_serialized_gib"] < 1.0
    assert res["negative_controls"]["iid_white_noise"]["fractal_used"] is False
    assert res["negative_controls"]["iid_white_noise"]["fallback_reason"] == "low_atlas_match_cosine"
