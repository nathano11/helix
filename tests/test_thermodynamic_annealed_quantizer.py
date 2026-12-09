"""Falsifiable unit & benchmark tests for HELIX Wave 10B Spin-Glass / SQA E8 quantizer."""
from __future__ import annotations

import json
import math

import pytest
import torch

from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    build_golden_angle_so8_rotation,
)
from qwen_learning.quality_boost_compression import (
    _eval_hessian_output_metrics,
    ldlq_e8_quantize,
)
from qwen_learning.thermodynamic_annealed_quantizer import (
    IsingAnnealedE8Quantizer,
    SpinGlassAnnealConfig,
    benchmark_sqa_vs_ldlq,
    compute_coupled_pair_delta_energy,
    compute_hessian_quadratic_energy,
    compute_single_block_delta_energy,
    demonstrate_frustrated_pair_tunneling,
    make_frustrated_llm_benchmark_workload,
    verify_exact_incremental_energy_delta,
)


def test_exact_incremental_energy_delta_single_and_coupled_pair() -> None:
    """Verify exact FP64 single-block and coupled-pair dE + field updates match full scratch evaluation (<1e-10)."""
    gen = torch.Generator(device="cpu").manual_seed(101)
    b_cnt = 8
    n_pad = b_cnt * 8
    a_mat = torch.randn((n_pad, n_pad), generator=gen, dtype=torch.float64)
    h_spd = (a_mat.t() @ a_mat) / float(n_pad) + 0.05 * torch.eye(n_pad, dtype=torch.float64)
    w_3d = torch.randn((12, b_cnt, 8), generator=gen, dtype=torch.float64)
    q_3d = torch.randn((12, b_cnt, 8), generator=gen, dtype=torch.float64)

    audit = verify_exact_incremental_energy_delta(
        w_3d,
        q_3d,
        h_spd,
        n_single_moves=32,
        n_pair_moves=32,
        seed=404,
        tol=1e-6,
    )
    assert audit["parity_passed"] is True
    assert audit["max_abs_single_delta_err"] < 1e-10
    assert audit["max_abs_pair_delta_err"] < 1e-10
    assert audit["max_abs_cumulative_energy_err"] < 1e-10
    assert audit["max_abs_field_err"] < 1e-10

    # Also spot-check direct helpers against exact quadratic form
    h_blk = h_spd.view(b_cnt, 8, b_cnt, 8).permute(0, 2, 1, 3).contiguous()
    e_res = q_3d - w_3d
    hf = (e_res.reshape(12, n_pad) @ h_spd).view(12, b_cnt, 8)
    e0 = compute_hessian_quadratic_energy(e_res, h_spd)

    da = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 0.3
    db = torch.randn((12, 8), generator=gen, dtype=torch.float64) * 0.3
    de_s = compute_single_block_delta_energy(da, hf[:, 2, :], h_blk[2, 2])
    e_res_s = e_res.clone()
    e_res_s[:, 2, :] += da
    assert float(((compute_hessian_quadratic_energy(e_res_s, h_spd) - e0) - de_s).abs().amax().item()) < 1e-11

    de_p = compute_coupled_pair_delta_energy(
        da, db, hf[:, 1, :], hf[:, 5, :], h_blk[1, 1], h_blk[5, 5], h_blk[1, 5]
    )
    e_res_p = e_res.clone()
    e_res_p[:, 1, :] += da
    e_res_p[:, 5, :] += db
    assert float(((compute_hessian_quadratic_energy(e_res_p, h_spd) - e0) - de_p).abs().amax().item()) < 1e-11


def test_frustrated_pair_barrier_tunneling_escapes_greedy_trap() -> None:
    """Prove coupled-pair tunneling escapes a frustrated 2-block basin where EVERY single-block move raises energy."""
    proof = demonstrate_frustrated_pair_tunneling(coupling_strength=0.92, device="cpu")
    assert proof["single_block_greedy_trapped"] is True
    assert proof["min_single_block_delta_e_block0"] > 1.0
    assert proof["min_single_block_delta_e_block1"] > 1.0
    assert abs(proof["solver_single_only_energy"] - proof["energy_trapped"]) < 1e-12
    assert proof["solver_coupled_pair_energy"] < proof["energy_trapped"] - 0.1
    assert abs(proof["solver_coupled_pair_energy"] - proof["energy_tunneled"]) < 1e-12
    assert proof["solver_pair_barrier_tunnels"] >= 1
    assert proof["incremental_vs_exact_abs_err"] < 1e-12
    assert proof["tunneling_succeeded"] is True


@pytest.mark.parametrize("mode", ("e8_1bit", "e8_1p6bit", "e8_2bit"))
def test_sqa_beats_ldlq_and_greedy_1block_at_zero_extra_bits(mode: str) -> None:
    """SQA + PT + Coupled-Pair Tunneling must strictly beat BOTH LDLQ and 1-block greedy at 0.0 extra bits."""
    w, x = make_frustrated_llm_benchmark_workload(
        out_features=48,
        in_features=128,
        n_tokens=256,
        seed=2026,
        device="cpu",
    )
    pkg_ldlq, _ = ldlq_e8_quantize(w, activations=x, mode=mode, seed=2026, compute_dtype=torch.float64)

    greedy_cfg = SpinGlassAnnealConfig(
        n_replicas=1,
        n_sweeps=0,
        n_outer_passes=2,
        enable_replica_exchange=False,
        enable_trotter_coupling=False,
        enable_coupled_pair_tunneling=False,
        quench_passes=3,
        seed=2026,
    )
    sqa_cfg = SpinGlassAnnealConfig(
        n_replicas=4,
        n_sweeps=6,
        n_outer_passes=2,
        top_frustrated_pairs=20,
        pair_candidate_k=12,
        quench_passes=3,
        seed=2026,
    )

    _, rep_greedy = IsingAnnealedE8Quantizer(greedy_cfg).quantize(w, activations=x, mode=mode, seed=2026)
    pkg_sqa, rep_sqa = IsingAnnealedE8Quantizer(sqa_cfg).quantize(w, activations=x, mode=mode, seed=2026)

    # Bit-exact 0.0 extra bits parity
    assert pkg_sqa.total_bytes == pkg_ldlq.total_bytes
    assert rep_sqa["extra_bits_per_weight"] == 0.0
    assert rep_sqa["bit_exact_storage_parity"] is True
    assert rep_sqa["effective_bits_per_weight"] == rep_sqa["ldlq_bits_per_weight"]

    # Strict improvement over greedy LDLQ AND over 1-block deterministic quench
    assert rep_sqa["strictly_beat_ldlq"] is True
    assert rep_sqa["monotone_never_worse"] is True
    assert rep_sqa["max_row_regression"] == 0.0
    assert rep_sqa["hessian_energy_sqa"] < rep_sqa["hessian_energy_ldlq"]
    assert rep_sqa["hessian_energy_sqa"] < rep_greedy["hessian_energy_sqa"]
    assert rep_sqa["hessian_energy_reduction_pct"] > 20.0
    assert rep_sqa["hessian_snr_gain_db"] > 1.0
    assert rep_sqa["out_snr_gain_db"] > 1.5
    assert rep_sqa["hessian_l2_drift_sqa"] < rep_sqa["hessian_l2_drift_ldlq"]
    assert rep_sqa["out_cosine_sqa"] > rep_sqa["out_cosine_ldlq"]
    assert rep_sqa["rows_improved"] >= int(0.75 * rep_sqa["rows_total"])

    # Physical annealing mechanics actively engaged with exact <1e-10 energy drift
    st = rep_sqa["anneal_stats"]
    assert st["max_incremental_energy_drift"] < 1e-10
    assert st["replica_swaps_attempted"] > 0
    assert st["replica_swaps_accepted"] > 0
    assert st["pair_barrier_tunnels"] > 0

    # Independent dequantize parity check
    w_rec = ActivationWeightedE8Compressor.dequantize(pkg_sqa, backend="pytorch")
    m_indep = _eval_hessian_output_metrics(w, w_rec, activations=x)
    assert abs(m_indep["out_mse"] - rep_sqa["out_mse_sqa"]) < 1e-8
    assert abs(m_indep["out_snr_db"] - rep_sqa["out_snr_db_sqa"]) <= 0.002


def test_frontier_1p01_and_1p61_bw_storage_parity_and_improvement() -> None:
    """Verify exact 1.01 b/w (e8_1bit) and 1.61 b/w (e8_1p6bit) wide projections beat LDLQ at 0.0 extra bits."""
    m_rows, n_cols = 16, 1024
    gen = torch.Generator(device="cpu").manual_seed(777)
    factors = torch.randn((256, 48), generator=gen, dtype=torch.float32)
    loadings = torch.randn((48, n_cols), generator=gen, dtype=torch.float32) / math.sqrt(48.0)
    x = 1.8 * (factors @ loadings) + 0.25 * torch.randn((256, n_cols), generator=gen, dtype=torch.float32)
    h_raw = (x.to(torch.float64).t() @ x.to(torch.float64)) / 256.0
    w = torch.randn((m_rows, n_cols), generator=gen, dtype=torch.float32) / math.sqrt(float(n_cols))

    cfg = SpinGlassAnnealConfig(
        n_replicas=2,
        n_sweeps=3,
        n_outer_passes=1,
        top_frustrated_pairs=16,
        pair_candidate_k=10,
        quench_passes=2,
        seed=777,
    )
    quantizer = IsingAnnealedE8Quantizer(cfg)

    for mode, expected_max_bw in (("e8_1bit", 1.03), ("e8_1p6bit", 1.66)):
        pkg_sqa, rep = quantizer.quantize(w, hessian=h_raw, mode=mode, seed=777)
        assert pkg_sqa.effective_bits_per_weight <= expected_max_bw
        assert rep["extra_bits_per_weight"] == 0.0
        assert rep["bit_exact_storage_parity"] is True
        assert rep["strictly_beat_ldlq"] is True
        assert rep["monotone_never_worse"] is True
        assert rep["hessian_snr_gain_db"] > 0.5
        assert rep["anneal_stats"]["max_incremental_energy_drift"] < 1e-10


def test_monotone_never_worse_negative_control_and_edge_cases() -> None:
    """Identity Hessian H=I negative control plus zero rows, odd widths, SO(8), cubic gamma, radii, and tower."""
    gen = torch.Generator(device="cpu").manual_seed(314)
    w = torch.randn((24, 64), generator=gen, dtype=torch.float32) * 0.1
    h_eye = torch.eye(64, dtype=torch.float64)
    cfg = SpinGlassAnnealConfig(n_replicas=2, n_sweeps=3, n_outer_passes=1, quench_passes=2, seed=314)
    quantizer = IsingAnnealedE8Quantizer(cfg)

    # 1. Identity Hessian H = I negative control (zero frustration)
    for mode in ("e8_1bit", "e8_1p6bit"):
        pkg, rep = quantizer.quantize(w, hessian=h_eye, mode=mode, damp_ratio=0.0, seed=314)
        assert rep["monotone_never_worse"] is True
        assert rep["max_row_regression"] == 0.0
        assert rep["hessian_energy_sqa"] <= rep["hessian_energy_ldlq"] + 1e-12
        assert rep["bit_exact_storage_parity"] is True
        assert rep["n_frustrated_pairs"] == 0
        assert pkg.total_bytes == rep["ldlq_total_bytes"]

    # 2. All-zero rows + non-multiple-of-8 width (N=70 -> padded to 128) + activations
    w_odd, x_odd = make_frustrated_llm_benchmark_workload(
        out_features=16, in_features=70, n_tokens=96, seed=999
    )
    w_odd[0].zero_()
    w_odd[5].zero_()
    pkg_odd, rep_odd = quantizer.quantize(
        w_odd,
        activations=x_odd,
        mode="e8_1bit",
        use_hadamard=True,
        orbit_radii="auto",
        cubic_gamma=0.03,
        tower_rank=4,
        so8_rot_q=build_golden_angle_so8_rotation(),
        seed=999,
    )
    assert rep_odd["monotone_never_worse"] is True
    assert rep_odd["bit_exact_storage_parity"] is True
    assert rep_odd["extra_bits_per_weight"] == 0.0
    assert rep_odd["anneal_stats"]["max_incremental_energy_drift"] < 1e-10
    w_odd_hat = ActivationWeightedE8Compressor.dequantize(pkg_odd, backend="pytorch")
    assert torch.isfinite(w_odd_hat).all()


def test_benchmark_sqa_vs_ldlq_receipt_and_strict_json() -> None:
    """Full falsifiable benchmark receipt passes all gates and serializes with strict allow_nan=False JSON."""
    cfg = SpinGlassAnnealConfig(
        n_replicas=3,
        n_sweeps=4,
        n_outer_passes=2,
        top_frustrated_pairs=16,
        pair_candidate_k=10,
        quench_passes=2,
        seed=2026,
    )
    summary = benchmark_sqa_vs_ldlq(
        out_features=32,
        in_features=64,
        n_tokens=128,
        modes=("e8_1bit", "e8_1p6bit"),
        config=cfg,
        seed=2026,
        device="cpu",
    )
    raw = json.dumps(summary, allow_nan=False)
    assert len(raw) > 200
    assert summary["gate_passed"] is True
    assert summary["all_modes_strictly_beat_ldlq"] is True
    assert summary["all_modes_zero_extra_bits"] is True
    assert summary["all_modes_monotone_never_worse"] is True
    assert summary["max_anneal_incremental_energy_drift"] < 1e-6
    assert summary["incremental_energy_delta_audit"]["parity_passed"] is True
    assert summary["frustrated_pair_tunneling_proof"]["tunneling_succeeded"] is True
    assert summary["identity_hessian_negative_control"]["monotone_never_worse"] is True


def test_fail_closed_config_and_input_validation() -> None:
    """Invalid configs or malformed / non-finite tensors must fail closed with ValueError."""
    with pytest.raises(ValueError, match="n_replicas"):
        SpinGlassAnnealConfig(n_replicas=0)
    with pytest.raises(ValueError, match="beta_min"):
        SpinGlassAnnealConfig(beta_min=0.0)
    with pytest.raises(ValueError, match="beta_max"):
        SpinGlassAnnealConfig(beta_min=5.0, beta_max=2.0)
    with pytest.raises(ValueError, match="gamma_end"):
        SpinGlassAnnealConfig(gamma_start=1.0, gamma_end=2.0)
    with pytest.raises(ValueError, match="pair_candidate_k"):
        SpinGlassAnnealConfig(pair_candidate_k=1)
    with pytest.raises(ValueError, match="voronoi_candidate_k"):
        SpinGlassAnnealConfig(voronoi_candidate_k=2)

    q = IsingAnnealedE8Quantizer()
    w = torch.randn(8, 16)
    h = torch.eye(16, dtype=torch.float64)

    with pytest.raises(ValueError, match="Unsupported mode"):
        q.quantize(w, hessian=h, mode="e8_4bit")
    with pytest.raises(ValueError, match="2D weight"):
        q.quantize(w.unsqueeze(0), hessian=h, mode="e8_1bit")
    with pytest.raises(ValueError, match="requires"):
        q.quantize(w, mode="e8_1bit")

    w_nan = w.clone()
    w_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        q.quantize(w_nan, hessian=h, mode="e8_1bit")

    h_inf = h.clone()
    h_inf[0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        q.quantize(w, hessian=h_inf, mode="e8_1bit")

    with pytest.raises(ValueError, match="coupling_strength"):
        demonstrate_frustrated_pair_tunneling(coupling_strength=0.2)
