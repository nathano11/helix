"""Rigorous CPU-verified pytest suite for Wave 22A: Fused Blackwell Triton Gated-DeltaNet & E8 State Compressor.

Covers all 3 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check (module import + pure-Python roofline accounting)
  - Pillar 1: Single-step (`Qwen4-35B-A3B` `H_k=16, H_v=32, D=128` GQA, MHA, MQA, rectangular,
              unbatched, BF16/FP64) & multi-step (`T=32`) DeltaNet parity `< 1e-4`, Householder
              norm-preservation invariants, `6.0x` launch reduction & `>= 3.0x` state HBM reduction
  - Pillar 2: `E8-2Bit` and `E8-1p6bit` + 32-way `tANS` recurrent state compression (`>= 8.0x` vs
              FP32, `>= 4.0x` vs BF16, `>= 0.995` state cosine AND `>= 0.995` next-token readout
              cosine across DeltaNet trajectories, Qwen4 `H_v=32`, rectangular & full-rank Gaussian)
  - Pillar 3: `torch.library.custom_op` (`register_fake`) + `torch.compile(fullgraph=True)` (`0`
              graph breaks), `benchmark_deltanet_e8_kernel` roofline verifier, exhaustive
              fail-closed negative controls, AST `tl.int64` hygiene, zero `HELIX_*` tokens & strict LF.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.deltanet_e8_fused_recurrence_kernel import (
    BLACKWELL_DELTANET_SPECS,
    CompressedDeltaNetStateE8,
    DEFAULT_E8_STATE_STEP,
    DEFAULT_L2_EPS,
    QWEN4_DELTANET_D_K,
    QWEN4_DELTANET_D_V,
    QWEN4_DELTANET_GQA_GROUP,
    QWEN4_DELTANET_H_K,
    QWEN4_DELTANET_H_V,
    QWEN4_DELTANET_LAYERS,
    QWEN4_TOTAL_LAYERS,
    SUPPORTED_E8_STATE_MODES,
    VERSION,
    _pack_e8_points_d8_parity_u8,
    _unpack_d8_parity_u8_to_e8_points,
    benchmark_deltanet_e8_kernel,
    compress_deltanet_state_e8,
    decompress_deltanet_state_e8,
    estimate_deltanet_decode_hbm_traffic,
    reference_deltanet_decode_step,
    register_helix_deltanet_e8_ops,
    run_deltanet_sequence_decode,
    triton_fused_deltanet_decode_step,
)


def _generate_deltanet_state(
    l_layers: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    *,
    t_steps: int = 32,
    seed: int = 2200,
) -> torch.Tensor:
    """Roll out `t_steps` fused Gated-DeltaNet updates to produce a realistic `(L, H_v, D_v, D_k)` state."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    state = torch.zeros((l_layers, h_v, d_v, d_k), dtype=torch.float32)
    for _ in range(t_steps):
        q = torch.randn((l_layers, h_k, d_k), generator=gen, dtype=torch.float32)
        k = torch.randn((l_layers, h_k, d_k), generator=gen, dtype=torch.float32)
        v = torch.randn((l_layers, h_v, d_v), generator=gen, dtype=torch.float32)
        g = -torch.rand((l_layers, h_v), generator=gen, dtype=torch.float32) * 0.10 - 0.02
        beta = torch.rand((l_layers, h_v), generator=gen, dtype=torch.float32) * 0.7 + 0.2
        z = torch.randn((l_layers, h_v, d_v), generator=gen, dtype=torch.float32)
        _, state = triton_fused_deltanet_decode_step(q, k, v, g, beta, z, state)
    return state


def test_lazy_torch_and_triton_import() -> None:
    """Importing deltanet_e8_fused_recurrence_kernel & running roofline math must NOT import torch/triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.deltanet_e8_fused_recurrence_kernel as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "hbm = m.estimate_deltanet_decode_hbm_traffic(); "
        "assert hbm['kernel_launch_reduction_x'] == 6.0; "
        "assert hbm['state_hbm_reduction_ratio'] >= 3.0; "
        "assert hbm['intermediate_state_hbm_bytes_written'] == 0; "
        "assert 'torch' not in sys.modules, 'pure-Python roofline helper imported torch'; "
        "assert 'triton' not in sys.modules, 'pure-Python roofline helper imported triton'; "
        "print('LAZY_DELTANET_E8_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_DELTANET_E8_OK" in proc.stdout


def test_pillar1_single_step_qwen4_gqa_mqa_and_invariants() -> None:
    """Pillar 1: Single-step Qwen4 GQA/MQA parity `< 1e-4`, Householder invariants & HBM accounting."""
    gen = torch.Generator(device="cpu").manual_seed(2201)

    # 1. Exact Qwen4-35B-A3B GQA geometry: B=1, H_k=16, H_v=32, D_k=128, D_v=128 across tile sizes
    b, h_k, h_v, d_k, d_v = 1, QWEN4_DELTANET_H_K, QWEN4_DELTANET_H_V, QWEN4_DELTANET_D_K, QWEN4_DELTANET_D_V
    assert h_v == QWEN4_DELTANET_GQA_GROUP * h_k
    q = torch.randn((b, h_k, d_k), generator=gen, dtype=torch.float32)
    k = torch.randn((b, h_k, d_k), generator=gen, dtype=torch.float32)
    v = torch.randn((b, h_v, d_v), generator=gen, dtype=torch.float32)
    g = -torch.rand((b, h_v), generator=gen, dtype=torch.float32) * 0.2 - 0.01
    beta = torch.rand((b, h_v), generator=gen, dtype=torch.float32) * 1.5 + 0.1
    z = torch.randn((b, h_v, d_v), generator=gen, dtype=torch.float32)
    s0 = torch.randn((b, h_v, d_v, d_k), generator=gen, dtype=torch.float32) * 0.25

    ref_out, ref_s = reference_deltanet_decode_step(q, k, v, g, beta, z, s0)
    for blk_v in (16, 32, 64, 128):
        out, s_new, tel = triton_fused_deltanet_decode_step(
            q, k, v, g, beta, z, s0, block_v=blk_v, return_telemetry=True
        )
        out_err = float((out - ref_out).abs().max().item())
        s_err = float((s_new - ref_s).abs().max().item())
        assert out_err < 1e-4, f"block_v={blk_v} out_err={out_err}"
        assert s_err < 1e-4, f"block_v={blk_v} s_err={s_err}"
        assert tel["version"] == VERSION
        assert tel["kernel_launches"] == 1
        assert tel["unfused_kernel_launches"] == 6
        assert tel["kernel_launch_reduction_x"] == pytest.approx(6.0)
        assert tel["intermediate_state_hbm_bytes_written"] == 0
        assert tel["state_hbm_reduction_ratio"] >= 3.0
        assert tel["gqa_group"] == 2

    # 2. MHA (G=1), MQA (G=8), rectangular (D_k != D_v), and unbatched 2D inputs
    configs = [
        ("mha_g1", (2, 8, 8, 64, 64), False),
        ("mqa_g8", (2, 1, 8, 64, 64), False),
        ("rect_dk64_dv128", (2, 4, 8, 64, 128), False),
        ("rect_dk128_dv64", (2, 4, 8, 128, 64), False),
        ("unbatched_2d", (1, 4, 8, 64, 64), True),
    ]
    for label, (bc, hkc, hvc, dkc, dvc), unbatched in configs:
        qc = torch.randn((hkc, dkc) if unbatched else (bc, hkc, dkc), generator=gen)
        kc = torch.randn((hkc, dkc) if unbatched else (bc, hkc, dkc), generator=gen)
        vc = torch.randn((hvc, dvc) if unbatched else (bc, hvc, dvc), generator=gen)
        gc = -torch.rand((hvc,) if unbatched else (bc, hvc), generator=gen) * 0.15
        betac = torch.rand((hvc,) if unbatched else (bc, hvc), generator=gen) * 1.8
        zc = torch.randn((hvc, dvc) if unbatched else (bc, hvc, dvc), generator=gen)
        sc = torch.randn((hvc, dvc, dkc) if unbatched else (bc, hvc, dvc, dkc), generator=gen) * 0.2
        ro, rs = reference_deltanet_decode_step(qc, kc, vc, gc, betac, zc, sc, scale=dkc ** -0.5)
        fo, fs = triton_fused_deltanet_decode_step(qc, kc, vc, gc, betac, zc, sc, scale=dkc ** -0.5, block_v=24)
        assert fo.shape == ro.shape and fs.shape == rs.shape, label
        assert float((fo - ro).abs().max().item()) < 1e-4, label
        assert float((fs - rs).abs().max().item()) < 1e-4, label

    # 3. BF16 activations with FP32 state + FP64 exactness (< 1e-12)
    out_bf16, s_bf16 = triton_fused_deltanet_decode_step(
        q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), g, beta, z.to(torch.bfloat16), s0
    )
    ref_out_bf16, ref_s_bf16 = reference_deltanet_decode_step(
        q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), g, beta, z.to(torch.bfloat16), s0
    )
    assert out_bf16.dtype == torch.bfloat16 and s_bf16.dtype == torch.float32
    assert float((out_bf16.float() - ref_out_bf16.float()).abs().max().item()) < 1e-2
    assert float((s_bf16 - ref_s_bf16).abs().max().item()) < 1e-4

    out_64, s_64 = triton_fused_deltanet_decode_step(
        q.double(), k.double(), v.double(), g.double(), beta.double(), z.double(), s0.double(), block_v=24
    )
    ref_64, refs_64 = reference_deltanet_decode_step(
        q.double(), k.double(), v.double(), g.double(), beta.double(), z.double(), s0.double()
    )
    assert float((out_64 - ref_64).abs().max().item()) < 1e-12
    assert float((s_64 - refs_64).abs().max().item()) < 1e-12

    # 4. Mathematical boundary invariants:
    #    (a) Exact Householder reflection at g=0, beta=2, v=0 preserves ||S||_F!
    g_zero = torch.zeros_like(g)
    beta_two = torch.full_like(beta, 2.0)
    v_zero = torch.zeros_like(v)
    _, s_hh = triton_fused_deltanet_decode_step(q, k, v_zero, g_zero, beta_two, z, s0)
    norm_before = s0.norm(dim=(-2, -1))
    norm_after = s_hh.norm(dim=(-2, -1))
    assert float((norm_after - norm_before).abs().max().item()) < 1e-4

    #    (b) Pure decay at beta=0: S_new == exp(g) * S
    beta_zero = torch.zeros_like(beta)
    _, s_decay_only = triton_fused_deltanet_decode_step(q, k, v, g, beta_zero, z, s0)
    expected_decay = torch.exp(g).unsqueeze(-1).unsqueeze(-1) * s0
    assert float((s_decay_only - expected_decay).abs().max().item()) < 1e-6

    #    (c) Zero q/k vector safety (no NaN from L2-norm)
    out_zqk, s_zqk = triton_fused_deltanet_decode_step(
        torch.zeros_like(q), torch.zeros_like(k), v, g, beta, z, s0
    )
    assert bool(torch.isfinite(out_zqk).all().item())
    assert bool(torch.isfinite(s_zqk).all().item())
    assert float(out_zqk.abs().max().item()) == 0.0

    # 5. Exact Qwen4-35B-A3B 30-layer HBM & launch reduction accounting
    hbm = estimate_deltanet_decode_hbm_traffic()
    assert QWEN4_DELTANET_LAYERS == 30 and QWEN4_TOTAL_LAYERS == 40
    assert hbm["unfused_kernel_launches_all_layers"] == 180
    assert hbm["fused_kernel_launches_all_layers"] == 30
    assert hbm["kernel_launches_eliminated_all_layers"] == 150
    assert hbm["kernel_launch_reduction_x"] == pytest.approx(6.0)
    assert hbm["state_hbm_reduction_ratio"] == pytest.approx(3.0)
    assert hbm["eager_outer_state_hbm_reduction_ratio"] == pytest.approx(4.0)
    assert hbm["intermediate_state_hbm_bytes_written"] == 0
    assert hbm["state_bytes_all_layers"] == 30 * 32 * 128 * 128 * 4
    for hw_name in BLACKWELL_DELTANET_SPECS:
        proj = hbm["hardware_projections"][hw_name]
        assert proj["hbm_speedup_x"] >= 2.95
        assert proj["end_to_end_speedup_x"] >= 3.0


def test_pillar1_multistep_t32_rollout_parity() -> None:
    """Pillar 1: Multi-step T=32 autoregressive rollout parity `< 1e-4` (including Qwen4 H_k=16, H_v=32)."""
    gen = torch.Generator(device="cpu").manual_seed(2202)
    t_steps = 32

    # Case A: Batched B=2, H_k=4, H_v=8, D=64 over T=32 steps
    b, h_k, h_v, d = 2, 4, 8, 64
    q_seq = torch.randn((t_steps, b, h_k, d), generator=gen, dtype=torch.float32)
    k_seq = torch.randn((t_steps, b, h_k, d), generator=gen, dtype=torch.float32)
    v_seq = torch.randn((t_steps, b, h_v, d), generator=gen, dtype=torch.float32)
    g_seq = -torch.rand((t_steps, b, h_v), generator=gen, dtype=torch.float32) * 0.12 - 0.01
    beta_seq = torch.rand((t_steps, b, h_v), generator=gen, dtype=torch.float32) * 0.9 + 0.1
    z_seq = torch.randn((t_steps, b, h_v, d), generator=gen, dtype=torch.float32)
    s0 = torch.zeros((b, h_v, d, d), dtype=torch.float32)

    outs_f, s_f = run_deltanet_sequence_decode(
        q_seq, k_seq, v_seq, g_seq, beta_seq, z_seq, s0, block_v=16, use_reference=False
    )
    outs_r, s_r = run_deltanet_sequence_decode(
        q_seq, k_seq, v_seq, g_seq, beta_seq, z_seq, s0, use_reference=True
    )
    assert outs_f.shape == (t_steps, b, h_v, d)
    assert float((outs_f - outs_r).abs().max().item()) < 1e-4
    assert float((s_f - s_r).abs().max().item()) < 1e-4

    # Case B: Exact Qwen4-35B-A3B head config (B=1, H_k=16, H_v=32, D=128) over T=32 steps
    q_q4 = torch.randn((t_steps, 1, QWEN4_DELTANET_H_K, QWEN4_DELTANET_D_K), generator=gen)
    k_q4 = torch.randn((t_steps, 1, QWEN4_DELTANET_H_K, QWEN4_DELTANET_D_K), generator=gen)
    v_q4 = torch.randn((t_steps, 1, QWEN4_DELTANET_H_V, QWEN4_DELTANET_D_V), generator=gen)
    g_q4 = -torch.rand((t_steps, 1, QWEN4_DELTANET_H_V), generator=gen) * 0.10 - 0.01
    b_q4 = torch.rand((t_steps, 1, QWEN4_DELTANET_H_V), generator=gen) * 0.8 + 0.15
    z_q4 = torch.randn((t_steps, 1, QWEN4_DELTANET_H_V, QWEN4_DELTANET_D_V), generator=gen)
    s0_q4 = torch.zeros((1, QWEN4_DELTANET_H_V, QWEN4_DELTANET_D_V, QWEN4_DELTANET_D_K), dtype=torch.float32)

    outs_q4_f, s_q4_f = run_deltanet_sequence_decode(
        q_q4, k_q4, v_q4, g_q4, b_q4, z_q4, s0_q4, block_v=32, use_reference=False
    )
    outs_q4_r, s_q4_r = run_deltanet_sequence_decode(
        q_q4, k_q4, v_q4, g_q4, b_q4, z_q4, s0_q4, use_reference=True
    )
    assert float((outs_q4_f - outs_q4_r).abs().max().item()) < 1e-4
    assert float((s_q4_f - s_q4_r).abs().max().item()) < 1e-4


def test_pillar2_e8_recurrent_state_compressor_compression_and_readout() -> None:
    """Pillar 2: `>= 8x` FP32 (`>= 4x` BF16) state compression with `>= 0.995` state & readout cosine."""
    from qwen_learning.e8_lattice_compressor import is_valid_e8_point, quantize_e8

    gen = torch.Generator(device="cpu").manual_seed(2203)

    # 1. Bijective D8-parity packing exactness across 4,096 random E8 lattice points
    pts = quantize_e8(torch.randn((4096, 8), generator=gen, dtype=torch.float64) * 3.0, backend="pytorch")
    assert bool(is_valid_e8_point(pts).all().item())
    zz = _pack_e8_points_d8_parity_u8(pts)
    pts_rec = _unpack_d8_parity_u8_to_e8_points(zz)
    assert torch.equal(pts, pts_rec)

    # 2. Test both e8_2bit and e8_1p6bit across realistic DeltaNet states, Qwen4 H_v=32, rectangular & Gaussian
    test_cases: list[tuple[str, torch.Tensor, int]] = [
        ("deltanet_t32_l4_h8_d128", _generate_deltanet_state(4, 4, 8, 128, 128, t_steps=32, seed=2210), 4),
        ("qwen4_h32_l2_d128", _generate_deltanet_state(2, 16, 32, 128, 128, t_steps=32, seed=2211), 16),
        ("rect_l2_h8_dk64_dv128", _generate_deltanet_state(2, 4, 8, 64, 128, t_steps=32, seed=2212), 4),
        ("fullrank_gaussian_l4_h8_d128", torch.randn((4, 8, 128, 128), generator=gen, dtype=torch.float32), 4),
    ]

    for label, state, h_k in test_cases:
        l_dim, h_v, d_v, d_k = state.shape
        gqa = h_v // h_k
        q_next = torch.randn((l_dim, h_k, d_k), generator=gen, dtype=torch.float32)
        k_next = torch.randn((l_dim, h_k, d_k), generator=gen, dtype=torch.float32)
        v_next = torch.randn((l_dim, h_v, d_v), generator=gen, dtype=torch.float32)
        g_next = -torch.rand((l_dim, h_v), generator=gen, dtype=torch.float32) * 0.08 - 0.02
        b_next = torch.rand((l_dim, h_v), generator=gen, dtype=torch.float32) * 0.6 + 0.2
        z_next = torch.randn((l_dim, h_v, d_v), generator=gen, dtype=torch.float32)

        q_unit = F.normalize(q_next.repeat_interleave(gqa, dim=1), dim=-1)
        y_true = torch.einsum("lhvk,lhk->lhv", state, q_unit)
        step_out_true, _ = triton_fused_deltanet_decode_step(
            q_next, k_next, v_next, g_next, b_next, z_next, state
        )

        for mode in SUPPORTED_E8_STATE_MODES:
            comp = compress_deltanet_state_e8(state, mode=mode, step=DEFAULT_E8_STATE_STEP, seed=2026)
            assert isinstance(comp, CompressedDeltaNetStateE8)
            assert comp.compression_ratio_vs_fp32 >= 8.0, (
                f"{label}/{mode}: fp32 ratio {comp.compression_ratio_vs_fp32} < 8.0"
            )
            assert comp.compression_ratio_vs_bf16 >= 4.0, (
                f"{label}/{mode}: bf16 ratio {comp.compression_ratio_vs_bf16} < 4.0"
            )
            assert comp.effective_bits_per_elem <= 4.0

            rec = decompress_deltanet_state_e8(comp)
            assert rec.shape == state.shape and rec.dtype == torch.float32

            y_hat = torch.einsum("lhvk,lhk->lhv", rec, q_unit)
            step_out_hat, _ = triton_fused_deltanet_decode_step(
                q_next, k_next, v_next, g_next, b_next, z_next, rec
            )

            state_cos = float(F.cosine_similarity(state.reshape(-1), rec.reshape(-1), dim=0).item())
            readout_cos = float(F.cosine_similarity(y_true.reshape(-1), y_hat.reshape(-1), dim=0).item())
            step_cos = float(F.cosine_similarity(step_out_true.reshape(-1), step_out_hat.reshape(-1), dim=0).item())
            assert state_cos >= 0.995, f"{label}/{mode}: state_cos={state_cos:.6f} < 0.995"
            assert readout_cos >= 0.995, f"{label}/{mode}: readout_cos={readout_cos:.6f} < 0.995"
            assert step_cos >= 0.995, f"{label}/{mode}: next_step_cos={step_cos:.6f} < 0.995"

    # 3. All-zero head slice edge case: exact zero recovery, finite scales, no NaN
    zero_state = torch.zeros((2, 4, 64, 64), dtype=torch.float32)
    zero_state[0, 1] = torch.randn((64, 64), generator=gen) * 0.5
    comp_z = compress_deltanet_state_e8(zero_state, mode="e8_1p6bit")
    rec_z = decompress_deltanet_state_e8(comp_z)
    assert bool(torch.isfinite(rec_z).all().item())
    assert float(rec_z[0, 0].abs().max().item()) == 0.0
    assert float(rec_z[1].abs().max().item()) == 0.0


def test_pillar3_custom_op_fake_tensor_and_fullgraph_compile() -> None:
    """Pillar 3: `torch.ops.helix_deltanet_e8.fused_deltanet_decode_step` + `0` graph breaks."""
    ops = register_helix_deltanet_e8_ops()
    ops_again = register_helix_deltanet_e8_ops()
    assert "fused_deltanet_decode_step" in ops
    assert ops["fused_deltanet_decode_step"] is ops_again["fused_deltanet_decode_step"]
    assert hasattr(torch.ops, "helix_deltanet_e8")
    assert hasattr(torch.ops.helix_deltanet_e8, "fused_deltanet_decode_step")

    gen = torch.Generator(device="cpu").manual_seed(2204)
    b, h_k, h_v, d_k, d_v = 2, 4, 8, 64, 64

    # 1. FakeTensorMode verification (3D FP32, 3D BF16+FP32 state, and 2D unbatched)
    with FakeTensorMode():
        fq3 = torch.empty((b, h_k, d_k), dtype=torch.float32)
        fk3 = torch.empty((b, h_k, d_k), dtype=torch.float32)
        fv3 = torch.empty((b, h_v, d_v), dtype=torch.float32)
        fg2 = torch.empty((b, h_v), dtype=torch.float32)
        fb2 = torch.empty((b, h_v), dtype=torch.float32)
        fz3 = torch.empty((b, h_v, d_v), dtype=torch.float32)
        fs4 = torch.empty((b, h_v, d_v, d_k), dtype=torch.float32)

        fout3, fns4 = torch.ops.helix_deltanet_e8.fused_deltanet_decode_step(
            fq3, fk3, fv3, fg2, fb2, fz3, fs4, DEFAULT_L2_EPS, 1.0
        )
        assert tuple(fout3.shape) == (b, h_v, d_v) and fout3.dtype == torch.float32
        assert tuple(fns4.shape) == (b, h_v, d_v, d_k) and fns4.dtype == torch.float32

        fq_bf = torch.empty((h_k, d_k), dtype=torch.bfloat16)
        fk_bf = torch.empty((h_k, d_k), dtype=torch.bfloat16)
        fv_bf = torch.empty((h_v, d_v), dtype=torch.bfloat16)
        fg_1d = torch.empty((h_v,), dtype=torch.float32)
        fb_1d = torch.empty((h_v,), dtype=torch.float32)
        fz_bf = torch.empty((h_v, d_v), dtype=torch.bfloat16)
        fs_3d = torch.empty((h_v, d_v, d_k), dtype=torch.float32)

        fout_bf, fns_3d = torch.ops.helix_deltanet_e8.fused_deltanet_decode_step(
            fq_bf, fk_bf, fv_bf, fg_1d, fb_1d, fz_bf, fs_3d, DEFAULT_L2_EPS, 1.0
        )
        assert tuple(fout_bf.shape) == (h_v, d_v) and fout_bf.dtype == torch.bfloat16
        assert tuple(fns_3d.shape) == (h_v, d_v, d_k) and fns_3d.dtype == torch.float32

    # 2. torch._dynamo.explain (0 graph breaks) + torch.compile(fullgraph=True) parity
    q = torch.randn((b, h_k, d_k), generator=gen, dtype=torch.float32)
    k = torch.randn((b, h_k, d_k), generator=gen, dtype=torch.float32)
    v = torch.randn((b, h_v, d_v), generator=gen, dtype=torch.float32)
    g = -torch.rand((b, h_v), generator=gen, dtype=torch.float32) * 0.15 - 0.01
    beta = torch.rand((b, h_v), generator=gen, dtype=torch.float32) * 1.4 + 0.1
    z = torch.randn((b, h_v, d_v), generator=gen, dtype=torch.float32)
    s0 = torch.randn((b, h_v, d_v, d_k), generator=gen, dtype=torch.float32) * 0.2

    def _single_step(qi, ki, vi, gi, bi, zi, si):
        return torch.ops.helix_deltanet_e8.fused_deltanet_decode_step(
            qi, ki, vi, gi, bi, zi, si, DEFAULT_L2_EPS, 1.0
        )

    exp1 = torch._dynamo.explain(_single_step)(q, k, v, g, beta, z, s0)
    assert exp1.graph_break_count == 0, f"Single-step graph breaks: {exp1.break_reasons}"

    compiled_single = torch.compile(_single_step, fullgraph=True, backend="eager")
    out_c, s_c = compiled_single(q, k, v, g, beta, z, s0)
    out_ref, s_ref = reference_deltanet_decode_step(q, k, v, g, beta, z, s0)
    assert float((out_c - out_ref).abs().max().item()) < 1e-4
    assert float((s_c - s_ref).abs().max().item()) < 1e-4

    # 3. Unrolled 4-step recurrent decode graph compiles cleanly with 0 graph breaks
    def _four_steps(qs, ks, vs, gs, bs, zs, s_init):
        st = s_init
        outs = []
        for idx in range(4):
            o_t, st = torch.ops.helix_deltanet_e8.fused_deltanet_decode_step(
                qs[idx], ks[idx], vs[idx], gs[idx], bs[idx], zs[idx], st, DEFAULT_L2_EPS, 1.0
            )
            outs.append(o_t)
        return torch.stack(outs, dim=0), st

    qs4 = torch.randn((4, b, h_k, d_k), generator=gen)
    ks4 = torch.randn((4, b, h_k, d_k), generator=gen)
    vs4 = torch.randn((4, b, h_v, d_v), generator=gen)
    gs4 = -torch.rand((4, b, h_v), generator=gen) * 0.1 - 0.01
    bs4 = torch.rand((4, b, h_v), generator=gen) * 0.9 + 0.1
    zs4 = torch.randn((4, b, h_v, d_v), generator=gen)

    exp4 = torch._dynamo.explain(_four_steps)(qs4, ks4, vs4, gs4, bs4, zs4, s0)
    assert exp4.graph_break_count == 0, f"4-step graph breaks: {exp4.break_reasons}"
    compiled_4 = torch.compile(_four_steps, fullgraph=True, backend="eager")
    o4_c, s4_c = compiled_4(qs4, ks4, vs4, gs4, bs4, zs4, s0)
    o4_r, s4_r = run_deltanet_sequence_decode(qs4, ks4, vs4, gs4, bs4, zs4, s0, use_reference=True)
    assert float((o4_c - o4_r).abs().max().item()) < 1e-4
    assert float((s4_c - s4_r).abs().max().item()) < 1e-4


def test_pillar3_benchmark_roofline_verifier() -> None:
    """Pillar 3: End-to-end `benchmark_deltanet_e8_kernel` passes every target threshold."""
    report = benchmark_deltanet_e8_kernel(seed=2026, device="cpu")
    assert report["ok"] is True
    assert report["version"] == VERSION

    p1 = report["pillar1_fused_deltanet_decode"]
    assert p1["qwen4_single_step_out_max_abs_err"] < 1e-4
    assert p1["qwen4_single_step_state_max_abs_err"] < 1e-4
    assert p1["multistep_t32_out_max_abs_err"] < 1e-4
    assert p1["multistep_t32_state_max_abs_err"] < 1e-4
    assert p1["qwen4_30layer_hbm"]["kernel_launch_reduction_x"] == pytest.approx(6.0)
    assert p1["qwen4_30layer_hbm"]["state_hbm_reduction_ratio"] >= 3.0
    assert p1["qwen4_30layer_hbm"]["intermediate_state_hbm_bytes_written"] == 0

    p2 = report["pillar2_e8_state_compressor"]
    for mode in SUPPORTED_E8_STATE_MODES:
        assert mode in p2
        assert p2[mode]["compression_ratio_vs_fp32"] >= 8.0
        assert p2[mode]["compression_ratio_vs_bf16"] >= 4.0
        assert p2[mode]["state_cosine"] >= 0.995
        assert p2[mode]["readout_cosine"] >= 0.995
        assert p2[mode]["next_step_gated_cosine"] >= 0.995

    p3 = report["pillar3_fullgraph_custom_op"]
    assert p3["op_name"] == "torch.ops.helix_deltanet_e8.fused_deltanet_decode_step"
    assert p3["graph_breaks"] == 0
    assert p3["compile_out_max_abs_err"] < 1e-4
    assert p3["compile_state_max_abs_err"] < 1e-4

    assert all(report["negative_controls"].values())


def test_fail_closed_negative_controls_and_static_hygiene() -> None:
    """Exhaustive fail-closed guards (NaN/Inf, g>0, beta<0/beta>2, GQA/shape, E8 scales) + AST & LF."""
    gen = torch.Generator(device="cpu").manual_seed(2205)
    b, h_k, h_v, d_k, d_v = 1, 4, 8, 32, 32
    q = torch.randn((b, h_k, d_k), generator=gen)
    k = torch.randn((b, h_k, d_k), generator=gen)
    v = torch.randn((b, h_v, d_v), generator=gen)
    g = -torch.rand((b, h_v), generator=gen) * 0.1 - 0.01
    beta = torch.rand((b, h_v), generator=gen) * 1.2 + 0.1
    z = torch.randn((b, h_v, d_v), generator=gen)
    state = torch.randn((b, h_v, d_v, d_k), generator=gen) * 0.2

    # 1. NaN / Inf in every input tensor rejected cleanly
    for idx, name in enumerate(("q", "k", "v", "g", "beta", "z", "state")):
        args = [q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), z.clone(), state.clone()]
        args[idx].view(-1)[0] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            triton_fused_deltanet_decode_step(*args)

        args_inf = [q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(), z.clone(), state.clone()]
        args_inf[idx].view(-1)[0] = float("inf")
        with pytest.raises(ValueError, match="non-finite"):
            triton_fused_deltanet_decode_step(*args_inf)

    # 2. Unstable positive decay g > 0 rejected cleanly
    g_pos = g.clone()
    g_pos[0, 3] = 1e-4
    with pytest.raises(ValueError, match="g > 0"):
        triton_fused_deltanet_decode_step(q, k, v, g_pos, beta, z, state)

    # 3. Unstable beta < 0 and beta > 2 rejected cleanly
    b_neg = beta.clone()
    b_neg[0, 2] = -1e-4
    with pytest.raises(ValueError, match="beta < 0"):
        triton_fused_deltanet_decode_step(q, k, v, g, b_neg, z, state)

    b_gt2 = beta.clone()
    b_gt2[0, 1] = 2.0001
    with pytest.raises(ValueError, match="beta > 2"):
        triton_fused_deltanet_decode_step(q, k, v, g, b_gt2, z, state)

    # 4. Invalid eps, scale, GQA grouping, and shape mismatches
    with pytest.raises(ValueError, match="eps"):
        triton_fused_deltanet_decode_step(q, k, v, g, beta, z, state, eps=0.0)
    with pytest.raises(ValueError, match="scale"):
        triton_fused_deltanet_decode_step(q, k, v, g, beta, z, state, scale=float("nan"))
    with pytest.raises(ValueError, match="GQA"):
        triton_fused_deltanet_decode_step(
            q[:, :3, :], k[:, :3, :], v[:, :5, :], g[:, :5], beta[:, :5], z[:, :5, :], state[:, :5, :, :]
        )
    with pytest.raises(ValueError, match="state shape"):
        triton_fused_deltanet_decode_step(
            q, k, v, g, beta, z, torch.zeros((b, h_v, d_v, d_k + 8))
        )

    # 5. Pillar 2 E8 compressor & decompressor fail-closed checks
    st4 = torch.randn((2, 4, 32, 32), generator=gen)
    with pytest.raises(ValueError, match="4D"):
        compress_deltanet_state_e8(torch.randn((4, 32, 32), generator=gen))
    with pytest.raises(ValueError, match="empty"):
        compress_deltanet_state_e8(torch.empty((0, 4, 32, 32)))
    with pytest.raises(ValueError, match="Unsupported mode"):
        compress_deltanet_state_e8(st4, mode="e8_bogus")
    with pytest.raises(ValueError, match="step"):
        compress_deltanet_state_e8(st4, step=0.0)

    st_nan = st4.clone()
    st_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        compress_deltanet_state_e8(st_nan)

    comp = compress_deltanet_state_e8(st4, mode="e8_2bit")
    bad_scales_neg = comp.head_scales.clone()
    bad_scales_neg[0] = -0.5
    with pytest.raises(ValueError, match="negative"):
        decompress_deltanet_state_e8(
            CompressedDeltaNetStateE8(
                mode=comp.mode,
                modulus=comp.modulus,
                orig_shape=comp.orig_shape,
                padded_shape=comp.padded_shape,
                fwht_block_d1=comp.fwht_block_d1,
                fwht_block_d2=comp.fwht_block_d2,
                hadamard_seed=comp.hadamard_seed,
                step=comp.step,
                base_voronoi_codes=comp.base_voronoi_codes,
                base_trit_count=comp.base_trit_count,
                quotient_tans_stream=comp.quotient_tans_stream,
                head_scales=bad_scales_neg,
                orig_dtype=comp.orig_dtype,
            )
        )

    # 6. Static AST hygiene: @triton.jit uses tl.int64, zero HELIX_* tokens, strict LF
    repo = Path(__file__).resolve().parents[1]
    mod_path = repo / "qwen_learning" / "deltanet_e8_fused_recurrence_kernel.py"
    test_path = Path(__file__).resolve()
    mod_src = mod_path.read_text(encoding="utf-8")

    tree = ast.parse(mod_src)
    jit_funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    jit_funcs[node.name] = node
    assert "_triton_fused_deltanet_decode_step_impl" in jit_funcs
    ksrc = ast.get_source_segment(mod_src, jit_funcs["_triton_fused_deltanet_decode_step_impl"]) or ""
    assert "tl.int64" in ksrc, "Triton kernel must enforce int64 pointer indexing"

    assert re.findall(r"HELIX_[A-Z0-9_]+", mod_src) == []

    for path in (mod_path, test_path):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.name} contains CR bytes (must be strict LF)"
        assert raw.endswith(b"\n"), f"{path.name} must end with trailing LF"
