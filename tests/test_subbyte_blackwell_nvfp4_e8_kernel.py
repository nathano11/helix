"""Rigorous CPU-verified pytest suite for Wave 13C: Blackwell Native NVFP4/E8 Grouped-MoE Kernel.

Covers all 4 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check
  - Pillar 1: Register-Butterfly FWHT involution (`< 1e-6` FP32) across D in {8, 16, 32, 64, 128}
  - Pillar 2: Fused RMSNorm + FWHT + NVFP4 (E2M1 + E4M3) round-trip, cosine >= 0.992, 4.5 b/elem, >=4x HBM cut
  - Pillar 3: Persistent Single-Launch Grouped-MoE NVFP4 x E8 GEMM parity (< 1e-4), 0 padding, 1 launch
  - Pillar 4: FakeTensorMode + torch.compile(fullgraph=True) 0 graph breaks + roofline verifier + negative controls
  - Strict LF (zero CR bytes) check
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.subbyte_blackwell_nvfp4_e8_kernel import (
    E2M1_POS_LEVELS,
    E8GroupedMoEWeights,
    FWHT_SUPPORTED_BLOCK_SIZES,
    NVFP4_BITS_PER_ELEM,
    benchmark_blackwell_nvfp4_e8_roofline,
    estimate_fused_rmsnorm_fwht_nvfp4_hbm_traffic,
    estimate_grouped_moe_nvfp4_e8_traffic,
    pack_e8_grouped_moe_weights,
    pack_nvfp4_e2m1_e4m3,
    pack_routed_moe_tokens,
    reference_fwht_matrix,
    reference_grouped_moe_nvfp4_e8_gemm,
    reference_rmsnorm_fwht_nvfp4,
    register_helix_nvfp4_e8_ops,
    triton_fused_rmsnorm_fwht_nvfp4,
    triton_grouped_moe_nvfp4_e8_gemm,
    triton_register_butterfly_fwht,
    unpack_nvfp4_e2m1_e4m3,
)


def test_lazy_torch_and_triton_import() -> None:
    """Importing subbyte_blackwell_nvfp4_e8_kernel must NOT eagerly import torch or triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.subbyte_blackwell_nvfp4_e8_kernel as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "assert m.FWHT_SUPPORTED_BLOCK_SIZES == (8, 16, 32, 64, 128); "
        "assert m.NVFP4_BITS_PER_ELEM == 4.5; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_pillar1_register_butterfly_fwht_involution_and_parity() -> None:
    """Pillar 1: FWHT is an exact orthogonal involution (<1e-6 FP32) for all D in {8, 16, 32, 64, 128}."""
    g = torch.Generator().manual_seed(1301)
    for bs in FWHT_SUPPORTED_BLOCK_SIZES:
        # 3D (B, T, D_total) input with multiple blocks along last dim
        x = torch.randn((3, 5, bs * 2), generator=g, dtype=torch.float32)
        y1 = triton_register_butterfly_fwht(x, block_size=bs, normalized=True)
        y2 = triton_register_butterfly_fwht(y1, block_size=bs, normalized=True)

        inv_err = float((y2 - x).abs().max().item())
        assert inv_err < 1e-6, f"FWHT involution err={inv_err} for block_size={bs}"

        # L2 norm preservation (orthogonal transform)
        norm_diff = float((y1.norm(dim=-1) - x.norm(dim=-1)).abs().max().item())
        assert norm_diff < 1e-5, f"FWHT norm drift={norm_diff} for block_size={bs}"

        # Exact parity against explicit Sylvester Hadamard matrix
        h_mat = reference_fwht_matrix(bs, normalized=True, dtype=torch.float32)
        y_ref = (x.reshape(-1, bs) @ h_mat.t()).reshape_as(x)
        mat_err = float((y1 - y_ref).abs().max().item())
        assert mat_err < 1e-5, f"FWHT matrix parity err={mat_err} for block_size={bs}"

    # Unnormalized mode: FWHT_unnorm(FWHT_unnorm(x)) == D * x
    x_u = torch.randn((4, 32), generator=g, dtype=torch.float32)
    u2 = triton_register_butterfly_fwht(
        triton_register_butterfly_fwht(x_u, block_size=32, normalized=False),
        block_size=32,
        normalized=False,
    )
    assert float((u2 - 32.0 * x_u).abs().max().item()) < 1e-4


def test_pillar2_nvfp4_roundtrip_and_fused_rmsnorm_fwht_epilogue() -> None:
    """Pillar 2: NVFP4 exact levels, cosine >= 0.992, 4.5 b/elem, zero BF16 intermediate writes."""
    # 1. Exact round-trip of all 16 representable E2M1 levels +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}
    levels = torch.tensor(
        list(E2M1_POS_LEVELS) + [-v for v in E2M1_POS_LEVELS],
        dtype=torch.float32,
    ).reshape(1, 16)
    p_levels = pack_nvfp4_e2m1_e4m3(levels)
    u_levels = unpack_nvfp4_e2m1_e4m3(p_levels)
    assert float((u_levels - levels).abs().max().item()) < 1e-6
    assert abs(p_levels.bits_per_elem - NVFP4_BITS_PER_ELEM) < 1e-9

    # 2. All-zeros edge case (must not produce NaN/Inf)
    zeros = torch.zeros((4, 64), dtype=torch.float32)
    p_zero = pack_nvfp4_e2m1_e4m3(zeros)
    u_zero = p_zero.dequantize()
    assert torch.isfinite(u_zero).all()
    assert float(u_zero.abs().max().item()) == 0.0

    # 3. Fused RMSNorm + FWHT + NVFP4 epilogue vs 3-step reference (including outlier channel!)
    g = torch.Generator().manual_seed(1302)
    x = torch.randn((2, 16, 256), generator=g, dtype=torch.float32)
    # Inject strong channel outlier to verify FWHT rotation spreads energy for high NVFP4 cosine
    x[..., 7] *= 12.0
    w_rms = 1.0 + 0.15 * torch.randn((256,), generator=g, dtype=torch.float32)

    rot_ref, packed_ref = reference_rmsnorm_fwht_nvfp4(x, w_rms, eps=1e-6, fwht_block_size=64)
    packed_fused = triton_fused_rmsnorm_fwht_nvfp4(x, w_rms, eps=1e-6, fwht_block_size=64)
    deq_fused = packed_fused.dequantize(dtype=torch.float32)

    assert torch.equal(packed_fused.packed_u8, packed_ref.packed_u8)
    assert torch.equal(packed_fused.block_scales_u8, packed_ref.block_scales_u8)
    assert float((packed_fused.tensor_scale - packed_ref.tensor_scale).abs().max().item()) < 1e-7
    assert abs(packed_fused.bits_per_elem - 4.5) < 1e-9

    cos = float(F.cosine_similarity(rot_ref.reshape(1, -1), deq_fused.reshape(1, -1)).item())
    assert cos >= 0.992, f"NVFP4 fused epilogue cosine={cos:.6f} < 0.992"

    # 4. HBM traffic accounting: zero intermediate BF16 writes & >= 4x reduction
    hbm = estimate_fused_rmsnorm_fwht_nvfp4_hbm_traffic(batch_tokens=64, hidden_dim=4096, dtype_bytes=2)
    assert hbm["intermediate_bf16_hbm_bytes_written"] == 0
    assert hbm["bits_per_elem"] == 4.5
    assert hbm["activation_hbm_reduction_ratio"] >= 4.0
    assert hbm["kernel_launches_eliminated"] == 2


def test_pillar3_persistent_grouped_moe_nvfp4_e8_gemm_parity_and_launches() -> None:
    """Pillar 3: Single-launch Grouped-MoE NVFP4 x E8 achieves <1e-4 parity, 0 padding, 1 launch."""
    g = torch.Generator().manual_seed(1303)
    num_experts, m_tokens, k_in, n_out = 8, 73, 128, 96  # prime m_tokens for tail tiles

    x_raw = torch.randn((m_tokens, k_in), generator=g, dtype=torch.float32)
    w_rms = torch.ones((k_in,), dtype=torch.float32)
    x_nvfp4 = triton_fused_rmsnorm_fwht_nvfp4(x_raw, w_rms, eps=1e-6, fwht_block_size=64)

    # Skewed routing with 2 empty experts (experts 3 and 7 get 0 tokens)
    active_pool = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.long)
    idx_sel = torch.randint(0, len(active_pool), (m_tokens,), generator=g)
    expert_ids = active_pool[idx_sel]

    # Verify prefix-sum token scheduler has 0 padding waste
    sched = pack_routed_moe_tokens(expert_ids, num_experts=num_experts, out_features=n_out)
    assert sched.padded_tokens == 0
    assert sched.total_tokens == m_tokens
    assert sched.active_experts == 6
    assert int(sched.expert_offsets[0].item()) == 0
    assert int(sched.expert_offsets[-1].item()) == m_tokens
    assert int(sched.expert_counts[3].item()) == 0
    assert int(sched.expert_counts[7].item()) == 0
    # Verify perm & inv_perm are exact inverses
    assert torch.equal(sched.perm[sched.inv_perm], torch.arange(m_tokens))

    w_experts = pack_e8_grouped_moe_weights(
        torch.randn((num_experts, n_out, k_in), generator=g, dtype=torch.float32) * 0.25
    )
    out, tel = triton_grouped_moe_nvfp4_e8_gemm(
        x_nvfp4, expert_ids, w_experts, block_m=16, block_n=32, return_telemetry=True
    )
    ref = reference_grouped_moe_nvfp4_e8_gemm(x_nvfp4, expert_ids, w_experts)

    err = float((out - ref).abs().max().item())
    assert err < 1e-4, f"Grouped-MoE NVFP4 x E8 max_abs_err={err}"
    assert tel["persistent_launches"] == 1
    assert tel["naive_per_expert_launches"] == 6
    assert tel["kernel_launches_eliminated"] == 5
    assert tel["padded_tokens"] == 0
    assert tel["padding_waste_ratio"] == 0.0
    assert tel["activation_in_hbm_reduction_ratio"] > 3.5
    assert tel["weight_hbm_reduction_ratio"] > 5.0

    # Large-scale MoE traffic check
    big_tel = estimate_grouped_moe_nvfp4_e8_traffic(
        total_tokens=128, active_experts=8, total_experts=64, in_features=4096, out_features=14336
    )
    assert big_tel["persistent_launches"] == 1
    assert big_tel["kernel_launches_eliminated"] == 7
    assert big_tel["total_hbm_reduction_ratio"] > 8.0


def test_pillar4_custom_ops_fake_tensor_compile_fullgraph_and_gradcheck() -> None:
    """Pillar 4: FakeTensorMode + torch.compile(fullgraph=True) 0 graph breaks + FWHT gradcheck."""
    ops = register_helix_nvfp4_e8_ops()
    assert "register_butterfly_fwht" in ops
    assert "fused_rmsnorm_fwht_nvfp4" in ops
    assert "grouped_moe_nvfp4_e8_gemm" in ops

    g = torch.Generator().manual_seed(1304)
    m, k, n, e = 16, 64, 48, 4

    # 1. FakeTensorMode meta-kernel verification for all 3 ops
    with FakeTensorMode():
        fx = torch.empty((m, k), dtype=torch.float32)
        fw = torch.empty((k,), dtype=torch.float32)
        f_fwht = ops["register_butterfly_fwht"](fx, 32, True)
        assert tuple(f_fwht.shape) == (m, k)

        f_pack, f_sc, f_ts = ops["fused_rmsnorm_fwht_nvfp4"](fx, fw, 1e-6, 32)
        assert tuple(f_pack.shape) == (m, k // 2) and f_pack.dtype == torch.uint8
        assert tuple(f_sc.shape) == (m, k // 16) and f_sc.dtype == torch.uint8
        assert tuple(f_ts.shape) == (1,) and f_ts.dtype == torch.float32

        f_out = ops["grouped_moe_nvfp4_e8_gemm"](
            f_pack,
            f_sc,
            f_ts,
            torch.zeros((m,), dtype=torch.long),
            torch.zeros((e, n, k // 8), dtype=torch.uint8),
            torch.ones((e, n), dtype=torch.float32),
            torch.zeros((256, 8), dtype=torch.float32),
        )
        assert tuple(f_out.shape) == (m, n) and f_out.dtype == torch.float32

    # 2. torch.compile(fullgraph=True) end-to-end with 0 graph breaks
    x = torch.randn((m, k), generator=g, dtype=torch.float32)
    w_rms = torch.ones((k,), dtype=torch.float32)
    expert_ids = torch.randint(0, e, (m,), generator=g, dtype=torch.long)
    w_exp = pack_e8_grouped_moe_weights(torch.randn((e, n, k), generator=g) * 0.2)

    def _e2e_fn(x_in, w_g, eids, w_c, w_s, cb):
        x_rot = ops["register_butterfly_fwht"](x_in, 32, True)
        p_u8, sc_u8, t_s = ops["fused_rmsnorm_fwht_nvfp4"](x_rot, w_g, 1e-6, 32)
        return ops["grouped_moe_nvfp4_e8_gemm"](p_u8, sc_u8, t_s, eids, w_c, w_s, cb)

    compiled_e2e = torch.compile(_e2e_fn, fullgraph=True, backend="eager")
    y_comp = compiled_e2e(x, w_rms, expert_ids, w_exp.codes_u8, w_exp.scales, w_exp.codebook)
    y_eager = _e2e_fn(x, w_rms, expert_ids, w_exp.codes_u8, w_exp.scales, w_exp.codebook)
    assert float((y_comp - y_eager).abs().max().item()) < 1e-6

    # 3. Exact finite-difference gradcheck on register_butterfly_fwht custom op
    x_gc = torch.randn((2, 16), generator=g, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: ops["register_butterfly_fwht"](t, 16, True),
        (x_gc,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_roofline_verifier_and_negative_controls() -> None:
    """End-to-end roofline verifier passes and all fail-closed negative controls trigger ValueError."""
    report = benchmark_blackwell_nvfp4_e8_roofline(seed=2026, device="cpu")
    assert report["ok"] is True
    assert report["pillar1_register_butterfly_fwht"]["involution_max_abs_err"] < 1e-6
    assert report["pillar2_fused_rmsnorm_fwht_nvfp4"]["packed_code_mismatches"] == 0
    assert report["pillar2_fused_rmsnorm_fwht_nvfp4"]["block_scale_mismatches"] == 0
    assert report["pillar2_fused_rmsnorm_fwht_nvfp4"]["cosine_similarity"] >= 0.992
    assert report["pillar2_fused_rmsnorm_fwht_nvfp4"]["activation_hbm_reduction_ratio"] >= 4.0
    assert report["pillar2_fused_rmsnorm_fwht_nvfp4"]["intermediate_bf16_hbm_bytes_written"] == 0
    assert report["pillar3_grouped_moe_nvfp4_e8"]["max_abs_err"] < 1e-4
    assert report["pillar3_grouped_moe_nvfp4_e8"]["persistent_launches"] == 1
    assert report["pillar3_grouped_moe_nvfp4_e8"]["padded_tokens"] == 0
    assert report["pillar4_fullgraph_and_roofline"]["graph_breaks"] == 0
    assert all(report["negative_controls"].values())

    # Additional negative controls: invalid dims, eps <= 0, invalid block_size, NaN/Inf
    x_ok = torch.randn((4, 32))
    w_ok = torch.ones((32,))
    with pytest.raises(ValueError, match="Unsupported FWHT block_size"):
        triton_register_butterfly_fwht(x_ok, block_size=256)
    with pytest.raises(ValueError, match="positive multiple"):
        triton_register_butterfly_fwht(torch.randn((4, 20)), block_size=16)
    with pytest.raises(ValueError, match="eps"):
        triton_fused_rmsnorm_fwht_nvfp4(x_ok, w_ok, eps=0.0, fwht_block_size=16)
    with pytest.raises(ValueError, match="positive multiple of 16"):
        pack_nvfp4_e2m1_e4m3(torch.randn((2, 24)))

    # Negative expert_id
    p_ok = pack_nvfp4_e2m1_e4m3(x_ok)
    w_e = pack_e8_grouped_moe_weights(torch.randn((2, 16, 32)) * 0.2)
    with pytest.raises(ValueError, match="out of range"):
        triton_grouped_moe_nvfp4_e8_gemm(p_ok, torch.tensor([0, -1, 0, 1]), w_e)

    # Corrupted NaN scale in E8GroupedMoEWeights
    bad_s = w_e.scales.clone()
    bad_s[1, 0] = float("nan")
    w_bad = E8GroupedMoEWeights(
        w_e.codes_u8, bad_s, w_e.codebook, w_e.num_experts, w_e.out_features, w_e.in_features
    )
    with pytest.raises(ValueError, match="non-finite"):
        triton_grouped_moe_nvfp4_e8_gemm(p_ok, torch.tensor([0, 1, 0, 1]), w_bad)


def test_lf_line_endings_in_wave13c_files() -> None:
    """All Wave 13C files must use strict LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/subbyte_blackwell_nvfp4_e8_kernel.py",
        "tests/test_subbyte_blackwell_nvfp4_e8_kernel.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
