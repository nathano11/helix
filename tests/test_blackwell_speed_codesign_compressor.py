"""CPU Proof Tests for Wave 36A: Blackwell Compression-Time Inference Speed Co-Design.

Verifies all 4 pillars of `qwen_learning.blackwell_speed_codesign_compressor`:
  1. Exact mathematical weight folding (`fold_rmsnorm_into_linear`, `fold_orthogonal_rotation_pair`,
     `fold_swiglu_residual_rotation`, `balance_swiglu_quantization_gauge`) with `max_abs_err < 1e-5`.
  2. Direct hardware-native Blackwell NVFP4 (`4.5 bpw`, `>= 0.994` OOS cosine) & FP8 E4M3
     (`8.0 bpw`, `>= 0.999` OOS cosine) with ZERO E8 Voronoi / tANS / SVD / boot re-quantization,
     exact `_unpack_zero_svd_nvfp4_f32` layout parity, and silicon blueprints for RTX 5090
     (`sm_120a <= 24 GiB`) & DGX Spark (`sm_121a <= 34 GiB, <= 75 C`).
  3. Blackwell Hardware 2:4 Structured Sparsity (`tcgen05.mma.sp`) with exact 2/4 zeros in every
     4-group, Hessian OBC/SparseGPT recovery strictly beating naive magnitude 2:4 on OOS MSE,
     bit-exact `(values_half, metadata_2bit)` packing, and fail-closed OOS cosine gate (`>= 0.995`).
  4. Spectral Co-Activation L2-Cache Expert Ordering cutting mean co-routed expert address span
     by `>= 30%` with `0.0` (`< 1e-6`) exact MoE output error, `+0 B`, `0` runtime ops.
  5. Strict engineering hygiene: lazy `torch`/`numpy` import verified in a fresh subprocess,
     strict LF (`CR=0`), and zero unregistered settings tokens.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from qwen_learning import blackwell_speed_codesign_compressor as bsc
from qwen_learning.qwen4_e8_native_runtime import _unpack_zero_svd_nvfp4_f32

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_speed_codesign_compressor.py"
TEST_PATH = Path(__file__).resolve()


def _rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6, unit_offset: bool = True) -> torch.Tensor:
    xf = x.to(torch.float64)
    wf = weight.to(torch.float64)
    inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + float(eps))
    gamma = (1.0 + wf) if unit_offset else wf
    return (xf * inv_rms * gamma).to(x.dtype)


def _swiglu_moe_forward(
    x: torch.Tensor,
    router_w: torch.Tensor,
    gate_st: torch.Tensor,
    up_st: torch.Tensor,
    down_st: torch.Tensor,
    *,
    top_k: int = 8,
    router_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference Top-K SwiGLU MoE forward pass in FP32."""
    xf = x.to(torch.float32)
    logits = F.linear(xf, router_w.to(torch.float32), router_b.to(torch.float32) if router_b is not None else None)
    top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
    top_probs = torch.softmax(top_vals, dim=-1)
    out = torch.zeros_like(xf)
    for t in range(int(xf.shape[0])):
        xt = xf[t : t + 1]
        for slot in range(top_k):
            eid = int(top_idx[t, slot].item())
            prob = top_probs[t, slot]
            g = F.linear(xt, gate_st[eid].to(torch.float32))
            u = F.linear(xt, up_st[eid].to(torch.float32))
            h = F.silu(g) * u
            y = F.linear(h, down_st[eid].to(torch.float32))
            out[t : t + 1] += prob * y
    return out


# =============================================================================
# 0. Hygiene, Lazy Imports, LF Line Endings & Silicon Blueprints
# =============================================================================


class TestHygieneAndBlueprints:
    def test_lazy_torch_and_numpy_import_in_fresh_subprocess(self) -> None:
        import ast

        # 1) Fresh subprocess: importing our module & estimating blueprints MUST NOT import torch!
        code = (
            "import sys; "
            "import qwen_learning.blackwell_speed_codesign_compressor as m; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "bp5090 = m.get_blackwell_compression_blueprint('rtx5090_sm120a'); "
            "bp_spark = m.get_blackwell_compression_blueprint('spark_sm121a'); "
            "est5090 = m.estimate_model_blueprint_footprint(bp5090); "
            "est_spark = m.estimate_model_blueprint_footprint(bp_spark); "
            "assert est5090.fits_vram_budget and est5090.total_resident_gib <= 24.0; "
            "assert est_spark.fits_vram_budget and est_spark.total_resident_gib <= 34.0; "
            "assert 'torch' not in sys.modules, 'blueprint estimation imported torch!'; "
            "print('OK', m.VERSION)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
        assert "OK" in proc.stdout

        # 2) AST-level guarantee: zero top-level eager `import torch` or `import numpy` in module!
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("torch", "numpy")), f"Eager top-level import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("torch", "numpy")), f"Eager top-level from {node.module}"

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            assert raw.count(b"\r") == 0, f"CR found in {path.name}"
        src = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", src)
        assert tokens == [], f"Unexpected HELIX_* tokens in compressor module: {tokens}"

    def test_rtx5090_and_spark_blueprints_meet_hardware_budgets(self) -> None:
        bp5090 = bsc.get_blackwell_compression_blueprint("rtx5090_sm120a")
        est5090 = bsc.estimate_model_blueprint_footprint(bp5090)
        assert bp5090.arch == "sm_120a"
        assert bp5090.hero_format == "direct_fp8"
        assert bp5090.warm_format == "direct_fp8"
        assert bp5090.cold_format == "direct_nvfp4"
        assert est5090.fits_vram_budget is True
        assert est5090.total_resident_gib <= 24.0
        assert est5090.folded_rmsnorm_ops_eliminated >= 80
        assert est5090.boot_requant_seconds == 0.0
        assert est5090.zero_software_unpack_overhead is True
        assert est5090.estimated_decode_bw_speedup_vs_bf16_x >= 2.0
        assert est5090.estimated_prefill_tc_speedup_vs_bf16_x >= 4.0

        bp_spark = bsc.get_blackwell_compression_blueprint("spark_sm121a")
        est_spark = bsc.estimate_model_blueprint_footprint(bp_spark)
        assert bp_spark.arch == "sm_121a"
        assert bp_spark.hero_experts_per_layer == 256
        assert bp_spark.cold_experts_per_layer == 0
        assert bp_spark.hero_format == "direct_fp8"
        assert bp_spark.thermal_cap_c <= 75.0
        assert est_spark.fits_vram_budget is True
        assert est_spark.total_resident_gib <= 34.0
        assert est_spark.thermal_cap_c <= 75.0
        assert est_spark.boot_requant_seconds == 0.0
        assert est_spark.zero_software_unpack_overhead is True

        # Alias resolution & fail-closed on unknown target
        assert bsc.get_blackwell_compression_blueprint("sm_120a").name == "rtx5090_sm120a"
        assert bsc.get_blackwell_compression_blueprint("dgx-spark").name == "spark_sm121a"
        with pytest.raises(ValueError, match="Unknown Blackwell blueprint"):
            bsc.get_blackwell_compression_blueprint("h100-invalid")


# =============================================================================
# 1. Exact Mathematical Weight Folding (RMSNorm & Orthogonal Rotations)
# =============================================================================


class TestExactWeightFolding:
    @pytest.mark.parametrize("unit_offset", [True, False])
    def test_fold_rmsnorm_into_linear_2d_exact_parity(self, unit_offset: bool) -> None:
        g = torch.Generator().manual_seed(101 + int(unit_offset))
        x = torch.randn((16, 128), generator=g, dtype=torch.float32) * 2.5
        norm_w = torch.randn((128,), generator=g, dtype=torch.float32) * 0.4 + (0.0 if unit_offset else 1.0)
        lin_w = torch.randn((64, 128), generator=g, dtype=torch.float32) * 0.3
        lin_b = torch.randn((64,), generator=g, dtype=torch.float32) * 0.1

        y_ref = F.linear(_rmsnorm_ref(x, norm_w, unit_offset=unit_offset), lin_w, lin_b)
        fold = bsc.fold_rmsnorm_into_linear(
            norm_w, lin_w, qwen4_unit_offset=unit_offset, linear_bias=lin_b
        )
        # Folded runtime norm weight must be exact identity!
        if unit_offset:
            assert torch.all(fold.folded_norm_weight == 0.0)
        else:
            assert torch.all(fold.folded_norm_weight == 1.0)
        y_folded = F.linear(
            _rmsnorm_ref(x, fold.folded_norm_weight, unit_offset=unit_offset),
            fold.folded_linear_weight,
            fold.linear_bias,
        )
        max_err = float((y_ref - y_folded).abs().max().item())
        assert max_err < 1e-5, f"RMSNorm fold max_abs_err={max_err:.3e} >= 1e-5"

    def test_fold_rmsnorm_into_linear_3d_and_group_exact_parity(self) -> None:
        g = torch.Generator().manual_seed(202)
        x = torch.randn((8, 64), generator=g, dtype=torch.float32)
        norm_w = torch.randn((64,), generator=g, dtype=torch.float32) * 0.35
        gate_3d = torch.randn((6, 32, 64), generator=g, dtype=torch.float32)
        up_3d = torch.randn((6, 32, 64), generator=g, dtype=torch.float32)
        router_2d = torch.randn((6, 64), generator=g, dtype=torch.float32)

        grp = bsc.fold_rmsnorm_into_linear_group(
            norm_w, {"gate": gate_3d, "up": up_3d, "router": router_2d}, qwen4_unit_offset=True
        )
        assert grp.num_projections_folded == 3
        assert torch.all(grp.folded_norm_weight == 0.0)

        x_norm_orig = _rmsnorm_ref(x, norm_w, unit_offset=True)
        x_norm_id = _rmsnorm_ref(x, grp.folded_norm_weight, unit_offset=True)
        err_r = float((F.linear(x_norm_orig, router_2d) - F.linear(x_norm_id, grp.folded_linear_weights["router"])).abs().max().item())
        assert err_r < 1e-5
        for e in range(6):
            err_g = float((F.linear(x_norm_orig, gate_3d[e]) - F.linear(x_norm_id, grp.folded_linear_weights["gate"][e])).abs().max().item())
            err_u = float((F.linear(x_norm_orig, up_3d[e]) - F.linear(x_norm_id, grp.folded_linear_weights["up"][e])).abs().max().item())
            assert err_g < 1e-5 and err_u < 1e-5

    @pytest.mark.parametrize("kind", ["hadamard", "spin8", "qr"])
    def test_fold_orthogonal_rotation_pair_exact_parity_and_rmsnorm_commutation(self, kind: str) -> None:
        g = torch.Generator().manual_seed(303)
        d_out, d_mid, d_in = 48, 64, 32
        x = torch.randn((12, d_in), generator=g, dtype=torch.float32)
        # Realistic Xavier/Kaiming weight scaling so outputs are O(1)
        w_left = torch.randn((d_out, d_mid), generator=g, dtype=torch.float32) / (d_mid ** 0.5)
        w_right = torch.randn((d_mid, d_in), generator=g, dtype=torch.float32) / (d_in ** 0.5)

        res = bsc.fold_orthogonal_rotation_pair(w_left, w_right, kind=kind, seed=3601)
        assert res.orthogonality_max_err < 1e-12
        assert res.runtime_fwht_ops == 0

        # 1) Direct composition parity: (W_left @ Q^T) @ (Q @ W_right) == W_left @ W_right
        y_ref = F.linear(F.linear(x, w_right), w_left)
        y_rot = F.linear(F.linear(x, res.w_right_folded), res.w_left_folded)
        err_direct = float((y_ref - y_rot).abs().max().item())
        assert err_direct < 1e-5, f"{kind} direct pair err={err_direct:.3e}"

        # 2) Folded-RMSNorm residual commutation parity: (W_left Q^T) RMS((Q W_right) x) == W_left RMS(W_right x)
        id_w = torch.zeros((d_mid,), dtype=torch.float32)
        y_rms_ref = F.linear(_rmsnorm_ref(F.linear(x, w_right), id_w, unit_offset=True), w_left)
        y_rms_rot = F.linear(_rmsnorm_ref(F.linear(x, res.w_right_folded), id_w, unit_offset=True), res.w_left_folded)
        err_rms = float((y_rms_ref - y_rms_rot).abs().max().item())
        assert err_rms < 1e-5, f"{kind} RMSNorm boundary err={err_rms:.3e}"

        # 3) FP64 exactness check (< 1e-12)
        res64 = bsc.fold_orthogonal_rotation_pair(
            w_left.to(torch.float64), w_right.to(torch.float64), kind=kind, seed=3601
        )
        y_ref64 = F.linear(F.linear(x.to(torch.float64), w_right.to(torch.float64)), w_left.to(torch.float64))
        y_rot64 = F.linear(F.linear(x.to(torch.float64), res64.w_right_folded), res64.w_left_folded)
        assert float((y_ref64 - y_rot64).abs().max().item()) < 1e-12

    def test_orthogonal_folding_smooths_outliers_and_boosts_nvfp4(self) -> None:
        g = torch.Generator().manual_seed(404)
        d_out, d_mid, d_in = 64, 128, 64
        x = torch.randn((96, d_in), generator=g, dtype=torch.float32)
        w_left = torch.randn((d_out, d_mid), generator=g, dtype=torch.float32) * 0.15
        w_right = torch.randn((d_mid, d_in), generator=g, dtype=torch.float32) / (d_in ** 0.5)
        # Inject sharp per-channel weight outliers along d_mid (classic LLM weight/activation spikes!)
        w_left[:, [3, 19, 67, 111]] *= 14.0

        fold = bsc.fold_orthogonal_rotation_pair(w_left, w_right, kind="hadamard", seed=77)
        assert fold.left_crest_after < fold.left_crest_before * 0.65

        # Compare NVFP4 quantization on W_left before vs after folded Hadamard smoothing
        h_orig = F.linear(x, w_right)
        h_rot = F.linear(x, fold.w_right_folded)
        nv_before = bsc.compress_direct_blackwell_nvfp4(w_left, calibration_x=h_orig, optimize_scales=True)
        nv_after = bsc.compress_direct_blackwell_nvfp4(fold.w_left_folded, calibration_x=h_rot, optimize_scales=True)
        assert nv_after.oos_cosine is not None and nv_before.oos_cosine is not None
        assert nv_after.weight_cosine > nv_before.weight_cosine
        assert nv_after.oos_cosine > nv_before.oos_cosine
        assert nv_after.oos_cosine >= 0.995

    def test_fold_swiglu_residual_rotation_and_gauge_balance_exact_parity(self) -> None:
        g = torch.Generator().manual_seed(505)
        d_model, d_ff = 64, 96
        x = torch.randn((16, d_model), generator=g, dtype=torch.float32)
        wg = torch.randn((d_ff, d_model), generator=g, dtype=torch.float32) / (d_model ** 0.5)
        wu = torch.randn((d_ff, d_model), generator=g, dtype=torch.float32) / (d_model ** 0.5)
        wd = torch.randn((d_model, d_ff), generator=g, dtype=torch.float32) / (d_ff ** 0.5)
        # Introduce imbalanced up/down neuron scales to test gauge balancing
        imbalance = torch.exp(torch.linspace(-1.5, 1.5, d_ff))
        wu = wu * imbalance.unsqueeze(1)
        wd = wd / imbalance.unsqueeze(0)

        y_ref = F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

        # Residual rotation folding
        srot = bsc.fold_swiglu_residual_rotation(wg, wu, wd, kind="hadamard", seed=19)
        x_rot = x @ srot.rotation.T
        y_rot_out = F.linear(F.silu(F.linear(x_rot, srot.w_gate_folded)) * F.linear(x_rot, srot.w_up_folded), srot.w_down_folded)
        y_unrot = y_rot_out @ srot.rotation
        assert float((y_ref - y_unrot).abs().max().item()) < 1e-5

        # SwiGLU gauge balancing + NVFP4 block-16 neuron sorting
        bg, bu, bd, perm, scales = bsc.balance_swiglu_quantization_gauge(wg, wu, wd, sort_for_nvfp4_blocks=True)
        y_bal = F.linear(F.silu(F.linear(x, bg)) * F.linear(x, bu), bd)
        assert float((y_ref - y_bal).abs().max().item()) < 1e-5
        assert int(perm.numel()) == d_ff and int(scales.numel()) == d_ff

    def test_folding_fail_closed_validation(self) -> None:
        w = torch.randn((8, 16))
        bad_rot = torch.randn((16, 16))
        with pytest.raises(ValueError, match="orthogonality"):
            bsc.fold_orthogonal_rotation_pair(w, w.T, rotation=bad_rot)
        nan_nw = torch.ones((16,))
        nan_nw[0] = float("nan")
        with pytest.raises(ValueError, match="NaN or Inf"):
            bsc.fold_rmsnorm_into_linear(nan_nw, w)


# =============================================================================
# 2. Direct Hardware-Native Blackwell NVFP4 (`4.5 bpw`) & FP8 E4M3 (`8.0 bpw`)
# =============================================================================


class TestDirectBlackwellNVFP4AndFP8:
    def test_direct_nvfp4_accuracy_bpw_zero_overhead_and_runtime_layout_parity(self) -> None:
        g = torch.Generator().manual_seed(606)
        m, k = 128, 256
        w = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.2
        x_cal = torch.randn((128, k), generator=g, dtype=torch.float32)
        x_eval = torch.randn((64, k), generator=g, dtype=torch.float32)

        pkg = bsc.compress_direct_blackwell_nvfp4(
            w, calibration_x=x_cal, eval_x=x_eval, optimize_scales=True, kl_refine=False
        )
        assert pkg.bits_per_weight == 4.5
        assert pkg.uses_e8_voronoi is False
        assert pkg.uses_tans is False
        assert pkg.uses_svd_residual is False
        assert pkg.uses_runtime_fwht is False
        assert pkg.requires_boot_requant is False
        assert pkg.oos_cosine is not None and pkg.oos_cosine >= 0.994

        # Verify bit-exact parity with native runtime `_unpack_zero_svd_nvfp4_f32`!
        w_rec = bsc.dequantize_direct_blackwell_nvfp4(pkg)
        w_rt = _unpack_zero_svd_nvfp4_f32(pkg.to_packed_i64(), pkg.block_scales_fp8, pkg.global_scale)
        assert float((w_rec - w_rt).abs().max().item()) == 0.0

        # Verify activation-weighted Hessian scale search strictly beats naive unoptimized NVFP4!
        col_weights = torch.exp(torch.linspace(-1.5, 1.5, k))
        x_cal_w = x_cal * col_weights.unsqueeze(0)
        x_eval_w = x_eval * col_weights.unsqueeze(0)
        pkg_naive = bsc.compress_direct_blackwell_nvfp4(
            w, calibration_x=x_cal_w, eval_x=x_eval_w, optimize_scales=False
        )
        pkg_opt = bsc.compress_direct_blackwell_nvfp4(
            w, calibration_x=x_cal_w, eval_x=x_eval_w, optimize_scales=True
        )
        assert pkg_opt.oos_mse is not None and pkg_naive.oos_mse is not None
        assert pkg_opt.oos_mse < pkg_naive.oos_mse
        assert pkg_opt.oos_cosine is not None and pkg_opt.oos_cosine >= 0.994

    def test_direct_nvfp4_kl_refinement_and_non_mult16_padding(self) -> None:
        g = torch.Generator().manual_seed(707)
        w = torch.randn((32, 70), generator=g, dtype=torch.float32) * 0.25
        x_cal = torch.randn((96, 70), generator=g, dtype=torch.float32)
        x_eval = torch.randn((32, 70), generator=g, dtype=torch.float32)

        pkg = bsc.compress_direct_blackwell_nvfp4(
            w, calibration_x=x_cal, eval_x=x_eval, optimize_scales=True, kl_refine=True, kl_refine_rounds=1
        )
        assert pkg.kl_refined is True
        assert pkg.kl_before is not None and pkg.kl_after is not None
        assert pkg.kl_after <= pkg.kl_before + 1e-12
        assert pkg.oos_cosine is not None and pkg.oos_cosine >= 0.994
        w_rec = bsc.dequantize_direct_blackwell_nvfp4(pkg)
        assert tuple(w_rec.shape) == (32, 70)

    def test_direct_fp8_e4m3_accuracy_and_zero_overhead(self) -> None:
        g = torch.Generator().manual_seed(808)
        m, k = 128, 256
        w = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.2
        x_cal = torch.randn((128, k), generator=g, dtype=torch.float32)
        x_eval = torch.randn((64, k), generator=g, dtype=torch.float32)

        pkg_row = bsc.compress_direct_blackwell_fp8(
            w, calibration_x=x_cal, eval_x=x_eval, scale_granularity="row", optimize_scales=True, kl_refine=True
        )
        assert pkg_row.uses_e8_voronoi is False
        assert pkg_row.uses_tans is False
        assert pkg_row.uses_svd_residual is False
        assert pkg_row.uses_runtime_fwht is False
        assert pkg_row.requires_boot_requant is False
        assert 8.0 <= pkg_row.bits_per_weight <= 8.2
        assert pkg_row.oos_cosine is not None and pkg_row.oos_cosine >= 0.999
        assert pkg_row.kl_refined is True and pkg_row.kl_after <= pkg_row.kl_before + 1e-12
        w_rec = bsc.dequantize_direct_blackwell_fp8(pkg_row)
        assert tuple(w_rec.shape) == (m, k)

        # Also test block-128 granularity
        pkg_blk = bsc.compress_direct_blackwell_fp8(
            w, calibration_x=x_cal, eval_x=x_eval, scale_granularity="block", block_size=64, optimize_scales=True
        )
        assert pkg_blk.oos_cosine is not None and pkg_blk.oos_cosine >= 0.999
        assert tuple(bsc.dequantize_direct_blackwell_fp8(pkg_blk).shape) == (m, k)


# =============================================================================
# 3. Blackwell Hardware 2:4 Structured Sparsity (`tcgen05.mma.sp`) + OOS Gate
# =============================================================================


class TestBlackwell24StructuredSparsity:
    def test_pack_unpack_24_sparse_bit_exact_and_fail_closed(self) -> None:
        g = torch.Generator().manual_seed(909)
        m, k = 32, 64
        w = torch.randn((m, k), generator=g, dtype=torch.float32)
        # Keep top-2 per 4-group
        wg = w.reshape(m, k // 4, 4)
        top2 = torch.topk(wg.abs(), k=2, dim=-1).indices
        w_sp = torch.zeros_like(wg)
        w_sp.scatter_(dim=-1, index=top2, src=torch.gather(wg, dim=-1, index=top2))
        w_sp = w_sp.reshape(m, k)

        valid, nz_frac = bsc.verify_24_sparsity_structure(w_sp)
        assert valid is True
        assert abs(nz_frac - 0.5) < 1e-6

        packed = bsc.pack_blackwell_24_sparse(w_sp)
        assert tuple(packed.values_half.shape) == (m, k // 2)
        assert tuple(packed.metadata_2bit.shape) == (m, k // 8)
        assert packed.value_compression_x == 2.0

        unpacked = bsc.unpack_blackwell_24_sparse(packed)
        assert float((unpacked - w_sp).abs().max().item()) == 0.0

        # Dense matrix must fail closed on pack_blackwell_24_sparse!
        with pytest.raises(ValueError, match="violates 2:4"):
            bsc.pack_blackwell_24_sparse(torch.ones((4, 8)))

    def test_24_sparsity_hessian_recovery_beats_naive_and_passes_gate_on_sparse_friendly_layer(self) -> None:
        g = torch.Generator().manual_seed(1010)
        m, k = 64, 128
        # Build realistic low-rank + correlated activations (like real Transformer MLP/Attn inputs!)
        latent_dim = 24
        basis = torch.randn((latent_dim, k), generator=g, dtype=torch.float32) / (latent_dim ** 0.5)
        z_cal = torch.randn((256, latent_dim), generator=g, dtype=torch.float32)
        z_eval = torch.randn((96, latent_dim), generator=g, dtype=torch.float32)
        # Strong channel-scale variation so Wanda/Hessian weighting + OBC recovery shines!
        chan_scale = torch.exp(torch.linspace(-1.2, 1.2, k))
        x_cal = (z_cal @ basis + 0.05 * torch.randn((256, k), generator=g)) * chan_scale.unsqueeze(0)
        x_eval = (z_eval @ basis + 0.05 * torch.randn((96, k), generator=g)) * chan_scale.unsqueeze(0)

        w = torch.randn((m, k), generator=g, dtype=torch.float32) * 0.2

        res = bsc.apply_blackwell_24_sparsity_with_recovery(
            w, x_cal, eval_x=x_eval, min_oos_cosine=0.995
        )
        assert res.exact_24_valid is True
        assert abs(res.nonzero_fraction - 0.5) < 1e-6
        assert res.accepted is True
        assert res.kept_dense is False
        assert res.tcgen05_sp_flop_multiplier == 2.0
        assert res.oos_cosine >= 0.995
        # Hessian OBC + SparseGPT recovery MUST strictly beat naive magnitude 2:4 on OOS MSE!
        assert res.oos_mse < res.naive_magnitude_oos_mse
        assert res.mse_reduction_vs_naive_x > 2.0

        # Verify exact 2/4 zeros in every single 4-group & bit-exact packed roundtrip!
        w_grp = res.weight_out.reshape(m, k // 4, 4)
        zeros_per_grp = (w_grp == 0.0).sum(dim=-1)
        assert bool((zeros_per_grp >= 2).all().item())
        assert res.packed_24 is not None
        assert float((bsc.unpack_blackwell_24_sparse(res.packed_24) - res.weight_out).abs().max().item()) == 0.0

        # Also verify the large-K Block-Cholesky Gauss-Seidel scalable code path!
        res_bgs = bsc.apply_blackwell_24_sparsity_with_recovery(
            w, x_cal, eval_x=x_eval, min_oos_cosine=0.995, max_direct_solve_cols=64, block_gs_passes=3
        )
        assert res_bgs.accepted is True
        assert res_bgs.oos_cosine >= 0.995
        assert res_bgs.oos_mse < res_bgs.naive_magnitude_oos_mse

    def test_24_sparsity_fail_closed_gate_rejects_noisy_sensitive_layer(self) -> None:
        g = torch.Generator().manual_seed(1111)
        m, k = 48, 64
        # Full-rank isotropic high-entropy weights + isotropic white-noise activations:
        # 50% pruning cannot preserve 0.995 OOS cosine -> MUST fail closed and stay dense!
        w = torch.randn((m, k), generator=g, dtype=torch.float32)
        x_cal = torch.randn((256, k), generator=g, dtype=torch.float32)
        x_eval = torch.randn((96, k), generator=g, dtype=torch.float32)

        res = bsc.apply_blackwell_24_sparsity_with_recovery(
            w, x_cal, eval_x=x_eval, min_oos_cosine=0.995
        )
        assert res.accepted is False
        assert res.kept_dense is True
        assert res.packed_24 is None
        assert res.tcgen05_sp_flop_multiplier == 1.0
        assert res.oos_cosine < 0.995
        assert res.fallback_reason is not None and "oos_cosine" in res.fallback_reason
        # Returned weight MUST be bit-exact original dense weight!
        assert float((res.weight_out - w).abs().max().item()) == 0.0
        # Candidate itself still satisfies exact 2:4 structure
        assert res.exact_24_valid is True
        assert abs(res.nonzero_fraction - 0.5) < 1e-6


# =============================================================================
# 4. Spectral Co-Activation L2-Cache Expert Ordering (`+0 B`, `0.0` exact error)
# =============================================================================


class TestSpectralExpertL2Locality:
    def test_optimize_expert_l2_locality_cuts_span_and_zero_moe_error(self) -> None:
        g = torch.Generator().manual_seed(1212)
        num_experts = 64
        d_model, d_ff = 32, 16
        top_k = 8

        # Create 8 strong semantic clusters shuffled across [0..63] so initial co-routed span is wide!
        perm_shuffle = torch.randperm(num_experts, generator=g).tolist()
        clusters = [perm_shuffle[c * 8 : (c + 1) * 8] for c in range(8)]

        # Simulate 400 tokens routing Top-8 mostly within 1-2 adjacent clusters
        traces = []
        for t in range(400):
            cid = t % 8
            c_main = clusters[cid]
            c_next = clusters[(cid + 1) % 8]
            # 6 experts from main cluster + 2 from adjacent cluster
            chosen = c_main[:6] + c_next[:2]
            traces.append(chosen)
        topk_idx = torch.tensor(traces, dtype=torch.int64)
        coact = bsc.build_coactivation_matrix(topk_idx, num_experts)

        router_w = torch.randn((num_experts, d_model), generator=g, dtype=torch.float32)
        router_b = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.1
        gate_st = torch.randn((num_experts, d_ff, d_model), generator=g, dtype=torch.float32) * 0.25
        up_st = torch.randn((num_experts, d_ff, d_model), generator=g, dtype=torch.float32) * 0.25
        down_st = torch.randn((num_experts, d_model, d_ff), generator=g, dtype=torch.float32) * 0.25

        res = bsc.optimize_expert_l2_locality(
            coact,
            router_weight=router_w,
            router_bias=router_b,
            expert_banks={"gate": gate_st, "up": up_st, "down": down_st},
            l2_window_slots=8,
        )
        assert res.extra_bytes == 0
        assert res.extra_runtime_ops == 0
        assert len(res.permutation) == num_experts and len(set(res.permutation)) == num_experts
        assert res.mean_span_after < res.mean_span_before
        assert res.span_reduction_pct >= 30.0, f"Expected >=30% span reduction, got {res.span_reduction_pct}%"
        assert res.window_locality_after > res.window_locality_before

        # Prove EXACT 0.0 (< 1e-6) MoE output error before vs after permuting router + expert banks!
        x_test = torch.randn((16, d_model), generator=g, dtype=torch.float32)
        y_before = _swiglu_moe_forward(
            x_test, router_w, gate_st, up_st, down_st, top_k=top_k, router_b=router_b
        )
        y_after = _swiglu_moe_forward(
            x_test,
            res.permuted_router_weight,
            res.permuted_expert_banks["gate"],
            res.permuted_expert_banks["up"],
            res.permuted_expert_banks["down"],
            top_k=top_k,
            router_b=res.permuted_router_bias,
        )
        max_err = float((y_before - y_after).abs().max().item())
        assert max_err < 1e-6, f"L2 expert permutation introduced MoE error {max_err:.3e} >= 1e-6"

    def test_l2_locality_handles_disconnected_and_isolated_experts(self) -> None:
        coact = torch.zeros((16, 16), dtype=torch.float32)
        # Two disconnected pairs far apart + 12 isolated experts
        coact[0, 15] = coact[15, 0] = 10.0
        coact[2, 13] = coact[13, 2] = 5.0
        res = bsc.optimize_expert_l2_locality(coact)
        assert sorted(res.permutation) == list(range(16))
        assert res.mean_span_after <= 1.0 + 1e-9
        assert res.span_reduction_pct >= 80.0


# =============================================================================
# 5. End-to-End Speed Co-Design Orchestrator (RTX 5090 & DGX Spark)
# =============================================================================


class TestEndToEndSpeedCodesignOrchestrator:
    @pytest.mark.parametrize("target,expected_e2e_cos", [
        ("rtx5090_sm120a", 0.990),
        ("spark_sm121a", 0.999),
    ])
    def test_compress_moe_layer_speed_codesign_end_to_end(self, target: str, expected_e2e_cos: float) -> None:
        g = torch.Generator().manual_seed(1313)
        n_exp, d_model, d_ff = 8, 64, 32
        x = torch.randn((96, d_model), generator=g, dtype=torch.float32)
        norm_w = torch.randn((d_model,), generator=g, dtype=torch.float32) * 0.25
        router_w = torch.randn((n_exp, d_model), generator=g, dtype=torch.float32) * 0.2
        gate_st = torch.randn((n_exp, d_ff, d_model), generator=g, dtype=torch.float32) * 0.2
        up_st = torch.randn((n_exp, d_ff, d_model), generator=g, dtype=torch.float32) * 0.2
        down_st = torch.randn((n_exp, d_model, d_ff), generator=g, dtype=torch.float32) * 0.2

        # Build clustered co-activation across 8 experts
        coact = torch.zeros((n_exp, n_exp), dtype=torch.float32)
        for a, b in ((0, 7), (0, 5), (7, 5), (1, 6), (2, 4), (3, 6)):
            coact[a, b] = coact[b, a] = 20.0

        x_norm = _rmsnorm_ref(x, norm_w, unit_offset=True)
        y_ref = _swiglu_moe_forward(x_norm, router_w, gate_st, up_st, down_st, top_k=2)

        art = bsc.compress_moe_layer_speed_codesign(
            gate_st,
            up_st,
            down_st,
            target=target,
            router_weight=router_w,
            norm_weight=norm_w,
            coactivation=coact,
            calibration_x=x_norm,
            hero_warm_count=2 if target == "rtx5090_sm120a" else None,
            apply_24_sparsity=False,
        )
        assert art.uses_e8_voronoi is False
        assert art.uses_tans is False
        assert art.uses_svd_residual is False
        assert art.requires_boot_requant is False
        assert art.folded_norm_weight is not None and torch.all(art.folded_norm_weight == 0.0)
        assert art.l2_locality is not None and art.l2_locality.mean_span_after <= art.l2_locality.mean_span_before
        assert art.mean_fp8_oos_cosine is not None and art.mean_fp8_oos_cosine >= 0.999

        # Reconstruct compressed weights and run MoE forward with identity norm weight!
        def _deq(pkg: object) -> torch.Tensor:
            if isinstance(pkg, bsc.DirectBlackwellNVFP4Weight):
                return bsc.dequantize_direct_blackwell_nvfp4(pkg)
            assert isinstance(pkg, bsc.DirectBlackwellFP8Weight)
            return bsc.dequantize_direct_blackwell_fp8(pkg)

        g_rec = torch.stack([_deq(p) for p in art.expert_gate], dim=0)
        u_rec = torch.stack([_deq(p) for p in art.expert_up], dim=0)
        d_rec = torch.stack([_deq(p) for p in art.expert_down], dim=0)
        assert art.router_weight_folded is not None
        r_rec = art.router_weight_folded

        x_id_norm = _rmsnorm_ref(x, art.folded_norm_weight, unit_offset=True)
        y_comp = _swiglu_moe_forward(x_id_norm, r_rec, g_rec, u_rec, d_rec, top_k=2)
        cos = float(F.cosine_similarity(y_comp.reshape(-1), y_ref.reshape(-1), dim=0).item())
        assert cos >= expected_e2e_cos, f"{target} end-to-end MoE cosine={cos:.6f} < {expected_e2e_cos}"

        if target == "rtx5090_sm120a":
            assert len(art.cold_indices) == 6
            assert art.mean_nvfp4_oos_cosine is not None and art.mean_nvfp4_oos_cosine >= 0.994
            assert art.effective_bpw < 6.0
        else:
            assert len(art.cold_indices) == 0
            # Tiny K=32 includes 32-bit FP32 row scale overhead (+1 bpw on W_down); real K=512 is 8.06 bpw
            assert 8.0 <= art.effective_bpw <= 8.85

    def test_orchestrator_with_ot_alignment_and_gated_24_sparsity(self) -> None:
        g = torch.Generator().manual_seed(1414)
        n_exp, d_model, d_ff = 4, 64, 32
        x = torch.randn((96, d_model), generator=g, dtype=torch.float32)
        gate_st = torch.randn((n_exp, d_ff, d_model), generator=g, dtype=torch.float32) * 0.2
        up_st = torch.randn((n_exp, d_ff, d_model), generator=g, dtype=torch.float32) * 0.2
        down_st = torch.randn((n_exp, d_model, d_ff), generator=g, dtype=torch.float32) * 0.2
        router_w = torch.randn((n_exp, d_model), generator=g, dtype=torch.float32) * 0.2

        comp = bsc.BlackwellSpeedCodesignCompressor(target="rtx5090_sm120a", enable_24_sparsity=True)
        art = comp.compress_moe_layer(
            gate_st,
            up_st,
            down_st,
            router_weight=router_w,
            calibration_x=x,
            hero_warm_count=1,
            use_ot_align=True,
            apply_24_sparsity=True,
        )
        # Isotropic Gaussian inputs -> fail-closed 2:4 gate protects IQ!
        assert (art.sparsity_24_accepted_count + art.sparsity_24_rejected_count) == n_exp * 3
        assert art.sparsity_24_rejected_count > 0
        assert art.mean_fp8_oos_cosine is not None and art.mean_fp8_oos_cosine >= 0.999
        assert art.mean_nvfp4_oos_cosine is not None and art.mean_nvfp4_oos_cosine >= 0.994
        est = comp.estimate_model_footprint()
        assert est.fits_vram_budget is True and est.total_resident_gib <= 24.0

