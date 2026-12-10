"""Wave 42D Proof Tests: Compression-Time Execution-Layout Co-Design Engine
(`CompressionTimeSpeedCodesigner`, `sm_120a` + `sm_121a`, CPU + Live RTX 5090 `< 12 MB` VRAM).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from qwen_learning.blackwell_compression_time_speed_codesign import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BLACKWELL_CACHE_LINE_BYTES,
    CODESIGN_CUBIN_KERNELS,
    DEFAULT_ALGEBRAIC_PARITY_TOL,
    DEFAULT_FP8_MIN_OOS_COS,
    DEFAULT_LUT2_STAGE2_MIN_OOS_COS,
    DEFAULT_SUBSPACE_MIN_OOS_COS,
    DEFAULT_VRAM_BUDGET_BYTES,
    DGX_SPARK_CODESIGN_PROFILE,
    DGX_SPARK_UNIFIED_FP8_CODESIGN_PROFILE,
    MANIFEST_SCHEMA,
    RTX5090_CODESIGN_PROFILE,
    SUBSPACE_TIER_DENSE_FP8_ROLLBACK,
    SUBSPACE_TIER_SHARED_ONLY,
    SUBSPACE_TIER_SHARED_PLUS_LUT2_RESIDUAL,
    CompressionTimeSpeedCodesigner,
    SpeedCodesignCubinEngine,
    SpeedCodesignIntegrityError,
    absorb_layer_rmsnorms,
    absorb_rmsnorm_into_projections,
    apply_rmsnorm_f64,
    build_synthetic_qwen4_moe_layer,
    emit_native_speed_codesign_checkpoint,
    estimate_40l_codesign_telemetry,
    extract_cross_expert_shared_subspace,
    fused_interleaved_gate_up_swiglu_ref,
    load_native_speed_codesign_checkpoint,
    pack_cacheline_interleaved_gate_up,
    quantize_ocp_fp8_linear,
    run_live_codesign_benchmark,
    select_codesign_silicon_profile,
    unpack_cacheline_interleaved_gate_up,
    verify_speed_codesign_manifest,
)
from qwen_learning.blackwell_lut2_moe_hotconverter import LUT2LayerCacheStore
from qwen_learning.hlx_blackwell_cubin_engine import (
    EM_CUDA,
    discover_ptxas,
    is_cuda_visible_env_enabled,
    validate_cubin_elf,
)
from qwen_learning.settings import REGISTRY as SETTINGS_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "qwen_learning" / "blackwell_compression_time_speed_codesign.py"
TEST_PATH = Path(__file__).resolve()
_ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _cuda_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _ptxas_available_for(arch: str) -> bool:
    return discover_ptxas(arch=arch) is not None


class HygieneAndZeroImportTests(unittest.TestCase):
    """Strict Wave 42D hygiene: zero eager heavy imports, strict LF, trailing newline, 0 unregistered tokens."""

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import json, sys\n"
            "import qwen_learning.blackwell_compression_time_speed_codesign as mod\n"
            "print(json.dumps({\n"
            "    'version': mod.VERSION,\n"
            "    'schema': mod.MANIFEST_SCHEMA,\n"
            "    'torch': 'torch' in sys.modules,\n"
            "    'triton': 'triton' in sys.modules,\n"
            "    'transformers': 'transformers' in sys.modules,\n"
            "    'numpy': 'numpy' in sys.modules,\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["schema"], MANIFEST_SCHEMA)
        self.assertFalse(payload["torch"], "torch must not be imported eagerly")
        self.assertFalse(payload["triton"], "triton must not be imported eagerly")
        self.assertFalse(payload["transformers"], "transformers must not be imported eagerly")

        # Also verify our module itself has ZERO top-level imports of torch/triton/transformers/numpy
        tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"), filename=str(MOD_PATH))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "transformers", "numpy"):
            self.assertNotIn(forbidden, top_imports, f"Top-level import of {forbidden} forbidden")

    def test_strict_lf_trailing_newline_ast_and_zero_unregistered_helix_tokens(self) -> None:
        registered = {entry["env"] for entry in SETTINGS_REGISTRY}
        for path in (MOD_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{path.name} must use strict LF (CR=0)")
            self.assertTrue(raw.endswith(b"\n"), f"{path.name} must end with trailing newline")
            text = raw.decode("utf-8")
            ast.parse(text, filename=str(path))

        mod_text = MOD_PATH.read_text(encoding="utf-8")
        tokens = set(_ENV_TOKEN_RE.findall(mod_text))
        unregistered = sorted(t for t in tokens if t not in registered)
        self.assertEqual(unregistered, [], f"Unregistered HELIX_* tokens found: {unregistered}")


class DualSiliconProfilesAndTelemetryTests(unittest.TestCase):
    """Dual-silicon RTX 5090 (sm_120a) + DGX Spark (sm_121a) profile resolution & 40L roofline forecast."""

    def test_profile_resolution_for_both_blackwell_silicons(self) -> None:
        p5090 = select_codesign_silicon_profile("rtx5090")
        self.assertEqual(p5090, RTX5090_CODESIGN_PROFILE)
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.l2_cache_line_bytes, 128)
        self.assertFalse(p5090.uses_tans)

        p_spark = select_codesign_silicon_profile("sm_121a")
        self.assertEqual(p_spark, DGX_SPARK_CODESIGN_PROFILE)
        self.assertEqual(p_spark.arch, ARCH_DGX_SPARK)
        self.assertEqual(p_spark.ptx_version, "8.8")
        self.assertEqual(p_spark.thermal_cap_c, 75.0)

        p_spark_fp8 = select_codesign_silicon_profile("spark", spark_unified_fp8=True)
        self.assertEqual(p_spark_fp8, DGX_SPARK_UNIFIED_FP8_CODESIGN_PROFILE)
        self.assertEqual(p_spark_fp8.cold_format, "ocp_fp8")

        self.assertEqual(select_codesign_silicon_profile(None, compute_capability=(12, 0)), RTX5090_CODESIGN_PROFILE)
        self.assertEqual(select_codesign_silicon_profile(None, compute_capability=(12, 1)), DGX_SPARK_CODESIGN_PROFILE)

        with self.assertRaises(ValueError):
            select_codesign_silicon_profile("unknown_gpu_999")

    def test_40l_qwen4_codesign_forecast_meets_speed_and_load_targets(self) -> None:
        for prof_name in ("rtx5090_sm120a", "dgx_spark_sm121a"):
            est = estimate_40l_codesign_telemetry(prof_name)
            self.assertEqual(est["rmsnorm_launches_deleted_per_token"], 81)
            self.assertTrue(est["fits_vram_budget"])
            self.assertLess(est["codesign_40l_load_s"], 5.0)
            self.assertGreater(est["load_speedup_vs_tans_x"], 500.0)
            self.assertEqual(est["post_conversion_wait_s"], 0.0)
            self.assertGreaterEqual(est["projected_e2e_speedup_vs_bf16_x"], 2.5)
            self.assertGreater(est["moe_dram_saved_vs_bf16_pct"], 60.0)
            self.assertGreater(est["moe_dram_saved_vs_fp8_pct"], 20.0)


class Pillar1RMSNormAbsorptionTests(unittest.TestCase):
    """Pillar 1: Exact algebraic RMSNorm-into-Linear absorption across QKV, DeltaNet-in, Shared-MLP, MoE."""

    def test_qwen4_unit_offset_and_standard_rmsnorm_exact_parity(self) -> None:
        rng = np.random.default_rng(101)
        d_model, d_ff, n_exp = 128, 64, 16
        x = rng.standard_normal((12, d_model)).astype(np.float32)

        for unit_offset in (True, False):
            in_ln = (rng.standard_normal(d_model) * 0.25 + (0.0 if unit_offset else 1.0)).astype(np.float32)
            post_ln = (rng.standard_normal(d_model) * 0.25 + (0.0 if unit_offset else 1.0)).astype(np.float32)
            deltanet_projs = {
                "in_proj_qkvz": (rng.standard_normal((d_model * 2, d_model)) * 0.08).astype(np.float32),
                "in_proj_ba": (rng.standard_normal((32, d_model)) * 0.08).astype(np.float32),
            }
            mlp_moe_projs = {
                "shared_mlp.gate_proj": (rng.standard_normal((d_ff, d_model)) * 0.08).astype(np.float32),
                "shared_mlp.up_proj": (rng.standard_normal((d_ff, d_model)) * 0.08).astype(np.float32),
                "moe.router": (rng.standard_normal((n_exp, d_model)) * 0.08).astype(np.float32),
                "moe.gate_proj": (rng.standard_normal((n_exp, d_ff, d_model)) * 0.08).astype(np.float32),
                "moe.up_proj": (rng.standard_normal((n_exp, d_ff, d_model)) * 0.08).astype(np.float32),
            }

            audit = absorb_layer_rmsnorms(
                layer_idx=3,
                input_layernorm_weight=in_ln,
                attn_or_deltanet_projections=deltanet_projs,
                attn_group_name="deltanet_in",
                post_attention_layernorm_weight=post_ln,
                mlp_and_moe_projections=mlp_moe_projs,
                qwen4_unit_offset=unit_offset,
                calibration_x=x,
                max_abs_err_tol=DEFAULT_ALGEBRAIC_PARITY_TOL,
            )
            self.assertFalse(audit.any_rolled_back)
            self.assertEqual(audit.total_rmsnorm_launches_deleted, 2)
            self.assertEqual(audit.total_projections_folded, 7)
            self.assertLess(audit.max_abs_err, 1e-6)

            # Verify runtime norm became exact identity (0 for 1+w, 1 for w)
            dn_res = audit.group_results["deltanet_in"]
            expected_id = np.zeros_like(in_ln) if unit_offset else np.ones_like(in_ln)
            np.testing.assert_allclose(dn_res.folded_norm_weight, expected_id, atol=0.0)

            # Independent end-to-end check on fresh unseen test vectors
            x_new = rng.standard_normal((6, d_model)).astype(np.float32)
            y_orig = apply_rmsnorm_f64(x_new, in_ln, qwen4_unit_offset=unit_offset) @ deltanet_projs["in_proj_qkvz"].astype(np.float64).T
            y_fold = apply_rmsnorm_f64(x_new, dn_res.folded_norm_weight, qwen4_unit_offset=unit_offset) @ dn_res.folded_weights["in_proj_qkvz"].astype(np.float64).T
            self.assertLess(float(np.max(np.abs(y_orig - y_fold))), 1e-6)

    def test_fail_closed_rollback_on_nan_or_overflow_or_strict_parity_failure(self) -> None:
        rng = np.random.default_rng(102)
        d = 64
        w = (rng.standard_normal((32, d)) * 0.1).astype(np.float32)
        x = rng.standard_normal((8, d)).astype(np.float32)

        # Case 1: NaN norm weight -> fail-closed rollback
        bad_nw = np.zeros(d, dtype=np.float32)
        bad_nw[5] = float("nan")
        res_nan = absorb_rmsnorm_into_projections(bad_nw, {"q_proj": w}, group_name="qkv", calibration_x=x)
        self.assertFalse(res_nan.receipt.accepted)
        self.assertTrue(res_nan.receipt.rolled_back)
        self.assertEqual(res_nan.receipt.rmsnorm_launches_deleted, 0)
        np.testing.assert_array_equal(res_nan.folded_weights["q_proj"], w)

        # Case 2: Extreme gamma causing FP16 overflow -> fail-closed rollback
        huge_nw = np.full(d, 1e6, dtype=np.float32)
        res_ovf = absorb_rmsnorm_into_projections(
            huge_nw, {"q_proj": w.astype(np.float16)}, group_name="qkv", calibration_x=x
        )
        self.assertFalse(res_ovf.receipt.accepted)
        self.assertTrue(res_ovf.receipt.rolled_back)
        self.assertEqual(res_ovf.receipt.rmsnorm_launches_deleted, 0)

        # Case 3: Impossible tolerance on FP16 fold -> fail-closed rollback
        normal_nw = (rng.standard_normal(d) * 0.3).astype(np.float32)
        res_tol = absorb_rmsnorm_into_projections(
            normal_nw,
            {"q_proj": w.astype(np.float16)},
            group_name="qkv",
            calibration_x=x,
            max_abs_err_tol=1e-12,
        )
        self.assertFalse(res_tol.receipt.accepted)
        self.assertTrue(res_tol.receipt.rolled_back)
        self.assertIn("parity_exceeded", str(res_tol.receipt.rollback_reason))


class Pillar2GateUpCacheLineInterleaveTests(unittest.TestCase):
    """Pillar 2: Co-permuted 128 B Blackwell cache-line-interleaved Gate+Up MoE packing."""

    def test_fp8_128b_interleave_roundtrip_copermute_invariance_and_tail_k(self) -> None:
        rng = np.random.default_rng(201)
        for k_dim in (128, 96):  # Aligned (2 tiles) + unaligned tail (2 tiles with padding)
            e_cnt, d_ff, d_out = 8, 32, 64
            wg = (rng.standard_normal((e_cnt, d_ff, k_dim)) * 0.1).astype(np.float32)
            wu = (rng.standard_normal((e_cnt, d_ff, k_dim)) * 0.1).astype(np.float32)
            wd = (rng.standard_normal((e_cnt, d_out, d_ff)) * 0.1).astype(np.float32)
            x = rng.standard_normal((6, k_dim)).astype(np.float32)

            bank, wd_perm, rec = pack_cacheline_interleaved_gate_up(
                wg,
                wu,
                w_down=wd,
                dtype_kind="fp8_e4m3fn",
                co_permute=True,
                calibration_x=x,
                parity_tol=DEFAULT_ALGEBRAIC_PARITY_TOL,
                min_oos_cos=DEFAULT_FP8_MIN_OOS_COS,
            )
            self.assertTrue(rec.accepted, f"Failed for k_dim={k_dim}: {rec}")
            self.assertFalse(rec.rolled_back)
            self.assertIsNotNone(bank)
            self.assertIsNotNone(wd_perm)
            assert bank is not None and wd_perm is not None
            self.assertEqual(bank.cache_line_bytes, BLACKWELL_CACHE_LINE_BYTES)
            self.assertEqual(bank.packed_interleaved.shape, (e_cnt, d_ff, (k_dim + 63) // 64, 128))
            self.assertEqual(bank.scales_interleaved.shape, (e_cnt, d_ff, 2))
            self.assertEqual(rec.roundtrip_max_abs_err, 0.0)
            self.assertLessEqual(rec.swiglu_layout_max_abs_err, DEFAULT_ALGEBRAIC_PARITY_TOL)
            self.assertGreaterEqual(rec.quantized_oos_cos, DEFAULT_FP8_MIN_OOS_COS)

            # Verify unpack recovers exact shapes
            ug, uu, sg, su = unpack_cacheline_interleaved_gate_up(bank)
            self.assertEqual(ug.shape, (e_cnt, d_ff, k_dim))
            self.assertEqual(uu.shape, (e_cnt, d_ff, k_dim))
            self.assertEqual(sg.shape, (e_cnt, d_ff))
            self.assertEqual(su.shape, (e_cnt, d_ff))

    def test_gate_up_interleave_fail_closed_rollback(self) -> None:
        rng = np.random.default_rng(202)
        wg = (rng.standard_normal((4, 16, 64)) * 0.1).astype(np.float32)
        wu = (rng.standard_normal((4, 16, 64)) * 0.1).astype(np.float32)
        wd = (rng.standard_normal((4, 32, 16)) * 0.1).astype(np.float32)

        bank, wd_ret, rec = pack_cacheline_interleaved_gate_up(
            wg, wu, w_down=wd, dtype_kind="fp8_e4m3fn", min_oos_cos=0.9999999
        )
        self.assertFalse(rec.accepted)
        self.assertTrue(rec.rolled_back)
        self.assertIsNone(bank)
        np.testing.assert_array_equal(wd_ret, wd)


class Pillar4CrossExpertSharedSubspaceTests(unittest.TestCase):
    """Pillar 4: Cross-expert shared-subspace factorization + 3-tier fail-closed residual R_e gating."""

    def test_shared_subspace_extraction_dram_savings_and_three_tier_gating(self) -> None:
        synth = build_synthetic_qwen4_moe_layer(
            num_experts=24,
            d_model=256,
            d_ff=128,
            shared_rank=64,
            expert_noise_ratio=0.02,
            n_cal_tokens=64,
            n_val_tokens=16,
            seed=301,
        )
        # Inject 2 adversarial out-of-subspace experts (expert 22 = moderate orthogonal residual,
        # expert 23 = completely orthogonal heavy-tailed outlier) to prove fail-closed R_e gating!
        rng = np.random.default_rng(302)
        wg = synth["w_gate"].copy()
        wu = synth["w_up"].copy()
        wd = synth["w_down"].copy()
        wg[22] += (rng.standard_normal((128, 256)) * 0.08).astype(np.float32)
        wu[22] += (rng.standard_normal((128, 256)) * 0.08).astype(np.float32)
        # Heavy-tailed sparse outlier expert 23 orthogonal to U_true
        wg[23] = (rng.standard_t(df=3.0, size=(128, 256)) * 0.12).astype(np.float32)
        wu[23] = (rng.standard_t(df=3.0, size=(128, 256)) * 0.12).astype(np.float32)

        fisher = (1.0 + rng.uniform(0.0, 2.0, size=256)).astype(np.float32)
        bank, wd_perm = extract_cross_expert_shared_subspace(
            wg,
            wu,
            w_down=wd,
            activations=synth["activations"],
            val_activations=synth["val_activations"],
            fisher_diag=fisher,
            rank=64,
            top_k_reference=8,
            min_oos_cos=DEFAULT_SUBSPACE_MIN_OOS_COS,
            co_permute=True,
            fit_device="cpu",
            seed=303,
        )
        self.assertIsNotNone(wd_perm)
        self.assertLess(bank.orthonormality_max_err, 1e-10)
        self.assertTrue(bank.all_experts_passed_iq_gate())
        self.assertGreaterEqual(bank.min_oos_cos(), DEFAULT_SUBSPACE_MIN_OOS_COS)

        # Correlated experts (0..21) should accept Tier A (shared_only, zero residual R_e!)
        shared_only_normal = sum(1 for e in range(22) if bank.receipts[e].tier_code == SUBSPACE_TIER_SHARED_ONLY)
        self.assertGreaterEqual(shared_only_normal, 20)
        # Adversarial experts 22 & 23 MUST NOT silently ship degraded shared-only!
        self.assertIn(
            bank.receipts[23].tier_code,
            (SUBSPACE_TIER_SHARED_PLUS_LUT2_RESIDUAL, SUBSPACE_TIER_DENSE_FP8_ROLLBACK),
        )
        self.assertGreaterEqual(bank.receipts[23].final_oos_cos, DEFAULT_SUBSPACE_MIN_OOS_COS)

        dram = bank.active_dram_bytes_per_token(top_k=8)
        self.assertGreater(dram["dram_savings_vs_bf16_pct"], 60.0)
        self.assertGreater(dram["dram_savings_vs_fp8_pct"], 25.0)
        self.assertGreater(dram["flop_savings_pct"], 20.0)

        # End-to-end forward check across a mix of Tier A + adversarial experts
        x_val = synth["val_activations"][:4]
        eids = np.array([0, 1, 2, 22, 23], dtype=np.int32)
        tids = np.array([0, 1, 2, 3, 0], dtype=np.int32)
        h_hat = bank.forward_gate_up_swiglu(x_val, eids, token_ids=tids, backend="cpu")

        # Compare against exact ground truth (accounting for co-permutation row_perm!)
        rp = bank.c_gate_up_interleaved.row_perm
        h_ref = np.empty_like(h_hat)
        for s in range(len(eids)):
            e = int(eids[s])
            t = int(tids[s])
            xv = x_val[t].astype(np.float64)
            g = xv @ wg[e, rp[e], :].astype(np.float64).T
            u = xv @ wu[e, rp[e], :].astype(np.float64).T
            h_ref[s] = ((g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * u).astype(np.float32)

        cos = float(np.dot(h_ref.reshape(-1), h_hat.reshape(-1)) / (np.linalg.norm(h_ref) * np.linalg.norm(h_hat)))
        self.assertGreaterEqual(cos, DEFAULT_SUBSPACE_MIN_OOS_COS)


class Pillar3NativeCheckpointAndWiringTests(unittest.TestCase):
    """Pillar 3: Direct `.hlx_lut2` + `.hlx_fp8` checkpoint emission, SHA-256 tamper rejection, & runtime wiring."""

    def test_end_to_end_checkpoint_emit_load_lut2_compat_tamper_and_wiring(self) -> None:
        synth = build_synthetic_qwen4_moe_layer(
            num_experts=16,
            d_model=128,
            d_ff=64,
            shared_rank=32,
            expert_noise_ratio=0.02,
            n_cal_tokens=48,
            n_val_tokens=16,
            seed=401,
        )
        codesigner = CompressionTimeSpeedCodesigner(
            silicon_profile="rtx5090_sm120a",
            shared_rank=32,
            min_subspace_oos_cos=DEFAULT_SUBSPACE_MIN_OOS_COS,
            min_fp8_oos_cos=DEFAULT_FP8_MIN_OOS_COS,
            min_lut2_stage2_oos_cos=DEFAULT_LUT2_STAGE2_MIN_OOS_COS,
            min_e2e_oos_cos=DEFAULT_SUBSPACE_MIN_OOS_COS,
            lut2_group_size=64,
            lut2_batch_size=16,
            lut2_max_iters=8,
            fit_device="cpu",
            seed=401,
        )
        art = codesigner.compress_moe_layer(
            layer_idx=0,
            w_gate=synth["w_gate"],
            w_up=synth["w_up"],
            w_down=synth["w_down"],
            input_layernorm_weight=synth["input_layernorm_weight"],
            post_attention_layernorm_weight=synth["post_attention_layernorm_weight"],
            attn_or_deltanet_projections=synth["attn_projections"],
            attn_group_name="qkv",
            shared_mlp_projections=synth["shared_mlp_projections"],
            router_weight=synth["router_weight"],
            activations=synth["activations"],
            val_activations=synth["val_activations"],
            top_k=4,
        )
        self.assertTrue(art.all_gates_passed)
        self.assertGreaterEqual(art.e2e_moe_oos_cos, DEFAULT_SUBSPACE_MIN_OOS_COS)
        self.assertLess(art.rmsnorm_audit.max_abs_err, 1e-6)
        self.assertEqual(art.rmsnorm_audit.total_rmsnorm_launches_deleted, 2)
        self.assertGreater(art.dram_savings_vs_bf16_pct, 50.0)

        with tempfile.TemporaryDirectory(prefix="helix-w42d-ckpt-") as td:
            ckpt_dir = Path(td)
            manifest = emit_native_speed_codesign_checkpoint([art], ckpt_dir)
            self.assertEqual(manifest.schema_version, MANIFEST_SCHEMA)
            self.assertFalse(manifest.uses_tans)
            self.assertEqual(manifest.post_conversion_wait_s, 0.0)
            self.assertTrue(manifest.all_gates_passed)
            self.assertEqual(len(manifest.manifest_sha256), 64)

            # Verify emitted `.hlx_lut2` is 100% natively loadable by `LUT2LayerCacheStore` (Qwen4E8NativeRuntime)!
            store = LUT2LayerCacheStore(ckpt_dir, silicon_profile=manifest.lut2_hotconv_profile)
            self.assertEqual(store.list_cached_layers(), [0])
            lut2_loaded = store.load_layer(0, verify_integrity=True)
            self.assertTrue(lut2_loaded.all_experts_passed_iq_gate())
            lut2_loaded.close()

            # Verify full checkpoint reload parity & boot speed
            loaded = load_native_speed_codesign_checkpoint(ckpt_dir, verify_integrity=True)
            self.assertLess(loaded.projected_40l_load_time_s, 5.0)
            self.assertGreater(loaded.load_speedup_vs_tans_x, 100.0)

            x_norm = apply_rmsnorm_f64(
                synth["val_activations"][:4], art.folded_norm_weights["post_attention_layernorm"], qwen4_unit_offset=True
            ).astype(np.float32)
            eids = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
            tids = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
            rw = np.full((4, 2), 0.5, dtype=np.float32)
            y_orig = art.forward_moe(x_norm, eids, rw, token_ids=tids, backend="cpu")
            y_reload = loaded.layers[0].forward_moe(x_norm, eids, rw, token_ids=tids, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(y_orig - y_reload))), 1e-6)

            # Verify Qwen4E8NativeRuntime & stream_compress_hf_model wiring hooks
            class _DummyExpertModule:
                def __init__(self) -> None:
                    self.attached_lut2 = None

                def attach_cold_lut2_layer(self, conv_l, eng, device=None, min_oos_cos_floor=0.980, reclaim_old_cold=True):
                    self.attached_lut2 = conv_l
                    return True

            class _DummyRuntime:
                def __init__(self) -> None:
                    self.device = None
                    self._cold_lut2_engine = None
                    self.expert_modules = [_DummyExpertModule()]

            rt = _DummyRuntime()
            wire_info = codesigner.attach_to_qwen4_runtime(rt, checkpoint_dir=ckpt_dir)
            self.assertTrue(wire_info["attached"])
            self.assertEqual(wire_info["layers_attached"], 1)
            self.assertEqual(wire_info["lut2_expert_modules_attached"], 1)
            self.assertIsNotNone(rt.expert_modules[0].attached_lut2)
            self.assertIs(getattr(rt, "_speed_codesign_engine"), codesigner)

            stream_hook = codesigner.export_stream_compress_layer_hook(art)
            self.assertEqual(stream_hook["schema_version"], MANIFEST_SCHEMA)
            self.assertFalse(stream_hook["uses_tans"])
            self.assertTrue(stream_hook["gate_up_128b_interleaved"])
            self.assertTrue(stream_hook["all_gates_passed"])

            loaded.close()
            rt.expert_modules[0].attached_lut2.close()

            # Tamper test 1: corrupt 1 byte of `.hlx_fp8` shard -> fail-closed SpeedCodesignIntegrityError!
            fp8_path = ckpt_dir / "fp8_shards" / "layer_00.hlx_fp8"
            fp8_orig = fp8_path.read_bytes()
            fp8_tampered = bytearray(fp8_orig)
            fp8_tampered[-1] ^= 0xFF
            fp8_path.write_bytes(bytes(fp8_tampered))
            with self.assertRaises(SpeedCodesignIntegrityError):
                verify_speed_codesign_manifest(ckpt_dir, verify_files=True)
            fp8_path.write_bytes(fp8_orig)
            verify_speed_codesign_manifest(ckpt_dir, verify_files=True)

            # Tamper test 2: mutate manifest JSON field -> fail-closed SpeedCodesignIntegrityError!
            mpath = ckpt_dir / "speed_codesign_manifest.json"
            mdoc = json.loads(mpath.read_text(encoding="utf-8"))
            mdoc["uses_tans"] = True
            mpath.write_text(json.dumps(mdoc), encoding="utf-8")
            with self.assertRaises(SpeedCodesignIntegrityError):
                verify_speed_codesign_manifest(ckpt_dir, verify_files=False)

        art.close()

    def test_ocp_fp8_linear_fail_closed_fp16_rollback(self) -> None:
        rng = np.random.default_rng(402)
        w = (rng.standard_normal((32, 64)) * 0.1).astype(np.float32)
        x = rng.standard_normal((8, 64)).astype(np.float32)
        ok = quantize_ocp_fp8_linear("q_proj", w, calibration_x=x, min_oos_cos=DEFAULT_FP8_MIN_OOS_COS)
        self.assertTrue(ok.accepted_fp8)
        self.assertFalse(ok.rolled_back_fp16)
        self.assertGreaterEqual(ok.oos_cos, DEFAULT_FP8_MIN_OOS_COS)

        rb = quantize_ocp_fp8_linear("q_proj", w, calibration_x=x, min_oos_cos=0.9999999)
        self.assertFalse(rb.accepted_fp8)
        self.assertTrue(rb.rolled_back_fp16)
        self.assertIsNotNone(rb.fallback_fp16)


class BlackwellPTXAndLiveRTX5090Tests(unittest.TestCase):
    """Dual-silicon ptxas zero-spill `.cubin` proof (`sm_120a` + `sm_121a`) + live RTX 5090 `< 12 MB` E2E."""

    def test_ptxas_zero_spill_compilation_both_sm120a_and_sm121a(self) -> None:
        if not _ptxas_available_for(ARCH_RTX5090):
            self.skipTest("ptxas not available in this CPU-only environment")
        eng = SpeedCodesignCubinEngine()
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            if not _ptxas_available_for(arch):
                continue
            compiled = eng.compile_all(arch=arch, enforce_zero_spill=True)
            self.assertEqual(set(compiled.keys()), set(CODESIGN_CUBIN_KERNELS))
            for name, art in compiled.items():
                hdr = validate_cubin_elf(art.cubin_bytes)
                self.assertEqual(hdr["elf_machine"], EM_CUDA)
                self.assertEqual(art.stats.lmem_bytes, 0, f"{name}@{arch} has lmem spill!")
                self.assertEqual(art.stats.spill_store_bytes, 0, f"{name}@{arch} has spill stores!")
                self.assertEqual(art.stats.spill_load_bytes, 0, f"{name}@{arch} has spill loads!")
                self.assertTrue(art.stats.zero_spill, f"{name}@{arch} failed zero_spill!")

    def test_live_rtx5090_cubin_kernel_parity_under_12mb_vram(self) -> None:
        if not _cuda_available():
            self.skipTest("CUDA GPU not available")
        import gc
        import torch

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        _ = torch.empty(1, device=dev)
        del _
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        eng = SpeedCodesignCubinEngine()
        eng.warmup(device_ordinal=0)

        rng = np.random.default_rng(501)
        # 1. Shared-subspace projection `.cubin` (FP32 + FP16 U_shared_t + non-multiple-of-4 tail K=131)
        for u_dt in (torch.float32, torch.float16):
            for k_dim in (256, 131):
                m_dim, r_dim = 4, 64
                x_np = rng.standard_normal((m_dim, k_dim)).astype(np.float32)
                u_np = (rng.standard_normal((r_dim, k_dim)) * 0.1).astype(np.float32)
                x_g = torch.from_numpy(x_np).to(dev)
                u_g = torch.from_numpy(u_np).to(device=dev, dtype=u_dt)
                z_g = eng.shared_subspace_proj(x_g, u_g, backend="cuda", synchronize=True)
                u_ref = u_g.detach().to("cpu", dtype=torch.float64).numpy()
                z_ref = x_np.astype(np.float64) @ u_ref.T
                err = float(np.max(np.abs(z_g.detach().to("cpu").numpy() - z_ref)))
                self.assertLessEqual(err, 1e-4, f"shared_subspace_proj err={err} for dt={u_dt}, K={k_dim}")

        # 2. Fused 128B cache-line-interleaved FP8 Gate+Up SwiGLU `.cubin` (aligned K=128 & tail K=96,
        #    with/without residual_bias, and negative sentinel expert_id = -1)
        for k_dim in (128, 96):
            e_cnt, d_ff = 8, 64
            wg = (rng.standard_normal((e_cnt, d_ff, k_dim)) * 0.1).astype(np.float32)
            wu = (rng.standard_normal((e_cnt, d_ff, k_dim)) * 0.1).astype(np.float32)
            bank, _, rec = pack_cacheline_interleaved_gate_up(wg, wu, dtype_kind="fp8_e4m3fn", co_permute=True)
            self.assertTrue(rec.accepted)
            assert bank is not None
            bank_g = bank.to_torch(dev)

            x_np = rng.standard_normal((3, k_dim)).astype(np.float32)
            eids_np = np.array([0, 3, -1, 7, 2, 5], dtype=np.int32)
            tids_np = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
            rb_np = (rng.standard_normal((6, d_ff, 2)) * 0.05).astype(np.float32)

            x_g = torch.from_numpy(x_np).to(dev)
            eids_g = torch.from_numpy(eids_np).to(dev)
            tids_g = torch.from_numpy(tids_np).to(dev)
            rb_g = torch.from_numpy(rb_np).to(dev)

            for use_rb in (False, True):
                y_g = eng.interleaved_fp8_gate_up_swiglu(
                    x_g,
                    bank_g,
                    eids_g,
                    token_ids=tids_g,
                    residual_bias=(rb_g if use_rb else None),
                    backend="cuda",
                    synchronize=True,
                )
                y_ref = fused_interleaved_gate_up_swiglu_ref(
                    x_np, bank, eids_np, token_ids=tids_np, residual_bias=(rb_np if use_rb else None)
                )
                y_cpu = y_g.detach().to("cpu").numpy()
                # Sentinel slot 2 (eid = -1) MUST be exact zero!
                self.assertEqual(float(np.max(np.abs(y_cpu[2]))), 0.0)
                err = float(np.max(np.abs(y_cpu - y_ref)))
                self.assertLessEqual(err, 1e-4, f"interleaved_swiglu err={err} for K={k_dim}, rb={use_rb}")

        # 3. Zero-workspace FP8 MoE GEMV `.cubin` (`hlx_codesign_fp8_moe_gemv_f32`, aligned + tail + skip_neg_leave_out!)
        for k_dim in (128, 99):
            e_cnt, n_rows = 8, 64
            w_f32 = (rng.standard_normal((e_cnt, n_rows, k_dim)) * 0.1).astype(np.float32)
            # Per-row FP8 encode via torch native E4M3FN
            amax = np.max(np.abs(w_f32), axis=-1)
            sc_np = np.where(amax > 1e-12, amax / 448.0, 1.0).astype(np.float32)
            w_u8_np = (
                torch.from_numpy(np.clip(w_f32 / sc_np[..., None], -448.0, 448.0))
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .numpy()
            )
            x_np = rng.standard_normal((3, k_dim)).astype(np.float32)
            eids_np = np.array([0, -1, 4, 7], dtype=np.int32)
            tids_np = np.array([0, 1, 2, 0], dtype=np.int32)
            out_init = np.full((4, n_rows), 7.25, dtype=np.float32)

            out_g = torch.from_numpy(out_init.copy()).to(dev)
            y_g = eng.fp8_moe_gemv(
                torch.from_numpy(x_np).to(dev),
                torch.from_numpy(w_u8_np).to(dev),
                torch.from_numpy(sc_np).to(dev),
                torch.from_numpy(eids_np).to(dev),
                token_ids=torch.from_numpy(tids_np).to(dev),
                out=out_g,
                skip_neg_leave_out=True,
                backend="cuda",
                synchronize=True,
            )
            y_ref = eng.fp8_moe_gemv(
                x_np, w_u8_np, sc_np, eids_np, token_ids=tids_np, out=out_init.copy(), skip_neg_leave_out=True, backend="cpu"
            )
            y_cpu = y_g.detach().to("cpu").numpy()
            # Slot 1 (eid = -1) with skip_neg_leave_out=True MUST preserve existing 7.25 exactly!
            np.testing.assert_allclose(y_cpu[1], 7.25, atol=0.0)
            err = float(np.max(np.abs(y_cpu - y_ref)))
            self.assertLessEqual(err, 1e-4, f"fp8_moe_gemv err={err} for K={k_dim}")

        peak_bytes = int(torch.cuda.max_memory_allocated(dev))
        self.assertLess(peak_bytes, DEFAULT_VRAM_BUDGET_BYTES, f"Peak VRAM {peak_bytes} >= 12 MB!")
        gc.collect()
        torch.cuda.empty_cache()

    def test_live_rtx5090_end_to_end_synthetic_qwen4_moe_64x512x256_under_12mb(self) -> None:
        if not _cuda_available():
            self.skipTest("CUDA GPU not available")
        report = run_live_codesign_benchmark(
            num_experts=64,
            d_model=512,
            d_ff=256,
            top_k=8,
            shared_rank=64,
            m_tokens=4,
            iters=40,
            warmup=8,
            device="cuda",
            vram_budget_bytes=DEFAULT_VRAM_BUDGET_BYTES,
            seed=42,
        )
        print("\n[Wave 42D Live RTX 5090 Telemetry]", json.dumps(report, indent=2))
        self.assertEqual(report["device"], "cuda:0")
        self.assertTrue(report["within_vram_budget"], f"Exceeded 12 MB VRAM: {report['peak_vram_mb']} MB")
        self.assertLess(report["peak_vram_mb"], 12.0)
        self.assertTrue(report["all_gates_passed"])
        self.assertGreaterEqual(report["e2e_moe_oos_cos"], DEFAULT_SUBSPACE_MIN_OOS_COS)
        self.assertGreaterEqual(report["live_forward_oos_cos"], DEFAULT_SUBSPACE_MIN_OOS_COS)
        self.assertLessEqual(report["rmsnorm_max_abs_err"], DEFAULT_ALGEBRAIC_PARITY_TOL)
        self.assertLessEqual(report["gate_up_interleave_max_abs_err"], DEFAULT_ALGEBRAIC_PARITY_TOL)
        self.assertGreater(report["dram_savings_vs_bf16_pct"], 60.0)
        self.assertGreater(report["dram_savings_vs_fp8_pct"], 25.0)
        self.assertLess(report["projected_40l_load_time_s"], 5.0)
        self.assertGreater(report["measured_load_speedup_vs_tans_x"], 5.0)
        self.assertGreater(report["forward_speedup_vs_naive_bf16_x"], 1.5)
        self.assertGreater(report["forward_speedup_vs_tans_x"], 10.0)
        for kname in CODESIGN_CUBIN_KERNELS:
            self.assertTrue(report["cubin_kernels"][kname]["zero_spill"])

    def test_live_rtx5090_pure_stage2_lut2_341tbs_dispatch_under_8mb_vram(self) -> None:
        """Verify live RTX 5090 pure Stage-2 `.hlx_lut2` (min_oos_cos >= 0.985) + shared-subspace dispatch (< 8 MB VRAM!)."""
        if not _cuda_available():
            self.skipTest("CUDA GPU not available")
        import gc
        import torch

        synth = build_synthetic_qwen4_moe_layer(
            num_experts=64,
            d_model=512,
            d_ff=256,
            shared_rank=64,
            expert_noise_ratio=0.02,
            n_cal_tokens=64,
            n_val_tokens=16,
            seed=707,
        )
        codesigner = CompressionTimeSpeedCodesigner(
            silicon_profile="rtx5090_sm120a",
            shared_rank=64,
            min_subspace_oos_cos=DEFAULT_SUBSPACE_MIN_OOS_COS,
            min_fp8_oos_cos=DEFAULT_FP8_MIN_OOS_COS,
            min_lut2_stage2_oos_cos=DEFAULT_LUT2_STAGE2_MIN_OOS_COS,
            min_e2e_oos_cos=DEFAULT_LUT2_STAGE2_MIN_OOS_COS,  # Keep 100% pure Stage-2 LUT2 (`4.125 bpw`)!
            lut2_group_size=64,
            lut2_batch_size=16,
            lut2_max_iters=8,
            lut2_subsample=4096,
            fit_device="cpu",
            seed=707,
        )
        art = codesigner.compress_moe_layer(
            layer_idx=0,
            w_gate=synth["w_gate"],
            w_up=synth["w_up"],
            w_down=synth["w_down"],
            post_attention_layernorm_weight=synth["post_attention_layernorm_weight"],
            activations=synth["activations"],
            val_activations=synth["val_activations"],
            top_k=8,
        )
        self.assertTrue(art.all_gates_passed)
        self.assertEqual(len(art.down_lut2_layer.warm_fp8_expert_ids), 0, "Expected 100% pure LUT2 Stage-1/2!")
        self.assertGreaterEqual(art.e2e_moe_oos_cos, DEFAULT_LUT2_STAGE2_MIN_OOS_COS)

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        _ = torch.empty(1, device=dev)
        del _
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        art_gpu = art.to_torch(dev, move_down_only=True)
        x_norm = apply_rmsnorm_f64(
            synth["val_activations"][:4], art.folded_norm_weights["post_attention_layernorm"], qwen4_unit_offset=True
        ).astype(np.float32)
        eids = np.tile(np.arange(8, dtype=np.int32), 4)
        tids = np.repeat(np.arange(4, dtype=np.int32), 8)
        rw = np.full((4, 8), 0.125, dtype=np.float32)

        y_gpu = art_gpu.forward_moe(
            torch.from_numpy(x_norm).to(dev),
            torch.from_numpy(eids).to(dev),
            torch.from_numpy(rw).to(dev),
            token_ids=torch.from_numpy(tids).to(dev),
            backend="cuda",
            synchronize=True,
        )
        y_cpu = art.forward_moe(x_norm, eids, rw, token_ids=tids, backend="cpu")
        max_diff = float(np.max(np.abs(y_gpu.detach().to("cpu").numpy() - y_cpu)))
        self.assertLessEqual(max_diff, 1e-3, f"GPU vs CPU pure LUT2 diff={max_diff}")

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
        print(f"\n[Wave 42D Live RTX 5090 Pure Stage-2 LUT2] s2={len(art.down_lut2_layer.stage2_expert_ids)}, fp8=0, e2e_cos={art.e2e_moe_oos_cos:.6f}, peak_vram={peak_mb:.3f} MB (< 8.0 MB), gpu_cpu_diff={max_diff:.3e}")
        self.assertLess(peak_mb, 8.0, f"Pure Stage-2 LUT2 exceeded 8 MB: {peak_mb:.3f} MB")

        del art_gpu, y_gpu
        art.close()
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
