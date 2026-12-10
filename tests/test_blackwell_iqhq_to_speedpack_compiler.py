"""Wave 43E tests for GPU-Accelerated Post-Compression `IQHQ -> SpeedPack` Compiler.

Covers both CPU-only deterministic tests (`CUDA_VISIBLE_DEVICES=""`) and live RTX 5090
(`sm_120a`) CUDA zero-spill `.cubin` + Qwen4-scale transcode verification tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import numpy as np
import pytest

from qwen_learning import blackwell_iqhq_to_speedpack_compiler as sp


def _cuda_available_for_tests() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None and raw.strip() in ("", "-1"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. Hygiene, Lazy Imports, & CLI Zero-Torch Checks
# =============================================================================
class TestHygieneAndProfiles:
    def test_module_hygiene_lf_and_zero_unregistered_helix_tokens(self) -> None:
        src_path = Path(sp.__file__).resolve()
        raw = src_path.read_bytes()
        assert raw.count(b"\r") == 0, "Module must have strict LF line endings (CR=0)"
        assert raw.endswith(b"\n"), "Module must end with a trailing newline"
        text = raw.decode("utf-8")
        tokens = set(re.findall(r"HELIX_[A-Z0-9_]+", text))
        assert tokens == set(), f"Found unregistered HELIX_* tokens: {sorted(tokens)}"

    def test_lazy_imports_zero_torch_triton_transformers(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_iqhq_to_speedpack_compiler as m; "
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert not bad, f'Eager heavy imports found: {bad}'; "
            "print('OK', m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}\n{proc.stdout}"
        assert "OK" in proc.stdout

    def test_cli_estimate_only_zero_torch(self) -> None:
        code = (
            "import sys; "
            "from qwen_learning.blackwell_iqhq_to_speedpack_compiler import main; "
            "rc = main(['--estimate-only', '--profile', 'rtx5090_sm120a']); "
            "assert rc == 0; "
            "assert 'torch' not in sys.modules"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}\n{proc.stdout}"
        payload = json.loads(proc.stdout)
        assert payload["profile_name"] == "rtx5090_sm120a"
        assert payload["within_vram_budget"] is True
        assert payload["total_vram_gib"] <= 28.0
        assert payload["estimated_decode_speedup_vs_bf16"] > 2.0
        assert payload["estimated_cold_speedup_vs_raw_e8"] > 5.0

    def test_dual_silicon_profiles_and_budgets(self) -> None:
        p5090 = sp.select_speedpack_silicon_profile("rtx5090_sm120a")
        pspark = sp.select_speedpack_silicon_profile("dgx_spark_sm121a")
        pspark_fp8 = sp.select_speedpack_silicon_profile("dgx_spark_sm121a_unified_fp8")

        assert p5090.arch == "sm_120a" and p5090.vram_budget_gib == 28.0
        assert p5090.warm_layout == "nvfp4_tma128"
        assert pspark.arch == "sm_121a" and pspark.vram_budget_gib == 96.0
        assert pspark.warm_layout == "fp8_tma128"
        assert pspark_fp8.cold_layout == "ocp_fp8"

        est5090 = sp.estimate_qwen4_speedpack_vram_and_speed(p5090)
        est_spark = sp.estimate_qwen4_speedpack_vram_and_speed(pspark)
        assert est5090["within_vram_budget"] is True
        assert est5090["total_vram_gib"] <= 28.0
        assert est5090["instant_boot_under_2p5s"] is True
        assert est_spark["within_vram_budget"] is True
        assert est_spark["total_vram_gib"] <= 96.0


# =============================================================================
# 2. PTX Emission & Bit-Exact E8-2bit Decode / Transcode CPU Reference
# =============================================================================
class TestPTXAndE8Reference:
    def test_ptx_emission_both_blackwell_targets(self) -> None:
        for arch, expected_ver in (("sm_120a", "8.7"), ("sm_121a", "8.8")):
            ptx_deq = sp.emit_e8_2bit_dequant_ptx(arch=arch)
            ptx_tr = sp.emit_e8_2bit_to_lut2_transcode_ptx(arch=arch)
            assert f".version {expected_ver}" in ptx_deq
            assert f".target {arch}" in ptx_deq
            assert ".visible .entry hlx_e8_2bit_dequant_f32" in ptx_deq
            assert f".version {expected_ver}" in ptx_tr
            assert f".target {arch}" in ptx_tr
            assert ".visible .entry hlx_e8_2bit_to_lut2_transcode_f32" in ptx_tr
            assert ".shared .align 4 .f32 s_cb0[16];" in ptx_tr

    def test_cpu_voronoi_decode_matches_e8_lattice_compressor(self) -> None:
        import torch
        from qwen_learning.e8_lattice_compressor import _unpack_u16_to_u2_8, _voronoi_decode_e8

        rng = np.random.default_rng(123)
        codes_u16 = rng.integers(0, 65536, size=(3, 16, 8), dtype=np.uint16)
        scales = rng.uniform(0.02, 0.06, size=(3, 16)).astype(np.float32)

        got = sp._voronoi_decode_e8_2bit_cpu_np(codes_u16, scales, shift_val=sp.VORONOI_SHIFT_VAL)
        # Canonical reference from e8_lattice_compressor
        u16_t = torch.from_numpy(codes_u16.view(np.int16)).view(torch.uint16)
        k_mod = _unpack_u16_to_u2_8(u16_t.reshape(-1)).view(3 * 16, 8, 8)
        ref = _voronoi_decode_e8(
            k_mod,
            row_scales=torch.from_numpy(scales.reshape(-1)),
            modulus=4,
            shift_val=sp.VORONOI_SHIFT_VAL,
        ).view(3, 16, 64).numpy()

        max_err = float(np.max(np.abs(got - ref)))
        assert max_err <= 1e-5, f"E8 decode parity drift: {max_err}"

    def test_cpu_fused_transcode_reference_matches_lut2_unpack(self) -> None:
        from qwen_learning.blackwell_lut_tensorcore_gemm import unpack_pair_indices_u32

        rng = np.random.default_rng(77)
        codes_u16 = rng.integers(0, 65536, size=(2, 8, 16), dtype=np.uint16)
        rs = rng.uniform(0.02, 0.05, size=(2, 8)).astype(np.float32)
        gs = rng.uniform(0.02, 0.05, size=(2, 8, 2)).astype(np.float32)
        cb_f32 = rng.normal(0.0, 1.0, size=(2, 16, 2)).astype(np.float32)
        cb_u32 = sp._pack_codebook_f16x2_torch(cb_f32)

        packed = sp._e8_2bit_to_lut2_transcode_cpu_np(codes_u16, rs, gs, cb_u32, group_size=64)
        assert packed.shape == (2, 8, 8)
        assert packed.dtype == np.uint32
        unpacked = unpack_pair_indices_u32(packed[0], 64)
        assert unpacked.shape == (8, 64)
        assert int(unpacked.min()) >= 0 and int(unpacked.max()) <= 15


# =============================================================================
# 3. Pass 1 — GPU/CPU `e8_2bit -> .hlx_lut2` Transcoder & Fail-Closed IQ Gate
# =============================================================================
class TestPass1LUT2Transcoder:
    def test_pass1_transcode_and_wave38c_cache_compatibility(self, tmp_path: Path) -> None:
        from qwen_learning.blackwell_lut2_moe_hotconverter import LUT2LayerCacheStore

        bundle = sp.build_synthetic_iqhq_layer_bundle(
            layer_idx=0,
            num_experts=16,
            num_hero=2,
            num_warm=4,
            hidden_dim=128,
            intermediate_dim=64,
            include_e8_encoded_cold=True,
            use_hadamard_cold=True,
            seed=101,
        )
        converted, rec = sp.gpu_transcode_cold_e8_to_lut2_layer(
            layer_idx=0,
            num_experts=bundle.num_experts,
            cold_expert_ids=bundle.cold_expert_ids,
            w_up_source=None,
            w_down_source=None,
            w_gate_source=None,
            e8_encoded_up=bundle.cold_e8_up,
            e8_encoded_down=bundle.cold_e8_down,
            e8_encoded_gate=bundle.cold_e8_gate,
            activations=bundle.calibration_x,
            val_activations=bundle.val_x,
            output_dir=tmp_path,
            profile=sp.RTX5090_SPEEDPACK_PROFILE,
            min_oos_cos=0.990,
            min_oos_cos_floor=0.985,
            device="cpu",
            batch_size=8,
            seed=101,
        )
        assert rec.all_passed_iq_gate is True
        assert rec.min_oos_cos >= 0.990
        assert rec.mean_oos_cos >= rec.min_oos_cos
        assert Path(rec.lut2_cache_path).is_file()

        # Must reload cleanly through Wave 38C `LUT2LayerCacheStore` with dual SHA-256 verification!
        store = LUT2LayerCacheStore(tmp_path, silicon_profile=sp.RTX5090_SPEEDPACK_PROFILE.lut2_hotconv_profile)
        assert store.has_layer(0, expected_config_fingerprint=converted.config_fingerprint, verify_integrity=True)
        reloaded = store.load_layer(0, expected_config_fingerprint=converted.config_fingerprint, verify_integrity=True)
        try:
            assert reloaded.all_experts_passed_iq_gate() is True
            assert len(reloaded.cold_expert_ids) == 10
        finally:
            reloaded.close()

    def test_pass1_outlier_triggers_fp8_safety_escalation_zero_iq_loss(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(55)
        w_up = rng.standard_normal((4, 64, 128)).astype(np.float32) * 0.03
        w_dn = rng.standard_normal((4, 128, 64)).astype(np.float32) * 0.03
        w_gt = rng.standard_normal((4, 64, 128)).astype(np.float32) * 0.03
        # Inject extreme heavy-tailed spikes into expert 0 to force fail-closed FP8 safety escalation!
        w_up[0, 0, 0] = 50.0
        w_up[0, 1, 17] = -45.0
        w_dn[0, 5, 3] = 40.0

        x = rng.standard_normal((48, 128)).astype(np.float32)
        converted, rec = sp.gpu_transcode_cold_e8_to_lut2_layer(
            layer_idx=1,
            num_experts=4,
            cold_expert_ids=[0, 1, 2, 3],
            w_up_source=w_up,
            w_down_source=w_dn,
            w_gate_source=w_gt,
            activations=x[:32],
            val_activations=x[32:],
            output_dir=tmp_path,
            profile=sp.RTX5090_SPEEDPACK_PROFILE,
            min_oos_cos=0.992,
            min_oos_cos_floor=0.985,
            device="cpu",
            batch_size=4,
            seed=55,
        )
        assert rec.all_passed_iq_gate is True
        assert rec.min_oos_cos >= 0.992
        assert 0 in converted.warm_fp8_expert_ids
        assert rec.fp8_escalated_count >= 1

    def test_pass1_rejects_threshold_below_floor(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(9)
        w = rng.standard_normal((2, 64, 128)).astype(np.float32) * 0.02
        with pytest.raises(sp.SpeedPackIQGateError):
            sp.gpu_transcode_cold_e8_to_lut2_layer(
                layer_idx=0,
                num_experts=2,
                cold_expert_ids=[0, 1],
                w_up_source=w,
                w_down_source=w.transpose(0, 2, 1),
                output_dir=tmp_path,
                min_oos_cos=0.950,
                min_oos_cos_floor=0.985,
                device="cpu",
            )


# =============================================================================
# 4. Pass 2 — Exact Mathematical RMSNorm Folding / Absorption Analysis
# =============================================================================
class TestPass2RMSNormFolding:
    def test_qwen4_zero_centered_and_standard_rmsnorm_exact_parity(self) -> None:
        rng = np.random.default_rng(2026)
        d = 256
        x = rng.standard_normal((24, d)).astype(np.float32)
        projs = {
            "q_proj": rng.standard_normal((d, d)).astype(np.float32) * 0.04,
            "k_proj": rng.standard_normal((64, d)).astype(np.float32) * 0.04,
            "v_proj": rng.standard_normal((64, d)).astype(np.float32) * 0.04,
        }
        for zero_centered in (True, False):
            gamma = (
                rng.normal(0.0, 0.25, size=(d,)).astype(np.float32)
                if zero_centered
                else rng.uniform(0.5, 1.8, size=(d,)).astype(np.float32)
            )
            folded, id_norm, rec = sp.fold_rmsnorm_into_linear_exact(
                gamma,
                projs,
                norm_name="input_layernorm",
                zero_centered=zero_centered,
                calibration_x=x,
                parity_tol=1e-5,
                strict=True,
            )
            assert rec.passed_parity is True
            assert rec.max_abs_err <= 1e-5
            assert rec.min_cos >= 0.9999999
            assert rec.eliminated_elementwise_passes == 1
            expected_id = 0.0 if zero_centered else 1.0
            assert np.allclose(id_norm, expected_id)
            # Independent check on unseen test batch
            x_test = rng.standard_normal((12, d)).astype(np.float64)
            y_orig = sp.apply_qwen4_rmsnorm_f64(x_test, gamma, zero_centered=zero_centered) @ projs["q_proj"].astype(np.float64).T
            y_fold = sp.apply_qwen4_rmsnorm_f64(x_test, id_norm, zero_centered=zero_centered) @ folded["q_proj"].astype(np.float64).T
            assert float(np.max(np.abs(y_orig - y_fold))) <= 1e-5

    def test_absorption_analyzer_classifies_foldable_and_non_foldable_sites(self) -> None:
        rng = np.random.default_rng(33)
        norms = {
            "model.layers.0.input_layernorm.weight": rng.normal(0.0, 0.1, size=(128,)).astype(np.float32),
            "model.layers.0.post_attention_layernorm.weight": rng.normal(0.0, 0.1, size=(128,)).astype(np.float32),
            "model.layers.0.self_attn.q_norm.weight": rng.normal(0.0, 0.1, size=(64,)).astype(np.float32),
            "model.norm.weight": rng.normal(0.0, 0.1, size=(128,)).astype(np.float32),
        }
        groups = {
            "model.layers.0.input_layernorm.weight": ["q_proj", "k_proj", "v_proj"],
            "model.layers.0.post_attention_layernorm.weight": ["router", "missing_expert_up"],
            "model.norm.weight": ["lm_head"],
        }
        analyses = sp.analyze_layer_rmsnorm_absorption(
            norms,
            consumer_groups=groups,
            present_projection_keys=["q_proj", "k_proj", "v_proj", "router", "lm_head"],
            zero_centered=True,
            tied_lmhead_to_embed=True,
        )
        by_name = {a.norm_name: a for a in analyses}
        assert by_name["model.layers.0.input_layernorm.weight"].foldable is True
        assert by_name["model.layers.0.self_attn.q_norm.weight"].foldable is False
        assert by_name["model.layers.0.self_attn.q_norm.weight"].reason == "non_foldable_pre_rope"
        assert by_name["model.layers.0.post_attention_layernorm.weight"].foldable is False
        assert "incomplete_consumer_set" in by_name["model.layers.0.post_attention_layernorm.weight"].reason
        assert by_name["model.norm.weight"].foldable is False
        assert by_name["model.norm.weight"].reason == "skipped_tied_lmhead_embeddings"

    def test_strict_parity_gate_fails_closed(self) -> None:
        rng = np.random.default_rng(4)
        gamma = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
        w = rng.standard_normal((64, 64)).astype(np.float32) * 100.0
        with pytest.raises(sp.SpeedPackParityError):
            sp.fold_rmsnorm_into_linear_exact(gamma, {"proj": w}, parity_tol=1e-12, strict=True)


# =============================================================================
# 5. Pass 3 — Pre-Baked `.hlx_lmhead` & Hot-65K `.hlx_ple`
# =============================================================================
class TestPass3LMHeadAndPLE:
    def test_prebake_lmhead_integrates_with_wave42e_loader(self, tmp_path: Path) -> None:
        from qwen_learning.blackwell_compressed_lmhead_bnb_codesign import CompressedLMHeadBnBLoader

        rng = np.random.default_rng(42)
        w_lm = rng.standard_normal((512, 128)).astype(np.float32) * 0.05
        art, saved_path, rec = sp.prebake_compressed_lmhead(
            w_lm,
            tmp_path,
            profile="rtx5090_sm120a",
            num_clusters=16,
            subspace_rank=4,
            seed=42,
        )
        assert saved_path.is_file()
        assert saved_path.name == "lm_head_rtx5090_sm120a.hlx_lmhead"
        assert rec["oos_cos"] >= 0.9995
        assert rec["zero_startup_clustering"] is True

        # Must be auto-discovered and loaded cleanly by Wave 42E `CompressedLMHeadBnBLoader`!
        disc = CompressedLMHeadBnBLoader.discover_artifact(tmp_path, profile="rtx5090_sm120a")
        assert disc == saved_path
        loader = CompressedLMHeadBnBLoader(saved_path, expected_config_fingerprint=art.config_fingerprint)
        v_rec = loader.verify(verify_payload_sha256=True)
        assert v_rec["verified"] is True

    def test_hot65k_ple_emit_hash_lookup_and_tamper_detection(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(88)
        # Dense (V=256, L=4, D=64) PLE source
        ple_dense = rng.standard_normal((256, 4, 64)).astype(np.float32) * 0.1
        art, saved_path, rec = sp.emit_hot65k_ple_artifact(
            ple_dense,
            tmp_path,
            profile="rtx5090_sm120a",
            target_hot_entries=128,
        )
        assert saved_path.is_file()
        assert saved_path.name == "ple_hot65k_rtx5090_sm120a.hlx_ple"
        assert rec["oos_cos"] >= 0.995
        assert rec["hot_entries"] == 128

        loaded = sp.load_hlx_ple_artifact(saved_path, verify_integrity=True)
        assert loaded.hot_entries == 128
        assert loaded.hash_capacity == 256
        # Verify O(1) Wellons hash lookup finds EVERY hot token ID accurately
        mask = loaded.hash_capacity - 1
        for expected_slot, tid in enumerate(loaded.hot_token_ids.tolist()):
            pos = sp._ple_hash_u32(tid) & mask
            found = -1
            for _ in range(loaded.hash_capacity):
                if int(loaded.hash_keys[pos]) == tid:
                    found = int(loaded.hash_slots[pos])
                    break
                pos = (pos + 1) & mask
            assert found == expected_slot

        # Also test `ple_e8_2bit` packed source input!
        e8_ple = {
            "codes_u16": rng.integers(0, 65536, size=(128, 8), dtype=np.uint16),
            "row_scales": rng.uniform(0.02, 0.05, size=(128,)).astype(np.float32),
            "mean_f32": rng.normal(0.0, 0.01, size=(64,)).astype(np.float32),
            "orig_dim": 64,
        }
        _art2, p2, rec2 = sp.emit_hot65k_ple_artifact(
            e8_ple, tmp_path, profile="dgx_spark_sm121a", target_hot_entries=64
        )
        assert p2.name == "ple_hot65k_dgx_spark_sm121a.hlx_ple"
        assert rec2["oos_cos"] >= 0.995

        # 1-byte tamper in `.hlx_ple` payload MUST fail closed!
        raw = bytearray(saved_path.read_bytes())
        raw[-1] ^= 0x01
        saved_path.write_bytes(bytes(raw))
        with pytest.raises(sp.SpeedPackIntegrityError):
            sp.verify_hlx_ple_file(saved_path, verify_payload_sha256=True)


# =============================================================================
# 6. Pass 4 — 128B TMA Slabs & Hero/Warm/Cold Tier/Slot Tables
# =============================================================================
class TestPass4TMASlabsAndSlotLUTs:
    def test_fp8_and_nvfp4_tma128_slabs_roundtrip_and_alignment(self) -> None:
        rng = np.random.default_rng(19)
        w = rng.standard_normal((4, 32, 160)).astype(np.float32) * 0.04  # non-128-multiple K=160!

        fp8_slab = sp.pack_fp8_tma128_slab(w, name="hero_up")
        assert fp8_slab.padded_k == 256
        assert (fp8_slab.row_stride_bytes % 128) == 0
        assert fp8_slab.tma_swizzle_mode == "SWIZZLE_128B"
        assert fp8_slab.oos_cos >= 0.999
        deq_fp8 = sp.dequantize_fp8_tma128_slab(fp8_slab)
        assert deq_fp8.shape == w.shape
        cos_fp8, _, _ = sp._compute_metrics_f64(w, deq_fp8)
        assert cos_fp8 >= 0.999

        nv4_slab = sp.pack_nvfp4_tma128_slab(w, name="warm_up")
        assert nv4_slab.padded_k == 256
        assert (nv4_slab.row_stride_bytes % 128) == 0
        assert nv4_slab.tma_swizzle_mode == "SWIZZLE_128B"
        assert nv4_slab.oos_cos >= 0.990
        deq_nv4 = sp.dequantize_nvfp4_tma128_slab(nv4_slab)
        assert deq_nv4.shape == w.shape
        cos_nv4, _, _ = sp._compute_metrics_f64(w, deq_nv4)
        assert cos_nv4 >= 0.990

    def test_tier_and_slot_luts_256_experts_full_coverage(self) -> None:
        routing = sp.build_layer_tier_and_slot_luts(
            layer_idx=0,
            num_experts=256,
            hero_expert_ids=list(range(0, 16)),
            warm_expert_ids=list(range(16, 64)),
            cold_stage1_ids=list(range(64, 200)),
            cold_stage2_ids=list(range(200, 250)),
            cold_fp8_ids=list(range(250, 256)),
        )
        assert routing.tier_lut.shape == (256,)
        assert routing.slot_lut.shape == (256,)
        assert bool((routing.tier_lut >= 0).all())
        assert bool((routing.slot_lut >= 0).all())
        assert int(routing.tier_lut[0]) == sp.TIER_HERO_FP8 and int(routing.slot_lut[0]) == 0
        assert int(routing.tier_lut[16]) == sp.TIER_WARM_NVFP4 and int(routing.slot_lut[16]) == 0
        assert int(routing.tier_lut[64]) == sp.TIER_COLD_LUT2_STAGE1 and int(routing.slot_lut[64]) == 0
        assert int(routing.tier_lut[200]) == sp.TIER_COLD_LUT2_STAGE2 and int(routing.cold_s2_slot_lut[200]) == 0
        assert int(routing.cold_s1_slot_lut[200]) == 136
        assert int(routing.tier_lut[250]) == sp.TIER_COLD_ESCALATED_FP8 and int(routing.slot_lut[250]) == 0
        assert int(routing.runtime_tier_lut[0]) == sp.RUNTIME_TIER_HERO
        assert int(routing.runtime_tier_lut[16]) == sp.RUNTIME_TIER_WARM
        assert int(routing.runtime_tier_lut[64]) == sp.RUNTIME_TIER_COLD


# =============================================================================
# 7. End-to-End 4-Pass Compiler, Verification Gate, Tamper, & Runtime Attach
# =============================================================================
class TestEndToEndSpeedPackAndRuntimeAttach:
    @pytest.mark.parametrize("profile_name", ("rtx5090_sm120a", "dgx_spark_sm121a"))
    def test_full_4pass_compile_verify_tamper_and_attach(self, tmp_path: Path, profile_name: str) -> None:
        rng = np.random.default_rng(4305)
        bundles = [
            sp.build_synthetic_iqhq_layer_bundle(
                layer_idx=li,
                num_experts=16,
                num_hero=2,
                num_warm=4,
                hidden_dim=128,
                intermediate_dim=64,
                include_e8_encoded_cold=True,
                use_hadamard_cold=False,
                seed=4305 + li,
            )
            for li in range(2)
        ]
        lm_w = rng.standard_normal((256, 128)).astype(np.float32) * 0.04
        ple_w = rng.standard_normal((128, 2, 64)).astype(np.float32) * 0.08

        out_dir = tmp_path / f"speedpack_{profile_name}"
        compiler = sp.BlackwellIQHQSpeedPackCompiler(
            profile=profile_name,
            device="cpu",
            min_oos_cos=0.990,
            batch_size=8,
            seed=4305,
        )
        res = compiler.compile_layer_bundles(
            bundles,
            out_dir,
            lm_head_weight=lm_w,
            lm_head_num_clusters=8,
            lm_head_subspace_rank=4,
            ple_source=ple_w,
            ple_target_hot_entries=64,
            verify_after_compile=True,
        )
        assert res.verification is not None and res.verification.ok is True
        assert res.verification.dual_sha256_verified is True
        assert res.verification.manifest_sha256_verified is True
        assert res.verification.layers_verified == 2
        assert res.verification.artifacts_checked == 6  # 2 lut2 + 2 slab + 1 lmhead + 1 ple
        assert res.verification.min_oos_cos >= 0.990
        assert res.verification.rmsnorm_max_abs_err <= 1e-5
        assert res.verification.within_vram_budget is True

        # Pure-stdlib CLI --verify-only must succeed without importing torch!
        rc = sp.main(["--verify-only", str(out_dir), "--profile", profile_name])
        assert rc == 0

        # Attach to mock Qwen4 runtime
        mock_rt = types.SimpleNamespace(
            model_dir=str(out_dir),
            device="cpu",
            _hardware_profile={"arch": compiler.profile.arch},
            expert_modules=[types.SimpleNamespace(), types.SimpleNamespace()],
        )
        info = compiler.attach_to_qwen4_runtime(mock_rt, speedpack_dir=out_dir, verify_integrity=True)
        assert info["status"] == "ready"
        assert info["attached_layers"] == 2
        assert info["lmhead_attached"] is True
        assert info["ple_attached"] is True
        assert hasattr(mock_rt.expert_modules[0], "_speedpack_tier_lut")
        assert hasattr(mock_rt.expert_modules[0], "_speedpack_slot_lut")
        assert mock_rt.expert_modules[0]._speedpack_tier_lut.shape == (16,)

        # Telemetry must be fully JSON-serializable
        tel = mock_rt.speedpack_telemetry()
        encoded = json.dumps(tel)
        assert profile_name in encoded

        # Graceful no-op attach when manifest absent
        empty_rt = types.SimpleNamespace(model_dir=str(tmp_path / "empty_dir"), device="cpu")
        noop_info = compiler.attach_to_qwen4_runtime(empty_rt)
        assert noop_info["status"] == "no_manifest"

        # Tamper detection on `.hlx_slab` MUST fail closed!
        slab_p = out_dir / res.layer_receipts[0].pass4_slab_rel_path
        slab_bytes = bytearray(slab_p.read_bytes())
        slab_bytes[-1] ^= 0xFF
        slab_p.write_bytes(bytes(slab_bytes))
        bad_rep = sp.verify_speedpack_directory(out_dir, profile=profile_name, raise_on_error=False)
        assert bad_rep.ok is False
        assert bad_rep.dual_sha256_verified is False
        with pytest.raises(sp.SpeedPackIntegrityError):
            sp.verify_speedpack_directory(out_dir, profile=profile_name, raise_on_error=True)

    def test_compile_iqhq_checkpoint_on_disk_safetensors_shard(self, tmp_path: Path) -> None:
        import torch
        from safetensors.torch import save_file
        from qwen_learning.adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
        from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
        from scripts import stream_compress_hf_model as scm

        ckpt_dir = tmp_path / "mock_iqhq_ckpt"
        ckpt_dir.mkdir()
        torch.manual_seed(99)
        h_dim, i_dim = 128, 64
        x_cal = torch.randn(32, h_dim)

        tower_c = ActivationWeightedHessianSVDTower()
        e8_c = ActivationWeightedE8Compressor()

        hero_up = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (0, 1)}
        hero_dn = {e: tower_c.compress(torch.randn(h_dim, i_dim) * 0.03, activations=torch.randn(32, i_dim), svd_rank=4) for e in (0, 1)}
        hero_gt = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (0, 1)}
        warm_up = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (2, 3)}
        warm_dn = {e: tower_c.compress(torch.randn(h_dim, i_dim) * 0.03, activations=torch.randn(32, i_dim), svd_rank=4) for e in (2, 3)}
        warm_gt = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (2, 3)}
        cold_up = {e: e8_c.compress(torch.randn(i_dim, h_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=x_cal, use_hadamard=True) for e in (4, 5, 6, 7)}
        cold_dn = {e: e8_c.compress(torch.randn(h_dim, i_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=torch.randn(32, i_dim), use_hadamard=True) for e in (4, 5, 6, 7)}
        cold_gt = {e: e8_c.compress(torch.randn(i_dim, h_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=x_cal, use_hadamard=True) for e in (4, 5, 6, 7)}

        backbone = {
            "model.layers.0.self_attn.q_proj.weight": tower_c.compress(torch.randn(h_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4),
            "model.layers.0.self_attn.k_proj.weight": tower_c.compress(torch.randn(64, h_dim) * 0.03, activations=x_cal, svd_rank=4),
            "model.layers.0.self_attn.v_proj.weight": tower_c.compress(torch.randn(64, h_dim) * 0.03, activations=x_cal, svd_rank=4),
        }
        passthrough = {
            "model.layers.0.input_layernorm.weight": torch.randn(h_dim) * 0.1,
        }
        layer_obj = scm.HybridE8CompressedMoELayer(
            layer_idx=0,
            num_experts=8,
            hero_expert_ids=[0, 1],
            warm_expert_ids=[2, 3],
            cold_expert_ids=[4, 5, 6, 7],
            router_gate_bf16=torch.randn(8, h_dim, dtype=torch.bfloat16) * 0.02,
            backbone_packed=backbone,
            hero_up=hero_up,
            hero_down=hero_dn,
            hero_gate=hero_gt,
            warm_codec="nvfp4_lorc",
            cold_codec="e8_2bit",
            stack_shared_basis=False,
            warm_up=warm_up,
            warm_down=warm_dn,
            warm_gate=warm_gt,
            cold_e8_up=cold_up,
            cold_e8_down=cold_dn,
            cold_e8_gate=cold_gt,
            cold_up=None,
            cold_down=None,
            cold_gate=None,
            layer_report={},
        )
        tensors, spec = scm.serialize_compressed_layer(
            layer_obj,
            layer_prefix="model.layers.0",
            router_key="model.layers.0.mlp.gate.weight",
            passthrough_tensors=passthrough,
        )
        save_file(
            tensors,
            str(ckpt_dir / "layer_00.safetensors"),
            metadata={"helix_layer_spec": json.dumps(spec)},
        )

        out_dir = tmp_path / "compiled_speedpack"
        res = sp.compile_iqhq_checkpoint_to_speedpack(
            ckpt_dir,
            output_dir=out_dir,
            profile="rtx5090_sm120a",
            device="cpu",
            min_oos_cos=0.990,
            batch_size=4,
            verify_after_compile=True,
        )
        assert res.verification is not None and res.verification.ok is True
        assert res.verification.layers_verified == 1
        assert res.verification.min_oos_cos >= 0.990
        assert res.verification.rmsnorm_max_abs_err <= 1e-5

    @staticmethod
    def _write_mock_iqhq_layer_shard(ckpt_dir: Path, layer_idx: int, *, seed: int = 99) -> Path:
        import torch
        from safetensors.torch import save_file
        from qwen_learning.adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
        from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
        from scripts import stream_compress_hf_model as scm

        torch.manual_seed(int(seed) + int(layer_idx) * 13)
        h_dim, i_dim = 128, 64
        x_cal = torch.randn(32, h_dim)
        tower_c = ActivationWeightedHessianSVDTower()
        e8_c = ActivationWeightedE8Compressor()

        hero_up = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (0, 1)}
        hero_dn = {e: tower_c.compress(torch.randn(h_dim, i_dim) * 0.03, activations=torch.randn(32, i_dim), svd_rank=4) for e in (0, 1)}
        hero_gt = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (0, 1)}
        warm_up = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (2, 3)}
        warm_dn = {e: tower_c.compress(torch.randn(h_dim, i_dim) * 0.03, activations=torch.randn(32, i_dim), svd_rank=4) for e in (2, 3)}
        warm_gt = {e: tower_c.compress(torch.randn(i_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4) for e in (2, 3)}
        cold_up = {e: e8_c.compress(torch.randn(i_dim, h_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=x_cal, use_hadamard=True) for e in (4, 5, 6, 7)}
        cold_dn = {e: e8_c.compress(torch.randn(h_dim, i_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=torch.randn(32, i_dim), use_hadamard=True) for e in (4, 5, 6, 7)}
        cold_gt = {e: e8_c.compress(torch.randn(i_dim, h_dim) * 0.03, mode="e8_2bit", tower_rank=0, activations=x_cal, use_hadamard=True) for e in (4, 5, 6, 7)}

        pfx = f"model.layers.{layer_idx}"
        backbone = {
            f"{pfx}.self_attn.q_proj.weight": tower_c.compress(torch.randn(h_dim, h_dim) * 0.03, activations=x_cal, svd_rank=4),
            f"{pfx}.self_attn.k_proj.weight": tower_c.compress(torch.randn(64, h_dim) * 0.03, activations=x_cal, svd_rank=4),
            f"{pfx}.self_attn.v_proj.weight": tower_c.compress(torch.randn(64, h_dim) * 0.03, activations=x_cal, svd_rank=4),
        }
        passthrough = {f"{pfx}.input_layernorm.weight": torch.randn(h_dim) * 0.1}
        layer_obj = scm.HybridE8CompressedMoELayer(
            layer_idx=int(layer_idx),
            num_experts=8,
            hero_expert_ids=[0, 1],
            warm_expert_ids=[2, 3],
            cold_expert_ids=[4, 5, 6, 7],
            router_gate_bf16=torch.randn(8, h_dim, dtype=torch.bfloat16) * 0.02,
            backbone_packed=backbone,
            hero_up=hero_up,
            hero_down=hero_dn,
            hero_gate=hero_gt,
            warm_codec="nvfp4_lorc",
            cold_codec="e8_2bit",
            stack_shared_basis=False,
            warm_up=warm_up,
            warm_down=warm_dn,
            warm_gate=warm_gt,
            cold_e8_up=cold_up,
            cold_e8_down=cold_dn,
            cold_e8_gate=cold_gt,
            cold_up=None,
            cold_down=None,
            cold_gate=None,
            layer_report={},
        )
        tensors, spec = scm.serialize_compressed_layer(
            layer_obj,
            layer_prefix=pfx,
            router_key=f"{pfx}.mlp.gate.weight",
            passthrough_tensors=passthrough,
        )
        shard_path = ckpt_dir / f"layer_{layer_idx:02d}.safetensors"
        save_file(tensors, str(shard_path), metadata={"helix_layer_spec": json.dumps(spec)})
        return shard_path

    def test_streaming_compile_o1_ram_and_resume_skips_verified_layers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ckpt_dir = tmp_path / "streaming_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(json.dumps({"num_experts": 8}), encoding="utf-8")
        for li in (0, 1, 2):
            self._write_mock_iqhq_layer_shard(ckpt_dir, li, seed=314)

        events: list[str] = []
        orig_extract = sp._extract_iqhq_bundle_from_shard
        orig_compile_one = sp.BlackwellIQHQSpeedPackCompiler._compile_single_layer_bundle

        def _tracked_extract(shard_path: Path):
            b = orig_extract(shard_path)
            events.append(f"extract:{b.layer_idx}")
            return b

        def _tracked_compile_one(self_c, bundle, *args, **kwargs):
            events.append(f"compile:{bundle.layer_idx}")
            return orig_compile_one(self_c, bundle, *args, **kwargs)

        monkeypatch.setattr(sp, "_extract_iqhq_bundle_from_shard", _tracked_extract)
        monkeypatch.setattr(sp.BlackwellIQHQSpeedPackCompiler, "_compile_single_layer_bundle", _tracked_compile_one)

        out_dir = tmp_path / "streaming_out"
        # 1. Fresh run MUST stream strictly one layer at a time: extract:0 -> compile:0 -> extract:1 -> compile:1 -> ...
        res1 = sp.compile_iqhq_checkpoint_to_speedpack(
            ckpt_dir,
            output_dir=out_dir,
            profile="rtx5090_sm120a",
            device="cpu",
            min_oos_cos=0.990,
            batch_size=4,
            resume=True,
            progress=True,
            verify_after_compile=True,
        )
        assert events == ["extract:0", "compile:0", "extract:1", "compile:1", "extract:2", "compile:2"]
        assert res1.verification is not None and res1.verification.ok is True
        assert res1.verification.layers_verified == 3
        assert res1.manifest["summary"]["layers_newly_compiled"] == 3
        assert res1.manifest["summary"]["layers_resumed"] == 0
        captured = capsys.readouterr()
        assert "layer 00 (1/3) COMPILED" in captured.err
        assert "layer 02 (3/3) COMPILED" in captured.err

        # 2. Full resume MUST skip all 3 verified layers with ZERO shard loads!
        events.clear()
        res2 = sp.compile_iqhq_checkpoint_to_speedpack(
            ckpt_dir,
            output_dir=out_dir,
            profile="rtx5090_sm120a",
            device="cpu",
            min_oos_cos=0.990,
            batch_size=4,
            resume=True,
            progress=True,
            verify_after_compile=True,
        )
        assert events == []
        assert res2.verification is not None and res2.verification.ok is True
        assert res2.verification.layers_verified == 3
        assert res2.manifest["summary"]["layers_resumed"] == 3
        assert res2.manifest["summary"]["layers_newly_compiled"] == 0
        assert all(r.resumed for r in res2.layer_receipts)
        assert res2.manifest["integrity"]["artifacts_merkle_sha256"] == res1.manifest["integrity"]["artifacts_merkle_sha256"]

        # 3. Corrupt 1 byte of layer_01.hlx_slab -> resume MUST detect & recompile ONLY layer 1!
        slab1 = out_dir / "slabs" / "rtx5090_sm120a" / "layer_01.hlx_slab"
        raw = bytearray(slab1.read_bytes())
        raw[-1] ^= 0xFF
        slab1.write_bytes(bytes(raw))

        events.clear()
        res3 = sp.compile_iqhq_checkpoint_to_speedpack(
            ckpt_dir,
            output_dir=out_dir,
            profile="rtx5090_sm120a",
            device="cpu",
            min_oos_cos=0.990,
            batch_size=4,
            resume=True,
            progress=False,
            verify_after_compile=True,
        )
        assert events == ["extract:1", "compile:1"]
        assert res3.verification is not None and res3.verification.ok is True
        assert res3.manifest["summary"]["layers_resumed"] == 2
        assert res3.manifest["summary"]["layers_newly_compiled"] == 1
        assert [r.resumed for r in res3.layer_receipts] == [True, False, True]

        # 4. resume=False MUST force recompilation of all 3 layers
        events.clear()
        res4 = sp.compile_iqhq_checkpoint_to_speedpack(
            ckpt_dir,
            output_dir=out_dir,
            profile="rtx5090_sm120a",
            device="cpu",
            min_oos_cos=0.990,
            batch_size=4,
            resume=False,
            progress=False,
            verify_after_compile=True,
        )
        assert events == ["extract:0", "compile:0", "extract:1", "compile:1", "extract:2", "compile:2"]
        assert res4.manifest["summary"]["layers_resumed"] == 0
        assert res4.manifest["summary"]["layers_newly_compiled"] == 3

    def test_zero_recompute_prebaked_lmhead_reuse_and_tamper_rejection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt_dir = tmp_path / "ckpt_with_prebaked_lmhead"
        ckpt_dir.mkdir()
        self._write_mock_iqhq_layer_shard(ckpt_dir, 0, seed=99)

        # Pre-bake BOTH RTX 5090 & DGX Spark `.hlx_lmhead` artifacts inside `ckpt_dir` (matches live checkpoints!)
        rng = np.random.default_rng(707)
        lm_w = rng.standard_normal((192, 128)).astype(np.float32) * 0.04
        _, lm5090_path, rec5090 = sp.prebake_compressed_lmhead(
            lm_w, ckpt_dir, profile="rtx5090_sm120a", num_clusters=12, subspace_rank=4, seed=707
        )
        _, lmspark_path, recspark = sp.prebake_compressed_lmhead(
            lm_w, ckpt_dir, profile="dgx_spark_sm121a", num_clusters=12, subspace_rank=4, seed=707
        )
        assert lm5090_path.name == "lm_head_rtx5090_sm120a.hlx_lmhead"
        assert lmspark_path.name == "lm_head_dgx_spark_sm121a.hlx_lmhead"
        # Add dummy index file; if compile_checkpoint tries to load raw lm_head or re-cluster, fail loudly!
        (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")

        def _forbid_prebake(*_a, **_kw):
            raise AssertionError("prebake_compressed_lmhead must NOT be called when verified .hlx_lmhead exists!")

        lm_mod = sp._get_lmhead_mod()
        monkeypatch.setattr(sp, "prebake_compressed_lmhead", _forbid_prebake)
        monkeypatch.setattr(lm_mod, "_load_weight_from_input_path", _forbid_prebake)

        for prof_name, exp_rec in (("rtx5090_sm120a", rec5090), ("dgx_spark_sm121a", recspark)):
            out_dir = tmp_path / f"sp_{prof_name}"
            res = sp.compile_iqhq_checkpoint_to_speedpack(
                ckpt_dir,
                output_dir=out_dir,
                profile=prof_name,
                device="cpu",
                min_oos_cos=0.990,
                batch_size=4,
                reuse_prebaked_lmhead=True,
                progress=False,
                verify_after_compile=True,
            )
            assert res.verification is not None and res.verification.ok is True
            assert res.verification.dual_sha256_verified is True
            assert res.lmhead_receipt is not None
            assert res.lmhead_receipt["reused_prebaked"] is True
            assert res.lmhead_receipt["lmhead_profile"] == prof_name
            assert res.lmhead_receipt["header_sha256"] == exp_rec["header_sha256"]
            assert res.lmhead_receipt["payload_sha256"] == exp_rec["payload_sha256"]
            assert res.manifest["summary"]["lmhead_reused_prebaked"] is True

        # Fail-closed tamper check: flip 1 byte in pre-baked artifact -> reuse MUST reject it!
        raw = bytearray(lm5090_path.read_bytes())
        raw[-1] ^= 0x55
        lm5090_path.write_bytes(bytes(raw))
        assert sp.reuse_prebaked_compressed_lmhead(
            tmp_path / "tampered_out", profile="rtx5090_sm120a", search_dirs=[ckpt_dir]
        ) is None

    def test_cli_resume_and_reuse_flags_and_clean_json_stdout(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        parser = sp.build_arg_parser()
        args_default = parser.parse_args([])
        assert args_default.resume is True
        assert args_default.reuse_prebaked_lmhead is True
        assert args_default.link_lmhead is False
        assert args_default.quiet is False

        args_off = parser.parse_args(["--no-resume", "--no-reuse-prebaked-lmhead", "--link-lmhead", "--quiet"])
        assert args_off.resume is False
        assert args_off.reuse_prebaked_lmhead is False
        assert args_off.link_lmhead is True
        assert args_off.quiet is True

        ckpt_dir = tmp_path / "cli_ckpt"
        ckpt_dir.mkdir()
        self._write_mock_iqhq_layer_shard(ckpt_dir, 0, seed=42)
        out_dir = tmp_path / "cli_out"
        rc = sp.main(
            [
                "--compile", str(ckpt_dir),
                "--output", str(out_dir),
                "--profile", "rtx5090_sm120a",
                "--device", "cpu",
                "--batch-size", "4",
                "--resume",
            ]
        )
        assert rc == 0
        io_cap = capsys.readouterr()
        # Progress MUST go to stderr so stdout remains strictly clean JSON!
        parsed = json.loads(io_cap.out)
        assert parsed["verification"]["ok"] is True
        assert "layer 00 (1/1) COMPILED" in io_cap.err


# =============================================================================
# 8. Live RTX 5090 (`sm_120a`) CUDA Zero-Spill `.cubin` & Qwen4-Scale Tests
# =============================================================================
@pytest.mark.skipif(not _cuda_available_for_tests(), reason="Requires live CUDA GPU (RTX 5090)")
class TestLiveRTX5090CUDA:
    def test_live_cubin_zero_spill_and_bit_parity(self) -> None:
        import torch

        cap = torch.cuda.get_device_capability(0)
        native_arch = "sm_121a" if cap == (12, 1) else "sm_120a"
        eng = sp.get_blackwell_e8_to_lut2_cubin_engine(default_arch=native_arch)
        warmed = eng.warmup(device_ordinal=0, arch=native_arch)
        for kname in sp.SPEEDPACK_CUBIN_KERNELS:
            assert kname in warmed
            assert warmed[kname]["arch"] == native_arch
            assert warmed[kname]["lmem_bytes"] == 0
            assert warmed[kname]["zero_spill"] is True

        rng = np.random.default_rng(707)
        codes = rng.integers(0, 65536, size=(8, 64, 32), dtype=np.uint16)
        rs = rng.uniform(0.02, 0.05, size=(8, 64)).astype(np.float32)
        gs = rng.uniform(0.02, 0.05, size=(8, 64, 4)).astype(np.float32)
        cb_f32 = rng.normal(0.0, 1.0, size=(8, 16, 2)).astype(np.float32)
        cb_u32 = sp._pack_codebook_f16x2_torch(cb_f32)

        c_gpu = torch.from_numpy(codes.view(np.int16).copy()).cuda()
        rs_gpu = torch.from_numpy(rs.copy()).cuda()
        gs_gpu = torch.from_numpy(gs.copy()).cuda()
        cb_gpu = torch.from_numpy(cb_u32.view(np.int32).copy()).cuda()

        dec_gpu = eng.dequant_e8_2bit(c_gpu, rs_gpu, backend="cuda", synchronize=True).cpu().numpy()
        dec_cpu = sp._voronoi_decode_e8_2bit_cpu_np(codes, rs)
        assert float(np.max(np.abs(dec_gpu - dec_cpu))) <= 1e-5

        tr_gpu = eng.transcode_e8_2bit_to_lut2(
            c_gpu, rs_gpu, gs_gpu, cb_gpu, group_size=64, backend="cuda", synchronize=True
        ).cpu().numpy().view(np.uint32)
        tr_cpu = sp._e8_2bit_to_lut2_transcode_cpu_np(codes, rs, gs, cb_u32, group_size=64)
        exact_frac = float(np.mean(tr_gpu == tr_cpu))
        assert exact_frac >= 0.999, f"Fused E8->LUT2 cubin parity too low: {exact_frac}"

    def test_live_rtx5090_qwen4_scale_compile_under_180s_and_512mb(self, tmp_path: Path) -> None:
        import torch

        torch.cuda.reset_peak_memory_stats()
        # Qwen4-scale MoE geometry: 256 experts (16 Hero FP8 + 48 Warm NVFP4 + 192 Cold e8_2bit)
        # with Qwen4 intermediate=512, hidden=1024 (compact VRAM < 512 MiB!) + realistic lm_head & PLE
        bundle = sp.build_synthetic_iqhq_layer_bundle(
            layer_idx=0,
            num_experts=256,
            num_hero=16,
            num_warm=48,
            hidden_dim=1024,
            intermediate_dim=512,
            include_e8_encoded_cold=True,
            use_hadamard_cold=False,
            seed=5090,
        )
        rng = np.random.default_rng(5090)
        lm_w = rng.standard_normal((1024, 1024)).astype(np.float32) * 0.03
        ple_w = rng.standard_normal((512, 4, 128)).astype(np.float32) * 0.05

        cap = torch.cuda.get_device_capability(0)
        is_gb10 = cap == (12, 1)
        profile_name = "dgx_spark_sm121a" if is_gb10 else "rtx5090_sm120a"
        max_40l_compile_s = 240.0 if is_gb10 else 180.0

        compiler = sp.BlackwellIQHQSpeedPackCompiler(
            profile=profile_name,
            device="cuda",
            min_oos_cos=0.990,
            batch_size=16,
            seed=5090,
        )
        res = compiler.compile_layer_bundles(
            [bundle],
            tmp_path / f"{profile_name}_speedpack",
            lm_head_weight=lm_w,
            lm_head_num_clusters=32,
            lm_head_subspace_rank=4,
            ple_source=ple_w,
            ple_target_hot_entries=256,
            total_model_layers=40,
            verify_after_compile=True,
        )
        peak_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        assert peak_mib < 512.0, f"Peak VRAM {peak_mib:.1f} MiB exceeded 512 MiB cap"
        assert res.verification is not None and res.verification.ok is True
        assert res.verification.min_oos_cos >= 0.990
        assert res.verification.rmsnorm_max_abs_err <= 1e-5
        assert res.verification.dual_sha256_verified is True
        assert res.projected_40l_compile_time_s < max_40l_compile_s, (
            f"Projected 40L compile time {res.projected_40l_compile_time_s:.2f}s "
            f">= {max_40l_compile_s:.0f}s (profile={profile_name}, cap={cap})"
        )
