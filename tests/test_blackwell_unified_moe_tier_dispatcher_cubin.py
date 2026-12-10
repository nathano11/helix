"""Comprehensive CPU & Live RTX 5090 CUDA tests for Wave 43D Unified 3-Tier MoE Dispatcher `.cubin`.

Covers:
  1. Strict zero-heavy-import hygiene (`torch`, `triton`, `transformers` absent at module import)
  2. Strict LF (`CR=0`), trailing newline, and zero unregistered `HELIX_*` env tokens
  3. Dual-silicon profiles (`sm_120a` RTX 5090 GDDR7 vs `sm_121a` DGX Spark LPDDR5X-Unified)
  4. Real `ptxas -v` zero-spill (`lmem == 0, stack == 0, spill == 0`) compilation on BOTH `sm_120a` & `sm_121a`
  5. Exact IEEE/OCP NVFP4 E2M1 (`G=16/32/64`, FP16/FP32/FP8 scales), FP8 E4M3fn, LUT-2Bit codecs & FP64 reference
  6. Simultaneous 4-branch parity (`Hero FP8 + Warm NVFP4 + Cold LUT-2Bit + Shared Expert sigmoid gate`)
     for `M=1, 4, 8`, full Qwen4 `D=2048, I=512, E=256, K=8` (`max_abs_err <= 1e-4` FP32 & BF16 parity!)
  7. Edge geometries (`D=200, I=72`, `D=2112 > 2048`, `I_sh != I`, masked `-1` slots, int64 indices, BF16 I/O)
  8. `CUDAGraph` capture + 32-step replay invariance (`0.0` diff!) + in-place routing mutation replay
  9. `attach_to_qwen4_runtime`, `detach_from_qwen4_runtime`, and structured `telemetry()`
 10. Real 40-layer RTX 5090 benchmark (`< 512 MiB` VRAM, `< 2.0 ms/40L`, L2-thrashing 256-expert pool)
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from qwen_learning import blackwell_unified_moe_tier_dispatcher_cubin as mod

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_unified_moe_tier_dispatcher_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_cuda() -> bool:
    if not mod.is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        return mod.discover_ptxas() is not None
    except Exception:
        return False


def _make_mixed_routing(
    m: int,
    k: int,
    *,
    hero_count: int,
    warm_count: int,
    cold_count: int,
    seed: int = 77,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic `(top_idx, top_weights, shared_gate_logit)` hitting all 3 routed tiers."""
    rng = np.random.default_rng(int(seed))
    idx = np.zeros((m, k), dtype=np.int32)
    for tok in range(m):
        picked: list[int] = []
        nh = min(2, hero_count, k)
        nw = min(2, warm_count, k - nh)
        nc = min(cold_count, k - nh - nw)
        for j in range(nh):
            picked.append((tok * 3 + j) % hero_count)
        for j in range(nw):
            picked.append(hero_count + ((tok * 5 + j) % warm_count))
        for j in range(nc):
            picked.append(hero_count + warm_count + ((tok * 7 + j) % cold_count))
        while len(picked) < k:
            picked.append(len(picked) % (hero_count + warm_count + cold_count))
        idx[tok, :] = np.asarray(picked[:k], dtype=np.int32)
    tw = rng.uniform(0.05, 0.25, size=(m, k)).astype(np.float32)
    tw /= np.sum(tw, axis=-1, keepdims=True)
    sh_logit = rng.uniform(-2.0, 2.0, size=(m,)).astype(np.float32)
    return idx, tw, sh_logit


# =============================================================================
# 1. Hygiene, Strict LF, Lazy Imports & Dual-Silicon Profiles (Always Runs)
# =============================================================================
class TestWave43DHygieneAndProfiles(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_unified_moe_tier_dispatcher_cubin as m\n"
            "for forbidden in ('torch', 'triton', 'transformers'):\n"
            "    assert forbidden not in sys.modules, f'Eager heavy import: {forbidden}'\n"
            "assert m.VERSION.startswith('wave43d-')\n"
            "print('HYGIENE_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("HYGIENE_OK", proc.stdout)

    def test_strict_lf_trailing_newline_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], f"Unregistered HELIX_* tokens found in module: {tokens}")

    def test_dual_silicon_profiles_sm120a_vs_sm121a(self) -> None:
        p5090 = mod.select_moe_3tier_profile("sm_120a")
        pspark = mod.select_moe_3tier_profile("sm_121a")

        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.sm_count, 170)
        self.assertEqual(p5090.memory_tech, "GDDR7")
        self.assertEqual(p5090.tile_i, 8)
        self.assertEqual(p5090.tile_d, 16)
        self.assertTrue(p5090.enable_pdl)

        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.sm_count, 48)
        self.assertEqual(pspark.memory_tech, "LPDDR5X-Unified")
        self.assertEqual(pspark.tile_i, 32)
        self.assertEqual(pspark.tile_d, 64)
        self.assertTrue(pspark.enable_pdl)

        self.assertEqual(mod.select_moe_3tier_profile(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(mod.select_moe_3tier_profile(compute_capability=(12, 1)).arch, "sm_121a")
        with self.assertRaises(ValueError):
            mod.select_moe_3tier_profile("sm_999z")

    def test_ptx_emission_both_kernels_and_both_arches(self) -> None:
        for arch, exp_ver in (("sm_120a", "8.7"), ("sm_121a", "8.8")):
            ptx1 = mod.emit_moe_3tier_kernel_ptx(mod.GATE_UP_SWIGLU_KERNEL_NAME, arch=arch)
            self.assertIn(f".version {exp_ver}", ptx1)
            self.assertIn(f".target {arch}", ptx1)
            self.assertIn(f".visible .entry {mod.GATE_UP_SWIGLU_KERNEL_NAME}(", ptx1)
            self.assertIn("cvt.rn.f16x2.e4m3x2", ptx1)
            self.assertIn("shfl.sync.idx.b32", ptx1)
            self.assertIn("0x40C00000", ptx1)  # E2M1 +6.0 exact register LUT entry
            self.assertIn("griddepcontrol.launch_dependents;", ptx1)

            ptx2 = mod.emit_moe_3tier_kernel_ptx(mod.DOWN_REDUCE_KERNEL_NAME, arch=arch)
            self.assertIn(f".version {exp_ver}", ptx2)
            self.assertIn(f".target {arch}", ptx2)
            self.assertIn(f".visible .entry {mod.DOWN_REDUCE_KERNEL_NAME}(", ptx2)
            self.assertIn("cvt.rn.f16x2.e4m3x2", ptx2)
            self.assertIn("shfl.sync.idx.b32", ptx2)
            self.assertIn("red.global.add.u64", ptx2)
            self.assertIn("atom.global.acq_rel.gpu.add.u32", ptx2)
            self.assertIn("cvt.rn.bf16.f32", ptx2)
            self.assertIn("griddepcontrol.wait;", ptx2)

        with self.assertRaises(ValueError):
            mod.emit_moe_3tier_kernel_ptx("hlx_nonexistent_kernel")


# =============================================================================
# 2. Real `ptxas -v` Zero-Spill Assembly (`sm_120a` + `sm_121a`, 0 B VRAM!)
# =============================================================================
class TestWave43DPtxasZeroSpill(unittest.TestCase):
    @unittest.skipUnless(_has_ptxas(), "ptxas binary not available in this environment")
    def test_ptxas_zero_spill_both_blackwell_arches(self) -> None:
        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        for arch in ("sm_120a", "sm_121a"):
            arts = disp.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
            self.assertEqual(set(arts.keys()), set(mod.UNIFIED_MOE_3TIER_KERNELS))
            for kname, art in arts.items():
                self.assertEqual(art.arch, arch)
                self.assertEqual(art.elf_class, mod.ELFCLASS64)
                self.assertEqual(art.elf_machine, mod.EM_CUDA)
                self.assertGreater(art.cubin_size_bytes, 1024)
                self.assertTrue(art.stats.zero_spill, f"{arch} {kname} spilled: {art.stats}")
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertGreater(art.stats.registers, 0)
                self.assertLessEqual(art.stats.registers, 64)

        tel = disp.telemetry()
        self.assertTrue(tel["zero_spill_verified"])
        self.assertGreaterEqual(len(tel["compiled_kernels"]), 4)

    @unittest.skipUnless(_has_ptxas(), "ptxas binary not available in this environment")
    def test_ptxas_zero_spill_pdl_disabled(self) -> None:
        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True, enable_pdl=False)
        arts = disp.compile_all(arch="sm_120a", enable_pdl=False, use_cache=True)
        for art in arts.values():
            self.assertTrue(art.stats.zero_spill)
            self.assertEqual(art.stats.lmem_bytes, 0)


# =============================================================================
# 3. Exact Codecs, FP64 Reference, CPU Fallback & Runtime Attachment
# =============================================================================
class TestWave43DCodecsReferenceAndAttachment(unittest.TestCase):
    def test_nvfp4_e2m1_exact_table_and_group_scales(self) -> None:
        # Exact round-trip of all 16 E2M1 representable values
        vals = np.asarray(mod.E2M1_TABLE_VALUES, dtype=np.float32).reshape(1, 16)
        packed, scales, gs = mod.quantize_pack_nvfp4_e2m1(vals, group_size=16, scale_dtype="fp32")
        self.assertIsNone(gs)
        self.assertEqual(packed.shape, (1, 2))
        self.assertEqual(scales.shape, (1, 1))
        rec = mod.dequantize_nvfp4_e2m1_f64(packed, scales, 16, group_size=16, scale_dtype="fp32")
        np.testing.assert_allclose(rec, vals.astype(np.float64), atol=1e-6)

        # Group sizes G in {16, 32, 64} and scale dtypes fp16 / fp32 / fp8
        rng = np.random.default_rng(19)
        w = (rng.standard_normal((2, 12, 128)) * 0.5).astype(np.float32)
        for g_sz in mod.SUPPORTED_NVFP4_GROUP_SIZES:
            for sc_dt in ("fp16", "fp32", "fp8"):
                pk, sc, gsc = mod.quantize_pack_nvfp4_e2m1(w, group_size=g_sz, scale_dtype=sc_dt)
                self.assertEqual(pk.shape, (2, 12, 16))
                self.assertEqual(sc.shape, (2, 12, 128 // g_sz))
                rec = mod.dequantize_nvfp4_e2m1_f64(pk, sc, 128, group_size=g_sz, scale_dtype=sc_dt, gscale=gsc)
                # Cosine similarity of NVFP4 quantization should be very high (> 0.985)
                cos = float(np.dot(w.reshape(-1), rec.reshape(-1)) / (np.linalg.norm(w) * np.linalg.norm(rec)))
                self.assertGreater(cos, 0.985, f"Low NVFP4 cosine for G={g_sz}, sc={sc_dt}: {cos}")

    def test_fp8_and_lut2_codecs_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(23)
        w = (rng.standard_normal((2, 16, 64)) * 0.4).astype(np.float32)
        w_u8, sc = mod.quantize_pack_fp8_e4m3fn(w, group_size=32, scale_dtype="fp16")
        rec = mod.dequantize_fp8_e4m3fn_f64(w_u8, sc, group_size=32)
        cos = float(np.dot(w.reshape(-1), rec.reshape(-1)) / (np.linalg.norm(w) * np.linalg.norm(rec)))
        self.assertGreater(cos, 0.998)

        cb_f32 = rng.standard_normal((3, 16, 2)).astype(np.float32)
        cb_u32 = mod.pack_codebook_f16x2_u32(cb_f32)
        cb_rec = mod.unpack_codebook_f16x2_f64(cb_u32)
        np.testing.assert_allclose(cb_rec, cb_f32.astype(np.float16).astype(np.float64), atol=0.0)

    def test_fp64_reference_all_4_branches_sigmoid_and_cpu_fallback(self) -> None:
        w = mod.build_synthetic_3tier_moe_weights(
            hidden_size=128,
            intermediate_size=64,
            hero_count=4,
            warm_count=4,
            cold_count=8,
            warm_group_size=16,
            cold_group_size=64,
            include_shared=True,
            seed=31,
        )
        rng = np.random.default_rng(33)
        x = (rng.standard_normal((3, 128)) * 0.3).astype(np.float32)
        idx, tw, sh_logit = _make_mixed_routing(3, 8, hero_count=4, warm_count=4, cold_count=8, seed=35)

        y_full, act_full = mod.ref_moe_3tier_forward_f64(
            x, w, idx, tw, shared_gate_logit=sh_logit, include_shared=True, return_act=True
        )
        self.assertEqual(y_full.shape, (3, 128))
        self.assertEqual(act_full.shape, (3, 9, 64))

        # Verify shared expert sigmoid gate additivity: y_full == y_routed + sigmoid(logit) * y_shared_only
        y_routed = mod.ref_moe_3tier_forward_f64(x, w, idx, tw, include_shared=False)
        idx_masked = np.full_like(idx, -1)
        y_shared_unit = mod.ref_moe_3tier_forward_f64(
            x, w, idx_masked, tw, shared_gate_logit=None, include_shared=True
        )
        sig = 1.0 / (1.0 + np.exp(-sh_logit.astype(np.float64)))
        np.testing.assert_allclose(y_full, y_routed + sig[:, None] * y_shared_unit, atol=1e-12)

        # CPU fallback on dispatcher matches exact FP64 reference to FP32 precision
        disp = mod.BlackwellUnifiedMoE3TierDispatcher()
        y_cpu, act_cpu = disp.forward(
            x, w, idx, tw, shared_gate_logit=sh_logit, return_act=True, backend="cpu"
        )
        np.testing.assert_allclose(y_cpu, y_full.astype(np.float32), atol=1e-6)
        np.testing.assert_allclose(act_cpu, act_full.astype(np.float32), atol=1e-6)
        tel = disp.telemetry()
        self.assertEqual(tel["forward_calls"], 1)
        self.assertEqual(tel["cpu_fallback_calls"], 1)

    def test_attach_detach_qwen4_runtime_and_telemetry(self) -> None:
        fake_experts = SimpleNamespace(_cold_nvfp4_up=object(), _cold_lut2_layer=object())
        fake_moe = SimpleNamespace(gate=object(), experts=fake_experts, shared_expert=object())
        fake_model = SimpleNamespace(modules=lambda: [fake_moe, fake_moe])
        fake_cfg = SimpleNamespace(
            hidden_size=2048,
            num_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=512,
        )
        rt = SimpleNamespace(
            device="cuda:0",
            _hardware_profile={"arch": "sm_121a"},
            text_config=fake_cfg,
            model=fake_model,
            _moe_router_info={},
        )

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(arch="sm_120a")
        info = disp.attach_to_qwen4_runtime(rt, auto_warmup=False, bind_telemetry_method=True)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], "sm_121a")
        self.assertEqual(info["profile"], "dgx_spark_sm121a_lpddr5x_3tier")
        self.assertEqual(info["moe_layers_discovered"], 2)
        self.assertEqual(info["shared_expert_layers_discovered"], 2)
        self.assertEqual(info["nvfp4_layers_discovered"], 2)
        self.assertEqual(info["lut2_layers_discovered"], 2)
        self.assertIs(rt._unified_moe_3tier_dispatcher, disp)
        self.assertTrue(rt._moe_router_info["wave43d_3tier_dispatcher_attached"])
        self.assertTrue(callable(rt.unified_moe_3tier_forward))
        self.assertEqual(rt.unified_moe_3tier_telemetry()["version"], mod.VERSION)

        disp.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._unified_moe_3tier_dispatcher)
        self.assertFalse(rt._moe_router_info["wave43d_3tier_dispatcher_attached"])
        disp.reset_telemetry()
        self.assertEqual(disp.telemetry()["total_kernel_launches"], 0)


# =============================================================================
# 4. Live RTX 5090 CUDA Parity, Edge Cases, CUDAGraph & 40L Benchmark
# =============================================================================
@unittest.skipUnless(_has_live_cuda(), "Live CUDA GPU unavailable or CUDA_VISIBLE_DEVICES disabled")
class TestWave43DLiveCudaParityAndBenchmark(unittest.TestCase):
    def test_full_qwen4_geometry_all_4_branches_m1_m4_m8_fp32_and_bf16(self) -> None:
        import torch

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        # Full Qwen4 geometry: D=2048, I=512, E=256 (16 Hero FP8 + 48 Warm NVFP4 + 192 Cold LUT2 + Shared FP8)
        w_cpu = mod.build_synthetic_3tier_moe_weights(
            hidden_size=2048,
            intermediate_size=512,
            hero_count=16,
            warm_count=48,
            cold_count=192,
            warm_group_size=16,
            warm_scale_dtype="fp16",
            cold_group_size=256,
            cold_scale_dtype="fp16",
            cold_codebook_f16x2=True,
            cold_codebook_per_expert=True,
            include_shared=True,
            seed=43,
        )
        w_gpu = w_cpu.to("cuda:0")
        self.assertLess(w_gpu.vram_bytes() / (1024.0 * 1024.0), 350.0)

        rng = np.random.default_rng(101)
        for m_val in (1, 4, 8):
            x_np = (rng.standard_normal((m_val, 2048)) * 0.25).astype(np.float32)
            idx_np, tw_np, sh_np = _make_mixed_routing(
                m_val, 8, hero_count=16, warm_count=48, cold_count=192, seed=200 + m_val
            )
            # FP32 I/O exact parity vs FP64 reference
            y_ref, act_ref = mod.ref_moe_3tier_forward_f64(
                x_np, w_cpu, idx_np, tw_np, shared_gate_logit=sh_np, return_act=True
            )
            x_g = torch.from_numpy(x_np).to("cuda:0")
            idx_g = torch.from_numpy(idx_np).to("cuda:0")
            tw_g = torch.from_numpy(tw_np).to("cuda:0")
            sh_g = torch.from_numpy(sh_np).to("cuda:0")
            y_g, act_g = disp.forward(
                x_g, w_gpu, idx_g, tw_g, shared_gate_logit=sh_g, return_act=True, synchronize=True
            )
            act_err = float(np.max(np.abs(act_g.cpu().numpy().astype(np.float64) - act_ref)))
            y_err = float(np.max(np.abs(y_g.cpu().numpy().astype(np.float64) - y_ref)))
            self.assertLessEqual(act_err, 1e-4, f"M={m_val} act_err={act_err}")
            self.assertLessEqual(y_err, 1e-4, f"M={m_val} y_err={y_err}")

            # BF16 I/O + BF16 top_weights + BF16 shared_gate_logit + int64 top_idx parity
            x_bf = x_g.to(torch.bfloat16)
            tw_bf = tw_g.to(torch.bfloat16)
            sh_bf = sh_g.to(torch.bfloat16)
            idx_i64 = idx_g.to(torch.int64)
            y_ref_bf_in = mod.ref_moe_3tier_forward_f64(
                x_bf, w_cpu, idx_i64, tw_bf, shared_gate_logit=sh_bf
            )
            y_bf = disp.forward(
                x_bf,
                w_gpu,
                idx_i64,
                tw_bf,
                shared_gate_logit=sh_bf,
                out_dtype=torch.bfloat16,
                synchronize=True,
            )
            self.assertEqual(y_bf.dtype, torch.bfloat16)
            # BF16 has 7-bit mantissa (~0.4% relative / <= 1 ULP rounding vs exact FP64->BF16)
            ref_bf16 = torch.from_numpy(y_ref_bf_in.astype(np.float32)).to(torch.bfloat16).float().numpy()
            bf_err = float(np.max(np.abs(y_bf.float().cpu().numpy() - ref_bf16)))
            self.assertLessEqual(bf_err, 2e-2, f"M={m_val} bf16_err={bf_err}")
            # Also verify FP32 output from BF16 inputs matches FP64 reference <= 1e-4
            y_bf_to_f32 = disp.forward(
                x_bf,
                w_gpu,
                idx_i64,
                tw_bf,
                shared_gate_logit=sh_bf,
                out_dtype=torch.float32,
                synchronize=True,
            )
            bf_f32_err = float(np.max(np.abs(y_bf_to_f32.cpu().numpy().astype(np.float64) - y_ref_bf_in)))
            self.assertLessEqual(bf_f32_err, 1e-4, f"M={m_val} bf16_in->f32_out err={bf_f32_err}")

        del w_gpu
        torch.cuda.empty_cache()

    def test_nvfp4_group_sizes_scale_dtypes_and_int64_view_parity(self) -> None:
        import torch

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        rng = np.random.default_rng(303)
        for g_sz in (16, 32, 64):
            for sc_dt in ("fp16", "fp32", "fp8"):
                w_cpu = mod.build_synthetic_3tier_moe_weights(
                    hidden_size=512,
                    intermediate_size=256,
                    hero_count=2,
                    warm_count=6,
                    cold_count=4,
                    warm_group_size=g_sz,
                    warm_scale_dtype=sc_dt,
                    cold_group_size=128,
                    include_shared=True,
                    seed=400 + g_sz,
                )
                w_gpu = w_cpu.to("cuda:0")
                # Also verify int64 packed view (matching runtime _ColdNVFP4BatchedTable) on G=16 fp8!
                if g_sz == 16 and sc_dt == "fp8" and w_gpu.warm is not None:
                    w_gpu.warm.w_gate_u32 = w_gpu.warm.w_gate_u32.view(torch.int64).contiguous()
                    w_gpu.warm.w_up_u32 = w_gpu.warm.w_up_u32.view(torch.int64).contiguous()
                    w_gpu.warm.w_down_u32 = w_gpu.warm.w_down_u32.view(torch.int64).contiguous()

                x_np = (rng.standard_normal((2, 512)) * 0.3).astype(np.float32)
                idx_np, tw_np, sh_np = _make_mixed_routing(2, 8, hero_count=2, warm_count=6, cold_count=4, seed=500 + g_sz)
                y_ref = mod.ref_moe_3tier_forward_f64(x_np, w_cpu, idx_np, tw_np, shared_gate_logit=sh_np)
                y_g = disp.forward(
                    torch.from_numpy(x_np).to("cuda:0"),
                    w_gpu,
                    torch.from_numpy(idx_np).to("cuda:0"),
                    torch.from_numpy(tw_np).to("cuda:0"),
                    shared_gate_logit=torch.from_numpy(sh_np).to("cuda:0"),
                    synchronize=True,
                )
                err = float(np.max(np.abs(y_g.cpu().numpy().astype(np.float64) - y_ref)))
                self.assertLessEqual(err, 1e-4, f"G={g_sz} sc={sc_dt} err={err}")

    def test_edge_geometries_fallbacks_masked_slots_and_variants(self) -> None:
        import torch

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        rng = np.random.default_rng(601)

        # Case A: Non-multiple-of-16 dimensions (D=200, I=72, I_sh=48), FP32 LUT2 shared codebook, grouped Hero/Shared FP8
        w_a = mod.build_synthetic_3tier_moe_weights(
            hidden_size=200,
            intermediate_size=72,
            shared_intermediate_size=48,
            hero_count=3,
            warm_count=3,
            cold_count=4,
            hero_group_size=40,
            hero_scale_dtype="fp16",
            warm_group_size=20,
            warm_scale_dtype="fp16",
            cold_group_size=40,
            cold_scale_dtype="fp32",
            cold_codebook_f16x2=False,
            cold_codebook_per_expert=False,
            include_shared=True,
            shared_group_size=40,
            shared_scale_dtype="fp16",
            seed=611,
        )
        w_a_gpu = w_a.to("cuda:0")
        x_a = (rng.standard_normal((3, 200)) * 0.25).astype(np.float32)
        idx_a = np.array(
            [
                [0, 3, 6, -1, 1, 4, 7, 999],
                [-1, -1, -1, -1, -1, -1, -1, -1],
                [2, 5, 8, 9, 0, 3, 6, 7],
            ],
            dtype=np.int32,
        )
        tw_a = rng.uniform(0.05, 0.2, size=(3, 8)).astype(np.float32)
        sh_a = rng.uniform(-3.0, 3.0, size=(3,)).astype(np.float32)
        y_ref_a = mod.ref_moe_3tier_forward_f64(x_a, w_a, idx_a, tw_a, shared_gate_logit=sh_a)
        y_gpu_a = disp.forward(
            torch.from_numpy(x_a).to("cuda:0"),
            w_a_gpu,
            torch.from_numpy(idx_a).to("cuda:0"),
            torch.from_numpy(tw_a).to("cuda:0"),
            shared_gate_logit=torch.from_numpy(sh_a).to("cuda:0"),
            synchronize=True,
        )
        err_a = float(np.max(np.abs(y_gpu_a.cpu().numpy().astype(np.float64) - y_ref_a)))
        self.assertLessEqual(err_a, 1e-4, f"Case A non-aligned/masked err={err_a}")

        # Case B: All slots masked & include_shared=False -> exact 0.0 (proves last-CTA finalize never hangs!)
        y_zero = disp.forward(
            torch.from_numpy(x_a).to("cuda:0"),
            w_a_gpu,
            torch.full((3, 8), -1, dtype=torch.int32, device="cuda:0"),
            torch.from_numpy(tw_a).to("cuda:0"),
            include_shared=False,
            synchronize=True,
        )
        self.assertEqual(float(y_zero.abs().max().item()), 0.0)

        # Case C: D=2112 > SMEM_VEC_MAX=2048 (exercises global-memory x fallback!) + raw FP32 atomic mode + no shared logit
        w_c = mod.build_synthetic_3tier_moe_weights(
            hidden_size=2112,
            intermediate_size=128,
            hero_count=2,
            warm_count=2,
            cold_count=4,
            warm_group_size=32,
            cold_group_size=128,
            include_shared=True,
            seed=613,
        )
        w_c_gpu = w_c.to("cuda:0")
        x_c = (rng.standard_normal((2, 2112)) * 0.2).astype(np.float32)
        idx_c, tw_c, _ = _make_mixed_routing(2, 8, hero_count=2, warm_count=2, cold_count=4, seed=617)
        y_ref_c = mod.ref_moe_3tier_forward_f64(x_c, w_c, idx_c, tw_c, shared_gate_logit=None, include_shared=True)
        for det_mode in (True, False):
            y_gpu_c = disp.forward(
                torch.from_numpy(x_c).to("cuda:0"),
                w_c_gpu,
                torch.from_numpy(idx_c).to("cuda:0"),
                torch.from_numpy(tw_c).to("cuda:0"),
                shared_gate_logit=None,
                deterministic=det_mode,
                synchronize=True,
            )
            err_c = float(np.max(np.abs(y_gpu_c.cpu().numpy().astype(np.float64) - y_ref_c)))
            self.assertLessEqual(err_c, 1e-4, f"Case C D=2112 det={det_mode} err={err_c}")

    def test_cudagraph_32_step_invariance_and_mutated_routing_replay(self) -> None:
        import torch

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        w_cpu = mod.build_synthetic_3tier_moe_weights(
            hidden_size=2048,
            intermediate_size=512,
            hero_count=8,
            warm_count=8,
            cold_count=16,
            warm_group_size=16,
            warm_scale_dtype="fp16",
            cold_group_size=256,
            include_shared=True,
            seed=701,
        )
        w_gpu = w_cpu.to("cuda:0")
        sc = disp.allocate_scratch(device="cuda:0", max_m=4, max_k=8, max_d=2048, max_act_stride=512)

        rng = np.random.default_rng(703)
        x_np_1 = (rng.standard_normal((4, 2048)) * 0.25).astype(np.float32)
        idx_np_1, tw_np_1, sh_np_1 = _make_mixed_routing(4, 8, hero_count=8, warm_count=8, cold_count=16, seed=709)

        x_buf = torch.from_numpy(x_np_1).to("cuda:0")
        idx_buf = torch.from_numpy(idx_np_1).to("cuda:0")
        tw_buf = torch.from_numpy(tw_np_1).to("cuda:0")
        sh_buf = torch.from_numpy(sh_np_1).to("cuda:0")
        out_buf = torch.empty((4, 2048), dtype=torch.float32, device="cuda:0")

        # Warmup outside graph capture
        for _ in range(3):
            disp.forward(
                x_buf, w_gpu, idx_buf, tw_buf, shared_gate_logit=sh_buf, out=out_buf, scratch=sc, deterministic=True
            )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            disp.forward(
                x_buf, w_gpu, idx_buf, tw_buf, shared_gate_logit=sh_buf, out=out_buf, scratch=sc, deterministic=True
            )
        torch.cuda.synchronize()

        # 32-step replay invariance: strictly 0.0 bit-exact diff!
        g.replay()
        torch.cuda.synchronize()
        ref_snap = out_buf.clone()
        for step in range(32):
            g.replay()
            torch.cuda.synchronize()
            diff = float((out_buf - ref_snap).abs().max().item())
            self.assertEqual(diff, 0.0, f"CUDAGraph replay drift at step {step}: {diff}")

        # Mutate inputs + routing experts in-place and replay WITHOUT recapturing!
        x_np_2 = (rng.standard_normal((4, 2048)) * 0.25).astype(np.float32)
        idx_np_2, tw_np_2, sh_np_2 = _make_mixed_routing(4, 8, hero_count=8, warm_count=8, cold_count=16, seed=999)
        x_buf.copy_(torch.from_numpy(x_np_2).to("cuda:0"))
        idx_buf.copy_(torch.from_numpy(idx_np_2).to("cuda:0"))
        tw_buf.copy_(torch.from_numpy(tw_np_2).to("cuda:0"))
        sh_buf.copy_(torch.from_numpy(sh_np_2).to("cuda:0"))

        g.replay()
        torch.cuda.synchronize()
        y_ref_2 = mod.ref_moe_3tier_forward_f64(x_np_2, w_cpu, idx_np_2, tw_np_2, shared_gate_logit=sh_np_2)
        err_2 = float(np.max(np.abs(out_buf.cpu().numpy().astype(np.float64) - y_ref_2)))
        self.assertLessEqual(err_2, 1e-4, f"Mutated CUDAGraph replay parity error={err_2}")

    def test_live_rtx5090_40layer_benchmark_under_2ms_and_512mib(self) -> None:
        import torch

        cap = tuple(int(v) for v in torch.cuda.get_device_capability(0))
        is_spark_gb10 = cap == (12, 1)
        max_40l_ms = 4.0 if is_spark_gb10 else 2.0

        disp = mod.BlackwellUnifiedMoE3TierDispatcher(enforce_zero_spill=True)
        res = disp.benchmark_live_rtx5090(
            num_layers=40,
            batch_m=1,
            hidden_size=2048,
            intermediate_size=512,
            hero_count=16,
            warm_count=48,
            cold_count=192,
            top_k=8,
            warm_group_size=16,
            out_dtype="bf16",
            warmup_iters=8,
            bench_iters=30,
            replay_check_steps=32,
        )
        if cap in ((12, 0), (12, 1)):
            self.assertEqual(res["arch"], "sm_121a" if is_spark_gb10 else "sm_120a")
        self.assertLess(
            res["cubin_40l_ms"],
            max_40l_ms,
            f"40L latency >= {max_40l_ms} ms on cap={cap} ({res['arch']}): {res}",
        )
        self.assertGreater(res["speedup_vs_eager_x"], 10.0, f"Unexpectedly low speedup: {res}")
        self.assertLessEqual(res["parity_max_abs_err_f32"], 1e-4, f"Parity error too high: {res}")
        self.assertEqual(res["cudagraph_replay_32_max_diff"], 0.0, f"CUDAGraph replay not bit-exact: {res}")
        self.assertLess(res["peak_vram_delta_mib"], 512.0, f"Exceeded 512 MiB VRAM cap: {res}")


if __name__ == "__main__":
    unittest.main()
