"""Wave 42A tests: Single-Launch Persistent Fused MoE Router + Top-8 + Tier + SwiGLU + Shared Mega-Kernel `.cubin`.

Covers:
  - Strict zero-heavy-import hygiene (`torch`, `triton`, `transformers` absent from `sys.modules`),
    strict LF line endings (`CR=0`), trailing newline, and zero unregistered env tokens.
  - Separate RTX 5090 (`sm_120a`, PTX 8.7) & DGX Spark (`sm_121a`, PTX 8.8) silicon profiles.
  - Real `ptxas`-assembled `.cubin` ELF64 `EM_CUDA` verification with fail-closed zero-spill
    (`lmem_bytes == 0`, `stack_frame_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`,
    `zero_spill == True`) on BOTH `sm_120a` and `sm_121a` via `BlackwellCubinAssembler`.
  - Exact FP64 deterministic CPU reference & CPU fallback verification (router tie-breaking,
    extreme logits, mixed Hero/Warm FP8 + Cold `.hlx_lut2` + Shared Expert with/without sigmoid gate).
  - `FusedMoERouterSwiGLUMegakernel.attach_to_qwen4_runtime(runtime)` + `telemetry()` wiring tests.
  - Live RTX 5090 (`sm_120a`, strictly `< 12 MB` peak VRAM) numerical parity (`<= 1e-4` vs FP64,
    `100%` Top-8 ID match across Qwen4 `D=2048, E=256, K=8` and compact full mixed-tier MoE),
    `CUDAGraph` bit-exact `0.0` replay diff, and real eager-vs-megakernel speedup verification.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import unittest

from qwen_learning import blackwell_fused_moe_router_swiglu_megakernel as mod
from qwen_learning.blackwell_fused_moe_router_swiglu_megakernel import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BlackwellCubinAssembler,
    BlackwellPTXAssembler,
    DEFAULT_QWEN4_HIDDEN_SIZE,
    DEFAULT_QWEN4_NUM_EXPERTS,
    DEFAULT_QWEN4_TOP_K,
    FusedMoERouterSwiGLUMegakernel,
    MEGAKERNEL_NAMES,
    MoEMegakernelScratchBuffers,
    PERSISTENT_MEGAKERNEL_NAME,
    ROUTER_KERNEL_NAME,
    SWIGLU_DOWN_SHARED_KERNEL_NAME,
    TIER_COLD,
    TIER_HERO,
    TIER_WARM,
    build_synthetic_moe_layer_weights,
    discover_ptxas,
    emit_moe_megakernel_ptx,
    is_cuda_visible_env_enabled,
    ref_moe_full_megakernel_f64,
    ref_moe_fused_swiglu_down_shared_f64,
    ref_moe_router_softmax_topk8_tier_f64,
    select_moe_megakernel_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fused_moe_router_swiglu_megakernel.py"
TEST_PATH = Path(__file__).resolve()


def _cuda_runtime_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def _ptxas_available(arch: str) -> bool:
    return discover_ptxas(arch=arch) is not None


# =============================================================================
# 1. Zero-Heavy-Import Hygiene, Line Endings & Token Discipline
# =============================================================================
class TestWave42AHygieneAndProfiles(unittest.TestCase):
    def test_zero_heavy_imports_on_fresh_import(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_fused_moe_router_swiglu_megakernel as m\n"
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]\n"
            "assert not bad, f'Forbidden eager imports: {bad}'\n"
            "assert hasattr(m, 'FusedMoERouterSwiGLUMegakernel')\n"
            "assert m.BlackwellCubinAssembler is m.BlackwellPTXAssembler\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh import hygiene check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )

    def test_strict_lf_and_trailing_newline(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")

    def test_zero_unregistered_env_tokens(self) -> None:
        from qwen_learning import settings

        registered = {entry["env"] for entry in settings.REGISTRY}
        pat = re.compile(r"HELIX_[A-Z0-9_]+")
        text = MODULE_PATH.read_text(encoding="utf-8")
        found = set(pat.findall(text))
        unregistered = found - registered
        self.assertEqual(unregistered, set(), f"Unregistered tokens found: {sorted(unregistered)}")

    def test_exports_and_assembler_alias(self) -> None:
        self.assertIs(BlackwellCubinAssembler, BlackwellPTXAssembler)
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), f"__all__ symbol {name!r} missing from module")

    def test_separate_rtx5090_and_dgx_spark_profiles(self) -> None:
        p5090 = select_moe_megakernel_profile(ARCH_RTX5090)
        pspark = select_moe_megakernel_profile(ARCH_DGX_SPARK)

        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.sm_count, 170)
        self.assertEqual(p5090.memory_tech, "GDDR7")
        self.assertEqual(p5090.tile_i, 64)
        self.assertEqual(p5090.persistent_ctas, 72)
        self.assertEqual(p5090.router_split_e, 16)
        self.assertTrue(p5090.enable_pdl)
        self.assertTrue(p5090.deterministic_accum)

        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.sm_count, 48)
        self.assertEqual(pspark.memory_tech, "LPDDR5X-Unified")
        self.assertEqual(pspark.tile_i, 128)
        self.assertEqual(pspark.persistent_ctas, 36)
        self.assertEqual(pspark.router_split_e, 8)
        self.assertTrue(pspark.enable_pdl)
        self.assertTrue(pspark.deterministic_accum)

        # Compute capability auto-selection
        self.assertEqual(select_moe_megakernel_profile(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(select_moe_megakernel_profile(compute_capability=(12, 1)).arch, "sm_121a")

        with self.assertRaises(ValueError):
            select_moe_megakernel_profile("sm_999x")


# =============================================================================
# 2. PTX Emission & Real `ptxas` Zero-Spill `.cubin` Compilation (`sm_120a` + `sm_121a`)
# =============================================================================
class TestWave42APTXAndCubinCompilation(unittest.TestCase):
    def test_emit_ptx_for_both_blackwell_targets(self) -> None:
        for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            ptx_r = emit_moe_megakernel_ptx(ROUTER_KERNEL_NAME, arch=arch)
            self.assertIn(f".version {exp_ver}", ptx_r)
            self.assertIn(f".target {arch}", ptx_r)
            self.assertIn(f".visible .entry {ROUTER_KERNEL_NAME}", ptx_r)
            self.assertIn("ld.global.v4.f32", ptx_r)
            self.assertIn("shfl.sync.bfly.b32", ptx_r)
            self.assertIn("griddepcontrol.launch_dependents", ptx_r)

            ptx_s = emit_moe_megakernel_ptx(SWIGLU_DOWN_SHARED_KERNEL_NAME, arch=arch)
            self.assertIn(f".version {exp_ver}", ptx_s)
            self.assertIn(f".target {arch}", ptx_s)
            self.assertIn(f".visible .entry {SWIGLU_DOWN_SHARED_KERNEL_NAME}", ptx_s)
            self.assertIn("cvt.rn.f16x2.e4m3x2", ptx_s)
            self.assertIn("shfl.sync.idx.b32", ptx_s)
            self.assertIn("red.global.add.u64", ptx_s)
            self.assertIn("red.global.add.f32", ptx_s)
            self.assertIn("griddepcontrol.wait", ptx_s)

            ptx_p = emit_moe_megakernel_ptx(PERSISTENT_MEGAKERNEL_NAME, arch=arch)
            self.assertIn(f".version {exp_ver}", ptx_p)
            self.assertIn(f".target {arch}", ptx_p)
            self.assertIn(f".visible .entry {PERSISTENT_MEGAKERNEL_NAME}", ptx_p)
            self.assertIn("cvt.rn.f16x2.e4m3x2", ptx_p)
            self.assertIn("shfl.sync.idx.b32", ptx_p)
            self.assertIn("atom.global.acq_rel.gpu.add.u32", ptx_p)
            self.assertIn("st.global.release.gpu.u32", ptx_p)
            self.assertIn("ld.global.acquire.gpu.u32", ptx_p)
            self.assertIn("red.global.add.u64", ptx_p)

        with self.assertRaises(ValueError):
            emit_moe_megakernel_ptx("hlx_nonexistent_kernel")

    @unittest.skipUnless(_ptxas_available(ARCH_RTX5090), "ptxas for sm_120a not available")
    def test_ptxas_zero_spill_cubin_sm120a(self) -> None:
        eng = FusedMoERouterSwiGLUMegakernel(arch=ARCH_RTX5090)
        arts = eng.compile_all(arch=ARCH_RTX5090, use_cache=True)
        self.assertEqual(set(arts.keys()), set(MEGAKERNEL_NAMES))
        for kname, art in arts.items():
            self.assertEqual(art.arch, ARCH_RTX5090)
            self.assertEqual(art.ptx_version, "8.7")
            self.assertTrue(art.stats.zero_spill, f"{kname}@sm_120a spilled: {art.stats.to_dict()}")
            self.assertEqual(art.stats.lmem_bytes, 0)
            self.assertEqual(art.stats.stack_frame_bytes, 0)
            self.assertEqual(art.stats.spill_store_bytes, 0)
            self.assertEqual(art.stats.spill_load_bytes, 0)
            self.assertGreater(art.stats.registers, 0)
            validate_cubin_elf(art.cubin_bytes)

    @unittest.skipUnless(_ptxas_available(ARCH_DGX_SPARK), "ptxas for sm_121a not available")
    def test_ptxas_zero_spill_cubin_sm121a(self) -> None:
        eng = FusedMoERouterSwiGLUMegakernel(arch=ARCH_DGX_SPARK)
        arts = eng.compile_all(arch=ARCH_DGX_SPARK, use_cache=True)
        self.assertEqual(set(arts.keys()), set(MEGAKERNEL_NAMES))
        for kname, art in arts.items():
            self.assertEqual(art.arch, ARCH_DGX_SPARK)
            self.assertEqual(art.ptx_version, "8.8")
            self.assertTrue(art.stats.zero_spill, f"{kname}@sm_121a spilled: {art.stats.to_dict()}")
            self.assertEqual(art.stats.lmem_bytes, 0)
            self.assertEqual(art.stats.stack_frame_bytes, 0)
            self.assertEqual(art.stats.spill_store_bytes, 0)
            self.assertEqual(art.stats.spill_load_bytes, 0)
            validate_cubin_elf(art.cubin_bytes)


# =============================================================================
# 3. Deterministic FP64 CPU Reference, Fallback & Runtime Wiring Tests
# =============================================================================
class TestWave42ACPUReferenceAndRuntimeWiring(unittest.TestCase):
    def test_cpu_router_qwen4_geometry_and_tie_breaking(self) -> None:
        import numpy as np

        rng = np.random.default_rng(101)
        x = rng.standard_normal((2, DEFAULT_QWEN4_HIDDEN_SIZE)).astype(np.float32) * 0.25
        w = rng.standard_normal((DEFAULT_QWEN4_NUM_EXPERTS, DEFAULT_QWEN4_HIDDEN_SIZE)).astype(np.float32) * 0.02
        b = rng.standard_normal((DEFAULT_QWEN4_NUM_EXPERTS,)).astype(np.float32) * 0.1
        tl = (np.arange(DEFAULT_QWEN4_NUM_EXPERTS, dtype=np.int32) % 3).astype(np.int32)
        sl = np.arange(DEFAULT_QWEN4_NUM_EXPERTS, dtype=np.int32)

        eng = FusedMoERouterSwiGLUMegakernel(arch=ARCH_RTX5090)
        res = eng.run_router_softmax_topk8_tier(
            x, w, router_bias=b, top_k=DEFAULT_QWEN4_TOP_K, renormalize=True, tier_lut=tl, slot_lut=sl, backend="cpu"
        )
        self.assertEqual(res.backend, "cpu")
        self.assertEqual(res.top_idx.shape, (2, 8))
        self.assertEqual(res.top_weights.shape, (2, 8))
        self.assertTrue(np.allclose(np.sum(res.top_weights, axis=-1), 1.0, atol=1e-6))
        self.assertTrue(np.array_equal(res.top_tiers, tl[res.top_idx]))
        self.assertTrue(np.array_equal(res.top_slots, sl[res.top_idx]))

        # Deterministic lowest-index tie-breaking with identical logits
        x_tie = np.zeros((1, 64), dtype=np.float32)
        w_tie = np.zeros((32, 64), dtype=np.float32)
        b_tie = np.full((32,), 500.0, dtype=np.float32)  # extreme logit + exact 32-way tie!
        res_tie = ref_moe_router_softmax_topk8_tier_f64(x_tie, w_tie, router_bias=b_tie, top_k=8, renormalize=True)
        self.assertTrue(np.array_equal(res_tie.top_idx[0], np.arange(8, dtype=np.int32)))
        self.assertTrue(np.allclose(res_tie.top_weights[0], np.full((8,), 0.125, dtype=np.float32), atol=1e-6))
        self.assertTrue(np.all(np.isfinite(res_tie.top_weights)))

    def test_cpu_mixed_tier_moe_variants(self) -> None:
        import numpy as np

        rng = np.random.default_rng(202)
        eng = FusedMoERouterSwiGLUMegakernel(arch=ARCH_DGX_SPARK)

        # Variant 1: Mixed Hero+Warm FP8 + Cold LUT2 + Shared with sigmoid gate
        w_mix = build_synthetic_moe_layer_weights(
            hidden_size=128,
            num_experts=32,
            top_k=4,
            moe_intermediate_size=64,
            shared_intermediate_size=64,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=6,
            fp8_group_size_d=64,
            fp8_group_size_i=64,
            lut2_group_size_d=64,
            lut2_group_size_i=64,
            with_shared_expert=True,
            with_shared_gate=True,
            seed=7,
        )
        x = (rng.standard_normal((2, 128)) * 0.3).astype(np.float32)
        y_ref, r_ref = ref_moe_full_megakernel_f64(x, w_mix)
        y_p, r_p = eng.forward(x, w_mix, mode="persistent", backend="cpu")
        y_2, _ = eng.forward(x, w_mix, mode="two_stage", backend="cpu")
        self.assertTrue(np.allclose(y_p, y_ref, atol=1e-6))
        self.assertTrue(np.allclose(y_2, y_ref, atol=1e-6))
        self.assertTrue(np.array_equal(r_p.top_idx, r_ref.top_idx))

        # Variant 2: Pure Cold LUT2 with FP32 per-expert codebook, no shared expert
        w_cold = build_synthetic_moe_layer_weights(
            hidden_size=64,
            num_experts=16,
            top_k=4,
            moe_intermediate_size=32,
            shared_intermediate_size=0,
            num_hero_fp8_slots=0,
            num_warm_fp8_slots=0,
            num_cold_lut2_slots=4,
            lut2_group_size_d=None,
            lut2_group_size_i=None,
            lut2_f16x2_codebook=False,
            lut2_codebook_per_expert=True,
            with_shared_expert=False,
            seed=11,
        )
        x2 = (rng.standard_normal((1, 64)) * 0.3).astype(np.float32)
        y_c, r_c = eng.forward(x2, w_cold, mode="persistent", backend="cpu")
        self.assertEqual(y_c.shape, (1, 64))
        self.assertTrue(np.all(np.isfinite(y_c)))
        self.assertTrue(np.all(r_c.top_tiers == TIER_COLD))

        # Variant 3: Pure FP8 (Hero/Warm only, no Cold LUT2), shared expert without sigmoid gate
        w_fp8 = build_synthetic_moe_layer_weights(
            hidden_size=64,
            num_experts=16,
            top_k=4,
            moe_intermediate_size=32,
            shared_intermediate_size=48,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=0,
            fp8_group_size_d=None,
            fp8_group_size_i=None,
            with_shared_expert=True,
            with_shared_gate=False,
            seed=13,
        )
        y_f, r_f = eng.forward(x2, w_fp8, mode="persistent", backend="cpu")
        self.assertEqual(y_f.shape, (1, 64))
        self.assertTrue(np.all(np.isfinite(y_f)))
        self.assertTrue(np.all(np.isin(r_f.top_tiers, [TIER_HERO, TIER_WARM])))

    def test_attach_to_qwen4_runtime_and_telemetry(self) -> None:
        class _FakeMLP:
            def __init__(self, has_lut2: bool = True) -> None:
                self.gate = object()
                self.experts = SimpleNamespace(_cold_lut2_layer=(object() if has_lut2 else None))
                self.shared_expert = object()

        class _FakeModel:
            def __init__(self) -> None:
                self._mods = [_FakeMLP(True), _FakeMLP(True), _FakeMLP(False)]

            def modules(self) -> list[Any]:
                return list(self._mods)

        for arch, exp_profile in (
            (ARCH_RTX5090, "rtx5090_sm120a_gddr7"),
            (ARCH_DGX_SPARK, "dgx_spark_sm121a_lpddr5x"),
        ):
            rt = SimpleNamespace(
                device="cuda:0",
                _hardware_profile={"arch": arch},
                text_config=SimpleNamespace(
                    hidden_size=2048,
                    num_experts=256,
                    num_experts_per_tok=8,
                    moe_intermediate_size=512,
                    shared_expert_intermediate_size=512,
                ),
                model=_FakeModel(),
                _moe_router_info={},
            )
            eng = FusedMoERouterSwiGLUMegakernel()
            info = eng.attach_to_qwen4_runtime(rt, auto_warmup=False)
            self.assertTrue(info["attached"])
            self.assertEqual(info["arch"], arch)
            self.assertEqual(info["profile"], exp_profile)
            self.assertTrue(info["megakernel_eligible"])
            self.assertEqual(info["moe_layers_discovered"], 3)
            self.assertEqual(info["shared_expert_layers_discovered"], 3)
            self.assertEqual(info["lut2_layers_discovered"], 2)
            self.assertIs(rt._fused_moe_megakernel, eng)
            self.assertTrue(callable(rt.fused_moe_megakernel_telemetry))
            self.assertTrue(rt._moe_router_info["wave42a_megakernel_attached"])

            eng.record_timing_telemetry(router_us=10.5, moe_total_us=34.2, speedup_vs_eager_x=85.4)
            tel = rt.fused_moe_megakernel_telemetry()
            for req_key in ("megakernel_launches", "router_us", "moe_total_us", "speedup_vs_eager_x"):
                self.assertIn(req_key, tel)
            self.assertAlmostEqual(tel["router_us"], 10.5, places=3)
            self.assertAlmostEqual(tel["moe_total_us"], 34.2, places=3)
            self.assertAlmostEqual(tel["speedup_vs_eager_x"], 85.4, places=3)

            eng.reset_telemetry()
            self.assertEqual(eng.telemetry()["megakernel_launches"], 0)
            self.assertEqual(eng.telemetry()["router_us"], 0.0)

            eng.detach_from_qwen4_runtime(rt)
            self.assertIsNone(rt._fused_moe_megakernel)
            self.assertFalse(rt._moe_router_info["wave42a_megakernel_attached"])


# =============================================================================
# 4. Live RTX 5090 (`sm_120a`) CUDA Verification (STRICTLY < 12 MB PEAK VRAM!)
# =============================================================================
@unittest.skipUnless(_cuda_runtime_available(), "CUDA GPU not available")
class TestWave42ALiveRTX5090CUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eng = FusedMoERouterSwiGLUMegakernel(arch=ARCH_RTX5090)
        cls.warm = cls.eng.warmup(arch=ARCH_RTX5090, load_to_gpu=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.eng.close()
        import torch

        torch.cuda.empty_cache()

    def test_router_qwen4_geometry_single_cta_and_split_e_parity(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4201)
        d, e, k = DEFAULT_QWEN4_HIDDEN_SIZE, DEFAULT_QWEN4_NUM_EXPERTS, DEFAULT_QWEN4_TOP_K
        x_np = (rng.standard_normal((2, d)) * 0.45).astype(np.float32)
        w_np = (rng.standard_normal((e, d)) * (1.0 / math.sqrt(d))).astype(np.float32)
        b_np = (rng.standard_normal((e,)) * 0.05).astype(np.float32)
        tl_np = (np.arange(e, dtype=np.int32) % 3).astype(np.int32)
        sl_np = ((np.arange(e, dtype=np.int32) * 7) % 64).astype(np.int32)

        for renorm in (True, False):
            ref = ref_moe_router_softmax_topk8_tier_f64(
                x_np, w_np, router_bias=b_np, top_k=k, renormalize=renorm, tier_lut=tl_np, slot_lut=sl_np, return_logits=True
            )
            x_g = torch.from_numpy(x_np.copy()).cuda()
            w_g = torch.from_numpy(w_np.copy()).cuda()
            b_g = torch.from_numpy(b_np.copy()).cuda()
            tl_g = torch.from_numpy(tl_np.copy()).cuda()
            sl_g = torch.from_numpy(sl_np.copy()).cuda()

            for split_e in (1, 16):
                for idx_dt in ("int32", "int64"):
                    res = self.eng.run_router_softmax_topk8_tier(
                        x_g,
                        w_g,
                        router_bias=b_g,
                        top_k=k,
                        renormalize=renorm,
                        tier_lut=tl_g,
                        slot_lut=sl_g,
                        idx_dtype=idx_dt,
                        return_logits=True,
                        split_e=split_e,
                        backend="cuda",
                        synchronize=True,
                    )
                    w_err = float(np.max(np.abs(res.top_weights.cpu().numpy() - ref.top_weights)))
                    lg_err = float(np.max(np.abs(res.router_logits.cpu().numpy() - ref.router_logits)))
                    self.assertLessEqual(w_err, 1e-4, f"renorm={renorm} split_e={split_e} w_err={w_err}")
                    self.assertLessEqual(lg_err, 1e-4, f"renorm={renorm} split_e={split_e} lg_err={lg_err}")
                    self.assertTrue(
                        np.array_equal(res.top_idx.cpu().numpy().astype(np.int32), ref.top_idx),
                        f"Top-8 ID mismatch for split_e={split_e}",
                    )
                    self.assertTrue(np.array_equal(res.top_tiers.cpu().numpy(), ref.top_tiers))
                    self.assertTrue(np.array_equal(res.top_slots.cpu().numpy(), ref.top_slots))
            del x_g, w_g, b_g, tl_g, sl_g
        torch.cuda.empty_cache()

    def test_router_bf16_large_d_and_unaligned_general_path(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4202)
        # 1. BF16 Qwen4 D=2048, E=256, K=8
        x_bf = (torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16) * 0.35).contiguous()
        w_bf = (torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        tl_g = (torch.arange(256, device="cuda", dtype=torch.int32) % 3).contiguous()
        ref_bf = ref_moe_router_softmax_topk8_tier_f64(x_bf, w_bf, top_k=8, renormalize=True, tier_lut=tl_g)
        res_bf = self.eng.run_router_softmax_topk8_tier(
            x_bf, w_bf, top_k=8, renormalize=True, tier_lut=tl_g, backend="cuda", synchronize=True
        )
        self.assertTrue(np.array_equal(res_bf.top_idx.cpu().numpy(), ref_bf.top_idx))
        self.assertLessEqual(float(np.max(np.abs(res_bf.top_weights.float().cpu().numpy() - ref_bf.top_weights))), 2e-3)
        del x_bf, w_bf, tl_g

        # 2. Large D > 2048 (D=2304, E=64) & unaligned D=130, E=37, K=5 (general SMEM tiled path)
        for d_val, e_val, k_val in ((2304, 64, 8), (130, 37, 5)):
            x_np = (rng.standard_normal((2, d_val)) * 0.4).astype(np.float32)
            w_np = (rng.standard_normal((e_val, d_val)) * (1.0 / math.sqrt(d_val))).astype(np.float32)
            b_np = (rng.standard_normal((e_val,)) * 0.05).astype(np.float32)
            ref_g = ref_moe_router_softmax_topk8_tier_f64(x_np, w_np, router_bias=b_np, top_k=k_val, renormalize=True)
            res_g = self.eng.run_router_softmax_topk8_tier(
                torch.from_numpy(x_np.copy()).cuda(),
                torch.from_numpy(w_np.copy()).cuda(),
                router_bias=torch.from_numpy(b_np.copy()).cuda(),
                top_k=k_val,
                renormalize=True,
                backend="cuda",
                synchronize=True,
            )
            self.assertTrue(np.array_equal(res_g.top_idx.cpu().numpy(), ref_g.top_idx))
            self.assertLessEqual(float(np.max(np.abs(res_g.top_weights.cpu().numpy() - ref_g.top_weights))), 1e-4)

        # 3. Exact GPU tie-break verification (identical logits -> lowest indices 0..7)
        x_t = torch.zeros((1, 128), dtype=torch.float32, device="cuda")
        w_t = torch.zeros((64, 128), dtype=torch.float32, device="cuda")
        b_t = torch.full((64,), 250.0, dtype=torch.float32, device="cuda")
        res_t = self.eng.run_router_softmax_topk8_tier(
            x_t, w_t, router_bias=b_t, top_k=8, renormalize=True, backend="cuda", synchronize=True
        )
        self.assertTrue(np.array_equal(res_t.top_idx.cpu().numpy()[0], np.arange(8, dtype=np.int32)))
        self.assertTrue(np.allclose(res_t.top_weights.cpu().numpy()[0], np.full((8,), 0.125), atol=1e-6))
        del x_t, w_t, b_t
        torch.cuda.empty_cache()

    def test_fused_swiglu_down_shared_and_persistent_megakernel_parity(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4203)
        # Mixed Hero (FP8) + Warm (FP8) + Cold (.hlx_lut2 f16x2 + fp16 scales) + Shared (FP8 + sigmoid gate)
        w_cpu = build_synthetic_moe_layer_weights(
            hidden_size=512,
            num_experts=256,
            top_k=8,
            moe_intermediate_size=128,
            shared_intermediate_size=128,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=4,
            fp8_group_size_d=128,
            fp8_group_size_i=128,
            lut2_group_size_d=128,
            lut2_group_size_i=128,
            fp8_scale_dtype="fp32",
            lut2_scale_dtype="fp16",
            lut2_f16x2_codebook=True,
            with_shared_expert=True,
            with_shared_gate=True,
            seed=77,
        )
        w_gpu = w_cpu.to_torch("cuda:0")

        for m_tok in (1, 3):
            x_np = (rng.standard_normal((m_tok, 512)) * 0.35).astype(np.float32)
            y_ref, r_ref = ref_moe_full_megakernel_f64(x_np, w_cpu)
            x_g = torch.from_numpy(x_np.copy()).cuda()

            # 1-launch persistent cooperative megakernel (both deterministic Q35.28 & raw FP32 atomic)
            for det in (True, False):
                for tile_i in (32, 64, 128):
                    y_p, r_p = self.eng.forward(
                        x_g, w_gpu, mode="persistent", tile_i=tile_i, deterministic=det, backend="cuda", synchronize=True
                    )
                    err_p = float(np.max(np.abs(y_p.cpu().numpy() - y_ref)))
                    self.assertLessEqual(err_p, 1e-4, f"persistent M={m_tok} tile_i={tile_i} det={det} err={err_p}")
                    self.assertTrue(np.array_equal(r_p.top_idx.cpu().numpy(), r_ref.top_idx))

            # 2-stage PDL chain
            y_2, r_2 = self.eng.forward(x_g, w_gpu, mode="two_stage", backend="cuda", synchronize=True)
            err_2 = float(np.max(np.abs(y_2.cpu().numpy() - y_ref)))
            self.assertLessEqual(err_2, 1e-4, f"two_stage M={m_tok} err={err_2}")
            self.assertTrue(np.array_equal(r_2.top_idx.cpu().numpy(), r_ref.top_idx))

            # Standalone Kernel 2 with explicit router outputs
            y_k2 = self.eng.run_fused_swiglu_down_shared(
                x_g,
                w_gpu,
                torch.from_numpy(r_ref.top_idx.copy()).cuda(),
                torch.from_numpy(r_ref.top_weights.copy()).cuda(),
                top_tiers=torch.from_numpy(r_ref.top_tiers.copy()).cuda(),
                top_slots=torch.from_numpy(r_ref.top_slots.copy()).cuda(),
                backend="cuda",
                synchronize=True,
            )
            err_k2 = float(np.max(np.abs(y_k2.cpu().numpy() - y_ref)))
            self.assertLessEqual(err_k2, 1e-4, f"standalone K2 M={m_tok} err={err_k2}")
            del x_g

        # BF16 input/output path check (compare against BF16-rounded FP64 reference: <= 1 BF16 ULP!)
        x_bf = (torch.randn(1, 512, device="cuda", dtype=torch.bfloat16) * 0.35).contiguous()
        y_ref_bf, _ = ref_moe_full_megakernel_f64(x_bf, w_cpu)
        y_bf, _ = self.eng.forward(x_bf, w_gpu, mode="persistent", backend="cuda", synchronize=True)
        self.assertEqual(y_bf.dtype, torch.bfloat16)
        y_ref_bf_q = torch.from_numpy(y_ref_bf).to(torch.bfloat16).float().numpy()
        y_bf_f32 = y_bf.float().cpu().numpy()
        rel_err_bf = float(np.max(np.abs(y_bf_f32 - y_ref_bf)) / max(1.0, float(np.max(np.abs(y_ref_bf)))))
        self.assertLessEqual(rel_err_bf, 8e-3, f"BF16 relative error too high: {rel_err_bf}")
        # Verify exact match to BF16-rounded FP64 reference within 1 BF16 ULP
        ulp_bound = np.maximum(np.abs(y_ref_bf_q) / 128.0, 1e-3)
        self.assertTrue(
            bool(np.all(np.abs(y_bf_f32 - y_ref_bf_q) <= ulp_bound * 1.01)),
            f"BF16 output exceeded 1 ULP vs FP64 reference",
        )
        del w_gpu, x_bf
        torch.cuda.empty_cache()

    def test_per_row_fp32_codebook_and_unaligned_fallbacks_cuda(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4204)
        # Unaligned D=130, I=66, I_sh=50, per-row scales, FP32 per-expert LUT2 codebook, no shared gate
        w_cpu = build_synthetic_moe_layer_weights(
            hidden_size=130,
            num_experts=32,
            top_k=4,
            moe_intermediate_size=66,
            shared_intermediate_size=50,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=4,
            fp8_group_size_d=None,
            fp8_group_size_i=None,
            lut2_group_size_d=None,
            lut2_group_size_i=None,
            fp8_scale_dtype="fp16",
            lut2_scale_dtype="fp32",
            lut2_f16x2_codebook=False,
            lut2_codebook_per_expert=True,
            with_shared_expert=True,
            with_shared_gate=False,
            seed=99,
        )
        x_np = (rng.standard_normal((2, 130)) * 0.4).astype(np.float32)
        y_ref, r_ref = ref_moe_full_megakernel_f64(x_np, w_cpu)
        w_gpu = w_cpu.to_torch("cuda:0")
        x_g = torch.from_numpy(x_np.copy()).cuda()

        y_p, r_p = self.eng.forward(x_g, w_gpu, mode="persistent", tile_i=32, backend="cuda", synchronize=True)
        err = float(np.max(np.abs(y_p.cpu().numpy() - y_ref)))
        self.assertLessEqual(err, 1e-4, f"unaligned/per-row/fp32-cb err={err}")
        self.assertTrue(np.array_equal(r_p.top_idx.cpu().numpy(), r_ref.top_idx))

        # No shared expert variant
        w_nosh = build_synthetic_moe_layer_weights(
            hidden_size=128,
            num_experts=16,
            top_k=4,
            moe_intermediate_size=64,
            shared_intermediate_size=0,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=0,
            num_cold_lut2_slots=2,
            with_shared_expert=False,
            seed=105,
        )
        x2_np = (rng.standard_normal((1, 128)) * 0.4).astype(np.float32)
        y2_ref, _ = ref_moe_full_megakernel_f64(x2_np, w_nosh)
        w2_gpu = w_nosh.to_torch("cuda:0")
        y2_p, _ = self.eng.forward(torch.from_numpy(x2_np.copy()).cuda(), w2_gpu, mode="persistent", backend="cuda", synchronize=True)
        self.assertLessEqual(float(np.max(np.abs(y2_p.cpu().numpy() - y2_ref))), 1e-4)

        del w_gpu, x_g, w2_gpu
        torch.cuda.empty_cache()

    def test_cudagraph_bit_exact_zero_diff_replay(self) -> None:
        import numpy as np
        import torch

        rng = np.random.default_rng(4205)
        w_cpu = build_synthetic_moe_layer_weights(
            hidden_size=256,
            num_experts=64,
            top_k=8,
            moe_intermediate_size=128,
            shared_intermediate_size=128,
            num_hero_fp8_slots=2,
            num_warm_fp8_slots=2,
            num_cold_lut2_slots=4,
            seed=314,
        )
        w_gpu = w_cpu.to_torch("cuda:0")
        x_a = (rng.standard_normal((1, 256)) * 0.4).astype(np.float32)
        x_b = (rng.standard_normal((1, 256)) * 0.4).astype(np.float32)
        y_ref_a, _ = ref_moe_full_megakernel_f64(x_a, w_cpu)
        y_ref_b, _ = ref_moe_full_megakernel_f64(x_b, w_cpu)

        x_static = torch.from_numpy(x_a.copy()).cuda()
        out_static = torch.empty((1, 256), dtype=torch.float32, device="cuda")
        sc = MoEMegakernelScratchBuffers.allocate(max_m=1, max_d=256, max_e=64, max_k=8, device="cuda:0")

        for mode in ("persistent", "two_stage"):
            x_static.copy_(torch.from_numpy(x_a.copy()).cuda())
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.eng.forward(
                    x_static, w_gpu, mode=mode, out=out_static, scratch=sc, backend="cuda", stream=int(s.cuda_stream)
                )
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    self.eng.forward(
                        x_static, w_gpu, mode=mode, out=out_static, scratch=sc, backend="cuda", stream=int(s.cuda_stream)
                    )
            torch.cuda.current_stream().wait_stream(s)

            # Replay 1 & Replay 2 on input A -> MUST be bit-exact 0.0 diff!
            out_static.fill_(-123.0)
            g.replay()
            torch.cuda.synchronize()
            r1 = out_static.detach().clone()

            out_static.fill_(456.0)
            g.replay()
            torch.cuda.synchronize()
            r2 = out_static.detach().clone()

            self.assertEqual(float((r1 - r2).abs().max().item()), 0.0, f"Non-zero CUDAGraph replay diff in {mode}")
            self.assertLessEqual(float(np.max(np.abs(r1.cpu().numpy() - y_ref_a))), 1e-4)

            # Mutate static input in-place -> input B, replay -> matches FP64 reference for B!
            x_static.copy_(torch.from_numpy(x_b.copy()).cuda())
            g.replay()
            torch.cuda.synchronize()
            rb = out_static.detach().clone()
            self.assertLessEqual(float(np.max(np.abs(rb.cpu().numpy() - y_ref_b))), 1e-4)
            self.assertGreater(float((rb - r1).abs().max().item()), 1e-3)
            del g, s, r1, r2, rb

        del w_gpu, x_static, out_static, sc
        torch.cuda.empty_cache()

    def test_live_rtx5090_benchmark_speedup_and_strict_vram_budget(self) -> None:
        res = self.eng.benchmark_live_rtx5090(warmup_iters=15, timed_iters=80)
        self.assertTrue(res.zero_spill_verified)
        self.assertLessEqual(res.router_max_abs_err, 1e-4)
        self.assertEqual(res.router_top8_match_pct, 100.0)
        self.assertLessEqual(res.moe_persistent_max_abs_err, 1e-4)
        self.assertLessEqual(res.moe_two_stage_max_abs_err, 1e-4)
        self.assertEqual(res.cudagraph_replay_max_diff, 0.0)
        self.assertLess(res.peak_vram_mb, 12.0, f"Peak VRAM {res.peak_vram_mb} MB exceeded 12 MB budget!")
        self.assertLess(res.megakernel_peak_vram_mb, 4.0)
        self.assertGreater(res.router_speedup_x, 1.5)
        self.assertGreater(res.speedup_vs_eager_x, 5.0)

        tel = self.eng.telemetry()
        self.assertGreater(tel["megakernel_launches"], 0)
        self.assertGreater(tel["router_us"], 0.0)
        self.assertGreater(tel["moe_total_us"], 0.0)
        self.assertGreater(tel["speedup_vs_eager_x"], 1.0)
        self.assertTrue(tel["zero_spill_verified"])


if __name__ == "__main__":
    unittest.main()
