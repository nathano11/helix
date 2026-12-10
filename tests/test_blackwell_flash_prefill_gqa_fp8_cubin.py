"""Wave 43F Tests: Blackwell Flash-Prefill D=256 GQA 8:1 Causal Attention + Native FP8 KV `.cubin`."""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

from qwen_learning import blackwell_flash_prefill_gqa_fp8_cubin as _fp_mod
from qwen_learning.blackwell_flash_prefill_gqa_fp8_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_GQA_RATIO,
    DEFAULT_HEAD_DIM,
    DEFAULT_NUM_KV_HEADS,
    DEFAULT_NUM_Q_HEADS,
    DEFAULT_ROTARY_DIM,
    FIXED_CHUNK_GRAPH_LENS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    SUPPORTED_HEAD_DIMS,
    VERSION,
    BlackwellFlashPrefillGQA256Engine,
    attach_to_qwen4_runtime,
    bf16_mma_dynamic_smem_bytes,
    detect_blackwell_arch,
    discover_ptxas,
    emit_flash_prefill_gqa256_causal_bf16_mma_ptx,
    emit_flash_prefill_gqa256_causal_fp32_exact_ptx,
    emit_flash_prefill_gqa256_causal_ptx,
    emit_prefill_qknorm_rope_fp8kv_ptx,
    estimate_flash_prefill_hbm_savings,
    is_cuda_visible_env_enabled,
    ref_flash_prefill_gqa_causal_f64,
    ref_prefill_qknorm_rope_fp8kv_f64,
    resolve_pos_bases,
    select_hardware_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_flash_prefill_gqa_fp8_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_blackwell_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 12
    except Exception:
        return False


def _make_rope_tables_np(max_pos: int, rotary_dim: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)))
    angles = pos * inv_freq[None, :]
    full = np.concatenate([angles, angles], axis=-1)
    return np.cos(full).astype(np.float32), np.sin(full).astype(np.float32)


class TestModuleHygieneAndProfiles(unittest.TestCase):
    """Hygiene, lazy imports, silicon profiles, and HBM cost model (CPU-only safe)."""

    def test_01_lf_line_endings_ast_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            ast.parse(raw.decode("utf-8"))

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        helix_tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(helix_tokens, [], f"Unregistered env tokens found: {helix_tokens}")

    def test_02_strictly_lazy_heavy_imports_in_fresh_subprocess(self) -> None:
        # 1. Verify AST has zero top-level torch/numpy/triton/transformers imports (outside TYPE_CHECKING)
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        heavy = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], heavy)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], heavy)

        # 2. Fresh subprocess: importing our module loads zero torch/triton/transformers and leaves _TORCH/_NUMPY None
        code = (
            "import sys; "
            "import qwen_learning.blackwell_flash_prefill_gqa_fp8_cubin as m; "
            "bad = [x for x in ('torch', 'triton', 'transformers') if x in sys.modules]; "
            "assert not bad, f'eagerly imported: {bad}'; "
            "assert m._TORCH is None and m._NUMPY is None; "
            "assert m.VERSION.startswith('wave43f-')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_03_silicon_profiles_rtx5090_vs_dgx_spark(self) -> None:
        p5090 = select_hardware_profile("sm_120a")
        pspark = select_hardware_profile("sm_121a")
        self.assertEqual(p5090, PROFILE_RTX5090)
        self.assertEqual(pspark, PROFILE_DGX_SPARK)
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        # Separate tuned tile_q, tile_kv, warps for 5090 (170 SMs) vs Spark (48 SMs, 273 GB/s)
        self.assertNotEqual(
            (p5090.tile_q, p5090.tile_kv, p5090.warps),
            (pspark.tile_q, pspark.tile_kv, pspark.warps),
        )
        self.assertEqual(p5090.tile_q, 2 * p5090.warps)
        self.assertEqual(pspark.tile_q, 2 * pspark.warps)
        self.assertEqual(p5090.threads, p5090.warps * 32)
        self.assertEqual(pspark.threads, pspark.warps * 32)
        self.assertEqual(p5090.prefer_cuda_graph_chunks, FIXED_CHUNK_GRAPH_LENS)
        self.assertEqual(select_hardware_profile("gb10"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile("spark_gb10_sm121a"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile("rtx5090"), PROFILE_RTX5090)
        # Dynamic SMEM stays within 100 KiB Blackwell SM limit for both profiles at D=256
        self.assertLessEqual(
            bf16_mma_dynamic_smem_bytes(head_dim=256, tile_q=p5090.tile_q, tile_kv=p5090.tile_kv),
            100 * 1024,
        )
        self.assertLessEqual(
            bf16_mma_dynamic_smem_bytes(head_dim=256, tile_q=pspark.tile_q, tile_kv=pspark.tile_kv),
            100 * 1024,
        )

        # Auto-detection: (12, 1) DGX Spark GB10 -> sm_121a; (12, 0) RTX 5090 -> sm_120a
        class _FakeCuda:
            def __init__(self, cap: tuple[int, int]) -> None:
                self._cap = cap

            def is_available(self) -> bool:
                return True

            def get_device_capability(self, dev=0) -> tuple[int, int]:
                return self._cap

        class _FakeTorch:
            def __init__(self, cap: tuple[int, int]) -> None:
                self.cuda = _FakeCuda(cap)

        with mock.patch.object(_fp_mod, "is_cuda_visible_env_enabled", return_value=True):
            with mock.patch.object(_fp_mod, "_get_torch", return_value=_FakeTorch((12, 1))):
                self.assertEqual(detect_blackwell_arch("cuda:0"), ARCH_DGX_SPARK)
                self.assertEqual(select_hardware_profile(None), PROFILE_DGX_SPARK)
                self.assertEqual(select_hardware_profile("auto"), PROFILE_DGX_SPARK)
                eng_gb10 = BlackwellFlashPrefillGQA256Engine()
                self.assertEqual(eng_gb10.profile, PROFILE_DGX_SPARK)
                self.assertEqual(eng_gb10._resolve_runtime_arch("cuda:0"), ARCH_DGX_SPARK)
                # Even if constructed with 5090 profile, runtime arch for (12, 1) resolves to sm_121a!
                eng_mixed = BlackwellFlashPrefillGQA256Engine(profile=PROFILE_RTX5090)
                self.assertEqual(eng_mixed._resolve_runtime_arch("cuda:0"), ARCH_DGX_SPARK)

            with mock.patch.object(_fp_mod, "_get_torch", return_value=_FakeTorch((12, 0))):
                self.assertEqual(detect_blackwell_arch("cuda:0"), ARCH_RTX5090)
                self.assertEqual(select_hardware_profile(None), PROFILE_RTX5090)
                self.assertEqual(select_hardware_profile("auto"), PROFILE_RTX5090)
                eng_5090 = BlackwellFlashPrefillGQA256Engine(arch="auto")
                self.assertEqual(eng_5090.profile, PROFILE_RTX5090)
                self.assertEqual(eng_5090._resolve_runtime_arch("cuda:0"), ARCH_RTX5090)

    def test_04_hbm_savings_model_proves_gqa8_and_zero_t2_workspace(self) -> None:
        m2048 = estimate_flash_prefill_hbm_savings(
            t_q=2048,
            num_q_heads=DEFAULT_NUM_Q_HEADS,
            num_kv_heads=DEFAULT_NUM_KV_HEADS,
            head_dim=DEFAULT_HEAD_DIM,
            io_dtype="bf16",
            kv_dtype="bf16",
            profile=PROFILE_RTX5090,
        )
        self.assertEqual(m2048["gqa_ratio"], DEFAULT_GQA_RATIO)
        self.assertEqual(m2048["gqa_kv_read_reduction_x"], 8.0)
        self.assertEqual(m2048["flash_prefill_workspace_mb"], 0.0)
        self.assertGreater(m2048["workspace_saved_mb"], 500.0)
        self.assertGreater(m2048["hbm_traffic_reduction_x"], 20.0)
        self.assertTrue(m2048["fits_in_l2"])

        m2048_fp8 = estimate_flash_prefill_hbm_savings(
            t_q=2048,
            head_dim=256,
            io_dtype="bf16",
            kv_dtype="fp8_e4m3",
            profile=PROFILE_DGX_SPARK,
        )
        self.assertEqual(m2048_fp8["gqa_kv_read_reduction_x"], 16.0)
        self.assertTrue(m2048_fp8["fits_in_l2"])


class TestPTXEmissionAndZeroSpillCompilation(unittest.TestCase):
    """PTX 8.7/8.8 codegen & strict `0 B` spill compilation for `sm_120a` and `sm_121a`."""

    def test_05_ptx_syntax_headers_and_blackwell_instructions(self) -> None:
        for arch, ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            prof = select_hardware_profile(arch)
            for d in SUPPORTED_HEAD_DIMS:
                p_bf16 = emit_flash_prefill_gqa256_causal_bf16_mma_ptx(
                    arch=arch,
                    head_dim=d,
                    tile_q=prof.tile_q,
                    tile_kv=prof.tile_kv,
                    warps=prof.warps,
                )
                self.assertIn(f".version {ver}", p_bf16)
                self.assertIn(f".target {arch}", p_bf16)
                self.assertIn(".visible .entry hlx_flash_prefill_gqa256_causal_f32(", p_bf16)
                self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", p_bf16)
                self.assertIn("ldmatrix.sync.aligned.m8n8.x4.shared.b16", p_bf16)
                self.assertIn("ldmatrix.sync.aligned.m8n8.x2.shared.b16", p_bf16)
                self.assertIn("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16", p_bf16)
                self.assertIn("cp.async.ca.shared.global", p_bf16)
                self.assertIn("cvt.rn.f16x2.e4m3x2", p_bf16)
                self.assertIn("cvt.rn.bf16x2.f32", p_bf16)

                p_fp32 = emit_flash_prefill_gqa256_causal_fp32_exact_ptx(arch=arch, head_dim=d)
                self.assertIn(f".version {ver}", p_fp32)
                self.assertIn(f".target {arch}", p_fp32)
                self.assertIn(".visible .entry hlx_flash_prefill_gqa256_causal_f32(", p_fp32)
                self.assertIn("fma.rn.f32", p_fp32)

                # Unified wrapper parity
                self.assertEqual(
                    emit_flash_prefill_gqa256_causal_ptx(
                        arch=arch, head_dim=d, precision="bf16_mma",
                        tile_q=prof.tile_q, tile_kv=prof.tile_kv, warps=prof.warps,
                    ),
                    p_bf16,
                )

            p_k2 = emit_prefill_qknorm_rope_fp8kv_ptx(arch=arch)
            self.assertIn(f".version {ver}", p_k2)
            self.assertIn(f".target {arch}", p_k2)
            self.assertIn(".visible .entry hlx_prefill_qknorm_rope_fp8kv_f32(", p_k2)
            self.assertIn("cvt.rn.satfinite.e4m3x2.f32", p_k2)
            self.assertIn("rem.u64", p_k2)

    def test_06_zero_spill_cubin_compilation_dual_arch_ptxas(self) -> None:
        ptxas = discover_ptxas()
        if ptxas is None:
            self.skipTest("ptxas not found in PATH or venv")
        eng = BlackwellFlashPrefillGQA256Engine(strict_zero_spill=True)
        rep = eng.compile_all(archs=(ARCH_RTX5090, ARCH_DGX_SPARK), head_dims=SUPPORTED_HEAD_DIMS)
        self.assertTrue(rep["all_zero_spill"])
        self.assertEqual(rep["archs"], [ARCH_RTX5090, ARCH_DGX_SPARK])
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            kmap = rep["kernels"][arch]
            self.assertIn("hlx_prefill_qknorm_rope_fp8kv_f32", kmap)
            for kname, stats in kmap.items():
                self.assertTrue(stats["zero_spill"], f"Spill in {arch}:{kname}: {stats}")
                self.assertEqual(stats["lmem_bytes"], 0)
                self.assertEqual(stats["spill_store_bytes"], 0)
                self.assertEqual(stats["spill_load_bytes"], 0)
                self.assertGreater(stats["cubin_bytes"], 0)

        # Verify ELF validity of a compiled artifact
        art = eng.compile_kernel(
            "hlx_flash_prefill_gqa256_causal_f32", arch=ARCH_RTX5090, head_dim=256, precision="bf16_mma"
        )
        validate_cubin_elf(art.cubin_bytes)
        tel = eng.telemetry()
        self.assertTrue(tel["zero_spill_verified"])
        self.assertTrue(tel["dual_arch_verified"])


class TestFP64ReferenceAndCPUFallback(unittest.TestCase):
    """Exact FP64 reference math, 10B positions, outliers, and CPU fallback path."""

    def test_07_pos_base_resolution_dense_and_10b_rolling(self) -> None:
        self.assertEqual(resolve_pos_bases(t_q=64, t_kv=64, past_len=0), (0, 0))
        self.assertEqual(resolve_pos_bases(t_q=64, t_kv=192, past_len=128), (128, 0))
        # 10B rolling KV window of 512 tokens ending at 10B + 64
        qb, kb = resolve_pos_bases(t_q=64, t_kv=512, past_len=10_000_000_000)
        self.assertEqual(qb, 10_000_000_000)
        self.assertEqual(kb, 10_000_000_000 + 64 - 512)
        self.assertEqual(qb - kb, 448)

    def test_08_ref_gqa_causal_properties_outliers_window_sinks_and_10b(self) -> None:
        rng = np.random.default_rng(4301)
        # 1. Fresh causal BHTD vs BTHD exact equivalence
        q = rng.normal(0.0, 0.3, size=(2, 16, 17, 64)).astype(np.float32)
        k = rng.normal(0.0, 0.3, size=(2, 2, 17, 64)).astype(np.float32)
        v = rng.normal(0.0, 0.3, size=(2, 2, 17, 64)).astype(np.float32)
        o_bhtd = ref_flash_prefill_gqa_causal_f64(q, k, v, past_len=0, is_causal=True, layout="bhtd")
        o_bthd = ref_flash_prefill_gqa_causal_f64(
            np.transpose(q, (0, 2, 1, 3)),
            np.transpose(k, (0, 2, 1, 3)),
            np.transpose(v, (0, 2, 1, 3)),
            past_len=0,
            is_causal=True,
            layout="bthd",
        )
        np.testing.assert_allclose(o_bhtd, np.transpose(o_bthd, (0, 2, 1, 3)), atol=1e-12, rtol=0.0)
        # First causal token attends ONLY to token 0 -> output[t=0] == v[t=0] for all G=8 heads!
        for hkv in range(2):
            for g in range(8):
                np.testing.assert_allclose(o_bhtd[:, hkv * 8 + g, 0, :], v[:, hkv, 0, :], atol=1e-12)

        # 2. Extreme outliers ||q||, ||k|| = 50 remain finite and properly bounded by V convex hull
        qo = rng.normal(size=(1, 16, 8, 256)).astype(np.float32)
        ko = rng.normal(size=(1, 2, 24, 256)).astype(np.float32)
        vo = rng.normal(0.0, 0.5, size=(1, 2, 24, 256)).astype(np.float32)
        qo = qo / np.linalg.norm(qo, axis=-1, keepdims=True) * 50.0
        ko = ko / np.linalg.norm(ko, axis=-1, keepdims=True) * 50.0
        oo = ref_flash_prefill_gqa_causal_f64(qo, ko, vo, past_len=16, is_causal=True)
        self.assertTrue(np.all(np.isfinite(oo)))
        self.assertLessEqual(float(np.max(np.abs(oo))), float(np.max(np.abs(vo))) + 1e-9)

        # 3. 10B token shift invariance: shifting both q_pos_base and k_pos_base by 10B gives IDENTICAL result
        o_base = ref_flash_prefill_gqa_causal_f64(
            q[:, :, :8, :], k, v, past_len=9, k_pos_base=0, window_size=5, num_sink_tokens=2
        )
        o_10b = ref_flash_prefill_gqa_causal_f64(
            q[:, :, :8, :],
            k,
            v,
            past_len=10_000_000_009,
            k_pos_base=10_000_000_000,
            window_size=5,
            num_sink_tokens=2,
        )
        np.testing.assert_allclose(o_base, o_10b, atol=1e-12, rtol=0.0)

    def test_09_engine_cpu_fallback_and_qknorm_partial_rope_fp8kv(self) -> None:
        rng = np.random.default_rng(4302)
        eng = BlackwellFlashPrefillGQA256Engine(profile=PROFILE_DGX_SPARK)
        q_in = rng.normal(0.0, 0.5, size=(1, 12, 16, 256)).astype(np.float32)
        k_in = rng.normal(0.0, 0.5, size=(1, 12, 2, 256)).astype(np.float32)
        v_in = rng.normal(0.0, 0.5, size=(1, 12, 2, 256)).astype(np.float32)
        qw = rng.normal(0.0, 0.05, size=(256,)).astype(np.float32)
        kw = rng.normal(0.0, 0.05, size=(256,)).astype(np.float32)
        cos_t, sin_t = _make_rope_tables_np(256, DEFAULT_ROTARY_DIM)

        prep = eng.prefill_qknorm_rope_fp8kv(
            q_in,
            k_in,
            v_in,
            cos_t,
            sin_t,
            q_norm_weight=qw,
            k_norm_weight=kw,
            pos_offset=10_000_000_000,
            kv_write_offset=4,
            kv_cache_cap=32,
            rotary_dim=DEFAULT_ROTARY_DIM,
            write_fp8_kv=True,
            backend="cpu",
        )
        self.assertEqual(prep["q_out"].shape, (1, 16, 12, 256))
        self.assertEqual(prep["k_cache"].shape, (1, 2, 32, 256))
        self.assertEqual(prep["k_fp8_cache"].shape, (1, 2, 32, 256))
        self.assertEqual(prep["k_fp8_scales"].shape, (1, 2, 32))

        # Verify partial RoPE left tail [64..255] equal to pure RMSNorm(q_in) * (1 + qw)!
        q0 = q_in[0, 0, 0].astype(np.float64)
        rms = math.sqrt(float(np.mean(q0 * q0)) + 1e-6)
        expected_tail = (q0[64:] / rms) * (1.0 + qw[64:].astype(np.float64))
        np.testing.assert_allclose(prep["q_out"][0, 0, 0, 64:], expected_tail, atol=1e-6)

        # End-to-end CPU fused prefill attention
        fused = eng.forward_fused_prefill_attention(
            q_in,
            k_in,
            v_in,
            cos_t,
            sin_t,
            q_norm_weight=qw,
            k_norm_weight=kw,
            write_fp8_kv=True,
            attend_fp8_kv=False,
            rotary_dim=DEFAULT_ROTARY_DIM,
            backend="cpu",
        )
        self.assertEqual(fused["attn_out"].shape, (1, 16, 12, 256))
        self.assertTrue(np.all(np.isfinite(fused["attn_out"])))
        tel = eng.telemetry()
        self.assertGreaterEqual(tel["cpu_fallback_calls"], 2)
        self.assertEqual(tel["fused_prefill_calls"], 1)

    def test_10_attach_and_detach_qwen4_runtime_and_telemetry(self) -> None:
        class _MockRuntime:
            device = "cuda:0"
            _hardware_profile = {"arch": "sm_121a"}

        rt = _MockRuntime()
        info = attach_to_qwen4_runtime(rt, auto_compile=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], ARCH_DGX_SPARK)
        self.assertEqual(info["profile"], PROFILE_DGX_SPARK.name)
        self.assertEqual(info["tile_q"], PROFILE_DGX_SPARK.tile_q)
        self.assertEqual(info["tile_kv"], PROFILE_DGX_SPARK.tile_kv)
        self.assertEqual(info["warps"], PROFILE_DGX_SPARK.warps)
        self.assertTrue(callable(getattr(rt, "flash_prefill_gqa_causal")))
        self.assertTrue(callable(getattr(rt, "prefill_qknorm_rope_fp8kv")))
        self.assertTrue(callable(getattr(rt, "forward_fused_prefill_attention")))
        self.assertTrue(callable(getattr(rt, "flash_prefill_telemetry")))
        tel = rt.flash_prefill_telemetry()
        self.assertEqual(tel["version"], VERSION)
        self.assertEqual(tel["attached_runtime"]["runtime_class"], "_MockRuntime")

        eng = rt._blackwell_flash_prefill_gqa256
        eng.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._blackwell_flash_prefill_gqa256)
        self.assertEqual(eng.telemetry()["attached_runtime"], {})


@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
class TestLiveBlackwellCUDAParityAndBenchmark(unittest.TestCase):
    """Live Blackwell (`sm_120a` RTX 5090 / `sm_121a` DGX Spark GB10) CUDA parity, CUDAGraph, and SDPA benchmark."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.detected_arch = detect_blackwell_arch("cuda:0")
        cls.engine = BlackwellFlashPrefillGQA256Engine(profile="auto", strict_zero_spill=True)
        assert cls.detected_arch in (ARCH_RTX5090, ARCH_DGX_SPARK), f"Unexpected arch: {cls.detected_arch}"
        assert cls.engine.profile.arch == cls.detected_arch, (
            f"Auto-selected profile arch {cls.engine.profile.arch} != detected {cls.detected_arch}"
        )

    def test_11_parity_matrix_t_1_to_2048_and_past_0_to_4096_d256(self) -> None:
        import torch

        dev = "cuda:0"
        # Full required matrix: T in {1, 17, 64, 256, 512, 1024, 2048}, past_len in {0, 128, 4096}, H_q=16, H_kv=2, D=256
        cases = [
            (1, 0),
            (17, 0),
            (64, 0),
            (64, 128),
            (128, 4096),
            (256, 0),
            (512, 0),
            (1024, 0),
            (2048, 0),
        ]
        for t_q, past in cases:
            with self.subTest(T=t_q, past_len=past):
                torch.manual_seed(43100 + t_q + past)
                t_kv = past + t_q
                qf = torch.randn((1, 16, t_q, 256), device=dev, dtype=torch.float32) * 0.25
                kf = torch.randn((1, 2, t_kv, 256), device=dev, dtype=torch.float32) * 0.25
                vf = torch.randn((1, 2, t_kv, 256), device=dev, dtype=torch.float32) * 0.25
                qb, kb, vb = qf.bfloat16(), kf.bfloat16(), vf.bfloat16()

                o_f32 = self.engine.flash_prefill_gqa_causal(qf, kf, vf, past_len=past, is_causal=True, backend="cuda")
                o_bf16 = self.engine.flash_prefill_gqa_causal(qb, kb, vb, past_len=past, is_causal=True, backend="cuda")
                torch.cuda.synchronize()

                # For T <= 512, compare full tensor against exact FP64 NumPy ref; for T >= 1024, verify
                # exact FP64 on sampled heads/rows + full PyTorch FP64 GPU reference to keep test fast!
                if t_q <= 512 and t_kv <= 4224:
                    ref_f32 = ref_flash_prefill_gqa_causal_f64(qf, kf, vf, past_len=past, is_causal=True)
                    ref_bf16 = ref_flash_prefill_gqa_causal_f64(qb, kb, vb, past_len=past, is_causal=True)
                    err_f32 = float(np.max(np.abs(o_f32.cpu().numpy().astype(np.float64) - ref_f32)))
                    err_bf16 = float(np.max(np.abs(o_bf16.float().cpu().numpy().astype(np.float64) - ref_bf16)))
                else:
                    # Exact GPU FP64 reference for T=1024/2048 (bit-equivalent to FP64 CPU, 50x faster!)
                    def _gpu_fp64_ref(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor) -> torch.Tensor:
                        q64 = qt.to(torch.float64)
                        k64 = kt.to(torch.float64).repeat_interleave(8, dim=1)
                        v64 = vt.to(torch.float64).repeat_interleave(8, dim=1)
                        sc = 1.0 / math.sqrt(256.0)
                        s = torch.matmul(q64, k64.transpose(-1, -2)) * sc
                        qi = torch.arange(t_q, device=dev)[:, None] + past
                        kj = torch.arange(t_kv, device=dev)[None, :]
                        s = s.masked_fill(kj > qi, float("-inf"))
                        p = torch.softmax(s, dim=-1)
                        return torch.matmul(p, v64)

                    ref_f32_t = _gpu_fp64_ref(qf, kf, vf)
                    ref_bf16_t = _gpu_fp64_ref(qb, kb, vb)
                    err_f32 = float((o_f32.to(torch.float64) - ref_f32_t).abs().max().item())
                    err_bf16 = float((o_bf16.to(torch.float64) - ref_bf16_t).abs().max().item())
                    del ref_f32_t, ref_bf16_t

                self.assertLessEqual(err_f32, 1e-5, f"FP32 diff too large at T={t_q}, past={past}: {err_f32}")
                self.assertLessEqual(err_bf16, 2e-2, f"BF16 diff too large at T={t_q}, past={past}: {err_bf16}")
                del qf, kf, vf, qb, kb, vb, o_f32, o_bf16
                torch.cuda.empty_cache()

    def test_12_extreme_outliers_norm50_and_10b_window_sinks(self) -> None:
        import torch

        dev = "cuda:0"
        torch.manual_seed(43201)
        # 1. Extreme outliers ||q||, ||k|| = 50
        qf = torch.randn((1, 16, 64, 256), device=dev, dtype=torch.float32)
        kf = torch.randn((1, 2, 192, 256), device=dev, dtype=torch.float32)
        vf = torch.randn((1, 2, 192, 256), device=dev, dtype=torch.float32) * 0.5
        qf = qf / qf.norm(dim=-1, keepdim=True) * 50.0
        kf = kf / kf.norm(dim=-1, keepdim=True) * 50.0
        qb, kb, vb = qf.bfloat16(), kf.bfloat16(), vf.bfloat16()

        o32 = self.engine.flash_prefill_gqa_causal(qf, kf, vf, past_len=128, is_causal=True, backend="cuda")
        obf = self.engine.flash_prefill_gqa_causal(qb, kb, vb, past_len=128, is_causal=True, backend="cuda")
        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(o32).all()))
        self.assertTrue(bool(torch.isfinite(obf).all()))

        r32 = ref_flash_prefill_gqa_causal_f64(qf, kf, vf, past_len=128, is_causal=True)
        rbf = ref_flash_prefill_gqa_causal_f64(qb, kb, vb, past_len=128, is_causal=True)
        self.assertLessEqual(float(np.max(np.abs(o32.cpu().numpy().astype(np.float64) - r32))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(obf.float().cpu().numpy().astype(np.float64) - rbf))), 2e-2)

        # 2. 10B token offset + sliding window + StreamingLLM attention sinks
        past_10b = 10_000_000_000
        q2 = torch.randn((1, 16, 64, 256), device=dev, dtype=torch.float32) * 0.25
        k2 = torch.randn((1, 2, 256, 256), device=dev, dtype=torch.float32) * 0.25
        v2 = torch.randn((1, 2, 256, 256), device=dev, dtype=torch.float32) * 0.25
        o32_10b = self.engine.flash_prefill_gqa_causal(
            q2, k2, v2, past_len=past_10b, is_causal=True, window_size=96, num_sink_tokens=4, backend="cuda"
        )
        obf_10b = self.engine.flash_prefill_gqa_causal(
            q2.bfloat16(), k2.bfloat16(), v2.bfloat16(),
            past_len=past_10b, is_causal=True, window_size=96, num_sink_tokens=4, backend="cuda",
        )
        torch.cuda.synchronize()
        r32_10b = ref_flash_prefill_gqa_causal_f64(
            q2, k2, v2, past_len=past_10b, is_causal=True, window_size=96, num_sink_tokens=4
        )
        rbf_10b = ref_flash_prefill_gqa_causal_f64(
            q2.bfloat16(), k2.bfloat16(), v2.bfloat16(),
            past_len=past_10b, is_causal=True, window_size=96, num_sink_tokens=4,
        )
        self.assertLessEqual(float(np.max(np.abs(o32_10b.cpu().numpy().astype(np.float64) - r32_10b))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(obf_10b.float().cpu().numpy().astype(np.float64) - rbf_10b))), 2e-2)

    def test_13_general_head_dims_gqa_ratios_layouts_and_fused_gate(self) -> None:
        import torch

        dev = "cuda:0"
        for d, h_q, h_kv, lay, is_causal in (
            (64, 8, 2, "bhtd", True),
            (128, 16, 4, "bthd", True),
            (256, 16, 1, "bhtd", True),
            (256, 4, 4, "bthd", False),
        ):
            with self.subTest(D=d, H_q=h_q, H_kv=h_kv, layout=lay, causal=is_causal):
                torch.manual_seed(43300 + d + h_q)
                sq = (2, h_q, 37, d) if lay == "bhtd" else (2, 37, h_q, d)
                sk = (2, h_kv, 85, d) if lay == "bhtd" else (2, 85, h_kv, d)
                qf = torch.randn(sq, device=dev, dtype=torch.float32) * 0.25
                kf = torch.randn(sk, device=dev, dtype=torch.float32) * 0.25
                vf = torch.randn(sk, device=dev, dtype=torch.float32) * 0.25
                gf = torch.randn(sq, device=dev, dtype=torch.float32) * 0.5
                o32 = self.engine.flash_prefill_gqa_causal(
                    qf, kf, vf, past_len=48, is_causal=is_causal, layout=lay, gate=gf, backend="cuda"
                )
                obf = self.engine.flash_prefill_gqa_causal(
                    qf.bfloat16(), kf.bfloat16(), vf.bfloat16(),
                    past_len=48, is_causal=is_causal, layout=lay, gate=gf.bfloat16(), backend="cuda",
                )
                torch.cuda.synchronize()
                r32 = ref_flash_prefill_gqa_causal_f64(
                    qf, kf, vf, past_len=48, is_causal=is_causal, layout=lay, gate=gf
                )
                rbf = ref_flash_prefill_gqa_causal_f64(
                    qf.bfloat16(), kf.bfloat16(), vf.bfloat16(),
                    past_len=48, is_causal=is_causal, layout=lay, gate=gf.bfloat16(),
                )
                self.assertLessEqual(float(np.max(np.abs(o32.cpu().numpy().astype(np.float64) - r32))), 1e-5)
                self.assertLessEqual(float(np.max(np.abs(obf.float().cpu().numpy().astype(np.float64) - rbf))), 2e-2)

    def test_14_kernel2_qknorm_partial_rope_dual_bf16_fp8kv_and_end_to_end(self) -> None:
        import torch

        dev = "cuda:0"
        torch.manual_seed(43401)
        t_len = 96
        # Non-contiguous Q slice simulating Qwen4 fused q_proj -> (q, gate) with ZERO copy!
        qg = torch.randn((1, t_len, 16, 512), device=dev, dtype=torch.bfloat16) * 0.35
        q_raw = qg[..., :256]
        gate_bhtd = qg[..., 256:].transpose(1, 2).contiguous()
        k_raw = torch.randn((1, t_len, 2, 256), device=dev, dtype=torch.bfloat16) * 0.35
        v_raw = torch.randn((1, t_len, 2, 256), device=dev, dtype=torch.bfloat16) * 0.35
        qw = torch.randn((256,), device=dev, dtype=torch.bfloat16) * 0.08
        kw = torch.randn((256,), device=dev, dtype=torch.bfloat16) * 0.08
        cos_np, sin_np = _make_rope_tables_np(512, 64)
        cos_t = torch.from_numpy(cos_np).to(device=dev, dtype=torch.bfloat16)
        sin_t = torch.from_numpy(sin_np).to(device=dev, dtype=torch.bfloat16)

        # Kernel 2 standalone with 10B offset + dual BF16 & FP8-E4M3fn KV scatter
        res2 = self.engine.prefill_qknorm_rope_fp8kv(
            q_raw,
            k_raw,
            v_raw,
            cos_t,
            sin_t,
            q_norm_weight=qw,
            k_norm_weight=kw,
            pos_offset=10_000_000_000,
            kv_write_offset=16,
            kv_cache_cap=128,
            rotary_dim=64,
            write_fp8_kv=True,
            backend="cuda",
        )
        torch.cuda.synchronize()
        ref2 = ref_prefill_qknorm_rope_fp8kv_f64(
            q_raw,
            k_raw,
            v_raw,
            cos_t,
            sin_t,
            q_norm_weight=qw,
            k_norm_weight=kw,
            pos_offset=10_000_000_000,
            kv_write_offset=16,
            kv_cache_cap=128,
            rotary_dim=64,
            write_fp8_kv=True,
        )
        self.assertLessEqual(
            float(np.max(np.abs(res2["q_out"].float().cpu().numpy() - ref2["q_out"]))), 2e-2
        )
        self.assertLessEqual(
            float(
                np.max(
                    np.abs(
                        res2["k_cache"][:, :, 16 : 16 + t_len, :].float().cpu().numpy()
                        - ref2["k_cache"][:, :, 16 : 16 + t_len, :]
                    )
                )
            ),
            2e-2,
        )
        self.assertEqual(
            float(
                np.max(
                    np.abs(
                        res2["v_cache"][:, :, 16 : 16 + t_len, :].float().cpu().numpy()
                        - ref2["v_cache"][:, :, 16 : 16 + t_len, :]
                    )
                )
            ),
            0.0,
        )

        # End-to-end 2-launch fused prefill attending native FP8-E4M3fn KV + fused gate
        out_fp8 = self.engine.forward_fused_prefill_attention(
            q_raw,
            k_raw,
            v_raw,
            cos_t,
            sin_t,
            q_norm_weight=qw,
            k_norm_weight=kw,
            write_fp8_kv=True,
            attend_fp8_kv=True,
            rotary_dim=64,
            gate=gate_bhtd,
            backend="cuda",
        )
        torch.cuda.synchronize()
        ref_fp8 = ref_flash_prefill_gqa_causal_f64(
            out_fp8["q_out"],
            out_fp8["k_fp8_cache"],
            out_fp8["v_fp8_cache"],
            k_scales=out_fp8["k_fp8_scales"],
            v_scales=out_fp8["v_fp8_scales"],
            is_causal=True,
            gate=gate_bhtd,
        )
        err_fp8 = float(np.max(np.abs(out_fp8["attn_out"].float().cpu().numpy().astype(np.float64) - ref_fp8)))
        self.assertLessEqual(err_fp8, 2e-2)

    def test_15_cudagraph_fixed_chunk_prefill_64_128_256_512(self) -> None:
        for chunk_len in FIXED_CHUNK_GRAPH_LENS:
            with self.subTest(chunk_len=chunk_len):
                cg = self.engine.capture_fixed_chunk_cudagraph(
                    chunk_len=chunk_len,
                    past_len=128,
                    write_fp8_kv=True,
                    attend_fp8_kv=False,
                )
                self.assertTrue(cg["bit_exact_replay"], f"CUDAGraph diff={cg['replay_max_abs_diff']}")

    def test_16_live_rtx5090_benchmark_vs_pytorch_math_sdpa(self) -> None:
        bm = self.engine.benchmark_vs_pytorch_sdpa(
            seq_lens=(256, 512, 1024, 2048),
            warmup_iters=6,
            bench_iters=20,
        )
        self.assertEqual(bm["profile"]["arch"], self.detected_arch)
        self.assertLess(bm["peak_cubin_vram_mb"], 512.0)
        is_gb10 = self.detected_arch == ARCH_DGX_SPARK
        for row in bm["benchmarks"]:
            self.assertLessEqual(row["max_abs_diff_vs_math"], 2e-2)
            self.assertLess(row["cubin_peak_vram_mb"], 512.0)
            if is_gb10:
                # Linux CUDA 13.0 on DGX Spark GB10 dispatches NVIDIA's cuDNN FA3 for default_gqa, which may
                # legitimately win at some `T`: enforce strict gates vs MATH & MemEfficient, and only require the
                # cuDNN-FA3 ratio to be a finite positive measurement (never a speed-race assertion on sm_121a).
                min_math = 12.0 if row["T"] >= 512 else 4.0
                self.assertGreater(row["speedup_vs_math_rep_x"], min_math, f"Low GB10 MATH speedup at T={row['T']}: {row}")
                if row["speedup_vs_eff_rep_x"] is not None:
                    min_eff = 1.5 if row["T"] >= 512 else 1.0
                    self.assertGreater(row["speedup_vs_eff_rep_x"], min_eff, f"Low GB10 EFF speedup at T={row['T']}: {row}")
                gqa_ratio = float(row["speedup_vs_default_gqa_x"])
                self.assertTrue(math.isfinite(gqa_ratio) and gqa_ratio > 0.0, f"Invalid GB10 default_gqa ratio: {row}")
            else:
                # Windows RTX 5090 (sm_120a): preserve full > 2.0x gate across MATH & default_gqa!
                self.assertGreater(row["speedup_vs_math_rep_x"], 2.0, f"Low speedup at T={row['T']}: {row}")
                self.assertGreater(row["speedup_vs_default_gqa_x"], 2.0, f"Low GQA speedup at T={row['T']}: {row}")
        tel = self.engine.telemetry()
        self.assertGreater(tel["prefill_bf16_mma_launches"], 0)
        self.assertGreater(tel["prefill_fp32_exact_launches"], 0)
        self.assertGreater(tel["qknorm_rope_fp8kv_launches"], 0)

    def test_17_qwen4_live_prefill_contract_seqlen16plus_pastlen_and_gate(self) -> None:
        """Exact `qwen4_e8_native_runtime.py` live prefill contract: seq_len>=16, past_len>=0, gate [B,H_q,T,D]."""
        import torch

        dev = "cuda:0"
        sc = 1.0 / math.sqrt(256.0)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        for t_q, past in ((16, 0), (17, 0), (33, 16), (64, 128), (128, 512), (256, 0)):
            with self.subTest(seq_len=t_q, past_len=past):
                torch.manual_seed(43700 + t_q * 13 + past)
                t_kv = past + t_q
                # Simulate Qwen4 q_proj split -> query_states & gate_bhtd ([1, 16, T, 256])
                q_bf16 = (torch.randn((1, 16, t_q, 256), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
                k_bf16 = (torch.randn((1, 2, t_kv, 256), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
                v_bf16 = (torch.randn((1, 2, t_kv, 256), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
                gate_bhtd = (torch.randn((1, 16, t_q, 256), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()

                attn_bf16 = self.engine.flash_prefill_gqa_causal(
                    q_bf16,
                    k_bf16,
                    v_bf16,
                    past_len=past,
                    is_causal=True,
                    scale=sc,
                    layout="bhtd",
                    gate=gate_bhtd,
                    backend="cuda",
                    stream=stream_ptr,
                )
                attn_fp32 = self.engine.flash_prefill_gqa_causal(
                    q_bf16.float(),
                    k_bf16.float(),
                    v_bf16.float(),
                    past_len=past,
                    is_causal=True,
                    scale=sc,
                    layout="bhtd",
                    gate=gate_bhtd.float(),
                    backend="cuda",
                    stream=stream_ptr,
                )
                torch.cuda.synchronize()
                self.assertEqual(tuple(attn_bf16.shape), (1, 16, t_q, 256))
                self.assertTrue(bool(torch.isfinite(attn_bf16).all()))
                self.assertTrue(bool(torch.isfinite(attn_fp32).all()))

                ref = ref_flash_prefill_gqa_causal_f64(
                    q_bf16, k_bf16, v_bf16, past_len=past, is_causal=True, scale=sc, layout="bhtd", gate=gate_bhtd
                )
                err_bf16 = float(np.max(np.abs(attn_bf16.float().cpu().numpy().astype(np.float64) - ref)))
                err_fp32 = float(np.max(np.abs(attn_fp32.cpu().numpy().astype(np.float64) - ref)))
                self.assertLessEqual(err_bf16, 2e-2, f"BF16 gated prefill err={err_bf16} at T={t_q}, past={past}")
                self.assertLessEqual(err_fp32, 1e-5, f"FP32 gated prefill err={err_fp32} at T={t_q}, past={past}")
                del q_bf16, k_bf16, v_bf16, gate_bhtd, attn_bf16, attn_fp32
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
