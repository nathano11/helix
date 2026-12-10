"""Wave 44B Tests: Single-Launch Multi-Output Fused FP8-E4M3fn Backbone Projection `.cubin`
(`sm_120a` RTX 5090 + `sm_121a` DGX Spark, `0 B` Spill, ZERO IQ Loss).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live Blackwell
CUDA (`sm_120a` / `sm_121a`, strictly `< 512 MiB` VRAM):
  1. Hygiene, LF (`CR=0`), zero unregistered env tokens, strictly lazy heavy imports.
  2. Dual-silicon profiles (`rtx5090_sm120a` vs `dgx_spark_sm121a`) and mocked
     `torch.cuda.get_device_capability` `(12, 1) -> sm_121a` vs `(12, 0) -> sm_120a`
     auto-detection.
  3. Real `ptxas -v` ELF64 `EM_CUDA` `.cubin` compilation for BOTH
     `hlx_fp8_multi_proj_gemv_f32` and `hlx_fp8_fused_rmsnorm_multi_proj_f32` across BOTH
     `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8) and BOTH `warps_per_cta in (4, 8)` with
     strict `0 B` local-memory spill (`lmem_bytes == 0`, `zero_spill == True`).
  4. Independent naive FP64 oracle parity (`<= 1e-12` CPU, `<= 1e-4` live CUDA FP32/BF16)
     across Qwen4 DeltaNet (`[8192+64]`, `K=2048`), Qwen4 Full-Attn (`[4096+4096+512+512]`,
     `K=2048`), `M=1, 4, 8`, `||x||=65` extreme outliers, arbitrary `K % 16 == 0`,
     `M > 8` tiling, and `x_norm_out`.
  5. 32-step `CUDAGraph` replay `0.0` diff, zero host syncs, `attach_to_qwen4_runtime` +
     `telemetry()`, and live 40-layer RTX 5090 benchmark (`< 512 MiB` VRAM).
"""
from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np

from qwen_learning import blackwell_fused_fp8_qkvz_inproj_cubin as _mod
from qwen_learning.blackwell_fused_fp8_qkvz_inproj_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_RMS_EPS,
    ELFCLASS64,
    EM_CUDA,
    FP8_E4M3_MAX,
    FP8_SCALE_FLOOR,
    KERNEL_FUSED_RMSNORM_MULTI_PROJ,
    KERNEL_MULTI_PROJ,
    MULTI_PROJ_CUBIN_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_DELTANET_BA_DIM,
    QWEN4_DELTANET_QKVZ_DIM,
    QWEN4_DELTANET_TOTAL_DIM,
    QWEN4_FULLATTN_G_DIM,
    QWEN4_FULLATTN_K_DIM,
    QWEN4_FULLATTN_Q_DIM,
    QWEN4_FULLATTN_TOTAL_DIM,
    QWEN4_FULLATTN_V_DIM,
    QWEN4_HIDDEN_SIZE,
    SUPPORTED_WARPS_PER_CTA,
    VERSION,
    BlackwellFusedFP8MultiProjEngine,
    PackedFP8MultiProjBank,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    benchmark_40l_fp8_multi_proj,
    dequantize_fp8_e4m3fn_np,
    detect_blackwell_arch,
    discover_ptxas,
    emit_fp8_fused_rmsnorm_multi_proj_ptx,
    emit_fp8_multi_proj_gemv_ptx,
    emit_multi_proj_kernel_ptx,
    estimate_40l_multi_proj_roofline,
    is_cuda_visible_env_enabled,
    quantize_fp8_e4m3fn_per_row_np,
    ref_fp8_fused_rmsnorm_multi_proj_f64,
    ref_fp8_multi_proj_f64,
    select_multi_proj_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fused_fp8_qkvz_inproj_cubin.py"
TEST_PATH = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")
MAX_VRAM_LIMIT_MB = 512.0


def _has_live_blackwell_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return int(major) >= 12
    except Exception:
        return False


# =============================================================================
# Independent Naive FP64 Ground-Truth Oracle (Zero Shared Code With Module!)
# =============================================================================
def _oracle_e4m3fn_lut_f64() -> np.ndarray:
    lut = np.empty((256,), dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_ORACLE_LUT = _oracle_e4m3fn_lut_f64()


def _oracle_multi_proj_f64(
    x: np.ndarray,
    w_u8: np.ndarray,
    w_sc: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    split_sizes: tuple[int, ...] | None = None,
) -> np.ndarray | tuple[np.ndarray, ...]:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = _ORACLE_LUT[np.asarray(w_u8, dtype=np.uint8)] * np.asarray(w_sc, dtype=np.float64)[:, None]
    y = x64 @ w64.T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64)[None, :]
    if split_sizes is None:
        return y
    outs = []
    off = 0
    for s in split_sizes:
        outs.append(np.ascontiguousarray(y[:, off : off + s]))
        off += s
    return tuple(outs)


def _oracle_fused_rmsnorm_multi_proj_f64(
    x_raw: np.ndarray,
    gamma: np.ndarray,
    w_u8: np.ndarray,
    w_sc: np.ndarray,
    *,
    eps: float = 1e-6,
    add_one: bool = True,
    bias: np.ndarray | None = None,
    split_sizes: tuple[int, ...] | None = None,
) -> tuple[Any, np.ndarray]:
    x64 = np.asarray(x_raw, dtype=np.float64)
    g64 = np.asarray(gamma, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    eff_g = (1.0 + g64) if add_one else g64
    x_norm = (x64 * inv_rms) * eff_g[None, :]
    proj = _oracle_multi_proj_f64(x_norm, w_u8, w_sc, bias=bias, split_sizes=split_sizes)
    return proj, x_norm


def _make_outlier_x(rng: np.random.Generator, m: int, k: int, target_norm: float = 65.0) -> np.ndarray:
    """Create realistic Qwen4 activation vectors with `||x||_2 == target_norm` and 50x outlier channels."""
    x = rng.standard_normal((m, k)).astype(np.float64)
    # Inject extreme channel outliers (matching live Qwen4 outlier distribution)
    outlier_cols = rng.choice(k, size=max(2, k // 128), replace=False)
    x[:, outlier_cols] *= 25.0
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x / np.maximum(norms, 1e-12) * float(target_norm)
    return x.astype(np.float32)


def _build_mock_qwen4_runtime(*, device: str = "cpu") -> Any:
    """Construct a realistic mock Qwen4 runtime with DeltaNet (2-proj & 4-proj) + FullAttn layers."""
    import torch
    import torch.nn as nn

    torch.manual_seed(4401)
    k = 128

    class _MockFP8Linear(nn.Module):
        """Mimics `BlackwellFP8Linear` storing `(weight_fp8, weight_scale, bias)`."""

        def __init__(self, in_f: int, out_f: int, *, with_bias: bool = True) -> None:
            super().__init__()
            w = torch.randn((out_f, in_f), dtype=torch.float32, device=device) * 0.03
            sc = (w.abs().amax(dim=1) / float(FP8_E4M3_MAX)).clamp_min(float(FP8_SCALE_FLOOR)).contiguous()
            wf = (w / sc.unsqueeze(1)).clamp(-float(FP8_E4M3_MAX), float(FP8_E4M3_MAX)).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("weight_fp8", wf)
            self.register_buffer("weight_scale", sc)
            if with_bias:
                self.register_buffer("bias", torch.randn((out_f,), dtype=torch.float32, device=device) * 0.05)
            else:
                self.register_buffer("bias", None)

        def forward(self, x: Any) -> Any:
            w_dq = self.weight_fp8.to(torch.float32) * self.weight_scale.unsqueeze(1)
            y = x.to(torch.float32) @ w_dq.T
            if self.bias is not None:
                y = y + self.bias
            return y.to(x.dtype)

    class _MockRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn((dim,), dtype=torch.float32, device=device) * 0.05)
            self.variance_epsilon = eps

        def forward(self, x: Any) -> Any:
            xf = x.to(torch.float32)
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return ((xf * inv) * (1.0 + self.weight.to(torch.float32))).to(x.dtype)

    class _DeltaNet2Proj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkvz = _MockFP8Linear(k, 256, with_bias=True)
            self.in_proj_ba = _MockFP8Linear(k, 16, with_bias=False)

    class _DeltaNet4Proj(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(k, 128, bias=True, device=device)
            self.in_proj_z = nn.Linear(k, 128, bias=False, device=device)
            self.in_proj_b = nn.Linear(k, 16, bias=True, device=device)
            self.in_proj_a = nn.Linear(k, 16, bias=False, device=device)

    class _FullAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _MockFP8Linear(k, 256, with_bias=True)
            self.k_proj = _MockFP8Linear(k, 32, with_bias=True)
            self.v_proj = _MockFP8Linear(k, 32, with_bias=False)

    layer0 = types.SimpleNamespace(input_layernorm=_MockRMSNorm(k), linear_attn=_DeltaNet2Proj())
    layer1 = types.SimpleNamespace(input_layernorm=_MockRMSNorm(k), linear_attn=_DeltaNet4Proj())
    layer2 = types.SimpleNamespace(input_layernorm=_MockRMSNorm(k), self_attn=_FullAttn())
    inner = types.SimpleNamespace(layers=[layer0, layer1, layer2])
    outer = types.SimpleNamespace(model=inner)
    runtime = types.SimpleNamespace(model=outer)
    return runtime, k


class TestModuleHygieneAndSiliconProfiles(unittest.TestCase):
    """Hygiene, lazy imports, dual-silicon profiles, and auto-detection (CPU-only safe)."""

    def test_01_lf_line_endings_ast_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            ast.parse(raw.decode("utf-8"))

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = ENV_TOKEN_RE.findall(mod_text)
        self.assertEqual(tokens, [], f"Unregistered env tokens found: {tokens}")
        test_tokens = ENV_TOKEN_RE.findall(TEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(test_tokens, [], f"Unregistered env tokens in test: {test_tokens}")

    def test_02_strictly_lazy_heavy_imports_in_fresh_subprocess(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        heavy = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], heavy)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], heavy)

        code = (
            "import sys; "
            "import qwen_learning.blackwell_fused_fp8_qkvz_inproj_cubin as m; "
            "bad = [x for x in ('torch', 'triton', 'transformers') if x in sys.modules]; "
            "assert not bad, f'eagerly imported: {bad}'; "
            "assert m._TORCH is None and m._NUMPY is None; "
            "assert m.VERSION.startswith('wave44b-'); "
            "assert m.detect_blackwell_arch() is None"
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

    def test_03_dual_silicon_profiles_and_capability_autodetect(self) -> None:
        p5090 = select_multi_proj_profile("sm_120a")
        pspark = select_multi_proj_profile("sm_121a")
        self.assertEqual(p5090, PROFILE_RTX5090)
        self.assertEqual(pspark, PROFILE_DGX_SPARK)
        self.assertEqual(p5090.name, "rtx5090_sm120a")
        self.assertEqual(pspark.name, "dgx_spark_sm121a")
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.sm_count, 170)
        self.assertEqual(p5090.memory_type, "GDDR7")
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.sm_count, 48)
        self.assertEqual(pspark.memory_type, "LPDDR5X")
        self.assertNotEqual(p5090.warps_per_cta, pspark.warps_per_cta)
        self.assertEqual(p5090.select_warps_for_m(1), 4)
        self.assertEqual(p5090.select_warps_for_m(8), 8)
        self.assertEqual(pspark.select_warps_for_m(1), 8)
        self.assertLessEqual(p5090.max_test_vram_mb, MAX_VRAM_LIMIT_MB)
        self.assertLessEqual(pspark.max_test_vram_mb, MAX_VRAM_LIMIT_MB)
        self.assertEqual(arch_for_compute_capability((12, 1)), ARCH_DGX_SPARK)
        self.assertEqual(arch_for_compute_capability((12, 0)), ARCH_RTX5090)
        self.assertEqual(select_multi_proj_profile("gb10"), PROFILE_DGX_SPARK)
        self.assertEqual(select_multi_proj_profile("rtx5090"), PROFILE_RTX5090)
        with self.assertRaises(ValueError):
            select_multi_proj_profile("unknown_gpu_999")

        # Mocked torch.cuda.get_device_capability: (12, 1) -> sm_121a, (12, 0) -> sm_120a
        class _FakeCuda:
            def __init__(self, cap: tuple[int, int]) -> None:
                self._cap = cap

            def is_available(self) -> bool:
                return True

            def get_device_capability(self, dev: Any = 0) -> tuple[int, int]:
                return self._cap

        class _FakeTorch:
            def __init__(self, cap: tuple[int, int]) -> None:
                self.cuda = _FakeCuda(cap)

        with mock.patch.object(_mod, "is_cuda_visible_env_enabled", return_value=True):
            with mock.patch.object(_mod, "_get_torch", return_value=_FakeTorch((12, 1))):
                self.assertEqual(detect_blackwell_arch("cuda:0"), ARCH_DGX_SPARK)
                self.assertEqual(select_multi_proj_profile(None), PROFILE_DGX_SPARK)
                self.assertEqual(select_multi_proj_profile("auto"), PROFILE_DGX_SPARK)
                eng_spark = BlackwellFusedFP8MultiProjEngine()
                self.assertEqual(eng_spark.profile, PROFILE_DGX_SPARK)
                self.assertEqual(eng_spark._resolve_runtime_arch("cuda:0"), ARCH_DGX_SPARK)
                # Even if constructed with 5090 profile, runtime arch on (12, 1) resolves to sm_121a!
                eng_override = BlackwellFusedFP8MultiProjEngine(profile=PROFILE_RTX5090)
                self.assertEqual(eng_override._resolve_runtime_arch("cuda:0"), ARCH_DGX_SPARK)

            with mock.patch.object(_mod, "_get_torch", return_value=_FakeTorch((12, 0))):
                self.assertEqual(detect_blackwell_arch("cuda:0"), ARCH_RTX5090)
                self.assertEqual(select_multi_proj_profile(None), PROFILE_RTX5090)
                self.assertEqual(select_multi_proj_profile("auto"), PROFILE_RTX5090)
                eng_5090 = BlackwellFusedFP8MultiProjEngine(arch="auto")
                self.assertEqual(eng_5090.profile, PROFILE_RTX5090)
                self.assertEqual(eng_5090._resolve_runtime_arch("cuda:0"), ARCH_RTX5090)

    def test_04_analytical_40l_roofline_model(self) -> None:
        r5090 = estimate_40l_multi_proj_roofline(m_tokens=1, profile=PROFILE_RTX5090)
        rspark = estimate_40l_multi_proj_roofline(m_tokens=1, profile=PROFILE_DGX_SPARK)
        self.assertEqual(r5090["total_layers"], 40)
        self.assertEqual(r5090["fused_launches_per_tok"], 40)
        self.assertEqual(r5090["separate_launches_per_tok"], 190)  # 30*4 + 10*3 + 40 RMSNorm
        self.assertGreaterEqual(r5090["launch_reduction_x"], 4.5)
        self.assertGreater(r5090["x_activation_traffic_saved_kb"], 500.0)
        self.assertLess(r5090["theoretical_fp8_fused_ms"], r5090["theoretical_bf16_sep_ms"])
        self.assertGreater(rspark["theoretical_fp8_fused_ms"], r5090["theoretical_fp8_fused_ms"])


class TestPTXEmissionAndZeroSpillCompilation(unittest.TestCase):
    """PTX 8.7/8.8 codegen & strict `0 B` spill `ptxas -v` verification on `sm_120a` and `sm_121a`."""

    def test_05_ptx_headers_blackwell_instructions_and_swizzle(self) -> None:
        for arch, ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            for w in SUPPORTED_WARPS_PER_CTA:
                p1 = emit_fp8_multi_proj_gemv_ptx(arch=arch, warps_per_cta=w, use_streaming_load=True)
                self.assertIn(f".version {ver}", p1)
                self.assertIn(f".target {arch}", p1)
                self.assertIn(f".visible .entry {KERNEL_MULTI_PROJ}(", p1)
                self.assertIn("cvt.rn.f16x2.e4m3x2", p1)
                self.assertIn("ld.global.cs.v4.u32", p1)
                self.assertIn("shfl.sync.bfly.b32", p1)
                self.assertIn("st.shared.v4.f32", p1)
                self.assertIn("ld.shared.v4.f32", p1)
                self.assertIn("fma.rn.f32", p1)
                self.assertIn("cvt.rn.bf16.f32", p1)

                p1_nc = emit_fp8_multi_proj_gemv_ptx(arch=arch, warps_per_cta=w, use_streaming_load=False)
                self.assertIn("ld.global.v4.u32", p1_nc)

                p2 = emit_fp8_fused_rmsnorm_multi_proj_ptx(arch=arch, warps_per_cta=w)
                self.assertIn(f".version {ver}", p2)
                self.assertIn(f".target {arch}", p2)
                self.assertIn(f".visible .entry {KERNEL_FUSED_RMSNORM_MULTI_PROJ}(", p2)
                self.assertIn("cvt.rn.f16x2.e4m3x2", p2)
                self.assertIn("sqrt.rn.f32", p2)
                self.assertIn("div.rn.f32", p2)
                self.assertIn("cvt.rn.bf16x2.f32", p2)

                # Unified dispatcher consistency
                self.assertEqual(
                    emit_multi_proj_kernel_ptx(KERNEL_MULTI_PROJ, arch=arch, warps_per_cta=w, use_streaming_load=True),
                    p1,
                )
                self.assertEqual(
                    emit_multi_proj_kernel_ptx(KERNEL_FUSED_RMSNORM_MULTI_PROJ, arch=arch, warps_per_cta=w),
                    p2,
                )

    def test_06_real_ptxas_zero_spill_compilation_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas()
        if ptxas is None:
            self.skipTest("ptxas not found on host")
        eng = BlackwellFusedFP8MultiProjEngine(enforce_zero_spill=True)
        try:
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in MULTI_PROJ_CUBIN_KERNELS:
                    for w in SUPPORTED_WARPS_PER_CTA:
                        art = eng.compile_kernel(kname, arch=arch, warps_per_cta=w)
                        header = validate_cubin_elf(art.cubin_bytes)
                        self.assertEqual(header["elf_class"], ELFCLASS64)
                        self.assertEqual(header["elf_machine"], EM_CUDA)
                        self.assertEqual(art.stats.lmem_bytes, 0, f"Spill in {kname}@{arch} w={w}")
                        self.assertEqual(art.stats.spill_store_bytes, 0)
                        self.assertEqual(art.stats.spill_load_bytes, 0)
                        self.assertTrue(art.stats.zero_spill)
                        self.assertGreater(art.stats.registers, 0)
                        self.assertLessEqual(art.stats.registers, 96)
                        self.assertLessEqual(art.stats.smem_bytes, 24 * 1024)
                        # Cache hit returns identical object
                        art2 = eng.compile_kernel(kname, arch=arch, warps_per_cta=w)
                        self.assertIs(art, art2)

            telem = eng.telemetry()
            self.assertTrue(telem["all_compiled_zero_spill"])
            self.assertEqual(len(telem["compiled_kernels"]), 8)
            for kinfo in telem["compiled_kernels"].values():
                self.assertEqual(kinfo["lmem_bytes"], 0)
                self.assertTrue(kinfo["zero_spill"])
        finally:
            eng.close()


class TestExactFP64ReferenceAndCPUFallback(unittest.TestCase):
    """Exact FP64 reference vs independent oracle, CPU engine fallback, and runtime attach."""

    def test_07_independent_oracle_fp8_codec_and_multi_proj_f64(self) -> None:
        rng = np.random.default_rng(20260441)
        k = 256
        splits = (64, 96, 32, 16)
        n_tot = sum(splits)
        w_f32 = (rng.standard_normal((n_tot, k)) * 0.05).astype(np.float32)
        w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np(w_f32)
        w_dq = dequantize_fp8_e4m3fn_np(w_u8, w_sc)
        self.assertEqual(w_u8.dtype, np.uint8)
        self.assertEqual(w_sc.dtype, np.float32)
        self.assertEqual(w_dq.shape, (n_tot, k))
        self.assertTrue(np.all(np.isfinite(w_dq)))

        bias = (rng.standard_normal((n_tot,)) * 0.1).astype(np.float32)
        gamma = (rng.standard_normal((k,)) * 0.05).astype(np.float32)

        for m in (1, 4, 8):
            x = _make_outlier_x(rng, m, k, target_norm=65.0)
            # Packed single-buffer
            y_ref = ref_fp8_multi_proj_f64(x, w_u8, w_sc, bias=bias)
            y_ora = _oracle_multi_proj_f64(x, w_u8, w_sc, bias=bias)
            self.assertLessEqual(float(np.max(np.abs(y_ref - y_ora))), 1e-11)

            # 4-way split
            outs_ref = ref_fp8_multi_proj_f64(x, w_u8, w_sc, bias=bias, split_sizes=splits)
            outs_ora = _oracle_multi_proj_f64(x, w_u8, w_sc, bias=bias, split_sizes=splits)
            self.assertEqual(len(outs_ref), 4)
            for a, b in zip(outs_ref, outs_ora):
                self.assertEqual(a.shape, b.shape)
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-11)

            # Fused RMSNorm + 4-way split (both add_one=True and add_one=False)
            for add_one in (True, False):
                p_ref, xn_ref = ref_fp8_fused_rmsnorm_multi_proj_f64(
                    x, gamma, w_u8, w_sc, eps=1e-6, add_one=add_one,
                    bias=bias, split_sizes=splits, return_x_norm=True,
                )
                p_ora, xn_ora = _oracle_fused_rmsnorm_multi_proj_f64(
                    x, gamma, w_u8, w_sc, eps=1e-6, add_one=add_one,
                    bias=bias, split_sizes=splits,
                )
                self.assertLessEqual(float(np.max(np.abs(xn_ref - xn_ora))), 1e-12)
                for a, b in zip(p_ref, p_ora):
                    self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-11)

    def test_08_cpu_engine_fallback_packed_bank_and_attach_to_qwen4_runtime(self) -> None:
        import torch

        runtime, k = _build_mock_qwen4_runtime(device="cpu")
        eng = BlackwellFusedFP8MultiProjEngine(profile=PROFILE_RTX5090)
        try:
            info = attach_to_qwen4_runtime(runtime, engine=eng, fuse_rmsnorm=True, auto_compile=False)
            self.assertEqual(info["layers_discovered"], 3)
            self.assertEqual(info["deltanet_layers_packed"], 2)
            self.assertEqual(info["fullattn_layers_packed"], 1)
            self.assertEqual(info["total_projections_fused"], 2 + 4 + 3)
            self.assertTrue(hasattr(runtime, "project_layer_inputs_fp8"))
            self.assertTrue(hasattr(runtime, "fused_fp8_multi_proj_telemetry"))

            x_raw = torch.randn((1, 4, k), dtype=torch.float32) * 2.0
            layers = runtime.model.model.layers

            # Layer 0: DeltaNet 2-proj (_MockFP8Linear -> bit-exact zero re-quantization!)
            qkvz_f, ba_f = runtime.project_layer_inputs_fp8(0, x_raw, use_fused_rmsnorm=True, backend="cpu")
            x_n0 = layers[0].input_layernorm(x_raw)
            qkvz_ref = layers[0].linear_attn.in_proj_qkvz(x_n0)
            ba_ref = layers[0].linear_attn.in_proj_ba(x_n0)
            self.assertLessEqual(float((qkvz_f - qkvz_ref).abs().max().item()), 1e-5)
            self.assertLessEqual(float((ba_f - ba_ref).abs().max().item()), 1e-5)

            # Layer 1: DeltaNet 4-proj (nn.Linear quantized to FP8)
            outs_l1 = runtime.project_layer_inputs_fp8(1, x_raw, use_fused_rmsnorm=True, backend="cpu")
            self.assertEqual(len(outs_l1), 4)
            self.assertEqual([t.shape[-1] for t in outs_l1], [128, 128, 16, 16])

            # Layer 2: Full-Attn 3-proj (_MockFP8Linear -> exact!)
            q_f, k_f, v_f = runtime.project_layer_inputs_fp8(2, x_raw, use_fused_rmsnorm=True, backend="cpu")
            x_n2 = layers[2].input_layernorm(x_raw)
            self.assertLessEqual(float((q_f - layers[2].self_attn.q_proj(x_n2)).abs().max().item()), 1e-5)
            self.assertLessEqual(float((k_f - layers[2].self_attn.k_proj(x_n2)).abs().max().item()), 1e-5)
            self.assertLessEqual(float((v_f - layers[2].self_attn.v_proj(x_n2)).abs().max().item()), 1e-5)

            telem = runtime.fused_fp8_multi_proj_telemetry()
            self.assertEqual(telem["attached_deltanet_layers"], 2)
            self.assertEqual(telem["attached_fullattn_layers"], 1)
            self.assertGreaterEqual(telem["cpu_ref_calls"], 3)
        finally:
            eng.close()

    def test_08b_zero_copy_source_release_and_max_extra_vram_guard(self) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(4408)
        k = 256
        x = torch.randn((4, k), dtype=torch.float32) * 1.5

        class _FP8AliasLinear(nn.Module):
            """Supports either `(weight_fp8, weight_scale)` or `(w_fp8, row_scales)`."""

            def __init__(self, out_f: int, *, use_short_names: bool = False, with_bias: bool = False) -> None:
                super().__init__()
                self._short = use_short_names
                w = torch.randn((out_f, k), dtype=torch.float32) * 0.03
                sc = (w.abs().amax(dim=1) / float(FP8_E4M3_MAX)).clamp_min(float(FP8_SCALE_FLOOR)).contiguous()
                wf = (w / sc.unsqueeze(1)).clamp(-float(FP8_E4M3_MAX), float(FP8_E4M3_MAX)).to(torch.float8_e4m3fn).contiguous()
                self.register_buffer("w_fp8" if use_short_names else "weight_fp8", wf)
                self.register_buffer("row_scales" if use_short_names else "weight_scale", sc)
                if with_bias:
                    self.register_buffer("bias", torch.randn((out_f,), dtype=torch.float32) * 0.04)
                else:
                    self.register_buffer("bias", None)

            def forward(self, inp: Any) -> Any:
                wf = self.w_fp8 if self._short else self.weight_fp8
                sc = self.row_scales if self._short else self.weight_scale
                y = inp.to(torch.float32) @ (wf.to(torch.float32) * sc.unsqueeze(1)).T
                return y + self.bias if self.bias is not None else y

        # 1. Verify BOTH `(weight_fp8, weight_scale)` and `(w_fp8, row_scales)` zero-copy aliasing!
        for short_names in (False, True):
            m0 = _FP8AliasLinear(192, use_short_names=short_names, with_bias=True)
            m1 = _FP8AliasLinear(64, use_short_names=short_names, with_bias=True)
            m2 = _FP8AliasLinear(32, use_short_names=short_names, with_bias=True)

            # Capture bit-exact pre-pack fallback outputs
            ref0 = m0(x).clone()
            ref1 = m1(x).clone()
            ref2 = m2(x).clone()

            # Without release_source_weights, strict 0 MiB budget raises MemoryError BEFORE alloc
            with self.assertRaises(MemoryError):
                PackedFP8MultiProjBank.from_linears(
                    [("q", m0), ("k", m1), ("v", m2)],
                    release_source_weights=False,
                    max_extra_vram_mib=0.0,
                )

            # With release_source_weights=True, net extra bytes == 0 -> passes 0.0 MiB budget!
            bank = PackedFP8MultiProjBank.from_linears(
                [("q", m0), ("k", m1), ("v", m2)],
                layer_idx=7,
                layer_kind="full_attn",
                release_source_weights=True,
                max_extra_vram_mib=0.0,
            )
            self.assertTrue(bank.source_weights_released)
            self.assertEqual(bank.net_extra_bytes, 0)
            self.assertGreater(bank.released_source_bytes, 0)
            self.assertIs(bank.w_fp8, bank.weight_fp8)
            self.assertIs(bank.row_scales, bank.weight_scale)

            # Verify exact zero-copy data_ptr() & storage aliasing for every segment!
            off = 0
            for mod, seg_n, ref_y in ((m0, 192, ref0), (m1, 64, ref1), (m2, 32, ref2)):
                w_buf = mod.w_fp8 if short_names else mod.weight_fp8
                s_buf = mod.row_scales if short_names else mod.weight_scale
                self.assertTrue(w_buf.is_contiguous())
                self.assertTrue(s_buf.is_contiguous())
                self.assertTrue(mod.bias.is_contiguous())
                self.assertEqual(w_buf.data_ptr(), bank.w_fp8[off : off + seg_n].data_ptr())
                self.assertEqual(
                    w_buf.untyped_storage().data_ptr(), bank.w_fp8.untyped_storage().data_ptr()
                )
                self.assertEqual(s_buf.data_ptr(), bank.row_scales[off : off + seg_n].data_ptr())
                self.assertEqual(mod.bias.data_ptr(), bank.bias[off : off + seg_n].data_ptr())
                # Individual fallback linear(x) is 0.0 bit-exact!
                self.assertEqual(float((mod(x) - ref_y).abs().max().item()), 0.0)
                off += seg_n

        # 2. Verify attach_to_qwen4_runtime(..., release_source_weights=True, max_extra_vram_mib=...)
        layer_dn = types.SimpleNamespace(
            linear_attn=types.SimpleNamespace(
                in_proj_qkvz=_FP8AliasLinear(256, with_bias=False),
                in_proj_ba=_FP8AliasLinear(32, with_bias=False),
            )
        )
        layer_fa = types.SimpleNamespace(
            self_attn=types.SimpleNamespace(
                q_proj=_FP8AliasLinear(256, with_bias=False),
                k_proj=_FP8AliasLinear(64, with_bias=False),
                v_proj=_FP8AliasLinear(64, with_bias=False),
            )
        )
        rt = types.SimpleNamespace(layers=[layer_dn, layer_fa])
        eng = BlackwellFusedFP8MultiProjEngine(profile=PROFILE_RTX5090)
        try:
            # Tiny budget without source release skips all layers cleanly without crashing
            info_skip = attach_to_qwen4_runtime(
                rt,
                engine=eng,
                release_source_weights=False,
                max_extra_vram_mib=0.001,
            )
            self.assertEqual(info_skip["total_layers_packed"], 0)
            self.assertEqual(info_skip["skipped_vram_budget_layers"], 2)

            # With release_source_weights=True + 0.0 MiB budget, packs ALL layers with 0.0 MiB net extra!
            ref_qkvz = layer_dn.linear_attn.in_proj_qkvz(x).clone()
            ref_ba = layer_dn.linear_attn.in_proj_ba(x).clone()
            info_zero = attach_to_qwen4_runtime(
                rt,
                engine=eng,
                release_source_weights=True,
                max_extra_vram_mib=0.0,
            )
            self.assertEqual(info_zero["total_layers_packed"], 2)
            self.assertEqual(info_zero["skipped_vram_budget_layers"], 0)
            self.assertEqual(info_zero["net_extra_vram_mb"], 0.0)
            self.assertTrue(info_zero["release_source_weights"])
            self.assertGreater(info_zero["released_source_mb"], 0.0)
            bank0 = rt._wave44b_layer_banks[0]
            self.assertEqual(
                layer_dn.linear_attn.in_proj_qkvz.weight_fp8.data_ptr(),
                bank0.w_fp8[0:256].data_ptr(),
            )
            self.assertEqual(
                layer_dn.linear_attn.in_proj_ba.weight_fp8.data_ptr(),
                bank0.w_fp8[256:288].data_ptr(),
            )
            self.assertEqual(float((layer_dn.linear_attn.in_proj_qkvz(x) - ref_qkvz).abs().max().item()), 0.0)
            self.assertEqual(float((layer_dn.linear_attn.in_proj_ba(x) - ref_ba).abs().max().item()), 0.0)
            telem = rt.fused_fp8_multi_proj_telemetry()
            self.assertTrue(telem["release_source_weights"])
            self.assertEqual(telem["net_extra_vram_bytes"], 0)
        finally:
            eng.close()


@unittest.skipUnless(_has_live_blackwell_cuda(), "Live Blackwell CUDA GPU required")
class TestLiveBlackwellCUDAParityAndBenchmark(unittest.TestCase):
    """Live RTX 5090 (`sm_120a`) / DGX Spark (`sm_121a`) parity, CUDAGraph & 40L benchmark."""

    engine: BlackwellFusedFP8MultiProjEngine

    @classmethod
    def setUpClass(cls) -> None:
        import torch

        torch.cuda.empty_cache()
        cls.engine = BlackwellFusedFP8MultiProjEngine(profile="auto", enforce_zero_spill=True)
        cls.engine.warmup(device="cuda:0")

    @classmethod
    def tearDownClass(cls) -> None:
        import torch

        cls.engine.close()
        gc.collect()
        torch.cuda.empty_cache()

    def test_09_live_cuda_parity_deltanet_and_fullattn_outliers_k1(self) -> None:
        import torch

        rng = np.random.default_rng(4409)
        cases = [
            ("DeltaNet_2seg", (QWEN4_DELTANET_QKVZ_DIM, QWEN4_DELTANET_BA_DIM)),
            ("DeltaNet_4seg", (2048, 2048, 4096, 64)),
            (
                "FullAttn_4seg",
                (QWEN4_FULLATTN_Q_DIM, QWEN4_FULLATTN_G_DIM, QWEN4_FULLATTN_K_DIM, QWEN4_FULLATTN_V_DIM),
            ),
            ("FullAttn_3seg", (8192, 512, 512)),
        ]
        k = QWEN4_HIDDEN_SIZE
        for label, splits in cases:
            n_tot = sum(splits)
            w_f32 = (rng.standard_normal((n_tot, k)) * 0.02).astype(np.float32)
            w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np(w_f32)
            bias_np = (rng.standard_normal((n_tot,)) * 0.05).astype(np.float32)

            w_t = torch.from_numpy(w_u8).cuda().view(torch.float8_e4m3fn)
            sc_t = torch.from_numpy(w_sc).cuda()
            b_f32 = torch.from_numpy(bias_np).cuda()
            b_bf16 = b_f32.to(torch.bfloat16)

            for m in (1, 4, 8):
                x_np = _make_outlier_x(rng, m, k, target_norm=65.0)
                x_f32 = torch.from_numpy(x_np).cuda()
                x_bf16 = x_f32.to(torch.bfloat16)

                # 1. FP32 input -> FP32 outputs (+ FP32 bias) vs exact FP64
                outs_f32 = self.engine.multi_proj(x_f32, w_t, sc_t, bias=b_f32, split_sizes=splits, out_dtype="fp32")
                ref_f32 = ref_fp8_multi_proj_f64(x_f32, w_t, sc_t, bias=b_f32, split_sizes=splits)
                max_err_f32 = max(
                    float(np.max(np.abs(o.cpu().numpy().astype(np.float64) - r)))
                    for o, r in zip(outs_f32, ref_f32)
                )
                self.assertLessEqual(
                    max_err_f32, 1e-4, f"{label} M={m} FP32 err={max_err_f32:.2e}"
                )

                # 2. BF16 input -> FP32 outputs (+ BF16 bias) vs exact FP64
                outs_b32 = self.engine.multi_proj(x_bf16, w_t, sc_t, bias=b_bf16, split_sizes=splits, out_dtype="fp32")
                ref_b32 = ref_fp8_multi_proj_f64(x_bf16, w_t, sc_t, bias=b_bf16, split_sizes=splits)
                max_err_b32 = max(
                    float(np.max(np.abs(o.cpu().numpy().astype(np.float64) - r)))
                    for o, r in zip(outs_b32, ref_b32)
                )
                self.assertLessEqual(
                    max_err_b32, 1e-4, f"{label} M={m} BF16-in->FP32-out err={max_err_b32:.2e}"
                )

                # 3. BF16 input -> BF16 outputs (no bias) vs BF16-rounded exact FP64
                outs_b16 = self.engine.multi_proj(x_bf16, w_t, sc_t, split_sizes=splits, out_dtype="bf16")
                ref_b16 = ref_fp8_multi_proj_f64(
                    x_bf16, w_t, sc_t, split_sizes=splits, round_output_bf16=True
                )
                for o, r in zip(outs_b16, ref_b16):
                    self.assertTrue(o.is_contiguous())
                    self.assertEqual(o.dtype, torch.bfloat16)
                    o64 = o.to(torch.float32).cpu().numpy().astype(np.float64)
                    # Check relative ULP agreement (1 BF16 ULP = 2^-7 ~ 7.8e-3 of magnitude)
                    diff = np.abs(o64 - r)
                    ulp_tol = np.maximum(1e-4, np.abs(r) * (2.0**-7) * 1.01)
                    self.assertTrue(
                        bool(np.all(diff <= ulp_tol)),
                        f"{label} M={m} BF16 max diff={float(np.max(diff)):.2e}",
                    )

            # Verify w=4 and w=8 produce consistent results on M=4
            x4 = torch.from_numpy(_make_outlier_x(rng, 4, k, target_norm=65.0)).cuda()
            o_w4 = self.engine.multi_proj(x4, w_t, sc_t, split_sizes=splits, out_dtype="fp32", warps_per_cta=4)
            o_w8 = self.engine.multi_proj(x4, w_t, sc_t, split_sizes=splits, out_dtype="fp32", warps_per_cta=8)
            w_diff = max(float((a - b).abs().max().item()) for a, b in zip(o_w4, o_w8))
            self.assertLessEqual(w_diff, 1e-5, f"{label} w=4 vs w=8 diff={w_diff:.2e}")

            del w_t, sc_t, b_f32, b_bf16
        torch.cuda.empty_cache()

    def test_10_live_cuda_parity_fused_rmsnorm_multi_proj_k2(self) -> None:
        import torch

        rng = np.random.default_rng(4410)
        k = QWEN4_HIDDEN_SIZE
        for label, splits in (
            ("DeltaNet_RMS", (QWEN4_DELTANET_QKVZ_DIM, QWEN4_DELTANET_BA_DIM)),
            ("FullAttn_RMS", (QWEN4_FULLATTN_Q_DIM, QWEN4_FULLATTN_G_DIM, QWEN4_FULLATTN_K_DIM, QWEN4_FULLATTN_V_DIM)),
        ):
            n_tot = sum(splits)
            w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n_tot, k)) * 0.02).astype(np.float32))
            w_t = torch.from_numpy(w_u8).cuda().view(torch.float8_e4m3fn)
            sc_t = torch.from_numpy(w_sc).cuda()
            b_t = torch.from_numpy((rng.standard_normal((n_tot,)) * 0.03).astype(np.float32)).cuda()
            g_f32 = torch.from_numpy((rng.standard_normal((k,)) * 0.08).astype(np.float32)).cuda()
            g_bf16 = g_f32.to(torch.bfloat16)

            for m in (1, 4, 8):
                x_np = _make_outlier_x(rng, m, k, target_norm=65.0)
                x_f32 = torch.from_numpy(x_np).cuda()
                x_bf16 = x_f32.to(torch.bfloat16)

                for add_one in (True, False):
                    xn_out_f32 = torch.empty_like(x_f32)
                    outs = self.engine.fused_rmsnorm_multi_proj(
                        x_f32, g_f32, w_t, sc_t, eps=DEFAULT_RMS_EPS, add_one=add_one,
                        bias=b_t, split_sizes=splits, x_norm_out=xn_out_f32, out_dtype="fp32",
                    )
                    ref_p, ref_xn = ref_fp8_fused_rmsnorm_multi_proj_f64(
                        x_f32, g_f32, w_t, sc_t, eps=DEFAULT_RMS_EPS, add_one=add_one,
                        bias=b_t, split_sizes=splits, return_x_norm=True,
                    )
                    err_p = max(
                        float(np.max(np.abs(o.cpu().numpy().astype(np.float64) - r)))
                        for o, r in zip(outs, ref_p)
                    )
                    err_xn = float(np.max(np.abs(xn_out_f32.cpu().numpy().astype(np.float64) - ref_xn)))
                    self.assertLessEqual(err_p, 1e-4, f"{label} M={m} add_one={add_one} proj err={err_p:.2e}")
                    self.assertLessEqual(err_xn, 1e-4, f"{label} M={m} add_one={add_one} x_norm err={err_xn:.2e}")

                # BF16 x_raw + BF16 gamma + BF16 x_norm_out -> FP32 projection outputs
                xn_out_bf16 = torch.empty_like(x_bf16)
                outs_b = self.engine.fused_rmsnorm_multi_proj(
                    x_bf16, g_bf16, w_t, sc_t, eps=DEFAULT_RMS_EPS, add_one=True,
                    bias=b_t, split_sizes=splits, x_norm_out=xn_out_bf16, out_dtype="fp32",
                )
                ref_pb, ref_xnb = ref_fp8_fused_rmsnorm_multi_proj_f64(
                    x_bf16, g_bf16, w_t, sc_t, eps=DEFAULT_RMS_EPS, add_one=True,
                    bias=b_t, split_sizes=splits, return_x_norm=True,
                )
                err_pb = max(
                    float(np.max(np.abs(o.cpu().numpy().astype(np.float64) - r)))
                    for o, r in zip(outs_b, ref_pb)
                )
                self.assertLessEqual(err_pb, 1e-4, f"{label} M={m} BF16-in fused RMS err={err_pb:.2e}")
                # Verify BF16 x_norm_out element order via cvt.rn.bf16x2.f32
                xn_b64 = xn_out_bf16.to(torch.float32).cpu().numpy().astype(np.float64)
                ref_xnb_bf16 = _mod._round_f64_to_bf16_f64(ref_xnb)
                xn_diff = np.abs(xn_b64 - ref_xnb_bf16)
                ulp_tol = np.maximum(1e-4, np.abs(ref_xnb_bf16) * (2.0**-7) * 1.01)
                self.assertTrue(bool(np.all(xn_diff <= ulp_tol)))

            del w_t, sc_t, b_t, g_f32, g_bf16
        torch.cuda.empty_cache()

    def test_11_live_cuda_arbitrary_k_mult16_odd_n_and_m_gt_8(self) -> None:
        import torch

        rng = np.random.default_rng(4411)
        # Non-512-aligned K%16==0, non-multiple-of-16 odd N_total, and M=11 (grid.y=2!)
        for k, splits, m in (
            (16, (5, 7, 5), 1),
            (48, (10, 11, 9, 7), 4),
            (256, (131,), 11),
            (768, (33, 41, 19, 38), 11),
            (2560, (513, 127), 3),
        ):
            n_tot = sum(splits)
            w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n_tot, k)) * 0.04).astype(np.float32))
            w_t = torch.from_numpy(w_u8).cuda().view(torch.float8_e4m3fn)
            sc_t = torch.from_numpy(w_sc).cuda()
            g_t = torch.from_numpy((rng.standard_normal((k,)) * 0.05).astype(np.float32)).cuda()
            x_t = torch.from_numpy(_make_outlier_x(rng, m, k, target_norm=20.0)).cuda()

            o1 = self.engine.multi_proj(x_t, w_t, sc_t, split_sizes=splits, out_dtype="fp32")
            r1 = ref_fp8_multi_proj_f64(x_t, w_t, sc_t, split_sizes=splits)
            e1 = max(float(np.max(np.abs(a.cpu().numpy().astype(np.float64) - b))) for a, b in zip(o1, r1))
            self.assertLessEqual(e1, 1e-4, f"K={k} N={n_tot} M={m} K1 err={e1:.2e}")

            o2 = self.engine.fused_rmsnorm_multi_proj(x_t, g_t, w_t, sc_t, split_sizes=splits, out_dtype="fp32")
            r2 = ref_fp8_fused_rmsnorm_multi_proj_f64(x_t, g_t, w_t, sc_t, split_sizes=splits)
            e2 = max(float(np.max(np.abs(a.cpu().numpy().astype(np.float64) - b))) for a, b in zip(o2, r2))
            self.assertLessEqual(e2, 1e-4, f"K={k} N={n_tot} M={m} K2 err={e2:.2e}")

    def test_12_live_cuda_cudagraph_32step_replay_zero_diff_and_zero_host_sync(self) -> None:
        import torch

        rng = np.random.default_rng(4412)
        k = QWEN4_HIDDEN_SIZE
        splits = (QWEN4_FULLATTN_Q_DIM, QWEN4_FULLATTN_G_DIM, QWEN4_FULLATTN_K_DIM, QWEN4_FULLATTN_V_DIM)
        n_tot = sum(splits)
        w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n_tot, k)) * 0.02).astype(np.float32))
        w_t = torch.from_numpy(w_u8).cuda().view(torch.float8_e4m3fn)
        sc_t = torch.from_numpy(w_sc).cuda()
        g_t = torch.from_numpy((rng.standard_normal((k,)) * 0.05).astype(np.float32)).cuda()
        x_static = torch.from_numpy(_make_outlier_x(rng, 4, k, target_norm=65.0)).cuda().to(torch.bfloat16)

        outs_k1 = tuple(torch.empty((4, s), dtype=torch.bfloat16, device="cuda") for s in splits)
        outs_k2 = tuple(torch.empty((4, s), dtype=torch.bfloat16, device="cuda") for s in splits)

        # Assert zero host synchronization during dispatch
        with mock.patch.object(self.engine.executor, "synchronize_stream", side_effect=AssertionError("Host sync forbidden!")):
            self.engine.multi_proj(x_static, w_t, sc_t, split_sizes=splits, outputs=outs_k1, out_dtype="bf16")
            self.engine.fused_rmsnorm_multi_proj(
                x_static, g_t, w_t, sc_t, split_sizes=splits, outputs=outs_k2, out_dtype="bf16"
            )
        torch.cuda.synchronize()
        ref_k1 = tuple(t.clone() for t in outs_k1)
        ref_k2 = tuple(t.clone() for t in outs_k2)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.engine.multi_proj(x_static, w_t, sc_t, split_sizes=splits, outputs=outs_k1, out_dtype="bf16")
            self.engine.fused_rmsnorm_multi_proj(
                x_static, g_t, w_t, sc_t, split_sizes=splits, outputs=outs_k2, out_dtype="bf16"
            )
        torch.cuda.synchronize()

        for _ in range(32):
            graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(outs_k1, ref_k1):
            self.assertEqual(float((a - b).abs().max().item()), 0.0)
        for a, b in zip(outs_k2, ref_k2):
            self.assertEqual(float((a - b).abs().max().item()), 0.0)

        # Dynamic input update inside captured graph!
        x_new = torch.from_numpy(_make_outlier_x(rng, 4, k, target_norm=65.0)).cuda().to(torch.bfloat16)
        x_static.copy_(x_new)
        graph.replay()
        torch.cuda.synchronize()
        exp_k1 = self.engine.multi_proj(x_new, w_t, sc_t, split_sizes=splits, out_dtype="bf16")
        exp_k2 = self.engine.fused_rmsnorm_multi_proj(x_new, g_t, w_t, sc_t, split_sizes=splits, out_dtype="bf16")
        torch.cuda.synchronize()
        for a, b in zip(outs_k1, exp_k1):
            self.assertEqual(float((a - b).abs().max().item()), 0.0)
        for a, b in zip(outs_k2, exp_k2):
            self.assertEqual(float((a - b).abs().max().item()), 0.0)

    def test_13_live_cuda_attach_to_qwen4_runtime_and_packed_bank_parity(self) -> None:
        import torch

        runtime, k = _build_mock_qwen4_runtime(device="cuda")
        info = attach_to_qwen4_runtime(runtime, engine=self.engine, fuse_rmsnorm=True, auto_compile=False)
        self.assertEqual(info["total_layers_packed"], 3)

        x_raw = torch.randn((1, 4, k), dtype=torch.float32, device="cuda") * 2.0
        layers = runtime.model.model.layers

        # Layer 0 (DeltaNet 2-proj FP8)
        qkvz_f, ba_f = runtime.project_layer_inputs_fp8(0, x_raw, use_fused_rmsnorm=True, out_dtype="fp32")
        x_n0 = layers[0].input_layernorm(x_raw)
        self.assertLessEqual(float((qkvz_f - layers[0].linear_attn.in_proj_qkvz(x_n0)).abs().max().item()), 1e-4)
        self.assertLessEqual(float((ba_f - layers[0].linear_attn.in_proj_ba(x_n0)).abs().max().item()), 1e-4)

        # Layer 2 (FullAttn 3-proj FP8)
        q_f, k_f, v_f = runtime.project_layer_inputs_fp8(2, x_raw, use_fused_rmsnorm=True, out_dtype="fp32")
        x_n2 = layers[2].input_layernorm(x_raw)
        self.assertLessEqual(float((q_f - layers[2].self_attn.q_proj(x_n2)).abs().max().item()), 1e-4)
        self.assertLessEqual(float((k_f - layers[2].self_attn.k_proj(x_n2)).abs().max().item()), 1e-4)
        self.assertLessEqual(float((v_f - layers[2].self_attn.v_proj(x_n2)).abs().max().item()), 1e-4)

        telem = runtime.fused_fp8_multi_proj_telemetry()
        self.assertGreater(telem["fused_rmsnorm_calls"], 0)
        self.assertGreater(telem["launches_saved"], 0)
        self.assertTrue(telem["all_compiled_zero_spill"])

    def test_13b_live_cuda_zero_copy_source_release_net_zero_vram(self) -> None:
        import torch
        import torch.nn as nn

        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        k = QWEN4_HIDDEN_SIZE
        gen = torch.Generator(device="cuda")
        gen.manual_seed(4413)

        class _CudaFP8Linear(nn.Module):
            def __init__(self, out_f: int) -> None:
                super().__init__()
                raw_u8 = torch.randint(0, 126, (out_f, k), generator=gen, device="cuda", dtype=torch.uint8)
                sign_u8 = torch.randint(0, 2, (out_f, k), generator=gen, device="cuda", dtype=torch.uint8) << 7
                raw_u8.bitwise_or_(sign_u8)
                del sign_u8
                sc = (torch.rand((out_f,), generator=gen, device="cuda", dtype=torch.float32) * 0.002 + 0.0005).contiguous()
                self.register_buffer("weight_fp8", raw_u8.view(torch.float8_e4m3fn).contiguous())
                self.register_buffer("weight_scale", sc)
                self.register_buffer("bias", None)

            def forward(self, inp: Any) -> Any:
                w_dq = self.weight_fp8.to(torch.float32) * self.weight_scale.unsqueeze(1)
                return (inp.to(torch.float32) @ w_dq.T).to(inp.dtype)

        # Build 4 DeltaNet (8192+64) + 2 FullAttn (8192+512+512) layers = ~100.7 MiB FP8 weights (< 512 MiB!)
        layers_list: list[Any] = []
        for _ in range(4):
            layers_list.append(
                types.SimpleNamespace(
                    linear_attn=types.SimpleNamespace(
                        in_proj_qkvz=_CudaFP8Linear(QWEN4_DELTANET_QKVZ_DIM),
                        in_proj_ba=_CudaFP8Linear(QWEN4_DELTANET_BA_DIM),
                    )
                )
            )
        for _ in range(2):
            layers_list.append(
                types.SimpleNamespace(
                    self_attn=types.SimpleNamespace(
                        q_proj=_CudaFP8Linear(QWEN4_FULLATTN_Q_DIM + QWEN4_FULLATTN_G_DIM),
                        k_proj=_CudaFP8Linear(QWEN4_FULLATTN_K_DIM),
                        v_proj=_CudaFP8Linear(QWEN4_FULLATTN_V_DIM),
                    )
                )
            )
        rt = types.SimpleNamespace(layers=layers_list)
        x_probe = torch.randn((4, k), generator=gen, device="cuda", dtype=torch.float32) * 0.5

        # Capture exact pre-pack fallback outputs on layer 0 (DeltaNet) and layer 4 (FullAttn)
        with torch.no_grad():
            ref_dn_0 = layers_list[0].linear_attn.in_proj_qkvz(x_probe).clone()
            ref_dn_1 = layers_list[0].linear_attn.in_proj_ba(x_probe).clone()
            ref_fa_0 = layers_list[4].self_attn.q_proj(x_probe).clone()
            ref_fa_1 = layers_list[4].self_attn.k_proj(x_probe).clone()
            ref_fa_2 = layers_list[4].self_attn.v_proj(x_probe).clone()

        gc.collect()
        torch.cuda.synchronize()
        alloc_before = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()

        info = attach_to_qwen4_runtime(
            rt,
            engine=self.engine,
            fuse_rmsnorm=False,
            auto_compile=False,
            release_source_weights=True,
            max_extra_vram_mib=0.0,
        )
        torch.cuda.synchronize()
        alloc_after = int(torch.cuda.memory_allocated())
        peak_after = int(torch.cuda.max_memory_allocated())

        net_delta_bytes = alloc_after - alloc_before
        self.assertEqual(info["total_layers_packed"], 6)
        self.assertEqual(info["net_extra_vram_mb"], 0.0)
        self.assertGreater(info["released_source_mb"], 95.0)
        # Net live allocated VRAM delta is EXACTLY 0 bytes (0.0 MiB)!
        self.assertEqual(net_delta_bytes, 0, f"Expected 0 B net VRAM delta, got {net_delta_bytes} B")
        # Peak VRAM stays far below 512 MiB (only ~1 layer transient during packing!)
        self.assertLess((peak_after - alloc_before) / (1024.0 * 1024.0), 64.0)

        # Verify exact zero-copy pointer aliasing on ALL 6 layers
        for l_idx in range(4):
            bank = rt._wave44b_layer_banks[l_idx]
            la = layers_list[l_idx].linear_attn
            self.assertEqual(la.in_proj_qkvz.weight_fp8.data_ptr(), bank.w_fp8[0 : QWEN4_DELTANET_QKVZ_DIM].data_ptr())
            self.assertEqual(
                la.in_proj_ba.weight_fp8.data_ptr(),
                bank.w_fp8[QWEN4_DELTANET_QKVZ_DIM : QWEN4_DELTANET_TOTAL_DIM].data_ptr(),
            )
            self.assertEqual(
                la.in_proj_qkvz.weight_scale.data_ptr(),
                bank.row_scales[0 : QWEN4_DELTANET_QKVZ_DIM].data_ptr(),
            )
            self.assertEqual(
                la.in_proj_ba.weight_scale.data_ptr(),
                bank.row_scales[QWEN4_DELTANET_QKVZ_DIM : QWEN4_DELTANET_TOTAL_DIM].data_ptr(),
            )
        for l_idx in range(4, 6):
            bank = rt._wave44b_layer_banks[l_idx]
            sa = layers_list[l_idx].self_attn
            qg_n = QWEN4_FULLATTN_Q_DIM + QWEN4_FULLATTN_G_DIM
            self.assertEqual(sa.q_proj.weight_fp8.data_ptr(), bank.w_fp8[0:qg_n].data_ptr())
            self.assertEqual(sa.k_proj.weight_fp8.data_ptr(), bank.w_fp8[qg_n : qg_n + QWEN4_FULLATTN_K_DIM].data_ptr())
            self.assertEqual(
                sa.v_proj.weight_fp8.data_ptr(),
                bank.w_fp8[qg_n + QWEN4_FULLATTN_K_DIM : QWEN4_FULLATTN_TOTAL_DIM].data_ptr(),
            )

        # Verify BOTH individual fallback linear(x) (0.0 exact!) AND 1-launch fused cubin (<= 1e-4)!
        with torch.no_grad():
            self.assertEqual(float((layers_list[0].linear_attn.in_proj_qkvz(x_probe) - ref_dn_0).abs().max().item()), 0.0)
            self.assertEqual(float((layers_list[0].linear_attn.in_proj_ba(x_probe) - ref_dn_1).abs().max().item()), 0.0)
            self.assertEqual(float((layers_list[4].self_attn.q_proj(x_probe) - ref_fa_0).abs().max().item()), 0.0)
            self.assertEqual(float((layers_list[4].self_attn.k_proj(x_probe) - ref_fa_1).abs().max().item()), 0.0)
            self.assertEqual(float((layers_list[4].self_attn.v_proj(x_probe) - ref_fa_2).abs().max().item()), 0.0)

            f_dn_0, f_dn_1 = rt.project_layer_inputs_fp8(0, x_probe, use_fused_rmsnorm=False, out_dtype="fp32")
            f_fa_0, f_fa_1, f_fa_2 = rt.project_layer_inputs_fp8(4, x_probe, use_fused_rmsnorm=False, out_dtype="fp32")
            self.assertLessEqual(float((f_dn_0 - ref_dn_0).abs().max().item()), 1e-4)
            self.assertLessEqual(float((f_dn_1 - ref_dn_1).abs().max().item()), 1e-4)
            self.assertLessEqual(float((f_fa_0 - ref_fa_0).abs().max().item()), 1e-4)
            self.assertLessEqual(float((f_fa_1 - ref_fa_1).abs().max().item()), 1e-4)
            self.assertLessEqual(float((f_fa_2 - ref_fa_2).abs().max().item()), 1e-4)

        del rt, layers_list, x_probe, ref_dn_0, ref_dn_1, ref_fa_0, ref_fa_1, ref_fa_2
        gc.collect()
        torch.cuda.empty_cache()

    def test_14_live_cuda_40l_benchmark_under_512mb_vram(self) -> None:
        prof = self.engine.profile
        r1 = benchmark_40l_fp8_multi_proj(
            engine=self.engine,
            m_tokens=1,
            io_dtype="bf16",
            warmup_iters=8,
            bench_iters=32,
            graph_replay_steps=32,
        )
        self.assertLess(r1["peak_vram_mb"], MAX_VRAM_LIMIT_MB)
        self.assertEqual(r1["cudagraph_32step_max_diff_k1"], 0.0)
        self.assertEqual(r1["cudagraph_32step_max_diff_k2"], 0.0)
        self.assertGreaterEqual(r1["speedup_vs_bf16_sep_x"], prof.min_expected_speedup_x)
        self.assertGreaterEqual(r1["speedup_vs_bf16_rms_sep_x"], 2.0)
        self.assertGreaterEqual(r1["speedup_vs_fp8_torch_sep_x"], 2.5)

        r8 = benchmark_40l_fp8_multi_proj(
            engine=self.engine,
            m_tokens=8,
            io_dtype="bf16",
            warmup_iters=6,
            bench_iters=24,
            graph_replay_steps=32,
        )
        self.assertLess(r8["peak_vram_mb"], MAX_VRAM_LIMIT_MB)
        self.assertEqual(r8["cudagraph_32step_max_diff_k1"], 0.0)
        self.assertEqual(r8["cudagraph_32step_max_diff_k2"], 0.0)
        self.assertGreater(r8["speedup_vs_bf16_sep_x"], 1.1)
        self.assertGreaterEqual(r8["speedup_vs_bf16_rms_sep_x"], 2.0)
        self.assertGreaterEqual(r8["speedup_vs_fp8_torch_sep_x"], 2.5)


if __name__ == "__main__":
    unittest.main()
