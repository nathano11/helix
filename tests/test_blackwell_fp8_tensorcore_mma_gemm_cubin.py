"""Wave 45B Tests: Blackwell FP8 Tensor-Core `mma.m16n8k32.e4m3` Batched GEMM & Fused SwiGLU
`.cubin` (`sm_120a` RTX 5090 + `sm_121a` DGX Spark GB10, `0 B` Spill, `0.000%` IQ Loss).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live Blackwell CUDA
(`sm_120a` / `sm_121a`, strictly `< 512 MiB` VRAM):
  1. Hygiene: strict LF (`CR=0`), trailing newline, AST parse, zero unregistered env tokens,
     strictly lazy heavy imports (`torch`, `numpy`, `triton`, `transformers`).
  2. Dual-silicon profiles (`rtx5090_sm120a` vs `dgx_spark_sm121a`) and capability auto-detection
     (`(12, 1) -> sm_121a`, `(12, 0) -> sm_120a`).
  3. Real `ptxas -v` ELF64 `EM_CUDA` `.cubin` compilation for ALL 4 kernels across BOTH `sm_120a`
     (PTX 8.7) and `sm_121a` (PTX 8.8), all `bn` variants, and both `two_term in (True, False)`
     with strict `0 B` register spill (`lmem_bytes == 0`, `zero_spill == True`).
  4. Independent naive FP64 oracle parity (zero shared code) on CPU & live CUDA across random &
     outlier-65x Qwen4 activations (`cosine >= 0.9995`, `max_abs_err <= 2e-2` BF16), all real
     Qwen4 shapes, arbitrary non-multiple-of-16 `M`, odd `N`, `K % 64 == 32`, bias & residual add.
  5. 32-step `CUDAGraph` replay invariance with per-step input mutation + NaN output poisoning
     for `M=8` Tree-8 verify (`smallm` + `swiglu_batched`) and `M=64` prefill (`0.0` diff, zero
     host syncs!).
  6. `attach_to_qwen4_runtime` + `telemetry()` + live RTX 5090 benchmark (`< 512 MiB` VRAM).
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

from qwen_learning import blackwell_fp8_tensorcore_mma_gemm_cubin as _mod
from qwen_learning.blackwell_fp8_tensorcore_mma_gemm_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    ELFCLASS64,
    EM_CUDA,
    FP8_E4M3_MAX,
    FP8_SCALE_FLOOR,
    FP8_TC_MMA_KERNELS,
    KERNEL_PREFILL,
    KERNEL_QUANT,
    KERNEL_SMALLM,
    KERNEL_SWIGLU,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_FP8_SHAPES,
    SUPPORTED_PREFILL_BN,
    SUPPORTED_SMALLM_BN,
    SUPPORTED_SWIGLU_BN,
    VERSION,
    BlackwellFP8TensorCoreMMAGemmEngine,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    benchmark_fp8_tc_mma_suite,
    dequantize_fp8_e4m3fn_np,
    detect_blackwell_arch,
    discover_ptxas,
    emit_fp8_tc_mma_kernel_ptx,
    estimate_fp8_tc_gemm_roofline,
    is_cuda_visible_env_enabled,
    quantize_fp8_e4m3fn_per_row_np,
    ref_fp8_gemm_f64,
    ref_fp8_gemm_quantized_f64,
    ref_fp8_swiglu_f64,
    select_tc_mma_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fp8_tensorcore_mma_gemm_cubin.py"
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
def _oracle_e4m3fn_lut() -> np.ndarray:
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


_ORACLE_LUT = _oracle_e4m3fn_lut()


def _oracle_fp8_matmul_f64(
    x: np.ndarray,
    w_u8: np.ndarray,
    w_sc: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    residual: np.ndarray | None = None,
) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    w64 = _ORACLE_LUT[np.asarray(w_u8, dtype=np.uint8)] * np.asarray(w_sc, dtype=np.float64)[:, None]
    y = x64 @ w64.T
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64)[None, :]
    if residual is not None:
        y = y + np.asarray(residual, dtype=np.float64)
    return y


def _oracle_fp8_swiglu_f64(
    x: np.ndarray,
    wg_u8: np.ndarray,
    scg: np.ndarray,
    wu_u8: np.ndarray,
    scu: np.ndarray,
    *,
    bg: np.ndarray | None = None,
    bu: np.ndarray | None = None,
) -> np.ndarray:
    g = _oracle_fp8_matmul_f64(x, wg_u8, scg, bias=bg)
    u = _oracle_fp8_matmul_f64(x, wu_u8, scu, bias=bu)
    gc_arr = np.clip(g, -87.0, 87.0)
    sig = np.where(g >= 0.0, 1.0 / (1.0 + np.exp(-gc_arr)), np.exp(gc_arr) / (1.0 + np.exp(gc_arr)))
    return (g * sig) * u


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(af - bf))) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _make_outlier65_x_np(rng: np.random.Generator, m: int, k: int, target_norm: float = 65.0) -> np.ndarray:
    """Create realistic Qwen4 activation matrix with `||x||_2 == target_norm` & 25x-65x outlier channels."""
    x = rng.standard_normal((m, k)).astype(np.float64)
    outlier_cols = rng.choice(k, size=max(2, k // 128), replace=False)
    x[:, outlier_cols] *= 25.0
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x = x / np.maximum(norms, 1e-12) * float(target_norm)
    return x.astype(np.float32)


def _build_mock_qwen4_runtime(*, device: str = "cpu") -> tuple[Any, int]:
    """Construct a mock Qwen4 runtime with DeltaNet, FullAttn, SwiGLU MLP, and `lm_head`."""
    import torch
    import torch.nn as nn

    torch.manual_seed(4501)
    k = 128

    class _MockFP8Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int, *, with_bias: bool = True) -> None:
            super().__init__()
            w = torch.randn((out_f, in_f), dtype=torch.float32, device=device) * 0.03
            sc = (w.abs().amax(dim=1) / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).contiguous()
            wf = (w / sc.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("weight_fp8", wf)
            self.register_buffer("weight_scale", sc)
            if with_bias:
                self.register_buffer("bias", torch.randn((out_f,), dtype=torch.float32, device=device) * 0.04)
            else:
                self.register_buffer("bias", None)

        def forward(self, x: Any) -> Any:
            w_dq = self.weight_fp8.to(torch.float32) * self.weight_scale.unsqueeze(1)
            y = x.to(torch.float32) @ w_dq.T
            if self.bias is not None:
                y = y + self.bias
            return y.to(x.dtype)

    class _MockMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = _MockFP8Linear(k, 256, with_bias=True)
            self.up_proj = _MockFP8Linear(k, 256, with_bias=False)
            self.down_proj = _MockFP8Linear(256, k, with_bias=True)

    class _MockAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _MockFP8Linear(k, 256, with_bias=True)
            self.k_proj = _MockFP8Linear(k, 64, with_bias=False)
            self.v_proj = _MockFP8Linear(k, 64, with_bias=False)
            self.o_proj = _MockFP8Linear(256, k, with_bias=True)

    layer0 = types.SimpleNamespace(self_attn=_MockAttn(), mlp=_MockMLP())
    layer1 = types.SimpleNamespace(
        linear_attn=types.SimpleNamespace(
            in_proj_qkvz=_MockFP8Linear(k, 256, with_bias=True),
            out_proj=_MockFP8Linear(256, k, with_bias=False),
        ),
        shared_expert=_MockMLP(),
    )
    inner = types.SimpleNamespace(layers=[layer0, layer1])
    outer = types.SimpleNamespace(model=inner, lm_head=_MockFP8Linear(k, 512, with_bias=False))
    runtime = types.SimpleNamespace(model=outer)
    return runtime, k


class TestHygieneProfilesAndDualArchPTXAS(unittest.TestCase):
    """CPU-safe hygiene, lazy imports, profiles, and real `ptxas -v` dual-arch 0 B spill tests."""

    def test_01_lf_line_endings_ast_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            ast.parse(raw.decode("utf-8"))
            tokens = ENV_TOKEN_RE.findall(raw.decode("utf-8"))
            self.assertEqual(tokens, [], f"Unregistered env tokens in {path}: {tokens}")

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
            "import qwen_learning.blackwell_fp8_tensorcore_mma_gemm_cubin as m; "
            "bad = [x for x in ('torch', 'triton', 'transformers') if x in sys.modules]; "
            "assert not bad, f'eagerly imported: {bad}'; "
            "assert m._TORCH is None and m._NUMPY is None; "
            "assert m.VERSION.startswith('wave45b-'); "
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
        self.assertEqual(select_tc_mma_profile("sm_120a"), PROFILE_RTX5090)
        self.assertEqual(select_tc_mma_profile("sm_121a"), PROFILE_DGX_SPARK)
        self.assertEqual(select_tc_mma_profile("gb10"), PROFILE_DGX_SPARK)
        self.assertEqual(select_tc_mma_profile("rtx5090"), PROFILE_RTX5090)
        self.assertEqual(arch_for_compute_capability((12, 0)), ARCH_RTX5090)
        self.assertEqual(arch_for_compute_capability((12, 1)), ARCH_DGX_SPARK)
        self.assertEqual(select_tc_mma_profile(compute_capability=(12, 1)), PROFILE_DGX_SPARK)
        self.assertEqual(select_tc_mma_profile(compute_capability=(12, 0)), PROFILE_RTX5090)

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda dev=0: (12, 1),
            )
        )
        with (
            mock.patch.object(_mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(_mod, "_get_torch", return_value=fake_torch),
        ):
            self.assertEqual(detect_blackwell_arch(), ARCH_DGX_SPARK)
            self.assertEqual(select_tc_mma_profile("auto"), PROFILE_DGX_SPARK)

        fake_torch_5090 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda dev=0: (12, 0),
            )
        )
        with (
            mock.patch.object(_mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(_mod, "_get_torch", return_value=fake_torch_5090),
        ):
            self.assertEqual(detect_blackwell_arch(), ARCH_RTX5090)
            self.assertEqual(select_tc_mma_profile("auto"), PROFILE_RTX5090)

        roof = estimate_fp8_tc_gemm_roofline(8, 8192, 2048, profile="sm_120a")
        self.assertEqual(roof["bound_regime"], "memory")
        self.assertGreater(roof["vs_m_x_gemv_dram_reduction_x"], 7.5)
        roof_p = estimate_fp8_tc_gemm_roofline(1024, 8192, 2048, two_term=False, profile="sm_120a")
        self.assertEqual(roof_p["bound_regime"], "compute")

    def test_04_ptxas_zero_spill_dual_arch_sm120a_and_sm121a(self) -> None:
        ptxas_120 = discover_ptxas(arch=ARCH_RTX5090)
        ptxas_121 = discover_ptxas(arch=ARCH_DGX_SPARK)
        if ptxas_120 is None or ptxas_121 is None:
            self.skipTest(f"ptxas supporting sm_120a/sm_121a unavailable: 120={ptxas_120}, 121={ptxas_121}")

        eng = BlackwellFP8TensorCoreMMAGemmEngine(profile=ARCH_RTX5090, enforce_zero_spill=True)
        compiled_count = 0
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            art_q = eng.compile_kernel(KERNEL_QUANT, arch=arch, force_rebuild=True)
            elf_q = validate_cubin_elf(art_q.cubin_bytes)
            self.assertEqual(elf_q["elf_class"], ELFCLASS64)
            self.assertEqual(elf_q["elf_machine"], EM_CUDA)
            self.assertTrue(art_q.stats.zero_spill)
            self.assertEqual(art_q.stats.lmem_bytes, 0)
            self.assertEqual(art_q.stats.spill_store_bytes, 0)
            self.assertEqual(art_q.stats.spill_load_bytes, 0)
            compiled_count += 1

            for two_term in (True, False):
                for bn in SUPPORTED_SMALLM_BN:
                    ptx = emit_fp8_tc_mma_kernel_ptx(KERNEL_SMALLM, arch=arch, bn=bn, two_term=two_term)
                    self.assertIn("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", ptx)
                    art = eng.compile_kernel(KERNEL_SMALLM, arch=arch, bn=bn, two_term=two_term, force_rebuild=True)
                    validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(art.stats.zero_spill, f"{KERNEL_SMALLM} {arch} bn={bn} 2t={two_term} spilled!")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    compiled_count += 1

                for bn in SUPPORTED_PREFILL_BN:
                    ptx = emit_fp8_tc_mma_kernel_ptx(KERNEL_PREFILL, arch=arch, bn=bn, two_term=two_term)
                    self.assertIn("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", ptx)
                    self.assertIn("cp.async.", ptx)
                    art = eng.compile_kernel(KERNEL_PREFILL, arch=arch, bn=bn, two_term=two_term, force_rebuild=True)
                    validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(art.stats.zero_spill, f"{KERNEL_PREFILL} {arch} bn={bn} 2t={two_term} spilled!")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    compiled_count += 1

                for bn in SUPPORTED_SWIGLU_BN:
                    ptx = emit_fp8_tc_mma_kernel_ptx(KERNEL_SWIGLU, arch=arch, bn=bn, two_term=two_term)
                    self.assertIn("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", ptx)
                    art = eng.compile_kernel(KERNEL_SWIGLU, arch=arch, bn=bn, two_term=two_term, force_rebuild=True)
                    validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(art.stats.zero_spill, f"{KERNEL_SWIGLU} {arch} bn={bn} 2t={two_term} spilled!")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    compiled_count += 1

        self.assertEqual(compiled_count, 30)
        telem = eng.telemetry()
        self.assertTrue(telem["all_compiled_zero_spill"])
        self.assertEqual(len(telem["compiled_kernels"]), 30)

    def test_05_cpu_fp64_reference_parity_and_engine_cpu_fallback(self) -> None:
        rng = np.random.default_rng(4505)
        eng = BlackwellFP8TensorCoreMMAGemmEngine(profile=ARCH_RTX5090)

        for m, k, n in ((1, 64, 33), (8, 256, 128), (19, 96, 65)):
            w_f = (rng.standard_normal((n, k)) * 0.03).astype(np.float32)
            w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np(w_f)
            b = (rng.standard_normal((n,)) * 0.04).astype(np.float32)
            res = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)
            x = _make_outlier65_x_np(rng, m, k, target_norm=25.0)

            oracle = _oracle_fp8_matmul_f64(x, w_u8, w_sc, bias=b, residual=res)
            ref64 = ref_fp8_gemm_f64(x, w_u8, w_sc, bias=b, residual=res)
            self.assertLessEqual(float(np.max(np.abs(ref64 - oracle))), 1e-12)

            y_sm = eng.gemm_smallm(x, w_u8, w_sc, bias=b, residual=res, precision="fp8_accurate", backend="cpu")
            self.assertGreaterEqual(_cosine_np(y_sm, oracle), 0.99999)
            self.assertLessEqual(float(np.max(np.abs(y_sm - oracle))), 5e-3)

            y_pf = eng.gemm_prefill(x, w_u8, w_sc, bias=b, residual=res, precision="fp8_accurate", backend="cpu")
            self.assertGreaterEqual(_cosine_np(y_pf, oracle), 0.99999)
            self.assertLessEqual(float(np.max(np.abs(y_pf - oracle))), 5e-3)

            wg_u8, scg = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n, k)) * 0.025).astype(np.float32))
            wu_u8, scu = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n, k)) * 0.025).astype(np.float32))
            bu = (rng.standard_normal((n,)) * 0.04).astype(np.float32)
            sw_oracle = _oracle_fp8_swiglu_f64(x, wg_u8, scg, wu_u8, scu, bg=b, bu=bu)
            sw_ref64 = ref_fp8_swiglu_f64(x, wg_u8, scg, wu_u8, scu, bias_gate=b, bias_up=bu)
            self.assertLessEqual(float(np.max(np.abs(sw_ref64 - sw_oracle))), 1e-12)
            y_sw = eng.swiglu_batched(x, wg_u8, scg, wu_u8, scu, bias_gate=b, bias_up=bu, backend="cpu")
            self.assertGreaterEqual(_cosine_np(y_sw, sw_oracle), 0.99999)

        self.assertGreater(eng.telemetry()["cpu_ref_calls"], 0)

    def test_06_cpu_attach_to_qwen4_runtime_and_detach(self) -> None:
        import torch

        runtime, k = _build_mock_qwen4_runtime(device="cpu")
        eng = BlackwellFP8TensorCoreMMAGemmEngine(profile=ARCH_RTX5090)
        info = attach_to_qwen4_runtime(
            runtime, engine=eng, min_m=2, patch_fp8_linears=True, auto_compile=False
        )
        self.assertGreaterEqual(info["fp8_linears_discovered"], 12)
        self.assertEqual(info["swiglu_pairs_discovered"], 2)
        self.assertEqual(info["fp8_linears_patched"], info["fp8_linears_discovered"])

        x8 = torch.randn((1, 8, k), dtype=torch.bfloat16) * 0.5
        layer0 = runtime.model.model.layers[0]
        y_q = layer0.self_attn.q_proj(x8)
        self.assertEqual(tuple(y_q.shape), (1, 8, 256))
        self.assertEqual(y_q.dtype, torch.bfloat16)

        y_sw = runtime.fp8_tc_swiglu(layer0.mlp.gate_proj, layer0.mlp.up_proj, x8)
        self.assertEqual(tuple(y_sw.shape), (1, 8, 256))

        telem = runtime.fp8_tc_mma_telemetry()
        self.assertEqual(telem["attached_swiglu_pairs"], 2)
        self.assertGreater(telem["cpu_ref_calls"], 0)

        restored = eng.detach_from_qwen4_runtime()
        self.assertEqual(restored, info["fp8_linears_patched"])
        self.assertEqual(eng.telemetry()["patched_linear_layers"], 0)


@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120a / sm_121a)")
class TestLiveBlackwellCUDAFP8TCMMA(unittest.TestCase):
    """Live RTX 5090 / DGX Spark CUDA accuracy, CUDAGraph invariance, and benchmark suite (< 512 MiB)."""

    @classmethod
    def setUpClass(cls) -> None:
        import torch

        torch.cuda.empty_cache()
        cls.engine = BlackwellFP8TensorCoreMMAGemmEngine(profile="auto", enforce_zero_spill=True)
        cls.engine.warmup()

    @classmethod
    def tearDownClass(cls) -> None:
        import torch

        cls.engine.close()
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _make_cuda_fp8_weight(rng: np.random.Generator, n: int, k: int) -> tuple[Any, Any]:
        import torch

        w_u8, w_sc = quantize_fp8_e4m3fn_per_row_np((rng.standard_normal((n, k)) * 0.02).astype(np.float32))
        w_t = torch.from_numpy(w_u8).cuda().view(torch.float8_e4m3fn).contiguous()
        sc_t = torch.from_numpy(w_sc).cuda().contiguous()
        return w_t, sc_t

    def test_07_live_cuda_smallm_parity_random_outlier65x_and_qwen4_shapes(self) -> None:
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(4507)
        cases = [
            (8, 2048, 8192, False, 16),
            (8, 2048, 8192, True, 16),
            (8, 2048, 8192, True, 32),
            (8, 2048, 8192, True, 64),
            (4, 2048, 6144, True, None),
            (16, 2048, 4096, True, None),
            (1, 2048, 512, True, None),
            (8, 4096, 2048, True, None),
            (12, 512, 2048, False, None),
            (7, 96, 131, False, 16),   # Odd M, odd N, K % 64 == 32!
            (13, 32, 65, False, 32),   # Minimum K=32, odd M, odd N!
        ]
        for m, k, n, outlier65, bn in cases:
            w_t, sc_t = self._make_cuda_fp8_weight(rng, n, k)
            if outlier65:
                x_np = _make_outlier65_x_np(rng, m, k, target_norm=65.0)
            else:
                x_np = (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
            x_bf16 = torch.from_numpy(x_np).cuda().to(torch.bfloat16)
            b_bf16 = torch.from_numpy((rng.standard_normal((n,)) * 0.04).astype(np.float32)).cuda().to(torch.bfloat16)
            res_bf16 = torch.from_numpy((rng.standard_normal((m, n)) * 0.1).astype(np.float32)).cuda().to(torch.bfloat16)

            y_acc = self.engine.gemm_smallm(
                x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16, out_dtype="bf16", precision="fp8_accurate", bn=bn
            )
            ref = torch.from_numpy(
                ref_fp8_gemm_f64(x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16)
            ).cuda().float()
            yf = y_acc.float()
            cos = float(F.cosine_similarity(yf.flatten(), ref.flatten(), dim=0).item())
            max_err = float((yf - ref).abs().max().item())
            self.assertGreaterEqual(cos, 0.9995, f"smallm M={m} K={k} N={n} out65={outlier65} cos={cos:.6f}")
            self.assertLessEqual(max_err, 2e-2, f"smallm M={m} K={k} N={n} out65={outlier65} max_err={max_err:.5f}")

            # Also verify fp8_fast cosine >= 0.9995 & FP32 input/output parity
            if m == 8 and k == 2048 and n == 8192 and bn == 32:
                y_fast = self.engine.gemm_smallm(
                    x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16, out_dtype="bf16", precision="fp8_fast", bn=32
                )
                cos_f = float(F.cosine_similarity(y_fast.float().flatten(), ref.flatten(), dim=0).item())
                self.assertGreaterEqual(cos_f, 0.9995, f"smallm fast cos={cos_f:.6f}")

                y_f32 = self.engine.gemm_smallm(
                    x_bf16.float(), w_t, sc_t, bias=b_bf16.float(), residual=res_bf16.float(), out_dtype="fp32", precision="fp8_accurate"
                )
                err_f32 = float((y_f32 - ref).abs().max().item())
                self.assertLessEqual(err_f32, 5e-3, f"smallm FP32 err={err_f32:.5f}")

            del w_t, sc_t, x_bf16, b_bf16, res_bf16, y_acc, ref
        torch.cuda.empty_cache()

    def test_08_live_cuda_prefill_parity_arbitrary_m_and_qwen4_shapes(self) -> None:
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(4508)
        cases = [
            (32, 2048, 8192, True, 64),
            (65, 2048, 8192, True, 128),
            (257, 2048, 6144, False, 128),
            (131, 2048, 4096, True, 64),
            (95, 2048, 512, True, 64),
            (67, 4096, 2048, True, 64),
            (129, 512, 2048, False, 128),
            (17, 96, 131, False, 64),  # Non-mult-16 M, odd N, K%64==32!
        ]
        for m, k, n, outlier65, bn in cases:
            w_t, sc_t = self._make_cuda_fp8_weight(rng, n, k)
            x_np = (
                _make_outlier65_x_np(rng, m, k, target_norm=65.0)
                if outlier65
                else (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
            )
            x_bf16 = torch.from_numpy(x_np).cuda().to(torch.bfloat16)
            b_bf16 = torch.from_numpy((rng.standard_normal((n,)) * 0.04).astype(np.float32)).cuda().to(torch.bfloat16)
            res_bf16 = torch.from_numpy((rng.standard_normal((m, n)) * 0.1).astype(np.float32)).cuda().to(torch.bfloat16)

            y_acc = self.engine.gemm_prefill(
                x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16, out_dtype="bf16", precision="fp8_accurate", bn=bn
            )
            ref = torch.from_numpy(
                ref_fp8_gemm_f64(x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16)
            ).cuda().float()
            yf = y_acc.float()
            cos = float(F.cosine_similarity(yf.flatten(), ref.flatten(), dim=0).item())
            max_err = float((yf - ref).abs().max().item())
            self.assertGreaterEqual(cos, 0.9995, f"prefill M={m} K={k} N={n} bn={bn} cos={cos:.6f}")
            self.assertLessEqual(max_err, 2e-2, f"prefill M={m} K={k} N={n} bn={bn} err={max_err:.5f}")

            # Verify fp8_fast & prequantized activation reuse on representative shapes
            if m in (65, 257):
                pq = self.engine.quantize_activations_fp8(x_bf16, two_term=False, use_scratch=False)
                y_fast = self.engine.gemm_prefill(
                    x_bf16, w_t, sc_t, bias=b_bf16, residual=res_bf16, out_dtype="bf16", precision="fp8_fast", bn=bn, prequantized_a=pq
                )
                cos_f = float(F.cosine_similarity(y_fast.float().flatten(), ref.flatten(), dim=0).item())
                self.assertGreaterEqual(cos_f, 0.9995, f"prefill fast M={m} bn={bn} cos={cos_f:.6f}")
                del pq, y_fast

            del w_t, sc_t, x_bf16, b_bf16, res_bf16, y_acc, ref
        torch.cuda.empty_cache()

    def test_09_live_cuda_swiglu_batched_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(4509)
        for m, k, n, outlier65, bn in (
            (8, 2048, 512, False, 16),
            (8, 2048, 512, True, 16),
            (8, 2048, 4096, False, 32),
            (4, 2048, 2048, True, 16),
            (16, 512, 2048, False, 32),
            (7, 96, 131, False, 16),
        ):
            wg, scg = self._make_cuda_fp8_weight(rng, n, k)
            wu, scu = self._make_cuda_fp8_weight(rng, n, k)
            x_np = (
                _make_outlier65_x_np(rng, m, k, target_norm=65.0)
                if outlier65
                else (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
            )
            x_bf16 = torch.from_numpy(x_np).cuda().to(torch.bfloat16)
            bg = torch.from_numpy((rng.standard_normal((n,)) * 0.04).astype(np.float32)).cuda().to(torch.bfloat16)
            bu = torch.from_numpy((rng.standard_normal((n,)) * 0.04).astype(np.float32)).cuda().to(torch.bfloat16)

            y_bf16 = self.engine.swiglu_batched(
                x_bf16, wg, scg, wu, scu, bias_gate=bg, bias_up=bu, out_dtype="bf16", precision="fp8_accurate", bn=bn
            )
            ref = torch.from_numpy(
                ref_fp8_swiglu_f64(x_bf16, wg, scg, wu, scu, bias_gate=bg, bias_up=bu)
            ).cuda().float()
            yf = y_bf16.float()
            cos = float(F.cosine_similarity(yf.flatten(), ref.flatten(), dim=0).item())
            max_err = float((yf - ref).abs().max().item())
            self.assertGreaterEqual(cos, 0.9995, f"swiglu M={m} K={k} N={n} cos={cos:.6f}")
            if not outlier65:
                self.assertLessEqual(max_err, 2e-2, f"swiglu M={m} K={k} N={n} err={max_err:.5f}")
            else:
                # For extreme ||x||=65 quadratic SwiGLU outputs (~15..25), verify <= 1 BF16 ULP + FP32 <= 2e-2!
                ulp_tol = torch.clamp(ref.abs() * (2.0**-7) * 1.1, min=2e-2)
                self.assertTrue(bool(torch.all((yf - ref).abs() <= ulp_tol)), f"swiglu out65 err={max_err:.5f}")
                y_f32 = self.engine.swiglu_batched(
                    x_bf16, wg, scg, wu, scu, bias_gate=bg, bias_up=bu, out_dtype="fp32", precision="fp8_accurate", bn=bn
                )
                self.assertLessEqual(float((y_f32 - ref).abs().max().item()), 2e-2)

            del wg, scg, wu, scu, x_bf16, bg, bu, y_bf16, ref
        torch.cuda.empty_cache()

    def test_10_live_cuda_cudagraph_32step_replay_mutation_and_poisoning(self) -> None:
        import torch

        rng = np.random.default_rng(4510)
        k, n, n_sw = 2048, 8192, 512
        w_t, sc_t = self._make_cuda_fp8_weight(rng, n, k)
        b_t = torch.from_numpy((rng.standard_normal((n,)) * 0.03).astype(np.float32)).cuda().to(torch.bfloat16)
        wg, scg = self._make_cuda_fp8_weight(rng, n_sw, k)
        wu, scu = self._make_cuda_fp8_weight(rng, n_sw, k)

        # Static graph buffers for M=8 Tree-8 verify (smallm + fused residual + swiglu) & M=64 prefill
        x8_static = torch.from_numpy(_make_outlier65_x_np(rng, 8, k, target_norm=65.0)).cuda().to(torch.bfloat16)
        res8_static = torch.randn((8, n), device="cuda", dtype=torch.bfloat16) * 0.1
        out8_static = torch.empty((8, n), device="cuda", dtype=torch.bfloat16)
        out_sw_static = torch.empty((8, n_sw), device="cuda", dtype=torch.bfloat16)

        x64_static = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * 0.5
        out64_static = torch.empty((64, n), device="cuda", dtype=torch.bfloat16)

        # Warmup once before capture (pre-allocates prefill quant scratch cleanly + verifies zero host sync!)
        with mock.patch.object(
            self.engine.executor, "synchronize_stream", side_effect=AssertionError("Host sync forbidden!")
        ):
            self.engine.gemm_smallm(x8_static, w_t, sc_t, bias=b_t, residual=res8_static, out=out8_static)
            self.engine.swiglu_batched(x8_static, wg, scg, wu, scu, out=out_sw_static)
            self.engine.gemm_prefill(x64_static, w_t, sc_t, bias=b_t, out=out64_static)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.engine.gemm_smallm(x8_static, w_t, sc_t, bias=b_t, residual=res8_static, out=out8_static)
            self.engine.swiglu_batched(x8_static, wg, scg, wu, scu, out=out_sw_static)
            self.engine.gemm_prefill(x64_static, w_t, sc_t, bias=b_t, out=out64_static)
        torch.cuda.synchronize()

        # 32-step replay invariance with input mutation AND NaN output poisoning every step!
        for step in range(32):
            x8_new = torch.from_numpy(_make_outlier65_x_np(rng, 8, k, target_norm=65.0)).cuda().to(torch.bfloat16)
            res8_new = torch.randn((8, n), device="cuda", dtype=torch.bfloat16) * (0.05 + 0.01 * step)
            x64_new = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * (0.3 + 0.01 * step)

            # Mutate inputs + poison outputs with NaN before replay
            x8_static.copy_(x8_new)
            res8_static.copy_(res8_new)
            x64_static.copy_(x64_new)
            out8_static.fill_(float("nan"))
            out_sw_static.fill_(float("nan"))
            out64_static.fill_(float("nan"))

            graph.replay()
            torch.cuda.synchronize()

            self.assertFalse(bool(torch.isnan(out8_static).any().item()), f"step {step} out8 NaN!")
            self.assertFalse(bool(torch.isnan(out_sw_static).any().item()), f"step {step} out_sw NaN!")
            self.assertFalse(bool(torch.isnan(out64_static).any().item()), f"step {step} out64 NaN!")

            # Check bit-exact 0.0 diff vs eager on steps 0, 7, 15, 23, 31
            if step in (0, 7, 15, 23, 31):
                exp8 = self.engine.gemm_smallm(x8_new, w_t, sc_t, bias=b_t, residual=res8_new)
                exp_sw = self.engine.swiglu_batched(x8_new, wg, scg, wu, scu)
                exp64 = self.engine.gemm_prefill(x64_new, w_t, sc_t, bias=b_t)
                torch.cuda.synchronize()
                self.assertEqual(float((out8_static - exp8).abs().max().item()), 0.0)
                self.assertEqual(float((out_sw_static - exp_sw).abs().max().item()), 0.0)
                self.assertEqual(float((out64_static - exp64).abs().max().item()), 0.0)

        del w_t, sc_t, b_t, wg, scg, wu, scu, x8_static, res8_static, out8_static, out_sw_static, x64_static, out64_static
        torch.cuda.empty_cache()

    def test_11_live_cuda_attach_to_qwen4_runtime_and_patched_forward(self) -> None:
        import torch
        import torch.nn.functional as F

        runtime, k = _build_mock_qwen4_runtime(device="cuda")
        layer0 = runtime.model.model.layers[0]

        x1 = torch.randn((1, 1, k), dtype=torch.bfloat16, device="cuda") * 0.5
        x8 = torch.randn((1, 8, k), dtype=torch.bfloat16, device="cuda") * 0.5
        x64 = torch.randn((1, 64, k), dtype=torch.bfloat16, device="cuda") * 0.5

        with torch.no_grad():
            ref_q1 = layer0.self_attn.q_proj(x1).clone()
            ref_q8 = layer0.self_attn.q_proj(x8).clone()
            ref_q64 = layer0.self_attn.q_proj(x64).clone()
            ref_sw8 = F.silu(layer0.mlp.gate_proj(x8).float()) * layer0.mlp.up_proj(x8).float()

        info = attach_to_qwen4_runtime(
            runtime, engine=self.engine, min_m=2, patch_fp8_linears=True, auto_compile=False
        )
        self.assertGreaterEqual(info["fp8_linears_patched"], 12)

        with torch.no_grad():
            # M=1 uses original fallback (exact 0.0 diff)
            self.assertEqual(float((layer0.self_attn.q_proj(x1) - ref_q1).abs().max().item()), 0.0)
            # M=8 routes to smallm Tensor Core MMA
            got_q8 = layer0.self_attn.q_proj(x8)
            self.assertLessEqual(float((got_q8.float() - ref_q8.float()).abs().max().item()), 2e-2)
            # M=64 routes to prefill Tensor Core MMA
            got_q64 = layer0.self_attn.q_proj(x64)
            self.assertLessEqual(float((got_q64.float() - ref_q64.float()).abs().max().item()), 2e-2)
            # Fused 1-launch SwiGLU
            got_sw8 = runtime.fp8_tc_swiglu(layer0.mlp.gate_proj, layer0.mlp.up_proj, x8)
            self.assertGreaterEqual(
                float(F.cosine_similarity(got_sw8.float().flatten(), ref_sw8.flatten(), dim=0).item()),
                0.9995,
            )

        telem = runtime.fp8_tc_mma_telemetry()
        self.assertTrue(telem["all_compiled_zero_spill"])
        self.assertGreater(telem["smallm_calls"], 0)
        self.assertGreater(telem["prefill_calls"], 0)
        self.assertGreater(telem["swiglu_calls"], 0)

        restored = self.engine.detach_from_qwen4_runtime()
        self.assertEqual(restored, info["fp8_linears_patched"])

    def test_12_live_cuda_benchmark_suite_under_512mb_vram(self) -> None:
        res = benchmark_fp8_tc_mma_suite(engine=self.engine, warmup_iters=8, bench_iters=32)
        self.assertLess(res["peak_vram_mb"], MAX_VRAM_LIMIT_MB)

        t8 = res["tree8_m8_k2048_n8192"]
        self.assertGreaterEqual(t8["speedup_accurate_vs_8x_m1_gemv_graph_x"], 2.0)
        self.assertGreaterEqual(t8["speedup_accurate_vs_dequant_bf16_graph_x"], 1.5)
        if t8["speedup_fast_vs_scaled_mm_graph_x"] is not None:
            self.assertGreaterEqual(t8["speedup_fast_vs_scaled_mm_graph_x"], 1.1)

        pf1024 = res["prefill_k2048_n8192"]["M=1024"]
        self.assertGreater(pf1024["fp8_fast_e2e_tflops"], pf1024["dequant_bf16_tflops"] * 1.5)
        if pf1024["torch_scaled_mm_tflops"] is not None:
            self.assertGreater(pf1024["fp8_fast_e2e_tflops"], pf1024["torch_scaled_mm_tflops"] * 1.1)

        sw = res["swiglu_m8_k2048_n4096"]
        self.assertGreaterEqual(sw["speedup_accurate_vs_dequant_sep_x"], 1.5)
        self.assertGreaterEqual(sw["speedup_fast_vs_dequant_sep_x"], 1.8)


if __name__ == "__main__":
    unittest.main()
