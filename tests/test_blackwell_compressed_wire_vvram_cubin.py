"""Wave 47A Tests: Compressed-On-The-Wire Virtual-VRAM DMA + HLX v5 Register-Fused LUT2/NVFP4 `.cubin`.

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` VRAM) and live RTX 5090 (`sm_120a`,
strictly `< 512 MiB` peak VRAM, `:8000` untouched):
  1. File hygiene: strict LF (`CR=0`), trailing LF, zero unregistered `HELIX_*` env tokens, and
     strictly lazy heavy imports (`torch`, `numpy`, `triton`, `transformers`) via AST + subprocess.
  2. Dual-silicon profiles (`sm_120a` RTX 5090 vs `sm_121a` DGX Spark GB10) & compute capabilities.
  3. LUT2 (`2.25 bpw`, `7.11x`) & OCP NVFP4 (`4.50 bpw`, `3.56x`) quantizers, dequantizers,
     compression ratios, fail-closed NaN/Inf/shape guards, and exact FP64/CPU SwiGLU fallback.
  4. HLX v5 S-expression DSL (`parse_hlx_v5` / `verify_hlx_v5` / `HLXv5EGraphOptimizer`) and
     automatic E-Graph selection of `compressed_wire_lut2` (`ca`, RTX 5090) vs
     `compressed_wire_nvfp4` (`cs`, DGX Spark Unified RAM) vs `compressed_wire_lut2` (`cs`, Spark
     NVMe), plus token compression (`> 20x` vs PTX) and deterministic CRC32/SHA256.
  5. Real `ptxas -v` verification of `0 B` register spill & ELF64 `EM_CUDA` on BOTH `sm_120a` and
     `sm_121a` for `hlx_vvram_wire_lut2_swiglu_bf16`, `hlx_vvram_wire_nvfp4_swiglu_bf16`, and
     `hlx_vvram_wire_bf16_swiglu_bf16` (verifying `selp.f32`, `prmt.b32`, `cvt.rn.f16x2.e4m3x2`,
     `ld.global.ca` on `sm_120a`, and `ld.global.cs` on `sm_121a`).
  6. Effective bandwidth multiplier telemetry (`effective_bw_gb_s`, `wire_compression_x`,
     `vram_saved_mb`, `pcie_bytes_saved_pct`) and `attach_to_qwen4_runtime` / `detach`.
  7. Live RTX 5090 CUDA proof: every PTX fast & fallback codepath parity (`<= 2e-3` BF16 /
     `<= 1e-4` FP32 vs exact FP64), `1.5 GiB` BF16-eq cold experts in Pinned Host UVA (`0 B` weight
     GDDR7 VRAM), `>= 3.0x` real wall-clock speedup + `> 200 GB/s` effective BF16-eq bandwidth over
     PCIe Gen5, 32-step CUDAGraph replay invariance with input mutation + NaN output poisoning, and
     `< 512 MiB` peak GPU VRAM!
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import unittest

import numpy as np

from qwen_learning.blackwell_compressed_wire_vvram_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BF16_BPW,
    DEFAULT_LUT2_GROUP_SIZE,
    KERNEL_WIRE_BF16_SWIGLU,
    KERNEL_WIRE_LUT2_SWIGLU,
    KERNEL_WIRE_NVFP4_SWIGLU,
    LUT2_NOMINAL_BPW,
    MAX_VRAM_BUDGET_BYTES,
    NVFP4_BLOCK_SIZE,
    NVFP4_NOMINAL_BPW,
    STRICT_BF16_WIRE_PARITY_TOL,
    STRICT_FP32_WIRE_PARITY_TOL,
    VERSION,
    WAVE47A_CUBIN_KERNELS,
    WIRE_FMT_BF16,
    WIRE_FMT_LUT2,
    WIRE_FMT_NVFP4,
    WIRE_PROFILE_DGX_SPARK,
    WIRE_PROFILE_RTX5090,
    BlackwellCompressedWireVVRAMEngine,
    CompressedWireFormatError,
    CompressedWireHLXv5Optimizer,
    allocate_synthetic_bf16_cold_bank,
    allocate_synthetic_lut2_cold_bank,
    allocate_synthetic_nvfp4_cold_bank,
    attach_to_qwen4_runtime,
    benchmark_compressed_wire_vvram_cuda,
    build_compressed_wire_hlx_v5_source,
    dequantize_lut2_matrix_f64,
    dequantize_nvfp4_matrix_f64,
    emit_compressed_wire_kernel_ptx,
    pack_lut2_expert_bank,
    pack_nvfp4_expert_bank,
    quantize_lut2_matrix_np,
    quantize_nvfp4_matrix_np,
    ref_bf16_swiglu_f64,
    ref_lut2_swiglu_f64,
    ref_nvfp4_swiglu_f64,
    select_compressed_wire_profile,
)
from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import (
    discover_ptxas,
    is_cuda_visible_env_enabled,
)
from qwen_learning.hlx_v5_self_evolving_compiler import (
    format_hlx_v5,
    parse_hlx_v5,
    verify_hlx_v5,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_compressed_wire_vvram_cubin.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _cuda_live_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. Hygiene, Lazy Imports & Dual-Silicon Profiles
# =============================================================================
class HygieneAndProfileTests(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        self.assertEqual(ENV_TOKEN_RE.findall(mod_text), [])

    def test_zero_top_level_heavy_imports_ast_and_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        forbidden = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys, qwen_learning.blackwell_compressed_wire_vvram_cubin as m; "
            "print(int('torch' in sys.modules), int('triton' in sys.modules), int('transformers' in sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "0 0 0")

    def test_dual_silicon_profiles_and_compute_capability_mapping(self) -> None:
        p5090 = select_compressed_wire_profile(compute_capability=(12, 0))
        pspark = select_compressed_wire_profile(compute_capability=(12, 1))
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.wire_cache_policy, "ca")
        self.assertEqual(p5090.default_uva_wire_format, WIRE_FMT_LUT2)
        self.assertEqual(p5090.default_lut2_block_x, 256)
        self.assertEqual(p5090.default_block_x, 256)
        self.assertFalse(p5090.unified_memory)

        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.wire_cache_policy, "cs")
        self.assertEqual(pspark.default_uva_wire_format, WIRE_FMT_NVFP4)
        self.assertEqual(pspark.default_nvme_wire_format, WIRE_FMT_LUT2)
        self.assertTrue(pspark.unified_memory)

        with self.assertRaises(CompressedWireFormatError):
            select_compressed_wire_profile("unknown_gpu_999")


# =============================================================================
# 2. Quantizers, Compression Physics, Exact FP64 Reference & CPU Fallback
# =============================================================================
class QuantizationAndCPUReferenceTests(unittest.TestCase):
    def test_lut2_quantize_dequantize_compression_and_guards(self) -> None:
        rng = np.random.default_rng(101)
        w = rng.normal(0.0, 0.15, size=(64, 256)).astype(np.float32)
        codes, scales, cb = quantize_lut2_matrix_np(w, group_size=128, fit_codebook=True)
        self.assertEqual(codes.shape, (64, 64))
        self.assertEqual(scales.shape, (64, 2))
        self.assertEqual(cb.shape, (4,))
        self.assertEqual(codes.dtype, np.uint8)
        self.assertEqual(scales.dtype, np.float32)

        w_hat = dequantize_lut2_matrix_f64(codes, scales, cb)
        self.assertEqual(w_hat.shape, (64, 256))
        cos = float(np.dot(w.ravel(), w_hat.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_hat)))
        self.assertGreater(cos, 0.93)

        # Wire reduction math at group_size=128: exact 2.25 bpw (7.11x vs BF16!)
        self.assertAlmostEqual(LUT2_NOMINAL_BPW, 2.25, places=6)
        self.assertAlmostEqual(BF16_BPW / LUT2_NOMINAL_BPW, 7.111111, places=4)

        # Fail-closed guards
        bad = w.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(CompressedWireFormatError):
            quantize_lut2_matrix_np(bad)
        with self.assertRaises(CompressedWireFormatError):
            quantize_lut2_matrix_np(np.zeros((8, 10), dtype=np.float32))

    def test_nvfp4_quantize_dequantize_compression_and_zero_nan_scales(self) -> None:
        rng = np.random.default_rng(202)
        w = rng.normal(0.0, 0.2, size=(64, 256)).astype(np.float32)
        packed, scales_u8, ts = quantize_nvfp4_matrix_np(w)
        self.assertEqual(packed.shape, (64, 128))
        self.assertEqual(scales_u8.shape, (64, 16))
        self.assertGreater(ts, 0.0)
        # Must NEVER emit OCP E4M3fn NaN codes (0x7F or 0xFF)
        self.assertTrue(bool(np.all(scales_u8 <= 126)))

        w_hat = dequantize_nvfp4_matrix_f64(packed, scales_u8, ts)
        cos = float(np.dot(w.ravel(), w_hat.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_hat)))
        self.assertGreater(cos, 0.99)

        # Wire reduction math: exact 4.50 bpw (3.556x vs BF16!)
        self.assertAlmostEqual(NVFP4_NOMINAL_BPW, 4.5, places=6)
        self.assertAlmostEqual(BF16_BPW / NVFP4_NOMINAL_BPW, 3.555556, places=4)

        # Zero matrix corner case
        zp, zs, zts = quantize_nvfp4_matrix_np(np.zeros((16, 32), dtype=np.float32))
        self.assertEqual(float(np.max(np.abs(dequantize_nvfp4_matrix_f64(zp, zs, zts)))), 0.0)

        # Fail-closed guards
        bad = w.copy()
        bad[1, 1] = np.inf
        with self.assertRaises(CompressedWireFormatError):
            quantize_nvfp4_matrix_np(bad)
        with self.assertRaises(CompressedWireFormatError):
            quantize_nvfp4_matrix_np(np.zeros((8, 24), dtype=np.float32))

    def test_bank_byte_accounting_and_cpu_fallback_execution(self) -> None:
        rng = np.random.default_rng(303)
        E, D, I = 4, 256, 128
        wg = rng.normal(0.0, 0.05, size=(E, I, D)).astype(np.float32)
        wu = rng.normal(0.0, 0.05, size=(E, I, D)).astype(np.float32)
        wd = rng.normal(0.0, 0.05, size=(E, D, I)).astype(np.float32)
        x = rng.normal(0.0, 0.4, size=(2, D)).astype(np.float32)

        l2_bank = pack_lut2_expert_bank(wg, wu, wd, group_size_d=128, group_size_i=128, pin_memory=False, as_torch=False)
        fp4_bank = pack_nvfp4_expert_bank(wg, wu, wd, pin_memory=False, as_torch=False)

        self.assertGreater(l2_bank.wire_compression_x, 7.0)
        self.assertGreater(l2_bank.pcie_bytes_saved_pct, 85.0)
        self.assertGreater(fp4_bank.wire_compression_x, 3.5)
        self.assertGreater(fp4_bank.pcie_bytes_saved_pct, 71.0)
        self.assertEqual(l2_bank.vram_weight_bytes, 0)
        self.assertEqual(fp4_bank.vram_weight_bytes, 0)

        with BlackwellCompressedWireVVRAMEngine(profile=ARCH_RTX5090) as eng:
            eids = np.asarray([2, 0], dtype=np.int32)
            y_l2 = eng.run_wire_lut2_swiglu(x, l2_bank, expert_ids=eids, out_dtype="fp32", backend="cpu")
            y_fp4 = eng.run_wire_nvfp4_swiglu(x, fp4_bank, expert_ids=eids, out_dtype="fp32", backend="cpu")
            ref_l2 = ref_lut2_swiglu_f64(x, l2_bank, expert_ids=eids)
            ref_fp4 = ref_nvfp4_swiglu_f64(x, fp4_bank, expert_ids=eids)
            self.assertLess(float(np.max(np.abs(y_l2 - ref_l2))), 1e-6)
            self.assertLess(float(np.max(np.abs(y_fp4 - ref_fp4))), 1e-6)

            y_auto, plan = eng.run_auto_wire_swiglu(
                x, lut2_bank=l2_bank, nvfp4_bank=fp4_bank, expert_ids=eids, out_dtype="fp32", backend="cpu"
            )
            self.assertEqual(plan.selected_wire_format, WIRE_FMT_LUT2)
            self.assertLess(float(np.max(np.abs(y_auto - ref_l2))), 1e-6)

            tel = eng.telemetry()
            self.assertGreater(tel["effective_bw_gb_s"], 0.0)
            self.assertGreater(tel["wire_compression_x"], 3.5)
            self.assertGreater(tel["vram_saved_mb"], 0.0)
            self.assertGreater(tel["pcie_bytes_saved_pct"], 70.0)
            self.assertEqual(tel["cpu_fallback_calls"], 3)


# =============================================================================
# 3. HLX v5 S-Expression DSL & Silicon-Adaptive E-Graph Selection
# =============================================================================
class HLXv5CompressedWireEGraphTests(unittest.TestCase):
    def test_hlx_v5_dsl_parse_verify_and_roundtrip_all_formats(self) -> None:
        for fmt in (WIRE_FMT_LUT2, WIRE_FMT_NVFP4, WIRE_FMT_BF16):
            for tier in ("uva_pinned", "nvme_slab"):
                src = build_compressed_wire_hlx_v5_source(fmt, arch="auto", tier=tier, hidden_size=2048, intermediate_size=1024)
                prog = parse_hlx_v5(src)
                ver = verify_hlx_v5(prog)
                self.assertTrue(ver["valid"])
                # Format -> re-parse round-trip must verify cleanly
                rt = parse_hlx_v5(format_hlx_v5(prog))
                self.assertTrue(verify_hlx_v5(rt)["valid"])

    def test_egraph_auto_selects_lut2_on_5090_vs_nvfp4_on_spark_unified_vs_lut2_on_spark_nvme(self) -> None:
        opt = CompressedWireHLXv5Optimizer()
        p5090 = opt.optimize_compressed_wire_schedule(target_arch=ARCH_RTX5090, tier="uva_pinned")
        pspark_ram = opt.optimize_compressed_wire_schedule(target_arch=ARCH_DGX_SPARK, tier="uva_pinned")
        pspark_nvme = opt.optimize_compressed_wire_schedule(target_arch=ARCH_DGX_SPARK, tier="nvme_slab")
        p5090_warm = opt.optimize_compressed_wire_schedule(target_arch=ARCH_RTX5090, tier="uva_pinned", min_bpw=4.0)

        # RTX 5090 PCIe Gen5 UVA -> LUT2 (7.11x) + ld.global.ca
        self.assertEqual(p5090.selected_wire_format, WIRE_FMT_LUT2)
        self.assertEqual(p5090.selected_kernel_name, KERNEL_WIRE_LUT2_SWIGLU)
        self.assertEqual(p5090.selected_cache_policy, "ca")
        self.assertEqual(p5090.selected_load_op, "uva_load")
        self.assertGreater(p5090.wire_compression_x, 7.0)
        self.assertTrue(p5090.v5_optimization.saturated)
        self.assertGreater(p5090.token_efficiency["compression_ratio_x"], 20.0)

        # DGX Spark Unified LPDDR5X -> NVFP4 (3.56x) + ld.global.cs
        self.assertEqual(pspark_ram.selected_wire_format, WIRE_FMT_NVFP4)
        self.assertEqual(pspark_ram.selected_kernel_name, KERNEL_WIRE_NVFP4_SWIGLU)
        self.assertEqual(pspark_ram.selected_cache_policy, "cs")
        self.assertEqual(pspark_ram.selected_load_op, "unified_load_cs")
        self.assertGreater(pspark_ram.wire_compression_x, 3.5)
        self.assertTrue(pspark_ram.v5_optimization.saturated)

        # DGX Spark NVMe slab (10 GB/s) -> LUT2 (7.11x) + ld.global.cs
        self.assertEqual(pspark_nvme.selected_wire_format, WIRE_FMT_LUT2)
        self.assertEqual(pspark_nvme.selected_kernel_name, KERNEL_WIRE_LUT2_SWIGLU)
        self.assertEqual(pspark_nvme.selected_cache_policy, "cs")
        self.assertEqual(pspark_nvme.selected_load_op, "nvme_dma_prefetch")

        # Precision floor override on RTX 5090 -> NVFP4
        self.assertEqual(p5090_warm.selected_wire_format, WIRE_FMT_NVFP4)

        # Deterministic CRC32/SHA256 repeatability
        p5090_again = opt.optimize_compressed_wire_schedule(target_arch=ARCH_RTX5090, tier="uva_pinned")
        self.assertEqual(p5090.crc32, p5090_again.crc32)
        self.assertEqual(p5090.sha256, p5090_again.sha256)


# =============================================================================
# 4. Dual-Silicon Zero-Spill `.cubin` Verification (`sm_120a` & `sm_121a`)
# =============================================================================
class DualArchZeroSpillCubinTests(unittest.TestCase):
    def test_ptx_instruction_audit_dual_arch(self) -> None:
        ptx_l2_5090 = emit_compressed_wire_kernel_ptx(KERNEL_WIRE_LUT2_SWIGLU, arch=ARCH_RTX5090)
        ptx_l2_spark = emit_compressed_wire_kernel_ptx(KERNEL_WIRE_LUT2_SWIGLU, arch=ARCH_DGX_SPARK)
        ptx_fp4_5090 = emit_compressed_wire_kernel_ptx(KERNEL_WIRE_NVFP4_SWIGLU, arch=ARCH_RTX5090)
        ptx_fp4_spark = emit_compressed_wire_kernel_ptx(KERNEL_WIRE_NVFP4_SWIGLU, arch=ARCH_DGX_SPARK)

        self.assertIn("selp.f32", ptx_l2_5090)
        self.assertIn("ld.global.ca.v4.u32", ptx_l2_5090)
        self.assertIn("ld.global.cs.v4.u32", ptx_l2_spark)
        self.assertIn("bar.sync 0;", ptx_l2_5090)

        self.assertIn("prmt.b32", ptx_fp4_5090)
        self.assertIn("cvt.rn.f16x2.e4m3x2", ptx_fp4_5090)
        self.assertIn("ld.global.ca.v4.u32", ptx_fp4_5090)
        self.assertIn("ld.global.cs.v4.u32", ptx_fp4_spark)

    def test_ptxas_zero_spill_dual_arch_sm120a_and_sm121a(self) -> None:
        if discover_ptxas() is None:
            self.skipTest("ptxas not available in this environment")
        with BlackwellCompressedWireVVRAMEngine(auto_detect=False) as eng:
            audit = eng.compile_dual_silicon_audit(use_cache=False)
            for arch, expected_cache in ((ARCH_RTX5090, "ca"), (ARCH_DGX_SPARK, "cs")):
                self.assertIn(arch, audit)
                for kname in WAVE47A_CUBIN_KERNELS:
                    entry = audit[arch][kname]
                    self.assertEqual(entry["lmem_bytes"], 0, f"Spill on {kname}@{arch}")
                    self.assertEqual(entry["spill_store_bytes"], 0)
                    self.assertEqual(entry["spill_load_bytes"], 0)
                    self.assertTrue(entry["zero_spill"])
                    self.assertTrue(entry["elf_valid"])
                    self.assertEqual(entry["cache_policy"], expected_cache)
                    self.assertGreater(entry["cubin_bytes"], 1024)
            tel = eng.telemetry()
            self.assertTrue(tel["zero_spill_verified"])
            self.assertEqual(tel["compiled_count"], 6)


# =============================================================================
# 5. Drop-In Runtime Hook (`attach_to_qwen4_runtime`) & Telemetry
# =============================================================================
class RuntimeAttachmentTests(unittest.TestCase):
    def test_attach_detach_module_class_and_instance(self) -> None:
        rt_5090 = types.SimpleNamespace(device="cuda", _hardware_profile={"arch": ARCH_RTX5090})
        info = attach_to_qwen4_runtime(rt_5090, auto_warmup=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], ARCH_RTX5090)
        self.assertEqual(info["wire_cache_policy"], "ca")
        self.assertEqual(info["default_wire_format"], WIRE_FMT_LUT2)
        self.assertTrue(callable(rt_5090.vvram_wire_lut2_swiglu))
        self.assertTrue(callable(rt_5090.vvram_wire_nvfp4_swiglu))
        self.assertTrue(callable(rt_5090.compressed_wire_vvram_telemetry))
        tel = rt_5090.compressed_wire_vvram_telemetry()
        self.assertEqual(tel["arch"], ARCH_RTX5090)
        self.assertEqual(tel["attached_runtime"]["arch"], ARCH_RTX5090)
        eng = rt_5090._compressed_wire_vvram_engine
        eng.detach_from_qwen4_runtime(rt_5090)
        self.assertIsNone(rt_5090._compressed_wire_vvram_engine)
        eng.close()

        # Instance attachment onto DGX Spark runtime
        rt_spark = types.SimpleNamespace(device="cuda", _hardware_profile={"arch": ARCH_DGX_SPARK})
        with BlackwellCompressedWireVVRAMEngine(profile=ARCH_DGX_SPARK) as eng_s:
            info_s = eng_s.attach_to_qwen4_runtime(rt_spark, auto_warmup=False)
            self.assertTrue(info_s["attached"])
            self.assertEqual(info_s["arch"], ARCH_DGX_SPARK)
            self.assertEqual(info_s["wire_cache_policy"], "cs")
            self.assertEqual(info_s["default_wire_format"], WIRE_FMT_NVFP4)
            eng_s.detach_from_qwen4_runtime(rt_spark)


# =============================================================================
# 6. Live RTX 5090 Empirical CUDA Proof (< 512 MiB VRAM, `:8000` Untouched)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Requires live CUDA GPU (skipped when CUDA_VISIBLE_DEVICES='')")
class LiveRTX5090CompressedWireCUDATests(unittest.TestCase):
    def test_all_ptx_codepaths_exact_fp64_parity(self) -> None:
        import torch

        dev = torch.device("cuda")
        rng = np.random.default_rng(777)

        with BlackwellCompressedWireVVRAMEngine(auto_detect=True) as eng:
            # Test LUT2 across ALL 3 PTX paths: v4 (D=2048, I=2048), v2 (D=512, I=256), scalar+non-pow2 gs (D=72, I=48, gs=12)
            for D, I, gs_d, gs_i in (
                (2048, 256, 128, 128),  # Phase 1 v4.u32, Phase 2 v2.u32
                (512, 256, 128, 128),   # Phase 1 v2.u32, Phase 2 v2.u32
                (72, 48, 12, 12),       # Phase 1 & 2 scalar fallback + non-pow2 div.u32
            ):
                E = 3
                wg = rng.normal(0.0, 0.45 / math.sqrt(float(D)), size=(E, I, D)).astype(np.float32)
                wu = rng.normal(0.0, 0.45 / math.sqrt(float(D)), size=(E, I, D)).astype(np.float32)
                wd = rng.normal(0.0, 0.45 / math.sqrt(float(I)), size=(E, D, I)).astype(np.float32)
                bank = pack_lut2_expert_bank(wg, wu, wd, group_size_d=gs_d, group_size_i=gs_i, pin_memory=True)
                self.assertEqual(bank.vram_weight_bytes, 0)
                eng.resolve_bank_uva_pointers(bank)

                x_np = rng.normal(0.0, 0.35, size=(2, D)).astype(np.float32)
                x_bf16 = torch.from_numpy(x_np).to(device=dev, dtype=torch.bfloat16).contiguous()
                x_f32 = torch.from_numpy(x_np).to(device=dev, dtype=torch.float32).contiguous()
                eids = torch.tensor([2, 0], dtype=torch.int32, device=dev)

                y_bf16 = eng.run_wire_lut2_swiglu(x_bf16, bank, expert_ids=eids, out_dtype="bf16", backend="cuda")
                y_f32 = eng.run_wire_lut2_swiglu(x_f32, bank, expert_ids=eids, out_dtype="fp32", backend="cuda")
                torch.cuda.synchronize(dev)

                ref_b = ref_lut2_swiglu_f64(x_bf16.cpu().to(torch.float64).numpy(), bank, expert_ids=[2, 0])
                ref_f = ref_lut2_swiglu_f64(x_np.astype(np.float64), bank, expert_ids=[2, 0])
                err_b = float(np.max(np.abs(y_bf16.cpu().to(torch.float64).numpy() - ref_b)))
                err_f = float(np.max(np.abs(y_f32.cpu().to(torch.float64).numpy() - ref_f)))
                self.assertLessEqual(err_b, STRICT_BF16_WIRE_PARITY_TOL, f"LUT2 BF16 parity fail ({D},{I},{gs_d}): {err_b}")
                self.assertLessEqual(err_f, STRICT_FP32_WIRE_PARITY_TOL, f"LUT2 FP32 parity fail ({D},{I},{gs_d}): {err_f}")

                # Verify accum=True in-place accumulation
                y_acc = y_f32.clone()
                eng.run_wire_lut2_swiglu(x_f32, bank, expert_ids=eids, out=y_acc, out_dtype="fp32", accum=True, backend="cuda")
                torch.cuda.synchronize(dev)
                self.assertLessEqual(
                    float((y_acc - 2.0 * y_f32).abs().max().item()),
                    1e-5,
                )

            # Test NVFP4 across BOTH PTX paths: v4.u32 (D=512, I=256) and blk16 fallback (D=48, I=48)
            for D, I in ((512, 256), (48, 48)):
                E = 3
                wg = rng.normal(0.0, 0.45 / math.sqrt(float(D)), size=(E, I, D)).astype(np.float32)
                wu = rng.normal(0.0, 0.45 / math.sqrt(float(D)), size=(E, I, D)).astype(np.float32)
                wd = rng.normal(0.0, 0.45 / math.sqrt(float(I)), size=(E, D, I)).astype(np.float32)
                bank = pack_nvfp4_expert_bank(wg, wu, wd, pin_memory=True)
                self.assertEqual(bank.vram_weight_bytes, 0)
                eng.resolve_bank_uva_pointers(bank)

                x_np = rng.normal(0.0, 0.35, size=(2, D)).astype(np.float32)
                x_bf16 = torch.from_numpy(x_np).to(device=dev, dtype=torch.bfloat16).contiguous()
                x_f32 = torch.from_numpy(x_np).to(device=dev, dtype=torch.float32).contiguous()
                eids = torch.tensor([1, 2], dtype=torch.int32, device=dev)

                y_bf16 = eng.run_wire_nvfp4_swiglu(x_bf16, bank, expert_ids=eids, out_dtype="bf16", backend="cuda")
                y_f32 = eng.run_wire_nvfp4_swiglu(x_f32, bank, expert_ids=eids, out_dtype="fp32", backend="cuda")
                torch.cuda.synchronize(dev)

                ref_b = ref_nvfp4_swiglu_f64(x_bf16.cpu().to(torch.float64).numpy(), bank, expert_ids=[1, 2])
                ref_f = ref_nvfp4_swiglu_f64(x_np.astype(np.float64), bank, expert_ids=[1, 2])
                err_b = float(np.max(np.abs(y_bf16.cpu().to(torch.float64).numpy() - ref_b)))
                err_f = float(np.max(np.abs(y_f32.cpu().to(torch.float64).numpy() - ref_f)))
                self.assertLessEqual(err_b, STRICT_BF16_WIRE_PARITY_TOL, f"NVFP4 BF16 parity fail ({D},{I}): {err_b}")
                self.assertLessEqual(err_f, STRICT_FP32_WIRE_PARITY_TOL, f"NVFP4 FP32 parity fail ({D},{I}): {err_f}")

    def test_empirical_1_5_gib_cold_experts_speedup_bandwidth_and_32step_cudagraph(self) -> None:
        report = benchmark_compressed_wire_vvram_cuda(
            num_experts=128,
            hidden_size=2048,
            intermediate_size=1024,
            bench_iters=7,
            cudagraph_steps=32,
            seed=2026,
        )
        # 1. Dual-arch zero spill
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in WAVE47A_CUBIN_KERNELS:
                st = report["dual_silicon_zero_spill"][arch][kname]
                self.assertEqual(st["lmem_bytes"], 0)
                self.assertTrue(st["zero_spill"])

        # 2. HLX v5 E-Graph silicon selection
        self.assertEqual(report["hlx_v5_selection"]["rtx5090_uva"]["selected_wire_format"], WIRE_FMT_LUT2)
        self.assertEqual(report["hlx_v5_selection"]["dgx_spark_unified"]["selected_wire_format"], WIRE_FMT_NVFP4)
        self.assertEqual(report["hlx_v5_selection"]["dgx_spark_nvme"]["selected_wire_format"], WIRE_FMT_LUT2)

        # 3. Exact parity
        self.assertTrue(report["parity"]["all_pass"], f"Parity failed: {report['parity']}")

        # 4. 1.5 GiB cold bank: 0 B weight VRAM, >= 3.0x speedup, > 200 GB/s effective BW!
        cb = report["cold_bank_1_5_gib"]
        self.assertGreaterEqual(cb["bf16_equiv_gib"], 1.5)
        self.assertEqual(cb["weight_vram_bytes"], 0)
        self.assertGreater(cb["lut2_wire_compression_x"], 7.0)
        self.assertGreater(cb["nvfp4_wire_compression_x"], 3.5)
        self.assertGreaterEqual(cb["lut2_speedup_vs_bf16_uva_x"], 3.0, f"LUT2 speedup < 3.0x: {cb}")
        self.assertGreaterEqual(cb["nvfp4_speedup_vs_bf16_uva_x"], 3.0, f"NVFP4 speedup < 3.0x: {cb}")
        self.assertGreater(cb["lut2_effective_bw_gb_s"], 200.0, f"LUT2 effective BW <= 200 GB/s: {cb}")

        # 5. 32-step CUDAGraph exact invariance & < 512 MiB peak VRAM
        self.assertTrue(report["cudagraph"]["exact_invariant"])
        self.assertEqual(report["cudagraph"]["max_diff"], 0.0)
        self.assertTrue(report["under_512mb_vram_budget"])
        self.assertLess(report["peak_vram_mb"], 512.0)


if __name__ == "__main__":
    unittest.main()
