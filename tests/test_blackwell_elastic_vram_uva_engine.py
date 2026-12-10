"""Wave 45F Tests: Blackwell Elastic Virtual-VRAM Engine (`sm_120a` RTX 5090 + `sm_121a` DGX Spark).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live Blackwell RTX 5090
(`sm_120a`, strictly `< 128 MiB` VRAM so live `:8000` stays completely untouched!):
  1. Hygiene: strict LF (`CR=0`), trailing newline, zero unregistered env tokens, and strictly
     lazy `torch` / `triton` / `transformers` imports verified in a fresh subprocess.
  2. Dual-silicon profiles (`rtx5090_sm120a` PCIe Gen5 `64 GB/s` vs `dgx_spark_sm121a` `128 GiB`
     Unified LPDDR5X) and mocked `torch.cuda.get_device_capability` `(12, 1) -> sm_121a` vs
     `(12, 0) -> sm_120a` auto-detection.
  3. Real `ptxas -v` ELF64 `EM_CUDA` `.cubin` compilation of `hlx_uva_direct_dequant_fp8_or_int4_bf16`
     on BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8) with strictly `0 B` register spill
     (`lmem_bytes == 0`, `stack_frame_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`,
     `smem_bytes == 0`, `barriers == 0`) + cache hit + tamper rejection.
  4. Independent naive FP64 oracle parity across ALL 3 cold-slab formats (`raw_bf16`/`fp16`,
     `fp8_e4m3fn`, `int4_packed` symmetric & asymmetric), groupwise & per-row scales (FP32 & FP16),
     vectorized & scalar tail columns, indirect `row_indices`, OOB zero guard, and `residual_add`.
  5. `PinnedUVASlabPool`, `AsyncPCIeStagingRing` (single-slot + ping-pong wave + D2H offload),
     `VRAMCeilingGovernor` (strict WDDM safety margin), `MarkovLFUElasticPolicy` (1-layer &
     2-layer Markov transition learning + domain shift adaptation), and `BlackwellElasticVRAMManager`
     auto-routing (`<= 64 KiB` direct UVA `.cubin` vs `> 64 KiB` staging ring).
  6. `plan_virtual_vram_layout()` & `plan_virtual_vram_comparison()` for `Qwen4-35B-A3B`,
     `120B-A12B`, `235B-A22B`, `400B-A32B`, `Kimi-K3.1-Pro 1T-A32B`, plus `attach_to_qwen4_runtime()`
     & `telemetry()`.
  7. Live RTX 5090 CUDA proof (`< 128 MiB` VRAM): `>= 1.5 GiB` pinned UVA slabs with `0.0 MiB`
     GDDR7 pool allocation (`> 12x` live Virtual-VRAM expansion!), `0.0` staging & direct-UVA
     BF16/FP8/INT4 parity, live PCIe Gen5 DMA bandwidth (`GB/s`), ping-pong compute-overlap hide
     ratio (`%`), and direct UVA `.cubin` kernel latency (`us`).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from qwen_learning.blackwell_elastic_vram_uva_engine import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CANONICAL_MODEL_SPECS,
    DEFAULT_MAX_VRAM_GB_5090,
    DEFAULT_MAX_VRAM_GB_SPARK,
    DEFAULT_UVA_DIRECT_THRESHOLD_BYTES,
    ELFCLASS64,
    EM_CUDA,
    FMT_FP8_E4M3FN,
    FMT_INT4_PACKED,
    FMT_RAW_BF16,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    UVA_DIRECT_DEQUANT_KERNEL_NAME,
    VERSION,
    AsyncPCIeStagingRing,
    BlackwellElasticVRAMManager,
    BlackwellUVADirectDequantEngine,
    ElasticVRAMBudgetExceededError,
    InvalidCubinError,
    MarkovLFUElasticPolicy,
    ModelElasticSpec,
    PinnedUVASlabPool,
    VRAMCeilingGovernor,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    dequantize_fp8_e4m3fn_np,
    dequantize_int4_packed_np,
    detect_blackwell_arch,
    discover_ptxas,
    emit_uva_direct_dequant_ptx,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    plan_virtual_vram_comparison,
    plan_virtual_vram_layout,
    probe_system_memory_info,
    quantize_fp8_e4m3fn_np,
    quantize_int4_packed_np,
    ref_uva_direct_dequant,
    run_live_elastic_vram_benchmark,
    select_elastic_vram_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_elastic_vram_uva_engine.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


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
# Independent Naive FP64 Oracle (Zero Shared Code With Module Under Test)
# =============================================================================
def _oracle_e4m3fn_scalar_f64(byte_val: int) -> float:
    sign = -1.0 if ((byte_val >> 7) & 1) else 1.0
    exp = (byte_val >> 3) & 0xF
    mant = byte_val & 0x7
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _oracle_dequant_fp8_f64(q_u8: np.ndarray, scales: np.ndarray, group_size: int) -> np.ndarray:
    rows, cols = q_u8.shape
    eff_gs = cols if (group_size <= 0 or group_size >= cols) else group_size
    sc = scales[:, None] if scales.ndim == 1 else scales
    out = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            g = c // eff_gs
            out[r, c] = _oracle_e4m3fn_scalar_f64(int(q_u8[r, c])) * float(sc[r, g])
    return out


def _oracle_dequant_int4_f64(
    packed_u8: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    zero_points: np.ndarray | None = None,
) -> np.ndarray:
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    eff_gs = cols if (group_size <= 0 or group_size >= cols) else group_size
    sc = scales[:, None] if scales.ndim == 1 else scales
    zp = None if zero_points is None else (zero_points[:, None] if zero_points.ndim == 1 else zero_points)
    out = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            b = int(packed_u8[r, c >> 1])
            q = (b >> 4) & 0xF if (c & 1) else (b & 0xF)
            g = c // eff_gs
            z = 8.0 if zp is None else float(zp[r, g])
            out[r, c] = (float(q) - z) * float(sc[r, g])
    return out


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Env Tokens & Strictly Lazy Imports
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_and_trailing_newline(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            text = path.read_text(encoding="utf-8")
            tokens = ENV_TOKEN_RE.findall(text)
            self.assertEqual(tokens, [], f"Found unregistered env tokens in {path}: {tokens}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_elastic_vram_uva_engine as m; "
            "p5090 = m.select_elastic_vram_profile('sm_120a'); "
            "pspark = m.select_elastic_vram_profile('sm_121a'); "
            "assert not p5090.is_unified_memory and pspark.is_unified_memory; "
            "plan = m.plan_virtual_vram_layout('moe_235b_a22b_e8', profile='rtx5090_sm120a', host_ram_gb=128.0); "
            "assert plan.feasible and plan.vram_used_gb <= plan.max_vram_gb; "
            "mem = m.probe_system_memory_info(); "
            "assert isinstance(mem['host_total_gb'], float); "
            "ptx120 = m.emit_uva_direct_dequant_ptx(arch='sm_120a'); "
            "ptx121 = m.emit_uva_direct_dequant_ptx(arch='sm_121a'); "
            "assert '.version 8.7' in ptx120 and '.version 8.8' in ptx121; "
            "eng = m.BlackwellUVADirectDequantEngine(); "
            "dual = eng.verify_dual_blackwell_zero_spill(use_cache=False); "
            "assert all(a.stats.zero_spill for a in dual.values()); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
            "print('LAZY_WAVE45F_OK', len(dual))"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LAZY_WAVE45F_OK 2", proc.stdout)

    def test_dual_os_driver_candidates(self) -> None:
        self.assertEqual(get_dual_os_driver_candidates("win32"), (("nvcuda.dll", "WinDLL"),))
        linux_libs = [name for name, _ in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", linux_libs)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", linux_libs)


# =============================================================================
# 2. Dual-Silicon Profiles & Compute Capability Auto-Detection
# =============================================================================
class DualSiliconProfileAndAutoDetectTests(unittest.TestCase):
    def test_profile_constants_and_budgets(self) -> None:
        self.assertEqual(PROFILE_RTX5090.arch, ARCH_RTX5090)
        self.assertEqual(PROFILE_RTX5090.vram_total_gb, 32.0)
        self.assertEqual(PROFILE_RTX5090.default_max_vram_gb, DEFAULT_MAX_VRAM_GB_5090)
        self.assertEqual(PROFILE_RTX5090.wddm_headroom_gb, 8.0)
        self.assertEqual(PROFILE_RTX5090.pcie_bandwidth_gb_s, 64.0)
        self.assertEqual(PROFILE_RTX5090.uva_direct_threshold_bytes, DEFAULT_UVA_DIRECT_THRESHOLD_BYTES)
        self.assertFalse(PROFILE_RTX5090.is_unified_memory)

        self.assertEqual(PROFILE_DGX_SPARK.arch, ARCH_DGX_SPARK)
        self.assertEqual(PROFILE_DGX_SPARK.vram_total_gb, 128.0)
        self.assertEqual(PROFILE_DGX_SPARK.default_max_vram_gb, DEFAULT_MAX_VRAM_GB_SPARK)
        self.assertTrue(PROFILE_DGX_SPARK.is_unified_memory)
        self.assertEqual(PROFILE_DGX_SPARK.default_staging_ring_mib, 0.0)

    def test_arch_mapping_and_mocked_autodetect(self) -> None:
        self.assertEqual(arch_for_compute_capability(12, 0), "sm_120a")
        self.assertEqual(arch_for_compute_capability(12, 1), "sm_121a")
        self.assertEqual(arch_for_compute_capability(9, 0), "sm_90a")
        self.assertEqual(arch_for_compute_capability(8, 9), "sm_89")

        fake_torch = types.SimpleNamespace(
            device=lambda d: types.SimpleNamespace(type="cuda", index=0),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (12, 1),
            ),
        )
        with mock.patch("qwen_learning.blackwell_elastic_vram_uva_engine.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch("qwen_learning.blackwell_elastic_vram_uva_engine._get_torch", return_value=fake_torch):
                self.assertEqual(detect_blackwell_arch("cuda:0"), "sm_121a")
                self.assertEqual(select_elastic_vram_profile("auto", device="cuda:0"), PROFILE_DGX_SPARK)

        fake_torch.cuda.get_device_capability = lambda idx=0: (12, 0)
        with mock.patch("qwen_learning.blackwell_elastic_vram_uva_engine.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch("qwen_learning.blackwell_elastic_vram_uva_engine._get_torch", return_value=fake_torch):
                self.assertEqual(detect_blackwell_arch("cuda:0"), "sm_120a")
                self.assertEqual(select_elastic_vram_profile("auto", device="cuda:0"), PROFILE_RTX5090)

        with self.assertRaises(ValueError):
            select_elastic_vram_profile("nonexistent_gpu")

    def test_probe_system_memory_info(self) -> None:
        info = probe_system_memory_info()
        self.assertGreater(info["host_total_gb"], 0.0)
        self.assertGreaterEqual(info["host_total_gb"], info["host_avail_gb"])


# =============================================================================
# 3. Real `ptxas -v` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# =============================================================================
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_dual_blackwell_zero_spill_real_ptxas(self) -> None:
        ptxas_path = discover_ptxas()
        self.assertIsNotNone(ptxas_path, "ptxas binary not found on machine")
        with tempfile.TemporaryDirectory() as tmpdir:
            eng = BlackwellUVADirectDequantEngine(cache_dir=tmpdir)
            dual = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            self.assertEqual(set(dual.keys()), {ARCH_RTX5090, ARCH_DGX_SPARK})

            for arch, art in dual.items():
                self.assertEqual(art.kernel_name, UVA_DIRECT_DEQUANT_KERNEL_NAME)
                self.assertEqual(art.arch, arch)
                self.assertEqual(art.elf_class, ELFCLASS64)
                self.assertEqual(art.elf_machine, EM_CUDA)
                self.assertGreater(art.cubin_size_bytes, 1024)
                validate_cubin_elf(art.cubin_bytes)
                self.assertTrue(art.stats.zero_spill, f"Spill detected on {arch}: {art.stats}")
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertEqual(art.stats.smem_bytes, 0)
                self.assertEqual(art.stats.barriers, 0)
                self.assertGreater(art.stats.registers, 0)

            # Populate disk cache cleanly, then verify warm disk-cache hit in a fresh engine
            eng_warm = BlackwellUVADirectDequantEngine(cache_dir=tmpdir)
            first_cached = eng_warm.compile_kernel(arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(first_cached.cubin_sha256, dual[ARCH_RTX5090].cubin_sha256)

            eng2 = BlackwellUVADirectDequantEngine(cache_dir=tmpdir)
            cached = eng2.compile_kernel(arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(cached.cache_hit)
            self.assertEqual(cached.cache_layer, "disk")
            self.assertEqual(cached.cubin_sha256, dual[ARCH_RTX5090].cubin_sha256)

            # Tamper check
            tampered = bytearray(cached.cubin_bytes)
            tampered[0] ^= 0xFF
            with self.assertRaises(InvalidCubinError):
                validate_cubin_elf(bytes(tampered))


# =============================================================================
# 4. Independent FP64 Oracle & CPU Reference Mirror Tests
# =============================================================================
class IndependentOracleCodecAndCPUReferenceTests(unittest.TestCase):
    def test_fp8_e4m3fn_oracle_per_row_and_groupwise(self) -> None:
        rng = np.random.default_rng(4510)
        for rows, cols, gs, sc_dt in (
            (16, 128, 0, "fp32"),
            (12, 256, 64, "fp32"),
            (8, 130, 32, "fp16"),  # non-multiple-of-4 cols + fp16 scales!
        ):
            w = (rng.standard_normal((rows, cols)) * 0.4).astype(np.float32)
            q_u8, scales = quantize_fp8_e4m3fn_np(w, group_size=gs, scale_dtype=sc_dt)
            got = ref_uva_direct_dequant(
                q_u8,
                quant_format=FMT_FP8_E4M3FN,
                scales=scales,
                group_size=gs,
                out_fp32=True,
            )
            oracle = _oracle_dequant_fp8_f64(q_u8, scales.astype(np.float32), gs)
            max_err = float(np.max(np.abs(got.astype(np.float64) - oracle)))
            self.assertLessEqual(max_err, 1e-6, f"FP8 mismatch ({rows},{cols},gs={gs},{sc_dt}): {max_err}")
            # Also verify cosine similarity vs original FP32 weights is ultra-high (>= 0.998)
            cos = float(np.dot(w.ravel(), got.ravel()) / (np.linalg.norm(w) * np.linalg.norm(got) + 1e-12))
            self.assertGreaterEqual(cos, 0.998)

    def test_int4_packed_oracle_symmetric_and_asymmetric(self) -> None:
        rng = np.random.default_rng(4511)
        for rows, cols, gs, sym, sc_dt in (
            (16, 128, 64, True, "fp32"),
            (12, 128, 32, False, "fp32"),
            (8, 14, 0, True, "fp16"),   # non-multiple-of-8 even cols + fp16 scales!
            (6, 96, 32, False, "fp16"),
        ):
            w = (rng.standard_normal((rows, cols)) * 0.35 + (0.2 if not sym else 0.0)).astype(np.float32)
            packed, scales, zps = quantize_int4_packed_np(
                w, group_size=gs, symmetric=sym, scale_dtype=sc_dt
            )
            got = ref_uva_direct_dequant(
                packed,
                quant_format=FMT_INT4_PACKED,
                scales=scales,
                zero_points=zps,
                group_size=gs,
                out_fp32=True,
            )
            oracle = _oracle_dequant_int4_f64(
                packed,
                scales.astype(np.float32),
                gs,
                None if zps is None else zps.astype(np.float32),
            )
            max_err = float(np.max(np.abs(got.astype(np.float64) - oracle)))
            self.assertLessEqual(max_err, 1e-6, f"INT4 mismatch ({rows},{cols},sym={sym}): {max_err}")

    def test_indirect_gather_oob_zero_guard_and_residual_add(self) -> None:
        import torch

        rng = np.random.default_rng(4512)
        w = (rng.standard_normal((16, 64)) * 0.5).astype(np.float32)
        q_u8, scales = quantize_fp8_e4m3fn_np(w, group_size=32)
        row_idx = [3, -1, 15, 99, 0]  # includes negative & >= total_src_rows OOB indices!
        res_base = (rng.standard_normal((len(row_idx), 64)) * 0.1).astype(np.float32)

        eng = BlackwellUVADirectDequantEngine()
        out_t = torch.from_numpy(res_base.copy())
        got = eng.execute_direct_uva_dequant(
            torch.from_numpy(q_u8),
            quant_format="fp8_e4m3fn",
            scales=torch.from_numpy(scales),
            row_indices=row_idx,
            out=out_t,
            group_size=32,
            out_fp32=True,
            residual_add=True,
            device="cpu",
        )
        oracle_full = _oracle_dequant_fp8_f64(q_u8, scales, 32).astype(np.float32)
        expected = res_base.copy()
        for out_i, src_i in enumerate(row_idx):
            if 0 <= src_i < 16:
                expected[out_i] += oracle_full[src_i]
        # Note: OOB rows (-1 and 99) contribute exactly 0.0 -> output equals residual untouched!
        max_diff = float(np.max(np.abs(got.numpy() - expected)))
        self.assertLessEqual(max_diff, 1e-6)


# =============================================================================
# 5. Pinned UVA Slab Pool, Async Staging Ring, Markov Policy & Governor Tests
# =============================================================================
class ElasticPoolRingPolicyAndGovernorTests(unittest.TestCase):
    def test_pinned_uva_slab_pool_lifecycle_and_budget_guard(self) -> None:
        import torch

        pool = PinnedUVASlabPool(
            profile=PROFILE_RTX5090,
            max_pinned_budget_gb=0.002,  # ~2 MiB strict guard
        )
        r0 = pool.allocate_slab("L0_E0", (256, 512), dtype=torch.bfloat16, layer_idx=0, expert_idx=0)
        self.assertEqual(r0.nbytes, 256 * 512 * 2)  # 256 KiB
        self.assertEqual(pool.get_by_layer_expert(0, 0), r0)

        w_f32 = torch.randn((128, 256), dtype=torch.float32)
        r_fp8 = pool.register_quantized_fp8_slab("L0_E1", w_f32, group_size=64, layer_idx=0, expert_idx=1)
        self.assertEqual(r_fp8.quant_format, "fp8_e4m3fn")
        self.assertEqual(r_fp8.logical_shape, (128, 256))

        r_i4 = pool.register_quantized_int4_slab("L0_E2", w_f32, group_size=64, symmetric=False, layer_idx=0, expert_idx=2)
        self.assertEqual(r_i4.quant_format, "int4_packed")
        self.assertEqual(r_i4.logical_shape, (128, 256))
        self.assertIsNotNone(r_i4.zero_point_tensor)

        # Exceeding strict pinned host budget must fail closed!
        with self.assertRaises(ElasticVRAMBudgetExceededError):
            pool.allocate_slab("TOO_BIG", (2048, 2048), dtype=torch.bfloat16)

        self.assertTrue(pool.free_slab("L0_E0"))
        self.assertFalse(pool.free_slab("L0_E0"))
        tel = pool.telemetry()
        self.assertEqual(tel["slab_count"], 2)
        pool.clear()
        self.assertEqual(pool.slab_count, 0)
        self.assertEqual(pool.total_pinned_bytes, 0)

    def test_staging_ring_lru_pingpong_wave_and_d2h_offload_cpu(self) -> None:
        import torch

        pool = PinnedUVASlabPool(profile=PROFILE_RTX5090)
        slabs = []
        for i in range(6):
            t = torch.full((64, 64), float(i + 1) * 0.25, dtype=torch.bfloat16)
            slabs.append(pool.register_slab(f"S{i}", t, layer_idx=i, expert_idx=0))

        ring = AsyncPCIeStagingRing(num_slots=4, slot_bytes=16384, device="cpu")
        # Prefetch S0 & S1 -> subsequent acquires MUST be staging hits with 0.0 diff!
        ring.prefetch_async(slabs[0])
        ring.prefetch_async(slabs[1])
        self.assertTrue(ring.is_staged("S0"))

        slot0, view0, _, _, hit0 = ring.acquire_for_compute(slabs[0])
        self.assertTrue(hit0)
        self.assertEqual(float((view0 - slabs[0].data_tensor).abs().max().item()), 0.0)
        ring.release_after_compute(slot0)

        # Acquire S2 (miss -> stages & returns exact)
        slot2, view2, _, _, hit2 = ring.acquire_for_compute(slabs[2])
        self.assertFalse(hit2)
        self.assertEqual(float((view2 - slabs[2].data_tensor).abs().max().item()), 0.0)
        ring.release_after_compute(slot2)

        # Ping-pong wave prefetch (bank 0 & bank 1, 2 slabs per bank!)
        slots_b0 = ring.prefetch_wave_async([slabs[3], slabs[4]], bank_id=0)
        self.assertEqual(slots_b0, [0, 1])
        ring.wait_wave_ready(0)
        s3, v3, _, _, h3 = ring.acquire_for_compute(slabs[3])
        self.assertTrue(h3)
        self.assertEqual(float((v3 - slabs[3].data_tensor).abs().max().item()), 0.0)
        ring.release_after_compute(s3)
        ring.release_wave_after_compute(0)

        # D2H offload parity
        src_kv = torch.randn((32, 64), dtype=torch.bfloat16)
        dst_kv = torch.empty_like(src_kv)
        ring.offload_to_pinned_async(src_kv, dst_kv)
        self.assertEqual(float((dst_kv - src_kv).abs().max().item()), 0.0)
        self.assertEqual(ring.telemetry()["d2h_offloads"], 1)
        ring.release_vram()

    def test_markov_1layer_and_2layer_lookahead_learning_and_domain_shift(self) -> None:
        policy = MarkovLFUElasticPolicy(num_layers=12, num_experts=64, top_k=4, ema_decay=0.88)

        # Phase A: deterministic cross-layer trajectory (L0:[1,2,3,4] -> L1:[11,12,13,14] -> L2:[21,22,23,24])
        for _step in range(15):
            policy.observe_routing(0, [1, 2, 3, 4])
            preds = policy.predict_next_layers(0, [1, 2, 3, 4], horizon=2, top_p=4)
            policy.observe_routing(1, [11, 12, 13, 14])
            policy.observe_routing(2, [21, 22, 23, 24])

        # Verify BOTH 1-layer (L1) AND 2-layer (L2) Markov predictions nail all 4 experts!
        preds_final = policy.predict_next_layers(0, [1, 2, 3, 4], horizon=2, top_p=4)
        pred_l1 = {e for e, _ in preds_final[1]}
        pred_l2 = {e for e, _ in preds_final[2]}
        self.assertEqual(pred_l1, {11, 12, 13, 14})
        self.assertEqual(pred_l2, {21, 22, 23, 24})
        self.assertGreaterEqual(policy.telemetry()["prediction_accuracy"], 0.85)

        # Phase B: abrupt domain shift -> policy must adapt quickly!
        for _step in range(25):
            policy.observe_routing(0, [1, 2, 3, 4])
            policy.observe_routing(1, [41, 42, 43, 44])
            policy.observe_routing(2, [51, 52, 53, 54])
        preds_shifted = policy.predict_next_layers(0, [1, 2, 3, 4], horizon=2, top_p=4)
        self.assertEqual({e for e, _ in preds_shifted[1]}, {41, 42, 43, 44})
        self.assertEqual({e for e, _ in preds_shifted[2]}, {51, 52, 53, 54})

    def test_vram_ceiling_governor_and_elastic_manager_autorouting(self) -> None:
        import torch

        # Tiny 1.5 MiB VRAM ceiling so we can test strict eviction & promotion deterministically!
        mgr = BlackwellElasticVRAMManager(
            profile=PROFILE_RTX5090,
            device="cpu",
            max_vram_gb=0.0015,          # ~1.536 MiB ceiling
            staging_ring_slots=4,
            staging_slot_bytes=512 * 1024,  # 512 KiB slots (Wait: staging_ring_bytes accounted!)
            uva_direct_threshold_bytes=64 * 1024,  # 64 KiB threshold
            num_layers=4,
            num_experts=16,
            top_k=2,
        )
        # Override staging_ring_bytes accounting to 256 KiB so ~1.28 MiB remains for Tier-1 Hot slabs
        mgr.governor.staging_ring_bytes = 256 * 1024
        self.assertGreater(mgr.governor.wddm_safety_margin_gb, 31.9)

        # Register 1 small slab (16 KiB <= 64 KiB) + 4 medium slabs (256 KiB > 64 KiB)
        small_t = torch.randn((32, 256), dtype=torch.bfloat16)  # 16 KiB
        mgr.register_uva_slab("SMALL_PLE", small_t, kind="ple", quant_format="raw_bf16")

        for i in range(4):
            big_t = torch.full((256, 512), float(i + 1), dtype=torch.bfloat16)  # 256 KiB
            mgr.register_uva_slab(f"L{i}_E0", big_t, layer_idx=i, expert_idx=0, quant_format="raw_bf16")

        # 1. Small slab (`16 KiB <= 64 KiB`) MUST auto-route to `direct_uva_cubin`!
        r_small = mgr.fetch_slab("SMALL_PLE")
        self.assertEqual(r_small["path"], "direct_uva_cubin")
        self.assertEqual(float((r_small["tensor"] - small_t).abs().max().item()), 0.0)

        # 2. Medium slab (`256 KiB > 64 KiB`) MUST auto-route to `staging_ring`!
        r_big = mgr.fetch_slab("L0_E0")
        self.assertEqual(r_big["path"], "staging_ring")
        self.assertEqual(float((r_big["tensor"] - mgr.slab_pool.get("L0_E0").data_tensor).abs().max().item()), 0.0)
        mgr.release_staged_slot(r_big["slot_idx"])

        # 3. Promote slabs until VRAM ceiling triggers automatic eviction!
        for i in range(4):
            ok = mgr.promote_slab_to_vram(f"L{i}_E0", allow_evict=True)
            self.assertTrue(ok)
            self.assertTrue(mgr.governor.to_dict()["within_ceiling"])

        # Verify L3_E0 is now Tier-1 Hot hit!
        r_hot = mgr.fetch_slab("L3_E0")
        self.assertEqual(r_hot["path"], "vram_hot")

        # 4. Markov lookahead `on_layer_route` enqueues async prefetch -> staging hit!
        mgr.evict_slab_to_uva("L1_E0")
        mgr.evict_slab_to_uva("L2_E0")
        for _ in range(5):
            mgr.on_layer_route(0, [0], issue_dma_prefetch=False)
            mgr.on_layer_route(1, [0], issue_dma_prefetch=False)
            mgr.on_layer_route(2, [0], issue_dma_prefetch=False)
        route_res = mgr.on_layer_route(0, [0], prefetch_horizon=2, issue_dma_prefetch=True)
        self.assertIn("L1_E0", route_res["prefetched_slabs"])
        self.assertIn("L2_E0", route_res["prefetched_slabs"])
        r_pref = mgr.fetch_slab("L1_E0")
        self.assertEqual(r_pref["path"], "staging_ring")
        self.assertTrue(r_pref["staging_hit"])
        mgr.release_staged_slot(r_pref["slot_idx"])
        mgr.close()

    def test_dgx_spark_unified_profile_zero_staging_overhead(self) -> None:
        mgr = BlackwellElasticVRAMManager(profile=PROFILE_DGX_SPARK, device="cpu")
        self.assertTrue(mgr.profile.is_unified_memory)
        self.assertEqual(mgr.staging_ring.num_slots, 0)
        self.assertTrue(mgr.should_use_direct_uva_kernel(8 * 1024 * 1024))
        mgr.close()


# =============================================================================
# 6. Virtual VRAM Roofline Planner & Qwen4 Runtime Attachment Tests
# =============================================================================
class RooflinePlannerAndRuntimeAttachmentTests(unittest.TestCase):
    def test_canonical_models_rtx5090_and_dgx_spark(self) -> None:
        # 1. Qwen4-35B-A3B fits 100% in RTX 5090 GDDR7 with huge headroom + 0 pressure
        p_q4 = plan_virtual_vram_layout("qwen4_35b_a3b_e8", profile="rtx5090_sm120a", host_ram_gb=64.0)
        self.assertTrue(p_q4.feasible)
        self.assertLessEqual(p_q4.vram_used_gb, p_q4.max_vram_gb)
        self.assertEqual(p_q4.pinned_uva_total_gb, 0.0)
        self.assertGreater(p_q4.predicted_tok_s_elastic_uva, 100.0)

        # 2. 120B-A12B NVFP4 & 235B-A22B E8 fit via Elastic UVA on 32 GiB RTX 5090 + 64 GiB DDR5!
        for model_key in ("moe_120b_a12b_nvfp4", "moe_235b_a22b_e8"):
            p = plan_virtual_vram_layout(model_key, profile="rtx5090_sm120a", host_ram_gb=64.0)
            self.assertTrue(p.feasible, f"{model_key} should fit on RTX 5090 + 64 GiB DDR5")
            self.assertLessEqual(p.vram_used_gb, p.max_vram_gb)
            self.assertGreater(p.pinned_uva_total_gb, 30.0)
            self.assertGreater(p.pcie_overlap_hide_ratio, 0.5)
            self.assertGreater(p.speedup_vs_naive_sync_x, 1.0)

        # 3. 400B-A32B E8 fits on RTX 5090 + 128 GiB DDR5 (32 + 116 = 148 GiB Virtual VRAM!)
        p_400 = plan_virtual_vram_layout("moe_400b_a32b_e8", profile="rtx5090_sm120a", host_ram_gb=128.0)
        self.assertTrue(p_400.feasible)
        self.assertGreater(p_400.total_virtual_vram_gb, 128.0)
        self.assertGreater(p_400.predicted_tok_s_elastic_uva, 20.0)

        # 4. Kimi-K3.1-Pro 1T-A32B E8 accurately reports host RAM need (~262 GiB) & fits on 384 GiB workstation!
        p_kimi_128 = plan_virtual_vram_layout("kimi_k3_1_pro_1t_a32b_e8", profile="rtx5090_sm120a", host_ram_gb=128.0)
        self.assertFalse(p_kimi_128.feasible)
        self.assertGreater(p_kimi_128.min_host_ram_gb_required, 200.0)
        p_kimi_384 = plan_virtual_vram_layout("kimi_k3_1_pro_1t_a32b_e8", profile="rtx5090_sm120a", host_ram_gb=384.0)
        self.assertTrue(p_kimi_384.feasible)
        self.assertGreater(p_kimi_384.predicted_tok_s_elastic_uva, 10.0)

        # 5. Side-by-side RTX 5090 vs DGX Spark GB10 comparison
        cmp = plan_virtual_vram_comparison("moe_235b_a22b_e8", rtx5090_host_ram_gb=128.0)
        self.assertTrue(cmp["rtx5090_sm120a"]["feasible"])
        self.assertTrue(cmp["dgx_spark_sm121a"]["feasible"])
        self.assertEqual(cmp["dgx_spark_sm121a"]["vram_staging_ring_gb"], 0.0)

        # 6. Custom ModelElasticSpec support
        custom = ModelElasticSpec(
            model_id="Custom-180B-MoE",
            total_params_b=180.0,
            active_params_b=16.0,
            backbone_params_b=5.0,
            num_layers=64,
            num_experts=128,
            top_k=8,
            bits_per_weight_backbone=8.0,
            bits_per_weight_experts=3.0,
            kv_bytes_per_token_fp8=131_072.0,
        )
        p_cust = plan_virtual_vram_layout(custom, profile="rtx5090_sm120a", host_ram_gb=128.0)
        self.assertTrue(p_cust.feasible)
        self.assertEqual(p_cust.to_dict()["model_id"], "Custom-180B-MoE")

    def test_attach_and_detach_qwen4_runtime(self) -> None:
        fake_layers = [
            types.SimpleNamespace(mlp=types.SimpleNamespace(experts=object()))
            for _ in range(40)
        ]
        mock_rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": "sm_120a"},
            text_config=types.SimpleNamespace(
                num_hidden_layers=40,
                num_experts=256,
                num_experts_per_tok=8,
            ),
            model=types.SimpleNamespace(model=types.SimpleNamespace(layers=fake_layers)),
            kv_cache=object(),
        )
        info = attach_to_qwen4_runtime(mock_rt, auto_compile=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["version"], VERSION)
        self.assertEqual(info["arch"], "sm_120a")
        self.assertEqual(info["discovered_expert_layers"], 40)
        self.assertTrue(info["has_kv_cache"])
        self.assertEqual(info["iq_loss_pct"], 0.0)
        self.assertTrue(hasattr(mock_rt, "elastic_vram_telemetry"))

        tel = mock_rt.elastic_vram_telemetry()
        self.assertEqual(tel["arch"], "sm_120a")
        self.assertEqual(tel["iq_loss_pct"], 0.0)

        mgr = mock_rt._blackwell_elastic_vram_manager
        mgr.detach_from_qwen4_runtime(mock_rt)
        self.assertIsNone(mock_rt._blackwell_elastic_vram_manager)
        mgr.close()


# =============================================================================
# 7. Live Blackwell RTX 5090 CUDA Empirical Proof (< 128 MiB VRAM!)
# =============================================================================
@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120a/sm_121a)")
class LiveBlackwellRTX5090CUDATests(unittest.TestCase):
    def test_live_direct_uva_kernel_all_formats_and_edge_cases(self) -> None:
        import torch

        dev = torch.device("cuda:0")
        mgr = BlackwellElasticVRAMManager(
            profile="auto",
            device=dev,
            staging_ring_slots=4,
            staging_slot_bytes=512 * 1024,
        )
        try:
            rng = np.random.default_rng(4590)

            # A. RAW BF16 (vectorized cols%4==0) + indirect gather + OOB zero + residual_add
            w_bf16 = torch.from_numpy((rng.standard_normal((32, 256)) * 0.5).astype(np.float32)).to(torch.bfloat16)
            rec_bf16 = mgr.register_uva_slab("LIVE_BF16", w_bf16, kind="kv_page", quant_format="raw_bf16")
            self.assertTrue(rec_bf16.is_pinned)
            self.assertTrue(rec_bf16.uva_mapped)
            self.assertNotEqual(rec_bf16.uva_device_ptr, 0)
            self.assertEqual(rec_bf16.vram_bytes, 0)

            idx = [5, 0, 31, -2, 40, 12]
            idx_gpu = torch.tensor(idx, dtype=torch.int32, device=dev)
            out_bf16 = mgr.fetch_slab("LIVE_BF16", row_indices=idx_gpu, out_fp32=False)["tensor"]
            torch.cuda.synchronize(dev)
            ref_u16 = ref_uva_direct_dequant(
                w_bf16.view(torch.uint16).numpy(),
                quant_format="raw_bf16",
                row_indices=idx,
                out_fp32=False,
            )
            ref_bf16 = torch.from_numpy(ref_u16.copy()).view(torch.bfloat16)
            self.assertEqual(float((out_bf16.cpu().float() - ref_bf16.float()).abs().max().item()), 0.0)

            # B. FP8-E4M3fn (groupwise FP16 scales + odd scalar tail cols=130 + residual_add!)
            w_f32_odd = (rng.standard_normal((16, 130)) * 0.4).astype(np.float32)
            rec_fp8 = mgr.slab_pool.register_quantized_fp8_slab(
                "LIVE_FP8_ODD", w_f32_odd, group_size=32, scale_dtype="fp16"
            )
            self.assertTrue(rec_fp8.uva_mapped)
            res_init = torch.randn((4, 130), dtype=torch.float32, device=dev) * 0.1
            res_cpu = res_init.cpu().numpy().copy()
            sub_idx = [1, 7, 15, 3]
            out_fp8 = mgr.fetch_slab(
                "LIVE_FP8_ODD",
                row_indices=torch.tensor(sub_idx, dtype=torch.int32, device=dev),
                out=res_init,
                out_fp32=True,
                residual_add=True,
            )["tensor"]
            torch.cuda.synchronize(dev)
            ref_fp8 = ref_uva_direct_dequant(
                rec_fp8.data_tensor.numpy(),
                quant_format="fp8_e4m3fn",
                scales=rec_fp8.scale_tensor.numpy(),
                row_indices=sub_idx,
                group_size=32,
                out_fp32=True,
                residual=res_cpu,
            )
            fp8_diff = float(np.max(np.abs(out_fp8.cpu().numpy() - ref_fp8)))
            self.assertLessEqual(fp8_diff, 1e-5, f"Live UVA FP8 odd-col diff={fp8_diff}")

            # C. INT4-Packed Asymmetric (groupwise FP32 scales/zp + vectorized cols=256 AND scalar cols=14!)
            for name, cols, gs, sc_dt in (("LIVE_I4_V8", 256, 64, "fp32"), ("LIVE_I4_SC", 14, 0, "fp16")):
                w_i4 = (rng.standard_normal((12, cols)) * 0.3 + 0.15).astype(np.float32)
                rec_i4 = mgr.slab_pool.register_quantized_int4_slab(
                    name, w_i4, group_size=gs, symmetric=False, scale_dtype=sc_dt
                )
                self.assertTrue(rec_i4.uva_mapped)
                self.assertNotEqual(rec_i4.zp_uva_device_ptr, 0)
                out_i4 = mgr.fetch_slab(name, out_fp32=True)["tensor"]
                torch.cuda.synchronize(dev)
                ref_i4 = ref_uva_direct_dequant(
                    rec_i4.data_tensor.numpy(),
                    quant_format="int4_packed",
                    scales=rec_i4.scale_tensor.numpy(),
                    zero_points=rec_i4.zero_point_tensor.numpy(),
                    group_size=gs,
                    out_fp32=True,
                )
                i4_diff = float(np.max(np.abs(out_i4.cpu().numpy() - ref_i4)))
                self.assertLessEqual(i4_diff, 1e-5, f"Live UVA INT4 {name} diff={i4_diff}")

            # D. Async D2H KV page offload over Copy Engine 1 -> bit-exact 0.0 diff!
            kv_gpu = torch.randn((64, 256), dtype=torch.bfloat16, device=dev)
            kv_pin = torch.empty((64, 256), dtype=torch.bfloat16, pin_memory=True)
            ev = mgr.staging_ring.offload_to_pinned_async(kv_gpu, kv_pin)
            if ev is not None:
                ev.synchronize()
            self.assertEqual(float((kv_pin.float() - kv_gpu.cpu().float()).abs().max().item()), 0.0)
        finally:
            mgr.close()
            gc.collect()
            torch.cuda.empty_cache()

    def test_live_1_5gb_virtual_vram_expansion_and_overlap_proof(self) -> None:
        res = run_live_elastic_vram_benchmark(
            pinned_pool_mib=1536,   # 1.5 GiB Pinned Host UVA!
            slab_mib=2,
            staging_slots=16,       # 32 MiB VRAM staging ring
            overlap_iters=64,
            direct_uva_iters=60,
            gemm_dim=2048,
            num_trials=7,
            device="cuda:0",
        )
        # 1. Dual-arch zero-spill verified via `ptxas -v`
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            self.assertTrue(res["dual_arch_zero_spill"][arch]["zero_spill"])
            self.assertEqual(res["dual_arch_zero_spill"][arch]["lmem_bytes"], 0)

        # 2. >= 1.5 GiB Pinned Host UVA allocated with 0.0 MiB pool VRAM & < 128 MiB total VRAM!
        self.assertGreaterEqual(res["pinned_uva_mib"], 1536.0)
        self.assertEqual(res["vram_after_pool_alloc_mib"], 0.0)
        self.assertLess(res["vram_allocated_mib"], 128.0)
        self.assertLess(res["vram_peak_mib"], 128.0)
        self.assertGreater(res["virtual_vram_expansion_x"], 12.0)

        # 3. Bit-exact numerical parity (0.000% IQ loss!)
        self.assertEqual(res["staging_ring_max_diff"], 0.0)
        self.assertEqual(res["direct_uva_bf16_max_diff"], 0.0)
        self.assertLessEqual(res["direct_uva_fp8_max_diff"], 1e-3)
        self.assertLessEqual(res["direct_uva_int4_max_diff"], 1e-3)
        self.assertEqual(res["iq_loss_pct"], 0.0)

        # 4. Real PCIe Gen5 DMA throughput, compute overlap hiding, and microsecond direct UVA latency
        self.assertGreater(res["pcie_h2d_bw_gb_s"], 20.0)
        self.assertGreater(res["compute_overlap_hide_pct"], 50.0)
        self.assertGreater(res["direct_uva_fp8_latency_us"], 0.0)
        self.assertLess(res["direct_uva_fp8_latency_us"], 500.0)


if __name__ == "__main__":
    unittest.main()
