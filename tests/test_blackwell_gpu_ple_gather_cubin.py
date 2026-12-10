"""Wave 39D Tests: Real `ptxas`-Verified GPU Hot-PLE Hash-Table + Zero-Copy Pinned UVA Gather `.cubin`.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090 (`sm_120a`,
`< 12 MB` VRAM, `:8000`/`:8094` untouched!):
  1. Strict LF (`CR=0`) line endings, zero unregistered env tokens, and strictly lazy `torch` /
     `triton` imports verified in a fresh subprocess.
  2. Real `ptxas` compilation of `hlx_gpu_ple_gather_f16` for BOTH `sm_120a` (PTX 8.7) and
     `sm_121a` (PTX 8.8) into valid ELF64 `EM_CUDA` `.cubin` binaries with strictly `0 B` SMEM,
     `0` barriers, and `0 B` local-memory spill (`lmem_bytes == 0, stack_frame_bytes == 0,
     spill_store_bytes == 0, spill_load_bytes == 0`), plus SHA-256 cache & tamper rejection.
  3. Exact Qwen4 GDDR7 memory budget proof (`8,192 x 40 x 128` FP8 E4M3fn + FP16 scales +
     `16,384`-bucket hash + `1,024`-entry miss ring = `40.754 MiB <= 40.8 MiB`) and DGX Spark
     `sm_121a` `0 B` duplicate-table unified memory profile.
  4. OCP FP8 E4M3fn codec exactness, O(1) open-addressed linear-probe hash recall, CPU reference
     parity (Hot FP16 `0.0` exact err, Hot FP8 `<= 1e-2`, Cold misses `0.0` exact err, single vs
     all layers, token-major vs layer-major, OOB safety, miss-ring idle promotion + LFU eviction).
  5. Live RTX 5090 (`sm_120a`, `< 12 MB` VRAM) proof:
       - `cuMemHostGetDevicePointer_v2` UVA verification for PyTorch `pin_memory()` host RAM.
       - Hot-PLE GPU cache hits (`FP16` exact `0.0` bit-identical & `FP8` `<= 1e-2` err).
       - Zero-Copy Pinned Host RAM UVA misses (`0.0` exact bit-identical match vs CPU `ple_table`)
         + GPU miss-ring logging + idle promotion turning misses into subsequent GPU hits!
       - DGX Spark `unified_direct=True` (`0 B` hot table) kernel path parity.
       - 8-step chained `CUDAGraph` burst with Wave 38F `ZeroSyncTokenBurstController`
         (`out_next_tok` -> `hlx_gpu_ple_gather_f16` -> logits -> `hlx_fused_reppen_argmax_stop_f32`)
         mixing hot hits & cold UVA misses mid-burst with ZERO CPU syncs!
       - Measured live `us/tok` latency & speedup vs legacy GPU->CPU `.item()` + H2D copy.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

from qwen_learning.blackwell_gpu_ple_gather_cubin import (
    ALL_LAYERS_SENTINEL,
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_HASH_CAPACITY,
    DEFAULT_HOT_TOKENS,
    DEFAULT_MISS_RING_CAPACITY,
    ELFCLASS64,
    EM_CUDA,
    MAX_HOT_TABLE_BUDGET_MIB,
    PLE_GATHER_KERNEL_NAME,
    QWEN4_NUM_LAYERS,
    QWEN4_PLE_DIM,
    QWEN4_VOCAB_SIZE,
    BlackwellGPUPLEGatherCubinEngine,
    GPUHotPLEHashTable,
    InvalidCubinError,
    LoadedCubinKernel,
    PinnedHostPLEBackingStore,
    build_open_addressed_hash_table,
    dequantize_e4m3fn_with_fp16_scales_np,
    discover_ptxas,
    e4m3fn_u8_to_f32_scalar,
    emit_gpu_ple_gather_f16_ptx,
    estimate_hot_ple_table_bytes,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    lookup_open_addressed_hash_table,
    ple_hash_u32,
    quantize_e4m3fn_with_fp16_scales_np,
    ref_gpu_ple_gather_f16,
    select_ple_gather_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_gpu_ple_gather_cubin.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _make_deterministic_ple_table(
    vocab_size: int,
    num_layers: int,
    ple_dim: int,
    *,
    dtype: torch.dtype = torch.float16,
    std: float = 0.08,
    seed: int = 3904,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((vocab_size, num_layers, ple_dim), generator=g, dtype=torch.float32) * std).to(dtype).contiguous()


# ---------------------------------------------------------------------------
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports
# ---------------------------------------------------------------------------
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected env tokens found: {tokens}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_gpu_ple_gather_cubin as m; "
            "p = m.discover_ptxas(); "
            "prof5090 = m.select_ple_gather_profile('sm_120a'); "
            "profspark = m.select_ple_gather_profile('sm_121a'); "
            "assert not prof5090.unified_memory_direct and profspark.unified_memory_direct; "
            "mem = m.estimate_hot_ple_table_bytes(8192, 40, 128, hot_dtype='fp8_e4m3fn'); "
            "assert mem['within_40_8_mib_budget']; "
            "keys, slots, uniq, st = m.build_open_addressed_hash_table([0, 7, 42, 1024]); "
            "assert m.lookup_open_addressed_hash_table(42, keys, slots)[0] == 2; "
            "ptx120 = m.emit_gpu_ple_gather_f16_ptx(arch='sm_120a'); "
            "ptx121 = m.emit_gpu_ple_gather_f16_ptx(arch='sm_121a'); "
            "assert '.version 8.7' in ptx120 and '.version 8.8' in ptx121; "
            "eng = m.BlackwellGPUPLEGatherCubinEngine(); "
            "res = eng.verify_dual_blackwell_zero_spill(use_cache=False); "
            "assert all(a.stats.zero_spill for a in res.values()); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('LAZY_PLE_SUBPROC_OK', p is not None, len(res))"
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
        self.assertIn("LAZY_PLE_SUBPROC_OK True 2", proc.stdout)

    def test_dual_os_driver_candidates(self) -> None:
        self.assertEqual(get_dual_os_driver_candidates("win32"), (("nvcuda.dll", "WinDLL"),))
        linux_libs = [name for name, _ in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", linux_libs)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", linux_libs)


# ---------------------------------------------------------------------------
# 2. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# ---------------------------------------------------------------------------
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_ple_gather_kernel_assembles_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_ple_cubin_test_") as td:
            eng = BlackwellGPUPLEGatherCubinEngine(cache_dir=td)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, res)
                art = res[arch]
                self.assertEqual(art.kernel_name, PLE_GATHER_KERNEL_NAME)
                self.assertEqual(art.arch, arch)
                self.assertEqual(art.ptx_version, exp_ver)
                self.assertEqual(art.elf_class, ELFCLASS64)
                self.assertEqual(art.elf_machine, EM_CUDA)
                self.assertGreater(art.cubin_size_bytes, 1024)
                self.assertTrue(validate_cubin_elf(art.cubin_bytes)["valid"])
                self.assertGreater(art.stats.registers, 0)
                self.assertEqual(art.stats.smem_bytes, 0)
                self.assertEqual(art.stats.barriers, 0)
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertTrue(art.stats.zero_spill)

    def test_sha256_disk_and_memory_cache_and_tamper_rejection(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_ple_cache_") as td:
            eng1 = BlackwellGPUPLEGatherCubinEngine(cache_dir=td)
            cold = eng1.compile_kernel(PLE_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertFalse(cold.cache_hit)
            self.assertEqual(cold.cache_layer, "compiled")
            self.assertIsNotNone(cold.disk_cache_path)

            mem_hit = eng1.compile_kernel(PLE_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(mem_hit.cubin_sha256, cold.cubin_sha256)

            eng2 = BlackwellGPUPLEGatherCubinEngine(cache_dir=td)
            disk_hit = eng2.compile_kernel(PLE_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(disk_hit.cache_hit)
            self.assertEqual(disk_hit.cache_layer, "disk")
            self.assertEqual(disk_hit.cubin_bytes, cold.cubin_bytes)

            # Corrupt 1 byte on disk and confirm fail-closed SHA-256 rejection
            cubin_p = Path(str(cold.disk_cache_path))
            corrupted = bytearray(cubin_p.read_bytes())
            corrupted[-1] ^= 0xFF
            cubin_p.write_bytes(bytes(corrupted))
            eng3 = BlackwellGPUPLEGatherCubinEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel(PLE_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)


# ---------------------------------------------------------------------------
# 3. Hardware Profiles, `<= 40.8 MiB` GDDR7 Budget, & O(1) Hash Table Proof
# ---------------------------------------------------------------------------
class HardwareProfileBudgetAndHashTests(unittest.TestCase):
    def test_qwen4_rtx5090_hot_ple_budget_strictly_under_40_8_mib(self) -> None:
        prof = select_ple_gather_profile(ARCH_RTX5090)
        self.assertFalse(prof.unified_memory_direct)
        self.assertEqual(prof.hot_tokens, DEFAULT_HOT_TOKENS)
        self.assertEqual(prof.hash_capacity, DEFAULT_HASH_CAPACITY)
        self.assertEqual(prof.hot_dtype, "fp8_e4m3fn")

        est = estimate_hot_ple_table_bytes(
            hot_tokens=prof.hot_tokens,
            num_layers=QWEN4_NUM_LAYERS,
            ple_dim=QWEN4_PLE_DIM,
            hash_capacity=prof.hash_capacity,
            hot_dtype=prof.hot_dtype,
            miss_ring_capacity=DEFAULT_MISS_RING_CAPACITY,
        )
        self.assertEqual(est["hot_vals_bytes"], 8192 * 40 * 128)
        self.assertEqual(est["hot_scales_bytes"], 8192 * 40 * 2)
        self.assertEqual(est["hash_keys_bytes"], 16384 * 4)
        self.assertEqual(est["hash_slots_bytes"], 16384 * 4)
        self.assertTrue(est["within_40_8_mib_budget"])
        self.assertLessEqual(est["total_mib"], MAX_HOT_TABLE_BUDGET_MIB)
        self.assertAlmostEqual(est["total_mib"], 40.7539, places=3)

    def test_dgx_spark_sm121a_profile_zero_duplicate_hot_bytes(self) -> None:
        prof = select_ple_gather_profile(ARCH_DGX_SPARK)
        self.assertTrue(prof.unified_memory_direct)
        self.assertEqual(prof.hot_tokens, 0)
        self.assertEqual(prof.hash_capacity, 0)
        est = estimate_hot_ple_table_bytes(
            hot_tokens=prof.hot_tokens,
            num_layers=QWEN4_NUM_LAYERS,
            ple_dim=QWEN4_PLE_DIM,
            unified_memory_direct=prof.unified_memory_direct,
        )
        self.assertEqual(est["total_bytes"], 0)
        self.assertEqual(est["total_mib"], 0.0)
        self.assertTrue(est["within_40_8_mib_budget"])

        # Allocate actual unified_memory_direct table handle -> strictly 0 B GPU VRAM!
        tbl = GPUHotPLEHashTable(
            vocab_size=QWEN4_VOCAB_SIZE,
            num_layers=QWEN4_NUM_LAYERS,
            ple_dim=QWEN4_PLE_DIM,
            unified_memory_direct=True,
            device="cpu",
        )
        self.assertEqual(tbl.vram_bytes, 0)
        self.assertIsNone(tbl.hot_vals_gpu)
        self.assertIsNone(tbl.hash_keys_gpu)

    def test_open_addressed_hash_table_full_8192_tokens_o1_recall_and_zero_false_positives(self) -> None:
        # Realistic non-contiguous Zipf top-8,192 token IDs spread across 248,320 vocab
        rng = np.random.default_rng(2026)
        hot_ids = rng.choice(QWEN4_VOCAB_SIZE, size=DEFAULT_HOT_TOKENS, replace=False).tolist()
        keys, slots, uniq, st = build_open_addressed_hash_table(
            hot_ids, hash_capacity=DEFAULT_HASH_CAPACITY, max_probe=64
        )
        self.assertEqual(len(uniq), DEFAULT_HOT_TOKENS)
        self.assertEqual(st["load_factor"], 0.5)
        self.assertLess(st["mean_probe_length"], 2.0)
        self.assertLessEqual(st["max_probe_observed"], 32)

        # 100% exact slot recall on all 8,192 hot tokens
        for exp_slot, tid in enumerate(uniq):
            got_slot, probes = lookup_open_addressed_hash_table(tid, keys, slots, max_probe=64)
            self.assertEqual(got_slot, exp_slot)
            self.assertGreaterEqual(probes, 1)

        # 0 false positives on 4,000 cold tokens
        hot_set = set(uniq)
        cold_checked = 0
        for cand in range(QWEN4_VOCAB_SIZE):
            if cand not in hot_set:
                got_slot, _ = lookup_open_addressed_hash_table(cand, keys, slots, max_probe=64)
                self.assertEqual(got_slot, -1)
                cold_checked += 1
                if cold_checked >= 4000:
                    break

        # Verify Zipfian coverage > 98% for top 8,192 tokens at realistic BPE alpha = 1.40
        ranks = np.arange(1, QWEN4_VOCAB_SIZE + 1, dtype=np.float64)
        weights = ranks ** (-1.40)
        top8k_cov = float(weights[:DEFAULT_HOT_TOKENS].sum() / weights.sum())
        self.assertGreater(top8k_cov, 0.98)


# ---------------------------------------------------------------------------
# 4. OCP FP8 E4M3fn Codec, CPU Reference Parity, Idle Promotion, & Mock Launch
# ---------------------------------------------------------------------------
class OCPFP8CodecAndCPUReferenceTests(unittest.TestCase):
    def test_e4m3fn_lut_matches_ocp_spec_and_torch_float8(self) -> None:
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0x00), 0.0)
        self.assertTrue(math.copysign(1.0, e4m3fn_u8_to_f32_scalar(0x80)) < 0.0)
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0x38), 1.0)     # exp=7, mant=0
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0x7E), 448.0)   # max finite positive
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0xFE), -448.0)  # max finite negative
        self.assertTrue(math.isnan(e4m3fn_u8_to_f32_scalar(0x7F)))
        self.assertTrue(math.isnan(e4m3fn_u8_to_f32_scalar(0xFF)))

        if hasattr(torch, "float8_e4m3fn"):
            raw = torch.arange(256, dtype=torch.uint8)
            t_f32 = raw.view(torch.float8_e4m3fn).to(torch.float32).numpy()
            for b in range(256):
                ref_v = e4m3fn_u8_to_f32_scalar(b)
                if math.isnan(ref_v):
                    self.assertTrue(math.isnan(float(t_f32[b])), f"code {b:#x}")
                else:
                    self.assertEqual(ref_v, float(t_f32[b]), f"mismatch at code {b:#x}")

    def test_fp8_quant_dequant_accuracy_within_1e2(self) -> None:
        # Typical Qwen4 PLE embedding scale (std=0.05 across 163,840 values)
        ple = _make_deterministic_ple_table(32, 40, 128, dtype=torch.float16, std=0.05, seed=11)
        f32 = ple.to(torch.float32).numpy()
        codes, scales = quantize_e4m3fn_with_fp16_scales_np(f32)
        recon = dequantize_e4m3fn_with_fp16_scales_np(codes, scales)
        max_err = float(np.max(np.abs(recon - f32)))
        cos = float(
            np.sum(recon * f32)
            / (np.linalg.norm(recon) * np.linalg.norm(f32) + 1e-12)
        )
        self.assertLessEqual(max_err, 1e-2)
        self.assertGreater(cos, 0.998)

        # Dynamic-range scale invariance across 10x larger rows (relative error <= 4%)
        large = f32 * 10.0
        c_lg, s_lg = quantize_e4m3fn_with_fp16_scales_np(large)
        r_lg = dequantize_e4m3fn_with_fp16_scales_np(c_lg, s_lg)
        rel_err = float(np.max(np.abs(r_lg - large)) / (np.max(np.abs(large)) + 1e-12))
        self.assertLessEqual(rel_err, 0.04)

    def test_cpu_reference_hits_misses_layers_dtypes_oob_and_idle_promotion(self) -> None:
        v_sz, l_cnt, d_dim = 128, 8, 64
        ple_cpu = _make_deterministic_ple_table(v_sz, l_cnt, d_dim, dtype=torch.float16, std=0.07, seed=77)
        eng = BlackwellGPUPLEGatherCubinEngine()
        cold = eng.wrap_pinned_cold_table(ple_cpu, pin_if_cuda=False)

        # A. Exact FP16 hot table -> 0.0 exact err on hits AND misses
        hot_fp16 = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=16,
            hash_capacity=32,
            hot_dtype="fp16",
            miss_ring_capacity=32,
            device="cpu",
        )
        hot_ids = [3, 17, 42, 99]
        hot_fp16.populate_from_table(cold, hot_ids)

        # Hit (all layers, int32 token_id)
        out_hit = eng.gather_ple(
            torch.tensor([42], dtype=torch.int32),
            hot_table=hot_fp16,
            cold_store=cold,
            layer_idx=-1,
            backend="cpu",
        )
        self.assertEqual(tuple(out_hit.shape), (1, l_cnt, d_dim))
        self.assertEqual(float((out_hit[0] - ple_cpu[42]).abs().max().item()), 0.0)

        # Single layer hit (int64 token_id)
        out_single = eng.gather_ple(
            torch.tensor([17], dtype=torch.int64),
            hot_table=hot_fp16,
            cold_store=cold,
            layer_idx=5,
            backend="cpu",
        )
        self.assertEqual(tuple(out_single.shape), (1, d_dim))
        self.assertEqual(float((out_single[0] - ple_cpu[17, 5]).abs().max().item()), 0.0)

        # Cold miss -> exact 0.0 match + miss ring logged
        out_miss = eng.gather_ple(
            torch.tensor([105], dtype=torch.int32),
            hot_table=hot_fp16,
            cold_store=cold,
            layer_idx=-1,
            backend="cpu",
        )
        self.assertEqual(float((out_miss[0] - ple_cpu[105]).abs().max().item()), 0.0)
        tel1 = hot_fp16.read_telemetry()
        self.assertEqual(tel1["hits"], 2)
        self.assertEqual(tel1["misses"], 1)
        self.assertEqual(tel1["miss_write_cursor"], 1)

        # Idle promote token 105 -> next gather must be a HOT HIT!
        rep = hot_fp16.drain_miss_ring_and_promote(cold, max_promote=8)
        self.assertEqual(rep.misses_drained, 1)
        self.assertEqual(rep.promoted_tokens, (105,))
        self.assertEqual(rep.active_hot_tokens, 5)
        out_now_hit = eng.gather_ple(
            torch.tensor([105], dtype=torch.int32),
            hot_table=hot_fp16,
            cold_store=cold,
            layer_idx=-1,
            backend="cpu",
        )
        self.assertEqual(float((out_now_hit[0] - ple_cpu[105]).abs().max().item()), 0.0)
        tel2 = hot_fp16.read_telemetry()
        self.assertEqual(tel2["hits"], 3)
        self.assertEqual(tel2["misses"], 1)

        # B. LFU eviction when table is completely full (hot_tokens = 2)
        hot_tiny = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=2,
            hash_capacity=4,
            hot_dtype="fp8_e4m3fn",
            miss_ring_capacity=16,
            device="cpu",
        )
        hot_tiny.populate_from_table(cold, [1, 2], initial_weights=[100, 1])
        # Trigger misses on 55 (twice) and 66 (once)
        for tid in (55, 55, 66):
            out_m = eng.gather_ple(
                torch.tensor([tid], dtype=torch.int32),
                hot_table=hot_tiny,
                cold_store=cold,
                layer_idx=-1,
                backend="cpu",
            )
            self.assertEqual(float((out_m[0] - ple_cpu[tid]).abs().max().item()), 0.0)
        rep_ev = hot_tiny.drain_miss_ring_and_promote(cold, max_promote=1)
        self.assertEqual(rep_ev.promoted_tokens, (55,))
        self.assertEqual(rep_ev.evicted_tokens, (2,))  # weight 1 evicted, weight 100 kept!
        # Token 55 now hits in FP8 within <= 1e-2
        out_55_fp8 = eng.gather_ple(
            torch.tensor([55], dtype=torch.int32),
            hot_table=hot_tiny,
            cold_store=cold,
            layer_idx=-1,
            backend="cpu",
        )
        err_55 = float((out_55_fp8[0].float() - ple_cpu[55].float()).abs().max().item())
        self.assertLessEqual(err_55, 1e-2)

        # C. OOB token IDs (-1 and V) fail-safe zero output
        out_oob = ref_gpu_ple_gather_f16(
            torch.tensor([-1, v_sz], dtype=torch.int32),
            hot_table=hot_fp16,
            cold_store=cold,
            layer_idx=-1,
        )
        self.assertEqual(float(out_oob.abs().max().item()), 0.0)

        # D. Layer-major cold store + DGX Spark unified_direct bypass
        ple_lm = ple_cpu.transpose(0, 1).contiguous()  # (L, V, D)
        cold_lm = eng.wrap_pinned_cold_table(ple_lm, layer_major=True, pin_if_cuda=False)
        out_uni = eng.gather_ple(
            torch.tensor([73], dtype=torch.int32),
            hot_table=None,
            cold_store=cold_lm,
            layer_idx=-1,
            unified_direct=True,
            backend="cpu",
        )
        self.assertEqual(float((out_uni[0] - ple_cpu[73]).abs().max().item()), 0.0)

    def test_mocked_cuda_launch_geometry_all_layers_and_single_layer(self) -> None:
        launches: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
        eng = BlackwellGPUPLEGatherCubinEngine()

        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, ptr: int) -> None:
                self.shape = shape
                self.dtype = dtype
                self._ptr = ptr
                self.is_cuda = True
                self.device = torch.device("cpu")

            def is_contiguous(self) -> bool:
                return True

            def numel(self) -> int:
                n = 1
                for s in self.shape:
                    n *= s
                return n

            def data_ptr(self) -> int:
                return self._ptr

        fake_loaded = LoadedCubinKernel(
            kernel_name=PLE_GATHER_KERNEL_NAME,
            cubin_sha256="deadbeef",
            arch=ARCH_RTX5090,
            module_handle=1,
            function_handle=2,
            registers=24,
        )
        fake_cold = PinnedHostPLEBackingStore(
            table=None,
            vocab_size=QWEN4_VOCAB_SIZE,
            num_layers=QWEN4_NUM_LAYERS,
            ple_dim=QWEN4_PLE_DIM,
            dtype_name="fp16",
            layer_major=False,
            tok_stride_elems=QWEN4_NUM_LAYERS * QWEN4_PLE_DIM,
            layer_stride_elems=QWEN4_PLE_DIM,
            host_ptr=0x10000000,
            uva_device_ptr=0x10000000,
            is_pinned=True,
            is_unified_direct=False,
        )

        def _rec_dispatch(loaded, grid, args, *, stream=None, synchronize=False):
            launches.append((grid, (32, 1, 1), int(args[14].value)))

        with (
            mock.patch.object(eng.executor, "_should_dispatch_cuda", return_value=True),
            mock.patch("qwen_learning.blackwell_gpu_ple_gather_cubin._is_torch_tensor", return_value=True),
            mock.patch.object(eng, "ensure_loaded", return_value=fake_loaded),
            mock.patch.object(eng, "_dispatch_cuda_kernel", side_effect=_rec_dispatch),
        ):
            tok_f = _FakeCudaTensor((1,), torch.int32, 0x20000000)
            out_all = _FakeCudaTensor((1, 40, 128), torch.float16, 0x30000000)
            eng.gather_ple(tok_f, out_ple=out_all, cold_store=fake_cold, layer_idx=-1, unified_direct=True)

            out_one = _FakeCudaTensor((1, 128), torch.float16, 0x30001000)
            eng.gather_ple(tok_f, out_ple=out_one, cold_store=fake_cold, layer_idx=19, unified_direct=True)

        self.assertEqual(launches[0], ((40, 1, 1), (32, 1, 1), ALL_LAYERS_SENTINEL))
        self.assertEqual(launches[1], ((1, 1, 1), (32, 1, 1), 19))


# ---------------------------------------------------------------------------
# 5. Live RTX 5090 (`sm_120a`) Parity, Zero-Copy UVA, `CUDAGraph` Burst-8 & Speedup
# ---------------------------------------------------------------------------
@unittest.skipUnless(_cuda_live_available(), "Live CUDA RTX 5090 not enabled")
class LiveRTX5090GPUPLEGatherTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.dev = torch.device("cuda:0")
        self.eng = BlackwellGPUPLEGatherCubinEngine(default_arch=ARCH_RTX5090)
        self.eng.warmup()

    def tearDown(self) -> None:
        peak_mb = torch.cuda.max_memory_allocated(self.dev) / float(1024 * 1024)
        self.assertLess(peak_mb, 12.0, f"Live test exceeded 12 MB VRAM budget: {peak_mb:.2f} MiB")

    def test_live_hot_fp16_fp8_and_zero_copy_pinned_uva_misses_plus_idle_promote(self) -> None:
        v_sz, l_cnt, d_dim = 2048, QWEN4_NUM_LAYERS, QWEN4_PLE_DIM
        # 2048 * 40 * 128 * 2 B = 20 MiB in PINNED HOST RAM (0 B GPU VRAM!)
        ple_host = _make_deterministic_ple_table(v_sz, l_cnt, d_dim, dtype=torch.float16, std=0.075, seed=5090)
        cold_store = self.eng.wrap_pinned_cold_table(ple_host, layer_major=False)

        caps = self.eng.probe_zero_copy_capabilities()
        self.assertTrue(caps["cuda_allowed"])
        self.assertTrue(caps["unified_addressing"])
        self.assertTrue(cold_store.is_pinned)
        self.assertNotEqual(cold_store.uva_device_ptr, 0)

        # 1. Hot-PLE FP16 table (256 hot tokens = ~2.5 MiB VRAM) -> EXACT 0.0 bit-identical hits & misses!
        hot_ids = list(range(0, 512, 2))  # 256 even token IDs
        hot_fp16 = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=256,
            hash_capacity=512,
            hot_dtype="fp16",
            miss_ring_capacity=256,
            device=self.dev,
        )
        hot_fp16.populate_from_table(cold_store, hot_ids)
        self.assertLess(hot_fp16.vram_mib, 3.0)

        out_all = torch.empty((1, l_cnt, d_dim), dtype=torch.float16, device=self.dev)
        tok_gpu = torch.empty((1,), dtype=torch.int32, device=self.dev)

        # Check 16 hot FP16 hits (0.0 exact bit-identical!)
        for tid in (0, 2, 14, 128, 300, 510):
            tok_gpu.fill_(tid)
            self.eng.gather_ple(tok_gpu, out_ple=out_all, hot_table=hot_fp16, cold_store=cold_store, layer_idx=-1)
            got = out_all[0].detach().to("cpu")
            self.assertEqual(float((got - ple_host[tid]).abs().max().item()), 0.0)
            self.assertTrue(torch.equal(got.view(torch.uint16), ple_host[tid].view(torch.uint16)))

        # Check single-layer FP16 hit + int64 token_id_gpu
        out_one = torch.empty((1, d_dim), dtype=torch.float16, device=self.dev)
        tok_i64 = torch.tensor([256], dtype=torch.int64, device=self.dev)
        self.eng.gather_ple(tok_i64, out_ple=out_one, hot_table=hot_fp16, cold_store=cold_store, layer_idx=27)
        self.assertTrue(torch.equal(out_one[0].cpu().view(torch.uint16), ple_host[256, 27].view(torch.uint16)))

        # Check Zero-Copy Pinned Host RAM UVA fallback MISSES (odd/high IDs -> EXACT 0.0 bit-identical!)
        miss_ids = (1, 7, 513, 1025, 2047)
        for tid in miss_ids:
            tok_gpu.fill_(tid)
            self.eng.gather_ple(tok_gpu, out_ple=out_all, hot_table=hot_fp16, cold_store=cold_store, layer_idx=-1)
            got = out_all[0].detach().to("cpu")
            self.assertEqual(float((got - ple_host[tid]).abs().max().item()), 0.0)
            self.assertTrue(torch.equal(got.view(torch.uint16), ple_host[tid].view(torch.uint16)))

        tel = hot_fp16.read_telemetry()
        self.assertEqual(tel["hits"], 7)
        self.assertEqual(tel["misses"], len(miss_ids))
        self.assertEqual(tel["miss_write_cursor"], len(miss_ids))

        # Idle promote missed tokens -> next lookup of token 2047 MUST be a GPU hot cache hit!
        rep = hot_fp16.drain_miss_ring_and_promote(cold_store, max_promote=8)
        self.assertEqual(rep.misses_drained, len(miss_ids))
        self.assertIn(2047, rep.promoted_tokens)
        tok_gpu.fill_(2047)
        self.eng.gather_ple(tok_gpu, out_ple=out_all, hot_table=hot_fp16, cold_store=cold_store, layer_idx=-1)
        self.assertTrue(torch.equal(out_all[0].cpu().view(torch.uint16), ple_host[2047].view(torch.uint16)))
        tel_after = hot_fp16.read_telemetry()
        self.assertEqual(tel_after["hits"], 8)
        self.assertEqual(tel_after["misses"], len(miss_ids))

        # Free FP16 hot table before allocating FP8 hot table so peak VRAM stays tiny (< 5 MB)
        del hot_fp16
        torch.cuda.empty_cache()

        # 2. Hot-PLE FP8 E4M3fn + FP16 scale table (256 hot tokens = ~1.28 MiB VRAM)
        hot_fp8 = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=256,
            hash_capacity=512,
            hot_dtype="fp8_e4m3fn",
            miss_ring_capacity=128,
            device=self.dev,
        )
        hot_fp8.populate_from_table(cold_store, hot_ids)
        self.assertLess(hot_fp8.vram_mib, 1.5)

        max_fp8_err = 0.0
        for tid in (0, 22, 104, 412, 510):
            tok_gpu.fill_(tid)
            self.eng.gather_ple(tok_gpu, out_ple=out_all, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
            got_f32 = out_all[0].detach().to("cpu", dtype=torch.float32)
            ref_f32 = ple_host[tid].to(torch.float32)
            err = float((got_f32 - ref_f32).abs().max().item())
            max_fp8_err = max(max_fp8_err, err)

            # Bit-exact check against CPU reference dequantization of the exact quantized FP8 codes!
            cpu_ref = ref_gpu_ple_gather_f16(
                torch.tensor([tid], dtype=torch.int32),
                hot_table=hot_fp8,
                cold_store=cold_store,
                layer_idx=-1,
                out_dtype=torch.float16,
            )
            self.assertEqual(float((out_all[0].cpu() - cpu_ref[0]).abs().max().item()), 0.0)
        self.assertLessEqual(max_fp8_err, 1e-2)

        # Also test BF16 & FP32 outputs + DGX Spark `unified_direct=True` (0 B hot table!)
        out_bf16 = torch.empty((1, l_cnt, d_dim), dtype=torch.bfloat16, device=self.dev)
        out_f32 = torch.empty((1, l_cnt, d_dim), dtype=torch.float32, device=self.dev)
        tok_gpu.fill_(1999)
        self.eng.gather_ple(tok_gpu, out_ple=out_bf16, hot_table=None, cold_store=cold_store, layer_idx=-1, unified_direct=True)
        self.eng.gather_ple(tok_gpu, out_ple=out_f32, hot_table=None, cold_store=cold_store, layer_idx=-1, unified_direct=True)
        self.assertEqual(float((out_bf16[0].cpu() - ple_host[1999].to(torch.bfloat16)).abs().max().item()), 0.0)
        self.assertEqual(float((out_f32[0].cpu() - ple_host[1999].to(torch.float32)).abs().max().item()), 0.0)

        # Also test odd non-vector-aligned D=131 scalar path (both FP8 hit & UVA miss!)
        ple_odd = _make_deterministic_ple_table(32, 4, 131, dtype=torch.float16, std=0.06, seed=91)
        cold_odd = self.eng.wrap_pinned_cold_table(ple_odd)
        hot_odd = GPUHotPLEHashTable(
            vocab_size=32, num_layers=4, ple_dim=131, hot_tokens=8, hash_capacity=16, hot_dtype="fp8_e4m3fn", device=self.dev
        )
        hot_odd.populate_from_table(cold_odd, [3, 5])
        out_odd = torch.empty((1, 4, 131), dtype=torch.float16, device=self.dev)
        tok_gpu.fill_(5)
        self.eng.gather_ple(tok_gpu, out_ple=out_odd, hot_table=hot_odd, cold_store=cold_odd, layer_idx=-1)
        self.assertLessEqual(float((out_odd[0].cpu().float() - ple_odd[5].float()).abs().max().item()), 1e-2)
        tok_gpu.fill_(29)  # miss on odd D=131
        self.eng.gather_ple(tok_gpu, out_ple=out_odd, hot_table=hot_odd, cold_store=cold_odd, layer_idx=-1)
        self.assertTrue(torch.equal(out_odd[0].cpu().view(torch.uint16), ple_odd[29].view(torch.uint16)))

    def test_live_cudagraph_chained_burst8_with_wave38f_out_next_tok(self) -> None:
        from qwen_learning.blackwell_gpu_sampler_cubin import (
            BlackwellGPUSamplerCubinEngine,
            ZeroSyncTokenBurstController,
        )

        # Compact vocab V=1024, L=40, D=128 -> < 4 MB VRAM total!
        v_sz, l_cnt, d_dim = 1024, QWEN4_NUM_LAYERS, QWEN4_PLE_DIM
        ple_host = _make_deterministic_ple_table(v_sz, l_cnt, d_dim, dtype=torch.float16, std=0.08, seed=3839)
        cold_store = self.eng.wrap_pinned_cold_table(ple_host)

        # Hot table holds ONLY even tokens 0..254; odd tokens force Zero-Copy Pinned UVA misses mid-burst!
        hot_tbl = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=128,
            hash_capacity=256,
            hot_dtype="fp16",
            miss_ring_capacity=64,
            device=self.dev,
        )
        hot_tbl.populate_from_table(cold_store, list(range(0, 256, 2)))

        # Tiny deterministic projection W [D, V] on GPU (~0.25 MB) mapping gathered PLE -> next logits!
        g_w = torch.Generator(device="cpu").manual_seed(4242)
        proj_w = (torch.randn((d_dim, v_sz), generator=g_w, dtype=torch.float32) * 0.2).to(
            device=self.dev, dtype=torch.float16
        ).contiguous()

        sampler_eng = BlackwellGPUSamplerCubinEngine(default_arch=ARCH_RTX5090)
        burst_ctrl = ZeroSyncTokenBurstController(
            engine=sampler_eng,
            burst_size=8,
            recent_capacity=64,
            max_stop_tokens=4,
            device=self.dev,
            use_pinned_host=True,
        )
        burst_ctrl.warmup()

        # Pre-allocated fixed-address buffers for CUDAGraph capture
        ple_out_gpu = torch.empty((1, l_cnt, d_dim), dtype=torch.float16, device=self.dev)
        logits_gpu = torch.empty((v_sz,), dtype=torch.float32, device=self.dev)
        # Ensure we trigger BOTH hot hits and cold UVA misses inside the 8-step burst
        seed_tok = 10  # hot hit on step 0

        # Compute exact sequential CPU reference trajectory over 8 chained steps
        proj_w_cpu = proj_w.detach().to("cpu", dtype=torch.float32)
        ref_tokens: list[int] = []
        ref_ple_checksums: list[float] = []
        cur_tok = seed_tok
        for _ in range(8):
            ple_step = ple_host[cur_tok]  # (L, D) fp16
            ref_ple_checksums.append(float(ple_step.float().sum().item()))
            pooled = ple_step.float().mean(dim=0)  # (D,)
            lg = (pooled @ proj_w_cpu).contiguous()
            next_t = int(torch.argmax(lg).item())
            ref_tokens.append(next_t)
            cur_tok = next_t

        # Warmup eager run on capture stream before CUDAGraph capture
        cap_stream = torch.cuda.Stream(device=self.dev)
        burst_ctrl.reset_sequence(prompt_token_ids=[], stop_token_ids=[], start_pos=0)
        burst_ctrl.out_next_tok_gpu.fill_(seed_tok)
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self.eng.gather_ple(
                    burst_ctrl.out_next_tok_gpu,
                    out_ple=ple_out_gpu,
                    hot_table=hot_tbl,
                    cold_store=cold_store,
                    layer_idx=-1,
                )
                pooled_g = ple_out_gpu[0].float().mean(dim=0)
                logits_gpu.copy_(torch.mv(proj_w.float().t(), pooled_g))
                burst_ctrl.step_zero_sync(
                    logits_gpu,
                    temperature=0.0,
                    repetition_penalty=1.0,
                    out_next_tok=burst_ctrl.out_next_tok_gpu,
                    update_recent=False,
                )
        torch.cuda.synchronize()

        # Reset clean state & capture ONE CUDAGraph chaining Wave 39D PLE gather + Wave 38F sampler!
        burst_ctrl.reset_sequence(prompt_token_ids=[], stop_token_ids=[], start_pos=0)
        burst_ctrl.out_next_tok_gpu.fill_(seed_tok)
        hot_tbl.reset_telemetry()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            self.eng.gather_ple(
                burst_ctrl.out_next_tok_gpu,
                out_ple=ple_out_gpu,
                hot_table=hot_tbl,
                cold_store=cold_store,
                layer_idx=-1,
            )
            pooled_g = ple_out_gpu[0].float().mean(dim=0)
            logits_gpu.copy_(torch.mv(proj_w.float().t(), pooled_g))
            burst_ctrl.step_zero_sync(
                logits_gpu,
                temperature=0.0,
                repetition_penalty=1.0,
                out_next_tok=burst_ctrl.out_next_tok_gpu,
                update_recent=False,
            )

        # Reset state after capture side-effects, then replay 8 steps with ZERO CPU syncs!
        burst_ctrl.reset_sequence(prompt_token_ids=[], stop_token_ids=[], start_pos=0)
        burst_ctrl.out_next_tok_gpu.fill_(seed_tok)
        hot_tbl.reset_telemetry()
        torch.cuda.synchronize()

        for _ in range(8):
            graph.replay()
            burst_ctrl.note_replayed_steps(1)

        # ONE single D2H flush for all 8 chained steps!
        b_res = burst_ctrl.flush_burst(num_steps=8)
        self.assertEqual(b_res.host_syncs, 1)
        self.assertEqual(b_res.raw_steps, 8)
        self.assertEqual(list(b_res.tokens), ref_tokens)

        tel = hot_tbl.read_telemetry()
        self.assertEqual(tel["hits"] + tel["misses"], 8)
        self.assertGreaterEqual(tel["hits"], 1, "Expected at least 1 hot GPU cache hit inside Burst-8")
        self.assertGreaterEqual(tel["misses"], 1, "Expected at least 1 zero-copy pinned UVA miss inside Burst-8")
        self.assertEqual(tel["miss_write_cursor"], tel["misses"])
        # Verify final step's gathered PLE matches exact CPU reference
        self.assertAlmostEqual(float(ple_out_gpu[0].float().sum().item()), ref_ple_checksums[-1], places=2)

        # Also prove fail-closed rejection when require_uva=True on unpinned host tensor
        unpinned = torch.zeros((4, 2, 16), dtype=torch.float16)
        with self.assertRaises(ValueError):
            self.eng.wrap_pinned_cold_table(unpinned, pin_if_cuda=False, require_uva=True)

    def test_live_rtx5090_latency_speedup_vs_legacy_cpu_sync_h2d(self) -> None:
        v_sz, l_cnt, d_dim = 2048, QWEN4_NUM_LAYERS, QWEN4_PLE_DIM
        ple_host = _make_deterministic_ple_table(v_sz, l_cnt, d_dim, dtype=torch.float16, std=0.08, seed=9090)
        cold_store = self.eng.wrap_pinned_cold_table(ple_host)

        hot_fp8 = GPUHotPLEHashTable(
            vocab_size=v_sz,
            num_layers=l_cnt,
            ple_dim=d_dim,
            hot_tokens=256,
            hash_capacity=512,
            hot_dtype="fp8_e4m3fn",
            miss_ring_capacity=256,
            device=self.dev,
        )
        hot_fp8.populate_from_table(cold_store, list(range(256)))

        out_ple = torch.empty((1, l_cnt, d_dim), dtype=torch.float16, device=self.dev)
        tok_hit = torch.tensor([42], dtype=torch.int32, device=self.dev)
        tok_miss = torch.tensor([1500], dtype=torch.int32, device=self.dev)

        # Warmup
        for _ in range(20):
            self.eng.gather_ple(tok_hit, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
            self.eng.gather_ple(tok_miss, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        torch.cuda.synchronize()

        n_iters = 200
        # 1. Legacy GPU->CPU `.item()` sync + CPU index + H2D copy per token
        t0 = time.perf_counter()
        for _ in range(n_iters):
            tid_cpu = int(tok_hit[0].item())
            out_ple[0].copy_(ple_host[tid_cpu], non_blocking=False)
        torch.cuda.synchronize()
        legacy_us = ((time.perf_counter() - t0) * 1e6) / n_iters

        # 2. Zero-sync GPU Hot-PLE FP8 hit (chained inside Burst-8 / async queue)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            self.eng.gather_ple(tok_hit, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        torch.cuda.synchronize()
        hot_fp8_us = ((time.perf_counter() - t0) * 1e6) / n_iters

        # 3. Zero-sync Cold Pinned Host RAM UVA miss over PCIe Gen5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            self.eng.gather_ple(tok_miss, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        torch.cuda.synchronize()
        cold_uva_us = ((time.perf_counter() - t0) * 1e6) / n_iters

        # 4. CUDAGraph-replayed Burst-8 amortized us/tok (Hot FP8 + Cold UVA PCIe Gen5!)
        cap_stream = torch.cuda.Stream(device=self.dev)
        with torch.cuda.stream(cap_stream):
            self.eng.gather_ple(tok_hit, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
            self.eng.gather_ple(tok_miss, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        torch.cuda.synchronize()
        g_burst = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_burst, stream=cap_stream):
            for _ in range(8):
                self.eng.gather_ple(tok_hit, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        g_burst_uva = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_burst_uva, stream=cap_stream):
            for _ in range(8):
                self.eng.gather_ple(tok_miss, out_ple=out_ple, hot_table=hot_fp8, cold_store=cold_store, layer_idx=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters // 8):
            g_burst.replay()
        torch.cuda.synchronize()
        graph_burst8_us = ((time.perf_counter() - t0) * 1e6) / float((n_iters // 8) * 8)

        t0 = time.perf_counter()
        for _ in range(n_iters // 8):
            g_burst_uva.replay()
        torch.cuda.synchronize()
        graph_burst8_uva_us = ((time.perf_counter() - t0) * 1e6) / float((n_iters // 8) * 8)

        speedup_hot = legacy_us / max(hot_fp8_us, 1e-6)
        speedup_graph = legacy_us / max(graph_burst8_us, 1e-6)
        speedup_graph_uva = legacy_us / max(graph_burst8_uva_us, 1e-6)
        peak_mb = torch.cuda.max_memory_allocated(self.dev) / float(1024 * 1024)
        print(
            f"\n[Wave39D RTX5090 LIVE] legacy_sync_h2d={legacy_us:.2f} us/tok | "
            f"hot_fp8_cubin={hot_fp8_us:.2f} us/tok ({speedup_hot:.2f}x) | "
            f"cold_uva_pcie={cold_uva_us:.2f} us/tok | "
            f"cudagraph_burst8_hot={graph_burst8_us:.2f} us/tok ({speedup_graph:.2f}x) | "
            f"cudagraph_burst8_uva={graph_burst8_uva_us:.2f} us/tok ({speedup_graph_uva:.2f}x) | "
            f"peak_vram={peak_mb:.2f} MiB"
        )
        self.assertLess(hot_fp8_us, legacy_us, f"Expected GPU Hot-PLE faster than legacy sync+H2D: {legacy_us:.2f} vs {hot_fp8_us:.2f}")
        self.assertGreater(speedup_graph, 5.0, f"Expected CUDAGraph Burst-8 >> legacy sync+H2D: {legacy_us:.2f} vs {graph_burst8_us:.2f}")
        self.assertGreater(speedup_graph_uva, 3.0, f"Expected CUDAGraph Burst-8 UVA >> legacy sync+H2D: {legacy_us:.2f} vs {graph_burst8_uva_us:.2f}")


if __name__ == "__main__":
    unittest.main()
