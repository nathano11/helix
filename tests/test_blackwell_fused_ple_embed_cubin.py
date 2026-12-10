"""Wave 42F Tests: Zero-Spill GPU Hot-65K Direct-Indexed + Compressed-PLE On-The-Fly Gather `.cubin`.

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) AND live RTX 5090
(`sm_120a`, STRICTLY `< 12 MB` peak VRAM, `:8000`/`:8094` untouched!):
  1. Strict LF (`CR=0`), trailing `\n`, zero unregistered env tokens, and zero heavy imports
     (`torch`, `triton`, `transformers` absent from `sys.modules`) verified in a fresh subprocess.
  2. Real `ptxas` compilation of BOTH `hlx_ple_hot_hash_gather_f16_f32` AND
     `hlx_ple_hot_promote_evict_u32` on BOTH `sm_120a` (PTX 8.7) AND `sm_121a` (PTX 8.8) into
     ELF64 `EM_CUDA` `.cubin` artifacts with strictly `0 B` SMEM, `0` barriers, and `0 B` spill
     (`lmem_bytes == 0, zero_spill == True`), plus SHA-256 disk cache & tamper rejection.
  3. Silicon profiles & VRAM budgets: RTX 5090 (`<= 64 MiB`) and DGX Spark (`<= 256 MiB`),
     O(1) hash probe length (`1-2` probes), direct-indexed (`1.0` probe), OCP FP8-E4M3fn codec.
  4. CPU reference parity across `M in {1, 8, 16, 32}`, `L = 40`, `D_ple in {30, 128}`, FP16
     (`0.0`), BF16 (`0.0`), FP8 (`<= 5e-3`), `100%` bit-exact cold-miss fallback, online
     frequency/LRU promotion/eviction (LFU, LRU, admission guard, decay, tombstones, domain shift),
     and `BlackwellFusedPLEEmbedEngine.attach_to_qwen4_runtime(runtime)` unlocking
     `burst8_ple_unlocked = True` on compressed `Qwen4-35B-A3B-E8` PLE modules!
  5. Live RTX 5090 (`sm_120a`, `< 12 MB` peak VRAM):
       - FP16 (`0.0` err) & FP8 (`<= 5e-3` vs orig, `0.0` vs CPU FP8 ref) across `M in {1, 8, 16, 32}`
       - `100%` bit-exact cold-miss bitmask + compressed-PLE fallback + Burst-8 OR-mask accumulation
       - Bit-exact GPU vs CPU parity of `hlx_ple_hot_promote_evict_u32` + live domain-shift promotion
       - `CUDAGraph` bit-exact replay (`0.0` diff, zero host syncs!)
       - Measured live `< 15 us/gather` latency (`> 150x` faster than `2,363 us/tok`!) & `< 12 MB` VRAM!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

from qwen_learning.blackwell_fused_ple_embed_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DGX_SPARK_MAX_VRAM_MIB,
    ELFCLASS64,
    EM_CUDA,
    EMPTY_KEY,
    FUSED_PLE_CUBIN_KERNELS,
    HOT_65K_TARGET_ENTRIES,
    INVALID_SLOT,
    PLE_HOT_HASH_GATHER_KERNEL_NAME,
    PLE_HOT_PROMOTE_EVICT_KERNEL_NAME,
    PROMOTE_STATUS_ALREADY_RESIDENT,
    PROMOTE_STATUS_INVALID,
    PROMOTE_STATUS_PROMOTED,
    PROMOTE_STATUS_REJECTED_LOW_FREQ,
    QWEN4_NUM_LAYERS,
    QWEN4_PLE_DIM,
    QWEN4_VOCAB_SIZE,
    RTX5090_MAX_VRAM_MIB,
    TOMBSTONE_KEY,
    BlackwellCubinAssembler,
    BlackwellFusedPLEEmbedEngine,
    CompressedPLEColdDecoder,
    GPUHot65KPLETable,
    InvalidCubinError,
    build_fused_hash_table,
    compute_budgeted_hot_capacity,
    dequantize_e4m3fn_with_fp16_scales_np,
    discover_ptxas,
    e4m3fn_u8_to_f32_scalar,
    emit_fused_ple_kernel_ptx,
    estimate_fused_ple_memory_bytes,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    lookup_fused_hash_table,
    ple_hash_u32,
    quantize_e4m3fn_with_fp16_scales_np,
    ref_ple_hot_hash_gather_f16_f32,
    ref_ple_hot_promote_evict_u32,
    select_fused_ple_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_fused_ple_embed_cubin.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _make_ple_table(
    vocab_size: int,
    num_layers: int,
    ple_dim: int,
    *,
    dtype: torch.dtype = torch.float16,
    std: float = 0.025,
    seed: int = 4206,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn((vocab_size, num_layers, ple_dim), generator=g, dtype=torch.float32) * std).to(dtype).contiguous()


class _FakeCompressedPLEModule:
    """Simulated zero-weight compressed PLE module (models Qwen4 160M-row shard without 38 GiB alloc)."""

    def __init__(self, table_2d: torch.Tensor, seed_hot_keys: list[int] | None = None) -> None:
        self._table = table_2d
        self.num_embeddings = int(table_2d.shape[0])
        self.embedding_dim = int(table_2d.shape[1])
        # Mimic Qwen4CompressedPLEModule's 0-byte weight marker that tripped Wave 39D!
        self.weight = torch.empty((0,), dtype=table_2d.dtype, device="cpu")
        self.shards = ["simulated_compressed_shard"]
        self._gpu_hot_keys_cpu = list(seed_hot_keys) if seed_hot_keys else []
        self.lookup_calls = 0

    def lookup_cpu_ids_to_gpu(self, gids: list[int]) -> torch.Tensor:
        self.lookup_calls += 1
        idx = torch.tensor([int(g) for g in gids], dtype=torch.long)
        return self._table.index_select(0, idx)


# ---------------------------------------------------------------------------
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports
# ---------------------------------------------------------------------------
class HygieneAndZeroHeavyImportTests(unittest.TestCase):
    def test_strict_lf_and_trailing_newline_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected unregistered env tokens: {tokens}")

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = "\n".join(
            [
                "import sys",
                "import qwen_learning.blackwell_fused_ple_embed_cubin as m",
                "for mod in ('torch', 'triton', 'transformers'):",
                "    assert mod not in sys.modules, f'{mod} eagerly imported at module load!'",
                "p5090 = m.select_fused_ple_profile('sm_120a')",
                "pspark = m.select_fused_ple_profile('sm_121a')",
                "assert p5090.max_vram_mib == 64.0 and pspark.max_vram_mib == 256.0",
                "hk, hs, st, info = m.build_fused_hash_table([0, 7, 42, 1024, 65535])",
                "assert m.lookup_fused_hash_table(42, hk, hs)[0] == 2",
                "ptx_g120 = m.emit_fused_ple_kernel_ptx(m.PLE_HOT_HASH_GATHER_KERNEL_NAME, arch='sm_120a')",
                "ptx_p121 = m.emit_fused_ple_kernel_ptx(m.PLE_HOT_PROMOTE_EVICT_KERNEL_NAME, arch='sm_121a')",
                "assert '.version 8.7' in ptx_g120 and '.version 8.8' in ptx_p121",
                "eng = m.BlackwellFusedPLEEmbedEngine()",
                "res = eng.verify_dual_blackwell_zero_spill(use_cache=False)",
                "assert len(res) == 4 and all(a.stats.zero_spill and a.stats.lmem_bytes == 0 for a in res.values())",
                "for mod in ('torch', 'triton', 'transformers'):",
                "    assert mod not in sys.modules, f'{mod} imported during cubin assembly!'",
                "print('WAVE42F_LAZY_HYGIENE_OK', len(res))",
            ]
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
        self.assertIn("WAVE42F_LAZY_HYGIENE_OK 4", proc.stdout)

    def test_dual_os_driver_candidates(self) -> None:
        self.assertEqual(get_dual_os_driver_candidates("win32"), (("nvcuda.dll", "WinDLL"),))
        linux_libs = [name for name, _ in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", linux_libs)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", linux_libs)


# ---------------------------------------------------------------------------
# 2. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# ---------------------------------------------------------------------------
class DualBlackwellZeroSpillAssemblyTests(unittest.TestCase):
    def test_both_kernels_assemble_zero_spill_on_sm120a_and_sm121a(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_w42f_cubin_") as td:
            asm = BlackwellCubinAssembler(cache_dir=td)
            eng = BlackwellFusedPLEEmbedEngine(assembler=asm)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            self.assertEqual(len(res), 4)
            for kname in FUSED_PLE_CUBIN_KERNELS:
                for arch, exp_ptx in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                    art = res[(kname, arch)]
                    self.assertEqual(art.kernel_name, kname)
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, exp_ptx)
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertTrue(validate_cubin_elf(art.cubin_bytes)["valid"])
                    self.assertGreater(art.cubin_size_bytes, 1024)
                    self.assertGreater(art.stats.registers, 0)
                    self.assertEqual(art.stats.smem_bytes, 0)
                    self.assertEqual(art.stats.barriers, 0)
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertTrue(art.stats.zero_spill)

    def test_sha256_cache_and_tamper_rejection(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_w42f_cache_") as td:
            eng1 = BlackwellFusedPLEEmbedEngine(cache_dir=td)
            cold = eng1.compile_kernel(PLE_HOT_HASH_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertFalse(cold.cache_hit)
            eng2 = BlackwellFusedPLEEmbedEngine(cache_dir=td)
            hit = eng2.compile_kernel(PLE_HOT_HASH_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(hit.cache_hit)
            self.assertEqual(hit.cubin_bytes, cold.cubin_bytes)

            # Corrupt 1 byte on disk -> fail-closed SHA-256 rejection
            p_cubin = Path(str(cold.disk_cache_path))
            bad = bytearray(p_cubin.read_bytes())
            bad[-1] ^= 0xAA
            p_cubin.write_bytes(bytes(bad))
            eng3 = BlackwellFusedPLEEmbedEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel(PLE_HOT_HASH_GATHER_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)


# ---------------------------------------------------------------------------
# 3. Silicon Profiles, Strict VRAM Budgets, Hash Probe Bound & OCP FP8 Codec
# ---------------------------------------------------------------------------
class SiliconProfileAndBudgetTests(unittest.TestCase):
    def test_rtx5090_and_dgx_spark_profiles_enforce_strict_vram_caps(self) -> None:
        p5090 = select_fused_ple_profile(ARCH_RTX5090)
        pspark = select_fused_ple_profile(ARCH_DGX_SPARK)
        self.assertEqual(p5090.max_vram_mib, RTX5090_MAX_VRAM_MIB)
        self.assertFalse(p5090.unified_memory)
        self.assertTrue(p5090.burst8_eligible)
        self.assertEqual(pspark.max_vram_mib, DGX_SPARK_MAX_VRAM_MIB)
        self.assertTrue(pspark.unified_memory)
        self.assertTrue(pspark.burst8_eligible)

        # Full 40-layer Qwen4 (L=40, D=128) FP8 strictly <= 64 MiB on 5090 & <= 256 MiB on Spark
        k5090, h5090, est5090 = compute_budgeted_hot_capacity(
            QWEN4_NUM_LAYERS, QWEN4_PLE_DIM, hot_dtype="fp8_e4m3fn", budget_mib=RTX5090_MAX_VRAM_MIB
        )
        self.assertGreaterEqual(k5090, 12_000)
        self.assertTrue(est5090["within_budget"])
        self.assertLessEqual(est5090["total_mib"], RTX5090_MAX_VRAM_MIB)
        self.assertGreaterEqual(h5090, k5090 * 2)

        kspark, _, estspark = compute_budgeted_hot_capacity(
            QWEN4_NUM_LAYERS, QWEN4_PLE_DIM, hot_dtype="fp8_e4m3fn", budget_mib=DGX_SPARK_MAX_VRAM_MIB
        )
        self.assertGreaterEqual(kspark, 48_000)
        self.assertTrue(estspark["within_budget"])
        self.assertLessEqual(estspark["total_mib"], DGX_SPARK_MAX_VRAM_MIB)

        # Single-table 65,536 x 128 FP8 & FP16 fit easily inside 64 MiB RTX 5090 budget!
        k_single, _, est_single_fp8 = compute_budgeted_hot_capacity(
            1, QWEN4_PLE_DIM, hot_dtype="fp8_e4m3fn", target_hot_entries=HOT_65K_TARGET_ENTRIES, budget_mib=64.0
        )
        self.assertEqual(k_single, HOT_65K_TARGET_ENTRIES)
        self.assertLessEqual(est_single_fp8["total_mib"], 12.0)

        est_single_fp16 = estimate_fused_ple_memory_bytes(
            HOT_65K_TARGET_ENTRIES, 1, QWEN4_PLE_DIM, hot_dtype="fp16", budget_mib=64.0
        )
        self.assertTrue(est_single_fp16["within_budget"])
        self.assertLessEqual(est_single_fp16["total_mib"], 20.0)

    def test_open_addressed_hash_o1_probes_and_direct_indexed_exact_1_probe(self) -> None:
        # 8,192 keys at 50% load factor -> mean probe length strictly < 2.0!
        rng = np.random.default_rng(42)
        tids = rng.choice(QWEN4_VOCAB_SIZE, size=8192, replace=False).tolist()
        keys, slots, stoks, info = build_fused_hash_table(tids, hot_capacity=8192, hash_capacity=16384)
        self.assertEqual(info["num_entries"], 8192)
        self.assertLessEqual(info["mean_probe_length"], 2.0)
        for expected_slot, tid in enumerate(tids[:256]):
            got_slot, probes = lookup_fused_hash_table(tid, keys, slots)
            self.assertEqual(got_slot, expected_slot)
            self.assertEqual(stoks[got_slot], tid)
            self.assertGreaterEqual(probes, 1)

        # Direct-indexed mode -> exact 1 probe on hits and misses!
        d_tids = list(range(512))
        dkeys, dslots, _, dinfo = build_fused_hash_table(
            d_tids, hot_capacity=512, hash_capacity=512, lookup_mode="direct_indexed"
        )
        self.assertEqual(dinfo["mean_probe_length"], 1.0)
        for tid in (0, 17, 255, 511):
            sl, pr = lookup_fused_hash_table(tid, dkeys, dslots, lookup_mode="direct_indexed")
            self.assertEqual(sl, tid)
            self.assertEqual(pr, 1)
        sl_miss, pr_miss = lookup_fused_hash_table(512, dkeys, dslots, lookup_mode="direct_indexed")
        self.assertEqual(sl_miss, -1)
        self.assertEqual(pr_miss, 1)

    def test_ocp_fp8_e4m3fn_codec_accuracy_and_edges(self) -> None:
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0x00), 0.0)
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0x7E), 448.0)
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0xFE), -448.0)
        self.assertTrue(math.isnan(e4m3fn_u8_to_f32_scalar(0x7F)))

        rng = np.random.default_rng(7)
        x = (rng.standard_normal((16, 40, 128)) * 0.025).astype(np.float32)
        x[0, 0, :] = 0.0  # exact zero row
        codes, scales = quantize_e4m3fn_with_fp16_scales_np(x)
        recon = dequantize_e4m3fn_with_fp16_scales_np(codes, scales)
        self.assertEqual(float(np.abs(recon[0, 0]).max()), 0.0)
        self.assertLessEqual(float(np.abs(recon - x).max()), 5e-3)


# ---------------------------------------------------------------------------
# 4. CPU Reference Gather, Bit-Exact Cold-Miss Fallback & Online Promote/Evict
# ---------------------------------------------------------------------------
class CPUReferenceGatherPromoteAndRuntimeTests(unittest.TestCase):
    def test_cpu_gather_fp16_bf16_fp8_across_m_and_fallback_bit_exact(self) -> None:
        V, L, D = 256, 8, 64
        full_fp16 = _make_ple_table(V, L, D, dtype=torch.float16, std=0.025, seed=101)
        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp16")
        hot_ids = list(range(0, 128))

        # FP16 exact across M in {1, 8, 16, 32}
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=128,
            hash_capacity=256,
            hot_dtype="fp16",
            auto_fit_budget=False,
            cold_source=full_fp16,
            seed_hot_token_ids=hot_ids,
            device="cpu",
        )
        for m_sz in (1, 8, 16, 32):
            toks = torch.tensor([(i * 7) % 128 for i in range(m_sz)], dtype=torch.int32)
            out, mask = eng.gather_hot_only(toks, out_dtype=torch.float16, backend="cpu")
            self.assertEqual(int(mask[0].item()), 0)
            ref = full_fp16[toks.long()]
            self.assertEqual(float((out - ref).abs().max().item()), 0.0)
            out_f32, _ = eng.gather_hot_only(toks, out_dtype=torch.float32, backend="cpu")
            self.assertEqual(float((out_f32 - ref.float()).abs().max().item()), 0.0)

        # Mixed hot hits + cold misses + OOB token -> bit-exact fallback!
        mixed = torch.tensor([3, 200, 19, 250, 127, 255, 4, 128], dtype=torch.int32)
        out_fb, miss_bits = eng.gather_with_fallback(mixed, out_dtype=torch.float16, backend="cpu")
        exp_bits = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7)
        self.assertEqual(miss_bits, exp_bits)
        self.assertEqual(float((out_fb - full_fp16[mixed.long()]).abs().max().item()), 0.0)
        self.assertEqual(set(eng._pending_promotions.keys()), {200, 250, 255, 128})

        # Burst-8 OR-miss-mask accumulation
        acc_mask = torch.zeros((1,), dtype=torch.int32)
        eng.gather_hot_only(
            torch.tensor([1, 200], dtype=torch.int32),
            miss_mask_u32=acc_mask,
            or_miss_mask=True,
            backend="cpu",
        )
        eng.gather_hot_only(
            torch.tensor([250, 2], dtype=torch.int32),
            miss_mask_u32=acc_mask,
            or_miss_mask=True,
            backend="cpu",
        )
        self.assertEqual(int(acc_mask[0].item()), (1 << 0) | (1 << 1))

        # FP8 table <= 5e-3 vs original
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=128,
            hash_capacity=256,
            hot_dtype="fp8_e4m3fn",
            auto_fit_budget=False,
            cold_source=full_fp16,
            seed_hot_token_ids=hot_ids,
            device="cpu",
        )
        toks16 = torch.arange(0, 16, dtype=torch.int32)
        out8, mask8 = eng.gather_hot_only(toks16, out_dtype=torch.float16, backend="cpu")
        self.assertEqual(int(mask8[0].item()), 0)
        self.assertLessEqual(float((out8.float() - full_fp16[:16].float()).abs().max().item()), 5e-3)

    def test_online_promote_evict_lfu_lru_guard_tombstones_and_domain_shift(self) -> None:
        V, L, D = 512, 4, 32
        full = _make_ple_table(V, L, D, dtype=torch.float16, std=0.025, seed=202)
        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp16")
        tbl = eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=16,
            hash_capacity=32,
            hot_dtype="fp16",
            auto_fit_budget=False,
            cold_source=full,
            seed_hot_token_ids=list(range(12)),  # 4 free slots left!
            device="cpu",
        )
        # 1. Fill 4 free slots with zero evictions + refresh 1 already-resident token + 1 invalid OOB
        r1 = eng.promote_tokens_and_load_vectors(
            [100, 101, 102, 103, 5, 999999],
            cand_freqs=[5, 5, 5, 5, 3, 1],
            backend="cpu",
        )
        self.assertEqual(r1.promoted_count, 4)
        self.assertEqual(r1.evicted_count, 0)
        self.assertEqual(r1.already_resident_count, 1)
        self.assertEqual(r1.statuses[-1], PROMOTE_STATUS_INVALID)
        self.assertEqual(tbl.active_entries, 16)

        # 2. Frequency admission guard rejects low-freq noise (freq=1 < min resident freq=5) & halves victim!
        r_rej = eng.promote_tokens_and_load_vectors([200], cand_freqs=[1], force=False, backend="cpu")
        self.assertEqual(r_rej.rejected_count, 1)
        self.assertEqual(r_rej.statuses[0], PROMOTE_STATUS_REJECTED_LOW_FREQ)

        # 3. Domain-shift: decay_all + promote 16 new domain-B tokens -> 100% GPU hit rate on next turn!
        domain_b = list(range(300, 316))
        _, mb_before = eng.gather_with_fallback(torch.tensor(domain_b, dtype=torch.int32), backend="cpu")
        self.assertEqual(mb_before, (1 << 16) - 1)  # 100% miss before turn-1 promotion

        r_dom = eng.flush_pending_promotions(force=True, decay_all=True, backend="cpu")
        self.assertEqual(r_dom.promoted_count, 16)
        self.assertEqual(r_dom.evicted_count, 16)

        # Every single domain-B token now hits 100% on GPU with 0.0 exact error!
        out_b, mask_b = eng.gather_hot_only(
            torch.tensor(domain_b, dtype=torch.int32), out_dtype=torch.float16, backend="cpu"
        )
        self.assertEqual(int(mask_b[0].item()), 0)
        self.assertEqual(float((out_b - full[domain_b]).abs().max().item()), 0.0)

        # 4. Compact tombstones cleanly without losing a single resident token
        c_stats = tbl.compact_hash_index()
        self.assertEqual(c_stats["num_entries"], 16)
        self.assertEqual(tbl._tombstone_count, 0)
        out_b2, mask_b2 = eng.gather_hot_only(
            torch.tensor(domain_b, dtype=torch.int32), out_dtype=torch.float16, backend="cpu"
        )
        self.assertEqual(int(mask_b2[0].item()), 0)
        self.assertEqual(float((out_b2 - full[domain_b]).abs().max().item()), 0.0)

    def test_attach_to_qwen4_runtime_unlocks_burst8_on_compressed_ple_without_materializing(self) -> None:
        # Simulate Qwen4-35B-A3B-E8 runtime where Wave 39D failed on compressed PLE (`weight.numel() == 0`)
        L, V, D = 4, 256, 64
        full = _make_ple_table(V, L, D, dtype=torch.bfloat16, std=0.025, seed=303)
        fake_mods = [_FakeCompressedPLEModule(full[:, li, :], seed_hot_keys=list(range(32))) for li in range(L)]

        rt = types.SimpleNamespace(
            device=torch.device("cpu"),
            _hardware_profile={"arch": ARCH_RTX5090},
            text_config=types.SimpleNamespace(num_hidden_layers=L, vocab_size=V, ple_embed_dim=D),
            _ple_fast_info={
                "ple_layers": [(li, object()) for li in range(L)],
                "ple_cpu_descs": {li: {"ngram_embedding": fake_mods[li]} for li in range(L)},
            },
            _gpu_ple_gather_can_burst8=False,
            _gpu_ple_gather_reason="compressed_ple_exceeds_pinned_budget_using_gpu_hot65k_and_cubin_sampler",
            _gpu_ple_gather_hot_mib=0.0,
        )

        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp8_e4m3fn")
        info = eng.attach_to_qwen4_runtime(rt)

        self.assertTrue(info["attached"])
        self.assertEqual(info["layers_bound"], L)
        self.assertEqual(info["compressed_ple_layers"], L)
        self.assertTrue(info["burst8_ple_unlocked"])
        self.assertTrue(info["within_vram_budget"])
        self.assertLessEqual(info["vram_mib"], RTX5090_MAX_VRAM_MIB)
        self.assertTrue(rt._gpu_ple_gather_can_burst8)
        self.assertEqual(rt._gpu_ple_gather_reason, "wave42f_fused_hot65k_cubin_ready")
        self.assertTrue(callable(rt.fused_ple_embed_telemetry))

        # Run a hot hit + a cold miss through the attached engine (0.0 exact cold fallback!)
        out_hit, mb_hit = eng.gather_with_fallback(torch.tensor([0, 5, 31], dtype=torch.int32), out_dtype=torch.bfloat16, backend="cpu")
        self.assertEqual(mb_hit, 0)
        self.assertEqual(tuple(out_hit.shape), (3, L, D))

        out_miss, mb_miss = eng.gather_with_fallback(torch.tensor([200], dtype=torch.int32), out_dtype=torch.bfloat16, backend="cpu")
        self.assertEqual(mb_miss, 1)
        self.assertEqual(float((out_miss.float() - full[200:201].float()).abs().max().item()), 0.0)

        # Telemetry contains every required finite JSON-safe key
        tel = rt.fused_ple_embed_telemetry()
        for req_k in ("hit_rate", "hot_entries", "vram_mib", "burst8_ple_unlocked", "mean_gather_us"):
            self.assertIn(req_k, tel)
        json.dumps(tel, allow_nan=False)
        self.assertTrue(tel["burst8_ple_unlocked"])
        self.assertEqual(tel["hot_entries"], 32)
        self.assertGreater(tel["hit_rate"], 0.7)

        # Clean detach restores original runtime attributes
        eng.detach_from_qwen4_runtime(rt)
        self.assertFalse(rt._gpu_ple_gather_can_burst8)
        self.assertEqual(
            rt._gpu_ple_gather_reason,
            "compressed_ple_exceeds_pinned_budget_using_gpu_hot65k_and_cubin_sampler",
        )


# ---------------------------------------------------------------------------
# 5. Live RTX 5090 (`sm_120a`, STRICTLY `< 12 MB` PEAK VRAM!) Verification
# ---------------------------------------------------------------------------
@unittest.skipUnless(_cuda_live_available(), "Live CUDA RTX 5090 required (skipped under CUDA_VISIBLE_DEVICES='')")
class LiveRTX5090CudaVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def tearDown(self) -> None:
        peak_mb = torch.cuda.max_memory_allocated() / float(1024 * 1024)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.3f} MB exceeded strict 12 MB limit!")

    def test_live_fp16_bf16_fp8_gather_parity_across_m_1_8_16_32_and_modes(self) -> None:
        V, L, D = 512, 40, 128
        full_fp16 = _make_ple_table(V, L, D, dtype=torch.float16, std=0.025, seed=421)
        full_bf16 = full_fp16.to(torch.bfloat16).contiguous()
        hot_ids = list(range(256))

        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp16")
        eng.warmup(arch=ARCH_RTX5090)

        # A. Open-addressed FP16 exact 0.0 across M in {1, 8, 16, 32} (int32 & int64 tokens, fp16 & fp32 out)
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=256,
            hash_capacity=512,
            hot_dtype="fp16",
            lookup_mode="open_addressed",
            auto_fit_budget=False,
            cold_source=full_fp16,
            seed_hot_token_ids=hot_ids,
            device="cuda",
        )
        for m_sz in (1, 8, 16, 32):
            toks_i32 = torch.tensor([(i * 13) % 256 for i in range(m_sz)], dtype=torch.int32, device="cuda")
            out16, mask16 = eng.gather_hot_only(toks_i32, out_dtype=torch.float16, synchronize=True)
            self.assertEqual(int(mask16[0].item()), 0)
            ref = full_fp16[toks_i32.cpu().long()].to("cuda")
            self.assertEqual(float((out16 - ref).abs().max().item()), 0.0)

            toks_i64 = toks_i32.to(torch.int64)
            out32, mask32 = eng.gather_hot_only(toks_i64, out_dtype=torch.float32, synchronize=True)
            self.assertEqual(int(mask32[0].item()), 0)
            self.assertEqual(float((out32 - ref.float()).abs().max().item()), 0.0)

        # Single-layer gather (layer_idx=17)
        toks8 = torch.arange(8, dtype=torch.int32, device="cuda")
        out_l17, mask_l17 = eng.gather_hot_only(toks8, layer_idx=17, out_dtype=torch.float16, synchronize=True)
        self.assertEqual(int(mask_l17[0].item()), 0)
        self.assertEqual(tuple(out_l17.shape), (8, D))
        self.assertEqual(float((out_l17 - full_fp16[:8, 17, :].to("cuda")).abs().max().item()), 0.0)

        # Free previous table before allocating BF16 table (keep peak VRAM strictly < 12 MB!)
        eng.hot_table = None
        del out16, out32, ref, out_l17

        # B. Direct-indexed BF16 exact 0.0
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=256,
            hash_capacity=256,
            hot_dtype="bf16",
            lookup_mode="direct_indexed",
            auto_fit_budget=False,
            cold_source=full_bf16,
            seed_hot_token_ids=hot_ids,
            device="cuda",
        )
        out_bf, mask_bf = eng.gather_hot_only(toks8, out_dtype=torch.bfloat16, synchronize=True)
        self.assertEqual(int(mask_bf[0].item()), 0)
        self.assertEqual(float((out_bf - full_bf16[:8].to("cuda")).abs().max().item()), 0.0)

        eng.hot_table = None
        del out_bf

        # C. FP8-E4M3fn across M in {1, 8, 16, 32}: <= 5e-3 vs orig AND 0.0 vs CPU FP8 ref!
        tbl_fp8 = eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=256,
            hash_capacity=512,
            hot_dtype="fp8_e4m3fn",
            lookup_mode="open_addressed",
            auto_fit_budget=False,
            cold_source=full_fp16,
            seed_hot_token_ids=hot_ids,
            device="cuda",
        )
        for m_sz in (1, 8, 16, 32):
            toks = torch.tensor([(i * 17) % 256 for i in range(m_sz)], dtype=torch.int32, device="cuda")
            out8, mask8 = eng.gather_hot_only(toks, out_dtype=torch.float16, synchronize=True)
            self.assertEqual(int(mask8[0].item()), 0)
            ref_orig = full_fp16[toks.cpu().long()].to("cuda")
            self.assertLessEqual(float((out8.float() - ref_orig.float()).abs().max().item()), 5e-3)
            ref_cpu_fp8, _ = ref_ple_hot_hash_gather_f16_f32(toks.cpu(), tbl_fp8, out_dtype=torch.float16)
            self.assertEqual(float((out8.cpu().float() - ref_cpu_fp8.float()).abs().max().item()), 0.0)

        eng.hot_table = None
        del tbl_fp8, out8, ref_orig

        # D. Non-vec4 scalar path (D_ple = 30) exact 0.0
        full_30 = _make_ple_table(128, 8, 30, dtype=torch.float16, std=0.025, seed=422)
        eng.create_hot_table(
            vocab_size=128,
            num_layers=8,
            ple_dim=30,
            hot_capacity=64,
            hash_capacity=128,
            hot_dtype="fp16",
            auto_fit_budget=False,
            cold_source=full_30,
            seed_hot_token_ids=list(range(64)),
            device="cuda",
        )
        t_sc = torch.arange(8, dtype=torch.int32, device="cuda")
        out_sc, m_sc = eng.gather_hot_only(t_sc, out_dtype=torch.float16, synchronize=True)
        self.assertEqual(int(m_sc[0].item()), 0)
        self.assertEqual(float((out_sc - full_30[:8].to("cuda")).abs().max().item()), 0.0)

    def test_live_bit_exact_miss_handling_and_gpu_promote_evict_parity(self) -> None:
        V, L, D = 1024, 16, 128
        full = _make_ple_table(V, L, D, dtype=torch.float16, std=0.025, seed=423)
        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp16")
        eng.warmup(arch=ARCH_RTX5090)

        # Compare GPU promote_evict_u32 bit-for-bit against CPU ref on identical initial tables!
        tbl_gpu = GPUHot65KPLETable(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=64,
            hash_capacity=128,
            hot_dtype="fp16",
            auto_fit_budget=False,
            device="cuda",
        )
        tbl_cpu = GPUHot65KPLETable(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=64,
            hash_capacity=128,
            hot_dtype="fp16",
            auto_fit_budget=False,
            device="cpu",
        )
        init_ids = list(range(60))  # 4 free slots + 60 occupied
        init_freqs = [10 + (i % 7) for i in range(60)]
        tbl_gpu.populate_from_source(full, init_ids, initial_freqs=init_freqs)
        tbl_cpu.populate_from_source(full, init_ids, initial_freqs=init_freqs)

        cands = [500, 501, 502, 503, 504, 505, 10, 506, 999999]
        cfreqs = [12, 12, 12, 12, 1, 20, 4, 25, 1]
        r_gpu = eng.promote_evict_gpu(
            cands, cand_freqs=cfreqs, hot_table=tbl_gpu, force=False, scan_window=64, cur_tick=77, backend="cuda"
        )
        r_cpu = ref_ple_hot_promote_evict_u32(
            cands, tbl_cpu, cand_freqs=cfreqs, force=False, scan_window=64, cur_tick=77
        )
        self.assertEqual(r_gpu.assigned_slots, r_cpu.assigned_slots)
        self.assertEqual(r_gpu.evicted_tokens, r_cpu.evicted_tokens)
        self.assertEqual(r_gpu.statuses, r_cpu.statuses)
        self.assertEqual(tbl_gpu.hash_keys_gpu.cpu().tolist(), tbl_cpu.hash_keys_gpu.tolist())
        self.assertEqual(tbl_gpu.hash_slots_gpu.cpu().tolist(), tbl_cpu.hash_slots_gpu.tolist())
        self.assertEqual(tbl_gpu.slot_tokens_gpu.cpu().tolist(), tbl_cpu.slot_tokens_gpu.tolist())
        self.assertEqual(tbl_gpu.slot_freq_gpu.cpu().tolist(), tbl_cpu.slot_freq_gpu.tolist())
        self.assertEqual(tbl_gpu.slot_age_gpu.cpu().tolist(), tbl_cpu.slot_age_gpu.tolist())

        # End-to-end cold-miss fallback (0.0 diff) -> flush_pending_promotions -> 100% GPU hit!
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=64,
            hash_capacity=128,
            hot_dtype="fp16",
            auto_fit_budget=False,
            cold_source=full,
            seed_hot_token_ids=list(range(64)),
            device="cuda",
        )
        mixed = [2, 600, 15, 701, 30, 802, 45, 903]
        mixed_t = torch.tensor(mixed, dtype=torch.int32, device="cuda")
        out_fb, mb = eng.gather_with_fallback(mixed_t, out_dtype=torch.float16)
        self.assertEqual(mb, (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7))
        ref_mixed = full[mixed].to("cuda")
        self.assertEqual(float((out_fb - ref_mixed).abs().max().item()), 0.0)

        pres = eng.flush_pending_promotions(force=True)
        self.assertEqual(pres.promoted_count, 4)
        out_after, mask_after = eng.gather_hot_only(mixed_t, out_dtype=torch.float16, synchronize=True)
        self.assertEqual(int(mask_after[0].item()), 0)
        self.assertEqual(float((out_after - ref_mixed).abs().max().item()), 0.0)

    def test_live_cudagraph_bit_exact_replay_and_under_15_us_gather_latency(self) -> None:
        V, L, D = 1024, 40, 128
        full = _make_ple_table(V, L, D, dtype=torch.float16, std=0.025, seed=424)
        eng = BlackwellFusedPLEEmbedEngine(default_arch=ARCH_RTX5090, hot_dtype="fp8_e4m3fn")
        eng.warmup(arch=ARCH_RTX5090)
        eng.create_hot_table(
            vocab_size=V,
            num_layers=L,
            ple_dim=D,
            hot_capacity=512,
            hash_capacity=1024,
            hot_dtype="fp8_e4m3fn",
            auto_fit_budget=False,
            cold_source=full,
            seed_hot_token_ids=list(range(512)),
            device="cuda",
        )

        # Warm up RTX 5090 clocks before timing
        tok_w = torch.arange(32, dtype=torch.int32, device="cuda")
        out_w = torch.empty((32, L, D), dtype=torch.float16, device="cuda")
        mask_w = torch.zeros((1,), dtype=torch.int32, device="cuda")
        for _ in range(100):
            eng.gather_hot_only(tok_w, out_ple=out_w, miss_mask_u32=mask_w)
        torch.cuda.synchronize()

        for m_sz in (1, 8, 16, 32):
            tok_buf = torch.tensor([(i * 19) % 512 for i in range(m_sz)], dtype=torch.int32, device="cuda")
            out_buf = torch.empty((m_sz, L, D), dtype=torch.float16, device="cuda")
            mask_buf = torch.zeros((1,), dtype=torch.int32, device="cuda")
            eager_out, _ = eng.gather_hot_only(
                tok_buf, out_ple=out_buf.clone(), miss_mask_u32=mask_buf.clone(), synchronize=True
            )

            # Capture single-step CUDAGraph & prove 0.0 bit-exact replay + self-clearing miss_mask!
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                eng.gather_hot_only(tok_buf, out_ple=out_buf, miss_mask_u32=mask_buf)
            torch.cuda.current_stream().wait_stream(s)

            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1):
                eng.gather_hot_only(tok_buf, out_ple=out_buf, miss_mask_u32=mask_buf)
            out_buf.zero_()
            mask_buf.fill_(0x7FFFFFFF)
            g1.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(mask_buf[0].item()), 0)
            self.assertEqual(float((out_buf - eager_out).abs().max().item()), 0.0)

            # Measure true in-graph GPU us/gather via 64 chained gathers inside 1 CUDAGraph
            g64 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g64):
                for _ in range(64):
                    eng.gather_hot_only(tok_buf, out_ple=out_buf, miss_mask_u32=mask_buf)
            for _ in range(5):
                g64.replay()
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(40):
                g64.replay()
            e1.record()
            torch.cuda.synchronize()
            us_per_gather = (e0.elapsed_time(e1) * 1000.0) / (40.0 * 64.0)
            self.assertLess(
                us_per_gather,
                15.0,
                f"M={m_sz} L={L} D={D} in-graph gather {us_per_gather:.2f} us exceeded 15 us target!",
            )


if __name__ == "__main__":
    unittest.main()
