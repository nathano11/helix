"""Wave 39E Tests: Real `ptxas`-Verified Blackwell Flash-Decode `.cubin` Directly Over
Packed FP8-E4M3 & NVFP4-E2M1 Paged KV Cache.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090
(`sm_120a`, strictly `< 12 MB` VRAM):
  1. Strict LF (`CR=0`) line endings, zero unregistered env tokens, and strictly lazy
     `torch` / `triton` / `numpy` imports verified in a fresh subprocess.
  2. Real `ptxas` compilation for BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8) across
     `D_head in (64, 128, 256)` into valid ELF64 `EM_CUDA` `.cubin` binaries with strictly
     `0 B` local-memory spill (`lmem_bytes == 0, stack_frame_bytes == 0,
     spill_store_bytes == 0, spill_load_bytes == 0`), plus SHA-256 disk/memory cache hits.
  3. Exact FP8-E4M3fn & NVFP4-E2M1 pack/unpack roundtrips, HBM compression ratios, fail-closed
     negative controls, independent FP64 CPU reference parity (including non-aligned lengths,
     permuted `block_table`, `B=2`, `L=0`, empty Split-KV partitions), and mocked driver ABI.
  4. Live RTX 5090 (`sm_120a`, `< 12 MB` VRAM) exact FP64 dequantized parity (`<= 1e-4`),
     BF16 KV fidelity (`<= 5e-3`, `cosine >= 0.999`) across GQA `H_q=16, H_kv=2, D=128` at
     `L=128, 1024, 4096`, non-aligned lengths, `page_size=16/64`, `D=64/128/256`, `CUDAGraph`
     capture & dynamic `seq_len_gpu` replay invariance, and real measured `us` / `GB/s` speedup!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_fp8_nvfp4_kv_attention_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_FP8_GROUP_SIZE,
    DEFAULT_HEAD_DIM,
    DEFAULT_NVFP4_GROUP_SIZE,
    DEFAULT_PAGE_SIZE,
    E2M1_TABLE_VALUES,
    ELFCLASS64,
    EM_CUDA,
    FLAG_OUT_BF16,
    FLAG_Q_BF16,
    FLAG_WRITE_PARTIAL,
    KV_QUANT_CUBIN_KERNELS,
    SUPPORTED_HEAD_DIMS,
    BlackwellQuantKVAttentionCubinEngine,
    LoadedCubinKernel,
    PagedFP8KVCache,
    PagedNVFP4KVCache,
    dequantize_fp8_e4m3_paged_kv,
    dequantize_nvfp4_e2m1_paged_kv,
    discover_ptxas,
    emit_flash_decode_fp8_kv_ptx,
    emit_flash_decode_nvfp4_kv_ptx,
    emit_flash_decode_splitkv_merge_ptx,
    emit_kv_quant_kernel_ptx,
    is_cuda_visible_env_enabled,
    quantize_fp8_e4m3_paged_kv,
    quantize_nvfp4_e2m1_paged_kv,
    ref_flash_decode_fp8_kv_f32,
    ref_flash_decode_nvfp4_kv_f32,
    ref_flash_decode_splitkv_merge_f32,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_fp8_nvfp4_kv_attention_cubin.py"
TEST_FILE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Independent PyTorch FP64 Reference Helpers (Zero Shared Code With Module!)
# ---------------------------------------------------------------------------
def _indep_gqa_attention_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    seq_lens: list[int] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Independent FP64 GQA attention over dense `q [B, H_q, D]`, `k,v [B, H_kv, L, D]`."""
    qd = q.detach().to(device="cpu", dtype=torch.float64)
    kd = k.detach().to(device="cpu", dtype=torch.float64)
    vd = v.detach().to(device="cpu", dtype=torch.float64)
    b, h_q, d = qd.shape
    h_kv = kd.shape[1]
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    out = torch.zeros((b, h_q, d), dtype=torch.float64)
    for bi in range(b):
        sl = int(kd.shape[2]) if seq_lens is None else int(seq_lens[bi])
        if sl <= 0:
            continue
        k_exp = kd[bi, :, :sl, :].repeat_interleave(gqa, dim=0)  # [H_q, sl, D]
        v_exp = vd[bi, :, :sl, :].repeat_interleave(gqa, dim=0)
        scores = torch.einsum("hd,hld->hl", qd[bi], k_exp) * eff_scale
        probs = torch.softmax(scores, dim=-1)
        out[bi] = torch.einsum("hl,hld->hd", probs, v_exp)
    return out.float()


def _make_realistic_llm_qkv(
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    seq_len: int = 128,
    head_dim: int = 128,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic structured LLM GQA Q/K/V tensors in BF16 (coherent semantic clusters)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    gqa = num_q_heads // num_kv_heads
    rank = 8
    basis_k = torch.randn((1, num_kv_heads, rank, head_dim), generator=gen) * 0.20
    basis_v = torch.randn((1, num_kv_heads, rank, head_dim), generator=gen) * 0.14
    # Positive-mean cluster affinities mirror real LLM post-RMSNorm semantic topic distributions
    coeff = (torch.randn((1, num_kv_heads, seq_len, rank), generator=gen) * 0.45 + 0.55) / math.sqrt(float(rank))
    k = (coeff @ basis_k + 0.025 * torch.randn((1, num_kv_heads, seq_len, head_dim), generator=gen)).to(torch.bfloat16)
    v = (coeff @ basis_v + 0.020 * torch.randn((1, num_kv_heads, seq_len, head_dim), generator=gen)).to(torch.bfloat16)
    q_coeff = torch.randn((1, num_q_heads, 1, rank), generator=gen) * 0.6 + 0.4
    q = (
        q_coeff @ basis_k.repeat_interleave(gqa, dim=1)
        + 0.04 * torch.randn((1, num_q_heads, 1, head_dim), generator=gen)
    ).to(torch.bfloat16).squeeze(2)
    return q, k, v


def _move_fp8_cache_to_cuda(cache: PagedFP8KVCache) -> PagedFP8KVCache:
    return PagedFP8KVCache(
        k_pages=cache.k_pages.cuda().contiguous(),
        v_pages=cache.v_pages.cuda().contiguous(),
        k_scales=cache.k_scales.cuda().contiguous(),
        v_scales=cache.v_scales.cuda().contiguous(),
        block_table=cache.block_table.cuda().contiguous(),
        seq_len_gpu=cache.seq_len_gpu.cuda().contiguous(),
        page_size=cache.page_size,
        head_dim=cache.head_dim,
        num_kv_heads=cache.num_kv_heads,
        group_size=cache.group_size,
    )


def _move_nvfp4_cache_to_cuda(cache: PagedNVFP4KVCache) -> PagedNVFP4KVCache:
    return PagedNVFP4KVCache(
        k_pages=cache.k_pages.cuda().contiguous(),
        v_pages=cache.v_pages.cuda().contiguous(),
        k_scales=cache.k_scales.cuda().contiguous(),
        v_scales=cache.v_scales.cuda().contiguous(),
        block_table=cache.block_table.cuda().contiguous(),
        seq_len_gpu=cache.seq_len_gpu.cuda().contiguous(),
        page_size=cache.page_size,
        head_dim=cache.head_dim,
        num_kv_heads=cache.num_kv_heads,
        group_size=cache.group_size,
    )


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Strict LF (CR=0), & Fresh-Subprocess Lazy Import Checks
# ---------------------------------------------------------------------------
class TestHygieneAndLazyImports(unittest.TestCase):
    def test_strict_lf_line_endings_cr_zero(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{path.name} contains CR bytes!")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Found unregistered env tokens: {tokens}")

    def test_strictly_lazy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_fp8_nvfp4_kv_attention_cubin as m; "
            "loaded = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert loaded == [], f'Eager heavy imports found: {loaded}'; "
            "ptx1 = m.emit_flash_decode_fp8_kv_ptx(); "
            "ptx2 = m.emit_flash_decode_nvfp4_kv_ptx(); "
            "ptx3 = m.emit_flash_decode_splitkv_merge_ptx(); "
            "loaded2 = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert loaded2 == [], f'PTX emission triggered heavy imports: {loaded2}'; "
            "assert 'cvt.rn.f16x2.e4m3x2' in ptx1; "
            "assert 'prmt.b32' in ptx2; "
            "assert 'hlx_flash_decode_splitkv_merge_f32' in ptx3; "
            "print('LAZY_OK')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LAZY_OK", proc.stdout)


# ---------------------------------------------------------------------------
# 2. Real `ptxas` Compilation (`sm_120a` PTX 8.7 + `sm_121a` PTX 8.8, 0 B Spill)
# ---------------------------------------------------------------------------
class TestRealPTXASCompilation(unittest.TestCase):
    def test_ptx_contains_native_blackwell_instructions(self) -> None:
        for d in SUPPORTED_HEAD_DIMS:
            ptx_fp8 = emit_flash_decode_fp8_kv_ptx(arch=ARCH_RTX5090, head_dim=d)
            self.assertIn(".version 8.7", ptx_fp8)
            self.assertIn(".target sm_120a", ptx_fp8)
            self.assertIn("hlx_flash_decode_fp8_kv_f32", ptx_fp8)
            self.assertIn("cvt.rn.f16x2.e4m3x2", ptx_fp8)
            self.assertIn("shfl.sync.bfly.b32", ptx_fp8)

            ptx_nv4 = emit_flash_decode_nvfp4_kv_ptx(arch=ARCH_DGX_SPARK, head_dim=d)
            self.assertIn(".version 8.8", ptx_nv4)
            self.assertIn(".target sm_121a", ptx_nv4)
            self.assertIn("hlx_flash_decode_nvfp4_kv_f32", ptx_nv4)
            self.assertIn("prmt.b32", ptx_nv4)
            self.assertIn("shfl.sync.bfly.b32", ptx_nv4)

        ptx_m = emit_flash_decode_splitkv_merge_ptx(arch=ARCH_DGX_SPARK)
        self.assertIn(".version 8.8", ptx_m)
        self.assertIn("hlx_flash_decode_splitkv_merge_f32", ptx_m)

        with self.assertRaises(ValueError):
            emit_kv_quant_kernel_ptx("nonexistent_kernel")
        with self.assertRaises(ValueError):
            emit_flash_decode_fp8_kv_ptx(head_dim=96)

    def test_real_ptxas_sm120a_and_sm121a_zero_spill_all_kernels(self) -> None:
        ptxas_120 = discover_ptxas(arch=ARCH_RTX5090)
        ptxas_121 = discover_ptxas(arch=ARCH_DGX_SPARK)
        if ptxas_120 is None or ptxas_121 is None:
            self.skipTest("ptxas supporting sm_120a & sm_121a not available on this host")

        with tempfile.TemporaryDirectory(prefix="wave39e_cubin_cache_") as td:
            with BlackwellQuantKVAttentionCubinEngine(cache_dir=td) as eng:
                report = eng.verify_all_architectures(
                    head_dims=SUPPORTED_HEAD_DIMS,
                    archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
                    use_cache=False,
                )
                self.assertTrue(report["all_zero_spill"])
                for arch, expected_ptx_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                    self.assertIn(arch, report["archs"])
                    arch_map = report["archs"][arch]
                    for d in SUPPORTED_HEAD_DIMS:
                        for kname in (
                            f"hlx_flash_decode_fp8_kv_f32_d{d}",
                            f"hlx_flash_decode_nvfp4_kv_f32_d{d}",
                        ):
                            st = arch_map[kname]
                            self.assertEqual(st["ptx_version"], expected_ptx_ver)
                            self.assertEqual(st["elf_class"], ELFCLASS64)
                            self.assertEqual(st["elf_machine"], EM_CUDA)
                            self.assertEqual(st["lmem_bytes"], 0)
                            self.assertEqual(st["stack_frame_bytes"], 0)
                            self.assertEqual(st["spill_store_bytes"], 0)
                            self.assertEqual(st["spill_load_bytes"], 0)
                            self.assertTrue(st["zero_spill"])
                            self.assertGreater(st["registers"], 0)
                            self.assertLessEqual(st["registers"], 64)
                    st_m = arch_map["hlx_flash_decode_splitkv_merge_f32"]
                    self.assertEqual(st_m["lmem_bytes"], 0)
                    self.assertEqual(st_m["spill_store_bytes"], 0)
                    self.assertEqual(st_m["spill_load_bytes"], 0)
                    self.assertTrue(st_m["zero_spill"])

                # Verify SHA-256 disk & memory cache hits
                a_cold = eng.compile_kernel("hlx_flash_decode_fp8_kv_f32", head_dim=128, use_cache=True)
                self.assertEqual(validate_cubin_elf(a_cold.cubin_bytes)["elf_machine"], EM_CUDA)
                eng.assembler.clear_memory_cache()
                eng._artifacts.clear()
                a_disk = eng.compile_kernel("hlx_flash_decode_fp8_kv_f32", head_dim=128, use_cache=True)
                self.assertTrue(a_disk.cache_hit)
                self.assertEqual(a_disk.cache_layer, "disk")
                self.assertEqual(a_disk.cubin_sha256, a_cold.cubin_sha256)

                eng._artifacts.clear()
                a_mem = eng.compile_kernel("hlx_flash_decode_fp8_kv_f32", head_dim=128, use_cache=True)
                self.assertTrue(a_mem.cache_hit)
                self.assertEqual(a_mem.cache_layer, "memory")


# ---------------------------------------------------------------------------
# 3. Quantization, HBM Traffic Reduction, CPU Reference Parity, & Mocked ABI
# ---------------------------------------------------------------------------
class TestQuantizationAndCPUReference(unittest.TestCase):
    def test_e2m1_all_16_levels_exact_pack_unpack_roundtrip(self) -> None:
        # Build exact 64-dim vector containing all 16 E2M1 levels repeated x4 with scale=1.0
        vals = torch.tensor(E2M1_TABLE_VALUES, dtype=torch.float32)
        # Scale up by 1.0 -> amax = 6.0 -> scale = 1.0 exactly representable in FP16!
        x = vals.repeat(4).reshape(1, 1, 1, 64)
        cache = quantize_nvfp4_e2m1_paged_kv(x, x, page_size=16, group_size=16)
        k_dq, v_dq = dequantize_nvfp4_e2m1_paged_kv(cache, as_float64=False)
        self.assertLessEqual(float((k_dq - x).abs().max().item()), 1e-6)
        self.assertLessEqual(float((v_dq - x).abs().max().item()), 1e-6)

    def test_compression_ratios_and_hbm_traffic_math(self) -> None:
        k = torch.randn(1, 2, 1024, 128, dtype=torch.bfloat16) * 0.2
        v = torch.randn(1, 2, 1024, 128, dtype=torch.bfloat16) * 0.2

        fp8_c = quantize_fp8_e4m3_paged_kv(k, v, page_size=16, group_size=128)
        self.assertAlmostEqual(fp8_c.payload_compression_ratio(), 2.0, places=6)
        self.assertGreater(fp8_c.compression_ratio(), 1.95)
        self.assertEqual(fp8_c.bf16_equivalent_bytes(1024), 2 * 2 * 1024 * 128 * 2)
        self.assertLess(fp8_c.kv_bytes_for_seq_len(1024), fp8_c.bf16_equivalent_bytes(1024) * 0.52)

        nv4_g16 = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=16)
        self.assertAlmostEqual(nv4_g16.payload_compression_ratio(), 4.0, places=6)
        self.assertAlmostEqual(nv4_g16.compression_ratio(), 3.2, places=6)
        self.assertEqual(nv4_g16.payload_bytes_for_seq_len(1024) * 4, nv4_g16.bf16_equivalent_bytes(1024))

        nv4_g32 = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=32)
        self.assertGreater(nv4_g32.compression_ratio(), 3.55)
        nv4_g64 = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=64)
        self.assertGreater(nv4_g64.compression_ratio(), 3.75)

    def test_fail_closed_validation(self) -> None:
        k = torch.randn(1, 2, 32, 128)
        v = torch.randn(1, 2, 32, 128)
        k_nan = k.clone()
        k_nan[0, 0, 3, 7] = float("nan")
        with self.assertRaises(ValueError):
            quantize_fp8_e4m3_paged_kv(k_nan, v)
        with self.assertRaises(ValueError):
            quantize_nvfp4_e2m1_paged_kv(k_nan, v)
        with self.assertRaises(ValueError):
            quantize_fp8_e4m3_paged_kv(k, v, block_table=torch.tensor([[-1, 0]], dtype=torch.int32))
        with self.assertRaises(ValueError):
            quantize_nvfp4_e2m1_paged_kv(k, v, group_size=12)

    def test_cpu_reference_parity_nonaligned_permuted_multibatch_and_numpy(self) -> None:
        torch.manual_seed(123)
        # B=2, H_q=8, H_kv=2, D=128, non-aligned L=37 with permuted block_table & differing seq_len_gpu!
        q = torch.randn(2, 8, 128, dtype=torch.float32) * 0.3
        k = torch.randn(2, 2, 37, 128, dtype=torch.float32) * 0.3
        v = torch.randn(2, 2, 37, 128, dtype=torch.float32) * 0.3
        # Add an all-zero token to verify scale == 0.0 handling
        k[1, :, 11, :] = 0.0
        v[1, :, 11, :] = 0.0
        bt = torch.tensor([[5, 2, 0], [4, 1, 3]], dtype=torch.int32)

        fp8_c = quantize_fp8_e4m3_paged_kv(k, v, page_size=16, group_size=64, block_table=bt)
        fp8_c.seq_len_gpu = torch.tensor([37, 19], dtype=torch.int32)
        k_dq_fp8, v_dq_fp8 = dequantize_fp8_e4m3_paged_kv(fp8_c, seq_len=37, as_float64=True)
        indep_fp8 = _indep_gqa_attention_fp64(q, k_dq_fp8, v_dq_fp8, seq_lens=[37, 19])
        out_fp8 = ref_flash_decode_fp8_kv_f32(q, fp8_c)
        self.assertLessEqual(float((out_fp8 - indep_fp8).abs().max().item()), 1e-6)

        nv4_c = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=16, block_table=bt)
        nv4_c.seq_len_gpu = torch.tensor([37, 19], dtype=torch.int32)
        k_dq_nv4, v_dq_nv4 = dequantize_nvfp4_e2m1_paged_kv(nv4_c, seq_len=37, as_float64=True)
        indep_nv4 = _indep_gqa_attention_fp64(q, k_dq_nv4, v_dq_nv4, seq_lens=[37, 19])
        out_nv4 = ref_flash_decode_nvfp4_kv_f32(q, nv4_c)
        self.assertLessEqual(float((out_nv4 - indep_nv4).abs().max().item()), 1e-6)

        # Pure NumPy CPU path (no torch tensors in inputs!)
        fp8_np = quantize_fp8_e4m3_paged_kv(k.numpy(), v.numpy(), page_size=16, group_size=64, block_table=bt.numpy())
        fp8_np.seq_len_gpu = np.asarray([37, 19], dtype=np.int32)
        out_fp8_np = ref_flash_decode_fp8_kv_f32(q.numpy(), fp8_np)
        self.assertLessEqual(float(np.max(np.abs(out_fp8_np - indep_fp8.numpy()))), 1e-5)

        nv4_np = quantize_nvfp4_e2m1_paged_kv(k.numpy(), v.numpy(), page_size=16, group_size=16, block_table=bt.numpy())
        nv4_np.seq_len_gpu = np.asarray([37, 19], dtype=np.int32)
        out_nv4_np = ref_flash_decode_nvfp4_kv_f32(q.numpy(), nv4_np)
        self.assertLessEqual(float(np.max(np.abs(out_nv4_np - indep_nv4.numpy()))), 1e-6)

        # L=0 empty sequence returns exact zeros
        fp8_c.seq_len_gpu = torch.tensor([0, 0], dtype=torch.int32)
        self.assertEqual(float(ref_flash_decode_fp8_kv_f32(q, fp8_c).abs().max().item()), 0.0)

    def test_splitkv_merge_cpu_empty_and_nan_inactive_splits(self) -> None:
        pm = torch.tensor([[[1.0, float("-inf"), 2.5, float("-inf")]]], dtype=torch.float32)
        pl = torch.tensor([[[2.0, 0.0, 3.0, 0.0]]], dtype=torch.float32)
        po = torch.zeros((1, 1, 4, 8), dtype=torch.float32)
        po[0, 0, 0] = 2.0
        po[0, 0, 1] = float("nan")  # inactive split -> must be ignored!
        po[0, 0, 2] = 6.0
        po[0, 0, 3] = float("inf")
        out = ref_flash_decode_splitkv_merge_f32(pm, pl, po)
        w0 = math.exp(1.0 - 2.5)
        w2 = 1.0
        expected = (w0 * 2.0 + w2 * 6.0) / (w0 * 2.0 + w2 * 3.0)
        self.assertTrue(bool(torch.isfinite(out).all().item()))
        self.assertLessEqual(float((out - expected).abs().max().item()), 1e-6)

    def test_cpu_bf16_fidelity_realistic_llm_qkv(self) -> None:
        for L in (128, 1024):
            q, k, v = _make_realistic_llm_qkv(seq_len=L, seed=2026 + L)
            ref_bf16 = _indep_gqa_attention_fp64(q, k, v)
            fp8_c = quantize_fp8_e4m3_paged_kv(k, v, page_size=16, group_size=128)
            nv4_c = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=16)
            o_fp8 = ref_flash_decode_fp8_kv_f32(q.float(), fp8_c, out_dtype=torch.float32)
            o_nv4 = ref_flash_decode_nvfp4_kv_f32(q.float(), nv4_c, out_dtype=torch.float32)
            self.assertLessEqual(float((o_fp8 - ref_bf16).abs().max().item()), 5e-3)
            self.assertGreaterEqual(float(F.cosine_similarity(o_fp8.flatten(), ref_bf16.flatten(), dim=0).item()), 0.999)
            self.assertLessEqual(float((o_nv4 - ref_bf16).abs().max().item()), 5e-3)
            self.assertGreaterEqual(float(F.cosine_similarity(o_nv4.flatten(), ref_bf16.flatten(), dim=0).item()), 0.999)

    def test_mocked_cuda_driver_launch_geometry_and_abi(self) -> None:
        q = torch.randn(1, 16, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 256, 128, dtype=torch.bfloat16) * 0.2
        v = torch.randn(1, 2, 256, 128, dtype=torch.bfloat16) * 0.2
        fp8_c = quantize_fp8_e4m3_paged_kv(k, v, page_size=16, group_size=128)
        nv4_c = quantize_nvfp4_e2m1_paged_kv(k, v, page_size=16, group_size=16)

        launches: list[tuple[str, tuple[int, int, int], tuple[int, int, int], list[int]]] = []

        def _fake_launch(loaded, *, grid, block, kernel_args, shared_mem_bytes=0, stream=None, synchronize=False):
            launches.append((loaded.kernel_name, grid, block, [int(a.value) if hasattr(a, "value") and isinstance(a.value, int) else 0 for a in kernel_args]))

        with BlackwellQuantKVAttentionCubinEngine() as eng:
            fake_fp8 = LoadedCubinKernel("hlx_flash_decode_fp8_kv_f32", "aa", ARCH_RTX5090, 1, 10)
            fake_nv4 = LoadedCubinKernel("hlx_flash_decode_nvfp4_kv_f32", "bb", ARCH_RTX5090, 2, 20)
            fake_m = LoadedCubinKernel("hlx_flash_decode_splitkv_merge_f32", "cc", ARCH_RTX5090, 3, 30)

            def _fake_load(name, *, head_dim=128, arch=None):
                return {"hlx_flash_decode_fp8_kv_f32": fake_fp8, "hlx_flash_decode_nvfp4_kv_f32": fake_nv4, "hlx_flash_decode_splitkv_merge_f32": fake_m}[name]

            with (
                mock.patch.object(eng, "_should_dispatch_cuda", return_value=True),
                mock.patch.object(eng, "_ensure_loaded", side_effect=_fake_load),
                mock.patch.object(eng.executor, "launch_kernel", side_effect=_fake_launch),
            ):
                # 1) split_k=1 -> single direct launch (no merge!)
                eng.flash_decode_fp8(q, fp8_c, split_k=1)
                self.assertEqual(len(launches), 1)
                name, grid, block, vals = launches[0]
                self.assertEqual(name, "hlx_flash_decode_fp8_kv_f32")
                self.assertEqual(grid, (1, 2, 1))
                self.assertEqual(block, (256, 1, 1))  # 8 warps = 8 Q heads per KV head!
                self.assertEqual(vals[-1], FLAG_Q_BF16 | FLAG_OUT_BF16)

                # 2) split_k=16 -> 2 launches (NVFP4 Flash-Decode + SplitKV-Merge!)
                launches.clear()
                eng.flash_decode_nvfp4(q, nv4_c, split_k=16)
                self.assertEqual(len(launches), 2)
                self.assertEqual(launches[0][0], "hlx_flash_decode_nvfp4_kv_f32")
                self.assertEqual(launches[0][1], (16, 2, 1))
                self.assertEqual(launches[0][2], (256, 1, 1))
                self.assertEqual(launches[0][3][-1], FLAG_Q_BF16 | FLAG_OUT_BF16 | FLAG_WRITE_PARTIAL)
                self.assertEqual(launches[1][0], "hlx_flash_decode_splitkv_merge_f32")
                self.assertEqual(launches[1][1], (16, 1, 1))
                self.assertEqual(launches[1][2], (128, 1, 1))


# ---------------------------------------------------------------------------
# 4. Live RTX 5090 (`sm_120a`, < 12 MB VRAM) Parity, CUDAGraph & Speedup Proof
# ---------------------------------------------------------------------------
def _live_cuda_ready() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


@unittest.skipUnless(_live_cuda_ready(), "Live CUDA GPU disabled or unavailable")
class TestLiveRTX5090CudaProof(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def test_live_exact_parity_gqa_16_2_d128_l128_1024_4096_and_bf16_fidelity(self) -> None:
        with BlackwellQuantKVAttentionCubinEngine() as eng:
            for page_size in (16, 64):
                for seq_len in (128, 1024, 4096):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    q_cpu, k_cpu, v_cpu = _make_realistic_llm_qkv(
                        num_q_heads=16, num_kv_heads=2, seq_len=seq_len, head_dim=128, seed=100 + seq_len + page_size
                    )
                    n_pages = (seq_len + page_size - 1) // page_size
                    perm = torch.randperm(n_pages, dtype=torch.int32).unsqueeze(0)

                    fp8_cpu = quantize_fp8_e4m3_paged_kv(k_cpu, v_cpu, page_size=page_size, group_size=128, block_table=perm)
                    nv4_cpu = quantize_nvfp4_e2m1_paged_kv(k_cpu, v_cpu, page_size=page_size, group_size=16, block_table=perm)

                    ref_fp8_dq = ref_flash_decode_fp8_kv_f32(q_cpu.float(), fp8_cpu, out_dtype=torch.float32)
                    ref_nv4_dq = ref_flash_decode_nvfp4_kv_f32(q_cpu.float(), nv4_cpu, out_dtype=torch.float32)
                    ref_bf16 = _indep_gqa_attention_fp64(q_cpu, k_cpu, v_cpu)

                    q_gpu = q_cpu.cuda().contiguous()
                    fp8_gpu = _move_fp8_cache_to_cuda(fp8_cpu)
                    out_fp8 = eng.flash_decode_fp8(q_gpu, fp8_gpu, out_dtype=torch.float32, synchronize=True).cpu()
                    del fp8_gpu

                    nv4_gpu = _move_nvfp4_cache_to_cuda(nv4_cpu)
                    out_nv4 = eng.flash_decode_nvfp4(q_gpu, nv4_gpu, out_dtype=torch.float32, synchronize=True).cpu()
                    del nv4_gpu, q_gpu

                    peak_mb = torch.cuda.max_memory_allocated() / 1e6
                    self.assertLess(peak_mb, 12.0, f"Exceeded 12 MB VRAM budget: {peak_mb:.2f} MB")

                    # Exact parity vs FP64 dequantized KV <= 1e-4
                    self.assertLessEqual(float((out_fp8 - ref_fp8_dq).abs().max().item()), 1e-4)
                    self.assertLessEqual(float((out_nv4 - ref_nv4_dq).abs().max().item()), 1e-4)

                    # Fidelity vs original BF16 KV: max_abs_err <= 5e-3 AND cosine >= 0.999
                    self.assertLessEqual(float((out_fp8 - ref_bf16).abs().max().item()), 5e-3)
                    self.assertGreaterEqual(float(F.cosine_similarity(out_fp8.flatten(), ref_bf16.flatten(), dim=0).item()), 0.999)
                    self.assertLessEqual(float((out_nv4 - ref_bf16).abs().max().item()), 5e-3)
                    self.assertGreaterEqual(float(F.cosine_similarity(out_nv4.flatten(), ref_bf16.flatten(), dim=0).item()), 0.999)

    def test_live_nonaligned_lengths_edge_cases_and_head_dims(self) -> None:
        torch.manual_seed(777)
        with BlackwellQuantKVAttentionCubinEngine() as eng:
            # 1) Non-aligned lengths (including L=0, L=1, L < split_k, odd tails, split_k=1 direct & split_k=16 merge)
            for seq_len, split_k in ((0, 8), (1, 1), (1, 8), (7, 16), (15, 1), (17, 4), (63, 8), (129, 16), (1003, 32)):
                q_cpu = torch.randn(1, 16, 128, dtype=torch.float32) * 0.35
                k_cpu = torch.randn(1, 2, max(1, seq_len), 128, dtype=torch.float32) * 0.35
                v_cpu = torch.randn(1, 2, max(1, seq_len), 128, dtype=torch.float32) * 0.35
                n_pages = (max(1, seq_len) + 15) // 16
                perm = torch.randperm(n_pages, dtype=torch.int32).unsqueeze(0)

                fp8_cpu = quantize_fp8_e4m3_paged_kv(k_cpu, v_cpu, page_size=16, group_size=64, block_table=perm)
                nv4_cpu = quantize_nvfp4_e2m1_paged_kv(k_cpu, v_cpu, page_size=16, group_size=16, block_table=perm)
                fp8_cpu.seq_len_gpu.fill_(seq_len)
                nv4_cpu.seq_len_gpu.fill_(seq_len)

                ref_fp8 = ref_flash_decode_fp8_kv_f32(q_cpu, fp8_cpu)
                ref_nv4 = ref_flash_decode_nvfp4_kv_f32(q_cpu, nv4_cpu)

                q_gpu = q_cpu.cuda()
                out_fp8 = eng.flash_decode_fp8(q_gpu, _move_fp8_cache_to_cuda(fp8_cpu), split_k=split_k, synchronize=True).cpu()
                out_nv4 = eng.flash_decode_nvfp4(q_gpu, _move_nvfp4_cache_to_cuda(nv4_cpu), split_k=split_k, synchronize=True).cpu()
                self.assertLessEqual(float((out_fp8 - ref_fp8).abs().max().item()), 1e-4, f"FP8 L={seq_len} sk={split_k}")
                self.assertLessEqual(float((out_nv4 - ref_nv4).abs().max().item()), 1e-4, f"NVFP4 L={seq_len} sk={split_k}")

            # 2) D_head = 64 and D_head = 256 (Qwen4 256-dim heads) + B = 2 multi-batch differing lengths!
            for d_head in (64, 256):
                q_cpu = torch.randn(2, 16, d_head, dtype=torch.bfloat16)
                k_cpu = torch.randn(2, 2, 145, d_head, dtype=torch.bfloat16) * 0.3
                v_cpu = torch.randn(2, 2, 145, d_head, dtype=torch.bfloat16) * 0.3
                fp8_cpu = quantize_fp8_e4m3_paged_kv(k_cpu, v_cpu, page_size=16, group_size=64)
                nv4_cpu = quantize_nvfp4_e2m1_paged_kv(k_cpu, v_cpu, page_size=16, group_size=16)
                fp8_cpu.seq_len_gpu = torch.tensor([145, 73], dtype=torch.int32)
                nv4_cpu.seq_len_gpu = torch.tensor([145, 73], dtype=torch.int32)

                ref_fp8 = ref_flash_decode_fp8_kv_f32(q_cpu.float(), fp8_cpu, out_dtype=torch.float32)
                ref_nv4 = ref_flash_decode_nvfp4_kv_f32(q_cpu.float(), nv4_cpu, out_dtype=torch.float32)
                q_gpu = q_cpu.cuda()
                out_fp8 = eng.flash_decode_fp8(q_gpu, _move_fp8_cache_to_cuda(fp8_cpu), split_k=8, out_dtype=torch.float32, synchronize=True).cpu()
                out_nv4 = eng.flash_decode_nvfp4(q_gpu, _move_nvfp4_cache_to_cuda(nv4_cpu), split_k=8, out_dtype=torch.float32, synchronize=True).cpu()
                self.assertLessEqual(float((out_fp8 - ref_fp8).abs().max().item()), 1e-4, f"FP8 D={d_head}")
                self.assertLessEqual(float((out_nv4 - ref_nv4).abs().max().item()), 1e-4, f"NVFP4 D={d_head}")

            # 3) Direct splitkv_merge GPU parity with NaN in inactive splits & split_k=300 fallback (> 256)
            for sk in (16, 300):
                pm = torch.randn(1, 16, sk, device="cuda", dtype=torch.float32)
                pl = torch.rand(1, 16, sk, device="cuda", dtype=torch.float32) + 0.1
                po = torch.randn(1, 16, sk, 128, device="cuda", dtype=torch.float32)
                # Mark every 5th split empty with -inf / NaN to prove NaN-safe empty split masking
                pl[:, :, ::5] = 0.0
                pm[:, :, ::5] = float("-inf")
                po[:, :, ::5, :] = float("nan")
                got = eng.splitkv_merge(pm, pl, po, synchronize=True).cpu()
                ref = ref_flash_decode_splitkv_merge_f32(pm.cpu(), pl.cpu(), po.cpu())
                self.assertTrue(bool(torch.isfinite(got).all().item()))
                self.assertLessEqual(float((got - ref).abs().max().item()), 1e-4)

            self.assertLess(torch.cuda.max_memory_allocated() / 1e6, 12.0)

    def test_live_cudagraph_capture_and_dynamic_seq_len_replay_invariance(self) -> None:
        torch.manual_seed(909)
        max_len = 1024
        page_size = 16
        split_k = 32
        q_cpu = torch.randn(1, 16, 128, dtype=torch.bfloat16)
        k_cpu = torch.randn(1, 2, max_len, 128, dtype=torch.bfloat16) * 0.3
        v_cpu = torch.randn(1, 2, max_len, 128, dtype=torch.bfloat16) * 0.3
        perm = torch.randperm(max_len // page_size, dtype=torch.int32).unsqueeze(0)

        fp8_cpu = quantize_fp8_e4m3_paged_kv(k_cpu, v_cpu, page_size=page_size, group_size=128, block_table=perm)
        nv4_cpu = quantize_nvfp4_e2m1_paged_kv(k_cpu, v_cpu, page_size=page_size, group_size=16, block_table=perm)

        with BlackwellQuantKVAttentionCubinEngine() as eng:
            q_static = q_cpu.cuda().contiguous()
            ws = eng.allocate_workspace(batch_size=1, num_q_heads=16, split_k=split_k, head_dim=128, device="cuda")

            for mode, cpu_cache, move_fn, run_fn, ref_fn in (
                ("fp8", fp8_cpu, _move_fp8_cache_to_cuda, eng.flash_decode_fp8, ref_flash_decode_fp8_kv_f32),
                ("nvfp4", nv4_cpu, _move_nvfp4_cache_to_cuda, eng.flash_decode_nvfp4, ref_flash_decode_nvfp4_kv_f32),
            ):
                gpu_cache = move_fn(cpu_cache)
                out_static = torch.empty((1, 16, 128), dtype=torch.float32, device="cuda")
                # Warmup before capture
                for _ in range(3):
                    run_fn(q_static, gpu_cache, split_k=split_k, workspace=ws, out=out_static)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run_fn(q_static, gpu_cache, split_k=split_k, workspace=ws, out=out_static)
                torch.cuda.synchronize()

                # Replay SAME captured graph across dynamically mutated seq_len_gpu & q!
                for dyn_len in (1, 15, 16, 17, 127, 128, 513, 1024):
                    new_q = torch.randn(1, 16, 128, dtype=torch.bfloat16)
                    q_static.copy_(new_q.cuda())
                    gpu_cache.seq_len_gpu.fill_(dyn_len)
                    cpu_cache.seq_len_gpu.fill_(dyn_len)

                    graph.replay()
                    torch.cuda.synchronize()
                    out_r1 = out_static.cpu().clone()

                    # Second identical replay must be bit-for-bit invariant!
                    graph.replay()
                    torch.cuda.synchronize()
                    out_r2 = out_static.cpu().clone()
                    self.assertTrue(bool(torch.equal(out_r1, out_r2)), f"{mode} replay non-deterministic at L={dyn_len}")

                    ref = ref_fn(new_q.float(), cpu_cache, out_dtype=torch.float32)
                    self.assertLessEqual(
                        float((out_r1 - ref).abs().max().item()),
                        1e-4,
                        f"{mode} CUDAGraph dynamic seq_len={dyn_len} parity mismatch",
                    )
                del graph, gpu_cache, out_static

            self.assertLess(torch.cuda.max_memory_allocated() / 1e6, 12.0)

    def test_live_rtx5090_bandwidth_and_speedup_proof(self) -> None:
        with BlackwellQuantKVAttentionCubinEngine() as eng:
            bench = eng.benchmark_live_rtx5090(
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=128,
                seq_lens=(128, 1024, 4096),
                page_size=16,
                warmup=6,
                iters=150,
            )
            self.assertEqual(len(bench["results"]), 3)
            for row in bench["results"]:
                self.assertLess(row["peak_vram_mb"], 12.0)
                self.assertLessEqual(row["fp8_max_abs_err_vs_dq_fp64"], 1e-4)
                self.assertLessEqual(row["nvfp4_max_abs_err_vs_dq_fp64"], 1e-4)
                self.assertLessEqual(row["fp8_max_abs_err_vs_bf16"], 5e-3)
                self.assertGreaterEqual(row["fp8_cosine_vs_bf16"], 0.999)
                if row["seq_len"] >= 1024:
                    self.assertLessEqual(row["nvfp4_max_abs_err_vs_bf16"], 5e-3)
                    self.assertGreaterEqual(row["nvfp4_cosine_vs_bf16"], 0.999)
                    self.assertGreater(row["fp8_speedup_vs_bf16"], 1.5)
                    self.assertGreater(row["nvfp4_speedup_vs_bf16"], 1.5)
            health = eng.health_summary()
            self.assertGreater(health["fp8_launches"], 0)
            self.assertGreater(health["nvfp4_launches"], 0)


if __name__ == "__main__":
    unittest.main()
