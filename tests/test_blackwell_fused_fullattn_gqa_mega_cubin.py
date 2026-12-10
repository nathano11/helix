"""Wave 42C Tests: Single-Chain Fused Qwen4 Full-Attention Blackwell `.cubin` (`sm_120a` + `sm_121a`).

Covers:
  - Strict zero-heavy-import hygiene (`torch`, `triton`, `transformers` absent from `sys.modules`),
    strict LF (`CR=0`), trailing newline, and zero unregistered env tokens.
  - Dual-arch `ptxas` assembly (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8) verifying ELF64 `EM_CUDA`
    and `0 B` register spill (`lmem == 0`, `zero_spill == True`) across all 3 kernels and
    `head_dim in {64, 128, 256}`.
  - Separate RTX 5090 (`sm_120a`) and DGX Spark (`sm_121a`) hardware profiles, Split-K selector,
    and `8:1` GQA HBM bandwidth reduction model.
  - Exact FP64 CPU reference parity across `L_kv in {1, 37, 128, 512, 1024}`, `M in {1, 4, 8}`,
    `H_q=16, H_kv=2, D in {64, 128, 256}`, `(1 + w)` QK-RMSNorm, NeoX RoPE (full & partial),
    paged FP32/FP16/BF16/FP8-E4M3 KV cache, causal & speculative tree masks, fused sigmoid gate,
    and full `QKV -> O-Proj` chain.
  - Drop-in `FusedFullAttnGQAMegaEngine.attach_to_qwen4_runtime(runtime)` + `/health` `telemetry()`.
  - Live RTX 5090 (`sm_120a`, STRICTLY `< 12 MB` PEAK VRAM!) CUDA verification:
    - Exact FP64 parity (`max_abs_err <= 1e-4`) across full matrix of `L_kv`, `M`, `D`, KV dtypes,
      Split-K partitions, causal & non-causal tree masks, and full `QKV -> O-Proj` chain.
    - `CUDAGraph` capture & dynamic `pos_idx_gpu`/`kv_len_gpu`/`tree_mask` replay (`0.0` diff!).
    - Real live RTX 5090 eager PyTorch vs fused `.cubin` (`10L` `us/tok`, `< 12 MB` peak VRAM!).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import unittest
from typing import Any

import numpy as np

from qwen_learning import blackwell_fused_fullattn_gqa_mega_cubin as mod
from qwen_learning.blackwell_fused_fullattn_gqa_mega_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_RMS_EPS,
    FULLATTN_MEGA_CUBIN_KERNELS,
    MASK_MODE_CAUSAL,
    MASK_MODE_NONE,
    MASK_MODE_TREE_U8,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    FusedFullAttnGQAMegaEngine,
    PagedFullAttnKVCache,
    choose_split_k,
    discover_ptxas,
    estimate_fullattn_hbm_traffic,
    is_cuda_visible_env_enabled,
    pack_dense_kv_to_paged,
    ref_gqa_paged_attention_fp64,
    ref_qknorm_rope_kvappend_fp64,
    select_hardware_profile,
    unpack_paged_kv_to_dense_fp64,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fused_fullattn_gqa_mega_cubin.py"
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


def _make_rope_tables_np(max_pos: int, rotary_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / float(rotary_dim)))
    pos = np.arange(max_pos, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    ang_full = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang_full).astype(np.float32), np.sin(ang_full).astype(np.float32)


class _DummyQwen4Runtime:
    def __init__(self, *, arch: str = ARCH_RTX5090, device: str = "cuda:0") -> None:
        self.device = device
        self._hardware_profile = {"arch": arch}


# =============================================================================
# 1. Hygiene, Profiles, and Bandwidth Model Tests
# =============================================================================
class TestHygieneAndProfiles(unittest.TestCase):
    def test_01_strict_zero_heavy_import_hygiene(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_fused_fullattn_gqa_mega_cubin as m; "
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert not bad, f'Unexpected eager imports: {bad}'; "
            "print('OK', m.VERSION)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK", proc.stdout)

    def test_02_strict_lf_trailing_newline_and_zero_unregistered_tokens(self) -> None:
        tok_pat = re.compile("HELIX" + "_[A-Z0-9_]+")
        for path in (MODULE_PATH, TEST_PATH):
            with self.subTest(file=path.name):
                raw = path.read_bytes()
                self.assertEqual(raw.count(b"\r"), 0, f"{path.name} contains CR bytes")
                self.assertTrue(raw.endswith(b"\n"), f"{path.name} missing trailing LF")
                found = tok_pat.findall(raw.decode("utf-8"))
                self.assertEqual(found, [], f"Unexpected env tokens in {path.name}: {found}")

    def test_03_dual_silicon_profiles_splitk_and_hbm_model(self) -> None:
        p5090 = select_hardware_profile("sm_120a")
        pspark = select_hardware_profile("sm_121a")
        self.assertEqual(p5090, PROFILE_RTX5090)
        self.assertEqual(pspark, PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile("dgx_spark"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile("rtx5090"), PROFILE_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertGreater(p5090.sm_count, pspark.sm_count)
        self.assertGreater(p5090.hbm_bandwidth_gb_s, pspark.hbm_bandwidth_gb_s)
        self.assertEqual(pspark.default_kv_dtype, "fp8_e4m3")

        self.assertEqual(choose_split_k(32, profile=p5090), 1)
        self.assertGreater(choose_split_k(1024, profile=p5090), 1)
        self.assertLessEqual(choose_split_k(8192, profile=pspark), pspark.max_split_k)
        self.assertLessEqual(choose_split_k(8192, profile=p5090), p5090.max_split_k)

        m_bf16 = estimate_fullattn_hbm_traffic(seq_len=1024, head_dim=128, kv_dtype="bf16", profile=p5090)
        self.assertAlmostEqual(m_bf16["kv_read_reduction_vs_mha_x"], 8.0, places=3)
        m_fp8 = estimate_fullattn_hbm_traffic(seq_len=1024, head_dim=128, kv_dtype="fp8_e4m3", profile=pspark)
        self.assertAlmostEqual(m_fp8["kv_read_reduction_vs_mha_x"], 8.0, places=3)
        self.assertGreater(m_fp8["kv_read_reduction_vs_bf16_mha_x"], 15.0)


# =============================================================================
# 2. Dual-Arch `ptxas` Zero-Spill `.cubin` Assembly Tests
# =============================================================================
class TestDualArchZeroSpillCubin(unittest.TestCase):
    def test_04_dual_arch_ptxas_zero_spill_all_kernels(self) -> None:
        if discover_ptxas() is None:
            self.skipTest("ptxas not found on host")
        eng = FusedFullAttnGQAMegaEngine(profile=PROFILE_RTX5090, strict_zero_spill=True)
        summary = eng.compile_all(
            archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
            head_dims=(64, 128, 256),
            force_recompile=False,
        )
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            self.assertIn(arch, summary)
            arch_map = summary[arch]
            for key in (
                "hlx_fullattn_qknorm_rope_kvappend_f32",
                "hlx_fullattn_gqa8_splitk_decode_f32_d64",
                "hlx_fullattn_gqa8_splitk_decode_f32_d128",
                "hlx_fullattn_gqa8_splitk_decode_f32_d256",
                "hlx_fullattn_gqa8_splitk_merge_f32",
            ):
                with self.subTest(arch=arch, kernel=key):
                    info = arch_map[key]
                    self.assertTrue(info["zero_spill"], f"Spill detected for {arch}/{key}: {info}")
                    self.assertEqual(info["lmem_bytes"], 0)
                    self.assertGreater(info["registers"], 0)
                    self.assertGreater(info["cubin_bytes"], 1024)

        # Verify ELF64 EM_CUDA integrity and warm cache reload
        for kname in FULLATTN_MEGA_CUBIN_KERNELS:
            art = eng.compile_kernel(kname, arch=ARCH_RTX5090, head_dim=128)
            validate_cubin_elf(art.cubin_bytes)
            self.assertIsNotNone(art.stats)
            self.assertTrue(art.stats.zero_spill)
            self.assertEqual(art.stats.lmem_bytes, 0)
            self.assertEqual(art.stats.stack_frame_bytes, 0)
            self.assertEqual(art.stats.spill_store_bytes, 0)
            self.assertEqual(art.stats.spill_load_bytes, 0)

        tel = eng.telemetry()
        self.assertTrue(tel["zero_spill_verified"])
        self.assertTrue(tel["dual_arch_verified"])


# =============================================================================
# 3. CPU FP64 Reference & Runtime Wiring Tests
# =============================================================================
class TestCPUReferenceAndWiring(unittest.TestCase):
    def test_05_cpu_qknorm_rope_paged_kv_append_all_dtypes(self) -> None:
        rng = np.random.default_rng(4201)
        eng = FusedFullAttnGQAMegaEngine(profile=PROFILE_RTX5090)
        b, m, hq, hkv, d = 2, 4, 16, 2, 128
        cos_t, sin_t = _make_rope_tables_np(256, 64)  # partial rotary_dim=64!

        for kv_dt, sc_dt in (("fp32", "fp32"), ("fp16", "fp32"), ("fp8_e4m3", "fp32"), ("fp8_e4m3", "fp16")):
            with self.subTest(kv_dtype=kv_dt, scale_dtype=sc_dt):
                q_in = rng.normal(0.0, 0.3, size=(b, m, hq, d)).astype(np.float32)
                k_in = rng.normal(0.0, 0.3, size=(b, m, hkv, d)).astype(np.float32)
                v_in = rng.normal(0.0, 0.3, size=(b, m, hkv, d)).astype(np.float32)
                qw = rng.normal(0.0, 0.1, size=(d,)).astype(np.float32)
                kw = rng.normal(0.0, 0.1, size=(d,)).astype(np.float32)
                # Speculative tree branches sharing depth positions (pos_mode=2 + kv_slot_base_gpu)
                pos_idx = np.array([10, 11, 11, 12], dtype=np.int32)
                slot_base = np.array([10, 20], dtype=np.int32)

                cache = PagedFullAttnKVCache.allocate(
                    batch_size=b,
                    max_seq_len=64,
                    num_kv_heads=hkv,
                    head_dim=d,
                    page_size=16,
                    kv_dtype=kv_dt,
                    scale_dtype=sc_dt,
                    device="cpu",
                    use_torch=False,
                    shuffled_pages=True,
                )
                q_out = eng.qknorm_rope_kvappend(
                    q_in,
                    k_in,
                    v_in,
                    cos_t,
                    sin_t,
                    pos_idx,
                    cache,
                    q_norm_weight=qw,
                    k_norm_weight=kw,
                    add_one=True,
                    rotary_dim=64,
                    pos_mode=2,
                    kv_slot_base_gpu=slot_base,
                    backend="cpu",
                )
                q_ref, k_ref, v_ref = ref_qknorm_rope_kvappend_fp64(
                    q_in,
                    k_in,
                    v_in,
                    cos_t,
                    sin_t,
                    pos_idx,
                    q_norm_weight=qw,
                    k_norm_weight=kw,
                    add_one=True,
                    rotary_dim=64,
                    pos_mode=2,
                    kv_slot_base=slot_base,
                )
                self.assertLessEqual(float(np.max(np.abs(q_out.astype(np.float64) - q_ref))), 1e-6)
                # Verify untouched pass-through dims [64:128] were RMS-normed without rotation
                k_dense, v_dense = unpack_paged_kv_to_dense_fp64(cache, seq_len=32)
                for bi in range(b):
                    s0 = int(slot_base[bi])
                    got_k = k_dense[bi, :, s0 : s0 + m, :]
                    got_v = v_dense[bi, :, s0 : s0 + m, :]
                    exp_k = np.transpose(k_ref[bi], (1, 0, 2))
                    exp_v = np.transpose(v_ref[bi], (1, 0, 2))
                    if kv_dt == "fp32":
                        self.assertLessEqual(float(np.max(np.abs(got_k - exp_k))), 1e-6)
                        self.assertLessEqual(float(np.max(np.abs(got_v - exp_v))), 1e-6)
                    elif kv_dt == "fp16":
                        self.assertLessEqual(float(np.max(np.abs(got_k - exp_k))), 3e-3)
                        self.assertLessEqual(float(np.max(np.abs(got_v - exp_v))), 3e-3)
                    else:
                        # Exact FP8 E4M3fn 3-mantissa-bit half-ULP bound (<= 6.5% of per-head max) & cosine >= 0.997
                        self.assertLessEqual(float(np.max(np.abs(got_k - exp_k))), 0.065 * float(np.max(np.abs(exp_k))) + 1e-5)
                        self.assertLessEqual(float(np.max(np.abs(got_v - exp_v))), 0.065 * float(np.max(np.abs(exp_v))) + 1e-5)
                        cos_k = float(np.sum(got_k * exp_k) / (np.linalg.norm(got_k) * np.linalg.norm(exp_k) + 1e-12))
                        cos_v = float(np.sum(got_v * exp_v) / (np.linalg.norm(got_v) * np.linalg.norm(exp_v) + 1e-12))
                        self.assertGreaterEqual(cos_k, 0.997)
                        self.assertGreaterEqual(cos_v, 0.997)

    def test_06_cpu_gqa8_paged_decode_causal_and_tree_masks(self) -> None:
        rng = np.random.default_rng(4202)
        eng = FusedFullAttnGQAMegaEngine(profile=PROFILE_DGX_SPARK)
        for d in (128, 256):
            for l_kv in (1, 37, 128, 512):
                for m in (1, 4, 8):
                    if m > l_kv:
                        continue
                    with self.subTest(D=d, L_kv=l_kv, M=m):
                        b, hq, hkv = 1, 16, 2
                        q = rng.normal(0.0, 0.25, size=(b, m, hq, d)).astype(np.float32)
                        gate = rng.normal(0.0, 0.25, size=(b, m, hq, d)).astype(np.float32)
                        k_d = rng.normal(0.0, 0.25, size=(b, hkv, l_kv, d)).astype(np.float32)
                        v_d = rng.normal(0.0, 0.25, size=(b, hkv, l_kv, d)).astype(np.float32)
                        cache = PagedFullAttnKVCache.allocate(
                            batch_size=b,
                            max_seq_len=max(l_kv + 8, 32),
                            num_kv_heads=hkv,
                            head_dim=d,
                            page_size=16,
                            kv_dtype="fp32",
                            device="cpu",
                            use_torch=False,
                            shuffled_pages=True,
                        )
                        pack_dense_kv_to_paged(k_d, v_d, cache, start_pos=0)
                        tmask = None
                        mmode = MASK_MODE_NONE
                        if m > 1:
                            tmask = np.tril(np.ones((m, m), dtype=np.uint8))
                            if m >= 4:
                                tmask[3, 1] = 0
                            mmode = MASK_MODE_TREE_U8
                        out = eng.gqa8_splitk_decode(
                            q, cache, mask_mode=mmode, tree_mask=tmask, gate=gate, backend="cpu"
                        )
                        ref = ref_gqa_paged_attention_fp64(q, cache, mask_mode=mmode, tree_mask=tmask, gate=gate)
                        self.assertLessEqual(float(np.max(np.abs(out.astype(np.float64) - ref))), 1e-6)

    def test_07_cpu_full_single_chain_qkv_to_oproj(self) -> None:
        rng = np.random.default_rng(4203)
        eng = FusedFullAttnGQAMegaEngine(profile=PROFILE_RTX5090)
        b, m, h_dim, hq, hkv, d = 1, 4, 256, 16, 2, 128
        l_pref = 28
        l_kv = l_pref + m

        x = rng.normal(0.0, 0.2, size=(b, m, h_dim)).astype(np.float32)
        wq = rng.normal(0.0, 0.05, size=(h_dim, hq * d * 2)).astype(np.float32)
        wk = rng.normal(0.0, 0.05, size=(h_dim, hkv * d)).astype(np.float32)
        wv = rng.normal(0.0, 0.05, size=(h_dim, hkv * d)).astype(np.float32)
        wo = rng.normal(0.0, 0.05, size=(hq * d, h_dim)).astype(np.float32)
        qw = rng.normal(0.0, 0.05, size=(d,)).astype(np.float32)
        kw = rng.normal(0.0, 0.05, size=(d,)).astype(np.float32)
        cos_t, sin_t = _make_rope_tables_np(128, d)
        pos_idx = np.array([l_pref], dtype=np.int32)

        cache = PagedFullAttnKVCache.allocate(
            batch_size=b, max_seq_len=64, num_kv_heads=hkv, head_dim=d, page_size=16, kv_dtype="fp32", use_torch=False
        )
        kp = rng.normal(0.0, 0.2, size=(b, hkv, l_pref, d)).astype(np.float32)
        vp = rng.normal(0.0, 0.2, size=(b, hkv, l_pref, d)).astype(np.float32)
        pack_dense_kv_to_paged(kp, vp, cache, start_pos=0)
        cache.kv_len_gpu[...] = l_kv

        out = eng.forward_fused_chain(
            x,
            q_proj=lambda h: h @ wq,
            k_proj=lambda h: h @ wk,
            v_proj=lambda h: h @ wv,
            o_proj=lambda h: h @ wo,
            cos_table=cos_t,
            sin_table=sin_t,
            pos_idx_gpu=pos_idx,
            cache=cache,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            q_norm_weight=qw,
            k_norm_weight=kw,
            add_one=True,
            mask_mode=MASK_MODE_CAUSAL,
            gated_q_proj=True,
            backend="cpu",
        )
        # Explicit FP64 oracle
        qg = (x.astype(np.float64) @ wq.astype(np.float64)).reshape(b, m, hq, d * 2)
        q_r, gate = qg[..., :d], qg[..., d:]
        k_r = (x.astype(np.float64) @ wk.astype(np.float64)).reshape(b, m, hkv, d)
        v_r = (x.astype(np.float64) @ wv.astype(np.float64)).reshape(b, m, hkv, d)
        q_rot, _, _ = ref_qknorm_rope_kvappend_fp64(
            q_r, k_r, v_r, cos_t, sin_t, pos_idx, q_norm_weight=qw, k_norm_weight=kw, add_one=True
        )
        attn_ref = ref_gqa_paged_attention_fp64(q_rot, cache, mask_mode=MASK_MODE_CAUSAL, gate=gate)
        out_ref = attn_ref.reshape(b, m, hq * d) @ wo.astype(np.float64)
        self.assertLessEqual(float(np.max(np.abs(out.astype(np.float64) - out_ref))), 1e-5)
        self.assertGreaterEqual(eng.telemetry()["full_chain_calls"], 1)

    def test_08_runtime_attach_detach_and_telemetry(self) -> None:
        rt_5090 = _DummyQwen4Runtime(arch=ARCH_RTX5090, device="cuda:0")
        info_cls = FusedFullAttnGQAMegaEngine.attach_to_qwen4_runtime(rt_5090, auto_compile=False)
        self.assertTrue(info_cls["attached"])
        self.assertEqual(info_cls["profile"], PROFILE_RTX5090.name)
        self.assertEqual(info_cls["gqa_ratio"], 8)
        self.assertTrue(hasattr(rt_5090, "_fused_fullattn_gqa_mega"))
        self.assertTrue(callable(rt_5090.fullattn_qknorm_rope_kvappend))
        self.assertTrue(callable(rt_5090.fullattn_gqa8_splitk_decode))
        self.assertTrue(callable(rt_5090.fullattn_fused_chain))
        tel = rt_5090.fullattn_mega_telemetry()
        self.assertEqual(tel["arch"], ARCH_RTX5090)
        self.assertEqual(tel["gqa_kv_read_reduction_vs_mha_x"], 8.0)

        rt_spark = _DummyQwen4Runtime(arch=ARCH_DGX_SPARK, device="cuda:0")
        eng_spark = FusedFullAttnGQAMegaEngine(profile=PROFILE_DGX_SPARK)
        info_inst = eng_spark.attach_to_qwen4_runtime(rt_spark, auto_compile=False)
        self.assertTrue(info_inst["attached"])
        self.assertEqual(info_inst["profile"], PROFILE_DGX_SPARK.name)
        self.assertEqual(rt_spark.fullattn_mega_telemetry()["default_kv_dtype"], "fp8_e4m3")

        eng_spark.detach_from_qwen4_runtime(rt_spark)
        self.assertIsNone(rt_spark._fused_fullattn_gqa_mega)


# =============================================================================
# 4. Live RTX 5090 (`sm_120a`) CUDA Tests (STRICTLY < 12 MB PEAK VRAM!)
# =============================================================================
@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (RTX 5090 sm_120)")
class TestLiveRTX5090Cubin(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        torch.cuda.init()
        cls.torch = torch
        cls.dev = torch.device("cuda:0")
        _ = torch.empty((1,), device=cls.dev)
        cls.engine = FusedFullAttnGQAMegaEngine(profile=PROFILE_RTX5090, strict_zero_spill=True)

    def _begin_vram_guard(self) -> int:
        self.torch.cuda.synchronize(self.dev)
        self.torch.cuda.empty_cache()
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        return int(self.torch.cuda.memory_allocated(self.dev))

    def _assert_vram_under_12mb(self, base_mem: int, label: str) -> float:
        self.torch.cuda.synchronize(self.dev)
        peak_mb = max(0, int(self.torch.cuda.max_memory_allocated(self.dev)) - base_mem) / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"{label} exceeded 12 MB peak VRAM cap: {peak_mb:.3f} MB")
        return peak_mb

    def test_09_cuda_fp64_parity_matrix_qknorm_rope_paged_kv_gqa_tree(self) -> None:
        torch = self.torch
        base = self._begin_vram_guard()
        cos_np, sin_np = _make_rope_tables_np(1152, 128)
        cos_t = torch.from_numpy(cos_np).to(device=self.dev)
        sin_t = torch.from_numpy(sin_np).to(device=self.dev)

        # Full required matrix: L_kv in {1, 37, 128, 512, 1024}, M in {1, 4, 8}, H_q=16, H_kv=2, D=128
        for kv_dt in ("fp32", "fp16", "bf16", "fp8_e4m3"):
            for l_kv in (1, 37, 128, 512, 1024):
                for mm in (1, 4, 8):
                    if mm > l_kv:
                        continue
                    with self.subTest(kv_dtype=kv_dt, L_kv=l_kv, M=mm):
                        b, hq, hkv, d = 1, 16, 2, 128
                        l_pref = l_kv - mm
                        max_kv = max(l_kv + 16, 32)
                        gen = torch.Generator(device=self.dev).manual_seed(7000 + l_kv * 17 + mm)
                        qg = torch.randn((b, mm, hq, d * 2), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                        q_raw = qg[..., :d]  # non-contiguous strided Qwen4 view!
                        gate = qg[..., d:]   # non-contiguous strided Qwen4 gate!
                        k_raw = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                        v_raw = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                        qw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.1
                        kw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.1

                        cache = PagedFullAttnKVCache.allocate(
                            batch_size=b,
                            max_seq_len=max_kv,
                            num_kv_heads=hkv,
                            head_dim=d,
                            page_size=16,
                            kv_dtype=kv_dt,
                            device="cuda:0",
                            use_torch=True,
                            shuffled_pages=True,
                        )
                        if l_pref > 0:
                            kp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                            vp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                            pack_dense_kv_to_paged(kp, vp, cache, start_pos=0)
                        cache.kv_len_gpu.fill_(l_kv)

                        # Test speculative tree with shared depth positions for mm >= 4!
                        if mm >= 4:
                            depth_list = [l_pref + min(i, 2) for i in range(mm)]
                            pos_idx = torch.tensor(depth_list, dtype=torch.int32, device=self.dev)
                            slot_base = torch.tensor([l_pref], dtype=torch.int32, device=self.dev)
                            pos_mode = 2
                            tmask = torch.tril(torch.ones((mm, mm), dtype=torch.bool, device=self.dev))
                            tmask[3, 1] = False
                            if mm >= 8:
                                tmask[6, 2] = False
                                tmask[7, 4] = False
                            mmode = MASK_MODE_TREE_U8
                        else:
                            pos_idx = torch.tensor([l_pref], dtype=torch.int32, device=self.dev)
                            slot_base = None
                            pos_mode = 0
                            tmask = None
                            mmode = MASK_MODE_NONE

                        q_rot = self.engine.qknorm_rope_kvappend(
                            q_raw,
                            k_raw,
                            v_raw,
                            cos_t,
                            sin_t,
                            pos_idx,
                            cache,
                            q_norm_weight=qw,
                            k_norm_weight=kw,
                            eps=DEFAULT_RMS_EPS,
                            add_one=True,
                            pos_mode=pos_mode,
                            kv_slot_base_gpu=slot_base,
                            backend="cuda",
                        )
                        # Exercise both split_k=1 and split_k=8 (including empty splits when L_kv=37!)
                        sk = 8 if l_kv >= 37 else 1
                        out_gpu = self.engine.gqa8_splitk_decode(
                            q_rot,
                            cache,
                            split_k=sk,
                            kv_len_hint=l_kv,
                            mask_mode=mmode,
                            tree_mask=tmask,
                            gate=gate,
                            backend="cuda",
                        )
                        torch.cuda.synchronize(self.dev)

                        q_ref, k_ref, _ = ref_qknorm_rope_kvappend_fp64(
                            q_raw,
                            k_raw,
                            v_raw,
                            cos_t,
                            sin_t,
                            pos_idx,
                            q_norm_weight=qw,
                            k_norm_weight=kw,
                            eps=DEFAULT_RMS_EPS,
                            add_one=True,
                            pos_mode=pos_mode,
                            kv_slot_base=slot_base,
                        )
                        q_err = float(np.max(np.abs(q_rot.cpu().numpy().astype(np.float64) - q_ref)))
                        o_ref = ref_gqa_paged_attention_fp64(
                            q_ref, cache, mask_mode=mmode, tree_mask=tmask, gate=gate
                        )
                        o_err = float(np.max(np.abs(out_gpu.cpu().numpy().astype(np.float64) - o_ref)))
                        self.assertLessEqual(q_err, 1e-4, f"Q err {q_err:.2e} > 1e-4")
                        self.assertLessEqual(o_err, 1e-4, f"O err {o_err:.2e} > 1e-4")
                        if kv_dt == "fp32":
                            kd, _ = unpack_paged_kv_to_dense_fp64(cache)
                            k_err = float(np.max(np.abs(kd[0, :, l_pref:l_kv, :] - np.transpose(k_ref[0], (1, 0, 2)))))
                            self.assertLessEqual(k_err, 1e-4, f"K append err {k_err:.2e} > 1e-4")

        # Also verify D=256 (exact Qwen4-35B-A3B head_dim!) and D=64 with Split-K invariance
        for d in (64, 256):
            with self.subTest(extra_D=d):
                cos_d, sin_d = _make_rope_tables_np(256, d)
                cos_td = torch.from_numpy(cos_d).to(device=self.dev)
                sin_td = torch.from_numpy(sin_d).to(device=self.dev)
                b, mm, hq, hkv, l_kv = 1, 4, 16, 2, 160
                l_pref = l_kv - mm
                gen = torch.Generator(device=self.dev).manual_seed(9000 + d)
                q_raw = torch.randn((b, mm, hq, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                k_raw = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                v_raw = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                qw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
                kw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
                pos_idx = torch.tensor([l_pref], dtype=torch.int64, device=self.dev)  # test int64 pos_idx!
                cache = PagedFullAttnKVCache.allocate(
                    batch_size=b, max_seq_len=192, num_kv_heads=hkv, head_dim=d, page_size=16, kv_dtype="fp8_e4m3", scale_dtype="fp16", device="cuda:0", use_torch=True
                )
                kp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                vp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
                pack_dense_kv_to_paged(kp, vp, cache, start_pos=0)
                cache.kv_len_gpu = torch.tensor([l_kv], dtype=torch.int64, device=self.dev)  # test int64 kv_len!
                q_rot = self.engine.qknorm_rope_kvappend(
                    q_raw, k_raw, v_raw, cos_td, sin_td, pos_idx, cache, q_norm_weight=qw, k_norm_weight=kw, backend="cuda"
                )
                o_sk1 = self.engine.gqa8_splitk_decode(q_rot, cache, split_k=1, mask_mode=MASK_MODE_CAUSAL, backend="cuda")
                o_sk8 = self.engine.gqa8_splitk_decode(q_rot, cache, split_k=8, mask_mode=MASK_MODE_CAUSAL, backend="cuda")
                torch.cuda.synchronize(self.dev)
                o_ref = ref_gqa_paged_attention_fp64(q_rot, cache, mask_mode=MASK_MODE_CAUSAL)
                self.assertLessEqual(float(np.max(np.abs(o_sk1.cpu().numpy().astype(np.float64) - o_ref))), 1e-4)
                self.assertLessEqual(float(np.max(np.abs(o_sk8.cpu().numpy().astype(np.float64) - o_ref))), 1e-4)
                self.assertLessEqual(float((o_sk1 - o_sk8).abs().max().item()), 1e-5)

        self._assert_vram_under_12mb(base, "test_09_parity_matrix")

    def test_10_cuda_full_chain_qkv_to_oproj_parity(self) -> None:
        torch = self.torch
        base = self._begin_vram_guard()
        with torch.no_grad():
            for d, mm in ((128, 1), (128, 4), (256, 1)):
                with self.subTest(D=d, M=mm):
                    b, h_dim, hq, hkv = 1, 32, 16, 2
                    l_pref = 60
                    l_kv = l_pref + mm
                    gen = torch.Generator(device=self.dev).manual_seed(5500 + d + mm)
                    x = torch.randn((b, mm, h_dim), generator=gen, device=self.dev, dtype=torch.float32) * 0.2
                    q_proj = torch.nn.Linear(h_dim, hq * d * 2, bias=False, device=self.dev, dtype=torch.float32)
                    k_proj = torch.nn.Linear(h_dim, hkv * d, bias=False, device=self.dev, dtype=torch.float32)
                    v_proj = torch.nn.Linear(h_dim, hkv * d, bias=False, device=self.dev, dtype=torch.float32)
                    o_proj = torch.nn.Linear(hq * d, h_dim, bias=False, device=self.dev, dtype=torch.float32)
                    qw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
                    kw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
                    cos_np, sin_np = _make_rope_tables_np(128, d)
                    cos_t = torch.from_numpy(cos_np).to(device=self.dev)
                    sin_t = torch.from_numpy(sin_np).to(device=self.dev)
                    pos_idx = torch.tensor([l_pref], dtype=torch.int32, device=self.dev)

                    cache = PagedFullAttnKVCache.allocate(
                        batch_size=b, max_seq_len=96, num_kv_heads=hkv, head_dim=d, page_size=16, kv_dtype="fp32", device="cuda:0", use_torch=True
                    )
                    kp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.2
                    vp = torch.randn((b, hkv, l_pref, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.2
                    pack_dense_kv_to_paged(kp, vp, cache, start_pos=0)
                    del kp, vp
                    cache.kv_len_gpu.fill_(l_kv)

                    out_gpu = self.engine.forward_fused_chain(
                        x,
                        q_proj=q_proj,
                        k_proj=k_proj,
                        v_proj=v_proj,
                        o_proj=o_proj,
                        cos_table=cos_t,
                        sin_table=sin_t,
                        pos_idx_gpu=pos_idx,
                        cache=cache,
                        num_q_heads=hq,
                        num_kv_heads=hkv,
                        head_dim=d,
                        q_norm_weight=qw,
                        k_norm_weight=kw,
                        add_one=True,
                        split_k=4,
                        mask_mode=MASK_MODE_CAUSAL if mm > 1 else MASK_MODE_NONE,
                        gated_q_proj=True,
                        backend="cuda",
                    )
                    torch.cuda.synchronize(self.dev)

                    # FP64 reference
                    qg = q_proj(x).view(b, mm, hq, d * 2)
                    q_r, gate = qg[..., :d], qg[..., d:]
                    k_r = k_proj(x).view(b, mm, hkv, d)
                    v_r = v_proj(x).view(b, mm, hkv, d)
                    q_rot_ref, _, _ = ref_qknorm_rope_kvappend_fp64(
                        q_r, k_r, v_r, cos_t, sin_t, pos_idx, q_norm_weight=qw, k_norm_weight=kw, add_one=True
                    )
                    attn_ref = ref_gqa_paged_attention_fp64(
                        q_rot_ref, cache, mask_mode=MASK_MODE_CAUSAL if mm > 1 else MASK_MODE_NONE, gate=gate
                    )
                    out_ref = attn_ref.reshape(b, mm, hq * d) @ o_proj.weight.detach().cpu().numpy().astype(np.float64).T
                    err = float(np.max(np.abs(out_gpu.cpu().numpy().astype(np.float64) - out_ref)))
                    self.assertLessEqual(err, 1e-4, f"Full chain err {err:.2e} > 1e-4")
                    del x, q_proj, k_proj, v_proj, o_proj, cache, out_gpu, qg, q_r, gate, k_r, v_r
        self._assert_vram_under_12mb(base, "test_10_full_chain")

    def test_11_cuda_graph_capture_dynamic_pos_kvlen_tree_zero_diff(self) -> None:
        torch = self.torch
        base = self._begin_vram_guard()
        b, mm, hq, hkv, d = 1, 4, 16, 2, 128
        max_kv = 256
        gen = torch.Generator(device=self.dev).manual_seed(8801)
        q_in = torch.randn((b, mm, hq, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        k_in = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        v_in = torch.randn((b, mm, hkv, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        gate = torch.randn((b, mm, hq, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        qw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
        kw = torch.randn((d,), generator=gen, device=self.dev, dtype=torch.float32) * 0.05
        cos_np, sin_np = _make_rope_tables_np(max_kv, d)
        cos_t = torch.from_numpy(cos_np).to(device=self.dev)
        sin_t = torch.from_numpy(sin_np).to(device=self.dev)

        pos_idx = torch.tensor([16, 17, 17, 18], dtype=torch.int32, device=self.dev)
        slot_base = torch.tensor([16], dtype=torch.int32, device=self.dev)
        tmask = torch.tensor(
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
            dtype=torch.uint8,
            device=self.dev,
        )
        cache = PagedFullAttnKVCache.allocate(
            batch_size=b, max_seq_len=max_kv, num_kv_heads=hkv, head_dim=d, page_size=16, kv_dtype="fp32", device="cuda:0", use_torch=True, shuffled_pages=True
        )
        kp = torch.randn((b, hkv, 64, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        vp = torch.randn((b, hkv, 64, d), generator=gen, device=self.dev, dtype=torch.float32) * 0.25
        pack_dense_kv_to_paged(kp, vp, cache, start_pos=0)
        cache.kv_len_gpu.fill_(20)

        q_out_buf = torch.empty((b, mm, hq, d), dtype=torch.float32, device=self.dev)
        out_buf = torch.empty((b, mm, hq, d), dtype=torch.float32, device=self.dev)
        ws = self.engine.get_workspace(batch_size=b, m_tokens=mm, num_q_heads=hq, split_k=4, head_dim=d, device=self.dev)

        def _step() -> None:
            self.engine.qknorm_rope_kvappend(
                q_in, k_in, v_in, cos_t, sin_t, pos_idx, cache,
                q_norm_weight=qw, k_norm_weight=kw, pos_mode=2, kv_slot_base_gpu=slot_base, q_out=q_out_buf, backend="cuda",
            )
            self.engine.gqa8_splitk_decode(
                q_out_buf, cache, split_k=4, mask_mode=MASK_MODE_TREE_U8, tree_mask=tmask, gate=gate, out=out_buf, workspace=ws, backend="cuda",
            )

        # Warmup and capture ONE CUDAGraph
        s_cap = torch.cuda.Stream(device=self.dev)
        s_cap.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s_cap):
            _step()
        torch.cuda.current_stream(self.dev).wait_stream(s_cap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _step()
        torch.cuda.synchronize(self.dev)

        # Dynamically mutate pos_idx, slot_base, kv_len_gpu, tree_mask, and q/k/v across 3 steps with ZERO recapture!
        for step_base, new_mask in (
            (20, [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]]),
            (40, [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]]),
            (64, [[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 0], [1, 1, 0, 1]]),
        ):
            q_in.normal_(0.0, 0.25, generator=gen)
            k_in.normal_(0.0, 0.25, generator=gen)
            v_in.normal_(0.0, 0.25, generator=gen)
            pos_idx.copy_(torch.tensor([step_base, step_base + 1, step_base + 1, step_base + 2], dtype=torch.int32, device=self.dev))
            slot_base.fill_(step_base)
            cache.kv_len_gpu.fill_(step_base + mm)
            tmask.copy_(torch.tensor(new_mask, dtype=torch.uint8, device=self.dev))

            out_buf.zero_()
            g.replay()
            torch.cuda.synchronize(self.dev)
            out_graph = out_buf.clone()

            # Compare bit-exact vs eager cubin replay AND <= 1e-4 vs FP64 reference!
            out_buf.zero_()
            _step()
            torch.cuda.synchronize(self.dev)
            replay_diff = float((out_graph - out_buf).abs().max().item())
            self.assertEqual(replay_diff, 0.0, f"CUDAGraph replay diff {replay_diff} != 0.0 at base={step_base}")

            q_ref, _, _ = ref_qknorm_rope_kvappend_fp64(
                q_in, k_in, v_in, cos_t, sin_t, pos_idx, q_norm_weight=qw, k_norm_weight=kw, pos_mode=2, kv_slot_base=slot_base
            )
            o_ref = ref_gqa_paged_attention_fp64(q_ref, cache, mask_mode=MASK_MODE_TREE_U8, tree_mask=tmask, gate=gate)
            fp64_err = float(np.max(np.abs(out_graph.cpu().numpy().astype(np.float64) - o_ref)))
            self.assertLessEqual(fp64_err, 1e-4, f"CUDAGraph FP64 err {fp64_err:.2e} > 1e-4")

        self._assert_vram_under_12mb(base, "test_11_cudagraph_dynamic")

    def test_12_cuda_live_5090_benchmark_vs_eager_under_12mb(self) -> None:
        # Measure both D=128 (vs cuDNN SDPA) and D=256 (exact Qwen4 head_dim!) strictly < 12 MB VRAM!
        for d, l_kv, kv_dt in (
            (128, 128, "bf16"),
            (128, 512, "bf16"),
            (128, 1024, "bf16"),
            (128, 1024, "fp8_e4m3"),
            (256, 512, "bf16"),
            (256, 1024, "fp8_e4m3"),
        ):
            with self.subTest(D=d, L_kv=l_kv, kv_dtype=kv_dt):
                res = self.engine.benchmark_vs_eager(
                    seq_len=l_kv,
                    m_tokens=1,
                    head_dim=d,
                    kv_dtype=kv_dt,
                    io_dtype="bf16",
                    use_cuda_graph=True,
                    warmup_iters=10,
                    bench_iters=50,
                )
                self.assertEqual(res["graph_replay_diff"], 0.0)
                self.assertLess(res["peak_vram_delta_mb"], 12.0, f"VRAM >= 12 MB: {res}")
                self.assertGreater(res["speedup_cudagraph_x"], 2.0, f"Expected real speedup: {res}")
                self.assertGreater(res["speedup_eager_launch_x"], 2.0, f"Expected eager speedup: {res}")


if __name__ == "__main__":
    unittest.main()
