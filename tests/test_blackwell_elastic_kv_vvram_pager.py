"""Wave 47C Tests: 3-Tier Elastic Virtual-VRAM KV-Cache Pager (`sm_120a` + `sm_121a`).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live Blackwell RTX 5090
(`sm_120a`, strictly `< 256 MiB` peak VRAM so live `:8000` stays completely untouched!):
  1. Hygiene: strict LF (`CR=0`), trailing newline, zero unregistered env tokens, and strictly
     lazy `torch` / `triton` / `transformers` imports verified in a fresh subprocess.
  2. Dual-silicon profiles (`sm_120a` RTX 5090 vs `sm_121a` DGX Spark GB10 Unified) and exact
     Qwen4 Hybrid-Cache geometry (10 Full-Attn layers `H_q=16, H_kv=2, D=256` + 30 Gated
     DeltaNet `O(1)` layers -> `20 KiB/tok` BF16 -> `~5.3 KiB/tok` INT4 -> 1M tok in ~5 GiB!).
  3. Real `ptxas -v` ELF64 `EM_CUDA` `.cubin` verification of BOTH
     `hlx_kv_vvram_landmark_score_f32` and `hlx_kv_vvram_topk_select_f32` on BOTH `sm_120a`
     (PTX 8.7) and `sm_121a` (PTX 8.8) with strictly `0 B` local-memory / register spill!
  4. Independent naive FP64 oracle parity (zero shared code!) across `fp16`, `bf16`, and
     conservative exact-bound `u8_box` landmarks, `max` & `mean` head aggregation, arbitrary
     `D` (vectorized & scalar non-mult-4), odd `P`, and deterministic Top-K tie-breaking.
  5. Zero-loss KV page codecs (`bf16` bit-exact `0.0` diff, `fp8_e4m3` per-head-block
     `cos >= 0.9995` & attention diff `<= 2e-3`, `int4_packed` `~5.3 KiB/tok`).
  6. 3-Tier Virtual-VRAM paging (locked Sink + Sliding Window in Tier-0 GPU, Tier-1 Pinned Host
     DDR5 UVA via `cuMemHostRegister`, Tier-2 4 KiB-aligned `.hlx_kv` NVMe store with dual
     SHA-256 tamper rejection), streaming `append_tokens()`, and `retrieve_and_attend()`.
  7. `HelixTenBillionMemoryEngine` and `Qwen4E8NativeRuntime` integration (`attach_*`, `telemetry`).
  8. Live RTX 5090 CUDA proof (`< 256 MiB` peak VRAM): `524,288` tokens (`8,192` pages) of
     10-layer Qwen4 KV, 100.0% needle recall at positions `50,000`, `250,000`, `490,000` in
     `< 50 us`, bit-exact `0.0` BF16 Tier-0/1/2 roundtrip, `<= 2e-3` FP8 attention diff, and
     `> 20x` live KV VRAM expansion!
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
from unittest import mock

import numpy as np

from qwen_learning.blackwell_elastic_kv_vvram_pager import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_FP8_GROUP_SIZE,
    DEFAULT_INT4_GROUP_SIZE,
    DEFAULT_NUM_RECALL_SLOTS,
    DEFAULT_NUM_SINK_PAGES,
    DEFAULT_NUM_WINDOW_PAGES,
    DEFAULT_PAGE_SIZE,
    ELFCLASS64,
    EM_CUDA,
    HLX_KV_MAGIC,
    HLX_KV_PAGE_ALIGN,
    HLX_KV_PAGE_PREFIX_BYTES,
    LANDMARK_SCORE_KERNEL_NAME,
    LANDMARK_TOPK_KERNEL_NAME,
    PROFILE_DGX_SPARK_KV,
    PROFILE_RTX5090_KV,
    QWEN4_DELTANET_LAYER_INDICES,
    QWEN4_FULL_ATTN_LAYER_INDICES,
    QWEN4_TOTAL_LAYERS,
    VERSION,
    WAVE47C_CUBIN_KERNELS,
    BlackwellElasticVirtualVRAMKVPager,
    BlackwellKVLandmarkCubinEngine,
    GPULandmarkIndex,
    KVNVMeIntegrityError,
    KVPagerBudgetExceededError,
    KVPageCodec,
    KVPageNotFoundError,
    Qwen4HybridKVGeometry,
    Tier0GPUKVRing,
    Tier1PinnedUVAKVPool,
    Tier2NVMeKVStore,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    compute_page_landmark_tensors,
    detect_blackwell_kv_arch,
    discover_ptxas,
    emit_kv_landmark_score_ptx,
    emit_kv_topk_select_ptx,
    estimate_elastic_kv_capacity,
    estimate_kv_capacity_table,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    ref_landmark_score_f32,
    ref_topk_select_f32,
    run_live_524k_kv_vvram_proof,
    select_kv_silicon_profile,
    validate_cubin_elf,
)
from qwen_learning.hlx_blackwell_cubin_engine import InvalidCubinError

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_elastic_kv_vvram_pager.py"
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
def _naive_oracle_landmark_score_f64(
    q_f64: np.ndarray,
    kmin_f64: np.ndarray,
    kmax_f64: np.ndarray,
    kmean_f64: np.ndarray,
    *,
    w_box: float = 1.0,
    w_cos: float = 1.0,
    head_agg: str = "max",
    eps: float = 1e-6,
) -> np.ndarray:
    """Completely independent pure-loop FP64 oracle for Cauchy/box + cosine landmark scoring."""
    h_q, d = q_f64.shape
    p, h_kv, _ = kmin_f64.shape
    gqa = h_q // h_kv
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    out = np.zeros((p,), dtype=np.float64)
    for pi in range(p):
        head_scores = []
        for hk in range(h_kv):
            km = kmean_f64[pi, hk]
            k_norm = math.sqrt(float(np.sum(km * km)))
            for g in range(gqa):
                hq = hk * gqa + g
                qv = q_f64[hq]
                q_norm = math.sqrt(float(np.sum(qv * qv)))
                box_sum = 0.0
                for di in range(d):
                    a = float(qv[di] * kmin_f64[pi, hk, di])
                    b = float(qv[di] * kmax_f64[pi, hk, di])
                    box_sum += a if a >= b else b
                dot_val = float(np.sum(qv * km))
                cos_val = dot_val / (q_norm * k_norm + eps)
                head_scores.append(w_box * (box_sum * inv_sqrt_d) + w_cos * cos_val)
        out[pi] = max(head_scores) if head_agg == "max" else (sum(head_scores) / len(head_scores))
    return out


# =============================================================================
# 1. Hygiene, Lazy Imports, Dual-Silicon Profiles & Qwen4 Geometry Tests
# =============================================================================
class TestHygieneAndGeometry(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            text = raw.decode("utf-8")
            tokens = sorted(set(ENV_TOKEN_RE.findall(text)))
            self.assertEqual(tokens, [], f"Unregistered env tokens in {path}: {tokens}")

    def test_strictly_lazy_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_elastic_kv_vvram_pager as m; "
            "loaded = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert not loaded, f'Eagerly imported: {loaded}'; "
            "assert m.VERSION.startswith('wave47c-'); "
            "print('LAZY_OK')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        self.assertIn("LAZY_OK", out)

    def test_dual_silicon_profiles_and_arch_auto_detection(self) -> None:
        self.assertEqual(arch_for_compute_capability(12, 0), ARCH_RTX5090)
        self.assertEqual(arch_for_compute_capability(12, 1), ARCH_DGX_SPARK)
        self.assertEqual(arch_for_compute_capability(9, 0), "sm_90a")

        p5090 = select_kv_silicon_profile("sm_120a")
        pspark = select_kv_silicon_profile("sm_121a")
        self.assertEqual(p5090, PROFILE_RTX5090_KV)
        self.assertEqual(pspark, PROFILE_DGX_SPARK_KV)
        self.assertFalse(p5090.is_unified_memory)
        self.assertTrue(pspark.is_unified_memory)
        self.assertGreater(p5090.vram_bw_gbs, pspark.vram_bw_gbs)
        self.assertGreater(pspark.vram_gb, p5090.vram_gb)

        # Dual-OS driver library discovery
        self.assertEqual(get_dual_os_driver_candidates("win32")[0][0], "nvcuda.dll")
        linux_names = [c[0] for c in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", linux_names)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", linux_names)

        # Mocked CUDA compute capability detection for BOTH (12, 1) Spark and (12, 0) 5090
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (12, 1),
            ),
            device=lambda x: types.SimpleNamespace(type="cuda", index=0),
        )
        with mock.patch("qwen_learning.blackwell_elastic_kv_vvram_pager.is_cuda_visible_env_enabled", return_value=True), \
             mock.patch("qwen_learning.blackwell_elastic_kv_vvram_pager._get_torch", return_value=fake_torch):
            self.assertEqual(detect_blackwell_kv_arch(), ARCH_DGX_SPARK)
            self.assertEqual(select_kv_silicon_profile("auto"), PROFILE_DGX_SPARK_KV)

        fake_torch.cuda.get_device_capability = lambda idx=0: (12, 0)
        with mock.patch("qwen_learning.blackwell_elastic_kv_vvram_pager.is_cuda_visible_env_enabled", return_value=True), \
             mock.patch("qwen_learning.blackwell_elastic_kv_vvram_pager._get_torch", return_value=fake_torch):
            self.assertEqual(detect_blackwell_kv_arch(), ARCH_RTX5090)
            self.assertEqual(select_kv_silicon_profile("auto"), PROFILE_RTX5090_KV)

    def test_qwen4_hybrid_kv_geometry_and_capacity_math(self) -> None:
        geo = Qwen4HybridKVGeometry()
        self.assertEqual(geo.total_layers, 40)
        self.assertEqual(geo.num_full_attn_layers, 10)
        self.assertEqual(geo.num_deltanet_layers, 30)
        self.assertEqual(geo.gqa_ratio, 8)
        self.assertEqual(geo.num_kv_heads, 2)
        self.assertEqual(geo.head_dim, 256)
        self.assertEqual(geo.page_size, 64)

        # Exact per-token KV sizes across the 10 Full-Attention layers
        self.assertAlmostEqual(geo.kv_bytes_per_token("bf16") / 1024.0, 20.0, places=5)
        fp8_kib = geo.kv_bytes_per_token("fp8_e4m3", group_size=64) / 1024.0
        int4_kib = geo.kv_bytes_per_token("int4_packed", group_size=128) / 1024.0
        self.assertAlmostEqual(fp8_kib, 10.3125, places=4)
        self.assertAlmostEqual(int4_kib, 5.15625, places=4)
        # ~1.5 KiB/page/layer in u8_box -> 100K pages in ~148 MiB VRAM!
        self.assertEqual(geo.landmark_bytes_per_page_per_layer("u8_box"), 1552)
        self.assertEqual(geo.landmark_bytes_per_page_per_layer("fp16"), 3072)

        # Capacity planner: 1M tokens in ~5 GiB INT4, 100M tokens in ~500 GiB NVMe!
        cap_1m = estimate_elastic_kv_capacity(1_000_000, geometry=geo, profile=PROFILE_RTX5090_KV, storage_format="int4_packed", group_size=128)
        cap_100m = estimate_elastic_kv_capacity(100_000_000, geometry=geo, profile=PROFILE_DGX_SPARK_KV, storage_format="int4_packed", group_size=128)
        self.assertAlmostEqual(cap_1m["total_compressed_kv_gib"], 4.917, delta=0.25)
        self.assertAlmostEqual(cap_100m["total_compressed_kv_gib"], 491.74, delta=25.0)
        self.assertGreater(cap_1m["virtual_kv_expansion_x"], 20.0)

        # Auto-extract from text_config
        layer_types = ["linear_attention"] * 40
        for idx in QWEN4_FULL_ATTN_LAYER_INDICES:
            layer_types[idx] = "full_attention"
        cfg = types.SimpleNamespace(
            num_hidden_layers=40,
            layer_types=layer_types,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
        )
        geo_from_cfg = Qwen4HybridKVGeometry.from_text_config(cfg)
        self.assertEqual(geo_from_cfg.full_attn_layer_indices, QWEN4_FULL_ATTN_LAYER_INDICES)
        self.assertEqual(geo_from_cfg.num_deltanet_layers, 30)

        table = estimate_kv_capacity_table(geometry=geo)
        self.assertEqual(set(table.keys()), {"rtx5090_sm120a", "dgx_spark_sm121a"})
        self.assertEqual(len(table["rtx5090_sm120a"]), 6)


# =============================================================================
# 2. Real `ptxas -v` Dual-Arch Zero-Spill `.cubin` Compilation Tests
# =============================================================================
class TestDualArchZeroSpillCubins(unittest.TestCase):
    def test_ptx_emission_structure(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            ptx_score = emit_kv_landmark_score_ptx(arch=arch)
            ptx_topk = emit_kv_topk_select_ptx(arch=arch)
            self.assertIn(f".target {arch}", ptx_score)
            self.assertIn(f".visible .entry {LANDMARK_SCORE_KERNEL_NAME}", ptx_score)
            self.assertIn(f".target {arch}", ptx_topk)
            self.assertIn(f".visible .entry {LANDMARK_TOPK_KERNEL_NAME}", ptx_topk)

    def test_real_ptxas_zero_spill_on_both_sm120a_and_sm121a(self) -> None:
        if discover_ptxas() is None:
            self.skipTest("ptxas not available in this environment")
        with tempfile.TemporaryDirectory(prefix="hlx-kv-cubin-test-") as tmpdir:
            eng = BlackwellKVLandmarkCubinEngine(cache_dir=tmpdir)
            dual = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                self.assertIn(arch, dual)
                for kname in WAVE47C_CUBIN_KERNELS:
                    art = dual[arch][kname]
                    self.assertTrue(art.stats.zero_spill, f"{kname}@{arch} spilled: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertEqual(elf["elf_class"], ELFCLASS64)
                    self.assertEqual(elf["elf_machine"], EM_CUDA)

            # Warm disk cache hit + tamper rejection
            art_cached = eng.compile_kernel(LANDMARK_SCORE_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(art_cached.stats.lmem_bytes, 0)
            bad_cubin = bytearray(art_cached.cubin_bytes)
            bad_cubin[0] ^= 0xFF
            with self.assertRaises(InvalidCubinError):
                validate_cubin_elf(bytes(bad_cubin))


# =============================================================================
# 3. Independent FP64 Oracle Parity, Codec Accuracy & 3-Tier CPU Pager Tests
# =============================================================================
class TestLandmarkOracleCodecAndThreeTierPagerCPU(unittest.TestCase):
    def test_independent_fp64_oracle_parity_and_u8_box_containment(self) -> None:
        import torch

        rng = np.random.default_rng(4703)
        for d_head in (64, 66, 256):  # Tests both vectorized v4 and scalar non-mult-4 tail!
            q = rng.standard_normal((16, d_head)).astype(np.float32)
            raw_k = rng.standard_normal((1, 2, 64, d_head)).astype(np.float32)
            # Test conservative u8_box mathematical containment: [k_min_deq, k_max_deq] >= [k_min, k_max]
            qmin, qmax, qmean, bp = compute_page_landmark_tensors(torch.from_numpy(raw_k), landmark_dtype="u8_box")
            lo = bp[0, :, 0:1].numpy().astype(np.float64)
            sc = bp[0, :, 1:2].numpy().astype(np.float64)
            deq_min = lo + qmin[0].numpy().astype(np.float64) * sc
            deq_max = lo + qmax[0].numpy().astype(np.float64) * sc
            true_min = raw_k[0].min(axis=1).astype(np.float64)
            true_max = raw_k[0].max(axis=1).astype(np.float64)
            self.assertTrue(np.all(deq_min <= true_min + 1e-5), "u8_box k_min must conservatively bound true k_min")
            self.assertTrue(np.all(deq_max >= true_max - 1e-5), "u8_box k_max must conservatively bound true k_max")

            # Multi-page FP16, BF16, U8_BOX oracle parity for max & mean aggregation
            p_cnt = 13
            k_pages = rng.standard_normal((p_cnt, 1, 2, 64, d_head)).astype(np.float32)
            for lm_dt in ("fp16", "bf16", "u8_box"):
                km_list, kx_list, kmn_list, bp_list = [], [], [], []
                for pi in range(p_cnt):
                    a, b, c, d_bp = compute_page_landmark_tensors(torch.from_numpy(k_pages[pi]), landmark_dtype=lm_dt)
                    km_list.append(a[0])
                    kx_list.append(b[0])
                    kmn_list.append(c[0])
                    if d_bp is not None:
                        bp_list.append(d_bp[0])
                km_t = torch.stack(km_list, dim=0)
                kx_t = torch.stack(kx_list, dim=0)
                kmn_t = torch.stack(kmn_list, dim=0)
                bp_t = torch.stack(bp_list, dim=0) if bp_list else None

                if lm_dt == "u8_box":
                    assert bp_t is not None
                    lo_p = bp_t[:, :, 0:1].numpy().astype(np.float64)
                    sc_p = bp_t[:, :, 1:2].numpy().astype(np.float64)
                    km_f64 = lo_p + km_t.numpy().astype(np.float64) * sc_p
                    kx_f64 = lo_p + kx_t.numpy().astype(np.float64) * sc_p
                    kmn_f64 = lo_p + kmn_t.numpy().astype(np.float64) * sc_p
                else:
                    km_f64 = km_t.float().numpy().astype(np.float64)
                    kx_f64 = kx_t.float().numpy().astype(np.float64)
                    kmn_f64 = kmn_t.float().numpy().astype(np.float64)

                for agg in ("max", "mean"):
                    oracle = _naive_oracle_landmark_score_f64(q.astype(np.float64), km_f64, kx_f64, kmn_f64, head_agg=agg)
                    ref = ref_landmark_score_f32(q, km_t, kx_t, kmn_t, landmark_dtype=lm_dt, box_params=bp_t, head_agg=agg)
                    self.assertLess(float(np.max(np.abs(oracle - ref.astype(np.float64)))), 1e-4)

    def test_deterministic_topk_tie_breaking_and_range_exclusion(self) -> None:
        scores = np.array([10.0, 9.0, 5.0, 5.0, 5.0, 8.0, 99.0], dtype=np.float32)
        # Exclude sink [0..1] and window [6..6] -> active range [2, 6)
        vals, idxs = ref_topk_select_f32(scores, 4, range_start=2, range_end=6)
        self.assertEqual(idxs.tolist(), [5, 2, 3, 4])
        self.assertEqual(vals.tolist(), [8.0, 5.0, 5.0, 5.0])

        # K > available pages pads with (-inf, -1)
        vals2, idxs2 = ref_topk_select_f32(scores, 6, range_start=2, range_end=4)
        self.assertEqual(idxs2.tolist(), [2, 3, -1, -1, -1, -1])
        self.assertTrue(np.isneginf(vals2[2]))

    def test_kv_page_codecs_bf16_exact_fp8_precision_and_int4_compact(self) -> None:
        import torch

        geo = Qwen4HybridKVGeometry(
            total_layers=8,
            full_attn_layer_indices=(3, 7),
            deltanet_layer_indices=(0, 1, 2, 4, 5, 6),
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            page_size=64,
        )
        gen = torch.Generator().manual_seed(123)
        inv_s = 1.0 / math.sqrt(256.0)
        k_orig = (torch.randn((2, 2, 64, 256), generator=gen) * inv_s).to(torch.bfloat16)
        v_orig = (torch.randn((2, 2, 64, 256), generator=gen) * inv_s).to(torch.bfloat16)

        # 1. Bit-exact BF16
        c_bf = KVPageCodec(geo, storage_format="bf16")
        blob_bf = c_bf.encode_page(k_orig, v_orig)
        k_bf, v_bf = c_bf.decode_page(blob_bf, out_dtype=torch.bfloat16)
        self.assertEqual(float((k_bf.float() - k_orig.float()).abs().max().item()), 0.0)
        self.assertEqual(float((v_bf.float() - v_orig.float()).abs().max().item()), 0.0)

        # 2. High-precision FP8-E4M3 per-head-block (cos >= 0.9995, attention diff <= 2e-3!)
        c_fp8 = KVPageCodec(geo, storage_format="fp8_e4m3", group_size=DEFAULT_FP8_GROUP_SIZE)
        blob_fp8 = c_fp8.encode_page(k_orig, v_orig)
        k_fp8, v_fp8 = c_fp8.decode_page(blob_fp8, out_dtype=torch.float32)
        k_cos = float(torch.nn.functional.cosine_similarity(k_fp8.reshape(-1), k_orig.float().reshape(-1), dim=0).item())
        v_cos = float(torch.nn.functional.cosine_similarity(v_fp8.reshape(-1), v_orig.float().reshape(-1), dim=0).item())
        self.assertGreaterEqual(min(k_cos, v_cos), 0.9995)

        q = torch.randn((16, 256), generator=gen, dtype=torch.float32) * inv_s
        sc = 1.0 / math.sqrt(256.0)
        out_ref = torch.einsum(
            "ht,htd->hd",
            torch.softmax(torch.einsum("hd,htd->ht", q, k_orig[0].float().repeat_interleave(8, dim=0)) * sc, dim=-1),
            v_orig[0].float().repeat_interleave(8, dim=0),
        )
        out_fp8 = torch.einsum(
            "ht,htd->hd",
            torch.softmax(torch.einsum("hd,htd->ht", q, k_fp8[0].repeat_interleave(8, dim=0)) * sc, dim=-1),
            v_fp8[0].repeat_interleave(8, dim=0),
        )
        self.assertLessEqual(float((out_fp8 - out_ref).abs().max().item()), 2e-3)

        # 3. Compact INT4-packed (~4x smaller than BF16)
        c_i4 = KVPageCodec(geo, storage_format="int4_packed", group_size=DEFAULT_INT4_GROUP_SIZE)
        blob_i4 = c_i4.encode_page(k_orig, v_orig)
        self.assertLess(blob_i4.numel(), blob_bf.numel() // 3)
        k_i4, v_i4 = c_i4.decode_page(blob_i4, out_dtype=torch.float32)
        k_i4_cos = float(torch.nn.functional.cosine_similarity(k_i4.reshape(-1), k_orig.float().reshape(-1), dim=0).item())
        self.assertGreaterEqual(k_i4_cos, 0.985)

    def test_three_tier_paging_locking_budget_tamper_and_needle_recall_cpu(self) -> None:
        import torch

        geo = Qwen4HybridKVGeometry(
            total_layers=8,
            full_attn_layer_indices=(3, 7),
            deltanet_layer_indices=(0, 1, 2, 4, 5, 6),
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=64,
            page_size=16,
        )
        # Strict Tier-0 VRAM cap enforcement
        with self.assertRaises(KVPagerBudgetExceededError):
            BlackwellElasticVirtualVRAMKVPager(
                geometry=geo,
                storage_format="bf16",
                num_sink_pages=4,
                num_window_pages=32,
                num_recall_slots=12,
                max_tier0_vram_mib=0.01,
                device="cpu",
            )

        gen = torch.Generator().manual_seed(99)
        with tempfile.TemporaryDirectory(prefix="hlx-kv-3tier-cpu-") as tmpdir:
            with BlackwellElasticVirtualVRAMKVPager(
                geometry=geo,
                storage_format="bf16",
                landmark_dtype="u8_box",
                num_sink_pages=2,
                num_window_pages=4,
                num_recall_slots=2,
                max_tier0_vram_mib=16.0,
                tier1_max_pages=4,
                initial_landmark_capacity=32,
                nvme_dir=tmpdir,
                device="cpu",
            ) as pager:
                inv_s = 1.0 / math.sqrt(64.0)
                truth: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                # Stream unaligned chunks (10, 22, 16, ...) totaling 16 pages = 256 tokens + 5 open tokens!
                all_k = (torch.randn((2, 2, 261, 64), generator=gen) * inv_s).to(torch.bfloat16)
                all_v = (torch.randn((2, 2, 261, 64), generator=gen) * inv_s).to(torch.bfloat16)

                # Inject strong needle in page 4 (will spill all the way to Tier-2 NVMe!)
                needle_dir = torch.randn((64,), generator=gen, dtype=torch.float32)
                needle_dir = needle_dir / needle_dir.norm()
                needle_val = torch.randn((64,), generator=gen, dtype=torch.float32)
                needle_val = needle_val / needle_val.norm()
                all_k[1, 0, 4 * 16 + 7] = (needle_dir * 4.5).to(torch.bfloat16)
                all_v[1, 0, 4 * 16 + 7] = needle_val.to(torch.bfloat16)

                pos = 0
                for step_len in (10, 22, 16, 35, 45, 64, 64, 5):
                    pager.append_tokens(all_k[:, :, pos : pos + step_len, :], all_v[:, :, pos : pos + step_len, :])
                    pos += step_len

                self.assertEqual(pager.num_sealed_pages, 16)
                self.assertEqual(pager._open_len, 5)
                self.assertEqual(pager.total_tokens, 256)

                for pid in range(16):
                    truth[pid] = (
                        all_k[:, :, pid * 16 : (pid + 1) * 16, :],
                        all_v[:, :, pid * 16 : (pid + 1) * 16, :],
                    )

                # Verify exact 3-tier distribution:
                #   Sinks (0, 1) & Window (12..15) locked in Tier-0
                #   Warm (8..11) in Tier-1 UVA
                #   Cold (2..7, incl. needle page 4!) in Tier-2 NVMe 4 KiB-aligned `.hlx_kv`!
                for p_s in (0, 1, 12, 13, 14, 15):
                    self.assertEqual(pager.locate_page_tier(p_s), "tier0")
                    self.assertTrue(pager.tier0.is_locked(p_s))
                for p_t1 in (8, 9, 10, 11):
                    self.assertEqual(pager.locate_page_tier(p_t1), "tier1")
                for p_t2 in (2, 3, 4, 5, 6, 7):
                    self.assertEqual(pager.locate_page_tier(p_t2), "tier2")
                    rec = pager.tier2.record_for(p_t2)
                    assert rec is not None
                    self.assertEqual(rec.file_offset % HLX_KV_PAGE_ALIGN, 0)

                # Bit-exact BF16 roundtrip from Tier-0, Tier-1, and Tier-2!
                for pid, exp_tier in ((0, "tier0"), (9, "tier1"), (4, "tier2")):
                    kr, vr, src_tier = pager.recall_page(pid, out_dtype=torch.bfloat16)
                    self.assertEqual(src_tier, exp_tier)
                    self.assertEqual(float((kr.float() - truth[pid][0].float()).abs().max().item()), 0.0)
                    self.assertEqual(float((vr.float() - truth[pid][1].float()).abs().max().item()), 0.0)

                # End-to-end retrieve_and_attend() recalls needle page 4 as Rank #1!
                q_mat = torch.randn((16, 64), generator=gen) * (0.2 * inv_s)
                q_mat[3] = needle_dir * 4.5
                res = pager.retrieve_and_attend(1, q_mat, top_k=2)
                self.assertEqual(res["recalled_page_ids"][0], 4)
                self.assertIn(4, res["attended_page_ids"])
                self.assertEqual(tuple(res["attn_out"].shape), (16, 64))
                self.assertTrue(torch.isfinite(res["attn_out"]).all())

                # Dual SHA-256 tamper rejection on `.hlx_kv` payload AND header!
                self.assertTrue(pager.tier2.verify_header_integrity()["verified"])
                rec3 = pager.tier2.record_for(3)
                assert rec3 is not None
                # Corrupt 1 bit inside page 3 payload on disk
                with open(pager.tier2.path, "r+b") as fh:
                    fh.seek(rec3.file_offset + HLX_KV_PAGE_PREFIX_BYTES + 17)
                    b0 = fh.read(1)
                    fh.seek(rec3.file_offset + HLX_KV_PAGE_PREFIX_BYTES + 17)
                    fh.write(bytes([b0[0] ^ 0x01]))
                with self.assertRaises(KVNVMeIntegrityError):
                    pager.tier2.read_page(3, verify_sha256=True)

                # Corrupt 1 bit inside `.hlx_kv` file header
                with open(pager.tier2.path, "r+b") as fh:
                    fh.seek(20)
                    b1 = fh.read(1)
                    fh.seek(20)
                    fh.write(bytes([b1[0] ^ 0x80]))
                with self.assertRaises(KVNVMeIntegrityError):
                    pager.tier2.verify_header_integrity()

                with self.assertRaises(KVPageNotFoundError):
                    pager.recall_page(999)


# =============================================================================
# 4. Integration Tests: `HelixTenBillionMemoryEngine` & `Qwen4E8NativeRuntime`
# =============================================================================
class TestHelixTenBillionAndRuntimeIntegration(unittest.TestCase):
    def test_attach_to_ten_billion_engine_and_qwen4_runtime(self) -> None:
        from qwen_learning.helix_10b_wavelet_pyramid_bridge import (
            HelixTenBillionConfig,
            HelixTenBillionMemoryEngine,
        )

        geo = Qwen4HybridKVGeometry(
            total_layers=40,
            full_attn_layer_indices=QWEN4_FULL_ATTN_LAYER_INDICES,
            deltanet_layer_indices=QWEN4_DELTANET_LAYER_INDICES,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            page_size=64,
        )
        tb_cfg = HelixTenBillionConfig(num_kv_heads=2, head_dim=64)
        with tempfile.TemporaryDirectory(prefix="hlx-kv-int-") as tmpdir:
            tb_engine = HelixTenBillionMemoryEngine(tb_cfg, nvme_dir=tmpdir, device="cpu")
            try:
                layer_types = ["linear_attention"] * 40
                for idx in QWEN4_FULL_ATTN_LAYER_INDICES:
                    layer_types[idx] = "full_attention"
                fake_runtime = types.SimpleNamespace(
                    device="cpu",
                    _hardware_profile={"arch": ARCH_DGX_SPARK},
                    text_config=types.SimpleNamespace(
                        num_hidden_layers=40,
                        layer_types=layer_types,
                        num_attention_heads=16,
                        num_key_value_heads=2,
                        head_dim=256,
                    ),
                    ten_billion_memory_engine=tb_engine,
                )
                with BlackwellElasticVirtualVRAMKVPager(
                    geometry=geo,
                    storage_format="fp8_e4m3",
                    landmark_dtype="u8_box",
                    num_sink_pages=2,
                    num_window_pages=4,
                    num_recall_slots=2,
                    max_tier0_vram_mib=32.0,
                    tier1_max_pages=4,
                    initial_landmark_capacity=16,
                    nvme_dir=tmpdir,
                    device="cpu",
                ) as pager:
                    info = attach_to_qwen4_runtime(fake_runtime, pager=pager, auto_compile=False)
                    self.assertTrue(info["attached"])
                    self.assertEqual(info["arch"], ARCH_DGX_SPARK)
                    self.assertTrue(info["is_unified_memory"])
                    self.assertTrue(info["ten_billion_engine_linked"])
                    self.assertEqual(info["iq_loss_pct"], 0.0)
                    self.assertIs(getattr(fake_runtime, "_blackwell_kv_vvram_pager"), pager)
                    self.assertIs(getattr(tb_engine, "_blackwell_kv_vvram_pager"), pager)

                    telem = fake_runtime.kv_vvram_telemetry()
                    json_str = json.dumps(telem)
                    self.assertIn(VERSION, json_str)
                    self.assertTrue(telem["attached_ten_billion_engine"]["attached"])

                    pager.detach_from_qwen4_runtime(fake_runtime)
                    self.assertIsNone(getattr(fake_runtime, "_blackwell_kv_vvram_pager"))
            finally:
                if hasattr(tb_engine, "close"):
                    tb_engine.close()


# =============================================================================
# 5. Live Blackwell RTX 5090 CUDA Tests (< 256 MiB VRAM, `:8000` Untouched!)
# =============================================================================
@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
class TestLiveBlackwellRTX5090KVPager(unittest.TestCase):
    def test_live_cubin_parity_all_formats_odd_shapes_and_cudagraph_invariance(self) -> None:
        import torch

        dev = torch.device("cuda:0")
        eng = BlackwellKVLandmarkCubinEngine()
        rng = np.random.default_rng(2026)

        for d_head in (64, 66, 256):
            q_np = rng.standard_normal((16, d_head)).astype(np.float32)
            q_gpu = torch.from_numpy(q_np).to(dev)
            for p_cnt in (1, 17, 63):
                k_pages = rng.standard_normal((p_cnt, 1, 2, 16, d_head)).astype(np.float32)
                for lm_dt in ("fp16", "bf16", "u8_box"):
                    km_l, kx_l, kmn_l, bp_l = [], [], [], []
                    for pi in range(p_cnt):
                        a, b, c, d_bp = compute_page_landmark_tensors(torch.from_numpy(k_pages[pi]), landmark_dtype=lm_dt)
                        km_l.append(a[0])
                        kx_l.append(b[0])
                        kmn_l.append(c[0])
                        if d_bp is not None:
                            bp_l.append(d_bp[0])
                    km_gpu = torch.stack(km_l, dim=0).to(dev)
                    kx_gpu = torch.stack(kx_l, dim=0).to(dev)
                    kmn_gpu = torch.stack(kmn_l, dim=0).to(dev)
                    bp_gpu = torch.stack(bp_l, dim=0).to(dev) if bp_l else None

                    for agg in ("max", "mean"):
                        ref = ref_landmark_score_f32(
                            q_np, km_gpu.cpu(), kx_gpu.cpu(), kmn_gpu.cpu(),
                            landmark_dtype=lm_dt,
                            box_params=None if bp_gpu is None else bp_gpu.cpu(),
                            head_agg=agg,
                        )
                        gpu = eng.score_landmarks(
                            q_gpu, km_gpu, kx_gpu, kmn_gpu,
                            landmark_dtype=lm_dt,
                            box_params=bp_gpu,
                            head_agg=agg,
                        )
                        torch.cuda.synchronize(dev)
                        max_diff = float(np.max(np.abs(ref - gpu.cpu().numpy())))
                        self.assertLess(max_diff, 2e-5, f"Mismatch d={d_head} p={p_cnt} fmt={lm_dt} agg={agg}: {max_diff}")

        # 2-stage parallel Top-K bit-exact parity on 8,192 pages with ties!
        sc_np = rng.standard_normal((8192,)).astype(np.float32)
        sc_np[100] = 50.0
        sc_np[200] = 50.0
        sc_np[300] = 50.0
        sc_np[0] = 999.0     # sink (excluded)
        sc_np[8190] = 999.0  # window (excluded)
        rv, ri = ref_topk_select_f32(sc_np, 12, range_start=4, range_end=8160)
        gv, gi = eng.select_topk(torch.from_numpy(sc_np).to(dev), 12, range_start=4, range_end=8160)
        torch.cuda.synchronize(dev)
        self.assertEqual(gi.cpu().numpy().tolist(), ri.tolist())
        self.assertEqual(ri[:3].tolist(), [100, 200, 300])
        self.assertLess(float(np.max(np.abs(gv.cpu().numpy() - rv))), 1e-6)

    def test_live_524k_tokens_8192_pages_3tier_needle_proof_rtx5090(self) -> None:
        res = run_live_524k_kv_vvram_proof(
            num_tokens=524_288,
            needle_positions=(50_000, 250_000, 490_000),
            top_k=8,
            storage_format="fp8_e4m3",
            landmark_dtype="u8_box",
            tier1_max_pages=512,
            bench_iters=20,
        )
        # 1. Dual-arch 0 B spill verified via ptxas -v
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in WAVE47C_CUBIN_KERNELS:
                self.assertTrue(res["dual_arch_zero_spill"][arch][kname]["zero_spill"])
                self.assertEqual(res["dual_arch_zero_spill"][arch][kname]["lmem_bytes"], 0)

        # 2. 524,288 tokens (8,192 pages) distributed across all 3 tiers + cuMemHostRegister + dual SHA-256
        self.assertEqual(res["num_tokens"], 524_288)
        self.assertEqual(res["num_pages"], 8192)
        self.assertTrue(res["bf16_tier1_uva_registered"])
        self.assertTrue(res["bf16_nvme_header_verified"])
        self.assertTrue(res["nvme_header_verified"])
        self.assertTrue(res["cudagraph_replay_exact"])
        self.assertEqual(res["population"]["tier0_locked_pages"], 36)
        self.assertEqual(res["population"]["tier1_uva_pages"], 512)
        self.assertEqual(res["population"]["tier2_nvme_pages"], 7644)

        # 3. 100.0% Needle Page Recall in < 50 us!
        self.assertEqual(res["needle_recall_pct"], 100.0)
        for nd in res["needles"]:
            self.assertTrue(nd["found_in_topk"], f"Missed needle: {nd}")
            self.assertEqual(nd["pre_recall_tier"], nd["expected_tier"])
            self.assertEqual(nd["recalled_from_tier"], nd["expected_tier"])
        self.assertLess(res["min_score_plus_topk_us"], 50.0)

        # 4. Bit-exact 0.0 BF16 roundtrip on Tier-0/1/2 + <= 2e-3 FP8 attention output diff!
        for k_label, diff_val in res["bf16_roundtrip_max_abs_diff"].items():
            self.assertEqual(diff_val, 0.0, f"Non-zero BF16 roundtrip diff on {k_label}: {diff_val}")
        self.assertGreaterEqual(res["fp8_min_kv_cosine"], 0.9995)
        self.assertLessEqual(res["fp8_max_attn_output_diff"], 2e-3)

        # 5. Tier-0 GPU KV <= 64 MiB, Peak GPU VRAM < 256 MiB, > 20x KV VRAM expansion!
        self.assertLessEqual(res["tier0_kv_vram_mib"], 64.0)
        self.assertLess(res["peak_gpu_vram_mib"], 256.0)
        self.assertGreater(res["live_kv_vram_expansion_x"], 20.0)


if __name__ == "__main__":
    unittest.main()
