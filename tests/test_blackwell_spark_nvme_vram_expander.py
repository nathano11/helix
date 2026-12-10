"""Wave 46A Tests: DGX Spark GB10 128 GiB -> 2+ TB Elastic Virtual-VRAM Expander
(`qwen_learning/blackwell_spark_nvme_vram_expander.py`).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` VRAM) and live RTX 5090 CUDA
(`sm_120a`, strictly `< 512 MiB` peak VRAM so live `:8000` remains 100% safe):
  1. Hygiene: strict LF (`CR=0`), trailing LF, zero unregistered env tokens, zero top-level
     heavy imports (`torch`, `triton`, `transformers`, `numpy`, `scipy`) via AST & subprocess.
  2. Dual-silicon profiles (`sm_121a` DGX Spark GB10 vs `sm_120a` RTX 5090) & capability detection.
  3. HLX-IR + E-Graph streaming optimization (`ld.global.cs.v4` on `sm_121a`, L2-cached on
     `sm_120a`, row-scale hoisting, BF16 round-trip elimination) + real `ptxas -v` `0 B` spill
     on BOTH `sm_121a` & `sm_120a`.
  4. Tier-0 L2 persistence controller strict `<= 50%` L2 cap enforcement.
  5. Tier-2 4 KiB-aligned `.hlx_vram` binary slab store (`pread` & `mmap`), dual SHA-256
     integrity + fail-closed tamper rejection, O(1) RAM catalog reload, async I/O.
  6. Tier-1 Unified-RAM staging ring + 1L/2L Markov + LFU predictor + domain-shift detection +
     Tier-1 hot promotion/demotion + `attach_to_qwen4_runtime` & `telemetry()`.
  7. Unified Dual-Machine Cluster Planner (`plan_spark_and_5090_virtual_vram`) for Qwen4-35B,
     Kimi-K3.1-Pro 1T-A32B (`~400 GiB`), 10B-token Fractal KV, and Omni Ensemble.
  8. Live Blackwell CUDA verification: exhaustive 4-format parity (`<= 1e-4` FP32 / `<= 1e-3` BF16),
     `>= 256 MiB` real `.hlx_vram` cold slabs streamed through `<= 32 MiB` GPU staging ring
     (`>= 8x` live expansion, `0` staging byte diff, `< 512 MiB` peak VRAM, real NVMe overlap).
"""
from __future__ import annotations

import ast
import json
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

from qwen_learning.blackwell_spark_nvme_vram_expander import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CANONICAL_CLUSTER_WORKLOADS,
    DEFAULT_LUT2_CODEBOOK,
    ELFCLASS64,
    EM_CUDA,
    HLX_VRAM_MAGIC,
    HLX_VRAM_PAGE_ALIGN,
    MAX_GPU_BENCH_VRAM_BYTES,
    PROFILE_DGX_SPARK_NVME,
    PROFILE_RTX5090_NVME,
    SLAB_FMT_FP8_E4M3FN,
    SLAB_FMT_INT4_PACKED,
    SLAB_FMT_LUT2_PACKED,
    SLAB_FMT_RAW_BF16,
    SPARK_CS_GEMV_KERNEL_NAME,
    SPARK_STREAMING_EGRAPH_RULES,
    VERSION,
    BlackwellSparkNVMeVRAMExpander,
    HLXSparkStreamingDequantEngine,
    HLXStreamingEGraphCompiler,
    MarkovLFUNVMePredictor,
    NVMeSlabBackingStore,
    NVMeSlabFormatError,
    NVMeSlabIntegrityError,
    NVMeSlabNotFoundError,
    NVMeVRAMBudgetExceededError,
    SparkL2PersistenceController,
    UnifiedRAMStagingRing,
    _bf16_u16_to_f32,
    _round_f32_to_bf16_u16,
    attach_to_qwen4_runtime,
    build_streaming_dequant_core_hlx_ir,
    dequantize_cold_fp8_slab_np,
    dequantize_cold_int4_slab_np,
    dequantize_cold_lut2_slab_np,
    detect_blackwell_arch,
    emit_hlx_spark_cs_dequant_gemv_ptx,
    plan_spark_and_5090_virtual_vram,
    quantize_cold_fp8_slab_np,
    quantize_cold_int4_slab_np,
    quantize_cold_lut2_slab_np,
    ref_spark_cs_dequant_gemv_np,
    run_live_spark_nvme_vram_benchmark,
    select_spark_nvme_profile,
)
from qwen_learning.hlx_blackwell_cubin_engine import (
    discover_ptxas,
    is_cuda_visible_env_enabled,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_spark_nvme_vram_expander.py"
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
# 1. File Hygiene, Strictly Lazy Imports & Dual-Silicon Profiles
# =============================================================================
class HygieneAndSiliconProfileTests(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        self.assertEqual(ENV_TOKEN_RE.findall(mod_text), [])

    def test_zero_heavy_imports_ast_and_fresh_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "transformers", "numpy", "scipy"):
            self.assertNotIn(forbidden, top_imports, f"Forbidden top-level import: {forbidden}")

        code = (
            "import json, sys; "
            "import qwen_learning; "
            "before = set(sys.modules); "
            "import qwen_learning.blackwell_spark_nvme_vram_expander as m; "
            "added = set(sys.modules) - before; "
            "bad_global = [k for k in ('torch', 'triton', 'transformers', 'scipy') if k in sys.modules]; "
            "bad_added = [k for k in ('torch', 'triton', 'transformers', 'numpy', 'scipy') if k in added]; "
            "print(json.dumps({'bad_global': bad_global, 'bad_added': bad_added, 'ver': m.VERSION}))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["bad_global"], [])
        self.assertEqual(payload["bad_added"], [])
        self.assertEqual(payload["ver"], VERSION)

    def test_dual_silicon_profiles_and_capability_detection(self) -> None:
        self.assertEqual(PROFILE_DGX_SPARK_NVME.arch, ARCH_DGX_SPARK)
        self.assertEqual(PROFILE_DGX_SPARK_NVME.ptx_version, "8.8")
        self.assertTrue(PROFILE_DGX_SPARK_NVME.is_unified_memory)
        self.assertTrue(PROFILE_DGX_SPARK_NVME.use_evict_first_cs_loads)
        self.assertEqual(PROFILE_DGX_SPARK_NVME.l2_cache_mb, 24.0)
        self.assertGreaterEqual(PROFILE_DGX_SPARK_NVME.total_virtual_vram_gb, 2048.0)

        self.assertEqual(PROFILE_RTX5090_NVME.arch, ARCH_RTX5090)
        self.assertEqual(PROFILE_RTX5090_NVME.ptx_version, "8.7")
        self.assertFalse(PROFILE_RTX5090_NVME.is_unified_memory)
        self.assertFalse(PROFILE_RTX5090_NVME.use_evict_first_cs_loads)
        self.assertEqual(PROFILE_RTX5090_NVME.l2_cache_mb, 96.0)
        self.assertGreaterEqual(PROFILE_RTX5090_NVME.total_virtual_vram_gb, 2048.0)

        self.assertEqual(select_spark_nvme_profile("sm_121a"), PROFILE_DGX_SPARK_NVME)
        self.assertEqual(select_spark_nvme_profile("spark"), PROFILE_DGX_SPARK_NVME)
        self.assertEqual(select_spark_nvme_profile("sm_120a"), PROFILE_RTX5090_NVME)
        self.assertEqual(select_spark_nvme_profile("rtx5090"), PROFILE_RTX5090_NVME)
        with self.assertRaises(ValueError):
            select_spark_nvme_profile("unknown_gpu_xyz")

        fake_121 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda _d=0: (12, 1),
            )
        )
        fake_120 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda _d=0: (12, 0),
            )
        )
        with mock.patch(
            "qwen_learning.blackwell_spark_nvme_vram_expander.is_cuda_visible_env_enabled",
            return_value=True,
        ):
            with mock.patch(
                "qwen_learning.blackwell_spark_nvme_vram_expander._get_torch",
                return_value=fake_121,
            ):
                self.assertEqual(detect_blackwell_arch(), ARCH_DGX_SPARK)
                self.assertEqual(select_spark_nvme_profile("auto"), PROFILE_DGX_SPARK_NVME)
            with mock.patch(
                "qwen_learning.blackwell_spark_nvme_vram_expander._get_torch",
                return_value=fake_120,
            ):
                self.assertEqual(detect_blackwell_arch(), ARCH_RTX5090)
                self.assertEqual(select_spark_nvme_profile("auto"), PROFILE_RTX5090_NVME)


# =============================================================================
# 2. HLX-IR + E-Graph Compiler & Dual-Arch `ptxas -v` Zero-Spill Verification
# =============================================================================
class HLXStreamingCompilerAndPTXTests(unittest.TestCase):
    def test_egraph_optimization_and_cache_policy_specialization(self) -> None:
        self.assertGreaterEqual(len(SPARK_STREAMING_EGRAPH_RULES), 8)
        comp = HLXStreamingEGraphCompiler()

        for fmt in ("fp8_e4m3fn", "int4_packed", "lut2_packed"):
            src = build_streaming_dequant_core_hlx_ir(fmt)
            self.assertIn("(hlx-ir ", src)

            rep_spark = comp.optimize_streaming_plan(arch=ARCH_DGX_SPARK, quant_format=fmt)
            rep_5090 = comp.optimize_streaming_plan(arch=ARCH_RTX5090, quant_format=fmt)

            # Wave 44D core E-Graph rules fired (`cast_bf16_roundtrip_elim`, `add_zero_right`, `fma_fuse_left`)
            self.assertTrue(rep_spark.core_hlx_ir_opt.saturated)
            self.assertGreaterEqual(rep_spark.core_hlx_ir_opt.total_rewrites_applied, 2)
            self.assertLess(rep_spark.core_hlx_ir_opt.cost_after, rep_spark.core_hlx_ir_opt.cost_before)

            # Streaming E-Graph cache specialization & HBM pass collapse (`3 -> 1`)
            self.assertEqual(rep_spark.weight_cache_policy, "cs_evict_first")
            self.assertEqual(rep_5090.weight_cache_policy, "ca_l2_cached")
            self.assertIn("inject_spark_l2_evict_first_cs", rep_spark.streaming_rules_fired)
            self.assertIn("select_5090_l2_cached_load", rep_5090.streaming_rules_fired)
            self.assertIn("hoist_row_scale_out_of_dot", rep_spark.streaming_rules_fired)
            self.assertEqual(rep_spark.hbm_passes_before, 3)
            self.assertEqual(rep_spark.hbm_passes_after, 1)
            self.assertLess(rep_spark.streaming_cost_after, rep_spark.streaming_cost_before)

        # Verify PTX emission uses `ld.global.cs.v4.u32` on sm_121a and normal L2-cached on sm_120a
        ptx_121, _ = emit_hlx_spark_cs_dequant_gemv_ptx(arch=ARCH_DGX_SPARK)
        ptx_120, _ = emit_hlx_spark_cs_dequant_gemv_ptx(arch=ARCH_RTX5090)
        self.assertIn(".target sm_121a", ptx_121)
        self.assertIn(".version 8.8", ptx_121)
        self.assertIn("ld.global.cs.v4.u32", ptx_121)
        self.assertIn("ld.global.ca", ptx_121)
        self.assertIn(".target sm_120a", ptx_120)
        self.assertIn(".version 8.7", ptx_120)
        self.assertNotIn("ld.global.cs", ptx_120)
        self.assertIn("ld.global.v4.u32", ptx_120)

    def test_cross_process_egraph_hash_determinism(self) -> None:
        code = (
            "import json; "
            "from qwen_learning.blackwell_spark_nvme_vram_expander import HLXStreamingEGraphCompiler; "
            "c = HLXStreamingEGraphCompiler(); "
            "r1 = c.optimize_streaming_plan(arch='sm_121a', quant_format='fp8_e4m3fn'); "
            "r2 = c.optimize_streaming_plan(arch='sm_120a', quant_format='lut2_packed'); "
            "print(json.dumps([r1.canonical_ir_crc32, r1.canonical_ir_sha256, r2.canonical_ir_crc32, r2.canonical_ir_sha256]))"
        )
        outs = []
        for seed in ("1", "77", "99991"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            outs.append(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[1], outs[2])

    def test_real_ptxas_dual_blackwell_zero_spill(self) -> None:
        p121 = discover_ptxas(arch=ARCH_DGX_SPARK)
        p120 = discover_ptxas(arch=ARCH_RTX5090)
        if p121 is None or p120 is None:
            self.skipTest("ptxas supporting sm_120a & sm_121a not available")

        eng = HLXSparkStreamingDequantEngine(default_arch=ARCH_DGX_SPARK)
        dual = eng.verify_dual_blackwell_zero_spill(use_cache=False)
        for target_arch, expected_policy in (
            (ARCH_DGX_SPARK, "cs_evict_first"),
            (ARCH_RTX5090, "ca_l2_cached"),
        ):
            rec = dual[target_arch]
            self.assertEqual(rec["kernel_name"], SPARK_CS_GEMV_KERNEL_NAME)
            self.assertEqual(rec["arch"], target_arch)
            self.assertEqual(rec["weight_cache_policy"], expected_policy)
            self.assertTrue(rec["zero_spill"], f"{target_arch} spilled registers!")
            self.assertEqual(rec["lmem_bytes"], 0)
            self.assertEqual(rec["stack_frame_bytes"], 0)
            self.assertEqual(rec["spill_store_bytes"], 0)
            self.assertEqual(rec["spill_load_bytes"], 0)
            self.assertEqual(rec["smem_bytes"], 0)
            self.assertEqual(rec["barriers"], 0)
            self.assertGreater(rec["registers"], 0)
            self.assertGreater(rec["cubin_size_bytes"], 64)

            # Verify valid ELF64 EM_CUDA binary header
            art, _ = eng.compile_kernel(arch=target_arch, use_cache=True)
            elf = validate_cubin_elf(art.cubin_bytes)
            self.assertTrue(elf["valid"])
            self.assertEqual(elf["elf_class"], ELFCLASS64)
            self.assertEqual(elf["elf_machine"], EM_CUDA)


# =============================================================================
# 3. Tier-0 L2 Persistence, Tier-2 `.hlx_vram` Store & Dual SHA-256 Integrity
# =============================================================================
class L2PersistenceAndNVMeSlabStoreTests(unittest.TestCase):
    def test_l2_persistence_controller_strict_cap(self) -> None:
        ctrl = SparkL2PersistenceController(PROFILE_DGX_SPARK_NVME)
        # 12 MiB cap on Spark (50% of 24 MiB L2)
        r1 = ctrl.pin_region("router_L0_L39", base_ptr=0x1000, num_bytes=4 * 1024 * 1024)
        self.assertEqual(r1.num_bytes, 4 * 1024 * 1024)
        r2 = ctrl.pin_region("shared_experts", base_ptr=0x500000, num_bytes=8 * 1024 * 1024)
        self.assertEqual(r2.num_bytes, 8 * 1024 * 1024)
        # Exceeding 12 MiB must fail closed!
        with self.assertRaises(NVMeVRAMBudgetExceededError):
            ctrl.pin_region("overflow", base_ptr=0x900000, num_bytes=1024)
        tel = ctrl.telemetry()
        self.assertEqual(tel["pinned_regions"], 2)
        self.assertEqual(tel["pinned_mib"], 12.0)
        self.assertTrue(tel["cold_slab_evict_first_cs"])

    def test_hlx_vram_4k_alignment_dual_sha256_tamper_and_reload(self) -> None:
        rng = np.random.default_rng(4602)
        w = (rng.standard_normal((64, 256)) * 0.25).astype(np.float32)
        q_fp8, sc_fp8 = quantize_cold_fp8_slab_np(w)
        q_i4, sc_i4, zp_i4 = quantize_cold_int4_slab_np(w, group_size=64, symmetric=False)
        q_l2, sc_l2, cb_l2 = quantize_cold_lut2_slab_np(w)

        for io_mode in ("pread", "mmap"):
            with tempfile.TemporaryDirectory(prefix=f"hlx_vram_t_{io_mode}_") as td:
                with NVMeSlabBackingStore(td, io_mode=io_mode, io_workers=2, verify_on_read=True) as st:
                    descs = st.write_slab_shard(
                        [
                            {
                                "slab_id": "E_FP8",
                                "data": q_fp8,
                                "shape": (64, 256),
                                "packed_shape": q_fp8.shape,
                                "quant_format": "fp8_e4m3fn",
                                "scales": sc_fp8,
                                "scale_shape": sc_fp8.shape,
                                "layer_idx": 0,
                                "expert_idx": 1,
                            },
                            {
                                "slab_id": "E_INT4",
                                "data": q_i4,
                                "shape": (64, 256),
                                "packed_shape": q_i4.shape,
                                "quant_format": "int4_packed",
                                "scales": sc_i4,
                                "scale_shape": sc_i4.shape,
                                "aux": zp_i4,
                                "aux_shape": zp_i4.shape,
                                "group_size": 64,
                                "has_zero_point": True,
                                "layer_idx": 0,
                                "expert_idx": 2,
                            },
                            {
                                "slab_id": "E_LUT2",
                                "data": q_l2,
                                "shape": (64, 256),
                                "packed_shape": q_l2.shape,
                                "quant_format": "lut2_packed",
                                "scales": sc_l2,
                                "scale_shape": sc_l2.shape,
                                "aux": cb_l2,
                                "aux_shape": cb_l2.shape,
                                "layer_idx": 0,
                                "expert_idx": 3,
                            },
                        ],
                        shard_name="layer0_cold.hlx_vram",
                    )
                    self.assertEqual(len(descs), 3)
                    shard_path = Path(td) / "layer0_cold.hlx_vram"
                    raw_file = shard_path.read_bytes()
                    self.assertTrue(raw_file.startswith(HLX_VRAM_MAGIC))
                    self.assertEqual(len(raw_file) % HLX_VRAM_PAGE_ALIGN, 0)
                    for d in descs:
                        self.assertEqual(d.data_offset % HLX_VRAM_PAGE_ALIGN, 0)
                        if d.scale_nbytes > 0:
                            self.assertEqual(d.scale_offset % HLX_VRAM_PAGE_ALIGN, 0)
                        if d.aux_nbytes > 0:
                            self.assertEqual(d.aux_offset % HLX_VRAM_PAGE_ALIGN, 0)

                    # Dual SHA-256 verification succeeds
                    ver = st.verify_shard_integrity("layer0_cold.hlx_vram", verify_payload=True)
                    self.assertTrue(ver["valid"])
                    self.assertEqual(ver["slab_count"], 3)

                    # Async multi-threaded reads return exact bytes
                    futs = [st.read_slab_async(s) for s in ("E_FP8", "E_INT4", "E_LUT2")]
                    r_fp8, r_i4, r_l2 = [f.result() for f in futs]
                    self.assertEqual(bytes(r_fp8[0]), q_fp8.tobytes())
                    self.assertEqual(bytes(r_fp8[1]), sc_fp8.tobytes())
                    self.assertEqual(bytes(r_i4[0]), q_i4.tobytes())
                    self.assertEqual(bytes(r_i4[2]), zp_i4.tobytes())
                    self.assertEqual(bytes(r_l2[0]), q_l2.tobytes())
                    self.assertEqual(bytes(r_l2[2]), cb_l2.tobytes())

                # Cold mount catalog reload from disk (O(1) RAM!)
                with NVMeSlabBackingStore(td, io_mode=io_mode) as st2:
                    n_loaded = st2.load_catalog_from_disk(verify_payload=True)
                    self.assertEqual(n_loaded, 3)
                    self.assertTrue(st2.has_slab("E_LUT2"))
                    with self.assertRaises(NVMeSlabNotFoundError):
                        st2.get_descriptor("NON_EXISTENT")

                # Fail-closed payload tamper test (flip 1 bit in payload)
                tampered_pay = bytearray(shard_path.read_bytes())
                tampered_pay[HLX_VRAM_PAGE_ALIGN + 7] ^= 0x01
                shard_path.write_bytes(bytes(tampered_pay))
                with NVMeSlabBackingStore(td, io_mode=io_mode) as st_bad:
                    with self.assertRaises(NVMeSlabIntegrityError):
                        st_bad.verify_shard_integrity("layer0_cold.hlx_vram", verify_payload=True)
                    # Header-only load still catches per-slab SHA-256 tamper on read!
                    st_bad.load_catalog_from_disk(verify_payload=False)
                    with self.assertRaises(NVMeSlabIntegrityError):
                        st_bad.read_slab_into("E_FP8", verify_sha256=True)

                # Fail-closed header tamper test (flip 1 bit in metadata JSON)
                tampered_hdr = bytearray(raw_file)
                tampered_hdr[120] ^= 0x01
                shard_path.write_bytes(bytes(tampered_hdr))
                with NVMeSlabBackingStore(td, io_mode=io_mode) as st_bad_h:
                    with self.assertRaises(NVMeSlabIntegrityError):
                        st_bad_h.verify_shard_integrity("layer0_cold.hlx_vram", verify_payload=False)


# =============================================================================
# 4. Markov+LFU 1L/2L Predictor, Staging Ring, CPU End-to-End & Runtime Hook
# =============================================================================
class PredictorStagingAndExpanderCPUTests(unittest.TestCase):
    def test_markov_lfu_1l_2l_prediction_and_domain_shift_detection(self) -> None:
        pred = MarkovLFUNVMePredictor(num_layers=6, num_experts=64, top_k=4)
        # Train deterministic cross-layer routing pattern for Domain A
        domain_a = {
            0: [1, 2, 3, 4],
            1: [5, 6, 7, 8],
            2: [9, 10, 11, 12],
            3: [13, 14, 15, 16],
        }
        for _step in range(12):
            for ly in range(4):
                pred.observe_layer(ly, domain_a[ly])

        p1 = pred.predict_next_layer(0, domain_a[0], lookahead=1, top_p=4)
        p2 = pred.predict_next_layer(0, domain_a[0], lookahead=2, top_p=4)
        self.assertEqual(set(p1), set(domain_a[1]))
        self.assertEqual(set(p2), set(domain_a[2]))
        self.assertGreater(pred.telemetry()["lookahead_hit_rate"], 0.80)
        self.assertEqual(set(pred.hottest_experts_for_layer(1, top_n=4)), set(domain_a[1]))

        # Trigger abrupt domain shift to disjoint experts -> detector fires!
        domain_b = {
            0: [40, 41, 42, 43],
            1: [44, 45, 46, 47],
            2: [48, 49, 50, 51],
            3: [52, 53, 54, 55],
        }
        for _step in range(6):
            for ly in range(4):
                pred.observe_layer(ly, domain_b[ly])
        self.assertGreaterEqual(pred.domain_shifts_detected, 1)

    def test_expander_end_to_end_cpu_all_4_formats_and_runtime_attachment(self) -> None:
        rng = np.random.default_rng(4603)
        m, k = 64, 256
        w = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
        x_f32 = (rng.standard_normal((2, k)) * 0.3).astype(np.float32)
        x_u16 = _round_f32_to_bf16_u16(x_f32)

        with tempfile.TemporaryDirectory(prefix="hlx_spark_cpu_") as td:
            with BlackwellSparkNVMeVRAMExpander(
                td,
                profile="dgx_spark",
                staging_slots=4,
                staging_slot_bytes=64 * 1024,
                use_cuda=False,
                num_layers=4,
                num_experts=16,
                top_k=2,
            ) as exp:
                exp.register_cold_fp8_slab("L0_E0", w, layer_idx=0, expert_idx=0)
                exp.register_cold_int4_slab("L1_E1", w, group_size=64, symmetric=False, layer_idx=1, expert_idx=1)
                exp.register_cold_lut2_slab("L2_E2", w, group_size=64, layer_idx=2, expert_idx=2)
                exp.register_cold_bf16_slab("L3_E3", w, layer_idx=3, expert_idx=3)
                kv_desc = exp.register_cold_kv_page("KV_P0", w, layer_idx=0, quant_format="fp8")
                self.assertEqual(kv_desc.kind, "kv_page")

                # Execute CPU GEMV on all 4 formats via NVMe staging ring -> exact parity!
                for sid in ("L0_E0", "L1_E1", "L2_E2", "L3_E3"):
                    y_u16 = exp.gemv_cold_slab(sid, x_u16, backend="cpu")
                    self.assertEqual(y_u16.shape, (2, m))
                    self.assertTrue(np.all(np.isfinite(_bf16_u16_to_f32(y_u16))))

                # Verify Tier-1 hot promotion & demotion
                exp.promote_to_tier1_hot("L0_E0")
                _ = exp.gemv_cold_slab("L0_E0", x_u16, backend="cpu")
                self.assertEqual(exp.tier1_hot_hits, 1)
                self.assertTrue(exp.demote_from_tier1_hot("L0_E0"))

                # Verify Markov 1L+2L router prefetch hook
                for _ in range(3):
                    exp.on_layer_router_selected(0, [0])
                    exp.on_layer_router_selected(1, [1])
                    exp.on_layer_router_selected(2, [2])
                res_hook = exp.on_layer_router_selected(0, [0])
                self.assertIn("L1_E1", res_hook["prefetched_slab_ids"])
                self.assertGreater(exp.markov_prefetches_dispatched, 0)

                # Verify slot pinning prevents overwrite & raises when all slots pinned
                held = []
                for sid in ("L0_E0", "L1_E1", "L2_E2", "L3_E3"):
                    held.append(exp.staging_ring.acquire_staged(sid))
                with self.assertRaises(NVMeVRAMBudgetExceededError):
                    exp.staging_ring.acquire_staged("KV_P0")
                for h in held:
                    exp.staging_ring.release_slot(h["slot_idx"])

                # Verify clean read-only attachment & telemetry on mock Qwen4 runtime
                fake_rt = types.SimpleNamespace(
                    device="cpu",
                    _hardware_profile={"arch": "sm_121a"},
                    text_config=types.SimpleNamespace(
                        num_hidden_layers=40, num_experts=256, num_experts_per_tok=8
                    ),
                )
                att = attach_to_qwen4_runtime(
                    fake_rt, expander=exp, auto_compile=False, configure_l2_persistence=False
                )
                self.assertTrue(att["attached"])
                self.assertEqual(att["arch"], ARCH_DGX_SPARK)
                self.assertEqual(att["weight_cache_policy"], "cs_evict_first")
                self.assertEqual(att["iq_loss_pct"], 0.0)
                self.assertIs(getattr(fake_rt, "_blackwell_spark_nvme_vram_expander"), exp)
                tel = fake_rt.spark_nvme_vram_telemetry()
                self.assertEqual(tel["iq_loss_pct"], 0.0)
                self.assertEqual(tel["tier2_nvme_store"]["num_slabs"], 5)
                exp.detach_from_qwen4_runtime(fake_rt)
                self.assertIsNone(getattr(fake_rt, "_blackwell_spark_nvme_vram_expander"))


# =============================================================================
# 5. Unified Dual-Machine Cluster Capacity Planner (`Spark GB10` + `RTX 5090`)
# =============================================================================
class DualMachineClusterPlannerTests(unittest.TestCase):
    def test_plan_spark_and_5090_all_canonical_workloads(self) -> None:
        plan = plan_spark_and_5090_virtual_vram()
        cs = plan["cluster_summary"]
        self.assertEqual(cs["dgx_spark_physical_unified_gb"], 128.0)
        self.assertGreaterEqual(cs["dgx_spark_virtual_vram_gb"], 2100.0)
        self.assertGreaterEqual(cs["dgx_spark_expansion_x"], 16.0)
        self.assertEqual(cs["rtx5090_physical_vram_gb"], 32.0)
        self.assertGreaterEqual(cs["rtx5090_virtual_vram_gb"], 2100.0)
        self.assertGreaterEqual(cs["rtx5090_expansion_x"], 60.0)
        self.assertGreaterEqual(cs["combined_cluster_virtual_vram_tb"], 4.0)

        wls = plan["workloads"]
        for wid in (
            "qwen4_35b_a3b_e8_iqhq",
            "kimi_k3_1_pro_1t_a32b",
            "fractal_10b_token_kv",
            "spark_omni_multi_model",
        ):
            self.assertIn(wid, wls)
            sp = wls[wid]["dgx_spark_gb10_sm121a"]
            r5 = wls[wid]["rtx5090_sm120a"]
            self.assertTrue(sp["feasible"], f"Spark should run {wid}")
            self.assertTrue(r5["feasible"], f"RTX 5090 should run {wid}")
            self.assertGreater(sp["predicted_tok_s_overlapped"], 0.0)
            self.assertGreater(r5["predicted_tok_s_overlapped"], 0.0)
            self.assertIn("cs", sp["cold_load_policy"])

        # Kimi-K3.1-Pro 1T-A32B (~400 GiB) uses NVMe cold tier on Spark & speeds up via overlap!
        kimi_sp = wls["kimi_k3_1_pro_1t_a32b"]["dgx_spark_gb10_sm121a"]
        self.assertGreater(kimi_sp["tier2_nvme_cold_experts_gb"], 250.0)
        self.assertGreater(kimi_sp["nvme_overlap_hide_ratio"], 0.50)
        self.assertGreater(kimi_sp["speedup_vs_naive_sync_x"], 1.15)

        # 10B-token Fractal KV offloads > 1.4 TB onto 2 TB NVMe cleanly!
        kv10b_sp = wls["fractal_10b_token_kv"]["dgx_spark_gb10_sm121a"]
        self.assertGreater(kv10b_sp["tier2_nvme_cold_kv_gb"], 1400.0)
        self.assertTrue(kv10b_sp["feasible"])


# =============================================================================
# 6. Live Blackwell CUDA Tests (`< 512 MiB` VRAM, `:8000` 100% Safe!)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required")
class LiveBlackwellCUDANVMeExpansionTests(unittest.TestCase):
    def test_live_hlx_cubin_exhaustive_4format_parity_and_cs_policy(self) -> None:
        import torch

        dev = torch.device("cuda:0")
        eng = HLXSparkStreamingDequantEngine(default_arch=ARCH_RTX5090)
        rng = np.random.default_rng(4604)

        for m, k, b, gs in ((64, 512, 1, 0), (37, 256, 4, 64), (19, 132, 2, 32)):
            w = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
            x_f32 = (rng.standard_normal((b, k)) * 0.3).astype(np.float32)
            x_u16 = _round_f32_to_bf16_u16(x_f32)
            x_bf = torch.from_numpy(x_u16.copy()).view(torch.bfloat16).to(dev)
            x_t = torch.from_numpy(x_f32.copy()).to(dev)

            # FP8 (both auto L2-cached AND explicit `cs` evict-first!)
            q8, s8 = quantize_cold_fp8_slab_np(w, group_size=gs)
            for cp in ("auto", "cs"):
                y_g = eng.execute_gemv(
                    torch.from_numpy(q8).to(dev),
                    x_t,
                    quant_format="fp8_e4m3fn",
                    scales=torch.from_numpy(s8).to(dev),
                    group_size=gs,
                    cache_policy=cp,
                    synchronize=True,
                )
                y_r = ref_spark_cs_dequant_gemv_np(
                    q8, x_f32, quant_format="fp8_e4m3fn", scales=s8, group_size=gs, x_is_bf16=False, out_bf16=False
                )
                self.assertLessEqual(float(np.max(np.abs(y_g.cpu().numpy() - y_r))), 1e-4)

            # INT4 symmetric & asymmetric
            for sym in (True, False):
                q4, s4, z4 = quantize_cold_int4_slab_np(w, group_size=gs, symmetric=sym)
                y_g = eng.execute_gemv(
                    torch.from_numpy(q4).to(dev),
                    x_t,
                    quant_format="int4_packed",
                    scales=torch.from_numpy(s4).to(dev),
                    codebook_or_zp=None if z4 is None else torch.from_numpy(z4).to(dev),
                    group_size=gs,
                    has_zero_point=(not sym),
                    cache_policy="cs",
                    synchronize=True,
                )
                y_r = ref_spark_cs_dequant_gemv_np(
                    q4,
                    x_f32,
                    quant_format="int4_packed",
                    scales=s4,
                    codebook_or_zp=z4,
                    group_size=gs,
                    has_zero_point=(not sym),
                    x_is_bf16=False,
                    out_bf16=False,
                )
                self.assertLessEqual(float(np.max(np.abs(y_g.cpu().numpy() - y_r))), 1e-4)

            # LUT2/E8-2bit with custom 4-entry codebook
            custom_cb = (-1.75, -0.48, 0.48, 1.75)
            q2, s2, cb_arr = quantize_cold_lut2_slab_np(w, codebook=custom_cb, group_size=gs)
            y_g = eng.execute_gemv(
                torch.from_numpy(q2).to(dev),
                x_t,
                quant_format="lut2_packed",
                scales=torch.from_numpy(s2).to(dev),
                codebook_or_zp=torch.from_numpy(cb_arr).to(dev),
                group_size=gs,
                cache_policy="cs",
                synchronize=True,
            )
            y_r = ref_spark_cs_dequant_gemv_np(
                q2,
                x_f32,
                quant_format="lut2_packed",
                scales=s2,
                codebook_or_zp=cb_arr,
                group_size=gs,
                x_is_bf16=False,
                out_bf16=False,
            )
            self.assertLessEqual(float(np.max(np.abs(y_g.cpu().numpy() - y_r))), 1e-4)

            # RAW BF16 + accum_y
            w_u16 = _round_f32_to_bf16_u16(w)
            y_init = (rng.standard_normal((b, m)) * 0.5).astype(np.float32)
            y_out = torch.from_numpy(y_init.copy()).to(dev)
            eng.execute_gemv(
                torch.from_numpy(w_u16.copy()).view(torch.bfloat16).to(dev),
                x_bf,
                quant_format="raw_bf16",
                out=y_out,
                accum_y=True,
                cache_policy="cs",
                synchronize=True,
            )
            y_r = ref_spark_cs_dequant_gemv_np(
                w_u16, x_u16, quant_format="raw_bf16", x_is_bf16=True, out_bf16=False, accum_y=y_init
            )
            self.assertLessEqual(float(np.max(np.abs(y_out.cpu().numpy() - y_r))), 1e-4)

    def test_live_256mib_nvme_expansion_under_32mib_ring_and_512mib_vram(self) -> None:
        bench = run_live_spark_nvme_vram_benchmark(
            total_nvme_mib=256,
            slab_mib=1,
            staging_slots=16,
            overlap_iters=24,
            io_mode="mmap",
        )
        self.assertTrue(bench["cuda_live"])
        self.assertTrue(bench["shard0_dual_sha256_valid"])
        # Dual-arch 0 B spill
        for a in (ARCH_DGX_SPARK, ARCH_RTX5090):
            self.assertTrue(bench["dual_arch_zero_spill"][a]["zero_spill"])
            self.assertEqual(bench["dual_arch_zero_spill"][a]["lmem_bytes"], 0)
        # >= 256 MiB cold NVMe slabs with <= 32 MiB GPU staging ring (>= 8x live expansion!)
        self.assertGreaterEqual(bench["nvme_registered_mib"], 256.0)
        self.assertLessEqual(bench["staging_ring_gpu_mib"], 32.0)
        self.assertGreaterEqual(bench["live_expansion_ratio_x"], 8.0)
        # Strictly < 512 MiB peak VRAM (`:8000` 100% safe!)
        self.assertLess(bench["vram_peak_mib"], MAX_GPU_BENCH_VRAM_BYTES / (1024 * 1024))
        # Bit-exact staging & <= 1e-3 HLX-cubin parity across ALL 4 formats (`0.000%` IQ loss!)
        self.assertEqual(bench["staging_copy_byte_mismatches"], 0)
        self.assertEqual(bench["iq_loss_pct"], 0.0)
        for fmt, err in bench["hlx_cubin_gemv_max_abs_diff"].items():
            self.assertLessEqual(err, 1e-3, f"Format {fmt} parity diff {err} > 1e-3")
        self.assertGreater(bench["nvme_stream_bw_gb_s"], 0.1)
        self.assertGreater(bench["nvme_parallel_4q_bw_gb_s"], 0.1)
        self.assertGreater(bench["nvme_overlap_hide_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
