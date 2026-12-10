"""Tests for Wave 43G: Online Fast-Learning Markov Expert-Transition Predictor & Blackwell L2 Persistence-Window Pinning Engine."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from qwen_learning import blackwell_fastlearn_expert_l2_pinning as mod
from qwen_learning.blackwell_fastlearn_expert_l2_pinning import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CU_ACCESS_PROPERTY_NORMAL,
    CU_ACCESS_PROPERTY_PERSISTING,
    CU_ACCESS_PROPERTY_STREAMING,
    DGX_SPARK_L2_CACHE_BYTES,
    DGX_SPARK_L2_PINNING_PROFILE,
    DGX_SPARK_MAX_PERSIST_BYTES,
    FLAG_PREFETCH_EVICT_LAST,
    FLAG_PREFETCH_PTR_TABLE,
    FLAG_PREFETCH_STRICT_128B,
    KERNEL_L2_PERSIST_PREFETCH,
    KERNEL_L2_SLAB_BW_PROBE,
    KERNEL_MARKOV_ZIPF_UPDATE_PREDICT,
    L2_CACHE_LINE_BYTES,
    PINNING_CUBIN_KERNELS,
    RTX5090_L2_CACHE_BYTES,
    RTX5090_L2_PINNING_PROFILE,
    RTX5090_MAX_PERSIST_BYTES,
    BlackwellFastLearnExpertL2PinningEngine,
    BlackwellL2PersistenceManager,
    CUaccessPolicyWindow,
    CUstreamAttrValue,
    FastLearnMarkovZipfPredictor,
    MarkovZipfConfig,
    benchmark_blackwell_fastlearn_l2_pinning,
    emit_l2_persist_expert_prefetch_ptx,
    emit_l2_slab_bw_read_ptx,
    emit_markov_zipf_update_predict_ptx,
    evaluate_markov_predictor_benchmark,
    generate_realistic_moe_routing_stream,
    ref_l2_persist_expert_prefetch_u8,
    ref_markov_zipf_update_predict_f32,
    select_l2_pinning_profile,
    validate_l2_pinning_ptx,
)
from qwen_learning.hlx_blackwell_cubin_engine import (
    EM_CUDA,
    discover_ptxas,
    is_cuda_visible_env_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fastlearn_expert_l2_pinning.py"
TEST_PATH = Path(__file__).resolve()


def _cuda_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class HygieneAndPackagingTests(unittest.TestCase):
    """Strict lazy imports, LF line endings (CR=0), trailing LF, and zero unregistered HELIX_ tokens."""

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        import ast

        code = (
            "import sys; "
            "import qwen_learning.blackwell_fastlearn_expert_l2_pinning; "
            "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
            "assert not bad, f'Heavy modules loaded eagerly at import time: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        # Also prove our module itself has zero eager top-level imports of torch/numpy/triton/transformers
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        eager_top: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in ("torch", "numpy", "triton", "transformers"):
                        eager_top.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                if root in ("torch", "numpy", "triton", "transformers"):
                    eager_top.append(node.module)
        self.assertEqual(eager_top, [], f"Eager top-level heavy imports in module: {eager_top}")

    def test_strict_lf_trailing_newline_and_no_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{path.name} must use strict LF (CR=0)")
            self.assertTrue(raw.endswith(b"\n"), f"{path.name} must end with trailing LF newline")
        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        found_tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(found_tokens, [], f"Found unregistered HELIX_ tokens in module: {found_tokens}")


class SiliconProfileTests(unittest.TestCase):
    """Separate RTX 5090 (`sm_120a`) vs DGX Spark (`sm_121a`) profiles, caps, and thermal guardrails."""

    def test_distinct_rtx5090_and_dgx_spark_profiles_and_strict_caps(self) -> None:
        p5090 = RTX5090_L2_PINNING_PROFILE
        pspark = DGX_SPARK_L2_PINNING_PROFILE

        self.assertEqual(p5090.name, "rtx5090_sm120a")
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.l2_cache_bytes, RTX5090_L2_CACHE_BYTES)
        self.assertLessEqual(p5090.max_persist_window_bytes, 48 * 1024 * 1024)
        self.assertEqual(p5090.max_persist_window_bytes, RTX5090_MAX_PERSIST_BYTES)
        self.assertEqual(p5090.thermal_cap_c, 82.0)
        self.assertFalse(p5090.unified_memory)

        self.assertEqual(pspark.name, "dgx_spark_sm121a")
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.l2_cache_bytes, DGX_SPARK_L2_CACHE_BYTES)
        self.assertLessEqual(pspark.max_persist_window_bytes, 12 * 1024 * 1024)
        self.assertEqual(pspark.max_persist_window_bytes, DGX_SPARK_MAX_PERSIST_BYTES)
        self.assertEqual(pspark.thermal_cap_c, 75.0)
        self.assertTrue(pspark.unified_memory)
        self.assertGreaterEqual(pspark.l2_vs_dram_bandwidth_ratio, 7.0)

    def test_profile_selection_aliases_and_compute_capability(self) -> None:
        self.assertEqual(select_l2_pinning_profile("rtx5090_sm120a"), RTX5090_L2_PINNING_PROFILE)
        self.assertEqual(select_l2_pinning_profile("sm_120a"), RTX5090_L2_PINNING_PROFILE)
        self.assertEqual(select_l2_pinning_profile("dgx_spark_sm121a"), DGX_SPARK_L2_PINNING_PROFILE)
        self.assertEqual(select_l2_pinning_profile("spark"), DGX_SPARK_L2_PINNING_PROFILE)
        self.assertEqual(select_l2_pinning_profile("gb10"), DGX_SPARK_L2_PINNING_PROFILE)
        self.assertEqual(
            select_l2_pinning_profile("auto", compute_capability=(12, 1)),
            DGX_SPARK_L2_PINNING_PROFILE,
        )
        self.assertEqual(
            select_l2_pinning_profile("auto", compute_capability=(12, 0)),
            RTX5090_L2_PINNING_PROFILE,
        )
        with self.assertRaises(ValueError):
            select_l2_pinning_profile("unknown_gpu_profile")

    def test_auto_detect_sm121a_and_sm120a_from_device_capability(self) -> None:
        fake_torch_121 = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda idx=0: (12, 1),
                get_device_name=lambda idx=0: "NVIDIA GB10",
            )
        )
        fake_torch_120 = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda idx=0: (12, 0),
                get_device_name=lambda idx=0: "NVIDIA GeForce RTX 5090",
            )
        )
        with (
            mock.patch.object(mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(mod, "_get_torch", return_value=fake_torch_121),
        ):
            self.assertEqual(mod.detect_cuda_arch("cuda"), ARCH_DGX_SPARK)
            self.assertEqual(mod.detect_cuda_arch(None), ARCH_DGX_SPARK)
            self.assertIsNone(mod.detect_cuda_arch("cpu"))
            self.assertEqual(select_l2_pinning_profile("auto", device="cuda"), DGX_SPARK_L2_PINNING_PROFILE)
            with BlackwellFastLearnExpertL2PinningEngine(arch="auto", device="cuda") as eng_gb10:
                self.assertEqual(eng_gb10.arch, ARCH_DGX_SPARK)
                self.assertEqual(eng_gb10.profile, DGX_SPARK_L2_PINNING_PROFILE)

        with (
            mock.patch.object(mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(mod, "_get_torch", return_value=fake_torch_120),
        ):
            self.assertEqual(mod.detect_cuda_arch("cuda"), ARCH_RTX5090)
            self.assertEqual(select_l2_pinning_profile("auto", device="cuda"), RTX5090_L2_PINNING_PROFILE)
            with BlackwellFastLearnExpertL2PinningEngine(arch=None, device="cuda") as eng_5090:
                self.assertEqual(eng_5090.arch, ARCH_RTX5090)
                self.assertEqual(eng_5090.profile, RTX5090_L2_PINNING_PROFILE)

    def test_thermal_guardrails_throttle_and_cutoff(self) -> None:
        # RTX 5090: <= 82 C hard cap, 78 C throttle
        self.assertEqual(
            RTX5090_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=70.0),
            48 * 1024 * 1024,
        )
        self.assertEqual(
            RTX5090_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=79.0),
            24 * 1024 * 1024,
        )
        self.assertEqual(
            RTX5090_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=83.0),
            0,
        )
        self.assertEqual(RTX5090_L2_PINNING_PROFILE.effective_prefetch_depth(12, temp_c=83.0), 0)

        # DGX Spark: <= 75 C hard cap, 72 C throttle
        self.assertEqual(
            DGX_SPARK_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=65.0),
            12 * 1024 * 1024,
        )
        self.assertEqual(
            DGX_SPARK_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=73.0),
            6 * 1024 * 1024,
        )
        self.assertEqual(
            DGX_SPARK_L2_PINNING_PROFILE.effective_persist_window_bytes(temp_c=76.0),
            0,
        )
        self.assertEqual(DGX_SPARK_L2_PINNING_PROFILE.effective_prefetch_depth(8, temp_c=76.0), 0)


class MarkovZipfPredictorTests(unittest.TestCase):
    """Online Markov transition + Zipf sketch accuracy, domain-shift recovery, batch support, and memory."""

    def test_high_hit_rate_and_fast_domain_shift_recovery(self) -> None:
        report = evaluate_markov_predictor_benchmark(
            num_layers=40,
            num_experts=256,
            top_k=8,
            domain_schedule=(("coding", 60), ("math", 60), ("prose", 60)),
            recovery_threshold=0.75,
            seed=43,
        )
        by_p = report["by_top_p"]

        # Top-8, Top-12, Top-16 steady-state cross-layer hit rate >= 75% (typically 88%-95%!)
        for top_p, min_expected in ((8, 0.78), (12, 0.85), (16, 0.88)):
            st = by_p[top_p]
            self.assertGreaterEqual(
                st["steady_state_hit_rate"],
                min_expected,
                msg=f"Top-{top_p} steady-state hit rate too low: {st}",
            )
            self.assertGreater(st["domain_shifts_detected"], 0)
            self.assertGreater(st["max_recovery_steps"], 0)
            self.assertLess(
                st["max_recovery_steps"],
                15,
                msg=f"Top-{top_p} took >= 15 steps to recover from abrupt domain shift: {st}",
            )
            # Compact memory strictly < 1.2 MiB for all 40 layers
            self.assertLess(st["compact_memory_kib"], 1200.0)

    def test_abrupt_domain_shift_triggers_gamma_085_boost(self) -> None:
        pred = FastLearnMarkovZipfPredictor(
            MarkovZipfConfig(num_layers=4, num_experts=64, top_k=8, default_top_p=8)
        )
        dom_a_l0 = (0, 1, 2, 3, 4, 5, 6, 7)
        dom_a_l1 = (8, 9, 10, 11, 12, 13, 14, 15)
        dom_b_l0 = (32, 33, 34, 35, 36, 37, 38, 39)
        dom_b_l1 = (40, 41, 42, 43, 44, 45, 46, 47)

        # Steady-state Domain A
        for _ in range(30):
            pred.predict_next_layer(0, dom_a_l0, top_p=8)
            pred.observe_transition(0, dom_a_l0, dom_a_l1)

        p_a = pred.predict_next_layer(0, dom_a_l0, top_p=8)
        self.assertEqual(set(p_a.expert_ids), set(dom_a_l1))
        self.assertAlmostEqual(p_a.active_gamma, 0.985, places=4)
        self.assertEqual(len(pred.shift_events()), 0)

        # Abrupt shift to disjoint Domain B
        shift_seen = False
        gamma_boost_seen = False
        recovered_step = -1
        for step in range(1, 15):
            p_b = pred.predict_next_layer(0, dom_b_l0, top_p=8)
            hit_rate = len(set(p_b.expert_ids) & set(dom_b_l1)) / 8.0
            if hit_rate >= 0.875 and recovered_step < 0:
                recovered_step = step
            upd = pred.observe_transition(0, dom_b_l0, dom_b_l1)
            if upd.shift_triggered:
                shift_seen = True
            if abs(upd.gamma_used - 0.85) < 1e-6:
                gamma_boost_seen = True

        self.assertTrue(shift_seen, "Domain shift detector must fire on disjoint domain switch")
        self.assertTrue(gamma_boost_seen, "Forgetting boost gamma -> 0.85 must activate on shift")
        self.assertGreater(recovered_step, 0)
        self.assertLessEqual(recovered_step, 10, f"Must lock onto new topic in < 10 tokens, got {recovered_step}")

    def test_lazy_decay_renormalization_stability_over_3000_steps(self) -> None:
        pred = FastLearnMarkovZipfPredictor(
            MarkovZipfConfig(num_layers=2, num_experts=32, top_k=4, default_top_p=4)
        )
        src = (1, 2, 3, 4)
        dst = (10, 11, 12, 13)
        for _ in range(3000):
            pred.update_transition_fast(0, src, dst)
        dist = pred.get_zipf_distribution(1)
        self.assertTrue(all(np.isfinite(dist)))
        self.assertAlmostEqual(sum(dist), 1.0, places=3)
        p_res = pred.predict_next_layer(0, src, top_p=4)
        self.assertEqual(set(p_res.expert_ids), set(dst))

    def test_batched_2d_top_idx_and_low_rank_export(self) -> None:
        pred = FastLearnMarkovZipfPredictor(
            MarkovZipfConfig(num_layers=3, num_experts=32, top_k=8, default_top_p=8)
        )
        batch_l0 = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 8, 9, 10, 11]], dtype=np.int32)
        batch_l1 = np.array([[16, 17, 18, 19, 20, 21, 22, 23], [16, 17, 18, 19, 24, 25, 26, 27]], dtype=np.int32)
        for _ in range(12):
            pred.predict_next_layer(0, batch_l0, top_p=8)
            pred.observe_transition(0, batch_l0, batch_l1)

        out = pred.predict_next_layer(0, batch_l0, top_p=8)
        self.assertEqual(len(out.expert_ids), 8)
        self.assertGreaterEqual(len(set(out.expert_ids) & {16, 17, 18, 19}), 4)

        mat = pred.export_layer_transition_matrix(0)
        self.assertEqual(mat.shape, (32, 32))
        u, s, vt = pred.export_low_rank_sketch(0, rank=4)
        self.assertEqual(u.shape, (32, 4))
        self.assertEqual(s.shape, (4,))
        self.assertEqual(vt.shape, (4, 32))


class L2PersistenceManagerTests(unittest.TestCase):
    """CUDA Driver ABI structs, strict silicon budget caps, and graceful no-op fallback."""

    def test_abi_struct_sizes(self) -> None:
        self.assertEqual(ctypes.sizeof(CUaccessPolicyWindow), 32)
        self.assertEqual(ctypes.sizeof(CUstreamAttrValue), 64)

    def test_strict_budget_clamping_and_cpu_graceful_noop(self) -> None:
        with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}):
            mgr_5090 = BlackwellL2PersistenceManager(profile=RTX5090_L2_PINNING_PROFILE)
            caps = mgr_5090.probe_capabilities(force_refresh=True)
            self.assertFalse(caps.persistence_supported)
            self.assertEqual(caps.fallback_reason, "cuda_disabled_by_env")

            # Requesting 80 MiB on RTX 5090 MUST clamp strictly <= 48 MiB!
            res = mgr_5090.configure_persisting_l2_size(80 * 1024 * 1024)
            self.assertEqual(res["clamped_bytes"], 48 * 1024 * 1024)
            self.assertFalse(res["applied_on_driver"])

            # Requesting 20 MiB on DGX Spark MUST clamp strictly <= 12 MiB!
            mgr_spark = BlackwellL2PersistenceManager(profile=DGX_SPARK_L2_PINNING_PROFILE)
            res_s = mgr_spark.configure_persisting_l2_size(20 * 1024 * 1024)
            self.assertEqual(res_s["clamped_bytes"], 12 * 1024 * 1024)
            self.assertFalse(res_s["applied_on_driver"])

            # Window setting degrades gracefully to tracked no-op
            wst = mgr_5090.set_stream_access_policy_window(
                0x1234,
                0x80000000,
                16 * 1024 * 1024,
                hit_prop=CU_ACCESS_PROPERTY_PERSISTING,
                miss_prop=CU_ACCESS_PROPERTY_NORMAL,
            )
            self.assertFalse(wst.applied_on_driver)
            self.assertEqual(wst.applied_bytes, 16 * 1024 * 1024)
            self.assertAlmostEqual(wst.hit_ratio, 1.0, places=4)

            # PERSISTING as miss_prop is rejected fail-closed
            with self.assertRaises(ValueError):
                mgr_5090.set_stream_access_policy_window(
                    0x1234,
                    0x80000000,
                    4096,
                    hit_prop=CU_ACCESS_PROPERTY_PERSISTING,
                    miss_prop=CU_ACCESS_PROPERTY_PERSISTING,
                )

    def test_wddm_driver_rejection_graceful_fallback(self) -> None:
        mgr = BlackwellL2PersistenceManager(profile=RTX5090_L2_PINNING_PROFILE)
        fake_lib = SimpleNamespace(
            cuCtxSetLimit=lambda lim, sz: 801,  # CUDA_ERROR_NOT_SUPPORTED
            cuStreamSetAttribute=lambda sp, attr, pval: 801,
        )
        fake_caps = mod.L2HardwareCapabilities(
            driver_available=True,
            cuda_allowed=True,
            device_name="Mock-WDDM-Capped",
            l2_cache_bytes=96 * 1024 * 1024,
            max_persisting_l2_bytes=48 * 1024 * 1024,
            max_access_policy_window_bytes=96 * 1024 * 1024,
            current_persisting_l2_bytes=0,
            persistence_supported=True,
        )
        with (
            mock.patch.object(mgr, "probe_capabilities", return_value=fake_caps),
            mock.patch.object(mgr, "_get_driver_lib_if_active", return_value=fake_lib),
        ):
            r_lim = mgr.configure_persisting_l2_size(32 * 1024 * 1024)
            self.assertFalse(r_lim["applied_on_driver"])
            self.assertEqual(r_lim["fallback_reason"], "cuCtxSetLimit_rc_801")

            r_win = mgr.set_stream_access_policy_window(
                0xABCD, 0x10000, 4 * 1024 * 1024, hit_prop=CU_ACCESS_PROPERTY_PERSISTING
            )
            self.assertFalse(r_win.applied_on_driver)
            self.assertEqual(r_win.fallback_reason, "cuStreamSetAttribute_rc_801")


class PTXEmissionAndZeroSpillTests(unittest.TestCase):
    """PTX 8.7/8.8 safety validation, CPU references, and real `ptxas -v` zero-spill checks."""

    def test_ptx_emission_and_static_readonly_safety(self) -> None:
        for arch, expected_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            ptx_pf = emit_l2_persist_expert_prefetch_ptx(arch=arch)
            info_pf = validate_l2_pinning_ptx(ptx_pf, kernel_name=KERNEL_L2_PERSIST_PREFETCH)
            self.assertEqual(info_pf["ptx_version"], expected_ver)
            self.assertEqual(info_pf["target"], arch)
            self.assertTrue(info_pf["read_only_verified"])
            self.assertTrue(info_pf["has_evict_last_hint"])
            self.assertTrue(info_pf["has_standard_l2_prefetch"])

            ptx_mk = emit_markov_zipf_update_predict_ptx(arch=arch)
            info_mk = validate_l2_pinning_ptx(ptx_mk, kernel_name=KERNEL_MARKOV_ZIPF_UPDATE_PREDICT)
            self.assertEqual(info_mk["ptx_version"], expected_ver)
            self.assertEqual(info_mk["target"], arch)

            ptx_bw = emit_l2_slab_bw_read_ptx(arch=arch)
            info_bw = validate_l2_pinning_ptx(ptx_bw, kernel_name=KERNEL_L2_SLAB_BW_PROBE)
            self.assertEqual(info_bw["ptx_version"], expected_ver)
            self.assertEqual(info_bw["target"], arch)

    def test_ref_prefetch_bounds_null_oob_and_budget_cap(self) -> None:
        # Contiguous mode with OOB negative & >= num_experts skipped cleanly
        r_contig = ref_l2_persist_expert_prefetch_u8(
            slab_base_u8=0x100000,
            ids_or_ptrs=[0, 5, -1, 256, 12],
            num_experts=256,
            slab_stride_bytes=4096,
            max_bytes_per_slab=2048,
            flags=FLAG_PREFETCH_EVICT_LAST,
        )
        self.assertEqual(r_contig["slabs_prefetched"], 3)
        self.assertEqual(r_contig["slabs_skipped"], 2)
        self.assertEqual(r_contig["total_bytes"], 3 * 2048)
        self.assertEqual(r_contig["cache_lines_128b"], 3 * (2048 // L2_CACHE_LINE_BYTES))
        self.assertTrue(r_contig["evict_last"])

        # Pointer-table mode with NULL entry + strict 128B line truncation
        r_ptr = ref_l2_persist_expert_prefetch_u8(
            slab_base_u8=0,
            ids_or_ptrs=[0x200000, 0, 0x300000],
            slab_bytes_arr=[300, 4096, 600],
            max_bytes_per_slab=4096,
            flags=FLAG_PREFETCH_EVICT_LAST | FLAG_PREFETCH_PTR_TABLE | FLAG_PREFETCH_STRICT_128B,
        )
        self.assertEqual(r_ptr["slabs_prefetched"], 2)
        self.assertEqual(r_ptr["slabs_skipped"], 1)
        # 300 & ~0x7F = 256, 600 & ~0x7F = 512
        self.assertEqual(r_ptr["total_bytes"], 256 + 512)
        self.assertEqual(r_ptr["cache_lines_128b"], 2 + 4)

    def test_ref_markov_deterministic_tie_break(self) -> None:
        t_prev = np.zeros((16, 16), dtype=np.float32)
        t_next = np.zeros((16, 16), dtype=np.float32)
        z_curr = np.zeros((16,), dtype=np.float32)
        z_next = np.zeros((16,), dtype=np.float32)
        # Equal scores on experts 7 and 3 -> lowest ID (3) must win first!
        z_next[7] = 0.5
        z_next[3] = 0.5
        out = ref_markov_zipf_update_predict_f32(
            t_prev,
            t_next,
            z_curr,
            z_next,
            prev_ids=[1, 2],
            curr_ids=[4, 5],
            num_experts=16,
            anchor_a=2,
            top_p=4,
            gamma=0.9,
            zipf_blend=0.5,
            do_update=True,
        )
        self.assertEqual(int(out[0]), 3)
        self.assertEqual(int(out[1]), 7)
        self.assertGreater(float(z_curr[4]), 0.0)
        self.assertGreater(float(t_prev[1, 4]), 0.0)

    def test_real_ptxas_zero_spill_on_sm120a_and_sm121a(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas binary not available on this host")
        with BlackwellFastLearnExpertL2PinningEngine(arch=ARCH_RTX5090) as eng:
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                if discover_ptxas(arch=arch) is None:
                    continue
                arts = eng.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
                self.assertEqual(set(arts.keys()), set(PINNING_CUBIN_KERNELS))
                for kname, art in arts.items():
                    with self.subTest(kernel=kname, arch=arch):
                        self.assertEqual(art.elf_machine, EM_CUDA)
                        self.assertTrue(art.stats.zero_spill)
                        self.assertEqual(art.stats.lmem_bytes, 0)
                        self.assertEqual(art.stats.stack_frame_bytes, 0)
                        self.assertEqual(art.stats.spill_store_bytes, 0)
                        self.assertEqual(art.stats.spill_load_bytes, 0)
                        if kname == KERNEL_L2_PERSIST_PREFETCH:
                            self.assertEqual(art.stats.smem_bytes, 0)
                            self.assertEqual(art.stats.barriers, 0)


class EngineOrchestrationAndRuntimeAttachTests(unittest.TestCase):
    """End-to-end CPU orchestration, `attach_to_qwen4_runtime`, and `/health` telemetry."""

    def test_end_to_end_cpu_orchestration_and_thermal_bypass(self) -> None:
        with BlackwellFastLearnExpertL2PinningEngine(
            profile="rtx5090_sm120a",
            num_layers=4,
            num_experts=32,
            top_k=8,
        ) as eng:
            eng.register_layer_expert_pool(1, 0x1000000, num_experts=32, slab_stride_bytes=65536)
            eng.register_layer_expert_slabs(
                2,
                {e: 0x2000000 + e * 32768 for e in range(32)},
                {e: 32768 for e in range(32)},
            )

            act0 = eng.on_layer_routing(0, [0, 1, 2, 3, 4, 5, 6, 7], temp_c=65.0, backend="cpu")
            self.assertFalse(act0.bypassed)
            self.assertEqual(act0.dst_layer, 1)
            self.assertEqual(act0.prefetch_depth, 12)
            self.assertGreater(act0.bytes_prefetched, 0)
            self.assertLessEqual(act0.persist_window_bytes, RTX5090_MAX_PERSIST_BYTES)

            act1 = eng.on_layer_routing(1, [8, 9, 10, 11, 12, 13, 14, 15], temp_c=65.0, backend="cpu")
            self.assertFalse(act1.bypassed)
            self.assertEqual(act1.dst_layer, 2)
            self.assertGreater(act1.bytes_prefetched, 0)

            # Thermal cutoff (> 82 C on RTX 5090) cleanly bypasses prefetch
            act_hot = eng.on_layer_routing(0, [0, 1, 2, 3, 4, 5, 6, 7], temp_c=85.0, backend="cpu")
            self.assertTrue(act_hot.bypassed)
            self.assertEqual(act_hot.bypass_reason, "thermal_cap_exceeded")

            # Final layer cleanly reports no next layer
            act_last = eng.on_layer_routing(3, [0, 1, 2, 3, 4, 5, 6, 7], backend="cpu")
            self.assertTrue(act_last.bypassed)
            self.assertEqual(act_last.bypass_reason, "final_layer_no_next")

            tel = eng.telemetry()
            self.assertEqual(tel["iq_loss_pct"], 0.0)
            self.assertEqual(tel["profile"]["name"], "rtx5090_sm120a")
            self.assertEqual(tel["registered_layers"], 2)
            self.assertGreaterEqual(tel["prefetch_launches"], 2)

    def test_attach_and_detach_qwen4_runtime_discovers_expert_pools(self) -> None:
        import torch

        em0 = SimpleNamespace(_unified_fp8=SimpleNamespace(gate_up_weight=torch.zeros((16, 64), dtype=torch.uint8)))
        em1 = SimpleNamespace(
            _cold_lut2_layer=SimpleNamespace(
                stage1_pool=SimpleNamespace(codes_u32=torch.zeros((16, 32), dtype=torch.int32))
            )
        )
        em2 = SimpleNamespace(gate_up_proj=torch.zeros((16, 16, 8), dtype=torch.float32))
        mock_rt = SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": "sm_121a"},
            text_config=SimpleNamespace(num_hidden_layers=3, num_experts=16, num_experts_per_tok=4),
            expert_modules=[em0, em1, em2],
        )

        with BlackwellFastLearnExpertL2PinningEngine() as eng:
            info = eng.attach_to_qwen4_runtime(
                mock_rt,
                auto_compile=False,
                configure_l2=True,
                bind_telemetry_method=True,
            )
            self.assertTrue(info["attached"])
            self.assertEqual(info["arch"], "sm_121a")
            self.assertEqual(info["profile"], "dgx_spark_sm121a")
            self.assertEqual(info["discovered_expert_pools"], 3)
            self.assertEqual(info["iq_loss_pct"], 0.0)
            self.assertIs(getattr(mock_rt, "_fastlearn_expert_l2_pinning_engine"), eng)
            self.assertTrue(callable(getattr(mock_rt, "fastlearn_expert_l2_pinning_telemetry")))
            tel = mock_rt.fastlearn_expert_l2_pinning_telemetry()
            self.assertEqual(tel["profile"]["name"], "dgx_spark_sm121a")
            self.assertEqual(tel["registered_layers"], 3)

            eng.detach_from_qwen4_runtime(mock_rt)
            self.assertIsNone(getattr(mock_rt, "_fastlearn_expert_l2_pinning_engine"))


@unittest.skipUnless(_cuda_available(), "Live CUDA GPU required")
class LiveBlackwellCUDATests(unittest.TestCase):
    """Live Blackwell (`sm_120a` RTX 5090 / `sm_121a` DGX Spark GB10) CUDA persistence, `.cubin`, and benchmark tests."""

    def test_live_driver_l2_persistence_window_and_readback(self) -> None:
        import torch

        cc = tuple(int(v) for v in torch.cuda.get_device_capability(0))
        expected_arch = ARCH_DGX_SPARK if cc == (12, 1) else ARCH_RTX5090
        with BlackwellFastLearnExpertL2PinningEngine(profile="auto", device="cuda") as eng:
            self.assertEqual(eng.arch, expected_arch)
            caps = eng.l2_manager.probe_capabilities(force_refresh=True)
            self.assertTrue(caps.driver_available)
            self.assertTrue(caps.cuda_allowed)
            self.assertGreater(caps.l2_cache_bytes, 0)

            req_persist = min(24 * 1024 * 1024, eng.profile.max_persist_window_bytes)
            res = eng.l2_manager.configure_persisting_l2_size(req_persist)
            self.assertLessEqual(res["clamped_bytes"], eng.profile.max_persist_window_bytes)
            if caps.persistence_supported:
                self.assertTrue(res["applied_on_driver"])
                self.assertLessEqual(res["driver_actual_bytes"], eng.profile.max_persist_window_bytes)

                buf = torch.zeros((4 * 1024 * 1024,), dtype=torch.uint8, device="cuda")
                s = torch.cuda.Stream()
                sp = int(s.cuda_stream)
                wst = eng.l2_manager.set_stream_access_policy_window(
                    sp,
                    int(buf.data_ptr()),
                    buf.nbytes,
                    hit_ratio=1.0,
                    hit_prop=CU_ACCESS_PROPERTY_PERSISTING,
                    miss_prop=CU_ACCESS_PROPERTY_NORMAL,
                )
                self.assertTrue(wst.applied_on_driver)
                rb = eng.l2_manager.read_stream_access_policy_window(sp)
                self.assertTrue(rb["from_driver"])
                self.assertEqual(rb["base_ptr"], int(buf.data_ptr()))
                self.assertEqual(rb["num_bytes"], buf.nbytes)
                self.assertEqual(rb["hit_prop"], CU_ACCESS_PROPERTY_PERSISTING)
                eng.l2_manager.clear_stream_access_policy_window(sp)
                del buf

    def test_live_gpu_markov_kernel_parity_e256_and_e384(self) -> None:
        import torch

        cc = tuple(int(v) for v in torch.cuda.get_device_capability(0))
        expected_arch = ARCH_DGX_SPARK if cc == (12, 1) else ARCH_RTX5090
        with BlackwellFastLearnExpertL2PinningEngine(arch="auto", device="cuda") as eng:
            self.assertEqual(eng.arch, expected_arch)
            for e_dim in (256, 384):
                with self.subTest(num_experts=e_dim):
                    k_dim, p_dim = 8, 12
                    gen = torch.Generator(device="cpu").manual_seed(1000 + e_dim)
                    t_prev_g = (torch.rand((e_dim, e_dim), generator=gen, dtype=torch.float32) * 0.05).cuda()
                    t_next_g = (torch.rand((e_dim, e_dim), generator=gen, dtype=torch.float32) * 0.05).cuda()
                    z_curr_g = (torch.rand((e_dim,), generator=gen, dtype=torch.float32) * 0.05).cuda()
                    z_next_g = (torch.rand((e_dim,), generator=gen, dtype=torch.float32) * 0.05).cuda()
                    prev_ids_g = torch.tensor([1, 5, 9, 17, 33, 65, 129, 200], dtype=torch.int32, device="cuda")
                    curr_ids_g = torch.tensor([2, 6, 10, 18, 34, 66, 130, 201], dtype=torch.int32, device="cuda")
                    pred_out_g = torch.empty((p_dim,), dtype=torch.int32, device="cuda")

                    t_prev_ref = t_prev_g.cpu().numpy().copy()
                    t_next_ref = t_next_g.cpu().numpy().copy()
                    z_curr_ref = z_curr_g.cpu().numpy().copy()
                    z_next_ref = z_next_g.cpu().numpy().copy()
                    ref_out = ref_markov_zipf_update_predict_f32(
                        t_prev_ref,
                        t_next_ref,
                        z_curr_ref,
                        z_next_ref,
                        prev_ids_g.cpu().tolist(),
                        curr_ids_g.cpu().tolist(),
                        num_experts=e_dim,
                        anchor_a=2,
                        top_p=p_dim,
                        gamma=0.985,
                        zipf_blend=0.25,
                        do_update=True,
                    )
                    eng.gpu_markov_zipf_update_predict(
                        t_prev_g,
                        t_next_g,
                        z_curr_g,
                        z_next_g,
                        prev_ids_g,
                        curr_ids_g,
                        pred_out_g,
                        num_experts=e_dim,
                        top_k=k_dim,
                        anchor_a=2,
                        top_p=p_dim,
                        gamma=0.985,
                        zipf_blend=0.25,
                        do_update=True,
                    )
                    torch.cuda.synchronize()
                    np.testing.assert_array_equal(pred_out_g.cpu().numpy(), ref_out)
                    self.assertLessEqual(float(np.abs(t_prev_g.cpu().numpy() - t_prev_ref).max()), 1e-6)
                    self.assertLessEqual(float(np.abs(z_curr_g.cpu().numpy() - z_curr_ref).max()), 1e-6)

    def test_live_full_rtx5090_benchmark_and_lossless_parity(self) -> None:
        import torch

        cc = tuple(int(v) for v in torch.cuda.get_device_capability(0))
        expected_arch = ARCH_DGX_SPARK if cc == (12, 1) else ARCH_RTX5090
        report = benchmark_blackwell_fastlearn_l2_pinning()
        self.assertEqual(report["arch"], expected_arch)
        self.assertTrue(report["all_zero_spill"])
        self.assertTrue(report["within_512mib_vram_budget"])
        self.assertTrue(report["moe_lossless_verified"])
        self.assertEqual(report["moe_lossless_max_abs_diff"], 0.0)
        self.assertTrue(report["gpu_markov_exact_match"])
        max_launch_us = 2.5 if expected_arch == ARCH_DGX_SPARK else 1.5
        self.assertLess(report["prefetch_launch_overhead_us"], max_launch_us)
        self.assertGreater(report["l2_hot_vs_cold_speedup"], 1.5)
        if report["hardware_l2_capabilities"]["persistence_supported"]:
            self.assertGreater(report["l2_persistence_survival_speedup"], 1.2)
        by_p = report["markov_benchmark"]["by_top_p"]
        self.assertGreaterEqual(by_p[8]["steady_state_hit_rate"], 0.75)
        self.assertGreaterEqual(by_p[16]["steady_state_hit_rate"], 0.85)
        self.assertLess(by_p[8]["max_recovery_steps"], 15)
        self.assertLess(by_p[16]["max_recovery_steps"], 15)


if __name__ == "__main__":
    unittest.main()
