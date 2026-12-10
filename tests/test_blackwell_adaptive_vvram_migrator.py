"""Wave 47B Tests: Zero-Stall Adaptive Virtual-VRAM Live Promotion/Demotion Engine.

Covers BOTH strictly CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live Blackwell
RTX 5090 CUDA (`sm_120a`, peak VRAM strictly `< 512 MiB` so live `:8000` stays untouched):
  1. Hygiene: strict LF (`CR=0`), trailing newline, zero unregistered env tokens, strictly lazy
     `torch` / `numpy` / `triton` / `transformers` imports in a fresh subprocess.
  2. Dual-arch auto-detect (`sm_120a` RTX 5090 vs `sm_121a` DGX Spark GB10) & silicon profiles.
  3. Real `ptxas -v` dual-arch `0 B` spill proof on BOTH `sm_120a` & `sm_121a` for BOTH
     `hlx_vvram_atomic_slot_table_update_i32` and `hlx_vvram_indirect_tier_gemv_f32`.
  4. Domain-shift & hysteresis controller: KL/JSD math, `EMA_fast` vs `EMA_slow`, 1st/2nd-order
     Markov learning, shift detection vs steady-state stability, anti-thrash hysteresis & cooldown.
  5. `ZeroStallTierSwapper`: shadow-slot atomic swap, mid-step race prevention, strict VRAM ceiling
     enforcement, pre-commit checksum/shape fail-closed gate, Tier-0 L2 pin caps, and Tier-3
     `.hlx_vram` dual-SHA-256 NVMe vault roundtrip + tamper rejection.
  6. 4-Domain Workload Shift (`Coding -> Math -> Prose -> Legal`, 400 tokens, 256 experts, 32 VRAM
     + 224 UVA/NVMe): `< 15%` -> `> 85%-95%` rebound in `16-32` tokens, `0.0` bit-exact diff,
     independent naive FP64 oracle parity, strict VRAM cap compliance, `stall_us == 0.0`.
  7. `attach_to_qwen4_runtime(...)`, background daemon lifecycle, and complete `telemetry()`.
  8. Live RTX 5090 CUDA proof (`< 512 MiB` VRAM): GPU `.cubin` atomic slot table update, live
     4-domain shift with `cudaEventQuery` async shadow DMA, `0` CUDAGraph recaptures across 12
     live tier migrations + 32-step replay invariance with input mutation + `NaN` poisoning!
"""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

from qwen_learning.blackwell_adaptive_vvram_migrator import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    ATOMIC_SLOT_UPDATE_KERNEL_NAME,
    DGX_SPARK_MAX_L2_PERSIST_BYTES,
    ELFCLASS64,
    EM_CUDA,
    HLX_VRAM_PAGE_ALIGN,
    INDIRECT_TIER_GEMV_KERNEL_NAME,
    PROFILE_DGX_SPARK_MIGRATOR,
    PROFILE_RTX5090_MIGRATOR,
    RTX5090_MAX_L2_PERSIST_BYTES,
    TIER_L2_PIN,
    TIER_NVME_SLAB,
    TIER_PINNED_UVA,
    TIER_VRAM,
    VERSION,
    WAVE47B_CUBIN_KERNELS,
    BlackwellAdaptiveVVRAMMigrationEngine,
    BlackwellVVRAMAtomicTableEngine,
    DomainShiftHysteresisController,
    NVMeExpertSlabVault,
    Tier0L2PinController,
    VVRAMAtomicSwapError,
    VVRAMBudgetExceededError,
    VVRAMChecksumMismatchError,
    VVRAMNVMeIntegrityError,
    ZeroStallTierSwapper,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    compute_kl_and_jsd_nats,
    detect_blackwell_arch,
    discover_ptxas,
    emit_atomic_slot_table_update_ptx,
    emit_indirect_tier_gemv_ptx,
    generate_4domain_workload_trace,
    is_cuda_visible_env_enabled,
    ref_atomic_slot_table_update_i32,
    ref_indirect_tier_gemv_f32,
    run_4domain_adaptive_migration_proof,
    select_adaptive_migrator_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_adaptive_vvram_migrator.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _has_live_blackwell_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        maj, _ = torch.cuda.get_device_capability(0)
        return int(maj) >= 12
    except Exception:
        return False


def _naive_fp64_moe_oracle(
    x: np.ndarray,
    top_idx: list[int],
    top_weights: list[float],
    weights_all: np.ndarray,
) -> np.ndarray:
    """Independent FP64 MoE weighted GEMV oracle (zero shared code with module under test)."""
    x64 = np.asarray(x, dtype=np.float64)
    d_out = int(weights_all.shape[1])
    out = np.zeros((d_out,), dtype=np.float64)
    for eid, w in zip(top_idx, top_weights):
        out += float(w) * (weights_all[int(eid)].astype(np.float64) @ x64)
    return out


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_and_trailing_newline(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")

    def test_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            text = path.read_text(encoding="utf-8")
            tokens = ENV_TOKEN_RE.findall(text)
            self.assertEqual(tokens, [], f"Found unregistered env tokens in {path}: {tokens}")

    def test_strictly_lazy_heavy_imports_in_fresh_subprocess(self) -> None:
        import ast

        # Static AST verification: zero top-level imports of heavy deps in module file
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertNotIn(root_mod, ("torch", "numpy", "triton", "transformers"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                self.assertNotIn(root_mod, ("torch", "numpy", "triton", "transformers"))

        code = "\n".join(
            [
                "import sys",
                "import qwen_learning.blackwell_adaptive_vvram_migrator as m",
                "p5090 = m.select_adaptive_migrator_profile('sm_120a')",
                "pspark = m.select_adaptive_migrator_profile('sm_121a')",
                "assert not p5090.is_unified_memory and pspark.is_unified_memory",
                "ptx1 = m.emit_atomic_slot_table_update_ptx(arch='sm_120a')",
                "ptx2 = m.emit_indirect_tier_gemv_ptx(arch='sm_121a')",
                "assert 'hlx_vvram_atomic_slot_table_update_i32' in ptx1",
                "assert 'ld.global.cs.f32' in ptx2",
                "kl, jsd = m.compute_kl_and_jsd_nats([1.0, 0.0], [0.0, 1.0])",
                "assert kl > 0.0 and jsd > 0.0",
                "for mod in ('torch', 'triton', 'transformers'):",
                "    assert mod not in sys.modules, f'Eager import detected: {mod}'",
                "print('LAZY_OK')",
            ]
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("LAZY_OK", res.stdout)


# =============================================================================
# 2. Dual-Silicon Profiles & Compute-Capability Auto-Detection
# =============================================================================
class DualArchProfileTests(unittest.TestCase):
    def test_arch_mapping_and_silicon_profiles(self) -> None:
        self.assertEqual(arch_for_compute_capability(12, 0), ARCH_RTX5090)
        self.assertEqual(arch_for_compute_capability(12, 1), ARCH_DGX_SPARK)
        self.assertEqual(arch_for_compute_capability(9, 0), "sm_90a")

        p5090 = select_adaptive_migrator_profile("rtx5090")
        pspark = select_adaptive_migrator_profile("dgx_spark")
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertFalse(p5090.is_unified_memory)
        self.assertEqual(p5090.max_l2_persist_bytes, RTX5090_MAX_L2_PERSIST_BYTES)
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertTrue(pspark.is_unified_memory)
        self.assertEqual(pspark.max_l2_persist_bytes, DGX_SPARK_MAX_L2_PERSIST_BYTES)

        # Cost model sanity: NVMe saving > UVA saving on RTX 5090
        slab = 2 * 1024 * 1024
        self.assertGreater(
            p5090.transfer_saving_us(slab, TIER_NVME_SLAB),
            p5090.transfer_saving_us(slab, TIER_PINNED_UVA),
        )
        self.assertGreater(
            p5090.transfer_saving_us(slab, TIER_PINNED_UVA),
            pspark.transfer_saving_us(slab, TIER_PINNED_UVA),
        )

    def test_mocked_torch_capability_autodetect_5090_and_spark(self) -> None:
        for cap, expected_arch in (((12, 0), ARCH_RTX5090), ((12, 1), ARCH_DGX_SPARK)):
            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0, _c=cap: _c,
            )
            fake_torch = types.SimpleNamespace(
                cuda=fake_cuda,
                device=lambda d: types.SimpleNamespace(type="cuda", index=0),
            )
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
                with mock.patch.dict(sys.modules, {"torch": fake_torch}):
                    detected = detect_blackwell_arch(device="cuda:0")
                    self.assertEqual(detected, expected_arch)
                    prof = select_adaptive_migrator_profile("auto", device="cuda:0")
                    self.assertEqual(prof.arch, expected_arch)

    def test_ptx_differs_cleanly_between_sm120a_and_sm121a(self) -> None:
        ptx_5090 = emit_indirect_tier_gemv_ptx(arch=ARCH_RTX5090)
        ptx_spark = emit_indirect_tier_gemv_ptx(arch=ARCH_DGX_SPARK)
        self.assertIn(".target sm_120a", ptx_5090)
        self.assertIn(".target sm_121a", ptx_spark)
        self.assertIn("ld.global.cs.f32", ptx_spark)
        self.assertNotIn("ld.global.cs.f32", ptx_5090)


# =============================================================================
# 3. Real `ptxas -v` Dual-Arch `0 B` Spill Verification (`sm_120a` & `sm_121a`)
# =============================================================================
class DualArchPTXZeroSpillTests(unittest.TestCase):
    def test_ptxas_zero_spill_both_sm120a_and_sm121a(self) -> None:
        ptxas_path = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas_path is None:
            self.skipTest("ptxas not available in this environment")

        with tempfile.TemporaryDirectory(prefix="hlx_w47b_cubin_cache_") as tmp_dir:
            eng = BlackwellVVRAMAtomicTableEngine(arch=ARCH_RTX5090, cache_dir=tmp_dir)
            report = eng.verify_dual_blackwell_zero_spill(use_cache=False)

            for kname in WAVE47B_CUBIN_KERNELS:
                self.assertIn(kname, report)
                for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                    art = report[kname][arch]
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(elf["valid"])
                    self.assertEqual(elf["elf_class"], ELFCLASS64)
                    self.assertEqual(elf["elf_machine"], EM_CUDA)
                    self.assertTrue(art.stats.zero_spill, f"{kname} spilled on {arch}: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertEqual(art.stats.smem_bytes, 0)
                    self.assertEqual(art.stats.barriers, 0)
                    self.assertGreater(art.stats.registers, 0)
                    self.assertGreater(art.cubin_size_bytes, 64)

            # Warm disk/memory cache reload verification
            art_cached = eng.compile_kernel(
                ATOMIC_SLOT_UPDATE_KERNEL_NAME, arch=ARCH_RTX5090, use_cache=True
            )
            self.assertEqual(
                art_cached.cubin_sha256,
                report[ATOMIC_SLOT_UPDATE_KERNEL_NAME][ARCH_RTX5090].cubin_sha256,
            )


# =============================================================================
# 4. Domain-Shift & Hysteresis Controller (Anti-Thrash Bandits)
# =============================================================================
class DomainShiftAndHysteresisTests(unittest.TestCase):
    def test_kl_and_jsd_properties(self) -> None:
        p = [10.0, 5.0, 2.0, 0.0, 0.0]
        kl_same, jsd_same = compute_kl_and_jsd_nats(p, p)
        self.assertAlmostEqual(kl_same, 0.0, places=9)
        self.assertAlmostEqual(jsd_same, 0.0, places=9)

        q = [0.0, 0.0, 0.0, 10.0, 7.0]
        kl_pq, jsd_pq = compute_kl_and_jsd_nats(p, q)
        kl_qp, jsd_qp = compute_kl_and_jsd_nats(q, p)
        self.assertAlmostEqual(jsd_pq, jsd_qp, places=9)
        self.assertGreater(jsd_pq, 0.5)
        self.assertLessEqual(jsd_pq, math.log(2.0) + 1e-6)
        self.assertGreater(kl_pq, 1.0)
        self.assertGreater(kl_qp, 1.0)

    def test_anti_thrash_hysteresis_rejects_oneoff_tail_noise(self) -> None:
        ctrl = DomainShiftHysteresisController(
            num_layers=1,
            num_experts=64,
            top_k=4,
            profile=PROFILE_RTX5090_MIGRATOR,
            slab_bytes=512 * 1024,
        )
        tier_map = [TIER_VRAM if e < 16 else TIER_PINNED_UVA for e in range(64)]

        # Warm up steady state on experts [0..15]
        for t in range(30):
            active = [(t * 4 + j) % 16 for j in range(4)]
            res = ctrl.observe_step(0, active, tier_map)
            self.assertFalse(res["shift_detected"])

        # Inject a single 1-off rare tail cold expert (eid=55)
        ctrl.observe_step(0, [0, 1, 2, 55], tier_map)
        cands = ctrl.plan_migrations(0, tier_map, vram_capacity_slots=16)
        promoted_ids = [c.promote_eid for c in cands]
        self.assertNotIn(55, promoted_ids, "Hysteresis must reject single-hit cold tail thrash!")
        self.assertGreater(ctrl.hysteresis_rejections, 0)

    def test_markov_order1_and_order2_learning_and_shift_detection(self) -> None:
        ctrl = DomainShiftHysteresisController(
            num_layers=1,
            num_experts=64,
            top_k=4,
            profile=PROFILE_RTX5090_MIGRATOR,
            slab_bytes=512 * 1024,
        )
        tier_map = [TIER_VRAM if e < 16 else TIER_PINNED_UVA for e in range(64)]

        # Steady repeating Markov cycle in Domain A [0..15]
        for t in range(32):
            base = (t % 4) * 4
            ctrl.observe_step(0, [base, base + 1, base + 2, base + 3], tier_map)

        st = ctrl._get_layer(0)
        self.assertGreater(len(st.markov1), 0)
        self.assertGreater(len(st.markov2), 0)
        self.assertEqual(ctrl.domain_shifts_detected, 0)

        # Abrupt domain shift to Domain B [32..47]
        detected = False
        for t in range(12):
            base = 32 + (t % 4) * 4
            obs = ctrl.observe_step(0, [base, base + 1, base + 2, base + 3], tier_map)
            if obs["shift_detected"]:
                detected = True
                self.assertGreaterEqual(obs["jsd_nats"], 0.18)
                break
        self.assertTrue(detected, "Controller must detect abrupt topic shift via KL/JSD!")
        self.assertEqual(ctrl.domain_shifts_detected, 1)

        # Proactive batch migration must immediately recommend Domain B cold experts
        cands = ctrl.plan_migrations(0, tier_map, vram_capacity_slots=16)
        self.assertGreater(len(cands), 0)
        for c in cands:
            self.assertGreaterEqual(c.promote_eid, 32)
            self.assertLess(c.promote_eid, 48)
            self.assertIsNotNone(c.evict_eid)
            self.assertLess(int(c.evict_eid), 16)
            self.assertGreater(c.net_benefit_us, 0.0)


# =============================================================================
# 5. Shadow-Slot Swapper, Safety Invariants & 4-Tier NVMe Vault Tests
# =============================================================================
class ZeroStallSwapperAnd4TierTests(unittest.TestCase):
    def test_strict_vram_budget_enforcement(self) -> None:
        # 16+2=18 slots of (64,64) fp32 = 18 * 16 KiB = 288 KiB -> budget of 128 KiB must fail closed!
        with self.assertRaises(VVRAMBudgetExceededError):
            ZeroStallTierSwapper(
                num_experts=32,
                vram_slots=16,
                shadow_slots=2,
                expert_shape=(64, 64),
                max_vram_bytes=128 * 1024,
                use_cuda=False,
            )

    def test_mid_step_mutation_blocked_fail_closed(self) -> None:
        rng = np.random.default_rng(7)
        sw = ZeroStallTierSwapper(
            num_experts=16,
            vram_slots=4,
            shadow_slots=2,
            expert_shape=(16, 32),
            use_cuda=False,
        )
        try:
            for e in range(16):
                w = rng.standard_normal((16, 32)).astype(np.float32)
                sw.register_expert(e, w, initial_tier=TIER_VRAM if e < 4 else TIER_PINNED_UVA)

            # Enqueue shadow swap and enter step boundary
            job = sw.start_promotion_async(10, evict_eid=0)
            self.assertIsNotNone(job)
            sw.begin_step_boundary(commit_ready=False)

            # Attempting to commit mid-step MUST raise fail-closed VVRAMAtomicSwapError!
            with self.assertRaises(VVRAMAtomicSwapError):
                sw.commit_ready_swaps()
            self.assertGreater(sw.mid_step_blocks_prevented, 0)

            # Ending step allows clean atomic commit
            sw.end_step_boundary(poll_async=True, commit_ready=True)
            self.assertEqual(sw.host_tier_map[10], TIER_VRAM)
            self.assertEqual(sw.host_tier_map[0], TIER_PINNED_UVA)
            self.assertEqual(sw.stall_us, 0.0)
        finally:
            sw.close()

    def test_checksum_mismatch_rejected_fail_closed(self) -> None:
        rng = np.random.default_rng(11)
        sw = ZeroStallTierSwapper(
            num_experts=8,
            vram_slots=2,
            shadow_slots=2,
            expert_shape=(16, 32),
            use_cuda=False,
        )
        try:
            for e in range(8):
                w = rng.standard_normal((16, 32)).astype(np.float32)
                sw.register_expert(e, w, initial_tier=TIER_VRAM if e < 2 else TIER_PINNED_UVA)

            job = sw.start_promotion_async(5, evict_eid=0)
            self.assertIsNotNone(job)
            assert job is not None
            # Corrupt shadow slot bytes before commit!
            sw.vram_pool[job.shadow_slot, 0, 0] += np.float32(123.456)
            with self.assertRaises(VVRAMChecksumMismatchError):
                sw.commit_ready_swaps()
            # Table must remain untouched and shadow slot reclaimed!
            self.assertEqual(sw.host_tier_map[5], TIER_PINNED_UVA)
            self.assertEqual(sw.host_tier_map[0], TIER_VRAM)
            self.assertEqual(sw.checksum_failures, 1)
            self.assertEqual(len(sw._free_shadow_slots), 2)
        finally:
            sw.close()

    def test_tier3_nvme_vault_4k_alignment_dual_sha256_and_tamper_rejection(self) -> None:
        rng = np.random.default_rng(19)
        w = rng.standard_normal((32, 64)).astype(np.float32)
        raw = w.tobytes()

        with tempfile.TemporaryDirectory(prefix="hlx_w47b_nvme_") as tmp_dir:
            vault = NVMeExpertSlabVault(tmp_dir, io_workers=2)
            try:
                rec = vault.store_expert_bytes(0, 42, raw, shape=(32, 64), dtype_name="float32")
                self.assertEqual(rec.payload_offset % HLX_VRAM_PAGE_ALIGN, 0)
                self.assertEqual(rec.file_path.stat().st_size % HLX_VRAM_PAGE_ALIGN, 0)

                loaded, rec2 = vault.load_expert_bytes(0, 42, verify_sha256=True)
                self.assertEqual(loaded, raw)
                self.assertEqual(rec2.payload_sha256, rec.payload_sha256)

                # Tamper one byte in payload -> fail-closed VVRAMNVMeIntegrityError!
                blob = bytearray(rec.file_path.read_bytes())
                blob[rec.payload_offset + 17] ^= 0xFF
                rec.file_path.write_bytes(bytes(blob))
                with self.assertRaises(VVRAMNVMeIntegrityError):
                    vault.load_expert_bytes(0, 42, verify_sha256=True)
                self.assertGreaterEqual(vault.telemetry()["integrity_failures"], 1)
            finally:
                vault.close()

    def test_full_4tier_lifecycle_nvme_uva_vram_l2_bit_exact(self) -> None:
        rng = np.random.default_rng(23)
        eng = BlackwellAdaptiveVVRAMMigrationEngine(
            num_layers=1,
            num_experts=16,
            top_k=4,
            vram_slots=4,
            shadow_slots=2,
            expert_shape=(32, 64),
            use_cuda=False,
        )
        try:
            weights = (rng.standard_normal((16, 32, 64)) * 0.2).astype(np.float32)
            for e in range(16):
                eng.register_expert(e, weights[e], initial_tier=TIER_VRAM if e < 4 else TIER_PINNED_UVA)

            # Demote expert 12 from Tier-2 UVA -> Tier-3 NVMe
            eng.demote_cold_to_nvme(12, layer_idx=0)
            self.assertEqual(eng.swapper.host_tier_map[12], TIER_NVME_SLAB)
            # Confirm UVA slot was zeroed
            self.assertEqual(float(np.abs(eng.swapper.uva_pool[12]).max()), 0.0)

            # Promote expert 12 asynchronously from Tier-3 NVMe -> Tier-2 UVA -> Tier-1 VRAM!
            job = eng.swapper.start_promotion_async(12, evict_eid=3, layer_idx=0)
            self.assertIsNotNone(job)
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 5.0:
                if eng.swapper.poll_async_jobs()["ready"] > 0:
                    break
                time.sleep(0.001)
            c = eng.swapper.commit_ready_swaps()
            self.assertEqual(c["promotions"], [12])
            self.assertEqual(c["demotions"], [3])
            self.assertEqual(eng.swapper.host_tier_map[12], TIER_VRAM)
            self.assertEqual(eng.swapper.host_tier_map[3], TIER_PINNED_UVA)

            # Promote expert 12 into Tier-0 L2 Pin
            l2_res = eng.swapper.apply_tier0_l2_transitions([12], [], layer_idx=0)
            self.assertEqual(l2_res["pinned"], 1)
            self.assertEqual(eng.swapper.host_tier_map[12], TIER_L2_PIN)

            # Verify bit-exact 0.0 diff against ground-truth weights!
            slot_12 = eng.swapper.host_slot_map[12]
            np.testing.assert_array_equal(eng.swapper.vram_pool[slot_12], weights[12])
            x = rng.standard_normal((64,)).astype(np.float32)
            y_eng = eng.execute_indirect_moe_step(
                x, np.array([12, 3, 1, 8], dtype=np.int32), np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float32)
            )
            y_ref64 = _naive_fp64_moe_oracle(x, [12, 3, 1, 8], [0.4, 0.3, 0.2, 0.1], weights)
            self.assertLess(float(np.max(np.abs(y_eng.astype(np.float64) - y_ref64))), 1e-5)
        finally:
            eng.close()


# =============================================================================
# 6. 4-Domain Shift Proof (CPU Mirror, 400 Tokens, 256 Experts, 32 VRAM Slots)
# =============================================================================
class FourDomainShiftCPUProofTests(unittest.TestCase):
    def test_4domain_workload_rebound_and_bit_exact_parity_cpu(self) -> None:
        report = run_4domain_adaptive_migration_proof(
            num_tokens=400,
            num_experts=256,
            vram_slots=32,
            shadow_slots=4,
            top_k=8,
            expert_shape=(32, 64),
            use_cuda=False,
        )
        self.assertEqual(report["num_tokens"], 400)
        self.assertEqual(report["num_experts"], 256)
        self.assertEqual(report["vram_slots"], 32)
        self.assertEqual(report["uva_and_nvme_slots"], 224)
        self.assertGreaterEqual(report["domain_shifts_detected"], 3)
        self.assertGreater(report["promotions"], 40)
        self.assertGreater(report["demotions"], 40)
        self.assertEqual(report["max_bit_exact_output_diff"], 0.0)
        self.assertLess(report["max_fp64_oracle_diff"], 1e-5)
        self.assertEqual(report["iq_loss_pct"], 0.0)
        self.assertEqual(report["stall_us"], 0.0)
        self.assertTrue(report["vram_cap_compliant_all_steps"])
        self.assertTrue(report["nvme_roundtrip_verified"])

        # Verify EVERY domain shift (Math, Prose, Legal) dropped < 15% then rebounded >= 85% in <= 32 tokens!
        self.assertEqual(len(report["shift_rebounds"]), 3)
        for sr in report["shift_rebounds"]:
            self.assertLess(
                sr["hit_rate_at_shift_tok"],
                0.15,
                f"Expected < 15% hit rate right after shift {sr}",
            )
            self.assertGreaterEqual(
                sr["hit_rate_at_32tok"],
                0.85,
                f"Expected >= 85% rebound by 32 tokens at shift {sr}",
            )
            self.assertIsNotNone(sr["tokens_to_85pct"])
            self.assertLessEqual(int(sr["tokens_to_85pct"]), 32)


# =============================================================================
# 7. Qwen4 Runtime Attachment, Background Daemon & Telemetry Tests
# =============================================================================
class RuntimeAttachmentAndDaemonTests(unittest.TestCase):
    def test_attach_detach_daemon_and_telemetry_contract(self) -> None:
        mock_rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": ARCH_DGX_SPARK},
            text_config=types.SimpleNamespace(
                num_hidden_layers=40,
                num_experts=256,
                num_experts_per_tok=8,
            ),
            _blackwell_elastic_vram_manager=object(),
        )
        info = attach_to_qwen4_runtime(
            mock_rt,
            vram_slots=16,
            expert_shape=(16, 32),
            start_background_daemon=True,
        )
        eng = mock_rt._blackwell_adaptive_vvram_migrator
        try:
            self.assertTrue(info["attached"])
            self.assertEqual(info["arch"], ARCH_DGX_SPARK)
            self.assertTrue(info["is_unified_memory"])
            self.assertTrue(info["has_elastic_uva_bridge"])
            self.assertTrue(info["daemon_running"])
            self.assertEqual(info["iq_loss_pct"], 0.0)
            self.assertTrue(callable(mock_rt.adaptive_vvram_migrator_telemetry))

            time.sleep(0.01)
            tel = mock_rt.adaptive_vvram_migrator_telemetry()
            for req_key in (
                "version",
                "arch",
                "promotions",
                "demotions",
                "domain_shifts_detected",
                "hit_rate_before_vs_after",
                "stall_us",
                "vram_cap_compliant",
                "cudagraph_recaptures",
                "iq_loss_pct",
            ):
                self.assertIn(req_key, tel)
            self.assertEqual(tel["stall_us"], 0.0)
            self.assertEqual(tel["iq_loss_pct"], 0.0)
            self.assertGreater(tel["daemon_poll_cycles"], 0)
        finally:
            eng.detach_from_qwen4_runtime(mock_rt)
            eng.close()
            self.assertIsNone(mock_rt._blackwell_adaptive_vvram_migrator)


# =============================================================================
# 8. Live RTX 5090 Blackwell CUDA Proof (< 512 MiB VRAM, `:8000` Untouched!)
# =============================================================================
@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (RTX 5090 / Spark)")
class LiveBlackwellCUDAProofTests(unittest.TestCase):
    def test_live_atomic_slot_table_update_cubin_exact_and_oob_guard(self) -> None:
        import torch

        dev = torch.device("cuda:0")
        torch.cuda.set_device(dev)
        eng = BlackwellVVRAMAtomicTableEngine(arch=detect_blackwell_arch(device=dev))

        t_gpu = torch.full((256,), TIER_PINNED_UVA, dtype=torch.int32, device=dev)
        s_gpu = torch.arange(256, dtype=torch.int32, device=dev)
        ver_gpu = torch.zeros((1,), dtype=torch.int32, device=dev)

        # Include valid updates + out-of-bounds indices (-1, 999) to test fail-closed bounds guard!
        eids = torch.tensor([5, 17, 200, -1, 999], dtype=torch.int32, device=dev)
        new_t = torch.tensor([TIER_VRAM, TIER_L2_PIN, TIER_NVME_SLAB, 1, 1], dtype=torch.int32, device=dev)
        new_s = torch.tensor([3, 0, -1, 7, 8], dtype=torch.int32, device=dev)
        old_t = torch.full((5,), -99, dtype=torch.int32, device=dev)
        old_s = torch.full((5,), -99, dtype=torch.int32, device=dev)

        t_ref = t_gpu.cpu().numpy().copy()
        s_ref = s_gpu.cpu().numpy().copy()
        ver_ref = np.zeros((1,), dtype=np.int32)
        ref_out = ref_atomic_slot_table_update_i32(
            t_ref,
            s_ref,
            eids.cpu().numpy(),
            new_t.cpu().numpy(),
            new_s.cpu().numpy(),
            version_counter=ver_ref,
            return_old=True,
        )

        eng.launch_atomic_slot_table_update(
            t_gpu,
            s_gpu,
            eids,
            new_t,
            new_s,
            old_tiers=old_t,
            old_slots=old_s,
            version_counter=ver_gpu,
            synchronize=True,
        )

        np.testing.assert_array_equal(t_gpu.cpu().numpy(), t_ref)
        np.testing.assert_array_equal(s_gpu.cpu().numpy(), s_ref)
        self.assertEqual(int(ver_gpu.item()), int(ver_ref[0]))
        self.assertEqual(int(old_t[0].item()), int(ref_out["old_tiers"][0]))
        self.assertEqual(int(old_s[1].item()), int(ref_out["old_slots"][1]))
        # OOB slots remain untouched sentinel -99
        self.assertEqual(int(old_t[3].item()), -99)
        self.assertEqual(int(old_t[4].item()), -99)

        del t_gpu, s_gpu, ver_gpu, eids, new_t, new_s, old_t, old_s
        gc.collect()
        torch.cuda.empty_cache()

    def test_live_rtx5090_4domain_migration_and_cudagraph_zero_recapture_proof(self) -> None:
        report = run_4domain_adaptive_migration_proof(
            num_tokens=400,
            num_experts=256,
            vram_slots=32,
            shadow_slots=4,
            top_k=8,
            expert_shape=(128, 256),
            cudagraph_migrations=12,
            cudagraph_replay_steps=32,
            use_cuda=True,
            device="cuda:0",
        )
        self.assertTrue(report["cuda_live"])
        # 1. Dual-arch 0 B spill verified via real ptxas -v
        for kname in WAVE47B_CUBIN_KERNELS:
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                self.assertTrue(report["dual_arch_zero_spill"][kname][arch]["zero_spill"])
                self.assertEqual(report["dual_arch_zero_spill"][kname][arch]["lmem_bytes"], 0)

        # 2. 4-Domain rebound (< 15% -> >= 85% within 16-32 tokens!)
        self.assertGreaterEqual(report["domain_shifts_detected"], 3)
        self.assertEqual(len(report["shift_rebounds"]), 3)
        for sr in report["shift_rebounds"]:
            self.assertLess(sr["hit_rate_at_shift_tok"], 0.15)
            self.assertGreaterEqual(sr["hit_rate_at_32tok"], 0.85)
            self.assertIsNotNone(sr["tokens_to_85pct"])
            self.assertLessEqual(int(sr["tokens_to_85pct"]), 32)

        # 3. Strictly 0.0 bit-exact diff + 0.000% IQ loss + 0.0 us stall
        self.assertEqual(report["max_bit_exact_output_diff"], 0.0)
        self.assertLess(report["max_fp64_oracle_diff"], 1e-5)
        self.assertEqual(report["iq_loss_pct"], 0.0)
        self.assertEqual(report["stall_us"], 0.0)

        # 4. CUDAGraph: 0 recaptures across >= 10 live tier migrations + 32-step replay invariance!
        self.assertEqual(report["cudagraph_captures"], 1)
        self.assertEqual(report["cudagraph_recaptures"], 0)
        self.assertGreaterEqual(report["cudagraph_live_migrations_tested"], 10)
        self.assertGreaterEqual(report["cudagraph_replays"], 432)
        self.assertEqual(report["cudagraph_32step_max_diff"], 0.0)
        self.assertEqual(report["cudagraph_nan_leaks"], 0)

        # 5. Strict VRAM cap compliance (< 512 MiB live GPU peak, <= budget at every step!)
        self.assertTrue(report["vram_cap_compliant_all_steps"])
        self.assertLess(report["vram_peak_mib"], 512.0)

        # 6. Real non-blocking cudaEventQuery polling verified
        self.assertGreater(report["telemetry"]["swapper"]["event_query_polls"], 0)


if __name__ == "__main__":
    unittest.main()
