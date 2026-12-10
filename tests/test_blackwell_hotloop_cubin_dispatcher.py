"""Wave 39A Tests: Unified Zero-Python-Overhead `CUDAGraph`-Native 40-Layer
Blackwell Hot-Loop Super-Dispatcher (`BlackwellHotLoopCubinDispatcher`).

Covers:
  1. Strictly lazy `torch`/`triton` imports in a fresh subprocess, strict LF (`CR=0`),
     and `0` unregistered `HELIX_*` tokens.
  2. Configuration validation, launch-elimination & HBM-savings accounting, and
     static scratchpad `data_ptr()` invariance (+ fail-closed drift detection).
  3. Wave 37A `.hlxb` receipt discovery & dual-arch (`sm_120a` + `sm_121a`) real-`ptxas`
     zero-spill verification when `ptxas` is installed.
  4. CPU end-to-end FP64 parity (`<= 1e-4`), bit-exact replay invariance, and Burst
     early stop-token truncation across BOTH `"fused_pdl"` and `"split_superopt"` modes
     and BOTH `"pdl_swiglu_down_residual"` and `"lut2_cold_down"` down-projection paths.
  5. Drop-in runtime adapter (`attach_to_qwen4_runtime`, `detach_from_qwen4_runtime`,
     `telemetry`) for `Qwen4E8NativeRuntime`.
  6. Live RTX 5090 (`sm_120a`) CUDA tests (< 16 MB VRAM, live `:8000`/`:8094` untouched!):
     single-`CUDAGraph` 40-layer Qwen4 + Burst-8 capture with PDL, exact FP64 parity
     `<= 1e-4`, bit-exact `CUDAGraph` replay invariance, fail-closed VRAM guard, and
     live unfused-eager vs `CUDAGraph` benchmark speedup proof.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_hotloop_cubin_dispatcher.py"
TEST_PATH = Path(__file__).resolve()


def _cuda_test_enabled() -> bool:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1", "none", "None"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TestLazyImportsAndHygiene(unittest.TestCase):
    """Verify strictly lazy heavy imports, LF line endings, and zero unregistered tokens."""

    def test_lazy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_hotloop_cubin_dispatcher as m; "
            "bad = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not bad, f'Heavy modules loaded eagerly: {bad}'; "
            "assert m.VERSION.startswith('wave39a-')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh subprocess lazy-import check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )

    def test_strict_lf_line_endings(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path.name}")

    def test_zero_unregistered_helix_tokens_in_module(self) -> None:
        text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = sorted(set(re.findall(r"HELIX_[A-Z0-9_]+", text)))
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens found: {tokens}")


class TestConfigAndEfficiencyAccounting(unittest.TestCase):
    """Verify Qwen4 geometry defaults, validation, and analytical HBM/launch savings."""

    def test_qwen4_default_config_and_validation(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            HotLoopConfig,
            HotLoopLayerPlan,
            estimate_hotloop_efficiency,
        )

        cfg = HotLoopConfig()
        self.assertEqual(cfg.num_layers, 40)
        self.assertEqual(cfg.hidden_size, 2048)
        self.assertEqual(cfg.hc_streams, 4)
        self.assertEqual(cfg.num_experts, 256)
        self.assertEqual(cfg.top_k, 8)
        self.assertEqual(cfg.moe_intermediate, 512)
        self.assertEqual(cfg.burst_size, 8)
        self.assertIsInstance(cfg.to_dict(), dict)

        eff = estimate_hotloop_efficiency(cfg)
        self.assertEqual(eff.num_layers, 40)
        self.assertEqual(eff.deltanet_layers, 30)
        self.assertEqual(eff.full_attn_layers, 10)
        self.assertGreater(eff.launches_eliminated_per_token, 1800)
        self.assertGreater(eff.hbm_bytes_saved_per_token, 500_000_000)
        self.assertEqual(eff.host_syncs_unfused_per_burst, 8)
        self.assertEqual(eff.host_syncs_fused_per_burst, 1)

        with self.assertRaises(ValueError):
            HotLoopConfig(num_layers=0)
        with self.assertRaises(ValueError):
            HotLoopConfig(hidden_size=127)
        with self.assertRaises(ValueError):
            HotLoopConfig(num_experts=4, top_k=8)
        with self.assertRaises(ValueError):
            HotLoopConfig(stage1_mode="invalid_mode")
        with self.assertRaises(ValueError):
            HotLoopConfig(eps=0.0)
        with self.assertRaises(ValueError):
            HotLoopLayerPlan(layer_idx=0, layer_kind="bogus")
        with self.assertRaises(ValueError):
            HotLoopLayerPlan(layer_idx=0, layer_kind="deltanet", down_mode="bogus")


class TestScratchpadAndAddressInvariance(unittest.TestCase):
    """Verify static scratchpad preallocation and fail-closed `data_ptr()` drift gate."""

    def test_scratchpad_address_invariance_and_drift_detection(self) -> None:
        import torch
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            HotLoopAddressDriftError,
            HotLoopConfig,
            HotLoopScratchpad,
        )

        cfg = HotLoopConfig(
            num_layers=4,
            hidden_size=64,
            hc_streams=4,
            num_experts=16,
            top_k=4,
            moe_intermediate=32,
            shared_intermediate=32,
            dn_h_k=2,
            dn_h_v=4,
            dn_d_k=32,
            dn_d_v=32,
            attn_h_q=2,
            attn_h_kv=2,
            attn_head_dim=32,
            attn_rot_dim=32,
            max_kv_len=16,
            vocab_size=32,
            burst_size=4,
        )
        sc = HotLoopScratchpad(cfg, device="cpu")
        self.assertGreater(sc.total_bytes, 0)
        snap = sc.snapshot_data_ptrs()
        self.assertGreaterEqual(len(snap), 25)
        self.assertTrue(sc.verify_data_ptrs_invariant(snap))

        # Mutating contents in-place MUST preserve data_ptr()
        sc.hc_buf_a.add_(1.0)
        sc.logits.fill_(2.5)
        self.assertTrue(sc.verify_data_ptrs_invariant(snap))

        # Re-binding a buffer to a freshly allocated tensor MUST fail closed
        sc.logits = torch.zeros_like(sc.logits)
        self.assertFalse(sc.verify_data_ptrs_invariant(snap, raise_on_drift=False))
        with self.assertRaises(HotLoopAddressDriftError):
            sc.verify_data_ptrs_invariant(snap, raise_on_drift=True)


class TestSuperoptHLXBRegistry(unittest.TestCase):
    """Verify Wave 37A `.hlxb` receipt discovery & optional real `ptxas` dual-arch compile."""

    def test_resolve_genomes_from_repo_hlxb_receipts_and_fallback(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            ARCH_DGX_SPARK,
            ARCH_RTX5090,
            SuperoptHLXBRegistry,
        )

        reg = SuperoptHLXBRegistry(arch=ARCH_RTX5090)
        for kname in ("deltanet_step", "fp8_splitk_gemv", "hc_4stream_rmsnorm", "fused_silu_mul"):
            g = reg.resolve_genome(kname)
            self.assertEqual(g.kernel_name, kname)

        # Missing receipt dir falls back cleanly to tuned zero-spill schedules
        reg_fb = SuperoptHLXBRegistry(
            arch=ARCH_DGX_SPARK,
            receipt_dir=Path(REPO_ROOT / "nonexistent_receipt_dir_xyz"),
        )
        for kname in ("deltanet_step", "fp8_splitk_gemv", "hc_4stream_rmsnorm", "fused_silu_mul"):
            g_fb = reg_fb.resolve_genome(kname, arch=ARCH_DGX_SPARK)
            self.assertEqual(g_fb.kernel_name, kname)

    def test_ptxas_dual_arch_zero_spill_if_available(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            ARCH_DGX_SPARK,
            ARCH_RTX5090,
            SuperoptHLXBRegistry,
        )
        from qwen_learning.hlx_blackwell_cubin_engine import discover_ptxas

        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas for sm_120a not available in this environment")

        reg = SuperoptHLXBRegistry(arch=ARCH_RTX5090)
        superopt, _ = reg._ensure_tools()
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            if discover_ptxas(arch=arch) is None:
                continue
            for kname in ("deltanet_step", "fp8_splitk_gemv", "hc_4stream_rmsnorm", "fused_silu_mul"):
                genome = reg.resolve_genome(kname, arch=arch)
                art = superopt.compile_genome(genome, arch=arch, enforce_zero_spill=True, use_cache=True)
                self.assertTrue(art.stats.zero_spill, f"{kname} spilled on {arch}")
                self.assertEqual(art.stats.lmem_bytes, 0)


class TestCPUHotLoopEndToEndParity(unittest.TestCase):
    """Verify full end-to-end FP64 parity, replay invariance, and stop handling on CPU."""

    def _small_config(self, *, stage1_mode: str = "fused_pdl") -> Any:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import HotLoopConfig

        return HotLoopConfig(
            num_layers=8,
            hidden_size=64,
            hc_streams=4,
            num_experts=16,
            top_k=4,
            moe_intermediate=32,
            shared_intermediate=32,
            dn_h_k=2,
            dn_h_v=4,
            dn_d_k=32,
            dn_d_v=32,
            attn_h_q=2,
            attn_h_kv=2,
            attn_head_dim=32,
            attn_rot_dim=32,
            max_kv_len=16,
            vocab_size=32,
            burst_size=4,
            recent_capacity=16,
            stage1_mode=stage1_mode,
            full_attn_stride=4,  # 6 DeltaNet + 2 Full-Attn
        )

    def test_cpu_fused_pdl_and_cold_lut2_down_parity(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import build_qwen4_micro_stack

        cfg = self._small_config(stage1_mode="fused_pdl")
        disp = build_qwen4_micro_stack(
            cfg,
            device="cpu",
            seed=101,
            e_phys_stage1=4,
            e_phys_stage2=2,
            e_phys_down=4,
            stage2_active_stride=2,
            cold_lut2_down_stride=4,  # Mixes Wave 38A PDL down + Wave 37F/38C Cold LUT2 down
        )
        try:
            cap = disp.capture_decode_graph(warmup_iters=1, repetition_penalty=1.1)
            self.assertFalse(cap.captured)
            self.assertEqual(cap.graph_mode, "cpu_reference")
            self.assertEqual(cap.deltanet_layers, 6)
            self.assertEqual(cap.full_attn_layers, 2)
            self.assertTrue(cap.address_invariant)

            rep = disp.verify_fp64_parity(
                tol=1e-4,
                burst_steps=4,
                repetition_penalty=1.1,
                prompt_token_ids=(2, 5, 11),
                stop_token_ids=(),
                start_pos=0,
            )
            self.assertTrue(rep.passed, f"CPU FP64 parity failed: {rep.to_dict()}")
            self.assertLessEqual(rep.overall_max_abs_err, 1e-4)
            self.assertEqual(rep.topk_exact_match_layers, 8)
            self.assertTrue(rep.tokens_bit_exact)
            self.assertTrue(rep.replay_bit_exact)
            self.assertEqual(rep.replay_max_diff, 0.0)
            self.assertTrue(rep.address_invariant)
        finally:
            disp.close()

    def test_cpu_split_superopt_stage1_parity(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            STAGE1_MODE_SPLIT_SUPEROPT,
            build_qwen4_micro_stack,
        )

        cfg = self._small_config(stage1_mode=STAGE1_MODE_SPLIT_SUPEROPT)
        disp = build_qwen4_micro_stack(
            cfg,
            device="cpu",
            seed=202,
            e_phys_stage1=4,
            e_phys_stage2=2,
            e_phys_down=4,
            cold_lut2_down_stride=0,
        )
        try:
            rep = disp.verify_fp64_parity(
                tol=1e-4,
                burst_steps=4,
                repetition_penalty=1.05,
                prompt_token_ids=(1, 3),
                stop_token_ids=(),
            )
            self.assertTrue(rep.passed, f"split_superopt CPU parity failed: {rep.to_dict()}")
            self.assertLessEqual(rep.overall_max_abs_err, 1e-4)
            self.assertTrue(rep.tokens_bit_exact)
            self.assertTrue(rep.replay_bit_exact)
        finally:
            disp.close()

    def test_burst_early_stop_truncation(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import build_qwen4_micro_stack

        cfg = self._small_config(stage1_mode="fused_pdl")
        disp = build_qwen4_micro_stack(cfg, device="cpu", seed=303)
        try:
            snap = disp._snapshot_mutable_state_cpu()
            disp.reset_sequence(prompt_token_ids=(1,), stop_token_ids=(), start_pos=0)
            full_burst = disp.run_burst_decode(burst_size=4, repetition_penalty=1.05)
            self.assertEqual(len(full_burst.tokens), 4)
            self.assertFalse(full_burst.stopped)

            # Configure the step-1 token as a stop token -> burst must truncate cleanly at index 1!
            stop_tok = int(full_burst.tokens[1])
            disp._restore_mutable_state(snap)
            disp.reset_sequence(prompt_token_ids=(1,), stop_token_ids=(stop_tok,), start_pos=0)
            trunc = disp.run_burst_decode(burst_size=4, repetition_penalty=1.05)
            self.assertTrue(trunc.stopped)
            self.assertEqual(trunc.stop_token_id, stop_tok)
            self.assertEqual(trunc.host_syncs, 1)
            self.assertEqual(trunc.tokens[-1], stop_tok)
            self.assertLessEqual(len(trunc.tokens), 2)
        finally:
            disp.close()


class TestQwen4RuntimeAdapterAndTelemetry(unittest.TestCase):
    """Verify drop-in runtime adapter (`attach_to_qwen4_runtime`, `telemetry`) for `@speed-wiring`."""

    def test_attach_detach_and_telemetry_json(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            HotLoopConfig,
            build_qwen4_micro_stack,
            get_blackwell_hotloop_cubin_dispatcher,
        )

        cfg = HotLoopConfig(
            num_layers=4,
            hidden_size=64,
            hc_streams=4,
            num_experts=16,
            top_k=4,
            moe_intermediate=32,
            shared_intermediate=32,
            dn_h_k=2,
            dn_h_v=4,
            dn_d_k=32,
            dn_d_v=32,
            attn_h_q=2,
            attn_h_kv=2,
            attn_head_dim=32,
            attn_rot_dim=32,
            max_kv_len=16,
            vocab_size=32,
            burst_size=4,
        )
        disp = build_qwen4_micro_stack(cfg, device="cpu", seed=404)
        mock_rt = SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": "sm_120a"},
            text_config=SimpleNamespace(
                num_hidden_layers=40,
                hidden_size=2048,
                num_experts=256,
                num_experts_per_tok=8,
            ),
            _gpu_sampler_ctrl=None,
            _cuda_graph_state=object(),
        )
        try:
            att = disp.attach_to_qwen4_runtime(mock_rt, auto_warmup=True)
            self.assertTrue(att["attached"])
            self.assertEqual(att["runtime_num_layers"], 40)
            self.assertEqual(att["runtime_hidden_size"], 2048)
            self.assertTrue(att["has_static_cuda_graph_state"])
            self.assertIs(mock_rt._hotloop_cubin_dispatcher, disp)
            self.assertTrue(callable(mock_rt.hotloop_cubin_telemetry))

            tel = mock_rt.hotloop_cubin_telemetry()
            serialized = json.dumps(tel)
            self.assertIn("wave39a-blackwell-hotloop-cubin-dispatcher", serialized)
            self.assertTrue(tel["address_invariant"])
            self.assertGreater(tel["launches_eliminated_per_token"], 0)
            self.assertGreater(tel["hbm_bytes_saved_per_token"], 0)
            self.assertGreater(tel["total_vram_bytes"], 0)

            disp.detach_from_qwen4_runtime(mock_rt)
            self.assertIsNone(mock_rt._hotloop_cubin_dispatcher)

            fresh = get_blackwell_hotloop_cubin_dispatcher(config=cfg, device="cpu", force_new=True)
            self.assertIsNot(fresh, disp)
            fresh.close()
        finally:
            disp.close()


@unittest.skipUnless(_cuda_test_enabled(), "CUDA disabled or unavailable")
class TestLiveBlackwellCUDAHotLoop(unittest.TestCase):
    """Live RTX 5090 (`sm_120a`) single-`CUDAGraph` 40-layer parity, invariance & benchmark tests."""

    def test_cuda_40layer_qwen4_single_graph_parity_and_invariance(self) -> None:
        import torch
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            DEFAULT_BENCH_VRAM_BUDGET_BYTES,
            HotLoopConfig,
            build_qwen4_micro_stack,
        )

        dev = torch.device("cuda:0")
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        vram_before = int(torch.cuda.memory_allocated(dev))

        cfg = HotLoopConfig()  # Exact Qwen4: 40L (30 DN + 10 FA), D=2048, S=4, E=256, K=8, I=512, Burst-8
        disp = build_qwen4_micro_stack(
            cfg,
            device=dev,
            seed=42,
            vram_budget_bytes=DEFAULT_BENCH_VRAM_BUDGET_BYTES,
        )
        try:
            warm = disp.warmup()
            self.assertTrue(warm["cuda_active"])
            self.assertTrue(warm["zero_spill_verified"])

            cap = disp.capture_decode_graph(
                warmup_iters=2, repetition_penalty=1.05, temperature=0.0, run_sampler=True
            )
            self.assertTrue(cap.captured)
            self.assertEqual(cap.graph_mode, "cuda_graph")
            self.assertEqual(cap.num_layers, 40)
            self.assertEqual(cap.deltanet_layers, 30)
            self.assertEqual(cap.full_attn_layers, 10)
            self.assertTrue(cap.address_invariant)
            self.assertIn("hlx_fused_hc_norm_router_topk_f32", cap.kernels_chained)
            self.assertIn("hlx_evo_deltanet_step_f32", cap.kernels_chained)
            self.assertIn("hlx_fused_qk_rope_kv_scatter_f32", cap.kernels_chained)
            self.assertIn("hlx_lut2bit_shfl_f16x2_gemv_f32", cap.kernels_chained)
            self.assertIn("hlx_evo_fp8_splitk_gemv_f32", cap.kernels_chained)
            self.assertIn("hlx_fused_swiglu_down_residual_f32", cap.kernels_chained)
            self.assertIn("hlx_fused_reppen_argmax_stop_f32", cap.kernels_chained)

            rep = disp.verify_fp64_parity(
                tol=1e-4,
                burst_steps=8,
                repetition_penalty=1.05,
                prompt_token_ids=(3, 7, 19, 42),
                stop_token_ids=(),
                start_pos=0,
            )
            self.assertTrue(rep.passed, f"Live CUDA 40-layer FP64 parity failed: {rep.to_dict()}")
            self.assertLessEqual(rep.overall_max_abs_err, 1e-4)
            self.assertEqual(rep.topk_exact_match_layers, 40)
            self.assertTrue(rep.tokens_bit_exact)
            self.assertTrue(rep.replay_bit_exact)
            self.assertEqual(rep.replay_max_diff, 0.0)
            self.assertTrue(rep.address_invariant)

            vram_delta = int(torch.cuda.memory_allocated(dev)) - vram_before
            self.assertLess(vram_delta, DEFAULT_BENCH_VRAM_BUDGET_BYTES)

            tel = disp.telemetry()
            self.assertTrue(tel["captured"])
            self.assertTrue(tel["zero_spill_verified"])
            self.assertTrue(tel["address_invariant"])
            self.assertGreaterEqual(tel["graph_replays"], 16)
        finally:
            disp.close()
            del disp
            torch.cuda.empty_cache()

    def test_cuda_split_superopt_stage1_graph_parity(self) -> None:
        import torch
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            STAGE1_MODE_SPLIT_SUPEROPT,
            HotLoopConfig,
            build_qwen4_micro_stack,
        )

        dev = torch.device("cuda:0")
        cfg = HotLoopConfig(
            num_layers=8,
            hidden_size=256,
            hc_streams=4,
            num_experts=32,
            top_k=4,
            moe_intermediate=128,
            shared_intermediate=128,
            dn_h_k=4,
            dn_h_v=8,
            dn_d_k=64,
            dn_d_v=64,
            attn_h_q=4,
            attn_h_kv=2,
            attn_head_dim=64,
            attn_rot_dim=64,
            max_kv_len=32,
            vocab_size=64,
            burst_size=4,
            stage1_mode=STAGE1_MODE_SPLIT_SUPEROPT,
            full_attn_stride=4,
        )
        disp = build_qwen4_micro_stack(cfg, device=dev, seed=77, cold_lut2_down_stride=4)
        try:
            cap = disp.capture_decode_graph(warmup_iters=2, repetition_penalty=1.05)
            self.assertTrue(cap.captured)
            self.assertIn("hlx_evo_hc_4stream_rmsnorm_f32", cap.kernels_chained)
            self.assertIn("hlx_fused_moe_router_topk_f32", cap.kernels_chained)
            rep = disp.verify_fp64_parity(tol=1e-4, burst_steps=4, repetition_penalty=1.05)
            self.assertTrue(rep.passed, f"CUDA split_superopt parity failed: {rep.to_dict()}")
            self.assertTrue(rep.replay_bit_exact)
            self.assertTrue(rep.tokens_bit_exact)
        finally:
            disp.close()
            del disp
            torch.cuda.empty_cache()

    def test_cuda_vram_budget_guard_fails_closed(self) -> None:
        import torch
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            HotLoopConfig,
            HotLoopVRAMBudgetError,
            build_qwen4_micro_stack,
        )

        cfg = HotLoopConfig()
        with self.assertRaises(HotLoopVRAMBudgetError):
            build_qwen4_micro_stack(cfg, device="cuda:0", seed=99, vram_budget_bytes=128 * 1024)
        torch.cuda.empty_cache()

    def test_cuda_live_40layer_benchmark_speedup_and_vram(self) -> None:
        from qwen_learning.blackwell_hotloop_cubin_dispatcher import (
            benchmark_hotloop_vs_unfused_eager,
        )

        report = benchmark_hotloop_vs_unfused_eager(
            device="cuda:0",
            seed=42,
            burst_iters=3,
            eager_iters=2,
        )
        self.assertEqual(report.num_layers, 40)
        self.assertEqual(report.deltanet_layers, 30)
        self.assertEqual(report.full_attn_layers, 10)
        self.assertTrue(report.zero_spill_verified)
        self.assertTrue(report.parity.passed, f"Benchmark parity failed: {report.parity.to_dict()}")
        self.assertLessEqual(report.parity.overall_max_abs_err, 1e-4)
        self.assertTrue(report.parity.replay_bit_exact)
        self.assertTrue(report.parity.tokens_bit_exact)
        self.assertLess(report.vram_delta_mb, 16.0)
        self.assertGreater(report.speedup_vs_unfused_eager_x, 20.0)
        self.assertGreater(report.launches_eliminated_per_tok, 1800)


if __name__ == "__main__":
    unittest.main()
