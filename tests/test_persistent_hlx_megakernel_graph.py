"""Wave 31B verification tests for `qwen_learning.persistent_hlx_megakernel_graph`.

Empirically proves on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. Strictly lazy `torch`/`triton` imports in a fresh subprocess, strict LF (`\\n`),
     and zero unregistered `HELIX_*` env tokens.
  2. Static Zero-Sync Multi-Layer Decode Graph (`ZeroSyncDecodeGraphRunner`):
     - Bit-exact (`max_abs_err < 1e-6`) logits & hybrid KV/DeltaNet cache states
       vs dynamic eager multi-layer decode across 32 autoregressive steps (both
       `torchscript` and `static_inplace` backends + KV ring wrap-around).
     - ZERO host-device synchronizations (`0` `.item()`/`.tolist()`/`.cpu()`/`.numpy()`)
       and ZERO dynamic allocations during replay (`ZeroSyncAuditGuard(strict=True)`),
       with 100% static buffer `data_ptr()` invariance.
     - Exact Wave 28A prefix-cache `seed_state` and Wave 29A `snapshot_state`/`restore_state`
       rollback determinism, custom `from_step_fn` contract, and CUDA Graph capture/replay mock.
     - Real measured CPU wall-clock dispatch speedup vs dynamic eager dispatch.
  3. Persistent Producer-Consumer Warp-Specialized Blackwell Megakernel Compiler:
     - Full Wave 25B `.hlx` + Wave 29D E-Graph superoptimization with formal numerical
       equivalence proof (`< 1e-5`), `HLXB` CRC32 round-trip, SMEM (`<= 228 KB` 5090 /
       `<= 164 KB` Spark), register budgets, `4 KB` BF16 DSMEM activation residency
       (`0 B` GDDR7 activation round-trips), formal `mbarrier` deadlock-freedom,
       valid Blackwell PTX 8.7 + runnable AST/`tl.int64`-safe Triton source.
     - Fail-closed negative controls for SMEM/register/grid overflow, injected barrier
       deadlocks, and malformed PTX/Triton.
  4. Launch-Tax & Blackwell Silicon Roofline Model (`estimate_megakernel_launch_savings`):
     - WDDM (`~45 us/launch`) vs Linux (`~8 us/launch`), `1,200 -> 1` launch collapse,
       activation HBM savings across 40 layers, and Wave 29A + Wave 29C compounding.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "persistent_hlx_megakernel_graph.py"
TEST_PATH = Path(__file__).resolve()


class TestHygieneAndLazyImports(unittest.TestCase):
    """Verify strictly lazy torch/triton imports, strict LF line endings, and env-token hygiene."""

    def test_lazy_imports_in_fresh_subprocess(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys\n"
            "import qwen_learning.persistent_hlx_megakernel_graph as m\n"
            "assert 'torch' not in sys.modules, 'torch eagerly imported on module load'\n"
            "assert 'triton' not in sys.modules, 'triton eagerly imported on module load'\n"
            "r5090 = m.estimate_megakernel_launch_savings(target='sm_120a')\n"
            "rspark = m.estimate_megakernel_launch_savings(target='sm_121a')\n"
            "assert r5090['baseline_launches_per_token'] == 1200\n"
            "assert rspark['megakernel_launches_per_token'] == 1\n"
            "comp = m.PersistentBlackwellMegakernelCompiler(m.MegakernelBlueprintConfig(target='sm_120a'))\n"
            "compiled = comp.compile(run_egraph_superopt=True, verify_superopt_equivalence=False, strict=True)\n"
            "assert compiled.validation.valid\n"
            "assert 'torch' not in sys.modules, 'torch imported during pure-Python compile/roofline'\n"
            "assert 'triton' not in sys.modules, 'triton imported during pure-Python compile/roofline'\n"
            "print('LAZY_SUBPROCESS_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("LAZY_SUBPROCESS_OK", proc.stdout)

    def test_strict_lf_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, msg=f"CR byte found in {path.name}; must be strict LF")
            self.assertTrue(raw.endswith(b"\n"), msg=f"{path.name} must end with LF")

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], msg=f"Unregistered uppercase env tokens found: {tokens}")


class TestZeroSyncDecodeGraphRunner(unittest.TestCase):
    """Empirical proof of bit-exact zero-sync multi-layer decode graph parity, audit, and speedup."""

    def test_32_step_bit_exact_logits_and_cache_states_both_backends(self) -> None:
        import torch
        from qwen_learning.persistent_hlx_megakernel_graph import (
            HybridQwen4StaticDecodeModel,
            ZeroSyncAuditGuard,
            ZeroSyncDecodeGraphConfig,
            ZeroSyncDecodeGraphRunner,
        )

        num_steps = 32
        for mode in ("torchscript", "static_inplace"):
            with self.subTest(compile_mode=mode):
                cfg = ZeroSyncDecodeGraphConfig(
                    num_layers=8,
                    hidden_size=64,
                    num_heads=4,
                    num_kv_heads=2,
                    head_dim=16,
                    num_experts=8,
                    top_k=2,
                    moe_intermediate_size=32,
                    vocab_size=256,
                    max_seq_len=64,
                    ring_window_size=64,
                    compile_mode=mode,
                    device="cpu",
                    dtype="float32",
                )
                model = HybridQwen4StaticDecodeModel(cfg, seed=1337)
                runner = ZeroSyncDecodeGraphRunner.from_hybrid_model(model, cfg)
                cap = runner.capture(warmup_steps=2)
                self.assertTrue(cap["captured"])
                self.assertTrue(cap["ptrs_invariant"])
                if mode == "torchscript":
                    self.assertEqual(cap["backend"], "cpu_torchscript_static")
                else:
                    self.assertEqual(cap["backend"], "cpu_static_inplace")

                seed_tok = torch.tensor([[11]], dtype=torch.int64)

                # Reference dynamic eager decode across 32 autoregressive steps
                eager_state = model.create_eager_state()
                cur_e = seed_tok.clone()
                eager_toks: list[int] = []
                eager_logits = []
                for _ in range(num_steps):
                    lg, nt = model.eager_decode_step(cur_e, eager_state)
                    eager_logits.append(lg.clone())
                    eager_toks.append(int(nt[0, 0].item()))
                    cur_e = nt

                # Audited single-step replay across 32 steps (0 syncs, 0 dynamic allocs!)
                runner.reset_state()
                cur_g = seed_tok.clone()
                graph_logits = []
                graph_tok_buf = torch.zeros((num_steps,), dtype=torch.int64)
                with ZeroSyncAuditGuard(
                    strict=True, tracked_buffers=runner.buffers.named_tensors()
                ) as step_audit:
                    for i in range(num_steps):
                        out = runner.step(cur_g)
                        graph_logits.append(out.logits.clone())
                        graph_tok_buf[i].copy_(out.next_token_id.view(()))
                        cur_g.copy_(out.next_token_id)

                self.assertTrue(step_audit.passed, msg=str(step_audit.to_dict()))
                self.assertEqual(step_audit.host_sync_calls, 0)
                self.assertEqual(step_audit.dynamic_alloc_calls, 0)
                self.assertTrue(step_audit.ptrs_invariant)
                self.assertEqual(graph_tok_buf.tolist(), eager_toks)

                max_logit_err = max(
                    float((gl - el).abs().max().item())
                    for gl, el in zip(graph_logits, eager_logits)
                )
                self.assertLess(max_logit_err, 1e-6)

                # Verify exact KV cache parity for ALL full-attention layers
                for slot in range(cfg.num_full_attn_layers):
                    ek = eager_state["kv_k"][slot]
                    ev = eager_state["kv_v"][slot]
                    gk = runner.buffers.kv_k_cache[slot, :, :, :num_steps, :]
                    gv = runner.buffers.kv_v_cache[slot, :, :, :num_steps, :]
                    self.assertLess(float((gk - ek).abs().max().item()), 1e-6)
                    self.assertLess(float((gv - ev).abs().max().item()), 1e-6)

                # Verify exact conv1d & recurrent state parity for ALL Gated-DeltaNet layers
                for slot in range(cfg.num_deltanet_layers):
                    ec = eager_state["dn_conv"][slot]
                    er = eager_state["dn_rec"][slot]
                    gc = runner.buffers.deltanet_conv_state[slot]
                    gr = runner.buffers.deltanet_recurrent_state[slot]
                    self.assertLess(float((gc - ec).abs().max().item()), 1e-6)
                    self.assertLess(float((gr - er).abs().max().item()), 1e-6)

                # Audited full-window replay across 32 steps
                runner.reset_state()
                win = runner.run_autoregressive_window(
                    seed_tok, num_steps=num_steps, audit=True, strict_audit=True
                )
                self.assertIsNotNone(win.audit_report)
                assert win.audit_report is not None
                self.assertTrue(win.audit_report.passed)
                self.assertEqual(win.audit_report.host_sync_calls, 0)
                self.assertEqual(win.audit_report.dynamic_alloc_calls, 0)
                self.assertEqual(win.ring_tokens.view(-1).tolist(), eager_toks)
                self.assertLess(float((win.final_logits - eager_logits[-1]).abs().max().item()), 1e-6)
                self.assertEqual(int(win.final_position.item()), num_steps)

    def test_kv_ring_wraparound_exact_parity(self) -> None:
        import torch
        from qwen_learning.persistent_hlx_megakernel_graph import (
            HybridQwen4StaticDecodeModel,
            ZeroSyncDecodeGraphConfig,
            ZeroSyncDecodeGraphRunner,
        )

        # Force KV ring wrap-around: max_seq_len=16, decode 24 steps
        cfg = ZeroSyncDecodeGraphConfig(
            num_layers=4,
            hidden_size=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            num_experts=6,
            top_k=2,
            moe_intermediate_size=16,
            vocab_size=128,
            max_seq_len=16,
            ring_window_size=32,
            compile_mode="torchscript",
        )
        model = HybridQwen4StaticDecodeModel(cfg, seed=77)
        runner = ZeroSyncDecodeGraphRunner.from_hybrid_model(model, cfg)
        runner.capture(warmup_steps=2)

        seed_tok = torch.tensor([[3]], dtype=torch.int64)
        es = model.create_eager_state()
        cur_e = seed_tok.clone()
        eager_toks = []
        last_e_logits = None
        for _ in range(24):
            last_e_logits, cur_e = model.eager_decode_step(cur_e, es)
            eager_toks.append(int(cur_e[0, 0].item()))

        runner.reset_state()
        win = runner.run_autoregressive_window(seed_tok, num_steps=24, audit=True, strict_audit=True)
        self.assertTrue(win.audit_report is not None and win.audit_report.passed)
        self.assertEqual(win.ring_tokens.view(-1).tolist(), eager_toks)
        self.assertLess(float((win.final_logits - last_e_logits).abs().max().item()), 1e-6)
        self.assertEqual(int(runner.buffers.kv_valid_len.item()), 16)
        self.assertEqual(int(runner.buffers.position.item()), 24)

    def test_prefix_seed_and_speculative_snapshot_rollback_exactness(self) -> None:
        import torch
        from qwen_learning.persistent_hlx_megakernel_graph import (
            HybridQwen4StaticDecodeModel,
            ZeroSyncDecodeGraphConfig,
            ZeroSyncDecodeGraphRunner,
        )

        cfg = ZeroSyncDecodeGraphConfig(
            num_layers=4,
            hidden_size=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            num_experts=6,
            top_k=2,
            moe_intermediate_size=16,
            vocab_size=128,
            max_seq_len=64,
            ring_window_size=32,
        )
        model = HybridQwen4StaticDecodeModel(cfg, seed=42)
        runner = ZeroSyncDecodeGraphRunner.from_hybrid_model(model, cfg)
        runner.capture(warmup_steps=2)

        # Prefix of 6 steps, then snapshot (simulates Wave 28A prefix restore + Wave 29A spec rollback)
        w_pref = runner.run_autoregressive_window(torch.tensor([[5]], dtype=torch.int64), num_steps=6)
        snap = runner.snapshot_state()
        next_seed = w_pref.ring_tokens[-1:].clone()

        # Run branch A (8 steps)
        w_a = runner.run_autoregressive_window(next_seed, num_steps=8, audit=True, strict_audit=True)
        toks_a = w_a.ring_tokens.clone()
        logits_a = w_a.final_logits.clone()

        # Restore snapshot strictly in-place and re-run -> 0.0 bit-exact identical!
        runner.restore_state(snap)
        self.assertTrue(runner.verify_pointer_invariance())
        w_b = runner.run_autoregressive_window(next_seed, num_steps=8, audit=True, strict_audit=True)
        self.assertEqual(w_b.ring_tokens.tolist(), toks_a.tolist())
        self.assertEqual(float((w_b.final_logits - logits_a).abs().max().item()), 0.0)

        # Seed a fresh runner from the snapshot tensors via seed_state() -> 0.0 bit-exact identical!
        runner2 = ZeroSyncDecodeGraphRunner.from_hybrid_model(model, cfg)
        runner2.capture(warmup_steps=2)
        runner2.seed_state(
            kv_k=snap.kv_k_cache[:, :, :, :6, :],
            kv_v=snap.kv_v_cache[:, :, :, :6, :],
            deltanet_conv=snap.deltanet_conv_state,
            deltanet_recurrent=snap.deltanet_recurrent_state,
            position=6,
        )
        w_c = runner2.run_autoregressive_window(next_seed, num_steps=8, audit=True, strict_audit=True)
        self.assertEqual(w_c.ring_tokens.tolist(), toks_a.tolist())
        self.assertEqual(float((w_c.final_logits - logits_a).abs().max().item()), 0.0)

    def test_zero_sync_audit_guard_catches_syncs_and_allocs_fail_closed(self) -> None:
        import torch
        from qwen_learning.persistent_hlx_megakernel_graph import (
            ZeroSyncAuditGuard,
            ZeroSyncViolationError,
        )

        buf = torch.zeros((4,), dtype=torch.float32)

        with self.assertRaises(ZeroSyncViolationError):
            with ZeroSyncAuditGuard(strict=True, tracked_buffers={"buf": buf}):
                _ = buf[0].item()

        with self.assertRaises(ZeroSyncViolationError):
            with ZeroSyncAuditGuard(strict=True, tracked_buffers={"buf": buf}):
                _ = buf.tolist()

        with self.assertRaises(ZeroSyncViolationError):
            with ZeroSyncAuditGuard(strict=True, tracked_buffers={"buf": buf}):
                _ = torch.empty((4,))

        with self.assertRaises(ZeroSyncViolationError):
            with ZeroSyncAuditGuard(strict=True, tracked_buffers={"buf": buf}):
                _ = torch.cat([buf, buf], dim=0)

        # Non-strict recording mode counts violations without throwing and restores cleanly
        with ZeroSyncAuditGuard(strict=False, tracked_buffers={"buf": buf}) as rep:
            _ = buf[0].item()
            _ = torch.zeros((2,))
        self.assertFalse(rep.passed)
        self.assertEqual(rep.host_sync_calls, 1)
        self.assertEqual(rep.dynamic_alloc_calls, 1)
        # Ensure Tensor.item and torch.zeros are cleanly restored after exit
        self.assertEqual(buf[0].item(), 0.0)
        self.assertEqual(tuple(torch.zeros((2,)).shape), (2,))

    def test_runtime_contract_custom_step_fn_and_cuda_graph_mock(self) -> None:
        import torch
        from qwen_learning.persistent_hlx_megakernel_graph import (
            ZeroSyncDecodeGraphConfig,
            ZeroSyncDecodeGraphRunner,
            ZeroSyncStaticBuffers,
        )

        contract = ZeroSyncDecodeGraphRunner.describe_runtime_contract()
        self.assertEqual(contract["runner_class"], "ZeroSyncDecodeGraphRunner")
        self.assertIn("kv_k_cache", contract["static_state_buffers"])
        self.assertIn("deltanet_recurrent_state", contract["static_state_buffers"])

        cfg = ZeroSyncDecodeGraphConfig(num_layers=2, hidden_size=16, num_heads=2, num_kv_heads=1, head_dim=8)

        def _custom_step(bufs: ZeroSyncStaticBuffers) -> None:
            bufs.logits_buf.zero_()
            bufs.next_token_buf.copy_(bufs.token_id).add_(1).remainder_(cfg.vocab_size)
            bufs.position.add_(bufs.one_i64)

        runner = ZeroSyncDecodeGraphRunner.from_step_fn(cfg, _custom_step)
        with self.assertRaises(RuntimeError):
            runner.step(torch.tensor([[1]], dtype=torch.int64))

        runner.capture(warmup_steps=2)
        out = runner.step(torch.tensor([[5]], dtype=torch.int64))
        self.assertEqual(int(out.next_token_id.item()), 6)
        tel = runner.telemetry()
        self.assertTrue(tel["captured"])
        self.assertEqual(tel["graph_replays"], 1)
        self.assertTrue(tel["ptrs_invariant"])

        # Fail-closed when requesting cuda_graph on CPU
        cfg_cuda_fail = ZeroSyncDecodeGraphConfig(
            num_layers=2, hidden_size=16, num_heads=2, num_kv_heads=1, head_dim=8, compile_mode="cuda_graph"
        )
        r_fail = ZeroSyncDecodeGraphRunner.from_step_fn(cfg_cuda_fail, _custom_step)
        with self.assertRaises(RuntimeError):
            r_fail.capture()

        # Verify real torch.cuda.CUDAGraph capture & replay plumbing via clean mock (0 real GPU VRAM!)
        replay_count = {"n": 0}
        captured_fn: dict[str, object] = {}

        class _FakeStream:
            def __init__(self, device=None) -> None:
                self.device = device

            def wait_stream(self, other) -> None:
                pass

        class _FakeCUDAGraph:
            def replay(self) -> None:
                replay_count["n"] += 1
                _custom_step(r_mock.buffers)

        @contextmanager
        def _fake_stream_ctx(_s):
            yield

        @contextmanager
        def _fake_graph_ctx(g, pool=None):
            captured_fn["graph"] = g
            yield

        cfg_mock = ZeroSyncDecodeGraphConfig(
            num_layers=2, hidden_size=16, num_heads=2, num_kv_heads=1, head_dim=8, compile_mode="auto", device="cpu"
        )
        r_mock = ZeroSyncDecodeGraphRunner.from_step_fn(cfg_mock, _custom_step)

        fake_dev = mock.MagicMock()
        fake_dev.type = "cuda"
        with (
            mock.patch.object(torch, "device", return_value=fake_dev),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "Stream", _FakeStream),
            mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
            mock.patch.object(torch.cuda, "stream", _fake_stream_ctx),
            mock.patch.object(torch.cuda, "CUDAGraph", _FakeCUDAGraph),
            mock.patch.object(torch.cuda, "graph_pool_handle", return_value="pool-0"),
            mock.patch.object(torch.cuda, "graph", _fake_graph_ctx),
        ):
            info = r_mock.capture(warmup_steps=2)
            self.assertEqual(info["backend"], "cuda_graph")
            self.assertTrue(info["captured"])
            res = r_mock.step(torch.tensor([[10]], dtype=torch.int64))
            self.assertEqual(replay_count["n"], 1)
            self.assertEqual(int(res.next_token_id.item()), 11)

    def test_real_measured_cpu_wall_clock_dispatch_speedup(self) -> None:
        from qwen_learning.persistent_hlx_megakernel_graph import benchmark_zero_sync_static_vs_eager

        bench = benchmark_zero_sync_static_vs_eager(
            num_layers=16,
            hidden_size=64,
            num_heads=4,
            num_kv_heads=2,
            num_experts=16,
            top_k=4,
            moe_intermediate_size=32,
            vocab_size=256,
            num_steps=32,
            timed_repeats=3,
            seed=2026,
        )
        self.assertTrue(bench["tokens_exact_match"])
        self.assertLess(bench["max_logit_abs_err"], 1e-6)
        self.assertLess(bench["window_final_logit_abs_err"], 1e-6)
        self.assertLess(bench["max_kv_k_abs_err"], 1e-6)
        self.assertLess(bench["max_kv_v_abs_err"], 1e-6)
        self.assertLess(bench["max_deltanet_conv_abs_err"], 1e-6)
        self.assertLess(bench["max_deltanet_recurrent_abs_err"], 1e-6)
        self.assertTrue(bench["step_audit"]["passed"])
        self.assertTrue(bench["window_audit"]["passed"])
        self.assertEqual(bench["window_audit"]["host_sync_calls"], 0)
        self.assertEqual(bench["window_audit"]["dynamic_alloc_calls"], 0)
        self.assertGreater(
            bench["cpu_dispatch_speedup_x"],
            1.25,
            msg=f"Expected fused static-buffer replay speedup > 1.25x, got {bench}",
        )


class TestPersistentBlackwellMegakernelCompiler(unittest.TestCase):
    """Verify `.hlx` + E-Graph superopt, SMEM/reg budgets, barrier deadlock-freedom, PTX 8.7 & Triton."""

    def test_compile_and_verify_rtx5090_and_dgx_spark_with_equivalence_proof(self) -> None:
        import torch
        from qwen_learning.blackwell_ptx_microkernels import validate_ptx_snippet
        from qwen_learning.persistent_hlx_megakernel_graph import (
            MegakernelBlueprintConfig,
            PersistentBlackwellMegakernelCompiler,
        )

        smem_limits = {"sm_120a": 228 * 1024, "sm_121a": 164 * 1024}
        for tgt, limit_b in smem_limits.items():
            with self.subTest(target=tgt):
                cfg = MegakernelBlueprintConfig(target=tgt)
                comp = PersistentBlackwellMegakernelCompiler(cfg)
                compiled = comp.compile(
                    run_egraph_superopt=True,
                    verify_superopt_equivalence=(tgt == "sm_120a"),
                    strict=True,
                )
                val = compiled.validation
                self.assertTrue(val.valid, msg=str(val.errors))
                self.assertTrue(val.cooperative_grid_safe)
                self.assertLessEqual(val.smem.total_smem_bytes, limit_b)
                self.assertTrue(val.smem.fits_smem_budget)
                self.assertTrue(val.registers.fits_register_budget)
                self.assertLessEqual(val.registers.total_regs_per_cta, 65_536)
                self.assertEqual(val.activation_vector_bytes, 4096)  # 2048-dim BF16 = 4 KB
                self.assertEqual(val.gddr7_activation_roundtrip_bytes, 0)
                self.assertTrue(val.barriers.deadlock_free)
                self.assertEqual(val.barriers.tma_prefetches_issued, 40)
                self.assertEqual(val.barriers.tma_prefetches_consumed, 40)
                self.assertTrue(val.barriers.final_tokens_conserved)
                self.assertTrue(compiled.hlxb_roundtrip_exact)
                self.assertLess(len(compiled.hlx_optimized.nodes), len(compiled.hlx_original.nodes))

                # Wave 19B PTX 8.7 cross-validation
                base_ptx = validate_ptx_snippet(compiled.ptx_source, require_zero_smem=False, strict=True)
                self.assertTrue(base_ptx["valid"])
                self.assertEqual(base_ptx["target"], tgt)
                self.assertGreaterEqual(base_ptx["lop3_instructions"], 2)
                self.assertGreaterEqual(base_ptx["prmt_instructions"], 1)
                self.assertGreaterEqual(base_ptx["mul_f16x2_instructions"], 1)
                self.assertGreaterEqual(base_ptx["shfl_sync_instructions"], 1)
                self.assertTrue(val.ptx_validation["valid"])
                self.assertTrue(val.triton_validation["valid"])

                if tgt == "sm_120a":
                    assert compiled.superopt_result is not None
                    assert compiled.superopt_result.equivalence_proof is not None
                    self.assertTrue(compiled.superopt_result.equivalence_proof.sound)
                    self.assertLess(compiled.superopt_result.equivalence_proof.max_abs_err_fp32, 1e-5)

                    # Execute the pure-PyTorch reference entrypoint emitted inside triton_source
                    ns: dict[str, object] = {}
                    exec(compile(compiled.triton_source, "<megakernel_triton>", "exec"), ns)
                    ref_fn = ns["run_persistent_megakernel_reference"]
                    assert callable(ref_fn)
                    h_in = torch.randn((1, 64), dtype=torch.bfloat16)
                    nw = torch.zeros((4, 64), dtype=torch.bfloat16)
                    sgn = torch.ones((4, 64), dtype=torch.bfloat16)
                    sc = torch.ones((4, 64), dtype=torch.bfloat16)
                    h_out = ref_fn(h_in, nw, sgn, sc, num_layers=4, block_n=64)
                    self.assertEqual(tuple(h_out.shape), (1, 64))
                    self.assertTrue(bool(torch.isfinite(h_out).all().item()))

    def test_fail_closed_resource_deadlock_and_syntax_negative_controls(self) -> None:
        from qwen_learning.persistent_hlx_megakernel_graph import (
            MegakernelBlueprintConfig,
            MegakernelDeadlockError,
            MegakernelError,
            MegakernelResourceError,
            PersistentBlackwellMegakernelCompiler,
            validate_megakernel_ptx,
            validate_megakernel_schedule,
            validate_megakernel_triton_source,
            verify_producer_consumer_barriers,
        )

        # 1. SMEM overflow (> 228 KB on 5090 and > 164 KB on Spark)
        with self.assertRaises(MegakernelResourceError):
            cfg_oom_5090 = MegakernelBlueprintConfig(
                target="sm_120a", pipeline_stages=3, weight_tile_bytes_per_stage=96 * 1024
            )
            PersistentBlackwellMegakernelCompiler(cfg_oom_5090).compile(
                run_egraph_superopt=False, strict=True
            )

        with self.assertRaises(MegakernelResourceError):
            cfg_oom_spark = MegakernelBlueprintConfig(
                target="sm_121a", pipeline_stages=3, weight_tile_bytes_per_stage=64 * 1024
            )
            PersistentBlackwellMegakernelCompiler(cfg_oom_spark).compile(
                run_egraph_superopt=False, strict=True
            )

        # 2. Register file overflow (> 65,536 regs/SM and > 255 regs/thread)
        with self.assertRaises(MegakernelResourceError):
            cfg_reg = MegakernelBlueprintConfig(
                target="sm_120a", producer_warps=4, consumer_warps=12, consumer_regs_per_thread=200
            )
            PersistentBlackwellMegakernelCompiler(cfg_reg).compile(
                run_egraph_superopt=False, strict=True
            )

        with self.assertRaises(MegakernelResourceError):
            cfg_reg_max = MegakernelBlueprintConfig(
                target="sm_120a", consumer_regs_per_thread=264
            )
            PersistentBlackwellMegakernelCompiler(cfg_reg_max).compile(
                run_egraph_superopt=False, strict=True
            )

        # 3. Cooperative grid oversubscription (> sm_count) => deadlock risk
        with self.assertRaises(MegakernelResourceError):
            cfg_grid = MegakernelBlueprintConfig(target="sm_121a", grid_ctas=64)
            PersistentBlackwellMegakernelCompiler(cfg_grid).compile(
                run_egraph_superopt=False, strict=True
            )

        # 4. Producer/Consumer mbarrier deadlock detection across all fault classes
        good_cfg = MegakernelBlueprintConfig(target="sm_120a")
        good_comp = PersistentBlackwellMegakernelCompiler(good_cfg).compile(
            run_egraph_superopt=False, strict=True
        )
        for fault in (
            "swapped_wait_arrive",
            "missing_producer_arrive",
            "mismatched_tx_bytes",
            "single_stage_starvation",
        ):
            with self.subTest(fault=fault):
                brep = verify_producer_consumer_barriers(good_cfg, inject_fault=fault)
                self.assertFalse(brep.deadlock_free)
                self.assertTrue(len(brep.errors) >= 1)
                with self.assertRaises(MegakernelDeadlockError):
                    validate_megakernel_schedule(
                        good_cfg,
                        ptx_source=good_comp.ptx_source,
                        triton_source=good_comp.triton_source,
                        inject_fault=fault,
                        strict=True,
                    )

        # 5. Single-stage pipeline on 40 layers fails deadlock/overlap check
        with self.assertRaises(MegakernelDeadlockError):
            cfg_1s = MegakernelBlueprintConfig(target="sm_120a", pipeline_stages=1)
            PersistentBlackwellMegakernelCompiler(cfg_1s).compile(
                run_egraph_superopt=False, strict=True
            )

        # 6. Malformed PTX (forbidden .ftz) and broken Triton source fail closed
        bad_ptx = good_comp.ptx_source.replace("mul.rn.f16x2", "mul.rn.ftz.f16x2")
        with self.assertRaises(MegakernelError):
            validate_megakernel_ptx(bad_ptx, expected_target="sm_120a", strict=True)

        with self.assertRaises(MegakernelError):
            validate_megakernel_triton_source("def broken(:", strict=True)


class TestBlackwellLaunchTaxRoofline(unittest.TestCase):
    """Verify first-principles WDDM vs Linux launch-tax & Wave 29A/29C compounding roofline."""

    def test_wddm_vs_linux_and_wave29_compounding_both_blackwell_targets(self) -> None:
        from qwen_learning.persistent_hlx_megakernel_graph import estimate_megakernel_launch_savings

        for tgt in ("sm_120a", "sm_121a"):
            with self.subTest(target=tgt):
                rep = estimate_megakernel_launch_savings(target=tgt)
                self.assertEqual(rep["baseline_launches_per_token"], 1200)
                self.assertEqual(rep["megakernel_launches_per_token"], 1)
                self.assertEqual(rep["launch_count_reduction_x"], 1200.0)
                self.assertEqual(rep["activation_vector_bytes"], 4096)
                self.assertGreater(rep["activation_hbm_saved_pct"], 99.9)
                self.assertAlmostEqual(rep["wddm_vs_linux_launch_tax_ratio_x"], 45.0 / 8.0, places=2)

                wddm = rep["windows_wddm"]
                linux = rep["linux_native"]
                # WDDM host launch+sync tax lands squarely in the real 50-70 ms/tok regime!
                self.assertAlmostEqual(wddm["baseline_eager"]["launch_tax_ms"], 54.0, places=3)
                self.assertGreaterEqual(wddm["baseline_eager"]["total_host_tax_ms"], 50.0)
                self.assertLessEqual(wddm["baseline_eager"]["total_host_tax_ms"], 70.0)
                self.assertAlmostEqual(linux["baseline_eager"]["launch_tax_ms"], 9.6, places=3)

                for os_rep in (wddm, linux):
                    self.assertGreater(os_rep["zero_sync_cuda_graph"]["launch_tax_reduction_pct"], 99.9)
                    ms_eager = os_rep["baseline_eager"]["total_ms_per_tok"]
                    ms_graph = os_rep["zero_sync_cuda_graph"]["total_ms_per_tok"]
                    ms_mega = os_rep["persistent_hlx_megakernel"]["total_ms_per_tok"]
                    ms_29c = os_rep["compound_wave31b_wave29c"]["total_ms_per_tok"]
                    ms_all = os_rep["compound_wave31b_wave29a_wave29c"]["total_ms_per_tok"]
                    self.assertGreater(ms_eager, ms_graph)
                    self.assertGreater(ms_graph, ms_mega)
                    self.assertGreater(ms_mega, ms_29c)
                    self.assertGreater(ms_29c, ms_all)

                # RTX 5090 WDDM speedup should exceed 10x from graph alone & 20x from persistent megakernel
                if tgt == "sm_120a":
                    self.assertGreater(wddm["zero_sync_cuda_graph"]["speedup_vs_eager_x"], 10.0)
                    self.assertGreater(wddm["persistent_hlx_megakernel"]["speedup_vs_eager_x"], 20.0)

    def test_roofline_fail_closed_invalid_inputs(self) -> None:
        from qwen_learning.persistent_hlx_megakernel_graph import (
            MegakernelError,
            estimate_megakernel_launch_savings,
        )

        with self.assertRaises(MegakernelError):
            estimate_megakernel_launch_savings(target="sm_90")
        with self.assertRaises(ValueError):
            estimate_megakernel_launch_savings(wddm_launch_us=-1.0)
        with self.assertRaises(ValueError):
            estimate_megakernel_launch_savings(wave29a_accepted_tokens_per_step=0.5)
        with self.assertRaises(ValueError):
            estimate_megakernel_launch_savings(wave29c_mean_active_k=12.0, top_k=8)
        with self.assertRaises(ValueError):
            estimate_megakernel_launch_savings(wddm_launch_us=float("nan"))


if __name__ == "__main__":
    unittest.main()
