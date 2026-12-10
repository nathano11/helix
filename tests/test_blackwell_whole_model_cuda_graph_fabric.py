"""Wave 41A Proof Tests: Monolithic 40-Layer Zero-Recapture `CUDAGraph` Decode &
Speculative Tree-Verify Fabric (`sm_120a` + `sm_121a`, CPU + Live RTX 5090 `< 12 MB` VRAM).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import torch

from qwen_learning.blackwell_whole_model_cuda_graph_fabric import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_PARITY_TOL,
    DEFAULT_VRAM_BUDGET_BYTES,
    HARDWARE_PROFILES,
    MAX_SUPPORTED_SEQ_LEN,
    PROFILE_CPU_FALLBACK,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_DELTANET_LAYERS,
    QWEN4_FULL_ATTN_LAYERS,
    QWEN4_NUM_LAYERS,
    SUPPORTED_TOKEN_BUCKETS,
    WHOLE_MODEL_GRAPH_CUBIN_KERNELS,
    BlackwellCubinAssembler,
    CompactQwen4Config,
    WholeModelCudaGraphFabric,
    WholeModelGraphAddressDriftError,
    WholeModelGraphBucketError,
    WholeModelIndirectionCubinEngine,
    WholeModelStaticBuffers,
    build_compact_qwen4_whole_model,
    build_rope_half_tables,
    emit_advance_pos_ptx,
    emit_build_kv_mask_ptx,
    emit_kv_scatter_pos_ptx,
    emit_rope_pos_ptx,
    resolve_hardware_profile,
)
from qwen_learning.hlx_blackwell_cubin_engine import (
    EM_CUDA,
    discover_ptxas,
    is_cuda_visible_env_enabled,
)
from qwen_learning.settings import REGISTRY as SETTINGS_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "qwen_learning" / "blackwell_whole_model_cuda_graph_fabric.py"
TEST_PATH = Path(__file__).resolve()
_ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _cuda_test_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _ptxas_available_for(arch: str) -> bool:
    return discover_ptxas(arch=arch) is not None


def _build_branching_tree_metadata(m: int) -> tuple[list[int], list[list[int]], list[int]]:
    """Build a realistic branching speculative tree (root + 2-way/3-way children) of size `m`."""
    if m == 4:
        # 0 -> 1 -> 3, and 0 -> 2 (two branches!)
        parents = [-1, 0, 0, 1]
    elif m == 8:
        # Root 0 -> children (1, 2); 1 -> (3, 4); 2 -> (5, 6); 3 -> (7)
        parents = [-1, 0, 0, 1, 1, 2, 2, 3]
    elif m == 16:
        parents = [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 7, 8, 10]
    else:
        parents = [-1] + [i - 1 for i in range(1, m)]

    depths: list[int] = []
    for i, p in enumerate(parents):
        depths.append(0 if p < 0 else depths[p] + 1)

    mask = [[0] * m for _ in range(m)]
    for i in range(m):
        cur = i
        while cur >= 0:
            mask[i][cur] = 1
            cur = parents[cur]
    return parents, mask, depths


def _root_to_node_path(parents: list[int], node_idx: int) -> list[int]:
    path: list[int] = []
    cur = int(node_idx)
    while cur >= 0:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path


# =============================================================================
# 1. Hygiene, Lazy-Import, LF, & Hardware Profile Tests (CPU-Safe)
# =============================================================================
class HygieneAndProfileTests(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import json, sys; "
            "import qwen_learning.blackwell_whole_model_cuda_graph_fabric as mod; "
            "print(json.dumps({k: (k in sys.modules) for k in ('torch', 'triton', 'transformers')}))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        res = proc.stdout.strip().splitlines()[-1]
        self.assertEqual(res, '{"torch": false, "triton": false, "transformers": false}')

    def test_strict_lf_trailing_newline_and_zero_unregistered_helix_tokens(self) -> None:
        registered = {entry["env"] for entry in SETTINGS_REGISTRY}
        for path in (MOD_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
        mod_text = MOD_PATH.read_text(encoding="utf-8")
        tokens = set(_ENV_TOKEN_RE.findall(mod_text))
        unregistered = sorted(t for t in tokens if t not in registered)
        self.assertEqual(unregistered, [], f"Unregistered env tokens: {unregistered}")

    def test_hardware_profiles_rtx5090_spark_and_cpu(self) -> None:
        p5090 = resolve_hardware_profile(PROFILE_RTX5090)
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.wddm_multi_step_batch, 8)
        self.assertFalse(p5090.unified_memory_zero_copy)
        self.assertEqual(p5090.buckets, SUPPORTED_TOKEN_BUCKETS)

        pspark = resolve_hardware_profile("spark-gb10-max-speed")
        self.assertEqual(pspark.name, PROFILE_DGX_SPARK)
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.wddm_multi_step_batch, 4)
        self.assertTrue(pspark.unified_memory_zero_copy)

        pcpu = resolve_hardware_profile(None, cuda_available=False)
        self.assertEqual(pcpu.name, PROFILE_CPU_FALLBACK)
        self.assertEqual(resolve_hardware_profile("sm_120a").name, PROFILE_RTX5090)
        self.assertEqual(resolve_hardware_profile("sm_121a").name, PROFILE_DGX_SPARK)
        self.assertEqual(set(HARDWARE_PROFILES), {PROFILE_RTX5090, PROFILE_DGX_SPARK, PROFILE_CPU_FALLBACK})

        with self.assertRaises(ValueError):
            resolve_hardware_profile("unknown_gpu_profile_xyz")


# =============================================================================
# 2. PTX Source & Real `ptxas` Zero-Spill `.cubin` Assembly (`sm_120a` + `sm_121a`)
# =============================================================================
class PTXCubinAssemblyTests(unittest.TestCase):
    def test_ptx_emitters_valid_for_both_sm120a_and_sm121a(self) -> None:
        for arch, expected_ver in ((ARCH_RTX5090, ".version 8.7"), (ARCH_DGX_SPARK, ".version 8.8")):
            p1 = emit_advance_pos_ptx(arch)
            p2 = emit_build_kv_mask_ptx(arch)
            p3 = emit_kv_scatter_pos_ptx(arch)
            p4 = emit_rope_pos_ptx(arch)
            for name, src in zip(WHOLE_MODEL_GRAPH_CUBIN_KERNELS, (p1, p2, p3, p4)):
                self.assertIn(expected_ver, src)
                self.assertIn(f".target {arch}", src)
                self.assertIn(f".visible .entry {name}", src)

    def test_real_ptxas_zero_spill_cubins_both_blackwell_archs(self) -> None:
        if not (_ptxas_available_for(ARCH_RTX5090) and _ptxas_available_for(ARCH_DGX_SPARK)):
            self.skipTest("ptxas supporting sm_120a/sm_121a not available in this Python env")
        assembler = BlackwellCubinAssembler(default_arch=ARCH_RTX5090)
        eng = WholeModelIndirectionCubinEngine(arch=ARCH_RTX5090, assembler=assembler)
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            arts = eng.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
            self.assertEqual(set(arts.keys()), set(WHOLE_MODEL_GRAPH_CUBIN_KERNELS))
            for kname, art in arts.items():
                with self.subTest(arch=arch, kernel=kname):
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertGreater(art.cubin_size_bytes, 128)
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertTrue(art.stats.zero_spill)
        self.assertTrue(eng.zero_spill_verified())
        eng.close()


# =============================================================================
# 3. Device Indirection, `1 -> 10B` Horizon, & Address-Drift Fail-Closed (CPU)
# =============================================================================
class IndirectionAndDriftTests(unittest.TestCase):
    def test_static_buffers_and_fail_closed_address_drift_detection(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=4, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=32, device="cpu"
        )
        fabric = WholeModelCudaGraphFabric(model, buckets=(1, 4), device="cpu")
        bufs = fabric.buffers
        self.assertEqual(tuple(bufs.pos_idx_gpu.shape), (1,))
        self.assertEqual(bufs.pos_idx_gpu.dtype, torch.int32)
        self.assertEqual(tuple(bufs.kv_len_gpu.shape), (1,))
        self.assertEqual(bufs.kv_len_gpu.dtype, torch.int32)
        self.assertEqual(tuple(bufs.logical_pos_i64_gpu.shape), (1,))
        self.assertEqual(bufs.logical_pos_i64_gpu.dtype, torch.int64)
        self.assertEqual(bufs.token_in_buf.shape[0], 4)
        self.assertEqual(bufs.hidden_ping.shape, (1, 4, 16))
        self.assertEqual(bufs.hidden_pong.shape, (1, 4, 16))
        self.assertEqual(bufs.logits_out_buf.shape, (4, 64))
        self.assertEqual(bufs.sampled_id_gpu.shape, (4,))

        fabric.capture_bucket(1)
        self.assertTrue(fabric.verify_address_invariance(bucket_m=1, raise_on_drift=True))

        # Force pointer drift by replacing pos_idx_gpu with a freshly allocated clone
        fabric.buffers.pos_idx_gpu = fabric.buffers.pos_idx_gpu.clone()
        with self.assertRaises(WholeModelGraphAddressDriftError) as ctx:
            fabric.decode_step(3, use_graph=True)
        self.assertIn("pos_idx_gpu", ctx.exception.drifted_buffers)
        self.assertGreaterEqual(fabric.telemetry()["address_drift_events"], 1)
        fabric.close()

    def test_zero_recapture_128_steps_and_10b_horizon_cpu(self) -> None:
        # 4-layer hybrid (3 DN + 1 FA) on CPU for fast deterministic 136-step + 10B proof
        model = build_compact_qwen4_whole_model(
            num_layers=4, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=64, device="cpu", seed=77
        )
        fabric = WholeModelCudaGraphFabric(
            model, buckets=(1, 4, 8, 16), advance_mode="cubin", device="cpu"
        )
        report = fabric.verify_zero_recapture_parity(num_steps=132, tol=DEFAULT_PARITY_TOL)
        self.assertTrue(report.passed, f"CPU parity failed: {report}")
        self.assertEqual(report.captures_total, 1)
        self.assertEqual(report.recaptures, 0)
        self.assertLessEqual(report.max_abs_err, DEFAULT_PARITY_TOL)
        self.assertEqual(report.replay_diff, 0.0)
        self.assertTrue(report.exact_token_match)
        self.assertTrue(report.address_invariant)
        self.assertEqual(report.final_kv_len, 64)  # Clamped cleanly at max_kv_len=64!

        # Jump all the way to seq_len = 10B (10,000,000,000) and advance 16 steps with ZERO recapture!
        fabric.set_position_async(MAX_SUPPORTED_SEQ_LEN, kv_len=64)
        self.assertEqual(int(fabric.buffers.logical_pos_i64_gpu.item()), MAX_SUPPORTED_SEQ_LEN)
        self.assertEqual(int(fabric.buffers.kv_len_gpu.item()), 64)
        self.assertEqual(int(fabric.buffers.pos_idx_gpu.item()), MAX_SUPPORTED_SEQ_LEN % 64)
        for i in range(16):
            out = fabric.decode_step((i * 7) % 64, use_graph=True)
            self.assertTrue(torch.isfinite(out.logits).all())
            self.assertEqual(out.captures_total, 1)
            self.assertEqual(out.recaptures, 0)
        self.assertEqual(int(fabric.buffers.logical_pos_i64_gpu.item()), MAX_SUPPORTED_SEQ_LEN + 15)
        self.assertEqual(int(fabric.buffers.kv_len_gpu.item()), 64)
        fabric.close()

    def test_async_copy_advance_mode_and_dynamic_delta_cpu(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=4, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=32, device="cpu", seed=99
        )
        fabric = WholeModelCudaGraphFabric(
            model, buckets=(1, 4), advance_mode="async_copy", device="cpu"
        )
        fabric.capture_bucket(1)
        fabric.reset_sequence(start_pos=0)
        for i in range(12):
            out = fabric.decode_step(i % 64, use_graph=True)
            self.assertEqual(out.pos_used, i)
            self.assertEqual(out.kv_len_used, i)
        self.assertGreaterEqual(fabric.telemetry()["advance_async_copies"], 12)

        # Dynamic delta via device int32 scalar
        delta_buf = torch.tensor([5], dtype=torch.int32)
        fabric.advance_position(delta=0, dynamic_delta_gpu=delta_buf)
        self.assertEqual(int(fabric.buffers.pos_idx_gpu.item()), 16)
        self.assertEqual(int(fabric.buffers.kv_len_gpu.item()), 16)
        fabric.close()


# =============================================================================
# 4. Bucketed Tree-Verify (`M in {1, 4, 8, 16}`), Multi-Step WDDM & Commit (CPU)
# =============================================================================
class BucketedTreeVerifyTests(unittest.TestCase):
    def test_bucket_selection_and_validation(self) -> None:
        fabric = WholeModelCudaGraphFabric(
            hidden_size=16, vocab_size=32, max_kv_len=32, buckets=(1, 4, 8, 16), device="cpu"
        )
        self.assertEqual(fabric.select_bucket(1), 1)
        self.assertEqual(fabric.select_bucket(2), 4)
        self.assertEqual(fabric.select_bucket(4), 4)
        self.assertEqual(fabric.select_bucket(5), 8)
        self.assertEqual(fabric.select_bucket(8), 8)
        self.assertEqual(fabric.select_bucket(9), 16)
        self.assertEqual(fabric.select_bucket(16), 16)
        with self.assertRaises(WholeModelGraphBucketError):
            fabric.select_bucket(0)
        with self.assertRaises(WholeModelGraphBucketError):
            fabric.select_bucket(17)
        with self.assertRaises(WholeModelGraphBucketError):
            WholeModelStaticBuffers(hidden_size=16, vocab_size=32, buckets=(1, 3))
        fabric.close()

    def test_branching_speculative_tree_verify_matches_sequential_decode_and_commit(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=8, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=64, device="cpu", seed=123
        )
        fabric = WholeModelCudaGraphFabric(model, buckets=(1, 4, 8, 16), device="cpu")
        fabric.capture_all_buckets()
        self.assertEqual(fabric.telemetry()["captures_total"], 4)
        self.assertEqual(fabric.telemetry()["recaptures"], 0)

        # Build a 5-token prefix first
        prefix_tokens = [4, 17, 29, 8, 51]
        fabric.reset_sequence(start_pos=0)
        for tok in prefix_tokens:
            fabric.decode_step(tok, use_graph=True)
        # Flush pending advance so prefix state sits cleanly at pos=5, kv_len=5
        fabric.advance_position(delta=1)
        prefix_snap = model.snapshot_mutable_state_cpu()

        for m in (4, 8, 16):
            with self.subTest(bucket_m=m):
                parents, mask, depths = _build_branching_tree_metadata(m)
                tree_tokens = [(11 + 13 * i) % 64 for i in range(m)]

                # Run ONE monolithic tree-verify step
                model.restore_mutable_state(prefix_snap)
                fabric.set_position_async(len(prefix_tokens), len(prefix_tokens))
                tree_out = fabric.tree_verify_step(
                    tree_tokens,
                    tree_mask=mask,
                    parent_idx=parents,
                    depths=depths,
                    bucket_m=m,
                    use_graph=True,
                )
                self.assertEqual(tree_out.bucket_m, m)
                self.assertEqual(tree_out.recaptures, 0)

                # Verify EVERY node in the branching tree against pure sequential M=1 decode!
                for node_i in range(m):
                    path = _root_to_node_path(parents, node_i)
                    model.restore_mutable_state(prefix_snap)
                    fabric.set_position_async(len(prefix_tokens), len(prefix_tokens))
                    seq_out = None
                    for node_p in path:
                        seq_out = fabric.decode_step(tree_tokens[node_p], use_graph=True)
                    err = float((tree_out.logits[node_i] - seq_out.logits[0]).abs().max().item())
                    self.assertLessEqual(err, DEFAULT_PARITY_TOL, f"Tree M={m} node={node_i} err={err}")
                    self.assertEqual(tree_out.sampled_ids[node_i], seq_out.sampled_ids[0])

                # Verify commit_tree_accept on the deepest branch matches exact sequential continuation!
                deepest_node = max(range(m), key=lambda idx: depths[idx])
                win_path = _root_to_node_path(parents, deepest_node)
                follow_tok = 42

                # Path A: tree verify -> commit_tree_accept -> decode(follow_tok)
                model.restore_mutable_state(prefix_snap)
                fabric.set_position_async(len(prefix_tokens), len(prefix_tokens))
                fabric.tree_verify_step(
                    tree_tokens, tree_mask=mask, parent_idx=parents, depths=depths, bucket_m=m, use_graph=True
                )
                committed = fabric.commit_tree_accept(win_path)
                self.assertEqual(committed, len(win_path))
                after_commit = fabric.decode_step(follow_tok, use_graph=True)

                # Path B: pure sequential M=1 decode along win_path + follow_tok
                model.restore_mutable_state(prefix_snap)
                fabric.set_position_async(len(prefix_tokens), len(prefix_tokens))
                for node_p in win_path:
                    fabric.decode_step(tree_tokens[node_p], use_graph=True)
                after_seq = fabric.decode_step(follow_tok, use_graph=True)

                commit_err = float((after_commit.logits - after_seq.logits).abs().max().item())
                self.assertLessEqual(commit_err, DEFAULT_PARITY_TOL)
                self.assertEqual(after_commit.sampled_ids, after_seq.sampled_ids)
        fabric.close()

    def test_wddm_multi_step_replay_bit_identical_to_single_step_cpu(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=4, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=64, device="cpu", seed=321
        )
        fabric = WholeModelCudaGraphFabric(model, buckets=(1, 4), advance_mode="cubin", device="cpu")
        fabric.capture_bucket(1)

        # Single-step autoregressive reference (13 steps — intentionally non-divisible by batch=4!)
        fabric.reset_sequence(start_pos=0)
        cur_tok = 9
        ref_tokens: list[int] = []
        for _ in range(13):
            out = fabric.decode_step(cur_tok, use_graph=True)
            cur_tok = int(out.sampled_ids[0])
            ref_tokens.append(cur_tok)

        # Multi-step WDDM batched replay
        fabric.reset_sequence(start_pos=0)
        ms = fabric.decode_multi_step(9, num_steps=13, batch_size=4, use_graph=True)
        self.assertEqual(list(ms.tokens), ref_tokens)
        self.assertEqual(ms.wddm_batches, 4)
        self.assertEqual(ms.host_syncs, 4)
        self.assertEqual(ms.host_syncs_saved, 9)
        self.assertEqual(ms.captures_total, 1)
        self.assertEqual(ms.recaptures, 0)
        fabric.close()


# =============================================================================
# 5. Wave 40B, Wave 39A & `Qwen4E8NativeRuntime` Wiring & `/health` Telemetry
# =============================================================================
class RuntimeIntegrationTests(unittest.TestCase):
    def test_attach_to_qwen4_runtime_and_wave40b_wave39a_interop(self) -> None:
        from qwen_learning.blackwell_fused_mlp_deltanet_supergraph import Qwen4CubinLayerCompiler

        class _FakeScratchpad:
            def __init__(self) -> None:
                self.pos_buf = torch.zeros((1,), dtype=torch.int32)

        class _FakeHotloopDispatcher:
            def __init__(self) -> None:
                self.scratchpad = _FakeScratchpad()
                self.layers = [object()] * 40

        class _FakeTextCfg:
            num_hidden_layers = 40
            hidden_size = 2048
            vocab_size = 248320

        class _FakeRuntime:
            def __init__(self, compiler: Qwen4CubinLayerCompiler, disp: _FakeHotloopDispatcher) -> None:
                self.device = torch.device("cpu")
                self._hardware_profile = {"arch": ARCH_RTX5090, "name": "rtx5090-max-speed"}
                self.text_config = _FakeTextCfg()
                self._cubin_layer_compiler = compiler
                self._hotloop_cubin_dispatcher = disp
                self._gpu_sampler_ctrl = object()
                self._cuda_graph_state = object()

        compiler = Qwen4CubinLayerCompiler(arch=ARCH_RTX5090, enable_pdl=False)
        compiler._shared_pos_idx_gpu = torch.zeros((1,), dtype=torch.int64)
        disp = _FakeHotloopDispatcher()
        rt = _FakeRuntime(compiler, disp)

        model = build_compact_qwen4_whole_model(
            num_layers=4, hidden_size=16, intermediate_size=32, vocab_size=64, max_kv_len=32, device="cpu"
        )
        fabric = WholeModelCudaGraphFabric(model, buckets=(1, 4, 8, 16), device="cpu")
        attach_info = fabric.attach_to_qwen4_runtime(rt, auto_capture=True)

        self.assertTrue(attach_info["attached"])
        self.assertTrue(attach_info["wave40b_compiler_linked"])
        self.assertTrue(attach_info["wave39a_dispatcher_linked"])
        self.assertTrue(attach_info["wave38f_sampler_linked"])
        self.assertEqual(attach_info["auto_captured_buckets"], [1, 4, 8, 16])
        self.assertIs(rt._whole_model_cuda_graph_fabric, fabric)
        self.assertTrue(callable(rt.whole_model_cuda_graph_telemetry))

        # Advancing fabric position keeps Wave 40B int64 & Wave 39A int32 cursors in lockstep!
        fabric.set_position_async(17, kv_len=17)
        self.assertEqual(int(compiler._shared_pos_idx_gpu.item()), 17)
        self.assertEqual(int(disp.scratchpad.pos_buf.item()), 17)

        tel = rt.whole_model_cuda_graph_telemetry()
        self.assertEqual(tel["captures_total"], 4)
        self.assertEqual(tel["recaptures"], 0)
        self.assertTrue(tel["address_invariant"])
        self.assertTrue(tel["integrations"]["wave40b_compiler"])
        self.assertTrue(tel["integrations"]["wave39a_dispatcher"])
        self.assertTrue(tel["integrations"]["wave38f_gpu_sampler"])

        fabric.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._whole_model_cuda_graph_fabric)
        compiler.close()
        fabric.close()

    def test_compact_40_layer_topology_counts_match_qwen4(self) -> None:
        cfg = CompactQwen4Config()
        dn, fa = cfg.layer_counts()
        self.assertEqual(cfg.num_layers, QWEN4_NUM_LAYERS)
        self.assertEqual(dn, QWEN4_DELTANET_LAYERS)
        self.assertEqual(fa, QWEN4_FULL_ATTN_LAYERS)
        fa_indices = [i for i in range(cfg.num_layers) if cfg.is_full_attn_layer(i)]
        self.assertEqual(fa_indices, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])


# =============================================================================
# 6. Live RTX 5090 (`sm_120a`) CUDA Proof Tests — Strictly `< 12 MB` Peak VRAM!
# =============================================================================
@unittest.skipUnless(_cuda_test_available(), "Live CUDA RTX 5090 tests require CUDA enabled")
class LiveRTX5090WholeModelGraphTests(unittest.TestCase):
    _shared_stream: torch.cuda.Stream | None = None

    @classmethod
    def setUpClass(cls) -> None:
        # Share ONE persistent capture stream across all live CUDA tests so cuBLAS
        # allocates at most ONE 8.125 MiB workspace (< 12 MB total peak VRAM guard!).
        cls._shared_stream = torch.cuda.Stream(device="cuda:0")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def setUp(self) -> None:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def _assert_vram_under_budget(self, label: str) -> int:
        peak = int(torch.cuda.max_memory_allocated())
        self.assertLess(
            peak,
            DEFAULT_VRAM_BUDGET_BYTES,
            f"{label} exceeded 12 MB VRAM guard: peak={peak / (1024 * 1024):.3f} MB",
        )
        return peak

    def test_live_cuda_four_cubin_kernels_exact_parity_and_zero_spill(self) -> None:
        eng = WholeModelIndirectionCubinEngine(arch=ARCH_RTX5090)
        warm = eng.warmup_cuda(arch=ARCH_RTX5090)
        self.assertEqual(set(warm.keys()), set(WHOLE_MODEL_GRAPH_CUBIN_KERNELS))
        self.assertTrue(eng.zero_spill_verified())

        stream = self._shared_stream
        stream_h = int(stream.cuda_stream)

        with torch.cuda.stream(stream):
            # 1. hlx_graph_advance_pos_u32: 128 sequential steps + 10B wrap + dynamic delta + token feedback
            pos32 = torch.zeros((1,), dtype=torch.int32, device="cuda")
            kv32 = torch.zeros((1,), dtype=torch.int32, device="cuda")
            pos64 = torch.zeros((1,), dtype=torch.int64, device="cuda")
            tok_in = torch.zeros((1,), dtype=torch.int64, device="cuda")
            samp = torch.tensor([77], dtype=torch.int64, device="cuda")
            burst = torch.zeros((4,), dtype=torch.int64, device="cuda")
            for s in range(130):
                eng.advance_pos(
                    pos32,
                    kv32,
                    delta=1,
                    max_kv_len=64,
                    pos_i64_gpu=pos64,
                    token_in_gpu=tok_in,
                    sampled_id_gpu=samp,
                    burst_ring_gpu=burst,
                    burst_slot=s % 4,
                    wrap_pos_ring=False,
                    clamp_kv_len=True,
                    feedback_token=True,
                    record_burst=True,
                    stream=stream_h,
                )
            stream.synchronize()
            self.assertEqual(int(pos32.item()), 130)
            self.assertEqual(int(kv32.item()), 64)
            self.assertEqual(int(pos64.item()), 130)
            self.assertEqual(int(tok_in.item()), 77)
            self.assertEqual(burst.tolist(), [77, 77, 77, 77])

            # 10B wrap + dynamic delta test
            pos32.fill_(MAX_SUPPORTED_SEQ_LEN % 64)
            pos64.fill_(MAX_SUPPORTED_SEQ_LEN)
            dyn_d = torch.tensor([7], dtype=torch.int32, device="cuda")
            eng.advance_pos(
                pos32,
                kv32,
                delta=0,
                max_kv_len=64,
                pos_i64_gpu=pos64,
                step_delta_gpu=dyn_d,
                wrap_pos_ring=True,
                clamp_kv_len=True,
                stream=stream_h,
            )
            stream.synchronize()
            self.assertEqual(int(pos32.item()), (MAX_SUPPORTED_SEQ_LEN + 7) % 64)
            self.assertEqual(int(pos64.item()), MAX_SUPPORTED_SEQ_LEN + 7)

            # 2. hlx_graph_build_kv_mask_f32 (M=8 branching tree vs CPU ref)
            _, mask_list, depths_list = _build_branching_tree_metadata(8)
            tree_mask_gpu = torch.tensor(mask_list, dtype=torch.uint8, device="cuda")
            kv_g = torch.tensor([11], dtype=torch.int32, device="cuda")
            out_mask_gpu = torch.empty((1, 1, 8, 32 + 8), dtype=torch.float32, device="cuda")
            eng.build_kv_mask(
                kv_g, out_mask_gpu, m_tokens=8, max_kv_len=32, tree_mask_u8=tree_mask_gpu,
                include_current_slot=False, stream=stream_h
            )
            out_mask_cpu = torch.empty((1, 1, 8, 32 + 8), dtype=torch.float32)
            eng.build_kv_mask(
                kv_g.cpu(), out_mask_cpu, m_tokens=8, max_kv_len=32, tree_mask_u8=tree_mask_gpu.cpu(),
                include_current_slot=False
            )
            stream.synchronize()
            self.assertEqual(float((out_mask_gpu.cpu() - out_mask_cpu).abs().max().item()), 0.0)

            # 3. hlx_graph_kv_scatter_pos_f32 (FP32 & BF16 ring wrap)
            for dt in (torch.float32, torch.bfloat16):
                kc_g = torch.zeros((2, 16, 16), dtype=dt, device="cuda")
                vc_g = torch.zeros((2, 16, 16), dtype=dt, device="cuda")
                kn_g = torch.randn((3, 2, 16), dtype=dt, device="cuda")
                vn_g = torch.randn((3, 2, 16), dtype=dt, device="cuda")
                p_g = torch.tensor([15], dtype=torch.int32, device="cuda")  # Wraps 15 -> 0 -> 1!
                eng.kv_scatter_pos(kc_g, vc_g, kn_g, vn_g, p_g, stream=stream_h)
                kc_c = torch.zeros((2, 16, 16), dtype=dt)
                vc_c = torch.zeros((2, 16, 16), dtype=dt)
                eng.kv_scatter_pos(kc_c, vc_c, kn_g.cpu(), vn_g.cpu(), p_g.cpu())
                stream.synchronize()
                self.assertEqual(float((kc_g.cpu().float() - kc_c.float()).abs().max().item()), 0.0)
                self.assertEqual(float((vc_g.cpu().float() - vc_c.float()).abs().max().item()), 0.0)

            # 4. hlx_graph_rope_pos_f32 (branching depths vs CPU ref)
            cos_t, sin_t = build_rope_half_tables(32, 16, device="cuda")
            x_g = torch.randn((8, 2, 16), dtype=torch.float32, device="cuda")
            x_c = x_g.cpu().clone()
            d_g = torch.tensor(depths_list, dtype=torch.int32, device="cuda")
            p_r = torch.tensor([29], dtype=torch.int32, device="cuda")  # Wraps across 32!
            eng.rope_apply_pos(x_g, cos_t, sin_t, p_r, tree_depth_gpu=d_g, stream=stream_h)
            eng.rope_apply_pos(x_c, cos_t.cpu(), sin_t.cpu(), p_r.cpu(), tree_depth_gpu=d_g.cpu())
            stream.synchronize()
            self.assertLessEqual(float((x_g.cpu() - x_c).abs().max().item()), 1e-6)

        self._assert_vram_under_budget("live_four_cubin_kernels")
        eng.close()

    def test_live_40_layer_zero_recapture_128_steps_and_10b_parity(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=40,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=256,
            max_kv_len=128,
            device="cuda",
            seed=2026,
        )
        fabric = WholeModelCudaGraphFabric(
            model,
            buckets=(1, 4, 8, 16),
            advance_mode="cubin",
            device="cuda",
            capture_stream=self._shared_stream,
        )
        rep = fabric.verify_zero_recapture_parity(num_steps=128, tol=DEFAULT_PARITY_TOL)
        self.assertTrue(rep.passed, f"Live 40L parity failed: {rep.to_dict()}")
        self.assertEqual(rep.captures_total, 1)
        self.assertEqual(rep.recaptures, 0)
        self.assertLessEqual(rep.max_abs_err, DEFAULT_PARITY_TOL)
        self.assertEqual(rep.replay_diff, 0.0)
        self.assertTrue(rep.exact_token_match)
        self.assertTrue(rep.address_invariant)
        self.assertTrue(rep.zero_spill_verified)
        self.assertLess(rep.peak_vram_bytes, DEFAULT_VRAM_BUDGET_BYTES)

        # Jump directly to seq_len = 10B (10,000,000,000) and decode 16 steps on SAME captured graph!
        snap_before_10b = model.snapshot_mutable_state_cpu()
        fabric.set_position_async(MAX_SUPPORTED_SEQ_LEN, kv_len=128)
        g_10b_logits = []
        for i in range(16):
            out_g = fabric.decode_step((i * 19 + 3) % 256, use_graph=True)
            self.assertEqual(out_g.captures_total, 1)
            self.assertEqual(out_g.recaptures, 0)
            g_10b_logits.append(out_g.logits.detach().cpu())

        model.restore_mutable_state(snap_before_10b)
        fabric.set_position_async(MAX_SUPPORTED_SEQ_LEN, kv_len=128)
        max_10b_err = 0.0
        for i in range(16):
            out_e = fabric.decode_step((i * 19 + 3) % 256, use_graph=False)
            err = float((g_10b_logits[i] - out_e.logits.detach().cpu()).abs().max().item())
            max_10b_err = max(max_10b_err, err)
        self.assertLessEqual(max_10b_err, DEFAULT_PARITY_TOL)
        self.assertEqual(fabric.telemetry()["captures_total"], 1)
        self.assertEqual(fabric.telemetry()["recaptures"], 0)

        self._assert_vram_under_budget("live_40L_zero_recapture_128_and_10b")
        fabric.close()

    def test_live_all_buckets_tree_verify_wddm_multistep_and_drift_guard(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=40,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=256,
            max_kv_len=128,
            device="cuda",
            seed=4040,
        )
        fabric = WholeModelCudaGraphFabric(
            model,
            buckets=(1, 4, 8, 16),
            advance_mode="cubin",
            device="cuda",
            capture_stream=self._shared_stream,
        )
        fabric.capture_all_buckets(warmup_iters=2)
        self.assertEqual(fabric.telemetry()["captures_total"], 4)
        self.assertEqual(fabric.telemetry()["recaptures"], 0)

        # Prefix decode (4 steps)
        fabric.reset_sequence(start_pos=0)
        for tok in (5, 19, 44, 102):
            fabric.decode_step(tok, use_graph=True)
        fabric.advance_position(delta=1)
        torch.cuda.synchronize()
        prefix_snap = model.snapshot_mutable_state_cpu()

        # Verify M=4, 8, 16 branching speculative trees live in CUDAGraph vs sequential M=1!
        for m in (4, 8, 16):
            parents, mask, depths = _build_branching_tree_metadata(m)
            tree_toks = [(7 + 17 * i) % 256 for i in range(m)]
            model.restore_mutable_state(prefix_snap)
            fabric.set_position_async(4, 4)
            t_out = fabric.tree_verify_step(
                tree_toks, tree_mask=mask, parent_idx=parents, depths=depths, bucket_m=m, use_graph=True
            )
            self.assertTrue(t_out.used_cuda_graph)
            self.assertEqual(t_out.recaptures, 0)

            # Check deepest branch node + sibling branch node vs sequential M=1
            check_nodes = sorted({0, 1, 2, m - 1})
            for node_i in check_nodes:
                path = _root_to_node_path(parents, node_i)
                model.restore_mutable_state(prefix_snap)
                fabric.set_position_async(4, 4)
                seq_out = None
                for np_i in path:
                    seq_out = fabric.decode_step(tree_toks[np_i], use_graph=True)
                err = float((t_out.logits[node_i].cpu() - seq_out.logits[0].cpu()).abs().max().item())
                self.assertLessEqual(err, DEFAULT_PARITY_TOL, f"Live CUDA tree M={m} node={node_i} err={err}")
                self.assertEqual(t_out.sampled_ids[node_i], seq_out.sampled_ids[0])

        # Verify WDDM batch-8 multi-step replay matches single-step autoregressive 100% bit-identically!
        fabric.reset_sequence(start_pos=0)
        cur_t = 12
        ref_seq: list[int] = []
        for _ in range(16):
            o = fabric.decode_step(cur_t, use_graph=True)
            cur_t = int(o.sampled_ids[0])
            ref_seq.append(cur_t)

        fabric.reset_sequence(start_pos=0)
        ms = fabric.decode_multi_step(12, num_steps=16, batch_size=8, use_graph=True)
        self.assertEqual(list(ms.tokens), ref_seq)
        self.assertEqual(ms.wddm_batches, 2)
        self.assertEqual(ms.host_syncs, 2)
        self.assertEqual(ms.host_syncs_saved, 14)
        self.assertEqual(ms.recaptures, 0)

        # Verify fail-closed WholeModelGraphAddressDriftError on live CUDA buffer reallocation
        fabric.buffers.kv_len_gpu = fabric.buffers.kv_len_gpu.clone()
        with self.assertRaises(WholeModelGraphAddressDriftError) as ctx:
            fabric.decode_step(1, use_graph=True)
        self.assertIn("kv_len_gpu", ctx.exception.drifted_buffers)

        self._assert_vram_under_budget("live_all_buckets_tree_verify")
        fabric.close()

    def test_live_40_layer_eager_vs_monolithic_cudagraph_benchmark(self) -> None:
        model = build_compact_qwen4_whole_model(
            num_layers=40,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=256,
            max_kv_len=128,
            device="cuda",
            seed=5090,
        )
        fabric = WholeModelCudaGraphFabric(
            model,
            buckets=(1, 4, 8, 16),
            advance_mode="cubin",
            device="cuda",
            capture_stream=self._shared_stream,
        )
        bench = fabric.benchmark_eager_vs_graph(num_steps=64, warmup_steps=8, wddm_batch_size=8)
        self.assertEqual(bench.num_layers, 40)
        self.assertEqual(bench.captures_total, 1)
        self.assertEqual(bench.recaptures, 0)
        self.assertLess(bench.graph_single_ms_per_tok, bench.eager_ms_per_tok)
        self.assertLess(bench.graph_wddm_batch_ms_per_tok, bench.eager_ms_per_tok)
        self.assertGreater(bench.wddm_batch_speedup_x, 3.0)
        self.assertGreater(bench.wddm_host_launch_speedup_x, 10.0)
        self.assertLess(bench.peak_vram_bytes, DEFAULT_VRAM_BUDGET_BYTES)
        self._assert_vram_under_budget("live_40L_benchmark")
        fabric.close()


if __name__ == "__main__":
    unittest.main()
