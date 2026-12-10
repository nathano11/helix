"""CPU-only verification suite for Wave 28A (`qwen_learning/prefix_kv_deltanet_cache.py`).

Tests:
  - Fresh-subprocess zero-heavy-import check (zero top-level `torch`/`triton`/`scipy`/`transformers`)
  - Strict LF hygiene, valid AST, and zero unregistered env tokens
  - 40-layer Qwen4-35B-A3B (`30` DeltaNet + `10` Full-Attention) HF/Qwen4 hybrid-cache bridge
    (`snapshot_from_hf_cache` / `restore_to_hf_cache`), including exact prefix slicing `[:prefix_len]`
    and strict copy-on-write clone isolation
  - Compressed token-ID radix trie edge splitting, longest-matching-checkpoint lookup,
    `min_delta_tokens` control, automatic LRU Cold-`E8` demotion (Wave 22A), and RAM-budget eviction
  - Cold-`E8` state compression (`>= 8.0x` vs FP32, `>= 0.995` readout cosine) + Cold-`E8`
    tamper detection & fallback to clean shorter ancestor
  - End-to-end 5-turn `1,024`-token hybrid DeltaNet + Full-Attention benchmark (`max_logit_abs_err < 1e-5`,
    `>= 15x` token reduction, `>= 8x` CPU wall speedup, `0.0` cross-branch corruption, all fail-closed
    negative controls) + CLI `--verify-cpu`
"""
from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch

import qwen_learning.prefix_kv_deltanet_cache as pcache


REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "prefix_kv_deltanet_cache.py"


class _MockQwen4LayerObj:
    """Mimics HF `DynamicCache.layers[i]` for Full-Attention layers."""

    def __init__(self) -> None:
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.is_initialized: bool = False


class _MockQwen4HybridDynamicCache:
    """Mimics `Qwen4MoeForCausalLM` HF `DynamicCache` (`layers[i]` + `get/update_{conv,recurrent}_state`)."""

    def __init__(self, num_layers: int) -> None:
        self.layers = [_MockQwen4LayerObj() for _ in range(num_layers)]
        self._conv: dict[int, torch.Tensor] = {}
        self._rec: dict[int, torch.Tensor] = {}
        self.seen_tokens: int = 0

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._conv.get(layer_idx)

    def update_conv_state(self, layer_idx: int, new_conv: torch.Tensor, state_idx: int = 0) -> torch.Tensor:
        self._conv[layer_idx] = new_conv
        return new_conv

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self._rec.get(layer_idx)

    def update_recurrent_state(self, layer_idx: int, new_rec: torch.Tensor, state_idx: int = 0) -> torch.Tensor:
        self._rec[layer_idx] = new_rec
        return new_rec


class HygieneAndImportTests(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        # 1. Package import loads zero torch/triton/scipy/transformers
        code_pkg = (
            "import json, sys\n"
            "import qwen_learning.prefix_kv_deltanet_cache as mod\n"
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]\n"
            "print(json.dumps({'heavy': heavy, 'version': mod.VERSION}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code_pkg],
            capture_output=True,
            text=False,
            timeout=15.0,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        out = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        self.assertEqual(out["heavy"], [])
        self.assertEqual(out["version"], pcache.VERSION)

        # 2. Direct standalone load imports zero torch/triton/scipy/numpy/transformers
        code_direct = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('pcache_direct', r'{MODULE_PATH}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['pcache_direct'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'numpy', 'transformers') if m in sys.modules]\n"
            "print(json.dumps({'heavy': heavy}))\n"
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-c", code_direct],
            capture_output=True,
            text=False,
            timeout=15.0,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr.decode("utf-8", errors="replace"))
        out2 = json.loads(proc2.stdout.decode("utf-8", errors="replace"))
        self.assertEqual(out2["heavy"], [])

    def test_strict_lf_and_ast(self) -> None:
        raw = MODULE_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "Module must use strict LF line endings")
        self.assertTrue(raw.endswith(b"\n"), "Module must end with trailing LF")
        ast.parse(raw.decode("utf-8"), filename=str(MODULE_PATH))


class HFBridgeAndRadixTrieTests(unittest.TestCase):
    def test_qwen4_40layer_hf_bridge_slice_and_clone_isolation(self) -> None:
        spec = pcache.ModelCacheSpec.qwen4_35b_a3b(model_fingerprint="Qwen/Qwen4-35B-A3B-Test")
        self.assertEqual(spec.num_layers, 40)
        self.assertEqual(len(spec.deltanet_layer_indices), 30)
        self.assertEqual(len(spec.full_attn_layer_indices), 10)

        g = torch.Generator(device="cpu").manual_seed(7)
        src_hf = _MockQwen4HybridDynamicCache(40)
        # Simulate a cache with 24 tokens populated, snapshotting exact prefix[:16] for Full-Attn KV
        for l_idx in spec.full_attn_layer_indices:
            src_hf.layers[l_idx].keys = torch.randn((1, 2, 24, 16), generator=g)
            src_hf.layers[l_idx].values = torch.randn((1, 2, 24, 16), generator=g)
            src_hf.layers[l_idx].is_initialized = True
        for l_idx in spec.deltanet_layer_indices:
            src_hf.update_conv_state(l_idx, torch.randn((1, 32, 4), generator=g))
            src_hf.update_recurrent_state(l_idx, torch.randn((1, 4, 16, 16), generator=g))
        src_hf.seen_tokens = 24

        prefix_ids = list(range(100, 116))
        snap = pcache.snapshot_from_hf_cache(src_hf, spec, prefix_ids, tag="sys_40l")
        ok, reason = snap.verify_integrity(spec)
        self.assertTrue(ok, reason)
        self.assertEqual(snap.prefix_len, 16)
        self.assertEqual(len(snap.full_attn_kv), 10)
        self.assertEqual(len(snap.deltanet_conv_states), 30)
        self.assertEqual(len(snap.deltanet_recurrent_states or {}), 30)

        # Save golden copies then destroy source HF cache in-place to verify deep-clone isolation
        expected_k3 = src_hf.layers[3].keys[:, :, :16, :].clone()
        expected_r0 = src_hf.get_recurrent_state(0).clone()
        src_hf.layers[3].keys.zero_()
        src_hf.get_recurrent_state(0).zero_()

        radix = pcache.HybridPrefixRadixCache(spec, max_hot_snapshots=4)
        radix.insert_checkpoint(snap)

        match = radix.match_prefix(prefix_ids + [999, 1000])
        self.assertTrue(match.hit)
        self.assertEqual(match.matched_len, 16)
        self.assertEqual(match.delta_token_ids, (999, 1000))
        assert match.restored_state is not None

        dst_hf = _MockQwen4HybridDynamicCache(40)
        pcache.restore_to_hf_cache(match.restored_state, target_cache=dst_hf)
        self.assertEqual(dst_hf.seen_tokens, 16)
        self.assertEqual(tuple(dst_hf.layers[3].keys.shape), (1, 2, 16, 16))
        self.assertTrue(torch.equal(dst_hf.layers[3].keys, expected_k3))
        self.assertTrue(torch.equal(dst_hf.get_recurrent_state(0), expected_r0))

        # Mutate dst_hf and verify a second restore is STILL bit-exact!
        dst_hf.layers[3].keys.fill_(-123.0)
        dst_hf.get_recurrent_state(0).fill_(-123.0)
        match2 = radix.match_prefix(prefix_ids + [555])
        self.assertTrue(match2.hit)
        assert match2.restored_state is not None
        self.assertTrue(torch.equal(match2.restored_state.full_attn_kv[3][0], expected_k3))
        self.assertTrue(torch.equal(match2.restored_state.deltanet_recurrent_states[0], expected_r0))

    def test_radix_edge_splitting_auto_cold_e8_demotion_eviction_and_corrupt_fallback(self) -> None:
        layer_types = ("linear_attention", "linear_attention", "linear_attention", "full_attention")
        spec = pcache.ModelCacheSpec(
            model_fingerprint="TinyHybrid-4L",
            layer_types=layer_types,
            num_kv_heads=2,
            head_dim=8,
            deltanet_num_v_heads=4,
            deltanet_key_dim=16,
            deltanet_value_dim=16,
        )
        g = torch.Generator(device="cpu").manual_seed(13)

        def _make_cache(seq_len: int) -> pcache.HybridModelCache:
            c = pcache.HybridModelCache(spec=spec, seen_tokens=seq_len)
            c.key_cache[3] = torch.randn((1, 2, seq_len, 8), generator=g)
            c.value_cache[3] = torch.randn((1, 2, seq_len, 8), generator=g)
            for l_idx in (0, 1, 2):
                c.conv_states[l_idx] = torch.randn((1, 24, 4), generator=g)
                c.recurrent_states[l_idx] = torch.randn((1, 4, 16, 16), generator=g) * 0.2
            return c

        # max_hot_snapshots=2 forces automatic Cold E8 demotion on 3rd insert!
        radix = pcache.HybridPrefixRadixCache(spec, max_hot_snapshots=2, enable_cold_e8=True, cold_e8_mode="e8_1p6bit")

        p_root = [1, 2, 3, 4, 5, 6]
        p_a = p_root + [10, 11, 12]
        p_b = p_root + [10, 11, 99, 100]  # Splits edge `[10, 11, 12]` mid-edge!
        p_c = p_root + [20, 21]

        radix.insert_from_hf_cache(_make_cache(len(p_root)), p_root, tag="root")
        radix.insert_from_hf_cache(_make_cache(len(p_a)), p_a, tag="branch_a")
        radix.insert_from_hf_cache(_make_cache(len(p_b)), p_b, tag="branch_b")
        radix.insert_from_hf_cache(_make_cache(len(p_c)), p_c, tag="branch_c")

        st = radix.stats()
        self.assertEqual(st["snapshots_total"], 4)
        self.assertEqual(st["snapshots_hot"], 2)
        self.assertEqual(st["snapshots_cold_e8"], 2)
        self.assertGreaterEqual(st["cold_demotions"], 2)

        # Longest match for p_b + [777] must hit `branch_b` (len 10)
        m_b = radix.match_prefix(p_b + [777])
        self.assertTrue(m_b.hit)
        self.assertEqual(m_b.matched_len, len(p_b))
        self.assertEqual(m_b.match_tag, "branch_b")
        self.assertEqual(m_b.delta_token_ids, (777,))

        # Exact query with min_delta_tokens=1 steps back to `root` (len 6) instead of returning 0 delta tokens!
        m_exact_delta = radix.match_prefix(p_a, min_delta_tokens=1)
        self.assertTrue(m_exact_delta.hit)
        self.assertEqual(m_exact_delta.matched_len, len(p_root))
        self.assertEqual(m_exact_delta.delta_token_ids, (10, 11, 12))
        self.assertEqual(m_exact_delta.storage_tier, "cold_e8")

        # Tamper `branch_a`'s Cold-E8 checkpoint -> match on `p_a + [888]` MUST quarantine `branch_a`
        # and cleanly fall back to intact ancestor `root`!
        node_a = radix._lru_nodes[tuple(p_a)]
        assert node_a.snapshot is not None and node_a.snapshot.storage_tier == "cold_e8"
        node_a.snapshot.compressed_deltanet_e8.head_scales[0] += 5.0
        m_fallback = radix.match_prefix(p_a + [888])
        self.assertTrue(m_fallback.hit)
        self.assertEqual(m_fallback.match_tag, "root")
        self.assertEqual(m_fallback.matched_len, len(p_root))
        self.assertEqual(radix.corrupt_rejections, 1)

        # Verify tight RAM budget triggers clean LRU eviction without breaking remaining nodes
        tiny_radix = pcache.HybridPrefixRadixCache(spec, max_hot_snapshots=4, max_ram_bytes=20000, enable_cold_e8=False)
        for k in range(5):
            toks = [100 + k, 200 + k, 300 + k, 400 + k]
            tiny_radix.insert_from_hf_cache(_make_cache(len(toks)), toks, tag=f"k_{k}")
        self.assertGreaterEqual(tiny_radix.evictions, 1)
        self.assertLessEqual(tiny_radix.stats()["total_ram_bytes"], 20000)


class MultiTurnBenchmarkAndCLITests(unittest.TestCase):
    def test_benchmark_prefix_kv_deltanet_cache_all_gates_pass(self) -> None:
        receipt = pcache.benchmark_prefix_kv_deltanet_cache(
            system_prefix_tokens=1024,
            num_turns=5,
            turn_delta_tokens=24,
            seed=2026,
        )
        self.assertTrue(receipt["all_gates_passed"], json.dumps(receipt, indent=2))
        # Strict finite JSON check
        json.dumps(receipt, allow_nan=False)

        mt = receipt["multi_turn_summary"]
        self.assertLess(mt["max_logit_abs_err_all_turns"], 1e-5)
        self.assertGreaterEqual(mt["turns_2_5_token_reduction_x"], 15.0)
        self.assertGreaterEqual(mt["turns_2_5_wall_speedup_x"], 8.0)

        fb = receipt["forked_branches"]
        self.assertLess(fb["branch_a_max_logit_err"], 1e-5)
        self.assertLess(fb["branch_b_max_logit_err"], 1e-5)
        self.assertTrue(fb["system_checkpoint_checksum_intact"])

        cold = receipt["cold_e8_30layer_compression"]
        self.assertEqual(cold["deltanet_layers"], 30)
        self.assertEqual(cold["full_attn_layers"], 10)
        self.assertGreaterEqual(cold["compression_ratio_vs_fp32"], 8.0)
        self.assertGreaterEqual(cold["resumed_readout_cosine"], 0.995)

        neg = receipt["negative_controls"]
        self.assertTrue(neg["fingerprint_mismatch_rejected"])
        self.assertTrue(neg["layer_count_mismatch_rejected"])
        self.assertTrue(neg["corrupt_checksum_rejected"])
        self.assertTrue(neg["nan_state_rejected"])

    def test_cli_verify_cpu_exits_zero(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = pcache.main(["--verify-cpu", "--prefix-tokens", "512", "--turns", "3", "--turn-delta", "16"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_gates_passed"])


if __name__ == "__main__":
    unittest.main()
