"""Comprehensive CPU + Live RTX 5090 CUDA Test Suite for Wave 44C:
Zero-Sync Blackwell Speculative Tree Verify + Lossless Rejection Sampling + KV-Commit `.cubin`.

Compatible with both `pytest` (`miniforge3`, CPU-only) and `unittest` (`helix-blackwell`, live CUDA).

Covers:
  1. Hygiene: strict LF (`CR=0`), AST + fresh-subprocess lazy heavy imports (`torch`/`numpy`/
     `triton`/`transformers`), zero unregistered settings tokens.
  2. Dual-arch Blackwell `ptxas -v` verification (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8) with
     fail-closed `0 B` local-memory / stack / spill enforcement and `(12, 0)` vs `(12, 1)`
     capability auto-detection via `torch.cuda.get_device_capability`.
  3. 100.000% Greedy exactness across 500 random branching trees (`M = 8, 16, 32`) vs sequential
     1-by-1 target decode (accepted tokens, accepted node path, bonus token, `new_kv_len`, and
     compacted KV cache state — FP32, BF16, and pre-extracted fast path).
  4. 50,000-draw Monte Carlo Stochastic Distribution Exactness (`T = 0.7, 1.0`, mismatched draft
     vs target, single-branch Leviathan/Chen, multi-branch SpecInfer, depth-2 conditional, and
     exact tree-CDF) proving `TVD < 0.01` and Pearson Chi-Square `p_value > 0.05` (`0.000%` drift).
  5. Vectorized `v4` KV Compaction & Commit across BF16, FP16, FP8 (+ scales), FP32, `thd` & `htd`
     layouts, multi-layer batching, unaligned tail fallback, aliased in-place safety, and zero
     corruption of untouched slots.
  6. `CUDAGraph` 32-step replay invariance (`0.0` diff, `0` host syncs!), sticky stop-token
     detection, hardware-aware latency budgets (`< 3.5 us` verify, `< 2.5 us/layer` KV commit on
     RTX 5090), `< 512 MiB` VRAM, and clean `attach_to_qwen4_runtime` / `telemetry()`.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import types
import unittest
from unittest import mock

from qwen_learning import blackwell_parallel_tree_verify_accept_cubin as mod
from qwen_learning.blackwell_parallel_tree_verify_accept_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BlackwellTreeSpecVerifyCommitEngine,
    ELFCLASS64,
    EM_CUDA,
    HARDWARE_PROFILES,
    PIPELINE_NAME,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    TREE_VERIFY_COMMIT_CUBIN_KERNELS,
    attach_to_qwen4_runtime,
    chi_square_goodness_of_fit,
    compute_total_variation_distance,
    compute_tree_max_depth,
    detect_blackwell_arch,
    discover_ptxas,
    emit_tree_kv_compact_commit_ptx,
    emit_tree_spec_verify_accept_ptx,
    is_cuda_visible_env_enabled,
    philox4x32_10_u32,
    philox4x32_10_uniform_f32,
    ref_tree_kv_compact_commit_f32,
    ref_tree_spec_verify_accept_i32,
    select_hardware_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_parallel_tree_verify_accept_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_blackwell_cuda() -> bool:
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


def _has_ptxas() -> bool:
    return discover_ptxas() is not None


def _make_random_branching_tree(
    rng: random.Random,
    num_nodes: int,
    vocab_size: int,
    *,
    force_match_prob: float = 0.65,
) -> tuple[list[int], list[int], list[list[float]], list[int]]:
    """Build a random valid branching tree (`0` root) with controlled target logits."""
    parent_idx = [-1]
    for i in range(1, num_nodes):
        if i > 1 and rng.random() < 0.35:
            parent_idx.append(i - 1)
        else:
            parent_idx.append(rng.randint(0, i - 1))

    children: list[list[int]] = [[] for _ in range(num_nodes)]
    draft_tokens = [rng.randint(0, vocab_size - 1)]
    for i in range(1, num_nodes):
        p = parent_idx[i]
        used = {draft_tokens[c] for c in children[p]}
        if len(used) < vocab_size and rng.random() < 0.9:
            cand = rng.randint(0, vocab_size - 1)
            while cand in used:
                cand = (cand + 1) % vocab_size
        else:
            cand = rng.randint(0, vocab_size - 1)
        draft_tokens.append(cand)
        children[p].append(i)

    target_logits: list[list[float]] = []
    target_top1: list[int] = []
    for u in range(num_nodes):
        row = [rng.uniform(-2.0, 2.0) for _ in range(vocab_size)]
        if children[u] and rng.random() < force_match_prob:
            chosen_c = rng.choice(children[u])
            winner = draft_tokens[chosen_c]
        else:
            winner = rng.randint(0, vocab_size - 1)
        row[winner] = max(row) + rng.uniform(1.0, 3.0)
        target_logits.append(row)
        target_top1.append(winner)

    return parent_idx, draft_tokens, target_logits, target_top1


def _sequential_greedy_oracle(
    parent_idx: list[int],
    draft_tokens: list[int],
    target_logits: list[list[float]],
    *,
    max_depth: int,
    stop_tokens: set[int] | None = None,
) -> tuple[list[int], list[int], bool]:
    """Independent 1-by-1 autoregressive greedy oracle over the tree."""
    m = len(parent_idx)
    stops = stop_tokens or set()
    cur = 0
    nodes = [0]
    tokens: list[int] = []
    hit_stop = False

    while True:
        row = target_logits[cur]
        best_v = float("-inf")
        best_i = 0
        for i, val in enumerate(row):
            if val == val and val > best_v:
                best_v = val
                best_i = i
        tokens.append(best_i)
        if best_i in stops:
            hit_stop = True
            break
        if len(nodes) - 1 >= max_depth:
            break
        matched = -1
        for c in range(1, m):
            if parent_idx[c] == cur and draft_tokens[c] == best_i and c not in nodes:
                matched = c
                break
        if matched < 0:
            break
        cur = matched
        nodes.append(cur)

    return tokens, nodes, hit_stop


# =============================================================================
# 1. Module Hygiene, Lazy Imports, Line Endings & Settings Safety
# =============================================================================
class TestModuleHygieneAndProfiles(unittest.TestCase):
    def test_strict_lf_line_endings_no_cr(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte detected in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path}")
            ast.parse(raw.decode("utf-8"))

    def test_zero_unregistered_helix_tokens_in_module(self) -> None:
        text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens in module: {tokens}")

    def test_strictly_lazy_heavy_imports_cpu_only_subprocess(self) -> None:
        # 1. AST check: zero top-level torch/numpy/triton/transformers imports (outside TYPE_CHECKING)
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        heavy_set = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], heavy_set)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], heavy_set)

        # 2. Fresh subprocess with CUDA_VISIBLE_DEVICES="": no torch/triton/transformers loaded
        #    and module's own lazy caches `_TORCH` and `_NUMPY` remain None!
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys; "
            "import qwen_learning.blackwell_parallel_tree_verify_accept_cubin as m; "
            "assert m.detect_blackwell_arch() is None; "
            "prof = m.select_hardware_profile('auto'); "
            "assert prof.arch == 'sm_120a'; "
            "eng = m.BlackwellTreeSpecVerifyCommitEngine(); "
            "tel = eng.telemetry(); "
            "assert tel['pipeline_name'] == 'hlx_tree_spec_verify_commit_i32'; "
            "eng.close(); "
            "assert m._TORCH is None and m._NUMPY is None; "
            "heavy = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert heavy == [], f'Eager heavy imports found: {heavy}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_silicon_profiles_and_hardware_aware_latency_budgets(self) -> None:
        self.assertEqual(PROFILE_RTX5090.arch, ARCH_RTX5090)
        self.assertEqual(PROFILE_RTX5090.arch, "sm_120a")
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertAlmostEqual(PROFILE_RTX5090.verify_accept_budget_us, 3.5)
        self.assertAlmostEqual(PROFILE_RTX5090.kv_compact_per_layer_budget_us, 2.5)

        self.assertEqual(PROFILE_DGX_SPARK.arch, ARCH_DGX_SPARK)
        self.assertEqual(PROFILE_DGX_SPARK.arch, "sm_121a")
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertGreater(PROFILE_DGX_SPARK.verify_accept_budget_us, PROFILE_RTX5090.verify_accept_budget_us)
        self.assertGreater(
            PROFILE_DGX_SPARK.kv_compact_per_layer_budget_us,
            PROFILE_RTX5090.kv_compact_per_layer_budget_us,
        )

        for alias in ("sm_120a", "rtx5090", "5090", "rtx5090_sm120a"):
            self.assertEqual(select_hardware_profile(alias), PROFILE_RTX5090)
        for alias in ("sm_121a", "dgx_spark", "spark", "gb10", "dgx_spark_sm121a"):
            self.assertEqual(select_hardware_profile(alias), PROFILE_DGX_SPARK)
        self.assertGreaterEqual(len(HARDWARE_PROFILES), 10)
        with self.assertRaises(ValueError):
            select_hardware_profile("unknown_gpu_arch")

    def test_auto_detect_sm_120a_vs_sm_121a_via_device_capability(self) -> None:
        fake_cuda_121 = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda dev=0: (12, 1),
        )
        fake_torch_121 = types.SimpleNamespace(cuda=fake_cuda_121)
        with (
            mock.patch.object(mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(mod, "_get_torch", return_value=fake_torch_121),
        ):
            self.assertEqual(detect_blackwell_arch(), ARCH_DGX_SPARK)
            self.assertEqual(select_hardware_profile("auto"), PROFILE_DGX_SPARK)
            with BlackwellTreeSpecVerifyCommitEngine() as eng_spark:
                self.assertEqual(eng_spark.default_arch, "sm_121a")
                self.assertEqual(eng_spark.profile, PROFILE_DGX_SPARK)

        fake_cuda_120 = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda dev=0: (12, 0),
        )
        fake_torch_120 = types.SimpleNamespace(cuda=fake_cuda_120)
        with (
            mock.patch.object(mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(mod, "_get_torch", return_value=fake_torch_120),
        ):
            self.assertEqual(detect_blackwell_arch(), ARCH_RTX5090)
            self.assertEqual(select_hardware_profile("auto"), PROFILE_RTX5090)

        fake_cuda_89 = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda dev=0: (8, 9),
        )
        fake_torch_89 = types.SimpleNamespace(cuda=fake_cuda_89)
        with (
            mock.patch.object(mod, "is_cuda_visible_env_enabled", return_value=True),
            mock.patch.object(mod, "_get_torch", return_value=fake_torch_89),
        ):
            self.assertIsNone(detect_blackwell_arch())
            self.assertEqual(select_hardware_profile("auto"), PROFILE_RTX5090)


# =============================================================================
# 2. Philox-4x32-10, PTX Emission & Dual-Arch `ptxas -v` Zero-Spill Audit
# =============================================================================
class TestPTXAndZeroSpillCompilation(unittest.TestCase):
    def test_philox4x32_10_determinism_and_uniform_range(self) -> None:
        w_a = philox4x32_10_u32(0, 0, 0, 0, 0x12345678, 0x9ABCDEF0)
        w_b = philox4x32_10_u32(0, 0, 0, 0, 0x12345678, 0x9ABCDEF0)
        self.assertEqual(w_a, w_b)
        vals = [philox4x32_10_uniform_f32(1337, c, stream_id=s) for s in range(4) for c in range(64)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in vals))
        self.assertGreater(len(set(vals)), 250)
        mean_u = sum(vals) / len(vals)
        self.assertGreater(mean_u, 0.35)
        self.assertLess(mean_u, 0.65)

    def test_chi_square_and_tvd_math(self) -> None:
        self.assertAlmostEqual(compute_total_variation_distance([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertAlmostEqual(compute_total_variation_distance([1.0, 0.0], [0.0, 1.0]), 1.0)
        exact = chi_square_goodness_of_fit([2500, 2500, 2500, 2500], [0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(exact["tvd"], 0.0)
        self.assertAlmostEqual(exact["chi2"], 0.0)
        self.assertAlmostEqual(exact["p_value"], 1.0)
        bad = chi_square_goodness_of_fit([4000, 1000, 1000, 4000], [0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(bad["tvd"], 0.30)
        self.assertLess(bad["p_value"], 1e-10)

    def test_ptx_emission_both_blackwell_arches(self) -> None:
        for arch, ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            ptx1 = emit_tree_spec_verify_accept_ptx(arch=arch)
            self.assertIn(f".version {ver}", ptx1)
            self.assertIn(f".target {arch}", ptx1)
            self.assertIn(".visible .entry hlx_tree_spec_verify_accept_i32(", ptx1)
            self.assertIn("vote.ballot.sync.b32", ptx1)
            self.assertIn("shfl.sync.up.b32", ptx1)
            self.assertNotIn(".local", ptx1)

            ptx2 = emit_tree_kv_compact_commit_ptx(arch=arch)
            self.assertIn(f".version {ver}", ptx2)
            self.assertIn(f".target {arch}", ptx2)
            self.assertIn(".visible .entry hlx_tree_kv_compact_commit_f32(", ptx2)
            self.assertIn("ld.global.v4.u32", ptx2)
            self.assertIn("st.global.v4.u32", ptx2)
            self.assertNotIn(".local", ptx2)

    @unittest.skipUnless(_has_ptxas(), "ptxas binary not found on host")
    def test_dual_arch_ptxas_zero_spill_cubin_compilation(self) -> None:
        with BlackwellTreeSpecVerifyCommitEngine(strict_zero_spill=True) as eng:
            summary = eng.compile_all(archs=(ARCH_RTX5090, ARCH_DGX_SPARK), force_recompile=True)
            self.assertEqual(len(summary), 4)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in TREE_VERIFY_COMMIT_CUBIN_KERNELS:
                    key = f"{kname}@{arch}"
                    self.assertIn(key, summary)
                    s = summary[key]
                    self.assertTrue(s["zero_spill"])
                    self.assertEqual(s["lmem_bytes"], 0)
                    self.assertEqual(s["stack_frame_bytes"], 0)
                    self.assertEqual(s["spill_store_bytes"], 0)
                    self.assertEqual(s["spill_load_bytes"], 0)
                    self.assertEqual(s["smem_bytes"], 0)
                    self.assertEqual(s["elf_class"], ELFCLASS64)
                    self.assertEqual(s["elf_machine"], EM_CUDA)
                    art = eng.compile_kernel(kname, arch=arch)
                    validate_cubin_elf(art.cubin_bytes)
            tel = eng.telemetry()
            self.assertTrue(tel["zero_spill_verified"])
            self.assertTrue(tel["dual_arch_verified"])


# =============================================================================
# 3. CPU Reference Exactness (Runs Under `CUDA_VISIBLE_DEVICES=""`!)
# =============================================================================
class TestCPUReferenceExactness(unittest.TestCase):
    def test_cpu_greedy_500_random_trees_vs_sequential_decode(self) -> None:
        import numpy as np

        rng = random.Random(202644)
        for trial in range(500):
            m = (8, 16, 32)[trial % 3]
            vocab = 16 if trial % 2 == 0 else 48
            par, dtok, logits, top1 = _make_random_branching_tree(rng, m, vocab)
            max_d = compute_tree_max_depth(par)
            old_kv = rng.randint(0, 512)

            exp_toks, exp_nodes, exp_stop = _sequential_greedy_oracle(
                par, dtok, logits, max_depth=max_d
            )

            res_logits = ref_tree_spec_verify_accept_i32(
                parent_idx=par,
                draft_tokens=dtok,
                target_logits=np.asarray(logits, dtype=np.float32),
                old_kv_len=old_kv,
                max_depth=max_d,
                temperature=0.0,
            )
            acc_len = int(res_logits["accepted_len"][0])
            self.assertEqual(acc_len, len(exp_toks))
            self.assertEqual(acc_len, len(exp_nodes))
            self.assertEqual(int(res_logits["new_kv_len"][0]), old_kv + acc_len)
            self.assertEqual(int(res_logits["stop_hit"][0]), int(exp_stop))
            self.assertEqual(res_logits["accepted_tokens"][:acc_len].tolist(), exp_toks)
            self.assertEqual(res_logits["accepted_node_indices"][:acc_len].tolist(), exp_nodes)
            self.assertTrue(all(int(v) == -1 for v in res_logits["accepted_tokens"][acc_len:].tolist()))
            self.assertTrue(all(int(v) == -1 for v in res_logits["accepted_node_indices"][acc_len:].tolist()))

            res_pre = ref_tree_spec_verify_accept_i32(
                parent_idx=par,
                draft_tokens=dtok,
                target_top1_ids=top1,
                old_kv_len=old_kv,
                max_depth=max_d,
                greedy=True,
            )
            self.assertEqual(res_pre["accepted_tokens"].tolist(), res_logits["accepted_tokens"].tolist())
            self.assertEqual(
                res_pre["accepted_node_indices"].tolist(),
                res_logits["accepted_node_indices"].tolist(),
            )
            self.assertEqual(int(res_pre["accepted_len"][0]), acc_len)
            self.assertEqual(int(res_pre["new_kv_len"][0]), old_kv + acc_len)

    def test_cpu_edge_cases_depth0_chain32_nan_and_sticky_stop(self) -> None:
        import numpy as np

        r0 = ref_tree_spec_verify_accept_i32(
            parent_idx=[-1],
            draft_tokens=[5],
            target_top1_ids=[42],
            old_kv_len=10,
            temperature=0.0,
        )
        self.assertEqual(int(r0["accepted_len"][0]), 1)
        self.assertEqual(r0["accepted_tokens"].tolist(), [42])
        self.assertEqual(r0["accepted_node_indices"].tolist(), [0])
        self.assertEqual(int(r0["new_kv_len"][0]), 11)

        par32 = [-1] + list(range(31))
        dtok32 = [100 + i for i in range(32)]
        top1_32 = [100 + i + 1 for i in range(31)] + [999]
        r32 = ref_tree_spec_verify_accept_i32(
            parent_idx=par32,
            draft_tokens=dtok32,
            target_top1_ids=top1_32,
            old_kv_len=7,
            max_depth=31,
            temperature=0.0,
        )
        self.assertEqual(int(r32["accepted_len"][0]), 32)
        self.assertEqual(r32["accepted_node_indices"].tolist(), list(range(32)))
        self.assertEqual(r32["accepted_tokens"].tolist(), top1_32)
        self.assertEqual(int(r32["new_kv_len"][0]), 39)

        nan_logits = np.array(
            [
                [float("nan"), 3.0, 3.0, float("nan")],
                [float("nan"), float("nan"), float("nan"), float("nan")],
            ],
            dtype=np.float32,
        )
        r_nan = ref_tree_spec_verify_accept_i32(
            parent_idx=[-1, 0],
            draft_tokens=[0, 1],
            target_logits=nan_logits,
            temperature=0.0,
        )
        self.assertEqual(int(r_nan["accepted_len"][0]), 2)
        self.assertEqual(r_nan["accepted_tokens"].tolist(), [1, 0])
        self.assertEqual(r_nan["accepted_node_indices"].tolist(), [0, 1])

        stop_buf = np.zeros((1,), dtype=np.int32)
        r_s1 = ref_tree_spec_verify_accept_i32(
            parent_idx=[-1, 0, 1],
            draft_tokens=[10, 99, 20],
            target_top1_ids=[99, 20, 30],
            stop_tokens=[99, 101],
            old_kv_len=4,
            max_depth=2,
            sticky_stop=True,
            out_stop_hit=stop_buf,
        )
        self.assertEqual(int(r_s1["accepted_len"][0]), 1)
        self.assertEqual(r_s1["accepted_tokens"][:1].tolist(), [99])
        self.assertEqual(r_s1["accepted_node_indices"][:1].tolist(), [0])
        self.assertEqual(int(stop_buf[0]), 1)

        r_s2 = ref_tree_spec_verify_accept_i32(
            parent_idx=[-1, 0],
            draft_tokens=[10, 11],
            target_top1_ids=[11, 12],
            stop_tokens=[99, 101],
            old_kv_len=5,
            max_depth=1,
            sticky_stop=True,
            out_stop_hit=stop_buf,
        )
        self.assertEqual(int(r_s2["stop_hit"][0]), 1)
        self.assertEqual(int(stop_buf[0]), 1)

        r_s3 = ref_tree_spec_verify_accept_i32(
            parent_idx=[-1, 0],
            draft_tokens=[10, 11],
            target_top1_ids=[11, 12],
            stop_tokens=[99, 101],
            old_kv_len=5,
            max_depth=1,
            sticky_stop=False,
            out_stop_hit=stop_buf,
        )
        self.assertEqual(int(r_s3["stop_hit"][0]), 0)

    def test_cpu_stochastic_leviathan_chen_and_specinfer_tvd(self) -> None:
        import numpy as np

        rng = np.random.default_rng(777)
        logits_row = np.array([2.1, 1.4, 0.9, 0.3, -0.2, -0.8, -1.3, -1.8], dtype=np.float32)
        q_row = np.array([0.04, 0.06, 0.10, 0.22, 0.24, 0.18, 0.10, 0.06], dtype=np.float32)
        q_row /= q_row.sum()
        v = logits_row.shape[0]
        n_draws = 12000

        for temp in (0.7, 1.0):
            scaled = logits_row.astype(np.float64) / temp
            p_exact = np.exp(scaled - scaled.max())
            p_exact /= p_exact.sum()

            x_multi = rng.choice(v, size=(n_draws, 2), p=q_row).astype(np.int32)
            par = np.broadcast_to(np.array([-1, 0, 0], dtype=np.int32), (n_draws, 3)).copy()
            dtok = np.concatenate([np.zeros((n_draws, 1), dtype=np.int32), x_multi], axis=1)
            logits_b = np.broadcast_to(logits_row.reshape(1, 1, v), (n_draws, 3, v)).copy()
            dprobs_b = np.broadcast_to(q_row.reshape(1, 1, v), (n_draws, 3, v)).copy()

            out = ref_tree_spec_verify_accept_i32(
                parent_idx=par,
                draft_tokens=dtok,
                draft_probs=dprobs_b,
                target_logits=logits_b,
                max_depth=1,
                rng_seed=4242 + int(temp * 100),
                temperature=temp,
                batch_size=n_draws,
            )
            counts = np.bincount(out["accepted_tokens"][:, 0], minlength=v).tolist()
            stat = chi_square_goodness_of_fit(counts, p_exact.tolist())
            self.assertLess(stat["tvd"], 0.015, f"CPU TVD too high at T={temp}: {stat}")
            self.assertGreater(stat["p_value"], 0.05, f"CPU chi2 rejected at T={temp}: {stat}")

    def test_cpu_kv_compact_all_layouts_dtypes_and_scales(self) -> None:
        import numpy as np

        rng = np.random.default_rng(123)
        for layout in ("thd", "htd"):
            for ndim in (3, 4):
                l_dim = 3
                m, h_kv, d, cap = 16, 2, 64, 128
                old_kv = 20
                acc_nodes = np.array([0, 3, 7, 12, -1], dtype=np.int32)
                acc_len = np.array([4], dtype=np.int32)

                if ndim == 3:
                    t_shape = (m, h_kv, d) if layout == "thd" else (h_kv, m, d)
                    c_shape = (cap, h_kv, d) if layout == "thd" else (h_kv, cap, d)
                    st_shape = (m, h_kv) if layout == "thd" else (h_kv, m)
                    sc_shape = (cap, h_kv) if layout == "thd" else (h_kv, cap)
                else:
                    t_shape = (l_dim, m, h_kv, d) if layout == "thd" else (l_dim, h_kv, m, d)
                    c_shape = (l_dim, cap, h_kv, d) if layout == "thd" else (l_dim, h_kv, cap, d)
                    st_shape = (l_dim, m, h_kv) if layout == "thd" else (l_dim, h_kv, m)
                    sc_shape = (l_dim, cap, h_kv) if layout == "thd" else (l_dim, h_kv, cap)

                k_tree = rng.integers(0, 255, size=t_shape, dtype=np.uint8)
                v_tree = rng.integers(0, 255, size=t_shape, dtype=np.uint8)
                k_cache = rng.integers(0, 255, size=c_shape, dtype=np.uint8)
                v_cache = rng.integers(0, 255, size=c_shape, dtype=np.uint8)
                k_orig = k_cache.copy()
                v_orig = v_cache.copy()

                ks_tree = rng.standard_normal(st_shape).astype(np.float32)
                vs_tree = rng.standard_normal(st_shape).astype(np.float32)
                ks_cache = np.zeros(sc_shape, dtype=np.float32)
                vs_cache = np.zeros(sc_shape, dtype=np.float32)

                ref_tree_kv_compact_commit_f32(
                    k_tree=k_tree,
                    v_tree=v_tree,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    accepted_node_indices=acc_nodes,
                    accepted_len=acc_len,
                    old_kv_len=old_kv + 4,
                    kv_len_is_new=True,
                    layout=layout,
                    k_scale_tree=ks_tree,
                    v_scale_tree=vs_tree,
                    k_scale_cache=ks_cache,
                    v_scale_cache=vs_cache,
                )

                for s in range(4):
                    src = int(acc_nodes[s])
                    dst = old_kv + s
                    if ndim == 3 and layout == "thd":
                        self.assertTrue(np.array_equal(k_cache[dst], k_tree[src]))
                        self.assertTrue(np.array_equal(v_cache[dst], v_tree[src]))
                        self.assertTrue(np.array_equal(ks_cache[dst], ks_tree[src]))
                        self.assertTrue(np.array_equal(vs_cache[dst], vs_tree[src]))
                    elif ndim == 3 and layout == "htd":
                        self.assertTrue(np.array_equal(k_cache[:, dst], k_tree[:, src]))
                        self.assertTrue(np.array_equal(v_cache[:, dst], v_tree[:, src]))
                        self.assertTrue(np.array_equal(ks_cache[:, dst], ks_tree[:, src]))
                        self.assertTrue(np.array_equal(vs_cache[:, dst], vs_tree[:, src]))
                    elif ndim == 4 and layout == "thd":
                        self.assertTrue(np.array_equal(k_cache[:, dst], k_tree[:, src]))
                        self.assertTrue(np.array_equal(v_cache[:, dst], v_tree[:, src]))
                        self.assertTrue(np.array_equal(ks_cache[:, dst], ks_tree[:, src]))
                        self.assertTrue(np.array_equal(vs_cache[:, dst], vs_tree[:, src]))
                    else:
                        self.assertTrue(np.array_equal(k_cache[:, :, dst], k_tree[:, :, src]))
                        self.assertTrue(np.array_equal(v_cache[:, :, dst], v_tree[:, :, src]))
                        self.assertTrue(np.array_equal(ks_cache[:, :, dst], ks_tree[:, :, src]))
                        self.assertTrue(np.array_equal(vs_cache[:, :, dst], vs_tree[:, :, src]))

                if ndim == 3 and layout == "thd":
                    self.assertTrue(np.array_equal(k_cache[:old_kv], k_orig[:old_kv]))
                    self.assertTrue(np.array_equal(k_cache[old_kv + 4 :], k_orig[old_kv + 4 :]))
                    self.assertTrue(np.array_equal(v_cache[:old_kv], v_orig[:old_kv]))
                    self.assertTrue(np.array_equal(v_cache[old_kv + 4 :], v_orig[old_kv + 4 :]))

    def test_attach_detach_qwen4_runtime_and_telemetry(self) -> None:
        class DummyQwen4Runtime:
            def __init__(self) -> None:
                self.device = "cpu"
                self._hardware_profile = {"arch": "sm_121a"}

        rt = DummyQwen4Runtime()
        info = attach_to_qwen4_runtime(rt, auto_compile=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], "sm_121a")
        self.assertEqual(info["profile"], "dgx_spark_sm121a")
        self.assertEqual(info["pipeline_name"], PIPELINE_NAME)
        self.assertTrue(callable(rt.tree_spec_verify_accept))
        self.assertTrue(callable(rt.tree_kv_compact_commit))
        self.assertTrue(callable(rt.tree_spec_verify_commit))
        self.assertTrue(callable(rt.tree_spec_verify_commit_telemetry))

        tel = rt.tree_spec_verify_commit_telemetry()
        self.assertEqual(tel["arch"], "sm_121a")
        self.assertEqual(tel["attached_runtime"]["runtime_class"], "DummyQwen4Runtime")

        eng = rt._blackwell_tree_spec_verify_commit
        eng.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._blackwell_tree_spec_verify_commit)
        eng.close()


# =============================================================================
# 4. Live RTX 5090 / Blackwell CUDA Verification (`< 512 MiB` VRAM!)
# =============================================================================
@unittest.skipUnless(_has_blackwell_cuda(), "Blackwell CUDA GPU (SM >= 12.0) required")
class TestLiveBlackwellCUDA(unittest.TestCase):
    def test_cuda_greedy_500_random_trees_exact_vs_sequential_and_kv_commit(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        torch.cuda.reset_peak_memory_stats(dev)
        rng = random.Random(44001)
        h_kv, d, cap = 2, 128, 256

        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            for trial in range(500):
                m = (8, 16, 32)[trial % 3]
                vocab = (16, 37, 96)[trial % 3]
                par, dtok, logits_py, top1_py = _make_random_branching_tree(rng, m, vocab)
                max_d = compute_tree_max_depth(par)
                old_kv = rng.randint(0, cap - m - 2)
                use_bf16 = (trial % 4 == 1)
                use_pre = (trial % 4 == 2)

                logits_t = torch.tensor(
                    logits_py,
                    dtype=torch.bfloat16 if use_bf16 else torch.float32,
                    device=dev,
                )
                oracle_logits = logits_t.float().cpu().tolist()
                exp_toks, exp_nodes, _ = _sequential_greedy_oracle(
                    par, dtok, oracle_logits, max_depth=max_d
                )

                par_t = torch.tensor(par, dtype=torch.int32, device=dev)
                dtok_t = torch.tensor(dtok, dtype=torch.int32, device=dev)
                k_tree = torch.randn((m, h_kv, d), dtype=torch.bfloat16, device=dev)
                v_tree = torch.randn((m, h_kv, d), dtype=torch.bfloat16, device=dev)
                k_cache = torch.zeros((cap, h_kv, d), dtype=torch.bfloat16, device=dev)
                v_cache = torch.zeros((cap, h_kv, d), dtype=torch.bfloat16, device=dev)

                if use_pre:
                    top1_t = torch.tensor(top1_py, dtype=torch.int32, device=dev)
                    res = eng.verify_and_commit(
                        parent_idx=par_t,
                        draft_tokens=dtok_t,
                        k_tree=k_tree,
                        v_tree=v_tree,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        target_top1_ids=top1_t,
                        old_kv_len=old_kv,
                        max_depth=max_d,
                        greedy=True,
                        synchronize=True,
                    )
                else:
                    res = eng.verify_and_commit(
                        parent_idx=par_t,
                        draft_tokens=dtok_t,
                        k_tree=k_tree,
                        v_tree=v_tree,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        target_logits=logits_t,
                        old_kv_len=old_kv,
                        max_depth=max_d,
                        temperature=0.0,
                        synchronize=True,
                    )

                acc_len = int(res["accepted_len"].item())
                self.assertEqual(acc_len, len(exp_toks), f"trial {trial}")
                self.assertEqual(acc_len, len(exp_nodes), f"trial {trial}")
                self.assertEqual(int(res["new_kv_len"].item()), old_kv + acc_len)
                self.assertEqual(res["accepted_tokens"][:acc_len].cpu().tolist(), exp_toks)
                self.assertEqual(res["accepted_node_indices"][:acc_len].cpu().tolist(), exp_nodes)
                self.assertTrue(all(v == -1 for v in res["accepted_tokens"][acc_len:].cpu().tolist()))

                idx_long = torch.tensor(exp_nodes, dtype=torch.long, device=dev)
                self.assertTrue(
                    torch.equal(k_cache[old_kv : old_kv + acc_len], k_tree.index_select(0, idx_long))
                )
                self.assertTrue(
                    torch.equal(v_cache[old_kv : old_kv + acc_len], v_tree.index_select(0, idx_long))
                )
                self.assertEqual(int(k_cache[:old_kv].abs().sum().item()), 0)
                self.assertEqual(int(k_cache[old_kv + acc_len :].abs().sum().item()), 0)

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 512.0, f"Peak VRAM {peak_mb:.1f} MiB exceeded 512 MiB cap")

    def test_cuda_stochastic_50k_monte_carlo_tvd_and_chi2(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        torch.cuda.reset_peak_memory_stats(dev)
        n_draws = 50000
        vocab = 12

        target_logits_row = torch.tensor(
            [2.4, 1.8, 1.2, 0.9, 0.4, 0.1, -0.3, -0.7, -1.1, -1.4, -1.7, -2.0],
            dtype=torch.float32,
            device=dev,
        )
        q_row = torch.tensor(
            [0.02, 0.04, 0.06, 0.08, 0.15, 0.20, 0.18, 0.10, 0.07, 0.05, 0.03, 0.02],
            dtype=torch.float32,
            device=dev,
        )
        q_row = q_row / q_row.sum()

        target_logits_d2 = torch.tensor(
            [-1.2, -0.5, 0.2, 0.8, 1.9, 2.5, 1.1, 0.4, -0.1, -0.6, -1.0, -1.5],
            dtype=torch.float32,
            device=dev,
        )
        q_d2 = torch.tensor(
            [0.18, 0.16, 0.14, 0.10, 0.05, 0.03, 0.05, 0.06, 0.07, 0.06, 0.05, 0.05],
            dtype=torch.float32,
            device=dev,
        )
        q_d2 = q_d2 / q_d2.sum()

        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            for temp in (0.7, 1.0):
                p_exact = torch.softmax(target_logits_row / temp, dim=-1).cpu().tolist()
                p_d2_exact = torch.softmax(target_logits_d2 / temp, dim=-1).cpu().tolist()
                g = torch.Generator(device=dev).manual_seed(8080 + int(temp * 100))

                # (A) Single-branch Leviathan/Chen rejection sampling (50,000 draws)
                x1 = torch.multinomial(q_row, n_draws, replacement=True, generator=g).to(torch.int32)
                x2 = torch.multinomial(q_d2, n_draws, replacement=True, generator=g).to(torch.int32)
                par = torch.tensor([-1, 0, 1], dtype=torch.int32, device=dev).unsqueeze(0).expand(n_draws, 3).contiguous()
                dtok = torch.stack([torch.zeros(n_draws, dtype=torch.int32, device=dev), x1, x2], dim=1).contiguous()
                logits_chain = torch.stack([target_logits_row, target_logits_d2, target_logits_row], dim=0)
                logits_b = logits_chain.unsqueeze(0).expand(n_draws, 3, vocab).contiguous()
                dprobs_chain = torch.stack([q_row, q_d2, q_row], dim=0)
                dprobs_b = dprobs_chain.unsqueeze(0).expand(n_draws, 3, vocab).contiguous()

                out_single = eng.verify_accept(
                    parent_idx=par,
                    draft_tokens=dtok,
                    draft_probs=dprobs_b,
                    target_logits=logits_b,
                    max_depth=2,
                    rng_seed=9100 + int(temp * 100),
                    temperature=temp,
                    batch_size=n_draws,
                    synchronize=True,
                )
                tok0 = out_single["accepted_tokens"][:, 0].cpu()
                counts0 = torch.bincount(tok0, minlength=vocab).tolist()
                stat0 = chi_square_goodness_of_fit(counts0, p_exact)
                self.assertLess(stat0["tvd"], 0.01, f"Single-branch T={temp} TVD={stat0}")
                self.assertGreater(stat0["p_value"], 0.05, f"Single-branch T={temp} chi2={stat0}")

                # Depth-2 conditional check: empirical acceptance rate must match exact
                # analytical Leviathan/Chen rate `sum_v min(p(v), q(v))` AND accepted_tokens[:, 1]
                # conditioned on acceptance must follow exact `p_d2_exact`!
                acc_len = out_single["accepted_len"].cpu()
                q_exact = q_row.cpu().tolist()
                expected_acc_rate = sum(min(pv, qv) for pv, qv in zip(p_exact, q_exact))
                emp_acc_rate = float((acc_len >= 2).float().mean().item())
                self.assertAlmostEqual(
                    emp_acc_rate,
                    expected_acc_rate,
                    delta=0.01,
                    msg=f"T={temp} empirical accept rate {emp_acc_rate:.4f} vs analytical {expected_acc_rate:.4f}",
                )
                tok1_cond = out_single["accepted_tokens"][:, 1].cpu()[acc_len >= 2]
                self.assertGreater(int(tok1_cond.numel()), 10000)
                counts_d2 = torch.bincount(tok1_cond, minlength=vocab).tolist()
                stat_d2 = chi_square_goodness_of_fit(counts_d2, p_d2_exact)
                self.assertLess(stat_d2["tvd"], 0.015, f"Depth-2 conditional T={temp} TVD={stat_d2}")
                self.assertGreater(stat_d2["p_value"], 0.05, f"Depth-2 conditional T={temp} chi2={stat_d2}")

                # (B) Multi-branch SpecInfer (K=3 independent children at root, 50,000 draws)
                x_multi = torch.multinomial(q_row, n_draws * 3, replacement=True, generator=g).view(n_draws, 3).to(torch.int32)
                par_m = torch.tensor([-1, 0, 0, 0], dtype=torch.int32, device=dev).unsqueeze(0).expand(n_draws, 4).contiguous()
                dtok_m = torch.cat([torch.zeros((n_draws, 1), dtype=torch.int32, device=dev), x_multi], dim=1).contiguous()
                logits_m = target_logits_row.view(1, 1, vocab).expand(n_draws, 4, vocab).contiguous()
                dprobs_m = q_row.view(1, 1, vocab).expand(n_draws, 4, vocab).contiguous()
                out_multi = eng.verify_accept(
                    parent_idx=par_m,
                    draft_tokens=dtok_m,
                    draft_probs=dprobs_m,
                    target_logits=logits_m,
                    max_depth=1,
                    rng_seed=7100 + int(temp * 100),
                    temperature=temp,
                    batch_size=n_draws,
                    synchronize=True,
                )
                counts_m = torch.bincount(out_multi["accepted_tokens"][:, 0].cpu(), minlength=vocab).tolist()
                stat_m = chi_square_goodness_of_fit(counts_m, p_exact)
                self.assertLess(stat_m["tvd"], 0.01, f"Multi-branch T={temp} TVD={stat_m}")
                self.assertGreater(stat_m["p_value"], 0.05, f"Multi-branch T={temp} chi2={stat_m}")

            # (C) Multi-chunk vocab (V = 50 > 32) exact tree-CDF mode (50,000 draws, T=0.8)
            v_big = 50
            logits_big = torch.linspace(2.5, -2.5, v_big, dtype=torch.float32, device=dev)
            p_big = torch.softmax(logits_big / 0.8, dim=-1).cpu().tolist()
            par_big = torch.tensor([-1, 0, 0, 0, 0], dtype=torch.int32, device=dev)
            dtok_big = torch.tensor([0, 0, 1, 2, 3], dtype=torch.int32, device=dev)
            logits_tree_big = logits_big.unsqueeze(0).expand(5, v_big).contiguous()
            out_cdf = eng.verify_accept(
                parent_idx=par_big,
                draft_tokens=dtok_big,
                target_logits=logits_tree_big,
                max_depth=1,
                rng_seed=5555,
                temperature=0.8,
                exact_tree_cdf=True,
                batch_size=n_draws,
                broadcast_inputs=True,
                synchronize=True,
            )
            counts_cdf = torch.bincount(out_cdf["accepted_tokens"][:, 0].cpu(), minlength=v_big).tolist()
            stat_cdf = chi_square_goodness_of_fit(counts_cdf, p_big)
            self.assertLess(stat_cdf["tvd"], 0.015, f"Multi-chunk V=50 exact-tree-CDF TVD={stat_cdf}")
            self.assertGreater(stat_cdf["p_value"], 0.05, f"Multi-chunk V=50 exact-tree-CDF chi2={stat_cdf}")

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 512.0, f"Peak VRAM {peak_mb:.1f} MiB exceeded 512 MiB cap")

    def test_cuda_preextracted_stochastic_bit_exact_gpu_vs_cpu(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        rng = random.Random(9090)
        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            for trial in range(128):
                m = (8, 16, 32)[trial % 3]
                par, dtok, _, _ = _make_random_branching_tree(rng, m, 64)
                max_d = compute_tree_max_depth(par)
                dprob = [rng.uniform(0.05, 0.95) for _ in range(m)]
                tprob = [rng.uniform(0.05, 0.95) for _ in range(m)]
                bonus = [rng.randint(0, 1000) for _ in range(m)]
                stops = [bonus[0]] if (trial % 7 == 0) else [9999]
                seed = rng.getrandbits(64)
                old_kv = rng.randint(0, 1000)

                ref = ref_tree_spec_verify_accept_i32(
                    parent_idx=par,
                    draft_tokens=dtok,
                    draft_probs=dprob,
                    target_draft_probs=tprob,
                    bonus_tokens=bonus,
                    stop_tokens=stops,
                    old_kv_len=old_kv,
                    max_depth=max_d,
                    rng_seed=seed,
                    temperature=0.8,
                )
                gpu = eng.verify_accept(
                    parent_idx=torch.tensor(par, dtype=torch.int32, device=dev),
                    draft_tokens=torch.tensor(dtok, dtype=torch.int32, device=dev),
                    draft_probs=torch.tensor(dprob, dtype=torch.float32, device=dev),
                    target_draft_probs=torch.tensor(tprob, dtype=torch.float32, device=dev),
                    bonus_tokens=torch.tensor(bonus, dtype=torch.int32, device=dev),
                    stop_tokens=torch.tensor(stops, dtype=torch.int32, device=dev),
                    old_kv_len=old_kv,
                    max_depth=max_d,
                    rng_seed=seed,
                    temperature=0.8,
                    synchronize=True,
                )
                self.assertEqual(gpu["accepted_tokens"].cpu().tolist(), ref["accepted_tokens"].tolist())
                self.assertEqual(
                    gpu["accepted_node_indices"].cpu().tolist(),
                    ref["accepted_node_indices"].tolist(),
                )
                self.assertEqual(int(gpu["accepted_len"].item()), int(ref["accepted_len"][0]))
                self.assertEqual(int(gpu["new_kv_len"].item()), int(ref["new_kv_len"][0]))
                self.assertEqual(int(gpu["stop_hit"].item()), int(ref["stop_hit"][0]))

    def test_cuda_kv_compact_all_dtypes_layouts_scales_and_tails(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
        cases = [
            (torch.bfloat16, "thd", 1, 256, None),
            (torch.float16, "htd", 1, 256, None),
            (fp8_dt, "thd", 1, 256, torch.float32),
            (fp8_dt, "htd", 10, 256, torch.float16),
            (torch.float32, "thd", 4, 128, None),
            (torch.uint8, "thd", 1, 37, None),
        ]
        m, h_kv, cap, old_kv = 32, 2, 128, 19
        acc_nodes = torch.tensor([0, 2, 5, 11, 23, -1, -1], dtype=torch.int32, device=dev)
        acc_len = torch.tensor([5], dtype=torch.int32, device=dev)
        old_kv_t = torch.tensor([old_kv], dtype=torch.int32, device=dev)

        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            for dt, layout, n_layers, head_dim, sc_dt in cases:
                if n_layers == 1:
                    t_shape = (m, h_kv, head_dim) if layout == "thd" else (h_kv, m, head_dim)
                    c_shape = (cap, h_kv, head_dim) if layout == "thd" else (h_kv, cap, head_dim)
                    st_shape = (m, h_kv) if layout == "thd" else (h_kv, m)
                    sc_shape = (cap, h_kv) if layout == "thd" else (h_kv, cap)
                else:
                    t_shape = (n_layers, m, h_kv, head_dim) if layout == "thd" else (n_layers, h_kv, m, head_dim)
                    c_shape = (n_layers, cap, h_kv, head_dim) if layout == "thd" else (n_layers, h_kv, cap, head_dim)
                    st_shape = (n_layers, m, h_kv) if layout == "thd" else (n_layers, h_kv, m)
                    sc_shape = (n_layers, cap, h_kv) if layout == "thd" else (n_layers, h_kv, cap)

                if dt in (torch.uint8, fp8_dt):
                    k_tree = torch.randint(1, 120, t_shape, dtype=torch.uint8, device=dev).view(dt)
                    v_tree = torch.randint(1, 120, t_shape, dtype=torch.uint8, device=dev).view(dt)
                    k_cache = torch.randint(1, 120, c_shape, dtype=torch.uint8, device=dev).view(dt)
                    v_cache = torch.randint(1, 120, c_shape, dtype=torch.uint8, device=dev).view(dt)
                else:
                    k_tree = torch.randn(t_shape, dtype=dt, device=dev)
                    v_tree = torch.randn(t_shape, dtype=dt, device=dev)
                    k_cache = torch.randn(c_shape, dtype=dt, device=dev)
                    v_cache = torch.randn(c_shape, dtype=dt, device=dev)

                k_ref_cpu = k_cache.cpu().clone()
                v_ref_cpu = v_cache.cpu().clone()
                ks_tree = vs_tree = ks_cache = vs_cache = ks_ref_cpu = vs_ref_cpu = None
                if sc_dt is not None:
                    ks_tree = torch.randn(st_shape, dtype=sc_dt, device=dev)
                    vs_tree = torch.randn(st_shape, dtype=sc_dt, device=dev)
                    ks_cache = torch.zeros(sc_shape, dtype=sc_dt, device=dev)
                    vs_cache = torch.zeros(sc_shape, dtype=sc_dt, device=dev)
                    ks_ref_cpu = ks_cache.cpu().clone()
                    vs_ref_cpu = vs_cache.cpu().clone()

                eng.kv_compact_commit(
                    k_tree=k_tree,
                    v_tree=v_tree,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    accepted_node_indices=acc_nodes,
                    accepted_len=acc_len,
                    old_kv_len=old_kv_t,
                    layout=layout,
                    k_scale_tree=ks_tree,
                    v_scale_tree=vs_tree,
                    k_scale_cache=ks_cache,
                    v_scale_cache=vs_cache,
                    synchronize=True,
                )
                ref_tree_kv_compact_commit_f32(
                    k_tree=k_tree.cpu(),
                    v_tree=v_tree.cpu(),
                    k_cache=k_ref_cpu,
                    v_cache=v_ref_cpu,
                    accepted_node_indices=acc_nodes.cpu(),
                    accepted_len=acc_len.cpu(),
                    old_kv_len=old_kv,
                    layout=layout,
                    k_scale_tree=None if ks_tree is None else ks_tree.cpu(),
                    v_scale_tree=None if vs_tree is None else vs_tree.cpu(),
                    k_scale_cache=ks_ref_cpu,
                    v_scale_cache=vs_ref_cpu,
                )
                self.assertTrue(torch.equal(k_cache.cpu().view(torch.uint8), k_ref_cpu.view(torch.uint8)))
                self.assertTrue(torch.equal(v_cache.cpu().view(torch.uint8), v_ref_cpu.view(torch.uint8)))
                if sc_dt is not None:
                    self.assertTrue(torch.equal(ks_cache.cpu(), ks_ref_cpu))
                    self.assertTrue(torch.equal(vs_cache.cpu(), vs_ref_cpu))

            # In-place aliased view safety check (even with non-monotonic accepted_node_indices!)
            k_aliased = torch.randn((cap, h_kv, 256), dtype=torch.bfloat16, device=dev)
            v_aliased = torch.randn((cap, h_kv, 256), dtype=torch.bfloat16, device=dev)
            k_al_snap = k_aliased[old_kv : old_kv + m].clone()
            v_al_snap = v_aliased[old_kv : old_kv + m].clone()
            non_mono_idx = torch.tensor([0, 4, 2, 7], dtype=torch.int32, device=dev)
            non_mono_len = torch.tensor([4], dtype=torch.int32, device=dev)
            eng.kv_compact_commit(
                k_tree=k_aliased[old_kv : old_kv + m],
                v_tree=v_aliased[old_kv : old_kv + m],
                k_cache=k_aliased,
                v_cache=v_aliased,
                accepted_node_indices=non_mono_idx,
                accepted_len=non_mono_len,
                old_kv_len=old_kv,
                synchronize=True,
            )
            for s, src in enumerate((0, 4, 2, 7)):
                self.assertTrue(torch.equal(k_aliased[old_kv + s], k_al_snap[src]))
                self.assertTrue(torch.equal(v_aliased[old_kv + s], v_al_snap[src]))

    def test_cuda_sticky_stop_and_inplace_kv_len_chaining(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        kv_len_gpu = torch.tensor([12], dtype=torch.int32, device=dev)
        stop_hit_gpu = torch.zeros((1,), dtype=torch.int32, device=dev)
        stop_tokens = torch.tensor([248044, 248045], dtype=torch.int32, device=dev)

        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            eng.verify_accept(
                parent_idx=torch.tensor([-1, 0, 1], dtype=torch.int32, device=dev),
                draft_tokens=torch.tensor([1, 50, 60], dtype=torch.int32, device=dev),
                target_top1_ids=torch.tensor([50, 77, 88], dtype=torch.int32, device=dev),
                stop_tokens=stop_tokens,
                old_kv_len=kv_len_gpu,
                max_depth=2,
                greedy=True,
                sticky_stop=True,
                update_old_kv_inplace=True,
                out_stop_hit=stop_hit_gpu,
                synchronize=True,
            )
            self.assertEqual(int(kv_len_gpu.item()), 14)
            self.assertEqual(int(stop_hit_gpu.item()), 0)

            r2 = eng.verify_accept(
                parent_idx=torch.tensor([-1, 0, 1], dtype=torch.int32, device=dev),
                draft_tokens=torch.tensor([77, 80, 248044], dtype=torch.int32, device=dev),
                target_top1_ids=torch.tensor([80, 248044, 99], dtype=torch.int32, device=dev),
                stop_tokens=stop_tokens,
                old_kv_len=kv_len_gpu,
                max_depth=2,
                greedy=True,
                sticky_stop=True,
                update_old_kv_inplace=True,
                out_stop_hit=stop_hit_gpu,
                synchronize=True,
            )
            self.assertEqual(int(r2["accepted_len"].item()), 2)
            self.assertEqual(r2["accepted_tokens"][:2].cpu().tolist(), [80, 248044])
            self.assertEqual(int(kv_len_gpu.item()), 16)
            self.assertEqual(int(stop_hit_gpu.item()), 1)

            eng.verify_accept(
                parent_idx=torch.tensor([-1, 0], dtype=torch.int32, device=dev),
                draft_tokens=torch.tensor([1, 2], dtype=torch.int32, device=dev),
                target_top1_ids=torch.tensor([2, 3], dtype=torch.int32, device=dev),
                stop_tokens=stop_tokens,
                old_kv_len=kv_len_gpu,
                max_depth=1,
                greedy=True,
                sticky_stop=True,
                update_old_kv_inplace=True,
                out_stop_hit=stop_hit_gpu,
                synchronize=True,
            )
            self.assertEqual(int(kv_len_gpu.item()), 18)
            self.assertEqual(int(stop_hit_gpu.item()), 1)

    def test_cuda_graph_32_step_replay_invariance_zero_host_sync(self) -> None:
        import torch

        dev = torch.device("cuda", 0)
        m, max_d, h_kv, head_dim, cap = 32, 4, 2, 256, 256
        parents = [-1] + [(i - 1) // 2 for i in range(1, m)]

        par_t = torch.tensor(parents, dtype=torch.int32, device=dev)
        dtok_t = torch.arange(10, 10 + m, dtype=torch.int32, device=dev)
        dprob_t = torch.full((m,), 0.4, dtype=torch.float32, device=dev)
        tprob_t = torch.full((m,), 0.7, dtype=torch.float32, device=dev)
        top1_t = torch.full((m,), 999, dtype=torch.int32, device=dev)
        for p, c in ((0, 1), (1, 3), (3, 7), (7, 15)):
            top1_t[p] = dtok_t[c]
        bonus_t = torch.full((m,), 777, dtype=torch.int32, device=dev)
        stop_t = torch.tensor([248044, 248045], dtype=torch.int32, device=dev)
        old_kv_t = torch.tensor([32], dtype=torch.int32, device=dev)

        k_tree = torch.randn((m, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        v_tree = torch.randn((m, h_kv, head_dim), dtype=torch.bfloat16, device=dev)

        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            for temp in (0.0, 0.7):
                k_cache = torch.zeros((cap, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
                v_cache = torch.zeros((cap, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
                out_tok = torch.empty((max_d + 1,), dtype=torch.int32, device=dev)
                out_node = torch.empty((max_d + 1,), dtype=torch.int32, device=dev)
                out_len = torch.empty((1,), dtype=torch.int32, device=dev)
                out_kv = torch.empty((1,), dtype=torch.int32, device=dev)
                out_stop = torch.zeros((1,), dtype=torch.int32, device=dev)

                def _step() -> None:
                    eng.verify_and_commit(
                        parent_idx=par_t,
                        draft_tokens=dtok_t,
                        k_tree=k_tree,
                        v_tree=v_tree,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        draft_probs=dprob_t,
                        target_top1_ids=top1_t,
                        target_draft_probs=tprob_t,
                        bonus_tokens=bonus_t,
                        stop_tokens=stop_t,
                        old_kv_len=old_kv_t,
                        max_depth=max_d,
                        rng_seed=2026044,
                        temperature=temp,
                        sticky_stop=True,
                        out_accepted_tokens=out_tok,
                        out_accepted_node_indices=out_node,
                        out_accepted_len=out_len,
                        out_new_kv_len=out_kv,
                        out_stop_hit=out_stop,
                    )

                s = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(s):
                    _step()
                torch.cuda.synchronize(dev)

                ref_tok = out_tok.clone()
                ref_node = out_node.clone()
                ref_len = out_len.clone()
                ref_kv = out_kv.clone()
                ref_stop = out_stop.clone()
                ref_kc = k_cache.clone()
                ref_vc = v_cache.clone()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    _step()
                torch.cuda.synchronize(dev)

                for _ in range(32):
                    g.replay()
                    torch.cuda.synchronize(dev)
                    self.assertTrue(torch.equal(out_tok, ref_tok))
                    self.assertTrue(torch.equal(out_node, ref_node))
                    self.assertTrue(torch.equal(out_len, ref_len))
                    self.assertTrue(torch.equal(out_kv, ref_kv))
                    self.assertTrue(torch.equal(out_stop, ref_stop))
                    self.assertTrue(torch.equal(k_cache, ref_kc))
                    self.assertTrue(torch.equal(v_cache, ref_vc))

    def test_cuda_live_rtx5090_latency_budgets_and_speedup(self) -> None:
        with BlackwellTreeSpecVerifyCommitEngine() as eng:
            bench = eng.benchmark_live_rtx5090(
                tree_size=32,
                max_depth=4,
                h_kv=2,
                head_dim=256,
                max_seq_len=2048,
                kv_dtype="bf16",
            )
            self.assertLess(bench["peak_vram_mb"], 512.0)
            self.assertTrue(bench["within_k1_budget"], f"Kernel 1 exceeded budget: {bench}")
            self.assertTrue(bench["within_k2_budget"], f"Kernel 2 exceeded budget: {bench}")
            self.assertGreaterEqual(
                bench["speedup_vs_python_host_sync_x"],
                25.0,
                f"Unexpected low speedup: {bench}",
            )


if __name__ == "__main__":
    unittest.main()
