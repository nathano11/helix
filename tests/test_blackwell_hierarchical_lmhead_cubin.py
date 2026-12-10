"""Wave 41B Tests: Exact Lossless 2-Stage Branch-and-Bound `248,320`-Vocab `lm_head` `.cubin`.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090
(`sm_120a`, strictly `< 12 MB` peak VRAM):
  1. Strict LF (`CR=0`), trailing newline, zero unregistered `HELIX_*` env tokens, and
     strictly lazy `"torch"`, `"triton"`, `"transformers"` imports verified in a fresh subprocess.
  2. Real `ptxas` compilation via `BlackwellCubinAssembler` for BOTH `sm_120a` (PTX 8.7) and
     `sm_121a` (PTX 8.8) into valid ELF64 `EM_CUDA` `.cubin` binaries with strictly `0 B`
     local-memory spill, plus SHA-256 disk/memory cache roundtrip and tamper rejection.
  3. Formal verification of both exact upper-bound theorems (Spherical-Cap Cauchy-Schwarz and
     Top-`s` SVD Subspace) showing 0 bound violations and strict subspace tightening.
  4. 220+ realistic clustered/power-law + adversarial worst-case outlier queries proving
     100.000% argmax match (0 mismatches) AND 100.000% exact top-`k` (`k=1, 8, 32`) set &
     logit parity (`max_abs_err <= 1e-4`) vs dense full-vocab GEMV.
  5. All 4 weight dtypes (`FP32`, `BF16`, `FP16`, `FP8-E4M3` per-row & per-tensor), bias
     outliers, exact ties (lowest-token-ID tie-breaking), odd hidden dims (`D=131`),
     arbitrary `k > 32` (`k=48`), and batched `M = 1..16` (+ chunked `M > 16`) tree-verify.
  6. Separate RTX 5090 / DGX Spark hardware profiles, `248,320 x 2048` bandwidth reduction
     model (`8x-20x`), `HierarchicalExactLMHead.attach_to_qwen4_runtime(runtime)` (both
     instance & class attachment), and structured `telemetry()`.
  7. Live RTX 5090 (`sm_120a`, strictly `< 12 MB` peak VRAM) 220+ query exactness across
     all dtypes/subspaces, `CUDAGraph` capture/replay invariance, Kernel 1 `< 20 us` latency,
     `>= 75%-95%` prune ratio on clustered embeddings, and real measured speedup vs dense GEMV.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

from qwen_learning.blackwell_hierarchical_lmhead_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_VOCAB_SIZE,
    ELFCLASS64,
    EM_CUDA,
    HIERARCHICAL_LMHEAD_CUBIN_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    BlackwellCubinAssembler,
    BlackwellHierarchicalLMHeadEngine,
    HierarchicalExactLMHead,
    InvalidCubinError,
    build_hierarchical_vocab_index,
    discover_ptxas,
    emit_hierarchical_lmhead_ptx,
    estimate_lmhead_bandwidth_savings,
    is_cuda_visible_env_enabled,
    quantize_weight_fp8_e4m3,
    ref_lmhead_cluster_bounds_f32,
    select_hardware_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_hierarchical_lmhead_cubin.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _make_clustered_powerlaw_vocab_and_queries(
    *,
    vocab_size: int = 4096,
    hidden_size: int = 128,
    num_true_clusters: int = 64,
    num_outliers: int = 24,
    cluster_norm: float = 3.0,
    intra_subspace_rank: int = 3,
    intra_subspace_scale: float = 0.20,
    intra_noise_scale: float = 0.025,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic clustered + power-law vocabulary + 224 mixed/adversarial queries.

    Returns `(W [V, D], H_all [224, D], H_clustered [160, D], H_adversarial [64, D])`.
    """
    rng = np.random.default_rng(seed)
    n_main = vocab_size - num_outliers
    # Power-law (Zipf/Pareto) cluster sizes >= min_sz so every semantic cluster has realistic support
    min_sz = max(1, min(32, n_main // num_true_clusters))
    raw_weights = rng.pareto(1.4, size=num_true_clusters) + 0.6
    sizes = np.maximum(min_sz, (raw_weights / raw_weights.sum() * n_main).astype(int))
    diff = n_main - int(sizes.sum())
    if diff > 0:
        sizes[0] += diff
    elif diff < 0:
        # Trim excess from largest clusters while keeping >= min_sz
        rem = -diff
        for idx in np.argsort(sizes)[::-1]:
            take = min(rem, int(sizes[idx]) - min_sz)
            sizes[idx] -= take
            rem -= take
            if rem == 0:
                break

    centers = rng.standard_normal((num_true_clusters, hidden_size)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers *= np.float32(cluster_norm)

    rows: list[np.ndarray] = []
    for ci, sz in enumerate(sizes):
        if intra_subspace_rank > 0:
            u = rng.standard_normal((intra_subspace_rank, hidden_size)).astype(np.float32)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            coeff = rng.standard_normal((int(sz), intra_subspace_rank)).astype(np.float32) * np.float32(
                intra_subspace_scale
            )
            spread = coeff @ u
        else:
            spread = 0.0
        noise = rng.standard_normal((int(sz), hidden_size)).astype(np.float32) * np.float32(
            intra_noise_scale
        )
        rows.append(centers[ci : ci + 1] + spread + noise)

    # Extreme adversarial outlier tokens
    if num_outliers > 0:
        outliers = rng.standard_normal((num_outliers, hidden_size)).astype(np.float32)
        outliers /= np.linalg.norm(outliers, axis=1, keepdims=True)
        outliers *= np.float32(cluster_norm * 1.45)
        rows.append(outliers)
    else:
        outliers = centers[:1]

    w = np.vstack(rows).astype(np.float32)
    # Inject exact duplicate rows at known positions to stress deterministic lowest-ID tie-breaking
    w[11] = w[7].copy()
    w[103] = w[7].copy()
    rng.shuffle(w)

    # 160 realistic clustered semantic queries
    h_clustered_list: list[np.ndarray] = []
    for i in range(160):
        ci = i % num_true_clusters
        q = centers[ci] + rng.standard_normal(hidden_size).astype(np.float32) * np.float32(0.06)
        h_clustered_list.append(q)
    h_clustered = np.stack(h_clustered_list, axis=0).astype(np.float32)

    # 64 adversarial worst-case queries:
    #   - 16 outlier-directed queries
    #   - 16 exact midpoint boundary queries between pairs of clusters
    #   - 12 dense isotropic random queries (nearly orthogonal to all centroids!)
    #   - 8 negated / anti-aligned queries
    #   - 6 large-norm queries (logits ~ 30-60)
    #   - 5 tiny-norm queries (1e-4)
    #   - 1 exact zero vector (all logits tie -> must return lowest token IDs 0..k-1!)
    h_adv_list: list[np.ndarray] = []
    for i in range(16):
        h_adv_list.append(
            outliers[i % len(outliers)] * np.float32(1.1)
            + rng.standard_normal(hidden_size).astype(np.float32) * np.float32(0.05)
        )
    for i in range(16):
        c1 = i % num_true_clusters
        c2 = (i * 7 + 3) % num_true_clusters
        h_adv_list.append(np.float32(0.5) * (centers[c1] + centers[c2]))
    for _ in range(12):
        q = rng.standard_normal(hidden_size).astype(np.float32)
        q /= np.linalg.norm(q)
        h_adv_list.append(q)
    for i in range(8):
        h_adv_list.append(-centers[i % num_true_clusters])
    for i in range(6):
        q = centers[(i * 5) % num_true_clusters] * np.float32(4.0)
        h_adv_list.append(q)
    for i in range(5):
        q = centers[(i * 3) % num_true_clusters] * np.float32(1e-4)
        h_adv_list.append(q)
    h_adv_list.append(np.zeros((hidden_size,), dtype=np.float32))
    h_adv = np.stack(h_adv_list, axis=0).astype(np.float32)

    h_all = np.vstack([h_clustered, h_adv]).astype(np.float32)
    return w, h_all, h_clustered, h_adv


def _indep_dense_topk_fp64(
    w_eff: np.ndarray,
    h: np.ndarray,
    k: int,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Completely independent FP64 dense full-vocab GEMV + lowest-ID tie-broken Top-K."""
    logits = (h.astype(np.float64) @ w_eff.astype(np.float64).T).astype(np.float32)
    if bias is not None:
        logits = (logits + bias.astype(np.float32)[None, :]).astype(np.float32)
    m, v = logits.shape
    k_eff = min(int(k), v)
    out_v = np.empty((m, k_eff), dtype=np.float32)
    out_i = np.empty((m, k_eff), dtype=np.int32)
    ids_all = np.arange(v, dtype=np.int64)
    for mi in range(m):
        order = np.lexsort((ids_all, -logits[mi].astype(np.float64)))
        top = order[:k_eff]
        out_v[mi] = logits[mi, top]
        out_i[mi] = top.astype(np.int32)
    return out_v, out_i


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Env Tokens & Strictly Lazy Imports
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_and_trailing_newline_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unregistered HELIX_* tokens found: {tokens}")

    def test_strictly_lazy_torch_triton_transformers_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_hierarchical_lmhead_cubin as m; "
            "p = m.discover_ptxas(); "
            "ptx1 = m.emit_hierarchical_lmhead_ptx('hlx_lmhead_cluster_bounds_f32', arch='sm_120a'); "
            "ptx2 = m.emit_hierarchical_lmhead_ptx('hlx_lmhead_sparse_exact_gemv_f32', arch='sm_121a'); "
            "assert '.version 8.7' in ptx1 and '.version 8.8' in ptx2; "
            "est = m.estimate_lmhead_bandwidth_savings(prune_ratio=0.92, profile=m.PROFILE_RTX5090); "
            "assert est['bandwidth_reduction_x'] >= 8.0; "
            "eng = m.BlackwellHierarchicalLMHeadEngine(); "
            "res = eng.verify_dual_blackwell_zero_spill(use_cache=False) if p is not None else {}; "
            "assert all(a.stats.zero_spill for km in res.values() for a in km.values()); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
            "print('LAZY_HIER_LMHEAD_OK', p is not None, len(res))"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LAZY_HIER_LMHEAD_OK", proc.stdout)


# =============================================================================
# 2. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# =============================================================================
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_both_kernels_assemble_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_hier_lmhead_test_") as td:
            asm = BlackwellCubinAssembler(cache_dir=td)
            eng = BlackwellHierarchicalLMHeadEngine(assembler=asm)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, res)
                for kname in HIERARCHICAL_LMHEAD_CUBIN_KERNELS:
                    art = res[arch][kname]
                    self.assertEqual(art.kernel_name, kname)
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, exp_ver)
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertGreater(art.cubin_size_bytes, 1024)
                    self.assertTrue(validate_cubin_elf(art.cubin_bytes)["valid"])
                    self.assertGreater(art.stats.registers, 0)
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertTrue(art.stats.zero_spill)

    def test_sha256_cache_roundtrip_and_tamper_rejection(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_hier_cache_") as td:
            eng1 = BlackwellHierarchicalLMHeadEngine(cache_dir=td)
            cold = eng1.compile_kernel("hlx_lmhead_cluster_bounds_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertFalse(cold.cache_hit)
            self.assertEqual(cold.cache_layer, "compiled")
            self.assertIsNotNone(cold.disk_cache_path)

            eng2 = BlackwellHierarchicalLMHeadEngine(cache_dir=td)
            disk_hit = eng2.compile_kernel("hlx_lmhead_cluster_bounds_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(disk_hit.cache_hit)
            self.assertEqual(disk_hit.cache_layer, "disk")
            self.assertEqual(disk_hit.cubin_bytes, cold.cubin_bytes)

            # Corrupt 1 byte in cached .cubin and confirm fail-closed InvalidCubinError
            cpath = Path(cold.disk_cache_path)
            corrupted = bytearray(cpath.read_bytes())
            corrupted[-1] ^= 0xFF
            cpath.write_bytes(bytes(corrupted))
            eng3 = BlackwellHierarchicalLMHeadEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel("hlx_lmhead_cluster_bounds_f32", arch=ARCH_RTX5090, use_cache=True)


# =============================================================================
# 3. Formal Upper-Bound Proof, Subspace Tightening & 224-Query CPU Exactness
# =============================================================================
class ExactBranchAndBoundMathAndCPUTests(unittest.TestCase):
    def test_exact_upper_bound_theorem_zero_violations_spherical_and_subspace(self) -> None:
        w, h_all, _, _ = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=1024, hidden_size=64, num_true_clusters=32, num_outliers=12, seed=11
        )
        rng = np.random.default_rng(11)
        bias = rng.standard_normal((1024,)).astype(np.float32) * 0.3
        bias[5] = 15.0  # extreme bias outlier

        # Exact true logits for all (query, token)
        true_logits = (h_all.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32) + bias[None, :]

        idx_sph = build_hierarchical_vocab_index(w, bias=bias, num_clusters=40, subspace_rank=0, seed=11)
        idx_sub = build_hierarchical_vocab_index(w, bias=bias, num_clusters=40, subspace_rank=4, seed=11)

        _, ub_sph, _ = ref_lmhead_cluster_bounds_f32(h_all, idx_sph)
        _, ub_sub, _ = ref_lmhead_cluster_bounds_f32(h_all, idx_sub)

        for label, idx, ub in (("spherical", idx_sph, ub_sph), ("subspace-4", idx_sub, ub_sub)):
            offsets = idx.cluster_offsets
            tids = idx.sorted_token_ids
            for ci in range(idx.num_clusters):
                s0, s1 = int(offsets[ci]), int(offsets[ci + 1])
                cluster_tokens = tids[s0:s1]
                max_true = np.max(true_logits[:, cluster_tokens], axis=1)
                # Every true logit MUST be <= U_c(h) across ALL 224 queries (including adversarial!)
                violations = int(np.sum(max_true > ub[:, ci] + 1e-6))
                self.assertEqual(
                    violations,
                    0,
                    f"{label} cluster {ci} violated upper bound on {violations} queries: "
                    f"max_excess={float(np.max(max_true - ub[:, ci])):.3e}",
                )

        # SVD subspace bound must be strictly tighter on average than spherical bound
        self.assertLess(
            float(np.mean(ub_sub)),
            float(np.mean(ub_sph)),
            "Top-s SVD subspace bound failed to tighten mean upper bound over spherical cap",
        )

    def test_224_realistic_and_adversarial_queries_100pct_exact_cpu(self) -> None:
        w, h_all, h_clust, h_adv = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=3072, hidden_size=128, num_true_clusters=64, num_outliers=20, seed=42
        )
        head = HierarchicalExactLMHead.from_weight(
            w, num_clusters=80, subspace_rank=3, kmeans_iters=10, seed=42
        )
        # Verify ALL 224 queries (160 clustered + 64 adversarial) against independent FP64 dense GEMV
        for kv in (1, 8, 32):
            ref_v, ref_i = _indep_dense_topk_fp64(w, h_all, k=kv)
            got_v, got_i, stats = head.forward_topk(h_all, k=kv, return_stats=True)
            self.assertEqual(got_v.shape, (len(h_all), kv))
            self.assertEqual(got_i.shape, (len(h_all), kv))
            # 100.000% argmax parity (0 mismatches!)
            self.assertTrue(
                np.array_equal(got_i[:, 0], ref_i[:, 0]),
                f"k={kv}: argmax mismatch count={int(np.sum(got_i[:, 0] != ref_i[:, 0]))}",
            )
            # 100.000% exact top-k set & logit parity
            for qi in range(len(h_all)):
                self.assertEqual(
                    set(got_i[qi].tolist()),
                    set(ref_i[qi].tolist()),
                    f"k={kv} query {qi} top-k set mismatch",
                )
            max_err = float(np.max(np.abs(got_v - ref_v)))
            self.assertLessEqual(max_err, 1e-4, f"k={kv} max_abs_err={max_err:.3e} > 1e-4")

        # Specifically check zero vector tie-breaking (last query in h_all is all zeros -> [0, 1, ..., 31])
        _, zero_ids = head.forward_topk(h_adv[-1], k=8)
        self.assertEqual(zero_ids.tolist(), list(range(8)))

        # Verify high pruning ratio (>= 85%) on the 160 clustered semantic queries
        _, _, st_clust = head.forward_topk(h_clust, k=1, return_stats=True)
        self.assertGreaterEqual(
            st_clust["prune_ratio"],
            0.85,
            f"Expected >= 85% prune ratio on clustered queries, got {st_clust['prune_ratio']:.4f}",
        )

    def test_all_weight_dtypes_bias_odd_d_and_batched_shapes_cpu(self) -> None:
        rng = np.random.default_rng(77)
        v, d = 640, 131  # odd hidden dimension tests scalar tail paths
        w_f32 = rng.standard_normal((v, d)).astype(np.float32) * 0.4
        bias = rng.standard_normal((v,)).astype(np.float32) * 0.2
        bias[9] = 8.0
        h_batch = rng.standard_normal((2, 5, d)).astype(np.float32)  # 3D [B=2, S=5, D]

        w_bf16 = torch.from_numpy(w_f32).to(torch.bfloat16)
        w_fp16 = torch.from_numpy(w_f32).to(torch.float16)
        w_fp8_r, sc_r = quantize_weight_fp8_e4m3(torch.from_numpy(w_f32), per_row=True)
        w_fp8_t, sc_t = quantize_weight_fp8_e4m3(torch.from_numpy(w_f32), per_row=False)

        for label, w_in, sc_in, b_in in (
            ("FP32", torch.from_numpy(w_f32), None, bias),
            ("BF16", w_bf16, None, bias),
            ("FP16", w_fp16, None, None),
            ("FP8-row", w_fp8_r, sc_r, bias),
            ("FP8-tensor", w_fp8_t, sc_t, None),
        ):
            head = HierarchicalExactLMHead.from_weight(
                w_in, bias=b_in, row_scales=sc_in, num_clusters=24, subspace_rank=2, kmeans_iters=6
            )
            h_t = torch.from_numpy(h_batch)
            vals, ids = head.forward_topk(h_t, k=12, verify_exact=True, verify_tol=1e-4)
            self.assertEqual(tuple(vals.shape), (2, 5, 12), label)
            self.assertEqual(tuple(ids.shape), (2, 5, 12), label)
            arg_ids, arg_vals = head.argmax(h_t[0, 0], return_logits=True, verify_exact=True)
            self.assertEqual(int(arg_ids.item()), int(ids[0, 0, 0].item()), label)
            self.assertAlmostEqual(float(arg_vals.item()), float(vals[0, 0, 0].item()), places=5)
            # Also verify k > 32 (k = 48)
            rep48 = head.verify_exactness(h_t.reshape(-1, d), k_values=(1, 8, 32, 48), tol=1e-4)
            self.assertTrue(rep48["exact_argmax_verified"], f"{label} failed k=48: {rep48}")


# =============================================================================
# 4. Hardware Profiles, 248,320-Vocab Bandwidth Model, Runtime Attach & Telemetry
# =============================================================================
class ProfilesRuntimeAttachAndTelemetryTests(unittest.TestCase):
    def test_rtx5090_and_dgx_spark_profiles_and_248k_bandwidth_savings(self) -> None:
        self.assertEqual(select_hardware_profile("sm_120a"), PROFILE_RTX5090)
        self.assertEqual(select_hardware_profile("rtx5090"), PROFILE_RTX5090)
        self.assertEqual(select_hardware_profile("sm_121a"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile("dgx_spark"), PROFILE_DGX_SPARK)
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertGreater(PROFILE_DGX_SPARK.default_num_clusters, PROFILE_RTX5090.default_num_clusters)

        # Analytical 248,320 x 2048 BF16 (1.017 GB) bandwidth savings at 90%-95% pruning
        est_5090 = estimate_lmhead_bandwidth_savings(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            weight_bytes_per_elem=2,
            prune_ratio=0.92,
            num_clusters=512,
            subspace_rank=0,
            profile=PROFILE_RTX5090,
        )
        est_spark = estimate_lmhead_bandwidth_savings(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            weight_bytes_per_elem=2,
            prune_ratio=0.95,
            num_clusters=1024,
            subspace_rank=4,
            profile=PROFILE_DGX_SPARK,
        )
        self.assertEqual(est_5090["dense_bytes"], 248_320 * 2048 * 2)
        self.assertGreaterEqual(est_5090["bandwidth_reduction_x"], 10.0)
        self.assertLess(est_5090["stage1_est_us"], 20.0)
        self.assertGreaterEqual(est_spark["bandwidth_reduction_x"], 10.0)
        self.assertLess(est_spark["hier_est_ms"], 0.45)

    def test_attach_to_qwen4_runtime_both_class_and_instance_and_telemetry(self) -> None:
        w, h_all, _, _ = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=512, hidden_size=64, num_true_clusters=16, num_outliers=4, seed=99
        )
        lin = torch.nn.Linear(64, 512, bias=True)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w))
            lin.bias.zero_()

        mock_rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": ARCH_DGX_SPARK},
            model=types.SimpleNamespace(lm_head=lin),
        )
        # 1. Class-level drop-in attachment: `HierarchicalExactLMHead.attach_to_qwen4_runtime(runtime)`
        attach_info = HierarchicalExactLMHead.attach_to_qwen4_runtime(
            mock_rt, num_clusters=16, subspace_rank=2, auto_warmup=False
        )
        self.assertTrue(attach_info["attached"])
        self.assertEqual(attach_info["profile"], PROFILE_DGX_SPARK.name)
        self.assertIsInstance(mock_rt._hierarchical_lmhead, HierarchicalExactLMHead)
        self.assertTrue(callable(mock_rt.hierarchical_lmhead_telemetry))
        self.assertTrue(callable(mock_rt.hierarchical_lmhead_topk))
        self.assertTrue(callable(mock_rt.hierarchical_lmhead_argmax))

        rep = mock_rt._hierarchical_lmhead.verify_exactness(
            torch.from_numpy(h_all[:32]), k_values=(1, 8, 32), tol=1e-4
        )
        self.assertTrue(rep["exact_argmax_verified"])

        tel = mock_rt.hierarchical_lmhead_telemetry()
        for req_key in (
            "mean_prune_ratio",
            "bandwidth_reduction_x",
            "exact_argmax_verified",
            "cubin_launches",
        ):
            self.assertIn(req_key, tel)
        self.assertTrue(tel["exact_argmax_verified"])
        self.assertGreater(tel["mean_prune_ratio"], 0.5)
        self.assertGreater(tel["bandwidth_reduction_x"], 1.5)

        mock_rt._hierarchical_lmhead.detach_from_qwen4_runtime(mock_rt)
        self.assertIsNone(mock_rt._hierarchical_lmhead)

        # 2. Instance-level attachment
        head2 = HierarchicalExactLMHead.from_linear(lin, num_clusters=16, profile=PROFILE_RTX5090)
        info2 = head2.attach_to_qwen4_runtime(mock_rt, auto_warmup=False)
        self.assertTrue(info2["attached"])
        self.assertIs(mock_rt._hierarchical_lmhead, head2)


# =============================================================================
# 5. Live RTX 5090 (`sm_120a`, `< 12 MB` PEAK VRAM!) Verification & Benchmark
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required (skipped when CUDA_VISIBLE_DEVICES='')")
class LiveRTX5090CubinVerificationAndBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def tearDown(self) -> None:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def test_live_rtx5090_224_queries_bf16_exactness_and_under_12mb_vram(self) -> None:
        # V=8192, D=256 BF16 = 4.0 MB weight -> total peak VRAM strictly < 12 MB!
        w, h_all, h_clust, _ = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=8192,
            hidden_size=256,
            num_true_clusters=96,
            num_outliers=24,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.18,
            intra_noise_scale=0.02,
            seed=2026,
        )
        w_bf16_cpu = torch.from_numpy(w).to(dtype=torch.bfloat16)
        head = HierarchicalExactLMHead.from_weight(
            w_bf16_cpu, num_clusters=128, subspace_rank=0, kmeans_iters=10, profile=PROFILE_RTX5090
        )
        head.index = head.index.to_device("cuda")
        warm = head.warmup(verify_dual_arch=True)
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in HIERARCHICAL_LMHEAD_CUBIN_KERNELS:
                self.assertTrue(warm[arch][kname]["zero_spill"])
                self.assertEqual(warm[arch][kname]["lmem_bytes"], 0)

        h_gpu = torch.from_numpy(h_all).to(device="cuda", dtype=torch.float32)
        rep = head.verify_exactness(h_gpu, k_values=(1, 8, 32), tol=1e-4)
        self.assertEqual(rep["argmax_mismatches"], 0, rep)
        self.assertEqual(rep["topk_set_mismatches"], 0, rep)
        self.assertLessEqual(rep["max_abs_err"], 1e-4, rep)
        self.assertTrue(rep["exact_argmax_verified"], rep)

        # Verify >= 75%-95% prune ratio on the 160 clustered semantic queries
        _, _, st_clust = head.forward_topk(h_gpu[: len(h_clust)], k=1, return_stats=True)
        self.assertEqual(st_clust["backend"], "blackwell_cubin")
        self.assertGreaterEqual(st_clust["prune_ratio"], 0.85, st_clust)

        # Verify telemetry reflects real .cubin launches and zero CPU fallbacks
        tel = head.telemetry()
        self.assertGreater(tel["cubin_launches"], 0)
        self.assertEqual(tel["cpu_fallback_calls"], 0)
        self.assertTrue(tel["exact_argmax_verified"])
        self.assertTrue(tel["zero_spill_verified"])
        self.assertGreater(tel["bandwidth_reduction_x"], 3.0)

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")

    def test_live_rtx5090_all_dtypes_subspace_batched_m1_to_16_and_odd_d(self) -> None:
        w, h_all, _, _ = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=2048,
            hidden_size=256,
            num_true_clusters=48,
            num_outliers=8,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.35,
            intra_noise_scale=0.02,
            seed=314,
        )
        rng = np.random.default_rng(314)
        bias = rng.standard_normal((2048,)).astype(np.float32) * 0.25
        bias[13] = 10.0
        h_m16 = torch.from_numpy(h_all[:16]).to(device="cuda", dtype=torch.float32)
        h_bf16 = h_m16.to(dtype=torch.bfloat16)

        w_fp8_r, sc_r = quantize_weight_fp8_e4m3(torch.from_numpy(w), per_row=True)
        w_fp8_t, sc_t = quantize_weight_fp8_e4m3(torch.from_numpy(w), per_row=False)

        for label, w_cpu, sc, b_in, srank, h_in in (
            ("FP32-s0", torch.from_numpy(w), None, bias, 0, h_m16),
            ("BF16-s4", torch.from_numpy(w).to(torch.bfloat16), None, bias, 4, h_bf16),
            ("FP16-s4", torch.from_numpy(w).to(torch.float16), None, None, 4, h_m16),
            ("FP8-row-s4", w_fp8_r, sc_r, bias, 4, h_m16),
            ("FP8-tensor-s0", w_fp8_t, sc_t, None, 0, h_m16),
        ):
            head = HierarchicalExactLMHead.from_weight(
                w_cpu, bias=b_in, row_scales=sc, num_clusters=48, subspace_rank=srank, kmeans_iters=8
            )
            head.index = head.index.to_device("cuda")
            for m_test in (1, 4, 8, 16):
                rep = head.verify_exactness(h_in[:m_test], k_values=(1, 8, 32, 48), tol=1e-4)
                self.assertTrue(rep["exact_argmax_verified"], f"{label} M={m_test}: {rep}")
            del head

        # Odd hidden size D=131 across all 4 dtypes on live GPU
        w_odd = rng.standard_normal((512, 131)).astype(np.float32) * 0.5
        h_odd = torch.from_numpy(rng.standard_normal((8, 131)).astype(np.float32)).to("cuda")
        w_odd_fp8, sc_odd = quantize_weight_fp8_e4m3(torch.from_numpy(w_odd), per_row=True)
        for label, w_cpu, sc in (
            ("odd-FP32", torch.from_numpy(w_odd), None),
            ("odd-BF16", torch.from_numpy(w_odd).to(torch.bfloat16), None),
            ("odd-FP16", torch.from_numpy(w_odd).to(torch.float16), None),
            ("odd-FP8", w_odd_fp8, sc_odd),
        ):
            head = HierarchicalExactLMHead.from_weight(
                w_cpu, row_scales=sc, num_clusters=16, subspace_rank=2, kmeans_iters=6
            )
            head.index = head.index.to_device("cuda")
            rep = head.verify_exactness(h_odd, k_values=(1, 8, 32), tol=1e-4)
            self.assertTrue(rep["exact_argmax_verified"], f"{label}: {rep}")
            del head

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")

    def test_live_rtx5090_cudagraph_invariance_latency_and_real_speedup(self) -> None:
        # V=6144, D=256 BF16 = 3.0 MB weight (stays strictly < 12 MB even with PyTorch's 8 MB cuBLAS workspace!)
        w, _, h_clust, _ = _make_clustered_powerlaw_vocab_and_queries(
            vocab_size=6144,
            hidden_size=256,
            num_true_clusters=96,
            num_outliers=0,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.15,
            intra_noise_scale=0.02,
            seed=2027,
        )
        w_bf16_cpu = torch.from_numpy(w).to(dtype=torch.bfloat16)
        head = HierarchicalExactLMHead.from_weight(
            w_bf16_cpu, num_clusters=96, subspace_rank=0, kmeans_iters=8, profile=PROFILE_RTX5090
        )
        head.index = head.index.to_device("cuda")
        head.warmup()

        h_static = torch.from_numpy(h_clust[:1]).to(device="cuda", dtype=torch.float32).contiguous()
        h_q2 = torch.from_numpy(h_clust[1:2]).to(device="cuda", dtype=torch.float32).contiguous()
        h_bf16 = h_static.to(dtype=torch.bfloat16).contiguous()

        # Verify exactness before CUDAGraph capture
        ref_v0, ref_i0 = head.dense_reference_topk(h_static, k=1)
        ref_v1, ref_i1 = head.dense_reference_topk(h_q2, k=1)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(5):
                head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)
                torch.nn.functional.linear(h_bf16, head.index.w_sorted).float().topk(1, dim=-1)
        stream.synchronize()

        # Capture 100% zero-CPU-sync 2-stage Branch-and-Bound inside CUDAGraph (1-step for replay parity)
        g_hier = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_hier, stream=stream):
            ov_g, oi_g = head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)

        # Unrolled 16x graphs eliminate Windows WDDM inter-graph submission idle gaps for true silicon timing
        b_unroll = 16
        sp = head._ensure_gpu_scratchpad(h_static.device)
        g_k1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_k1, stream=stream):
            for _ in range(b_unroll):
                head.engine.launch_cluster_bounds(
                    h=h_static,
                    index=head.index,
                    out_dots=sp.out_dots,
                    out_bounds=sp.out_bounds,
                    out_h_norm=sp.out_h_norm,
                    select_seeds=True,
                    seed_starts=sp.seed_starts,
                    seed_prefix=sp.seed_prefix,
                    seed_cids=sp.seed_cids,
                    seed_meta=sp.seed_meta,
                    arrival=sp.arrival_k1,
                    k_seed_rows=1,
                    min_seed_clusters=1,
                    profile=head.profile,
                )

        g_hier_bench = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_hier_bench, stream=stream):
            for _ in range(b_unroll):
                head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)

        # Capture dense baseline reusing same w_sorted tensor (0 extra weight VRAM!)
        g_dense = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dense, stream=stream):
            for _ in range(b_unroll):
                _ = torch.nn.functional.linear(h_bf16, head.index.w_sorted).float().topk(1, dim=-1)
        stream.synchronize()

        # Replay bit-exactness across two DIFFERENT hidden queries written into static buffer!
        g_hier.replay()
        torch.cuda.synchronize()
        self.assertEqual(int(oi_g[0, 0].item()), int(ref_i0[0, 0]))
        self.assertLessEqual(abs(float(ov_g[0, 0].item()) - float(ref_v0[0, 0])), 1e-4)

        h_static.copy_(h_q2)
        g_hier.replay()
        torch.cuda.synchronize()
        self.assertEqual(int(oi_g[0, 0].item()), int(ref_i1[0, 0]))
        self.assertLessEqual(abs(float(ov_g[0, 0].item()) - float(ref_v1[0, 0])), 1e-4)

        # Warm GPU clocks & measure real RTX 5090 silicon latencies via CUDA Events
        for g in (g_k1, g_hier_bench, g_dense):
            g.replay()
        torch.cuda.synchronize()

        n_iters = 40
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

        ev0.record()
        for _ in range(n_iters):
            g_k1.replay()
        ev1.record()
        torch.cuda.synchronize()
        k1_us = ev0.elapsed_time(ev1) * 1000.0 / (n_iters * b_unroll)

        ev0.record()
        for _ in range(n_iters):
            g_hier_bench.replay()
        ev1.record()
        torch.cuda.synchronize()
        hier_us = ev0.elapsed_time(ev1) * 1000.0 / (n_iters * b_unroll)

        ev0.record()
        for _ in range(n_iters):
            g_dense.replay()
        ev1.record()
        torch.cuda.synchronize()
        dense_us = ev0.elapsed_time(ev1) * 1000.0 / (n_iters * b_unroll)

        speedup = dense_us / max(hier_us, 1e-6)
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        self.assertLess(k1_us, 20.0, f"Kernel 1 latency {k1_us:.2f} us exceeded < 20 us target!")
        self.assertGreater(
            speedup,
            1.5,
            f"Expected real GPU speedup > 1.5x vs dense GEMV, got {speedup:.2f}x "
            f"(hier={hier_us:.2f} us vs dense={dense_us:.2f} us)",
        )
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")


if __name__ == "__main__":
    unittest.main()
