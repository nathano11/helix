"""Wave 42E Tests: Compression-Time FP8 + Spherical-Cap Branch-and-Bound `lm_head` Co-Design (`.hlx_lmhead`).

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090
(`sm_120a`, strictly `< 12 MB` peak VRAM):
  1. Strict LF (`CR=0`), trailing newline, zero unregistered env tokens, strictly lazy
     `"torch"`, `"triton"`, `"transformers"` imports in fresh subprocesses, and strictly
     zero-torch CLI (`--help`, `--verify-only`, `--build`).
  2. Dual-silicon profiles (`rtx5090_sm120a` `C=512`, `dgx_spark_sm121a` `C=1024`) and
     `248,320 x 2048` (`1.017 GB` BF16) analytical footprint (`~508 MB` FP8, `< 6 MB`
     index metadata, `15x-34x` DRAM cut -> `< 0.04 ms` RTX 5090, `< 0.35 ms` DGX Spark).
  3. Per-row OCP FP8 E4M3fn compression (`oos_cos >= 0.9995`, `>= 99.9%` BF16 top-1 parity,
     `~2.0x` VRAM cut) + fail-closed FP16 outlier-row protection for any row `< 0.999` +
     `LMHeadIQGateViolationError` enforcement + full FP16 fallback edge case.
  4. Dual-SHA-256 `.hlx_lmhead` (`b"HLXLMHD1"`) atomic save, zero-copy mmap load (`< 50 ms`),
     comprehensive 1-byte corruption rejection across every header/padding/payload region,
     truncation/append rejection, and shape/profile/fingerprint mismatch rejection
     (fail-closed `LMHeadArtifactIntegrityError`).
  5. Seamless Wave 41B `HierarchicalExactLMHead` handoff (`to_hierarchical_lmhead(device=...)`),
     100.000% exact argmax & top-`k` (`k=1, 8, 32`) parity across spherical-cap, shared-global
     Top-4 SVD, per-cluster Top-4 SVD, bias, exact ties, and hybrid FP16 outlier banks, plus
     drop-in `CompressedLMHeadBnBLoader.attach_to_qwen4_runtime(runtime)` (class & instance).
  6. Live RTX 5090 (`sm_120a`, strictly `< 12 MB` peak VRAM): build -> save -> corrupt-test ->
     load (`< 50 ms`) -> live Wave 41B `.cubin` exact queries (`100.000%` argmax & top-k match,
     `>= 85%` cluster prune, `~2.0x` VRAM cut, zero-spill `sm_120a` + `sm_121a`, `CUDAGraph`
     replay bit-exactness, and real measured GPU speedup vs dense BF16!).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

from qwen_learning.blackwell_compressed_lmhead_bnb_codesign import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CODESIGN_PROFILE_DGX_SPARK,
    CODESIGN_PROFILE_RTX5090,
    CODESIGN_PROFILE_RTX5090_PER_CLUSTER_SVD,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_MIN_OOS_COS,
    DEFAULT_ROW_MIN_COS,
    DEFAULT_VOCAB_SIZE,
    HLX_LMHEAD_ALIGNMENT,
    HLX_LMHEAD_HEADER_BYTES,
    HLX_LMHEAD_HEADER_STRUCT,
    HLX_LMHEAD_MAGIC,
    SUBSPACE_MODE_PER_CLUSTER,
    SUBSPACE_MODE_SHARED_GLOBAL,
    CompressedHierarchicalExactLMHead,
    CompressedLMHeadArtifact,
    CompressedLMHeadBnBBuilder,
    CompressedLMHeadBnBLoader,
    CompressedLMHeadRuntimeProxy,
    LMHeadArtifactIntegrityError,
    LMHeadFingerprintMismatchError,
    LMHeadIQGateViolationError,
    build_compressed_lmhead_bnb_artifact,
    compress_lmhead_to_fp8_with_outlier_protection,
    compute_lmhead_config_fingerprint,
    estimate_compressed_lmhead_footprint,
    load_hlx_lmhead_artifact,
    save_hlx_lmhead_artifact,
    select_codesign_profile,
    verify_hlx_lmhead_file,
)
from qwen_learning.blackwell_hierarchical_lmhead_cubin import (
    HIERARCHICAL_LMHEAD_CUBIN_KERNELS,
    HierarchicalExactLMHead,
    is_cuda_visible_env_enabled,
    ref_lmhead_cluster_bounds_f32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_compressed_lmhead_bnb_codesign.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _make_clustered_lmhead_and_queries(
    *,
    vocab_size: int = 4096,
    hidden_size: int = 256,
    num_true_clusters: int = 64,
    num_outliers: int = 16,
    cluster_norm: float = 3.0,
    intra_subspace_rank: int = 3,
    intra_subspace_scale: float = 0.16,
    intra_noise_scale: float = 0.02,
    inject_fp8_extreme_rows: tuple[int, ...] = (),
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic clustered/power-law `lm_head` + 224 semantic/adversarial queries.

    When `inject_fp8_extreme_rows` is non-empty, injects extreme dynamic-range heavy-tailed
    rows at those exact token IDs whose per-row FP8 E4M3fn cosine drops far below `0.999`
    (guaranteed to trigger fail-closed FP16 outlier-row protection!).
    """
    rng = np.random.default_rng(seed)
    n_main = vocab_size - num_outliers
    min_sz = max(1, min(24, n_main // num_true_clusters))
    raw_weights = rng.pareto(1.4, size=num_true_clusters) + 0.6
    sizes = np.maximum(min_sz, (raw_weights / raw_weights.sum() * n_main).astype(int))
    diff = n_main - int(sizes.sum())
    if diff > 0:
        sizes[0] += diff
    elif diff < 0:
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

    # Global anisotropic directions plus per-cluster local spread
    g_u = rng.standard_normal((4, hidden_size)).astype(np.float32)
    g_u /= np.linalg.norm(g_u, axis=1, keepdims=True)

    rows: list[np.ndarray] = []
    for ci, sz in enumerate(sizes):
        c_vec = centers[ci]
        c_hat = c_vec / np.maximum(np.linalg.norm(c_vec), np.float32(1e-12))
        if intra_subspace_rank > 0:
            u = rng.standard_normal((intra_subspace_rank, hidden_size)).astype(np.float32)
            # Project intra-cluster directions tangent to centroid (realistic hyperspherical embeddings!)
            u = u - (u @ c_hat)[:, None] * c_hat[None, :]
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), np.float32(1e-12))
            coeff = rng.standard_normal((int(sz), intra_subspace_rank)).astype(np.float32) * np.float32(
                intra_subspace_scale
            )
            g_tan = g_u - (g_u @ c_hat)[:, None] * c_hat[None, :]
            g_tan /= np.maximum(np.linalg.norm(g_tan, axis=1, keepdims=True), np.float32(1e-12))
            g_coeff = rng.standard_normal((int(sz), 4)).astype(np.float32) * np.float32(intra_subspace_scale * 0.4)
            spread = coeff @ u + g_coeff @ g_tan
        else:
            spread = np.zeros((int(sz), hidden_size), dtype=np.float32)
        # Full-D tangent token-specific direction gives distinct token margins (realistic LLM vocab!)
        # while staying on a tight spherical cap of radius ~0.48 << cluster_norm=3.0!
        tok_dir = rng.standard_normal((int(sz), hidden_size)).astype(np.float32)
        tok_dir = tok_dir - (tok_dir @ c_hat)[:, None] * c_hat[None, :]
        tok_dir /= np.maximum(np.linalg.norm(tok_dir, axis=1, keepdims=True), np.float32(1e-12))
        delta = spread + tok_dir * np.float32(max(0.42, intra_noise_scale * 20.0))
        d_norms = np.linalg.norm(delta, axis=1, keepdims=True)
        cap_r = np.float32(0.50)
        delta = np.where(d_norms > 1e-8, delta / np.maximum(d_norms, np.float32(1e-8)) * cap_r, delta)
        rows.append(c_vec[None, :] + delta)

    if num_outliers > 0:
        outliers = rng.standard_normal((num_outliers, hidden_size)).astype(np.float32)
        outliers /= np.linalg.norm(outliers, axis=1, keepdims=True)
        outliers *= np.float32(cluster_norm * 1.4)
        rows.append(outliers)
    else:
        outliers = centers[:1]

    w = np.vstack(rows).astype(np.float32)
    # Deterministic duplicate rows to stress lowest-ID tie-breaking
    w[11] = w[7].copy()
    w[103] = w[7].copy()
    rng.shuffle(w)

    # Inject analytical worst-case FP8 E4M3fn midpoint rows (cos ~ 0.9983 < 0.999 in FP8,
    # while FP16 preserves them at cos > 0.999999) to exercise fail-closed FP16 outlier protection!
    for tok_id in inject_fp8_extreme_rows:
        row = np.zeros((hidden_size,), dtype=np.float32)
        row[0] = np.float32(448.0)
        n_rem = hidden_size - 1
        n_a = n_rem // 2
        row[1 : 1 + n_a] = np.float32(271.5)  # rounds down to 256.0 (-5.7%)
        row[1 + n_a :] = np.float32(272.5)  # rounds up to 288.0 (+5.7%)
        signs = rng.choice([-1.0, 1.0], size=hidden_size).astype(np.float32)
        row = row * signs
        row = row / np.linalg.norm(row) * np.float32(cluster_norm * 1.25)
        w[int(tok_id)] = row

    # 160 clustered semantic queries aligned with specific vocabulary tokens (realistic LLM decode margin!)
    # Exclude exact duplicate rows and outlier rows from clean semantic targets
    excl = set(inject_fp8_extreme_rows)
    w_norms = np.linalg.norm(w, axis=1)
    # Exclude duplicate rows (same vector as another row)
    valid_targets = [i for i in range(vocab_size) if i not in excl and w_norms[i] < cluster_norm * 1.2]
    h_clust_list: list[np.ndarray] = []
    for i in range(160):
        tid = valid_targets[(i * 17 + 3) % len(valid_targets)]
        q = w[tid] + rng.standard_normal(hidden_size).astype(np.float32) * np.float32(0.004)
        h_clust_list.append(q)
    h_clust = np.stack(h_clust_list, axis=0).astype(np.float32)

    # 64 adversarial queries (including queries pointing straight at any injected FP16 outlier rows!)
    h_adv_list: list[np.ndarray] = []
    for i in range(16):
        if inject_fp8_extreme_rows and i < len(inject_fp8_extreme_rows):
            tid = int(inject_fp8_extreme_rows[i])
            h_adv_list.append(w[tid] * np.float32(1.15) + rng.standard_normal(hidden_size).astype(np.float32) * np.float32(0.02))
        else:
            h_adv_list.append(
                outliers[i % len(outliers)] * np.float32(1.1)
                + rng.standard_normal(hidden_size).astype(np.float32) * np.float32(0.04)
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
        h_adv_list.append(centers[(i * 5) % num_true_clusters] * np.float32(3.5))
    for i in range(5):
        h_adv_list.append(centers[(i * 3) % num_true_clusters] * np.float32(1e-4))
    h_adv_list.append(np.zeros((hidden_size,), dtype=np.float32))
    h_adv = np.stack(h_adv_list, axis=0).astype(np.float32)

    h_all = np.vstack([h_clust, h_adv]).astype(np.float32)
    return w, h_all, h_clust, h_adv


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
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports / CLI
# =============================================================================
class HygieneLazyImportAndCLITests(unittest.TestCase):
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
            "import qwen_learning.blackwell_compressed_lmhead_bnb_codesign as m; "
            "est_5090 = m.estimate_compressed_lmhead_footprint(profile=m.CODESIGN_PROFILE_RTX5090, prune_ratio=0.95); "
            "est_spark = m.estimate_compressed_lmhead_footprint(profile=m.CODESIGN_PROFILE_DGX_SPARK, prune_ratio=0.95); "
            "assert est_5090['disk_index_mb'] < 6.0, est_5090; "
            "assert est_5090['est_bnb_fp8_ms'] < 0.04, est_5090; "
            "assert est_spark['est_bnb_fp8_ms'] < 0.35, est_spark; "
            "fp = m.compute_lmhead_config_fingerprint("
            "vocab_size=248320, hidden_size=2048, num_clusters=512, subspace_rank=4, "
            "subspace_mode='shared_global', profile_name='rtx5090_sm120a', has_bias=False, "
            "min_oos_cos=0.9995, row_min_cos=0.999); "
            "assert len(fp) == 64; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
            "print('LAZY_LMHEAD_CODESIGN_OK')"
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
        self.assertIn("LAZY_LMHEAD_CODESIGN_OK", proc.stdout)

    def test_cli_help_build_and_zero_torch_verify_only_with_tamper_rejection(self) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

        # 1. Zero-torch --help
        help_code = (
            "import sys; "
            "import qwen_learning.blackwell_compressed_lmhead_bnb_codesign as m; "
            "rc = 0\n"
            "try:\n"
            "    m.main(['--help'])\n"
            "except SystemExit as e:\n"
            "    rc = int(e.code)\n"
            "assert rc == 0\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'triton' not in sys.modules\n"
            "assert 'transformers' not in sys.modules\n"
            "print('CLI_HELP_ZERO_TORCH_OK')"
        )
        p_help = subprocess.run(
            [sys.executable, "-c", help_code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(p_help.returncode, 0, f"stdout={p_help.stdout}\nstderr={p_help.stderr}")
        self.assertIn("CLI_HELP_ZERO_TORCH_OK", p_help.stdout)

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-cli-") as td:
            out_path = Path(td) / "lm_head_rtx5090_sm120a.hlx_lmhead"

            # 2. CLI --build --synthetic --json
            p_build = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "qwen_learning.blackwell_compressed_lmhead_bnb_codesign",
                    "--build",
                    "--synthetic",
                    "--synthetic-vocab",
                    "1024",
                    "--synthetic-hidden",
                    "128",
                    "--num-clusters",
                    "32",
                    "--subspace-rank",
                    "4",
                    "--output",
                    str(out_path),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p_build.returncode, 0, f"stdout={p_build.stdout}\nstderr={p_build.stderr}")
            built = json.loads(p_build.stdout)
            self.assertTrue(built["built"])
            self.assertEqual(built["vocab_size"], 1024)
            self.assertEqual(built["hidden_size"], 128)
            self.assertTrue(out_path.is_file())

            # 3. Strictly zero-torch --verify-only in fresh subprocess
            verify_code = (
                "import json, sys; "
                "import qwen_learning.blackwell_compressed_lmhead_bnb_codesign as m; "
                f"rc = m.main(['--verify-only', '--artifact', {str(out_path)!r}, "
                f"'--expected-vocab-size', '1024', '--expected-hidden-size', '128', "
                f"'--expected-fingerprint', {built['config_fingerprint']!r}, '--json']); "
                "assert rc == 0, f'verify rc={rc}'; "
                "assert 'torch' not in sys.modules, 'torch imported during --verify-only!'; "
                "assert 'triton' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "print('CLI_VERIFY_ZERO_TORCH_OK')"
            )
            p_ver = subprocess.run(
                [sys.executable, "-c", verify_code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p_ver.returncode, 0, f"stdout={p_ver.stdout}\nstderr={p_ver.stderr}")
            self.assertIn("CLI_VERIFY_ZERO_TORCH_OK", p_ver.stdout)

            # 4. Corrupt 1 byte in payload -> --verify-only MUST exit non-zero fail-closed!
            corrupt_path = Path(td) / "corrupt.hlx_lmhead"
            raw = bytearray(out_path.read_bytes())
            raw[-17] ^= 0x01
            corrupt_path.write_bytes(bytes(raw))
            p_bad = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "qwen_learning.blackwell_compressed_lmhead_bnb_codesign",
                    "--verify-only",
                    "--artifact",
                    str(corrupt_path),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p_bad.returncode, 1)
            bad_rec = json.loads(p_bad.stdout)
            self.assertFalse(bad_rec["verified"])
            self.assertEqual(bad_rec["error_type"], "LMHeadArtifactIntegrityError")


# =============================================================================
# 2. Dual-Silicon Profiles & Qwen4 `248,320 x 2048` Analytical Footprint
# =============================================================================
class DualSiliconProfileAndFootprintTests(unittest.TestCase):
    def test_qwen4_full_vocab_footprint_rtx5090_and_dgx_spark(self) -> None:
        self.assertEqual(select_codesign_profile("sm_120a").default_num_clusters, 512)
        self.assertEqual(select_codesign_profile("sm_121a").default_num_clusters, 1024)
        self.assertEqual(select_codesign_profile("spark").thermal_cap_c, 75.0)

        est_5090 = estimate_compressed_lmhead_footprint(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            profile=CODESIGN_PROFILE_RTX5090,
            prune_ratio=0.95,
        )
        # 1.017 GB BF16 -> ~508 MB FP8 + < 6 MB index -> ~500 MB saved, 20x+ DRAM cut, < 0.04 ms!
        self.assertGreater(est_5090["bf16_mb"], 1015.0)
        self.assertLess(est_5090["fp8_weight_mb"], 512.0)
        self.assertLess(est_5090["disk_index_mb"], 6.0, est_5090)
        self.assertGreater(est_5090["vram_saved_vs_bf16_mb"], 480.0, est_5090)
        self.assertGreaterEqual(est_5090["dram_reduction_vs_bf16_x"], 15.0, est_5090)
        self.assertLess(est_5090["est_bnb_fp8_ms"], 0.04, est_5090)

        est_spark = estimate_compressed_lmhead_footprint(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            profile=CODESIGN_PROFILE_DGX_SPARK,
            prune_ratio=0.95,
        )
        self.assertEqual(est_spark["num_clusters"], 1024)
        self.assertEqual(est_spark["subspace_rank"], 4)
        self.assertGreater(est_spark["vram_saved_vs_bf16_mb"], 460.0, est_spark)
        self.assertGreaterEqual(est_spark["dram_reduction_vs_bf16_x"], 15.0, est_spark)
        self.assertLess(est_spark["est_bnb_fp8_ms"], 0.35, est_spark)


# =============================================================================
# 3. FP8 Compression, Fail-Closed FP16 Outlier Protection & IQ Gate
# =============================================================================
class FP8CompressionAndOutlierProtectionTests(unittest.TestCase):
    def test_bf16_to_fp8_oos_cos_top1_parity_and_2x_vram_cut(self) -> None:
        w, _, h_clust, _ = _make_clustered_lmhead_and_queries(
            vocab_size=4096,
            hidden_size=256,
            num_true_clusters=64,
            num_outliers=16,
            seed=2026,
        )
        w_bf16 = torch.from_numpy(w).to(dtype=torch.bfloat16)
        res = compress_lmhead_to_fp8_with_outlier_protection(
            w_bf16,
            calibration_hidden=h_clust,
            min_oos_cos=DEFAULT_MIN_OOS_COS,
            row_min_cos=DEFAULT_ROW_MIN_COS,
            seed=2026,
        )
        self.assertGreaterEqual(res.oos_cos, DEFAULT_MIN_OOS_COS, res.summary())
        self.assertGreaterEqual(res.min_effective_row_cos, DEFAULT_ROW_MIN_COS, res.summary())
        self.assertGreaterEqual(res.bf16_top1_parity, 0.999, res.summary())
        self.assertGreaterEqual(res.compression_ratio_x, 1.9, res.summary())
        self.assertEqual(res.outlier_count, 0, res.summary())

    def test_fail_closed_fp16_outlier_protection_triggers_for_rows_below_0999(self) -> None:
        injected = (5, 42, 137, 511, 1024, 2000)
        w, h_all, _, _ = _make_clustered_lmhead_and_queries(
            vocab_size=2048,
            hidden_size=256,
            num_true_clusters=32,
            num_outliers=8,
            inject_fp8_extreme_rows=injected,
            seed=777,
        )
        res = compress_lmhead_to_fp8_with_outlier_protection(
            w,
            calibration_hidden=h_all,
            min_oos_cos=DEFAULT_MIN_OOS_COS,
            row_min_cos=DEFAULT_ROW_MIN_COS,
            seed=777,
        )
        out_set = set(res.outlier_token_ids.tolist())
        for tid in injected:
            self.assertIn(tid, out_set, f"Outlier row {tid} was NOT promoted to FP16 protection!")
        self.assertGreaterEqual(res.initial_row_outliers, len(injected))
        self.assertEqual(res.fp8_vocab_size + res.outlier_count, 2048)
        self.assertEqual(len(set(res.fp8_orig_token_ids.tolist()) & out_set), 0)
        self.assertGreaterEqual(res.min_effective_row_cos, DEFAULT_ROW_MIN_COS, res.summary())
        self.assertGreaterEqual(res.oos_cos, DEFAULT_MIN_OOS_COS, res.summary())

        # Verify fail-closed LMHeadIQGateViolationError when unattainable threshold is demanded without fallback
        with self.assertRaises(LMHeadIQGateViolationError):
            compress_lmhead_to_fp8_with_outlier_protection(
                w,
                calibration_hidden=h_all,
                min_oos_cos=0.99999999,
                row_min_cos=0.999,
                max_outlier_fraction=0.0,
                allow_full_fp16_fallback=False,
                fail_closed_iq_gate=True,
                seed=777,
            )

    def test_all_fp16_fallback_preserves_exact_parity(self) -> None:
        w, h_all, _, _ = _make_clustered_lmhead_and_queries(
            vocab_size=256,
            hidden_size=64,
            num_true_clusters=8,
            num_outliers=0,
            seed=99,
        )
        art = build_compressed_lmhead_bnb_artifact(
            w,
            num_clusters=8,
            subspace_rank=2,
            row_min_cos=0.99999,  # Forces all rows into FP16 fallback
            allow_full_fp16_fallback=True,
            seed=99,
        )
        self.assertTrue(art.all_fp16_fallback)
        self.assertEqual(art.outlier_count, 0)
        head = art.to_hierarchical_lmhead(device="cpu")
        rep = head.verify_exactness(h_all[:32], k_values=(1, 8, 32), tol=1e-4)
        self.assertTrue(rep["exact_argmax_verified"], rep)


# =============================================================================
# 4. Dual-SHA-256 `.hlx_lmhead` Format, 1-Byte Corruption & Fingerprint Checks
# =============================================================================
class DualSHA256FormatAndCorruptionTests(unittest.TestCase):
    def test_save_verify_load_under_50ms_and_1_byte_corruption_matrix(self) -> None:
        injected = (3, 77, 519)
        w, h_all, _, _ = _make_clustered_lmhead_and_queries(
            vocab_size=2048,
            hidden_size=128,
            num_true_clusters=32,
            num_outliers=8,
            inject_fp8_extreme_rows=injected,
            seed=42,
        )
        rng = np.random.default_rng(42)
        bias = rng.standard_normal((2048,)).astype(np.float32) * 0.2
        bias[19] = 6.0

        builder = CompressedLMHeadBnBBuilder(
            profile=CODESIGN_PROFILE_RTX5090,
            num_clusters=32,
            subspace_rank=4,
            subspace_mode=SUBSPACE_MODE_SHARED_GLOBAL,
            model_fingerprint="qwen4-35b-a3b-test-fp",
            seed=42,
        )

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-fmt-") as td:
            path = Path(td) / "lm_head_rtx5090_sm120a.hlx_lmhead"
            art_built, saved = builder.build_and_save(w, path, bias=bias, calibration_hidden=h_all[:32])
            self.assertEqual(saved, path)

            raw = path.read_bytes()
            self.assertEqual(raw[:8], HLX_LMHEAD_MAGIC)
            magic, ver, flags, hdr_len, pay_off, pay_len, _, _ = struct.unpack(
                HLX_LMHEAD_HEADER_STRUCT, raw[:HLX_LMHEAD_HEADER_BYTES]
            )
            self.assertEqual(magic, b"HLXLMHD1")
            self.assertEqual(ver, 1)
            self.assertEqual(pay_off % HLX_LMHEAD_ALIGNMENT, 0)
            self.assertEqual(pay_off + pay_len, len(raw))

            # Verify + zero-copy mmap load in < 50 ms!
            vrec = verify_hlx_lmhead_file(
                path,
                expected_config_fingerprint=art_built.config_fingerprint,
                expected_model_fingerprint="qwen4-35b-a3b-test-fp",
                expected_vocab_size=2048,
                expected_hidden_size=128,
                expected_profile="rtx5090_sm120a",
            )
            self.assertTrue(vrec["verified"])
            self.assertLess(vrec["verify_time_ms"], 50.0)

            with load_hlx_lmhead_artifact(
                path,
                expected_config_fingerprint=art_built.config_fingerprint,
                expected_vocab_size=2048,
                expected_hidden_size=128,
                verify_integrity=True,
                copy_tensors=False,
            ) as loaded:
                self.assertTrue(loaded.is_mmap_backed)
                self.assertTrue(loaded.dual_sha256_verified)
                self.assertLess(loaded.load_time_ms, 50.0, f"load_time_ms={loaded.load_time_ms:.2f}")
                self.assertEqual(loaded.vocab_size, 2048)
                self.assertEqual(loaded.hidden_size, 128)
                self.assertGreaterEqual(loaded.outlier_count, len(injected))

            # Shape / fingerprint / profile mismatches MUST raise LMHeadArtifactIntegrityError!
            for bad_kwargs in (
                {"expected_vocab_size": 2049},
                {"expected_hidden_size": 129},
                {"expected_config_fingerprint": "0" * 64},
                {"expected_model_fingerprint": "wrong-model"},
                {"expected_profile": "dgx_spark_sm121a"},
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaises(LMHeadFingerprintMismatchError) as ctx:
                        verify_hlx_lmhead_file(path, **bad_kwargs)
                    self.assertIsInstance(ctx.exception, LMHeadArtifactIntegrityError)
                    with self.assertRaises(LMHeadArtifactIntegrityError):
                        load_hlx_lmhead_artifact(path, **bad_kwargs)

            # Systematic 1-byte corruption matrix covering EVERY section of the container!
            hdr_end = HLX_LMHEAD_HEADER_BYTES + hdr_len
            corrupt_positions: list[tuple[str, int]] = [
                ("magic_first", 0),
                ("magic_last", 7),
                ("format_version", 8),
                ("flags", 12),
                ("header_len", 16),
                ("payload_offset", 24),
                ("payload_len", 32),
                ("header_sha256", 44),
                ("payload_sha256", 76),
                ("json_manifest", HLX_LMHEAD_HEADER_BYTES + 15),
                ("payload_first", pay_off),
                ("payload_mid", pay_off + pay_len // 2),
                ("payload_last", len(raw) - 1),
            ]
            if pay_off > hdr_end:
                corrupt_positions.append(("header_zero_pad", hdr_end))

            for label, pos in corrupt_positions:
                with self.subTest(corruption=label, pos=pos):
                    mut = bytearray(raw)
                    mut[pos] ^= 0x01
                    cpath = Path(td) / f"bad_{label}.hlx_lmhead"
                    cpath.write_bytes(bytes(mut))
                    with self.assertRaises(LMHeadArtifactIntegrityError):
                        verify_hlx_lmhead_file(cpath)
                    with self.assertRaises(LMHeadArtifactIntegrityError):
                        load_hlx_lmhead_artifact(cpath)

            # Truncation (-1 B) and trailing garbage (+1 B) MUST fail closed!
            trunc_p = Path(td) / "trunc.hlx_lmhead"
            trunc_p.write_bytes(raw[:-1])
            with self.assertRaises(LMHeadArtifactIntegrityError):
                verify_hlx_lmhead_file(trunc_p)

            extra_p = Path(td) / "extra.hlx_lmhead"
            extra_p.write_bytes(raw + b"\x00")
            with self.assertRaises(LMHeadArtifactIntegrityError):
                verify_hlx_lmhead_file(extra_p)


# =============================================================================
# 5. CPU Wave 41B Handoff, Subspace Bounds Exactness & Runtime Attachment
# =============================================================================
class CPUWave41BHandoffAndRuntimeAttachTests(unittest.TestCase):
    def test_exact_argmax_and_topk_across_spherical_shared_and_per_cluster_svd_with_outliers(self) -> None:
        injected = (12, 88, 333, 999)
        w, h_all, h_clust, _ = _make_clustered_lmhead_and_queries(
            vocab_size=2048,
            hidden_size=128,
            num_true_clusters=32,
            num_outliers=12,
            inject_fp8_extreme_rows=injected,
            seed=31415,
        )
        rng = np.random.default_rng(31415)
        bias = rng.standard_normal((2048,)).astype(np.float32) * 0.15
        bias[25] = 2.0

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-cpu-") as td:
            for label, prof, srank, smode, use_bias in (
                ("spherical-s0", CODESIGN_PROFILE_RTX5090, 0, SUBSPACE_MODE_PER_CLUSTER, False),
                ("shared-svd-s4", CODESIGN_PROFILE_RTX5090, 4, SUBSPACE_MODE_SHARED_GLOBAL, True),
                ("per-cluster-svd-s4", CODESIGN_PROFILE_DGX_SPARK, 4, SUBSPACE_MODE_PER_CLUSTER, True),
            ):
                with self.subTest(mode=label):
                    b = CompressedLMHeadBnBBuilder(
                        profile=prof,
                        num_clusters=48,
                        subspace_rank=srank,
                        subspace_mode=smode,
                        seed=31415,
                    )
                    p = Path(td) / f"{label}.hlx_lmhead"
                    b.build_and_save(w, p, bias=bias if use_bias else None, calibration_hidden=h_clust[:32])

                    loader = CompressedLMHeadBnBLoader(p, verify_integrity=True)
                    head = loader.to_hierarchical_lmhead(device="cpu", release_mmap=True)
                    self.assertIsInstance(head, HierarchicalExactLMHead)
                    self.assertIsInstance(head, CompressedHierarchicalExactLMHead)
                    self.assertGreaterEqual(head.outlier_count, len(injected))

                    # Formal 0-violation check on FP8 cluster upper bounds
                    _, u_bounds, _ = ref_lmhead_cluster_bounds_f32(h_all[:48], head.index)
                    offsets = head.index.cluster_offsets
                    # Verify every FP8 cluster's max true logit <= U_c(h)
                    lut = np.empty((256,), dtype=np.float64)
                    for code in range(256):
                        sign = -1.0 if ((code >> 7) & 1) else 1.0
                        exp = (code >> 3) & 0xF
                        mant = code & 0x7
                        lut[code] = (
                            np.nan
                            if (exp == 15 and mant == 7)
                            else (sign * (mant / 8.0) * (2.0**-6) if exp == 0 else sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
                        )
                    w_fp8_dec = lut[head.index.w_sorted] * head.index.row_scales_sorted.astype(np.float64)[:, None]
                    fp8_logits = (h_all[:48].astype(np.float64) @ w_fp8_dec.T).astype(np.float32)
                    if use_bias:
                        fp8_logits = (fp8_logits + head.index.bias_sorted[None, :]).astype(np.float32)
                    for ci in range(head.index.num_clusters):
                        cmax = np.max(fp8_logits[:, int(offsets[ci]) : int(offsets[ci + 1])], axis=1)
                        self.assertTrue(
                            bool(np.all(cmax <= u_bounds[:, ci] + 1e-5)),
                            f"Upper bound violation in {label} cluster {ci}: max gap={float(np.max(cmax - u_bounds[:, ci])):.3e}",
                        )

                    # Full 224-query exact argmax & top-k (k=1, 8, 32) verification (NumPy & Torch CPU)
                    rep = head.verify_exactness(h_all, k_values=(1, 8, 32), tol=1e-4)
                    self.assertEqual(rep["argmax_mismatches"], 0, rep)
                    self.assertEqual(rep["topk_set_mismatches"], 0, rep)
                    self.assertLessEqual(rep["max_abs_err"], 1e-4, rep)
                    self.assertTrue(rep["exact_argmax_verified"], rep)

                    # Torch CPU tensor path including 3D [B, S, D] shape and 1D [D] shape
                    h_t = torch.from_numpy(h_all[:16])
                    tv, ti = head.forward_topk(h_t.view(2, 8, 128), k=8, verify_exact=True)
                    self.assertEqual(tuple(tv.shape), (2, 8, 8))
                    self.assertEqual(tuple(ti.shape), (2, 8, 8))
                    top1_id = head.argmax(h_t[0], verify_exact=True)
                    self.assertEqual(int(top1_id.item()), int(ti[0, 0, 0].item()))

                    # Prune ratio on clustered semantic queries >= 80%
                    _, _, st_c = head.forward_topk(h_clust, k=1, return_stats=True)
                    self.assertGreaterEqual(st_c["prune_ratio"], 0.80, st_c)

    def test_loader_attach_to_qwen4_runtime_class_instance_and_proxy_reclaim(self) -> None:
        w, h_all, h_clust, _ = _make_clustered_lmhead_and_queries(
            vocab_size=1024,
            hidden_size=128,
            num_true_clusters=16,
            num_outliers=4,
            inject_fp8_extreme_rows=(7, 513),
            seed=123,
        )
        w_bf16 = torch.from_numpy(w).to(dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-rt-") as td:
            model_dir = Path(td)
            art_path = model_dir / "lm_head_rtx5090_sm120a.hlx_lmhead"
            builder = CompressedLMHeadBnBBuilder(
                profile=CODESIGN_PROFILE_RTX5090,
                num_clusters=16,
                subspace_rank=4,
                seed=123,
            )
            builder.build_and_save(w_bf16, art_path, calibration_hidden=h_clust[:32])

            lin = torch.nn.Linear(128, 1024, bias=False)
            with torch.no_grad():
                lin.weight.copy_(w_bf16.float())
            lin = lin.to(dtype=torch.bfloat16)

            mock_rt = types.SimpleNamespace(
                model=types.SimpleNamespace(lm_head=lin),
                model_dir=str(model_dir),
                device="cpu",
                _hardware_profile={"arch": ARCH_RTX5090},
            )

            # 1. Class-level auto-discovery attachment!
            info = CompressedLMHeadBnBLoader.attach_to_qwen4_runtime(mock_rt, auto_warmup=False)
            self.assertTrue(info["attached"])
            self.assertTrue(info["dual_sha256_verified"])
            self.assertTrue(info["zero_startup_clustering"])
            self.assertLess(info["load_time_ms"], 50.0)
            self.assertEqual(mock_rt._hierarchical_lmhead_status, "ready")
            self.assertIsInstance(mock_rt._hierarchical_lmhead, HierarchicalExactLMHead)

            h_q = torch.from_numpy(h_all[:16])
            vals, ids = mock_rt.hierarchical_lmhead_topk(h_q, k=8, verify_exact=True)
            self.assertEqual(tuple(ids.shape), (16, 8))
            tel = mock_rt.compressed_lmhead_telemetry()
            for req in (
                "codesign_version",
                "artifact_load_time_ms",
                "dual_sha256_verified",
                "vram_compression_ratio_x",
                "oos_cos",
                "mean_prune_ratio",
                "exact_argmax_verified",
            ):
                self.assertIn(req, tel)
            self.assertTrue(tel["dual_sha256_verified"])
            self.assertTrue(tel["exact_argmax_verified"])

            # 2. Fail-closed runtime shape mismatch detection!
            wrong_lin = torch.nn.Linear(128, 999, bias=False)
            bad_rt = types.SimpleNamespace(
                model=types.SimpleNamespace(lm_head=wrong_lin),
                model_dir=str(model_dir),
                device="cpu",
                _hardware_profile={"arch": ARCH_RTX5090},
            )
            with self.assertRaises(LMHeadArtifactIntegrityError):
                CompressedLMHeadBnBLoader.attach_to_qwen4_runtime(bad_rt, auto_warmup=False)

            # 3. Instance-level attach with release_legacy_bf16_lmhead=True (VRAM reclaim proxy!)
            loader = CompressedLMHeadBnBLoader(art_path)
            info2 = loader.attach_to_qwen4_runtime(
                mock_rt,
                auto_warmup=False,
                release_legacy_bf16_lmhead=True,
            )
            self.assertGreater(info2["legacy_bf16_released_bytes"], 0)
            self.assertIsInstance(mock_rt.model.lm_head, CompressedLMHeadRuntimeProxy)
            dense_logits = mock_rt.model.lm_head(h_q[:4])
            self.assertEqual(tuple(dense_logits.shape), (4, 1024))
            ref_v, ref_i = mock_rt._hierarchical_lmhead.dense_reference_topk(h_q[:4], k=1)
            self.assertTrue(np.array_equal(dense_logits.argmax(dim=-1).numpy(), ref_i[:, 0]))
            self.assertLessEqual(float(np.max(np.abs(dense_logits.max(dim=-1).values.numpy() - ref_v[:, 0]))), 1e-4)


# =============================================================================
# 6. Live RTX 5090 (`sm_120a`, STRICTLY `< 12 MB` PEAK VRAM!) Verification
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required (skipped when CUDA_VISIBLE_DEVICES='')")
class LiveRTX5090CompressedLMHeadBnBTests(unittest.TestCase):
    def setUp(self) -> None:
        # Ensure CUDA context & PyTorch copy-kernel module are initialized before timing .hlx_lmhead GPU load
        _w = torch.zeros((1,), device="cuda", dtype=torch.float32)
        _w2 = _w.expand(2).contiguous()
        del _w, _w2
        torch.cuda.synchronize()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def tearDown(self) -> None:
        torch.cuda.synchronize()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        torch.cuda.empty_cache()

    def test_live_rtx5090_build_save_corrupt_load_under_50ms_and_cubin_exact_queries(self) -> None:
        # V=8192, D=256 BF16 = 4.0 MB -> FP8 = 2.0 MB -> peak GPU VRAM strictly < 12 MB!
        w, h_all, h_clust, _ = _make_clustered_lmhead_and_queries(
            vocab_size=8192,
            hidden_size=256,
            num_true_clusters=64,
            num_outliers=16,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.16,
            intra_noise_scale=0.02,
            seed=2026,
        )
        w_bf16_cpu = torch.from_numpy(w).to(dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-5090-") as td:
            art_path = Path(td) / "lm_head_rtx5090_sm120a.hlx_lmhead"
            builder = CompressedLMHeadBnBBuilder(
                profile=CODESIGN_PROFILE_RTX5090,
                num_clusters=96,
                subspace_rank=4,
                subspace_mode=SUBSPACE_MODE_SHARED_GLOBAL,
                kmeans_iters=10,
                seed=2026,
            )
            art, saved = builder.build_and_save(w_bf16_cpu, art_path, calibration_hidden=h_clust)
            cr = art.compression_receipt
            self.assertGreaterEqual(cr["oos_cos"], DEFAULT_MIN_OOS_COS, cr)
            self.assertGreaterEqual(cr["bf16_top1_parity"], 0.999, cr)
            self.assertGreaterEqual(cr["compression_ratio_x"], 1.9, cr)

            # Corrupt 1 byte -> fail-closed LMHeadArtifactIntegrityError!
            corrupt_path = Path(td) / "corrupt.hlx_lmhead"
            raw = bytearray(saved.read_bytes())
            raw[len(raw) // 2] ^= 0x80
            corrupt_path.write_bytes(bytes(raw))
            with self.assertRaises(LMHeadArtifactIntegrityError):
                CompressedLMHeadBnBLoader(corrupt_path).to_hierarchical_lmhead(device="cuda")

            # Instant load (< 50 ms!) directly onto RTX 5090 CUDA!
            loader = CompressedLMHeadBnBLoader(saved, verify_integrity=True)
            head = loader.to_hierarchical_lmhead(device="cuda", release_mmap=True)
            self.assertLess(head.load_time_ms, 50.0, f"GPU load_time_ms={head.load_time_ms:.2f}")
            self.assertIsInstance(head, HierarchicalExactLMHead)

            # Verify 0 B register spill on BOTH sm_120a and sm_121a
            warm = head.warmup(verify_dual_arch=True)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in HIERARCHICAL_LMHEAD_CUBIN_KERNELS:
                    self.assertTrue(warm[arch][kname]["zero_spill"])
                    self.assertEqual(warm[arch][kname]["lmem_bytes"], 0)

            # 224 live RTX 5090 Wave 41B .cubin exact queries
            h_gpu = torch.from_numpy(h_all).to(device="cuda", dtype=torch.float32)
            rep = head.verify_exactness(h_gpu, k_values=(1, 8, 32), tol=1e-4)
            self.assertEqual(rep["argmax_mismatches"], 0, rep)
            self.assertEqual(rep["topk_set_mismatches"], 0, rep)
            self.assertLessEqual(rep["max_abs_err"], 1e-4, rep)
            self.assertTrue(rep["exact_argmax_verified"], rep)

            # Verify >= 85% cluster prune on semantic clustered queries
            _, _, st_clust = head.forward_topk(h_gpu[: len(h_clust)], k=1, return_stats=True)
            self.assertEqual(st_clust["backend"], "blackwell_cubin")
            self.assertGreaterEqual(st_clust["prune_ratio"], 0.85, st_clust)

            tel = head.telemetry()
            self.assertGreater(tel["cubin_launches"], 0)
            self.assertEqual(tel["cpu_fallback_calls"], 0)
            self.assertTrue(tel["exact_argmax_verified"])
            self.assertTrue(tel["dual_sha256_verified"])
            self.assertGreater(tel["weight_vram_compression_ratio_x"], 1.9)
            self.assertGreater(tel["vram_compression_ratio_x"], 1.5)

            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")

    def test_live_rtx5090_fp16_outlier_protected_hybrid_exactness_and_under_12mb_vram(self) -> None:
        # V=4096, D=256 BF16 = 2.0 MB -> FP8 = 1.0 MB + 6 FP16 outlier rows -> strictly < 12 MB!
        injected = (4, 37, 259, 1021, 2222, 3555)
        w, h_all, h_clust, _ = _make_clustered_lmhead_and_queries(
            vocab_size=4096,
            hidden_size=256,
            num_true_clusters=48,
            num_outliers=8,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.14,
            intra_noise_scale=0.02,
            inject_fp8_extreme_rows=injected,
            seed=2027,
        )
        rng = np.random.default_rng(2027)
        bias = rng.standard_normal((4096,)).astype(np.float32) * 0.15
        bias[injected[0]] = 2.5

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-5090-out-") as td:
            art_out_p = Path(td) / "lm_head_hybrid.hlx_lmhead"
            b_out = CompressedLMHeadBnBBuilder(
                profile=CODESIGN_PROFILE_DGX_SPARK,
                num_clusters=96,
                subspace_rank=4,
                subspace_mode=SUBSPACE_MODE_PER_CLUSTER,
                kmeans_iters=8,
                seed=2027,
            )
            b_out.build_and_save(w, art_out_p, bias=bias, calibration_hidden=h_clust[:64])
            head_out = CompressedLMHeadBnBLoader(art_out_p).to_hierarchical_lmhead(
                device="cuda", profile=CODESIGN_PROFILE_RTX5090, release_mmap=True
            )
            self.assertGreaterEqual(head_out.outlier_count, len(injected))
            self.assertLess(head_out.load_time_ms, 50.0)

            h_gpu = torch.from_numpy(h_all).to(device="cuda", dtype=torch.float32)
            # Full 224 queries (including queries pointing directly at the FP16 outlier rows!)
            rep_out = head_out.verify_exactness(h_gpu, k_values=(1, 8, 32), tol=1e-4)
            self.assertEqual(rep_out["argmax_mismatches"], 0, rep_out)
            self.assertEqual(rep_out["topk_set_mismatches"], 0, rep_out)
            self.assertLessEqual(rep_out["max_abs_err"], 1e-4, rep_out)
            for m_b in (1, 4, 8, 16):
                rep_m = head_out.verify_exactness(h_gpu[160 : 160 + m_b], k_values=(1, 8), tol=1e-4)
                self.assertTrue(rep_m["exact_argmax_verified"], f"M={m_b}: {rep_m}")

            _, _, st_out = head_out.forward_topk(h_gpu[: len(h_clust)], k=1, return_stats=True)
            self.assertGreaterEqual(st_out["prune_ratio"], 0.85, st_out)
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")

    def test_live_rtx5090_cudagraph_replay_and_real_speedup_vs_bf16_under_12mb_vram(self) -> None:
        # V=6144, D=256 BF16 = 3.00 MiB -> FP8 = 1.50 MiB -> strictly < 12 MB even with cuBLAS workspace!
        w_clean, _, h_c2, _ = _make_clustered_lmhead_and_queries(
            vocab_size=6144,
            hidden_size=256,
            num_true_clusters=96,
            num_outliers=0,
            cluster_norm=3.0,
            intra_subspace_rank=3,
            intra_subspace_scale=0.14,
            intra_noise_scale=0.02,
            seed=2028,
        )
        w_bf16_cpu = torch.from_numpy(w_clean).to(dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="hlx-lmhead-5090-cg-") as td:
            art_p = Path(td) / "lm_head_fast.hlx_lmhead"
            b_fast = CompressedLMHeadBnBBuilder(
                profile=CODESIGN_PROFILE_RTX5090,
                num_clusters=96,
                subspace_rank=0,
                kmeans_iters=10,
                seed=2028,
            )
            b_fast.build_and_save(w_bf16_cpu, art_p, calibration_hidden=h_c2[:64])

            head = CompressedLMHeadBnBLoader(art_p).to_hierarchical_lmhead(device="cuda", release_mmap=True)
            head.warmup()
            self.assertEqual(head.outlier_count, 0)
            self.assertLess(head.load_time_ms, 50.0)

            h_static = torch.from_numpy(h_c2[:1]).to(device="cuda", dtype=torch.float32).contiguous()
            h_q2 = torch.from_numpy(h_c2[1:2]).to(device="cuda", dtype=torch.float32).contiguous()

            ref_v0, ref_i0 = head.dense_reference_topk(h_static, k=1)
            ref_v1, ref_i1 = head.dense_reference_topk(h_q2, k=1)

            stream = torch.cuda.Stream()
            pool = torch.cuda.graph_pool_handle()
            with torch.cuda.stream(stream):
                for _ in range(5):
                    head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)
            stream.synchronize()

            g_hier = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_hier, pool=pool, stream=stream):
                ov_g, oi_g = head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)

            b_unroll_hier = 16
            g_hier_bench = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_hier_bench, pool=pool, stream=stream):
                for _ in range(b_unroll_hier):
                    head.forward_topk(h_static, k=1, sync_stats=False, copy_output=False)
            stream.synchronize()

            # Dynamic-query CUDAGraph replay bit-exactness
            g_hier.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(oi_g[0, 0].item()), int(ref_i0[0, 0]))
            self.assertLessEqual(abs(float(ov_g[0, 0].item()) - float(ref_v0[0, 0])), 1e-4)

            h_static.copy_(h_q2)
            g_hier.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(oi_g[0, 0].item()), int(ref_i1[0, 0]))
            self.assertLessEqual(abs(float(ov_g[0, 0].item()) - float(ref_v1[0, 0])), 1e-4)

            # Warm GPU boost clocks before measuring exact silicon CUDA Event latency
            for _ in range(8):
                g_hier_bench.replay()
            torch.cuda.synchronize()
            n_iters = 40
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)

            ev0.record()
            for _ in range(n_iters):
                g_hier_bench.replay()
            ev1.record()
            torch.cuda.synchronize()
            hier_us = ev0.elapsed_time(ev1) * 1000.0 / (n_iters * b_unroll_hier)
            peak_bnb_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertLess(peak_bnb_mb, 6.0, f"FP8 BnB peak VRAM {peak_bnb_mb:.2f} MB exceeded 6 MB!")

            # Release BnB buffers & graph pool cleanly before measuring dense BF16 baseline (keeps peak < 12 MB!)
            del g_hier, g_hier_bench, ov_g, oi_g, head, pool
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()

            h_bf16 = h_static.to(dtype=torch.bfloat16).contiguous()
            w_bf16_gpu = w_bf16_cpu.to(device="cuda").contiguous()
            with torch.cuda.stream(stream):
                for _ in range(5):
                    torch.nn.functional.linear(h_bf16, w_bf16_gpu).float().topk(1, dim=-1)
            stream.synchronize()

            b_unroll_dense = 8
            g_dense_bf16 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dense_bf16, stream=stream):
                for _ in range(b_unroll_dense):
                    _ = torch.nn.functional.linear(h_bf16, w_bf16_gpu).float().topk(1, dim=-1)
            stream.synchronize()

            for _ in range(8):
                g_dense_bf16.replay()
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(n_iters):
                g_dense_bf16.replay()
            ev1.record()
            torch.cuda.synchronize()
            dense_bf16_us = ev0.elapsed_time(ev1) * 1000.0 / (n_iters * b_unroll_dense)

            del g_dense_bf16, w_bf16_gpu, h_bf16, h_static, h_q2, stream
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()

            speedup = dense_bf16_us / max(hier_us, 1e-6)
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            self.assertGreater(
                speedup,
                1.5,
                f"Expected real GPU speedup > 1.5x vs dense BF16, got {speedup:.2f}x "
                f"(fp8_bnb={hier_us:.2f} us vs bf16_dense={dense_bf16_us:.2f} us)",
            )
            self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")


if __name__ == "__main__":
    unittest.main()
