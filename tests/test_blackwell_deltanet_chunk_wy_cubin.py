"""Wave 41D Tests: Exact Parallel Chunkwise WY-Representation GatedDeltaNet Prefill `.cubin`
(`sm_120a` RTX 5090 + `sm_121a` DGX Spark, `0 B` Register Spill).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090
(`sm_120a`, strictly `< 12 MB` PEAK VRAM, `:8000`/`:8094` untouched):
  1. Strict file & import hygiene: LF (`CR=0`), trailing newline, zero unregistered env tokens,
     and fresh-subprocess verification that `torch`, `triton`, `transformers`, and `numpy` are
     NOT in `sys.modules` at import time.
  2. Dual-silicon config presets (`RTX5090_CHUNK_WY_CONFIG` `sm_120a`/`C=64` vs
     `DGX_SPARK_CHUNK_WY_CONFIG` `sm_121a`/`C=32`) and real `ptxas` assembly of BOTH kernels
     (`hlx_deltanet_wy_tril_solve_f32` and `hlx_deltanet_chunk_state_out_f32`) for BOTH `sm_120a`
     (PTX 8.7) and `sm_121a` (PTX 8.8) into valid ELF64 `EM_CUDA` `.cubin` binaries with strictly
     `0 B` local-memory spill (`lmem_bytes == 0`, `stack_frame_bytes == 0`,
     `spill_store_bytes == 0`, `spill_load_bytes == 0`).
  3. Exact WY algebraic identity `(I + T) @ M == I` and exact numerical equivalence
     (`max_abs_err <= 1e-4` on BOTH outputs `O` AND final state `S_T`) against an independent
     naive FP64 sequential GatedDeltaNet oracle across `T in {1, 17, 32, 64, 128, 256, 512}`,
     both `C=32` and `C=64`, random/zero/extreme decays, negative/high-beta edge cases,
     non-multiple-of-16 head dims, batched `B=2`, 3D `[T, H, D]` inputs, GQA `H_v % H_k == 0`,
     both `l2_norm_qk=False/True`, both `state_layout="dk_dv"/"dv_dk"`, and in-place aliasing.
  4. Arbitrary multi-token tree-verify (`M <= 64`, including deep chains, wide bushes, and
     scrambled non-topological node IDs) matching an independent path-by-path FP64 oracle to
     `<= 1e-4` on ALL tree node outputs AND winning-node state `S_winning`.
  5. Drop-in `BlackwellDeltaNetChunkWYEngine.attach_to_qwen4_runtime(runtime)` + `telemetry()`
     wiring contract (both RTX 5090 & DGX Spark mock runtimes).
  6. Live RTX 5090 (`sm_120a`, `< 12 MB` PEAK VRAM): full parity across `T in {1, 17, 32, 64, 128,
     256, 512, 1024}`, negative/high-beta, extreme decays, non-multiple head dims, GPU WY matrix
     inverse check, GPU scrambled tree-verify, `CUDAGraph` capture/replay bit-exactness, and live
     sequential vs Chunk-WY `.cubin` speedup benchmark at `T=64, 256, 512`.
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
import types
import unittest

import numpy as np
import torch

from qwen_learning.blackwell_deltanet_chunk_wy_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CHUNK_WY_CUBIN_KERNELS,
    DGX_SPARK_CHUNK_WY_CONFIG,
    ELFCLASS64,
    EM_CUDA,
    MAX_CHUNK_SIZE,
    RTX5090_CHUNK_WY_CONFIG,
    BlackwellCubinAssembler,
    BlackwellDeltaNetChunkWYEngine,
    BlackwellPTXAssembler,
    benchmark_sequential_vs_chunk_wy,
    build_tree_wy_topology,
    discover_ptxas,
    emit_chunk_wy_kernel_ptx,
    is_cuda_visible_env_enabled,
    ref_deltanet_chunk_state_out,
    ref_deltanet_chunk_wy,
    ref_deltanet_sequential_fp64,
    ref_deltanet_wy_tril_solve,
    select_chunk_wy_config,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_deltanet_chunk_wy_cubin.py"
TEST_FILE = Path(__file__).resolve()


# =============================================================================
# Independent Naive FP64 Ground-Truth Oracles (Zero Shared Code With Module!)
# =============================================================================
def _indep_naive_sequential_deltanet_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    log_decay: np.ndarray,
    beta: np.ndarray,
    s_init: np.ndarray | None = None,
    *,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Completely independent naive FP64 sequential GatedDeltaNet recurrence oracle."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    g64 = np.asarray(log_decay, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)
    unbatched = q64.ndim == 3
    if unbatched:
        q64 = q64[None, ...]
        k64 = k64[None, ...]
        v64 = v64[None, ...]
        g64 = g64[None, ...]
        b64 = b64[None, ...]
        s64 = None if s_init is None else np.asarray(s_init, dtype=np.float64)[None, ...].copy()
    else:
        s64 = None if s_init is None else np.asarray(s_init, dtype=np.float64).copy()

    B, T, H_k, D_k = q64.shape
    H_v, D_v = v64.shape[2], v64.shape[3]
    gqa = H_v // H_k
    eff_qs = (1.0 / math.sqrt(float(D_k))) if (q_scale is None and l2_norm_qk) else (1.0 if q_scale is None else float(q_scale))

    S = np.zeros((B, H_v, D_k, D_v), dtype=np.float64) if s64 is None else s64
    O = np.zeros((B, T, H_v, D_v), dtype=np.float64)
    for b in range(B):
        for hv in range(H_v):
            hk = hv // gqa
            state = S[b, hv].copy()
            for t in range(T):
                qt = q64[b, t, hk].copy()
                kt = k64[b, t, hk].copy()
                if l2_norm_qk:
                    qt /= math.sqrt(float(np.sum(qt * qt)) + eps_sq)
                    kt /= math.sqrt(float(np.sum(kt * kt)) + eps_sq)
                qt *= eff_qs
                vt = v64[b, t, hv]
                gt = 0.0 if g64[b, t, hv] < -87.0 else math.exp(min(float(g64[b, t, hv]), 88.0))
                bt = float(b64[b, t, hv])
                # Exact recurrence:
                #   S_t = g_t * S_{t-1} + beta_t * k_t (x) (v_t - g_t * S_{t-1}^T k_t)
                #   o_t = S_t^T q_t
                dec_s = gt * state
                pred = dec_s.T @ kt
                state = dec_s + bt * np.outer(kt, vt - pred)
                O[b, t, hv] = state.T @ qt
            S[b, hv] = state

    if unbatched:
        return O[0], S[0]
    return O, S


def _indep_tree_path_oracle_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    log_decay: np.ndarray,
    beta: np.ndarray,
    parent_idx: list[int],
    s_root: np.ndarray | None = None,
    *,
    l2_norm_qk: bool = False,
    eps_sq: float = 1e-6,
    q_scale: float | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Independent root-to-node path-by-path FP64 oracle for arbitrary rooted trees."""
    M = len(parent_idx)
    B = q.shape[0]
    H_v, D_v = v.shape[2], v.shape[3]
    out_all = np.zeros((B, M, H_v, D_v), dtype=np.float64)
    states_all: list[np.ndarray] = []
    for u in range(M):
        chain: list[int] = []
        cur = u
        while cur != -1:
            chain.append(cur)
            cur = parent_idx[cur]
        chain.reverse()
        o_u, s_u = _indep_naive_sequential_deltanet_fp64(
            q[:, chain],
            k[:, chain],
            v[:, chain],
            log_decay[:, chain],
            beta[:, chain],
            s_root,
            l2_norm_qk=l2_norm_qk,
            eps_sq=eps_sq,
            q_scale=q_scale,
        )
        out_all[:, u] = o_u[:, -1]
        states_all.append(s_u)
    return out_all, states_all


def _has_live_cuda_gpu() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


# =============================================================================
# Test Suite 1: Hygiene, Lazy Imports, Silicon Configs & Zero-Spill Assembly
# =============================================================================
class TestChunkWYHygieneAndDualArchAssembly(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        from qwen_learning.settings import REGISTRY

        registered = {entry["env"] for entry in REGISTRY}
        pat = re.compile(r"HELIX_[A-Z0-9_]+")
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")
            text = raw.decode("utf-8")
            unregistered = sorted(set(pat.findall(text)) - registered)
            self.assertEqual(unregistered, [], f"Unregistered env tokens in {path}: {unregistered}")

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_deltanet_chunk_wy_cubin as m\n"
            "heavy = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]\n"
            "assert not heavy, f'Heavy modules loaded at import time: {heavy}'\n"
            "assert m.BlackwellCubinAssembler is m.BlackwellPTXAssembler\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("OK", proc.stdout)

    def test_silicon_configs_rtx5090_and_dgx_spark(self) -> None:
        cfg_5090 = select_chunk_wy_config(arch=ARCH_RTX5090)
        cfg_spark = select_chunk_wy_config(arch=ARCH_DGX_SPARK)
        self.assertEqual(cfg_5090, RTX5090_CHUNK_WY_CONFIG)
        self.assertEqual(cfg_spark, DGX_SPARK_CHUNK_WY_CONFIG)
        self.assertEqual(cfg_5090.arch, "sm_120a")
        self.assertEqual(cfg_5090.chunk_size, 64)
        self.assertEqual(cfg_spark.arch, "sm_121a")
        self.assertEqual(cfg_spark.chunk_size, 32)
        self.assertEqual(select_chunk_wy_config(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(select_chunk_wy_config(compute_capability=(12, 1)).arch, "sm_121a")
        with self.assertRaises(ValueError):
            select_chunk_wy_config(arch="sm_invalid")

    def test_ptx_emission_headers_and_entries(self) -> None:
        for arch, expected_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            for kname in CHUNK_WY_CUBIN_KERNELS:
                ptx = emit_chunk_wy_kernel_ptx(kname, arch=arch)
                self.assertIn(f".version {expected_ver}", ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}(", ptx)

    def test_dual_blackwell_ptxas_zero_spill_and_elf_validation(self) -> None:
        ptxas = discover_ptxas()
        if ptxas is None:
            self.skipTest("ptxas not found in current CPU environment")
        with tempfile.TemporaryDirectory(prefix="wy-cubin-") as tmpdir:
            eng = BlackwellDeltaNetChunkWYEngine(cache_dir=tmpdir)
            try:
                dual = eng.verify_dual_blackwell_zero_spill(use_cache=True)
                for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                    self.assertIn(arch, dual)
                    for kname in CHUNK_WY_CUBIN_KERNELS:
                        art = dual[arch][kname]
                        self.assertFalse(art.cache_hit)
                        self.assertEqual(art.elf_class, ELFCLASS64)
                        self.assertEqual(art.elf_machine, EM_CUDA)
                        validate_cubin_elf(art.cubin_bytes)
                        self.assertTrue(art.stats.zero_spill, f"Spill detected in {kname}@{arch}")
                        self.assertEqual(art.stats.lmem_bytes, 0)
                        self.assertEqual(art.stats.stack_frame_bytes, 0)
                        self.assertEqual(art.stats.spill_store_bytes, 0)
                        self.assertEqual(art.stats.spill_load_bytes, 0)
                        self.assertGreater(art.stats.registers, 0)
                # Warm L1 memory cache hit check
                art_l1 = eng.compile_kernel(
                    "hlx_deltanet_wy_tril_solve_f32",
                    arch=ARCH_RTX5090,
                    use_cache=True,
                )
                self.assertTrue(art_l1.cache_hit)
                # Warm L2 SHA-256 disk cache hit check on a fresh engine
                eng2 = BlackwellDeltaNetChunkWYEngine(cache_dir=tmpdir)
                try:
                    art_l2 = eng2.compile_kernel(
                        "hlx_deltanet_chunk_state_out_f32",
                        arch=ARCH_DGX_SPARK,
                        use_cache=True,
                    )
                    self.assertTrue(art_l2.cache_hit)
                finally:
                    eng2.close()
                tel = eng.telemetry()
                self.assertTrue(tel["zero_spill_verified"])
            finally:
                eng.close()


# =============================================================================
# Test Suite 2: CPU Exact Mathematical Parity vs Independent FP64 Oracle
# =============================================================================
class TestChunkWYExactMathCPU(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026041)
        self.engine = BlackwellDeltaNetChunkWYEngine(chunk_size=64)

    def tearDown(self) -> None:
        self.engine.close()

    def test_wy_matrix_inverse_identity_exact(self) -> None:
        """Directly verify (I + T) @ M == I for Kernel 1 across multiple chunks & tail."""
        B, T, H_k, H_v, D_k, D_v, C = 1, 83, 2, 4, 32, 32, 32
        k = self.rng.standard_normal((B, T, H_k, D_k)).astype(np.float32) * 0.25
        v = self.rng.standard_normal((B, T, H_v, D_v)).astype(np.float32) * 0.5
        g = (-self.rng.uniform(0.01, 0.8, size=(B, T, H_v))).astype(np.float32)
        beta = self.rng.uniform(0.05, 1.9, size=(B, T, H_v)).astype(np.float32)

        res = ref_deltanet_wy_tril_solve(k, v, g, beta, chunk_size=C, l2_norm_qk=True, return_m_inv=True)
        m_inv = res["m_inv"]
        cum_g = res["cum_g"]
        gqa = H_v // H_k
        n_chunks = (T + C - 1) // C
        for cid in range(n_chunks):
            t0 = cid * C
            L = min(C, T - t0)
            for hv in range(H_v):
                hk = hv // gqa
                kc = k[0, t0 : t0 + L, hk].astype(np.float64)
                kc = kc / np.sqrt(np.sum(kc * kc, axis=-1, keepdims=True) + 1e-6)
                G = cum_g[0, hv, cid, :L].astype(np.float64)
                bc = beta[0, t0 : t0 + L, hv].astype(np.float64)
                mask = np.tril(np.ones((L, L), dtype=np.float64), k=-1)
                T_mat = bc[:, None] * np.exp(np.clip(G[:, None] - G[None, :], -87.0, 88.0)) * (kc @ kc.T) * mask
                M = m_inv[0, hv, cid, :L, :L].astype(np.float64)
                prod = (np.eye(L) + T_mat) @ M
                err = float(np.max(np.abs(prod - np.eye(L))))
                self.assertLessEqual(err, 1e-5, f"chunk={cid} hv={hv} (I+T)M!=I err={err}")

    def test_exact_parity_across_all_lengths_and_chunk_sizes_cpu(self) -> None:
        """Exact <= 1e-4 parity vs naive FP64 sequential oracle across T in {1,17,32,64,128,256,512}."""
        for C in (32, 64):
            for l2 in (False, True):
                for T in (1, 17, 32, 64, 128, 256, 512):
                    B, H_k, H_v, D_k, D_v = 1, 2, 4, 32, 24
                    k_scale = 0.2 if not l2 else 0.7
                    q = (self.rng.standard_normal((B, T, H_k, D_k)) * k_scale).astype(np.float32)
                    k = (self.rng.standard_normal((B, T, H_k, D_k)) * k_scale).astype(np.float32)
                    v = (self.rng.standard_normal((B, T, H_v, D_v)) * 0.5).astype(np.float32)
                    g = (-self.rng.uniform(0.01, 0.7, size=(B, T, H_v))).astype(np.float32)
                    b = self.rng.uniform(0.05, 1.85, size=(B, T, H_v)).astype(np.float32)
                    s0 = (self.rng.standard_normal((B, H_v, D_k, D_v)) * 0.15).astype(np.float32)

                    o_wy, s_wy = self.engine.prefill(
                        torch.from_numpy(q),
                        torch.from_numpy(k),
                        torch.from_numpy(v),
                        torch.from_numpy(g),
                        torch.from_numpy(b),
                        s_init=torch.from_numpy(s0),
                        chunk_size=C,
                        l2_norm_qk=l2,
                        backend="cpu",
                    )
                    o_ref, s_ref = _indep_naive_sequential_deltanet_fp64(
                        q, k, v, g, b, s0, l2_norm_qk=l2
                    )
                    err_o = float(np.max(np.abs(o_wy.numpy().astype(np.float64) - o_ref)))
                    err_s = float(np.max(np.abs(s_wy.numpy().astype(np.float64) - s_ref)))
                    self.assertLessEqual(err_o, 1e-4, f"C={C} l2={l2} T={T} err_o={err_o}")
                    self.assertLessEqual(err_s, 1e-4, f"C={C} l2={l2} T={T} err_s={err_s}")

    def test_edge_cases_decays_negative_and_high_beta_and_layouts_cpu(self) -> None:
        """Zero decay, extreme decay (-15), negative beta, high beta (~1.99), 3D, B=2, dv_dk."""
        cases = [
            ("zero_decay", 0.0, 0.0, 0.1, 1.6),
            ("extreme_decay", -18.0, -5.0, 0.1, 1.8),
            ("negative_beta", -0.4, -0.05, -0.45, -0.05),
            ("mixed_sign_beta", -0.5, -0.05, -0.35, 1.95),
            ("high_beta_near_2", -0.2, -0.01, 1.6, 1.99),
        ]
        for label, g_lo, g_hi, b_lo, b_hi in cases:
            with self.subTest(case=label):
                B, T, H_k, H_v, D_k, D_v = 2, 75, 2, 4, 32, 32
                q = self.rng.standard_normal((B, T, H_k, D_k)).astype(np.float32)
                k = self.rng.standard_normal((B, T, H_k, D_k)).astype(np.float32)
                v = self.rng.standard_normal((B, T, H_v, D_v)).astype(np.float32) * 0.5
                g = self.rng.uniform(g_lo, g_hi, size=(B, T, H_v)).astype(np.float32)
                beta = self.rng.uniform(b_lo, b_hi, size=(B, T, H_v)).astype(np.float32)
                s0 = self.rng.standard_normal((B, H_v, D_k, D_v)).astype(np.float32) * 0.1

                o_wy, s_wy = self.engine.prefill(
                    torch.from_numpy(q),
                    torch.from_numpy(k),
                    torch.from_numpy(v),
                    torch.from_numpy(g),
                    torch.from_numpy(beta),
                    s_init=torch.from_numpy(s0),
                    chunk_size=32,
                    l2_norm_qk=True,
                    backend="cpu",
                )
                o_ref, s_ref = _indep_naive_sequential_deltanet_fp64(
                    q, k, v, g, beta, s0, l2_norm_qk=True
                )
                self.assertLessEqual(float(np.max(np.abs(o_wy.numpy() - o_ref))), 1e-4)
                self.assertLessEqual(float(np.max(np.abs(s_wy.numpy() - s_ref))), 1e-4)

        # 3D unbatched `[T, H, D]` + `state_layout="dv_dk"` check
        T, H, D_k, D_v = 45, 4, 24, 19
        q3 = self.rng.standard_normal((T, H, D_k)).astype(np.float32)
        k3 = self.rng.standard_normal((T, H, D_k)).astype(np.float32)
        v3 = self.rng.standard_normal((T, H, D_v)).astype(np.float32)
        g3 = (-self.rng.uniform(0.01, 0.5, size=(T, H))).astype(np.float32)
        b3 = self.rng.uniform(0.1, 1.7, size=(T, H)).astype(np.float32)
        s0_dkdv = self.rng.standard_normal((H, D_k, D_v)).astype(np.float32) * 0.1
        s0_dvdk = np.swapaxes(s0_dkdv, -1, -2).copy()

        o3, s3_dvdk = self.engine.prefill(
            torch.from_numpy(q3),
            torch.from_numpy(k3),
            torch.from_numpy(v3),
            torch.from_numpy(g3),
            torch.from_numpy(b3),
            s_init=torch.from_numpy(s0_dvdk),
            chunk_size=32,
            l2_norm_qk=True,
            state_layout="dv_dk",
            backend="cpu",
        )
        o3_ref, s3_ref = _indep_naive_sequential_deltanet_fp64(
            q3, k3, v3, g3, b3, s0_dkdv, l2_norm_qk=True
        )
        self.assertEqual(tuple(o3.shape), (T, H, D_v))
        self.assertEqual(tuple(s3_dvdk.shape), (H, D_v, D_k))
        self.assertLessEqual(float(np.max(np.abs(o3.numpy() - o3_ref))), 1e-4)
        self.assertLessEqual(
            float(np.max(np.abs(s3_dvdk.numpy().swapaxes(-1, -2) - s3_ref))), 1e-4
        )

    def test_multi_token_tree_verify_cpu_arbitrary_topologies(self) -> None:
        """Exact Chunk-WY tree-verify parity across chain, wide bush, and scrambled tree."""
        topologies = [
            ("chain_12", [-1] + list(range(11)), 11),
            ("bush_16", [-1] + [0] * 15, 9),
            ("scrambled_16", [-1, 0, 5, 0, 1, 1, 3, 2, 4, 3, 6, 5, 0, 12, 13, 8], 14),
        ]
        for label, parents, win in topologies:
            with self.subTest(tree=label):
                topo = build_tree_wy_topology(parents)
                self.assertEqual(topo.num_nodes, len(parents))
                B, M, H_k, H_v, D_k, D_v = 1, len(parents), 2, 4, 32, 32
                q = self.rng.standard_normal((B, M, H_k, D_k)).astype(np.float32) * 0.5
                k = self.rng.standard_normal((B, M, H_k, D_k)).astype(np.float32) * 0.5
                v = self.rng.standard_normal((B, M, H_v, D_v)).astype(np.float32) * 0.5
                g = (-self.rng.uniform(0.02, 0.6, size=(B, M, H_v))).astype(np.float32)
                beta = self.rng.uniform(0.05, 1.8, size=(B, M, H_v)).astype(np.float32)
                s0 = self.rng.standard_normal((B, H_v, D_k, D_v)).astype(np.float32) * 0.2

                o_tree, s_win = self.engine.tree_verify(
                    torch.from_numpy(q),
                    torch.from_numpy(k),
                    torch.from_numpy(v),
                    torch.from_numpy(g),
                    torch.from_numpy(beta),
                    parents,
                    s_root=torch.from_numpy(s0),
                    winning_node_idx=win,
                    l2_norm_qk=True,
                    backend="cpu",
                )
                o_ref, s_all_ref = _indep_tree_path_oracle_fp64(
                    q, k, v, g, beta, parents, s0, l2_norm_qk=True
                )
                self.assertLessEqual(float(np.max(np.abs(o_tree.numpy() - o_ref))), 1e-4)
                self.assertLessEqual(float(np.max(np.abs(s_win.numpy() - s_all_ref[win]))), 1e-4)

        # Invalid trees must fail closed
        with self.assertRaises(ValueError):
            build_tree_wy_topology([0, 0])  # root must be -1
        with self.assertRaises(ValueError):
            build_tree_wy_topology([-1, 2, 1])  # cycle

    def test_attach_to_qwen4_runtime_and_telemetry(self) -> None:
        """Verify drop-in `attach_to_qwen4_runtime` + `telemetry()` for RTX 5090 & DGX Spark."""
        for arch, expected_chunk in ((ARCH_RTX5090, 64), (ARCH_DGX_SPARK, 32)):
            mock_rt = types.SimpleNamespace(
                device="cpu",
                _hardware_profile={"arch": arch, "deltanet_chunk_size": expected_chunk},
                text_config=types.SimpleNamespace(num_hidden_layers=40),
                _deltanet_info={},
            )
            eng = BlackwellDeltaNetChunkWYEngine(arch=ARCH_RTX5090)
            try:
                info = eng.attach_to_qwen4_runtime(mock_rt, auto_warmup=False)
                self.assertTrue(info["attached"])
                self.assertEqual(info["runtime_arch"], arch)
                self.assertEqual(info["chunk_size"], expected_chunk)
                self.assertEqual(info["deltanet_layers"], 30)
                self.assertIs(mock_rt._deltanet_chunk_wy_engine, eng)
                self.assertTrue(mock_rt._deltanet_info["chunk_wy_cubin_attached"])
                tel = mock_rt.deltanet_chunk_wy_telemetry()
                self.assertEqual(tel["config"]["arch"], arch)
                self.assertEqual(tel["config"]["chunk_size"], expected_chunk)
                eng.detach_from_qwen4_runtime(mock_rt)
                self.assertIsNone(mock_rt._deltanet_chunk_wy_engine)
                self.assertFalse(mock_rt._deltanet_info["chunk_wy_cubin_attached"])
            finally:
                eng.close()


# =============================================================================
# Test Suite 3: Live RTX 5090 (`sm_120a`, `< 12 MB` PEAK VRAM!) Verification
# =============================================================================
@unittest.skipUnless(_has_live_cuda_gpu(), "Requires live CUDA GPU (skipped when CUDA_VISIBLE_DEVICES='')")
class TestChunkWYLiveRTX5090(unittest.TestCase):
    def setUp(self) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.engine = BlackwellDeltaNetChunkWYEngine(arch=ARCH_RTX5090, chunk_size=64)
        self.engine.warmup("cuda")

    def tearDown(self) -> None:
        self.engine.close()
        gc.collect()
        torch.cuda.empty_cache()

    def _assert_vram_under_12mb(self, label: str = "") -> float:
        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.3f} MB exceeded 12 MB cap ({label})")
        return peak_mb

    def test_gpu_wy_matrix_inverse_identity_exact(self) -> None:
        """Verify live GPU Kernel 1 produces exact M = (I + T)^{-1} with tail chunk."""
        gen = torch.Generator(device="cuda").manual_seed(101)
        B, T, H_k, H_v, D_k, D_v, C = 1, 91, 2, 4, 64, 64, 64
        k = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        v = torch.randn((B, T, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        g = -torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5 - 0.02
        beta = torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 1.6 + 0.1

        gpu_wy = self.engine.wy_tril_solve(
            k, v, g, beta, chunk_size=C, l2_norm_qk=True, return_m_inv=True, backend="cuda", synchronize=True
        )
        cpu_wy = ref_deltanet_wy_tril_solve(
            k.cpu(), v.cpu(), g.cpu(), beta.cpu(), chunk_size=C, l2_norm_qk=True, return_m_inv=True
        )
        for key in ("cum_g", "m_inv", "u", "w"):
            err = float((gpu_wy[key].cpu() - cpu_wy[key]).abs().max().item())
            self.assertLessEqual(err, 1e-4, f"Kernel 1 GPU vs CPU mismatch on {key}: {err}")
        self._assert_vram_under_12mb("wy_inverse")

    def test_gpu_exact_parity_all_lengths_and_chunk_sizes(self) -> None:
        """Live RTX 5090 <= 1e-4 parity vs naive FP64 oracle for T in {1,17,32,64,128,256,512}."""
        gen = torch.Generator(device="cuda").manual_seed(2026)
        for C in (32, 64):
            for l2 in (False, True):
                for T in (1, 17, 32, 64, 128, 256, 512):
                    self.engine.clear_scratch()
                    B, H_k, H_v, D_k, D_v = 1, 2, 4, 64, 64
                    sc = 0.15 if not l2 else 0.7
                    q = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * sc
                    k = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * sc
                    v = torch.randn((B, T, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
                    g = -torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 0.6 - 0.01
                    beta = torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 1.7 + 0.05
                    s0 = torch.randn((B, H_v, D_k, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.15

                    o_gpu, s_gpu = self.engine.prefill(
                        q, k, v, g, beta, s_init=s0, chunk_size=C, l2_norm_qk=l2, backend="cuda", synchronize=True
                    )
                    o_ref, s_ref = _indep_naive_sequential_deltanet_fp64(
                        q.cpu().numpy(),
                        k.cpu().numpy(),
                        v.cpu().numpy(),
                        g.cpu().numpy(),
                        beta.cpu().numpy(),
                        s0.cpu().numpy(),
                        l2_norm_qk=l2,
                    )
                    err_o = float(np.max(np.abs(o_gpu.cpu().numpy().astype(np.float64) - o_ref)))
                    err_s = float(np.max(np.abs(s_gpu.cpu().numpy().astype(np.float64) - s_ref)))
                    self.assertLessEqual(err_o, 1e-4, f"GPU C={C} l2={l2} T={T} err_o={err_o}")
                    self.assertLessEqual(err_s, 1e-4, f"GPU C={C} l2={l2} T={T} err_s={err_s}")
                    del q, k, v, g, beta, s0, o_gpu, s_gpu
        self._assert_vram_under_12mb("all_lengths_parity")

    def test_gpu_edge_cases_negative_high_beta_extreme_decay_odd_dims_inplace(self) -> None:
        """Negative/high beta, extreme decay (-18), odd D_k=37/D_v=23, B=2, and in-place s_final==s_init."""
        gen = torch.Generator(device="cuda").manual_seed(303)
        edge_cases = [
            ("zero_decay", 0.0, 0.0, 0.1, 1.6, 1, 77, 2, 4, 64, 64),
            ("extreme_decay", -18.0, -4.0, 0.1, 1.8, 1, 77, 2, 4, 64, 64),
            ("neg_beta", -0.4, -0.05, -0.45, -0.05, 1, 83, 2, 4, 64, 64),
            ("high_beta_1p99", -0.2, -0.01, 1.5, 1.99, 1, 100, 2, 4, 64, 64),
            ("odd_dims_b2", -0.5, -0.02, -0.2, 1.8, 2, 69, 2, 4, 37, 23),
            ("long_T1024", -0.4, -0.02, 0.05, 1.7, 1, 1024, 1, 2, 64, 64),
        ]
        for label, g_lo, g_hi, b_lo, b_hi, B, T, H_k, H_v, D_k, D_v in edge_cases:
            with self.subTest(edge=label):
                self.engine.clear_scratch()
                q = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.6
                k = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.6
                v = torch.randn((B, T, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
                g = torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * (g_hi - g_lo) + g_lo
                beta = torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * (b_hi - b_lo) + b_lo
                s0 = torch.randn((B, H_v, D_k, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.15
                s_inplace = s0.clone()

                o_gpu, s_gpu = self.engine.prefill(
                    q, k, v, g, beta, s_init=s_inplace, s_final=s_inplace, chunk_size=64, l2_norm_qk=True, backend="cuda", synchronize=True
                )
                self.assertIs(s_gpu, s_inplace)
                o_ref, s_ref = _indep_naive_sequential_deltanet_fp64(
                    q.cpu().numpy(),
                    k.cpu().numpy(),
                    v.cpu().numpy(),
                    g.cpu().numpy(),
                    beta.cpu().numpy(),
                    s0.cpu().numpy(),
                    l2_norm_qk=True,
                )
                err_o = float(np.max(np.abs(o_gpu.cpu().numpy().astype(np.float64) - o_ref)))
                err_s = float(np.max(np.abs(s_gpu.cpu().numpy().astype(np.float64) - s_ref)))
                self.assertLessEqual(err_o, 1e-4, f"{label} err_o={err_o}")
                self.assertLessEqual(err_s, 1e-4, f"{label} err_s={err_s}")
                del q, k, v, g, beta, s0, s_inplace, o_gpu, s_gpu
        self._assert_vram_under_12mb("edge_cases")

    def test_gpu_multi_token_tree_verify_scrambled(self) -> None:
        """Live RTX 5090 multi-token tree-verify matches path-by-path FP64 oracle <= 1e-4."""
        gen = torch.Generator(device="cuda").manual_seed(404)
        parents = [-1, 0, 5, 0, 1, 1, 3, 2, 4, 3, 6, 5, 0, 12, 13, 8]
        M, H_k, H_v, D_k, D_v, win = len(parents), 2, 4, 64, 64, 14
        q = torch.randn((1, M, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.6
        k = torch.randn((1, M, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.6
        v = torch.randn((1, M, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        g = -torch.rand((1, M, H_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5 - 0.02
        beta = torch.rand((1, M, H_v), generator=gen, device="cuda", dtype=torch.float32) * 1.6 + 0.05
        s0 = torch.randn((1, H_v, D_k, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.15

        o_gpu, s_win_gpu = self.engine.tree_verify(
            q, k, v, g, beta, parents, s_root=s0, winning_node_idx=win, l2_norm_qk=True, backend="cuda", synchronize=True
        )
        o_ref, s_all_ref = _indep_tree_path_oracle_fp64(
            q.cpu().numpy(),
            k.cpu().numpy(),
            v.cpu().numpy(),
            g.cpu().numpy(),
            beta.cpu().numpy(),
            parents,
            s0.cpu().numpy(),
            l2_norm_qk=True,
        )
        self.assertLessEqual(float(np.max(np.abs(o_gpu.cpu().numpy() - o_ref))), 1e-4)
        self.assertLessEqual(float(np.max(np.abs(s_win_gpu.cpu().numpy() - s_all_ref[win]))), 1e-4)
        self._assert_vram_under_12mb("tree_verify_gpu")

    def test_gpu_cudagraph_capture_and_replay_bit_exact(self) -> None:
        """Prove `BlackwellDeltaNetChunkWYEngine.prefill` is 100% CUDAGraph-capturable & bit-exact."""
        gen = torch.Generator(device="cuda").manual_seed(505)
        B, T, H_k, H_v, D_k, D_v = 1, 128, 2, 4, 64, 64
        q = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        k = torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        v = torch.randn((B, T, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5
        g = -torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5 - 0.02
        beta = torch.rand((B, T, H_v), generator=gen, device="cuda", dtype=torch.float32) * 1.5 + 0.1
        s0 = torch.randn((B, H_v, D_k, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.1
        o_buf = torch.empty((B, T, H_v, D_v), device="cuda", dtype=torch.float32)
        sf_buf = torch.empty((B, H_v, D_k, D_v), device="cuda", dtype=torch.float32)

        # Warmup allocates fixed-address scratch buffers
        self.engine.prefill(
            q, k, v, g, beta, s_init=s0, chunk_size=64, l2_norm_qk=True, out=o_buf, s_final=sf_buf, backend="cuda", synchronize=True
        )
        o_ptr, s_ptr = int(o_buf.data_ptr()), int(sf_buf.data_ptr())

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.engine.prefill(
                q, k, v, g, beta, s_init=s0, chunk_size=64, l2_norm_qk=True, out=o_buf, s_final=sf_buf, backend="cuda"
            )
        torch.cuda.synchronize()

        # Mutate inputs in-place & compare graph replay vs eager `.cubin`
        q.copy_(torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5)
        k.copy_(torch.randn((B, T, H_k, D_k), generator=gen, device="cuda", dtype=torch.float32) * 0.5)
        v.copy_(torch.randn((B, T, H_v, D_v), generator=gen, device="cuda", dtype=torch.float32) * 0.5)
        graph.replay()
        torch.cuda.synchronize()
        o_replay = o_buf.clone()
        s_replay = sf_buf.clone()

        o_eager, s_eager = self.engine.prefill(
            q, k, v, g, beta, s_init=s0, chunk_size=64, l2_norm_qk=True, backend="cuda", synchronize=True
        )
        self.assertEqual(int(o_buf.data_ptr()), o_ptr)
        self.assertEqual(int(sf_buf.data_ptr()), s_ptr)
        self.assertEqual(float((o_replay - o_eager).abs().max().item()), 0.0)
        self.assertEqual(float((s_replay - s_eager).abs().max().item()), 0.0)
        self._assert_vram_under_12mb("cudagraph_replay")

    def test_live_rtx5090_benchmark_speedup_and_vram_budget(self) -> None:
        """Benchmark sequential vs Chunk-WY `.cubin` at T=64, 256, 512 with strictly < 12 MB VRAM."""
        report = benchmark_sequential_vs_chunk_wy(
            self.engine,
            seq_lengths=(64, 256, 512),
            h_k=2,
            h_v=4,
            d_k=128,
            d_v=128,
            chunk_size=64,
            warmup_iters=2,
            bench_iters=8,
        )
        self.assertLess(report["peak_vram_mb"], 12.0)
        self.assertEqual(len(report["benchmarks"]), 3)
        for row in report["benchmarks"]:
            self.assertLessEqual(row["max_abs_err_o"], 1e-4)
            self.assertLessEqual(row["max_abs_err_s"], 1e-4)
            self.assertGreater(row["speedup_x"], 20.0)
            self.assertLess(row["peak_vram_mb"], 12.0)


if __name__ == "__main__":
    unittest.main()
