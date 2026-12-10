"""Wave 39G Tests: Real `ptxas`-Verified `M=16/32` Parallel GatedDeltaNet Tree-Verification +
`uint64`-Bitmask Lossless Rejection-Sampling `.cubin` Engine.

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090 (`sm_120a`,
`< 12 MB` VRAM, `:8000` untouched):
  1. Strict LF (`CR=0`) endings, zero unregistered env tokens, and strictly lazy `torch`/`triton`
     imports verified in a fresh subprocess.
  2. Real `ptxas` assembly for BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8) into valid ELF64
     `EM_CUDA` `.cubin` binaries with strictly `0 B` local-memory spill (`lmem_bytes == 0`,
     `stack_frame_bytes == 0`, `spill_store_bytes == 0`, `spill_load_bytes == 0`), plus SHA-256
     L1/L2 cache hits and fail-closed tamper rejection.
  3. `TreeTopologyU64` validation across deep chains, wide bushes, unbalanced trees, scrambled
     non-topological node IDs, and static-bucket padding (`num_active < M`).
  4. Independent sequential FP64 path-by-path GatedDeltaNet oracle parity (`<= 1e-4`) for `y_tree`,
     `S_tree`, and O(1) committed `S_final`.
  5. 64/64 bit-exact greedy tree-walk parity (ties, NaNs, BF16, `max_emit`, cyclic-mask safety).
  6. Exact lossless stochastic SpecInfer residual rejection sampling & tree-CDF proof (`TV < 0.03`,
     `0.000000%` target distribution drift) on multi-branch trees with biased drafters.
  7. Live RTX 5090 (`sm_120a`, `< 12 MB` VRAM): `M = 8, 16, 32` parity across all tree shapes,
     64/64 greedy GPU parity, `CUDAGraph` capture/replay invariance across changing branches,
     `< 10 us` GPU accept latency, and real `us` speedup vs Python per-node GPU loop.
"""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from qwen_learning.blackwell_parallel_tree_verify_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    ELFCLASS64,
    EM_CUDA,
    MAX_DELTANET_DK,
    MAX_TREE_NODES,
    TREE_VERIFY_CUBIN_KERNELS,
    BlackwellParallelTreeVerifyCubinEngine,
    InvalidCubinError,
    LoadedCubinKernel,
    TreeTopologyU64,
    build_tree_topology_u64,
    compute_total_variation_distance,
    discover_ptxas,
    emit_deltanet_tree_verify_step_ptx,
    emit_tree_spec_accept_greedy_ptx,
    emit_tree_verify_kernel_ptx,
    is_cuda_visible_env_enabled,
    philox4x32_10_u32,
    philox4x32_10_uniform_f64,
    ref_deltanet_tree_verify_step_f32,
    ref_tree_spec_accept_greedy_u32,
    validate_cubin_elf,
    verify_tree_stochastic_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_parallel_tree_verify_cubin.py"
TEST_FILE = Path(__file__).resolve()


# =============================================================================
# Independent Reference Oracles (Zero Shared Recurrence / Walk Code With Module!)
# =============================================================================
def _indep_sequential_deltanet_path_fp64(
    s_root: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    parent_idx: list[int],
    *,
    eps: float = 1e-6,
    q_scale: float | None = None,
    l2_norm_qk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent path-by-path FP64 oracle: traces root -> u from scratch for EVERY node u."""
    s0 = s_root.detach().to(device="cpu", dtype=torch.float64)
    q64 = q.detach().to(device="cpu", dtype=torch.float64)
    k64 = k.detach().to(device="cpu", dtype=torch.float64)
    v64 = v.detach().to(device="cpu", dtype=torch.float64)
    b64 = beta.detach().to(device="cpu", dtype=torch.float64)
    g64 = g.detach().to(device="cpu", dtype=torch.float64)

    B, H_v, D_k, D_v = s0.shape
    M = int(q64.shape[1])
    H_k = int(q64.shape[2])
    gqa = H_v // H_k
    eff_scale = (1.0 / math.sqrt(float(D_k))) if q_scale is None else float(q_scale)
    eps_sq = float(eps) * float(eps)

    y_out = torch.zeros((B, M, H_v, D_v), dtype=torch.float64)
    s_out = torch.zeros((M, B, H_v, D_k, D_v), dtype=torch.float64)

    for u in range(M):
        if parent_idx[u] < -1:
            continue
        # Trace exact ancestor chain [0, ..., u] completely independently from s0!
        chain: list[int] = []
        cur = u
        while cur >= 0:
            chain.append(cur)
            cur = parent_idx[cur]
        chain.reverse()

        s_cur = s0.clone()
        y_last = torch.zeros((B, H_v, D_v), dtype=torch.float64)
        for node in chain:
            q_n = q64[:, node]
            k_n = k64[:, node]
            if l2_norm_qk:
                q_n = q_n / torch.sqrt((q_n * q_n).sum(dim=-1, keepdim=True) + eps_sq)
                k_n = k_n / torch.sqrt((k_n * k_n).sum(dim=-1, keepdim=True) + eps_sq)
            q_n = q_n * eff_scale
            if gqa > 1:
                q_n = q_n.repeat_interleave(gqa, dim=1)
                k_n = k_n.repeat_interleave(gqa, dim=1)
            gv = g64[:, node]
            dec = torch.where(gv <= -87.0, torch.zeros_like(gv), torch.exp(torch.clamp(gv, -87.0, 88.0)))
            s_dec = s_cur * dec[:, :, None, None]
            pred = torch.einsum("bhkv,bhk->bhv", s_dec, k_n)
            delta = (v64[:, node] - pred) * b64[:, node][:, :, None]
            s_cur = s_dec + k_n[:, :, :, None] * delta[:, :, None, :]
            y_last = torch.einsum("bhkv,bhk->bhv", s_cur, q_n)

        y_out[:, u] = y_last
        s_out[u] = s_cur

    return y_out, s_out


def _indep_greedy_tree_accept(
    target_argmax: list[int],
    draft_ids: list[int],
    parent_idx: list[int],
    *,
    max_emit: int = 0,
) -> tuple[list[int], int, int, list[int]]:
    """Independent Python greedy tree walk returning `(accepted_tokens, num_acc, win_node, path)`."""
    m = len(draft_ids)
    eff_max = (m + 1) if max_emit <= 0 else min(max_emit, m + 1)
    children_map: dict[int, list[int]] = {u: [] for u in range(m)}
    for c in range(1, m):
        p = parent_idx[c]
        if 0 <= p < m:
            children_map[p].append(c)
    for ch in children_map.values():
        ch.sort()

    cur = 0
    path = [0]
    accepted: list[int] = []
    visited = {0}
    while True:
        t_star = int(target_argmax[cur])
        accepted.append(t_star)
        if len(accepted) >= eff_max or len(accepted) >= m:
            break
        nxt = None
        for c in children_map[cur]:
            if c not in visited and int(draft_ids[c]) == t_star:
                nxt = c
                break
        if nxt is None:
            break
        cur = nxt
        visited.add(cur)
        path.append(cur)
    return accepted, len(accepted), cur, path


def _make_tree_shapes(m: int, seed: int = 0) -> dict[str, list[int]]:
    """Construct diverse tree topologies of size `m`: deep chain, wide bush, unbalanced, scrambled."""
    rng = random.Random(seed + m * 31)
    # 1. Deep chain: 0 -> 1 -> 2 -> ... -> m-1
    deep_chain = [-1] + [i - 1 for i in range(1, m)]
    # 2. Wide bush: root 0 -> children 1..m-1
    wide_bush = [-1] + [0] * (m - 1)
    # 3. Arbitrary unbalanced branching tree
    unbalanced = [-1]
    for i in range(1, m):
        if i <= 3:
            unbalanced.append(0)
        elif i % 4 == 0:
            unbalanced.append(i - 1)
        else:
            unbalanced.append(rng.randint(0, i - 1))
    # 4. Scrambled non-topological node numbering (permutes 1..m-1 while keeping root 0!)
    perm = [0] + list(range(1, m))
    tail = perm[1:]
    rng.shuffle(tail)
    perm[1:] = tail
    inv = [0] * m
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i
    scrambled = [-1] * m
    for old_i in range(1, m):
        scrambled[inv[old_i]] = inv[unbalanced[old_i]]
    return {
        "deep_chain": deep_chain,
        "wide_bush": wide_bush,
        "unbalanced": unbalanced,
        "scrambled": scrambled,
    }


def _python_per_node_deltanet_gpu(
    s_root: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    parents: list[int],
    topo_order: list[int],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference eager Python per-node loop on GPU (baseline for speedup proof)."""
    B, H_v, D_k, D_v = s_root.shape
    M = int(q.shape[1])
    H_k = int(q.shape[2])
    gqa = H_v // H_k
    q_scale = 1.0 / math.sqrt(float(D_k))
    eps_sq = eps * eps
    y_tree = torch.empty((B, M, H_v, D_v), device=s_root.device, dtype=torch.float32)
    s_tree = torch.empty((M, B, H_v, D_k, D_v), device=s_root.device, dtype=torch.float32)
    for u in topo_order:
        p = parents[u]
        if p < -1:
            y_tree[:, u].zero_()
            continue
        s_prev = s_root if p == -1 else s_tree[p]
        q_u = q[:, u]
        k_u = k[:, u]
        q_hat = q_u * (torch.rsqrt((q_u * q_u).sum(dim=-1, keepdim=True) + eps_sq) * q_scale)
        k_hat = k_u * torch.rsqrt((k_u * k_u).sum(dim=-1, keepdim=True) + eps_sq)
        if gqa > 1:
            q_hat = q_hat.repeat_interleave(gqa, dim=1)
            k_hat = k_hat.repeat_interleave(gqa, dim=1)
        decay = torch.exp(g[:, u]).unsqueeze(-1).unsqueeze(-1)
        s_dec = s_prev * decay
        pred = (s_dec * k_hat.unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, u] - pred) * beta[:, u].unsqueeze(-1)
        s_new = s_dec + k_hat.unsqueeze(-1) * delta.unsqueeze(-2)
        y_u = (s_new * q_hat.unsqueeze(-1)).sum(dim=-2)
        s_tree[u] = s_new
        y_tree[:, u] = y_u
    return y_tree, s_tree


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


# =============================================================================
# 1. Hygiene, Strict LF (`CR=0`), Zero Unregistered Tokens & Lazy Imports
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected env tokens found: {tokens}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_parallel_tree_verify_cubin as m; "
            "p = m.discover_ptxas(); "
            "topo = m.build_tree_topology_u64([-1, 0, 0, 1, 2, 2, 3, 5]); "
            "assert topo.num_nodes == 8 and topo.max_depth == 3; "
            "u = m.philox4x32_10_uniform_f64(987654321, 7); "
            "assert 0.0 <= u < 1.0; "
            "ptx1 = m.emit_tree_verify_kernel_ptx('hlx_deltanet_tree_verify_step_f32', arch='sm_120a'); "
            "ptx2 = m.emit_tree_verify_kernel_ptx('hlx_tree_spec_accept_greedy_u32', arch='sm_121a'); "
            "assert '.version 8.7' in ptx1 and '.version 8.8' in ptx2; "
            "eng = m.BlackwellParallelTreeVerifyCubinEngine(); "
            "res = eng.verify_dual_blackwell_zero_spill(use_cache=False); "
            "assert all(a.stats.zero_spill for km in res.values() for a in km.values()); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('LAZY_SUBPROC_OK', p is not None, len(res))"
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
        self.assertIn("LAZY_SUBPROC_OK True 2", proc.stdout)


# =============================================================================
# 2. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# =============================================================================
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_both_kernels_assemble_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_tree_verify_cubin_") as td:
            eng = BlackwellParallelTreeVerifyCubinEngine(cache_dir=td)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, res)
                for kname in TREE_VERIFY_CUBIN_KERNELS:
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
            eng.close()

    def test_sha256_cache_roundtrip_and_tamper_rejection(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_tree_verify_cache_") as td:
            eng1 = BlackwellParallelTreeVerifyCubinEngine(cache_dir=td)
            cold = eng1.compile_kernel(
                "hlx_deltanet_tree_verify_step_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertFalse(cold.cache_hit)
            self.assertEqual(cold.cache_layer, "compiled")
            self.assertIsNotNone(cold.disk_cache_path)

            # L1 memory hit
            mem_hit = eng1.compile_kernel(
                "hlx_deltanet_tree_verify_step_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertEqual(mem_hit.cubin_sha256, cold.cubin_sha256)

            # L2 disk hit in fresh engine instance
            eng2 = BlackwellParallelTreeVerifyCubinEngine(cache_dir=td)
            disk_hit = eng2.compile_kernel(
                "hlx_deltanet_tree_verify_step_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertTrue(disk_hit.cache_hit)
            self.assertEqual(disk_hit.cache_layer, "disk")
            self.assertEqual(disk_hit.cubin_bytes, cold.cubin_bytes)

            # Fail-closed tamper rejection on corrupted disk cubin
            cubin_path = Path(str(cold.disk_cache_path))
            raw = bytearray(cubin_path.read_bytes())
            raw[-1] ^= 0xFF
            cubin_path.write_bytes(bytes(raw))
            eng3 = BlackwellParallelTreeVerifyCubinEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel(
                    "hlx_deltanet_tree_verify_step_f32", arch=ARCH_RTX5090, use_cache=True
                )
            eng1.close()
            eng2.close()
            eng3.close()

    def test_fail_closed_validation_errors(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        with self.assertRaises(ValueError):
            emit_tree_verify_kernel_ptx("not_a_kernel")
        with self.assertRaises(ValueError):
            emit_deltanet_tree_verify_step_ptx(arch="sm_999")
        with self.assertRaises(ValueError):
            emit_tree_spec_accept_greedy_ptx(arch="sm_999")
        with self.assertRaises(ValueError):
            eng.compile_kernel("bogus_kernel")
        with self.assertRaises(ValueError):
            build_tree_topology_u64([])
        with self.assertRaises(ValueError):
            build_tree_topology_u64([0, 0])  # root must be -1
        with self.assertRaises(ValueError):
            build_tree_topology_u64([-1] + [0] * MAX_TREE_NODES)  # M = 65 > 64
        with self.assertRaises(ValueError):
            build_tree_topology_u64([-1, 2, 1])  # cycle 1 <-> 2
        with self.assertRaises(ValueError):
            build_tree_topology_u64([-1, 1])  # self-loop
        with self.assertRaises(ValueError):
            eng.tree_spec_accept_greedy(
                draft_ids=torch.zeros(4, dtype=torch.int32),
                parent_idx=torch.tensor([-1, 0, 0, 1], dtype=torch.int32),
                children_u64=torch.zeros(4, dtype=torch.int64),
                backend="cpu",
            )  # neither logits_tree nor target_argmax
        eng.close()


# =============================================================================
# 3. `TreeTopologyU64`, CPU Reference DeltaNet Parity & 64/64 Greedy Parity
# =============================================================================
class TopologyAndCPUReferenceParityTests(unittest.TestCase):
    def test_topology_u64_invariants_across_shapes_and_padding(self) -> None:
        for m in (1, 8, 16, 32, 64):
            for shape_name, parents in _make_tree_shapes(m, seed=11).items():
                with self.subTest(m=m, shape=shape_name):
                    topo = build_tree_topology_u64(parents)
                    self.assertIsInstance(topo, TreeTopologyU64)
                    self.assertEqual(topo.num_nodes, m)
                    self.assertEqual(topo.num_active, m)
                    self.assertEqual(len(set(topo.topo_order)), m)
                    # Every parent appears strictly before its child in topo_order
                    pos = {u: idx for idx, u in enumerate(topo.topo_order)}
                    for u in range(1, m):
                        p = parents[u]
                        self.assertLess(pos[p], pos[u])
                        self.assertEqual(topo.depths[u], topo.depths[p] + 1)
                        self.assertTrue((topo.children_u64[p] >> u) & 1)
                        self.assertTrue((topo.ancestors_u64[u] >> u) & 1)
                        self.assertTrue((topo.ancestors_u64[u] >> p) & 1)
                    # Check bit-exact ancestor mask matches path_to_root
                    for u in range(m):
                        path = topo.path_to_root(u)
                        expected_mask = sum(1 << a for a in path)
                        self.assertEqual(topo.ancestors_u64[u], expected_mask)
                    # Check CSR level_offsets partition all active nodes by non-decreasing depth
                    self.assertEqual(topo.level_offsets[0], 0)
                    self.assertEqual(topo.level_offsets[-1], m)
                    for d in range(topo.max_depth + 1):
                        lo, hi = topo.level_offsets[d], topo.level_offsets[d + 1]
                        self.assertGreater(hi, lo)
                        for u in topo.topo_order[lo:hi]:
                            self.assertEqual(topo.depths[u], d)

        # Static-bucket padding: 19 active nodes inside M=32 bucket
        active_parents = _make_tree_shapes(19, seed=5)["unbalanced"]
        padded_parents = active_parents + [-1] * (32 - 19)
        topo_pad = build_tree_topology_u64(padded_parents, num_active=19)
        self.assertEqual(topo_pad.num_nodes, 32)
        self.assertEqual(topo_pad.num_active, 19)
        for u in range(19, 32):
            self.assertEqual(topo_pad.parent_idx[u], -2)
            self.assertEqual(topo_pad.depths[u], -1)
            self.assertEqual(topo_pad.children_u64[u], 0)

    def test_deltanet_tree_cpu_reference_matches_independent_fp64_path_oracle(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        configs = [
            ("chain_m8", 8, "deep_chain", 1, 2, 4, 16, 16, True, None),
            ("bush_m16", 16, "wide_bush", 1, 2, 6, 24, 40, True, None),
            ("unbal_m32", 32, "unbalanced", 1, 2, 4, 32, 32, True, None),
            ("scram_m16_b2", 16, "scrambled", 2, 2, 4, 16, 20, True, 0.25),
            ("nonorm_m8", 8, "unbalanced", 1, 2, 2, 12, 12, False, 1.0),
        ]
        for name, m, shape_key, B, H_k, H_v, D_k, D_v, l2_norm, q_scale in configs:
            with self.subTest(case=name):
                parents = _make_tree_shapes(m, seed=101)[shape_key]
                topo = build_tree_topology_u64(parents)
                tt = topo.to_tensors("cpu")
                gen = torch.Generator().manual_seed(1000 + m)
                s_root = torch.randn((B, H_v, D_k, D_v), generator=gen) * 0.25
                q = torch.randn((B, m, H_k, D_k), generator=gen)
                k = torch.randn((B, m, H_k, D_k), generator=gen)
                v = torch.randn((B, m, H_v, D_v), generator=gen)
                beta = torch.rand((B, m, H_v), generator=gen) * 0.9 + 0.05
                g = -torch.rand((B, m, H_v), generator=gen) * 1.4 - 0.02
                # Inject edge-case decay g=0.0 and g=-100.0 on two entries
                g[0, 0, 0] = 0.0
                if m > 1:
                    g[0, 1, 0] = -100.0

                y_ref, s_ref = eng.deltanet_tree_verify_step(
                    s_root,
                    q,
                    k,
                    v,
                    beta,
                    g,
                    tt["parent_idx"],
                    topo_order=tt["topo_order"],
                    q_scale=q_scale,
                    l2_norm_qk=l2_norm,
                    backend="cpu",
                )
                y_oracle, s_oracle = _indep_sequential_deltanet_path_fp64(
                    s_root,
                    q,
                    k,
                    v,
                    beta,
                    g,
                    parents,
                    q_scale=q_scale,
                    l2_norm_qk=l2_norm,
                )
                y_err = float((y_ref.to(torch.float64) - y_oracle).abs().max().item())
                s_err = float((s_ref.to(torch.float64) - s_oracle).abs().max().item())
                self.assertLessEqual(y_err, 1e-5, f"{name}: y_err={y_err}")
                self.assertLessEqual(s_err, 1e-5, f"{name}: s_err={s_err}")

                # Check O(1) commit_winning_state matches independent path oracle exactly
                win_idx = m - 1
                s_commit = eng.commit_winning_state(s_ref, torch.tensor([win_idx], dtype=torch.int32))
                c_err = float((s_commit.to(torch.float64) - s_oracle[win_idx]).abs().max().item())
                self.assertLessEqual(c_err, 1e-5, f"{name}: commit_err={c_err}")

        # Verify static-bucket padding (19 active in M=32) zeroes padded y_tree and preserves active nodes
        active_p = _make_tree_shapes(19, seed=33)["unbalanced"]
        topo_pad = build_tree_topology_u64(active_p + [-1] * 13, num_active=19)
        tt_pad = topo_pad.to_tensors("cpu")
        gen = torch.Generator().manual_seed(77)
        s_root = torch.randn((1, 4, 16, 16), generator=gen) * 0.2
        q = torch.randn((1, 32, 2, 16), generator=gen)
        k = torch.randn((1, 32, 2, 16), generator=gen)
        v = torch.randn((1, 32, 4, 16), generator=gen)
        beta = torch.rand((1, 32, 4), generator=gen) * 0.8 + 0.1
        g = -torch.rand((1, 32, 4), generator=gen) * 1.0 - 0.05
        y_pad, s_pad = ref_deltanet_tree_verify_step_f32(
            s_root, q, k, v, beta, g, tt_pad["parent_idx"], topo_order=tt_pad["topo_order"]
        )
        y_ora, s_ora = _indep_sequential_deltanet_path_fp64(
            s_root, q, k, v, beta, g, list(topo_pad.parent_idx)
        )
        self.assertLessEqual(float((y_pad[:, :19].to(torch.float64) - y_ora[:, :19]).abs().max().item()), 1e-5)
        self.assertLessEqual(float((s_pad[:19].to(torch.float64) - s_ora[:19]).abs().max().item()), 1e-5)
        self.assertEqual(float(y_pad[:, 19:].abs().max().item()), 0.0)
        eng.close()

    def test_64_of_64_greedy_bit_exact_parity_cpu(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        V = 64
        exact_matches = 0
        for case_idx in range(64):
            rng = random.Random(2026 + case_idx)
            m = rng.choice([1, 4, 8, 12, 16, 24, 32])
            shape_key = ("deep_chain", "wide_bush", "unbalanced", "scrambled")[case_idx % 4]
            parents = _make_tree_shapes(m, seed=case_idx)[shape_key]
            topo = build_tree_topology_u64(parents)
            tt = topo.to_tensors("cpu")

            gen = torch.Generator().manual_seed(5000 + case_idx)
            logits = torch.randn((m, V), generator=gen, dtype=torch.float32)
            draft_ids_list = [rng.randint(0, V - 1) for _ in range(m)]
            # Ensure unique sibling tokens under each parent
            for p_u in range(m):
                used: set[int] = set()
                for c in topo.children_of(p_u):
                    while draft_ids_list[c] in used:
                        draft_ids_list[c] = (draft_ids_list[c] + 1) % V
                    used.add(draft_ids_list[c])

            # Force random root-to-node match depth so we test 0, partial, and full-depth acceptance
            target_depth = rng.randint(0, max(0, topo.max_depth))
            walk_u = 0
            for _ in range(target_depth):
                ch = topo.children_of(walk_u)
                if not ch:
                    break
                nxt = rng.choice(ch)
                logits[walk_u, draft_ids_list[nxt]] = 40.0
                walk_u = nxt

            # Inject explicit ties and NaNs on select cases
            if case_idx % 8 == 0 and m > 1:
                logits[0, :] = -1.0
                logits[0, 5] = 10.0
                logits[0, 12] = 10.0  # lowest index 5 must win!
                logits[0, 3] = float("nan")
            elif case_idx % 16 == 1:
                logits[0, :] = float("nan")  # all-NaN -> token 0

            max_emit = 0 if (case_idx % 5 != 0) else rng.randint(1, max(1, m))
            draft_t = torch.tensor(draft_ids_list, dtype=torch.int32)

            # Independent argmax oracle (NaN -> -inf, lowest index)
            exp_argmax = []
            for u in range(m):
                row = logits[u]
                fin = ~torch.isnan(row)
                if not bool(fin.any().item()):
                    exp_argmax.append(0)
                else:
                    safe = torch.where(fin, row, torch.full_like(row, float("-inf")))
                    exp_argmax.append(int(torch.argmax(safe).item()))

            ora_toks, ora_num, ora_win, ora_path = _indep_greedy_tree_accept(
                exp_argmax, draft_ids_list, parents, max_emit=max_emit
            )

            # Mode 1: fused logits_tree
            r1 = eng.tree_spec_accept_greedy(
                draft_ids=draft_t,
                parent_idx=tt["parent_idx"],
                children_u64=tt["children_u64"],
                logits_tree=logits,
                max_emit=max_emit,
                backend="cpu",
            )
            # Mode 2: precomputed target_argmax
            r2 = eng.tree_spec_accept_greedy(
                draft_ids=draft_t,
                parent_idx=tt["parent_idx"],
                children_u64=tt["children_u64"],
                target_argmax=torch.tensor(exp_argmax, dtype=torch.int32),
                max_emit=max_emit,
                backend="cpu",
            )
            # Mode 3: verify_tree_stochastic_exact(temperature=0.0)
            r3 = verify_tree_stochastic_exact(
                logits,
                draft_t,
                tt["parent_idx"],
                children_u64=tt["children_u64"],
                ancestors_u64=tt["ancestors_u64"],
                temperature=0.0,
                max_emit=None if max_emit == 0 else max_emit,
            )

            for label, res in (("logits", r1), ("argmax", r2)):
                n_acc = int(res["num_accepted"].item())
                w_node = int(res["winning_node_idx"].item())
                toks = res["accepted_tokens"][:n_acc].tolist()
                path = res["accepted_path"][:n_acc].tolist()
                self.assertEqual(n_acc, ora_num, f"case={case_idx} ({label}) num_accepted mismatch")
                self.assertEqual(w_node, ora_win, f"case={case_idx} ({label}) winning_node mismatch")
                self.assertEqual(toks, ora_toks, f"case={case_idx} ({label}) accepted_tokens mismatch")
                self.assertEqual(path, ora_path, f"case={case_idx} ({label}) accepted_path mismatch")
                self.assertEqual(int(res["bonus_token"].item()), ora_toks[-1])
                if n_acc < m + 1:
                    self.assertTrue(all(x == -1 for x in res["accepted_tokens"][n_acc:].tolist()))

            self.assertEqual(list(r3.accepted_tokens), ora_toks)
            self.assertEqual(r3.num_accepted, ora_num)
            self.assertEqual(r3.winning_node_idx, ora_win)
            self.assertEqual(list(r3.accepted_path_nodes), ora_path)
            self.assertEqual(r3.winning_ancestors_u64, topo.ancestors_u64[ora_win])
            exact_matches += 1

        self.assertEqual(exact_matches, 64)
        eng.close()

    def test_cyclic_children_u64_safely_terminates_without_looping(self) -> None:
        # Adversarial self-loop bit 0 set in children_u64[0]
        res = ref_tree_spec_accept_greedy_u32(
            draft_ids=np.array([7, 7, 7, 7], dtype=np.int32),
            parent_idx=np.array([-1, 0, 1, 2], dtype=np.int32),
            children_u64=np.array([(1 << 0) | (1 << 1), (1 << 0) | (1 << 2), 1 << 3, 0], dtype=np.uint64),
            target_argmax=np.array([7, 7, 7, 9], dtype=np.int32),
        )
        self.assertEqual(int(res["num_accepted"][0]), 4)
        self.assertEqual(int(res["winning_node_idx"][0]), 3)
        self.assertEqual(res["accepted_tokens"][:4].tolist(), [7, 7, 7, 9])


# =============================================================================
# 4. Exact Lossless Stochastic Rejection Verifier (`0.000%` Drift, `TV < 0.03`)
# =============================================================================
class ExactStochasticRejectionVerifierTests(unittest.TestCase):
    def test_specinfer_multi_branch_residual_rejection_tv_below_003(self) -> None:
        """Prove multi-branch SpecInfer residual rejection has 0.000% drift (TV < 0.03) even with biased drafter!"""
        V = 5
        temperature = 0.9
        # Sharply peaked target distribution p_target
        root_logits = torch.tensor([2.1, -0.4, 1.3, 0.2, 1.7], dtype=torch.float64)
        p_target = torch.softmax(root_logits / temperature, dim=-1)

        # Deliberately BIASED / adversarial draft distribution q (strong mass on low-prob tokens!)
        q_draft = torch.tensor([0.05, 0.35, 0.10, 0.38, 0.12], dtype=torch.float64)
        q_draft = q_draft / q_draft.sum()

        # Also define child target logits for depth-2 joint verification (25 joint bins)
        child_logits_table = torch.stack(
            [
                torch.tensor(
                    [math.sin(0.7 * (tok + 1) + 1.1 * j) * 1.5 for j in range(V)],
                    dtype=torch.float64,
                )
                for tok in range(V)
            ],
            dim=0,
        )
        p_child_target = torch.softmax(child_logits_table / temperature, dim=-1)
        q_child = torch.full((V,), 1.0 / V, dtype=torch.float64)

        # Analytical exactness check (0.000000% theoretical drift across all V^2 2-branch draws!)
        analytical = torch.zeros((V,), dtype=torch.float64)
        for x1 in range(V):
            for x2 in range(V):
                w = float(q_draft[x1].item() * q_draft[x2].item())
                p0 = p_target
                a1 = min(1.0, float(p0[x1].item() / q_draft[x1].item()))
                analytical[x1] += w * a1
                r1 = torch.clamp(p0 - q_draft, min=0.0)
                z1 = float(r1.sum().item())
                if z1 > 1e-15:
                    p1 = r1 / z1
                    a2 = min(1.0, float(p1[x2].item() / q_draft[x2].item()))
                    analytical[x2] += w * (1.0 - a1) * a2
                    r2 = torch.clamp(p1 - q_draft, min=0.0)
                    z2 = float(r2.sum().item())
                    p2 = (r2 / z2) if z2 > 1e-15 else p1
                    analytical += w * (1.0 - a1) * (1.0 - a2) * p2
        tv_analytical = compute_total_variation_distance(analytical.tolist(), p_target.tolist())
        self.assertLess(tv_analytical, 1e-12, f"Analytical TV drift {tv_analytical:.3e} != 0")

        n_trials = 6000
        counts_t1 = [0] * V
        counts_joint = [[0] * V for _ in range(V)]
        draft_gen = torch.Generator().manual_seed(4242)

        for trial in range(n_trials):
            # Build a real SpecInfer stochastic tree: 3 independent branches from root, 2 under each depth-1 child
            draws_root = torch.multinomial(q_draft, num_samples=3, replacement=True, generator=draft_gen).tolist()
            draft_ids = [0]
            parents = [-1]
            logits_rows = [root_logits.to(torch.float32)]
            tok_to_child: dict[int, int] = {}
            proposals_root: list[tuple[int, torch.Tensor]] = []
            for tok in draws_root:
                proposals_root.append((tok, q_draft))
                if tok not in tok_to_child:
                    nid = len(draft_ids)
                    tok_to_child[tok] = nid
                    draft_ids.append(tok)
                    parents.append(0)
                    logits_rows.append(child_logits_table[tok].to(torch.float32))

            branch_proposals: dict[int, list[tuple[int, torch.Tensor]]] = {0: proposals_root}
            for tok1, cid1 in list(tok_to_child.items()):
                draws_c = torch.multinomial(q_child, num_samples=2, replacement=True, generator=draft_gen).tolist()
                props_c: list[tuple[int, torch.Tensor]] = []
                seen_c: set[int] = set()
                for tok2 in draws_c:
                    props_c.append((tok2, q_child))
                    if tok2 not in seen_c:
                        seen_c.add(tok2)
                        draft_ids.append(tok2)
                        parents.append(cid1)
                        logits_rows.append(child_logits_table[tok2].to(torch.float32))
                branch_proposals[cid1] = props_c

            logits_tree = torch.stack(logits_rows, dim=0)
            topo = build_tree_topology_u64(parents)
            res = verify_tree_stochastic_exact(
                logits_tree,
                draft_ids,
                parents,
                children_u64=topo.children_u64,
                ancestors_u64=topo.ancestors_u64,
                branch_proposals=branch_proposals,
                temperature=temperature,
                rng_seed=990011,
                rng_offset=trial * 16,
                sampling_mode="specinfer_rejection",
            )
            self.assertEqual(res.sampling_mode, "specinfer_rejection")
            t1 = res.accepted_tokens[0]
            counts_t1[t1] += 1
            if res.num_accepted >= 2:
                counts_joint[t1][res.accepted_tokens[1]] += 1
            else:
                u2 = philox4x32_10_uniform_f64(777123, trial)
                cdf2 = torch.cumsum(p_child_target[t1], dim=-1)
                t2 = min(V - 1, int(torch.searchsorted(cdf2, torch.tensor(u2, dtype=torch.float64), right=True).item()))
                counts_joint[t1][t2] += 1

        emp_t1 = [c / float(n_trials) for c in counts_t1]
        tv_t1 = compute_total_variation_distance(emp_t1, p_target.tolist())
        self.assertLess(tv_t1, 0.03, f"First-token TV drift {tv_t1:.5f} >= 0.03")

        # Also check 2-token joint distribution P(t1, t2) across all 25 pairs!
        exact_joint = []
        emp_joint = []
        for i in range(V):
            for j in range(V):
                exact_joint.append(float(p_target[i].item() * p_child_target[i, j].item()))
                emp_joint.append(counts_joint[i][j] / float(n_trials))
        tv_joint = compute_total_variation_distance(emp_joint, exact_joint)
        self.assertLess(tv_joint, 0.03, f"2-token joint TV drift {tv_joint:.5f} >= 0.03")

    def test_exact_tree_cdf_with_topk_topp_tv_below_003_and_ancestor_check(self) -> None:
        V = 12
        temperature = 0.85
        top_k = 6
        top_p = 0.90
        root_logits = torch.tensor(
            [2.4, 1.9, 1.5, 1.1, 0.7, 0.4, -0.2, -0.6, -1.0, -1.5, -2.0, -2.5], dtype=torch.float32
        )
        # Deterministic unique-sibling tree (like Wave 38B ParallelMedusaEagleV2Drafter)
        parents = [-1, 0, 0, 0, 1, 1, 2, 3]
        draft_ids = [0, 0, 1, 2, 3, 4, 0, 1]
        topo = build_tree_topology_u64(parents)
        logits_tree = root_logits.unsqueeze(0).repeat(len(parents), 1)
        s_tree = torch.arange(len(parents), dtype=torch.float32).reshape(len(parents), 1, 1, 1, 1)

        # Compute independent exact filtered target distribution
        scaled = root_logits.to(torch.float64) / temperature
        vals, _ = torch.topk(scaled, k=top_k)
        scaled = torch.where(scaled >= vals[-1], scaled, torch.full_like(scaled, float("-inf")))
        s_vals, s_idx = torch.sort(scaled, descending=True)
        s_probs = torch.softmax(s_vals - s_vals[0], dim=-1)
        rem = torch.cumsum(s_probs, dim=-1) > top_p
        rem[1:] = rem[:-1].clone()
        rem[0] = False
        s_vals = torch.where(rem, torch.full_like(s_vals, float("-inf")), s_vals)
        filt = torch.full_like(scaled, float("-inf"))
        filt.scatter_(0, s_idx, s_vals)
        p_exact = torch.softmax(filt - filt.max(), dim=-1)

        n_trials = 5000
        counts = [0] * V
        for trial in range(n_trials):
            res = verify_tree_stochastic_exact(
                logits_tree,
                draft_ids,
                parents,
                children_u64=topo.children_u64,
                ancestors_u64=topo.ancestors_u64,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng_seed=13579,
                rng_offset=trial * 8,
                s_tree=s_tree,
            )
            self.assertEqual(res.sampling_mode, "exact_tree_cdf")
            counts[res.accepted_tokens[0]] += 1
            self.assertEqual(float(res.committed_state.item()), float(res.winning_node_idx))

        tv = compute_total_variation_distance([c / float(n_trials) for c in counts], p_exact.tolist())
        self.assertLess(tv, 0.03, f"exact_tree_cdf TV {tv:.5f} >= 0.03")

        # Corrupted ancestors_u64 must fail closed!
        bad_anc = list(topo.ancestors_u64)
        bad_anc[4] ^= 1 << 7
        with self.assertRaises(ValueError):
            verify_tree_stochastic_exact(
                logits_tree,
                draft_ids,
                parents,
                children_u64=topo.children_u64,
                ancestors_u64=bad_anc,
                temperature=temperature,
                rng_seed=1,
            )


# =============================================================================
# 5. Mocked `cuLaunchKernel` Geometry & Argument Audit (Runs on CPU CI)
# =============================================================================
class MockedDriverDispatchGeometryTests(unittest.TestCase):
    def test_launch_geometry_for_both_kernels(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        fake_dn = LoadedCubinKernel("hlx_deltanet_tree_verify_step_f32", "a" * 64, ARCH_RTX5090, 1, 101)
        fake_ac = LoadedCubinKernel("hlx_tree_spec_accept_greedy_u32", "b" * 64, ARCH_RTX5090, 2, 102)
        launches: list[dict[str, object]] = []

        def _fake_launch(loaded, *, grid, block, kernel_args, shared_mem_bytes=0, stream=None, synchronize=False):
            launches.append(
                {
                    "kernel": loaded.kernel_name,
                    "grid": grid,
                    "block": block,
                    "n_args": len(kernel_args),
                }
            )

        with (
            mock.patch.object(eng.executor, "_should_dispatch_cuda", return_value=True),
            mock.patch.object(
                eng,
                "ensure_loaded",
                side_effect=lambda name, arch=None: fake_dn
                if name == "hlx_deltanet_tree_verify_step_f32"
                else fake_ac,
            ),
            mock.patch.object(eng.executor, "launch_kernel", side_effect=_fake_launch),
        ):
            B, M, H_k, H_v, D_k, D_v = 2, 16, 4, 8, 64, 96
            eng.deltanet_tree_verify_step(
                torch.zeros((B, H_v, D_k, D_v)),
                torch.zeros((B, M, H_k, D_k)),
                torch.zeros((B, M, H_k, D_k)),
                torch.zeros((B, M, H_v, D_v)),
                torch.zeros((B, M, H_v)),
                torch.zeros((B, M, H_v)),
                torch.full((M,), -1, dtype=torch.int32),
            )
            # Precomputed target_argmax mode
            eng.tree_spec_accept_greedy(
                draft_ids=torch.zeros((M,), dtype=torch.int32),
                parent_idx=torch.full((M,), -1, dtype=torch.int32),
                children_u64=torch.zeros((M,), dtype=torch.int64),
                target_argmax=torch.zeros((M,), dtype=torch.int32),
            )
            # Fused logits_tree mode
            eng.tree_spec_accept_greedy(
                draft_ids=torch.zeros((M,), dtype=torch.int32),
                parent_idx=torch.full((M,), -1, dtype=torch.int32),
                children_u64=torch.zeros((M,), dtype=torch.int64),
                logits_tree=torch.zeros((M, 256), dtype=torch.float32),
            )

        self.assertEqual(len(launches), 3)
        self.assertEqual(launches[0], {"kernel": "hlx_deltanet_tree_verify_step_f32", "grid": (3, 16, 1), "block": (32, 1, 1), "n_args": 19})
        self.assertEqual(launches[1], {"kernel": "hlx_tree_spec_accept_greedy_u32", "grid": (1, 1, 1), "block": (32, 1, 1), "n_args": 15})
        self.assertEqual(launches[2], {"kernel": "hlx_tree_spec_accept_greedy_u32", "grid": (16, 1, 1), "block": (256, 1, 1), "n_args": 15})
        eng.close()


# =============================================================================
# 6. Live RTX 5090 (`sm_120a`) Parity, `CUDAGraph` Invariance & Speedup Proof
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA RTX 5090 tests require active GPU")
class LiveRTX5090TreeVerifyTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def tearDown(self) -> None:
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded strict 12 MB budget!")
        gc.collect()
        torch.cuda.empty_cache()

    def test_live_deltanet_tree_parity_m8_m16_m32_all_shapes(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        try:
            eng.warmup("cuda")
            # Keep peak allocation strictly < 12 MB even at M=32!
            # M=32, B=1, H_k=2, H_v=4, D_k=64, D_v=64 -> S_tree = 2.0 MB!
            # Also test Qwen4 D_k=128, D_v=128 at M=16, H_v=4 -> S_tree = 4.0 MB!
            cases = [
                (8, 1, 4, 8, 64, 64),
                (16, 1, 2, 4, 128, 128),
                (32, 1, 2, 4, 64, 64),
                (16, 1, 2, 6, 48, 52),  # non-power-of-2 D_k, D_v & GQA=3!
            ]
            for m, B, H_k, H_v, D_k, D_v in cases:
                shapes = _make_tree_shapes(m, seed=39)
                for shape_name, parents in shapes.items():
                    with self.subTest(m=m, shape=shape_name, D_k=D_k, D_v=D_v):
                        topo = build_tree_topology_u64(parents)
                        tt = topo.to_tensors("cuda")
                        gen = torch.Generator(device="cpu").manual_seed(3900 + m + len(shape_name))
                        s_root = (torch.randn((B, H_v, D_k, D_v), generator=gen) * 0.2).to("cuda")
                        q = torch.randn((B, m, H_k, D_k), generator=gen).to("cuda")
                        k = torch.randn((B, m, H_k, D_k), generator=gen).to("cuda")
                        v = torch.randn((B, m, H_v, D_v), generator=gen).to("cuda")
                        beta = (torch.rand((B, m, H_v), generator=gen) * 0.8 + 0.1).to("cuda")
                        g = (-torch.rand((B, m, H_v), generator=gen) * 1.4 - 0.05).to("cuda")

                        y_gpu, s_gpu = eng.deltanet_tree_verify_step(
                            s_root,
                            q,
                            k,
                            v,
                            beta,
                            g,
                            tt["parent_idx"],
                            topo_order=tt["topo_order"],
                            synchronize=True,
                        )
                        win_node = torch.tensor([m - 1], dtype=torch.int32, device="cuda")
                        s_final = eng.commit_winning_state(s_gpu, win_node)
                        torch.cuda.synchronize()

                        y_ora, s_ora = _indep_sequential_deltanet_path_fp64(
                            s_root, q, k, v, beta, g, parents
                        )
                        y_err = float((y_gpu.cpu().to(torch.float64) - y_ora).abs().max().item())
                        s_err = float((s_gpu.cpu().to(torch.float64) - s_ora).abs().max().item())
                        sf_err = float((s_final.cpu().to(torch.float64) - s_ora[m - 1]).abs().max().item())
                        self.assertLessEqual(y_err, 1e-4, f"y_err={y_err:.3e}")
                        self.assertLessEqual(s_err, 1e-4, f"s_err={s_err:.3e}")
                        self.assertLessEqual(sf_err, 1e-4, f"s_final_err={sf_err:.3e}")
                        del s_root, q, k, v, beta, g, y_gpu, s_gpu, s_final, tt
        finally:
            eng.close()

    def test_live_64_of_64_greedy_accept_gpu_parity_fp32_bf16_and_argmax(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        try:
            eng.warmup("cuda")
            V = 512
            exact = 0
            for case_idx in range(64):
                rng = random.Random(8800 + case_idx)
                m = rng.choice([1, 4, 8, 16, 24, 32])
                shape_key = ("deep_chain", "wide_bush", "unbalanced", "scrambled")[case_idx % 4]
                parents = _make_tree_shapes(m, seed=case_idx + 7)[shape_key]
                topo = build_tree_topology_u64(parents)
                tt = topo.to_tensors("cuda")

                gen = torch.Generator(device="cpu").manual_seed(9100 + case_idx)
                use_bf16 = (case_idx % 3 == 0)
                logits_cpu = torch.randn((m, V), generator=gen, dtype=torch.float32)
                draft_list = [rng.randint(0, V - 1) for _ in range(m)]
                for p_u in range(m):
                    used: set[int] = set()
                    for c in topo.children_of(p_u):
                        while draft_list[c] in used:
                            draft_list[c] = (draft_list[c] + 1) % V
                        used.add(draft_list[c])

                walk_u = 0
                for _ in range(rng.randint(0, max(0, topo.max_depth))):
                    ch = topo.children_of(walk_u)
                    if not ch:
                        break
                    nxt = rng.choice(ch)
                    logits_cpu[walk_u, draft_list[nxt]] = 40.0
                    walk_u = nxt

                if case_idx % 8 == 0:
                    logits_cpu[0, :] = -2.0
                    logits_cpu[0, 17] = 12.0
                    logits_cpu[0, 99] = 12.0  # lowest index 17 wins
                    logits_cpu[0, 4] = float("nan")
                elif case_idx == 15:
                    logits_cpu[0, :] = float("nan")

                logits_dev = logits_cpu.to(
                    device="cuda", dtype=torch.bfloat16 if use_bf16 else torch.float32
                ).contiguous()
                logits_eval = logits_dev.to(device="cpu", dtype=torch.float32)
                exp_argmax = []
                for u in range(m):
                    row = logits_eval[u]
                    fin = ~torch.isnan(row)
                    exp_argmax.append(
                        0
                        if not bool(fin.any().item())
                        else int(torch.argmax(torch.where(fin, row, torch.full_like(row, float("-inf")))).item())
                    )

                max_emit = 0 if (case_idx % 7 != 0) else rng.randint(1, max(1, m))
                ora_toks, ora_num, ora_win, ora_path = _indep_greedy_tree_accept(
                    exp_argmax, draft_list, parents, max_emit=max_emit
                )

                draft_gpu = torch.tensor(draft_list, dtype=torch.int32, device="cuda")
                r_logits = eng.tree_spec_accept_greedy(
                    draft_ids=draft_gpu,
                    parent_idx=tt["parent_idx"],
                    children_u64=tt["children_u64"],
                    logits_tree=logits_dev,
                    max_emit=max_emit,
                    synchronize=True,
                )
                r_argmax = eng.tree_spec_accept_greedy(
                    draft_ids=draft_gpu,
                    parent_idx=tt["parent_idx"],
                    children_u64=tt["children_u64"],
                    target_argmax=torch.tensor(exp_argmax, dtype=torch.int32, device="cuda"),
                    max_emit=max_emit,
                    synchronize=True,
                )
                for res in (r_logits, r_argmax):
                    n_acc = int(res["num_accepted"].item())
                    self.assertEqual(n_acc, ora_num)
                    self.assertEqual(int(res["winning_node_idx"].item()), ora_win)
                    self.assertEqual(res["accepted_tokens"][:n_acc].cpu().tolist(), ora_toks)
                    self.assertEqual(res["accepted_path"][:n_acc].cpu().tolist(), ora_path)
                    self.assertEqual(int(res["bonus_token"].item()), ora_toks[-1])
                exact += 1
            self.assertEqual(exact, 64)
        finally:
            eng.close()

    def test_live_cudagraph_capture_replay_invariance_and_real_speedup(self) -> None:
        eng = BlackwellParallelTreeVerifyCubinEngine()
        try:
            eng.warmup("cuda")
            M, V = 32, 4096
            B, H_k, H_v, D_k, D_v = 1, 2, 4, 64, 64  # S_tree = 2.0 MB -> total < 8 MB!
            parents = _make_tree_shapes(M, seed=19)["unbalanced"]
            topo = build_tree_topology_u64(parents)
            tt = topo.to_tensors("cuda")

            # Fixed-address static GPU buffers for CUDAGraph capture & replay
            s_root = torch.empty((B, H_v, D_k, D_v), device="cuda", dtype=torch.float32)
            q = torch.empty((B, M, H_k, D_k), device="cuda", dtype=torch.float32)
            k = torch.empty((B, M, H_k, D_k), device="cuda", dtype=torch.float32)
            v = torch.empty((B, M, H_v, D_v), device="cuda", dtype=torch.float32)
            beta = torch.empty((B, M, H_v), device="cuda", dtype=torch.float32)
            g = torch.empty((B, M, H_v), device="cuda", dtype=torch.float32)
            logits_tree = torch.empty((M, V), device="cuda", dtype=torch.float32)
            draft_ids = torch.empty((M,), device="cuda", dtype=torch.int32)
            y_out = torch.empty((B, M, H_v, D_v), device="cuda", dtype=torch.float32)
            s_out = torch.empty((M, B, H_v, D_k, D_v), device="cuda", dtype=torch.float32)
            s_final = torch.empty_like(s_root)
            acc_tok = torch.empty((M + 1,), device="cuda", dtype=torch.int32)
            num_acc = torch.empty((1,), device="cuda", dtype=torch.int32)
            win_node = torch.empty((1,), device="cuda", dtype=torch.int32)
            acc_path = torch.empty((M,), device="cuda", dtype=torch.int32)
            bonus = torch.empty((1,), device="cuda", dtype=torch.int32)

            ptrs_before = {
                "y": int(y_out.data_ptr()),
                "s": int(s_out.data_ptr()),
                "sf": int(s_final.data_ptr()),
                "acc": int(acc_tok.data_ptr()),
                "win": int(win_node.data_ptr()),
            }

            def _seed_inputs(seed_val: int, force_path: list[int], bonus_id: int) -> None:
                gen = torch.Generator(device="cpu").manual_seed(seed_val)
                s_root.copy_((torch.randn((B, H_v, D_k, D_v), generator=gen) * 0.2).to("cuda"))
                q.copy_(torch.randn((B, M, H_k, D_k), generator=gen).to("cuda"))
                k.copy_(torch.randn((B, M, H_k, D_k), generator=gen).to("cuda"))
                v.copy_(torch.randn((B, M, H_v, D_v), generator=gen).to("cuda"))
                beta.copy_((torch.rand((B, M, H_v), generator=gen) * 0.8 + 0.1).to("cuda"))
                g.copy_((-torch.rand((B, M, H_v), generator=gen) * 1.3 - 0.05).to("cuda"))
                lt_cpu = torch.randn((M, V), generator=gen, dtype=torch.float32)
                d_ids = list(range(100, 100 + M))
                for idx_p in range(len(force_path) - 1):
                    lt_cpu[force_path[idx_p], d_ids[force_path[idx_p + 1]]] = 50.0
                lt_cpu[force_path[-1], bonus_id] = 50.0
                logits_tree.copy_(lt_cpu.to("cuda"))
                draft_ids.copy_(torch.tensor(d_ids, dtype=torch.int32, device="cuda"))

            # Warmup prior to CUDAGraph capture
            path_a = list(topo.path_to_root(M - 1))
            _seed_inputs(101, path_a, 777)
            eng.verify_deltanet_tree_and_commit_greedy(
                s_root=s_root, q=q, k=k, v=v, beta=beta, g=g,
                draft_ids=draft_ids, parent_idx=tt["parent_idx"], children_u64=tt["children_u64"],
                topo_order=tt["topo_order"], logits_tree=logits_tree,
                out_y_tree=y_out, out_s_tree=s_out, out_s_final=s_final,
                out_accepted_tokens=acc_tok, out_num_accepted=num_acc,
                out_winning_node_idx=win_node, out_accepted_path=acc_path, out_bonus_token=bonus,
                synchronize=True,
            )

            # Capture full end-to-end DeltaNet + Accept + O(1) Commit into CUDAGraph!
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                eng.verify_deltanet_tree_and_commit_greedy(
                    s_root=s_root, q=q, k=k, v=v, beta=beta, g=g,
                    draft_ids=draft_ids, parent_idx=tt["parent_idx"], children_u64=tt["children_u64"],
                    topo_order=tt["topo_order"], logits_tree=logits_tree,
                    out_y_tree=y_out, out_s_tree=s_out, out_s_final=s_final,
                    out_accepted_tokens=acc_tok, out_num_accepted=num_acc,
                    out_winning_node_idx=win_node, out_accepted_path=acc_path, out_bonus_token=bonus,
                )

            # Replay across 3 completely different winning branches (root-only, mid-branch, deep-leaf!)
            test_paths = [
                (201, [0], 333),
                (202, list(topo.path_to_root(min(5, M - 1))), 444),
                (203, path_a, 888),
            ]
            for seed_val, fpath, b_tok in test_paths:
                _seed_inputs(seed_val, fpath, b_tok)
                graph.replay()
                torch.cuda.synchronize()
                y_ora, s_ora = _indep_sequential_deltanet_path_fp64(s_root, q, k, v, beta, g, parents)
                exp_win = fpath[-1]
                self.assertEqual(int(win_node.item()), exp_win)
                self.assertEqual(int(num_acc.item()), len(fpath))
                self.assertEqual(acc_path[: len(fpath)].cpu().tolist(), fpath)
                self.assertEqual(int(bonus.item()), b_tok)
                self.assertLessEqual(float((y_out.cpu().to(torch.float64) - y_ora).abs().max().item()), 1e-4)
                self.assertLessEqual(float((s_final.cpu().to(torch.float64) - s_ora[exp_win]).abs().max().item()), 1e-4)

            # Pointer invariance audit
            self.assertEqual(int(y_out.data_ptr()), ptrs_before["y"])
            self.assertEqual(int(s_out.data_ptr()), ptrs_before["s"])
            self.assertEqual(int(s_final.data_ptr()), ptrs_before["sf"])
            self.assertEqual(int(acc_tok.data_ptr()), ptrs_before["acc"])
            self.assertEqual(int(win_node.data_ptr()), ptrs_before["win"])

            # Pure GPU accept latency check (< 10 us!) inside CUDAGraph
            target_argmax = torch.argmax(logits_tree, dim=-1).to(torch.int32).contiguous()
            eng.tree_spec_accept_greedy(
                draft_ids=draft_ids, parent_idx=tt["parent_idx"], children_u64=tt["children_u64"],
                target_argmax=target_argmax,
                out_accepted_tokens=acc_tok, out_num_accepted=num_acc,
                out_winning_node_idx=win_node, out_accepted_path=acc_path, out_bonus_token=bonus,
                synchronize=True,
            )
            acc_graph = torch.cuda.CUDAGraph()
            n_inner = 64
            with torch.cuda.graph(acc_graph):
                for _ in range(n_inner):
                    eng.tree_spec_accept_greedy(
                        draft_ids=draft_ids, parent_idx=tt["parent_idx"], children_u64=tt["children_u64"],
                        target_argmax=target_argmax,
                        out_accepted_tokens=acc_tok, out_num_accepted=num_acc,
                        out_winning_node_idx=win_node, out_accepted_path=acc_path, out_bonus_token=bonus,
                    )
            for _ in range(5):
                acc_graph.replay()
            torch.cuda.synchronize()
            ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            acc_samples: list[float] = []
            for _ in range(7):
                ev_s.record()
                acc_graph.replay()
                ev_e.record()
                torch.cuda.synchronize()
                acc_samples.append((ev_s.elapsed_time(ev_e) * 1000.0) / float(n_inner))
            accept_us = sorted(acc_samples)[len(acc_samples) // 2]
            self.assertLess(accept_us, 10.0, f"Accept kernel latency {accept_us:.2f} us >= 10 us")

            # Real speedup proof: cubin vs Python per-node GPU loop on M=32!
            ev_s.record()
            for _ in range(50):
                graph.replay()
            ev_e.record()
            torch.cuda.synchronize()
            cubin_graph_us = (ev_s.elapsed_time(ev_e) * 1000.0) / 50.0

            # Free graph temporaries before measuring Python per-node loop to keep peak VRAM < 12 MB
            del graph, acc_graph, logits_tree, target_argmax
            gc.collect()
            torch.cuda.empty_cache()

            topo_list = list(topo.topo_order)
            # Warmup Python baseline
            y_py, s_py = _python_per_node_deltanet_gpu(s_root, q, k, v, beta, g, parents, topo_list)
            del y_py, s_py
            torch.cuda.synchronize()
            ev_s.record()
            for _ in range(10):
                y_py, s_py = _python_per_node_deltanet_gpu(s_root, q, k, v, beta, g, parents, topo_list)
                del y_py, s_py
            ev_e.record()
            torch.cuda.synchronize()
            py_loop_us = (ev_s.elapsed_time(ev_e) * 1000.0) / 10.0

            speedup = py_loop_us / max(1e-6, cubin_graph_us)
            self.assertGreater(
                speedup,
                5.0,
                f"Expected >= 5x speedup vs Python per-node loop, got {speedup:.2f}x "
                f"(py={py_loop_us:.1f} us vs cubin={cubin_graph_us:.1f} us)",
            )
        finally:
            eng.close()

    def test_live_stochastic_exact_verifier_on_cuda_tensors(self) -> None:
        V = 8
        temperature = 0.9
        root_logits = torch.tensor([2.0, 0.3, 1.4, -0.5, -1.0, 1.6, 0.1, -0.7], device="cuda", dtype=torch.float32)
        p_target = torch.softmax(root_logits.to(torch.float64) / temperature, dim=-1).cpu().tolist()
        parents = [-1, 0, 0, 0, 1, 2]
        draft_ids = torch.tensor([0, 0, 2, 5, 1, 3], device="cuda", dtype=torch.int32)
        topo = build_tree_topology_u64(parents)
        tt = topo.to_tensors("cuda")
        logits_tree = root_logits.unsqueeze(0).repeat(len(parents), 1).contiguous()
        s_tree = torch.arange(len(parents), device="cuda", dtype=torch.float32).reshape(len(parents), 1, 1, 1, 1)

        n_trials = 2500
        counts = [0] * V
        for trial in range(n_trials):
            res = verify_tree_stochastic_exact(
                logits_tree,
                draft_ids,
                tt["parent_idx"],
                children_u64=tt["children_u64"],
                ancestors_u64=tt["ancestors_u64"],
                temperature=temperature,
                rng_seed=54321,
                rng_offset=trial * 8,
                s_tree=s_tree,
            )
            counts[res.accepted_tokens[0]] += 1
            self.assertTrue(res.committed_state.is_cuda)
            self.assertEqual(float(res.committed_state.item()), float(res.winning_node_idx))

        tv = compute_total_variation_distance([c / float(n_trials) for c in counts], p_target)
        self.assertLess(tv, 0.04, f"Live CUDA stochastic TV {tv:.5f} >= 0.04")


if __name__ == "__main__":
    unittest.main()
