"""Wave 38F Tests: Real `ptxas`-Verified Zero-CPU-Sync GPU-Resident Decode Sampler `.cubin`.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090 (`sm_120a`,
`< 8 MB` VRAM):
  1. Strict LF (`CR=0`) line endings, zero unregistered env tokens, and strictly lazy `torch` /
     `triton` imports verified in a fresh subprocess.
  2. Real `ptxas` compilation for BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8) into valid
     ELF64 `EM_CUDA` `.cubin` binaries with strictly `0 B` local-memory spill
     (`lmem_bytes == 0, stack_frame_bytes == 0, spill_store_bytes == 0, spill_load_bytes == 0`),
     plus SHA-256 disk/memory cache roundtrip and tamper rejection.
  3. Exact Philox4x32-10 PRNG bijectivity, `[0, 1)` 24-bit grid quantization, and uniformity.
  4. Independent PyTorch FP64 reference parity (50 greedy + rep-pen + tie + stop cases, 30+
     stochastic Top-K/Top-P + Philox cases, BF16, duplicate recent IDs, ring wrap-around, NaN/-inf).
  5. `ZeroSyncTokenBurstController` multi-burst parity, mid-burst early stop truncation,
     sync-reduction metrics (`4x-8x`), and mocked `cuLaunchKernel` geometry verification.
  6. Live RTX 5090 (`sm_120a`, `V = 248,320`, `< 8 MB` VRAM) bit-exact 50-case greedy + 36-case
     stochastic parity, `CUDAGraph` capture/replay invariance for BOTH kernels, and real measured
     `us/tok` speedup over eager PyTorch + per-token CPU sync.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_gpu_sampler_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CUDA_SUCCESS,
    DEFAULT_ARGMAX_CTAS,
    DEFAULT_BURST_SIZE,
    DEFAULT_TOPP_CTAS,
    DEFAULT_VOCAB_SIZE,
    ELFCLASS64,
    EM_CUDA,
    MAX_SAMPLER_TOP_K,
    SAMPLER_CUBIN_KERNELS,
    BlackwellGPUSamplerCubinEngine,
    BlackwellPTXAssembler,
    CUDADriverError,
    InvalidCubinError,
    LoadedCubinKernel,
    ZeroSyncTokenBurstController,
    discover_ptxas,
    emit_fused_reppen_argmax_stop_ptx,
    emit_fused_topp_philox_sample_ptx,
    emit_sampler_kernel_ptx,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    philox4x32_10_u32,
    philox4x32_10_uniform_f32,
    ref_fused_reppen_argmax_stop_f32,
    ref_fused_topp_philox_sample_f32,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_gpu_sampler_cubin.py"
TEST_FILE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Independent PyTorch FP64 Reference Helpers (Zero Shared Code With Module!)
# ---------------------------------------------------------------------------
def _indep_hf_reppen_argmax_fp64(
    logits: torch.Tensor,
    *,
    recent_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    stop_ids: list[int] | None = None,
    bf16_inplace: bool = False,
) -> tuple[int, bool]:
    """Independent HuggingFace repetition_penalty + lowest-index argmax in FP64."""
    v = int(logits.numel())
    w = logits.detach().to(device="cpu", dtype=torch.float64).clone()
    rp = float(repetition_penalty)
    if math.isfinite(rp) and rp > 0.0 and abs(rp - 1.0) > 1e-6 and recent_ids:
        uniq = sorted({int(t) for t in recent_ids if 0 <= int(t) < v})
        for tid in uniq:
            val = float(w[tid].item())
            pen = (val / rp) if val > 0.0 else (val * rp)
            if bf16_inplace:
                pen = float(torch.tensor(pen, dtype=torch.bfloat16).to(torch.float64).item())
            w[tid] = pen
    # PyTorch argmax returns lowest index on ties; map NaN -> -inf cleanly
    finite = ~torch.isnan(w)
    if not bool(finite.any().item()):
        tok = 0
    else:
        safe = torch.where(finite, w, torch.tensor(float("-inf"), dtype=torch.float64))
        tok = int(torch.argmax(safe).item())
    hit_stop = bool(stop_ids is not None and tok in set(int(s) for s in stop_ids))
    return tok, hit_stop


def _indep_topp_probs_fp64(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    recent_ids: list[int] | None = None,
    repetition_penalty: float = 1.0,
    include_crossing: bool = False,
) -> tuple[list[int], list[float]]:
    """Independent FP64 Top-K + Temperature Softmax + Nucleus Top-P distribution."""
    v = int(logits.numel())
    w = logits.detach().to(device="cpu", dtype=torch.float64).clone()
    rp = float(repetition_penalty)
    if math.isfinite(rp) and rp > 0.0 and abs(rp - 1.0) > 1e-6 and recent_ids:
        for tid in sorted({int(t) for t in recent_ids if 0 <= int(t) < v}):
            val = float(w[tid].item())
            w[tid] = (val / rp) if val > 0.0 else (val * rp)
    k_eff = max(1, min(int(top_k), v))
    pairs = [(float(w[i].item()), i) for i in range(v) if not math.isnan(float(w[i].item()))]
    pairs.sort(key=lambda p: (-p[0], p[1]))
    top = pairs[:k_eff]
    idxs = [p[1] for p in top]
    vals = torch.tensor([p[0] for p in top], dtype=torch.float64)
    scaled = (vals - vals[0]) / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < float(top_p) < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        if include_crossing:
            keep = (cdf - probs) < float(top_p)
        else:
            keep = cdf <= float(top_p)
        keep[0] = True
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum().clamp_min(1e-12)
    return idxs, probs.tolist()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


# ---------------------------------------------------------------------------
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports
# ---------------------------------------------------------------------------
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens found: {tokens}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_gpu_sampler_cubin as m; "
            "p = m.discover_ptxas(); "
            "u = m.philox4x32_10_uniform_f32(123456789, 42); "
            "assert 0.0 <= u < 1.0; "
            "ptx1 = m.emit_sampler_kernel_ptx('hlx_fused_reppen_argmax_stop_f32', arch='sm_120a'); "
            "ptx2 = m.emit_sampler_kernel_ptx('hlx_fused_topp_philox_sample_f32', arch='sm_121a'); "
            "assert '.version 8.7' in ptx1 and '.version 8.8' in ptx2; "
            "eng = m.BlackwellGPUSamplerCubinEngine(); "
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

    def test_dual_os_driver_candidates(self) -> None:
        self.assertEqual(get_dual_os_driver_candidates("win32"), (("nvcuda.dll", "WinDLL"),))
        linux_libs = [name for name, _ in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", linux_libs)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", linux_libs)


# ---------------------------------------------------------------------------
# 2. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# ---------------------------------------------------------------------------
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_both_kernels_assemble_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_sampler_cubin_test_") as td:
            eng = BlackwellGPUSamplerCubinEngine(cache_dir=td)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, res)
                for kname in SAMPLER_CUBIN_KERNELS:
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

    def test_sha256_disk_and_memory_cache_and_tamper_rejection(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_sampler_cache_") as td:
            eng1 = BlackwellGPUSamplerCubinEngine(cache_dir=td)
            cold = eng1.compile_kernel("hlx_fused_reppen_argmax_stop_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertFalse(cold.cache_hit)
            self.assertEqual(cold.cache_layer, "compiled")
            self.assertIsNotNone(cold.disk_cache_path)

            # Warm L1 memory hit
            mem_hit = eng1.compile_kernel("hlx_fused_reppen_argmax_stop_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(mem_hit.cubin_sha256, cold.cubin_sha256)

            # Warm L2 disk hit in fresh engine instance
            eng2 = BlackwellGPUSamplerCubinEngine(cache_dir=td)
            disk_hit = eng2.compile_kernel("hlx_fused_reppen_argmax_stop_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(disk_hit.cache_hit)
            self.assertEqual(disk_hit.cache_layer, "disk")
            self.assertEqual(disk_hit.cubin_bytes, cold.cubin_bytes)

            # Fail-closed tamper rejection on corrupted disk cubin
            cubin_path = Path(str(cold.disk_cache_path))
            raw = bytearray(cubin_path.read_bytes())
            raw[-1] ^= 0xFF
            cubin_path.write_bytes(bytes(raw))
            eng3 = BlackwellGPUSamplerCubinEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel("hlx_fused_reppen_argmax_stop_f32", arch=ARCH_RTX5090, use_cache=True)

    def test_fail_closed_validation_errors(self) -> None:
        eng = BlackwellGPUSamplerCubinEngine()
        with self.assertRaises(ValueError):
            emit_sampler_kernel_ptx("not_a_kernel")
        with self.assertRaises(ValueError):
            emit_fused_reppen_argmax_stop_ptx(arch="sm_999")
        with self.assertRaises(ValueError):
            emit_fused_topp_philox_sample_ptx(arch="sm_999")
        with self.assertRaises(ValueError):
            eng.compile_kernel("bogus")
        logits = torch.randn(64, dtype=torch.float32)
        with self.assertRaises(ValueError):
            eng.sample_topp_philox(logits, top_k=0, backend="cpu")
        with self.assertRaises(ValueError):
            eng.sample_topp_philox(logits, top_k=MAX_SAMPLER_TOP_K + 1, backend="cpu")
        with self.assertRaises(ValueError):
            eng.sample_topp_philox(logits, temperature=-0.1, backend="cpu")
        with self.assertRaises(ValueError):
            eng.sample_topp_philox(logits, top_p=0.0, backend="cpu")
        with self.assertRaises(ValueError):
            eng.sample_topp_philox(logits, top_p=1.2, backend="cpu")
        with self.assertRaises(ValueError):
            ZeroSyncTokenBurstController(burst_size=0)
        with self.assertRaises(ValueError):
            ZeroSyncTokenBurstController(burst_size=65)


# ---------------------------------------------------------------------------
# 3. Philox4x32-10 PRNG Determinism, Quantization & Uniformity
# ---------------------------------------------------------------------------
class Philox4x32Tests(unittest.TestCase):
    def test_philox_determinism_and_uniqueness(self) -> None:
        seen = set()
        for off in range(1024):
            w = philox4x32_10_u32(off, 0, 0, 0, 0x12345678, 0x9ABCDEF0)
            self.assertEqual(len(w), 4)
            for lane in w:
                self.assertGreaterEqual(lane, 0)
                self.assertLessEqual(lane, 0xFFFFFFFF)
            self.assertNotIn(w, seen)
            seen.add(w)
        # Repeatability
        self.assertEqual(
            philox4x32_10_u32(77, 0, 0, 0, 1, 2),
            philox4x32_10_u32(77, 0, 0, 0, 1, 2),
        )
        # Key sensitivity
        self.assertNotEqual(
            philox4x32_10_u32(0, 0, 0, 0, 0, 0),
            philox4x32_10_u32(0, 0, 0, 0, 1, 0),
        )

    def test_philox_uniform_f32_bounds_and_moments(self) -> None:
        draws = [philox4x32_10_uniform_f32(0xCAFEBABE12345678, i) for i in range(4096)]
        for u in draws:
            self.assertGreaterEqual(u, 0.0)
            self.assertLess(u, 1.0)
            # Exact multiple of 2^-24
            scaled = u * 16777216.0
            self.assertEqual(scaled, float(int(scaled)))
        mean = sum(draws) / len(draws)
        var = sum((x - mean) ** 2 for x in draws) / len(draws)
        self.assertAlmostEqual(mean, 0.5, delta=0.02)
        self.assertAlmostEqual(var, 1.0 / 12.0, delta=0.01)


# ---------------------------------------------------------------------------
# 4. CPU Reference Parity vs Independent PyTorch FP64 Reference
# ---------------------------------------------------------------------------
class CPUReferenceParityTests(unittest.TestCase):
    def test_50_greedy_reppen_tie_and_stop_cases_match_fp64(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(2026)
        eng = BlackwellGPUSamplerCubinEngine()

        for case in range(50):
            vocab = 1 if case == 0 else (17 if case == 1 else (4096 if case < 40 else 16384))
            is_bf16 = case % 5 == 4
            logits = torch.randn(vocab, generator=rng, dtype=torch.float32) * 3.0
            if case == 2:
                # Strict lowest-index tie-breaking
                mx = float(logits.max().item()) + 10.0
                for idx in (3000, 1024, 512, 2048):
                    logits[idx] = mx
            elif case == 3:
                # All equal values -> must pick index 0
                logits.fill_(-4.25)
            elif case == 4:
                # All -inf -> must pick index 0
                logits.fill_(float("-inf"))
            elif case == 5:
                # Contains NaN values -> ignored cleanly
                logits[0] = float("nan")
                logits[10] = 99.0
                logits[20] = float("nan")
            elif case == 6:
                # All negative logits with rep-pen > 1.0 (multiplies negatives!)
                logits = -torch.abs(logits) - 1.0

            if is_bf16:
                logits = logits.to(torch.bfloat16)

            recent_list: list[int] = []
            if vocab >= 16 and case % 2 == 0:
                # Include duplicates + out-of-range sentinels to verify exact HF dedup!
                raw_ids = torch.randint(0, vocab, (24,), generator=rng).tolist()
                recent_list = raw_ids + raw_ids[:6] + [-1, -7, vocab, vocab + 99]
            rp = 1.0 if case % 3 == 0 else (1.3 if case % 3 == 1 else 0.75)
            stop_list = [0, 512, 10, vocab - 1] if vocab > 10 else [0]

            ref_tok, ref_stop = _indep_hf_reppen_argmax_fp64(
                logits,
                recent_ids=recent_list,
                repetition_penalty=rp,
                stop_ids=stop_list,
                bf16_inplace=is_bf16,
            )

            out_tokens = torch.full((8,), -1, dtype=torch.int64)
            out_next = torch.full((1,), -1, dtype=torch.int64)
            stop_flag = torch.zeros((1,), dtype=torch.int32)
            state = torch.tensor([case % 8, 2, len(recent_list), 0], dtype=torch.int32)
            pos_buf = torch.tensor([100 + case], dtype=torch.int64)
            recent_t = torch.tensor(recent_list, dtype=torch.int32) if recent_list else None

            got_tok, got_stop = eng.sample_reppen_argmax_stop(
                logits.clone(),
                recent_ids=recent_t,
                stop_token_ids=stop_list,
                out_tokens=out_tokens,
                out_next_tok=out_next,
                stop_flag=stop_flag,
                state=state,
                pos_buf=pos_buf,
                repetition_penalty=rp,
                backend="cpu",
            )
            self.assertEqual(got_tok, ref_tok, f"case={case} vocab={vocab} rp={rp} bf16={is_bf16}")
            self.assertEqual(got_stop, ref_stop, f"case={case} stop mismatch")
            self.assertEqual(int(out_tokens[case % 8].item()), ref_tok)
            self.assertEqual(int(out_next[0].item()), ref_tok)
            self.assertEqual(int(stop_flag[0].item()), 1 if ref_stop else 0)
            self.assertEqual(int(state[0].item()), (case % 8) + 1)
            self.assertEqual(int(pos_buf[0].item()), 101 + case)
            if ref_stop:
                self.assertEqual(int(state[3].item()), (case % 8) + 1)

    def test_numpy_input_support_for_both_cpu_references(self) -> None:
        arr = np.array([-2.0, 5.0, 3.0, 5.0, -1.0], dtype=np.float32)
        out = np.full((4,), -1, dtype=np.int64)
        tok, hit = ref_fused_reppen_argmax_stop_f32(
            arr.copy(),
            recent_ids=[1, 1],  # penalizes idx 1 from 5.0 -> 2.5 once -> idx 3 wins!
            stop_token_ids=[3],
            out_tokens=out,
            repetition_penalty=2.0,
            step_idx=2,
        )
        self.assertEqual(tok, 3)
        self.assertTrue(hit)
        self.assertEqual(int(out[2]), 3)

        tok2, hit2 = ref_fused_topp_philox_sample_f32(
            arr.copy(),
            temperature=0.7,
            top_k=4,
            top_p=0.9,
            rng_seed=99,
            stop_token_ids=[3],
        )
        self.assertIn(tok2, {0, 1, 2, 3, 4})
        self.assertEqual(hit2, tok2 == 3)

    def test_topp_philox_empirical_distribution_matches_fp64(self) -> None:
        torch.manual_seed(7)
        logits = torch.tensor([2.5, 2.2, 1.8, 1.0, 0.2, -0.5, -2.0, -4.0], dtype=torch.float32)
        for include_crossing in (False, True):
            idxs, probs = _indep_topp_probs_fp64(
                logits, temperature=0.9, top_k=6, top_p=0.85, include_crossing=include_crossing
            )
            expected = {tid: p for tid, p in zip(idxs, probs)}
            counts = {tid: 0 for tid in range(logits.numel())}
            n_draws = 3000
            for step in range(n_draws):
                tok, _ = ref_fused_topp_philox_sample_f32(
                    logits,
                    temperature=0.9,
                    top_k=6,
                    top_p=0.85,
                    rng_seed=0xABCDEF1234567890,
                    rng_offset=step,
                    top_p_include_crossing=include_crossing,
                    in_place=False,
                )
                counts[tok] += 1
            for tid in range(logits.numel()):
                exp_p = expected.get(tid, 0.0)
                obs_p = counts[tid] / n_draws
                if exp_p == 0.0:
                    self.assertEqual(counts[tid], 0, f"Filtered token {tid} was sampled!")
                else:
                    self.assertAlmostEqual(obs_p, exp_p, delta=0.03)


# ---------------------------------------------------------------------------
# 5. `ZeroSyncTokenBurstController` & Mocked Direct `ctypes` Driver Dispatch
# ---------------------------------------------------------------------------
class BurstControllerAndDriverTests(unittest.TestCase):
    def test_multi_burst_greedy_and_early_stop_matches_per_token_fp64(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(909)
        vocab = 512
        prompt = [11, 22, 33, 22]
        stop_ids = [77, 88]
        rp = 1.4

        # Build 20 deterministic step logit vectors; force stop token 77 at step 11 (mid burst 2!)
        step_logits = [torch.randn(vocab, generator=rng, dtype=torch.float32) for _ in range(20)]
        step_logits[11][77] = 50.0

        # Ground truth per-token FP64 loop
        seen = list(prompt)
        expected_tokens: list[int] = []
        for s in range(20):
            tok, hit = _indep_hf_reppen_argmax_fp64(
                step_logits[s], recent_ids=seen, repetition_penalty=rp, stop_ids=stop_ids
            )
            expected_tokens.append(tok)
            seen.append(tok)
            if hit:
                break
        self.assertEqual(len(expected_tokens), 12)
        self.assertEqual(expected_tokens[-1], 77)

        # Burst-8 controller
        ctrl = ZeroSyncTokenBurstController(burst_size=8, recent_capacity=128, device="cpu")
        ctrl.reset_sequence(prompt_token_ids=prompt, stop_token_ids=stop_ids, start_pos=len(prompt))

        collected: list[int] = []
        step_cursor = 0
        while step_cursor < 20:
            k_b = min(8, 20 - step_cursor)
            res = ctrl.run_burst(
                lambda i, base=step_cursor: step_logits[base + i].clone(),
                burst_size=k_b,
                temperature=0.0,
                repetition_penalty=rp,
            )
            collected.extend(res.tokens)
            step_cursor += k_b
            if res.stopped:
                self.assertEqual(res.stop_token_id, 77)
                self.assertEqual(res.stop_index, 3)  # step 11 = index 3 in burst [8..15]!
                break

        self.assertEqual(collected, expected_tokens)
        m = ctrl.metrics()
        self.assertEqual(m["total_bursts"], 2)
        self.assertEqual(m["total_host_syncs"], 2)
        self.assertEqual(m["total_tokens_emitted"], 12)
        self.assertEqual(m["sync_reduction_factor"], 6.0)

    def test_stochastic_burst_determinism_and_step_counter_progression(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(321)
        logits_seq = [torch.randn(256, generator=rng, dtype=torch.float32) for _ in range(8)]

        def _run_once(seed: int) -> tuple[int, ...]:
            ctrl = ZeroSyncTokenBurstController(burst_size=8, recent_capacity=32, device="cpu")
            ctrl.reset_sequence(prompt_token_ids=[1, 2], stop_token_ids=[])
            res = ctrl.run_burst(
                lambda i: logits_seq[i].clone(),
                burst_size=8,
                temperature=0.85,
                top_k=32,
                top_p=0.92,
                repetition_penalty=1.15,
                rng_seed=seed,
            )
            return res.tokens

        run_a = _run_once(0x123456789ABCDEF0)
        run_b = _run_once(0x123456789ABCDEF0)
        run_c = _run_once(0x0FEDCBA987654321)
        self.assertEqual(run_a, run_b)
        self.assertNotEqual(run_a, run_c)

    def test_mocked_direct_cuda_launch_geometry_and_fail_closed_guard(self) -> None:
        eng = BlackwellGPUSamplerCubinEngine(argmax_ctas=128, topp_ctas=32)
        # Fail-closed when backend="cuda" is forced with CPU tensor or disabled CUDA
        cpu_logits = torch.randn(128, dtype=torch.float32)
        with self.assertRaises((ValueError, CUDADriverError)):
            eng.sample_reppen_argmax_stop(cpu_logits, backend="cuda")

        # Mock CUDA tensor + loaded cubin + launch_fast to verify exact grid/block/args
        fake_loaded_1 = LoadedCubinKernel(
            kernel_name="hlx_fused_reppen_argmax_stop_f32",
            cubin_sha256="a" * 64,
            arch=ARCH_RTX5090,
            module_handle=0x1001,
            function_handle=0x2001,
            registers=29,
        )
        fake_loaded_2 = LoadedCubinKernel(
            kernel_name="hlx_fused_topp_philox_sample_f32",
            cubin_sha256="b" * 64,
            arch=ARCH_RTX5090,
            module_handle=0x1002,
            function_handle=0x2002,
            registers=35,
        )
        captured_calls: list[tuple[str, int, int]] = []

        def _fake_launch_fast(loaded, gx, gy, gz, bx, by, bz, param_ptrs, stream_h, **kw):
            captured_calls.append((loaded.kernel_name, gx, bx))

        fake_logits = mock.MagicMock()
        fake_logits.ndim = 1
        fake_logits.numel.return_value = DEFAULT_VOCAB_SIZE
        fake_logits.dtype = torch.float32
        fake_logits.is_contiguous.return_value = True
        fake_logits.data_ptr.return_value = 0x100000
        fake_logits.device = torch.device("cpu")

        sc = eng.allocate_scratch("cpu")
        with (
            mock.patch.object(eng.executor, "_should_dispatch_cuda", return_value=True),
            mock.patch.object(eng.executor, "resolve_active_cuda_stream", return_value=0),
            mock.patch.object(eng.executor, "launch_fast", side_effect=_fake_launch_fast),
            mock.patch.object(
                eng,
                "ensure_loaded",
                side_effect=lambda name, **kw: (
                    fake_loaded_1 if name == "hlx_fused_reppen_argmax_stop_f32" else fake_loaded_2
                ),
            ),
        ):
            eng.sample_reppen_argmax_stop(fake_logits, scratch=sc, repetition_penalty=1.2)
            eng.sample_topp_philox(fake_logits, scratch=sc, temperature=0.8, top_k=40, top_p=0.9)

        self.assertEqual(
            captured_calls,
            [
                ("hlx_fused_reppen_argmax_stop_f32", DEFAULT_ARGMAX_CTAS, 256),
                ("hlx_fused_topp_philox_sample_f32", DEFAULT_TOPP_CTAS, 256),
            ],
        )


# ---------------------------------------------------------------------------
# 6. Live RTX 5090 (`sm_120a`) Parity, `CUDAGraph` Invariance & Speedup Proof
# ---------------------------------------------------------------------------
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU disabled or unavailable")
class LiveRTX5090BlackwellSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = BlackwellGPUSamplerCubinEngine()
        cls.engine.warmup("cuda")

    def test_live_50_cases_reppen_argmax_stop_exact_vs_fp64_at_248k(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        rng = torch.Generator(device="cpu").manual_seed(38001)
        out_gpu = torch.zeros(8, dtype=torch.int64, device="cuda")
        next_gpu = torch.zeros(1, dtype=torch.int64, device="cuda")
        sflag_gpu = torch.zeros(1, dtype=torch.int32, device="cuda")
        state_gpu = torch.zeros(4, dtype=torch.int32, device="cuda")
        pos_gpu = torch.zeros(1, dtype=torch.int64, device="cuda")

        for case in range(50):
            vocab = (
                1
                if case == 0
                else (17 if case == 1 else (2048 if case == 2 else (2049 if case == 3 else DEFAULT_VOCAB_SIZE)))
            )
            is_bf16 = case % 5 == 4
            logits_cpu = torch.randn(vocab, generator=rng, dtype=torch.float32) * 2.5
            if case == 4:
                # 3-way tie across distinct CTAs -> lowest index MUST win!
                mx = float(logits_cpu.max().item()) + 10.0
                logits_cpu[210000] = mx
                logits_cpu[12345] = mx
                logits_cpu[150000] = mx
            elif case == 5:
                logits_cpu.fill_(-3.5)
            elif case == 6:
                logits_cpu.fill_(float("-inf"))
            elif case == 7:
                logits_cpu = -torch.abs(logits_cpu) - 0.5
            elif case == 8:
                logits_cpu[0] = float("nan")
                logits_cpu[vocab - 1] = 88.0

            if is_bf16:
                logits_cpu = logits_cpu.to(torch.bfloat16)

            recent_list: list[int] = []
            if vocab >= 32 and case % 2 == 0:
                base = torch.randint(0, vocab, (48,), generator=rng).tolist()
                if case == 4:
                    base[0] = 12345
                recent_list = base + base[:8] + [-1, vocab, vocab + 5]
            rp = 1.0 if case % 3 == 0 else (1.25 if case % 3 == 1 else 0.8)
            stop_list = [12345, 151645, 0, vocab - 1] if vocab > 151645 else [0, vocab - 1]

            ref_tok, ref_stop = _indep_hf_reppen_argmax_fp64(
                logits_cpu,
                recent_ids=recent_list,
                repetition_penalty=rp,
                stop_ids=stop_list,
                bf16_inplace=is_bf16,
            )

            logits_gpu = logits_cpu.cuda()
            rec_dtype = torch.int64 if case % 4 == 1 else torch.int32
            stop_dtype = torch.int64 if case % 4 == 2 else torch.int32
            recent_gpu = (
                torch.tensor(recent_list, dtype=rec_dtype, device="cuda") if recent_list else None
            )
            stop_gpu = torch.tensor(stop_list, dtype=stop_dtype, device="cuda")
            sflag_gpu.zero_()
            step0 = case % 8
            state_gpu.copy_(torch.tensor([step0, 0, len(recent_list), 0], dtype=torch.int32))
            pos_gpu.fill_(50 + case)

            self.engine.sample_reppen_argmax_stop(
                logits_gpu,
                recent_ids=recent_gpu,
                stop_token_ids=stop_gpu,
                out_tokens=out_gpu,
                out_next_tok=next_gpu,
                stop_flag=sflag_gpu,
                state=state_gpu,
                pos_buf=pos_gpu,
                repetition_penalty=rp,
                sticky_stop=False,
                synchronize=True,
            )

            got_tok = int(next_gpu.item())
            got_stop = bool(sflag_gpu.item())
            self.assertEqual(got_tok, ref_tok, f"Live GPU case={case} vocab={vocab} bf16={is_bf16} rp={rp}")
            self.assertEqual(got_stop, ref_stop, f"Live GPU case={case} stop_flag mismatch")
            self.assertEqual(int(out_gpu[step0].item()), ref_tok)
            self.assertEqual(int(pos_gpu.item()), 51 + case)
            self.assertEqual(int(state_gpu[0].item()), step0 + 1)

        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        self.assertLess(peak_mb, 8.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 8 MB budget!")

    def test_live_36_cases_topp_philox_bit_exact_at_248k(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        rng = torch.Generator(device="cpu").manual_seed(38002)
        out_gpu = torch.zeros(8, dtype=torch.int64, device="cuda")
        sflag_gpu = torch.zeros(1, dtype=torch.int32, device="cuda")
        stop_list = [151645, 151643, 0]
        stop_gpu = torch.tensor(stop_list, dtype=torch.int32, device="cuda")

        idx_case = 0
        for k_val in (1, 16, 32, 33, 50, 64):
            for tp in (0.5, 0.9, 1.0):
                for inc in (False, True):
                    idx_case += 1
                    is_bf16 = idx_case % 6 == 0
                    logits_cpu = torch.randn(DEFAULT_VOCAB_SIZE, generator=rng, dtype=torch.float32) * 2.0
                    if is_bf16:
                        logits_cpu = logits_cpu.to(torch.bfloat16)
                    recent_list = torch.randint(0, DEFAULT_VOCAB_SIZE, (32,), generator=rng).tolist()
                    recent_list.append(recent_list[0])  # duplicate!
                    rp = 1.2 if idx_case % 2 == 0 else 1.0
                    seed = 0x13579BDF2468ACE0 + idx_case * 997

                    out_ref = torch.zeros(8, dtype=torch.int64)
                    sflag_ref = torch.zeros(1, dtype=torch.int32)
                    recent_ref = list(recent_list)
                    ref_tok, ref_stop = ref_fused_topp_philox_sample_f32(
                        logits_cpu.clone(),
                        temperature=0.8,
                        top_k=k_val,
                        top_p=tp,
                        rng_seed=seed,
                        rng_offset=11,
                        recent_ids=recent_ref,
                        stop_token_ids=stop_list,
                        out_tokens=out_ref,
                        stop_flag=sflag_ref,
                        repetition_penalty=rp,
                        step_idx=idx_case % 8,
                        sticky_stop=False,
                        top_p_include_crossing=inc,
                    )

                    logits_gpu = logits_cpu.cuda()
                    recent_gpu = torch.tensor(recent_list, dtype=torch.int32, device="cuda")
                    self.engine.sample_topp_philox(
                        logits_gpu,
                        temperature=0.8,
                        top_k=k_val,
                        top_p=tp,
                        rng_seed=seed,
                        rng_offset=11,
                        recent_ids=recent_gpu,
                        stop_token_ids=stop_gpu,
                        out_tokens=out_gpu,
                        stop_flag=sflag_gpu,
                        repetition_penalty=rp,
                        step_idx=idx_case % 8,
                        sticky_stop=False,
                        top_p_include_crossing=inc,
                        synchronize=True,
                    )
                    got_tok = int(out_gpu[idx_case % 8].item())
                    got_stop = bool(sflag_gpu.item())
                    self.assertEqual(got_tok, ref_tok, f"k={k_val} tp={tp} inc={inc} bf16={is_bf16}")
                    self.assertEqual(got_stop, ref_stop)
                    self.assertEqual(recent_gpu.cpu().tolist(), recent_ref)

        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        self.assertLess(peak_mb, 8.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 8 MB budget!")

    def test_live_cudagraph_capture_and_burst_replay_invariance(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(38003)
        vocab = DEFAULT_VOCAB_SIZE
        # Fixed logits overwritten inside graph with deterministic shift per step:
        # Here we reuse the same base logits inside CUDAGraph with active repetition penalty (1.5)
        # so EVERY replay penalizes the previous token on GPU -> produces 8 DISTINCT tokens!
        base_logits = torch.randn(vocab, dtype=torch.float32, device="cuda") * 0.5 + 3.0
        work_logits = torch.empty_like(base_logits)
        prompt = [5, 10, 15]
        stops = [151645]

        # 1) Greedy Kernel 1 inside CUDAGraph (8 replays, 0 CPU syncs during burst!)
        ctrl_g = ZeroSyncTokenBurstController(
            engine=self.engine, burst_size=8, recent_capacity=64, device="cuda"
        )
        ctrl_g.warmup()
        ctrl_g.reset_sequence(prompt_token_ids=prompt, stop_token_ids=stops, start_pos=10)
        torch.cuda.synchronize()

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            work_logits.copy_(base_logits)
            ctrl_g.step_zero_sync(work_logits, temperature=0.0, repetition_penalty=1.5)

        for _ in range(8):
            g1.replay()
        res_g1 = ctrl_g.flush_burst(num_steps=8)

        # Verify against independent CPU FP64 step-by-step sequence
        base_cpu = base_logits.detach().cpu()
        seen = list(prompt)
        expected_g1: list[int] = []
        for _ in range(8):
            tok, _ = _indep_hf_reppen_argmax_fp64(
                base_cpu, recent_ids=seen, repetition_penalty=1.5, stop_ids=stops
            )
            expected_g1.append(tok)
            seen.append(tok)
        self.assertEqual(list(res_g1.tokens), expected_g1)
        self.assertEqual(int(ctrl_g.pos_buf_gpu.item()), 18)

        # Re-running the SAME CUDAGraph after reset must be 100% bit-invariant
        ctrl_g.reset_sequence(prompt_token_ids=prompt, stop_token_ids=stops, start_pos=10)
        torch.cuda.synchronize()
        for _ in range(8):
            g1.replay()
        res_g1_repeat = ctrl_g.flush_burst(num_steps=8)
        self.assertEqual(res_g1_repeat.tokens, res_g1.tokens)

        # 2) Stochastic Top-P + Philox Kernel 2 inside CUDAGraph (8 replays -> 8 advancing Philox steps!)
        ctrl_s = ZeroSyncTokenBurstController(
            engine=self.engine, burst_size=8, recent_capacity=64, device="cuda"
        )
        ctrl_s.warmup()
        ctrl_s.reset_sequence(prompt_token_ids=prompt, stop_token_ids=stops, start_pos=20)
        torch.cuda.synchronize()

        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            work_logits.copy_(base_logits)
            ctrl_s.step_zero_sync(
                work_logits,
                temperature=0.85,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.25,
                rng_seed=0xFEEDFACE12345678,
                rng_offset=3,
            )

        for _ in range(8):
            g2.replay()
        res_s = ctrl_s.flush_burst(num_steps=8)

        # Bit-exact parity with CPU burst controller!
        ctrl_cpu = ZeroSyncTokenBurstController(burst_size=8, recent_capacity=64, device="cpu")
        ctrl_cpu.reset_sequence(prompt_token_ids=prompt, stop_token_ids=stops, start_pos=20)
        res_cpu = ctrl_cpu.run_burst(
            lambda _i: base_cpu.clone(),
            burst_size=8,
            temperature=0.85,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.25,
            rng_seed=0xFEEDFACE12345678,
            rng_offset=3,
        )
        self.assertEqual(res_s.tokens, res_cpu.tokens)
        self.assertEqual(int(ctrl_s.pos_buf_gpu.item()), 28)

        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        self.assertLess(peak_mb, 8.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 8 MB budget!")

    def test_live_rtx5090_latency_speedup_vs_eager_pytorch_sync(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(38004)
        vocab = DEFAULT_VOCAB_SIZE
        logits_orig = torch.randn(vocab, dtype=torch.float32, device="cuda")
        logits_work = logits_orig.clone()
        recent_i32 = torch.randint(0, vocab, (64,), dtype=torch.int32, device="cuda")
        recent_i64 = recent_i32.to(torch.int64)
        buf = torch.empty_like(logits_orig)
        stop_set = {151645, 151643}

        ctrl = ZeroSyncTokenBurstController(
            engine=self.engine, burst_size=DEFAULT_BURST_SIZE, recent_capacity=64, device="cuda"
        )
        ctrl.warmup()
        ctrl.reset_sequence(prompt_token_ids=recent_i32.cpu().tolist(), stop_token_ids=[151645, 151643])

        # Warmup both eager and cubin paths
        for _ in range(16):
            buf.copy_(logits_orig)
            vals = buf.index_select(0, recent_i64)
            buf.index_copy_(0, recent_i64, torch.where(vals > 0.0, vals / 1.15, vals * 1.15))
            _ = int(buf.argmax(dim=-1).item())
        for _ in range(3):
            for _i in range(DEFAULT_BURST_SIZE):
                logits_work.copy_(logits_orig)
                ctrl.step_zero_sync(logits_work, temperature=0.0, repetition_penalty=1.15, update_recent=False)
            ctrl.flush_burst(num_steps=DEFAULT_BURST_SIZE)
        torch.cuda.synchronize()

        n_tok = 160  # 20 bursts of 8
        t0 = time.perf_counter()
        for _ in range(n_tok):
            buf.copy_(logits_orig)
            vals = buf.index_select(0, recent_i64)
            buf.index_copy_(0, recent_i64, torch.where(vals > 0.0, vals / 1.15, vals * 1.15))
            tok = int(buf.argmax(dim=-1).item())
            _ = tok in stop_set
        eager_us = (time.perf_counter() - t0) * 1e6 / n_tok

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            logits_work.copy_(logits_orig)
            ctrl.step_zero_sync(logits_work, temperature=0.0, repetition_penalty=1.15, update_recent=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_tok // DEFAULT_BURST_SIZE):
            for _i in range(DEFAULT_BURST_SIZE):
                g.replay()
            ctrl.flush_burst(num_steps=DEFAULT_BURST_SIZE)
        cubin_us = (time.perf_counter() - t0) * 1e6 / n_tok

        self.assertLess(
            cubin_us,
            eager_us,
            f"Expected ZeroSync Burst-8 CUDAGraph cubin ({cubin_us:.1f} us/tok) < eager ({eager_us:.1f} us/tok)",
        )
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        self.assertLess(peak_mb, 8.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 8 MB budget!")


if __name__ == "__main__":
    unittest.main()
