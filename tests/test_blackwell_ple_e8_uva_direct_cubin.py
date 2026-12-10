"""Wave 45A Tests: Zero-Miss GPU-Direct PLE E8-2bit UVA Blackwell `.cubin` Engine.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090 (`sm_120a`) /
DGX Spark GB10 (`sm_121a`) CUDA verification (`< 512 MiB` VRAM so live `:8000` stays completely safe!):
  1. Strict LF (`CR=0`), zero unregistered env switches, strictly lazy `torch`/`numpy` imports.
  2. Dual-arch silicon profiles (`sm_120a` PTX 8.7 vs `sm_121a` PTX 8.8 auto-detection) & exact
     128-shard Qwen4 VRAM budget (`< 32 MiB` hot cache, `< 48 MiB` total).
  3. Real `ptxas -v` zero-spill proof (`0 B` lmem / stack / spill) on BOTH `sm_120a` & `sm_121a`
     for both `hlx_ple_ngram_hash_lookup_uva_e8_bf16` and `hlx_ple_tok_ring_append_i64`.
  4. Exact CPU reference parity against real `Qwen4CompressedPLEModule` & HF `Qwen4MoeTextNGramEmbedding`
     (including EOS segment resets, negative signed int64 multipliers, Burst-8, Tree-8 `parent_idx`,
     `use_hadamard=True/False`, non-uniform shards, and `dim != padded_dim`).
  5. Live CUDA proof:
       - 128-shard zero-copy `cuMemHostRegister_v2(DEVICEMAP)` UVA parity (`0` hash mismatches,
         `<= 2e-3` BF16 & `<= 1e-5` FP32 on BOTH 100% cache hit AND 100% cache miss!).
       - Single-launch batched `M=1..16` Burst-8 & arbitrary-topology Tree-8/16 parity.
       - 32-step `CUDAGraph` replay invariance with GPU input mutation + NaN output poisoning.
       - `attach_to_qwen4_runtime` / `detach_from_qwen4_runtime`, fail-closed parity gate, & LFU
         miss-ring idle promotion.
       - Live RTX 5090 128-shard 100% UVA miss benchmark (`< 50 us/tok` vs multi-ms CPU fallback!).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from typing import Any, Sequence
import unittest
from unittest import mock

import numpy as np
import torch

from qwen_learning.blackwell_ple_e8_uva_direct_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_HOT_CACHE_SLOTS,
    DEFAULT_HOT_CACHE_VRAM_BUDGET_MIB,
    DEFAULT_PARITY_TOL_BF16,
    DEFAULT_PARITY_TOL_FP32,
    DEFAULT_TOTAL_VRAM_BUDGET_MIB,
    ELFCLASS64,
    EM_CUDA,
    PLE_RING_APPEND_KERNEL_NAME,
    PLE_UVA_LOOKUP_KERNEL_NAME,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_PLE_EOS_TOKEN_ID,
    QWEN4_PLE_HEAD_DIM,
    QWEN4_PLE_NUM_HEADS,
    QWEN4_PLE_NUM_SHARDS,
    WAVE45A_CUBIN_KERNELS,
    BlackwellPLEE8UVADirectEngine,
    GPUHotPLELFUCache,
    PLEE8UVABudgetError,
    PLEE8UVAParityError,
    PinnedPLEE8ShardTable,
    Qwen4PLENGramHashDescriptor,
    attach_to_qwen4_runtime,
    detect_runtime_arch,
    discover_ptxas,
    emit_wave45a_ple_uva_kernel_ptx,
    estimate_ple_uva_vram_bytes,
    is_cuda_visible_env_enabled,
    ple_gid_lowbias32_hash,
    ref_compute_qwen4_ngram_gids,
    ref_decode_ple_e8_2bit_rows_np,
    select_ple_uva_profile,
    validate_cubin_elf,
)
from qwen_learning import qwen4_e8_native_runtime as rt_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_ple_e8_uva_direct_cubin.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _is_native_qwen4_available() -> bool:
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding  # noqa: F401

        return True
    except Exception:
        return False


def _make_synthetic_e8_2bit_shards(
    *,
    num_shards: int = 8,
    rows_per_shard: int | Sequence[int] = 256,
    dim: int = 128,
    padded_dim: int | None = None,
    use_hadamard: bool = True,
    fwht_block_size: int = 128,
    shift_val: float = 0.25,
    seed: int = 4500,
    include_signs: bool = True,
    device: str = "cpu",
) -> list[rt_mod._PackedPLEE82BitShard]:
    """Create deterministic `_PackedPLEE82BitShard` shards matching real Qwen4 IQHQ schema."""
    p_dim = int(padded_dim) if padded_dim is not None else ((int(dim) + 7) // 8) * 8
    b_per_row = p_dim // 8
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    row_counts = (
        [int(rows_per_shard)] * int(num_shards)
        if isinstance(rows_per_shard, int)
        else [int(r) for r in rows_per_shard]
    )
    shards: list[rt_mod._PackedPLEE82BitShard] = []
    for si, n_rows in enumerate(row_counts):
        codes = torch.randint(0, 65536, (n_rows, b_per_row), generator=gen, dtype=torch.int32).to(torch.uint16).contiguous()
        scales = (torch.rand((n_rows,), generator=gen, dtype=torch.float32) * 0.12 + 0.01).to(torch.float16).contiguous()
        mean_bf = (torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.06).to(torch.bfloat16).contiguous()
        signs = (
            (torch.randint(0, 2, (p_dim,), generator=gen, dtype=torch.int8) * 2 - 1).contiguous()
            if (use_hadamard and include_signs)
            else None
        )
        if device != "cpu":
            codes = codes.to(device=device).contiguous()
            scales = scales.to(device=device).contiguous()
            mean_bf = mean_bf.to(device=device).contiguous()
            if signs is not None:
                signs = signs.to(device=device).contiguous()
        shards.append(
            rt_mod._PackedPLEE82BitShard(
                num_rows=n_rows,
                dim=int(dim),
                padded_dim=p_dim,
                codes_u16=codes,
                row_scales_fp16=scales,
                mean_bf16=mean_bf,
                signs_i8=signs,
                use_hadamard=bool(use_hadamard),
                fwht_block_size=int(fwht_block_size) if use_hadamard else 0,
                hadamard_seed=7000 + si,
                shift_val=float(shift_val),
            )
        )
    return shards


def _make_qwen4_hash_desc(
    total_rows: int,
    *,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    eos_token_id: int = QWEN4_PLE_EOS_TOKEN_ID,
    layer_multipliers: Sequence[int] | None = None,
    device: str = "cpu",
) -> Qwen4PLENGramHashDescriptor:
    n_heads = (ngram_size - 1) * heads_per_ngram
    per_head = max(7, total_rows // n_heads)
    # Keep distinct odd/prime-like sizes strictly within total_rows
    vsz = [max(5, per_head - (i % 5) * 2) for i in range(n_heads)]
    offs: list[int] = []
    acc = 0
    for v in vsz:
        offs.append(acc)
        acc += v
    mults = (
        list(layer_multipliers)
        if layer_multipliers is not None
        else [23703573157769, 20109073645365, 8052911324071, -7046029254386353131][:ngram_size]
    )
    return Qwen4PLENGramHashDescriptor.from_parameters(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        eos_token_id=eos_token_id,
        layer_multipliers=mults,
        head_vocab_sizes=vsz,
        head_offsets=offs,
        device=device,
    )


def _make_mock_qwen4_runtime(
    shards: list[rt_mod._PackedPLEE82BitShard],
    hash_desc: Qwen4PLENGramHashDescriptor,
    *,
    device: str = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
    layer_idx: int = 1,
) -> Any:
    """Create a realistic mock `Qwen4E8NativeRuntime` matching `_ple_fast_info` + `Qwen4CompressedPLEModule`."""
    PLECls = rt_mod.Qwen4CompressedPLEModule
    ng_mod = PLECls(
        shards,
        out_dtype=compute_dtype,
        row_cache_slots=0,
        gpu_row_cache_slots=0,
        decode_device=torch.device("cpu"),
    )
    ple_emb = types.SimpleNamespace(
        ngram_size=hash_desc.ngram_size,
        heads_per_ngram=hash_desc.heads_per_ngram,
        eos_token_id=hash_desc.eos_token_id,
        layer_multipliers=torch.tensor(hash_desc.layer_multipliers_cpu, dtype=torch.long),
        ngram_heads_vocab_sizes=torch.tensor(hash_desc.head_vocab_sizes_cpu, dtype=torch.long),
        ngram_heads_offsets=torch.tensor(hash_desc.head_offsets_cpu, dtype=torch.long),
        ngram_embedding=ng_mod,
    )
    ple_layer = types.SimpleNamespace(ple_embedding=ple_emb)
    rt = types.SimpleNamespace(
        device=torch.device(device),
        compute_dtype=compute_dtype,
        _hardware_profile={"arch": "auto"},
        _ple_fast_info={"ple_layers": [(layer_idx, ple_layer)]},
        model=None,
    )
    return rt


# ---------------------------------------------------------------------------
# 1. Hygiene, Strict LF, Zero Unregistered Env Switches & Lazy Imports
# ---------------------------------------------------------------------------
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_01_strict_lf_line_endings(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_02_zero_unregistered_env_tokens(self) -> None:
        prefix = "HEL" + "IX_"
        pat = re.compile(prefix + r"[A-Z0-9_]+")
        for path in (MODULE_FILE, TEST_FILE):
            text = path.read_text(encoding="utf-8")
            found = pat.findall(text)
            self.assertEqual(found, [], f"Unexpected env switch tokens in {path}: {found}")

    def test_03_strictly_lazy_torch_and_triton_imports(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_ple_e8_uva_direct_cubin as m; "
            "p50 = m.select_ple_uva_profile('sm_120a'); "
            "p121 = m.select_ple_uva_profile('sm_121a'); "
            "est = m.estimate_ple_uva_vram_bytes(); "
            "h = m.ple_gid_lowbias32_hash(123456789); "
            "ptx1 = m.emit_wave45a_ple_uva_kernel_ptx(m.PLE_UVA_LOOKUP_KERNEL_NAME, arch='sm_120a'); "
            "ptx2 = m.emit_wave45a_ple_uva_kernel_ptx(m.PLE_RING_APPEND_KERNEL_NAME, arch='sm_121a'); "
            "eng = m.BlackwellPLEE8UVADirectEngine(default_arch='auto'); "
            "assert p50.arch == 'sm_120a' and p121.arch == 'sm_121a'; "
            "assert est['within_hot_budget'] and est['within_total_budget']; "
            "assert isinstance(h, int) and len(ptx1) > 1000 and len(ptx2) > 200; "
            "assert eng.default_arch == 'sm_120a'; "
            "assert m._TORCH is None and m._NUMPY is None, 'module eagerly cached torch/numpy!'; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
            "print('LAZY_OK')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Lazy import check failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("LAZY_OK", res.stdout)


# ---------------------------------------------------------------------------
# 2. Silicon Profiles, Dual-Arch Auto-Detect & Strict VRAM Budget Proof
# ---------------------------------------------------------------------------
class SiliconProfileAndBudgetTests(unittest.TestCase):
    def test_04_dual_arch_profiles_and_auto_detection(self) -> None:
        p50 = select_ple_uva_profile(ARCH_RTX5090)
        self.assertEqual(p50.name, PROFILE_RTX5090)
        self.assertEqual(p50.arch, ARCH_RTX5090)
        self.assertEqual(p50.ptx_version, "8.7")
        self.assertFalse(p50.unified_memory_direct)

        p121 = select_ple_uva_profile(ARCH_DGX_SPARK)
        self.assertEqual(p121.name, PROFILE_DGX_SPARK)
        self.assertEqual(p121.arch, ARCH_DGX_SPARK)
        self.assertEqual(p121.ptx_version, "8.8")
        self.assertTrue(p121.unified_memory_direct)

        # Mocked CUDA capability auto-detect for both RTX 5090 (12, 0) and DGX Spark GB10 (12, 1)
        with mock.patch("qwen_learning.blackwell_ple_e8_uva_direct_cubin.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch.object(torch.cuda, "is_available", return_value=True):
                with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)):
                    self.assertEqual(detect_runtime_arch(allow_import_torch=True), ARCH_DGX_SPARK)
                    self.assertEqual(select_ple_uva_profile("auto", allow_import_torch=True).arch, ARCH_DGX_SPARK)
                with mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)):
                    self.assertEqual(detect_runtime_arch(allow_import_torch=True), ARCH_RTX5090)
                    self.assertEqual(select_ple_uva_profile("auto", allow_import_torch=True).arch, ARCH_RTX5090)

    def test_05_qwen4_128shard_vram_budget_strict(self) -> None:
        est = estimate_ple_uva_vram_bytes(
            hot_slots=DEFAULT_HOT_CACHE_SLOTS,
            dim=QWEN4_PLE_HEAD_DIM,
            num_shards=QWEN4_PLE_NUM_SHARDS,
            hot_cache_dtype="bf16",
            use_hadamard=True,
        )
        self.assertTrue(est["within_hot_budget"], f"Hot cache exceeded 32 MiB: {est}")
        self.assertTrue(est["within_total_budget"], f"Total VRAM exceeded 48 MiB: {est}")
        self.assertLess(est["hot_cache_mib"], DEFAULT_HOT_CACHE_VRAM_BUDGET_MIB)
        self.assertLess(est["total_mib"], DEFAULT_TOTAL_VRAM_BUDGET_MIB)
        self.assertLess(est["shard_meta_mib"], 0.25)

        # Fail-closed budget rejection when auto_fit_budget=False
        with self.assertRaises(PLEE8UVABudgetError):
            GPUHotPLELFUCache(
                dim=128,
                hot_slots=65536,
                hot_cache_dtype="fp32",
                vram_budget_mib=16.0,
                auto_fit_budget=False,
                device="cpu",
            )


# ---------------------------------------------------------------------------
# 3. Real `ptxas -v` Zero-Spill Assembly on BOTH `sm_120a` & `sm_121a` (0 B VRAM!)
# ---------------------------------------------------------------------------
class DualArchPTXZeroSpillTests(unittest.TestCase):
    def test_06_ptxas_zero_spill_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas()
        if ptxas is None:
            self.skipTest("ptxas toolchain not found in this environment")
        eng = BlackwellPLEE8UVADirectEngine(default_arch=ARCH_RTX5090)
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in WAVE45A_CUBIN_KERNELS:
                art = eng.compile_kernel(kname, arch=arch, enforce_zero_spill=True)
                elf = validate_cubin_elf(art.cubin_bytes)
                self.assertEqual(elf["elf_class"], ELFCLASS64)
                self.assertEqual(elf["elf_machine"], EM_CUDA)
                self.assertTrue(art.stats.zero_spill, f"Spill detected on {arch}/{kname}: {art.stats}")
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertGreater(art.stats.registers, 0)
                self.assertLessEqual(art.stats.registers, 128)


# ---------------------------------------------------------------------------
# 4. Exact CPU Reference, Hash Parity, LFU Cache & Runtime Hook Tests
# ---------------------------------------------------------------------------
class CPUReferenceAndRuntimeAttachTests(unittest.TestCase):
    def test_07_exact_ngram_hash_parity_vs_runtime_and_hf(self) -> None:
        # 1. Exact bit-for-bit match vs `qwen4_e8_native_runtime._compute_ple_ngram_ids_cpu`
        #    including negative signed int64 multiplier & EOS resets & huge Qwen4 vocab IDs!
        neg_mult = (0x9E3779B97F4A7C15 - (1 << 64))
        desc = _make_qwen4_hash_desc(
            16384,
            ngram_size=4,
            heads_per_ngram=2,
            eos_token_id=248044,
            layer_multipliers=[23703573157769, neg_mult, 8052911324071, -123456789012345],
        )
        rt_desc = {
            "ngram_size": desc.ngram_size,
            "context_len": desc.context_len,
            "heads_per_ngram": desc.heads_per_ngram,
            "eos_token_id": desc.eos_token_id,
            "multipliers": desc.layer_multipliers_cpu,
            "head_vocab_sizes": desc.head_vocab_sizes_cpu,
            "head_offsets": desc.head_offsets_cpu,
        }
        seq = [17, 248319, 248044, 101, 240001, 199999, 248044, 248044, 42, 248000, 123456, 77777]
        ctx_init = [248044, 99, 500]
        got_batch = ref_compute_qwen4_ngram_gids(
            [seq],
            ngram_size=desc.ngram_size,
            heads_per_ngram=desc.heads_per_ngram,
            eos_token_id=desc.eos_token_id,
            layer_multipliers=desc.layer_multipliers_cpu,
            head_vocab_sizes=desc.head_vocab_sizes_cpu,
            head_offsets=desc.head_offsets_cpu,
            prev_context=[ctx_init],
        )
        hist = list(ctx_init)
        for m, tok in enumerate(seq):
            win = hist + [tok]
            exp_ids = rt_mod._compute_ple_ngram_ids_cpu(rt_desc, win)
            self.assertEqual(got_batch[0, m].tolist(), exp_ids, f"Hash mismatch at pos {m}")
            hist = win[-desc.context_len :]

        # 2. Tree-8 ancestor-path parity
        tree_toks = [10, 20, 30, 40, 248044, 60, 70, 80]
        parents = [-1, 0, 0, 1, 1, 2, 4, 5]
        got_tree = ref_compute_qwen4_ngram_gids(
            [tree_toks],
            ngram_size=desc.ngram_size,
            heads_per_ngram=desc.heads_per_ngram,
            eos_token_id=desc.eos_token_id,
            layer_multipliers=desc.layer_multipliers_cpu,
            head_vocab_sizes=desc.head_vocab_sizes_cpu,
            head_offsets=desc.head_offsets_cpu,
            prev_context=[ctx_init],
            parent_idx=parents,
        )
        for ni in range(len(tree_toks)):
            chain = [tree_toks[ni]]
            cur = parents[ni]
            while cur >= 0 and len(chain) < desc.ngram_size:
                chain.append(tree_toks[cur])
                cur = parents[cur]
            chain.reverse()
            win = (ctx_init + chain)[-desc.ngram_size :]
            self.assertEqual(got_tree[0, ni].tolist(), rt_mod._compute_ple_ngram_ids_cpu(rt_desc, win))

        # 3. Direct match vs real HF `Qwen4MoeTextNGramEmbedding` when installed
        if _is_native_qwen4_available():
            from transformers.cache_utils import DynamicCache
            from transformers.models.qwen4_moe import Qwen4MoeTextConfig
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

            torch.manual_seed(4507)
            cfg = Qwen4MoeTextConfig(
                vocab_size=248320,
                hidden_size=32,
                num_hidden_layers=2,
                layer_types=["linear_attention", "indexed_attention"],
                ple_layer_ids=[1],
                ple_embed_dim=64,
                ngram_size=3,
                heads_per_ngram=8,
                ngram_vocab_size_base=64,
                make_ngram_vocab_size_divisible_by=16,
                split_ngram_parts=1,
                eos_token_id=248044,
                bos_token_id=1,
            )
            ng = Qwen4MoeTextNGramEmbedding(cfg, embedding_dim=64, layer_idx=0).eval()
            h_desc = Qwen4PLENGramHashDescriptor.from_ple_embedding_module(ng, device="cpu")
            cache_ref = DynamicCache(config=cfg)
            with torch.no_grad():
                ref_emb = ng(torch.tensor([seq], dtype=torch.long), cache_ref)
            gids_hf = ref_compute_qwen4_ngram_gids(
                [seq],
                ngram_size=h_desc.ngram_size,
                heads_per_ngram=h_desc.heads_per_ngram,
                eos_token_id=h_desc.eos_token_id,
                layer_multipliers=h_desc.layer_multipliers_cpu,
                head_vocab_sizes=h_desc.head_vocab_sizes_cpu,
                head_offsets=h_desc.head_offsets_cpu,
            )
            got_emb = ng.ngram_embedding(torch.from_numpy(gids_hf)).flatten(-2)
            self.assertTrue(torch.equal(ref_emb, got_emb), "Mismatch vs HF Qwen4MoeTextNGramEmbedding!")

    def test_08_exact_e8_2bit_decode_parity_cpu_variants(self) -> None:
        PLECls = rt_mod.Qwen4CompressedPLEModule
        eng = BlackwellPLEE8UVADirectEngine(default_arch=ARCH_RTX5090)

        configs = [
            {"num_shards": 4, "rows_per_shard": 128, "dim": 128, "padded_dim": 128, "use_hadamard": True, "fwht_block_size": 128},
            {"num_shards": 4, "rows_per_shard": 128, "dim": 128, "padded_dim": 128, "use_hadamard": False, "fwht_block_size": 0},
            {"num_shards": 3, "rows_per_shard": [64, 96, 80], "dim": 52, "padded_dim": 64, "use_hadamard": True, "fwht_block_size": 32},
        ]
        for idx, cfg in enumerate(configs):
            shards = _make_synthetic_e8_2bit_shards(seed=4510 + idx, **cfg)
            ple_mod = PLECls(shards, out_dtype=torch.float32, row_cache_slots=0, gpu_row_cache_slots=0)
            tot_rows = ple_mod.num_embeddings
            desc = _make_qwen4_hash_desc(tot_rows, ngram_size=3, heads_per_ngram=4, device="cpu")
            with eng.wrap_shards(shards, device="cpu") as sh_tbl:
                toks = torch.tensor([[12, 345, 248044, 6789]], dtype=torch.int64)
                ctx = torch.tensor([[99, 100]], dtype=torch.int64)
                gids_out = torch.empty((1, 4, desc.num_heads), dtype=torch.int64)
                out_f32 = eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    new_tokens_i64=toks,
                    prev_context_i64=ctx,
                    out_dtype=torch.float32,
                    out_gids_i64=gids_out,
                    backend="cpu",
                )
                ref_f32 = ple_mod(gids_out).reshape(1, 4, -1)
                err = float((out_f32 - ref_f32).abs().max().item())
                self.assertLessEqual(err, DEFAULT_PARITY_TOL_FP32, f"CPU FP32 err {err:.3e} on cfg {cfg}")

    def test_09_lfu_hot_cache_hit_miss_promotion_eviction_and_oob_cpu(self) -> None:
        shards = _make_synthetic_e8_2bit_shards(num_shards=4, rows_per_shard=128, dim=64, padded_dim=64, fwht_block_size=64, seed=4520)
        desc = _make_qwen4_hash_desc(512, ngram_size=3, heads_per_ngram=4, device="cpu")
        eng = BlackwellPLEE8UVADirectEngine(default_arch=ARCH_RTX5090)
        with eng.wrap_shards(shards, device="cpu") as sh_tbl:
            hc = eng.build_hot_cache(dim=64, hot_slots=16, hot_cache_dtype="bf16", device="cpu")
            toks = torch.tensor([[11, 22]], dtype=torch.int64)
            ctx = torch.tensor([[3, 4]], dtype=torch.int64)

            # 1. Cold miss populates miss_ring
            out_miss = eng.lookup(sh_tbl, hash_desc=desc, new_tokens_i64=toks, prev_context_i64=ctx, hot_cache=hc, out_dtype=torch.bfloat16, backend="cpu")
            tel1 = hc.read_telemetry()
            self.assertEqual(tel1["hits"], 0)
            self.assertEqual(tel1["misses"], 16)
            self.assertEqual(tel1["uva_direct_reads"], 16)

            # 2. Idle promotion moves missed rows into GPU hot cache -> 100% hit on repeat!
            prom = hc.promote_from_miss_ring(sh_tbl, max_promote=16)
            self.assertGreater(prom["inserted"], 0)
            hc.reset_telemetry()
            out_hit = eng.lookup(sh_tbl, hash_desc=desc, new_tokens_i64=toks, prev_context_i64=ctx, hot_cache=hc, out_dtype=torch.bfloat16, backend="cpu")
            tel2 = hc.read_telemetry()
            self.assertEqual(tel2["hits"], 16)
            self.assertEqual(tel2["misses"], 0)
            self.assertEqual(float((out_miss.float() - out_hit.float()).abs().max().item()), 0.0)

            # 3. Capacity eviction when promoting more rows than hot_slots=16
            extra = hc.populate_rows(sh_tbl, list(range(200, 210)))
            self.assertGreater(extra["evicted"], 0)
            self.assertLessEqual(hc.active_entries, 16)

            # 4. Out-of-bounds precomputed gid safely clamps to zero without crash
            oob_gids = torch.tensor([[[999999, -5]]], dtype=torch.int64)
            out_oob = eng.lookup(sh_tbl, precomputed_gids_i64=oob_gids, hot_cache=hc, bypass_hot_cache=True, out_dtype=torch.float32, backend="cpu")
            self.assertTrue(torch.equal(out_oob, torch.zeros_like(out_oob)))

    def test_10_attach_detach_qwen4_runtime_and_fail_closed_gate(self) -> None:
        shards = _make_synthetic_e8_2bit_shards(num_shards=4, rows_per_shard=128, dim=64, padded_dim=64, fwht_block_size=64, seed=4530)
        desc = _make_qwen4_hash_desc(512, ngram_size=3, heads_per_ngram=4, device="cpu")
        rt = _make_mock_qwen4_runtime(shards, desc, device="cpu", compute_dtype=torch.bfloat16)
        ng_mod = rt._ple_fast_info["ple_layers"][0][1].ple_embedding.ngram_embedding
        orig_fwd = ng_mod.forward

        eng, info = attach_to_qwen4_runtime(rt, default_arch=ARCH_RTX5090, hot_slots=128, verify_parity=True)
        self.assertTrue(info["attached"])
        self.assertTrue(info["burst8_ple_unlocked"])
        self.assertEqual(info["layers_bound"], [1])
        self.assertIs(rt._ple_e8_uva_direct_engine, eng)

        # Call hooked ngram_embedding forward & verify JSON-safe telemetry
        q_ids = torch.tensor([[1, 130, 260, 400]], dtype=torch.long)
        got_hooked = ng_mod(q_ids)
        ref_direct = orig_fwd(q_ids)
        self.assertLessEqual(float((got_hooked.float() - ref_direct.float()).abs().max().item()), DEFAULT_PARITY_TOL_BF16)

        # Ring-buffer forward via bound layer
        t_step = torch.tensor([[77]], dtype=torch.int64)
        out_ring = eng.forward_bound_layer(1, new_tokens_i64=t_step, use_internal_ring=True, advance_ring=True)
        self.assertEqual(tuple(out_ring.shape), (1, 1, desc.num_heads * 64))

        tel = rt.ple_e8_uva_direct_telemetry()
        encoded = json.dumps(tel)
        self.assertIn("wave45a", encoded)
        self.assertTrue(tel["parity_ok"])
        self.assertEqual(tel["parity_hash_mismatches"], 0)
        self.assertTrue(tel["zero_host_syncs"])
        self.assertEqual(tel["cpu_fallback_calls"], 0)

        # Clean detach restores original hooks
        eng.detach_from_qwen4_runtime(rt)
        self.assertFalse(hasattr(rt, "_ple_e8_uva_direct_engine"))
        self.assertEqual(ng_mod.forward, orig_fwd)

        # Fail-closed parity gate rejects corrupted output
        with eng.wrap_shards(shards, device="cpu") as sh_tbl:
            with mock.patch.object(eng, "lookup", return_value=torch.full((1, 8, desc.num_heads * 64), 9.9, dtype=torch.bfloat16)):
                with self.assertRaises(PLEE8UVAParityError):
                    eng.verify_parity(sh_tbl, desc, out_dtype=torch.bfloat16, fail_closed=True)


# ---------------------------------------------------------------------------
# 5. Live RTX 5090 (`sm_120a`) / DGX Spark GB10 (`sm_121a`) CUDA Proof (< 512 MiB!)
# ---------------------------------------------------------------------------
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required (skipped under CUDA_VISIBLE_DEVICES='')")
class LiveBlackwellPLEE8UVACUDATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = torch.device("cuda:0")
        cls.cc = torch.cuda.get_device_capability(0)
        cls.arch = detect_runtime_arch(device=cls.dev, allow_import_torch=True)
        cls.is_spark = bool(cls.cc == (12, 1))
        cls.eng = BlackwellPLEE8UVADirectEngine(default_arch="auto", device=cls.dev)
        cls.eng.warmup(arch=cls.arch)

    def test_11_live_cuda_128shard_uva_hit_and_miss_parity_and_variants(self) -> None:
        PLECls = rt_mod.Qwen4CompressedPLEModule
        torch.cuda.reset_peak_memory_stats(self.dev)
        base_alloc = torch.cuda.memory_allocated(self.dev)

        # Real Qwen4 128-shard geometry (`dim=128`, `fwht_block_size=128`, `num_heads=16`, `use_hadamard=True`)
        shards = _make_synthetic_e8_2bit_shards(
            num_shards=QWEN4_PLE_NUM_SHARDS,
            rows_per_shard=512,
            dim=QWEN4_PLE_HEAD_DIM,
            padded_dim=QWEN4_PLE_HEAD_DIM,
            use_hadamard=True,
            fwht_block_size=128,
            seed=4540,
        )
        total_rows = QWEN4_PLE_NUM_SHARDS * 512
        desc = _make_qwen4_hash_desc(
            total_rows,
            ngram_size=3,
            heads_per_ngram=8,
            eos_token_id=QWEN4_PLE_EOS_TOKEN_ID,
            device="cuda:0",
        )
        ple_ref_mod = PLECls(shards, out_dtype=torch.bfloat16, row_cache_slots=0, gpu_row_cache_slots=0)

        with self.eng.wrap_shards(shards, device=self.dev, prefer_zero_copy_register=True) as sh_tbl:
            self.assertEqual(sh_tbl.uva_pinned_shards, QWEN4_PLE_NUM_SHARDS)
            self.assertLess(sh_tbl.shard_meta_vram_bytes / (1024.0 ** 2), 0.25)

            # Full 65,536-slot BF16 hot cache strictly < 32 MiB VRAM!
            hc_bf16 = self.eng.build_hot_cache(dim=128, hot_slots=65536, hot_cache_dtype="bf16", device=self.dev)
            self.assertLess(hc_bf16.vram_mib, DEFAULT_HOT_CACHE_VRAM_BUDGET_MIB)

            rep_bf16 = self.eng.verify_parity(sh_tbl, desc, hot_cache=hc_bf16, out_dtype=torch.bfloat16, fail_closed=True)
            self.assertTrue(rep_bf16["parity_ok"])
            self.assertEqual(rep_bf16["hash_mismatches"], 0)
            self.assertLessEqual(rep_bf16["miss_max_abs_err"], DEFAULT_PARITY_TOL_BF16)
            self.assertLessEqual(rep_bf16["hit_max_abs_err"], DEFAULT_PARITY_TOL_BF16)

            # Direct comparison against real `Qwen4CompressedPLEModule` on 100% UVA miss
            toks = torch.tensor([[19, 248319, 248044, 7, 151645, 99999, 248044, 8888]], dtype=torch.int64, device=self.dev)
            ctx = torch.tensor([[248044, 4242]], dtype=torch.int64, device=self.dev)
            gids_dev = torch.empty((1, 8, 16), dtype=torch.int64, device=self.dev)
            out_bf16 = self.eng.lookup(
                sh_tbl,
                hash_desc=desc,
                new_tokens_i64=toks,
                prev_context_i64=ctx,
                hot_cache=hc_bf16,
                bypass_hot_cache=True,
                out_dtype=torch.bfloat16,
                out_gids_i64=gids_dev,
                synchronize=True,
            )
            ref_bf16 = ple_ref_mod(gids_dev.to("cpu")).reshape(1, 8, -1)
            diff_qwen4 = float((out_bf16.to("cpu", dtype=torch.float32) - ref_bf16.to(torch.float32)).abs().max().item())
            self.assertLessEqual(diff_qwen4, DEFAULT_PARITY_TOL_BF16)

            # Exact FP32 parity (100% miss AND 100% hit with FP32 hot cache!)
            hc_fp32 = self.eng.build_hot_cache(dim=128, hot_slots=4096, hot_cache_dtype="fp32", device=self.dev)
            rep_fp32 = self.eng.verify_parity(sh_tbl, desc, hot_cache=hc_fp32, out_dtype=torch.float32, fail_closed=True)
            self.assertTrue(rep_fp32["parity_ok"])
            self.assertEqual(rep_fp32["hash_mismatches"], 0)
            self.assertLessEqual(rep_fp32["max_abs_err"], DEFAULT_PARITY_TOL_FP32)

            # Optional reduce_heads=True (sum across 16 heads) parity
            out_sum = self.eng.lookup(
                sh_tbl,
                hash_desc=desc,
                new_tokens_i64=toks,
                prev_context_i64=ctx,
                bypass_hot_cache=True,
                out_dtype=torch.float32,
                reduce_heads=True,
                synchronize=True,
            )
            ref_sum = self.eng.lookup(
                sh_tbl,
                hash_desc=desc,
                new_tokens_i64=toks,
                prev_context_i64=ctx,
                bypass_hot_cache=True,
                out_dtype=torch.float32,
                reduce_heads=False,
                synchronize=True,
            ).reshape(1, 8, 16, 128).sum(dim=2)
            self.assertLessEqual(float((out_sum - ref_sum).abs().max().item()), 1e-4)

        # Non-uniform shards + use_hadamard=False + dim!=padded_dim + negative signed int64 multipliers
        shards_nu = _make_synthetic_e8_2bit_shards(
            num_shards=5,
            rows_per_shard=[64, 111, 73, 140, 88],
            dim=52,
            padded_dim=64,
            use_hadamard=False,
            fwht_block_size=0,
            seed=4541,
        )
        desc_nu = _make_qwen4_hash_desc(
            sum(s.num_rows for s in shards_nu),
            ngram_size=4,
            heads_per_ngram=2,
            layer_multipliers=[-7046029254386353131, 20109073645365, -8052911324071, 31415926535897],
            device="cuda:0",
        )
        with self.eng.wrap_shards(shards_nu, device=self.dev) as sh_nu:
            self.assertEqual(sh_nu.uniform_shard_rows, 0)
            rep_nu = self.eng.verify_parity(sh_nu, desc_nu, out_dtype=torch.float32, fail_closed=True)
            self.assertTrue(rep_nu["parity_ok"])
            self.assertLessEqual(rep_nu["max_abs_err"], DEFAULT_PARITY_TOL_FP32)

        # Direct CUDA/unified shard path (DGX Spark GB10 unified RAM mode!)
        shards_uni = _make_synthetic_e8_2bit_shards(
            num_shards=4, rows_per_shard=128, dim=128, padded_dim=128, use_hadamard=True, fwht_block_size=128, seed=4542, device="cuda:0"
        )
        desc_uni = _make_qwen4_hash_desc(512, ngram_size=3, heads_per_ngram=8, device="cuda:0")
        with self.eng.wrap_shards(shards_uni, device=self.dev, unified_direct=True) as sh_uni:
            self.assertTrue(sh_uni.any_unified_direct)
            self.assertEqual(sh_uni.registration_mode, "cuda_unified_direct")
            rep_uni = self.eng.verify_parity(sh_uni, desc_uni, out_dtype=torch.bfloat16, fail_closed=True)
            self.assertTrue(rep_uni["parity_ok"])

        peak_delta_mib = (torch.cuda.max_memory_allocated(self.dev) - base_alloc) / (1024.0 ** 2)
        self.assertLess(peak_delta_mib, 512.0, f"VRAM delta exceeded 512 MiB safety cap: {peak_delta_mib:.2f} MiB")

    def test_12_live_cuda_batched_burst8_and_tree8_spec_verify_parity(self) -> None:
        shards = _make_synthetic_e8_2bit_shards(
            num_shards=16, rows_per_shard=256, dim=128, padded_dim=128, use_hadamard=True, fwht_block_size=128, seed=4550
        )
        desc = _make_qwen4_hash_desc(16 * 256, ngram_size=3, heads_per_ngram=8, device="cuda:0")
        with self.eng.wrap_shards(shards, device=self.dev) as sh_tbl:
            # Test M = 1, 4, 8, 16 sequential Burst batches with B=2!
            for seq_m in (1, 4, 8, 16):
                toks = torch.randint(0, 248320, (2, seq_m), dtype=torch.int64, device=self.dev)
                if seq_m >= 4:
                    toks[0, 2] = desc.eos_token_id
                ctx = torch.tensor([[11, 22], [desc.eos_token_id, 33]], dtype=torch.int64, device=self.dev)
                gids_gpu = torch.empty((2, seq_m, 16), dtype=torch.int64, device=self.dev)
                out_gpu = self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    new_tokens_i64=toks,
                    prev_context_i64=ctx,
                    bypass_hot_cache=True,
                    out_dtype=torch.bfloat16,
                    out_gids_i64=gids_gpu,
                    synchronize=True,
                )
                ref_gids = ref_compute_qwen4_ngram_gids(
                    toks,
                    ngram_size=desc.ngram_size,
                    heads_per_ngram=desc.heads_per_ngram,
                    eos_token_id=desc.eos_token_id,
                    layer_multipliers=desc.layer_multipliers_cpu,
                    head_vocab_sizes=desc.head_vocab_sizes_cpu,
                    head_offsets=desc.head_offsets_cpu,
                    prev_context=ctx,
                )
                self.assertEqual(int(np.sum(gids_gpu.to("cpu").numpy() != ref_gids)), 0)
                ref_vals = torch.from_numpy(
                    sh_tbl.decode_gids_cpu_np(ref_gids.reshape(-1).tolist()).reshape(2, seq_m, 16 * 128)
                ).to(torch.bfloat16).to(torch.float32)
                err = float((out_gpu.to("cpu", dtype=torch.float32) - ref_vals).abs().max().item())
                self.assertLessEqual(err, DEFAULT_PARITY_TOL_BF16, f"Burst M={seq_m} err={err:.3e}")

            # Tree-8 speculative verify with arbitrary branching & mid-tree EOS
            tree_toks = torch.tensor([[500, 501, 248044, 503, 504, 505, 506, 507]], dtype=torch.int64, device=self.dev)
            parents = torch.tensor([-1, 0, 0, 1, 1, 2, 3, 5], dtype=torch.int32, device=self.dev)
            ctx_t = torch.tensor([[77, 88]], dtype=torch.int64, device=self.dev)
            gids_tree = torch.empty((1, 8, 16), dtype=torch.int64, device=self.dev)
            out_tree = self.eng.lookup(
                sh_tbl,
                hash_desc=desc,
                new_tokens_i64=tree_toks,
                prev_context_i64=ctx_t,
                parent_idx_i32=parents,
                bypass_hot_cache=True,
                out_dtype=torch.float32,
                out_gids_i64=gids_tree,
                synchronize=True,
            )
            ref_tree_gids = ref_compute_qwen4_ngram_gids(
                tree_toks,
                ngram_size=desc.ngram_size,
                heads_per_ngram=desc.heads_per_ngram,
                eos_token_id=desc.eos_token_id,
                layer_multipliers=desc.layer_multipliers_cpu,
                head_vocab_sizes=desc.head_vocab_sizes_cpu,
                head_offsets=desc.head_offsets_cpu,
                prev_context=ctx_t,
                parent_idx=parents,
            )
            self.assertEqual(int(np.sum(gids_tree.to("cpu").numpy() != ref_tree_gids)), 0)
            ref_tree_vals = torch.from_numpy(
                sh_tbl.decode_gids_cpu_np(ref_tree_gids.reshape(-1).tolist()).reshape(1, 8, 16 * 128)
            )
            err_tree = float((out_tree.to("cpu") - ref_tree_vals).abs().max().item())
            self.assertLessEqual(err_tree, DEFAULT_PARITY_TOL_FP32)

    def test_13_live_cuda_cudagraph_32step_replay_invariance_mutation_and_poisoning(self) -> None:
        shards = _make_synthetic_e8_2bit_shards(
            num_shards=16, rows_per_shard=256, dim=128, padded_dim=128, use_hadamard=True, fwht_block_size=128, seed=4560
        )
        desc = _make_qwen4_hash_desc(16 * 256, ngram_size=3, heads_per_ngram=8, device="cuda:0")

        with self.eng.wrap_shards(shards, device=self.dev) as sh_tbl:
            hc = self.eng.build_hot_cache(dim=128, hot_slots=2048, hot_cache_dtype="bf16", device=self.dev)
            # Pre-warm a subset of rows so the 32-step replay exercises BOTH hot hits AND UVA misses!
            hc.populate_rows(sh_tbl, list(range(0, 1024)))

            ring_buf, ring_pos = self.eng.create_token_ring(
                batch_size=1, ring_capacity=16, eos_token_id=desc.eos_token_id, device=self.dev
            )
            tok_in = torch.zeros((1, 1), dtype=torch.int64, device=self.dev)
            out_buf = torch.empty((1, 1, 16 * 128), dtype=torch.bfloat16, device=self.dev)
            gids_buf = torch.empty((1, 1, 16), dtype=torch.int64, device=self.dev)

            # Warmup on side stream before capture
            cap_stream = torch.cuda.Stream(device=self.dev)
            cap_stream.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    self.eng.append_token_ring(ring_buf, ring_pos, tok_in, stream=int(cap_stream.cuda_stream))
                    self.eng.lookup(
                        sh_tbl,
                        hash_desc=desc,
                        ring_buf_i64=ring_buf,
                        ring_pos_i32=ring_pos,
                        ring_contains_current=True,
                        seq_len_override=1,
                        hot_cache=hc,
                        out=out_buf,
                        out_gids_i64=gids_buf,
                        stream=int(cap_stream.cuda_stream),
                    )
            torch.cuda.current_stream(self.dev).wait_stream(cap_stream)

            # Reset ring & telemetry cleanly, capture CUDAGraph
            ring_buf.fill_(desc.eos_token_id)
            ring_pos.fill_(15)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.eng.append_token_ring(ring_buf, ring_pos, tok_in)
                self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    ring_buf_i64=ring_buf,
                    ring_pos_i32=ring_pos,
                    ring_contains_current=True,
                    seq_len_override=1,
                    hot_cache=hc,
                    out=out_buf,
                    out_gids_i64=gids_buf,
                )

            # Reset ring after capture so step 0 starts from pure EOS context!
            ring_buf.fill_(desc.eos_token_id)
            ring_pos.fill_(15)
            hc.reset_telemetry()

            seq_32 = [
                100 + i * 7919 if (i % 9 != 4) else desc.eos_token_id
                for i in range(32)
            ]
            ref_gids_all = ref_compute_qwen4_ngram_gids(
                [seq_32],
                ngram_size=desc.ngram_size,
                heads_per_ngram=desc.heads_per_ngram,
                eos_token_id=desc.eos_token_id,
                layer_multipliers=desc.layer_multipliers_cpu,
                head_vocab_sizes=desc.head_vocab_sizes_cpu,
                head_offsets=desc.head_offsets_cpu,
            )
            max_err_32 = 0.0
            for step_i, tok_val in enumerate(seq_32):
                # 1. Poison output & gid buffers BEFORE replay (proves zero stale output!)
                out_buf.fill_(float("nan"))
                gids_buf.fill_(-999)
                # 2. Mutate GPU input token
                tok_in.fill_(tok_val)
                # 3. Replay captured CUDAGraph
                graph.replay()
                torch.cuda.synchronize(self.dev)

                got_gids = gids_buf.to("cpu").numpy().reshape(16)
                exp_gids = ref_gids_all[0, step_i]
                self.assertTrue(np.array_equal(got_gids, exp_gids), f"CUDAGraph hash drift at step {step_i}!")

                got_f32 = out_buf.to("cpu", dtype=torch.float32)
                self.assertTrue(bool(torch.isfinite(got_f32).all().item()), f"NaN poison survived at step {step_i}!")
                ref_step = torch.from_numpy(
                    sh_tbl.decode_gids_cpu_np(exp_gids.tolist()).reshape(1, 1, 16 * 128)
                ).to(torch.bfloat16).to(torch.float32)
                step_err = float((got_f32 - ref_step).abs().max().item())
                max_err_32 = max(max_err_32, step_err)
                self.assertLessEqual(step_err, DEFAULT_PARITY_TOL_BF16, f"CUDAGraph err {step_err:.3e} at step {step_i}")

            tel = hc.read_telemetry()
            self.assertEqual(tel["launches"], 32)
            self.assertEqual(tel["lookups"], 32 * 16)
            self.assertGreater(tel["hits"], 0)
            self.assertGreater(tel["misses"], 0)
            self.assertEqual(tel["hits"] + tel["misses"], 32 * 16)

    def test_14_live_cuda_attach_runtime_and_lfu_promotion(self) -> None:
        shards = _make_synthetic_e8_2bit_shards(
            num_shards=16, rows_per_shard=256, dim=128, padded_dim=128, use_hadamard=True, fwht_block_size=128, seed=4570
        )
        desc = _make_qwen4_hash_desc(16 * 256, ngram_size=3, heads_per_ngram=8, device="cpu")
        rt = _make_mock_qwen4_runtime(shards, desc, device="cuda:0", compute_dtype=torch.bfloat16)

        eng, info = attach_to_qwen4_runtime(rt, default_arch="auto", hot_slots=4096, verify_parity=True)
        try:
            self.assertTrue(info["attached"])
            self.assertTrue(info["burst8_ple_unlocked"])
            self.assertLess(info["vram_mib"], DEFAULT_TOTAL_VRAM_BUDGET_MIB)

            toks = torch.tensor([[55, 66, 77, 88]], dtype=torch.int64, device=self.dev)
            ctx = torch.tensor([[12, 34]], dtype=torch.int64, device=self.dev)
            ent = eng._layers[1]
            ent["hot_cache"].reset_telemetry()

            out1 = eng.forward_bound_layer(1, new_tokens_i64=toks, prev_context_i64=ctx)
            torch.cuda.synchronize(self.dev)
            tel1 = eng.telemetry()
            self.assertEqual(tel1["hits"], 0)
            self.assertEqual(tel1["misses"], 64)

            prom = eng.promote_all_layers(max_promote=128)
            self.assertGreater(prom[1]["inserted"], 0)
            ent["hot_cache"].reset_telemetry()

            out2 = eng.forward_bound_layer(1, new_tokens_i64=toks, prev_context_i64=ctx)
            torch.cuda.synchronize(self.dev)
            tel2 = eng.telemetry()
            self.assertEqual(tel2["hits"], 64)
            self.assertEqual(tel2["misses"], 0)
            self.assertEqual(float((out1.float() - out2.float()).abs().max().item()), 0.0)
            self.assertTrue(tel2["zero_host_syncs"])
            self.assertEqual(tel2["cpu_fallback_calls"], 0)
        finally:
            eng.detach_from_qwen4_runtime(rt)
        self.assertFalse(hasattr(rt, "_ple_e8_uva_direct_engine"))

    def test_15_live_cuda_benchmark_100pct_miss_uva_vs_cpu_fallback(self) -> None:
        PLECls = rt_mod.Qwen4CompressedPLEModule
        torch.cuda.reset_peak_memory_stats(self.dev)
        base_alloc = torch.cuda.memory_allocated(self.dev)

        # Full 128-shard Qwen4 layout (`128` shards x `4096` rows = `524,288` rows, `~17.8 MB` pinned host RAM!)
        shards = _make_synthetic_e8_2bit_shards(
            num_shards=QWEN4_PLE_NUM_SHARDS,
            rows_per_shard=4096,
            dim=QWEN4_PLE_HEAD_DIM,
            padded_dim=QWEN4_PLE_HEAD_DIM,
            use_hadamard=True,
            fwht_block_size=128,
            seed=4580,
        )
        per_head = 32749
        desc = Qwen4PLENGramHashDescriptor.from_parameters(
            ngram_size=3,
            heads_per_ngram=8,
            eos_token_id=QWEN4_PLE_EOS_TOKEN_ID,
            layer_multipliers=[23703573157769, 20109073645365, 8052911324071],
            head_vocab_sizes=[per_head] * 16,
            head_offsets=[i * per_head for i in range(16)],
            device=self.dev,
        )
        ple_cpu_mod = PLECls(shards, out_dtype=torch.bfloat16, row_cache_slots=0, gpu_row_cache_slots=0)

        with self.eng.wrap_shards(shards, device=self.dev, prefer_zero_copy_register=True) as sh_tbl:
            hc = self.eng.build_hot_cache(dim=128, hot_slots=65536, hot_cache_dtype="bf16", device=self.dev)
            ring_buf, ring_pos = self.eng.create_token_ring(
                batch_size=1, ring_capacity=16, eos_token_id=desc.eos_token_id, device=self.dev
            )
            tok_in = torch.tensor([[1001]], dtype=torch.int64, device=self.dev)
            out_m1 = torch.empty((1, 1, 2048), dtype=torch.bfloat16, device=self.dev)

            # Warmup & capture 100% miss CUDAGraph (ring append + UVA lookup)
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(5):
                    self.eng.append_token_ring(ring_buf, ring_pos, tok_in, stream=int(s.cuda_stream))
                    self.eng.lookup(
                        sh_tbl,
                        hash_desc=desc,
                        ring_buf_i64=ring_buf,
                        ring_pos_i32=ring_pos,
                        ring_contains_current=True,
                        seq_len_override=1,
                        hot_cache=hc,
                        bypass_hot_cache=True,
                        out=out_m1,
                        stream=int(s.cuda_stream),
                    )
            torch.cuda.current_stream(self.dev).wait_stream(s)

            g_cold_step = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cold_step):
                self.eng.append_token_ring(ring_buf, ring_pos, tok_in)
                self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    ring_buf_i64=ring_buf,
                    ring_pos_i32=ring_pos,
                    ring_contains_current=True,
                    seq_len_override=1,
                    hot_cache=hc,
                    bypass_hot_cache=True,
                    out=out_m1,
                )

            g_miss_pure = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_miss_pure):
                self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    ring_buf_i64=ring_buf,
                    ring_pos_i32=ring_pos,
                    ring_contains_current=True,
                    seq_len_override=1,
                    hot_cache=hc,
                    bypass_hot_cache=True,
                    out=out_m1,
                )

            # Burst-8 M=8 100% UVA miss CUDAGraph
            toks_m8 = torch.arange(60000, 60008, dtype=torch.int64, device=self.dev).unsqueeze(0)
            ctx_m8 = torch.tensor([[11, 22]], dtype=torch.int64, device=self.dev)
            out_m8 = torch.empty((1, 8, 2048), dtype=torch.bfloat16, device=self.dev)
            g_m8 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_m8):
                self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    new_tokens_i64=toks_m8,
                    prev_context_i64=ctx_m8,
                    hot_cache=hc,
                    bypass_hot_cache=True,
                    out=out_m8,
                )

            # 100% hot-cache hit CUDAGraph
            gids_hit = torch.empty((1, 1, 16), dtype=torch.int64, device=self.dev)
            self.eng.lookup(
                sh_tbl,
                hash_desc=desc,
                ring_buf_i64=ring_buf,
                ring_pos_i32=ring_pos,
                ring_contains_current=True,
                seq_len_override=1,
                bypass_hot_cache=True,
                out=out_m1,
                out_gids_i64=gids_hit,
                synchronize=True,
            )
            hc.populate_rows(sh_tbl, gids_hit.to("cpu").reshape(-1).tolist())
            g_hit_pure = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_hit_pure):
                self.eng.lookup(
                    sh_tbl,
                    hash_desc=desc,
                    ring_buf_i64=ring_buf,
                    ring_pos_i32=ring_pos,
                    ring_contains_current=True,
                    seq_len_override=1,
                    hot_cache=hc,
                    bypass_hot_cache=False,
                    out=out_m1,
                )

            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            # 1. Cold 256-token stepping (distinct random cold UVA reads every token!)
            cold_toks = torch.arange(70000, 70256, dtype=torch.int64, device=self.dev)
            torch.cuda.synchronize(self.dev)
            ev0.record()
            for i in range(256):
                tok_in.copy_(cold_toks[i : i + 1].unsqueeze(0))
                g_cold_step.replay()
            ev1.record()
            torch.cuda.synchronize(self.dev)
            cold_step_us = ev0.elapsed_time(ev1) * 1000.0 / 256.0

            # 2. Pure M=1 100% miss kernel
            ev0.record()
            for _ in range(500):
                g_miss_pure.replay()
            ev1.record()
            torch.cuda.synchronize(self.dev)
            pure_miss_us = ev0.elapsed_time(ev1) * 1000.0 / 500.0

            # 3. Pure M=1 100% hit kernel
            ev0.record()
            for _ in range(500):
                g_hit_pure.replay()
            ev1.record()
            torch.cuda.synchronize(self.dev)
            pure_hit_us = ev0.elapsed_time(ev1) * 1000.0 / 500.0

            # 4. M=8 Burst-8 100% miss kernel
            ev0.record()
            for _ in range(500):
                g_m8.replay()
            ev1.record()
            torch.cuda.synchronize(self.dev)
            burst8_per_tok_us = (ev0.elapsed_time(ev1) * 1000.0 / 500.0) / 8.0

            # 5. CPU Qwen4CompressedPLEModule fallback
            gids_cpu = gids_hit.to("cpu")
            t0 = time.perf_counter()
            for _ in range(40):
                _ = ple_cpu_mod(gids_cpu).to(self.dev)
            torch.cuda.synchronize(self.dev)
            cpu_fallback_us = (time.perf_counter() - t0) * 1e6 / 40.0

            speedup_m1_cold = cpu_fallback_us / max(0.01, cold_step_us)
            speedup_m1_pure = cpu_fallback_us / max(0.01, pure_miss_us)
            speedup_burst8 = cpu_fallback_us / max(0.01, burst8_per_tok_us)
            peak_vram_mib = (torch.cuda.max_memory_allocated(self.dev) - base_alloc) / (1024.0 ** 2)

            print(
                f"\n[Wave 45A Live {self.arch}] 128-shard PLE E8-2bit UVA Benchmark:\n"
                f"  M=1 Cold 256-tok UVA miss (+ring_append): {cold_step_us:.2f} us/tok ({speedup_m1_cold:.1f}x vs CPU)\n"
                f"  M=1 Pure 100% UVA miss kernel:            {pure_miss_us:.2f} us/tok ({speedup_m1_pure:.1f}x vs CPU)\n"
                f"  M=1 Pure 100% Hot-65K hit kernel:         {pure_hit_us:.2f} us/tok\n"
                f"  M=8 Burst-8 100% UVA miss kernel:         {burst8_per_tok_us:.2f} us/tok ({speedup_burst8:.1f}x vs CPU)\n"
                f"  CPU Qwen4CompressedPLEModule fallback:    {cpu_fallback_us:.1f} us/tok\n"
                f"  VRAM delta (Hot-65K + 128-shard meta):    {peak_vram_mib:.2f} MiB (reg={sh_tbl.registration_mode})"
            )

            # Architecture-aware strict latency & speedup gates (`sm_120a` RTX 5090 vs `sm_121a` GB10)
            max_miss_us = 120.0 if self.is_spark else 50.0
            min_speedup = 30.0 if self.is_spark else 100.0
            self.assertLess(cold_step_us, max_miss_us, f"100% cold UVA miss too slow: {cold_step_us:.2f} us")
            self.assertLess(pure_miss_us, max_miss_us, f"Pure 100% UVA miss too slow: {pure_miss_us:.2f} us")
            self.assertGreater(speedup_m1_cold, min_speedup, f"Speedup vs CPU too low: {speedup_m1_cold:.1f}x")
            self.assertLess(peak_vram_mib, 512.0, f"Peak VRAM exceeded 512 MiB: {peak_vram_mib:.2f} MiB")


if __name__ == "__main__":
    unittest.main(verbosity=2)
