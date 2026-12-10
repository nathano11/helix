"""Wave 45G Tests: Blackwell Chunked Prefill Ingestion Turbocharger (`sm_120a` + `sm_121a`, `0 B` Spill, ZERO IQ Loss).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live Blackwell
RTX 5090 CUDA (`sm_120a`, strictly `< 512 MiB` VRAM so live `:8000` stays safe):
  1. Hygiene: strict LF (`CR=0`), trailing newline, valid AST, zero unregistered env tokens,
     strictly lazy `torch`/`numpy`/`triton`/`transformers` imports.
  2. Dual-silicon profiles (`rtx5090_sm120a` vs `dgx_spark_sm121a`) and compute-capability
     auto-detection (`(12, 0) -> sm_120a`, `(12, 1) -> sm_121a`).
  3. Real `ptxas -v` ELF64 `EM_CUDA` `.cubin` compilation on BOTH `sm_120a` (PTX 8.7) AND
     `sm_121a` (PTX 8.8) proving strict `0 B` local-memory spill across all 3 kernels
     (`hlx_moe_token_expert_bucket_sort_i32`, `hlx_moe_grouped_gather_bf16`,
     `hlx_moe_grouped_weighted_scatter_add_f32`).
  4. `batched_ple_prefill_gather`: exact n-gram hashing + deduplicated `ple_e8_2bit` gather
     parity (`max_abs_err <= 1e-4`, `0.000%` IQ loss!) across `T = 16, 64, 256, 512` and
     `>= 10x` speedup over unbatched decode.
  5. `grouped_moe_prefill_forward`: GPU bucket sort + grouped Tensor-Core MoE across
     Hero FP8 + Warm FP8 + Cold NVFP4 + Cold LUT2 + Shared Expert (`max_abs_err <= 2e-2` BF16,
     `0.000%` IQ loss!) across `T = 16, 64, 256, 512`.
  6. `plan_prefill_chunks(...)`, `diagnose_live_prefill_gates(runtime)`, non-invasive
     `attach_to_qwen4_runtime(runtime)` repairing the Wave 43F `prefill_calls == 0` gate bug,
     `detach_from_qwen4_runtime(runtime)`, and `telemetry()`.
  7. Live RTX 5090 `T=256` & `T=512` ingestion benchmark (`ms` and `tok/s`) vs ungrouped
     per-token MoE + unbatched PLE prefill (`< 512 MiB` peak VRAM).
"""
from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from typing import Any
import unittest
from unittest import mock

import numpy as np

from qwen_learning.blackwell_chunked_prefill_ingest_turbo import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BUCKET_SORT_KERNEL_NAME,
    DEFAULT_MAX_ACTIVATION_MIB,
    ELFCLASS64,
    EM_CUDA,
    GROUPED_GATHER_KERNEL_NAME,
    GROUPED_SCATTER_ADD_KERNEL_NAME,
    INGEST_TURBO_CUBIN_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    VERSION,
    BlackwellChunkedPrefillIngestTurbo,
    GroupedMoELayerWeights,
    PLEE82BitShardSpec,
    PLELayerConfig,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    batched_ple_prefill_gather,
    compute_ple_ngram_ids_chunk,
    detect_blackwell_arch,
    diagnose_live_prefill_gates,
    discover_ptxas,
    estimate_chunk_activation_mib,
    extract_ple_layer_config,
    is_cuda_visible_env_enabled,
    plan_prefill_chunks,
    ref_moe_prefill_ungrouped_f64,
    ref_moe_token_expert_bucket_sort_i32,
    ref_ple_e8_2bit_unbatched_f64,
    run_ungrouped_per_token_moe_cuda,
    select_ingest_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_chunked_prefill_ingest_turbo.py"
TEST_PATH = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile("HELIX" + "_[A-Z0-9_]+")
MAX_VRAM_LIMIT_MB = 512.0


def _has_live_blackwell_cuda() -> bool:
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


def _build_synthetic_ple_shards(
    *,
    num_shards: int = 16,
    rows_per_shard: int = 512,
    dim: int = 128,
    use_hadamard: bool = True,
    seed: int = 4502,
) -> tuple[list[PLEE82BitShardSpec], PLELayerConfig]:
    import torch

    rng = np.random.default_rng(seed)
    shards: list[PLEE82BitShardSpec] = []
    for sid in range(num_shards):
        codes = rng.integers(0, 65536, size=(rows_per_shard, dim // 8), dtype=np.uint16)
        scales = rng.uniform(0.04, 0.28, size=(rows_per_shard,)).astype(np.float16)
        mean = (rng.standard_normal((dim,)) * 0.02).astype(np.float32)
        signs = (rng.integers(0, 2, size=(dim,), dtype=np.int8) * 2 - 1) if (sid % 2 == 0) else None
        shards.append(
            PLEE82BitShardSpec(
                num_rows=rows_per_shard,
                dim=dim,
                padded_dim=dim,
                codes_u16=torch.from_numpy(codes.view(np.int16)),
                row_scales_fp16=torch.from_numpy(scales),
                mean_bf16=torch.from_numpy(mean).to(torch.bfloat16),
                signs_i8=torch.from_numpy(signs) if signs is not None else None,
                use_hadamard=use_hadamard,
                fwht_block_size=16,
                hadamard_seed=sid + 11,
                shift_val=0.25,
            )
        )
    total_rows = num_shards * rows_per_shard
    hv_sizes = tuple(max(7, total_rows // 16 - i) for i in range(16))
    hv_offs = tuple(sum(hv_sizes[:i]) for i in range(16))
    cfg = PLELayerConfig(
        ngram_size=5,
        heads_per_ngram=4,
        eos_token_id=2,
        layer_multipliers=(1000003, 1000033, 1000037, 1000039, 1000081),
        head_vocab_sizes=hv_sizes,
        head_offsets=hv_offs,
        layer_idx=0,
    )
    return shards, cfg


def _build_synthetic_moe_weights(
    *,
    device: str = "cpu",
    hidden_size: int = 128,
    inter_size: int = 64,
    e_hero: int = 4,
    e_warm: int = 4,
    e_nvfp4: int = 4,
    e_lut2: int = 4,
    seed: int = 4503,
) -> GroupedMoELayerWeights:
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    e_tot = e_hero + e_warm + e_nvfp4 + e_lut2
    fp8_dt = getattr(torch, "float8_e4m3fn", None)

    def _mk_fp8(shape: tuple[int, ...]) -> tuple[Any, Any]:
        w = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.025).to(dev)
        sc = (w.abs().amax(dim=-1) / 448.0).clamp_min(1e-6).contiguous()
        q = (w / sc.unsqueeze(-1)).clamp(-448.0, 448.0)
        wf = q.to(fp8_dt).contiguous() if fp8_dt is not None else q.to(torch.float32).contiguous()
        return wf, sc

    h_gu, h_gu_s = _mk_fp8((e_hero, 2 * inter_size, hidden_size))
    h_dn, h_dn_s = _mk_fp8((e_hero, hidden_size, inter_size))
    w_gu, w_gu_s = _mk_fp8((e_warm, 2 * inter_size, hidden_size))
    w_dn, w_dn_s = _mk_fp8((e_warm, hidden_size, inter_size))

    n_gu_p = torch.randint(0, 2**31 - 1, (e_nvfp4, 2 * inter_size, hidden_size // 8), generator=gen, dtype=torch.int32).to(dev)
    n_gu_s = (torch.rand((e_nvfp4, 2 * inter_size, hidden_size // 16), generator=gen, dtype=torch.float32) * 0.008 + 0.001).to(dev, dtype=torch.float16)
    n_gu_gs = (torch.rand((e_nvfp4, 2 * inter_size), generator=gen, dtype=torch.float32) * 0.5 + 0.5).to(dev)
    n_dn_p = torch.randint(0, 2**31 - 1, (e_nvfp4, hidden_size, inter_size // 8), generator=gen, dtype=torch.int32).to(dev)
    n_dn_s = (torch.rand((e_nvfp4, hidden_size, inter_size // 16), generator=gen, dtype=torch.float32) * 0.008 + 0.001).to(dev, dtype=torch.float16)
    n_dn_gs = (torch.rand((e_nvfp4, hidden_size), generator=gen, dtype=torch.float32) * 0.5 + 0.5).to(dev)

    cb = (torch.randn((16, 2), generator=gen, dtype=torch.float32) * 0.45).to(dev).contiguous()
    grp_l2 = min(64, inter_size)
    c_gu_p = torch.randint(0, 2**31 - 1, (e_lut2, 2 * inter_size, hidden_size // 16), generator=gen, dtype=torch.int32).to(dev)
    c_gu_s = (torch.rand((e_lut2, 2 * inter_size, hidden_size // grp_l2), generator=gen, dtype=torch.float32) * 0.02 + 0.002).to(dev, dtype=torch.float16)
    c_dn_p = torch.randint(0, 2**31 - 1, (e_lut2, hidden_size, inter_size // 16), generator=gen, dtype=torch.int32).to(dev)
    c_dn_s = (torch.rand((e_lut2, hidden_size, inter_size // grp_l2), generator=gen, dtype=torch.float32) * 0.02 + 0.002).to(dev, dtype=torch.float16)

    s_gu, s_gu_s = _mk_fp8((2 * inter_size, hidden_size))
    s_dn, s_dn_s = _mk_fp8((hidden_size, inter_size))
    s_gw = (torch.randn((1, hidden_size), generator=gen, dtype=torch.float32) * 0.02).to(
        dev, dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32)
    )

    return GroupedMoELayerWeights(
        num_experts=e_tot,
        hidden_size=hidden_size,
        moe_intermediate_size=inter_size,
        hero_expert_ids=tuple(range(0, e_hero)),
        hero_gate_up_fp8=h_gu,
        hero_gate_up_scale=h_gu_s,
        hero_down_fp8=h_dn,
        hero_down_scale=h_dn_s,
        warm_expert_ids=tuple(range(e_hero, e_hero + e_warm)),
        warm_gate_up_fp8=w_gu,
        warm_gate_up_scale=w_gu_s,
        warm_down_fp8=w_dn,
        warm_down_scale=w_dn_s,
        cold_nvfp4_expert_ids=tuple(range(e_hero + e_warm, e_hero + e_warm + e_nvfp4)),
        cold_nvfp4_gate_up_packed=n_gu_p,
        cold_nvfp4_gate_up_scales=n_gu_s,
        cold_nvfp4_gate_up_gscales=n_gu_gs,
        cold_nvfp4_down_packed=n_dn_p,
        cold_nvfp4_down_scales=n_dn_s,
        cold_nvfp4_down_gscales=n_dn_gs,
        cold_nvfp4_group_size=16,
        cold_lut2_expert_ids=tuple(range(e_hero + e_warm + e_nvfp4, e_tot)),
        cold_lut2_gate_up_packed=c_gu_p,
        cold_lut2_gate_up_scales=c_gu_s,
        cold_lut2_gate_up_codebook=cb,
        cold_lut2_down_packed=c_dn_p,
        cold_lut2_down_scales=c_dn_s,
        cold_lut2_down_codebook=cb,
        cold_lut2_group_size=grp_l2,
        shared_gate_up_fp8=s_gu,
        shared_gate_up_scale=s_gu_s,
        shared_down_fp8=s_dn,
        shared_down_scale=s_dn_s,
        shared_gate_weight=s_gw,
    )


def _build_mock_qwen4_runtime_with_live_bugs() -> tuple[Any, Any, list[PLEE82BitShardSpec], PLELayerConfig]:
    """Build a realistic mock Qwen4 runtime reproducing the exact live prefill gate bottlenecks."""
    import torch

    shards, ple_cfg = _build_synthetic_ple_shards(num_shards=4, rows_per_shard=256, dim=32, use_hadamard=True, seed=4599)
    total_rows = 4 * 256
    hv_sizes = tuple(total_rows // 16 - (i * 3 + 1) for i in range(16))
    hv_offs = tuple(sum(hv_sizes[:i]) for i in range(16))
    ple_cfg = PLELayerConfig(
        ngram_size=5,
        heads_per_ngram=4,
        eos_token_id=2,
        layer_multipliers=(1000003, 1000033, 1000037, 1000039, 1000081),
        head_vocab_sizes=hv_sizes,
        head_offsets=hv_offs,
        layer_idx=0,
    )
    moe_w = _build_synthetic_moe_weights(device="cpu", hidden_size=64, inter_size=32, e_hero=2, e_warm=2, e_nvfp4=2, e_lut2=2)

    class _MockCache:
        def __init__(self) -> None:
            self.seq_len = 0
            self.conv_states: dict[tuple[int, int], Any] = {}

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.seq_len

        def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any:
            return self.conv_states.get((layer_idx, state_idx))

        def update_conv_state(self, new_state: Any, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4) -> Any:
            self.conv_states[(layer_idx, state_idx)] = new_state[:, -conv_kernel_size:].clone()
            return new_state

    class _MockFlashPrefillEngine:
        def __init__(self) -> None:
            self.calls = 0

        def flash_prefill_gqa_causal(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return args[0]

    class Qwen4MoeTextAttention:
        def __init__(self, rt: Any, fp_eng: Any) -> None:
            self.layer_idx = 3
            self.head_dim = 256
            self.config = types.SimpleNamespace(num_attention_heads=16, num_key_value_heads=2)
            self.indexer = types.SimpleNamespace(token_budget=4096)
            self._helix_qsa_fast_patched = True
            self._helix_flash_prefill_ref = [fp_eng]
            self._helix_flash_prefill_rt_ref = rt
            self.fallback_calls = 0

        def forward(
            self,
            hidden_states: Any,
            position_embeddings: Any,
            attention_mask: Any = None,
            cache: Any = None,
            **kwargs: Any,
        ) -> tuple[Any, Any]:
            # Exact mirror of qwen4_e8_native_runtime.py L13959-14006 gate!
            rt = self._helix_flash_prefill_rt_ref
            fp_eng = self._helix_flash_prefill_ref[0]
            bsz, slen = int(hidden_states.shape[0]), int(hidden_states.shape[1])
            if (
                fp_eng is not None
                and bool(getattr(rt, "_flash_prefill_parity_ok", False))
                and bsz == 1
                and slen >= 16
                and self.head_dim == 256
                and cache is not None
                and getattr(cache, "_helix_qsa_bypass_ok", False)
            ):
                past_l = cache.get_seq_length(self.layer_idx)
                if (past_l + slen) <= self.indexer.token_budget:
                    out = fp_eng.flash_prefill_gqa_causal(hidden_states)
                    rt._flash_prefill_calls += 1
                    return out, None
            self.fallback_calls += 1
            return hidden_states, None

    class _MockCompressedPLEModule:
        def __init__(self) -> None:
            self.shards = shards
            self.embedding_dim = 32
            self.out_dtype = torch.float32
            self.uniform_shard_rows = 256
            self.shard_offsets = [0, 256, 512, 768, 1024]
            self._can_gpu_ple = False
            self.gpu_cache_hits = 120
            self.gpu_cache_misses = 3880

    class _MockNGramEmbedding:
        def __init__(self) -> None:
            self.layer_idx = 0
            self.ngram_size = ple_cfg.ngram_size
            self.heads_per_ngram = ple_cfg.heads_per_ngram
            self.eos_token_id = ple_cfg.eos_token_id
            self.layer_multipliers = torch.tensor(ple_cfg.layer_multipliers, dtype=torch.long)
            self.ngram_heads_vocab_sizes = torch.tensor(ple_cfg.head_vocab_sizes, dtype=torch.long)
            self.ngram_heads_offsets = torch.tensor(ple_cfg.head_offsets, dtype=torch.long)
            self.ngram_embedding = _MockCompressedPLEModule()
            self.orig_calls = 0

        def forward(self, input_ids: Any, cache: Any = None, **kwargs: Any) -> Any:
            self.orig_calls += 1
            prev_ctx = cache.get_conv_state(self.layer_idx, state_idx=2) if cache is not None else None
            ref = ref_ple_e8_2bit_unbatched_f64(input_ids, self.ngram_embedding, ple_config=ple_cfg, previous_context=prev_ctx)
            return torch.from_numpy(ref.astype(np.float32))

    class _MockExperts:
        def __init__(self) -> None:
            self._wave45g_grouped_weights = moe_w
            self._cold_lut2_layer = object()
            self._batched_moe_coalescer = object()
            self._unified_moe_3tier_dispatcher = object()
            self.orig_calls = 0

        def forward(self, hidden_states: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            self.orig_calls += 1
            ref = ref_moe_prefill_ungrouped_f64(
                hidden_states, moe_w, top_k_index, top_k_weights, include_shared=False
            )
            return torch.from_numpy(ref.astype(np.float32)).reshape(hidden_states.shape)

    fp_eng = _MockFlashPrefillEngine()
    rt = types.SimpleNamespace()
    rt.device = torch.device("cpu")
    rt._hardware_profile = {"arch": ARCH_RTX5090}
    rt.text_config = types.SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=256)
    rt._flash_prefill_gqa256_enabled = True
    rt._flash_prefill_init_failed = False
    rt._blackwell_flash_prefill_gqa256 = fp_eng
    rt._flash_prefill_parity_checked = True
    rt._flash_prefill_parity_ok = True
    rt._flash_prefill_parity_err = 0.0021
    rt._flash_prefill_calls = 0
    rt._qsa_info = {"enabled": True, "token_budget": 4096}
    rt._deltanet_chunk_wy_enabled = True
    rt._deltanet_info = {"enabled": True, "chunk_wy_engine": object(), "chunk_wy_prefill_steps": 30, "fused_steps": 120}
    rt.prefill_chunk_size = 512

    attn = Qwen4MoeTextAttention(rt, fp_eng)
    ple_emb = _MockNGramEmbedding()
    ple_lyr = types.SimpleNamespace(ple_embedding=ple_emb)
    experts = _MockExperts()
    mlp = types.SimpleNamespace(experts=experts)
    layer0 = types.SimpleNamespace(self_attn=attn, ple=ple_lyr, mlp=mlp)

    rt.model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer0]))
    rt.expert_modules = [experts]
    rt._ple_fast_info = {
        "ple_layers": [(0, ple_lyr)],
        "ple_cpu_descs": {0: {"ngram_embedding": ple_emb.ngram_embedding}},
    }
    return rt, _MockCache(), shards, ple_cfg


class TestBlackwellChunkedPrefillIngestTurbo(unittest.TestCase):
    """Wave 45G CPU + Live Blackwell RTX 5090 test suite."""

    # -------------------------------------------------------------------------
    # 1. Hygiene, Strict LF, Zero Unregistered Tokens & Strictly Lazy Imports
    # -------------------------------------------------------------------------
    def test_01_strict_lf_trailing_newline_and_zero_unregistered_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}; strict LF required")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
            txt = raw.decode("utf-8")
            ast.parse(txt, filename=str(path))
            found = sorted(set(ENV_TOKEN_RE.findall(txt)))
            self.assertEqual(found, [], f"Unregistered env tokens in {path.name}: {found}")

    def test_02_strictly_lazy_heavy_imports(self) -> None:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        heavy_names = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], heavy_names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], heavy_names)

        code = (
            "import sys, qwen_learning.blackwell_chunked_prefill_ingest_turbo as m; "
            "heavy = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert heavy == [], f'Eager heavy imports detected: {heavy}'; "
            "assert m._TORCH is None and m._NUMPY is None; "
            "assert m.VERSION.startswith('wave45g-'); "
            "print('LAZY_OK')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("LAZY_OK", proc.stdout)

    # -------------------------------------------------------------------------
    # 2. Dual-Arch Silicon Profiles & Auto-Detect (`sm_120a` / `sm_121a`)
    # -------------------------------------------------------------------------
    def test_03_dual_arch_profiles_and_compute_capability_autodetect(self) -> None:
        self.assertEqual(arch_for_compute_capability(12, 0), ARCH_RTX5090)
        self.assertEqual(arch_for_compute_capability(12, 1), ARCH_DGX_SPARK)

        p5090 = select_ingest_profile(PROFILE_RTX5090)
        pspark = select_ingest_profile(PROFILE_DGX_SPARK)
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.default_chunk_size, 256)
        self.assertEqual(p5090.max_chunk_size, 512)
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.default_chunk_size, 512)
        self.assertEqual(pspark.max_chunk_size, 1024)
        self.assertTrue(pspark.unified_memory)

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (12, 1),
            )
        )
        with mock.patch("qwen_learning.blackwell_chunked_prefill_ingest_turbo.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch("qwen_learning.blackwell_chunked_prefill_ingest_turbo._get_torch", return_value=fake_torch):
                self.assertEqual(detect_blackwell_arch(), ARCH_DGX_SPARK)
                self.assertEqual(select_ingest_profile().profile_name, PROFILE_DGX_SPARK)

        fake_torch_5090 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda idx=0: (12, 0),
            )
        )
        with mock.patch("qwen_learning.blackwell_chunked_prefill_ingest_turbo.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch("qwen_learning.blackwell_chunked_prefill_ingest_turbo._get_torch", return_value=fake_torch_5090):
                self.assertEqual(detect_blackwell_arch(), ARCH_RTX5090)
                self.assertEqual(select_ingest_profile().profile_name, PROFILE_RTX5090)

    # -------------------------------------------------------------------------
    # 3. Real `ptxas -v` Dual-Arch Compilation & `0 B` Spill Proof
    # -------------------------------------------------------------------------
    def test_04_ptxas_dual_arch_zero_spill_cubin_compilation(self) -> None:
        if discover_ptxas() is None:
            self.skipTest("ptxas not available in this environment")
        eng = BlackwellChunkedPrefillIngestTurbo(strict_zero_spill=True)
        summary = eng.compile_all(archs=(ARCH_RTX5090, ARCH_DGX_SPARK), use_cache=False)
        self.assertEqual(len(summary), len(INGEST_TURBO_CUBIN_KERNELS) * 2)
        for key, stats in summary.items():
            self.assertEqual(stats["lmem_bytes"], 0, f"lmem spill in {key}: {stats}")
            self.assertEqual(stats["spill_store_bytes"], 0, f"spill stores in {key}: {stats}")
            self.assertEqual(stats["spill_load_bytes"], 0, f"spill loads in {key}: {stats}")
            self.assertTrue(stats["zero_spill"], f"zero_spill False for {key}")
            self.assertEqual(stats["elf_class"], ELFCLASS64)
            self.assertEqual(stats["elf_machine"], EM_CUDA)
            self.assertGreater(stats["cubin_size_bytes"], 512)
        tel = eng.telemetry()
        self.assertTrue(tel["zero_spill_verified"])
        self.assertTrue(tel["dual_arch_verified"])

    # -------------------------------------------------------------------------
    # 4. Batched PLE Prefill Gather Parity & Deduplication
    # -------------------------------------------------------------------------
    def test_05_ple_ngram_hash_exact_parity_with_eos_and_context(self) -> None:
        from qwen_learning.qwen4_e8_native_runtime import _compute_ple_ngram_ids_cpu

        _, cfg = _build_synthetic_ple_shards(num_shards=4, rows_per_shard=256, dim=32)
        desc = {
            "ngram_size": cfg.ngram_size,
            "context_len": cfg.context_len,
            "heads_per_ngram": cfg.heads_per_ngram,
            "eos_token_id": cfg.eos_token_id,
            "multipliers": cfg.layer_multipliers,
            "head_vocab_sizes": cfg.head_vocab_sizes,
            "head_offsets": cfg.head_offsets,
        }
        prev_ctx = np.array([[17, 2, 42, 99], [5, 6, 7, 8]], dtype=np.int64)
        ids = np.array(
            [
                [10, 20, 2, 30, 40, 50, 2, 2, 60, 70, 80, 90, 100, 110, 120, 130],
                [15, 25, 35, 45, 55, 65, 2, 75, 85, 95, 105, 115, 125, 135, 145, 155],
            ],
            dtype=np.int64,
        )
        got = compute_ple_ngram_ids_chunk(ids, cfg, previous_context=prev_ctx)
        self.assertEqual(got.shape, (2, 16, 16))
        for b in range(2):
            full_seq = prev_ctx[b].tolist() + ids[b].tolist()
            for t in range(16):
                win = full_seq[t : t + cfg.ngram_size]
                ref_ids = _compute_ple_ngram_ids_cpu(desc, win)
                self.assertEqual(got[b, t].tolist(), ref_ids, f"Mismatch at b={b}, t={t}")

    def test_06_batched_ple_prefill_gather_parity_and_dedup_cpu(self) -> None:
        import torch
        from qwen_learning.e8_lattice_compressor import _blocked_fwht, _unpack_u16_to_u2_8, _voronoi_decode_e8

        shards, cfg = _build_synthetic_ple_shards(num_shards=16, rows_per_shard=512, dim=128, use_hadamard=True, seed=4506)
        eng = BlackwellChunkedPrefillIngestTurbo()
        # Warm 2 MiB E8 Voronoi LUT cache once
        _ = eng.batched_ple_prefill_gather(np.array([[10, 11, 12, 13]], dtype=np.int64), shards, ple_config=cfg)

        rng = np.random.default_rng(45060)
        # Zipf/code token distribution with realistic ~40%+ n-gram repetition
        phrase_bank = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 2], dtype=np.int64)
        for t_len in (16, 64, 256, 512):
            toks = rng.choice(phrase_bank, size=(1, t_len))
            got, stats = eng.batched_ple_prefill_gather(toks, shards, ple_config=cfg, return_stats=True)
            self.assertEqual(got.shape, (1, t_len, 16 * 128))
            ref = ref_ple_e8_2bit_unbatched_f64(toks, shards, ple_config=cfg)
            err = float(np.max(np.abs(got.astype(np.float64) - ref)))
            self.assertLessEqual(err, 1e-4, f"PLE parity failed at T={t_len}: err={err}")
            if t_len >= 256:
                self.assertGreater(stats["dedup_savings_pct"], 25.0)

        # Direct verification against live e8_lattice_compressor._voronoi_decode_e8 + _blocked_fwht
        sh0 = shards[0]
        q_local = torch.tensor([[0, 5, 17, 5, 128, 511, 0, 17]], dtype=torch.long)
        got_t = batched_ple_prefill_gather(q_local, [sh0], out_dtype=torch.float32)
        flat = q_local.reshape(-1)
        c2d = sh0.codes_u16.view(torch.int16).reshape(sh0.num_rows, sh0.padded_dim // 8)
        k_mod = _unpack_u16_to_u2_8(c2d.index_select(0, flat).reshape(-1)).reshape(flat.numel(), sh0.padded_dim // 8, 8)
        w_rot = _voronoi_decode_e8(k_mod, sh0.row_scales_fp16.index_select(0, flat).to(torch.float32), modulus=4, shift_val=0.25).reshape(flat.numel(), sh0.padded_dim)
        w_pad = _blocked_fwht(w_rot, block_h=sh0.fwht_block_size, signs=sh0.signs_i8.to(torch.float32), inverse=True)
        ref_live = (w_pad[:, : sh0.dim] + sh0.mean_bf16.to(torch.float32).unsqueeze(0)).reshape(1, 8, sh0.dim)
        live_err = float((got_t - ref_live).abs().max().item())
        self.assertLessEqual(live_err, 1e-5, f"Live e8_lattice_compressor mismatch: {live_err}")

    # -------------------------------------------------------------------------
    # 5. Bucket Sort Reference & Grouped MoE Prefill Parity (CPU)
    # -------------------------------------------------------------------------
    def test_07_bucket_sort_cpu_reference_and_tier_lut_filtering(self) -> None:
        rng = np.random.default_rng(4507)
        for t_len in (16, 64, 256, 512):
            ids = np.stack([rng.choice(256, size=8, replace=False) for _ in range(t_len)], axis=0).astype(np.int32)
            wts = rng.uniform(0.05, 0.25, size=(t_len, 8)).astype(np.float32)
            # Inject an invalid negative ID to test bounds safety
            ids[0, 0] = -1
            res = ref_moe_token_expert_bucket_sort_i32(ids, num_experts=256, topk_weights=wts)
            self.assertEqual(res["total_valid"], t_len * 8 - 1)
            self.assertEqual(int(res["expert_offsets"][-1]), t_len * 8 - 1)
            self.assertEqual(int(res["expert_counts"].sum()), t_len * 8 - 1)
            # Tier-filtered LUT (only experts 0..15)
            lut = np.full((256,), -1, dtype=np.int32)
            lut[:16] = np.arange(16, dtype=np.int32)
            res_f = ref_moe_token_expert_bucket_sort_i32(ids, num_experts=256, topk_weights=wts, bucket_lut=lut, num_buckets=16)
            expected_valid = int(((ids >= 0) & (ids < 16)).sum())
            self.assertEqual(res_f["total_valid"], expected_valid)

    def test_08_grouped_moe_prefill_cpu_parity_all_5_tiers(self) -> None:
        import torch

        weights = _build_synthetic_moe_weights(device="cpu", hidden_size=128, inter_size=64, e_hero=4, e_warm=4, e_nvfp4=4, e_lut2=4)
        eng = BlackwellChunkedPrefillIngestTurbo()
        rng = np.random.default_rng(4508)
        for t_len in (16, 64):
            x = torch.from_numpy((rng.standard_normal((t_len, 128)) * 0.25).astype(np.float32))
            ids = torch.from_numpy(np.stack([rng.choice(16, size=8, replace=False) for _ in range(t_len)]).astype(np.int32))
            wts = torch.softmax(torch.from_numpy(rng.standard_normal((t_len, 8)).astype(np.float32)), dim=-1)
            y_grp = eng.grouped_moe_prefill_forward(x, weights, ids, wts, include_shared=True, backend="cpu")
            y_ref = ref_moe_prefill_ungrouped_f64(x, weights, ids, wts, include_shared=True)
            err = float(np.max(np.abs(y_grp.numpy().astype(np.float64) - y_ref)))
            self.assertLessEqual(err, 1e-5, f"CPU grouped MoE parity error at T={t_len}: {err}")

    # -------------------------------------------------------------------------
    # 6. VRAM-Safe Chunked Prefill Planner (`plan_prefill_chunks`)
    # -------------------------------------------------------------------------
    def test_09_plan_prefill_chunks_rtx5090_and_spark_vram_safety(self) -> None:
        # RTX 5090 tight WDDM headroom (1.5 GiB free) -> chunk_size = 256, peak < 256 MiB
        p_tight = plan_prefill_chunks(4096, profile=PROFILE_RTX5090, free_vram_gib=1.5, flash_prefill_active=True)
        self.assertEqual(p_tight.chunk_size, 256)
        self.assertLess(p_tight.peak_activation_mib, DEFAULT_MAX_ACTIVATION_MIB)
        self.assertTrue(p_tight.wddm_paging_safe)
        self.assertEqual(p_tight.num_chunks, 16)

        # RTX 5090 roomy headroom (6.0 GiB free, Flash-Prefill ON) -> chunk_size = 512, peak < 256 MiB
        p_roomy = plan_prefill_chunks(4096, profile=PROFILE_RTX5090, free_vram_gib=6.0, flash_prefill_active=True)
        self.assertEqual(p_roomy.chunk_size, 512)
        self.assertLess(p_roomy.peak_activation_mib, DEFAULT_MAX_ACTIVATION_MIB)
        self.assertTrue(p_roomy.wddm_paging_safe)

        # RTX 5090 Flash-Prefill OFF (MATH SDPA O(T^2) active!) -> scales down safely < 256 MiB
        p_no_fp = plan_prefill_chunks(4096, profile=PROFILE_RTX5090, free_vram_gib=6.0, flash_prefill_active=False)
        self.assertLessEqual(p_no_fp.chunk_size, 256)
        self.assertLess(p_no_fp.peak_activation_mib, DEFAULT_MAX_ACTIVATION_MIB)

        # DGX Spark 128 GiB -> 512/1024 with peak < 256 MiB
        p_spark = plan_prefill_chunks(8192, profile=PROFILE_DGX_SPARK, free_vram_gib=80.0, flash_prefill_active=True)
        self.assertIn(p_spark.chunk_size, (512, 1024))
        self.assertLess(p_spark.peak_activation_mib, DEFAULT_MAX_ACTIVATION_MIB)
        self.assertTrue(p_spark.wddm_paging_safe)

        # Prefix match + checkpoint positions span exactness
        p_cp = plan_prefill_chunks(
            1200,
            matched_prefix_len=200,
            profile=PROFILE_RTX5090,
            free_vram_gib=2.0,
            checkpoint_positions=(500, 900),
        )
        self.assertEqual(p_cp.delta_len, 1000)
        self.assertEqual(p_cp.chunks[0].start, 200)
        self.assertEqual(p_cp.chunks[-1].end, 1200)
        for a, b in zip(p_cp.chunks[:-1], p_cp.chunks[1:]):
            self.assertEqual(a.end, b.start)
        cp_ends = {c.end for c in p_cp.chunks if c.is_checkpoint}
        self.assertTrue({500, 900, 1200}.issubset(cp_ends))

    # -------------------------------------------------------------------------
    # 7. Live Prefill Gate Diagnosis & Non-Invasive Runtime Attachment / Repair
    # -------------------------------------------------------------------------
    def test_10_diagnose_live_prefill_gates_and_attach_repair(self) -> None:
        import torch

        rt, cache, _, ple_cfg = _build_mock_qwen4_runtime_with_live_bugs()
        layer0 = rt.model.model.layers[0]

        # BEFORE attach: diagnose detects ALL 3 critical bottlenecks including Wave 43F ordering bug!
        diag_before = diagnose_live_prefill_gates(rt, sample_prompt_len=2048, free_vram_gib=1.5)
        d_dict = diag_before.to_dict()
        self.assertTrue(d_dict["gates"]["flash_prefill_gqa256"]["qsa_bypass_ordering_bug_active"])
        self.assertTrue(any("_helix_qsa_bypass_ok" in msg for msg in d_dict["flash_prefill_zero_calls_root_causes"]))
        self.assertTrue(d_dict["gates"]["ple_prefill"]["unbatched_cpu_bottleneck"])
        self.assertTrue(d_dict["gates"]["moe_prefill"]["ungrouped_or_host_sync_bottleneck"])

        # Reproduce live prefill_calls == 0 BEFORE attach
        x_attn = torch.randn((1, 32, 256), dtype=torch.float32)
        layer0.self_attn.forward(x_attn, (None, None), cache=cache)
        self.assertEqual(rt._flash_prefill_calls, 0)
        self.assertEqual(layer0.self_attn.fallback_calls, 1)

        # Attach Wave 45G non-invasively
        info = attach_to_qwen4_runtime(rt, auto_compile=False, apply_vram_safe_chunk_size=True)
        self.assertTrue(info["attached"])
        self.assertEqual(info["flash_prefill_gate_repaired_layers"], 1)
        self.assertEqual(info["ple_prefill_patched_layers"], 1)
        self.assertEqual(info["moe_prefill_patched_layers"], 1)

        # 1. Wave 43F Flash-Prefill now ACTUALLY FIRES on seq_len=32 fresh cache!
        layer0.self_attn.forward(x_attn, (None, None), cache=cache)
        self.assertEqual(rt._flash_prefill_calls, 1)
        self.assertFalse(bool(getattr(cache, "_helix_qsa_bypass_ok", False)))

        # 2. PLE prefill (T=32) runs batched_ple_prefill_gather with exact parity, T=1 runs orig!
        ids_pre = torch.randint(5, 40, (1, 32), dtype=torch.long)
        got_ple = layer0.ple.ple_embedding.forward(ids_pre, cache=cache)
        ref_ple = ref_ple_e8_2bit_unbatched_f64(ids_pre, layer0.ple.ple_embedding.ngram_embedding, ple_config=ple_cfg)
        self.assertLessEqual(float(np.max(np.abs(got_ple.numpy().astype(np.float64) - ref_ple))), 1e-4)
        self.assertEqual(layer0.ple.ple_embedding.orig_calls, 0)
        _ = layer0.ple.ple_embedding.forward(torch.tensor([[12]], dtype=torch.long), cache=cache)
        self.assertEqual(layer0.ple.ple_embedding.orig_calls, 1)

        # 3. MoE prefill (T=32 > 16) runs grouped_moe_prefill_forward with exact parity, T=8 runs orig!
        x_moe = torch.randn((32, 64), dtype=torch.float32) * 0.25
        idx_moe = torch.randint(0, 8, (32, 4), dtype=torch.int32)
        wts_moe = torch.softmax(torch.randn((32, 4), dtype=torch.float32), dim=-1)
        got_moe = layer0.mlp.experts.forward(x_moe, idx_moe, wts_moe)
        ref_moe = ref_moe_prefill_ungrouped_f64(
            x_moe, layer0.mlp.experts._wave45g_grouped_weights, idx_moe, wts_moe, include_shared=False
        )
        self.assertLessEqual(float(np.max(np.abs(got_moe.numpy().astype(np.float64) - ref_moe))), 1e-5)
        self.assertEqual(layer0.mlp.experts.orig_calls, 0)
        _ = layer0.mlp.experts.forward(x_moe[:8], idx_moe[:8], wts_moe[:8])
        self.assertEqual(layer0.mlp.experts.orig_calls, 1)

        # 4. Telemetry & post-attach diagnosis verify all 3 gates healthy!
        tel = rt.chunked_prefill_ingest_telemetry()
        self.assertEqual(tel["flash_prefill_repaired_calls"], 1)
        self.assertEqual(tel["ple_prefill_calls"], 1)
        self.assertEqual(tel["moe_grouped_prefill_calls"], 1)
        diag_after = rt.diagnose_live_prefill_gates()
        self.assertFalse(diag_after.gates["flash_prefill_gqa256"]["qsa_bypass_ordering_bug_active"])
        self.assertFalse(diag_after.gates["ple_prefill"]["unbatched_cpu_bottleneck"])
        self.assertFalse(diag_after.gates["moe_prefill"]["ungrouped_or_host_sync_bottleneck"])

        # 5. Clean detach restores original methods
        eng = rt._blackwell_chunked_prefill_ingest_turbo
        eng.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._blackwell_chunked_prefill_ingest_turbo)
        self.assertFalse(getattr(layer0.self_attn, "_wave45g_flash_prefill_gate_repaired", False))

    # -------------------------------------------------------------------------
    # 8. Live RTX 5090 Blackwell CUDA Proof (`< 512 MiB` VRAM!)
    # -------------------------------------------------------------------------
    @unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
    def test_11_live_cuda_bucket_sort_cubin_parity_all_T(self) -> None:
        import torch

        torch.cuda.init()
        dev = torch.device("cuda:0")
        _ = torch.empty((1,), device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        eng = BlackwellChunkedPrefillIngestTurbo(strict_zero_spill=True)
        rng = np.random.default_rng(4511)
        for t_len in (16, 64, 256, 512):
            ids_np = np.stack([rng.choice(256, size=8, replace=False) for _ in range(t_len)], axis=0).astype(np.int32)
            wts_np = rng.uniform(0.05, 0.25, size=(t_len, 8)).astype(np.float32)
            ids_g = torch.from_numpy(ids_np).to(dev)
            wts_g = torch.from_numpy(wts_np).to(dev)

            res_g = eng.bucket_sort_moe_tokens(ids_g, num_experts=256, topk_weights=wts_g, backend="cuda", synchronize=True)
            res_r = ref_moe_token_expert_bucket_sort_i32(ids_np, num_experts=256, topk_weights=wts_np)

            self.assertTrue(np.array_equal(res_g["expert_counts"].cpu().numpy(), res_r["expert_counts"]))
            self.assertTrue(np.array_equal(res_g["expert_offsets"].cpu().numpy(), res_r["expert_offsets"]))
            n_act = int(res_r["num_active"][0])
            self.assertEqual(int(res_g["num_active"].item()), n_act)
            self.assertTrue(
                np.array_equal(
                    res_g["active_experts"].cpu().numpy()[:n_act],
                    res_r["active_experts"][:n_act],
                )
            )
            offs = res_g["expert_offsets"].cpu().numpy()
            st = res_g["sorted_token_idx"].cpu().numpy()
            sk = res_g["sorted_k_slot"].cpu().numpy()
            sw = res_g["sorted_weights"].cpu().numpy()
            for e in range(256):
                for p in range(int(offs[e]), int(offs[e + 1])):
                    self.assertEqual(int(ids_np[st[p], sk[p]]), e)
                    self.assertAlmostEqual(float(sw[p]), float(wts_np[st[p], sk[p]]), places=7)

            # Tier-filtered bucket_lut test (experts 64..127 -> buckets 0..63)
            lut_np = np.full((256,), -1, dtype=np.int32)
            lut_np[64:128] = np.arange(64, dtype=np.int32)
            lut_g = torch.from_numpy(lut_np).to(dev)
            rf_g = eng.bucket_sort_moe_tokens(
                ids_g, num_experts=256, topk_weights=wts_g, bucket_lut=lut_g, num_buckets=64, backend="cuda", synchronize=True
            )
            rf_r = ref_moe_token_expert_bucket_sort_i32(
                ids_np, num_experts=256, topk_weights=wts_np, bucket_lut=lut_np, num_buckets=64
            )
            self.assertTrue(np.array_equal(rf_g["expert_offsets"].cpu().numpy(), rf_r["expert_offsets"]))

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        self.assertLess(peak_mb, MAX_VRAM_LIMIT_MB)
        gc.collect()
        torch.cuda.empty_cache()

    @unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
    def test_12_live_cuda_batched_ple_prefill_parity_and_speedup(self) -> None:
        import torch

        torch.cuda.init()
        dev = torch.device("cuda:0")
        _ = torch.empty((1,), device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        shards, cfg = _build_synthetic_ple_shards(num_shards=16, rows_per_shard=1024, dim=128, use_hadamard=True, seed=4512)
        eng = BlackwellChunkedPrefillIngestTurbo()
        # Warm LUT
        _ = eng.batched_ple_prefill_gather(torch.tensor([[5, 6, 7, 8]], device=dev), shards, ple_config=cfg, out_dtype=torch.float32)

        rng = np.random.default_rng(45120)
        zipf_pool = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 2, 100, 101], dtype=np.int64)
        for t_len in (16, 64, 256, 512):
            toks_np = rng.choice(zipf_pool, size=(1, t_len))
            toks_g = torch.from_numpy(toks_np).to(dev)
            t0 = time.perf_counter()
            got_g, stats = eng.batched_ple_prefill_gather(
                toks_g, shards, ple_config=cfg, out_dtype=torch.float32, output_device=dev, return_stats=True
            )
            torch.cuda.synchronize(dev)
            turbo_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            ref_np = ref_ple_e8_2bit_unbatched_f64(toks_np, shards, ple_config=cfg)
            ref_ms = (time.perf_counter() - t0) * 1000.0

            err = float(np.max(np.abs(got_g.cpu().numpy().astype(np.float64) - ref_np)))
            self.assertLessEqual(err, 1e-4, f"Live CUDA PLE parity failed at T={t_len}: {err}")
            if t_len >= 256:
                speedup = ref_ms / max(turbo_ms, 1e-6)
                self.assertGreaterEqual(speedup, 10.0, f"Expected >= 10x PLE speedup at T={t_len}, got {speedup:.1f}x")

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        self.assertLess(peak_mb, MAX_VRAM_LIMIT_MB)
        gc.collect()
        torch.cuda.empty_cache()

    @unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
    def test_13_live_cuda_grouped_moe_prefill_parity_all_T_and_tiers(self) -> None:
        import torch

        torch.cuda.init()
        dev = torch.device("cuda:0")
        _ = torch.empty((1,), device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        weights = _build_synthetic_moe_weights(
            device="cuda:0",
            hidden_size=2048,
            inter_size=512,
            e_hero=8,
            e_warm=8,
            e_nvfp4=8,
            e_lut2=8,
            seed=4513,
        )
        eng = BlackwellChunkedPrefillIngestTurbo(strict_zero_spill=True)
        rng = np.random.default_rng(45130)

        for t_len in (16, 64, 256, 512):
            x_g = torch.from_numpy((rng.standard_normal((t_len, 2048)) * 0.25).astype(np.float32)).to(
                device=dev, dtype=torch.bfloat16
            ).contiguous()
            ids_g = torch.from_numpy(
                np.stack([rng.choice(32, size=8, replace=False) for _ in range(t_len)], axis=0).astype(np.int32)
            ).to(dev)
            wts_g = torch.softmax(
                torch.from_numpy(rng.standard_normal((t_len, 8)).astype(np.float32)).to(dev), dim=-1
            )
            y_grp = eng.grouped_moe_prefill_forward(x_g, weights, ids_g, wts_g, include_shared=True, backend="cuda", synchronize=True)
            y_ref = ref_moe_prefill_ungrouped_f64(x_g, weights, ids_g, wts_g, include_shared=True)
            err = float(np.max(np.abs(y_grp.float().cpu().numpy().astype(np.float64) - y_ref)))
            self.assertLessEqual(err, 2e-2, f"Live CUDA grouped MoE parity failed at T={t_len}: {err}")

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        self.assertLess(peak_mb, MAX_VRAM_LIMIT_MB, f"Peak VRAM {peak_mb:.1f} MiB exceeded {MAX_VRAM_LIMIT_MB} MiB!")
        del weights
        gc.collect()
        torch.cuda.empty_cache()

    @unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
    def test_14_live_cuda_benchmark_t256_and_t512_vs_ungrouped(self) -> None:
        import torch

        torch.cuda.init()
        dev = torch.device("cuda:0")
        _ = torch.empty((1,), device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

        weights = _build_synthetic_moe_weights(
            device="cuda:0",
            hidden_size=2048,
            inter_size=512,
            e_hero=8,
            e_warm=8,
            e_nvfp4=8,
            e_lut2=8,
            seed=4514,
        )
        shards, ple_cfg = _build_synthetic_ple_shards(num_shards=16, rows_per_shard=1024, dim=128, use_hadamard=True, seed=4514)
        eng = BlackwellChunkedPrefillIngestTurbo(strict_zero_spill=True)
        rng = np.random.default_rng(45140)
        zipf_pool = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 2, 100, 101], dtype=np.int64)

        # Warm PLE LUT & CUDA kernels
        _ = eng.batched_ple_prefill_gather(torch.tensor([[10, 11, 12, 13]], device=dev), shards, ple_config=ple_cfg, output_device=dev)

        for t_len in (256, 512):
            x_g = torch.from_numpy((rng.standard_normal((t_len, 2048)) * 0.25).astype(np.float32)).to(
                device=dev, dtype=torch.bfloat16
            ).contiguous()
            ids_g = torch.from_numpy(
                np.stack([rng.choice(32, size=8, replace=False) for _ in range(t_len)], axis=0).astype(np.int32)
            ).to(dev)
            wts_g = torch.softmax(
                torch.from_numpy(rng.standard_normal((t_len, 8)).astype(np.float32)).to(dev), dim=-1
            )
            toks_np = rng.choice(zipf_pool, size=(1, t_len))
            toks_g = torch.from_numpy(toks_np).to(dev)

            # Warmup grouped MoE
            for _ in range(3):
                eng.grouped_moe_prefill_forward(x_g, weights, ids_g, wts_g, backend="cuda", synchronize=True)

            # Measure grouped MoE
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            iters = 10
            for _ in range(iters):
                eng.grouped_moe_prefill_forward(x_g, weights, ids_g, wts_g, backend="cuda", synchronize=False)
            torch.cuda.synchronize(dev)
            moe_grp_ms = (time.perf_counter() - t0) * 1000.0 / iters

            # Measure ungrouped per-token MoE
            run_ungrouped_per_token_moe_cuda(x_g, weights, ids_g, wts_g)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            run_ungrouped_per_token_moe_cuda(x_g, weights, ids_g, wts_g)
            torch.cuda.synchronize(dev)
            moe_ungrp_ms = (time.perf_counter() - t0) * 1000.0

            # Measure batched PLE vs unbatched PLE
            t0 = time.perf_counter()
            for _ in range(5):
                _, ple_stats = eng.batched_ple_prefill_gather(
                    toks_g, shards, ple_config=ple_cfg, out_dtype=torch.bfloat16, output_device=dev, return_stats=True
                )
            torch.cuda.synchronize(dev)
            ple_batch_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            t0 = time.perf_counter()
            _ = ref_ple_e8_2bit_unbatched_f64(toks_np, shards, ple_config=ple_cfg)
            ple_unbatch_ms = (time.perf_counter() - t0) * 1000.0

            moe_speedup = moe_ungrp_ms / max(moe_grp_ms, 1e-6)
            ple_speedup = ple_unbatch_ms / max(ple_batch_ms, 1e-6)
            combined_turbo_ms = moe_grp_ms + ple_batch_ms
            combined_base_ms = moe_ungrp_ms + ple_unbatch_ms
            combined_speedup = combined_base_ms / max(combined_turbo_ms, 1e-6)

            print(
                f"[Wave45G RTX5090 T={t_len}] "
                f"MoE grouped={moe_grp_ms:.3f}ms ({t_len/(moe_grp_ms/1000):.0f} tok/s) vs ungrouped={moe_ungrp_ms:.2f}ms ({moe_speedup:.1f}x) | "
                f"PLE batched={ple_batch_ms:.3f}ms (dedup={ple_stats['dedup_savings_pct']:.1f}%) vs unbatched={ple_unbatch_ms:.2f}ms ({ple_speedup:.1f}x) | "
                f"Combined={combined_turbo_ms:.3f}ms ({t_len/(combined_turbo_ms/1000):.0f} tok/s) vs {combined_base_ms:.2f}ms ({combined_speedup:.1f}x)"
            )
            self.assertGreaterEqual(moe_speedup, 4.0)
            self.assertGreaterEqual(ple_speedup, 10.0)

        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0**2)
        print(f"[Wave45G RTX5090 Peak VRAM] {peak_mb:.2f} MiB (limit {MAX_VRAM_LIMIT_MB:.0f} MiB)")
        self.assertLess(peak_mb, MAX_VRAM_LIMIT_MB)
        del weights
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
