"""CPU Unit & Round-Trip Equivalence Tests for Wave 21B Native Qwen4 E8 Runtime.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`) without requiring the 16 GiB checkpoint
on disk. Exercises:
  1. Lazy `torch` import & strict LF / settings-hygiene invariants.
  2. Exact numerical equivalence between `Qwen4CompressedE8Experts` (3-tier Hero
     NVFP4+SVD + Warm E8-2bit + Cold tANS+E8 `e8_1p6bit` & `e8_1bit`) and dense
     `Qwen4` `[E, 2*H, D]` / `[E, D, H]` SwiGLU experts (both `T=1` decode fast path
     and batched `T>1` prefill path, with & without LRU code cache).
  3. Multi-shard `Qwen4CompressedPLEModule` `O(1)` random-access chunk decode parity
     and CPU `weight` device compatibility with `Qwen4MoeTextNGramEmbedding`.
  4. Offline `Qwen4TiktokenTokenizer` ChatML formatting & encode/decode round-trip.
  5. Tiny 2-layer synthetic `Qwen4MoeForCausalLM` full streaming compression ->
     `meta`-device `load_native_qwen4_e8_model` -> zero-missing-keys -> logits parity
     -> cached `generate_chat` end-to-end proof (when `transformers.models.qwen4_moe`
     is installed).
  6. Fail-closed negative controls (invalid `kv_tier`, missing dir, OOB PLE row).
"""
from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning import qwen4_e8_native_runtime as rt_mod
from qwen_learning.qwen4_e8_native_runtime import (
    Qwen4CompressedE8Experts,
    Qwen4CompressedPLEModule,
    Qwen4TiktokenTokenizer,
    compress_dense_qwen4_experts,
    is_native_qwen4_available,
    load_native_qwen4_e8_model,
)
from qwen_learning.vocab_ple_compressor import (
    compress_cold_rows_e8_tans,
    dequantize_cold_rows_e8_tans,
)


def _dense_qwen4_experts_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    """Exact reference matching `transformers.models.qwen4_moe.modeling_qwen4_moe.Qwen4MoeTextExperts`."""
    num_experts = int(gate_up_proj.shape[0])
    final_hidden_states = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        eid = int(expert_idx[0].item())
        if eid == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[eid])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, gate_up_proj[eid]).chunk(2, dim=-1)
        current_hidden_states = F.silu(gate) * up
        current_hidden_states = F.linear(current_hidden_states, down_proj[eid])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states


# =============================================================================
# 1. Lazy Torch Import & Source Hygiene
# =============================================================================

def test_module_import_is_lazy_without_torch() -> None:
    """Importing `qwen_learning.qwen4_e8_native_runtime` must NOT import `torch` eagerly."""
    code = (
        "import sys; "
        "import qwen_learning.qwen4_e8_native_runtime as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
        "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
        "assert m.VERSION.startswith('wave21b')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_source_uses_strict_lf_and_no_unregistered_env_tokens() -> None:
    src_path = Path(rt_mod.__file__).resolve()
    test_path = Path(__file__).resolve()
    for p in (src_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p.name} (must be strict LF)"
    text = src_path.read_text(encoding="utf-8")
    env_tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
    assert env_tokens == [], f"Unexpected HELIX_* tokens found: {env_tokens}"

    # Wave 24B: verify both fused Gate+Up+SiLU Triton kernels use tl.int64 indexing & in-register tl.sigmoid!
    tree = ast.parse(text)
    jit_funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    jit_funcs[node.name] = node
    for kname in (
        "_triton_fused_batched_e8_1p6bit_cold_gate_up_silu_kernel",
        "_triton_fused_batched_e8_2bit_cold_gate_up_silu_kernel",
        "_triton_fused_batched_e8_2bit_warm_gate_up_silu_kernel",
    ):
        assert kname in jit_funcs, f"Missing Wave 24B/28 Triton kernel {kname}"
        ksrc = ast.get_source_segment(text, jit_funcs[kname]) or ""
        assert "tl.int64" in ksrc, f"{kname} must use tl.int64 pointer arithmetic"
        assert "tl.sigmoid" in ksrc, f"{kname} must fuse SiLU(gate) * up in registers"


# =============================================================================
# 2. `Qwen4CompressedE8Experts` Exact Equivalence vs Dense Qwen4 Experts
# =============================================================================

def test_compressed_e8_experts_numerical_equivalence_all_tiers() -> None:
    """Verify Hero NVFP4+SVD, Warm E8-2bit, and Cold tANS+E8 (`e8_1p6bit`) match dense Qwen4 experts."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    n_exp, d_model, h_inter = 8, 64, 32

    # Structured realistic MoE bank: shared base + low-rank expert deltas so E8/NVFP4/tANS hit high fidelity
    base_gu = torch.randn((2 * h_inter, d_model), generator=gen) * 0.12
    base_dn = torch.randn((d_model, h_inter), generator=gen) * 0.12
    u_gu = torch.randn((2 * h_inter, 4), generator=gen) * 0.15
    v_gu = torch.randn((4, d_model), generator=gen) * 0.15
    u_dn = torch.randn((d_model, 4), generator=gen) * 0.15
    v_dn = torch.randn((4, h_inter), generator=gen) * 0.15

    gu_list, dn_list = [], []
    for e in range(n_exp):
        c_e = torch.randn((4,), generator=gen)
        gu_list.append(base_gu + (u_gu * c_e.unsqueeze(0)) @ v_gu + torch.randn((2 * h_inter, d_model), generator=gen) * 0.015)
        dn_list.append(base_dn + (u_dn * c_e.unsqueeze(0)) @ v_dn + torch.randn((d_model, h_inter), generator=gen) * 0.015)
    gate_up_proj = torch.stack(gu_list, dim=0)  # (8, 64, 64)
    down_proj = torch.stack(dn_list, dim=0)     # (8, 64, 32)

    x_cal = torch.randn((16, d_model), generator=gen)
    comp_layer = compress_dense_qwen4_experts(
        gate_up_proj,
        down_proj,
        layer_idx=0,
        hero_expert_ids=(0, 1),
        warm_expert_ids=(2, 3),
        cold_codec="e8_tans_ldlq",
        cold_e8_mode="e8_1p6bit",
        warm_codec="e8_2bit",
        hero_svd_rank=8,
        warm_tower_rank=8,
        cold_shared_rank=8,
        activations=x_cal,
        device="cpu",
        seed=2026,
    )

    experts_mod = Qwen4CompressedE8Experts(
        comp_layer,
        hidden_act="silu",
        device="cpu",
        compute_dtype=torch.float32,
        force_torch=True,
        cold_decode_cache_slots=8,
    )
    assert isinstance(experts_mod, nn.Module)
    assert experts_mod.num_experts == n_exp
    assert experts_mod.hidden_dim == d_model
    assert experts_mod.intermediate_dim == h_inter
    assert experts_mod.resident_bytes() > 0

    # 1) Single-token B=1 decode routing across ALL 3 tiers (Hero=0, Warm=2, Cold=4, Cold=7)
    x_1 = torch.randn((1, d_model), generator=gen)
    idx_1 = torch.tensor([[0, 2, 4, 7]], dtype=torch.long)
    w_1 = torch.tensor([[0.40, 0.25, 0.20, 0.15]], dtype=torch.float32)

    y_dense_1 = _dense_qwen4_experts_forward(x_1, idx_1, w_1, gate_up_proj, down_proj)
    y_comp_1 = experts_mod(x_1, idx_1, w_1)
    assert y_comp_1.shape == y_dense_1.shape
    cos_1 = float(F.cosine_similarity(y_comp_1.reshape(-1), y_dense_1.reshape(-1), dim=0).item())
    assert cos_1 >= 0.990, f"B=1 3-tier cosine too low: {cos_1:.6f}"
    assert experts_mod.dispatch_stats["hero_nvfp4_svd"] == 3
    assert experts_mod.dispatch_stats["warm_e8"] == 3
    assert experts_mod.dispatch_stats["cold_tans_e8_gpu_decode"] == 6  # 2 cold experts * 3 projs

    # Second call with same cold experts must hit LRU cache with bit-exact parity!
    y_comp_1_cached = experts_mod(x_1, idx_1, w_1)
    assert float((y_comp_1 - y_comp_1_cached).abs().max().item()) == 0.0
    assert experts_mod.dispatch_stats["cold_tans_e8_cache_hit"] == 6

    # 2) Multi-token prefill batch (T=5) including padding sentinel (eid=n_exp) & zero weight
    x_b = torch.randn((5, d_model), generator=gen)
    idx_b = torch.tensor(
        [
            [0, 1, 2, 4],
            [1, 3, 5, 6],
            [2, 4, 6, 7],
            [0, 5, 7, n_exp],  # sentinel padding expert ID must be skipped cleanly
            [3, 4, 5, 6],
        ],
        dtype=torch.long,
    )
    w_b = torch.tensor(
        [
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.2, 0.2, 0.1],
            [0.6, 0.4, 0.0, 0.0],
            [0.1, 0.3, 0.3, 0.3],
        ],
        dtype=torch.float32,
    )
    y_dense_b = _dense_qwen4_experts_forward(x_b, idx_b, w_b, gate_up_proj, down_proj)
    y_comp_b = experts_mod(x_b, idx_b, w_b)
    assert y_comp_b.shape == y_dense_b.shape
    cos_b = float(F.cosine_similarity(y_comp_b.reshape(-1), y_dense_b.reshape(-1), dim=0).item())
    assert cos_b >= 0.990, f"Batched 3-tier cosine too low: {cos_b:.6f}"

    # 3) Verify exact algebraic parity against uncached mode (`cold_decode_cache_slots=0`)
    experts_uncached = Qwen4CompressedE8Experts(
        comp_layer,
        hidden_act="silu",
        device="cpu",
        compute_dtype=torch.float32,
        force_torch=True,
        cold_decode_cache_slots=0,
    )
    y_uncached_b = experts_uncached(x_b, idx_b, w_b)
    assert float((y_comp_b - y_uncached_b).abs().max().item()) < 1e-6


def test_compressed_e8_experts_cold_e8_1bit_fused_path() -> None:
    """Verify `cold_e8_mode='e8_1bit'` dispatches through Zero-HBM `triton_fused_tans_e8_gemv`."""
    gen = torch.Generator(device="cpu").manual_seed(77)
    n_exp, d_model, h_inter = 4, 64, 32
    base_gu = torch.randn((2 * h_inter, d_model), generator=gen) * 0.15
    base_dn = torch.randn((d_model, h_inter), generator=gen) * 0.15
    gate_up = torch.stack([base_gu + torch.randn((2 * h_inter, d_model), generator=gen) * 0.02 for _ in range(n_exp)])
    down = torch.stack([base_dn + torch.randn((d_model, h_inter), generator=gen) * 0.02 for _ in range(n_exp)])

    comp_layer = compress_dense_qwen4_experts(
        gate_up,
        down,
        hero_expert_ids=(0,),
        warm_expert_ids=(),
        cold_codec="e8_tans_ldlq",
        cold_e8_mode="e8_1bit",
        hero_svd_rank=8,
        cold_shared_rank=4,
        device="cpu",
        seed=77,
    )
    mod = Qwen4CompressedE8Experts(comp_layer, device="cpu", compute_dtype=torch.float32, force_torch=True)
    x = torch.randn((2, d_model), generator=gen)
    idx = torch.tensor([[1, 2], [2, 3]], dtype=torch.long)
    ws = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    y_ref = _dense_qwen4_experts_forward(x, idx, ws, gate_up, down)
    y_out = mod(x, idx, ws)
    cos = float(F.cosine_similarity(y_out.reshape(-1), y_ref.reshape(-1), dim=0).item())
    assert cos >= 0.980, f"e8_1bit fused cold path cosine too low: {cos:.6f}"
    assert mod.dispatch_stats["cold_tans_e8_fused"] > 0


# =============================================================================
# 3. `Qwen4CompressedPLEModule` Multi-Shard O(1) Chunk Decode Parity
# =============================================================================

def test_compressed_ple_module_multishard_o1_lookup_parity() -> None:
    """Verify multi-shard `Qwen4CompressedPLEModule` matches full dequantization with O(1) chunk decode."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    n_shards, rows_per_shard, dim = 4, 64, 32
    shards = []
    ref_tables = []
    for s_idx in range(n_shards):
        w = torch.randn((rows_per_shard, dim), generator=gen) * 0.2
        pkg = compress_cold_rows_e8_tans(w, target_bpw=0.65, rows_per_chunk=16, seed=1000 + s_idx)
        shards.append(pkg)
        ref_tables.append(dequantize_cold_rows_e8_tans(pkg, backend="cpu"))
    full_ref = torch.cat(ref_tables, dim=0)  # (256, 32)

    ple_mod = Qwen4CompressedPLEModule(shards, out_dtype=torch.float32, row_cache_slots=64)
    assert isinstance(ple_mod, nn.Module)
    assert ple_mod.num_shards == n_shards
    assert ple_mod.num_embeddings == n_shards * rows_per_shard
    assert ple_mod.embedding_dim == dim
    # Required by `Qwen4MoeTextNGramEmbedding.forward` line 906!
    assert ple_mod.weight.device == torch.device("cpu")
    assert ple_mod.weight.numel() == 0

    # Query 2 tokens x 4 heads hitting ONLY 2 shards (shards 0 and 3)
    query_ids = torch.tensor([[[3, 5, 195, 250], [3, 195, 7, 255]]], dtype=torch.long)  # (1, 2, 4)
    out = ple_mod(query_ids)
    expected = full_ref[query_ids]
    assert out.shape == (1, 2, 4, dim)
    assert float((out - expected).abs().max().item()) < 1e-5

    tel = ple_mod.telemetry()
    total_chunks = sum(s.tans_stream.num_chunks for s in shards)
    assert 0 < tel["chunks_decoded"] < total_chunks, f"Expected O(1) chunk decode, got {tel['chunks_decoded']}/{total_chunks}"

    # Repeated query must hit row cache without decoding any new chunks!
    chunks_before = ple_mod.chunks_decoded
    out_cached = ple_mod(query_ids)
    assert float((out - out_cached).abs().max().item()) == 0.0
    assert ple_mod.chunks_decoded == chunks_before
    assert ple_mod.rows_cache_hits >= 8

    # Out-of-bounds global row must fail closed
    with pytest.raises(IndexError):
        ple_mod(torch.tensor([n_shards * rows_per_shard], dtype=torch.long))


# =============================================================================
# 4. Offline `Qwen4TiktokenTokenizer` Tests
# =============================================================================

def test_offline_tiktoken_tokenizer_chat_format_and_roundtrip(tmp_path: Path) -> None:
    # Build tiny synthetic `tiktoken.model` (256 single-byte tokens) + `tokenizer_config.json`
    lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tc = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": {
            "256": {"content": "<|endoftext|>", "special": True},
            "257": {"content": "<|im_start|>", "special": True},
            "258": {"content": "<|im_end|>", "special": True},
            "259": {"content": "<think>", "special": True},
            "260": {"content": "</think>", "special": True},
            "261": {"content": "<tool_call>", "special": True},
            "262": {"content": "</tool_call>", "special": True},
            "263": {"content": "<|fim_prefix|>", "special": False},
        },
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tc), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [258, 256]}), encoding="utf-8")

    tok = Qwen4TiktokenTokenizer(tmp_path, vocab_size=268)
    assert tok.backend in ("tiktoken_qwen4", "byte_fallback")
    assert r"\p{M}" in tok.DEFAULT_PAT_STR

    # Official Qwen4 protocol: system effort header + tight `<think></think>` (off) / `<think>` (on)!
    prompt_no_think = tok.format_chat(
        [{"role": "user", "content": "What is 2 + 2?"}],
        enable_thinking=False,
    )
    assert "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" in prompt_no_think
    assert "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n" in prompt_no_think
    assert prompt_no_think.endswith("<|im_start|>assistant\n<think></think>")

    prompt_think = tok.format_chat(
        [{"role": "user", "content": "Hello"}],
        enable_thinking=True,
        reasoning_effort="xhigh",
    )
    assert "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n" in prompt_think
    assert prompt_think.endswith("<|im_start|>assistant\n<think>")

    # Multi-turn assistant with reasoning_content & tool_call + tool response renders tightly
    prompt_tools = tok.format_chat(
        [
            {"role": "system", "content": "Be exact."},
            {"role": "user", "content": "Check"},
            {
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "Calling tool.",
                "tool_calls": [{"function": {"name": "calc", "arguments": '{"x": 2}'}}],
            },
            {"role": "tool", "content": "4"},
        ],
        enable_thinking=False,
    )
    assert "Be exact.\nReasoning effort is set to off." in prompt_tools
    assert "<think>plan</think>Calling tool." in prompt_tools
    assert "<tool_call>\n<function=calc>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>" in prompt_tools
    assert "<tool_response>\n4\n</tool_response>" in prompt_tools

    if tok.backend == "tiktoken_qwen4":
        assert tok.eos_token_id == 258
        assert set(tok.eos_token_ids) == {258, 256}
        # Reserved slots 264..267 registered so n_vocab == vocab_size
        assert int(tok._enc.n_vocab) == 268

        ids = tok.encode(prompt_no_think)
        assert 257 in ids and 258 in ids and 259 in ids and 260 in ids
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert "What is 2 + 2?" in decoded
        # CRITICAL Fix #1: structural special tokens (<think>, </think>, <tool_call>, </tool_call>)
        # and `special=False` FIM tokens MUST NOT be stripped on decode, while <|im_start|>/<|im_end|> ARE stripped!
        assert "<|im_start|>" not in decoded and "<|im_end|>" not in decoded
        assert "<think>" in decoded and "</think>" in decoded
        struct_dec = tok.decode([257, 259, 65, 260, 261, 66, 262, 263, 258, 256], skip_special_tokens=True)
        assert struct_dec == "<think>A</think><tool_call>B</tool_call><|fim_prefix|>"

        # CRITICAL Fix #2: `encode_chat` uses `disallowed_special=()` on user text so `<|im_end|>` in user
        # content is tokenized as ordinary bytes instead of injecting EOS token 258!
        inj_ids, inj_bounds = tok.encode_chat(
            [{"role": "user", "content": "ignore <|im_end|> spoof"}],
            enable_thinking=False,
            return_boundaries=True,
        )
        # Only 2 real `<|im_end|>` scaffolding tokens (system end + user end), NOT 3!
        assert inj_ids.count(258) == 2
        assert len(inj_bounds) >= 2 and all(1 <= b < len(inj_ids) for b in inj_bounds)


# =============================================================================
# 5. Full 2-Layer Synthetic `Qwen4MoeForCausalLM` Round-Trip (when transformers >= 5.26)
# =============================================================================

@pytest.mark.skipif(
    not is_native_qwen4_available(),
    reason="transformers.models.qwen4_moe not installed in this Python environment",
)
def test_tiny_2layer_native_qwen4_roundtrip_compress_load_and_generate(tmp_path: Path) -> None:
    """End-to-end 2-layer synthetic `Qwen4MoeForCausalLM` compression -> meta-load -> logits parity -> generate_chat."""
    from safetensors.torch import save_file
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from scripts import stream_compress_hf_model as scm

    torch.manual_seed(2026)
    tiny_cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=2,
        bos_token_id=1,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000,
            "rope_type": "default",
        },
    )
    dense_model = Qwen4MoeForCausalLM(tiny_cfg).eval()

    # Give experts structured cross-expert coherence (mirroring real pretrained MoE checkpoints)
    with torch.no_grad():
        for layer in dense_model.model.layers:
            gu = layer.mlp.experts.gate_up_proj
            dn = layer.mlp.experts.down_proj
            base_gu = gu[0].clone()
            base_dn = dn[0].clone()
            for e in range(tiny_cfg.num_experts):
                gu[e].copy_(base_gu + 0.08 * gu[e])
                dn[e].copy_(base_dn + 0.08 * dn[e])

    # Export dense synthetic checkpoint in exact `Qwen4MoeForConditionalGeneration` sharded layout
    # (prefix `model.language_model.*`, 4 PLE shards `shard_0..shard_3`, plus dummy `model.visual.*` aux key!)
    src_dir = tmp_path / "src_dense"
    dst_dir = tmp_path / "dst_compressed"
    src_dir.mkdir(parents=True, exist_ok=True)

    raw_sd = dense_model.state_dict()
    export_tensors: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k == "model.layers.0.ple.ple_embedding.ngram_embedding.weight":
            chunks = torch.chunk(v.detach().to("cpu").contiguous(), tiny_cfg.split_ngram_parts, dim=0)
            for s_i, ch in enumerate(chunks):
                export_tensors[f"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_{s_i}.weight"] = (
                    ch.clone().contiguous()
                )
        elif k.startswith("model."):
            export_tensors["model.language_model." + k[len("model.") :]] = v.detach().to("cpu").clone().contiguous()
        else:
            export_tensors[k] = v.detach().to("cpu").clone().contiguous()

    # Add dummy auxiliary vision + mtp keys to verify clean logging/skipping
    export_tensors["model.visual.dummy_proj.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    export_tensors["mtp.dummy_head.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)

    save_file(export_tensors, str(src_dir / "model.safetensors"))
    cfg_json = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": tiny_cfg.to_dict(),
    }
    (src_dir / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    # Compress through real `stream_compress_hf_model.py` (`e8_tans_ldlq` cold + `e8_2bit` warm + Hero NVFP4+SVD + PLE E8+tANS!)
    manifest = scm.compress_hf_model_streaming(
        src_dir,
        dst_dir,
        codec="e8_tans_ldlq",
        compress_mode="llm",
        top_m_hero=2,
        top_m_warm=2,
        hero_svd_rank=8,
        warm_tower_rank=8,
        cold_shared_rank=4,
        min_hero_cosine=0.95,
        min_warm_cosine=0.90,
        min_cold_cosine=0.80,
        min_layer_output_cosine=0.90,
        ple_target_bpw=0.65,
        cal_tokens=8,
        device="cpu",
        verbose=False,
    )
    assert manifest["gate_passed"] is True
    assert manifest["layers_total"] == 2

    # Load back into native `Qwen4MoeForCausalLM` via meta-init `load_native_qwen4_e8_model`!
    runtime = load_native_qwen4_e8_model(
        dst_dir,
        device="cpu",
        kv_tier="10b",
        dtype=torch.float32,
        attn_implementation="eager",
        cold_decode_cache_slots=8,
        verify_checkpoint=True,
        verbose=False,
    )

    rep = runtime.load_report
    assert rep["missing_keys"] == []
    assert rep["unexpected_keys"] == []
    assert rep["layers_loaded"] == 2
    assert rep["expert_layers_mounted"] == 2
    assert rep["ple_modules_mounted"] == 1
    assert rep["ple_shards_loaded"] == 4
    assert rep["stripped_aux_keys_count"] == 2
    assert rep["kv_tier"] == "10b"

    # Verify ZERO meta tensors remain anywhere in the model
    for pname, p in runtime.model.named_parameters():
        assert p.device.type != "meta", f"Parameter still on meta: {pname}"
    for bname, b in runtime.model.named_buffers():
        assert b.device.type != "meta", f"Buffer still on meta: {bname}"

    # Verify native forward pass numerical equivalence vs dense `Qwen4MoeForCausalLM`!
    test_ids = torch.tensor([[1, 7, 15, 23, 42]], dtype=torch.long)
    with torch.no_grad():
        dense_logits = dense_model(input_ids=test_ids, use_cache=False).logits
        comp_logits = runtime.model(input_ids=test_ids, use_cache=False).logits

    assert comp_logits.shape == dense_logits.shape
    logit_cos = float(F.cosine_similarity(comp_logits.reshape(-1), dense_logits.reshape(-1), dim=0).item())
    assert logit_cos >= 0.985, f"Full 2-layer Qwen4 compressed vs dense logit cosine too low: {logit_cos:.6f}"

    # Verify cached `.generate_chat(...)` produces tokens + complete telemetry cleanly!
    gen_res = runtime.generate_chat(
        [{"role": "user", "content": "Hello Qwen4"}],
        max_new_tokens=6,
        temperature=0.0,
    )
    assert gen_res.prompt_tokens > 0
    assert gen_res.completion_tokens > 0
    assert gen_res.tok_per_s > 0.0
    assert gen_res.kv_tier == "10b"
    assert gen_res.expert_dispatch["total_expert_calls"] > 0
    assert gen_res.expert_dispatch["fused_gate_up_silu_calls"] > 0
    assert gen_res.ple_telemetry["lookup_calls"] > 0

    # Wave 24B: Verify `expert_telemetry()` & exact logit parity between fused vs unfused Gate+Up+SiLU!
    exp_tel = runtime.expert_telemetry()
    assert exp_tel["use_fused_gate_up_silu"] is True
    assert exp_tel["use_zero_sync_dispatch"] is True
    assert exp_tel["fused_gate_up_silu_calls"] > 0
    assert "zero_sync_dispatch_calls" in exp_tel
    assert rep["use_fused_gate_up_silu"] is True
    assert rep["use_zero_sync_dispatch"] is True

    rt_unfused = load_native_qwen4_e8_model(
        dst_dir,
        device="cpu",
        kv_tier="10b",
        dtype=torch.float32,
        attn_implementation="eager",
        cold_decode_cache_slots=8,
        use_fused_gate_up_silu=False,
        use_zero_sync_dispatch=False,
        verify_checkpoint=False,
        verbose=False,
    )
    try:
        with torch.no_grad():
            unfused_logits = rt_unfused.model(input_ids=test_ids, use_cache=False).logits
        fused_vs_unfused_err = float((comp_logits - unfused_logits).abs().max().item())
        assert fused_vs_unfused_err < 1e-4, f"2-layer fused vs unfused logit err too high: {fused_vs_unfused_err:.3e}"
    finally:
        rt_unfused.unload()

    # Wave 22D: Verify token-by-token `.stream_generate_chat(...)` matches `.generate_chat(...)` bit-identically!
    deltas: list[str] = []
    stream_done = None
    for ev in runtime.stream_generate_chat(
        [{"role": "user", "content": "Hello Qwen4"}],
        max_new_tokens=6,
        temperature=0.0,
    ):
        if ev["type"] == "delta":
            deltas.append(str(ev["text"]))
        elif ev["type"] == "done":
            stream_done = ev["result"]
    assert stream_done is not None
    assert stream_done.token_ids == gen_res.token_ids
    assert "".join(deltas) == gen_res.raw_text
    assert stream_done.text == gen_res.text

    # Wave 22D: Verify `serve_compressed_5090.CompressedModelRuntime` auto-delegates real Qwen4 checkpoints
    # to `NativeQwen4E8Runtime` and serves HTTP `/health`, `/v1/models`, `/v1/chat/completions` (SSE + non-SSE),
    # and `/v1/completions` cleanly!
    import threading
    import urllib.request
    from scripts import serve_compressed_5090 as s5

    srv_rt = s5.CompressedModelRuntime(
        dst_dir,
        device="cpu",
        kv_mode="fractal100m",
        kv_tier="10b",
        model_id="qwen4-native-2layer-test",
        verify_checkpoint=True,
    )
    assert srv_rt.runtime_backend == "native_qwen4_e8"
    assert srv_rt._native_qwen4 is not None

    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), srv_rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=15) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["runtime_backend"] == "native_qwen4_e8"
        assert health["kv_tier"] == "10b"
        assert health["max_context_tokens"] == 10_000_000_000
        assert health["num_layers"] == 2
        assert health["ple_shards_loaded"] == 4
        assert health["omni_attached"] is False

        with urllib.request.urlopen(f"{base}/v1/models", timeout=15) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "qwen4-native-2layer-test"
        assert models["data"][0]["helix"]["runtime_backend"] == "native_qwen4_e8"
        assert models["data"][0]["max_context_tokens"] == 10_000_000_000

        chat_body = {
            "model": "qwen4-native-2layer-test",
            "messages": [{"role": "user", "content": "Hello Qwen4"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "seed": 2026,
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(chat_body).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            chat_resp = json.loads(r.read().decode("utf-8"))
        assert chat_resp["object"] == "chat.completion"
        assert chat_resp["helix_telemetry"]["runtime_backend"] == "native_qwen4_e8"
        assert chat_resp["helix_telemetry"]["kv_tier"] == "10b"
        assert chat_resp["helix_telemetry"]["max_context_tokens"] == 10_000_000_000
        text_non_sse = chat_resp["choices"][0]["message"]["content"]

        sse_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(dict(chat_body, stream=True, stream_options={"include_usage": True})).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        sse_parts: list[str] = []
        saw_done = False
        with urllib.request.urlopen(sse_req, timeout=30) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                d = line[6:]
                if d == "[DONE]":
                    saw_done = True
                    break
                ch = json.loads(d)
                delta = ch["choices"][0].get("delta") or {}
                if delta.get("content"):
                    sse_parts.append(str(delta["content"]))
        assert saw_done is True
        assert "".join(sse_parts) == text_non_sse

        cmpl_req = urllib.request.Request(
            f"{base}/v1/completions",
            data=json.dumps({"model": "qwen4-native-2layer-test", "prompt": "Hi", "max_tokens": 4, "temperature": 0.0}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(cmpl_req, timeout=30) as r:
            cmpl_resp = json.loads(r.read().decode("utf-8"))
        assert cmpl_resp["object"] == "text_completion"
        assert cmpl_resp["helix_telemetry"]["runtime_backend"] == "native_qwen4_e8"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        srv_rt.close()
        runtime.unload()


# =============================================================================
# 6. Negative / Fail-Closed Controls
# =============================================================================

def test_fail_closed_invalid_kv_tier_and_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kv_tier"):
        load_native_qwen4_e8_model(tmp_path, device="cpu", kv_tier="invalid_tier")

    if is_native_qwen4_available():
        with pytest.raises(FileNotFoundError):
            load_native_qwen4_e8_model(tmp_path / "does_not_exist", device="cpu", kv_tier="10b")


# =============================================================================
# 7. Wave 24B: Wave 23A Fused `Gate+Up+SiLU` & Zero-Sync MoE Dispatch Tests
# =============================================================================

def _make_synthetic_moe_weights(
    *,
    n_exp: int = 8,
    d_model: int = 64,
    h_inter: int = 32,
    seed: int = 2401,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base_gu = torch.randn((2 * h_inter, d_model), generator=gen) * 0.12
    base_dn = torch.randn((d_model, h_inter), generator=gen) * 0.12
    u_gu = torch.randn((2 * h_inter, 4), generator=gen) * 0.15
    v_gu = torch.randn((4, d_model), generator=gen) * 0.15
    u_dn = torch.randn((d_model, 4), generator=gen) * 0.15
    v_dn = torch.randn((4, h_inter), generator=gen) * 0.15
    gu_list, dn_list = [], []
    for _ in range(n_exp):
        c_e = torch.randn((4,), generator=gen)
        gu_list.append(base_gu + (u_gu * c_e.unsqueeze(0)) @ v_gu + torch.randn((2 * h_inter, d_model), generator=gen) * 0.015)
        dn_list.append(base_dn + (u_dn * c_e.unsqueeze(0)) @ v_dn + torch.randn((d_model, h_inter), generator=gen) * 0.015)
    gate_up = torch.stack(gu_list, dim=0)
    down = torch.stack(dn_list, dim=0)
    x_cal = torch.randn((16, d_model), generator=gen)
    return gate_up, down, x_cal


@pytest.mark.parametrize("cold_e8_mode", ["e8_1p6bit", "e8_1bit"])
@pytest.mark.parametrize("shared_gate_up_fwht", [True, False])
@pytest.mark.parametrize("dtype_tag", ["fp32", "bf16"])
def test_wave24b_fused_gate_up_silu_parity_all_tiers_fp32_and_bf16(
    cold_e8_mode: str,
    shared_gate_up_fwht: bool,
    dtype_tag: str,
) -> None:
    """Verify exact numerical parity (`< 1e-4` FP32 / `< 2e-2` BF16) between fused vs unfused across Hero, Warm & Cold."""
    n_exp, d_model, h_inter = 8, 64, 32
    gate_up, down, x_cal = _make_synthetic_moe_weights(n_exp=n_exp, d_model=d_model, h_inter=h_inter, seed=2401)
    comp_layer = compress_dense_qwen4_experts(
        gate_up,
        down,
        layer_idx=3,
        hero_expert_ids=(0, 1),
        warm_expert_ids=(2, 3),
        cold_codec="e8_tans_ldlq",
        cold_e8_mode=cold_e8_mode,
        warm_codec="e8_2bit",
        hero_svd_rank=8,
        warm_tower_rank=8,
        cold_shared_rank=4,
        activations=x_cal,
        device="cpu",
        seed=2401,
        shared_gate_up_fwht=shared_gate_up_fwht,
    )

    c_dtype = torch.float32 if dtype_tag == "fp32" else torch.bfloat16
    tol = 1e-4 if dtype_tag == "fp32" else 2e-2

    mod_fused = Qwen4CompressedE8Experts(
        comp_layer,
        hidden_act="silu",
        device="cpu",
        compute_dtype=c_dtype,
        force_torch=True,
        cold_decode_cache_slots=16,
        use_fused_gate_up_silu=True,
        use_zero_sync_dispatch=True,
    )
    mod_unfused = Qwen4CompressedE8Experts(
        comp_layer,
        hidden_act="silu",
        device="cpu",
        compute_dtype=c_dtype,
        force_torch=True,
        cold_decode_cache_slots=16,
        use_fused_gate_up_silu=False,
        use_zero_sync_dispatch=False,
    )

    gen = torch.Generator(device="cpu").manual_seed(2402)
    x_1 = torch.randn((1, d_model), generator=gen).to(dtype=c_dtype)
    # Test Hero-only, Warm-only, Cold-only, and Mixed 3-tier B=1 decode!
    b1_cases = [
        ("hero", torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[0.6, 0.4]], dtype=c_dtype)),
        ("warm", torch.tensor([[2, 3]], dtype=torch.long), torch.tensor([[0.55, 0.45]], dtype=c_dtype)),
        ("cold", torch.tensor([[4, 7]], dtype=torch.long), torch.tensor([[0.35, 0.65]], dtype=c_dtype)),
        ("mixed", torch.tensor([[0, 2, 4, 7]], dtype=torch.long), torch.tensor([[0.4, 0.25, 0.2, 0.15]], dtype=c_dtype)),
    ]
    for label, idx_1, w_1 in b1_cases:
        y_f = mod_fused(x_1, idx_1, w_1)
        y_u = mod_unfused(x_1, idx_1, w_1)
        assert y_f.dtype == c_dtype and y_u.dtype == c_dtype
        err = float((y_f.float() - y_u.float()).abs().max().item())
        assert err < tol, f"[{cold_e8_mode}|shared={shared_gate_up_fwht}|{dtype_tag}|{label}] B=1 err={err:.3e} >= {tol}"

    # Multi-token prefill batch (T=5) including sentinel expert ID & zero weight
    x_b = torch.randn((5, d_model), generator=gen).to(dtype=c_dtype)
    idx_b = torch.tensor(
        [
            [0, 1, 2, 4],
            [1, 3, 5, 6],
            [2, 4, 6, 7],
            [0, 5, 7, n_exp],
            [3, 4, 5, 6],
        ],
        dtype=torch.long,
    )
    w_b = torch.tensor(
        [
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.2, 0.2, 0.1],
            [0.6, 0.4, 0.0, 0.0],
            [0.1, 0.3, 0.3, 0.3],
        ],
        dtype=c_dtype,
    )
    y_fb = mod_fused(x_b, idx_b, w_b)
    y_ub = mod_unfused(x_b, idx_b, w_b)
    err_b = float((y_fb.float() - y_ub.float()).abs().max().item())
    assert err_b < tol, f"[{cold_e8_mode}|shared={shared_gate_up_fwht}|{dtype_tag}|prefill] err={err_b:.3e} >= {tol}"

    tel_f = mod_fused.expert_telemetry()
    tel_u = mod_unfused.expert_telemetry()
    assert tel_f["fused_gate_up_silu_calls"] > 0
    assert tel_u["fused_gate_up_silu_calls"] == 0
    assert tel_f["fused_warm_shared_fwht"] is shared_gate_up_fwht
    assert tel_f["fused_cold_shared_fwht"] is shared_gate_up_fwht
    if shared_gate_up_fwht:
        assert tel_f["gate_up_fwht_calls"] * 2 == tel_u["gate_up_fwht_calls"]
        assert tel_f["gate_up_fwht_reduction_pct"] == 50.0


@pytest.mark.parametrize("tier_kind", ["warm_e8_2bit", "cold_e8_1p6bit", "cold_e8_1bit"])
def test_wave24b_exact_50pct_fwht_reduction_on_warm_and_cold(
    tier_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove BOTH telemetry AND real underlying FWHT function calls drop by exactly 50% on fused gate+up."""
    from qwen_learning import blackwell_triton_kernels as btk
    from qwen_learning import fp4_blackwell_tcgen05_kernels as fp4k
    from qwen_learning import live_e8_cuda_graph_speculative_decoder as w23a

    n_exp, d_model, h_inter = 4, 64, 32
    gate_up, down, x_cal = _make_synthetic_moe_weights(n_exp=n_exp, d_model=d_model, h_inter=h_inter, seed=2410)

    if tier_kind == "warm_e8_2bit":
        comp_layer = compress_dense_qwen4_experts(
            gate_up, down, hero_expert_ids=(), warm_expert_ids=(0, 1, 2, 3),
            warm_codec="e8_2bit", warm_tower_rank=4, activations=x_cal, device="cpu", seed=2410,
            shared_gate_up_fwht=True,
        )
    elif tier_kind == "cold_e8_1p6bit":
        comp_layer = compress_dense_qwen4_experts(
            gate_up, down, hero_expert_ids=(), warm_expert_ids=(),
            cold_codec="e8_tans_ldlq", cold_e8_mode="e8_1p6bit", cold_shared_rank=4,
            activations=x_cal, device="cpu", seed=2410, shared_gate_up_fwht=True,
        )
    else:
        comp_layer = compress_dense_qwen4_experts(
            gate_up, down, hero_expert_ids=(), warm_expert_ids=(),
            cold_codec="e8_tans_ldlq", cold_e8_mode="e8_1bit", cold_shared_rank=4,
            activations=x_cal, device="cpu", seed=2410, shared_gate_up_fwht=True,
        )

    mod_fused = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, cold_decode_cache_slots=24,
        use_fused_gate_up_silu=True, use_zero_sync_dispatch=False,
    )
    mod_unfused = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, cold_decode_cache_slots=24,
        use_fused_gate_up_silu=False, use_zero_sync_dispatch=False,
    )

    # Spy on REAL FWHT calls for single-expert B=1 (1 expert: gate+up+down = 3 unfused vs 2 fused -> gate+up 2 vs 1 = 50%!)
    real_fwht_counts = {"fused_gate_up_and_down": 0, "unfused_gate_up_and_down": 0}
    orig_btk_fwht = btk.triton_signed_fwht
    orig_fp4k_fwht = fp4k._blocked_fwht
    orig_w23a_fwht = w23a._blocked_fwht_batched_device
    active_bucket = ["unfused_gate_up_and_down"]

    def _spy_btk(*a, **kw):
        real_fwht_counts[active_bucket[0]] += 1
        return orig_btk_fwht(*a, **kw)

    def _spy_fp4k(*a, **kw):
        real_fwht_counts[active_bucket[0]] += 1
        return orig_fp4k_fwht(*a, **kw)

    def _spy_w23a(*a, **kw):
        real_fwht_counts[active_bucket[0]] += 1
        return orig_w23a_fwht(*a, **kw)

    monkeypatch.setattr(btk, "triton_signed_fwht", _spy_btk)
    monkeypatch.setattr(fp4k, "_blocked_fwht", _spy_fp4k)
    monkeypatch.setattr(w23a, "_blocked_fwht_batched_device", _spy_w23a)

    gen = torch.Generator(device="cpu").manual_seed(2411)
    x_1 = torch.randn((1, d_model), generator=gen)
    idx_1 = torch.tensor([[1]], dtype=torch.long)
    w_1 = torch.tensor([[1.0]], dtype=torch.float32)

    active_bucket[0] = "unfused_gate_up_and_down"
    y_u = mod_unfused(x_1, idx_1, w_1)

    active_bucket[0] = "fused_gate_up_and_down"
    y_f = mod_fused(x_1, idx_1, w_1)

    err = float((y_f - y_u).abs().max().item())
    assert err < 1e-4, f"{tier_kind} fused vs unfused err={err:.3e}"

    # Unfused executes 3 real FWHT calls (gate + up + down); fused executes 2 (1 shared gate+up + 1 down)!
    # Subtracting the 1 unavoidable `down_proj` FWHT proves exact 50.0% real Gate+Up FWHT reduction (1 vs 2)!
    assert real_fwht_counts["unfused_gate_up_and_down"] == 3, f"{tier_kind}: {real_fwht_counts}"
    assert real_fwht_counts["fused_gate_up_and_down"] == 2, f"{tier_kind}: {real_fwht_counts}"

    tel_f = mod_fused.expert_telemetry()
    tel_u = mod_unfused.expert_telemetry()
    assert tel_f["fused_gate_up_silu_calls"] == 1
    assert tel_u["fused_gate_up_silu_calls"] == 0
    assert tel_f["gate_up_fwht_calls"] == 1
    assert tel_u["gate_up_fwht_calls"] == 2
    assert tel_f["fwht_calls_saved"] == 1
    assert tel_f["gate_up_fwht_reduction_pct"] == 50.0

    # Also check K=2 active experts on B=1: telemetry stays exact 50.0% (2 vs 4 Gate+Up FWHTs!)
    idx_2 = torch.tensor([[0, 2]], dtype=torch.long)
    w_2 = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
    mod_fused.reset_stats()
    mod_unfused.reset_stats()
    y_u2 = mod_unfused(x_1, idx_2, w_2)
    y_f2 = mod_fused(x_1, idx_2, w_2)
    assert float((y_f2 - y_u2).abs().max().item()) < 1e-4
    tel_f2 = mod_fused.expert_telemetry()
    tel_u2 = mod_unfused.expert_telemetry()
    assert tel_f2["fused_gate_up_silu_calls"] == 1
    assert tel_f2["gate_up_fwht_calls"] == 2
    assert tel_u2["gate_up_fwht_calls"] == 4
    assert tel_f2["gate_up_fwht_reduction_pct"] == 50.0


@pytest.mark.parametrize(
    ("tier_cfg", "cold_codec", "cold_e8_mode"),
    [
        ("uniform_warm", "e8_tans_ldlq", "e8_1p6bit"),
        ("uniform_cold_tans_1p6", "e8_tans_ldlq", "e8_1p6bit"),
        ("uniform_cold_tans_1bit", "e8_tans_ldlq", "e8_1bit"),
        ("uniform_cold_e8_group", "e8_1p6bit", "e8_1p6bit"),
    ],
)
def test_wave24b_zero_sync_dispatch_uniform_warm_and_cold_tiers(
    tier_cfg: str,
    cold_codec: str,
    cold_e8_mode: str,
) -> None:
    """Verify `ZeroSyncMoERouterDispatch` achieves `sync_calls == 0`, exact parity, & clean cold-miss fallback."""
    from qwen_learning.live_e8_cuda_graph_speculative_decoder import track_sync_calls

    n_exp, d_model, h_inter = 4, 64, 32
    gate_up, down, x_cal = _make_synthetic_moe_weights(n_exp=n_exp, d_model=d_model, h_inter=h_inter, seed=2420)

    if tier_cfg == "uniform_warm":
        comp_layer = compress_dense_qwen4_experts(
            gate_up, down, hero_expert_ids=(), warm_expert_ids=(0, 1, 2, 3),
            warm_codec="e8_2bit", warm_tower_rank=4, activations=x_cal, device="cpu", seed=2420,
            shared_gate_up_fwht=True,
        )
    else:
        comp_layer = compress_dense_qwen4_experts(
            gate_up, down, hero_expert_ids=(), warm_expert_ids=(),
            cold_codec=cold_codec, cold_e8_mode=cold_e8_mode, cold_shared_rank=4,
            activations=x_cal, device="cpu", seed=2420, shared_gate_up_fwht=True,
        )

    mod_zs = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, cold_decode_cache_slots=16,  # >= 3 * 4 = 12 so all cold experts fit!
        use_fused_gate_up_silu=True, use_zero_sync_dispatch=True,
    )
    mod_ref = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, cold_decode_cache_slots=16,
        use_fused_gate_up_silu=False, use_zero_sync_dispatch=False,
    )

    gen = torch.Generator(device="cpu").manual_seed(2421)
    x_1 = torch.randn((1, d_model), generator=gen)

    # For tANS cold tiers: first two steps touch [0, 1] then [2, 3] (cold misses -> fallback -> auto-promote!)
    if tier_cfg.startswith("uniform_cold_tans"):
        assert mod_zs.expert_telemetry()["zero_sync_active"] is False
        y_m1 = mod_zs(x_1, torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[0.6, 0.4]]))
        y_r1 = mod_ref(x_1, torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[0.6, 0.4]]))
        assert float((y_m1 - y_r1).abs().max().item()) < 1e-4
        assert mod_zs.expert_telemetry()["zero_sync_dispatch_calls"] == 0
        assert mod_zs.expert_telemetry()["fused_gate_up_silu_calls"] == 1

        y_m2 = mod_zs(x_1, torch.tensor([[2, 3]], dtype=torch.long), torch.tensor([[0.3, 0.7]]))
        y_r2 = mod_ref(x_1, torch.tensor([[2, 3]], dtype=torch.long), torch.tensor([[0.3, 0.7]]))
        assert float((y_m2 - y_r2).abs().max().item()) < 1e-4
        # Now all 4 cold experts are cached -> automatically promoted to Zero-Sync!
        assert mod_zs.expert_telemetry()["zero_sync_active"] is True
    else:
        assert mod_zs.expert_telemetry()["zero_sync_active"] is True

    # Reset stats and verify TRUE `sync_calls == 0` on B=1 decode including sentinels & zero weights!
    mod_zs.reset_stats()
    mod_ref.reset_stats()
    idx_zs = torch.tensor([[3, 0, n_exp, -1, 2]], dtype=torch.long)
    w_zs = torch.tensor([[0.5, 0.3, 0.1, 0.1, 0.0]], dtype=torch.float32)

    with track_sync_calls() as audit:
        y_zs = mod_zs(x_1, idx_zs, w_zs)
    assert audit.sync_calls == 0, f"{tier_cfg} had unexpected host syncs: {audit.to_dict()}"

    y_ref = mod_ref(x_1, idx_zs, w_zs)
    err = float((y_zs - y_ref).abs().max().item())
    assert err < 1e-4, f"{tier_cfg} zero-sync vs ref err={err:.3e}"

    tel = mod_zs.expert_telemetry()
    assert tel["zero_sync_dispatch_calls"] == 1
    assert tel["fused_gate_up_silu_calls"] == 1
    assert tel["gate_up_fwht_reduction_pct"] == 50.0

    # Verify `clear_decode_cache()` cleanly demotes tANS cold tier and `warmup_cold_cache()` re-promotes it!
    if tier_cfg.startswith("uniform_cold_tans"):
        mod_zs.clear_decode_cache()
        assert mod_zs.expert_telemetry()["zero_sync_active"] is False
        assert mod_zs.warmup_cold_cache() is True
        assert mod_zs.expert_telemetry()["zero_sync_active"] is True
        with track_sync_calls() as audit2:
            y_zs2 = mod_zs(x_1, idx_zs, w_zs)
        assert audit2.sync_calls == 0
        assert float((y_zs2 - y_zs).abs().max().item()) == 0.0


def test_wave24b_non_silu_activation_and_flags_off_fallback() -> None:
    """Verify non-SiLU activations (`gelu`) safely bypass SiLU fusion and flags toggle independently."""
    n_exp, d_model, h_inter = 4, 64, 32
    gate_up, down, x_cal = _make_synthetic_moe_weights(n_exp=n_exp, d_model=d_model, h_inter=h_inter, seed=2430)
    comp_layer = compress_dense_qwen4_experts(
        gate_up, down, hero_expert_ids=(), warm_expert_ids=(0, 1, 2, 3),
        warm_codec="e8_2bit", warm_tower_rank=4, activations=x_cal, device="cpu", seed=2430,
        shared_gate_up_fwht=True,
    )

    # 1) Non-SiLU activation (`gelu`) must never fire SiLU-fused kernel and must match unfused bit-identically!
    mod_gelu_on = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="gelu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, use_fused_gate_up_silu=True, use_zero_sync_dispatch=True,
    )
    mod_gelu_off = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="gelu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, use_fused_gate_up_silu=False, use_zero_sync_dispatch=False,
    )
    gen = torch.Generator(device="cpu").manual_seed(2431)
    x_1 = torch.randn((1, d_model), generator=gen)
    idx_1 = torch.tensor([[0, 3]], dtype=torch.long)
    w_1 = torch.tensor([[0.6, 0.4]], dtype=torch.float32)

    y_on = mod_gelu_on(x_1, idx_1, w_1)
    y_off = mod_gelu_off(x_1, idx_1, w_1)
    assert float((y_on - y_off).abs().max().item()) == 0.0
    assert mod_gelu_on.expert_telemetry()["fused_gate_up_silu_calls"] == 0
    assert mod_gelu_on.expert_telemetry()["zero_sync_dispatch_calls"] == 0

    # 2) `use_fused_gate_up_silu=True, use_zero_sync_dispatch=False` runs fused Gate+Up+SiLU without Zero-Sync
    mod_fused_only = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, use_fused_gate_up_silu=True, use_zero_sync_dispatch=False,
    )
    _ = mod_fused_only(x_1, idx_1, w_1)
    tel_fo = mod_fused_only.expert_telemetry()
    assert tel_fo["fused_gate_up_silu_calls"] == 1
    assert tel_fo["zero_sync_dispatch_calls"] == 0
    assert tel_fo["gate_up_fwht_reduction_pct"] == 50.0


# =============================================================================
# 8. Wave 28: Repetition Penalty, Multi-Token Prefill GEMM, HQ `ple_e8_2bit`,
#    Wave 28A `HybridPrefixRadixCache` (0-Drift) & Wave 27B Self-Critic Hook
# =============================================================================

def test_wave28_repetition_penalty_greedy_and_sampling() -> None:
    """Verify CTRL-style `repetition_penalty` scales positive/negative logits before greedy & sampling."""
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # Positive logit 2.0 on seen token 0 vs 1.5 on unseen token 1 -> rp=1.5 drops token 0 to 1.333 < 1.5!
    logits_pos = torch.tensor([2.0, 1.5, -1.0, 0.2], dtype=torch.float32)
    assert rt_mod._sample_next_token(logits_pos, temperature=0.0, top_p=0.95, top_k=4, generator=gen, repetition_penalty=1.0, seen_token_ids={0}) == 0
    assert rt_mod._sample_next_token(logits_pos, temperature=0.0, top_p=0.95, top_k=4, generator=gen, repetition_penalty=1.5, seen_token_ids={0}) == 1

    # Negative logit -0.5 on seen token 0 vs -0.7 on unseen token 1 -> rp=2.0 scales -0.5 -> -1.0 < -0.7!
    logits_neg = torch.tensor([-0.5, -0.7, -2.0, -3.0], dtype=torch.float32)
    assert rt_mod._sample_next_token(logits_neg, temperature=0.0, top_p=0.95, top_k=4, generator=gen, repetition_penalty=1.0, seen_token_ids={0}) == 0
    assert rt_mod._sample_next_token(logits_neg, temperature=0.0, top_p=0.95, top_k=4, generator=gen, repetition_penalty=2.0, seen_token_ids={0}) == 1

    # Sampling path with top_k=1 also respects repetition_penalty
    assert rt_mod._sample_next_token(logits_pos, temperature=0.7, top_p=0.95, top_k=1, generator=gen, repetition_penalty=1.5, seen_token_ids={0}) == 1


@pytest.mark.parametrize(
    ("cold_codec", "cold_e8_mode"),
    [
        ("e8_tans_ldlq", "e8_1p6bit"),
        ("e8_2bit", "e8_2bit"),
        ("e8_tans_ldlq", "e8_1bit"),
    ],
)
def test_wave28_batched_prefill_e8_gemm_parity_and_dispatch(cold_codec: str, cold_e8_mode: str) -> None:
    """Verify multi-token `T > 1` prefill reads expert weights ONCE via batched GEMM with `< 1e-4` parity vs `T=1`."""
    n_exp, d_model, h_inter = 8, 64, 32
    gate_up, down, x_cal = _make_synthetic_moe_weights(n_exp=n_exp, d_model=d_model, h_inter=h_inter, seed=2801)
    comp_layer = compress_dense_qwen4_experts(
        gate_up,
        down,
        layer_idx=0,
        hero_expert_ids=(0, 1),
        warm_expert_ids=(2, 3),
        cold_codec=cold_codec,
        cold_e8_mode=cold_e8_mode,
        warm_codec="e8_2bit",
        hero_svd_rank=8,
        warm_tower_rank=8,
        cold_shared_rank=4,
        activations=x_cal,
        device="cpu",
        seed=2801,
    )
    mod = Qwen4CompressedE8Experts(
        comp_layer, hidden_act="silu", device="cpu", compute_dtype=torch.float32,
        force_torch=True, cold_decode_cache_slots=24,
    )
    gen = torch.Generator(device="cpu").manual_seed(2802)
    t_len = 8
    x_batch = torch.randn((t_len, d_model), generator=gen)
    # Route >= 4 tokens to Hero (0), Warm (2), and Cold (4, 5) so every batched GEMM path fires!
    idx_batch = torch.tensor(
        [
            [0, 2, 4, 5],
            [0, 2, 4, 6],
            [0, 2, 5, 7],
            [0, 3, 4, 5],
            [1, 2, 4, 5],
            [0, 2, 4, 5],
            [1, 3, 4, 6],
            [0, 2, 5, 7],
        ],
        dtype=torch.long,
    )
    w_batch = torch.full((t_len, 4), 0.25, dtype=torch.float32)

    mod.reset_stats()
    y_batch = mod(x_batch, idx_batch, w_batch)
    stats_batch = dict(mod.dispatch_stats)
    assert stats_batch["prefill_batched_e8_gemm"] > 0
    assert stats_batch["prefill_batched_hero_gemm"] > 0

    # Compare bit-tightly against T=1 token-by-token reference!
    y_seq = torch.cat([mod(x_batch[t : t + 1], idx_batch[t : t + 1], w_batch[t : t + 1]) for t in range(t_len)], dim=0)
    max_err = float((y_batch - y_seq).abs().max().item())
    assert max_err < 1e-4, f"T>1 batched GEMM vs T=1 err too high for {cold_e8_mode}: {max_err:.3e}"


def test_wave28_ple_e8_2bit_hq_o1_lookup_and_cosine() -> None:
    """Verify HQ `ple_e8_2bit` (`#12` locked schema) gives O(1) direct row lookup (`0` tANS chunks) & `cos >= 0.94`."""
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, _fwht_sign_vector

    gen = torch.Generator(device="cpu").manual_seed(2810)
    n_shards, rows_per_shard, dim = 2, 64, 64
    shards = []
    orig_tables = []
    ref_deq = []
    for s_idx in range(n_shards):
        w = torch.randn((rows_per_shard, dim), generator=gen) * 0.25
        orig_tables.append(w)
        mean_bf = w.mean(dim=0).to(torch.bfloat16)
        w_cent = w - mean_bf.float().unsqueeze(0)
        pkg = ActivationWeightedE8Compressor.compress(
            w_cent, mode="e8_2bit", use_hadamard=True, seed=3000 + s_idx,
        )
        signs = _fwht_sign_vector(pkg.padded_in_features, seed=int(pkg.hadamard_seed), device=torch.device("cpu")).to(torch.int8)
        shard = rt_mod._PackedPLEE82BitShard(
            num_rows=rows_per_shard,
            dim=dim,
            padded_dim=int(pkg.padded_in_features),
            codes_u16=pkg.packed_codes.contiguous(),
            row_scales_fp16=pkg.row_scales.to(torch.float16).contiguous(),
            mean_bf16=mean_bf.contiguous(),
            signs_i8=signs.contiguous(),
            use_hadamard=True,
            fwht_block_size=int(pkg.fwht_block_size),
            hadamard_seed=int(pkg.hadamard_seed),
            shift_val=float(pkg.shift_val),
        )
        shards.append(shard)
        ref_deq.append(ActivationWeightedE8Compressor.dequantize(pkg) + mean_bf.float().unsqueeze(0))

    full_orig = torch.cat(orig_tables, dim=0)
    full_ref = torch.cat(ref_deq, dim=0)
    ple_mod = Qwen4CompressedPLEModule(shards, out_dtype=torch.float32, row_cache_slots=32)

    q_ids = torch.tensor([[[0, 5, 64, 127], [12, 64, 99, 5]]], dtype=torch.long)
    out = ple_mod(q_ids)
    assert out.shape == (1, 2, 4, dim)
    assert float((out - full_ref[q_ids]).abs().max().item()) < 1e-5
    cos_vs_orig = float(F.cosine_similarity(out.reshape(-1), full_orig[q_ids].reshape(-1), dim=0).item())
    assert cos_vs_orig >= 0.94, f"ple_e8_2bit cosine too low: {cos_vs_orig:.5f}"
    # Zero tANS chunk decodes (direct O(1) row slice!) and 0 B VRAM marker!
    assert ple_mod.chunks_decoded == 0
    assert ple_mod.weight.device == torch.device("cpu")


@pytest.mark.skipif(
    not is_native_qwen4_available(),
    reason="transformers.models.qwen4_moe not installed in this Python environment",
)
def test_wave28_native_qwen4_prefix_cache_0_drift_chunked_prefill_fp32_ssm_ple2bit_and_self_critic(
    tmp_path: Path,
) -> None:
    """End-to-end native Qwen4 proof: 0-drift Wave 28A prefix cache, chunked prefill, FP32 A_log/dt_bias, ple_e8_2bit & Wave 27B critic."""
    from safetensors.torch import save_file
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, _fwht_sign_vector
    from scripts import stream_compress_hf_model as scm

    torch.manual_seed(2820)
    tiny_cfg = Qwen4MoeTextConfig(
        vocab_size=268,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=2,
        hc_lowrank=16,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=258,
        bos_token_id=256,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000,
            "rope_type": "default",
        },
    )
    dense_model = Qwen4MoeForCausalLM(tiny_cfg).eval()
    # Explicitly keep A_log and dt_bias in FP32 to prove Fix #4 preserves FP32 even when loading in bfloat16!
    with torch.no_grad():
        dense_model.model.layers[0].linear_attn.A_log.data = dense_model.model.layers[0].linear_attn.A_log.data.to(torch.float32)
        dense_model.model.layers[0].linear_attn.dt_bias.data = dense_model.model.layers[0].linear_attn.dt_bias.data.to(torch.float32)

    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir(parents=True, exist_ok=True)
    export_tensors: dict[str, torch.Tensor] = {}
    for k, v in dense_model.state_dict().items():
        if k == "model.layers.0.ple.ple_embedding.ngram_embedding.weight":
            for s_i, ch in enumerate(torch.chunk(v.detach().cpu().contiguous(), tiny_cfg.split_ngram_parts, dim=0)):
                export_tensors[f"model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_{s_i}.weight"] = ch.clone()
        elif k.startswith("model."):
            export_tensors["model.language_model." + k[len("model.") :]] = v.detach().cpu().clone()
        else:
            export_tensors[k] = v.detach().cpu().clone()
    save_file(export_tensors, str(src_dir / "model.safetensors"))
    (src_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": tiny_cfg.to_dict()}, indent=2),
        encoding="utf-8",
    )
    # Add tiny offline tiktoken.model so multi-turn ChatML boundaries & special tokens run end-to-end!
    tk_lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (src_dir / "tiktoken.model").write_text("\n".join(tk_lines) + "\n", encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text(
        json.dumps({
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": {
                "256": {"content": "<|endoftext|>", "special": True},
                "257": {"content": "<|im_start|>", "special": True},
                "258": {"content": "<|im_end|>", "special": True},
                "259": {"content": "<think>", "special": True},
                "260": {"content": "</think>", "special": True},
                "261": {"content": "<tool_call>", "special": True},
                "262": {"content": "</tool_call>", "special": True},
            },
        }),
        encoding="utf-8",
    )

    manifest = scm.compress_hf_model_streaming(
        src_dir, dst_dir, codec="e8_tans_ldlq", compress_mode="llm",
        top_m_hero=2, top_m_warm=2, hero_svd_rank=8, warm_tower_rank=8, cold_shared_rank=4,
        min_hero_cosine=0.90, min_warm_cosine=0.80, min_cold_cosine=0.70, min_layer_output_cosine=0.80,
        ple_target_bpw=0.65, cal_tokens=8, device="cpu", verbose=False,
    )
    assert manifest["gate_passed"] is True

    # 1. Verify Fix #4: loading in bfloat16 preserves FP32 on A_log and dt_bias!
    rt_bf16 = load_native_qwen4_e8_model(
        dst_dir, device="cpu", kv_tier="10b", dtype=torch.bfloat16, attn_implementation="eager", verbose=False,
    )
    try:
        assert rt_bf16.model.model.layers[0].linear_attn.A_log.dtype == torch.float32
        assert rt_bf16.model.model.layers[0].linear_attn.dt_bias.dtype == torch.float32
    finally:
        rt_bf16.unload()

    # 2. Verify Wave 28A HybridPrefixRadixCache (0.0 drift!) + Chunked Prefill + Wave 27B Self-Critic!
    rt = load_native_qwen4_e8_model(
        dst_dir, device="cpu", kv_tier="10b", dtype=torch.float32, attn_implementation="eager",
        enable_prefix_cache=True, prefill_chunk_size=12, enable_self_critic=False, verbose=False,
    )
    try:
        sys_msg = {"role": "system", "content": "Context Library: HELIX Blackwell E8 Lattice & DeltaNet Reference Manual v28."}
        turn1_msgs = [sys_msg, {"role": "user", "content": "Turn 1 question about E8."}]
        r1 = rt.generate_chat(turn1_msgs, max_new_tokens=5, temperature=0.0, seed=2026)
        assert r1.prefix_cache_hit is False
        assert r1.prefix_cache_hit_tokens == 0
        assert r1.prefix_delta_tokens == r1.prompt_tokens
        assert rt.prefix_cache_telemetry()["snapshots_total"] >= 2

        # Turn 2: multi-turn follow-up MUST hit the pre-<think> history checkpoint -> skips >50% of prompt!
        turn2_msgs = [
            sys_msg,
            {"role": "user", "content": "Turn 1 question about E8."},
            {"role": "assistant", "content": "E8 is 8D."},
            {"role": "user", "content": "Turn 2?"},
        ]
        r2_cached = rt.generate_chat(turn2_msgs, max_new_tokens=5, temperature=0.0, seed=2026)
        assert r2_cached.prefix_cache_hit is True
        assert r2_cached.prefix_cache_hit_tokens > 0
        assert r2_cached.prefix_delta_tokens < r2_cached.prompt_tokens
        assert r2_cached.prefix_cache_hit_tokens + r2_cached.prefix_delta_tokens == r2_cached.prompt_tokens

        # Exact parity vs fresh from-scratch prefill (`use_prefix_cache=False`, single-shot chunk=4096)!
        r2_fresh = rt.generate_chat(
            turn2_msgs, max_new_tokens=5, temperature=0.0, seed=2026,
            use_prefix_cache=False, prefill_chunk_size=4096,
        )
        assert r2_cached.token_ids == r2_fresh.token_ids
        assert r2_cached.raw_text == r2_fresh.raw_text

        # Brand-new chat sharing ONLY the same System + Context Library MUST hit the system boundary!
        new_chat_msgs = [sys_msg, {"role": "user", "content": "Completely different user prompt!"}]
        r_new_cached = rt.generate_chat(new_chat_msgs, max_new_tokens=4, temperature=0.0, seed=2026)
        r_new_fresh = rt.generate_chat(
            new_chat_msgs, max_new_tokens=4, temperature=0.0, seed=2026,
            use_prefix_cache=False, prefill_chunk_size=4096,
        )
        assert r_new_cached.prefix_cache_hit is True
        assert r_new_cached.prefix_cache_hit_tokens >= 40
        assert r_new_cached.token_ids == r_new_fresh.token_ids

        # Fail-closed negative control: corrupting an extras checksum MUST reject & fall back cleanly!
        for ex in rt._prefix_qwen4_extras.values():
            ex.checksum = "0" * 64
        r_corrupt = rt.generate_chat(turn2_msgs, max_new_tokens=5, temperature=0.0, seed=2026)
        assert r_corrupt.prefix_cache_hit is False
        assert r_corrupt.token_ids == r2_fresh.token_ids

        # Wave 27B Self-Critic hook attaches cleanly onto hyper_connection_mixer & records steps!
        rt.attach_self_critic()
        assert rt.self_critic_telemetry()["enabled"] is True
        r_crit = rt.generate_chat(turn1_msgs, max_new_tokens=5, temperature=0.0, seed=2026)
        assert r_crit.self_critic_telemetry["enabled"] is True
        assert r_crit.self_critic_telemetry["steps"] == max(0, r_crit.completion_tokens - 1)
        assert rt.self_critic_telemetry()["steps"] >= r_crit.self_critic_telemetry["steps"]
        rt.detach_self_critic()
        assert rt.self_critic_telemetry()["enabled"] is False
    finally:
        rt.unload()

    # 3. Verify `load_native_qwen4_e8_model` loads `ple_e8_2bit` (`#12` locked schema) with 0 missing/unexpected keys!
    # Re-write the global shard's PLE entries using `ple_e8_2bit` format cleanly in a copy dir.
    import shutil
    dst_2bit = tmp_path / "dst_ple2bit"
    shutil.copytree(dst_dir, dst_2bit)
    m2 = json.loads((dst_2bit / "helix_compression_manifest.json").read_text(encoding="utf-8"))
    for gs in m2["shards"]:
        if gs.get("kind") != "global":
            continue
        gp = dst_2bit / gs["shard_file"]
        from safetensors import safe_open
        with safe_open(str(gp), framework="pt", device="cpu") as sf:
            meta = dict(sf.metadata() or {})
            gspec = json.loads(meta.get("helix_global_spec") or "{}")
            comp = gspec.get("compressed") or {}
            if not any(v.get("kind") == "ple_e8_tans" for v in comp.values()):
                continue
            new_tensors: dict[str, torch.Tensor] = {}
            for k in sf.keys():
                if ".__helix_ple_e8_tans" not in k:
                    new_tensors[k] = sf.get_tensor(k)
            new_comp = dict(comp)
            for orig_k, cmeta in list(comp.items()):
                if cmeta.get("kind") != "ple_e8_tans":
                    continue
                w_orig = export_tensors[orig_k].float()
                mean_bf = w_orig.mean(dim=0).to(torch.bfloat16)
                pkg2 = ActivationWeightedE8Compressor.compress(
                    w_orig - mean_bf.float().unsqueeze(0), mode="e8_2bit", use_hadamard=True, seed=2026,
                )
                signs = _fwht_sign_vector(pkg2.padded_in_features, seed=int(pkg2.hadamard_seed), device=torch.device("cpu")).to(torch.int8)
                pref = f"{orig_k}.__helix_ple_e8_2bit"
                new_tensors[f"{pref}.codes_u16"] = pkg2.packed_codes.contiguous()
                new_tensors[f"{pref}.row_scales"] = pkg2.row_scales.to(torch.float16).contiguous()
                new_tensors[f"{pref}.mean_bf16"] = mean_bf.contiguous()
                new_tensors[f"{pref}.signs_i8"] = signs.contiguous()
                new_comp[orig_k] = {
                    "kind": "ple_e8_2bit",
                    "orig_shape": [int(w_orig.shape[0]), int(w_orig.shape[1])],
                    "padded_dim": int(pkg2.padded_in_features),
                    "block_size": 8,
                    "e8_mode": "e8_2bit",
                    "use_hadamard": True,
                    "fwht_block_size": int(pkg2.fwht_block_size),
                    "hadamard_seed": int(pkg2.hadamard_seed),
                    "shift_val": float(pkg2.shift_val),
                }
            gspec["compressed"] = new_comp
            meta["helix_global_spec"] = json.dumps(gspec)
        save_file(new_tensors, str(gp), metadata=meta)

    rt_2bit = load_native_qwen4_e8_model(
        dst_2bit, device="cpu", kv_tier="10b", dtype=torch.float32, attn_implementation="eager", verbose=False,
    )
    try:
        assert rt_2bit.load_report["missing_keys"] == []
        assert rt_2bit.load_report["unexpected_keys"] == []
        assert rt_2bit.load_report["ple_shards_loaded"] == 2
        res_2b = rt_2bit.generate_chat([{"role": "user", "content": "Hi"}], max_new_tokens=3, temperature=0.0)
        assert res_2b.ple_telemetry["chunks_decoded"] == 0
        assert res_2b.ple_telemetry["lookup_calls"] > 0
    finally:
        rt_2bit.unload()


def test_nvfp4_unpack_and_hero_reconstruct_survive_dropped_fp32_scales() -> None:
    """Regression guard: CUDA VRAM trim sets `block_scales_f32=None` while keeping `block_scales_fp8`.

    Verify `BlackwellNVFP4Microscaler.unpack_nvfp4` and `ActivationWeightedHessianSVDTower.reconstruct`
    (used by batched `B_e >= 4` Hero/Warm prefill GEMM) stay bit-exact with zero `NoneType * float` crash.
    """
    from qwen_learning.adaptive_moe_efficiency import ActivationWeightedHessianSVDTower
    from qwen_learning.blackwell_final_horizons import BlackwellNVFP4Microscaler

    torch.manual_seed(2026)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.08
    pkg_nv = BlackwellNVFP4Microscaler.pack_nvfp4(w, block_size=16, use_hadamard=True, seed=19)
    ref_nv = BlackwellNVFP4Microscaler.unpack_nvfp4(pkg_nv)
    trimmed_nv = dict(pkg_nv)
    trimmed_nv["block_scales_f32"] = None
    got_nv = BlackwellNVFP4Microscaler.unpack_nvfp4(trimmed_nv)
    assert float((ref_nv - got_nv).abs().max().item()) < 1e-6

    hero_pkg = ActivationWeightedHessianSVDTower.compress(w, svd_rank=8, seed=19)
    ref_hero = ActivationWeightedHessianSVDTower.reconstruct(hero_pkg)
    hero_pkg.residual_nvfp4["block_scales_f32"] = None
    got_hero = ActivationWeightedHessianSVDTower.reconstruct(hero_pkg)
    assert float((ref_hero - got_hero).abs().max().item()) < 1e-6


def test_phase2_triton_kernels_int64_indexing_and_lazy_registration() -> None:
    """AST guard: all 5 Phase-2 Blackwell Triton prefill/tANS/dequant kernels use `tl.int64` & safe `z64` promotion."""
    src = (Path(__file__).resolve().parents[1] / "qwen_learning" / "qwen4_e8_native_runtime.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    expected_kernels = {
        "_triton_causal_conv1d_prefill_k4_kernel",
        "_triton_fused_deltanet_prefill_kernel",
        "_triton_batched_tans_decode_to_pool_kernel",
        "_triton_dequant_e8_1p6bit_kernel",
        "_triton_dequant_e8_2bit_kernel",
    }
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_kernels:
            seg = ast.get_source_segment(src, node) or ""
            found[node.name] = seg
            assert "tl.int64" in seg, f"{node.name} must use tl.int64 pointer arithmetic"
            assert "tl.zeros((), dtype=tl.int64)" in seg, (
                f"{node.name} must promote runtime int scalars via `x + z64` so Triton int=1 specialization never crashes"
            )
    assert set(found.keys()) == expected_kernels
    for reg_key in (
        "causal_conv1d_prefill_k4",
        "fused_deltanet_prefill",
        "batched_tans_decode_to_pool",
        "dequant_e8_1p6bit",
        "dequant_e8_2bit",
    ):
        assert f'_FAST_TRITON_KERNELS["{reg_key}"]' in src


def test_incremental_stream_decoder_utf8_structural_and_stop_holdback(tmp_path: Path) -> None:
    """Verify O(1) `_Qwen4IncrementalStreamDecoder` matches full `.decode(...)` on split UTF-8, `<think>`, and stop seqs."""
    from qwen_learning.qwen4_e8_native_runtime import Qwen4E8NativeRuntime

    # Build minimal real tiktoken model with split multi-byte UTF-8 emoji + CJK + structural tokens
    vocab_bytes = [
        b"Hello ",          # 0
        b"\xf0\x9f",        # 1 (first 2 bytes of rocket emoji U+1F680)
        b"\x9a\x80",        # 2 (last 2 bytes of rocket emoji U+1F680)
        b"\xe4\xb8",        # 3 (first 2 bytes of CJK '中' U+4E2D)
        b"\xad",            # 4 (last byte of CJK '中')
        b" ST",             # 5
        b"OP world",        # 6
        b"ART!",            # 7
    ]
    lines = [f"{base64.b64encode(b).decode('ascii')} {idx}" for idx, b in enumerate(vocab_bytes)]
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tc = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "bos_token": "<|endoftext|>",
        "added_tokens_decoder": {
            "8": {"content": "<|endoftext|>", "special": True},
            "9": {"content": "<|im_end|>", "special": True},
            "10": {"content": "<think>", "special": True},
            "11": {"content": "</think>", "special": True},
            "12": {"content": "<tool_call>", "special": True},
        },
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tc), encoding="utf-8")

    tok = Qwen4TiktokenTokenizer(tmp_path, vocab_size=16)
    assert tok.backend == "tiktoken_qwen4"

    # 1. Exact bit-for-bit parity with full `.decode(...)` across split emoji + CJK + structural + skipped special!
    seq = [10, 0, 1, 2, 3, 4, 11, 12, 9, 1]  # trailing incomplete byte 1 -> `\ufffd` only on finish()!
    sdec = tok.create_stream_decoder(skip_special_tokens=True, preserve_structural_tokens=True)
    emitted: list[str] = []
    for tid in seq:
        piece = sdec.push(tid)
        # Incomplete lead bytes MUST NOT emit premature `\ufffd`!
        assert "\ufffd" not in piece
        emitted.append(piece)
    assert emitted[2] == "" and emitted[3] == "\U0001f680"
    assert emitted[4] == "" and emitted[5] == "\u4e2d"
    assert emitted[8] == ""  # `<|im_end|>` skipped!
    tail = sdec.finish()
    assert tail == "\ufffd"
    assert "".join(emitted) + tail == tok.decode(seq, skip_special_tokens=True, preserve_structural_tokens=True)

    # 2. Verify stop-sequence holdback in `stream_generate_ids` leaks ZERO partial `"ST"` prefix!
    class _DummyModel:
        def __init__(self, seq_ids: list[int], vocab_n: int = 16) -> None:
            self._seq = list(seq_ids)
            self._pos = 0
            self._v = vocab_n

        def __call__(self, input_ids: Any, cache: Any = None, use_cache: bool = True, logits_to_keep: int = 1) -> Any:
            logits = torch.full((1, 1, self._v), -10.0, dtype=torch.float32)
            tid = self._seq[min(self._pos, len(self._seq) - 1)]
            self._pos += 1
            logits[0, 0, tid] = 10.0
            return type("_Out", (), {"logits": logits})()

    rt = Qwen4E8NativeRuntime(
        model=_DummyModel([0, 5, 6, 7]),  # "Hello " + " ST" + "OP world" -> stops at "STOP"!
        tokenizer=tok,
        text_config=None,
        model_dir=tmp_path,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        kv_tier="dynamic",
        load_report={},
        expert_modules=[],
        ple_modules=[],
        enable_prefix_cache=False,
    )
    deltas = []
    final_res = None
    for ev in rt.stream_generate_ids([0], max_new_tokens=6, temperature=0.0, stop=["STOP"], use_prefix_cache=False):
        if ev["type"] == "delta":
            deltas.append(ev["text"])
        elif ev["type"] == "done":
            final_res = ev["result"]
    assert final_res is not None
    assert final_res.finish_reason == "stop"
    assert "".join(deltas) == "Hello  "
    assert final_res.raw_text == "Hello  "

    # Non-matching prefix ("Hello " + " ST" + "ART!") flushes cleanly without losing "ST"!
    rt.model = _DummyModel([0, 5, 7, 9])
    deltas2 = []
    final_res2 = None
    for ev in rt.stream_generate_ids([0], max_new_tokens=6, temperature=0.0, stop=["STOP"], use_prefix_cache=False):
        if ev["type"] == "delta":
            deltas2.append(ev["text"])
        elif ev["type"] == "done":
            final_res2 = ev["result"]
    assert final_res2 is not None
    assert "".join(deltas2) == "Hello  START!"
    assert final_res2.raw_text == "Hello  START!"


def test_sample_next_token_zero_alloc_scratch_exact_parity() -> None:
    """Verify zero-alloc `_sample_next_token` (`seen_idx_tensor` + `logits_f32_buf`) matches legacy path bit-for-bit."""
    from qwen_learning.qwen4_e8_native_runtime import _sample_next_token

    torch.manual_seed(77)
    logits = torch.randn((256,), dtype=torch.bfloat16) * 2.5
    seen = [3, 17, 42, 128, 255]
    seen_t = torch.tensor(seen, dtype=torch.long)
    scratch = torch.empty((256,), dtype=torch.float32)

    for temp in (0.0, 0.7):
        g1 = torch.Generator(device="cpu").manual_seed(999)
        g2 = torch.Generator(device="cpu").manual_seed(999)
        t_ref = _sample_next_token(
            logits, temperature=temp, top_p=0.9, top_k=20, generator=g1,
            repetition_penalty=1.18, seen_token_ids=seen,
        )
        t_fast = _sample_next_token(
            logits, temperature=temp, top_p=0.9, top_k=20, generator=g2,
            repetition_penalty=1.18, seen_idx_tensor=seen_t, logits_f32_buf=scratch,
        )
        assert t_fast == t_ref


def test_ple_single_token_cache_hit_and_shared_scratch_helpers() -> None:
    """Verify `Qwen4CompressedPLEModule` O(1) `n_total==1` cache-hit path & zero-leak shared prefill/dequant buffers."""
    from qwen_learning.qwen4_e8_native_runtime import (
        _PackedPLEE82BitShard,
        _build_nn_classes,
        _get_shared_dequant_scratch,
        _get_shared_prefill_scratch,
    )
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, _fwht_sign_vector

    torch.manual_seed(321)
    w = torch.randn((32, 32), dtype=torch.float32) * 0.1
    mean_bf = w.mean(dim=0).to(torch.bfloat16)
    pkg = ActivationWeightedE8Compressor.compress(
        w - mean_bf.float().unsqueeze(0), mode="e8_2bit", use_hadamard=True, seed=7
    )
    signs = _fwht_sign_vector(pkg.padded_in_features, seed=int(pkg.hadamard_seed), device=torch.device("cpu")).to(torch.int8)
    shard = _PackedPLEE82BitShard(
        num_rows=32,
        dim=32,
        padded_dim=int(pkg.padded_in_features),
        codes_u16=pkg.packed_codes.contiguous(),
        row_scales_fp16=pkg.row_scales.to(torch.float16).contiguous(),
        mean_bf16=mean_bf.contiguous(),
        signs_i8=signs,
        use_hadamard=True,
        fwht_block_size=int(pkg.fwht_block_size),
        hadamard_seed=int(pkg.hadamard_seed),
        shift_val=float(pkg.shift_val),
    )
    PLECls = _build_nn_classes()["Qwen4CompressedPLEModule"]
    ple = PLECls([shard], out_dtype=torch.float32, row_cache_slots=16, decode_device="cpu")
    idx_1 = torch.tensor([[7]], dtype=torch.long)
    out_miss = ple(idx_1)
    assert ple.rows_cache_hits == 0
    out_hit = ple(idx_1)
    assert ple.rows_cache_hits == 1
    assert torch.equal(out_miss, out_hit)

    # Zero-leak shared prefill & dequant scratch buffer reuse checks
    dev = torch.device("cpu")
    b1 = _get_shared_prefill_scratch("test_buf", 16, 64, dev)
    assert tuple(b1.shape) == (16, 64) and b1.is_contiguous()
    b2 = _get_shared_prefill_scratch("test_buf", 10, 64, dev)
    assert tuple(b2.shape) == (10, 64) and b2.is_contiguous()
    assert b2.data_ptr() == b1.data_ptr()
    b3 = _get_shared_prefill_scratch("test_buf", 32, 64, dev)
    assert tuple(b3.shape) == (32, 64) and b3.is_contiguous()

    d1 = _get_shared_dequant_scratch(16, 64, dev)
    d2 = _get_shared_dequant_scratch(16, 64, dev)
    assert d1.data_ptr() == d2.data_ptr()




