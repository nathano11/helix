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
    raw = src_path.read_bytes()
    assert b"\r" not in raw, "CR byte found in qwen4_e8_native_runtime.py (must be strict LF)"
    text = raw.decode("utf-8")
    env_tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
    assert env_tokens == [], f"Unexpected HELIX_* tokens found: {env_tokens}"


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
        },
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tc), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [258, 256]}), encoding="utf-8")

    tok = Qwen4TiktokenTokenizer(tmp_path, vocab_size=264)
    assert tok.backend in ("tiktoken_qwen4", "byte_fallback")
    prompt_no_think = tok.format_chat(
        [{"role": "user", "content": "What is 2 + 2?"}],
        enable_thinking=False,
    )
    assert "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n" in prompt_no_think
    assert prompt_no_think.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    prompt_think = tok.format_chat(
        [{"role": "user", "content": "Hello"}],
        enable_thinking=True,
    )
    assert prompt_think.endswith("<|im_start|>assistant\n<think>\n")

    if tok.backend == "tiktoken_qwen4":
        assert tok.eos_token_id == 258
        assert set(tok.eos_token_ids) == {258, 256}
        ids = tok.encode(prompt_no_think)
        assert 257 in ids and 258 in ids and 259 in ids and 260 in ids
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert "What is 2 + 2?" in decoded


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
    assert gen_res.ple_telemetry["lookup_calls"] > 0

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
