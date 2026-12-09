"""Rigorous tests for HELIX Wave-3 Pass 11: Self-Sliced Qwen4-Hero-Draft & .hkvt Holographic KV."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from qwen_learning.moe_router_surgeon import ExpertAttributionProfiler
from qwen_learning.pass11_hero_draft_and_holographic_kv import (
    DEFAULT_DRAFT_RPC_TIMEOUT_MS,
    DeltaNetHolographicKVCodec,
    HKVTIntegrityError,
    HeroDraftSpeculativeSession,
    HybridKVSlotSnapshot,
    LosslessSpeculativeVerifier,
    QWEN4_VOCAB_SIZE,
    Qwen4HeroDraftSlicer,
    TokenizerHandshake,
    TokenizerHandshakeError,
    benchmark_lan_5090_vs_local_draft,
    verify_tokenizer_handshake,
)


def _valid_qwen4_handshake(rev: str = "qwen4-35b-a3b-r20261208") -> TokenizerHandshake:
    tok_sha = hashlib.sha256(b"qwen4-35b-a3b-tokenizer-248320").hexdigest()
    return TokenizerHandshake(
        vocab_size=QWEN4_VOCAB_SIZE,
        tokenizer_sha256=tok_sha,
        model_revision=rev,
        bos_token_id=None,
        eos_token_id=151645,
        model_family="qwen4-35b-a3b",
    )


def test_tokenizer_handshake_fail_closed_on_all_mismatches():
    """Verify strict 248,320 vocab, SHA-256, revision, and EOS parity fails closed on mismatch."""
    target = _valid_qwen4_handshake()
    draft_ok = _valid_qwen4_handshake()
    ok, reason = verify_tokenizer_handshake(draft_ok, target)
    assert ok and reason == "ok"

    # Cross-tokenizer refusal: UnifiedOmni-1.5B (151,936) vs Qwen4-35B-A3B (248,320)
    draft_qwen25 = TokenizerHandshake(
        vocab_size=151_936,
        tokenizer_sha256=target.tokenizer_sha256,
        model_revision=target.model_revision,
        eos_token_id=target.eos_token_id,
    )
    ok_v, reason_v = verify_tokenizer_handshake(draft_qwen25, target)
    assert not ok_v and "vocab_size_mismatch" in reason_v
    with pytest.raises(TokenizerHandshakeError, match="vocab_size_mismatch"):
        HeroDraftSpeculativeSession(draft_qwen25, target)

    # SHA-256 mismatch
    draft_bad_sha = TokenizerHandshake(
        vocab_size=QWEN4_VOCAB_SIZE,
        tokenizer_sha256="a" * 64,
        model_revision=target.model_revision,
        eos_token_id=target.eos_token_id,
    )
    ok_s, reason_s = verify_tokenizer_handshake(draft_bad_sha, target)
    assert not ok_s and reason_s == "tokenizer_sha256_mismatch"

    # Revision mismatch
    draft_bad_rev = _valid_qwen4_handshake(rev="old-rev-001")
    ok_r, reason_r = verify_tokenizer_handshake(draft_bad_rev, target)
    assert not ok_r and "model_revision_mismatch" in reason_r

    # EOS mismatch
    draft_bad_eos = TokenizerHandshake(
        vocab_size=QWEN4_VOCAB_SIZE,
        tokenizer_sha256=target.tokenizer_sha256,
        model_revision=target.model_revision,
        eos_token_id=2,
    )
    ok_e, reason_e = verify_tokenizer_handshake(draft_bad_eos, target)
    assert not ok_e and "eos_token_id_mismatch" in reason_e


def test_self_sliced_qwen4_hero_draft_attribution_packing_and_zero_mul_parity():
    """Slice Top-M Hero experts via ExpertAttributionProfiler -> 1.61 b/w LUT-243 zero-mul forward."""
    torch.manual_seed(11)
    n_exp, d_in, h_inter = 64, 128, 64
    # Feed ExpertAttributionProfiler so experts [3, 17, 29, 41] have highest reward credit
    profiler = ExpertAttributionProfiler(num_layers=1, num_experts=n_exp)
    hero_planted = [3, 17, 29, 41]
    rng = np.random.default_rng(11)
    for ep in range(30):
        probs = rng.uniform(0.001, 0.01, size=(n_exp,))
        if ep % 2 == 0:
            for e in hero_planted:
                probs[e] += 0.22
            reward = 1.0
        else:
            reward = -0.5
        probs /= probs.sum()
        profiler.record_episode("math", reward, {0: probs})

    gate = torch.randn(n_exp, d_in) * 0.25
    up = torch.randn(n_exp, h_inter, d_in) * 0.15
    down = torch.randn(n_exp, d_in, h_inter) * 0.15
    # Inject 12x outliers to verify Hadamard incoherence resilience
    up[:, :, ::16] *= 12.0

    attr = profiler.compute_attribution_and_select("math", top_m=8, gate_weights_by_layer={0: gate})
    selected = attr["selected_experts_by_layer"][0]
    assert set(hero_planted).issubset(set(selected))

    sliced = Qwen4HeroDraftSlicer.slice_moe_layer(
        layer_idx=0,
        router_gate_weight=gate,
        experts_up_proj=up,
        experts_down_proj=down,
        hero_expert_ids=selected,
        top_k_active=4,
    )
    assert sliced.top_m == 8
    assert sliced.hero_expert_ids == selected
    # 8x expert slicing x ~9x BitNet-1.58b packing -> > 60x compression vs full BF16 layer!
    assert sliced.compression_vs_full_bf16_x > 60.0
    assert sliced.mean_expert_cosine > 0.87

    # Zero-multiplication LUT-243 forward MUST match dense dequantized Hero forward to < 1e-4!
    x = torch.randn(d_in)
    y_zero_mul = sliced.forward_zero_mul(x)
    y_dense = sliced.forward_dequantized_dense(x)
    assert float((y_zero_mul - y_dense).abs().max().item()) < 1e-4

    # Analytical Qwen4-35B-A3B full-scale footprint check (fits RTX 5090 32 GB comfortably!)
    est = Qwen4HeroDraftSlicer.estimate_qwen4_hero_draft_vram(top_m=16)
    assert est["vocab_size"] == QWEN4_VOCAB_SIZE
    assert est["fits_rtx5090_32gb"] is True
    assert est["total_hero_draft_gib"] < 4.0
    assert est["compression_vs_full_bf16_x"] > 20.0


def test_lossless_rejection_sampling_greedy_exact_and_stochastic_distribution_parity():
    """Verify exact greedy identity AND exact stochastic target marginal distribution under bad draft."""
    # 1. Greedy exact identity: partial match emits exact target correction; full match emits bonus!
    vocab = 16
    t_probs = torch.zeros(4, vocab, dtype=torch.float64)
    for step, tok in enumerate((5, 9, 2, 14)):
        t_probs[step, tok] = 1.0
    d_probs = torch.full((3, vocab), 1.0 / vocab, dtype=torch.float64)

    # Mismatch at step 1 (draft=[5, 7, 2] vs target=[5, 9, 2, 14]) -> emits [5, 9], accepted=1
    emitted, acc = LosslessSpeculativeVerifier.verify_draft_tokens([5, 7, 2], d_probs, t_probs, temperature=0.0)
    assert emitted == [5, 9] and acc == 1

    # Full match (draft=[5, 9, 2]) -> emits [5, 9, 2, 14] (bonus token!), accepted=3
    emitted_all, acc_all = LosslessSpeculativeVerifier.verify_draft_tokens([5, 9, 2], d_probs, t_probs, temperature=0.0)
    assert emitted_all == [5, 9, 2, 14] and acc_all == 3

    # 2. Stochastic distribution invariance (exact Leviathan theorem even with heavily distorted draft!)
    p_target = torch.tensor([0.45, 0.30, 0.15, 0.07, 0.03], dtype=torch.float64)
    p_draft = torch.tensor([0.10, 0.55, 0.25, 0.08, 0.02], dtype=torch.float64)  # badly skewed draft!
    gen = torch.Generator(device="cpu").manual_seed(2026)
    n_trials = 6000
    counts = np.zeros(5, dtype=np.int64)
    t_mat = torch.stack([p_target, p_target], dim=0)
    d_mat = p_draft.unsqueeze(0)
    for _ in range(n_trials):
        d_tok = int(torch.multinomial(p_draft, num_samples=1, generator=gen).item())
        out, _ = LosslessSpeculativeVerifier.verify_draft_tokens([d_tok], d_mat, t_mat, temperature=1.0, generator=gen)
        counts[out[0]] += 1
    empirical = counts / float(n_trials)
    tv_distance = 0.5 * float(np.abs(empirical - p_target.numpy()).sum())
    assert tv_distance < 0.025, f"Stochastic speculative distribution drifted from p_target: TV={tv_distance:.4f}"


def test_draft_rpc_8ms_timeout_guard_and_lan_vs_local_benchmark():
    """Draft RPC exceeding 8.0 ms or raising errors must cleanly fall back to target decode."""
    hs = _valid_qwen4_handshake()
    sess = HeroDraftSpeculativeSession(hs, hs, max_rpc_timeout_ms=DEFAULT_DRAFT_RPC_TIMEOUT_MS)
    # Keep vocab tiny via custom matching handshake for fast tensor allocation in unit test
    tiny_hs = TokenizerHandshake(
        vocab_size=32,
        tokenizer_sha256=hs.tokenizer_sha256,
        model_revision=hs.model_revision,
    )
    tiny_sess = HeroDraftSpeculativeSession(tiny_hs, tiny_hs, max_rpc_timeout_ms=8.0)
    p_target_row = torch.zeros(32, dtype=torch.float32)
    p_target_row[11] = 1.0

    # 1. Fast RPC (1.2 ms <= 8.0 ms) succeeds and emits drafted + bonus token
    def _fast_draft():
        dp = torch.full((2, 32), 1.0 / 32.0)
        return [11, 11], dp

    def _target_verify(toks):
        return p_target_row.unsqueeze(0).repeat(len(toks) + 1, 1)

    res_ok = tiny_sess.step(_fast_draft, _target_verify, lambda: p_target_row, simulated_rpc_ms=1.2)
    assert not res_ok.used_fallback
    assert res_ok.emitted_tokens == [11, 11, 11]
    assert res_ok.accepted_draft_count == 2

    # 2. Slow RPC (9.5 ms > 8.0 ms) triggers timeout fallback cleanly without hanging!
    res_to = tiny_sess.step(_fast_draft, _target_verify, lambda: p_target_row, simulated_rpc_ms=9.5)
    assert res_to.used_fallback and res_to.emitted_tokens == [11]
    assert tiny_sess.stats["timeout_fallbacks"] == 1

    # 3. Out-of-vocab draft response fails closed to fallback
    res_bad = tiny_sess.step(
        lambda: ([999], torch.full((1, 32), 1.0 / 32.0)),
        _target_verify,
        lambda: p_target_row,
        simulated_rpc_ms=0.5,
    )
    assert res_bad.used_fallback and res_bad.emitted_tokens == [11]
    assert tiny_sess.stats["error_fallbacks"] == 1

    # 4. Head-to-head LAN-5090 vs local Spark draft benchmark
    bench = benchmark_lan_5090_vs_local_draft(draft_len_k=8, alpha_accept=0.78)
    assert bench["lan_5090_hero_draft"]["within_rpc_timeout_ms"] is True
    assert bench["lan_5090_hero_draft"]["speedup_vs_baseline_x"] > 1.8
    assert bench["lan_vs_local_ratio_x"] > 1.5
    assert bench["winner"] == "lan_5090_hero_draft"
    bench_fast = benchmark_lan_5090_vs_local_draft(draft_len_k=8, alpha_accept=0.80, rtx5090_draft_tps=600.0)
    assert bench_fast["lan_5090_hero_draft"]["speedup_vs_baseline_x"] > 2.2
    assert sess.max_rpc_timeout_ms == 8.0


def test_hkvt_holographic_kv_codec_100x_compression_fidelity_and_tamper_rejection(tmp_path: Path):
    """Prove >100x .hkvt compression, high round-trip fidelity, 0o600 save, handshake & tamper checks."""
    torch.manual_seed(42)
    hs = _valid_qwen4_handshake()
    # Hybrid 75/25 mini-Qwen4 slot: 3 DeltaNet layers (4x32x32) + 1 GQA layer (2 KV heads x 4096 tokens x 128d)
    # Represents a 65,536-token conversation (fixed DeltaNet states + 4096 sampled/stored GQA tokens -> 64 kept)
    seq_len = 65_536
    delta_states = [torch.randn(4, 32, 32) * 0.5 for _ in range(3)]
    gqa_k = [torch.randn(2, 1024, 128)]
    gqa_v = [torch.randn(2, 1024, 128)]
    # Plant 8 high-salience "needle" keys in the middle of the context
    for pos in (100, 250, 400, 550, 700, 820, 880, 910):
        gqa_k[0][:, pos, :] *= 6.0
    snap = HybridKVSlotSnapshot(
        seq_len=seq_len,
        deltanet_states=delta_states,
        gqa_keys=gqa_k,
        gqa_values=gqa_v,
        handshake=hs,
    )

    out_file = tmp_path / "slot_0_teleport.hkvt"
    save_stats = DeltaNetHolographicKVCodec.save_file(
        out_file, snap, n_sinks=4, local_window=32, top_b_salient=32, group_size=32
    )
    assert out_file.is_file()
    # > 100x compression vs uncompressed full-sequence BF16 KV + DeltaNet state!
    assert save_stats["compression_ratio_x"] > 100.0
    if sys.platform != "win32":
        assert (os.stat(out_file).st_mode & 0o777) == 0o600

    # Exact reload + handshake verification + round-trip fidelity check
    restored, header = DeltaNetHolographicKVCodec.load_file(out_file, expected_handshake=hs)
    assert header["schema"] == "helix-hkvt-v1"
    assert restored.seq_len == seq_len
    assert len(restored.deltanet_states) == 3
    assert len(restored.gqa_keys) == 1
    # All 8 planted salient needles must be preserved in kept_token_positions!
    kept_set = set(restored.gqa_token_positions[0])
    for pos in (100, 250, 400, 550, 700, 820, 880, 910):
        assert pos in kept_set

    fid = DeltaNetHolographicKVCodec.verify_roundtrip_fidelity(snap, restored)
    assert fid["deltanet_min_cosine"] > 0.999
    assert fid["gqa_k_mean_cosine"] > 0.99
    assert fid["gqa_v_mean_cosine"] > 0.93
    assert fid["gqa_attn_out_mean_cosine"] > 0.93

    # Wrong tokenizer handshake MUST refuse teleportation!
    wrong_hs = TokenizerHandshake(vocab_size=151_936, tokenizer_sha256=hs.tokenizer_sha256, model_revision=hs.model_revision)
    with pytest.raises(TokenizerHandshakeError, match="vocab_size_mismatch"):
        DeltaNetHolographicKVCodec.load_file(out_file, expected_handshake=wrong_hs)

    # Single-bit tamper on compressed payload MUST fail SHA-256 BEFORE decompression!
    raw_bytes = bytearray(out_file.read_bytes())
    raw_bytes[-1] ^= 0x01
    with pytest.raises(HKVTIntegrityError, match="SHA-256 mismatch"):
        DeltaNetHolographicKVCodec.decode_bytes(bytes(raw_bytes))

    # Zip-bomb / decompression cap guard MUST reject oversized declared/inflated payload!
    bomb_payload = zlib.compress(b"\x00" * 1024 * 64)
    bomb_hdr = json.dumps({
        "schema": "helix-hkvt-v1",
        "seq_len": 16,
        "num_deltanet_layers": 0,
        "num_gqa_layers": 0,
        "deltanet": [],
        "gqa": [],
        "handshake": None,
        "payload_raw_bytes": 1024 * 64,
        "payload_compressed_bytes": len(bomb_payload),
        "payload_sha256": hashlib.sha256(bomb_payload).hexdigest(),
    }).encode("utf-8")
    bomb_wire = b"HKVT\x01\x00\x00\x00" + struct.pack("<I", len(bomb_hdr)) + bomb_hdr + bomb_payload
    with pytest.raises(HKVTIntegrityError, match="safety cap"):
        DeltaNetHolographicKVCodec.decode_bytes(bomb_wire, max_decompress_bytes=4096)

    # Analytical Qwen4 1M-context slot budget check (> 1,000x vs BF16, > 500x vs Q8!)
    est_1m = DeltaNetHolographicKVCodec.estimate_qwen4_1m_slot_teleportation(seq_len=1_048_576, kept_gqa_tokens=512)
    assert est_1m["hkvt_total_mib"] < 15.0
    assert est_1m["compression_vs_bf16_x"] > 1000.0
    assert est_1m["compression_vs_q8_x"] > 500.0
