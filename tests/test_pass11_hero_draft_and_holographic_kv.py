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
    ParallelE8MoEExpert,
    ParallelE8MoEVerifierLayer,
    ParallelE8VerifyResult,
    QWEN4_VOCAB_SIZE,
    Qwen4HeroDraftSlicer,
    TokenizerHandshake,
    TokenizerHandshakeError,
    benchmark_lan_5090_vs_local_draft,
    benchmark_parallel_e8_speculative_verify,
    triton_e8_multitoken_verify_gemm,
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


def test_triton_e8_multitoken_verify_gemm_all_codecs_and_single_read_parity():
    """Barrier #4: Single-read multi-token verify GEMM matches dense dequantize & B=1 serial across ALL E8 & Lambda_24 codecs."""
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, LeechGolay24Prototype

    torch.manual_seed(5401)
    m_rows, n_cols = 96, 192  # non-power-of-2 width (divisible by 8 and 24!)
    w = torch.randn(m_rows, n_cols) * 0.12
    w[:, ::24] *= 5.0  # heavy channel outliers
    bias = torch.randn(m_rows) * 0.05
    acts_cal = torch.randn(32, n_cols)
    acts_cal[:, ::24] *= 4.0

    x_b8 = torch.randn(8, n_cols)   # K=7 drafted + 1 bonus token = 8 tokens
    x_b5 = x_b8[:5]                 # K=4 drafted + 1 bonus token = 5 tokens

    # 1. e8_1bit + phi-shell multi-radius + cubic compand + BF16 tower + Hessian col_scales + bias
    p_1b = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1bit", tower_rank=8, activations=acts_cal, orbit_radii="auto", cubic_gamma="auto", seed=101
    )
    # 2. e8_1p6bit + global SO(8) alignment + cubic + BF16 tower
    p_16 = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1p6bit", tower_rank=8, use_so8_alignment=True, cubic_gamma=0.03, seed=102
    )
    # 3. e8_2bit + Golden-Angle Dual-Lattice (L1 + R_gold * L2) + tower
    p_2b_dual = ActivationWeightedE8Compressor.compress(
        w, mode="e8_2bit", tower_rank=4, dual_lattice_mode="e8_1bit", seed=103
    )
    # 4. e8_1bit + per-tile Spin(8) unit-octonion rotors
    p_spin8 = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1bit", use_spin8_rotors=True, spin8_row_group_size=16, seed=104
    )
    # 5. e8_1p6bit + 1-bit Zero-Tile Spectral-Ripple Skip (35% skipped)
    p_zt = ActivationWeightedE8Compressor.compress(
        w, mode="e8_1p6bit", zero_tile_skip_ratio=0.35, seed=105
    )
    # 6. Lambda_24 Leech-Golay 24-D (both FWHT=True and FWHT=False)
    p_l24_h = LeechGolay24Prototype.compress(w, use_hadamard=True, seed=106)
    p_l24_raw = LeechGolay24Prototype.compress(w, use_hadamard=False, seed=107)

    cases = [
        ("e8_1bit_phi_tower", p_1b, x_b8, bias, "e8_1bit", 8),
        ("e8_1p6bit_so8", p_16, x_b5, bias, "e8_1p6bit", 5),
        ("e8_2bit_dual", p_2b_dual, x_b8, None, "e8_2bit", 8),
        ("e8_1bit_spin8", p_spin8, x_b5, bias, "e8_1bit", 5),
        ("e8_1p6bit_zero_tile", p_zt, x_b8, None, "e8_1p6bit", 8),
        ("leech24_fwht", p_l24_h, x_b8, bias, "leech24", 8),
        ("leech24_raw", p_l24_raw, x_b5, None, "leech24", 5),
    ]

    for label, pkg, x_in, b_in, exp_fmt, exp_b in cases:
        w_dense = (
            LeechGolay24Prototype.dequantize(pkg)
            if exp_fmt == "leech24"
            else ActivationWeightedE8Compressor.dequantize(pkg)
        )
        y_ref = x_in @ w_dense.t() + (b_in.unsqueeze(0) if b_in is not None else 0.0)
        y_mt, tel = triton_e8_multitoken_verify_gemm(x_in, pkg, bias=b_in, force_torch=True, return_telemetry=True)
        max_err = float((y_mt - y_ref).abs().max().item())
        assert max_err < 1e-4, f"{label}: max_abs_err={max_err:.6g}"
        assert tel["weight_format"] == exp_fmt
        assert tel["batch_tokens"] == exp_b
        assert tel["grid_rank"] == 1
        assert tel["weight_read_passes"] == 1
        assert tel["hbm_weight_read_reduction_x"] == float(exp_b)
        assert tel["naive_b1_weight_bytes"] == tel["single_read_weight_bytes"] * exp_b

        # Verify exact parity vs B serial B=1 single-token calls!
        y_serial = torch.stack(
            [triton_e8_multitoken_verify_gemm(x_in[t], pkg, bias=b_in, force_torch=True) for t in range(exp_b)],
            dim=0,
        )
        assert float((y_mt - y_serial).abs().max().item()) < 1e-5

    # Edge cases: B=0 empty batch & B=20 > max_block_b=16 multi-pass tiling
    y_empty, tel_empty = triton_e8_multitoken_verify_gemm(
        torch.empty((0, n_cols)), p_1b, return_telemetry=True
    )
    assert y_empty.shape == (0, m_rows) and tel_empty["batch_tokens"] == 0

    x_b20 = torch.randn(20, n_cols)
    y_b20, tel_b20 = triton_e8_multitoken_verify_gemm(x_b20, p_1b, max_block_b=16, return_telemetry=True)
    w_1b_ref = ActivationWeightedE8Compressor.dequantize(p_1b)
    assert float((y_b20 - x_b20 @ w_1b_ref.t()).abs().max().item()) < 1e-4
    assert tel_b20["weight_read_passes"] == 2
    assert tel_b20["hbm_weight_read_reduction_x"] == 10.0


def test_triton_multitoken_kernel_ast_1d_single_weight_read_contract():
    """Structurally verify `_triton_e8_multitoken_verify_gemm_kernel` uses 1D grid=(cdiv(M, BLOCK_M),) with zero pid_b reload."""
    import ast

    src_path = Path(__file__).resolve().parent.parent / "qwen_learning" / "pass11_hero_draft_and_holographic_kv.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    k_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_triton_e8_multitoken_verify_gemm_kernel":
            k_node = node
            break
    assert k_node is not None, "_triton_e8_multitoken_verify_gemm_kernel must be defined"

    pid_axes: list[int] = []
    called_tl_attrs: set[str] = set()
    for node in ast.walk(k_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "tl":
                called_tl_attrs.add(node.func.attr)
                if node.func.attr == "program_id" and node.args and isinstance(node.args[0], ast.Constant):
                    pid_axes.append(int(node.args[0].value))

    assert pid_axes == [0], f"Kernel must launch strictly 1D grid=(cdiv(M, BLOCK_M),), found program_id axes={pid_axes}"
    assert "dot" not in called_tl_attrs, "Must use FP32 register outer-product instead of tl.dot for small K=8 / BLOCK_B<16"
    assert "load" in called_tl_attrs and "store" in called_tl_attrs and "sum" in called_tl_attrs


def test_parallel_e8_moe_expert_union_and_session_verify_draft_tokens_lossless_parity():
    """End-to-end Barrier #4: Expert-union E8 MoE + E8/Lambda_24 LM-head verify wired into HeroDraftSpeculativeSession."""
    import torch.nn.functional as F
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, LeechGolay24Prototype

    torch.manual_seed(5402)
    vocab, d_model, h_inter, n_exp = 64, 96, 48, 12
    hs = TokenizerHandshake(
        vocab_size=vocab,
        tokenizer_sha256=_valid_qwen4_handshake().tokenizer_sha256,
        model_revision="qwen4-35b-a3b-barrier4-test",
    )
    sess = HeroDraftSpeculativeSession(hs, hs, max_rpc_timeout_ms=8.0)

    # Build a 12-expert E8 SwiGLU MoE verifier layer + E8 LM head + Lambda_24 LM head
    router_gate = torch.randn(n_exp, d_model) * 0.4
    experts: list[ParallelE8MoEExpert] = []
    dense_experts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for e_i in range(n_exp):
        w_up = torch.randn(h_inter, d_model) * 0.12
        w_gate = torch.randn(h_inter, d_model) * 0.12
        w_dn = torch.randn(d_model, h_inter) * 0.12
        mode = ("e8_1bit", "e8_1p6bit", "e8_2bit")[e_i % 3]
        p_up = ActivationWeightedE8Compressor.compress(w_up, mode=mode, seed=200 + e_i * 3)
        p_gt = ActivationWeightedE8Compressor.compress(w_gate, mode=mode, seed=201 + e_i * 3)
        p_dn = ActivationWeightedE8Compressor.compress(w_dn, mode=mode, seed=202 + e_i * 3)
        experts.append(ParallelE8MoEExpert(expert_id=e_i, up_proj=p_up, down_proj=p_dn, gate_proj=p_gt))
        dense_experts.append((
            ActivationWeightedE8Compressor.dequantize(p_up),
            ActivationWeightedE8Compressor.dequantize(p_gt),
            ActivationWeightedE8Compressor.dequantize(p_dn),
        ))
    moe_layer = ParallelE8MoEVerifierLayer(router_gate=router_gate, experts=experts, top_k_active=4)

    w_lm = torch.randn(vocab, d_model) * 0.25
    b_lm = torch.randn(vocab) * 0.05
    lm_e8 = ActivationWeightedE8Compressor.compress(w_lm, mode="e8_2bit", tower_rank=8, seed=300)
    lm_l24 = LeechGolay24Prototype.compress(w_lm, use_hadamard=True, seed=301)

    # Sequential drafted hidden states (K=7 drafted + 1 bonus = B=8) with realistic token coherence -> high expert reuse!
    base_h = torch.randn(1, d_model)
    h_batch = base_h + torch.randn(8, d_model) * 0.15

    # 1. Expert-union MoE batch parity vs B=8 serial single-token dense evaluations
    moe_mt, moe_tel = moe_layer.forward_verify_batch(h_batch, force_torch=True)
    moe_serial = torch.zeros_like(h_batch)
    for t in range(8):
        x_t = h_batch[t]
        vals, idx = torch.topk(router_gate @ x_t, k=4)
        ws = F.softmax(vals, dim=-1)
        acc_t = torch.zeros_like(x_t)
        for ei, wi in zip(idx.tolist(), ws.tolist()):
            wu, wg, wd = dense_experts[ei]
            acc_t = acc_t + float(wi) * (wd @ (F.silu(wg @ x_t) * (wu @ x_t)))
        moe_serial[t] = acc_t
    assert float((moe_mt - moe_serial).abs().max().item()) < 1e-4
    assert moe_tel["total_token_expert_evals"] == 32
    assert moe_tel["unique_active_experts"] < 32
    assert moe_tel["expert_reuse_ratio_x"] > 1.5
    assert moe_tel["hbm_weight_read_reduction_x"] > 1.5

    # Exact target greedy sequence from B=8 serial dense computations
    w_lm_dense = ActivationWeightedE8Compressor.dequantize(lm_e8)
    logits_dense = (h_batch + moe_serial) @ w_lm_dense.t() + b_lm.unsqueeze(0)
    greedy_target_tokens = logits_dense.argmax(dim=-1).tolist()  # length 8 (K=7 + 1 bonus)

    # 2. T=0 exact greedy parity: full K=7 match -> emits all 8 tokens (7 accepted + 1 bonus) in ONE weight pass!
    d_probs_unif = torch.full((7, vocab), 1.0 / vocab, dtype=torch.float32)
    res_all = sess.verify_draft_tokens(
        greedy_target_tokens[:7],
        d_probs_unif,
        hidden_states=h_batch,
        lm_head_pkg=lm_e8,
        lm_head_bias=b_lm,
        moe_verifier=moe_layer,
        temperature=0.0,
    )
    assert isinstance(res_all, ParallelE8VerifyResult)
    assert res_all.emitted_tokens == greedy_target_tokens
    assert res_all.accepted_draft_count == 7
    assert res_all.batch_tokens == 8
    assert res_all.hbm_weight_read_reduction_x > 2.0
    assert res_all.telemetry["lm_head_verify"]["hbm_weight_read_reduction_x"] == 8.0
    assert sess.stats["multitoken_verify_calls"] == 1
    assert sess.stats["avg_hbm_weight_read_reduction_x"] > 2.0

    # 3. T=0 exact greedy parity on partial mismatch at index 3 -> emits exact target correction at index 3!
    bad_draft = list(greedy_target_tokens[:7])
    bad_draft[3] = (bad_draft[3] + 1) % vocab
    res_part = sess.verify_draft_tokens(
        bad_draft,
        d_probs_unif,
        hidden_states=h_batch,
        lm_head_pkg=lm_e8,
        lm_head_bias=b_lm,
        moe_verifier=moe_layer,
        temperature=0.0,
    )
    assert res_part.emitted_tokens == greedy_target_tokens[:4]
    assert res_part.accepted_draft_count == 3

    # 4. Lambda_24 Leech-Golay LM head exact T=0 greedy parity + 8.0x single-read HBM reduction!
    w_l24_dense = LeechGolay24Prototype.dequantize(lm_l24)
    l24_greedy = (h_batch @ w_l24_dense.t()).argmax(dim=-1).tolist()
    res_l24 = sess.verify_draft_tokens(
        l24_greedy[:7],
        d_probs_unif,
        hidden_states=h_batch,
        lm_head_pkg=lm_l24,
        temperature=0.0,
    )
    assert res_l24.emitted_tokens == l24_greedy
    assert res_l24.accepted_draft_count == 7
    assert res_l24.hbm_weight_read_reduction_x == 8.0
    assert res_l24.telemetry["lm_head_verify"]["weight_format"] == "leech24"

    # 5. T>0 stochastic rejection-sampling exact marginal distribution equivalence (Leviathan theorem!)
    temp = 0.85
    p_target_0 = F.softmax(((h_batch[0] @ w_lm_dense.t()) + b_lm).to(torch.float64) / temp, dim=-1)
    # Deliberately skewed draft distribution far from target
    p_draft_skew = F.softmax(torch.linspace(-2.0, 2.0, vocab, dtype=torch.float64), dim=-1)
    d_mat = p_draft_skew.unsqueeze(0)
    h_pair = h_batch[:2]
    gen = torch.Generator(device="cpu").manual_seed(202654)
    n_trials = 5000
    counts = np.zeros(vocab, dtype=np.int64)
    # Precompute target probs once via triton_e8_multitoken_verify_gemm to keep CPU test blazing fast,
    # and ALSO exercise direct lm_head_pkg path on the first 50 trials!
    logits_pair = triton_e8_multitoken_verify_gemm(h_pair, lm_e8, bias=b_lm, force_torch=True)
    t_probs_pair = F.softmax(logits_pair.to(torch.float64) / temp, dim=-1)
    for trial in range(n_trials):
        d_tok = int(torch.multinomial(p_draft_skew, num_samples=1, generator=gen).item())
        if trial < 50:
            r_s = sess.verify_draft_tokens(
                [d_tok], d_mat, hidden_states=h_pair, lm_head_pkg=lm_e8, lm_head_bias=b_lm, temperature=temp, generator=gen
            )
        else:
            r_s = sess.verify_draft_tokens(
                [d_tok], d_mat, target_probs=t_probs_pair, temperature=temp, generator=gen
            )
        counts[r_s.emitted_tokens[0]] += 1
    empirical = counts / float(n_trials)
    tv_dist = 0.5 * float(np.abs(empirical - p_target_0.numpy()).sum())
    assert tv_dist < 0.035, f"Stochastic E8 multi-token verify drifted from exact target marginal: TV={tv_dist:.4f}"

    # 6. Fail-closed guards (out-of-vocab draft token, wrong vocab lm_head, negative temperature, short hidden_states)
    with pytest.raises(ValueError, match="out of handshake vocab range"):
        sess.verify_draft_tokens([vocab + 5], d_probs_unif[:1], hidden_states=h_batch[:2], lm_head_pkg=lm_e8)
    with pytest.raises(ValueError, match="temperature"):
        sess.verify_draft_tokens([0], d_probs_unif[:1], hidden_states=h_batch[:2], lm_head_pkg=lm_e8, temperature=-0.1)
    with pytest.raises(ValueError, match="hidden_states"):
        sess.verify_draft_tokens([0, 1, 2], d_probs_unif[:3], hidden_states=h_batch[:2], lm_head_pkg=lm_e8)

    # 7. Honest Spark GB10 roofline model: multi-token single-read shatters B=1 DRAM bandwidth wall!
    roof = benchmark_parallel_e8_speculative_verify(
        draft_len_k=7,
        alpha_accept=0.88,
        memory_bw_gbs=273.0,
        shared_active_params_b=4.5,
        expert_params_per_token_b=1.5,
        effective_bpw=1.65,
        draft_overhead_ms=1.0,
    )
    assert roof["batch_verify_tokens"] == 8
    assert roof["hbm_weight_read_reduction_x"] > 3.5
    assert roof["speedup_vs_b1_dram_wall_x"] > 3.0
    assert roof["arithmetic_intensity_mt_flop_per_byte"] > roof["arithmetic_intensity_b1_flop_per_byte"] * 3.0
