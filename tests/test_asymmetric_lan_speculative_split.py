"""Tests for Wave 20A: Asymmetric LAN Speculative Split (RTX 5090 E8 Draft + DGX Spark Kimi-K3.1-Pro 2.94T Verifier)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from qwen_learning.asymmetric_lan_speculative_split import (
    DRAFT_META_SIZE,
    DRAFT_NODE_SIZE,
    DRAFT_PACKET_BUDGET_BYTES,
    ERR_CODE_CRC,
    ERR_CODE_OVERSIZED,
    ERR_CODE_STATE,
    ERR_CODE_VERSION,
    FLAG_GREEDY,
    FLAG_SHA256_TAG,
    FRAME_HEADER_SIZE,
    MAX_WIRE_TREE_NODES,
    MSG_TYPE_DRAFT_TREE,
    MSG_TYPE_ERROR,
    ROUND_TRIP_BUDGET_BYTES,
    VERIFY_PACKET_BUDGET_BYTES,
    WIRE_MAGIC,
    WIRE_PROTOCOL_VERSION,
    DGXSparkVerifyServer,
    DraftTreePacket,
    RTX5090DraftClient,
    VerifyResultPacket,
    WireProtocolError,
    _DRAFT_META_STRUCT,
    _DRAFT_NODE_STRUCT,
    _FRAME_HEADER_STRUCT,
    _FRAME_PREFIX_STRUCT,
    _decode_error_packet,
    _fp16_round,
    benchmark_asymmetric_lan_speculative_split,
    crc32c,
    decode_draft_packet,
    decode_verify_packet,
    encode_draft_packet,
    encode_verify_packet,
    project_5090_spark_kimi_lan_speedup,
)
from qwen_learning.speculative_draft_e8_engine import (
    AdaptiveHorizonConfig,
    SelfSpeculativeE8Config,
    SelfSpeculativeE8Engine,
    SelfSpeculativeE8Model,
    TreeAttentionE8Verifier,
    logits_to_probs,
    sample_from_probs,
)


def _craft_raw_frame(msg_type: int, payload: bytes, *, version: int = WIRE_PROTOCOL_VERSION, flags: int = FLAG_SHA256_TAG) -> bytes:
    """Build a syntactically valid CRC32C+SHA-256 wire frame even with hostile version/payload."""
    prefix = _FRAME_PREFIX_STRUCT.pack(WIRE_MAGIC, version, msg_type, flags, 0, len(payload))
    body = prefix + payload
    checksum = crc32c(body)
    sha_tag = hashlib.sha256(body).digest()[:8]
    header = _FRAME_HEADER_STRUCT.pack(WIRE_MAGIC, version, msg_type, flags, 0, len(payload), checksum, sha_tag)
    return header + payload


def test_lazy_torch_import_and_pure_python_wire_and_roofline() -> None:
    """Importing module and running wire codec + roofline must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.asymmetric_lan_speculative_split as m; "
        "assert m.crc32c(b'123456789') == 0xE3069283; "
        "pkt = m.DraftTreePacket(step_id=1, past_len=4, parents=[-1, 0, 0], "
        "token_ids=[5, 6, 7], draft_probs=[1.0, 0.7, 0.3]); "
        "raw = m.encode_draft_packet(pkt); "
        "dec = m.decode_draft_packet(raw); "
        "assert dec.token_ids == [5, 6, 7]; "
        "vpkt = m.VerifyResultPacket(step_id=1, new_past_len=6, accepted_draft_count=1, "
        "proposed_depth=1, emitted_tokens=[6, 9], accepted_node_ids=[0, 1]); "
        "assert m.decode_verify_packet(m.encode_verify_packet(vpkt)).emitted_tokens == [6, 9]; "
        "proj = m.project_5090_spark_kimi_lan_speedup(); "
        "assert proj['wire_traffic']['under_1kb_per_step'] is True; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'"
    )
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy torch check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_strict_lf_line_endings_zero_cr() -> None:
    """Both Wave 20A source and test files must strictly use LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/asymmetric_lan_speculative_split.py",
        "tests/test_asymmetric_lan_speculative_split.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"


def test_crc32c_rfc3720_check_value() -> None:
    assert crc32c(b"") == 0x00000000
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"123456788") != 0xE3069283


def test_compact_binary_wire_protocol_round_trip_and_sub_1kb_budgets() -> None:
    """N_tree <= 32 draft packet < 512 B, verify packet < 256 B, total round-trip < 1 KB/step."""
    for n_nodes in (1, 15, 31, 32):
        parents = [-1] + [(u - 1) // 2 for u in range(1, n_nodes)]
        token_ids = [100 + u * 7 for u in range(n_nodes)]
        draft_probs = [1.0] + [_fp16_round(0.25 + 0.02 * (u % 10)) for u in range(1, n_nodes)]
        pkt = DraftTreePacket(
            step_id=42,
            past_len=1024,
            parents=parents,
            token_ids=token_ids,
            draft_probs=draft_probs,
            temperature=0.0,
            branch_factor=2,
            rng_seed=987654,
        )
        raw = encode_draft_packet(pkt)
        assert len(raw) == FRAME_HEADER_SIZE + DRAFT_META_SIZE + n_nodes * DRAFT_NODE_SIZE
        assert len(raw) < DRAFT_PACKET_BUDGET_BYTES, f"N_tree={n_nodes} draft packet {len(raw)} B >= 512 B"

        decoded = decode_draft_packet(raw)
        assert decoded.step_id == pkt.step_id
        assert decoded.past_len == pkt.past_len
        assert decoded.parents == pkt.parents
        assert decoded.token_ids == pkt.token_ids
        assert decoded.proposal_counts == pkt.proposal_counts
        assert decoded.temperature == 0.0
        assert decoded.branch_factor == 2
        assert decoded.rng_seed == 987654
        for a, b in zip(decoded.draft_probs, pkt.draft_probs):
            assert abs(a - b) < 1e-3

    # Verify reply packet budget even for worst-case 32-token chain acceptance
    for n_emitted in (1, 5, 16, 32):
        vpkt = VerifyResultPacket(
            step_id=42,
            new_past_len=1024 + n_emitted,
            accepted_draft_count=n_emitted - 1,
            proposed_depth=max(1, n_emitted - 1),
            emitted_tokens=[5000 + i for i in range(n_emitted)],
            accepted_node_ids=list(range(n_emitted)),
            server_verify_us=12345,
        )
        vraw = encode_verify_packet(vpkt)
        assert len(vraw) < VERIFY_PACKET_BUDGET_BYTES, f"n_emitted={n_emitted} verify packet {len(vraw)} B >= 256 B"
        vdec = decode_verify_packet(vraw)
        assert vdec == vpkt

    # Worst-case N_tree=32 draft + 32-emitted verify round-trip stays strictly < 1 KB/step
    d32 = encode_draft_packet(
        DraftTreePacket(
            step_id=1,
            past_len=10,
            parents=[-1] + list(range(31)),
            token_ids=list(range(32)),
            draft_probs=[1.0] + [0.9] * 31,
        )
    )
    v32 = encode_verify_packet(
        VerifyResultPacket(
            step_id=1,
            new_past_len=42,
            accepted_draft_count=31,
            proposed_depth=31,
            emitted_tokens=list(range(1, 33)),
            accepted_node_ids=list(range(32)),
        )
    )
    assert len(d32) == 296
    assert len(v32) == 198
    assert len(d32) + len(v32) == 494 < DRAFT_PACKET_BUDGET_BYTES < ROUND_TRIP_BUDGET_BYTES


def test_fail_closed_wire_corruption_version_oversized_and_topology() -> None:
    """Wire codec must fail closed on CRC, SHA-256, version, oversized tree (>64), and bad topology."""
    valid_pkt = DraftTreePacket(
        step_id=7,
        past_len=16,
        parents=[-1, 0, 0, 1],
        token_ids=[10, 20, 30, 40],
        draft_probs=[1.0, 0.6, 0.4, 0.8],
        temperature=0.0,
        branch_factor=2,
    )
    raw = encode_draft_packet(valid_pkt)

    # 1. Single-bit payload flip -> CRC32C error
    corrupt_payload = bytearray(raw)
    corrupt_payload[-2] ^= 0x04
    with pytest.raises(WireProtocolError) as exc_crc:
        decode_draft_packet(bytes(corrupt_payload))
    assert exc_crc.value.code == ERR_CODE_CRC

    # 2. Corrupted CRC32C header field -> CRC32C error
    corrupt_crc = bytearray(raw)
    corrupt_crc[10] ^= 0x80
    with pytest.raises(WireProtocolError) as exc_crc2:
        decode_draft_packet(bytes(corrupt_crc))
    assert exc_crc2.value.code == ERR_CODE_CRC

    # 3. Corrupted SHA-256 header tag (CRC32C still intact!) -> fail closed
    corrupt_sha = bytearray(raw)
    corrupt_sha[15] ^= 0x01
    with pytest.raises(WireProtocolError) as exc_sha:
        decode_draft_packet(bytes(corrupt_sha))
    assert exc_sha.value.code == ERR_CODE_CRC

    # 4. Protocol version mismatch (even with recomputed valid CRC32C + SHA-256!)
    bad_ver_frame = _craft_raw_frame(
        MSG_TYPE_DRAFT_TREE,
        raw[FRAME_HEADER_SIZE:],
        version=WIRE_PROTOCOL_VERSION + 1,
        flags=FLAG_SHA256_TAG | FLAG_GREEDY,
    )
    with pytest.raises(WireProtocolError) as exc_ver:
        decode_draft_packet(bad_ver_frame)
    assert exc_ver.value.code == ERR_CODE_VERSION

    # 5. Oversized tree (> 64 nodes): rejected at construction AND raw-wire decode
    with pytest.raises(WireProtocolError) as exc_over:
        DraftTreePacket(
            step_id=1,
            past_len=0,
            parents=[-1] + list(range(MAX_WIRE_TREE_NODES)),
            token_ids=list(range(MAX_WIRE_TREE_NODES + 1)),
            draft_probs=[1.0] + [0.9] * MAX_WIRE_TREE_NODES,
        )
    assert exc_over.value.code == ERR_CODE_OVERSIZED

    # Craft raw wire bytes with n_nodes = 65 and valid CRC32C + SHA-256
    n_bad = MAX_WIRE_TREE_NODES + 1
    bad_payload = _DRAFT_META_STRUCT.pack(1, 0, 0.0, 0, n_bad, 1) + b"".join(
        _DRAFT_NODE_STRUCT.pack(-1 if u == 0 else u - 1, u, 0.9, 0 if u == 0 else 1) for u in range(n_bad)
    )
    oversized_frame = _craft_raw_frame(MSG_TYPE_DRAFT_TREE, bad_payload, flags=FLAG_SHA256_TAG | FLAG_GREEDY)
    with pytest.raises(WireProtocolError) as exc_over_dec:
        decode_draft_packet(oversized_frame)
    assert exc_over_dec.value.code == ERR_CODE_OVERSIZED

    # 6. Invalid magic, truncated frame, and wrong message type
    bad_magic = b"NOPE" + raw[4:]
    with pytest.raises(WireProtocolError):
        decode_draft_packet(bad_magic)
    with pytest.raises(WireProtocolError):
        decode_draft_packet(raw[:10])
    vraw = encode_verify_packet(
        VerifyResultPacket(
            step_id=1,
            new_past_len=2,
            accepted_draft_count=0,
            proposed_depth=1,
            emitted_tokens=[9],
            accepted_node_ids=[0],
        )
    )
    with pytest.raises(WireProtocolError):
        decode_draft_packet(vraw)
    with pytest.raises(WireProtocolError):
        decode_verify_packet(raw)

    # 7. Corrupt verify packet CRC
    corrupt_v = bytearray(vraw)
    corrupt_v[-1] ^= 0xFF
    with pytest.raises(WireProtocolError) as exc_vcrc:
        decode_verify_packet(bytes(corrupt_v))
    assert exc_vcrc.value.code == ERR_CODE_CRC

    # 8. Non-topological parent pointer, invalid root, duplicate sibling token
    with pytest.raises(WireProtocolError):
        DraftTreePacket(step_id=0, past_len=0, parents=[0, -1], token_ids=[1, 2], draft_probs=[1.0, 0.5])
    with pytest.raises(WireProtocolError):
        DraftTreePacket(step_id=0, past_len=0, parents=[-1, 2, 0], token_ids=[1, 2, 3], draft_probs=[1.0, 0.5, 0.5])
    with pytest.raises(WireProtocolError):
        DraftTreePacket(step_id=0, past_len=0, parents=[-1, 0, 0], token_ids=[1, 5, 5], draft_probs=[1.0, 0.5, 0.5])
    with pytest.raises(WireProtocolError):
        DraftTreePacket(step_id=0, past_len=0, parents=[-1, 0], token_ids=[1, 2], draft_probs=[1.0, float("nan")])


def test_real_localhost_tcp_greedy_100_percent_lossless_and_speedup() -> None:
    """Real non-blocking localhost TCP loopback: 100.0% greedy parity, >= 3.0x tok/step, < 1 KB/step."""
    cfg = SelfSpeculativeE8Config(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_layers=8,
        draft_layers=4,
        d_ff=128,
        max_seq_len=256,
        tail_residual_scale=0.04,
    )
    model = SelfSpeculativeE8Model(cfg, seed=2026)
    ref_engine = SelfSpeculativeE8Engine(model, branch_factor=2, max_tree_nodes=32)
    horizon_cfg = AdaptiveHorizonConfig(initial_gamma=4, min_gamma=1, max_gamma=6)

    server = DGXSparkVerifyServer(model, host="127.0.0.1", port=0)
    try:
        server.start()
        assert server.host == "127.0.0.1"
        assert server.port > 0

        for prompt in ([3, 11, 27, 5, 42, 19, 8, 31], [1, 7, 19, 33, 55]):
            base_tokens, _, base_kv = ref_engine.generate_baseline_autoregressive(
                prompt, max_new_tokens=48, temperature=0.0, seed=17, return_kv=True
            )
            client = RTX5090DraftClient(
                model,
                host=server.host,
                port=server.port,
                branch_factor=2,
                taper_depth=3,
                max_tree_nodes=32,
                horizon_cfg=horizon_cfg,
            )
            try:
                client.connect()
                res = client.generate(prompt, max_new_tokens=48, temperature=0.0, seed=17)
            finally:
                client.close()

            assert res.tokens == base_tokens, "TCP greedy speculative decode must be 100.0% bit-exact!"
            assert res.tokens_generated == 48
            assert res.tokens_per_verify_step >= 3.0, (
                f"Expected >= 3.0x accepted tokens/step, got {res.tokens_per_verify_step:.3f}"
            )
            assert res.max_draft_packet_bytes < DRAFT_PACKET_BUDGET_BYTES
            assert res.max_verify_packet_bytes < VERIFY_PACKET_BUDGET_BYTES
            assert res.max_round_trip_bytes < ROUND_TRIP_BUDGET_BYTES
            assert res.zero_activations_transmitted is True

            # Verify server committed target KV matches sequential baseline KV bit-accurately
            srv_kv = server.last_target_kv
            assert base_kv is not None and srv_kv is not None
            expected_len = len(prompt) - 1 + 48
            for l_idx in range(model.num_layers):
                dk = float((base_kv.k_layers[l_idx] - srv_kv.k_layers[l_idx][:, :, :expected_len, :]).abs().max().item())
                dv = float((base_kv.v_layers[l_idx] - srv_kv.v_layers[l_idx][:, :, :expected_len, :]).abs().max().item())
                assert dk < 1e-4 and dv < 1e-4
    finally:
        server.stop()


@pytest.mark.parametrize("mode", ["correlated", "mismatched_uniform"])
def test_wire_leviathan_specinfer_stochastic_rejection_sampling_unbiased(mode: str) -> None:
    """Compact wire format + exchangeable permutation preserves exact 0-bias Leviathan/SpecInfer sampling."""
    gen = torch.Generator().manual_seed(31415 if mode == "correlated" else 27182)
    p_logits = torch.tensor([2.2, 1.3, 0.7, 0.1, -0.4, -0.9], dtype=torch.float32)
    if mode == "correlated":
        q_logits = torch.tensor([1.7, 1.5, 0.5, 0.3, -0.2, -0.8], dtype=torch.float32)
    else:
        q_logits = torch.zeros_like(p_logits)

    p_true = logits_to_probs(p_logits, 1.0)
    q_raw = logits_to_probs(q_logits, 1.0)
    k_top = 3
    top_vals, top_idx = torch.topk(q_raw, k=k_top)
    q_f16 = [max(1e-4, _fp16_round(float(v.item()) / float(top_vals.sum().item()))) for v in top_vals]
    q_sum = sum(q_f16)
    q_wire_local = torch.tensor([x / q_sum for x in q_f16], dtype=torch.float32)

    trials = 3000
    counts = torch.zeros(len(p_logits), dtype=torch.float64)
    accepted_total = 0
    for step_i in range(trials):
        draw_cnts = [0] * k_top
        for _ in range(k_top):
            draw_cnts[sample_from_probs(q_wire_local, gen)] += 1
        pkt = DraftTreePacket(
            step_id=step_i,
            past_len=0,
            parents=[-1] + [0] * k_top,
            token_ids=[0] + [int(t.item()) for t in top_idx],
            draft_probs=[1.0] + q_f16,
            proposal_counts=[0] + draw_cnts,
            temperature=1.0,
            branch_factor=k_top,
        )
        wire = encode_draft_packet(pkt)
        assert len(wire) < DRAFT_PACKET_BUDGET_BYTES
        dec = decode_draft_packet(wire)
        tree = dec.to_speculative_tree(vocab_size=len(p_logits), gen=gen)
        t_logits = p_logits.unsqueeze(0).repeat(tree.num_nodes, 1)
        step = TreeAttentionE8Verifier.verify_tree_logits(tree, t_logits, temperature=1.0, gen=gen)
        counts[step.emitted_tokens[0]] += 1.0
        accepted_total += step.accepted_draft_count

    p_emp = (counts / float(trials)).float()
    tv_dist = 0.5 * float((p_emp - p_true).abs().sum().item())
    assert tv_dist < 0.03, f"Wire stochastic sampling biased in {mode} mode: TV={tv_dist}"
    if mode == "correlated":
        assert (accepted_total / float(trials)) > 0.70


def test_real_localhost_tcp_stochastic_sampling_end_to_end() -> None:
    """End-to-end live TCP stochastic sampling (T=1.0) executes cleanly with < 1 KB/step packets."""
    cfg = SelfSpeculativeE8Config(
        vocab_size=64, d_model=64, n_heads=4, n_layers=6, draft_layers=3, d_ff=128, tail_residual_scale=0.04
    )
    model = SelfSpeculativeE8Model(cfg, seed=77)
    server = DGXSparkVerifyServer(model, host="127.0.0.1", port=0)
    try:
        server.start()
        client = RTX5090DraftClient(model, host=server.host, port=server.port, branch_factor=2, max_tree_nodes=32)
        try:
            client.connect()
            res = client.generate([4, 9, 15, 22], max_new_tokens=24, temperature=1.0, seed=1234)
        finally:
            client.close()

        assert res.tokens_generated == 24
        assert all(0 <= t < cfg.vocab_size for t in res.tokens)
        assert res.max_draft_packet_bytes < DRAFT_PACKET_BUDGET_BYTES
        assert res.max_verify_packet_bytes < VERIFY_PACKET_BUDGET_BYTES
        assert res.max_round_trip_bytes < ROUND_TRIP_BUDGET_BYTES
        assert server.stats.verify_requests == res.verify_steps
    finally:
        server.stop()


def test_live_tcp_fail_closed_negative_controls_and_mismatched_draft() -> None:
    """Live server rejects bad CRC/SHA/version/oversized/desync frames AND mismatched draft stays 100% exact."""
    cfg = SelfSpeculativeE8Config(
        vocab_size=64, d_model=64, n_heads=4, n_layers=8, draft_layers=4, d_ff=128, tail_residual_scale=0.04
    )
    model = SelfSpeculativeE8Model(cfg, seed=2026)
    prompt = [3, 11, 27, 5, 42, 19, 8, 31]
    ref_engine = SelfSpeculativeE8Engine(model, branch_factor=2, max_tree_nodes=32)
    base_tokens, _, _ = ref_engine.generate_baseline_autoregressive(
        prompt, max_new_tokens=36, temperature=0.0, seed=99
    )

    server = DGXSparkVerifyServer(model, host="127.0.0.1", port=0)
    try:
        server.start()
        client = RTX5090DraftClient(model, host=server.host, port=server.port)
        try:
            client.connect()
            good = encode_draft_packet(
                DraftTreePacket(
                    step_id=0,
                    past_len=0,
                    parents=[-1, 0],
                    token_ids=[3, 11],
                    draft_probs=[1.0, 0.9],
                    temperature=0.0,
                    branch_factor=1,
                )
            )

            # 1. Corrupted payload CRC32C
            bad_crc = bytearray(good)
            bad_crc[-1] ^= 0x01
            mtype, rep = client.send_raw_frame(bytes(bad_crc))
            assert mtype == MSG_TYPE_ERROR
            assert _decode_error_packet(rep)[0] == ERR_CODE_CRC

            # 2. Corrupted SHA-256 header digest
            bad_sha = bytearray(good)
            bad_sha[16] ^= 0x10
            mtype, rep = client.send_raw_frame(bytes(bad_sha))
            assert mtype == MSG_TYPE_ERROR
            assert _decode_error_packet(rep)[0] == ERR_CODE_CRC

            # 3. Protocol version mismatch (valid CRC+SHA, wrong version 99)
            bad_ver = _craft_raw_frame(
                MSG_TYPE_DRAFT_TREE, good[FRAME_HEADER_SIZE:], version=99, flags=FLAG_SHA256_TAG | FLAG_GREEDY
            )
            mtype, rep = client.send_raw_frame(bad_ver)
            assert mtype == MSG_TYPE_ERROR
            assert _decode_error_packet(rep)[0] == ERR_CODE_VERSION

            # 4. Oversized tree (> 64 nodes) crafted over wire
            n_over = MAX_WIRE_TREE_NODES + 1
            over_payload = _DRAFT_META_STRUCT.pack(0, 0, 0.0, 0, n_over, 1) + b"".join(
                _DRAFT_NODE_STRUCT.pack(-1 if u == 0 else u - 1, u % cfg.vocab_size, 0.8, 0 if u == 0 else 1)
                for u in range(n_over)
            )
            bad_over = _craft_raw_frame(MSG_TYPE_DRAFT_TREE, over_payload, flags=FLAG_SHA256_TAG | FLAG_GREEDY)
            mtype, rep = client.send_raw_frame(bad_over)
            assert mtype == MSG_TYPE_ERROR
            assert _decode_error_packet(rep)[0] == ERR_CODE_OVERSIZED

            # 5. KV past_len desync rejected fail-closed
            desync = encode_draft_packet(
                DraftTreePacket(
                    step_id=0,
                    past_len=999,
                    parents=[-1, 0],
                    token_ids=[3, 11],
                    draft_probs=[1.0, 0.9],
                    temperature=0.0,
                    branch_factor=1,
                )
            )
            mtype, rep = client.send_raw_frame(desync)
            assert mtype == MSG_TYPE_ERROR
            assert _decode_error_packet(rep)[0] == ERR_CODE_STATE
            assert server.stats.rejected_frames >= 5
        finally:
            client.close()

        # 6. Mismatched/uniform random draft over live TCP: 100.0% exact target output + horizon shrink!
        neg_gen = torch.Generator(device="cpu").manual_seed(4242)

        def _uniform_random_draft(_seq: list[int]) -> torch.Tensor:
            return torch.randn((cfg.vocab_size,), generator=neg_gen, dtype=torch.float32) * 0.05

        neg_horizon = AdaptiveHorizonConfig(
            initial_gamma=4, min_gamma=1, max_gamma=6, ema_alpha=0.35, grow_threshold=0.70, shrink_threshold=0.35
        )
        neg_client = RTX5090DraftClient(
            model,
            host=server.host,
            port=server.port,
            branch_factor=2,
            taper_depth=3,
            max_tree_nodes=32,
            horizon_cfg=neg_horizon,
            draft_logits_override=_uniform_random_draft,
        )
        try:
            neg_client.connect()
            neg_res = neg_client.generate(prompt, max_new_tokens=36, temperature=0.0, seed=99)
        finally:
            neg_client.close()

        assert neg_res.tokens == base_tokens, "Mismatched draft MUST still produce 100.0% exact target tokens!"
        assert neg_res.final_gamma < neg_res.initial_gamma
        assert neg_res.final_gamma == neg_horizon.min_gamma
        assert neg_res.tokens_per_verify_step < 1.5
        assert neg_res.max_round_trip_bytes < ROUND_TRIP_BUDGET_BYTES
    finally:
        server.stop()


def test_project_5090_spark_kimi_lan_speedup_roofline() -> None:
    """Roofline proves >= 3.5x-6x speedup on Kimi-K3.1-Pro 2.94T across 0.3-2.0 ms LAN RTT with < 1 KB/step."""
    proj = project_5090_spark_kimi_lan_speedup()
    assert proj["hardware_profile"]["draft_node"]["peak_bw_gb_s"] == 1792.0
    assert proj["hardware_profile"]["verify_node"]["peak_bw_gb_s"] == 273.0
    assert proj["hardware_profile"]["verify_node"]["unified_ram_gb"] == 128.0
    assert proj["spark_solo"]["memory_bound"] is True

    wt = proj["wire_traffic"]
    assert wt["draft_packet_bytes"] < DRAFT_PACKET_BUDGET_BYTES
    assert wt["verify_packet_bytes"] < VERIFY_PACKET_BUDGET_BYTES
    assert wt["round_trip_bytes"] < ROUND_TRIP_BUDGET_BYTES
    assert wt["under_1kb_per_step"] is True
    assert wt["zero_activations_sent"] is True
    assert wt["wire_reduction_vs_activation_split_x"] > 1000.0

    # Every LAN RTT scenario from 0.3 ms GbE to 2.0 ms Wi-Fi 6E must achieve >= 3.5x wall-clock speedup
    assert len(proj["lan_scenarios"]) == 4
    for sc in proj["lan_scenarios"]:
        assert sc["under_1kb_per_step"] is True
        assert sc["speedup_vs_spark_solo_x"] >= 3.5, f"Scenario {sc['label']} below 3.5x: {sc}"
        assert sc["lan_overhead_pct"] < 5.0

    # High-predictability code/structured span reaches ~6x
    assert proj["high_predictability_speedup_x"] >= 5.5
    assert proj["meets_3p5x_to_6x_target"] is True

    # Honest negative control: mismatched draft yields no fabricated speedup
    neg = proj["mismatched_draft_negative_control"]
    assert neg["tree_depth_gamma"] == 1
    assert neg["speedup_vs_spark_solo_x"] < 1.1

    # Fail-closed parameter validation
    with pytest.raises(ValueError):
        project_5090_spark_kimi_lan_speedup(lan_rtts_ms=(-0.1,))
    with pytest.raises(ValueError):
        project_5090_spark_kimi_lan_speedup(n_tree_nodes=MAX_WIRE_TREE_NODES + 1)
    with pytest.raises(ValueError):
        project_5090_spark_kimi_lan_speedup(alpha_tree=1.5)
    with pytest.raises(ValueError):
        project_5090_spark_kimi_lan_speedup(spark_bw_gb_s=0.0)


def test_benchmark_asymmetric_lan_speculative_split_end_to_end() -> None:
    report = benchmark_asymmetric_lan_speculative_split(num_tokens=48, sampling_trials=1500, seed=2026)
    assert report["greedy_exact_match_rate"] == 1.0
    assert report["tokens_generated"] == 48
    assert report["tokens_per_verify_step"] >= 3.0
    assert report["max_draft_packet_bytes"] < DRAFT_PACKET_BUDGET_BYTES
    assert report["max_verify_packet_bytes"] < VERIFY_PACKET_BUDGET_BYTES
    assert report["max_round_trip_bytes"] < ROUND_TRIP_BUDGET_BYTES
    assert report["zero_activations_transmitted"] is True
    assert report["wire_sampling_tv_distance"] < 0.04

    neg = report["negative_controls"]
    assert neg["crc_corruption_rejected"] is True
    assert neg["version_mismatch_rejected"] is True
    assert neg["mismatched_draft_exact_match_rate"] == 1.0
    assert neg["mismatched_draft_final_gamma"] < neg["mismatched_draft_initial_gamma"]
    assert report["roofline"]["meets_3p5x_to_6x_target"] is True
