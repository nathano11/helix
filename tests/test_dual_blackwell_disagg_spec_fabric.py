"""Wave 38E Proof Tests: `HLX-SYNC v2` Dual-Blackwell Disaggregated Prefill & Lossless Speculative Fabric.

Verifies end-to-end over real localhost TCP sockets (`HLXSyncPeerServer` <-> `HLXSyncPeerClient`):
  1. Lazy `torch`/`triton`/`numpy`/`zstandard` import hygiene in a fresh subprocess + 0 `HELIX_*` tokens.
  2. `HLX-SYNC v2` binary framing (`HLXS\\x38\\x02`), zero-copy view inspection, CRC32 & SHA-256 HMAC
     fail-closed tamper rejection (both unit-level and live over TCP loopback).
  3. `StateTransferPacket` round-trip:
       - Full-scale `48 MiB` BF16 30-layer GatedDeltaNet + Conv1D + L1 KV needles compressed to
         `<= 8 MiB` via `fp8_compact` + zlib with verified `max_abs_err <= 2e-2`.
       - Exact lossless `lossless_bf16` mode (`max_abs_err == 0.0`, bit-exact!) over TCP loopback.
       - `fp8_compact` & `e8_delta` (spatial + temporal checkpoint delta) over TCP loopback.
  4. `SpecTreePacket` exact lossless verification (`<= 1 KB` wire budget even at 64 nodes!):
       - `64/64` bit-exact greedy autoregressive parity over real TCP loopback across high-match,
         partial-match, branching, bidirectional (`Spark -> 5090` & `5090 -> Spark`), and
         100% adversarial draft trees (`0.000000%` IQ loss!).
       - Exact stochastic multi-branch rejection sampling distribution fidelity (`temperature > 0`).
  5. `MediaDispatchPacket` offload of Image/Music/3D specialist jobs to Spark's `24 GiB` media
     headroom with `local_llm_vram_delta_gib == 0.0` and strict headroom overflow rejection.
  6. `FabricRoutingController` online break-even offload (`T >= 8,192` -> Spark, short -> 5090),
     auto `lossless_bf16` on `< 1 ms` high-BW LAN, and `< 1 ms` fail-closed local circuit breaker
     fallback on dead peer, high RTT spike, CRC/HMAC tamper, and Spark `76 C` thermal trip.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import time
import unittest

from qwen_learning.dual_blackwell_disagg_spec_fabric import (
    AuthenticationError,
    CODEC_NONE,
    CODEC_ZLIB,
    DGX_SPARK_NODE_PROFILE,
    DIR_5090_TO_SPARK,
    DIR_SPARK_TO_5090,
    DualBlackwellDisaggSpecFabric,
    FRAME_HEADER_SIZE,
    FabricControllerConfig,
    FabricRoutingController,
    FrameIntegrityError,
    HLXSyncPeerClient,
    HLXSyncPeerServer,
    HLX_SYNC_MAGIC,
    MSG_PING,
    MediaDispatchPacket,
    MediaResultPacket,
    RTX5090_NODE_PROFILE,
    SPEC_TREE_MAX_WIRE_BYTES,
    SpecTreePacket,
    SpecTreeVerifyPacket,
    StateTransferPacket,
    TensorBlob,
    ThermalGuardError,
    WireProtocolError,
    classify_peer_network,
    decode_spec_tree_packet,
    decode_state_transfer_packet,
    encode_spec_tree_packet,
    encode_state_transfer_packet,
    measure_state_transfer_fidelity,
    pack_frame,
    unpack_frame,
    unpack_frame_view,
    verify_spec_tree_lossless,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "dual_blackwell_disagg_spec_fabric.py"
TEST_AUTH_TOKEN = "hlx-sync-v2-dual-blackwell-secret-2026"


def _deterministic_target_logits(prefix_tokens: list[int], vocab_size: int = 32) -> list[float]:
    """Deterministic stateful target model simulating hybrid DeltaNet+Attention logits."""
    seed_bytes = ",".join(str(t) for t in prefix_tokens[-16:]).encode("utf-8")
    digest = hashlib.sha256(seed_bytes).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    logits = [rng.gauss(0.0, 1.5) for _ in range(vocab_size)]
    # Clear deterministic winner with realistic logit margin
    winner = digest[8] % vocab_size
    logits[winner] += 4.25
    return logits


def _argmax(vals: list[float]) -> int:
    best_i = 0
    best_v = vals[0]
    for i in range(1, len(vals)):
        if vals[i] > best_v:
            best_v = vals[i]
            best_i = i
    return best_i


def _build_realistic_deltanet_state_torch(
    *,
    num_layers: int,
    num_heads: int,
    dim_k: int,
    dim_v: int,
    seed: int = 2026,
    add_kv_needles: bool = True,
) -> StateTransferPacket:
    """Synthesize realistic low-rank decaying GatedDeltaNet recurrent states + Conv1D + L1 KV needles."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    deltanet_states: dict[int, torch.Tensor] = {}
    conv_states: dict[int, torch.Tensor] = {}
    l1_kv_needles: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    needle_positions: dict[int, list[int]] = {}

    # Realistic DeltaNet recurrence S = sum_r decay^r * (k_r @ v_r^T) with L2-normalized k
    rank = 12
    decays = torch.tensor([0.85**r for r in range(rank)], dtype=torch.float32)
    for lid in range(num_layers):
        k = torch.randn((1, num_heads, dim_k, rank), generator=gen, dtype=torch.float32)
        k = k / (k.norm(dim=2, keepdim=True) + 1e-6)
        v = torch.randn((1, num_heads, rank, dim_v), generator=gen, dtype=torch.float32) * 0.14
        v = v * decays.view(1, 1, rank, 1)
        state = torch.matmul(k, v).to(torch.bfloat16).contiguous()
        deltanet_states[lid] = state
        conv_states[lid] = (torch.randn((1, num_heads * 4, 4), generator=gen) * 0.08).to(torch.bfloat16)

    if add_kv_needles:
        for kv_layer in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
            k_n = (torch.randn((1, 4, 64, 128), generator=gen) * 0.05).to(torch.bfloat16)
            v_n = (torch.randn((1, 4, 64, 128), generator=gen) * 0.05).to(torch.bfloat16)
            l1_kv_needles[kv_layer] = (k_n, v_n)
            needle_positions[kv_layer] = list(range(100, 164))

    return StateTransferPacket(
        session_id="sess-dual-blackwell-38e",
        step_id=1,
        prefill_tokens=16384,
        kv_len=16384,
        deltanet_states=deltanet_states,
        conv_states=conv_states,
        l1_kv_needles=l1_kv_needles,
        needle_positions=needle_positions,
        compression_mode="fp8_compact",
        codec_backend="zlib",
        max_abs_err_budget=0.015,
    )


class HygieneAndProtocolTests(unittest.TestCase):
    """Hygiene, lazy import, network classification, and binary framing security tests."""

    def test_lazy_imports_zero_eager_ml_modules_in_fresh_subprocess(self) -> None:
        # 1. Standard package import: zero torch/triton/zstandard/transformers
        code_pkg = (
            "import sys; "
            "import qwen_learning.dual_blackwell_disagg_spec_fabric as m; "
            "forbidden = [k for k in ('torch', 'triton', 'zstandard', 'transformers') "
            "if k in sys.modules]; "
            "assert forbidden == [], f'eager imports detected: {forbidden}'; "
            "assert m.HLX_SYNC_MAGIC == b'HLXS\\x38\\x02'; "
            "print('PKG_LAZY_OK')"
        )
        proc1 = subprocess.run(
            [sys.executable, "-c", code_pkg],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("PKG_LAZY_OK", proc1.stdout)

        # 2. Direct module load (bypassing qwen_learning/__init__.py): strictly zero numpy too!
        code_direct = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('hlx_fab', {str(MODULE_PATH)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "sys.modules['hlx_fab'] = mod; "
            "spec.loader.exec_module(mod); "
            "forbidden = [k for k in ('torch', 'triton', 'numpy', 'zstandard', 'transformers') "
            "if k in sys.modules]; "
            "assert forbidden == [], f'direct eager imports detected: {forbidden}'; "
            "print('DIRECT_LAZY_OK')"
        )
        proc2 = subprocess.run(
            [sys.executable, "-c", code_direct],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertIn("DIRECT_LAZY_OK", proc2.stdout)

    def test_strict_lf_and_zero_unregistered_helix_tokens(self) -> None:
        raw = MODULE_PATH.read_bytes()
        self.assertEqual(raw.count(b"\r"), 0, "Module must use strict LF line endings (CR=0)")
        self.assertTrue(raw.endswith(b"\n"))
        text = raw.decode("utf-8")
        self.assertEqual(re.findall(r"HELIX_[A-Z0-9_]+", text), [])

    def test_network_classification_loopback_lan_tailscale(self) -> None:
        self.assertEqual(classify_peer_network("127.0.0.1"), "loopback")
        self.assertEqual(classify_peer_network("localhost"), "loopback")
        self.assertEqual(classify_peer_network("192.168.68.68"), "lan_private")
        self.assertEqual(classify_peer_network("100.88.12.34"), "tailscale_cgnat")
        self.assertEqual(classify_peer_network("8.8.8.8"), "other")

    def test_zero_copy_framing_crc32_and_hmac_tamper_rejection(self) -> None:
        payload = b"hlx-sync-v2-zero-copy-payload-0123456789" * 8
        frame = pack_frame(
            MSG_PING,
            payload,
            auth_token=TEST_AUTH_TOKEN,
            codec=CODEC_ZLIB,
            seq_id=42,
        )
        self.assertTrue(frame.startswith(HLX_SYNC_MAGIC))
        self.assertGreater(len(frame), FRAME_HEADER_SIZE)

        hdr, view = unpack_frame_view(frame, auth_token=TEST_AUTH_TOKEN, expected_msg_type=MSG_PING)
        self.assertIsInstance(view, memoryview)
        self.assertEqual(hdr.seq_id, 42)
        _, decoded_payload = unpack_frame(frame, auth_token=TEST_AUTH_TOKEN, expected_msg_type=MSG_PING)
        self.assertEqual(decoded_payload, payload)

        # 1. Single-bit flip in payload -> CRC32 fail-closed rejection
        tampered_payload = bytearray(frame)
        tampered_payload[-1] ^= 0x01
        with self.assertRaises(FrameIntegrityError):
            unpack_frame(tampered_payload, auth_token=TEST_AUTH_TOKEN)

        # 2. Single-bit flip in HMAC tag -> SHA-256 HMAC authentication rejection
        tampered_hmac = bytearray(frame)
        tampered_hmac[FRAME_HEADER_SIZE - 1] ^= 0x80
        with self.assertRaises(AuthenticationError):
            unpack_frame(tampered_hmac, auth_token=TEST_AUTH_TOKEN)

        # 3. Wrong auth token (valid CRC32, forged/mismatched secret) -> AuthenticationError
        with self.assertRaises(AuthenticationError):
            unpack_frame(frame, auth_token="wrong-secret-token")

        # 4. Bad magic -> WireProtocolError
        bad_magic = bytearray(frame)
        bad_magic[0] = ord("X")
        with self.assertRaises(WireProtocolError):
            unpack_frame(bad_magic, auth_token=TEST_AUTH_TOKEN)

        # 5. Truncated frame -> WireProtocolError
        with self.assertRaises(WireProtocolError):
            unpack_frame(frame[: FRAME_HEADER_SIZE - 5], auth_token=TEST_AUTH_TOKEN)

        # 6. Empty auth token -> AuthenticationError
        with self.assertRaises(AuthenticationError):
            pack_frame(MSG_PING, b"x", auth_token="", codec=CODEC_NONE)


class StateTransferRoundTripTests(unittest.TestCase):
    """Proof tests for `StateTransferPacket` compression, lossless BF16, and TCP loopback."""

    def test_full_48mb_30_layer_deltanet_compresses_to_under_8mb_with_bounded_err(self) -> None:
        # 30 layers x (1, 48, 128, 128) BF16 = 45 MiB + conv1d + L1 KV needle layers (>= 48 MiB!)
        pkt = _build_realistic_deltanet_state_torch(
            num_layers=30,
            num_heads=48,
            dim_k=128,
            dim_v=128,
            seed=3801,
            add_kv_needles=True,
        )
        import torch

        gen = torch.Generator(device="cpu").manual_seed(3802)
        for kv_layer in (3, 7, 11, 15, 19, 23):
            k_big = (torch.randn((1, 8, 128, 128), generator=gen) * 0.04).to(torch.bfloat16)
            v_big = (torch.randn((1, 8, 128, 128), generator=gen) * 0.04).to(torch.bfloat16)
            pkt.l1_kv_needles[kv_layer] = (k_big, v_big)
        pkt.raw_bf16_bytes = pkt.compute_raw_bf16_bytes()

        self.assertGreaterEqual(pkt.raw_bf16_bytes, 48 * 1024 * 1024)

        frame = encode_state_transfer_packet(pkt, auth_token=TEST_AUTH_TOKEN, seq_id=7, compress_level=1)
        wire_mb = len(frame) / (1024.0 * 1024.0)
        self.assertLessEqual(
            len(frame),
            8 * 1024 * 1024,
            f"Expected 48 MiB BF16 DeltaNet state to compress <= 8 MiB, got {wire_mb:.2f} MiB",
        )

        decoded = decode_state_transfer_packet(frame, auth_token=TEST_AUTH_TOKEN, as_torch=True)
        report = measure_state_transfer_fidelity(pkt, decoded, wire_bytes=len(frame))

        self.assertTrue(report.within_fp8_error_bound)
        self.assertLessEqual(report.max_abs_err, 2e-2)
        self.assertGreaterEqual(report.compression_ratio, 6.0)
        self.assertLessEqual(report.projected_48mb_wire_mb, 8.0)
        self.assertGreaterEqual(report.cosine_similarity, 0.94)
        self.assertEqual(decoded.kv_len, 16384)
        self.assertEqual(len(decoded.deltanet_states), 30)

    def test_loopback_tcp_state_transfer_lossless_bf16_and_fp8_and_e8_delta(self) -> None:
        import torch

        pkt_base = _build_realistic_deltanet_state_torch(
            num_layers=4,
            num_heads=16,
            dim_k=128,
            dim_v=128,
            seed=99,
            add_kv_needles=True,
        )

        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN) as server:
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                # 1. Exact lossless BF16 round-trip over real TCP loopback -> 0.0 error!
                pkt_lossless = StateTransferPacket(
                    session_id=pkt_base.session_id,
                    step_id=1,
                    prefill_tokens=8192,
                    kv_len=8192,
                    deltanet_states=pkt_base.deltanet_states,
                    conv_states=pkt_base.conv_states,
                    l1_kv_needles=pkt_base.l1_kv_needles,
                    needle_positions=pkt_base.needle_positions,
                    compression_mode="lossless_bf16",
                    codec_backend="zlib",
                )
                recv_lossless, _elapsed, wire_len = client.send_state_transfer(pkt_lossless, as_torch=True)
                rep_lossless = measure_state_transfer_fidelity(pkt_lossless, recv_lossless, wire_bytes=wire_len)
                self.assertEqual(rep_lossless.max_abs_err, 0.0)
                self.assertTrue(rep_lossless.bit_exact)
                self.assertEqual(recv_lossless.needle_positions, pkt_base.needle_positions)

                # 2. FP8 compact mode over real TCP loopback -> bounded error <= 2e-2 & >= 6x compression!
                recv_fp8, _elapsed_fp8, wire_fp8 = client.send_state_transfer(pkt_base, as_torch=True)
                rep_fp8 = measure_state_transfer_fidelity(pkt_base, recv_fp8, wire_bytes=wire_fp8)
                self.assertTrue(rep_fp8.within_fp8_error_bound)
                self.assertLessEqual(rep_fp8.max_abs_err, 2e-2)
                self.assertGreaterEqual(rep_fp8.compression_ratio, 6.0)

                # 3. E8 temporal delta round-trip (small state perturbation -> ultra-compact!)
                gen = torch.Generator(device="cpu").manual_seed(1234)
                updated_dn = {
                    lid: (t.to(torch.float32) + torch.randn(t.shape, generator=gen) * 0.004).to(torch.bfloat16)
                    for lid, t in pkt_base.deltanet_states.items()
                }
                pkt_delta = StateTransferPacket(
                    session_id=pkt_base.session_id,
                    step_id=2,
                    prefill_tokens=8256,
                    kv_len=8256,
                    deltanet_states=updated_dn,
                    conv_states=pkt_base.conv_states,
                    l1_kv_needles=pkt_base.l1_kv_needles,
                    compression_mode="e8_delta",
                    codec_backend="zlib",
                    max_abs_err_budget=0.015,
                )
                frame_delta = encode_state_transfer_packet(
                    pkt_delta, auth_token=TEST_AUTH_TOKEN, reference_packet=pkt_base
                )
                dec_delta = decode_state_transfer_packet(
                    frame_delta,
                    auth_token=TEST_AUTH_TOKEN,
                    as_torch=True,
                    reference_packet=pkt_base,
                )
                rep_delta = measure_state_transfer_fidelity(pkt_delta, dec_delta, wire_bytes=len(frame_delta))
                self.assertLessEqual(rep_delta.max_abs_err, 2e-2)
                self.assertGreaterEqual(rep_delta.compression_ratio, 10.0)

    def test_pure_python_and_torch_wire_compatibility(self) -> None:
        # Pure-Python nested float tensor encoded -> decoded as TensorBlob AND torch.Tensor
        small_state = [[[0.125, -0.25, 0.0, 0.5], [0.01, -0.02, 0.375, -0.75]]]
        pkt = StateTransferPacket(
            session_id="pure-py-compat",
            step_id=3,
            prefill_tokens=512,
            kv_len=512,
            deltanet_states={0: small_state},
            compression_mode="lossless_bf16",
            codec_backend="zlib",
        )
        frame = encode_state_transfer_packet(pkt, auth_token=TEST_AUTH_TOKEN)
        dec_blob = decode_state_transfer_packet(frame, auth_token=TEST_AUTH_TOKEN, as_torch=False)
        dec_torch = decode_state_transfer_packet(frame, auth_token=TEST_AUTH_TOKEN, as_torch=True)
        self.assertIsInstance(dec_blob.deltanet_states[0], TensorBlob)
        rep = measure_state_transfer_fidelity(pkt, dec_torch, wire_bytes=len(frame))
        self.assertTrue(rep.bit_exact)
        self.assertEqual(rep.max_abs_err, 0.0)

    def test_zstd_backend_and_tree_state_checkpoint_bridge(self) -> None:
        import torch
        from qwen_learning.blackwell_lossless_tree_spec import TreeStateCheckpoint

        gen = torch.Generator(device="cpu").manual_seed(404)
        ckpt = TreeStateCheckpoint(
            deltanet_S={0: (torch.randn((1, 8, 64, 64), generator=gen) * 0.04).to(torch.bfloat16)},
            conv_state={0: (torch.randn((1, 32, 4), generator=gen) * 0.04).to(torch.bfloat16)},
            kv_len=16,
            kv_k={3: (torch.randn((1, 2, 16, 64), generator=gen) * 0.04).to(torch.bfloat16)},
            kv_v={3: (torch.randn((1, 2, 16, 64), generator=gen) * 0.04).to(torch.bfloat16)},
        )
        pkt = StateTransferPacket.from_tree_checkpoint(
            ckpt,
            session_id="ckpt-bridge",
            step_id=5,
            prefill_tokens=16,
            compression_mode="fp8_compact",
            codec_backend="zstd",
        )
        frame = encode_state_transfer_packet(pkt, auth_token=TEST_AUTH_TOKEN, seq_id=5)
        dec = decode_state_transfer_packet(frame, auth_token=TEST_AUTH_TOKEN, as_torch=True)
        rep = measure_state_transfer_fidelity(pkt, dec, wire_bytes=len(frame))
        self.assertTrue(rep.within_fp8_error_bound)
        self.assertLessEqual(rep.max_abs_err, 2e-2)
        self.assertEqual(dec.kv_len, 16)


class SpecTreeLosslessVerificationTests(unittest.TestCase):
    """Proof tests for `SpecTreePacket` <= 1 KB wire budget and 64/64 bit-exact verification."""

    def test_spec_tree_64_node_wire_budget_under_1kb_and_validation(self) -> None:
        # Full 64-node tree must fit strictly <= 1024 bytes including 66B HLX-SYNC v2 header!
        parents = [-1] + [i // 2 for i in range(63)]
        token_ids = [100 + i for i in range(64)]
        logprobs = [0.0] + [-0.35] * 63
        pkt = SpecTreePacket(
            session_id_hash=0x12345678,
            step_id=9,
            past_len=4096,
            parents=parents,
            token_ids=token_ids,
            calibrated_logprobs=logprobs,
            temperature=0.0,
            direction=DIR_SPARK_TO_5090,
        )
        frame = encode_spec_tree_packet(pkt, auth_token=TEST_AUTH_TOKEN, seq_id=9)
        self.assertLessEqual(len(frame), SPEC_TREE_MAX_WIRE_BYTES)
        self.assertEqual(len(frame), FRAME_HEADER_SIZE + 24 + 64 * 8)

        dec = decode_spec_tree_packet(frame, auth_token=TEST_AUTH_TOKEN)
        self.assertEqual(dec.parents, parents)
        self.assertEqual(dec.token_ids, token_ids)
        self.assertEqual(dec.direction, DIR_SPARK_TO_5090)

        # Fail-closed negative controls: cyclic parent, duplicate sibling, oversized 65 nodes, positive logprob
        with self.assertRaises(WireProtocolError):
            SpecTreePacket(
                session_id_hash=1,
                step_id=0,
                past_len=0,
                parents=[-1, 1],  # self-cycle!
                token_ids=[1, 2],
                calibrated_logprobs=[0.0, -0.1],
            )
        with self.assertRaises(WireProtocolError):
            SpecTreePacket(
                session_id_hash=1,
                step_id=0,
                past_len=0,
                parents=[-1, 0, 0],
                token_ids=[1, 5, 5],  # duplicate sibling
                calibrated_logprobs=[0.0, -0.5, -0.5],
            )
        with self.assertRaises(WireProtocolError):
            SpecTreePacket(
                session_id_hash=1,
                step_id=0,
                past_len=0,
                parents=[-1] + list(range(64)),
                token_ids=list(range(65)),  # > 64 nodes
                calibrated_logprobs=[0.0] + [-0.1] * 64,
            )
        with self.assertRaises(WireProtocolError):
            SpecTreePacket(
                session_id_hash=1,
                step_id=0,
                past_len=0,
                parents=[-1, 0],
                token_ids=[1, 2],
                calibrated_logprobs=[0.0, 0.5],  # positive logprob invalid
            )

    def test_loopback_spec_tree_greedy_64_of_64_bit_exact_parity(self) -> None:
        vocab_size = 32
        prompt = [3, 14, 15, 9, 2, 6, 5, 3]
        target_tokens_needed = 64

        # Ground-truth sequential B=1 autoregressive decode (64 tokens)
        gt_prefix = list(prompt)
        gt_generated: list[int] = []
        for _ in range(target_tokens_needed):
            tok = _argmax(_deterministic_target_logits(gt_prefix, vocab_size))
            gt_generated.append(tok)
            gt_prefix.append(tok)

        # Live server verifier reconstructs node prefixes from tree topology and runs exact target logits
        server_state = {"prefix": list(prompt)}

        def handle_spec_tree(pkt: SpecTreePacket) -> SpecTreeVerifyPacket:
            base = server_state["prefix"]
            node_prefixes: list[list[int]] = []
            logits_rows: list[list[float]] = []
            for u in range(pkt.num_nodes):
                if u == 0:
                    pref = list(base)
                else:
                    pref = node_prefixes[pkt.parents[u]] + [int(pkt.token_ids[u])]
                node_prefixes.append(pref)
                logits_rows.append(_deterministic_target_logits(pref, vocab_size))
            res = verify_spec_tree_lossless(pkt, logits_rows)
            server_state["prefix"].extend(res.emitted_tokens)
            return res

        with HLXSyncPeerServer(
            auth_token=TEST_AUTH_TOKEN,
            node_profile=RTX5090_NODE_PROFILE,
            spec_tree_handler=handle_spec_tree,
        ) as server:
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                spec_prefix = list(prompt)
                spec_generated: list[int] = []
                step = 0
                rng = random.Random(2026)

                while len(spec_generated) < target_tokens_needed:
                    # Mix 4 realistic tree regimes: high-match, branching, adversarial garbage, bidirectional
                    regime = step % 4
                    parents = [-1]
                    token_ids = [spec_prefix[-1]]
                    logprobs = [0.0]

                    if regime == 0:
                        # High-agreement 4-deep chain + side branch (Spark -> 5090)
                        sim_pref = list(spec_prefix)
                        cur_p = 0
                        for _d in range(4):
                            t_true = _argmax(_deterministic_target_logits(sim_pref, vocab_size))
                            parents.append(cur_p)
                            token_ids.append(t_true)
                            logprobs.append(-0.08)
                            nxt_p = len(token_ids) - 1
                            # Add decoy sibling under cur_p
                            decoy = (t_true + 1) % vocab_size
                            parents.append(cur_p)
                            token_ids.append(decoy)
                            logprobs.append(-2.5)
                            sim_pref.append(t_true)
                            cur_p = nxt_p
                        direction = DIR_SPARK_TO_5090
                    elif regime == 1:
                        # Partial-match branching tree (correct at depth 1, wrong at depth 2; 5090 -> Spark)
                        t1 = _argmax(_deterministic_target_logits(spec_prefix, vocab_size))
                        parents.extend([0, 0, 1, 1])
                        token_ids.extend([t1, (t1 + 3) % vocab_size, (t1 + 7) % vocab_size, (t1 + 11) % vocab_size])
                        logprobs.extend([-0.2, -1.8, -0.7, -0.9])
                        direction = DIR_5090_TO_SPARK
                    elif regime == 2:
                        # 100% adversarial wrong draft tree -> MUST STILL emit exact target token!
                        t_true = _argmax(_deterministic_target_logits(spec_prefix, vocab_size))
                        wrong1 = (t_true + 1) % vocab_size
                        wrong2 = (t_true + 2) % vocab_size
                        parents.extend([0, 0, 1])
                        token_ids.extend([wrong1, wrong2, (wrong1 + 5) % vocab_size])
                        logprobs.extend([-0.5, -0.8, -0.4])
                        direction = DIR_SPARK_TO_5090
                    else:
                        # Multi-branch random tree (depth 3, 10 nodes)
                        for p_idx in (0, 0, 0, 1, 1, 2, 2, 3, 4):
                            used = {
                                token_ids[u]
                                for u in range(1, len(token_ids))
                                if parents[u] == p_idx
                            }
                            cand = rng.randrange(vocab_size)
                            while cand in used:
                                cand = (cand + 1) % vocab_size
                            parents.append(p_idx)
                            token_ids.append(cand)
                            logprobs.append(-1.1)
                        direction = DIR_5090_TO_SPARK

                    pkt = SpecTreePacket(
                        session_id_hash=0xABCDEF01,
                        step_id=step,
                        past_len=len(spec_prefix),
                        parents=parents,
                        token_ids=token_ids,
                        calibrated_logprobs=logprobs,
                        temperature=0.0,
                        direction=direction,
                    )
                    verify_pkt, _elapsed_s, wire_bytes = client.send_spec_tree(pkt)
                    self.assertLessEqual(wire_bytes, SPEC_TREE_MAX_WIRE_BYTES)
                    self.assertEqual(verify_pkt.sampling_mode, "greedy")
                    self.assertEqual(verify_pkt.new_past_len, len(spec_prefix) + len(verify_pkt.emitted_tokens))

                    spec_prefix.extend(verify_pkt.emitted_tokens)
                    spec_generated.extend(verify_pkt.emitted_tokens)
                    step += 1

        # Exact 64/64 bit-exact match (0.000000% IQ loss!)
        matched = sum(1 for a, b in zip(gt_generated, spec_generated[:64]) if a == b)
        self.assertEqual(matched, 64)
        self.assertEqual(spec_generated[:64], gt_generated)

    def test_stochastic_lossless_rejection_sampling_matches_target_distribution(self) -> None:
        # Skewed target p vs intentionally mismatched draft q_wire over 6-token vocab
        target_logits_row = [2.2, 1.4, 0.8, 0.2, -0.3, -0.9]
        exps = [math.exp(x) for x in target_logits_row]
        s = sum(exps)
        p_true = [e / s for e in exps]

        # Wire draft probabilities deliberately different from p_true!
        q_draft = [0.15, 0.35, 0.10, 0.20, 0.12, 0.08]
        q_logprobs = [math.log(q) for q in q_draft]

        counts = [0] * len(p_true)
        trials = 4000
        rng = random.Random(777)

        for t in range(trials):
            # Draw 2 i.i.d. proposals from q_draft and pack into SpecTreePacket multiset
            draws: list[int] = []
            for _ in range(2):
                u = rng.random()
                c = 0.0
                picked = len(q_draft) - 1
                for idx, qp in enumerate(q_draft):
                    c += qp
                    if u < c:
                        picked = idx
                        break
                draws.append(picked)

            mult: dict[int, int] = {}
            for d in draws:
                mult[d] = mult.get(d, 0) + 1

            parents = [-1]
            token_ids = [0]
            logprobs = [0.0]
            prop_counts = [0]
            for tok, cnt in sorted(mult.items()):
                parents.append(0)
                token_ids.append(tok)
                logprobs.append(q_logprobs[tok])
                prop_counts.append(cnt)

            pkt = SpecTreePacket(
                session_id_hash=99,
                step_id=t,
                past_len=10,
                parents=parents,
                token_ids=token_ids,
                calibrated_logprobs=logprobs,
                proposal_counts=prop_counts,
                temperature=1.0,
                rng_seed=10_000 + t,
            )
            # Target logits matrix has rows for root + children
            logits_mat = [target_logits_row for _ in range(pkt.num_nodes)]
            res = verify_spec_tree_lossless(pkt, logits_mat)
            counts[res.emitted_tokens[0]] += 1

        empirical = [c / float(trials) for c in counts]
        tv_dist = 0.5 * sum(abs(a - b) for a, b in zip(empirical, p_true))
        self.assertLess(tv_dist, 0.03, f"Stochastic rejection TV drift too large: {tv_dist:.4f}")


class MediaOffloadAndAdaptiveControllerTests(unittest.TestCase):
    """Proof tests for Spark 24 GiB media specialist offload and latency/thermal-aware routing."""

    def test_loopback_media_dispatch_to_spark_24gb_headroom_zero_5090_vram_delta(self) -> None:
        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN, node_profile=DGX_SPARK_NODE_PROFILE) as server:
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                fabric = DualBlackwellDisaggSpecFabric(client=client)
                fabric.probe_peer()

                jobs = [
                    MediaDispatchPacket(
                        job_id="img-001",
                        modality="image",
                        specialist_id="hunyuan-image-3.0",
                        prompt="Dual Blackwell fiber optic supercomputer render",
                        params={"width": 1024, "height": 1024, "steps": 28},
                    ),
                    MediaDispatchPacket(
                        job_id="mus-002",
                        modality="music",
                        specialist_id="ace-step-1.5",
                        prompt="Ambient synthwave coding soundtrack",
                        params={"duration_s": 30},
                    ),
                    MediaDispatchPacket(
                        job_id="3d-003",
                        modality="3d",
                        specialist_id="hunyuan3d-2.1",
                        prompt="Isometric mechanical keyboard keycap",
                    ),
                ]
                for job in jobs:
                    res = fabric.offload_media_job(job)
                    self.assertEqual(res.status, "ok")
                    self.assertEqual(res.executed_on, DGX_SPARK_NODE_PROFILE.node_id)
                    self.assertEqual(res.local_llm_vram_delta_gib, 0.0)
                    self.assertEqual(res.spark_media_headroom_gib, 24.0)
                    self.assertGreater(len(res.artifact_bytes), 0)

                # Oversized media job > 24 GiB headroom must NOT overload Spark; falls back cleanly!
                huge_job = MediaDispatchPacket(
                    job_id="huge-004",
                    modality="video",
                    specialist_id="wan2.2-t2v-a14b",
                    prompt="4K 120fps feature film",
                    estimated_vram_gib=25.5,
                )
                huge_res = fabric.offload_media_job(huge_job)
                self.assertEqual(huge_res.status, "local_fallback")
                self.assertEqual(huge_res.executed_on, RTX5090_NODE_PROFILE.node_id)
                self.assertIn("spark_media_headroom_exceeded", huge_res.error_message)

    def test_adaptive_controller_break_even_offload_and_lossless_lan_switch(self) -> None:
        ctrl = FabricRoutingController()
        ctrl.record_rtt(0.6)
        ctrl.record_bandwidth(300 * 1024 * 1024, 1.0)  # 300 MB/s (2.5GbE LAN)
        ctrl.record_thermal(60.0)

        short_dec = ctrl.decide_prefill(1024)
        self.assertEqual(short_dec.target, "local_only")
        self.assertEqual(short_dec.compression_mode, "fp8_compact")

        long_dec = ctrl.decide_prefill(16384)
        self.assertEqual(long_dec.target, "remote_spark")
        self.assertEqual(long_dec.compression_mode, "fp8_compact")
        self.assertLessEqual(long_dec.break_even_tokens, 8192)

        # Upgrade to < 1 ms RTT + 10GbE+ bandwidth -> automatically selects bit-exact lossless_bf16!
        for _ in range(10):
            ctrl.record_rtt(0.35)
            ctrl.record_bandwidth(2400 * 1024 * 1024, 1.0)
        fast_dec = ctrl.decide_prefill(16384)
        self.assertEqual(fast_dec.target, "remote_spark")
        self.assertEqual(fast_dec.compression_mode, "lossless_bf16")


class CircuitBreakerSubMillisecondFallbackTests(unittest.TestCase):
    """Proof tests for `< 1 ms` fail-closed fallback on dead peer, high RTT, 76 C thermal, & CRC/HMAC tamper."""

    def test_dead_peer_trips_breaker_and_falls_back_sub_millisecond(self) -> None:
        def remote_prefill(req) -> StateTransferPacket:
            return StateTransferPacket(
                session_id=req.session_id,
                step_id=req.step_id,
                prefill_tokens=len(req.prompt_tokens),
                kv_len=len(req.prompt_tokens),
                deltanet_states={0: [[0.1, -0.2, 0.3, -0.4]]},
                compression_mode=req.compression_mode,
            )

        def local_prefill(toks, sid) -> StateTransferPacket:
            return StateTransferPacket(
                session_id=sid,
                step_id=0,
                prefill_tokens=len(toks),
                kv_len=len(toks),
                deltanet_states={0: [[0.1, -0.2, 0.3, -0.4]]},
                compression_mode="lossless_bf16",
            )

        server = HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN, prefill_handler=remote_prefill)
        server.start()
        client = HLXSyncPeerClient(
            host="127.0.0.1",
            port=server.port,
            auth_token=TEST_AUTH_TOKEN,
            connect_timeout_s=0.1,
            io_timeout_s=0.2,
        )
        fabric = DualBlackwellDisaggSpecFabric(client=client, local_prefill_fn=local_prefill)
        try:
            # 1. Healthy remote disaggregated prefill succeeds on Spark
            snap = fabric.probe_peer()
            self.assertEqual(snap.circuit_state, "CLOSED")
            long_prompt = [1] * 12_288
            out_ok = fabric.disaggregated_prefill(long_prompt, session_id="live-1")
            self.assertEqual(out_ok.executed_on, DGX_SPARK_NODE_PROFILE.node_id)
            self.assertFalse(out_ok.fallback_triggered)

            # 2. Kill peer server -> immediate fail-closed fallback with zero dropped tokens!
            server.stop()
            out_dead = fabric.disaggregated_prefill(long_prompt, session_id="live-2")
            self.assertEqual(out_dead.executed_on, RTX5090_NODE_PROFILE.node_id)
            self.assertTrue(out_dead.fallback_triggered)
            self.assertEqual(out_dead.state_packet.prefill_tokens, 12_288)
            self.assertEqual(fabric.controller.snapshot().circuit_state, "OPEN")

            # 3. Subsequent calls while breaker OPEN complete fallback routing in < 1.0 ms!
            t0 = time.perf_counter()
            out_fast = fabric.disaggregated_prefill(long_prompt, session_id="live-3")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(out_fast.executed_on, RTX5090_NODE_PROFILE.node_id)
            self.assertTrue(out_fast.fallback_triggered)
            self.assertLess(out_fast.decision.decision_latency_ms, 1.0)
            self.assertLess(elapsed_ms, 1.0)
        finally:
            client.close()
            server.stop()

    def test_high_rtt_spike_trips_breaker_sub_millisecond_fallback(self) -> None:
        cfg = FabricControllerConfig(max_rtt_ms=10.0)
        ctrl = FabricRoutingController(config=cfg)
        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN) as server:
            server.artificial_delay_ms = 25.0  # exceeds max_rtt_ms=10.0
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                fabric = DualBlackwellDisaggSpecFabric(client=client, controller=ctrl)
                snap = fabric.probe_peer()
                self.assertEqual(snap.circuit_state, "OPEN")
                self.assertIn("rtt_spike", snap.trip_reason)
                self.assertEqual(snap.rtt_trips, 1)

                t0 = time.perf_counter()
                out = fabric.disaggregated_prefill([7] * 16_384, session_id="rtt-fb")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(out.executed_on, RTX5090_NODE_PROFILE.node_id)
                self.assertTrue(out.fallback_triggered)
                self.assertLess(out.decision.decision_latency_ms, 1.0)
                self.assertLess(elapsed_ms, 1.0)

    def test_spark_76c_thermal_trip_and_hysteresis_recovery_sub_millisecond_fallback(self) -> None:
        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN) as server:
            server.override_temp_c = 76.0  # > 75.0 C Spark thermal cap!
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                fabric = DualBlackwellDisaggSpecFabric(client=client)

                # Probe detects 76 C -> trips thermal breaker fail-closed
                snap = fabric.probe_peer()
                self.assertEqual(snap.circuit_state, "OPEN")
                self.assertIn("spark_thermal_cap:76.0C>=75.0C", snap.trip_reason)
                self.assertEqual(snap.thermal_trips, 1)

                # Operator cannot force-reset breaker while Spark is still >= 75 C
                with self.assertRaises(ThermalGuardError):
                    fabric.controller.reset_breaker()

                # Fallback completes in < 1.0 ms with zero dropped tokens!
                t0 = time.perf_counter()
                out = fabric.disaggregated_prefill([9] * 16_384, session_id="therm-fb")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(out.executed_on, RTX5090_NODE_PROFILE.node_id)
                self.assertTrue(out.fallback_triggered)
                self.assertLess(out.decision.decision_latency_ms, 1.0)
                self.assertLess(elapsed_ms, 1.0)

                # Still latched at 72 C (above 70 C resume hysteresis)
                server.override_temp_c = 72.0
                snap_warm = fabric.probe_peer()
                self.assertEqual(snap_warm.circuit_state, "OPEN")

                # Cooled to 68 C (<= 70 C resume) -> cleanly closes circuit breaker!
                server.override_temp_c = 68.0
                snap_cool = fabric.probe_peer()
                self.assertEqual(snap_cool.circuit_state, "CLOSED")
                self.assertEqual(snap_cool.trip_reason, "")

    def test_live_tcp_crc32_and_hmac_tamper_rejected_and_trips_breaker(self) -> None:
        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN) as server:
            # 1. Client with wrong HMAC token -> server rejects with ERR_AUTH_HMAC
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token="bad-token") as bad_client:
                raw_bad = pack_frame(MSG_PING, b"", auth_token="bad-token")
                reply_bytes, _ = bad_client.send_raw_frame(raw_bad)
                # Server signs error frame with server's true key; verify server recorded rejection
                self.assertGreater(len(reply_bytes), FRAME_HEADER_SIZE)
                self.assertEqual(server.auth_rejections, 1)

            # 2. Client sends CRC32-corrupted frame over raw TCP -> server rejects & records crc_rejection
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as good_client:
                corrupt = bytearray(pack_frame(MSG_PING, b"hello", auth_token=TEST_AUTH_TOKEN))
                corrupt[-1] ^= 0x55
                reply_bytes, _ = good_client.send_raw_frame(bytes(corrupt))
                with self.assertRaises(FrameIntegrityError):
                    good_client._raise_if_error_frame(reply_bytes)
                self.assertEqual(server.crc_rejections, 1)

                # 3. Corrupted server response -> fabric trips breaker immediately & falls back locally!
                server.corrupt_next_response_byte = True
                fabric = DualBlackwellDisaggSpecFabric(client=good_client)
                out = fabric.disaggregated_prefill([4] * 16_384, session_id="tamper-fb")
                self.assertEqual(out.executed_on, RTX5090_NODE_PROFILE.node_id)
                self.assertTrue(out.fallback_triggered)
                self.assertIn("auth_crc", out.fallback_reason)
                snap = fabric.controller.snapshot()
                self.assertEqual(snap.circuit_state, "OPEN")
                self.assertEqual(snap.auth_crc_failures, 1)

                # Verify telemetry dictionary is strictly JSON-serializable
                tel = fabric.telemetry()
                self.assertEqual(tel["protocol"], "HLX-SYNC v2")
                self.assertEqual(tel["link"]["circuit_state"], "OPEN")
                self.assertLess(tel["counters"]["max_fallback_decision_ms"], 1.0)

    def test_spec_tree_local_fallback_preserves_zero_iq_loss_under_76c_thermal_trip(self) -> None:
        vocab_size = 16
        prompt = [1, 2, 3, 4]
        logits_0 = _deterministic_target_logits(prompt, vocab_size)
        true_tok = _argmax(logits_0)
        wrong_tok = (true_tok + 1) % vocab_size
        logits_1 = _deterministic_target_logits(prompt + [wrong_tok], vocab_size)

        pkt = SpecTreePacket(
            session_id_hash=55,
            step_id=1,
            past_len=len(prompt),
            parents=[-1, 0],
            token_ids=[prompt[-1], wrong_tok],
            calibrated_logprobs=[0.0, -0.5],
            temperature=0.0,
        )

        with HLXSyncPeerServer(auth_token=TEST_AUTH_TOKEN) as server:
            server.override_temp_c = 76.0
            with HLXSyncPeerClient(host="127.0.0.1", port=server.port, auth_token=TEST_AUTH_TOKEN) as client:
                fabric = DualBlackwellDisaggSpecFabric(client=client)
                fabric.probe_peer()
                self.assertEqual(fabric.controller.snapshot().circuit_state, "OPEN")

                t0 = time.perf_counter()
                out = fabric.speculative_tree_step(pkt, local_target_logits=[logits_0, logits_1])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertTrue(out.fallback_triggered)
                self.assertEqual(out.executed_on, RTX5090_NODE_PROFILE.node_id)
                self.assertEqual(out.verify_packet.emitted_tokens, [true_tok])
                self.assertLess(out.decision.decision_latency_ms, 1.0)
                self.assertLess(elapsed_ms, 1.0)


if __name__ == "__main__":
    unittest.main()
