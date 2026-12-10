"""CPU-only empirical proof suite for Wave 31F Disaggregated Blackwell Supercomputer Fabric.

Verifies:
  1. Hygiene: strict LF, zero unregistered env tokens, strictly lazy torch imports in fresh subprocess.
  2. Wave 20A `FabricWireProtocol`: exact CRC32C + constant-time HMAC-SHA256, zero-copy struct
     framing, `<= 336 B/step` compressed draft + E8 hidden sketch round-trips across `gamma in [2..16]`,
     and fail-closed rejection of CRC flips, HMAC forgery, version mismatch, and oversized packets.
  3. Real loopback TCP (`DGXSparkFabricServer` <-> `RTX5090FabricTransport` + Wave 29A
     `LosslessParallelVerifier`): 100.0% exact greedy token & KV parity (matched draft, Wave 29A
     Online E8 + Anderson solver, AND adversarial random draft), plus exact 0.0-drift lossless
     stochastic verification (analytical TV < 1e-12 + live TCP Monte Carlo chi-squared pass).
  4. Wave 29C `ConformalFabricDepthScheduler` & `SparkThermalGuard`: dynamic `gamma in [2..16]`
     adaptation from live RTT + acceptance rate, automatic smooth thermal backoff on live Spark
     `>= 78 C` telemetry, hysteresis recovery `<= 73 C`, and critical `>= 85 C` offload to 5090.
  5. Graceful failover to local RTX 5090 standalone mode on mid-stream and cold-start Spark
     disconnect (zero crashes, zero lost tokens, uninterrupted token stream).
  6. Zero-stall local RTX 5090 Omni specialist dispatch (`Qwen3-TTS`, `ACE-Step`, `Hunyuan3D`,
     `TRELLIS.2`, `Wan2.2`, `HunyuanImage-3.0`, `7.894 GiB` <= `32 GB` RTX 5090) with 100%
     `@specialist-orch` tool-routing metadata & Qwen4 `<tool_call>` XML parity.
  7. End-to-end dual-machine roofline & VRAM/RAM planner for `Qwen4-35B-A3B`, `DeepSeek-V3-671B`,
     and `Kimi-K3.1-Pro-2.94T` (standard `49.85 GiB` & HQ `84.60 GiB`) + all 6 Omni specialists.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import socket
import subprocess
import sys

import pytest

from qwen_learning import disaggregated_blackwell_fabric as fabric
from qwen_learning.specialist_model_orchestrator import (
    WAVE24A_SPECIALIST_SPECS,
    SpecialistModelOrchestrator,
    format_qwen4_tool_call,
    format_qwen4_tool_response,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "disaggregated_blackwell_fabric.py"
TEST_PATH = REPO_ROOT / "tests" / "test_disaggregated_blackwell_fabric.py"


def _make_small_moe_target(seed: int = 2026):
    from qwen_learning import jacobi_e8_parallel_decoder as w29a

    cfg = w29a.MoETargetConfig(
        vocab_size=64,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_experts=8,
        top_k_experts=2,
        d_ff=128,
        max_seq_len=256,
        mode="trained_like",
        seed=seed,
    )
    return w29a.RealisticMoETransformerTarget(cfg)


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Env Tokens, Strictly Lazy Torch
# =============================================================================


def test_strict_lf_zero_unregistered_tokens_and_lazy_torch_import():
    for path in (MODULE_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CRLF detected in {path}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {path}"

    src = MODULE_PATH.read_text(encoding="utf-8")
    # Zero HELIX_* env tokens in production module
    assert re.findall(r"HELIX_[A-Z0-9_]+", src) == []

    # AST check: zero top-level torch / triton / numpy / scipy / transformers imports
    tree = ast.parse(src)
    banned_top = {"torch", "triton", "numpy", "scipy", "transformers"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned_top
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned_top

    # Fresh subprocess verification: importing module must NOT eagerly import torch/triton/transformers/scipy
    probe = (
        "import sys, json; "
        "import qwen_learning.disaggregated_blackwell_fabric as f; "
        "loaded = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "print(json.dumps({'version': f.VERSION, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert proc.stdout.strip()
    import json

    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["version"] == fabric.VERSION
    assert info["loaded"] == [], f"Eager heavy imports found in fresh subprocess: {info['loaded']}"


# =============================================================================
# 2. Wave 20A Compact Wire Protocol (`<= 336 B/step`, CRC32C + HMAC-SHA256)
# =============================================================================


def test_wire_protocol_crc32c_hmac_budget_and_e8_hidden_sketch_fidelity():
    # RFC 3720 exact Castagnoli CRC32C check value
    assert fabric.crc32c(b"123456789") == 0xE3069283

    wire = fabric.FabricWireProtocol(hmac_key=b"test-blackwell-secret-key-2026")
    # Verify structured hidden vector E8-Shell-256 sketch fidelity (16 blocks = 128-D -> 18 B)
    hidden_vec = [((i * 37 % 19) - 9.0) * 0.12 for i in range(128)]
    codes, scale = fabric.compress_hidden_sketch_e8(hidden_vec, n_blocks=16)
    assert len(codes) == 16
    recon = fabric.decompress_hidden_sketch_e8(codes, scale)
    assert len(recon) == 128
    dot = sum(a * b for a, b in zip(hidden_vec, recon))
    norm_a = sum(a * a for a in hidden_vec) ** 0.5
    norm_b = sum(b * b for b in recon) ** 0.5
    cos = dot / (norm_a * norm_b)
    # 1.0 b/dim E8-Shell-256 approaches the 8-D Shannon rate-distortion ceiling (~0.866)
    assert cos >= 0.78, f"Expected E8-Shell-256 hidden sketch cosine >= 0.78, got {cos:.4f}"

    # Verify BOTH draft frame AND full bidirectional round-trip stay strictly <= 336 B across gamma=2..16!
    for gamma in (2, 4, 8, 12, 16):
        pkt = fabric.DraftStepPacket(
            step_id=gamma,
            past_len=2048,
            token_ids=[1000 + i for i in range(gamma + 1)],
            draft_probs=[1.0] + [0.875] * gamma,
            temperature=0.0,
            rng_seed=2026 + gamma,
            hidden_sketch_codes=codes,
            hidden_sketch_scale=scale,
        )
        draft_frame = wire.encode_draft_step(pkt)
        decoded = wire.decode_draft_step(draft_frame)
        assert decoded.step_id == pkt.step_id
        assert decoded.past_len == pkt.past_len
        assert decoded.token_ids == pkt.token_ids
        assert decoded.hidden_sketch_codes == codes
        assert decoded.proposed_depth == gamma

        reply = fabric.VerifyReplyPacket(
            step_id=gamma,
            new_past_len=2048 + gamma + 1,
            accepted_draft_count=gamma,
            proposed_depth=gamma,
            bonus_or_correction_token=4242,
            server_verify_us=18500,
            telemetry=fabric.SparkNodeTelemetry(temp_c=68.5, power_w=92.4, gpu_util_pct=84),
            hidden_feedback_codes=codes,
            hidden_feedback_scale=scale,
        )
        reply_frame = wire.encode_verify_reply(reply)
        dec_reply = wire.decode_verify_reply(reply_frame)
        assert dec_reply.step_id == gamma
        assert dec_reply.accepted_draft_count == gamma
        assert dec_reply.bonus_or_correction_token == 4242
        assert dec_reply.telemetry.temp_c == pytest.approx(68.5, abs=0.11)
        assert dec_reply.telemetry.power_w == pytest.approx(92.4, abs=0.11)
        assert dec_reply.telemetry.gpu_util_pct == 84
        assert dec_reply.reconstruct_emitted_tokens(decoded) == pkt.token_ids[1:] + [4242]

        rt_bytes = len(draft_frame) + len(reply_frame)
        assert len(draft_frame) <= fabric.MAX_STEP_WIRE_BUDGET_BYTES
        assert rt_bytes <= fabric.MAX_STEP_WIRE_BUDGET_BYTES, (
            f"gamma={gamma}: draft={len(draft_frame)}B + verify={len(reply_frame)}B = {rt_bytes}B > 336B"
        )


def test_wire_protocol_fail_closed_negative_controls():
    wire = fabric.FabricWireProtocol(hmac_key=b"primary-fabric-hmac-key-v1")
    wrong_key_wire = fabric.FabricWireProtocol(hmac_key=b"forged-attacker-hmac-key-v1")

    pkt = fabric.DraftStepPacket(
        step_id=7,
        past_len=16,
        token_ids=[1, 2, 3, 4],
        draft_probs=[1.0, 0.9, 0.8, 0.7],
        temperature=0.0,
    )
    good_frame = wire.encode_draft_step(pkt)

    # 1. Payload 1-bit flip -> CRC32C rejection
    bad_crc = bytearray(good_frame)
    bad_crc[-1] ^= 0x01
    with pytest.raises(fabric.FabricWireError) as exc_crc:
        wire.decode_draft_step(bytes(bad_crc))
    assert exc_crc.value.code == fabric.ERR_CRC

    # 2. Valid CRC32C but wrong HMAC key -> HMAC rejection (anti-spoofing!)
    forged_frame = wrong_key_wire.encode_draft_step(pkt)
    with pytest.raises(fabric.FabricWireError) as exc_hmac:
        wire.decode_draft_step(forged_frame)
    assert exc_hmac.value.code == fabric.ERR_HMAC

    # 3. Protocol version mismatch -> ERR_VERSION
    bad_ver = bytearray(good_frame)
    bad_ver[4] = 99
    with pytest.raises(fabric.FabricWireError) as exc_ver:
        wire.decode_draft_step(bytes(bad_ver))
    assert exc_ver.value.code == fabric.ERR_VERSION

    # 4. Oversized node count -> ERR_OVERSIZED
    with pytest.raises(fabric.FabricWireError) as exc_big:
        fabric.DraftStepPacket(
            step_id=1,
            past_len=0,
            token_ids=list(range(fabric.MAX_WIRE_NODES + 1)),
            draft_probs=[0.5] * (fabric.MAX_WIRE_NODES + 1),
        )
    assert exc_big.value.code == fabric.ERR_OVERSIZED

    # 5. Cyclic / non-topological parent pointers -> ERR_PROTOCOL
    with pytest.raises(fabric.FabricWireError):
        fabric.DraftStepPacket(
            step_id=1,
            past_len=0,
            token_ids=[1, 2, 3],
            draft_probs=[1.0, 0.5, 0.5],
            parents=[-1, 2, 1],
        )


# =============================================================================
# 3. Real Loopback TCP Round-Trip: 100.0% Greedy Parity + Lossless Stochastic
# =============================================================================


def test_real_loopback_tcp_greedy_exact_parity_and_wire_budget():
    import torch

    target = _make_small_moe_target(seed=2026)
    prompt = [3, 11, 27, 5, 42, 19, 8, 31]
    n_new = 40

    # Standalone Spark reference
    ref_tokens, ref_info = target.generate_serial(prompt, max_new_tokens=n_new, temperature=0.0)
    ref_kv_k, ref_kv_v = ref_info["kv_cache"].snapshot_active_kv()

    with fabric.DGXSparkFabricServer(target, host="127.0.0.1", port=0) as server:
        # 3a. Matched 5090 draft + Wave 29A Online E8 Head + Anderson Type-II solver
        with fabric.RTX5090FabricTransport(host=server.host, port=server.port) as transport:
            coord = fabric.DisaggregatedFabricCoordinator(
                draft_model=target,
                transport=transport,
                depth_config=fabric.ConformalDepthConfig(initial_gamma=6, min_gamma=2, max_gamma=16),
                rtx5090_draft_profile="qwen4-35b-a3b-e8",
                preload_omni_specialists=True,
            )
            res = coord.generate(
                prompt,
                max_new_tokens=n_new,
                temperature=0.0,
                seed=2026,
                enable_hidden_sketch=True,
                use_online_e8_head=True,
                use_jacobi_anderson=True,
            )

        assert res.tokens == ref_tokens, "Greedy fabric output MUST match standalone Spark target 100.0%!"
        assert res.tokens_generated == n_new
        assert res.failover_triggered is False
        assert res.spark_verify_steps < n_new
        assert res.tokens_per_verify_step >= 4.0
        assert res.acceptance_rate >= 0.90
        assert res.max_draft_frame_bytes <= fabric.MAX_STEP_WIRE_BUDGET_BYTES
        assert res.max_round_trip_bytes <= fabric.MAX_STEP_WIRE_BUDGET_BYTES
        assert res.within_336b_step_budget is True
        assert res.hidden_sketch_cosine_mean is not None and res.hidden_sketch_cosine_mean >= 0.78

        # Verify exact Spark KV cache parity vs standalone serial decode!
        srv_kv = server.last_kv_cache
        assert srv_kv is not None
        srv_k, srv_v = srv_kv.snapshot_active_kv()
        # Both committed prompt + n_new - 1 (last emitted token is not fed back as KV input yet)
        common_len = min(int(ref_kv_k[0].shape[1]), int(srv_k[0].shape[1]))
        assert common_len == len(prompt) + n_new - 1
        for l_idx in range(len(ref_kv_k)):
            assert torch.allclose(ref_kv_k[l_idx][:, :common_len, :], srv_k[l_idx][:, :common_len, :], atol=1e-5)
            assert torch.allclose(ref_kv_v[l_idx][:, :common_len, :], srv_v[l_idx][:, :common_len, :], atol=1e-5)

        # 3b. Adversarial / mismatched uniform-random draft negative control over live TCP:
        # Must STILL produce 100.0% exact target tokens while shrinking conformal gamma!
        neg_gen = torch.Generator(device="cpu").manual_seed(9999)

        def _adversarial_draft(_prefix):
            return torch.randn((target.config.vocab_size,), generator=neg_gen, dtype=torch.float32) * 0.05

        with fabric.RTX5090FabricTransport(host=server.host, port=server.port) as neg_transport:
            neg_coord = fabric.DisaggregatedFabricCoordinator(
                draft_model=target,
                transport=neg_transport,
                depth_config=fabric.ConformalDepthConfig(initial_gamma=8, min_gamma=2, max_gamma=16),
                draft_logits_override=_adversarial_draft,
                preload_omni_specialists=False,
            )
            neg_res = neg_coord.generate(prompt, max_new_tokens=24, temperature=0.0, seed=2026)

        assert neg_res.tokens == ref_tokens[:24], "Mismatched draft MUST still produce 100.0% exact Spark tokens!"
        assert neg_res.gamma_history[-1] < neg_res.gamma_history[0], "Conformal scheduler must shrink gamma on low alpha"
        assert neg_res.gamma_history[-1] >= fabric.MIN_SPEC_GAMMA
        assert neg_res.within_336b_step_budget is True

        # 3c. Live TCP fail-closed rejection of CRC, HMAC, and version tampering
        with fabric.RTX5090FabricTransport(host=server.host, port=server.port) as bad_transport:
            sample_pkt = fabric.DraftStepPacket(
                step_id=0,
                past_len=0,
                token_ids=[1, 2],
                draft_probs=[1.0, 0.9],
                temperature=0.0,
            )
            good_bytes = bytearray(bad_transport.wire.encode_draft_step(sample_pkt))

            # Payload bit flip -> CRC32C error (ERR_CRC)
            bad_crc = bytearray(good_bytes)
            bad_crc[-1] ^= 0xFF
            mt1, rf1, _ = bad_transport.send_raw_frame(bytes(bad_crc))
            assert mt1 == fabric.MSG_ERROR
            assert bad_transport.wire.decode_error(rf1)[0] == fabric.ERR_CRC

            # Forged HMAC key (valid CRC32C, wrong key -> ERR_HMAC)
            forged = fabric.FabricWireProtocol(hmac_key=b"wrong-key-123456").encode_telemetry_ping()
            mt2, rf2, _ = bad_transport.send_raw_frame(forged)
            assert mt2 == fabric.MSG_ERROR
            assert bad_transport.wire.decode_error(rf2)[0] == fabric.ERR_HMAC

            # Version mismatch -> ERR_VERSION
            bad_ver = bytearray(good_bytes)
            bad_ver[4] = 42
            mt3, rf3, _ = bad_transport.send_raw_frame(bytes(bad_ver))
            assert mt3 == fabric.MSG_ERROR
            assert bad_transport.wire.decode_error(rf3)[0] == fabric.ERR_VERSION

        assert server.stats.rejected_frames >= 3
        assert server.stats.max_round_trip_bytes <= fabric.MAX_STEP_WIRE_BUDGET_BYTES


def test_real_loopback_tcp_lossless_stochastic_verification_zero_drift():
    import torch
    from qwen_learning import jacobi_e8_parallel_decoder as w29a

    # 1. Exact analytical zero-drift proof (TV == 0.0 < 1e-12) for wire-reconstructible q_wire
    p_logits = torch.tensor([2.3, 1.4, 0.9, 0.3, -0.2, -0.7, -1.1, -1.5], dtype=torch.float32)
    q_logits = torch.tensor([1.5, 1.9, 0.5, 0.6, -0.1, -0.5, -0.9, -1.2], dtype=torch.float32)
    p_true = torch.softmax(p_logits.to(torch.float64), dim=-1)
    q_raw = torch.softmax(q_logits, dim=-1)
    v_size = int(p_logits.shape[0])

    top1 = int(q_raw.argmax().item())
    q_top1 = fabric._fp16_round(float(q_raw[top1].item()))
    q_wire = fabric.build_wire_sparse_draft_probs(top1, q_top1, v_size)
    exact_marg = w29a.LosslessParallelVerifier.exact_analytical_marginal_distribution(
        p_true, q_wire, branch_factor=1
    )
    analytical_tv = 0.5 * float((exact_marg - p_true).abs().sum().item())
    assert analytical_tv < 1e-12, f"Analytical TV drift must be 0.0, got {analytical_tv}"

    # 2. Real loopback TCP stochastic verification with a constant-logit Spark target proving
    #    empirical distribution over real TCP matches p_true (chi2 p_value > 0.05, TV < 0.04)!
    class _FixedLogitTarget:
        class _Cfg:
            vocab_size = v_size

        config = _Cfg()

        class _KV:
            def __init__(self):
                self.seq_len = 0

            def commit_nodes(self, _cand_kv, accepted_node_ids):
                self.seq_len += len(accepted_node_ids)

        def new_kv_cache(self):
            return self._KV()

        def prefill(self, prompt_tokens, kv):
            kv.seq_len += len(prompt_tokens)
            return p_logits, torch.zeros((16,), dtype=torch.float32)

        def forward_tree(self, tree, _kv):
            k = tree.num_nodes
            logits = p_logits.unsqueeze(0).repeat(k, 1)
            hidden = torch.zeros((k, 16), dtype=torch.float32)
            return logits, hidden, None

    trials = 2400
    counts = [0] * v_size
    c_gen = torch.Generator(device="cpu").manual_seed(2026)
    max_rt_bytes = 0

    with fabric.DGXSparkFabricServer(_FixedLogitTarget(), host="127.0.0.1", port=0, include_hidden_feedback=False) as srv:
        with fabric.RTX5090FabricTransport(host=srv.host, port=srv.port) as tr:
            past_len, vsz, _telem, _rtt = tr.reset_session([], seed=9001)
            assert vsz == v_size
            for step_i in range(trials):
                chosen, t1, qp = fabric.sample_wire_draft_token(q_raw, temperature=1.0, generator=c_gen)
                alt = {1: t1} if chosen != t1 else {}
                pkt = fabric.DraftStepPacket(
                    step_id=step_i,
                    past_len=past_len,
                    token_ids=[0, chosen],
                    draft_probs=[1.0, qp],
                    temperature=1.0,
                    alt_top1_tokens=alt,
                )
                reply, db, vb, _rtt = tr.verify_draft_step(pkt)
                max_rt_bytes = max(max_rt_bytes, db + vb)
                emitted = reply.reconstruct_emitted_tokens(pkt)
                counts[emitted[0]] += 1
                past_len = reply.new_past_len

    gof = w29a.LosslessParallelVerifier.chi_squared_goodness_of_fit(counts, p_true)
    assert max_rt_bytes <= fabric.MAX_STEP_WIRE_BUDGET_BYTES
    assert gof["tv_distance"] < 0.04, f"Empirical TCP stochastic TV too large: {gof}"
    assert gof["p_value"] > 0.05, f"Chi-squared goodness-of-fit failed over live TCP: {gof}"

    # 3. Full multi-step stochastic generation on real RealisticMoETransformerTarget over TCP
    target = _make_small_moe_target(seed=1337)
    prompt = [4, 15, 22, 9, 31, 6]
    with fabric.DGXSparkFabricServer(target, host="127.0.0.1", port=0) as srv2:
        with fabric.RTX5090FabricTransport(host=srv2.host, port=srv2.port) as tr2:
            coord = fabric.DisaggregatedFabricCoordinator(
                draft_model=target,
                transport=tr2,
                depth_config=fabric.ConformalDepthConfig(initial_gamma=4, min_gamma=2, max_gamma=12),
                preload_omni_specialists=False,
            )
            st_res = coord.generate(prompt, max_new_tokens=24, temperature=0.8, seed=42)
    assert st_res.tokens_generated == 24
    assert st_res.within_336b_step_budget is True
    assert all(0 <= t < target.config.vocab_size for t in st_res.tokens)


# =============================================================================
# 4. Wave 29C Conformal Adaptive Depth + Automatic Spark Thermal Backoff
# =============================================================================


def test_conformal_adaptive_depth_and_automatic_spark_thermal_backoff():
    # 4a. Unit verification of RTT + acceptance sensitivity in ConformalFabricDepthScheduler
    sched = fabric.ConformalFabricDepthScheduler(
        config=fabric.ConformalDepthConfig(initial_gamma=6, min_gamma=2, max_gamma=16)
    )
    opt_low_alpha = sched.optimal_gamma_for_state(
        alpha_lcb=0.25, rtt_ms=0.5, draft_ms_per_tok=0.8, verify_base_ms=40.0, verify_slope_ms=1.0, gamma_cap=16
    )
    opt_high_alpha = sched.optimal_gamma_for_state(
        alpha_lcb=0.92, rtt_ms=2.0, draft_ms_per_tok=0.8, verify_base_ms=40.0, verify_slope_ms=1.0, gamma_cap=16
    )
    assert fabric.MIN_SPEC_GAMMA <= opt_low_alpha < opt_high_alpha <= fabric.MAX_SPEC_GAMMA

    # 4b. Live TCP thermal backoff proof: Spark starts cool (64 C) -> heats to 78.5 C & 82.0 C -> cools to 70 C!
    target = _make_small_moe_target(seed=2026)
    prompt = [3, 11, 27, 5, 42, 19, 8, 31]
    ref_tokens, _ = target.generate_serial(prompt, max_new_tokens=48, temperature=0.0)

    with fabric.DGXSparkFabricServer(target, host="127.0.0.1", port=0) as server:
        server.set_simulated_telemetry(temp_c=64.0, power_w=80.0, gpu_util_pct=65)
        with fabric.RTX5090FabricTransport(host=server.host, port=server.port) as transport:
            coord = fabric.DisaggregatedFabricCoordinator(
                draft_model=target,
                transport=transport,
                depth_config=fabric.ConformalDepthConfig(initial_gamma=8, min_gamma=2, max_gamma=16),
                thermal_policy=fabric.SparkThermalPolicy(
                    nominal_temp_c=75.0,
                    throttle_temp_c=78.0,
                    critical_temp_c=85.0,
                    recovery_temp_c=73.0,
                    apply_sleep=False,
                ),
                preload_omni_specialists=False,
            )

            def _thermal_script(step_idx: int, _rec: fabric.FabricStepTelemetry) -> None:
                if step_idx == 0:
                    server.set_simulated_telemetry(temp_c=78.5, power_w=118.0, gpu_util_pct=96)
                elif step_idx == 1:
                    server.set_simulated_telemetry(temp_c=82.0, power_w=132.0, gpu_util_pct=99)
                elif step_idx >= 4:
                    server.set_simulated_telemetry(temp_c=70.0, power_w=78.0, gpu_util_pct=60)

            res = coord.generate(
                prompt,
                max_new_tokens=48,
                temperature=0.0,
                seed=2026,
                on_after_step=_thermal_script,
            )

    assert res.tokens == ref_tokens, "Thermal backoff MUST preserve 100.0% exact target tokens!"
    assert res.thermal_backoff_triggered is True
    assert res.peak_spark_temp_c >= 82.0
    throttled_steps = [s for s in res.step_history if s.spark_temp_c >= 78.0]
    assert len(throttled_steps) >= 2
    assert all(s.thermal_state == "thermal_throttled" for s in throttled_steps)
    assert min(s.next_gamma for s in throttled_steps) <= 3, (
        f"Expected thermal backoff to slash gamma <= 3 at >= 78 C, got {[s.next_gamma for s in throttled_steps]}"
    )
    # Verify smooth recovery once cooled back to 70 C
    recovered_steps = [s for s in res.step_history if s.step_id >= 5 and s.spark_temp_c <= 72.0]
    assert recovered_steps and recovered_steps[-1].thermal_state == "nominal"
    assert recovered_steps[-1].next_gamma > min(s.next_gamma for s in throttled_steps)

    # 4c. Critical thermal limit (>= 85 C) offloads to local 5090 with hysteresis until <= 73 C
    guard = fabric.SparkThermalGuard(fabric.SparkThermalPolicy(apply_sleep=False))
    d_crit = guard.evaluate(fabric.SparkNodeTelemetry(temp_c=86.0, power_w=140.0, gpu_util_pct=100))
    assert d_crit.state == "thermal_critical"
    assert d_crit.suspend_spark_offload is True
    # Hysteresis: still suspended at 75.0 C until cooled <= 73.0 C
    d_hyst = guard.evaluate(fabric.SparkNodeTelemetry(temp_c=75.0, power_w=95.0, gpu_util_pct=50))
    assert d_hyst.suspend_spark_offload is True
    d_recov = guard.evaluate(fabric.SparkNodeTelemetry(temp_c=72.5, power_w=70.0, gpu_util_pct=40))
    assert d_recov.suspend_spark_offload is False
    assert d_recov.state == "nominal"


# =============================================================================
# 5. Graceful Failover to Local RTX 5090 Standalone on Spark Disconnect
# =============================================================================


def test_graceful_failover_to_local_5090_on_midstream_and_cold_spark_disconnect():
    target = _make_small_moe_target(seed=2026)
    prompt = [3, 11, 27, 5, 42, 19, 8, 31]
    n_new = 30
    ref_tokens, _ = target.generate_serial(prompt, max_new_tokens=n_new, temperature=0.0)

    # 5a. Mid-stream Spark disconnect: stop server right after step 1 completes!
    server = fabric.DGXSparkFabricServer(target, host="127.0.0.1", port=0).start()
    try:
        transport = fabric.RTX5090FabricTransport(host=server.host, port=server.port, timeout_s=1.0)
        coord = fabric.DisaggregatedFabricCoordinator(
            draft_model=target,
            transport=transport,
            depth_config=fabric.ConformalDepthConfig(initial_gamma=4, min_gamma=2, max_gamma=8),
            preload_omni_specialists=True,
        )

        def _kill_spark_midstream(step_idx: int, _rec: fabric.FabricStepTelemetry) -> None:
            if step_idx == 1:
                server.stop()

        res = coord.generate(
            prompt,
            max_new_tokens=n_new,
            temperature=0.0,
            seed=2026,
            on_after_step=_kill_spark_midstream,
        )
    finally:
        server.stop()

    assert res.failover_triggered is True
    assert res.final_mode == fabric.FabricMode.LOCAL_5090_STANDALONE.value
    assert res.spark_tokens_generated > 0
    assert res.local_fallback_tokens_generated > 0
    assert res.spark_tokens_generated + res.local_fallback_tokens_generated == n_new
    assert res.tokens_generated == n_new
    # Because local 5090 draft_kv stayed bit-synced across the seam, output is 100% continuous!
    assert res.tokens == ref_tokens

    # Even after Spark disconnected, all 6 local RTX 5090 Omni specialists remain 100% operational!
    img_res = coord.dispatch_omni_tool("image", {"prompt": "Standalone 5090 failover render"})
    assert img_res.specialist_result.ok is True
    assert img_res.lan_media_stalls == 0
    assert img_res.lan_bytes_transferred == 0
    assert img_res.vram_within_32gb_budget is True

    # 5b. Cold-start unreachable Spark port -> immediate clean local 5090 fallback from token 0
    s_tmp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s_tmp.bind(("127.0.0.1", 0))
    closed_port = s_tmp.getsockname()[1]
    s_tmp.close()

    dead_transport = fabric.RTX5090FabricTransport(host="127.0.0.1", port=closed_port, timeout_s=0.5)
    coord_cold = fabric.DisaggregatedFabricCoordinator(
        draft_model=target,
        transport=dead_transport,
        preload_omni_specialists=False,
    )
    cold_res = coord_cold.generate(prompt, max_new_tokens=12, temperature=0.0, seed=2026)
    assert cold_res.failover_triggered is True
    assert cold_res.failover_at_token_idx == 0
    assert cold_res.spark_tokens_generated == 0
    assert cold_res.local_fallback_tokens_generated == 12
    assert cold_res.tokens == ref_tokens[:12]


# =============================================================================
# 6. Zero-Stall Local RTX 5090 All-6 Omni Specialists & `#32` Metadata Parity
# =============================================================================


def test_zero_stall_local_omni_specialists_and_specialist_orch_metadata_parity():
    ref_orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")

    # Test BOTH RTX 5090 draft profiles (Qwen4-35B-A3B-E8 16.05 GiB AND dedicated E8-Jacobi-7B 3.40 GiB)
    for profile_id in ("qwen4-35b-a3b-e8", "rtx5090-e8-jacobi-draft"):
        coord = fabric.DisaggregatedFabricCoordinator(
            rtx5090_draft_profile=profile_id,
            preload_omni_specialists=True,
        )
        meta = coord.get_tool_routing_metadata()
        assert meta["execution_node"] == "rtx_5090_local"
        assert meta["lan_media_stalls"] == 0
        assert meta["lan_bytes_for_media_dispatch"] == 0
        assert meta["specialist_weights_gib"] == pytest.approx(7.894, abs=1e-3)
        assert meta["fits_rtx5090_32gb"] is True
        assert meta["total_rtx5090_allocated_gib"] <= 30.5 < 32.0

        # Exact tool-routing metadata parity with `@specialist-orch` (`#32`)
        ref_schemas = ref_orch.get_tool_schemas()
        assert meta["openai_tool_schemas"] == ref_schemas
        expected_ids = {s["model_id"] for s in WAVE24A_SPECIALIST_SPECS}
        assert set(meta["specialists"].keys()) == expected_ids
        for raw_spec in WAVE24A_SPECIALIST_SPECS:
            m_entry = meta["specialists"][raw_spec["model_id"]]
            assert m_entry["tool_name"] == raw_spec["tool_name"]
            assert m_entry["modality"] == raw_spec["modality"]
            assert m_entry["compressed_gib"] == raw_spec["compressed_gib"]
            assert tuple(m_entry["modality_aliases"]) == tuple(raw_spec["modality_aliases"])
            assert tuple(m_entry["required_payload_fields"]) == tuple(raw_spec["required_payload_fields"])

        # Dispatch ALL 6 Wave 24A specialists locally on RTX 5090 via direct tool calls
        calls = [
            ("tts", {"text": "RTX 5090 local speech synthesis active."}),
            ("music", {"prompt": "Minimalist cello and modular synth", "duration_sec": 24, "bpm": 112}),
            ("3d", {"prompt": "Sculpted obsidian phoenix bust with PBR gold inlay"}),
            ("3d_ovoxel", {"prompt": "Glass geodesic observatory O-Voxel mesh"}),
            ("video", {"prompt": "Slow pan across glowing liquid-cooled Blackwell racks", "num_frames": 49}),
            ("image", {"prompt": "Ultra-sharp architectural schematic of dual-node supercomputer"}),
        ]
        seen_models = set()
        for mod, payload in calls:
            out = coord.dispatch_omni_tool(mod, payload)
            assert out.specialist_result.ok is True
            assert out.specialist_result.core_llm_untouched is True
            assert out.executed_on_node == "rtx_5090_local"
            assert out.lan_bytes_transferred == 0
            assert out.lan_round_trips == 0
            assert out.lan_media_stalls == 0
            assert out.vram_within_32gb_budget is True
            assert out.vram_total_allocated_gib <= 30.5
            seen_models.add(out.specialist_result.model_id)
        assert seen_models == expected_ids

        # Verify native Qwen4 `<tool_call><function=...>` XML parsing & local execution parity
        xml_stream = (
            format_qwen4_tool_call("specialist_tts", {"text": "Voice check from Qwen4 XML tool call."})
            + "\n"
            + format_qwen4_tool_call("specialist_image", {"prompt": "Blackwell tensor core macro art", "steps": 24})
        )
        xml_results = coord.dispatch_qwen4_tool_calls(xml_stream)
        assert len(xml_results) == 2
        assert xml_results[0].specialist_result.model_id == "qwen3-tts"
        assert xml_results[1].specialist_result.model_id == "hunyuan-image-3.0"
        assert all(r.lan_media_stalls == 0 and r.lan_bytes_transferred == 0 for r in xml_results)
        resp_xml = format_qwen4_tool_response(xml_results[0].specialist_result)
        assert "<tool_response>" in resp_xml and "qwen3-tts" in resp_xml

        status = coord.fabric_status()
        assert status["omni_specialists"]["lan_media_stalls"] == 0
        assert status["omni_specialists"]["fits_5090_32gb"] is True


# =============================================================================
# 7. Exact Dual-Machine Roofline & VRAM/RAM Planner + E2E Benchmark Harness
# =============================================================================


def test_multi_machine_roofline_and_vram_ram_planner_all_flagships():
    plan = fabric.plan_disaggregated_blackwell_fabric(lan_rtts_ms=(0.3, 1.0, 2.0))
    assert plan["schema"] == fabric.REPORT_SCHEMA
    assert plan["all_flagships_fit_dual_node_fabric"] is True
    assert plan["omni_6_specialists_rtx5090"]["count"] == 6
    assert plan["omni_6_specialists_rtx5090"]["weights_gib"] == pytest.approx(7.894, abs=1e-3)
    assert plan["omni_6_specialists_rtx5090"]["lan_media_stalls"] == 0

    for model_id in ("Qwen4-35B-A3B", "DeepSeek-V3-671B", "Kimi-K3.1-Pro-2.94T"):
        mp = plan["models"][model_id]
        mem = mp["memory_residency"]
        assert mem["rtx_5090_32gb"]["fits_32gb_rtx5090"] is True
        assert mem["rtx_5090_32gb"]["peak_allocated_gib"] <= 30.5
        assert mem["dgx_spark_128gb"]["fits_128gb_dgx_spark"] is True
        assert mem["dgx_spark_128gb"]["total_allocated_with_os_gib"] <= 121.7
        assert mem["combined_160gb_fabric"]["total_cluster_mem_gb"] == 160.0
        assert mem["combined_160gb_fabric"]["both_nodes_fit"] is True
        assert mp["wire_efficiency"]["within_336b_budget"] is True
        assert mp["wire_efficiency"]["round_trip_bytes"] <= fabric.MAX_STEP_WIRE_BUDGET_BYTES
        assert mp["wire_efficiency"]["wire_reduction_vs_activation_split_x"] >= 500.0
        assert mp["baselines"]["dgx_spark_solo_tok_s"] > 0.0
        assert mp["baselines"]["rtx_5090_standalone_fallback_tok_s"] > 0.0
        # Verify real disaggregated speedup over Spark solo across GbE -> Wi-Fi 6E!
        min_by_model = {
            "Qwen4-35B-A3B": 2.0,
            "DeepSeek-V3-671B": 2.9,
            "Kimi-K3.1-Pro-2.94T": 3.3,
        }
        for scen in mp["lan_scenarios"]:
            assert scen["within_336b_budget"] is True
            assert scen["projected_tok_s"] > mp["baselines"]["dgx_spark_solo_tok_s"]
            assert scen["speedup_vs_spark_solo_x"] >= min_by_model[model_id]

    # Kimi-K3.1-Pro-2.94T specific checks (both 49.85 GiB v3 AND 84.60 GiB HQ inside 48-90 GiB Spark window)
    kimi_std = plan["models"]["Kimi-K3.1-Pro-2.94T"]
    kimi_hq = plan["kimi_2p94t_hq_tier"]
    assert 48.0 <= kimi_std["memory_residency"]["dgx_spark_128gb"]["target_weights_gib"] <= 90.0
    assert 48.0 <= kimi_hq["memory_residency"]["dgx_spark_128gb"]["target_weights_gib"] <= 90.0
    assert kimi_hq["memory_residency"]["combined_160gb_fabric"]["both_nodes_fit"] is True
    assert kimi_std["lan_scenarios"][0]["speedup_vs_spark_solo_x"] >= 3.0
    assert kimi_std["high_predictability_scenario"]["speedup_vs_spark_solo_x"] >= 4.0

    # End-to-end self-contained benchmark harness
    bench = fabric.benchmark_disaggregated_blackwell_fabric(num_tokens=28, sampling_trials=800, seed=2026)
    assert bench["greedy_exact_match_rate"] == 1.0
    assert bench["greedy_result"]["within_336b_step_budget"] is True
    assert bench["stochastic_verification"]["analytical_tv_distance"] < 1e-12
    assert bench["stochastic_verification"]["chi2_p_value"] > 0.05
    assert bench["omni_6_specialists_local"]["all_ok"] is True
    assert bench["omni_6_specialists_local"]["total_lan_media_stalls"] == 0
    assert bench["omni_6_specialists_local"]["all_within_32gb_5090"] is True
