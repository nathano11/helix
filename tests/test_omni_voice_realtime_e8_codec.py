"""Wave 23B tests: Real-Time Streaming `E8 + Spin(8)` Neural Voice Codec & Self-Evolving Voice Identity Engine.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero eager `torch` import on module load & pure-Python bitrate budget analytics.
  2. Strict LF (`\\n`, zero `\\r`) line endings and zero unregistered `HELIX_*` tokens.
  3. Streaming `E8-Shell-256 + 32-Way tANS` voice codec: `<= 1.5 kbps` (`>= 250x` vs 384 kbps PCM),
     `>= 0.990` latent cosine on held-out unseen speaker, `< 5 ms` CPU frame latency, and `0.0` drift.
  4. Causal single-frame (`encode_frame` / `decode_frame`) streaming + 1-frame stream edge case.
  5. White-noise bitrate honesty: white-noise audio produces dramatically higher bitrate than speech.
  6. `LearnableVoiceIdentityRotor` exact `Spin(8)` Cayley orthogonality (`< 1e-5`), exact unit-energy
     preservation, invertibility, and compact `<= 512 B` CRC32 Voice DNA (`504 B` at 64-D, `512 B` at 128-D).
  7. Online self-evolution (`evolve_voice_step`): `>= +0.25` alignment gain over 15 steps, negative
     reward repulsion, and strict vocal stability across 100 evolution steps.
  8. Named voice snapshots & bit-exact `0.0` rollback.
  9. Seamless Wave 21A `UnifiedOmniE8LatentBus` projection & `omni_voice_identity.py` bridge
     (`VoiceIdentityProfile`, `LearnableVoiceIdentityHead`, 24 kHz PCM -> 50 Hz 64-D extraction).
 10. Fail-closed negative controls: NaN/Inf audio frames, corrupted Voice DNA/packet CRC32 checksums,
     extreme reward spikes, and adversarial divergence inputs rejected with zero live corruption.
 11. End-to-end falsifiable `benchmark_omni_voice_e8_evolution()` gate verification.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import pytest
import torch

from qwen_learning.omni_voice_identity import (
    VoiceIdentityProfile,
    build_learnable_voice_identity_head,
    make_preset_voice_profile,
)
from qwen_learning.omni_voice_realtime_e8_codec import (
    DEFAULT_FRAME_DIM,
    MAX_VOICE_DNA_BYTES,
    PCM_16BIT_24KHZ_KBPS,
    VERSION,
    VOICE_PROSODY_BOUNDS,
    LearnableVoiceIdentityRotor,
    OmniVoiceE8SelfEvolutionEngine,
    PackedVoiceFrame,
    PackedVoiceStreamPacket,
    StreamingE8VoiceCodec,
    StreamingVoiceCodecConfig,
    VoiceEvolutionConfig,
    VoiceIdentityProsodyState,
    benchmark_omni_voice_e8_evolution,
    compute_voice_codec_bitrate_budget,
    extract_24khz_pcm_to_64d_frames,
    generate_synthetic_voice_streams,
)
from qwen_learning.unified_omni_e8_latent_bus import (
    UnifiedOmniE8LatentBus,
    align_modalities_procrustes_spin8,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_torch_import_and_pure_python_bitrate_budget() -> None:
    """Importing Wave 23B and running config/budget analytics must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.omni_voice_realtime_e8_codec as mod; "
        "cfg = mod.StreamingVoiceCodecConfig(); "
        "ecfg = mod.VoiceEvolutionConfig(); "
        "pros = mod.VoiceIdentityProsodyState(); "
        "budget = mod.compute_voice_codec_bitrate_budget(); "
        "assert cfg.frame_rate_hz == 50.0; "
        "assert cfg.samples_per_frame == 480; "
        "assert cfg.pcm_16bit_kbps == 384.0; "
        "assert budget['compression_vs_pcm_x'] >= 250.0; "
        "assert ecfg.serialized_dna_bytes <= 512; "
        "assert pros.is_within_bounds(); "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert mod.VERSION.startswith('wave23b-omni-voice-realtime-e8-codec')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 23B files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/omni_voice_realtime_e8_codec.py",
        "tests/test_omni_voice_realtime_e8_codec.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/omni_voice_realtime_e8_codec.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered HELIX_* tokens found: {unregistered}"


def test_streaming_codec_bitrate_cosine_latency_and_zero_drift() -> None:
    """StreamingE8VoiceCodec achieves <=1.5 kbps (>=250x vs PCM), >=0.990 cosine, <5ms/frame, 0.0 drift."""
    ds = generate_synthetic_voice_streams(
        frame_dim=DEFAULT_FRAME_DIM,
        n_cal_speakers=8,
        cal_frames_per_speaker=160,
        eval_frames=500,
        seed=2311,
    )
    codec = StreamingE8VoiceCodec(StreamingVoiceCodecConfig(frame_dim=DEFAULT_FRAME_DIM))
    cal = codec.calibrate(ds["cal_utterances"])
    assert cal["ok"] is True
    assert codec.is_calibrated is True
    assert cal["ortho_transform_err"] < 1e-4

    speech = ds["eval_speech"]
    t0 = time.perf_counter()
    pkt_tans = codec.encode_stream(speech, use_tans=True)
    wire = pkt_tans.to_bytes()
    pkt_rt = PackedVoiceStreamPacket.from_bytes(wire)
    dec_direct = codec.decode_stream(pkt_tans)
    dec_wire = codec.decode_stream(pkt_rt)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / float(speech.shape[0])

    assert pkt_tans.total_compressed_bytes == len(wire)
    assert pkt_tans.pcm_16bit_kbps == PCM_16BIT_24KHZ_KBPS
    assert pkt_tans.wire_kbps <= 1.5, f"wire_kbps={pkt_tans.wire_kbps} > 1.5"
    assert pkt_tans.compression_vs_pcm_x >= 250.0, f"ratio={pkt_tans.compression_vs_pcm_x} < 250"
    assert ms_per_frame < 5.0, f"ms_per_frame={ms_per_frame} >= 5.0"

    cos = float(torch.nn.functional.cosine_similarity(speech, dec_direct, dim=-1).mean().item())
    assert cos >= 0.990, f"latent_cosine={cos} < 0.990"
    assert float((dec_direct - dec_wire).abs().max().item()) == 0.0

    # Verify lossless 32-way tANS parity against raw uint8 mode AND strict compression gain over raw uint8
    pkt_raw = codec.encode_stream(speech, use_tans=False)
    pkt_raw_rt = PackedVoiceStreamPacket.from_bytes(pkt_raw.to_bytes())
    dec_raw = codec.decode_stream(pkt_raw_rt)
    assert float((dec_direct - dec_raw).abs().max().item()) == 0.0
    assert pkt_tans.total_compressed_bytes < pkt_raw.total_compressed_bytes
    assert pkt_tans.tans_shannon_entropy_bits_per_sym is not None
    assert pkt_tans.tans_shannon_entropy_bits_per_sym < 4.5


def test_streaming_codec_single_frame_causal_and_one_frame_edge_case() -> None:
    """Single-frame causal encode_frame/decode_frame runs <5ms/frame with exact 0.0 wire drift."""
    ds = generate_synthetic_voice_streams(frame_dim=64, eval_frames=80, seed=2312)
    codec = StreamingE8VoiceCodec()
    codec.calibrate(ds["cal_utterances"])
    speech = ds["eval_speech"]

    codec.reset_stream_state()
    latencies: list[float] = []
    decoded = []
    for t in range(int(speech.shape[0])):
        tf0 = time.perf_counter()
        fpkt = codec.encode_frame(speech[t], force_keyframe=(t == 40))
        raw_b = fpkt.to_bytes()
        fpkt_rt = PackedVoiceFrame.from_bytes(raw_b)
        y_t = codec.decode_frame(fpkt_rt)
        latencies.append((time.perf_counter() - tf0) * 1000.0)
        decoded.append(y_t)
        assert fpkt_rt.is_keyframe == (t in (0, 40))

    mean_lat = sum(latencies) / float(len(latencies))
    assert mean_lat < 5.0, f"mean causal frame latency {mean_lat:.3f} ms >= 5 ms"
    dec_stack = torch.stack(decoded, dim=0)
    cos = float(torch.nn.functional.cosine_similarity(speech, dec_stack, dim=-1).mean().item())
    assert cos >= 0.985

    # Edge case: 1-frame stream encode/decode + wire round-trip
    pkt_1 = codec.encode_stream(speech[:1], use_tans=True)
    pkt_1_rt = PackedVoiceStreamPacket.from_bytes(pkt_1.to_bytes())
    dec_1 = codec.decode_stream(pkt_1_rt)
    assert dec_1.shape == (1, 64)
    assert float(torch.nn.functional.cosine_similarity(speech[:1], dec_1, dim=-1).item()) >= 0.990


def test_white_noise_honestly_higher_bitrate() -> None:
    """White-noise audio must produce substantially higher bitrate than speech (no fake compression)."""
    ds = generate_synthetic_voice_streams(frame_dim=64, eval_frames=500, seed=2313)
    codec = StreamingE8VoiceCodec()
    codec.calibrate(ds["cal_utterances"])

    pkt_speech = codec.encode_stream(ds["eval_speech"], use_tans=True)
    pkt_noise = codec.encode_stream(ds["white_noise"], use_tans=True)

    assert pkt_speech.wire_kbps <= 1.5
    assert pkt_noise.wire_kbps > pkt_speech.wire_kbps * 1.5
    assert pkt_noise.wire_kbps > 2.2
    assert pkt_noise.zero_symbol_ratio < 0.15
    assert pkt_speech.zero_symbol_ratio > 0.60
    assert (
        pkt_noise.tans_shannon_entropy_bits_per_sym is not None
        and pkt_speech.tans_shannon_entropy_bits_per_sym is not None
        and pkt_noise.tans_shannon_entropy_bits_per_sym > pkt_speech.tans_shannon_entropy_bits_per_sym + 2.5
    )


def test_spin8_voice_identity_rotor_orthogonality_energy_and_compact_dna() -> None:
    """LearnableVoiceIdentityRotor maintains exact SO(8)^B orthogonality, unit energy, and <=512 B DNA."""
    gen = torch.Generator(device="cpu").manual_seed(2314)
    for d_voice, expected_dna_bytes in ((64, 504), (128, 512)):
        rotor = LearnableVoiceIdentityRotor(d_voice=d_voice, voice_id=f"helix-test-{d_voice}")
        # Random non-trivial SO(8)^B rotation
        from qwen_learning.unified_omni_e8_latent_bus import so8_kabsch_projection

        q_rand = torch.stack(
            [so8_kabsch_projection(torch.randn((8, 8), generator=gen, dtype=torch.float64)) for _ in range(d_voice // 8)],
            dim=0,
        )
        rotor.set_rotors_from_matrices(q_rand)
        rotor.evolution_step = 7
        audit = rotor.orthogonality_audit()
        assert audit["passes_orthogonality_gate"] is True
        assert audit["cayley_f64_max_ortho_err"] < 1e-12
        assert audit["cayley_f32_max_ortho_err"] < 1e-5
        assert audit["cayley_max_det_err"] < 1e-12
        assert audit["energy_drift_f32"] < 1e-5

        # Exact frame isometry and invertibility
        frames = torch.randn((32, d_voice), generator=gen, dtype=torch.float32)
        styled = rotor.apply_to_frames(frames)
        inv = rotor.inverse_from_frames(styled)
        assert float((styled.norm(dim=-1) - frames.norm(dim=-1)).abs().max().item()) < 1e-5
        assert float((inv - frames).abs().max().item()) < 1e-5

        # Compact <=512 B CRC32 Voice DNA round-trip
        dna = rotor.to_voice_dna()
        assert len(dna) == expected_dna_bytes
        assert len(dna) <= MAX_VOICE_DNA_BYTES
        reloaded = LearnableVoiceIdentityRotor.from_voice_dna(
            dna,
            voice_id=rotor.voice_id,
            base_voice_anchor=rotor.base_voice_anchor,
        )
        assert reloaded.evolution_step == 7
        assert reloaded.orthogonality_audit()["passes_orthogonality_gate"] is True
        cos_rt = float(
            torch.nn.functional.cosine_similarity(
                rotor.voice_identity_vector().unsqueeze(0),
                reloaded.voice_identity_vector().unsqueeze(0),
            ).item()
        )
        # 16-bit DNA (64-D) hits >0.99999; 8-bit DNA (128-D) hits >0.999
        assert cos_rt >= (0.9999 if d_voice == 64 else 0.998)
        # Re-serializing reloaded DNA is bit-exact!
        assert reloaded.to_voice_dna() == dna


def test_online_voice_self_evolution_improvement_repulsion_and_100_step_stability() -> None:
    """Online Spin(8) evolution gains >= +0.25 cosine in 15 steps and stays strictly stable for 100 steps."""
    engine = OmniVoiceE8SelfEvolutionEngine(voice_id="helix-evolve-test")
    gen = torch.Generator(device="cpu").manual_seed(2315)
    target = torch.randn((64,), generator=gen, dtype=torch.float32)
    target = target / target.norm()

    v0 = engine.voice_identity_vector()
    cos0 = float(torch.nn.functional.cosine_similarity(v0.unsqueeze(0), target.unsqueeze(0)).item())

    # Zero reward leaves orientation unchanged
    r_zero = engine.evolve_voice_step(target, reward=0.0)
    assert r_zero.accepted is True
    assert abs(r_zero.cosine_delta) < 1e-6

    # 15 positive reward steps -> cosine gain >= +0.25
    for _ in range(15):
        res = engine.evolve_voice_step(target, reward=1.0, prosody_hints={"warmth": 0.85, "speed": 1.12})
        assert res.accepted is True
        assert res.orthogonality_error_f32 < 1e-5
        assert res.energy_drift_f32 < 1e-5

    cos15 = float(
        torch.nn.functional.cosine_similarity(engine.voice_identity_vector().unsqueeze(0), target.unsqueeze(0)).item()
    )
    assert (cos15 - cos0) >= 0.25, f"cos gain {cos15 - cos0:.4f} < 0.25"

    # Negative reward pushes voice identity AWAY from a disliked style
    disliked = engine.voice_identity_vector().clone()
    res_neg = engine.evolve_voice_step(disliked, reward=-1.0)
    assert res_neg.accepted is True
    assert res_neg.cosine_after < res_neg.cosine_before

    # Stress-test 100 evolution steps with shifting random targets & extreme prosody hints -> never diverges/clips!
    for step in range(100):
        t_cur = torch.randn((64,), generator=gen, dtype=torch.float32)
        t_cur = t_cur / t_cur.norm()
        rew = 2.0 if (step % 3 != 0) else -1.5
        r_st = engine.evolve_voice_step(
            t_cur,
            reward=rew,
            prosody_hints={"warmth": 9.0 if step % 2 == 0 else -5.0, "pitch_shift_st": 50.0},
        )
        assert r_st.accepted is True

    audit = engine.rotor.orthogonality_audit()
    assert audit["cayley_f64_max_ortho_err"] < 1e-12
    assert audit["cayley_f32_max_ortho_err"] < 1e-5
    assert audit["cayley_max_det_err"] < 1e-12
    assert audit["energy_drift_f32"] < 1e-5
    assert audit["prosody_within_bounds"] is True
    assert audit["max_chord_dist_from_id"] <= engine.evolution_config.max_chord_dist_from_id + 1e-5
    for k, (lo, hi) in VOICE_PROSODY_BOUNDS.items():
        val = float(getattr(engine.rotor.prosody, k))
        assert lo <= val <= hi


def test_named_voice_snapshots_and_bit_exact_zero_rollback() -> None:
    """Named voice snapshots support bit-exact 0.0 rollback across arbitrary evolution steps."""
    engine = OmniVoiceE8SelfEvolutionEngine(voice_id="helix-rollback-test")
    gen = torch.Generator(device="cpu").manual_seed(2316)
    target = torch.randn((64,), generator=gen, dtype=torch.float32)

    s0 = engine.snapshot("initial")
    v_s0 = engine.voice_identity_vector().clone()

    for _ in range(6):
        engine.evolve_voice_step(target, reward=1.0, prosody_hints={"warmth": 0.9})
    s6 = engine.snapshot("warm_mid")
    v_s6 = engine.voice_identity_vector().clone()

    for _ in range(10):
        engine.evolve_voice_step(-target, reward=1.0, prosody_hints={"warmth": 0.1})
    assert engine.state_sha256() != s0.state_sha256
    assert engine.state_sha256() != s6.state_sha256
    assert set(engine.list_snapshots()) == {"initial", "warm_mid"}

    rb0 = engine.rollback("initial")
    assert rb0["bit_exact"] is True
    assert rb0["max_abs_diff"] == 0.0
    assert rb0["state_sha256"] == s0.state_sha256
    assert float((engine.voice_identity_vector() - v_s0).abs().max().item()) == 0.0

    rb6 = engine.rollback(s6)
    assert rb6["bit_exact"] is True
    assert rb6["max_abs_diff"] == 0.0
    assert float((engine.voice_identity_vector() - v_s6).abs().max().item()) == 0.0

    with pytest.raises(KeyError):
        engine.rollback("nonexistent_snapshot")


def test_wave21a_omni_bus_and_learnable_voice_head_integration() -> None:
    """Engine projects seamlessly into Wave 21A UnifiedOmniE8LatentBus and syncs with omni_voice_identity."""
    gen = torch.Generator(device="cpu").manual_seed(2317)
    engine = OmniVoiceE8SelfEvolutionEngine(voice_id="helix-bus-voice")
    target = torch.randn((64,), generator=gen, dtype=torch.float32)
    for _ in range(8):
        engine.evolve_voice_step(target, reward=1.0)

    ds = generate_synthetic_voice_streams(frame_dim=64, eval_frames=64, seed=2317)
    frames = ds["eval_speech"]

    # 1. Default Wave 21A bus (voice=256, d_bus=256 -> tests exact isometric Stiefel 64->256 lift!)
    bus_default = UnifiedOmniE8LatentBus()
    res_def = engine.project_voice_to_omni_bus(bus_default, frames, modality="voice", compress_bus=True)
    assert res_def["d_bus_voice"] == 256
    assert res_def["d_bus"] == 256
    assert res_def["bus_latents"].shape == (64, 256)
    assert res_def["rotor_energy_drift"] < 1e-5
    assert res_def["lift_energy_drift"] < 1e-5
    assert res_def["bus_wire_drift"] == 0.0

    # 2. Calibrated Wave 21A bus aligned on paired voice+text+vision+3d streams
    bus_64 = UnifiedOmniE8LatentBus(
        modality_dims={"text": 128, "vision": 128, "voice": 64, "3d": 128},
        d_bus=128,
    )
    cal_voice = engine.rotor.apply_to_frames(torch.cat(ds["cal_utterances"], dim=0))
    paired = {"voice": cal_voice}
    projs: dict[str, torch.Tensor] = {}
    for m, dm in bus_64.modality_dims.items():
        if m == "voice":
            continue
        proj, _ = torch.linalg.qr(torch.randn((dm, 64), generator=gen, dtype=torch.float32), mode="reduced")
        projs[m] = proj
        paired[m] = cal_voice @ proj.t()
    align_modalities_procrustes_spin8(bus_64, paired, anchor_modality="text")
    assert bus_64.gauge_orthogonality_audit()["passes_orthogonality_gate"] is True

    res_64 = engine.project_voice_to_omni_bus(bus_64, frames, modality="voice", compress_bus=True)
    assert res_64["bus_latents"].shape == (64, 128)
    assert res_64["rotor_energy_drift"] < 1e-5
    assert res_64["bus_wire_drift"] == 0.0
    assert res_64["bus_reconstruction_cosine"] >= 0.980

    # Verify cross-modal voice<->text alignment in the shared Wave 21A E8 bus!
    eval_text = engine.rotor.apply_to_frames(frames) @ projs["text"].t()
    z_text = bus_64.project_to_bus("text", eval_text)
    cross_modal_cos = float(torch.nn.functional.cosine_similarity(z_text, res_64["bus_latents"], dim=-1).mean().item())
    assert cross_modal_cos >= 0.980

    # 3. Bidirectional integration with omni_voice_identity.py (VoiceIdentityProfile + LearnableVoiceIdentityHead)
    preset = make_preset_voice_profile("helix-warm-studio")
    sync_in = engine.sync_from_voice_profile(preset)
    assert sync_in["ok"] is True
    assert sync_in["dna_bytes"] <= MAX_VOICE_DNA_BYTES

    exported = engine.export_voice_profile(voice_id="helix-e8-exported")
    assert isinstance(exported, VoiceIdentityProfile)
    assert exported.voice_id == "helix-e8-exported"
    assert len(exported.speaker_embedding) == 128

    head = build_learnable_voice_identity_head(d_model=64, sample_rate=24000, out_frames=32)
    sync_out = engine.sync_to_learnable_voice_head(head)
    assert sync_out["ok"] is True
    h_brain = torch.randn((1, 64), generator=gen, dtype=torch.float32)
    wav, _ = head.synthesize_pcm(h_brain, prosody=exported.prosody, duration_s=1.0, seed=2317)
    feats_50hz = extract_24khz_pcm_to_64d_frames(wav[0], sample_rate_hz=24000, frame_ms=20.0)
    assert feats_50hz.ndim == 2 and feats_50hz.shape[1] == 64
    assert feats_50hz.shape[0] >= 45
    assert bool(torch.isfinite(feats_50hz).all().item())


def test_fail_closed_negative_controls() -> None:
    """All corrupted/NaN/adversarial inputs fail closed with ZERO mutation of live state."""
    ds = generate_synthetic_voice_streams(frame_dim=64, eval_frames=32, seed=2318)
    engine = OmniVoiceE8SelfEvolutionEngine(voice_id="helix-neg-ctrl")
    engine.codec.calibrate(ds["cal_utterances"])
    frames = ds["eval_speech"]

    # 1. NaN / Inf / oversized / wrong-dim audio frames rejected without corrupting codec state
    engine.codec.reset_stream_state()
    _ = engine.codec.encode_frame(frames[0])
    prev_idx = engine.codec._enc_frame_idx
    prev_z = engine.codec._enc_prev_z.clone()

    for bad_frame in (
        torch.tensor([float("nan")] + [0.0] * 63),
        torch.tensor([float("inf")] + [0.0] * 63),
        torch.full((64,), 1e6),
        torch.zeros((63,)),
        torch.empty((0, 64)),
    ):
        with pytest.raises(ValueError):
            engine.codec.encode_frame(bad_frame)
    assert engine.codec._enc_frame_idx == prev_idx
    assert float((engine.codec._enc_prev_z - prev_z).abs().max().item()) == 0.0

    bad_stream = frames.clone()
    bad_stream[5, 2] = float("nan")
    with pytest.raises(ValueError):
        engine.codec.encode_stream(bad_stream)

    # Calibration with NaN rolls back atomically
    mu_before = engine.codec.mu.clone()
    with pytest.raises(ValueError):
        engine.codec.calibrate([bad_stream])
    assert float((engine.codec.mu - mu_before).abs().max().item()) == 0.0

    # 2. Corrupted stream & frame packets rejected by CRC32 / header checks
    good_pkt = engine.codec.encode_stream(frames, use_tans=True)
    good_wire = good_pkt.to_bytes()
    tampered_wire = bytearray(good_wire)
    tampered_wire[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        PackedVoiceStreamPacket.from_bytes(bytes(tampered_wire))
    with pytest.raises(ValueError, match="magic"):
        PackedVoiceStreamPacket.from_bytes(b"BADMAGIC" + good_wire[8:])
    with pytest.raises(ValueError, match="Truncated"):
        PackedVoiceStreamPacket.from_bytes(good_wire[:12])

    good_fpkt = engine.codec.encode_frame(frames[1])
    bad_fb = bytearray(good_fpkt.to_bytes())
    bad_fb[-1] ^= 0x01
    with pytest.raises(ValueError, match="CRC32"):
        PackedVoiceFrame.from_bytes(bytes(bad_fb))

    # 3. Corrupted Voice DNA checksum / magic / length rejected without corrupting live rotor
    dna = engine.to_voice_dna()
    sha_before = engine.state_sha256()
    bad_dna = bytearray(dna)
    bad_dna[-1] ^= 0x3C
    with pytest.raises(ValueError, match="CRC32"):
        engine.load_voice_dna(bytes(bad_dna))
    with pytest.raises(ValueError, match="magic"):
        engine.load_voice_dna(b"NOTDNA01" + dna[8:])
    with pytest.raises(ValueError, match="length"):
        engine.load_voice_dna(dna[:10])
    assert engine.state_sha256() == sha_before

    # 4. Extreme reward spikes & adversarial divergence vectors rejected without mutating live voice
    valid_vec = torch.randn((64,), generator=torch.Generator().manual_seed(1))
    valid_vec = valid_vec / valid_vec.norm()

    for bad_rew in (1e6, -1e6, 50.0, float("nan"), float("inf"), True):
        r = engine.evolve_voice_step(valid_vec, reward=bad_rew)  # type: ignore[arg-type]
        assert r.accepted is False
        assert r.rolled_back is True
        assert len(r.rejection_reasons) > 0
        assert engine.state_sha256() == sha_before

    for bad_vec in (
        valid_vec * 1e6,
        torch.zeros((64,)),
        torch.tensor([float("nan")] + [0.1] * 63),
        torch.tensor([float("inf")] + [0.1] * 63),
        torch.ones((32,)),
    ):
        r = engine.evolve_voice_step(bad_vec, reward=1.0)
        assert r.accepted is False
        assert r.rolled_back is True
        assert engine.state_sha256() == sha_before

    # raise_on_reject=True raises ValueError cleanly
    with pytest.raises(ValueError):
        engine.evolve_voice_step(valid_vec, reward=1e6, raise_on_reject=True)
    assert engine.state_sha256() == sha_before


def test_end_to_end_benchmark_omni_voice_e8_evolution() -> None:
    """Full falsifiable Wave 23B benchmark passes all 12 strict gates on CPU."""
    rep = benchmark_omni_voice_e8_evolution(seed=2301)
    assert rep["version"] == VERSION
    assert rep["all_gates_passed"] is True, f"Failed gates: {rep['gates']}"
    for gate_name, passed in rep["gates"].items():
        assert passed is True, f"Gate {gate_name} failed"

    sc = rep["streaming_codec"]
    assert sc["speech_wire_kbps"] <= 1.5
    assert sc["speech_compression_vs_pcm_x"] >= 250.0
    assert sc["speech_latent_cosine"] >= 0.990
    assert sc["causal_frame_mean_latency_ms"] < 5.0
    assert sc["wire_roundtrip_drift"] == 0.0

    ve = rep["voice_evolution"]
    assert ve["cosine_gain_15_steps"] >= 0.25
    assert ve["voice_dna_bytes"] <= MAX_VOICE_DNA_BYTES
    assert ve["post_100_step_orthogonality"]["cayley_f32_max_ortho_err"] < 1e-5
    assert ve["post_100_step_frame_energy_drift"] < 1e-5
    assert ve["rollback_v0"]["bit_exact"] is True
    assert ve["rollback_v0"]["max_abs_diff"] == 0.0

    nc = rep["negative_controls"]
    assert nc["white_noise_wire_kbps"] > sc["speech_wire_kbps"] * 1.5
    assert all(nc["fail_closed_checks"].values())
