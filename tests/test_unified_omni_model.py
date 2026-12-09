"""Unit tests for Wave-5 Sprint 3 `UnifiedOmniBrainModel` chunked CE bypass and turbo training hooks.

All tests execute strictly on CPU (keeping the Windows RTX 5090 untouched) and verify:
  1. `_backbone_forward_embeds` / `forward_omni(..., compute_logits=False)` NEVER invokes dense
     `lm_head.forward(hidden)` on HuggingFace-style CausalLM backbones when `labels is not None`,
     while matching dense `compute_logits=True` loss and gradients to `< 1e-5`.
  2. Custom backbone `compute_logits=False` chunked CE parity, `forward_omni_batched`,
     `build_turbo_optimizer` (cortical-only vs full), `run_deltanet_recurrence` parity, and
     `UnifiedOmniConfig` / checkpoint backward compatibility.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.blackwell_trainer_turbo import BlackwellMuonAdamWHybrid, _BenchMiniBackbone
from qwen_learning.blackwell_triton_train_kernels import serial_deltanet_reference
from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig


class _GuardLMHead(nn.Linear):
    """`lm_head` subclass that fails loudly if dense `forward()` is called while guarded."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.guard_dense_forward: bool = False
        self.forward_calls: int = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        if self.guard_dense_forward:
            raise AssertionError("Dense lm_head.forward(hidden) must NOT be called when compute_logits=False")
        return super().forward(input)


class _MockHFCore(nn.Module):
    """Minimal HF-like `.model` returning `last_hidden_state`."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        _ = (attention_mask, use_cache, return_dict)
        h = self.norm(inputs_embeds + F.silu(self.proj(inputs_embeds)))
        return SimpleNamespace(last_hidden_state=h)


class _MockHFCausalLM(nn.Module):
    """Minimal HuggingFace CausalLM (`model` + `lm_head`) for dense-logit bypass verification."""

    def __init__(self, vocab_size: int = 128, d_model: int = 48) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model, vocab_size=vocab_size)
        self.model = _MockHFCore(vocab_size, d_model)
        self.lm_head = _GuardLMHead(d_model, vocab_size, bias=True)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens


def _make_small_cfg(d_model: int, **overrides: object) -> UnifiedOmniConfig:
    base = dict(
        backbone_name_or_path="unit-test-tiny",
        d_model=d_model,
        image_size=32,
        patch_size=16,
        video_default_frames=4,
        audio_n_mels=16,
        audio_out_frames=8,
        music_out_frames=12,
        spatial_num_points=8,
        contrastive_dim=32,
        zimage_cond_dim=48,
        meta_queries=4,
    )
    base.update(overrides)
    return UnifiedOmniConfig(**base)


def test_backbone_forward_embeds_bypasses_dense_lm_head_when_compute_logits_false() -> None:
    torch.manual_seed(532)
    vocab, d_model = 131, 48
    bb = _MockHFCausalLM(vocab_size=vocab, d_model=d_model)
    omni = UnifiedOmniBrainModel(bb, cfg=_make_small_cfg(d_model, ce_chunk_size=7))

    ids = torch.randint(1, vocab, (2, 13), dtype=torch.long)
    labels = ids.clone()
    labels[0, :3] = -100
    labels[1, -2:] = -100
    rgb = torch.rand(2, 3, 32, 32)

    # 1. Reference dense path (compute_logits=True)
    bb.lm_head.guard_dense_forward = False
    bb.lm_head.forward_calls = 0
    omni.zero_grad(set_to_none=True)
    out_dense = omni.forward_omni(
        input_ids=ids,
        rgb_images=rgb,
        labels=labels,
        decode_modalities=False,
        compute_logits=True,
    )
    assert bb.lm_head.forward_calls == 1
    assert out_dense["lm_logits"] is not None
    assert out_dense["lm_logits"].shape[-1] == vocab
    assert out_dense["lm_loss"] is not None
    out_dense["lm_loss"].backward()

    ref_loss = float(out_dense["lm_loss"].detach().item())
    ref_lm_w_grad = bb.lm_head.weight.grad.detach().clone()
    ref_lm_b_grad = bb.lm_head.bias.grad.detach().clone()
    ref_proj_grad = bb.model.proj.weight.grad.detach().clone()

    # 2. Chunked bypass path (compute_logits=False, labels provided): dense lm_head.forward() MUST NOT run!
    bb.lm_head.guard_dense_forward = True
    bb.lm_head.forward_calls = 0
    omni.zero_grad(set_to_none=True)
    out_chunk = omni.forward_omni(
        input_ids=ids,
        rgb_images=rgb,
        labels=labels,
        decode_modalities=False,
        compute_logits=False,
        ce_chunk_size=7,
    )
    assert bb.lm_head.forward_calls == 0
    assert out_chunk["lm_logits"] is None
    assert out_chunk["lm_loss"] is not None
    out_chunk["lm_loss"].backward()

    assert abs(float(out_chunk["lm_loss"].detach().item()) - ref_loss) < 1e-5
    assert float((bb.lm_head.weight.grad - ref_lm_w_grad).abs().max().item()) < 1e-5
    assert float((bb.lm_head.bias.grad - ref_lm_b_grad).abs().max().item()) < 1e-5
    assert float((bb.model.proj.weight.grad - ref_proj_grad).abs().max().item()) < 1e-5

    # 3. No-label feature extraction path (compute_logits=False, labels=None) also never calls lm_head.forward()
    with torch.no_grad():
        out_nolbl = omni.forward_omni(
            input_ids=ids,
            rgb_images=rgb,
            labels=None,
            decode_modalities=False,
            compute_logits=False,
        )
    assert bb.lm_head.forward_calls == 0
    assert out_nolbl["lm_logits"] is None and out_nolbl["lm_loss"] is None


def test_unified_omni_sprint3_custom_backbone_batched_optimizer_deltanet_and_checkpoint(
    tmp_path: Path,
) -> None:
    torch.manual_seed(533)
    d_model, vocab = 64, 128

    # 1. Config defaults
    default_cfg = UnifiedOmniConfig()
    assert default_cfg.ce_chunk_size == 256
    assert default_cfg.use_triton_deltanet is False

    bb = _BenchMiniBackbone(vocab_size=vocab, d_model=d_model, n_layers=1, n_heads=4)
    guard_head = _GuardLMHead(d_model, vocab, bias=False)
    with torch.no_grad():
        guard_head.weight.copy_(bb.lm_head.weight)
    bb.lm_head = guard_head

    cfg = _make_small_cfg(d_model, ce_chunk_size=12, use_triton_deltanet=True)
    omni = UnifiedOmniBrainModel(bb, cfg=cfg)
    omni.eval()

    # 2. Custom backbone compute_logits=False skips dense lm_head.forward() and matches compute_logits=True loss
    ids = torch.randint(1, vocab, (2, 12), dtype=torch.long)
    lbl = ids.clone()
    lbl[:, :3] = -100
    with torch.no_grad():
        guard_head.guard_dense_forward = False
        guard_head.forward_calls = 0
        out_ref = omni.forward_omni(input_ids=ids, labels=lbl, decode_modalities=False, compute_logits=True)
        assert guard_head.forward_calls == 1

        guard_head.guard_dense_forward = True
        guard_head.forward_calls = 0
        out_fast = omni.forward_omni(input_ids=ids, labels=lbl, decode_modalities=False, compute_logits=False)
        assert guard_head.forward_calls == 0
        assert out_fast["lm_logits"] is None
        assert abs(float(out_fast["lm_loss"].item()) - float(out_ref["lm_loss"].item())) < 1e-5
    guard_head.guard_dense_forward = False

    # 3. Step-0-safe forward_omni_batched hook on heterogeneous-length items
    items = []
    for idx, seq_l in enumerate((8, 13, 10)):
        seq_ids = torch.randint(1, vocab, (seq_l,), dtype=torch.long)
        seq_lbl = seq_ids.clone()
        seq_lbl[:2] = -100
        items.append({
            "input_ids": seq_ids,
            "labels": seq_lbl,
            "rgb": torch.rand(3, cfg.image_size, cfg.image_size),
            "mel": torch.randn(cfg.audio_out_frames, cfg.audio_n_mels) * 0.5,
            "geo": torch.randn(cfg.spatial_num_points, 6),
            "lobe_idx": idx % cfg.num_lobes,
            "arm_idx": idx % cfg.num_arms,
        })
    with torch.no_grad():
        out_batched = omni.forward_omni_batched(items, decode_modalities=True)
    assert out_batched["pooled_hidden"].shape == (3, d_model)
    assert out_batched["native_rgb_64x64"].shape == (3, 3, cfg.image_size, cfg.image_size)
    assert out_batched["lm_loss"] is not None and torch.isfinite(out_batched["lm_loss"])

    # 4. Step-0-safe build_turbo_optimizer hook (cortical-only vs full)
    omni.train()
    bb_param_ids = {id(p) for p in omni.backbone.parameters()}
    opt_cort = omni.build_turbo_optimizer(include_backbone=False, muon_lr=5e-3, adamw_lr=1e-3)
    assert isinstance(opt_cort, BlackwellMuonAdamWHybrid)
    opt_cort_ids = {id(p) for g in opt_cort.param_groups for p in g["params"]}
    assert opt_cort_ids and opt_cort_ids.isdisjoint(bb_param_ids)

    opt_full = omni.build_turbo_optimizer(include_backbone=True, muon_lr=5e-3, adamw_lr=1e-3)
    opt_full_ids = {id(p) for g in opt_full.param_groups for p in g["params"]}
    assert not opt_full_ids.isdisjoint(bb_param_ids)

    bb_embed_before = omni.backbone.embed_tokens.weight.detach().clone()
    for _ in range(2):
        opt_cort.zero_grad(set_to_none=True)
        res = omni.forward_omni(
            input_ids=ids,
            rgb_images=torch.rand(2, 3, cfg.image_size, cfg.image_size),
            labels=lbl,
            decode_modalities=True,
            compute_logits=False,
        )
        step_loss = res["lm_loss"] + res["native_rgb_64x64"].pow(2).mean()
        step_loss.backward()
        opt_cort.step()
    assert torch.equal(omni.backbone.embed_tokens.weight.detach(), bb_embed_before)

    # 5. Step-0-safe run_deltanet_recurrence hook exact parity vs serial reference
    t_len, d_h = 37, 16
    q0 = torch.randn(1, 2, t_len, d_h)
    k0 = F.normalize(torch.randn(1, 2, t_len, d_h), dim=-1)
    v0 = torch.randn(1, 2, t_len, d_h)
    a0 = torch.empty(1, 2, t_len).uniform_(0.8, 0.99)
    b0 = torch.empty(1, 2, t_len).uniform_(0.05, 0.45)
    s0 = torch.randn(1, 2, d_h, d_h) * 0.1

    q1, k1, v1, a1, b1, s1 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    o_ref, sf_ref = serial_deltanet_reference(q1, k1, v1, a1, b1, s1)
    (o_ref.mean() + sf_ref.mean()).backward()

    q2, k2, v2, a2, b2, s2 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    o_hk, sf_hk = omni.run_deltanet_recurrence(q2, k2, v2, a2, b2, s2, chunk_size=16)
    (o_hk.mean() + sf_hk.mean()).backward()

    assert float((o_hk - o_ref).abs().max().item()) < 1e-5
    assert float((sf_hk - sf_ref).abs().max().item()) < 1e-5
    for t_a, t_b in ((q2, q1), (k2, k1), (v2, v1), (a2, a1), (b2, b1), (s2, s1)):
        assert float((t_a.grad - t_b.grad).abs().max().item()) < 1e-5

    # 6. Checkpoint round-trip preserves Sprint 3 fields AND loads legacy JSON missing them with safe defaults
    ckpt_dir = tmp_path / "unified_sprint3_ckpt"
    omni.save_unified_checkpoint(ckpt_dir, include_full_backbone=False, export_nvfp4_cortical=False)
    reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(ckpt_dir, bb, load_full_weights=False)
    assert reloaded.cfg.ce_chunk_size == 12
    assert reloaded.cfg.use_triton_deltanet is True

    cfg_path = ckpt_dir / "unified_omni_config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_json.pop("ce_chunk_size", None)
    cfg_json.pop("use_triton_deltanet", None)
    cfg_path.write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    reloaded_legacy = UnifiedOmniBrainModel.load_unified_checkpoint(ckpt_dir, bb, load_full_weights=False)
    assert reloaded_legacy.cfg.ce_chunk_size == 256
    assert reloaded_legacy.cfg.use_triton_deltanet is False


def test_phase_b_voice_identity_fused_step0_zero_drift_gradients_adapt_and_legacy_compat(
    tmp_path: Path,
) -> None:
    """Lock Phase B: LearnableVoiceIdentityHead fused inside ONE UnifiedOmniBrainModel."""
    import base64
    from safetensors.torch import load_file, save_file

    from qwen_learning.omni_voice_identity import (
        VOICE_EMBEDDING_DIM,
        VoiceProsodyControls,
        make_preset_voice_profile,
    )

    torch.manual_seed(540)
    d_model, vocab = 64, 128
    bb = _BenchMiniBackbone(vocab_size=vocab, d_model=d_model, n_layers=1, n_heads=4)
    cfg = _make_small_cfg(d_model, audio_sample_rate=16000)
    omni = UnifiedOmniBrainModel(bb, cfg=cfg)
    omni.eval()

    # 1. Config & parameter_summary + omni_cortical_state_dict wiring
    assert cfg.enable_voice_identity is True
    assert cfg.voice_speaker_dim == VOICE_EMBEDDING_DIM
    assert float(omni.voice_identity_gate.detach().item()) == 0.0

    ps = omni.parameter_summary()
    assert ps["voice_identity_params"] > 0
    expected_total = (
        ps["backbone_params"]
        + ps["cortical_bridges_params"]
        + ps["native_vision_codec_params"]
        + ps["native_video_codec_params"]
        + ps["native_audio_codec_params"]
        + ps["native_music_codec_params"]
        + ps["native_spatial_3d_codec_params"]
        + ps["native_4m_context_bridge_params"]
        + ps["wild_cortex_params"]
        + ps["voice_identity_params"]
        + ps["fusion_contrastive_params"]
    )
    assert ps["total_single_model_params"] == expected_total

    cort_sd = omni.omni_cortical_state_dict()
    assert "voice_identity_gate" in cort_sd
    assert any(k.startswith("voice_identity.") for k in cort_sd)
    assert "voice_identity.signature_embedding" in cort_sd

    # 2. Step-0 exact 0.000000 drift on forward_omni, speak_to_pcm, and generate_media("voice")
    ids = torch.randint(1, vocab, (2, 10), dtype=torch.long)
    rgb = torch.rand(2, 3, cfg.image_size, cfg.image_size)
    with torch.no_grad():
        out_off = omni.forward_omni(
            input_ids=ids,
            rgb_images=rgb,
            decode_modalities=False,
            compute_logits=False,
            apply_voice_identity=False,
        )
        out_on = omni.forward_omni(
            input_ids=ids,
            rgb_images=rgb,
            decode_modalities=False,
            compute_logits=False,
            apply_voice_identity=True,
        )
        assert "voice_identity" not in out_off
        assert "voice_identity" in out_on
        assert out_on["voice_identity"]["brain_injection_token"].shape == (2, 1, d_model)
        assert torch.allclose(out_off["pooled_hidden"], out_on["pooled_hidden"], atol=1e-6, rtol=0.0)
        assert torch.allclose(out_off["joint_embed"], out_on["joint_embed"], atol=1e-6, rtol=0.0)

        h_pool = out_off["pooled_hidden"]
        ref_mel = omni.audio_decoder.decode_mel(h_pool.float())
        ref_pcm = omni.audio_decoder.mel_to_pcm(ref_mel)
        mel0, pcm0 = omni.speak_to_pcm(h_pool, speed=1.0, temperature=0.0, seed=7)
        assert torch.equal(mel0, ref_mel)
        assert torch.equal(pcm0, ref_pcm)

        gen0 = omni.generate_media(hidden_states=h_pool[:1], modalities=("voice",))
        assert gen0["ok"] is True and gen0["single_linked_brain"] is True
        assert gen0["artifacts"]["voice"]["voice_identity_active"] is False
        assert gen0["artifacts"]["voice"]["voice_identity_gate"] == 0.0
        wav0 = base64.b64decode(gen0["artifacts"]["voice"]["data_uri"].split(",", 1)[1])
        assert wav0[:4] == b"RIFF" and wav0[8:12] == b"WAVE"

    # 3. ONE linked gradient graph across backbone + vision_encoder + voice_identity + voice_identity_gate
    omni.train()
    with torch.no_grad():
        omni.voice_identity_gate.fill_(0.5)
    omni.zero_grad(set_to_none=True)
    out_g = omni.forward_omni(
        input_ids=ids,
        rgb_images=rgb,
        decode_modalities=False,
        compute_logits=False,
        apply_voice_identity=True,
        voice_prosody=VoiceProsodyControls(warmth=0.75, pitch_shift_st=-1.5),
    )
    vi_pcm_g, vi_meta_g = omni.voice_identity.synthesize_pcm(out_g["pooled_hidden"], duration_s=0.4, seed=11)
    loss_g = (
        out_g["pooled_hidden"].pow(2).mean()
        + out_g["joint_embed"].pow(2).mean()
        + vi_pcm_g.pow(2).mean()
        + vi_meta_g["log_mel"].pow(2).mean()
    )
    loss_g.backward()

    assert omni.backbone.embed_tokens.weight.grad is not None
    assert float(omni.backbone.embed_tokens.weight.grad.abs().max().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in omni.vision_encoder.parameters())
    assert omni.voice_identity.signature_embedding.grad is not None
    assert float(omni.voice_identity.signature_embedding.grad.abs().max().item()) > 0.0
    assert omni.voice_identity.voice_bank.grad is not None
    assert float(omni.voice_identity.voice_bank.grad.abs().max().item()) > 0.0
    assert omni.voice_identity_gate.grad is not None
    assert float(omni.voice_identity_gate.grad.abs().max().item()) > 0.0

    # Reset gate to 0.0 before testing profile sync + adapt_voice_identity auto-activation
    with torch.no_grad():
        omni.voice_identity_gate.zero_()
    omni.eval()

    # 4. Profile sync/export + inject_voice_identity_token + adapt_voice_identity + prosody responsiveness
    preset = make_preset_voice_profile("helix-velvet-narrator")
    omni.sync_voice_profile(preset)
    exported = omni.export_voice_profile(base=preset)
    assert exported.voice_id == "helix-velvet-narrator"
    assert abs(exported.base_f0_hz - preset.base_f0_hz) < 1e-2

    tok = omni.inject_voice_identity_token(h_pool, prosody={"warmth": 0.8})
    assert tok.shape == (2, 1, d_model) and torch.isfinite(tok).all()

    target_fp = {
        "speaker_embedding": make_preset_voice_profile("helix-warm-studio").speaker_embedding,
        "f0_hz": 118.0,
        "formant_hz": [460.0, 1320.0, 2380.0],
        "spectral_tilt": -0.68,
    }
    adapt_rep = omni.adapt_voice_identity(h_pool, target_fp, steps=24, lr=0.04, activate_gate=True)
    assert adapt_rep["ok"] is True
    assert adapt_rep["loss_after"] < adapt_rep["loss_before"]
    assert adapt_rep["cosine_after"] > 0.90
    assert adapt_rep["voice_identity_gate"] > 0.40

    # Active gate -> generate_media("voice") activates learned voice identity & responds to prosody
    gen_warm = omni.generate_media(
        input_ids=ids[:1],
        modalities=("voice",),
        voice_prosody={"pitch_shift_st": -4.0, "warmth": 0.9},
    )
    gen_bright = omni.generate_media(
        input_ids=ids[:1],
        modalities=("voice",),
        voice_prosody={"pitch_shift_st": 4.0, "warmth": 0.1},
    )
    assert gen_warm["artifacts"]["voice"]["voice_identity_active"] is True
    assert gen_warm["artifacts"]["voice"]["voice_identity_gate"] > 0.40
    assert gen_bright["artifacts"]["voice"]["voice_identity_active"] is True
    wav_warm = base64.b64decode(gen_warm["artifacts"]["voice"]["data_uri"].split(",", 1)[1])
    wav_bright = base64.b64decode(gen_bright["artifacts"]["voice"]["data_uri"].split(",", 1)[1])
    assert wav_warm[:4] == b"RIFF" and wav_warm[8:12] == b"WAVE"
    assert wav_bright[:4] == b"RIFF" and wav_bright[8:12] == b"WAVE"
    assert wav_warm != wav_bright

    # Explicit opt-out (`use_voice_identity=False`) falls back cleanly even while gate > 0
    gen_optout = omni.generate_media(
        hidden_states=h_pool[:1],
        modalities=("voice",),
        use_voice_identity=False,
    )
    assert gen_optout["artifacts"]["voice"]["voice_identity_active"] is False

    # 5. BF16 + NVFP4 checkpoint round-trip AND pre-Phase-B legacy checkpoint backward compatibility
    ckpt_dir = tmp_path / "unified_phase_b_ckpt"
    save_rep = omni.save_unified_checkpoint(
        ckpt_dir,
        include_full_backbone=False,
        export_nvfp4_cortical=True,
    )
    assert save_rep["cortical_nvfp4_mean_cosine"] >= 0.99
    sig_before = omni.voice_identity.normalized_signature().detach().clone()
    gate_before = float(omni.voice_identity_gate.detach().item())

    reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(ckpt_dir, bb, load_full_weights=False)
    assert reloaded.cfg.enable_voice_identity is True
    assert reloaded.cfg.voice_speaker_dim == VOICE_EMBEDDING_DIM
    assert abs(float(reloaded.voice_identity_gate.detach().item()) - gate_before) < 1e-2
    cos_reload = float(
        F.cosine_similarity(reloaded.voice_identity.normalized_signature(), sig_before, dim=0).item()
    )
    assert cos_reload > 0.999

    # Strip voice_identity.* + voice_identity_gate + config keys into a clean dir to simulate a pre-Phase-B checkpoint!
    cfg_path = ckpt_dir / "unified_omni_config.json"
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))

    legacy_dir = tmp_path / "unified_phase_b_legacy_ckpt"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_cfg = dict(cfg_json)
    legacy_cfg.pop("enable_voice_identity", None)
    legacy_cfg.pop("voice_speaker_dim", None)
    (legacy_dir / "unified_omni_config.json").write_text(json.dumps(legacy_cfg, indent=2), encoding="utf-8")

    bf16_path = ckpt_dir / "omni_cortical_modules_bf16.safetensors"
    sd_legacy = {
        k: v.clone()
        for k, v in load_file(str(bf16_path), device="cpu").items()
        if not k.startswith(("voice_identity.", "voice_identity_gate"))
    }
    save_file(sd_legacy, str(legacy_dir / "omni_cortical_modules_bf16.safetensors"))

    reloaded_legacy = UnifiedOmniBrainModel.load_unified_checkpoint(legacy_dir, bb, load_full_weights=False)
    assert reloaded_legacy.cfg.enable_voice_identity is True
    assert reloaded_legacy.cfg.voice_speaker_dim == VOICE_EMBEDDING_DIM
    assert float(reloaded_legacy.voice_identity_gate.detach().item()) == 0.0

    # Also verify NVFP4-only fallback path when BF16 cortical file is absent
    nvfp4_dir = tmp_path / "unified_phase_b_nvfp4_ckpt"
    nvfp4_dir.mkdir(parents=True, exist_ok=True)
    (nvfp4_dir / "unified_omni_config.json").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (nvfp4_dir / "omni_cortical_modules_nvfp4.safetensors").write_bytes(
        (ckpt_dir / "omni_cortical_modules_nvfp4.safetensors").read_bytes()
    )
    reloaded_nvfp4 = UnifiedOmniBrainModel.load_unified_checkpoint(nvfp4_dir, bb, load_full_weights=False)
    assert abs(float(reloaded_nvfp4.voice_identity_gate.detach().item()) - gate_before) < 1e-2
    cos_nvfp4 = float(
        F.cosine_similarity(reloaded_nvfp4.voice_identity.normalized_signature(), sig_before, dim=0).item()
    )
    assert cos_nvfp4 > 0.999
