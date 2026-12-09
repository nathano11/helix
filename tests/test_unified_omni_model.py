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
