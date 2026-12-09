"""Regression tests locking in the 4-part GB10 activation-memory fix in `scripts/train_unified_omni_rtx5090.py`:
  1. Fix A: When `backbone.is_gradient_checkpointing` is True, `backbone.training` stays True during
     training steps (so HF `GradientCheckpointingLayer` ACTUALLY checkpoints!) while `nn.Dropout`
     submodules inside `backbone` stay pinned to `.eval()`.
  2. Fix B1: Text-only `out_txt` runs under `torch.no_grad()` (zero backbone autograd graph).
  3. Fix B2: Real video/music perception distillation (`video_encoder`/`music_encoder`) runs directly
     via `_build_unified_inputs_with_aux` without running 2 wasted 40-layer backbone passes.
  4. Fix B3: Sequential `.backward()` across `out_f -> zv_m -> za_m -> zg_m` keeps at most ONE
     grad-enabled backbone forward graph alive at a time AND still trains ALL 10 homoscedastic heads
     including `contrastive` (`log_vars["contrastive"]`, `video_encoder`, `music_encoder`, `vision_encoder`).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig


class _GradCkptSpyBackbone(nn.Module):
    """Spy backbone simulating HF `GradientCheckpointingLayer` (`is_gradient_checkpointing=True`)."""

    def __init__(self, d_model: int = 128, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": int(d_model), "vocab_size": int(vocab_size)})()
        self.is_gradient_checkpointing = True
        self.embed = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(p=0.5)
        self.proj = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.train_step_records: list[dict[str, bool]] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, inputs_embeds=None, attention_mask=None, labels=None):
        if torch.is_grad_enabled():
            self.train_step_records.append({
                "backbone_training": bool(self.training),
                "dropout_training": bool(self.drop.training),
            })
        h = torch.tanh(self.proj(self.drop(inputs_embeds)))
        return {"hidden_states": h, "logits": self.lm_head(h), "loss": None}


class _TinyTok:
    eos_token = "<eos>"
    eos_token_id = 2
    pad_token_id = 0
    vocab_size = 256

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
        ids = [3 + (ord(ch) % 240) for ch in (text or "a")[:20]] or [3]
        if return_tensors == "pt":
            return type("Batch", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()
        return type("Batch", (), {"input_ids": ids})()


def test_grad_checkpoint_backbone_training_mode_and_sequential_backward_counts() -> None:
    """Verify Fix A + B1 + B2 + B3 end-to-end on CPU (zero GPU allocation)."""
    spec = importlib.util.spec_from_file_location(
        "train_unified_omni_rtx5090_gc", REPO_ROOT / "scripts" / "train_unified_omni_rtx5090.py"
    )
    assert spec is not None and spec.loader is not None
    trainer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer_mod)

    torch.manual_seed(202651)
    bb = _GradCkptSpyBackbone(d_model=128, vocab_size=256)
    cfg = UnifiedOmniConfig(
        backbone_name_or_path="unsloth/Qwen4-35B-A3B",
        backbone_model_name="unsloth/Qwen4-35B-A3B",
        backbone_revision="test",
        d_model=128,
        image_size=32,
        patch_size=16,
        video_default_frames=4,
        audio_out_frames=16,
        music_out_frames=24,
        spatial_num_points=16,
    )
    omni = UnifiedOmniBrainModel(bb, cfg)
    tok = _TinyTok()

    # Snapshot initial weights to prove ALL heads (including video_encoder, music_encoder & contrastive log_var) update!
    v_enc_before = next(omni.video_encoder.parameters()).detach().clone()
    m_enc_before = next(omni.music_encoder.parameters()).detach().clone()
    c_proj_before = next(omni.contrastive_proj.parameters()).detach().clone()
    nce_lv_before = omni.wild_cortex.crystallizer.log_vars["contrastive"].detach().clone()

    rep = trainer_mod.train_unified_omni_joint(
        omni,
        tok,
        steps=2,
        lr=5e-3,
        device=torch.device("cpu"),
        use_turbo=True,
        use_wild_brain=True,
        batch_size=2,
    )

    # 1. Exactly 4 grad-enabled backbone passes per step (`out_f` + `zv_m` + `za_m` + `zg_m`),
    #    NOT 7 (`out_txt` is no_grad and `v_p`/`a_p` skip the backbone completely)!
    assert len(bb.train_step_records) == 2 * 4, f"Expected 8 grad-enabled backbone passes, got {len(bb.train_step_records)}"

    # 2. EVERY grad-enabled backbone pass MUST have `backbone.training=True` (checkpointing active!)
    #    AND `nn.Dropout.training=False` (deterministic frozen backbone features)!
    for rec in bb.train_step_records:
        assert rec["backbone_training"] is True, "GradientCheckpointingLayer was silently disabled by backbone.eval()!"
        assert rec["dropout_training"] is False, "Backbone Dropout must stay pinned to eval()!"

    # 3. All 10 homoscedastic precision weights reported & ALL downstream/sensory modules actually trained!
    assert len(rep["homoscedastic_precision_weights"]) == 10
    assert "contrastive" in rep["homoscedastic_precision_weights"]
    assert not torch.equal(v_enc_before, next(omni.video_encoder.parameters()).detach()), "video_encoder did not update!"
    assert not torch.equal(m_enc_before, next(omni.music_encoder.parameters()).detach()), "music_encoder did not update!"
    assert not torch.equal(c_proj_before, next(omni.contrastive_proj.parameters()).detach()), "contrastive_proj did not update!"
    assert not torch.equal(
        nce_lv_before, omni.wild_cortex.crystallizer.log_vars["contrastive"].detach()
    ), "contrastive homoscedastic log_var did not update!"
