"""Regression tests for Sentinel Review #1 fixes (#2, #3, #4, #6).

Covers:
  - #2: deploy/helix-sudoers pairs /usr/bin/systemctl and /bin/systemctl for all managed units incl. helix-worker@*
  - #3: scripts/spark_deploy.sh refreshes pre-existing sleep/node-b .service units and disables timers when not opted in
  - #4: scripts/verify_spark_omni_checkpoint.py fails honestly on missing full safetensors (--check-full-backbone),
        corrupt tokenizer.json / tokenizer_config.json, require_tokenizer=True, and 0 comparable NVFP4 tensors
  - #6: scripts/spark_sleep_maintenance.sh & scripts/spark_node_b_maintenance.sh resolve Python consistently for
        both lease and training commands, and never start llama.service on EXIT if LLAMA_WAS_ACTIVE=0
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig  # noqa: E402
import verify_spark_omni_checkpoint as verify_mod  # noqa: E402
from verify_spark_omni_checkpoint import verify_portable_unified_checkpoint  # noqa: E402


class _MiniBackbone(nn.Module):
    def __init__(self, d_model: int = 64, vocab: int = 64) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "hidden_size": d_model,
                "to_dict": lambda self: {"_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct"},
                "save_pretrained": lambda self, out: (Path(out) / "config.json").write_text(
                    json.dumps({"_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "hidden_size": d_model}),
                    encoding="utf-8",
                ),
            },
        )()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, *, inputs_embeds, attention_mask=None, labels=None):
        h = F.silu(self.proj(inputs_embeds))
        return {"hidden_states": h, "logits": self.lm_head(h), "loss": None}


def _make_portable_ckpt(ckpt_dir: Path, *, include_full_backbone: bool = False) -> Path:
    torch.manual_seed(13)
    omni = UnifiedOmniBrainModel(
        _MiniBackbone(d_model=64),
        UnifiedOmniConfig(
            backbone_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
            backbone_revision="rev-sentinel-test",
            d_model=64,
            image_size=32,
            patch_size=16,
            audio_n_mels=80,
            audio_out_frames=16,
            spatial_num_points=16,
            contrastive_dim=32,
            zimage_cond_dim=128,
            meta_queries=4,
            max_context_tokens=4_194_304,
        ),
    )
    omni.save_unified_checkpoint(
        ckpt_dir,
        include_full_backbone=include_full_backbone,
        export_nvfp4_cortical=True,
    )
    return ckpt_dir


def test_2_helix_sudoers_has_both_usr_bin_and_bin_systemctl_for_all_units() -> None:
    raw = (REPO_ROOT / "deploy" / "helix-sudoers").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    text = raw.decode("utf-8")
    for unit in (
        "llama.service",
        "helix.service",
        "helix-autonomy.service",
        "helix-omni-gateway.service",
        "helix-split-brain-learner.service",
        "helix-worker@*",
    ):
        assert f"/usr/bin/systemctl stop {unit}" in text or f"/usr/bin/systemctl start {unit}" in text
        assert f"/bin/systemctl stop {unit}" in text or f"/bin/systemctl start {unit}" in text
        assert f"/usr/bin/systemctl is-active {unit}" in text
        assert f"/bin/systemctl is-active {unit}" in text


def test_3_spark_deploy_refreshes_existing_ungated_sleep_and_node_b_units() -> None:
    raw = (REPO_ROOT / "scripts" / "spark_deploy.sh").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert 'elif [ -f "$SYSTEMD/helix-sleep.service" ]; then' in text
    assert "systemctl disable --now helix-sleep.timer" in text
    assert 'elif [ -f "$SYSTEMD/helix-node-b-train.service" ]; then' in text
    assert "systemctl disable --now helix-node-b-train.timer" in text
    assert "install_unit \"$ROOT/deploy/helix-split-brain-learner.service\" helix-split-brain-learner.service" in text
    assert "systemctl restart helix-split-brain-learner.service" in text
    for summary_unit in ("helix-omni-gateway.service", "helix-split-brain-learner.service", "helix-sync.timer"):
        assert summary_unit in text
    if shutil.which("bash"):
        res = subprocess.run(["bash", "-n"], input=raw, capture_output=True)
        assert res.returncode == 0, res.stderr.decode(errors="replace")


def test_4_verify_checkpoint_catches_missing_full_backbone_broken_tokenizer_and_zero_nvfp4_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. --check-full-backbone must FAIL when unified_omni_model_bf16.safetensors is absent
    ckpt_no_full = _make_portable_ckpt(tmp_path / "ckpt-no-full", include_full_backbone=False)
    rep_missing_full = verify_portable_unified_checkpoint(
        ckpt_no_full,
        device="cpu",
        check_full_backbone=True,
        min_nvfp4_cosine=0.98,
    )
    assert rep_missing_full["ok"] is False
    assert "full_safetensors_missing" in rep_missing_full["errors"]

    # 2. require_tokenizer=True must FAIL when no tokenizer files exist
    rep_req_tok = verify_portable_unified_checkpoint(
        ckpt_no_full,
        device="cpu",
        require_tokenizer=True,
        min_nvfp4_cosine=0.98,
    )
    assert rep_req_tok["ok"] is False
    assert "tokenizer_files_missing" in rep_req_tok["errors"]

    # 3. Corrupt tokenizer.json must FAIL instead of exiting ok=True
    (ckpt_no_full / "tokenizer.json").write_text("{corrupt-json", encoding="utf-8")
    rep_bad_tok = verify_portable_unified_checkpoint(ckpt_no_full, device="cpu", min_nvfp4_cosine=0.98)
    assert rep_bad_tok["ok"] is False
    assert any(err.startswith("tokenizer_load_failed:") for err in rep_bad_tok["errors"])
    (ckpt_no_full / "tokenizer.json").unlink()

    # 4. Corrupt tokenizer_config.json must FAIL
    (ckpt_no_full / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
    rep_bad_cfg = verify_portable_unified_checkpoint(ckpt_no_full, device="cpu", min_nvfp4_cosine=0.98)
    assert rep_bad_cfg["ok"] is False
    assert any(err.startswith("tokenizer_config_invalid_json:") for err in rep_bad_cfg["errors"])
    (ckpt_no_full / "tokenizer_config.json").unlink()

    # 5. Disjoint NVFP4 vs BF16 tensor keys (0 compared tensors) must FAIL instead of defaulting mean_cos=1.0
    monkeypatch.setattr(
        verify_mod,
        "unpack_nvfp4_cortical_state_dict",
        lambda _p: {"unrelated.tensor": torch.ones((16, 16), dtype=torch.bfloat16)},
    )
    rep_zero_overlap = verify_portable_unified_checkpoint(ckpt_no_full, device="cpu", min_nvfp4_cosine=0.98)
    assert rep_zero_overlap["ok"] is False
    assert rep_zero_overlap["nvfp4_conversion_check"]["compared_tensors"] == 0
    assert rep_zero_overlap["nvfp4_conversion_check"]["passes_threshold"] is False
    assert "nvfp4_conversion_no_comparable_tensors" in rep_zero_overlap["errors"]


def test_6_maintenance_wrappers_resolve_python_and_only_restore_stopped_llama() -> None:
    for rel in (
        "scripts/spark_sleep_maintenance.sh",
        "scripts/spark_node_b_maintenance.sh",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"{rel} must be strict LF"
        text = raw.decode("utf-8")
        assert "resolve_python()" in text
        assert "RUN_PYTHON=$(resolve_python)" in text
        assert '"$RUN_PYTHON" -B' in text
        # Must NOT blindly start llama.service when LLAMA_WAS_ACTIVE=0
        assert 'if [ "$LLAMA_WAS_ACTIVE" = 1 ] || ! unit_active llama.service' not in text
        assert 'if [ "$LLAMA_WAS_ACTIVE" = 1 ]; then' in text
        if shutil.which("bash"):
            res = subprocess.run(["bash", "-n"], input=raw, capture_output=True)
            assert res.returncode == 0, f"{rel}: {res.stderr.decode(errors='replace')}"
