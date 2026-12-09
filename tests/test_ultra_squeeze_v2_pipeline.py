"""Wave 15A pytest suite: Unified Production "Ultra-Squeeze v2" Streaming Codec Pipeline."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from qwen_learning.ultra_squeeze_v2_pipeline import (
    CheckpointIntegrityError,
    StreamingLayerInput,
    UltraSqueezeV2Config,
    UltraSqueezeV2Pipeline,
    iter_synthetic_hf_moe_stream,
    project_ultra_squeeze_v2_models,
    verify_compressed_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SRC = REPO_ROOT / "qwen_learning" / "ultra_squeeze_v2_pipeline.py"
TEST_SRC = Path(__file__).resolve()


# =============================================================================
# 1. Hygiene: Lazy Torch Import, Strict LF, Zero Unregistered HELIX_* Tokens
# =============================================================================


def test_lazy_torch_import_in_fresh_subprocess() -> None:
    """Importing the pipeline and running whole-model projections MUST NOT import torch."""
    code = (
        "import sys; "
        "import qwen_learning.ultra_squeeze_v2_pipeline as m; "
        "proj = m.project_ultra_squeeze_v2_models(); "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'; "
        "assert proj['models']['Qwen4-35B-A3B']['total_serialized_gib'] < 4.0; "
        "assert proj['models']['Kimi-K3.1-Pro']['total_serialized_gib'] < 110.0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_strict_lf_and_no_unregistered_helix_tokens() -> None:
    """Both source and test files use strict LF (zero CR) and zero HELIX_* env tokens."""
    helix_token = re.compile(r"HELIX_[A-Z0-9_]+")
    for path in (PIPELINE_SRC, TEST_SRC):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert helix_token.findall(text) == [], f"Unexpected HELIX_* token in {path}"


# =============================================================================
# 2. Exact Whole-Model Budget Projections (Qwen4-35B-A3B & Kimi-K3.1-Pro)
# =============================================================================


def test_project_ultra_squeeze_v2_models_exact_budgets() -> None:
    """Verify Qwen4-35B-A3B (< 4.0 GiB, 8x on RTX 5090) and Kimi-K3.1-Pro (< 110 GiB on 1x Spark 128 GB)."""
    proj = project_ultra_squeeze_v2_models()
    models = proj["models"]

    qwen = models["Qwen4-35B-A3B"]
    assert 70.0 <= qwen["bf16_total_gib"] <= 106.0
    assert qwen["total_serialized_gib"] < 4.0
    assert qwen["rtx_5090_32gb_copies_simultaneous"] >= 8
    assert qwen["fits_8x_single_rtx_5090"] is True
    assert qwen["compression_vs_bf16_x"] >= 25.0

    kimi = models["Kimi-K3.1-Pro"]
    assert kimi["total_params_b"] == 2940.0
    assert kimi["native_checkpoint_gb"] == 1561.0
    assert kimi["total_serialized_gib"] < 110.0
    assert kimi["fits_single_spark_128gb_with_1b_kv"] is True
    assert kimi["spark_128gb_headroom_with_1b_kv_gib"] >= 5.0

    # Verify exact additive accounting of breakdown_gib
    for m_data in models.values():
        bd = m_data["breakdown_gib"]
        summed = sum(bd.values())
        assert abs(summed - m_data["total_serialized_gib"]) <= 0.01


# =============================================================================
# 3. End-to-End Streaming Compression + Round-Trip SHA-256 Verification
# =============================================================================


def test_end_to_end_streaming_compression_and_verification(tmp_path: Path) -> None:
    """Stream HF-style MoE + Attention + Hero + Embed + PLE + LM-Head with O(1) RAM and verify all gates."""
    ckpt_dir = tmp_path / "ultra_squeeze_v2_ckpt"
    cfg = UltraSqueezeV2Config(
        motif_dim=16,
        dict_size=128,
        sqa_n_replicas=2,
        sqa_n_sweeps=2,
        sqa_top_frustrated_pairs=6,
        sqa_quench_passes=1,
        heal_steps=16,
        heal_max_experts_per_layer=4,
        max_moe_bpw=0.50,
        min_expert_cosine=0.980,
        min_attention_cosine=0.995,
        min_hero_cosine=0.995,
        min_ple_compression_ratio=20.0,
        seed=2026,
    )
    pipe = UltraSqueezeV2Pipeline(cfg)

    # Wrap generator to prove strictly lazy O(1) streaming (one layer pulled at a time)
    pulled_layers: list[str] = []

    def _tracked_stream():
        for layer in iter_synthetic_hf_moe_stream(
            num_transformer_layers=2,
            num_experts=64,
            hidden_dim=128,
            moe_out_dim=64,
            vocab_size=1024,
            ple_rows=1024,
            hero_expert_ids=(0, 1),
            white_noise_moe=False,
            seed=2026,
        ):
            pulled_layers.append(layer.layer_name)
            yield layer

    manifest = pipe.compress_layer_stream(_tracked_stream(), ckpt_dir, model_name="synthetic-qwen4-mini")
    summary = manifest["summary"]

    # 1. All 5 layers streamed (embed + 2 transformer blocks + ple + lm_head)
    assert len(pulled_layers) == 5
    assert summary["num_layers"] == 5
    assert summary["all_gates_passed"] is True
    assert summary["o1_streaming_verified"] is True
    assert summary["white_noise_fallback_layers"] == []

    # 2. Strict quality & bit-rate gates
    assert summary["moe_effective_bpw"] is not None
    assert summary["moe_effective_bpw"] < 0.50
    assert summary["mean_expert_cosine"] >= 0.980
    assert summary["mean_attention_cosine"] >= 0.995
    assert summary["mean_hero_cosine"] >= 0.995
    assert summary["ple_compression_ratio"] >= 20.0

    # Verify 0-SVD on every Vocab/PLE/LM-Head tensor
    for entry in manifest["layers"]:
        for tc in entry["tensor_codecs"]:
            if tc["tensor_class"] in ("embedding", "ple", "lm_head"):
                assert tc["extra"]["svd_count"] == 0
                assert tc["compression_ratio"] >= 20.0

    # 3. Round-trip SHA-256 + `.safetensors` schema/finiteness verification
    receipt = verify_compressed_checkpoint(ckpt_dir, raise_on_error=True, verify_tensors=True)
    assert receipt["verified"] is True
    assert receipt["checked_layers"] == 5
    assert receipt["checked_shards"] == 5
    assert receipt["checked_tensors"] > 0
    assert receipt["errors"] == []

    # 4. Plug measured MoE & PLE bit rates into whole-model budget projector
    measured_ple_bpw = 16.0 / float(summary["ple_compression_ratio"])
    proj = project_ultra_squeeze_v2_models(
        moe_cold_bpw=float(summary["moe_effective_bpw"]),
        ple_bpw=measured_ple_bpw,
    )
    assert proj["models"]["Qwen4-35B-A3B"]["total_serialized_gib"] < 4.0


# =============================================================================
# 4. Negative Controls: White-Noise Entropy Honesty & Tampered SHA-256 Rejection
# =============================================================================


def test_negative_control_white_noise_moe_honest_entropy_fallback(tmp_path: Path) -> None:
    """i.i.d. white-noise MoE experts MUST be rejected from sub-0.5-bit motif compression cleanly."""
    import torch

    ckpt_dir = tmp_path / "white_noise_ckpt"
    g = torch.Generator(device="cpu").manual_seed(777)
    w_noise = torch.randn((32, 64, 128), generator=g, dtype=torch.float32) * 0.05
    x_noise = torch.randn((32, 128), generator=g, dtype=torch.float32)

    layer = StreamingLayerInput(
        layer_id=0,
        layer_name="model.layers.noise_ctrl",
        layer_kind="moe_transformer_block",
        tensors={"moe_experts": w_noise},
        activations={"moe": x_noise},
    )

    pipe = UltraSqueezeV2Pipeline(UltraSqueezeV2Config(seed=777))
    manifest = pipe.compress_layer_stream([layer], ckpt_dir, model_name="white-noise-control")
    entry = manifest["layers"][0]
    tc = entry["tensor_codecs"][0]

    assert entry["white_noise_fallback"] is True
    assert tc["white_noise_fallback"] is True
    assert tc["codec"] == "honest_entropy_e8_fallback"
    assert tc["bits_per_weight"] >= 1.0  # Honest entropy rate — NEVER fake sub-0.5 b/w!
    assert tc["extra"]["noise_diagnostic"]["is_white_noise"] is True
    assert manifest["summary"]["white_noise_fallback_layers"] == ["model.layers.noise_ctrl"]

    # Honest fallback checkpoint must still pass SHA-256 integrity verification
    receipt = verify_compressed_checkpoint(ckpt_dir, raise_on_error=True)
    assert receipt["verified"] is True


def test_negative_control_tampered_shard_and_manifest_fail_closed(tmp_path: Path) -> None:
    """Corrupting a single byte in a `.safetensors` shard or `manifest.json` MUST fail closed."""
    import torch

    ckpt_dir = tmp_path / "tamper_ckpt"
    g = torch.Generator(device="cpu").manual_seed(123)
    w_ple = torch.randn((512, 128), generator=g, dtype=torch.float32) * 0.04
    layer = StreamingLayerInput(
        layer_id=0,
        layer_name="model.ple_test",
        layer_kind="ple",
        tensors={"ple_table": w_ple},
    )

    pipe = UltraSqueezeV2Pipeline(UltraSqueezeV2Config(seed=123))
    manifest = pipe.compress_layer_stream([layer], ckpt_dir)
    assert verify_compressed_checkpoint(ckpt_dir)["verified"] is True

    # 1. Tamper 1 byte of the `.safetensors` shard -> must raise CheckpointIntegrityError!
    shard_path = ckpt_dir / manifest["layers"][0]["shard_filename"]
    orig_bytes = shard_path.read_bytes()
    corrupted = bytearray(orig_bytes)
    corrupted[-1] ^= 0xFF
    shard_path.write_bytes(bytes(corrupted))

    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_compressed_checkpoint(ckpt_dir, raise_on_error=True)

    soft = verify_compressed_checkpoint(ckpt_dir, raise_on_error=False)
    assert soft["verified"] is False
    assert any("SHA-256 mismatch" in e for e in soft["errors"])

    # 2. Restore shard, then tamper `manifest.json` -> must raise CheckpointIntegrityError!
    shard_path.write_bytes(orig_bytes)
    manifest_path = ckpt_dir / "manifest.json"
    m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_obj["summary"]["bits_per_weight"] = 0.01
    manifest_path.write_text(json.dumps(m_obj, indent=2) + "\n", encoding="utf-8", newline="\n")

    with pytest.raises(CheckpointIntegrityError, match="manifest_sha256 mismatch"):
        verify_compressed_checkpoint(ckpt_dir, raise_on_error=True)


def test_negative_control_fail_closed_on_impossible_gate(tmp_path: Path) -> None:
    """Pipeline MUST fail closed when a quality or bit-rate gate is breached."""
    import torch

    ckpt_dir = tmp_path / "gate_breach_ckpt"
    g = torch.Generator(device="cpu").manual_seed(42)
    w_ple = torch.randn((512, 128), generator=g, dtype=torch.float32) * 0.04
    layer = StreamingLayerInput(
        layer_id=0,
        layer_name="model.ple_gate_test",
        layer_kind="ple",
        tensors={"ple_table": w_ple},
    )

    # Demand an impossible 500x compression ratio on PLE
    strict_cfg = UltraSqueezeV2Config(
        min_ple_compression_ratio=500.0,
        fail_closed_on_gate_breach=True,
        seed=42,
    )
    pipe = UltraSqueezeV2Pipeline(strict_cfg)
    with pytest.raises(CheckpointIntegrityError, match="gate breach"):
        pipe.compress_layer_stream([layer], ckpt_dir)
