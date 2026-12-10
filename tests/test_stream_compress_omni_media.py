"""Wave 24A pytest suite: Universal Omni Media Flagship Compressor (`stream_compress_omni_media.py`)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from scripts.stream_compress_omni_media import (
    CheckpointIntegrityError,
    MANIFEST_FILENAME,
    OmniMediaGateError,
    SUPPORTED_PRESETS,
    StreamOmniMediaConfig,
    VERSION,
    _PreadSafetensorsFile,
    build_dry_run_budget_report,
    build_synthetic_omni_media_checkpoint,
    classify_media_tensor,
    dequantize_sensitive_e8_spin8,
    format_budget_human,
    main,
    stream_compress_omni_media,
    unpack_cross_layer_stack_from_dict,
    unpack_sensitive_e8_spin8_from_dict,
    verify_omni_media_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "stream_compress_omni_media.py"
TEST_PATH = Path(__file__).resolve()


# =============================================================================
# 1. Hygiene: Zero-Torch `--dry-run-budget`, Strict LF, Zero Unregistered Tokens
# =============================================================================


def test_dry_run_budget_zero_torch_import_and_rtx_5090_residency() -> None:
    """`--preset all --dry-run-budget --json` MUST NOT import torch/scipy and must fit ALL 6 models on RTX 5090."""
    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "import scripts.stream_compress_omni_media as cli\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = cli.main(['--preset', 'all', '--dry-run-budget', '--json'])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
        "assert 'scipy' not in sys.modules, 'scipy was eagerly imported!'\n"
        "assert 'numpy' not in sys.modules, 'numpy was eagerly imported!'\n"
        "data = json.loads(buf.getvalue())\n"
        "models = data['models']\n"
        "expected = {\n"
        "    'qwen3-tts', 'ace-step-1.5', 'hunyuan3d-2.1',\n"
        "    'trellis-2-4b', 'wan2.2-t2v-a14b', 'hunyuan-image-3.0'\n"
        "}\n"
        "assert set(models.keys()) == expected, set(models.keys())\n"
        "for pid, m in models.items():\n"
        "    assert m['raw_bf16_gb'] > 0.0\n"
        "    assert m['compressed_gib'] > 0.0\n"
        "    assert m['compression_vs_bf16_x'] >= 10.0, (pid, m['compression_vs_bf16_x'])\n"
        "    assert m['hardware_residency']['fits_single_rtx_5090'] is True\n"
        "comb = data['combined_rtx_5090_residency']\n"
        "assert comb['num_flagship_models'] == 6\n"
        "assert comb['total_raw_bf16_gb'] > 250.0\n"
        "assert comb['total_compressed_gib'] < 10.0, comb['total_compressed_gib']\n"
        "assert comb['combined_compression_vs_bf16_x'] >= 25.0\n"
        "assert comb['all_fit_simultaneously_on_single_rtx_5090'] is True\n"
        "assert comb['rtx_5090_headroom_gib'] >= 20.0\n"
        "print(cli.VERSION)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert VERSION in proc.stdout


def test_dry_run_budget_single_presets_and_human_table() -> None:
    """Every individual flagship preset produces valid JSON and readable RTX 5090 residency tables."""
    for preset in SUPPORTED_PRESETS:
        rep = build_dry_run_budget_report(preset=preset)
        assert rep["preset"] == preset
        assert rep["raw_bf16_gb"] > 0.0
        assert rep["compressed_gib"] > 0.0
        assert rep["hardware_residency"]["fits_single_rtx_5090"] is True
        table = format_budget_human(rep)
        assert rep["model_name"] in table
        assert "RTX 5090 32 GB Fit" in table

    all_rep = build_dry_run_budget_report(preset="all")
    all_table = format_budget_human(all_rep)
    for name in (
        "Qwen3-TTS-1.7B",
        "ACE-Step-1.5",
        "Hunyuan3D-2.1",
        "TRELLIS.2-4B",
        "Wan2.2-T2V-A14B",
        "HunyuanImage-3.0-80B-MoE",
        "ALL 6 MODELS COMBINED",
    ):
        assert name in all_table


def test_dry_run_budget_model_dir_zero_torch(tmp_path: Path) -> None:
    """`--dry-run-budget --model-dir <path> --json` scans multi-subfolder `.safetensors` headers with ZERO torch."""
    src_dir = tmp_path / "scan_target"
    build_synthetic_omni_media_checkpoint(
        src_dir,
        dit_layers=4,
        dit_dim=64,
        moe_layers=2,
        moe_experts=8,
        moe_dim=64,
        vocab_size=512,
        include_dual_transformer_moe=True,
        seed=2026,
    )
    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "import scripts.stream_compress_omni_media as cli\n"
        "buf = io.StringIO()\n"
        f"with redirect_stdout(buf):\n"
        f"    rc = cli.main(['--dry-run-budget', '--model-dir', {str(src_dir)!r}, '--json'])\n"
        "assert rc == 0, rc\n"
        "assert 'torch' not in sys.modules, 'torch was imported during --model-dir dry-run!'\n"
        "assert 'scipy' not in sys.modules, 'scipy was imported during --model-dir dry-run!'\n"
        "data = json.loads(buf.getvalue())\n"
        "assert data['has_dual_transformer_moe'] is True\n"
        "counts = data['scanned_tensor_counts_by_lane']\n"
        "assert counts['moe_expert_cube'] > 0\n"
        "assert counts['dit_lie_transport'] > 0\n"
        "assert counts['sensitive_e8_spin8'] > 0\n"
        "assert counts['lossless_passthrough'] > 0\n"
        "assert counts['vocab_embedding'] > 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both CLI script and test suite must use strict LF (zero CR) and zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (SCRIPT_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env tokens in {path}: {env_pat.findall(text)}"


# =============================================================================
# 2. Auto-Architecture Classifier Across All Media Subfolders & Model Families
# =============================================================================


def test_classify_media_tensor_all_flagship_architectures() -> None:
    """`classify_media_tensor` cleanly routes MoE, DiT, Audio, 3D, Text, VAE, Vocoder, and 1D norm patterns."""
    # 1. HunyuanImage-3.0 80B MoE (per-expert 2D + fused 3D + router + attention)
    c_hy_exp2d = classify_media_tensor("model.layers.5.mlp.experts.17.gate_proj.weight", (2048, 4096))
    assert c_hy_exp2d.lane == "moe_expert_cube"
    assert c_hy_exp2d.codec == "wave22c_ultra_squeeze_v3"
    assert c_hy_exp2d.layer_idx == 5
    assert c_hy_exp2d.expert_id == 17
    assert c_hy_exp2d.is_fused_moe_3d is False

    c_hy_exp3d = classify_media_tensor("transformer/layers.3.mlp.experts.down_proj.weight", (64, 4096, 2048))
    assert c_hy_exp3d.lane == "moe_expert_cube"
    assert c_hy_exp3d.is_fused_moe_3d is True
    assert c_hy_exp3d.layer_idx == 3

    c_hy_router = classify_media_tensor("model.layers.5.mlp.gate.weight", (64, 4096))
    assert c_hy_router.lane == "lossless_passthrough"
    assert c_hy_router.is_router_gate is True

    # 2. Wan2.2-T2V-A14B Dual-Expert MoE DiT (`transformer/` + `transformer_2/` + `vae/` + `text_encoder/`)
    c_wan_hi = classify_media_tensor(
        "transformer/blocks.12.ffn.0.weight",
        (13824, 5120),
        has_dual_transformer_moe=True,
    )
    c_wan_lo = classify_media_tensor(
        "transformer_2/blocks.12.ffn.0.weight",
        (13824, 5120),
        has_dual_transformer_moe=True,
    )
    assert c_wan_hi.lane == "moe_expert_cube"
    assert c_wan_lo.lane == "moe_expert_cube"
    assert c_wan_hi.expert_id == 0
    assert c_wan_lo.expert_id == 1
    assert c_wan_hi.group_key == c_wan_lo.group_key  # Paired into ONE shared dual-expert MoE cube!

    c_wan_attn = classify_media_tensor(
        "transformer/blocks.12.self_attn.q.weight",
        (5120, 5120),
        has_dual_transformer_moe=True,
    )
    assert c_wan_attn.lane == "dit_lie_transport"
    assert c_wan_attn.codec == "wave14a_cross_layer_lie_transport"
    assert c_wan_attn.target_cosine == pytest.approx(0.992)

    c_wan_vae_conv3d = classify_media_tensor("vae/decoder.up_blocks.1.resnets.0.conv1.weight", (256, 256, 3, 3, 3))
    assert c_wan_vae_conv3d.lane == "sensitive_e8_spin8"
    assert c_wan_vae_conv3d.codec == "e8_2bit_spin8_hifi"
    assert c_wan_vae_conv3d.target_cosine >= 0.998

    # 3. Hunyuan3D-2.1 (`shape_dit/`, `paint_dit/`, `vae/`)
    c_h3d_shape = classify_media_tensor("shape_dit/double_blocks.4.img_attn.qkv.weight", (6144, 2048))
    c_h3d_paint = classify_media_tensor("paint_dit/single_blocks.9.linear1.weight", (8192, 2048))
    assert c_h3d_shape.lane == "dit_lie_transport"
    assert c_h3d_shape.modality_hint == "dit_3d"
    assert c_h3d_paint.lane == "dit_lie_transport"
    assert c_h3d_paint.modality_hint == "dit_3d"

    # 4. TRELLIS.2-4B (`slat_flow_model/`, `sparse_structure_flow_model/`)
    c_trel = classify_media_tensor("slat_flow_model/blocks.6.cross_attn.to_q.weight", (2048, 2048))
    assert c_trel.lane == "dit_lie_transport"
    assert c_trel.layer_idx == 6

    # 5. ACE-Step-1.5 (`transformer/`, `audio_decoder/`, `text_encoder/`)
    c_ace_dit = classify_media_tensor("transformer/transformer_blocks.8.attn.to_k.weight", (2560, 2560))
    assert c_ace_dit.lane == "dit_lie_transport"
    c_ace_voc = classify_media_tensor("audio_decoder/ups.0.weight", (256, 128, 16))
    assert c_ace_voc.lane == "sensitive_e8_spin8"
    assert c_ace_voc.modality_hint == "vocoder_audio_decoder"
    assert c_ace_voc.target_cosine >= 0.998
    c_ace_bias = classify_media_tensor("audio_decoder/conv_post.bias", (2,))
    assert c_ace_bias.lane == "lossless_passthrough"

    # 6. Qwen3-TTS-1.7B (`talker/`, `speech_tokenizer/`)
    c_tts_blk = classify_media_tensor("talker/model.layers.14.mlp.down_proj.weight", (2048, 6144))
    assert c_tts_blk.lane == "dit_lie_transport"
    assert c_tts_blk.modality_hint == "audio_dit"
    c_tts_emb = classify_media_tensor("talker/model.embed_tokens.weight", (151936, 2048))
    assert c_tts_emb.lane == "vocab_embedding"
    assert c_tts_emb.codec == "wave8c_vocab_ple_e8_tans"
    c_tts_norm = classify_media_tensor("talker/model.layers.14.input_layernorm.weight", (2048,))
    assert c_tts_norm.lane == "lossless_passthrough"
    c_nonfloat = classify_media_tensor("transformer/blocks.0.step_counter", (4, 4), dtype_str="I64")
    assert c_nonfloat.lane == "lossless_passthrough"


# =============================================================================
# 3. End-to-End `--self-test` CLI Gate Verification
# =============================================================================


def test_cli_self_test_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    """`--self-test --device cpu` verifies >= 8x BF16 compression, >=0.992 DiT cos, >=0.998 VAE cos, resume, verify & controls."""
    rc = main(["--self-test", "--device", "cpu"])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)

    assert receipt["self_test_passed"] is True
    s = receipt["compression_summary"]
    assert s["all_gates_passed"] is True
    assert s["compression_vs_bf16_x"] >= 8.0, s["compression_vs_bf16_x"]
    assert s["on_disk_compression_vs_bf16_x"] >= 8.0, s["on_disk_compression_vs_bf16_x"]
    assert s["min_dit_cosine"] >= 0.992, s["min_dit_cosine"]
    assert s["dit_effective_bpw"] <= 1.50, s["dit_effective_bpw"]
    assert s["min_sensitive_cosine"] >= 0.998, s["min_sensitive_cosine"]
    assert s["moe_effective_bpw"] <= 0.25, s["moe_effective_bpw"]
    assert s["min_moe_cosine"] >= 0.985, s["min_moe_cosine"]
    assert s["o_1_streaming_verified"] is True

    assert receipt["resume_check"]["idempotent_skip_all"] is True
    assert receipt["verification_clean"]["verified"] is True
    assert receipt["verification_clean"]["checked_v3_cubes"] >= 1
    assert receipt["verification_clean"]["checked_lie_stacks"] >= 3
    assert receipt["verification_clean"]["checked_hifi_e8"] >= 3
    assert receipt["tamper_negative_control"]["failed_closed"] is True
    assert receipt["white_noise_negative_control"]["moe_honest_fallback"] is True
    assert receipt["white_noise_negative_control"]["dit_honest_fallback"] is True
    assert receipt["white_noise_negative_control"]["moe_fallback_bpw"] >= 0.50


# =============================================================================
# 4. Production Lifecycle: Dual-MoE Diffusers Streaming, Resume, Off-Disk Decode, Tamper & Gate Error
# =============================================================================


def test_production_streaming_dual_moe_resume_crash_recovery_bit_exact_decode_and_tamper(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercises Wan2.2 dual-transformer MoE + DiT + VAE + Vocoder streaming, crash recovery, bit-exact decode & tamper."""
    src_dir = tmp_path / "wan_dual_omni_src"
    out_dir = tmp_path / "wan_dual_omni_out"

    build_synthetic_omni_media_checkpoint(
        src_dir,
        dit_layers=8,
        dit_dim=128,
        moe_layers=4,
        moe_experts=32,
        moe_dim=64,
        vocab_size=1024,
        include_dual_transformer_moe=True,
        seed=2026,
    )

    # 1. Full streaming compression via CLI
    rc1 = main(
        [
            "--model-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--group-layers",
            "8",
            "--dit-stack-layers",
            "16",
            "--json",
        ]
    )
    assert rc1 == 0
    m1 = json.loads(capsys.readouterr().out)
    s1 = m1["summary"]
    assert (out_dir / MANIFEST_FILENAME).is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "model_index.json").is_file()
    assert m1["reader_zero_mmap"] is True
    assert s1["has_dual_transformer_moe"] is True
    assert "transformer_2" in s1["subfolders_discovered"]
    assert s1["all_gates_passed"] is True
    assert s1["compression_vs_bf16_x"] >= 8.0
    assert s1["min_dit_cosine"] >= 0.992
    assert s1["min_sensitive_cosine"] >= 0.998
    assert s1["moe_effective_bpw"] <= 0.25

    # 2. Partial crash-recovery `--resume`: unlink 1 shard -> only that 1 unit recompressed, rest resumed!
    victim_unit = m1["units"][1]
    (out_dir / victim_unit["shard_filename"]).unlink()
    rc2 = main(
        [
            "--model-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--group-layers",
            "8",
            "--dit-stack-layers",
            "16",
            "--resume",
            "--json",
        ]
    )
    assert rc2 == 0
    m2 = json.loads(capsys.readouterr().out)
    assert m2["summary"]["units_compressed_this_run"] == [victim_unit["unit_idx"]]
    assert len(m2["summary"]["units_resumed"]) == m1["summary"]["units_total"] - 1

    # 3. `--verify` pass via CLI
    rc_v = main(["--verify", str(out_dir)])
    assert rc_v == 0
    v_rec = json.loads(capsys.readouterr().out)
    assert v_rec["verified"] is True
    assert v_rec["checked_v3_cubes"] >= 2  # Fused 32-expert MoE + Wan2.2 dual-transformer MoE!
    assert v_rec["checked_lie_stacks"] >= 3
    assert v_rec["checked_hifi_e8"] >= 3

    # 4. Bit-exact off-disk decode determinism (0.0 drift) across Wave 14A Lie stack AND E8-2Bit+Spin(8)!
    from qwen_learning.cross_layer_lie_transport_compressor import reconstruct_cross_layer_stack

    lie_unit = next(u for u in m2["units"] if u["kind"] == "dit_stack")
    with _PreadSafetensorsFile(out_dir / lie_unit["shard_filename"]) as pf:
        l_meta = json.loads(pf.metadata()["helix_omni_lie_stacks"])
        l_tensors = {tk: pf.get_tensor(tk) for tk in pf.keys()}
    l_key, l_spec = next(iter(l_meta.items()))
    pkg_lie = unpack_cross_layer_stack_from_dict(l_tensors, l_key, l_spec["stack_meta"])
    assert pkg_lie.bitstream_sha256 == l_spec["stack_meta"]["bitstream_sha256"]
    r1 = reconstruct_cross_layer_stack(pkg_lie, backend="cpu")
    r2 = reconstruct_cross_layer_stack(pkg_lie, backend="cpu")
    assert max(float((a - b).abs().max().item()) for a, b in zip(r1, r2)) == 0.0

    vae_unit = next(u for u in m2["units"] if u["subfolder"] == "vae")
    with _PreadSafetensorsFile(out_dir / vae_unit["shard_filename"]) as pf:
        h_meta = json.loads(pf.metadata()["helix_omni_hifi_e8"])
        h_tensors = {tk: pf.get_tensor(tk) for tk in pf.keys()}
    h_key, h_spec = next(iter(h_meta.items()))
    pkg_hf = unpack_sensitive_e8_spin8_from_dict(h_tensors, h_key, h_spec["pkg_meta"])
    assert pkg_hf.verify_checksum(raise_on_error=True) is True
    d1 = dequantize_sensitive_e8_spin8(pkg_hf, verify_checksum=True, backend="cpu")
    d2 = dequantize_sensitive_e8_spin8(pkg_hf, verify_checksum=True, backend="cpu")
    assert float((d1 - d2).abs().max().item()) == 0.0

    # 5. `--resume` config mismatch MUST fail closed with ValueError
    bad_resume_cfg = StreamOmniMediaConfig(group_layers=4, dit_stack_layers=16, device="cpu")
    with pytest.raises(ValueError, match="compression settings changed"):
        stream_compress_omni_media(src_dir, out_dir, config=bad_resume_cfg, resume=True)

    # 6. 1-byte shard tamper + manifest tamper MUST fail closed
    shard0 = out_dir / m2["shards"][0]["shard_filename"]
    orig_b = shard0.read_bytes()
    tampered = bytearray(orig_b)
    tampered[-1] ^= 0x01
    shard0.write_bytes(bytes(tampered))
    assert main(["--verify", str(out_dir)]) == 2
    bad_v = json.loads(capsys.readouterr().out)
    assert bad_v["verified"] is False
    assert any("SHA-256 mismatch" in e for e in bad_v["errors"])

    # Restore shard, then tamper manifest
    shard0.write_bytes(orig_b)
    assert verify_omni_media_checkpoint(out_dir, raise_on_error=True)["verified"] is True
    m_path = out_dir / MANIFEST_FILENAME
    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
    m_obj["device_requested"] = "tampered"
    m_path.write_text(json.dumps(m_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(CheckpointIntegrityError, match="manifest_sha256 mismatch"):
        verify_omni_media_checkpoint(out_dir, raise_on_error=True)


def test_fail_closed_gate_breach_rejects_impossible_cosine_and_bpw_targets(tmp_path: Path) -> None:
    """Impossible DiT cosine or MoE b/w gates MUST raise `OmniMediaGateError` fail-closed without silent pass."""
    src_dir = tmp_path / "gate_src"
    build_synthetic_omni_media_checkpoint(
        src_dir,
        dit_layers=4,
        dit_dim=64,
        moe_layers=2,
        moe_experts=8,
        moe_dim=64,
        vocab_size=512,
        seed=2026,
    )
    impossible_dit_cfg = StreamOmniMediaConfig(
        min_dit_cosine=0.99995,
        dit_target_cosine=0.992,
        max_moe_bpw=1.0,
        device="cpu",
        fail_closed=True,
    )
    with pytest.raises(OmniMediaGateError, match="dit_min_cosine"):
        stream_compress_omni_media(src_dir, tmp_path / "gate_out_dit", config=impossible_dit_cfg)

    impossible_moe_cfg = StreamOmniMediaConfig(
        max_moe_bpw=0.05,
        device="cpu",
        fail_closed=True,
    )
    with pytest.raises(OmniMediaGateError, match="moe_bpw"):
        stream_compress_omni_media(src_dir, tmp_path / "gate_out_moe", config=impossible_moe_cfg)
