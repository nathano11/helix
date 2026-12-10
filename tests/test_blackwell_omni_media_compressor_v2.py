"""Wave 40D Proof Suite: BlackwellMediaSpecialistCompressorV2 (`2.06 bpw` LUT-2Bit + FP8).

Verifies:
  1. Modality-aware sensitivity partitioning (`classify_media_tensor_tier`) across
     Qwen3-TTS, ACE-Step-1.5, Flux/HunyuanImage, and Hunyuan3D/TRELLIS.2 layouts.
  2. Exact Wave 36A RMSNorm folding + FP8 E4M3fn (`>= 0.999` cosine target, exact
     pre-quant fold identity, LayerNorm-with-bias & QK-norm safety guards).
  3. Wave 38C Adaptive LUT-2Bit 4-level fail-closed escalation (`lut2_stage1` ->
     `lut2_stage2` -> `fp8_e4m3` -> `lossless_passthrough` at `min_oos_cos=0.995`)
     plus exact `PackedLUT2BitWeight` Blackwell `.cubin` layout extraction.
  4. Realistic synthetic HF `.safetensors` checkpoints for BOTH `Qwen3-TTS-1.7B-Base`
     (vocoder + speech_tokenizer + transformer FFN + self/cross-attn) and `ACE-Step-1.5`
     (multi-subfolder audio VAE + DiT blocks):
       - `>= 3.0x` overall & disk compression ratio,
       - `100%` bit-exact FP16/BF16 preservation of vocoder/VAE/embeddings/output heads,
       - `100%` of compressed FFN/Attn weights pass `oos_cos >= 0.995`,
       - Crash-safe `--resume` shard skipping & `config_fingerprint` invalidation,
       - Fail-closed SHA-256 tamper rejection on shards, manifests, and path traversal,
       - Automatic discovery & verification via Wave 35D `MediaSpecialistRegistry` and
         `load_compressed_specialist_weights(..., load_tensors=True)`.
  5. CLI `--help`, `--inspect-only`, `--verify-only`, end-to-end CLI run, fresh-subprocess
     lazy `torch`/`triton`/`safetensors` import audit, strict LF `CR=0`, and zero
     unregistered `HELIX_` tokens.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qwen_learning.blackwell_omni_media_compressor_v2 import (
    CODEC_FP8_E4M3,
    CODEC_LOSSLESS,
    CODEC_LUT2_STAGE1,
    CODEC_LUT2_STAGE2,
    INDEX_FILENAME,
    MEDIA_SPECIALIST_MANIFEST_FILENAME,
    OMNI_MEDIA_COMPAT_MANIFEST_FILENAME,
    TIER_FP8_ATTN_COND,
    TIER_LOSSLESS_FP16,
    TIER_LUT2_FFN,
    BlackwellMediaSpecialistCompressorV2,
    MediaCheckpointIntegrityError,
    MediaCompressorV2Config,
    MediaQualityGateError,
    classify_media_tensor_tier,
    compress_fp8_attn_or_cond_tensor,
    compress_lut2_ffn_tensor,
    dequantize_v2_tensor,
    detect_rmsnorm_fold_groups,
    extract_packed_lut2_weight,
    inspect_media_checkpoint,
    main as cli_main,
    resolve_specialist_output_dir,
    verify_media_specialist_v2_checkpoint,
)
from qwen_learning.compressed_media_specialists_runtime import (
    SpecialistCheckpointIntegrityError,
    load_compressed_specialist_weights,
    verify_compressed_specialist_manifest,
)
from qwen_learning.specialist_model_orchestrator import MediaSpecialistRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_structured_ffn_bf16(rows: int, cols: int, seed: int) -> torch.Tensor:
    """Build a realistic trained DiT/Transformer FFN weight with correlated pair structure."""
    rng = np.random.default_rng(seed)
    half = cols // 2
    base = rng.standard_normal((rows, half)).astype(np.float32) * 0.025
    paired = base * 0.93 + rng.standard_normal((rows, half)).astype(np.float32) * 0.002
    arr = np.stack([base, paired], axis=-1).reshape(rows, cols)
    return torch.from_numpy(arr).to(torch.bfloat16).contiguous()


def _make_dense_ffn_bf16(rows: int, cols: int, seed: int) -> torch.Tensor:
    """Build a dense higher-entropy FFN weight that exercises Stage-1 -> Stage-2 escalation."""
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal((rows, cols)) * 0.025).astype(np.float32)
    return torch.from_numpy(arr).to(torch.bfloat16).contiguous()


def _make_attn_weight(rows: int, cols: int, seed: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    arr = (rng.standard_normal((rows, cols)) * 0.03).astype(np.float32)
    return torch.from_numpy(arr).to(dtype).contiguous()


def _build_synthetic_qwen3_tts_checkpoint(model_dir: Path) -> dict[str, torch.Tensor]:
    """Create a realistic 2-shard synthetic `Qwen3-TTS-1.7B-Base` HF checkpoint.

    Includes:
      - Shard 1 (`talker` transformer): RMSNorms, Self-Attn Q/K/V/O, Cross-Attn Q/K/V/O +
        `cross_attn_norm`, large SwiGLU FFNs (mix of structured Stage-1 & dense Stage-2),
        token embeddings, `codec_head`, `lm_head`.
      - Shard 2 (`vocoder` + `speech_tokenizer`): BigVGAN-style Conv1D vocoder & RVQ audio
        codec tensors that MUST remain 100% bit-exact FP16/BF16!
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    d_model = 128
    d_kv = 64  # Realistic GQA KV projection size (like Qwen3-TTS 1.7B)
    d_ff = 640

    shard1: dict[str, torch.Tensor] = {
        "talker.model.embed_tokens.weight": _make_attn_weight(64, d_model, seed=10, dtype=torch.bfloat16),
        "talker.codec_head.weight": _make_attn_weight(64, d_model, seed=11, dtype=torch.bfloat16),
        "talker.lm_head.weight": _make_attn_weight(64, d_model, seed=12, dtype=torch.bfloat16),
        "talker.model.norm.weight": torch.linspace(0.85, 1.15, d_model, dtype=torch.bfloat16),
    }

    for layer_idx in range(3):
        pref = f"talker.model.layers.{layer_idx}"
        g = torch.linspace(0.8 + 0.05 * layer_idx, 1.25, d_model, dtype=torch.bfloat16)
        shard1[f"{pref}.input_layernorm.weight"] = g.clone()
        shard1[f"{pref}.cross_attn_norm.weight"] = (g * 0.95).to(torch.bfloat16)
        shard1[f"{pref}.post_attention_layernorm.weight"] = (g * 1.05).to(torch.bfloat16)
        shard1[f"{pref}.self_attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        shard1[f"{pref}.self_attn.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)

        for proj_i, (proj, out_d) in enumerate((("q_proj", d_model), ("k_proj", d_kv), ("v_proj", d_kv), ("o_proj", d_model))):
            shard1[f"{pref}.self_attn.{proj}.weight"] = _make_attn_weight(
                out_d, d_model, seed=100 + layer_idx * 20 + proj_i
            )
        for proj_i, (proj, out_d) in enumerate((("q_proj", d_model), ("k_proj", d_kv), ("v_proj", d_kv), ("o_proj", d_model))):
            shard1[f"{pref}.cross_attn.{proj}.weight"] = _make_attn_weight(
                out_d, d_model, seed=200 + layer_idx * 20 + proj_i
            )

        # Layers 0 & 2 use smooth correlated FFNs (Stage-1 2.06 bpw); Layer 1 includes a dense FFN (Stage-2 4.125 bpw)
        if layer_idx != 1:
            shard1[f"{pref}.mlp.gate_proj.weight"] = _make_structured_ffn_bf16(d_ff, d_model, seed=301 + layer_idx * 10)
            shard1[f"{pref}.mlp.up_proj.weight"] = _make_structured_ffn_bf16(d_ff, d_model, seed=302 + layer_idx * 10)
            shard1[f"{pref}.mlp.down_proj.weight"] = _make_structured_ffn_bf16(d_model, d_ff, seed=303 + layer_idx * 10)
        else:
            shard1[f"{pref}.mlp.gate_proj.weight"] = _make_structured_ffn_bf16(d_ff, d_model, seed=311)
            shard1[f"{pref}.mlp.up_proj.weight"] = _make_dense_ffn_bf16(d_ff, d_model, seed=312)
            shard1[f"{pref}.mlp.down_proj.weight"] = _make_structured_ffn_bf16(d_model, d_ff, seed=313)

    # Shard 2: Vocoder + Speech Tokenizer audio codec (STRICT bit-exact FP16/BF16)
    rng = np.random.default_rng(777)
    shard2: dict[str, torch.Tensor] = {
        "vocoder.conv_pre.weight": torch.from_numpy((rng.standard_normal((32, 16, 7)) * 0.05).astype(np.float32)).to(torch.float16),
        "vocoder.conv_pre.bias": torch.from_numpy((rng.standard_normal((32,)) * 0.01).astype(np.float32)).to(torch.float16),
        "vocoder.ups.0.weight": torch.from_numpy((rng.standard_normal((32, 16, 8)) * 0.05).astype(np.float32)).to(torch.float16),
        "vocoder.resblocks.0.convs1.0.weight": torch.from_numpy((rng.standard_normal((16, 16, 3)) * 0.05).astype(np.float32)).to(torch.float16),
        "vocoder.conv_post.weight": torch.from_numpy((rng.standard_normal((1, 16, 7)) * 0.05).astype(np.float32)).to(torch.float16),
        "speech_tokenizer.quantizer.codebook.weight": torch.from_numpy((rng.standard_normal((64, 32)) * 0.1).astype(np.float32)).to(torch.bfloat16),
        "speech_tokenizer.decoder.conv_out.weight": torch.from_numpy((rng.standard_normal((16, 16, 5)) * 0.04).astype(np.float32)).to(torch.bfloat16),
    }

    save_file(shard1, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(model_dir / "model-00002-of-00002.safetensors"))
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_tts", "hidden_size": d_model, "num_hidden_layers": 2}, indent=2) + "\n",
        encoding="utf-8",
    )

    all_raw = {}
    all_raw.update(shard1)
    all_raw.update(shard2)
    return all_raw


def _build_synthetic_ace_step_checkpoint(model_dir: Path) -> dict[str, torch.Tensor]:
    """Create a realistic multi-subfolder synthetic `ACE-Step-1.5` Diffusers/Audio checkpoint.

    Includes:
      - `vae/diffusion_pytorch_model.safetensors`: Audio VAE convs + shared `norm.weight`
        (MUST stay 100% bit-exact FP16/BF16, zero key collision with `transformer/norm.weight`!).
      - `transformer/diffusion_pytorch_model.safetensors`: DiT blocks with RMSNorm, Self-Attn,
        Cross-Attn, Time-Conditioning/AdaLN, large DiT FFNs, and `final_layer.linear.weight`.
    """
    (model_dir / "vae").mkdir(parents=True, exist_ok=True)
    (model_dir / "transformer").mkdir(parents=True, exist_ok=True)
    d_model = 128
    d_ff = 640
    rng = np.random.default_rng(888)

    vae_tensors: dict[str, torch.Tensor] = {
        "encoder.down_blocks.0.conv1.weight": torch.from_numpy((rng.standard_normal((24, 16, 3, 3)) * 0.05).astype(np.float32)).to(torch.float16),
        "quant_conv.weight": torch.from_numpy((rng.standard_normal((24, 24, 1, 1)) * 0.05).astype(np.float32)).to(torch.float16),
        "post_quant_conv.weight": torch.from_numpy((rng.standard_normal((24, 24, 1, 1)) * 0.05).astype(np.float32)).to(torch.float16),
        "decoder.up_blocks.0.conv1.weight": torch.from_numpy((rng.standard_normal((16, 24, 3, 3)) * 0.05).astype(np.float32)).to(torch.float16),
        "conv_out.weight": torch.from_numpy((rng.standard_normal((2, 16, 3, 3)) * 0.04).astype(np.float32)).to(torch.float16),
        "norm.weight": torch.linspace(0.9, 1.1, 16, dtype=torch.float16),
    }

    dit_tensors: dict[str, torch.Tensor] = {
        "norm.weight": torch.linspace(0.95, 1.05, d_model, dtype=torch.bfloat16),
        "time_embed.0.weight": _make_attn_weight(d_model, d_model, seed=401),
        "time_embed.2.weight": _make_attn_weight(d_model, d_model, seed=402),
        "final_layer.linear.weight": _make_attn_weight(32, d_model, seed=403),
    }

    for blk_idx in range(3):
        pref = f"transformer_blocks.{blk_idx}"
        dit_tensors[f"{pref}.norm1.weight"] = torch.linspace(0.85, 1.2, d_model, dtype=torch.bfloat16)
        dit_tensors[f"{pref}.norm2.weight"] = torch.linspace(0.9, 1.15, d_model, dtype=torch.bfloat16)
        dit_tensors[f"{pref}.adaLN_modulation.1.weight"] = _make_attn_weight(d_model, d_model, seed=450 + blk_idx)
        for pi, p in enumerate(("to_q", "to_k", "to_v", "to_out.0")):
            dit_tensors[f"{pref}.attn.{p}.weight"] = _make_attn_weight(d_model, d_model, seed=500 + blk_idx * 10 + pi)
        for pi, p in enumerate(("to_q", "to_k", "to_v", "to_out.0")):
            dit_tensors[f"{pref}.cross_attn.{p}.weight"] = _make_attn_weight(d_model, d_model, seed=600 + blk_idx * 10 + pi)
        # Realistic Diffusers GEGLU DiT FFN: `ff.net.0.proj` (2*d_ff, d_model) + `ff.net.2` (d_model, d_ff)
        dit_tensors[f"{pref}.ff.net.0.proj.weight"] = _make_structured_ffn_bf16(2 * d_ff, d_model, seed=700 + blk_idx * 3)
        dit_tensors[f"{pref}.ff.net.2.weight"] = (
            _make_structured_ffn_bf16(d_model, d_ff, seed=701 + blk_idx * 3)
            if blk_idx != 1
            else _make_dense_ffn_bf16(d_model, d_ff, seed=701 + blk_idx * 3)
        )

    save_file(vae_tensors, str(model_dir / "vae" / "diffusion_pytorch_model.safetensors"))
    save_file(dit_tensors, str(model_dir / "transformer" / "diffusion_pytorch_model.safetensors"))
    (model_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "ACEStepPipeline", "transformer": ["diffusers", "ACEStepDiT"], "vae": ["diffusers", "AudioVAE"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (model_dir / "transformer" / "config.json").write_text(
        json.dumps({"model_type": "ace_step_dit", "hidden_size": d_model, "num_layers": 2}, indent=2) + "\n",
        encoding="utf-8",
    )

    all_raw = {}
    for k, v in vae_tensors.items():
        all_raw[f"vae/{k}"] = v
    for k, v in dit_tensors.items():
        all_raw[f"transformer/{k}"] = v
    return all_raw


class TestModalitySensitivityPartitioning(unittest.TestCase):
    """Verify `classify_media_tensor_tier` across Qwen3-TTS, ACE-Step-1.5, Flux/HunyuanImage, and Hunyuan3D."""

    def test_qwen3_tts_partitioning(self) -> None:
        lossless_cases = [
            ("vocoder.conv_pre.weight", (512, 128, 7), "F16", ""),
            ("vocoder.ups.0.weight", (512, 256, 16), "F16", ""),
            ("speech_tokenizer.decoder.conv_out.weight", (1, 64, 7), "BF16", ""),
            ("talker.model.embed_tokens.weight", (4096, 2048), "BF16", ""),
            ("talker.codec_head.weight", (4096, 2048), "BF16", ""),
            ("talker.lm_head.weight", (32000, 2048), "BF16", ""),
            ("talker.model.layers.0.input_layernorm.weight", (2048,), "BF16", ""),
            ("conv_out.weight", (1, 128, 7), "F16", "vocoder"),
        ]
        for name, shape, dt, sf in lossless_cases:
            with self.subTest(lossless=name):
                dec = classify_media_tensor_tier(name, shape, dt, subfolder=sf, role="voice")
                self.assertEqual(dec.tier, TIER_LOSSLESS_FP16)
                self.assertEqual(dec.target_codec, CODEC_LOSSLESS)
                self.assertTrue(dec.preserve_bit_exact)

        fp8_cases = [
            ("talker.model.layers.0.self_attn.q_proj.weight", (2048, 2048)),
            ("talker.model.layers.0.cross_attn.k_proj.weight", (2048, 2048)),
            ("talker.model.layers.0.cross_attn.v_proj.weight", (2048, 2048)),
            ("talker.model.layers.0.cross_attn.o_proj.weight", (2048, 2048)),
        ]
        for name, shape in fp8_cases:
            with self.subTest(fp8=name):
                dec = classify_media_tensor_tier(name, shape, "BF16", role="voice")
                self.assertEqual(dec.tier, TIER_FP8_ATTN_COND)
                self.assertEqual(dec.target_codec, CODEC_FP8_E4M3)

        lut2_cases = [
            ("talker.model.layers.0.mlp.gate_proj.weight", (6144, 2048)),
            ("talker.model.layers.0.mlp.up_proj.weight", (6144, 2048)),
            ("talker.model.layers.0.mlp.down_proj.weight", (2048, 6144)),
        ]
        for name, shape in lut2_cases:
            with self.subTest(lut2=name):
                dec = classify_media_tensor_tier(name, shape, "BF16", role="voice")
                self.assertEqual(dec.tier, TIER_LUT2_FFN)
                self.assertEqual(dec.target_codec, CODEC_LUT2_STAGE1)

    def test_ace_step_flux_hunyuan3d_partitioning(self) -> None:
        # ACE-Step-1.5
        self.assertEqual(
            classify_media_tensor_tier("decoder.up_blocks.0.conv1.weight", (256, 256, 3, 3), "F16", subfolder="vae", role="music").tier,
            TIER_LOSSLESS_FP16,
        )
        self.assertEqual(
            classify_media_tensor_tier("time_embed.0.weight", (2560, 256), "BF16", subfolder="transformer", role="music").tier,
            TIER_FP8_ATTN_COND,
        )
        self.assertEqual(
            classify_media_tensor_tier("transformer_blocks.4.adaLN_modulation.1.weight", (15360, 2560), "BF16", subfolder="transformer", role="music").tier,
            TIER_FP8_ATTN_COND,
        )
        self.assertEqual(
            classify_media_tensor_tier("transformer_blocks.4.ff.net.0.proj.weight", (10240, 2560), "BF16", subfolder="transformer", role="music").tier,
            TIER_LUT2_FFN,
        )
        self.assertEqual(
            classify_media_tensor_tier("final_layer.linear.weight", (64, 2560), "BF16", subfolder="transformer", role="music").tier,
            TIER_LOSSLESS_FP16,
        )

        # Flux / HunyuanImage DiT
        self.assertEqual(
            classify_media_tensor_tier("double_blocks.0.img_attn.qkv.weight", (9216, 3072), "BF16", role="image").tier,
            TIER_FP8_ATTN_COND,
        )
        self.assertEqual(
            classify_media_tensor_tier("double_blocks.0.img_mlp.0.weight", (12288, 3072), "BF16", role="image").tier,
            TIER_LUT2_FFN,
        )
        self.assertEqual(
            classify_media_tensor_tier("transformer_blocks.0.mlp.gate.weight", (64, 4096), "BF16", role="image").tier,
            TIER_LOSSLESS_FP16,
        )
        self.assertEqual(
            classify_media_tensor_tier("transformer_blocks.0.mlp.experts.up_proj.weight", (8, 512, 256), "BF16", role="image").tier,
            TIER_LUT2_FFN,
        )

        # Hunyuan3D / TRELLIS.2
        self.assertEqual(
            classify_media_tensor_tier("geo_decoder.conv_out.weight", (1, 64, 3, 3, 3), "F16", subfolder="shape_vae", role="3d").tier,
            TIER_LOSSLESS_FP16,
        )
        self.assertEqual(
            classify_media_tensor_tier("blocks.0.cross_attn.to_q.weight", (2048, 2048), "BF16", subfolder="shape_dit", role="3d").tier,
            TIER_FP8_ATTN_COND,
        )
        self.assertEqual(
            classify_media_tensor_tier("blocks.0.mlp.fc1.weight", (8192, 2048), "BF16", subfolder="shape_dit", role="3d").tier,
            TIER_LUT2_FFN,
        )


class TestWave36AFoldingAndWave38CEscalation(unittest.TestCase):
    """Prove exact Wave 36A RMSNorm folding + FP8 and 4-level fail-closed LUT-2Bit escalation."""

    def test_wave36a_rmsnorm_fold_and_fp8_parity(self) -> None:
        rng = np.random.default_rng(36)
        n_rows, k_cols = 128, 128
        w = torch.from_numpy((rng.standard_normal((n_rows, k_cols)) * 0.03).astype(np.float32)).to(torch.bfloat16)
        gamma = torch.linspace(0.6, 1.5, k_cols, dtype=torch.bfloat16)
        x_fit = rng.standard_normal((64, k_cols)).astype(np.float32)
        x_oos = rng.standard_normal((64, k_cols)).astype(np.float32)

        art = compress_fp8_attn_or_cond_tensor(
            w,
            tensor_name="layers.0.cross_attn.q_proj.weight",
            local_name="layers.0.cross_attn.q_proj.weight",
            orig_dtype_str="BF16",
            norm_weight=gamma,
            rmsnorm_unit_offset=False,
            x_fit=x_fit,
            x_oos=x_oos,
            min_oos_cos=0.995,
            target_oos_cos=0.999,
            device="cpu",
        )
        self.assertEqual(art.codec, CODEC_FP8_E4M3)
        self.assertTrue(art.rmsnorm_folded)
        self.assertLess(art.extra_meta["rmsnorm_fold_max_abs_err"], 1e-5)
        self.assertGreaterEqual(art.oos_cos, 0.999)

        # Verify end-to-end folded dequantized matmul against exact W @ (gamma * RMS(x))
        w_deq = dequantize_v2_tensor(art.storage_tensors, art.to_manifest_record("s.safetensors")).numpy().astype(np.float64)
        x64 = x_oos.astype(np.float64)
        x_rms = x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-6)
        y_true = (x_rms * gamma.to(torch.float64).numpy()[None, :]) @ w.to(torch.float64).numpy().T
        y_hat = x_rms @ w_deq.T
        cos_e2e = float(np.dot(y_true.ravel(), y_hat.ravel()) / (np.linalg.norm(y_true) * np.linalg.norm(y_hat)))
        self.assertGreaterEqual(cos_e2e, 0.999)

    def test_detect_rmsnorm_fold_skips_layernorm_with_bias_and_qknorm(self) -> None:
        locs = {
            "layers.0.input_layernorm.weight": {"rel_path": "s.safetensors"},
            "layers.0.input_layernorm.bias": {"rel_path": "s.safetensors"},
            "layers.0.self_attn.q_proj.weight": {"rel_path": "s.safetensors"},
            "layers.0.self_attn.q_norm.weight": {"rel_path": "s.safetensors"},
            "layers.0.cross_attn_norm.weight": {"rel_path": "s.safetensors"},
            "layers.0.cross_attn.q_proj.weight": {"rel_path": "s.safetensors"},
            "layers.0.cross_attn.k_proj.weight": {"rel_path": "s.safetensors"},
        }
        decs = {
            "layers.0.input_layernorm.weight": classify_media_tensor_tier("layers.0.input_layernorm.weight", (64,), "BF16"),
            "layers.0.input_layernorm.bias": classify_media_tensor_tier("layers.0.input_layernorm.bias", (64,), "BF16"),
            "layers.0.self_attn.q_proj.weight": classify_media_tensor_tier("layers.0.self_attn.q_proj.weight", (64, 64), "BF16"),
            "layers.0.self_attn.q_norm.weight": classify_media_tensor_tier("layers.0.self_attn.q_norm.weight", (64,), "BF16"),
            "layers.0.cross_attn_norm.weight": classify_media_tensor_tier("layers.0.cross_attn_norm.weight", (64,), "BF16"),
            "layers.0.cross_attn.q_proj.weight": classify_media_tensor_tier("layers.0.cross_attn.q_proj.weight", (64, 64), "BF16"),
            "layers.0.cross_attn.k_proj.weight": classify_media_tensor_tier("layers.0.cross_attn.k_proj.weight", (64, 64), "BF16"),
        }
        plans = detect_rmsnorm_fold_groups(locs, decs, enable_rmsnorm_folding=True)
        # input_layernorm has a bias -> must NOT be folded!
        self.assertNotIn("layers.0.input_layernorm.weight", plans)
        self.assertNotIn("layers.0.self_attn.q_norm.weight", plans)
        # cross_attn_norm has no bias -> folded ONLY into cross_attn.q_proj (NOT k_proj!)
        self.assertIn("layers.0.cross_attn_norm.weight", plans)
        self.assertEqual(plans["layers.0.cross_attn_norm.weight"].target_tensors, ("layers.0.cross_attn.q_proj.weight",))

    def test_adaptive_lut2_4level_fail_closed_escalation_cascade(self) -> None:
        n_rows, k_cols = 256, 256

        # Level 1: Smooth correlated FFN passes directly at Stage-1 (`2.0625 bpw`)
        w_s1 = _make_structured_ffn_bf16(n_rows, k_cols, seed=101)
        art_s1 = compress_lut2_ffn_tensor(
            w_s1,
            tensor_name="blocks.0.mlp.up_proj.weight",
            local_name="blocks.0.mlp.up_proj.weight",
            min_oos_cos=0.995,
            device="cpu",
            seed=4040,
        )
        self.assertEqual(art_s1.codec, CODEC_LUT2_STAGE1)
        self.assertGreaterEqual(art_s1.oos_cos, 0.995)
        self.assertLessEqual(art_s1.effective_bpw, 2.2)
        self.assertEqual(art_s1.escalations, ())

        # Verify PackedLUT2BitWeight extraction & dequantize bit-exact parity
        rec_s1 = art_s1.to_manifest_record("s.safetensors")
        packed = extract_packed_lut2_weight(art_s1.storage_tensors, rec_s1)
        deq_direct = dequantize_v2_tensor(art_s1.storage_tensors, rec_s1).numpy()
        deq_packed = packed.dequantize(use_f16_codebook=True)
        np.testing.assert_allclose(deq_direct, deq_packed, atol=0.0, rtol=0.0)

        # Level 2: Dense Gaussian FFN under powerlaw activations fails Stage-1 -> auto-escalates to Stage-2 (`4.125 bpw`)
        w_s2 = _make_dense_ffn_bf16(n_rows, k_cols, seed=202)
        art_s2 = compress_lut2_ffn_tensor(
            w_s2,
            tensor_name="blocks.1.mlp.up_proj.weight",
            local_name="blocks.1.mlp.up_proj.weight",
            min_oos_cos=0.995,
            device="cpu",
            seed=4040,
            calibration_mode="powerlaw",
        )
        self.assertEqual(art_s2.codec, CODEC_LUT2_STAGE2)
        self.assertGreaterEqual(art_s2.oos_cos, 0.995)
        self.assertLessEqual(art_s2.effective_bpw, 4.35)
        self.assertTrue(any("lut2_stage2" in e for e in art_s2.escalations))

        # Level 3: High-entropy i.i.d. Gaussian under isotropic activations fails Stage-1 & Stage-2 -> auto-escalates to FP8 (`8.0 bpw`)
        rng = np.random.default_rng(303)
        x_fit_iso = rng.standard_normal((64, k_cols)).astype(np.float32)
        x_oos_iso = rng.standard_normal((64, k_cols)).astype(np.float32)
        art_fp8 = compress_lut2_ffn_tensor(
            w_s2,
            tensor_name="blocks.2.mlp.up_proj.weight",
            local_name="blocks.2.mlp.up_proj.weight",
            x_fit=x_fit_iso,
            x_oos=x_oos_iso,
            min_oos_cos=0.995,
            device="cpu",
            seed=4040,
        )
        self.assertEqual(art_fp8.codec, CODEC_FP8_E4M3)
        self.assertGreaterEqual(art_fp8.oos_cos, 0.995)
        self.assertTrue(any("fp8_e4m3" in e for e in art_fp8.escalations))

        # Level 4: Pathological extreme spike + tiny floor in same row breaks even FP8 -> escalates fail-closed to Lossless
        w_patho = torch.full((64, 128), 1e-4, dtype=torch.float32)
        w_patho[:, 0] = 1e6
        # Evaluate on activations that weight columns 1..127 heavily relative to col 0 so FP8 underflow hurts OOS cos
        x_patho = rng.standard_normal((64, 128)).astype(np.float32)
        x_patho[:, 0] = 1e-10
        art_lossless = compress_lut2_ffn_tensor(
            w_patho,
            tensor_name="blocks.3.mlp.up_proj.weight",
            local_name="blocks.3.mlp.up_proj.weight",
            orig_dtype_str="F32",
            x_fit=x_patho,
            x_oos=x_patho,
            min_oos_cos=0.9999,
            device="cpu",
            seed=4040,
        )
        self.assertEqual(art_lossless.codec, CODEC_LOSSLESS)
        self.assertEqual(art_lossless.oos_cos, 1.0)

        # Fail-closed raise when all fallbacks disabled and gate breached
        with self.assertRaises(MediaQualityGateError):
            compress_lut2_ffn_tensor(
                w_s2,
                tensor_name="blocks.4.mlp.up_proj.weight",
                local_name="blocks.4.mlp.up_proj.weight",
                x_fit=x_fit_iso,
                x_oos=x_oos_iso,
                min_oos_cos=0.999,
                allow_stage2=False,
                allow_fp8_fallback=False,
                allow_lossless_fallback=False,
                device="cpu",
            )


class TestEndToEndFlagshipCheckpointsAndWave35D(unittest.TestCase):
    """End-to-end synthetic `Qwen3-TTS` & `ACE-Step-1.5` compression, tamper rejection, resume & Wave 35D discovery."""

    def test_qwen3_tts_end_to_end_bit_exact_vocoder_resume_tamper_and_wave35d_registry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-w40d-tts-") as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "Qwen3-TTS-1.7B-Base"
            state_dir = root / "state"
            out_dir = resolve_specialist_output_dir(state_dir, "voice", "Qwen3-TTS-1.7B-Base")
            raw_tensors = _build_synthetic_qwen3_tts_checkpoint(raw_dir)

            # 1. Zero-torch inspection
            insp = inspect_media_checkpoint(raw_dir, role="voice")
            self.assertEqual(insp["role"], "voice")
            self.assertEqual(insp["modality_family"], "qwen3_tts")
            self.assertGreater(insp["tier_counts"][TIER_LUT2_FFN], 0)
            self.assertGreater(insp["tier_counts"][TIER_FP8_ATTN_COND], 0)
            self.assertGreater(insp["tier_counts"][TIER_LOSSLESS_FP16], 0)
            self.assertGreaterEqual(insp["rmsnorm_fold_groups"], 4)

            # 2. Compress end-to-end
            cfg = MediaCompressorV2Config(
                role="voice",
                device="cpu",
                min_oos_cos=0.995,
                lut2_group_size=128,
                resume=True,
                verify_after_write=True,
            )
            comp = BlackwellMediaSpecialistCompressorV2(cfg)
            manifest = comp.compress(raw_dir, out_dir)
            s = manifest["summary"]

            # Prove >= 3.0x compression ratio (both payload and on-disk shards!)
            self.assertTrue(s["all_gates_passed"])
            self.assertGreaterEqual(s["compression_ratio_x"], 3.0)
            self.assertGreaterEqual(s["disk_compression_ratio_x"], 3.0)
            self.assertGreaterEqual(s["min_oos_cos_all"], 0.995)
            self.assertGreaterEqual(s["min_oos_cos_fp8"], 0.999)
            self.assertGreater(s["stage1_count"], 0)
            self.assertGreater(s["stage2_escalations"], 0)
            self.assertGreaterEqual(s["rmsnorm_folds_count"], 4)
            self.assertTrue(s["fits_rtx_5090_6gib"])
            self.assertTrue(s["fits_dgx_spark_24gib"])
            self.assertLess(s["peak_ram_mib"], 4.0 * 1024.0)

            # Verify BOTH manifests & index exist
            self.assertTrue((out_dir / MEDIA_SPECIALIST_MANIFEST_FILENAME).is_file())
            self.assertTrue((out_dir / OMNI_MEDIA_COMPAT_MANIFEST_FILENAME).is_file())
            self.assertTrue((out_dir / INDEX_FILENAME).is_file())

            # Prove 100% of vocoder, speech_tokenizer, embeddings & output heads are BIT-EXACT FP16/BF16!
            bundle = load_compressed_specialist_weights(out_dir, device="cpu", load_tensors=True)
            self.assertEqual(bundle.shard_count, 2)
            bit_exact_keys = [
                k for k in raw_tensors
                if k.startswith("vocoder.")
                or k.startswith("speech_tokenizer.")
                or "embed_tokens" in k
                or "codec_head" in k
                or "lm_head" in k
                or k.endswith(".q_norm.weight")
                or k.endswith(".k_norm.weight")
                or k == "talker.model.norm.weight"
            ]
            self.assertGreaterEqual(len(bit_exact_keys), 10)
            for k in bit_exact_keys:
                self.assertIn(k, bundle.tensors)
                self.assertEqual(bundle.tensors[k].dtype, raw_tensors[k].dtype, msg=f"dtype changed for {k}")
                self.assertTrue(torch.equal(bundle.tensors[k], raw_tensors[k]), msg=f"bit-exact mismatch for {k}")
                self.assertTrue(manifest["tensors"][k]["bit_exact_preserved"])
            # Release safetensors mmap handles (Windows) before tamper test mutates the shard on disk
            del bundle
            gc.collect()

            # Prove EVERY compressed FFN & Attention tensor passes oos_cos >= 0.995
            for k, trec in manifest["tensors"].items():
                self.assertGreaterEqual(float(trec["oos_cos"]), 0.995, msg=f"tensor {k} breached OOS gate")

            # 3. Prove Wave 35D `MediaSpecialistRegistry` discovers `<state_dir>/specialists/voice/Qwen3-TTS-1.7B-Base` automatically!
            reg_role = MediaSpecialistRegistry(
                state_dir=state_dir,
                model_root=state_dir / "specialists" / "voice",
                include_host_defaults=False,
            )
            disc = reg_role.discover(verify_compressed=True)
            self.assertIn("qwen3-tts", disc)
            self.assertTrue(disc["qwen3-tts"]["found"])
            self.assertEqual(disc["qwen3-tts"]["checkpoint_kind"], "compressed_helix")
            self.assertTrue(disc["qwen3-tts"]["verified_compressed"])
            self.assertIsNone(disc["qwen3-tts"]["integrity_error"])
            self.assertEqual(Path(disc["qwen3-tts"]["checkpoint_path"]).resolve(), out_dir.resolve())

            # Also verify Wave 35D direct manifest verifier
            w35_rec = verify_compressed_specialist_manifest(out_dir, raise_on_error=True)
            self.assertTrue(w35_rec["verified"])
            self.assertTrue(w35_rec["manifest_sha256_ok"])

            # 4. Prove crash-safe `--resume` skips 100% of shards on identical re-run,
            #    and changing config invalidates config_fingerprint cleanly
            manifest_resume = comp.compress(raw_dir, out_dir)
            self.assertEqual(manifest_resume["summary"]["shards_resumed"], 2)
            self.assertEqual(manifest_resume["summary"]["shards_compressed_this_run"], 0)
            self.assertEqual(manifest_resume["shards"][0]["sha256"], manifest["shards"][0]["sha256"])

            cfg_changed = MediaCompressorV2Config(
                role="voice",
                device="cpu",
                min_oos_cos=0.996,
                lut2_group_size=128,
                resume=True,
                verify_after_write=True,
            )
            self.assertNotEqual(cfg_changed.config_fingerprint(), cfg.config_fingerprint())
            manifest_recomp = BlackwellMediaSpecialistCompressorV2(cfg_changed).compress(raw_dir, out_dir)
            self.assertEqual(manifest_recomp["summary"]["shards_resumed"], 0)
            self.assertEqual(manifest_recomp["summary"]["shards_compressed_this_run"], 2)
            self.assertGreaterEqual(manifest_recomp["summary"]["min_oos_cos_all"], 0.996)

            # 5. Prove SHA-256 tamper rejection (fail-closed!) on shard flip AND manifest edit
            shard_path = out_dir / "model-00001-of-00002.safetensors"
            orig_bytes = shard_path.read_bytes()
            flipped = bytearray(orig_bytes)
            flipped[-1] ^= 0xFF
            shard_path.write_bytes(bytes(flipped))
            try:
                with self.assertRaises(MediaCheckpointIntegrityError):
                    verify_media_specialist_v2_checkpoint(out_dir, raise_on_error=True)
                with self.assertRaises(SpecialistCheckpointIntegrityError):
                    verify_compressed_specialist_manifest(out_dir, raise_on_error=True)
                disc_tampered = reg_role.discover(verify_compressed=True)
                self.assertFalse(disc_tampered["qwen3-tts"]["verified_compressed"])
                self.assertFalse(disc_tampered["qwen3-tts"]["found"])
                self.assertIsNotNone(disc_tampered["qwen3-tts"]["integrity_error"])
            finally:
                shard_path.write_bytes(orig_bytes)

            # Tamper primary manifest field without updating manifest_sha256
            mpath = out_dir / MEDIA_SPECIALIST_MANIFEST_FILENAME
            m_raw = mpath.read_text(encoding="utf-8")
            m_obj = json.loads(m_raw)
            m_obj["summary"]["compression_ratio_x"] = 999.0
            mpath.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
            try:
                with self.assertRaises(MediaCheckpointIntegrityError):
                    verify_media_specialist_v2_checkpoint(out_dir, raise_on_error=True)
            finally:
                mpath.write_text(m_raw, encoding="utf-8")

            # Clean restore verifies again
            self.assertTrue(verify_media_specialist_v2_checkpoint(out_dir, raise_on_error=True)["verified"])

    def test_ace_step_1_5_multi_subfolder_end_to_end_and_wave35d_registry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-w40d-ace-") as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "ACE-Step-1.5"
            state_dir = root / "state"
            out_dir = resolve_specialist_output_dir(state_dir, "music", "ACE-Step-1.5")
            raw_tensors = _build_synthetic_ace_step_checkpoint(raw_dir)

            cfg = MediaCompressorV2Config(
                role="music",
                device="cpu",
                min_oos_cos=0.995,
                lut2_group_size=128,
                resume=True,
                verify_after_write=True,
            )
            manifest = BlackwellMediaSpecialistCompressorV2(cfg).compress(raw_dir, out_dir)
            s = manifest["summary"]

            self.assertEqual(s["role"], "music")
            self.assertEqual(s["modality_family"], "ace_step_1_5")
            self.assertTrue(s["all_gates_passed"])
            self.assertGreaterEqual(s["compression_ratio_x"], 3.0)
            self.assertGreaterEqual(s["disk_compression_ratio_x"], 3.0)
            self.assertGreaterEqual(s["min_oos_cos_all"], 0.995)
            self.assertGreaterEqual(s["rmsnorm_folds_count"], 4)

            # Load ALL shards via Wave 35D loader (proves zero subfolder key collision on `vae/norm.weight` vs `transformer/norm.weight`!)
            bundle = load_compressed_specialist_weights(out_dir, device="cpu", load_tensors=True)
            self.assertEqual(bundle.shard_count, 2)
            self.assertIn("vae/norm.weight", bundle.tensors)
            self.assertIn("transformer/norm.weight", bundle.tensors)

            # Prove 100% of audio VAE & final_layer tensors are bit-exact FP16/BF16!
            for qk, orig_t in raw_tensors.items():
                if qk.startswith("vae/") or "final_layer" in qk or qk == "transformer/norm.weight":
                    self.assertIn(qk, bundle.tensors)
                    self.assertEqual(bundle.tensors[qk].dtype, orig_t.dtype)
                    self.assertTrue(torch.equal(bundle.tensors[qk], orig_t), msg=f"bit-exact mismatch for {qk}")
                    self.assertTrue(manifest["tensors"][qk]["bit_exact_preserved"])

            # Prove every compressed DiT FFN / Attn / Time-Cond tensor passes oos_cos >= 0.995
            for qk, trec in manifest["tensors"].items():
                self.assertGreaterEqual(float(trec["oos_cos"]), 0.995, msg=f"{qk} breached OOS cos")
            self.assertEqual(manifest["tensors"]["transformer/time_embed.0.weight"]["codec"], CODEC_FP8_E4M3)
            self.assertEqual(manifest["tensors"]["transformer/transformer_blocks.0.adaLN_modulation.1.weight"]["codec"], CODEC_FP8_E4M3)

            # Prove Wave 35D `MediaSpecialistRegistry` discovers `ACE-Step-1.5` automatically!
            reg_music = MediaSpecialistRegistry(
                state_dir=state_dir,
                model_root=state_dir / "specialists" / "music",
                include_host_defaults=False,
            )
            disc = reg_music.discover(verify_compressed=True)
            self.assertIn("ace-step-1.5", disc)
            self.assertTrue(disc["ace-step-1.5"]["found"])
            self.assertEqual(disc["ace-step-1.5"]["checkpoint_kind"], "compressed_helix")
            self.assertTrue(disc["ace-step-1.5"]["verified_compressed"])
            self.assertIsNone(disc["ace-step-1.5"]["integrity_error"])

    def test_direct_state_dir_specialists_root_discovery(self) -> None:
        """Verify direct `<state_dir>/specialists/Qwen3-TTS-1.7B-CustomVoice` discovery with only `state_dir`."""
        with tempfile.TemporaryDirectory(prefix="helix-w40d-direct-") as tmp:
            root = Path(tmp)
            raw_dir = root / "raw" / "Qwen3-TTS-1.7B-CustomVoice"
            state_dir = root / "state"
            out_dir = state_dir / "specialists" / "Qwen3-TTS-1.7B-CustomVoice"
            _build_synthetic_qwen3_tts_checkpoint(raw_dir)

            cfg = MediaCompressorV2Config(role="voice", device="cpu", lut2_group_size=128)
            BlackwellMediaSpecialistCompressorV2(cfg).compress(raw_dir, out_dir)

            reg = MediaSpecialistRegistry(state_dir=state_dir, include_host_defaults=False)
            disc = reg.discover(verify_compressed=True)
            self.assertTrue(disc["qwen3-tts"]["found"])
            self.assertTrue(disc["qwen3-tts"]["verified_compressed"])
            self.assertEqual(disc["qwen3-tts"]["checkpoint_kind"], "compressed_helix")

    def test_path_traversal_rejected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-w40d-trav-") as tmp:
            cdir = Path(tmp) / "ckpt"
            cdir.mkdir()
            body = {
                "schema": "helix.media_specialist_compressor.v2",
                "summary": {"all_gates_passed": True, "min_oos_cos_all": 0.999},
                "config": {"min_oos_cos": 0.995},
                "shards": [{"shard_filename": "../escape.safetensors", "shard_bytes": 10, "sha256": "0" * 64}],
            }
            raw_canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            import hashlib

            sha = hashlib.sha256(raw_canon).hexdigest()
            manifest = {**body, "manifest_sha256": sha}
            (cdir / MEDIA_SPECIALIST_MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
            (cdir / OMNI_MEDIA_COMPAT_MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(MediaCheckpointIntegrityError):
                verify_media_specialist_v2_checkpoint(cdir, raise_on_error=True)


class TestCLIAndHygiene(unittest.TestCase):
    """Verify CLI `--help`, end-to-end CLI execution, lazy imports, LF line endings, and zero HELIX_ tokens."""

    def test_cli_help_exits_zero_and_is_zero_torch(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-m", "qwen_learning.blackwell_omni_media_compressor_v2", "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        for flag in ("--model-dir", "--output-dir", "--role", "--device", "--resume", "--inspect-only", "--verify-only"):
            self.assertIn(flag, proc.stdout)

    def test_fresh_subprocess_lazy_imports(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import json, sys\n"
            "import qwen_learning.blackwell_omni_media_compressor_v2 as m\n"
            "res = {k: (k in sys.modules) for k in ('torch', 'triton', 'safetensors')}\n"
            "print(json.dumps(res))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        loaded = json.loads(proc.stdout.strip())
        self.assertEqual(loaded, {"torch": False, "triton": False, "safetensors": False})

    def test_cli_inspect_compress_resume_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="helix-w40d-cli-") as tmp:
            root = Path(tmp)
            raw_dir = root / "Qwen3-TTS-1.7B-Base"
            out_dir = root / "out" / "Qwen3-TTS-1.7B-Base"
            _build_synthetic_qwen3_tts_checkpoint(raw_dir)

            rc_insp = cli_main(["--model-dir", str(raw_dir), "--role", "voice", "--inspect-only", "--json"])
            self.assertEqual(rc_insp, 0)

            rc_comp = cli_main(
                [
                    "--model-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(out_dir),
                    "--role",
                    "voice",
                    "--device",
                    "cpu",
                    "--lut2-group-size",
                    "128",
                    "--resume",
                    "--json",
                ]
            )
            self.assertEqual(rc_comp, 0)

            rc_ver = cli_main(["--verify-only", "--output-dir", str(out_dir), "--json"])
            self.assertEqual(rc_ver, 0)

    def test_strict_lf_and_zero_unregistered_helix_tokens(self) -> None:
        mod_path = REPO_ROOT / "qwen_learning" / "blackwell_omni_media_compressor_v2.py"
        tst_path = REPO_ROOT / "tests" / "test_blackwell_omni_media_compressor_v2.py"
        for p in (mod_path, tst_path):
            raw = p.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, msg=f"CR byte found in {p.name}")
        mod_text = mod_path.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], msg=f"Unexpected HELIX_* tokens in {mod_path.name}: {tokens}")


if __name__ == "__main__":
    unittest.main()
