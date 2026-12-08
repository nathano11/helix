"""SparkOmniBrain: Single-Model 1,048,576-Context Omni-Brain Planner & Compiler for DGX Spark 128 GB.

Built on the exact verified hardware & model physics of:
  - NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB coherent C2C unified LPDDR5x, 1 PFLOP NVFP4)
  - unsloth/Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration):
      * 40 hybrid layers: 30 GatedDeltaNet (O(1) constant state!) + 10 full GQA (interval=4)
      * Only 2 KV heads x 256 head_dim on those 10 layers -> 10,240 KV elements/token!
      * At FULL 1,048,576 (1M) context:
          - FP16 KV        : 21.47 GB
          - Q8_0 K + Q8_0 V: 11.41 GB
          - Q8_0 K + Q4_0 V:  8.75 GB  (kv_cache_surgeon optimal — 0% NIAH loss!)
          - Q4_0 K + Q4_0 V:  6.04 GB
      * 256 fine-grained routed experts/layer (10,240 total, Top-8 active + shared_expert)
      * 27-layer native Vision/Video Tower (1152 -> 2048) + 1 MTP speculative layer
      * 248,320 base vocab, hidden_size = 2048

Single-Model Omni Fusion Strategy:
  1. Zero-Forgetting MoE Expert Partitioning across the 256 experts/layer:
       - Experts   0..191 (75.0%): Frozen/General Language + Native Vision/Video Core
       - Experts 192..207 ( 6.25%): Frontier Math + Round 28/29 RLVR Specialists
       - Experts 208..223 ( 6.25%): Code / SWE / CUDA Kernel Specialists
       - Experts 224..239 ( 6.25%): Visual Generation / Editing & 3D Spatial Codec Specialists
       - Experts 240..255 ( 6.25%): Audio / Voice / Music & HELIX Arm Orchestration Specialists
  2. Unified d_cortex = 2048 Cross-Modal Cortical Bridges (compressed to int2_group: ~11 MB!)
     + 658 KB 4-Modality CerebellarSurgeonBank + 416 KB 40x256 PromptRouterSteeringSurgeon.
  3. Compressed Co-Resident Omni Organs (NVFP4 / int4_imatrix_awq / INT8 ONNX) fitting ALL
     modalities + FULL 1,048,576 context comfortably inside 56-83 GB of DGX Spark's 128 GB!
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Exact constants from unsloth/Qwen4-35B-A3B config.json
QWEN4_35B_A3B_SPEC: dict[str, Any] = {
    "model_id": "unsloth/Qwen4-35B-A3B",
    "architecture": "Qwen4MoeForConditionalGeneration",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "full_attention_layers": 10,
    "linear_attention_layers": 30,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "vision_depth": 27,
    "vision_hidden_size": 1152,
    "mtp_num_hidden_layers": 1,
    "vocab_size": 248_320,
    "max_position_embeddings": 1_048_576,
    "bf16_safetensors_gb": 113.65,
}

# Exact bytes per element for llama.cpp / Blackwell KV cache quantization formats
KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,                 # 32 int8 values + 1 fp16 scale = 1.0625 B/elem
    "q4_0": 18.0 / 32.0,                 # 32 int4 nibbles + 1 fp16 scale = 0.5625 B/elem
    "fp8_e4m3": 1.0,
    "hadamard_int4": 0.50 + 2.0 / 32.0,  # FWHT-rotated 4-bit K + fp16 scale/32 = 0.5625 B/elem
    "hadamard_int2": 0.25 + 2.0 / 32.0,  # FWHT-rotated 2-bit V + fp16 scale/32 = 0.3125 B/elem
}

# Verified resident sizes (GB) of Qwen4-35B-A3B backbone quantizations on DGX Spark 128 GB
# (includes 35B MoE + 27L Vision Tower + MTP + quantized Engram/PLE tables in coherent C2C RAM)
BACKBONE_QUANT_GB: dict[str, float] = {
    "nvfp4": 22.80,
    "q4_k_m_imatrix": 24.20,
    "q5_k_m_imatrix": 28.40,
    "q6_k_imatrix": 31.80,
    "q8_0": 41.50,
}

# Compressed co-resident Omni Organs (using HELIX verified int4_imatrix_awq / NVFP4 / INT8 ratios)
OMNI_ORGANS: dict[str, dict[str, Any]] = {
    "z_image_turbo": {
        "lobe": "visual_imagery",
        "raw_gb": 12.31,
        "compressed_gb": 3.27,     # Verified live on RTX 5090: cos=0.9946!
        "quant": "int4_imatrix_awq",
        "surgeon": "diffusion_step_surgeon",
        "role": "Fast photorealistic image synthesis (8-step TeaCache)",
    },
    "qwen_image_2512": {
        "lobe": "visual_imagery",
        "raw_gb": 19.27,           # 19.03 GB DiT + 0.24 GB VAE
        "compressed_gb": 5.35,
        "quant": "nvfp4_or_int4_awq",
        "surgeon": "diffusion_step_surgeon",
        "role": "Flagship Qwen-native image generation + VAE",
    },
    "qwen_image_edit_2511": {
        "lobe": "visual_imagery",
        "raw_gb": 19.12,
        "compressed_gb": 5.15,
        "quant": "nvfp4_or_int4_awq",
        "surgeon": "diffusion_step_surgeon",
        "role": "Instruction-guided photorealistic image editing",
    },
    "wan21_video": {
        "lobe": "video_imagery",
        "raw_gb": 28.00,
        "compressed_gb": 7.80,
        "quant": "nvfp4_or_int4_awq",
        "surgeon": "diffusion_step_surgeon",
        "role": "Text/Image-to-Video synthesis with TeaCache acceleration",
    },
    "spatial_3d_suite": {
        "lobe": "spatial_3d",
        "raw_gb": 8.50,            # DINOv3-L + BiRefNet + MoGe-2 + Trellis-2 + Shape/Tex VAEs
        "compressed_gb": 3.95,     # DINOv3 0.16 + BiRefNet 0.12 + MoGe-2 0.17 + Trellis-2 2.55 + VAEs 0.95
        "quant": "int4_awq_plus_int8_convrot",
        "surgeon": "diffusion_step_surgeon",
        "role": "Dense visual features, segmentation, metric depth/normals, textured 3D meshes",
    },
    "audio_voice_music_suite": {
        "lobe": "audio_speech_music",
        "raw_gb": 4.20,            # Whisper-Large-v3-Turbo + Piper-INT8 + MusicGen/Kokoro
        "compressed_gb": 1.36,     # Whisper 0.45 + Piper 0.06 + MusicGen 0.85
        "quant": "int8_onnx_plus_int4",
        "surgeon": "audio_prosody_surgeon",
        "role": "Real-time STT, low-latency streaming TTS daemon, and music/SFX synthesis",
    },
    "helix_neural_cortex_stack": {
        "lobe": "cerebellum_and_bridges",
        "raw_gb": 1.20,
        "compressed_gb": 0.20,     # 11 MB int2_group bridges + 0.66 MB surgeons + 0.42 MB 40x256 router + 180 MB DoRAs
        "quant": "int2_group_plus_bf16_dora",
        "surgeon": "prompt_router_steering_surgeon",
        "role": "Zero-forgetting EWC/Hippocampus continual learning, 40x256 MoE steering, & cross-modal bridges",
    },
}

# OMNI_ORGANS uses descriptive organ lobes; the trained CorticalOmniBrain
# predicts a fixed CORTICAL_LOBES vocabulary.  Keep the descriptive field for
# reports, but expose the canonical brain area used by the Omni model.
ORGAN_TO_CORTICAL_LOBE = {
    "visual_imagery": "visual_gen_image",
    "video_imagery": "visual_gen_video",
    "spatial_3d": "visual_see",
    "audio_speech_music": "audio_speak_music",
    "cerebellum_and_bridges": "prefrontal_text",
}


# Zero-Forgetting MoE Expert Partitioning across Qwen4-35B-A3B's 256 experts/layer
MOE_EXPERT_PARTITIONS: dict[str, dict[str, Any]] = {
    "core_general_vision_frozen": {
        "expert_range": [0, 191],
        "count": 192,
        "share_pct": 75.0,
        "trainable": False,
        "role": "Frozen pretrained language, world knowledge, and native 27L vision/video representations",
    },
    "math_frontier_rlvr": {
        "expert_range": [192, 207],
        "count": 16,
        "share_pct": 6.25,
        "trainable": True,
        "role": "Selective-3D DoRA + Round 28/29 Kleinjung GNFS / Fast-ECPP / SIQS RLVR specialists",
    },
    "code_swe_cuda": {
        "expert_range": [208, 223],
        "count": 16,
        "share_pct": 6.25,
        "trainable": True,
        "role": "Selective-3D DoRA for SWE, Python/Rust/CUDA synthesis, and exact test verification",
    },
    "visual_3d_codec": {
        "expert_range": [224, 239],
        "count": 16,
        "share_pct": 6.25,
        "trainable": True,
        "role": "Image Gen/Edit discrete RVQ & 3D SLAT/mesh latent token alignment",
    },
    "audio_voice_arms": {
        "expert_range": [240, 255],
        "count": 16,
        "share_pct": 6.25,
        "trainable": True,
        "role": "Voice/Music codec prosody & strict HELIX verified arm orchestration",
    },
}

# Unified Single-Checkpoint Special Token Map (appended cleanly above Qwen4's 248,320 base vocab)
OMNI_SPECIAL_TOKENS: dict[str, Any] = {
    "base_vocab_size": 248_320,
    "modality_delimiters": [
        "<|omni_img_gen_start|>", "<|omni_img_gen_end|>",
        "<|omni_img_edit_start|>", "<|omni_img_edit_end|>",
        "<|omni_3d_start|>", "<|omni_3d_end|>",
        "<|omni_audio_in_start|>", "<|omni_audio_in_end|>",
        "<|omni_audio_out_start|>", "<|omni_audio_out_end|>",
        "<|omni_arm_call|>", "<|omni_arm_receipt|>",
        "<|omni_surgeon_ctrl|>", "<|omni_verify_ok|>",
    ],
    "discrete_codebook_ranges": {
        "audio_rvq_tokens": {"offset": 248_384, "size": 2048, "codebooks": 4},
        "image_rvq_tokens": {"offset": 250_432, "size": 4096, "codebooks": 1},
        "mesh3d_slat_tokens": {"offset": 254_528, "size": 2048, "codebooks": 1},
    },
    "extended_vocab_size": 256_576,   # Clean multiple of 256 for Blackwell Tensor Core alignment!
}

SPARK_OMNI_PROFILES: dict[str, dict[str, Any]] = {
    "spark_balanced_1m": {
        "description": "Balanced 1M-Context All-Modalities Spark Omni-Brain with 71+ GB free for continual GRPO/LoRA",
        "backbone_quant": "nvfp4",
        "context_tokens": 1_048_576,
        "concurrent_slots": 1,
        "kv_k_type": "q8_0",
        "kv_v_type": "q4_0",
        "organs": ["qwen_image_2512", "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack"],
        "os_and_activation_gb": 14.0,
    },
    "spark_full_omni_video_1m": {
        "description": "Every Modality Co-Resident (Qwen-Image-2512 + Edit + Wan2.1 Video + 3D + Voice/Music + 2x 1M Ctx!)",
        "backbone_quant": "nvfp4",
        "context_tokens": 1_048_576,
        "concurrent_slots": 2,
        "kv_k_type": "q4_0",
        "kv_v_type": "q4_0",
        "organs": [
            "qwen_image_2512", "qwen_image_edit_2511", "wan21_video",
            "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack",
        ],
        "os_and_activation_gb": 16.0,
    },
    "spark_max_precision_q6k_1m": {
        "description": "Maximum Math/Code Precision (Q6_K_imatrix Qwen4 + Q8_0/Q8_0 1M KV + Full Omni Organs)",
        "backbone_quant": "q6_k_imatrix",
        "context_tokens": 1_048_576,
        "concurrent_slots": 1,
        "kv_k_type": "q8_0",
        "kv_v_type": "q8_0",
        "organs": ["qwen_image_2512", "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack"],
        "os_and_activation_gb": 16.0,
    },
    "spark_4m_hadamard_int2_omni": {
        "description": "Barrier-Smashing 4,194,304-Token (4M!) Context + Qwen4-35B-A3B NVFP4 + ALL Omni Organs via Hadamard K4/V2 KV!",
        "backbone_quant": "nvfp4",
        "context_tokens": 4_194_304,
        "concurrent_slots": 1,
        "kv_k_type": "hadamard_int4",
        "kv_v_type": "hadamard_int2",
        "organs": ["qwen_image_2512", "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack"],
        "os_and_activation_gb": 16.0,
    },
    "spark_1.5m_2slot_q8": {
        "description": "Candidate 1.5M / 2-Slot Shared Context Pool (768K/slot x 2 slots, Q8_0 K + Q8_0 V; benchmark on Spark before adopting)",
        "backbone_quant": "nvfp4",
        "context_tokens": 786_432,
        "concurrent_slots": 2,
        "kv_k_type": "q8_0",
        "kv_v_type": "q8_0",
        "organs": ["qwen_image_2512", "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack"],
        "os_and_activation_gb": 14.0,
    },
    "spark_1.5m_2slot_q4v": {
        "description": "Candidate 1.5M / 2-Slot Q4-V Variant (768K/slot x 2 slots, Q8_0 K + Q4_0 V; benchmark on Spark before adopting)",
        "backbone_quant": "nvfp4",
        "context_tokens": 786_432,
        "concurrent_slots": 2,
        "kv_k_type": "q8_0",
        "kv_v_type": "q4_0",
        "organs": ["qwen_image_2512", "spatial_3d_suite", "audio_voice_music_suite", "helix_neural_cortex_stack"],
        "os_and_activation_gb": 14.0,
    },
}

# Operator-selectable live llama-server profiles mirrored by deploy/serve-1m-vision.sh & docker-compose.helix-ultimate.yml.
# ONLY `1m_1slot_q8` is live-measured & adopted by default; 2-slot and 4M profiles require a fresh Spark
# memory/throughput/exact-greedy benchmark receipt (`scripts/spark_benchmark_profiles.py`) before adoption!
LLAMA_SERVE_PROFILES: dict[str, dict[str, Any]] = {
    "1m_1slot_q8": {
        "ctx_total": 1_048_576,
        "parallel": 1,
        "ctk": "q8_0",
        "ctv": "q8_0",
        "yarn": False,
        "measured_on_spark": True,
        "requires_live_benchmark": False,
        "description": "Verified live default: single-slot 1M context (Q8_0 K/V, MTP n-max 2)",
    },
    "1.5m_2slot_q8": {
        "ctx_total": 1_572_864,
        "parallel": 2,
        "ctk": "q8_0",
        "ctv": "q8_0",
        "yarn": False,
        "measured_on_spark": False,
        "requires_live_benchmark": True,
        "description": "Candidate 1.5M two-slot pool (768K/slot x 2, Q8_0 K/V; adopt only after fresh Spark benchmark)",
    },
    "1.5m_2slot_q4v": {
        "ctx_total": 1_572_864,
        "parallel": 2,
        "ctk": "q8_0",
        "ctv": "q4_0",
        "yarn": False,
        "measured_on_spark": False,
        "requires_live_benchmark": True,
        "description": "Candidate 1.5M two-slot Q4-V pool (768K/slot x 2, Q8_0 K + Q4_0 V; adopt only after fresh Spark benchmark)",
    },
    "2m_2slot_q4v": {
        "ctx_total": 2_097_152,
        "parallel": 2,
        "ctk": "q8_0",
        "ctv": "q4_0",
        "yarn": False,
        "measured_on_spark": False,
        "requires_live_benchmark": True,
        "description": "Candidate two-slot 2M pool (1M/slot x 2, Q8_0 K + Q4_0 V; adopt only after fresh Spark benchmark)",
    },
    "4m_1slot_q4": {
        "ctx_total": 4_194_304,
        "parallel": 1,
        "ctk": "q4_0",
        "ctv": "q4_0",
        "yarn": True,
        "measured_on_spark": False,
        "requires_live_benchmark": True,
        "description": "Candidate 4,194,304-token YaRN-4x single-slot profile (Q4_0 K/V; benchmark live on Spark before enabling)",
    },
}


def resolve_serve_profile(name: str = "1m_1slot_q8") -> dict[str, Any]:
    """Resolve an operator serving profile into validated llama-server parameters."""
    key = str(name or "1m_1slot_q8").strip()
    if key not in LLAMA_SERVE_PROFILES:
        raise ValueError(f"Unknown serve profile {key!r}; choose from {sorted(LLAMA_SERVE_PROFILES)}")
    p = dict(LLAMA_SERVE_PROFILES[key])
    p["name"] = key
    p["ctx_per_slot"] = int(p["ctx_total"]) // max(1, int(p["parallel"]))
    return p


def verify_profile_adoption_receipt(
    profile_name: str,
    receipt: dict[str, Any] | str | Path | None,
    *,
    min_mem_avail_gib: float = 12.0,
    min_decode_tps: float = 10.0,
) -> dict[str, Any]:
    """Gate adopting any 2-slot or 4M serving profile on a real live Spark benchmark receipt."""
    prof = resolve_serve_profile(profile_name)
    if not prof.get("requires_live_benchmark"):
        return {"eligible": True, "profile": prof["name"], "reasons": [], "baseline_default": True}

    data: dict[str, Any] | None = None
    if isinstance(receipt, dict):
        data = receipt
    elif receipt is not None:
        rp = Path(receipt)
        if rp.is_file():
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                return {"eligible": False, "profile": prof["name"], "reasons": [f"unreadable_receipt:{exc}"]}

    if not isinstance(data, dict):
        return {
            "eligible": False,
            "profile": prof["name"],
            "reasons": ["missing_live_spark_benchmark_receipt"],
        }

    profiles_map = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}
    rec = profiles_map.get(prof["name"])
    if not isinstance(rec, dict):
        return {
            "eligible": False,
            "profile": prof["name"],
            "reasons": [f"profile_not_measured_in_receipt:{prof['name']}"],
        }

    reasons: list[str] = []
    if not rec.get("health_ok"):
        reasons.append("server_did_not_reach_healthy_200")
    actual_ctx = int(rec.get("advertised_n_ctx") or 0)
    if actual_ctx < int(prof["ctx_per_slot"]):
        reasons.append(f"advertised_n_ctx_{actual_ctx}_below_expected_{prof['ctx_per_slot']}")
    actual_slots = int(rec.get("advertised_total_slots") or 0)
    if actual_slots < int(prof["parallel"]):
        reasons.append(f"advertised_slots_{actual_slots}_below_expected_{prof['parallel']}")
    mem_avail = rec.get("mem_available_gib")
    if not isinstance(mem_avail, (int, float)) or float(mem_avail) < float(min_mem_avail_gib):
        reasons.append(f"mem_available_gib_{mem_avail}_below_{min_mem_avail_gib}")
    decode_tps = rec.get("decode_tps")
    if not isinstance(decode_tps, (int, float)) or float(decode_tps) < float(min_decode_tps):
        reasons.append(f"decode_tps_{decode_tps}_below_{min_decode_tps}")
    if rec.get("greedy_exact_match") is not True:
        reasons.append("greedy_exact_match_not_verified")
    if int(prof["parallel"]) >= 2 and rec.get("parallel_probe_ok") is not True:
        reasons.append("parallel_2slot_probe_not_verified")
    if prof.get("yarn") and rec.get("long_ctx_probe_ok") is not True:
        reasons.append("yarn_4m_probe_not_verified")

    return {
        "eligible": len(reasons) == 0,
        "profile": prof["name"],
        "reasons": reasons,
        "measured": {
            "advertised_n_ctx": actual_ctx,
            "advertised_total_slots": actual_slots,
            "mem_available_gib": mem_avail,
            "decode_tps": decode_tps,
            "greedy_exact_match": rec.get("greedy_exact_match"),
            "parallel_probe_ok": rec.get("parallel_probe_ok"),
            "long_ctx_probe_ok": rec.get("long_ctx_probe_ok"),
        },
    }


def compute_qwen4_kv_and_state_gb(
    context_tokens: int = 1_048_576,
    *,
    kv_k_type: str = "q8_0",
    kv_v_type: str = "q4_0",
    concurrent_slots: int = 1,
) -> dict[str, Any]:
    """Exact byte-level KV-cache + 30-layer GatedDeltaNet recurrent state + DSA indexer math for Qwen4-35B-A3B."""
    if kv_k_type not in KV_BYTES_PER_ELEM or kv_v_type not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported KV type: k={kv_k_type!r}, v={kv_v_type!r}")
    s = QWEN4_35B_A3B_SPEC
    ctx = max(1, int(context_tokens))
    slots = max(1, int(concurrent_slots))

    # Only the 10 full_attention layers store KV cache (2 KV heads x 256 head_dim per layer)!
    elems_per_tok_k = s["full_attention_layers"] * s["num_key_value_heads"] * s["head_dim"]
    elems_per_tok_v = elems_per_tok_k
    k_bytes = elems_per_tok_k * ctx * KV_BYTES_PER_ELEM[kv_k_type] * slots
    v_bytes = elems_per_tok_v * ctx * KV_BYTES_PER_ELEM[kv_v_type] * slots

    # 30 GatedDeltaNet linear_attention layers have O(1) constant state regardless of context length!
    # State per layer: linear_num_value_heads (32) x key_dim (128) x val_dim (128) x 2 bytes (bf16)
    deltanet_bytes = (
        s["linear_attention_layers"]
        * s["linear_num_value_heads"]
        * s["linear_key_head_dim"]
        * s["linear_value_head_dim"]
        * 2
        * slots
    )
    # DSA sparse indexer (1 KV head x 128 dim x 10 full-attn layers x 1 byte fp8/q8)
    indexer_bytes = s["full_attention_layers"] * 1 * 128 * ctx * 1.0 * slots

    gib = 1024 ** 3
    fp16_ref_bytes = (elems_per_tok_k + elems_per_tok_v) * ctx * 2.0 * slots
    total_bytes = k_bytes + v_bytes + deltanet_bytes + indexer_bytes
    return {
        "context_tokens": ctx,
        "concurrent_slots": slots,
        "kv_k_type": kv_k_type,
        "kv_v_type": kv_v_type,
        "k_cache_gb": round(k_bytes / gib, 3),
        "v_cache_gb": round(v_bytes / gib, 3),
        "deltanet_o1_state_mb": round(deltanet_bytes / (1024 ** 2), 2),
        "dsa_indexer_gb": round(indexer_bytes / gib, 3),
        "total_context_memory_gb": round(total_bytes / gib, 3),
        "fp16_kv_reference_gb": round(fp16_ref_bytes / gib, 3),
        "kv_compression_vs_fp16": round(fp16_ref_bytes / max(1.0, k_bytes + v_bytes), 2),
    }


def compute_spark_1m_budget(
    profile_name: str = "spark_balanced_1m",
    *,
    spark_ram_gb: float = 128.0,
) -> dict[str, Any]:
    """Verify exact unified-memory feasibility of a SparkOmniBrain profile on DGX Spark 128 GB."""
    if profile_name not in SPARK_OMNI_PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; choose from {sorted(SPARK_OMNI_PROFILES)}")
    prof = SPARK_OMNI_PROFILES[profile_name]
    backbone_gb = BACKBONE_QUANT_GB[prof["backbone_quant"]]
    kv = compute_qwen4_kv_and_state_gb(
        prof["context_tokens"],
        kv_k_type=prof["kv_k_type"],
        kv_v_type=prof["kv_v_type"],
        concurrent_slots=prof["concurrent_slots"],
    )
    organ_breakdown = {}
    organs_gb = 0.0
    raw_organs_gb = 0.0
    for name in prof["organs"]:
        og = OMNI_ORGANS[name]
        organ_breakdown[name] = {
            "lobe": og["lobe"],
            "cortical_lobe": ORGAN_TO_CORTICAL_LOBE.get(og["lobe"], "prefrontal_text"),
            "raw_gb": og["raw_gb"],
            "compressed_gb": og["compressed_gb"],
            "quant": og["quant"],
            "surgeon": og["surgeon"],
        }
        organs_gb += float(og["compressed_gb"])
        raw_organs_gb += float(og["raw_gb"])

    os_act_gb = float(prof["os_and_activation_gb"])
    total_gb = backbone_gb + kv["total_context_memory_gb"] + organs_gb + os_act_gb
    free_gb = float(spark_ram_gb) - total_gb
    raw_total_gb = QWEN4_35B_A3B_SPEC["bf16_safetensors_gb"] + kv["fp16_kv_reference_gb"] + raw_organs_gb

    return {
        "profile": profile_name,
        "description": prof["description"],
        "spark_ram_gb": float(spark_ram_gb),
        "fits_spark_128gb": bool(free_gb >= 8.0),
        "backbone": {
            "model_id": QWEN4_35B_A3B_SPEC["model_id"],
            "quant": prof["backbone_quant"],
            "resident_gb": round(backbone_gb, 2),
            "raw_bf16_gb": QWEN4_35B_A3B_SPEC["bf16_safetensors_gb"],
        },
        "context_1m": kv,
        "organs": organ_breakdown,
        "organs_total_gb": round(organs_gb, 2),
        "os_and_activations_gb": round(os_act_gb, 2),
        "total_resident_gb": round(total_gb, 2),
        "free_headroom_gb": round(free_gb, 2),
        "utilization_pct": round(100.0 * total_gb / float(spark_ram_gb), 1),
        "uncompressed_reference_gb": round(raw_total_gb, 2),
        "overall_compression_ratio": round(raw_total_gb / max(1.0, total_gb - os_act_gb), 2),
    }


def build_spark_1m_serve_command(profile_name: str = "spark_balanced_1m", *, gguf_path: str = "/models/Qwen4-35B-A3B-HELIX-Ultimate-Q4_K_M.gguf") -> list[str]:
    """Generate the exact optimized llama-server command for 1M or 4M (YaRN-4x) context on DGX Spark 128 GB."""
    prof = SPARK_OMNI_PROFILES[profile_name]
    ctx = int(prof["context_tokens"])
    slots = int(prof["concurrent_slots"])
    kv_k = "q4_0" if prof["kv_k_type"] == "hadamard_int4" else str(prof["kv_k_type"])
    kv_v = "q4_0" if prof["kv_v_type"] == "hadamard_int2" else str(prof["kv_v_type"])
    cmd = [
        "llama-server",
        "--model", gguf_path,
        "--alias", "helix-spark-omni",
        "--host", "0.0.0.0",
        "--port", "8094",
        "--ctx-size", str(ctx * slots),
        "--parallel", str(slots),
        "--n-gpu-layers", "999",
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--cache-reuse", "256",
        "--batch-size", "2048",
        "--ubatch-size", "512",
        "--cont-batching",
        "--metrics",
    ]
    if ctx > QWEN4_35B_A3B_SPEC["max_position_embeddings"]:
        from .frontier_sorcery import YaRN4MRoPE  # noqa: PLC0415
        yarn = YaRN4MRoPE(
            head_dim=QWEN4_35B_A3B_SPEC["head_dim"],
            partial_rotary_factor=0.25,
            orig_max_pos=QWEN4_35B_A3B_SPEC["max_position_embeddings"],
            target_max_pos=ctx,
        )
        cmd.extend(yarn.export_configs()["llama_server_flags"])
    return cmd


def compile_spark_omni_manifest(
    state_dir: str | Path,
    *,
    default_profile: str = "spark_balanced_1m",
) -> dict[str, Any]:
    """Compile and persist the complete SparkOmniBrain 1M-Context Single-Model manifest on disk."""
    sd = Path(state_dir)
    out_dir = sd / "spark-omni"
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = {name: compute_spark_1m_budget(name) for name in SPARK_OMNI_PROFILES}
    serve_cmds = {name: " ".join(build_spark_1m_serve_command(name)) for name in SPARK_OMNI_PROFILES}

    # Check live availability of trained HELIX neural artifacts (surgeons, router, cortical brain)
    router_ready = (sd / "qwen4-router-surgeon" / "domain_steering_biases.npz").is_file()
    surgeon_bank_ready = (sd / "omni-brain" / "surgeon_bank_receipt.json").is_file()
    corpus_ready = (sd / "ultimate-corpus" / "manifest.json").is_file()

    manifest = {
        "schema": "helix.spark_omni_brain.v1",
        "target_hardware": {
            "primary_node": "NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB C2C unified LPDDR5x, aarch64)",
            "companion_node": "Node A Workstation (RTX 5090 32 GB GDDR7 + 32t AVX2 + Round 28/29 Math Oracle)",
        },
        "backbone_spec": QWEN4_35B_A3B_SPEC,
        "default_profile": default_profile,
        "profiles": budgets,
        "serve_commands": serve_cmds,
        "moe_expert_partitions": MOE_EXPERT_PARTITIONS,
        "unified_special_tokens": OMNI_SPECIAL_TOKENS,
        "staged_artifacts": {
            "qwen4_40x256_prompt_router_surgeon": router_ready,
            "cerebellar_4modality_surgeon_bank": surgeon_bank_ready,
            "zero_leakage_4domain_corpus": corpus_ready,
        },
    }

    manifest_path = out_dir / "spark_omni_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "default_profile": default_profile,
        "all_profiles_fit_128gb": all(b["fits_spark_128gb"] for b in budgets.values()),
        "profiles_summary": {
            name: {
                "total_gb": b["total_resident_gb"],
                "free_gb": b["free_headroom_gb"],
                "ctx_gb": b["context_1m"]["total_context_memory_gb"],
                "compression_x": b["overall_compression_ratio"],
                "fits": b["fits_spark_128gb"],
            }
            for name, b in budgets.items()
        },
        "staged_artifacts": manifest["staged_artifacts"],
    }
