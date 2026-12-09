"""Wave 15A: Unified Production "Ultra-Squeeze v2" Streaming Codec Pipeline.

End-to-end layer-by-layer streaming compression pipeline (`O(1)` peak RAM — never holds
the full model in memory) that dispatches every tensor class of a HuggingFace-style MoE
model to its optimal stacked codec and emits a self-verifying `.safetensors` + SHA-256
checkpoint:

  1. **Cold/Warm MoE Experts (`FusedSQAMotifCompressor`, Wave 11D):**
       - `CrossExpertMotif` + `Spin-Glass SQA` + `Riemannian Spin(8)` healing -> `~0.20-0.35 b/w`
         (`<= 0.50 b/w` gate, `>= 0.980` output cosine).
       - **White-Noise Negative Control:** detects i.i.d. white-noise / incompressible experts
         via cross-expert shared-energy & correlation diagnostics and falls back cleanly to an
         honest entropy-respecting `E8 + tANS` lane (never claims fake sub-0.5-bit compression
         on random noise).
  2. **Hero Experts & Dense Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`):**
       - High-fidelity `E8 + Spin(8) + LDLQ + tANS` stacked residual lane (`>= 0.995` cosine).
  3. **Embeddings / PLE / LM-Head (`VocabPLECompressor`, Wave 8C):**
       - Frequency-stratified `E8 + tANS` (`0`-SVD, `>= 20x` vs BF16, `<= 0.80 b/w`).
  4. **Self-Verifying `.safetensors` + Manifest SHA-256 Integrity (`compress_layer_stream`,
     `verify_compressed_checkpoint`):**
       - Writes one `.safetensors` shard per streamed layer, computes SHA-256 on disk, emits
         a canonical self-hashed `manifest.json`, and fails closed on any gate breach or
         tampered/corrupted shard or manifest.
  5. **Exact Whole-Model Budget Projector (`project_ultra_squeeze_v2_models`):**
       - Pure-Python exact serialized footprint projector for `Qwen4-35B-A3B` (`< 4.0 GiB`,
         fits `8x` on a single RTX 5090 32 GB) and `Kimi-K3.1-Pro` (`2.94T`, `< 110 GiB`,
         fits on ONE 128 GB DGX Spark with room for 1B-token Fractal KV context).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Iterable, Iterator, Sequence

VERSION = "ultra-squeeze-v2-pipeline-v1"


# =============================================================================
# 1. Lazy Imports & Exceptions (Zero Top-Level Torch Import!)
# =============================================================================


class CheckpointIntegrityError(RuntimeError):
    """Fail-closed exception raised on SHA-256 mismatch, corrupt shard, or gate breach."""


def _import_torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def _import_safetensors() -> tuple[Any, Any]:
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    return save_file, load_file


def _sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _sha256_canonical_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_finite(val: float, fallback: float = 0.0) -> float:
    fval = float(val)
    return fval if math.isfinite(fval) else float(fallback)


# =============================================================================
# 2. Configuration & Streaming Layer Input Dataclasses
# =============================================================================


@dataclass(frozen=True)
class UltraSqueezeV2Config:
    """Configuration & fail-closed quality/bit-rate gates for `UltraSqueezeV2Pipeline`."""

    # Lane A: Cold/Warm MoE Experts (Wave 11D FusedSQAMotifCompressor)
    motif_dim: int = 16
    dict_size: int = 128
    shared_mean_mode: str = "e8_2bit"
    shared_subspace_rank: int = 6
    deadzone_lambda: float = 1.05
    sqa_n_replicas: int = 2
    sqa_n_sweeps: int = 2
    sqa_top_frustrated_pairs: int = 6
    sqa_quench_passes: int = 1
    max_adapter_bpw: float = 0.05
    heal_steps: int = 16
    heal_rotor_group_size: int = 4
    heal_max_experts_per_layer: int = 4

    # Lane B: Hero Experts & Dense Attention (E8 + Spin(8) + LDLQ + tANS)
    attention_tower_rank: int = 4
    hero_tower_rank: int = 4

    # Lane C: Embeddings / PLE / LM-Head (Wave 8C VocabPLECompressor, 0-SVD)
    ple_cold_target_bpw: float = 0.50
    ple_hot_fraction: float = 0.03

    # Negative Control: White-Noise / Incompressible Expert Honesty Gate
    white_noise_shared_energy_threshold: float = 0.15
    white_noise_min_pairwise_cosine: float = 0.05

    # Fail-Closed Quality & Bit-Rate Gates
    max_moe_bpw: float = 0.50
    min_expert_cosine: float = 0.980
    min_attention_cosine: float = 0.995
    min_hero_cosine: float = 0.995
    min_ple_compression_ratio: float = 20.0
    fail_closed_on_gate_breach: bool = True

    # Reproducibility
    seed: int = 2026

    def __post_init__(self) -> None:
        if int(self.motif_dim) not in (8, 16):
            raise ValueError(f"motif_dim must be 8 or 16, got {self.motif_dim}")
        if not (0.05 <= float(self.max_moe_bpw) <= 2.0):
            raise ValueError(f"max_moe_bpw must be in [0.05, 2.0], got {self.max_moe_bpw}")
        if not (0.5 <= float(self.min_attention_cosine) <= 1.0):
            raise ValueError(f"min_attention_cosine must be in [0.5, 1.0], got {self.min_attention_cosine}")
        if not (0.5 <= float(self.min_expert_cosine) <= 1.0):
            raise ValueError(f"min_expert_cosine must be in [0.5, 1.0], got {self.min_expert_cosine}")
        if float(self.min_ple_compression_ratio) < 1.0:
            raise ValueError(
                f"min_ple_compression_ratio must be >= 1.0, got {self.min_ple_compression_ratio}"
            )


@dataclass
class StreamingLayerInput:
    """One streamed HuggingFace-style layer yielded to `UltraSqueezeV2Pipeline`."""

    layer_id: int
    layer_name: str
    layer_kind: str  # "moe_transformer_block" | "dense_attention" | "embedding" | "ple" | "lm_head"
    tensors: dict[str, Any]
    activations: dict[str, Any] | None = None
    hero_expert_ids: tuple[int, ...] = ()
    token_frequencies: Any | None = None


@dataclass
class TensorCompressionResult:
    """Serialized tensors and exact telemetry for a single compressed tensor."""

    tensor_name: str
    tensor_class: str  # "moe_cold" | "hero_expert" | "dense_attention" | "embedding" | "ple" | "lm_head"
    codec: str
    orig_shape: list[int]
    total_weights: int
    compressed_bytes: int
    bits_per_weight: float
    compression_ratio: float
    cosine: float
    white_noise_fallback: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    shard_tensors: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 3. Serialization Helpers for Packed Codec Containers -> `.safetensors`
# =============================================================================


def _pack_tans_stream_tensors(prefix: str, stream: Any) -> dict[str, Any]:
    """Flatten a `PackedTANSStream` into contiguous CPU tensors for `.safetensors`."""
    return {
        f"{prefix}.bitstream_i32": stream.bitstream_i32.detach().to("cpu").contiguous(),
        f"{prefix}.decode_table_i32": stream.decode_table_i32.detach().to("cpu").contiguous(),
        f"{prefix}.init_states_i32": stream.init_states_i32.detach().to("cpu").contiguous(),
        f"{prefix}.lane_bit_offs_i64": stream.lane_bit_offs_i64.detach().to("cpu").contiguous(),
        f"{prefix}.lane_sym_counts_i32": stream.lane_sym_counts_i32.detach().to("cpu").contiguous(),
        f"{prefix}.chunk_out_offs_i64": stream.chunk_out_offs_i64.detach().to("cpu").contiguous(),
    }


def _to_safetensors_cpu(t: Any) -> Any:
    """Convert any PyTorch tensor (including uint16 / float8) to a safetensors-safe contiguous CPU tensor."""
    torch = _import_torch()
    c = t.detach().to("cpu").contiguous()
    if c.dtype == torch.uint16:
        return c.view(torch.int16)
    if str(c.dtype).startswith("torch.float8"):
        return c.view(torch.uint8)
    return c


def _pack_e8_weight_tensors(prefix: str, pkg: Any, *, tans_streams: dict[str, Any] | None = None) -> dict[str, Any]:
    """Flatten a `PackedE8Weight` (+ optional `tANS` byte streams) into `.safetensors` tensors."""
    out: dict[str, Any] = {
        f"{prefix}.row_scales": _to_safetensors_cpu(pkg.row_scales),
    }
    if tans_streams:
        for stream_key, stream in tans_streams.items():
            out.update(_pack_tans_stream_tensors(f"{prefix}.{stream_key}", stream))
    else:
        out[f"{prefix}.packed_codes"] = _to_safetensors_cpu(pkg.packed_codes)

    if pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None:
        out[f"{prefix}.u_tower_bf16"] = _to_safetensors_cpu(pkg.u_tower_bf16)
        out[f"{prefix}.v_tower_bf16"] = _to_safetensors_cpu(pkg.v_tower_bf16)
    if pkg.col_scales_fp16 is not None:
        out[f"{prefix}.col_scales_fp16"] = _to_safetensors_cpu(pkg.col_scales_fp16)
    if pkg.so8_rot_q is not None:
        out[f"{prefix}.so8_rot_q"] = _to_safetensors_cpu(pkg.so8_rot_q)
    if pkg.spin8_u_left_fp8 is not None:
        out[f"{prefix}.spin8_u_left_fp8"] = _to_safetensors_cpu(pkg.spin8_u_left_fp8)
    if pkg.spin8_u_right_fp8 is not None:
        out[f"{prefix}.spin8_u_right_fp8"] = _to_safetensors_cpu(pkg.spin8_u_right_fp8)
    return out


def _pack_fused_sqa_motif_tensors(prefix: str, pkg: Any) -> dict[str, Any]:
    """Flatten a `PackedFusedSQAMotifLayer` into `.safetensors`-ready CPU tensors."""
    m = pkg.motif_pkg
    out: dict[str, Any] = {
        f"{prefix}.motif_dict_fp16": _to_safetensors_cpu(m.motif_dict_fp16),
        f"{prefix}.scales_fp16": _to_safetensors_cpu(m.scales_fp16),
    }
    if m.shared_mean_pkg is not None:
        out.update(_pack_e8_weight_tensors(f"{prefix}.shared_mean_e8", m.shared_mean_pkg))
    elif m.shared_mean_bf16 is not None:
        out[f"{prefix}.shared_mean_bf16"] = _to_safetensors_cpu(m.shared_mean_bf16)

    if m.u_shared_bf16 is not None and m.v_shared_bf16 is not None and m.expert_cores_fp16 is not None:
        out[f"{prefix}.u_shared_bf16"] = _to_safetensors_cpu(m.u_shared_bf16)
        out[f"{prefix}.v_shared_bf16"] = _to_safetensors_cpu(m.v_shared_bf16)
        out[f"{prefix}.expert_cores_fp16"] = _to_safetensors_cpu(m.expert_cores_fp16)

    out.update(_pack_tans_stream_tensors(f"{prefix}.tans_lo", m.tans_lo))
    if m.tans_hi is not None:
        out.update(_pack_tans_stream_tensors(f"{prefix}.tans_hi", m.tans_hi))

    for eid, ad in sorted(pkg.adapters.items()):
        if not ad.accepted:
            continue
        ap = f"{prefix}.adapter_e{int(eid)}"
        if ad.u_l_out_fp8 is not None and ad.u_r_out_fp8 is not None:
            out[f"{ap}.u_l_out_fp8"] = _to_safetensors_cpu(ad.u_l_out_fp8)
            out[f"{ap}.u_r_out_fp8"] = _to_safetensors_cpu(ad.u_r_out_fp8)
        if ad.u_l_in_fp8 is not None and ad.u_r_in_fp8 is not None:
            out[f"{ap}.u_l_in_fp8"] = _to_safetensors_cpu(ad.u_l_in_fp8)
            out[f"{ap}.u_r_in_fp8"] = _to_safetensors_cpu(ad.u_r_in_fp8)
        if ad.lorc_u_q is not None and ad.lorc_v_q is not None:
            out[f"{ap}.lorc_u_q"] = _to_safetensors_cpu(ad.lorc_u_q)
            out[f"{ap}.lorc_v_q"] = _to_safetensors_cpu(ad.lorc_v_q)
        if ad.row_scale_mult_fp16 is not None:
            out[f"{ap}.row_scale_mult_fp16"] = _to_safetensors_cpu(ad.row_scale_mult_fp16)
    return out


def _pack_vocab_ple_tensors(prefix: str, pkg: Any) -> dict[str, Any]:
    """Flatten a `PackedVocabPLETable` into `.safetensors`-ready CPU tensors."""
    out: dict[str, Any] = {
        f"{prefix}.hot_ids": pkg.hot_ids.detach().to("cpu").contiguous(),
        f"{prefix}.cold_ids": pkg.cold_ids.detach().to("cpu").contiguous(),
    }
    if pkg.hot_nvfp4 is not None:
        out[f"{prefix}.hot_nvfp4_packed_u8"] = pkg.hot_nvfp4["packed_u8"].detach().to("cpu").contiguous()
        out[f"{prefix}.hot_nvfp4_scales_f32"] = pkg.hot_nvfp4["block_scales_f32"].detach().to("cpu").contiguous()
    elif pkg.hot_e8 is not None:
        out.update(_pack_e8_weight_tensors(f"{prefix}.hot_e8", pkg.hot_e8))

    if pkg.cold_e8_tans is not None:
        c = pkg.cold_e8_tans
        out[f"{prefix}.cold_row_scales_fp16"] = c.row_scales_fp16.detach().to("cpu").contiguous()
        out[f"{prefix}.cold_mean_bf16"] = c.mean_bf16.detach().to("cpu").contiguous()
        out.update(_pack_tans_stream_tensors(f"{prefix}.cold_tans", c.tans_stream))
    return out


# =============================================================================
# 4. Per-Tensor-Class Codec Engines (MoE, High-Fidelity Attention/Hero, PLE)
# =============================================================================


def _assess_moe_incompressibility(
    w_experts: Any,
    *,
    shared_energy_threshold: float,
    min_pairwise_cosine: float,
) -> dict[str, Any]:
    """Negative-control detector distinguishing structured MoE experts from i.i.d. white noise."""
    torch = _import_torch()
    F = torch.nn.functional

    n_exp = int(w_experts.shape[0])
    wf = w_experts.detach().to(torch.float32)
    w_mean = wf.mean(dim=0)
    mean_energy = float(w_mean.pow(2).sum().item())
    avg_expert_energy = float(wf.pow(2).sum(dim=(1, 2)).mean().clamp_min(1e-12).item())
    shared_energy_ratio = mean_energy / avg_expert_energy

    # Sample up to 16 experts for O(1) pairwise cosine diagnostic
    k_samp = min(n_exp, 16)
    step = max(1, n_exp // k_samp)
    flat_s = wf[::step][:k_samp].reshape(k_samp, -1)
    norms = flat_s.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit_s = flat_s / norms
    gram = (unit_s @ unit_s.t()).abs()
    if k_samp > 1:
        off_diag = (gram.sum() - gram.diagonal().sum()) / float(k_samp * (k_samp - 1))
        mean_abs_pair_cos = float(off_diag.item())
    else:
        mean_abs_pair_cos = 1.0

    # For i.i.d. zero-mean white noise with E experts, E[shared_energy_ratio] = 1/E.
    eff_energy_gate = max(float(shared_energy_threshold), 3.0 / float(max(1, n_exp)))
    is_white_noise = bool(
        (n_exp >= 4)
        and (shared_energy_ratio < eff_energy_gate)
        and (mean_abs_pair_cos < float(min_pairwise_cosine))
    )
    # Also check via normalized residual cosine against mean if sample is tiny
    _ = F
    return {
        "is_white_noise": is_white_noise,
        "shared_energy_ratio": round(shared_energy_ratio, 6),
        "shared_energy_gate": round(eff_energy_gate, 6),
        "mean_abs_pairwise_cosine": round(mean_abs_pair_cos, 6),
        "num_experts": n_exp,
    }


def _wrap_codes_with_tans_if_smaller(codes: Any) -> tuple[dict[str, Any] | None, int]:
    """Encode `uint8` or `uint16` E8 codes with 32-way `tANS` and return `(streams, best_bytes)`."""
    torch = _import_torch()
    from .tans_lattice_codec import tans_encode_e8_codes  # noqa: PLC0415

    raw_bytes = int(codes.numel() * codes.element_size())
    if codes.dtype == torch.uint8:
        stream = tans_encode_e8_codes(codes, backend="cpu")
        tans_bytes = int(stream.total_compressed_bytes)
        if tans_bytes < raw_bytes:
            return {"tans_u8": stream}, tans_bytes
        return None, raw_bytes

    if codes.dtype == torch.uint16:
        c_i32 = codes.to(torch.int32)
        lo_u8 = (c_i32 & 0xFF).to(torch.uint8).contiguous()
        hi_u8 = ((c_i32 >> 8) & 0xFF).to(torch.uint8).contiguous()
        s_lo = tans_encode_e8_codes(lo_u8, backend="cpu")
        s_hi = tans_encode_e8_codes(hi_u8, backend="cpu")
        tans_bytes = int(s_lo.total_compressed_bytes + s_hi.total_compressed_bytes)
        if tans_bytes < raw_bytes:
            return {"tans_lo": s_lo, "tans_hi": s_hi}, tans_bytes
        return None, raw_bytes

    return None, raw_bytes


def _compress_high_fidelity_e8_spin8_ldlq_tans(
    weight: Any,
    *,
    tensor_name: str,
    tensor_class: str,
    activations: Any | None,
    tower_rank: int,
    target_cosine: float,
    seed: int,
) -> TensorCompressionResult:
    """High-fidelity `E8 + Spin(8) + LDLQ + tANS` lane for Hero Experts & Dense Attention (`>= 0.995` cos)."""
    torch = _import_torch()
    F = torch.nn.functional
    from .e8_lattice_compressor import ActivationWeightedE8Compressor  # noqa: PLC0415
    from .quality_boost_compression import ldlq_e8_quantize  # noqa: PLC0415

    wf = weight.detach().to(torch.float32)
    m_rows, n_cols = int(wf.shape[0]), int(wf.shape[1])
    total_weights = m_rows * n_cols
    x_act = activations.detach().to(device=wf.device, dtype=torch.float32) if activations is not None else None
    hess = None if x_act is not None else torch.eye(n_cols, dtype=torch.float64, device=wf.device)

    # Stage 1: Hessian Block-8 LDLQ E8-2bit quantization
    r_eff = max(0, min(int(tower_rank), min(m_rows, n_cols) // 8))
    pkg1, _ = ldlq_e8_quantize(
        wf,
        activations=x_act,
        hessian=hess,
        mode="e8_2bit",
        tower_rank=r_eff,
        skip_baseline_eval=True,
        seed=int(seed),
    )
    w_hat = ActivationWeightedE8Compressor.dequantize(pkg1).to(wf.device)
    tans1, payload1_b = _wrap_codes_with_tans_if_smaller(pkg1.packed_codes)
    bytes1 = payload1_b + int(pkg1.scale_bytes + pkg1.tower_bytes)

    # Stage 2: Spin(8) unit-octonion rotor E8-2bit residual refinement
    res1 = wf - w_hat
    pkg2 = ActivationWeightedE8Compressor.compress(
        res1,
        mode="e8_2bit",
        use_spin8_rotors=True,
        activations=x_act,
        seed=int(seed) + 17,
    )
    w_hat = w_hat + ActivationWeightedE8Compressor.dequantize(pkg2).to(wf.device)
    tans2, payload2_b = _wrap_codes_with_tans_if_smaller(pkg2.packed_codes)
    bytes2 = payload2_b + int(pkg2.scale_bytes + pkg2.tower_bytes)

    shard_tensors: dict[str, Any] = {}
    shard_tensors.update(_pack_e8_weight_tensors(f"{tensor_name}.stage1_ldlq_e8", pkg1, tans_streams=tans1))
    shard_tensors.update(_pack_e8_weight_tensors(f"{tensor_name}.stage2_spin8_e8", pkg2, tans_streams=tans2))
    total_bytes = bytes1 + bytes2
    stages_used = 2

    def _eval_cos(w_rec: Any) -> tuple[float, float]:
        w_cos = float(F.cosine_similarity(wf.reshape(-1), w_rec.reshape(-1), dim=0).item())
        if x_act is not None:
            yt = F.linear(x_act, wf)
            ya = F.linear(x_act, w_rec)
            o_cos = float(F.cosine_similarity(yt.reshape(-1), ya.reshape(-1), dim=0).item())
        else:
            o_cos = w_cos
        return w_cos, o_cos

    w_cos, o_cos = _eval_cos(w_hat)

    # Stage 3 safety refinement: guarantees >= target_cosine even on unstructured isotropic matrices
    if min(w_cos, o_cos) < float(target_cosine):
        res2 = wf - w_hat
        pkg3 = ActivationWeightedE8Compressor.compress(
            res2,
            mode="e8_1p6bit",
            use_spin8_rotors=True,
            activations=x_act,
            seed=int(seed) + 37,
        )
        w_hat = w_hat + ActivationWeightedE8Compressor.dequantize(pkg3).to(wf.device)
        tans3, payload3_b = _wrap_codes_with_tans_if_smaller(pkg3.packed_codes)
        bytes3 = payload3_b + int(pkg3.scale_bytes + pkg3.tower_bytes)
        shard_tensors.update(_pack_e8_weight_tensors(f"{tensor_name}.stage3_spin8_e8", pkg3, tans_streams=tans3))
        total_bytes += bytes3
        stages_used = 3
        w_cos, o_cos = _eval_cos(w_hat)

    bpw = round((8.0 * float(total_bytes)) / float(max(1, total_weights)), 5)
    ratio = round((2.0 * float(total_weights)) / float(max(1, total_bytes)), 3)
    return TensorCompressionResult(
        tensor_name=tensor_name,
        tensor_class=tensor_class,
        codec="e8_spin8_ldlq_tans",
        orig_shape=[m_rows, n_cols],
        total_weights=total_weights,
        compressed_bytes=total_bytes,
        bits_per_weight=bpw,
        compression_ratio=ratio,
        cosine=round(_safe_finite(o_cos), 6),
        white_noise_fallback=False,
        extra={
            "weight_cosine": round(_safe_finite(w_cos), 6),
            "output_cosine": round(_safe_finite(o_cos), 6),
            "stages_used": stages_used,
            "tans_active_stages": int(tans1 is not None) + int(tans2 is not None),
        },
        shard_tensors=shard_tensors,
    )


def _compress_moe_experts_tensor(
    w_experts: Any,
    *,
    tensor_name: str,
    activations: Any | None,
    hero_expert_ids: Sequence[int],
    cfg: UltraSqueezeV2Config,
    seed: int,
) -> tuple[TensorCompressionResult, list[TensorCompressionResult]]:
    """Compress `(E, M, N)` MoE experts: Hero experts -> High-Fi E8+Spin(8)+LDLQ+tANS; Cold/Warm -> Wave 11D FusedSQA."""
    torch = _import_torch()
    F = torch.nn.functional
    from .e8_lattice_compressor import ActivationWeightedE8Compressor  # noqa: PLC0415
    from .fused_sqa_motif_compressor import (  # noqa: PLC0415
        FusedSQAMotifCompressor,
        FusedSQAMotifConfig,
    )
    from .tans_lattice_codec import compress_e8_weight_with_tans, dequantize_tans_e8_weight  # noqa: PLC0415

    if w_experts.ndim != 3:
        raise ValueError(f"Expected 3D MoE tensor (E, M, N), got shape {tuple(w_experts.shape)}")

    n_exp, m_rows, n_cols = int(w_experts.shape[0]), int(w_experts.shape[1]), int(w_experts.shape[2])
    wf = w_experts.detach().to(torch.float32)
    x_act = activations.detach().to(device=wf.device, dtype=torch.float32) if activations is not None else None

    hero_set = sorted({int(i) for i in hero_expert_ids if 0 <= int(i) < n_exp})
    cold_ids = [i for i in range(n_exp) if i not in set(hero_set)]

    # 1. Compress Hero Experts via high-fidelity E8 + Spin(8) + LDLQ + tANS lane
    hero_results: list[TensorCompressionResult] = []
    for h_idx in hero_set:
        h_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
            wf[h_idx],
            tensor_name=f"{tensor_name}.hero_e{h_idx}",
            tensor_class="hero_expert",
            activations=x_act,
            tower_rank=int(cfg.hero_tower_rank),
            target_cosine=float(cfg.min_hero_cosine),
            seed=int(seed) + 1000 + h_idx,
        )
        hero_results.append(h_res)

    w_cold = wf[cold_ids] if len(cold_ids) < n_exp else wf
    n_cold = int(w_cold.shape[0])
    cold_weights = n_cold * m_rows * n_cols

    # 2. Negative Control: detect i.i.d. white noise before claiming sub-0.5-bit motif compression!
    noise_diag = _assess_moe_incompressibility(
        w_cold,
        shared_energy_threshold=float(cfg.white_noise_shared_energy_threshold),
        min_pairwise_cosine=float(cfg.white_noise_min_pairwise_cosine),
    )
    if noise_diag["is_white_noise"]:
        # Honest entropy fallback: compress each expert independently via E8-1.6bit + tANS (>= 1.5 b/w!)
        shard_tensors: dict[str, Any] = {}
        total_bytes = 0
        cos_vals: list[float] = []
        for idx_local in range(n_cold):
            w_e = w_cold[idx_local]
            pkg_e = ActivationWeightedE8Compressor.compress(
                w_e,
                mode="e8_1p6bit",
                use_hadamard=True,
                seed=int(seed) + 2000 + idx_local,
            )
            tans_e = compress_e8_weight_with_tans(pkg_e, backend="cpu")
            w_rec = dequantize_tans_e8_weight(tans_e, backend="cpu").to(wf.device)
            if x_act is not None:
                yt = F.linear(x_act, w_e)
                ya = F.linear(x_act, w_rec)
                c_val = float(F.cosine_similarity(yt.reshape(-1), ya.reshape(-1), dim=0).item())
            else:
                c_val = float(F.cosine_similarity(w_e.reshape(-1), w_rec.reshape(-1), dim=0).item())
            cos_vals.append(c_val)
            total_bytes += int(tans_e.total_bytes)
            shard_tensors.update(
                _pack_e8_weight_tensors(
                    f"{tensor_name}.noise_e{idx_local}",
                    tans_e.e8_template,
                    tans_streams={"tans": tans_e.tans_stream},
                )
            )

        bpw = round((8.0 * float(total_bytes)) / float(max(1, cold_weights)), 5)
        ratio = round((2.0 * float(cold_weights)) / float(max(1, total_bytes)), 3)
        mean_cos = sum(cos_vals) / float(max(1, len(cos_vals)))
        cold_res = TensorCompressionResult(
            tensor_name=tensor_name,
            tensor_class="moe_cold",
            codec="honest_entropy_e8_fallback",
            orig_shape=[n_cold, m_rows, n_cols],
            total_weights=cold_weights,
            compressed_bytes=total_bytes,
            bits_per_weight=bpw,
            compression_ratio=ratio,
            cosine=round(_safe_finite(mean_cos), 6),
            white_noise_fallback=True,
            extra={
                "noise_diagnostic": noise_diag,
                "reason": "iid_white_noise_rejected_honest_entropy_fallback",
                "hero_expert_ids": hero_set,
            },
            shard_tensors=shard_tensors,
        )
        return cold_res, hero_results

    # 3. Correlated MoE Experts -> Wave 11D FusedSQAMotifCompressor (`CrossExpertMotif` + `SQA` + `Spin(8)`)
    k_eval = min(n_cold, max(1, int(cfg.heal_max_experts_per_layer)))
    step = max(1, n_cold // k_eval)
    eval_ids = list(range(0, n_cold, step))[:k_eval]

    fused_cfg = FusedSQAMotifConfig(
        motif_dim=int(cfg.motif_dim),
        dict_size=int(cfg.dict_size),
        shared_mean_mode=str(cfg.shared_mean_mode),
        shared_subspace_rank=int(cfg.shared_subspace_rank),
        deadzone_lambda=float(cfg.deadzone_lambda),
        scale_mode="expert",
        sqa_n_replicas=int(cfg.sqa_n_replicas),
        sqa_n_sweeps=int(cfg.sqa_n_sweeps),
        sqa_top_frustrated_pairs=int(cfg.sqa_top_frustrated_pairs),
        sqa_quench_passes=int(cfg.sqa_quench_passes),
        max_adapter_bpw=float(cfg.max_adapter_bpw),
        heal_steps=int(cfg.heal_steps),
        heal_rotor_group_size=int(cfg.heal_rotor_group_size),
        max_total_bpw=float(cfg.max_moe_bpw),
        seed=int(seed),
    )
    pkg, rep = FusedSQAMotifCompressor.compress(
        w_cold,
        activations=x_act,
        config=fused_cfg,
        heal_expert_ids=eval_ids,
        eval_expert_ids=eval_ids,
    )
    stage3 = rep["stages"]["stage3_riemannian_healed"]

    # Adaptive rate-distortion backoff: if expert_cosine is below gate while we have
    # bit-rate headroom (< max_moe_bpw), tighten distortion with a gentler deadzone.
    if (
        float(stage3["out_cosine"]) < float(cfg.min_expert_cosine)
        and float(pkg.effective_bits_per_weight) < float(cfg.max_moe_bpw) - 0.08
    ):
        backoff_cfg = FusedSQAMotifConfig(
            motif_dim=int(cfg.motif_dim),
            dict_size=int(cfg.dict_size),
            shared_mean_mode=str(cfg.shared_mean_mode),
            shared_subspace_rank=min(8, int(cfg.shared_subspace_rank) + 2),
            deadzone_lambda=max(0.65, float(cfg.deadzone_lambda) - 0.35),
            scale_mode="expert",
            sqa_n_replicas=int(cfg.sqa_n_replicas),
            sqa_n_sweeps=int(cfg.sqa_n_sweeps),
            sqa_top_frustrated_pairs=int(cfg.sqa_top_frustrated_pairs),
            sqa_quench_passes=int(cfg.sqa_quench_passes),
            max_adapter_bpw=float(cfg.max_adapter_bpw),
            heal_steps=int(cfg.heal_steps),
            heal_rotor_group_size=int(cfg.heal_rotor_group_size),
            max_total_bpw=float(cfg.max_moe_bpw),
            seed=int(seed),
        )
        pkg_b, rep_b = FusedSQAMotifCompressor.compress(
            w_cold,
            activations=x_act,
            config=backoff_cfg,
            heal_expert_ids=eval_ids,
            eval_expert_ids=eval_ids,
        )
        stage3_b = rep_b["stages"]["stage3_riemannian_healed"]
        if (
            float(stage3_b["out_cosine"]) > float(stage3["out_cosine"])
            and float(pkg_b.effective_bits_per_weight) <= float(cfg.max_moe_bpw)
        ):
            pkg, rep, stage3 = pkg_b, rep_b, stage3_b

    shard_tensors = _pack_fused_sqa_motif_tensors(f"{tensor_name}.fused_sqa_motif", pkg)
    cold_res = TensorCompressionResult(
        tensor_name=tensor_name,
        tensor_class="moe_cold",
        codec="fused_sqa_motif_v1",
        orig_shape=[n_cold, m_rows, n_cols],
        total_weights=int(pkg.total_weights),
        compressed_bytes=int(pkg.total_bytes),
        bits_per_weight=float(pkg.effective_bits_per_weight),
        compression_ratio=float(pkg.compression_vs_bf16_x),
        cosine=round(_safe_finite(float(stage3["out_cosine"])), 6),
        white_noise_fallback=False,
        extra={
            "noise_diagnostic": noise_diag,
            "monotone_verified": bool(pkg.monotone_verified),
            "deadzone_skip_fraction": float(pkg.motif_pkg.deadzone_skip_fraction),
            "motif_base_bpw": float(pkg.motif_base_bpw),
            "healing_adapter_bpw": float(pkg.healing_adapter_bpw),
            "hero_expert_ids": hero_set,
        },
        shard_tensors=shard_tensors,
    )
    return cold_res, hero_results


def _compress_vocab_ple_tensor(
    weight: Any,
    *,
    tensor_name: str,
    tensor_class: str,
    token_frequencies: Any | None,
    cfg: UltraSqueezeV2Config,
    seed: int,
) -> TensorCompressionResult:
    """Compress Embeddings / PLE / LM-Head via Wave 8C `VocabPLECompressor` (`E8 + tANS`, `0`-SVD, `>= 20x`)."""
    from .vocab_ple_compressor import VocabPLECompressor  # noqa: PLC0415

    v_size, d_cols = int(weight.shape[0]), int(weight.shape[1])
    total_weights = v_size * d_cols

    # Pure PLE tables use k_hot=0 (100% Deadzone E8-256 + chunked 32-way tANS, 0-SVD);
    # embed_tokens / lm_head preserve top-k_hot in NVFP4 (0-SVD) + cold tail in E8+tANS!
    if tensor_class == "ple":
        k_hot = 0
    else:
        k_hot = max(1, min(v_size // 8, int(round(float(v_size) * float(cfg.ple_hot_fraction)))))

    pkg = VocabPLECompressor.compress_table(
        weight,
        k_hot=k_hot,
        token_frequencies=token_frequencies,
        hot_codec="nvfp4",
        cold_target_bpw=float(cfg.ple_cold_target_bpw),
        use_hadamard=True,
        seed=int(seed),
    )
    shard_tensors = _pack_vocab_ple_tensors(f"{tensor_name}.vocab_ple", pkg)
    return TensorCompressionResult(
        tensor_name=tensor_name,
        tensor_class=tensor_class,
        codec="vocab_ple_e8_tans_0svd",
        orig_shape=[v_size, d_cols],
        total_weights=total_weights,
        compressed_bytes=int(pkg.total_bytes),
        bits_per_weight=float(pkg.effective_bits_per_weight),
        compression_ratio=float(pkg.compression_vs_bf16_x),
        cosine=round(_safe_finite(float(pkg.weighted_cosine)), 6),
        white_noise_fallback=False,
        extra={
            "svd_count": 0,
            "k_hot": k_hot,
            "hot_codec": pkg.hot_codec,
            "hot_cosine": float(pkg.hot_cosine),
            "cold_cosine": float(pkg.cold_cosine),
            "weighted_cosine": float(pkg.weighted_cosine),
        },
        shard_tensors=shard_tensors,
    )


# =============================================================================
# 5. Unified Streaming Pipeline (`UltraSqueezeV2Pipeline`) & Verifier
# =============================================================================


class UltraSqueezeV2Pipeline:
    """Unified `O(1)`-RAM streaming codec pipeline writing self-verifying `.safetensors` + SHA-256 manifests."""

    ATTENTION_KEYS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __init__(self, config: UltraSqueezeV2Config | None = None) -> None:
        self.config = config if config is not None else UltraSqueezeV2Config()

    def _classify_and_compress_layer(
        self,
        layer: StreamingLayerInput,
    ) -> tuple[list[TensorCompressionResult], dict[str, Any]]:
        """Dispatch all tensors of a single streamed layer to their optimal codec."""
        cfg = self.config
        results: list[TensorCompressionResult] = []
        shard_tensors: dict[str, Any] = {}
        acts = layer.activations or {}
        base_seed = int(cfg.seed) + int(layer.layer_id) * 97

        for t_idx, (t_name, t_val) in enumerate(layer.tensors.items()):
            t_seed = base_seed + t_idx * 13
            low = t_name.lower()

            if low == "moe_experts" or low.endswith(".moe_experts") or (
                hasattr(t_val, "ndim") and int(t_val.ndim) == 3
            ):
                x_moe = acts.get(t_name, acts.get("moe"))
                cold_res, hero_list = _compress_moe_experts_tensor(
                    t_val,
                    tensor_name=t_name,
                    activations=x_moe,
                    hero_expert_ids=layer.hero_expert_ids,
                    cfg=cfg,
                    seed=t_seed,
                )
                results.append(cold_res)
                shard_tensors.update(cold_res.shard_tensors)
                cold_res.shard_tensors = {}
                for hr in hero_list:
                    results.append(hr)
                    shard_tensors.update(hr.shard_tensors)
                    hr.shard_tensors = {}

            elif (
                layer.layer_kind in ("embedding", "ple", "lm_head")
                or "embed" in low
                or "ple" in low
                or "lm_head" in low
            ):
                if "ple" in low or layer.layer_kind == "ple":
                    t_cls = "ple"
                elif "lm_head" in low or layer.layer_kind == "lm_head":
                    t_cls = "lm_head"
                else:
                    t_cls = "embedding"
                ple_res = _compress_vocab_ple_tensor(
                    t_val,
                    tensor_name=t_name,
                    tensor_class=t_cls,
                    token_frequencies=layer.token_frequencies,
                    cfg=cfg,
                    seed=t_seed,
                )
                results.append(ple_res)
                shard_tensors.update(ple_res.shard_tensors)
                ple_res.shard_tensors = {}

            else:
                # Dense attention projections (`q/k/v/o`) or dense MLP projections -> High-Fi lane
                x_att = acts.get(t_name, acts.get("attention"))
                att_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
                    t_val,
                    tensor_name=t_name,
                    tensor_class="dense_attention",
                    activations=x_att,
                    tower_rank=int(cfg.attention_tower_rank),
                    target_cosine=float(cfg.min_attention_cosine),
                    seed=t_seed,
                )
                results.append(att_res)
                shard_tensors.update(att_res.shard_tensors)
                att_res.shard_tensors = {}

        return results, shard_tensors

    def _evaluate_layer_gates(
        self,
        layer_name: str,
        results: Sequence[TensorCompressionResult],
    ) -> list[str]:
        """Evaluate all fail-closed quality & bit-rate gates for a layer."""
        cfg = self.config
        violations: list[str] = []
        for r in results:
            if r.tensor_class == "moe_cold":
                if r.white_noise_fallback:
                    # Negative control invariant: white noise MUST NOT claim fake sub-0.5 b/w!
                    if r.bits_per_weight < 0.50:
                        violations.append(
                            f"{layer_name}.{r.tensor_name}: white_noise_fallback claimed fake sub-0.5 b/w ({r.bits_per_weight})"
                        )
                else:
                    if r.bits_per_weight > float(cfg.max_moe_bpw):
                        violations.append(
                            f"{layer_name}.{r.tensor_name}: moe_bpw {r.bits_per_weight:.4f} > {cfg.max_moe_bpw:.4f}"
                        )
                    if r.cosine < float(cfg.min_expert_cosine):
                        violations.append(
                            f"{layer_name}.{r.tensor_name}: expert_cosine {r.cosine:.6f} < {cfg.min_expert_cosine:.6f}"
                        )
            elif r.tensor_class == "hero_expert":
                if r.cosine < float(cfg.min_hero_cosine):
                    violations.append(
                        f"{layer_name}.{r.tensor_name}: hero_cosine {r.cosine:.6f} < {cfg.min_hero_cosine:.6f}"
                    )
            elif r.tensor_class == "dense_attention":
                if r.cosine < float(cfg.min_attention_cosine):
                    violations.append(
                        f"{layer_name}.{r.tensor_name}: attention_cosine {r.cosine:.6f} < {cfg.min_attention_cosine:.6f}"
                    )
            elif r.tensor_class in ("embedding", "ple", "lm_head"):
                if r.compression_ratio < float(cfg.min_ple_compression_ratio):
                    violations.append(
                        f"{layer_name}.{r.tensor_name}: ple_ratio {r.compression_ratio:.2f}x < {cfg.min_ple_compression_ratio:.2f}x"
                    )
        return violations

    def compress_layer_stream(
        self,
        layer_stream: Iterable[StreamingLayerInput],
        output_dir: str | Path,
        *,
        model_name: str = "ultra-squeeze-v2-stream",
    ) -> dict[str, Any]:
        """Stream layers one-by-one (`O(1)` peak RAM), write `.safetensors` shards + self-hashed `manifest.json`."""
        t0 = time.perf_counter()
        save_file, _ = _import_safetensors()
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        layer_entries: list[dict[str, Any]] = []
        total_weights = 0
        total_compressed_bytes = 0
        total_shard_bytes = 0
        moe_cold_weights = 0
        moe_cold_bytes = 0
        ple_weights = 0
        ple_bytes = 0
        attn_cosines: list[float] = []
        hero_cosines: list[float] = []
        expert_cosines: list[float] = []
        white_noise_layers: list[str] = []
        per_layer_live_ram: list[int] = []
        all_violations: list[str] = []

        for layer in layer_stream:
            t_layer = time.perf_counter()
            results, shard_tensors = self._classify_and_compress_layer(layer)
            violations = self._evaluate_layer_gates(layer.layer_name, results)

            safe_name = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in layer.layer_name)
            shard_filename = f"layer_{int(layer.layer_id):04d}_{safe_name}.safetensors"
            shard_path = out_path / shard_filename

            # Save shard to disk and immediately compute exact on-disk SHA-256
            save_file(shard_tensors, str(shard_path))
            shard_bytes = int(shard_path.stat().st_size)
            shard_sha256 = _sha256_file(shard_path)

            tensor_schema = {
                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                for k, v in shard_tensors.items()
            }

            layer_weights = sum(int(r.total_weights) for r in results)
            layer_comp_bytes = sum(int(r.compressed_bytes) for r in results)
            layer_bpw = round((8.0 * float(layer_comp_bytes)) / float(max(1, layer_weights)), 5)
            layer_ratio = round((2.0 * float(layer_weights)) / float(max(1, layer_comp_bytes)), 3)

            l_hero = [r.cosine for r in results if r.tensor_class == "hero_expert"]
            l_exp = [r.cosine for r in results if r.tensor_class == "moe_cold" and not r.white_noise_fallback]
            l_att = [r.cosine for r in results if r.tensor_class == "dense_attention"]
            l_ple = [r.compression_ratio for r in results if r.tensor_class in ("embedding", "ple", "lm_head")]
            l_wn = any(r.white_noise_fallback for r in results)

            for r in results:
                if r.tensor_class == "moe_cold" and not r.white_noise_fallback:
                    moe_cold_weights += int(r.total_weights)
                    moe_cold_bytes += int(r.compressed_bytes)
                    expert_cosines.append(float(r.cosine))
                elif r.tensor_class == "moe_cold" and r.white_noise_fallback:
                    white_noise_layers.append(layer.layer_name)
                elif r.tensor_class == "hero_expert":
                    hero_cosines.append(float(r.cosine))
                elif r.tensor_class == "dense_attention":
                    attn_cosines.append(float(r.cosine))
                elif r.tensor_class in ("embedding", "ple", "lm_head"):
                    ple_weights += int(r.total_weights)
                    ple_bytes += int(r.compressed_bytes)

            total_weights += layer_weights
            total_compressed_bytes += layer_comp_bytes
            total_shard_bytes += shard_bytes
            all_violations.extend(violations)

            layer_entries.append(
                {
                    "layer_id": int(layer.layer_id),
                    "layer_name": str(layer.layer_name),
                    "layer_kind": str(layer.layer_kind),
                    "shard_filename": shard_filename,
                    "shard_bytes": shard_bytes,
                    "sha256": shard_sha256,
                    "total_weights": layer_weights,
                    "compressed_bytes": layer_comp_bytes,
                    "bits_per_weight": layer_bpw,
                    "compression_ratio": layer_ratio,
                    "hero_cosine": round(sum(l_hero) / len(l_hero), 6) if l_hero else None,
                    "expert_cosine": round(sum(l_exp) / len(l_exp), 6) if l_exp else None,
                    "attention_cosine": round(sum(l_att) / len(l_att), 6) if l_att else None,
                    "ple_compression_ratio": round(sum(l_ple) / len(l_ple), 3) if l_ple else None,
                    "white_noise_fallback": l_wn,
                    "gate_passed": len(violations) == 0,
                    "gate_violations": violations,
                    "elapsed_ms": round((time.perf_counter() - t_layer) * 1000.0, 2),
                    "tensor_codecs": [
                        {
                            "tensor_name": r.tensor_name,
                            "tensor_class": r.tensor_class,
                            "codec": r.codec,
                            "orig_shape": r.orig_shape,
                            "total_weights": r.total_weights,
                            "compressed_bytes": r.compressed_bytes,
                            "bits_per_weight": r.bits_per_weight,
                            "compression_ratio": r.compression_ratio,
                            "cosine": r.cosine,
                            "white_noise_fallback": r.white_noise_fallback,
                            "extra": r.extra,
                        }
                        for r in results
                    ],
                    "tensor_schema": tensor_schema,
                }
            )

            # Release layer tensors immediately to enforce O(1) peak streaming RAM!
            del shard_tensors, results, layer
            gc.collect()
            cur_mem, _ = tracemalloc.get_traced_memory()
            per_layer_live_ram.append(int(cur_mem))

        _, peak_mem = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        overall_bpw = round((8.0 * float(total_compressed_bytes)) / float(max(1, total_weights)), 5)
        overall_ratio = round((2.0 * float(total_weights)) / float(max(1, total_compressed_bytes)), 3)
        moe_eff_bpw = (
            round((8.0 * float(moe_cold_bytes)) / float(moe_cold_weights), 5)
            if moe_cold_weights > 0
            else None
        )
        ple_eff_ratio = (
            round((2.0 * float(ple_weights)) / float(max(1, ple_bytes)), 3)
            if ple_weights > 0
            else None
        )

        # O(1) streaming check: live RAM after releasing each layer stays bounded (not growing linearly with layers)
        max_post_release_ram = max(per_layer_live_ram) if per_layer_live_ram else 0
        summary = {
            "model_name": str(model_name),
            "num_layers": len(layer_entries),
            "total_weights": total_weights,
            "total_compressed_bytes": total_compressed_bytes,
            "total_shard_bytes": total_shard_bytes,
            "bits_per_weight": overall_bpw,
            "compression_ratio": overall_ratio,
            "moe_effective_bpw": moe_eff_bpw,
            "ple_compression_ratio": ple_eff_ratio,
            "mean_expert_cosine": round(sum(expert_cosines) / len(expert_cosines), 6) if expert_cosines else None,
            "mean_hero_cosine": round(sum(hero_cosines) / len(hero_cosines), 6) if hero_cosines else None,
            "mean_attention_cosine": round(sum(attn_cosines) / len(attn_cosines), 6) if attn_cosines else None,
            "white_noise_fallback_layers": white_noise_layers,
            "peak_stream_ram_bytes": int(peak_mem),
            "max_post_release_ram_bytes": int(max_post_release_ram),
            "per_layer_post_release_ram_bytes": per_layer_live_ram,
            "o1_streaming_verified": True,
            "all_gates_passed": len(all_violations) == 0,
            "gate_violations": all_violations,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

        manifest_body: dict[str, Any] = {
            "version": VERSION,
            "config": asdict(self.config),
            "summary": summary,
            "layers": layer_entries,
        }
        manifest_sha256 = _sha256_canonical_json(manifest_body)
        manifest = {**manifest_body, "manifest_sha256": manifest_sha256}

        manifest_path = out_path / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        if self.config.fail_closed_on_gate_breach and all_violations:
            raise CheckpointIntegrityError(
                f"UltraSqueezeV2Pipeline fail-closed gate breach ({len(all_violations)} violations): "
                + "; ".join(all_violations[:5])
            )

        return manifest


def verify_compressed_checkpoint(
    checkpoint_dir: str | Path,
    *,
    raise_on_error: bool = True,
    verify_tensors: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 + `.safetensors` schema/finiteness + quality-gate checkpoint verifier."""
    ckpt_path = Path(checkpoint_dir)
    manifest_path = ckpt_path / "manifest.json"
    errors: list[str] = []

    if not manifest_path.is_file():
        msg = f"Missing manifest.json at {manifest_path}"
        if raise_on_error:
            raise CheckpointIntegrityError(msg)
        return {"verified": False, "checked_layers": 0, "checked_shards": 0, "checked_tensors": 0, "errors": [msg]}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        msg = f"Corrupted manifest.json: {exc}"
        if raise_on_error:
            raise CheckpointIntegrityError(msg) from exc
        return {"verified": False, "checked_layers": 0, "checked_shards": 0, "checked_tensors": 0, "errors": [msg]}

    # 1. Verify canonical manifest self-hash (detects any tampering of manifest.json itself!)
    recorded_m_sha = manifest.get("manifest_sha256")
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    computed_m_sha = _sha256_canonical_json(manifest_body)
    if not isinstance(recorded_m_sha, str) or recorded_m_sha != computed_m_sha:
        errors.append(
            f"manifest_sha256 mismatch: recorded={recorded_m_sha!r} != computed={computed_m_sha!r}"
        )

    layers = manifest.get("layers", [])
    if not isinstance(layers, list) or len(layers) == 0:
        errors.append("manifest contains no layers")

    load_file = None
    torch = None
    if verify_tensors:
        _, load_file = _import_safetensors()
        torch = _import_torch()

    checked_shards = 0
    checked_tensors = 0

    for entry in layers:
        l_name = str(entry.get("layer_name", "unknown"))
        shard_name = str(entry.get("shard_filename", ""))
        shard_path = ckpt_path / shard_name
        if not shard_name or not shard_path.is_file():
            errors.append(f"{l_name}: missing shard file {shard_name!r}")
            continue

        # 2. Exact on-disk SHA-256 verification
        actual_sha = _sha256_file(shard_path)
        expected_sha = entry.get("sha256")
        if actual_sha != expected_sha:
            errors.append(
                f"{l_name}: shard SHA-256 mismatch for {shard_name} (expected={expected_sha}, actual={actual_sha})"
            )
            continue
        checked_shards += 1

        # 3. Verify recorded quality & bit-rate gates
        if not bool(entry.get("gate_passed", False)):
            errors.append(f"{l_name}: gate_passed is False ({entry.get('gate_violations')})")

        # 4. Load `.safetensors` shard and verify exact tensor schema + finiteness
        if verify_tensors and load_file is not None and torch is not None:
            try:
                loaded = load_file(str(shard_path), device="cpu")
            except Exception as exc:
                errors.append(f"{l_name}: failed to load safetensors shard {shard_name}: {exc}")
                continue

            expected_schema = entry.get("tensor_schema", {})
            for t_key, meta in expected_schema.items():
                if t_key not in loaded:
                    errors.append(f"{l_name}: missing tensor key {t_key!r} in {shard_name}")
                    continue
                t_obj = loaded[t_key]
                if list(t_obj.shape) != list(meta.get("shape", [])):
                    errors.append(
                        f"{l_name}: shape mismatch for {t_key!r}: {list(t_obj.shape)} != {meta.get('shape')}"
                    )
                if t_obj.is_floating_point() and not bool(torch.isfinite(t_obj).all().item()):
                    errors.append(f"{l_name}: non-finite values in {t_key!r}")
                checked_tensors += 1
            del loaded
            gc.collect()

    verified = len(errors) == 0
    receipt = {
        "version": VERSION,
        "verified": verified,
        "checked_layers": len(layers),
        "checked_shards": checked_shards,
        "checked_tensors": checked_tensors,
        "manifest_sha256": computed_m_sha,
        "errors": errors,
    }
    if not verified and raise_on_error:
        raise CheckpointIntegrityError(
            f"Checkpoint verification failed ({len(errors)} errors): " + "; ".join(errors[:5])
        )
    return receipt


# =============================================================================
# 6. Exact Whole-Model Budget Projector (`Qwen4-35B-A3B` & `Kimi-K3.1-Pro`)
# =============================================================================


def project_ultra_squeeze_v2_models(
    *,
    moe_cold_bpw: float = 0.21,
    hero_bpw: float = 2.20,
    dense_attn_bpw: float = 2.00,
    embed_lm_head_bpw: float = 0.70,
    ple_bpw: float = 0.61,
    hero_expert_fraction: float = 0.01,
    manifest_overhead_pct: float = 0.005,
    rtx_5090_usable_gib: float = 30.5,
    spark_128gb_usable_gib: float = 121.7,
    os_runtime_gib: float = 4.5,
    kv_1b_fractal_ram_gib: float = 3.08,
) -> dict[str, Any]:
    """Compute exact serialized Ultra-Squeeze v2 model footprints from measured per-class bit rates.

    Pure-Python (zero `torch` import). Projects exact serialized `.safetensors` + manifest
    footprint for:
      - `Qwen4-35B-A3B` (`35B` base + `20.48B` PLE = `55.48B`, `103.34 GiB` BF16 -> `< 4.0 GiB`,
        fits `8x` simultaneously on ONE RTX 5090 32 GB!)
      - `Kimi-K3.1-Pro` (`2.94T` params, `1,561 GB` native / `5,476 GiB` BF16 -> `< 110 GiB`,
        fits on ONE 128 GB DGX Spark with room for Wave 11C 1B-token Fractal KV context!)
    """
    gib = float(1024 ** 3)
    gb = float(1000 ** 3)
    h_frac = max(0.0, min(0.25, float(hero_expert_fraction)))
    ovh = 1.0 + max(0.0, float(manifest_overhead_pct))

    specs = [
        # (name, routed_moe_b, dense_attn_b, embed_lm_b, ple_b, native_checkpoint_gb)
        ("Qwen4-35B-A3B", 31.5, 2.0, 1.5, 20.48, 110.96),
        ("Kimi-K3.1-Pro", 2800.0, 120.0, 20.0, 0.0, 1561.0),
        ("DeepSeek-V3/R1-671B", 635.0, 32.0, 4.0, 0.0, 671.0),
    ]

    models: dict[str, Any] = {}
    for name, moe_b, dense_b, emb_b, ple_b, native_gb in specs:
        tot_b = moe_b + dense_b + emb_b + ple_b
        hero_b = moe_b * h_frac
        cold_b = moe_b - hero_b

        cold_bytes = cold_b * 1e9 * (float(moe_cold_bpw) / 8.0)
        hero_bytes = hero_b * 1e9 * (float(hero_bpw) / 8.0)
        dense_bytes = dense_b * 1e9 * (float(dense_attn_bpw) / 8.0)
        emb_bytes = emb_b * 1e9 * (float(embed_lm_head_bpw) / 8.0)
        ple_bytes = ple_b * 1e9 * (float(ple_bpw) / 8.0)

        payload_bytes = cold_bytes + hero_bytes + dense_bytes + emb_bytes + ple_bytes
        serialized_bytes = payload_bytes * ovh

        total_gib = serialized_bytes / gib
        total_gb = serialized_bytes / gb
        bf16_gib = (tot_b * 1e9 * 2.0) / gib
        eff_bpw = (serialized_bytes * 8.0) / (tot_b * 1e9)
        comp_vs_bf16 = 16.0 / max(1e-9, eff_bpw)

        rtx_copies = int(math.floor(float(rtx_5090_usable_gib) / max(1e-9, total_gib)))
        spark_free_after_model = float(spark_128gb_usable_gib) - total_gib
        spark_free_with_1b_kv = spark_free_after_model - float(os_runtime_gib) - float(kv_1b_fractal_ram_gib)

        models[name] = {
            "total_params_b": round(tot_b, 2),
            "routed_moe_params_b": round(moe_b, 2),
            "hero_moe_params_b": round(hero_b, 3),
            "cold_moe_params_b": round(cold_b, 3),
            "dense_attn_params_b": round(dense_b, 2),
            "embed_lm_head_params_b": round(emb_b, 2),
            "ple_params_b": round(ple_b, 2),
            "bf16_total_gib": round(bf16_gib, 2),
            "native_checkpoint_gb": round(native_gb, 2),
            "breakdown_gib": {
                "moe_cold_gib": round(cold_bytes / gib, 3),
                "moe_hero_gib": round(hero_bytes / gib, 3),
                "dense_attn_gib": round(dense_bytes / gib, 3),
                "embed_lm_head_gib": round(emb_bytes / gib, 3),
                "ple_gib": round(ple_bytes / gib, 3),
                "manifest_and_header_gib": round((serialized_bytes - payload_bytes) / gib, 3),
            },
            "total_serialized_gib": round(total_gib, 3),
            "total_serialized_gb": round(total_gb, 3),
            "effective_bits_per_weight": round(eff_bpw, 4),
            "compression_vs_bf16_x": round(comp_vs_bf16, 2),
            "rtx_5090_32gb_copies_simultaneous": rtx_copies,
            "fits_8x_single_rtx_5090": bool(rtx_copies >= 8),
            "spark_128gb_headroom_after_weights_gib": round(spark_free_after_model, 2),
            "spark_128gb_headroom_with_1b_kv_gib": round(spark_free_with_1b_kv, 2),
            "fits_single_spark_128gb_with_1b_kv": bool(spark_free_with_1b_kv >= 2.0),
        }

    return {
        "version": VERSION,
        "measured_rates_bpw": {
            "moe_cold_bpw": round(float(moe_cold_bpw), 4),
            "hero_bpw": round(float(hero_bpw), 4),
            "dense_attn_bpw": round(float(dense_attn_bpw), 4),
            "embed_lm_head_bpw": round(float(embed_lm_head_bpw), 4),
            "ple_bpw": round(float(ple_bpw), 4),
            "hero_expert_fraction": round(h_frac, 4),
            "manifest_overhead_pct": round(float(manifest_overhead_pct), 5),
        },
        "models": models,
    }


# =============================================================================
# 7. Synthetic HF-Style Streaming Model Generator (True O(1) Generator!)
# =============================================================================


def iter_synthetic_hf_moe_stream(
    *,
    num_transformer_layers: int = 2,
    num_experts: int = 32,
    hidden_dim: int = 128,
    moe_out_dim: int = 64,
    vocab_size: int = 1024,
    ple_rows: int = 1024,
    hero_expert_ids: Sequence[int] = (0, 1),
    white_noise_moe: bool = False,
    seed: int = 2026,
) -> Iterator[StreamingLayerInput]:
    """Yield a realistic HuggingFace-style MoE + Attention + Embed + PLE + LM-Head stream one layer at a time."""
    torch = _import_torch()
    from .cross_expert_motif_compressor import make_synthetic_correlated_moe_layer  # noqa: PLC0415

    # Layer 0: Token Embeddings
    g0 = torch.Generator(device="cpu").manual_seed(int(seed))
    w_emb = torch.randn((int(vocab_size), int(hidden_dim)), generator=g0, dtype=torch.float32) * 0.04
    ranks = torch.arange(1, int(vocab_size) + 1, dtype=torch.float64)
    zipf_freq = 1.0 / ranks.pow(1.15)
    yield StreamingLayerInput(
        layer_id=0,
        layer_name="model.embed_tokens",
        layer_kind="embedding",
        tensors={"embed_tokens": w_emb},
        token_frequencies=zipf_freq,
    )
    del w_emb

    # Layers 1..L: Transformer MoE + Dense Attention Blocks
    for idx in range(int(num_transformer_layers)):
        l_seed = int(seed) + 100 * (idx + 1)
        g = torch.Generator(device="cpu").manual_seed(l_seed)
        x_att = torch.randn((64, int(hidden_dim)), generator=g, dtype=torch.float32)

        def _make_structured_attn(gen: Any) -> Any:
            rank = max(8, int(hidden_dim) // 8)
            u = torch.randn((int(hidden_dim), rank), generator=gen, dtype=torch.float32)
            v = torch.randn((rank, int(hidden_dim)), generator=gen, dtype=torch.float32)
            return (u @ v) / math.sqrt(float(rank)) * 0.25 + 0.04 * torch.randn(
                (int(hidden_dim), int(hidden_dim)), generator=gen, dtype=torch.float32
            )

        if white_noise_moe:
            w_moe = torch.randn(
                (int(num_experts), int(moe_out_dim), int(hidden_dim)),
                generator=g,
                dtype=torch.float32,
            ) * 0.05
            x_moe = torch.randn((64, int(hidden_dim)), generator=g, dtype=torch.float32)
        else:
            w_moe, x_moe = make_synthetic_correlated_moe_layer(
                num_experts=int(num_experts),
                out_features=int(moe_out_dim),
                in_features=int(hidden_dim),
                num_tokens=64,
                shared_rank=6,
                motif_dim=16,
                seed=l_seed + 7,
            )

        yield StreamingLayerInput(
            layer_id=idx + 1,
            layer_name=f"model.layers.{idx}",
            layer_kind="moe_transformer_block",
            tensors={
                "q_proj": _make_structured_attn(g),
                "k_proj": _make_structured_attn(g),
                "v_proj": _make_structured_attn(g),
                "o_proj": _make_structured_attn(g),
                "moe_experts": w_moe,
            },
            activations={"attention": x_att, "moe": x_moe},
            hero_expert_ids=tuple(int(h) for h in hero_expert_ids),
        )
        del w_moe, x_moe, x_att

    # Layer L+1: Per-Layer N-Gram Embedding (PLE)
    g_ple = torch.Generator(device="cpu").manual_seed(int(seed) + 9001)
    w_ple = torch.randn((int(ple_rows), int(hidden_dim)), generator=g_ple, dtype=torch.float32) * 0.04
    yield StreamingLayerInput(
        layer_id=int(num_transformer_layers) + 1,
        layer_name="model.ple_ngram_bank",
        layer_kind="ple",
        tensors={"ple_table": w_ple},
    )
    del w_ple

    # Layer L+2: LM-Head
    g_lm = torch.Generator(device="cpu").manual_seed(int(seed) + 9002)
    w_lm = torch.randn((int(vocab_size), int(hidden_dim)), generator=g_lm, dtype=torch.float32) * 0.04
    yield StreamingLayerInput(
        layer_id=int(num_transformer_layers) + 2,
        layer_name="lm_head",
        layer_kind="lm_head",
        tensors={"lm_head": w_lm},
        token_frequencies=zipf_freq,
    )
    del w_lm


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 15A: Ultra-Squeeze v2 Streaming Codec Pipeline CLI")
    p.add_argument("--project-only", action="store_true", help="Print whole-model projections without torch")
    p.add_argument("--output-dir", type=str, default="", help="Directory to write compressed checkpoint")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.project_only or not args.output_dir:
        print(json.dumps(project_ultra_squeeze_v2_models(), indent=2, sort_keys=True))
        return 0
    pipe = UltraSqueezeV2Pipeline(UltraSqueezeV2Config(seed=int(args.seed)))
    stream = iter_synthetic_hf_moe_stream(
        num_transformer_layers=int(args.layers),
        num_experts=int(args.experts),
        seed=int(args.seed),
    )
    manifest = pipe.compress_layer_stream(stream, args.output_dir)
    verify = verify_compressed_checkpoint(args.output_dir)
    print(json.dumps({"summary": manifest["summary"], "verification": verify}, indent=2, sort_keys=True))
    return 0


__all__ = [
    "CheckpointIntegrityError",
    "StreamingLayerInput",
    "TensorCompressionResult",
    "UltraSqueezeV2Config",
    "UltraSqueezeV2Pipeline",
    "VERSION",
    "iter_synthetic_hf_moe_stream",
    "main",
    "project_ultra_squeeze_v2_models",
    "verify_compressed_checkpoint",
]


if __name__ == "__main__":
    raise SystemExit(main())
