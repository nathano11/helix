"""One codec registry: name -> ``module:symbol`` (lazy), with metadata.

Consolidation workstream 2 (see ``docs/REGISTRIES.md`` and
``docs/CONSOLIDATION_CENSUS.md`` section 3.4).  This module is **additive**:
nothing in the repo imports it yet, and it changes no behaviour.  It is a
single table that resolves every codec name found in the existing name lists
(``scripts/stream_compress_hf_model.py`` tuples and slot ``kind`` strings, the
media allow-list, the omni v2 codec constants, the omni lanes, the GGML type
ids, KV / slab / UVA format tags, wire codec dictionaries, ...) to the code that
implements it.

Hard rules for this file:

* **stdlib only at import time.**  It must never import torch / numpy / triton.
  Targets are imported lazily by :func:`resolve` (``importlib``).
* **Data only.**  Adding a codec means adding one ``_add(...)`` row; nothing here
  encodes or decodes anything.
* **Namespaces keep incompatible id spaces apart.**  The ``core`` namespace is
  the default.  Wire codecs (two incompatible integer-id registries), KV page
  formats, UVA / slab payload tags and omni lanes live in their own namespaces
  and are addressed as ``"<namespace>:<name>"`` (for example ``"hlxv:zlib"`` and
  ``"dual:zlib"`` are different codecs with different integer ids).  A bare
  name never falls through to another namespace.

Statuses (reachability, **not** "enabled by default"):

``live``
    the target module is imported at module level, directly or transitively,
    by ``scripts/serve_compressed_5090.py`` (PC ``:8000``), or by a systemd-unit
    / service entry point.
``experimental``
    reachable only through lazy, flag-gated, CLI-only or string-launch edges.
``test-only``
    imported only by tests (census ``status == "test-only"``).
``selector``
    a pseudo-name that asks the caller to *choose* a codec (``auto``); it has
    no implementation and :func:`resolve` refuses it.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

__all__ = [
    "CodecSpec",
    "CodecError",
    "UnknownCodec",
    "AmbiguousCodec",
    "SelectorNotResolvable",
    "DOMAINS",
    "STATUSES",
    "NAMESPACES",
    "canonical",
    "get_spec",
    "resolve",
    "resolve_loader",
    "list_codecs",
    "all_names",
    "namespaces",
    "split_target",
]

DOMAINS: tuple[str, ...] = ("weights", "kv", "activations", "media", "wire")
STATUSES: tuple[str, ...] = ("live", "experimental", "test-only", "selector")
GPU_LEVELS: tuple[str, ...] = ("none", "optional", "required", "unverified")
CORE = "core"

_REPO_ROOT = Path(__file__).resolve().parent.parent


class CodecError(KeyError):
    """Base class for registry lookup errors (a ``KeyError`` for dict-like use)."""

    def __str__(self) -> str:  # KeyError.__str__ would repr() the message
        return str(self.args[0]) if self.args else ""


class UnknownCodec(CodecError):
    pass


class AmbiguousCodec(CodecError):
    pass


class SelectorNotResolvable(CodecError):
    pass


@dataclass(frozen=True)
class CodecSpec:
    """One canonical codec / format entry."""

    name: str                      # canonical name inside its namespace
    domain: str                    # weights | kv | activations | media | wire
    target: str | None             # "module:symbol" (None only for selectors)
    status: str                    # live | experimental | test-only | selector
    namespace: str = CORE
    aliases: tuple[str, ...] = ()
    loader: str | None = None      # optional load/decode-side "module:symbol"
    bpw: float | None = None       # nominal bits/weight *as stated in code*
    bpw_source: str = ""           # file:line where the number is stated
    gpu: str = "unverified"        # none | optional | required | unverified
    family: str = ""               # e8 | leech | tans | fractal-tcq | fp8 | wire | ...
    kind: str = "codec"            # codec | format_tag | selector | lane | family
    code: int | None = None        # integer id inside its namespace (wire/tag tables)
    magic: str | None = None       # on-disk / wire magic, if stated in code
    ggml_type: int | None = None   # GGUF ggml_type id (HELIX extensions 40..43)
    routes_to: str | None = None   # for lanes/selectors: the codec they select
    reach: str = ""                # one-line evidence for the status
    summary: str = ""
    notes: str = ""

    @property
    def qualified(self) -> str:
        """Fully qualified canonical name (``name`` for core, else ``ns:name``)."""
        return self.name if self.namespace == CORE else f"{self.namespace}:{self.name}"


# --------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------
_SPECS: list[CodecSpec] = []

_HF = "scripts.stream_compress_hf_model"
_QL = "qwen_learning"


def _add(name: str, domain: str, target: str | None, status: str, **kw: Any) -> None:
    _SPECS.append(CodecSpec(name=name, domain=domain, target=target, status=status, **kw))


# ----- weights: the hf stream tuples (PLE/UNIFIED/COLD/WARM) and slot kinds --
_add("bitnet158", "weights", f"{_QL}.adaptive_moe_efficiency:CrossExpertSharedBasisCompressor", "live",
     aliases=("cold_shared_basis_bitnet158",), loader=f"{_HF}:_unpack_cold_group_from_dict",
     bpw=1.61, bpw_source="scripts/stream_compress_hf_model.py:164", gpu="optional", family="bitnet",
     reach="serve_compressed_5090.py:81 imports adaptive_moe_efficiency; :118 imports the hf stream loader",
     summary="Cross-expert shared-basis MoE cold tier with a ternary (BitNet 1.58) residual.",
     notes="Slot kind 'cold_shared_basis_bitnet158' is the default when a slot has no kind (hf stream ~4172).")
_add("e8_shared_cold", "weights", f"{_HF}:StreamingCrossExpertE8Compressor", "live",
     aliases=("cold_shared_basis_e8",), loader=f"{_HF}:_unpack_cold_e8_group_from_dict",
     gpu="optional", family="e8",
     reach="loaded by serve via scm.load_compressed_layer_from_shard (serve:118/1997)",
     summary="Cross-expert shared basis with E8-lattice residual experts (unified 'cold' codec).",
     notes="No payload-bpw entry in _COLD_PAYLOAD_BPW: depends on the residual E8 mode.")
_add("e8_lattice", "weights", f"{_QL}.e8_lattice_compressor:PackedE8Weight", "live",
     loader=f"{_HF}:_unpack_e8_weight_from_dict", gpu="optional", family="e8", kind="family",
     reach="serve_compressed_5090.py:96 top-level import",
     summary="Generic E8-lattice packed weight (slot kind used for warm/hero matrices and cold E8 banks).",
     notes="Slot kind 'e8_lattice' is shared by e8_1bit / e8_1p6bit / e8_2bit; the 'mode' field in the slot "
           "selects the variant. Cold banks use _unpack_cold_e8_bank_from_dict (~3982).")
_add("e8_1bit", "weights", f"{_QL}.e8_lattice_compressor:PackedE8Weight", "live",
     aliases=("hlx_e8_1bit", "ggml_type_hlx_e8_1bit"), loader="scripts.export_helix_gguf:unpack_e8_1bit_blocks",
     bpw=1.0, bpw_source="scripts/stream_compress_hf_model.py:165", gpu="optional", family="e8", ggml_type=40,
     reach="COLD_CODECS member; serve imports PackedE8Weight (serve:96)",
     summary="E8-Shell-256 codes, 1 bit/weight; GGML type 40 (34-byte blocks of 256).")
_add("e8_1p6bit", "weights", f"{_QL}.e8_lattice_compressor:PackedE8Weight", "live",
     aliases=("hlx_e8_1p6bit", "ggml_type_hlx_e8_1p6bit"), loader="scripts.export_helix_gguf:unpack_e8_1p6bit_blocks",
     bpw=1.6, bpw_source="scripts/stream_compress_hf_model.py:166", gpu="optional", family="e8", ggml_type=41,
     reach="COLD/WARM_CODECS member; serve imports PackedE8Weight (serve:96)",
     summary="E8 Voronoi 1.6 bit/weight (5 trits per byte); GGML type 41 (54-byte blocks of 256).")
_add("e8_2bit", "weights", f"{_QL}.e8_lattice_compressor:PackedE8Weight", "live",
     bpw=2.0, bpw_source="scripts/stream_compress_hf_model.py:167", gpu="optional", family="e8",
     reach="COLD/WARM_CODECS, SUPPORTED_HOT_CODECS, SUPPORTED_RESIDUAL_CODECS member",
     summary="E8 lattice 2 bit/weight (spin8 rotation + Voronoi decode).",
     notes="Beware the slab:e8_2bit alias, which maps to the LUT2 payload tag in "
           "blackwell_spark_nvme_vram_expander (a name collision, see docs/REGISTRIES.md).")
_add("e8_tans", "weights", f"{_QL}.tans_lattice_codec:compress_e8_weight_with_tans", "live",
     aliases=("hlx_e8_tans", "ggml_type_hlx_e8_tans"), loader=f"{_QL}.tans_lattice_codec:tans_decode_e8_codes",
     gpu="optional", family="tans", ggml_type=42, magic="HTAN",
     reach="serve_compressed_5090.py:109 imports tans_lattice_codec",
     summary="E8 codes entropy-coded with a 32-lane tANS stream (magic 'HTAN', 536-byte header, ggml type 42).",
     notes="Entropy stage shared by every E8/Leech/fractal path; 4 decoders and 3 encoders of the same stream exist.")
_add("e8_tans_ldlq", "weights", f"{_HF}:StreamingCrossExpertE8TANSLDLQCompressor", "live",
     aliases=("cold_shared_basis_e8_tans_ldlq",), loader=f"{_HF}:_unpack_cold_tans_e8_group_from_dict",
     bpw=0.39, bpw_source="scripts/stream_compress_hf_model.py:168", gpu="optional", family="tans",
     reach="UNIFIED/COLD_CODECS; loader on serve path",
     summary="Cross-expert E8 + LDLQ quantisation + tANS entropy stage (cold experts).",
     notes="Three LDLQ implementations exist for this one name (quality_boost, turbo, hf stream).")
_add("leech24_tans", "weights", f"{_QL}.leech24_tans_codec:compress_leech24_with_tans", "live",
     aliases=("cold_shared_basis_leech24_tans",), loader=f"{_HF}:_unpack_cold_leech24_group_from_dict",
     bpw=0.27, bpw_source="scripts/stream_compress_hf_model.py:169", gpu="optional", family="leech",
     reach="UNIFIED/COLD_CODECS; serve -> billion_token_kv_pyramid -> leech24_tans_codec",
     summary="24-D Leech-lattice shells (rate-distortion quantiser) with 32-way tANS.")
_add("cross_expert_motif", "weights", f"{_QL}.cross_expert_motif_compressor:CrossExpertMotifCompressor", "live",
     aliases=("cold_cross_expert_motif",), loader=f"{_HF}:_unpack_cross_expert_motif_group_from_dict",
     bpw=0.155, bpw_source="scripts/stream_compress_hf_model.py:170", gpu="optional", family="motif",
     reach="hf stream imports it at module level (:77); serve loads shards via scm",
     summary="Shared motif dictionary across experts (cold tier).")
_add("nvfp4_lorc", "weights", f"{_QL}.adaptive_moe_efficiency:PackedHessianSVDNVFP4", "live",
     aliases=("hessian_svd_nvfp4",), loader=f"{_HF}:_unpack_hero_tower_from_dict",
     bpw=4.5, bpw_source="scripts/stream_compress_hf_model.py:173", gpu="optional", family="nvfp4",
     reach="WARM_CODECS member; PackedHessianSVDNVFP4 lives in adaptive_moe_efficiency (serve:81)",
     summary="Hessian-weighted low-rank (SVD) correction plus an NVFP4 residual (warm tier / hero towers).",
     notes="'hessian_svd_nvfp4' is the slot kind written by _pack_hero_tower_into_dict (~1560).")
_add("ple_e8_tans", "weights", f"{_QL}.vocab_ple_compressor:compress_cold_rows_e8_tans", "live",
     aliases=("wave8c_vocab_ple_e8_tans",), loader=f"{_HF}:_unpack_ple_e8_tans_from_dict",
     gpu="optional", family="e8",
     reach="PLE_CODECS member; serve:113 imports vocab_ple_compressor",
     summary="Per-layer-embedding / vocab rows as E8 + tANS (cold rows).",
     notes="The wave8c alias is the omni-media allow-list name for the vocab_embedding lane; both go through "
           "vocab_ple_compressor (byte identity of the two emitters was not verified).")
_add("ple_e8_2bit", "weights", f"{_QL}.vocab_ple_compressor:VocabPLECompressor", "live",
     loader=f"{_HF}:_unpack_ple_e8_2bit_from_dict", bpw=2.15, bpw_source="scripts/stream_compress_hf_model.py:8210",
     gpu="optional", family="e8",
     reach="PLE_CODECS member; serve:113 imports vocab_ple_compressor",
     summary="Per-layer-embedding / vocab table at E8 2 bit (effective 2.15 bpw incl. overhead in code).")
_add("auto", "weights", None, "selector", kind="selector",
     routes_to="ple_e8_tans|ple_e8_2bit", gpu="none", family="selector",
     reach="PLE_CODECS member (:129)",
     summary="PLE codec selector: ple_e8_2bit when ple_target_bpw > 1.15, else ple_e8_tans (hf stream ~8210).",
     notes="Not a codec: resolve() refuses it with SelectorNotResolvable.")
_add("nvfp4", "weights", f"{_QL}.subbyte_blackwell_nvfp4_e8_kernel:pack_nvfp4_e2m1_e4m3", "live",
     loader=f"{_QL}.subbyte_blackwell_nvfp4_e8_kernel:unpack_nvfp4_e2m1_e4m3", gpu="optional", family="nvfp4",
     reach="SUPPORTED_HOT_CODECS / media allow-list name; packer reached lazily via qwen4 runtime",
     summary="NVFP4: E2M1 values with E4M3 block scales.",
     notes="Status 'live' follows the vocab_ple hot-codec name; the 'subbyte' packer itself is reached only "
           "lazily (qwen4_e8_native_runtime). Four NVFP4/MXFP4 packers exist.")
_add("mxfp4", "weights", f"{_QL}.fp4_blackwell_tcgen05_kernels:pack_mxfp4_e2m1_ue8m0", "live",
     loader=f"{_QL}.fp4_blackwell_tcgen05_kernels:unpack_mxfp4_e2m1_ue8m0", gpu="optional", family="nvfp4",
     reach="serve_compressed_5090.py:97 imports the module (for triton_fused_tans_e8_gemv)",
     summary="MXFP4: E2M1 values with UE8M0 (power-of-two) block scales.",
     notes="Must stay distinct from nvfp4 (different scale format).")

# ----- weights: speed-codesign formats and LUT2 ------------------------------
_add("direct_nvfp4", "weights", f"{_QL}.blackwell_speed_codesign_compressor:compress_direct_blackwell_nvfp4",
     "experimental", gpu="optional", family="nvfp4",
     reach="hf stream --speed-codesign (lazy import :6472)",
     summary="Speed-codesign direct NVFP4 tier format (backbone/hero/warm/cold_format string).")
_add("direct_fp8", "weights", f"{_QL}.blackwell_speed_codesign_compressor:compress_direct_blackwell_fp8",
     "experimental", gpu="optional", family="fp8",
     reach="hf stream --speed-codesign (lazy import :6472)",
     summary="Speed-codesign direct FP8 tier format.")
_add("ocp_fp8", "weights", f"{_QL}.blackwell_compression_time_speed_codesign:quantize_ocp_fp8_linear",
     "experimental", gpu="optional", family="fp8", magic="HLXFP8C\\x00",
     reach="qwen4_e8_native_runtime.py:23200 lazy import (hub-only)",
     summary="OCP FP8 linear shard (cold_format 'ocp_fp8'); shard magic HLXFP8C\\0 v1.",
     notes="The only documented shard magic in the codec family; second 'speed codesign' engine.")
_add("hlx_lut2", "weights", f"{_QL}.blackwell_lut_tensorcore_gemm:dequantize_weight_lut2bit", "experimental",
     gpu="optional", family="lut2",
     reach="qwen4_e8_native_runtime lazy import (hub-only)",
     summary="2-bit lookup-table weights (cold_format 'hlx_lut2'; iqhq compiler magic b'HLXLUT2\\0').",
     notes="LUT2 appears under 4+ names: hlx_lut2, lut2_stage1/2 (omni v2), lut2bit, compressed_wire_lut2, "
           "slab:lut2_packed. Their identity is not proven.")
_add("fp8_e4m3", "weights", f"{_QL}.blackwell_omni_media_compressor_v2:compress_fp8_attn_or_cond_tensor",
     "test-only", aliases=("fp8", "fp8_e4m3fn"), gpu="optional", family="fp8",
     reach="omni v2 compressor is test-only; 'fp8'/'fp8_e4m3' names also appear in the media runtime allow-list",
     summary="FP8 E4M3 per-row quantised tensors (attention / conditioning tensors in media models).",
     notes="~15 independent FP8-E4M3 encoder copies exist repo-wide and they are NOT interchangeable: torch-backed copies and "
           "hlx are ties-to-even (match torch.float8_e4m3fn bit for bit); uva/wire numpy copies break ties up; iqhq positive "
           "encoder breaks ties down; numpy fallbacks also encode -0 as +0 (tests/test_codec_equivalence_probes.py).")
_add("lut2_stage1", "weights", f"{_QL}.blackwell_omni_media_compressor_v2:compress_lut2_ffn_tensor", "test-only",
     gpu="optional", family="lut2", reach="CODEC_LUT2_STAGE1 (omni v2:127); module is test-only",
     summary="Omni media v2 LUT2 stage-1 codec for FFN tensors.")
_add("lut2_stage2", "weights", f"{_QL}.blackwell_omni_media_compressor_v2:compress_lut2_ffn_tensor", "test-only",
     gpu="optional", family="lut2", reach="CODEC_LUT2_STAGE2 (omni v2:128); module is test-only",
     summary="Omni media v2 LUT2 stage-2 (residual) codec for FFN tensors.")

# ----- weights: lattice / fractal / ultra-squeeze family ---------------------
_add("ultra_squeeze_v2", "weights", f"{_QL}.ultra_squeeze_v2_pipeline:UltraSqueezeV2Pipeline", "experimental",
     gpu="optional", family="e8",
     reach="string-launch via worker/harness_tools -> stream scripts; v3 imports v2",
     summary="Streaming MoE/PLE compressor: E8 spin8 LDLQ + tANS, sha256-verified shards.")
_add("ultra_squeeze_v3", "weights", f"{_QL}.ultra_squeeze_v3_fractal_tcq_codec:UltraSqueezeV3Codec", "experimental",
     aliases=("wave22c_ultra_squeeze_v3",), gpu="optional", family="fractal-tcq",
     reach="string-launch via worker/harness_tools -> scripts/stream_ultra_squeeze_v3.py",
     summary="D4 fractal atlas + trellis-coded quantisation for MoE experts (index helix.ultra_squeeze_v3.v1).",
     notes="Imports v2; the census calls it the newest 'super-codec' (lineage inferred from VERSION strings).")
_add("fractal_3d_cube", "weights", f"{_QL}.fractal_3d_cube_compressor:Fractal3DCubeCompressor", "experimental",
     gpu="optional", family="fractal-tcq", reach="sub-codec of ultra_squeeze_v3",
     summary="3-D (layer x expert) cube with D4 tile canonicalisation and E8-tANS atlas.")
_add("non_uniform_trellis_e8", "weights", f"{_QL}.non_uniform_trellis_e8_vq:E8TrellisQuantizer", "experimental",
     gpu="optional", family="fractal-tcq", reach="TCQ quantiser used by ultra_squeeze_v3",
     summary="Trellis-coded (Viterbi) quantisation on the E8 lattice.")
_add("gpu_batched_ultra_v3", "weights", f"{_QL}.gpu_batched_ultra_v3_ops:compress_ultra_v3_cube_batched", "test-only",
     gpu="optional", family="fractal-tcq", reach="census: test-only (imported by cloud runner CLI via string edge)",
     summary="Batched torch twin of the v3 encoder: D4 atlas matching and E8 Viterbi TCQ (CPU chunk sizes exist; also a pure-python layer partitioner).")
_add("turbo_e8", "weights", f"{_QL}.blackwell_turbo_e8_codec:BlackwellTurboE8Codec", "experimental",
     gpu="optional", family="e8", reach="hf stream turbo path (lazy :2053/:2308/:5897)",
     summary="Blocked-LDLQ E8 + tANS32 'turbo' fast path (re-implements the tANS encoder).",
     notes="Duplicate encoder of tans_lattice_codec; a bit-exact test exists (test_blackwell_turbo_e8_codec.py:201).")
_add("fused_sqa_motif", "weights", f"{_QL}.fused_sqa_motif_compressor:FusedSQAMotifCompressor", "experimental",
     gpu="optional", family="motif", reach="ultra_squeeze_v2 (:494) lazy import",
     summary="Shared mean + shared low-rank Tucker subspace + micro-motif dictionary (Hessian LDLQ + tANS), refined by SQA and Spin(8) adapters.")
_add("thermodynamic_e8", "weights", f"{_QL}.thermodynamic_annealed_quantizer:IsingAnnealedE8Quantizer", "experimental",
     gpu="optional", family="e8", reach="imported by fused_sqa_motif_compressor",
     summary="Hessian-weighted E8 rounding refined by simulated quantum annealing / parallel tempering, warm-started from LDLQ.")
_add("leech24_golay_prototype", "weights", f"{_QL}.e8_lattice_compressor:LeechGolay24Prototype", "live",
     gpu="none", family="leech", reach="lives inside e8_lattice_compressor (serve:96 imports the module)",
     summary="Prototype Leech/Golay-24 quantiser inside the E8 file (census: superseded by leech24_tans).",
     notes="Supersession is inferred from naming, not confirmed.")
_add("gpu_resident_tans", "weights", f"{_QL}.gpu_resident_tans_moe_megakernel:decode_tans_stream_device_resident",
     "test-only", gpu="required", family="tans", magic="HTAN",
     reach="census: test-only; decoder only (no encoder)",
     summary="GPU-resident 32-way tANS decode feeding MoE megakernels (Triton).")
_add("cross_layer_lie_transport", "weights", f"{_QL}.cross_layer_lie_transport_compressor:fit_cross_layer_lie_transport",
     "experimental", aliases=("wave14a_cross_layer_lie_transport",), gpu="optional", family="e8",
     reach="stream_compress_omni_media (string launch)",
     summary="Cross-layer SO(8) Lie-transport + multi-stage E8-tANS for stacked weights (omni dit lane).")
_add("e8_2bit_spin8_hifi", "weights", "scripts.stream_compress_omni_media:compress_sensitive_e8_spin8", "experimental",
     gpu="optional", family="e8", reach="stream_compress_omni_media lane 'sensitive_e8_spin8'",
     summary="E8 2-bit with spin8 rotation for sensitive tensors in the omni media stream.",
     notes="Probably e8_2bit + spin8 (not byte-compared); kept separate until verified.")
_add("e8", "media", f"{_QL}.e8_lattice_compressor:PackedE8Weight", "experimental",
     gpu="optional", family="e8", reach="compressed_media_specialists_runtime quant_formats/allow-list",
     summary="Media-runtime 'e8' quant format (generic E8-lattice payload).",
     notes="Name-only link to e8_lattice: not verified that payloads are interchangeable.")
_add("lossless_passthrough", "media", "scripts.stream_compress_omni_media:stream_compress_omni_media", "experimental",
     gpu="none", family="passthrough", kind="codec", reach="omni stream lane 'lossless_passthrough'; omni v2 CODEC_LOSSLESS",
     summary="Tensor stored uncompressed (1-D params, norms, vocoder/VAE tokens).")
_add("lossless_bf16_fallback", "media", "scripts.stream_compress_omni_media:stream_compress_omni_media", "experimental",
     gpu="none", family="passthrough", reach="stream_compress_omni_media.py:3024",
     summary="bf16 fallback written when a lane fails (stream_compress_omni_media).")

# ----- weights: independent generic codecs -----------------------------------
_add("neural_compress", "weights", f"{_QL}.neural_compress:compress_tensor", "experimental",
     loader=f"{_QL}.neural_compress:dequantize_tensor", gpu="none", family="int-groupquant",
     magic="helix-neural-compress-v1",
     reach="lazy imports in model_release/ultimate_adapters (sleep cycle path)",
     summary="SVD low-rank + group-quantised int2/int4 'release' artefacts (json format helix-neural-compress-v1).")
_add("neural_int2", "weights", f"{_QL}.neural_compress:_quantize_matrix_int2", "experimental",
     gpu="none", family="int-groupquant", reach="neural_compress internals",
     summary="Group-quantised 2-bit matrices inside neural_compress.")
_add("neural_int4", "weights", f"{_QL}.neural_compress:_quantize_matrix_int4", "experimental",
     gpu="none", family="int-groupquant", reach="neural_compress internals",
     summary="Group-quantised 4-bit matrices inside neural_compress.")
_add("packed_int2_mlp", "weights", f"{_QL}.packed_int2:quantize_mlp_weights_int2", "live",
     loader=f"{_QL}.torch_int2:decode_int2", gpu="none", family="int-groupquant", magic="FORMAT_INT2_MLP",
     reach="split_brain_trainer.py:40 top-level import (helix-split-brain-learner.service)",
     summary="Learner-MLP int2 payload (not an LLM codec); torch_int2.decode_int2 decodes the identical byte layout (bit-exact probe).")

# ----- KV --------------------------------------------------------------------
_add("fractal_kv", "kv", f"{_QL}.fractal_kv_100m:FractalLambda24KVPyramid", "live",
     gpu="optional", family="e8", magic=None,
     reach="serve_compressed_5090.py:98 imports fractal_kv_100m",
     summary="3-level E8 1.6-bit-K / Leech pyramid KV cache with an NVMe page store.")
_add("spectral_wavelet_kv", "kv", f"{_QL}.spectral_wavelet_kv_compressor:SpectralWaveletKVCompressor", "live",
     gpu="optional", family="wavelet",
     reach="serve:102 imports helix_10b_wavelet_pyramid_bridge which imports it",
     summary="2-D spatio-temporal wavelet + E8 + tANS KV compressor.")
_add("e8_simhash_dag_kv", "kv", f"{_QL}.e8_simhash_dag_kv_dedup:E8SimHashDAGKVStore", "experimental",
     gpu="optional", family="e8", magic="E8DGFP32|E8DGRSD1",
     reach="benchmark scripts only (bench_long_context_niah); not on the serve path",
     summary="Content-addressed KV page dedup with sparse E8 residuals.")
_add("billion_token_kv", "kv", f"{_QL}.billion_token_kv_pyramid:BillionTokenKVPyramid", "live",
     gpu="optional", family="e8", reach="serve_compressed_5090.py:87 imports it",
     summary="Pyramid KV store built on fractal_kv + leech24 + spectral wavelet.")
_add("kv_page_codec", "kv", f"{_QL}.blackwell_elastic_kv_vvram_pager:KVPageCodec", "test-only",
     gpu="optional", family="fp8", magic="HLXKV01\\x00",
     reach="census: test-only", summary="KV page encode/decode in bf16 / fp8-E4M3 / int4-packed (.hlx_kv store).")
_add("paged_kv_fp8_nvfp4", "kv", f"{_QL}.blackwell_fp8_nvfp4_kv_attention_cubin:quantize_fp8_e4m3_paged_kv",
     "experimental", gpu="optional", family="fp8",
     reach="qwen4_e8_native_runtime lazy import (hub-only); module has a CPU reference path (:3086)",
     summary="Paged-KV FP8-E4M3 / NVFP4-E2M1 quantisers (block scales) feeding a Blackwell flash-decode attention cubin.")
_add("e8_kv", "kv", "scripts.export_helix_gguf:pack_e8_kv_blocks", "live",
     aliases=("hlx_e8_kv", "ggml_type_hlx_e8_kv"), loader="scripts.export_helix_gguf:unpack_e8_kv_blocks",
     gpu="none", family="e8", ggml_type=43,
     reach="GGUF export (tests-only caller); C header mirrors it in cpp/helix_ggml",
     summary="GGUF E8-KV block: 54 B K (1.6-bit) + 34 B V (1-bit) = 88 B per 256 elements; ggml type 43.",
     notes="Status 'live' is the format's role; the exporter itself has no CLI caller (census).")
_add("e8_kv_xnor", "kv", "scripts.export_helix_gguf:pack_e8_kv_blocks", "experimental",
     gpu="none", family="e8",
     reach="BLOCK_BYTES_E8_KV_XNOR=120 in export_helix_gguf; no ggml type id",
     summary="E8-KV block plus a 32-byte XNOR sign hash (120 B); not in the ggml type table.")

# ----- activations -----------------------------------------------------------
_add("wavelet_haar_activation", "activations", f"{_QL}.wavelet_haar_activation_codec:WaveletSparseLinear",
     "experimental", gpu="optional", family="wavelet", reach="imported by fused_sqa_motif_compressor",
     summary="Runtime Haar-wavelet activation sparsity (not a storage codec).")

# ----- media / voice ---------------------------------------------------------
_add("omni_voice_e8", "media", f"{_QL}.omni_voice_realtime_e8_codec:StreamingE8VoiceCodec", "test-only",
     gpu="optional", family="e8", magic="E8VOIC01|E8VFRM01|E8VDNA01",
     reach="census: test-only", summary="Streaming E8 voice codec (64-D frames, ~1.32 kbps) with its own magics.",
     notes="Not registered in the media runtime allow-list.")
_add("omni_e8_latent_bus", "media", f"{_QL}.unified_omni_e8_latent_bus:UnifiedOmniE8LatentBus", "experimental",
     gpu="optional", family="e8", reach="census: live only through string edges",
     summary="Multimodal latent bus quantised on E8 (encode_to_bus / decode_from_bus).")

# ----- omni lanes (routing names, not codecs) --------------------------------
_LANES = (
    ("moe_expert_cube", "ultra_squeeze_v3"),
    ("dit_lie_transport", "cross_layer_lie_transport"),
    ("vocab_embedding", "ple_e8_tans"),
    ("sensitive_e8_spin8", "e8_2bit_spin8_hifi"),
    ("lossless_passthrough", "lossless_passthrough"),
)
for _lane, _codec in _LANES:
    _add(_lane, "media", "scripts.stream_compress_omni_media:classify_media_tensor", "experimental",
         namespace="lane", kind="lane", routes_to=_codec, gpu="none", family="routing",
         reach="stream_compress_omni_media.py:524 lane enum",
         summary=f"Omni media routing lane that emits codec '{_codec}'.")

# ----- device / runtime format tags (separate id spaces) ---------------------
for _n, _al, _code, _dom in (
    ("bf16", ("bfloat16", "raw_bf16"), 0, "kv"),
    ("fp8_e4m3", ("fp8_e4m3fn", "fp8"), 1, "kv"),
    ("int4_packed", ("int4",), 2, "kv"),
):
    _add(_n, _dom, f"{_QL}.blackwell_elastic_kv_vvram_pager:KV_FORMAT_TO_CODE", "test-only",
         namespace="kvpage", aliases=_al, code=_code, kind="format_tag", gpu="none", family="kvpage",
         reach="KV_FORMAT_TO_CODE (blackwell_elastic_kv_vvram_pager.py:159); module is test-only",
         summary=f"KV page storage format tag {_code} ('.hlx_kv' fmt code).")

for _n, _al, _code in (
    ("raw_bf16", ("bf16", "raw_fp16", "fp16"), 0),
    ("fp8_e4m3fn", ("fp8",), 1),
    ("int4_packed", ("int4",), 2),
):
    _add(_n, "weights", f"{_QL}.blackwell_elastic_vram_uva_engine:QUANT_FORMAT_TO_CODE", "experimental",
         namespace="uva", aliases=_al, code=_code, kind="format_tag", gpu="required", family="uva",
         reach="QUANT_FORMAT_TO_CODE (blackwell_elastic_vram_uva_engine.py:111); hub-only lazy import",
         summary=f"UVA streaming-engine kernel format id {_code}.",
         notes="Note raw_fp16/fp16 map to the bf16 id here (name-level, not a real fp16 path).")

for _n, _al, _code in (
    ("fp8_e4m3fn", ("fp8",), 0),
    ("int4_packed", ("int4", "nvfp4"), 1),
    ("lut2_packed", ("lut2", "e8_2bit"), 2),
    ("raw_bf16", ("bf16",), 3),
):
    _add(_n, "weights", f"{_QL}.blackwell_spark_nvme_vram_expander:SLAB_FORMAT_NAME_TO_CODE", "experimental",
         namespace="slab", aliases=_al, code=_code, kind="format_tag", gpu="required", family="slab",
         reach="SLAB_FORMAT_NAME_TO_CODE (blackwell_spark_nvme_vram_expander.py:140); hub-only lazy import",
         summary=f"NVMe slab payload format id {_code}.",
         notes="Integer ids disagree with kvpage/uva (fp8=0 here, 1 there; int4=1 here, 2 there; bf16=3 here, 0 there). "
               "The aliases 'nvfp4' -> int4_packed and 'e8_2bit' -> lut2_packed are name collisions with core codecs.")

for _n, _code in (
    ("compressed_wire_lut2", 0),
    ("compressed_wire_nvfp4", 1),
    ("uncompressed_wire_bf16", 2),
):
    _add(_n, "wire", f"{_QL}.blackwell_compressed_wire_vvram_cubin:SUPPORTED_WIRE_FORMATS", "test-only",
         namespace="wirefmt", kind="format_tag", gpu="required", family="wire-expert",
         reach="SUPPORTED_WIRE_FORMATS (blackwell_compressed_wire_vvram_cubin.py:134); module is test-only",
         summary="Expert-weight wire format for the vVRAM fabric (LUT2 / NVFP4 / bf16 payload).")

# ----- wire byte codecs: two incompatible id registries ----------------------
for _n, _al, _code in (
    ("raw", ("none", "passthrough"), 0),
    ("zstd", (), 1),
    ("lz4", (), 2),
    ("zlib", (), 3),
):
    _add(_n, "wire", f"{_QL}.blackwell_cluster_vvram_fabric:compress_wire_payload", "test-only",
         namespace="hlxv", aliases=_al, code=_code, kind="codec", gpu="none", family="wire", magic="HLXV",
         loader=f"{_QL}.blackwell_cluster_vvram_fabric:decompress_wire_payload",
         reach="CODEC_NAME_TO_CODE (blackwell_cluster_vvram_fabric.py:106); module is test-only",
         summary=f"HLXV wire-frame byte codec, id {_code}.",
         notes="ids conflict with the 'dual' namespace (ZLIB is 3 here, 1 there). Never merge.")

for _n, _code in (
    ("none", 0),
    ("zlib", 1),
    ("zstd", 2),
    ("fp8_zlib", 3),
    ("fp8_zstd", 4),
    ("e8_delta_zlib", 5),
    ("e8_delta_zstd", 6),
):
    _add(_n, "wire", f"{_QL}.dual_blackwell_disagg_spec_fabric:_compress_payload", "experimental",
         namespace="dual", code=_code, kind="codec", gpu="none" if _code <= 2 else "optional", family="wire",
         loader=f"{_QL}.dual_blackwell_disagg_spec_fabric:_decompress_payload",
         reach="VALID_CODECS (dual_blackwell_disagg_spec_fabric.py:233); lazy import from qwen4 runtime :21735",
         summary=f"Disaggregated-fabric transfer packet codec, id {_code}.",
         notes="ids conflict with the 'hlxv' namespace. fp8_* / e8_delta_* transform tensors before the byte codec.")


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------
def _fold(text: str) -> str:
    return str(text).strip().casefold()


_BY_QUALIFIED: dict[str, CodecSpec] = {}
_LOOKUP: dict[tuple[str, str], CodecSpec] = {}     # (namespace, folded name or alias) -> spec


def _build_index() -> None:
    for spec in _SPECS:
        if spec.domain not in DOMAINS:
            raise ValueError(f"{spec.qualified}: bad domain {spec.domain!r}")
        if spec.status not in STATUSES:
            raise ValueError(f"{spec.qualified}: bad status {spec.status!r}")
        if spec.gpu not in GPU_LEVELS:
            raise ValueError(f"{spec.qualified}: bad gpu level {spec.gpu!r}")
        if (spec.target is None) != (spec.status == "selector"):
            raise ValueError(f"{spec.qualified}: only selectors may have target=None")
        if spec.qualified in _BY_QUALIFIED:
            raise ValueError(f"duplicate codec {spec.qualified!r}")
        _BY_QUALIFIED[spec.qualified] = spec
        for key in (spec.name, *spec.aliases):
            slot = (spec.namespace, _fold(key))
            if slot in _LOOKUP and _LOOKUP[slot] is not spec:
                raise ValueError(f"alias {key!r} in namespace {spec.namespace!r} claimed by both "
                                 f"{_LOOKUP[slot].qualified!r} and {spec.qualified!r}")
            _LOOKUP[slot] = spec


_build_index()
NAMESPACES: tuple[str, ...] = tuple(dict.fromkeys(s.namespace for s in _SPECS))


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def namespaces() -> tuple[str, ...]:
    return NAMESPACES


def _split(name: str, namespace: str | None) -> tuple[str, str]:
    text = str(name).strip()
    if namespace is not None:
        ns = namespace
        if ":" in text and text.split(":", 1)[0].casefold() == ns:
            text = text.split(":", 1)[1]
        return ns, text
    if ":" in text:
        head, tail = text.split(":", 1)
        if head.casefold() in NAMESPACES:
            return head.casefold(), tail
    return CORE, text


def get_spec(name: str, *, namespace: str | None = None) -> CodecSpec:
    """Return the :class:`CodecSpec` for a canonical name or alias.

    ``name`` may be ``"<namespace>:<name>"``.  A bare name is looked up in the
    ``core`` namespace only; if it exists elsewhere the error says where.
    """
    ns, bare = _split(name, namespace)
    spec = _LOOKUP.get((ns, _fold(bare)))
    if spec is not None:
        return spec
    elsewhere = sorted({s.qualified for (n, k), s in _LOOKUP.items() if k == _fold(bare) and n != ns})
    hint = f"; did you mean one of: {', '.join(elsewhere)}" if elsewhere else ""
    raise UnknownCodec(f"unknown codec {name!r} in namespace {ns!r}{hint}")


def canonical(name: str, *, namespace: str | None = None) -> str:
    """Canonical qualified name (``name`` for core, ``ns:name`` otherwise)."""
    return get_spec(name, namespace=namespace).qualified


def split_target(target: str) -> tuple[str, str]:
    module, sep, symbol = target.partition(":")
    if not sep or not module or not symbol:
        raise ValueError(f"bad target {target!r}; expected 'module:symbol'")
    return module, symbol


def _import_target(target: str) -> Any:
    module_name, symbol = split_target(target)
    if module_name.split(".", 1)[0] == "scripts" and str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))      # scripts/ is a namespace package at the repo root
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in symbol.split("."):
        obj = getattr(obj, part)
    return obj


def resolve(name: str, *, namespace: str | None = None) -> Any:
    """Lazily import and return the target object of a codec.

    Selectors (``auto``) are refused: they name a *choice*, not an implementation.
    """
    spec = get_spec(name, namespace=namespace)
    if spec.target is None:
        raise SelectorNotResolvable(f"{spec.qualified!r} is a selector (routes to {spec.routes_to}); choose a codec")
    return _import_target(spec.target)


def resolve_loader(name: str, *, namespace: str | None = None) -> Any:
    """Lazily import the load/decode-side object of a codec (if it declares one)."""
    spec = get_spec(name, namespace=namespace)
    if spec.loader is None:
        raise UnknownCodec(f"codec {spec.qualified!r} declares no loader")
    return _import_target(spec.loader)


def list_codecs(domain: str | None = None, status: str | None = None, *,
                namespace: str | None = None, kind: str | None = None) -> list[CodecSpec]:
    """Canonical entries, optionally filtered; deterministic order (table order)."""
    if domain is not None and domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    if status is not None and status not in STATUSES:
        raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
    out = []
    for spec in _SPECS:
        if domain is not None and spec.domain != domain:
            continue
        if status is not None and spec.status != status:
            continue
        if namespace is not None and spec.namespace != namespace:
            continue
        if kind is not None and spec.kind != kind:
            continue
        out.append(spec)
    return out


def all_names(*, namespace: str | None = None) -> list[str]:
    """Every accepted lookup key (canonical names and aliases), qualified, sorted."""
    keys = []
    for spec in _SPECS:
        if namespace is not None and spec.namespace != namespace:
            continue
        prefix = "" if spec.namespace == CORE else f"{spec.namespace}:"
        keys.extend(f"{prefix}{k}" for k in (spec.name, *spec.aliases))
    return sorted(keys)


def _iter_targets(specs: Iterable[CodecSpec]) -> Iterable[tuple[str, str]]:
    for spec in specs:
        if spec.target:
            yield spec.qualified, spec.target
        if spec.loader:
            yield spec.qualified + "#loader", spec.loader
