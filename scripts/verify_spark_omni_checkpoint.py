#!/usr/bin/env python3
"""Spark-side Portable Unified Omni Checkpoint Conversion & Load Verification Test.

Verifies a released `UnifiedOmniBrainModel` directory on DGX Spark (aarch64 GB10) or any host:
  1. Strict portability check: ZERO Windows or host-specific absolute paths in
     `unified_omni_config.json` or `config.json`; verifies `backbone_model_name`,
     `backbone_revision`, and `tokenizer_metadata`.
  2. SHA-256 checksums for all present safetensors artifacts.
  3. Real NVFP4 -> BF16 conversion round-trip check: unpacks
     `omni_cortical_modules_nvfp4.safetensors` and asserts cosine similarity >= 0.99
     against `omni_cortical_modules_bf16.safetensors` (when both are present).
  4. Real `UnifiedOmniBrainModel.load_unified_checkpoint(...)` cold load, multimodal
     `forward_omni`, 4M-context `remember_in_4m_context` + `attend_4m_context`, and
     `OmniCheckpointRuntime.infer(...)` execution (optionally checking `AutoTokenizer`
     load from the portable checkpoint directory!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_learning.omni_harness import OmniCheckpointRuntime, _CorticalServingBackbone
from qwen_learning.unified_omni_model import (
    UnifiedOmniBrainModel,
    is_host_specific_path,
    migrate_unified_checkpoint_to_portable,
    resolve_portable_backbone_source,
    unpack_nvfp4_cortical_state_dict,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_portable_unified_checkpoint(
    ckpt_dir: str | Path,
    *,
    device: str = "cpu",
    check_full_backbone: bool = False,
    require_tokenizer: bool = False,
    min_nvfp4_cosine: float = 0.99,
) -> dict[str, Any]:
    """Run full portability, conversion, and live load verification on a unified checkpoint."""
    t0 = time.perf_counter()
    src = Path(ckpt_dir).resolve()
    cfg_p = src / "unified_omni_config.json"
    if not cfg_p.is_file():
        return {"ok": False, "error": f"unified_omni_config.json not found in {src}"}

    cfg_raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    portability_errors: list[str] = []
    for key in ("backbone_name_or_path", "backbone_model_name"):
        val = cfg_raw.get(key)
        if not val or not isinstance(val, str):
            portability_errors.append(f"missing_{key}")
        elif is_host_specific_path(val):
            portability_errors.append(f"host_specific_path_in_{key}:{val}")
    if not cfg_raw.get("backbone_revision"):
        portability_errors.append("missing_backbone_revision")
    tok_meta = cfg_raw.get("tokenizer_metadata")
    if not isinstance(tok_meta, dict) or not tok_meta.get("portable"):
        portability_errors.append("missing_portable_tokenizer_metadata")

    hf_cfg_p = src / "config.json"
    if hf_cfg_p.is_file():
        hf_cfg = json.loads(hf_cfg_p.read_text(encoding="utf-8"))
        if is_host_specific_path(hf_cfg.get("_name_or_path")):
            portability_errors.append(f"host_specific_path_in_config_json:{hf_cfg.get('_name_or_path')}")

    d_model = int(cfg_raw["d_model"])
    bf16_p = src / "omni_cortical_modules_bf16.safetensors"
    nvfp4_p = src / "omni_cortical_modules_nvfp4.safetensors"
    full_p = src / "unified_omni_model_bf16.safetensors"

    checksums: dict[str, str] = {}
    for fp in (bf16_p, nvfp4_p, full_p):
        if fp.is_file():
            checksums[fp.name] = _sha256_file(fp)

    # 1. Conversion check: unpack NVFP4 cortical weights and compare against BF16 cortical weights
    nvfp4_check: dict[str, Any] = {"checked": False}
    if nvfp4_p.is_file():
        unpacked = unpack_nvfp4_cortical_state_dict(nvfp4_p)
        nvfp4_check = {
            "checked": True,
            "unpacked_tensor_count": len(unpacked),
            "all_finite": all(bool(torch.isfinite(t).all().item()) for t in unpacked.values()),
        }
        if not nvfp4_check["all_finite"]:
            portability_errors.append("nvfp4_non_finite_tensors")
        if bf16_p.is_file():
            from safetensors.torch import load_file  # noqa: PLC0415

            ref_sd = load_file(str(bf16_p), device="cpu")
            cos_vals: list[float] = []
            for k, ref_t in ref_sd.items():
                if k in unpacked and unpacked[k].shape == ref_t.shape and ref_t.numel() >= 64:
                    a = unpacked[k].float().reshape(-1)
                    b = ref_t.float().reshape(-1)
                    if float(a.norm().item()) > 1e-6 and float(b.norm().item()) > 1e-6:
                        cos_vals.append(float(F.cosine_similarity(a, b, dim=0).item()))
            nvfp4_check["compared_tensors"] = len(cos_vals)
            if not cos_vals:
                nvfp4_check["mean_cosine_vs_bf16"] = None
                nvfp4_check["passes_threshold"] = False
                portability_errors.append("nvfp4_conversion_no_comparable_tensors")
            else:
                mean_cos = float(sum(cos_vals) / len(cos_vals))
                nvfp4_check["mean_cosine_vs_bf16"] = round(mean_cos, 6)
                nvfp4_check["passes_threshold"] = mean_cos >= float(min_nvfp4_cosine)
                if not nvfp4_check["passes_threshold"] or not nvfp4_check["all_finite"]:
                    portability_errors.append(f"nvfp4_conversion_cosine_low:{mean_cos:.6f}")

    # 2. Load check: cold load UnifiedOmniBrainModel + forward_omni + 4M context recall
    stub_bb = _CorticalServingBackbone(d_model=d_model)
    omni = UnifiedOmniBrainModel.load_unified_checkpoint(
        src,
        stub_bb,
        load_full_weights=False,
        device=device,
    )
    omni.eval()
    dev_obj = torch.device(device)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long, device=dev_obj)
    rgb = torch.rand((1, 3, omni.cfg.image_size, omni.cfg.image_size), device=dev_obj)
    pcm = torch.randn((1, 800), device=dev_obj) * 0.1
    pts = torch.randn((1, omni.cfg.spatial_num_points, 6), device=dev_obj)
    with torch.no_grad():
        fwd = omni.forward_omni(
            input_ids=ids,
            rgb_images=rgb,
            audio_pcm=pcm,
            spatial_3d=pts,
            decode_modalities=True,
        )
        omni.init_4m_cache(device=dev_obj)
        rem = omni.remember_in_4m_context(input_ids=ids, start_pos=4096)
        att = omni.attend_4m_context(input_ids=ids, position=min(omni.cfg.max_context_tokens - 16, 4_194_200), tile_size=16)

    outputs_finite = all(
        bool(torch.isfinite(fwd[k]).all().item())
        for k in ("pooled_hidden", "joint_embed", "native_rgb_64x64", "native_log_mel", "native_spatial_3d")
    ) and bool(torch.isfinite(att["enriched_hidden"]).all().item())
    if not outputs_finite:
        portability_errors.append("non_finite_forward_outputs")

    # 3. Runtime check: verify OmniCheckpointRuntime loads and infers cleanly
    rt = OmniCheckpointRuntime(src.parent, checkpoint_dir=src)
    rt_inf = rt.infer("Factor a 220-bit semiprime with Kleinjung GNFS", context_position=4096)
    if not rt_inf.get("verified"):
        portability_errors.append(f"runtime_infer_failed:{rt_inf.get('reason')}")

    # 4. Tokenizer load check (supports both AutoTokenizer & direct fast tokenizers.Tokenizer).
    # Any malformed tokenizer_config.json or broken full tokenizer artifact (tokenizer.json / vocab.json /
    # tokenizer.model / spiece.model) fails verification; metadata-only test stubs pass unless require_tokenizer=True.
    tok_check: dict[str, Any] = {"checked": False}
    tok_cfg_p = src / "tokenizer_config.json"
    has_vocab_artifact = any(
        (src / fname).is_file()
        for fname in ("tokenizer.json", "vocab.json", "tokenizer.model", "spiece.model")
    )
    if tok_cfg_p.is_file():
        try:
            json.loads(tok_cfg_p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            portability_errors.append(f"tokenizer_config_invalid_json:{str(exc)[:120]}")
    if has_vocab_artifact or tok_cfg_p.is_file():
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415

            tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
            enc = tok.encode("HELIX portable checkpoint test")
            tok_check = {"checked": True, "ok": len(enc) > 0, "encoded_len": len(enc), "class": type(tok).__name__, "loader": "AutoTokenizer"}
        except Exception as exc:  # noqa: BLE001
            # Fallback to fast Rust tokenizers.Tokenizer directly when transformers versions differ on extra_special_tokens
            tok_json = src / "tokenizer.json"
            if tok_json.is_file():
                try:
                    from tokenizers import Tokenizer  # noqa: PLC0415

                    fast_tok = Tokenizer.from_file(str(tok_json))
                    enc = fast_tok.encode("HELIX portable checkpoint test").ids
                    tok_check = {
                        "checked": True,
                        "ok": len(enc) > 0,
                        "encoded_len": len(enc),
                        "class": "tokenizers.Tokenizer",
                        "loader": "tokenizers_fallback",
                        "auto_tokenizer_note": str(exc)[:160],
                    }
                except Exception as exc2:  # noqa: BLE001
                    tok_check = {"checked": True, "ok": False, "reason": str(exc2)[:200]}
            else:
                tok_check = {"checked": True, "ok": False, "reason": str(exc)[:200]}
        if not tok_check.get("ok") and (has_vocab_artifact or require_tokenizer):
            portability_errors.append(f"tokenizer_load_failed:{tok_check.get('reason', 'empty_encoding')}")
    elif require_tokenizer:
        portability_errors.append("tokenizer_files_missing")

    # 5. Optional full backbone safetensors header verification (without loading 3.5 GB into RAM unless requested)
    full_check: dict[str, Any] = {"present": full_p.is_file(), "checked": False}
    if full_p.is_file():
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(str(full_p), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
        full_check = {
            "present": True,
            "checked": True,
            "tensor_count": len(keys),
            "has_backbone_keys": any(k.startswith("backbone.") for k in keys),
            "has_cortical_keys": any(k.startswith("cortex.") for k in keys),
            "has_4m_keys": any(k.startswith("context_4m.") for k in keys),
        }
        if check_full_backbone and not (full_check["has_backbone_keys"] and full_check["has_cortical_keys"]):
            portability_errors.append("full_safetensors_missing_expected_submodules")
    elif check_full_backbone:
        portability_errors.append("full_safetensors_missing")

    backbone_resolution = resolve_portable_backbone_source(src)
    return {
        "ok": len(portability_errors) == 0,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "checkpoint_dir": str(src),
        "portable_checkpoint": bool(cfg_raw.get("portable_checkpoint")),
        "backbone_model_name": cfg_raw.get("backbone_model_name"),
        "backbone_revision": cfg_raw.get("backbone_revision"),
        "backbone_resolution": backbone_resolution,
        "tokenizer_metadata": tok_meta,
        "tokenizer_load_check": tok_check,
        "checksums": checksums,
        "nvfp4_conversion_check": nvfp4_check,
        "full_safetensors_check": full_check,
        "forward_4m_check": {
            "outputs_finite": outputs_finite,
            "remembered_tokens": rem["appended_tokens"],
            "attended_position": att["telemetry"]["query_position"],
            "max_context_tokens": omni.cfg.max_context_tokens,
        },
        "runtime_infer_check": rt_inf,
        "errors": portability_errors,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify portable UnifiedOmniBrainModel conversion and load on Spark/local")
    ap.add_argument(
        "--checkpoint-dir",
        default=str(ROOT / "state" / "release" / "helix-unified-omni-1.5b"),
        help="Path to unified Omni checkpoint directory",
    )
    ap.add_argument("--device", default="cpu", help="Torch device (cpu or cuda)")
    ap.add_argument("--migrate", action="store_true", help="Migrate checkpoint metadata to portable format before verifying")
    ap.add_argument("--check-full-backbone", action="store_true", help="Assert full unified safetensors exists and contains backbone+cortex+4m keys")
    ap.add_argument("--require-tokenizer", action="store_true", help="Fail verification if a loadable tokenizer is missing or broken")
    ap.add_argument("--min-nvfp4-cosine", type=float, default=0.99)
    args = ap.parse_args()

    if args.migrate:
        migrate_unified_checkpoint_to_portable(args.checkpoint_dir)

    rep = verify_portable_unified_checkpoint(
        args.checkpoint_dir,
        device=args.device,
        check_full_backbone=args.check_full_backbone,
        require_tokenizer=args.require_tokenizer,
        min_nvfp4_cosine=args.min_nvfp4_cosine,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
