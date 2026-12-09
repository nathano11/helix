"""Activation gate for staged Node B deltas.

A staged delta is accepted only when:
  - its SHA-256 matches the expected digest,
  - it was evaluated on train/val data only (frozen_eval untouched),
  - the candidate validation metric improves by at least min_improvement.

The gate writes a receipt and never silently activates a delta. A separate
explicit activation step is required and remains auditable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

GATE_SCHEMA = "helix-split-brain-delta-gate-v1"
LINEAGE_SCHEMA = "helix-split-lineage-proof-v1"
_QUANT_FILENAME_MARKERS = ("int2", "nvfp4", "nf4", "fp4", "int4", "q4_0", "q4_k", "q2_k")
_QUANT_TENSOR_MARKERS = ("::nvfp4_u8", "::nvfp4_scales", "::int2", ".int2_", ".qweight", "packed_u8")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("metric must be a number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("metric must be a number") from None
    if not math.isfinite(number):
        raise ValueError("metric must be finite")
    return number


def _read_safetensors_header(path: Path) -> tuple[list[str], dict[str, Any]]:
    """Read tensor names & __metadata__ from a .safetensors header using stdlib only."""
    try:
        with path.open("rb") as fh:
            prefix = fh.read(8)
            if len(prefix) < 8:
                return [], {}
            header_len = struct.unpack("<Q", prefix)[0]
            if header_len == 0 or header_len > 32 * 1024 * 1024:
                return [], {}
            raw = fh.read(header_len)
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            return [], {}
        meta = obj.get("__metadata__")
        keys = [k for k in obj.keys() if k != "__metadata__"]
        return keys, (meta if isinstance(meta, dict) else {})
    except Exception:
        return [], {}


def _detect_quantized_artifact(path: Path) -> tuple[bool, str | None, dict[str, Any]]:
    """Detect quantized deltas (NVFP4/NF4/int2/int4) via safetensors header keys or filename."""
    lower_name = path.name.lower()
    header_keys: list[str] = []
    header_meta: dict[str, Any] = {}
    if path.suffix.lower() == ".safetensors":
        header_keys, header_meta = _read_safetensors_header(path)
        for key in header_keys:
            kl = key.lower()
            if "::nvfp4" in kl:
                return True, "nvfp4", header_meta
            if any(m in kl for m in _QUANT_TENSOR_MARKERS):
                return True, "quantized_safetensors", header_meta
        qfmt = str(header_meta.get("quant_format") or header_meta.get("profile") or "").lower()
        if any(m in qfmt for m in _QUANT_FILENAME_MARKERS):
            return True, qfmt, header_meta
    for marker in _QUANT_FILENAME_MARKERS:
        if marker in lower_name:
            return True, marker, header_meta
    return False, None, header_meta


def _verify_lineage_proof(
    proof: dict[str, Any],
    *,
    header_meta: dict[str, Any],
) -> tuple[bool, bool, str]:
    """Mechanically verify a split-lineage proof dict and cross-check safetensors metadata."""
    if not isinstance(proof, dict) or proof.get("schema") != LINEAGE_SCHEMA:
        return False, True, "invalid split lineage proof schema"
    if proof.get("frozen_eval_touched") is not False:
        return False, True, "lineage proof reports frozen_eval was touched"
    if int(proof.get("frozen_eval_leak_count", 1)) != 0:
        return False, True, "lineage proof reports frozen_eval leakage"
    if int(proof.get("train_val_overlap_count", 1)) != 0:
        return False, False, "lineage proof reports train/val problem overlap"
    if int(proof.get("split_mismatch_count", 1)) != 0:
        return False, False, "lineage proof reports split hash mismatch"
    if proof.get("verified") is not True:
        return False, False, f"lineage proof not verified: {proof.get('reason', 'unknown')}"
    try:
        salt = str(proof["salt"])
        train_sha = str(proof["train_set_sha256"])
        val_sha = str(proof["val_set_sha256"])
        fe_sha = str(proof["frozen_eval_set_sha256"])
        tc = int(proof["train_count"])
        vc = int(proof["val_count"])
        fc = int(proof["dataset_frozen_eval_count"])
        declared_chain = str(proof["lineage_chain_sha256"]).lower()
    except (KeyError, TypeError, ValueError):
        return False, False, "lineage proof missing required hash commitment fields"
    expected_chain = hashlib.sha256(
        f"{salt}|{train_sha}|{val_sha}|{fe_sha}|{tc}|{vc}|{fc}".encode("utf-8")
    ).hexdigest()
    if declared_chain != expected_chain:
        return False, False, "lineage proof chain sha256 mismatch (tampered proof)"
    embedded_chain = str(header_meta.get("lineage_chain_sha256") or "").strip().lower()
    if embedded_chain and embedded_chain != expected_chain:
        return False, False, "artifact header lineage_chain_sha256 disagrees with lineage proof"
    return True, False, "mechanical split lineage verified"


def gate_delta(
    delta_path: str | Path,
    expected_sha256: str,
    *,
    baseline_metric: float,
    candidate_metric: float,
    min_improvement: float = 0.02,
    frozen_eval_touched: bool = False,
    state_dir: str | Path | None = None,
    lineage_proof: dict[str, Any] | None = None,
    quantized_eval_metric: float | None = None,
    quantized_parity: dict[str, Any] | None = None,
    min_quant_cosine: float = 0.90,
    require_quantized_eval: bool | None = None,
) -> dict[str, Any]:
    path = Path(delta_path)
    if not path.is_file():
        raise ValueError("delta file does not exist")
    if type(expected_sha256) is not str or len(expected_sha256) != 64:
        raise ValueError("expected_sha256 must be a 64-character hex digest")
    exp_hex = expected_sha256.lower()
    actual = _sha256(path)
    baseline = _finite(baseline_metric)
    candidate = _finite(candidate_metric)
    minimum = _finite(min_improvement)
    min_cos = _finite(min_quant_cosine)
    if minimum < 0.0:
        raise ValueError("min_improvement must be non-negative")
    if not (0.0 <= min_cos <= 1.0):
        raise ValueError("min_quant_cosine must be in [0.0, 1.0]")

    is_quantized, quant_kind, header_meta = _detect_quantized_artifact(path)
    must_verify_quant = is_quantized if require_quantized_eval is None else bool(require_quantized_eval or is_quantized)

    # Mechanical split-lineage verification (overrides honor-system bool whenever proof or metadata is present!)
    lineage_verified: bool | None = None
    lineage_reason = "no_lineage_proof_supplied"
    lineage_chain: str | None = None
    eff_frozen_touched = bool(frozen_eval_touched)
    if str(header_meta.get("frozen_eval_touched") or "").strip().lower() in ("true", "1", "yes"):
        eff_frozen_touched = True
        lineage_verified = False
        lineage_reason = "artifact header marks frozen_eval_touched=true"
    if lineage_proof is not None:
        lin_ok, lin_fe_touched, lin_msg = _verify_lineage_proof(lineage_proof, header_meta=header_meta)
        lineage_verified = lin_ok
        lineage_reason = lin_msg
        lineage_chain = str(lineage_proof.get("lineage_chain_sha256") or "") or None
        if lin_fe_touched:
            eff_frozen_touched = True

    # Merge explicit quantized_parity with any safetensors __metadata__ parity fields
    parity_info: dict[str, Any] = {}
    if header_meta:
        for k in ("quant_format", "mean_cosine", "post_quant_evaluated", "post_quant_metric", "post_quant_val_loss"):
            if k in header_meta:
                parity_info[k] = header_meta[k]
    if isinstance(quantized_parity, dict):
        parity_info.update(quantized_parity)

    quant_metric_val: float | None = None
    if quantized_eval_metric is not None:
        quant_metric_val = _finite(quantized_eval_metric)
    elif parity_info.get("post_quant_metric") is not None:
        quant_metric_val = _finite(parity_info["post_quant_metric"])

    quant_cosine_val: float | None = None
    if parity_info.get("mean_cosine") is not None:
        quant_cosine_val = _finite(parity_info["mean_cosine"])
        if not (-1.0001 <= quant_cosine_val <= 1.0001):
            raise ValueError("quantized mean_cosine must be in [-1.0, 1.0]")

    effective_metric = quant_metric_val if quant_metric_val is not None else candidate

    if eff_frozen_touched:
        accepted, reason = False, (
            lineage_reason
            if lineage_verified is False
            else "frozen_eval was touched; automatic rejection"
        )
    elif lineage_verified is False:
        accepted, reason = False, lineage_reason
    elif actual != exp_hex:
        accepted, reason = False, "delta sha256 mismatch"
    elif must_verify_quant and quant_metric_val is None and quant_cosine_val is None:
        accepted, reason = False, (
            f"quantized artifact ({quant_kind or 'unknown'}) missing post-quantization evaluation or parity metadata"
        )
    elif must_verify_quant and quant_cosine_val is not None and quant_cosine_val < min_cos:
        accepted, reason = False, (
            f"quantized artifact cosine parity below threshold ({quant_cosine_val:.6f} < {min_cos:.6f})"
        )
    elif quant_metric_val is not None and quant_metric_val < baseline + minimum:
        accepted, reason = False, "post-quantization validation metric did not improve enough"
    elif candidate < baseline + minimum:
        accepted, reason = False, "candidate validation metric did not improve enough"
    else:
        parts = ["sha256 match"]
        if lineage_verified is True:
            parts.append("mechanical split lineage verified")
        else:
            parts.append("frozen_eval untouched")
        if quant_metric_val is not None:
            parts.append("post-quantization validation improvement")
        else:
            parts.append("validation improvement")
        if must_verify_quant and quant_cosine_val is not None:
            parts.append(f"quant cosine={quant_cosine_val:.4f}")
        accepted, reason = True, ", ".join(parts)

    root = Path(state_dir) if state_dir else path.parent.parent / "activation"
    root.mkdir(parents=True, exist_ok=True)
    target = root / ("gate-" + actual[:16] + ".json")
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("activated") is True:
                raise ValueError("refusing to overwrite an already-activated gate receipt")
        except ValueError as exc:
            if "already-activated" in str(exc):
                raise
    receipt = {
        "schema": GATE_SCHEMA,
        "delta": str(path),
        "delta_sha256": actual,
        "expected_sha256": exp_hex,
        "baseline_metric": baseline,
        "candidate_metric": candidate,
        "effective_candidate_metric": effective_metric,
        "min_improvement": minimum,
        "frozen_eval_touched": eff_frozen_touched,
        "lineage_verified": lineage_verified,
        "lineage_chain_sha256": lineage_chain,
        "lineage_reason": lineage_reason,
        "quantized_artifact": is_quantized,
        "quantized_kind": quant_kind,
        "quantized_eval_metric": quant_metric_val,
        "quantized_cosine": quant_cosine_val,
        "quantized_parity": parity_info if parity_info else None,
        "accepted": accepted,
        "activated": False,
        "reason": reason,
        "created_at": int(time.time()),
    }
    _atomic_write_json(target, receipt)
    receipt["receipt_path"] = str(target)
    return receipt


def mark_activated(receipt_path: str | Path, *, actor: str) -> dict[str, Any]:
    """Explicit, auditable activation of an already accepted gate receipt."""
    path = Path(receipt_path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("schema") != GATE_SCHEMA:
        raise ValueError("not a delta-gate receipt")
    if not receipt.get("accepted"):
        raise ValueError("refusing to activate a rejected delta")
    if receipt.get("frozen_eval_touched") or receipt.get("lineage_verified") is False:
        raise ValueError("refusing to activate a delta with failed split-lineage verification")
    if type(actor) is not str or not 1 <= len(actor.strip()) <= 80:
        raise ValueError("actor must be a non-empty string <= 80 chars")
    delta_file = Path(str(receipt.get("delta", "")))
    if not delta_file.is_file():
        raise ValueError("delta file missing at activation time")
    if _sha256(delta_file) != str(receipt.get("delta_sha256", "")).lower():
        raise ValueError("delta file modified since gating (sha256 mismatch)")
    receipt["activated"] = True
    receipt["activated_at"] = int(time.time())
    receipt["activated_by"] = actor.strip()
    _atomic_write_json(path, receipt)
    return receipt
