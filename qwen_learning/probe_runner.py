"""Validate externally captured native-router off/on/off evidence.

This module DOES NOT execute Qwen, collect GPU tensors, or attest hardware use.
It validates reported tensor observations and their required runtime metadata.
Answer text, changed logits, and server LoRA listings are not expert telemetry.

CLI:
  python -m qwen_learning.probe_runner --requirements
  python -m qwen_learning.probe_runner --example
  python -m qwen_learning.probe_runner router-probe-bundle.json
  python -m qwen_learning.probe_runner cpu-bundle.json --allow-cpu

Only the schema below is accepted. The inaccessible original handoff receipt's
layout is unknown; it must be exported to this schema without inventing fields.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from .router import RouterError, analyze_routing_probe

MAX_BUNDLE_BYTES = 16 * 1024 * 1024
PHASES = ("off_before", "on", "off_after")
IDENTITY_FIELDS = ("backend", "device", "llama_cpp_version", "probe_version", "probe_sha256",
                   "adapter_sha256", "source_sha256", "router_tensor", "telemetry")


def runtime_requirements():
    """Machine-readable collector contract; metadata remains external testimony."""
    return {
        "schema_version": 1, "kind": "qwen_router_off_on_off",
        "bundle_fields": ["schema_version", "kind", "expected_experts", "total_experts", "layer", "runs"],
        "phases_in_order": list(PHASES),
        "run_fields": ["token_ids", "experts", "weights", "sequence_id", "fresh_sequence", "adapter_scale", "runtime"],
        "runtime_fields": list(IDENTITY_FIELDS) + ["loader_confirmed_router"],
        "identity_scope": "same runtime fields across all phases; source_sha256 maps every model shard label to its full SHA256",
        "observations": "experts and corresponding weights from native selected-expert and mixture tensors for the named layer",
        "default_backend": "CUDA",
        "fresh_sequences": "unique sequence_id per phase, fresh_sequence=true, identical complete token_ids",
        "scales": "off_before=0, on nonzero within [-1,1], off_after=0",
        "default_success": "expert membership changes, expert count is fixed, membership and mixtures restore",
        "file_hashes": "64 lowercase hexadecimal digits; full checkpoint shard hashes, adapter and probe binary hashes",
        "evidence_limit": "Validator checks supplied data and attestations; it does not independently observe or authenticate GPU execution",
        "unsupported": ["answer_changes_as_router_evidence", "unknown_legacy_receipt_layout", "missing_native_tensor_data"],
    }


def example_bundle():
    """An intentionally incomplete collector template, never fabricated evidence."""
    runtime = {"backend": "CUDA", "device": "<actual GPU name>", "llama_cpp_version": "<actual build>",
               "probe_version": "<collector version>", "probe_sha256": "<full probe binary SHA256>",
               "adapter_sha256": "<full adapter SHA256>", "source_sha256": {"<shard filename>": "<full shard SHA256>"},
               "router_tensor": "blk.0.ffn_gate_inp.weight", "telemetry": "native_router_tensor",
               "loader_confirmed_router": False}
    return {"schema_version": 1, "kind": "qwen_router_off_on_off", "expected_experts": 8,
            "total_experts": "<read from model metadata>", "layer": 0,
            "runs": {phase: {"token_ids": [], "experts": [], "weights": [], "sequence_id": phase,
                     "fresh_sequence": False, "adapter_scale": 1.0 if phase == "on" else 0.0,
                     "runtime": copy.deepcopy(runtime)} for phase in PHASES}}


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _label(value):
    return isinstance(value, str) and 1 <= len(value) <= 256 and not any(ord(c) < 32 for c in value)


def _result(status, issues, comparison=None, *, runtime=None):
    return {"schema_version": 1, "status": status, "issues": issues,
            "evidence_scope": "external_probe_report_only", "comparison": comparison,
            "runtime_attestation": runtime, "hardware_execution_independently_verified": False,
            "activation_approved": False, "quality_improvement": "not_measured"}


def validate_probe_data(bundle, *, require_cuda=True, require_membership_change=True,
                        expected_adapter_sha256=None, expected_source_sha256=None):
    """Validate data and external runtime claims without treating them as attested facts.

    verified means the supplied report meets the explicit comparison contract.
    blocked means data may be present but required runtime evidence is missing.
    rejected means malformed/inconsistent data or a failed numeric comparison.
    """
    if type(require_cuda) is not bool or type(require_membership_change) is not bool:
        return _result("rejected", ["Validation options must be booleans"])
    if not isinstance(bundle, dict) or type(bundle.get("schema_version")) is not int or bundle.get("schema_version") != 1:
        return _result("rejected", ["Unsupported or missing schema_version"])
    if bundle.get("kind") != "qwen_router_off_on_off":
        return _result("rejected", ["Unsupported probe kind; legacy layouts must be explicitly exported"])
    layer = bundle.get("layer")
    if type(layer) is not int or not 0 <= layer <= 1024:
        return _result("rejected", ["Invalid router layer"])
    total = bundle.get("total_experts")
    if type(total) is not int or not 1 <= total <= 8192:
        return _result("rejected", ["Actual total_experts metadata is required"])
    runs = bundle.get("runs")
    if not isinstance(runs, dict) or set(runs) != set(PHASES):
        return _result("rejected", ["Exactly off_before, on and off_after runs are required"])
    try:
        comparison = analyze_routing_probe(*(runs[p] for p in PHASES), bundle.get("expected_experts"), total_experts=total)
    except (RouterError, TypeError, OverflowError) as exc:
        return _result("rejected", [str(exc)])
    missing, invalid = [], []
    if not comparison["mixture_evidence_available"]:
        missing.append("Native mixture weights are required in all phases")
    metadata = []
    sequences = []
    for phase in PHASES:
        run = runs[phase]
        if run.get("fresh_sequence") is not True:
            missing.append(f"{phase}: fresh_sequence=true attestation required")
        seq = run.get("sequence_id")
        if not _label(seq):
            missing.append(f"{phase}: sequence_id required")
        else:
            sequences.append(seq)
        scale = run.get("adapter_scale")
        if type(scale) not in (int, float) or not -1 <= scale <= 1:
            invalid.append(f"{phase}: invalid adapter scale")
        elif (phase == "on" and scale == 0) or (phase != "on" and scale != 0):
            invalid.append(f"{phase}: scale does not match off/on/off phase")
        rt = run.get("runtime")
        if not isinstance(rt, dict):
            missing.append(f"{phase}: runtime metadata required")
            continue
        metadata.append(rt)
        for key in ("backend", "device", "llama_cpp_version", "probe_version"):
            if not _label(rt.get(key)):
                missing.append(f"{phase}: {key} required")
        if require_cuda and rt.get("backend") != "CUDA":
            missing.append(f"{phase}: CUDA execution attestation required")
        if rt.get("loader_confirmed_router") is not True:
            missing.append(f"{phase}: loader confirmation of actual router tensor required")
        if rt.get("router_tensor") != f"blk.{layer}.ffn_gate_inp.weight":
            invalid.append(f"{phase}: router tensor identity does not match layer")
        if rt.get("telemetry") != "native_router_tensor":
            missing.append(f"{phase}: native router tensor telemetry required")
        for key in ("probe_sha256", "adapter_sha256"):
            if not _hash(rt.get(key)):
                missing.append(f"{phase}: valid {key} required")
        sources = rt.get("source_sha256")
        if (not isinstance(sources, dict) or not 1 <= len(sources) <= 64 or
                any(not _label(k) or not _hash(v) for k, v in sources.items())):
            missing.append(f"{phase}: full source shard SHA256 map required")
        if expected_adapter_sha256 is not None and (not _hash(expected_adapter_sha256) or rt.get("adapter_sha256") != expected_adapter_sha256):
            invalid.append(f"{phase}: adapter hash differs from independently supplied expectation")
        if expected_source_sha256 is not None and sources != expected_source_sha256:
            invalid.append(f"{phase}: source hashes differ from independently supplied expectation")
    if len(sequences) == 3 and len(set(sequences)) != 3:
        invalid.append("Each phase must attest a distinct fresh sequence")
    if len(metadata) == 3:
        for field in IDENTITY_FIELDS:
            if metadata[0].get(field) != metadata[1].get(field) or metadata[0].get(field) != metadata[2].get(field):
                invalid.append(f"Runtime identity changed between phases: {field}")
    runtime_summary = None
    if len(metadata) == 3:
        first = metadata[0]
        runtime_summary = {"status": "externally_supplied_not_independently_authenticated"}
        # Never echo malformed raw objects/nonfinite numbers into the JSON result.
        for field in IDENTITY_FIELDS:
            value = first.get(field)
            if field == "source_sha256":
                runtime_summary[field] = value if isinstance(value, dict) and 1 <= len(value) <= 64 and all(
                    _label(k) and _hash(v) for k, v in value.items()) else None
            else:
                valid = _hash(value) if field.endswith("sha256") else _label(value)
                runtime_summary[field] = value if valid else None
    if invalid:
        return _result("rejected", invalid + missing, comparison, runtime=runtime_summary)
    failures = []
    if not comparison["restoration_passed"]:
        failures.append("Disabling the adapter did not restore original routing/mixtures")
    if not comparison["routing_effect_observed"]:
        failures.append("No routing effect observed; attachment test cannot pass")
    if require_membership_change and not comparison["membership_changed_tokens"]:
        failures.append("No expert membership change observed; mixture-only changes do not establish expert selection")
    if failures:
        return _result("rejected", failures + missing, comparison, runtime=runtime_summary)
    return _result("blocked" if missing else "verified", missing, comparison, runtime=runtime_summary)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON value: " + value)


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def validate_probe_bundle(path, **kwargs):
    """Read a bounded JSON bundle; absent files are explicitly not_run."""
    if path is None:
        return _result("not_run", ["No native router probe bundle supplied"])
    try:
        path = Path(path)
        if path.stat().st_size > MAX_BUNDLE_BYTES:
            return _result("rejected", ["Probe bundle exceeds 16 MiB limit"])
        raw = path.read_bytes()
        if len(raw) > MAX_BUNDLE_BYTES:
            return _result("rejected", ["Probe bundle exceeds 16 MiB limit"])
    except FileNotFoundError:
        return _result("not_run", ["Native router probe bundle does not exist"])
    except OSError as exc:
        return _result("blocked", ["Cannot read native router probe bundle: " + str(exc)])
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        return _result("rejected", ["Invalid probe JSON: " + str(exc)])
    result = validate_probe_data(data, **kwargs)
    result["bundle_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow non-CUDA evidence; never identifies it as GPU validation")
    parser.add_argument("--allow-mixture-only", action="store_true", help="Test attachment effect without requiring changed expert membership")
    parser.add_argument("--requirements", action="store_true")
    parser.add_argument("--example", action="store_true")
    args = parser.parse_args(argv)
    if args.requirements or args.example:
        print(json.dumps(example_bundle() if args.example else runtime_requirements(), indent=2, allow_nan=False))
        return 0
    result = validate_probe_bundle(args.bundle, require_cuda=not args.allow_cpu,
                                   require_membership_change=not args.allow_mixture_only)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
