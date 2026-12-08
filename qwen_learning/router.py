"""Staged, bounded native router-only LoRA candidates; no server side effects.

Format/shape references (checked 2026-12-04):
https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.cpp
https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py

These validate the file contract, not this installed Qwen4 runtime. Every result
requires loader confirmation, GPU off/on/off and held-out quality/cost evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import uuid

MAX_HEADER = 256 * 1024 * 1024
MAX_STEP_NORM = 0.1
VERSION = "router-candidates-v1"
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


class RouterError(ValueError):
    """Invalid or unsupported input; no candidate is activated."""


class _Reader:
    def __init__(self, fp):
        self.fp = fp
        if hasattr(fp, "getbuffer"):
            self.size = fp.getbuffer().nbytes
        else:
            try:
                self.size = os.fstat(fp.fileno()).st_size
            except (AttributeError, OSError, io.UnsupportedOperation):
                pos = fp.tell()
                fp.seek(0, os.SEEK_END)
                self.size = fp.tell()
                fp.seek(pos)

    def read(self, n):
        if n < 0 or self.fp.tell() + n > min(self.size, MAX_HEADER):
            raise RouterError("Truncated or oversized GGUF header")
        data = self.fp.read(n)
        if len(data) != n:
            raise RouterError("Truncated GGUF header")
        return data

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, keep=True, limit=16 * 1024 * 1024):
        n = self.unpack("Q")
        if n > limit:
            raise RouterError("Oversized GGUF string")
        if keep:
            try:
                return self.read(n).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RouterError("Invalid UTF-8 in GGUF") from exc
        self.skip(n)
        return None

    def skip(self, n):
        if n < 0 or self.fp.tell() + n > min(self.size, MAX_HEADER):
            raise RouterError("Truncated or oversized GGUF header")
        self.fp.seek(n, 1)

    def value(self, typ, keep, depth=0):
        if typ in _SCALARS:
            value = self.unpack(_SCALARS[typ])
            if typ == 7:
                if value not in (0, 1):
                    raise RouterError("Invalid GGUF boolean")
                value = bool(value)
            return value if keep else None
        if typ == 8:
            return self.string(keep)
        if typ == 9:
            if depth >= 4:
                raise RouterError("Nested metadata exceeds parser limit")
            subtype, count = self.unpack("I"), self.unpack("Q")
            if count > 16_000_000:
                raise RouterError("Metadata array exceeds parser limit")
            if subtype in _SCALARS and subtype != 7:
                self.skip(count * struct.calcsize("<" + _SCALARS[subtype]))
            else:
                for _ in range(count):
                    self.value(subtype, False, depth + 1)
            return None  # Never retain tokenizer arrays.
        raise RouterError("Unknown GGUF metadata type")


def _read_gguf_header_stream(fp, path_str: str):
    r = _Reader(fp)
    if r.read(4) != b"GGUF" or r.unpack("I") not in (2, 3):
        raise RouterError("Only little-endian GGUF v2/v3 is supported")
    nt, nk = r.unpack("Q"), r.unpack("Q")
    if nt > 100_000 or nk > 100_000:
        raise RouterError("GGUF count exceeds parser limit")
    metadata = {}
    metadata_types = {}
    seen = set()
    for _ in range(nk):
        key = r.string(limit=65535)
        if key in seen:
            raise RouterError("Duplicate metadata key")
        seen.add(key)
        typ = r.unpack("I")
        keep = not key.startswith("tokenizer.")
        value = r.value(typ, keep)
        if keep and typ != 9:
            metadata[key], metadata_types[key] = value, typ
    tensors = {}
    for _ in range(nt):
        name = r.string(limit=255)
        nd = r.unpack("I")
        if name in tensors or not 1 <= nd <= 4:
            raise RouterError("Duplicate tensor or unsupported dimensions")
        dims = [r.unpack("Q") for _ in range(nd)]
        if any(d == 0 or d > 2**32 for d in dims):
            raise RouterError("Invalid tensor dimensions")
        tensors[name] = {"dimensions": dims, "type": r.unpack("I"), "offset": r.unpack("Q")}
    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 8 <= alignment <= 4096 or alignment % 8:
        raise RouterError("Unsupported GGUF alignment")
    header_end = fp.tell()
    data_offset = (header_end + alignment - 1) // alignment * alignment
    if data_offset > r.size:
        raise RouterError("Missing GGUF tensor data")
    for tensor in tensors.values():
        if tensor["offset"] % alignment or data_offset + tensor["offset"] >= r.size:
            raise RouterError("Invalid tensor data offset")
        byte_width = {0: 4, 1: 2, 30: 2}.get(tensor["type"])
        if byte_width and data_offset + tensor["offset"] + math.prod(tensor["dimensions"]) * byte_width > r.size:
            raise RouterError("Truncated tensor data")
    fp.seek(0)
    digest = hashlib.sha256()
    remaining = header_end
    while remaining:
        block = fp.read(min(1024 * 1024, remaining))
        if not block:
            raise RouterError("Header changed during read")
        digest.update(block)
        remaining -= len(block)
    return {"path": path_str, "size_bytes": r.size, "header_sha256": digest.hexdigest(),
            "metadata": metadata, "metadata_types": metadata_types, "tensors": tensors,
            "data_offset": data_offset}


def read_gguf_header(path):
    """Read bounded metadata/descriptors, never model tensor bytes.

    header_sha256 covers only the header; it is NOT a full checkpoint hash.
    Little-endian GGUF v2/v3 only. Paths must identify each shard explicitly.
    """
    path = Path(path).resolve(strict=True)
    with path.open("rb") as fp:
        return _read_gguf_header_stream(fp, str(path))


def inspect_base(paths, layer=0):
    """Validate a Qwen4-family MoE router from its actual source descriptors."""
    if type(layer) is not int or not 0 <= layer <= 1024:
        raise RouterError("layer must be an integer from 0 through 1024")
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = list(paths)
    if not 1 <= len(paths) <= 64:
        raise RouterError("Supply one through 64 explicit GGUF shard paths")
    headers = [read_gguf_header(path) for path in paths]
    if len({h["path"] for h in headers}) != len(headers):
        raise RouterError("Duplicate shard path")
    split_keys = ("split.no", "split.count", "split.tensors.count")
    split = any(any(k in h["metadata"] for k in split_keys) for h in headers)
    if split:
        shard_ids = []
        for h in headers:
            md = h["metadata"]
            index, count = md.get("split.no"), md.get("split.count")
            if type(index) is not int or type(count) is not int or count != len(headers):
                raise RouterError("Supply every shard exactly once")
            shard_ids.append(index)
        if sorted(shard_ids) != list(range(len(headers))):
            raise RouterError("Supply every shard exactly once")
        headers.sort(key=lambda h: h["metadata"]["split.no"])
        totals = [h["metadata"].get("split.tensors.count") for h in headers]
        tensor_count = sum(len(h["tensors"]) for h in headers)
        if any("split.tensors.count" in h["metadata"] for h in headers) and any(
                type(t) is not int or t != tensor_count for t in totals):
            raise RouterError("Shard tensor totals do not match the supplied files")
    elif len(headers) != 1:
        raise RouterError("Multiple base files require explicit split metadata")
    primary = headers[0]["metadata"]
    arch = primary.get("general.architecture")
    if not isinstance(arch, str) or not re.fullmatch(r"qwen4[a-z0-9]*", arch):
        raise RouterError("Only Qwen4-family source checkpoints are admitted")
    name = f"blk.{layer}.ffn_gate_inp.weight"
    fields = [arch + suffix for suffix in (".embedding_length", ".expert_count", ".expert_used_count")]
    known_tensors = {}
    for h in headers:
        md = h["metadata"]
        if md.get("general.architecture", arch) != arch or md.get("general.type", "model") != "model":
            raise RouterError("Architecture mismatch or adapter supplied as base")
        if any(k in md and md[k] != primary.get(k) for k in fields):
            raise RouterError("Shard embedding/expert metadata does not match split zero")
        if known_tensors.keys() & h["tensors"].keys():
            raise RouterError("Tensor names must be unique across all shards")
        known_tensors.update(h["tensors"])
    if name not in known_tensors:
        raise RouterError("Requested router tensor must occur in exactly one shard")
    dims = known_tensors[name]["dimensions"]
    emb, experts, used = (primary.get(k) for k in fields)
    if type(emb) is not int or type(experts) is not int or type(used) is not int:
        raise RouterError("Embedding/expert metadata required; dimensions are never guessed")
    if dims != [emb, experts] or not 1 <= emb <= 65536 or not 2 <= experts <= 8192 or not 1 <= used <= experts:
        raise RouterError("Router dimensions or expert metadata are incompatible")
    return {"architecture": arch, "tensor": name, "dimensions": dims,
            "expert_used_count": used, "sources": [
                {k: h[k] for k in ("path", "size_bytes", "header_sha256")} for h in headers],
            "identity_scope": "header_and_file_size_only_not_full_checkpoint_hash",
            "runtime_compatibility": "unvalidated"}


def _s(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf(arch, tensor, a, b):
    metadata = [("general.type", 8, "adapter"), ("general.architecture", 8, arch),
                ("adapter.type", 8, "lora"), ("adapter.lora.alpha", 6, 1.0),
                ("general.alignment", 4, 32)]
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, len(metadata)))
    for key, typ, value in metadata:
        header += _s(key) + struct.pack("<I", typ)
        header += _s(value) if typ == 8 else struct.pack("<" + _SCALARS[typ], value)
    data_a = struct.pack("<" + "f" * len(a), *a)
    data_b = struct.pack("<" + "f" * len(b), *b)
    b_offset = (len(data_a) + 31) // 32 * 32
    for suffix, shape, offset in ((".lora_a", (len(a), 1), 0), (".lora_b", (1, len(b)), b_offset)):
        header += _s(tensor + suffix) + struct.pack("<IQQIQ", 2, *shape, 0, offset)
    header += b"\x00" * ((-len(header)) % 32)
    return bytes(header) + data_a + b"\x00" * (b_offset - len(data_a)) + data_b


def _unit(values, length, label):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise RouterError(f"{label} must have {length} elements")
    if any(type(v) not in (float, int) or abs(v) > 1e20 or not math.isfinite(v) for v in values):
        raise RouterError(f"{label} must contain finite bounded numbers")
    norm = math.sqrt(sum(float(v) ** 2 for v in values))
    if norm < 1e-20:
        raise RouterError(f"{label} must have a nonzero norm")
    return [float(v) / norm for v in values]


def stage_router_candidate(base_paths, output_dir, *, layer=0, seed=0, step_norm=0.01,
                           feature_vector=None, expert_direction=None, feedback_receipt_ids=()):
    """Write rank-one F32 A/B factors with bounded absolute Frobenius norm.

    Directions may come from a checked optimization loop; absent directions are
    seeded exploratory proposals, never represented as trained improvements.
    feedback_receipt_ids are provenance labels, not proof of verification.
    alpha=rank=1; the recorded bound applies only at runtime |scale| <= 1.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise RouterError("seed must be a nonnegative signed-64-bit integer")
    if type(step_norm) not in (float, int) or not 0 < step_norm <= MAX_STEP_NORM or not math.isfinite(step_norm):
        raise RouterError(f"step_norm must lie in (0, {MAX_STEP_NORM}]")
    if not isinstance(feedback_receipt_ids, (list, tuple)) or len(feedback_receipt_ids) > 1000 or any(
        not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", x) for x in feedback_receipt_ids
    ):
        raise RouterError("Invalid feedback receipt identifiers")
    base = inspect_base(base_paths, layer)
    emb, experts = base["dimensions"]
    rng = random.Random(seed)
    a = _unit(feature_vector if feature_vector is not None else [rng.uniform(-1, 1) for _ in range(emb)], emb, "feature_vector")
    b = _unit(expert_direction if expert_direction is not None else [rng.uniform(-1, 1) for _ in range(experts)], experts, "expert_direction")
    # Include float32 roundoff in the actual encoded norm rather than trusting inputs.
    a = list(struct.unpack("<" + "f" * emb, struct.pack("<" + "f" * emb, *a)))
    b = [v * step_norm for v in b]
    b = list(struct.unpack("<" + "f" * experts, struct.pack("<" + "f" * experts, *b)))
    encoded_norm = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    if encoded_norm > step_norm:
        shrink = step_norm / encoded_norm * (1 - 2**-22)
        b = list(struct.unpack("<" + "f" * experts, struct.pack("<" + "f" * experts, *(v*shrink for v in b))))
        encoded_norm = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    if not 0 < encoded_norm <= step_norm:
        raise RouterError("Requested perturbation underflows or exceeds bound after float32 conversion")
    content = _gguf(base["architecture"], base["tensor"], a, b)
    digest = hashlib.sha256(content).hexdigest()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / ("candidate-" + digest[:16] + "-" + uuid.uuid4().hex[:8])
    directory.mkdir()
    manifest = {"schema_version": 1, "tool_version": VERSION, "candidate_id": directory.name,
                "status": "candidate_only", "runtime_compatibility": "unvalidated",
                "base": base, "adapter": "router.gguf", "adapter_sha256": digest,
                "rank": 1, "alpha": 1.0, "layer": layer, "seed": seed,
                "provenance": "external_directions" if feature_vector is not None or expert_direction is not None else "seeded_exploration",
                "feedback_receipt_ids": list(feedback_receipt_ids), "feedback_verification": "not_asserted_by_generator",
                "requested_step_norm": step_norm, "encoded_delta_frobenius_norm": encoded_norm,
                "runtime_scale_bounds": [-1.0, 1.0], "expert_count_changed": False,
                "required_before_activation": ["exact_checkpoint_identity", "loader_tensor_confirmation",
                    "gpu_off_on_off", "frozen_quality_and_cost_comparison", "previous_good_rollback"],
                "manifest_path": str(directory / "manifest.json"), "adapter_path": str(directory / "router.gguf")}
    # Exclusive writes; existing candidates/checkpoints are never replaced.
    with (directory / "router.gguf").open("xb") as fp:
        fp.write(content)
    with (directory / "manifest.json").open("x", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, allow_nan=False)
        fp.write("\n")
    return manifest


def validate_candidate(manifest_path, *, scale=1.0, state_dir=None):
    """Verify local candidate integrity/bounds; this does not approve activation.

    Paths embedded inside the manifest are never followed. The adapter must be
    the sibling router.gguf. This verifies its hash, names, shapes, types and the
    norm of the encoded tensor bytes, rather than trusting recorded diagnostics.
    """
    if type(scale) not in (int, float) or not -1 <= scale <= 1 or not math.isfinite(scale):
        raise RouterError("Native adapter scale must be finite and within [-1, 1]")
    path = Path(manifest_path).resolve(strict=True)
    if path.stat().st_size > 1024 * 1024:
        raise RouterError("Oversized candidate manifest")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        base = manifest["base"]
        name = base["tensor"]
        dims = base["dimensions"]
        if (manifest["schema_version"] != 1 or manifest["status"] != "candidate_only" or
                not isinstance(manifest.get("candidate_id"), str) or not re.fullmatch(r"candidate-[a-f0-9]{16}-[a-f0-9]{8}", manifest["candidate_id"]) or
                not isinstance(base["architecture"], str) or not re.fullmatch(r"qwen4[a-z0-9]*", base["architecture"]) or
                not isinstance(name, str) or not re.fullmatch(r"blk\.[0-9]+\.ffn_gate_inp\.weight", name) or
                not isinstance(dims, list) or len(dims) != 2 or any(type(d) is not int for d in dims) or
                not 1 <= dims[0] <= 65536 or not 2 <= dims[1] <= 8192):
            raise RouterError("Unsupported candidate manifest")
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise RouterError("Malformed candidate manifest") from exc
    adapter = path.parent / "router.gguf"
    try:
        if adapter.is_symlink() or not adapter.is_file() or adapter.stat().st_size > 1024 * 1024:
            raise RouterError("Adapter must be a bounded local regular file")
        raw = adapter.read_bytes()
    except OSError as exc:
        raise RouterError("Adapter file unreadable") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest.get("adapter_sha256"):
        raise RouterError("Candidate adapter hash mismatch")
    # Parse header directly from the already-hashed bytes (eliminates TOCTOU file-swap window!)
    import io  # noqa: PLC0415
    header = _read_gguf_header_stream(io.BytesIO(raw), str(adapter))
    md = header["metadata"]
    if (md.get("general.type") != "adapter" or md.get("adapter.type") != "lora" or
            md.get("general.architecture") != base["architecture"] or
            md.get("adapter.lora.alpha") != 1.0 or header["metadata_types"].get("adapter.lora.alpha") != 6):
        raise RouterError("Candidate metadata mismatch")
    if set(header["tensors"]) != {name + ".lora_a", name + ".lora_b"}:
        raise RouterError("Candidate must contain exactly the router A/B pair")
    values = []
    for suffix, shape in ((".lora_a", [dims[0], 1]), (".lora_b", [1, dims[1]])):
        tensor = header["tensors"][name + suffix]
        if tensor["dimensions"] != shape or tensor["type"] != 0:
            raise RouterError("Candidate factor shape/type mismatch")
        array = struct.unpack_from("<" + "f" * math.prod(shape), raw, header["data_offset"] + tensor["offset"])
        if any(not math.isfinite(v) for v in array):
            raise RouterError("Candidate factors must be finite")
        values.append(array)
    norm = math.sqrt(sum(v*v for v in values[0]) * sum(v*v for v in values[1]))
    requested = manifest.get("requested_step_norm")
    if (type(requested) not in (float, int) or not 0 < requested <= MAX_STEP_NORM or
            not 0 < norm <= requested):
        raise RouterError("Encoded candidate exceeds norm bound")
    if state_dir is not None:
        # The strongest event this module has: a candidate that passed
        # every integrity/bound check. Activation stays a separate,
        # externally approved step - the audit records validation only.
        from .audit import append_audit
        append_audit(state_dir, "router_candidate_validated",
                      {"candidate_id": manifest["candidate_id"],
                       "layer": manifest.get("layer"),
                       "activation_approved": False})
    return {"candidate_id": manifest["candidate_id"], "adapter_sha256": digest,
            "integrity_verified": True, "encoded_delta_frobenius_norm": norm,
            "effective_delta_frobenius_norm": abs(scale) * norm, "scale": scale,
            "activation_approved": False, "runtime_compatibility": "unvalidated"}


def analyze_routing_probe(off_before, on, off_after, expected_experts, *, tolerance=1e-6,
                          total_experts=None):
    """Compare externally collected probe runs without treating routing as quality.

    Each run is {token_ids:[...], experts:[[id,...],...], weights:[[float,...],...]}.
    Weights are optional and correspond to expert IDs; reordered pairs compare by ID.
    Inputs must already use fresh identical sequences. This does not attest CUDA use.
    Passing requires a measured routing effect AND restoration. Membership change
    is reported separately from mixture-only change and expert-order changes.
    """
    if type(expected_experts) is not int or not 1 <= expected_experts <= 8192:
        raise RouterError("Invalid expected expert count")
    if type(tolerance) not in (int, float) or not 0 <= tolerance <= 0.01 or not math.isfinite(tolerance):
        raise RouterError("Invalid comparison tolerance")
    if total_experts is not None and (type(total_experts) is not int or not expected_experts <= total_experts <= 8192):
        raise RouterError("Invalid total expert count")
    parsed = []
    for run in (off_before, on, off_after):
        if not isinstance(run, dict):
            raise RouterError("Probe run must be an object")
        tokens, routes = run.get("token_ids"), run.get("experts")
        weights = run.get("weights")
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 8192 or
                len(tokens) * expected_experts > 1_000_000 or
                any(type(t) is not int or not 0 <= t < 2**31 for t in tokens)):
            raise RouterError("Invalid probe token IDs")
        if not isinstance(routes, list) or len(routes) != len(tokens):
            raise RouterError("Probe route/token count mismatch")
        for row in routes:
            if (not isinstance(row, list) or len(row) != expected_experts or
                    any(type(i) is not int or not 0 <= i < (total_experts or 2**31) for i in row) or
                    len(set(row)) != len(row)):
                raise RouterError("Probe changed expert count or contains duplicate/invalid IDs")
        maps = None
        if weights is not None:
            if not isinstance(weights, list) or len(weights) != len(tokens):
                raise RouterError("Probe mixture/token count mismatch")
            maps = []
            for ids, row in zip(routes, weights):
                if (not isinstance(row, list) or len(row) != len(ids) or
                        any(type(w) not in (int, float) or not 0 <= w <= 1e30 or not math.isfinite(w) for w in row)):
                    raise RouterError("Invalid probe mixture weights")
                maps.append(dict(zip(ids, row)))
        parsed.append((tokens, [set(row) for row in routes], maps))
    first, active, final = parsed
    if first[0] != active[0] or first[0] != final[0]:
        raise RouterError("Probe token IDs differ between runs")
    changed = sum(a != b for a, b in zip(first[1], active[1]))
    restored = all(a == b for a, b in zip(first[1], final[1]))
    mixtures_available = all(run[2] is not None for run in parsed)
    if any(run[2] is not None for run in parsed) and not mixtures_available:
        raise RouterError("Mixture weights must be supplied for all three runs or none")
    def difference(a, b):
        return max((abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()), default=0)
    mixture_changed = sum(difference(a, b) > tolerance for a, b in zip(first[2], active[2])) if mixtures_available else None
    mixture_restored = all(difference(a, b) <= tolerance for a, b in zip(first[2], final[2])) if mixtures_available else None
    restored_all = restored and mixture_restored is not False
    effect = changed > 0 or bool(mixture_changed)
    return {"tokens": len(first[0]), "expert_count": expected_experts,
            "total_experts": total_experts, "expert_count_preserved": True,
            "membership_changed_tokens": changed, "membership_restored": restored,
            "mixture_changed_tokens": mixture_changed, "mixture_restored": mixture_restored,
            "mixture_evidence_available": mixtures_available,
            "restoration_passed": restored_all,
            "probe_passed": effect and restored_all,
            "attachment_test_passed": effect and restored_all,
            "expert_selection_test_passed": changed > 0 and restored_all,
            "routing_effect_observed": effect,
            "quality_improvement": "not_measured", "gpu_execution": "not_attested"}
