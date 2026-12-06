"""Read-only inventory of everything a HELIX state directory has learned.

ledger(state_dir) walks the documented learned-artifact layout and returns one
compact, deterministic record per artifact: whether it exists, its path
relative to the state directory, its modification time, a small JSON-safe
summary, and the gate that admits changes to it.

This module is deliberately standalone (standard library only) and read-only:

* it never writes, locks, repairs, migrates, or creates a directory;
* it never raises for missing, corrupt, oversized, or hostile files - those
  entries are reported as absent or unreadable instead;
* a present status only proves that a bounded read parsed structurally. It is
  an inventory entry, not a verification proof and not a capability claim:
  none of these artifacts changes native model weights.

The artifact list and its order are fixed (see ARTIFACT_NAMES); summaries are
capped at a handful of keys and bounded strings so the result stays cheap to
serialise for an API or UI.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import stat as _statlib
from pathlib import Path

VERSION = 1
"""Schema version of the ledger result."""

MAX_BYTES = 2_000_000
"""Never read more than this many bytes from one artifact file."""

MAX_SCANNED_FILES = 10_000
"""Bound directory scans so a hostile tree cannot stall the ledger."""

MAX_REPORT_FILES = 64
"""Bound recursive adapter-report scans."""

MAX_POLICIES = 8
"""Bound geometry residue namespaces reported in one summary."""

MAX_CONTEXTS = 64
MAX_RECORDS = 64
MAX_TEXT = 160
MAX_COUNT = 2 ** 53

_GEOMETRY_PATTERN = "*/residue-policy.json"
_EPISODE_PRIORS_PATHS = ("combo-organism/episode-priors.json",
                         "omni-organism/episode-priors.json")
_RECEIPT_PATHS = ("receipts", "learner/receipts")
_COMBO_LAYERS = ("study", "episode", "gene", "chain")
_GRADE_WEIGHTS = ("verified", "cost", "latency")


class _Unreadable(Exception):
    """Internal signal: one artifact exists but cannot be read safely."""

    def __init__(self, reason, *, path=None, updated_at=None, **detail):
        super().__init__(reason)
        self.reason = reason
        self.path = path
        self.updated_at = updated_at
        self.detail = detail


# ---- bounded, JSON-safe value helpers -------------------------------------

def _clip(value, limit=MAX_TEXT):
    if not isinstance(value, str):
        return None
    text = value.replace("\x00", " ").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _number(value):
    """A JSON-safe int/float, or None. Rejects bool, NaN, infinity, giants."""
    if type(value) is int:
        return value if -MAX_COUNT <= value <= MAX_COUNT else None
    if type(value) is float:
        return value if math.isfinite(value) else None
    return None


def _count(value):
    number = _number(value)
    if type(number) is not int or number < 0:
        return None
    return number


def _safe_scalar(value):
    if value is None or type(value) is bool:
        return value
    number = _number(value)
    if number is not None:
        return number
    if isinstance(value, str):
        return _clip(value, 120)
    return None


def _detail_summary(reason, detail):
    summary = {"error": reason}
    for key, value in itertools.islice(detail.items(), 5):
        if isinstance(key, str):
            summary[_clip(key, 40)] = _safe_scalar(value)
    return summary


# ---- filesystem helpers (read-only) ---------------------------------------

def _mtime(st):
    try:
        return round(float(st.st_mtime), 6)
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _stat_file(path):
    try:
        st = path.stat()
    except (OSError, ValueError):
        return None
    try:
        if not _statlib.S_ISREG(st.st_mode):
            return None
    except (AttributeError, TypeError):
        return None
    return st


def _is_dir(path):
    try:
        return path.is_dir()
    except (OSError, ValueError):
        return False


def _rel(base, path):
    try:
        rel = path.relative_to(base)
    except (OSError, ValueError):
        rel = path
    text = rel.as_posix()
    return "." if text == "." else text


def _read_bounded(path, st, rel):
    try:
        size = int(st.st_size)
    except (AttributeError, TypeError, ValueError):
        size = 0
    if size > MAX_BYTES:
        raise _Unreadable("oversized", path=rel, updated_at=_mtime(st),
                          bytes=size)
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise _Unreadable("io_error", path=rel, updated_at=_mtime(st),
                          error=type(exc).__name__)
    if len(raw) > MAX_BYTES:
        raise _Unreadable("oversized", path=rel, updated_at=_mtime(st),
                          bytes=len(raw))
    return raw


def _json_payload(path, rel):
    st = _stat_file(path)
    if st is None:
        raise _Unreadable("missing", path=rel)
    raw = _read_bounded(path, st, rel)
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise _Unreadable("invalid_json", path=rel, updated_at=_mtime(st),
                          bytes=len(raw))
    return payload, st


def _jsonl_payload(path, rel):
    st = _stat_file(path)
    if st is None:
        raise _Unreadable("missing", path=rel)
    raw = _read_bounded(path, st, rel)
    entries = []
    invalid = 0
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
        except (ValueError, RecursionError):
            invalid += 1
            continue
        if isinstance(item, dict):
            entries.append(item)
        else:
            invalid += 1
    return entries, invalid, st


def _list_files(directory, suffix=None, cap=MAX_SCANNED_FILES):
    files = []
    complete = True
    try:
        with os.scandir(directory) as listing:
            for item in listing:
                try:
                    if item.is_symlink() or not item.is_file():
                        continue
                except OSError:
                    continue
                if suffix is not None and not item.name.endswith(suffix):
                    continue
                files.append(Path(item.path))
                if len(files) >= cap:
                    complete = False
                    break
    except (OSError, ValueError):
        return [], False
    files.sort(key=lambda item: item.name)
    return files, complete


def _glob_files(root, pattern, cap=MAX_POLICIES):
    try:
        matches = sorted(root.glob(pattern), key=lambda item: item.as_posix())
    except (OSError, ValueError):
        return []
    found = []
    for match in matches:
        try:
            if match.is_symlink() or not match.is_file():
                continue
        except OSError:
            continue
        found.append(match)
        if len(found) >= cap:
            break
    return found


def _collect_named(root, filename, cap=MAX_REPORT_FILES):
    found = []
    try:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            for name in sorted(filenames):
                if name != filename:
                    continue
                path = Path(dirpath) / name
                try:
                    if path.is_symlink():
                        continue
                except OSError:
                    continue
                found.append(path)
                if len(found) >= cap:
                    return found
    except (OSError, ValueError):
        return found
    return found


def _receipts_state(base):
    for rel in _RECEIPT_PATHS:
        directory = base / rel
        if _is_dir(directory):
            files, complete = _list_files(directory, suffix=".json")
            return rel, files, complete
    return None, [], True


# ---- entry construction ----------------------------------------------------

def _entry(spec, status, path="", updated_at=None, summary=None):
    return {"name": spec["name"], "status": status, "path": path,
            "updated_at": updated_at, "summary": summary or {},
            "kind": spec["kind"], "mutable": spec["mutable"],
            "gate": spec["gate"]}


def _absent(spec, rel):
    return _entry(spec, "absent", path=rel)


def _guard(base, spec, builder):
    try:
        return builder(base, spec)
    except _Unreadable as exc:
        return _entry(spec, "unreadable", path=exc.path or "",
                      updated_at=exc.updated_at,
                      summary=_detail_summary(exc.reason, exc.detail))
    except Exception as exc:  # noqa: BLE001 - the ledger must never raise
        return _entry(spec, "unreadable",
                      summary={"error": type(exc).__name__})


# ---- individual artifact builders -----------------------------------------

def _strategy(base, spec):
    rel = "learner/strategy-state.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not (isinstance(payload, dict)
            and payload.get("schema_version") == 1
            and type(payload.get("revision")) is int
            and isinstance(payload.get("contexts"), dict)):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    contexts = payload["contexts"]
    weights = 0
    for records in itertools.islice(contexts.values(), MAX_CONTEXTS):
        if not isinstance(records, dict):
            continue
        for record in itertools.islice(records.values(), MAX_RECORDS):
            if isinstance(record, dict) and _number(record.get("weight")) is not None:
                weights += 1
    versions, versions_complete = _list_files(
        base / "learner" / "strategy-versions", suffix=".json")
    _receipts_rel, receipt_files, _receipts_complete = _receipts_state(base)
    summary = {"revision": _count(payload.get("revision")),
               "previous_good": _number(payload.get("previous_good")),
               "contexts": len(contexts),
               "weights": weights,
               "versions": len(versions),
               "receipts": len(receipt_files)}
    if not versions_complete:
        summary["versions_capped"] = True
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _memory(base, spec):
    rel = "memory-policy.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary={"overlap": _number(payload.get("overlap")),
                           "recency": _number(payload.get("recency"))})


def _geometry(base, spec):
    root = base / "geometry"
    if not _is_dir(root):
        return _absent(spec, "geometry")
    policy_files = _glob_files(root, _GEOMETRY_PATTERN)
    if not policy_files:
        return _absent(spec, "geometry")
    policies = []
    latest = None
    total_versions = 0
    for policy_file in policy_files:
        rel = _rel(base, policy_file)
        payload, st = _json_payload(policy_file, rel)
        if not (isinstance(payload, dict)
                and type(payload.get("revision")) is int
                and isinstance(payload.get("views"), dict)):
            raise _Unreadable("invalid_shape", path=rel,
                              updated_at=_mtime(st))
        versions, _complete = _list_files(
            policy_file.parent / "residue-policy-versions", suffix=".json")
        total_versions += len(versions)
        policies.append({"namespace": _clip(policy_file.parent.name, 64),
                         "revision": _count(payload.get("revision")),
                         "versions": len(versions),
                         "views": len(payload["views"])})
        mtime = _mtime(st)
        if mtime is not None and (latest is None or mtime > latest):
            latest = mtime
    rel = (_rel(base, policy_files[0]) if len(policy_files) == 1
           else "geometry")
    summary = {"namespaces": len(policy_files),
               "versions": total_versions,
               "policies": policies[:MAX_POLICIES]}
    if len(policies) == 1:
        # The common single-contract layout exposes the primary fields flat so
        # an operator/API consumer does not need to index the list.
        summary.update({"namespace": policies[0]["namespace"],
                        "revision": policies[0]["revision"],
                        "views": policies[0]["views"]})
    return _entry(spec, "present", path=rel, updated_at=latest,
                  summary=summary)


def _episode_priors(base, spec):
    rel = _EPISODE_PRIORS_PATHS[0]
    path = None
    st = None
    for candidate in _EPISODE_PRIORS_PATHS:
        candidate_path = base / candidate
        candidate_stat = _stat_file(candidate_path)
        if candidate_stat is not None:
            rel, path, st = candidate, candidate_path, candidate_stat
            break
    if path is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not (isinstance(payload, dict)
            and payload.get("version") == "episode-priors-v1"
            and isinstance(payload.get("buckets"), dict)):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    buckets = payload["buckets"]
    entries = 0
    for counts in itertools.islice(buckets.values(), 4096):
        if isinstance(counts, dict):
            entries += len(counts)
    summary = {"version": _clip(payload.get("version"), 40),
               "buckets": len(buckets),
               "entries": min(entries, 4096)}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _chains(base, spec):
    rel = "chains.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not (isinstance(payload, dict)
            and payload.get("version") == "chains-v1"
            and isinstance(payload.get("buckets"), dict)):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    buckets = payload["buckets"]
    chains = 0
    for entry in itertools.islice(buckets.values(), 1024):
        if (isinstance(entry, dict) and isinstance(entry.get("chain"), list)
                and entry["chain"]):
            chains += 1
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary={"version": _clip(payload.get("version"), 40),
                           "buckets": len(buckets),
                           "chains": chains})


def _combo(base, spec):
    rel = "combo-policy.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not (isinstance(payload, dict)
            and payload.get("version") in ("combo-v1", "combo-v2")
            and isinstance(payload.get("weights"), dict)
            and isinstance(payload.get("hits"), dict)
            and isinstance(payload.get("layers"), dict)):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    weights = payload["weights"]
    hits = payload["hits"]
    layers = payload["layers"]
    history = payload.get("weight_history")
    summary = {
        "version": _clip(payload.get("version"), 40),
        "weights": {name: _number(weights.get(name)) for name in _COMBO_LAYERS},
        "hits": {name: _count(hits.get(name)) for name in _COMBO_LAYERS},
        "layer_buckets": {
            name: (len(layers[name]) if isinstance(layers.get(name), dict) else 0)
            for name in _COMBO_LAYERS},
        "weight_history": (min(len(history), 100_000)
                           if isinstance(history, list) else None),
    }
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _combo_int8(base, spec):
    rel = "combo-policy.json.int8.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    artifact = payload.get("artifact") if isinstance(payload, dict) else None
    quantized = (artifact.get("weights_int8")
                 if isinstance(artifact, dict) else None)
    if not (isinstance(payload, dict)
            and payload.get("kind") == "combo-policy"
            and isinstance(quantized, dict)):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    values = quantized.get("values")
    weight_count = len(values) if isinstance(values, (dict, list)) else None
    summary = {"version": _clip(payload.get("version"), 40),
               "kind": _clip(payload.get("kind"), 40),
               "weights": weight_count,
               "scale": _number(quantized.get("scale")),
               "zero": _number(quantized.get("zero")),
               "max_error": _number(quantized.get("max_error"))}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _adaptive(base, spec):
    rel = "adaptive-params.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    bands = {}
    tries = 0
    names = sorted(name for name in payload if isinstance(name, str))[:16]
    for name in names:
        cell = payload[name]
        if not isinstance(cell, dict):
            continue
        bands[_clip(name, 40)] = _count(cell.get("max_a"))
        tries += _count(cell.get("tries")) or 0
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary={"bands": len(payload),
                           "max_a": bands,
                           "tries": min(tries, MAX_COUNT)})


def _self_tune(base, spec):
    rel = "self-tune.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    buckets = payload.get("buckets")
    feedback = payload.get("feedback")
    learned = 0
    records = 0
    if isinstance(buckets, dict):
        for bucket in itertools.islice(buckets.values(), 256):
            if not isinstance(bucket, dict):
                continue
            for key, value in itertools.islice(bucket.items(), 64):
                if key == "records":
                    if isinstance(value, list):
                        records += len(value)
                elif _number(value) is not None:
                    learned += 1
    grade_weights = payload.get("grade_weights")
    summary = {"version": _clip(payload.get("version"), 40),
               "buckets": len(buckets) if isinstance(buckets, dict) else 0,
               "learned_values": learned,
               "records": records,
               "feedback": len(feedback) if isinstance(feedback, list) else 0,
               "grade_weights": ({
                   name: _number(grade_weights.get(name))
                   for name in _GRADE_WEIGHTS}
                   if isinstance(grade_weights, dict) else None)}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _tool_policy(base, spec):
    rel = "tool-policy.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    buckets = payload.get("buckets")
    observations = 0.0
    top = []
    if isinstance(buckets, dict):
        for bucket, tools in itertools.islice(buckets.items(), 32):
            if not isinstance(tools, dict):
                continue
            best = None
            for tool, cell in itertools.islice(tools.items(), 64):
                if not isinstance(cell, dict):
                    continue
                # Live evidence stores decayed float observation counts; tolerate
                # both integers and floats instead of failing the whole ledger.
                count = _number(cell.get("observations"))
                if count is not None and count > 0:
                    observations += count
                score = _number(cell.get("score"))
                if score is None:
                    continue
                if best is None or score > best[1]:
                    best = (str(tool)[:64], score, count)
            if best is not None:
                top.append({"bucket": str(bucket)[:48], "tool": best[0],
                            "score": best[1], "observations": best[2]})
    top.sort(key=lambda item: (-item["score"], item["tool"]))
    summary = {"version": _clip(payload.get("version"), 40),
               "buckets": len(buckets) if isinstance(buckets, dict) else 0,
               "observations": int(min(round(observations), MAX_COUNT)),
               "top": top[:8]}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _prompt_gate(base, spec):
    rel = "prompt-gate.jsonl"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    entries, invalid, st = _jsonl_payload(path, rel)
    if not entries and invalid:
        raise _Unreadable("invalid_json", path=rel, updated_at=_mtime(st))
    statuses = {}
    for entry in entries:
        status = entry.get("status")
        if isinstance(status, str) and len(statuses) < 16:
            statuses[status] = statuses.get(status, 0) + 1
    last = entries[-1] if entries else None
    summary = {"entries": len(entries),
               "candidates": statuses.get("proposed", 0),
               "promoted": statuses.get("promoted", 0),
               "baselines": statuses.get("baseline", 0),
               "invalid_lines": invalid,
               "last_status": (_clip(last.get("status"), 32)
                               if isinstance(last, dict) else None)}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _dataset(base, spec):
    rel = "dataset.jsonl"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    raw = _read_bounded(path, st, rel)
    records = 0
    invalid = 0
    lines = 0
    tasks = {}
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        lines += 1
        try:
            item = json.loads(text)
        except (ValueError, RecursionError):
            invalid += 1
            continue
        if not isinstance(item, dict):
            invalid += 1
            continue
        records += 1
        task = item.get("task")
        if isinstance(task, str) and len(tasks) < 8:
            key = _clip(task, 60)
            tasks[key] = tasks.get(key, 0) + 1
    if lines and not records:
        raise _Unreadable("invalid_json", path=rel, updated_at=_mtime(st),
                          bytes=len(raw))
    summary = {"records": records,
               "tasks": tasks,
               "invalid_lines": invalid,
               "sha256": hashlib.sha256(raw).hexdigest(),
               "bytes": len(raw)}
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


def _receipts(base, spec):
    rel, files, complete = _receipts_state(base)
    if rel is None:
        return _absent(spec, _RECEIPT_PATHS[0])
    total_bytes = 0
    latest = None
    for receipt_file in files:
        st = _stat_file(receipt_file)
        if st is None:
            continue
        total_bytes += int(getattr(st, "st_size", 0) or 0)
        mtime = _mtime(st)
        if mtime is not None and (latest is None or mtime > latest):
            latest = mtime
    summary = {"files": len(files), "bytes": min(total_bytes, MAX_COUNT)}
    if not complete:
        summary["files_capped"] = True
    return _entry(spec, "present", path=rel, updated_at=latest,
                  summary=summary)


def _finetune_candidates(root):
    """finetune-out plus finetune-<variant> summaries under one root."""
    found = []
    primary = root / "finetune-out" / "summary.json"
    primary_st = _stat_file(primary)
    if primary_st is not None:
        found.append((_mtime(primary_st) or 0.0, primary, primary_st))
    try:
        for directory in root.glob("finetune-*"):
            try:
                if directory.is_symlink() or not directory.is_dir():
                    continue
            except OSError:
                continue
            candidate = directory / "summary.json"
            candidate_st = _stat_file(candidate)
            if candidate_st is not None:
                found.append((_mtime(candidate_st) or 0.0, candidate, candidate_st))
    except (OSError, ValueError):
        pass
    return found


def _finetune(base, spec):
    # The guarded runner writes ./finetune-out (or FINETUNE_OUT_DIR) in the
    # repo checkout, while a copied summary may live under the state dir. Look
    # in the state dir first, then the checkout this module ships in, and report
    # the newest summary found (the path says which root it came from).
    repo = Path(__file__).resolve().parents[1]
    candidates = [item for item in _finetune_candidates(base)]
    if not candidates and repo != Path(base):
        candidates = [item for item in _finetune_candidates(repo)]
    if not candidates:
        return _absent(spec, "finetune-out/summary.json")
    _mtime_value, path, st = max(candidates, key=lambda item: item[0])
    rel = _rel(base, path)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary={"base_model": _clip(payload.get("base_model"), 120),
                           "train_records": _count(payload.get("train_records")),
                           "val_records": _count(payload.get("val_records")),
                           "eval_loss": _number(payload.get("eval_loss")),
                           "output_dir": _clip(payload.get("output_dir"), 120)})


def _adapter_report_files(root):
    """Legacy <artifact>/report.json plus the registry's reports/<id>/*.json."""
    reports = _collect_named(root, "report.json")
    reports_dir = root / "reports"
    if _is_dir(reports_dir) and len(reports) < MAX_REPORT_FILES:
        try:
            with os.scandir(reports_dir) as listing:
                for item in sorted(listing, key=lambda entry: entry.name):
                    if len(reports) >= MAX_REPORT_FILES:
                        break
                    try:
                        if item.is_symlink() or not item.is_dir():
                            continue
                    except OSError:
                        continue
                    files, _complete = _list_files(
                        Path(item.path), suffix=".json",
                        cap=max(1, MAX_REPORT_FILES - len(reports)))
                    reports.extend(files)
        except (OSError, ValueError):
            pass
    return reports


def _adapter_reports(base, spec):
    root = base / "adapters"
    if not _is_dir(root):
        return _absent(spec, "adapters")
    reports = _adapter_report_files(root)
    if not reports:
        return _absent(spec, "adapters")
    items = []
    invalid = 0
    latest = None
    for report_file in reports:
        rel = _rel(base, report_file)
        try:
            payload, st = _json_payload(report_file, rel)
        except _Unreadable:
            invalid += 1
            continue
        artifact_id = None
        if isinstance(payload, dict) and "report" in payload:
            # registry envelope: {"artifact_id", "report": {...}, "recorded_at"}.
            inner = payload.get("report")
            if not isinstance(inner, dict):
                invalid += 1
                continue
            artifact_id = _clip(payload.get("artifact_id"), 64)
            payload = inner
        if not isinstance(payload, dict):
            invalid += 1
            continue
        item = {"report": rel,
                "status": _clip(payload.get("status"), 40),
                "adapter_id": _count(payload.get("adapter_id")),
                "selected_scale": _number(payload.get("selected_scale"))}
        if artifact_id is not None:
            item["artifact_id"] = artifact_id
        items.append(item)
        mtime = _mtime(st)
        if mtime is not None and (latest is None or mtime > latest):
            latest = mtime
    if not items:
        raise _Unreadable("invalid_json", path="adapters",
                          updated_at=latest, reports=len(reports))
    summary = {"reports": len(items),
               "invalid": invalid,
               "items": items[:MAX_POLICIES]}
    return _entry(spec, "present", path="adapters", updated_at=latest,
                  summary=summary)


def _brain(base, spec):
    rel = "brain.json"
    path = base / rel
    st = _stat_file(path)
    if st is None:
        return _absent(spec, rel)
    payload, st = _json_payload(path, rel)
    if not isinstance(payload, dict):
        raise _Unreadable("invalid_shape", path=rel, updated_at=_mtime(st))
    combo = payload.get("combo")
    combo = combo if isinstance(combo, dict) else {}
    weights = combo.get("weights")
    weights = weights if isinstance(weights, dict) else {}
    cross = payload.get("cross_validation")
    cross = cross if isinstance(cross, dict) else {}
    hook = payload.get("model_hook")
    hook = hook if isinstance(hook, dict) else {}
    champions = payload.get("chain_champions")
    constants = payload.get("constants")
    summary = {
        "version": _clip(payload.get("version"), 40),
        "combo_weights": {name: _number(weights.get(name))
                          for name in _COMBO_LAYERS},
        "chain_champions": len(champions) if isinstance(champions, dict) else 0,
        "constants": len(constants) if isinstance(constants, dict) else 0,
        "cross_validation": {"adopted": bool(cross.get("adopted")),
                             "holdout_size": _count(cross.get("holdout_size"))},
        "model_hook": {"weight_writes": _clip(hook.get("weight_writes"), 32)},
    }
    return _entry(spec, "present", path=rel, updated_at=_mtime(st),
                  summary=summary)


# ---- fixed artifact registry ----------------------------------------------

_SPECS = (
    {"name": "strategy_dispatch_policy", "kind": "policy", "mutable": True,
     "gate": "verified receipts + rollback", "builder": _strategy},
    {"name": "memory_policy", "kind": "policy", "mutable": True,
     "gate": "confirmed picks, strict wins", "builder": _memory},
    {"name": "geometry_residue_policy", "kind": "policy", "mutable": True,
     "gate": "matched-baseline gain gate", "builder": _geometry},
    {"name": "episode_priors", "kind": "policy", "mutable": True,
     "gate": "verified episode wins", "builder": _episode_priors},
    {"name": "champion_chains", "kind": "policy", "mutable": True,
     "gate": "verified chain evaluations", "builder": _chains},
    {"name": "combo_policy", "kind": "policy", "mutable": True,
     "gate": "verified bucket winners", "builder": _combo},
    {"name": "combo_policy_int8", "kind": "policy", "mutable": False,
     "gate": "decision-invariance", "builder": _combo_int8},
    {"name": "adaptive_siqs_params", "kind": "policy", "mutable": True,
     "gate": "bounded attempt drift", "builder": _adaptive},
    {"name": "self_tune_store", "kind": "policy", "mutable": True,
     "gate": "strict graded improvement", "builder": _self_tune},
    {"name": "tool_selection_policy", "kind": "policy", "mutable": True,
     "gate": "measured outcomes (verified/useful), decayed evidence", "builder": _tool_policy},
    {"name": "prompt_gate_candidates", "kind": "evidence", "mutable": True,
     "gate": "measured wins; promotion inert", "builder": _prompt_gate},
    {"name": "verified_dataset", "kind": "dataset", "mutable": True,
     "gate": "verified records only", "builder": _dataset},
    {"name": "learner_receipts", "kind": "evidence", "mutable": False,
     "gate": "read-only evidence", "builder": _receipts},
    {"name": "finetune_output", "kind": "adapter", "mutable": False,
     "gate": "operator only", "builder": _finetune},
    {"name": "adapter_reports", "kind": "adapter", "mutable": False,
     "gate": "operator only", "builder": _adapter_reports},
    {"name": "brain_report", "kind": "report", "mutable": False,
     "gate": "read-only evidence", "builder": _brain},
)

ARTIFACT_NAMES = tuple(spec["name"] for spec in _SPECS)
"""Stable artifact order; the ledger always returns exactly these entries."""


def _coerce_state_dir(state_dir):
    try:
        return Path(state_dir)
    except (TypeError, ValueError):
        return Path(str(state_dir))


def ledger(state_dir):
    """Return a read-only, tolerant inventory of learned artifacts.

    The call never writes to state_dir and never raises: every artifact is
    reported independently, so a missing file is absent and a corrupt or
    oversized file is unreadable without affecting the others. Summaries are
    bounded, deterministic, and JSON-safe; a present status is an inventory
    fact, not a verification proof or a capability claim.
    """
    try:
        base = _coerce_state_dir(state_dir)
    except Exception:  # noqa: BLE001 - report an empty ledger instead of raising
        try:
            display = str(state_dir)
        except Exception:  # noqa: BLE001
            display = ""
        return {"version": VERSION, "state_dir": display,
                "artifacts": [], "present": 0, "absent": 0,
                "counts": {"present": 0, "absent": 0, "unreadable": 0,
                           "total": 0}}
    artifacts = [_guard(base, spec, spec["builder"]) for spec in _SPECS]
    present = sum(1 for artifact in artifacts if artifact["status"] == "present")
    absent = sum(1 for artifact in artifacts if artifact["status"] == "absent")
    unreadable = len(artifacts) - present - absent
    return {"version": VERSION, "state_dir": str(base),
            "artifacts": artifacts, "present": present, "absent": absent,
            "counts": {"present": present, "absent": absent,
                       "unreadable": unreadable, "total": len(artifacts)}}
