"""Persistent LoRA adapter registry, evaluation reports and activation records.

Code half of the R4-R6 adapter loop (docs/ADAPTERS.md): register a converted
llama.cpp LoRA GGUF under <state>/adapters, file adapter_trial evaluation
reports behind the measured PromotionGate, record operator-run activation and
rollback evidence.

Standard library only. It never talks to the model server, never changes global
adapter settings, never edits base weights and never restarts a process. Every
stored report carries deployed: false and global_adapter_settings_changed:
false; a passing gate only makes an artifact eligible for an operator-run
staged restart. Activation/rollback records are operator observations.

State layout (atomic writes, tolerant reads - corrupt data is reported, never
raised):

    <state>/adapters/registry.json                  bounded artifact registry
    <state>/adapters/reports/<artifact>/<id>.json   evaluation envelopes
    <state>/adapters/activation.json                active record + history
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
VERSION = 1
MAX_ARTIFACTS = 64
MAX_REPORTS = 16
MAX_HISTORY = 16
MAX_REPORT_BYTES = 2000000
MAX_REGISTRY_BYTES = 4000000
MAX_ACTIVATION_BYTES = 4000000
MAX_TRAINING_SUMMARY_BYTES = 16384
MAX_HISTORY_RECORD_BYTES = 262144
MAX_SCANNED_REPORT_FILES = 64
MAX_ARGV = 128
MAX_ARG_LENGTH = 2048
MAX_ARGV_TOTAL = 131072
MAX_PREVIOUS_LAUNCH_BYTES = 8192
MAX_EXTRA_BYTES = 16384
MAX_EXTRA_KEYS = 16
MAX_REGISTRY_OBSERVED = 128
MAX_LABEL = 64
MAX_PATH = 1024
MAX_TEXT = 512
MIN_ARTIFACT_BYTES = 1024
MAX_ARTIFACT_BYTES = 1073741824
STATUSES = frozenset({'blocked', 'rejected', 'candidate_for_staged_retest'})
PROMOTED_STATUS = 'candidate_for_staged_retest'
_ID_RE = re.compile('^lora-[0-9a-f]{16}$')
_SHA_RE = re.compile('^[0-9a-f]{64}$')
_KIND_RE = re.compile('^[a-z][a-z0-9_]{0,31}$')

def _now():
    """Whole seconds for recorded timestamps (stable, JSON-safe, int)."""
    return int(round(time.time()))

def _stamp():
    """Monotonic ordering prefix for report file names."""
    return time.time_ns()

def _number(value):
    if type(value) is int:
        return value
    return value if type(value) is float and math.isfinite(value) else None

def _clip(value, limit=MAX_TEXT):
    if not isinstance(value, str):
        return None
    text = value.replace('\x00', ' ').strip()
    return text if len(text) <= limit else text[:max(0, limit - 3)] + '...'

def _text(value, limit, what):
    if not isinstance(value, str):
        raise ValueError(f'{what} must be text')
    text = value.strip()
    if not text:
        raise ValueError(f'{what} must not be empty')
    if len(text) > limit:
        raise ValueError(f'{what} must be at most {limit} characters')
    if any((ord(ch) < 32 for ch in text)):
        raise ValueError(f'{what} must not contain control characters')
    return text

def _state_path(state_dir):
    try:
        return Path(state_dir)
    except (TypeError, ValueError):
        raise ValueError('a state directory is required') from None

def _adapters_root(state_dir):
    return _state_path(state_dir) / 'adapters'

def _registry_path(state_dir):
    return _adapters_root(state_dir) / 'registry.json'

def _activation_path(state_dir):
    return _adapters_root(state_dir) / 'activation.json'

def _reports_root(state_dir):
    return _adapters_root(state_dir) / 'reports'

def _bounded_dict(value, max_bytes, what, *, optional=False):
    """Strict-JSON round-trip of a dict, bounded in bytes; None when optional."""
    if not isinstance(value, dict):
        raise ValueError(f'{what} must be a JSON object')
    try:
        encoded = json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{what} is not JSON-safe: {exc}') from None
    if len(encoded.encode('utf-8')) > max_bytes:
        raise ValueError(f'{what} exceeds the bounded byte cap')
    return json.loads(encoded)

def _safe_dict(value, max_bytes=MAX_TRAINING_SUMMARY_BYTES):
    """Tolerant read-side dict copy: None for anything unbounded or unsafe."""
    if not isinstance(value, dict):
        return None
    try:
        encoded = json.dumps(value, sort_keys=True, allow_nan=False)
        return json.loads(encoded) if len(encoded.encode('utf-8')) <= max_bytes else None
    except (TypeError, ValueError, RecursionError):
        return None

def _load_json(path, max_bytes):
    """(payload, corrupt); a missing file is (None, False), bad data is corrupt."""
    try:
        if not path.is_file():
            return (None, False)
        if path.stat().st_size > max_bytes:
            return (None, True)
        raw = path.read_bytes()
    except (OSError, ValueError):
        return (None, True)
    try:
        return (json.loads(raw.decode('utf-8')), False)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return (None, True)

def _write_json(path, payload, max_bytes):
    try:
        encoded = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ValueError(f'state is not JSON-safe: {exc}') from None
    if len(encoded) + 1 > max_bytes:
        raise ValueError(f'state exceeds the {max_bytes}-byte cap')
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(encoded + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError:
            pass

def _audit(state_dir, event, detail):
    """Policy-audit event for a state change; never breaks the mutation."""
    try:
        from .audit import append_audit
        append_audit(state_dir, event, detail)
    except Exception:
        pass

def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _canonical_sha(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()

def _same_path(left, right):
    try:
        norm = lambda value: os.path.normcase(os.path.normpath(str(value).strip()))
        return bool(norm(left)) and norm(left) == norm(right)
    except (TypeError, ValueError):
        return False

def _entry(item):
    """Validate one stored registry entry; None when it is not trustworthy."""
    if type(item) is not dict:
        return None
    artifact_id, label, path = (item.get('id'), item.get('label'), item.get('gguf_path'))
    sha, size = (item.get('gguf_sha256'), item.get('size_bytes'))
    registered = _number(item.get('registered_at'))
    if not isinstance(artifact_id, str) or not _ID_RE.match(artifact_id):
        return None
    if not isinstance(label, str) or not label.strip() or len(label.strip()) > MAX_LABEL:
        return None
    if not isinstance(path, str) or not path or (not os.path.isabs(path)) or (len(path) > MAX_PATH):
        return None
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        return None
    if type(size) is not int or not MIN_ARTIFACT_BYTES <= size <= MAX_ARTIFACT_BYTES:
        return None
    if registered is None:
        return None
    provenance = item.get('provenance')
    provenance = provenance if isinstance(provenance, dict) else {}
    return {'id': artifact_id, 'label': label.strip(), 'gguf_path': path, 'gguf_sha256': sha, 'size_bytes': size, 'registered_at': registered, 'created_by': _clip(item.get('created_by'), 64) or 'operator', 'provenance': {'source_dir': _clip(provenance.get('source_dir'), MAX_PATH), 'base_model': _clip(provenance.get('base_model'), MAX_PATH), 'training_summary': _safe_dict(provenance.get('training_summary'))}}

def _load_registry(state_dir):
    """(registry, corrupt); a missing file is an empty sane registry."""
    empty = {'schema_version': VERSION, 'artifacts': []}
    payload, corrupt = _load_json(_registry_path(state_dir), MAX_REGISTRY_BYTES)
    if payload is None:
        return (empty, corrupt)
    if not isinstance(payload, dict) or payload.get('schema_version') != VERSION or (not isinstance(payload.get('artifacts'), list)):
        return (empty, True)
    artifacts, seen = ([], set())
    for item in payload['artifacts'][:MAX_ARTIFACTS]:
        entry = _entry(item)
        if entry is None or entry['id'] in seen:
            corrupt = True
            continue
        seen.add(entry['id'])
        artifacts.append(entry)
    if len(payload['artifacts']) > MAX_ARTIFACTS:
        corrupt = True
    return ({'schema_version': VERSION, 'artifacts': artifacts}, corrupt)

def list_artifacts(state_dir):
    """Bounded, JSON-safe inventory of registered artifacts (no report reads)."""
    try:
        base = _state_path(state_dir)
    except ValueError:
        return {'ok': False, 'version': VERSION, 'corrupt': True, 'artifacts': [], 'count': 0, 'deployed': False, 'error': 'a state directory is required'}
    registry, corrupt = _load_registry(base)
    artifacts = [{key: entry[key] for key in ('id', 'label', 'gguf_path', 'gguf_sha256', 'size_bytes', 'registered_at', 'created_by')} for entry in registry['artifacts']]
    return {'ok': True, 'version': VERSION, 'state_dir': str(base), 'corrupt': corrupt, 'artifacts': artifacts, 'count': len(artifacts), 'deployed': False, 'automatic_deployment': False}

def get_artifact(state_dir, artifact_id):
    """The stored artifact entry, or None. Never raises for bad ids."""
    if not isinstance(artifact_id, str) or not _ID_RE.match(artifact_id):
        return None
    registry, _corrupt = _load_registry(state_dir)
    matches = [entry for entry in registry['artifacts'] if entry['id'] == artifact_id]
    return matches[0] if len(matches) == 1 else None

def _require_artifact(state_dir, artifact_id):
    if not isinstance(artifact_id, str) or not _ID_RE.match(artifact_id):
        raise ValueError('artifact must look like lora-<16 lowercase hex>')
    artifact = get_artifact(state_dir, artifact_id)
    if artifact is None:
        raise ValueError(f'unknown adapter artifact {artifact_id!r}')
    return artifact

def register_artifact(state_dir, gguf_path, label, *, source_dir=None, base_model=None, training_summary=None, created_by='operator'):
    """Register one real llama.cpp LoRA GGUF (never copy or rewrite the file)."""
    try:
        source = Path(gguf_path).expanduser().resolve()
    except (TypeError, ValueError, OSError):
        raise ValueError('gguf path is not a usable file path') from None
    if not source.is_file():
        raise ValueError(f'adapter GGUF file not found: {source}')
    try:
        size = source.stat().st_size
        with source.open('rb') as stream:
            magic = stream.read(4)
    except OSError as exc:
        raise ValueError(f'adapter GGUF file cannot be read: {exc}') from None
    if not MIN_ARTIFACT_BYTES <= size <= MAX_ARTIFACT_BYTES:
        raise ValueError(f'adapter GGUF must be {MIN_ARTIFACT_BYTES}..{MAX_ARTIFACT_BYTES} bytes')
    if magic != b'GGUF':
        raise ValueError('file is not a GGUF file (first four bytes must be GGUF)')
    digest = _sha256_file(source)
    artifact_id = 'lora-' + digest[:16]
    entry = {'id': artifact_id, 'label': _text(label, MAX_LABEL, 'label'), 'gguf_path': str(source), 'gguf_sha256': digest, 'size_bytes': size, 'registered_at': _now(), 'created_by': _clip(created_by, 64) or 'operator', 'provenance': {'source_dir': None if source_dir is None else _text(source_dir, MAX_PATH, 'source_dir'), 'base_model': None if base_model is None else _text(base_model, MAX_PATH, 'base_model'), 'training_summary': None if training_summary is None else _bounded_dict(training_summary, MAX_TRAINING_SUMMARY_BYTES, 'training_summary')}}
    registry, corrupt = _load_registry(state_dir)
    if corrupt:
        # Preserve corrupt file as timestamped backup before recovering with fresh registry
        reg_p = _registry_path(state_dir)
        if reg_p.is_file():
            try:
                reg_p.replace(reg_p.with_name(f"registry.corrupt.{_now()}.json"))
            except OSError:
                pass
    for existing in registry['artifacts']:
        if existing['id'] == artifact_id and existing['gguf_sha256'] == digest:
            return dict(existing, duplicate=True)
    if len(registry['artifacts']) >= MAX_ARTIFACTS:
        raise ValueError(f'adapter registry is full ({MAX_ARTIFACTS} artifacts)')
    registry['artifacts'].append(entry)
    _write_json(_registry_path(state_dir), registry, MAX_REGISTRY_BYTES)
    _audit(state_dir, 'adapter_registered', {'artifact_id': artifact_id, 'label': entry['label'], 'gguf_sha256': digest, 'size_bytes': size})
    return dict(entry, duplicate=False)

def _report_dir(state_dir, artifact_id):
    return _reports_root(state_dir) / artifact_id

def _report_files(state_dir, artifact_id):
    try:
        files = [path for path in _report_dir(state_dir, artifact_id).iterdir() if path.suffix == '.json' and path.is_file() and (not path.is_symlink())]
    except (OSError, ValueError):
        return []
    files.sort(key=lambda path: path.name, reverse=True)
    return files[:MAX_SCANNED_REPORT_FILES]

def _load_envelope(path):
    try:
        if path.stat().st_size > MAX_REPORT_BYTES + 65536:
            return None
        payload = json.loads(path.read_bytes().decode('utf-8'))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(payload, dict) or payload.get('schema_version') != VERSION or payload.get('report_id') != path.stem or (not isinstance(payload.get('artifact_id'), str)) or (not _ID_RE.match(payload['artifact_id'])) or (not isinstance(payload.get('report'), dict)) or (_number(payload.get('recorded_at')) is None) or (not isinstance(payload.get('sha256'), str)) or (not _SHA_RE.match(payload['sha256'])):
        return None
    try:
        return payload if _canonical_sha(payload['report']) == payload['sha256'] else None
    except (TypeError, ValueError, RecursionError):
        return None

def _gate_summary(report):
    gate = report.get('gate')
    if not isinstance(gate, dict):
        return {'promote': False}
    raw = gate.get('reasons')
    reasons = [text for text in (_clip(item, 80) for item in (raw[:8] if isinstance(raw, list) else [])) if text]
    return {'promote': gate.get('promote') is True, 'reasons': reasons}

def _report_summary(envelope):
    report = envelope['report']
    status = report.get('status')
    policy = report.get('scale_policy')
    return {'report_id': envelope['report_id'], 'status': status if status in STATUSES else _clip(status, 64), 'deployed': False, 'global_adapter_settings_changed': False, 'at': int(envelope['recorded_at']), 'kind': _clip(envelope.get('kind'), 32), 'selected_scale': _number(report.get('selected_scale')), 'scale_policy': _clip(policy.get('kind') if isinstance(policy, dict) else None, 32), 'gate': _gate_summary(report)}

def list_reports(state_dir, artifact_id, limit=MAX_REPORTS):
    """Report summaries for one artifact, newest first (bounded, tolerant)."""
    if not isinstance(artifact_id, str) or not _ID_RE.match(artifact_id):
        raise ValueError('artifact must look like lora-<16 lowercase hex>')
    if type(limit) is not int or not 1 <= limit <= MAX_REPORTS:
        raise ValueError(f'limit must be an integer from 1 through {MAX_REPORTS}')
    summaries = []
    for path in _report_files(state_dir, artifact_id):
        envelope = _load_envelope(path)
        if envelope is None or envelope['artifact_id'] != artifact_id:
            continue
        summaries.append(_report_summary(envelope))
        if len(summaries) >= limit:
            break
    return summaries

def latest_report(state_dir, artifact_id):
    """Newest valid stored report summary for one artifact, or None."""
    summaries = list_reports(state_dir, artifact_id, limit=1)
    return summaries[0] if summaries else None

def _latest_envelope(state_dir, artifact_id):
    for path in _report_files(state_dir, artifact_id):
        envelope = _load_envelope(path)
        if envelope is not None and envelope['artifact_id'] == artifact_id:
            return envelope
    return None

def record_report(state_dir, artifact_id, report, kind='evaluation'):
    """Store one bounded evaluation report (deployed=false is mandatory)."""
    artifact = _require_artifact(state_dir, artifact_id)
    if not isinstance(kind, str) or not _KIND_RE.match(kind):
        raise ValueError('kind must be a short lowercase identifier')
    report = _bounded_dict(report, MAX_REPORT_BYTES, 'evaluation report')
    if report.get('deployed') is not False:
        raise ValueError('evaluation reports must carry deployed=false')
    if report.get('global_adapter_settings_changed') is not False:
        raise ValueError('evaluation reports must carry global_adapter_settings_changed=false')
    if report.get('status') not in STATUSES:
        raise ValueError('report status must be blocked, rejected or candidate_for_staged_retest')
    bound = report.get('artifact')
    if bound is not None:
        if not isinstance(bound, dict):
            raise ValueError('report.artifact must be an object when present')
        if bound.get('id') is not None and bound.get('id') != artifact_id:
            raise ValueError('report.artifact.id does not match the stored artifact')
        if bound.get('gguf_sha256') is not None and bound['gguf_sha256'] != artifact['gguf_sha256']:
            raise ValueError('report.artifact digest does not match the registered GGUF')
    recorded_at = _now()
    report_sha = _canonical_sha(report)
    report_id = f'{int(_stamp()):019d}-{report_sha[:16]}'
    envelope = {'schema_version': VERSION, 'report_id': report_id, 'artifact_id': artifact_id, 'artifact_sha256': artifact['gguf_sha256'], 'kind': kind, 'recorded_at': recorded_at, 'sha256': report_sha, 'report': report}
    path = _report_dir(state_dir, artifact_id) / (report_id + '.json')
    _write_json(path, envelope, MAX_REPORT_BYTES + 65536)
    files = _report_files(state_dir, artifact_id)
    for stale in files[MAX_REPORTS:]:
        try:
            stale.unlink()
        except OSError:
            pass
    _audit(state_dir, 'adapter_report_recorded', {'artifact_id': artifact_id, 'report_id': report_id, 'status': report['status'], 'gate_promote': _gate_summary(report)['promote']})
    summary = _report_summary(envelope)
    summary.update({'artifact_id': artifact_id, 'path': str(path), 'artifact_sha256': artifact['gguf_sha256']})
    return summary

def _argv_list(value, what):
    """Observed launch lines/arguments: bounded count, length and total size."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_ARGV:
        raise ValueError(f'{what} must be a list of 1..{MAX_ARGV} lines/parts')
    lines, total = ([], 0)
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f'{what} entries must be text')
        if len(item) > MAX_ARG_LENGTH:
            raise ValueError(f'{what} entry exceeds {MAX_ARG_LENGTH} characters')
        total += len(item)
        if total > MAX_ARGV_TOTAL:
            raise ValueError(f'{what} exceeds the bounded total size')
        lines.append(item)
    if not any((line.strip() for line in lines)):
        raise ValueError(f'{what} must contain at least one non-empty line')
    return lines

def _previous_launch(value):
    if value is None:
        return None
    if isinstance(value, list):
        return {'argv': _argv_list(value, 'previous_launch')}
    previous = _bounded_dict(value, MAX_PREVIOUS_LAUNCH_BYTES, 'previous_launch')
    if 'argv' in previous:
        previous['argv'] = _argv_list(previous['argv'], 'previous_launch.argv')
    return previous

def _observed_registry(value):
    if isinstance(value, dict) and isinstance(value.get('adapters'), list):
        value = value['adapters']
    if not isinstance(value, list) or len(value) > MAX_REGISTRY_OBSERVED:
        raise ValueError(f'lora_registry must be a list of at most {MAX_REGISTRY_OBSERVED} entries')
    observed = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError('lora_registry entries must be JSON objects')
        observed.append({'id': _number(item.get('id')), 'path': _clip(item.get('path'), MAX_TEXT), 'scale': _number(item.get('scale'))})
    return _bounded_dict({'adapters': observed}, 65536, 'lora_registry')['adapters']

def _observed_health(value):
    if not isinstance(value, dict) or not 1 <= len(value) <= 16:
        raise ValueError('health must be an observed JSON object with 1..16 fields')
    clean = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 64:
            raise ValueError('health keys must be short non-empty text')
        if item is None or type(item) is bool:
            clean[key] = item
        elif _number(item) is not None:
            clean[key] = _number(item)
        elif isinstance(item, str):
            text = item.replace('\x00', ' ').strip()
            if len(text) > MAX_TEXT:
                raise ValueError(f'health.{key} is too long')
            clean[key] = text
        else:
            raise ValueError(f'health.{key} must be a scalar')
    return clean

def _observed_artifact_id(bundle):
    if type(bundle) is not dict:
        raise ValueError('activation/rollback record must be a JSON object')
    artifact_id = bundle.get('artifact_id')
    if not isinstance(artifact_id, str) or not _ID_RE.match(artifact_id):
        raise ValueError('record needs artifact_id like lora-<16 lowercase hex>')
    return artifact_id

def _actor(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 64:
        raise ValueError('actor must be short non-empty text')
    return value.strip()

def _normalized_report_id(value):
    """Accept report_id with or without the envelope .json suffix."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('record must include the report_id string from adapter evaluate')
    text = value.strip()
    return text[:-5] if text.endswith('.json') else text

def _selected_scales(state_dir, artifact_id):
    scales = set()
    for path in _report_files(state_dir, artifact_id)[:MAX_REPORTS]:
        envelope = _load_envelope(path)
        if envelope is None or envelope['artifact_id'] != artifact_id:
            continue
        rep = envelope.get('report') or {}
        gate = rep.get('gate')
        # Only scales from PROMOTED gate-passing evaluations may authorize activation!
        if rep.get('status') != PROMOTED_STATUS or not (isinstance(gate, dict) and gate.get('promote') is True):
            continue
        value = _number(rep.get('selected_scale'))
        if value is not None:
            scales.add(float(value))
    return scales

def _observed_extra(bundle, consumed):
    extra = {key: value for key, value in bundle.items() if key not in consumed and isinstance(key, str) and (0 < len(key) <= 64)}
    if not extra:
        return None
    return _bounded_dict(dict(list(extra.items())[:MAX_EXTRA_KEYS]), MAX_EXTRA_BYTES, 'observed extra evidence')

def _load_activation(state_dir):
    """(activation, corrupt); missing state is an honest empty record."""
    empty = {'schema_version': VERSION, 'active_artifact': None, 'previous_artifact': None, 'scale': None, 'at': None, 'by': None, 'history': []}
    payload, corrupt = _load_json(_activation_path(state_dir), MAX_ACTIVATION_BYTES)
    if payload is None:
        return (empty, corrupt)
    if not isinstance(payload, dict) or payload.get('schema_version') != VERSION or (not isinstance(payload.get('history'), list)):
        return (empty, True)
    activation = dict(empty)
    for key in ('active_artifact', 'previous_artifact'):
        value = payload.get(key)
        if value is not None and (not isinstance(value, str) or not _ID_RE.match(value)):
            corrupt = True
            value = None
        activation[key] = value
    activation['scale'] = _number(payload.get('scale'))
    activation['at'] = _number(payload.get('at'))
    activation['by'] = _clip(payload.get('by'), 64)
    history = []
    for item in payload['history'][-MAX_HISTORY:]:
        clean = _safe_dict(item, MAX_HISTORY_RECORD_BYTES)
        if clean is None:
            corrupt = True
            continue
        history.append(clean)
    activation['history'] = history
    return (activation, corrupt)

def _activation_status(activation):
    active = activation.get('active_artifact')
    active = active if isinstance(active, str) else None
    report_id = None
    if active is not None:
        for item in reversed(activation.get('history') or []):
            if item.get('op') == 'activate' and item.get('artifact_id') == active:
                candidate = item.get('report_id')
                report_id = candidate if isinstance(candidate, str) else None
                break
    return {'active_artifact': active, 'scale': _number(activation.get('scale')) if active is not None else None, 'at': activation.get('at'), 'report_id': report_id, 'previous_artifact': activation.get('previous_artifact'), 'history_count': len(activation.get('history') or []), 'by': activation.get('by')}

def _check_identity(report, artifact, artifact_id):
    """The stored report must be tied to this exact observed artifact."""
    identity = report.get('adapter_identity')
    if not isinstance(identity, dict):
        raise ValueError('latest report has no observed adapter identity')
    digests = (identity.get('registry_entry_sha256'), identity.get('file_sha256'))
    if not any((isinstance(item, str) and _SHA_RE.match(item) for item in digests)):
        raise ValueError('latest report has no stable observed adapter digest')
    file_sha = identity.get('file_sha256')
    if isinstance(file_sha, str) and file_sha.lower() != artifact['gguf_sha256'].lower():
        raise ValueError('observed adapter file_sha256 does not match the registered GGUF digest')
    observed = identity.get('registry_entry')
    if not isinstance(observed, dict) or not isinstance(observed.get('path'), str):
        raise ValueError('latest report has no observed adapter registry path')
    if not _same_path(observed['path'], artifact['gguf_path']):
        raise ValueError('observed adapter path does not match the registered GGUF')
    bound = report.get('artifact')
    if bound is not None:
        if not isinstance(bound, dict):
            raise ValueError('latest report artifact field must be an object')
        if bound.get('id') is not None and bound.get('id') != artifact_id:
            raise ValueError('latest report is bound to a different artifact id')
        if bound.get('gguf_sha256') is not None and bound['gguf_sha256'] != artifact['gguf_sha256']:
            raise ValueError('latest report is bound to a different artifact digest')

def record_activation(state_dir, bundle, *, actor='operator'):
    """Record an operator-run activation after its prerequisites are proven."""
    artifact_id = _observed_artifact_id(bundle)
    artifact = _require_artifact(state_dir, artifact_id)
    latest = _latest_envelope(state_dir, artifact_id)
    if latest is None:
        raise ValueError('no stored evaluation report for this artifact; run adapter evaluate first')
    report = latest['report']
    if latest.get('artifact_sha256') != artifact['gguf_sha256']:
        raise ValueError('latest report is bound to a different artifact digest; re-evaluate it')
    if report.get('status') != PROMOTED_STATUS:
        raise ValueError(f"latest report status is {report.get('status')!r}; activation requires {PROMOTED_STATUS}")
    gate = report.get('gate')
    if not isinstance(gate, dict) or gate.get('promote') is not True:
        raise ValueError('latest report did not pass the PromotionGate')
    if _normalized_report_id(bundle.get('report_id')) != latest['report_id']:
        raise ValueError('record report_id does not match the latest stored report')
    scale = _number(bundle.get('scale'))
    if scale is None or not 0 < abs(scale) <= 1.0:
        raise ValueError('record must include scale (finite, 0 < abs(scale) <= 1.0)')
    scale = float(scale)
    selected = _selected_scales(state_dir, artifact_id)
    if selected and (not any((abs(scale - value) <= 1e-09 for value in selected))):
        raise ValueError('record scale was not selected by any stored evaluation of this artifact')
    _check_identity(report, artifact, artifact_id)
    if 'launch_argv' not in bundle:
        raise ValueError('record must include launch_argv (observed command array)')
    launch_argv = _argv_list(bundle['launch_argv'], 'launch_argv')
    if not isinstance(bundle.get('previous_launch'), dict):
        raise ValueError('record must include previous_launch as a JSON object')
    previous_launch = _previous_launch(bundle['previous_launch'])
    if 'lora_registry' not in bundle:
        raise ValueError('record must include lora_registry (observed /lora-adapters answer)')
    lora_registry = _observed_registry(bundle['lora_registry'])
    if 'health' not in bundle:
        raise ValueError('record must include health (observed model health)')
    health = _observed_health(bundle['health'])
    activation, corrupt = _load_activation(state_dir)
    if corrupt:
        raise ValueError('activation state is corrupt; refusing to overwrite evidence')
    previous = activation['active_artifact']
    record = {'op': 'activate', 'artifact_id': artifact_id, 'artifact_sha256': artifact['gguf_sha256'], 'at': _now(), 'by': _actor(actor), 'previous_artifact': previous, 'scale': scale, 'report_id': latest['report_id'], 'report_sha256': latest['sha256'], 'report_status': report['status'], 'gate': _gate_summary(report), 'launch_argv': launch_argv, 'previous_launch': previous_launch, 'lora_registry': lora_registry, 'health': health, 'observed_extra': _observed_extra(bundle, {'artifact_id', 'scale', 'report_id', 'launch_argv', 'previous_launch', 'lora_registry', 'health'})}
    history = (activation['history'] + [record])[-MAX_HISTORY:]
    _write_json(_activation_path(state_dir), {'schema_version': VERSION, 'active_artifact': artifact_id, 'previous_artifact': previous, 'scale': scale, 'at': record['at'], 'by': record['by'], 'history': history}, MAX_ACTIVATION_BYTES)
    _audit(state_dir, 'adapter_activated', {'artifact_id': artifact_id, 'previous_artifact': previous, 'report_id': record['report_id'], 'by': record['by']})
    return record

def record_rollback(state_dir, bundle, *, actor='operator'):
    """Record the operator-run rollback of the currently active artifact."""
    artifact_id = _observed_artifact_id(bundle)
    if 'reason' not in bundle:
        raise ValueError('rollback record must include a reason')
    reason = _text(bundle['reason'], MAX_TEXT, 'reason')
    if 'health' not in bundle:
        raise ValueError('rollback record must include health (observed model health)')
    health = _observed_health(bundle['health'])
    if 'lora_registry' not in bundle:
        raise ValueError('rollback record must include lora_registry (observed /lora-adapters answer)')
    lora_registry = _observed_registry(bundle['lora_registry'])
    launch_argv = _argv_list(bundle['launch_argv'], 'launch_argv') if 'launch_argv' in bundle else None
    previous_launch = _previous_launch(bundle.get('previous_launch'))
    activation, corrupt = _load_activation(state_dir)
    if corrupt:
        raise ValueError('activation state is corrupt; refusing to overwrite evidence')
    if activation['active_artifact'] != artifact_id:
        raise ValueError('artifact is not recorded as active; nothing to roll back')
    restored = activation['previous_artifact']
    prior = None
    for item in reversed(activation['history']):
        if item.get('op') == 'activate' and item.get('artifact_id') == artifact_id:
            prior = item
            break
    if previous_launch is None and isinstance(prior, dict) and isinstance(prior.get('launch_argv'), list):
        previous_launch = {'argv': prior['launch_argv']}
    record = {'op': 'rollback', 'artifact_id': artifact_id, 'restored_artifact': restored, 'at': _now(), 'by': _actor(actor), 'reason': reason, 'report_id': prior.get('report_id') if isinstance(prior, dict) else None, 'gate': prior.get('gate') if isinstance(prior, dict) else None, 'launch_argv': launch_argv, 'previous_launch': previous_launch, 'lora_registry': lora_registry, 'health': health, 'observed_extra': _observed_extra(bundle, {'artifact_id', 'reason', 'health', 'lora_registry', 'launch_argv', 'previous_launch'})}
    history = (activation['history'] + [record])[-MAX_HISTORY:]
    _write_json(_activation_path(state_dir), {'schema_version': VERSION, 'active_artifact': restored, 'previous_artifact': None, 'scale': None, 'at': record['at'], 'by': record['by'], 'history': history}, MAX_ACTIVATION_BYTES)
    _audit(state_dir, 'adapter_rolled_back', {'artifact_id': artifact_id, 'restored_artifact': restored, 'reason': reason, 'by': record['by']})
    return record

def status(state_dir):
    """Read-only JSON-safe snapshot; missing state is honest and never raises."""
    result = {'ok': True, 'version': VERSION, 'state_dir': None, 'corrupt': False, 'deployed': False, 'automatic_deployment': False, 'global_adapter_settings_changed': False, 'artifacts': [], 'activation': {'active_artifact': None, 'scale': None, 'previous_artifact': None, 'at': None, 'report_id': None, 'history_count': 0, 'by': None}, 'counts': {'artifacts': 0, 'reports': 0, 'candidates': 0, 'active': 0}, 'note': 'Local registry state only; this read never contacts the model server. deployed=false: the harness did not deploy anything - activation is an operator-run restart recorded separately, and evaluation reports are evaluation-only.'}
    try:
        base = _state_path(state_dir)
    except ValueError:
        result.update({'ok': False, 'corrupt': True, 'error': 'a state directory is required'})
        return result
    result['state_dir'] = str(base)
    try:
        registry, registry_corrupt = _load_registry(base)
        activation, activation_corrupt = _load_activation(base)
        active = activation.get('active_artifact')
        artifacts, reports, candidates = ([], 0, 0)
        for entry in registry['artifacts']:
            files = _report_files(base, entry['id'])
            reports += len(files)
            latest = None
            for path in files:
                envelope = _load_envelope(path)
                if envelope is not None and envelope['artifact_id'] == entry['id']:
                    latest = _report_summary(envelope)
                    break
            if latest is not None and latest['status'] == PROMOTED_STATUS:
                candidates += 1
            public = {key: entry[key] for key in ('id', 'label', 'gguf_path', 'gguf_sha256', 'size_bytes', 'registered_at', 'created_by')}
            public.update({'active': entry['id'] == active, 'deployed': False, 'report_count': len(files), 'latest_report': latest})
            artifacts.append(public)
        result.update({'artifacts': artifacts, 'activation': _activation_status(activation), 'corrupt': bool(registry_corrupt or activation_corrupt), 'counts': {'artifacts': len(artifacts), 'reports': reports, 'candidates': candidates, 'active': 1 if active is not None else 0}})
    except Exception:
        result.update({'ok': False, 'corrupt': True})
    return result

def find_preloaded(adapters_payload, artifact):
    """The server integer adapter id whose observed path is the registered GGUF.

    /lora-adapters is observed registry metadata, never a fabricated file hash;
    the caller still records that observed identity with the report.
    """
    if not isinstance(adapters_payload, list) or len(adapters_payload) > 128:
        raise ValueError('model server did not return a supported preloaded adapter registry')
    entries = []
    for item in adapters_payload:
        if type(item) is not dict or type(item.get('id')) is not int:
            raise ValueError('model server returned a malformed adapter registry')
        if not isinstance(item.get('path'), str) or not item['path']:
            raise ValueError('model server adapter entry has no stable path')
        entries.append(item)
    if len({item['id'] for item in entries}) != len(entries):
        raise ValueError('model server returned duplicate adapter ids')
    matches = [item for item in entries if _same_path(item['path'], artifact['gguf_path'])]
    if len(matches) != 1:
        raise ValueError('registered GGUF is not preloaded at this path on the model server; start llama.cpp with --lora pointing at the registered file')
    return matches[0]['id']
