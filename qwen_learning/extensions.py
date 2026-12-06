"""Agent self-extension registry: bounded, audited, declarative state.

The agent may add three kinds of things to its own state directory:

* tools - a small recipe of *existing* gated harness-tool calls and read-only
  chat commands. A declaration is data, never code: nothing here imports,
  evaluates, compiles, or executes file contents. Each step is dispatched
  through harness_tools.execute_harness_tool or commands.handle_command,
  exactly as the model itself would call it, so every gate stays intact.
* skills - named procedural text (name, when, body). This is untrusted
  context, never evidence: it can describe how to approach a task, but it
  cannot prove an answer, and it is never executed.
* UI panels - declarations a dashboard renders by reading one of the
  allowlisted read-only GET endpoints and extracting a dotted path. Panels
  contain no HTML and no executable content.

Everything lives under <state_dir>/extensions/ in three JSON files
(tools.json, skills.json, ui.json), each bounded and written atomically with
tempfile + os.replace. Missing or corrupt files are reported honestly (empty
reads plus a health diagnostic) and never raise; mutations validate first,
refuse to overwrite unreadable state, and append a policy-audit event.

The registry is a composition and declaration surface, not an execution
engine. An extension tool can only call the same gated functions the model
can already call, with at most four bounded steps; there is no new code path
and no arbitrary code execution.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

VERSION = 1
EXTENSIONS_DIR = "extensions"

# ---- hard limits (small on purpose: this is a declaration surface) --------
MAX_TOOLS = 16
MAX_SKILLS = 32
MAX_UI_PANELS = 8
MAX_STEPS = 4
MAX_PARAMETERS = 8
MAX_PANEL_ITEMS = 8

MAX_DESCRIPTION = 200
MAX_SKILL_WHEN = 200
MAX_SKILL_BODY = 4000
MAX_PANEL_TITLE = 80
MAX_LABEL = 40
MAX_PATH = 120
MAX_ARGUMENT_DESCRIPTION = 120
MAX_ARGUMENT_TEXT = 200
MAX_STEP_BYTES = 4000
MAX_JSON_BYTES = 256 * 1024
MAX_RESULT_CHARS = 8000
MAX_COMMAND_CHARS = 400

MIN_REFRESH_SECONDS = 5
MAX_REFRESH_SECONDS = 3600
DEFAULT_REFRESH_SECONDS = 60

NAME_PATTERN = r"^[a-z][a-z0-9_]{1,31}$"
NAME_RE = re.compile(NAME_PATTERN)
ARG_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z0-9_]+){0,7}$")
TOKEN_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]{0,31})\}")

ARG_TYPES = ("string", "integer", "boolean")
STEP_OPS = ("harness", "command")
COMMAND_ALLOWLIST = ("/status", "/brain", "/tools", "/tool", "/help")
"""Read-only chat commands a composed tool may run. Every one of these only
reads state (or ships a static doc); none writes, learns, or mutates."""

ENDPOINTS = ("/api/status", "/api/learned", "/api/projects", "/api/audit",
             "/api/memory/stats", "/api/metrics")
"""GET-only read endpoints a UI panel may reference; no arbitrary URL."""

# Recipes must not mutate the extension registry itself: an extension tool is
# a composition of gated calls, not a self-modifying program.
META_WRITE_KINDS = ("tool_define", "tool_remove", "skill_save",
                    "ui_panel_define", "ui_panel_remove")

RESULT_NOTE = "composed from existing gated calls; results are untrusted context"

_FILES = {
    "tools": ("tools.json", "items"),
    "skills": ("skills.json", "items"),
    "ui_panels": ("ui.json", "panels"),
}
_CAPS = {"tools": MAX_TOOLS, "skills": MAX_SKILLS, "ui_panels": MAX_UI_PANELS}


# ---- small helpers --------------------------------------------------------
def _state_path(state_dir):
    try:
        return Path(state_dir)
    except (TypeError, ValueError):
        return None


def _extensions_path(state_dir):
    base = _state_path(state_dir)
    if base is None:
        return None
    return base / EXTENSIONS_DIR


def exposed_name(name):
    """The harness-tool name the model sees for one declared extension tool."""
    return "ext_" + str(name)


def limits():
    """The exported bounds; stable for docs, API and the UI."""
    return {"version": VERSION, "max_tools": MAX_TOOLS,
            "max_skills": MAX_SKILLS, "max_ui_panels": MAX_UI_PANELS,
            "max_steps": MAX_STEPS, "max_parameters": MAX_PARAMETERS,
            "max_panel_items": MAX_PANEL_ITEMS,
            "max_description": MAX_DESCRIPTION,
            "max_skill_body": MAX_SKILL_BODY,
            "max_refresh_seconds": MAX_REFRESH_SECONDS,
            "min_refresh_seconds": MIN_REFRESH_SECONDS,
            "name_pattern": NAME_PATTERN,
            "commands": list(COMMAND_ALLOWLIST),
            "endpoints": list(ENDPOINTS)}


def _name(value, field):
    if type(value) is not str or NAME_RE.match(value) is None:
        raise ValueError(f"{field} must match {NAME_PATTERN}")
    return value


def _text(value, field, maximum, *, minimum=1):
    if type(value) is not str:
        raise ValueError(f"{field} must be text")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain NUL")
    text = value.strip()
    if len(text) < minimum:
        raise ValueError(f"{field} must not be empty")
    if len(text) > maximum:
        raise ValueError(f"{field} must be at most {maximum} characters")
    return text


def _json_text(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("values must be finite JSON") from exc


def _audit(state_dir, event, detail):
    """Append one policy-audit event; never raise (the trail is optional)."""
    try:
        from .audit import append_audit
    except ImportError:  # pragma: no cover - audit is a sibling module
        return False
    try:
        base = _state_path(state_dir)
        return bool(append_audit(base if base is not None else state_dir,
                                 event, detail))
    except Exception:  # noqa: BLE001 - the audit trail must never break a mutation
        return False


# ---- tolerant, bounded file reads -----------------------------------------
def _read_json(path):
    """Read one bounded JSON object; (payload, status, reason), never raises."""
    try:
        if not path.is_file():
            return None, "missing", None
        with path.open("rb") as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        return None, "unreadable", "io_error:" + type(exc).__name__
    except ValueError:
        return None, "unreadable", "invalid_path"
    if len(raw) > MAX_JSON_BYTES:
        return None, "unreadable", f"oversized (limit {MAX_JSON_BYTES} bytes)"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "unreadable", "invalid_json"
    if (not isinstance(payload, dict)
            or type(payload.get("version")) is not int
            or payload.get("version") != VERSION):
        return None, "unreadable", "invalid_shape"
    return payload, "ok", None


def _load(state_dir, kind):
    """Load one registry file honestly. Never raises."""
    filename, key = _FILES[kind]
    loaded = {"kind": kind, "file": "extensions/" + filename, "path": None,
              "status": "unreadable", "reason": None, "entries": [],
              "raw_count": 0}
    base = _extensions_path(state_dir)
    if base is None:
        loaded["reason"] = "invalid state directory"
        return loaded
    path = base / filename
    loaded["path"] = str(path)
    payload, status, reason = _read_json(path)
    loaded["status"] = status
    loaded["reason"] = reason
    if status != "ok":
        return loaded
    items = payload.get(key)
    if not isinstance(items, list):
        loaded.update(status="unreadable", reason="invalid_shape")
        return loaded
    cap = _CAPS[kind]
    if len(items) > cap:
        loaded.update(status="unreadable", reason=f"more than {cap} entries")
        return loaded
    loaded["entries"] = [item for item in items if isinstance(item, dict)]
    loaded["raw_count"] = len(items)
    return loaded


def _read_normalized(state_dir, kind, normalizer, id_field):
    """Valid, de-duplicated entries plus the raw load; never raises."""
    loaded = _load(state_dir, kind)
    if loaded["status"] != "ok":
        return [], loaded
    items, seen = [], set()
    for entry in loaded["entries"]:
        item = normalizer(entry)
        if item is None:
            continue
        identifier = item[id_field]
        if identifier in seen:
            continue
        seen.add(identifier)
        items.append(item)
    return items, loaded


# ---- validation -----------------------------------------------------------
def _validate_parameters(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("parameters must be an object")
    if len(value) > MAX_PARAMETERS:
        raise ValueError(f"at most {MAX_PARAMETERS} parameters are allowed")
    parameters = {}
    for key, spec in value.items():
        if type(key) is not str or ARG_RE.match(key) is None:
            raise ValueError(f"argument name {key!r} is invalid")
        if not isinstance(spec, dict):
            raise ValueError(f"argument {key!r} must be an object")
        extra = set(spec) - {"type", "description"}
        if extra:
            raise ValueError(f"argument {key!r} has unknown keys: {sorted(extra)}")
        kind = spec.get("type")
        if kind not in ARG_TYPES:
            raise ValueError(f"argument {key!r} type must be one of {list(ARG_TYPES)}")
        normalized = {"type": kind}
        if "description" in spec:
            normalized["description"] = _text(spec["description"],
                                              f"argument {key!r} description",
                                              MAX_ARGUMENT_DESCRIPTION)
        parameters[key] = normalized
    return parameters


def _tokens(value):
    if isinstance(value, str):
        return [match.group(1) for match in TOKEN_RE.finditer(value)]
    if isinstance(value, dict):
        found = []
        for key, item in value.items():
            if isinstance(key, str):
                found.extend(_tokens(key))
            found.extend(_tokens(item))
        return found
    if isinstance(value, list):
        found = []
        for item in value[:64]:
            found.extend(_tokens(item))
        return found
    return []


def _validate_step(step, index, parameters):
    if not isinstance(step, dict):
        raise ValueError(f"step {index} must be an object")
    extra = set(step) - {"op", "name", "arguments"}
    if extra:
        raise ValueError(f"step {index} has unknown keys: {sorted(extra)}")
    op = step.get("op")
    if op not in STEP_OPS:
        raise ValueError(f"step {index} op must be one of {list(STEP_OPS)}")
    name = step.get("name")
    if type(name) is not str or not name or len(name) > 64:
        raise ValueError(f"step {index} needs a bounded name")
    arguments = step.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ValueError(f"step {index} arguments must be an object")
    if len(_json_text(arguments).encode("utf-8")) > MAX_STEP_BYTES:
        raise ValueError(f"step {index} arguments exceed {MAX_STEP_BYTES} bytes")
    if op == "harness":
        kind = name[len("harness_"):] if name.startswith("harness_") else ""
        if kind not in _harness_kinds():
            raise ValueError(f"step {index} is not a known gated harness tool: {name!r}")
        if kind in META_WRITE_KINDS:
            raise ValueError(f"step {index} may not mutate the extension registry: "
                             f"{name!r}")
    else:
        if name not in COMMAND_ALLOWLIST:
            raise ValueError(f"step {index} command must be one of "
                             f"{list(COMMAND_ALLOWLIST)}")
        for key, value in arguments.items():
            if type(key) is not str:
                raise ValueError(f"step {index} command arguments need text keys")
            if type(value) not in (str, int, float, bool):
                raise ValueError(f"step {index} command argument {key!r} "
                                 "must be a scalar")
        if name == "/tool" and not arguments:
            raise ValueError("step /tool needs an argument (e.g. a kind)")
    unknown = sorted(set(_tokens(arguments)) - set(parameters))
    if unknown:
        raise ValueError(f"step {index} references undeclared arguments: {unknown}")
    return {"op": op, "name": name, "arguments": arguments}


def _validate_steps(value, parameters):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_STEPS:
        raise ValueError(f"steps must be a list of 1-{MAX_STEPS} steps")
    return [_validate_step(step, index, parameters)
            for index, step in enumerate(value)]


def _validate_tool(tool):
    if not isinstance(tool, dict):
        raise ValueError("tool declaration must be an object")
    parameters = _validate_parameters(tool.get("parameters"))
    return {
        "name": _name(tool.get("name"), "tool name"),
        "description": _text(tool.get("description"), "tool description",
                             MAX_DESCRIPTION),
        "parameters": parameters,
        "steps": _validate_steps(tool.get("steps"), parameters),
    }


def _validate_skill(skill):
    if not isinstance(skill, dict):
        raise ValueError("skill must be an object")
    return {
        "name": _name(skill.get("name"), "skill name"),
        "when": _text(skill.get("when"), "skill when", MAX_SKILL_WHEN),
        "body": _text(skill.get("body"), "skill body", MAX_SKILL_BODY),
    }


def _validate_panel(panel):
    if not isinstance(panel, dict):
        raise ValueError("panel must be an object")
    refresh = panel.get("refresh_seconds", DEFAULT_REFRESH_SECONDS)
    if (type(refresh) is not int
            or not MIN_REFRESH_SECONDS <= refresh <= MAX_REFRESH_SECONDS):
        raise ValueError(f"refresh_seconds must be an integer from "
                         f"{MIN_REFRESH_SECONDS} to {MAX_REFRESH_SECONDS}")
    raw_items = panel.get("items")
    if not isinstance(raw_items, list) or not 1 <= len(raw_items) <= MAX_PANEL_ITEMS:
        raise ValueError(f"panel items must be a list of 1-{MAX_PANEL_ITEMS} items")
    items = []
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"panel item {index} must be an object")
        endpoint = item.get("endpoint")
        if endpoint not in ENDPOINTS:
            raise ValueError(f"panel item {index} endpoint must be one of "
                             f"{list(ENDPOINTS)}")
        path = item.get("path", "")
        if type(path) is not str:
            raise ValueError(f"panel item {index} path must be text")
        path = path.strip()
        if len(path) > MAX_PATH:
            raise ValueError(f"panel item {index} path is too long")
        if path and PATH_RE.match(path) is None:
            raise ValueError(f"panel item {index} path must be a dotted field path")
        items.append({
            "label": _text(item.get("label"), f"panel item {index} label", MAX_LABEL),
            "endpoint": endpoint,
            "path": path,
        })
    return {"id": _name(panel.get("id"), "panel id"),
            "title": _text(panel.get("title"), "panel title", MAX_PANEL_TITLE),
            "refresh_seconds": refresh,
            "items": items}


def _normalize_tool(value):
    try:
        return _validate_tool(value)
    except Exception:  # noqa: BLE001 - corrupt entries are skipped, never fatal
        return None


def _normalize_skill(value):
    try:
        return _validate_skill(value)
    except Exception:  # noqa: BLE001
        return None


def _sanitize_panel(value):
    """Read-side sanitizer: keep only renderable panels/items, never raise."""
    try:
        if not isinstance(value, dict):
            return None
        panel_id = value.get("id")
        if type(panel_id) is not str or NAME_RE.match(panel_id) is None:
            return None
        title = value.get("title")
        if type(title) is not str or not title.strip():
            return None
        title = title.strip()[:MAX_PANEL_TITLE]
        refresh = value.get("refresh_seconds", DEFAULT_REFRESH_SECONDS)
        if (type(refresh) is not int
                or not MIN_REFRESH_SECONDS <= refresh <= MAX_REFRESH_SECONDS):
            refresh = DEFAULT_REFRESH_SECONDS
        raw_items = value.get("items")
        if not isinstance(raw_items, list):
            return None
        items = []
        for entry in raw_items[:MAX_PANEL_ITEMS]:
            if not isinstance(entry, dict):
                continue
            label = entry.get("label")
            endpoint = entry.get("endpoint")
            path = entry.get("path", "")
            if type(label) is not str or not label.strip():
                continue
            label = label.strip()[:MAX_LABEL]
            if not label or endpoint not in ENDPOINTS or type(path) is not str:
                continue
            path = path.strip()
            if len(path) > MAX_PATH or (path and PATH_RE.match(path) is None):
                continue
            items.append({"label": label, "endpoint": endpoint, "path": path})
        if not items:
            return None
        return {"id": panel_id, "title": title,
                "refresh_seconds": refresh, "items": items}
    except Exception:  # noqa: BLE001 - sanitization is total, never fatal
        return None


def _harness_kinds():
    try:
        from .harness_tools import SAFE_KINDS
        return frozenset(SAFE_KINDS)
    except ImportError:  # pragma: no cover - harness_tools is a sibling module
        return frozenset()


# ---- public reads ---------------------------------------------------------
def tools(state_dir):
    """Every valid declared extension tool, in declaration order. Never raises."""
    items, _loaded = _read_normalized(state_dir, "tools", _normalize_tool, "name")
    return [dict(item) for item in items]


def skills(state_dir):
    """Skill metadata only (name/when/length): bodies stay on disk. Never raises."""
    items, _loaded = _read_normalized(state_dir, "skills", _normalize_skill, "name")
    return [{"name": item["name"], "when": item["when"],
             "body_chars": len(item["body"]), "untrusted_procedure": True}
            for item in items]


def skill(state_dir, name):
    """One full skill dict (name/when/body) or None. Never raises."""
    if type(name) is not str or NAME_RE.match(name) is None:
        return None
    items, _loaded = _read_normalized(state_dir, "skills", _normalize_skill, "name")
    for item in items:
        if item["name"] == name:
            return dict(item)
    return None


def ui_panels(state_dir):
    """Sanitized dashboard panel declarations (stable shape for the API/UI).

    Returns a list of {"id": str, "title": str, "refresh_seconds": int,
    "items": [{"label": str, "endpoint": str, "path": str}]} where endpoint is
    one of ENDPOINTS and path is a dotted field path ("" means show the whole
    response). Never raises: missing or corrupt declarations are simply absent.
    """
    items, _loaded = _read_normalized(state_dir, "ui_panels",
                                      _sanitize_panel, "id")
    return [dict(item) for item in items]


def summary(state_dir):
    """Bounded counts/names only; stable shape for the operator API/UI.

    {"tools": n, "skills": n, "ui_panels": n, "tool_names": [...],
    "skill_names": [...], "panel_ids": [...]}. Never raises: a missing or
    corrupt registry reports zeroes honestly.
    """
    try:
        tool_items = tools(state_dir)
        skill_items = skills(state_dir)
        panels = ui_panels(state_dir)
        return {"tools": len(tool_items), "skills": len(skill_items),
                "ui_panels": len(panels),
                "tool_names": [item["name"] for item in tool_items],
                "skill_names": [item["name"] for item in skill_items],
                "panel_ids": [item["id"] for item in panels]}
    except Exception:  # noqa: BLE001 - the summary must never break a caller
        return {"tools": 0, "skills": 0, "ui_panels": 0,
                "tool_names": [], "skill_names": [], "panel_ids": []}


def health(state_dir):
    """Honest per-file diagnostics; missing is normal, unreadable is reported."""
    try:
        counts = {"tools": len(tools(state_dir)),
                  "skills": len(skills(state_dir)),
                  "ui_panels": len(ui_panels(state_dir))}
        files = {}
        ok = True
        for kind in _FILES:
            loaded = _load(state_dir, kind)
            files[kind] = {"file": loaded["file"], "status": loaded["status"],
                           "reason": loaded["reason"],
                           "raw_items": loaded["raw_count"],
                           "valid_items": counts[kind],
                           "limit": _CAPS[kind]}
            ok = ok and loaded["status"] in ("missing", "ok")
        base = _state_path(state_dir)
        return {"version": VERSION,
                "state_dir": (str(base) if base is not None else None),
                "ok": ok, "files": files, "summary": summary(state_dir)}
    except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
        return {"version": VERSION, "state_dir": None, "ok": False,
                "error": type(exc).__name__, "files": {},
                "summary": summary(None)}


# ---- mutation plumbing ----------------------------------------------------
def _load_for_write(state_dir, kind, normalizer, id_field):
    """Existing valid entries or an honest refusal. Raises ValueError only."""
    loaded = _load(state_dir, kind)
    filename, _key = _FILES[kind]
    if loaded["status"] == "unreadable":
        raise ValueError(f"extensions/{filename} is unreadable "
                         f"({loaded['reason']}); refusing to overwrite it")
    if loaded["status"] == "missing":
        return []
    if len(loaded["entries"]) != loaded["raw_count"]:
        raise ValueError(f"extensions/{filename} contains non-object entries; "
                         "refusing to overwrite it")
    items, seen = [], set()
    for entry in loaded["entries"]:
        item = normalizer(entry)
        if item is None:
            raise ValueError(f"extensions/{filename} contains an invalid entry; "
                             "refusing to overwrite it")
        identifier = item[id_field]
        if identifier in seen:
            raise ValueError(f"extensions/{filename} repeats {identifier!r}; "
                             "refusing to overwrite it")
        seen.add(identifier)
        items.append(item)
    return items


def _write(state_dir, kind, items):
    """Atomically replace one bounded registry file. Raises ValueError only."""
    filename, key = _FILES[kind]
    base = _extensions_path(state_dir)
    if base is None:
        raise ValueError("invalid state directory")
    encoded = _json_text({"version": VERSION, key: items})
    data = encoded.encode("utf-8")
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"extensions/{filename} would exceed "
                         f"{MAX_JSON_BYTES} bytes")
    try:
        base.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=str(base),
                                             prefix="." + filename + ".",
                                             suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, base / filename)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except OSError as exc:
        raise ValueError(f"cannot write extensions/{filename}: "
                         f"{type(exc).__name__}") from exc


def _upsert(items, item, id_field, cap, label):
    for index, existing in enumerate(items):
        if existing[id_field] == item[id_field]:
            items[index] = item
            return len(items), False
    if len(items) >= cap:
        raise ValueError(f"{label} capacity reached ({cap}); remove one first")
    items.append(item)
    return len(items), True


# ---- tools ---------------------------------------------------------------
def save_tool(state_dir, tool):
    """Validate and save one composed tool declaration (upsert by name)."""
    item = _validate_tool(tool)
    items = _load_for_write(state_dir, "tools", _normalize_tool, "name")
    count, created = _upsert(items, item, "name", MAX_TOOLS, "extension tool")
    _write(state_dir, "tools", items)
    _audit(state_dir, "extension_tool_saved",
           {"name": item["name"], "exposed_as": exposed_name(item["name"]),
            "steps": len(item["steps"]), "created": created, "count": count})
    return {"saved": True, "name": item["name"],
            "exposed_as": exposed_name(item["name"]),
            "count": count, "created": created}


def remove_tool(state_dir, name):
    """Remove one declared tool by name; honest no-op when absent."""
    name = _name(name, "tool name")
    items = _load_for_write(state_dir, "tools", _normalize_tool, "name")
    kept = [item for item in items if item["name"] != name]
    if len(kept) == len(items):
        return {"removed": False, "name": name, "reason": "not found",
                "count": len(items)}
    _write(state_dir, "tools", kept)
    _audit(state_dir, "extension_tool_removed",
           {"name": name, "exposed_as": exposed_name(name), "count": len(kept)})
    return {"removed": True, "name": name, "count": len(kept)}


# ---- skills --------------------------------------------------------------
def save_skill(state_dir, skill):
    """Validate and save one untrusted procedural skill text (upsert by name)."""
    item = _validate_skill(skill)
    items = _load_for_write(state_dir, "skills", _normalize_skill, "name")
    count, created = _upsert(items, item, "name", MAX_SKILLS, "extension skill")
    _write(state_dir, "skills", items)
    _audit(state_dir, "extension_skill_saved",
           {"name": item["name"], "chars": len(item["body"]),
            "created": created, "count": count})
    return {"saved": True, "name": item["name"], "count": count,
            "created": created, "untrusted_procedure": True}


def remove_skill(state_dir, name):
    """Remove one saved skill by name; honest no-op when absent."""
    name = _name(name, "skill name")
    items = _load_for_write(state_dir, "skills", _normalize_skill, "name")
    kept = [item for item in items if item["name"] != name]
    if len(kept) == len(items):
        return {"removed": False, "name": name, "reason": "not found",
                "count": len(items)}
    _write(state_dir, "skills", kept)
    _audit(state_dir, "extension_skill_removed",
           {"name": name, "count": len(kept)})
    return {"removed": True, "name": name, "count": len(kept)}


# ---- UI panels -----------------------------------------------------------
def save_ui_panel(state_dir, panel):
    """Validate and save one read-only dashboard panel declaration."""
    item = _validate_panel(panel)
    items = _load_for_write(state_dir, "ui_panels", _sanitize_panel, "id")
    count, created = _upsert(items, item, "id", MAX_UI_PANELS, "UI panel")
    _write(state_dir, "ui_panels", items)
    _audit(state_dir, "extension_ui_saved",
           {"id": item["id"], "items": len(item["items"]),
            "created": created, "count": count})
    return {"saved": True, "id": item["id"], "count": count,
            "created": created}


def remove_ui_panel(state_dir, panel_id):
    """Remove one dashboard panel by id; honest no-op when absent."""
    panel_id = _name(panel_id, "panel id")
    items = _load_for_write(state_dir, "ui_panels", _sanitize_panel, "id")
    kept = [item for item in items if item["id"] != panel_id]
    if len(kept) == len(items):
        return {"removed": False, "id": panel_id, "reason": "not found",
                "count": len(items)}
    _write(state_dir, "ui_panels", kept)
    _audit(state_dir, "extension_ui_removed",
           {"id": panel_id, "count": len(kept)})
    return {"removed": True, "id": panel_id, "count": len(kept)}


# ---- bounded execution (recipes only: never arbitrary code) --------------
def _bounded_result(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             default=str, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return {"error": "unserializable step result"}
    if len(encoded) <= MAX_RESULT_CHARS:
        return json.loads(encoded)
    return {"truncated": True, "chars": len(encoded),
            "text": encoded[:MAX_RESULT_CHARS]}


def _coerce_arguments(arguments, parameters):
    """Type-check the model's call arguments against the declaration."""
    if not isinstance(arguments, dict):
        arguments = {}
    missing = [name for name in parameters if name not in arguments]
    if missing:
        return None, {"error": "missing required argument(s): "
                               + ", ".join(missing),
                      "missing": missing}
    values = {}
    for name, spec in parameters.items():
        value = arguments[name]
        kind = spec["type"]
        if kind == "string":
            if type(value) is not str:
                return None, {"error": f"argument {name!r} must be a string"}
            if len(value) > MAX_ARGUMENT_TEXT:
                return None, {"error": f"argument {name!r} is too long "
                                        f"(max {MAX_ARGUMENT_TEXT} characters)"}
            values[name] = value
        elif kind == "integer":
            if type(value) is not int:
                return None, {"error": f"argument {name!r} must be an integer"}
            if abs(value) > 10 ** 9:
                return None, {"error": f"argument {name!r} is out of range"}
            values[name] = value
        else:
            if type(value) is not bool:
                return None, {"error": f"argument {name!r} must be a boolean"}
            values[name] = value
    return values, None


def _substitute(value, values):
    if isinstance(value, str):
        def replace(match):
            return str(values.get(match.group(1), ""))
        return TOKEN_RE.sub(replace, value)
    if isinstance(value, dict):
        return {key: _substitute(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, values) for item in value]
    return value


def _resolve_step(step, values):
    resolved = _substitute(step.get("arguments") or {}, values)
    return resolved if isinstance(resolved, dict) else {}


def execute_tool(state_dir, name, arguments, *, memory=None):
    """Run one declared tool's bounded recipe. Never raises; honest errors.

    A step is either an existing gated harness_* call (dispatched through
    execute_harness_tool) or one allowlisted read-only chat command (dispatched
    through handle_command with writes disabled). Steps are re-validated here
    against the live file, so hand-edited state cannot smuggle in a new
    operation.
    """
    try:
        return _execute_tool(state_dir, name, arguments, memory=memory)
    except Exception as exc:  # noqa: BLE001 - the model loop must not crash here
        return {"error": "extension execution failed: "
                         + type(exc).__name__ + ": " + str(exc)[:200]}


def _find_tool(state_dir, name):
    for item in tools(state_dir):
        if item.get("name") == name:
            return item
    return None


def _execute_tool(state_dir, name, arguments, *, memory=None):
    base = _state_path(state_dir)
    if base is None:
        return {"error": "invalid state directory"}
    if type(name) is not str or NAME_RE.match(name) is None:
        return {"error": "invalid extension tool name"}
    tool = _find_tool(base, name)
    if tool is None:
        return {"error": f"unknown extension tool {name!r}",
                "hint": "declare it with harness_tool_define first"}
    values, problem = _coerce_arguments(arguments, tool["parameters"])
    if problem is not None:
        return {"extension_tool": tool["name"], **problem}
    rounds = []
    for step in tool["steps"]:
        op, step_name = step["op"], step["name"]
        resolved = _resolve_step(step, values)
        try:
            if op == "harness":
                kind = (step_name[len("harness_"):]
                        if step_name.startswith("harness_") else "")
                if kind not in _harness_kinds() or kind in META_WRITE_KINDS:
                    result = {"error": f"harness step {step_name!r} is not "
                                       "allowed in a composed tool"}
                else:
                    from .harness_tools import execute_harness_tool
                    result = execute_harness_tool(step_name, resolved,
                                                  state_dir=base,
                                                  memory=memory)
            elif op == "command":
                if step_name not in COMMAND_ALLOWLIST:
                    result = {"error": f"command {step_name!r} is not "
                                       "read-only allowlisted"}
                else:
                    from .commands import handle_command
                    text = step_name
                    if resolved:
                        text += " " + " ".join(str(value)
                                               for value in resolved.values())
                    if len(text) > MAX_COMMAND_CHARS:
                        result = {"error": "composed command is too long"}
                    else:
                        result = handle_command(text, base, memory=memory,
                                                allow_writes=False)
                        if result is None:
                            result = {"error": "command did not run"}
            else:
                result = {"error": f"unknown step op {op!r}"}
        except Exception as exc:  # noqa: BLE001 - one bad step stays contained
            result = {"error": "step failed: " + type(exc).__name__
                              + ": " + str(exc)[:200]}
        rounds.append({"op": op, "name": step_name,
                       "result": _bounded_result(result)})
    return {"extension_tool": tool["name"], "declared_by": "agent",
            "note": RESULT_NOTE, "steps": rounds}
