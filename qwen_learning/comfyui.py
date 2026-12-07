"""ComfyUI bridge and HELIX-native workflow store.

The agent can write, store, inspect and run ComfyUI workflow JSON directly.
HELIX owns the workflow files under <state>/comfyui/workflows/ so a workflow can
be edited/versioned here and submitted to ComfyUI's HTTP API when a server is
configured (HELIX_COMFYUI_URL, default http://127.0.0.1:8188).

Two workflow kinds live in the same store:

* ComfyUI graphs - API-format node dictionaries (class_type/inputs) that are
  POSTed to ComfyUI /prompt. Style presets are ordinary graphs whose nodes may
  carry a bounded _meta.helix_style block (name/target/tags/prompt hints);
  list_workflows surfaces that block so the agent can browse the style library
  with the same tool surface while the graph stays directly runnable.
* Music presets - documents shaped {"helix_music": {...}, "output": {...}} for
  the optional HELIX music service on 127.0.0.1:8189 (MusicGen-small). They are
  validated, stored, listed and submitted through the same functions; submit
  routes them to the music service instead of ComfyUI.

Nothing here fabricates a result: if a server is absent the calls return an
honest unavailable/error payload.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_WORKFLOW_BYTES = 512 * 1024
MUSIC_KEY = "helix_music"
MUSIC_BASE_URL = "http://127.0.0.1:8189"
MUSIC_MODE = {"text2music", "continue"}
STYLE_FIELDS = ("name", "description", "tags", "target", "base_model", "loras",
                "prompt_prefix", "negative_prompt", "params", "notes", "created")


def _base_url(url: str | None = None) -> str:
    import os
    value = (url or os.environ.get("HELIX_COMFYUI_URL") or "http://127.0.0.1:8188").strip()
    return value.rstrip("/")


def _music_base_url(url: str | None = None) -> str:
    # Deliberately not an environment switch: the settings registry
    # (qwen_learning/settings.py) owns every HELIX_* variable and is out of scope
    # for this bridge. The music service port is fixed by its deployment.
    return (url or MUSIC_BASE_URL).rstrip("/")


def _is_music(workflow) -> bool:
    return isinstance(workflow, dict) and MUSIC_KEY in workflow


def _validate_music(preset: dict) -> dict:
    raw = json.dumps(preset, ensure_ascii=False).encode()
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError("music preset exceeds the 512 KiB budget")
    allowed = {MUSIC_KEY, "output"}
    unknown = set(preset) - allowed
    if unknown:
        raise ValueError("music preset has unsupported top-level keys: " + ", ".join(sorted(unknown)))
    spec = preset.get(MUSIC_KEY)
    if not isinstance(spec, dict):
        raise ValueError("helix_music must be an object")
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("helix_music.prompt must be a non-empty string")
    if len(prompt) > 4000:
        raise ValueError("helix_music.prompt is too long (max 4000 characters)")
    mode = spec.get("mode", "text2music")
    if mode not in MUSIC_MODE:
        raise ValueError("helix_music.mode must be text2music or continue")
    if mode == "continue":
        audio = spec.get("input_audio")
        if not isinstance(audio, dict) or not isinstance(audio.get("filename"), str):
            raise ValueError("continue mode needs input_audio.filename")
    duration = spec.get("duration_s", 8.0)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("helix_music.duration_s must be a number")
    if not 0.5 <= float(duration) <= 60.0:
        raise ValueError("helix_music.duration_s must be between 0.5 and 60")
    output = preset.get("output", {})
    if output is not None and not isinstance(output, dict):
        raise ValueError("music preset output must be an object")
    return copy.deepcopy(preset)


def _style_of(workflow: dict) -> dict | None:
    """Return the bounded style metadata embedded in a workflow's nodes."""
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        meta = node.get("_meta")
        if not isinstance(meta, dict):
            continue
        style = meta.get("helix_style")
        if isinstance(style, dict):
            clean = {}
            for key in STYLE_FIELDS:
                value = style.get(key)
                if isinstance(value, (str, int, float, bool)):
                    clean[key] = str(value)[:400] if isinstance(value, str) else value
                elif isinstance(value, list) and len(value) <= 32:
                    clean[key] = [str(item)[:120] for item in value]
                elif isinstance(value, dict):
                    clean[key] = {str(k)[:60]: str(v)[:200] for k, v in list(value.items())[:24]}
            return clean
    return None


def _music_summary(workflow: dict) -> dict:
    spec = workflow.get(MUSIC_KEY) or {}
    summary = {key: spec.get(key) for key in ("model", "mode", "duration_s", "tags")
               if key in spec}
    summary["prompt"] = str(spec.get("prompt", ""))[:200]
    return summary


def status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read(1 << 20))
        result = {"available": True, "url": base, "stats": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        result = {"available": False, "url": base, "error": str(exc)[:200]}
    result["music"] = _music_status(timeout=min(timeout, 10.0))
    return result


def _music_status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _music_base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read(1 << 20))
        return {"available": True, "url": base, "stats": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "url": base, "error": str(exc)[:200]}


def validate_workflow(workflow) -> dict:
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("workflow must be a non-empty JSON object")
    if _is_music(workflow):
        return _validate_music(workflow)
    raw = json.dumps(workflow, ensure_ascii=False).encode()
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError("workflow exceeds the 512 KiB budget")
    for key, node in workflow.items():
        if not isinstance(key, str) or not isinstance(node, dict):
            raise ValueError("workflow nodes must be objects keyed by node id")
        if "class_type" not in node:
            raise ValueError("workflow node " + key[:40] + " lacks class_type")
    return copy.deepcopy(workflow)


def _dir(state_dir: str | Path) -> Path:
    return Path(state_dir) / "comfyui" / "workflows"


def save_workflow(state_dir: str | Path, name: str, workflow) -> dict:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("workflow name must match [a-z0-9][a-z0-9_-]{0,63}")
    payload = validate_workflow(workflow)
    path = _dir(state_dir) / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    result = {"saved": True, "name": name, "path": str(path), "bytes": path.stat().st_size}
    if _is_music(payload):
        result["kind"] = "music"
    else:
        result["kind"] = "workflow"
        style = _style_of(payload)
        if style:
            result["style"] = style
    return result


def list_workflows(state_dir: str | Path) -> dict:
    root = _dir(state_dir)
    rows = []
    styles = []
    for path in sorted(root.glob("*.json")):
        row = {"name": path.stem, "bytes": path.stat().st_size,
               "modified": path.stat().st_mtime}
        try:
            if path.stat().st_size <= MAX_WORKFLOW_BYTES * 2:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    if _is_music(payload):
                        row["kind"] = "music"
                        row["music"] = _music_summary(payload)
                    else:
                        row["kind"] = "workflow"
                        style = _style_of(payload)
                        if style:
                            row["style"] = style
                            styles.append({"name": path.stem, "style": style})
        except (OSError, ValueError):
            row["kind"] = "workflow"
        rows.append(row)
    return {"workflows": rows, "styles": styles}


def load_workflow(state_dir: str | Path, name: str) -> dict:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("invalid workflow name")
    path = _dir(state_dir) / (name + ".json")
    if not path.is_file():
        raise ValueError("workflow not found: " + name)
    return {"name": name, "workflow": json.loads(path.read_text(encoding="utf-8"))}


def submit(workflow, state_dir: str | Path | None = None, base_url: str | None = None,
           timeout: float = 10.0) -> dict:
    payload = validate_workflow(workflow)
    if _is_music(payload):
        return _submit_music(payload, base_url=base_url, timeout=timeout)
    base = _base_url(base_url)
    body = json.dumps({"prompt": payload}).encode()
    request = urllib.request.Request(base + "/prompt", data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 30.0)) as response:
            result = json.loads(response.read(1 << 20))
        return {"submitted": True, "url": base, "result": result,
                "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"submitted": False, "url": base, "error": str(exc)[:200]}


def _submit_music(preset: dict, base_url: str | None = None, timeout: float = 10.0) -> dict:
    base = _music_base_url(base_url)
    body = json.dumps({"prompt": preset}).encode()
    request = urllib.request.Request(base + "/prompt", data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 30.0)) as response:
            result = json.loads(response.read(1 << 20))
        return {"submitted": True, "url": base, "service": "helix-music", "result": result,
                "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"submitted": False, "url": base, "service": "helix-music",
                "error": str(exc)[:200]}


def _query_history(base: str, prompt_id: str, timeout: float) -> dict:
    with urllib.request.urlopen(base + "/history/" + urllib.parse.quote(prompt_id),
                                timeout=min(timeout, 15.0)) as response:
        return json.loads(response.read(4 << 20))


def history(prompt_id: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    if not isinstance(prompt_id, str) or not prompt_id or len(prompt_id) > 128:
        raise ValueError("prompt_id must be a short string")
    base = _base_url(base_url)
    first_error = ""
    try:
        payload = _query_history(base, prompt_id, timeout)
        if payload:
            return {"available": True, "source": "comfyui", "prompt_id": prompt_id,
                    "history": payload}
        first_error = "prompt_id not in ComfyUI history"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        first_error = str(exc)[:200]
    music = _music_base_url(base_url)
    try:
        payload = _query_history(music, prompt_id, timeout)
        if payload:
            return {"available": True, "source": "helix-music", "prompt_id": prompt_id,
                    "history": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    return {"available": False, "prompt_id": prompt_id, "error": first_error}
