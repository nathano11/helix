"""ComfyUI bridge and HELIX-native workflow store.

The agent can write, store, inspect and run ComfyUI workflow JSON directly.
HELIX owns the workflow files under <state>/comfyui/workflows/ so a workflow can
be edited/versioned here and submitted to ComfyUI's HTTP API when a server is
configured (HELIX_COMFYUI_URL, default http://127.0.0.1:8188).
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


def _base_url(url: str | None = None) -> str:
    import os
    value = (url or os.environ.get("HELIX_COMFYUI_URL") or "http://127.0.0.1:8188").strip()
    return value.rstrip("/")


def status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read(1 << 20))
        return {"available": True, "url": base, "stats": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "url": base, "error": str(exc)[:200]}


def validate_workflow(workflow) -> dict:
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("workflow must be a non-empty JSON object")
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
    return {"saved": True, "name": name, "path": str(path), "bytes": path.stat().st_size}


def list_workflows(state_dir: str | Path) -> dict:
    root = _dir(state_dir)
    rows = []
    for path in sorted(root.glob("*.json")):
        rows.append({"name": path.stem, "bytes": path.stat().st_size,
                     "modified": path.stat().st_mtime})
    return {"workflows": rows}


def load_workflow(state_dir: str | Path, name: str) -> dict:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("invalid workflow name")
    path = _dir(state_dir) / (name + ".json")
    if not path.is_file():
        raise ValueError("workflow not found: " + name)
    return {"name": name, "workflow": json.loads(path.read_text(encoding="utf-8"))}


def submit(workflow, state_dir: str | Path | None = None, base_url: str | None = None,
           timeout: float = 10.0) -> dict:
    base = _base_url(base_url)
    payload = validate_workflow(workflow)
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


def history(prompt_id: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    if not isinstance(prompt_id, str) or not prompt_id or len(prompt_id) > 128:
        raise ValueError("prompt_id must be a short string")
    base = _base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/history/" + urllib.parse.quote(prompt_id), timeout=min(timeout, 15.0)) as response:
            payload = json.loads(response.read(4 << 20))
        return {"available": True, "prompt_id": prompt_id, "history": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "prompt_id": prompt_id, "error": str(exc)[:200]}
