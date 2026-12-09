"""Helix Proof-Gate: structural regression immunity & mandatory negative-mutation gates.

Makes Wave 1 & Wave 2 regressions structurally impossible in CI by verifying both the live
contracts AND mandatory negative mutations proving every gate fails on injected defects:

  1. Declarative boundary contract verifier (`verify_boundary_contract`):
     Parses `qwen_learning/ui.html` (`OMNI_DEFAULTS`, `buildOmniPayload`, `SETTINGS`,
     `SETTINGS_MANAGED`), `qwen_learning/service.py` AST allowlists, `qwen_learning/settings.py`
     registry, and `qwen_learning/omni_media_heads.py` bounds to prove UI defaults can NEVER
     silently clamp uncapped server `chat_max_tokens=0` (Regression A immunity) and that UI
     settings keys stay strictly synchronized with the server registry.
  2. Subprocess zero-`torch` hot-path gate (`verify_zero_torch_hot_path`):
     Spawns a fresh Python interpreter, imports light chat modules (`settings`,
     `omni_media_heads`, `service`, `proof_gate`), executes `ServiceApp` `/api/chat-stream`
     and `/api/chat` with `omni_controls` (even when planner artifacts exist on disk), and
     proves `"torch"` never enters `sys.modules`.
  3. 6-turn KV prefix-invariance gate (`verify_six_turn_prefix_invariance`):
     Runs a real 6-turn conversation through `ServiceApp` under BOTH `omni_planner=False`
     (default off) and `omni_planner=True` (explicit opt-in), proving byte-identical
     `messages[0]` and prior turns across all 5 follow-ups (0/5 prefix breaks), suffix-only
     `[HELIX-PLANNER]` placement, uncapped `max_tokens`, and zero `/api/chat` temperature drift
     (Regression B immunity).
  4. Rollback-safe settings negative-mutation gate (`verify_settings_rollback_safety`):
     Proves `settings._load_for_write` preserves valid scalar unknown keys across `set`/`toggle`/
     `reset` while strictly refusing malformed/non-scalar/NaN/NUL/oversized unknown entries,
     secrets, invalid values for known settings, and unreadable/corrupt files byte-for-byte.
  5. Mandatory negative-mutation gates (`verify_delta_gate_negative_mutations` &
     `verify_checkpoint_gate_negative_mutations`):
     Proves `delta_gate.py` and `scripts/verify_spark_omni_checkpoint.py` reject every tampered,
     missing, non-portable, unverified-quantized, or `frozen_eval`-leaked input.

This module uses pure stdlib at top level (zero `torch` import on import).
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PROOF_GATE_SCHEMA = "helix.proof_gate.v1"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENV_PREFIX = "HELIX" + "_"

_CRITICAL_UI_SETTINGS = (
    "chat_max_tokens",
    "chat_temperature",
    "chat_tools",
    "omni_chat",
    "omni_planner",
    "omni_gateway_url",
)

_SIX_TURN_PROMPTS = (
    "Hello, introduce yourself briefly.",
    "Factor a 200-bit semiprime using gnfs_tip.",
    "Now write a Python unit test for primality.",
    "Draw a 1024px neon prism.",
    "Compose 112 BPM ambient music.",
    "Summarize everything we just discussed.",
)


def _resolve_repo_root(repo_root: str | Path | None = None) -> Path:
    return Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Declarative Boundary Contract Verifier (Kills Regression A)
# ---------------------------------------------------------------------------
def _extract_balanced_block(
    text: str,
    open_index: int,
    open_ch: str = "{",
    close_ch: str = "}",
) -> str:
    """Extract a balanced delimited JS block starting at `open_index`, skipping strings/comments."""
    if open_index < 0 or open_index >= len(text) or text[open_index] != open_ch:
        raise ValueError(f"Expected {open_ch!r} at offset {open_index}")
    depth = 0
    i = open_index
    n = len(text)
    in_str: str | None = None
    in_line_comment = False
    in_block_comment = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_index : i + 1]
        i += 1
    raise ValueError(f"Unterminated {open_ch}{close_ch} block starting at offset {open_index}")


def _strip_js_comments(block: str) -> str:
    """Remove JS // and /* */ comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(block)
    in_str: str | None = None
    while i < n:
        ch = block[i]
        nxt = block[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and block[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (block[i] == "*" and block[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ("'", '"'):
            in_str = ch
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_js_entries(inner: str) -> list[str]:
    """Split comma-separated entries at brace/bracket/paren depth 0."""
    entries: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str: str | None = None
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if in_str is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(inner[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
            buf.append(ch)
        elif ch in "{[(":
            depth += 1
            buf.append(ch)
        elif ch in "}])":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                entries.append(part)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        entries.append(tail)
    return entries


def _parse_js_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "true":
        return True
    if text == "false":
        return False
    if text in ("null", "undefined"):
        return None
    if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
        return ast.literal_eval(text)
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", text):
        return float(text)
    raise ValueError(f"Unsupported JS literal value: {text!r}")


def _parse_flat_js_object(block: str) -> dict[str, Any]:
    cleaned = _strip_js_comments(block).strip()
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        raise ValueError("Expected JS object literal")
    result: dict[str, Any] = {}
    for entry in _split_top_level_js_entries(cleaned[1:-1]):
        if ":" not in entry:
            raise ValueError(f"Invalid JS object entry: {entry!r}")
        raw_key, raw_val = entry.split(":", 1)
        key = raw_key.strip()
        if (key.startswith("'") and key.endswith("'")) or (key.startswith('"') and key.endswith('"')):
            key = str(ast.literal_eval(key))
        result[key] = _parse_js_scalar(raw_val)
    return result


def _parse_top_level_js_object_keys(block: str) -> list[str]:
    cleaned = _strip_js_comments(block).strip()
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        raise ValueError("Expected JS object literal")
    keys: list[str] = []
    for entry in _split_top_level_js_entries(cleaned[1:-1]):
        if ":" not in entry:
            continue
        raw_key = entry.split(":", 1)[0].strip()
        if (raw_key.startswith("'") and raw_key.endswith("'")) or (raw_key.startswith('"') and raw_key.endswith('"')):
            raw_key = str(ast.literal_eval(raw_key))
        if raw_key:
            keys.append(raw_key)
    return keys


def _probe_build_omni_payload_via_node(
    defaults_block: str,
    build_fn_block: str,
) -> dict[str, Any] | None:
    """Execute ui.html's real `OMNI_DEFAULTS` + `buildOmniPayload()` under Node when available."""
    node = shutil.which("node")
    if not node:
        return None
    script = (
        f"const OMNI_DEFAULTS = {defaults_block};\n"
        "let prefs = { temperature: '', omniControls: '' };\n"
        "const wantsThinking = () => true;\n"
        "function readOmniPrefs() {\n"
        "  let saved = {};\n"
        "  try { if (prefs.omniControls) saved = JSON.parse(prefs.omniControls) || {}; } catch { saved = {}; }\n"
        "  return Object.assign({}, OMNI_DEFAULTS, saved && typeof saved === 'object' ? saved : {});\n"
        "}\n"
        f"{build_fn_block}\n"
        "const out = {};\n"
        "prefs.omniControls = ''; out.default_payload = buildOmniPayload();\n"
        "prefs.omniControls = JSON.stringify({ text_max_tokens: '' }); out.empty_payload = buildOmniPayload();\n"
        "prefs.omniControls = JSON.stringify({ text_max_tokens: 0 }); out.zero_payload = buildOmniPayload();\n"
        "prefs.omniControls = JSON.stringify({ text_max_tokens: 4096 }); out.explicit_payload = buildOmniPayload();\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "node failed").strip()[:300]}
    return json.loads(proc.stdout)


def extract_ui_boundary_manifest(ui_html_text: str) -> dict[str, Any]:
    """Extract declarative UI contract objects (`OMNI_DEFAULTS`, `SETTINGS`, `SETTINGS_MANAGED`, `buildOmniPayload`)."""
    m_def = re.search(r"const\s+OMNI_DEFAULTS\s*=\s*\{", ui_html_text)
    if m_def is None:
        raise ValueError("ui.html missing `const OMNI_DEFAULTS = { ... }`")
    defaults_block = _extract_balanced_block(ui_html_text, m_def.end() - 1, "{", "}")
    omni_defaults = _parse_flat_js_object(defaults_block)

    m_fn = re.search(r"function\s+buildOmniPayload\s*\(\s*\)\s*\{", ui_html_text)
    if m_fn is None:
        raise ValueError("ui.html missing `function buildOmniPayload()`")
    build_body = _extract_balanced_block(ui_html_text, m_fn.end() - 1, "{", "}")
    build_fn_block = ui_html_text[m_fn.start() : m_fn.end() - 1] + build_body

    m_set = re.search(r"const\s+SETTINGS\s*=\s*\{", ui_html_text)
    if m_set is None:
        raise ValueError("ui.html missing `const SETTINGS = { ... }`")
    settings_block = _extract_balanced_block(ui_html_text, m_set.end() - 1, "{", "}")
    ui_settings_keys = _parse_top_level_js_object_keys(settings_block)

    m_mgr = re.search(r"const\s+SETTINGS_MANAGED\s*=\s*new\s+Set\s*\(\s*\[", ui_html_text)
    managed_keys: list[str] = []
    if m_mgr is not None:
        arr_block = _extract_balanced_block(ui_html_text, m_mgr.end() - 1, "[", "]")
        managed_keys = [str(ast.literal_eval(tok)) for tok in re.findall(r"'[^']*'|\"[^\"]*\"", arr_block)]

    node_probe = _probe_build_omni_payload_via_node(defaults_block, build_fn_block)
    return {
        "omni_defaults": omni_defaults,
        "ui_settings_keys": ui_settings_keys,
        "ui_managed_keys": managed_keys,
        "build_omni_payload_source": build_fn_block,
        "node_probe": node_probe,
    }


def extract_service_allowlists(service_py_text: str) -> dict[str, set[str]]:
    """Extract the literal POST endpoint field allowlists from `qwen_learning/service.py` via Python AST."""
    tree = ast.parse(service_py_text)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "allowed" for t in node.targets):
            continue
        dict_node = node.value
        if isinstance(dict_node, ast.Subscript):
            dict_node = dict_node.value
        if not isinstance(dict_node, ast.Dict):
            continue
        allowlists: dict[str, set[str]] = {}
        for k_node, v_node in zip(dict_node.keys, dict_node.values):
            if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and k_node.value.startswith("/api/")):
                continue
            fields: set[str] = set()
            if isinstance(v_node, ast.Set):
                for elt in v_node.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        fields.add(elt.value)
            elif (
                isinstance(v_node, ast.Call)
                and isinstance(v_node.func, ast.Name)
                and v_node.func.id == "set"
                and not v_node.args
            ):
                fields = set()
            allowlists[k_node.value] = fields
        if "/api/chat" in allowlists and "/api/chat-stream" in allowlists:
            return allowlists
    raise ValueError("service.py missing literal `/api/chat` & `/api/chat-stream` allowlist dictionary")


def verify_boundary_contract(
    *,
    repo_root: str | Path | None = None,
    ui_html_text: str | None = None,
    service_py_text: str | None = None,
) -> dict[str, Any]:
    """Verify UI defaults, service allowlists, `OmniGenerationControls`, and `settings.py` stay aligned."""
    from dataclasses import fields as dc_fields

    from . import settings
    from .omni_media_heads import OMNI_CONTROL_BOUNDS, OmniGenerationControls
    from .service import ServiceApp

    root = _resolve_repo_root(repo_root)
    ui_text = (
        ui_html_text
        if ui_html_text is not None
        else (root / "qwen_learning" / "ui.html").read_text(encoding="utf-8")
    )
    svc_text = (
        service_py_text
        if service_py_text is not None
        else (root / "qwen_learning" / "service.py").read_text(encoding="utf-8")
    )

    errors: list[str] = []
    checks: list[str] = []

    # 1. Registry baseline defaults (uncapped chat + default-off planner)
    by_name = {entry["name"]: entry for entry in settings.REGISTRY}
    chat_max_entry = by_name.get("chat_max_tokens")
    if chat_max_entry is None or chat_max_entry["default"] != 0:
        errors.append("settings_chat_max_tokens_default_not_uncapped_zero")
    else:
        checks.append("settings.chat_max_tokens default == 0 (uncapped)")

    planner_entry = by_name.get("omni_planner")
    if (
        planner_entry is None
        or planner_entry["env"] != "HELIX_OMNI_PLANNER"
        or planner_entry["kind"] != "bool"
        or planner_entry["default"] is not False
        or not planner_entry["persistable"]
    ):
        errors.append("settings_omni_planner_registration_invalid")
    else:
        checks.append("settings.omni_planner registered (bool, default=False, persistable=True)")

    # 2. Extract UI boundary manifest
    manifest = extract_ui_boundary_manifest(ui_text)
    omni_defaults = manifest["omni_defaults"]
    build_src = manifest["build_omni_payload_source"]
    node_probe = manifest["node_probe"]

    # Anti-Regression-A: UI default text_max_tokens MUST NOT be a positive integer!
    default_max = omni_defaults.get("text_max_tokens")
    if default_max not in ("", None):
        errors.append(f"regression_a_ui_default_clamps_max_tokens:{default_max!r}")
    else:
        checks.append("ui.html OMNI_DEFAULTS.text_max_tokens is unset ('')")

    if "delete out.text_max_tokens" not in build_src:
        errors.append("regression_a_build_omni_payload_missing_unset_delete_guard")
    else:
        checks.append("ui.html buildOmniPayload() omits unset/non-positive text_max_tokens")

    if isinstance(node_probe, dict):
        if "error" in node_probe:
            errors.append(f"ui_node_probe_failed:{node_probe['error']}")
        else:
            for case_name in ("default_payload", "empty_payload", "zero_payload"):
                if "text_max_tokens" in (node_probe.get(case_name) or {}):
                    errors.append(f"regression_a_node_{case_name}_sent_text_max_tokens")
            if (node_probe.get("explicit_payload") or {}).get("text_max_tokens") != 4096:
                errors.append("ui_node_explicit_text_max_tokens_not_forwarded")
            else:
                checks.append("node buildOmniPayload() omits default/empty/0 and forwards explicit 4096")

    # Every Omni default key (except UI-only spark_profile) must exist on OmniGenerationControls and respect bounds
    dc_field_names = {f.name for f in dc_fields(OmniGenerationControls)}
    for k, v in omni_defaults.items():
        if k == "spark_profile":
            continue
        if k not in dc_field_names:
            errors.append(f"ui_omni_default_unknown_field:{k}")
            continue
        if k in OMNI_CONTROL_BOUNDS and v not in ("", None):
            low, high = OMNI_CONTROL_BOUNDS[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (low <= v <= high):
                errors.append(f"ui_omni_default_out_of_bounds:{k}={v!r}")
    checks.append("ui.html OMNI_DEFAULTS keys match OmniGenerationControls schema & bounds")

    # 3. UI SETTINGS + SETTINGS_MANAGED must match settings.py REGISTRY (no dangling keys, no secrets in UI SETTINGS)
    for key in manifest["ui_settings_keys"]:
        entry = by_name.get(key)
        if entry is None:
            errors.append(f"ui_settings_unknown_registry_key:{key}")
        elif entry["scope"] == "secret" or not entry["persistable"]:
            errors.append(f"ui_settings_exposes_non_persistable_secret:{key}")
    for key in manifest["ui_managed_keys"]:
        if key not in by_name:
            errors.append(f"ui_settings_managed_unknown_registry_key:{key}")
    ui_settings_set = set(manifest["ui_settings_keys"])
    for required_key in _CRITICAL_UI_SETTINGS:
        if required_key not in ui_settings_set:
            errors.append(f"ui_settings_missing_critical_key:{required_key}")
    checks.append(f"ui.html SETTINGS ({len(manifest['ui_settings_keys'])} keys) aligned with settings.REGISTRY")

    # 4. Service allowlists AST check
    allowlists = extract_service_allowlists(svc_text)
    for route, req_fields in (
        ("/api/chat", {"messages", "omni_controls", "web_search", "temperature"}),
        ("/api/chat-stream", {"messages", "omni_controls", "thinking", "tools", "web_search"}),
        ("/api/omni/chat", {"messages", "omni_controls", "web_search", "stream"}),
        ("/api/settings", {"op", "name", "value"}),
    ):
        actual_fields = allowlists.get(route)
        if actual_fields is None:
            errors.append(f"service_allowlist_missing_route:{route}")
        else:
            missing = sorted(req_fields - actual_fields)
            if missing:
                errors.append(f"service_allowlist_{route}_missing_fields:{','.join(missing)}")
    checks.append("service.py AST allowlists include omni_controls & web_search on all chat routes")

    # 5. Live ServiceApp._explicit_positive_max_tokens & _chat_plan uncapped check
    parsed_default = OmniGenerationControls.from_dict({})
    for bad_val in (None, "", "   ", 0, -10, False, True, "not-a-num"):
        got = ServiceApp._explicit_positive_max_tokens({"text_max_tokens": bad_val}, parsed_default)
        if got is not None:
            errors.append(f"service_explicit_max_tokens_clamped_on:{bad_val!r}->{got!r}")
    if ServiceApp._explicit_positive_max_tokens({}, parsed_default) is not None:
        errors.append("service_explicit_max_tokens_clamped_when_omitted")
    parsed_4096 = OmniGenerationControls.from_dict({"text_max_tokens": 4096})
    if ServiceApp._explicit_positive_max_tokens({"text_max_tokens": 4096}, parsed_4096) != 4096:
        errors.append("service_explicit_max_tokens_did_not_honor_4096")

    # Live _chat_plan against a clean temp state dir with default OMNI_DEFAULTS payload
    with tempfile.TemporaryDirectory() as td:
        state_p = Path(td) / "state"
        state_p.mkdir()
        app = ServiceApp(SimpleNamespace(state_dir=state_p, client=SimpleNamespace(model="stub", base_url="http://127.0.0.1:8091")), token="pg-tok")
        base_oc = {k: v for k, v in omni_defaults.items() if k not in ("spark_profile", "image_seed", "text_max_tokens")}
        for oc_case in (
            dict(base_oc),
            {**base_oc, "text_max_tokens": ""},
            {**base_oc, "text_max_tokens": 0},
        ):
            plan = app._chat_plan(
                {"name": "alice", "role": "operator"},
                [{"role": "user", "content": "Explain deeply"}],
                True,
                True,
                omni_controls=oc_case,
            )
            if plan.get("max_output") is not None:
                errors.append(f"service_chat_plan_unexpected_cap:{plan.get('max_output')!r}")
        explicit_plan = app._chat_plan(
            {"name": "alice", "role": "operator"},
            [{"role": "user", "content": "Short"}],
            True,
            True,
            omni_controls={**base_oc, "text_max_tokens": 4096},
        )
        if explicit_plan.get("max_output") != 4096:
            errors.append(f"service_chat_plan_failed_explicit_cap:{explicit_plan.get('max_output')!r}")
    checks.append("ServiceApp._chat_plan stays uncapped (None) for default/empty/0 and honors explicit 4096")

    return {
        "gate": "boundary_contract",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "summary": {
            "ui_omni_default_keys": len(omni_defaults),
            "ui_settings_keys": len(manifest["ui_settings_keys"]),
            "registry_entries": len(settings.REGISTRY),
            "service_routes_checked": 4,
            "node_verified": isinstance(node_probe, dict) and "error" not in node_probe,
        },
    }


# ---------------------------------------------------------------------------
# 2. Subprocess Zero-`torch` Hot-Path Gate
# ---------------------------------------------------------------------------
_DEFAULT_ZERO_TORCH_PROBE = r"""
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

from qwen_learning import omni_media_heads, proof_gate, service, settings

oc = omni_media_heads.OmniGenerationControls.from_dict({
    "text_top_p": 0.95,
    "text_min_p": 0.05,
    "use_planner_controls": True,
    "prefer_native_media": True,
})
_ = oc.to_dict()

class _StubClient:
    model = "zero-torch-stub"
    base_url = "http://127.0.0.1:8091"
    def chat(self, messages, **kwargs):
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"completion_tokens": 1}}
    def chat_stream(self, messages, **kwargs):
        yield {"delta": "ok", "finish_reason": "stop", "usage": {"completion_tokens": 1}, "stream_used": True}

with tempfile.TemporaryDirectory() as td:
    st = Path(td)
    (st / "spark-omni").mkdir()
    (st / "spark-omni" / "fast_memory.json").write_text('{"entries":[]}', encoding="utf-8")
    (st / "surgeons").mkdir()
    app = service.ServiceApp(SimpleNamespace(state_dir=st, client=_StubClient()), token="zt-tok")
    hdrs = {"x-qwen-token": "zt-tok", "host": "127.0.0.1:8092", "content-type": "application/json"}
    feats = app._chat_features()
    code_s, _ct, it = app.handle(
        "POST", "/api/chat-stream", hdrs,
        json.dumps({"messages": [{"role": "user", "content": "hello"}], "omni_controls": {"text_top_p": 0.95, "use_planner_controls": True}}).encode(),
    )
    stream_out = it.decode("utf-8", errors="replace") if isinstance(it, (bytes, bytearray)) else "".join(it)
    code_c, _ct2, raw_c = app.handle(
        "POST", "/api/chat", hdrs,
        json.dumps({"messages": [{"role": "user", "content": "hello"}], "omni_controls": {"text_top_p": 0.95, "use_planner_controls": True}}).encode(),
    )
    loaded = [m for m in json.loads(sys.argv[1]) if m in sys.modules]
    print(json.dumps({
        "stream_code": code_s,
        "stream_nonempty": bool(stream_out),
        "chat_code": code_c,
        "omni_planner_default": feats.get("omni_planner"),
        "forbidden_loaded": loaded,
    }))
"""


def verify_zero_torch_hot_path(
    *,
    repo_root: str | Path | None = None,
    extra_pythonpath: str | Path | None = None,
    probe_script_override: str | None = None,
    forbidden_modules: tuple[str, ...] = ("torch",),
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Prove in a fresh Python subprocess that light chat hot paths never import `torch`."""
    root = _resolve_repo_root(repo_root)
    env = dict(os.environ)
    env.pop("HELIX_OMNI_PLANNER", None)
    env.pop("HELIX_OMNI_CHAT", None)
    py_paths: list[str] = []
    if extra_pythonpath is not None:
        py_paths.append(str(Path(extra_pythonpath).resolve()))
    py_paths.append(str(root))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    script = probe_script_override if probe_script_override is not None else _DEFAULT_ZERO_TORCH_PROBE
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, json.dumps(list(forbidden_modules))],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    errors: list[str] = []
    checks: list[str] = []
    payload: dict[str, Any] = {}
    if proc.returncode != 0:
        errors.append(f"subprocess_exited_{proc.returncode}:{(proc.stderr or proc.stdout).strip()[:300]}")
    else:
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        try:
            payload = json.loads(lines[-1]) if lines else {}
        except Exception as exc:  # noqa: BLE001
            errors.append(f"subprocess_invalid_json:{exc}")
        else:
            loaded = list(payload.get("forbidden_loaded") or [])
            if loaded:
                errors.append(f"forbidden_modules_imported:{','.join(loaded)}")
            else:
                checks.append(f"fresh subprocess hot-path imported zero of {list(forbidden_modules)}")
            if probe_script_override is None:
                if payload.get("stream_code") != 200 or not payload.get("stream_nonempty"):
                    errors.append(f"chat_stream_failed:{payload.get('stream_code')}")
                if payload.get("chat_code") != 200:
                    errors.append(f"chat_failed:{payload.get('chat_code')}")
                if payload.get("omni_planner_default") is not False:
                    errors.append(f"omni_planner_default_not_false:{payload.get('omni_planner_default')}")
                if not errors:
                    checks.append("POST /api/chat-stream & POST /api/chat with omni_controls succeeded with zero torch")

    return {
        "gate": "zero_torch_hot_path",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "probe": payload,
    }


# ---------------------------------------------------------------------------
# 3. 6-Turn KV Prefix-Invariance Gate (Kills Regression B)
# ---------------------------------------------------------------------------
def _strip_trailing_planner_note(msg: dict[str, Any], planner_marker: str) -> dict[str, Any]:
    """Return a copy of `msg` with a trailing suffix `\\n\\n[HELIX-PLANNER] ...` removed if present."""
    content = msg.get("content")
    if isinstance(content, str):
        needle = "\n\n" + planner_marker
        pos = content.find(needle)
        if pos != -1:
            return {**msg, "content": content[:pos]}
    return msg


def check_conversation_prefix_invariance(
    sent_turns: list[list[dict[str, Any]]],
    *,
    expect_planner_note: bool | None = None,
    planner_marker: str = "[HELIX-PLANNER]",
) -> dict[str, Any]:
    """Verify byte-exact KV prompt prefix invariance across a multi-turn conversation trace."""
    errors: list[str] = []
    if len(sent_turns) < 2:
        return {
            "ok": False,
            "turns": len(sent_turns),
            "prefix_breaks": 0,
            "system_breaks": 0,
            "errors": ["need_at_least_two_turns"],
        }

    system_breaks = 0
    prefix_breaks = 0
    planner_note_turns = 0

    first_sys = _canonical_json_bytes(sent_turns[0][0]) if sent_turns[0] else b""
    for idx, msgs in enumerate(sent_turns):
        if not msgs:
            errors.append(f"turn_{idx + 1}_empty_messages")
            continue
        sys_bytes = _canonical_json_bytes(msgs[0])
        if idx > 0 and sys_bytes != first_sys:
            system_breaks += 1
            errors.append(f"turn_{idx + 1}_system_prompt_mutated")
        if planner_marker in str(msgs[0].get("content", "")):
            errors.append(f"turn_{idx + 1}_planner_note_in_system_prompt")
        for hist_i, hist_msg in enumerate(msgs[1:-1], start=1):
            if planner_marker in str(hist_msg.get("content", "")):
                errors.append(f"turn_{idx + 1}_planner_note_in_prior_turn_{hist_i}")
        has_suffix_note = planner_marker in str(msgs[-1].get("content", ""))
        if has_suffix_note:
            planner_note_turns += 1
        if expect_planner_note is False and has_suffix_note:
            errors.append(f"turn_{idx + 1}_unexpected_planner_note_when_disabled")
        if expect_planner_note is True and not has_suffix_note:
            errors.append(f"turn_{idx + 1}_missing_expected_suffix_planner_note")

        if idx > 0:
            prev_msgs = sent_turns[idx - 1]
            prev_prefix = prev_msgs[:-1]
            curr_prefix = msgs[: len(prev_prefix)]
            broke = _canonical_json_bytes(curr_prefix) != _canonical_json_bytes(prev_prefix)
            # Also verify the immediately preceding user turn (now part of history) was never tampered with!
            if not broke and len(msgs) >= len(prev_msgs) and prev_msgs:
                expected_prev_last = (
                    prev_msgs[-1]
                    if expect_planner_note is False
                    else _strip_trailing_planner_note(prev_msgs[-1], planner_marker)
                )
                actual_prev_last = msgs[len(prev_msgs) - 1]
                if _canonical_json_bytes(actual_prev_last) != _canonical_json_bytes(expected_prev_last):
                    broke = True
            if broke:
                prefix_breaks += 1
                errors.append(f"turn_{idx + 1}_prefix_broke_against_turn_{idx}")

    return {
        "ok": len(errors) == 0,
        "turns": len(sent_turns),
        "follow_ups": len(sent_turns) - 1,
        "system_breaks": system_breaks,
        "prefix_breaks": prefix_breaks,
        "planner_note_turns": planner_note_turns,
        "errors": errors,
    }


def verify_six_turn_prefix_invariance(
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run a 6-turn chat through real `ServiceApp` under BOTH `omni_planner=False` and `omni_planner=True`."""
    _ = _resolve_repo_root(repo_root)
    from . import settings, sieve_surgeon_bridge
    from .omni_harness import OmniHarnessOrchestrator
    from .service import ServiceApp

    class _SpyClient:
        model = "proof-gate-llm"
        base_url = "http://127.0.0.1:8091"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def chat(self, messages, **kwargs):
            self.calls.append({"kind": "chat", "messages": copy.deepcopy(messages), "kwargs": dict(kwargs)})
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"completion_tokens": 2}}

        def chat_stream(self, messages, **kwargs):
            self.calls.append({"kind": "stream", "messages": copy.deepcopy(messages), "kwargs": dict(kwargs)})
            yield {"delta": "ok", "finish_reason": "stop", "usage": {"completion_tokens": 2}, "stream_used": True}

    errors: list[str] = []
    checks: list[str] = []
    mode_reports: dict[str, Any] = {}

    old_env = os.environ.get("HELIX_OMNI_PLANNER")
    old_reimann = os.environ.get("HELIX_REIMANN_ROOT")
    old_cache = dict(sieve_surgeon_bridge._SURGEON_CACHE)
    try:
        os.environ.pop("HELIX_OMNI_PLANNER", None)
        with tempfile.TemporaryDirectory() as td:
            state_p = Path(td)
            # Keep proof-gate isolated from external provider Rust builds (same abstain path as Spark)
            os.environ["HELIX_REIMANN_ROOT"] = str(state_p / "_isolated_no_provider")
            sieve_surgeon_bridge._SURGEON_CACHE.update(
                loaded=False, module=None, gnfs=None, surgeon=None, error=None
            )
            # Populate EVERY planner trigger artifact on disk so omni_planner=False is genuinely tested!
            orch = OmniHarnessOrchestrator(state_p)
            orch.fast_memory.remember("gnfs_tip", "Use Kleinjung degree-3 polynomial")
            (state_p / "surgeons").mkdir(exist_ok=True)
            (state_p / "qwen4-router-surgeon").mkdir(exist_ok=True)

            client = _SpyClient()
            app = ServiceApp(SimpleNamespace(state_dir=state_p, client=client), token="pg-kv-tok")
            hdrs = {"x-qwen-token": "pg-kv-tok", "host": "127.0.0.1:8092", "content-type": "application/json"}
            remote_id = f"proof-gate-{time.monotonic_ns()}"

            for mode_name, planner_on in (("omni_planner_off", False), ("omni_planner_on", True)):
                if planner_on:
                    settings.set("omni_planner", True, state_p)
                else:
                    settings.reset("omni_planner", state_p)
                    os.environ.pop("HELIX_OMNI_PLANNER", None)

                feats = app._chat_features()
                if feats.get("omni_planner") is not planner_on:
                    errors.append(f"{mode_name}_feature_flag_mismatch:{feats.get('omni_planner')}")

                history: list[dict[str, Any]] = []
                sent_turns: list[list[dict[str, Any]]] = []
                for prompt_t in _SIX_TURN_PROMPTS:
                    history.append({"role": "user", "content": prompt_t})
                    code, _ct, it = app.handle(
                        "POST",
                        "/api/chat-stream",
                        hdrs,
                        json.dumps({
                            "messages": list(history),
                            "omni_controls": {"text_top_p": 0.95, "use_planner_controls": True},
                        }).encode("utf-8"),
                        remote=remote_id,
                    )
                    body_out = it.decode("utf-8", errors="replace") if isinstance(it, (bytes, bytearray)) else "".join(it)
                    if code != 200 or not body_out:
                        errors.append(f"{mode_name}_stream_http_{code}")
                        break
                    last_call = client.calls[-1]
                    sent_turns.append(last_call["messages"])
                    if last_call["kwargs"].get("max_output") is not None or last_call["kwargs"].get("max_tokens") is not None:
                        errors.append(f"{mode_name}_unexpected_max_tokens:{last_call['kwargs']}")
                    history.append({"role": "assistant", "content": "ok"})

                inv = check_conversation_prefix_invariance(
                    sent_turns,
                    expect_planner_note=planner_on,
                )
                mode_reports[mode_name] = inv
                if not inv["ok"]:
                    errors.extend([f"{mode_name}:{e}" for e in inv["errors"]])
                else:
                    checks.append(
                        f"{mode_name}: 6/6 turns verified (0/{inv['follow_ups']} prefix breaks, "
                        f"planner_notes={inv['planner_note_turns']}/6)"
                    )

                # Plain /api/chat must NEVER drift temperature when caller omits temperature!
                code_c, _ct_c, _raw_c = app.handle(
                    "POST",
                    "/api/chat",
                    hdrs,
                    json.dumps({
                        "messages": [{"role": "user", "content": "Factor a 200-bit semiprime using gnfs_tip."}],
                        "omni_controls": {"use_planner_controls": True},
                    }).encode("utf-8"),
                    remote=remote_id,
                )
                if code_c != 200:
                    errors.append(f"{mode_name}_plain_chat_http_{code_c}")
                elif "temperature" in client.calls[-1]["kwargs"]:
                    errors.append(f"{mode_name}_plain_chat_temperature_drifted:{client.calls[-1]['kwargs']['temperature']}")
                else:
                    checks.append(f"{mode_name}: /api/chat preserves caller temperature (zero drift)")

            # Bonus: web_search toggle must never mutate messages[0] system prompt
            settings.reset("omni_planner", state_p)
            os.environ.pop("HELIX_OMNI_PLANNER", None)
            sys_by_web: dict[bool, bytes] = {}
            for ws_val in (True, False):
                code_w, _ct_w, it_w = app.handle(
                    "POST",
                    "/api/chat-stream",
                    hdrs,
                    json.dumps({"messages": [{"role": "user", "content": "hello"}], "tools": True, "web_search": ws_val}).encode("utf-8"),
                    remote=remote_id,
                )
                _ = it_w.decode("utf-8", errors="replace") if isinstance(it_w, (bytes, bytearray)) else "".join(it_w)
                if code_w != 200:
                    errors.append(f"web_search_{ws_val}_http_{code_w}")
                else:
                    sys_by_web[ws_val] = _canonical_json_bytes(client.calls[-1]["messages"][0])
            if True in sys_by_web and False in sys_by_web and sys_by_web[True] != sys_by_web[False]:
                errors.append("web_search_toggle_mutated_system_prompt")
            elif True in sys_by_web and False in sys_by_web:
                checks.append("web_search=True/False keeps messages[0] byte-identical")
    finally:
        sieve_surgeon_bridge._SURGEON_CACHE.clear()
        sieve_surgeon_bridge._SURGEON_CACHE.update(old_cache)
        if old_reimann is None:
            os.environ.pop("HELIX_REIMANN_ROOT", None)
        else:
            os.environ["HELIX_REIMANN_ROOT"] = old_reimann
        if old_env is None:
            os.environ.pop("HELIX_OMNI_PLANNER", None)
        else:
            os.environ["HELIX_OMNI_PLANNER"] = old_env

    return {
        "gate": "six_turn_prefix_invariance",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "modes": mode_reports,
    }


# ---------------------------------------------------------------------------
# 4. Settings Rollback-Safety & Negative-Mutation Gate
# ---------------------------------------------------------------------------
def verify_settings_rollback_safety() -> dict[str, Any]:
    """Prove `settings._load_for_write` preserves valid unknown scalars and refuses all invalid/secret writes."""
    from . import settings

    errors: list[str] = []
    checks: list[str] = []
    saved_env = {k: v for k, v in os.environ.items() if k.startswith(_ENV_PREFIX)}
    try:
        for k in list(saved_env):
            os.environ.pop(k, None)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sf = root / settings.SETTINGS_FILE

            # Positive half: carry valid future scalar unknown keys across set / toggle / reset
            future = {
                "future_flag": True,
                "future_limit": 128,
                "future_ratio": 0.75,
                "future_mode": "wave3",
            }
            sf.write_text(
                json.dumps({"version": settings.VERSION, "overrides": {"company_mode": False, **future}}),
                encoding="utf-8",
            )
            settings.set("autonomy_cycles", 5, root)
            disk_after_set = json.loads(sf.read_text(encoding="utf-8"))["overrides"]
            if disk_after_set != {"autonomy_cycles": 5, "company_mode": False, **future}:
                errors.append(f"rollback_set_dropped_unknown_keys:{disk_after_set!r}")

            settings.toggle("company_mode", root)
            disk_after_toggle = json.loads(sf.read_text(encoding="utf-8"))["overrides"]
            if disk_after_toggle != {"autonomy_cycles": 5, "company_mode": True, **future}:
                errors.append(f"rollback_toggle_dropped_unknown_keys:{disk_after_toggle!r}")

            settings.reset("company_mode", root)
            disk_after_reset = json.loads(sf.read_text(encoding="utf-8"))["overrides"]
            if disk_after_reset != {"autonomy_cycles": 5, **future}:
                errors.append(f"rollback_reset_dropped_unknown_keys:{disk_after_reset!r}")

            applied = settings.apply_to_environ(root)
            future_env_key = _ENV_PREFIX + "FUTURE_FLAG"
            if applied != ["autonomy_cycles"] or future_env_key in os.environ:
                errors.append("rollback_unknown_key_leaked_into_environ")

            for direct_op in (
                lambda: settings.set("future_flag", False, root),
                lambda: settings.reset("future_flag", root),
            ):
                try:
                    direct_op()
                except ValueError:
                    pass
                else:
                    errors.append("direct_mutation_on_unknown_key_did_not_raise")
            checks.append("valid future scalar unknown keys survive set/toggle/reset without env leak")

            # Negative-mutation half: every malformed/secret/known-invalid/corrupt file MUST refuse byte-for-byte
            bad_cases: list[tuple[str, str]] = [
                ("unknown_dict", json.dumps({"version": 1, "overrides": {"future_obj": {"nested": 1}}})),
                ("unknown_list", json.dumps({"version": 1, "overrides": {"future_list": [1, 2]}})),
                ("unknown_none", json.dumps({"version": 1, "overrides": {"future_none": None}})),
                ("unknown_empty_key", json.dumps({"version": 1, "overrides": {"": True}})),
                ("unknown_nul_key", json.dumps({"version": 1, "overrides": {"bad\x00key": True}})),
                ("unknown_nul_str", json.dumps({"version": 1, "overrides": {"future_str": "a\x00b"}})),
                ("unknown_oversized_str", json.dumps({"version": 1, "overrides": {"future_str": "x" * (settings.MAX_VALUE_CHARS + 1)}})),
                ("unknown_nan", '{"version":1,"overrides":{"future_nan":NaN}}'),
                ("unknown_inf", '{"version":1,"overrides":{"future_inf":Infinity}}'),
                ("known_invalid_with_future", json.dumps({"version": 1, "overrides": {"future_flag": True, "company_mode": "maybe"}})),
                ("secret_wallet_wif", json.dumps({"version": 1, "overrides": {"future_flag": True, "wallet_wif": "SECRET"}})),
                ("secret_omni_token", json.dumps({"version": 1, "overrides": {"future_flag": True, "omni_token": "SECRET"}})),
                ("corrupt_json", "{not valid json"),
                ("wrong_version", json.dumps({"version": 99, "overrides": {"company_mode": False}})),
                ("oversized_doc", json.dumps({"version": 1, "overrides": {}, "pad": "x" * settings.MAX_JSON_BYTES})),
            ]
            for label, raw in bad_cases:
                sf.write_text(raw, encoding="utf-8")
                try:
                    settings.set("autonomy_cycles", 7, root)
                except ValueError as exc:
                    if "refusing to overwrite" not in str(exc):
                        errors.append(f"rollback_case_{label}_wrong_error:{exc}")
                    elif sf.read_text(encoding="utf-8") != raw:
                        errors.append(f"rollback_case_{label}_modified_file_on_refusal")
                else:
                    errors.append(f"rollback_case_{label}_unexpectedly_succeeded")
            checks.append(f"all {len(bad_cases)} malformed/secret/corrupt settings mutations refused byte-for-byte")
    finally:
        for k in list(os.environ):
            if k.startswith(_ENV_PREFIX):
                os.environ.pop(k, None)
        os.environ.update(saved_env)

    return {
        "gate": "settings_rollback_safety",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 5A. Mandatory Negative-Mutation Gate on `delta_gate.py` (100% stdlib!)
# ---------------------------------------------------------------------------
def _write_minimal_safetensors(
    path: Path,
    *,
    tensors: dict[str, bytes] | None = None,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a spec-compliant binary `.safetensors` file using stdlib only (zero torch)."""
    items = tensors or {"layer0.lora_A": b"\x00\x00\x80\x3f" * 4}
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    blobs: list[bytes] = []
    for name, raw in items.items():
        n = len(raw)
        header[name] = {
            "dtype": "U8",
            "shape": [n],
            "data_offsets": [offset, offset + n],
        }
        blobs.append(raw)
        offset += n
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))
    return path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _sample_split_problems() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically gather real train, val, and frozen_eval semiprime problems via `frontier_episodes.split_for`."""
    from . import frontier_episodes

    train_p: list[dict[str, Any]] = []
    val_p: list[dict[str, Any]] = []
    fe_p: list[dict[str, Any]] = []
    k = 1
    while len(train_p) < 2 or len(val_p) < 2 or len(fe_p) < 2:
        prob = {"kind": "semiprime", "n": 1_000_003 + 2 * k}
        sp = frontier_episodes.split_for(prob)
        if sp == "train" and len(train_p) < 2:
            train_p.append({"problem": prob, "split": "train"})
        elif sp == "val" and len(val_p) < 2:
            val_p.append({"problem": prob, "split": "val"})
        elif sp == "frozen_eval" and len(fe_p) < 2:
            fe_p.append({"problem": prob, "split": "frozen_eval"})
        k += 1
    return train_p, val_p, fe_p


def verify_delta_gate_negative_mutations() -> dict[str, Any]:
    """Verify positive baseline AND 10 mandatory negative mutations against `delta_gate.py`."""
    from . import delta_gate, training_job

    errors: list[str] = []
    checks: list[str] = []
    train_recs, val_recs, fe_recs = _sample_split_problems()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        act_dir = root / "activation"

        # Clean mechanical lineage proof
        clean_proof = training_job.build_split_lineage_proof(
            train_records=train_recs,
            val_records=val_recs,
        )
        if not clean_proof.get("verified") or clean_proof.get("frozen_eval_touched"):
            errors.append(f"clean_lineage_proof_failed:{clean_proof}")
            return {"gate": "delta_gate_negative_mutations", "ok": False, "checks": checks, "errors": errors}

        clean_chain = str(clean_proof["lineage_chain_sha256"])

        # Positive baseline: clean BF16 delta with verified lineage -> accepted & activatable
        clean_path = _write_minimal_safetensors(
            root / "adapter_clean_bf16.safetensors",
            metadata={"lineage_chain_sha256": clean_chain, "frozen_eval_touched": "false"},
        )
        clean_sha = _file_sha256(clean_path)
        clean_rec = delta_gate.gate_delta(
            clean_path,
            clean_sha,
            baseline_metric=0.50,
            candidate_metric=0.60,
            min_improvement=0.02,
            frozen_eval_touched=False,
            state_dir=act_dir,
            lineage_proof=clean_proof,
        )
        if not clean_rec.get("accepted") or clean_rec.get("lineage_verified") is not True:
            errors.append(f"clean_delta_baseline_rejected:{clean_rec}")
        else:
            checks.append("baseline clean BF16 delta with mechanical lineage accepted")

        # Mutation 1: SHA-256 mismatch
        bad_sha_rec = delta_gate.gate_delta(
            clean_path,
            "0" * 64,
            baseline_metric=0.50,
            candidate_metric=0.60,
            state_dir=act_dir / "m1",
            lineage_proof=clean_proof,
        )
        if bad_sha_rec.get("accepted"):
            errors.append("mutation_1_sha256_mismatch_not_rejected")

        # Mutation 2: Post-gate file tamper before mark_activated
        tamper_path = _write_minimal_safetensors(
            root / "adapter_post_tamper.safetensors",
            metadata={"lineage_chain_sha256": clean_chain},
        )
        tamper_rec = delta_gate.gate_delta(
            tamper_path,
            _file_sha256(tamper_path),
            baseline_metric=0.50,
            candidate_metric=0.60,
            state_dir=act_dir / "m2",
            lineage_proof=clean_proof,
        )
        tamper_path.write_bytes(tamper_path.read_bytes() + b"\x01")
        try:
            delta_gate.mark_activated(tamper_rec["receipt_path"], actor="proof-gate")
        except ValueError:
            pass
        else:
            errors.append("mutation_2_post_gate_tamper_activated")

        # Mutation 3: Spoofed frozen_eval problem disguised as split="train" inside lineage_proof
        spoofed_fe = {"problem": dict(fe_recs[0]["problem"]), "split": "train"}
        leaked_proof = training_job.build_split_lineage_proof(
            train_records=[*train_recs, spoofed_fe],
            val_records=val_recs,
        )
        leaked_rec = delta_gate.gate_delta(
            clean_path,
            clean_sha,
            baseline_metric=0.50,
            candidate_metric=0.60,
            frozen_eval_touched=False,  # caller lies!
            state_dir=act_dir / "m3",
            lineage_proof=leaked_proof,
        )
        if leaked_rec.get("accepted") or not leaked_rec.get("frozen_eval_touched"):
            errors.append(f"mutation_3_frozen_eval_leak_not_caught:{leaked_rec}")

        # Mutation 4: Tampered lineage_chain_sha256 inside proof
        tampered_proof = dict(clean_proof)
        tampered_proof["lineage_chain_sha256"] = ("a" if clean_chain[0] != "a" else "b") + clean_chain[1:]
        m4_rec = delta_gate.gate_delta(
            clean_path,
            clean_sha,
            baseline_metric=0.50,
            candidate_metric=0.60,
            state_dir=act_dir / "m4",
            lineage_proof=tampered_proof,
        )
        if m4_rec.get("accepted"):
            errors.append("mutation_4_tampered_lineage_chain_not_rejected")

        # Mutation 5: Artifact header lineage_chain_sha256 disagrees with lineage_proof
        mismatch_path = _write_minimal_safetensors(
            root / "adapter_hdr_mismatch.safetensors",
            metadata={"lineage_chain_sha256": "f" * 64},
        )
        m5_rec = delta_gate.gate_delta(
            mismatch_path,
            _file_sha256(mismatch_path),
            baseline_metric=0.50,
            candidate_metric=0.60,
            state_dir=act_dir / "m5",
            lineage_proof=clean_proof,
        )
        if m5_rec.get("accepted"):
            errors.append("mutation_5_header_lineage_mismatch_not_rejected")

        # Mutation 6: Artifact header marks frozen_eval_touched="true" while caller says False
        fe_hdr_path = _write_minimal_safetensors(
            root / "adapter_fe_hdr.safetensors",
            metadata={"frozen_eval_touched": "true"},
        )
        m6_rec = delta_gate.gate_delta(
            fe_hdr_path,
            _file_sha256(fe_hdr_path),
            baseline_metric=0.50,
            candidate_metric=0.60,
            frozen_eval_touched=False,
            state_dir=act_dir / "m6",
        )
        if m6_rec.get("accepted") or not m6_rec.get("frozen_eval_touched"):
            errors.append("mutation_6_header_frozen_eval_flag_not_caught")

        # Mutation 7: Quantized NVFP4 artifact missing post-quant eval & parity metadata (fail-closed!)
        nvfp4_bare = _write_minimal_safetensors(
            root / "adapter_nvfp4_bare.safetensors",
            tensors={"layer0.lora_A::nvfp4_u8": b"\x11" * 16, "layer0.lora_A::nvfp4_scales": b"\x01" * 4},
        )
        m7_rec = delta_gate.gate_delta(
            nvfp4_bare,
            _file_sha256(nvfp4_bare),
            baseline_metric=0.50,
            candidate_metric=0.65,
            state_dir=act_dir / "m7",
            lineage_proof=clean_proof,
        )
        if m7_rec.get("accepted") or not m7_rec.get("quantized_artifact"):
            errors.append(f"mutation_7_quantized_without_post_eval_not_rejected:{m7_rec}")

        # Mutation 8: Quantized NVFP4 artifact with low cosine parity (< 0.90)
        m8_rec = delta_gate.gate_delta(
            nvfp4_bare,
            _file_sha256(nvfp4_bare),
            baseline_metric=0.50,
            candidate_metric=0.65,
            quantized_parity={"mean_cosine": 0.72},
            min_quant_cosine=0.90,
            state_dir=act_dir / "m8",
            lineage_proof=clean_proof,
        )
        if m8_rec.get("accepted"):
            errors.append("mutation_8_quantized_low_cosine_not_rejected")

        # Mutation 9: Pre-quant metric passes, but post-quant metric regresses below baseline + min_improvement
        m9_rec = delta_gate.gate_delta(
            nvfp4_bare,
            _file_sha256(nvfp4_bare),
            baseline_metric=0.50,
            candidate_metric=0.65,
            quantized_eval_metric=0.505,
            quantized_parity={"mean_cosine": 0.998},
            min_improvement=0.02,
            state_dir=act_dir / "m9",
            lineage_proof=clean_proof,
        )
        if m9_rec.get("accepted"):
            errors.append("mutation_9_post_quant_metric_regression_not_rejected")

        # Mutation 10: mark_activated refuses a rejected receipt
        try:
            delta_gate.mark_activated(m9_rec["receipt_path"], actor="proof-gate")
        except ValueError:
            pass
        else:
            errors.append("mutation_10_rejected_receipt_activated")

        # Confirm clean activation works on the accepted clean baseline
        act = delta_gate.mark_activated(clean_rec["receipt_path"], actor="proof-gate")
        if act.get("activated") is not True:
            errors.append("clean_delta_mark_activated_failed")

        if not errors:
            checks.append("all 10 delta_gate negative mutations rejected (tamper, lineage leak, quantized fail-closed)")

    return {
        "gate": "delta_gate_negative_mutations",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 5B. Mandatory Negative-Mutation Gate on `scripts/verify_spark_omni_checkpoint.py`
# ---------------------------------------------------------------------------
def _load_checkpoint_verifier_module(repo_root: Path):
    script_path = repo_root / "scripts" / "verify_spark_omni_checkpoint.py"
    spec = importlib.util.spec_from_file_location("_helix_verify_spark_omni_ckpt", str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_checkpoint_gate_negative_mutations(
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify positive baseline AND 8 mandatory negative mutations against `verify_spark_omni_checkpoint.py`.

    Imports `torch` lazily inside this function only so top-level `proof_gate` stays zero-torch.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig

    root = _resolve_repo_root(repo_root)
    verifier_mod = _load_checkpoint_verifier_module(root)
    verify_fn = verifier_mod.verify_portable_unified_checkpoint

    class _TinyBackbone(nn.Module):
        def __init__(self, d_model: int = 64, vocab: int = 64) -> None:
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "hidden_size": d_model,
                    "vocab_size": vocab,
                    "to_dict": lambda self: {"_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "hidden_size": d_model},
                    "save_pretrained": lambda self, out: (Path(out) / "config.json").write_text(
                        json.dumps({"_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "hidden_size": d_model}),
                        encoding="utf-8",
                    ),
                },
            )()
            self.embed_tokens = nn.Embedding(vocab, d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def forward(self, *, inputs_embeds, attention_mask=None, labels=None):
            h = F.silu(self.proj(inputs_embeds))
            return {"hidden_states": h, "logits": self.lm_head(h), "loss": None}

    class _TinyTok:
        vocab_size = 64
        model_max_length = 131072
        bos_token = None
        eos_token = "<|im_end|>"
        pad_token = "<|endoftext|>"
        bos_token_id = None
        eos_token_id = 1
        pad_token_id = 0
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def save_pretrained(self, out_dir: str) -> None:
            (Path(out_dir) / "tokenizer_config.json").write_text(
                json.dumps({"tokenizer_class": "Qwen2Tokenizer", "model_max_length": 131072, "eos_token": "<|im_end|>"}),
                encoding="utf-8",
            )

    errors: list[str] = []
    checks: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base_dir = tmp / "clean_ckpt"
        torch.manual_seed(17)
        win_ref = r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        omni = UnifiedOmniBrainModel(
            _TinyBackbone(d_model=64),
            UnifiedOmniConfig(
                backbone_name_or_path=win_ref,
                d_model=64,
                image_size=32,
                patch_size=16,
                audio_n_mels=80,
                audio_out_frames=16,
                spatial_num_points=16,
                contrastive_dim=32,
                zimage_cond_dim=128,
                meta_queries=4,
                max_context_tokens=4_194_304,
            ),
        )
        omni.save_unified_checkpoint(
            base_dir,
            tokenizer=_TinyTok(),
            include_full_backbone=True,
            export_nvfp4_cortical=True,
        )

        # Positive baseline
        base_ver = verify_fn(base_dir, device="cpu", check_full_backbone=True, min_nvfp4_cosine=0.95)
        if not base_ver.get("ok"):
            errors.append(f"checkpoint_baseline_failed:{base_ver}")
            return {"gate": "checkpoint_gate_negative_mutations", "ok": False, "checks": checks, "errors": errors}
        checks.append("baseline synthetic portable checkpoint verified ok=True")

        def _clone(name: str) -> Path:
            dst = tmp / name
            shutil.copytree(base_dir, dst)
            return dst

        # Mutation 1: missing unified_omni_config.json
        empty_dir = tmp / "m1_empty"
        empty_dir.mkdir()
        r1 = verify_fn(empty_dir, device="cpu")
        if r1.get("ok"):
            errors.append("ckpt_m1_missing_config_not_rejected")

        # Mutation 2: Windows absolute path leaked into unified_omni_config.json
        d2 = _clone("m2_win_path")
        c2 = json.loads((d2 / "unified_omni_config.json").read_text(encoding="utf-8"))
        c2["backbone_name_or_path"] = win_ref
        (d2 / "unified_omni_config.json").write_text(json.dumps(c2), encoding="utf-8")
        r2 = verify_fn(d2, device="cpu", min_nvfp4_cosine=0.95)
        if r2.get("ok") or not any("host_specific_path" in e for e in r2.get("errors", [])):
            errors.append(f"ckpt_m2_host_path_not_rejected:{r2}")

        # Mutation 3: Host path leaked into HF config.json::_name_or_path
        d3 = _clone("m3_hf_path")
        hc3 = json.loads((d3 / "config.json").read_text(encoding="utf-8"))
        hc3["_name_or_path"] = "/home/nollspark/models/Qwen2.5-1.5B-Instruct"
        (d3 / "config.json").write_text(json.dumps(hc3), encoding="utf-8")
        r3 = verify_fn(d3, device="cpu", min_nvfp4_cosine=0.95)
        if r3.get("ok") or not any("host_specific_path_in_config_json" in e for e in r3.get("errors", [])):
            errors.append(f"ckpt_m3_hf_host_path_not_rejected:{r3}")

        # Mutation 4: Missing backbone_revision & non-portable tokenizer_metadata
        d4 = _clone("m4_meta")
        c4 = json.loads((d4 / "unified_omni_config.json").read_text(encoding="utf-8"))
        c4.pop("backbone_revision", None)
        c4["tokenizer_metadata"] = {"portable": False}
        (d4 / "unified_omni_config.json").write_text(json.dumps(c4), encoding="utf-8")
        r4 = verify_fn(d4, device="cpu", min_nvfp4_cosine=0.95)
        r4_errs = set(r4.get("errors", []))
        if r4.get("ok") or "missing_backbone_revision" not in r4_errs or "missing_portable_tokenizer_metadata" not in r4_errs:
            errors.append(f"ckpt_m4_missing_metadata_not_rejected:{r4}")

        # Mutation 5: Corrupt tokenizer_config.json
        d5 = _clone("m5_corrupt_tok")
        (d5 / "tokenizer_config.json").write_text("{broken json", encoding="utf-8")
        r5 = verify_fn(d5, device="cpu", min_nvfp4_cosine=0.95)
        if r5.get("ok") or not any("tokenizer_config_invalid_json" in e for e in r5.get("errors", [])):
            errors.append(f"ckpt_m5_corrupt_tokenizer_not_rejected:{r5}")

        # Mutation 6: require_tokenizer=True with tokenizer files deleted
        d6 = _clone("m6_no_tok")
        (d6 / "tokenizer_config.json").unlink(missing_ok=True)
        r6 = verify_fn(d6, device="cpu", require_tokenizer=True, min_nvfp4_cosine=0.95)
        if r6.get("ok") or "tokenizer_files_missing" not in r6.get("errors", []):
            errors.append(f"ckpt_m6_missing_required_tokenizer_not_rejected:{r6}")

        # Mutation 7: check_full_backbone=True with full safetensors deleted
        d7 = _clone("m7_no_full")
        (d7 / "unified_omni_model_bf16.safetensors").unlink(missing_ok=True)
        r7 = verify_fn(d7, device="cpu", check_full_backbone=True, min_nvfp4_cosine=0.95)
        if r7.get("ok") or "full_safetensors_missing" not in r7.get("errors", []):
            errors.append(f"ckpt_m7_missing_full_backbone_not_rejected:{r7}")

        # Mutation 8: Corrupted NVFP4 cortical weights breaking BF16 cosine parity
        d8 = _clone("m8_corrupt_nvfp4")
        nv_src = base_dir / "omni_cortical_modules_nvfp4.safetensors"
        nv_p = d8 / "omni_cortical_modules_nvfp4.safetensors"
        nv_p.unlink(missing_ok=True)
        corrupted: dict[str, torch.Tensor] = {}
        with safe_open(str(nv_src), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k).clone()
                if k.endswith("::nvfp4_u8") or k.endswith("::nvfp4_packed"):
                    corrupted[k] = (t ^ 0xFF).contiguous()
                elif k.endswith("::nvfp4_signs"):
                    corrupted[k] = (-t).contiguous()
                else:
                    corrupted[k] = t
        save_file(corrupted, str(nv_p))
        r8 = verify_fn(d8, device="cpu", min_nvfp4_cosine=0.95)
        if r8.get("ok") or not any("nvfp4" in e for e in r8.get("errors", [])):
            errors.append(f"ckpt_m8_corrupted_nvfp4_not_rejected:{r8}")

        if not errors:
            checks.append("all 8 verify_spark_omni_checkpoint negative mutations rejected")

    return {
        "gate": "checkpoint_gate_negative_mutations",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Self-Proving Meta-Gate: Mandatory Negative Mutations on ALL 5 Proof Gates!
# ---------------------------------------------------------------------------
def verify_all_negative_mutations(
    *,
    repo_root: str | Path | None = None,
    include_checkpoint_torch: bool = True,
) -> dict[str, Any]:
    """Prove every Proof-Gate itself fails on injected regressions (no rubber-stamp gates)."""
    root = _resolve_repo_root(repo_root)
    errors: list[str] = []
    checks: list[str] = []

    # Meta-1: Boundary gate catches re-injected Regression A (text_max_tokens: 2048) & unknown setting
    ui_live = (root / "qwen_learning" / "ui.html").read_text(encoding="utf-8")
    mutated_reg_a, n_sub = re.subn(
        r"text_max_tokens\s*:\s*(?:''|\"\"|null)",
        "text_max_tokens:2048",
        ui_live,
        count=1,
    )
    if n_sub == 0:
        errors.append("meta_reg_a_mutation_anchor_not_found")
    else:
        rep_a = verify_boundary_contract(repo_root=root, ui_html_text=mutated_reg_a)
        if rep_a["ok"] or not any("regression_a" in e for e in rep_a["errors"]):
            errors.append(f"meta_boundary_gate_missed_regression_a:{rep_a}")
        else:
            checks.append("boundary_contract caught injected Regression A (text_max_tokens:2048)")

    mutated_bad_key = ui_live.replace("omni_planner:{", "nonexistent_wave99_key:{g:'chat',l:'Bad',h:'Bad'},\n  omni_planner:{", 1)
    rep_k = verify_boundary_contract(repo_root=root, ui_html_text=mutated_bad_key)
    if rep_k["ok"] or not any("nonexistent_wave99_key" in e for e in rep_k["errors"]):
        errors.append(f"meta_boundary_gate_missed_unknown_ui_setting:{rep_k}")
    else:
        checks.append("boundary_contract caught injected unknown UI SETTINGS key")

    # Meta-2: Zero-torch subprocess gate catches a deliberate `import torch` via fast shim module
    with tempfile.TemporaryDirectory() as td:
        shim_dir = Path(td)
        (shim_dir / "torch.py").write_text("SIMULATED_TORCH_LEAK = True\n", encoding="utf-8")
        leak_probe = (
            "import json, sys, torch\n"
            "loaded = [m for m in json.loads(sys.argv[1]) if m in sys.modules]\n"
            "print(json.dumps({'forbidden_loaded': loaded}))\n"
        )
        rep_zt = verify_zero_torch_hot_path(
            repo_root=root,
            extra_pythonpath=shim_dir,
            probe_script_override=leak_probe,
        )
        if rep_zt["ok"] or not any("forbidden_modules_imported:torch" in e for e in rep_zt["errors"]):
            errors.append(f"meta_zero_torch_gate_missed_torch_import:{rep_zt}")
        else:
            checks.append("zero_torch_hot_path caught simulated `import torch` leak in subprocess")

    # Meta-3: Prefix-invariance checker catches injected Regression B (per-turn system prompt mutation & history edit)
    bad_sys_turns = [
        [{"role": "system", "content": "sys\n[HELIX-PLANNER] turn=1"}, {"role": "user", "content": "u1"}],
        [{"role": "system", "content": "sys\n[HELIX-PLANNER] turn=2"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}],
    ]
    rep_b1 = check_conversation_prefix_invariance(bad_sys_turns, expect_planner_note=True)
    if rep_b1["ok"] or rep_b1["system_breaks"] < 1 or rep_b1["prefix_breaks"] < 1:
        errors.append(f"meta_prefix_gate_missed_system_prompt_mutation:{rep_b1}")
    else:
        checks.append("prefix_invariance caught injected Regression B system-prompt mutation")

    bad_hist_turns = [
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}],
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1 [mutated]"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}],
    ]
    rep_b2 = check_conversation_prefix_invariance(bad_hist_turns, expect_planner_note=False)
    if rep_b2["ok"] or rep_b2["prefix_breaks"] < 1:
        errors.append(f"meta_prefix_gate_missed_prior_turn_mutation:{rep_b2}")
    else:
        checks.append("prefix_invariance caught injected prior-turn history mutation")

    # Meta-4 & 5: delta_gate + checkpoint gate negative mutations
    dg = verify_delta_gate_negative_mutations()
    if not dg["ok"]:
        errors.extend([f"delta_gate:{e}" for e in dg["errors"]])
    else:
        checks.extend(dg["checks"])

    ckpt_report: dict[str, Any] | None = None
    if include_checkpoint_torch:
        ckpt_report = verify_checkpoint_gate_negative_mutations(repo_root=root)
        if not ckpt_report["ok"]:
            errors.extend([f"checkpoint_gate:{e}" for e in ckpt_report["errors"]])
        else:
            checks.extend(ckpt_report["checks"])

    return {
        "gate": "mandatory_negative_mutations",
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "delta_gate": dg,
        "checkpoint_gate": ckpt_report,
    }


def run_all_proof_gates(
    *,
    repo_root: str | Path | None = None,
    include_checkpoint_torch: bool = True,
) -> dict[str, Any]:
    """Execute the complete Helix Proof-Gate suite and return one JSON-safe verdict."""
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)
    gates = [
        verify_boundary_contract(repo_root=root),
        verify_zero_torch_hot_path(repo_root=root),
        verify_six_turn_prefix_invariance(repo_root=root),
        verify_settings_rollback_safety(),
        verify_all_negative_mutations(repo_root=root, include_checkpoint_torch=include_checkpoint_torch),
    ]
    all_errors = [f"{g['gate']}:{err}" for g in gates for err in g.get("errors", [])]
    return {
        "schema": PROOF_GATE_SCHEMA,
        "ok": all(g["ok"] for g in gates),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "gates": {g["gate"]: g for g in gates},
        "errors": all_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Helix Proof-Gate structural regression suite.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    parser.add_argument(
        "--no-torch-checkpoint",
        action="store_true",
        help="Skip the lazy-torch verify_spark_omni_checkpoint negative-mutation gate.",
    )
    args = parser.parse_args(argv)
    report = run_all_proof_gates(include_checkpoint_torch=not args.no_torch_checkpoint)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"HELIX Proof-Gate [{status}] ({report['elapsed_seconds']}s)")
        for name, gate in report["gates"].items():
            mark = "OK" if gate["ok"] else "FAIL"
            print(f"  [{mark}] {name}: {len(gate.get('checks', []))} checks, {len(gate.get('errors', []))} errors")
            for err in gate.get("errors", []):
                print(f"       - {err}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
