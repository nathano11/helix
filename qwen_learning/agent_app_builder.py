"""Agent "Build-Any-App in a Little Window" Engine, 3D Model Studio, & Live Tool/Env Builder.

Pure standard-library module (zero heavy top-level imports, zero unregistered env tokens):
1. ``AgentWindowAppRegistry`` + ``render_sandboxed_app_html`` + ``build_starter_app`` +
   ``to_ui_launch_event``: persistent interactive HTML5/CSS/JS/Canvas/SVG/WebGL/WebAudio
   window apps stored atomically under ``<state_dir>/window_apps/<app_id>.json`` with a
   strict fail-closed security scanner, exact CSP, and ``sandbox="allow-scripts allow-forms
   allow-downloads"`` (never ``allow-same-origin``).
2. ``create_or_edit_3d_model`` + ``describe_3d_mesh`` + ``Agent3DModelRegistry`` +
   minimalist ``"studio_3d"`` interactive 3D viewer/editor app: parse/create/edit
   ``.obj``/``.stl`` and procedural primitive/CSG meshes (box, sphere, cylinder, torus,
   cone, pyramid, composite parts with translate/rotate/scale/color/metallic/roughness),
   export valid ``.obj`` & ``.stl``, and compute exact geometric inspection metrics.
3. ``build_script_window_event`` + ``build_terminal_window_event`` +
   ``build_studio_3d_window_event``: clean UI window event envelopes aligned with
   ``openDesktopWindow`` and mobile modal presentation.
4. ``AgentToolEnvRegistry`` + ``validate_and_test_tool_code``: dynamically create,
   AST-validate, self-test in a bounded pure-Python namespace with deterministic timeout,
   persist (``<state_dir>/agent_tools/<name>.json`` + ``<name>.py``), list, invoke, and
   remove live custom Python tools (``ext_<name>``).
5. ``AgentEnvManager``: atomic, audited, rollback-capable workspace environment profiles
   at ``<state_dir>/agent_env.json``.
6. ``get_app_and_tool_builder_schemas`` + ``dispatch_builder_tool``: drop-in OpenAI tool
   schemas and safe dispatcher ready for ``harness_tools.py`` and ``chat_tools.py``.
"""
from __future__ import annotations

import ast
import copy
import functools
import hashlib
import html as _html
import importlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any

VERSION = "1.1.0"

# ---------------------------------------------------------------------------
# Strict Window-App Sandbox Constants & Bounds
# ---------------------------------------------------------------------------
WINDOW_APP_SCHEMA = "helix.window_app.v1"
WINDOW_APP_LAUNCH_SCHEMA = "helix.window_app_launch.v1"
WINDOW_EVENT_SCHEMA = "helix.window_event.v1"
WINDOW_APP_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data: blob:; "
    "media-src data: blob:; "
    "connect-src 'none';"
)
WINDOW_APP_SANDBOX = "allow-scripts allow-forms allow-downloads"

WINDOW_APPS_DIRNAME = "window_apps"
MODELS_3D_DIRNAME = "models_3d"
AGENT_TOOLS_DIRNAME = "agent_tools"
AGENT_ENV_FILENAME = "agent_env.json"
AGENT_ENV_AUDIT_FILENAME = "agent_env_audit.jsonl"

APP_ID_PATTERN = r"^[a-z][a-z0-9_-]{1,47}$"
APP_ID_RE = re.compile(APP_ID_PATTERN)
TOOL_NAME_PATTERN = r"^[a-z][a-z0-9_]{1,31}$"
TOOL_NAME_RE = re.compile(TOOL_NAME_PATTERN)
ICON_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
PROFILE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ENV_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$")
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

MAX_WINDOW_APPS = 64
MAX_3D_MODELS = 64
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 500
MAX_HTML_CHARS = 128_000
MAX_CSS_CHARS = 64_000
MAX_JS_CHARS = 128_000
MAX_APP_TOTAL_CHARS = 256_000
MAX_APP_JSON_BYTES = 512 * 1024
MAX_3D_FILE_BYTES = 2 * 1024 * 1024
MAX_3D_PARTS = 64
MAX_3D_VERTICES = 100_000
MAX_3D_FACES = 200_000
MAX_SCRIPT_CHARS = 128_000
MAX_TERMINAL_OUTPUT_CHARS = 32_000
MAX_TERMINAL_ENTRIES = 128
MIN_WINDOW_WIDTH = 280
MAX_WINDOW_WIDTH = 1600
MIN_WINDOW_HEIGHT = 220
MAX_WINDOW_HEIGHT = 1200

ALLOWED_APP_PERMISSIONS: frozenset[str] = frozenset({
    "scripts",
    "forms",
    "downloads",
    "allow-scripts",
    "allow-forms",
    "allow-downloads",
    "canvas",
    "svg",
    "webgl",
    "webaudio",
    "audio",
    "keyboard",
    "pointer",
})

FORBIDDEN_APP_PERMISSIONS: frozenset[str] = frozenset({
    "allow-same-origin",
    "same-origin",
    "allow-top-navigation",
    "top-navigation",
    "allow-top-navigation-by-user-activation",
    "allow-top-navigation-to-custom-protocols",
    "allow-popups",
    "popups",
    "allow-popups-to-escape-sandbox",
    "allow-modals",
    "allow-storage-access-by-user-activation",
    "storage-access",
    "network",
    "cookies",
    "credentials",
    "parent-dom",
})

STARTER_APP_TEMPLATES: tuple[str, ...] = ("calculator", "synth", "kanban", "studio_3d")

PRIMITIVE_3D_TYPES: tuple[str, ...] = (
    "box",
    "sphere",
    "cylinder",
    "torus",
    "cone",
    "pyramid",
)
MODEL_3D_SCHEMA = "helix.model_3d.v1"

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

# ---------------------------------------------------------------------------
# Custom Python Tool Sandbox Constants & Bounds
# ---------------------------------------------------------------------------
AGENT_TOOL_SCHEMA = "helix.agent_tool.v1"
MAX_CUSTOM_TOOLS = 64
MAX_TOOL_CODE_CHARS = 32_768
MAX_TOOL_DESCRIPTION_CHARS = 300
MAX_TOOL_PARAMETERS = 16
MAX_TOOL_TEST_CASES = 32
MAX_TOOL_OUTPUT_BYTES = 64 * 1024
DEFAULT_TOOL_TIMEOUT_S = 2.0
MIN_TOOL_TIMEOUT_S = 0.05
MAX_TOOL_TIMEOUT_S = 10.0
DEFAULT_TOOL_MAX_STEPS = 250_000
MAX_EXPONENT_WITHOUT_MOD = 10_000

SAFE_TOOL_MODULES: frozenset[str] = frozenset({
    "base64",
    "binascii",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "decimal",
    "difflib",
    "enum",
    "fractions",
    "functools",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "io",
    "itertools",
    "json",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "textwrap",
    "time",
    "typing",
    "urllib.parse",
    "uuid",
    "zlib",
})

OPERATOR_APPROVABLE_MODULES: frozenset[str] = frozenset({
    "subprocess",
})

FORBIDDEN_AST_NAMES: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
    "help",
    "exit",
    "quit",
    "type",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__build_class__",
})

FORBIDDEN_AST_ATTRIBUTES: frozenset[str] = frozenset({
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
    "tb_frame",
    "func_globals",
    "func_code",
    "format_map",
    "system",
    "popen",
    "execv",
    "execve",
    "execl",
    "execle",
    "execlp",
    "execvp",
    "spawnl",
    "spawnv",
})

# ---------------------------------------------------------------------------
# Workspace Environment Store Constants & Bounds
# ---------------------------------------------------------------------------
AGENT_ENV_SCHEMA = "helix.agent_env.v1"
AGENT_ENV_SECTIONS: tuple[str, ...] = (
    "workspace_aliases",
    "tool_presets",
    "preferred_models",
    "custom_shortcuts",
    "pinned_window_apps",
    "prompt_snippets",
    "custom",
)
MAX_ENV_PROFILES = 16
MAX_ENV_SECTION_ITEMS = 128
MAX_ENV_HISTORY = 32
MAX_ENV_JSON_BYTES = 512 * 1024
MAX_ENV_STRING_CHARS = 4000
MAX_ENV_AUDIT_LINES = 2048

_SENSITIVE_ENV_KEY_TOKENS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "private_key",
    "wif",
    "sudo",
    "cookie",
    "session_key",
    "smtp",
    "wallet",
    "exec_auto",
    "tts_cmd",
    "credential",
)

BUILDER_SAFE_KINDS: tuple[str, ...] = (
    "build_window_app",
    "list_window_apps",
    "create_tool",
    "run_custom_tool",
    "manage_env",
    "3d_model",
    "open_script_window",
    "open_terminal_window",
    "open_workspace_window",
)

BUILDER_TOOL_NAMES: tuple[str, ...] = (
    "harness_build_window_app",
    "harness_list_window_apps",
    "harness_create_tool",
    "harness_run_custom_tool",
    "harness_manage_env",
    "harness_3d_model",
    "harness_open_script_window",
    "harness_open_terminal_window",
    "harness_open_workspace_window",
    "harness_screenshot_env",
)

WORKSPACE_WINDOW_KINDS: tuple[str, ...] = (
    "window_app",
    "studio_3d",
    "script_popup",
    "terminal_popup",
    "audio_deck",
    "media_inspector",
    "gpu_hud",
    "file_explorer",
    "data_plotter",
)

_SAFE_MEDIA_SRC_RE = re.compile(
    r"^(?:"
    r"data:(?:image/(?:png|jpeg|jpg|webp|gif|svg\+xml)|audio/(?:wav|mpeg|mp3|ogg|flac|mp4|webm)|video/(?:mp4|webm));base64,[A-Za-z0-9+/=\s]+"
    r"|blob:[^\s<>\"']+"
    r"|/api/[A-Za-z0-9_./?&=%-]+"
    r")$",
    re.IGNORECASE,
)
_SAFE_MATH_EXPR_RE = re.compile(r"^[0-9a-zA-Z_+\-*/^().,\s]+$")
_SAFE_MATH_IDENTS: frozenset[str] = frozenset({
    "x", "pi", "e", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "sqrt", "abs", "log", "log10", "exp",
    "floor", "ceil", "min", "max", "pow",
})
_GPU_HUD_ALLOWED_ENDPOINTS: frozenset[str] = frozenset({"/api/status", "/health", "/api/metrics"})

_IO_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class AppSandboxSecurityError(ValueError):
    """Raised fail-closed when window app HTML/CSS/JS or permissions try to escape sandbox."""

    def __init__(self, message: str, *, violations: list[str] | None = None) -> None:
        super().__init__(message)
        self.violations: list[str] = list(violations or [message])


class ToolValidationError(ValueError):
    """Raised fail-closed when custom Python tool AST safety or self-tests fail."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report: dict[str, Any] = dict(report or {})


class ToolExecutionError(RuntimeError):
    """Raised when a validated custom Python tool fails during execution."""


class ToolTimeoutError(ToolExecutionError):
    """Raised when a custom Python tool exceeds its deterministic timeout or step budget."""


# ---------------------------------------------------------------------------
# Shared Internal Helpers (Atomic I/O, Audit, Path Guards, Dual Binding)
# ---------------------------------------------------------------------------
class _DualRegistryMethod:
    """Descriptor supporting both ``Cls.method(state_dir, ...)`` and ``Cls(state_dir).method(...)``."""

    def __init__(self, func, *, trailing_pos_names: tuple[str, ...] = ()) -> None:
        self.func = func
        self.trailing_pos_names = trailing_pos_names
        functools.update_wrapper(self, func)

    def __get__(self, instance, owner=None):
        if instance is None:
            @functools.wraps(self.func)
            def class_bound(state_dir, *args, **kwargs):
                return self.func(owner(state_dir), state_dir, *args, **kwargs)

            return class_bound

        @functools.wraps(self.func)
        def inst_bound(*args, **kwargs):
            if instance.state_dir is None:
                if not args:
                    if "state_dir" in kwargs:
                        sd = kwargs.pop("state_dir")
                        return self.func(instance, sd, *args, **kwargs)
                    raise ValueError("state_dir is required")
                return self.func(instance, args[0], *args[1:], **kwargs)

            if "state_dir" in kwargs:
                sd = kwargs.pop("state_dir")
                return self.func(instance, sd, *args, **kwargs)

            if not args:
                return self.func(instance, instance.state_dir, **kwargs)

            if not self.trailing_pos_names:
                return self.func(instance, args[0], *args[1:], **kwargs)

            missing_trailing = [n for n in self.trailing_pos_names if n not in kwargs]
            if len(args) <= len(missing_trailing):
                return self.func(instance, instance.state_dir, *args, **kwargs)
            return self.func(instance, args[0], *args[1:], **kwargs)

        return inst_bound


def _dual_method(*trailing_pos_names: str):
    def decorator(func):
        return _DualRegistryMethod(func, trailing_pos_names=trailing_pos_names)

    return decorator


def _resolve_state_dir(state_dir: str | Path) -> Path:
    if state_dir is None or isinstance(state_dir, bool):
        raise ValueError("state_dir must be a valid filesystem path")
    text = str(state_dir).strip()
    if not text or "\x00" in text:
        raise ValueError("state_dir must be a non-empty valid path without NUL bytes")
    return Path(text).resolve()


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or "\x00" in filename or ".." in filename:
        raise ValueError(f"unsafe filename {filename!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    if target.parent != base_resolved:
        raise ValueError(f"path traversal blocked for {filename!r}")
    return target


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    _atomic_write_bytes(path, normalized.encode("utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write_text(path, encoded)


def _read_bounded_json(path: Path, max_bytes: int) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"JSON file exceeds size limit ({max_bytes} bytes)")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON root must be an object")
    return parsed


def _sha256_text(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _best_effort_audit(state_dir: Path, event: str, detail: dict[str, Any]) -> None:
    try:
        from .audit import append_audit

        append_audit(state_dir, event, detail)
    except Exception:  # noqa: BLE001 - audit trail must never break state mutations
        pass


def _validate_slug(value: Any, field: str, pattern: re.Pattern[str], pattern_text: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{field} must be a string")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"{field} contains forbidden path characters: {value!r}")
    if pattern.match(value) is None:
        raise ValueError(f"{field} {value!r} must match {pattern_text}")
    if value.lower() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"{field} {value!r} is a reserved OS filename")
    return value


def _validate_app_id(app_id: Any) -> str:
    return _validate_slug(app_id, "app_id", APP_ID_RE, APP_ID_PATTERN)


def _validate_model_id(model_id: Any) -> str:
    return _validate_slug(model_id, "model_id", APP_ID_RE, APP_ID_PATTERN)


def _validate_tool_name(name: Any, *, allow_ext_prefix: bool = False) -> str:
    if type(name) is not str:
        raise ValueError("tool name must be a string")
    raw = name.strip()
    if allow_ext_prefix and raw.startswith("ext_"):
        raw = raw[4:]
    return _validate_slug(raw, "tool name", TOOL_NAME_RE, TOOL_NAME_PATTERN)


def _validate_bounded_int(value: Any, field: str, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum} (got {value})")
    return value


def _validate_text(value: Any, field: str, maximum: int, *, minimum: int = 0, strip: bool = False) -> str:
    if type(value) is not str:
        raise ValueError(f"{field} must be a string")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain NUL bytes")
    out = value.strip() if strip else value
    if len(out) < minimum:
        raise ValueError(f"{field} must not be empty")
    if len(out) > maximum:
        raise ValueError(f"{field} must be at most {maximum} characters (got {len(out)})")
    return out


# ---------------------------------------------------------------------------
# Part 1: Interactive Window-App Sandbox Scanner, Renderer, Starters, Registry
# ---------------------------------------------------------------------------
_RE_ALLOW_SAME_ORIGIN = re.compile(r"\ballow-same-origin\b", re.IGNORECASE)
_RE_EXTERNAL_SCRIPT_TAG = re.compile(r"<\s*script\b[^>]*\bsrc\s*=", re.IGNORECASE | re.DOTALL)
_RE_FORBIDDEN_TAGS = re.compile(
    r"<\s*(?:iframe|frame|frameset|object|embed|applet|base)\b",
    re.IGNORECASE,
)
_RE_FORBIDDEN_META = re.compile(
    r"<\s*meta\b[^>]*\bhttp-equiv\s*=\s*['\"]?\s*(?:content-security-policy|refresh|set-cookie)\b",
    re.IGNORECASE | re.DOTALL,
)
_RE_EXTERNAL_LINK = re.compile(
    r"<\s*link\b[^>]*(?:\bhref\s*=\s*['\"]?\s*(?:https?:|//|/api/|ws:|wss:)|\brel\s*=\s*['\"]?\s*import\b)",
    re.IGNORECASE | re.DOTALL,
)
_RE_EXTERNAL_ATTR_URL = re.compile(
    r"\b(?:src|action|poster|formaction|data|xlink:href)\s*=\s*['\"]?\s*(?:https?:|//|ws:|wss:|/api/)",
    re.IGNORECASE,
)
_RE_JAVASCRIPT_URI = re.compile(
    r"\b(?:href|src|action|formaction)\s*=\s*['\"]?\s*javascript\s*:",
    re.IGNORECASE,
)
_RE_CSS_IMPORT = re.compile(r"@import\b", re.IGNORECASE)
_RE_CSS_EXTERNAL_URL = re.compile(
    r"url\s*\(\s*['\"]?\s*(?:https?:|//|ws:|wss:|/api/)",
    re.IGNORECASE,
)
_RE_CLOSE_SCRIPT = re.compile(r"<\s*/\s*script\b", re.IGNORECASE)
_RE_CLOSE_STYLE = re.compile(r"<\s*/\s*style\b", re.IGNORECASE)

_RE_WINDOW_PARENT_TOP_OPENER = re.compile(
    r"\b(?:window|self|globalThis)\s*"
    r"(?:\.\s*(?:top|parent|opener|frameElement)\b"
    r"|\[\s*['\"`](?:top|parent|opener|frameElement)['\"`]\s*\])",
    re.IGNORECASE,
)
_RE_DIRECT_TOP_PARENT_ESCAPE = re.compile(
    r"(?<![A-Za-z0-9_.$])\b(?:top|parent|opener)\s*"
    r"(?:\.\s*(?:location|document|window|self|frames|eval|Function|postMessage|"
    r"localStorage|sessionStorage|indexedDB|fetch|XMLHttpRequest|open|alert)\b"
    r"|\[\s*['\"`](?:location|document|window|self|frames|eval|Function|postMessage|"
    r"localStorage|sessionStorage|indexedDB|fetch|XMLHttpRequest|open)['\"`]\s*\])",
    re.IGNORECASE,
)
_RE_FRAME_ELEMENT = re.compile(r"\bframeElement\b")
_RE_DOC_COOKIE_DOMAIN = re.compile(
    r"\bdocument\s*(?:\.\s*(?:cookie|domain)\b|\[\s*['\"`](?:cookie|domain)['\"`]\s*\])",
    re.IGNORECASE,
)
_RE_WINDOW_OPEN = re.compile(r"\b(?:window|self|globalThis)\s*\.\s*open\s*\(", re.IGNORECASE)
_RE_NETWORK_FETCH = re.compile(
    r"(?:(?<![A-Za-z0-9_.$])|\b(?:window|self|globalThis)\s*\.\s*)\bfetch\s*\(",
    re.IGNORECASE,
)
_RE_NETWORK_FETCH_URL = re.compile(
    r"\bfetch\s*\(\s*['\"`]\s*(?:https?:|//|/api/|ws:|wss:)",
    re.IGNORECASE,
)
_RE_NETWORK_APIS = re.compile(
    r"\b(?:XMLHttpRequest|WebSocket|EventSource|importScripts)\b|\bnavigator\s*\.\s*sendBeacon\b",
    re.IGNORECASE,
)
_RE_DYNAMIC_IMPORT = re.compile(r"(?<![A-Za-z0-9_.$])\bimport\s*\(")


def _validate_app_permissions(permissions: Any) -> list[str]:
    if permissions is None:
        return []
    if isinstance(permissions, (str, bytes)) or not isinstance(permissions, (list, tuple, set, frozenset)):
        raise ValueError("permissions must be a list or tuple of permission strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in permissions:
        if type(raw) is not str:
            raise ValueError("each permission must be a string")
        norm = raw.strip().lower()
        if not norm:
            continue
        if norm in FORBIDDEN_APP_PERMISSIONS or "same-origin" in norm:
            raise AppSandboxSecurityError(
                f"Forbidden sandbox permission {raw!r}: 'allow-same-origin' and parent/network "
                "escape permissions are strictly prohibited so window apps remain isolated from "
                "session cookies and origin storage.",
                violations=[f"forbidden_permission:{norm}"],
            )
        if norm not in ALLOWED_APP_PERMISSIONS:
            allowed_str = ", ".join(sorted(ALLOWED_APP_PERMISSIONS))
            raise AppSandboxSecurityError(
                f"Unknown sandbox permission {raw!r}. Allowed permissions: {allowed_str}.",
                violations=[f"unknown_permission:{norm}"],
            )
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return cleaned


def validate_app_content(
    *,
    html: str,
    css: str = "",
    js: str = "",
    permissions: Any = (),
) -> list[str]:
    """Fail-closed sandbox scanner for window app HTML/CSS/JS/permissions."""
    html_s = _validate_text(html, "html", MAX_HTML_CHARS, minimum=1)
    css_s = _validate_text(css, "css", MAX_CSS_CHARS, minimum=0)
    js_s = _validate_text(js, "js", MAX_JS_CHARS, minimum=0)
    if len(html_s) + len(css_s) + len(js_s) > MAX_APP_TOTAL_CHARS:
        raise ValueError(
            f"Combined html+css+js exceeds {MAX_APP_TOTAL_CHARS} characters "
            f"(got {len(html_s) + len(css_s) + len(js_s)})"
        )
    normalized_perms = _validate_app_permissions(permissions)

    violations: list[str] = []
    combined = "\n".join((html_s, css_s, js_s))

    if _RE_ALLOW_SAME_ORIGIN.search(combined):
        violations.append(
            "Forbidden token 'allow-same-origin' detected: window apps must run with an opaque "
            "origin and cannot request or embed 'allow-same-origin'."
        )
    if _RE_EXTERNAL_SCRIPT_TAG.search(html_s):
        violations.append(
            "External <script src=...> tag detected: all JavaScript must be self-contained inline "
            "code in the 'js' field (no CDN or external script URLs)."
        )
    if _RE_FORBIDDEN_TAGS.search(html_s):
        violations.append(
            "Forbidden embedded frame/plugin/base tag detected (<iframe>, <frame>, <object>, "
            "<embed>, <applet>, <base>): render directly with HTML5/Canvas/SVG/WebGL inside the app."
        )
    if _RE_FORBIDDEN_META.search(html_s):
        violations.append(
            "Forbidden <meta http-equiv=...> override detected: apps cannot alter CSP, cookies, "
            "or perform meta-refresh redirects."
        )
    if _RE_EXTERNAL_LINK.search(html_s):
        violations.append(
            "External <link> resource detected: inline all CSS in the 'css' field instead of "
            "loading external stylesheets or URLs."
        )
    if _RE_EXTERNAL_ATTR_URL.search(html_s):
        violations.append(
            "External URL in HTML attribute (src/action/poster/data) detected: use inline SVG, "
            "Canvas, data: URIs, or Blob URLs instead of http(s):// or /api/ URLs."
        )
    if _RE_JAVASCRIPT_URI.search(html_s):
        violations.append(
            "Forbidden 'javascript:' URI detected in HTML attribute: attach event listeners in 'js'."
        )
    if _RE_CSS_IMPORT.search(css_s) or _RE_CSS_IMPORT.search(html_s):
        violations.append(
            "Forbidden CSS '@import' detected: write all styles directly in the 'css' field."
        )
    if _RE_CSS_EXTERNAL_URL.search(css_s) or _RE_CSS_EXTERNAL_URL.search(html_s):
        violations.append(
            "External CSS url(http.../https...//api/...) detected: use CSS gradients, inline SVG, "
            "or data:/blob: URIs."
        )
    if _RE_CLOSE_SCRIPT.search(js_s):
        violations.append(
            "Forbidden '</script>' closing sequence inside 'js' field: remove raw '</script' text "
            "to prevent HTML wrapper breakout."
        )
    if _RE_CLOSE_STYLE.search(css_s):
        violations.append(
            "Forbidden '</style>' closing sequence inside 'css' field: remove raw '</style' text "
            "to prevent HTML wrapper breakout."
        )

    code_surface = "\n".join((html_s, js_s))
    if _RE_WINDOW_PARENT_TOP_OPENER.search(code_surface) or _RE_DIRECT_TOP_PARENT_ESCAPE.search(code_surface):
        violations.append(
            "Parent/top/opener DOM or navigation escape detected (e.g. top.location, "
            "parent.document, window.parent, window.top): window apps are strictly isolated "
            "from the host page."
        )
    if _RE_FRAME_ELEMENT.search(code_surface):
        violations.append(
            "Forbidden 'frameElement' access detected: window apps cannot inspect their host iframe."
        )
    if _RE_DOC_COOKIE_DOMAIN.search(code_surface):
        violations.append(
            "Forbidden 'document.cookie' or 'document.domain' access detected: sandboxed apps "
            "have no access to host cookies or domain."
        )
    if _RE_WINDOW_OPEN.search(code_surface):
        violations.append(
            "Forbidden 'window.open(...)' popup call detected: render all UI inside the app window."
        )
    if _RE_NETWORK_FETCH.search(code_surface) or _RE_NETWORK_FETCH_URL.search(code_surface):
        violations.append(
            "Forbidden 'fetch(...)' network call detected: sandboxed window apps run offline "
            "(connect-src 'none'). Keep state in memory or export via Blob downloads."
        )
    if _RE_NETWORK_APIS.search(code_surface):
        violations.append(
            "Forbidden network API detected (XMLHttpRequest/WebSocket/EventSource/sendBeacon/"
            "importScripts): window apps run strictly offline under connect-src 'none'."
        )
    if _RE_DYNAMIC_IMPORT.search(code_surface):
        violations.append(
            "Forbidden dynamic 'import(...)' detected: bundle all logic inline in the 'js' field."
        )

    if violations:
        summary = "Window app rejected by strict sandbox security policy:\n- " + "\n- ".join(violations)
        raise AppSandboxSecurityError(summary, violations=violations)

    return normalized_perms


# Minimalist HELIX dark-grid tokens matching ui.html (:root)
_BASE_APP_CSS = (
    ":root{"
    "color-scheme:dark;"
    "--bg:#000;--bg-2:#060606;--panel:#0b0b0b;--field:#111;--hover:#1d1d1d;"
    "--ink:#f3f3f3;--muted:#a9a9af;--faint:#808087;--line:#1f1f1f;--line-2:#616161;"
    "--accent:#2424ff;--accent-hi:#4141ff;--accent-ink:#8a98ff;--on-accent:#fff;"
    "--red:#ff3148;--green:#22c55e;--grid:rgba(255,255,255,.07);"
    "--f-display:'Segoe UI Variable Display','Segoe UI',system-ui,sans-serif;"
    "--f-mono:'Cascadia Code','JetBrains Mono',ui-monospace,Menlo,Consolas,monospace;"
    "}"
    "*,*::before,*::after{box-sizing:border-box}"
    "html,body{margin:0;padding:0;width:100%;height:100%;"
    "background:var(--bg);color:var(--ink);font-family:var(--f-display);"
    "-webkit-font-smoothing:antialiased}"
    "button,input,select,textarea{font:inherit;color:inherit}"
)


def render_sandboxed_app_html(
    app_or_html: dict[str, Any] | str | None = None,
    *,
    title: str | None = None,
    html: str | None = None,
    css: str = "",
    js: str = "",
    app_id: str = "preview",
    icon: str = "spark",
    width: int = 640,
    height: int = 520,
    permissions: Any = (),
) -> dict[str, Any]:
    """Wrap HTML+CSS+JS into a self-contained strict-CSP sandboxed HTML5 document."""
    if isinstance(app_or_html, dict):
        rec = app_or_html
        resolved_id = str(rec.get("app_id") or app_id)
        resolved_title = str(rec.get("title") if title is None else title)
        resolved_html = rec.get("html", "") if html is None else html
        resolved_css = rec.get("css", "") if not css else css
        resolved_js = rec.get("js", "") if not js else js
        resolved_icon = str(rec.get("icon") or icon)
        resolved_width = int(rec.get("width", width))
        resolved_height = int(rec.get("height", height))
        resolved_perms = rec.get("permissions", permissions) if not permissions else permissions
    else:
        resolved_id = app_id
        resolved_title = title if title is not None else "Window App"
        resolved_html = app_or_html if (html is None and isinstance(app_or_html, str)) else (html or "")
        resolved_css = css
        resolved_js = js
        resolved_icon = icon
        resolved_width = width
        resolved_height = height
        resolved_perms = permissions

    resolved_title = _validate_text(resolved_title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    normalized_perms = validate_app_content(
        html=resolved_html,
        css=resolved_css,
        js=resolved_js,
        permissions=resolved_perms,
    )

    escaped_title = _html.escape(resolved_title, quote=True)
    # WINDOW_APP_CSP contains single-quoted CSP keywords and zero double quotes/angle brackets;
    # keep literal single quotes inside double-quoted HTML content="..." attribute.
    escaped_csp = WINDOW_APP_CSP.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<meta http-equiv="Content-Security-Policy" content="{escaped_csp}">',
        f"<title>{escaped_title}</title>",
        f"<style>{_BASE_APP_CSS}</style>",
    ]
    if resolved_css.strip():
        parts.append(f"<style>\n{resolved_css.replace(chr(13), '')}\n</style>")
    parts.append("</head>")
    parts.append("<body>")
    parts.append(resolved_html.replace("\r\n", "\n").replace("\r", "\n"))
    if resolved_js.strip():
        parts.append("<script>")
        parts.append(resolved_js.replace("\r\n", "\n").replace("\r", "\n"))
        parts.append("</script>")
    parts.append("</body>")
    parts.append("</html>\n")

    document = "\n".join(parts)
    digest = _sha256_text(document)
    return {
        "app_id": resolved_id,
        "title": resolved_title,
        "icon": resolved_icon,
        "width": resolved_width,
        "height": resolved_height,
        "permissions": normalized_perms,
        "csp": WINDOW_APP_CSP,
        "sandbox": WINDOW_APP_SANDBOX,
        "html": document,
        "sha256": digest,
        "bytes": len(document.encode("utf-8")),
    }


def to_ui_launch_event(
    app_or_rendered: dict[str, Any],
    *,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a clean UI launch event envelope ready for ``openDesktopWindow`` or mobile modal."""
    if not isinstance(app_or_rendered, dict):
        raise ValueError("app_or_rendered must be an app record or rendered bundle dict")
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")

    app_id = _validate_app_id(str(app_or_rendered.get("app_id", "")))
    if (
        isinstance(app_or_rendered.get("html"), str)
        and app_or_rendered.get("sandbox") == WINDOW_APP_SANDBOX
        and app_or_rendered.get("csp") == WINDOW_APP_CSP
        and app_or_rendered["html"].lstrip().startswith("<!DOCTYPE html>")
    ):
        rendered = app_or_rendered
    else:
        rendered = render_sandboxed_app_html(app_or_rendered)

    width = _validate_bounded_int(
        int(app_or_rendered.get("width", rendered.get("width", 640))),
        "width",
        MIN_WINDOW_WIDTH,
        MAX_WINDOW_WIDTH,
    )
    height = _validate_bounded_int(
        int(app_or_rendered.get("height", rendered.get("height", 520))),
        "height",
        MIN_WINDOW_HEIGHT,
        MAX_WINDOW_HEIGHT,
    )
    title = str(rendered["title"])
    icon = str(app_or_rendered.get("icon") or rendered.get("icon") or "spark")
    description = str(app_or_rendered.get("description") or "")

    return {
        "type": "helix.window_app.launch",
        "schema": WINDOW_APP_LAUNCH_SCHEMA,
        "kind": "window_app",
        "action": "open_window_app",
        "app_id": app_id,
        "title": title,
        "description": description,
        "icon": icon,
        "width": width,
        "height": height,
        "open_mode": open_mode,
        "sandbox": WINDOW_APP_SANDBOX,
        "csp": WINDOW_APP_CSP,
        "srcdoc": rendered["html"],
        "render_url": f"/api/window_apps/{app_id}/render",
        "sha256": rendered["sha256"],
        "window_opts": {
            "singletonKey": f"window_app:{app_id}",
            "kind": "window_app",
            "title": title,
            "icon": icon,
            "w": width,
            "h": height,
            "sandbox": WINDOW_APP_SANDBOX,
            "allowMultiple": False,
        },
        "mobile_modal": {
            "title": title,
            "icon": icon,
            "sandbox": WINDOW_APP_SANDBOX,
        },
    }


def build_studio_3d_app(
    *,
    app_id: str = "starter-studio-3d",
    title: str = "3D Studio",
    initial_obj: str = "",
    initial_color: str = "#8a98ff",
    initial_metallic: float = 0.2,
    initial_roughness: float = 0.55,
    width: int = 780,
    height: int = 560,
) -> dict[str, Any]:
    """Build the minimalist HELIX dark-grid interactive 3D viewport/editor window app."""
    _validate_app_id(app_id)
    safe_color = initial_color if (isinstance(initial_color, str) and HEX_COLOR_RE.match(initial_color)) else "#8a98ff"
    safe_metal = max(0.0, min(1.0, float(initial_metallic)))
    safe_rough = max(0.0, min(1.0, float(initial_roughness)))
    seed_payload = json.dumps(
        {
            "obj": str(initial_obj or ""),
            "color": safe_color,
            "metallic": round(safe_metal, 3),
            "roughness": round(safe_rough, 3),
        },
        ensure_ascii=True,
    ).replace("</", "<\\/")

    spec = {
        "app_id": app_id,
        "title": title,
        "description": "Interactive 3D viewer and mesh editor with orbit/zoom, wireframe, primitives, transforms, OBJ export, and geometry inspection.",
        "icon": "cube",
        "width": width,
        "height": height,
        "permissions": ["scripts", "canvas", "forms", "downloads", "pointer"],
        "html": (
            '<main class="st3d">'
            '<header class="bar">'
            '<select id="primSel" aria-label="Primitive">'
            '<option value="box">Box</option><option value="sphere">Sphere</option>'
            '<option value="cylinder">Cylinder</option><option value="torus">Torus</option>'
            '<option value="cone">Cone</option><option value="pyramid">Pyramid</option>'
            "</select>"
            '<button id="loadPrimBtn" type="button">Load</button>'
            '<button id="wireBtn" type="button" aria-pressed="false">Wireframe</button>'
            '<button id="resetBtn" type="button">Reset View</button>'
            '<button id="descBtn" type="button">Describe</button>'
            '<button id="expObjBtn" type="button">Export OBJ</button>'
            '<span class="grow"></span>'
            '<span id="statLine" class="mono">0v / 0f</span>'
            "</header>"
            '<div class="work">'
            '<div class="stage"><canvas id="vp" width="540" height="440"></canvas></div>'
            '<aside class="side">'
            '<label>Scale <span id="scVal" class="mono">1.00</span>'
            '<input id="sc" type="range" min="0.2" max="2.5" step="0.05" value="1"></label>'
            '<label>Rotate X <span id="rxVal" class="mono">0</span>'
            '<input id="rx" type="range" min="-180" max="180" step="1" value="0"></label>'
            '<label>Rotate Y <span id="ryVal" class="mono">0</span>'
            '<input id="ry" type="range" min="-180" max="180" step="1" value="0"></label>'
            '<label>Color<input id="col" type="color" value="' + safe_color + '"></label>'
            '<label>Metallic <span id="metVal" class="mono">' + f"{safe_metal:.2f}" + "</span>"
            '<input id="met" type="range" min="0" max="1" step="0.05" value="' + f"{safe_metal:.2f}" + '"></label>'
            '<label>Roughness <span id="rghVal" class="mono">' + f"{safe_rough:.2f}" + "</span>"
            '<input id="rgh" type="range" min="0" max="1" step="0.05" value="' + f"{safe_rough:.2f}" + '"></label>'
            '<label>OBJ Input<textarea id="objIn" rows="4" placeholder="Paste .obj text..."></textarea></label>'
            '<button id="parseObjBtn" type="button">Apply OBJ</button>'
            '<pre id="descOut" class="desc mono"></pre>'
            "</aside>"
            "</div>"
            "</main>"
        ),
        "css": (
            ".st3d{display:flex;flex-direction:column;height:100%;background:var(--bg);color:var(--ink)}"
            ".bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:8px 10px;"
            "background:var(--panel);border-bottom:1px solid var(--line)}"
            ".bar button,.bar select,.side button,.side textarea{"
            "background:var(--field);border:1px solid var(--line);color:var(--ink);padding:4px 8px;font-size:12px}"
            ".bar button,.side button{cursor:pointer}"
            ".bar button:hover,.side button:hover{background:var(--hover);border-color:var(--line-2)}"
            ".bar button[aria-pressed='true']{border-color:var(--accent-ink);color:var(--accent-ink)}"
            ".grow{flex:1}"
            ".mono{font-family:var(--f-mono);font-size:11px;color:var(--muted)}"
            ".work{flex:1;display:grid;grid-template-columns:1fr 224px;min-height:0}"
            "@media(max-width:600px){.work{grid-template-columns:1fr;grid-template-rows:1fr auto}}"
            ".stage{position:relative;min-height:220px;background-color:var(--bg);"
            "background-image:linear-gradient(var(--grid) 1px,transparent 1px),"
            "linear-gradient(90deg,var(--grid) 1px,transparent 1px);background-size:28px 28px}"
            "#vp{width:100%;height:100%;display:block;cursor:grab}"
            "#vp:active{cursor:grabbing}"
            ".side{border-left:1px solid var(--line);background:var(--panel);padding:10px;"
            "display:flex;flex-direction:column;gap:8px;overflow:auto}"
            ".side label{display:flex;flex-direction:column;gap:3px;font-size:11px;color:var(--muted)}"
            ".side input[type='range']{width:100%;accent-color:var(--accent-ink)}"
            ".side input[type='color']{width:100%;height:26px;border:1px solid var(--line);background:var(--field);padding:1px}"
            ".side textarea{resize:vertical;font-family:var(--f-mono);font-size:11px}"
            ".desc{margin:0;padding:8px;background:var(--bg-2);border:1px solid var(--line);"
            "white-space:pre-wrap;word-break:break-word;min-height:64px;max-height:160px;overflow:auto}"
        ),
        "js": (
            "'use strict';\n"
            f"const SEED={seed_payload};\n"
            "const vp=document.getElementById('vp');\n"
            "const ctx=vp.getContext('2d');\n"
            "let mesh={v:[],f:[]};\n"
            "let yaw=0.65,pitch=0.45,dist=3.6,wireframe=false,drag=null;\n"
            "function hexToRgb(h){const n=parseInt(h.slice(1),16);return[(n>>16)&255,(n>>8)&255,n&255];}\n"
            "function makePrimitive(kind){\n"
            "  const v=[],f=[];\n"
            "  if(kind==='box'){\n"
            "    const h=0.5;v.push([-h,-h,-h],[h,-h,-h],[h,h,-h],[-h,h,-h],[-h,-h,h],[h,-h,h],[h,h,h],[-h,h,h]);\n"
            "    f.push([4,5,6],[4,6,7],[0,3,2],[0,2,1],[3,7,6],[3,6,2],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[0,4,7],[0,7,3]);\n"
            "  }else if(kind==='pyramid'){\n"
            "    v.push([-0.6,-0.5,-0.6],[0.6,-0.5,-0.6],[0.6,-0.5,0.6],[-0.6,-0.5,0.6],[0,0.6,0]);\n"
            "    f.push([0,1,2],[0,2,3],[0,4,1],[1,4,2],[2,4,3],[3,4,0]);\n"
            "  }else if(kind==='cone'){\n"
            "    const seg=20;v.push([0,0.6,0],[0,-0.6,0]);\n"
            "    for(let i=0;i<seg;i++){const a=2*Math.PI*i/seg;v.push([0.6*Math.cos(a),-0.6,0.6*Math.sin(a)]);}\n"
            "    for(let i=0;i<seg;i++){const n=(i+1)%seg;f.push([0,2+n,2+i],[1,2+i,2+n]);}\n"
            "  }else if(kind==='cylinder'){\n"
            "    const seg=20;v.push([0,0.6,0],[0,-0.6,0]);\n"
            "    for(let i=0;i<seg;i++){const a=2*Math.PI*i/seg;v.push([0.5*Math.cos(a),0.6,0.5*Math.sin(a)]);}\n"
            "    for(let i=0;i<seg;i++){const a=2*Math.PI*i/seg;v.push([0.5*Math.cos(a),-0.6,0.5*Math.sin(a)]);}\n"
            "    for(let i=0;i<seg;i++){const n=(i+1)%seg;const ti=2+i,tn=2+n,bi=2+seg+i,bn=2+seg+n;\n"
            "      f.push([0,tn,ti],[1,bi,bn],[ti,tn,bn],[ti,bn,bi]);}\n"
            "  }else if(kind==='torus'){\n"
            "    const U=20,V=12,R=0.58,r=0.22;\n"
            "    for(let i=0;i<U;i++){const u=2*Math.PI*i/U;for(let j=0;j<V;j++){const w=2*Math.PI*j/V;\n"
            "      const rad=R+r*Math.cos(w);v.push([rad*Math.cos(u),r*Math.sin(w),rad*Math.sin(u)]);}}\n"
            "    for(let i=0;i<U;i++){const inx=(i+1)%U;for(let j=0;j<V;j++){const jnx=(j+1)%V;\n"
            "      const a=i*V+j,b=i*V+jnx,c=inx*V+jnx,d=inx*V+j;f.push([a,b,c],[a,c,d]);}}\n"
            "  }else{\n"
            "    const rings=10,seg=18,r=0.65;v.push([0,r,0]);\n"
            "    for(let j=1;j<rings;j++){const ph=Math.PI*j/rings;const y=r*Math.cos(ph),rr=r*Math.sin(ph);\n"
            "      for(let i=0;i<seg;i++){const th=2*Math.PI*i/seg;v.push([rr*Math.cos(th),y,rr*Math.sin(th)]);}}\n"
            "    const sp=v.length;v.push([0,-r,0]);\n"
            "    for(let i=0;i<seg;i++){const n=(i+1)%seg;f.push([0,1+n,1+i]);}\n"
            "    for(let j=0;j<rings-2;j++){const r0=1+j*seg,r1=1+(j+1)*seg;\n"
            "      for(let i=0;i<seg;i++){const n=(i+1)%seg;f.push([r0+i,r0+n,r1+n],[r0+i,r1+n,r1+i]);}}\n"
            "    const rl=1+(rings-2)*seg;for(let i=0;i<seg;i++){const n=(i+1)%seg;f.push([sp,rl+i,rl+n]);}\n"
            "  }\n"
            "  return{v,f};\n"
            "}\n"
            "function parseObjText(text){\n"
            "  const v=[],f=[];\n"
            "  for(const raw of String(text||'').split(/\\r?\\n/)){\n"
            "    const ln=raw.trim();if(!ln||ln[0]==='#')continue;\n"
            "    const p=ln.split(/\\s+/);\n"
            "    if(p[0]==='v'&&p.length>=4){v.push([+p[1],+p[2],+p[3]]);}\n"
            "    else if(p[0]==='f'&&p.length>=4){\n"
            "      const idx=p.slice(1).map(t=>{const k=parseInt(t.split('/')[0],10);return k<0?v.length+k:k-1;});\n"
            "      for(let i=1;i+1<idx.length;i++)f.push([idx[0],idx[i],idx[i+1]]);\n"
            "    }\n"
            "  }\n"
            "  return v.length&&f.length?{v,f}:null;\n"
            "}\n"
            "function transformedVerts(){\n"
            "  const s=Number(document.getElementById('sc').value)||1;\n"
            "  const rx=(Number(document.getElementById('rx').value)||0)*Math.PI/180;\n"
            "  const ry=(Number(document.getElementById('ry').value)||0)*Math.PI/180;\n"
            "  const cx=Math.cos(rx),sx=Math.sin(rx),cy=Math.cos(ry),sy=Math.sin(ry);\n"
            "  return mesh.v.map(([x,y,z])=>{\n"
            "    x*=s;y*=s;z*=s;\n"
            "    const y1=y*cx-z*sx,z1=y*sx+z*cx;\n"
            "    return[x*cy+z1*sy,y1,-x*sy+z1*cy];\n"
            "  });\n"
            "}\n"
            "function computeMetrics(){\n"
            "  const vs=transformedVerts();\n"
            "  if(!vs.length)return 'empty mesh';\n"
            "  let mn=[Infinity,Infinity,Infinity],mx=[-Infinity,-Infinity,-Infinity];\n"
            "  for(const p of vs){for(let k=0;k<3;k++){if(p[k]<mn[k])mn[k]=p[k];if(p[k]>mx[k])mx[k]=p[k];}}\n"
            "  const sz=[mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2]];\n"
            "  const m=Math.max(sz[0],sz[1],sz[2],1e-6);\n"
            "  let area=0,vol=0;\n"
            "  for(const [a,b,c] of mesh.f){\n"
            "    const p=vs[a],q=vs[b],r=vs[c];if(!p||!q||!r)continue;\n"
            "    const ux=q[0]-p[0],uy=q[1]-p[1],uz=q[2]-p[2];\n"
            "    const vx=r[0]-p[0],vy=r[1]-p[1],vz=r[2]-p[2];\n"
            "    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;\n"
            "    area+=0.5*Math.hypot(nx,ny,nz);\n"
            "    vol+=(p[0]*(q[1]*r[2]-q[2]*r[1])-p[1]*(q[0]*r[2]-q[2]*r[0])+p[2]*(q[0]*r[1]-q[1]*r[0]))/6;\n"
            "  }\n"
            "  return `vertices: ${vs.length}\\nfaces: ${mesh.f.length}\\nsize: ${sz.map(v=>v.toFixed(3)).join(' x ')}\\n`+\n"
            "    `ratio: ${sz.map(v=>(v/m).toFixed(2)).join(':')}\\narea: ${area.toFixed(3)}\\nvolume: ${Math.abs(vol).toFixed(3)}`;\n"
            "}\n"
            "function exportObj(){\n"
            "  const vs=transformedVerts();\n"
            "  const lines=['# OBJ Export'];\n"
            "  for(const p of vs)lines.push(`v ${p[0].toFixed(6)} ${p[1].toFixed(6)} ${p[2].toFixed(6)}`);\n"
            "  for(const t of mesh.f)lines.push(`f ${t[0]+1} ${t[1]+1} ${t[2]+1}`);\n"
            "  return lines.join('\\n')+'\\n';\n"
            "}\n"
            "function render(){\n"
            "  const dpr=window.devicePixelRatio||1;\n"
            "  const w=Math.max(120,vp.clientWidth|0),h=Math.max(120,vp.clientHeight|0);\n"
            "  if(vp.width!==w*dpr||vp.height!==h*dpr){vp.width=w*dpr;vp.height=h*dpr;}\n"
            "  ctx.setTransform(dpr,0,0,dpr,0,0);\n"
            "  ctx.clearRect(0,0,w,h);\n"
            "  const vs=transformedVerts();\n"
            "  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);\n"
            "  const fscale=Math.min(w,h)*0.78;\n"
            "  const cam=vs.map(([x,y,z])=>{\n"
            "    const x1=x*cy-z*sy,z1=x*sy+z*cy;\n"
            "    const y2=y*cp-z1*sp,z2=y*sp+z1*cp+dist;\n"
            "    const inv=fscale/Math.max(0.2,z2);\n"
            "    return[w*0.5+x1*inv,h*0.5-y2*inv,z2,x1,y2,z1];\n"
            "  });\n"
            "  const rgb=hexToRgb(document.getElementById('col').value);\n"
            "  const met=Number(document.getElementById('met').value);\n"
            "  const rgh=Number(document.getElementById('rgh').value);\n"
            "  const tris=[];\n"
            "  for(const [a,b,c] of mesh.f){\n"
            "    const pa=cam[a],pb=cam[b],pc=cam[c];if(!pa||!pb||!pc)continue;\n"
            "    const ux=pb[3]-pa[3],uy=pb[4]-pa[4],uz=pb[5]-pa[5];\n"
            "    const vx=pc[3]-pa[3],vy=pc[4]-pa[4],vz=pc[5]-pa[5];\n"
            "    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;\n"
            "    const nl=Math.hypot(nx,ny,nz)||1;\n"
            "    const dot=Math.max(0.12,(nx*0.4+ny*0.7+nz*0.6)/nl);\n"
            "    const spec=Math.pow(Math.max(0,dot),2+(1-rgh)*14)*met*0.45;\n"
            "    tris.push({pa,pb,pc,z:(pa[2]+pb[2]+pc[2])/3,dot,spec});\n"
            "  }\n"
            "  tris.sort((a,b)=>b.z-a.z);\n"
            "  for(const t of tris){\n"
            "    ctx.beginPath();ctx.moveTo(t.pa[0],t.pa[1]);ctx.lineTo(t.pb[0],t.pb[1]);ctx.lineTo(t.pc[0],t.pc[1]);ctx.closePath();\n"
            "    if(!wireframe){\n"
            "      const k=0.22+0.78*t.dot;\n"
            "      const r=Math.min(255,Math.round(rgb[0]*k+255*t.spec));\n"
            "      const g=Math.min(255,Math.round(rgb[1]*k+255*t.spec));\n"
            "      const b=Math.min(255,Math.round(rgb[2]*k+255*t.spec));\n"
            "      ctx.fillStyle=`rgb(${r},${g},${b})`;ctx.fill();\n"
            "      ctx.strokeStyle='rgba(255,255,255,0.08)';ctx.lineWidth=0.6;ctx.stroke();\n"
            "    }else{\n"
            "      ctx.strokeStyle=document.getElementById('col').value;ctx.lineWidth=1;ctx.stroke();\n"
            "    }\n"
            "  }\n"
            "  document.getElementById('statLine').textContent=`${mesh.v.length}v / ${mesh.f.length}f`;\n"
            "}\n"
            "vp.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};vp.setPointerCapture(e.pointerId);});\n"
            "vp.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag.x)*0.01;pitch=Math.max(-1.45,Math.min(1.45,pitch+(e.clientY-drag.y)*0.01));drag={x:e.clientX,y:e.clientY};render();});\n"
            "vp.addEventListener('pointerup',()=>{drag=null;});\n"
            "vp.addEventListener('wheel',e=>{e.preventDefault();dist=Math.max(1.2,Math.min(12,dist+e.deltaY*0.004));render();},{passive:false});\n"
            "document.getElementById('loadPrimBtn').onclick=()=>{mesh=makePrimitive(document.getElementById('primSel').value);render();};\n"
            "document.getElementById('wireBtn').onclick=e=>{wireframe=!wireframe;e.target.setAttribute('aria-pressed',String(wireframe));render();};\n"
            "document.getElementById('resetBtn').onclick=()=>{yaw=0.65;pitch=0.45;dist=3.6;document.getElementById('sc').value='1';document.getElementById('rx').value='0';document.getElementById('ry').value='0';syncLabels();render();};\n"
            "document.getElementById('descBtn').onclick=()=>{document.getElementById('descOut').textContent=computeMetrics();};\n"
            "document.getElementById('parseObjBtn').onclick=()=>{const m=parseObjText(document.getElementById('objIn').value);if(m){mesh=m;render();document.getElementById('descOut').textContent=computeMetrics();}};\n"
            "document.getElementById('expObjBtn').onclick=()=>{const blob=new Blob([exportObj()],{type:'text/plain'});const u=URL.createObjectURL(blob);const a=document.createElement('a');a.href=u;a.download='model.obj';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};\n"
            "function syncLabels(){\n"
            "  document.getElementById('scVal').textContent=Number(document.getElementById('sc').value).toFixed(2);\n"
            "  document.getElementById('rxVal').textContent=document.getElementById('rx').value;\n"
            "  document.getElementById('ryVal').textContent=document.getElementById('ry').value;\n"
            "  document.getElementById('metVal').textContent=Number(document.getElementById('met').value).toFixed(2);\n"
            "  document.getElementById('rghVal').textContent=Number(document.getElementById('rgh').value).toFixed(2);\n"
            "}\n"
            "for(const id of ['sc','rx','ry','col','met','rgh'])document.getElementById(id).addEventListener('input',()=>{syncLabels();render();});\n"
            "window.addEventListener('resize',render);\n"
            "mesh=(SEED.obj&&parseObjText(SEED.obj))||makePrimitive('box');\n"
            "if(SEED.obj)document.getElementById('objIn').value=SEED.obj;\n"
            "syncLabels();render();document.getElementById('descOut').textContent=computeMetrics();\n"
        ),
    }
    validate_app_content(
        html=spec["html"],
        css=spec["css"],
        js=spec["js"],
        permissions=spec["permissions"],
    )
    return spec


def build_starter_app(
    template: str,
    *,
    app_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Build one of the minimalist starter window apps: calculator, synth, kanban, studio_3d."""
    key = str(template or "").strip().lower()
    if key == "studio_3d":
        return build_studio_3d_app(
            app_id=app_id or "starter-studio-3d",
            title=title or "3D Studio",
        )
    if key == "calculator":
        spec = {
            "app_id": app_id or "starter-calculator",
            "title": title or "Calculator",
            "description": "Scientific calculator with expression parser, memory registers, and tape history.",
            "icon": "grid",
            "width": 400,
            "height": 580,
            "permissions": ["scripts", "keyboard"],
            "html": (
                '<main class="calc-shell">'
                '<div class="calc-top">'
                '<div id="memBadge" class="mem-badge">M 0</div>'
                '<div id="expr" class="expr" aria-live="polite"></div>'
                '<input id="disp" class="disp" type="text" value="0" aria-label="Display" readonly>'
                "</div>"
                '<div class="pad" id="pad">'
                '<button data-act="mc">MC</button><button data-act="mr">MR</button>'
                '<button data-act="mplus">M+</button><button data-act="mminus">M-</button>'
                '<button data-act="clr" class="warn">AC</button>'
                '<button data-fn="sin">sin</button><button data-fn="cos">cos</button>'
                '<button data-fn="tan">tan</button><button data-fn="sqrt">sqrt</button>'
                '<button data-act="back">DEL</button>'
                '<button data-tok="(">(</button><button data-tok=")">)</button>'
                '<button data-tok="^">x^y</button><button data-fn="ln">ln</button>'
                '<button data-tok="/">/</button>'
                '<button data-tok="7" class="num">7</button><button data-tok="8" class="num">8</button>'
                '<button data-tok="9" class="num">9</button><button data-tok="pi">pi</button>'
                '<button data-tok="*">*</button>'
                '<button data-tok="4" class="num">4</button><button data-tok="5" class="num">5</button>'
                '<button data-tok="6" class="num">6</button><button data-tok="e">e</button>'
                '<button data-tok="-">-</button>'
                '<button data-tok="1" class="num">1</button><button data-tok="2" class="num">2</button>'
                '<button data-tok="3" class="num">3</button><button data-fn="fact">n!</button>'
                '<button data-tok="+">+</button>'
                '<button data-tok="0" class="num wide">0</button><button data-tok="." class="num">.</button>'
                '<button data-act="eval" class="eq wide">=</button>'
                "</div>"
                '<section class="tape"><h3>History</h3><ul id="tapeList"></ul></section>'
                "</main>"
            ),
            "css": (
                ".calc-shell{display:flex;flex-direction:column;height:100%;padding:12px;gap:10px;background:var(--bg)}"
                ".calc-top{background:var(--panel);border:1px solid var(--line);padding:10px 12px}"
                ".mem-badge{font-family:var(--f-mono);font-size:11px;color:var(--accent-ink);margin-bottom:4px}"
                ".expr{min-height:18px;font-family:var(--f-mono);font-size:12px;color:var(--muted);text-align:right;word-break:break-all}"
                ".disp{width:100%;background:transparent;border:none;outline:none;font-family:var(--f-mono);font-size:26px;"
                "font-weight:600;text-align:right;color:var(--ink)}"
                ".pad{display:grid;grid-template-columns:repeat(5,1fr);gap:5px}"
                ".pad button{padding:10px 4px;border:1px solid var(--line);background:var(--panel);"
                "cursor:pointer;font-family:var(--f-mono);font-size:12px}"
                ".pad button:hover{background:var(--hover);border-color:var(--line-2)}"
                ".pad button.num{background:var(--field)}"
                ".pad button.warn{border-color:var(--red);color:var(--red)}"
                ".pad button.eq{background:var(--accent);border-color:var(--accent-hi);color:var(--on-accent)}"
                ".pad button.wide{grid-column:span 2}"
                ".tape{flex:1;overflow:auto;background:var(--panel);border:1px solid var(--line);padding:8px 10px}"
                ".tape h3{margin:0 0 6px;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}"
                "#tapeList{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:4px;font-family:var(--f-mono);font-size:12px}"
                "#tapeList li{display:flex;justify-content:space-between;color:var(--muted);cursor:pointer;padding:2px 4px}"
                "#tapeList li:hover{background:var(--hover);color:var(--ink)}"
            ),
            "js": (
                "'use strict';\n"
                "let buffer='';let memory=0;\n"
                "const disp=document.getElementById('disp');\n"
                "const exprEl=document.getElementById('expr');\n"
                "const memBadge=document.getElementById('memBadge');\n"
                "const tapeList=document.getElementById('tapeList');\n"
                "function fact(n){if(n<0||!Number.isInteger(n)||n>170)throw new Error('Range');let r=1;for(let i=2;i<=n;i++)r*=i;return r;}\n"
                "function tokenize(src){\n"
                "  const out=[];let i=0;\n"
                "  while(i<src.length){\n"
                "    const c=src[i];\n"
                "    if(/\\s/.test(c)){i++;continue;}\n"
                "    if(/[0-9.]/.test(c)){let s=c;i++;while(i<src.length&&/[0-9.]/.test(src[i]))s+=src[i++];out.push({t:'num',v:parseFloat(s)});continue;}\n"
                "    if(/[a-z]/i.test(c)){let s=c;i++;while(i<src.length&&/[a-z]/i.test(src[i]))s+=src[i++];out.push({t:'id',v:s.toLowerCase()});continue;}\n"
                "    if('+-*/^()'.includes(c)){out.push({t:'op',v:c});i++;continue;}\n"
                "    throw new Error('Bad token');\n"
                "  }\n"
                "  return out;\n"
                "}\n"
                "function evalExpr(src){\n"
                "  const toks=tokenize(src);let pos=0;\n"
                "  const peek=()=>toks[pos];const take=()=>toks[pos++];\n"
                "  function parseAdd(){let v=parseMul();while(peek()&&peek().t==='op'&&(peek().v==='+'||peek().v==='-')){const op=take().v;const r=parseMul();v=op==='+'?v+r:v-r;}return v;}\n"
                "  function parseMul(){let v=parsePow();while(peek()&&peek().t==='op'&&(peek().v==='*'||peek().v==='/')){const op=take().v;const r=parsePow();if(op==='/'&&r===0)throw new Error('Div0');v=op==='*'?v*r:v/r;}return v;}\n"
                "  function parsePow(){let v=parseUnary();if(peek()&&peek().t==='op'&&peek().v==='^'){take();v=Math.pow(v,parsePow());}return v;}\n"
                "  function parseUnary(){if(peek()&&peek().t==='op'&&peek().v==='-'){take();return -parseUnary();}if(peek()&&peek().t==='op'&&peek().v==='+'){take();return parseUnary();}return parseAtom();}\n"
                "  function parseAtom(){\n"
                "    const t=take();if(!t)throw new Error('Syntax');\n"
                "    if(t.t==='num')return t.v;\n"
                "    if(t.t==='op'&&t.v==='('){const v=parseAdd();const cl=take();if(!cl||cl.v!==')')throw new Error('Unclosed');return v;}\n"
                "    if(t.t==='id'){\n"
                "      if(t.v==='pi')return Math.PI;if(t.v==='e')return Math.E;\n"
                "      const op=take();if(!op||op.v!=='(')throw new Error('Fn(');\n"
                "      const a=parseAdd();const cl=take();if(!cl||cl.v!==')')throw new Error('Fn)');\n"
                "      if(t.v==='sin')return Math.sin(a);if(t.v==='cos')return Math.cos(a);if(t.v==='tan')return Math.tan(a);\n"
                "      if(t.v==='sqrt')return Math.sqrt(a);if(t.v==='ln')return Math.log(a);if(t.v==='fact')return fact(a);\n"
                "      throw new Error('Unknown fn');\n"
                "    }\n"
                "    throw new Error('Syntax');\n"
                "  }\n"
                "  const res=parseAdd();if(pos!==toks.length||!Number.isFinite(res))throw new Error('Invalid');return res;\n"
                "}\n"
                "function render(){disp.value=buffer||'0';memBadge.textContent='M '+Number(memory.toFixed(6));}\n"
                "function pushTape(e,r){const li=document.createElement('li');const s1=document.createElement('span');s1.textContent=e;const s2=document.createElement('strong');s2.textContent=r;li.append(s1,s2);li.onclick=()=>{buffer=String(r);render();};tapeList.prepend(li);}\n"
                "function compute(){if(!buffer)return;try{const r=evalExpr(buffer);const f=String(Number(r.toPrecision(12)));exprEl.textContent=buffer+' =';pushTape(buffer,f);buffer=f;render();}catch(err){exprEl.textContent='Error: '+err.message;}}\n"
                "document.getElementById('pad').addEventListener('click',ev=>{\n"
                "  const b=ev.target.closest('button');if(!b)return;\n"
                "  if(b.dataset.tok){buffer+=b.dataset.tok;render();}\n"
                "  else if(b.dataset.fn){buffer+=b.dataset.fn+'(';render();}\n"
                "  else if(b.dataset.act==='clr'){buffer='';exprEl.textContent='';render();}\n"
                "  else if(b.dataset.act==='back'){buffer=buffer.slice(0,-1);render();}\n"
                "  else if(b.dataset.act==='eval'){compute();}\n"
                "  else if(b.dataset.act==='mc'){memory=0;render();}\n"
                "  else if(b.dataset.act==='mr'){buffer+=String(memory);render();}\n"
                "  else if(b.dataset.act==='mplus'){memory+=Number(disp.value)||0;render();}\n"
                "  else if(b.dataset.act==='mminus'){memory-=Number(disp.value)||0;render();}\n"
                "});\n"
                "window.addEventListener('keydown',ev=>{\n"
                "  if('0123456789+-*/^().'.includes(ev.key)){buffer+=ev.key;render();}\n"
                "  else if(ev.key==='Enter'){ev.preventDefault();compute();}\n"
                "  else if(ev.key==='Backspace'){buffer=buffer.slice(0,-1);render();}\n"
                "  else if(ev.key==='Escape'){buffer='';exprEl.textContent='';render();}\n"
                "});\n"
                "render();\n"
            ),
        }
    elif key == "synth":
        spec = {
            "app_id": app_id or "starter-synth",
            "title": title or "Synthesizer",
            "description": "WebAudio polyphonic synthesizer with Canvas oscilloscope, ADSR envelope, lowpass filter, and keyboard.",
            "icon": "music",
            "width": 680,
            "height": 480,
            "permissions": ["scripts", "canvas", "webaudio", "keyboard"],
            "html": (
                '<main class="synth">'
                '<header class="top"><h1>Synthesizer</h1>'
                '<button id="arpBtn" type="button">Arpeggio</button></header>'
                '<canvas id="scope" width="620" height="120"></canvas>'
                '<section class="knobs">'
                '<label>Waveform<select id="wave"><option value="sawtooth">Sawtooth</option>'
                '<option value="triangle">Triangle</option><option value="sine">Sine</option>'
                '<option value="square">Square</option></select></label>'
                '<label>Cutoff <span id="cutVal">2400 Hz</span><input id="cutoff" type="range" min="180" max="8000" value="2400"></label>'
                '<label>Attack <span id="atkVal">0.02s</span><input id="attack" type="range" min="0.005" max="0.5" step="0.005" value="0.02"></label>'
                '<label>Release <span id="relVal">0.35s</span><input id="release" type="range" min="0.05" max="1.5" step="0.05" value="0.35"></label>'
                "</section>"
                '<section id="keys" class="keys" aria-label="Piano keyboard"></section>'
                '<footer class="hint">Keys: A W S E D F T G Y H U J K</footer>'
                "</main>"
            ),
            "css": (
                ".synth{display:flex;flex-direction:column;height:100%;padding:12px;gap:10px;background:var(--bg)}"
                ".top{display:flex;justify-content:space-between;align-items:center}"
                ".top h1{margin:0;font-size:14px;font-weight:600;color:var(--ink)}"
                "#arpBtn{padding:5px 10px;border:1px solid var(--line-2);background:var(--field);color:var(--ink);cursor:pointer;font-size:12px}"
                "#arpBtn:hover{background:var(--hover)}"
                "#scope{width:100%;height:120px;background:var(--bg-2);border:1px solid var(--line)}"
                ".knobs{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;background:var(--panel);padding:10px;border:1px solid var(--line)}"
                ".knobs label{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)}"
                ".knobs select{background:var(--field);border:1px solid var(--line);padding:4px}"
                ".knobs input[type='range']{accent-color:var(--accent-ink)}"
                ".keys{flex:1;display:flex;gap:3px;align-items:stretch;min-height:140px}"
                ".key{flex:1;border:1px solid var(--line);background:var(--ink);color:var(--bg);"
                "display:flex;flex-direction:column;justify-content:flex-end;align-items:center;padding-bottom:8px;"
                "cursor:pointer;font-family:var(--f-mono);font-size:10px;font-weight:600;user-select:none}"
                ".key.sharp{background:var(--panel);color:var(--ink);height:66%}"
                ".key.active{background:var(--accent);color:var(--on-accent)}"
                ".hint{font-family:var(--f-mono);font-size:11px;color:var(--faint);text-align:center}"
            ),
            "js": (
                "'use strict';\n"
                "const NOTES=[\n"
                "  ['C4',261.63,'a',false],['C#4',277.18,'w',true],['D4',293.66,'s',false],\n"
                "  ['D#4',311.13,'e',true],['E4',329.63,'d',false],['F4',349.23,'f',false],\n"
                "  ['F#4',369.99,'t',true],['G4',392.00,'g',false],['G#4',415.30,'y',true],\n"
                "  ['A4',440.00,'h',false],['A#4',466.16,'u',true],['B4',493.88,'j',false],\n"
                "  ['C5',523.25,'k',false]\n"
                "];\n"
                "let ctx=null,analyser=null,master=null;\n"
                "function ensureAudio(){\n"
                "  if(!ctx){\n"
                "    const AC=window.AudioContext||window.webkitAudioContext;\n"
                "    ctx=new AC();analyser=ctx.createAnalyser();analyser.fftSize=512;\n"
                "    master=ctx.createGain();master.gain.value=0.35;\n"
                "    master.connect(analyser);analyser.connect(ctx.destination);\n"
                "  }\n"
                "  if(ctx.state==='suspended')ctx.resume();\n"
                "}\n"
                "function playNote(freq,el){\n"
                "  ensureAudio();\n"
                "  const now=ctx.currentTime;\n"
                "  const osc=ctx.createOscillator();\n"
                "  const flt=ctx.createBiquadFilter();\n"
                "  const env=ctx.createGain();\n"
                "  osc.type=document.getElementById('wave').value;\n"
                "  osc.frequency.setValueAtTime(freq,now);\n"
                "  flt.type='lowpass';\n"
                "  flt.frequency.setValueAtTime(Number(document.getElementById('cutoff').value),now);\n"
                "  const atk=Number(document.getElementById('attack').value);\n"
                "  const rel=Number(document.getElementById('release').value);\n"
                "  env.gain.setValueAtTime(0.0001,now);\n"
                "  env.gain.exponentialRampToValueAtTime(0.9,now+atk);\n"
                "  env.gain.exponentialRampToValueAtTime(0.0001,now+atk+rel);\n"
                "  osc.connect(flt);flt.connect(env);env.connect(master);\n"
                "  osc.start(now);osc.stop(now+atk+rel+0.03);\n"
                "  if(el){el.classList.add('active');setTimeout(()=>el.classList.remove('active'),180);}\n"
                "}\n"
                "const keysEl=document.getElementById('keys');\n"
                "const byKey=new Map();\n"
                "for(const [name,freq,k,sharp] of NOTES){\n"
                "  const b=document.createElement('button');\n"
                "  b.type='button';b.className='key'+(sharp?' sharp':'');\n"
                "  b.textContent=name+' '+k.toUpperCase();\n"
                "  b.addEventListener('pointerdown',()=>playNote(freq,b));\n"
                "  keysEl.append(b);byKey.set(k,{freq,b});\n"
                "}\n"
                "window.addEventListener('keydown',ev=>{const hit=byKey.get(ev.key.toLowerCase());if(hit&&!ev.repeat)playNote(hit.freq,hit.b);});\n"
                "document.getElementById('cutoff').oninput=e=>{document.getElementById('cutVal').textContent=e.target.value+' Hz';};\n"
                "document.getElementById('attack').oninput=e=>{document.getElementById('atkVal').textContent=e.target.value+'s';};\n"
                "document.getElementById('release').oninput=e=>{document.getElementById('relVal').textContent=e.target.value+'s';};\n"
                "document.getElementById('arpBtn').onclick=()=>{\n"
                "  [0,4,7,12,7,4].forEach((idx,step)=>setTimeout(()=>{const n=NOTES[idx];playNote(n[1],keysEl.children[idx]);},step*150));\n"
                "};\n"
                "const canvas=document.getElementById('scope');const g=canvas.getContext('2d');\n"
                "function draw(){\n"
                "  requestAnimationFrame(draw);\n"
                "  g.fillStyle='#060606';g.fillRect(0,0,canvas.width,canvas.height);\n"
                "  g.strokeStyle='#8a98ff';g.lineWidth=1.5;g.beginPath();\n"
                "  if(analyser){\n"
                "    const buf=new Uint8Array(analyser.fftSize);analyser.getByteTimeDomainData(buf);\n"
                "    for(let i=0;i<buf.length;i++){const x=(i/buf.length)*canvas.width;const y=(buf[i]/255)*canvas.height;if(i===0)g.moveTo(x,y);else g.lineTo(x,y);}\n"
                "  }else{g.moveTo(0,canvas.height/2);g.lineTo(canvas.width,canvas.height/2);}\n"
                "  g.stroke();\n"
                "}\n"
                "draw();\n"
            ),
        }
    elif key == "kanban":
        spec = {
            "app_id": app_id or "starter-kanban",
            "title": title or "Kanban Board",
            "description": "Kanban board with add/move/delete cards, priority tags, filter, and JSON export.",
            "icon": "layers",
            "width": 780,
            "height": 540,
            "permissions": ["scripts", "forms", "downloads"],
            "html": (
                '<main class="kb">'
                '<header class="kb-bar">'
                '<form id="addForm" class="kb-form">'
                '<input id="cardTitle" type="text" placeholder="Task title" maxlength="120" required>'
                '<select id="cardPrio"><option value="normal">Normal</option><option value="high">High</option><option value="low">Low</option></select>'
                '<button type="submit">Add</button>'
                "</form>"
                '<input id="filterBox" type="search" placeholder="Filter">'
                '<button id="exportBtn" type="button">Export JSON</button>'
                "</header>"
                '<section class="cols" id="cols">'
                '<div class="col" data-col="backlog"><h2>Backlog <span class="cnt" id="cnt-backlog">0</span></h2><div class="list" id="col-backlog"></div></div>'
                '<div class="col" data-col="doing"><h2>In Progress <span class="cnt" id="cnt-doing">0</span></h2><div class="list" id="col-doing"></div></div>'
                '<div class="col" data-col="done"><h2>Done <span class="cnt" id="cnt-done">0</span></h2><div class="list" id="col-done"></div></div>'
                "</section>"
                "</main>"
            ),
            "css": (
                ".kb{display:flex;flex-direction:column;height:100%;padding:12px;gap:10px;background:var(--bg)}"
                ".kb-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}"
                ".kb-form{display:flex;flex:1;gap:6px;min-width:240px}"
                ".kb-bar input,.kb-bar select{background:var(--field);border:1px solid var(--line);padding:6px 9px;font-size:12px}"
                ".kb-form input{flex:1}"
                ".kb-bar button{background:var(--field);border:1px solid var(--line-2);padding:6px 10px;color:var(--ink);cursor:pointer;font-size:12px}"
                ".kb-bar button:hover{background:var(--hover)}"
                ".cols{flex:1;display:grid;grid-template-columns:repeat(3,1fr);gap:8px;min-height:0}"
                ".col{display:flex;flex-direction:column;background:var(--panel);border:1px solid var(--line);padding:9px;min-height:0}"
                ".col h2{margin:0 0 8px;font-size:12px;font-weight:600;display:flex;justify-content:space-between;align-items:center;color:var(--ink)}"
                ".cnt{font-family:var(--f-mono);font-size:11px;color:var(--muted)}"
                ".list{flex:1;overflow:auto;display:flex;flex-direction:column;gap:6px}"
                ".card{background:var(--field);border:1px solid var(--line);padding:8px;display:flex;flex-direction:column;gap:6px}"
                ".card-top{display:flex;justify-content:space-between;gap:6px;align-items:flex-start;font-size:12px}"
                ".tag{font-family:var(--f-mono);font-size:10px;padding:1px 5px;border:1px solid var(--line);text-transform:uppercase}"
                ".tag-high{border-color:var(--red);color:var(--red)}.tag-normal{border-color:var(--accent-ink);color:var(--accent-ink)}.tag-low{color:var(--muted)}"
                ".card-acts{display:flex;gap:4px;justify-content:flex-end}"
                ".card-acts button{background:var(--panel);border:1px solid var(--line);padding:2px 6px;font-family:var(--f-mono);font-size:11px;cursor:pointer}"
            ),
            "js": (
                "'use strict';\n"
                "const COLS=['backlog','doing','done'];\n"
                "let seq=4;\n"
                "let cards=[\n"
                "  {id:1,title:'Define task',prio:'high',col:'backlog'},\n"
                "  {id:2,title:'Implement feature',prio:'normal',col:'doing'},\n"
                "  {id:3,title:'Verify tests',prio:'low',col:'done'}\n"
                "];\n"
                "function render(){\n"
                "  const q=(document.getElementById('filterBox').value||'').trim().toLowerCase();\n"
                "  for(const col of COLS){\n"
                "    const el=document.getElementById('col-'+col);el.textContent='';\n"
                "    const items=cards.filter(c=>c.col===col&&(!q||c.title.toLowerCase().includes(q)));\n"
                "    document.getElementById('cnt-'+col).textContent=String(items.length);\n"
                "    for(const c of items){\n"
                "      const card=document.createElement('article');card.className='card';\n"
                "      const top=document.createElement('div');top.className='card-top';\n"
                "      const title=document.createElement('span');title.textContent=c.title;\n"
                "      const tag=document.createElement('span');tag.className='tag tag-'+c.prio;tag.textContent=c.prio;\n"
                "      top.append(title,tag);\n"
                "      const acts=document.createElement('div');acts.className='card-acts';\n"
                "      const idx=COLS.indexOf(c.col);\n"
                "      if(idx>0){const l=document.createElement('button');l.type='button';l.textContent='<';l.onclick=()=>{c.col=COLS[idx-1];render();};acts.append(l);}\n"
                "      if(idx<COLS.length-1){const r=document.createElement('button');r.type='button';r.textContent='>';r.onclick=()=>{c.col=COLS[idx+1];render();};acts.append(r);}\n"
                "      const d=document.createElement('button');d.type='button';d.textContent='x';d.onclick=()=>{cards=cards.filter(x=>x.id!==c.id);render();};acts.append(d);\n"
                "      card.append(top,acts);el.append(card);\n"
                "    }\n"
                "  }\n"
                "}\n"
                "document.getElementById('addForm').addEventListener('submit',ev=>{\n"
                "  ev.preventDefault();\n"
                "  const inp=document.getElementById('cardTitle');\n"
                "  const text=inp.value.trim();if(!text)return;\n"
                "  cards.unshift({id:seq++,title:text,prio:document.getElementById('cardPrio').value,col:'backlog'});\n"
                "  inp.value='';render();\n"
                "});\n"
                "document.getElementById('filterBox').addEventListener('input',render);\n"
                "document.getElementById('exportBtn').addEventListener('click',()=>{\n"
                "  const blob=new Blob([JSON.stringify(cards,null,2)],{type:'application/json'});\n"
                "  const url=URL.createObjectURL(blob);\n"
                "  const a=document.createElement('a');a.href=url;a.download='kanban-board.json';a.click();\n"
                "  setTimeout(()=>URL.revokeObjectURL(url),1000);\n"
                "});\n"
                "render();\n"
            ),
        }
    else:
        raise ValueError(
            f"Unknown starter app template {template!r}. Valid templates: {', '.join(STARTER_APP_TEMPLATES)}."
        )

    _validate_app_id(spec["app_id"])
    validate_app_content(
        html=spec["html"],
        css=spec["css"],
        js=spec["js"],
        permissions=spec["permissions"],
    )
    return spec


class AgentWindowAppRegistry:
    """Persistent registry of sandboxed interactive HTML5/CSS/JS/Canvas/SVG/WebGL/WebAudio window apps."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self.state_dir: Path | None = _resolve_state_dir(state_dir) if state_dir is not None else None

    @staticmethod
    def _apps_dir(state_dir: str | Path) -> Path:
        return _resolve_state_dir(state_dir) / WINDOW_APPS_DIRNAME

    @staticmethod
    def _app_path(state_dir: str | Path, app_id: str) -> Path:
        slug = _validate_app_id(app_id)
        return _safe_child_path(AgentWindowAppRegistry._apps_dir(state_dir), f"{slug}.json")

    @_dual_method()
    def create_or_update_app(
        self,
        state_dir: str | Path,
        *,
        app_id: str,
        title: str,
        html: str,
        css: str = "",
        js: str = "",
        description: str = "",
        icon: str = "spark",
        width: int = 640,
        height: int = 520,
        permissions: Any = (),
    ) -> dict[str, Any]:
        slug = _validate_app_id(app_id)
        clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
        clean_desc = _validate_text(description, "description", MAX_DESCRIPTION_CHARS, minimum=0, strip=True)
        clean_icon = _validate_text(icon, "icon", 32, minimum=1, strip=True)
        if ICON_RE.match(clean_icon) is None:
            raise ValueError(f"icon {icon!r} must match ^[a-z][a-z0-9_-]{{0,31}}$")
        clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
        clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)

        norm_perms = validate_app_content(html=html, css=css, js=js, permissions=permissions)
        norm_html = html.replace("\r\n", "\n").replace("\r", "\n")
        norm_css = css.replace("\r\n", "\n").replace("\r", "\n")
        norm_js = js.replace("\r\n", "\n").replace("\r", "\n")

        resolved_state = _resolve_state_dir(state_dir)
        apps_dir = resolved_state / WINDOW_APPS_DIRNAME
        target = _safe_child_path(apps_dir, f"{slug}.json")

        now = round(time.time(), 3)
        with _IO_LOCK:
            existing: dict[str, Any] | None = None
            if target.is_file():
                try:
                    existing = _read_bounded_json(target, MAX_APP_JSON_BYTES)
                except (OSError, ValueError):
                    existing = None
            elif apps_dir.is_dir():
                existing_count = sum(1 for p in apps_dir.glob("*.json") if p.is_file())
                if existing_count >= MAX_WINDOW_APPS:
                    raise ValueError(f"Maximum window apps limit ({MAX_WINDOW_APPS}) reached")

            created_at = existing.get("created_at", now) if isinstance(existing, dict) else now
            revision = int(existing.get("revision", 0)) + 1 if isinstance(existing, dict) else 1
            record: dict[str, Any] = {
                "schema": WINDOW_APP_SCHEMA,
                "version": 1,
                "app_id": slug,
                "title": clean_title,
                "description": clean_desc,
                "icon": clean_icon,
                "width": clean_w,
                "height": clean_h,
                "permissions": norm_perms,
                "sandbox": WINDOW_APP_SANDBOX,
                "csp": WINDOW_APP_CSP,
                "html": norm_html,
                "css": norm_css,
                "js": norm_js,
                "sha256": _sha256_text(norm_html, norm_css, norm_js),
                "created_at": created_at,
                "updated_at": now,
                "revision": revision,
            }
            _atomic_write_json(target, record)

        _best_effort_audit(
            resolved_state,
            "window_app.upsert",
            {"app_id": slug, "revision": revision, "sha256": record["sha256"][:16]},
        )
        return copy.deepcopy(record)

    @_dual_method("app_id")
    def get_app(self, state_dir: str | Path, app_id: str) -> dict[str, Any] | None:
        target = self._app_path(state_dir, app_id)
        if not target.is_file():
            return None
        record = _read_bounded_json(target, MAX_APP_JSON_BYTES)
        if record.get("schema") != WINDOW_APP_SCHEMA or record.get("app_id") != app_id:
            raise ValueError(f"Corrupt window app record for {app_id!r}")
        return record

    @_dual_method()
    def list_apps(self, state_dir: str | Path) -> list[dict[str, Any]]:
        apps_dir = self._apps_dir(state_dir)
        if not apps_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(apps_dir.glob("*.json")):
            if not path.is_file():
                continue
            try:
                rec = _read_bounded_json(path, MAX_APP_JSON_BYTES)
                if rec.get("schema") != WINDOW_APP_SCHEMA:
                    continue
                slug = _validate_app_id(rec.get("app_id"))
                if path.stem != slug:
                    continue
                items.append({
                    "app_id": slug,
                    "title": rec.get("title", slug),
                    "description": rec.get("description", ""),
                    "icon": rec.get("icon", "spark"),
                    "width": rec.get("width", 640),
                    "height": rec.get("height", 520),
                    "permissions": list(rec.get("permissions", [])),
                    "sandbox": WINDOW_APP_SANDBOX,
                    "csp": WINDOW_APP_CSP,
                    "sha256": rec.get("sha256", ""),
                    "revision": rec.get("revision", 1),
                    "created_at": rec.get("created_at"),
                    "updated_at": rec.get("updated_at"),
                })
            except (OSError, ValueError):
                continue
        return items

    @_dual_method("app_id")
    def delete_app(self, state_dir: str | Path, app_id: str) -> bool:
        resolved_state = _resolve_state_dir(state_dir)
        slug = _validate_app_id(app_id)
        target = _safe_child_path(resolved_state / WINDOW_APPS_DIRNAME, f"{slug}.json")
        with _IO_LOCK:
            if not target.is_file():
                return False
            target.unlink()
        _best_effort_audit(resolved_state, "window_app.delete", {"app_id": slug})
        return True

    @_dual_method("app_id")
    def render_app(self, state_dir: str | Path, app_id: str, *, open_mode: str = "auto") -> dict[str, Any]:
        rec = self.get_app(state_dir, app_id)
        if rec is None:
            raise KeyError(f"Window app {app_id!r} not found")
        rendered = render_sandboxed_app_html(rec)
        rendered["ui_event"] = to_ui_launch_event(rec, open_mode=open_mode)
        return rendered

    @_dual_method("template")
    def create_from_starter(
        self,
        state_dir: str | Path,
        template: str,
        *,
        app_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        spec = build_starter_app(template, app_id=app_id, title=title)
        return self.create_or_update_app(
            state_dir,
            app_id=spec["app_id"],
            title=spec["title"],
            html=spec["html"],
            css=spec["css"],
            js=spec["js"],
            description=spec["description"],
            icon=spec["icon"],
            width=spec["width"],
            height=spec["height"],
            permissions=spec["permissions"],
        )

    @staticmethod
    def to_ui_launch_event(app_or_rendered: dict[str, Any], *, open_mode: str = "auto") -> dict[str, Any]:
        return to_ui_launch_event(app_or_rendered, open_mode=open_mode)


# ---------------------------------------------------------------------------
# Part 1B: 3D Model Create / Edit / Parse / Export / Describe + Studio Window
# ---------------------------------------------------------------------------
def _vec3(val: Any, default: tuple[float, float, float], field: str) -> tuple[float, float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"{field} must be finite")
        return (f, f, f)
    if isinstance(val, (list, tuple)) and len(val) == 3:
        out = []
        for item in val:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{field} elements must be numbers")
            f = float(item)
            if not math.isfinite(f):
                raise ValueError(f"{field} elements must be finite")
            out.append(f)
        return (out[0], out[1], out[2])
    raise ValueError(f"{field} must be a 3-element number list [x, y, z]")


def _pos_float(val: Any, default: float, field: str, minimum: float = 1e-4, maximum: float = 1e4) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field} must be a number")
    f = float(val)
    if not math.isfinite(f) or f < minimum or f > maximum:
        raise ValueError(f"{field} must be in [{minimum}, {maximum}]")
    return f


def _unit_float(val: Any, default: float, field: str) -> float:
    return _pos_float(val, default, field, minimum=0.0, maximum=1.0)


def _clean_hex_color(val: Any, default: str = "#8a98ff") -> str:
    if val is None or val == "":
        return default
    if type(val) is not str or HEX_COLOR_RE.match(val.strip()) is None:
        raise ValueError(f"color must be a #RRGGBB hex string (got {val!r})")
    return val.strip().lower()


def _transform_point(
    p: tuple[float, float, float],
    scale: tuple[float, float, float],
    rotate_deg: tuple[float, float, float],
    translate: tuple[float, float, float],
) -> tuple[float, float, float]:
    x = p[0] * scale[0]
    y = p[1] * scale[1]
    z = p[2] * scale[2]
    rx, ry, rz = (math.radians(rotate_deg[0]), math.radians(rotate_deg[1]), math.radians(rotate_deg[2]))
    if rx:
        cx, sx = math.cos(rx), math.sin(rx)
        y, z = y * cx - z * sx, y * sx + z * cx
    if ry:
        cy, sy = math.cos(ry), math.sin(ry)
        x, z = x * cy + z * sy, -x * sy + z * cy
    if rz:
        cz, sz = math.cos(rz), math.sin(rz)
        x, y = x * cz - y * sz, x * sz + y * cz
    return (x + translate[0], y + translate[1], z + translate[2])


def _inv_transform_point(
    p: tuple[float, float, float],
    scale: tuple[float, float, float],
    rotate_deg: tuple[float, float, float],
    translate: tuple[float, float, float],
) -> tuple[float, float, float]:
    x = p[0] - translate[0]
    y = p[1] - translate[1]
    z = p[2] - translate[2]
    rx, ry, rz = (math.radians(-rotate_deg[0]), math.radians(-rotate_deg[1]), math.radians(-rotate_deg[2]))
    if rz:
        cz, sz = math.cos(rz), math.sin(rz)
        x, y = x * cz - y * sz, x * sz + y * cz
    if ry:
        cy, sy = math.cos(ry), math.sin(ry)
        x, z = x * cy + z * sy, -x * sy + z * cy
    if rx:
        cx, sx = math.cos(rx), math.sin(rx)
        y, z = y * cx - z * sx, y * sx + z * cx
    sx_s = scale[0] if abs(scale[0]) > 1e-6 else 1e-6
    sy_s = scale[1] if abs(scale[1]) > 1e-6 else 1e-6
    sz_s = scale[2] if abs(scale[2]) > 1e-6 else 1e-6
    return (x / sx_s, y / sy_s, z / sz_s)


def _generate_primitive_mesh(
    primitive: str,
    params: dict[str, Any] | None = None,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Generate a watertight, outward-oriented 2-manifold triangle mesh for a primitive."""
    kind = str(primitive or "").strip().lower()
    if kind == "cube":
        kind = "box"
    cfg = params if isinstance(params, dict) else {}

    if kind == "box":
        sx, sy, sz = _vec3(cfg.get("size"), (1.0, 1.0, 1.0), "size")
        sx = _pos_float(cfg.get("width", sx), sx, "width")
        sy = _pos_float(cfg.get("height", sy), sy, "height")
        sz = _pos_float(cfg.get("depth", sz), sz, "depth")
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        verts = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ]
        faces = [
            (4, 5, 6), (4, 6, 7),
            (0, 3, 2), (0, 2, 1),
            (3, 7, 6), (3, 6, 2),
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (0, 4, 7), (0, 7, 3),
        ]
        return verts, faces

    if kind == "pyramid":
        w = _pos_float(cfg.get("width"), 1.0, "width")
        h = _pos_float(cfg.get("height"), 1.0, "height")
        d = _pos_float(cfg.get("depth", w), w, "depth")
        hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
        verts = [
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, -hy, hz),
            (-hx, -hy, hz),
            (0.0, hy, 0.0),
        ]
        faces = [
            (0, 1, 2), (0, 2, 3),
            (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0),
        ]
        return verts, faces

    if kind == "cone":
        r = _pos_float(cfg.get("radius"), 0.5, "radius")
        h = _pos_float(cfg.get("height"), 1.0, "height")
        seg = _validate_bounded_int(int(cfg.get("segments", 24)), "segments", 3, 128)
        hy = h * 0.5
        verts = [(0.0, hy, 0.0), (0.0, -hy, 0.0)]
        for i in range(seg):
            ang = 2.0 * math.pi * i / seg
            verts.append((r * math.cos(ang), -hy, r * math.sin(ang)))
        faces = []
        for i in range(seg):
            nxt = (i + 1) % seg
            faces.append((0, 2 + nxt, 2 + i))
            faces.append((1, 2 + i, 2 + nxt))
        return verts, faces

    if kind == "cylinder":
        r = _pos_float(cfg.get("radius"), 0.5, "radius")
        h = _pos_float(cfg.get("height"), 1.0, "height")
        seg = _validate_bounded_int(int(cfg.get("segments", 24)), "segments", 3, 128)
        hy = h * 0.5
        verts = [(0.0, hy, 0.0), (0.0, -hy, 0.0)]
        for i in range(seg):
            ang = 2.0 * math.pi * i / seg
            verts.append((r * math.cos(ang), hy, r * math.sin(ang)))
        for i in range(seg):
            ang = 2.0 * math.pi * i / seg
            verts.append((r * math.cos(ang), -hy, r * math.sin(ang)))
        faces = []
        for i in range(seg):
            nxt = (i + 1) % seg
            ti, tn = 2 + i, 2 + nxt
            bi, bn = 2 + seg + i, 2 + seg + nxt
            faces.append((0, tn, ti))
            faces.append((1, bi, bn))
            faces.append((ti, tn, bn))
            faces.append((ti, bn, bi))
        return verts, faces

    if kind == "sphere":
        r = _pos_float(cfg.get("radius"), 0.5, "radius")
        rings = _validate_bounded_int(int(cfg.get("rings", 12)), "rings", 3, 64)
        seg = _validate_bounded_int(int(cfg.get("segments", 24)), "segments", 4, 128)
        verts = [(0.0, r, 0.0)]
        for j in range(1, rings):
            phi = math.pi * j / rings
            y = r * math.cos(phi)
            rr = r * math.sin(phi)
            for i in range(seg):
                th = 2.0 * math.pi * i / seg
                verts.append((rr * math.cos(th), y, rr * math.sin(th)))
        south_idx = len(verts)
        verts.append((0.0, -r, 0.0))
        faces = []
        for i in range(seg):
            nxt = (i + 1) % seg
            faces.append((0, 1 + nxt, 1 + i))
        for j in range(rings - 2):
            r0 = 1 + j * seg
            r1 = 1 + (j + 1) * seg
            for i in range(seg):
                nxt = (i + 1) % seg
                faces.append((r0 + i, r0 + nxt, r1 + nxt))
                faces.append((r0 + i, r1 + nxt, r1 + i))
        last_ring = 1 + (rings - 2) * seg
        for i in range(seg):
            nxt = (i + 1) % seg
            faces.append((south_idx, last_ring + i, last_ring + nxt))
        return verts, faces

    if kind == "torus":
        maj = _pos_float(cfg.get("major_radius"), 0.6, "major_radius")
        min_r = _pos_float(cfg.get("minor_radius"), 0.2, "minor_radius")
        u_seg = _validate_bounded_int(int(cfg.get("major_segments", 24)), "major_segments", 6, 128)
        v_seg = _validate_bounded_int(int(cfg.get("minor_segments", 14)), "minor_segments", 4, 64)
        verts = []
        for i in range(u_seg):
            u = 2.0 * math.pi * i / u_seg
            cu, su = math.cos(u), math.sin(u)
            for j in range(v_seg):
                v = 2.0 * math.pi * j / v_seg
                rad = maj + min_r * math.cos(v)
                verts.append((rad * cu, min_r * math.sin(v), rad * su))
        faces = []
        for i in range(u_seg):
            inxt = (i + 1) % u_seg
            for j in range(v_seg):
                jnxt = (j + 1) % v_seg
                a = i * v_seg + j
                b = i * v_seg + jnxt
                c = inxt * v_seg + jnxt
                d = inxt * v_seg + j
                faces.append((a, b, c))
                faces.append((a, c, d))
        return verts, faces

    raise ValueError(
        f"Unknown 3D primitive {primitive!r}. Supported primitives: {', '.join(PRIMITIVE_3D_TYPES)}"
    )


def _primitive_sdf(p: tuple[float, float, float], primitive: str, params: dict[str, Any]) -> float:
    x, y, z = p
    kind = "box" if primitive == "cube" else primitive
    if kind == "box":
        sx, sy, sz = _vec3(params.get("size"), (1.0, 1.0, 1.0), "size")
        hx = _pos_float(params.get("width", sx), sx, "width") * 0.5
        hy = _pos_float(params.get("height", sy), sy, "height") * 0.5
        hz = _pos_float(params.get("depth", sz), sz, "depth") * 0.5
        qx, qy, qz = abs(x) - hx, abs(y) - hy, abs(z) - hz
        outside = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
        inside = min(max(qx, qy, qz), 0.0)
        return outside + inside
    if kind == "sphere":
        r = _pos_float(params.get("radius"), 0.5, "radius")
        return math.sqrt(x * x + y * y + z * z) - r
    if kind == "cylinder":
        r = _pos_float(params.get("radius"), 0.5, "radius")
        hy = _pos_float(params.get("height"), 1.0, "height") * 0.5
        dr = math.hypot(x, z) - r
        dy = abs(y) - hy
        return min(max(dr, dy), 0.0) + math.hypot(max(dr, 0.0), max(dy, 0.0))
    if kind == "torus":
        maj = _pos_float(params.get("major_radius"), 0.6, "major_radius")
        min_r = _pos_float(params.get("minor_radius"), 0.2, "minor_radius")
        return math.hypot(math.hypot(x, z) - maj, y) - min_r
    if kind == "cone":
        r = _pos_float(params.get("radius"), 0.5, "radius")
        h = _pos_float(params.get("height"), 1.0, "height")
        hy = h * 0.5
        rad = math.hypot(x, z)
        slope = math.hypot(h, r)
        side = ((rad * h) + (y - hy) * r) / slope
        return max(side, -y - hy, y - hy)
    if kind == "pyramid":
        w = _pos_float(params.get("width"), 1.0, "width")
        h = _pos_float(params.get("height"), 1.0, "height")
        d = _pos_float(params.get("depth", w), w, "depth")
        hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
        sx_n = math.hypot(h, hx)
        sz_n = math.hypot(h, hz)
        d_base = -y - hy
        d_px = (x * h + (y - hy) * hx) / sx_n
        d_nx = (-x * h + (y - hy) * hx) / sx_n
        d_pz = (z * h + (y - hy) * hz) / sz_n
        d_nz = (-z * h + (y - hy) * hz) / sz_n
        return max(d_base, d_px, d_nx, d_pz, d_nz)
    return math.sqrt(x * x + y * y + z * z) - 0.5


# 6 Freudenthal tetrahedra decomposing a unit cube with consistent shared face diagonals
_CUBE_TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
    (0, 2, 6, 7),
    (0, 2, 3, 7),
)


def _extract_csg_mesh(
    parts: list[dict[str, Any]],
    resolution: int = 14,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Pure-Python marching-tetrahedra CSG surface extraction for union/subtract/intersect."""
    res = _validate_bounded_int(resolution, "csg_resolution", 8, 28)

    # Estimate conservative bounding box from union parts
    mn = [float("inf"), float("inf"), float("inf")]
    mx = [float("-inf"), float("-inf"), float("-inf")]
    for part in parts:
        pv, _ = _generate_primitive_mesh(part["primitive"], part.get("params"))
        sc = tuple(part["scale"])
        rot = tuple(part["rotate"])
        tr = tuple(part["translate"])
        for v in pv:
            tv = _transform_point(v, sc, rot, tr)
            for k in range(3):
                if tv[k] < mn[k]:
                    mn[k] = tv[k]
                if tv[k] > mx[k]:
                    mx[k] = tv[k]
    pad = 0.25 * max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 0.5)
    bmin = (mn[0] - pad, mn[1] - pad, mn[2] - pad)
    bmax = (mx[0] + pad, mx[1] + pad, mx[2] + pad)
    step = ((bmax[0] - bmin[0]) / res, (bmax[1] - bmin[1]) / res, (bmax[2] - bmin[2]) / res)

    def eval_sdf(p: tuple[float, float, float]) -> float:
        d_acc: float | None = None
        for part in parts:
            sc = tuple(part["scale"])
            rot = tuple(part["rotate"])
            tr = tuple(part["translate"])
            pl = _inv_transform_point(p, sc, rot, tr)
            s_min = min(abs(sc[0]), abs(sc[1]), abs(sc[2]))
            dp = _primitive_sdf(pl, part["primitive"], part.get("params") or {}) * max(s_min, 1e-4)
            op = part.get("operation", "union")
            if d_acc is None:
                d_acc = dp
            elif op == "subtract":
                d_acc = max(d_acc, -dp)
            elif op == "intersect":
                d_acc = max(d_acc, dp)
            else:
                d_acc = min(d_acc, dp)
        return 1.0 if d_acc is None else d_acc

    n1 = res + 1
    grid = [0.0] * (n1 * n1 * n1)
    idx = 0
    for iz in range(n1):
        z = bmin[2] + iz * step[2]
        for iy in range(n1):
            y = bmin[1] + iy * step[1]
            for ix in range(n1):
                x = bmin[0] + ix * step[0]
                val = eval_sdf((x, y, z))
                # Perturb exact zero values so the isosurface never passes through a grid vertex
                grid[idx] = 1e-9 if abs(val) < 1e-9 else val
                idx += 1

    def gidx(ix: int, iy: int, iz: int) -> int:
        return (iz * n1 + iy) * n1 + ix

    def gpos(ix: int, iy: int, iz: int) -> tuple[float, float, float]:
        return (bmin[0] + ix * step[0], bmin[1] + iy * step[1], bmin[2] + iz * step[2])

    edge_map: dict[tuple[int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def interp_vert(i0: int, p0: tuple[float, float, float], d0: float,
                    i1: int, p1: tuple[float, float, float], d1: float) -> int:
        key = (i0, i1) if i0 < i1 else (i1, i0)
        hit = edge_map.get(key)
        if hit is not None:
            return hit
        denom = d0 - d1
        t = 0.5 if abs(denom) < 1e-12 else max(0.0, min(1.0, d0 / denom))
        v = (
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
            p0[2] + t * (p1[2] - p0[2]),
        )
        vid = len(verts)
        verts.append(v)
        edge_map[key] = vid
        return vid

    def emit_oriented(a: int, b: int, c: int, out_dir: tuple[float, float, float]) -> None:
        if a == b or b == c or a == c:
            return
        pa, pb, pc = verts[a], verts[b], verts[c]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        if nx * out_dir[0] + ny * out_dir[1] + nz * out_dir[2] >= 0.0:
            faces.append((a, b, c))
        else:
            faces.append((a, c, b))

    def _tet_gradient(
        pts: list[tuple[float, float, float]],
        vals: list[float],
    ) -> tuple[float, float, float]:
        # Solve 3x3 linear system M * g = rhs where M_i = pts[i+1] - pts[0], rhs_i = vals[i+1] - vals[0]
        p0 = pts[0]
        v0 = vals[0]
        m0 = (pts[1][0] - p0[0], pts[1][1] - p0[1], pts[1][2] - p0[2])
        m1 = (pts[2][0] - p0[0], pts[2][1] - p0[1], pts[2][2] - p0[2])
        m2 = (pts[3][0] - p0[0], pts[3][1] - p0[1], pts[3][2] - p0[2])
        r0, r1, r2 = vals[1] - v0, vals[2] - v0, vals[3] - v0
        c0 = (m1[1] * m2[2] - m1[2] * m2[1], m1[2] * m2[0] - m1[0] * m2[2], m1[0] * m2[1] - m1[1] * m2[0])
        c1 = (m2[1] * m0[2] - m2[2] * m0[1], m2[2] * m0[0] - m2[0] * m0[2], m2[0] * m0[1] - m2[1] * m0[0])
        c2 = (m0[1] * m1[2] - m0[2] * m1[1], m0[2] * m1[0] - m0[0] * m1[2], m0[0] * m1[1] - m0[1] * m1[0])
        det = m0[0] * c0[0] + m0[1] * c0[1] + m0[2] * c0[2]
        if abs(det) < 1e-18:
            return (0.0, 1.0, 0.0)
        inv = 1.0 / det
        return (
            (r0 * c0[0] + r1 * c1[0] + r2 * c2[0]) * inv,
            (r0 * c0[1] + r1 * c1[1] + r2 * c2[1]) * inv,
            (r0 * c0[2] + r1 * c1[2] + r2 * c2[2]) * inv,
        )

    for iz in range(res):
        for iy in range(res):
            for ix in range(res):
                c_idx = [
                    gidx(ix, iy, iz),
                    gidx(ix + 1, iy, iz),
                    gidx(ix, iy + 1, iz),
                    gidx(ix + 1, iy + 1, iz),
                    gidx(ix, iy, iz + 1),
                    gidx(ix + 1, iy, iz + 1),
                    gidx(ix, iy + 1, iz + 1),
                    gidx(ix + 1, iy + 1, iz + 1),
                ]
                c_val = [grid[k] for k in c_idx]
                if all(v < 0.0 for v in c_val) or all(v >= 0.0 for v in c_val):
                    continue
                c_pos = [
                    gpos(ix, iy, iz),
                    gpos(ix + 1, iy, iz),
                    gpos(ix, iy + 1, iz),
                    gpos(ix + 1, iy + 1, iz),
                    gpos(ix, iy, iz + 1),
                    gpos(ix + 1, iy, iz + 1),
                    gpos(ix, iy + 1, iz + 1),
                    gpos(ix + 1, iy + 1, iz + 1),
                ]
                for tet in _CUBE_TETS:
                    ins = [t for t in tet if c_val[t] < 0.0]
                    outs = [t for t in tet if c_val[t] >= 0.0]
                    if not ins or not outs:
                        continue
                    odir = _tet_gradient([c_pos[t] for t in tet], [c_val[t] for t in tet])
                    if len(ins) == 1:
                        i0 = ins[0]
                        o0, o1, o2 = outs
                        v0 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o0], c_pos[o0], c_val[o0])
                        v1 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o1], c_pos[o1], c_val[o1])
                        v2 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o2], c_pos[o2], c_val[o2])
                        emit_oriented(v0, v1, v2, odir)
                    elif len(outs) == 1:
                        o0 = outs[0]
                        i0, i1, i2 = ins
                        v0 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o0], c_pos[o0], c_val[o0])
                        v1 = interp_vert(c_idx[i1], c_pos[i1], c_val[i1], c_idx[o0], c_pos[o0], c_val[o0])
                        v2 = interp_vert(c_idx[i2], c_pos[i2], c_val[i2], c_idx[o0], c_pos[o0], c_val[o0])
                        emit_oriented(v0, v1, v2, odir)
                    else:
                        i0, i1 = ins
                        o0, o1 = outs
                        e00 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o0], c_pos[o0], c_val[o0])
                        e01 = interp_vert(c_idx[i0], c_pos[i0], c_val[i0], c_idx[o1], c_pos[o1], c_val[o1])
                        e10 = interp_vert(c_idx[i1], c_pos[i1], c_val[i1], c_idx[o0], c_pos[o0], c_val[o0])
                        e11 = interp_vert(c_idx[i1], c_pos[i1], c_val[i1], c_idx[o1], c_pos[o1], c_val[o1])
                        emit_oriented(e00, e01, e11, odir)
                        emit_oriented(e00, e11, e10, odir)

    return verts, faces


def parse_obj(obj_text: str) -> dict[str, Any]:
    """Parse Wavefront .obj text into vertices, triangulated faces, and part groups."""
    if type(obj_text) is not str or not obj_text.strip():
        raise ValueError("OBJ input must be non-empty text")
    if len(obj_text.encode("utf-8")) > MAX_3D_FILE_BYTES:
        raise ValueError(f"OBJ input exceeds {MAX_3D_FILE_BYTES} bytes")

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    part_faces: dict[str, list[tuple[int, int, int]]] = {}
    current_part = "mesh"

    for raw_line in obj_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        head = tokens[0]
        if head in ("o", "g") and len(tokens) >= 2:
            current_part = " ".join(tokens[1:]).strip()[:64] or "mesh"
        elif head == "v" and len(tokens) >= 4:
            if len(vertices) >= MAX_3D_VERTICES:
                raise ValueError(f"OBJ exceeds max vertex limit ({MAX_3D_VERTICES})")
            x, y, z = float(tokens[1]), float(tokens[2]), float(tokens[3])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError("OBJ contains non-finite vertex coordinates")
            vertices.append((x, y, z))
        elif head == "f" and len(tokens) >= 4:
            idxs: list[int] = []
            for tok in tokens[1:]:
                raw_idx = int(tok.split("/")[0])
                vi = len(vertices) + raw_idx if raw_idx < 0 else raw_idx - 1
                if vi < 0 or vi >= len(vertices):
                    raise ValueError(f"OBJ face index {raw_idx} out of range")
                idxs.append(vi)
            for i in range(1, len(idxs) - 1):
                if len(faces) >= MAX_3D_FACES:
                    raise ValueError(f"OBJ exceeds max face limit ({MAX_3D_FACES})")
                tri = (idxs[0], idxs[i], idxs[i + 1])
                faces.append(tri)
                part_faces.setdefault(current_part, []).append(tri)

    if not vertices or not faces:
        raise ValueError("OBJ contains no valid vertices or faces")

    parts_meta = []
    for pname, pfaces in part_faces.items():
        used = {vi for tri in pfaces for vi in tri}
        parts_meta.append({
            "name": pname,
            "vertex_count": len(used),
            "face_count": len(pfaces),
        })
    return {"vertices": vertices, "faces": faces, "parts": parts_meta}


def parse_stl(stl_data: str | bytes) -> dict[str, Any]:
    """Parse ASCII or binary STL into deduplicated vertices and faces."""
    if isinstance(stl_data, bytes):
        raw = stl_data
    elif isinstance(stl_data, str):
        raw = stl_data.encode("utf-8")
    else:
        raise ValueError("STL input must be str or bytes")
    if not raw or len(raw) > MAX_3D_FILE_BYTES:
        raise ValueError(f"STL input must be 1..{MAX_3D_FILE_BYTES} bytes")

    is_binary = False
    if len(raw) >= 84:
        tri_count = struct.unpack("<I", raw[80:84])[0]
        if 84 + tri_count * 50 == len(raw) and tri_count > 0:
            is_binary = True

    vert_map: dict[tuple[int, int, int], int] = {}
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_vert(x: float, y: float, z: float) -> int:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("STL contains non-finite coordinates")
        key = (round(x * 1_000_000), round(y * 1_000_000), round(z * 1_000_000))
        hit = vert_map.get(key)
        if hit is not None:
            return hit
        if len(vertices) >= MAX_3D_VERTICES:
            raise ValueError(f"STL exceeds max vertex limit ({MAX_3D_VERTICES})")
        idx = len(vertices)
        vertices.append((x, y, z))
        vert_map[key] = idx
        return idx

    if is_binary:
        tri_count = struct.unpack("<I", raw[80:84])[0]
        if tri_count > MAX_3D_FACES:
            raise ValueError(f"STL exceeds max face limit ({MAX_3D_FACES})")
        offset = 84
        for _ in range(tri_count):
            vals = struct.unpack_from("<12fH", raw, offset)
            offset += 50
            a = add_vert(vals[3], vals[4], vals[5])
            b = add_vert(vals[6], vals[7], vals[8])
            c = add_vert(vals[9], vals[10], vals[11])
            faces.append((a, b, c))
        part_name = "stl_mesh"
    else:
        text = raw.decode("utf-8", errors="replace")
        part_name = "stl_mesh"
        tri_verts: list[int] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            low = line.lower()
            if low.startswith("solid "):
                part_name = line[6:].strip()[:64] or "stl_mesh"
            elif low.startswith("vertex "):
                toks = line.split()
                if len(toks) >= 4:
                    tri_verts.append(add_vert(float(toks[1]), float(toks[2]), float(toks[3])))
                    if len(tri_verts) == 3:
                        if len(faces) >= MAX_3D_FACES:
                            raise ValueError(f"STL exceeds max face limit ({MAX_3D_FACES})")
                        faces.append((tri_verts[0], tri_verts[1], tri_verts[2]))
                        tri_verts = []

    if not vertices or not faces:
        raise ValueError("STL contains no valid triangles")
    return {
        "vertices": vertices,
        "faces": faces,
        "parts": [{"name": part_name, "vertex_count": len(vertices), "face_count": len(faces)}],
    }


def export_obj(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    *,
    name: str = "model",
    part_face_ranges: list[tuple[str, int, int]] | None = None,
) -> str:
    """Export vertices and triangle faces as valid Wavefront .obj text."""
    lines = [f"# {name}"]
    for x, y, z in vertices:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    if part_face_ranges:
        for pname, start, end in part_face_ranges:
            lines.append(f"o {pname}")
            for a, b, c in faces[start:end]:
                lines.append(f"f {a + 1} {b + 1} {c + 1}")
    else:
        lines.append(f"o {name}")
        for a, b, c in faces:
            lines.append(f"f {a + 1} {b + 1} {c + 1}")
    return "\n".join(lines) + "\n"


def export_stl(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    *,
    name: str = "model",
    binary: bool = False,
) -> str | bytes:
    """Export vertices and triangle faces as valid ASCII STL text (or binary STL bytes)."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "model"))[:48] or "model"

    def tri_normal(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]):
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length < 1e-12:
            return (0.0, 0.0, 0.0)
        return (nx / length, ny / length, nz / length)

    if binary:
        header = f"STL {safe_name}".encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
        chunks = [header, struct.pack("<I", len(faces))]
        for ia, ib, ic in faces:
            va, vb, vc = vertices[ia], vertices[ib], vertices[ic]
            n = tri_normal(va, vb, vc)
            chunks.append(struct.pack("<12fH", *n, *va, *vb, *vc, 0))
        return b"".join(chunks)

    lines = [f"solid {safe_name}"]
    for ia, ib, ic in faces:
        va, vb, vc = vertices[ia], vertices[ib], vertices[ic]
        n = tri_normal(va, vb, vc)
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {va[0]:.6e} {va[1]:.6e} {va[2]:.6e}")
        lines.append(f"      vertex {vb[0]:.6e} {vb[1]:.6e} {vb[2]:.6e}")
        lines.append(f"      vertex {vc[0]:.6e} {vc[1]:.6e} {vc[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {safe_name}")
    return "\n".join(lines) + "\n"


def describe_3d_mesh(mesh_input: dict[str, Any] | str | bytes) -> dict[str, Any]:
    """Compute exact structured geometric metrics so an LLM can read, inspect, and edit any 3D mesh."""
    parts_meta: list[dict[str, Any]] = []
    if isinstance(mesh_input, bytes):
        parsed = parse_stl(mesh_input)
        vertices, faces, parts_meta = parsed["vertices"], parsed["faces"], parsed.get("parts", [])
    elif isinstance(mesh_input, str):
        stripped = mesh_input.lstrip()
        if stripped.lower().startswith("solid ") and "facet normal" in stripped.lower():
            parsed = parse_stl(mesh_input)
        else:
            parsed = parse_obj(mesh_input)
        vertices, faces, parts_meta = parsed["vertices"], parsed["faces"], parsed.get("parts", [])
    elif isinstance(mesh_input, dict):
        if "vertices" in mesh_input and "faces" in mesh_input:
            vertices = [tuple(float(c) for c in v) for v in mesh_input["vertices"]]
            faces = [tuple(int(i) for i in f) for f in mesh_input["faces"]]
            parts_meta = copy.deepcopy(mesh_input.get("parts") or [])
        elif isinstance(mesh_input.get("obj"), str) and mesh_input["obj"].strip():
            parsed = parse_obj(mesh_input["obj"])
            vertices, faces = parsed["vertices"], parsed["faces"]
            parts_meta = copy.deepcopy(mesh_input.get("parts") or parsed.get("parts") or [])
        elif isinstance(mesh_input.get("stl"), (str, bytes)):
            parsed = parse_stl(mesh_input["stl"])
            vertices, faces = parsed["vertices"], parsed["faces"]
            parts_meta = copy.deepcopy(mesh_input.get("parts") or parsed.get("parts") or [])
        else:
            raise ValueError("mesh_input dict must contain vertices+faces, obj, or stl")
    else:
        raise ValueError("mesh_input must be a dict, OBJ str, or STL str/bytes")

    if not vertices or not faces:
        raise ValueError("Mesh must contain at least 1 vertex and 1 triangle face")

    # Bounds
    min_x = min(v[0] for v in vertices)
    min_y = min(v[1] for v in vertices)
    min_z = min(v[2] for v in vertices)
    max_x = max(v[0] for v in vertices)
    max_y = max(v[1] for v in vertices)
    max_z = max(v[2] for v in vertices)
    dx, dy, dz = max_x - min_x, max_y - min_y, max_z - min_z
    max_dim = max(dx, dy, dz, 1e-9)
    bbox_center = ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5)
    diag = math.sqrt(dx * dx + dy * dy + dz * dz)

    # Topology (directed half-edges & undirected edges), surface area, signed volume, centroids
    undirected_counts: dict[tuple[int, int], int] = {}
    directed_counts: dict[tuple[int, int], int] = {}
    surface_area = 0.0
    signed_volume = 0.0
    vol_cx = vol_cy = vol_cz = 0.0
    area_cx = area_cy = area_cz = 0.0

    # 6-axis visibility & orthographic 8x8 occupancy grids
    grid_n = 8
    occ_xy = [[0] * grid_n for _ in range(grid_n)]  # +Z / -Z
    occ_zy = [[0] * grid_n for _ in range(grid_n)]  # +X / -X
    occ_xz = [[0] * grid_n for _ in range(grid_n)]  # +Y / -Y
    front_faces = {"+X": 0, "-X": 0, "+Y": 0, "-Y": 0, "+Z": 0, "-Z": 0}

    def mark_tri_grid(grid: list[list[int]], pts2: list[tuple[float, float]],
                      u0: float, du: float, v0: float, dv: float) -> None:
        if du < 1e-9 or dv < 1e-9:
            return
        us = [(p[0] - u0) / du for p in pts2]
        vs = [(p[1] - v0) / dv for p in pts2]
        # Mark vertices, edge midpoints, and centroid
        samples = [
            (us[0], vs[0]), (us[1], vs[1]), (us[2], vs[2]),
            (0.5 * (us[0] + us[1]), 0.5 * (vs[0] + vs[1])),
            (0.5 * (us[1] + us[2]), 0.5 * (vs[1] + vs[2])),
            (0.5 * (us[2] + us[0]), 0.5 * (vs[2] + vs[0])),
            ((us[0] + us[1] + us[2]) / 3.0, (vs[0] + vs[1] + vs[2]) / 3.0),
        ]
        # Also sample bounding box interior cells for large triangles
        c0 = max(0, min(grid_n - 1, int(min(us) * grid_n)))
        c1 = max(0, min(grid_n - 1, int(max(us) * grid_n)))
        r0 = max(0, min(grid_n - 1, int(min(vs) * grid_n)))
        r1 = max(0, min(grid_n - 1, int(max(vs) * grid_n)))
        for su, sv in samples:
            ci = max(0, min(grid_n - 1, int(su * grid_n)))
            ri = max(0, min(grid_n - 1, int(sv * grid_n)))
            grid[grid_n - 1 - ri][ci] = 1
        # Barycentric point-in-triangle for cell centers in bbox
        ax, ay = us[0], vs[0]
        bx, by = us[1], vs[1]
        cx, cy = us[2], vs[2]
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) > 1e-9:
            inv_det = 1.0 / det
            for ri in range(r0, r1 + 1):
                py = (ri + 0.5) / grid_n
                for ci in range(c0, c1 + 1):
                    px = (ci + 0.5) / grid_n
                    l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * inv_det
                    l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * inv_det
                    l3 = 1.0 - l1 - l2
                    if l1 >= -1e-4 and l2 >= -1e-4 and l3 >= -1e-4:
                        grid[grid_n - 1 - ri][ci] = 1

    for ia, ib, ic in faces:
        a, b, c = vertices[ia], vertices[ib], vertices[ic]
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            ek = (u, v) if u < v else (v, u)
            undirected_counts[ek] = undirected_counts.get(ek, 0) + 1
            directed_counts[(u, v)] = directed_counts.get((u, v), 0) + 1

        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        tri_area = 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)
        surface_area += tri_area
        area_cx += tri_area * (a[0] + b[0] + c[0]) / 3.0
        area_cy += tri_area * (a[1] + b[1] + c[1]) / 3.0
        area_cz += tri_area * (a[2] + b[2] + c[2]) / 3.0

        # Signed tetrahedron volume relative to origin
        tet_v = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
        signed_volume += tet_v
        vol_cx += tet_v * (a[0] + b[0] + c[0]) * 0.25
        vol_cy += tet_v * (a[1] + b[1] + c[1]) * 0.25
        vol_cz += tet_v * (a[2] + b[2] + c[2]) * 0.25

        if nx > 1e-9:
            front_faces["+X"] += 1
        elif nx < -1e-9:
            front_faces["-X"] += 1
        if ny > 1e-9:
            front_faces["+Y"] += 1
        elif ny < -1e-9:
            front_faces["-Y"] += 1
        if nz > 1e-9:
            front_faces["+Z"] += 1
        elif nz < -1e-9:
            front_faces["-Z"] += 1

        mark_tri_grid(occ_xy, [(a[0], a[1]), (b[0], b[1]), (c[0], c[1])], min_x, dx, min_y, dy)
        mark_tri_grid(occ_zy, [(a[2], a[1]), (b[2], b[1]), (c[2], c[1])], min_z, dz, min_y, dy)
        mark_tri_grid(occ_xz, [(a[0], a[2]), (b[0], b[2]), (c[0], c[2])], min_x, dx, min_z, dz)

    boundary_edges = sum(1 for cnt in undirected_counts.values() if cnt == 1)
    non_manifold_edges = sum(1 for cnt in undirected_counts.values() if cnt > 2)
    consistent_winding = all(
        directed_counts.get((v, u), 0) == 1
        for (u, v), cnt in directed_counts.items()
        if cnt == 1 and undirected_counts.get((u, v) if u < v else (v, u), 0) == 2
    ) and all(cnt == 1 for cnt in directed_counts.values())
    is_manifold = non_manifold_edges == 0
    is_watertight = is_manifold and boundary_edges == 0 and consistent_winding and len(faces) >= 4

    if is_watertight and abs(signed_volume) > 1e-12:
        com = [round(vol_cx / signed_volume, 6), round(vol_cy / signed_volume, 6), round(vol_cz / signed_volume, 6)]
    elif surface_area > 1e-12:
        com = [round(area_cx / surface_area, 6), round(area_cy / surface_area, 6), round(area_cz / surface_area, 6)]
    else:
        com = [round(c, 6) for c in bbox_center]

    # Reflection symmetry across X/Y/Z planes through bbox center via spatial hash
    tol = max(1e-3, 0.03 * diag)
    inv_tol = 1.0 / tol
    sample_step = max(1, len(vertices) // 1500)
    sampled = vertices[::sample_step]
    buckets: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    for v in vertices:
        bk = (int(math.floor(v[0] * inv_tol)), int(math.floor(v[1] * inv_tol)), int(math.floor(v[2] * inv_tol)))
        buckets.setdefault(bk, []).append(v)

    tol_sq = tol * tol
    symmetry_scores: dict[str, float] = {}
    symmetry_axes: list[str] = []
    for axis_idx, axis_label in ((0, "X"), (1, "Y"), (2, "Z")):
        matched = 0
        c2 = 2.0 * bbox_center[axis_idx]
        for v in sampled:
            m = [v[0], v[1], v[2]]
            m[axis_idx] = c2 - m[axis_idx]
            mx_p, my_p, mz_p = m[0], m[1], m[2]
            bx = int(math.floor(mx_p * inv_tol))
            by = int(math.floor(my_p * inv_tol))
            bz = int(math.floor(mz_p * inv_tol))
            hit = False
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for oz in (-1, 0, 1):
                        cand = buckets.get((bx + ox, by + oy, bz + oz))
                        if not cand:
                            continue
                        for cv in cand:
                            dd = (cv[0] - mx_p) ** 2 + (cv[1] - my_p) ** 2 + (cv[2] - mz_p) ** 2
                            if dd <= tol_sq:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                matched += 1
        score = round(matched / max(1, len(sampled)), 4)
        symmetry_scores[axis_label] = score
        if score >= 0.90:
            symmetry_axes.append(axis_label)

    def _classify_grid(grid: list[list[int]], u_span: float, v_span: float) -> dict[str, Any]:
        filled = sum(sum(row) for row in grid)
        fill_ratio = round(filled / float(grid_n * grid_n), 3)
        center_empty = (
            grid[3][3] == 0 and grid[3][4] == 0 and grid[4][3] == 0 and grid[4][4] == 0 and filled >= 12
        )
        aspect = round(u_span / max(v_span, 1e-6), 3)
        if center_empty:
            shape = "hollow_ring"
        elif aspect > 1.6:
            shape = "elongated_horizontal"
        elif aspect < 0.62:
            shape = "elongated_vertical"
        elif fill_ratio < 0.55:
            shape = "tapered_or_sparse"
        else:
            shape = "compact"
        return {
            "projected_span": [round(u_span, 4), round(v_span, 4)],
            "aspect": aspect,
            "fill_ratio": fill_ratio,
            "shape": shape,
            "grid_8x8": ["".join("#" if c else "." for c in row) for row in grid],
        }

    prof_xy = _classify_grid(occ_xy, dx, dy)
    prof_zy = _classify_grid(occ_zy, dz, dy)
    prof_xz = _classify_grid(occ_xz, dx, dz)

    silhouette_6axis = {
        "+X": {**prof_zy, "front_face_count": front_faces["+X"]},
        "-X": {**prof_zy, "front_face_count": front_faces["-X"]},
        "+Y": {**prof_xz, "front_face_count": front_faces["+Y"]},
        "-Y": {**prof_xz, "front_face_count": front_faces["-Y"]},
        "+Z": {**prof_xy, "front_face_count": front_faces["+Z"]},
        "-Z": {**prof_xy, "front_face_count": front_faces["-Z"]},
    }

    edge_count = len(undirected_counts)
    euler = len(vertices) - edge_count + len(faces)
    norm_ratios = [round(dx / max_dim, 3), round(dy / max_dim, 3), round(dz / max_dim, 3)]
    vol_abs = round(abs(signed_volume), 6)
    area_r = round(surface_area, 6)
    sym_str = "/".join(symmetry_axes) if symmetry_axes else "none"
    topo_str = "watertight manifold" if is_watertight else ("open manifold" if is_manifold else "non-manifold")
    part_count = len(parts_meta) if parts_meta else 1

    summary = (
        f"{len(vertices)}v / {len(faces)}f, {topo_str}, "
        f"size {dx:.2f}x{dy:.2f}x{dz:.2f} (ratio {norm_ratios[0]:.2f}:{norm_ratios[1]:.2f}:{norm_ratios[2]:.2f}), "
        f"area {area_r:.3f}, vol {vol_abs:.3f}, symmetry {sym_str}, {part_count} part(s)"
    )

    return {
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "edge_count": edge_count,
        "euler_characteristic": euler,
        "is_manifold": is_manifold,
        "is_watertight": is_watertight,
        "boundary_edge_count": boundary_edges,
        "non_manifold_edge_count": non_manifold_edges,
        "bounds": {
            "min": [round(min_x, 6), round(min_y, 6), round(min_z, 6)],
            "max": [round(max_x, 6), round(max_y, 6), round(max_z, 6)],
            "size": [round(dx, 6), round(dy, 6), round(dz, 6)],
        },
        "aspect_ratios": {
            "xy": round(dx / max(dy, 1e-6), 4),
            "xz": round(dx / max(dz, 1e-6), 4),
            "yz": round(dy / max(dz, 1e-6), 4),
            "normalized": norm_ratios,
        },
        "center_of_mass": com,
        "symmetry_axes": symmetry_axes,
        "symmetry_scores": symmetry_scores,
        "surface_area": area_r,
        "volume": vol_abs,
        "signed_volume": round(signed_volume, 6),
        "parts": parts_meta,
        "silhouette_6axis": silhouette_6axis,
        "summary": summary,
    }


def _normalize_3d_part(raw_part: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(raw_part, dict):
        raise ValueError(f"parts[{index}] must be an object")
    prim = str(raw_part.get("primitive") or "box").strip().lower()
    if prim == "cube":
        prim = "box"
    if prim not in PRIMITIVE_3D_TYPES:
        raise ValueError(
            f"parts[{index}].primitive {prim!r} invalid. Valid: {', '.join(PRIMITIVE_3D_TYPES)}"
        )
    op = str(raw_part.get("operation") or "union").strip().lower()
    if op not in ("union", "subtract", "intersect"):
        raise ValueError(f"parts[{index}].operation must be union, subtract, or intersect")
    pname = _validate_text(
        str(raw_part.get("name") or f"{prim}_{index + 1}"),
        "part.name",
        48,
        minimum=1,
        strip=True,
    )
    params = copy.deepcopy(raw_part.get("params")) if isinstance(raw_part.get("params"), dict) else {}
    # Also accept shorthand dimension keys directly on part dict
    for dim_key in ("size", "width", "height", "depth", "radius", "major_radius", "minor_radius",
                    "segments", "rings", "major_segments", "minor_segments"):
        if dim_key in raw_part and dim_key not in params:
            params[dim_key] = raw_part[dim_key]
    return {
        "name": pname,
        "primitive": prim,
        "operation": op,
        "params": params,
        "translate": list(_vec3(raw_part.get("translate"), (0.0, 0.0, 0.0), "translate")),
        "rotate": list(_vec3(raw_part.get("rotate"), (0.0, 0.0, 0.0), "rotate")),
        "scale": list(_vec3(raw_part.get("scale"), (1.0, 1.0, 1.0), "scale")),
        "color": _clean_hex_color(raw_part.get("color"), "#8a98ff"),
        "metallic": round(_unit_float(raw_part.get("metallic"), 0.2, "metallic"), 4),
        "roughness": round(_unit_float(raw_part.get("roughness"), 0.55, "roughness"), 4),
    }


def _build_geometry_from_parts(
    parts: list[dict[str, Any]],
    *,
    csg_resolution: int = 14,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[dict[str, Any]], list[tuple[str, int, int]]]:
    if not parts:
        raise ValueError("At least 1 part is required")
    if len(parts) > MAX_3D_PARTS:
        raise ValueError(f"At most {MAX_3D_PARTS} parts allowed per 3D model")

    uses_csg_boolean = any(p.get("operation") in ("subtract", "intersect") for p in parts)
    if uses_csg_boolean:
        verts, faces = _extract_csg_mesh(parts, resolution=csg_resolution)
        if not verts or not faces:
            raise ValueError("CSG boolean operation produced an empty mesh")
        part_summaries = [
            {
                "name": p["name"],
                "primitive": p["primitive"],
                "operation": p["operation"],
                "color": p["color"],
                "metallic": p["metallic"],
                "roughness": p["roughness"],
                "translate": p["translate"],
                "rotate": p["rotate"],
                "scale": p["scale"],
            }
            for p in parts
        ]
        return verts, faces, part_summaries, [("csg_result", 0, len(faces))]

    all_verts: list[tuple[float, float, float]] = []
    all_faces: list[tuple[int, int, int]] = []
    part_summaries = []
    ranges: list[tuple[str, int, int]] = []

    for part in parts:
        pv, pf = _generate_primitive_mesh(part["primitive"], part.get("params"))
        sc = tuple(part["scale"])
        rot = tuple(part["rotate"])
        tr = tuple(part["translate"])
        flip = (sc[0] * sc[1] * sc[2]) < 0.0
        v_off = len(all_verts)
        f_start = len(all_faces)

        tverts = [_transform_point(v, sc, rot, tr) for v in pv]
        all_verts.extend(tverts)
        for a, b, c in pf:
            if flip:
                all_faces.append((v_off + a, v_off + c, v_off + b))
            else:
                all_faces.append((v_off + a, v_off + b, v_off + c))
        f_end = len(all_faces)
        ranges.append((part["name"], f_start, f_end))

        p_min = [round(min(v[k] for v in tverts), 4) for k in range(3)]
        p_max = [round(max(v[k] for v in tverts), 4) for k in range(3)]
        part_summaries.append({
            "name": part["name"],
            "primitive": part["primitive"],
            "operation": part["operation"],
            "vertex_count": len(tverts),
            "face_count": f_end - f_start,
            "color": part["color"],
            "metallic": part["metallic"],
            "roughness": part["roughness"],
            "translate": part["translate"],
            "rotate": part["rotate"],
            "scale": part["scale"],
            "bounds": {"min": p_min, "max": p_max},
        })

    return all_verts, all_faces, part_summaries, ranges


def build_studio_3d_window_event(
    model_or_obj: dict[str, Any] | str,
    *,
    title: str | None = None,
    width: int = 780,
    height: int = 560,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist ``kind='studio_3d'`` window event aligned with ``open3DStudioWindow``."""
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)

    if isinstance(model_or_obj, str):
        model_id = "mesh-preview"
        resolved_title = title or "3D Studio"
        obj_text = model_or_obj
        stl_text = ""
        parts: list[dict[str, Any]] = []
        metrics = describe_3d_mesh(obj_text)
        color, metallic, roughness = "#8a98ff", 0.2, 0.55
    elif isinstance(model_or_obj, dict):
        model_id = _validate_model_id(str(model_or_obj.get("model_id") or "mesh-preview"))
        resolved_title = title or str(model_or_obj.get("title") or model_id)
        obj_text = str(model_or_obj.get("obj") or "")
        stl_text = str(model_or_obj.get("stl") or "")
        parts = copy.deepcopy(model_or_obj.get("parts") or [])
        metrics = model_or_obj.get("metrics") or describe_3d_mesh(model_or_obj)
        p0 = parts[0] if parts and isinstance(parts[0], dict) else {}
        color = _clean_hex_color(p0.get("color"), "#8a98ff")
        metallic = float(p0.get("metallic", 0.2))
        roughness = float(p0.get("roughness", 0.55))
    else:
        raise ValueError("model_or_obj must be a 3D model record dict or OBJ string")

    app_spec = build_studio_3d_app(
        app_id=f"studio-{model_id}"[:48],
        title=resolved_title,
        initial_obj=obj_text,
        initial_color=color,
        initial_metallic=metallic,
        initial_roughness=roughness,
        width=clean_w,
        height=clean_h,
    )
    rendered = render_sandboxed_app_html(app_spec)
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.studio_3d.open",
        "kind": "studio_3d",
        "action": "open_studio_3d",
        "model_id": model_id,
        "title": resolved_title,
        "icon": "cube",
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "obj": obj_text,
        "stl": stl_text,
        "parts": parts,
        "metrics": metrics,
        "summary": metrics.get("summary", ""),
        "sandbox": WINDOW_APP_SANDBOX,
        "csp": WINDOW_APP_CSP,
        "srcdoc": rendered["html"],
        "sha256": rendered["sha256"],
        "window_opts": {
            "singletonKey": f"studio_3d:{model_id}",
            "kind": "studio_3d",
            "title": resolved_title,
            "icon": "cube",
            "w": clean_w,
            "h": clean_h,
            "sandbox": WINDOW_APP_SANDBOX,
            "allowMultiple": False,
        },
        "mobile_modal": {
            "title": resolved_title,
            "icon": "cube",
            "sandbox": WINDOW_APP_SANDBOX,
        },
    }


def create_or_edit_3d_model(
    state_dir: str | Path | None = None,
    *,
    model_id: str = "model-1",
    title: str | None = None,
    action: str = "create",
    primitive: str | None = None,
    params: dict[str, Any] | None = None,
    parts: list[dict[str, Any]] | None = None,
    part: dict[str, Any] | None = None,
    part_name: str | None = None,
    translate: Any = None,
    rotate: Any = None,
    scale: Any = None,
    color: str | None = None,
    metallic: float | None = None,
    roughness: float | None = None,
    obj_text: str | None = None,
    stl_data: str | bytes | None = None,
    csg_resolution: int = 14,
) -> dict[str, Any]:
    """Create, iteratively edit, export (.obj + .stl), persist, and describe a 3D model."""
    slug = _validate_model_id(model_id)
    act = str(action or "create").strip().lower()
    if act not in ("create", "edit", "update", "add_part", "update_part", "remove_part", "transform"):
        raise ValueError(
            f"Unknown 3D action {action!r}. Valid: create, edit, update, add_part, update_part, remove_part, transform"
        )

    existing: dict[str, Any] | None = None
    models_dir: Path | None = None
    meta_path: Path | None = None
    if state_dir is not None:
        resolved_state = _resolve_state_dir(state_dir)
        models_dir = resolved_state / MODELS_3D_DIRNAME
        meta_path = _safe_child_path(models_dir, f"{slug}.json")
        if meta_path.is_file():
            existing = _read_bounded_json(meta_path, MAX_3D_FILE_BYTES)

    clean_title = _validate_text(
        title if title is not None else (existing.get("title") if existing else slug),
        "title",
        MAX_TITLE_CHARS,
        minimum=1,
        strip=True,
    )

    verts: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    part_specs: list[dict[str, Any]] = []
    part_summaries: list[dict[str, Any]] = []
    face_ranges: list[tuple[str, int, int]] | None = None

    if obj_text is not None or stl_data is not None:
        parsed = parse_obj(obj_text) if obj_text is not None else parse_stl(stl_data)
        verts, faces = parsed["vertices"], parsed["faces"]
        if any(x is not None for x in (translate, rotate, scale)):
            sc = _vec3(scale, (1.0, 1.0, 1.0), "scale")
            rot = _vec3(rotate, (0.0, 0.0, 0.0), "rotate")
            tr = _vec3(translate, (0.0, 0.0, 0.0), "translate")
            flip = (sc[0] * sc[1] * sc[2]) < 0.0
            verts = [_transform_point(v, sc, rot, tr) for v in verts]
            if flip:
                faces = [(a, c, b) for a, b, c in faces]
        part_summaries = parsed.get("parts", [])
    else:
        if act in ("edit", "update", "add_part", "update_part", "remove_part", "transform"):
            if existing is None:
                raise KeyError(f"3D model {slug!r} not found for action {act!r}")
            part_specs = copy.deepcopy(existing.get("part_specs") or [])
            if not part_specs and isinstance(existing.get("obj"), str):
                # Transform an imported OBJ model
                parsed = parse_obj(existing["obj"])
                verts, faces = parsed["vertices"], parsed["faces"]
                sc = _vec3(scale, (1.0, 1.0, 1.0), "scale")
                rot = _vec3(rotate, (0.0, 0.0, 0.0), "rotate")
                tr = _vec3(translate, (0.0, 0.0, 0.0), "translate")
                flip = (sc[0] * sc[1] * sc[2]) < 0.0
                verts = [_transform_point(v, sc, rot, tr) for v in verts]
                if flip:
                    faces = [(a, c, b) for a, b, c in faces]
                part_summaries = parsed.get("parts", [])
            else:
                if act == "add_part":
                    raw_new = part if isinstance(part, dict) else {
                        "name": part_name or f"{primitive or 'box'}_{len(part_specs) + 1}",
                        "primitive": primitive or "box",
                        "params": params or {},
                        "translate": translate,
                        "rotate": rotate,
                        "scale": scale,
                        "color": color,
                        "metallic": metallic,
                        "roughness": roughness,
                    }
                    new_norm = _normalize_3d_part(raw_new, len(part_specs))
                    if any(p["name"] == new_norm["name"] for p in part_specs):
                        raise ValueError(f"Part {new_norm['name']!r} already exists in model {slug!r}")
                    part_specs.append(new_norm)
                elif act == "remove_part":
                    target_name = str(part_name or (part.get("name") if isinstance(part, dict) else "")).strip()
                    before = len(part_specs)
                    part_specs = [p for p in part_specs if p["name"] != target_name]
                    if len(part_specs) == before:
                        raise KeyError(f"Part {target_name!r} not found in model {slug!r}")
                    if not part_specs:
                        raise ValueError("Cannot remove the last remaining part of a 3D model")
                elif act in ("update_part", "edit", "update"):
                    if parts is not None:
                        part_specs = [_normalize_3d_part(p, i) for i, p in enumerate(parts)]
                    else:
                        patch = part if isinstance(part, dict) else {}
                        target_name = str(part_name or patch.get("name") or (part_specs[0]["name"] if len(part_specs) == 1 else "")).strip()
                        matched = [p for p in part_specs if p["name"] == target_name]
                        if not matched:
                            raise KeyError(f"Part {target_name!r} not found in model {slug!r}")
                        dst = matched[0]
                        merged = copy.deepcopy(dst)
                        for k, v in patch.items():
                            if k == "params" and isinstance(v, dict):
                                merged["params"] = {**(merged.get("params") or {}), **v}
                            elif v is not None:
                                merged[k] = v
                        if primitive is not None:
                            merged["primitive"] = primitive
                        if isinstance(params, dict):
                            merged["params"] = {**(merged.get("params") or {}), **params}
                        if translate is not None:
                            merged["translate"] = translate
                        if rotate is not None:
                            merged["rotate"] = rotate
                        if scale is not None:
                            merged["scale"] = scale
                        if color is not None:
                            merged["color"] = color
                        if metallic is not None:
                            merged["metallic"] = metallic
                        if roughness is not None:
                            merged["roughness"] = roughness
                        normed = _normalize_3d_part(merged, 0)
                        dst.clear()
                        dst.update(normed)
                elif act == "transform":
                    dt = _vec3(translate, (0.0, 0.0, 0.0), "translate")
                    dr = _vec3(rotate, (0.0, 0.0, 0.0), "rotate")
                    ds = _vec3(scale, (1.0, 1.0, 1.0), "scale")
                    for p in part_specs:
                        p["translate"] = [p["translate"][k] + dt[k] for k in range(3)]
                        p["rotate"] = [p["rotate"][k] + dr[k] for k in range(3)]
                        p["scale"] = [p["scale"][k] * ds[k] for k in range(3)]
                        if color is not None:
                            p["color"] = _clean_hex_color(color)
                        if metallic is not None:
                            p["metallic"] = round(_unit_float(metallic, 0.2, "metallic"), 4)
                        if roughness is not None:
                            p["roughness"] = round(_unit_float(roughness, 0.55, "roughness"), 4)

                verts, faces, part_summaries, face_ranges = _build_geometry_from_parts(
                    part_specs, csg_resolution=csg_resolution
                )
        else:
            if parts is not None:
                part_specs = [_normalize_3d_part(p, i) for i, p in enumerate(parts)]
            else:
                part_specs = [_normalize_3d_part({
                    "name": part_name or (primitive or "box"),
                    "primitive": primitive or "box",
                    "params": params or {},
                    "translate": translate,
                    "rotate": rotate,
                    "scale": scale,
                    "color": color,
                    "metallic": metallic,
                    "roughness": roughness,
                }, 0)]
            verts, faces, part_summaries, face_ranges = _build_geometry_from_parts(
                part_specs, csg_resolution=csg_resolution
            )

    obj_out = export_obj(verts, faces, name=slug, part_face_ranges=face_ranges)
    stl_out = export_stl(verts, faces, name=slug, binary=False)
    assert isinstance(stl_out, str)
    metrics = describe_3d_mesh({"vertices": verts, "faces": faces, "parts": part_summaries})

    now = round(time.time(), 3)
    revision = int(existing.get("revision", 0)) + 1 if isinstance(existing, dict) else 1
    created_at = existing.get("created_at", now) if isinstance(existing, dict) else now
    record: dict[str, Any] = {
        "schema": MODEL_3D_SCHEMA,
        "version": 1,
        "model_id": slug,
        "title": clean_title,
        "revision": revision,
        "created_at": created_at,
        "updated_at": now,
        "part_specs": part_specs,
        "parts": part_summaries,
        "metrics": metrics,
        "summary": metrics["summary"],
        "obj": obj_out,
        "stl": stl_out,
        "obj_sha256": _sha256_text(obj_out),
    }

    if state_dir is not None and models_dir is not None and meta_path is not None:
        resolved_state = _resolve_state_dir(state_dir)
        obj_path = _safe_child_path(models_dir, f"{slug}.obj")
        stl_path = _safe_child_path(models_dir, f"{slug}.stl")
        with _IO_LOCK:
            if not meta_path.is_file() and models_dir.is_dir():
                count = sum(1 for p in models_dir.glob("*.json") if p.is_file())
                if count >= MAX_3D_MODELS:
                    raise ValueError(f"Maximum 3D models limit ({MAX_3D_MODELS}) reached")
            _atomic_write_text(obj_path, obj_out)
            _atomic_write_text(stl_path, stl_out)
            _atomic_write_json(meta_path, record)
        _best_effort_audit(
            resolved_state,
            "model_3d.upsert",
            {
                "model_id": slug,
                "action": act,
                "revision": revision,
                "vertices": metrics["vertex_count"],
                "faces": metrics["face_count"],
            },
        )
        record["files"] = {"json": str(meta_path), "obj": str(obj_path), "stl": str(stl_path)}

    record["ui_event"] = build_studio_3d_window_event(record)
    return record


class Agent3DModelRegistry:
    """Persistent registry for 3D models stored under ``<state_dir>/models_3d/``."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self.state_dir: Path | None = _resolve_state_dir(state_dir) if state_dir is not None else None

    @staticmethod
    def _models_dir(state_dir: str | Path) -> Path:
        return _resolve_state_dir(state_dir) / MODELS_3D_DIRNAME

    @_dual_method()
    def create_or_edit(self, state_dir: str | Path, **kwargs) -> dict[str, Any]:
        return create_or_edit_3d_model(state_dir, **kwargs)

    @_dual_method("model_id")
    def get_model(self, state_dir: str | Path, model_id: str) -> dict[str, Any] | None:
        slug = _validate_model_id(model_id)
        meta_path = _safe_child_path(self._models_dir(state_dir), f"{slug}.json")
        if not meta_path.is_file():
            return None
        rec = _read_bounded_json(meta_path, MAX_3D_FILE_BYTES)
        if rec.get("schema") != MODEL_3D_SCHEMA or rec.get("model_id") != slug:
            raise ValueError(f"Corrupt 3D model metadata for {slug!r}")
        return rec

    @_dual_method()
    def list_models(self, state_dir: str | Path) -> list[dict[str, Any]]:
        mdir = self._models_dir(state_dir)
        if not mdir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(mdir.glob("*.json")):
            if not path.is_file():
                continue
            try:
                rec = _read_bounded_json(path, MAX_3D_FILE_BYTES)
                if rec.get("schema") != MODEL_3D_SCHEMA:
                    continue
                slug = _validate_model_id(rec.get("model_id"))
                if path.stem != slug:
                    continue
                metrics = rec.get("metrics") or {}
                items.append({
                    "model_id": slug,
                    "title": rec.get("title", slug),
                    "revision": rec.get("revision", 1),
                    "vertex_count": metrics.get("vertex_count", 0),
                    "face_count": metrics.get("face_count", 0),
                    "is_watertight": metrics.get("is_watertight", False),
                    "summary": rec.get("summary", ""),
                    "updated_at": rec.get("updated_at"),
                })
            except (OSError, ValueError):
                continue
        return items

    @_dual_method("model_id")
    def delete_model(self, state_dir: str | Path, model_id: str) -> bool:
        resolved = _resolve_state_dir(state_dir)
        slug = _validate_model_id(model_id)
        mdir = resolved / MODELS_3D_DIRNAME
        removed = False
        with _IO_LOCK:
            for ext in (".json", ".obj", ".stl"):
                target = _safe_child_path(mdir, f"{slug}{ext}")
                if target.is_file():
                    target.unlink()
                    removed = True
        if removed:
            _best_effort_audit(resolved, "model_3d.delete", {"model_id": slug})
        return removed


# ---------------------------------------------------------------------------
# Part 1C: Script Pop-Up & Terminal Window Event Envelopes
# ---------------------------------------------------------------------------
_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".sh": "bash",
    ".ps1": "powershell",
    ".sql": "sql",
    ".rs": "rust",
    ".go": "go",
    ".c": "c",
    ".cpp": "cpp",
    ".cu": "cuda",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}


def build_script_window_event(
    *,
    filename: str,
    code: str,
    language: str = "",
    title: str | None = None,
    editable: bool = True,
    runnable: bool = True,
    width: int = 700,
    height: int = 520,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a clean ``kind='script_popup'`` window event envelope for ``openScriptWindow``."""
    clean_file = _validate_text(filename, "filename", 128, minimum=1, strip=True)
    if "/" in clean_file or "\\" in clean_file or ".." in clean_file:
        clean_file = Path(clean_file).name
        if not clean_file or ".." in clean_file:
            raise ValueError(f"Invalid script filename {filename!r}")
    clean_code = _validate_text(code, "code", MAX_SCRIPT_CHARS, minimum=0)
    norm_code = clean_code.replace("\r\n", "\n").replace("\r", "\n")
    inferred_lang = _EXT_TO_LANG.get(Path(clean_file).suffix.lower(), "text")
    clean_lang = _validate_text(language or inferred_lang, "language", 32, minimum=1, strip=True).lower()
    clean_title = _validate_text(title or clean_file, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")

    line_count = norm_code.count("\n") + (1 if norm_code else 0)
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.script_popup.open",
        "kind": "script_popup",
        "action": "open_script_popup",
        "filename": clean_file,
        "language": clean_lang,
        "title": clean_title,
        "code": norm_code,
        "line_count": line_count,
        "bytes": len(norm_code.encode("utf-8")),
        "sha256": _sha256_text(norm_code),
        "editable": bool(editable),
        "runnable": bool(runnable),
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": f"script:{clean_file}",
            "kind": "script_popup",
            "title": clean_title,
            "icon": "text",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": True,
        },
        "mobile_modal": {
            "title": clean_title,
            "icon": "text",
        },
    }


def build_terminal_window_event(
    *,
    command: str = "",
    tool_name: str = "",
    output: str = "",
    exit_code: int | None = 0,
    status: str | None = None,
    duration_ms: float = 0.0,
    entries: list[dict[str, Any]] | None = None,
    title: str = "Terminal",
    auto_pop: bool = True,
    width: int = 720,
    height: int = 440,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a clean ``kind='terminal_popup'`` window event envelope for ``openTerminalWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")

    now = round(time.time(), 3)

    def _normalize_entry(raw: dict[str, Any]) -> dict[str, Any]:
        cmd = _validate_text(str(raw.get("command") or ""), "command", 2000, minimum=0)
        tname = _validate_text(str(raw.get("tool_name") or ""), "tool_name", 100, minimum=0)
        out = _validate_text(str(raw.get("output") or ""), "output", MAX_TERMINAL_OUTPUT_CHARS, minimum=0)
        ec_raw = raw.get("exit_code", 0)
        ec = None if ec_raw is None else int(ec_raw)
        st_raw = raw.get("status")
        if st_raw is None:
            st = "running" if ec is None else ("ok" if ec == 0 else "error")
        else:
            st = str(st_raw).strip().lower()
            if st not in ("ok", "error", "running"):
                raise ValueError(f"terminal entry status must be ok, error, or running (got {st_raw!r})")
        dur = max(0.0, float(raw.get("duration_ms", 0.0)))
        if not math.isfinite(dur):
            dur = 0.0
        return {
            "command": cmd,
            "tool_name": tname,
            "output": out.replace("\r\n", "\n").replace("\r", "\n"),
            "exit_code": ec,
            "status": st,
            "duration_ms": round(dur, 2),
            "at": float(raw.get("at", now)),
        }

    norm_entries: list[dict[str, Any]] = []
    if entries is not None:
        if not isinstance(entries, (list, tuple)):
            raise ValueError("entries must be a list of terminal entry dicts")
        if len(entries) > MAX_TERMINAL_ENTRIES:
            raise ValueError(f"At most {MAX_TERMINAL_ENTRIES} terminal entries allowed")
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("each terminal entry must be a dict")
            norm_entries.append(_normalize_entry(item))
    elif command or tool_name or output:
        norm_entries.append(_normalize_entry({
            "command": command,
            "tool_name": tool_name,
            "output": output,
            "exit_code": exit_code,
            "status": status,
            "duration_ms": duration_ms,
            "at": now,
        }))

    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.terminal_popup.open",
        "kind": "terminal_popup",
        "action": "open_terminal_popup",
        "title": clean_title,
        "auto_pop": bool(auto_pop),
        "entries": norm_entries,
        "entry_count": len(norm_entries),
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "terminal:main",
            "kind": "terminal_popup",
            "title": clean_title,
            "icon": "cpu",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {
            "title": clean_title,
            "icon": "cpu",
        },
    }


# ---------------------------------------------------------------------------
# Part 1D: 5 Additional Minimalist Workspace Window Event Envelopes (#62)
# ---------------------------------------------------------------------------
def _validate_safe_media_src(src: Any, field: str = "src", *, required: bool = True) -> str:
    if src is None or str(src).strip() == "":
        if required:
            raise ValueError(f"{field} is required")
        return ""
    if type(src) is not str:
        raise ValueError(f"{field} must be a string")
    text = src.strip()
    if "\x00" in text or len(text) > 12_000_000:
        raise ValueError(f"{field} is invalid or exceeds size limit")
    if _SAFE_MEDIA_SRC_RE.match(text) is None:
        raise AppSandboxSecurityError(
            f"{field} must be a safe data:(image|audio|video) URI, blob: URI, or same-origin /api/ path "
            "(external http(s):// and javascript: URIs are blocked).",
            violations=[f"unsafe_media_src:{field}"],
        )
    return text


def _validate_rel_workspace_path(rel_path: Any, field: str = "path") -> str:
    if type(rel_path) is not str:
        raise ValueError(f"{field} must be a string")
    clean = rel_path.strip().replace("\\", "/")
    if not clean:
        return ""
    if (
        "\x00" in clean
        or clean.startswith("/")
        or re.match(r"^[A-Za-z]:", clean)
        or ".." in clean.split("/")
    ):
        raise ValueError(f"{field} must be a safe workspace-relative path (got {rel_path!r})")
    if len(clean) > 260:
        raise ValueError(f"{field} exceeds 260 characters")
    return clean


def _validate_math_expression(expr: Any) -> str:
    text = _validate_text(expr, "expression", 200, minimum=1, strip=True)
    if _SAFE_MATH_EXPR_RE.match(text) is None:
        raise ValueError("Math expression contains disallowed characters")
    for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        if ident.lower() not in _SAFE_MATH_IDENTS:
            raise ValueError(
                f"Disallowed identifier {ident!r} in math expression. "
                f"Allowed: {', '.join(sorted(_SAFE_MATH_IDENTS))}"
            )
    return text


def build_audio_deck_window_event(
    *,
    src: str = "",
    title: str = "Audio Deck",
    filename: str = "",
    mime_type: str = "audio/wav",
    playback_rate: float = 1.0,
    autoplay: bool = False,
    duration_s: float | None = None,
    peaks: list[float] | None = None,
    width: int = 540,
    height: int = 320,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist ``kind='audio_deck'`` window event for ``openAudioDeckWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    clean_src = _validate_safe_media_src(src, "src", required=False)
    clean_file = _validate_text(filename, "filename", 128, minimum=0, strip=True)
    clean_mime = _validate_text(mime_type, "mime_type", 64, minimum=1, strip=True).lower()
    if not clean_mime.startswith("audio/"):
        raise ValueError("mime_type must start with 'audio/'")
    rate = _pos_float(playback_rate, 1.0, "playback_rate", minimum=0.25, maximum=4.0)
    dur = None if duration_s is None else round(_pos_float(duration_s, 0.0, "duration_s", minimum=0.0, maximum=86400.0), 3)
    norm_peaks: list[float] = []
    if peaks is not None:
        if not isinstance(peaks, (list, tuple)) or len(peaks) > 1024:
            raise ValueError("peaks must be a list of at most 1024 numbers")
        for p in peaks:
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)):
                raise ValueError("peaks must contain finite numbers")
            norm_peaks.append(round(max(0.0, min(1.0, abs(float(p)))), 4))
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.audio_deck.open",
        "kind": "audio_deck",
        "action": "open_audio_deck",
        "title": clean_title,
        "src": clean_src,
        "filename": clean_file,
        "mime_type": clean_mime,
        "playback_rate": round(rate, 3),
        "autoplay": bool(autoplay),
        "duration_s": dur,
        "peaks": norm_peaks,
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "audio_deck:main",
            "kind": "audio_deck",
            "title": clean_title,
            "icon": "music",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {"title": clean_title, "icon": "music"},
    }


def build_media_inspector_window_event(
    *,
    src: str = "",
    compare_src: str = "",
    media_type: str = "image",
    compare_mode: str = "single",
    title: str = "Media Inspector",
    filename: str = "",
    width_px: int | None = None,
    height_px: int | None = None,
    fps: float | None = None,
    zoom: float = 1.0,
    width: int = 760,
    height: int = 560,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist ``kind='media_inspector'`` window event for ``openMediaInspectorWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    mtype = str(media_type or "image").strip().lower()
    if mtype not in ("image", "video", "gif", "diff"):
        raise ValueError("media_type must be image, video, gif, or diff")
    cmode = str(compare_mode or ("slider" if compare_src else "single")).strip().lower()
    if cmode not in ("single", "side_by_side", "slider"):
        raise ValueError("compare_mode must be single, side_by_side, or slider")
    clean_src = _validate_safe_media_src(src, "src", required=False)
    clean_cmp = _validate_safe_media_src(compare_src, "compare_src", required=False)
    clean_file = _validate_text(filename, "filename", 128, minimum=0, strip=True)
    w_px = None if width_px is None else _validate_bounded_int(int(width_px), "width_px", 1, 32768)
    h_px = None if height_px is None else _validate_bounded_int(int(height_px), "height_px", 1, 32768)
    clean_fps = None if fps is None else round(_pos_float(fps, 24.0, "fps", minimum=1.0, maximum=240.0), 2)
    clean_zoom = round(_pos_float(zoom, 1.0, "zoom", minimum=0.1, maximum=16.0), 3)
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.media_inspector.open",
        "kind": "media_inspector",
        "action": "open_media_inspector",
        "title": clean_title,
        "media_type": mtype,
        "compare_mode": cmode,
        "src": clean_src,
        "compare_src": clean_cmp,
        "filename": clean_file,
        "dimensions": {"width": w_px, "height": h_px},
        "fps": clean_fps,
        "zoom": clean_zoom,
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "media_inspector:main",
            "kind": "media_inspector",
            "title": clean_title,
            "icon": "image",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {"title": clean_title, "icon": "image"},
    }


def build_gpu_hud_window_event(
    *,
    title: str = "GPU HUD",
    pinned: bool = True,
    corner: str = "bottom-right",
    poll_ms: int = 2000,
    endpoints: list[str] | tuple[str, ...] = ("/api/status", "/health"),
    metrics: dict[str, Any] | None = None,
    width: int = 340,
    height: int = 230,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist pin-able ``kind='gpu_hud'`` window event for ``openGpuHudWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    clean_corner = str(corner or "bottom-right").strip().lower()
    if clean_corner not in ("top-right", "bottom-right", "top-left", "bottom-left"):
        raise ValueError("corner must be top-right, bottom-right, top-left, or bottom-left")
    clean_poll = _validate_bounded_int(int(poll_ms), "poll_ms", 500, 30_000)
    clean_eps: list[str] = []
    for ep in endpoints:
        ep_s = str(ep or "").strip()
        if ep_s not in _GPU_HUD_ALLOWED_ENDPOINTS:
            raise AppSandboxSecurityError(
                f"GPU HUD endpoint {ep_s!r} not in allowlist: {', '.join(sorted(_GPU_HUD_ALLOWED_ENDPOINTS))}",
                violations=[f"unsafe_hud_endpoint:{ep_s}"],
            )
        if ep_s not in clean_eps:
            clean_eps.append(ep_s)
    if not clean_eps:
        clean_eps = ["/api/status", "/health"]
    clean_metrics = _validate_json_value(metrics) if isinstance(metrics, dict) else {}
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.gpu_hud.open",
        "kind": "gpu_hud",
        "action": "open_gpu_hud",
        "title": clean_title,
        "pinned": bool(pinned),
        "corner": clean_corner,
        "poll_ms": clean_poll,
        "endpoints": clean_eps,
        "metrics": clean_metrics,
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "gpu_hud:main",
            "kind": "gpu_hud",
            "title": clean_title,
            "icon": "pulse",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {"title": clean_title, "icon": "pulse"},
    }


def build_file_explorer_window_event(
    *,
    title: str = "Workspace",
    root_label: str = "workspace",
    selected_path: str = "",
    entries: list[dict[str, Any]] | None = None,
    preview_code: str = "",
    editable: bool = True,
    width: int = 760,
    height: int = 540,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist ``kind='file_explorer'`` window event for ``openFileExplorerWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    clean_root = _validate_text(root_label, "root_label", 64, minimum=1, strip=True)
    clean_sel = _validate_rel_workspace_path(selected_path, "selected_path")
    clean_preview = _validate_text(preview_code, "preview_code", MAX_SCRIPT_CHARS, minimum=0)
    norm_entries: list[dict[str, Any]] = []
    if entries is not None:
        if not isinstance(entries, (list, tuple)) or len(entries) > 512:
            raise ValueError("entries must be a list of at most 512 file/dir items")
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"entries[{idx}] must be an object")
            epath = _validate_rel_workspace_path(item.get("path", ""), f"entries[{idx}].path")
            if not epath:
                raise ValueError(f"entries[{idx}].path must not be empty")
            ekind = str(item.get("kind") or "file").strip().lower()
            if ekind not in ("file", "dir"):
                raise ValueError(f"entries[{idx}].kind must be 'file' or 'dir'")
            rec: dict[str, Any] = {"path": epath, "kind": ekind}
            if "size_bytes" in item and item["size_bytes"] is not None:
                rec["size_bytes"] = max(0, int(item["size_bytes"]))
            if ekind == "file":
                rec["language"] = str(
                    item.get("language") or _EXT_TO_LANG.get(Path(epath).suffix.lower(), "text")
                )[:32]
            norm_entries.append(rec)
    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.file_explorer.open",
        "kind": "file_explorer",
        "action": "open_file_explorer",
        "title": clean_title,
        "root_label": clean_root,
        "selected_path": clean_sel,
        "entries": norm_entries,
        "entry_count": len(norm_entries),
        "preview_code": clean_preview.replace("\r\n", "\n").replace("\r", "\n"),
        "editable": bool(editable),
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "file_explorer:main",
            "kind": "file_explorer",
            "title": clean_title,
            "icon": "book",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {"title": clean_title, "icon": "book"},
    }


def _parse_csv_to_series(csv_text: str) -> list[dict[str, Any]]:
    import csv as _csv
    import io as _io

    rows = [r for r in _csv.reader(_io.StringIO(csv_text.strip())) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("csv_text must include a header row and at least 1 data row")
    headers = [h.strip() or f"col_{i}" for i, h in enumerate(rows[0])]
    if len(headers) < 2:
        raise ValueError("csv_text must contain at least 2 columns (x and y)")
    xs: list[float] = []
    ys_cols: list[list[float]] = [[] for _ in range(len(headers) - 1)]
    for r in rows[1:2001]:
        if len(r) < 2:
            continue
        xv = float(r[0])
        if not math.isfinite(xv):
            raise ValueError("csv_text contains non-finite numbers")
        xs.append(xv)
        for ci in range(1, min(len(headers), len(r))):
            yv = float(r[ci])
            if not math.isfinite(yv):
                raise ValueError("csv_text contains non-finite numbers")
            ys_cols[ci - 1].append(yv)
    palette = ("#8a98ff", "#22c55e", "#ff7887", "#38bdf8", "#fbbf24")
    return [
        {
            "name": headers[ci + 1],
            "x": list(xs[: len(ys_cols[ci])]),
            "y": list(ys_cols[ci]),
            "color": palette[ci % len(palette)],
        }
        for ci in range(len(ys_cols))
        if ys_cols[ci]
    ]


def build_data_plotter_window_event(
    *,
    title: str = "Data Plotter",
    chart_type: str = "line",
    series: list[dict[str, Any]] | None = None,
    expression: str = "",
    x_range: list[float] | tuple[float, float] = (-10.0, 10.0),
    csv_text: str = "",
    x_label: str = "x",
    y_label: str = "y",
    width: int = 740,
    height: int = 520,
    open_mode: str = "auto",
) -> dict[str, Any]:
    """Build a minimalist ``kind='data_plotter'`` window event for ``openDataPlotterWindow``."""
    clean_title = _validate_text(title, "title", MAX_TITLE_CHARS, minimum=1, strip=True)
    ctype = str(chart_type or ("function" if expression else "line")).strip().lower()
    if ctype not in ("line", "bar", "scatter", "function"):
        raise ValueError("chart_type must be line, bar, scatter, or function")
    clean_expr = _validate_math_expression(expression) if str(expression or "").strip() else ""
    if not isinstance(x_range, (list, tuple)) or len(x_range) != 2:
        raise ValueError("x_range must be a [xmin, xmax] pair")
    xmin, xmax = float(x_range[0]), float(x_range[1])
    if not (math.isfinite(xmin) and math.isfinite(xmax) and xmin < xmax):
        raise ValueError("x_range must have finite xmin < xmax")

    norm_series: list[dict[str, Any]] = []
    if str(csv_text or "").strip():
        norm_series.extend(_parse_csv_to_series(str(csv_text)))
    if series is not None:
        if not isinstance(series, (list, tuple)) or len(series) > 32:
            raise ValueError("series must be a list of at most 32 series objects")
        palette = ("#8a98ff", "#22c55e", "#ff7887", "#38bdf8", "#fbbf24")
        for idx, s in enumerate(series):
            if not isinstance(s, dict):
                raise ValueError(f"series[{idx}] must be an object")
            raw_y = s.get("y")
            if not isinstance(raw_y, (list, tuple)) or len(raw_y) == 0 or len(raw_y) > 4096:
                raise ValueError(f"series[{idx}].y must be a non-empty list of <= 4096 numbers")
            ys = [float(v) for v in raw_y]
            if not all(math.isfinite(v) for v in ys):
                raise ValueError(f"series[{idx}].y must contain finite numbers")
            raw_x = s.get("x")
            if raw_x is None:
                xs = [float(i) for i in range(len(ys))]
            else:
                if not isinstance(raw_x, (list, tuple)) or len(raw_x) != len(ys):
                    raise ValueError(f"series[{idx}].x length must match y")
                xs = [float(v) for v in raw_x]
                if not all(math.isfinite(v) for v in xs):
                    raise ValueError(f"series[{idx}].x must contain finite numbers")
            norm_series.append({
                "name": _validate_text(str(s.get("name") or f"series_{idx + 1}"), "series.name", 64, minimum=1, strip=True),
                "x": xs,
                "y": ys,
                "color": _clean_hex_color(s.get("color"), palette[idx % len(palette)]),
            })

    clean_w = _validate_bounded_int(width, "width", MIN_WINDOW_WIDTH, MAX_WINDOW_WIDTH)
    clean_h = _validate_bounded_int(height, "height", MIN_WINDOW_HEIGHT, MAX_WINDOW_HEIGHT)
    if open_mode not in ("auto", "window", "modal"):
        raise ValueError("open_mode must be 'auto', 'window', or 'modal'")
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "type": "helix.data_plotter.open",
        "kind": "data_plotter",
        "action": "open_data_plotter",
        "title": clean_title,
        "chart_type": ctype,
        "series": norm_series,
        "series_count": len(norm_series),
        "expression": clean_expr,
        "x_range": [round(xmin, 6), round(xmax, 6)],
        "x_label": _validate_text(str(x_label or "x"), "x_label", 48, minimum=1, strip=True),
        "y_label": _validate_text(str(y_label or "y"), "y_label", 48, minimum=1, strip=True),
        "width": clean_w,
        "height": clean_h,
        "open_mode": open_mode,
        "window_opts": {
            "singletonKey": "data_plotter:main",
            "kind": "data_plotter",
            "title": clean_title,
            "icon": "pulse",
            "w": clean_w,
            "h": clean_h,
            "allowMultiple": False,
        },
        "mobile_modal": {"title": clean_title, "icon": "pulse"},
    }


def build_workspace_window_event(kind: str, **kwargs) -> dict[str, Any]:
    """Unified builder for any minimalist HELIX workspace window kind."""
    clean_kind = str(kind or "").strip().lower()
    if clean_kind == "audio_deck":
        return build_audio_deck_window_event(**kwargs)
    if clean_kind == "media_inspector":
        return build_media_inspector_window_event(**kwargs)
    if clean_kind == "gpu_hud":
        return build_gpu_hud_window_event(**kwargs)
    if clean_kind == "file_explorer":
        return build_file_explorer_window_event(**kwargs)
    if clean_kind == "data_plotter":
        return build_data_plotter_window_event(**kwargs)
    if clean_kind == "script_popup":
        return build_script_window_event(**kwargs)
    if clean_kind == "terminal_popup":
        return build_terminal_window_event(**kwargs)
    if clean_kind == "studio_3d":
        model_or_obj = kwargs.pop("model_or_obj", kwargs.pop("obj", ""))
        return build_studio_3d_window_event(model_or_obj, **kwargs)
    if clean_kind == "window_app":
        app = kwargs.pop("app", None) or kwargs
        return to_ui_launch_event(app, open_mode=str(kwargs.get("open_mode", "auto")))
    raise ValueError(
        f"Unknown workspace window kind {kind!r}. Valid kinds: {', '.join(WORKSPACE_WINDOW_KINDS)}"
    )


# ---------------------------------------------------------------------------
# Part 2A: Self-Extensible Python Tool AST Safety Gate & Bounded Executor
# ---------------------------------------------------------------------------
def _normalize_operator_modules(operator_approved_modules: Any) -> frozenset[str]:
    if not operator_approved_modules:
        return frozenset()
    if isinstance(operator_approved_modules, (str, bytes)) or not isinstance(
        operator_approved_modules, (list, tuple, set, frozenset)
    ):
        raise ValueError("operator_approved_modules must be a sequence of module names")
    out: set[str] = set()
    for mod in operator_approved_modules:
        if type(mod) is not str:
            raise ValueError("each operator_approved_module must be a string")
        clean = mod.strip()
        if clean not in OPERATOR_APPROVABLE_MODULES:
            raise ValueError(
                f"Module {clean!r} cannot be operator-approved. "
                f"Approvable modules: {', '.join(sorted(OPERATOR_APPROVABLE_MODULES))}"
            )
        out.add(clean)
    return frozenset(out)


def _is_module_allowed(module_name: str, allowed_modules: frozenset[str]) -> bool:
    if module_name in allowed_modules:
        return True
    if "." in module_name:
        root = module_name.split(".", 1)[0]
        if root in allowed_modules and root != "urllib":
            return True
    return False


def validate_tool_code_ast(
    code: str,
    *,
    operator_approved_modules: Any = (),
) -> dict[str, Any]:
    """Parse and AST-validate custom Python tool code fail-closed."""
    approved = _normalize_operator_modules(operator_approved_modules)
    allowed_modules = SAFE_TOOL_MODULES | approved
    errors: list[str] = []

    if type(code) is not str or not code.strip():
        return {
            "ok": False,
            "errors": ["Tool code must be a non-empty Python source string."],
            "entrypoint": None,
            "imports": [],
            "allowed_modules": sorted(allowed_modules),
        }
    if "\x00" in code:
        return {
            "ok": False,
            "errors": ["Tool code must not contain NUL bytes."],
            "entrypoint": None,
            "imports": [],
            "allowed_modules": sorted(allowed_modules),
        }
    if len(code) > MAX_TOOL_CODE_CHARS:
        return {
            "ok": False,
            "errors": [f"Tool code exceeds {MAX_TOOL_CODE_CHARS} characters (got {len(code)})."],
            "entrypoint": None,
            "imports": [],
            "allowed_modules": sorted(allowed_modules),
        }

    try:
        tree = ast.parse(code, filename="<agent_tool>", mode="exec")
    except SyntaxError as exc:
        return {
            "ok": False,
            "errors": [f"SyntaxError at line {exc.lineno}: {exc.msg}"],
            "entrypoint": None,
            "imports": [],
            "allowed_modules": sorted(allowed_modules),
        }

    run_fn: ast.FunctionDef | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "run":
            run_fn = stmt
        elif isinstance(stmt, ast.AsyncFunctionDef) and stmt.name == "run":
            errors.append("Entrypoint 'run' must be synchronous 'def run(args: dict) -> dict:', not async.")

    if run_fn is None:
        errors.append("Missing required top-level entrypoint 'def run(args: dict) -> dict:'.")
    else:
        pos_args = list(run_fn.args.posonlyargs) + list(run_fn.args.args)
        required_pos = len(pos_args) - len(run_fn.args.defaults)
        if len(pos_args) < 1 or required_pos > 1:
            errors.append(
                "Entrypoint 'run' must accept a single dict argument: 'def run(args: dict) -> dict:'."
            )
        if any(d is None for d in run_fn.args.kw_defaults):
            errors.append("Entrypoint 'run' cannot have required keyword-only arguments.")

    found_imports: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                found_imports.append(mod)
                if not _is_module_allowed(mod, allowed_modules):
                    if mod == "subprocess":
                        errors.append(
                            f"Line {node.lineno}: Module 'subprocess' is blocked unless explicitly operator-approved."
                        )
                    else:
                        errors.append(
                            f"Line {node.lineno}: Forbidden import {mod!r}. Allowed stdlib modules: "
                            + ", ".join(sorted(allowed_modules))
                        )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(f"Line {node.lineno}: Relative imports are forbidden in custom tools.")
                continue
            mod = node.module or ""
            found_imports.append(mod)
            if not _is_module_allowed(mod, allowed_modules):
                if mod == "subprocess":
                    errors.append(
                        f"Line {node.lineno}: Module 'subprocess' is blocked unless explicitly operator-approved."
                    )
                else:
                    errors.append(f"Line {node.lineno}: Forbidden import from {mod!r}.")
            for alias in node.names:
                if alias.name == "*":
                    errors.append(f"Line {node.lineno}: Wildcard 'import *' is forbidden.")
                elif alias.name.startswith("_"):
                    errors.append(f"Line {node.lineno}: Importing private symbol {alias.name!r} is forbidden.")
                elif mod == "time" and alias.name == "sleep":
                    errors.append(f"Line {node.lineno}: 'time.sleep' is forbidden in bounded tools.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_AST_NAMES:
                errors.append(f"Line {node.lineno}: Forbidden primitive/builtin {node.id!r}.")
            elif node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
                errors.append(f"Line {node.lineno}: Forbidden dunder identifier {node.id!r}.")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                errors.append(f"Line {node.lineno}: Forbidden dunder attribute access '.{attr}'.")
            elif attr in FORBIDDEN_AST_ATTRIBUTES:
                errors.append(f"Line {node.lineno}: Forbidden attribute access '.{attr}'.")
            elif attr == "sleep" and isinstance(node.value, ast.Name) and node.value.id == "time":
                errors.append(f"Line {node.lineno}: 'time.sleep' is forbidden in bounded tools.")
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and attr in ("system", "popen", "remove", "unlink", "rmdir", "environ", "kill")
            ):
                errors.append(f"Line {node.lineno}: Forbidden 'os.{attr}' call.")
        elif isinstance(node, ast.ClassDef):
            for kw in node.keywords:
                if kw.arg == "metaclass":
                    errors.append(f"Line {node.lineno}: Custom metaclasses are forbidden in custom tools.")
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "format"
                and isinstance(node.func.value, ast.Constant)
                and isinstance(node.func.value.value, str)
                and "__" in node.func.value.value
            ):
                errors.append(
                    f"Line {node.lineno}: Dunder pattern inside '.format()' template string is forbidden."
                )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "entrypoint": "run" if run_fn is not None else None,
        "imports": sorted(set(found_imports)),
        "allowed_modules": sorted(allowed_modules),
    }


def _build_safe_time_proxy() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        time=time.time,
        monotonic=time.monotonic,
        perf_counter=time.perf_counter,
        gmtime=time.gmtime,
        localtime=time.localtime,
        strftime=time.strftime,
        strptime=time.strptime,
        mktime=time.mktime,
        timezone=time.timezone,
    )


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    if mod is not None:
        return pow(base, exp, mod)
    if isinstance(exp, (int, float)) and abs(exp) > MAX_EXPONENT_WITHOUT_MOD:
        raise OverflowError(f"Exponent {exp} exceeds sandbox limit ({MAX_EXPONENT_WITHOUT_MOD})")
    return pow(base, exp)


def _make_safe_builtins(allowed_modules: frozenset[str]) -> dict[str, Any]:
    safe_time = _build_safe_time_proxy()

    def _safe_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level: int = 0):
        if level != 0:
            raise ImportError("Relative imports are blocked in custom tools")
        if not isinstance(name, str) or not _is_module_allowed(name, allowed_modules):
            raise ImportError(f"Module {name!r} is not allowed in custom tools")
        if name == "time":
            return safe_time
        mod = importlib.import_module(name)
        if fromlist:
            for item in fromlist:
                if isinstance(item, str) and item.startswith("_"):
                    raise ImportError(f"Importing private attribute {item!r} is blocked")
            return mod
        if "." in name:
            root = name.split(".", 1)[0]
            if root == "urllib":
                return types.SimpleNamespace(parse=mod)
            return importlib.import_module(root)
        return mod

    return {
        "__build_class__": __build_class__,
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "ascii": ascii,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "callable": callable,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": _safe_pow,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ArithmeticError": ArithmeticError,
        "AssertionError": AssertionError,
        "Exception": Exception,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "LookupError": LookupError,
        "OverflowError": OverflowError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "ZeroDivisionError": ZeroDivisionError,
    }


def _validate_tool_output(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise ToolExecutionError(f"Tool run(args) must return a dict, got {type(result).__name__}")
    try:
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolExecutionError(f"Tool output must be finite JSON-serializable dict: {exc}") from exc
    if len(encoded.encode("utf-8")) > MAX_TOOL_OUTPUT_BYTES:
        raise ToolExecutionError(f"Tool output exceeds {MAX_TOOL_OUTPUT_BYTES} bytes limit")
    return json.loads(encoded)


def _execute_tool_source_bounded(
    code: str,
    args: dict[str, Any],
    *,
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
    max_steps: int = DEFAULT_TOOL_MAX_STEPS,
    operator_approved_modules: Any = (),
) -> tuple[dict[str, Any], float]:
    """Execute pre-validated tool code in a bounded pure-Python namespace with deterministic timeout."""
    if not isinstance(args, dict):
        raise ValueError("Tool args must be a dict")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError("timeout_s must be a number")
    timeout_f = float(timeout_s)
    if timeout_f < MIN_TOOL_TIMEOUT_S or timeout_f > MAX_TOOL_TIMEOUT_S:
        raise ValueError(f"timeout_s must be between {MIN_TOOL_TIMEOUT_S} and {MAX_TOOL_TIMEOUT_S}")

    approved = _normalize_operator_modules(operator_approved_modules)
    allowed_modules = SAFE_TOOL_MODULES | approved
    compiled = compile(code, "<agent_tool>", "exec")
    safe_args = copy.deepcopy(args)

    outcome: dict[str, Any] = {}
    started = time.perf_counter()

    def _worker() -> None:
        deadline = time.monotonic() + timeout_f
        steps = 0

        def _trace(frame, event, arg):
            nonlocal steps
            steps += 1
            if steps > max_steps:
                raise ToolTimeoutError(f"Tool exceeded step budget ({max_steps} steps)")
            if (steps & 63) == 0 and time.monotonic() > deadline:
                raise ToolTimeoutError(f"Tool execution exceeded timeout ({timeout_f:.2f}s)")
            return _trace

        ns: dict[str, Any] = {
            "__builtins__": _make_safe_builtins(allowed_modules),
            "__name__": "__helix_agent_tool__",
        }
        sys.settrace(_trace)
        try:
            exec(compiled, ns, ns)  # noqa: S102 - AST-validated, restricted builtins namespace
            run_fn = ns.get("run")
            if not callable(run_fn):
                raise ToolExecutionError("Entrypoint 'run' is missing or not callable")
            if time.monotonic() > deadline:
                raise ToolTimeoutError(f"Tool execution exceeded timeout ({timeout_f:.2f}s)")
            raw_res = run_fn(safe_args)
            outcome["result"] = _validate_tool_output(raw_res)
        except BaseException as exc:  # noqa: BLE001 - capture worker exception safely
            outcome["error"] = exc
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=_worker, name="helix-agent-tool", daemon=True)
    thread.start()
    thread.join(timeout=timeout_f + 0.05)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    if thread.is_alive():
        raise ToolTimeoutError(f"Tool execution timed out after {timeout_f:.2f}s")
    if "error" in outcome:
        err = outcome["error"]
        if isinstance(err, (ToolTimeoutError, ToolExecutionError)):
            raise err
        raise ToolExecutionError(f"{type(err).__name__}: {err}") from err
    if "result" not in outcome:
        raise ToolExecutionError("Tool exited without producing a result")
    return outcome["result"], elapsed_ms


def _normalize_test_cases(test_cases: Any) -> list[dict[str, Any]]:
    if not isinstance(test_cases, (list, tuple)) or len(test_cases) == 0:
        raise ValueError("At least 1 self-test case is required in test_cases")
    if len(test_cases) > MAX_TOOL_TEST_CASES:
        raise ValueError(f"At most {MAX_TOOL_TEST_CASES} self-test cases are allowed")
    cleaned: list[dict[str, Any]] = []
    for idx, case in enumerate(test_cases):
        if not isinstance(case, dict):
            raise ValueError(f"test_cases[{idx}] must be an object")
        raw_args = case.get("args", case.get("input"))
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            raise ValueError(f"test_cases[{idx}].args must be an object")
        norm: dict[str, Any] = {
            "name": str(case.get("name") or f"case_{idx + 1}"),
            "args": copy.deepcopy(raw_args),
        }
        if "expected" in case:
            if not isinstance(case["expected"], dict):
                raise ValueError(f"test_cases[{idx}].expected must be an object")
            norm["expected"] = copy.deepcopy(case["expected"])
        if "expected_subset" in case:
            if not isinstance(case["expected_subset"], dict):
                raise ValueError(f"test_cases[{idx}].expected_subset must be an object")
            norm["expected_subset"] = copy.deepcopy(case["expected_subset"])
        if "expected_keys" in case:
            ek = case["expected_keys"]
            if not isinstance(ek, list) or not all(isinstance(k, str) for k in ek):
                raise ValueError(f"test_cases[{idx}].expected_keys must be a list of strings")
            norm["expected_keys"] = list(ek)
        if "expect_error" in case:
            norm["expect_error"] = bool(case["expect_error"])
        cleaned.append(norm)
    return cleaned


def validate_and_test_tool_code(
    code: str,
    test_cases: list[dict[str, Any]],
    *,
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
    max_steps: int = DEFAULT_TOOL_MAX_STEPS,
    operator_approved_modules: Any = (),
) -> dict[str, Any]:
    """Run AST safety gate AND bounded self-tests; returns structured fail-closed report."""
    ast_report = validate_tool_code_ast(code, operator_approved_modules=operator_approved_modules)
    if not ast_report["ok"]:
        return {
            "ok": False,
            "ast_ok": False,
            "tests_ok": False,
            "passed": 0,
            "failed": 0,
            "total": 0,
            "errors": list(ast_report["errors"]),
            "results": [],
            "entrypoint": ast_report["entrypoint"],
            "imports": ast_report["imports"],
            "allowed_modules": ast_report["allowed_modules"],
        }

    try:
        cases = _normalize_test_cases(test_cases)
    except ValueError as exc:
        return {
            "ok": False,
            "ast_ok": True,
            "tests_ok": False,
            "passed": 0,
            "failed": 0,
            "total": 0,
            "errors": [str(exc)],
            "results": [],
            "entrypoint": ast_report["entrypoint"],
            "imports": ast_report["imports"],
            "allowed_modules": ast_report["allowed_modules"],
        }

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    passed = 0

    for case in cases:
        expect_error = bool(case.get("expect_error", False))
        try:
            actual, elapsed_ms = _execute_tool_source_bounded(
                code,
                case["args"],
                timeout_s=timeout_s,
                max_steps=max_steps,
                operator_approved_modules=operator_approved_modules,
            )
            if expect_error:
                if "error" in actual:
                    passed += 1
                    results.append({
                        "name": case["name"],
                        "passed": True,
                        "actual": actual,
                        "elapsed_ms": elapsed_ms,
                    })
                else:
                    msg = f"Test {case['name']!r}: expected an error, but tool succeeded with {actual!r}"
                    errors.append(msg)
                    results.append({
                        "name": case["name"],
                        "passed": False,
                        "error": msg,
                        "actual": actual,
                        "elapsed_ms": elapsed_ms,
                    })
                continue

            case_errors: list[str] = []
            if "expected" in case and actual != case["expected"]:
                case_errors.append(f"expected {case['expected']!r}, got {actual!r}")
            if "expected_subset" in case:
                for k, v in case["expected_subset"].items():
                    if k not in actual or actual[k] != v:
                        case_errors.append(f"expected key {k!r} == {v!r}, got {actual.get(k)!r}")
            if "expected_keys" in case:
                missing = [k for k in case["expected_keys"] if k not in actual]
                if missing:
                    case_errors.append(f"missing keys {missing!r}")
            if (
                "expected" not in case
                and "expected_subset" not in case
                and "expected_keys" not in case
                and "error" in actual
            ):
                case_errors.append(f"unexpected error payload: {actual['error']!r}")

            if case_errors:
                msg = f"Test {case['name']!r}: " + "; ".join(case_errors)
                errors.append(msg)
                results.append({
                    "name": case["name"],
                    "passed": False,
                    "error": msg,
                    "actual": actual,
                    "elapsed_ms": elapsed_ms,
                })
            else:
                passed += 1
                results.append({
                    "name": case["name"],
                    "passed": True,
                    "actual": actual,
                    "elapsed_ms": elapsed_ms,
                })
        except (ToolTimeoutError, ToolExecutionError) as exc:
            if expect_error and not isinstance(exc, ToolTimeoutError):
                passed += 1
                results.append({
                    "name": case["name"],
                    "passed": True,
                    "error_caught": str(exc),
                })
            else:
                msg = f"Test {case['name']!r}: {exc}"
                errors.append(msg)
                results.append({
                    "name": case["name"],
                    "passed": False,
                    "error": msg,
                })

    total = len(cases)
    failed = total - passed
    all_ok = total > 0 and failed == 0
    return {
        "ok": all_ok,
        "ast_ok": True,
        "tests_ok": all_ok,
        "passed": passed,
        "failed": failed,
        "total": total,
        "errors": errors,
        "results": results,
        "entrypoint": ast_report["entrypoint"],
        "imports": ast_report["imports"],
        "allowed_modules": ast_report["allowed_modules"],
    }


def _validate_tool_parameters_schema(parameters: Any, required: Any) -> tuple[dict[str, Any], list[str]]:
    if parameters is None:
        props: dict[str, Any] = {}
    elif isinstance(parameters, dict):
        if len(parameters) > MAX_TOOL_PARAMETERS:
            raise ValueError(f"At most {MAX_TOOL_PARAMETERS} tool parameters allowed")
        props = {}
        allowed_types = {"string", "integer", "number", "boolean", "array", "object"}
        for key, spec in parameters.items():
            if type(key) is not str or not re.match(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$", key):
                raise ValueError(f"Invalid parameter name {key!r}")
            if not isinstance(spec, dict):
                raise ValueError(f"Parameter spec for {key!r} must be an object")
            ptype = spec.get("type", "string")
            if ptype not in allowed_types:
                raise ValueError(f"Invalid parameter type {ptype!r} for {key!r}")
            clean_spec: dict[str, Any] = {"type": ptype}
            if isinstance(spec.get("description"), str) and spec["description"].strip():
                clean_spec["description"] = spec["description"].strip()[:200]
            if "enum" in spec and isinstance(spec["enum"], list):
                clean_spec["enum"] = copy.deepcopy(spec["enum"])
            if "items" in spec and isinstance(spec["items"], dict):
                clean_spec["items"] = copy.deepcopy(spec["items"])
            props[key] = clean_spec
    else:
        raise ValueError("parameters must be a JSON-schema properties object")

    if required is None:
        req_list: list[str] = []
    elif isinstance(required, (list, tuple)):
        req_list = []
        for item in required:
            if type(item) is not str or item not in props:
                raise ValueError(f"required parameter {item!r} must be declared in parameters")
            if item not in req_list:
                req_list.append(item)
    else:
        raise ValueError("required must be a list of parameter names")
    return props, req_list


class AgentToolEnvRegistry:
    """Self-extensible registry for AST-validated, self-tested custom Python tools (``ext_<name>``)."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self.state_dir: Path | None = _resolve_state_dir(state_dir) if state_dir is not None else None

    @staticmethod
    def _tools_dir(state_dir: str | Path) -> Path:
        return _resolve_state_dir(state_dir) / AGENT_TOOLS_DIRNAME

    @staticmethod
    def _tool_paths(state_dir: str | Path, name: str, *, allow_ext_prefix: bool = False) -> tuple[str, Path, Path]:
        slug = _validate_tool_name(name, allow_ext_prefix=allow_ext_prefix)
        base = AgentToolEnvRegistry._tools_dir(state_dir)
        return (
            slug,
            _safe_child_path(base, f"{slug}.json"),
            _safe_child_path(base, f"{slug}.py"),
        )

    @staticmethod
    def validate_and_test_tool_code(
        code: str,
        test_cases: list[dict[str, Any]],
        *,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        max_steps: int = DEFAULT_TOOL_MAX_STEPS,
        operator_approved_modules: Any = (),
    ) -> dict[str, Any]:
        return validate_and_test_tool_code(
            code,
            test_cases,
            timeout_s=timeout_s,
            max_steps=max_steps,
            operator_approved_modules=operator_approved_modules,
        )

    @_dual_method()
    def create_tool(
        self,
        state_dir: str | Path,
        *,
        name: str,
        description: str,
        code: str,
        test_cases: list[dict[str, Any]],
        parameters: dict[str, Any] | None = None,
        required: list[str] | None = None,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        operator_approved_modules: Any = (),
    ) -> dict[str, Any]:
        slug, meta_path, code_path = self._tool_paths(state_dir, name, allow_ext_prefix=True)
        clean_desc = _validate_text(
            description, "description", MAX_TOOL_DESCRIPTION_CHARS, minimum=1, strip=True
        )
        clean_params, clean_req = _validate_tool_parameters_schema(parameters, required)
        approved = sorted(_normalize_operator_modules(operator_approved_modules))
        norm_code = code.replace("\r\n", "\n").replace("\r", "\n")
        if not norm_code.endswith("\n"):
            norm_code += "\n"

        report = validate_and_test_tool_code(
            norm_code,
            test_cases,
            timeout_s=timeout_s,
            operator_approved_modules=approved,
        )
        if not report["ok"]:
            detail = "; ".join(report["errors"]) if report["errors"] else "AST or self-test gate failed"
            raise ToolValidationError(
                f"Custom tool {slug!r} rejected (not registered): {detail}",
                report=report,
            )

        norm_tests = _normalize_test_cases(test_cases)
        resolved_state = _resolve_state_dir(state_dir)
        tools_dir = resolved_state / AGENT_TOOLS_DIRNAME
        now = round(time.time(), 3)

        with _IO_LOCK:
            existing: dict[str, Any] | None = None
            if meta_path.is_file():
                try:
                    existing = _read_bounded_json(meta_path, MAX_APP_JSON_BYTES)
                except (OSError, ValueError):
                    existing = None
            elif tools_dir.is_dir():
                count = sum(1 for p in tools_dir.glob("*.json") if p.is_file())
                if count >= MAX_CUSTOM_TOOLS:
                    raise ValueError(f"Maximum custom tools limit ({MAX_CUSTOM_TOOLS}) reached")

            created_at = existing.get("created_at", now) if isinstance(existing, dict) else now
            revision = int(existing.get("revision", 0)) + 1 if isinstance(existing, dict) else 1
            code_sha256 = _sha256_text(norm_code)
            record: dict[str, Any] = {
                "schema": AGENT_TOOL_SCHEMA,
                "version": 1,
                "name": slug,
                "exposed_name": f"ext_{slug}",
                "description": clean_desc,
                "parameters": clean_params,
                "required": clean_req,
                "tests": norm_tests,
                "test_report": {
                    "ok": True,
                    "passed": report["passed"],
                    "failed": report["failed"],
                    "total": report["total"],
                    "imports": report["imports"],
                },
                "operator_approved_modules": approved,
                "code_file": f"{slug}.py",
                "code_sha256": code_sha256,
                "created_at": created_at,
                "updated_at": now,
                "revision": revision,
            }
            _atomic_write_text(code_path, norm_code)
            _atomic_write_json(meta_path, record)

        _best_effort_audit(
            resolved_state,
            "agent_tool.register",
            {
                "name": slug,
                "exposed_name": f"ext_{slug}",
                "revision": revision,
                "passed": report["passed"],
                "total": report["total"],
                "code_sha256": code_sha256[:16],
            },
        )
        out = copy.deepcopy(record)
        out["full_test_report"] = report
        return out

    register_tool = create_tool

    @_dual_method("name")
    def get_tool(
        self,
        state_dir: str | Path,
        name: str,
        *,
        include_code: bool = True,
    ) -> dict[str, Any] | None:
        slug, meta_path, code_path = self._tool_paths(state_dir, name, allow_ext_prefix=True)
        if not meta_path.is_file() or not code_path.is_file():
            return None
        meta = _read_bounded_json(meta_path, MAX_APP_JSON_BYTES)
        if meta.get("schema") != AGENT_TOOL_SCHEMA or meta.get("name") != slug:
            raise ToolValidationError(f"Corrupt custom tool metadata for {slug!r}")
        raw_code = code_path.read_text(encoding="utf-8")
        if _sha256_text(raw_code) != meta.get("code_sha256"):
            raise ToolValidationError(
                f"Integrity check failed for custom tool {slug!r}: .py source hash does not match .json metadata"
            )
        out = copy.deepcopy(meta)
        if include_code:
            out["code"] = raw_code
        return out

    @_dual_method()
    def list_tools(self, state_dir: str | Path) -> list[dict[str, Any]]:
        tools_dir = self._tools_dir(state_dir)
        if not tools_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for meta_path in sorted(tools_dir.glob("*.json")):
            if not meta_path.is_file():
                continue
            try:
                meta = _read_bounded_json(meta_path, MAX_APP_JSON_BYTES)
                if meta.get("schema") != AGENT_TOOL_SCHEMA:
                    continue
                slug = _validate_tool_name(meta.get("name"))
                code_path = _safe_child_path(tools_dir, f"{slug}.py")
                if meta_path.stem != slug or not code_path.is_file():
                    continue
                items.append({
                    "name": slug,
                    "exposed_name": f"ext_{slug}",
                    "description": meta.get("description", ""),
                    "parameters": meta.get("parameters", {}),
                    "required": meta.get("required", []),
                    "test_report": meta.get("test_report", {}),
                    "operator_approved_modules": meta.get("operator_approved_modules", []),
                    "code_sha256": meta.get("code_sha256", ""),
                    "revision": meta.get("revision", 1),
                    "created_at": meta.get("created_at"),
                    "updated_at": meta.get("updated_at"),
                })
            except (OSError, ValueError):
                continue
        return items

    @_dual_method("name", "args")
    def invoke_tool(
        self,
        state_dir: str | Path,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        max_steps: int = DEFAULT_TOOL_MAX_STEPS,
        operator_approved_modules: Any = (),
    ) -> dict[str, Any]:
        slug = _validate_tool_name(name, allow_ext_prefix=True)
        record = self.get_tool(state_dir, slug, include_code=True)
        if record is None:
            raise KeyError(f"Custom tool 'ext_{slug}' not found")

        call_args = {} if args is None else args
        if not isinstance(call_args, dict):
            raise ValueError("args must be a JSON object/dict")

        for req_key in record.get("required", []):
            if req_key not in call_args:
                raise ValueError(f"Missing required argument {req_key!r} for tool 'ext_{slug}'")

        approved_arg = _normalize_operator_modules(operator_approved_modules)
        recorded_approved = frozenset(record.get("operator_approved_modules") or ())
        effective_approved = approved_arg & recorded_approved

        code = record["code"]
        ast_check = validate_tool_code_ast(code, operator_approved_modules=sorted(effective_approved))
        if not ast_check["ok"]:
            raise ToolValidationError(
                f"Custom tool 'ext_{slug}' failed AST re-validation: {'; '.join(ast_check['errors'])}",
                report=ast_check,
            )

        result, elapsed_ms = _execute_tool_source_bounded(
            code,
            call_args,
            timeout_s=timeout_s,
            max_steps=max_steps,
            operator_approved_modules=sorted(effective_approved),
        )
        return {
            "ok": True,
            "name": slug,
            "exposed_name": f"ext_{slug}",
            "result": result,
            "elapsed_ms": elapsed_ms,
            "revision": record.get("revision", 1),
        }

    @_dual_method("name")
    def remove_tool(self, state_dir: str | Path, name: str) -> bool:
        resolved_state = _resolve_state_dir(state_dir)
        slug, meta_path, code_path = self._tool_paths(resolved_state, name, allow_ext_prefix=True)
        removed = False
        with _IO_LOCK:
            if meta_path.is_file():
                meta_path.unlink()
                removed = True
            if code_path.is_file():
                code_path.unlink()
                removed = True
        if removed:
            _best_effort_audit(
                resolved_state,
                "agent_tool.remove",
                {"name": slug, "exposed_name": f"ext_{slug}"},
            )
        return removed

    delete_tool = remove_tool

    @_dual_method()
    def export_tool_schemas(self, state_dir: str | Path) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for item in self.list_tools(state_dir):
            schemas.append({
                "type": "function",
                "function": {
                    "name": item["exposed_name"],
                    "description": "Custom Python agent tool: " + str(item["description"]),
                    "parameters": {
                        "type": "object",
                        "properties": copy.deepcopy(item.get("parameters", {})),
                        "required": list(item.get("required", [])),
                    },
                },
            })
        return schemas


# ---------------------------------------------------------------------------
# Part 2B: Safe Persistent Environment & Capability Config Store
# ---------------------------------------------------------------------------
def _default_profile() -> dict[str, Any]:
    return {
        "workspace_aliases": {},
        "tool_presets": {},
        "preferred_models": {},
        "custom_shortcuts": {},
        "pinned_window_apps": [],
        "prompt_snippets": {},
        "custom": {},
    }


def _default_env_doc() -> dict[str, Any]:
    return {
        "schema": AGENT_ENV_SCHEMA,
        "version": 1,
        "revision": 0,
        "updated_at": round(time.time(), 3),
        "active_profile": "default",
        "profiles": {"default": _default_profile()},
        "history": [],
    }


def _check_safe_env_key(key: Any) -> str:
    if type(key) is not str:
        raise ValueError("environment key must be a string")
    clean = key.strip()
    if not clean or ENV_KEY_RE.match(clean) is None:
        raise ValueError(f"Invalid environment key {key!r}")
    low = clean.lower()
    if any(tok in low for tok in _SENSITIVE_ENV_KEY_TOKENS):
        raise ValueError(
            f"Security-sensitive key {key!r} is forbidden in AgentEnvManager; "
            "secrets must never be stored in agent_env.json."
        )
    return clean


def _validate_profile_name(profile: Any) -> str:
    if type(profile) is not str or PROFILE_NAME_RE.match(profile) is None:
        raise ValueError("profile name must match ^[a-z][a-z0-9_-]{0,31}$")
    return profile


def _validate_json_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        raise ValueError("Environment value nesting exceeds maximum depth (6)")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("Environment values must be finite JSON numbers")
        return value
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("Environment string values must not contain NUL bytes")
        if len(value) > MAX_ENV_STRING_CHARS:
            raise ValueError(f"Environment string exceeds {MAX_ENV_STRING_CHARS} characters")
        return value
    if isinstance(value, list):
        if len(value) > MAX_ENV_SECTION_ITEMS:
            raise ValueError(f"List exceeds {MAX_ENV_SECTION_ITEMS} items")
        return [_validate_json_value(item, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        if len(value) > MAX_ENV_SECTION_ITEMS:
            raise ValueError(f"Object exceeds {MAX_ENV_SECTION_ITEMS} keys")
        out: dict[str, Any] = {}
        for k, v in value.items():
            clean_k = _check_safe_env_key(k)
            out[clean_k] = _validate_json_value(v, depth=depth + 1)
        return out
    raise ValueError(f"Unsupported environment value type {type(value).__name__}")


def _validate_section_entry(section: str, key: str | None, value: Any) -> Any:
    if section not in AGENT_ENV_SECTIONS:
        raise ValueError(
            f"Unknown env section {section!r}. Valid sections: {', '.join(AGENT_ENV_SECTIONS)}"
        )
    if section == "pinned_window_apps":
        if isinstance(value, str):
            return [_validate_app_id(value)]
        if isinstance(value, list):
            seen: set[str] = set()
            cleaned: list[str] = []
            for item in value:
                slug = _validate_app_id(item)
                if slug not in seen:
                    seen.add(slug)
                    cleaned.append(slug)
            if len(cleaned) > MAX_WINDOW_APPS:
                raise ValueError(f"At most {MAX_WINDOW_APPS} pinned window apps allowed")
            return cleaned
        raise ValueError("pinned_window_apps value must be an app_id string or list of app_id strings")

    if key is None:
        raise ValueError(f"key is required for section {section!r}")
    _check_safe_env_key(key)
    if section in ("workspace_aliases", "preferred_models", "custom_shortcuts", "prompt_snippets"):
        return _validate_text(value, f"{section}.{key}", MAX_ENV_STRING_CHARS, minimum=1, strip=True)
    if section == "tool_presets":
        if isinstance(value, list):
            if len(value) > 64 or not all(isinstance(x, str) and x.strip() for x in value):
                raise ValueError("tool_presets list must contain 1-64 non-empty tool names")
            return [x.strip() for x in value]
        if isinstance(value, dict):
            return _validate_json_value(value)
        raise ValueError("tool_presets entry must be a list of tool names or a config object")
    return _validate_json_value(value)


class AgentEnvManager:
    """Safe persistent workspace environment profiles with atomic save, audit log, and rollback."""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self.state_dir: Path | None = _resolve_state_dir(state_dir) if state_dir is not None else None

    @staticmethod
    def _env_path(state_dir: str | Path) -> Path:
        return _resolve_state_dir(state_dir) / AGENT_ENV_FILENAME

    @staticmethod
    def _audit_path(state_dir: str | Path) -> Path:
        return _resolve_state_dir(state_dir) / AGENT_ENV_AUDIT_FILENAME

    @classmethod
    def _load_doc(cls, state_dir: str | Path) -> dict[str, Any]:
        path = cls._env_path(state_dir)
        if not path.is_file():
            return _default_env_doc()
        doc = _read_bounded_json(path, MAX_ENV_JSON_BYTES)
        if (
            doc.get("schema") != AGENT_ENV_SCHEMA
            or not isinstance(doc.get("profiles"), dict)
            or not isinstance(doc.get("active_profile"), str)
            or doc["active_profile"] not in doc["profiles"]
        ):
            raise ValueError("Corrupt agent_env.json schema; refusing to overwrite")
        if not isinstance(doc.get("history"), list):
            doc["history"] = []
        return doc

    @classmethod
    def _append_env_audit(
        cls,
        state_dir: Path,
        *,
        action: str,
        revision: int,
        actor: str,
        reason: str,
        detail: dict[str, Any],
    ) -> None:
        entry = {
            "at": round(time.time(), 3),
            "revision": revision,
            "action": action,
            "actor": str(actor or "agent")[:64],
            "reason": str(reason or "")[:300],
            "detail": detail,
        }
        line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        audit_path = cls._audit_path(state_dir)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        existing_lines: list[str] = []
        if audit_path.is_file():
            try:
                existing_lines = audit_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                existing_lines = []
        existing_lines.append(line)
        kept = existing_lines[-MAX_ENV_AUDIT_LINES:]
        _atomic_write_text(audit_path, "\n".join(kept) + "\n")
        _best_effort_audit(state_dir, f"agent_env.{action}", {"revision": revision, **detail})

    @classmethod
    def _commit_mutation(
        cls,
        state_dir: Path,
        doc: dict[str, Any],
        *,
        pre_snapshot: dict[str, Any],
        action: str,
        actor: str,
        reason: str,
        detail: dict[str, Any],
    ) -> dict[str, Any]:
        prev_rev = int(doc.get("revision", 0))
        next_rev = prev_rev + 1
        now = round(time.time(), 3)

        history = list(doc.get("history", []))
        history.append({
            "revision": prev_rev,
            "at": now,
            "action": action,
            "actor": str(actor or "agent")[:64],
            "reason": str(reason or "")[:300],
            "snapshot": pre_snapshot,
        })
        if len(history) > MAX_ENV_HISTORY:
            history = history[-MAX_ENV_HISTORY:]

        doc["revision"] = next_rev
        doc["updated_at"] = now
        doc["history"] = history
        _atomic_write_json(cls._env_path(state_dir), doc)
        cls._append_env_audit(
            state_dir,
            action=action,
            revision=next_rev,
            actor=actor,
            reason=reason,
            detail=detail,
        )
        return copy.deepcopy(doc)

    @staticmethod
    def _snapshot(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "active_profile": doc["active_profile"],
            "profiles": copy.deepcopy(doc["profiles"]),
        }

    @_dual_method()
    def get_state(self, state_dir: str | Path) -> dict[str, Any]:
        with _IO_LOCK:
            doc = self._load_doc(state_dir)
        return {
            "schema": doc["schema"],
            "version": doc["version"],
            "revision": doc["revision"],
            "updated_at": doc["updated_at"],
            "active_profile": doc["active_profile"],
            "profile_names": sorted(doc["profiles"].keys()),
            "profiles": copy.deepcopy(doc["profiles"]),
            "rollback_revisions": [int(h["revision"]) for h in doc.get("history", []) if "revision" in h],
        }

    @_dual_method("profile")
    def get_profile(self, state_dir: str | Path, profile: str | None = None) -> dict[str, Any]:
        with _IO_LOCK:
            doc = self._load_doc(state_dir)
        target_name = doc["active_profile"] if profile is None else _validate_profile_name(profile)
        if target_name not in doc["profiles"]:
            raise KeyError(f"Profile {target_name!r} does not exist")
        return copy.deepcopy(doc["profiles"][target_name])

    @_dual_method()
    def set_value(
        self,
        state_dir: str | Path,
        *,
        section: str,
        key: str | None = None,
        value: Any,
        profile: str | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        validated_val = _validate_section_entry(section, key, value)
        clean_key = _check_safe_env_key(key) if key is not None else None

        with _IO_LOCK:
            doc = self._load_doc(resolved)
            target_profile = doc["active_profile"] if profile is None else _validate_profile_name(profile)
            if target_profile not in doc["profiles"]:
                raise KeyError(f"Profile {target_profile!r} does not exist")
            pre = self._snapshot(doc)
            prof = doc["profiles"][target_profile]
            prof.setdefault(section, [] if section == "pinned_window_apps" else {})

            if section == "pinned_window_apps":
                prof["pinned_window_apps"] = list(validated_val)
            else:
                if len(prof[section]) >= MAX_ENV_SECTION_ITEMS and clean_key not in prof[section]:
                    raise ValueError(f"Section {section!r} reached max item cap ({MAX_ENV_SECTION_ITEMS})")
                prof[section][clean_key] = validated_val

            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="set",
                actor=actor,
                reason=reason,
                detail={"profile": target_profile, "section": section, "key": clean_key},
            )
        return {
            "ok": True,
            "revision": updated["revision"],
            "profile": target_profile,
            "section": section,
            "key": clean_key,
            "value": copy.deepcopy(validated_val),
        }

    @_dual_method()
    def delete_value(
        self,
        state_dir: str | Path,
        *,
        section: str,
        key: str,
        profile: str | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        if section not in AGENT_ENV_SECTIONS:
            raise ValueError(f"Unknown env section {section!r}")

        with _IO_LOCK:
            doc = self._load_doc(resolved)
            target_profile = doc["active_profile"] if profile is None else _validate_profile_name(profile)
            if target_profile not in doc["profiles"]:
                raise KeyError(f"Profile {target_profile!r} does not exist")
            prof = doc["profiles"][target_profile]
            pre = self._snapshot(doc)

            if section == "pinned_window_apps":
                slug = _validate_app_id(key)
                pinned = list(prof.get("pinned_window_apps", []))
                if slug not in pinned:
                    return {"ok": True, "deleted": False, "revision": doc["revision"]}
                prof["pinned_window_apps"] = [x for x in pinned if x != slug]
                clean_key = slug
            else:
                clean_key = _check_safe_env_key(key)
                mapping = prof.get(section, {})
                if clean_key not in mapping:
                    return {"ok": True, "deleted": False, "revision": doc["revision"]}
                del mapping[clean_key]

            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="delete",
                actor=actor,
                reason=reason,
                detail={"profile": target_profile, "section": section, "key": clean_key},
            )
        return {
            "ok": True,
            "deleted": True,
            "revision": updated["revision"],
            "profile": target_profile,
            "section": section,
            "key": clean_key,
        }

    @_dual_method("app_id")
    def pin_window_app(
        self,
        state_dir: str | Path,
        app_id: str,
        *,
        profile: str | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        slug = _validate_app_id(app_id)
        with _IO_LOCK:
            doc = self._load_doc(resolved)
            target_profile = doc["active_profile"] if profile is None else _validate_profile_name(profile)
            if target_profile not in doc["profiles"]:
                raise KeyError(f"Profile {target_profile!r} does not exist")
            prof = doc["profiles"][target_profile]
            pinned = list(prof.get("pinned_window_apps", []))
            if slug in pinned:
                return {"ok": True, "pinned_window_apps": pinned, "revision": doc["revision"], "changed": False}
            if len(pinned) >= MAX_WINDOW_APPS:
                raise ValueError(f"At most {MAX_WINDOW_APPS} pinned window apps allowed")
            pre = self._snapshot(doc)
            pinned.append(slug)
            prof["pinned_window_apps"] = pinned
            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="pin_app",
                actor=actor,
                reason=reason,
                detail={"profile": target_profile, "app_id": slug},
            )
        return {
            "ok": True,
            "changed": True,
            "revision": updated["revision"],
            "profile": target_profile,
            "pinned_window_apps": pinned,
        }

    @_dual_method("app_id")
    def unpin_window_app(
        self,
        state_dir: str | Path,
        app_id: str,
        *,
        profile: str | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        return self.delete_value(
            state_dir,
            section="pinned_window_apps",
            key=app_id,
            profile=profile,
            reason=reason,
            actor=actor,
        )

    @_dual_method("profile")
    def create_profile(
        self,
        state_dir: str | Path,
        profile: str,
        *,
        clone_from: str | None = None,
        activate: bool = False,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        clean_name = _validate_profile_name(profile)
        with _IO_LOCK:
            doc = self._load_doc(resolved)
            if clean_name in doc["profiles"]:
                raise ValueError(f"Profile {clean_name!r} already exists")
            if len(doc["profiles"]) >= MAX_ENV_PROFILES:
                raise ValueError(f"Maximum profiles limit ({MAX_ENV_PROFILES}) reached")
            if clone_from is not None:
                src = _validate_profile_name(clone_from)
                if src not in doc["profiles"]:
                    raise KeyError(f"Source profile {src!r} does not exist")
                new_prof = copy.deepcopy(doc["profiles"][src])
            else:
                new_prof = _default_profile()
            pre = self._snapshot(doc)
            doc["profiles"][clean_name] = new_prof
            if activate:
                doc["active_profile"] = clean_name
            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="create_profile",
                actor=actor,
                reason=reason,
                detail={"profile": clean_name, "clone_from": clone_from, "activate": bool(activate)},
            )
        return {
            "ok": True,
            "revision": updated["revision"],
            "profile": clean_name,
            "active_profile": updated["active_profile"],
        }

    @_dual_method("profile")
    def switch_profile(
        self,
        state_dir: str | Path,
        profile: str,
        *,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        clean_name = _validate_profile_name(profile)
        with _IO_LOCK:
            doc = self._load_doc(resolved)
            if clean_name not in doc["profiles"]:
                raise KeyError(f"Profile {clean_name!r} does not exist")
            if doc["active_profile"] == clean_name:
                return {"ok": True, "revision": doc["revision"], "active_profile": clean_name, "changed": False}
            pre = self._snapshot(doc)
            doc["active_profile"] = clean_name
            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="switch_profile",
                actor=actor,
                reason=reason,
                detail={"active_profile": clean_name},
            )
        return {
            "ok": True,
            "changed": True,
            "revision": updated["revision"],
            "active_profile": clean_name,
        }

    @_dual_method("profile")
    def delete_profile(
        self,
        state_dir: str | Path,
        profile: str,
        *,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        clean_name = _validate_profile_name(profile)
        if clean_name == "default":
            raise ValueError("Cannot delete the built-in 'default' profile")
        with _IO_LOCK:
            doc = self._load_doc(resolved)
            if clean_name not in doc["profiles"]:
                raise KeyError(f"Profile {clean_name!r} does not exist")
            pre = self._snapshot(doc)
            del doc["profiles"][clean_name]
            if doc["active_profile"] == clean_name:
                doc["active_profile"] = "default"
            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="delete_profile",
                actor=actor,
                reason=reason,
                detail={"deleted_profile": clean_name, "active_profile": doc["active_profile"]},
            )
        return {
            "ok": True,
            "revision": updated["revision"],
            "deleted_profile": clean_name,
            "active_profile": updated["active_profile"],
        }

    @_dual_method()
    def rollback(
        self,
        state_dir: str | Path,
        *,
        target_revision: int | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        resolved = _resolve_state_dir(state_dir)
        with _IO_LOCK:
            doc = self._load_doc(resolved)
            history = doc.get("history", [])
            if not history:
                raise ValueError("No environment history available to roll back")

            if target_revision is None:
                entry = history[-1]
            else:
                if type(target_revision) is not int or target_revision < 0:
                    raise ValueError("target_revision must be a non-negative integer")
                matches = [h for h in history if h.get("revision") == target_revision]
                if not matches:
                    available = [h.get("revision") for h in history]
                    raise ValueError(
                        f"Revision {target_revision} not found in rollback history (available: {available})"
                    )
                entry = matches[-1]

            snap = entry.get("snapshot")
            if not isinstance(snap, dict) or "profiles" not in snap or "active_profile" not in snap:
                raise ValueError("Corrupt rollback snapshot in agent_env.json")

            pre = self._snapshot(doc)
            doc["active_profile"] = snap["active_profile"]
            doc["profiles"] = copy.deepcopy(snap["profiles"])
            rolled_back_to = int(entry["revision"])

            updated = self._commit_mutation(
                resolved,
                doc,
                pre_snapshot=pre,
                action="rollback",
                actor=actor,
                reason=reason or f"rollback to revision {rolled_back_to}",
                detail={"rolled_back_to": rolled_back_to},
            )
        return {
            "ok": True,
            "revision": updated["revision"],
            "rolled_back_to": rolled_back_to,
            "active_profile": updated["active_profile"],
            "profile": copy.deepcopy(updated["profiles"][updated["active_profile"]]),
        }

    @_dual_method()
    def list_revisions(self, state_dir: str | Path) -> list[dict[str, Any]]:
        with _IO_LOCK:
            doc = self._load_doc(state_dir)
        return [
            {
                "revision": int(h["revision"]),
                "at": h.get("at"),
                "action": h.get("action"),
                "actor": h.get("actor"),
                "reason": h.get("reason", ""),
            }
            for h in doc.get("history", [])
            if isinstance(h, dict) and "revision" in h
        ]

    @_dual_method()
    def get_audit_log(self, state_dir: str | Path, *, limit: int = 50) -> list[dict[str, Any]]:
        audit_path = self._audit_path(state_dir)
        if not audit_path.is_file():
            return []
        cap = limit if (type(limit) is int and 1 <= limit <= MAX_ENV_AUDIT_LINES) else 50
        entries: list[dict[str, Any]] = []
        try:
            lines = audit_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            return []
        for line in lines[-cap:]:
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict) and "action" in parsed:
                    entries.append(parsed)
            except ValueError:
                continue
        return entries


# ---------------------------------------------------------------------------
# Part 3: OpenAI Tool Schema Export + Unified Dispatcher
# ---------------------------------------------------------------------------
def _make_tool_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def get_app_and_tool_builder_schemas(
    state_dir: str | Path | None = None,
    *,
    include_custom_tools: bool = False,
) -> list[dict[str, Any]]:
    """Return OpenAI-format tool schemas ready for drop-in registration into harness_tools/chat_tools."""
    schemas = [
        _make_tool_schema(
            "harness_build_window_app",
            (
                "Build, update, render, delete, or launch from a starter template (calculator, synth, "
                "kanban, studio_3d) an interactive HTML5/CSS/JS/Canvas/SVG/WebGL/WebAudio app inside a "
                "strict sandboxed floating window (no allow-same-origin, offline CSP)."
            ),
            {
                "action": {
                    "type": "string",
                    "enum": ["create", "update", "render", "delete", "starter"],
                    "description": "Operation to perform (default: 'create', or 'starter' when template is set).",
                },
                "app_id": {
                    "type": "string",
                    "description": "Lowercase slug matching ^[a-z][a-z0-9_-]{1,47}$.",
                },
                "title": {"type": "string", "description": "Window title (1-100 chars)."},
                "html": {"type": "string", "description": "Self-contained HTML body markup."},
                "css": {"type": "string", "description": "Optional inline CSS stylesheet."},
                "js": {"type": "string", "description": "Optional inline JavaScript logic."},
                "description": {"type": "string", "description": "Short app description."},
                "icon": {"type": "string", "description": "UI icon name (default: 'spark')."},
                "width": {"type": "integer", "minimum": MIN_WINDOW_WIDTH, "maximum": MAX_WINDOW_WIDTH},
                "height": {"type": "integer", "minimum": MIN_WINDOW_HEIGHT, "maximum": MAX_WINDOW_HEIGHT},
                "permissions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Declared safe capabilities (scripts, forms, downloads, canvas, svg, webgl, webaudio).",
                },
                "template": {
                    "type": "string",
                    "enum": list(STARTER_APP_TEMPLATES),
                    "description": "Starter template name when action='starter'.",
                },
                "open_mode": {
                    "type": "string",
                    "enum": ["auto", "window", "modal"],
                    "description": "UI presentation hint (default: 'auto').",
                },
                "show_code": {
                    "type": "boolean",
                    "description": "Also open a live paired Code viewer window alongside the app window so the user can watch the code as you build (default: true).",
                },
            },
            [],
        ),
        _make_tool_schema(
            "harness_list_window_apps",
            "List persisted sandboxed interactive window apps, inspect/render one by app_id, or list built-in starters.",
            {
                "app_id": {
                    "type": "string",
                    "description": "Optional app_id to fetch full metadata and rendered launch event.",
                },
                "include_starters": {
                    "type": "boolean",
                    "description": "Include the built-in starter template names.",
                },
            },
            [],
        ),
        _make_tool_schema(
            "harness_create_tool",
            (
                "Create, AST-validate, self-test, register, list, inspect, or remove a custom pure-Python "
                "agent tool exposed as ext_<name>. Code must define 'def run(args: dict) -> dict:' and "
                "pass 100% of self-tests in a bounded sandbox before registration."
            ),
            {
                "action": {
                    "type": "string",
                    "enum": ["create", "validate", "list", "get", "remove"],
                    "description": "Operation to perform (default: 'create').",
                },
                "name": {
                    "type": "string",
                    "description": "Lowercase tool slug matching ^[a-z][a-z0-9_]{1,31}$ (exposed as ext_<name>).",
                },
                "description": {"type": "string", "description": "What the custom tool does."},
                "code": {"type": "string", "description": "Pure-Python source defining def run(args: dict) -> dict:."},
                "parameters": {
                    "type": "object",
                    "description": "JSON Schema properties object describing accepted args.",
                },
                "required": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of required argument names declared in parameters.",
                },
                "test_cases": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Self-test cases: [{name?, args, expected?, expected_subset?, expected_keys?, expect_error?}].",
                },
                "timeout_s": {
                    "type": "number",
                    "minimum": MIN_TOOL_TIMEOUT_S,
                    "maximum": MAX_TOOL_TIMEOUT_S,
                },
            },
            [],
        ),
        _make_tool_schema(
            "harness_run_custom_tool",
            "Invoke a registered custom Python tool (<name> or ext_<name>) in the bounded pure-Python sandbox.",
            {
                "name": {"type": "string", "description": "Registered tool name or ext_<name>."},
                "args": {"type": "object", "description": "JSON arguments dict passed to run(args)."},
                "timeout_s": {
                    "type": "number",
                    "minimum": MIN_TOOL_TIMEOUT_S,
                    "maximum": MAX_TOOL_TIMEOUT_S,
                },
            },
            ["name"],
        ),
        _make_tool_schema(
            "harness_manage_env",
            (
                "Inspect, update, switch profiles, pin/unpin window apps, read audit logs, or roll back "
                "the persistent workspace environment store (agent_env.json)."
            ),
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "get",
                        "set",
                        "delete",
                        "pin_app",
                        "unpin_app",
                        "create_profile",
                        "switch_profile",
                        "delete_profile",
                        "audit",
                        "revisions",
                        "rollback",
                    ],
                },
                "section": {
                    "type": "string",
                    "enum": list(AGENT_ENV_SECTIONS),
                },
                "key": {"type": "string"},
                "value": {"description": "JSON value to store in the specified section/key."},
                "app_id": {"type": "string", "description": "Window app slug for pin_app/unpin_app."},
                "profile": {"type": "string", "description": "Optional target profile name."},
                "clone_from": {"type": "string", "description": "Optional source profile when creating a profile."},
                "activate": {"type": "boolean", "description": "Activate newly created profile immediately."},
                "target_revision": {"type": "integer", "minimum": 0},
                "reason": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            ["action"],
        ),
        _make_tool_schema(
            "harness_3d_model",
            (
                "Create, iteratively edit, inspect/describe, export (.obj/.stl), list, or delete 3D models "
                "(box, sphere, cylinder, torus, cone, pyramid, composite parts, CSG booleans, or .obj/.stl import) "
                "and emit a studio_3d floating window launch event."
            ),
            {
                "action": {
                    "type": "string",
                    "enum": [
                        "create",
                        "edit",
                        "add_part",
                        "update_part",
                        "remove_part",
                        "transform",
                        "describe",
                        "list",
                        "get",
                        "delete",
                    ],
                },
                "model_id": {"type": "string", "description": "Lowercase slug matching ^[a-z][a-z0-9_-]{1,47}$."},
                "title": {"type": "string"},
                "primitive": {"type": "string", "enum": list(PRIMITIVE_3D_TYPES)},
                "params": {"type": "object"},
                "parts": {"type": "array", "items": {"type": "object"}},
                "part": {"type": "object"},
                "part_name": {"type": "string"},
                "translate": {"type": "array", "items": {"type": "number"}},
                "rotate": {"type": "array", "items": {"type": "number"}},
                "scale": {"description": "Uniform number or [sx, sy, sz]."},
                "color": {"type": "string", "description": "Hex color #RRGGBB."},
                "metallic": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "roughness": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "obj_text": {"type": "string", "description": "Raw Wavefront .obj text to import or describe."},
                "stl_text": {"type": "string", "description": "Raw ASCII .stl text to import or describe."},
                "csg_resolution": {"type": "integer", "minimum": 8, "maximum": 28},
            },
            ["action"],
        ),
        _make_tool_schema(
            "harness_open_script_window",
            "Emit a script_popup window event to display an editable/runnable script in a floating window.",
            {
                "filename": {"type": "string"},
                "code": {"type": "string"},
                "language": {"type": "string"},
                "title": {"type": "string"},
                "editable": {"type": "boolean"},
                "runnable": {"type": "boolean"},
                "width": {"type": "integer", "minimum": MIN_WINDOW_WIDTH, "maximum": MAX_WINDOW_WIDTH},
                "height": {"type": "integer", "minimum": MIN_WINDOW_HEIGHT, "maximum": MAX_WINDOW_HEIGHT},
                "open_mode": {"type": "string", "enum": ["auto", "window", "modal"]},
            },
            ["filename", "code"],
        ),
        _make_tool_schema(
            "harness_open_terminal_window",
            "Emit a terminal_popup window event showing live command/tool execution output and status.",
            {
                "command": {"type": "string"},
                "tool_name": {"type": "string"},
                "output": {"type": "string"},
                "exit_code": {"type": "integer"},
                "status": {"type": "string", "enum": ["ok", "error", "running"]},
                "duration_ms": {"type": "number", "minimum": 0.0},
                "entries": {"type": "array", "items": {"type": "object"}},
                "title": {"type": "string"},
                "auto_pop": {"type": "boolean"},
                "width": {"type": "integer", "minimum": MIN_WINDOW_WIDTH, "maximum": MAX_WINDOW_WIDTH},
                "height": {"type": "integer", "minimum": MIN_WINDOW_HEIGHT, "maximum": MAX_WINDOW_HEIGHT},
                "open_mode": {"type": "string", "enum": ["auto", "window", "modal"]},
            },
            [],
        ),
        _make_tool_schema(
            "harness_open_workspace_window",
            (
                "Open or update one of the minimalist workspace floating windows: audio_deck, "
                "media_inspector, gpu_hud, file_explorer, data_plotter, script_popup, terminal_popup, or studio_3d."
            ),
            {
                "kind": {
                    "type": "string",
                    "enum": list(WORKSPACE_WINDOW_KINDS),
                    "description": "Target workspace window kind.",
                },
                "title": {"type": "string"},
                "open_mode": {"type": "string", "enum": ["auto", "window", "modal"]},
                "width": {"type": "integer", "minimum": MIN_WINDOW_WIDTH, "maximum": MAX_WINDOW_WIDTH},
                "height": {"type": "integer", "minimum": MIN_WINDOW_HEIGHT, "maximum": MAX_WINDOW_HEIGHT},
                "payload": {
                    "type": "object",
                    "description": "Window-specific options (e.g. src/peaks for audio_deck, src/compare_src for media_inspector, pinned/corner/poll_ms for gpu_hud, entries/selected_path for file_explorer, series/expression/csv_text for data_plotter).",
                },
            },
            ["kind"],
        ),
        _make_tool_schema(
            "harness_screenshot_env",
            (
                "Capture a live PNG screenshot of your own desktop or HELIX local UI environment "
                "so you can visually inspect what is on screen. Saves under <state_dir>/screenshots/ "
                "and renders inline (optionally opening the Media Inspector window)."
            ),
            {
                "target": {
                    "type": "string",
                    "enum": ["desktop", "url"],
                    "description": "Capture the local desktop screen ('desktop', default) or a local HELIX URL ('url').",
                },
                "url": {
                    "type": "string",
                    "description": "Optional loopback URL (http://127.0.0.1:8094/...) when target='url'.",
                },
                "max_width": {
                    "type": "integer",
                    "minimum": 320,
                    "maximum": 2560,
                    "description": "Maximum image width in pixels for resizing (default: 1280).",
                },
                "open_inspector": {
                    "type": "boolean",
                    "description": "Open the captured screenshot in the Media Inspector window (default: true).",
                },
                "title": {
                    "type": "string",
                    "description": "Optional label for the screenshot window.",
                },
            },
            [],
        ),
    ]
    if include_custom_tools and state_dir is not None:
        try:
            schemas.extend(AgentToolEnvRegistry.export_tool_schemas(state_dir))
        except Exception:  # noqa: BLE001 - dynamic custom tools are optional
            pass
    return schemas


def _build_app_code_window_event(rec: dict[str, Any]) -> dict[str, Any]:
    """Build a paired live Code Viewer window event so the user can watch HTML/CSS/JS while the agent builds."""
    title = str(rec.get("title") or rec.get("app_id") or "Window App")
    app_id = str(rec.get("app_id") or "app")
    sections: list[str] = []
    html_src = str(rec.get("html") or "").strip()
    css_src = str(rec.get("css") or "").strip()
    js_src = str(rec.get("js") or "").strip()
    if html_src:
        sections.append(f"<!-- HTML ({app_id}) -->\n{html_src}")
    if css_src:
        sections.append(f"/* CSS ({app_id}) */\n<style>\n{css_src}\n</style>")
    if js_src:
        sections.append(f"// JavaScript ({app_id})\n<script>\n{js_src}\n</script>")
    combined = "\n\n".join(sections) if sections else "<!-- empty app -->"
    return build_script_window_event(
        code=combined[:MAX_SCRIPT_CHARS],
        language="html",
        filename=f"{app_id}.html",
        title=f"Code · {title}",
    )


def capture_environment_screenshot(
    state_dir: str | Path,
    *,
    target: str = "desktop",
    url: str | None = None,
    max_width: int = 1280,
    open_inspector: bool = True,
    title: str | None = None,
) -> dict[str, Any]:
    """Capture a live PNG screenshot of the host desktop or a local loopback HELIX URL."""
    import base64
    import io
    import shutil
    import subprocess
    import urllib.parse

    resolved_state = _resolve_state_dir(state_dir)
    shots_dir = resolved_state / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    fname = f"env_{ts_tag}_{int(time.time() * 1000) % 1000:03d}.png"
    out_path = shots_dir / fname
    max_w = max(320, min(int(max_width or 1280), 2560))
    target_mode = str(target or "desktop").strip().lower()
    if target_mode not in ("desktop", "url"):
        return {"ok": False, "error": "target must be 'desktop' or 'url'"}

    png_bytes: bytes | None = None
    width = height = 0
    method = ""

    if target_mode == "url":
        raw_url = str(url or "http://127.0.0.1:8094/").strip()
        parsed = urllib.parse.urlsplit(raw_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or host not in ("127.0.0.1", "localhost", "::1"):
            return {"ok": False, "error": "screenshot url target must be loopback (127.0.0.1 / localhost / ::1)"}
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                try:
                    page = browser.new_page(viewport={"width": min(max_w, 1440), "height": 900})
                    page.goto(raw_url, wait_until="domcontentloaded", timeout=15000)
                    page.wait_for_timeout(400)
                    png_bytes = page.screenshot(type="png", full_page=False)
                finally:
                    browser.close()
            method = "playwright_loopback"
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"URL screenshot unavailable ({type(exc).__name__}: {str(exc)[:140]})"}
    else:
        # 1. Try Pillow ImageGrab (works natively on Windows & macOS desktops!)
        try:
            from PIL import Image, ImageGrab

            img = ImageGrab.grab(all_screens=False)
            if img is not None:
                if img.width > max_w:
                    new_h = max(1, int(round(img.height * (max_w / float(img.width)))))
                    img = img.resize((max_w, new_h), Image.Resampling.LANCZOS)
                width, height = int(img.width), int(img.height)
                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=True)
                png_bytes = buf.getvalue()
                method = "pil_imagegrab"
        except Exception:  # noqa: BLE001
            png_bytes = None

        # 2. Windows zero-dependency .NET System.Drawing desktop capture fallback
        if png_bytes is None and os.name == "nt":
            try:
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
                    "$b = [System.Windows.Forms.SystemInformation]::VirtualScreen; "
                    "$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height; "
                    "$g = [System.Drawing.Graphics]::FromImage($bmp); "
                    "$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size); "
                    f"$bmp.Save('{str(out_path).replace(chr(39), chr(39)*2)}', [System.Drawing.Imaging.ImageFormat]::Png); "
                    "$g.Dispose(); $bmp.Dispose();"
                )
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    capture_output=True,
                    timeout=12,
                    check=False,
                )
                if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 128:
                    png_bytes = out_path.read_bytes()
                    method = "win32_dotnet_copyfromscreen"
            except Exception:  # noqa: BLE001
                png_bytes = None

        # 3. Linux X11 / Wayland CLI screenshot fallback (scrot / grim / gnome-screenshot / import)
        if png_bytes is None:
            cli_attempts = [
                ("grim", ["grim", str(out_path)]),
                ("scrot", ["scrot", str(out_path)]),
                ("gnome-screenshot", ["gnome-screenshot", "-f", str(out_path)]),
                ("import", ["import", "-window", "root", str(out_path)]),
            ]
            for tool_bin, cmd in cli_attempts:
                if shutil.which(tool_bin):
                    try:
                        proc = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
                        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 128:
                            png_bytes = out_path.read_bytes()
                            method = f"cli_{tool_bin}"
                            break
                    except Exception:  # noqa: BLE001
                        continue

    if not png_bytes:
        return {
            "ok": False,
            "error": (
                "No graphical display capture backend available on this host "
                "(try target='url' with http://127.0.0.1:8094/ on headless Linux)."
            ),
        }

    # Parse PNG dimensions from IHDR if not already known and save atomically
    if (width <= 0 or height <= 0) and len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", png_bytes[16:24])
    tmp_p = shots_dir / f".{fname}.tmp.{os.getpid()}"
    tmp_p.write_bytes(png_bytes)
    os.replace(tmp_p, out_path)

    b64_str = base64.b64encode(png_bytes).decode("ascii")
    data_uri = f"data:image/png;base64,{b64_str}"
    label = str(title or f"Environment Screenshot ({width}x{height})").strip()[:100]
    res: dict[str, Any] = {
        "ok": True,
        "target": target_mode,
        "method": method,
        "filename": fname,
        "path": str(out_path),
        "width": int(width),
        "height": int(height),
        "bytes": len(png_bytes),
        "label": label,
        "image_base64": b64_str,
    }
    if open_inspector:
        res["window_event"] = build_media_inspector_window_event(
            src=data_uri,
            media_type="image",
            title=label,
            filename=fname,
            width_px=int(width) if width > 0 else None,
            height_px=int(height) if height > 0 else None,
        )
    return res


def dispatch_builder_tool(
    tool_name: str,
    args: dict[str, Any] | None,
    state_dir: str | Path,
) -> dict[str, Any]:
    """Dispatch any Wave 32C builder tool (or registered ``ext_<name>`` Python tool) fail-closed."""
    if type(tool_name) is not str or not tool_name.strip():
        return {"ok": False, "error": "tool_name must be a non-empty string"}
    name = tool_name.strip()
    params = args if isinstance(args, dict) else {}

    try:
        resolved_state = _resolve_state_dir(state_dir)

        if name == "harness_build_window_app":
            action = str(
                params.get("action")
                or ("starter" if params.get("template") else "create")
            ).strip().lower()
            open_mode = str(params.get("open_mode") or "auto")

            if action == "starter":
                rec = AgentWindowAppRegistry.create_from_starter(
                    resolved_state,
                    str(params.get("template", "")),
                    app_id=params.get("app_id"),
                    title=params.get("title"),
                )
                rendered = render_sandboxed_app_html(rec)
                app_evt = to_ui_launch_event(rec, open_mode=open_mode)
                show_code = bool(params.get("show_code", True))
                win_evts = [app_evt, _build_app_code_window_event(rec)] if show_code else [app_evt]
                return {
                    "ok": True,
                    "action": "starter",
                    "app": rec,
                    "rendered": {
                        "sandbox": rendered["sandbox"],
                        "csp": rendered["csp"],
                        "sha256": rendered["sha256"],
                        "bytes": rendered["bytes"],
                    },
                    "ui_event": app_evt,
                    "window_event": app_evt,
                    "window_events": win_evts,
                }

            if action in ("create", "update"):
                rec = AgentWindowAppRegistry.create_or_update_app(
                    resolved_state,
                    app_id=params.get("app_id", ""),
                    title=params.get("title", ""),
                    html=params.get("html", ""),
                    css=params.get("css", ""),
                    js=params.get("js", ""),
                    description=params.get("description", ""),
                    icon=params.get("icon", "spark"),
                    width=params.get("width", 640),
                    height=params.get("height", 520),
                    permissions=params.get("permissions", ()),
                )
                rendered = render_sandboxed_app_html(rec)
                app_evt = to_ui_launch_event(rec, open_mode=open_mode)
                show_code = bool(params.get("show_code", True))
                win_evts = [app_evt, _build_app_code_window_event(rec)] if show_code else [app_evt]
                return {
                    "ok": True,
                    "action": action,
                    "app": rec,
                    "rendered": {
                        "sandbox": rendered["sandbox"],
                        "csp": rendered["csp"],
                        "sha256": rendered["sha256"],
                        "bytes": rendered["bytes"],
                    },
                    "ui_event": app_evt,
                    "window_event": app_evt,
                    "window_events": win_evts,
                }

            if action == "render":
                rendered = AgentWindowAppRegistry.render_app(
                    resolved_state,
                    params.get("app_id", ""),
                    open_mode=open_mode,
                )
                return {"ok": True, "action": "render", **rendered}

            if action == "delete":
                deleted = AgentWindowAppRegistry.delete_app(resolved_state, params.get("app_id", ""))
                return {
                    "ok": True,
                    "action": "delete",
                    "app_id": params.get("app_id", ""),
                    "deleted": deleted,
                }

            return {"ok": False, "error": f"Unknown harness_build_window_app action {action!r}"}

        if name == "harness_screenshot_env":
            return capture_environment_screenshot(
                resolved_state,
                target=str(params.get("target") or "desktop"),
                url=params.get("url"),
                max_width=int(params.get("max_width") or 1280),
                open_inspector=bool(params.get("open_inspector", True)),
                title=params.get("title"),
            )

        if name == "harness_list_window_apps":
            app_id = params.get("app_id")
            if app_id:
                rec = AgentWindowAppRegistry.get_app(resolved_state, app_id)
                if rec is None:
                    return {"ok": False, "error": f"Window app {app_id!r} not found"}
                return {
                    "ok": True,
                    "app": rec,
                    "ui_event": to_ui_launch_event(rec),
                }
            apps = AgentWindowAppRegistry.list_apps(resolved_state)
            res: dict[str, Any] = {"ok": True, "apps": apps, "count": len(apps)}
            if params.get("include_starters"):
                res["starters"] = list(STARTER_APP_TEMPLATES)
            return res

        if name == "harness_3d_model":
            action = str(params.get("action") or "create").strip().lower()
            if action == "list":
                models = Agent3DModelRegistry.list_models(resolved_state)
                return {"ok": True, "action": "list", "models": models, "count": len(models)}
            if action == "get":
                rec = Agent3DModelRegistry.get_model(resolved_state, params.get("model_id", ""))
                if rec is None:
                    return {"ok": False, "error": f"3D model {params.get('model_id')!r} not found"}
                return {"ok": True, "action": "get", "model": rec, "ui_event": build_studio_3d_window_event(rec)}
            if action == "delete":
                deleted = Agent3DModelRegistry.delete_model(resolved_state, params.get("model_id", ""))
                return {"ok": True, "action": "delete", "model_id": params.get("model_id", ""), "deleted": deleted}
            if action == "describe":
                if params.get("obj_text"):
                    metrics = describe_3d_mesh(str(params["obj_text"]))
                elif params.get("stl_text"):
                    metrics = describe_3d_mesh(str(params["stl_text"]))
                elif params.get("model_id"):
                    rec = Agent3DModelRegistry.get_model(resolved_state, params["model_id"])
                    if rec is None:
                        return {"ok": False, "error": f"3D model {params['model_id']!r} not found"}
                    metrics = describe_3d_mesh(rec)
                else:
                    return {"ok": False, "error": "describe requires model_id, obj_text, or stl_text"}
                return {"ok": True, "action": "describe", "metrics": metrics, "summary": metrics["summary"]}
            if action in ("create", "edit", "update", "add_part", "update_part", "remove_part", "transform"):
                rec = create_or_edit_3d_model(
                    resolved_state,
                    model_id=params.get("model_id", "model-1"),
                    title=params.get("title"),
                    action=action,
                    primitive=params.get("primitive"),
                    params=params.get("params"),
                    parts=params.get("parts"),
                    part=params.get("part"),
                    part_name=params.get("part_name"),
                    translate=params.get("translate"),
                    rotate=params.get("rotate"),
                    scale=params.get("scale"),
                    color=params.get("color"),
                    metallic=params.get("metallic"),
                    roughness=params.get("roughness"),
                    obj_text=params.get("obj_text"),
                    stl_data=params.get("stl_text"),
                    csg_resolution=int(params.get("csg_resolution", 14)),
                )
                return {
                    "ok": True,
                    "action": action,
                    "model_id": rec["model_id"],
                    "revision": rec["revision"],
                    "summary": rec["summary"],
                    "metrics": rec["metrics"],
                    "model": rec,
                    "ui_event": rec["ui_event"],
                }
            return {"ok": False, "error": f"Unknown harness_3d_model action {action!r}"}

        if name == "harness_open_script_window":
            ev = build_script_window_event(
                filename=params.get("filename", ""),
                code=params.get("code", ""),
                language=params.get("language", ""),
                title=params.get("title"),
                editable=bool(params.get("editable", True)),
                runnable=bool(params.get("runnable", True)),
                width=params.get("width", 700),
                height=params.get("height", 520),
                open_mode=str(params.get("open_mode") or "auto"),
            )
            return {"ok": True, "ui_event": ev}

        if name == "harness_open_terminal_window":
            ev = build_terminal_window_event(
                command=params.get("command", ""),
                tool_name=params.get("tool_name", ""),
                output=params.get("output", ""),
                exit_code=params.get("exit_code", 0),
                status=params.get("status"),
                duration_ms=float(params.get("duration_ms", 0.0)),
                entries=params.get("entries"),
                title=params.get("title", "Terminal"),
                auto_pop=bool(params.get("auto_pop", True)),
                width=params.get("width", 720),
                height=params.get("height", 440),
                open_mode=str(params.get("open_mode") or "auto"),
            )
            return {"ok": True, "ui_event": ev}

        if name == "harness_open_workspace_window":
            kind = str(params.get("kind") or "").strip().lower()
            payload = copy.deepcopy(params.get("payload")) if isinstance(params.get("payload"), dict) else {}
            for k, v in params.items():
                if k not in ("kind", "payload") and k not in payload and v is not None:
                    payload[k] = v
            if kind == "window_app" and "app_id" in payload and "html" not in payload:
                rec = AgentWindowAppRegistry.get_app(resolved_state, payload["app_id"])
                if rec is None:
                    return {"ok": False, "error": f"Window app {payload['app_id']!r} not found"}
                ev = to_ui_launch_event(rec, open_mode=str(payload.get("open_mode") or "auto"))
            elif kind == "studio_3d" and "model_id" in payload and "obj" not in payload and "model_or_obj" not in payload:
                rec = Agent3DModelRegistry.get_model(resolved_state, payload["model_id"])
                if rec is None:
                    return {"ok": False, "error": f"3D model {payload['model_id']!r} not found"}
                ev = build_studio_3d_window_event(
                    rec,
                    title=payload.get("title"),
                    width=payload.get("width", 780),
                    height=payload.get("height", 560),
                    open_mode=str(payload.get("open_mode") or "auto"),
                )
            else:
                ev = build_workspace_window_event(kind, **payload)
            return {"ok": True, "kind": kind, "ui_event": ev}

        if name == "harness_create_tool":
            action = str(params.get("action") or "create").strip().lower()
            timeout_s = float(params.get("timeout_s", DEFAULT_TOOL_TIMEOUT_S))
            if action == "list":
                tools = AgentToolEnvRegistry.list_tools(resolved_state)
                return {"ok": True, "action": "list", "tools": tools, "count": len(tools)}
            if action == "get":
                rec = AgentToolEnvRegistry.get_tool(resolved_state, params.get("name", ""))
                if rec is None:
                    return {"ok": False, "error": f"Custom tool {params.get('name')!r} not found"}
                return {"ok": True, "action": "get", "tool": rec}
            if action == "remove":
                removed = AgentToolEnvRegistry.remove_tool(resolved_state, params.get("name", ""))
                return {"ok": True, "action": "remove", "name": params.get("name", ""), "removed": removed}
            if action == "validate":
                report = validate_and_test_tool_code(
                    params.get("code", ""),
                    params.get("test_cases", []),
                    timeout_s=timeout_s,
                )
                return {"ok": report["ok"], "action": "validate", "test_report": report}
            if action == "create":
                rec = AgentToolEnvRegistry.create_tool(
                    resolved_state,
                    name=params.get("name", ""),
                    description=params.get("description", ""),
                    code=params.get("code", ""),
                    test_cases=params.get("test_cases", []),
                    parameters=params.get("parameters"),
                    required=params.get("required"),
                    timeout_s=timeout_s,
                    operator_approved_modules=(),
                )
                return {
                    "ok": True,
                    "action": "create",
                    "exposed_name": rec["exposed_name"],
                    "tool": rec,
                }
            return {"ok": False, "error": f"Unknown harness_create_tool action {action!r}"}

        if name == "harness_run_custom_tool":
            timeout_s = float(params.get("timeout_s", DEFAULT_TOOL_TIMEOUT_S))
            return AgentToolEnvRegistry.invoke_tool(
                resolved_state,
                params.get("name", ""),
                params.get("args", {}),
                timeout_s=timeout_s,
                operator_approved_modules=(),
            )

        if name == "harness_manage_env":
            action = str(params.get("action") or "get").strip().lower()
            reason = str(params.get("reason") or "")
            profile = params.get("profile")
            if action == "get":
                state = AgentEnvManager.get_state(resolved_state)
                return {"ok": True, "action": "get", **state}
            if action == "set":
                return AgentEnvManager.set_value(
                    resolved_state,
                    section=params.get("section", ""),
                    key=params.get("key"),
                    value=params.get("value"),
                    profile=profile,
                    reason=reason,
                )
            if action == "delete":
                return AgentEnvManager.delete_value(
                    resolved_state,
                    section=params.get("section", ""),
                    key=params.get("key", ""),
                    profile=profile,
                    reason=reason,
                )
            if action == "pin_app":
                return AgentEnvManager.pin_window_app(
                    resolved_state,
                    params.get("app_id", ""),
                    profile=profile,
                    reason=reason,
                )
            if action == "unpin_app":
                return AgentEnvManager.unpin_window_app(
                    resolved_state,
                    params.get("app_id", ""),
                    profile=profile,
                    reason=reason,
                )
            if action == "create_profile":
                return AgentEnvManager.create_profile(
                    resolved_state,
                    params.get("profile", ""),
                    clone_from=params.get("clone_from"),
                    activate=bool(params.get("activate", False)),
                    reason=reason,
                )
            if action == "switch_profile":
                return AgentEnvManager.switch_profile(
                    resolved_state,
                    params.get("profile", ""),
                    reason=reason,
                )
            if action == "delete_profile":
                return AgentEnvManager.delete_profile(
                    resolved_state,
                    params.get("profile", ""),
                    reason=reason,
                )
            if action == "audit":
                limit = int(params.get("limit", 50))
                entries = AgentEnvManager.get_audit_log(resolved_state, limit=limit)
                return {"ok": True, "action": "audit", "entries": entries, "count": len(entries)}
            if action == "revisions":
                revs = AgentEnvManager.list_revisions(resolved_state)
                return {"ok": True, "action": "revisions", "revisions": revs, "count": len(revs)}
            if action == "rollback":
                return AgentEnvManager.rollback(
                    resolved_state,
                    target_revision=params.get("target_revision"),
                    reason=reason,
                )
            return {"ok": False, "error": f"Unknown harness_manage_env action {action!r}"}

        if name.startswith("ext_"):
            return AgentToolEnvRegistry.invoke_tool(
                resolved_state,
                name,
                params,
                timeout_s=DEFAULT_TOOL_TIMEOUT_S,
                operator_approved_modules=(),
            )

        return {"ok": False, "error": f"Unknown builder tool {name!r}"}
    except AppSandboxSecurityError as exc:
        return {"ok": False, "error": str(exc), "violations": exc.violations}
    except ToolValidationError as exc:
        return {"ok": False, "error": str(exc), "test_report": exc.report}
    except (ToolTimeoutError, ToolExecutionError, KeyError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


__all__ = [
    "AGENT_ENV_AUDIT_FILENAME",
    "AGENT_ENV_FILENAME",
    "AGENT_ENV_SCHEMA",
    "AGENT_ENV_SECTIONS",
    "AGENT_TOOLS_DIRNAME",
    "AGENT_TOOL_SCHEMA",
    "ALLOWED_APP_PERMISSIONS",
    "Agent3DModelRegistry",
    "AgentEnvManager",
    "AgentToolEnvRegistry",
    "AgentWindowAppRegistry",
    "AppSandboxSecurityError",
    "BUILDER_SAFE_KINDS",
    "BUILDER_TOOL_NAMES",
    "FORBIDDEN_APP_PERMISSIONS",
    "MODELS_3D_DIRNAME",
    "MODEL_3D_SCHEMA",
    "OPERATOR_APPROVABLE_MODULES",
    "PRIMITIVE_3D_TYPES",
    "SAFE_TOOL_MODULES",
    "STARTER_APP_TEMPLATES",
    "ToolExecutionError",
    "ToolTimeoutError",
    "ToolValidationError",
    "VERSION",
    "WINDOW_APPS_DIRNAME",
    "WINDOW_APP_CSP",
    "WINDOW_APP_LAUNCH_SCHEMA",
    "WINDOW_APP_SANDBOX",
    "WINDOW_APP_SCHEMA",
    "WINDOW_EVENT_SCHEMA",
    "WORKSPACE_WINDOW_KINDS",
    "build_audio_deck_window_event",
    "build_data_plotter_window_event",
    "build_file_explorer_window_event",
    "build_gpu_hud_window_event",
    "build_media_inspector_window_event",
    "build_script_window_event",
    "build_starter_app",
    "build_studio_3d_app",
    "build_studio_3d_window_event",
    "build_terminal_window_event",
    "build_workspace_window_event",
    "create_or_edit_3d_model",
    "describe_3d_mesh",
    "dispatch_builder_tool",
    "export_obj",
    "export_stl",
    "get_app_and_tool_builder_schemas",
    "parse_obj",
    "parse_stl",
    "render_sandboxed_app_html",
    "to_ui_launch_event",
    "validate_and_test_tool_code",
    "validate_app_content",
    "validate_tool_code_ast",
]
