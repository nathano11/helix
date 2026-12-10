"""Deep self-awareness, live environment introspection, and audited self-editing for HELIX.

Zero top-level heavy imports (no torch/numpy/triton/scipy). All filesystem writes are
strictly bounded to ``repo_root`` and ``state_dir`` with fail-closed path traversal
guards, atomic backups, atomic temp-file replacement, LF normalization, and an
append-only JSONL audit log at ``<state_dir>/self_edits.jsonl``.
"""
from __future__ import annotations

import ast
import concurrent.futures
import ctypes
import difflib
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

VERSION = "1.0.0"
DEFAULT_HEALTH_TIMEOUT_S = 1.5
DEFAULT_CACHE_TTL_S = 3600.0
DEFAULT_MAX_FILE_BYTES = 512 * 1024
DEFAULT_MAX_SEARCH_FILES = 400
DEFAULT_MAX_SEARCH_MATCHES = 40
DEFAULT_PROMPT_OVERRIDE_MAX_CHARS = 8000

DEFAULT_MODEL_LABEL = "Qwen4-35B-A3B-E8"
DEFAULT_MODEL_COMPRESSION = "105.84 GiB -> 16.05 GiB"
DEFAULT_HARDWARE_LABEL = "RTX 5090 / DGX Spark"
DEFAULT_MAX_CONTEXT_TOKENS = 10_000_000_000
DEFAULT_KV_ENGINE = "HelixTenBillionMemoryEngine"
DEFAULT_OMNI_MODALITIES: tuple[str, ...] = ("text", "image", "video", "music", "voice", "3d")

VALID_INSPECT_SCOPES: tuple[str, ...] = (
    "all",
    "health",
    "hardware",
    "architecture",
    "codebase",
    "breakthroughs",
    "config",
    "context",
)

VALID_EDIT_ACTIONS: tuple[str, ...] = (
    "read_config",
    "update_setting",
    "patch_file",
    "write_file",
    "run_check",
)

VALID_CHECK_KINDS: tuple[str, ...] = (
    "syntax",
    "lf_hygiene",
    "pytest",
    "git_status",
    "git_diff",
    "health",
)

_WINDOWS_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

_PROTECTED_WRITE_FILENAMES = frozenset({
    ".env",
    "users.json",
    "sessions.json",
    "audit.jsonl",
    "self_edits.jsonl",
})

_PROTECTED_WRITE_SUFFIXES = frozenset({
    ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore",
})

_FORBIDDEN_ABSOLUTE_PREFIXES_WIN = (
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata",
    "c:\\system volume information",
    "c:\\code\\reimann",
)

_FORBIDDEN_ABSOLUTE_PREFIXES_POSIX = (
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/boot",
    "/proc",
    "/sys",
    "/dev",
    "/root",
)

_OPERATOR_ONLY_SETTINGS = frozenset({
    "voice_tts_cmd", "remote_exec_auto", "multiuser",
    "open_registration", "wallet_enabled", "wallet_auto_spend",
    "wallet_daily_cap_usd", "wallet_per_tx_cap_usd", "public_url", "smtp_host",
    "smtp_port", "smtp_user", "smtp_sender", "smtp_tls", "webhook_urls",
    "allow_model_weight_writes", "remote_ok",
})

_KEY_ARCH_FILES: tuple[str, ...] = (
    "qwen_learning/self_awareness.py",
    "qwen_learning/prompts.py",
    "qwen_learning/chat_tools.py",
    "qwen_learning/harness_tools.py",
    "qwen_learning/service.py",
    "qwen_learning/settings.py",
    "qwen_learning/workflow.py",
    "qwen_learning/qwen4_e8_native_runtime.py",
    "qwen_learning/helix_10b_wavelet_pyramid_bridge.py",
    "qwen_learning/unified_omni_model.py",
    "qwen_learning/omni_3d_cortex.py",
    "qwen_learning/omni_harness.py",
    "qwen_learning/ui.html",
    "scripts/serve_compressed_5090.py",
    "scripts/launch_helix_5090.ps1",
    "docs/BREAKTHROUGHS_LEDGER.md",
)

_SEARCH_TEXT_SUFFIXES = frozenset({
    ".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml",
    ".ps1", ".sh", ".html", ".css", ".js", ".cjs", ".h", ".cpp", ".cu",
})

_CACHE_LOCK = threading.Lock()
_MANIFEST_CACHE: dict[tuple[str, str, str], tuple[float, dict[str, Any], str]] = {}
_AUDIT_LOCK = threading.Lock()


def clear_self_awareness_cache() -> None:
    """Clear the cached live self-awareness manifest snapshots."""
    with _CACHE_LOCK:
        _MANIFEST_CACHE.clear()


def default_repo_root() -> Path:
    """Return the resolved HELIX repository root beside ``qwen_learning/``."""
    return Path(__file__).resolve().parent.parent


def _resolve_repo_root(repo_root: str | Path | None = None) -> Path:
    if repo_root is None or str(repo_root).strip() == "":
        return default_repo_root()
    return Path(repo_root).resolve()


def _resolve_state_dir(
    state_dir: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    if state_dir is not None and str(state_dir).strip() != "":
        return Path(state_dir).resolve()
    env_state = os.environ.get("HELIX_STATE_DIR", "").strip()
    if env_state:
        return Path(env_state).resolve()
    root = repo_root if repo_root is not None else default_repo_root()
    return (root / "state").resolve()


def _is_security_sensitive_setting(name: str) -> bool:
    low = str(name or "").strip().lower()
    if low in _OPERATOR_ONLY_SETTINGS:
        return True
    return any(
        tok in low
        for tok in ("password", "secret", "token", "smtp", "wallet", "tts_cmd", "exec_auto", "wif", "sudo")
    )


def _format_tokens_human(n: int) -> str:
    if n >= 1_000_000_000:
        val = n / 1_000_000_000
        short = f"{val:.0f}B" if abs(val - round(val)) < 1e-6 else f"{val:.2f}B"
        return f"{n:,} ({short})"
    if n >= 1_000_000:
        val = n / 1_000_000
        short = f"{val:.0f}M" if abs(val - round(val)) < 1e-6 else f"{val:.2f}M"
        return f"{n:,} ({short})"
    if n >= 1_000:
        val = n / 1_000
        short = f"{val:.0f}K" if abs(val - round(val)) < 1e-6 else f"{val:.1f}K"
        return f"{n:,} ({short})"
    return f"{n:,}"


def _is_forbidden_system_path(path: Path) -> bool:
    raw = str(path)
    low = os.path.normcase(raw).replace("/", "\\")
    if any(low == pref or low.startswith(pref + "\\") for pref in _FORBIDDEN_ABSOLUTE_PREFIXES_WIN):
        return True
    posix_low = raw.replace("\\", "/").lower()
    if any(posix_low == pref or posix_low.startswith(pref + "/") for pref in _FORBIDDEN_ABSOLUTE_PREFIXES_POSIX):
        return True
    # Explicitly block the external read-only Reimann math checkout by directory component too.
    parts_low = [p.lower() for p in path.parts]
    if "reimann" in parts_low:
        return True
    return False


def _is_within_root(candidate: Path, root: Path) -> bool:
    try:
        cand_res = candidate.resolve()
        root_res = root.resolve()
    except OSError:
        return False
    if not cand_res.is_relative_to(root_res):
        return False
    # Belt-and-suspenders case-normalized check on Windows.
    c_norm = os.path.normcase(str(cand_res))
    r_norm = os.path.normcase(str(root_res))
    return c_norm == r_norm or c_norm.startswith(r_norm + os.sep)


def _resolve_allowed_path(
    raw_path: str | Path,
    *,
    repo_root: Path,
    state_dir: Path | None = None,
    root: str = "auto",
    allow_repo: bool = True,
    allow_state: bool = True,
    for_write: bool = False,
) -> Path:
    """Resolve ``raw_path`` strictly inside ``repo_root`` or ``state_dir``; fail closed on escapes."""
    if not isinstance(raw_path, (str, Path)):
        raise PermissionError("path must be a string or Path")
    text = str(raw_path).strip()
    if not text:
        raise PermissionError("path must be non-empty")
    if "\x00" in text:
        raise PermissionError("path contains null byte")
    if text.startswith("\\\\") or text.startswith("//"):
        raise PermissionError("UNC or network paths are forbidden")

    repo_res = repo_root.resolve()
    state_res = state_dir.resolve() if state_dir is not None else None

    raw_p = Path(text)
    for part in raw_p.parts:
        stem = part.split(".", 1)[0].strip().lower()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PermissionError(f"reserved OS device path is forbidden: {part!r}")

    if raw_p.is_absolute():
        candidate = raw_p.resolve(strict=False)
    else:
        if root == "state":
            if state_res is None or not allow_state:
                raise PermissionError("state_dir root is not permitted")
            candidate = (state_res / raw_p).resolve(strict=False)
        elif root == "repo":
            if not allow_repo:
                raise PermissionError("repo_root is not permitted")
            candidate = (repo_res / raw_p).resolve(strict=False)
        else:
            # Auto: resolve relative to repo_root first; if path starts with state/ and
            # state_dir lives outside repo_root, support state_dir transparently.
            candidate = (repo_res / raw_p).resolve(strict=False)
            if state_res is not None and allow_state:
                state_cand = (state_res / raw_p).resolve(strict=False)
                if not _is_within_root(candidate, repo_res) and _is_within_root(state_cand, state_res):
                    candidate = state_cand
                elif (
                    not for_write
                    and not candidate.exists()
                    and _is_within_root(state_cand, state_res)
                    and state_cand.exists()
                ):
                    candidate = state_cand

    if _is_forbidden_system_path(candidate):
        raise PermissionError(f"access to protected system/external path is forbidden: {candidate}")

    in_repo = allow_repo and _is_within_root(candidate, repo_res)
    in_state = allow_state and state_res is not None and _is_within_root(candidate, state_res)
    if not (in_repo or in_state):
        raise PermissionError(
            f"path escapes allowed HELIX boundaries (repo_root={repo_res}"
            + (f", state_dir={state_res}" if state_res is not None else "")
            + f"): {raw_path!r}"
        )

    if for_write:
        parts_low = [p.lower() for p in candidate.parts]
        if ".git" in parts_low:
            raise PermissionError("direct writes inside .git are forbidden")
        name_low = candidate.name.lower()
        if name_low in _PROTECTED_WRITE_FILENAMES or candidate.suffix.lower() in _PROTECTED_WRITE_SUFFIXES:
            raise PermissionError(f"direct writes to protected file {candidate.name!r} are forbidden")
        if name_low.startswith("id_rsa") or name_low.startswith("id_ed25519"):
            raise PermissionError(f"direct writes to key file {candidate.name!r} are forbidden")

    return candidate


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=".helix-self-edit.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(target: Path, content: str, *, enforce_lf: bool = True) -> bytes:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n") if enforce_lf else content
    data = normalized.encode("utf-8")
    _atomic_write_bytes(target, data)
    return data


def _atomic_backup_file(target: Path, backup_dir: Path) -> Path | None:
    if not target.is_file():
        return None
    raw = target.read_bytes()
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", target.name)[:80] or "file"
    backup_path = backup_dir / f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}-{safe_name}.bak"
    _atomic_write_bytes(backup_path, raw)
    return backup_path


def _audit_log_path(state_dir: Path) -> Path:
    return state_dir / "self_edits.jsonl"


def _append_self_edit_audit(
    state_dir: Path,
    *,
    action: str,
    actor: str,
    ok: bool,
    target: str = "",
    backup_path: str | None = None,
    sha256_before: str | None = None,
    sha256_after: str | None = None,
    summary: str = "",
    error: str | None = None,
    refused: bool = False,
) -> str:
    log_path = _audit_log_path(state_dir)
    entry: dict[str, Any] = {
        "ts": int(time.time()),
        "iso_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "action": str(action)[:64],
        "actor": str(actor)[:80],
        "ok": bool(ok),
        "refused": bool(refused),
        "target": str(target)[:500],
        "backup_path": str(backup_path)[:500] if backup_path else None,
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "summary": str(summary)[:500],
        "error": str(error)[:300] if error else None,
    }
    line = json.dumps(entry, separators=(",", ":"), ensure_ascii=False, default=str) + "\n"
    with _AUDIT_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
    try:
        from .audit import append_audit
        append_audit(
            state_dir,
            "self_edit_env",
            {
                "action": entry["action"],
                "actor": entry["actor"],
                "ok": entry["ok"],
                "refused": entry["refused"],
                "target": entry["target"],
                "backup_path": entry["backup_path"],
            },
        )
    except Exception:  # noqa: BLE001 - secondary audit mirror is best-effort
        pass
    return str(log_path)


# ---------------------------------------------------------------------------
# Live backend /health probe (fast 1.5s timeout + clean cached fallback)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, *, timeout_s: float) -> tuple[bool, dict[str, Any] | None, str | None, float]:
    started = time.perf_counter()
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, None, f"invalid url scheme/host: {url!r}", 0.0
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with opener.open(req, timeout=max(0.1, float(timeout_s))) as resp:
            raw = resp.read(256 * 1024)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(payload, dict):
                return True, payload, None, elapsed_ms
            return False, None, "non-object JSON from /health", elapsed_ms
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return False, None, str(exc)[:200], elapsed_ms


def _candidate_base_urls(base_url: str | None) -> tuple[list[str], bool]:
    """Return ``(urls, explicit)`` for probing the local HELIX backend."""
    if base_url is not None:
        cleaned = str(base_url).strip().rstrip("/")
        if not cleaned or cleaned.lower() == "offline":
            return [], True
        return [cleaned], True

    urls: list[str] = []
    upstream = os.environ.get("HELIX_UPSTREAM_URL", "").strip().rstrip("/")
    if upstream:
        urls.append(upstream)
    llama_port_raw = os.environ.get("HELIX_LLAMA_PORT", "").strip()
    if llama_port_raw.isdigit():
        port = int(llama_port_raw)
        if 1 <= port <= 65535:
            cand = f"http://127.0.0.1:{port}"
            if cand not in urls:
                urls.append(cand)
    if urls:
        return urls, False
    return ["http://127.0.0.1:8000", "http://127.0.0.1:8091"], False


def probe_live_health(
    base_url: str | None = None,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
) -> dict[str, Any]:
    """Query the live local backend ``/health`` endpoint with a strict timeout."""
    timeout_clamped = max(0.1, min(float(timeout_s), 5.0))
    candidates, explicit = _candidate_base_urls(base_url)
    if not candidates:
        return {
            "live": False,
            "base_url": None,
            "health_url": None,
            "status": "offline_fallback",
            "latency_ms": 0.0,
            "error": "no base_url configured",
            "raw": {},
        }

    def _probe_one(u: str, t_s: float) -> tuple[str, bool, dict[str, Any] | None, str | None, float]:
        h_url = f"{u.rstrip('/')}/health"
        ok, payload, err, ms = _http_get_json(h_url, timeout_s=t_s)
        return u, ok, payload, err, ms

    results: list[tuple[str, bool, dict[str, Any] | None, str | None, float]] = []
    if len(candidates) == 1:
        results.append(_probe_one(candidates[0], timeout_clamped))
    else:
        # Auto-discovery across default loopback ports: probe concurrently with tight budget
        # so an offline environment never stalls beyond ~0.5s.
        probe_budget = min(timeout_clamped, 0.5) if not explicit else timeout_clamped
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            futs = [pool.submit(_probe_one, u, probe_budget) for u in candidates]
            for fut in futs:
                try:
                    results.append(fut.result(timeout=probe_budget + 0.25))
                except Exception as exc:  # noqa: BLE001
                    results.append((candidates[0], False, None, str(exc)[:160], probe_budget * 1000.0))

    # Prefer first live response in priority order (8000 before 8091).
    chosen = next((r for r in results if r[1] and isinstance(r[2], dict)), None)
    if chosen is None:
        first_u, _ok, _pl, err, ms = results[0]
        return {
            "live": False,
            "base_url": first_u,
            "health_url": f"{first_u.rstrip('/')}/health",
            "status": "unreachable",
            "latency_ms": ms,
            "error": err or "unreachable",
            "raw": {},
        }

    u, _ok, payload, _err, ms = chosen
    assert payload is not None
    # If llama.cpp returned minimal {"status": "ok"} without max_context_tokens, try /v1/models quickly.
    if "max_context_tokens" not in payload and ms < timeout_clamped * 700.0:
        m_ok, m_payload, _m_err, _m_ms = _http_get_json(
            f"{u.rstrip('/')}/v1/models",
            timeout_s=max(0.15, min(0.5, timeout_clamped - ms / 1000.0)),
        )
        if m_ok and isinstance(m_payload, dict):
            data = m_payload.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict):
                first_m = data[0]
                if "max_context_tokens" in first_m:
                    payload = dict(payload)
                    payload["max_context_tokens"] = first_m["max_context_tokens"]
                if "id" in first_m and "model_id" not in payload:
                    payload = dict(payload)
                    payload["model_id"] = first_m["id"]
                if isinstance(first_m.get("helix"), dict):
                    merged = dict(first_m["helix"])
                    merged.update(payload)
                    payload = merged

    return {
        "live": True,
        "base_url": u,
        "health_url": f"{u.rstrip('/')}/health",
        "status": str(payload.get("status") or "ok"),
        "latency_ms": ms,
        "error": None,
        "raw": payload,
    }


def _parse_health_facts(health_probe: dict[str, Any], *, state_dir: Path | None = None) -> dict[str, Any]:
    raw = health_probe.get("raw") if isinstance(health_probe.get("raw"), dict) else {}
    live = bool(health_probe.get("live"))

    kv_pyr = raw.get("kv_pyramid") if isinstance(raw.get("kv_pyramid"), dict) else {}
    omni_summary = raw.get("omni_summary") if isinstance(raw.get("omni_summary"), dict) else {}

    # Resolve max_context_tokens: live /health -> kv_pyramid -> settings/env -> 10B baseline
    max_ctx: int | None = None
    ctx_source = "baseline_default"
    for cand_val, src in (
        (raw.get("max_context_tokens"), "live_health"),
        (kv_pyr.get("max_context_tokens"), "live_health_kv_pyramid"),
    ):
        if isinstance(cand_val, int) and not isinstance(cand_val, bool) and cand_val > 0:
            max_ctx = cand_val
            ctx_source = src
            break
    if max_ctx is None:
        env_ctx = os.environ.get("HELIX_MODEL_MAX_CONTEXT_TOKENS", "").strip()
        if env_ctx.isdigit() and int(env_ctx) > 0:
            max_ctx = int(env_ctx)
            ctx_source = "env"
        else:
            max_ctx = DEFAULT_MAX_CONTEXT_TOKENS
            ctx_source = "baseline_default"

    kv_engine = str(raw.get("kv_engine") or kv_pyr.get("kv_engine") or DEFAULT_KV_ENGINE)
    kv_tier = str(raw.get("kv_tier") or ("10b" if max_ctx >= 10_000_000_000 else "custom"))
    kv_mode = str(raw.get("kv_mode") or "fractal100m")

    model_id = str(
        raw.get("model_id")
        or os.environ.get("HELIX_MODEL_ALIAS", "").strip()
        or DEFAULT_MODEL_LABEL
    )
    runtime_backend = str(raw.get("runtime_backend") or ("offline_fallback" if not live else "openai_compatible"))

    omni_attached_raw = raw.get("omni_attached")
    omni_attached = bool(omni_attached_raw) if omni_attached_raw is not None else False
    raw_mods = (
        omni_summary.get("modalities")
        or raw.get("omni_modalities")
        or list(DEFAULT_OMNI_MODALITIES)
    )
    if isinstance(raw_mods, (list, tuple)):
        omni_modalities = [str(m).strip().lower() for m in raw_mods if str(m).strip()]
    else:
        omni_modalities = list(DEFAULT_OMNI_MODALITIES)

    gpu_from_health = (
        raw.get("gpu_name")
        or raw.get("gpu")
        or (raw.get("hardware", {}).get("gpu_name") if isinstance(raw.get("hardware"), dict) else None)
    )

    return {
        "live": live,
        "base_url": health_probe.get("base_url"),
        "health_url": health_probe.get("health_url"),
        "status": health_probe.get("status"),
        "latency_ms": health_probe.get("latency_ms", 0.0),
        "error": health_probe.get("error"),
        "model_id": model_id,
        "model_label": DEFAULT_MODEL_LABEL,
        "model_compression": DEFAULT_MODEL_COMPRESSION,
        "model_dir": str(raw.get("model_dir") or ""),
        "runtime_backend": runtime_backend,
        "device": str(raw.get("device") or ("cuda:0" if raw.get("cuda_available") else "cpu")),
        "gpu_name": str(gpu_from_health) if gpu_from_health else None,
        "cuda_available": raw.get("cuda_available"),
        "triton_available": raw.get("triton_available"),
        "max_context_tokens": max_ctx,
        "max_context_tokens_human": _format_tokens_human(max_ctx),
        "max_context_source": ctx_source,
        "kv_engine": kv_engine,
        "kv_tier": kv_tier,
        "kv_mode": kv_mode,
        "consolidated_blocks": raw.get("consolidated_blocks", 0),
        "evicted_bytes": raw.get("evicted_bytes", 0),
        "kv_pyramid": kv_pyr,
        "num_layers": raw.get("num_layers"),
        "d_model": raw.get("d_model"),
        "vocab_size": raw.get("vocab_size"),
        "top_k": raw.get("top_k"),
        "ple_shards_loaded": raw.get("ple_shards_loaded"),
        "tokenizer_backend": raw.get("tokenizer_backend"),
        "deltanet_fused_layers": raw.get("deltanet_fused_layers"),
        "ple_gpu_triton_enabled": raw.get("ple_gpu_triton_enabled"),
        "omni_attached": omni_attached,
        "omni_modalities": omni_modalities,
        "omni_summary": omni_summary or None,
        "resident_weights_mb": raw.get("resident_weights_mb"),
        "vram_allocated_mb": raw.get("vram_allocated_mb"),
        "vram_reserved_mb": raw.get("vram_reserved_mb"),
        "vram_peak_allocated_mb": raw.get("vram_peak_allocated_mb"),
        "vram_total_mb": raw.get("vram_total_mb"),
        "gpu_temp_c": raw.get("gpu_temp_c") if raw.get("gpu_temp_c") is not None else raw.get("temperature_c"),
        "requests_served": raw.get("requests_served"),
        "tokens_generated": raw.get("tokens_generated"),
        "kernel_dispatch_totals": raw.get("kernel_dispatch_totals"),
    }


# ---------------------------------------------------------------------------
# Hardware, repo structure, breakthroughs, and config summaries (zero-torch!)
# ---------------------------------------------------------------------------

def _host_memory_gib() -> dict[str, float | None]:
    try:
        if os.name == "nt":
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatusEx()
            stat.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {
                    "ram_total_gib": round(stat.ullTotalPhys / (1024.0 ** 3), 2),
                    "ram_available_gib": round(stat.ullAvailPhys / (1024.0 ** 3), 2),
                }
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        vals[parts[0].rstrip(":")] = int(parts[1])
                if "MemTotal" in vals:
                    return {
                        "ram_total_gib": round(vals["MemTotal"] / (1024.0 ** 2), 2),
                        "ram_available_gib": round(vals.get("MemAvailable", 0) / (1024.0 ** 2), 2),
                    }
    except Exception:  # noqa: BLE001
        pass
    return {"ram_total_gib": None, "ram_available_gib": None}


def _probe_nvidia_smi(*, timeout_s: float = 1.2) -> list[dict[str, Any]]:
    """Read-only NVML query via nvidia-smi (zero CUDA context, skipped when CUDA_VISIBLE_DEVICES=='')."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: list[dict[str, Any]] = []
        for raw_line in proc.stdout.strip().splitlines():
            cols = [c.strip() for c in raw_line.split(",")]
            if len(cols) < 7:
                continue

            def _num(val: str) -> float | None:
                try:
                    return float(val)
                except ValueError:
                    return None

            gpus.append({
                "name": cols[0],
                "vram_total_mb": _num(cols[1]),
                "vram_used_mb": _num(cols[2]),
                "vram_free_mb": _num(cols[3]),
                "temperature_c": _num(cols[4]),
                "utilization_pct": _num(cols[5]),
                "driver_version": cols[6],
            })
        return gpus
    except (OSError, subprocess.SubprocessError):
        return []


def collect_hardware_summary(
    health_facts: dict[str, Any] | None = None,
    *,
    probe_gpu: bool = True,
) -> dict[str, Any]:
    """Collect read-only host + GPU hardware telemetry without importing torch."""
    hf = health_facts if isinstance(health_facts, dict) else {}
    gpus = _probe_nvidia_smi() if probe_gpu else []
    primary_gpu = gpus[0] if gpus else {}

    gpu_name = (
        hf.get("gpu_name")
        or primary_gpu.get("name")
        or DEFAULT_HARDWARE_LABEL
    )
    gpu_source = (
        "live_health" if hf.get("gpu_name")
        else ("nvidia_smi" if primary_gpu.get("name") else "baseline_profile")
    )

    mem = _host_memory_gib()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gib": mem["ram_total_gib"],
        "ram_available_gib": mem["ram_available_gib"],
        "gpu_name": gpu_name,
        "gpu_source": gpu_source,
        "device": hf.get("device") or ("cuda:0" if gpus else "cpu"),
        "cuda_available": hf.get("cuda_available") if hf.get("cuda_available") is not None else bool(gpus),
        "triton_available": hf.get("triton_available"),
        "vram_total_mb": hf.get("vram_total_mb") if hf.get("vram_total_mb") is not None else primary_gpu.get("vram_total_mb"),
        "vram_used_mb": primary_gpu.get("vram_used_mb"),
        "vram_free_mb": primary_gpu.get("vram_free_mb"),
        "vram_allocated_mb": hf.get("vram_allocated_mb"),
        "vram_reserved_mb": hf.get("vram_reserved_mb"),
        "vram_peak_allocated_mb": hf.get("vram_peak_allocated_mb"),
        "gpu_temp_c": hf.get("gpu_temp_c") if hf.get("gpu_temp_c") is not None else primary_gpu.get("temperature_c"),
        "gpu_utilization_pct": primary_gpu.get("utilization_pct"),
        "driver_version": primary_gpu.get("driver_version"),
        "gpus": gpus,
    }


def summarize_breakthroughs(repo_root: Path, *, max_items: int = 12) -> dict[str, Any]:
    """Parse ``docs/BREAKTHROUGHS_LEDGER.md`` into structured verified entries."""
    ledger_path = repo_root / "docs" / "BREAKTHROUGHS_LEDGER.md"
    if not ledger_path.is_file():
        return {
            "exists": False,
            "path": str(ledger_path),
            "count": 0,
            "items": [],
        }
    text = ledger_path.read_text(encoding="utf-8", errors="replace")
    items: list[dict[str, str]] = []
    in_matrix = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("| # | Breakthrough |"):
            in_matrix = True
            continue
        if in_matrix:
            if not line.startswith("|"):
                if items:
                    break
                continue
            if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 6 and cols[0].isdigit():
                items.append({
                    "id": cols[0],
                    "title": cols[1].replace("**", ""),
                    "commit": cols[2].replace("`", ""),
                    "receipt": cols[3],
                    "result": cols[4].replace("**", ""),
                    "module": cols[5].replace("`", ""),
                })
                if len(items) >= max_items:
                    break
    return {
        "exists": True,
        "path": str(ledger_path),
        "count": len(items),
        "items": items,
    }


def _git_summary(repo_root: Path, *, timeout_s: float = 1.5) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        subject = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if head.returncode != 0:
            return {"available": False}
        dirty_lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
        return {
            "available": True,
            "branch": branch.stdout.strip() or "unknown",
            "head_short": head.stdout.strip(),
            "head_subject": subject.stdout.strip()[:160],
            "dirty_count": len(dirty_lines),
        }
    except (OSError, subprocess.SubprocessError):
        return {"available": False}


def summarize_codebase(repo_root: Path, *, include_git: bool = False) -> dict[str, Any]:
    """Summarize HELIX's own repository structure and core modules."""
    pkg_dir = repo_root / "qwen_learning"
    scripts_dir = repo_root / "scripts"
    docs_dir = repo_root / "docs"
    tests_dir = repo_root / "tests"

    pkg_files = sorted(p.name for p in pkg_dir.glob("*.py")) if pkg_dir.is_dir() else []
    script_files = sorted(p.name for p in scripts_dir.iterdir() if p.is_file()) if scripts_dir.is_dir() else []
    doc_files = sorted(p.name for p in docs_dir.glob("*.md")) if docs_dir.is_dir() else []
    test_files = sorted(p.name for p in tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []

    key_files_present = [rel for rel in _KEY_ARCH_FILES if (repo_root / rel).is_file()]
    summary: dict[str, Any] = {
        "repo_root": str(repo_root),
        "counts": {
            "qwen_learning_py": len(pkg_files),
            "scripts": len(script_files),
            "docs_md": len(doc_files),
            "tests_py": len(test_files),
        },
        "top_level_dirs": sorted(
            p.name for p in repo_root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
        ) if repo_root.is_dir() else [],
        "key_files": key_files_present,
        "subsystems": {
            "self_awareness": ["qwen_learning/self_awareness.py", "qwen_learning/prompts.py", "qwen_learning/chat_tools.py", "qwen_learning/harness_tools.py"],
            "runtime_and_compression": ["qwen_learning/qwen4_e8_native_runtime.py", "qwen_learning/e8_lattice_compressor.py", "qwen_learning/tans_lattice_codec.py", "qwen_learning/blackwell_triton_kernels.py", "scripts/serve_compressed_5090.py"],
            "context_and_memory": ["qwen_learning/helix_10b_wavelet_pyramid_bridge.py", "qwen_learning/billion_token_kv_pyramid.py", "qwen_learning/fractal_kv_100m.py", "qwen_learning/e8_simhash_dag_kv_dedup.py", "qwen_learning/memory.py"],
            "unified_omni_cortex": ["qwen_learning/unified_omni_model.py", "qwen_learning/unified_omni_e8_latent_bus.py", "qwen_learning/omni_media_heads.py", "qwen_learning/omni_3d_cortex.py", "qwen_learning/omni_voice_identity.py", "qwen_learning/omni_harness.py"],
            "web_and_config": ["qwen_learning/service.py", "qwen_learning/settings.py", "qwen_learning/ui.html", "qwen_learning/team.py"],
        },
    }
    if include_git:
        summary["git"] = _git_summary(repo_root)
    return summary


def _read_prompt_override(state_dir: Path) -> str:
    override_path = state_dir / "self_awareness" / "system_prompt_override.txt"
    if not override_path.is_file():
        return ""
    try:
        return override_path.read_text(encoding="utf-8", errors="replace").strip()[:DEFAULT_PROMPT_OVERRIDE_MAX_CHARS]
    except OSError:
        return ""


def _read_safe_config_summary(state_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "state_dir": str(state_dir),
        "settings_file": str(state_dir / "settings.json"),
        "audit_log": str(_audit_log_path(state_dir)),
        "system_prompt_override_active": False,
        "system_prompt_override_chars": 0,
    }
    override_text = _read_prompt_override(state_dir)
    if override_text:
        out["system_prompt_override_active"] = True
        out["system_prompt_override_chars"] = len(override_text)
        out["system_prompt_override_preview"] = override_text[:400]
    try:
        from . import settings as settings_mod
        s_sum = settings_mod.summary(state_dir)
        out["settings_health"] = s_sum.get("health")
        out["settings_counts"] = s_sum.get("counts")
        # Include active overrides & key feature/endpoint values (secrets already redacted by settings.summary)
        rows = s_sum.get("settings") if isinstance(s_sum.get("settings"), list) else []
        out["overrides"] = [
            {"name": r["name"], "value": r["value"], "source": r["source"]}
            for r in rows
            if isinstance(r, dict) and r.get("source") == "override"
        ]
        key_names = {
            "chat_tools", "chat_tool_rounds", "chat_max_tokens", "chat_temperature",
            "model_max_context_tokens", "model_alias", "llama_port", "upstream_url",
            "omni_chat", "omni_planner", "omni_gateway_url", "autonomy_enabled",
            "company_mode", "tool_policy", "extensions",
        }
        out["key_settings"] = {
            r["name"]: {"value": r["value"], "source": r["source"], "env": r["env"]}
            for r in rows
            if isinstance(r, dict) and r.get("name") in key_names
        }
    except Exception as exc:  # noqa: BLE001
        out["settings_error"] = str(exc)[:160]
    return out


# ---------------------------------------------------------------------------
# Public Manifest Builder (stable for KV prefix cache reuse!)
# ---------------------------------------------------------------------------

def _registered_harness_kinds() -> frozenset[str]:
    """Return the locally registered harness tool short-names without heavy imports."""
    try:
        from .harness_tools import SAFE_KINDS
        return frozenset(SAFE_KINDS)
    except Exception:  # noqa: BLE001
        return frozenset()


def collect_omni_capability_routing(health_facts: dict[str, Any]) -> dict[str, Any]:
    """Build an honest, deterministic Omni modality & tool routing map from /health + tool registry."""
    hf = health_facts if isinstance(health_facts, dict) else {}
    omni_summary = hf.get("omni_summary") if isinstance(hf.get("omni_summary"), dict) else {}
    omni_attached = bool(hf.get("omni_attached"))
    nvfp4_ready = bool(omni_summary.get("nvfp4_ready")) if "nvfp4_ready" in omni_summary else False
    raw_mods = hf.get("omni_modalities") or list(DEFAULT_OMNI_MODALITIES)
    active_mods = [str(m).strip().lower() for m in raw_mods if str(m).strip()]
    active_mod_set = set(active_mods)
    kinds = _registered_harness_kinds()

    def _tool_present(short: str) -> bool:
        return short in kinds

    def _mod_status(mod: str, primary_short: str | None) -> str:
        has_tool = True if primary_short is None else _tool_present(primary_short)
        if not has_tool:
            return "unavailable"
        if omni_attached and mod in active_mod_set:
            return "active_omni"
        return "harness_available"

    routing: dict[str, dict[str, Any]] = {
        "text": {
            "modality": "text",
            "status": _mod_status("text", None),
            "tool": "native_backbone",
            "when": "reasoning, coding, 10B-context analysis, or reading user attachments",
            "notes": "answer directly with native backbone (no media tool needed)",
        },
        "image": {
            "modality": "image",
            "status": _mod_status("image", "generate_image"),
            "tool": "harness_generate_image" if _tool_present("generate_image") else None,
            "secondary_tools": [t for s, t in (("omni_generate", "harness_omni_generate"), ("comfyui", "harness_comfyui"), ("observe", "harness_observe")) if _tool_present(s)],
            "when": "generate, draw, illustrate, or render a picture/visual",
            "notes": "ComfyUI SD 1.5+LCM or native Unified Omni image head (prefer_native=True); renders PNG inline",
        },
        "video": {
            "modality": "video",
            "status": _mod_status("video", "generate_video"),
            "tool": "harness_generate_video" if _tool_present("generate_video") else None,
            "secondary_tools": [t for s, t in (("omni_generate", "harness_omni_generate"),) if _tool_present(s)],
            "when": "generate an animated video clip or motion sequence",
            "notes": "ComfyUI video weights or native Unified Omni video head (frames, fps, motion); renders inline",
        },
        "music": {
            "modality": "music",
            "status": _mod_status("music", "generate_music"),
            "tool": "harness_generate_music" if _tool_present("generate_music") else None,
            "secondary_tools": [t for s, t in (("omni_generate", "harness_omni_generate"),) if _tool_present(s)],
            "when": "compose music, beats, soundtracks, or stereo audio",
            "notes": "live MusicGen or native Unified Omni music head (duration_s, bpm, stereo); renders inline WAV player",
        },
        "voice": {
            "modality": "voice",
            "status": _mod_status("voice", "speak"),
            "tool": "harness_speak" if _tool_present("speak") else None,
            "secondary_tools": [t for s, t in (("omni_generate", "harness_omni_generate"),) if _tool_present(s)],
            "when": "speak aloud, TTS narration, or voice identity cloning/evolution",
            "notes": "Kokoro/Piper TTS with native Unified Omni voice fallback (text, voice, rate); voice identity & DPO evolution live at /api/voice/identity",
        },
        "3d": {
            "modality": "3d",
            "status": _mod_status("3d", "generate_3d"),
            "tool": "harness_generate_3d" if _tool_present("generate_3d") else None,
            "secondary_tools": [t for s, t in (("omni_generate", "harness_omni_generate"),) if _tool_present(s)],
            "when": "generate a 3D model, sculpture, watertight mesh (.glb/.obj/.stl), or 3D Gaussian Splat (.ply)",
            "notes": "Omni3DCortex with zero-torch Marching Tetrahedra fallback; renders interactive 3D preview & download card inline",
        },
        "multi_modal": {
            "modality": "multi_modal",
            "status": "active_omni" if (omni_attached and _tool_present("omni_generate")) else ("harness_available" if _tool_present("omni_generate") else "unavailable"),
            "tool": "harness_omni_generate" if _tool_present("omni_generate") else None,
            "when": "synthesize 2+ modalities together from ONE linked Unified Omni Cortex brain",
            "notes": "modalities: picture|video|music|voice|spatial_3d|model_3d|3d + optional omni_controls",
        },
        "self_research": {
            "modality": "self_research",
            "status": "harness_available" if _tool_present("self_inspect") else "unavailable",
            "tool": "harness_self_inspect" if _tool_present("self_inspect") else None,
            "when": "user asks to 'research yourself' or asks about context window, GPU/VRAM, Omni status, breakthroughs, config, or own codebase",
            "notes": "scopes: all|health|hardware|architecture|codebase|breakthroughs|config|context (+ path/query)",
        },
        "self_edit": {
            "modality": "self_edit",
            "status": "operator_only" if _tool_present("self_edit_env") else "unavailable",
            "tool": "harness_self_edit_env" if _tool_present("self_edit_env") else None,
            "when": "operator asks to inspect/edit HELIX settings, system prompt override, UI, scripts, or workspace files",
            "notes": "operator-only actions: read_config|update_setting|patch_file|write_file|run_check (atomic backup + self_edits.jsonl audit)",
        },
    }

    cortical_bytes = omni_summary.get("cortical_bytes")
    cortical_mib = (
        round(float(cortical_bytes) / (1024.0 ** 2), 1)
        if isinstance(cortical_bytes, (int, float)) and cortical_bytes > 0
        else None
    )
    return {
        "live": bool(hf.get("live")),
        "omni_attached": omni_attached,
        "nvfp4_ready": nvfp4_ready,
        "cortical_tensor_count": omni_summary.get("cortical_tensor_count"),
        "cortical_mib": cortical_mib,
        "active_modalities": active_mods if omni_attached else [],
        "supported_modalities": list(DEFAULT_OMNI_MODALITIES),
        "routing": routing,
    }


def _render_omni_routing_lines(omni_caps: dict[str, Any]) -> list[str]:
    attached = bool(omni_caps.get("omni_attached"))
    nvfp4 = bool(omni_caps.get("nvfp4_ready"))
    live = bool(omni_caps.get("live"))
    mods_str = ", ".join(omni_caps.get("active_modalities") or omni_caps.get("supported_modalities") or DEFAULT_OMNI_MODALITIES)

    if attached:
        details = [f"omni_attached=True", f"nvfp4_ready={nvfp4}"]
        if omni_caps.get("cortical_tensor_count"):
            details.append(f"tensors={omni_caps['cortical_tensor_count']}")
        if omni_caps.get("cortical_mib") is not None:
            details.append(f"size={omni_caps['cortical_mib']} MiB")
        status_line = f"Unified Omni Cortex LIVE ATTACHED ({', '.join(details)}); active modalities: {mods_str}"
    elif live:
        status_line = (
            "Unified Omni Cortex NOT attached on live /health (omni_attached=False, nvfp4_ready=False); "
            "registered harness media/voice/3D tools remain callable via ComfyUI/MusicGen/Piper/Omni3DCortex fallbacks"
        )
    else:
        status_line = (
            "Backend /health offline (cached baseline; omni_attached=False until live-verified via "
            "harness_self_inspect(scope='health')); supported Omni modalities: "
            f"{mods_str}; registered harness tools remain available"
        )

    r = omni_caps.get("routing") or {}

    def _entry_line(key: str, label: str) -> str:
        item = r.get(key) or {}
        tool_name = item.get("tool") or "unavailable"
        st = item.get("status") or "unavailable"
        return f"  * {label} [{st}] -> {tool_name}: {item.get('when', '')} ({item.get('notes', '')})."

    return [
        "[OMNI CAPABILITIES & MODALITY ROUTING]",
        f"- Live Omni Status: {status_line}",
        "- Honest Capability Rule: Call the exact attached tool below whenever the user asks for that modality; NEVER claim you lack a capability whose tool is attached, and NEVER fabricate outputs for an unavailable tool or unattached backend.",
        _entry_line("text", "text"),
        _entry_line("image", "image"),
        _entry_line("video", "video"),
        _entry_line("music", "music"),
        _entry_line("voice", "voice"),
        _entry_line("3d", "3d"),
        _entry_line("multi_modal", "multi-modal (joint Omni)"),
        _entry_line("self_research", "self-research"),
        _entry_line("self_edit", "self-editing"),
    ]


def _render_manifest_prompt(manifest: dict[str, Any]) -> str:
    """Render a concise, deterministic, KV-prefix-stable Live Self-Identity Manifest."""
    hf = manifest["health"]
    hw = manifest["hardware"]
    cb = manifest["codebase"]
    bt = manifest["breakthroughs"]
    omni_caps = manifest.get("omni_capabilities") or collect_omni_capability_routing(hf)

    live_tag = (
        f"LIVE /health verified ({hf['base_url']})"
        if hf["live"]
        else "cached offline baseline (call harness_self_inspect to live-probe backend)"
    )
    model_str = f"{hf['model_id']} ({DEFAULT_MODEL_LABEL}, compressed {DEFAULT_MODEL_COMPRESSION})"
    if hf.get("model_id") == DEFAULT_MODEL_LABEL:
        model_str = f"{DEFAULT_MODEL_LABEL} (compressed {DEFAULT_MODEL_COMPRESSION})"
    if hf.get("runtime_backend") and hf["runtime_backend"] != "offline_fallback":
        model_str += f", runtime_backend={hf['runtime_backend']}"

    omni_mods = ", ".join(hf.get("omni_modalities") or DEFAULT_OMNI_MODALITIES)
    omni_state = "attached" if hf.get("omni_attached") else "available (lazy/detached)"

    top_bt_titles = [item["title"] for item in (bt.get("items") or [])[:4]]
    bt_line = (
        f"Verified breakthroughs ledger ({bt.get('count', 0)} entries in docs/BREAKTHROUGHS_LEDGER.md): "
        + "; ".join(top_bt_titles)
        if top_bt_titles
        else "Verified breakthroughs ledger: docs/BREAKTHROUGHS_LEDGER.md"
    )

    counts = cb.get("counts") or {}
    lines = [
        "[HELIX LIVE SELF-IDENTITY & ENVIRONMENT MANIFEST]",
        f"- Telemetry Status: {live_tag}",
        f"- Active Model: {model_str}",
        f"- Active Hardware / GPU: {hw['gpu_name']} (device={hw['device']}, OS={hw['os']}, CPUs={hw['cpu_count']})",
        f"- Exact Context Window: {hf['max_context_tokens_human']} tokens via {hf['kv_engine']} (kv_tier={hf['kv_tier']}, kv_mode={hf['kv_mode']})",
        f"- Unified Omni Cortex: {omni_state}; modalities: {omni_mods}",
        f"- Workspace & Codebase: repo_root={cb['repo_root']} (state_dir={manifest['state_dir']}; {counts.get('qwen_learning_py', 0)} core modules, {counts.get('scripts', 0)} scripts, {counts.get('docs_md', 0)} docs, {counts.get('tests_py', 0)} test suites)",
        f"- {bt_line}",
        "- Self-Introspection & Self-Editing Tools: harness_self_inspect (scopes: all|health|hardware|architecture|codebase|breakthroughs|config|context; also supports path/query codebase reading & searching), harness_self_edit_env (operator-only actions: read_config|update_setting|patch_file|write_file|run_check with atomic backup & self_edits.jsonl audit log), and harness_doc.",
        (
            "- 'Research Yourself' Protocol: When the user says 'research yourself' or asks about your exact "
            "context window, hardware, VRAM, architecture, breakthroughs, config, or codebase, DO NOT speculate, "
            "invent generic defaults, or loop. Immediately call harness_self_inspect (scope='all' or a targeted "
            "scope like 'health', 'hardware', 'context', 'architecture', 'codebase', 'breakthroughs', 'config') "
            "and read/search your own files via harness_self_inspect(scope='codebase', path=...) or query=... "
            "(read_file / search_code / harness_doc), then answer concisely with verified live facts."
        ),
        "",
        *_render_omni_routing_lines(omni_caps),
    ]
    override_text = manifest.get("system_prompt_override") or ""
    if override_text:
        lines.append(f"- Self-Configured Prompt Override: {override_text}")
    return "\n".join(lines)


def collect_live_self_awareness_manifest(
    base_url: str | None = None,
    state_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], str]:
    """Build and cache ``(manifest_dict, prompt_text)`` for HELIX self-awareness."""
    repo_p = _resolve_repo_root(repo_root)
    state_p = _resolve_state_dir(state_dir, repo_root=repo_p)
    base_key = str(base_url).strip().rstrip("/") if base_url is not None else "__auto__"
    cache_key = (base_key, str(state_p), str(repo_p))

    now = time.monotonic()
    if not force_refresh:
        with _CACHE_LOCK:
            cached = _MANIFEST_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < DEFAULT_CACHE_TTL_S:
                return cached[1], cached[2]

    health_probe = probe_live_health(base_url, timeout_s=timeout_s)
    health_facts = _parse_health_facts(health_probe, state_dir=state_p)
    hardware = collect_hardware_summary(health_facts, probe_gpu=True)
    codebase = summarize_codebase(repo_p, include_git=False)
    breakthroughs = summarize_breakthroughs(repo_p)
    omni_capabilities = collect_omni_capability_routing(health_facts)
    override_text = _read_prompt_override(state_p)

    manifest: dict[str, Any] = {
        "version": VERSION,
        "live": health_facts["live"],
        "base_url": health_facts["base_url"],
        "repo_root": str(repo_p),
        "state_dir": str(state_p),
        "health": health_facts,
        "hardware": hardware,
        "codebase": codebase,
        "breakthroughs": breakthroughs,
        "omni_capabilities": omni_capabilities,
        "system_prompt_override": override_text,
    }
    prompt_text = _render_manifest_prompt(manifest)

    with _CACHE_LOCK:
        _MANIFEST_CACHE[cache_key] = (now, manifest, prompt_text)
    return manifest, prompt_text


def build_live_self_awareness_context(
    base_url: str | None = None,
    state_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    force_refresh: bool = False,
    as_dict: bool = False,
) -> str | dict[str, Any]:
    """Query live backend ``/health`` + hardware + repo + breakthroughs and return the manifest.

    Returns a concise, factual string by default (stable across turns for KV prefix
    cache reuse). Pass ``as_dict=True`` for the structured manifest dictionary plus
    ``prompt_text``.
    """
    manifest, prompt_text = collect_live_self_awareness_manifest(
        base_url=base_url,
        state_dir=state_dir,
        repo_root=repo_root,
        timeout_s=timeout_s,
        force_refresh=force_refresh,
    )
    if as_dict:
        return {**manifest, "prompt_text": prompt_text}
    return prompt_text


# ---------------------------------------------------------------------------
# Codebase safe read_file / search_code helpers (used by SelfInspectTool)
# ---------------------------------------------------------------------------

def _safe_read_file_lines(
    raw_path: str,
    *,
    repo_root: Path,
    state_dir: Path | None,
    start_line: int = 1,
    end_line: int = 200,
) -> dict[str, Any]:
    target = _resolve_allowed_path(
        raw_path,
        repo_root=repo_root,
        state_dir=state_dir,
        for_write=False,
    )
    if not target.is_file():
        return {"ok": False, "error": f"file not found: {raw_path!r}"}
    size = target.stat().st_size
    if size > DEFAULT_MAX_FILE_BYTES * 4:
        return {"ok": False, "error": f"file exceeds read limit ({size} bytes)"}
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    s = max(1, int(start_line))
    e = min(total, max(s, int(end_line)))
    # Bound slice to at most 400 lines per call.
    if (e - s + 1) > 400:
        e = s + 399
    snippet = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))
    return {
        "ok": True,
        "path": str(target),
        "total_lines": total,
        "start_line": s,
        "end_line": e,
        "content": snippet,
    }


def _safe_search_code(
    query: str,
    *,
    repo_root: Path,
    max_matches: int = 30,
) -> dict[str, Any]:
    needle = str(query or "").strip()
    if not needle:
        return {"ok": False, "error": "query must be non-empty"}
    cap = max(1, min(int(max_matches), DEFAULT_MAX_SEARCH_MATCHES))
    needle_low = needle.lower()
    matches: list[dict[str, Any]] = []
    files_scanned = 0

    search_roots = [
        repo_root / "qwen_learning",
        repo_root / "scripts",
        repo_root / "docs",
        repo_root / "tests",
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if files_scanned >= DEFAULT_MAX_SEARCH_FILES or len(matches) >= cap:
                break
            if not path.is_file() or path.suffix.lower() not in _SEARCH_TEXT_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            files_scanned += 1
            try:
                if path.stat().st_size > DEFAULT_MAX_FILE_BYTES * 2:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if needle_low not in text.lower():
                continue
            rel = str(path.relative_to(repo_root)).replace("\\", "/")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if needle_low in line.lower():
                    matches.append({
                        "file": rel,
                        "line": lineno,
                        "text": line.strip()[:220],
                    })
                    if len(matches) >= cap:
                        break
    return {
        "ok": True,
        "query": needle,
        "files_scanned": files_scanned,
        "match_count": len(matches),
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# Tool 1: SelfInspectTool
# ---------------------------------------------------------------------------

class SelfInspectTool:
    """Structured live self-introspection tool across all HELIX subsystems."""

    name = "self_inspect"
    harness_name = "harness_self_inspect"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        state_dir: str | Path | None = None,
        repo_root: str | Path | None = None,
        timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    ) -> None:
        self.base_url = base_url
        self.repo_root = _resolve_repo_root(repo_root)
        self.state_dir = _resolve_state_dir(state_dir, repo_root=self.repo_root)
        self.timeout_s = float(timeout_s)

    @classmethod
    def schema(cls, *, use_harness_name: bool = True) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": cls.harness_name if use_harness_name else cls.name,
                "description": (
                    "Inspect HELIX's own live runtime, exact context window (e.g. 10B HelixTenBillionMemoryEngine), "
                    "GPU hardware/VRAM/temp, Unified Omni Cortex modalities, active settings/config, verified "
                    "breakthroughs ledger, git status, and own codebase (supports safe file reading via path and "
                    "code search via query)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scope": {
                            "type": "string",
                            "enum": list(VALID_INSPECT_SCOPES),
                            "description": "What to inspect (default: 'all').",
                        },
                        "path": {
                            "type": "string",
                            "description": "Optional repo-relative or state-relative file path to read (scope='codebase').",
                        },
                        "query": {
                            "type": "string",
                            "description": "Optional text query to search across HELIX's own codebase (scope='codebase').",
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based start line when reading a codebase file.",
                        },
                        "end_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based inclusive end line when reading a codebase file.",
                        },
                        "max_matches": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": DEFAULT_MAX_SEARCH_MATCHES,
                            "description": "Maximum code search matches to return.",
                        },
                        "base_url": {
                            "type": "string",
                            "description": "Optional local HELIX backend base URL to probe /health.",
                        },
                    },
                    "required": [],
                },
            },
        }

    def run(
        self,
        scope: str = "all",
        *,
        path: str | None = None,
        query: str | None = None,
        start_line: int = 1,
        end_line: int = 200,
        max_matches: int = 30,
        base_url: str | None = None,
        state_dir: str | Path | None = None,
        repo_root: str | Path | None = None,
        refresh: bool = True,
    ) -> dict[str, Any]:
        scope_clean = str(scope or "all").strip().lower()
        if scope_clean not in VALID_INSPECT_SCOPES:
            return {
                "ok": False,
                "error": f"unknown scope {scope!r}",
                "allowed_scopes": list(VALID_INSPECT_SCOPES),
            }

        repo_p = _resolve_repo_root(repo_root) if repo_root is not None else self.repo_root
        state_p = _resolve_state_dir(state_dir, repo_root=repo_p) if state_dir is not None else self.state_dir
        effective_base = base_url if base_url is not None else self.base_url

        need_health = scope_clean in ("all", "health", "hardware", "architecture", "context")
        health_facts: dict[str, Any] = {}
        if need_health:
            probe = probe_live_health(effective_base, timeout_s=self.timeout_s)
            health_facts = _parse_health_facts(probe, state_dir=state_p)

        out: dict[str, Any] = {
            "ok": True,
            "scope": scope_clean,
            "repo_root": str(repo_p),
            "state_dir": str(state_p),
        }

        if scope_clean in ("all", "health"):
            out["health"] = health_facts

        if scope_clean in ("all", "hardware"):
            out["hardware"] = collect_hardware_summary(health_facts, probe_gpu=True)

        if scope_clean in ("all", "architecture"):
            out["architecture"] = {
                "model_id": health_facts.get("model_id", DEFAULT_MODEL_LABEL),
                "model_label": DEFAULT_MODEL_LABEL,
                "model_compression": DEFAULT_MODEL_COMPRESSION,
                "runtime_backend": health_facts.get("runtime_backend", "offline_fallback"),
                "num_layers": health_facts.get("num_layers"),
                "d_model": health_facts.get("d_model"),
                "vocab_size": health_facts.get("vocab_size"),
                "top_k": health_facts.get("top_k"),
                "ple_shards_loaded": health_facts.get("ple_shards_loaded"),
                "deltanet_fused_layers": health_facts.get("deltanet_fused_layers"),
                "ple_gpu_triton_enabled": health_facts.get("ple_gpu_triton_enabled"),
                "resident_weights_mb": health_facts.get("resident_weights_mb"),
                "kv_engine": health_facts.get("kv_engine", DEFAULT_KV_ENGINE),
                "kv_tier": health_facts.get("kv_tier", "10b"),
                "kv_mode": health_facts.get("kv_mode", "fractal100m"),
                "max_context_tokens": health_facts.get("max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS),
                "omni_attached": health_facts.get("omni_attached", False),
                "omni_modalities": health_facts.get("omni_modalities", list(DEFAULT_OMNI_MODALITIES)),
                "omni_summary": health_facts.get("omni_summary"),
                "omni_capabilities": collect_omni_capability_routing(health_facts),
            }

        if scope_clean in ("all", "context"):
            env_ctx_raw = os.environ.get("HELIX_MODEL_MAX_CONTEXT_TOKENS", "").strip()
            out["context"] = {
                "max_context_tokens": health_facts.get("max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS),
                "max_context_tokens_human": health_facts.get(
                    "max_context_tokens_human",
                    _format_tokens_human(DEFAULT_MAX_CONTEXT_TOKENS),
                ),
                "source": health_facts.get("max_context_source", "baseline_default"),
                "kv_engine": health_facts.get("kv_engine", DEFAULT_KV_ENGINE),
                "kv_tier": health_facts.get("kv_tier", "10b"),
                "kv_mode": health_facts.get("kv_mode", "fractal100m"),
                "consolidated_blocks": health_facts.get("consolidated_blocks", 0),
                "evicted_bytes": health_facts.get("evicted_bytes", 0),
                "kv_pyramid": health_facts.get("kv_pyramid") or {},
                "env_model_max_context_tokens": int(env_ctx_raw) if env_ctx_raw.isdigit() else None,
            }

        if scope_clean in ("all", "codebase"):
            cb = summarize_codebase(repo_p, include_git=True)
            if path:
                try:
                    cb["file_read"] = _safe_read_file_lines(
                        path,
                        repo_root=repo_p,
                        state_dir=state_p,
                        start_line=start_line,
                        end_line=end_line,
                    )
                except PermissionError as exc:
                    return {"ok": False, "error": str(exc)}
            if query:
                cb["code_search"] = _safe_search_code(
                    query,
                    repo_root=repo_p,
                    max_matches=max_matches,
                )
            out["codebase"] = cb

        if scope_clean in ("all", "breakthroughs"):
            out["breakthroughs"] = summarize_breakthroughs(repo_p)

        if scope_clean in ("all", "config"):
            out["config"] = _read_safe_config_summary(state_p)

        if scope_clean == "all":
            manifest = {
                "version": VERSION,
                "live": health_facts.get("live", False),
                "base_url": health_facts.get("base_url"),
                "repo_root": str(repo_p),
                "state_dir": str(state_p),
                "health": health_facts,
                "hardware": out["hardware"],
                "codebase": out["codebase"],
                "breakthroughs": out["breakthroughs"],
                "system_prompt_override": _read_prompt_override(state_p),
            }
            out["manifest_text"] = _render_manifest_prompt(manifest)

        return out

    def __call__(self, arguments: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        # Never allow untrusted tool-call arguments to override repo_root or state_dir boundaries.
        merged = dict(arguments) if isinstance(arguments, dict) else {}
        merged.pop("repo_root", None)
        merged.pop("state_dir", None)
        merged.update(kwargs)
        return self.run(
            scope=str(merged.get("scope", "all")),
            path=merged.get("path"),
            query=merged.get("query"),
            start_line=int(merged.get("start_line", 1)),
            end_line=int(merged.get("end_line", 200)),
            max_matches=int(merged.get("max_matches", 30)),
            base_url=merged.get("base_url"),
            state_dir=kwargs.get("state_dir"),
            repo_root=kwargs.get("repo_root"),
        )


def self_inspect(
    scope: str = "all",
    *,
    base_url: str | None = None,
    state_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    path: str | None = None,
    query: str | None = None,
    start_line: int = 1,
    end_line: int = 200,
    max_matches: int = 30,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
) -> dict[str, Any]:
    """Convenience functional wrapper around :class:`SelfInspectTool`."""
    return SelfInspectTool(
        base_url=base_url,
        state_dir=state_dir,
        repo_root=repo_root,
        timeout_s=timeout_s,
    ).run(
        scope=scope,
        path=path,
        query=query,
        start_line=start_line,
        end_line=end_line,
        max_matches=max_matches,
    )


# ---------------------------------------------------------------------------
# Tool 2: SelfEnvEditTool (audited, atomic backup, fail-closed path safety)
# ---------------------------------------------------------------------------

class SelfEnvEditTool:
    """Audited, path-bounded self-environment configuration and file editor."""

    name = "self_edit_env"
    harness_name = "harness_self_edit_env"

    def __init__(
        self,
        *,
        state_dir: str | Path | None = None,
        repo_root: str | Path | None = None,
        base_url: str | None = None,
        actor: str = "helix_agent",
    ) -> None:
        self.repo_root = _resolve_repo_root(repo_root)
        self.state_dir = _resolve_state_dir(state_dir, repo_root=self.repo_root)
        self.base_url = base_url
        self.actor = str(actor or "helix_agent")[:80]

    @classmethod
    def schema(cls, *, use_harness_name: bool = True) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": cls.harness_name if use_harness_name else cls.name,
                "description": (
                    "Inspect and safely edit HELIX's own environment, settings, system prompt override, "
                    "and workspace files with atomic backup, strict LF normalization, fail-closed path "
                    "boundaries (repo_root + state_dir only), and audit logging in self_edits.jsonl."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": list(VALID_EDIT_ACTIONS),
                            "description": "Operation to perform.",
                        },
                        "name": {
                            "type": "string",
                            "description": "Setting name (or 'system_prompt_override') for read_config / update_setting.",
                        },
                        "value": {
                            "description": "New value for update_setting (bool/int/float/str).",
                        },
                        "path": {
                            "type": "string",
                            "description": "Repo-relative or state-relative file path for read_config / patch_file / write_file / run_check.",
                        },
                        "root": {
                            "type": "string",
                            "enum": ["auto", "repo", "state"],
                            "description": "Base root for relative paths (default: 'auto').",
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact text to replace in patch_file.",
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text in patch_file.",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace all occurrences of old_text in patch_file (default false).",
                        },
                        "content": {
                            "type": "string",
                            "description": "Full UTF-8 text content for write_file.",
                        },
                        "overwrite": {
                            "type": "boolean",
                            "description": "Allow overwriting an existing file in write_file (default true).",
                        },
                        "enforce_lf": {
                            "type": "boolean",
                            "description": "Normalize line endings to strict LF (default true).",
                        },
                        "check": {
                            "type": "string",
                            "enum": list(VALID_CHECK_KINDS),
                            "description": "Check kind for run_check (syntax|lf_hygiene|pytest|git_status|git_diff|health).",
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Start line for read_config file reads.",
                        },
                        "end_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "End line for read_config file reads.",
                        },
                    },
                    "required": ["action"],
                },
            },
        }

    def _backup_dir(self, state_p: Path) -> Path:
        return state_p / "self_edit_backups"

    def run(
        self,
        action: str,
        *,
        name: str | None = None,
        value: Any = None,
        path: str | None = None,
        root: str = "auto",
        old_text: str | None = None,
        new_text: str | None = None,
        replace_all: bool = False,
        content: str | None = None,
        overwrite: bool = True,
        enforce_lf: bool = True,
        check: str = "syntax",
        start_line: int = 1,
        end_line: int = 200,
        state_dir: str | Path | None = None,
        repo_root: str | Path | None = None,
        base_url: str | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        repo_p = _resolve_repo_root(repo_root) if repo_root is not None else self.repo_root
        state_p = _resolve_state_dir(state_dir, repo_root=repo_p) if state_dir is not None else self.state_dir
        who = str(actor or self.actor)[:80]
        eff_base = base_url if base_url is not None else self.base_url

        if act not in VALID_EDIT_ACTIONS:
            return {
                "ok": False,
                "error": f"unknown action {action!r}",
                "allowed_actions": list(VALID_EDIT_ACTIONS),
            }

        if act == "read_config":
            if path:
                try:
                    res = _safe_read_file_lines(
                        path,
                        repo_root=repo_p,
                        state_dir=state_p,
                        start_line=start_line,
                        end_line=end_line,
                    )
                    return {"action": "read_config", **res}
                except PermissionError as exc:
                    audit_p = _append_self_edit_audit(
                        state_p,
                        action=act,
                        actor=who,
                        ok=False,
                        refused=True,
                        target=str(path),
                        error=str(exc),
                    )
                    return {"ok": False, "action": act, "error": str(exc), "audit_log": audit_p}
            cfg = _read_safe_config_summary(state_p)
            if name:
                key = str(name).strip()
                if key == "system_prompt_override":
                    return {
                        "ok": True,
                        "action": "read_config",
                        "name": key,
                        "value": _read_prompt_override(state_p),
                        "path": str(state_p / "self_awareness" / "system_prompt_override.txt"),
                    }
                try:
                    from . import settings as settings_mod
                    rows = {r["name"]: r for r in settings_mod.list_settings(state_p)}
                    if key not in rows:
                        return {"ok": False, "action": act, "error": f"unknown setting {key!r}"}
                    return {"ok": True, "action": act, "setting": rows[key]}
                except Exception as exc:  # noqa: BLE001
                    return {"ok": False, "action": act, "error": str(exc)[:200]}
            return {"ok": True, "action": act, "config": cfg}

        if act == "update_setting":
            key = str(name or "").strip()
            if not key:
                return {"ok": False, "action": act, "error": "setting name is required"}
            if key == "system_prompt_override":
                text_val = "" if value is None else str(value)
                if len(text_val) > DEFAULT_PROMPT_OVERRIDE_MAX_CHARS:
                    return {
                        "ok": False,
                        "action": act,
                        "error": f"system_prompt_override exceeds {DEFAULT_PROMPT_OVERRIDE_MAX_CHARS} chars",
                    }
                override_path = state_p / "self_awareness" / "system_prompt_override.txt"
                sha_before = _sha256_bytes(override_path.read_bytes()) if override_path.is_file() else None
                backup_p = _atomic_backup_file(override_path, self._backup_dir(state_p))
                written = _atomic_write_text(override_path, text_val, enforce_lf=True)
                sha_after = _sha256_bytes(written)
                clear_self_awareness_cache()
                audit_p = _append_self_edit_audit(
                    state_p,
                    action=act,
                    actor=who,
                    ok=True,
                    target=str(override_path),
                    backup_path=str(backup_p) if backup_p else None,
                    sha256_before=sha_before,
                    sha256_after=sha_after,
                    summary=f"updated system_prompt_override ({len(written)} bytes)",
                )
                return {
                    "ok": True,
                    "action": act,
                    "name": key,
                    "path": str(override_path),
                    "bytes_written": len(written),
                    "backup_path": str(backup_p) if backup_p else None,
                    "audit_log": audit_p,
                    "sha256_before": sha_before,
                    "sha256_after": sha_after,
                }

            if _is_security_sensitive_setting(key):
                err = f"setting {key!r} is operator-only / security-sensitive and cannot be mutated via self_edit_env"
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, refused=True, target=key, error=err,
                )
                return {"ok": False, "action": act, "error": err, "audit_log": audit_p}

            settings_file = state_p / "settings.json"
            sha_before = _sha256_bytes(settings_file.read_bytes()) if settings_file.is_file() else None
            backup_p = _atomic_backup_file(settings_file, self._backup_dir(state_p))
            try:
                from . import settings as settings_mod
                updated = settings_mod.set(key, value, state_p, actor=who)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:240]
                audit_p = _append_self_edit_audit(
                    state_p,
                    action=act,
                    actor=who,
                    ok=False,
                    refused=True,
                    target=key,
                    backup_path=str(backup_p) if backup_p else None,
                    sha256_before=sha_before,
                    error=err,
                )
                return {"ok": False, "action": act, "error": err, "audit_log": audit_p}

            sha_after = _sha256_bytes(settings_file.read_bytes()) if settings_file.is_file() else None
            clear_self_awareness_cache()
            audit_p = _append_self_edit_audit(
                state_p,
                action=act,
                actor=who,
                ok=True,
                target=f"setting:{key}",
                backup_path=str(backup_p) if backup_p else None,
                sha256_before=sha_before,
                sha256_after=sha_after,
                summary=f"updated setting {key}={updated.get('value')!r}",
            )
            return {
                "ok": True,
                "action": act,
                "setting": updated,
                "backup_path": str(backup_p) if backup_p else None,
                "audit_log": audit_p,
                "sha256_before": sha_before,
                "sha256_after": sha_after,
            }

        if act == "patch_file":
            if not path:
                return {"ok": False, "action": act, "error": "path is required"}
            if not isinstance(old_text, str) or old_text == "":
                return {"ok": False, "action": act, "error": "old_text must be a non-empty string"}
            if not isinstance(new_text, str):
                return {"ok": False, "action": act, "error": "new_text must be a string"}
            try:
                target = _resolve_allowed_path(
                    path,
                    repo_root=repo_p,
                    state_dir=state_p,
                    root=root,
                    for_write=True,
                )
            except PermissionError as exc:
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, refused=True, target=str(path), error=str(exc),
                )
                return {"ok": False, "action": act, "error": str(exc), "audit_log": audit_p}

            if not target.is_file():
                err = f"target file does not exist: {path!r}"
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, target=str(target), error=err,
                )
                return {"ok": False, "action": act, "error": err, "audit_log": audit_p}

            raw_bytes = target.read_bytes()
            if len(raw_bytes) > DEFAULT_MAX_FILE_BYTES:
                err = f"file exceeds patch size limit ({len(raw_bytes)} > {DEFAULT_MAX_FILE_BYTES} bytes)"
                return {"ok": False, "action": act, "error": err}
            try:
                original_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return {"ok": False, "action": act, "error": "target file is not valid UTF-8 text"}

            src_text = original_text.replace("\r\n", "\n").replace("\r", "\n") if enforce_lf else original_text
            old_norm = old_text.replace("\r\n", "\n").replace("\r", "\n") if enforce_lf else old_text
            new_norm = new_text.replace("\r\n", "\n").replace("\r", "\n") if enforce_lf else new_text

            occurrences = src_text.count(old_norm)
            if occurrences == 0:
                err = "old_text not found in target file"
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, target=str(target), error=err,
                )
                return {"ok": False, "action": act, "error": err, "audit_log": audit_p}
            if occurrences > 1 and not replace_all:
                err = f"old_text matched {occurrences} locations; provide more context or pass replace_all=True"
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, target=str(target), error=err,
                )
                return {"ok": False, "action": act, "error": err, "occurrences": occurrences, "audit_log": audit_p}

            patched_text = src_text.replace(old_norm, new_norm) if replace_all else src_text.replace(old_norm, new_norm, 1)
            replacements = occurrences if replace_all else 1
            sha_before = _sha256_bytes(raw_bytes)
            backup_p = _atomic_backup_file(target, self._backup_dir(state_p))
            written = _atomic_write_text(target, patched_text, enforce_lf=enforce_lf)
            sha_after = _sha256_bytes(written)
            clear_self_awareness_cache()

            diff_lines = list(
                difflib.unified_diff(
                    src_text.splitlines(),
                    patched_text.splitlines(),
                    fromfile=f"a/{target.name}",
                    tofile=f"b/{target.name}",
                    lineterm="",
                )
            )
            diff_preview = "\n".join(diff_lines[:120])
            audit_p = _append_self_edit_audit(
                state_p,
                action=act,
                actor=who,
                ok=True,
                target=str(target),
                backup_path=str(backup_p) if backup_p else None,
                sha256_before=sha_before,
                sha256_after=sha_after,
                summary=f"patched {target.name} ({replacements} replacement(s), {len(written)} bytes)",
            )
            return {
                "ok": True,
                "action": act,
                "path": str(target),
                "replacements": replacements,
                "bytes_written": len(written),
                "backup_path": str(backup_p) if backup_p else None,
                "audit_log": audit_p,
                "sha256_before": sha_before,
                "sha256_after": sha_after,
                "diff": diff_preview,
            }

        if act == "write_file":
            if not path:
                return {"ok": False, "action": act, "error": "path is required"}
            if not isinstance(content, str):
                return {"ok": False, "action": act, "error": "content must be a string"}
            if len(content.encode("utf-8")) > DEFAULT_MAX_FILE_BYTES:
                return {
                    "ok": False,
                    "action": act,
                    "error": f"content exceeds write size limit ({DEFAULT_MAX_FILE_BYTES} bytes)",
                }
            try:
                target = _resolve_allowed_path(
                    path,
                    repo_root=repo_p,
                    state_dir=state_p,
                    root=root,
                    for_write=True,
                )
            except PermissionError as exc:
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, refused=True, target=str(path), error=str(exc),
                )
                return {"ok": False, "action": act, "error": str(exc), "audit_log": audit_p}

            existed = target.is_file()
            if existed and not overwrite:
                err = f"file already exists and overwrite=False: {path!r}"
                audit_p = _append_self_edit_audit(
                    state_p, action=act, actor=who, ok=False, refused=True, target=str(target), error=err,
                )
                return {"ok": False, "action": act, "error": err, "audit_log": audit_p}

            sha_before = _sha256_bytes(target.read_bytes()) if existed else None
            backup_p = _atomic_backup_file(target, self._backup_dir(state_p)) if existed else None
            written = _atomic_write_text(target, content, enforce_lf=enforce_lf)
            sha_after = _sha256_bytes(written)
            clear_self_awareness_cache()
            audit_p = _append_self_edit_audit(
                state_p,
                action=act,
                actor=who,
                ok=True,
                target=str(target),
                backup_path=str(backup_p) if backup_p else None,
                sha256_before=sha_before,
                sha256_after=sha_after,
                summary=f"wrote {target.name} ({len(written)} bytes, existed={existed})",
            )
            return {
                "ok": True,
                "action": act,
                "path": str(target),
                "existed": existed,
                "bytes_written": len(written),
                "backup_path": str(backup_p) if backup_p else None,
                "audit_log": audit_p,
                "sha256_before": sha_before,
                "sha256_after": sha_after,
            }

        # action == "run_check"
        chk = str(check or "syntax").strip().lower()
        if chk not in VALID_CHECK_KINDS:
            return {
                "ok": False,
                "action": act,
                "error": f"unknown check kind {check!r}",
                "allowed_checks": list(VALID_CHECK_KINDS),
            }
        return self._run_check(chk, path=path, root=root, repo_p=repo_p, state_p=state_p, base_url=eff_base, actor=who)

    def _run_check(
        self,
        chk: str,
        *,
        path: str | None,
        root: str,
        repo_p: Path,
        state_p: Path,
        base_url: str | None,
        actor: str,
    ) -> dict[str, Any]:
        if chk == "health":
            probe = probe_live_health(base_url, timeout_s=DEFAULT_HEALTH_TIMEOUT_S)
            facts = _parse_health_facts(probe, state_dir=state_p)
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=bool(facts["live"]),
                target=str(facts.get("health_url") or ""), summary=f"health check live={facts['live']}",
            )
            return {"ok": True, "action": "run_check", "check": chk, "health": facts, "audit_log": audit_p}

        if chk in ("git_status", "git_diff"):
            cmd = ["git", "status", "--short"] if chk == "git_status" else ["git", "diff", "--stat"]
            try:
                proc = subprocess.run(cmd, cwd=str(repo_p), capture_output=True, text=True, timeout=10, check=False)
                res = {
                    "ok": proc.returncode == 0,
                    "action": "run_check",
                    "check": chk,
                    "returncode": proc.returncode,
                    "stdout": proc.stdout[:8000],
                    "stderr": proc.stderr[:2000],
                }
            except (OSError, subprocess.SubprocessError) as exc:
                res = {"ok": False, "action": "run_check", "check": chk, "error": str(exc)[:200]}
            res["audit_log"] = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=bool(res["ok"]),
                target=str(repo_p), summary=f"run_check:{chk}",
            )
            return res

        if not path:
            return {"ok": False, "action": "run_check", "check": chk, "error": f"path is required for check={chk!r}"}

        try:
            target = _resolve_allowed_path(path, repo_root=repo_p, state_dir=state_p, root=root, for_write=False)
        except PermissionError as exc:
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=False, refused=True, target=str(path), error=str(exc),
            )
            return {"ok": False, "action": "run_check", "check": chk, "error": str(exc), "audit_log": audit_p}

        if not target.is_file():
            return {"ok": False, "action": "run_check", "check": chk, "error": f"file not found: {path!r}"}

        if chk == "lf_hygiene":
            raw = target.read_bytes()
            cr_count = raw.count(b"\r")
            try:
                raw.decode("utf-8")
                utf8_ok = True
            except UnicodeDecodeError:
                utf8_ok = False
            passed = cr_count == 0 and utf8_ok
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=passed,
                target=str(target), summary=f"lf_hygiene cr={cr_count} utf8={utf8_ok}",
            )
            return {
                "ok": passed,
                "action": "run_check",
                "check": chk,
                "path": str(target),
                "cr_bytes": cr_count,
                "utf8_valid": utf8_ok,
                "audit_log": audit_p,
                **({} if passed else {"error": f"hygiene check failed (cr_bytes={cr_count}, utf8_valid={utf8_ok})"}),
            }

        if chk == "syntax":
            raw = target.read_bytes()
            cr_count = raw.count(b"\r")
            try:
                text = raw.decode("utf-8")
                ast.parse(text, filename=str(target))
            except (UnicodeDecodeError, SyntaxError) as exc:
                audit_p = _append_self_edit_audit(
                    state_p, action="run_check", actor=actor, ok=False, target=str(target), error=str(exc)[:240],
                )
                return {
                    "ok": False,
                    "action": "run_check",
                    "check": chk,
                    "path": str(target),
                    "error": str(exc)[:240],
                    "audit_log": audit_p,
                }
            # Check for unregistered env tokens when inspecting package code.
            unregistered: list[str] = []
            try:
                from . import settings as settings_mod
                registered = {e["env"] for e in settings_mod.REGISTRY}
                token_re = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
                found = sorted(set(token_re.findall(text)))
                if target.name != "settings.py":
                    unregistered = [tok for tok in found if tok not in registered]
            except Exception:  # noqa: BLE001
                pass
            passed = cr_count == 0 and not unregistered
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=passed,
                target=str(target), summary=f"syntax ok cr={cr_count} unregistered={len(unregistered)}",
            )
            out: dict[str, Any] = {
                "ok": passed,
                "action": "run_check",
                "check": chk,
                "path": str(target),
                "ast_valid": True,
                "cr_bytes": cr_count,
                "unregistered_tokens": unregistered,
                "audit_log": audit_p,
            }
            if not passed:
                out["error"] = f"hygiene issues: cr_bytes={cr_count}, unregistered_tokens={unregistered}"
            return out

        # chk == "pytest"
        tests_root = (repo_p / "tests").resolve()
        if not _is_within_root(target, tests_root) or target.suffix.lower() != ".py":
            err = "pytest check is restricted to .py test files under repo_root/tests"
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=False, refused=True, target=str(target), error=err,
            )
            return {"ok": False, "action": "run_check", "check": chk, "error": err, "audit_log": audit_p}

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", str(target)],
                cwd=str(repo_p),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            passed = proc.returncode == 0
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=passed,
                target=str(target), summary=f"pytest rc={proc.returncode}",
            )
            out = {
                "ok": passed,
                "action": "run_check",
                "check": chk,
                "path": str(target),
                "returncode": proc.returncode,
                "stdout": proc.stdout[:6000],
                "stderr": proc.stderr[:2000],
                "audit_log": audit_p,
            }
            if not passed:
                out["error"] = f"pytest exited with code {proc.returncode}"
            return out
        except (OSError, subprocess.SubprocessError) as exc:
            audit_p = _append_self_edit_audit(
                state_p, action="run_check", actor=actor, ok=False, target=str(target), error=str(exc)[:200],
            )
            return {"ok": False, "action": "run_check", "check": chk, "error": str(exc)[:200], "audit_log": audit_p}

    def __call__(self, arguments: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        # Never allow untrusted tool-call arguments to override repo_root or state_dir boundaries.
        merged = dict(arguments) if isinstance(arguments, dict) else {}
        merged.pop("repo_root", None)
        merged.pop("state_dir", None)
        merged.pop("actor", None)
        merged.update(kwargs)
        return self.run(
            action=str(merged.get("action", "")),
            name=merged.get("name"),
            value=merged.get("value"),
            path=merged.get("path"),
            root=str(merged.get("root", "auto")),
            old_text=merged.get("old_text"),
            new_text=merged.get("new_text"),
            replace_all=bool(merged.get("replace_all", False)),
            content=merged.get("content"),
            overwrite=bool(merged.get("overwrite", True)),
            enforce_lf=bool(merged.get("enforce_lf", True)),
            check=str(merged.get("check", "syntax")),
            start_line=int(merged.get("start_line", 1)),
            end_line=int(merged.get("end_line", 200)),
            state_dir=kwargs.get("state_dir"),
            repo_root=kwargs.get("repo_root"),
            base_url=merged.get("base_url"),
            actor=kwargs.get("actor"),
        )


def self_edit_env(
    action: str,
    *,
    state_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    base_url: str | None = None,
    actor: str = "helix_agent",
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience functional wrapper around :class:`SelfEnvEditTool`."""
    return SelfEnvEditTool(
        state_dir=state_dir,
        repo_root=repo_root,
        base_url=base_url,
        actor=actor,
    ).run(action=action, **kwargs)


__all__ = [
    "DEFAULT_CACHE_TTL_S",
    "DEFAULT_HEALTH_TIMEOUT_S",
    "DEFAULT_KV_ENGINE",
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_MODEL_COMPRESSION",
    "DEFAULT_MODEL_LABEL",
    "DEFAULT_OMNI_MODALITIES",
    "SelfEnvEditTool",
    "SelfInspectTool",
    "VALID_CHECK_KINDS",
    "VALID_EDIT_ACTIONS",
    "VALID_INSPECT_SCOPES",
    "build_live_self_awareness_context",
    "clear_self_awareness_cache",
    "collect_hardware_summary",
    "collect_live_self_awareness_manifest",
    "collect_omni_capability_routing",
    "default_repo_root",
    "probe_live_health",
    "self_edit_env",
    "self_inspect",
    "summarize_breakthroughs",
    "summarize_codebase",
]
