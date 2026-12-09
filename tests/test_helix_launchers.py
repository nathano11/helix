"""Tests for Wave 11E 1-click HELIX launchers (RTX 5090, DGX Spark, NVIDIA Sync).

CPU-only, zero-GPU, zero-network: validates PowerShell AST syntax, -DryRun JSON
contracts, bash script syntax/dry-run, NVIDIA Sync docs, strict LF line endings,
and zero unregistered HELIX_* tokens.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from qwen_learning import settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_5090_PS1 = REPO_ROOT / "scripts" / "launch_helix_5090.ps1"
LAUNCH_SPARK_PS1 = REPO_ROOT / "scripts" / "launch_helix_spark.ps1"
NVIDIA_SYNC_SH = REPO_ROOT / "scripts" / "nvidia_sync_helix.sh"
NVIDIA_SYNC_DOC = REPO_ROOT / "docs" / "NVIDIA_SYNC_APP.md"
SELF_TEST_FILE = Path(__file__).resolve()

ALL_DELIVERABLES = (
    LAUNCH_5090_PS1,
    LAUNCH_SPARK_PS1,
    NVIDIA_SYNC_SH,
    NVIDIA_SYNC_DOC,
    SELF_TEST_FILE,
)

ENV_SWITCH_RE = re.compile(r"HELIX_[A-Z0-9_]+")
EXPECTED_BLACKWELL_PY = r"C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe"
EXPECTED_NVSYNC_KEY = r"C:\Users\natha\AppData\Local\NVIDIA Corporation\Sync\config\nvsync.key"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _powershell_exe() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def _find_working_bash() -> str | None:
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
    ]
    which_bash = shutil.which("bash")
    if which_bash and "system32" not in which_bash.lower():
        candidates.insert(0, which_bash)
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return None


def test_deliverables_exist_and_use_strict_lf() -> None:
    for path in ALL_DELIVERABLES:
        assert path.is_file(), f"Missing deliverable: {path}"
        raw = path.read_bytes()
        assert b"\r" not in raw, f"{path.relative_to(REPO_ROOT)} contains CR (\\r); must be strict LF"
        assert raw.endswith(b"\n"), f"{path.relative_to(REPO_ROOT)} must end with LF (\\n)"


def test_zero_unregistered_helix_tokens_across_all_deliverables() -> None:
    registered = {entry["env"] for entry in settings.REGISTRY}
    unregistered: dict[str, list[str]] = {}
    for path in ALL_DELIVERABLES:
        text = path.read_text(encoding="utf-8")
        for token in ENV_SWITCH_RE.findall(text):
            if token not in registered:
                unregistered.setdefault(token, []).append(str(path.relative_to(REPO_ROOT)))
    assert unregistered == {}, f"Unregistered HELIX_* tokens found: {unregistered}"


@pytest.mark.skipif(sys.platform != "win32" and _powershell_exe() is None, reason="PowerShell unavailable")
def test_powershell_scripts_parse_with_zero_syntax_errors() -> None:
    ps = _powershell_exe()
    assert ps is not None, "PowerShell executable not found"
    for script in (LAUNCH_5090_PS1, LAUNCH_SPARK_PS1):
        cmd = (
            "$errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errors); "
            "if ($errors -and $errors.Count -gt 0) { "
            "  $errors | ForEach-Object { Write-Error $_.Message }; exit 1 "
            "}"
        )
        res = subprocess.run(
            [ps, "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            env=_cpu_env(),
            timeout=30,
        )
        assert res.returncode == 0, f"PowerShell syntax error in {script.name}:\n{res.stderr}\n{res.stdout}"


@pytest.mark.skipif(sys.platform != "win32" and _powershell_exe() is None, reason="PowerShell unavailable")
def test_launch_helix_5090_dry_run_default_and_custom_flags() -> None:
    ps = _powershell_exe()
    assert ps is not None

    # Default -DryRun (kv_tier == "10b")
    res = subprocess.run(
        [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCH_5090_PS1), "-DryRun"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    payload = json.loads(res.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["launcher"] == "launch_helix_5090"
    assert payload["python_exe"] == EXPECTED_BLACKWELL_PY
    assert payload["model_server"]["url"] == "http://127.0.0.1:8000"
    assert payload["model_server"]["health_url"] == "http://127.0.0.1:8000/health"
    assert payload["model_server"]["kv_mode"] == "fractal100m"
    assert payload["model_server"]["kv_tier"] == "10b"
    args_default = [str(a) for a in payload["model_server"]["args"]]
    assert any("serve_compressed_5090.py" in a for a in args_default)
    assert "--kv-tier" in args_default
    assert args_default[args_default.index("--kv-tier") + 1] == "10b"
    assert payload["ui_server"]["module"] == "qwen_learning"
    assert payload["ui_server"]["url"] == "http://127.0.0.1:8094/"
    assert payload["ui_server"]["health_url"] == "http://127.0.0.1:8094/health"
    assert payload["open_browser"] is True

    # Explicit -KvTier 1b -DryRun
    res_1b = subprocess.run(
        [
            ps,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCH_5090_PS1),
            "-KvTier",
            "1b",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res_1b.returncode == 0, f"stdout:\n{res_1b.stdout}\nstderr:\n{res_1b.stderr}"
    payload_1b = json.loads(res_1b.stdout)
    assert payload_1b["model_server"]["kv_mode"] == "fractal100m"
    assert payload_1b["model_server"]["kv_tier"] == "1b"
    args_1b = [str(a) for a in payload_1b["model_server"]["args"]]
    assert "--kv-tier" in args_1b
    assert args_1b[args_1b.index("--kv-tier") + 1] == "1b"

    # Custom flags -DryRun (including -KvMode e8kv and -KvTier 100m)
    res2 = subprocess.run(
        [
            ps,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCH_5090_PS1),
            "-ModelPort",
            "8010",
            "-UiPort",
            "8099",
            "-KvMode",
            "e8kv",
            "-KvTier",
            "100m",
            "-Device",
            "cpu",
            "-AdaptiveRouter",
            "-NoBrowser",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res2.returncode == 0, f"stdout:\n{res2.stdout}\nstderr:\n{res2.stderr}"
    payload2 = json.loads(res2.stdout)
    assert payload2["model_server"]["url"] == "http://127.0.0.1:8010"
    assert payload2["model_server"]["kv_mode"] == "e8kv"
    assert payload2["model_server"]["kv_tier"] == "100m"
    assert payload2["model_server"]["device"] == "cpu"
    args_custom = [str(a) for a in payload2["model_server"]["args"]]
    assert "--kv-tier" in args_custom
    assert args_custom[args_custom.index("--kv-tier") + 1] == "100m"
    assert "--adaptive-router" in args_custom
    assert payload2["ui_server"]["url"] == "http://127.0.0.1:8099/"
    assert payload2["open_browser"] is False

    # Invalid -KvTier must be rejected by ValidateSet("10b", "1b", "100m")
    res_bad = subprocess.run(
        [
            ps,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCH_5090_PS1),
            "-KvTier",
            "100b",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res_bad.returncode != 0, f"Expected invalid -KvTier to fail, got rc=0 stdout={res_bad.stdout!r}"


@pytest.mark.skipif(sys.platform != "win32" and _powershell_exe() is None, reason="PowerShell unavailable")
def test_launch_helix_spark_dry_run_default_and_fallback_ip() -> None:
    ps = _powershell_exe()
    assert ps is not None

    # Default -DryRun (nathanPC)
    res = subprocess.run(
        [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LAUNCH_SPARK_PS1), "-DryRun"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    payload = json.loads(res.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["launcher"] == "launch_helix_spark"
    assert payload["ssh_host"] == "nathanPC"
    assert payload["fallback_ip"] == "192.168.68.63"
    assert payload["target"] == "nathanPC"
    assert payload["key_path"] == EXPECTED_NVSYNC_KEY
    assert payload["local_port"] == 8094
    assert payload["remote_port"] == 8094
    assert payload["forward_spec"] == "127.0.0.1:8094:127.0.0.1:8094"
    assert payload["local_url"] == "http://127.0.0.1:8094/"
    assert "127.0.0.1:8094:127.0.0.1:8094" in payload["tunnel_args"]
    assert "nvidia_sync_helix.sh" in payload["remote_ensure_cmd"]
    assert "--ensure-only" in payload["remote_ensure_cmd"]
    assert payload["open_browser"] is True

    # Fallback IP + custom local port + -NoBrowser
    res2 = subprocess.run(
        [
            ps,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(LAUNCH_SPARK_PS1),
            "-UseFallbackIp",
            "-LocalPort",
            "18094",
            "-NoBrowser",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=30,
    )
    assert res2.returncode == 0, f"stdout:\n{res2.stdout}\nstderr:\n{res2.stderr}"
    payload2 = json.loads(res2.stdout)
    assert payload2["target"] == "nollspark@192.168.68.63"
    assert payload2["forward_spec"] == "127.0.0.1:18094:127.0.0.1:8094"
    assert payload2["local_url"] == "http://127.0.0.1:18094/"
    assert payload2["open_browser"] is False


def test_nvidia_sync_helix_shell_script_structure_and_optional_bash_dry_run() -> None:
    text = NVIDIA_SYNC_SH.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "--dry-run" in text
    assert "--ensure-only" in text
    assert "helix.service" in text
    assert "qwen_learning" in text
    assert "8094" in text

    bash_exe = _find_working_bash()
    if bash_exe is None:
        return

    # Syntax check
    syn = subprocess.run(
        [bash_exe, "-n", str(NVIDIA_SYNC_SH)],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=20,
    )
    assert syn.returncode == 0, f"bash -n failed:\n{syn.stderr}\n{syn.stdout}"

    # Dry-run execution check
    dry = subprocess.run(
        [bash_exe, str(NVIDIA_SYNC_SH), "--dry-run", "--port", "8094", "--ensure-only"],
        capture_output=True,
        text=True,
        env=_cpu_env(),
        timeout=20,
    )
    assert dry.returncode == 0, f"bash --dry-run failed:\n{dry.stderr}\n{dry.stdout}"
    data = json.loads(dry.stdout)
    assert data["mode"] == "dry_run"
    assert data["launcher"] == "nvidia_sync_helix"
    assert data["ui_port"] == 8094
    assert data["ensure_only"] == 1
    assert data["health_url"] == "http://127.0.0.1:8094/health"


def test_nvidia_sync_app_doc_covers_complete_recipe() -> None:
    doc = NVIDIA_SYNC_DOC.read_text(encoding="utf-8")
    required_fragments = (
        "NVIDIA Sync Custom Application",
        "nathanPC",
        "192.168.68.63",
        "nvsync.key",
        "8094",
        "scripts/nvidia_sync_helix.sh",
        "scripts/launch_helix_spark.ps1",
        "scripts/launch_helix_5090.ps1",
        "serve_compressed_5090.py",
        "http://localhost:8094/",
    )
    for frag in required_fragments:
        assert frag in doc, f"docs/NVIDIA_SYNC_APP.md missing required detail: {frag!r}"
