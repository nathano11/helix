"""Static contract tests for the operator shell lifecycle and Spark deploy glue.

These files run with bash on the Spark; Windows has no usable bash interpreter
in this environment, so the syntax check is skipped here and runs where bash
exists. The rest are exact textual contracts, not behavior claims.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIFECYCLE = ROOT / "scripts" / "adapter_lifecycle.sh"
APPLY = ROOT / "scripts" / "apply_activated_lora.sh"
SERVE = ROOT / "deploy" / "serve-1m-vision.sh"
LLAMA_UNIT = ROOT / "deploy" / "llama.service"
WORKER_UNIT = ROOT / "deploy" / "helix-worker@.service"
SUDOERS = ROOT / "deploy" / "helix-sudoers"
DEPLOY = ROOT / "scripts" / "spark_deploy.sh"


def _text(path):
    return Path(path).read_text(encoding="utf-8")


def _assert_lf(path):
    raw = Path(path).read_bytes()
    assert b"\r" not in raw, f"{path} must use LF line endings on the Spark"
    assert raw.endswith(b"\n")


def test_shell_and_unit_files_are_lf():
    for path in (LIFECYCLE, APPLY, SERVE, LLAMA_UNIT, WORKER_UNIT, SUDOERS, DEPLOY):
        _assert_lf(path)


def test_lifecycle_commands_and_gate_contract():
    text = _text(LIFECYCLE)
    for command in ("convert", "stage", "evaluate", "activate", "rollback",
                    "unstage", "apply", "status"):
        assert command + ")" in text or '"' + command + '"' in text
    assert "candidate_for_staged_retest" in text
    assert "mark-activated" in text and "mark-rolledback" in text
    assert "--full-scale" in text
    # staging writes the preload file and requires the staged serve script
    assert "preload-lora.txt" in text
    assert "--lora-scaled" in text
    # instant apply/rollback through llama.cpp's registry, not a restart
    assert "/lora-adapters" in text
    assert 'post_scale "$activate_scale"' in text and 'post_scale 0.0' in text
    assert "selected_scale" in text  # activation applies the measured scale
    # no automatic activation: the gate status must be checked before activation
    assert "activation refused" in text


def test_apply_activated_lora_is_best_effort():
    text = _text(APPLY)
    assert "adapter status" in text
    assert "/lora-adapters" in text
    # re-applies the recorded activation scale, never a hardcoded one
    assert 'a.get("scale")' in text
    # a failed server/registry must never fail the model unit
    assert "exit 0" in text


def test_serve_script_stages_at_scale_zero():
    text = _text(SERVE)
    assert "preload-lora.txt" in text
    assert "--lora-scaled" in text and ":0.0" in text
    assert "active-lora.txt" not in text
    # missing/unsafe preload file must fall back to the base model, not crash
    assert "missing file" in text and "serving base model" in text


def test_llama_unit_reapplies_activation_after_restart():
    text = _text(LLAMA_UNIT)
    lines = [line for line in text.splitlines() if line.startswith("ExecStartPost=")]
    assert len(lines) == 1
    assert lines[0].startswith("ExecStartPost=-")  # a failure never fails the unit
    assert "apply_activated_lora.sh" in lines[0]


def test_worker_template_and_sudoers_are_wired():
    unit = _text(WORKER_UNIT)
    assert "--instance %i" in unit
    # system-unit %h is /root, not the service user's home; literal paths only.
    assert "--state /home/nollspark/helix-state" in unit
    assert "WorkingDirectory=/home/nollspark/helix" in unit
    assert "Restart=always" in unit
    assert "User=nollspark" in unit
    sudoers = _text(SUDOERS)
    assert "helix-worker@*" in sudoers
    deploy = _text(DEPLOY)
    assert 'install_unit "$ROOT/deploy/helix-worker@.service"' in deploy
    assert "company_reconcile.py" in deploy


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32",
                    reason="bash -n is checked on the Spark (POSIX) where these scripts run")
def test_shell_scripts_parse():
    bash = shutil.which("bash")
    for path in (LIFECYCLE, APPLY, SERVE, DEPLOY):
        result = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
