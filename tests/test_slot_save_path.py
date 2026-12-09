"""Contract and behavioral tests for opt-in NVMe KV-cache --slot-save-path in deploy/serve-1m-vision.sh."""
from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "deploy" / "serve-1m-vision.sh"


def _bash_available() -> str | None:
    bash = shutil.which("bash")
    if not bash:
        return None
    try:
        probe = subprocess.run(
            [bash, "-c", "printf ok"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return bash if probe.returncode == 0 and probe.stdout == "ok" else None
    except Exception:
        return None


_BASH = _bash_available()


def _run_serve_in_sandbox(
    *,
    env_vars: dict[str, str] | None = None,
    cli_args: list[str] | None = None,
    setup_sh: str = "",
    slot_file_content: str | None = None,
) -> dict[str, Any]:
    """Execute the real deploy/serve-1m-vision.sh in an isolated POSIX temp HOME with a stub llama-server."""
    assert _BASH is not None
    script_text = SERVE.read_text(encoding="utf-8")
    env_exports = []
    for k, v in (env_vars or {}).items():
        # Safe single-quote shell escaping
        sq = "'" + v.replace("'", "'\"'\"'") + "'"
        env_exports.append(f"export {k}={sq}")
    cli_escaped = " ".join("'" + a.replace("'", "'\"'\"'") + "'" for a in (cli_args or []))

    slot_file_setup = ""
    if slot_file_content is not None:
        sq_body = "'" + slot_file_content.replace("'", "'\"'\"'") + "'"
        slot_file_setup = f"printf %s {sq_body} > \"$TEST_HOME/qwen4-spark/slot-save-path.txt\"\n"

    harness = f"""set -euo pipefail
TEST_HOME=$(mktemp -d /tmp/helix-slot-test-XXXXXX)
cleanup() {{ rm -rf "$TEST_HOME"; }}
trap cleanup EXIT
mkdir -p "$TEST_HOME/qwen4-spark/build/bin"
cat > "$TEST_HOME/qwen4-spark/build/bin/llama-server" <<'STUB'
#!/usr/bin/env bash
printf '__ARGV_START__\\n'
for a in "$@"; do
  printf '%s\\n' "$a"
done
printf '__ARGV_END__\\n'
printf '__ENV_RAW_SLOT__=%s\\n' "${{LLAMA_ARG_SLOT_SAVE_PATH:-}}"
STUB
chmod +x "$TEST_HOME/qwen4-spark/build/bin/llama-server"
cat > "$TEST_HOME/serve-1m-vision.sh" <<'SERVE_EOF'
{script_text}
SERVE_EOF
chmod +x "$TEST_HOME/serve-1m-vision.sh"
export HOME="$TEST_HOME"
unset LLAMA_SERVE_PROFILE LLAMA_SLOT_SAVE_PATH LLAMA_ARG_SLOT_SAVE_PATH LLAMA_SLOT_PROMPT_SIMILARITY
{slot_file_setup}{setup_sh}{chr(10).join(env_exports)}
bash "$TEST_HOME/serve-1m-vision.sh" {cli_escaped}
"""
    proc = subprocess.run(
        [_BASH, "-s"],
        input=harness.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
        timeout=20,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"serve wrapper exited {proc.returncode}:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"

    lines = stdout.splitlines()
    start_idx = lines.index("__ARGV_START__")
    end_idx = lines.index("__ARGV_END__")
    argv = lines[start_idx + 1 : end_idx]
    raw_env_val = ""
    for line in lines[end_idx + 1 :]:
        if line.startswith("__ENV_RAW_SLOT__="):
            raw_env_val = line.split("=", 1)[1]
    return {
        "argv": argv,
        "stderr": stderr,
        "stdout": stdout,
        "raw_env_slot": raw_env_val,
    }


def test_serve_script_static_hygiene_and_defaults():
    """Verify strict LF, bash -n syntax, default 1m_1slot_q8 untouched, and zero unregistered tokens."""
    raw = SERVE.read_bytes()
    assert b"\r" not in raw, "deploy/serve-1m-vision.sh must use strict LF endings"
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")

    # Default serving profile remains 1m_1slot_q8
    assert "PROFILE=${PROFILE:-1m_1slot_q8}" in text
    assert "LLAMA_SLOT_SAVE_PATH" in text
    assert "slot-save-path.txt" in text
    assert "--slot-save-path" in text
    assert "chmod 700" in text
    assert "unset LLAMA_ARG_SLOT_SAVE_PATH" in text

    # Zero HELIX_* tokens introduced in serve-1m-vision.sh (keeps test_settings.py 100% green)
    assert re.findall(r"HELIX_[A-Z0-9_]+", text) == []

    if _BASH is not None:
        proc = subprocess.run(
            [_BASH, "-n"],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")


@pytest.mark.skipif(_BASH is None, reason="No POSIX bash interpreter available")
def test_default_launch_omits_slot_save_path_and_keeps_1m_1slot_q8():
    res = _run_serve_in_sandbox()
    argv = res["argv"]
    assert "--slot-save-path" not in argv
    assert "--slot-prompt-similarity" not in argv
    assert argv[argv.index("-c") + 1] == "1048576"
    assert argv[argv.index("-np") + 1] == "1"
    assert argv[argv.index("-ctk") + 1] == "q8_0"
    assert argv[argv.index("-ctv") + 1] == "q8_0"
    assert "slot_save=disabled" in res["stderr"]


@pytest.mark.skipif(_BASH is None, reason="No POSIX bash interpreter available")
def test_env_var_creates_0700_dir_and_passes_slot_save_path():
    setup = """SLOT_DIR="$TEST_HOME/kv-slots-env" """
    # Use a fixed subdir inside TEST_HOME via setup + eval in wrapper by exporting after TEST_HOME exists
    assert _BASH is not None
    script_text = SERVE.read_text(encoding="utf-8")
    harness = f"""set -euo pipefail
TEST_HOME=$(mktemp -d /tmp/helix-slot-env-XXXXXX)
cleanup() {{ rm -rf "$TEST_HOME"; }}
trap cleanup EXIT
mkdir -p "$TEST_HOME/qwen4-spark/build/bin"
cat > "$TEST_HOME/qwen4-spark/build/bin/llama-server" <<'STUB'
#!/usr/bin/env bash
printf '%s\\n' "$@"
STUB
chmod +x "$TEST_HOME/qwen4-spark/build/bin/llama-server"
cat > "$TEST_HOME/serve-1m-vision.sh" <<'SERVE_EOF'
{script_text}
SERVE_EOF
export HOME="$TEST_HOME"
export LLAMA_SLOT_SAVE_PATH="$TEST_HOME/kv-slots-env/"
export LLAMA_SLOT_PROMPT_SIMILARITY="0.25"
unset LLAMA_SERVE_PROFILE LLAMA_ARG_SLOT_SAVE_PATH
OUT=$(bash "$TEST_HOME/serve-1m-vision.sh")
MODE=$(stat -c '%a' "$TEST_HOME/kv-slots-env")
printf 'MODE=%s\\n' "$MODE"
printf 'EXPECTED=%s\\n' "$TEST_HOME/kv-slots-env"
printf '%s\\n' "$OUT"
"""
    proc = subprocess.run(
        [_BASH, "-s"],
        input=harness.replace("\r\n", "\n").encode("utf-8"),
        capture_output=True,
        timeout=20,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, stderr
    lines = stdout.splitlines()
    assert lines[0] == "MODE=700", f"KV cache dir must be mode 0700, got {lines[0]}"
    expected_dir = lines[1].split("=", 1)[1]
    argv = lines[2:]
    assert argv[argv.index("--slot-save-path") + 1] == expected_dir
    assert argv[argv.index("--slot-prompt-similarity") + 1] == "0.25"


@pytest.mark.skipif(_BASH is None, reason="No POSIX bash interpreter available")
def test_precedence_cli_over_env_over_file_and_disabled_sentinel():
    tag = uuid.uuid4().hex[:10]
    p_file = f"/tmp/helix-slot-{tag}-file"
    p_env = f"/tmp/helix-slot-{tag}-env"
    p_raw = f"/tmp/helix-slot-{tag}-raw"
    p_cli = f"/tmp/helix-slot-{tag}-cli"
    p_eq = f"/tmp/helix-slot-{tag}-eq"
    try:
        # 1. File config with comments + CRLF + trailing slash works
        res_file = _run_serve_in_sandbox(
            slot_file_content=f"# KV cache path\r\n\r\n{p_file}/\r\n",
        )
        assert res_file["argv"][res_file["argv"].index("--slot-save-path") + 1] == p_file

        # 2. Explicit 'off' in file disables cleanly without WARNING
        res_off = _run_serve_in_sandbox(slot_file_content="# disabled\noff\n")
        assert "--slot-save-path" not in res_off["argv"]
        assert "WARNING" not in res_off["stderr"]

        # 3. Valid LLAMA_ARG_SLOT_SAVE_PATH is validated, passed via flag, and unset from env
        res_raw = _run_serve_in_sandbox(
            slot_file_content=f"{p_file}\n",
            env_vars={"LLAMA_ARG_SLOT_SAVE_PATH": p_raw},
        )
        assert res_raw["argv"][res_raw["argv"].index("--slot-save-path") + 1] == p_raw
        assert res_raw["raw_env_slot"] == ""

        # 4. LLAMA_SLOT_SAVE_PATH overrides LLAMA_ARG_SLOT_SAVE_PATH and file
        res_env = _run_serve_in_sandbox(
            slot_file_content=f"{p_file}\n",
            env_vars={"LLAMA_SLOT_SAVE_PATH": p_env, "LLAMA_ARG_SLOT_SAVE_PATH": p_raw},
        )
        assert res_env["argv"][res_env["argv"].index("--slot-save-path") + 1] == p_env

        # 5. CLI (--slot-save-path and --slot-save-path=) overrides env & file
        res_cli1 = _run_serve_in_sandbox(
            slot_file_content=f"{p_file}\n",
            env_vars={"LLAMA_SLOT_SAVE_PATH": p_env},
            cli_args=["--slot-save-path", p_cli],
        )
        assert res_cli1["argv"][res_cli1["argv"].index("--slot-save-path") + 1] == p_cli

        res_cli2 = _run_serve_in_sandbox(
            env_vars={"LLAMA_SLOT_SAVE_PATH": p_env},
            cli_args=[f"--slot-save-path={p_eq}"],
        )
        assert res_cli2["argv"][res_cli2["argv"].index("--slot-save-path") + 1] == p_eq
    finally:
        subprocess.run(
            [_BASH, "-c", f"rm -rf {p_file} {p_env} {p_raw} {p_cli} {p_eq}"],
            capture_output=True,
            timeout=10,
        )


@pytest.mark.skipif(_BASH is None, reason="No POSIX bash interpreter available")
@pytest.mark.parametrize(
    "bad_path",
    [
        "relative/kv-slots",
        "/",
        "///",
        "/tmp/helix-bad/../escape",
        "/tmp/helix-bad/..",
        "/tmp/helix-bad/./dot",
        "/tmp/helix-bad//double",
        "/tmp/helix bad space",
        "/tmp/helix;evil",
        "/tmp/$(whoami)",
    ],
)
def test_adversarial_slot_save_paths_warn_and_fallback_safely(bad_path: str):
    """Invalid/unsafe paths must warn and omit --slot-save-path (and unset LLAMA_ARG_SLOT_SAVE_PATH)."""
    res = _run_serve_in_sandbox(env_vars={"LLAMA_ARG_SLOT_SAVE_PATH": bad_path})
    assert "--slot-save-path" not in res["argv"]
    assert res["raw_env_slot"] == ""
    assert "WARNING" in res["stderr"]
    assert "continuing without --slot-save-path" in res["stderr"]


@pytest.mark.skipif(_BASH is None, reason="No POSIX bash interpreter available")
def test_symlink_regular_file_missing_cli_arg_and_bad_similarity_fallback():
    # 1. Symlink target refused (never follow symlinks for KV cache directory)
    res_sym = _run_serve_in_sandbox(
        setup_sh='mkdir -p "$TEST_HOME/real-dir" && ln -s "$TEST_HOME/real-dir" "$TEST_HOME/sym-dir"\nexport LLAMA_SLOT_SAVE_PATH="$TEST_HOME/sym-dir"\n',
    )
    assert "--slot-save-path" not in res_sym["argv"]
    assert "symlink" in res_sym["stderr"]

    # 2. Existing regular file refused
    res_reg = _run_serve_in_sandbox(
        setup_sh=': > "$TEST_HOME/not-a-dir"\nexport LLAMA_SLOT_SAVE_PATH="$TEST_HOME/not-a-dir"\n',
    )
    assert "--slot-save-path" not in res_reg["argv"]
    assert "not a directory" in res_reg["stderr"]

    # 3. Missing argument to --slot-save-path never crashes under set -u
    res_miss = _run_serve_in_sandbox(cli_args=["--slot-save-path"])
    assert "--slot-save-path" not in res_miss["argv"]
    assert "requires a directory argument" in res_miss["stderr"]

    # 4. Invalid LLAMA_SLOT_PROMPT_SIMILARITY warns and omits flag
    for bad_sim in ("-0.1", "1.5", "abc", "0.5;id"):
        res_sim = _run_serve_in_sandbox(env_vars={"LLAMA_SLOT_PROMPT_SIMILARITY": bad_sim})
        assert "--slot-prompt-similarity" not in res_sim["argv"]
        assert "invalid LLAMA_SLOT_PROMPT_SIMILARITY" in res_sim["stderr"]
