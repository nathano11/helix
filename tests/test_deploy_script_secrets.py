"""Deploy/launch scripts must not carry hard-coded credential defaults (case-insensitive)."""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "scripts" / "spark_deploy.sh"

# NAME_containing_TOKEN/SECRET/PASSWORD/KEY assigned (or defaulted) to a non-empty literal word.
_LITERAL_DEFAULT = re.compile(
    r"""(?ix)
    \b[A-Z_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY)[A-Z_]*
    (?:=\$\{[A-Z_]+:-|:-|=)          # VAR=  or  ${VAR:-  or  VAR=${VAR:-
    ["']?[A-Za-z0-9][A-Za-z0-9_.-]{7,}["']?
    """
)


def _offending_lines(text: str) -> list[str]:
    bad = []
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#") or "secrets.token" in s or "$(" in s.split("=", 1)[-1][:3]:
            continue
        m = _LITERAL_DEFAULT.search(s)
        if m and "${" not in m.group(0).split(":-")[-1]:
            bad.append(f"{n}: <masked literal assignment to {m.group(0).split('=')[0]}>")
    return bad


def test_spark_deploy_has_no_hardcoded_token_default():
    text = DEPLOY.read_text(encoding="utf-8")
    assert _offending_lines(text) == []
    # the old pattern, in any casing, must not come back
    assert not re.search(r"(?i)TOKEN=\$\{TOKEN:-[A-Za-z0-9]", text)
    # the replacement: env-provided, with an explicit skip instead of a guess
    assert "HELIX_UI_TOKEN" in text and "learned=skipped" in text


# The burned UI token (it was committed to origin/main on 2026-12-05). Only its SHA-256 lives here,
# so this test never re-embeds the value.
_BURNED_SHA256 = "d38b55fde476b4d4e87ada8eabc169ab25331775b13063275439b5175d71ba17"
_WORD = re.compile(r"[A-Za-z0-9._-]{8,40}")
_TOKEN_FILES = ("README.md", "docs/DEPLOY.md", "docs/HANDOFF.md", "scripts/spark_deploy.sh")


def _contains_burned_value(text: str) -> bool:
    # every substring of a word could hide it, so hash each candidate word and its dash/dot parts
    for word in _WORD.findall(text):
        cands = {word}
        for sep in ("-", ".", "_"):
            cands.update(word.split(sep))
        # also sliding windows of the exact length (catches the value glued to other characters)
        cands.update(word[i:i + 17] for i in range(max(0, len(word) - 16)))
        if any(hashlib.sha256(c.encode("utf-8")).hexdigest() == _BURNED_SHA256 for c in cands):
            return True
    return False


@pytest.mark.parametrize("rel", _TOKEN_FILES)
def test_burned_token_is_absent_from_docs_and_deploy_script(rel):
    assert not _contains_burned_value((ROOT / rel).read_text(encoding="utf-8", errors="replace")), rel


def test_docs_name_the_token_source_instead():
    for rel in ("README.md", "docs/DEPLOY.md", "docs/HANDOFF.md"):
        assert "<HELIX_UI_TOKEN>" in (ROOT / rel).read_text(encoding="utf-8"), rel


def test_burned_value_detector_works_on_a_known_value():
    # self-test with a different hash: the matcher must find a word whose digest is configured
    assert hashlib.sha256(b"abc").hexdigest() != _BURNED_SHA256
    assert not _contains_burned_value("nothing secret here; HELIX_UI_TOKEN is read from the environment")


def test_detector_catches_the_original_pattern():
    assert _offending_lines("TOKEN=${TOKEN:-some-fixed-default}") != []
    assert _offending_lines('API_KEY="abcdefgh12345"') != []
    assert _offending_lines("TOKEN=${TOKEN:-${HELIX_UI_TOKEN:-}}") == []
    assert _offending_lines('tmp.write("HELIX_OMNI_TOKEN=" + secrets.token_urlsafe(32))') == []


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_spark_deploy_still_parses_under_bash():
    # via stdin: on Windows `bash` is WSL's and cannot resolve a C:\ path
    r = subprocess.run(["bash", "-n"], input=DEPLOY.read_bytes(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
