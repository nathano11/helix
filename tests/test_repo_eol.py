"""Repo line-ending guard.

Fails if any tracked file has CRLF (or mixed) line endings in the working tree,
except the Windows batch files that .gitattributes deliberately pins to CRLF.
Also checks that shell/systemd files are free of ``\\r`` so bash and systemd on
the DGX Spark never meet a stray carriage return.

Skipped cleanly when git is unavailable or the tree is not a git checkout.
"""

from __future__ import annotations

import fnmatch
import posixpath
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# .gitattributes mandates CRLF for these (eol=crlf).
CRLF_ALLOWED_PATTERNS = ("*.bat", "*.cmd")
# These must never contain a carriage return.
NO_CR_PATTERNS = ("*.sh", "*.service", "*.timer")


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    name = posixpath.basename(path).lower()
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _git_eol_entries() -> list[tuple[str, str, str]]:
    """Return (index_eol, worktree_eol, path) for every tracked file."""
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--eol", "-z"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
    except OSError as exc:  # pragma: no cover - defensive
        pytest.skip(f"git could not be executed: {exc}")
    if proc.returncode != 0:
        pytest.skip(
            "not a usable git checkout: "
            + proc.stderr.decode("utf-8", "replace").strip()
        )

    entries: list[tuple[str, str, str]] = []
    for record in proc.stdout.split(b"\0"):
        if not record:
            continue
        meta, _, raw_path = record.partition(b"\t")
        fields = meta.decode("utf-8", "replace").split()
        index_eol = worktree_eol = ""
        for field in fields:
            if field.startswith("i/"):
                index_eol = field[2:]
            elif field.startswith("w/"):
                worktree_eol = field[2:]
        entries.append((index_eol, worktree_eol, raw_path.decode("utf-8", "replace")))
    return entries


def test_no_crlf_or_mixed_in_worktree_except_bat_cmd() -> None:
    offenders = [
        f"{worktree_eol:5s} {path}"
        for _index_eol, worktree_eol, path in _git_eol_entries()
        if worktree_eol in ("crlf", "mixed")
        and not _matches(path, CRLF_ALLOWED_PATTERNS)
    ]
    assert not offenders, (
        "tracked files with CRLF/mixed line endings in the working tree "
        "(expected LF per .gitattributes; only *.bat/*.cmd may be CRLF):\n"
        + "\n".join(sorted(offenders))
    )


def test_shell_and_systemd_files_have_no_carriage_return() -> None:
    offenders = []
    for _index_eol, _worktree_eol, path in _git_eol_entries():
        if not _matches(path, NO_CR_PATTERNS):
            continue
        full = REPO_ROOT / path
        if not full.is_file():  # deleted in the working tree
            continue
        if b"\r" in full.read_bytes():
            offenders.append(path)
    assert not offenders, "files containing \\r (must be pure LF):\n" + "\n".join(
        sorted(offenders)
    )
