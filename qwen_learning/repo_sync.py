"""Automated Fast-Forward-Only Repository & Spark Artifact Sync.

Prevents the remote (`origin/main`) and DGX Spark from trailing dozens of commits or
serving stale model/adapter artifacts, while enforcing strict safety invariants:
  - Ordinary fast-forward ONLY (`git pull --ff-only` / `git push` without `--force`).
  - Refuses to pull onto dirty tracked working trees or push diverged branches.
  - Verifies exact SHA-256 checksums for every released checkpoint/bundle artifact before sync.
  - Emits honest, atomic JSON sync receipts even when offline or in dry-run mode.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_ARTIFACT_RELPATHS: tuple[str, ...] = (
    "state/release/helix-unified-omni-1.5b/unified_omni_config.json",
    "state/release/helix-unified-omni-1.5b/omni_cortical_modules_bf16.safetensors",
    "state/release/helix-unified-omni-1.5b/omni_cortical_modules_nvfp4.safetensors",
    "state/omni-brain/unified_omni_single_model_receipt.json",
    "state/omni-brain/cortical_omni_shell_v3_qwen4_bf16.safetensors",
    "state/omni-brain/cortical_omni_shell_v3_qwen4_nvfp4.safetensors",
    "state/omni-brain/surgeon_bank_receipt.json",
    "state/adapters/registry.json",
    "state/spark-omni/sleep_cycles/ledger.json",
    "state/split-brain/bundles/node_a_multiband.tar.gz",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _run_git(repo_dir: Path, args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def inspect_repo_drift(
    repo_dir: str | Path,
    *,
    remote: str = "origin",
    branch: str = "main",
) -> dict[str, Any]:
    """Read-only inspection of local vs remote branch drift and fast-forward safety."""
    root = Path(repo_dir).resolve()
    br = _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])
    if br.returncode != 0:
        return {"ok": False, "error": f"Not a git repository: {(br.stderr or '').strip()[:200]}"}
    current_branch = br.stdout.strip()
    head_sha = _run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    remote_ref = f"{remote}/{branch}"
    rem_proc = _run_git(root, ["rev-parse", remote_ref])
    remote_exists = rem_proc.returncode == 0
    remote_sha = rem_proc.stdout.strip() if remote_exists else None

    ahead = 0
    behind = 0
    if remote_exists:
        lr = _run_git(root, ["rev-list", "--left-right", "--count", f"HEAD...{remote_ref}"])
        if lr.returncode == 0:
            parts = lr.stdout.strip().split()
            if len(parts) == 2:
                ahead, behind = int(parts[0]), int(parts[1])

    dirty_proc = _run_git(root, ["status", "--porcelain", "--untracked-files=no"])
    dirty_tracked = [line.strip() for line in dirty_proc.stdout.splitlines() if line.strip()]

    diverged = bool(ahead > 0 and behind > 0)
    ff_push_safe = bool(remote_exists and current_branch == branch and ahead > 0 and behind == 0)
    ff_pull_safe = bool(remote_exists and current_branch == branch and behind > 0 and ahead == 0 and not dirty_tracked)

    return {
        "ok": True,
        "repo_dir": str(root),
        "branch": current_branch,
        "target_branch": branch,
        "remote": remote,
        "remote_ref": remote_ref,
        "remote_ref_exists": remote_exists,
        "head_sha": head_sha,
        "remote_sha": remote_sha,
        "ahead": ahead,
        "behind": behind,
        "diverged": diverged,
        "dirty_tracked_count": len(dirty_tracked),
        "dirty_tracked": dirty_tracked[:20],
        "fast_forward_push_safe": ff_push_safe,
        "fast_forward_pull_safe": ff_pull_safe,
        "in_sync": bool(remote_exists and ahead == 0 and behind == 0),
    }


def build_artifact_manifest(
    root_dir: str | Path,
    *,
    rel_paths: tuple[str, ...] | list[str] = DEFAULT_ARTIFACT_RELPATHS,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest of verified local release/model artifacts."""
    root = Path(root_dir).resolve()
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    total_bytes = 0

    for rel in rel_paths:
        norm_rel = str(rel).replace("\\", "/").lstrip("/")
        if ".." in Path(norm_rel).parts:
            raise ValueError(f"Unsafe artifact path traversal: {rel!r}")
        fp = (root / norm_rel).resolve()
        try:
            fp.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Artifact escapes root directory: {rel!r}") from exc
        if fp.is_file():
            sz = fp.stat().st_size
            total_bytes += sz
            entries.append({
                "rel_path": norm_rel,
                "bytes": sz,
                "sha256": _sha256_file(fp),
                "mtime": int(fp.stat().st_mtime),
            })
        else:
            missing.append(norm_rel)

    entries.sort(key=lambda e: e["rel_path"])
    manifest_digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema": "helix.artifact_sync_manifest.v1",
        "created_at": int(time.time()),
        "root_dir": str(root),
        "artifact_count": len(entries),
        "missing_count": len(missing),
        "total_bytes": total_bytes,
        "manifest_sha256": manifest_digest,
        "artifacts": entries,
        "missing": sorted(missing),
    }
    if write_manifest:
        _atomic_write_json(root / "state" / "sync" / "artifact_manifest.json", manifest)
    return manifest


def verify_artifact_manifest(root_dir: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every file recorded in an artifact manifest still matches its SHA-256 on disk."""
    root = Path(root_dir).resolve()
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for item in manifest.get("artifacts") or []:
        rel = str(item.get("rel_path") or "")
        fp = (root / rel).resolve()
        try:
            fp.relative_to(root)
        except ValueError:
            mismatches.append({"rel_path": rel, "reason": "path_escape"})
            continue
        if not fp.is_file():
            mismatches.append({"rel_path": rel, "reason": "missing"})
            continue
        actual_sha = _sha256_file(fp)
        if actual_sha != item.get("sha256"):
            mismatches.append({"rel_path": rel, "reason": "sha256_mismatch", "expected": item.get("sha256"), "actual": actual_sha})
            continue
        checked += 1
    return {"verified": len(mismatches) == 0, "checked": checked, "mismatches": mismatches}


def sync_git_fast_forward(
    repo_dir: str | Path,
    *,
    remote: str = "origin",
    branch: str = "main",
    mode: str = "status",
    dry_run: bool = True,
    fetch: bool = True,
) -> dict[str, Any]:
    """Safe, fast-forward-only git sync (NEVER force-pushes, NEVER resets dirty trees)."""
    if mode not in ("status", "pull", "push"):
        raise ValueError(f"Unsupported sync mode {mode!r}; use status, pull, or push")
    root = Path(repo_dir).resolve()

    fetch_rep: dict[str, Any] = {"fetched": False}
    if fetch and mode in ("pull", "push"):
        fp = _run_git(root, ["fetch", "--quiet", remote], timeout=45)
        fetch_rep = {
            "fetched": fp.returncode == 0,
            "returncode": fp.returncode,
            "stderr": (fp.stderr or "").strip()[:240],
        }
        if fp.returncode != 0:
            drift = inspect_repo_drift(root, remote=remote, branch=branch)
            return {
                "ok": False,
                "action": f"fetch_failed_{mode}",
                "dry_run": bool(dry_run),
                "fetch": fetch_rep,
                "drift": drift,
                "reason": fetch_rep["stderr"] or "git fetch failed (remote unreachable or auth required)",
            }

    drift = inspect_repo_drift(root, remote=remote, branch=branch)
    if not drift.get("ok"):
        return {"ok": False, "action": "error", "drift": drift}

    if mode == "status":
        return {"ok": True, "action": "status", "dry_run": bool(dry_run), "drift": drift}

    if drift["diverged"]:
        return {
            "ok": False,
            "action": "refused_diverged",
            "dry_run": bool(dry_run),
            "drift": drift,
            "reason": "Branch has diverged from remote (both ahead and behind); refusing non-fast-forward sync.",
        }

    if mode == "pull":
        if drift["behind"] == 0:
            return {"ok": True, "action": "already_up_to_date", "dry_run": bool(dry_run), "drift": drift}
        if drift["dirty_tracked_count"] > 0:
            return {
                "ok": False,
                "action": "refused_dirty_worktree",
                "dry_run": bool(dry_run),
                "drift": drift,
                "reason": "Tracked files have uncommitted edits; refusing git pull --ff-only.",
            }
        if dry_run:
            return {"ok": True, "action": "dry_run_pull_ff_only", "dry_run": True, "drift": drift}
        pr = _run_git(root, ["pull", "--ff-only", remote, branch], timeout=60)
        return {
            "ok": pr.returncode == 0,
            "action": "pull_ff_only",
            "dry_run": False,
            "returncode": pr.returncode,
            "stdout": (pr.stdout or "").strip()[:300],
            "stderr": (pr.stderr or "").strip()[:300],
            "drift_after": inspect_repo_drift(root, remote=remote, branch=branch),
        }

    # mode == "push" (STRICTLY ordinary fast-forward — NEVER --force!)
    if drift["ahead"] == 0:
        return {"ok": True, "action": "already_up_to_date", "dry_run": bool(dry_run), "drift": drift}
    if not drift["fast_forward_push_safe"]:
        return {
            "ok": False,
            "action": "refused_not_fast_forward",
            "dry_run": bool(dry_run),
            "drift": drift,
            "reason": "Current branch is not cleanly fast-forward pushable to target remote branch.",
        }
    if dry_run:
        return {"ok": True, "action": "dry_run_push_ff_only", "dry_run": True, "drift": drift}
    ps = _run_git(root, ["push", remote, f"{branch}:{branch}"], timeout=60)
    return {
        "ok": ps.returncode == 0,
        "action": "push_ff_only",
        "dry_run": False,
        "returncode": ps.returncode,
        "stdout": (ps.stdout or "").strip()[:300],
        "stderr": (ps.stderr or "").strip()[:300],
        "drift_after": inspect_repo_drift(root, remote=remote, branch=branch),
    }


def sync_artifacts_to_spark(
    repo_dir: str | Path,
    *,
    spark_host: str | None = None,
    remote_state_dir: str = "~/helix-state",
    dry_run: bool = True,
    rel_paths: tuple[str, ...] | list[str] = DEFAULT_ARTIFACT_RELPATHS,
) -> dict[str, Any]:
    """Verify local checkpoint/artifact checksums and sync them to DGX Spark via rsync (or dry-run plan)."""
    root = Path(repo_dir).resolve()
    manifest = build_artifact_manifest(root, rel_paths=rel_paths, write_manifest=True)
    verify = verify_artifact_manifest(root, manifest)
    if not verify["verified"]:
        return {
            "ok": False,
            "action": "refused_checksum_mismatch",
            "manifest": manifest,
            "verify": verify,
        }

    target_host = (spark_host or os.environ.get("SPARK_SSH_TARGET") or "").strip()
    planned_cmds: list[list[str]] = []
    rsync_bin = shutil.which("rsync")
    for item in manifest["artifacts"]:
        rel = item["rel_path"]
        sub_rel = rel[len("state/"):] if rel.startswith("state/") else rel
        src_p = str(root / rel)
        dst_spec = f"{target_host}:{remote_state_dir.rstrip('/')}/{sub_rel}" if target_host else f"<SPARK_SSH_TARGET>:{remote_state_dir.rstrip('/')}/{sub_rel}"
        if rsync_bin:
            planned_cmds.append([rsync_bin, "-az", "--checksum", "--partial", "--mkpath", src_p, dst_spec])
        else:
            planned_cmds.append(["scp", "-p", src_p, dst_spec])

    executed: list[dict[str, Any]] = []
    if not dry_run:
        if not target_host:
            return {
                "ok": False,
                "action": "missing_spark_host",
                "reason": "Set --spark-host or SPARK_SSH_TARGET (e.g. nollspark@dgx-spark) to execute artifact sync.",
                "manifest_sha256": manifest["manifest_sha256"],
                "artifact_count": manifest["artifact_count"],
                "planned_commands": planned_cmds,
            }
        for cmd in planned_cmds:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
            executed.append({
                "cmd": cmd,
                "returncode": proc.returncode,
                "stderr": (proc.stderr or "").strip()[:240],
            })
            if proc.returncode != 0:
                break

    ok = True if dry_run else all(r["returncode"] == 0 for r in executed)
    receipt = {
        "schema": "helix.repo_and_spark_sync_receipt.v1",
        "ts": int(time.time()),
        "ok": ok,
        "dry_run": bool(dry_run),
        "spark_host": target_host or None,
        "remote_state_dir": remote_state_dir,
        "manifest_sha256": manifest["manifest_sha256"],
        "artifact_count": manifest["artifact_count"],
        "total_bytes": manifest["total_bytes"],
        "checksum_verified": verify["verified"],
        "planned_commands": planned_cmds,
        "executed": executed,
    }
    _atomic_write_json(root / "state" / "sync" / "last_sync_receipt.json", receipt)
    return receipt
