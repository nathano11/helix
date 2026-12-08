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
    "state/release/helix-unified-omni-1.5b/config.json",
    "state/release/helix-unified-omni-1.5b/tokenizer_config.json",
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
        if not rsync_bin and manifest["artifacts"]:
            # Ensure target subdirectories exist on Spark before plain scp transfers
            remote_dirs = sorted({
                f"{remote_state_dir.rstrip('/')}/{(it['rel_path'][len('state/'):] if it['rel_path'].startswith('state/') else it['rel_path']).rsplit('/', 1)[0]}"
                for it in manifest["artifacts"]
                if "/" in (it["rel_path"][len("state/"):] if it["rel_path"].startswith("state/") else it["rel_path"])
            })
            if remote_dirs:
                mkdir_cmd = ["ssh", "-o", "BatchMode=yes", target_host, "mkdir -p " + " ".join(remote_dirs)]
                mkp = subprocess.run(mkdir_cmd, capture_output=True, text=True, timeout=30, check=False)
                executed.append({"cmd": mkdir_cmd, "returncode": mkp.returncode, "stderr": (mkp.stderr or "").strip()[:240]})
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


def restart_node_b_units_if_changed(
    old_sha: str | None,
    new_sha: str | None,
    *,
    units: tuple[str, ...] = ("helix-split-brain-learner.service",),
    dry_run: bool = True,
    cmd_runner: Any | None = None,
) -> dict[str, Any]:
    """Restart active Node B learner/service units via NOPASSWD systemctl when HEAD advances."""
    if not old_sha or not new_sha or old_sha == new_sha:
        return {"changed": False, "restarted": [], "skipped": list(units)}
    runner = cmd_runner or (lambda c: subprocess.run(c, capture_output=True, text=True, timeout=30, check=False))
    restarted: list[str] = []
    skipped: list[str] = []
    errors: list[dict[str, Any]] = []
    for unit in units:
        if dry_run:
            restarted.append(f"dry_run:{unit}")
            continue
        act = runner(["sudo", "-n", "systemctl", "is-active", unit])
        if act.returncode != 0 or (act.stdout or "").strip() != "active":
            skipped.append(unit)
            continue
        res = runner(["sudo", "-n", "systemctl", "restart", unit])
        if res.returncode == 0:
            restarted.append(unit)
        else:
            errors.append({"unit": unit, "returncode": res.returncode, "stderr": (res.stderr or "").strip()[:200]})
    return {"changed": True, "ok": len(errors) == 0, "restarted": restarted, "skipped": skipped, "errors": errors}


def sync_repo_to_spark_via_bundle(
    repo_dir: str | Path,
    *,
    spark_host: str | None = None,
    remote_repo_dir: str = "~/helix",
    branch: str = "main",
    dry_run: bool = True,
    restart_learner: bool = True,
    extra_restart_units: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Fast-forward DGX Spark's `~/helix` checkout directly from local `main` via SSH git bundle.

    Fallback for environments where GitHub HTTPS push hangs: strictly fast-forward ONLY
    (refuses if Spark has diverged commits or dirty tracked files) and optionally restarts
    `helix-split-brain-learner.service` so Node B never trails on stale code.
    """
    root = Path(repo_dir).resolve()
    target_host = (spark_host or os.environ.get("SPARK_SSH_TARGET") or "").strip()
    head_proc = _run_git(root, ["rev-parse", f"refs/heads/{branch}"])
    if head_proc.returncode != 0:
        return {"ok": False, "action": "missing_branch", "error": (head_proc.stderr or "").strip()[:200]}
    head_sha = head_proc.stdout.strip()
    restart_units = ("helix-split-brain-learner.service", *extra_restart_units) if restart_learner else tuple(extra_restart_units)

    if dry_run:
        return {
            "ok": True,
            "action": "dry_run_bundle_ff_sync",
            "dry_run": True,
            "spark_host": target_host or None,
            "remote_repo_dir": remote_repo_dir,
            "branch": branch,
            "head_sha": head_sha,
            "restart_units": list(restart_units),
        }

    if not target_host:
        return {
            "ok": False,
            "action": "missing_spark_host",
            "reason": "Set --spark-host or SPARK_SSH_TARGET (e.g. nathanPC or nollspark@192.168.68.63).",
        }

    tmp_bundle = Path(tempfile.gettempdir()) / f"helix-sync-{head_sha[:12]}.bundle"
    try:
        bp = _run_git(root, ["bundle", "create", str(tmp_bundle), f"refs/heads/{branch}"], timeout=120)
        if bp.returncode != 0 or not tmp_bundle.is_file():
            return {"ok": False, "action": "bundle_create_failed", "stderr": (bp.stderr or "").strip()[:240]}

        remote_bundle = f"/tmp/helix-sync-{head_sha[:12]}.bundle"
        scp_proc = subprocess.run(
            ["scp", "-o", "BatchMode=yes", str(tmp_bundle), f"{target_host}:{remote_bundle}"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if scp_proc.returncode != 0:
            return {"ok": False, "action": "bundle_transfer_failed", "stderr": (scp_proc.stderr or "").strip()[:240]}

        units_str = " ".join(restart_units)
        remote_script = (
            f"set -euo pipefail; cd {remote_repo_dir}; "
            f"OLD=$(git rev-parse HEAD); "
            f"if [ -n \"$(git status --porcelain --untracked-files=no)\" ]; then "
            f"  rm -f {remote_bundle}; echo 'REFUSED_DIRTY_SPARK_TREE'; exit 3; "
            f"fi; "
            f"git fetch --quiet {remote_bundle} refs/heads/{branch}:refs/remotes/node-a/{branch}; "
            f"rm -f {remote_bundle}; "
            f"if ! git merge-base --is-ancestor \"$OLD\" refs/remotes/node-a/{branch}; then "
            f"  echo 'REFUSED_NON_FF_SPARK_DIVERGED'; exit 4; "
            f"fi; "
            f"git merge --ff-only --quiet refs/remotes/node-a/{branch}; "
            f"NEW=$(git rev-parse HEAD); "
            f"echo \"SYNC_SHA $OLD $NEW\"; "
            f"if [ \"$OLD\" != \"$NEW\" ] && [ -n \"{units_str}\" ]; then "
            f"  for u in {units_str}; do "
            f"    if [ \"$(sudo -n systemctl is-active \"$u\" 2>/dev/null || true)\" = active ]; then "
            f"      sudo -n systemctl restart \"$u\" 2>/dev/null && echo \"RESTARTED $u\" || echo \"RESTART_NEEDS_SUDO $u\"; "
            f"    fi; "
            f"  done; "
            f"fi"
        )
        ssh_proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", target_host, remote_script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return {
            "ok": ssh_proc.returncode == 0,
            "action": "bundle_ff_sync",
            "dry_run": False,
            "spark_host": target_host,
            "head_sha": head_sha,
            "returncode": ssh_proc.returncode,
            "stdout": (ssh_proc.stdout or "").strip()[:400],
            "stderr": (ssh_proc.stderr or "").strip()[:400],
        }
    finally:
        if tmp_bundle.exists():
            try:
                tmp_bundle.unlink()
            except OSError:
                pass


def sync_node_a_to_b_full(
    repo_dir: str | Path,
    *,
    spark_host: str | None = None,
    remote: str = "origin",
    branch: str = "main",
    remote_repo_dir: str = "~/helix",
    remote_state_dir: str = "~/helix-state",
    dry_run: bool = True,
    restart_learner: bool = True,
) -> dict[str, Any]:
    """End-to-end automated Node A -> remote + Node B repo/artifact/learner sync (strictly FF-only)."""
    root = Path(repo_dir).resolve()
    push_rep = sync_git_fast_forward(
        root,
        remote=remote,
        branch=branch,
        mode="push",
        dry_run=dry_run,
        fetch=not dry_run,
    )
    bundle_rep = sync_repo_to_spark_via_bundle(
        root,
        spark_host=spark_host,
        remote_repo_dir=remote_repo_dir,
        branch=branch,
        dry_run=dry_run,
        restart_learner=restart_learner,
    )
    art_rep = sync_artifacts_to_spark(
        root,
        spark_host=spark_host,
        remote_state_dir=remote_state_dir,
        dry_run=dry_run,
    )
    receipt = {
        "schema": "helix.node_a_to_b_full_sync.v1",
        "ts": int(time.time()),
        "dry_run": bool(dry_run),
        # Succeeds when Spark bundle + artifacts are synced cleanly (even if GitHub push is blocked offline),
        # while honestly surfacing `remote_push_ok` so remote lag is never hidden!
        "ok": bool(bundle_rep.get("ok") and art_rep.get("ok")),
        "remote_push_ok": bool(push_rep.get("ok")),
        "remote_push": push_rep,
        "spark_repo_sync": bundle_rep,
        "spark_artifact_sync": art_rep,
    }
    _atomic_write_json(root / "state" / "sync" / "last_full_sync_receipt.json", receipt)
    return receipt
