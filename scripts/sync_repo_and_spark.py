#!/usr/bin/env python3
"""Automated Fast-Forward-Only Git & Spark Artifact Sync CLI.

Usage:
  python scripts/sync_repo_and_spark.py status
  python scripts/sync_repo_and_spark.py manifest
  python scripts/sync_repo_and_spark.py pull [--execute]
  python scripts/sync_repo_and_spark.py push [--execute]
  python scripts/sync_repo_and_spark.py sync-spark --spark-host nollspark@spark [--execute]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.repo_sync import (
    build_artifact_manifest,
    inspect_repo_drift,
    sync_artifacts_to_spark,
    sync_git_fast_forward,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe fast-forward-only repo & Spark artifact sync")
    ap.add_argument("action", choices=["status", "manifest", "pull", "push", "sync-spark", "sync-all"])
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--spark-host", default=None, help="SSH host for DGX Spark (or SPARK_SSH_TARGET env)")
    ap.add_argument("--remote-state-dir", default="~/helix-state")
    ap.add_argument("--execute", action="store_true", help="Actually execute git/rsync (default is dry-run)")
    ap.add_argument("--no-fetch", action="store_true", help="Skip git fetch when inspecting local refs")
    args = ap.parse_args()

    dry_run = not args.execute
    if args.action == "status":
        out = {
            "drift": inspect_repo_drift(args.repo_dir, remote=args.remote, branch=args.branch),
            "manifest": build_artifact_manifest(args.repo_dir, write_manifest=False),
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.action == "manifest":
        out = build_artifact_manifest(args.repo_dir, write_manifest=True)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.action in ("pull", "push"):
        out = sync_git_fast_forward(
            args.repo_dir,
            remote=args.remote,
            branch=args.branch,
            mode=args.action,
            dry_run=dry_run,
            fetch=not args.no_fetch,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("ok") else 1

    if args.action == "sync-spark":
        out = sync_artifacts_to_spark(
            args.repo_dir,
            spark_host=args.spark_host,
            remote_state_dir=args.remote_state_dir,
            dry_run=dry_run,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("ok") else 1

    # sync-all: fast-forward pull/push check + Spark artifact sync
    git_rep = sync_git_fast_forward(
        args.repo_dir,
        remote=args.remote,
        branch=args.branch,
        mode="pull",
        dry_run=dry_run,
        fetch=not args.no_fetch,
    )
    art_rep = sync_artifacts_to_spark(
        args.repo_dir,
        spark_host=args.spark_host,
        remote_state_dir=args.remote_state_dir,
        dry_run=dry_run,
    )
    out = {"ok": bool(git_rep.get("ok") and art_rep.get("ok")), "git": git_rep, "artifacts": art_rep}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
