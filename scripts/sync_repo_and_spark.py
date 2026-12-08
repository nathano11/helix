#!/usr/bin/env python3
"""Automated Fast-Forward-Only Git, Spark Bundle, Artifact & Node B Learner Sync CLI.

Usage:
  python scripts/sync_repo_and_spark.py status
  python scripts/sync_repo_and_spark.py manifest
  python scripts/sync_repo_and_spark.py pull [--execute] [--restart-learner]
  python scripts/sync_repo_and_spark.py push [--execute]
  python scripts/sync_repo_and_spark.py sync-spark --spark-host nathanPC [--execute]
  python scripts/sync_repo_and_spark.py bundle-sync --spark-host nathanPC [--execute]
  python scripts/sync_repo_and_spark.py full-sync --spark-host nathanPC [--execute]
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
    restart_node_b_units_if_changed,
    sync_artifacts_to_spark,
    sync_git_fast_forward,
    sync_node_a_to_b_full,
    sync_repo_to_spark_via_bundle,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe fast-forward-only repo, Spark bundle & artifact sync")
    ap.add_argument(
        "action",
        choices=["status", "manifest", "pull", "push", "sync-spark", "bundle-sync", "full-sync", "sync-all"],
    )
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--spark-host", default=None, help="SSH host for DGX Spark (or SPARK_SSH_TARGET env)")
    ap.add_argument("--remote-repo-dir", default="~/helix")
    ap.add_argument("--remote-state-dir", default="~/helix-state")
    ap.add_argument("--execute", action="store_true", help="Actually execute git/ssh/rsync (default is dry-run)")
    ap.add_argument("--no-fetch", action="store_true", help="Skip git fetch when inspecting local refs")
    ap.add_argument("--restart-learner", action="store_true", help="Restart active helix-split-brain-learner.service if HEAD advances")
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
        before = inspect_repo_drift(args.repo_dir, remote=args.remote, branch=args.branch)
        out = sync_git_fast_forward(
            args.repo_dir,
            remote=args.remote,
            branch=args.branch,
            mode=args.action,
            dry_run=dry_run,
            fetch=not args.no_fetch,
        )
        if args.action == "pull" and args.restart_learner and out.get("ok"):
            after_sha = (out.get("drift_after") or out.get("drift") or {}).get("head_sha")
            out["learner_restart"] = restart_node_b_units_if_changed(
                before.get("head_sha"),
                after_sha,
                dry_run=dry_run,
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

    if args.action == "bundle-sync":
        out = sync_repo_to_spark_via_bundle(
            args.repo_dir,
            spark_host=args.spark_host,
            remote_repo_dir=args.remote_repo_dir,
            branch=args.branch,
            dry_run=dry_run,
            restart_learner=True,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("ok") else 1

    if args.action == "full-sync":
        out = sync_node_a_to_b_full(
            args.repo_dir,
            spark_host=args.spark_host,
            remote=args.remote,
            branch=args.branch,
            remote_repo_dir=args.remote_repo_dir,
            remote_state_dir=args.remote_state_dir,
            dry_run=dry_run,
            restart_learner=True,
        )
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0 if out.get("ok") else 1

    # sync-all: fast-forward pull + Spark artifact sync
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
