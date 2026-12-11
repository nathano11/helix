#!/usr/bin/env python3
"""Scheduled Node A -> Node B QLoRA / NVFP4 Training & Gated Adapter Registration Runner.

Verifies the latest Node A certified episode bundle/JSONL, builds and validates the Node B
training job manifest (`frozen_eval` strictly excluded), runs real QLoRA/NVFP4 training,
evaluates held-out val loss, enforces `delta_gate.gate_delta(...)`, and registers any passing
GGUF LoRA in the staged `adapters` registry (`deployed=False`) for operator activation/rollback.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.model_dir_check import check_model_dir_runnable
from qwen_learning.node_b_pipeline import run_node_b_qlora_nvfp4_cycle


def _discover_node_a_source(state_dir: Path, cli_source: str | None) -> Path | None:
    if cli_source:
        p = Path(cli_source).expanduser()
        return p if p.is_file() else None
    candidates = [
        state_dir / "split-brain" / "bundles" / "node_a_multiband.tar.gz",
        state_dir / "split-brain" / "episodes" / "frontier_episodes_multiband.jsonl",
        state_dir / "split-brain" / "episodes" / "frontier_episodes.jsonl",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a gated Node A -> Node B QLoRA/NVFP4 training cycle")
    ap.add_argument("--state-dir", default=os.environ.get("HELIX_STATE_DIR") or os.environ.get("HELIX_STATE") or "state")
    ap.add_argument("--source", default=None, help="Verified Node A bundle (.tar.gz) or episodes JSONL")
    ap.add_argument("--base-model", default=os.environ.get("FINETUNE_BASE_MODEL") or None)
    ap.add_argument("--params-b", type=float, default=35.0)
    ap.add_argument("--weight-dtype", default="nf4")
    ap.add_argument("--optimizer", default="adamw8bit")
    ap.add_argument("--available-gib", type=float, default=96.0)
    ap.add_argument("--preset", default="language_fast")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-improvement", type=float, default=0.01)
    ap.add_argument("--dry-run-plan", action="store_true", help="Verify Node A bundle & memory plan only")
    ap.add_argument("--status", action="store_true", help="Show latest Node B run receipt")
    args = ap.parse_args()

    sd = Path(args.state_dir)
    if args.status:
        runs_dir = sd / "node-b" / "runs"
        receipts = sorted(runs_dir.glob("*/receipt.json")) if runs_dir.is_dir() else []
        if not receipts:
            print(json.dumps({"ok": True, "runs": 0, "latest": None}, indent=2))
            return 0
        latest = json.loads(receipts[-1].read_text(encoding="utf-8"))
        print(json.dumps({"ok": True, "runs": len(receipts), "latest": latest}, indent=2, sort_keys=True))
        return 0

    src = _discover_node_a_source(sd, args.source)
    if src is None:
        print(json.dumps({
            "ok": False,
            "status": "skipped_no_verified_node_a_source",
            "state_dir": str(sd),
        }, indent=2, sort_keys=True))
        return 0

    base_model = args.base_model
    if not base_model:
        spark_default = Path.home() / "models" / "Qwen4-35B-A3B-HF"
        if spark_default.exists():
            base_model = str(spark_default)

    # A base-model path (CLI, FINETUNE_BASE_MODEL or the Spark default) that exists must hold real,
    # complete weights; a config-only / partial download would only crash the job later.
    if base_model and Path(base_model).expanduser().exists():
        ok, reason = check_model_dir_runnable(base_model)
        if not ok:
            print(json.dumps({
                "ok": False,
                "status": "base_model_not_runnable",
                "base_model": str(base_model),
                "reason": reason,
                "error": f"base model {base_model} is not runnable ({reason}); refusing to start Node B training",
            }, indent=2, sort_keys=True))
            return 2

    rep = run_node_b_qlora_nvfp4_cycle(
        src,
        state_dir=sd,
        base_model_dir=base_model,
        params_b=args.params_b,
        weight_dtype=args.weight_dtype,
        optimizer=args.optimizer,
        available_gib=args.available_gib,
        preset=args.preset,
        rank=args.rank,
        alpha=args.alpha,
        epochs=args.epochs,
        lr=args.lr,
        min_improvement=args.min_improvement,
        dry_run_plan_only=args.dry_run_plan,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
