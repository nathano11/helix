#!/usr/bin/env python3
"""CLI for Automated HELIX Zero-Forgetting Night-Shift Sleep Consolidation (Spark or Local Stage).

Wires `ModelSleepConsolidator` directly to the real Qwen4 DoRA/rsLoRA + Orthogonal Nullspace
+ GRPO trainer (`build_qwen4_sleep_train_fn`), `delta_gate`, and staged `adapters` registry.
When a local base model directory is present (via `--base-model` or `FINETUNE_BASE_MODEL`),
runs real weight consolidation and promotion gating; otherwise stages verified, decontaminated
episodes honestly without mutating weights.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.sleep_consolidator import (
    ModelSleepConsolidator,
    SleepMaintenanceGate,
    build_qwen4_sleep_train_fn,
    is_llama_live,
)
from qwen_learning.model_dir_check import check_model_dir_runnable


class BaseModelNotRunnable(ValueError):
    """The selected base-model path exists but holds no real/complete weights."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"base model {path} is not runnable ({reason}); refusing to start sleep training")
        self.path = path
        self.reason = reason


def _discover_base_model(cli_value: str | None) -> Path | None:
    candidates = [
        cli_value,
        os.environ.get("FINETUNE_BASE_MODEL"),
        str(Path.home() / "models" / "Qwen4-35B-A3B-HF"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if p.exists():
            ok, reason = check_model_dir_runnable(p)
            if not ok:
                raise BaseModelNotRunnable(p, reason)
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one gated HELIX ModelSleepConsolidator cycle")
    ap.add_argument("--state-dir", default=os.environ.get("HELIX_STATE_DIR") or os.environ.get("HELIX_STATE") or "state")
    ap.add_argument("--base-model", default=None, help="Local HF model dir for real DoRA+GRPO sleep training")
    ap.add_argument("--max-items", type=int, default=256)
    ap.add_argument("--min-episodes", type=int, default=1)
    ap.add_argument("--preset", default="language_fast")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--no-grpo", action="store_true", help="Run DoRA SFT only (skip online GRPO rollout phase)")
    ap.add_argument("--stage-only", action="store_true", help="Harvest & consolidate harness reflexes only (train_fn=None)")
    ap.add_argument("--maintenance-gate", action="store_true", help="Acquire foreground lease, stop autonomy & llama, verify memory, train, then restore services")
    ap.add_argument("--allow-unguarded-train", action="store_true", help="Explicit opt-in for offline/local tests without systemd maintenance gate")
    ap.add_argument("--min-avail-gib", type=float, default=0.0, help="Minimum Linux MemAvailable GiB required under --maintenance-gate")
    ap.add_argument("--lease-ttl", type=float, default=4200.0, help="Foreground lease TTL in seconds during maintenance-gated sleep")
    ap.add_argument("--llama-url", default="http://127.0.0.1:8091", help="Loopback llama-server URL checked by the maintenance gate")
    ap.add_argument("--stage-adapter", action="store_true", help="If a promoted GGUF adapter was registered, stage it via scripts/adapter_lifecycle.sh stage")
    ap.add_argument("--rollback", action="store_true", help="Roll back to previous active adapter in sleep ledger")
    ap.add_argument("--status", action="store_true", help="Show current sleep consolidator ledger status")
    args = ap.parse_args()

    cons = ModelSleepConsolidator(args.state_dir)
    if args.status:
        print(json.dumps(cons.ledger.data, indent=2, sort_keys=True))
        return 0
    if args.rollback:
        print(json.dumps(cons.ledger.rollback_to_previous(), indent=2, sort_keys=True))
        return 0

    try:
        base_model = None if args.stage_only else _discover_base_model(args.base_model)
    except BaseModelNotRunnable as exc:
        print(json.dumps({
            "ok": False,
            "status": "base_model_not_runnable",
            "base_model": str(exc.path),
            "reason": exc.reason,
            "error": str(exc),
        }, indent=2, sort_keys=True))
        return 2
    outer_gate_active = os.environ.get("SLEEP_MAINTENANCE_GATE_ACTIVE", "").strip() == "1"
    if base_model is not None and not args.maintenance_gate and not outer_gate_active and not args.allow_unguarded_train:
        if is_llama_live(args.llama_url) or sys.platform.startswith("linux"):
            print(json.dumps({
                "ok": False,
                "status": "refused_unguarded_sleep_training",
                "reason": (
                    "Real model sleep training must run behind a maintenance gate "
                    "(use scripts/spark_sleep_maintenance.sh or pass --maintenance-gate) "
                    "so it never fights the live llama-server for memory."
                ),
                "llama_live": is_llama_live(args.llama_url),
            }, indent=2, sort_keys=True))
            return 2

    train_fn = None
    if base_model is not None:
        train_fn = build_qwen4_sleep_train_fn(
            base_model_dir=base_model,
            preset=args.preset,
            rank=args.rank,
            alpha=args.alpha,
            sft_epochs=args.epochs,
            lr=args.lr,
            enable_grpo=not args.no_grpo,
        )

    gate_receipt = None
    if args.maintenance_gate and not outer_gate_active:
        gate = SleepMaintenanceGate(
            args.state_dir,
            source="helix-sleep-maintenance",
            lease_ttl=args.lease_ttl,
            min_avail_gib=args.min_avail_gib,
            llama_url=args.llama_url,
        )
        with gate:
            rep = cons.run_sleep_cycle(
                train_fn=train_fn,
                min_episodes=args.min_episodes,
                max_items=args.max_items,
                base_model_dir=base_model,
            )
        gate_receipt = gate.receipt()
    else:
        rep = cons.run_sleep_cycle(
            train_fn=train_fn,
            min_episodes=args.min_episodes,
            max_items=args.max_items,
            base_model_dir=base_model,
        )
        if outer_gate_active:
            gate_receipt = {"managed_by": "spark_sleep_maintenance.sh", "active": True}

    if gate_receipt is not None:
        rep["maintenance_gate"] = gate_receipt

    if args.stage_adapter and rep.get("promoted"):
        art_id = (rep.get("registered_adapter") or {}).get("id")
        lifecycle = Path(__file__).resolve().parent / "adapter_lifecycle.sh"
        if art_id and lifecycle.is_file():
            proc = subprocess.run(
                ["bash", str(lifecycle), "stage", str(art_id)],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            rep["staged_lifecycle"] = {
                "invoked": True,
                "artifact_id": art_id,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[-400:],
                "stderr": (proc.stderr or "")[-400:],
            }
        else:
            rep["staged_lifecycle"] = {"invoked": False, "reason": "no_registered_gguf_artifact"}

    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
