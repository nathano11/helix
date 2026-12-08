#!/usr/bin/env python3
"""CLI for Automated HELIX Zero-Forgetting Night-Shift Sleep Consolidation (Spark or Local Stage)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.sleep_consolidator import ModelSleepConsolidator


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one gated HELIX ModelSleepConsolidator cycle")
    ap.add_argument("--state-dir", default="state")
    ap.add_argument("--max-items", type=int, default=256)
    ap.add_argument("--rollback", action="store_true", help="Roll back to previous active adapter in ledger")
    ap.add_argument("--status", action="store_true", help="Show current sleep consolidator ledger status")
    args = ap.parse_args()

    cons = ModelSleepConsolidator(args.state_dir)
    if args.status:
        print(json.dumps(cons.ledger.data, indent=2, sort_keys=True))
        return 0
    if args.rollback:
        print(json.dumps(cons.ledger.rollback_to_previous(), indent=2, sort_keys=True))
        return 0

    rep = cons.run_sleep_cycle(train_fn=None, max_items=args.max_items)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
