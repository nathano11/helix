#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import delta_gate


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate a staged Node B delta")
    sub = parser.add_subparsers(dest="action", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("delta")
    gate.add_argument("--expected-sha256", required=True)
    gate.add_argument("--baseline", type=float, required=True)
    gate.add_argument("--candidate", type=float, required=True)
    gate.add_argument("--min-improvement", type=float, default=0.02)
    gate.add_argument("--frozen-eval-touched", action="store_true")
    gate.add_argument("--state", default="state")
    act = sub.add_parser("activate")
    act.add_argument("receipt")
    act.add_argument("--actor", required=True)
    args = parser.parse_args()
    if args.action == "gate":
        out = delta_gate.gate_delta(args.delta, args.expected_sha256,
                                    baseline_metric=args.baseline,
                                    candidate_metric=args.candidate,
                                    min_improvement=args.min_improvement,
                                    frozen_eval_touched=args.frozen_eval_touched,
                                    state_dir=args.state)
    else:
        out = delta_gate.mark_activated(args.receipt, actor=args.actor)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("accepted") or out.get("activated") else 1


if __name__ == "__main__":
    raise SystemExit(main())
