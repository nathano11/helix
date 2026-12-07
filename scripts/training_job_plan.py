#!/usr/bin/env python3
"""Plan or verify a Node B training job manifest (no training started)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import training_job


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("dataset")
    plan.add_argument("job")
    plan.add_argument("--params-b", type=float, required=True)
    plan.add_argument("--weight-dtype", default="nf4")
    plan.add_argument("--optimizer", default="adamw8bit")
    plan.add_argument("--trainable-fraction", type=float, default=0.005)
    plan.add_argument("--available-gib", type=float, default=23.0)
    verify = sub.add_parser("verify")
    verify.add_argument("job")
    verify.add_argument("dataset")
    args = parser.parse_args()
    if args.action == "plan":
        out = training_job.plan_training_job(
            args.dataset, args.job, params_b=args.params_b, weight_dtype=args.weight_dtype,
            optimizer=args.optimizer, trainable_fraction=args.trainable_fraction,
            available_gib=args.available_gib)
    else:
        out = training_job.verify_training_job(args.job, args.dataset)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
