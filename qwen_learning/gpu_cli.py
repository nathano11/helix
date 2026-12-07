"""Minimal entrypoint for the sandboxed GPU/torch tuning container.

The full HELIX CLI imports the agent/learning stack and its dependencies; the
GPU image only needs the two tuning modules, so this entrypoint keeps the image
small, the import graph tiny and the container run deterministic. The argument
surface matches the full CLI for the GPU commands:

  --state /state gpu-tune --suite small --repeats 3
  --state /state gpu-autotune --budget-s 120 --max-util 25 --wait-idle 300
  --state /state status

The package init is import-safe without the full agent/learning modules, so this
entrypoint works in the lean tuning image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helix-gpu-tuner")
    parser.add_argument("--state", default="state")
    sub = parser.add_subparsers(dest="command", required=True)

    tune = sub.add_parser("gpu-tune")
    tune.add_argument("--suite", choices=("small", "medium"), default="small")
    tune.add_argument("--repeats", type=int, default=3)
    tune.add_argument("--max-util", type=float, default=25.0)
    tune.add_argument("--wait-idle", type=float, default=120.0)

    auto = sub.add_parser("gpu-autotune")
    auto.add_argument("--budget-s", type=float, default=120.0)
    auto.add_argument("--max-util", type=float, default=25.0)
    auto.add_argument("--wait-idle", type=float, default=300.0)
    auto.add_argument("--repeats", type=int, default=3)
    auto.add_argument("--shapes", nargs="+", choices=("1024", "2048"),
                      default=["1024"], help="matmul shapes to sample")

    packed = sub.add_parser("int2-bench", help="Measure batched learner weight decoding")
    packed.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    packed.add_argument("--repeats", type=int, default=5)
    sub.add_parser("status")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "gpu-tune":
        from .gpu_tuner import run_suite
        result = run_suite(suite=args.suite, repeats=args.repeats,
                           state_dir=Path(args.state), max_util=args.max_util,
                           wait_idle_s=args.wait_idle)
    elif args.command == "gpu-autotune":
        from .gpu_autotune import run_autotune
        result = run_autotune(budget_s=args.budget_s, state_dir=Path(args.state),
                              max_util=args.max_util, wait_idle_s=args.wait_idle,
                              repeats=args.repeats, shapes=tuple(args.shapes))
    elif args.command == "int2-bench":
        from .torch_int2 import benchmark_int2
        result = benchmark_int2(args.device, args.repeats)
    else:
        from .gpu_tuner import _gpu_telemetry, torch_status
        result = {"torch": torch_status(), "gpu": _gpu_telemetry()}
    print(json.dumps(result, indent=2))
    return 1 if args.command == "int2-bench" and not result["ok"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
