#!/usr/bin/env python3
"""Build, verify, or accept a certified frontier episode bundle."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import split_brain


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("dataset")
    build.add_argument("bundle")
    verify = sub.add_parser("verify")
    verify.add_argument("bundle")
    accept = sub.add_parser("accept")
    accept.add_argument("bundle")
    accept.add_argument("dataset_dir")
    args = parser.parse_args()
    if args.action == "build":
        out = split_brain.build_bundle(args.dataset, args.bundle)
    elif args.action == "verify":
        out = split_brain.verify_bundle(args.bundle)
    else:
        out = split_brain.accept_bundle(args.bundle, args.dataset_dir)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
