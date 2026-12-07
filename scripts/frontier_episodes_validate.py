#!/usr/bin/env python3
"""Validate a certified frontier episode JSONL (splits, duplicates, certificates)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning import frontier_episodes as episodes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--manifest-out", default="")
    args = parser.parse_args()
    report = episodes.validate_jsonl(args.path)
    print(json.dumps(report, indent=2))
    if args.manifest_out:
        Path(args.manifest_out).write_text(json.dumps(episodes.dataset_manifest(args.path), indent=2) + "\n")
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
