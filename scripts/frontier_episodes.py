#!/usr/bin/env python3
"""Export certified frontier episodes for the 2-node split-brain trainer.

Node A runs this; Node B consumes the JSONL. Every positive reward re-checks
the certificate locally before it is written.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning import frontier_episodes as episodes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("gnfs", "batch_gcd"), default="gnfs")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--bits", type=int, default=60, help="semiprime size for GNFS episodes")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--budget", type=float, default=60.0)
    parser.add_argument("--out", default="state/frontier-episodes.jsonl")
    args = parser.parse_args()
    if not 1 <= args.count <= 500:
        parser.error("--count must be 1..500")
    records = []
    if args.engine == "gnfs":
        for index in range(args.count):
            n = episodes.generate_semiprime(args.bits, seed=args.seed + index)
            records.append(episodes.gnfs_episode(n, budget_s=args.budget))
    else:
        rng = random.Random(args.seed)
        base = episodes._prime(20, rng)
        for index in range(args.count):
            q1 = episodes._prime(20, rng)
            q2 = episodes._prime(20, rng)
            records.append(episodes.batch_gcd_episode([base * q1, base * q2, q1 * q2]))
    summary = episodes.write_jsonl(args.out, records)
    print(json.dumps(summary, indent=2))
    print(json.dumps([{k: r.get(k) for k in ("engine", "split", "reward", "verification_reason")}
                      for r in records], indent=2))
    return 0 if all(r.get("reward") == 1.0 for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
