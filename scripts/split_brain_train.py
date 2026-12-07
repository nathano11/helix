#!/usr/bin/env python3
"""2-Node Local Split-Brain Training Driver (RTX 5090 Actor/Oracle <-> DGX Spark 128 GB Learner).

Stages:
  status      Report Node A (RTX 5090 + Reimann oracle) & Node B (DGX Spark) readiness
  controller  Stage 1: Fit & int2-export the 250k-feature sparse sieve/skew controller
  episodes    Stage 2: Generate certified train/val/frozen_eval episodes with SHA-256 isolation
  rlvr        Stage 3: Run one bounded RLVR rollout group + GRPO advantage batch push to Spark
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.split_brain_trainer import (
    SparkLearnerBridge,
    SparseSieveController,
    assert_split_disjoint,
    cluster_status,
    collect_grpo_rollout_group,
    default_solver_params,
    generate_split_corpus,
    grpo_policy_step,
    run_oracle_episode,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="state")
    parser.add_argument("--stage", choices=["status", "controller", "episodes", "rlvr"], default="status")
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--spark-url", default=None)
    args = parser.parse_args(argv)

    if args.stage == "status":
        print(json.dumps(cluster_status(args.state), indent=2, sort_keys=True))
        return 0

    if args.stage == "episodes":
        train = generate_split_corpus("train", bits=args.bits, count=args.count, seed=1)
        val = generate_split_corpus("val", bits=args.bits, count=max(2, args.count // 4), seed=2)
        frozen = generate_split_corpus("frozen_eval", bits=args.bits, count=max(2, args.count // 4), seed=3)
        manifest = assert_split_disjoint(
            [x["n"] for x in train], [x["n"] for x in val], [x["n"] for x in frozen]
        )
        out_dir = Path(args.state) / "split-brain" / "episodes"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {"manifest": manifest, "splits": {}}
        for name, items in (("train", train), ("val", val), ("frozen_eval", frozen)):
            eps = [run_oracle_episode(it["n"], engine="siqs") for it in items]
            path = out_dir / f"{name}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for ep in eps:
                    fh.write(json.dumps(ep, separators=(",", ":"), sort_keys=True) + "\n")
            summary["splits"][name] = {
                "total": len(eps),
                "certified": sum(1 for e in eps if e["certified_exact"]),
                "path": str(path),
            }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.stage == "controller":
        train = generate_split_corpus("train", bits=args.bits, count=max(8, args.count), seed=1)
        val = generate_split_corpus("val", bits=args.bits, count=max(4, args.count // 3), seed=2)
        train_eps = [e for e in (run_oracle_episode(it["n"], engine="siqs") for it in train) if e["certified_exact"]]
        val_eps = [e for e in (run_oracle_episode(it["n"], engine="siqs") for it in val) if e["certified_exact"]]
        ctrl = SparseSieveController(args.state)
        report = ctrl.fit(train_eps, val_eps)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.stage == "rlvr":
        train = generate_split_corpus("train", bits=args.bits, count=max(2, args.count), seed=10)
        rng = random.Random(42)

        def local_actor(_prompt: str, g: int):
            base = default_solver_params(train[0]["n"])
            out = []
            for idx in range(g):
                fb_k = max(1.0, base["fb_size_k"] * (0.75 + 0.15 * (idx % 4)))
                out.append({
                    "action": {"engine": "siqs", **base, "fb_size_k": round(fb_k, 3),
                               "fb_size": int(round(fb_k * 1000))},
                    "logprob": round(-0.5 - 0.05 * rng.random(), 4),
                })
            return out

        groups = [
            collect_grpo_rollout_group(it["n"], actor_fn=local_actor, group_size=args.group_size)
            for it in train[:4]
        ]
        bridge = SparkLearnerBridge(args.state, spark_url=args.spark_url)
        push_report = bridge.push_rollout_batch(groups, step=1)
        step_report = grpo_policy_step(groups, {"siqs": 0.0, "gnfs": 0.0, "spsc": 0.0})
        print(json.dumps({"push": push_report, "grpo_step": step_report}, indent=2, sort_keys=True))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
