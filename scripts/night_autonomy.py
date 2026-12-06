"""Night autonomy: the model operates the harness through the gates.

Every cycle asks the live model to pick one bounded task from a rotating
menu and drive it through the harness control tools (search, tune, grade,
factor, study, observe). Every result is logged; every operation runs
through the same validated, measured, strict-improvement gates as the
daytime surface. Nothing here fabricates anything; cycles are bounded
and the log is the honest record.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root

MENU = [
    "Propose ONE self-tuning knob adjustment for the factorization band "
    "(use harness_tune_propose and then harness_tune_apply for siqs.max_a "
    "kind=integer_factorization band=bits:133-144); report the gate's answer.",
    "Factor the semiprime 10403 and report the verified receipt.",
    "Search the web for the latest record in integer factorization and summarize one result.",
    "Grab a camera frame with harness_observe and describe what you see.",
    "Propose a memory scoring change with harness_memory_propose and report the gate's answer.",
    "Run the quantum cost model for the 2048-bit target (harness_quantum sub=cost n=2^2047+1) and report the qubit estimate.",
    "Create a small long-term goal for the next night's optimization and report its id.",
    "Search the organism memory for 'verified' and summarize the top hit.",
]


def run(state_dir: Path, base_url: str, model: str, cycles: int, sleep_s: int) -> None:
    from qwen_learning.workflow import Workflow
    from qwen_learning.client import LocalClient
    work = Workflow(str(state_dir), client=LocalClient(base_url, model))
    log_path = state_dir / "night-autonomy.jsonl"
    for cycle in range(1, cycles + 1):
        task = MENU[(cycle - 1) % len(MENU)]
        prompt = (f"Night optimization cycle {cycle}: {task} "
                  "Call the relevant harness tool FIRST, then answer from its "
                  "result. Be terse and exact.")
        try:
            result = work.run_auto(prompt)
            if result.get("status") is None:
                result["status"] = "tool_driven"
            entry = {"at": int(time.time()), "cycle": cycle, "prompt": prompt,
                     "status": result.get("status"), "answer": str(result.get("answer", ""))[:2000],
                     "harness_rounds": [{"tool": r["tool"], "result": r["result"]}
                                        for r in result.get("harness_rounds", [])][:8],
                     "receipt_status": (result.get("receipt") or {}).get("status")
                     if isinstance(result.get("receipt"), dict) else None}
        except (OSError, ValueError, TimeoutError) as exc:
            entry = {"at": int(time.time()), "cycle": cycle, "prompt": prompt,
                     "status": "error", "error": str(exc)[:300]}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, separators=(",", ":"), sort_keys=True) + "\n")
        print(json.dumps({"cycle": cycle, "status": entry["status"],
                          "tools": len(entry.get("harness_rounds", []))}, separators=(",", ":")),
              flush=True)
        if cycle < cycles:
            time.sleep(max(10, min(int(sleep_s), 3600)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Night autonomy: the model drives the harness")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--cycles", type=int, default=120)
    parser.add_argument("--sleep", type=int, default=300)
    args = parser.parse_args()
    run(Path(args.state), args.base_url, args.model, args.cycles, args.sleep)
