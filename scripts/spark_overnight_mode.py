#!/usr/bin/env python3
"""Overnight Persistent Learning Launcher for DGX Spark (or PC) with Toggleable Companion Anchor.

Runs bounded, receipt-verified learning + reversible environment-customization cycles overnight,
automatically pruning duplicate goals and checking in periodically with a persistent companion
agent (toggleable via `--companion on|off`) so the model never drifts alone.

Usage:
  python scripts/spark_overnight_mode.py --state /home/nollspark/helix-state \
      --base-url http://127.0.0.1:8091 --model qwen4-35b-a3b \
      --companion on --checkin-every 3 --sleep-s 180
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", required=True, help="HELIX state dir (e.g. /home/nollspark/helix-state)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8091", help="Upstream OpenAI-compatible model URL")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--companion", choices=("on", "off"), default="on", help="Toggle overnight anti-drift companion")
    ap.add_argument("--checkin-every", type=int, default=3, help="Companion check-in cadence (cycles)")
    ap.add_argument("--allow-env-customization", action="store_true", default=True)
    ap.add_argument("--sleep-s", type=float, default=180.0, help="Pause between autonomous cycles")
    ap.add_argument("--max-cycles", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--once", action="store_true", help="Run a single cycle + check-in and exit")
    args = ap.parse_args(argv)

    from qwen_learning.client import LocalClient
    from qwen_learning.overnight_companion import (
        load_companion_config,
        prune_duplicate_goals,
        run_companion_checkin,
        save_companion_config,
        toggle_companion,
    )

    state_dir = Path(args.state)
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = toggle_companion(
        state_dir,
        enabled=(args.companion == "on"),
        checkin_every_cycles=args.checkin_every,
        allow_env_customization=args.allow_env_customization,
    )
    pruned = prune_duplicate_goals(state_dir)
    print(json.dumps({"event": "overnight_start", "companion": cfg["enabled"], "pruned_goals": pruned}), flush=True)

    client = LocalClient(args.base_url, args.model)
    cycle = 0
    while True:
        cycle += 1
        live_cfg = load_companion_config(state_dir)
        live_cfg["cycle_count"] = int(live_cfg.get("cycle_count", 0)) + 1
        save_companion_config(state_dir, live_cfg)

        focus = (
            "Self-improvement & reversible environment/tool customization"
            if live_cfg.get("allow_env_customization", True)
            else "Verified learning & benchmark mastery"
        )
        summary = f"Overnight cycle {cycle}: verified state hygiene and ready for scheduled skill/tool study."
        try:
            resp = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are HELIX in overnight persistent learning mode. Pick ONE small, concrete, "
                            "measurable improvement (a math/coding skill, a SIGIL kernel optimization idea, "
                            "or a clean reversible tool/workflow refinement). Never duplicate past goals. "
                            "Reply concisely with: Focus, Action, Verification."
                        ),
                    },
                    {"role": "user", "content": f"Overnight cycle #{cycle}. Propose and summarize one verified step."},
                ],
                max_tokens=320,
                temperature=0.5,
            )
            choices = resp.get("choices") if isinstance(resp, dict) else None
            if isinstance(choices, list) and choices:
                summary = str(((choices[0] or {}).get("message") or {}).get("content") or summary).strip()
        except Exception as exc:
            summary = f"Cycle {cycle} upstream busy/skipped: {str(exc)[:160]}"

        print(json.dumps({"event": "cycle_done", "cycle": cycle, "summary": summary[:280]}), flush=True)

        cadence = max(1, int(live_cfg.get("checkin_every_cycles", args.checkin_every)))
        if live_cfg.get("enabled", True) and (cycle == 1 or cycle % cadence == 0):
            chk = run_companion_checkin(
                state_dir,
                summary=summary,
                current_focus=focus,
                client=client,
                auto_prune_goals=True,
            )
            print(json.dumps({"event": "companion_checkin", "result": chk}, ensure_ascii=False), flush=True)

        if args.once or (args.max_cycles > 0 and cycle >= args.max_cycles):
            break
        time.sleep(max(5.0, float(args.sleep_s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
