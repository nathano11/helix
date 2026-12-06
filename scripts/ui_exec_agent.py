"""The operator-side exec bridge: run beside the UI on YOUR machine.
Polls the harness queue, executes requested commands locally in your
session, posts results back. ask-mode commands pause for your y/N;
--auto runs them unattended. The activity indicator shows busy while a
command executes."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8094")
    parser.add_argument("--token", required=True)
    parser.add_argument("--auto", action="store_true",
                        help="run ask-mode commands without prompting")
    args = parser.parse_args()
    print(f"exec bridge -> {args.url} (auto={args.auto}); Ctrl-C to stop", flush=True)
    while True:
        try:
            request = urllib.request.Request(
                args.url + "/api/exec/poll?target=ui",
                headers={"X-Qwen-Token": args.token})
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read())
            item = payload.get("request")
            if item is None:
                time.sleep(3)
                continue
            print(f"[{item['id']}] {item['command'][:120]}", flush=True)
            if item.get("mode") == "ask" and not args.auto:
                answer = input("  approve? y/N: ").strip().lower()
                if answer != "y":
                    _submit(args, item["id"], {"exit_code": -1, "stdout": "", "stderr": "denied by operator"})
                    continue
            try:
                proc = subprocess.run(item["command"], shell=True,
                                      capture_output=True, timeout=300,
                                      text=True, encoding="utf-8", errors="replace")
                result = {"exit_code": proc.returncode,
                          "stdout": proc.stdout[:32000], "stderr": proc.stderr[:32000]}
            except subprocess.TimeoutExpired:
                result = {"exit_code": -1, "stdout": "", "stderr": "timeout after 300s"}
            _submit(args, item["id"], result)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            print("bridge error:", str(exc)[:120], flush=True)
            time.sleep(5)


def _submit(args, request_id, result):
    body = json.dumps({"id": request_id, "result": result}).encode()
    request = urllib.request.Request(args.url + "/api/exec/result", data=body,
                                     headers={"X-Qwen-Token": args.token,
                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30):
        pass


if __name__ == "__main__":
    sys.exit(main())
