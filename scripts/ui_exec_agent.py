"""The operator-side exec bridge: run beside the UI on YOUR machine.
Polls the harness queue, executes requested commands locally in your
session, posts results back. ask-mode commands pause for your y/N;
--auto runs them unattended. The activity indicator shows busy while a
command executes.

Once HELIX has accounts, the queue belongs to operators: run this on the
HELIX machine itself, or pass --user with an operator's name from another
machine (the password is asked for here, never taken from the command line)."""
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
    parser.add_argument("--user", default=None,
                        help="operator account to sign in as (needed from another machine once accounts exist)")
    args = parser.parse_args()
    args.session = {}
    password = None
    if args.user:
        import getpass
        password = getpass.getpass(f"password for {args.user}: ")
        _sign_in(args, password)
    print(f"exec bridge -> {args.url} (auto={args.auto}); Ctrl-C to stop", flush=True)
    while True:
        try:
            request = urllib.request.Request(
                args.url + "/api/exec/poll?target=ui", headers=_headers(args))
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    payload = json.loads(response.read())
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and password is not None:
                    _sign_in(args, password)  # the session ran out: sign in again
                    continue
                if exc.code in (401, 403):
                    print("bridge error: HELIX wants an operator here; pass --user NAME", flush=True)
                    time.sleep(15)
                    continue
                raise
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


def _headers(args, body=False):
    headers = {"X-Qwen-Token": args.token, **args.session}
    if body:
        headers["Content-Type"] = "application/json"
    return headers


def _sign_in(args, password):
    body = json.dumps({"name": args.user, "password": password}).encode()
    request = urllib.request.Request(args.url + "/api/user/login", data=body,
                                     headers={"X-Qwen-Token": args.token,
                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read())
    args.session = {"X-Qwen-User": str(result["user"]), "X-Qwen-Session": str(result["token"])}


def _submit(args, request_id, result):
    body = json.dumps({"id": request_id, "result": result}).encode()
    request = urllib.request.Request(args.url + "/api/exec/result", data=body,
                                     headers=_headers(args, body=True))
    with urllib.request.urlopen(request, timeout=30):
        pass


if __name__ == "__main__":
    sys.exit(main())
