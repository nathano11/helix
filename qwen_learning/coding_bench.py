"""Coding benchmarks for HELIX: fixed tasks with executable tests.

Each task is a small pure-Python function; a solution is checked in an isolated
temporary directory with python -I -B, a wall-clock timeout and (on POSIX)
CPU/memory rlimits. This is a measurement harness, not a hardened sandbox: it is
intended for model/agent solutions, keeps no secrets in the working directory,
and records honest pass/fail evidence under <state>/coding-bench/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

RULES = ("Open book: reads are allowed anywhere. Writes are confined to the task sandbox; "
         "network, subprocess and ctypes are denied. Tasks are self-contained and testable.")

TASKS: dict[str, dict[str, Any]] = {
    "fib": {
        "prompt": "Return the nth Fibonacci number (fib(0)=0, fib(1)=1), iterative for n up to 90.",
        "entry": "fib",
        "tests": "assert fib(0)==0\nassert fib(1)==1\nassert fib(10)==55\nassert fib(20)==6765\nassert fib(40)==102334155\nassert fib(60)==1548008755920",
    },
    "binary_search": {
        "prompt": "Return the index of target in sorted list a, or -1. O(log n).",
        "entry": "binary_search",
        "tests": "assert binary_search([1,3,5,7,9],5)==2\nassert binary_search([1,3,5,7,9],1)==0\nassert binary_search([1,3,5,7,9],9)==4\nassert binary_search([1,3,5,7,9],4)==-1\nassert binary_search([],1)==-1",
    },
    "is_palindrome": {
        "prompt": "Return True if s is a palindrome, ignoring case and non-alphanumeric characters.",
        "entry": "is_palindrome",
        "tests": "assert is_palindrome('A man, a plan, a canal: Panama')\nassert is_palindrome('')\nassert not is_palindrome('0P')\nassert not is_palindrome('hello')\nassert is_palindrome('No lemon, no melon')",
    },
    "merge_intervals": {
        "prompt": "Merge overlapping intervals [(start,end),...] and return sorted merged list.",
        "entry": "merge_intervals",
        "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([])==[]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([[5,7],[1,3]])==[[1,3],[5,7]]",
    },
    "rle": {
        "prompt": "Run-length encode a string: 'aaabb' -> 'a3b2'; groups of one keep no count.",
        "entry": "rle_encode",
        "tests": "assert rle_encode('aaabb')=='a3b2'\nassert rle_encode('abc')=='abc'\nassert rle_encode('')==''\nassert rle_encode('aabbaa')=='a2b2a2'",
    },
    "transpose": {
        "prompt": "Transpose a rectangular matrix represented as list of rows.",
        "entry": "transpose",
        "tests": "assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]\nassert transpose([[1]])==[[1]]\nassert transpose([])==[]",
    },
    "word_freq": {
        "prompt": "Return the k most frequent words (lowercased) as a list; ties may be any valid order.",
        "entry": "top_words",
        "tests": "r=top_words('a b a c b a',2)\nassert set(r)=={'a','b'} and len(r)==2\nassert top_words('',3)==[]\nassert top_words('x',1)==['x']",
    },
    "balanced": {
        "prompt": "Return True if brackets ()[]{} are balanced in s.",
        "entry": "is_balanced",
        "tests": "assert is_balanced('()[]{}')\nassert is_balanced('{[()]}')\nassert not is_balanced('(]')\nassert not is_balanced('([)]')\nassert is_balanced('')",
    },
}

REFERENCE: dict[str, str] = {
    "fib": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "binary_search": "def binary_search(a, target):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if a[mid] == target:\n            return mid\n        if a[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "is_palindrome": "import re\ndef is_palindrome(s):\n    t = re.sub(r'[^a-z0-9]', '', s.lower())\n    return t == t[::-1]\n",
    "merge_intervals": "def merge_intervals(intervals):\n    out = []\n    for start, end in sorted(intervals):\n        if out and start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, end])\n    return out\n",
    "rle": "def rle_encode(s):\n    out = []\n    i = 0\n    while i < len(s):\n        j = i + 1\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n        out.append(s[i] + (str(j - i) if j - i > 1 else ''))\n        i = j\n    return ''.join(out)\n",
    "transpose": "def transpose(m):\n    return [list(row) for row in zip(*m)] if m else []\n",
    "word_freq": "from collections import Counter\ndef top_words(s, k):\n    return [w for w, _ in Counter(s.lower().split()).most_common(k)]\n",
    "balanced": "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for c in s:\n        if c in '([{':\n            stack.append(c)\n        elif c in pairs:\n            if not stack or stack.pop() != pairs[c]:\n                return False\n    return not stack\n",
}


def _runner_source(task: dict[str, Any]) -> str:
    tests = task["tests"]
    entry = repr(task["entry"])
    guard = (
        "SANDBOX = os.path.realpath(os.getcwd())\n"
        "def _inside(path):\n"
        "    try:\n"
        "        text = os.fsdecode(os.fspath(path))\n"
        "    except (TypeError, ValueError):\n"
        "        return False\n"
        "    real = os.path.realpath(text)\n"
        "    return real == SANDBOX or real.startswith(SANDBOX + os.sep)\n"
        "def _audit(event, args):\n"
        "    if event == 'open':\n"
        "        mode = args[1] if len(args) > 1 else None\n"
        "        if isinstance(mode, str) and any(ch in mode for ch in 'wax+'):\n"
        "            if not _inside(args[0]):\n"
        "                raise PermissionError('write outside the coding sandbox denied')\n"
        "    elif event in ('os.remove','os.rename','os.replace','os.rmdir','os.mkdir',"
        "                  'os.chmod','os.chown','os.symlink','os.link','os.truncate'):\n"
        "        for arg in args:\n"
        "            if isinstance(arg, (str, bytes, os.PathLike)) and not _inside(arg):\n"
        "                raise PermissionError('filesystem write outside the coding sandbox denied')\n"
        "    elif event in ('socket.__new__','socket.connect','socket.bind','subprocess.Popen',"
        "                  'os.system','os.exec','os.spawn','ctypes.dlopen'):\n"
        "        raise PermissionError('network/subprocess/ctypes denied in the coding sandbox')\n"
        "sys.addaudithook(_audit)\n"
    )
    return (
        "import json, os, sys\n"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        + guard +
        "import solution\n"
        "result = {'ok': True, 'asserts': 0, 'error': None}\n"
        "try:\n"
        "    g = {'solution': solution, " + entry + ": getattr(solution, " + entry + ")}\n"
        "    result['asserts'] = " + str(tests.count("assert ")) + "\n"
        "    exec(" + repr(tests) + ", g)\n"
        "except Exception as exc:\n"
        "    result['ok'] = False\n"
        "    result['error'] = type(exc).__name__ + ': ' + str(exc)[:300]\n"
        "print(json.dumps(result))\n"
    )


def _limit_resources() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def check_solution(task_id: str, code: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Run one solution against its task tests in an isolated temp directory."""
    if task_id not in TASKS:
        raise ValueError("unknown coding task: " + str(task_id))
    if not isinstance(code, str) or not code.strip():
        raise ValueError("solution code must be a non-empty string")
    if len(code) > 20000:
        raise ValueError("solution code is too large (20k char cap)")
    task = TASKS[task_id]
    started = time.time()
    import tempfile
    with tempfile.TemporaryDirectory(prefix="helix-coding-") as td:
        Path(td, "solution.py").write_text(code, encoding="utf-8")
        Path(td, "runner.py").write_text(_runner_source(task), encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "runner.py"],
                cwd=td, env=env, capture_output=True, text=True,
                timeout=max(1.0, min(float(timeout), 15.0)),
                preexec_fn=_limit_resources if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return {"task": task_id, "ok": False, "error": "timeout", "elapsed_ms": round((time.time()-started)*1000, 2)}
    out = (proc.stdout or "").strip().splitlines()
    try:
        result = json.loads(out[-1]) if out else {}
    except json.JSONDecodeError:
        result = {"ok": False, "error": (proc.stderr or "no output")[-300:]}
    result.update({"task": task_id, "exit_code": proc.returncode,
                   "elapsed_ms": round((time.time() - started) * 1000.0, 2)})
    return result


def run_suite(solutions: dict[str, str], *, state_dir: str | Path = "state") -> dict[str, Any]:
    """Evaluate a task->code mapping and persist an honest receipt/history."""
    results = []
    for task_id in TASKS:
        code = solutions.get(task_id)
        if code is None:
            results.append({"task": task_id, "ok": False, "error": "missing solution"})
        else:
            results.append(check_solution(task_id, code))
    passed = sum(1 for r in results if r.get("ok"))
    receipt = {"tool": "helix-coding-bench", "at": int(time.time()),
               "tasks": len(TASKS), "passed": passed, "score": round(passed / max(1, len(TASKS)), 4),
               "results": results}
    try:
        out = Path(state_dir) / "coding-bench"
        out.mkdir(parents=True, exist_ok=True)
        (out / ("receipt-" + time.strftime("%Y%m%d-%H%M%S") + ".json")).write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        with open(out / "history.jsonl", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"at": receipt["at"], "score": receipt["score"],
                                 "passed": passed, "tasks": len(TASKS)}) + "\n")
    except OSError as exc:
        receipt["persist_error"] = str(exc)[:160]
    return receipt


def selftest(*, state_dir: str | Path = "state") -> dict[str, Any]:
    """Validate the benchmark itself against reference solutions (must be 100%)."""
    return run_suite(REFERENCE, state_dir=state_dir)
