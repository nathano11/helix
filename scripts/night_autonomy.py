"""Night autonomy: the model decides what to do and drives the harness.

Full self-directed mode (the default): every cycle the live model is told
to decide the most useful next action itself, call the tools it needs, and
keep working autonomously - no human in the loop, no fabrication. The menu
mode is the old rotating bounded-task fallback. Both run through the same
validated, measured, strict-improvement gates as the daytime surface.

Settings drive the driver every cycle (lazy import of qwen_learning.settings,
apply_to_environ first; HELIX_* env/default fallback when the module is
unavailable):

  autonomy_enabled  on by default; off logs {"paused":true} and sleeps 30s
                    without any model calls until it is turned back on
  autonomy_mode     "full" (default) or "menu"
  autonomy_cycles   0 = unlimited (default); >0 runs that many cycles
  autonomy_sleep    seconds between cycles, default 180, bounded 10..3600
  company_mode      when on, the prompt carries the company contract: the
                    model is the boss of a small distributed hierarchy and
                    may delegate through the instance/company harness tools
  company_workers   on by default; off skips the bounded systemd worker
                    reconcile step (the worker driver itself also refuses when
                    it is off)

Every cycle appends one honest JSON line: at, mode, status, answer excerpt,
the bounded harness_rounds from the workflow result, the receipt status,
whether any company/instance tool ran, and the bounded company_workers
reconcile summary (desired/active/started/stopped counts and honest errors).
Nothing here fabricates anything; the log is the record. The per-cycle block
is crash-proof: a cycle failure is logged and the driver keeps going.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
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

DEFAULT_SLEEP = 180
MIN_SLEEP, MAX_SLEEP = 10, 3600
PAUSED_SLEEP = 30
MAX_CYCLES = 10000
ANSWER_CHARS = 2000
PROMPT_LOG_CHARS = 1200
ROUND_CHARS = 600
MAX_ROUNDS = 8
ERROR_CHARS = 300
RECONCILE_TIMEOUT = 30
COMPANY_TOOL_RE = re.compile(r"(instance|company|project)", re.IGNORECASE)

FULL_DIRECTIVE = (
    "Full self-directed autonomy. Decide the most useful next action for this "
    "harness yourself, then call the tools you need and keep working "
    "autonomously for as long as you choose. Do not ask the human for "
    "instructions or permission; the human is not watching this cycle. Never "
    "fabricate a tool result, a measurement, a verification, or a document: "
    "every claim must come from a tool receipt or from files you actually read. "
    "The whole harness is available: long-term goals, organism memory, web "
    "search, the factorization band, self-tuning proposals and applications, "
    "grading, the quantum wing, company/instances coordination, skills, "
    "declared tools, extensions, and the docs (harness_doc reads them). If the "
    "action you chose needs a tool that is not in your tool list, say so and "
    "pick another useful action instead of inventing the result."
)

COMPANY_CONTRACT = (
    "Company contract: you are the boss of a small distributed hierarchy. "
    "When delegation helps, use the instance/company harness tools to spawn "
    "workers and assign bounded tasks. Workers are named raw instances: each "
    "is a blank organism with its own state directory that learns only from "
    "its own verified receipts. Keep the company bounded (at most three tiers "
    "and eight members), assign bounded tasks, and never claim a worker "
    "finished something it did not report."
)

_TRUTHY = {"1", "true", "on", "yes", "enabled"}
_FALSY = {"0", "false", "off", "no", "disabled", ""}
_MISSING = object()


# ---------------------------------------------------------------------------
# Settings: lazy import of the fixed API (enabled/get, apply_to_environ when
# present), with the HELIX_<SWITCH> environment/default fallback on ImportError.
# ---------------------------------------------------------------------------
def _settings_module():
    """The registry module, or None when it is unavailable. A missing file is
    the normal env/default fallback; a half-written one (SyntaxError during an
    operator edit) falls back rather than crashing the driver."""
    try:
        return importlib.import_module("qwen_learning.settings")
    except (ImportError, SyntaxError):
        return None


def _env_bool(name, default):
    raw = os.environ.get("HELIX_" + name.upper())
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def _setting_enabled(module, name, default, state_dir=None):
    if module is not None:
        getter = getattr(module, "enabled", None)
        if callable(getter):
            try:
                return bool(getter(name, state_dir))
            except TypeError:
                try:
                    return bool(getter(name))
                except (AttributeError, KeyError, TypeError, ValueError, OSError):
                    pass
            except (AttributeError, KeyError, ValueError, OSError):
                pass
    return _env_bool(name, default)


def _setting_value(module, name, state_dir, default):
    if module is not None:
        getter = getattr(module, "get", None)
        if callable(getter):
            value = _MISSING
            try:
                value = getter(name, state_dir)
            except TypeError:
                try:
                    value = getter(name)
                except (AttributeError, KeyError, TypeError, ValueError, OSError):
                    value = _MISSING
            except (AttributeError, KeyError, ValueError, OSError):
                value = _MISSING
            if value is not _MISSING and value is not None:
                return value
    raw = os.environ.get("HELIX_" + name.upper())
    if raw is not None:
        return raw
    return default


def _as_int(value, default, low, high):
    if type(value) is bool:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(number, high))


def settings_snapshot(state_dir) -> dict:
    """The autonomy switches for the next cycle (settings first, env/default
    fallback). qwen_learning.settings.apply_to_environ is called before any
    read when that optional API exists."""
    module = _settings_module()
    if module is not None:
        apply_to_environ = getattr(module, "apply_to_environ", None)
        if callable(apply_to_environ):
            try:
                apply_to_environ(str(state_dir))
            except (OSError, ValueError, TypeError):
                pass  # the env/default fallback below still governs
    enabled = _setting_enabled(module, "autonomy_enabled", True, state_dir)
    mode_value = _setting_value(module, "autonomy_mode", state_dir, "full")
    cycles_value = _setting_value(module, "autonomy_cycles", state_dir, 0)
    sleep_value = _setting_value(module, "autonomy_sleep", state_dir, DEFAULT_SLEEP)
    company_mode = _setting_enabled(module, "company_mode", True, state_dir)
    company_workers = _setting_enabled(module, "company_workers", True, state_dir)
    mode_name = str(mode_value).strip().lower()
    if mode_name not in ("full", "menu"):
        mode_name = "full"
    return {"enabled": enabled, "mode": mode_name,
            "cycles": _as_int(cycles_value, 0, 0, MAX_CYCLES),
            "sleep": _as_int(sleep_value, DEFAULT_SLEEP, MIN_SLEEP, MAX_SLEEP),
            "company_mode": company_mode,
            "company_workers": company_workers}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def build_prompt(cycle, *, mode="full", company_mode=False) -> str:
    """The per-cycle instruction: self-directed full mode (default) or the
    old bounded menu rotation; plus the company contract when company mode
    is on."""
    if mode == "menu":
        task = MENU[(max(1, int(cycle)) - 1) % len(MENU)]
        prompt = (f"Night optimization cycle {cycle}: {task} "
                  "Call the relevant harness tool FIRST, then answer from its "
                  "result. Be terse and exact.")
    else:
        prompt = (f"Night autonomy cycle {cycle} (full self-directed mode). "
                  + FULL_DIRECTIVE)
    if company_mode:
        prompt += " " + COMPANY_CONTRACT
    return prompt


# ---------------------------------------------------------------------------
# Bounded logging helpers
# ---------------------------------------------------------------------------
def _bounded_result(payload):
    try:
        encoded = json.dumps(payload, default=str)
    except (TypeError, ValueError, RecursionError):
        encoded = "null"
    if len(encoded) <= ROUND_CHARS:
        return payload
    return {"truncated": True, "text": encoded[:ROUND_CHARS]}


def _bounded_rounds(rounds):
    evidence = []
    if not isinstance(rounds, list):
        return evidence
    for item in rounds[:MAX_ROUNDS]:
        if not isinstance(item, dict):
            continue
        tool = item.get("tool")
        evidence.append({"tool": str(tool)[:80] if tool is not None else None,
                         "result": _bounded_result(item.get("result"))})
    return evidence


def _company_actions(rounds):
    actions = set()
    for item in rounds:
        tool = item.get("tool")
        if isinstance(tool, str) and COMPANY_TOOL_RE.search(tool):
            actions.add(tool[:80])
    return sorted(actions)


def _cycle_fields(result) -> dict:
    if not isinstance(result, dict):
        return {"status": "tool_driven", "answer": "", "harness_rounds": [],
                "receipt_status": None, "company_action": False,
                "company_actions": []}
    rounds = _bounded_rounds(result.get("harness_rounds"))
    actions = _company_actions(rounds)
    receipt = result.get("receipt")
    receipt_status = receipt.get("status") if isinstance(receipt, dict) else None
    status = result.get("status")
    answer = result.get("answer")
    return {"status": status if isinstance(status, str) else "tool_driven",
            "answer": answer[:ANSWER_CHARS] if isinstance(answer, str) else "",
            "harness_rounds": rounds, "receipt_status": receipt_status,
            "company_action": bool(actions), "company_actions": actions}


def _append_log(log_path, entry) -> None:
    try:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(log_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, separators=(",", ":"),
                                    sort_keys=True, default=str) + "\n")
    except (OSError, TypeError, ValueError):
        print(json.dumps({"log_error": True}), flush=True)


def _sleep(seconds) -> None:
    time.sleep(seconds)


def _make_work(state_dir, base_url, model):
    from qwen_learning import foreground
    from qwen_learning.workflow import Workflow
    from qwen_learning.client import LocalClient
    # Every model call of a cycle waits for people who are chatting, and one
    # that is already generating gives the model back when a chat starts.
    return Workflow(str(state_dir), client=foreground.yielding(LocalClient(base_url, model), state_dir))


# ---------------------------------------------------------------------------
# Company workers: reconcile systemd to the roster, bounded and never fatal
#
# The roster in company.json says which worker processes SHOULD exist. The
# reconcile helper below runs scripts/company_reconcile.py in a subprocess
# with a hard 30s timeout (no shell) and folds its one JSON summary into a
# small, bounded field for the cycle log. Reconcile failure is recorded
# honestly and can never raise, block, or change the cycle's own status.
# ---------------------------------------------------------------------------
def _bounded_company_workers(summary) -> dict:
    """A small JSON-safe view of the reconcile summary for the cycle log."""
    if not isinstance(summary, dict):
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0, "error": "reconcile returned no summary"}
    bounded = {"ok": bool(summary.get("ok")),
               "skipped": bool(summary.get("skipped")),
               "dry_run": bool(summary.get("dry_run"))}
    for key in ("desired", "active", "started", "stopped", "errors"):
        value = summary.get(key)
        bounded[key] = len(value) if isinstance(value, list) else 0
    errors = summary.get("errors")
    if isinstance(errors, list) and errors:
        bounded["error_sample"] = [str(item)[:160] for item in errors[:2]]
    if isinstance(summary.get("reason"), str):
        bounded["reason"] = summary["reason"][:200]
    if isinstance(summary.get("error"), str):
        bounded["error"] = summary["error"][:200]
    return bounded


def _skipped_workers(reason) -> dict:
    return {"ok": True, "skipped": True, "dry_run": False,
            "desired": 0, "active": 0, "started": 0, "stopped": 0,
            "errors": 0, "reason": str(reason)[:200]}


def _run_company_reconcile(state_dir, snapshot) -> dict:
    """Bounded one-shot reconcile via subprocess; returns a summary dict.

    Gated by the same switches the worker driver reads: company_mode off is
    flat coordination (no roster to supervise), company_workers off means the
    operator disabled the worker layer. Any failure degrades to an honest
    {"ok": false, "error": ...} and never raises."""
    if not snapshot.get("company_mode"):
        return _skipped_workers("company_mode off")
    if not snapshot.get("company_workers"):
        return _skipped_workers("company_workers off")
    script = Path(__file__).resolve().parents[1] / "scripts" / "company_reconcile.py"
    if not script.is_file():
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0, "error": "scripts/company_reconcile.py is missing"}
    try:
        completed = subprocess.run(
            [sys.executable, str(script), "--state", str(state_dir), "--json"],
            capture_output=True, text=True, timeout=RECONCILE_TIMEOUT,
            check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0,
                "error": "reconcile timed out after " + str(RECONCILE_TIMEOUT) + "s"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0,
                "error": type(exc).__name__ + ": " + str(exc)[:200]}
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0,
                "error": ("reconcile exited " + str(completed.returncode)
                          + (": " + detail[:200] if detail else ""))}
    lines = [line for line in (completed.stdout or "").splitlines() if line.strip()]
    parsed = None
    if lines:
        try:
            parsed = json.loads(lines[-1])
        except ValueError:
            parsed = None
    if not isinstance(parsed, dict):
        return {"ok": False, "skipped": False, "dry_run": False,
                "desired": 0, "active": 0, "started": 0, "stopped": 0,
                "errors": 0, "error": "reconcile output was not one JSON summary"}
    return parsed


def _bounded_cycles(value):
    return _as_int(value, 0, 0, MAX_CYCLES)


def _run_learning_loops_tick(state_dir, cycle, *, entry_status="answered",
                             mode="full", elapsed_ms=0.0) -> dict:
    """Bounded, crash-isolated learning-loops tick after an active autonomy cycle.

    Records the real autonomy cycle outcome into ActionLog (feeding
    action-learning) and executes all six gated learning loops without ever
    bypassing a gate or changing the cycle's own status.
    """
    from qwen_learning.agent import ActionLog
    from qwen_learning.learning_loops import compact_cycle_summary, run_learning_loops_tick

    try:
        outcome = "ok" if entry_status in ("answered", "verified", "completed", "tool_driven") else "error"
        ActionLog(Path(state_dir)).record(
            "autonomy_cycle",
            {"cycle": int(cycle), "mode": str(mode)[:32]},
            outcome,
            f"status={entry_status}",
            float(elapsed_ms),
        )
    except (OSError, TypeError, ValueError):
        pass
    report = run_learning_loops_tick(
        state_dir,
        cycle=int(cycle),
        generations=1,
        population=4,
        max_nodes=4,
        timeout_ms=2_000,
        max_evaluations=50_000,
    )
    return compact_cycle_summary(report)


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------
def run(state_dir, base_url: str, model: str, cycles=None, sleep_s=None) -> None:
    """Run autonomy cycles until a finite cycle budget ends or the process
    stops. settings are re-read every cycle; the optional cycles/sleep
    arguments are explicit operator overrides."""
    state_dir = Path(state_dir)
    work = _make_work(state_dir, base_url, model)
    log_path = state_dir / "night-autonomy.jsonl"
    override_cycles = None if cycles is None else _bounded_cycles(cycles)
    override_sleep = (None if sleep_s is None
                      else _as_int(sleep_s, DEFAULT_SLEEP, MIN_SLEEP, MAX_SLEEP))
    cycle = 0
    while True:
        # Yield to foreground inference (benchmark/chat) before a new cycle.
        from qwen_learning import foreground
        foreground.wait(state_dir, max_wait=60.0)
        snapshot = settings_snapshot(state_dir)
        cycle += 1
        effective_cycles = (override_cycles if override_cycles is not None
                            else snapshot["cycles"])
        if not snapshot["enabled"]:
            entry = {"at": int(time.time()), "cycle": cycle,
                     "mode": snapshot["mode"], "status": "paused",
                     "paused": True, "answer": "", "harness_rounds": [],
                     "receipt_status": None, "company_action": False,
                     "company_actions": [],
                     "company_workers": _skipped_workers("autonomy paused"),
                     "learning_loops": {"ok": True, "skipped": True,
                                        "reason": "autonomy paused"}}
            _append_log(log_path, entry)
            print(json.dumps({"cycle": cycle, "status": "paused",
                              "mode": snapshot["mode"]},
                             separators=(",", ":")), flush=True)
            if effective_cycles and cycle >= effective_cycles:
                return
            _sleep(PAUSED_SLEEP)
            continue
        prompt = build_prompt(cycle, mode=snapshot["mode"],
                              company_mode=snapshot["company_mode"])
        cycle_started = time.perf_counter()
        entry = {"at": int(time.time()), "cycle": cycle,
                 "mode": snapshot["mode"], "status": "error",
                 "prompt": prompt[:PROMPT_LOG_CHARS], "answer": "",
                 "harness_rounds": [], "receipt_status": None,
                 "company_action": False, "company_actions": []}
        try:
            result = work.run_auto(prompt)
            entry.update(_cycle_fields(result))
        except Exception as exc:  # noqa: BLE001 - a bad cycle is logged, never fatal
            entry["status"] = "error"
            entry["error"] = str(exc)[:ERROR_CHARS]
        # After the cycle's company action, converge the supervised worker
        # processes to the roster. Bounded, gated, and never fatal: a failure
        # is recorded as an honest field, not a new cycle status.
        try:
            reconcile_summary = _run_company_reconcile(state_dir, snapshot)
        except Exception as exc:  # noqa: BLE001 - reconcile can never kill a cycle
            reconcile_summary = {"ok": False,
                                 "error": type(exc).__name__ + ": "
                                          + str(exc)[:200]}
        entry["company_workers"] = _bounded_company_workers(reconcile_summary)
        # Tick HELIX's six gated learning loops (action_learning, memory_policy,
        # episode_priors, champion_chains, combo_policy + int8, live_ab).
        # Bounded, strictly gated, and never fatal to the autonomy cycle.
        try:
            entry["learning_loops"] = _run_learning_loops_tick(
                state_dir, cycle, entry_status=entry["status"],
                mode=snapshot["mode"],
                elapsed_ms=(time.perf_counter() - cycle_started) * 1000.0)
        except Exception as exc:  # noqa: BLE001 - learning loops never kill a cycle
            entry["learning_loops"] = {"ok": False,
                                       "error": type(exc).__name__ + ": "
                                                + str(exc)[:200]}
        _append_log(log_path, entry)
        print(json.dumps({"cycle": cycle, "status": entry["status"],
                          "mode": entry["mode"],
                          "tools": len(entry["harness_rounds"]),
                          "company": entry["company_action"],
                          "workers": entry["company_workers"]["started"]
                          + entry["company_workers"]["stopped"]},
                         separators=(",", ":")), flush=True)
        if effective_cycles and cycle >= effective_cycles:
            return
        sleep_value = (override_sleep if override_sleep is not None
                       else snapshot["sleep"])
        _sleep(sleep_value)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Night autonomy: the model drives the harness")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--cycles", type=int, default=None,
                        help="operator override; the autonomy_cycles setting is 0=unlimited by default")
    parser.add_argument("--sleep", type=int, default=None,
                        help="operator override; the autonomy_sleep setting (180s, bounded 10..3600) otherwise")
    args = parser.parse_args()
    run(Path(args.state), args.base_url, args.model, cycles=args.cycles,
        sleep_s=args.sleep)
