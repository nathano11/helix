"""Autonomous company workers: claim one assignment, work bounded, reply.

A company worker is the executable other half of company mode. The boss
assigns a bounded task through the mailbox (company.assign); this module is
the process that actually picks it up:

  claim  one pending assignment from this instance's own inbox, oldest first
         (company.claim_work marks it "claimed" and the message read);
  work   a bounded model + harness-control-tools loop (default 4 rounds, hard
         cap 12; harness tools go through qwen_learning.harness_tools, the
         same gated handlers the commands use);
  reply  one mailbox message to the assigning member whose text starts with
         "[<assignment-id>] done: " followed by a bounded summary; then
         company.complete_assignment() - which refuses to mark completion
         without exactly that evidence;
  record bounded JSONL evidence in <state>/workers/<instance>/actions.jsonl
         (last 512 entries, atomic replace, tolerant reads).

Run it as a one-shot check

    python -m qwen_learning.worker --state ~/helix-state --instance NAME --once

or as the long-lived process underneath deploy/helix-worker@<instance>.service

    python -m qwen_learning.worker --state ~/helix-state --instance NAME --loop

Honest degradation is the point:

* when settings company_workers or company_mode are off, or the instance is
  not a company member, the driver REFUSES and exits 0 with one JSON object;
* when the model is unavailable or returns no usable answer, the worker sends
  NO done reply and does NOT mark the assignment complete: it releases the
  claim back to "assigned" so a later cycle can retry, and records the honest
  status "unavailable"/"incomplete";
* every loop is bounded (one assignment per cycle, 1..12 rounds, 1 assignment
  per claim, 5..3600 s sleep, 0..10000 cycles, capped JSONL evidence), and
  SIGTERM/SIGINT stop the loop cleanly between rounds/cycles.

Client construction is LocalClient(base_url, model) with CLI overrides; tests
inject a fake client, so the tests never touch the network. The worker's own
harness tool state is its raw instance state directory (memory, tuning and
learning stay isolated per instance); completion evidence goes to the real
company mailbox because this driver, not the model, sends it.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import tempfile
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Bounds. Nothing here may grow without one.
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "http://127.0.0.1:8091"
DEFAULT_MODEL = "qwen4-35b-a3b"
DEFAULT_ROUNDS = 4
MIN_ROUNDS, MAX_ROUNDS = 1, 12
DEFAULT_SLEEP = 30
MIN_SLEEP, MAX_SLEEP = 5, 3600
MAX_CYCLES = 10000
MAX_SUMMARY = 1000
MAX_ANSWER_CHARS = 20000
MAX_ERROR_CHARS = 300
MAX_PROMPT_CHARS = 8000
MAX_TOOL_NAME_CHARS = 80
MAX_TOOL_CALLS_PER_ROUND = 4
MAX_TOOL_RESULT_CHARS = 8000
MAX_TOOL_ROUNDS_LOGGED = 8
ACTIONS_CAP = 512
MAX_ACTION_BYTES = 4000
CLAIM_TTL_SECONDS = 600
TOOL_MAX_TOKENS = 1024
ANSWER_MAX_TOKENS = 1024

_TRUTHY = {"1", "true", "on", "yes", "enabled"}
_FALSY = {"0", "false", "off", "no", "disabled", ""}
_MISSING = object()


# ---------------------------------------------------------------------------
# Settings: the fixed lazy API is qwen_learning.settings.enabled/get with
# apply_to_environ when present. The import stays lazy (a mid-edit settings
# file must not break a worker) and falls back to the registered HELIX_* env
# variable and then the code default.
# ---------------------------------------------------------------------------
def _settings_module():
    try:
        return importlib.import_module(".settings", __package__)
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
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                pass
    return _env_bool(name, default)


def _setting_value(module, name, state_dir, default):
    if module is not None:
        getter = getattr(module, "get", None)
        if callable(getter):
            try:
                value = getter(name, state_dir)
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                value = _MISSING
            if value is not _MISSING and value is not None:
                return value
    raw = os.environ.get("HELIX_" + name.upper())
    return default if raw is None else raw


def _as_int(value, default, low, high):
    """A bounded integer; booleans and junk fall back honestly."""
    if type(value) is bool:
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(number, high))


def settings_snapshot(state_dir) -> dict:
    """The worker switches for the next cycle, settings first.

    Every field is a plain bounded JSON-safe value. apply_to_environ() runs
    before the reads when the settings module provides it, so a live operator
    override reaches in-process env readers too."""
    module = _settings_module()
    if module is not None:
        apply = getattr(module, "apply_to_environ", None)
        if callable(apply):
            try:
                apply(str(state_dir))
            except (OSError, TypeError, ValueError):
                pass  # the env/default fallback below still governs
    workers_on = _setting_enabled(module, "company_workers", True, state_dir)
    company_on = _setting_enabled(module, "company_mode", True, state_dir)
    rounds = _as_int(_setting_value(module, "company_worker_rounds",
                                    state_dir, DEFAULT_ROUNDS),
                     DEFAULT_ROUNDS, MIN_ROUNDS, MAX_ROUNDS)
    sleep = _as_int(_setting_value(module, "company_worker_sleep",
                                   state_dir, DEFAULT_SLEEP),
                    DEFAULT_SLEEP, MIN_SLEEP, MAX_SLEEP)
    max_cycles = _as_int(_setting_value(module, "company_worker_max_cycles",
                                        state_dir, 0),
                         0, 0, MAX_CYCLES)
    return {"enabled": bool(workers_on and company_on),
            "company_workers": bool(workers_on),
            "company_mode": bool(company_on),
            "rounds": rounds, "sleep": sleep, "max_cycles": max_cycles}


# ---------------------------------------------------------------------------
# Membership / refusal
# ---------------------------------------------------------------------------
def _bounded_error(exc) -> str:
    text = str(exc).strip()
    return (type(exc).__name__ + ": " + text)[:MAX_ERROR_CHARS] if text \
        else type(exc).__name__[:MAX_ERROR_CHARS]


def _validate_instance_name(value):
    from . import instances
    return instances._validate_name(value)


def membership(state_dir, instance) -> dict:
    """(ok, member, boss, mode, reason) from the persisted roster; never raises."""
    try:
        from . import company
        status = company.status(state_dir)
    except Exception:  # noqa: BLE001 - a refusal report must not crash
        return {"ok": False, "kind": "unavailable",
                "reason": "the company status is unavailable"}
    if not isinstance(status, dict) or not status.get("ok", True):
        return {"ok": False, "kind": "unavailable",
                "reason": "the company status is unavailable"}
    if status.get("corrupt"):
        return {"ok": False, "kind": "corrupt",
                "reason": "the company state is corrupt; run "
                          "python -m qwen_learning.company ... configure to repair it"}
    members = status.get("members")
    if not isinstance(members, list):
        members = []
    member = next((item for item in members
                   if isinstance(item, dict)
                   and item.get("instance") == instance), None)
    if member is None:
        return {"ok": False, "kind": "not_member",
                "reason": f"{instance!r} is not a company member "
                          f"(boss {status.get('boss')!r})"}
    if not member.get("instance_exists"):
        return {"ok": False, "kind": "not_registered",
                "reason": f"the instance {instance!r} is not registered; "
                          "its state files are untouched"}
    return {"ok": True, "kind": "member", "member": member,
            "boss": status.get("boss") or "helix",
            "mode": status.get("mode") or "company"}


def client_config(state_dir) -> dict:
    """The (base_url, model) defaults for LocalClient from the registry.

    The llama.cpp endpoint and model alias are the same ones the Spark shell
    scripts use, so they are registered switches: llama_port and model_alias.
    Override > environment > default is resolved by settings.get(); when the
    settings module is unavailable the registered env variables and then the
    code defaults govern. Explicit CLI/operator arguments always win."""
    port = 8091
    model = DEFAULT_MODEL
    try:
        from . import settings as settings_module
        value = settings_module.get("llama_port", str(state_dir))
        if type(value) is int and 1 <= value <= 65535:
            port = value
        alias = settings_module.get("model_alias", str(state_dir))
        if isinstance(alias, str) and alias.strip():
            model = alias.strip()[:128]
    except (ImportError, AttributeError, KeyError, OSError, TypeError, ValueError):
        raw_port = os.environ.get("HELIX_LLAMA_PORT")
        if raw_port:
            try:
                candidate = int(raw_port)
            except (TypeError, ValueError):
                candidate = 8091
            if 1 <= candidate <= 65535:
                port = candidate
        raw_model = os.environ.get("HELIX_MODEL_ALIAS")
        if raw_model and raw_model.strip():
            model = raw_model.strip()[:128]
    return {"base_url": "http://127.0.0.1:" + str(port), "model": model}


def check_worker(state_dir, instance) -> dict:
    """The honest start-up check: (ok, reason, instance, member, boss, mode)."""
    try:
        instance = _validate_instance_name(instance)
    except (ValueError, TypeError, ImportError) as exc:
        return {"ok": False, "kind": "invalid_instance",
                "reason": _bounded_error(exc)}
    try:
        state_dir = Path(state_dir)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "kind": "invalid_state_dir",
                "reason": _bounded_error(exc)}
    snapshot = settings_snapshot(state_dir)
    if not snapshot["company_workers"]:
        return {"ok": False, "kind": "settings_off",
                "reason": "company_workers is off; the worker driver is disabled"}
    if not snapshot["company_mode"]:
        return {"ok": False, "kind": "settings_off",
                "reason": "company_mode is off (flat coordination); "
                          "company workers stay inert"}
    report = membership(state_dir, instance)
    if not report["ok"]:
        return report
    return {"ok": True, "instance": instance, "member": report["member"],
            "boss": report["boss"], "mode": report["mode"],
            "settings": snapshot}


# ---------------------------------------------------------------------------
# Prompts (KV-cache-optimal: immutable shared system prefix + trailing suffix)
# ---------------------------------------------------------------------------
COMPLETION_PROTOCOL = (
    "Completion protocol: do the task, then answer with ONE concise completion "
    "summary (at most 600 characters) of what you actually did and verified. "
    "Never claim a tool result, measurement, verification or document you did "
    "not obtain. Your summary is sent to the assigning member as a mailbox "
    "reply tagged with the assignment id; only that evidence marks the "
    "assignment complete, and an unavailable model leaves it retryable."
)

SHARED_WORKER_SYSTEM_PROMPT = (
    "You are an autonomous HELIX company worker running a bounded work cycle "
    "for your own raw instance: its state directory is yours and its learning "
    "is its own. Use the harness control tools when they help (search, observe, "
    "memory, docs, learned ledger, quantum, goals, company status, instances); "
    "every call runs through the same validated gates as the daytime surfaces. "
    "Never fabricate anything. There is no shell unless the harness exec bridge "
    "approves one. The completion summary is the only thing your assigner "
    "receives, so make it accurate and bounded. Your per-worker identity "
    "(instance name, role, tier, reporting parent, boss, coordination mode, "
    "and mailbox queue depth) is provided in the trailing turn context of the "
    "user message.\n\n" + COMPLETION_PROTOCOL
)

WORKER_DIRECTIVE = (
    "Worker identity: you are {instance}, a company {role} at tier {tier} under "
    "{parent}; the company boss is {boss} (coordination mode: {mode}). "
    "Pending assignments in your mailbox: {pending}."
)


def build_system_prompt(*, instance=None, member=None, boss="helix",
                        mode="company", pending=0) -> str:
    """Byte-identical shared worker system prompt for maximum KV-cache reuse.

    Per-worker identity and volatile mailbox counts live in the trailing user
    suffix (`build_worker_identity_suffix`) so alternating worker processes hit
    the exact same KV-cache prefix on llama-server's id_slot=0.
    """
    return SHARED_WORKER_SYSTEM_PROMPT[:MAX_PROMPT_CHARS]


def build_worker_identity_suffix(*, instance, member, boss, mode="company",
                                 pending=0) -> str:
    """Bounded per-worker identity & volatile metadata placed at the user suffix."""
    member = member if isinstance(member, dict) else {}
    role = str(member.get("role") or "worker")[:16]
    tier = member.get("tier") if type(member.get("tier")) is int else 0
    parent = member.get("parent")
    parent = str(parent)[:64] if isinstance(parent, str) and parent else "the boss seat"
    try:
        pending = max(0, min(int(pending), 10 ** 6))
    except (TypeError, ValueError):
        pending = 0
    return WORKER_DIRECTIVE.format(
        instance=str(instance)[:64], role=role, tier=tier, parent=parent,
        boss=str(boss)[:64], mode=str(mode)[:32], pending=pending)[:MAX_PROMPT_CHARS]


def build_assignment_prompt(assignment, *, identity_suffix=None) -> str:
    """The per-assignment user message with optional trailing worker identity suffix."""
    assignment = assignment if isinstance(assignment, dict) else {}
    aid = str(assignment.get("id") or "unknown")[:64]
    source = str(assignment.get("from") or "the boss")[:64]
    target = str(assignment.get("to") or "this instance")[:64]
    task = " ".join(str(assignment.get("task") or "").split())[:500]
    body = (f"Assignment [{aid}] from {source} to {target}. Task: {task}\n\n"
            "Work it now with at most a few harness control tool calls. Then "
            "reply with one concise completion summary (max 600 characters) "
            "describing the real, verified outcome. Do not restate this "
            "instruction; your summary is delivered to the assigner tagged "
            "with the assignment id.")
    if isinstance(identity_suffix, str) and identity_suffix.strip():
        body = body + "\n\n" + identity_suffix.strip()
    return body[:MAX_PROMPT_CHARS]


# ---------------------------------------------------------------------------
# The bounded model + harness-tools loop
# ---------------------------------------------------------------------------
def _response_message(response):
    """The single assistant message of a chat response, or None (defensive)."""
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return None
    item = choices[0]
    if not isinstance(item, dict):
        return None
    message = item.get("message")
    return message if isinstance(message, dict) else None


def _response_finish(response):
    try:
        return response["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def _bounded_json(value, limit=MAX_TOOL_RESULT_CHARS):
    try:
        encoded = json.dumps(value, default=str, allow_nan=False)
    except (TypeError, ValueError):
        encoded = "null"
    if len(encoded) <= limit:
        return encoded
    return encoded[:limit]


def execute_tool_call(call, *, state_dir, memory=None, instance=None):
    """Execute one model tool call through the gated harness handlers.

    Returns (name, arguments, result) for an accepted harness_*/ext_* call or
    None for anything else. A handler failure becomes an honest error result,
    never a crash."""
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        return None
    function = call.get("function")
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    if not isinstance(name, str) or not (
            name.startswith("harness_") or name.startswith("ext_")):
        return None
    arguments = function.get("arguments")
    try:
        arguments = json.loads(arguments) if isinstance(arguments, str) else {}
    except (TypeError, ValueError):
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    try:
        from .harness_tools import execute_harness_tool
        result = execute_harness_tool(name, arguments, state_dir=str(state_dir),
                                      memory=memory, workflow=None,
                                      actor_session=instance)
    except Exception as exc:  # noqa: BLE001 - one bad call never kills the loop
        result = {"error": _bounded_error(exc)}
    if not isinstance(result, dict):
        result = {"value": _bounded_json(result, 400)}
    return name, arguments, result


def run_model_work(state_dir, client, system_prompt, prompt, max_rounds,
                   *, memory=None, stop_event=None, instance=None) -> dict:
    """Run at most max_rounds tool rounds, then one final answer request.

    Returns {"status": "answered"|"unavailable"|"incomplete"|"interrupted",
    "answer", "rounds", "tools", "error"}. No retries; every model call is
    one bounded request and every tool result is bounded."""
    rounds = []
    tools_used = []
    try:
        from .harness_tools import harness_tools_schema
        raw_schemas = harness_tools_schema(state_dir=str(state_dir))
        schemas = (
            sorted(raw_schemas, key=lambda e: str((e.get("function") or {}).get("name") or ""))
            if isinstance(raw_schemas, list) else raw_schemas
        )
    except Exception:  # noqa: BLE001 - tools are optional; plain chat still works
        schemas = None
    # Keep system_text byte-identical across workers/turns for KV-cache prefix reuse;
    # append any per-prompt advisory tool preference to the trailing user message instead.
    system_text = str(system_prompt)[:MAX_PROMPT_CHARS]
    user_text = str(prompt)[:MAX_PROMPT_CHARS]
    if schemas:
        try:
            from .tool_policy import hint as tool_policy_hint
            available = [entry["function"]["name"] for entry in schemas
                         if isinstance(entry, dict) and isinstance(entry.get("function"), dict)]
            preference = tool_policy_hint(state_dir, str(prompt), available)
            if preference:
                user_text = (user_text + "\n\n" + preference)[:MAX_PROMPT_CHARS]
        except Exception:  # noqa: BLE001 - tool preference is advisory only
            pass
    base_messages = [{"role": "system", "content": system_text},
                     {"role": "user", "content": user_text}]
    messages = list(base_messages)
    rounds_allowed = _as_int(max_rounds, DEFAULT_ROUNDS, MIN_ROUNDS, MAX_ROUNDS)
    answer = ""
    try:
        for _ in range(rounds_allowed):
            if stop_event is not None and stop_event.is_set():
                return {"status": "interrupted", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": "stop requested"}
            try:
                response = client.chat(messages, tools=schemas,
                                       tool_choice=("auto" if schemas else None),
                                       max_tokens=TOOL_MAX_TOKENS,
                                       cache_prompt=True,
                                       extra={"id_slot": 0})
            except Exception as exc:  # noqa: BLE001 - unavailable model is honest
                return {"status": "unavailable", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": _bounded_error(exc)}
            if _response_finish(response) == "length":
                return {"status": "incomplete", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": "model hit its generation limit"}
            message = _response_message(response)
            if message is None:
                return {"status": "incomplete", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": "malformed model response"}
            calls = message.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(calls, list):
                return {"status": "incomplete", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": "malformed tool-call collection"}
            if not calls:
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    answer = content.strip()[:MAX_ANSWER_CHARS]
                break
            assistant = {"role": "assistant",
                         "content": (message.get("content")
                                     if isinstance(message.get("content"), str) else "")}
            accepted = calls[:MAX_TOOL_CALLS_PER_ROUND]
            tool_messages: list[dict] = []
            executed_calls: list[dict] = []
            for call in accepted:
                executed = execute_tool_call(call, state_dir=state_dir,
                                             memory=memory, instance=instance)
                if executed is None:
                    continue
                executed_calls.append(call)
                name, _arguments, result = executed
                try:
                    from .tool_policy import observe as observe_tool_policy
                    outcome = "error" if isinstance(result, dict) and "error" in result else "useful"
                    observe_tool_policy(state_dir, str(prompt), name, outcome)
                except Exception:  # noqa: BLE001 - tool-policy observation is best-effort
                    pass
                if len(tools_used) < MAX_TOOL_ROUNDS_LOGGED:
                    tools_used.append(name[:MAX_TOOL_NAME_CHARS])
                if len(rounds) < MAX_TOOL_ROUNDS_LOGGED:
                    rounds.append({"tool": name[:MAX_TOOL_NAME_CHARS],
                                   "result": result})
                tool_messages.append({"role": "tool",
                                      "tool_call_id": str(call.get("id", ""))[:64],
                                      "content": _bounded_json(result)})
            if executed_calls:
                assistant["tool_calls"] = executed_calls
                messages.append(assistant)
                messages.extend(tool_messages)
            else:
                messages.append(assistant)
                break
        if not answer:
            if stop_event is not None and stop_event.is_set():
                return {"status": "interrupted", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": "stop requested"}
            # One final bounded request for the summary; still no retries.
            try:
                response = client.chat(
                    messages + [{"role": "user",
                                 "content": "Reply with the concise completion "
                                            "summary now. Do not call tools."}],
                    max_tokens=ANSWER_MAX_TOKENS, cache_prompt=True,
                    extra={"id_slot": 0})
            except Exception as exc:  # noqa: BLE001
                return {"status": "unavailable", "answer": "",
                        "rounds": len(rounds), "tools": tools_used,
                        "error": _bounded_error(exc)}
            message = _response_message(response)
            content = message.get("content") if message else None
            if isinstance(content, str) and content.strip():
                answer = content.strip()[:MAX_ANSWER_CHARS]
    except Exception as exc:  # noqa: BLE001 - the loop degrades honestly
        return {"status": "unavailable", "answer": "",
                "rounds": len(rounds), "tools": tools_used,
                "error": _bounded_error(exc)}
    if not answer:
        return {"status": "incomplete", "answer": "",
                "rounds": len(rounds), "tools": tools_used,
                "error": "no usable model answer"}
    return {"status": "answered", "answer": answer,
            "rounds": len(rounds), "tools": tools_used, "error": None}


# ---------------------------------------------------------------------------
# Bounded evidence log: <state>/workers/<instance>/actions.jsonl
# ---------------------------------------------------------------------------
def actions_path(state_dir, instance) -> Path:
    return Path(state_dir) / "workers" / str(instance) / "actions.jsonl"


def _bounded_action(entry) -> dict:
    """A JSON-safe action record bounded to MAX_ACTION_BYTES."""
    clean = {}
    for key in ("event", "instance", "assignment_id", "status", "summary",
                "error", "tools", "tool", "released", "rounds", "pending",
                "at", "completed"):
        if key not in entry:
            continue
        value = entry.get(key)
        if isinstance(value, str):
            clean[key] = value[:MAX_SUMMARY if key == "summary" else MAX_ERROR_CHARS]
        elif type(value) in (int, float, bool) or value is None:
            clean[key] = value
        elif isinstance(value, list):
            clean[key] = [str(item)[:MAX_TOOL_NAME_CHARS] for item in value[:8]]
    encoded = _bounded_json(clean, MAX_ACTION_BYTES)
    if len(encoded) <= MAX_ACTION_BYTES:
        return clean
    return {"truncated": True, "text": encoded[:MAX_ACTION_BYTES]}


_ACTION_LOCK = threading.Lock()
_ACTION_COUNTS: dict[str, tuple[int, int]] = {}  # str(path) -> (line_count, st_size)


def append_action(state_dir, instance, entry) -> bool:
    """Amortized O(1) append to bounded actions.jsonl, compacting at ACTIONS_CAP; never raises."""
    try:
        path = actions_path(state_dir, instance)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(_bounded_action(dict(entry)),
                          separators=(",", ":"), sort_keys=True,
                          default=str, allow_nan=False)
        raw = (line + "\n").encode("utf-8")
        pkey = str(path.resolve())
        with _ACTION_LOCK:
            cached = _ACTION_COUNTS.get(pkey)
            cur_size = path.stat().st_size if path.is_file() else 0
            # O(1) append fast path when we own the file state and are below cap;
            # on fresh/externally-modified files or at cap, scrub & compact atomically!
            if cached is not None and cached[1] == cur_size and cached[0] < ACTIONS_CAP:
                with path.open("ab") as fh_a:
                    fh_a.write(raw)
                _ACTION_COUNTS[pkey] = (cached[0] + 1, cur_size + len(raw))
                return True
            entries = []
            if path.is_file():
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    lines = []
                for item in lines:
                    if not item.strip():
                        continue
                    try:
                        json.loads(item)
                    except ValueError:
                        continue
                    entries.append(item)
            entries = entries[-(ACTIONS_CAP - 1):]
            entries.append(line)
            body = ("\n".join(entries) + "\n").encode("utf-8")
            handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "wb") as stream:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp, path)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
            _ACTION_COUNTS[pkey] = (len(entries), len(body))
        return True
    except (OSError, ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# One cycle: claim -> bounded work -> tagged reply -> completion
# ---------------------------------------------------------------------------
def _bounded_summary(answer) -> str:
    """Collapse and bound the model answer into an honest reply summary."""
    if not isinstance(answer, str):
        return ""
    text = " ".join(answer.split())
    text = text.replace("<", "(").replace(">", ")").strip()
    return text[:MAX_SUMMARY]


def reply_inbox(state_dir, assigner, status) -> str:
    """The assigner's inbox: its member state dir, or the company dir.

    Mirrors company._inbox_dir's fallback so completion evidence lands where
    company.tick() and company.complete_assignment() look for it."""
    members = status.get("members") if isinstance(status, dict) else None
    if isinstance(members, list):
        member = next((item for item in members
                       if isinstance(item, dict)
                       and item.get("instance") == assigner), None)
        if member and isinstance(member.get("state_dir"), str) and member["state_dir"]:
            return member["state_dir"]
    return str(Path(state_dir))


def pending_count(status, instance) -> int:
    assignments = status.get("assignments") if isinstance(status, dict) else None
    if not isinstance(assignments, list):
        return 0
    return sum(1 for item in assignments
               if isinstance(item, dict) and item.get("to") == instance
               and item.get("status") in ("assigned", "claimed"))


def _record_result(state_dir, instance, result) -> bool:
    """Append one per-cycle outcome line, naming the event after its status."""
    entry = dict(result)
    entry["event"] = str(result.get("status") or "unknown")[:64]
    return append_action(state_dir, instance, entry)


def release_claim(state_dir, assignment_id, instance) -> bool:
    """Best-effort claim release; a failure is reported, never raised."""
    try:
        from . import company
        company.release_claim(state_dir, assignment_id, instance,
                              actor=str(instance)[:64])
        return True
    except (ValueError, TypeError, OSError):
        return False


def recover_stale_claims(state_dir, instance, *, now=None) -> list:
    """Release claims owned by this instance that are older than the TTL.

    Bounded to one read and at most 8 releases; used at the start of a cycle
    so a killed worker's assignment becomes retryable again."""
    recovered = []
    try:
        from . import company
        snapshot = company.worker_status(state_dir, instance)
        workers = snapshot.get("workers") if isinstance(snapshot, dict) else None
        if not workers:
            return []
        pending = workers[0].get("pending_assignments")
        if not isinstance(pending, list):
            return []
        current = round(time.time()) if now is None else int(now)
        for item in pending[:8]:
            if not isinstance(item, dict) or item.get("status") != "claimed":
                continue
            claimed_at = item.get("claimed_at")
            if type(claimed_at) is not int:
                continue
            if current - claimed_at < CLAIM_TTL_SECONDS:
                continue
            if release_claim(state_dir, item.get("id"), instance):
                recovered.append(item.get("id"))
    except Exception:  # noqa: BLE001 - recovery is best effort
        return recovered
    return recovered


def run_cycle(state_dir, instance, *, client, rounds, stop_event=None) -> dict:
    """One bounded cycle: claim at most ONE assignment, work it, reply, finish."""
    from . import company
    result = {"at": round(time.time()), "instance": instance, "status": "idle",
              "assignment_id": None, "rounds": 0, "tools": [],
              "summary": None, "error": None, "released": False,
              "completed": False}
    stale = recover_stale_claims(state_dir, instance)
    if stale:
        result["recovered"] = stale
        append_action(state_dir, instance,
                      {"event": "released_stale", "instance": instance,
                       "assignment_id": (stale[0] if stale else None),
                       "released": True, "pending": len(stale)})
    try:
        claimed = company.claim_work(state_dir, instance, limit=1)
    except (ValueError, TypeError, OSError) as exc:
        result["status"] = "error"
        result["error"] = _bounded_error(exc)
        _record_result(state_dir, instance, result)
        return result
    if not claimed:
        return result
    assignment = claimed[0]
    assignment_id = str(assignment.get("id") or "")[:64]
    result["assignment_id"] = assignment_id
    result["status"] = "claimed"
    append_action(state_dir, instance,
                  {"event": "claimed", "instance": instance,
                   "assignment_id": assignment_id})
    try:
        status = company.status(state_dir)
        member = next((item for item in status.get("members", [])
                       if isinstance(item, dict)
                       and item.get("instance") == instance), {})
        tool_state_dir = (member.get("state_dir")
                          if isinstance(member.get("state_dir"), str)
                          and member["state_dir"] else str(Path(state_dir)))
        system_prompt = build_system_prompt(
            instance=instance, member=member,
            boss=status.get("boss") or "helix",
            mode=status.get("mode") or "company",
            pending=pending_count(status, instance))
        identity_suffix = build_worker_identity_suffix(
            instance=instance, member=member,
            boss=status.get("boss") or "helix",
            mode=status.get("mode") or "company",
            pending=pending_count(status, instance))
        prompt = build_assignment_prompt(assignment, identity_suffix=identity_suffix)
        work = run_model_work(tool_state_dir, client, system_prompt, prompt,
                              rounds, stop_event=stop_event, instance=instance)
        result["rounds"] = work.get("rounds", 0)
        result["tools"] = work.get("tools", [])
        if work.get("status") != "answered":
            status_name = work.get("status")
            result["status"] = (status_name if status_name in
                                ("unavailable", "incomplete", "interrupted")
                                else "incomplete")
            result["error"] = work.get("error")
            result["released"] = release_claim(state_dir, assignment_id, instance)
            result["completed"] = False
            _record_result(state_dir, instance, result)
            return result
        summary = _bounded_summary(work.get("answer"))
        if not summary:
            result["status"] = "incomplete"
            result["error"] = "empty completion summary"
            result["released"] = release_claim(state_dir, assignment_id, instance)
            _record_result(state_dir, instance, result)
            return result
        result["summary"] = summary
        from . import mailbox
        assigner = str(assignment.get("from") or "")[:64]
        inbox = reply_inbox(state_dir, assigner, status)
        reply_text = f"[{assignment_id}] done: {summary}"
        try:
            mailbox.send_message(inbox, to_instance=assigner, to_chat="main",
                                 text=reply_text, from_instance=instance,
                                 from_chat="main")
        except (ValueError, TypeError, OSError) as exc:
            result["status"] = "reply_failed"
            result["error"] = _bounded_error(exc)
            result["released"] = release_claim(state_dir, assignment_id, instance)
            _record_result(state_dir, instance, result)
            return result
        try:
            company.complete_assignment(state_dir, assignment_id, instance,
                                        summary=summary, actor=instance)
            result["status"] = "completed"
            result["completed"] = True
        except (ValueError, TypeError, OSError) as exc:
            # The tagged reply is already in the assigner's inbox, so tick()
            # can still record the completion from that evidence; release the
            # claim so the assignment is not stranded if tick never runs.
            result["status"] = "reply_sent_complete_failed"
            result["error"] = _bounded_error(exc)
            result["released"] = release_claim(state_dir, assignment_id, instance)
    except Exception as exc:  # noqa: BLE001 - guarantee claim release on any unexpected error
        result["status"] = "error"
        result["error"] = _bounded_error(exc)
        if assignment_id:
            result["released"] = release_claim(state_dir, assignment_id, instance)
    _record_result(state_dir, instance, result)
    return result


# ---------------------------------------------------------------------------
# The driver loop
# ---------------------------------------------------------------------------
def _sleep_interruptible(seconds, stop_event):
    try:
        stop_event.wait(timeout=max(0.0, float(seconds)))
    except (TypeError, ValueError):
        time.sleep(max(0.0, float(seconds)))


def _emit(on_cycle, result) -> None:
    if not callable(on_cycle):
        return
    try:
        on_cycle(result)
    except Exception:  # noqa: BLE001 - a printer can never kill the worker
        pass


def run(state_dir, instance, *, client=None, base_url=None, model=None,
        once=False, loop=False, sleep=None, max_rounds=None, max_cycles=None,
        stop_event=None, sleep_fn=None, on_cycle=None) -> dict:
    """Run the worker for one assignment (once) or until stopped (loop).

    Returns one bounded JSON-safe summary. A refusal (not a member, settings
    off, corrupt state) is an honest {"ok": False, "refused": True, ...}, not
    an exception. The client is injectable so tests never touch a network."""
    state_dir = Path(state_dir)
    decision = check_worker(state_dir, instance)
    if not decision["ok"]:
        return {"ok": False, "refused": True, "instance": str(instance),
                "status": "refused", "reason": decision.get("reason"),
                "cycles": 0}
    instance = decision["instance"]
    if client is None:
        from .client import LocalClient
        defaults = client_config(state_dir)
        client = LocalClient(str(base_url or defaults["base_url"]),
                             str(model or defaults["model"]))
        own_client = True
    else:
        own_client = False
    stop = stop_event if stop_event is not None else threading.Event()
    if own_client:
        # Each model call waits for people who are chatting, and one that is
        # already generating gives the model back when a chat starts.
        from . import foreground
        client = foreground.yielding(client, state_dir, stop_event=stop)
    sleeper = sleep_fn if callable(sleep_fn) else (
        lambda seconds: _sleep_interruptible(seconds, stop))
    cycles = 0
    last = None
    status = "finished"
    while True:
        snapshot = settings_snapshot(state_dir)
        if not snapshot["enabled"]:
            status = "paused"
            break
        report = membership(state_dir, instance)
        if not report["ok"]:
            status = "stopped"
            last = {"status": "not_member", "instance": instance,
                    "reason": report.get("reason")}
            break
        rounds = _as_int(max_rounds if max_rounds is not None
                         else snapshot["rounds"],
                         snapshot["rounds"], MIN_ROUNDS, MAX_ROUNDS)
        limit = _as_int(max_cycles if max_cycles is not None
                        else snapshot["max_cycles"],
                        snapshot["max_cycles"], 0, MAX_CYCLES)
        sleep_seconds = _as_int(sleep if sleep is not None else snapshot["sleep"],
                                snapshot["sleep"], MIN_SLEEP, MAX_SLEEP)
        # Yield to a live foreground inference lease before claiming work.
        from . import foreground
        if not foreground.wait(state_dir, stop_event=stop):
            status = "stopped"
            break
        cycles += 1
        result = run_cycle(state_dir, instance, client=client, rounds=rounds,
                           stop_event=stop)
        result["cycle"] = cycles
        last = result
        _emit(on_cycle, result)
        if once:
            break
        if stop.is_set():
            status = "stopped"
            break
        if limit and cycles >= limit:
            break
        sleeper(sleep_seconds)
        if stop.is_set():
            status = "stopped"
            break
    summary = {"ok": True, "refused": False, "instance": instance,
               "status": status, "cycles": cycles, "last": last,
               "settings": {"rounds": snapshot["rounds"],
                            "sleep": snapshot["sleep"],
                            "max_cycles": snapshot["max_cycles"]}}
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _human_cycle(result) -> str:
    parts = [f"cycle {result.get('cycle', 0)}",
             str(result.get("status") or "unknown")]
    if result.get("assignment_id"):
        parts.append("[" + str(result["assignment_id"])[:32] + "]")
    if result.get("completed"):
        parts.append("completed")
    return " ".join(parts)[:200]


def _install_signal_handlers(stop_event) -> dict:
    previous = {}
    for name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda signum, frame: stop_event.set())
        except (ValueError, OSError, RuntimeError):
            pass  # not the main thread: the loop still bounds itself
    return previous


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_learning.worker",
        description="Bounded autonomous company worker: claim one assignment, "
                    "do the work with the harness tools, reply, stop.")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--instance", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true",
                      help="run exactly one cycle (default)")
    mode.add_argument("--loop", action="store_true",
                      help="loop until SIGTERM/SIGINT or the cycle bound")
    parser.add_argument("--sleep", type=int, default=None,
                        help="operator override for company_worker_sleep (5..3600)")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="operator override for company_worker_rounds (1..12)")
    parser.add_argument("--max-cycles", type=int, default=None,
                        help="operator override for company_worker_max_cycles (0=unlimited)")
    parser.add_argument("--base-url", default=None,
                        help="model endpoint (default: llama_port from settings/env, "
                             "else " + DEFAULT_BASE_URL + ")")
    parser.add_argument("--model", default=None,
                        help="model name (default: model_alias from settings/env, "
                             "else " + DEFAULT_MODEL + ")")
    parser.add_argument("--json", action="store_true",
                        help="print one compact JSON object per cycle")
    args = parser.parse_args(argv)
    stop = threading.Event()
    if args.loop:
        _install_signal_handlers(stop)

    def emit(result):
        if args.json:
            print(json.dumps(result, separators=(",", ":"), sort_keys=True,
                             default=str, allow_nan=False), flush=True)
        else:
            print(_human_cycle(result), flush=True)

    try:
        summary = run(Path(args.state), args.instance, once=not args.loop,
                      loop=bool(args.loop), sleep=args.sleep,
                      max_rounds=args.max_rounds,
                      max_cycles=args.max_cycles,
                      base_url=args.base_url, model=args.model,
                      stop_event=stop, on_cycle=emit)
    except (ValueError, TypeError, OSError) as exc:
        print(json.dumps({"ok": False, "refused": False,
                          "instance": args.instance,
                          "status": "error", "error": _bounded_error(exc)},
                         sort_keys=True, default=str), flush=True)
        return 1
    print(json.dumps(summary, indent=None if args.json else 2,
                     separators=(",", ":") if args.json else None,
                     sort_keys=True, default=str, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
