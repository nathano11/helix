"""Tools for web chat: who may call what, and how one call is run.

The harness control tools (harness_tools.py), the agent-declared ext_ tools
and the seven verified math kinds already exist; this module is the policy
between them and a signed-in chat user. It builds the tool list a role is
offered, refuses anything outside that list at call time (a model can emit
any name), runs the call through the existing gated handlers and bounds the
result. It adds no capability of its own.

Roles
  operator  the whole suite: every harness tool, every ext_ tool, and math
            jobs that also teach the learner (the effect of POST /api/job).
  member    read-only and research tools only. Nothing that runs commands,
            makes arbitrary network requests, changes settings, starts
            workers or writes shared state; math jobs run statelessly with a
            short budget.
"""
from __future__ import annotations

import copy
import json
import time

MAX_ROUNDS = 6
MAX_CALLS_PER_ROUND = 4
MAX_CALLS_PER_TURN = 16
MAX_RESULT_CHARS = 8000
MAX_PREVIEW_CHARS = 2400
MAX_ARGUMENT_CHARS = 32000
LOOP_SECONDS = 600
MEMBER_MATH_TIMEOUT_MS = 30_000
OPERATOR_MATH_TIMEOUT_MS = 120_000

# Harness kinds a member may call with any arguments: each mirrors a read the
# page (or a chat command) already gives every signed-in user.
MEMBER_KINDS = frozenset({
    "search", "memory_search", "quantum", "goals_list", "doc", "learned",
    "adapters", "setting_list", "instance_list", "company_status",
    "team_status", "team_read",
    "tool_policy_summary", "tool_list", "skill_list", "skill_get",
    "ui_panel_list", "tune_current", "tune_propose", "learner_artifacts"})

# Harness kinds a member may call only with these sub-operations.
MEMBER_SUBS = {
    "frontier": ("status",),
    "comfyui": ("status", "list", "load"),
    "coding_bench": ("status",),
    "self_improve": ("status",),
}

OPERATOR_ONLY = "this tool needs an operator account"

_math_cache = None


def _math_schemas():
    global _math_cache
    if _math_cache is None:
        from .arms import tools_schema
        _math_cache = tools_schema()
    return _math_cache


def _narrowed(schema, subs):
    """A copy of a harness schema whose `sub` argument only offers `subs`."""
    narrowed = copy.deepcopy(schema)
    parameters = narrowed["function"].get("parameters")
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if isinstance(properties, dict) and isinstance(properties.get("sub"), dict):
        properties["sub"]["enum"] = list(subs)
    narrowed["function"]["description"] = (
        str(narrowed["function"].get("description", "")).rstrip() +
        " (This account may use: " + ", ".join(subs) + ".)")
    return narrowed


def tool_schemas(role, state_dir):
    """The OpenAI-style tool list offered to one chat role.

    Deterministic for a role (and, for operators, for the current set of
    declared ext_ tools) so the model server can reuse its cached prefix.
    """
    from .harness_tools import harness_tools_schema
    if role == "operator":
        return harness_tools_schema(state_dir=state_dir) + list(_math_schemas())
    offered = []
    for schema in harness_tools_schema():
        short = schema["function"]["name"][len("harness_"):]
        if short in MEMBER_KINDS:
            offered.append(schema)
        elif short in MEMBER_SUBS:
            offered.append(_narrowed(schema, MEMBER_SUBS[short]))
    return offered + list(_math_schemas())


def admit(name, arguments, role):
    """None when `role` may run this call, else the refusal text.

    Enforced at call time whatever was offered: the offered list is advice
    to the model, this is the gate.
    """
    if not isinstance(name, str) or not name:
        return "the tool call had no name"
    if name.startswith("solve_"):
        known = {schema["function"]["name"] for schema in _math_schemas()}
        return None if name in known else f"unknown tool {name!r}"
    if role == "operator":
        if name.startswith("ext_"):
            return None
        from .harness_tools import SAFE_KINDS
        if name.startswith("harness_") and name[len("harness_"):] in SAFE_KINDS:
            return None
        return f"unknown tool {name!r}"
    if name.startswith("ext_"):
        return OPERATOR_ONLY
    if not name.startswith("harness_"):
        return f"unknown tool {name!r}"
    short = name[len("harness_"):]
    if short in MEMBER_KINDS:
        return None
    if short in MEMBER_SUBS:
        sub = arguments.get("sub", "status") if isinstance(arguments, dict) else "status"
        if sub in MEMBER_SUBS[short]:
            return None
        return f"{OPERATOR_ONLY} for {sub!r}; this account may use: " + ", ".join(MEMBER_SUBS[short])
    from .harness_tools import SAFE_KINDS
    return OPERATOR_ONLY if short in SAFE_KINDS else f"unknown tool {name!r}"


def bounded_json(value, limit=MAX_RESULT_CHARS):
    """`value` as JSON text of at most about `limit` characters that is always
    valid JSON: an oversized result is wrapped, never cut mid-string."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        encoded = json.dumps({"error": "the tool returned a value that is not JSON"})
    if len(encoded) <= limit:
        return encoded
    return json.dumps({"truncated": True, "chars": len(encoded), "text": encoded[:max(0, limit - 200)]},
                      ensure_ascii=False)


def _preview(value):
    """Readable text of a tool result for the person watching the chat."""
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > MAX_PREVIEW_CHARS:
        text = text[:MAX_PREVIEW_CHARS] + "\n… (" + format(len(text) - MAX_PREVIEW_CHARS, ",") + " more characters)"
    return text


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field in tool arguments")
        result[key] = value
    return result


def _finite(value):
    raise ValueError("tool arguments cannot contain non-finite numbers")


def parse_arguments(raw):
    """Strictly parsed tool arguments. A model's malformed JSON is an error,
    never an empty call: running a state-changing tool with no arguments is
    not a safe fallback."""
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, str):
        raise ValueError("tool arguments were not text")
    if len(raw) > MAX_ARGUMENT_CHARS:
        raise ValueError("tool arguments were too long")
    try:
        parsed = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_finite)
    except RecursionError:
        raise ValueError("tool arguments were nested too deeply") from None
    except ValueError as exc:
        if "duplicate" in str(exc) or "non-finite" in str(exc):
            raise
        raise ValueError("tool arguments were not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _run_math(name, job, *, role, workflow, prompt):
    if name != "solve_" + str(job.get("kind")):
        return {"error": "tool name and job kind do not match"}
    if job.get("kind") == "numeric_pattern_fit":
        # Hold-out data the model invented can make its own pattern look
        # verified; only data the user actually supplied counts.
        from .workflow import _bind_pattern_data
        binding = _bind_pattern_data(prompt, job)
        if not binding["matched"]:
            return {"status": "needs_data", "reason": binding["reason"],
                    "answer": "Ask the user for the JSON problem (training, validation, predict_x, "
                              "max_degree). The job must match what they supplied exactly."}
    cap = OPERATOR_MATH_TIMEOUT_MS if role == "operator" else MEMBER_MATH_TIMEOUT_MS
    budget = job.get("budget")
    if isinstance(budget, dict):
        timeout = budget.get("timeout_ms")
        if type(timeout) in (int, float) and timeout > cap:
            budget["timeout_ms"] = cap
    if role == "operator" and workflow is not None:
        return workflow.run_job(job, learn=True)
    from .arms import dispatch
    return dispatch(job, compare_baseline=False)


def run_tool_call(call, *, role, state_dir, memory=None, memory_factory=None, workflow=None,
                  prompt="", user=None, chat_id=None):
    """Run one model tool call for a chat turn. Never raises.

    Returns {"id", "name", "arguments", "ok", "content", "preview",
    "elapsed_ms"}: `content` is the bounded JSON the model reads back,
    `preview` the readable text shown to the person.
    """
    started = time.perf_counter()
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    call_id = call.get("id") if isinstance(call, dict) and isinstance(call.get("id"), str) else ""
    arguments = {}
    refused = False
    try:
        if not isinstance(call, dict) or call.get("type", "function") != "function" or not isinstance(name, str):
            raise ValueError("only function tool calls are supported")
        arguments = parse_arguments(function.get("arguments"))
        refusal = admit(name, arguments, role)
        if refusal is not None:
            refused = True
            result = {"error": refusal}
        elif name.startswith("solve_"):
            result = _run_math(name, arguments, role=role, workflow=workflow, prompt=prompt)
        else:
            from .harness_tools import execute_harness_tool
            if memory is None and memory_factory is not None:
                try:
                    memory = memory_factory()
                except Exception:  # noqa: BLE001 - memory tools then answer "memory unavailable"
                    memory = None
            result = execute_harness_tool(name, arguments, state_dir=state_dir, memory=memory,
                                          workflow=workflow)
    except Exception as exc:  # noqa: BLE001 - a tool can never break the chat turn
        result = {"error": (str(exc) or type(exc).__name__)[:300]}
    if not isinstance(result, dict):
        result = {"result": result}
    ok = "error" not in result
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    name_text = name if isinstance(name, str) else "tool"
    verified = False
    if ok and name_text.startswith("solve_"):
        receipt = result.get("receipt") if isinstance(result.get("receipt"), dict) else result
        verification = receipt.get("verification") if isinstance(receipt, dict) else None
        verified = (isinstance(receipt, dict) and receipt.get("status") == "verified"
                    and isinstance(verification, dict) and verification.get("passed") is True
                    and verification.get("independent") is True)
    _record(state_dir, prompt, name_text, refused=refused, ok=ok, verified=verified,
            elapsed_ms=elapsed_ms, role=role, user=user, chat_id=chat_id)
    return {"id": call_id, "name": name_text, "arguments": arguments, "ok": ok,
            "content": bounded_json(result), "preview": _preview(result), "elapsed_ms": elapsed_ms}


def _record(state_dir, prompt, name, *, refused, ok, elapsed_ms, role, user, chat_id, verified=False):
    """Best-effort bookkeeping: the learned tool preference and the audit trail."""
    if state_dir is None:
        return
    try:
        from .tool_policy import observe
        outcome = "refused" if refused else ("verified" if verified else ("useful" if ok else "error"))
        observe(state_dir, prompt, name, outcome)
    except Exception:  # noqa: BLE001
        pass
    try:
        from .audit import append_audit
        append_audit(state_dir, "chat_tool_call", {
            "user": user, "role": role, "chat_id": chat_id, "tool": name,
            "ok": ok, "verified": verified, "refused": refused, "elapsed_ms": elapsed_ms})
    except Exception:  # noqa: BLE001
        pass


def catalog(role, state_dir):
    """What the Tools panel shows: every tool, and whether this role's chat may use it."""
    from .harness_tools import harness_tools_schema
    rows = []
    for schema in harness_tools_schema():
        function = schema["function"]
        short = function["name"][len("harness_"):]
        if role == "operator" or short in MEMBER_KINDS:
            access = "yes"
        elif short in MEMBER_SUBS:
            access = "only " + ", ".join(MEMBER_SUBS[short])
        else:
            access = "operator only"
        rows.append({"tool": short.replace("_", " "), "what_it_does": function.get("description", ""),
                     "available_to_you": access})
    extensions = []
    if state_dir is not None:
        try:
            from .extensions import tools as declared_tools
            for declared in declared_tools(state_dir):
                extensions.append({"tool": declared["name"], "what_it_does": declared.get("description", ""),
                                   "available_to_you": "yes" if role == "operator" else "operator only"})
        except Exception:  # noqa: BLE001 - declared tools are optional
            pass
    return rows, extensions


def system_prompt(role, tools_attached):
    """The chat system message. Constant per role and day, so the model
    server's cached prefix survives from one turn to the next."""
    from .prompts import CHAT_IDENTITY, CHAT_NO_TOOLS, CHAT_ROLE_LINES, CHAT_TOOL_RULES
    parts = [CHAT_IDENTITY, CHAT_ROLE_LINES.get(role, CHAT_ROLE_LINES["member"])]
    parts.append(CHAT_TOOL_RULES if tools_attached else CHAT_NO_TOOLS)
    parts.append("Today is " + time.strftime("%A %d %B %Y") + " on the HELIX server.")
    return " ".join(parts)


def with_system_prompt(messages, prompt):
    """`messages` led by one system message: the server prompt, followed by
    any system text the client sent (never two system messages)."""
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        return [{"role": "system", "content": prompt + "\n\n" + messages[0]["content"]}, *messages[1:]]
    return [{"role": "system", "content": prompt}, *messages]
