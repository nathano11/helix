"""Harness control tools: the model loop can CALL the whole harness.

These OpenAI-style tool schemas sit beside the seven math kinds in
run_prompt/run_auto. Every handler routes to the same gated functions
the chat commands use - search, vision, memory, self-tuning, grading,
the quantum wing, goals - so a model proposal runs through exactly the
same validation and measured gates. Nothing here bypasses a gate.
"""
from __future__ import annotations

import json

SAFE_KINDS = ("search", "observe", "memory_search", "memory_remember",
              "memory_pick", "memory_propose", "tune_current", "tune_propose",
              "tune_apply", "grade", "quantum", "goals_list", "goals_create",
              "doc", "http", "browse", "exec", "learned")


def harness_tools_schema() -> list[dict]:
    def tool(name, description, properties, required):
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": required}}}

    return [
        tool("harness_search", "Search the web through the local SearXNG instance.",
             {"query": {"type": "string", "description": "The search query."}}, ["query"]),
        tool("harness_observe", "Grab a camera frame (the Spark's attention server) and view it.",
             {"source": {"type": "string", "description": "Optional frame URL; default HELIX_VISION_SOURCE_URL."}}, []),
        tool("harness_memory_search", "Search the organism memory (lexical/neural retrieval).",
             {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 20}}, ["query"]),
        tool("harness_memory_remember", "Store an explicit note in the organism memory.",
             {"text": {"type": "string"}, "context": {"type": "string"}}, ["text"]),
        tool("harness_memory_pick", "Confirm which memory hit was right for the last search (trains the memory policy).",
             {"id": {"type": "string"}}, ["id"]),
        tool("harness_memory_propose", "Propose memory scoring weights; accepted only on strict measured improvement.",
             {"overlap": {"type": "number"}, "recency": {"type": "number"}}, ["overlap", "recency"]),
        tool("harness_tune_current", "Read the current learned value of a self-tuning knob.",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"}}, ["name", "kind"]),
        tool("harness_tune_propose", "Propose knob adjustments for a scenario (needs graded evidence).",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"}}, ["name", "kind"]),
        tool("harness_tune_apply", "Apply a knob value; only on strict measured improvement.",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"},
              "value": {"type": "number"}}, ["name", "kind", "band", "value"]),
        tool("harness_grade", "Label a stored outcome good (1) or bad (0) so the grading itself can learn.",
             {"id": {"type": "string"}, "label": {"type": "integer", "minimum": 0, "maximum": 1}}, ["id", "label"]),
        tool("harness_quantum", "The honest quantum wing: cost estimates or the exact classical Shor post-processing.",
             {"sub": {"type": "string", "enum": ["cost", "shor"]},
              "n": {"type": "integer"}, "a": {"type": "integer"}}, ["sub", "n"]),
        tool("harness_goals_list", "List the long-term goals.",
             {}, []),
        tool("harness_doc", "Read the harness's own documentation (README, API, FEATURES, docs/*).",
             {"name": {"type": "string", "description": "Doc name: README.md, API.md, FEATURES.md, or docs/X.md."}}, ["name"]),
        tool("harness_http", "Make an HTTP request and read the response (bounded; credentials are yours to pass, results are data).",
             {"url": {"type": "string"}, "method": {"type": "string", "enum": ["GET", "POST"]},
              "body": {"type": "string"}, "headers": {"type": "object"}}, ["url"]),
        tool("harness_browse", "Fetch a page and extract its title and links.",
             {"url": {"type": "string"}}, ["url"]),
        tool("harness_exec", "Request a terminal command on the operator's machine (the exec bridge approves ask-mode).",
             {"command": {"type": "string"},
              "target": {"type": "string", "enum": ["ui", "local"]},
              "mode": {"type": "string", "enum": ["ask", "auto"]}}, ["command"]),
        tool("harness_goals_create", "Create a long-term goal with a bounded round cap.",
             {"objective": {"type": "string"}, "max_rounds": {"type": "integer", "minimum": 1, "maximum": 100}},
             ["objective"]),
        tool("harness_learned", "Read the learned-artifact ledger: what this harness has actually learned in its state directory, with each artifact's gate.",
             {}, []),
    ]


def execute_harness_tool(name, arguments, *, state_dir, memory, workflow=None) -> dict:
    """Dispatch one harness tool call through the same gated functions the
    commands use. Returns a JSON-safe result dict; honest errors on
    unknown names or bad arguments (never a crash)."""
    if not name.startswith("harness_"):
        return {"error": f"unknown harness tool {name!r}"}
    short = name[len("harness_"):]
    if short not in SAFE_KINDS:
        return {"error": f"unknown harness tool {name!r}"}
    if not isinstance(arguments, dict):
        arguments = {}
    try:
        if short == "search":
            from .agent import search
            return search(str(arguments.get("query", "")))
        if short == "observe":
            from .agent import observe
            return observe(arguments.get("source"))
        if short == "memory_search":
            if memory is None:
                return {"error": "memory unavailable"}
            return {"matches": memory.search(str(arguments.get("query", "")),
                                             k=int(arguments.get("k", 5)))}
        if short == "memory_remember":
            if memory is None:
                return {"error": "memory unavailable"}
            return {"entry": memory.remember(str(arguments.get("text", "")), kind="note",
                                             context=str(arguments.get("context", "harness_tool")))}
        if short == "memory_pick":
            if memory is None:
                return {"error": "memory unavailable"}
            return memory.confirm_pick(str(arguments.get("id", "")))
        if short == "memory_propose":
            if memory is None:
                return {"error": "memory unavailable"}
            return memory.propose_policy(float(arguments.get("overlap", 0.0)),
                                         float(arguments.get("recency", 0.0)))
        if short in ("tune_current", "tune_propose", "tune_apply"):
            from .self_tune import SelfTune, SETTINGS
            setting = str(arguments.get("name", ""))
            if setting not in SETTINGS:
                return {"error": f"unknown setting {setting!r}", "settings": sorted(SETTINGS)}
            tune = SelfTune(state_dir)
            kind = str(arguments.get("kind", ""))
            band = str(arguments.get("band", "any"))
            if short == "tune_current":
                return {"name": setting, "kind": kind, "band": band,
                        "current": tune.current(setting, kind, band)}
            if short == "tune_propose":
                proposal = tune.propose(setting, kind, band)
                return {"name": setting, "current": tune.current(setting, kind, band),
                        "proposal": proposal,
                        "reason": (None if proposal is not None
                                   else "insufficient graded evidence for this scenario")}
            return tune.apply(setting, kind, band, float(arguments.get("value", 0.0)))
        if short == "grade":
            from .self_tune import SelfTune
            return SelfTune(state_dir).record_feedback(str(arguments.get("id", "")),
                                                       int(arguments.get("label", 0)))
        if short == "quantum":
            from .quantum import shor_cost, classical_period_factor
            sub = str(arguments.get("sub", ""))
            n = int(arguments.get("n", 0))
            if sub == "cost":
                return shor_cost(n)
            return classical_period_factor(n, int(arguments.get("a", 2)))
        if short == "doc":
            from pathlib import Path as _P
            name = str(arguments.get("name", ""))
            if "/" in name or "\\" in name or name.startswith("."):
                return {"error": "doc names are plain file names only"}
            allowed = {"README.md", "API.md", "FEATURES.md"}
            root = _P(state_dir).parent.parent
            candidate = root / name
            if name not in allowed and not str(candidate).startswith(str((root / "docs").resolve())):
                return {"error": "unknown doc", "allowed": sorted(allowed) + ["docs/*.md"]}
            if not candidate.is_file():
                return {"error": "doc not found", "name": name}
            return {"name": name, "text": candidate.read_text(encoding="utf-8", errors="replace")[:12000]}
        if short == "http":
            from .agent import http_request
            with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                    state_dir, "harness_http", str(arguments.get("url", ""))[:120]):
                return http_request(str(arguments.get("url", "")),
                                    method=str(arguments.get("method", "GET")),
                                    headers=arguments.get("headers"),
                                    body=str(arguments.get("body", "")),
                                    timeout=30)
        if short == "exec":
            from .remote_exec import request_exec
            mode = str(arguments.get("mode", "ask"))
            if mode == "auto" and __import__("os").environ.get("HELIX_REMOTE_EXEC_AUTO") != "on":
                mode = "ask"  # auto mode is an explicit operator opt-in
            target = str(arguments.get("target", "ui"))
            if target == "local":
                from .agent import env_command
                with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                        state_dir, "harness_exec_local", str(arguments.get("command", ""))[:120]):
                    return env_command(str(arguments.get("command", "")), shell="bash")
            return request_exec(state_dir, str(arguments.get("command", "")), target=target, mode=mode)
        if short == "browse":
            from .agent import browse
            with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                    state_dir, "harness_browse", str(arguments.get("url", ""))[:120]):
                return browse(str(arguments.get("url", "")))
        if short == "learned":
            from .learned import ledger
            return ledger(state_dir)
        if short in ("goals_list", "goals_create"):
            from .agent import GoalStore
            from pathlib import Path
            store = GoalStore(Path(state_dir))
            if short == "goals_list":
                return {"goals": store.list()}
            return {"goal": store.create(str(arguments.get("objective", "")),
                                         int(arguments.get("max_rounds", 8)))}
        return {"error": "unhandled harness tool"}
    except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
        return {"error": str(exc)[:200]}