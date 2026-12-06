"""Chat commands: /clear, /compact, and learner commands the model can
call by emitting them in the conversation. The harness intercepts them
before any upstream call, so a model can manage its own context budget
and learning surface through the same interface as the user.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

COMMANDS = ("/clear", "/compact", "/learn", "/policy", "/brain", "/status",
            "/bench", "/dataset", "/goals", "/act", "/search", "/help")

HELP = ("Commands (usable by you or the model): /clear - drop the rolling chat context; "
        "/compact - archive the context into memory and trim old notes; "
        "/learn - run a bounded learning study; /policy LAYER DELTA - propose a learned-weight "
        "change through the verified gate; /brain - show the learned policy; /status - harness "
        "status; /bench - quick self benchmark; /dataset - export the verified dataset; "
        "/goals create OBJECTIVE | list | advance ID | complete ID - long-term goals; "
        "/act JSON - run a recorded agent action (http, browse, make_file, env, search); "
        "/search QUERY - search the web through the SearXNG engine.")


def _context_path(state_dir) -> Path:
    return Path(state_dir) / "chat-context.json"


def load_context(state_dir) -> list:
    path = _context_path(state_dir)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except (ValueError, OSError):
        return []


def save_context(state_dir, turns) -> None:
    payload = turns[-64:]
    _context_path(state_dir).write_text(json.dumps(payload, separators=(",", ":")),
                                        encoding="utf-8")


def append_turn(state_dir, role, content) -> None:
    turns = load_context(state_dir)
    turns.append({"role": role, "content": content[:4000],
                  "at": round(time.time())})
    save_context(state_dir, turns)


def handle_command(text: str, state_dir, *, memory=None, allow_writes: bool = False) -> dict | None:
    """Run a /command; returns its result dict, or None when no command."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split()
    name = parts[0].lower()
    state = Path(state_dir)
    if name not in COMMANDS:
        return {"command": name, "error": "unknown command", "help": HELP}
    if name == "/help":
        return {"command": name, "help": HELP}
    if name == "/clear":
        _context_path(state).unlink(missing_ok=True)
        return {"command": name, "cleared": True, "context_turns": 0}
    if name == "/compact":
        turns = load_context(state)
        if memory is not None and turns:
            summary = ("Chat context archive: " + str(len(turns)) + " turns; "
                       "the latest state remains authoritative.")
            try:
                memory.remember(summary, kind="note", metadata={"origin": "compact_command"})
            except (ValueError, OSError):
                pass
        save_context(state, [])
        memory_stats = None
        if memory is not None:
            try:
                memory_stats = memory.compact(keep=128)
            except (ValueError, OSError):
                memory_stats = {"note": "memory compaction unavailable"}
        return {"command": name, "archived_turns": len(turns),
                "memory": memory_stats}
    if name == "/learn":
        from .contribution import run_study
        started = time.perf_counter()
        report = run_study(cases=8, seed=0, max_evaluations=200_000,
                           timeout_ms=15_000)
        return {"command": name, "cases": report["study"]["cases"],
                "elapsed_seconds": round(time.perf_counter() - started, 2),
                "top_winners": sorted(((value["wins"], key)
                                       for key, value in report["contribution"].items()
                                       if value["wins"]), reverse=True)[:5]}
    if name == "/policy":
        if len(parts) < 3:
            return {"command": name, "error": "usage: /policy LAYER DELTA"}
        layer = parts[1]
        try:
            delta = float(parts[2])
        except ValueError:
            return {"command": name, "error": "DELTA must be a number"}
        policy_path = state / "combo-policy.json"
        if not policy_path.is_file():
            return {"command": name, "error": "no combo policy exists yet"}
        from .weight_gate import propose_weight_update
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        return {"command": name,
                **propose_weight_update(policy, layer, delta, [],
                                        allow_writes=allow_writes)}
    if name == "/brain":
        policy_path = state / "combo-policy.json"
        if not policy_path.is_file():
            return {"command": name, "error": "no combo policy exists yet"}
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        return {"command": name, "weights": policy.get("weights"),
                "hits": policy.get("hits"), "version": policy.get("version")}
    if name == "/status":
        from .arms import registered_kinds
        return {"command": name, "kinds": list(registered_kinds()),
                "state_dir": str(state)}
    if name == "/bench":
        from .bench import bench
        report = bench("http://127.0.0.1:8092", "", requests=5, concurrency=1,
                       jobs="health,status")
        return {"command": name, "endpoints": report["endpoints"]}
    if name == "/dataset":
        from .export_dataset import export_dataset
        return {"command": name, **export_dataset(state)}
    if name == "/goals":
        from .agent import GoalStore
        store = GoalStore(state)
        if len(parts) >= 2 and parts[1] == "create":
            objective = stripped[len(parts[0]) + len(parts[1]):].strip()
            return {"command": name, **store.create(objective)}
        if len(parts) >= 2 and parts[1] == "list":
            return {"command": name, **store.list()}
        if len(parts) >= 3 and parts[1] == "advance":
            return {"command": name, **store.advance(parts[2], "")}
        if len(parts) >= 3 and parts[1] == "complete":
            return {"command": name, **store.complete(parts[2], "")}
        return {"command": name, "usage": "/goals create OBJECTIVE | list | advance ID | complete ID"}
    if name == "/search":
        if len(parts) < 2:
            return {"command": name, "error": "usage: /search QUERY"}
        from .agent import search
        return {"command": name, **search(" ".join(parts[1:])[:500])}
    if name == "/act":
        from .agent import ActionLog, browse, env_command, http_request, make_file, search
        import time as _time
        from pathlib import Path as _Path
        try:
            args = json.loads(stripped[len(parts[0]):].strip())
        except (ValueError, json.JSONDecodeError):
            return {"command": name, "error": "usage: /act {\"action\": \"http\", \"args\": {...}}"}
        action = args.get("action")
        params = args.get("args") if isinstance(args.get("args"), dict) else {}
        log = ActionLog(state)
        started = _time.perf_counter()
        try:
            if action == "http":
                result = http_request(str(params.get("url", "")))
            elif action == "browse":
                result = browse(str(params.get("url", "")))
            elif action == "make_file":
                target = state / "agent-files"
                target.mkdir(parents=True, exist_ok=True)
                result = make_file(str(params.get("kind", "xlsx")),
                                   str(target / _Path(str(params.get("path", "output"))).name),
                                   params.get("spec", {}))
            elif action == "env":
                result = env_command(str(params.get("command", "")))
            elif action == "search":
                result = search(str(params.get("query", "")))
            else:
                raise ValueError("action must be http, browse, make_file, env or search")
        except (ValueError, TypeError, OSError) as exc:
            result = {"error": str(exc)[:300]}
        record = log.record(str(action), params,
                            "ok" if "error" not in result else "error",
                            json.dumps(result)[:2000],
                            (_time.perf_counter() - started) * 1000)
        return {"command": name, "record": record, "result": result}
    return {"command": name, "error": "unhandled"}
