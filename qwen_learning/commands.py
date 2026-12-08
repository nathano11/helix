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
            "/bench", "/dataset", "/goals", "/act", "/search",
            "/tools", "/tool", "/memory", "/quantum", "/prompt", "/tune", "/grade",
            "/mail", "/note", "/team", "/help")

HELP = ("Commands (usable by you or the model): /clear - drop the rolling chat context; "
        "/compact - archive the context into memory and trim old notes; "
        "/learn - run a numerical study. In web chat, /learn TOPIC or /explore [TOPIC] starts a public-source research cycle. "
        "/policy LAYER DELTA | rollback - propose or undo a "
        "learned-weight change through the decision-invariant gate; /brain - show the learned policy; /status - harness "
        "status; /bench - quick self benchmark; /dataset - export the verified dataset; "
        "/goals create OBJECTIVE | list | advance ID | complete ID - long-term goals; "
        "/act JSON - run a recorded agent action (http, browse, make_file, env, search, observe); "
        "/search QUERY - search the web through the SearXNG engine; "
        "/tools - one-line catalog of every tool; /tool KIND - deep doc for one tool; "
        "/memory policy | pick ID | propose {'overlap': w, 'recency': w} - inspect or "
        "improve the memory scoring (measured, gated); "
        "/quantum cost N | shor N [A] | lattice {...} - the honest quantum wing. "
        "/prompt propose DELTA | list | baseline W JOBS | promote ID [OUTCOMES] - propose a prompt delta through the measured gate; "
        "/mail list | send [INSTANCE:]TO_CHAT TEXT | read | mark ID - chat-to-chat messages; "
        "/note leave TEXT | list - sticky notes; "
        "/team status | templates | mode flat|hierarchy|hybrid | template ID | spawn NAME [ROLE] [PARENT] | "
        "send TARGET TEXT | feed [CHANNEL] | task TITLE | claim RESOURCE | release RESOURCE - multi-agent teams.")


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


def _memory_command(parts, stripped, memory):
    """Inspect or improve the memory scoring. Every path degrades
    honestly: no memory store, no scribe API, or a bad proposal is an
    error dict, never a crash."""
    name = "/memory"
    if memory is None:
        return {"command": name, "error": "memory store is unavailable here"}
    if len(parts) >= 2 and parts[1] == "policy":
        if not hasattr(memory, "search_policy"):
            return {"command": name, "error": "memory policy API is not installed yet"}
        return {"command": name, "policy": memory.search_policy()}
    if len(parts) >= 3 and parts[1] == "pick":
        if not hasattr(memory, "confirm_pick"):
            return {"command": name, "error": "memory pick API is not installed yet"}
        return {"command": name, **memory.confirm_pick(parts[2])}
    if len(parts) >= 2 and parts[1] == "propose":
        if not hasattr(memory, "propose_policy"):
            return {"command": name, "error": "memory propose API is not installed yet"}
        raw = stripped[len(parts[0]) + 1 + len(parts[1]):].strip()
        try:
            weights = json.loads(raw)
            if not isinstance(weights, dict):
                raise ValueError
            overlap = float(weights.get("overlap", 0.0))
            recency = float(weights.get("recency", 0.0))
        except (ValueError, TypeError):
            return {"command": name,
                    "error": "usage: /memory propose {'overlap': w, 'recency': w}"}
        return {"command": name, **memory.propose_policy(overlap, recency)}
    return {"command": name,
            "usage": "/memory policy | pick ID | propose {'overlap': w, 'recency': w}"}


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
        if len(parts) < 2:
            return {"command": name,
                    "error": "usage: /policy LAYER DELTA | /policy rollback"}
        from .weight_gate import propose_weight_update, rollback_weights
        if parts[1].lower() == "rollback":
            if not allow_writes:
                return {"command": name, "rolled_back": False,
                        "reason": "model weight writes disabled"}
            return {"command": name, **rollback_weights(state)}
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
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        return {"command": name,
                **propose_weight_update(policy, layer, delta, [],
                                        allow_writes=allow_writes,
                                        state_dir=state)}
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
            objective = stripped[len(parts[0]) + 1 + len(parts[1]):].strip()
            return {"command": name, **store.create(objective)}
        if len(parts) >= 2 and parts[1] == "list":
            return {"command": name, **store.list()}
        if len(parts) >= 3 and parts[1] == "advance":
            return {"command": name, **store.advance(parts[2], "")}
        if len(parts) >= 3 and parts[1] == "complete":
            return {"command": name, **store.complete(parts[2], "")}
        return {"command": name, "usage": "/goals create OBJECTIVE | list | advance ID | complete ID"}
    if name == "/tune":
        from .self_tune import SelfTune, SETTINGS
        state = Path(state_dir)
        tune = SelfTune(state)
        if len(parts) >= 2 and parts[1] == "grades":
            return {"command": name, **tune.learn_grades()}
        if len(parts) >= 2 and parts[1] == "apply" and len(parts) >= 6:
            setting = parts[2]
            if setting not in SETTINGS:
                return {"command": name, "error": "unknown setting; see /tune", "settings": sorted(SETTINGS)}
            try:
                value = float(parts[5])
            except ValueError:
                return {"command": name, "error": "VALUE must be a number"}
            return {"command": name,
                    **tune.apply(setting, parts[3], parts[4], value)}
        if len(parts) >= 4 and parts[1] in SETTINGS:
            return {"command": name, "setting": parts[1],
                    "current": tune.current(parts[1], parts[2], parts[3]),
                    **({"proposal": tune.propose(parts[1], parts[2], parts[3])}
                       if tune.propose(parts[1], parts[2], parts[3]) is not None else {})}
        return {"command": name, "settings": sorted(SETTINGS),
                "usage": "/tune NAME KIND BAND | apply NAME KIND BAND VALUE | grades"}
    if name == "/grade":
        from .self_tune import SelfTune
        if len(parts) != 3 or parts[2] not in ("0", "1"):
            return {"command": name, "error": "usage: /grade ID 0|1"}
        return {"command": name,
                **SelfTune(state).record_feedback(parts[1], int(parts[2]))}
    if name == "/mail":
        from .mailbox import read_messages, send_message, mark_read
        state = Path(state_dir)
        if len(parts) >= 2 and parts[1] == "send" and len(parts) >= 4:
            target = parts[2]
            if ":" in target:
                to_inst, to_chat = target.split(":", 1)
            else:
                to_inst, to_chat = "local", target
            return {"command": name, **send_message(state, to_inst, to_chat,
                                                    " ".join(parts[3:])[:4000])}
        if len(parts) >= 2 and parts[1] == "read":
            to_inst = parts[2] if len(parts) >= 3 else "local"
            return {"command": name, "messages": read_messages(state, to_instance=to_inst)}
        if len(parts) >= 2 and parts[1] == "mark" and len(parts) >= 3:
            return {"command": name, "marked": mark_read(state, parts[2:])}
        return {"command": name, "messages": read_messages(state, to_instance="local"),
                "usage": "/mail list | send [INSTANCE:]TO_CHAT TEXT | read [INSTANCE] | mark ID"}
    if name == "/team":
        from . import team
        state = Path(state_dir)
        sub = parts[1].lower() if len(parts) >= 2 else "status"
        try:
            if sub == "status":
                return {"command": name, **team.status(state)}
            if sub == "templates":
                return {"command": name, "templates": team.list_templates()}
            if sub == "mode" and len(parts) >= 3:
                return {"command": name, **team.set_topology(state, parts[2].lower())}
            if sub == "template" and len(parts) >= 3:
                return {"command": name, **team.apply_template(state, parts[2])}
            if sub == "spawn" and len(parts) >= 3:
                role = parts[3].lower() if len(parts) >= 4 else None
                parent = parts[4].lower() if len(parts) >= 5 else None
                return {"command": name, **team.spawn_session(state, name=parts[2], role=role, parent=parent)}
            if sub == "send" and len(parts) >= 4:
                target = parts[2]
                body = " ".join(parts[3:])[:4000]
                if target.startswith("#"):
                    return {"command": name, **team.post_message(state, from_session="operator",
                                                                 channel=target[1:], text=body)}
                return {"command": name, **team.post_message(state, from_session="operator",
                                                             to_session=target.lstrip("@"), text=body)}
            if sub == "feed":
                chan = parts[2].lstrip("#") if len(parts) >= 3 else None
                return {"command": name, "messages": team.read_feed(state, channel=chan, limit=30)}
            if sub == "task" and len(parts) >= 3:
                return {"command": name, **team.create_task(state, title=" ".join(parts[2:])[:180])}
            if sub == "claim" and len(parts) >= 3:
                return {"command": name, **team.claim_resource(state, session="operator", resource=parts[2])}
            if sub == "release" and len(parts) >= 3:
                return {"command": name, **team.release_resource(state, session="operator", resource=parts[2])}
            return {"command": name,
                    "usage": "/team status | templates | mode flat|hierarchy|hybrid | template ID | spawn NAME [ROLE] [PARENT] | send TARGET TEXT | feed [CHANNEL] | task TITLE | claim RESOURCE | release RESOURCE"}
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {"command": name, "error": str(exc)[:200]}
    if name == "/note":
        from .mailbox import leave_note, read_notes
        state = Path(state_dir)
        if len(parts) >= 2 and parts[1] == "leave" and len(parts) >= 3:
            return {"command": name, **leave_note(state, " ".join(parts[2:])[:4000])}
        return {"command": name, "notes": read_notes(state, limit=20),
                "usage": "/note leave TEXT | list"}
    if name == "/search":
        if len(parts) < 2:
            return {"command": name, "error": "usage: /search QUERY"}
        from .agent import search
        return {"command": name, **search(" ".join(parts[1:])[:500])}
    if name == "/tools":
        from .tool_docs import tool_index
        return {"command": name, "tools": tool_index()}
    if name == "/tool":
        from .tool_docs import KNOWN_KINDS, tool_doc
        if len(parts) < 2:
            return {"command": name, "error": "usage: /tool KIND",
                    "kinds": list(KNOWN_KINDS)}
        kind = parts[1]
        try:
            return {"command": name, "kind": kind, "doc": tool_doc(kind)}
        except KeyError:
            return {"command": name, "error": "unknown tool kind: " + kind,
                    "kinds": list(KNOWN_KINDS)}
    if name == "/prompt":
        from .prompt_gate import (propose_prompt, list_candidates,
                                  record_baseline, promote_after_replay)
        try:
            sub = parts[1] if len(parts) > 1 else "list"
            if sub == "list":
                return {"command": name, "candidates": list_candidates(state)}
            if sub == "propose":
                return {"command": name, **propose_prompt(state, " ".join(parts[2:]))}
            if sub == "baseline" and len(parts) >= 4:
                return {"command": name, **record_baseline(state, int(parts[2]), int(parts[3]))}
            if sub == "promote" and len(parts) >= 3:
                outcomes = None
                if len(parts) > 3:
                    outcomes = json.loads(" ".join(parts[3:]))
                return {"command": name, **promote_after_replay(state, parts[2], outcomes)}
            return {"command": name, "usage": "/prompt propose DELTA | list | baseline W JOBS | promote ID [OUTCOMES]"}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return {"command": name, "error": str(exc)[:200]}
    if name == "/quantum":
        from .quantum import quantum_command
        try:
            return {"command": name,
                    **quantum_command(stripped[len(parts[0]):].strip())}
        except (ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
            return {"command": name, "error": str(exc)[:200],
                    "usage": "/quantum cost N | shor N [A] | lattice {'A': [[..]], 't': [..], 'q': N}"}
    if name == "/memory":
        return _memory_command(parts, stripped, memory)
    if name == "/act":
        from .agent import ActionLog, browse, env_command, http_request, make_file, observe, search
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
            elif action == "observe":
                result = observe(str(params.get("source", "")) or None)
            else:
                raise ValueError("action must be http, browse, make_file, env, search or observe")
        except (ValueError, TypeError, OSError) as exc:
            result = {"error": str(exc)[:300]}
        record = log.record(str(action), params,
                            "ok" if "error" not in result else "error",
                            json.dumps(result)[:2000],
                            (_time.perf_counter() - started) * 1000)
        return {"command": name, "record": record, "result": result}
    return {"command": name, "error": "unhandled"}