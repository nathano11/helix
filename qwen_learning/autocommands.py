"""Model-command parsing and the auto-flow policy.

parse_model_commands scans model text for slash commands (reusing the
commands.py registry when importable; a local fallback table otherwise)
and returns (command, args) pairs.

allowed_in_auto gates the side effects: safe commands (learning and
inspection: /learn /status /brain /policy /dataset /bench) may run
inside the auto flow; conversation-state and world-mutating commands
(/clear /compact /goals /act and friends) are refused there and the
model is told why. execute_auto_command mirrors commands.py behavior
through handle_command without touching commands.py.
"""
from __future__ import annotations

try:
    from .commands import COMMANDS as _REGISTRY_COMMANDS, handle_command
except ImportError:  # if commands.py is ever restructured
    _REGISTRY_COMMANDS = None
    handle_command = None

LOCAL_COMMANDS = ("/clear", "/compact", "/learn", "/policy", "/brain",
                  "/status", "/bench", "/dataset", "/goals", "/act",
                  "/search", "/tools", "/tool", "/memory", "/quantum",
                  "/prompt", "/help")

AUTO_SAFE = {"/learn", "/status", "/brain", "/policy", "/dataset", "/bench",
              "/tools", "/tool", "/memory", "/quantum", "/prompt", "/tune",
              "/grade", "/search",
             "/tools", "/tool", "/memory"}


def registry_commands():
    return _REGISTRY_COMMANDS if _REGISTRY_COMMANDS is not None else LOCAL_COMMANDS


def parse_model_commands(text: str) -> list[tuple[str, str]]:
    """Every slash-command occurrence with its trailing argument text."""
    if not isinstance(text, str):
        return []
    commands = set(registry_commands())
    import re
    found = []
    pattern = re.compile(r"/([a-z]+)")
    matches = list(pattern.finditer(text))
    for index, match in enumerate(matches):
        word = "/" + match.group(1)
        if word not in commands:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        args = text[match.end():end].strip()
        found.append((word, args))
    return found


def allowed_in_auto(command: str) -> bool:
    """True only for the safe learning/inspection commands."""
    return command in AUTO_SAFE


def explain_gate(command: str) -> str:
    if allowed_in_auto(command):
        return f"{command} is safe in the auto flow"
    return (f"{command} is refused in the auto flow: it mutates conversation "
            "state or the outside world; run it from an explicit chat turn")


def execute_auto_command(command: str, args: str, state_dir,
                         *, memory=None, allow_writes: bool = False) -> dict:
    """Mirror commands.py behavior for one safe command."""
    if not allowed_in_auto(command):
        return {"command": command, "error": explain_gate(command)}
    if handle_command is None:
        return {"command": command, "error": "commands.py is unavailable"}
    text = (command + " " + args).strip()
    return handle_command(text, state_dir, memory=memory,
                          allow_writes=allow_writes)
