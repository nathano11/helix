"""Model runners shared by autonomous HELIX features (subagents, scheduled wakeups).

One small bridge so the agent hierarchy, the scheduler daemon and any future
background worker drive the SAME live model client the chat uses, with the same
honest error handling. Pure stdlib; the client is whatever `workflow.client` is.
"""
from __future__ import annotations

from typing import Any, Callable

DEFAULT_AGENT_MAX_TOKENS = 4096
_MAX_INBOX_MESSAGES = 12
_MAX_INBOX_CHARS = 6000


def _reply_text(response: Any) -> str:
    """Visible answer text from an OpenAI-style chat completion (reasoning as fallback)."""
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message") if isinstance(choices[0].get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    return reasoning.strip() if isinstance(reasoning, str) else ""


def run_model(client: Any, system_prompt: str, user_text: str, *,
              history: list[dict[str, Any]] | None = None,
              max_tokens: int = DEFAULT_AGENT_MAX_TOKENS) -> dict[str, Any]:
    """One blocking model call. Never raises: failures come back as {"ok": False, "error"}."""
    if client is None or not callable(getattr(client, "chat", None)):
        return {"ok": False, "error": "no live model client is attached to HELIX"}
    messages: list[dict[str, Any]] = []
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    for turn in history or ():
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and isinstance(turn.get("content"), str):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": str(user_text or "").strip() or "(empty task)"})
    try:
        response = client.chat(messages, max_tokens=int(max_tokens),
                               extra={"chat_template_kwargs": {"enable_thinking": False}})
    except TypeError:
        response = client.chat(messages, max_tokens=int(max_tokens))
    except Exception as exc:  # noqa: BLE001 - background work reports, never crashes
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:240]}"}
    text = _reply_text(response)
    if not text:
        return {"ok": False, "error": "the model returned an empty reply"}
    return {"ok": True, "output": text}


def _node_field(node: Any, key: str, default: Any = "") -> Any:
    try:
        value = node[key]
    except (KeyError, TypeError, IndexError):
        value = getattr(node, key, default)
    return default if value is None else value


def make_agent_runner(client: Any) -> Callable[[Any, str, list[dict[str, Any]]], dict[str, Any]]:
    """`runner_fn(agent_node, task, inbox_messages)` for `agent_hierarchy`."""

    def _runner(agent_node: Any, task: str, inbox_messages: list[dict[str, Any]]) -> dict[str, Any]:
        name = str(_node_field(agent_node, "name", "agent"))
        role = str(_node_field(agent_node, "role", "worker"))
        system = str(_node_field(agent_node, "system_prompt", "")).strip()
        notes = str(_node_field(agent_node, "memory_notes", "")).strip()
        header = f"You are {name}, a HELIX subagent with the role: {role}."
        prompt = "\n\n".join(p for p in (header, system, f"Your persistent notes:\n{notes}" if notes else "") if p)
        inbox_lines: list[str] = []
        used = 0
        for msg in list(inbox_messages or ())[-_MAX_INBOX_MESSAGES:]:
            if not isinstance(msg, dict):
                continue
            line = f"- from {msg.get('from_agent_id') or msg.get('from') or 'unknown'}: {str(msg.get('content') or '')[:800]}"
            if used + len(line) > _MAX_INBOX_CHARS:
                break
            inbox_lines.append(line)
            used += len(line)
        task_text = str(task or "")
        if inbox_lines:
            task_text = "Recent messages in your inbox:\n" + "\n".join(inbox_lines) + "\n\nTask:\n" + task_text
        return run_model(client, prompt, task_text)

    return _runner


def make_schedule_runner(client: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """`runner_fn(job)` for `scheduler_tools.ModelSchedulerDaemon`."""

    def _runner(job: dict[str, Any]) -> dict[str, Any]:
        name = str(job.get("name") or "scheduled job")
        system = (
            "You are HELIX running a scheduled wakeup you set for yourself earlier. "
            f"Job: {name}. Do the task and reply with the result plainly."
        )
        return run_model(client, system, str(job.get("prompt") or ""))

    return _runner
