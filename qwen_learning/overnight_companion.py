"""Overnight Persistent Learning Companion & Anti-Drift Anchor for HELIX.

Gives an autonomous overnight HELIX instance (e.g. on DGX Spark) a toggleable
companion/anchor agent it periodically checks in with so it is never isolated
in long persistence loops and does not drift into duplicate goals, tool-policy
poisoning, or repetitive busywork.

Persisted state lives in `<state_dir>/overnight_companion.json`, and every
check-in is posted onto HELIX's shared `agent_hierarchy` Swarm Board so the
user can inspect the dialogue directly in the Agent Hierarchy window.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

CONFIG_FILENAME = "overnight_companion.json"
DEFAULT_CHECKIN_INTERVAL_CYCLES = 3
DEFAULT_COMPANION_NAME = "overnight-anchor"
DEFAULT_COMPANION_ROLE = (
    "Persistent overnight check-in companion & anti-drift anchor. "
    "Reviews recent learning cycles, catches duplicate goals or tunnel vision, "
    "validates reversible environment customizations, and keeps the main agent grounded."
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".companion.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def default_config() -> dict[str, Any]:
    return {
        "schema": "helix.overnight_companion.v1",
        "enabled": True,
        "companion_name": DEFAULT_COMPANION_NAME,
        "companion_id": None,
        "checkin_every_cycles": DEFAULT_CHECKIN_INTERVAL_CYCLES,
        "allow_env_customization": True,
        "cycle_count": 0,
        "total_checkins": 0,
        "last_checkin_at": None,
        "last_focus": "",
        "history": [],
    }


def load_companion_config(state_dir: str | Path) -> dict[str, Any]:
    path = Path(state_dir) / CONFIG_FILENAME
    cfg = default_config()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
        except (OSError, ValueError):
            pass
    return cfg


def save_companion_config(state_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    path = Path(state_dir) / CONFIG_FILENAME
    _atomic_write_json(path, cfg)
    return cfg


def toggle_companion(
    state_dir: str | Path,
    *,
    enabled: bool,
    checkin_every_cycles: int | None = None,
    allow_env_customization: bool | None = None,
    companion_name: str | None = None,
) -> dict[str, Any]:
    """Enable or disable the overnight check-in companion and register it on the Swarm Board."""
    cfg = load_companion_config(state_dir)
    cfg["enabled"] = bool(enabled)
    if checkin_every_cycles is not None:
        cfg["checkin_every_cycles"] = max(1, min(50, int(checkin_every_cycles)))
    if allow_env_customization is not None:
        cfg["allow_env_customization"] = bool(allow_env_customization)
    if isinstance(companion_name, str) and companion_name.strip():
        cfg["companion_name"] = companion_name.strip()[:48]
    if cfg["enabled"]:
        cfg["companion_id"] = _ensure_companion_agent(state_dir, cfg)
    return save_companion_config(state_dir, cfg)


def _ensure_companion_agent(state_dir: str | Path, cfg: dict[str, Any]) -> str | None:
    try:
        from . import agent_hierarchy as ah
        tree = ah.get_hierarchy_tree(state_dir, include_stopped=True)
        agents = tree.get("agents") if isinstance(tree, dict) else []
        existing_id = cfg.get("companion_id")
        if existing_id and any((a.get("agent_id") or a.get("id")) == existing_id for a in (agents or [])):
            return str(existing_id)
        for a in (agents or []):
            if a.get("name") == cfg.get("companion_name"):
                return str(a.get("agent_id") or a.get("id"))
        spawned = ah.spawn_agent(
            state_dir,
            name=str(cfg.get("companion_name") or DEFAULT_COMPANION_NAME),
            role="overnight-companion",
            system_prompt=(
                "You are HELIX's persistent overnight check-in partner. Keep the main agent "
                "grounded during autonomous runs: catch duplicate goals, detect drift or loops, "
                "verify every self-customization is reversible and measured, and suggest one crisp next step."
            ),
            persistent=True,
        )
        agent_obj = spawned.get("agent") if isinstance(spawned, dict) else None
        aid = (agent_obj.get("agent_id") or agent_obj.get("id")) if isinstance(agent_obj, dict) else spawned.get("agent_id")
        return str(aid) if aid else None
    except Exception:
        return cfg.get("companion_id")


def _normalize_objective(text: str) -> str:
    s = re.sub(r"night optimization cycle \d+\s*:\s*", "", str(text or ""), flags=re.I)
    s = re.sub(r"\bmax \d+ rounds\b", "", s, flags=re.I)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def prune_duplicate_goals(state_dir: str | Path) -> dict[str, Any]:
    """Collapse duplicate active goals in `<state_dir>/goals.json` (retaining the newest unique entry)."""
    goals_path = Path(state_dir) / "goals.json"
    if not goals_path.is_file():
        return {"found": False, "before": 0, "after": 0, "pruned": 0}
    try:
        raw = json.loads(goals_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"found": True, "error": "unparseable goals.json", "pruned": 0}
    wrapped = isinstance(raw, dict) and isinstance(raw.get("goals"), list)
    items = list(raw["goals"]) if wrapped else (list(raw) if isinstance(raw, list) else [])
    before = len(items)
    seen: set[str] = set()
    kept: list[Any] = []
    # Walk newest-first so we keep the latest copy of each unique objective
    for item in reversed(items):
        if not isinstance(item, dict):
            kept.append(item)
            continue
        status = str(item.get("status") or "active").lower()
        key = _normalize_objective(item.get("objective") or item.get("title") or item.get("text") or "")
        if status == "active" and key:
            if key in seen:
                continue
            seen.add(key)
        kept.append(item)
    kept.reverse()
    pruned = before - len(kept)
    if pruned > 0:
        out_obj: Any = dict(raw, goals=kept) if wrapped else kept
        goals_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"found": True, "before": before, "after": len(kept), "pruned": pruned}


def run_companion_checkin(
    state_dir: str | Path,
    *,
    summary: str = "",
    current_focus: str = "",
    client: Any = None,
    auto_prune_goals: bool = True,
) -> dict[str, Any]:
    """Perform one structured overnight check-in with the companion agent.

    If `enabled` is False, returns immediately with `skipped=True` (zero drift overhead).
    When `client` is provided, asks the companion model for a short grounding reply;
    otherwise produces a deterministic heuristic anti-drift review so it works offline too.
    """
    cfg = load_companion_config(state_dir)
    if not cfg.get("enabled", True):
        return {"ok": True, "skipped": True, "reason": "companion_disabled", "enabled": False}

    prune_info = prune_duplicate_goals(state_dir) if auto_prune_goals else {"pruned": 0}
    alerts: list[str] = []
    if prune_info.get("pruned", 0) > 0:
        alerts.append(
            f"Pruned {prune_info['pruned']} duplicate active goal(s) "
            f"({prune_info['before']} -> {prune_info['after']})."
        )
    prev_focus = str(cfg.get("last_focus") or "").strip()
    cur_focus = str(current_focus or "").strip()
    if prev_focus and cur_focus and _normalize_objective(prev_focus) == _normalize_objective(cur_focus):
        alerts.append(
            f"Same focus repeated across check-ins ({cur_focus[:80]!r}) — verify measurable progress or pivot."
        )

    companion_reply = ""
    if client is not None and hasattr(client, "chat"):
        try:
            prompt_msgs = [
                {"role": "system", "content": DEFAULT_COMPANION_ROLE + " Keep check-ins concise (3-5 bullet points)."},
                {
                    "role": "user",
                    "content": (
                        f"Overnight check-in #{int(cfg.get('total_checkins', 0)) + 1}.\n"
                        f"Current focus: {cur_focus or '(unspecified)'}\n"
                        f"Previous focus: {prev_focus or '(none)'}\n"
                        f"Recent cycle summary: {summary[:1600] or '(none)'}\n"
                        f"Automated drift alerts: {alerts or ['none']}\n\n"
                        "Give a brief grounding check-in: (1) any drift/loop warning, "
                        "(2) whether recent changes are verified & reversible, and "
                        "(3) one concrete high-value next action."
                    ),
                },
            ]
            resp = client.chat(prompt_msgs, max_tokens=280, temperature=0.4)
            choices = resp.get("choices") if isinstance(resp, dict) else None
            if isinstance(choices, list) and choices:
                msg = (choices[0] or {}).get("message") or {}
                companion_reply = str(msg.get("content") or "").strip()
        except Exception:
            companion_reply = ""

    if not companion_reply:
        lines = [
            f"Check-in #{int(cfg.get('total_checkins', 0)) + 1} grounded.",
            f"Focus: {cur_focus or 'general overnight learning'}.",
        ]
        if alerts:
            lines.append("Drift checks: " + " ".join(alerts))
        else:
            lines.append("Drift checks: clean (no duplicate goals or repeated-focus stall detected).")
        lines.append(
            "Next: run one verifiable benchmark/test or safe reversible tool improvement and record a receipt."
        )
        companion_reply = " ".join(lines)

    cid = _ensure_companion_agent(state_dir, cfg)
    cfg["companion_id"] = cid
    cfg["total_checkins"] = int(cfg.get("total_checkins", 0)) + 1
    cfg["last_checkin_at"] = int(time.time())
    if cur_focus:
        cfg["last_focus"] = cur_focus[:240]
    entry = {
        "checkin": cfg["total_checkins"],
        "ts": cfg["last_checkin_at"],
        "focus": cur_focus[:240],
        "alerts": alerts,
        "pruned_goals": int(prune_info.get("pruned", 0)),
        "reply": companion_reply[:1200],
    }
    history = list(cfg.get("history") or [])
    history.append(entry)
    cfg["history"] = history[-40:]
    save_companion_config(state_dir, cfg)

    try:
        from . import agent_hierarchy as ah
        ah.post_board_message(
            state_dir,
            agent_id=str(cid or cfg.get("companion_name") or DEFAULT_COMPANION_NAME),
            text=f"[Overnight Check-In #{cfg['total_checkins']}] {companion_reply[:800]}",
        )
    except Exception:
        pass

    return {
        "ok": True,
        "skipped": False,
        "enabled": True,
        "companion_id": cid,
        "companion_name": cfg["companion_name"],
        "checkin": cfg["total_checkins"],
        "alerts": alerts,
        "prune_info": prune_info,
        "reply": companion_reply,
    }
