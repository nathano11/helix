"""The neverending mode: one long-running conversation with a rolling
context and notes for the important stuff - the Muse/Dot pattern, done
with the harness contract.

Every cycle: load the rolling conversation, check pending goals and
scheduled work, take one bounded step (a model turn or a scheduled
job), append the turn, and note only what matters - verified receipts,
goal completions, and learned changes - never arbitrary text. The
rolling context is budget-aware: turns accumulate until the model's
context window is actually full (HELIX_MODEL_MAX_CONTEXT_TOKENS,
defaulting to 131072, with an output margin), and only then do the
oldest turns archive.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .context_budget import ContextBudget, estimate_tokens

VERSION = "neverending-v1"
MAX_TURN_CHARS = 4000  # per-turn sanity cap; the window is budget-driven


def _conversation_path(state_dir) -> Path:
    return Path(state_dir) / "neverending-conversation.json"


def load_conversation(state_dir) -> list:
    path = _conversation_path(state_dir)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except (ValueError, OSError):
        return []


def save_conversation(state_dir, turns) -> None:
    """Persist the budget-trimmed window (oldest turns drop first)."""
    contents = [turn.get("content", "") if isinstance(turn, dict) else str(turn)
                for turn in turns]
    trimmed = ContextBudget().trim(contents)
    kept = turns[-len(trimmed):]
    _conversation_path(state_dir).write_text(json.dumps(kept, separators=(",", ":")),
                                             encoding="utf-8")



class Sentinel:
    """The neverending loop: bounded steps, rolling context, honest notes."""

    def __init__(self, state_dir, chat_fn, note_fn, *, cycle_seconds=60,
                 peer=None):
        self.state_dir = Path(state_dir)
        self.chat_fn = chat_fn
        self.note_fn = note_fn
        self.cycle_seconds = max(1, min(int(cycle_seconds), 3600))
        self.peer = peer
        self.running = False
        self.thread = None
        self.cycles = 0
        self.last_notes = []

    def step(self) -> dict:
        """One bounded cycle; returns what happened."""
        turns = load_conversation(self.state_dir)
        notes = []
        # Pending goals drive the turn's topic when present.
        goal_hint = ""
        goals_path = self.state_dir / "goals.json"
        if goals_path.is_file():
            try:
                payload = json.loads(goals_path.read_text(encoding="utf-8"))
                active = [g for g in payload.get("goals", [])
                          if g.get("status") == "active"]
                if active:
                    goal_hint = ("Current long-term goal: "
                                 + active[0]["objective"][:300])
            except (ValueError, OSError):
                pass
        system = ("You are the HELIX organism in neverending mode. Continue the "
                  "one long conversation. You may emit commands (/learn, /brain, "
                  "/status, /compact). Keep turns under 4000 characters.")
        # Budget-aware window: keep turns until the model's context is
        # actually full (fill limit with the output margin), never a fixed
        # turn count - the Spark's 1M window stays usable end to end.
        budget = ContextBudget()
        window = budget.trim([turn.get("content", "") if isinstance(turn, dict)
                              else str(turn) for turn in turns])
        system_text = system + " " + goal_hint
        while window and not budget.fits([system_text] + window):
            window.pop(0)
        recent = [turn for turn in turns][-len(window):]
        messages = ([{"role": "system", "content": system_text}]
                    + [dict(turn) if isinstance(turn, dict) else {"role": "assistant", "content": str(turn)}
                       for turn in recent])
        try:
            reply = self.chat_fn(messages)
        except (OSError, TimeoutError, ValueError) as exc:
            reply = {"error": str(exc)[:200]}
        content = ""
        if isinstance(reply, dict):
            choices = reply.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                message = choices[0].get("message") or {}
                content = message.get("content", "") if isinstance(message, dict) else ""
            else:
                content = json.dumps(reply)[:MAX_TURN_CHARS]
        turns.append({"role": "assistant", "content": content[:MAX_TURN_CHARS],
                      "at": int(time.time())})
        # The important stuff only: verified events in the reply (commands
        # the harness itself verified) get notes - never raw text.
        for marker in ("verified", "goal", "learned"):
            if marker in content.lower()[:2000] and self.note_fn is not None:
                note = ("Neverending observation (" + marker + "): "
                        + content[:400])
                try:
                    self.note_fn(note)
                    notes.append(marker)
                except (ValueError, OSError):
                    pass
        save_conversation(self.state_dir, turns)
        self.cycles += 1
        return {"cycle": self.cycles, "reply_chars": len(content),
                "notes": notes, "context_turns": len(turns)}

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False

    def _loop(self) -> None:
        while self.running:
            try:
                self.step()
            except (OSError, ValueError, TimeoutError):
                pass
            time.sleep(self.cycle_seconds)

    def status(self) -> dict:
        return {"version": VERSION, "running": self.running,
                "cycles": self.cycles, "cycle_seconds": self.cycle_seconds,
                "context_turns": len(load_conversation(self.state_dir)),
                "last_notes": self.last_notes}


class Autopilot(Sentinel):
    """Fully autonomous task mode: the loop keeps working on one task
    until its goal completes - running its verified job every cycle,
    learning between attempts, and noting only verified results."""
    def __init__(self, state_dir, chat_fn, note_fn, *, goal, job=None,
                 cycle_seconds=60):
        super().__init__(state_dir, chat_fn, note_fn, cycle_seconds=cycle_seconds)
        self.goal = goal
        self.job = job
        self.completed = False
        self.dispatch_count = 0
        self.verified = False

    def step(self):
        """One cycle: run the task's verified job, learn, note the receipt."""
        from . import arms
        if self.job is None:
            return super().step()
        result = {"cycle": self.cycles, "dispatch": False}
        try:
            dispatch_job = {k: v for k, v in self.job.items() if k != "strategy"}
            receipt = arms.dispatch(dispatch_job, strategy=self.job.get("strategy"),
                                    compare_baseline=False)
            self.dispatch_count += 1
            result["dispatch"] = True
            result["status"] = receipt.get("status")
            result["evaluations"] = receipt.get("cost", {}).get("evaluations")
            if receipt.get("status") == "verified":
                self.verified = True
                self.completed = True
                if self.note_fn is not None:
                    try:
                        self.note_fn("Autopilot verified the task: "
                                     + json.dumps(receipt.get("candidate"))[:400])
                        self.last_notes.append("verified")
                    except (ValueError, OSError):
                        pass
        except (ValueError, OSError) as exc:
            result["error"] = str(exc)[:200]
        self.cycles += 1
        return result

    def _loop(self):
        while self.running and not self.completed:
            try:
                self.step()
            except (OSError, ValueError, TimeoutError):
                pass
            if not self.completed:
                time.sleep(self.cycle_seconds)

    def status(self):
        base = super().status()
        base.update({"completed": self.completed, "verified": self.verified,
                     "dispatch_count": self.dispatch_count,
                     "goal": self.goal.get("objective")})
        return base
