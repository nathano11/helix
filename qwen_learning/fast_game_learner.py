"""On-the-fly Fast Game & Puzzle Learner + Strictly Sandboxed HTML5 Canvas Validator.

Pure Python standard library (zero ``torch``, zero ``numpy``) so it loads in
milliseconds on hot paths and learns new games/puzzles online in milliseconds:

1. **Three fast online learners** (no offline training, bounded memory):
   - ``FastTabularUCBQLearner``: online Q-learning + UCB-1 exploration bonus +
     replacing eligibility traces ``TD(lambda)`` for finite-state games & puzzles.
   - ``WoodburyFastLinearLearner``: exact rank-1 Sherman-Morrison-Woodbury
     Recursive Least Squares (RLS + LinUCB) generalizing on the fly across
     unseen structured states (e.g. 8-puzzle scrambles, feature puzzles).
   - ``FastSoftmaxPolicyLearner``: baseline-subtracted online REINFORCE
     softmax policy-gradient learner.

2. **Built-in verifiable environments + declarative ``CustomSpecEnv``**:
   - ``tictactoe``, ``nim``, ``grid_maze``, ``lights_out``, ``sliding_puzzle``,
     plus user/model-supplied declarative JSON MDP or ASCII grid specs
     (strictly validated, zero ``eval``/``exec``).
   - ``train_on_the_fly(...)`` emits SHA-256 learning-curve receipts comparing
     independent untrained baseline, early-window, late-window, and greedy
     held-out evaluation (``native_weights_changed=False``).

3. **Strictly sandboxed HTML5 ``<canvas>`` Mini-Game Validator**:
   - ``validate_sandboxed_html_app(html, title)`` audits self-contained HTML5
     mini-games via ``html.parser.HTMLParser`` + CSS/JS static security checks:
     zero external scripts/links/iframes/forms/network/storage/breakout APIs,
     strictly ``sandbox="allow-scripts"`` ONLY (NEVER ``allow-same-origin``),
     and injects a strict defensive CSP meta tag ready for Desktop Window
     Manager ``<iframe sandbox="allow-scripts" srcdoc="...">`` windows.
   - ``build_builtin_canvas_game(kind, ...)`` generates playable self-contained
     HTML5 ``<canvas>`` mini-games (``snake``, ``tictactoe``, ``lights_out``,
     ``maze``) with optional embedded on-the-fly learned policy tables.
"""
from __future__ import annotations

import hashlib
import html as _html_lib
import json
import math
import os
import random
import re
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

VERSION = "fast-game-learner-v1"
RECEIPT_SCHEMA = "helix.fast_game_receipt.v1"
APP_SCHEMA = "helix.sandboxed_html_app.v1"

MAX_EPISODES = 5_000
MIN_EPISODES = 10
MAX_EVAL_EPISODES = 500
MIN_EVAL_EPISODES = 4
MAX_Q_STATES = 20_000
MAX_FEATURE_DIM = 32
MAX_CUSTOM_STATES = 256
MAX_CUSTOM_ACTIONS = 16
MAX_GRID_DIM = 16

MAX_HTML_BYTES = 128 * 1024
MAX_HTML_TAGS = 2_000
MAX_HTML_DEPTH = 64
SANDBOX_ATTR = "allow-scripts"
STRICT_APP_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src data:; "
    "connect-src 'none'; "
    "frame-src 'none'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'none';"
)

_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(4):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _finite_float(value: Any, default: float = 0.0, lo: float = -1e6, hi: float = 1e6) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    v = float(value)
    if not math.isfinite(v):
        return default
    return max(lo, min(hi, v))


def _clamp_features(vec: list[float]) -> list[float]:
    if not vec:
        return [1.0]
    return [_finite_float(x, 0.0, -100.0, 100.0) for x in vec[:MAX_FEATURE_DIM]]


# ---------------------------------------------------------------------------
# 1. Verifiable Built-in & Declarative Custom Game/Puzzle Environments
# ---------------------------------------------------------------------------

class BaseGameEnv:
    """Deterministic, bounded game/puzzle environment interface."""

    name: str = "base"
    description: str = ""
    max_steps: int = 32

    def reset(self, rng: random.Random) -> Any:
        raise NotImplementedError

    def legal_actions(self, state: Any) -> list[Any]:
        raise NotImplementedError

    def step(self, state: Any, action: Any, rng: random.Random) -> tuple[Any, float, bool, dict[str, Any]]:
        raise NotImplementedError

    def featurize(self, state: Any, action: Any) -> list[float]:
        return [1.0]

    def state_label(self, state: Any) -> str:
        return str(state)


class TicTacToeEnv(BaseGameEnv):
    """3x3 Tic-Tac-Toe against a configurable tactical/random opponent."""

    name = "tictactoe"
    description = "3x3 Tic-Tac-Toe (agent=X vs semi-tactical opponent=O)"
    max_steps = 9
    _LINES = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )

    def __init__(self, *, opponent_skill: float = 0.45) -> None:
        self.opponent_skill = max(0.0, min(1.0, float(opponent_skill)))

    @classmethod
    def _winner(cls, board: tuple[int, ...]) -> int:
        for a, b, c in cls._LINES:
            s = board[a] + board[b] + board[c]
            if s == 3:
                return 1
            if s == -3:
                return -1
        return 0

    def reset(self, rng: random.Random) -> tuple[int, ...]:
        _ = rng
        return (0,) * 9

    def legal_actions(self, state: tuple[int, ...]) -> list[int]:
        return [i for i, cell in enumerate(state) if cell == 0]

    def _opponent_move(self, board: list[int], rng: random.Random) -> int:
        empty = [i for i, cell in enumerate(board) if cell == 0]
        if rng.random() < self.opponent_skill:
            # Take immediate win if available
            for i in empty:
                board[i] = -1
                won = self._winner(tuple(board)) == -1
                board[i] = 0
                if won:
                    return i
            # Block immediate threat if available
            for i in empty:
                board[i] = 1
                threat = self._winner(tuple(board)) == 1
                board[i] = 0
                if threat:
                    return i
        return rng.choice(empty)

    def step(self, state: tuple[int, ...], action: int, rng: random.Random) -> tuple[tuple[int, ...], float, bool, dict[str, Any]]:
        if not isinstance(action, int) or action < 0 or action >= 9 or state[action] != 0:
            raise ValueError(f"illegal TicTacToe action {action!r}")
        board = list(state)
        board[action] = 1
        t_board = tuple(board)
        if self._winner(t_board) == 1:
            return t_board, 1.0, True, {"won": True, "outcome": "win"}
        if 0 not in t_board:
            return t_board, 0.15, True, {"won": False, "outcome": "draw"}
        opp = self._opponent_move(board, rng)
        board[opp] = -1
        t_board = tuple(board)
        if self._winner(t_board) == -1:
            return t_board, -1.0, True, {"won": False, "outcome": "loss"}
        if 0 not in t_board:
            return t_board, 0.15, True, {"won": False, "outcome": "draw"}
        return t_board, 0.0, False, {"won": False, "outcome": "ongoing"}

    def featurize(self, state: tuple[int, ...], action: int) -> list[float]:
        board = list(state)
        board[action] = 1
        nxt = tuple(board)
        win_now = 1.0 if self._winner(nxt) == 1 else 0.0
        # Did this move block an immediate opponent win?
        opp_test = list(state)
        opp_test[action] = -1
        block_now = 1.0 if self._winner(tuple(opp_test)) == -1 else 0.0
        own_twos = 0.0
        opp_twos = 0.0
        for a, b, c in self._LINES:
            vals = (nxt[a], nxt[b], nxt[c])
            if vals.count(1) == 2 and vals.count(0) == 1:
                own_twos += 1.0
            if vals.count(-1) == 2 and vals.count(0) == 1:
                opp_twos += 1.0
        is_center = 1.0 if action == 4 else 0.0
        is_corner = 1.0 if action in (0, 2, 6, 8) else 0.0
        fork = 1.0 if own_twos >= 2.0 else 0.0
        filled = sum(1 for c in nxt if c != 0) / 9.0
        return _clamp_features([1.0, win_now, block_now, fork, is_center, is_corner, own_twos / 3.0, opp_twos / 3.0, filled])

    def state_label(self, state: tuple[int, ...]) -> str:
        return "".join("X" if c == 1 else ("O" if c == -1 else ".") for c in state)


class NimEnv(BaseGameEnv):
    """Normal-play Nim (last player to take a stone wins)."""

    name = "nim"
    description = "Normal-play Nim with canonical sorted heaps"
    max_steps = 25

    def __init__(self, *, heaps: tuple[int, ...] = (1, 3, 5), opponent_skill: float = 0.35) -> None:
        clean = tuple(sorted(max(1, min(int(h), 9)) for h in heaps[:4]))
        if not clean:
            clean = (1, 3, 5)
        self.initial_heaps = clean
        self.opponent_skill = max(0.0, min(1.0, float(opponent_skill)))

    @staticmethod
    def _nim_sum(heaps: tuple[int, ...]) -> int:
        x = 0
        for h in heaps:
            x ^= h
        return x

    def reset(self, rng: random.Random) -> tuple[int, ...]:
        _ = rng
        return self.initial_heaps

    def legal_actions(self, state: tuple[int, ...]) -> list[tuple[int, int]]:
        actions: list[tuple[int, int]] = []
        seen_sizes: set[int] = set()
        for idx, h in enumerate(state):
            if h <= 0 or h in seen_sizes:
                continue
            seen_sizes.add(h)
            for take in range(1, h + 1):
                actions.append((idx, take))
        return actions

    @staticmethod
    def _apply(state: tuple[int, ...], action: tuple[int, int]) -> tuple[int, ...]:
        idx, take = action
        if not (0 <= idx < len(state)) or not (1 <= take <= state[idx]):
            raise ValueError(f"illegal Nim action {action!r} for {state!r}")
        nxt = list(state)
        nxt[idx] -= take
        return tuple(sorted(nxt))

    def _opponent_move(self, state: tuple[int, ...], rng: random.Random) -> tuple[int, int]:
        actions = self.legal_actions(state)
        if rng.random() < self.opponent_skill:
            for act in actions:
                if self._nim_sum(self._apply(state, act)) == 0:
                    return act
        return rng.choice(actions)

    def step(self, state: tuple[int, ...], action: tuple[int, int], rng: random.Random) -> tuple[tuple[int, ...], float, bool, dict[str, Any]]:
        after = self._apply(state, action)
        if sum(after) == 0:
            return after, 1.0, True, {"won": True, "outcome": "win"}
        opp = self._opponent_move(after, rng)
        after_opp = self._apply(after, opp)
        if sum(after_opp) == 0:
            return after_opp, -1.0, True, {"won": False, "outcome": "loss"}
        return after_opp, 0.0, False, {"won": False, "outcome": "ongoing"}

    def featurize(self, state: tuple[int, ...], action: tuple[int, int]) -> list[float]:
        after = self._apply(state, action)
        total = sum(after)
        xor_zero = 1.0 if self._nim_sum(after) == 0 else 0.0
        win_now = 1.0 if total == 0 else 0.0
        nonzero = sum(1 for h in after if h > 0)
        return _clamp_features([
            1.0,
            win_now,
            xor_zero,
            1.0 if nonzero == 1 else 0.0,
            nonzero / max(1.0, float(len(after))),
            total / max(1.0, float(sum(self.initial_heaps))),
        ])


class GridMazeEnv(BaseGameEnv):
    """Deterministic 2D Grid Maze with walls, traps, and shortest-path goal."""

    name = "grid_maze"
    description = "2D Grid Maze with walls, traps, and shortest-path goal"
    _DEFAULT_ROWS = (
        "S..#.",
        ".#.#.",
        "...#.",
        ".#...",
        ".X..G",
    )
    _DIRS: dict[str, tuple[int, int]] = {
        "U": (-1, 0),
        "D": (1, 0),
        "L": (0, -1),
        "R": (0, 1),
    }

    def __init__(self, *, rows: tuple[str, ...] | list[str] | None = None, max_steps: int = 24) -> None:
        raw_rows = tuple(str(r) for r in (rows if rows is not None else self._DEFAULT_ROWS))
        if not (2 <= len(raw_rows) <= MAX_GRID_DIM):
            raise ValueError(f"grid height must be in [2, {MAX_GRID_DIM}]")
        width = len(raw_rows[0])
        if not (2 <= width <= MAX_GRID_DIM) or any(len(r) != width for r in raw_rows):
            raise ValueError(f"grid must be rectangular with width in [2, {MAX_GRID_DIM}]")
        start = None
        goals: set[tuple[int, int]] = set()
        walls: set[tuple[int, int]] = set()
        traps: set[tuple[int, int]] = set()
        for r_i, row in enumerate(raw_rows):
            for c_i, ch in enumerate(row):
                if ch == "S":
                    start = (r_i, c_i)
                elif ch == "G":
                    goals.add((r_i, c_i))
                elif ch == "#":
                    walls.add((r_i, c_i))
                elif ch == "X":
                    traps.add((r_i, c_i))
                elif ch != ".":
                    raise ValueError(f"unsupported grid tile {ch!r}; allowed: S, G, #, X, .")
        if start is None or not goals:
            raise ValueError("grid must define at least one S (start) and G (goal)")
        self.rows = raw_rows
        self.height = len(raw_rows)
        self.width = width
        self.start = start
        self.goals = frozenset(goals)
        self.walls = frozenset(walls)
        self.traps = frozenset(traps)
        self.max_steps = max(4, min(int(max_steps), 128))

    def reset(self, rng: random.Random) -> tuple[int, int]:
        _ = rng
        return self.start

    def legal_actions(self, state: tuple[int, int]) -> list[str]:
        _ = state
        return ["U", "D", "L", "R"]

    def _next_pos(self, state: tuple[int, int], action: str) -> tuple[tuple[int, int], bool]:
        if action not in self._DIRS:
            raise ValueError(f"illegal maze action {action!r}")
        dr, dc = self._DIRS[action]
        nr, nc = state[0] + dr, state[1] + dc
        if not (0 <= nr < self.height and 0 <= nc < self.width) or (nr, nc) in self.walls:
            return state, True
        return (nr, nc), False

    def _min_goal_dist(self, pos: tuple[int, int]) -> int:
        return min(abs(pos[0] - gr) + abs(pos[1] - gc) for gr, gc in self.goals)

    def step(self, state: tuple[int, int], action: str, rng: random.Random) -> tuple[tuple[int, int], float, bool, dict[str, Any]]:
        _ = rng
        nxt, bumped = self._next_pos(state, action)
        if nxt in self.goals:
            return nxt, 1.0, True, {"won": True, "outcome": "goal"}
        if nxt in self.traps:
            return nxt, -1.0, True, {"won": False, "outcome": "trap"}
        penalty = -0.08 if bumped else -0.03
        return nxt, penalty, False, {"won": False, "outcome": "step", "bumped": bumped}

    def featurize(self, state: tuple[int, int], action: str) -> list[float]:
        nxt, bumped = self._next_pos(state, action)
        span = float(self.height + self.width)
        d0 = self._min_goal_dist(state) / span
        d1 = self._min_goal_dist(nxt) / span
        return _clamp_features([
            1.0,
            1.0 if nxt in self.goals else 0.0,
            1.0 if nxt in self.traps else 0.0,
            1.0 if bumped else 0.0,
            d1,
            d0 - d1,
            nxt[0] / float(self.height),
            nxt[1] / float(self.width),
        ])


class LightsOutEnv(BaseGameEnv):
    """Toggle-cross Lights-Out puzzle with guaranteed-solvable scrambled starts."""

    name = "lights_out"
    description = "NxN Lights-Out GF(2) cross-toggle puzzle"

    def __init__(self, *, size: int = 3, scramble_moves: int = 3, max_steps: int = 8) -> None:
        self.size = max(2, min(int(size), 4))
        self.scramble_moves = max(1, min(int(scramble_moves), self.size * self.size))
        self.max_steps = max(self.scramble_moves + 2, min(int(max_steps), 32))
        self._masks: tuple[int, ...] = tuple(self._build_masks(self.size))
        # Fixed solvable start puzzle family (small bounded bank for crisp on-the-fly learning)
        fixed_rng = random.Random(20261208 + self.size * 31 + self.scramble_moves)
        starts: list[int] = []
        n_cells = self.size * self.size
        for _ in range(8):
            chosen = fixed_rng.sample(range(n_cells), self.scramble_moves)
            mask = 0
            for idx in chosen:
                mask ^= self._masks[idx]
            if mask != 0 and mask not in starts:
                starts.append(mask)
        self._start_bank: tuple[int, ...] = tuple(starts or [self._masks[0]])

    @staticmethod
    def _build_masks(size: int) -> list[int]:
        masks = []
        for r in range(size):
            for c in range(size):
                m = 0
                for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size:
                        m |= 1 << (nr * size + nc)
                masks.append(m)
        return masks

    def reset(self, rng: random.Random) -> int:
        return rng.choice(self._start_bank)

    def legal_actions(self, state: int) -> list[int]:
        _ = state
        return list(range(self.size * self.size))

    def step(self, state: int, action: int, rng: random.Random) -> tuple[int, float, bool, dict[str, Any]]:
        _ = rng
        if not isinstance(action, int) or not (0 <= action < len(self._masks)):
            raise ValueError(f"illegal LightsOut action {action!r}")
        nxt = state ^ self._masks[action]
        if nxt == 0:
            return nxt, 1.0, True, {"won": True, "outcome": "solved"}
        lit_before = state.bit_count()
        lit_after = nxt.bit_count()
        shaping = 0.05 * (lit_before - lit_after) / float(len(self._masks))
        return nxt, -0.05 + shaping, False, {"won": False, "outcome": "step"}

    def featurize(self, state: int, action: int) -> list[float]:
        nxt = state ^ self._masks[action]
        n_cells = float(len(self._masks))
        b0 = state.bit_count() / n_cells
        b1 = nxt.bit_count() / n_cells
        center = (self.size * self.size) // 2
        return _clamp_features([
            1.0,
            1.0 if nxt == 0 else 0.0,
            b0,
            b1,
            b0 - b1,
            1.0 if action == center else 0.0,
            1.0 if (state >> action) & 1 else 0.0,
        ])


class SlidingPuzzleEnv(BaseGameEnv):
    """NxN Sliding Tile Puzzle (2x2 or 3x3) with guaranteed-solvable scrambles.

    Excellent benchmark for online Woodbury rank-1 RLS generalization across
    unseen 3x3 8-puzzle configurations.
    """

    name = "sliding_puzzle"
    description = "NxN Sliding Tile Puzzle (online feature generalization)"
    _DIRS: dict[str, tuple[int, int]] = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    _OPP = {"U": "D", "D": "U", "L": "R", "R": "L"}

    def __init__(self, *, size: int = 3, scramble_moves: int = 4, max_steps: int = 12) -> None:
        self.size = max(2, min(int(size), 3))
        self.scramble_moves = max(1, min(int(scramble_moves), 10))
        self.max_steps = max(self.scramble_moves * 2, min(int(max_steps), 40))
        n = self.size * self.size
        self.goal: tuple[int, ...] = tuple(list(range(1, n)) + [0])
        self._goal_pos: dict[int, tuple[int, int]] = {
            tile: (idx // self.size, idx % self.size)
            for idx, tile in enumerate(self.goal)
        }

    def _manhattan(self, board: tuple[int, ...]) -> int:
        dist = 0
        for idx, tile in enumerate(board):
            if tile == 0:
                continue
            r, c = idx // self.size, idx % self.size
            gr, gc = self._goal_pos[tile]
            dist += abs(r - gr) + abs(c - gc)
        return dist

    def _misplaced(self, board: tuple[int, ...]) -> int:
        return sum(1 for i, t in enumerate(board) if t != 0 and t != self.goal[i])

    def legal_actions(self, state: tuple[int, ...]) -> list[str]:
        z = state.index(0)
        zr, zc = z // self.size, z % self.size
        acts = []
        for name, (dr, dc) in self._DIRS.items():
            nr, nc = zr + dr, zc + dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                acts.append(name)
        return acts

    def _apply(self, state: tuple[int, ...], action: str) -> tuple[int, ...]:
        if action not in self._DIRS:
            raise ValueError(f"illegal sliding action {action!r}")
        z = state.index(0)
        zr, zc = z // self.size, z % self.size
        dr, dc = self._DIRS[action]
        nr, nc = zr + dr, zc + dc
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            raise ValueError(f"out-of-bounds sliding action {action!r}")
        nz = nr * self.size + nc
        lst = list(state)
        lst[z], lst[nz] = lst[nz], lst[z]
        return tuple(lst)

    def reset(self, rng: random.Random) -> tuple[int, ...]:
        board = self.goal
        prev: str | None = None
        for _ in range(self.scramble_moves):
            opts = [a for a in self.legal_actions(board) if prev is None or a != self._OPP[prev]]
            act = rng.choice(opts)
            board = self._apply(board, act)
            prev = act
        if board == self.goal:
            act = rng.choice(self.legal_actions(board))
            board = self._apply(board, act)
        return board

    def step(self, state: tuple[int, ...], action: str, rng: random.Random) -> tuple[tuple[int, ...], float, bool, dict[str, Any]]:
        _ = rng
        nxt = self._apply(state, action)
        if nxt == self.goal:
            return nxt, 1.0, True, {"won": True, "outcome": "solved"}
        d0 = self._manhattan(state)
        d1 = self._manhattan(nxt)
        return nxt, -0.04 + 0.15 * (d0 - d1), False, {"won": False, "outcome": "step"}

    def featurize(self, state: tuple[int, ...], action: str) -> list[float]:
        nxt = self._apply(state, action)
        scale = float(self.size * self.size * self.size)
        d0 = self._manhattan(state) / scale
        d1 = self._manhattan(nxt) / scale
        m0 = self._misplaced(state) / float(self.size * self.size)
        m1 = self._misplaced(nxt) / float(self.size * self.size)
        return _clamp_features([
            1.0,
            1.0 if nxt == self.goal else 0.0,
            d0,
            d1,
            (d0 - d1) * 4.0,
            m1,
            (m0 - m1) * 2.0,
        ])


class CustomSpecEnv(BaseGameEnv):
    """Declarative JSON finite-state MDP / puzzle environment (zero eval/exec)."""

    def __init__(self, spec: dict[str, Any]) -> None:
        if not isinstance(spec, dict):
            raise ValueError("custom spec must be a JSON object")
        raw_name = str(spec.get("name") or "custom_puzzle").strip()[:64]
        self.name = raw_name or "custom_puzzle"
        self.description = str(spec.get("description") or "Declarative custom puzzle spec")[:200]
        start = spec.get("start")
        if not isinstance(start, str) or not start.strip():
            raise ValueError("custom spec requires non-empty string 'start'")
        goals = spec.get("goals")
        if not isinstance(goals, list) or not goals or not all(isinstance(g, str) and g for g in goals):
            raise ValueError("custom spec requires non-empty list of string 'goals'")
        fails = spec.get("fails") or []
        if not isinstance(fails, list) or not all(isinstance(f, str) and f for f in fails):
            raise ValueError("custom spec 'fails' must be a list of strings")
        transitions = spec.get("transitions")
        if not isinstance(transitions, dict) or not transitions:
            raise ValueError("custom spec requires non-empty 'transitions' dict")
        if len(transitions) > MAX_CUSTOM_STATES:
            raise ValueError(f"custom spec exceeds max {MAX_CUSTOM_STATES} states")
        if start not in transitions:
            raise ValueError("custom spec 'start' must appear in 'transitions'")

        clean_trans: dict[str, dict[str, tuple[str, float, bool]]] = {}
        known_states = set(transitions.keys()) | set(goals) | set(fails)
        for st, act_map in transitions.items():
            if not isinstance(st, str) or not st or not isinstance(act_map, dict) or not act_map:
                raise ValueError(f"invalid transitions entry for state {st!r}")
            if len(act_map) > MAX_CUSTOM_ACTIONS:
                raise ValueError(f"state {st!r} exceeds max {MAX_CUSTOM_ACTIONS} actions")
            clean_acts: dict[str, tuple[str, float, bool]] = {}
            for act, outcome in act_map.items():
                if not isinstance(act, str) or not act:
                    raise ValueError(f"invalid action name {act!r}")
                if not isinstance(outcome, (list, tuple)) or len(outcome) != 3:
                    raise ValueError(f"transition ({st!r}, {act!r}) must be [next_state, reward, done]")
                nxt, rew, done = outcome
                if not isinstance(nxt, str) or nxt not in known_states:
                    raise ValueError(f"transition target {nxt!r} is not a declared state/goal/fail")
                if isinstance(rew, bool) or not isinstance(rew, (int, float)) or not math.isfinite(float(rew)):
                    raise ValueError(f"transition reward must be a finite number")
                if type(done) is not bool:
                    raise ValueError("transition done flag must be boolean")
                clean_acts[act] = (nxt, max(-100.0, min(100.0, float(rew))), done)
            clean_trans[st] = clean_acts

        self.start = start
        self.goals = frozenset(goals)
        self.fails = frozenset(fails)
        self.transitions = clean_trans
        self._state_index = {s: i for i, s in enumerate(sorted(known_states))}
        self.max_steps = max(2, min(int(spec.get("max_steps", 24)), 128))

    def reset(self, rng: random.Random) -> str:
        _ = rng
        return self.start

    def legal_actions(self, state: str) -> list[str]:
        return sorted(self.transitions.get(state, {}).keys())

    def step(self, state: str, action: str, rng: random.Random) -> tuple[str, float, bool, dict[str, Any]]:
        _ = rng
        act_map = self.transitions.get(state)
        if not act_map or action not in act_map:
            raise ValueError(f"illegal action {action!r} in state {state!r}")
        nxt, rew, done = act_map[action]
        won = nxt in self.goals
        terminal = bool(done or won or nxt in self.fails or nxt not in self.transitions)
        return nxt, rew, terminal, {"won": won, "outcome": "goal" if won else ("fail" if nxt in self.fails else "step")}

    def featurize(self, state: str, action: str) -> list[float]:
        nxt, rew, done = self.transitions[state][action]
        denom = float(max(1, len(self._state_index)))
        return _clamp_features([
            1.0,
            1.0 if nxt in self.goals else 0.0,
            1.0 if nxt in self.fails else 0.0,
            rew / 10.0,
            1.0 if done else 0.0,
            self._state_index.get(nxt, 0) / denom,
        ])


BUILTIN_ENVS = ("tictactoe", "nim", "grid_maze", "lights_out", "sliding_puzzle")


def make_env(kind_or_spec: str | dict[str, Any] | BaseGameEnv, config: dict[str, Any] | None = None) -> BaseGameEnv:
    """Instantiate a built-in verifiable environment or declarative custom puzzle spec."""
    if isinstance(kind_or_spec, BaseGameEnv):
        return kind_or_spec
    if isinstance(kind_or_spec, dict):
        if kind_or_spec.get("kind") == "grid":
            env = GridMazeEnv(
                rows=kind_or_spec.get("rows"),
                max_steps=int(kind_or_spec.get("max_steps", 24)),
            )
            if isinstance(kind_or_spec.get("name"), str) and kind_or_spec["name"].strip():
                env.name = kind_or_spec["name"].strip()[:64]
            return env
        return CustomSpecEnv(kind_or_spec)
    cfg = dict(config or {})
    kind = str(kind_or_spec or "").strip().lower()
    if kind == "tictactoe":
        return TicTacToeEnv(opponent_skill=float(cfg.get("opponent_skill", 0.45)))
    if kind == "nim":
        raw_heaps = cfg.get("heaps", (1, 3, 5))
        return NimEnv(heaps=tuple(raw_heaps), opponent_skill=float(cfg.get("opponent_skill", 0.35)))
    if kind == "grid_maze":
        return GridMazeEnv(rows=cfg.get("rows"), max_steps=int(cfg.get("max_steps", 24)))
    if kind == "lights_out":
        return LightsOutEnv(
            size=int(cfg.get("size", 3)),
            scramble_moves=int(cfg.get("scramble_moves", 3)),
            max_steps=int(cfg.get("max_steps", 8)),
        )
    if kind == "sliding_puzzle":
        return SlidingPuzzleEnv(
            size=int(cfg.get("size", 3)),
            scramble_moves=int(cfg.get("scramble_moves", 4)),
            max_steps=int(cfg.get("max_steps", 12)),
        )
    raise ValueError(f"unsupported game/puzzle kind {kind_or_spec!r}; built-in: {BUILTIN_ENVS}")


# ---------------------------------------------------------------------------
# 2. Fast Online Learners (Tabular UCB+TD(lambda), Woodbury RLS, Softmax PG)
# ---------------------------------------------------------------------------

class FastTabularUCBQLearner:
    """Online Q-learning + UCB-1 exploration bonus + replacing TD(lambda) traces."""

    name = "tabular_ucb_q"

    def __init__(
        self,
        *,
        alpha: float = 0.35,
        gamma: float = 0.95,
        lam: float = 0.65,
        ucb_c: float = 0.75,
        epsilon_start: float = 0.25,
        epsilon_end: float = 0.02,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.ucb_c = float(ucb_c)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.q: dict[Any, dict[Any, float]] = {}
        self.visits: dict[Any, dict[Any, int]] = {}
        self.state_visits: dict[Any, int] = {}
        self._trace: dict[tuple[Any, Any], float] = {}

    def start_episode(self) -> None:
        self._trace.clear()

    def select_action(
        self,
        env: BaseGameEnv,
        state: Any,
        rng: random.Random,
        *,
        greedy: bool = False,
        progress: float = 0.0,
    ) -> Any:
        actions = env.legal_actions(state)
        if not actions:
            raise ValueError("no legal actions")
        q_row = self.q.get(state) or {}
        if greedy:
            best_val = max(q_row.get(a, 0.0) for a in actions)
            tied = [a for a in actions if q_row.get(a, 0.0) >= best_val - 1e-12]
            return tied[0] if len(tied) == 1 else rng.choice(tied)
        eps = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * max(0.0, min(1.0, progress))
        if rng.random() < eps:
            return rng.choice(actions)
        n_s = self.state_visits.get(state, 0) + 1
        v_row = self.visits.get(state) or {}
        log_ns = math.log(n_s + 1.0)
        ucb_scale = self.ucb_c * max(0.05, 1.0 - 0.9 * max(0.0, min(1.0, progress)))
        best_a = actions[0]
        best_score = -1e18
        for a in actions:
            n_sa = v_row.get(a, 0)
            bonus = ucb_scale * math.sqrt(log_ns / (n_sa + 1.0)) if n_sa > 0 else ucb_scale * 1.5
            score = q_row.get(a, 0.0) + bonus
            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    def update(
        self,
        env: BaseGameEnv,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        if state not in self.q and len(self.q) >= MAX_Q_STATES:
            return
        q_row = self.q.setdefault(state, {})
        v_row = self.visits.setdefault(state, {})
        self.state_visits[state] = self.state_visits.get(state, 0) + 1
        v_row[action] = v_row.get(action, 0) + 1
        q_sa = q_row.get(action, 0.0)
        if done:
            target = reward
        else:
            next_acts = env.legal_actions(next_state)
            next_q = self.q.get(next_state) or {}
            max_next = max((next_q.get(a, 0.0) for a in next_acts), default=0.0)
            target = reward + self.gamma * max_next
        td_err = target - q_sa
        self._trace[(state, action)] = 1.0
        decay = self.gamma * self.lam
        dead: list[tuple[Any, Any]] = []
        for (st, act), e_val in self._trace.items():
            row = self.q.setdefault(st, {})
            n_vis = self.visits.get(st, {}).get(act, 1)
            lr = max(0.05, self.alpha / (1.0 + 0.02 * n_vis))
            row[act] = row.get(act, 0.0) + lr * td_err * e_val
            new_e = e_val * decay
            if new_e < 1e-3:
                dead.append((st, act))
            else:
                self._trace[(st, act)] = new_e
        for key in dead:
            self._trace.pop(key, None)

    def export_policy(self, env: BaseGameEnv, max_states: int = 256) -> dict[str, Any]:
        top_states = sorted(self.state_visits.items(), key=lambda kv: (-kv[1], str(kv[0])))[:max_states]
        table: dict[str, Any] = {}
        for st, _cnt in top_states:
            q_row = self.q.get(st) or {}
            if not q_row:
                continue
            best_a = max(q_row, key=lambda a: (q_row[a], str(a)))
            table[env.state_label(st)] = {"action": best_a, "q": round(float(q_row[best_a]), 4)}
        return {"learner": self.name, "states_learned": len(self.q), "policy": table}


class WoodburyFastLinearLearner:
    """Rank-1 Sherman-Morrison-Woodbury RLS + LinUCB online linear value learner."""

    name = "woodbury_rls"

    def __init__(
        self,
        *,
        gamma: float = 0.92,
        forgetting: float = 0.995,
        ridge: float = 1.0,
        ucb_beta: float = 0.35,
    ) -> None:
        self.gamma = float(gamma)
        self.forgetting = max(0.90, min(1.0, float(forgetting)))
        self.ridge = max(1e-3, float(ridge))
        self.ucb_beta = max(0.0, float(ucb_beta))
        self.dim: int = 0
        self.w: list[float] = []
        self.p_inv: list[list[float]] = []
        self.updates: int = 0

    def _ensure_dim(self, dim: int) -> None:
        if self.dim == dim:
            return
        self.dim = max(1, min(dim, MAX_FEATURE_DIM))
        self.w = [0.0] * self.dim
        scale = 1.0 / self.ridge
        self.p_inv = [[scale if i == j else 0.0 for j in range(self.dim)] for i in range(self.dim)]

    def start_episode(self) -> None:
        pass

    def _dot(self, a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def _matvec(self, x: list[float]) -> list[float]:
        return [sum(row[j] * x[j] for j in range(self.dim)) for row in self.p_inv]

    def select_action(
        self,
        env: BaseGameEnv,
        state: Any,
        rng: random.Random,
        *,
        greedy: bool = False,
        progress: float = 0.0,
    ) -> Any:
        actions = env.legal_actions(state)
        if not actions:
            raise ValueError("no legal actions")
        feats = [env.featurize(state, a) for a in actions]
        self._ensure_dim(len(feats[0]))
        beta = 0.0 if greedy else self.ucb_beta * max(0.15, 1.0 - 0.85 * progress)
        best_score = -1e18
        tied: list[Any] = []
        for a, phi in zip(actions, feats):
            phi = phi[:self.dim]
            pred = self._dot(self.w, phi)
            if beta > 0.0:
                p_phi = self._matvec(phi)
                var = max(0.0, self._dot(phi, p_phi))
                score = pred + beta * math.sqrt(var)
            else:
                score = pred
            if score > best_score + 1e-12:
                best_score = score
                tied = [a]
            elif abs(score - best_score) <= 1e-12:
                tied.append(a)
        return tied[0] if len(tied) == 1 else rng.choice(tied)

    def update(
        self,
        env: BaseGameEnv,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        phi = env.featurize(state, action)
        self._ensure_dim(len(phi))
        phi = phi[:self.dim]
        if done:
            target = reward
        else:
            next_acts = env.legal_actions(next_state)
            max_next = max(
                (self._dot(self.w, env.featurize(next_state, a)[:self.dim]) for a in next_acts),
                default=0.0,
            )
            target = reward + self.gamma * max_next

        # Rank-1 Sherman-Morrison-Woodbury update:
        #   k = (P @ phi) / (lam + phi^T P phi)
        #   w <- w + k * (target - w^T phi)
        #   P <- (P - k @ (phi^T P)) / lam
        p_phi = self._matvec(phi)
        denom = self.forgetting + self._dot(phi, p_phi)
        if denom < 1e-9 or not math.isfinite(denom):
            return
        k = [v / denom for v in p_phi]
        err = max(-20.0, min(20.0, target - self._dot(self.w, phi)))
        for i in range(self.dim):
            self.w[i] = max(-50.0, min(50.0, self.w[i] + k[i] * err))
        inv_lam = 1.0 / self.forgetting
        for i in range(self.dim):
            ki = k[i]
            row = self.p_inv[i]
            for j in range(self.dim):
                row[j] = (row[j] - ki * p_phi[j]) * inv_lam
        # Symmetrize & keep diagonal bounded for numerical stability
        for i in range(self.dim):
            self.p_inv[i][i] = max(1e-6, min(1e4, self.p_inv[i][i]))
            for j in range(i + 1, self.dim):
                avg = 0.5 * (self.p_inv[i][j] + self.p_inv[j][i])
                self.p_inv[i][j] = avg
                self.p_inv[j][i] = avg
        self.updates += 1

    def export_policy(self, env: BaseGameEnv, max_states: int = 256) -> dict[str, Any]:
        _ = (env, max_states)
        return {
            "learner": self.name,
            "feature_dim": self.dim,
            "updates": self.updates,
            "weights": [round(float(x), 6) for x in self.w],
        }


class FastSoftmaxPolicyLearner:
    """Online baseline-subtracted REINFORCE softmax policy-gradient learner."""

    name = "softmax_pg"

    def __init__(self, *, lr: float = 0.25, gamma: float = 0.95) -> None:
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.prefs: dict[Any, dict[Any, float]] = {}
        self._baseline: float = 0.0
        self._episodes_seen: int = 0
        self._trajectory: list[tuple[Any, Any, list[Any], float]] = []

    def start_episode(self) -> None:
        self._trajectory.clear()

    def _probs(self, state: Any, actions: list[Any]) -> list[float]:
        row = self.prefs.get(state) or {}
        logits = [max(-20.0, min(20.0, row.get(a, 0.0))) for a in actions]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps) or 1.0
        return [e / z for e in exps]

    def select_action(
        self,
        env: BaseGameEnv,
        state: Any,
        rng: random.Random,
        *,
        greedy: bool = False,
        progress: float = 0.0,
    ) -> Any:
        _ = progress
        actions = env.legal_actions(state)
        if not actions:
            raise ValueError("no legal actions")
        probs = self._probs(state, actions)
        if greedy:
            best_i = max(range(len(actions)), key=lambda i: probs[i])
            return actions[best_i]
        u = rng.random()
        acc = 0.0
        for act, p in zip(actions, probs):
            acc += p
            if u <= acc:
                return act
        return actions[-1]

    def update(
        self,
        env: BaseGameEnv,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        _ = next_state
        actions = env.legal_actions(state)
        self._trajectory.append((state, action, actions, reward))
        if done:
            self.finish_episode()

    def finish_episode(self) -> None:
        if not self._trajectory:
            return
        g = 0.0
        returns: list[float] = []
        for _s, _a, _acts, r in reversed(self._trajectory):
            g = r + self.gamma * g
            returns.append(g)
        returns.reverse()
        ep_ret = returns[0]
        self._episodes_seen += 1
        self._baseline += (ep_ret - self._baseline) / min(50, self._episodes_seen)
        for (state, chosen, actions, _r), ret in zip(self._trajectory, returns):
            if state not in self.prefs and len(self.prefs) >= MAX_Q_STATES:
                continue
            adv = max(-5.0, min(5.0, ret - self._baseline))
            probs = self._probs(state, actions)
            row = self.prefs.setdefault(state, {})
            for act, p in zip(actions, probs):
                grad = (1.0 - p) if act == chosen else (-p)
                row[act] = max(-20.0, min(20.0, row.get(act, 0.0) + self.lr * adv * grad))
        self._trajectory.clear()

    def export_policy(self, env: BaseGameEnv, max_states: int = 256) -> dict[str, Any]:
        table: dict[str, Any] = {}
        for st in list(self.prefs)[:max_states]:
            row = self.prefs[st]
            if not row:
                continue
            best_a = max(row, key=lambda a: (row[a], str(a)))
            table[env.state_label(st)] = {"action": best_a, "pref": round(float(row[best_a]), 4)}
        return {"learner": self.name, "states_learned": len(self.prefs), "policy": table}


def _make_learner(learner_kind: str, env: BaseGameEnv) -> Any:
    kind = str(learner_kind or "auto").strip().lower()
    if kind == "auto":
        kind = "woodbury_rls" if isinstance(env, (SlidingPuzzleEnv, TicTacToeEnv)) else "tabular_ucb_q"
    if kind == "tabular_ucb_q":
        return FastTabularUCBQLearner()
    if kind == "woodbury_rls":
        return WoodburyFastLinearLearner()
    if kind == "softmax_pg":
        return FastSoftmaxPolicyLearner()
    raise ValueError(f"unsupported learner {learner_kind!r}; allowed: auto, tabular_ucb_q, woodbury_rls, softmax_pg")


# ---------------------------------------------------------------------------
# 3. On-the-Fly Training Loop & Learning Curve Receipts
# ---------------------------------------------------------------------------

def _evaluate_policy(
    env: BaseGameEnv,
    learner: Any | None,
    *,
    episodes: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    wins = 0
    total_reward = 0.0
    total_steps = 0
    for _ in range(episodes):
        state = env.reset(rng)
        ep_rew = 0.0
        won = False
        steps = 0
        for _step in range(env.max_steps):
            actions = env.legal_actions(state)
            if not actions:
                break
            if learner is None:
                action = rng.choice(actions)
            else:
                action = learner.select_action(env, state, rng, greedy=True, progress=1.0)
            state, rew, done, info = env.step(state, action, rng)
            ep_rew += rew
            steps += 1
            if done:
                won = bool(info.get("won"))
                break
        wins += 1 if won else 0
        total_reward += ep_rew
        total_steps += steps
    n = max(1, episodes)
    return {
        "episodes": episodes,
        "wins": wins,
        "win_rate": round(wins / n, 6),
        "mean_reward": round(total_reward / n, 6),
        "mean_steps": round(total_steps / n, 4),
    }


def train_on_the_fly(
    env_or_kind: str | dict[str, Any] | BaseGameEnv,
    *,
    learner: str = "auto",
    episodes: int = 300,
    eval_episodes: int = 40,
    seed: int = 0,
    config: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    game_id: str | None = None,
) -> dict[str, Any]:
    """Learn a game or puzzle on the fly and emit a SHA-256 learning-curve receipt."""
    if type(episodes) is bool or not isinstance(episodes, int) or not (MIN_EPISODES <= episodes <= MAX_EPISODES):
        raise ValueError(f"episodes must be an integer in [{MIN_EPISODES}, {MAX_EPISODES}]")
    if type(eval_episodes) is bool or not isinstance(eval_episodes, int) or not (MIN_EVAL_EPISODES <= eval_episodes <= MAX_EVAL_EPISODES):
        raise ValueError(f"eval_episodes must be an integer in [{MIN_EVAL_EPISODES}, {MAX_EVAL_EPISODES}]")
    if type(seed) is bool or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    started = time.perf_counter()
    env = make_env(env_or_kind, config=config)
    engine = _make_learner(learner, env)

    eval_seed = (seed + 100_003) & 0xFFFFFFFF
    baseline = _evaluate_policy(env, None, episodes=eval_episodes, seed=eval_seed)

    train_rng = random.Random(seed)
    outcomes: list[tuple[int, float, int]] = []
    for ep in range(episodes):
        engine.start_episode()
        state = env.reset(train_rng)
        ep_rew = 0.0
        won = False
        steps = 0
        progress = ep / max(1.0, float(episodes - 1))
        for _step in range(env.max_steps):
            actions = env.legal_actions(state)
            if not actions:
                break
            action = engine.select_action(env, state, train_rng, greedy=False, progress=progress)
            nxt, rew, done, info = env.step(state, action, train_rng)
            engine.update(env, state, action, rew, nxt, done)
            state = nxt
            ep_rew += rew
            steps += 1
            if done:
                won = bool(info.get("won"))
                break
        if hasattr(engine, "finish_episode"):
            engine.finish_episode()
        outcomes.append((1 if won else 0, ep_rew, steps))

    eval_after = _evaluate_policy(env, engine, episodes=eval_episodes, seed=eval_seed)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    window = max(2, episodes // 5)
    early_slice = outcomes[:window]
    late_slice = outcomes[-window:]
    early_win = round(sum(x[0] for x in early_slice) / len(early_slice), 6)
    late_win = round(sum(x[0] for x in late_slice) / len(late_slice), 6)
    early_steps = round(sum(x[2] for x in early_slice) / len(early_slice), 4)
    late_steps = round(sum(x[2] for x in late_slice) / len(late_slice), 4)

    # Compact 10-checkpoint learning curve
    n_buckets = min(10, episodes)
    curve: list[dict[str, Any]] = []
    for b in range(n_buckets):
        lo = (b * episodes) // n_buckets
        hi = ((b + 1) * episodes) // n_buckets
        chunk = outcomes[lo:hi]
        if not chunk:
            continue
        curve.append({
            "episode_start": lo + 1,
            "episode_end": hi,
            "win_rate": round(sum(x[0] for x in chunk) / len(chunk), 4),
            "mean_reward": round(sum(x[1] for x in chunk) / len(chunk), 4),
            "mean_steps": round(sum(x[2] for x in chunk) / len(chunk), 3),
        })

    imp_early = round(late_win - early_win, 6)
    imp_base = round(eval_after["win_rate"] - baseline["win_rate"], 6)
    verified_improvement = bool(
        eval_after["win_rate"] > baseline["win_rate"]
        and eval_after["win_rate"] >= early_win
    )
    policy_export = engine.export_policy(env)

    receipt_body = {
        "schema": RECEIPT_SCHEMA,
        "version": VERSION,
        "game": env.name,
        "description": env.description,
        "learner": engine.name,
        "seed": seed,
        "episodes": episodes,
        "eval_episodes": eval_episodes,
        "baseline_random": baseline,
        "eval_learned": eval_after,
        "early_win_rate": early_win,
        "late_win_rate": late_win,
        "early_mean_steps": early_steps,
        "late_mean_steps": late_steps,
        "improvement_vs_early": imp_early,
        "improvement_vs_baseline": imp_base,
        "verified_improvement": verified_improvement,
        "curve": curve,
        "native_weights_changed": False,
    }
    receipt_sha = _sha256_canonical(receipt_body)
    receipt: dict[str, Any] = {
        **receipt_body,
        "elapsed_ms": elapsed_ms,
        "receipt_sha256": receipt_sha,
        "policy_summary": {
            k: v for k, v in policy_export.items() if k != "policy"
        },
        "policy": policy_export,
    }

    if state_dir is not None:
        raw_gid = game_id or f"{env.name}-{engine.name}"
        slug = re.sub(r"[^a-z0-9_-]+", "-", str(raw_gid).strip().lower()).strip("-_")[:48]
        if not slug or not _SAFE_ID_RE.fullmatch(slug):
            raise ValueError(f"invalid game_id {raw_gid!r}")
        base = Path(state_dir)
        out_dir = base / "fast-games" / slug
        _atomic_write_json(out_dir / "receipt.json", {k: v for k, v in receipt.items() if k != "policy"})
        _atomic_write_json(out_dir / "policy.json", policy_export)
        receipt["saved_dir"] = str(out_dir)
        try:
            from .audit import append_audit
            append_audit(base, "fast_game_learned", {
                "game": env.name,
                "learner": engine.name,
                "episodes": episodes,
                "baseline_win_rate": baseline["win_rate"],
                "eval_win_rate": eval_after["win_rate"],
                "verified_improvement": verified_improvement,
                "receipt_sha256": receipt_sha[:16],
            })
        except (ImportError, OSError, TypeError, ValueError):
            pass

    return receipt


# ---------------------------------------------------------------------------
# 4. Strictly Sandboxed HTML5 <canvas> Mini-Game Validator & Window Payload
# ---------------------------------------------------------------------------

_FORBIDDEN_TAGS = frozenset({
    "link", "iframe", "frame", "frameset", "object", "embed",
    "applet", "base", "form", "portal", "fencedframe", "audio",
    "video", "source", "track", "foreignobject",
})

_URL_ATTRS = frozenset({
    "href", "src", "action", "formaction", "poster", "data",
    "srcset", "xlink:href", "ping", "manifest", "background",
    "codebase", "cite", "longdesc",
})

_SAFE_DATA_IMG_RE = re.compile(r"^data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=\s]+$", re.I)

_FORBIDDEN_CSS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("css_import", re.compile(r"@\s*import\b", re.I)),
    ("css_url", re.compile(r"\burl\s*\(", re.I)),
    ("css_expression", re.compile(r"\bexpression\s*\(", re.I)),
    ("css_behavior", re.compile(r"\b(?:behavior|-moz-binding)\s*:", re.I)),
    ("css_external_url", re.compile(r"(?:https?|wss?|ftp|file)://", re.I)),
)

_FORBIDDEN_JS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("js_fetch", re.compile(r"\bfetch\s*\(", re.I)),
    ("js_xhr", re.compile(r"\bXMLHttpRequest\b")),
    ("js_websocket", re.compile(r"\bWebSocket\b")),
    ("js_eventsource", re.compile(r"\bEventSource\b")),
    ("js_sendbeacon", re.compile(r"\bsendBeacon\b")),
    ("js_importscripts", re.compile(r"\bimportScripts\b")),
    ("js_dynamic_import", re.compile(r"\bimport\s*\(")),
    ("js_rtc", re.compile(r"\bRTCPeerConnection\b")),
    ("js_window_open", re.compile(r"\bwindow\s*\.\s*open\b|\bopen\s*\(\s*['\"]https?:", re.I)),
    ("js_parent_top_access", re.compile(r"\b(?:window|self|globalThis)\s*\.\s*(?:parent|top|opener|frameElement)\b|\b(?:parent|top)\s*\.\s*(?:postMessage|location|document|window|eval)\b|\bframeElement\b")),
    ("js_postmessage", re.compile(r"\bpostMessage\s*\(")),
    ("js_location", re.compile(r"\b(?:window|document|self)\s*\.\s*location\b|\blocation\s*(?:\.\s*(?:href|assign|replace)|=)")),
    ("js_cookie_domain", re.compile(r"\bdocument\s*\.\s*(?:cookie|domain|write|writeln)\b")),
    ("js_storage", re.compile(r"\b(?:localStorage|sessionStorage|indexedDB)\b")),
    ("js_eval_function", re.compile(r"\beval\s*\(|\b(?:new\s+)?Function\s*\(|\bconstructor\s*\(")),
    ("js_bracket_sensitive", re.compile(
        r"\[\s*['\"`](?:fetch|eval|Function|constructor|XMLHttpRequest|WebSocket|EventSource|"
        r"sendBeacon|importScripts|parent|top|opener|frameElement|postMessage|location|"
        r"cookie|domain|localStorage|sessionStorage|indexedDB|open|write|writeln)['\"`]\s*\]"
    )),
    ("js_external_url", re.compile(r"(?:https?|wss?|ftp|file)://", re.I)),
    ("js_sandbox_escalation", re.compile(r"allow-same-origin", re.I)),
)


def _decode_js_unicode_escapes(js: str) -> str:
    def _rep_braced(match: re.Match[str]) -> str:
        try:
            cp = int(match.group(1), 16)
            return chr(cp) if 0 < cp <= 0x10FFFF else " "
        except ValueError:
            return " "

    def _rep_4(match: re.Match[str]) -> str:
        try:
            cp = int(match.group(1), 16)
            return chr(cp) if cp > 0 else " "
        except ValueError:
            return " "

    out = re.sub(r"\\u\{([0-9a-fA-F]{1,6})\}", _rep_braced, js)
    return re.sub(r"\\u([0-9a-fA-F]{4})", _rep_4, out)


def _strip_css_obfuscation(css: str) -> str:
    no_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    # Collapse CSS hex/backslash escapes like \75 rl( (CSS spec consumes one trailing space)
    def _unescape(match: re.Match[str]) -> str:
        tok = match.group(1)
        hex_tok = tok.strip()
        if hex_tok and re.fullmatch(r"[0-9a-fA-F]{1,6}", hex_tok):
            try:
                cp = int(hex_tok, 16)
                return chr(cp) if 0 < cp <= 0x10FFFF else ""
            except ValueError:
                return ""
        return tok
    return re.sub(r"\\([0-9a-fA-F]{1,6}\s?|.)", _unescape, no_comments)


def _strip_js_comments(js: str) -> str:
    # Strip block and line comments for secondary scan (keep raw scan too)
    text = re.sub(r"/\*.*?\*/", " ", js, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


class _SandboxedAppAuditor(HTMLParser):
    """Strict zero-trust HTML parser auditing self-contained canvas mini-games."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.violations: list[str] = []
        self.tag_count = 0
        self.depth = 0
        self.max_depth = 0
        self.has_canvas = False
        self.has_svg = False
        self._in_tag: str | None = None
        self._buf: list[str] = []

    def _add(self, code: str) -> None:
        if len(self.violations) < 32 and code not in self.violations:
            self.violations.append(code)

    def _audit_js_text(self, text: str, context: str) -> None:
        decoded = _decode_js_unicode_escapes(text)
        for variant in (text, _strip_js_comments(text), decoded, _strip_js_comments(decoded)):
            for code, pat in _FORBIDDEN_JS_PATTERNS:
                if pat.search(variant):
                    self._add(f"{context}:{code}")

    def _audit_css_text(self, text: str, context: str) -> None:
        cleaned = _strip_css_obfuscation(text)
        for code, pat in _FORBIDDEN_CSS_PATTERNS:
            if pat.search(cleaned):
                self._add(f"{context}:{code}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        self.tag_count += 1
        if self.tag_count > MAX_HTML_TAGS:
            self._add("max_tags_exceeded")
        self.depth += 1
        if self.depth > self.max_depth:
            self.max_depth = self.depth
        if self.max_depth > MAX_HTML_DEPTH:
            self._add("max_depth_exceeded")

        if t == "canvas":
            self.has_canvas = True
        elif t == "svg":
            self.has_svg = True

        if t in _FORBIDDEN_TAGS:
            self._add(f"forbidden_tag:{t}")

        attr_map: dict[str, str] = {}
        for raw_k, raw_v in attrs:
            k = (raw_k or "").strip().lower()
            v = "" if raw_v is None else str(raw_v).strip()
            attr_map[k] = v

            if t == "script":
                if k == "src":
                    self._add("external_script_src")
                elif k == "type" and v and v.lower() not in ("text/javascript", "application/javascript"):
                    self._add(f"disallowed_script_type:{v.lower()[:32]}")

            if k == "sandbox" and "allow-same-origin" in v.lower():
                self._add("forbidden_allow_same_origin")

            if k == "style":
                self._audit_css_text(v, "inline_style")

            if k.startswith("on"):
                self._audit_js_text(v, f"event_{k[:24]}")

            if k in _URL_ATTRS:
                low_v = re.sub(r"[\x00-\x20]+", "", v).lower()
                if not low_v or low_v.startswith("#"):
                    continue
                if t == "img" and k == "src" and _SAFE_DATA_IMG_RE.fullmatch(v):
                    continue
                self._add(f"external_or_unsafe_url_attr:{t}.{k}")

        if t == "meta":
            http_eq = attr_map.get("http-equiv", "").lower()
            if http_eq in ("refresh", "content-security-policy", "set-cookie"):
                self._add(f"disallowed_meta_http_equiv:{http_eq}")

        if t in ("script", "style"):
            self._in_tag = t
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        self.depth = max(0, self.depth - 1)
        if self._in_tag == t:
            body = "".join(self._buf)
            if t == "script":
                self._audit_js_text(body, "script")
            elif t == "style":
                self._audit_css_text(body, "style")
            self._in_tag = None
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_tag is not None:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        if self._in_tag in ("script", "style"):
            body = "".join(self._buf)
            if self._in_tag == "script":
                self._audit_js_text(body, "script")
            else:
                self._audit_css_text(body, "style")
            self._add(f"unclosed_tag:{self._in_tag}")
            self._in_tag = None
            self._buf = []


def _clean_title(title: Any) -> str:
    raw = str(title or "").strip()
    cleaned = re.sub(r"[\x00-\x1f\x7f<>]+", " ", raw).strip()
    cleaned = " ".join(cleaned.split())[:80]
    return cleaned or "HELIX Mini-Game"


def _find_real_head_end(html: str) -> int | None:
    """Find the end index of a real (non-commented) ``<head>`` start tag."""
    pos = 0
    n = len(html)
    while pos < n:
        lt = html.find("<", pos)
        if lt < 0:
            return None
        if html.startswith("<!--", lt):
            end_c = html.find("-->", lt + 4)
            if end_c < 0:
                return None
            pos = end_c + 3
            continue
        m = re.match(r"<head(?:\s[^>]*)?>", html[lt:], re.I)
        if m:
            return lt + m.end()
        pos = lt + 1
    return None


def _inject_strict_csp(html: str, title: str) -> str:
    csp_meta = f'<meta http-equiv="Content-Security-Policy" content="{STRICT_APP_CSP}">'
    head_end = _find_real_head_end(html)
    if head_end is not None:
        return html[:head_end] + "\n  " + csp_meta + html[head_end:]
    escaped_title = _html_lib.escape(title, quote=True)
    return (
        "<!doctype html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        f"  {csp_meta}\n"
        f"  <title>{escaped_title}</title>\n"
        "</head>\n"
        "<body>\n"
        f"{html}\n"
        "</body>\n"
        "</html>\n"
    )


def validate_sandboxed_html_app(
    html: str,
    title: str = "HELIX Mini-Game",
    *,
    width: int = 640,
    height: int = 480,
    allow_svg_only: bool = False,
) -> dict[str, Any]:
    """Validate a self-contained HTML5 ``<canvas>`` game and build a safe Desktop WM payload.

    Enforces:
      - Zero external ``<script src>``, ``<link>``, ``<iframe>``, ``<object>``,
        ``<embed>``, ``<base>``, ``<form>``, or external URLs.
      - Zero network, storage, ``eval``/``Function``, or parent-frame breakout APIs.
      - Strictly ``sandbox="allow-scripts"`` ONLY — NEVER ``allow-same-origin``.
      - Injects a strict defensive ``Content-Security-Policy`` meta tag into ``srcdoc``.
    """
    clean_title = _clean_title(title)
    w = max(240, min(int(width), 1920)) if not isinstance(width, bool) else 640
    h = max(200, min(int(height), 1200)) if not isinstance(height, bool) else 480

    if not isinstance(html, str) or not html.strip():
        return {
            "ok": False, "valid": False, "schema": APP_SCHEMA, "title": clean_title,
            "sandbox": SANDBOX_ATTR, "sandbox_tokens": [SANDBOX_ATTR], "allow_same_origin": False,
            "violations": ["empty_html"], "srcdoc": None,
        }
    if "\x00" in html:
        return {
            "ok": False, "valid": False, "schema": APP_SCHEMA, "title": clean_title,
            "sandbox": SANDBOX_ATTR, "sandbox_tokens": [SANDBOX_ATTR], "allow_same_origin": False,
            "violations": ["nul_byte_present"], "srcdoc": None,
        }
    raw_bytes = html.encode("utf-8")
    if len(raw_bytes) > MAX_HTML_BYTES:
        return {
            "ok": False, "valid": False, "schema": APP_SCHEMA, "title": clean_title,
            "sandbox": SANDBOX_ATTR, "sandbox_tokens": [SANDBOX_ATTR], "allow_same_origin": False,
            "violations": [f"html_exceeds_max_bytes:{len(raw_bytes)}>{MAX_HTML_BYTES}"],
            "srcdoc": None,
        }

    auditor = _SandboxedAppAuditor()
    try:
        auditor.feed(html)
        auditor.close()
    except Exception as exc:  # noqa: BLE001
        auditor.violations.append(f"html_parse_error:{type(exc).__name__}")

    if "allow-same-origin" in html.lower():
        if "forbidden_allow_same_origin" not in auditor.violations:
            auditor.violations.append("forbidden_allow_same_origin")

    if not auditor.has_canvas and not (allow_svg_only and auditor.has_svg):
        auditor.violations.append("missing_canvas_element")

    if auditor.violations:
        return {
            "ok": False,
            "valid": False,
            "schema": APP_SCHEMA,
            "title": clean_title,
            "sandbox": SANDBOX_ATTR,
            "sandbox_tokens": [SANDBOX_ATTR],
            "allow_same_origin": False,
            "csp": STRICT_APP_CSP,
            "has_canvas": auditor.has_canvas,
            "violations": auditor.violations,
            "srcdoc": None,
        }

    hardened = _inject_strict_csp(html, clean_title)
    hardened_bytes = hardened.encode("utf-8")
    digest = hashlib.sha256(hardened_bytes).hexdigest()
    return {
        "ok": True,
        "valid": True,
        "schema": APP_SCHEMA,
        "title": clean_title,
        "sandbox": SANDBOX_ATTR,
        "sandbox_tokens": [SANDBOX_ATTR],
        "allow_same_origin": False,
        "csp": STRICT_APP_CSP,
        "srcdoc": hardened,
        "sha256": digest,
        "bytes": len(hardened_bytes),
        "has_canvas": auditor.has_canvas,
        "window": {
            "title": clean_title,
            "width": w,
            "height": h,
            "resizable": True,
            "kind": "sandboxed_game",
            "sandbox": SANDBOX_ATTR,
        },
        "violations": [],
    }


# ---------------------------------------------------------------------------
# 5. Built-in Self-Contained Playable HTML5 <canvas> Mini-Games
# ---------------------------------------------------------------------------

def _safe_json_for_script(obj: Any) -> str:
    # Escape </script> breakout sequences safely inside inline JSON literals
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def _snake_html(title: str) -> str:
    esc = _html_lib.escape(title, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #0b1020; color: #e2e8f0; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; gap: 10px; }}
    .hud {{ display: flex; gap: 16px; align-items: center; font-size: 14px; }}
    button {{ background: #1e293b; color: #38bdf8; border: 1px solid #334155; border-radius: 6px; padding: 5px 12px; cursor: pointer; }}
    canvas {{ background: #0f172a; border: 2px solid #38bdf8; border-radius: 10px; display: block; }}
  </style>
</head>
<body>
  <div class="hud"><strong>{esc}</strong><span id="sc">Score: 0</span><button id="rst">Restart</button></div>
  <canvas id="c" width="400" height="400"></canvas>
  <script>
    const cv = document.getElementById('c'), ctx = cv.getContext('2d'), sc = document.getElementById('sc');
    const N = 20, S = cv.width / N;
    let snake, dir, food, score, alive;
    function spawnFood() {{
      let f;
      do {{ f = [Math.floor(Math.random() * N), Math.floor(Math.random() * N)]; }}
      while (snake.some(p => p[0] === f[0] && p[1] === f[1]));
      return f;
    }}
    function reset() {{
      snake = [[10, 10], [9, 10], [8, 10]]; dir = [1, 0]; score = 0; alive = true;
      food = spawnFood(); sc.textContent = 'Score: 0';
    }}
    function tick() {{
      if (!alive) return;
      const head = [snake[0][0] + dir[0], snake[0][1] + dir[1]];
      if (head[0] < 0 || head[0] >= N || head[1] < 0 || head[1] >= N || snake.some(p => p[0] === head[0] && p[1] === head[1])) {{
        alive = false; sc.textContent = 'Game Over — Score: ' + score; return;
      }}
      snake.unshift(head);
      if (head[0] === food[0] && head[1] === food[1]) {{
        score += 1; sc.textContent = 'Score: ' + score; food = spawnFood();
      }} else {{ snake.pop(); }}
      ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.fillStyle = '#f43f5e'; ctx.fillRect(food[0] * S + 2, food[1] * S + 2, S - 4, S - 4);
      snake.forEach((p, i) => {{
        ctx.fillStyle = i === 0 ? '#38bdf8' : '#22d3ee';
        ctx.fillRect(p[0] * S + 1, p[1] * S + 1, S - 2, S - 2);
      }});
    }}
    document.addEventListener('keydown', e => {{
      const k = e.key.toLowerCase();
      if ((k === 'arrowup' || k === 'w') && dir[1] !== 1) dir = [0, -1];
      else if ((k === 'arrowdown' || k === 's') && dir[1] !== -1) dir = [0, 1];
      else if ((k === 'arrowleft' || k === 'a') && dir[0] !== 1) dir = [-1, 0];
      else if ((k === 'arrowright' || k === 'd') && dir[0] !== -1) dir = [1, 0];
    }});
    document.getElementById('rst').addEventListener('click', reset);
    reset(); setInterval(tick, 120);
  </script>
</body>
</html>
"""


def _lights_out_html(title: str) -> str:
    esc = _html_lib.escape(title, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #0f172a; color: #f8fafc; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; gap: 12px; }}
    .hud {{ display: flex; gap: 14px; align-items: center; font-size: 14px; }}
    button {{ background: #1e293b; color: #facc15; border: 1px solid #334155; border-radius: 6px; padding: 5px 12px; cursor: pointer; }}
    canvas {{ background: #020617; border: 2px solid #facc15; border-radius: 10px; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="hud"><strong>{esc}</strong><span id="mv">Moves: 0</span><button id="rst">New Puzzle</button></div>
  <canvas id="c" width="330" height="330"></canvas>
  <script>
    const cv = document.getElementById('c'), ctx = cv.getContext('2d'), mv = document.getElementById('mv');
    const N = 3, S = cv.width / N;
    let grid, moves;
    function toggle(r, c) {{
      [[0,0],[-1,0],[1,0],[0,-1],[0,1]].forEach(([dr, dc]) => {{
        const nr = r + dr, nc = c + dc;
        if (nr >= 0 && nr < N && nc >= 0 && nc < N) grid[nr][nc] ^= 1;
      }});
    }}
    function draw() {{
      ctx.fillStyle = '#020617'; ctx.fillRect(0, 0, cv.width, cv.height);
      let lit = 0;
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {{
        lit += grid[r][c];
        ctx.fillStyle = grid[r][c] ? '#facc15' : '#1e293b';
        ctx.fillRect(c * S + 8, r * S + 8, S - 16, S - 16);
      }}
      mv.textContent = lit === 0 ? ('Solved in ' + moves + ' moves!') : ('Moves: ' + moves);
    }}
    function reset() {{
      grid = [[0,0,0],[0,0,0],[0,0,0]]; moves = 0;
      for (let i = 0; i < 4; i++) toggle(Math.floor(Math.random()*N), Math.floor(Math.random()*N));
      if (grid.flat().every(v => v === 0)) toggle(1, 1);
      draw();
    }}
    cv.addEventListener('click', e => {{
      const rect = cv.getBoundingClientRect();
      const c = Math.floor((e.clientX - rect.left) / (rect.width / N));
      const r = Math.floor((e.clientY - rect.top) / (rect.height / N));
      if (r >= 0 && r < N && c >= 0 && c < N) {{ toggle(r, c); moves += 1; draw(); }}
    }});
    document.getElementById('rst').addEventListener('click', reset);
    reset();
  </script>
</body>
</html>
"""


def _tictactoe_html(title: str, policy_map: dict[str, Any] | None) -> str:
    esc = _html_lib.escape(title, quote=True)
    pol_json = _safe_json_for_script(policy_map or {})
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #090d16; color: #f1f5f9; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; gap: 12px; }}
    .hud {{ display: flex; gap: 14px; align-items: center; font-size: 14px; }}
    button {{ background: #1e293b; color: #34d399; border: 1px solid #334155; border-radius: 6px; padding: 5px 12px; cursor: pointer; }}
    canvas {{ background: #0f172a; border: 2px solid #34d399; border-radius: 10px; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="hud"><strong>{esc}</strong><span id="st">Your turn (O)</span><button id="rst">New Game</button></div>
  <canvas id="c" width="330" height="330"></canvas>
  <script>
    const cv = document.getElementById('c'), ctx = cv.getContext('2d'), st = document.getElementById('st');
    const LEARNED = {pol_json};
    const LINES = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
    let board, over;
    function winner(b) {{
      for (const [a,d,e] of LINES) {{ const s = b[a]+b[d]+b[e]; if (s === 3) return 1; if (s === -3) return -1; }}
      return 0;
    }}
    function keyOf(b) {{ return b.map(v => v === 1 ? 'X' : (v === -1 ? 'O' : '.')).join(''); }}
    function aiMove() {{
      const emp = board.map((v,i) => v === 0 ? i : -1).filter(i => i >= 0);
      if (!emp.length) return;
      const entry = LEARNED[keyOf(board)];
      if (entry && typeof entry.action === 'number' && board[entry.action] === 0) {{ board[entry.action] = 1; return; }}
      for (const i of emp) {{ board[i] = 1; if (winner(board) === 1) return; board[i] = 0; }}
      for (const i of emp) {{ board[i] = -1; if (winner(board) === -1) {{ board[i] = 1; return; }} board[i] = 0; }}
      board[emp.includes(4) ? 4 : emp[0]] = 1;
    }}
    function draw() {{
      ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.strokeStyle = '#334155'; ctx.lineWidth = 3;
      for (let i = 1; i < 3; i++) {{
        ctx.beginPath(); ctx.moveTo(i*110, 10); ctx.lineTo(i*110, 320); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(10, i*110); ctx.lineTo(320, i*110); ctx.stroke();
      }}
      ctx.font = 'bold 58px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let i = 0; i < 9; i++) {{
        if (!board[i]) continue;
        ctx.fillStyle = board[i] === 1 ? '#38bdf8' : '#34d399';
        ctx.fillText(board[i] === 1 ? 'X' : 'O', (i%3)*110 + 55, Math.floor(i/3)*110 + 58);
      }}
    }}
    function reset() {{ board = [0,0,0,0,0,0,0,0,0]; over = false; aiMove(); st.textContent = 'Your turn (O)'; draw(); }}
    cv.addEventListener('click', e => {{
      if (over) return;
      const rect = cv.getBoundingClientRect();
      const idx = Math.floor((e.clientY - rect.top) / (rect.height / 3)) * 3 + Math.floor((e.clientX - rect.left) / (rect.width / 3));
      if (idx < 0 || idx > 8 || board[idx] !== 0) return;
      board[idx] = -1;
      if (winner(board) === -1) {{ over = true; st.textContent = 'You win!'; draw(); return; }}
      if (!board.includes(0)) {{ over = true; st.textContent = 'Draw!'; draw(); return; }}
      aiMove();
      if (winner(board) === 1) {{ over = true; st.textContent = 'HELIX AI wins!'; }}
      else if (!board.includes(0)) {{ over = true; st.textContent = 'Draw!'; }}
      draw();
    }});
    document.getElementById('rst').addEventListener('click', reset);
    reset();
  </script>
</body>
</html>
"""


def _maze_html(title: str, rows: tuple[str, ...], policy_map: dict[str, Any] | None) -> str:
    esc = _html_lib.escape(title, quote=True)
    rows_json = _safe_json_for_script(list(rows))
    pol_json = _safe_json_for_script(policy_map or {})
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{esc}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #090d16; color: #e2e8f0; font-family: system-ui, sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; gap: 10px; }}
    .hud {{ display: flex; gap: 12px; align-items: center; font-size: 14px; }}
    button {{ background: #1e293b; color: #a78bfa; border: 1px solid #334155; border-radius: 6px; padding: 5px 12px; cursor: pointer; }}
    canvas {{ background: #0f172a; border: 2px solid #a78bfa; border-radius: 10px; }}
  </style>
</head>
<body>
  <div class="hud"><strong>{esc}</strong><span id="st">Use Arrows / WASD</span><button id="step">AI Step</button><button id="rst">Reset</button></div>
  <canvas id="c" width="350" height="350"></canvas>
  <script>
    const cv = document.getElementById('c'), ctx = cv.getContext('2d'), st = document.getElementById('st');
    const ROWS = {rows_json}, LEARNED = {pol_json};
    const H = ROWS.length, W = ROWS[0].length, S = Math.floor(Math.min(cv.width / W, cv.height / H));
    const DIRS = {{ U: [-1,0], D: [1,0], L: [0,-1], R: [0,1] }};
    let pos, start, done;
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (ROWS[r][c] === 'S') start = [r, c];
    function draw() {{
      ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, cv.width, cv.height);
      for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {{
        const ch = ROWS[r][c];
        ctx.fillStyle = ch === '#' ? '#334155' : (ch === 'G' ? '#10b981' : (ch === 'X' ? '#ef4444' : '#1e293b'));
        ctx.fillRect(c * S + 2, r * S + 2, S - 4, S - 4);
      }}
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath(); ctx.arc(pos[1]*S + S/2, pos[0]*S + S/2, S*0.32, 0, Math.PI*2); ctx.fill();
    }}
    function move(d) {{
      if (done || !DIRS[d]) return;
      const nr = pos[0] + DIRS[d][0], nc = pos[1] + DIRS[d][1];
      if (nr < 0 || nr >= H || nc < 0 || nc >= W || ROWS[nr][nc] === '#') return;
      pos = [nr, nc];
      if (ROWS[nr][nc] === 'G') {{ done = true; st.textContent = 'Goal Reached!'; }}
      else if (ROWS[nr][nc] === 'X') {{ done = true; st.textContent = 'Hit Trap!'; }}
      draw();
    }}
    function reset() {{ pos = [start[0], start[1]]; done = false; st.textContent = 'Use Arrows / WASD'; draw(); }}
    document.addEventListener('keydown', e => {{
      const k = e.key.toLowerCase();
      if (k === 'arrowup' || k === 'w') move('U');
      else if (k === 'arrowdown' || k === 's') move('D');
      else if (k === 'arrowleft' || k === 'a') move('L');
      else if (k === 'arrowright' || k === 'd') move('R');
    }});
    document.getElementById('step').addEventListener('click', () => {{
      const hit = LEARNED['(' + pos[0] + ', ' + pos[1] + ')'];
      if (hit && hit.action) move(hit.action);
    }});
    document.getElementById('rst').addEventListener('click', reset);
    reset();
  </script>
</body>
</html>
"""


BUILTIN_CANVAS_GAMES = ("snake", "tictactoe", "lights_out", "maze")


def build_builtin_canvas_game(
    kind: str,
    *,
    title: str | None = None,
    learned_policy: dict[str, Any] | None = None,
    width: int = 460,
    height: int = 500,
) -> dict[str, Any]:
    """Generate and validate a self-contained HTML5 ``<canvas>`` mini-game payload."""
    k = str(kind or "").strip().lower()
    policy_map = (
        learned_policy.get("policy")
        if isinstance(learned_policy, dict) and isinstance(learned_policy.get("policy"), dict)
        else None
    )
    if k == "snake":
        t = title or "HELIX Neon Snake"
        raw = _snake_html(t)
    elif k == "lights_out":
        t = title or "HELIX Lights-Out"
        raw = _lights_out_html(t)
    elif k == "tictactoe":
        t = title or "HELIX Tic-Tac-Toe"
        raw = _tictactoe_html(t, policy_map)
    elif k == "maze":
        t = title or "HELIX Grid Maze"
        raw = _maze_html(t, GridMazeEnv._DEFAULT_ROWS, policy_map)
    else:
        raise ValueError(f"unsupported built-in canvas game {kind!r}; allowed: {BUILTIN_CANVAS_GAMES}")
    validated = validate_sandboxed_html_app(raw, t, width=width, height=height)
    if not validated["valid"]:
        raise RuntimeError(f"built-in canvas game {k!r} failed self-validation: {validated['violations']}")
    validated["game_kind"] = k
    return validated
