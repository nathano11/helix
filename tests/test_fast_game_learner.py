"""Wave 4 tests: On-the-Fly Fast Game & Puzzle Learner + Sandboxed HTML5 Canvas Validator."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qwen_learning import fast_game_learner as fgl

ROOT = Path(__file__).resolve().parents[1]


def test_1_all_five_builtin_games_learn_on_the_fly_with_verified_receipts() -> None:
    for kind in fgl.BUILTIN_ENVS:
        rec = fgl.train_on_the_fly(kind, learner="auto", episodes=300, eval_episodes=40, seed=42)
        assert rec["schema"] == fgl.RECEIPT_SCHEMA
        assert rec["game"] == kind
        assert rec["native_weights_changed"] is False
        assert rec["verified_improvement"] is True, rec
        assert rec["eval_learned"]["win_rate"] > rec["baseline_random"]["win_rate"], (kind, rec)
        assert rec["eval_learned"]["win_rate"] >= 0.80, (kind, rec["eval_learned"])
        assert len(rec["curve"]) == 10
        assert len(rec["receipt_sha256"]) == 64

    # Determinism: identical seed produces byte-identical receipt_sha256
    r1 = fgl.train_on_the_fly("nim", episodes=120, eval_episodes=20, seed=13)
    r2 = fgl.train_on_the_fly("nim", episodes=120, eval_episodes=20, seed=13)
    assert r1["receipt_sha256"] == r2["receipt_sha256"]
    assert r1["eval_learned"] == r2["eval_learned"]


def test_2_all_three_online_learners_converge_and_woodbury_generalizes() -> None:
    for learner_name in ("tabular_ucb_q", "woodbury_rls", "softmax_pg"):
        rec = fgl.train_on_the_fly("grid_maze", learner=learner_name, episodes=250, eval_episodes=20, seed=7)
        assert rec["learner"] == learner_name
        assert rec["eval_learned"]["win_rate"] == 1.0, (learner_name, rec)
        assert rec["verified_improvement"] is True

    # Woodbury rank-1 RLS generalizes on unseen 3x3 8-puzzle scrambles
    slide = fgl.train_on_the_fly(
        "sliding_puzzle",
        learner="woodbury_rls",
        episodes=200,
        eval_episodes=30,
        seed=99,
        config={"size": 3, "scramble_moves": 4},
    )
    assert slide["eval_learned"]["win_rate"] >= 0.85
    assert slide["eval_learned"]["win_rate"] > slide["baseline_random"]["win_rate"] + 0.5
    assert slide["policy"]["feature_dim"] == 7
    assert slide["policy"]["updates"] > 0


def test_3_custom_declarative_puzzle_and_grid_specs_learn_on_the_fly() -> None:
    # A. Declarative finite-state MDP puzzle (zero eval/exec!)
    mdp_spec = {
        "name": "vault_lock_3step",
        "description": "3-step deterministic combination lock with decoy traps",
        "start": "s0",
        "goals": ["unlocked"],
        "fails": ["alarm"],
        "max_steps": 6,
        "transitions": {
            "s0": {"a": ["alarm", -1.0, True], "b": ["s1", -0.02, False], "c": ["alarm", -1.0, True]},
            "s1": {"a": ["s2", -0.02, False], "b": ["alarm", -1.0, True], "c": ["s0", -0.1, False]},
            "s2": {"a": ["alarm", -1.0, True], "b": ["alarm", -1.0, True], "c": ["unlocked", 1.0, True]},
        },
    }
    rec_mdp = fgl.train_on_the_fly(mdp_spec, learner="tabular_ucb_q", episodes=120, eval_episodes=20, seed=5)
    assert rec_mdp["game"] == "vault_lock_3step"
    assert rec_mdp["eval_learned"]["win_rate"] == 1.0
    assert rec_mdp["verified_improvement"] is True
    assert rec_mdp["policy"]["policy"]["s0"]["action"] == "b"
    assert rec_mdp["policy"]["policy"]["s1"]["action"] == "a"
    assert rec_mdp["policy"]["policy"]["s2"]["action"] == "c"

    # B. Declarative custom ASCII grid puzzle
    grid_spec = {
        "kind": "grid",
        "name": "corridor_sprint",
        "rows": [
            "S.#.G",
            "..#..",
            ".X#..",
            ".....",
        ],
        "max_steps": 18,
    }
    rec_grid = fgl.train_on_the_fly(grid_spec, learner="tabular_ucb_q", episodes=200, eval_episodes=20, seed=11)
    assert rec_grid["game"] == "corridor_sprint"
    assert rec_grid["eval_learned"]["win_rate"] == 1.0
    assert rec_grid["verified_improvement"] is True

    # C. Malformed custom specs MUST raise ValueError
    with pytest.raises(ValueError):
        fgl.make_env({"name": "bad", "start": "s0", "goals": [], "transitions": {"s0": {"a": ["s0", 0.0, True]}}})
    with pytest.raises(ValueError):
        fgl.make_env({"name": "bad", "start": "s0", "goals": ["g"], "transitions": {"s0": {"a": ["ghost", 0.0, True]}}})
    with pytest.raises(ValueError):
        fgl.make_env({"name": "bad", "start": "s0", "goals": ["g"], "transitions": {"s0": {"a": ["g", float("nan"), True]}}})
    with pytest.raises(ValueError):
        fgl.make_env({"kind": "grid", "rows": ["S.", ".."]})  # missing goal


def test_4_atomic_persistence_and_safe_game_id(tmp_path: Path) -> None:
    rec = fgl.train_on_the_fly(
        "nim",
        episodes=100,
        eval_episodes=20,
        seed=3,
        state_dir=tmp_path,
        game_id="../Nim Live!!",
    )
    saved = Path(rec["saved_dir"])
    # Path traversal characters stripped — strictly confined under <state_dir>/fast-games/
    assert saved.parent == tmp_path / "fast-games"
    assert saved.name == "nim-live"
    assert (saved / "receipt.json").is_file()
    assert (saved / "policy.json").is_file()
    stored_rec = json.loads((saved / "receipt.json").read_text(encoding="utf-8"))
    assert stored_rec["receipt_sha256"] == rec["receipt_sha256"]
    assert stored_rec["native_weights_changed"] is False

    # Pure punctuation game_id rejected cleanly
    with pytest.raises(ValueError, match="invalid game_id"):
        fgl.train_on_the_fly("nim", episodes=20, eval_episodes=8, state_dir=tmp_path, game_id="...///")


def test_5_sandboxed_html5_canvas_games_csp_and_learned_policy_embed() -> None:
    maze_rec = fgl.train_on_the_fly("grid_maze", episodes=200, eval_episodes=20, seed=7)
    ttt_rec = fgl.train_on_the_fly("tictactoe", learner="tabular_ucb_q", episodes=150, eval_episodes=20, seed=7)

    for kind in fgl.BUILTIN_CANVAS_GAMES:
        pol = maze_rec["policy"] if kind == "maze" else (ttt_rec["policy"] if kind == "tictactoe" else None)
        app = fgl.build_builtin_canvas_game(kind, learned_policy=pol)
        assert app["ok"] is True and app["valid"] is True
        assert app["schema"] == fgl.APP_SCHEMA
        assert app["sandbox"] == "allow-scripts"
        assert app["sandbox_tokens"] == ["allow-scripts"]
        assert app["allow_same_origin"] is False
        assert "allow-same-origin" not in app["sandbox"]
        assert app["has_canvas"] is True
        assert fgl.STRICT_APP_CSP in app["srcdoc"]
        assert app["window"]["sandbox"] == "allow-scripts"
        assert app["violations"] == []

    # Commented <head> decoy MUST NOT capture CSP injection inside an HTML comment!
    snippet = "<!-- <head> --><canvas id='c' width='200' height='200'></canvas><script>const x=1;</script>"
    val = fgl.validate_sandboxed_html_app(snippet, title="<b>Safe & Fun</b>")
    assert val["valid"] is True
    assert "<" not in val["title"] and ">" not in val["title"]
    # Real <head> wrapper placed BEFORE the comment containing CSP
    csp_pos = val["srcdoc"].find("Content-Security-Policy")
    comment_pos = val["srcdoc"].find("<!-- <head> -->")
    assert 0 <= csp_pos < comment_pos

    # Embedded policy JSON with </script> breakout attempt is safely escaped
    breakout_policy = {"policy": {"(0, 0)": {"action": "</script><script>alert(1)</script>"}}}
    maze_app = fgl.build_builtin_canvas_game("maze", learned_policy=breakout_policy)
    assert maze_app["valid"] is True
    assert "</script><script>" not in maze_app["srcdoc"]
    assert "\\u003c/script>" in maze_app["srcdoc"]


def test_6_sandboxed_html5_validator_rejects_all_hostile_vectors() -> None:
    hostile_cases = [
        ("external_script", '<canvas></canvas><script src="https://evil.example/a.js"></script>'),
        ("external_link", '<head><link rel="stylesheet" href="https://evil.example/s.css"></head><canvas></canvas>'),
        ("nested_iframe", '<canvas></canvas><iframe src="https://evil.example"></iframe>'),
        ("object_tag", '<canvas></canvas><object data="x.swf"></object>'),
        ("form_tag", '<canvas></canvas><form action="https://evil.example"></form>'),
        ("foreign_object", '<canvas></canvas><svg><foreignObject></foreignObject></svg>'),
        ("same_origin_text", '<canvas></canvas><script>const s = "allow-same-origin";</script>'),
        ("meta_refresh", '<head><meta http-equiv="refresh" content="0;url=https://evil.example"></head><canvas></canvas>'),
        ("meta_csp_override", '<head><meta http-equiv="Content-Security-Policy" content="default-src *"></head><canvas></canvas>'),
        ("js_fetch", '<canvas></canvas><script>fetch("/api/status");</script>'),
        ("js_xhr", '<canvas></canvas><script>new XMLHttpRequest();</script>'),
        ("js_ws", '<canvas></canvas><script>new WebSocket("ws://127.0.0.1:8094");</script>'),
        ("js_parent_pm", '<canvas></canvas><script>window.parent.postMessage("x", "*");</script>'),
        ("js_cookie", '<canvas></canvas><script>const c = document.cookie;</script>'),
        ("js_storage", '<canvas></canvas><script>localStorage.getItem("k");</script>'),
        ("js_eval", '<canvas></canvas><script>eval("1+1");</script>'),
        ("js_function", '<canvas></canvas><script>new Function("return 1")();</script>'),
        ("js_constructor_bypass", '<canvas></canvas><script>[].filter.constructor("return 1")();</script>'),
        ("js_bracket_fetch", '<canvas></canvas><script>window["fetch"]("/api/x");</script>'),
        ("js_unicode_fetch", '<canvas></canvas><script>\\u0066etch("/api/x");</script>'),
        ("css_import", '<style>@import "https://evil.example/x.css";</style><canvas></canvas>'),
        ("css_url_obfuscated", '<style>body{background:\\75 rl(https://evil.example/p.png);}</style><canvas></canvas>'),
        ("unclosed_script", '<canvas></canvas><script>fetch("/api/secret")'),
        ("missing_canvas", '<div>Hello world without canvas</div>'),
        ("nul_byte", '<canvas></canvas>\x00'),
        ("oversized", '<canvas></canvas>' + ('a' * (fgl.MAX_HTML_BYTES + 16))),
    ]
    for label, html in hostile_cases:
        res = fgl.validate_sandboxed_html_app(html, title=label)
        assert res["valid"] is False, f"Expected rejection for {label}: {res}"
        assert res["ok"] is False
        assert res["srcdoc"] is None
        assert res["allow_same_origin"] is False
        assert res["sandbox"] == "allow-scripts"
        assert len(res["violations"]) >= 1, label


def test_7_zero_torch_hot_path_and_pure_stdlib_imports() -> None:
    import ast

    tree = ast.parse((ROOT / "qwen_learning" / "fast_game_learner.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "numpy" not in imported

    code = (
        "import sys; "
        "from qwen_learning import fast_game_learner as fgl; "
        "r = fgl.train_on_the_fly('nim', episodes=80, eval_episodes=16, seed=1); "
        "assert r['verified_improvement'] is True, r; "
        "app = fgl.build_builtin_canvas_game('snake'); "
        "assert app['valid'] is True and app['sandbox'] == 'allow-scripts' and app['allow_same_origin'] is False; "
        "assert 'torch' not in sys.modules, 'torch leaked into fast_game_learner'"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr or proc.stdout
