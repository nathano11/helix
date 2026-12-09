"""Helix Proof-Gate tests: structural immunity against Regressions A/B, torch leaks, rollback breaks, and no-op gates."""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

from qwen_learning import proof_gate

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_1_boundary_contract_live_and_negative_mutations() -> None:
    live = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT)
    assert live["ok"] is True, live
    assert live["errors"] == []
    assert live["summary"]["ui_omni_default_keys"] >= 20
    assert live["summary"]["ui_settings_keys"] >= 40

    ui_live = (REPO_ROOT / "qwen_learning" / "ui.html").read_text(encoding="utf-8")
    svc_live = (REPO_ROOT / "qwen_learning" / "service.py").read_text(encoding="utf-8")

    # Negative mutation A: re-introducing Regression A (text_max_tokens: 2048 default) MUST fail!
    mut_reg_a, n_sub_a = re.subn(r"text_max_tokens\s*:\s*(?:''|\"\"|null)", "text_max_tokens:2048", ui_live, count=1)
    assert n_sub_a == 1
    rep_a = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT, ui_html_text=mut_reg_a)
    assert rep_a["ok"] is False
    assert any("regression_a_ui_default_clamps_max_tokens" in e for e in rep_a["errors"]), rep_a

    # Negative mutation B: deleting the buildOmniPayload omission guard MUST fail!
    mut_no_del = ui_live.replace("delete out.text_max_tokens;", "/* removed */;", 1)
    assert mut_no_del != ui_live
    rep_b = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT, ui_html_text=mut_no_del)
    assert rep_b["ok"] is False
    assert any("regression_a_build_omni_payload_missing_unset_delete_guard" in e for e in rep_b["errors"]), rep_b

    # Negative mutation C: dangling unknown setting key in ui.html SETTINGS MUST fail!
    mut_unknown = ui_live.replace(
        "omni_planner:{",
        "dangling_unregistered_knob:{g:'chat',l:'Bad',h:'Bad'},\n  omni_planner:{",
        1,
    )
    rep_c = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT, ui_html_text=mut_unknown)
    assert rep_c["ok"] is False
    assert any("ui_settings_unknown_registry_key:dangling_unregistered_knob" in e for e in rep_c["errors"]), rep_c

    # Negative mutation D: exposing a non-persistable secret in ui.html SETTINGS MUST fail!
    mut_secret = ui_live.replace(
        "omni_planner:{",
        "wallet_wif:{g:'wallet',l:'Secret',h:'Never expose'},\n  omni_planner:{",
        1,
    )
    rep_d = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT, ui_html_text=mut_secret)
    assert rep_d["ok"] is False
    assert any("ui_settings_exposes_non_persistable_secret:wallet_wif" in e for e in rep_d["errors"]), rep_d

    # Negative mutation E: dropping `web_search` from service.py `/api/chat-stream` allowlist MUST fail!
    mut_svc, n_sub_svc = re.subn(
        r'("/api/chat-stream"\s*:\s*\{[^}]*?)"web_search"\s*,?\s*',
        r"\1",
        svc_live,
        count=1,
        flags=re.S,
    )
    assert n_sub_svc == 1
    rep_e = proof_gate.verify_boundary_contract(repo_root=REPO_ROOT, service_py_text=mut_svc)
    assert rep_e["ok"] is False
    assert any("service_allowlist_/api/chat-stream_missing_fields:web_search" in e for e in rep_e["errors"]), rep_e


def test_2_subprocess_zero_torch_hot_path_and_leak_detection(tmp_path: Path) -> None:
    live = proof_gate.verify_zero_torch_hot_path(repo_root=REPO_ROOT)
    assert live["ok"] is True, live
    assert live["probe"]["forbidden_loaded"] == []
    assert live["probe"]["stream_code"] == 200
    assert live["probe"]["chat_code"] == 200
    assert live["probe"]["omni_planner_default"] is False

    # Negative mutation: deliberate `import torch` via isolated temp shim MUST be caught!
    (tmp_path / "torch.py").write_text("LEAK_SENTINEL = True\n", encoding="utf-8")
    leak_probe = (
        "import json, sys, torch\n"
        "loaded = [m for m in json.loads(sys.argv[1]) if m in sys.modules]\n"
        "print(json.dumps({'forbidden_loaded': loaded}))\n"
    )
    mut = proof_gate.verify_zero_torch_hot_path(
        repo_root=REPO_ROOT,
        extra_pythonpath=tmp_path,
        probe_script_override=leak_probe,
    )
    assert mut["ok"] is False
    assert any("forbidden_modules_imported:torch" in e for e in mut["errors"]), mut


def test_3_six_turn_prefix_invariance_both_modes_and_negative_mutations() -> None:
    live = proof_gate.verify_six_turn_prefix_invariance(repo_root=REPO_ROOT)
    assert live["ok"] is True, live
    assert live["modes"]["omni_planner_off"]["prefix_breaks"] == 0
    assert live["modes"]["omni_planner_off"]["system_breaks"] == 0
    assert live["modes"]["omni_planner_off"]["planner_note_turns"] == 0
    assert live["modes"]["omni_planner_on"]["prefix_breaks"] == 0
    assert live["modes"]["omni_planner_on"]["system_breaks"] == 0
    assert live["modes"]["omni_planner_on"]["planner_note_turns"] == 6

    # Negative mutation A: Regression B (system prompt mutated per turn) MUST fail!
    bad_sys = [
        [{"role": "system", "content": "base\n[HELIX-PLANNER] arm=a"}, {"role": "user", "content": "q1"}],
        [
            {"role": "system", "content": "base\n[HELIX-PLANNER] arm=b"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ],
    ]
    rep_sys = proof_gate.check_conversation_prefix_invariance(bad_sys, expect_planner_note=True)
    assert rep_sys["ok"] is False
    assert rep_sys["system_breaks"] == 1
    assert rep_sys["prefix_breaks"] == 1

    # Negative mutation B: retroactive prior-turn edit MUST fail!
    bad_hist = [
        [{"role": "system", "content": "base"}, {"role": "user", "content": "q1"}],
        [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "q1 [tampered]"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ],
    ]
    rep_hist = proof_gate.check_conversation_prefix_invariance(bad_hist, expect_planner_note=False)
    assert rep_hist["ok"] is False
    assert rep_hist["prefix_breaks"] == 1

    # Negative mutation C: planner note leaking when planner is disabled MUST fail!
    leaked_note = [
        [{"role": "system", "content": "base"}, {"role": "user", "content": "q1\n\n[HELIX-PLANNER] leaked"}],
        [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ],
    ]
    rep_leak = proof_gate.check_conversation_prefix_invariance(leaked_note, expect_planner_note=False)
    assert rep_leak["ok"] is False
    assert any("unexpected_planner_note_when_disabled" in e for e in rep_leak["errors"]), rep_leak


def test_4_settings_rollback_safety_positive_and_negative_mutations() -> None:
    rep = proof_gate.verify_settings_rollback_safety()
    assert rep["ok"] is True, rep
    assert rep["errors"] == []


def test_5_delta_gate_and_checkpoint_gate_mandatory_negative_mutations() -> None:
    dg = proof_gate.verify_delta_gate_negative_mutations()
    assert dg["ok"] is True, dg
    assert dg["errors"] == []

    ck = proof_gate.verify_checkpoint_gate_negative_mutations(repo_root=REPO_ROOT)
    assert ck["ok"] is True, ck
    assert ck["errors"] == []


def test_6_run_all_proof_gates_cli_and_lf_contract() -> None:
    full = proof_gate.run_all_proof_gates(repo_root=REPO_ROOT, include_checkpoint_torch=True)
    assert full["schema"] == proof_gate.PROOF_GATE_SCHEMA
    assert full["ok"] is True, full
    assert full["errors"] == []
    json.dumps(full, allow_nan=False)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = proof_gate.main(["--json", "--no-torch-checkpoint"])
    assert rc == 0, buf.getvalue()[:1500]
    cli_report = json.loads(buf.getvalue())
    assert cli_report["ok"] is True
    assert set(cli_report["gates"]) == {
        "boundary_contract",
        "zero_torch_hot_path",
        "six_turn_prefix_invariance",
        "settings_rollback_safety",
        "mandatory_negative_mutations",
    }

    for rel in ("qwen_learning/proof_gate.py", "tests/test_helix_proof_gate.py"):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"{rel} must use strict LF line endings"
