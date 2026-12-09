"""Wave 4 tests: closing HELIX's six self-diagnosed dormant learning loops.

Verifies every loop end-to-end, enforces every strict gate (including negative /
forgery / no-evidence rejections), proves live runtime wiring in
``night_autonomy.py``, ``Workflow``, ``harness_tools``, and ``self_improve``,
and proves zero ``torch`` import on the hot path.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from qwen_learning import arms, harness_tools, learning_loops as loops
from qwen_learning.agent import ActionLog
from qwen_learning.learned import ledger
from qwen_learning.memory import MemoryStore
from qwen_learning.self_improve import collect_signals, run_cycle as self_improve_cycle
from qwen_learning.workflow import Workflow

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JOB = {
    "kind": "integer_factorization",
    "problem": {"n": 10007 * 10009},
    "budget": {"max_evaluations": 100_000, "timeout_ms": 2_000},
    "verify": "independent_prime_product",
}


def _load_night_autonomy():
    path = ROOT / "scripts" / "night_autonomy.py"
    spec = importlib.util.spec_from_file_location("night_autonomy_loops_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_memory_pick(state_dir: Path, winner: str, candidates: list[dict]) -> None:
    path = state_dir / "memory-picks.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({
            "query": "factor semiprime",
            "candidates": candidates,
            "winner": winner,
            "at": 1,
        }, sort_keys=True) + "\n")


def test_1_action_learning_gate_and_workflow_round_logging(tmp_path: Path) -> None:
    # Empty state: strictly skips without emitting an empty priors file
    empty = loops.tick_action_learning(tmp_path)
    assert empty["status"] == "skipped_no_evidence"
    assert empty["emitted"] is False
    assert not (tmp_path / "action-priors.json").exists()

    # Corrupt-only action log: still refuses to emit
    (tmp_path / "agent-actions.jsonl").write_text("not-json\n{}\n{\"action\": \"\"}\n", encoding="utf-8")
    corrupt = loops.tick_action_learning(tmp_path)
    assert corrupt["status"] == "skipped_no_evidence"
    assert corrupt["emitted"] is False
    assert not (tmp_path / "action-priors.json").exists()

    # Real Workflow._observe_harness_rounds feeds agent-actions.jsonl
    wf = Workflow(tmp_path)
    wf._observe_harness_rounds(
        "check quantum cost",
        [
            {"tool": "harness_quantum", "arguments": {"sub": "cost", "n": 15}, "result": {"qubits": 10}},
            {"tool": "harness_search", "arguments": {"query": "x"}, "result": {"error": "offline"}},
        ],
    )
    res = loops.tick_action_learning(tmp_path)
    assert res["status"] == "updated"
    assert res["emitted"] is True
    assert res["actions"] == 2
    assert res["distinct_actions"] == 2
    assert res["verified_outcomes"] == 1
    priors = json.loads((tmp_path / "action-priors.json").read_text(encoding="utf-8"))
    assert priors["actions"]["harness_quantum"] == {"ok": 1, "error": 0}
    assert priors["actions"]["harness_search"] == {"ok": 0, "error": 1}
    assert priors["success_rates"]["harness_quantum"] == 1.0
    assert priors["success_rates"]["harness_search"] == 0.0


def test_2_memory_policy_strict_gate_and_verified_recall_confirmation(tmp_path: Path) -> None:
    # No picks -> skips honestly without creating memory-policy.json
    empty = loops.tick_memory_policy(tmp_path)
    assert empty["status"] == "skipped_no_evidence"
    assert empty["accepted"] is False
    assert not (tmp_path / "memory-policy.json").exists()

    # Picks where default policy ALREADY wins -> strict gate rejects (no bypass!)
    a_id, b_id = "a" * 32, "b" * 32
    _write_memory_pick(tmp_path, a_id, [
        {"id": a_id, "similarity": 1.0, "decay": 1.0, "overlap": 0.9},
        {"id": b_id, "similarity": 0.2, "decay": 0.5, "overlap": 0.1},
    ])
    tied = loops.tick_memory_policy(tmp_path)
    assert tied["status"] == "gated_rejected"
    assert tied["accepted"] is False
    assert tied["new_wins"] <= tied["old_wins"]
    assert not (tmp_path / "memory-policy.json").exists()

    # Picks where recency flips strictly more confirmed winners -> accepted via real gate!
    (tmp_path / "memory-picks.jsonl").unlink()
    for _ in range(3):
        _write_memory_pick(tmp_path, b_id, [
            {"id": a_id, "similarity": 1.0, "decay": 0.5, "overlap": 0.9},
            {"id": b_id, "similarity": 0.4, "decay": 1.0, "overlap": 0.1},
        ])
    accepted = loops.tick_memory_policy(tmp_path)
    assert accepted["status"] == "updated", accepted
    assert accepted["accepted"] is True
    assert accepted["new_wins"] > accepted["old_wins"]
    assert (tmp_path / "memory-policy.json").is_file()
    by_name = {a["name"]: a for a in ledger(tmp_path)["artifacts"]}
    assert by_name["memory_policy"]["status"] == "present"

    # Verified recall confirmation: rejects forged receipt, accepts authenticated receipt
    mem_dir = tmp_path / "mem_confirm"
    store = MemoryStore(mem_dir / "memory.sqlite3")
    real_receipt = arms.dispatch(SAMPLE_JOB, strategy="fermat_wheel", compare_baseline=False)
    assert real_receipt["status"] == "verified"
    stored = store.add_verified_receipt(real_receipt, epoch=0, context="integer_factorization:medium")
    assert stored["stored"] is True
    recalled = store.search("integer_factorization fermat_wheel", k=3)
    assert recalled

    forged = json.loads(json.dumps(real_receipt))
    forged["candidate"]["factors"] = [2, 3]
    bad = loops.confirm_verified_memory_recall(store, recalled, forged)
    assert bad["confirmed"] is False
    assert bad["reason"] == "receipt_authentication_failed"

    good = loops.confirm_verified_memory_recall(store, recalled, real_receipt)
    assert good["confirmed"] is True
    assert good["total_picks"] == 1


def test_3_episode_priors_real_verified_organism_and_gate(tmp_path: Path) -> None:
    res = loops.tick_episode_priors(
        tmp_path, job=SAMPLE_JOB, seed=1, generations=1, branching=2,
        max_nodes=4, timeout_ms=2_000, max_evaluations=50_000,
    )
    assert res["status"] == "updated", res
    assert res["emitted"] is True
    assert len(res["verified_winners"]) >= 1
    assert (tmp_path / "combo-organism" / "episode-priors.json").is_file()
    by_name = {a["name"]: a for a in ledger(tmp_path)["artifacts"]}
    assert by_name["episode_priors"]["status"] == "present"
    assert by_name["episode_priors"]["summary"]["entries"] >= 1

    # Negative gate: budget_exhausted episode with 0 verified nodes refuses emission
    bad_dir = tmp_path / "exhausted"
    with mock.patch("qwen_learning.organism.OrganismRunner.run", return_value={"status": "budget_exhausted", "nodes": []}):
        rejected = loops.tick_episode_priors(bad_dir, job=SAMPLE_JOB, seed=1)
    assert rejected["status"] == "gated_rejected"
    assert rejected["emitted"] is False
    assert not (bad_dir / "combo-organism" / "episode-priors.json").exists()


def test_4_champion_chains_verified_gate_and_incumbent_protection(tmp_path: Path) -> None:
    first = loops.tick_champion_chains(
        tmp_path, job=SAMPLE_JOB, seed=1, generations=1, population=4,
        max_evaluations=50_000, timeout_ms=2_000,
    )
    assert first["status"] == "updated", first
    assert first["emitted"] is True
    assert (tmp_path / "chains.json").is_file()
    by_name = {a["name"]: a for a in ledger(tmp_path)["artifacts"]}
    assert by_name["champion_chains"]["status"] == "present"
    assert by_name["champion_chains"]["summary"]["chains"] >= 1

    # Incumbent protection: unbeatable incumbent (evaluations=0) is never regressed
    chains_path = tmp_path / "chains.json"
    payload = json.loads(chains_path.read_text(encoding="utf-8"))
    payload["buckets"][first["bucket"]]["evaluations"] = 0
    chains_path.write_text(json.dumps(payload), encoding="utf-8")
    second = loops.tick_champion_chains(
        tmp_path, job=SAMPLE_JOB, seed=2, generations=1, population=4,
        max_evaluations=50_000, timeout_ms=2_000,
    )
    assert second["status"] == "kept_incumbent"
    assert second["emitted"] is False
    reloaded = json.loads(chains_path.read_text(encoding="utf-8"))
    assert reloaded["buckets"][first["bucket"]]["evaluations"] == 0

    # Forged receipt in champion chain MUST be rejected by independent auth check
    bad_dir = tmp_path / "forged_chain"
    forged_evolved = {
        "champion": {
            "fully_factored": True,
            "chain": [["fermat_wheel", 1.0]],
            "evaluations": 1,
            "factors": [10007, 10009],
            "receipts": [{"status": "verified", "kind": "integer_factorization", "signature": "forged"}],
        },
        "generations": 1,
    }
    with mock.patch("qwen_learning.chains.evolve_chains", return_value=forged_evolved):
        rejected = loops.tick_champion_chains(bad_dir, job=SAMPLE_JOB, seed=1)
    assert rejected["status"] == "gated_rejected"
    assert rejected["emitted"] is False
    assert not (bad_dir / "chains.json").exists()

    # Cross-modulus replay (authentic receipt for n=15 replayed on SAMPLE_JOB) MUST be rejected!
    replay_dir = tmp_path / "replay_chain"
    small_job = {
        "kind": "integer_factorization",
        "problem": {"n": 15},
        "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
        "verify": "independent_prime_product",
    }
    small_receipt = arms.dispatch(small_job, strategy="wheel_trial", compare_baseline=False)
    assert arms.verify_receipt(small_receipt) is True
    replayed_evolved = {
        "champion": {
            "fully_factored": True,
            "chain": [["wheel_trial", 1.0]],
            "evaluations": 1,
            "factors": [3, 5],
            "receipts": [small_receipt],
        },
        "generations": 1,
    }
    with mock.patch("qwen_learning.chains.evolve_chains", return_value=replayed_evolved):
        replayed = loops.tick_champion_chains(replay_dir, job=SAMPLE_JOB, seed=1)
    assert replayed["status"] == "gated_rejected"
    assert replayed["emitted"] is False
    assert not (replay_dir / "chains.json").exists()


def test_5_combo_policy_and_int8_decision_invariance_gate(tmp_path: Path) -> None:
    loops.tick_episode_priors(tmp_path, job=SAMPLE_JOB, seed=1, generations=1, max_nodes=4, timeout_ms=2_000)
    loops.tick_champion_chains(tmp_path, job=SAMPLE_JOB, seed=1, generations=1, population=4, timeout_ms=2_000)
    res = loops.tick_combo_policy(tmp_path, job=SAMPLE_JOB, seed=1, max_evaluations=50_000, timeout_ms=2_000)
    assert res["status"] == "updated", res
    assert res["emitted"] is True
    assert res["int8_written"] is True
    assert (tmp_path / "combo-policy.json").is_file()
    assert (tmp_path / "combo-policy.json.int8.json").is_file()
    by_name = {a["name"]: a for a in ledger(tmp_path)["artifacts"]}
    assert by_name["combo_policy"]["status"] == "present"
    assert by_name["combo_policy_int8"]["status"] == "present"

    # Negative gate: unverified dispatch refuses to write combo-policy.json
    bad_dir = tmp_path / "unverified_combo"
    with mock.patch.object(arms, "dispatch", return_value={"status": "budget_exhausted"}):
        rejected = loops.tick_combo_policy(bad_dir, job=SAMPLE_JOB, seed=1)
    assert rejected["status"] == "gated_rejected"
    assert rejected["emitted"] is False
    assert not (bad_dir / "combo-policy.json").exists()


def test_6_live_ab_assign_verify_score_and_operator_preservation(tmp_path: Path) -> None:
    # Run past burn-in and confirm verified scoring & activated=False
    last = None
    for step in range(10):
        last = loops.tick_live_ab(
            tmp_path, job=SAMPLE_JOB, seed=step, burn_in=4,
            max_evaluations=50_000, timeout_ms=2_000,
        )
    assert last is not None
    assert last["status"] == "updated"
    assert last["activated"] is False
    assert last["verified"] is True
    assert last["reward"] > 0.0
    assert last["total_trials"] == 10
    assert last["gate_decision"] in ("leader_gated_ready", "no_clear_winner", "insufficient_arm_trials")
    assert (tmp_path / "ab-policy.json").is_file()

    # Unverified receipt MUST score reward == 0.0
    zero_dir = tmp_path / "zero_ab"
    with mock.patch.object(arms, "dispatch", return_value={"status": "rejected", "verification": {"passed": False}}):
        unver = loops.tick_live_ab(zero_dir, job=SAMPLE_JOB, seed=0, burn_in=2)
    assert unver["verified"] is False
    assert unver["reward"] == 0.0

    # Existing operator experiment on disk MUST NOT be clobbered
    op_dir = tmp_path / "operator_ab"
    op_dir.mkdir(parents=True, exist_ok=True)
    (op_dir / "ab-policy.json").write_text(json.dumps({
        "version": "live-ab-v1",
        "experiment": "operator-custom-exp",
        "epsilon": 0.0,
        "burn_in": 4,
        "policies": {
            "A": {"weights": {}, "trials": 1, "wins": 1.0},
            "B": {"weights": {}, "trials": 1, "wins": 0.0},
        },
    }), encoding="utf-8")
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HELIX_AB_EXPERIMENT", None)
        kept = loops.tick_live_ab(op_dir, job=SAMPLE_JOB, seed=3)
    assert kept["experiment"] == "operator-custom-exp"
    assert set(kept["policies"]) == {"A", "B"}
    assert kept["total_trials"] == 3


def test_7_orchestrator_all_six_loops_self_improve_and_fault_isolation(tmp_path: Path) -> None:
    # Seed real logged action + strict-improvement memory picks so ALL 6 loops fire
    ActionLog(tmp_path).record("harness_quantum", {"sub": "cost"}, "ok", "ok", 1.2)
    a_id, b_id = "a" * 32, "b" * 32
    for _ in range(2):
        _write_memory_pick(tmp_path, b_id, [
            {"id": a_id, "similarity": 1.0, "decay": 0.5, "overlap": 0.9},
            {"id": b_id, "similarity": 0.4, "decay": 1.0, "overlap": 0.1},
        ])

    receipt = loops.run_learning_loops_tick(
        tmp_path, cycle=1, job=SAMPLE_JOB, generations=1, population=4,
        max_nodes=4, timeout_ms=2_000, max_evaluations=50_000,
    )
    assert receipt["ok"] is True, receipt["errors"]
    assert receipt["native_weights_changed"] is False
    assert set(receipt["updated"]) == {
        "action_learning", "memory_policy", "episode_priors",
        "champion_chains", "combo_policy", "live_ab",
    }
    assert receipt["ledger_after"]["tracked"] == {
        "memory_policy": "present",
        "episode_priors": "present",
        "champion_chains": "present",
        "combo_policy": "present",
        "combo_policy_int8": "present",
    }
    status = loops.learning_loops_status(tmp_path)
    assert status["ticks_recorded"] == 1
    assert all(status["artifacts"].values())

    # self_improve signals observe every new artifact cleanly
    sigs = collect_signals(tmp_path)
    for key in ("action_priors_bytes", "ab_policy_bytes", "episode_priors_bytes",
                "chains_bytes", "combo_policy_bytes", "learning_loops_ledger_bytes"):
        assert sigs[key] > 0, key
    si = self_improve_cycle(tmp_path)
    assert si["ok"] is True

    # Crash isolation: one failing loop never aborts the other five
    iso_dir = tmp_path / "isolated"
    ActionLog(iso_dir).record("harness_search", {}, "ok", "ok", 1.0)
    with mock.patch.object(loops, "tick_champion_chains", side_effect=RuntimeError("boom")):
        iso = loops.run_learning_loops_tick(
            iso_dir, cycle=1, job=SAMPLE_JOB, generations=1, population=4,
            max_nodes=4, timeout_ms=2_000, max_evaluations=50_000,
        )
    assert iso["ok"] is False
    assert iso["loops"]["champion_chains"]["status"] == "error"
    assert iso["loops"]["action_learning"]["status"] == "updated"
    assert iso["loops"]["episode_priors"]["status"] == "updated"
    assert iso["loops"]["combo_policy"]["status"] == "updated"
    assert iso["loops"]["live_ab"]["status"] == "updated"


def test_8_night_autonomy_and_harness_self_improve_runtime_wiring(tmp_path: Path) -> None:
    night = _load_night_autonomy()

    class StubWork:
        def run_auto(self, prompt: str) -> dict:
            return {"status": "answered", "answer": "verified", "harness_rounds": []}

    active_dir = tmp_path / "active"
    with mock.patch.object(night, "settings_snapshot", return_value={
        "enabled": True, "mode": "full", "cycles": 1, "sleep": 10,
        "company_mode": False, "company_workers": False,
    }), mock.patch.object(night, "_make_work", return_value=StubWork()):
        night.run(active_dir, "http://127.0.0.1:1", "m", cycles=1, sleep_s=10)

    log_lines = (active_dir / "night-autonomy.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    assert len(log_lines[0]) <= 12_000
    entry = json.loads(log_lines[0])
    assert entry["learning_loops"]["ok"] is True
    assert "action_learning" in entry["learning_loops"]["updated"]
    assert "episode_priors" in entry["learning_loops"]["updated"]
    assert "champion_chains" in entry["learning_loops"]["updated"]
    assert "combo_policy" in entry["learning_loops"]["updated"]
    assert "live_ab" in entry["learning_loops"]["updated"]
    assert (active_dir / "action-priors.json").is_file()
    assert (active_dir / "ab-policy.json").is_file()
    assert (active_dir / "chains.json").is_file()
    assert (active_dir / "combo-policy.json").is_file()
    assert (active_dir / "combo-policy.json.int8.json").is_file()
    assert (active_dir / "combo-organism" / "episode-priors.json").is_file()

    # Paused autonomy MUST skip learning loops without writing artifacts
    paused_dir = tmp_path / "paused"
    with mock.patch.object(night, "settings_snapshot", return_value={
        "enabled": False, "mode": "full", "cycles": 1, "sleep": 10,
        "company_mode": False, "company_workers": False,
    }), mock.patch.object(night, "_make_work", return_value=StubWork()):
        night.run(paused_dir, "http://127.0.0.1:1", "m", cycles=1, sleep_s=10)
    paused_entry = json.loads((paused_dir / "night-autonomy.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert paused_entry["learning_loops"]["skipped"] is True
    assert not (paused_dir / "combo-policy.json").exists()
    assert not (paused_dir / "ab-policy.json").exists()

    # harness_self_improve exposes loops & loops_status cleanly
    tool_dir = tmp_path / "tool_surface"
    ran = harness_tools.execute_harness_tool(
        "harness_self_improve", {"sub": "loops"}, state_dir=str(tool_dir), memory=None
    )
    assert ran["ok"] is True
    st = harness_tools.execute_harness_tool(
        "harness_self_improve", {"sub": "loops_status"}, state_dir=str(tool_dir), memory=None
    )
    assert st["ticks_recorded"] == 1
    assert st["artifacts"]["combo_policy"] is True
    assert st["artifacts"]["ab_policy"] is True


def test_9_zero_torch_import_on_learning_loops_hot_path(tmp_path: Path) -> None:
    code = (
        "import sys; from pathlib import Path; "
        "from qwen_learning.learning_loops import run_learning_loops_tick; "
        f"r = run_learning_loops_tick(Path({str(tmp_path)!r}), cycle=1, generations=1, population=4, max_nodes=4, timeout_ms=2000, max_evaluations=50000); "
        "assert r['ok'] is True, r; "
        "assert 'torch' not in sys.modules, 'torch leaked into learning_loops hot path'"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr or proc.stdout
