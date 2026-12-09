"""Wave 3 tests: verified-receipt tasks, canonical RLVR episode emission,
speculative parallel `race_group_id` races, bounded `PING_PONG_LIMIT` reset on
genuine verified receipts, and the `alpha_evolve` 3-session hybrid squad preset.
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import frontier_episodes, team, team_runner


class ScriptedTeamClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.model = "fake-wave3-model"

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools, "extra": kwargs.get("extra")})
        out = self.handler(messages, len(self.calls))
        return {"choices": [{"message": out, "finish_reason": "stop"}], "timings": {}}


class Wave3DiscoveryCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.instances_root = self.root / "instances"
        env = mock.patch.dict(os.environ, {"HELIX_INSTANCES_ROOT": str(self.instances_root)})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(team_runner.stop_all_orchestrators)


class AlphaEvolveAndReceiptTests(Wave3DiscoveryCase):
    def test_alpha_evolve_preset_structure_and_channels(self):
        tpl_ids = {t["id"] for t in team.list_templates()}
        self.assertIn("alpha_evolve", tpl_ids)
        snap = team.apply_template(self.state, "alpha_evolve", provision_instances=False)
        self.assertEqual(snap["topology"], "hybrid")
        self.assertTrue(snap["allow_peer_chat"])
        self.assertEqual(snap["boss"], "kernel-proposer")
        by_name = {s["name"]: s for s in snap["sessions"]}
        self.assertEqual(set(by_name), {"kernel-proposer", "gpu-bench-verifier", "correctness-auditor"})
        self.assertEqual(by_name["kernel-proposer"]["role"], "boss")
        self.assertEqual(by_name["gpu-bench-verifier"]["parent"], "kernel-proposer")
        self.assertEqual(by_name["correctness-auditor"]["parent"], "kernel-proposer")
        chans = {c["name"] for c in snap["channels"]}
        self.assertTrue({"general", "proposals", "receipts"}.issubset(chans))

    def test_structured_receipt_honesty_and_canonical_split_rlvr_emission(self):
        team.apply_template(self.state, "alpha_evolve", provision_instances=False)
        problem = {"kind": "semiprime", "n": "10403", "bits": 14}
        expected_split = frontier_episodes.split_for(problem)

        t1 = team.create_task(
            self.state, title="Verify SMEM sieve speedup",
            assignee="gpu-bench-verifier", created_by="kernel-proposer",
        )["task"]
        res = team.complete_task(
            self.state, t1["id"], from_session="gpu-bench-verifier",
            summary="SMEM tile 8192 achieved 4.2x verified speedup",
            verified=True,
            receipt={
                "checker": "freivalds_matmul",
                "passed": True,
                "independent": True,
                "metric": 4.2,
                "baseline_metric": 1.0,
                "artifact_path": "kernels/siqs_smem.cu",
                "artifact_sha256": "a1b2c3d4e5f60718",
                "problem": problem,
                "detail": "bit-exact across 64 random vectors",
            },
            episode_emit=True,
        )
        self.assertTrue(res["verified_receipt"])
        self.assertTrue(res["task"]["verified"])
        self.assertEqual(res["task"]["receipt"]["delta"], 3.2)
        self.assertEqual(len(res["task"]["receipt"]["receipt_sha256"]), 32)
        self.assertEqual(len(res["episodes"]), 1)
        ep = res["episodes"][0]
        self.assertEqual(ep["schema"], team.RLVR_EPISODE_SCHEMA)
        self.assertEqual(ep["role"], "positive")
        self.assertEqual(ep["reward"], 1.0)
        self.assertEqual(ep["split"], expected_split)

        # Anti-Goodharting: failing or non-independent receipt CANNOT mark verified=True or emit positive!
        t2 = team.create_task(
            self.state, title="Candidate with numerical drift",
            assignee="correctness-auditor", created_by="kernel-proposer",
        )["task"]
        bad = team.complete_task(
            self.state, t2["id"], from_session="correctness-auditor",
            summary="Claimed win despite drift",
            verified=True,  # caller tries to claim verified=True, must be overridden honestly!
            receipt={"checker": "freivalds_matmul", "passed": False, "independent": True,
                     "metric": 9.0, "baseline_metric": 1.0, "detail": "max_abs_err=1e-2"},
            episode_emit=True,
        )
        self.assertFalse(bad["verified_receipt"])
        self.assertFalse(bad["task"]["verified"])
        self.assertEqual(bad["episodes"][0]["role"], "negative")
        self.assertEqual(bad["episodes"][0]["reward"], 0.0)

        t3 = team.create_task(
            self.state, title="Self-reported non-independent check",
            assignee="kernel-proposer", created_by="operator",
        )["task"]
        non_indep = team.complete_task(
            self.state, t3["id"], from_session="kernel-proposer",
            summary="Self-checked only",
            verified=True,
            receipt={"checker": "self_assert", "passed": True, "independent": False},
            episode_emit=True,
        )
        self.assertFalse(non_indep["verified_receipt"])
        self.assertFalse(non_indep["task"]["verified"])
        self.assertEqual(non_indep["episodes"][0]["role"], "negative")

        # Validation rejects NaN, boolean metrics, or invalid hex hashes
        t4 = team.create_task(self.state, title="Bad receipt test", assignee="gpu-bench-verifier")["task"]
        with self.assertRaises(ValueError):
            team.complete_task(self.state, t4["id"], from_session="gpu-bench-verifier",
                               summary="bad", receipt={"checker": "x", "passed": True, "metric": float("nan")})
        with self.assertRaises(ValueError):
            team.complete_task(self.state, t4["id"], from_session="gpu-bench-verifier",
                               summary="bad", receipt={"checker": "x", "passed": "yes"})

        snap = team.status(self.state)
        self.assertEqual(snap["verified_receipts"], 1)
        self.assertEqual(snap["episode_count"], 3)


class SpeculativeRaceTests(Wave3DiscoveryCase):
    def test_race_group_first_verified_winner_supersedes_and_emits_preference_pairs(self):
        team.apply_template(self.state, "flat_trio", provision_instances=False)
        launched = team.launch_race(
            self.state,
            title="Factor 255-bit challenge",
            candidates=[
                {"assignee": "architect", "label": "poly-a", "worktree_branch": "spec/r1/poly-a"},
                {"assignee": "builder", "label": "poly-b", "worktree_branch": "spec/r1/poly-b"},
                {"assignee": "reviewer", "label": "poly-c", "worktree_branch": "spec/r1/poly-c"},
            ],
            race_group_id="race-gnfs-01",
        )
        self.assertEqual(launched["race_group_id"], "race-gnfs-01")
        t_a, t_b, t_c = launched["tasks"]

        # 1. Candidate A fails verification -> emits negative episode, race stays open
        r_a = team.complete_task(
            self.state, t_a["id"], from_session="architect",
            summary="poly-a failed smoothness check",
            receipt={"checker": "ecpp_verify", "passed": False, "independent": True},
        )
        self.assertEqual(r_a["race_outcome"], "failed")
        self.assertFalse(team.race_status(self.state, "race-gnfs-01")["resolved"])

        # 2. Candidate B finishes with genuine verified receipt -> crowned winner, emits positive, supersedes C
        r_b = team.complete_task(
            self.state, t_b["id"], from_session="builder",
            summary="poly-b verified exact factor product",
            receipt={"checker": "ecpp_verify", "passed": True, "independent": True,
                     "metric": 1.0, "baseline_metric": 0.4},
        )
        self.assertEqual(r_b["race_outcome"], "winner")
        self.assertEqual(r_b["cancelled_siblings"], [t_c["id"]])
        self.assertEqual(r_b["episodes"][0]["role"], "positive")

        # 3. In-flight Candidate C finishes right after -> gracefully recorded as loser + preference negative!
        r_c = team.complete_task(
            self.state, t_c["id"], from_session="reviewer",
            summary="poly-c arrived second",
            receipt={"checker": "ecpp_verify", "passed": True, "independent": True, "metric": 0.9},
        )
        self.assertEqual(r_c["race_outcome"], "loser")
        self.assertEqual(r_c["episodes"][0]["role"], "negative")
        self.assertEqual(r_c["episodes"][0]["winner_task_id"], t_b["id"])

        rs = team.race_status(self.state, "race-gnfs-01")
        self.assertTrue(rs["resolved"])
        self.assertEqual(rs["winner_task_id"], t_b["id"])
        self.assertEqual(rs["winner_session"], "builder")
        self.assertEqual(rs["positive_episodes"], 1)
        self.assertEqual(rs["negative_episodes"], 2)

    def test_orchestrator_run_speculative_race_on_alpha_evolve_with_kv_invariance(self):
        team.apply_template(self.state, "alpha_evolve", provision_instances=False)

        def factory(_sd, _model):
            def responder(messages, _n):
                u = messages[1]["content"]
                if "agent session 'gpu-bench-verifier'" in u:
                    return {"content": "KERNEL_VARIANT_FAST_EXACT: tile=8192 speedup=3.8x"}
                return {"content": "KERNEL_VARIANT_DRIFT: tile=4096 approx_drift"}
            return ScriptedTeamClient(responder)

        def evaluator(task, turn):
            reply = turn.get("reply") or ""
            if "FAST_EXACT" in reply:
                return {
                    "checker": "freivalds_matmul", "passed": True, "independent": True,
                    "metric": 3.8, "baseline_metric": 1.0,
                    "detail": "bit-exact + 3.8x speedup",
                }
            return {
                "checker": "freivalds_matmul", "passed": False, "independent": True,
                "metric": 2.1, "baseline_metric": 1.0,
                "detail": "failed Freivalds check",
            }

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=2)
        race = orch.run_speculative_race(
            "Evolve Blackwell SMEM sieve kernel",
            candidates=[
                {"assignee": "correctness-auditor", "label": "drift-variant"},
                {"assignee": "gpu-bench-verifier", "label": "exact-variant"},
            ],
            evaluator=evaluator,
            parallel=False,
        )
        self.assertTrue(race["resolved"])
        self.assertEqual(race["winner_session"], "gpu-bench-verifier")
        self.assertEqual(race["positive_episodes"], 1)
        self.assertEqual(race["negative_episodes"], 1)
        self.assertTrue(race["kv_prefix_reuse"]["prefix_invariant"])
        self.assertEqual(race["kv_prefix_reuse"]["unique_prefixes"], 1)


class PingPongReceiptResetTests(Wave3DiscoveryCase):
    def test_daemon_ping_pong_resets_only_on_genuine_verified_receipts_and_caps_at_max(self):
        team.apply_template(self.state, "alpha_evolve", provision_instances=False)
        # Pre-create tasks and pause sessions so the daemon isolates task_completed event handling cleanly
        t_unv = team.create_task(self.state, title="Unverified note", assignee="gpu-bench-verifier")["task"]
        t_fail = team.create_task(self.state, title="Failed check", assignee="correctness-auditor")["task"]
        t_ok = team.create_task(self.state, title="Verified ECPP proof", assignee="correctness-auditor")["task"]
        t_cap = team.create_task(self.state, title="Post-cap proof", assignee="gpu-bench-verifier")["task"]
        for sname in ("kernel-proposer", "gpu-bench-verifier", "correctness-auditor"):
            team.pause_session(self.state, sname)

        orch = team_runner.TeamOrchestrator(
            self.state,
            client_factory=lambda _sd, _m: ScriptedTeamClient(lambda _msgs, _n: {"content": "ack"}),
        )
        orch.start()
        self.addCleanup(orch.stop)

        # Saturate chatter counter to PING_PONG_LIMIT
        orch._consecutive_chatter = team_runner.PING_PONG_LIMIT

        # 1. Unverified completion does NOT reset chatter counter
        team.complete_task(
            self.state, t_unv["id"], from_session="gpu-bench-verifier",
            summary="No receipt attached", verified=False,
        )
        time.sleep(0.15)
        self.assertEqual(orch.runner_status()["receipt_resets"], 0)
        self.assertEqual(orch.runner_status()["consecutive_chatter"], team_runner.PING_PONG_LIMIT)

        # 2. Failed receipt does NOT reset chatter counter
        team.complete_task(
            self.state, t_fail["id"], from_session="correctness-auditor",
            summary="Check failed",
            receipt={"checker": "ecpp_verify", "passed": False, "independent": True},
        )
        time.sleep(0.15)
        self.assertEqual(orch.runner_status()["receipt_resets"], 0)
        self.assertEqual(orch.runner_status()["consecutive_chatter"], team_runner.PING_PONG_LIMIT)

        # 3. Genuine verified receipt DOES reset chatter counter cleanly
        team.complete_task(
            self.state, t_ok["id"], from_session="correctness-auditor",
            summary="ECPP certificate verified",
            receipt={"checker": "ecpp_verify", "passed": True, "independent": True, "metric": 1.0},
            episode_emit=True,
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and orch.runner_status()["receipt_resets"] < 1:
            time.sleep(0.05)
        st = orch.runner_status()
        self.assertEqual(st["receipt_resets"], 1)
        self.assertEqual(st["verified_receipts_seen"], 1)
        self.assertEqual(st["consecutive_chatter"], 0)

        # 4. Once receipt_resets hits MAX_RECEIPT_RESETS, further receipts respect the hard cap
        orch._receipt_resets = team_runner.MAX_RECEIPT_RESETS
        orch._consecutive_chatter = team_runner.PING_PONG_LIMIT
        team.complete_task(
            self.state, t_cap["id"], from_session="gpu-bench-verifier",
            summary="Verified after cap",
            receipt={"checker": "freivalds_matmul", "passed": True, "independent": True},
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and orch.runner_status()["verified_receipts_seen"] < 2:
            time.sleep(0.05)
        st2 = orch.runner_status()
        self.assertEqual(st2["receipt_resets"], team_runner.MAX_RECEIPT_RESETS)
        self.assertEqual(st2["consecutive_chatter"], team_runner.PING_PONG_LIMIT)

    def test_run_mission_ping_pong_triggers_on_pure_chatter_and_resets_on_verified_receipt(self):
        team.apply_template(self.state, "flat_trio", provision_instances=False)
        # Pure chatter (no task completion, constant @mentions back and forth) hits ping_pong_guard
        def chatter_factory(_sd, _m):
            def responder(messages, _n):
                u = messages[1]["content"]
                if "agent session 'architect'" in u:
                    return {"content": "Still debating @builder"}
                if "agent session 'builder'" in u:
                    return {"content": "Counterpoint @architect"}
                return {"content": "Noted"}
            return ScriptedTeamClient(responder)

        # Keep mission root task claimed by an external reviewer so peers just chatter
        orch = team_runner.TeamOrchestrator(self.state, client_factory=chatter_factory, max_workers=2)
        with mock.patch.object(team_runner, "PING_PONG_LIMIT", 2):
            # Force no auto-completion by completing inside round? Easier: have mission inject a verified receipt in round 2!
            round_counter = {"n": 0}
            t_target = team.create_task(self.state, title="Background proof", assignee="reviewer")["task"]

            orig_step = orch.step_once

            def step_with_chatter(*args, **kwargs):
                round_counter["n"] += 1
                # Inject a genuine verified receipt on round 2 so chatter resets once!
                if round_counter["n"] == 2:
                    team.complete_task(
                        self.state, t_target["id"], from_session="reviewer",
                        summary="Verified mid-campaign",
                        receipt={"checker": "ecpp_verify", "passed": True, "independent": True},
                        episode_emit=True,
                    )
                return {"ok": True, "acted": 1, "sessions": ["architect"],
                        "turns": [{"ok": True, "session": "architect", "acted": True,
                                   "reply": "chat", "delegated": False,
                                   "kv_prefix": {"sha256": "aaaaaaaaaaaaaaaa"}}],
                        "topology": "flat"}

            orch.step_once = step_with_chatter
            report = orch.run_mission(
                "Campaign test", mode="flat", max_rounds=6, max_total_turns=12, max_receipt_resets=1,
            )
            _ = orig_step
            self.assertEqual(report["verified_receipts"], 1)
            self.assertEqual(report["receipt_resets"], 1)
            self.assertEqual(report["episodes_emitted"], 1)
            # Round 1: chatter=1; Round 2: verified receipt -> reset chatter=0; Round 3: chatter=1; Round 4: chatter=2 -> guard!
            self.assertEqual(report["rounds_run"], 4)
            self.assertEqual(report["stopped_reason"], "ping_pong_guard")


if __name__ == "__main__":
    unittest.main()
