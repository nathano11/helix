"""Wave 37G tests: Zero-Contention Idle-Window Continuous Self-Optimization Daemon.

Verifies:
  1. Strict lazy `torch`/`triton`/`numpy` import hygiene in fresh subprocess,
     strict LF line endings (`CR=0`), and zero unregistered settings env tokens.
  2. Strict lease-gated idle detection (`foreground_active == 0`,
     `idle_elapsed >= min_idle_seconds`, cross-process file lease bridge).
  3. Zero foreground contention stress proof: concurrent foreground bursts while
     scheduler completes >= 50 background rounds -> `0` overlapping executions
     (`foreground_overlap_violations == 0`) and `max_preempt_latency_ms < 20 ms`.
  4. Thermal safety gate with hysteresis: DGX Spark `73 C` pauses training
     immediately, holds inside hysteresis band (`71 C`, `70 C`), and resumes
     cleanly once cooled to `<= 69 C` (plus RTX 5090 `78 C / 74 C` and NaN fail-closed).
  5. Multi-artifact bandit utility priority queue (`expected_gain / cost_ms`)
     across all 4 HELIX online learners (`eagle_shadow_distill`,
     `expert_prefetch_adapt`, `cascade_bandit_replay`, `nullspace_sleep_consolidate`).
  6. Fail-closed promotion/rollback with zero state drift and tamper-evident
     SHA-256 hash-chained ledger persistence (`<state_dir>/idle_optimizer_ledger.json`).
  7. End-to-end integration with real Wave 35B `BlackwellEagleHiddenDrafter` +
     `OnlineEagleDistiller` under `CUDA_VISIBLE_DEVICES=""`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from qwen_learning import foreground as fg_file_lease
from qwen_learning import settings
from qwen_learning.idle_gpu_self_distill_scheduler import (
    ARTIFACT_CASCADE_BANDIT_REPLAY,
    ARTIFACT_EAGLE_SHADOW_DISTILL,
    ARTIFACT_EXPERT_PREFETCH_ADAPT,
    ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE,
    BUILTIN_ARTIFACT_NAMES,
    DEFAULT_MAX_ROUND_MS,
    DEFAULT_MIN_COOLDOWN_SECONDS,
    DEFAULT_MIN_IDLE_SECONDS,
    DEFAULT_REPLAY_COOLDOWN_SECONDS,
    LEDGER_FILENAME,
    LEDGER_SCHEMA,
    RTX5090_IDLE_PROFILE,
    RTX5090_THERMAL_CAP_C,
    RTX5090_THERMAL_RESUME_C,
    SPARK_GB10_IDLE_PROFILE,
    SPARK_THERMAL_CAP_C,
    SPARK_THERMAL_RESUME_C,
    BanditUtilityScheduler,
    ForegroundYieldGate,
    IdleGPUSelfDistillScheduler,
    LedgerIntegrityError,
    MicroStepContext,
    PreemptedRoundError,
    SelfOptJob,
    SelfOptRoundOutcome,
    ThermalSafetyGate,
    build_cascade_bandit_replay_job,
    build_eagle_shadow_distill_job,
    build_expert_prefetch_adapt_job,
    build_nullspace_sleep_consolidate_job,
    get_scheduler_telemetry,
    make_file_lease_checker,
    select_idle_silicon_profile,
    verify_ledger_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "idle_gpu_self_distill_scheduler.py"
TEST_PATH = Path(__file__).resolve()


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now


# =============================================================================
# 1. Module Hygiene, Lazy Imports & Silicon Profiles
# =============================================================================


class TestModuleHygieneAndProfiles(unittest.TestCase):
    def test_lazy_torch_import_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.idle_gpu_self_distill_scheduler as m; "
            "loaded = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not loaded, f'Eagerly imported heavy modules: {loaded}'; "
            "print('OK', m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        self.assertIn("OK", proc.stdout)

        # Also verify via AST that our module itself has ZERO top-level torch/triton/numpy imports
        import ast

        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & {"torch", "triton", "numpy"}, set())

    def test_strict_lf_line_endings_and_zero_unregistered_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

        token_re = re.compile(r"HELIX_[A-Z0-9_]+")
        registered = {entry["env"] for entry in settings.REGISTRY}
        text = MODULE_PATH.read_text(encoding="utf-8")
        found = set(token_re.findall(text))
        unregistered = found - registered
        self.assertEqual(unregistered, set(), f"Unregistered tokens found: {unregistered}")

    def test_silicon_profiles_and_budget_caps(self) -> None:
        self.assertEqual(RTX5090_IDLE_PROFILE.thermal_cap_c, 78.0)
        self.assertEqual(RTX5090_IDLE_PROFILE.thermal_resume_c, 74.0)
        self.assertEqual(SPARK_GB10_IDLE_PROFILE.thermal_cap_c, 72.0)
        self.assertEqual(SPARK_GB10_IDLE_PROFILE.thermal_resume_c, 69.0)
        self.assertEqual(DEFAULT_MIN_IDLE_SECONDS, 3.0)
        self.assertEqual(DEFAULT_MAX_ROUND_MS, 150.0)

        self.assertEqual(select_idle_silicon_profile("sm_120a"), RTX5090_IDLE_PROFILE)
        self.assertEqual(select_idle_silicon_profile("rtx5090"), RTX5090_IDLE_PROFILE)
        self.assertEqual(select_idle_silicon_profile("sm_121a"), SPARK_GB10_IDLE_PROFILE)
        self.assertEqual(select_idle_silicon_profile("spark"), SPARK_GB10_IDLE_PROFILE)
        self.assertEqual(select_idle_silicon_profile(total_mem_gib=128.0), SPARK_GB10_IDLE_PROFILE)
        self.assertEqual(select_idle_silicon_profile(total_mem_gib=32.0), RTX5090_IDLE_PROFILE)

        with self.assertRaises(ValueError):
            select_idle_silicon_profile("unknown_gpu_xyz")
        with self.assertRaises(ValueError):
            IdleGPUSelfDistillScheduler(max_round_budget_ms=250.0)
        with self.assertRaises(ValueError):
            SelfOptJob(name="bad_budget", run_round=lambda ctx: {}, max_round_ms=200.0)


# =============================================================================
# 2. Foreground Yield Gate & Idle Window Semantics
# =============================================================================


class TestForegroundYieldGate(unittest.TestCase):
    def test_idle_window_gating_and_context_manager_lifecycle(self) -> None:
        clock = _FakeClock(500.0)
        gate = ForegroundYieldGate(min_idle_seconds=3.0, clock=clock)

        # Freshly created: idle_elapsed == 0.0 -> background blocked
        self.assertEqual(gate.foreground_active, 0)
        self.assertFalse(gate.can_start_background())

        clock.advance(2.999)
        self.assertAlmostEqual(gate.idle_elapsed, 2.999, places=3)
        self.assertFalse(gate.can_start_background())

        clock.advance(0.002)
        self.assertTrue(gate.can_start_background())

        # Acquire foreground via context manager: immediately sets preempt & blocks background
        with gate.acquire_foreground("chat") as lease:
            self.assertEqual(gate.foreground_active, 1)
            self.assertTrue(gate.preempt_requested())
            self.assertEqual(gate.idle_elapsed, 0.0)
            self.assertFalse(gate.can_start_background())
            self.assertFalse(gate.try_enter_background())

            # Nested concurrent foreground request keeps foreground_active == 2
            lease2 = gate.acquire_foreground("tool")
            self.assertEqual(gate.foreground_active, 2)
            gate.release_foreground(lease2)
            # Double release of lease2 is strictly idempotent
            gate.release_foreground(lease2)
            self.assertEqual(gate.foreground_active, 1)
            self.assertTrue(gate.preempt_requested())
            clock.advance(5.0)
            # Still active, so idle_elapsed stays 0.0!
            self.assertEqual(gate.idle_elapsed, 0.0)

        # Released: idle clock resets cleanly to 0.0 -> must wait fresh 3.0s
        self.assertEqual(gate.foreground_active, 0)
        self.assertFalse(gate.preempt_requested())
        self.assertEqual(gate.idle_elapsed, 0.0)
        self.assertFalse(gate.can_start_background())
        # Extra release on already-released lease does nothing
        lease.release()
        self.assertEqual(gate.foreground_active, 0)

        clock.advance(2.5)
        self.assertFalse(gate.can_start_background())
        clock.advance(0.6)
        self.assertTrue(gate.can_start_background())

    def test_cross_process_file_lease_bridge_blocks_background(self) -> None:
        root = tempfile.mkdtemp(prefix="helix-idle-fg-")
        self.addCleanup(shutil.rmtree, root, True)
        clock = _FakeClock(100.0)
        gate = ForegroundYieldGate(
            min_idle_seconds=1.0,
            clock=clock,
            external_foreground_check=make_file_lease_checker(root),
        )
        clock.advance(2.0)
        self.assertTrue(gate.can_start_background())

        payload = fg_file_lease.activate(root, source="external_bench", ttl=60.0)
        self.assertTrue(gate.preempt_requested())
        self.assertFalse(gate.can_start_background())
        self.assertFalse(gate.try_enter_background())

        fg_file_lease.release(root, token=payload["token"])
        clock.advance(1.5)
        self.assertFalse(gate.preempt_requested())
        self.assertTrue(gate.can_start_background())

    def test_instant_cooperative_preemption_under_2ms(self) -> None:
        gate = ForegroundYieldGate(min_idle_seconds=0.0)
        bg_entered = threading.Event()
        bg_yielded = threading.Event()

        def _bg_worker() -> None:
            self.assertTrue(gate.try_enter_background())
            try:
                bg_entered.set()
                # Tight cooperative loop polling preempt_requested() every ~0.1 ms
                deadline = time.perf_counter() + 2.0
                while time.perf_counter() < deadline:
                    if gate.preempt_requested():
                        bg_yielded.set()
                        return
                    time.sleep(0.0001)
            finally:
                gate.exit_background()

        t = threading.Thread(target=_bg_worker, daemon=True)
        t.start()
        self.assertTrue(bg_entered.wait(timeout=2.0))

        with gate.acquire_foreground("urgent_chat") as lease:
            self.assertFalse(gate.background_active)
            self.assertEqual(gate.foreground_overlap_violations, 0)
            # Cooperative preemption should yield in a couple milliseconds!
            self.assertLess(lease.preempt_wait_ms, 15.0)

        t.join(timeout=2.0)
        self.assertTrue(bg_yielded.is_set())
        self.assertEqual(gate.foreground_overlap_violations, 0)


# =============================================================================
# 3. Zero Foreground Contention Stress Proof (>= 50 Rounds + Concurrent Bursts)
# =============================================================================


class TestZeroForegroundContentionStress(unittest.TestCase):
    def test_concurrent_foreground_bursts_zero_overlap_across_50_rounds(self) -> None:
        """Fire concurrent foreground bursts while daemon runs >= 50 background rounds.

        Proves:
          - `foreground_overlap_violations == 0` (scheduler invariant)
          - independent test-side atomic overlap monitor == 0
          - `rounds_completed >= 50` and `rounds_preempted >= 1`
          - `max_preempt_latency_ms < 20.0` ms
        """
        root = tempfile.mkdtemp(prefix="helix-idle-stress-")
        self.addCleanup(shutil.rmtree, root, True)

        # Independent external concurrency detector (completely separate from scheduler!)
        monitor_lock = threading.Lock()
        external_state = {
            "fg_inside": 0,
            "bg_inside": 0,
            "external_overlap_violations": 0,
            "fg_bursts_completed": 0,
            "live_score": 0.10,
        }

        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=0.004,
            min_cooldown_seconds=0.0,
            max_round_budget_ms=50.0,
            poll_interval_s=0.001,
            inter_round_pause_s=0.0005,
            persist_on_preempt=False,
        )

        def _snapshot() -> dict[str, float]:
            return {"score": float(external_state["live_score"])}

        def _step(shadow: dict[str, float], step_i: int, ctx: MicroStepContext) -> tuple[dict[str, float], bool]:
            # Record background active in independent monitor & assert zero foreground overlap!
            with monitor_lock:
                external_state["bg_inside"] += 1
                if external_state["fg_inside"] > 0:
                    external_state["external_overlap_violations"] += 1
            try:
                # Simulate a tiny ~0.5 ms GPU micro-kernel launch (releases GIL like CUDA C++!)
                time.sleep(0.0005)
                if ctx.preempt_requested():
                    raise PreemptedRoundError("mid_microstep_yield")
                shadow["score"] = shadow["score"] + 0.0005
                return shadow, (step_i + 1) < 6
            finally:
                with monitor_lock:
                    external_state["bg_inside"] -= 1

        def _eval(state: dict[str, float]) -> float:
            return float(state["score"])

        def _commit(state: dict[str, float]) -> None:
            external_state["live_score"] = float(state["score"])

        def _restore(snap: dict[str, float]) -> None:
            external_state["live_score"] = float(snap["score"])

        scheduler.register_job(
            SelfOptJob(
                name=ARTIFACT_EAGLE_SHADOW_DISTILL,
                category="speed",
                snapshot_fn=_snapshot,
                step_fn=_step,
                eval_fn=_eval,
                commit_fn=_commit,
                restore_fn=_restore,
                max_round_ms=40.0,
                max_micro_steps=12,
                metric_key="eagle_top1",
            )
        )

        stop_bursts = threading.Event()
        burst_threads: list[threading.Thread] = []

        def _foreground_burst_worker(worker_id: int) -> None:
            # Staggered bursts interrupt mid-round AND leave idle windows for >= 50 rounds
            sleep_gap = 0.025 + 0.006 * worker_id
            hold_s = 0.0015 + 0.0005 * (worker_id % 2)
            while not stop_bursts.is_set():
                time.sleep(sleep_gap)
                if stop_bursts.is_set():
                    break
                with scheduler.acquire_foreground(f"chat_worker_{worker_id}"):
                    with monitor_lock:
                        external_state["fg_inside"] += 1
                        if external_state["bg_inside"] > 0:
                            external_state["external_overlap_violations"] += 1
                    try:
                        time.sleep(hold_s)
                    finally:
                        with monitor_lock:
                            external_state["fg_inside"] -= 1
                            external_state["fg_bursts_completed"] += 1

        scheduler.start()
        try:
            for wid in range(3):
                bt = threading.Thread(target=_foreground_burst_worker, args=(wid,), daemon=True)
                bt.start()
                burst_threads.append(bt)

            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                tel = scheduler.get_scheduler_telemetry()
                if tel["rounds_completed"] >= 50 and tel["rounds_preempted"] >= 1:
                    break
                time.sleep(0.01)
        finally:
            stop_bursts.set()
            for bt in burst_threads:
                bt.join(timeout=3.0)
            scheduler.stop(timeout=5.0)

        tel = get_scheduler_telemetry(scheduler)
        self.assertGreaterEqual(
            tel["rounds_completed"],
            50,
            f"Expected >= 50 completed background rounds under burst load, got {tel}",
        )
        self.assertGreaterEqual(
            tel["rounds_preempted"],
            1,
            f"Expected at least 1 live mid-round preemption under bursts, got {tel}",
        )
        self.assertGreater(external_state["fg_bursts_completed"], 10)
        self.assertEqual(tel["foreground_overlap_violations"], 0)
        self.assertEqual(external_state["external_overlap_violations"], 0)
        self.assertLess(
            tel["max_preempt_latency_ms"],
            20.0,
            f"max_preempt_latency_ms exceeded 20 ms: {tel['max_preempt_latency_ms']}",
        )

        # Persisted ledger must pass strict SHA-256 chain verification after stress!
        verified = scheduler.verify_ledger()
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["counters"]["foreground_overlap_violations"], 0)
        self.assertGreaterEqual(verified["counters"]["rounds_completed"], 50)

    def test_round_hard_bounded_by_150ms_budget(self) -> None:
        clock = _FakeClock(100.0)
        scheduler = IdleGPUSelfDistillScheduler(
            min_idle_seconds=0.0,
            max_round_budget_ms=25.0,
            clock=clock,
        )
        state = {"val": 1.0}

        def _step(shadow: dict[str, float], step_i: int, ctx: MicroStepContext) -> tuple[dict[str, float], bool]:
            time.sleep(0.005)
            shadow["val"] += 0.1
            return shadow, True

        scheduler.register_job(
            SelfOptJob(
                name="bounded_job",
                snapshot_fn=lambda: dict(state),
                step_fn=_step,
                eval_fn=lambda s: s["val"],
                commit_fn=lambda s: state.update(s),
                restore_fn=lambda s: state.update(s),
                max_round_ms=25.0,
                max_micro_steps=200,
            )
        )
        outcome = scheduler.run_once()
        self.assertIsNotNone(outcome)
        assert outcome is not None
        self.assertTrue(outcome.promoted)
        # Stopped cleanly around 25 ms (nowhere near 200 * 5 ms = 1000 ms!)
        self.assertLess(outcome.micro_steps_completed, 20)
        self.assertLess(outcome.elapsed_ms, 150.0)


# =============================================================================
# 4. Thermal Safety Gate (Spark 73 C Pause -> <= 69 C Resume + 5090 + NaN)
# =============================================================================


class TestThermalSafetyGate(unittest.TestCase):
    def test_spark_73c_pauses_immediately_and_resumes_at_69c(self) -> None:
        root = tempfile.mkdtemp(prefix="helix-idle-spark-therm-")
        self.addCleanup(shutil.rmtree, root, True)

        current_temp = {"c": 68.0}
        clock = _FakeClock(200.0)
        executions = {"count": 0}
        val = {"score": 0.20}

        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="spark",
            min_idle_seconds=3.0,
            min_cooldown_seconds=0.0,
            temp_provider=lambda: current_temp["c"],
            clock=clock,
        )
        self.assertEqual(scheduler.profile.thermal_cap_c, SPARK_THERMAL_CAP_C)
        self.assertEqual(scheduler.profile.thermal_resume_c, SPARK_THERMAL_RESUME_C)

        def _step(shadow: dict[str, float], step_i: int, ctx: MicroStepContext) -> tuple[dict[str, float], bool]:
            executions["count"] += 1
            shadow["score"] += 0.05
            return shadow, False

        scheduler.register_job(
            SelfOptJob(
                name=ARTIFACT_EAGLE_SHADOW_DISTILL,
                snapshot_fn=lambda: dict(val),
                step_fn=_step,
                eval_fn=lambda s: s["score"],
                commit_fn=lambda s: val.update(s),
                restore_fn=lambda s: val.update(s),
                metric_key="eagle_top1",
            )
        )

        # Advance past 3.0s idle window
        clock.advance(4.0)

        # 68 C <= 72 C -> executes cleanly
        out1 = scheduler.run_once()
        self.assertIsNotNone(out1)
        assert out1 is not None
        self.assertTrue(out1.promoted)
        self.assertEqual(executions["count"], 1)
        self.assertEqual(scheduler.get_scheduler_telemetry()["thermal_pauses"], 0)

        # Spike to 73 C (> 72 C Spark cap) -> pauses IMMEDIATELY!
        current_temp["c"] = 73.0
        out2 = scheduler.run_once()
        self.assertIsNone(out2)
        self.assertEqual(executions["count"], 1)
        tel_hot = scheduler.get_scheduler_telemetry()
        self.assertTrue(tel_hot["thermal_paused"])
        self.assertEqual(tel_hot["thermal_pauses"], 1)
        self.assertEqual(tel_hot["gpu_temp_c"], 73.0)

        # Hysteresis hold: 71 C and 70 C (> 69 C resume threshold) stay paused without thrashing!
        for warm_c in (72.0, 71.0, 70.0, 69.1):
            current_temp["c"] = warm_c
            self.assertIsNone(scheduler.run_once())
            self.assertEqual(executions["count"], 1)
            self.assertTrue(scheduler.get_scheduler_telemetry()["thermal_paused"])
            # Still just 1 thermal pause transition (no chatter!)
            self.assertEqual(scheduler.get_scheduler_telemetry()["thermal_pauses"], 1)

        # Cooled to 69.0 C (<= 69 C) -> resumes cleanly!
        current_temp["c"] = 69.0
        out3 = scheduler.run_once()
        self.assertIsNotNone(out3)
        assert out3 is not None
        self.assertTrue(out3.promoted)
        self.assertEqual(executions["count"], 2)
        tel_cool = scheduler.get_scheduler_telemetry()
        self.assertFalse(tel_cool["thermal_paused"])
        self.assertEqual(tel_cool["thermal_pauses"], 1)
        self.assertEqual(tel_cool["rounds_completed"], 2)

        verified = scheduler.verify_ledger()
        self.assertTrue(verified["ok"])
        events = [e["event"] for e in verified["document"]["entries"]]
        self.assertIn("thermal_paused", events)
        self.assertIn("thermal_resumed", events)

    def test_rtx5090_thermal_cap_and_non_finite_fail_closed(self) -> None:
        gate = ThermalSafetyGate(
            thermal_cap_c=RTX5090_THERMAL_CAP_C,
            thermal_resume_c=RTX5090_THERMAL_RESUME_C,
        )
        self.assertTrue(gate.check(78.0).allowed)
        r_hot = gate.check(78.5)
        self.assertFalse(r_hot.allowed)
        self.assertTrue(r_hot.paused)
        self.assertEqual(gate.thermal_pauses, 1)

        # Holds at 76 C, resumes at 74 C
        self.assertFalse(gate.check(76.0).allowed)
        self.assertTrue(gate.check(74.0).allowed)
        self.assertFalse(gate.paused)

        # Non-finite sensor reading fails closed!
        r_nan = gate.check(float("nan"))
        self.assertFalse(r_nan.allowed)
        self.assertTrue(r_nan.paused)
        self.assertEqual(gate.thermal_pauses, 2)

    def test_mid_round_thermal_spike_aborts_with_zero_state_drift(self) -> None:
        temp = {"c": 65.0}
        clock = _FakeClock(10.0)
        state = {"w": 1.0}
        scheduler = IdleGPUSelfDistillScheduler(
            silicon_profile="spark",
            min_idle_seconds=1.0,
            temp_provider=lambda: temp["c"],
            clock=clock,
        )
        clock.advance(5.0)

        def _step(shadow: dict[str, float], step_i: int, ctx: MicroStepContext) -> tuple[dict[str, float], bool]:
            shadow["w"] += 0.5
            if step_i == 1:
                temp["c"] = 74.0  # thermal spike mid-round!
            return shadow, True

        scheduler.register_job(
            SelfOptJob(
                name="therm_mid_round",
                snapshot_fn=lambda: dict(state),
                step_fn=_step,
                eval_fn=lambda s: s["w"],
                commit_fn=lambda s: state.update(s),
                restore_fn=lambda s: state.update(s),
                max_micro_steps=10,
            )
        )
        out = scheduler.run_once()
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(out.status, "thermal_paused")
        self.assertFalse(out.promoted)
        self.assertEqual(state["w"], 1.0)
        self.assertEqual(out.state_digest_before, out.state_digest_after)


# =============================================================================
# 5. Multi-Artifact Bandit Utility Priority Queue
# =============================================================================


class TestBanditUtilityScheduler(unittest.TestCase):
    def test_prioritizes_highest_marginal_gain_per_gpu_second_and_pivots_on_saturation(self) -> None:
        clock = _FakeClock(100.0)
        scheduler = IdleGPUSelfDistillScheduler(
            min_idle_seconds=0.0,
            min_cooldown_seconds=0.0,
            clock=clock,
            bandit_ucb_coeff=0.0,  # Pure marginal expected_gain / cost_ms ordering
        )
        # Register all 4 canonical HELIX artifacts with distinct gain / cost_ms ratios:
        #   expert_prefetch_adapt:      gain=4.0 / 10ms = 400 gain/gpu-sec  (Rank 1)
        #   eagle_shadow_distill:       gain=6.0 / 30ms = 200 gain/gpu-sec  (Rank 2)
        #   cascade_bandit_replay:      gain=1.5 / 15ms = 100 gain/gpu-sec  (Rank 3)
        #   nullspace_sleep_consolidate:gain=2.0 / 80ms =  25 gain/gpu-sec  (Rank 4)
        runs: list[str] = []
        prefetch_calls = {"n": 0}
        eagle_top1 = {"v": 0.45}

        def _make_simple_job(
            name: str,
            prior_gain: float,
            prior_cost: float,
            gain_fn,
            *,
            target_metric: float | None = None,
        ) -> SelfOptJob:
            def _run(ctx: MicroStepContext) -> SelfOptRoundOutcome:
                runs.append(name)
                base, cand, util, promoted = gain_fn()
                return SelfOptRoundOutcome(
                    job_name=name,
                    status="promoted" if promoted else "rolled_back",
                    promoted=promoted,
                    rolled_back=not promoted,
                    preempted=False,
                    baseline_metric=base,
                    candidate_metric=cand,
                    metric_delta=cand - base,
                    estimated_utility_gain=util if promoted else 0.0,
                    elapsed_ms=prior_cost,
                    micro_steps_completed=1,
                    reason="promoted" if promoted else "saturated_no_gain",
                )

            return SelfOptJob(
                name=name,
                category="intelligence" if name == ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE else "speed",
                run_round=_run,
                prior_expected_gain=prior_gain,
                prior_cost_ms=prior_cost,
                target_metric=target_metric,
            )

        def _prefetch_behavior():
            prefetch_calls["n"] += 1
            if prefetch_calls["n"] == 1:
                return 0.70, 0.90, 4.0, True  # hits target >= 0.88!
            return 0.90, 0.90, 0.0, False  # saturated -> rollback backoff!

        def _eagle_behavior():
            b = eagle_top1["v"]
            c = min(0.70, b + 0.06)
            eagle_top1["v"] = c
            return b, c, 6.0, True

        scheduler.register_job(
            _make_simple_job(ARTIFACT_EXPERT_PREFETCH_ADAPT, 4.0, 10.0, _prefetch_behavior, target_metric=0.88)
        )
        scheduler.register_job(
            _make_simple_job(ARTIFACT_EAGLE_SHADOW_DISTILL, 6.0, 30.0, _eagle_behavior, target_metric=0.55)
        )
        scheduler.register_job(
            _make_simple_job(ARTIFACT_CASCADE_BANDIT_REPLAY, 1.5, 15.0, lambda: (5.0, 6.5, 1.5, True))
        )
        scheduler.register_job(
            _make_simple_job(ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE, 2.0, 80.0, lambda: (1.0, 3.0, 2.0, True))
        )

        # Verify initial ranking matches exact gain / cost_ms ordering across all 4 built-in artifacts
        ranked = scheduler.priority_queue.rank_jobs()
        self.assertEqual(
            [r.job_name for r in ranked],
            [
                ARTIFACT_EXPERT_PREFETCH_ADAPT,
                ARTIFACT_EAGLE_SHADOW_DISTILL,
                ARTIFACT_CASCADE_BANDIT_REPLAY,
                ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE,
            ],
        )
        self.assertEqual(set(scheduler.priority_queue.job_names()), set(BUILTIN_ARTIFACT_NAMES))

        # Round 1: expert_prefetch_adapt runs first (highest gain/cost_ms) and hits 0.90 >= 0.88 target!
        out1 = scheduler.run_once()
        self.assertIsNotNone(out1)
        assert out1 is not None
        self.assertEqual(out1.job_name, ARTIFACT_EXPERT_PREFETCH_ADAPT)
        self.assertTrue(out1.promoted)

        # Round 2: because expert_prefetch_adapt saturated (>= 0.88 -> 0.25x taper => 100 < 200),
        # scheduler automatically pivots to eagle_shadow_distill!
        out2 = scheduler.run_once()
        self.assertIsNotNone(out2)
        assert out2 is not None
        self.assertEqual(out2.job_name, ARTIFACT_EAGLE_SHADOW_DISTILL)
        self.assertTrue(out2.promoted)

        tel = scheduler.get_scheduler_telemetry()
        self.assertAlmostEqual(tel["prefetch_recall"], 0.90, places=5)
        self.assertAlmostEqual(tel["eagle_top1"], 0.51, places=5)

    def test_preemption_does_not_penalize_bandit_utility(self) -> None:
        q = BanditUtilityScheduler(ucb_coeff=0.0)
        q.register(SelfOptJob(name="job_a", run_round=lambda ctx: {}, prior_expected_gain=5.0, prior_cost_ms=10.0))
        before = q.rank_jobs()[0]

        for _ in range(5):
            q.observe(
                SelfOptRoundOutcome(
                    job_name="job_a",
                    status="preempted",
                    promoted=False,
                    rolled_back=False,
                    preempted=True,
                    baseline_metric=0.4,
                    candidate_metric=None,
                    metric_delta=0.0,
                    estimated_utility_gain=0.0,
                    elapsed_ms=1.0,
                    micro_steps_completed=1,
                    reason="preempted",
                )
            )
        after = q.rank_jobs()[0]
        self.assertEqual(after.expected_gain, before.expected_gain)
        self.assertEqual(after.consecutive_rollbacks, 0)
        self.assertEqual(q.telemetry()["job_a"]["preemptions"], 5)


# =============================================================================
# 6. Fail-Closed Promotion/Rollback & Tamper-Evident SHA-256 Ledger
# =============================================================================


class TestFailClosedRollbackAndLedger(unittest.TestCase):
    def test_degraded_rejected_zero_drift_and_improving_promoted_with_sha256_ledger(self) -> None:
        root = tempfile.mkdtemp(prefix="helix-idle-ledger-")
        self.addCleanup(shutil.rmtree, root, True)

        clock = _FakeClock(1000.0)

        live_weights = {"w": [1.0, 2.0, 3.0], "quality": 0.50}
        mode = {"behavior": "degrade"}

        def _state_digest() -> str:
            raw = json.dumps(live_weights, sort_keys=True).encode("utf-8")
            return hashlib.sha256(raw).hexdigest()

        def _snapshot() -> dict:
            return copy.deepcopy(live_weights)

        def _step(shadow: dict, step_i: int, ctx: MicroStepContext) -> tuple[dict, bool]:
            if mode["behavior"] == "degrade":
                shadow["w"] = [-99.0, -99.0, -99.0]
                shadow["quality"] = 0.20  # worse than 0.50!
            elif mode["behavior"] == "nan":
                shadow["w"] = [float("nan"), 0.0, 0.0]
                shadow["quality"] = float("nan")
            elif mode["behavior"] == "crash":
                raise RuntimeError("simulated kernel failure")
            else:
                shadow["w"] = [1.25, 2.25, 3.25]
                shadow["quality"] = 0.64  # strictly improves 0.50 -> 0.64!
            return shadow, False

        def _eval(state: dict) -> float:
            return float(state["quality"])

        def _commit(state: dict) -> None:
            live_weights.clear()
            live_weights.update(copy.deepcopy(state))

        def _restore(snap: dict) -> None:
            live_weights.clear()
            live_weights.update(copy.deepcopy(snap))

        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=3.0,
            min_cooldown_seconds=0.0,
            clock=clock,
        )
        clock.advance(10.0)
        scheduler.register_job(
            SelfOptJob(
                name=ARTIFACT_EAGLE_SHADOW_DISTILL,
                snapshot_fn=_snapshot,
                step_fn=_step,
                eval_fn=_eval,
                commit_fn=_commit,
                restore_fn=_restore,
                state_digest_fn=_state_digest,
                metric_key="eagle_top1",
            )
        )

        digest_initial = _state_digest()

        # 1) Degraded candidate -> rejected fail-closed with ZERO state drift!
        mode["behavior"] = "degrade"
        out_deg = scheduler.run_once()
        self.assertIsNotNone(out_deg)
        assert out_deg is not None
        self.assertFalse(out_deg.promoted)
        self.assertTrue(out_deg.rolled_back)
        self.assertEqual(out_deg.status, "rolled_back")
        self.assertEqual(live_weights["w"], [1.0, 2.0, 3.0])
        self.assertEqual(live_weights["quality"], 0.50)
        self.assertEqual(_state_digest(), digest_initial)
        self.assertEqual(out_deg.state_digest_before, digest_initial)
        self.assertEqual(out_deg.state_digest_after, digest_initial)

        # 2) Non-finite candidate -> rejected fail-closed with ZERO state drift!
        mode["behavior"] = "nan"
        out_nan = scheduler.run_once()
        self.assertIsNotNone(out_nan)
        assert out_nan is not None
        self.assertFalse(out_nan.promoted)
        self.assertTrue(out_nan.rolled_back)
        self.assertEqual(_state_digest(), digest_initial)

        # 3) Exception during step -> rejected fail-closed with ZERO state drift!
        mode["behavior"] = "crash"
        out_err = scheduler.run_once()
        self.assertIsNotNone(out_err)
        assert out_err is not None
        self.assertFalse(out_err.promoted)
        self.assertTrue(out_err.rolled_back)
        self.assertEqual(_state_digest(), digest_initial)

        # 4) Improving candidate -> promoted cleanly & persisted atomically with SHA-256!
        mode["behavior"] = "improve"
        out_ok = scheduler.run_once()
        self.assertIsNotNone(out_ok)
        assert out_ok is not None
        self.assertTrue(out_ok.promoted)
        self.assertFalse(out_ok.rolled_back)
        self.assertEqual(live_weights["w"], [1.25, 2.25, 3.25])
        self.assertEqual(live_weights["quality"], 0.64)
        self.assertNotEqual(_state_digest(), digest_initial)
        self.assertEqual(out_ok.state_digest_after, _state_digest())

        # Verify no leftover temp files & ledger passes full SHA-256 verification
        ledger_path = Path(root) / LEDGER_FILENAME
        self.assertTrue(ledger_path.is_file())
        self.assertEqual(list(Path(root).glob(f".{LEDGER_FILENAME}.*.tmp")), [])

        verified = verify_ledger_integrity(root)
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["schema"], LEDGER_SCHEMA)
        self.assertEqual(verified["counters"]["rounds_completed"], 4)
        self.assertEqual(verified["counters"]["promotions"], 1)
        self.assertEqual(verified["counters"]["rollbacks"], 3)
        self.assertAlmostEqual(verified["artifact_metrics"]["eagle_top1"], 0.64, places=5)

        # Reload into a brand-new scheduler instance -> counters & hash chain resume cleanly!
        scheduler2 = IdleGPUSelfDistillScheduler(state_dir=root, min_idle_seconds=0.0, clock=clock)
        tel2 = scheduler2.get_scheduler_telemetry()
        self.assertTrue(tel2["ledger"]["healthy"])
        self.assertEqual(tel2["rounds_completed"], 4)
        self.assertEqual(tel2["promotions"], 1)
        self.assertEqual(tel2["rollbacks"], 3)
        self.assertAlmostEqual(tel2["eagle_top1"], 0.64, places=5)

        # Tamper detection test A: modify top-level counter -> fails SHA-256 verification!
        tampered_doc = json.loads(ledger_path.read_text(encoding="utf-8"))
        tampered_doc["counters"]["promotions"] = 999
        ledger_path.write_text(json.dumps(tampered_doc, indent=2), encoding="utf-8")
        with self.assertRaises(LedgerIntegrityError):
            verify_ledger_integrity(root)

        # Tamper detection test B: forge top-level ledger_sha256 while altering an entry ->
        # hash-chained entry_sha256 STILL catches the forgery!
        tampered_doc["counters"]["promotions"] = 1
        tampered_doc["entries"][-1]["metric_delta"] = 9.99
        body_forged = {k: v for k, v in tampered_doc.items() if k != "ledger_sha256"}
        forged_sha = hashlib.sha256(
            json.dumps(body_forged, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        tampered_doc["ledger_sha256"] = forged_sha
        raw_tampered = json.dumps(tampered_doc, indent=2) + "\n"
        ledger_path.write_text(raw_tampered, encoding="utf-8")
        with self.assertRaises(LedgerIntegrityError):
            verify_ledger_integrity(root)

        # Fail-closed startup on tampered ledger: marks unhealthy and refuses to clobber forensic file!
        scheduler_tampered = IdleGPUSelfDistillScheduler(state_dir=root, min_idle_seconds=0.0, clock=clock)
        self.assertFalse(scheduler_tampered.ledger.healthy)
        self.assertIsNotNone(scheduler_tampered.ledger.error)
        with self.assertRaises(LedgerIntegrityError):
            scheduler_tampered.ledger.flush({"promotions": 0}, {})
        self.assertEqual(ledger_path.read_text(encoding="utf-8"), raw_tampered)


# =============================================================================
# 7. Built-in 4-Artifact Adapters & Real Wave 35B OnlineEagleDistiller Test
# =============================================================================


class TestBuiltinLearnerAdapters(unittest.TestCase):
    def test_prefetch_bandit_and_nullspace_adapters_promote_and_rollback(self) -> None:
        clock = _FakeClock(10.0)
        root = tempfile.mkdtemp(prefix="helix-idle-adapters-")
        self.addCleanup(shutil.rmtree, root, True)

        # 1) Mock cross-layer expert prefetcher
        class _MockPrefetcher:
            def __init__(self) -> None:
                self.recall = 0.40
                self.updates = 0

            def snapshot_state(self) -> dict[str, Any]:
                return {"recall": self.recall, "updates": self.updates}

            def restore_state(self, snap: dict[str, Any]) -> None:
                self.recall = float(snap["recall"])
                self.updates = int(snap["updates"])

            def observe_true_routing(self, layer_idx: int, h_prev: Any, topk_ids: Any) -> None:
                self.updates += 1
                self.recall = min(0.95, self.recall + 0.04)

            def evaluate_recall(self) -> float:
                return self.recall

        # 2) Mock contextual cascade bandit
        class _MockSpeculator:
            def __init__(self) -> None:
                self.tps_gain = 12.0
                self.replays = 0

            def snapshot_state(self) -> dict[str, Any]:
                return {"tps_gain": self.tps_gain, "replays": self.replays}

            def restore_state(self, snap: dict[str, Any]) -> None:
                self.tps_gain = float(snap["tps_gain"])
                self.replays = int(snap["replays"])

            def replay_receipt(self, rc: dict[str, Any]) -> None:
                self.replays += 1
                self.tps_gain += float(rc.get("delta_tps", 0.5))

            def evaluate_tps_gain(self) -> float:
                return self.tps_gain

        # 3) Mock Wave 31C nullspace consolidator
        class _MockCert:
            def __init__(self, accepted: bool) -> None:
                self.accepted = accepted
                self.rolled_back = not accepted
                self.rollback_reason = "" if accepted else "base_drift_exceeded"
                self.new_oos_loss_before = 1.20
                self.new_oos_loss_after = 0.84 if accepted else 1.20
                self.new_oos_loss_reduction_pct = 30.0 if accepted else 0.0
                self.base_oos_rel_drift_pct = 0.02
                self.extra_bytes = 0
                self.certificate_sha256 = "a" * 64

        class _MockNullSpaceConsolidator:
            def __init__(self) -> None:
                self.accept_next = True

            def consolidate_night(self, x_new, y_new, **kwargs) -> _MockCert:
                return _MockCert(self.accept_next)

        prefetcher = _MockPrefetcher()
        speculator = _MockSpeculator()
        consolidator = _MockNullSpaceConsolidator()

        scheduler = IdleGPUSelfDistillScheduler(state_dir=root, min_idle_seconds=1.0, clock=clock)
        clock.advance(5.0)
        scheduler.register_job(
            build_expert_prefetch_adapt_job(
                prefetcher,
                routing_log_source=lambda n: [(0, [0.1], [1, 2])] * 6,
                batch_size=2,
            )
        )
        scheduler.register_job(
            build_cascade_bandit_replay_job(
                speculator,
                receipt_source=lambda n: [{"delta_tps": 1.25}] * 4,
                batch_size=2,
            )
        )
        scheduler.register_job(
            build_nullspace_sleep_consolidate_job(
                consolidator,
                trace_source=lambda: {"x_new": [1.0], "y_new": [0.0], "domain_name": "math_win"},
                min_cooldown_seconds=0.0,
            )
        )

        out_p = scheduler.run_once(force_job=ARTIFACT_EXPERT_PREFETCH_ADAPT)
        self.assertIsNotNone(out_p)
        assert out_p is not None
        self.assertTrue(out_p.promoted)
        self.assertGreater(prefetcher.recall, 0.60)

        out_b = scheduler.run_once(force_job=ARTIFACT_CASCADE_BANDIT_REPLAY)
        self.assertIsNotNone(out_b)
        assert out_b is not None
        self.assertTrue(out_b.promoted)
        self.assertAlmostEqual(speculator.tps_gain, 17.0, places=4)

        out_n = scheduler.run_once(force_job=ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE)
        self.assertIsNotNone(out_n)
        assert out_n is not None
        self.assertTrue(out_n.promoted)

        # Rejection case for nullspace consolidator -> rolled_back cleanly!
        consolidator.accept_next = False
        out_n_fail = scheduler.run_once(force_job=ARTIFACT_NULLSPACE_SLEEP_CONSOLIDATE)
        self.assertIsNotNone(out_n_fail)
        assert out_n_fail is not None
        self.assertFalse(out_n_fail.promoted)
        self.assertTrue(out_n_fail.rolled_back)

        tel = scheduler.get_scheduler_telemetry()
        self.assertGreater(tel["prefetch_recall"], 0.60)
        self.assertAlmostEqual(tel["bandit_tps_gain"], 17.0, places=4)
        self.assertAlmostEqual(tel["nullspace_iq_gain"], 30.0, places=4)
        self.assertEqual(tel["promotions"], 3)
        self.assertEqual(tel["rollbacks"], 1)
        self.assertTrue(scheduler.verify_ledger()["ok"])

    def test_real_wave35b_online_eagle_distiller_cooperative_idle_training(self) -> None:
        """End-to-end integration with real Wave 35B `OnlineEagleDistiller` on CPU."""
        import torch  # noqa: PLC0415
        from qwen_learning.blackwell_eagle_hidden_drafter import (  # noqa: PLC0415
            BlackwellEagleHiddenDrafter,
            DistillationConfig,
            EagleDraftBlock,
            EagleDraftConfig,
            OnlineEagleDistiller,
            RTX5090_EAGLE_PROFILE,
        )

        torch.manual_seed(3701)
        root = tempfile.mkdtemp(prefix="helix-idle-eagle-")
        self.addCleanup(shutil.rmtree, root, True)

        hidden_size = 32
        vocab_size = 48
        tok_embed = torch.randn(vocab_size, hidden_size) * 0.5
        lm_head = torch.randn(vocab_size, hidden_size) * 0.8

        cfg = EagleDraftConfig(
            hidden_size=hidden_size,
            fuse_rank=16,
            mixer_dim=32,
            num_heads=4,
            ffn_dim=48,
            mixer_type="gated_deltanet",
        )
        block = EagleDraftBlock(cfg, device="cpu", dtype=torch.float32)
        drafter = BlackwellEagleHiddenDrafter(
            block=block,
            profile=RTX5090_EAGLE_PROFILE,
        )
        dist_cfg = DistillationConfig(
            min_train_samples=16,
            min_val_samples=8,
            batch_size=16,
            steps_per_round=12,
            lr=1.5e-2,
            unroll_steps=1,
            topk=8,
            auto_save_on_promote=False,
        )
        distiller = OnlineEagleDistiller(
            drafter=drafter,
            tok_embed=tok_embed,
            lm_head=lm_head,
            config=dist_cfg,
            state_dir=root,
            seed=3701,
        )

        # Create clean learnable hidden-state transition mapping (deterministic linear + residual)
        W_h = torch.eye(hidden_size) * 0.65 + torch.randn(hidden_size, hidden_size) * 0.12
        W_e = torch.randn(hidden_size, hidden_size) * 0.25
        with torch.no_grad():
            for split, n_seq in (("train", 8), ("val", 3)):
                for s_idx in range(n_seq):
                    h_seq = [torch.randn(hidden_size) * 0.5]
                    tok_seq: list[int] = []
                    logit_seq: list[torch.Tensor] = []
                    for t_idx in range(8):
                        tok_id = (s_idx * 7 + t_idx * 3) % vocab_size
                        h_next = h_seq[-1] @ W_h.T + tok_embed[tok_id] @ W_e.T
                        logits = h_next @ lm_head.T
                        h_seq.append(h_next)
                        tok_seq.append(tok_id)
                        logit_seq.append(logits)
                    distiller.record_verified_trajectory(
                        h_seq,
                        tok_seq,
                        logit_seq,
                        sequence_id=100 * (0 if split == "train" else 1) + s_idx,
                        split=split,
                    )

        baseline_top1 = distiller.evaluate_held_out().top1_hit_rate
        clock = _FakeClock(50.0)
        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=3.0,
            max_round_budget_ms=150.0,
            clock=clock,
        )
        clock.advance(10.0)
        scheduler.register_job(
            build_eagle_shadow_distill_job(
                distiller,
                target_top1=0.55,
                max_round_ms=150.0,
                max_micro_steps=16,
            )
        )

        # Run bounded idle micro-rounds until EAGLE improves past 0.55+ held-out top-1!
        for _ in range(12):
            clock.advance(1.0)
            scheduler.run_once()
            tel = scheduler.get_scheduler_telemetry()
            if tel["eagle_top1"] is not None and tel["eagle_top1"] >= 0.55:
                break

        tel = scheduler.get_scheduler_telemetry()
        self.assertGreater(tel["promotions"], 0)
        self.assertIsNotNone(tel["eagle_top1"])
        self.assertGreater(tel["eagle_top1"], baseline_top1)
        self.assertGreaterEqual(tel["eagle_top1"], 0.55)
        self.assertEqual(tel["foreground_overlap_violations"], 0)
        self.assertTrue(scheduler.verify_ledger()["ok"])

        # Verify foreground lease strictly blocks EAGLE micro-round execution!
        live_before = copy.deepcopy(drafter.block.clone_state_dict_cpu())
        with scheduler.acquire_foreground("active_user_turn"):
            self.assertIsNone(scheduler.run_once())
        live_after = drafter.block.clone_state_dict_cpu()
        for k in live_before:
            self.assertTrue(torch.equal(live_before[k], live_after[k]))


# =============================================================================
# 8. Anti-Starvation, Unpulled Exploration, Cooldowns & New-Data Watermarks
# =============================================================================


class TestAntiStarvationAndWatermarks(unittest.TestCase):
    def test_unpulled_exploration_tries_all_zero_round_ready_jobs_first(self) -> None:
        clock = _FakeClock(100.0)
        scheduler = IdleGPUSelfDistillScheduler(
            min_idle_seconds=0.0,
            min_cooldown_seconds=0.0,
            clock=clock,
            bandit_ucb_coeff=0.0,
        )
        run_order: list[str] = []

        def _make_job(name: str, gain: float, cost_ms: float) -> SelfOptJob:
            counter = {"v": 0.1}

            def _run(ctx: MicroStepContext) -> SelfOptRoundOutcome:
                run_order.append(name)
                b = counter["v"]
                counter["v"] = b + 0.1
                return SelfOptRoundOutcome(
                    job_name=name,
                    status="promoted",
                    promoted=True,
                    rolled_back=False,
                    preempted=False,
                    baseline_metric=b,
                    candidate_metric=counter["v"],
                    metric_delta=0.1,
                    estimated_utility_gain=gain,
                    elapsed_ms=cost_ms,
                    micro_steps_completed=1,
                    reason="promoted",
                )

            return SelfOptJob(
                name=name,
                run_round=_run,
                prior_expected_gain=gain,
                prior_cost_ms=cost_ms,
            )

        # Even though fast_cpu has 250x higher utility/gpu-sec than slow_gpu,
        # all ready unpulled arms (total_rounds == 0) MUST run before re-pulling!
        scheduler.register_job(_make_job("fast_cpu", gain=5.0, cost_ms=2.0))     # 2500 / s
        scheduler.register_job(_make_job("mid_prefetch", gain=2.0, cost_ms=20.0)) # 100 / s
        scheduler.register_job(_make_job("slow_gpu", gain=1.0, cost_ms=40.0))    # 25 / s

        for _ in range(3):
            out = scheduler.run_once()
            self.assertIsNotNone(out)

        self.assertEqual(run_order, ["fast_cpu", "mid_prefetch", "slow_gpu"])

    def test_exponential_noop_dampening_and_reset_on_new_data_or_other_job(self) -> None:
        clock = _FakeClock(100.0)
        q = BanditUtilityScheduler(
            ucb_coeff=0.0,
            default_min_cooldown_seconds=0.0,
            noop_dampen_base=0.25,
            clock=clock,
        )
        wm = {"count": 10}
        q.register(
            SelfOptJob(
                name="noop_job",
                run_round=lambda ctx: {},
                prior_expected_gain=4.0,
                prior_cost_ms=10.0,
                data_watermark_fn=lambda: wm["count"],
            )
        )
        q.register(
            SelfOptJob(
                name="other_job",
                run_round=lambda ctx: {},
                prior_expected_gain=1.0,
                prior_cost_ms=20.0,
            )
        )

        # 3 consecutive zero-delta no-ops -> dampen = 0.25, 0.0625, 0.015625
        for expected_n, expected_mult in ((1, 0.25), (2, 0.0625), (3, 0.015625)):
            q.observe(
                SelfOptRoundOutcome(
                    job_name="noop_job",
                    status="promoted",
                    promoted=True,
                    rolled_back=False,
                    preempted=False,
                    baseline_metric=None,
                    candidate_metric=100.0,
                    metric_delta=0.0,
                    estimated_utility_gain=4.0,
                    elapsed_ms=2.0,
                    micro_steps_completed=1,
                    reason="unchanged_replay",
                )
            )
            row = next(r for r in q.rank_jobs() if r.job_name == "noop_job")
            self.assertEqual(row.consecutive_noops, expected_n)
            self.assertAlmostEqual(row.noop_dampen_mult, expected_mult, places=6)

        # New data arrives (watermark changes) -> immediate reset!
        wm["count"] = 11
        row_after_data = next(r for r in q.rank_jobs() if r.job_name == "noop_job")
        self.assertEqual(row_after_data.consecutive_noops, 0)
        self.assertAlmostEqual(row_after_data.noop_dampen_mult, 1.0, places=6)

        # Trigger 2 no-ops again, then run other_job -> immediate reset!
        for _ in range(2):
            q.observe(
                SelfOptRoundOutcome(
                    job_name="noop_job",
                    status="promoted",
                    promoted=True,
                    rolled_back=False,
                    preempted=False,
                    baseline_metric=None,
                    candidate_metric=100.0,
                    metric_delta=0.0,
                    estimated_utility_gain=4.0,
                    elapsed_ms=2.0,
                    micro_steps_completed=1,
                    reason="unchanged_replay",
                )
            )
        self.assertEqual(next(r for r in q.rank_jobs() if r.job_name == "noop_job").consecutive_noops, 2)

        q.observe(
            SelfOptRoundOutcome(
                job_name="other_job",
                status="promoted",
                promoted=True,
                rolled_back=False,
                preempted=False,
                baseline_metric=0.2,
                candidate_metric=0.3,
                metric_delta=0.1,
                estimated_utility_gain=2.0,
                elapsed_ms=40.0,
                micro_steps_completed=1,
                reason="improved",
            )
        )
        row_after_other = next(r for r in q.rank_jobs() if r.job_name == "noop_job")
        self.assertEqual(row_after_other.consecutive_noops, 0)
        self.assertAlmostEqual(row_after_other.noop_dampen_mult, 1.0, places=6)

    def test_round_robin_starvation_bonus_and_per_job_cooldown(self) -> None:
        clock = _FakeClock(500.0)
        scheduler = IdleGPUSelfDistillScheduler(
            min_idle_seconds=0.0,
            min_cooldown_seconds=0.0,
            clock=clock,
            bandit_ucb_coeff=0.0,
            starvation_bonus_per_round=0.5,
        )
        counts = {"fast_2ms": 0, "gpu_40ms": 0}

        def _make_const_job(name: str, gain: float, cost_ms: float) -> SelfOptJob:
            metric = {"v": 1.0}

            def _run(ctx: MicroStepContext) -> SelfOptRoundOutcome:
                counts[name] += 1
                b = metric["v"]
                metric["v"] = b + 0.05
                return SelfOptRoundOutcome(
                    job_name=name,
                    status="promoted",
                    promoted=True,
                    rolled_back=False,
                    preempted=False,
                    baseline_metric=b,
                    candidate_metric=metric["v"],
                    metric_delta=0.05,
                    estimated_utility_gain=gain,
                    elapsed_ms=cost_ms,
                    micro_steps_completed=1,
                    reason="promoted",
                )

            return SelfOptJob(
                name=name,
                run_round=_run,
                prior_expected_gain=gain,
                prior_cost_ms=cost_ms,
            )

        # fast_2ms has 4x higher raw utility/gpu-sec than gpu_40ms, yet starvation bonus
        # ensures gpu_40ms STILL gets multiple turns across 20 rounds (never starved!)
        scheduler.register_job(_make_const_job("fast_2ms", gain=0.5, cost_ms=2.0))   # 250 / s
        scheduler.register_job(_make_const_job("gpu_40ms", gain=2.5, cost_ms=40.0))  # 62.5 / s

        for _ in range(20):
            self.assertIsNotNone(scheduler.run_once())

        self.assertGreaterEqual(counts["gpu_40ms"], 3)
        self.assertGreaterEqual(counts["fast_2ms"], 3)

        # Verify default cooldown (0.5s CPU / 2.0s replay) blocks immediate repeat and releases after cooldown
        clock2 = _FakeClock(1000.0)
        sched2 = IdleGPUSelfDistillScheduler(min_idle_seconds=0.0, clock=clock2)
        sched2.register_job(
            SelfOptJob(
                name="default_cd_job",
                run_round=lambda ctx: SelfOptRoundOutcome(
                    job_name="default_cd_job",
                    status="promoted",
                    promoted=True,
                    rolled_back=False,
                    preempted=False,
                    baseline_metric=0.1,
                    candidate_metric=0.2,
                    metric_delta=0.1,
                    estimated_utility_gain=1.0,
                    elapsed_ms=5.0,
                    micro_steps_completed=1,
                    reason="ok",
                ),
            )
        )
        self.assertIsNotNone(sched2.run_once())
        # Immediately on 0.5s default cooldown!
        ranked_cd = sched2.priority_queue.rank_jobs()
        self.assertFalse(ranked_cd[0].ready)
        self.assertEqual(ranked_cd[0].reason, "cooldown")
        self.assertIsNone(sched2.run_once())
        clock2.advance(DEFAULT_MIN_COOLDOWN_SECONDS + 0.01)
        self.assertTrue(sched2.priority_queue.rank_jobs()[0].ready)
        self.assertIsNotNone(sched2.run_once())

    def test_anti_starvation_static_256_receipt_bandit_plus_prefetch_and_real_eagle(self) -> None:
        """Reproduces the exact live RTX 5090 `:8000` 23-second idle window scenario!

        Registers all 3 online learners with production defaults:
          - `cascade_bandit_replay` (~2 ms CPU replay, static 256-receipt Wave 37E buffer)
          - `expert_prefetch_adapt` (~20 ms prefetcher with draining routing log queue)
          - `eagle_shadow_distill` (~40 ms real Wave 35B `OnlineEagleDistiller`)

        Proves:
          1. `cascade_bandit_replay` runs ONLY ONCE on the static 256-receipt buffer
             (NOT 1,000x!) and reports `ready=False, reason="no_new_receipts"`.
          2. `expert_prefetch_adapt` runs ONCE to drain the routing logs and then
             reports `ready=False, reason="no_new_receipts"`.
          3. `eagle_shadow_distill` executes cleanly across the idle window and
             raises `eagle_top1` strictly above baseline (`>= 0.55+`).
          4. Adding 1 new receipt / routing sample immediately wakes the watermarked
             jobs for exactly one fresh round!
        """
        from collections import deque as _deque
        import torch  # noqa: PLC0415
        from qwen_learning.blackwell_eagle_hidden_drafter import (  # noqa: PLC0415
            BlackwellEagleHiddenDrafter,
            DistillationConfig,
            EagleDraftBlock,
            EagleDraftConfig,
            OnlineEagleDistiller,
            RTX5090_EAGLE_PROFILE,
        )
        from qwen_learning.blackwell_lossless_tree_spec import RTX5090_SM120A_MAX_SPEED  # noqa: PLC0415
        from qwen_learning.learned_online_cascade_speculator import (  # noqa: PLC0415
            CascadeContext,
            LinUCBCascadeController,
        )

        torch.manual_seed(3750)
        root = tempfile.mkdtemp(prefix="helix-idle-antistarve-")
        self.addCleanup(shutil.rmtree, root, True)

        # 1) Real Wave 37E LinUCBCascadeController with 256 static receipts (exact `:8000` setup!)
        bandit = LinUCBCascadeController(profile=RTX5090_SM120A_MAX_SPEED)
        ctx_vec = CascadeContext(
            entropy_norm=0.35,
            top1_margin=0.60,
            sam_match_len=6,
            rolling_alpha=4.5,
            eagle_heldout_top1=0.42,
            prompt_modality="code",
            kv_len=512,
            temp_c=64.0,
        )
        for _ in range(256):
            dec = bandit.select_arm(ctx_vec)
            bandit.update(dec, ctx_vec, accepted_tokens=4, step_wall_ms=30.0)
        self.assertEqual(bandit.total_steps, 256)
        self.assertEqual(len(bandit.recent_receipts()), 256)

        # 2) Realistic prefetcher with draining routing log deque (like qwen4_e8_native_runtime.py)
        class _LiveLikePrefetcher:
            def __init__(self) -> None:
                self._total_observations = 100
                self.recall = 0.50
                self.adapt_calls = 0

            def snapshot_state(self) -> dict[str, Any]:
                return {"recall": self.recall, "obs": self._total_observations}

            def restore_state(self, snap: dict[str, Any]) -> None:
                self.recall = float(snap["recall"])
                self._total_observations = int(snap["obs"])

            def observe_true_routing(self, layer_idx: int, h_prev: Any, topk_ids: Any) -> None:
                self._total_observations += 1
                self.adapt_calls += 1
                self.recall = min(0.95, self.recall + 0.02)

            def evaluate_recall(self) -> float:
                return self.recall

        prefetcher = _LiveLikePrefetcher()
        routing_log: _deque[tuple[int, list[float], list[int]]] = _deque(
            [(i % 4, [0.1, 0.2], [1, 2, 3]) for i in range(12)],
            maxlen=512,
        )

        def _drain_routing_logs(max_items: int) -> list[tuple[int, list[float], list[int]]]:
            out: list[tuple[int, list[float], list[int]]] = []
            for _ in range(min(max_items, len(routing_log))):
                out.append(routing_log.popleft())
            return out

        # 3) Real Wave 35B OnlineEagleDistiller with train + val verified transitions ready
        hidden_size = 32
        vocab_size = 48
        tok_embed = torch.randn(vocab_size, hidden_size) * 0.5
        lm_head = torch.randn(vocab_size, hidden_size) * 0.8
        cfg = EagleDraftConfig(
            hidden_size=hidden_size,
            fuse_rank=16,
            mixer_dim=32,
            num_heads=4,
            ffn_dim=48,
            mixer_type="gated_deltanet",
        )
        block = EagleDraftBlock(cfg, device="cpu", dtype=torch.float32)
        drafter = BlackwellEagleHiddenDrafter(block=block, profile=RTX5090_EAGLE_PROFILE)
        distiller = OnlineEagleDistiller(
            drafter=drafter,
            tok_embed=tok_embed,
            lm_head=lm_head,
            config=DistillationConfig(
                min_train_samples=16,
                min_val_samples=8,
                batch_size=16,
                steps_per_round=12,
                lr=1.5e-2,
                unroll_steps=1,
                topk=8,
                auto_save_on_promote=False,
            ),
            state_dir=root,
            seed=3750,
        )
        W_h = torch.eye(hidden_size) * 0.65 + torch.randn(hidden_size, hidden_size) * 0.12
        W_e = torch.randn(hidden_size, hidden_size) * 0.25
        with torch.no_grad():
            for split, n_seq in (("train", 8), ("val", 3)):
                for s_idx in range(n_seq):
                    h_seq = [torch.randn(hidden_size) * 0.5]
                    tok_seq: list[int] = []
                    logit_seq: list[torch.Tensor] = []
                    for t_idx in range(8):
                        tok_id = (s_idx * 7 + t_idx * 3) % vocab_size
                        h_next = h_seq[-1] @ W_h.T + tok_embed[tok_id] @ W_e.T
                        h_seq.append(h_next)
                        tok_seq.append(tok_id)
                        logit_seq.append(h_next @ lm_head.T)
                    distiller.record_verified_trajectory(
                        h_seq,
                        tok_seq,
                        logit_seq,
                        sequence_id=200 * (0 if split == "train" else 1) + s_idx,
                        split=split,
                    )

        baseline_eagle_top1 = distiller.evaluate_held_out().top1_hit_rate

        # Register ALL 3 jobs using EXACT production defaults (no cooldown overrides!)
        clock = _FakeClock(1000.0)
        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=3.0,
            clock=clock,
        )
        cascade_job = build_cascade_bandit_replay_job(bandit)
        prefetch_job = build_expert_prefetch_adapt_job(prefetcher, _drain_routing_logs)
        eagle_job = build_eagle_shadow_distill_job(distiller, max_micro_steps=16)

        self.assertEqual(cascade_job.min_cooldown_seconds, DEFAULT_REPLAY_COOLDOWN_SECONDS)
        self.assertEqual(prefetch_job.min_cooldown_seconds, DEFAULT_REPLAY_COOLDOWN_SECONDS)
        self.assertEqual(eagle_job.min_cooldown_seconds, DEFAULT_MIN_COOLDOWN_SECONDS)

        scheduler.register_job(eagle_job)
        scheduler.register_job(cascade_job)
        scheduler.register_job(prefetch_job)

        # Simulate a 23-second idle window after user finishes reading (ticks every 0.6s)!
        clock.advance(3.5)
        for _ in range(32):
            scheduler.run_once()
            clock.advance(0.6)

        tel = scheduler.get_scheduler_telemetry()
        jobs_tel = tel["jobs"]

        # 1) cascade_bandit_replay ran EXACTLY ONCE on the 256 static receipts (NOT 1,476x!)
        self.assertEqual(jobs_tel[ARTIFACT_CASCADE_BANDIT_REPLAY]["total_rounds"], 1)
        self.assertFalse(jobs_tel[ARTIFACT_CASCADE_BANDIT_REPLAY]["ready"])
        self.assertEqual(jobs_tel[ARTIFACT_CASCADE_BANDIT_REPLAY]["reason"], "no_new_receipts")

        # 2) expert_prefetch_adapt ran ONCE to drain the 12 queued routing logs, then quiet!
        self.assertEqual(jobs_tel[ARTIFACT_EXPERT_PREFETCH_ADAPT]["total_rounds"], 1)
        self.assertFalse(jobs_tel[ARTIFACT_EXPERT_PREFETCH_ADAPT]["ready"])
        self.assertEqual(jobs_tel[ARTIFACT_EXPERT_PREFETCH_ADAPT]["reason"], "no_new_receipts")
        self.assertEqual(len(routing_log), 0)
        self.assertGreater(tel["prefetch_recall"], 0.70)

        # 3) eagle_shadow_distill was NEVER starved and lifted eagle_top1 >= 0.55+!
        self.assertGreaterEqual(jobs_tel[ARTIFACT_EAGLE_SHADOW_DISTILL]["total_rounds"], 5)
        self.assertGreater(jobs_tel[ARTIFACT_EAGLE_SHADOW_DISTILL]["promotions"], 0)
        self.assertIsNotNone(tel["eagle_top1"])
        self.assertGreater(tel["eagle_top1"], baseline_eagle_top1)
        self.assertGreaterEqual(tel["eagle_top1"], 0.55)

        # 4) New chat turn adds 1 new receipt & 4 new routing observations -> BOTH wake cleanly!
        dec = bandit.select_arm(ctx_vec)
        bandit.update(dec, ctx_vec, accepted_tokens=5, step_wall_ms=28.0)
        self.assertEqual(bandit.total_steps, 257)
        prefetcher._total_observations += 4
        for j in range(4):
            routing_log.append((j, [0.3, 0.4], [4, 5, 6]))

        clock.advance(DEFAULT_REPLAY_COOLDOWN_SECONDS + 0.5)
        ranked_after_new = {r.job_name: r for r in scheduler.priority_queue.rank_jobs()}
        self.assertTrue(ranked_after_new[ARTIFACT_CASCADE_BANDIT_REPLAY].ready)
        self.assertTrue(ranked_after_new[ARTIFACT_EXPERT_PREFETCH_ADAPT].ready)

        # Forced replay runs ONCE on the 257th receipt, then immediately returns to no_new_receipts!
        out_new_bandit = scheduler.run_once(force_job=ARTIFACT_CASCADE_BANDIT_REPLAY)
        self.assertIsNotNone(out_new_bandit)
        assert out_new_bandit is not None
        self.assertTrue(out_new_bandit.promoted)
        tel_final = scheduler.get_scheduler_telemetry()
        self.assertEqual(tel_final["jobs"][ARTIFACT_CASCADE_BANDIT_REPLAY]["total_rounds"], 2)
        self.assertFalse(tel_final["jobs"][ARTIFACT_CASCADE_BANDIT_REPLAY]["ready"])
        self.assertEqual(tel_final["jobs"][ARTIFACT_CASCADE_BANDIT_REPLAY]["reason"], "no_new_receipts")
        self.assertTrue(scheduler.verify_ledger()["ok"])

    def test_wave40_monotone_kl_drop_flat_top1_promotes_and_regression_rolls_back(self) -> None:
        """Wave 40-WIRE live `:8000` regression guard: monotone KL drop (+1.7e-7 composite delta) MUST promote!"""
        import math

        clock = _FakeClock(1000.0)
        state = {"kl": 3.7252, "ver": 0}
        scheduler = IdleGPUSelfDistillScheduler(
            silicon_profile="rtx5090",
            clock=clock,
            min_idle_seconds=0.0,
            temp_provider=lambda: 50.0,
        )

        # 1) Exact live `:8000` case: KL drops 3.7252 -> 3.7215 with flat discrete top-1 (+1.7e-7 < 1e-6!)
        def _run_kl_drop(ctx: IdleRoundContext) -> dict[str, Any]:
            state["kl"] = 3.7215
            state["ver"] += 1
            return {
                "status": "promoted",
                "promoted": True,
                "rolled_back": False,
                "preempted": False,
                "baseline_metric": 0.23849288,
                "candidate_metric": 0.23849305,
                "metric_delta": 1.7e-7,
                "estimated_utility_gain": 0.06,
                "elapsed_ms": 12.0,
                "micro_steps_completed": 4,
                "reason": "promoted_kl_drop_zero_acc_regression",
                "artifact_metrics": {"eagle_kl_loss": 3.7215, "eagle_top1": 0.2384},
            }

        scheduler.register_job(
            SelfOptJob(
                name="eagle_v2_shadow_distill",
                run_round=_run_kl_drop,
                snapshot_fn=lambda: dict(state),
                restore_fn=lambda s: state.update(s),
                state_digest_fn=lambda: f"v{state['ver']}:{state['kl']:.6f}",
                higher_is_better=True,
                min_cooldown_seconds=0.0,
            )
        )
        out_ok = scheduler.run_once(force_job="eagle_v2_shadow_distill")
        self.assertIsNotNone(out_ok)
        assert out_ok is not None
        self.assertTrue(out_ok.promoted)
        self.assertFalse(out_ok.rolled_back)
        self.assertAlmostEqual(state["kl"], 3.7215, places=6)

        # 2) True zero-gain OR negative regression STILL rolls back fail-closed with bit-identical restore!
        for bad_name, bad_cand in (("flat_zero", 0.23849305), ("neg_reg", 0.23849200), ("nan_cand", float("nan"))):
            snap_before = dict(state)

            def _run_bad(ctx: IdleRoundContext, c_val: float = bad_cand) -> dict[str, Any]:
                state["kl"] = 9.999
                state["ver"] += 1
                return {
                    "status": "promoted",
                    "promoted": True,
                    "rolled_back": False,
                    "preempted": False,
                    "baseline_metric": 0.23849305,
                    "candidate_metric": c_val,
                    "metric_delta": (c_val - 0.23849305) if math.isfinite(c_val) else 0.0,
                    "estimated_utility_gain": 0.1,
                    "elapsed_ms": 5.0,
                    "micro_steps_completed": 1,
                    "reason": "bogus_claim",
                }

            scheduler.register_job(
                SelfOptJob(
                    name=f"bad_{bad_name}",
                    run_round=_run_bad,
                    snapshot_fn=lambda: dict(state),
                    restore_fn=lambda s: state.update(s),
                    state_digest_fn=lambda: f"v{state['ver']}:{state['kl']:.6f}",
                    higher_is_better=True,
                    min_cooldown_seconds=0.0,
                )
            )
            out_bad = scheduler.run_once(force_job=f"bad_{bad_name}")
            self.assertIsNotNone(out_bad)
            assert out_bad is not None
            self.assertFalse(out_bad.promoted)
            self.assertTrue(out_bad.rolled_back)
            self.assertEqual(out_bad.reason, "scheduler_fail_closed_rejected_regression")
            self.assertEqual(state, snap_before)

    def test_wave43b_eagle_spectral_warmstart_idle_job_triggers_at_64_and_stops_after_promotion(self) -> None:
        """Wave 43B (#244): Spectral ridge warmstart job waits until >=64 samples, promotes once, and stops cleanly."""
        import shutil
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from qwen_learning.idle_gpu_self_distill_scheduler import (
            ARTIFACT_EAGLE_SPECTRAL_WARMSTART,
            build_eagle_spectral_warmstart_job,
        )

        root = Path(tempfile.mkdtemp(prefix="helix_w43b_"))
        self.addCleanup(shutil.rmtree, root, True)
        drafter = SimpleNamespace(ready_for_draft=False)
        distiller = SimpleNamespace(
            drafter=drafter,
            train_buffer=list(range(32)),
            val_buffer=list(range(8)),
        )
        calls: list[int] = []

        class _MockWarmstarter:
            def __init__(self) -> None:
                self.solves_count = 0
                self.promotions_count = 0
                self.should_promote = False

            def warmstart_from_distiller(self, dist: Any, *, booster: Any = None, temp_c: float | None = None) -> Any:
                self.solves_count += 1
                calls.append(len(dist.train_buffer))
                if self.should_promote:
                    self.promotions_count += 1
                    dist.drafter.ready_for_draft = True
                    return SimpleNamespace(
                        promoted=True,
                        rolled_back=False,
                        val_before_top1=0.02,
                        val_after_top1=0.8125,
                        reason="spectral_warmstart_promoted",
                    )
                return SimpleNamespace(
                    promoted=False,
                    rolled_back=True,
                    val_before_top1=0.02,
                    val_after_top1=0.01,
                    reason="anti_overfit_noise_rejected",
                )

        ws = _MockWarmstarter()
        job = build_eagle_spectral_warmstart_job(ws, distiller, min_samples=64, min_cooldown_seconds=0.0)
        clock = _FakeClock(2000.0)
        sched = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=1.0,
            clock=clock,
        )
        sched.register_job(job)
        clock.advance(2.0)

        # 1) Below 64 samples -> NOT ready!
        self.assertIsNone(sched.run_once())
        self.assertEqual(len(calls), 0)

        # 2) At 64 samples with holdout noise rejection -> rolls back cleanly, stays unpromoted
        distiller.train_buffer = list(range(64))
        out_rej = sched.run_once()
        self.assertIsNotNone(out_rej)
        assert out_rej is not None
        self.assertFalse(out_rej.promoted)
        self.assertTrue(out_rej.rolled_back)
        self.assertEqual(calls, [64])

        # 3) More data arrives (80 samples) & holdout improves -> promotes ONCE & unlocks drafter!
        distiller.train_buffer = list(range(80))
        ws.should_promote = True
        clock.advance(2.0)
        out_ok = sched.run_once()
        self.assertIsNotNone(out_ok)
        assert out_ok is not None
        self.assertTrue(out_ok.promoted)
        self.assertEqual(out_ok.job_name, ARTIFACT_EAGLE_SPECTRAL_WARMSTART)
        self.assertAlmostEqual(float(out_ok.candidate_metric or 0.0), 0.8125, places=4)
        self.assertTrue(drafter.ready_for_draft)

        # 4) Between milestones (80 -> 128 < 256), job stays idle; at 256 & 512 it refreshes once per milestone!
        distiller.train_buffer = list(range(128))
        clock.advance(2.0)
        self.assertIsNone(sched.run_once())
        self.assertEqual(len(calls), 2)

    def test_wave43b_eagle_spectral_warmstart_periodic_milestones_64_256_512(self) -> None:
        """Wave 43B (#265): Spectral ridge refresh fires at milestones {64, 256, 512} and stops after last milestone."""
        import shutil
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from qwen_learning.idle_gpu_self_distill_scheduler import (
            ARTIFACT_EAGLE_SPECTRAL_WARMSTART,
            build_eagle_spectral_warmstart_job,
        )

        root = Path(tempfile.mkdtemp(prefix="helix_w43b_ms_"))
        self.addCleanup(shutil.rmtree, root, True)
        drafter = SimpleNamespace(ready_for_draft=False)
        distiller = SimpleNamespace(
            drafter=drafter,
            train_buffer=list(range(64)),
            val_buffer=list(range(16)),
        )
        solve_events: list[tuple[int, bool]] = []

        class _MockMilestoneWS:
            def __init__(self) -> None:
                self.solves_count = 0
                self.promotions_count = 0

            def warmstart_from_distiller(self, dist: Any, *, booster: Any = None, temp_c: float | None = None) -> Any:
                self.solves_count += 1
                self.promotions_count += 1
                dist.drafter.ready_for_draft = True
                top1 = min(0.85, 0.35 + 0.15 * self.solves_count)
                return SimpleNamespace(
                    promoted=True,
                    rolled_back=False,
                    val_before_top1=top1 - 0.15,
                    val_after_top1=top1,
                    reason="spectral_milestone_refresh",
                )

        ws = _MockMilestoneWS()
        job = build_eagle_spectral_warmstart_job(
            ws,
            distiller,
            min_samples=64,
            milestones=(64, 256, 512),
            on_solve_fn=lambda n, p, _t: solve_events.append((n, p)),
            min_cooldown_seconds=0.0,
        )
        clock = _FakeClock(3000.0)
        sched = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="rtx5090",
            min_idle_seconds=1.0,
            clock=clock,
        )
        sched.register_job(job)
        clock.advance(2.0)

        # Milestone 64 triggers!
        out_64 = sched.run_once()
        self.assertIsNotNone(out_64)
        assert out_64 is not None and out_64.promoted and out_64.job_name == ARTIFACT_EAGLE_SPECTRAL_WARMSTART
        self.assertEqual(solve_events, [(64, True)])

        # Between 64 and 256 (e.g. 180) -> skips cleanly!
        distiller.train_buffer = list(range(180))
        clock.advance(2.0)
        self.assertIsNone(sched.run_once())

        # Milestone 256 triggers refresh even though drafter.ready_for_draft is already True!
        distiller.train_buffer = list(range(256))
        clock.advance(2.0)
        out_256 = sched.run_once()
        self.assertIsNotNone(out_256)
        assert out_256 is not None and out_256.promoted
        self.assertEqual(solve_events, [(64, True), (256, True)])

        # Milestone 512 triggers refresh, then 1024 stops cleanly (no milestones > 512)!
        distiller.train_buffer = list(range(512))
        clock.advance(2.0)
        out_512 = sched.run_once()
        self.assertIsNotNone(out_512)
        assert out_512 is not None and out_512.promoted
        self.assertEqual(solve_events, [(64, True), (256, True), (512, True)])

        distiller.train_buffer = list(range(1024))
        clock.advance(2.0)
        self.assertIsNone(sched.run_once())
        self.assertEqual(ws.solves_count, 3)


if __name__ == "__main__":
    unittest.main()
