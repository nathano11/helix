"""Wave 26B tests: Persistent Uninterrupted Internal-Dialogue Monologue Engine.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero eager `torch` (or `triton`/`scipy`/`transformers`/`numpy`) import on module load
     and pure-Python lifecycle operation.
  2. Strict LF (`\\n`, zero `\\r`) endings and zero unregistered `HELIX_*` tokens.
  3. Never-truncating persistent stream + SHA-256 hash-chained durable JSONL ledger +
     clean cross-restart reload + fail-closed `CorruptedLedgerError` on disk tampering.
  4. Instant user-priority preemption (`yield_for_user_event` / `resume_after_user_event`)
     verified `< 5 ms` via real `time.perf_counter()` timers under:
       - repeated idle/active bursts with durable JSONL persistence,
       - a live multi-threaded background continuous thinking loop,
       - nested back-to-back user events, and
       - a slow non-cooperative callback protected by the epoch guard.
  5. Anti-loop & quality guard (`MonologueLoopBreaker`): `>= 3` repeated spans (cross-step
     and intra-thought), low-novelty streaks, automatic fresh research topic shifting, and
     escalation into real Wave 14C `Spin(8)` sleep consolidation.
  6. Real Wave 14C `Spin(8)` sleep consolidation with anchor protection (`||Q^T Q - I||_F < 1e-5`,
     `< 0.5%` anchor forgetting), bit-exact `0.0` snapshot rollback (`max_abs_diff == 0.0`,
     exact ledger truncation + reload parity), and fail-closed rejection on poisoned inputs.
  7. End-to-end Wave 16C `HelixTenBillionMemoryEngine` integration (10B KV sync, `< 5 ms`
     deferred-sync preemption, 10B KV recall, `sleep_consolidate()`, and `0.0` rollback).
  8. Strict finite JSON (`allow_nan=False`) `status()`, `export_context_window(max_tokens)`,
     `to_prompt_messages()`, and `bridge_payload()` bridge contracts + fail-closed validation.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import pytest

from qwen_learning.continuous_monologue_thread import (
    DEFAULT_PREEMPT_BUDGET_MS,
    MAX_CONTEXT_TOKENS_10B,
    VERSION,
    ContinuousMonologueThread,
    CorruptedLedgerError,
    MonologueConfig,
    MonologueEntryKind,
    MonologueLoopBreaker,
    MonologueState,
    PreemptionToken,
    estimate_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene: Zero Eager Heavy Imports, Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_torch_import_and_pure_python_monologue_flow(tmp_path: Path) -> None:
    """Importing and running pure-Python monologue flows must NOT import torch or heavy ML libs."""
    import ast

    # Static AST check: module top-level imports must not touch torch/numpy/triton/scipy/transformers
    src = (REPO_ROOT / "qwen_learning/continuous_monologue_thread.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    ledger = tmp_path / "lazy.jsonl"
    code = (
        "import json, sys; "
        "import qwen_learning.continuous_monologue_thread as mod; "
        f"cfg = mod.MonologueConfig(thread_id='lazy-check', ledger_path={str(ledger)!r}); "
        "t = mod.ContinuousMonologueThread(cfg); "
        "t.append_thought('Initial geometric hypothesis on E8 shell packing density.'); "
        "r0 = t.yield_for_user_event('Warmup user check'); "
        "t.resume_after_user_event(r0.event_id, assistant_response='Warmup ack.'); "
        "r = t.yield_for_user_event('Quick user check while idle'); "
        "assert r.within_budget_5ms is True, f'Preempt exceeded 5ms: {r.preempt_latency_ms}'; "
        "t.resume_after_user_event(r.event_id, assistant_response='Acknowledged.'); "
        "st = t.status(); "
        "exp = t.export_context_window(256); "
        "assert exp.used_tokens <= 256; "
        "json.dumps(st, allow_nan=False); "
        "json.dumps(exp.to_dict(), allow_nan=False); "
        "t.close(); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('continuous-monologue-thread')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 26B files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/continuous_monologue_thread.py",
        "tests/test_continuous_monologue_thread.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/continuous_monologue_thread.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found in module: {unregistered}"


# =============================================================================
# 2. Persistent Never-Truncating Stream & Crash-Safe Durable JSONL Ledger
# =============================================================================


def test_persistent_stream_reload_and_tamper_detection(tmp_path: Path) -> None:
    """Ledger persists all entry kinds across restarts without truncation and detects 1-byte tampering."""
    ledger_path = tmp_path / "monologue" / "thread.jsonl"
    cfg = MonologueConfig(
        thread_id="persistent-stream-01",
        ledger_path=ledger_path,
        initial_topic="e8_lattice_geometry_synthesis",
        spin8_d_model=32,
    )

    diverse_thoughts = [
        "Examining kissing number 240 symmetries on minimal E8 root vectors.",
        "Deriving Daubechies-4 lifting filter coefficients for multi-scale KV pages.",
        "Profiling p-adic ultrametric tropical box pruning tightness on L4 trees.",
        "Evaluating Cayley transform float64 solve conditioning for skew matrices.",
        "Measuring sparse Krylov Arnoldi subspace convergence on elliptic curves.",
        "Checking tANS 32-way state table quantization error across cold experts.",
        "Comparing Haar activation wavelet sparsity gates against static pruning.",
        "Studying Leech lattice 24D Golay code parity checks for NVMe checksums.",
        "Modeling speculative MTP verification acceptance under temperature 0.2.",
        "Analyzing cross-layer Spin(8) parallel transport geodesic curvature.",
        "Verifying double-buffered GPUDirect prefetch overlap on Blackwell SM120.",
        "Synthesizing content-addressed E8-SimHash DAG deduplication hit ratios.",
        "Reviewing anchor-nullspace SVD energy thresholds for continual safety.",
        "Investigating trellis-coded vector quantization branch metrics at 1.6 bpw.",
        "Formulating mixture-of-depths residual magnitude routing histograms.",
        "Benchmarking integer DP4A online softmax accumulator zero-drift bounds.",
    ]

    with ContinuousMonologueThread(cfg) as thread:
        for text in diverse_thoughts[:10]:
            out = thread.append_thought(text)
            assert out.executed is True
            assert out.preempted is False
            assert out.remediation_action is None

        preempt = thread.yield_for_user_event("Check current lattice shell radius", event_kind="user_message")
        assert preempt.prior_entries_preserved == 10
        assert preempt.within_budget_5ms is True
        resume = thread.resume_after_user_event(
            preempt.event_id,
            assistant_response="Current radius aligns with sqrt(2) shell normalization.",
        )
        assert resume.context_preserved is True

        thread.shift_topic("spin8_continual_consolidation", reason="user_follow_up")
        ckpt = thread.consolidate_to_spin8(reason="pre_restart_checkpoint")
        assert ckpt.accepted is True

        for text in diverse_thoughts[10:]:
            out = thread.append_thought(text)
            assert out.executed is True
            assert out.remediation_action is None

        # 16 thoughts + 1 user anchor + 1 assistant anchor + 1 topic shift + 1 consolidation = 20
        expected_total = 20
        assert len(thread.entries) == expected_total

        # Exporting a tiny window must NEVER truncate the persistent archive
        small_view = thread.export_context_window(64)
        assert small_view.used_tokens <= 64
        assert small_view.truncated_archive is False
        assert small_view.omitted_older_entries > 0
        assert len(thread.entries) == expected_total

        integrity = thread.verify_ledger_integrity()
        assert integrity["valid"] is True
        assert integrity["entries_verified"] == expected_total
        saved_head = integrity["head_hash"]
        saved_tokens = thread.total_tokens_archived
        saved_topic = thread.active_topic

    # Reopen from disk in a brand-new ContinuousMonologueThread instance
    with ContinuousMonologueThread(cfg) as reloaded:
        assert len(reloaded.entries) == expected_total
        assert reloaded.total_tokens_archived == saved_tokens
        assert reloaded.active_topic == saved_topic
        st = reloaded.status()
        assert st["ledger"]["head_hash"] == saved_head
        assert st["ledger"]["session_reloads"] == 1
        assert st["user_anchor_count"] == 1
        assert st["assistant_anchor_count"] == 1
        assert st["topic_shift_count"] == 1
        assert st["spin8"]["accepted_consolidations"] == 1

        # Continue reasoning seamlessly after restart
        post = reloaded.append_thought("Post-restart continuation linking prior sqrt(2) shell analysis to Spin(8) rotors.")
        assert post.executed is True
        assert post.entry is not None
        assert post.entry.seq == expected_total + 1
        assert post.entry.parent_seq == expected_total
        assert post.entry.prev_hash == saved_head
        assert reloaded.verify_ledger_integrity()["entries_verified"] == expected_total + 1

    # Negative control: flip 1 byte in the middle of the durable ledger -> fail-closed CorruptedLedgerError
    tampered = bytearray(ledger_path.read_bytes())
    mid = len(tampered) // 2
    tampered[mid] = ord("X") if tampered[mid] != ord("X") else ord("Y")
    ledger_path.write_bytes(bytes(tampered))

    with pytest.raises(CorruptedLedgerError):
        ContinuousMonologueThread(cfg)


# =============================================================================
# 3. Instant User-Priority Preemption (< 5 ms Verified by Real Timer)
# =============================================================================


def test_instant_user_priority_preemption_under_5ms_burst_and_live_background_loop(tmp_path: Path) -> None:
    """Real `time.perf_counter()` timing verifies `< 5 ms` preemption idle, live, nested, and slow-callback."""
    ledger_path = tmp_path / "preempt.jsonl"
    cfg = MonologueConfig(
        thread_id="preempt-perf-01",
        ledger_path=ledger_path,
        preempt_budget_ms=DEFAULT_PREEMPT_BUDGET_MS,
        preempt_wait_step_ms=1.0,
        step_interval_ms=0.5,
    )

    with ContinuousMonologueThread(cfg) as thread:
        # Seed baseline monologue thoughts
        for i in range(5):
            thread.append_thought(f"Seed autonomous reasoning step {i}: verifying Cayley norm conservation factor {i + 11}.")

        # --- Part A: 20 sequential user preemptions with live durable JSONL writes ---
        burst_latencies: list[float] = []
        for idx in range(20):
            t0 = time.perf_counter()
            rec = thread.yield_for_user_event(f"User action burst #{idx}: inspect telemetry metric {idx}")
            wall_ms = (time.perf_counter() - t0) * 1000.0
            burst_latencies.append(wall_ms)

            assert rec.new_state == MonologueState.PREEMPTED.value
            assert rec.within_budget_5ms is True, f"Burst #{idx} exceeded 5 ms: {rec.preempt_latency_ms:.3f} ms"
            assert rec.preempt_latency_ms < 5.0
            assert wall_ms < 5.0, f"Wall-clock burst #{idx} exceeded 5 ms: {wall_ms:.3f} ms"
            assert rec.prior_entries_preserved >= 5

            # Autonomous append must be blocked cleanly while preempted
            blocked = thread.append_thought("This thought must NOT commit while user owns foreground.")
            assert blocked.executed is False
            assert blocked.preempted is True

            res = thread.resume_after_user_event(
                rec.event_id,
                assistant_response=f"Handled user action #{idx} cleanly.",
            )
            assert res.context_preserved is True
            assert res.resumed_to_state == MonologueState.IDLE.value

        # --- Part B: Live multi-threaded continuous background thinking loop ---
        produced = threading.Event()
        step_counter = {"n": 0}

        def cooperative_thinker(mt: ContinuousMonologueThread, token: PreemptionToken) -> str:
            # Simulate fine-grained token generation checking cooperative preemption
            for _ in range(12):
                token.check()
                time.sleep(0.0)
            step_counter["n"] += 1
            n = step_counter["n"]
            if n >= 6:
                produced.set()
            return f"Continuous background derivation #{n}: analyzing Krylov subspace dimension {n * 13} on {mt.active_topic}."

        thread.start_continuous(cooperative_thinker, step_interval_ms=0.5)
        assert produced.wait(timeout=3.0), "Background continuous loop did not produce >= 6 thoughts"

        entries_before = len(thread.entries)
        t0_live = time.perf_counter()
        live_receipt = thread.yield_for_user_event(
            "Priority interrupt: pause autonomous derivation and answer user immediately!",
            event_kind="chat_message",
        )
        live_wall_ms = (time.perf_counter() - t0_live) * 1000.0

        assert live_receipt.new_state == MonologueState.PREEMPTED.value
        assert live_receipt.within_budget_5ms is True
        assert live_receipt.preempt_latency_ms < 5.0
        assert live_wall_ms < 5.0, f"Live background preemption took {live_wall_ms:.3f} ms >= 5.0 ms"
        assert live_receipt.prior_entries_preserved >= entries_before

        # Verify background thread stays completely quiet while preempted (zero stray commits)
        seq_while_preempted = thread.entries[-1].seq
        time.sleep(0.03)
        assert thread.entries[-1].seq == seq_while_preempted

        # Resume and verify background continuous loop smoothly keeps thinking AFTER user anchor
        resume_live = thread.resume_after_user_event(
            live_receipt.event_id,
            assistant_response="Answered user query with full awareness of prior derivation.",
        )
        assert resume_live.resumed_to_state == MonologueState.THINKING.value
        assert resume_live.assistant_anchor_seq is not None

        deadline = time.perf_counter() + 2.0
        while len(thread.entries) < resume_live.total_entries + 3 and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert len(thread.entries) >= resume_live.total_entries + 3
        thread.stop_continuous()

        # --- Part C: Nested back-to-back user preemptions ---
        r1 = thread.yield_for_user_event("Outer user action: start inspect", event_id="ev-outer")
        r2 = thread.yield_for_user_event("Inner user action: cancel tool", event_id="ev-inner")
        assert r1.nested_preemption_depth == 1
        assert r2.nested_preemption_depth == 2
        assert r1.within_budget_5ms and r2.within_budget_5ms

        res_inner = thread.resume_after_user_event("ev-inner")
        assert res_inner.remaining_preemption_depth == 1
        assert thread.state == MonologueState.PREEMPTED

        res_outer = thread.resume_after_user_event("ev-outer")
        assert res_outer.remaining_preemption_depth == 0
        assert thread.state == MonologueState.IDLE

        # --- Part D: Slow non-cooperative callback still preempts < 5 ms via epoch guard ---
        in_slow_step = threading.Event()
        release_slow_step = threading.Event()

        def slow_uncooperative_step(_mt: ContinuousMonologueThread, _token: PreemptionToken) -> str:
            in_slow_step.set()
            release_slow_step.wait(timeout=0.5)
            return "STALE_OUTPUT_MUST_BE_DISCARDED_BY_EPOCH_GUARD"

        bg = threading.Thread(target=lambda: thread.step_once(slow_uncooperative_step), daemon=True)
        bg.start()
        assert in_slow_step.wait(timeout=1.0)

        t0_slow = time.perf_counter()
        slow_rec = thread.yield_for_user_event("Urgent interrupt during slow step")
        slow_wall_ms = (time.perf_counter() - t0_slow) * 1000.0

        assert slow_rec.active_step_interrupted is True
        assert slow_rec.preempt_latency_ms < 5.0
        assert slow_wall_ms < 5.0, f"Slow-callback preemption took {slow_wall_ms:.3f} ms >= 5.0 ms"

        # Let slow callback finish and verify epoch guard discarded its stale text
        release_slow_step.set()
        bg.join(timeout=1.0)
        assert all("STALE_OUTPUT_MUST_BE_DISCARDED" not in e.content for e in thread.entries)

        thread.resume_after_user_event(slow_rec.event_id)
        st = thread.status()
        assert st["preemption"]["all_within_budget"] is True
        assert st["preemption"]["max_ms"] < 5.0
        assert thread.verify_ledger_integrity()["valid"] is True


# =============================================================================
# 4. Anti-Loop & Quality Guard (`MonologueLoopBreaker`) -> Topic Shift & Spin(8)
# =============================================================================


def test_loop_breaker_repeated_spans_low_novelty_topic_shift_and_spin8_escalation(tmp_path: Path) -> None:
    """Detect >= 3 repeated spans / low novelty, shift topic automatically, then trigger Spin(8) sleep."""
    # Direct unit test of MonologueLoopBreaker precision (no false positive on 5-word fresh sentence)
    lb = MonologueLoopBreaker(repeat_threshold=3, span_words=5, shifts_before_consolidation=1)
    first = lb.assess("Check E8 norm bound now")
    assert first.repeated_span_count == 1
    assert first.stalled is False
    assert first.recommended_action == "continue"

    # Intra-thought stutter loop (>= 3 repeats in a single thought)
    stutter = lb.assess(
        "recheck the lattice norm bound; recheck the lattice norm bound; recheck the lattice norm bound",
        shifts_since_consolidation=0,
        has_fresh_topic=True,
    )
    assert stutter.stalled is True
    assert stutter.repeated_span_count >= 3
    assert stutter.recommended_action == "shift_topic"

    # Integrated ContinuousMonologueThread test:
    # shifts_before_spin8_consolidation=1 -> 1st loop shifts topic, 2nd loop triggers Spin(8) sleep!
    cfg = MonologueConfig(
        thread_id="loop-breaker-01",
        ledger_path=tmp_path / "loop_breaker.jsonl",
        initial_topic="topic_alpha",
        topic_queue=("topic_alpha", "topic_beta", "topic_gamma", "topic_delta"),
        loop_repeat_threshold=3,
        loop_span_words=5,
        shifts_before_spin8_consolidation=1,
        spin8_d_model=32,
    )

    with ContinuousMonologueThread(cfg) as thread:
        # Anchor a user preference so Spin(8) consolidation protects it orthogonally
        rec = thread.yield_for_user_event("Preserve prime sieve conjecture anchor facts.")
        thread.resume_after_user_event(rec.event_id)

        # Healthy fresh thoughts -> no stall
        h1 = thread.append_thought("Exploring modular forms weight four theta series for E8 root shells.")
        h2 = thread.append_thought("Comparing Daubechies lifting wavelet energy retention against Haar across KV layers.")
        assert h1.loop_assessment is not None and not h1.loop_assessment.stalled
        assert h2.loop_assessment is not None and not h2.loop_assessment.stalled
        assert h2.loop_assessment.novelty_score > 0.50

        # Trigger loop #1: 3 thoughts sharing the exact 5-word span -> automatic TOPIC SHIFT!
        thread.append_thought("Attempt A: we must recompute the invariant spectral gap immediately.")
        thread.append_thought("Attempt B: we must recompute the invariant spectral gap immediately.")
        loop1 = thread.append_thought("Attempt C: we must recompute the invariant spectral gap immediately.")

        assert loop1.loop_assessment is not None
        assert loop1.loop_assessment.stalled is True
        assert loop1.loop_assessment.repeated_span_count >= 3
        assert loop1.remediation_action == "shift_topic"
        assert loop1.shifted_to_topic == "topic_beta"
        assert thread.active_topic == "topic_beta"

        # Trigger loop #2 (now shifts_since_consolidation == 1): low-novelty near-duplicate stall -> Spin(8) sleep!
        thread.append_thought("Investigating hyperbolic routing curvature drift in layer seven experts.")
        thread.append_thought("Investigating hyperbolic routing curvature drift in layer seven experts today.")
        loop2 = thread.append_thought("Investigating hyperbolic routing curvature drift in layer seven experts again.")

        assert loop2.loop_assessment is not None
        assert loop2.loop_assessment.stalled is True
        assert loop2.remediation_action == "spin8_consolidate"
        assert loop2.consolidation is not None
        assert loop2.consolidation.accepted is True
        assert loop2.consolidation.rolled_back is False
        assert loop2.consolidation.orthogonality_error < 1e-5
        assert loop2.consolidation.anchor_drift < 0.005
        assert loop2.consolidation.orthogonal_retention >= 0.995
        assert loop2.consolidation.evicted_bytes > 0
        # Post-consolidation rotates to the next fresh topic automatically
        assert thread.active_topic == "topic_gamma"

        st = thread.status()
        assert st["topic_shift_count"] >= 2
        assert st["spin8"]["accepted_consolidations"] == 1
        assert st["loop_breaker"]["loop_breaks"] >= 2
        assert thread.verify_ledger_integrity()["valid"] is True


# =============================================================================
# 5. Wave 14C `Spin(8)` Consolidation, Bit-Exact `0.0` Rollback & Poison Reject
# =============================================================================


def test_spin8_consolidation_bit_exact_zero_rollback_and_fail_closed_poison(tmp_path: Path) -> None:
    """Verify real Spin(8) Cayley orthogonality, exact `0.0` snapshot rollback, and NaN/grad rejection."""
    import torch
    from qwen_learning.online_test_time_e8_consolidator import verify_spin8_orthogonality

    ledger_path = tmp_path / "spin8_rb.jsonl"
    cfg = MonologueConfig(
        thread_id="spin8-rollback-01",
        ledger_path=ledger_path,
        spin8_d_model=32,
        auto_remediate_loops=False,
    )

    with ContinuousMonologueThread(cfg) as thread:
        # Anchor user fact + initial thoughts
        u_rec = thread.yield_for_user_event("Important user fact: keep Riemann zero verification invariant.")
        thread.resume_after_user_event(u_rec.event_id)

        for i in range(6):
            thread.append_thought(
                f"Research insight {i}: Cayley rotor block {i} maps orthogonal residual subspace with bound 1e-6."
            )

        # First consolidation initializes Spin(8) weights & establishes clean baseline
        ckpt1 = thread.consolidate_to_spin8(reason="wave1_sleep")
        assert ckpt1.accepted is True
        assert ckpt1.backend == "online_spin8_consolidator"
        assert ckpt1.orthogonality_error < 1e-5
        assert ckpt1.anchor_drift < 0.005
        assert ckpt1.orthogonal_retention >= 0.995
        assert ckpt1.state_sha256_after != ckpt1.state_sha256_before

        assert thread._spin8_consolidator is not None
        orth = verify_spin8_orthogonality(thread._spin8_consolidator.q_blocks, atol=1e-5)
        assert orth["is_orthogonal"] is True

        # Capture immutable snapshot BEFORE adding speculative/poisonable thoughts + 2nd consolidation
        snap = thread.create_snapshot("clean_after_wave1")
        snap_seq = snap.seq
        snap_tokens = snap.cumulative_tokens
        snap_sha = snap.state_sha256

        # Add speculative episode & run 2nd consolidation
        thread.append_thought("Speculative episode A: testing aggressive skew-symmetric coupling step.")
        thread.append_thought("Speculative episode B: propagating hypothetical residual through Spin(8) rotors.")
        ckpt2 = thread.consolidate_to_spin8(reason="speculative_wave2")
        assert ckpt2.accepted is True
        assert thread.state_sha256() != snap_sha
        assert len(thread.entries) > snap.entry_count

        # Roll back to `clean_after_wave1` -> MUST be bit-exact 0.0!
        rb = thread.rollback_to_snapshot("clean_after_wave1")
        assert rb.bit_exact is True
        assert rb.max_abs_diff == 0.0
        assert rb.spin8_bit_exact is True
        assert rb.state_sha256_after == snap_sha
        assert thread.state_sha256() == snap_sha
        assert len(thread.entries) == snap.entry_count
        assert thread.entries[-1].seq == snap_seq
        assert thread.total_tokens_archived == snap_tokens
        assert thread.verify_ledger_integrity()["valid"] is True

        # Fail-closed negative control 1: NaN tensor poison -> rejected + 0.0 drift!
        thread.append_thought("Episode before NaN injection test.")
        sha_pre_poison = thread.state_sha256()
        nan_k = torch.full((4, 32), float("nan"), dtype=torch.float32)
        ok_v = torch.ones((4, 32), dtype=torch.float32)
        bad_nan = thread.consolidate_to_spin8(reason="poison_nan", custom_kv_override=(nan_k, ok_v))
        assert bad_nan.accepted is False
        assert bad_nan.rolled_back is True
        assert any("non_finite" in r for r in bad_nan.rejection_reasons)
        assert bad_nan.state_sha256_after == sha_pre_poison
        assert thread.state_sha256() == sha_pre_poison

        # Fail-closed negative control 2: Exploding external gradient -> rejected + 0.0 drift!
        huge_grad = torch.full((4, 8, 8), 1e6, dtype=torch.float32)
        bad_grad = thread.consolidate_to_spin8(reason="poison_grad", external_grad=huge_grad)
        assert bad_grad.accepted is False
        assert bad_grad.rolled_back is True
        assert any("grad_norm_exceeded" in r for r in bad_grad.rejection_reasons)
        assert bad_grad.state_sha256_after == sha_pre_poison
        assert thread.state_sha256() == sha_pre_poison

        # Final rollback back to `clean_after_wave1` and verify fresh disk reload matches bit-for-bit!
        rb2 = thread.rollback_to_snapshot(snap)
        assert rb2.bit_exact is True
        assert rb2.max_abs_diff == 0.0
        assert thread.state_sha256() == snap_sha

        # High-anchor-count stress check (> d_model // 4 user anchors): Spin(8) consolidation
        # must still stay strictly span-consistent with zero anchor forgetting!
        snap_pre_many = thread.create_snapshot("pre_many_anchors")
        for k in range(16):
            r_k = thread.yield_for_user_event(f"Long-session user anchor #{k}: constraint alpha_{k}.")
            thread.resume_after_user_event(r_k.event_id)
        thread.append_thought("Post-anchor-burst autonomous insight verifying orthogonal nullspace capacity.")
        ckpt_many = thread.consolidate_to_spin8(reason="many_anchors_sleep")
        assert ckpt_many.accepted is True
        assert ckpt_many.orthogonality_error < 1e-5
        assert ckpt_many.anchor_drift < 0.005
        assert ckpt_many.orthogonal_retention >= 0.995
        rb_many = thread.rollback_to_snapshot(snap_pre_many)
        assert rb_many.bit_exact is True
        assert rb_many.max_abs_diff == 0.0
        assert thread.state_sha256() == snap_sha

    with ContinuousMonologueThread(cfg) as reloaded:
        assert len(reloaded.entries) == snap.entry_count
        assert reloaded.entries[-1].seq == snap_seq
        assert reloaded.total_tokens_archived == snap_tokens
        assert reloaded.entries[-1].entry_hash == snap.head_hash
        assert reloaded.verify_ledger_integrity()["valid"] is True


# =============================================================================
# 6. End-to-End Wave 16C `HelixTenBillionMemoryEngine` Integration
# =============================================================================


def test_wave16c_helix_10b_memory_engine_integration_and_rollback(tmp_path: Path) -> None:
    """Attach real `HelixTenBillionMemoryEngine`: KV sync, < 5 ms preempt, recall, sleep, 0.0 rollback."""
    from qwen_learning.helix_10b_wavelet_pyramid_bridge import (
        HelixTenBillionConfig,
        HelixTenBillionMemoryEngine,
    )

    kv_cfg = HelixTenBillionConfig(
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        full_attn_layers=2,
        l0_hot_window_tokens=8,
        n_sinks=2,
        wavelet="haar",
        wavelet_levels_t=2,
        wavelet_levels_h=1,
        l1_block_size=4,
        l2_block_size=8,
        l3_l2_ratio=2,
        l4_l3_ratio=2,
        l4_padic_arity=2,
        l4_padic_leaf_size=2,
        consolidation_threshold=0.50,
    )

    mono_cfg = MonologueConfig(
        thread_id="helix-10b-monologue",
        ledger_path=tmp_path / "monologue_10b.jsonl",
        max_kv_tokens_per_entry=8,
        auto_remediate_loops=False,
    )

    with HelixTenBillionMemoryEngine(kv_cfg, nvme_dir=tmp_path / "nvme_10b", device="cpu") as kv_engine:
        with ContinuousMonologueThread(mono_cfg, kv_engine=kv_engine) as thread:
            # Append enough rich thoughts to seal >= 3 cold Wave 13A pages on NVMe
            for idx in range(5):
                out = thread.append_thought(
                    f"Long-horizon memory entry {idx}: coupling E8 theta lattice shells with p-adic ultrametric index {idx * 17}."
                )
                assert out.executed is True
                assert out.entry is not None
                assert out.entry.kv_token_span is not None

            assert kv_engine.total_tokens >= 24
            assert kv_engine.num_l2_blocks >= 3

            # Even with Wave 16C attached, user preemption MUST stay strictly < 5 ms!
            t0 = time.perf_counter()
            pre = thread.yield_for_user_event("Interrupting 10B monologue with urgent question.")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert pre.within_budget_5ms is True
            assert pre.preempt_latency_ms < 5.0
            assert elapsed_ms < 5.0, f"10B-attached preemption took {elapsed_ms:.3f} ms"
            assert thread.status()["kv_10b"]["pending_sync_entries"] == 1

            # Resuming flushes pending anchor into the 10B KV engine cleanly
            res = thread.resume_after_user_event(
                pre.event_id,
                assistant_response="Answered urgent question using 10B lifelong context.",
            )
            assert res.kv_synced_entries == 2  # user anchor + assistant anchor
            assert thread.status()["kv_10b"]["pending_sync_entries"] == 0

            # Query 10B KV recall directly and via export_context_window
            recalled = thread.recall_from_10b_kv("E8 theta lattice p-adic ultrametric")
            assert recalled is not None
            assert recalled["attached"] is True
            assert recalled["recalled"] is True
            assert recalled["total_tokens_indexed"] == kv_engine.total_tokens
            assert recalled["output_norm"] > 0.0

            # Snapshot -> Wave 16C Spin(8) sleep_consolidate -> bit-exact 0.0 rollback!
            snap = thread.create_snapshot("before_10b_sleep")
            ckpt = thread.consolidate_to_spin8(reason="wave16c_sleep_test")
            assert ckpt.accepted is True
            assert ckpt.backend == "helix_10b_engine"
            assert ckpt.orthogonality_error < 1e-5
            assert ckpt.evicted_bytes > 0
            assert kv_engine.consolidated_blocks >= 1

            rb = thread.rollback_to_snapshot(snap)
            assert rb.bit_exact is True
            assert rb.kv_engine_bit_exact is True
            assert rb.max_abs_diff == 0.0
            assert kv_engine.state_sha256() == snap.kv_engine_state_sha256
            assert thread.state_sha256() == snap.state_sha256

            # Bridge export includes 10B KV recall metadata and strict JSON compliance
            payload = thread.bridge_payload(max_tokens=512, query_text="E8 theta lattice")
            assert payload["status"]["kv_10b"]["attached"] is True
            assert payload["status"]["kv_10b"]["telemetry_summary"]["total_tokens_indexed"] == kv_engine.total_tokens
            assert payload["context_window"]["kv_recalled_context"]["recalled"] is True
            assert payload["context_window"]["used_tokens"] <= 512
            json.dumps(payload, allow_nan=False)


# =============================================================================
# 7. Telemetry, Token-Budgeted Export & Fail-Closed Validation
# =============================================================================


def test_bridge_api_export_context_window_budgets_and_fail_closed_validation(tmp_path: Path) -> None:
    """Verify strict `used_tokens <= max_tokens`, anchor/summary preservation, JSON safety, and bounds."""
    cfg = MonologueConfig(
        thread_id="bridge-export-01",
        ledger_path=tmp_path / "bridge.jsonl",
        spin8_d_model=32,
        auto_remediate_loops=False,
    )

    with ContinuousMonologueThread(cfg) as thread:
        for i in range(15):
            thread.append_thought(
                f"Detailed autonomous analysis #{i}: examining orthogonal projection spectrum and compression ratio {100 + i}."
            )
        rec = thread.yield_for_user_event("User anchor: prioritize verifier calibration next.")
        thread.resume_after_user_event(
            rec.event_id,
            assistant_response="Prioritizing speculative verifier calibration.",
        )
        ckpt = thread.consolidate_to_spin8(reason="bridge_summary_test")
        assert ckpt.accepted is True

        for i in range(5):
            thread.append_thought(
                f"Post-sleep verification thought #{i}: evaluating MTP tree acceptance depth {i + 2}."
            )

        archived_before = thread.total_tokens_archived
        entries_before = len(thread.entries)

        # Verify strict token ceiling across tight & generous budgets
        for budget in (16, 32, 96, 256, 1024):
            exp = thread.export_context_window(budget, system_preamble="HELIX Continuous Mode")
            assert exp.used_tokens <= budget, f"Budget {budget} exceeded: {exp.used_tokens}"
            assert estimate_tokens(exp.rendered_text) <= budget
            assert exp.truncated_archive is False
            assert exp.total_archived_tokens == archived_before
            assert exp.total_archived_entries == entries_before
            seqs = [e["seq"] for e in exp.included_entries]
            assert seqs == sorted(seqs), "Included entries must remain strictly chronological"
            assert exp.messages[0]["role"] == "system"
            json.dumps(exp.to_dict(), allow_nan=False)

        # Generous window includes both pinned user/assistant anchors AND Spin(8) consolidation summary
        wide = thread.export_context_window(1024)
        assert len(wide.pinned_anchors) == 2
        assert len(wide.consolidated_summaries) == 1
        roles = [m["role"] for m in wide.messages]
        assert "user" in roles and "assistant" in roles
        assert thread.to_prompt_messages(1024) == wide.messages

        st = thread.status()
        assert st["version"] == VERSION
        assert st["never_truncating"] is True
        assert st["max_context_tokens"] == MAX_CONTEXT_TOKENS_10B
        json.dumps(st, allow_nan=False)

        # Fail-closed validation checks
        with pytest.raises(ValueError):
            thread.export_context_window(0)
        with pytest.raises(ValueError):
            thread.export_context_window(-10)
        with pytest.raises(ValueError):
            thread.append_thought("bad meta", metadata={"nan_val": float("nan")})
        with pytest.raises(RuntimeError):
            thread.resume_after_user_event()  # not currently preempted

    # Config fail-closed bounds
    with pytest.raises(ValueError):
        MonologueConfig(thread_id="   ")
    with pytest.raises(ValueError):
        MonologueConfig(spin8_d_model=30)  # not a multiple of 8
    with pytest.raises(ValueError):
        MonologueConfig(preempt_budget_ms=float("nan"))
    with pytest.raises(ValueError):
        MonologueConfig(loop_repeat_threshold=1)
