"""Wave 49 tests: 1-Second Lagged Async Live Generation Checker & Loop/Mistake Guardian.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`, `SIGIL_FORCE_CPU="1"`) verifying:
  1. Hygiene: zero top-level heavy imports (AST + fresh subprocess), strict LF (`CR=0`),
     trailing newline, and zero unregistered `HELIX_*` tokens.
  2. `<tool_call>.<tool_call>.` stall & repeated identical tool-call loop hard auto-stop
     with clean truncated prefix before the loop began.
  3. Cyclic prose loops (period-1/2/3 sentences), phrase n-gram loops, reasoning loops,
     and degenerate punctuation/newline floods -> hard auto-stop + clean prefix.
  4. Normal long non-looping output (technical prose, markdown tables, JSON arrays,
     valid Python code, numbered lists, live unclosed fences) -> ZERO false positives!
  5. Mistake / self-contradiction / garble flagger + surgical wording correction via
     mocked tiny helper model (plus strict `< 2s` timeout & fail-open error handling).
  6. Async background monitor thread (`create_stream_checker`) + zero-stall latency
     (`< 5 ms` per check even on 50K-char streams) + baked critic telemetry bridge.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any
from unittest import mock

import pytest

from qwen_learning.lagged_live_checker import (
    DEFAULT_LAG_SECONDS,
    MAX_HELPER_TIMEOUT_SECONDS,
    VERSION,
    CheckerEvent,
    LaggedCheckerConfig,
    LaggedLiveChecker,
    create_stream_checker,
    detect_generation_loop,
    detect_generation_mistakes,
    make_http_helper_fn,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene: Zero Top-Level Heavy Imports, Strict LF, Zero Unregistered Tokens
# =============================================================================


def test_zero_top_level_heavy_imports_and_clean_subprocess_import() -> None:
    """Module must stay pure stdlib with zero eager torch/numpy/transformers imports."""
    src = (REPO_ROOT / "qwen_learning/lagged_live_checker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers", "requests", "httpx"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    code = (
        "import importlib.util, json, sys; "
        "spec = importlib.util.spec_from_file_location('lagged_standalone', 'qwen_learning/lagged_live_checker.py'); "
        "standalone = importlib.util.module_from_spec(spec); "
        "sys.modules['lagged_standalone'] = standalone; "
        "spec.loader.exec_module(standalone); "
        "heavy_standalone = [m for m in ('torch', 'numpy', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy_standalone == [], f'Standalone import pulled heavy modules: {heavy_standalone}'; "
        "import qwen_learning.lagged_live_checker as mod; "
        "chk = mod.create_stream_checker('hello', auto_start=False); "
        "chk.feed(text='Normal response without loops.'); "
        "evts = chk.check_now(); "
        "assert evts == []; "
        "json.dumps(chk.status(), allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('lagged-live-checker')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess hygiene check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 49 files must use strict LF (`CR=0`), trailing LF, and zero unregistered tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/lagged_live_checker.py",
        "tests/test_lagged_live_checker.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        text = raw.decode("utf-8")
        unregistered = sorted({tok for tok in pat.findall(text) if tok not in registered})
        assert unregistered == [], f"Unregistered tokens found in {rel}: {unregistered}"


# =============================================================================
# 2. `<tool_call>.<tool_call>.` & Tool-Call Loop Hard Auto-Stop
# =============================================================================


def test_tool_call_dot_stall_auto_stops_and_truncates_clean_prefix() -> None:
    """`<tool_call>.<tool_call>.` stalls must trigger hard auto-stop and clean prefix truncation."""
    cancelled = threading.Event()
    received: list[CheckerEvent] = []

    checker = create_stream_checker(
        "Summarize the status of the cluster.",
        cancel_fn=cancelled.set,
        event_sink=received.append,
        auto_start=False,
    )
    checker.feed(text="The cluster has 2 healthy nodes (PC :8000 and Spark :8091).")
    checker.feed(text="<tool_call>.<tool_call>.<tool_call>.<tool_call>.")

    evts = checker.check_now()
    assert cancelled.is_set() is True
    assert checker.loop_stopped is True
    assert len(evts) == 1
    assert len(received) == 1

    evt = evts[0]
    assert evt.kind == "loop_stop"
    assert evt.action == "stop_loop"
    assert evt.severity >= 0.95
    assert evt.clean_prefix == "The cluster has 2 healthy nodes (PC :8000 and Spark :8091)."
    assert "<tool_call>" not in (evt.clean_prefix or "")
    assert evt.suggested_steering
    json.dumps(evt.to_dict(), allow_nan=False)


def test_repeated_identical_tool_call_events_auto_stop_but_distinct_calls_pass() -> None:
    """3 identical structured tool calls auto-stop; distinct legitimate tool calls do not."""
    cancelled = threading.Event()
    checker = create_stream_checker("Inspect files", cancel_fn=cancelled.set, auto_start=False)
    checker.feed(text="Checking workspace files.")
    checker.feed(tool_call={"name": "read_file", "arguments": {"path": "a.py"}})
    checker.feed(tool_call={"name": "read_file", "arguments": {"path": "b.py"}})
    assert checker.check_now() == []
    assert cancelled.is_set() is False

    # Now repeat identical call 3 consecutive times
    for _ in range(3):
        checker.feed(tool_call={"name": "read_file", "arguments": {"path": "stuck.py"}})
    evts = checker.check_now()
    assert cancelled.is_set() is True
    assert len(evts) == 1
    assert evts[0].kind == "loop_stop"
    assert evts[0].action == "stop_loop"
    assert evts[0].clean_prefix == "Checking workspace files."


# =============================================================================
# 3. Cyclic Prose Loops, N-Gram Loops, Floods & Reasoning Loops
# =============================================================================


def test_cyclic_prose_loops_period_1_2_3_auto_stop() -> None:
    """Period-1, period-2, and period-3 cyclic prose loops all trigger stop_loop + clean prefix."""
    # Period-1 repeating sentence
    p1 = (
        "Intro summary is ready. "
        "We should now verify the memory layout carefully. " * 4
    )
    res1 = detect_generation_loop(p1)
    assert res1.detected is True
    assert res1.action == "stop_loop"
    assert res1.clean_prefix == "Intro summary is ready. We should now verify the memory layout carefully."

    # Period-2 cyclic prose loop
    p2 = (
        "Setup complete.\n"
        "First we inspect the KV cache shards. Second we flush the staging buffer. " * 3
    )
    res2 = detect_generation_loop(p2)
    assert res2.detected is True
    assert res2.action == "stop_loop"
    assert res2.loop_type == "cyclic_sentence_loop"
    assert res2.clean_prefix.startswith("Setup complete.")
    assert len(res2.clean_prefix) < len(p2) // 2 + 20

    # Period-3 cyclic prose loop
    p3 = (
        "Overview:\n"
        "Alpha validates the request payload. "
        "Beta dispatches the kernel batch. "
        "Gamma records timing telemetry. " * 2
    )
    res3 = detect_generation_loop(p3)
    assert res3.detected is True
    assert res3.action == "stop_loop"
    assert res3.loop_type == "cyclic_sentence_loop"
    assert res3.clean_prefix.count("Alpha validates the request payload.") == 1


def test_ngram_phrase_loop_punctuation_flood_and_reasoning_loop() -> None:
    """Phrase n-gram repeats, punctuation/newline floods, and reasoning loops auto-stop."""
    ngram_text = "Starting analysis: " + ("checking the memory buffer and " * 5)
    res_ng = detect_generation_loop(ngram_text)
    assert res_ng.detected is True
    assert res_ng.action == "stop_loop"
    assert res_ng.clean_prefix.startswith("Starting analysis:")
    assert res_ng.clean_prefix.count("checking the memory buffer") <= 1

    flood_text = "Final computed score is 98.4" + ("." * 40)
    res_fl = detect_generation_loop(flood_text)
    assert res_fl.detected is True
    assert res_fl.action == "stop_loop"
    assert res_fl.clean_prefix == "Final computed score is 98.4"

    nl_flood = "Done writing section." + ("\n" * 16)
    res_nl = detect_generation_loop(nl_flood)
    assert res_nl.detected is True
    assert res_nl.clean_prefix == "Done writing section."

    # Reasoning-channel loop stops generation while keeping clean answer text intact
    cancelled = threading.Event()
    checker = create_stream_checker("Explain caching", cancel_fn=cancelled.set, auto_start=False)
    checker.feed(text="Caching keeps hot KV blocks resident.")
    checker.feed(reasoning="Wait let me double check this step carefully. " * 5)
    evts = checker.check_now()
    assert cancelled.is_set() is True
    assert len(evts) == 1
    assert evts[0].kind == "loop_stop"
    assert evts[0].clean_prefix == "Caching keeps hot KV blocks resident."


# =============================================================================
# 4. Normal Long Non-Looping Output (ZERO False Positives!)
# =============================================================================


def test_normal_long_non_looping_output_zero_false_positives() -> None:
    """Long prose, markdown tables, JSON arrays, Python code, and unclosed live fences must NOT trigger."""
    cancelled = threading.Event()
    received: list[CheckerEvent] = []
    checker = create_stream_checker(
        "Provide a detailed architecture overview with metrics, JSON config, and Python example.",
        cancel_fn=cancelled.set,
        event_sink=received.append,
        auto_start=False,
    )

    sections: list[str] = [
        "# HELIX Dual-Node Architecture Overview\n\n",
        "The PC node serves local interactive chat on port 8000, while the DGX Spark node serves "
        "high-capacity unified-memory inference on port 8091. Both endpoints expose Server-Sent Events "
        "so streaming tokens reach the browser with minimal jitter.\n\n",
        "## Benchmark Table\n\n",
        "| Metric | PC (:8000) | DGX Spark (:8091) | Notes |\n",
        "|--------|------------|-------------------|-------|\n",
    ]
    for i in range(1, 16):
        sections.append(f"| Stage {i:02d} latency | {1.1 + i * 0.15:.2f} ms | {0.9 + i * 0.12:.2f} ms | Layer {i} |\n")

    sections.append("\n---\n\n## Structured JSON Registry\n\n```json\n[\n")
    json_rows = [
        f'  {{"id": {i}, "layer": "block_{i}", "precision": "nvfp4", "active": true}}'
        for i in range(1, 22)
    ]
    sections.append(",\n".join(json_rows) + "\n]\n```\n\n")

    sections.append("## Valid Python Helper\n\n```python\n")
    sections.append(
        "class StreamMetrics:\n"
        "    def __init__(self) -> None:\n"
        "        self.tokens = 0\n"
        "        self.latency_ms = 0.0\n\n"
        "    def record(self, count: int, ms: float) -> float:\n"
        "        self.tokens += count\n"
        "        self.latency_ms += ms\n"
        "        return self.tokens / max(self.latency_ms / 1000.0, 1e-6)\n"
        "```\n\n"
    )

    sections.append("## Numbered Rollout Checklist\n\n")
    for idx in range(1, 19):
        sections.append(
            f"{idx}. Verify subsystem checkpoint #{idx} completes cleanly under CPU-only unit tests "
            f"and emits deterministic telemetry metrics.\n"
        )

    # Also test an IN-PROGRESS unclosed fenced block (normal during live streaming!)
    sections.append("\n```python\ndef still_streaming_function(x):\n    return {\"value\": x\n")

    full_doc = "".join(sections)
    assert len(full_doc) > 3500

    # Stream in realistic 64-char chunks and run checks periodically
    for pos in range(0, len(full_doc), 64):
        checker.feed(text=full_doc[pos : pos + 64])
        if pos % 512 == 0:
            assert checker.check_now() == []

    assert checker.check_now() == []
    assert cancelled.is_set() is False
    assert checker.loop_stopped is False
    assert received == []


# =============================================================================
# 5. Mistake Flagger & Surgical Wording Correction via Mocked Tiny Helper Model
# =============================================================================


def test_mistake_flagger_catches_garble_syntax_and_contradictions() -> None:
    """Garble, invalid closed JSON/Python blocks, and prompt/internal contradictions are flagged."""
    # Garbled UTF-8 replacement chars
    ev_garble = detect_generation_mistakes("Explain TCP", "TCP uses \ufffd\ufffd\ufffd handshake packets.")
    assert any(e.kind == "mistake_flag" and "UTF-8" in e.reason for e in ev_garble)

    # Broken closed JSON block
    ev_json = detect_generation_mistakes(
        "Return config",
        'Here is the config:\n```json\n{"host": "127.0.0.1", "port": 8091,}\n```\n',
    )
    assert any(e.kind == "mistake_flag" and "Invalid JSON" in e.reason for e in ev_json)

    # Broken closed Python block
    ev_py = detect_generation_mistakes(
        "Write a function",
        "```python\ndef broken(x:\n    return x + 1\n```\n",
    )
    assert any(e.kind == "mistake_flag" and "Python SyntaxError" in e.reason for e in ev_py)

    # Prompt numeric constraint contradiction
    ev_num = detect_generation_mistakes(
        "Deploy the Spark service on port 8091 and summarize the command.",
        "Start the service on port 9999 to begin serving requests.",
    )
    assert any(e.kind == "mistake_flag" and "8091" in e.reason and "9999" in e.reason for e in ev_num)

    # Prompt JSON-only constraint violation
    ev_json_only = detect_generation_mistakes(
        "Respond strictly in valid JSON only.",
        "Sure! Here is a friendly explanation before I even think about writing any structured data.",
    )
    assert any(e.kind == "mistake_flag" and "JSON-only" in e.reason for e in ev_json_only)

    # Internal boolean self-contradiction
    ev_bool = detect_generation_mistakes(
        "Describe feature",
        "FlashAttention is enabled for this run. Later we note that FlashAttention is disabled.",
    )
    assert any(e.kind == "mistake_flag" and "contradiction" in e.reason.lower() for e in ev_bool)


def test_surgical_correction_via_mocked_tiny_helper_model_and_timeout_guard() -> None:
    """Mocked tiny helper emits surgical wording correction; slow/failing helper never stalls."""
    received: list[CheckerEvent] = []
    calls: list[tuple[str, str]] = []

    def mock_helper(prompt: str, draft_tail: str) -> dict[str, Any] | None:
        calls.append((prompt, draft_tail))
        if "port 8000" in draft_tail:
            return {
                "kind": "correction",
                "severity": 0.78,
                "reason": "DGX Spark serves on :8091 rather than :8000",
                "excerpt": "DGX Spark listens on port 8000",
                "correction": "DGX Spark listens on port 8091",
                "suggested_steering": "Use :8091 for DGX Spark and :8000 for the Windows PC.",
            }
        return None

    checker = create_stream_checker(
        "Which port does DGX Spark listen on?",
        event_sink=received.append,
        helper_fn=mock_helper,
        auto_start=False,
    )
    checker.feed(text="In the dual-node setup, DGX Spark listens on port 8000 for inference requests.")
    evts = checker.check_now(run_helper_sync=True)

    assert len(calls) == 1
    assert len(evts) == 1
    evt = evts[0]
    assert evt.kind == "correction"
    assert evt.action == "apply_correction"
    assert evt.source == "helper_model"
    assert evt.excerpt == "DGX Spark listens on port 8000"
    assert evt.correction == "DGX Spark listens on port 8091"
    assert "8091" in evt.suggested_steering
    assert received == [evt]

    # Verify strict < 2s timeout clamping in config and non-blocking timeout handling
    cfg = LaggedCheckerConfig(lag_seconds=0.5, helper_timeout_s=10.0)
    assert cfg.helper_timeout_s == MAX_HELPER_TIMEOUT_SECONDS < 2.0

    def slow_helper(prompt: str, draft_tail: str) -> dict[str, Any] | None:
        time.sleep(0.5)
        return {"kind": "mistake_flag", "reason": "too late"}

    fast_timeout_cfg = LaggedCheckerConfig(lag_seconds=0.5, helper_timeout_s=0.05, min_helper_delta_chars=10)
    slow_checker = LaggedLiveChecker(
        "Test prompt",
        helper_fn=slow_helper,
        config=fast_timeout_cfg,
    )
    slow_checker.feed(text="Some draft text long enough to trigger the helper verification hook.")
    t0 = time.perf_counter()
    slow_checker.check_now(run_helper_sync=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.35
    assert slow_checker.status()["helper_timeouts"] == 1


def test_make_http_helper_fn_parses_openai_compatible_response() -> None:
    """Pure-stdlib HTTP helper client parses JSON corrections cleanly with strict < 2s timeout."""
    fake_payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "kind": "correction",
                            "severity": 0.72,
                            "reason": "Typo in module name",
                            "excerpt": "lagged_live_cheker.py",
                            "correction": "lagged_live_checker.py",
                            "suggested_steering": "Fix spelling to lagged_live_checker.py.",
                        }
                    )
                }
            }
        ]
    }

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(fake_payload).encode("utf-8")

    captured_timeout: list[float] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        captured_timeout.append(timeout)
        return _FakeResp()

    helper = make_http_helper_fn("http://127.0.0.1:8091/v1/chat/completions", timeout_s=5.0)
    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = helper("Name the file", "Create lagged_live_cheker.py")
    assert out is not None
    assert out["correction"] == "lagged_live_checker.py"
    assert captured_timeout == [MAX_HELPER_TIMEOUT_SECONDS]


# =============================================================================
# 6. Async Background Thread, Zero-Stall Latency (< 5 ms), Baked Critic Bridge
# =============================================================================


def test_async_background_monitor_catches_loop_and_calls_cancel() -> None:
    """Real background monitor thread wakes on lag_seconds and auto-stops a live stream."""
    cancelled = threading.Event()
    received: list[CheckerEvent] = []

    with create_stream_checker(
        "Compute the summary",
        cancel_fn=cancelled.set,
        event_sink=received.append,
        lag_seconds=0.05,
    ) as checker:
        checker.feed(text="Summary ready: all checks green.")
        checker.feed(text="<tool_call>.<tool_call>.<tool_call>.")
        assert cancelled.wait(timeout=1.5) is True

    assert checker.loop_stopped is True
    assert checker.clean_prefix == "Summary ready: all checks green."
    assert len(received) == 1
    assert received[0].kind == "loop_stop"


def test_zero_stall_feed_and_check_latency_under_5ms() -> None:
    """feed() is ~0 ms on decode path and check_now() stays < 5 ms even at 50K chars."""
    checker = create_stream_checker("Long stream benchmark", auto_start=False)

    # Build a 50,000-char non-looping stream in 500 chunks and time feed()
    chunks = [
        f"Paragraph {i:04d}: node telemetry recorded bandwidth {410 + (i % 97)} GB/s at step {i * 7}.\n"
        for i in range(500)
    ]
    t_feed0 = time.perf_counter()
    for ch in chunks:
        checker.feed(text=ch)
    feed_total_ms = (time.perf_counter() - t_feed0) * 1000.0
    feed_per_chunk_ms = feed_total_ms / len(chunks)
    assert feed_per_chunk_ms < 0.5, f"feed() stalled decode path: {feed_per_chunk_ms:.4f} ms/chunk"

    # Measure 10 check_now() calls (forcing change each time) on the ~40K+ char buffer
    check_times_ms: list[float] = []
    for k in range(10):
        checker.feed(text=f"Tail update {k}: throughput remains steady at {500 + k} tok/s.\n")
        t0 = time.perf_counter()
        evts = checker.check_now()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        check_times_ms.append(dt_ms)
        assert evts == []

    max_ms = max(check_times_ms)
    assert max_ms < 5.0, f"check_now() exceeded 5 ms budget: max={max_ms:.3f} ms, all={check_times_ms}"
    st = checker.status()
    assert st["version"] == VERSION
    assert st["lag_seconds"] == DEFAULT_LAG_SECONDS
    assert st["max_check_ms"] < 5.0


def test_baked_critic_bridge_probe_and_telemetry_escalation() -> None:
    """attach_baked_critic_bridge connects cleanly to baked_lagged_self_critic telemetry."""
    cancelled = threading.Event()
    received: list[CheckerEvent] = []
    checker = create_stream_checker(
        "Reason carefully",
        cancel_fn=cancelled.set,
        event_sink=received.append,
        auto_start=False,
    )

    # Probe mode finds baked_lagged_self_critic without importing torch
    probe = checker.attach_baked_critic_bridge(None)
    assert probe["module_available"] is True
    assert probe["attached"] is False

    # Attach mock BakedLaggedSelfCriticHead-shaped `.status()` supplier
    state = {
        "last_step": {
            "drift_score": 0.74,
            "loop_score": 0.20,
            "instability_score": 0.12,
            "severity": 0.74,
            "rewind_flag": False,
            "steered": True,
            "step_index": 12,
        }
    }

    class _FakeBakedCritic:
        def status(self) -> dict[str, Any]:
            return dict(state)

    info = checker.attach_baked_critic_bridge(_FakeBakedCritic(), rewind_auto_stop=True)
    assert info["attached"] is True
    assert info["mode"] == "critic_head_status"

    checker.feed(text="Initial healthy explanation.")
    evts1 = checker.check_now()
    assert len(evts1) == 1
    assert evts1[0].kind == "mistake_flag"
    assert evts1[0].source == "baked_critic_bridge"
    assert cancelled.is_set() is False

    # Same step_index does not re-emit
    assert checker.check_now() == []

    # Escalate to rewind_flag -> triggers loop_stop + cancel_fn
    state["last_step"] = {
        "drift_score": 0.45,
        "loop_score": 0.91,
        "instability_score": 0.30,
        "severity": 0.91,
        "rewind_flag": True,
        "steered": True,
        "step_index": 13,
    }
    evts2 = checker.check_now()
    assert cancelled.is_set() is True
    assert len(evts2) == 1
    assert evts2[0].kind == "loop_stop"
    assert evts2[0].action == "stop_loop"
    assert evts2[0].source == "baked_critic_bridge"
    assert checker.status()["baked_critic_last"]["step_index"] == 13


def test_async_helper_delivery_error_isolation_and_long_stream_prefix_preservation() -> None:
    """Async helper delivers corrections off-thread; errors fail-open; >window_chars prefix stays intact."""
    got_correction = threading.Event()
    received: list[CheckerEvent] = []

    def sink(evt: CheckerEvent) -> None:
        received.append(evt)
        if evt.kind == "correction":
            got_correction.set()

    def async_helper(prompt: str, draft_tail: str) -> dict[str, Any] | None:
        if "wrong_name" in draft_tail:
            return {
                "kind": "correction",
                "severity": 0.7,
                "reason": "Wrong identifier spelling",
                "excerpt": "wrong_name",
                "correction": "right_name",
                "suggested_steering": "Use right_name instead of wrong_name.",
            }
        return None

    with create_stream_checker(
        "Explain right_name",
        event_sink=sink,
        lag_seconds=0.04,
        helper_fn=async_helper,
    ) as checker:
        checker.feed(text="The core entry point is called wrong_name and it handles all incoming SSE frames.")
        assert got_correction.wait(timeout=1.5) is True

    assert any(e.kind == "correction" and e.correction == "right_name" for e in received)

    # Raising helper fails open cleanly without crashing
    def exploding_helper(prompt: str, draft_tail: str) -> dict[str, Any] | None:
        raise RuntimeError("helper backend unavailable")

    err_checker = create_stream_checker(
        "Hello",
        helper_fn=exploding_helper,
        auto_start=False,
    )
    err_checker.feed(text="A sufficiently long healthy draft message so helper verification triggers.")
    assert err_checker.check_now(run_helper_sync=True) == []
    assert err_checker.status()["helper_errors"] == 1

    # > window_chars stream keeps entire pre-window prefix intact when truncating a late loop
    prefix = "".join(
        f"Section {i:03d}: verified bandwidth {300 + i} GB/s with zero packet loss.\n"
        for i in range(90)
    )
    assert len(prefix) > 4000
    long_checker = create_stream_checker("Long report", auto_start=False)
    long_checker.feed(text=prefix)
    long_checker.feed(text="<tool_call>.<tool_call>.<tool_call>.")
    evts = long_checker.check_now()
    assert len(evts) == 1
    assert evts[0].kind == "loop_stop"
    assert evts[0].clean_prefix == prefix.rstrip()


def test_real_baked_critic_step_output_telemetry_bridge_pure_python() -> None:
    """Real `CriticStepOutput.to_telemetry()` from `baked_lagged_self_critic` bridges without torch."""
    from qwen_learning.baked_lagged_self_critic import CriticStepOutput

    step_out = CriticStepOutput(
        h_steered=None,
        drift_score=0.72,
        loop_score=0.15,
        instability_score=0.10,
        severity=0.72,
        alpha=0.45,
        rewind_flag=False,
        steered=True,
        step_index=7,
    )
    checker = create_stream_checker("Check bridge", auto_start=False, baked_critic=step_out)
    checker.feed(text="Streaming explanation.")
    evts = checker.check_now()
    assert len(evts) == 1
    assert evts[0].kind == "mistake_flag"
    assert evts[0].source == "baked_critic_bridge"
    assert checker.status()["baked_critic_attached"] is True
    assert checker.status()["baked_critic_last"]["drift_score"] == pytest.approx(0.72, abs=1e-5)

