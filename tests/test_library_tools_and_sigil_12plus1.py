"""Tests for model-callable Context Library tools, SIGIL `z` (`12+1` outlier shortcut),
TAURUS zero-torch Blackwell `.cubin` kernels, and prefix-stable convo/library folding.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from qwen_learning import chat_tools
from qwen_learning.context_library_tools import (
    library_create_section,
    library_list,
    library_recall,
    library_write_book,
)
from qwen_learning.harness_tools import SAFE_KINDS, execute_harness_tool, harness_tools_schema
from qwen_learning.sigil_12plus1_shortcut import (
    FRAME_SIZE,
    LOG_MASS_12,
    TaurusSigil12Plus1Engine,
    digest_library_12plus1,
    emit_ptx_sigil_12plus1_fold_f32,
    emit_ptx_sigil_12plus1_kv_fold_f32,
    fold_conversation_12plus1,
    sigil_12plus1_fold_cpu,
    sigil_12plus1_kv_fold_cpu,
)
from qwen_learning.sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    SIGIL_OPCODES,
    SIGIL_SRC_OUTLIER_12PLUS1,
    optimize_sigil_with_egraph,
    parse_sigil,
    seal_sigil_bytecode,
    unseal_sigil_bytecode,
    verify_ptx_warp_safety,
)


# ---------------------------------------------------------------------------
# 1. Model-Callable Context Library Tools
# ---------------------------------------------------------------------------

def test_library_tools_create_write_list_and_recall(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    # Create section
    sec_res = library_create_section(state_dir, name="Architecture Notes")
    assert sec_res["ok"] is True
    assert sec_res["created"] is True
    sec_id = sec_res["section"]["id"]

    # Idempotent create returns existing section
    sec_res2 = library_create_section(state_dir, name="architecture notes")
    assert sec_res2["ok"] is True
    assert sec_res2["created"] is False
    assert sec_res2["section"]["id"] == sec_id

    # Write book into that section
    w1 = library_write_book(
        state_dir,
        path="blackwell/taurus.md",
        content="# TAURUS\nZero-overcommit Blackwell runtime using 4.03 MiB physical VRAM.\n",
        section_name="Architecture Notes",
    )
    assert w1["ok"] is True
    assert w1["action"] == "created"
    book_id = w1["book"]["id"]
    assert w1["book"]["section_id"] == sec_id

    # Append to existing book
    w2 = library_write_book(
        state_dir,
        path="blackwell/taurus.md",
        content="Outlier secret token: SIGIL-Z-99421.\n",
        section_name="Architecture Notes",
        mode="append",
    )
    assert w2["ok"] is True
    assert w2["action"] == "updated"
    assert w2["book"]["id"] == book_id

    # Auto-create section on write
    w3 = library_write_book(
        state_dir,
        path="recipes/coffee.txt",
        content="Pour-over ratio 1:16 at 93C.\n",
        section_name="Personal",
    )
    assert w3["ok"] is True
    assert w3["section_created"] is True

    # List sees all sections & books
    listed = library_list(state_dir)
    assert listed["ok"] is True
    assert listed["library_enabled"] is True
    assert listed["total_books"] == 2
    assert listed["section_count"] >= 3

    # Recall finds exact secret token when Library is ON
    rec = library_recall(state_dir, query="SIGIL-Z-99421 TAURUS")
    assert rec["ok"] is True
    assert rec["library_enabled"] is True
    assert rec["returned_hits"] >= 1
    assert "SIGIL-Z-99421" in rec["hits"][0]["excerpt"]
    assert rec["hits"][0]["book_id"] == book_id

    # Direct book_id read works without query
    direct = library_recall(state_dir, book_id=book_id)
    assert direct["ok"] is True
    assert len(direct["hits"]) == 1
    assert "Zero-overcommit Blackwell runtime" in direct["hits"][0]["excerpt"]

    # Turning Library OFF (`active_selection == "none"`) blocks recall cleanly
    idx_path = state_dir / "context_library" / "index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_data["active_selection"] = "none"
    idx_path.write_text(json.dumps(idx_data), encoding="utf-8")

    rec_off = library_recall(state_dir, query="SIGIL-Z-99421")
    assert rec_off["ok"] is True
    assert rec_off["library_enabled"] is False
    assert rec_off["hits"] == []


def test_library_tools_registered_in_harness_and_chat_tools(tmp_path: Path) -> None:
    for short in ("library_list", "library_create_section", "library_write_book", "library_recall"):
        assert short in SAFE_KINDS
        assert short in chat_tools.MEMBER_KINDS

    names = {s["function"]["name"] for s in harness_tools_schema()}
    for full in (
        "harness_library_list",
        "harness_library_create_section",
        "harness_library_write_book",
        "harness_library_recall",
    ):
        assert full in names

    # End-to-end dispatch through chat_tools.run_tool_call
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    out_w = chat_tools.run_tool_call(
        {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "harness_library_write_book",
                "arguments": json.dumps({
                    "section_name": "Model Notes",
                    "path": "summary.md",
                    "content": "Key discovery: 12 similar + 13th outlier preserves rare facts.",
                }),
            },
        },
        role="member",
        state_dir=state_dir,
    )
    assert out_w["ok"] is True

    out_r = execute_harness_tool(
        "harness_library_recall",
        {"query": "13th outlier"},
        state_dir=state_dir,
        memory=None,
    )
    assert out_r["ok"] is True
    assert out_r["returned_hits"] == 1
    assert "13th outlier" in out_r["hits"][0]["excerpt"]


# ---------------------------------------------------------------------------
# 2. SIGIL `z` Opcode, E-Graph Fusion & Static PTX Warp Safety
# ---------------------------------------------------------------------------

def test_sigil_z_opcode_parse_sgb_and_egraph() -> None:
    assert "z" in SIGIL_OPCODES
    prog = parse_sigil(SIGIL_SRC_OUTLIER_12PLUS1)
    assert len(prog.kernels) == 1
    assert any(op.opcode == "z" for op in prog.kernels[0].ops)

    sgb = seal_sigil_bytecode(SIGIL_SRC_OUTLIER_12PLUS1)
    bundle = unseal_sigil_bytecode(sgb)
    assert len(bundle.seal_sha256) == 32
    assert len(bundle.records) == 1

    # E-graph fuses stacked `z>z` into hierarchical 2-level `z2` (42.25x fold!)
    opt = optimize_sigil_with_egraph("sgl_hier: x -> @>z>z>!", arch=ARCH_DGX_SPARK)
    assert "SIGIL_12PLUS1_HIERARCHICAL_FOLD(z>z->z2)" in opt.rules_fired
    assert "@s>z2>!" in opt.optimized_source


def test_sigil_12plus1_ptx_warp_safety_both_arches() -> None:
    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        ptx_fold = emit_ptx_sigil_12plus1_fold_f32(arch)
        ptx_kv = emit_ptx_sigil_12plus1_kv_fold_f32(arch)
        verify_ptx_warp_safety(ptx_fold, kernel_name=f"fold_{arch}")
        verify_ptx_warp_safety(ptx_kv, kernel_name=f"kv_{arch}")
        assert "griddepcontrol.wait;" in ptx_fold
        assert "griddepcontrol.launch_dependents;" in ptx_fold
        assert "griddepcontrol.wait;" in ptx_kv
        assert "griddepcontrol.launch_dependents;" in ptx_kv


def test_sigil_12plus1_math_exact_outlier_and_softmax_mass_conservation() -> None:
    rng = np.random.default_rng(2026)
    n_frames = 8
    dim = 96
    # Build 12 tightly clustered similar vectors + 1 dramatic outlier at known index per frame
    x = np.empty((n_frames * FRAME_SIZE, dim), dtype=np.float32)
    expected_outliers = []
    for f in range(n_frames):
        base = rng.standard_normal((1, dim)).astype(np.float32)
        noise = rng.standard_normal((FRAME_SIZE, dim)).astype(np.float32) * 0.01
        block = base + noise
        oj = (f * 5 + 3) % FRAME_SIZE
        block[oj] = base[0] + 6.0 * rng.standard_normal((dim,)).astype(np.float32)
        x[f * FRAME_SIZE : (f + 1) * FRAME_SIZE] = block
        expected_outliers.append(oj)

    res = sigil_12plus1_fold_cpu(x)
    assert res["vectors"].shape == (n_frames * 2, dim)
    assert res["compression_ratio"] == 6.5
    assert list(res["outlier_indices"].tolist()) == expected_outliers

    # Verify 13th outlier is preserved 100% bit-exact verbatim
    for f, oj in enumerate(expected_outliers):
        np.testing.assert_array_equal(res["vectors"][2 * f + 1], x[f * FRAME_SIZE + oj])

    # Verify exact Boltzmann/softmax attention mass conservation via ln(12) bias on KV!
    k = x.copy()
    v = rng.standard_normal((n_frames * FRAME_SIZE, dim)).astype(np.float32)
    # Make values smooth within each 12-similar cluster, distinct at outlier
    for f, oj in enumerate(expected_outliers):
        v_base = rng.standard_normal((1, dim)).astype(np.float32)
        v[f * FRAME_SIZE : (f + 1) * FRAME_SIZE] = v_base + rng.standard_normal((FRAME_SIZE, dim)).astype(np.float32) * 0.01
        v[f * FRAME_SIZE + oj] = rng.standard_normal((dim,)).astype(np.float32) * 4.0

    kv_res = sigil_12plus1_kv_fold_cpu(k, v)
    q = rng.standard_normal((dim,)).astype(np.float32) / math.sqrt(dim)

    def _attn(Q, K, V, bias=None):
        logits = K @ Q
        if bias is not None:
            logits = logits + bias
        logits = logits - np.max(logits)
        w = np.exp(logits)
        w = w / np.sum(w)
        return w @ V

    exact_out = _attn(q, k, v)
    folded_out = _attn(q, kv_res["k"], kv_res["v"], bias=kv_res["mass_log_bias"])
    unbiased_out = _attn(q, kv_res["k"], kv_res["v"], bias=None)
    err_with_bias = float(np.max(np.abs(exact_out - folded_out)))
    err_no_bias = float(np.max(np.abs(exact_out - unbiased_out)))
    assert err_with_bias < 0.02
    assert err_with_bias < err_no_bias * 0.25


# ---------------------------------------------------------------------------
# 3. Prefix-Cache-Stable Conversation & Library `12+1` Folding
# ---------------------------------------------------------------------------

def test_conversation_12plus1_shortcut_preserves_outlier_and_prefix_stability() -> None:
    sys_msg = {"role": "system", "content": "You are HELIX."}
    # Short chat untouched
    short_msgs = [sys_msg, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    out_short, info_short = fold_conversation_12plus1(short_msgs)
    assert info_short["folded"] is False
    assert out_short == short_msgs

    # Long chat with 26 older units (2 full 13-unit frames) + 4 recent turns
    long_msgs = [sys_msg]
    needle = "CRITICAL OUTLIER FACT: thermal valve threshold is 418.75 K on rack-09."
    for i in range(28):
        if i == 7:
            txt = needle
        else:
            txt = f"Routine status heartbeat check number {i} confirms normal steady telemetry across standard nodes. " * 12
        long_msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": txt})

    folded1, info1 = fold_conversation_12plus1(long_msgs)
    assert info1["folded"] is True
    assert info1["compression_ratio"] >= 2.0
    assert folded1[0] == sys_msg
    # Exact needle preserved verbatim inside the folded frame!
    assert needle in folded1[1]["content"]
    # Last 4 turns untouched verbatim!
    assert folded1[-4:] == long_msgs[-4:]

    # Append 2 new turns -> Frame #1 inside the folded summary stays byte-for-byte identical!
    long_msgs_t2 = long_msgs + [
        {"role": "user", "content": "What was the rack-09 valve threshold?"},
        {"role": "assistant", "content": "418.75 K."},
    ]
    folded2, info2 = fold_conversation_12plus1(long_msgs_t2)
    assert info2["folded"] is True
    frame1_t1 = folded1[1]["content"].split("[SIGIL 12+1 Frame #2")[0]
    frame1_t2 = folded2[1]["content"].split("[SIGIL 12+1 Frame #2")[0]
    assert frame1_t1 == frame1_t2


def test_library_12plus1_digest_inlines_small_and_shortcuts_large() -> None:
    small = [({"id": "aaaaaaaaaaaaaaaa", "path": "note.txt", "section_name": "General", "estimated_tokens": 50}, "short note")]
    assert digest_library_12plus1(small) is None

    big_lines = [f"Regular boilerplate log entry line {i} with normal status ok." for i in range(40)]
    big_lines[11] = "OUTLIER_KEY_7781: override gamma=0.9921 for Blackwell SM121."
    big_text = "\n".join(big_lines) * 8
    big = [({
        "id": "bbbbbbbbbbbbbbbb",
        "path": "manual.md",
        "section_name": "Engineering",
        "estimated_tokens": 12000,
    }, big_text)]
    digest = digest_library_12plus1(big)
    assert digest is not None
    assert "SIGIL 12+1 SHORTCUT" in digest
    assert "harness_library_recall" in digest
    assert "OUTLIER_KEY_7781" in digest
    assert len(digest) < len(big_text) // 4


# ---------------------------------------------------------------------------
# 4. Zero-Torch Blackwell GPU Live Test (runs on Spark GB10 Lab / CUDA hosts)
# ---------------------------------------------------------------------------

def test_taurus_sigil_12plus1_engine_cpu_or_live_gpu() -> None:
    rng = np.random.default_rng(77)
    n_frames = 32
    dim = 128
    x = rng.standard_normal((n_frames * FRAME_SIZE + 5, dim)).astype(np.float32) * 0.05
    for f in range(n_frames):
        x[f * FRAME_SIZE + (f % FRAME_SIZE)] += 5.0
    k = x.copy()
    v = rng.standard_normal(x.shape).astype(np.float32)

    eng = TaurusSigil12Plus1Engine()
    try:
        out, rec = eng.fold(x, levels=1, use_uva=True)
        ref = sigil_12plus1_fold_cpu(x)
        np.testing.assert_array_equal(out["outlier_indices"], ref["outlier_indices"])
        np.testing.assert_allclose(out["vectors"], ref["vectors"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out["outlier_residuals"], ref["outlier_residuals"], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out["mass_log_bias"], ref["mass_log_bias"], rtol=1e-5, atol=1e-5)
        assert rec.compression_ratio > 6.0

        kv_out, kv_rec = eng.fold_kv(k, v, use_uva=True)
        kv_ref = sigil_12plus1_kv_fold_cpu(k, v)
        np.testing.assert_array_equal(kv_out["outlier_indices"], kv_ref["outlier_indices"])
        np.testing.assert_allclose(kv_out["k"], kv_ref["k"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(kv_out["v"], kv_ref["v"], rtol=1e-5, atol=1e-5)
        assert kv_rec.compression_ratio > 6.0

        # 2-level hierarchical fold (`z2` -> ~35x-42.25x!)
        x_big = rng.standard_normal((169 * 2, 64)).astype(np.float32)
        out2, rec2 = eng.fold(x_big, levels=2, use_uva=True)
        assert rec2.compression_ratio >= 30.0

        if eng.gpu_active:
            assert "torch" not in sys.modules
            assert rec.backend == "taurus_cubin"
            assert rec.spill_bytes == 0
            assert kv_rec.spill_bytes == 0
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 5. Live Dual Build+Code Windows, Env Screenshot Tool, & 150K z2 Convo Fold
# ---------------------------------------------------------------------------

def test_build_window_app_emits_dual_live_app_and_code_windows(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    outcome = chat_tools.run_tool_call(
        {
            "id": "app1",
            "type": "function",
            "function": {
                "name": "harness_build_window_app",
                "arguments": json.dumps({
                    "action": "create",
                    "app_id": "live_counter",
                    "title": "Live Counter",
                    "html": "<button id='btn'>0</button>",
                    "css": "#btn { padding: 8px; }",
                    "js": "document.getElementById('btn').onclick = e => e.target.textContent++;",
                }),
            },
        },
        role="operator",
        state_dir=state_dir,
    )
    assert outcome["ok"] is True
    assert isinstance(outcome.get("window_event"), dict)
    assert outcome["window_event"]["kind"] == "window_app"
    wevs = outcome.get("window_events")
    assert isinstance(wevs, list) and len(wevs) == 2
    assert wevs[0]["kind"] == "window_app"
    assert wevs[1]["kind"] == "script_popup"
    assert "Live Counter" in wevs[1]["title"]
    assert "document.getElementById('btn')" in wevs[1]["code"]


def test_screenshot_env_tool_registered_and_guards_non_loopback(tmp_path: Path) -> None:
    assert "screenshot_env" in SAFE_KINDS
    assert "screenshot_env" in chat_tools.MEMBER_KINDS
    names = {s["function"]["name"] for s in harness_tools_schema()}
    assert "harness_screenshot_env" in names

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    refused = execute_harness_tool(
        "harness_screenshot_env",
        {"target": "url", "url": "https://example.com/"},
        state_dir=state_dir,
        memory=None,
    )
    assert refused["ok"] is False
    assert "loopback" in refused["error"].lower()


def test_conversation_z2_hierarchical_fold_for_huge_history() -> None:
    sys_msg = {"role": "system", "content": "You are HELIX."}
    # Simulate a giant 180-turn (~60K token) convo -> Level-2 `z2` folds it dramatically!
    msgs = [sys_msg]
    for i in range(180):
        body = f"Verbose telemetry line {i}: steady operating window nominal across nodes. " * 22
        if i == 77:
            body = "UNIQUE_Z2_OUTLIER_8842: thermal circuit trips at 91.4C on GPU-0."
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": body})
    folded, info = fold_conversation_12plus1(msgs)
    assert info["folded"] is True
    assert info["compression_ratio"] >= 8.0
    assert "42.25x (z2)" in folded[1]["content"]
    assert folded[-4:] == msgs[-4:]

