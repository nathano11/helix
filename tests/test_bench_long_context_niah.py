"""Wave 26C tests: Real-World Multi-Novel / Full-Repo Long-Context NIAH Benchmark Harness.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching live RTX 5090 (:8000) or Spark:
  1. Strict LF endings, valid AST, zero unregistered HELIX_* tokens, and zero eager heavy imports
     (`torch`/`triton`/`scipy`/`transformers` never loaded by import, `--help`, haystack builder,
     budget summary, or `--mode api`).
  2. Real `.md`/`.txt`/`.py` multi-novel and full-repo haystack builder (`build_corpus_haystack`)
     including `1M`-token (`1,048,576`) exact construction, multi-fact placement at exact depth
     percentiles (`5%`, `25%`, `50%`, `75%`, `95%`), zero data leakage, and fail-closed errors.
  3. Exact needle response grader (with `<think>` stripping & boundary protection) and pure-ASCII
     Markdown + bordered ASCII heatmap renderers.
  4. `--mode api` end-to-end against a real loopback HTTP mock OpenAI endpoint (`127.0.0.1:0`,
     never `:8000`), verifying `100%` perfect recall, degraded-depth honest failure, multi-fact
     grading, HTTP 500 fail-closed handling, and `--fail-fast`.
  5. `--mode pyramid` live CPU proof on Wave 16C `HelixTenBillionMemoryEngine` + Wave 20C
     `E8SimHashDAGKVStore`:
       - Zero short-context cold-pyramid slowdown (`archived_l2_pages == 0`, `0.0 ms` cold overhead,
         `0` NVMe preads, `cosine >= 0.999999` vs raw dense SDPA).
       - `O(log N)` cold recall scaling (`1K -> 4K -> 16K`, `16x` growth) with warm caches flushed
         to checksummed 2D-Wavelet NVMe pages (`100%` recall, real NVMe reads, decoy rejection).
       - Post-`Spin(8)` sleep consolidation (`100%` recall, `0` NVMe reads on evicted pages,
         `< 1e-5` Cayley orthogonality error, `< 0.5%` anchor forgetting, faster than cold NVMe).
       - Wave 20C DAG dedup (`8 B` exact-dup pointers, `>= 0.995` cosine, honest unique negative control).
  6. CLI entrypoints (`--mode budget`, `--mode api`, `--self-test`, `--output-json`).
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.bench_long_context_niah as niah


def _write_sample_novel_corpus(root: Path) -> Path:
    """Create a realistic multi-format (.md, .txt, .py) mini-library in `root`."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "novel_one.md").write_text(
        "\n".join(
            f"## Chapter {i}\n"
            f"At dawn the lighthouse keeper logged tidal currents along Cape Vernal {i}, "
            f"noting clear barometric pressure and steady eastern winds across the breakwater."
            for i in range(1, 80)
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "field_notes.txt").write_text(
        "\n".join(
            f"Entry {i}: Botanical surveyors cataloged coastal pines, granite outcrops, and "
            f"seasonal rainfall totals for watershed quadrant {i} in the northern basin."
            for i in range(1, 80)
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "trajectory.py").write_text(
        "\n".join(
            f"def integrate_arc_{i}(step_s: float, velocity: float) -> float:\n"
            f"    return (step_s * velocity + {i % 11 + 1} * 0.125) / 1.5\n"
            for i in range(1, 80)
        )
        + "\n",
        encoding="utf-8",
    )
    return root


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Lazy Heavy Import Checks
# =============================================================================


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 26C files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "scripts/bench_long_context_niah.py",
        "tests/test_bench_long_context_niah.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    script_text = (REPO_ROOT / "scripts/bench_long_context_niah.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in token_re.findall(script_text) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found in script: {unregistered}"


def test_lazy_torch_import_cli_help_haystack_budget_and_api_mode() -> None:
    """Importing the script, `--help`, haystack building, `--mode api`, and budget must NOT load torch."""
    code = "\n".join(
        [
            "import sys",
            "import scripts.bench_long_context_niah as m",
            "heavy0 = [k for k in ('torch', 'triton', 'scipy', 'transformers', 'numpy') if k in sys.modules]",
            "assert heavy0 == [], f'Heavy imports on module import: {heavy0}'",
            "hay = m.build_corpus_haystack(",
            "    documents=[('novel.md', 'Waves rolled across the harbor stone. ' * 240)],",
            "    target_tokens=1024, depth_pcts=(5, 50, 95)",
            ")",
            "assert hay.actual_tokens == 1024 and hay.zero_leakage_verified",
            "def _fake(_u, payload, _h, _t):",
            "    txt = payload['messages'][-1]['content']",
            "    ans = m._mock_openai_answer(txt)",
            "    return 200, {'choices': [{'message': {'content': ans}}], 'usage': {'prompt_tokens': 1024, 'completion_tokens': 4}}",
            "api = m.run_api_niah_benchmark(",
            "    url='http://mock.local/v1/chat/completions',",
            "    documents=[('novel.md', 'Waves rolled across the harbor stone. ' * 240)],",
            "    lengths=(512,), depth_pcts=(5, 95), transport_fn=_fake",
            ")",
            "assert api['all_cells_exact'] is True",
            "heavy_api = [k for k in ('torch', 'triton', 'scipy', 'transformers', 'numpy') if k in sys.modules]",
            "assert heavy_api == [], f'Heavy imports in api/haystack mode: {heavy_api}'",
            "bud = m.build_10b_to_100b_budget_summary()",
            "assert bud['tier_10b']['passes_ram_gate'] is True",
            "heavy_bud = [k for k in ('torch', 'triton', 'scipy', 'transformers') if k in sys.modules]",
            "assert heavy_bud == [], f'torch/heavy imported in budget mode: {heavy_bud}'",
        ]
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    help_proc = subprocess.run(
        [sys.executable, "-B", str(REPO_ROOT / "scripts/bench_long_context_niah.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--mode" in help_proc.stdout
    assert "--self-test" in help_proc.stdout


# =============================================================================
# 2. Token Parsing & Real Corpus / Multi-Novel / 1M Haystack Builder Tests
# =============================================================================


def test_parse_token_length_and_csv_helpers() -> None:
    """Human-friendly token length & depth CSV parsers work cleanly and fail closed on invalid inputs."""
    assert niah.parse_token_length(4096) == 4096
    assert niah.parse_token_length("4k") == 4096
    assert niah.parse_token_length("32K") == 32768
    assert niah.parse_token_length("128k") == 131072
    assert niah.parse_token_length("1m") == 1048576
    assert niah.parse_token_length("1_048_576") == 1048576
    assert niah.format_token_label(4096) == "4K"
    assert niah.format_token_label(131072) == "128K"
    assert niah.format_token_label(1048576) == "1M"
    assert niah.parse_csv_lengths("4k, 32k, 128k") == [4096, 32768, 131072]
    assert niah.parse_csv_depths("5%, 25, 50, 75, 95%") == [5.0, 25.0, 50.0, 75.0, 95.0]

    for bad in (0, -10, True, "", "nan", "inf", "-4k"):
        with pytest.raises(ValueError):
            niah.parse_token_length(bad)  # type: ignore[arg-type]

    for bad_d in ("-1", "101", "nan", ""):
        with pytest.raises(ValueError):
            niah.parse_csv_depths(bad_d)


def test_tokenize_preserving_lossless_roundtrip() -> None:
    """Preserving tokenizer must reconstruct any prose/code string bit-identically."""
    samples = [
        "",
        "Hello, world!\n",
        "    def compute(x_1: int, y_2: float = 3.14) -> bool:\n        return x_1 > y_2\n",
        "# Title\n\nParagraph with\ttabs, punctuation -- and `inline_code`!\n\n",
    ]
    for s in samples:
        toks = niah.tokenize_preserving(s)
        assert "".join(toks) == s
        assert niah.count_tokens(s) == len(toks)


def test_build_corpus_haystack_exact_lengths_depths_and_zero_leakage(tmp_path: Path) -> None:
    """Multi-novel .md/.txt/.py haystack achieves exact token length, exact depths, and zero leakage."""
    corpus_dir = _write_sample_novel_corpus(tmp_path / "library")

    hay_4k = niah.build_corpus_haystack(
        corpus_dir,
        target_tokens=4096,
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        facts_per_depth=1,
        seed=2026,
        keep_tokens=True,
    )
    assert hay_4k.actual_tokens == 4096
    assert hay_4k.tokens is not None and len(hay_4k.tokens) == 4096
    assert niah.count_tokens(hay_4k.text) == 4096
    assert hay_4k.zero_leakage_verified is True
    assert len(hay_4k.source_files) == 3
    assert len(hay_4k.needles) == 5

    # Verify non-overlapping exact ordering and accurate depth placement
    prev_end = -1
    for sp, req_d in zip(hay_4k.needles, (5.0, 25.0, 50.0, 75.0, 95.0)):
        assert sp.token_start > prev_end
        assert sp.token_end == sp.token_start + sp.token_length
        assert abs(sp.actual_depth_pct - req_d) <= 1.0
        assert sp.passphrase in hay_4k.text
        assert sp.passphrase not in sp.question
        assert "HELIX_" not in sp.passphrase
        prev_end = sp.token_end

    # Deterministic repeatability with identical seed vs distinct passphrases on different seed
    hay_4k_repeat = niah.build_corpus_haystack(
        corpus_dir,
        target_tokens=4096,
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        seed=2026,
    )
    assert hay_4k_repeat.haystack_sha256 == hay_4k.haystack_sha256
    hay_4k_other = niah.build_corpus_haystack(
        corpus_dir,
        target_tokens=4096,
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        seed=9999,
    )
    assert [n.passphrase for n in hay_4k_other.needles] != [n.passphrase for n in hay_4k.needles]

    # Multi-fact burial (2 distinct passphrases per depth -> 6 needles total)
    hay_multi = niah.build_corpus_haystack(
        corpus_dir,
        target_tokens=8192,
        depth_pcts=(10.0, 50.0, 90.0),
        facts_per_depth=2,
        seed=42,
    )
    assert hay_multi.actual_tokens == 8192
    assert len(hay_multi.needles) == 6
    assert len({n.passphrase for n in hay_multi.needles}) == 6

    # Fail-closed when allow_repeat=False and corpus is smaller than target_tokens
    tiny_doc = tmp_path / "tiny.txt"
    tiny_doc.write_text("Short archival sentence for repeat check.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_repeat"):
        niah.build_corpus_haystack(tiny_doc, target_tokens=2048, allow_repeat=False)

    # Collision-resalt leakage guard: put salt-0 passphrase into corpus -> generator must re-salt!
    base_n = niah.generate_verifiable_needle(0, seed=77, context_tokens=512, depth_pct=50.0)
    poisoned_corpus = f"Archive line containing {base_n['passphrase']} already on disk. " * 40
    hay_clean = niah.build_corpus_haystack(
        documents=[("poisoned.md", poisoned_corpus)],
        target_tokens=512,
        depth_pcts=(50.0,),
        seed=77,
    )
    assert hay_clean.zero_leakage_verified is True
    assert hay_clean.needles[0].passphrase != base_n["passphrase"]

    # Zero leakage in prompt instructions/questions
    sys_p, user_p = niah.build_niah_prompt(hay_4k)
    q_tail = user_p.split("=== END ARCHIVAL CORPUS ===", 1)[1]
    for sp in hay_4k.needles:
        assert sp.passphrase not in sys_p
        assert sp.passphrase not in q_tail


def test_build_corpus_haystack_default_repo_and_1m_tokens() -> None:
    """Default repo corpus builds exact 1M (1,048,576) real-token haystack with zero leakage."""
    hay_1m = niah.build_corpus_haystack(
        corpus_paths=None,
        target_tokens=1_048_576,
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        seed=2026,
    )
    assert hay_1m.actual_tokens == 1_048_576
    assert hay_1m.zero_leakage_verified is True
    assert len(hay_1m.source_files) >= 5
    assert hay_1m.corpus_repeat_factor <= 1.05
    assert len(hay_1m.needles) == 5
    for sp, req_d in zip(hay_1m.needles, (5.0, 25.0, 50.0, 75.0, 95.0)):
        assert abs(sp.actual_depth_pct - req_d) <= 0.1
        assert sp.passphrase in hay_1m.text


# =============================================================================
# 3. Grader & ASCII / Markdown Heatmap Renderer Tests
# =============================================================================


def test_grade_niah_response_exact_boundaries_and_think_strip() -> None:
    """Grader must strip `<think>` blocks, enforce token boundaries, and grade multi-fact accurately."""
    hay = niah.build_corpus_haystack(
        documents=[("doc.md", "Harbor tide log entry. " * 200)],
        target_tokens=512,
        depth_pcts=(20.0, 80.0),
        seed=123,
    )
    p1, p2 = hay.needles[0].passphrase, hay.needles[1].passphrase

    # Exact match inside markdown backticks + after <think> block
    g_ok = niah.grade_niah_response(f"<think>checking archive</think>\n1. `{p1}`\n2. **{p2}**.", hay.needles)
    assert g_ok["exact_match"] is True
    assert g_ok["recall"] == 1.0

    # Partial match (only 1 of 2 facts)
    g_half = niah.grade_niah_response(f"Answer: {p1} and UNKNOWN", hay.needles)
    assert g_half["exact_match"] is False
    assert g_half["recall"] == 0.5
    assert g_half["matched_passphrases"] == [p1]

    # Passphrase ONLY inside private <think> block -> must NOT get credit!
    g_think_only = niah.grade_niah_response(f"<think>found {p1} and {p2}</think> Sorry, I cannot answer.", hay.needles)
    assert g_think_only["exact_match"] is False
    assert g_think_only["recall"] == 0.0

    # Unclosed <think> block -> stripped fail-closed
    g_unclosed = niah.grade_niah_response(f"<think>still thinking {p1}", hay.needles)
    assert g_unclosed["recall"] == 0.0

    # Corrupted suffix must NOT match (boundary check!)
    g_corrupt = niah.grade_niah_response(f"{p1}X {p2}-EXTRA", hay.needles)
    assert g_corrupt["recall"] == 0.0


def test_render_niah_heatmap_markdown_and_ascii() -> None:
    """Heatmap renders clean pure-ASCII Markdown & bordered ASCII tables."""
    cells = [
        niah.CellGradeResult(4096, 5.0, ["A"], ["A"], 1.0, True, "A", 12.5, 4096, 4, 320.0),
        niah.CellGradeResult(4096, 50.0, ["B"], ["B"], 1.0, True, "B", 13.0, 4096, 4, 307.0),
        niah.CellGradeResult(4096, 95.0, ["C"], [], 0.0, False, "", 14.0, 4096, 4, 285.0),
        niah.CellGradeResult(32768, 5.0, ["D"], ["D"], 1.0, True, "D", 15.0, 32768, 4, 266.0),
        niah.CellGradeResult(32768, 50.0, ["E"], ["E"], 0.5, False, "E", 16.0, 32768, 4, 250.0),
        niah.CellGradeResult(32768, 95.0, ["F"], ["F"], 1.0, True, "F", 17.0, 32768, 4, 235.0),
    ]
    md = niah.render_niah_heatmap(cells, [4096, 32768], [5.0, 50.0, 95.0], fmt="markdown")
    asc = niah.render_niah_heatmap(cells, [4096, 32768], [5.0, 50.0, 95.0], fmt="ascii")

    # Strict ASCII safety for Windows cp1252 terminals
    md.encode("ascii")
    asc.encode("ascii")

    assert "4K (4,096)" in md and "32K (32,768)" in md
    assert "[##]" in md and "[==]" in md and "[  ]" in md
    assert "+---" in asc and "Overall NIAH Recall:" in asc

    with pytest.raises(ValueError):
        niah.render_niah_heatmap(cells, [4096], [5.0], fmt="html")


# =============================================================================
# 4. `--mode api` Live Loopback Mocked OpenAI HTTP Endpoint Tests
# =============================================================================


def test_api_mode_live_loopback_http_perfect_degraded_multifact_and_error(tmp_path: Path) -> None:
    """Exercise `--mode api` over real loopback HTTP (ephemeral port, never :8000!)."""
    corpus_dir = _write_sample_novel_corpus(tmp_path / "api_corpus")

    # 4a. Perfect extractive mock OpenAI server -> 100% recall across grid + multi-fact
    srv_ok = ThreadingHTTPServer(("127.0.0.1", 0), niah._make_mock_openai_handler(None))
    port_ok = srv_ok.server_address[1]
    thr_ok = threading.Thread(target=srv_ok.serve_forever, daemon=True)
    thr_ok.start()
    try:
        res_ok = niah.run_api_niah_benchmark(
            url=f"http://127.0.0.1:{port_ok}/v1/chat/completions",
            model="mock-qwen4-e8",
            corpus_paths=corpus_dir,
            lengths=(1024, 4096),
            depth_pcts=(5.0, 50.0, 95.0),
            facts_per_cell=2,
            seed=2026,
        )
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()

    assert res_ok["all_cells_exact"] is True
    assert res_ok["overall_recall"] == 1.0
    assert res_ok["total_cells"] == 6
    assert res_ok["error_cells"] == 0
    assert res_ok["zero_leakage_verified"] is True
    assert "4K (4,096)" in res_ok["heatmap_markdown"]
    assert "1K (1,024)" in res_ok["heatmap_ascii"]
    json.dumps(res_ok, allow_nan=False)

    # 4b. Depth-degraded mock (drops needles past 60% depth) -> honest partial recall
    srv_drop = ThreadingHTTPServer(("127.0.0.1", 0), niah._make_mock_openai_handler(0.60))
    port_drop = srv_drop.server_address[1]
    thr_drop = threading.Thread(target=srv_drop.serve_forever, daemon=True)
    thr_drop.start()
    try:
        res_drop = niah.run_api_niah_benchmark(
            url=f"http://127.0.0.1:{port_drop}/v1/chat/completions",
            corpus_paths=corpus_dir,
            lengths=(2048,),
            depth_pcts=(5.0, 50.0, 95.0),
            seed=2026,
        )
    finally:
        srv_drop.shutdown()
        srv_drop.server_close()

    assert res_drop["all_cells_exact"] is False
    by_depth = {c["depth_pct"]: c["recall"] for c in res_drop["cells"]}
    assert by_depth[5.0] == 1.0
    assert by_depth[50.0] == 1.0
    assert by_depth[95.0] == 0.0

    # 4c. HTTP 500 server error -> fail-closed cell with error string and fail_fast halt
    class _ErrHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = b'{"error": "simulated backend overload"}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv_err = ThreadingHTTPServer(("127.0.0.1", 0), _ErrHandler)
    port_err = srv_err.server_address[1]
    thr_err = threading.Thread(target=srv_err.serve_forever, daemon=True)
    thr_err.start()
    try:
        res_err = niah.run_api_niah_benchmark(
            url=f"http://127.0.0.1:{port_err}/v1/chat/completions",
            corpus_paths=corpus_dir,
            lengths=(1024,),
            depth_pcts=(5.0, 50.0, 95.0),
            fail_fast=True,
            seed=2026,
        )
    finally:
        srv_err.shutdown()
        srv_err.server_close()

    assert res_err["all_cells_exact"] is False
    assert res_err["total_cells"] == 1
    assert res_err["error_cells"] == 1
    assert res_err["cells"][0]["http_status"] == 500
    assert res_err["cells"][0]["recall"] == 0.0


# =============================================================================
# 5. `--mode pyramid` Live CPU 10B Memory Engine (Wave 16C + Wave 20C) Tests
# =============================================================================


def test_short_context_zero_cold_pyramid_overhead(tmp_path: Path) -> None:
    """Short contexts (<= hot_window) must incur 0.0 ms cold pyramid overhead and match raw SDPA."""
    corpus_dir = _write_sample_novel_corpus(tmp_path / "short_corpus")
    res = niah.measure_short_context_overhead(
        corpus_paths=corpus_dir,
        short_lengths=(256, 512, 1024),
        hot_window_tokens=2048,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        wavelet="db4",
        repeats=8,
        seed=2026,
    )
    assert res["passed"] is True
    assert res["all_zero_cold_pyramid_overhead"] is True
    assert res["all_exact_output_parity"] is True
    assert len(res["rows"]) == 3
    for row in res["rows"]:
        assert row["archived_l2_pages_queried"] == 0
        assert row["distant_cold_attended"] == 0
        assert row["nvme_preads_during_attend"] == 0
        assert row["cold_pyramid_overhead_ms"] == 0.0
        assert row["hot_l0_attended"] == row["context_tokens"]
        assert row["output_cosine_vs_raw"] >= 0.999999
        assert row["max_abs_diff_vs_raw"] < 1e-4
        assert row["needle_recalled"] is True


def test_pyramid_mode_cold_scaling_spin8_consolidation_and_dag_dedup(tmp_path: Path) -> None:
    """End-to-end CPU proof: zero short slowdown + 16x O(log N) cold recall + Spin(8) + Wave 20C DAG."""
    corpus_dir = _write_sample_novel_corpus(tmp_path / "pyr_corpus")
    res = niah.run_pyramid_niah_benchmark(
        corpus_paths=corpus_dir,
        lengths=(1024, 4096, 16384),
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        short_lengths=(256, 512),
        hot_window_short=1024,
        hot_window_cold=128,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        wavelet="db4",
        l3_l2_ratio=8,
        l4_l3_ratio=4,
        run_consolidation=True,
        run_dag_dedup=True,
        seed=2026,
        nvme_dir=tmp_path / "nvme_store",
    )

    assert res["all_gates_passed"] is True
    assert res["zero_leakage_verified"] is True
    assert res["short_context_zero_slowdown"]["passed"] is True

    cs = res["cold_scaling"]
    assert cs["all_recall_100_pct"] is True
    assert cs["all_cold_nvme_reads_verified"] is True
    assert cs["all_decoy_negative_controls_rejected"] is True
    assert cs["context_growth_x"] == 16.0
    assert cs["sublinear_scaling_verified"] is True
    assert len(cs["rows"]) == 3
    for row in cs["rows"]:
        assert row["cold_needle_recall"] == 1.0
        assert row["cold_token_id_recall"] == 1.0
        assert row["mean_value_cosine"] >= 0.95
        assert row["cold_nvme_reads_verified"] is True
        assert row["decoy_rejected"] is True
    # Fraction of NVMe archive pages read must shrink sharply as context grows 16x
    assert cs["rows"][-1]["archive_pages_read_fraction"] < cs["rows"][0]["archive_pages_read_fraction"] * 0.25

    cons = res["spin8_sleep_consolidation"]
    assert cons is not None and cons["passed"] is True
    assert cons["accepted"] is True
    assert cons["evicted_pages"] == 5
    assert cons["direct_spin8_recall"] == 1.0
    assert cons["post_eviction_attend_recall"] == 1.0
    assert cons["all_zero_nvme"] is True
    assert cons["cayley_is_orthogonal"] is True
    assert cons["max_orthogonality_error"] < 1e-5
    assert cons["max_anchor_forgetting"] < 0.005
    assert cons["consolidation_speedup_x"] > 1.5

    dag = res["wave20c_dag_dedup"]
    assert dag is not None and dag["passed"] is True
    assert dag["exact_dup_pointer_bytes"] == 8
    assert dag["dedup_ratio_x"] >= 2.0
    assert dag["min_reconstructed_cosine"] >= 0.995
    assert dag["unique_negative_control_false_dups"] == 0
    assert 0.98 <= dag["unique_negative_control_dedup_x"] <= 1.05

    bud = res["budget_1b_to_100b"]
    assert bud["tier_1b"]["passes_ram_gate"] is True
    assert bud["tier_10b"]["passes_ram_gate"] is True
    assert bud["tier_100b_dag_10x"]["passes_ram_gate"] is True

    # Strict JSON receipt + printable report check
    encoded = json.dumps(res, allow_nan=False)
    assert len(encoded) > 500
    report = niah._format_pyramid_report(res, heatmap_fmt="both")
    report.encode("ascii")
    assert "Verdict:" in report


def test_pyramid_non_multiple_of_64_length_zero_boundary_crack(tmp_path: Path) -> None:
    """Non-64-aligned context lengths (e.g. 1000 tokens) must still achieve 100% recall cleanly."""
    corpus_dir = _write_sample_novel_corpus(tmp_path / "odd_len_corpus")
    res = niah.run_pyramid_niah_benchmark(
        corpus_paths=corpus_dir,
        lengths=(1000,),
        depth_pcts=(5.0, 25.0, 50.0, 75.0, 95.0),
        short_lengths=(256,),
        hot_window_short=512,
        hot_window_cold=64,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        wavelet="haar",
        run_consolidation=True,
        run_dag_dedup=False,
        seed=2026,
        nvme_dir=tmp_path / "nvme_odd",
    )
    assert res["all_gates_passed"] is True
    assert res["cold_scaling"]["rows"][0]["cold_needle_recall"] == 1.0
    assert res["cold_scaling"]["rows"][0]["cold_token_id_recall"] == 1.0


# =============================================================================
# 6. CLI Entrypoints & `--self-test` Verification
# =============================================================================


def test_cli_budget_mode_and_self_test_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `--mode budget` and `--self-test` must exit 0 and emit valid JSON receipts."""
    budget_out = tmp_path / "budget.json"
    rc_bud = niah.main(["--mode", "budget", "--output-json", str(budget_out)])
    assert rc_bud == 0
    bud_data = json.loads(budget_out.read_text(encoding="utf-8"))
    assert bud_data["tier_1b"]["passes_ram_gate"] is True
    assert bud_data["tier_10b"]["passes_ram_gate"] is True
    capsys.readouterr()

    st_out = tmp_path / "selftest.json"
    rc_st = niah.main(["--self-test", "--output-json", str(st_out)])
    assert rc_st == 0
    st_data = json.loads(st_out.read_text(encoding="utf-8"))
    assert st_data["all_gates_passed"] is True
    assert st_data["haystack_builder_passed"] is True
    assert st_data["api_mode_passed"] is True
    assert st_data["pyramid_mode_passed"] is True
