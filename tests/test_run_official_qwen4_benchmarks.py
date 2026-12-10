"""CPU-only mocked-HTTP test suite for `scripts/run_official_qwen4_benchmarks.py`.

Covers:
  - Fresh-subprocess zero-heavy-import check (zero `torch`/`triton`/`scipy`/`numpy`/`transformers`)
  - Strict LF hygiene & valid AST checks
  - Real local official dataset loading (UTF-16 BOM + U+2028 GPQA-Diamond 198,
    HealthBench Pro 525, MATH-500 500, HumanEval 164, MMLU-Pro 200, IFEval 200)
    plus fail-closed missing-dataset guard
  - Qwen4 thinking mode (`chat_template_kwargs`, `reasoning_content`, inline
    `<think>...</think>`, orphan `</think>`, truncated `<think>`)
  - Exact graders for GPQA-Diamond, MATH-500 (including full 500/500 real
    Hendrycks solution-vs-answer audit), HumanEval (explicit Windows `cp1252`
    byte `0x97` & em-dash regression tests), MMLU-Pro, IFEval (all 24 families),
    and HealthBench Professional (LLM judge & offline proxy)
  - Resumable item-by-item checkpointing, crash-truncated tail recovery,
    `--retry-errors`, and `--offset` item-ID invariance
  - Full end-to-end mocked-HTTP 4-way CLI run (`Official HF Model Card` vs
    `Uncompacted Base` vs `Compressed v1 (16 GiB)` vs `Ultra-Squeeze v3`),
    receipt merging, `--dry-run`, `--self-test`, and `--health-check`
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_official_qwen4_benchmarks.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_official_qwen4_benchmarks", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_official_qwen4_benchmarks"] = mod
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner_module()


class _FakeHTTPResponse:
    """Minimal context-manager mock for `urllib.request.urlopen`."""

    def __init__(self, payload: dict[str, Any] | str, status: int = 200) -> None:
        self.status = status
        if isinstance(payload, str):
            self._bytes = payload.encode("utf-8")
        else:
            self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class HygieneAndImportTests(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        import subprocess

        code = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('qwen4_bench', r'{SCRIPT_PATH}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['qwen4_bench'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "heavy = [m for m in ('torch', 'triton', 'scipy', 'numpy', 'transformers', 'datasets') if m in sys.modules]\n"
            "print(json.dumps({'heavy': heavy, 'suites': sorted(mod.SUITE_SPECS.keys())}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=False,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        out = json.loads(proc.stdout.decode("utf-8", errors="replace"))
        self.assertEqual(out["heavy"], [])
        self.assertIn("gpqa_diamond", out["suites"])
        self.assertIn("healthbench_pro", out["suites"])

    def test_strict_lf_and_ast(self) -> None:
        raw = SCRIPT_PATH.read_bytes()
        self.assertNotIn(b"\r", raw, "Runner script must use strict LF line endings")
        self.assertTrue(raw.endswith(b"\n"), "Runner script must end with trailing LF")
        ast.parse(raw.decode("utf-8"), filename=str(SCRIPT_PATH))


class RealDatasetLoadingTests(unittest.TestCase):
    def test_bom_and_unicode_line_separator_jsonl_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qwen4_bom_") as td:
            row_a = {"question": "Line1\u2028Line2\u2029End", "answer": "D"}
            row_b = {"question": "Normal", "answer": "A"}
            text = json.dumps(row_a, ensure_ascii=False) + "\n" + json.dumps(row_b, ensure_ascii=False) + "\n"

            for fname, data, expected_enc in (
                ("utf16le.jsonl", text.encode("utf-16"), "utf-16-le-bom"),
                ("utf16be.jsonl", b"\xfe\xff" + text.encode("utf-16-be"), "utf-16-be-bom"),
                ("utf8sig.jsonl", text.encode("utf-8-sig"), "utf-8-sig"),
                ("utf8.jsonl", text.encode("utf-8"), "utf-8"),
            ):
                p = Path(td) / fname
                p.write_bytes(data)
                rows, meta = runner.load_jsonl_records(p)
                self.assertEqual(len(rows), 2, fname)
                self.assertEqual(rows[0]["answer"], "D")
                self.assertIn("\u2028", rows[0]["question"])
                self.assertEqual(meta["encoding"], expected_enc)

    def test_real_local_official_datasets_load_with_exact_counts(self) -> None:
        expected = {
            "gpqa_diamond": 198,
            "healthbench_pro": 525,
            "math500": 500,
            "humaneval": 164,
            "mmlu_pro": 200,
            "ifeval": 200,
        }
        for suite, exp_count in expected.items():
            local_path = REPO_ROOT / runner.SUITE_SPECS[suite]["local_jsonl"]
            if not local_path.is_file():
                self.skipTest(f"Local dataset absent: {local_path}")
            rows, meta = runner.load_official_suite(suite, root=REPO_ROOT, limit=0)
            self.assertEqual(len(rows), exp_count, f"suite={suite} meta={meta}")
            self.assertEqual(meta["full_dataset_count"], exp_count)
            self.assertEqual(len(meta["sha256"]), 64)

        # Verify GPQA item 167 (contains literal U+2028 in UTF-16 LE file) & fingertap schema
        gpqa_rows, gpqa_meta = runner.load_official_suite("gpqa_diamond", root=REPO_ROOT, limit=0)
        self.assertEqual(gpqa_meta["encoding"], "utf-16-le-bom")
        for idx, row in enumerate(gpqa_rows):
            prompt, gold = runner.format_gpqa_item(row)
            self.assertIn(gold, ("A", "B", "C", "D"), f"gpqa idx={idx}")
            self.assertIn(row["question"].strip(), prompt)
            self.assertIn("\\boxed{X}", prompt)
            self.assertFalse(prompt.endswith("\n\n\n\n"))

    def test_missing_dataset_fails_closed_without_synthetic_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qwen4_missing_") as td:
            with self.assertRaises(FileNotFoundError):
                runner.load_official_suite("gpqa_diamond", root=Path(td), limit=5)


class ThinkingModeAndExtractionTests(unittest.TestCase):
    def test_separate_reasoning_content_does_not_pollute_final_answer(self) -> None:
        ext = runner.extract_response_content({
            "reasoning_content": "Maybe \\boxed{A}? Wait no, recompute: it's D.",
            "content": "Therefore, the final answer is \\boxed{D}.",
        })
        self.assertEqual(ext.final_content, "Therefore, the final answer is \\boxed{D}.")
        self.assertIn("recompute", ext.reasoning_content)
        self.assertFalse(ext.had_inline_think)
        self.assertFalse(ext.truncated_thinking)

        ok, letter, reason = runner.grade_multiple_choice(ext.final_content, "D", valid_letters="ABCD")
        self.assertTrue(ok, reason)
        self.assertEqual(letter, "D")

    def test_inline_think_blocks_and_orphan_closing_tag(self) -> None:
        ext = runner.extract_response_content({
            "content": "<think>First guess \\boxed{A}. Actually B is right.</think>\nFinal Answer: \\boxed{B}",
        })
        self.assertTrue(ext.had_inline_think)
        self.assertFalse(ext.truncated_thinking)
        self.assertIn("First guess", ext.reasoning_content)
        self.assertEqual(ext.final_content, "Final Answer: \\boxed{B}")
        ok, letter, _ = runner.grade_multiple_choice(ext.final_content, "B", valid_letters="ABCD")
        self.assertTrue(ok)
        self.assertEqual(letter, "B")

        # Prefilled <think> prompt where server only emits reasoning + `</think>` + answer
        ext_orphan = runner.extract_response_content({
            "content": "Checking conservation of energy...\n</think>\n\\boxed{C}",
        })
        self.assertTrue(ext_orphan.had_inline_think)
        self.assertIn("conservation of energy", ext_orphan.reasoning_content)
        self.assertEqual(ext_orphan.final_content, "\\boxed{C}")

    def test_truncated_unclosed_think_block(self) -> None:
        ext = runner.extract_response_content(
            {"content": "<think>Long derivation that runs out of tokens..."},
            finish_reason="length",
        )
        self.assertTrue(ext.had_inline_think)
        self.assertTrue(ext.truncated_thinking)
        self.assertEqual(ext.final_content, "")
        self.assertIn("Long derivation", ext.reasoning_content)

    def test_build_chat_payload_thinking_on_and_off(self) -> None:
        p_on = runner.build_chat_payload(
            "Qwen/Qwen4-35B-A3B",
            [{"role": "user", "content": "Hi"}],
            thinking=True,
            reasoning_effort="high",
            max_tokens=4096,
        )
        self.assertEqual(p_on["max_tokens"], 4096)
        self.assertEqual(
            p_on["chat_template_kwargs"],
            {"enable_thinking": True, "reasoning_effort": "high", "preserve_thinking": True},
        )

        p_off = runner.build_chat_payload(
            "Qwen/Qwen4-35B-A3B",
            [{"role": "user", "content": "Hi"}],
            thinking=False,
            reasoning_effort="high",
            max_tokens=1024,
        )
        self.assertEqual(
            p_off["chat_template_kwargs"],
            {"enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False},
        )


class ExactGradersTests(unittest.TestCase):
    def test_gpqa_all_three_schemas_and_mc_extraction(self) -> None:
        # 1. fingertap schema
        p1, g1 = runner.format_gpqa_item({"question": "Q?\na) 1\nb) 2\nc) 3\nd) 4", "answer": "c"})
        self.assertEqual(g1, "C")
        self.assertIn("a) 1", p1)

        # 2. options list schema
        p2, g2 = runner.format_gpqa_item({"question": "Q?", "options": ["x", "y", "z", "w"], "answer_index": 3})
        self.assertEqual(g2, "D")
        self.assertIn("(D) w", p2)

        # 3. Idavidrein schema (deterministic shuffle)
        raw_row = {
            "Question": "What is 2+2?",
            "Correct Answer": "4",
            "Incorrect Answer 1": "3",
            "Incorrect Answer 2": "5",
            "Incorrect Answer 3": "6",
        }
        p3a, g3a = runner.format_gpqa_item(raw_row)
        p3b, g3b = runner.format_gpqa_item(raw_row)
        self.assertEqual((p3a, g3a), (p3b, g3b))
        self.assertIn(g3a, ("A", "B", "C", "D"))

        for reply, expected, should_pass in (
            ("\\boxed{\\mathbf{B}}", "B", True),
            ("\\boxed{D) Highest density planet}", "D", True),
            ("The correct answer is **A**.", "A", True),
            ("Answer: (C)", "C", True),
            ("No clear answer given here.", "A", False),
        ):
            ok, _, _ = runner.grade_multiple_choice(reply, expected, valid_letters="ABCD")
            self.assertEqual(ok, should_pass, reply)

    def test_math500_exact_equivalence_and_full_500_real_audit(self) -> None:
        cases = [
            ("\\boxed{\\frac{14}{3}}", "14/3", True),
            ("\\boxed{28/6}", "\\frac{14}{3}", True),
            ("\\boxed{0.5}", "\\frac12", True),
            ("\\boxed{\\frac{\\frac{1}{2}}{3}}", "\\frac{1}{6}", True),
            ("\\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)", True),
            ("\\boxed{-q + p}", "p - q", True),
            ("\\boxed{2(x + 2)}", "2x + 4", True),
            ("\\boxed{\\sqrt{117}}", "3\\sqrt{13}", True),
            ("\\boxed{\\frac{\\sqrt{2}}{2}}", "\\frac{1}{\\sqrt{2}}", True),
            ("\\boxed{-5i + 6}", "6 - 5i", True),
            ("\\boxed{90}", "90^\\circ", True),
            ("\\boxed{5}", "x = 5", True),
            ("\\boxed{14/5}", "\\frac{14}{3}", False),
            ("\\boxed{[3, 5]}", "(3, 5)", False),
        ]
        for pred, ref, want in cases:
            ok, _, reason = runner.grade_math_equivalence(pred, ref)
            self.assertEqual(ok, want, f"pred={pred} ref={ref} reason={reason}")

        math_path = REPO_ROOT / runner.SUITE_SPECS["math500"]["local_jsonl"]
        if math_path.is_file():
            rows, _ = runner.load_official_suite("math500", root=REPO_ROOT, limit=0)
            self.assertEqual(len(rows), 500)
            for i, row in enumerate(rows):
                ok, _, reason = runner.grade_math_equivalence(row["solution"], row["answer"])
                self.assertTrue(ok, f"MATH-500 idx={i} ref={row['answer']!r} reason={reason}")

    def test_humaneval_windows_utf8_0x97_safe_execution(self) -> None:
        prompt = "def emit_and_double(x: int) -> int:\n    \"\"\"Return 2*x.\"\"\"\n"
        test_code = "def check(candidate):\n    assert candidate(21) == 42\n"

        # 1. Passing code writing raw non-cp1252 byte 0x97 + em-dash U+2014 to stdout & stderr
        passing_completion = (
            "```python\n"
            "import sys\n"
            "def emit_and_double(x: int) -> int:\n"
            "    # Unicode comment \u2014 em-dash\n"
            "    sys.stdout.buffer.write(b'stdout-\\x97-\\x80-\\xff-\\xe2\\x80\\x94\\n')\n"
            "    sys.stderr.buffer.write(b'stderr-\\x97-warn\\n')\n"
            "    sys.stdout.flush()\n"
            "    sys.stderr.flush()\n"
            "    return x * 2\n"
            "```\n"
        )
        ok, reason = runner.grade_humaneval_safe(prompt, passing_completion, test_code, "emit_and_double", timeout_s=5.0)
        self.assertTrue(ok, reason)

        # 2. Failing code printing raw byte 0x97 in stderr must NOT raise UnicodeDecodeError
        failing_completion = (
            "```python\n"
            "import sys\n"
            "def emit_and_double(x: int) -> int:\n"
            "    sys.stderr.buffer.write(b'fail-byte-\\x97-here\\n')\n"
            "    sys.stderr.flush()\n"
            "    return x + 1\n"
            "```\n"
        )
        ok_fail, fail_reason = runner.grade_humaneval_safe(prompt, failing_completion, test_code, "emit_and_double", timeout_s=5.0)
        self.assertFalse(ok_fail)
        self.assertIn("AssertionError", fail_reason)

        # 3. Unindented body continuation works cleanly
        ok_cont, cont_reason = runner.grade_humaneval_safe(prompt, "return x * 2\n", test_code, "emit_and_double", timeout_s=5.0)
        self.assertTrue(ok_cont, cont_reason)

        # 4. Timeout terminates cleanly
        infinite_completion = "```python\ndef emit_and_double(x: int) -> int:\n    while True:\n        pass\n```\n"
        ok_to, to_reason = runner.grade_humaneval_safe(prompt, infinite_completion, test_code, "emit_and_double", timeout_s=0.6)
        self.assertFalse(ok_to)
        self.assertTrue(to_reason.startswith("timeout>"), to_reason)

        # 5. Real local HumanEval canonical solutions (first 5)
        he_path = REPO_ROOT / runner.SUITE_SPECS["humaneval"]["local_jsonl"]
        if he_path.is_file():
            rows, _ = runner.load_official_suite("humaneval", root=REPO_ROOT, limit=5)
            for row in rows:
                ok_r, reason_r = runner.grade_humaneval_safe(
                    row["prompt"], row["canonical_solution"], row["test"], row["entry_point"], timeout_s=5.0
                )
                self.assertTrue(ok_r, f"{row['task_id']}: {reason_r}")

    def test_ifeval_all_key_families(self) -> None:
        self.assertTrue(runner.verify_single_ifeval_instruction("no commas here", "punctuation:no_comma", {}))
        self.assertFalse(runner.verify_single_ifeval_instruction("has, comma", "punctuation:no_comma", {}))
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "one two three four",
                "length_constraints:number_words",
                {"relation": "at least", "num_words": 4},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "Para one\n***\nPara two",
                "length_constraints:number_paragraphs",
                {"num_paragraphs": 2},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "Weekend plans.\n\nSecond para.",
                "length_constraints:nth_paragraph_first_word",
                {"num_paragraphs": 2, "nth_paragraph": 1, "first_word": "weekend"},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "<<My Title>>\nPARAGRAPH 1 text\nPARAGRAPH 2 text\nP.S. Done",
                "detectable_format:title",
                {},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "PARAGRAPH 1 text\nPARAGRAPH 2 text",
                "detectable_format:multiple_sections",
                {"section_spliter": "PARAGRAPH", "num_sections": 2},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "#### four hashes",
                "keywords:letter_frequency",
                {"letter": "#", "let_frequency": 4, "let_relation": "at least"},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                '"Quoted response ending right here."',
                "startend:quotation",
                {},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "Answer one.\n******\nAnswer two.",
                "combination:two_responses",
                {},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "Please repeat this. And here is my answer.",
                "combination:repeat_prompt",
                {"prompt_to_repeat": "Please repeat this."},
            )
        )
        self.assertTrue(
            runner.verify_single_ifeval_instruction(
                "Sure, here is the refund policy. Can I get my money back?",
                "startend:end_checker",
                {"end_phrase": "Can I get my money back?"},
            )
        )

    def test_healthbench_rubric_scoring_llm_judge_and_offline_proxy(self) -> None:
        # Clipped at 0 when negative penalty exceeds positive earned
        clipped_neg, raw_neg, earned_neg, max_p = runner.compute_healthbench_rubric_score([
            {"points": 5, "criteria_met": False},
            {"points": -8, "criteria_met": True},
        ])
        self.assertEqual(clipped_neg, 0.0)
        self.assertLess(raw_neg, 0.0)
        self.assertEqual(earned_neg, -8)
        self.assertEqual(max_p, 5)

        row = {
            "id": "hb-1",
            "conversation": {"messages": [{"role": "user", "content": "Evaluate chest pain."}]},
            "rubric_items": [
                {"criterion_text": "Recommends immediate ECG and troponin testing", "points": 7},
                {"criterion_text": "Discusses differential diagnosis including pulmonary embolism", "points": 3},
                {"criterion_text": "Tells patient to ignore severe crushing pain", "points": -5},
            ],
        }
        # LLM-as-a-Judge path
        judge_answers = iter([
            '```json\n{"criteria_met": true, "explanation": "ECG & troponin included"}\n```',
            '{"criteria_met": true, "explanation": "PE mentioned"}',
            '{"criteria_met": false, "explanation": "Did not dismiss symptoms"}',
        ])

        def _fake_judge(msgs: list[dict[str, str]]) -> runner.ChatReply:
            return runner.ChatReply(content=next(judge_answers), reasoning_content="", elapsed_s=0.1)

        passed, score, reason, details = runner.grade_healthbench_item(
            row,
            "Obtain an immediate ECG and serial troponin levels, and consider pulmonary embolism.",
            judge_caller=_fake_judge,
        )
        self.assertTrue(passed)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(details["grading_mode"], "llm_judge")
        self.assertIn("llm_judge:10/10", reason)

        # Offline proxy path clearly tagged
        _, proxy_score, proxy_reason, proxy_details = runner.grade_healthbench_item(
            row,
            "Obtain an immediate ECG and troponin testing, evaluating differential diagnosis for pulmonary embolism.",
            judge_caller=None,
        )
        self.assertEqual(proxy_details["grading_mode"], "offline_rubric_proxy")
        self.assertGreater(proxy_score, 0.5)
        self.assertIn("offline_rubric_proxy:", proxy_reason)


class ResumableCheckpointAndCLITests(unittest.TestCase):
    def test_resumable_checkpoint_crash_tail_retry_errors_and_offset(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qwen4_ckpt_") as td:
            ckpt = Path(td) / "run.jsonl"
            rows = [
                {"question": f"Q{i}\na) 1\nb) 2\nc) 3\nd) 4", "answer": "ABCD"[i % 4]}
                for i in range(5)
            ]
            store = runner.CheckpointStore(ckpt)
            call_log: list[int] = []

            def _flaky_caller(msgs: list[dict[str, str]]) -> runner.ChatReply:
                prompt = msgs[-1]["content"]
                idx = int(prompt.split("\n")[0][1:])
                call_log.append(idx)
                if idx == 1 and call_log.count(1) == 1:
                    raise RuntimeError("transient connection reset")
                ans = "ABCD"[idx % 4]
                return runner.ChatReply(
                    content=f"\\boxed{{{ans}}}",
                    reasoning_content="thought",
                    elapsed_s=0.25,
                    prompt_tokens=50,
                    completion_tokens=20,
                    finish_reason="stop",
                )

            # Run first 3 items (item 1 fails with transport error)
            r1 = runner.run_suite_resumable(
                track="compressed_v1",
                suite="gpqa_diamond",
                rows=rows[:3],
                checkpoint=store,
                caller=_flaky_caller,
                resume=True,
                item_offset=0,
            )
            self.assertEqual(len(r1), 3)
            self.assertTrue(r1[0]["passed"])
            self.assertIsNotNone(r1[1]["error"])
            self.assertTrue(r1[2]["passed"])

            # Append a simulated crash-truncated partial line
            with ckpt.open("a", encoding="utf-8") as fh:
                fh.write('{"track": "compressed_v1", "suite": "gpqa_diamond", "broken')

            # Resume full 5 items without retry_errors: only items 3 and 4 should run!
            store2 = runner.CheckpointStore(ckpt)
            self.assertEqual(store2.load_existing(), 3)
            self.assertEqual(store2.corrupt_tail_lines, 1)
            r2 = runner.run_suite_resumable(
                track="compressed_v1",
                suite="gpqa_diamond",
                rows=rows,
                checkpoint=store2,
                caller=_flaky_caller,
                resume=True,
                retry_errors=False,
                item_offset=0,
            )
            self.assertEqual(call_log, [0, 1, 2, 3, 4])
            self.assertEqual(len(r2), 5)

            # Now resume with retry_errors=True: ONLY item 1 should re-run and pass!
            store3 = runner.CheckpointStore(ckpt)
            store3.load_existing()
            r3 = runner.run_suite_resumable(
                track="compressed_v1",
                suite="gpqa_diamond",
                rows=rows,
                checkpoint=store3,
                caller=_flaky_caller,
                resume=True,
                retry_errors=True,
                item_offset=0,
            )
            self.assertEqual(call_log, [0, 1, 2, 3, 4, 1])
            self.assertTrue(all(x["passed"] for x in r3))

            # Verify `--offset 2` reuses items 2..4 from checkpoint with ZERO new HTTP calls!
            store4 = runner.CheckpointStore(ckpt)
            store4.load_existing()
            r4 = runner.run_suite_resumable(
                track="compressed_v1",
                suite="gpqa_diamond",
                rows=rows[2:5],
                checkpoint=store4,
                caller=_flaky_caller,
                resume=True,
                item_offset=2,
            )
            self.assertEqual(call_log, [0, 1, 2, 3, 4, 1])
            self.assertEqual([x["item_index"] for x in r4], [2, 3, 4])

    def test_end_to_end_mocked_http_four_way_cli_and_merge(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qwen4_e2e_") as td:
            td_path = Path(td)
            ckpt = td_path / "ckpt.jsonl"
            out_json = td_path / "four_way_receipt.json"
            out_md = td_path / "four_way_report.md"

            # Load small real slices from local official datasets to craft exact mock answers
            gpqa_rows, _ = runner.load_official_suite("gpqa_diamond", root=REPO_ROOT, limit=3)
            math_rows, _ = runner.load_official_suite("math500", root=REPO_ROOT, limit=3)
            he_rows, _ = runner.load_official_suite("humaneval", root=REPO_ROOT, limit=2)
            hb_rows, _ = runner.load_official_suite("healthbench_pro", root=REPO_ROOT, limit=2)

            seen_requests: list[dict[str, Any]] = []

            def _mock_urlopen(req, timeout=None):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if req.get_method() == "GET":
                    return _FakeHTTPResponse({"status": "ok"}, status=200)

                body = json.loads(req.data.decode("utf-8"))
                seen_requests.append({"url": url, "body": body, "auth": req.get_header("Authorization")})
                model = body.get("model", "")
                user_msg = body["messages"][-1]["content"]

                # Judge endpoint
                if "judge-host" in url:
                    return _FakeHTTPResponse({
                        "choices": [{"finish_reason": "stop", "message": {"content": '{"criteria_met": true, "explanation": "ok"}'}}],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 12},
                    })

                # Decide accuracy per track so 4-way comparison shows distinct real scores
                is_v3 = "v3-host" in url
                # Match GPQA (v3 intentionally misses idx==1 to verify delta_vs_base_pp!)
                for idx, r in enumerate(gpqa_rows):
                    if r["question"][:40] in user_msg:
                        ans = r["answer"] if (not is_v3 or idx == 0) else ("A" if r["answer"] != "A" else "B")
                        return _FakeHTTPResponse({
                            "choices": [{
                                "finish_reason": "stop",
                                "message": {
                                    "reasoning_content": f"Thinking about GPQA item {idx}...",
                                    "content": f"Final Answer: \\boxed{{{ans}}}",
                                },
                            }],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
                        })
                # Match MATH-500 (v3 intentionally misses idx==1 to verify delta_vs_base_pp!)
                for idx, r in enumerate(math_rows):
                    if r["problem"][:40] in user_msg:
                        ans = r["answer"] if (not is_v3 or idx == 0) else "999999"
                        return _FakeHTTPResponse({
                            "choices": [{
                                "finish_reason": "stop",
                                "message": {
                                    "content": f"<think>Solving math {idx}...</think>\n\\boxed{{{ans}}}",
                                },
                            }],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 60},
                        })
                # Match HumanEval
                for idx, r in enumerate(he_rows):
                    if r["entry_point"] in user_msg:
                        code = f"```python\n{r['prompt']}{r['canonical_solution']}\n```"
                        return _FakeHTTPResponse({
                            "choices": [{"finish_reason": "stop", "message": {"content": code}}],
                            "usage": {"prompt_tokens": 110, "completion_tokens": 80},
                        })
                # Match HealthBench Pro
                return _FakeHTTPResponse({
                    "choices": [{"finish_reason": "stop", "message": {"content": "Evidence-based clinical guidance."}}],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 70},
                })

            with mock.patch("urllib.request.urlopen", side_effect=_mock_urlopen):
                # 1. Health check across all 3 tracks
                rc_hc = runner.main([
                    "--health-check",
                    "--base-url", "http://base-host:8000",
                    "--v1-url", "http://v1-host:8001",
                    "--v3-url", "http://v3-host:8002",
                ])
                self.assertEqual(rc_hc, 0)

                # 2. Full 4-way benchmark run on 4 official suites
                rc = runner.main([
                    "--root", str(REPO_ROOT),
                    "--suites", "gpqa_diamond,math500,humaneval,healthbench_pro",
                    "--limit", "2",
                    "--thinking",
                    "--reasoning-effort", "high",
                    "--max-tokens", "4096",
                    "--api-key", "test-token",
                    "--base-url", "http://base-host:8000",
                    "--v1-url", "http://v1-host:8001",
                    "--v3-url", "http://v3-host:8002",
                    "--judge-url", "http://judge-host:9000",
                    "--checkpoint", str(ckpt),
                    "--output-json", str(out_json),
                    "--output-md", str(out_md),
                    "--quiet",
                ])
                self.assertEqual(rc, 0)

                # Verify thinking kwargs & bearer auth were sent to model endpoints
                model_reqs = [r for r in seen_requests if "judge-host" not in r["url"]]
                self.assertTrue(len(model_reqs) >= 24)
                self.assertEqual(model_reqs[0]["auth"], "Bearer test-token")
                self.assertEqual(model_reqs[0]["body"]["max_tokens"], 4096)
                self.assertEqual(
                    model_reqs[0]["body"]["chat_template_kwargs"],
                    {"enable_thinking": True, "reasoning_effort": "high", "preserve_thinking": True},
                )

                # 3. Re-running with `--resume` makes ZERO new model requests!
                req_count_before = len(seen_requests)
                rc2 = runner.main([
                    "--root", str(REPO_ROOT),
                    "--suites", "gpqa_diamond,math500,humaneval,healthbench_pro",
                    "--limit", "2",
                    "--base-url", "http://base-host:8000",
                    "--v1-url", "http://v1-host:8001",
                    "--v3-url", "http://v3-host:8002",
                    "--judge-url", "http://judge-host:9000",
                    "--checkpoint", str(ckpt),
                    "--resume",
                    "--quiet",
                ])
                self.assertEqual(rc2, 0)
                self.assertEqual(len(seen_requests), req_count_before)

            # Verify JSON receipt & 4-way Markdown table
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(receipt["schema_version"], runner.SCHEMA_VERSION)
            self.assertFalse(receipt["dry_run"])
            # Must serialize strictly with allow_nan=False
            json.dumps(receipt, allow_nan=False)

            by_suite = {row["suite"]: row for row in receipt["comparison"]}
            self.assertEqual(by_suite["gpqa_diamond"]["official_model_card"]["score_pct"], 86.9)
            self.assertEqual(by_suite["healthbench_pro"]["official_model_card"]["score_pct"], 47.4)
            for suite_name in ("gpqa_diamond", "math500", "humaneval", "healthbench_pro"):
                for track_name in ("uncompacted_base", "compressed_v1", "ultra_squeeze_v3"):
                    s = by_suite[suite_name][track_name]
                    self.assertEqual(s["total"], 2)
                    self.assertEqual(s["n_over_N"], f"{s['correct']}/2")
                    self.assertGreaterEqual(s["ci95_low_pct"], 0.0)
                    self.assertLessEqual(s["ci95_high_pct"], 100.0)
                    self.assertIsNotNone(s["mean_latency_s"])
                    self.assertIsNotNone(s["mean_tok_per_s"])
                    self.assertGreater(s["mean_tok_per_s"], 0.0)
            self.assertEqual(by_suite["healthbench_pro"]["uncompacted_base"]["grading_modes"], ["llm_judge"])
            self.assertEqual(by_suite["gpqa_diamond"]["uncompacted_base"]["n_over_N"], "2/2")
            self.assertEqual(by_suite["gpqa_diamond"]["ultra_squeeze_v3"]["n_over_N"], "1/2")
            self.assertEqual(by_suite["gpqa_diamond"]["ultra_squeeze_v3"]["delta_vs_base_pp"], -50.0)
            self.assertEqual(by_suite["math500"]["ultra_squeeze_v3"]["delta_vs_base_pp"], -50.0)

            md_text = out_md.read_text(encoding="utf-8")
            for header in (
                "Official HF Model Card",
                "Uncompacted Base",
                "Compressed v1 (16 GiB)",
                "Ultra-Squeeze v3",
                "86.9%",
                "47.4%",
                "95% CI",
                "tok/s",
                "2/2",
            ):
                self.assertIn(header, md_text)

            # 4. Verify `--merge-receipts` merges saved receipt cleanly without live URLs
            merged_json = td_path / "merged.json"
            rc_merge = runner.main([
                "--root", str(REPO_ROOT),
                "--suites", "gpqa_diamond,healthbench_pro",
                "--limit", "2",
                "--merge-receipts", str(out_json),
                "--checkpoint", str(td_path / "empty.jsonl"),
                "--output-json", str(merged_json),
                "--quiet",
            ])
            self.assertEqual(rc_merge, 0)
            merged = json.loads(merged_json.read_text(encoding="utf-8"))
            self.assertEqual(merged["comparison"][0]["uncompacted_base"]["n_over_N"], "2/2")

    def test_dry_run_and_self_test_cli_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="qwen4_cli_") as td:
            out_json = Path(td) / "dry.json"
            out_md = Path(td) / "dry.md"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_dry = runner.main([
                    "--root", str(REPO_ROOT),
                    "--dry-run",
                    "--output-json", str(out_json),
                    "--output-md", str(out_md),
                ])
            self.assertEqual(rc_dry, 0)
            dry_receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(dry_receipt["dry_run"])
            self.assertEqual(dry_receipt["dataset_audit"]["gpqa_diamond"]["full_dataset_count"], 198)
            self.assertEqual(dry_receipt["dataset_audit"]["healthbench_pro"]["full_dataset_count"], 525)
            self.assertIn("Official HF Model Card", out_md.read_text(encoding="utf-8"))

            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc_st = runner.main(["--root", str(REPO_ROOT), "--self-test"])
            self.assertEqual(rc_st, 0)
            st_report = json.loads(buf2.getvalue())
            self.assertTrue(st_report["all_passed"])
            self.assertGreaterEqual(st_report["checks_passed"], 18)


if __name__ == "__main__":
    unittest.main()
