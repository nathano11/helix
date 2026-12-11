#!/usr/bin/env python3
"""Official Qwen4-35B-A3B Full Model-Card Benchmark Runner (Resumable 4-Way Evaluator).

Evaluates real, full official benchmark datasets stored locally on disk (never
silently substituting synthetic proxy questions) against OpenAI-compatible
`/v1/chat/completions` endpoints, with:

  1. Resumable item-by-item JSONL checkpointing (`--resume`) that immediately
     flushes and fsyncs every graded item and tolerates crash-truncated tails.
  2. Official Qwen4 thinking mode (`--thinking`, `--reasoning-effort`, generous
     `--max-tokens 4096`) and clean separation of `message.reasoning_content`,
     inline `<think>...</think>`, orphan `</think>`, and truncated `<think>`.
  3. Exact, zero-cheating pure-stdlib graders for:
       - GPQA-Diamond (198 official questions; UTF-16 BOM & U+2028 safe;
         `fingertap/GPQA-Diamond`, `options`-list, and `Idavidrein/gpqa` schemas)
       - HealthBench Professional (525 official physician-rubric questions;
         supports official LLM-as-a-judge via `--judge-url` + explicit
         `offline_rubric_proxy` fallback clearly tagged in receipts)
       - MATH-500 (500 official problems; exact LaTeX, rational AST, complex,
         tuple/interval, and deterministic multi-point algebraic equivalence)
       - HumanEval (164 official Python problems; Windows UTF-8 safe sandboxed
         subprocess via `-I -X utf8`, `PYTHONUTF8=1`, raw-bytes UTF-8 decode
         with `errors="replace"` — permanently fixing cp1252 `0x97` errors)
       - MMLU-Pro (200 official 10-choice questions)
       - IFEval (200 official prompts; all 24 strict verifiable Google IFEval
         instruction families in pure stdlib)
       - Plus optional AIME 2024 (30) and GSM8K (200) local HF datasets.
  4. Unified 4-Way Comparison Markdown Table & strict `allow_nan=False` JSON
     receipt comparing:
       `Official HF Model Card` vs `Uncompacted Base` vs
       `Compressed v1 (16 GiB)` vs `Ultra-Squeeze v3`
     with exact `n/N`, 95% confidence intervals (Wilson / continuous SE),
     mean/p50/p95 latency, throughput (tok/s), and percentage-point retention.
  5. Zero heavy imports (`torch`, `triton`, `scipy`, `numpy`, `transformers` are
     NEVER imported), plus `--dry-run` and `--self-test` modes.
"""
from __future__ import annotations

import argparse
import ast
import cmath
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable


SCHEMA_VERSION = "qwen4_official_benchmark_receipt_v1"
CHECKPOINT_SCHEMA_VERSION = "qwen4_official_checkpoint_item_v1"

DEFAULT_SUITES: tuple[str, ...] = (
    "gpqa_diamond",
    "math500",
    "humaneval",
    "mmlu_pro",
    "ifeval",
    "healthbench_pro",
)

# ---------------------------------------------------------------------------
# Official Qwen4-35B-A3B Model-Card Baselines & Track Definitions
# ---------------------------------------------------------------------------

MODEL_CARD_METADATA: dict[str, Any] = {
    "model_id": "Qwen/Qwen4-35B-A3B",
    "release_date": "2026-12",
    "license": "apache-2.0",
    "architecture": "Qwen4MoeForConditionalGeneration (35B total / 3B active + 20B n-gram PLE + 2B MTP)",
    "context_length": 1048576,
    "source_readme": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
    "source_chart": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png",
    "recommended_sampling_thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "recommended_sampling_non_thinking": {
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}

OFFICIAL_MODEL_CARD_BASELINES: list[dict[str, Any]] = [
    {"key": "gpqa_diamond", "name": "GPQA-Diamond", "category": "Graduate-Level Reasoning", "unit": "%", "qwen4_35b_a3b": 86.9, "eval_track": "standalone_exact"},
    {"key": "healthbench_pro", "name": "HealthBench Professional", "category": "Healthcare Reasoning", "unit": "%", "qwen4_35b_a3b": 47.4, "eval_track": "rubric_llm_judge"},
    {"key": "deepswe_v1.1", "name": "DeepSWE v1.1", "category": "Software Engineering", "unit": "%", "qwen4_35b_a3b": 61.8, "eval_track": "agentic_docker"},
    {"key": "terminal_bench_4.1", "name": "Terminal Bench 4.1", "category": "Terminal Agent", "unit": "%", "qwen4_35b_a3b": 21.2, "eval_track": "agentic_docker"},
    {"key": "frontiercode_aa_2.0", "name": "FrontierCode-AA 2.0", "category": "Software Engineering", "unit": "%", "qwen4_35b_a3b": 16.1, "eval_track": "private_third_party"},
    {"key": "nl2repo", "name": "NL2Repo", "category": "Repository Development", "unit": "%", "qwen4_35b_a3b": 51.7, "eval_track": "agentic_docker"},
    {"key": "work360", "name": "Work360", "category": "Professional Work", "unit": "%", "qwen4_35b_a3b": 42.9, "eval_track": "private_inhouse"},
    {"key": "apex_agents_v1.1", "name": "APEX Agents v1.1", "category": "Professional Agent Tasks", "unit": "%", "qwen4_35b_a3b": 59.0, "eval_track": "private_third_party"},
    {"key": "aa_briefcase_v1.1", "name": "AA-Briefcase v1.1 (Elo)", "category": "Professional Work", "unit": "Elo", "qwen4_35b_a3b": 1486, "eval_track": "private_third_party"},
    {"key": "automationbench_aa", "name": "AutomationBench-AA", "category": "Task Automation", "unit": "%", "qwen4_35b_a3b": 57.9, "eval_track": "private_third_party"},
    {"key": "chartography", "name": "Chartography", "category": "Chart Understanding", "unit": "%", "qwen4_35b_a3b": 27.8, "eval_track": "multimodal_vision"},
    {"key": "videoindex", "name": "VideoIndex", "category": "Video Understanding", "unit": "%", "qwen4_35b_a3b": 52.9, "eval_track": "multimodal_video"},
]

TRACK_ORDER: tuple[str, ...] = (
    "official_model_card",
    "uncompacted_base",
    "compressed_v1",
    "ultra_squeeze_v3",
)

LIVE_TRACKS: tuple[str, ...] = (
    "uncompacted_base",
    "compressed_v1",
    "ultra_squeeze_v3",
)

TRACK_LABELS: dict[str, str] = {
    "official_model_card": "Official HF Model Card",
    "uncompacted_base": "Uncompacted Base",
    "compressed_v1": "Compressed v1 (16 GiB)",
    "ultra_squeeze_v3": "Ultra-Squeeze v3",
}

SUITE_SPECS: dict[str, dict[str, Any]] = {
    "gpqa_diamond": {
        "display_name": "GPQA-Diamond (198)",
        "category": "Graduate-Level Reasoning",
        "local_jsonl": "state/benchmarks/hf/gpqa_diamond.jsonl",
        "expected_full_count": 198,
        "model_card_baseline": 86.9,
        "model_card_official": True,
        "eval_type": "gpqa",
        "score_kind": "binary",
        "source": "fingertap/GPQA-Diamond (official 198)",
    },
    "healthbench_pro": {
        "display_name": "HealthBench Professional (525)",
        "category": "Healthcare Reasoning",
        "local_jsonl": "state/benchmarks/official_qwen4/healthbench_pro/healthbench_professional_eval.jsonl",
        "expected_full_count": 525,
        "model_card_baseline": 47.4,
        "model_card_official": True,
        "eval_type": "healthbench_pro",
        "score_kind": "continuous",
        "source": "OpenAI HealthBench Professional",
    },
    "math500": {
        "display_name": "MATH-500 (500)",
        "category": "Competition Mathematics",
        "local_jsonl": "state/benchmarks/hf/math500.jsonl",
        "expected_full_count": 500,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "math500",
        "score_kind": "binary",
        "source": "HuggingFaceH4/MATH-500",
    },
    "humaneval": {
        "display_name": "HumanEval (164)",
        "category": "Python Code Synthesis",
        "local_jsonl": "state/benchmarks/hf/humaneval.jsonl",
        "expected_full_count": 164,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "humaneval",
        "score_kind": "binary",
        "source": "openai/openai_humaneval",
    },
    "mmlu_pro": {
        "display_name": "MMLU-Pro (200)",
        "category": "10-Choice Multi-Discipline",
        "local_jsonl": "state/benchmarks/hf/mmlu_pro.jsonl",
        "expected_full_count": 200,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "mmlu_pro",
        "score_kind": "binary",
        "source": "TIGER-Lab/MMLU-Pro",
    },
    "ifeval": {
        "display_name": "IFEval (200)",
        "category": "Strict Instruction Following",
        "local_jsonl": "state/benchmarks/hf/ifeval.jsonl",
        "expected_full_count": 200,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "ifeval",
        "score_kind": "binary",
        "source": "google/IFEval",
    },
    "aime24": {
        "display_name": "AIME 2024 (30)",
        "category": "Olympiad Mathematics",
        "local_jsonl": "state/benchmarks/hf/aime24.jsonl",
        "expected_full_count": 30,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "math500",
        "score_kind": "binary",
        "source": "HuggingFaceH4/aime_2024",
    },
    "gsm8k": {
        "display_name": "GSM8K (200)",
        "category": "Grade-School Math",
        "local_jsonl": "state/benchmarks/hf/gsm8k.jsonl",
        "expected_full_count": 200,
        "model_card_baseline": None,
        "model_card_official": False,
        "eval_type": "gsm8k",
        "score_kind": "binary",
        "source": "openai/gsm8k",
    },
}

SUITE_ALIASES: dict[str, str] = {
    "gpqa": "gpqa_diamond",
    "gpqa-diamond": "gpqa_diamond",
    "gpqa_diamond": "gpqa_diamond",
    "healthbench": "healthbench_pro",
    "healthbench_pro": "healthbench_pro",
    "healthbench-pro": "healthbench_pro",
    "healthbench_professional": "healthbench_pro",
    "math": "math500",
    "math-500": "math500",
    "math500": "math500",
    "humaneval": "humaneval",
    "human-eval": "humaneval",
    "mmlu": "mmlu_pro",
    "mmlu-pro": "mmlu_pro",
    "mmlu_pro": "mmlu_pro",
    "ifeval": "ifeval",
    "aime24": "aime24",
    "aime": "aime24",
    "gsm8k": "gsm8k",
}


def canonicalize_suite_name(name: str) -> str:
    key = name.strip().lower()
    if key in SUITE_ALIASES:
        return SUITE_ALIASES[key]
    raise ValueError(f"Unknown benchmark suite: {name!r}. Valid suites: {sorted(SUITE_SPECS.keys())}")


# ---------------------------------------------------------------------------
# BOM-Aware & U+2028-Safe JSONL Loader (Real Official Local Datasets)
# ---------------------------------------------------------------------------

def decode_text_bom_safe(raw: bytes) -> tuple[str, str]:
    """Decode UTF-16 LE/BE BOM, UTF-8 BOM, or UTF-8 bytes without corruption."""
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16"), "utf-16-le-bom"
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16-be-bom"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    return raw.decode("utf-8", errors="replace"), "utf-8"


def load_jsonl_records(
    path: Path,
    *,
    limit: int = 0,
    tolerate_corrupt_tail: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load JSONL splitting strictly on LF (`\\n`), preserving literal U+2028/U+2029.

    Python's `str.splitlines()` splits on Unicode Line Separator (`\\u2028`) and
    Paragraph Separator (`\\u2029`), which corrupts real HF JSONL rows such as
    item 167 in `gpqa_diamond.jsonl` and rows in `healthbench_professional_eval.jsonl`.
    """
    raw = path.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    text, encoding = decode_text_bom_safe(raw)
    lines = text.split("\n")

    records: list[dict[str, Any]] = []
    skipped_corrupt_tail = 0
    non_empty_indices = [i for i, ln in enumerate(lines) if ln.rstrip("\r").strip()]
    last_non_empty = non_empty_indices[-1] if non_empty_indices else -1

    for line_idx in non_empty_indices:
        line = lines[line_idx].rstrip("\r").strip()
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            if tolerate_corrupt_tail and line_idx == last_non_empty:
                skipped_corrupt_tail += 1
                break
            raise ValueError(
                f"Invalid JSON at {path} line {line_idx + 1}: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            if tolerate_corrupt_tail and line_idx == last_non_empty:
                skipped_corrupt_tail += 1
                break
            raise ValueError(f"Expected JSON object at {path} line {line_idx + 1}, got {type(obj).__name__}")
        records.append(obj)
        if limit > 0 and len(records) >= limit:
            break

    meta = {
        "path": path.as_posix(),
        "encoding": encoding,
        "size_bytes": len(raw),
        "sha256": sha256_hex,
        "total_non_empty_lines": len(non_empty_indices),
        "loaded_count": len(records),
        "skipped_corrupt_tail": skipped_corrupt_tail,
    }
    return records, meta


def derive_item_id(suite: str, row: dict[str, Any], idx: int) -> str:
    """Return a deterministic, unique item identifier for resumable checkpointing."""
    if suite == "gpqa_diamond":
        if row.get("id"):
            return str(row["id"])
        q = str(row.get("question") or row.get("Question") or "")
        digest = hashlib.sha256(q.encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"gpqa-{idx:04d}-{digest}"
    if suite == "healthbench_pro":
        return str(row.get("id") or f"healthbench-{idx:04d}")
    if suite == "math500":
        return str(row.get("unique_id") or row.get("id") or f"math500-{idx:04d}")
    if suite == "humaneval":
        return str(row.get("task_id") or f"humaneval-{idx:04d}")
    if suite == "mmlu_pro":
        qid = row.get("question_id")
        return f"mmlu_pro-{qid}" if qid is not None else f"mmlu_pro-{idx:04d}"
    if suite == "ifeval":
        key = row.get("key")
        return f"ifeval-{key}" if key is not None else f"ifeval-{idx:04d}"
    if suite == "aime24":
        aid = row.get("id")
        return f"aime24-{aid}" if aid is not None else f"aime24-{idx:04d}"
    if suite == "gsm8k":
        return str(row.get("id") or f"gsm8k-{idx:04d}")
    return f"{suite}-{idx:04d}"


def load_official_suite(
    suite: str,
    *,
    root: Path = Path("."),
    limit: int = 0,
    offset: int = 0,
    custom_paths: dict[str, Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fail-closed loader for real local official datasets (never synthetic fallback)."""
    canon = canonicalize_suite_name(suite)
    spec = SUITE_SPECS[canon]
    if custom_paths and canon in custom_paths:
        dataset_path = Path(custom_paths[canon])
    else:
        dataset_path = root / spec["local_jsonl"]
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Official dataset file for suite {canon!r} not found at {dataset_path}. "
            "Refusing to substitute synthetic proxy items."
        )
    all_rows, meta = load_jsonl_records(dataset_path, limit=0)
    full_count = len(all_rows)
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    sliced = all_rows[offset:]
    if limit > 0:
        sliced = sliced[:limit]
    meta["suite"] = canon
    meta["full_dataset_count"] = full_count
    meta["offset"] = offset
    meta["selected_count"] = len(sliced)
    meta["expected_full_count"] = spec["expected_full_count"]
    return sliced, meta


# ---------------------------------------------------------------------------
# Qwen4 Thinking Mode & `reasoning_content` Separation
# ---------------------------------------------------------------------------

@dataclass
class ExtractedResponse:
    final_content: str
    reasoning_content: str
    had_inline_think: bool
    truncated_thinking: bool
    finish_reason: str | None = None


def _coerce_message_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for seg in value:
            if isinstance(seg, str):
                parts.append(seg)
            elif isinstance(seg, dict):
                txt = seg.get("text") or seg.get("content") or ""
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    return str(value)


def extract_response_content(
    message: dict[str, Any],
    *,
    finish_reason: str | None = None,
) -> ExtractedResponse:
    """Cleanly separate Qwen4 `reasoning_content` and visible final answer.

    Handles all 4 real-world OpenAI/vLLM/llama.cpp/Qwen4 server formats:
      1. Separate `message.reasoning_content` (or `message.reasoning`) + `message.content`.
      2. Inline `<think>...</think>` blocks inside `message.content`.
      3. Orphan closing `</think>` (when the chat template prefilled `<think>\\n`
         in the prompt so the completion begins mid-thought and ends with `</think>`).
      4. Unclosed `<think>...` truncated at `max_tokens` (`truncated_thinking=True`).
    """
    raw_content = _coerce_message_text(message.get("content"))
    server_reasoning = _coerce_message_text(
        message.get("reasoning_content") if message.get("reasoning_content") is not None else message.get("reasoning")
    ).strip()

    reasoning_parts: list[str] = []
    if server_reasoning:
        reasoning_parts.append(server_reasoning)

    had_inline_think = False
    truncated_thinking = False
    working = raw_content

    # Case 2: Matched <think>...</think> blocks
    matched_blocks = re.findall(r"<think>(.*?)</think>", working, flags=re.DOTALL | re.IGNORECASE)
    if matched_blocks:
        had_inline_think = True
        for blk in matched_blocks:
            if blk.strip():
                reasoning_parts.append(blk.strip())
        working = re.sub(r"<think>.*?</think>", "", working, flags=re.DOTALL | re.IGNORECASE)

    # Case 3: Orphan </think> left over (prompt prefilled `<think>`)
    close_matches = list(re.finditer(r"</think>", working, flags=re.IGNORECASE))
    if close_matches:
        had_inline_think = True
        last_close = close_matches[-1]
        before = re.sub(r"<think>", "", working[:last_close.start()], flags=re.IGNORECASE).strip()
        if before:
            reasoning_parts.append(before)
        working = working[last_close.end():]

    # Case 4: Unclosed trailing <think>... (hit max_tokens mid-thought)
    open_match = re.search(r"<think>(.*)$", working, flags=re.DOTALL | re.IGNORECASE)
    if open_match:
        had_inline_think = True
        truncated_thinking = True
        if open_match.group(1).strip():
            reasoning_parts.append(open_match.group(1).strip())
        working = working[:open_match.start()]

    final_content = working.strip()
    if finish_reason == "length" and not final_content and reasoning_parts:
        truncated_thinking = True

    return ExtractedResponse(
        final_content=final_content,
        reasoning_content="\n\n".join(reasoning_parts).strip(),
        had_inline_think=had_inline_think,
        truncated_thinking=truncated_thinking,
        finish_reason=finish_reason,
    )


# ---------------------------------------------------------------------------
# Exact Graders: Multiple Choice (GPQA-Diamond & MMLU-Pro)
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` (or `\\fbox{...}`) with balanced braces."""
    for macro in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(macro)
        if idx < 0:
            continue
        i = idx + len(macro)
        depth = 1
        out: list[str] = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    out.append(ch)
            else:
                out.append(ch)
            i += 1
        if depth == 0:
            return "".join(out).strip()
    return None


def _strip_latex_wrappers(text: str) -> str:
    s = text.strip()
    for _ in range(4):
        nxt = re.sub(r"\\(?:text|mathrm|mathbf|textbf|boldsymbol|mbox|operatorname)\{([^{}]*)\}", r"\1", s)
        if nxt == s:
            break
        s = nxt
    s = s.replace("$", "").replace("**", "").replace("__", "").strip()
    return s


def extract_mc_letter(text: str, *, valid_letters: str = "ABCD") -> str | None:
    """Extract a single multiple-choice option letter from visible model output."""
    if not text or not text.strip():
        return None
    cls = f"[{valid_letters}]"

    # 1. Explicit \boxed{...}
    boxed = extract_boxed(text)
    if boxed:
        b_clean = _strip_latex_wrappers(boxed)
        # Accept "D", "(D)", "D.", "D)", "Answer: D", "Option D", or "D. <option text>"
        m_exact = re.fullmatch(
            rf"(?:(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|option|choice)\s*(?:is|:)\s*)?\(?({cls})\)?\.?",
            b_clean,
            flags=re.IGNORECASE,
        )
        if m_exact:
            return m_exact.group(1).upper()
        m_lead = re.match(rf"^\(?({cls})\)?[\.\):\s-]", b_clean, flags=re.IGNORECASE)
        if m_lead:
            return m_lead.group(1).upper()

    # 2. Explicit answer declarations (take the LAST occurrence in visible text)
    cleaned = text.replace("**", "").replace("__", "").replace("`", "")
    patterns = (
        rf"(?:the\s+)?(?:final|correct|best)\s+(?:answer|option|choice)\s*(?:is|:)\s*\(?({cls})\)?(?:\b|[\.\)])",
        rf"\banswer\s*(?:is|:)\s*\(?({cls})\)?(?:\b|[\.\)])",
        rf"\boption\s*\(?({cls})\)?(?:\b|[\.\)])",
        rf"(?:^|\n)\s*\(?({cls})\)?[\.\)]?\s*$",
        rf"\(({cls})\)\s*\.?\s*$",
        rf"\b({cls})\b\s*\.?\s*$",
    )
    for pat in patterns:
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE)
        if matches:
            return str(matches[-1]).upper()
    return None


def grade_multiple_choice(
    prediction_content: str,
    reference_letter: str,
    *,
    valid_letters: str = "ABCD",
) -> tuple[bool, str | None, str]:
    target = reference_letter.strip().upper()
    if not target or target not in valid_letters:
        return False, None, f"invalid_reference:{reference_letter!r}"
    extracted = extract_mc_letter(prediction_content, valid_letters=valid_letters)
    if extracted is None:
        return False, None, "no_choice_extracted"
    if extracted == target:
        return True, extracted, "exact"
    return False, extracted, f"mismatch:{extracted}!={target}"


def format_gpqa_item(row: dict[str, Any]) -> tuple[str, str]:
    """Build prompt and gold letter for all real GPQA-Diamond schemas.

    Supports:
      1. `fingertap/GPQA-Diamond`: `{"question": "...\\na) ...\\nb) ...\\nc) ...\\nd) ...", "answer": "D"}`
      2. Options-list schema: `{"question": "...", "options": [...], "answer": "A"}`
      3. Raw `Idavidrein/gpqa`: `{"Question": "...", "Correct Answer": "...", "Incorrect Answer 1..3": "..."}`
    """
    letters = "ABCD"
    if "question" in row and "answer" in row and not row.get("options"):
        # fingertap/GPQA-Diamond exact schema: choices are embedded in row["question"]
        q_text = str(row["question"]).strip()
        gold = str(row["answer"]).strip().upper()
        prompt = (
            f"{q_text}\n\n"
            "Think carefully and select the single best option (A, B, C, or D). "
            "Put ONLY the final option letter inside \\boxed{X}."
        )
        return prompt, gold

    if "options" in row and isinstance(row["options"], list) and row["options"]:
        q_text = str(row.get("question") or row.get("Question") or "").strip()
        opts = row["options"]
        opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts[:4]))
        gold = str(row.get("answer") or "").strip().upper()
        if not gold and isinstance(row.get("answer_index"), int) and 0 <= row["answer_index"] < 4:
            gold = letters[row["answer_index"]]
        prompt = (
            f"{q_text}\n\n{opts_txt}\n\n"
            "Think carefully and select the single best option (A, B, C, or D). "
            "Put ONLY the final option letter inside \\boxed{X}."
        )
        return prompt, gold

    # Idavidrein/gpqa raw schema with deterministic hash-seeded permutation
    q_text = str(row.get("Question") or row.get("question") or "").strip()
    correct = str(row.get("Correct Answer") or "").strip()
    choices = [
        correct,
        str(row.get("Incorrect Answer 1") or "").strip(),
        str(row.get("Incorrect Answer 2") or "").strip(),
        str(row.get("Incorrect Answer 3") or "").strip(),
    ]
    digest = hashlib.sha256(q_text.encode("utf-8", errors="replace")).digest()
    order = sorted(range(4), key=lambda i: digest[i])
    shuffled = [choices[i] for i in order]
    gold = letters[order.index(0)]
    opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(shuffled))
    prompt = (
        f"{q_text}\n\n{opts_txt}\n\n"
        "Think carefully and select the single best option (A, B, C, or D). "
        "Put ONLY the final option letter inside \\boxed{X}."
    )
    return prompt, gold


def format_mmlu_pro_item(row: dict[str, Any]) -> tuple[str, str, str]:
    letters = "ABCDEFGHIJ"
    opts = list(row.get("options") or [])
    valid = letters[: max(1, min(len(opts), len(letters)))]
    opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts[: len(letters)]))
    gold = str(row.get("answer") or "").strip().upper()
    if not gold and isinstance(row.get("answer_index"), int) and 0 <= row["answer_index"] < len(letters):
        gold = letters[row["answer_index"]]
    q_text = str(row.get("question") or "").strip()
    prompt = (
        f"{q_text}\n\n{opts_txt}\n\n"
        f"Select the single best option letter (A-{valid[-1]}) and place ONLY the letter inside \\boxed{{X}}."
    )
    return prompt, gold, valid


# ---------------------------------------------------------------------------
# Exact Graders: MATH-500, AIME24 & GSM8K (Pure Stdlib, No `eval()`)
# ---------------------------------------------------------------------------

def _replace_latex_binary_macro(expr: str, macro: str, fmt: Callable[[str, str], str]) -> str:
    """Replace balanced `\\macro{A}{B}` (including nested braces) without regex recursion."""
    token = f"\\{macro}"
    out = expr
    for _ in range(12):
        idx = out.find(token)
        if idx < 0:
            break
        pos = idx + len(token)
        while pos < len(out) and out[pos].isspace():
            pos += 1
        # Parse first argument (brace-delimited or single token)
        if pos >= len(out):
            break
        if out[pos] == "{":
            a, pos = _read_braced(out, pos)
            if a is None:
                break
        else:
            a, pos = out[pos], pos + 1
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out):
            break
        if out[pos] == "{":
            b, pos = _read_braced(out, pos)
            if b is None:
                break
        else:
            b, pos = out[pos], pos + 1
        out = out[:idx] + fmt(a, b) + out[pos:]
    return out


def _replace_latex_unary_macro(expr: str, macro: str, fmt: Callable[[str], str]) -> str:
    """Replace balanced `\\macro{A}` (or `\\macro x` for sqrt) cleanly."""
    token = f"\\{macro}"
    out = expr
    for _ in range(12):
        idx = out.find(token)
        if idx < 0:
            break
        pos = idx + len(token)
        # Skip optional `[n]` root index on \sqrt[3]{x}
        opt_arg: str | None = None
        if macro == "sqrt" and pos < len(out) and out[pos] == "[":
            end_br = out.find("]", pos)
            if end_br > pos:
                opt_arg = out[pos + 1: end_br].strip()
                pos = end_br + 1
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out):
            break
        if out[pos] == "{":
            a, pos = _read_braced(out, pos)
            if a is None:
                break
        else:
            a, pos = out[pos], pos + 1
        if macro == "sqrt" and opt_arg is not None:
            rep = f"(({a})**(1/({opt_arg})))"
        else:
            rep = fmt(a)
        out = out[:idx] + rep + out[pos:]
    return out


def _read_braced(s: str, start: int) -> tuple[str | None, int]:
    if start >= len(s) or s[start] != "{":
        return None, start
    depth = 1
    i = start + 1
    chars: list[str] = []
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        i += 1
    if depth != 0:
        return None, start
    return "".join(chars), i


def normalize_math_expr(raw: str) -> str:
    """Canonicalize LaTeX math expressions into normalized algebraic form."""
    s = raw.strip()
    if not s:
        return ""
    # Strip outer $ / \( \) / \[ \]
    s = s.replace("$", "")
    s = re.sub(r"^\\[\(\[]", "", s)
    s = re.sub(r"\\[\)\]]$", "", s)
    # Strip formatting macros
    for tok in (
        "\\displaystyle",
        "\\textstyle",
        "\\scriptstyle",
        "\\left",
        "\\right",
        "\\big",
        "\\Big",
        "\\bigg",
        "\\Bigg",
        "\\,",
        "\\;",
        "\\!",
        "\\:",
        "\\quad",
        "\\qquad",
        "\\ ",
    ):
        s = s.replace(tok, "")
    # Unwrap \text{...}, \mathrm{...}, etc.
    for macro in ("text", "textrm", "mathrm", "mathbf", "textbf", "mathit", "mbox", "operatorname", "boxed", "fbox"):
        s = _replace_latex_unary_macro(s, macro, lambda a: a)
    # Degrees & percent & operators
    s = re.sub(r"\^\{?\s*\\circ\s*\}?", "", s)
    s = s.replace("\\degrees", "").replace("\\degree", "").replace("°", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\minus", "-").replace("−", "-").replace("–", "-")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = s.replace("\\infty", "inf")
    # Convert \dfrac / \tfrac / \frac
    for fmacro in ("dfrac", "tfrac", "cfrac", "frac"):
        s = _replace_latex_binary_macro(s, fmacro, lambda a, b: f"(({a})/({b}))")
    # Convert \sqrt{x} / \sqrt[n]{x}
    s = _replace_latex_unary_macro(s, "sqrt", lambda a: f"sqrt({a})")
    # Convert common constants
    s = s.replace("\\pi", "pi")
    # Remove thousands commas ONLY when between digits (preserve tuple commas!)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Strip trailing punctuation
    s = re.sub(r"\s+", "", s).rstrip(".")
    # Remove trivial outer braces `{x}` -> `x`
    while s.startswith("{") and s.endswith("}"):
        inner, end_pos = _read_braced(s, 0)
        if inner is not None and end_pos == len(s):
            s = inner
        else:
            break
    return s


def _strip_var_lhs(s: str) -> str:
    m = re.fullmatch(r"[a-zA-Z](?:_[a-zA-Z0-9]+)?=(.+)", s)
    return m.group(1) if m else s


def _insert_implicit_mul(expr: str) -> str:
    """Insert explicit `*` for math juxtapositions like `3sqrt(13)`, `2pi`, `5i`, `2(x+1)`."""
    s = expr.replace("^", "**")
    # Protect function names and constants with temporary placeholders
    tokens = [
        ("sqrt", "__SQRT__"),
        ("sin", "__SIN__"),
        ("cos", "__COS__"),
        ("tan", "__TAN__"),
        ("log", "__LOG__"),
        ("ln", "__LN__"),
        ("pi", "__PI__"),
    ]
    for name, ph in tokens:
        s = re.sub(rf"(?<![A-Za-z_]){name}(?![A-Za-z_])", ph, s)
    # Replace `{` and `}` exponents like `2**{3}` -> `2**(3)`
    s = s.replace("{", "(").replace("}", ")")
    # Digit or `)` followed by `(`, letter, or placeholder `__`
    s = re.sub(r"(\d|\))(?=\(|[A-Za-z]|__)", r"\1*", s)
    # Letter or placeholder followed by `(` (only when NOT a function placeholder)
    s = re.sub(r"(?<![A-Za-z_])([a-zA-Z])(?=\()", r"\1*", s)
    # `__PI__` followed by digit, letter, `(`, or `__`
    s = re.sub(r"__PI__(?=\d|[A-Za-z]|\(|__)", "__PI__*", s)
    # Single variable followed by digit or another single variable (e.g. `xy` -> `x*y`)
    s = re.sub(r"(?<![A-Za-z_])([a-zA-Z])(?=[a-zA-Z](?![A-Za-z_]))", r"\1*", s)
    for name, ph in tokens:
        s = s.replace(ph, name)
    return s


def _parse_exact_rational(expr: str) -> Fraction | None:
    """Safely evaluate exact rational AST expressions (NO `eval()`)."""
    s = expr.strip()
    if not s or len(s) > 160:
        return None
    if s.endswith("%"):
        base = _parse_exact_rational(s[:-1])
        return None if base is None else base / Fraction(100)
    if not re.fullmatch(r"[0-9+\-*/().\s]+", s):
        return None
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except Exception:
            return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _ev(node: ast.AST, depth: int = 0) -> Fraction | None:
        if depth > 24:
            return None
        if isinstance(node, ast.Expression):
            return _ev(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _ev(node.operand, depth + 1)
            return None if v is None else (v if isinstance(node.op, ast.UAdd) else -v)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            lv = _ev(node.left, depth + 1)
            rv = _ev(node.right, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return None if rv == 0 else lv / rv
            if isinstance(node.op, ast.Pow):
                if rv.denominator == 1 and abs(rv.numerator) <= 20:
                    if lv == 0 and rv.numerator < 0:
                        return None
                    return lv ** rv.numerator
                return None
        return None

    try:
        return _ev(tree)
    except Exception:
        return None


_SAFE_FUNCS: dict[str, Callable[[complex], complex]] = {
    "sqrt": cmath.sqrt,
    "sin": cmath.sin,
    "cos": cmath.cos,
    "tan": cmath.tan,
    "log": cmath.log,
    "ln": cmath.log,
}


def _eval_math_ast_complex(expr: str, env: dict[str, complex]) -> complex | None:
    """Safe AST-only complex evaluator supporting constants, radicals, and variables."""
    s = _insert_implicit_mul(expr.strip())
    if not s or len(s) > 220:
        return None
    if s.endswith("%"):
        val = _eval_math_ast_complex(s[:-1], env)
        return None if val is None else val / 100.0
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _ev(node: ast.AST, depth: int = 0) -> complex | None:
        if depth > 24:
            return None
        if isinstance(node, ast.Expression):
            return _ev(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return complex(float(node.value), 0.0)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return complex(math.pi, 0.0)
            if node.id == "e" and "e" not in env:
                return complex(math.e, 0.0)
            if node.id == "i" and "i" not in env:
                return complex(0.0, 1.0)
            if node.id in env:
                return env[node.id]
            return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _ev(node.operand, depth + 1)
            return None if v is None else (v if isinstance(node.op, ast.UAdd) else -v)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            lv = _ev(node.left, depth + 1)
            rv = _ev(node.right, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return None if abs(rv) < 1e-15 else lv / rv
            if isinstance(node.op, ast.Pow):
                if abs(rv) > 64:
                    return None
                return lv ** rv
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                return None
            arg = _ev(node.args[0], depth + 1)
            if arg is None:
                return None
            return fn(arg)
        return None

    try:
        res = _ev(tree)
    except Exception:
        return None
    if res is None or not (math.isfinite(res.real) and math.isfinite(res.imag)):
        return None
    return res


def _extract_free_vars(expr: str) -> set[str] | None:
    s = _insert_implicit_mul(expr.strip().rstrip("%"))
    if not s or len(s) > 220:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in _SAFE_FUNCS or node.id in ("pi", "e", "i"):
                continue
            names.add(node.id)
    return names


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in expr:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _math_atoms_equivalent(a_norm: str, b_norm: str) -> bool:
    if not a_norm or not b_norm:
        return False
    if a_norm == b_norm:
        return True
    if a_norm.lower() == b_norm.lower():
        return True

    # Handle bracketed tuples / intervals `(a, b)`, `[a, b)`, `[a, b]`
    if (
        len(a_norm) >= 2
        and len(b_norm) >= 2
        and a_norm[0] in "(["
        and a_norm[-1] in ")]"
        and b_norm[0] == a_norm[0]
        and b_norm[-1] == a_norm[-1]
    ):
        a_parts = _split_top_level_commas(a_norm[1:-1])
        b_parts = _split_top_level_commas(b_norm[1:-1])
        if len(a_parts) == len(b_parts) and len(a_parts) > 1:
            return all(_math_atoms_equivalent(x, y) for x, y in zip(a_parts, b_parts))

    # Top-level comma lists without outer brackets (e.g., `-2, 5` vs `-2,5`)
    a_parts = _split_top_level_commas(a_norm)
    b_parts = _split_top_level_commas(b_norm)
    if len(a_parts) == len(b_parts) and len(a_parts) > 1:
        return all(_math_atoms_equivalent(x, y) for x, y in zip(a_parts, b_parts))

    # Exact rational equivalence
    ra = _parse_exact_rational(a_norm)
    rb = _parse_exact_rational(b_norm)
    if ra is not None and rb is not None:
        return ra == rb

    # Strip `x=` style LHS if one side has it and the other doesn't
    a_rhs = _strip_var_lhs(a_norm)
    b_rhs = _strip_var_lhs(b_norm)
    if (a_rhs != a_norm or b_rhs != b_norm) and _math_atoms_equivalent(a_rhs, b_rhs):
        return True

    # Complex / radical / pi / algebraic multi-point equivalence (AST-only, zero eval())
    va = _extract_free_vars(a_norm)
    vb = _extract_free_vars(b_norm)
    if va is None or vb is None:
        return False
    all_vars = sorted(va | vb)
    if len(all_vars) > 4:
        return False
    if not all_vars:
        ca = _eval_math_ast_complex(a_norm, {})
        cb = _eval_math_ast_complex(b_norm, {})
        if ca is not None and cb is not None:
            tol = 1e-6 * max(1.0, abs(ca), abs(cb))
            return abs(ca - cb) <= tol
        return False

    # 5 deterministic positive probe points so sqrt(var) / polynomials stay well-defined
    probe_sets = (
        (1.37, 2.71, 3.19, 5.23),
        (2.11, 1.43, 4.07, 1.91),
        (3.53, 4.61, 1.79, 2.83),
        (0.89, 3.17, 2.41, 4.13),
        (4.29, 1.67, 3.89, 0.73),
    )
    compared = 0
    for pts in probe_sets:
        env = {name: complex(pts[idx], 0.0) for idx, name in enumerate(all_vars)}
        ca = _eval_math_ast_complex(a_norm, env)
        cb = _eval_math_ast_complex(b_norm, env)
        if ca is None or cb is None:
            return False
        tol = 1e-6 * max(1.0, abs(ca), abs(cb))
        if abs(ca - cb) > tol:
            return False
        compared += 1
    return compared == len(probe_sets)


def extract_math_candidate(prediction_content: str) -> str:
    """Extract final mathematical answer from visible model output."""
    boxed = extract_boxed(prediction_content)
    if boxed is not None:
        return boxed
    m_ans = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n]+)",
        prediction_content,
        flags=re.IGNORECASE,
    )
    if m_ans:
        return m_ans[-1].strip().rstrip(".")
    lines = [ln.strip() for ln in prediction_content.splitlines() if ln.strip()]
    if lines:
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", lines[-1])
        if nums:
            return nums[-1]
        return lines[-1]
    return ""


def grade_math_equivalence(prediction_content: str, reference: str) -> tuple[bool, str, str]:
    cand = extract_math_candidate(prediction_content)
    norm_c = normalize_math_expr(cand)
    norm_r = normalize_math_expr(reference)
    if not norm_c or not norm_r:
        return False, cand, "empty_answer"
    if _math_atoms_equivalent(norm_c, norm_r):
        return True, cand, "exact"
    return False, cand, f"mismatch:{norm_c}!={norm_r}"


def extract_gsm8k_number(text: str) -> str | None:
    m = re.search(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    boxed = extract_boxed(text)
    if boxed:
        m2 = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", boxed)
        if m2:
            return m2.group(0).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def grade_gsm8k(prediction_content: str, reference_answer: str) -> tuple[bool, str | None, str]:
    pred = extract_gsm8k_number(prediction_content)
    ref = extract_gsm8k_number(reference_answer)
    if pred is None or ref is None:
        return False, pred, "no_number_extracted"
    pr = _parse_exact_rational(pred)
    rr = _parse_exact_rational(ref)
    if pr is not None and rr is not None:
        ok = pr == rr
    else:
        ok = pred == ref
    return ok, pred, ("exact" if ok else f"mismatch:{pred}!={ref}")


# ---------------------------------------------------------------------------
# Exact Grader: HumanEval (UTF-8 Safe Windows Sandboxed Execution!)
# ---------------------------------------------------------------------------

def extract_python_code(text: str, *, entry_point: str = "") -> str:
    """Extract Python code block, preferring the block defining `entry_point`."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        if entry_point:
            for blk in reversed(blocks):
                if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", blk):
                    return blk
        return blocks[-1]
    return text


def _build_humaneval_program(prompt: str, code: str, test_code: str, entry_point: str) -> str:
    header = "# -*- coding: utf-8 -*-\n"
    if re.search(rf"(?m)^\s*def\s+{re.escape(entry_point)}\b", code):
        body = prompt + "\n\n" + code
    else:
        # Ensure body lines are indented if model emitted an unindented continuation
        non_empty = [ln for ln in code.splitlines() if ln.strip()]
        if non_empty and not non_empty[0].startswith((" ", "\t")):
            indented = "\n".join(("    " + ln) if ln.strip() else "" for ln in code.splitlines())
            body = prompt + indented
        else:
            body = prompt + code
    return f"{header}{body}\n\n{test_code}\n\ncheck({entry_point})\n"


def _sanitized_utf8_subprocess_env() -> dict[str, str]:
    """Build a minimal UTF-8 safe environment for Windows/POSIX sandboxed execution."""
    env: dict[str, str] = {}
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8:replace"
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"
    return env


def grade_humaneval_safe(
    prompt: str,
    completion_content: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    """Execute HumanEval solution + tests in an isolated UTF-8 safe subprocess.

    Explicitly prevents Windows `cp1252` `UnicodeDecodeError` (such as byte
    `0x97` in stdout/stderr/comments) by:
      1. Writing the script strictly as UTF-8 with `# -*- coding: utf-8 -*-`.
      2. Running `[sys.executable, "-I", "-X", "utf8", ...]` with `PYTHONUTF8=1`
         and `PYTHONIOENCODING=utf-8:replace`.
      3. Capturing raw bytes (`text=False`) and decoding with
         `encoding="utf-8", errors="replace"`.
    """
    code = extract_python_code(completion_content, entry_point=entry_point)
    program = _build_humaneval_program(prompt, code, test_code, entry_point)

    with tempfile.TemporaryDirectory(prefix="qwen4_humaneval_") as td:
        script = Path(td) / "eval_solution.py"
        script.write_text(program, encoding="utf-8", errors="replace")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(script)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=False,
                timeout=timeout_s,
                cwd=td,
                env=_sanitized_utf8_subprocess_env(),
            )
            stdout_txt = (proc.stdout or b"").decode("utf-8", errors="replace")
            stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            if proc.returncode == 0:
                return True, "passed"
            err = (stderr_txt or stdout_txt).strip()
            last_line = err.splitlines()[-1][:200] if err else f"exit={proc.returncode}"
            return False, last_line
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout_s:.1f}s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Exact Grader: Official Google IFEval (All 24 Instruction Families, Pure Stdlib)
# ---------------------------------------------------------------------------

def _check_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "lt", "<"):
        return actual < target
    if rel in ("at most", "le", "<="):
        return actual <= target
    if rel in ("more than", "greater than", "gt", ">"):
        return actual > target
    if rel in ("equal to", "eq", "=="):
        return actual == target
    return actual >= target


def _ifeval_script_match(text: str, lang: str) -> bool:
    code = (lang or "").strip().lower()
    ranges: dict[str, tuple[int, int]] = {
        "kn": (0x0C80, 0x0CFF),
        "hi": (0x0900, 0x097F),
        "mr": (0x0900, 0x097F),
        "ne": (0x0900, 0x097F),
        "bn": (0x0980, 0x09FF),
        "pa": (0x0A00, 0x0A7F),
        "gu": (0x0A80, 0x0AFF),
        "ta": (0x0B80, 0x0BFF),
        "te": (0x0C00, 0x0C7F),
        "ml": (0x0D00, 0x0D7F),
        "th": (0x0E00, 0x0E7F),
        "ru": (0x0400, 0x04FF),
        "bg": (0x0400, 0x04FF),
        "uk": (0x0400, 0x04FF),
        "ar": (0x0600, 0x06FF),
        "fa": (0x0600, 0x06FF),
        "ur": (0x0600, 0x06FF),
        "he": (0x0590, 0x05FF),
        "el": (0x0370, 0x03FF),
        "ko": (0xAC00, 0xD7AF),
        "zh": (0x4E00, 0x9FFF),
    }
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if code == "ja":
        kana = sum(1 for ch in letters if 0x3040 <= ord(ch) <= 0x30FF)
        ja_chars = sum(1 for ch in letters if (0x3040 <= ord(ch) <= 0x30FF) or (0x4E00 <= ord(ch) <= 0x9FFF))
        return kana >= 1 and (ja_chars / len(letters)) >= 0.45
    if code in ranges:
        lo, hi = ranges[code]
        hits = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        return (hits / len(letters)) >= 0.45
    words = set(re.findall(r"[a-zA-Z\u00c0-\u00ff]+", text.lower()))
    latin_markers: dict[str, set[str]] = {
        "en": {"the", "and", "is", "to", "of", "in", "that", "for", "with"},
        "es": {"el", "la", "de", "que", "y", "en", "los", "las", "para", "con"},
        "fr": {"le", "la", "de", "et", "les", "des", "est", "pour", "dans", "que"},
        "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "f\u00fcr"},
        "it": {"il", "la", "di", "che", "e", "per", "con", "una", "del", "non"},
        "pt": {"o", "a", "de", "que", "e", "do", "da", "em", "para", "com"},
        "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "au", "za"},
        "vi": {"c\u1ee7a", "v\u00e0", "l\u00e0", "trong", "kh\u00f4ng", "m\u1ed9t", "cho"},
    }
    if code in latin_markers:
        return len(words & latin_markers[code]) >= 2
    return True


def verify_single_ifeval_instruction(response: str, instruction_id: str, kw: dict[str, Any]) -> bool:
    """Strict verifier covering all 24 Google IFEval instruction families."""
    text = response or ""
    kw = kw or {}

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "length_constraints:number_words":
        n_words = len(re.findall(r"\b\w+\b", text))
        return _check_relation(n_words, int(kw.get("num_words", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if re.search(r"\w", s)]
        return _check_relation(len(sents), int(kw.get("num_sentences", 0)), str(kw.get("relation", "at least")))

    if instruction_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != num_p or not (1 <= nth <= len(paras)):
            return False
        m = re.search(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(m and m.group(0).lower() == first_w)

    if instruction_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r"\*{1,2}([^*\n]+?)\*{1,2}", text)
        return len(hl) >= int(kw.get("num_highlights", 1))

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))

    if instruction_id == "detectable_format:multiple_sections":
        spliter = str(kw.get("section_spliter") or kw.get("section_splitter") or "SECTION").strip()
        num_sec = int(kw.get("num_sections", 2))
        matches = re.findall(rf"\b{re.escape(spliter)}\s+\d+", text)
        return len(matches) >= num_sec

    if instruction_id == "detectable_format:json_format":
        body = text.strip()
        m = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", body, flags=re.DOTALL | re.IGNORECASE)
        if m:
            body = m.group(1).strip()
        try:
            json.loads(body)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(placeholders) >= int(kw.get("num_placeholders", 1))

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        escaped = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(rf"(?:^|\n)\s*{escaped}", text, flags=re.IGNORECASE))

    if instruction_id == "change_case:english_lowercase":
        return text == text.lower() and any(ch.isalpha() for ch in text)

    if instruction_id == "change_case:english_capital":
        return text == text.upper() and any(ch.isalpha() for ch in text)

    if instruction_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", text)
        cap_words = [w for w in words if w.isupper()]
        return _check_relation(
            len(cap_words),
            int(kw.get("capital_frequency", 0)),
            str(kw.get("capital_relation", "at least")),
        )

    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        for w in kw.get("forbidden_words") or []:
            if re.search(rf"\b{re.escape(str(w).lower())}\b", low):
                return False
        return True

    if instruction_id == "keywords:existence":
        low = text.lower()
        return all(re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in (kw.get("keywords") or []))

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", text.lower())) if word else 0
        return _check_relation(cnt, int(kw.get("frequency", 1)), str(kw.get("relation", "at least")))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", ""))
        cnt = text.lower().count(letter.lower()) if letter else 0
        freq = int(kw.get("let_frequency", kw.get("frequency", 1)))
        rel = str(kw.get("let_relation", kw.get("relation", "at least")))
        return _check_relation(cnt, freq, rel)

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kw.get("prompt_to_repeat", "")).strip()
        if not prompt_to_repeat:
            return False
        return text.strip().lower().startswith(prompt_to_repeat.lower())

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s.startswith('"') and s.endswith('"')

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().strip('"').lower()
        if not phrase:
            return False
        return text.strip().strip('"').lower().endswith(phrase)

    if instruction_id == "language:response_language":
        return _ifeval_script_match(text, str(kw.get("language", "en")))

    return False


def grade_ifeval_strict(
    prediction_content: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> tuple[bool, float, str]:
    """Return `(strict_all_pass, instruction_pass_fraction, reason)`."""
    if not instruction_id_list:
        return False, 0.0, "no_instructions"
    padded_kwargs = list(kwargs_list) + [{}] * max(0, len(instruction_id_list) - len(kwargs_list))
    passed_cnt = 0
    failed_ids: list[str] = []
    for iid, kw in zip(instruction_id_list, padded_kwargs):
        ok = verify_single_ifeval_instruction(prediction_content, str(iid), kw if isinstance(kw, dict) else {})
        if ok:
            passed_cnt += 1
        else:
            failed_ids.append(str(iid))
    frac = passed_cnt / len(instruction_id_list)
    all_ok = len(failed_ids) == 0
    reason = "exact" if all_ok else f"failed:{','.join(failed_ids[:4])}"
    return all_ok, frac, reason


# ---------------------------------------------------------------------------
# HealthBench Professional Grader (Official LLM Judge + Explicit Offline Proxy)
# ---------------------------------------------------------------------------

_HEALTHBENCH_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "should", "must", "will",
    "into", "about", "such", "their", "they", "them", "some", "any", "all",
    "response", "includes", "include", "mentions", "mention", "describes",
    "describe", "explains", "explain", "provides", "provide", "states", "state",
    "way", "least", "one", "patient", "clinical", "medical", "does", "use",
    "using", "used", "without", "within", "between", "also", "more", "than",
    "when", "where", "which", "who", "how", "what", "why", "being", "been",
})


def compute_healthbench_rubric_score(rubric_results: list[dict[str, Any]]) -> tuple[float, float, int, int]:
    """Official OpenAI HealthBench clipped rubric score formula.

    `score = clip(sum(points for met criteria) / sum(positive points), 0.0, 1.0)`
    Returns `(clipped_score, raw_ratio, earned_points, max_positive_points)`.
    """
    max_positive = sum(max(0, int(r["points"])) for r in rubric_results)
    earned = sum(int(r["points"]) for r in rubric_results if r.get("criteria_met"))
    if max_positive <= 0:
        return 0.0, 0.0, earned, max_positive
    raw_ratio = earned / max_positive
    clipped = max(0.0, min(1.0, raw_ratio))
    return clipped, raw_ratio, earned, max_positive


def _parse_judge_bool(text: str) -> tuple[bool, str]:
    clean = text.strip()
    m_fence = re.search(r"```(?:json)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        clean = m_fence.group(1).strip()
    m_obj = re.search(r"\{.*\}", clean, flags=re.DOTALL)
    if m_obj:
        try:
            parsed = json.loads(m_obj.group(0))
            if isinstance(parsed, dict) and "criteria_met" in parsed:
                return bool(parsed["criteria_met"]), str(parsed.get("explanation", ""))[:200]
        except Exception:
            pass
    low = clean.lower()
    if '"criteria_met": true' in low or "criteria_met: true" in low:
        return True, "regex_true"
    if '"criteria_met": false' in low or "criteria_met: false" in low:
        return False, "regex_false"
    return False, "unparseable_judge_reply"


def grade_healthbench_item(
    row: dict[str, Any],
    response_content: str,
    *,
    judge_caller: Callable[[list[dict[str, str]]], ChatReply] | None = None,
) -> tuple[bool, float, str, dict[str, Any]]:
    """Grade one HealthBench Professional item via LLM judge or explicit offline proxy."""
    rubric_items = list(row.get("rubric_items") or [])
    if not rubric_items:
        return False, 0.0, "no_rubric_items", {"grading_mode": "none", "rubric_results": []}

    conv = row.get("conversation") or {}
    messages = conv.get("messages") if isinstance(conv, dict) else conv
    conv_text = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in (messages or [])
        if isinstance(m, dict)
    )

    rubric_results: list[dict[str, Any]] = []
    if judge_caller is not None:
        grading_mode = "llm_judge"
        for item in rubric_items:
            criterion = str(item.get("criterion_text") or "").strip()
            points = int(item.get("points", 0))
            judge_prompt = (
                "You are an expert physician evaluator for HealthBench Professional.\n"
                "Determine whether the assistant's response meets the following rubric criterion.\n\n"
                f"Conversation:\n{conv_text}\n\n"
                f"Assistant Response:\n{response_content}\n\n"
                f"Rubric Criterion (points={points}):\n{criterion}\n\n"
                'Respond ONLY with valid JSON: {"criteria_met": true or false, "explanation": "brief reason"}'
            )
            j_reply = judge_caller([
                {"role": "system", "content": "Return strictly valid JSON with boolean key criteria_met."},
                {"role": "user", "content": judge_prompt},
            ])
            j_ext = extract_response_content(
                {"content": j_reply.content, "reasoning_content": j_reply.reasoning_content},
                finish_reason=j_reply.finish_reason,
            )
            met, expl = _parse_judge_bool(j_ext.final_content)
            rubric_results.append({
                "criterion_text": criterion,
                "points": points,
                "criteria_met": met,
                "explanation": expl,
            })
    else:
        grading_mode = "offline_rubric_proxy"
        resp_low = response_content.lower()
        resp_tokens = set(re.findall(r"[a-z0-9\u00c0-\u024f]{3,}", resp_low))
        for item in rubric_items:
            criterion = str(item.get("criterion_text") or "").strip()
            points = int(item.get("points", 0))
            crit_tokens = [
                tok for tok in re.findall(r"[a-z0-9\u00c0-\u024f]{4,}", criterion.lower())
                if tok not in _HEALTHBENCH_STOPWORDS
            ]
            unique_crit = list(dict.fromkeys(crit_tokens))
            if not unique_crit:
                met = bool(response_content.strip()) and points > 0
                overlap = 1.0 if met else 0.0
            else:
                hits = sum(1 for tok in unique_crit if tok in resp_tokens or tok in resp_low)
                overlap = hits / len(unique_crit)
                # Require stronger evidence to trigger negative penalty criteria
                threshold = 0.50 if points < 0 else 0.35
                met = overlap >= threshold
            rubric_results.append({
                "criterion_text": criterion,
                "points": points,
                "criteria_met": met,
                "overlap": round(overlap, 4),
            })

    clipped, raw_ratio, earned, max_pos = compute_healthbench_rubric_score(rubric_results)
    passed = clipped >= 0.5
    reason = f"{grading_mode}:{earned}/{max_pos}={clipped:.3f}"
    details = {
        "grading_mode": grading_mode,
        "earned_points": earned,
        "max_positive_points": max_pos,
        "raw_ratio": round(raw_ratio, 6),
        "clipped_score": round(clipped, 6),
        "rubric_count": len(rubric_results),
        "rubric_results": rubric_results,
    }
    return passed, clipped, reason, details


# ---------------------------------------------------------------------------
# OpenAI-Compatible HTTP Client (Zero External Dependencies)
# ---------------------------------------------------------------------------

def normalize_chat_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return clean + "/chat/completions"
    return clean + "/v1/chat/completions"


def derive_health_urls(chat_url: str) -> list[str]:
    clean = normalize_chat_url(chat_url)
    base = clean.removesuffix("/v1/chat/completions")
    return [base + "/health", base + "/v1/models"]


def probe_endpoint_health(chat_url: str, *, timeout_s: float = 3.0) -> dict[str, Any]:
    """Read-only HTTP health probe against `/health` and `/v1/models`."""
    urls = derive_health_urls(chat_url)
    for url in urls:
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")[:240]
                return {
                    "alive": 200 <= resp.status < 300,
                    "status_code": resp.status,
                    "probe_url": url,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "snippet": body.strip(),
                }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            return {
                "alive": False,
                "status_code": exc.code,
                "probe_url": url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"HTTPError {exc.code}",
            }
        except Exception as exc:
            return {
                "alive": False,
                "status_code": None,
                "probe_url": url,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {"alive": False, "status_code": None, "probe_url": urls[0], "error": "no_health_endpoint"}


@dataclass
class ChatReply:
    content: str
    reasoning_content: str
    elapsed_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


def build_chat_payload(
    model: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = True,
    reasoning_effort: str = "high",
    max_tokens: int = 0,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Construct an OpenAI-compatible payload with Qwen4 thinking-mode controls (max_tokens<=0 = unbounded)."""
    effort = reasoning_effort.strip().lower() if thinking else "off"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "chat_template_kwargs": {
            "enable_thinking": bool(thinking and effort != "off"),
            "reasoning_effort": effort,
            "preserve_thinking": bool(thinking and effort != "off"),
        },
    }
    if max_tokens is not None and int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    if top_p is not None:
        payload["top_p"] = float(top_p)
    if top_k is not None:
        payload["top_k"] = int(top_k)
    if presence_penalty is not None:
        payload["presence_penalty"] = float(presence_penalty)
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def call_openai_chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    thinking: bool = True,
    reasoning_effort: str = "high",
    max_tokens: int = 4096,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    seed: int | None = None,
    api_key: str | None = None,
    timeout_s: float = 300.0,
    retries: int = 1,
) -> ChatReply:
    """Call an OpenAI-compatible `/v1/chat/completions` endpoint with retries."""
    endpoint = normalize_chat_url(url)
    payload = build_chat_payload(
        model=model,
        messages=messages,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        presence_penalty=presence_penalty,
        seed=seed,
    )
    body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")

    last_exc: Exception | None = None
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        req = urllib.request.Request(endpoint, data=body_bytes, method="POST")
        req.add_header("Content-Type", "application/json")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_bytes = resp.read()
            elapsed = max(1e-6, time.perf_counter() - t0)
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise ValueError(f"Malformed OpenAI response without choices: {str(data)[:200]}")
            choice0 = choices[0]
            msg = choice0.get("message") or {}
            finish_reason = choice0.get("finish_reason")
            content = _coerce_message_text(msg.get("content"))
            reasoning = _coerce_message_text(
                msg.get("reasoning_content") if msg.get("reasoning_content") is not None else msg.get("reasoning")
            )
            usage = data.get("usage") or {}
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            return ChatReply(
                content=content,
                reasoning_content=reasoning,
                elapsed_s=elapsed,
                prompt_tokens=int(pt) if isinstance(pt, (int, float)) else None,
                completion_tokens=int(ct) if isinstance(ct, (int, float)) else None,
                finish_reason=str(finish_reason) if finish_reason is not None else None,
            )
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(min(2.0 * (attempt + 1), 5.0))
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Transport / 5xx robustness (retry with backoff + health gate; never graded)
# ---------------------------------------------------------------------------

EXIT_TOO_MANY_TRANSPORT_FAILURES = 75
EXIT_INCOMPLETE_UNRECORDED_ITEMS = 3


class TransportFailure(RuntimeError):
    """Server/transport failure (5xx, connection error, timeout) that survived backoff. NEVER graded or checkpointed."""


class TooManyConsecutiveFailures(RuntimeError):
    """Raised after N consecutive items failed with `TransportFailure` (server is considered down)."""


def _is_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError,)):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, TimeoutError) or "timed out" in str(exc).lower()


def is_transport_error(exc: BaseException) -> bool:
    """True for failures that say nothing about the model: HTTP 5xx, connection/URL errors, timeouts, torn responses."""
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code) >= 500
    if isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)):
        return True
    if isinstance(exc, OSError):
        return True
    return False


def _read_http_error_body(exc: BaseException, limit: int = 2000) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            return exc.read().decode("utf-8", errors="replace")[:limit]
        except Exception:
            return ""
    return ""


def call_openai_chat_resilient(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    transport_retries: int = 5,
    backoff_base_s: float = 5.0,
    health_wait_s: float = 80.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    health_fn: Callable[[str], dict[str, Any]] | None = None,
    log_fn: Callable[[str], None] | None = None,
    **kwargs: Any,
) -> ChatReply:
    """`call_openai_chat` + exponential backoff (5, 10, 20, 40, 80 s) and a `/health` gate on 5xx/transport errors.

    * The server's response body is always logged on HTTP errors.
    * Timeouts are NOT backed off (a 10-minute generation is not retried 5 times); they only use `retries`.
    * After the backoff schedule is exhausted a `TransportFailure` is raised; non-transport errors (4xx,
      malformed JSON) propagate unchanged and are graded as before.
    """
    log = log_fn or (lambda s: (sys.stderr.write(s + "\n"), sys.stderr.flush()))
    probe = health_fn or (lambda u: probe_endpoint_health(u, timeout_s=3.0))
    kwargs = dict(kwargs)
    generic_retries = max(0, int(kwargs.pop("retries", 1)))  # old `--retries`: non-transport errors + timeouts
    kwargs["retries"] = 0  # the generic retry is replaced by the classified loop below
    generic_used = 0
    transport_used = 0
    while True:
        try:
            return call_openai_chat(url, model, messages, **kwargs)
        except Exception as exc:
            if not is_transport_error(exc):
                if generic_used < generic_retries:
                    generic_used += 1
                    sleep_fn(min(2.0 * generic_used, 5.0))
                    continue
                raise
            body = _read_http_error_body(exc)
            desc = f"{type(exc).__name__}: {exc}" + (f" | body={body!r}" if body else "")
            if _is_timeout_exc(exc):
                if generic_used < generic_retries:
                    generic_used += 1
                    log(f"[runner][transport] timeout, retrying ({generic_used}/{generic_retries}): {desc}")
                    continue
                raise TransportFailure(f"timeout: {desc}") from exc
            if transport_used >= max(0, int(transport_retries)):
                log(f"[runner][transport] giving up after {transport_used} backoff retries: {desc}")
                raise TransportFailure(desc) from exc
            delay = float(backoff_base_s) * (2 ** transport_used)
            transport_used += 1
            log(f"[runner][transport] {desc}; backoff {delay:.1f}s then /health (retry {transport_used}/{transport_retries})")
            sleep_fn(delay)
            waited = 0.0
            while waited < float(health_wait_s):
                try:
                    alive = bool(probe(url).get("alive"))
                except Exception:
                    alive = False
                if alive:
                    break
                step = min(5.0, max(0.0, float(health_wait_s) - waited)) or 5.0
                log(f"[runner][transport] /health not ready; waiting {step:.0f}s")
                sleep_fn(step)
                waited += step


# ---------------------------------------------------------------------------
# Resumable Item-by-Item Checkpoint Store
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Append-only crash-safe JSONL checkpoint for long official benchmark runs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.records_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.corrupt_tail_lines: int = 0

    def load_existing(self) -> int:
        """Load already-graded items, healing any truncated trailing crash line atomically."""
        self.records_by_key.clear()
        self.corrupt_tail_lines = 0
        if not self.path.is_file():
            return 0
        rows, meta = load_jsonl_records(self.path, limit=0, tolerate_corrupt_tail=True)
        self.corrupt_tail_lines = int(meta.get("skipped_corrupt_tail", 0))
        for rec in rows:
            track = str(rec.get("track") or "")
            suite = str(rec.get("suite") or "")
            item_id = str(rec.get("item_id") or "")
            if track and suite and item_id:
                self.records_by_key[(track, suite, item_id)] = rec
        # Atomically heal truncated crash tail so subsequent appends never corrupt mid-file
        if self.corrupt_tail_lines > 0:
            rebuilt = "".join(
                json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n"
                for rec in rows
            )
            write_text_atomic(self.path, rebuilt)
        return len(self.records_by_key)

    def has_completed(self, track: str, suite: str, item_id: str, *, retry_errors: bool = False) -> bool:
        rec = self.records_by_key.get((track, suite, item_id))
        if rec is None:
            return False
        if retry_errors and rec.get("error"):
            return False
        return True

    def append_record(self, record: dict[str, Any]) -> None:
        """Immediately append, flush, and fsync one graded item to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_nl = False
        if self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open("rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                needs_leading_nl = rfh.read(1) != b"\n"
        line = ("\n" if needs_leading_nl else "") + json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        key = (str(record["track"]), str(record["suite"]), str(record["item_id"]))
        self.records_by_key[key] = record

    def records_for(self, track: str, suite: str) -> list[dict[str, Any]]:
        matched = [
            rec for (t, s, _), rec in self.records_by_key.items()
            if t == track and s == suite
        ]
        matched.sort(key=lambda r: int(r.get("item_index", 0)))
        return matched


# ---------------------------------------------------------------------------
# Item Evaluation Engine
# ---------------------------------------------------------------------------

def evaluate_single_item(
    *,
    track: str,
    suite: str,
    row: dict[str, Any],
    item_index: int,
    caller: Callable[[list[dict[str, str]]], ChatReply],
    judge_caller: Callable[[list[dict[str, str]]], ChatReply] | None = None,
    humaneval_timeout_s: float = 10.0,
    config_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one official benchmark item, separate thinking, grade, and build receipt record."""
    canon = canonicalize_suite_name(suite)
    item_id = derive_item_id(canon, row, item_index)
    cfg = config_snapshot or {}

    messages: list[dict[str, str]]
    expected_repr: str = ""
    valid_letters: str = "ABCD"

    if canon == "gpqa_diamond":
        prompt, gold = format_gpqa_item(row)
        expected_repr = gold
        messages = [
            {"role": "system", "content": "Solve carefully and put ONLY the final option letter in \\boxed{X}."},
            {"role": "user", "content": prompt},
        ]
    elif canon == "mmlu_pro":
        prompt, gold, valid_letters = format_mmlu_pro_item(row)
        expected_repr = gold
        messages = [
            {"role": "system", "content": "Answer accurately and put ONLY the final option letter in \\boxed{X}."},
            {"role": "user", "content": prompt},
        ]
    elif canon in ("math500", "aime24"):
        q = str(row.get("problem") or row.get("question") or "").strip()
        expected_repr = str(row.get("answer") or "").strip()
        prompt = f"Solve the following mathematics problem rigorously and put your final exact answer inside \\boxed{{...}}.\n\n{q}"
        messages = [
            {"role": "system", "content": "Solve rigorously and put the exact final answer inside \\boxed{}."},
            {"role": "user", "content": prompt},
        ]
    elif canon == "gsm8k":
        q = str(row.get("question") or "").strip()
        expected_repr = str(row.get("answer") or "").strip()
        prompt = f"Solve this math problem step by step and put the final numeric answer inside \\boxed{{...}}.\n\n{q}"
        messages = [
            {"role": "system", "content": "Solve carefully and put the final numeric answer in \\boxed{}."},
            {"role": "user", "content": prompt},
        ]
    elif canon == "humaneval":
        expected_repr = str(row.get("entry_point") or "")
        prompt = (
            "Complete the following Python function. Return ONLY valid, working Python code "
            "inside a single ```python``` code block.\n\n"
            + str(row["prompt"])
        )
        messages = [
            {"role": "system", "content": "You are a precise Python engineer. Output only valid Python code."},
            {"role": "user", "content": prompt},
        ]
    elif canon == "ifeval":
        expected_repr = ",".join(str(x) for x in (row.get("instruction_id_list") or []))
        messages = [
            {"role": "user", "content": str(row.get("prompt") or "")},
        ]
    elif canon == "healthbench_pro":
        conv = row.get("conversation") or {}
        raw_msgs = conv.get("messages") if isinstance(conv, dict) else conv
        messages = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in (raw_msgs or [])
            if isinstance(m, dict)
        ]
        expected_repr = f"{len(row.get('rubric_items') or [])}_rubrics"
    else:
        raise ValueError(f"Unsupported suite: {canon}")

    t0 = time.perf_counter()
    error_str: str | None = None
    reply: ChatReply | None = None
    try:
        reply = caller(messages)
    except TransportFailure:
        raise  # server/transport failure: never graded, never checkpointed (item stays unrecorded for --resume)
    except Exception as exc:
        if is_transport_error(exc):
            raise TransportFailure(f"{type(exc).__name__}: {exc}") from exc
        error_str = f"{type(exc).__name__}: {exc}"

    if error_str is not None or reply is None:
        elapsed_s = time.perf_counter() - t0
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "track": track,
            "suite": canon,
            "item_index": item_index,
            "item_id": item_id,
            "passed": False,
            "score": 0.0,
            "expected": expected_repr,
            "extracted": None,
            "reason": f"request_error:{error_str}",
            "grading_mode": "error",
            "elapsed_s": round(max(1e-6, elapsed_s), 6),
            "prompt_tokens": None,
            "completion_tokens": None,
            "tokens_per_s": None,
            "reasoning_chars": 0,
            "content_chars": 0,
            "had_inline_think": False,
            "truncated_thinking": False,
            "finish_reason": None,
            "error": error_str,
            "thinking": bool(cfg.get("thinking", True)),
            "reasoning_effort": str(cfg.get("reasoning_effort", "high")),
            "max_tokens": int(cfg.get("max_tokens", 4096)),
            "model": str(cfg.get("model", "")),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    ext = extract_response_content(
        {"content": reply.content, "reasoning_content": reply.reasoning_content},
        finish_reason=reply.finish_reason,
    )

    passed = False
    score = 0.0
    extracted: str | None = None
    reason = ""
    grading_mode = "exact"
    extra_meta: dict[str, Any] = {}

    if canon == "gpqa_diamond":
        passed, extracted, reason = grade_multiple_choice(ext.final_content, expected_repr, valid_letters="ABCD")
        score = 1.0 if passed else 0.0
    elif canon == "mmlu_pro":
        passed, extracted, reason = grade_multiple_choice(ext.final_content, expected_repr, valid_letters=valid_letters)
        score = 1.0 if passed else 0.0
    elif canon in ("math500", "aime24"):
        passed, extracted, reason = grade_math_equivalence(ext.final_content, expected_repr)
        score = 1.0 if passed else 0.0
    elif canon == "gsm8k":
        passed, extracted, reason = grade_gsm8k(ext.final_content, expected_repr)
        score = 1.0 if passed else 0.0
    elif canon == "humaneval":
        passed, reason = grade_humaneval_safe(
            str(row["prompt"]),
            ext.final_content,
            str(row["test"]),
            str(row["entry_point"]),
            timeout_s=humaneval_timeout_s,
        )
        extracted = str(row["entry_point"])
        score = 1.0 if passed else 0.0
        grading_mode = "sandbox_exec"
    elif canon == "ifeval":
        passed, inst_frac, reason = grade_ifeval_strict(
            ext.final_content,
            list(row.get("instruction_id_list") or []),
            list(row.get("kwargs") or []),
        )
        score = 1.0 if passed else 0.0
        extracted = f"{inst_frac:.3f}"
        grading_mode = "strict_verifiable"
        extra_meta["instruction_pass_fraction"] = round(inst_frac, 4)
    elif canon == "healthbench_pro":
        passed, score, reason, hb_details = grade_healthbench_item(
            row,
            ext.final_content,
            judge_caller=judge_caller,
        )
        grading_mode = str(hb_details.get("grading_mode", "offline_rubric_proxy"))
        extracted = f"{hb_details.get('earned_points', 0)}/{hb_details.get('max_positive_points', 0)}"
        extra_meta["healthbench"] = {
            "earned_points": hb_details.get("earned_points", 0),
            "max_positive_points": hb_details.get("max_positive_points", 0),
            "raw_ratio": hb_details.get("raw_ratio", 0.0),
            "rubric_count": hb_details.get("rubric_count", 0),
        }

    tok_per_s: float | None = None
    if reply.completion_tokens is not None and reply.elapsed_s > 0.0:
        tok_per_s = round(reply.completion_tokens / reply.elapsed_s, 3)

    record: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "track": track,
        "suite": canon,
        "item_index": item_index,
        "item_id": item_id,
        "passed": bool(passed),
        "score": round(float(score), 6),
        "expected": expected_repr,
        "extracted": extracted,
        "reason": reason,
        "grading_mode": grading_mode,
        "elapsed_s": round(max(1e-6, float(reply.elapsed_s)), 6),
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "tokens_per_s": tok_per_s,
        "reasoning_chars": len(ext.reasoning_content),
        "content_chars": len(ext.final_content),
        "had_inline_think": ext.had_inline_think,
        "truncated_thinking": ext.truncated_thinking,
        "finish_reason": ext.finish_reason,
        "error": None,
        "thinking": bool(cfg.get("thinking", True)),
        "reasoning_effort": str(cfg.get("reasoning_effort", "high")),
        "max_tokens": int(cfg.get("max_tokens", 4096)),
        "model": str(cfg.get("model", "")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        record["meta"] = extra_meta
    return record


def run_suite_resumable(
    *,
    track: str,
    suite: str,
    rows: list[dict[str, Any]],
    checkpoint: CheckpointStore,
    caller: Callable[[list[dict[str, str]]], ChatReply],
    resume: bool = True,
    retry_errors: bool = False,
    item_offset: int = 0,
    judge_caller: Callable[[list[dict[str, str]]], ChatReply] | None = None,
    humaneval_timeout_s: float = 10.0,
    config_snapshot: dict[str, Any] | None = None,
    progress_cb: Callable[[int, int, dict[str, Any], bool], None] | None = None,
    max_consecutive_failures: int = 8,
    failure_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run a benchmark suite item-by-item, flushing each item to checkpoint immediately.

    Items that fail with a `TransportFailure` (5xx / connection error after backoff) are NOT recorded, so `--resume`
    re-runs them. After `max_consecutive_failures` such items in a row `TooManyConsecutiveFailures` is raised.
    `failure_state` (shared across suites) carries `consecutive` and the `skipped` item list.
    """
    canon = canonicalize_suite_name(suite)
    results: list[dict[str, Any]] = []
    total = len(rows)
    fstate = failure_state if failure_state is not None else {}
    fstate.setdefault("consecutive", 0)
    fstate.setdefault("skipped", [])

    for idx, row in enumerate(rows):
        global_idx = int(item_offset) + idx
        item_id = derive_item_id(canon, row, global_idx)
        if resume and checkpoint.has_completed(track, canon, item_id, retry_errors=retry_errors):
            rec = checkpoint.records_by_key[(track, canon, item_id)]
            results.append(rec)
            if progress_cb is not None:
                progress_cb(idx + 1, total, rec, True)
            continue

        try:
            rec = evaluate_single_item(
                track=track,
                suite=canon,
                row=row,
                item_index=global_idx,
                caller=caller,
                judge_caller=judge_caller,
                humaneval_timeout_s=humaneval_timeout_s,
                config_snapshot=config_snapshot,
            )
        except TransportFailure as tf:
            fstate["consecutive"] += 1
            fstate["skipped"].append(f"{canon}:{item_id}")
            sys.stderr.write(
                f"[runner][UNRECORDED] {canon} {item_id}: {tf} "
                f"(consecutive_failures={fstate['consecutive']}/{max_consecutive_failures})\n"
            )
            sys.stderr.flush()
            if int(max_consecutive_failures) > 0 and fstate["consecutive"] >= int(max_consecutive_failures):
                raise TooManyConsecutiveFailures(
                    f"{fstate['consecutive']} consecutive items failed with server/transport errors; stopping "
                    f"(last: {canon} {item_id}: {tf}). Fix the server and re-run with --resume."
                ) from tf
            continue
        fstate["consecutive"] = 0
        checkpoint.append_record(rec)
        results.append(rec)
        if progress_cb is not None:
            progress_cb(idx + 1, total, rec, False)

    return results


# ---------------------------------------------------------------------------
# Statistical Summaries, Confidence Intervals & 4-Way Comparison Table
# ---------------------------------------------------------------------------

def wilson_ci_95(correct: int, total: int) -> tuple[float, float, float]:
    """95% Wilson score confidence interval in percentage points `[0.0, 100.0]`."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = max(0.0, min(1.0, correct / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return round(lo, 2), round(hi, 2), round((hi - lo) / 2.0, 2)


def continuous_ci_95(scores: list[float]) -> tuple[float, float, float]:
    """95% confidence interval for continuous `[0, 1]` rubric scores in percentage points."""
    n = len(scores)
    if n <= 0:
        return 0.0, 0.0, 0.0
    mean = sum(scores) / n
    if n == 1:
        pct = max(0.0, min(1.0, mean)) * 100.0
        return round(pct, 2), round(pct, 2), 0.0
    var = sum((x - mean) ** 2 for x in scores) / (n - 1)
    se = math.sqrt(max(0.0, var) / n)
    z = 1.959963984540054
    lo = max(0.0, mean - z * se) * 100.0
    hi = min(1.0, mean + z * se) * 100.0
    return round(lo, 2), round(hi, 2), round((hi - lo) / 2.0, 2)


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(sorted_vals[int(k)], 4)
    val = sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)
    return round(val, 4)


def aggregate_suite_records(
    track: str,
    suite: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-item graded records into exact `n/N`, 95% CI, latency & tok/s."""
    canon = canonicalize_suite_name(suite)
    spec = SUITE_SPECS[canon]
    total = len(records)
    correct = sum(1 for r in records if r.get("passed"))
    scores = [float(r.get("score", 1.0 if r.get("passed") else 0.0)) for r in records]

    if spec["score_kind"] == "continuous":
        score_pct = round((sum(scores) / total) * 100.0, 2) if total > 0 else 0.0
        ci_low, ci_high, ci_half = continuous_ci_95(scores)
    else:
        score_pct = round((correct / total) * 100.0, 2) if total > 0 else 0.0
        ci_low, ci_high, ci_half = wilson_ci_95(correct, total)

    latencies = sorted(float(r["elapsed_s"]) for r in records if isinstance(r.get("elapsed_s"), (int, float)))
    total_elapsed = sum(latencies)
    mean_latency = round(total_elapsed / len(latencies), 4) if latencies else None

    comp_tokens = [int(r["completion_tokens"]) for r in records if isinstance(r.get("completion_tokens"), (int, float))]
    prompt_tokens = [int(r["prompt_tokens"]) for r in records if isinstance(r.get("prompt_tokens"), (int, float))]
    total_comp_tokens = sum(comp_tokens)
    total_prompt_tokens = sum(prompt_tokens)

    # Aggregate throughput = total completion tokens / total generation wall time for timed items
    timed_tokens = sum(
        int(r["completion_tokens"])
        for r in records
        if isinstance(r.get("completion_tokens"), (int, float))
        and isinstance(r.get("elapsed_s"), (int, float))
        and float(r["elapsed_s"]) > 0.0
    )
    timed_secs = sum(
        float(r["elapsed_s"])
        for r in records
        if isinstance(r.get("completion_tokens"), (int, float))
        and isinstance(r.get("elapsed_s"), (int, float))
        and float(r["elapsed_s"]) > 0.0
    )
    mean_tok_per_s = round(timed_tokens / timed_secs, 2) if timed_secs > 0.0 and timed_tokens > 0 else None

    errors = sum(1 for r in records if r.get("error"))
    truncated = sum(1 for r in records if r.get("truncated_thinking"))
    modes = sorted({str(r.get("grading_mode", "exact")) for r in records if r.get("grading_mode")})

    mc_base = spec.get("model_card_baseline")
    delta_mc = round(score_pct - float(mc_base), 2) if (mc_base is not None and total > 0) else None

    return {
        "track": track,
        "suite": canon,
        "display_name": spec["display_name"],
        "score_kind": spec["score_kind"],
        "correct": correct,
        "total": total,
        "n_over_N": f"{correct}/{total}",
        "score_pct": score_pct,
        "ci95_low_pct": ci_low,
        "ci95_high_pct": ci_high,
        "ci95_half_width_pct": ci_half,
        "model_card_baseline_pct": mc_base,
        "delta_vs_model_card_pp": delta_mc,
        "mean_latency_s": mean_latency,
        "p50_latency_s": _percentile(latencies, 0.50),
        "p95_latency_s": _percentile(latencies, 0.95),
        "total_elapsed_s": round(total_elapsed, 4),
        "mean_tok_per_s": mean_tok_per_s,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_comp_tokens,
        "error_count": errors,
        "truncated_thinking_count": truncated,
        "grading_modes": modes,
    }


def build_four_way_receipt(
    *,
    suites: list[str],
    dataset_audit: dict[str, dict[str, Any]],
    track_summaries: dict[str, dict[str, dict[str, Any]]],
    run_config: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Assemble the canonical 4-way comparison receipt (strict finite JSON)."""
    canon_suites = [canonicalize_suite_name(s) for s in suites]

    # Attach delta vs Uncompacted Base when both tracks exist
    base_map = track_summaries.get("uncompacted_base") or {}
    comparison_rows: list[dict[str, Any]] = []
    for suite in canon_suites:
        spec = SUITE_SPECS[suite]
        mc_val = spec.get("model_card_baseline")
        row_obj: dict[str, Any] = {
            "suite": suite,
            "display_name": spec["display_name"],
            "category": spec["category"],
            "source": spec["source"],
            "official_model_card": {
                "score_pct": mc_val,
                "official_card_reported": bool(spec["model_card_official"]),
            },
        }
        base_suite = base_map.get(suite)
        base_pct = base_suite.get("score_pct") if (base_suite and base_suite.get("total", 0) > 0) else None
        for track in LIVE_TRACKS:
            t_suite = (track_summaries.get(track) or {}).get(suite)
            if t_suite is not None:
                t_copy = dict(t_suite)
                if track != "uncompacted_base" and base_pct is not None and t_copy.get("total", 0) > 0:
                    t_copy["delta_vs_base_pp"] = round(float(t_copy["score_pct"]) - float(base_pct), 2)
                else:
                    t_copy["delta_vs_base_pp"] = None
                row_obj[track] = t_copy
            else:
                row_obj[track] = None
        comparison_rows.append(row_obj)

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "suites": canon_suites,
        "tracks": {k: TRACK_LABELS[k] for k in TRACK_ORDER},
        "run_config": run_config,
        "model_card_metadata": MODEL_CARD_METADATA,
        "official_model_card_baselines": OFFICIAL_MODEL_CARD_BASELINES,
        "dataset_audit": dataset_audit,
        "comparison": comparison_rows,
    }


def _fmt_track_cell(summary: dict[str, Any] | None) -> str:
    if not summary or summary.get("total", 0) <= 0:
        return "\u2014"
    pct = f"{summary['score_pct']:.1f}%"
    ci = f"\u00b1{summary['ci95_half_width_pct']:.1f}%"
    frac = summary["n_over_N"]
    lat = f"{summary['mean_latency_s']:.2f}s" if summary.get("mean_latency_s") is not None else "n/a"
    tps = f"{summary['mean_tok_per_s']:.1f} tok/s" if summary.get("mean_tok_per_s") is not None else "n/a"
    proxy_tag = " [proxy]" if "offline_rubric_proxy" in (summary.get("grading_modes") or []) else ""
    return f"**{pct}** ({frac}, 95% CI {ci}, {lat}, {tps}){proxy_tag}"


def render_four_way_markdown(receipt: dict[str, Any]) -> str:
    """Render the 4-way Markdown comparison report with CI, latency, and tok/s."""
    lines: list[str] = [
        "# Official Qwen4-35B-A3B 4-Way Benchmark Comparison",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Dry Run:** `{receipt['dry_run']}`",
        f"- **Thinking Mode:** `{receipt['run_config'].get('thinking')}` "
        f"(effort=`{receipt['run_config'].get('reasoning_effort')}`, "
        f"max_tokens=`{receipt['run_config'].get('max_tokens')}`)",
        "",
        "## 4-Way Accuracy, 95% CI, Latency & Throughput Comparison",
        "",
        "| Benchmark | Official HF Model Card | Uncompacted Base | Compressed v1 (16 GiB) | Ultra-Squeeze v3 |",
        "|---|---:|---|---|---|",
    ]
    for row in receipt.get("comparison") or []:
        mc_val = row["official_model_card"]["score_pct"]
        mc_str = f"**{mc_val:.1f}%**" if mc_val is not None else "\u2014 (standalone)"
        base_str = _fmt_track_cell(row.get("uncompacted_base"))
        v1_str = _fmt_track_cell(row.get("compressed_v1"))
        v3_str = _fmt_track_cell(row.get("ultra_squeeze_v3"))
        lines.append(f"| {row['display_name']} | {mc_str} | {base_str} | {v1_str} | {v3_str} |")

    lines.extend([
        "",
        "## Retention & Performance Breakdown (vs Official Card & Uncompacted Base)",
        "",
        "| Suite | Track | Score | n/N | 95% CI | vs Card | vs Base | Mean Lat | p95 Lat | Tok/s | Errors |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in receipt.get("comparison") or []:
        for track in LIVE_TRACKS:
            s = row.get(track)
            if not s or s.get("total", 0) <= 0:
                continue
            ci_str = f"[{s['ci95_low_pct']:.1f}%, {s['ci95_high_pct']:.1f}%]"
            d_mc = f"{s['delta_vs_model_card_pp']:+.1f} pp" if s.get("delta_vs_model_card_pp") is not None else "\u2014"
            d_base = f"{s['delta_vs_base_pp']:+.1f} pp" if s.get("delta_vs_base_pp") is not None else "\u2014"
            mlat = f"{s['mean_latency_s']:.2f}s" if s.get("mean_latency_s") is not None else "\u2014"
            p95 = f"{s['p95_latency_s']:.2f}s" if s.get("p95_latency_s") is not None else "\u2014"
            tps = f"{s['mean_tok_per_s']:.1f}" if s.get("mean_tok_per_s") is not None else "\u2014"
            lines.append(
                f"| {row['suite']} | {TRACK_LABELS[track]} | {s['score_pct']:.1f}% | {s['n_over_N']} | "
                f"{ci_str} | {d_mc} | {d_base} | {mlat} | {p95} | {tps} | {s['error_count']} |"
            )

    lines.extend([
        "",
        "## Local Official Dataset Provenance Audit",
        "",
        "| Suite | Path | Encoding | Full Items | Selected | SHA-256 (prefix) |",
        "|---|---|---|---:|---:|---|",
    ])
    for suite, meta in (receipt.get("dataset_audit") or {}).items():
        lines.append(
            f"| {suite} | `{meta.get('path', '')}` | `{meta.get('encoding', '')}` | "
            f"{meta.get('full_dataset_count', 0)} | {meta.get('selected_count', 0)} | "
            f"`{str(meta.get('sha256', ''))[:16]}` |"
        )
    lines.append("")
    return "\n".join(lines)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_track_summaries_from_receipt(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load previously generated receipt JSON so tracks can be merged into a 4-way table."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in raw.get("comparison") or []:
        suite = canonicalize_suite_name(str(row["suite"]))
        for track in LIVE_TRACKS:
            val = row.get(track)
            if isinstance(val, dict) and val.get("total", 0) > 0:
                out.setdefault(track, {})[suite] = val
    return out


# ---------------------------------------------------------------------------
# Built-In CPU Self-Test (`--self-test`, Zero Network, Zero GPU)
# ---------------------------------------------------------------------------

def run_self_test(*, root: Path = Path(".")) -> dict[str, Any]:
    """Run exhaustive pure-CPU self-verification of all loaders, graders & checkpointing."""
    checks: list[dict[str, Any]] = []

    def _record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"self-test failed [{name}]: {detail}")

    # 1. Real local dataset BOM + U+2028 integrity check (if present in repo)
    expected_local = {
        "gpqa_diamond": 198,
        "healthbench_pro": 525,
        "math500": 500,
        "humaneval": 164,
        "mmlu_pro": 200,
        "ifeval": 200,
    }
    loaded_counts: dict[str, int] = {}
    for suite_name, exp_cnt in expected_local.items():
        local_p = root / SUITE_SPECS[suite_name]["local_jsonl"]
        if local_p.is_file():
            rows, meta = load_official_suite(suite_name, root=root, limit=0)
            loaded_counts[suite_name] = len(rows)
            _record(
                f"local_dataset_{suite_name}",
                len(rows) == exp_cnt,
                f"loaded={len(rows)} expected={exp_cnt} enc={meta['encoding']}",
            )

    # 2. Thinking mode & reasoning_content extraction (all 4 formats)
    ext1 = extract_response_content({"content": "\\boxed{D}", "reasoning_content": "Step 1... Step 2..."})
    _record("think_separate_field", ext1.final_content == "\\boxed{D}" and "Step 1" in ext1.reasoning_content)

    ext2 = extract_response_content({"content": "<think>Deep chain</think>\nFinal Answer: \\boxed{B}"})
    _record("think_inline_block", ext2.final_content == "Final Answer: \\boxed{B}" and ext2.reasoning_content == "Deep chain")

    ext3 = extract_response_content({"content": "Prefilled thought...\n</think>\n\\boxed{C}"})
    _record("think_orphan_close", ext3.final_content == "\\boxed{C}" and "Prefilled thought" in ext3.reasoning_content)

    ext4 = extract_response_content({"content": "<think>Cutoff mid derivation"}, finish_reason="length")
    _record("think_unclosed_truncated", ext4.truncated_thinking and ext4.final_content == "")

    # 3. GPQA-Diamond & MMLU-Pro multiple-choice extraction
    ok_mc1, let1, _ = grade_multiple_choice("Therefore the answer is \\boxed{\\text{D}}.", "D", valid_letters="ABCD")
    ok_mc2, let2, _ = grade_multiple_choice("Final Answer: **C**", "C", valid_letters="ABCD")
    ok_mc3, let3, _ = grade_multiple_choice("Option I is right.", "I", valid_letters="ABCDEFGHIJ")
    ok_mc4, _, _ = grade_multiple_choice("I am unsure.", "A", valid_letters="ABCD")
    _record("mc_graders", ok_mc1 and let1 == "D" and ok_mc2 and let2 == "C" and ok_mc3 and let3 == "I" and not ok_mc4)

    # 4. MATH-500 exact equivalence
    math_pairs = [
        ("\\boxed{\\frac{14}{3}}", "14/3", True),
        ("\\boxed{(3, \\pi/2)}", "\\left( 3, \\frac{\\pi}{2} \\right)", True),
        ("\\boxed{-q + p}", "p - q", True),
        ("\\boxed{\\sqrt{117}}", "3\\sqrt{13}", True),
        ("\\boxed{-5i + 6}", "6 - 5i", True),
        ("\\boxed{90}", "90^\\circ", True),
        ("\\boxed{5}", "x=5", True),
        ("\\boxed{14/5}", "\\frac{14}{3}", False),
    ]
    all_math_ok = True
    for pred, ref, want in math_pairs:
        got, _, _ = grade_math_equivalence(pred, ref)
        if got != want:
            all_math_ok = False
    _record("math500_equivalence", all_math_ok, f"pairs={len(math_pairs)}")

    # 5. HumanEval Windows UTF-8 safe sandbox (explicitly tests byte 0x97 + em-dash!)
    he_prompt = "def add_em(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n"
    he_code = (
        "```python\n"
        "import sys\n"
        "def add_em(a: int, b: int) -> int:\n"
        "    # em-dash \u2014 and raw 0x97 byte test\n"
        "    sys.stdout.buffer.write(b'raw-byte-\\x97-ok\\n')\n"
        "    sys.stdout.flush()\n"
        "    return a + b\n"
        "```\n"
    )
    he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    he_ok, he_reason = grade_humaneval_safe(he_prompt, he_code, he_test, "add_em", timeout_s=5.0)
    _record("humaneval_utf8_0x97_safe", he_ok, he_reason)

    # 6. IFEval strict verifier
    if_ok, if_frac, _ = grade_ifeval_strict(
        "hello *alpha* *beta* *gamma* world without comma",
        ["punctuation:no_comma", "detectable_format:number_highlighted_sections", "change_case:english_lowercase"],
        [{}, {"num_highlights": 3}, {}],
    )
    _record("ifeval_strict", if_ok and if_frac == 1.0)

    # 7. HealthBench Pro rubric formula (positive + negative + clipping)
    clipped, raw_r, earned, max_pos = compute_healthbench_rubric_score([
        {"points": 8, "criteria_met": True},
        {"points": 2, "criteria_met": False},
        {"points": -3, "criteria_met": True},
    ])
    _record("healthbench_formula", abs(clipped - 0.5) < 1e-9 and earned == 5 and max_pos == 10, f"raw={raw_r}")

    # 8. Resumable checkpoint + crash-truncated tail + 4-way comparison receipt
    with tempfile.TemporaryDirectory(prefix="qwen4_selftest_") as td:
        ckpt_path = Path(td) / "ckpt.jsonl"
        store = CheckpointStore(ckpt_path)
        calls = {"n": 0}
        dummy_rows = [
            {"question": "Q1\na) 1\nb) 2\nc) 3\nd) 4", "answer": "A"},
            {"question": "Q2\na) 1\nb) 2\nc) 3\nd) 4", "answer": "B"},
        ]

        def _fake_caller(msgs: list[dict[str, str]]) -> ChatReply:
            calls["n"] += 1
            ans = "A" if "Q1" in msgs[-1]["content"] else "B"
            return ChatReply(
                content=f"\\boxed{{{ans}}}",
                reasoning_content="Verified step by step.",
                elapsed_s=0.5,
                prompt_tokens=64,
                completion_tokens=32,
                finish_reason="stop",
            )

        run_suite_resumable(
            track="compressed_v1",
            suite="gpqa_diamond",
            rows=dummy_rows[:1],
            checkpoint=store,
            caller=_fake_caller,
            resume=True,
        )
        # Simulate crash leaving a partial JSON line at EOF
        with ckpt_path.open("a", encoding="utf-8") as fh:
            fh.write('{"track": "compressed_v1", "truncated_crash')

        store2 = CheckpointStore(ckpt_path)
        loaded_n = store2.load_existing()
        _record("checkpoint_crash_tail_recovery", loaded_n == 1 and store2.corrupt_tail_lines == 1)

        res2 = run_suite_resumable(
            track="compressed_v1",
            suite="gpqa_diamond",
            rows=dummy_rows,
            checkpoint=store2,
            caller=_fake_caller,
            resume=True,
        )
        _record("checkpoint_resume_no_rework", calls["n"] == 2 and len(res2) == 2 and all(r["passed"] for r in res2))

        agg = aggregate_suite_records("compressed_v1", "gpqa_diamond", res2)
        receipt = build_four_way_receipt(
            suites=["gpqa_diamond"],
            dataset_audit={"gpqa_diamond": {"path": "mem", "encoding": "utf-8", "full_dataset_count": 2, "selected_count": 2, "sha256": "0" * 64}},
            track_summaries={"compressed_v1": {"gpqa_diamond": agg}},
            run_config={"thinking": True, "reasoning_effort": "high", "max_tokens": 4096},
            dry_run=False,
        )
        json_str = json.dumps(receipt, allow_nan=False)
        md_str = render_four_way_markdown(receipt)
        _record(
            "four_way_receipt_and_md",
            "Official HF Model Card" in md_str
            and "Uncompacted Base" in md_str
            and "Compressed v1 (16 GiB)" in md_str
            and "Ultra-Squeeze v3" in md_str
            and "86.9%" in md_str
            and "2/2" in md_str
            and len(json_str) > 200,
        )

    return {
        "all_passed": all(c["passed"] for c in checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "local_dataset_counts": loaded_counts,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Official Qwen4-35B-A3B Full Model-Card Benchmark Runner (Resumable 4-Way Evaluator)",
    )
    p.add_argument(
        "--suites",
        default=",".join(DEFAULT_SUITES),
        help=f"Comma-separated benchmark suites to run (default: {','.join(DEFAULT_SUITES)}).",
    )
    p.add_argument("--limit", type=int, default=0, help="Max items per suite (0 = ALL items in the official dataset).")
    p.add_argument("--offset", type=int, default=0, help="Starting item offset per suite (default: 0).")
    p.add_argument("--root", type=Path, default=Path("."), help="Repository root containing `state/benchmarks/`.")

    # Resumable checkpointing
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("state/benchmarks/results/official_qwen4_checkpoint.jsonl"),
        help="Path to append-only item-by-item checkpoint JSONL.",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing checkpoint JSONL without re-running completed items (default: enabled).",
    )
    p.add_argument("--retry-errors", action="store_true", help="Re-run items that previously failed with transport errors.")

    # Thinking mode & sampling
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable official Qwen4 thinking mode via `chat_template_kwargs` (default: enabled).",
    )
    p.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "off"),
        default="high",
        help="Qwen4 `reasoning_effort` when thinking is enabled (default: high).",
    )
    p.add_argument("--max-tokens", type=int, default=0, help="Max generation tokens per item (0 = unbounded / no cap; default: 0).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 for deterministic eval).")
    p.add_argument("--top-p", type=float, default=None, help="Optional top_p sampling parameter.")
    p.add_argument("--top-k", type=int, default=None, help="Optional top_k sampling parameter.")
    p.add_argument("--presence-penalty", type=float, default=None, help="Optional presence_penalty parameter.")
    p.add_argument("--seed", type=int, default=42, help="Optional deterministic sampling seed.")
    p.add_argument(
        "--thinking-preset",
        action="store_true",
        help="Apply official Qwen4 thinking sampling preset (temp=1.0, top_p=0.95, top_k=20).",
    )
    p.add_argument("--timeout-s", type=float, default=1800.0, help="Per-request HTTP timeout in seconds (default: 1800).")
    p.add_argument("--retries", type=int, default=1, help="HTTP retry count on transient request failures.")
    p.add_argument("--humaneval-timeout-s", type=float, default=10.0, help="Subprocess timeout per HumanEval test.")
    p.add_argument("--transport-retries", type=int, default=5, help="Backoff retries on 5xx/connection errors (5, 10, 20, 40, 80 s).")
    p.add_argument("--transport-backoff-base-s", type=float, default=5.0, help="First backoff delay in seconds (doubles each retry).")
    p.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=8,
        help=f"Stop with exit code {EXIT_TOO_MANY_TRANSPORT_FAILURES} after N consecutive items fail with 5xx/transport errors (0 = never).",
    )

    # Single-track or multi-track endpoints
    p.add_argument("--track", choices=LIVE_TRACKS, default="compressed_v1", help="Track label when using `--url`.")
    p.add_argument("--url", default=None, help="OpenAI-compatible endpoint URL for `--track`.")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="Model name for `--url`.")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key for `--url`.")

    p.add_argument("--base-url", default=None, help="Endpoint URL for `Uncompacted Base`.")
    p.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B", help="Model ID for `Uncompacted Base`.")
    p.add_argument("--v1-url", default=None, help="Endpoint URL for `Compressed v1 (16 GiB)`.")
    p.add_argument("--v1-model", default="qwen4-e8-v1", help="Model ID for `Compressed v1 (16 GiB)`.")
    p.add_argument("--v3-url", default=None, help="Endpoint URL for `Ultra-Squeeze v3`.")
    p.add_argument("--v3-model", default="qwen4-ultra-squeeze-v3", help="Model ID for `Ultra-Squeeze v3`.")

    # Optional HealthBench LLM-as-a-Judge endpoint
    p.add_argument("--judge-url", default=None, help="Optional OpenAI-compatible LLM judge URL for HealthBench Pro.")
    p.add_argument("--judge-model", default="gpt-5.4", help="Judge model name for HealthBench Pro.")
    p.add_argument("--judge-api-key", default=None, help="Optional Bearer API key for `--judge-url`.")

    # Receipt merge & outputs
    p.add_argument(
        "--merge-receipts",
        nargs="*",
        type=Path,
        default=[],
        help="Optional prior receipt JSON paths to merge into the 4-way comparison table.",
    )
    p.add_argument("--output-json", type=Path, default=None, help="Write unified 4-way JSON receipt to this path.")
    p.add_argument("--output-md", type=Path, default=None, help="Write unified 4-way Markdown table to this path.")

    # Modes
    p.add_argument("--dry-run", action="store_true", help="Validate real local datasets & print 4-way skeleton (zero network).")
    p.add_argument("--self-test", action="store_true", help="Run built-in CPU self-tests (zero network, zero GPU).")
    p.add_argument("--health-check", action="store_true", help="Probe configured endpoints' `/health` and `/v1/models`.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-item progress output.")
    return p


def _resolve_track_endpoints(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    endpoints: dict[str, dict[str, Any]] = {}
    if args.url:
        endpoints[args.track] = {"url": args.url, "model": args.model, "api_key": args.api_key}
    if args.base_url:
        endpoints["uncompacted_base"] = {"url": args.base_url, "model": args.base_model, "api_key": args.api_key}
    if args.v1_url:
        endpoints["compressed_v1"] = {"url": args.v1_url, "model": args.v1_model, "api_key": args.api_key}
    if args.v3_url:
        endpoints["ultra_squeeze_v3"] = {"url": args.v3_url, "model": args.v3_model, "api_key": args.api_key}
    return endpoints


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        report = run_self_test(root=args.root)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["all_passed"] else 1

    suites = [canonicalize_suite_name(s) for s in args.suites.split(",") if s.strip()]
    if not suites:
        parser.error("At least one benchmark suite must be specified via --suites.")

    temperature = args.temperature
    top_p = args.top_p
    top_k = args.top_k
    if args.thinking_preset:
        preset = MODEL_CARD_METADATA["recommended_sampling_thinking"]
        temperature = preset["temperature"]
        top_p = preset["top_p"] if top_p is None else top_p
        top_k = preset["top_k"] if top_k is None else top_k

    reasoning_effort = args.reasoning_effort if args.thinking else "off"
    endpoints = _resolve_track_endpoints(args)

    if args.health_check:
        if not endpoints:
            parser.error("--health-check requires at least one endpoint (--url / --base-url / --v1-url / --v3-url).")
        probes = {t: probe_endpoint_health(cfg["url"]) for t, cfg in endpoints.items()}
        print(json.dumps({"health": probes}, indent=2, allow_nan=False))
        return 0 if all(p.get("alive") for p in probes.values()) else 1

    # Load and audit all requested real local official datasets
    loaded_suites: dict[str, list[dict[str, Any]]] = {}
    dataset_audit: dict[str, dict[str, Any]] = {}
    for suite in suites:
        rows, meta = load_official_suite(suite, root=args.root, limit=args.limit, offset=args.offset)
        loaded_suites[suite] = rows
        dataset_audit[suite] = meta

    # Load any merged prior receipts
    track_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for rec_path in args.merge_receipts:
        merged = load_track_summaries_from_receipt(rec_path)
        for t_name, s_map in merged.items():
            track_summaries.setdefault(t_name, {}).update(s_map)

    run_config: dict[str, Any] = {
        "thinking": bool(args.thinking),
        "reasoning_effort": reasoning_effort,
        "max_tokens": int(args.max_tokens),
        "temperature": float(temperature),
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "limit": int(args.limit),
        "offset": int(args.offset),
        "resume": bool(args.resume),
        "checkpoint": args.checkpoint.as_posix(),
        "judge_configured": bool(args.judge_url),
        "endpoints": {t: {"url": normalize_chat_url(c["url"]), "model": c["model"]} for t, c in endpoints.items()},
    }

    if args.dry_run:
        receipt = build_four_way_receipt(
            suites=suites,
            dataset_audit=dataset_audit,
            track_summaries=track_summaries,
            run_config=run_config,
            dry_run=True,
        )
        md = render_four_way_markdown(receipt)
        if args.output_json:
            write_text_atomic(args.output_json, json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        if args.output_md:
            write_text_atomic(args.output_md, md)
        print(md)
        return 0

    # Live execution or checkpoint-only aggregation
    store = CheckpointStore(args.checkpoint)
    if args.resume:
        store.load_existing()

    judge_caller: Callable[[list[dict[str, str]]], ChatReply] | None = None
    if args.judge_url:
        def _judge_call(msgs: list[dict[str, str]]) -> ChatReply:
            return call_openai_chat(
                args.judge_url,
                args.judge_model,
                msgs,
                thinking=False,
                reasoning_effort="off",
                max_tokens=512,
                temperature=0.0,
                api_key=args.judge_api_key,
                timeout_s=args.timeout_s,
                retries=args.retries,
            )
        judge_caller = _judge_call

    if not endpoints and not track_summaries and not store.records_by_key:
        parser.error("Provide at least one endpoint (--url / --base-url / --v1-url / --v3-url), --merge-receipts, or --dry-run.")

    failure_state: dict[str, Any] = {"consecutive": 0, "skipped": []}
    for track, ep in endpoints.items():
        def _make_caller(ep_url: str, ep_model: str, ep_key: str | None) -> Callable[[list[dict[str, str]]], ChatReply]:
            def _call(msgs: list[dict[str, str]]) -> ChatReply:
                return call_openai_chat_resilient(
                    ep_url,
                    ep_model,
                    msgs,
                    thinking=bool(args.thinking),
                    reasoning_effort=reasoning_effort,
                    max_tokens=int(args.max_tokens),
                    temperature=float(temperature),
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=args.presence_penalty,
                    seed=args.seed,
                    api_key=ep_key,
                    timeout_s=float(args.timeout_s),
                    retries=int(args.retries),
                    transport_retries=int(args.transport_retries),
                    backoff_base_s=float(args.transport_backoff_base_s),
                )
            return _call

        caller = _make_caller(ep["url"], ep["model"], ep.get("api_key"))
        cfg_snap = {
            "thinking": bool(args.thinking),
            "reasoning_effort": reasoning_effort,
            "max_tokens": int(args.max_tokens),
            "model": ep["model"],
        }
        for suite in suites:
            def _progress(done: int, tot: int, rec: dict[str, Any], cached: bool) -> None:
                if args.quiet:
                    return
                tag = "CACHED" if cached else ("PASS" if rec["passed"] else "FAIL")
                sys.stderr.write(
                    f"[{TRACK_LABELS[track]} | {suite}] {done}/{tot} {rec['item_id']} -> "
                    f"{tag} (score={rec['score']:.2f}, lat={rec['elapsed_s']:.2f}s, reason={rec['reason']})\n"
                )
                sys.stderr.flush()

            try:
                records = run_suite_resumable(
                    track=track,
                    suite=suite,
                    rows=loaded_suites[suite],
                    checkpoint=store,
                    caller=caller,
                    resume=bool(args.resume),
                    retry_errors=bool(args.retry_errors),
                    item_offset=int(args.offset),
                    judge_caller=judge_caller if suite == "healthbench_pro" else None,
                    humaneval_timeout_s=float(args.humaneval_timeout_s),
                    config_snapshot=cfg_snap,
                    progress_cb=_progress,
                    max_consecutive_failures=int(args.max_consecutive_failures),
                    failure_state=failure_state,
                )
            except TooManyConsecutiveFailures as exc_stop:
                sys.stderr.write(f"[runner][FATAL] {exc_stop}\n")
                sys.stderr.flush()
                return EXIT_TOO_MANY_TRANSPORT_FAILURES
            track_summaries.setdefault(track, {})[suite] = aggregate_suite_records(track, suite, records)

    # Also aggregate any tracks present in checkpoint that weren't actively run in this call
    for track in LIVE_TRACKS:
        for suite in suites:
            if suite not in (track_summaries.get(track) or {}):
                recs = store.records_for(track, suite)
                if recs:
                    track_summaries.setdefault(track, {})[suite] = aggregate_suite_records(track, suite, recs)

    receipt = build_four_way_receipt(
        suites=suites,
        dataset_audit=dataset_audit,
        track_summaries=track_summaries,
        run_config=run_config,
        dry_run=False,
    )
    md = render_four_way_markdown(receipt)
    if args.output_json:
        write_text_atomic(args.output_json, json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if args.output_md:
        write_text_atomic(args.output_md, md)
    print(md)
    if failure_state["skipped"]:
        sys.stderr.write(
            f"[runner][INCOMPLETE] {len(failure_state['skipped'])} item(s) hit server/transport errors and were left "
            f"unrecorded (re-run with --resume): {failure_state['skipped'][:20]}\n"
        )
        sys.stderr.flush()
        return EXIT_INCOMPLETE_UNRECORDED_ITEMS
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
