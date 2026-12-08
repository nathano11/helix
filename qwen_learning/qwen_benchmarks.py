"""Official Qwen4-35B-A3B Benchmark Registry, Standalone Graders, and Comparison Scoreboard.

Keeps Track A (Standalone Weights-Only, ZERO external tools) strictly separate
from Track B (Agentic / Tool-Augmented Systems such as DeepSWE, SWE-bench
Verified, Terminal-Bench 4.1, and NL2Repo).
"""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any

# Official Qwen4-35B-A3B & Qwen3.5-35B-A3B published baselines (2026-12 model cards)
OFFICIAL_QWEN_BASELINES: dict[str, dict[str, Any]] = {
    "deepswe_v1.1": {
        "name": "DeepSWE v1.1",
        "track": "agentic_harness",
        "availability": "public_repo",
        "source": "https://github.com/datacurve-ai/deep-swe",
        "local_path": "state/benchmarks/deep-swe",
        "metric": "pass_rate_pct",
        "qwen4_35b_a3b": 61.8,
        "qwen35_35b_a3b": None,
        "notes": "Official Qwen4 model card coding-agent benchmark (Pier + mini-swe-agent + Docker).",
    },
    "swe_bench_verified": {
        "name": "SWE-bench Verified (500)",
        "track": "agentic_harness",
        "availability": "public_hf",
        "source": "princeton-nlp/SWE-bench_Verified",
        "local_path": "state/benchmarks/hf/swe_bench_verified.jsonl",
        "metric": "resolved_pct",
        "qwen4_35b_a3b": 73.4,
        "qwen35_35b_a3b": 69.2,
        "notes": "500 verified Python GitHub issues evaluated in Docker sandboxes.",
    },
    "terminal_bench_4.1": {
        "name": "Terminal-Bench 4.1",
        "track": "agentic_harness",
        "availability": "public_repo",
        "source": "https://github.com/harbor-framework/terminal-bench (v4.1.0)",
        "local_path": "state/benchmarks/terminal-bench",
        "metric": "pass_rate_pct",
        "qwen4_35b_a3b": 21.2,
        "qwen35_35b_a3b": None,
        "notes": "Attributed to Artificial Analysis on Qwen4 card; Harbor Terminus-2 + Docker.",
    },
    "nl2repo": {
        "name": "NL2Repo-Bench",
        "track": "agentic_harness",
        "availability": "public_repo",
        "source": "https://github.com/multimodal-art-projection/NL2RepoBench",
        "local_path": "state/benchmarks/NL2RepoBench",
        "metric": "pytest_pass_pct",
        "qwen4_35b_a3b": 51.7,
        "qwen35_35b_a3b": None,
        "notes": "Long-horizon 0-to-1 Python repository generation from natural-language spec.",
    },
    "gpqa_diamond": {
        "name": "GPQA Diamond (198)",
        "track": "standalone_zero_tool",
        "availability": "gated_hf",
        "source": "Idavidrein/gpqa (requires HF terms acceptance + HF_TOKEN)",
        "local_path": "state/benchmarks/hf/gpqa_diamond.jsonl",
        "metric": "accuracy_pct",
        "qwen4_35b_a3b": 86.9,
        "qwen35_35b_a3b": 84.2,
        "notes": "Graduate-level physics/chemistry/biology reasoning; zero external tools.",
    },
    "mmlu_pro": {
        "name": "MMLU-Pro (10-choice)",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "TIGER-Lab/MMLU-Pro",
        "local_path": "state/benchmarks/hf/mmlu_pro.jsonl",
        "metric": "accuracy_pct",
        "qwen4_35b_a3b": 87.0,
        "qwen35_35b_a3b": 85.3,
        "notes": "Broad multi-discipline knowledge (Qwen4 reported ~84.6-89.4% across eval configs).",
    },
    "aime24": {
        "name": "AIME 2024 (30)",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "HuggingFaceH4/aime_2024",
        "local_path": "state/benchmarks/hf/aime24.jsonl",
        "metric": "accuracy_pct",
        "qwen4_35b_a3b": 95.4,
        "qwen35_35b_a3b": 91.3,
        "notes": "30 AIME integer-answer problems (Qwen4 reported 95.4-96.9% across AIME 25/26).",
    },
    "math500": {
        "name": "MATH-500",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "HuggingFaceH4/MATH-500",
        "local_path": "state/benchmarks/hf/math500.jsonl",
        "metric": "accuracy_pct",
        "qwen4_35b_a3b": None,
        "qwen35_35b_a3b": None,
        "notes": "500 Hendrycks MATH problems; gold-standard standalone quantization sensitivity probe.",
    },
    "gsm8k": {
        "name": "GSM8K",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "openai/gsm8k",
        "local_path": "state/benchmarks/hf/gsm8k.jsonl",
        "metric": "accuracy_pct",
        "qwen4_35b_a3b": None,
        "qwen35_35b_a3b": None,
        "notes": "Grade-school arithmetic reasoning; fast standalone regression gate.",
    },
    "humaneval": {
        "name": "HumanEval (164)",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "openai/openai_humaneval",
        "local_path": "state/benchmarks/hf/humaneval.jsonl",
        "metric": "pass_at_1_pct",
        "qwen4_35b_a3b": None,
        "qwen35_35b_a3b": None,
        "notes": "164 standalone Python synthesis tasks with executable unit tests.",
    },
    "ifeval": {
        "name": "IFEval",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "google/IFEval",
        "local_path": "state/benchmarks/hf/ifeval.jsonl",
        "metric": "strict_prompt_pct",
        "qwen4_35b_a3b": None,
        "qwen35_35b_a3b": 91.9,
        "notes": "Verifiable instruction-following constraints (detects quantization formatting drift!).",
    },
    "livecodebench": {
        "name": "LiveCodeBench v6",
        "track": "standalone_zero_tool",
        "availability": "public_hf",
        "source": "livecodebench/code_generation_lite",
        "local_path": "state/benchmarks/hf/livecodebench.jsonl",
        "metric": "pass_at_1_pct",
        "qwen4_35b_a3b": 75.2,
        "qwen35_35b_a3b": 74.6,
        "notes": "Contamination-free competitive programming (Qwen4 ~75.2-88.2% across loop depths).",
    },
    "bfcl": {
        "name": "BFCL v4 (Function Calling)",
        "track": "agentic_harness",
        "availability": "public_repo",
        "source": "https://github.com/ShishirPatil/gorilla",
        "local_path": "state/benchmarks/bfcl",
        "metric": "overall_pct",
        "qwen4_35b_a3b": 84.0,
        "qwen35_35b_a3b": 72.9,
        "notes": "Berkeley Function Calling Leaderboard (single/multi-turn tool accuracy).",
    },
    "work360": {
        "name": "Work360",
        "track": "agentic_harness",
        "availability": "private_inhouse",
        "source": "Qwen internal (no public tasks/grader as of 2026-12)",
        "local_path": None,
        "metric": "score_pct",
        "qwen4_35b_a3b": 42.9,
        "qwen35_35b_a3b": None,
        "notes": "Not publicly downloadable; listed for complete Qwen4 model-card reference.",
    },
    "frontiercode_aa_2.0": {
        "name": "FrontierCode-AA 2.0",
        "track": "agentic_harness",
        "availability": "private_third_party",
        "source": "Artificial Analysis private suite",
        "local_path": None,
        "metric": "pass_rate_pct",
        "qwen4_35b_a3b": 16.1,
        "qwen35_35b_a3b": None,
        "notes": "Third-party Artificial Analysis benchmark; submit endpoint for official eval.",
    },
    "apex_agents_v1.1": {
        "name": "APEX Agents v1.1",
        "track": "agentic_harness",
        "availability": "private_third_party",
        "source": "Mercor leaderboard",
        "local_path": None,
        "metric": "score_pct",
        "qwen4_35b_a3b": 59.0,
        "qwen35_35b_a3b": None,
        "notes": "Mercor professional agent leaderboard.",
    },
    "automationbench_aa": {
        "name": "AutomationBench-AA",
        "track": "agentic_harness",
        "availability": "private_third_party",
        "source": "Artificial Analysis private suite",
        "local_path": None,
        "metric": "score_pct",
        "qwen4_35b_a3b": 57.9,
        "qwen35_35b_a3b": None,
        "notes": "Artificial Analysis task automation suite.",
    },
}


# ---------------------------------------------------------------------------
# Exact Standalone Answer Extractors & Graders (ZERO external solver cheating)
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} expression with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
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
    return "".join(out).strip() if depth == 0 else None


def normalize_math_answer(raw: str) -> str:
    s = raw.strip()
    s = s.replace("$", "").replace(",", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\%", "%")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Handle shorthand \frac12 and nested \frac{\frac{1}{2}}{3} cleanly until fixed point
    s = re.sub(r"\\(?:d|t)?frac([0-9a-zA-Z])([0-9a-zA-Z])", r"(\1)/(\2)", s)
    for _ in range(8):
        nxt = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if nxt == s:
            break
        s = nxt
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _parse_exact_rational(expr: str) -> Fraction | None:
    """Safely parse exact integers, decimals, and nested rational arithmetic (`((1)/(2))/(3)`) without eval()."""
    s = expr.strip()
    if not s or len(s) > 128:
        return None
    if not re.fullmatch(r"[0-9+\-*/().\s]+", s):
        return None
    # Preserve exact decimal literals by parsing flat scalars directly first
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except Exception:
            return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node: ast.AST, depth: int = 0) -> Fraction | None:
        if depth > 16:
            return None
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval_node(node.operand, depth + 1)
            if v is None:
                return None
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            lv = _eval_node(node.left, depth + 1)
            rv = _eval_node(node.right, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if rv == 0:
                return None
            return lv / rv
        return None

    try:
        return _eval_node(tree)
    except Exception:
        return None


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


def grade_gsm8k(prediction: str, reference_answer: str) -> bool:
    pred = extract_gsm8k_number(prediction)
    ref = extract_gsm8k_number(reference_answer)
    if pred is None or ref is None:
        return False
    p_rat = _parse_exact_rational(pred)
    r_rat = _parse_exact_rational(ref)
    if p_rat is not None and r_rat is not None:
        return p_rat == r_rat
    try:
        return abs(float(pred) - float(ref)) < 1e-6
    except (ValueError, OverflowError):
        return pred == ref


def grade_math_boxed(prediction: str, reference: str) -> bool:
    pred = extract_boxed(prediction)
    if pred is None:
        pred = extract_gsm8k_number(prediction) or (prediction.strip().splitlines()[-1] if prediction.strip() else "")
    p_norm = normalize_math_answer(pred)
    r_norm = normalize_math_answer(reference)
    if not p_norm or not r_norm:
        return False
    if p_norm == r_norm:
        return True
    p_rat = _parse_exact_rational(p_norm)
    r_rat = _parse_exact_rational(r_norm)
    if p_rat is not None and r_rat is not None:
        return p_rat == r_rat
    try:
        return abs(float(p_norm) - float(r_norm)) < 1e-6
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Complete 24-Constraint Official IFEval Strict Verifier (Stdlib-Only!)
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
    return actual >= target  # "at least"


def _ifeval_script_match(text: str, lang: str) -> bool:
    """Lightweight Unicode script + stopword verifier for language:response_language."""
    code = (lang or "").strip().lower()
    ranges: dict[str, tuple[int, int]] = {
        "kn": (0x0C80, 0x0CFF),  # Kannada
        "hi": (0x0900, 0x097F),  # Devanagari / Hindi
        "mr": (0x0900, 0x097F),  # Marathi
        "ne": (0x0900, 0x097F),  # Nepali
        "bn": (0x0980, 0x09FF),  # Bengali
        "pa": (0x0A00, 0x0A7F),  # Gurmukhi / Punjabi
        "gu": (0x0A80, 0x0AFF),  # Gujarati
        "ta": (0x0B80, 0x0BFF),  # Tamil
        "te": (0x0C00, 0x0C7F),  # Telugu
        "ml": (0x0D00, 0x0D7F),  # Malayalam
        "th": (0x0E00, 0x0E7F),  # Thai
        "ru": (0x0400, 0x04FF),  # Cyrillic / Russian
        "bg": (0x0400, 0x04FF),  # Bulgarian
        "uk": (0x0400, 0x04FF),  # Ukrainian
        "ar": (0x0600, 0x06FF),  # Arabic
        "fa": (0x0600, 0x06FF),  # Persian
        "ur": (0x0600, 0x06FF),  # Urdu
        "he": (0x0590, 0x05FF),  # Hebrew
        "el": (0x0370, 0x03FF),  # Greek
        "ko": (0xAC00, 0xD7AF),  # Korean Hangul
        "ja": (0x3040, 0x30FF),  # Japanese Hiragana/Katakana
        "zh": (0x4E00, 0x9FFF),  # CJK Unified
    }
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if code == "ja":
        # Japanese mixes Kanji (0x4E00-0x9FFF) with Hiragana/Katakana (0x3040-0x30FF)
        kana = sum(1 for ch in letters if 0x3040 <= ord(ch) <= 0x30FF)
        ja_chars = sum(1 for ch in letters if (0x3040 <= ord(ch) <= 0x30FF) or (0x4E00 <= ord(ch) <= 0x9FFF))
        return kana >= 1 and (ja_chars / len(letters)) >= 0.45
    if code in ranges:
        lo, hi = ranges[code]
        hits = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        return (hits / len(letters)) >= 0.45
    # Latin-script language heuristic via common function words
    words = set(re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower()))
    latin_markers: dict[str, set[str]] = {
        "en": {"the", "and", "is", "to", "of", "in", "that", "for", "with"},
        "es": {"el", "la", "de", "que", "y", "en", "los", "las", "para", "con"},
        "fr": {"le", "la", "de", "et", "les", "des", "est", "pour", "dans", "que"},
        "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "für"},
        "it": {"il", "la", "di", "che", "e", "per", "con", "una", "del", "non"},
        "pt": {"o", "a", "de", "que", "e", "do", "da", "em", "para", "com"},
        "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "au", "za"},
    }
    if code in latin_markers:
        return len(words & latin_markers[code]) >= 2
    return True


def _verify_single_ifeval_instruction(response: str, instruction_id: str, kw: dict[str, Any]) -> bool:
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
        # *highlighted* or **highlighted**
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
        cap_words = [w for w in words if w.isupper() and len(w) >= 1]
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
        return _check_relation(cnt, int(kw.get("let_frequency", 1)), str(kw.get("let_relation", "at least")))

    if instruction_id == "combination:repeat_prompt":
        p_rep = str(kw.get("prompt_to_repeat", "")).strip()
        return bool(p_rep and text.strip().lower().startswith(p_rep.lower()))

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip()
        s = text.strip().rstrip('"').strip()
        return bool(phrase and s.lower().endswith(phrase.lower()))

    if instruction_id == "detectable_format:constrained_response":
        return any(p in text for p in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if instruction_id == "language:response_language":
        return _ifeval_script_match(text, str(kw.get("language", "")))

    return False


def grade_ifeval(
    response: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    """Official Google IFEval strict prompt-level & instruction-level verifier across all 25 families."""
    checks: list[dict[str, Any]] = []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        passed = _verify_single_ifeval_instruction(response, str(iid), kw if isinstance(kw, dict) else {})
        checks.append({"instruction_id": str(iid), "passed": bool(passed)})
    all_passed = bool(checks) and all(c["passed"] for c in checks)
    return all_passed, checks


def grade_mmlu_pro(prediction: str, correct_letter: str) -> bool:
    target = correct_letter.strip().upper()
    if not target:
        return False
    # Check explicit "\boxed{X}", "\boxed{\text{X}}", "\boxed{Answer: X}", "Answer: X", or standalone letter A-J
    boxed = extract_boxed(prediction)
    if boxed:
        b_clean = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed).strip()
        mb = re.fullmatch(r"(?:(?:final\s+)?answer\s*(?:is|:)\s*)?\(?([A-J])\)?\.?", b_clean, flags=re.IGNORECASE)
        if mb:
            return mb.group(1).upper() == target
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?\b",
        r"\boption\s*\(?([A-J])\)?\b",
        r"\(([A-J])\)\s*\.?\s*$",
        r"\b([A-J])\b\s*\.?\s*$",
    ):
        matches = re.findall(pat, prediction, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper() == target
    return False


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def grade_humaneval(prompt: str, completion: str, test_code: str, entry_point: str,
                    *, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Execute HumanEval solution + official unit tests in an isolated subprocess."""
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        # Preserve ALL prompt helper functions/imports; `code`'s def cleanly overrides the prompt stub!
        program = prompt + "\n\n" + code + "\n\n" + test_code + f"\ncheck({entry_point})\n"
    else:
        # Model emitted function body continuation
        program = prompt + code + "\n\n" + test_code + f"\ncheck({entry_point})\n"

    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "eval_solution.py"
        script.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=td,
            )
            if proc.returncode == 0:
                return True, "passed"
            return False, (proc.stderr or proc.stdout).strip().splitlines()[-1][:160] if (proc.stderr or proc.stdout).strip() else f"exit={proc.returncode}"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"


def call_openai_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None = None,
    system: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> tuple[str, float]:
    """Call an OpenAI-compatible /v1/chat/completions endpoint (Spark HELIX / vLLM / llama.cpp)."""
    base_clean = base_url.rstrip("/")
    url = base_clean + ("/chat/completions" if base_clean.endswith("/v1") else "/v1/chat/completions")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    text = data["choices"][0]["message"].get("content") or ""
    return text, elapsed


def inventory_local_benchmarks(root: str | Path = ".") -> dict[str, Any]:
    """Audit which official Qwen4 benchmarks are downloaded locally vs gated/private."""
    base = Path(root)
    rows = []
    for key, spec in OFFICIAL_QWEN_BASELINES.items():
        lp = spec.get("local_path")
        present = False
        count = 0
        if lp:
            p = base / lp
            if p.is_file():
                present = True
                count = sum(1 for line in p.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
            elif p.is_dir():
                present = True
                tasks_dir = p / "tasks"
                if tasks_dir.is_dir():
                    count = sum(1 for x in tasks_dir.iterdir() if x.is_dir())
                else:
                    count = sum(1 for _ in p.iterdir())
        rows.append({
            "key": key,
            "name": spec["name"],
            "track": spec["track"],
            "availability": spec["availability"],
            "downloaded": present,
            "local_items": count,
            "local_path": lp,
            "qwen4_35b_a3b": spec["qwen4_35b_a3b"],
            "qwen35_35b_a3b": spec["qwen35_35b_a3b"],
        })
    return {
        "total_benchmarks": len(rows),
        "downloaded_count": sum(1 for r in rows if r["downloaded"]),
        "benchmarks": rows,
    }


def render_comparison_markdown(
    model_label: str,
    measured_scores: dict[str, dict[str, Any]],
    *,
    root: str | Path = ".",
) -> str:
    """Render a side-by-side scoreboard comparing your model against official Qwen4-35B-A3B."""
    inv = inventory_local_benchmarks(root)
    lines = [
        f"# Benchmark Comparison: `{model_label}` vs Official `Qwen4-35B-A3B`",
        "",
        "| Benchmark | Track | Local Data | Stock Qwen3.5-35B | Official Qwen4-35B | Your Model | Delta vs Qwen4 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in inv["benchmarks"]:
        key = row["key"]
        q35 = f"{row['qwen35_35b_a3b']:.1f}%" if isinstance(row["qwen35_35b_a3b"], (int, float)) else "—"
        q4 = f"{row['qwen4_35b_a3b']:.1f}%" if isinstance(row["qwen4_35b_a3b"], (int, float)) else "—"
        loc = f"{row['local_items']} items" if row["downloaded"] else row["availability"]
        mine = measured_scores.get(key)
        if mine is not None and isinstance(mine.get("score_pct"), (int, float)):
            my_s = f"**{mine['score_pct']:.1f}%** ({mine.get('passed')}/{mine.get('total')})"
            if isinstance(row["qwen4_35b_a3b"], (int, float)):
                delta = f"{mine['score_pct'] - row['qwen4_35b_a3b']:+.1f} pp"
            else:
                delta = "—"
        else:
            my_s = "not yet run"
            delta = "—"
        track_lbl = "Standalone (0-tool)" if row["track"] == "standalone_zero_tool" else "Agentic / Harness"
        lines.append(f"| {row['name']} | {track_lbl} | {loc} | {q35} | {q4} | {my_s} | {delta} |")
    return "\n".join(lines) + "\n"


def render_dual_track_comparison_markdown(
    base_scores: dict[str, dict[str, Any]],
    ultimate_standalone_scores: dict[str, dict[str, Any]],
    harness_scores: dict[str, dict[str, Any]] | None = None,
    *,
    model_label: str = "Qwen4-35B-A3B-HELIX-Ultimate",
    root: str | Path = ".",
) -> str:
    """Zero-cheating Dual-Track Scoreboard separating Track 1 (0-tool) from Track 2 (Omni Harness)."""
    inv = inventory_local_benchmarks(root)
    harness_scores = harness_scores or {}
    lines = [
        f"# Dual-Track Benchmark Scoreboard: `{model_label}`",
        "",
        "> **Zero-Cheating Separation Policy**: Track 1 compares **pure standalone weights (0 tools)** "
        "before vs. after training. Track 2 evaluates the **full HELIX Omni Harness + Arms + 64 KB Surgeons** separately.",
        "",
        "| Benchmark | Track | Official Qwen4 | Track 1: Local Base (0-tool) | Track 1: Ultimate (0-tool) | Track 1 Delta | Track 2: Full Omni Harness |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    def _fmt(entry: dict[str, Any] | None) -> str:
        if not entry or not isinstance(entry.get("score_pct"), (int, float)):
            return "—"
        return f"**{entry['score_pct']:.1f}%** ({entry.get('passed')}/{entry.get('total')})"

    for row in inv["benchmarks"]:
        k = row["key"]
        q4 = f"{row['qwen4_35b_a3b']:.1f}%" if isinstance(row["qwen4_35b_a3b"], (int, float)) else "—"
        b_s = base_scores.get(k)
        u_s = ultimate_standalone_scores.get(k)
        h_s = harness_scores.get(k)
        if b_s and u_s and isinstance(b_s.get("score_pct"), (int, float)) and isinstance(u_s.get("score_pct"), (int, float)):
            dlt = f"{u_s['score_pct'] - b_s['score_pct']:+.1f} pp"
        else:
            dlt = "—"
        t_lbl = "Track 1 (0-tool)" if row["track"] == "standalone_zero_tool" else "Track 2 (Agentic)"
        lines.append(f"| {row['name']} | {t_lbl} | {q4} | {_fmt(b_s)} | {_fmt(u_s)} | {dlt} | {_fmt(h_s)} |")
    return "\n".join(lines) + "\n"
