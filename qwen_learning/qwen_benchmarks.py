"""Official Qwen4-35B-A3B Benchmark Registry, Standalone Graders, and Comparison Scoreboard.

Keeps Track A (Standalone Weights-Only, ZERO external tools) strictly separate
from Track B (Agentic / Tool-Augmented Systems such as DeepSWE, SWE-bench
Verified, Terminal-Bench 4.1, and NL2Repo).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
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
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def extract_gsm8k_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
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
    try:
        return abs(float(pred) - float(ref)) < 1e-6
    except ValueError:
        return pred == ref


def grade_math_boxed(prediction: str, reference: str) -> bool:
    pred = extract_boxed(prediction)
    if pred is None:
        pred = extract_gsm8k_number(prediction) or prediction.strip().splitlines()[-1] if prediction.strip() else ""
    p_norm = normalize_math_answer(pred)
    r_norm = normalize_math_answer(reference)
    if not p_norm or not r_norm:
        return False
    if p_norm == r_norm:
        return True
    try:
        return abs(float(p_norm) - float(r_norm)) < 1e-6
    except ValueError:
        return False


def grade_mmlu_pro(prediction: str, correct_letter: str) -> bool:
    target = correct_letter.strip().upper()
    if not target:
        return False
    # Check explicit "Answer: X", "\boxed{X}", "(X)", or standalone trailing letter A-J
    boxed = extract_boxed(prediction)
    if boxed and boxed.strip().upper()[:1] in "ABCDEFGHIJ":
        return boxed.strip().upper()[:1] == target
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
        # Model emitted full function definition (include imports from prompt)
        header_lines = [l for l in prompt.splitlines() if l.startswith(("from ", "import "))]
        program = "\n".join(header_lines) + "\n\n" + code + "\n\n" + test_code + f"\ncheck({entry_point})\n"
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
    url = base_url.rstrip("/") + "/chat/completions"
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
