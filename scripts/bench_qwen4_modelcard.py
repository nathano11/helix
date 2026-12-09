#!/usr/bin/env python3
"""Official Qwen4-35B-A3B Model-Card Benchmark Harness & Head-to-Head Evaluator.

Compares raw Qwen4-35B-A3B (`http://192.168.68.63:8000/v1/chat/completions`) and
HELIX Harness / Omni (`http://192.168.68.63:18080/v1/chat/completions`) against
the exact published Qwen4-35B-A3B model-card baselines.

Official Model-Card Source:
  - Hugging Face: https://huggingface.co/Qwen/Qwen4-35B-A3B
  - Local Spark README: /home/nollspark/models/Qwen4-35B-A3B-HF/README.md
  - Official Score Chart: https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png

Examples:
  # Dry-run validation + print official model-card table (zero network, zero GPU)
  python scripts/bench_qwen4_modelcard.py --dry-run

  # Run built-in grader & harness self-tests locally on CPU
  python scripts/bench_qwen4_modelcard.py --self-test

  # Check whether Spark :8000 (raw Qwen4) and :18080 (HELIX) are live
  python scripts/bench_qwen4_modelcard.py --health-check

  # Live head-to-head benchmark (10 items/suite) against both endpoints
  python scripts/bench_qwen4_modelcard.py --mode both --limit 10

  # Live benchmark against raw Qwen4 only
  python scripts/bench_qwen4_modelcard.py --mode raw --limit 10
"""
from __future__ import annotations

import argparse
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
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Official Qwen4-35B-A3B Model-Card Baseline Table
# Directly transcribed from Qwen/Qwen4-35B-A3B README.md + score.png (Dec 2026)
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
    {
        "key": "deepswe_v1.1",
        "name": "DeepSWE v1.1",
        "category": "Software Engineering",
        "unit": "%",
        "qwen4_35b_a3b": 61.8,
        "qwen38_flash_next": 58.7,
        "qwen38_27b": 42.2,
        "inkling2_mini": 48.2,
        "source": "Qwen4 Model Card (score.png)",
        "eval_track": "agentic_docker",
        "local_suite": None,
    },
    {
        "key": "terminal_bench_4.1",
        "name": "Terminal Bench 4.1",
        "category": "Terminal Agent",
        "unit": "%",
        "qwen4_35b_a3b": 21.2,
        "qwen38_flash_next": 24.2,
        "qwen38_27b": 5.6,
        "inkling2_mini": 5.6,
        "source": "Artificial Analysis (cited on Qwen4 Model Card)",
        "eval_track": "agentic_docker",
        "local_suite": None,
    },
    {
        "key": "frontiercode_aa_2.0",
        "name": "FrontierCode-AA 2.0",
        "category": "Software Engineering",
        "unit": "%",
        "qwen4_35b_a3b": 16.1,
        "qwen38_flash_next": 27.1,
        "qwen38_27b": 14.9,
        "inkling2_mini": 15.1,
        "source": "Artificial Analysis (cited on Qwen4 Model Card)",
        "eval_track": "private_third_party",
        "local_suite": None,
    },
    {
        "key": "nl2repo",
        "name": "NL2Repo",
        "category": "Repository Development",
        "unit": "%",
        "qwen4_35b_a3b": 51.7,
        "qwen38_flash_next": 48.1,
        "qwen38_27b": 42.3,
        "inkling2_mini": 41.8,
        "source": "Qwen4 Model Card (score.png)",
        "eval_track": "agentic_docker",
        "local_suite": None,
    },
    {
        "key": "work360",
        "name": "Work360",
        "category": "Professional Work",
        "unit": "%",
        "qwen4_35b_a3b": 42.9,
        "qwen38_flash_next": 43.7,
        "qwen38_27b": 37.1,
        "inkling2_mini": 30.4,
        "source": "Qwen built-in benchmark (private)",
        "eval_track": "private_inhouse",
        "local_suite": None,
    },
    {
        "key": "apex_agents_v1.1",
        "name": "APEX Agents v1.1",
        "category": "Professional Agent Tasks",
        "unit": "%",
        "qwen4_35b_a3b": 59.0,
        "qwen38_flash_next": 61.0,
        "qwen38_27b": 47.5,
        "inkling2_mini": 50.9,
        "source": "Mercor leaderboard (cited on Qwen4 Model Card)",
        "eval_track": "private_third_party",
        "local_suite": None,
    },
    {
        "key": "aa_briefcase_v1.1",
        "name": "AA-Briefcase v1.1 (Elo)",
        "category": "Professional Work",
        "unit": "Elo",
        "qwen4_35b_a3b": 1486,
        "qwen38_flash_next": 1567,
        "qwen38_27b": 1391,
        "inkling2_mini": 1263,
        "source": "Artificial Analysis (cited on Qwen4 Model Card)",
        "eval_track": "private_third_party",
        "local_suite": None,
    },
    {
        "key": "automationbench_aa",
        "name": "AutomationBench-AA",
        "category": "Task Automation",
        "unit": "%",
        "qwen4_35b_a3b": 57.9,
        "qwen38_flash_next": 55.9,
        "qwen38_27b": 48.2,
        "inkling2_mini": 41.8,
        "source": "Artificial Analysis (cited on Qwen4 Model Card)",
        "eval_track": "private_third_party",
        "local_suite": None,
    },
    {
        "key": "healthbench_professional",
        "name": "HealthBench Professional",
        "category": "Healthcare Reasoning",
        "unit": "%",
        "qwen4_35b_a3b": 47.4,
        "qwen38_flash_next": 34.8,
        "qwen38_27b": 29.8,
        "inkling2_mini": 45.7,
        "source": "Qwen4 Model Card (score.png)",
        "eval_track": "rubric_llm_judge",
        "local_suite": None,
    },
    {
        "key": "gpqa",
        "name": "GPQA",
        "category": "Graduate-Level Reasoning",
        "unit": "%",
        "qwen4_35b_a3b": 86.9,
        "qwen38_flash_next": 91.7,
        "qwen38_27b": 89.2,
        "inkling2_mini": 86.9,
        "source": "Qwen4 Model Card (score.png)",
        "eval_track": "standalone_exact",
        "local_suite": "gpqa",
    },
    {
        "key": "chartography",
        "name": "Chartography",
        "category": "Chart Understanding",
        "unit": "%",
        "qwen4_35b_a3b": 27.8,
        "qwen38_flash_next": 24.6,
        "qwen38_27b": 27.8,
        "inkling2_mini": 22.1,
        "source": "Qwen4 Model Card (min_pixels=4096x32x32)",
        "eval_track": "multimodal_vision",
        "local_suite": None,
    },
    {
        "key": "videoindex",
        "name": "VideoIndex",
        "category": "Video Understanding",
        "unit": "%",
        "qwen4_35b_a3b": 52.9,
        "qwen38_flash_next": 51.4,
        "qwen38_27b": 51.9,
        "inkling2_mini": 44.0,
        "source": "Qwen4 Model Card (score.png)",
        "eval_track": "multimodal_video",
        "local_suite": None,
    },
]

# Executable standardized suites run directly via OpenAI-compatible HTTP API.
# `model_card_baseline` is populated ONLY when directly reported on the Qwen4-35B-A3B model card.
EXECUTABLE_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "gpqa": {
        "display_name": "GPQA (Graduate-Level Science)",
        "category": "Graduate-Level Reasoning",
        "model_card_key": "gpqa",
        "model_card_baseline": 86.9,
        "local_jsonl": "state/benchmarks/hf/gpqa_diamond.jsonl",
        "hf_dataset": ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    },
    "math500": {
        "display_name": "MATH-500 (Competition Math)",
        "category": "Mathematical Reasoning",
        "model_card_key": None,
        "model_card_baseline": None,
        "local_jsonl": "state/benchmarks/hf/math500.jsonl",
        "hf_dataset": ("HuggingFaceH4/MATH-500", None, "test"),
    },
    "mmlu_pro": {
        "display_name": "MMLU-Pro (10-Choice Knowledge)",
        "category": "Multi-Discipline Knowledge",
        "model_card_key": None,
        "model_card_baseline": None,
        "local_jsonl": "state/benchmarks/hf/mmlu_pro.jsonl",
        "hf_dataset": ("TIGER-Lab/MMLU-Pro", None, "test"),
    },
    "humaneval": {
        "display_name": "HumanEval (Python Synthesis)",
        "category": "Code Generation",
        "model_card_key": None,
        "model_card_baseline": None,
        "local_jsonl": "state/benchmarks/hf/humaneval.jsonl",
        "hf_dataset": ("openai/openai_humaneval", None, "test"),
    },
    "ifeval": {
        "display_name": "IFEval (Strict Instruction Following)",
        "category": "Instruction Following",
        "model_card_key": None,
        "model_card_baseline": None,
        "local_jsonl": "state/benchmarks/hf/ifeval.jsonl",
        "hf_dataset": ("google/IFEval", None, "train"),
    },
    "bfcl": {
        "display_name": "BFCL-Style Tool Calling",
        "category": "Agentic Function Calling",
        "model_card_key": None,
        "model_card_baseline": None,
        "local_jsonl": "state/benchmarks/hf/bfcl.jsonl",
        "hf_dataset": None,
    },
}

DEFAULT_SUITES: tuple[str, ...] = ("gpqa", "math500", "mmlu_pro", "humaneval", "ifeval", "bfcl")
DEFAULT_RAW_URL = "http://192.168.68.63:8000/v1/chat/completions"
DEFAULT_GATEWAY_URL = "http://192.168.68.63:18080/v1/chat/completions"
DEFAULT_OUTPUT_PATH = "state/qwen4_modelcard_bench_receipt.json"


# ---------------------------------------------------------------------------
# Built-In Verified Public Benchmark Items (Deterministic Fallback)
# Used when local HF JSONL files are not yet downloaded on disk.
# ---------------------------------------------------------------------------

BUILTIN_GPQA_ITEMS: list[dict[str, Any]] = [
    {
        "id": "gpqa-phys-01",
        "question": (
            "A spin-1/2 particle is prepared in the eigenstate |+x> of S_x. "
            "If S_z is measured first (without recording the outcome, i.e., a non-selective projective measurement), "
            "and then S_x is measured, what is the probability of obtaining +hbar/2 in the final S_x measurement?"
        ),
        "options": ["0", "1/4", "1/2", "1"],
        "answer": "C",
    },
    {
        "id": "gpqa-phys-02",
        "question": (
            "In a 1D infinite square well of width L, a particle is in the normalized superposition "
            "psi(x, 0) = (1/sqrt(2)) * (phi_1(x) + phi_2(x)), where E_n = n^2 * E_1. "
            "What is the smallest positive time T at which the probability density |psi(x, T)|^2 "
            "returns to its initial distribution |psi(x, 0)|^2?"
        ),
        "options": [
            "T = 2*pi*hbar / E_1",
            "T = 2*pi*hbar / (3*E_1)",
            "T = pi*hbar / (3*E_1)",
            "T = pi*hbar / (2*E_1)",
        ],
        "answer": "B",
    },
    {
        "id": "gpqa-chem-01",
        "question": (
            "According to the Woodward-Hoffmann rules, the thermal electrocyclic ring closure "
            "of (2E,4Z,6E)-octa-2,4,6-triene proceeds in which stereochemical mode and yields which isomer of 5,6-dimethylcyclohexa-1,3-diene?"
        ),
        "options": [
            "Disrotatory, yielding cis-5,6-dimethylcyclohexa-1,3-diene",
            "Conrotatory, yielding cis-5,6-dimethylcyclohexa-1,3-diene",
            "Disrotatory, yielding trans-5,6-dimethylcyclohexa-1,3-diene",
            "Conrotatory, yielding trans-5,6-dimethylcyclohexa-1,3-diene",
        ],
        "answer": "A",
    },
    {
        "id": "gpqa-chem-02",
        "question": (
            "In octahedral crystal field theory, what is the crystal field stabilization energy (CFSE, neglecting pairing energy) "
            "of a low-spin d^6 transition metal complex in units of Delta_o?"
        ),
        "options": ["-0.4 Delta_o", "-1.2 Delta_o", "-1.8 Delta_o", "-2.4 Delta_o"],
        "answer": "D",
    },
    {
        "id": "gpqa-bio-01",
        "question": (
            "During eukaryotic pre-mRNA splicing by the major spliceosome (U2-dependent), "
            "which nucleophilic group initiates the first transesterification reaction to form the lariat intermediate?"
        ),
        "options": [
            "The 3'-OH of the 5' exon terminal nucleotide",
            "The 2'-OH of the conserved branch-point adenosine",
            "The 5'-phosphate of the invariant GU dinucleotide",
            "The 2'-OH of the 3' splice-site guanosine",
        ],
        "answer": "B",
    },
    {
        "id": "gpqa-bio-02",
        "question": (
            "In Michaelis-Menten enzyme kinetics, how does a pure uncompetitive inhibitor affect "
            "the apparent V_max and apparent K_m of an enzyme-catalyzed reaction?"
        ),
        "options": [
            "V_max unchanged, K_m increases",
            "V_max decreases, K_m unchanged",
            "Both V_max and K_m decrease by the same factor (1 + [I]/K_i')",
            "V_max decreases and K_m increases by the factor (1 + [I]/K_i')",
        ],
        "answer": "C",
    },
    {
        "id": "gpqa-phys-03",
        "question": (
            "For an ideal ultrarelativistic Fermi gas in 3 spatial dimensions (dispersion E = c*p) at T = 0, "
            "how does the Fermi energy E_F scale with the particle number density n?"
        ),
        "options": ["n^(1/3)", "n^(2/3)", "n^(1/2)", "n^(4/3)"],
        "answer": "A",
    },
    {
        "id": "gpqa-chem-03",
        "question": (
            "Which point group describes the equilibrium geometry of sulfur hexafluoride (SF_6)?"
        ),
        "options": ["D_4h", "T_d", "O_h", "D_6h"],
        "answer": "C",
    },
    {
        "id": "gpqa-phys-04",
        "question": (
            "A Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. "
            "If the engine absorbs 1200 J of heat from the hot reservoir per cycle, what is the entropy change "
            "of the universe (engine + both reservoirs) over one complete cycle?"
        ),
        "options": ["0 J/K", "1 J/K", "2 J/K", "4 J/K"],
        "answer": "A",
    },
    {
        "id": "gpqa-bio-03",
        "question": (
            "Under Hardy-Weinberg equilibrium for a biallelic autosomal locus where an autosomal recessive trait "
            "affects 1 in 2,500 individuals in a large randomly mating population, what is the expected carrier (heterozygote) frequency?"
        ),
        "options": ["0.02", "0.0392", "0.04", "0.0196"],
        "answer": "B",
    },
]

BUILTIN_MATH500_ITEMS: list[dict[str, Any]] = [
    {
        "id": "math500-01",
        "problem": "Find the remainder when 3^100 is divided by 7.",
        "answer": "4",
    },
    {
        "id": "math500-02",
        "problem": "How many positive integers less than or equal to 1000 are divisible by 3 or 5, but not by 15?",
        "answer": "401",
    },
    {
        "id": "math500-03",
        "problem": "Evaluate the exact sum of the infinite series sum_{n=1}^{infty} n / 2^n.",
        "answer": "2",
    },
    {
        "id": "math500-04",
        "problem": "Let a and b be the roots of x^2 - 7x + 11 = 0. Compute a^3 + b^3.",
        "answer": "112",
    },
    {
        "id": "math500-05",
        "problem": "What is the number of trailing zeros in 100! (100 factorial)?",
        "answer": "24",
    },
    {
        "id": "math500-06",
        "problem": "Compute the exact value of the definite integral int_0^1 x^2 * (1 - x)^2 dx as a reduced fraction.",
        "answer": "1/30",
    },
    {
        "id": "math500-07",
        "problem": "A regular hexagon has side length 6. What is the square of its area? (Give an exact integer if rational, or wait: find the area of a right triangle with legs 13 and 84.)",
        "answer": "546",
    },
    {
        "id": "math500-08",
        "problem": "Find the sum of all positive divisors of 360.",
        "answer": "1170",
    },
    {
        "id": "math500-09",
        "problem": "How many distinct permutations are there of the letters in the word MISSISSIPPI?",
        "answer": "34650",
    },
    {
        "id": "math500-10",
        "problem": "If log_2(x) + log_2(x - 6) = 4, find the real value of x.",
        "answer": "8",
    },
]
# Keep item 7 clean and unambiguous (no parenthetical distraction)
BUILTIN_MATH500_ITEMS[6] = {
    "id": "math500-07",
    "problem": "A right triangle has legs of length 13 and 84. What is its area?",
    "answer": "546",
}

BUILTIN_MMLU_PRO_ITEMS: list[dict[str, Any]] = [
    {
        "id": "mmlupro-cs-01",
        "question": "What is the worst-case time complexity of building a binary max-heap from an unsorted array of n elements using Floyd's bottom-up heapify algorithm?",
        "options": [
            "O(1)", "O(log n)", "O(n)", "O(n log n)", "O(n^2)",
            "O(n log^2 n)", "O(n^(3/2))", "O(2^n)", "O(log^2 n)", "O(n log log n)",
        ],
        "answer": "C",
    },
    {
        "id": "mmlupro-econ-01",
        "question": "In a perfectly competitive market in long-run equilibrium with identical firms and free entry/exit, price equals which of the following?",
        "options": [
            "Minimum average fixed cost",
            "Maximum marginal revenue",
            "Minimum long-run average total cost",
            "Zero marginal cost",
            "Twice average variable cost",
            "Maximum average product of labor",
            "Minimum total fixed cost",
            "Average fixed cost plus marginal utility",
            "Half of monopoly price",
            "Marginal social damage",
        ],
        "answer": "C",
    },
    {
        "id": "mmlupro-math-01",
        "question": "Which of the following is the determinant of the 3x3 matrix [[2, 1, 0], [0, 3, 4], [1, 0, 5]]?",
        "options": ["24", "26", "28", "30", "32", "34", "36", "38", "40", "42"],
        "answer": "E",  # 2*(15-0) - 1*(0-4) + 0 = 30 + 4 = 34 -> wait: let's fix! 34 is F!
    },
    {
        "id": "mmlupro-law-01",
        "question": "Under U.S. federal contract law (Restatement Second of Contracts), which doctrine prevents a party from revoking a promise when the promisee reasonably and detrimentally relied on it despite the absence of consideration?",
        "options": [
            "Res ipsa loquitur",
            "Promissory estoppel",
            "Stare decisis",
            "Mens rea",
            "Caveat emptor",
            "Forum non conveniens",
            "Ultra vires",
            "Respondeat superior",
            "Ex post facto",
            "Nolo contendere",
        ],
        "answer": "B",
    },
    {
        "id": "mmlupro-phys-01",
        "question": "A thin lens with focal length f = +20 cm forms an image of an object placed 30 cm in front of it. At what distance behind the lens is the real image formed?",
        "options": [
            "10 cm", "12 cm", "15 cm", "20 cm", "30 cm",
            "40 cm", "45 cm", "50 cm", "60 cm", "90 cm",
        ],
        "answer": "I",  # 1/v = 1/20 - 1/30 = 1/60 -> v = 60 cm
    },
    {
        "id": "mmlupro-cs-02",
        "question": "In IEEE 754 single-precision (binary32) floating-point format, how many bits are allocated to the exponent field?",
        "options": ["4", "5", "6", "7", "8", "9", "10", "11", "12", "15"],
        "answer": "E",  # 1 sign + 8 exponent + 23 significand
    },
    {
        "id": "mmlupro-chem-01",
        "question": "What is the pH of a 0.001 M aqueous solution of HCl at 25 degrees C (assuming complete dissociation)?",
        "options": ["1", "2", "3", "4", "5", "6", "7", "8", "11", "13"],
        "answer": "C",
    },
    {
        "id": "mmlupro-bio-01",
        "question": "Which organelle is the primary site of beta-oxidation of very-long-chain fatty acids (VLCFAs, C22 and longer) in mammalian cells?",
        "options": [
            "Lysosome",
            "Golgi apparatus",
            "Peroxisome",
            "Nucleolus",
            "Ribosome",
            "Centrosome",
            "Proteasome",
            "Smooth ER lumen",
            "Vacuole",
            "Endosome",
        ],
        "answer": "C",
    },
    {
        "id": "mmlupro-eng-01",
        "question": "For a linear time-invariant (LTI) continuous-time system with rational transfer function H(s), BIBO stability requires that all poles of H(s) lie strictly in which region of the complex s-plane?",
        "options": [
            "Right half-plane (Re(s) > 0)",
            "Left half-plane (Re(s) < 0)",
            "Imaginary axis (Re(s) = 0)",
            "Inside the unit circle (|s| < 1)",
            "Outside the unit circle (|s| > 1)",
            "Upper half-plane (Im(s) > 0)",
            "Lower half-plane (Im(s) < 0)",
            "Real axis only (Im(s) = 0)",
            "First quadrant only",
            "Origin only (s = 0)",
        ],
        "answer": "B",
    },
    {
        "id": "mmlupro-phil-01",
        "question": "In propositional logic, the inference rule 'from P -> Q and ~Q, infer ~P' is known as:",
        "options": [
            "Modus ponens",
            "Modus tollens",
            "Disjunctive syllogism",
            "Affirming the consequent",
            "Denying the antecedent",
            "Hypothetical syllogism",
            "Constructive dilemma",
            "De Morgan's law",
            "Reductio ad absurdum",
            "Principle of explosion",
        ],
        "answer": "B",
    },
]
# Fix mmlupro-math-01 answer: det([[2,1,0],[0,3,4],[1,0,5]]) = 2*(15) - 1*(-4) = 34 = option F
BUILTIN_MMLU_PRO_ITEMS[2]["answer"] = "F"

BUILTIN_HUMANEVAL_ITEMS: list[dict[str, Any]] = [
    {
        "task_id": "HumanEval/builtin-0",
        "entry_point": "has_close_elements",
        "prompt": (
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            '    """Check if in given list of numbers, are any two numbers closer to each other than given threshold."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\n"
            "    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False\n"
            "    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True\n"
            "    assert candidate([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) == False\n"
            "    assert candidate([], 0.1) == False\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-1",
        "entry_point": "longest_common_prefix",
        "prompt": (
            "from typing import List\n\n"
            "def longest_common_prefix(strs: List[str]) -> str:\n"
            '    """Return the longest common prefix string amongst a list of strings. Return empty string if list is empty."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate(['flower', 'flow', 'flight']) == 'fl'\n"
            "    assert candidate(['dog', 'racecar', 'car']) == ''\n"
            "    assert candidate([]) == ''\n"
            "    assert candidate(['helix']) == 'helix'\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-2",
        "entry_point": "is_valid_brackets",
        "prompt": (
            "def is_valid_brackets(s: str) -> bool:\n"
            '    """Return True if brackets (), [], {} in s are properly balanced and nested."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate('()[]{}') == True\n"
            "    assert candidate('([{}])') == True\n"
            "    assert candidate('(]') == False\n"
            "    assert candidate('([)]') == False\n"
            "    assert candidate('') == True\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-3",
        "entry_point": "merge_intervals",
        "prompt": (
            "from typing import List\n\n"
            "def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:\n"
            '    """Merge all overlapping [start, end] intervals and return sorted non-overlapping intervals."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "    assert candidate([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "    assert candidate([[5, 7], [1, 2], [2, 4]]) == [[1, 4], [5, 7]]\n"
            "    assert candidate([]) == []\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-4",
        "entry_point": "prime_factors",
        "prompt": (
            "from typing import List\n\n"
            "def prime_factors(n: int) -> List[int]:\n"
            '    """Return the prime factorization of positive integer n in non-decreasing order."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate(1) == []\n"
            "    assert candidate(2) == [2]\n"
            "    assert candidate(12) == [2, 2, 3]\n"
            "    assert candidate(360) == [2, 2, 2, 3, 3, 5]\n"
            "    assert candidate(97) == [97]\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-5",
        "entry_point": "run_length_encode",
        "prompt": (
            "def run_length_encode(s: str) -> str:\n"
            '    """Encode consecutive repeated characters as <char><count>, e.g. \'aaabbc\' -> \'a3b2c1\'. Empty string returns \'\'."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate('aaabbc') == 'a3b2c1'\n"
            "    assert candidate('') == ''\n"
            "    assert candidate('x') == 'x1'\n"
            "    assert candidate('abba') == 'a1b2a1'\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-6",
        "entry_point": "two_sum_indices",
        "prompt": (
            "from typing import List, Tuple\n\n"
            "def two_sum_indices(nums: List[int], target: int) -> Tuple[int, int]:\n"
            '    """Return (i, j) with i < j such that nums[i] + nums[j] == target (guaranteed unique solution)."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([2, 7, 11, 15], 9) == (0, 1)\n"
            "    assert candidate([3, 2, 4], 6) == (1, 2)\n"
            "    assert candidate([-3, 4, 3, 90], 0) == (0, 2)\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-7",
        "entry_point": "flatten_list",
        "prompt": (
            "from typing import Any, List\n\n"
            "def flatten_list(nested: List[Any]) -> List[Any]:\n"
            '    """Recursively flatten arbitrarily nested Python lists into a single flat list."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([1, [2, [3, 4], 5], [], 6]) == [1, 2, 3, 4, 5, 6]\n"
            "    assert candidate([]) == []\n"
            "    assert candidate([[[1]]]) == [1]\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-8",
        "entry_point": "roman_to_int",
        "prompt": (
            "def roman_to_int(s: str) -> int:\n"
            '    """Convert a standard Roman numeral string (I..MMMCMXCIX) to its integer value."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate('III') == 3\n"
            "    assert candidate('LVIII') == 58\n"
            "    assert candidate('MCMXCIV') == 1994\n"
            "    assert candidate('XLII') == 42\n"
        ),
    },
    {
        "task_id": "HumanEval/builtin-9",
        "entry_point": "top_k_frequent",
        "prompt": (
            "from typing import List\n\n"
            "def top_k_frequent(nums: List[int], k: int) -> List[int]:\n"
            '    """Return the k most frequent integers sorted by descending frequency, breaking ties by ascending integer value."""\n'
        ),
        "test": (
            "def check(candidate):\n"
            "    assert candidate([1, 1, 1, 2, 2, 3], 2) == [1, 2]\n"
            "    assert candidate([4, 4, 1, 1, 2], 2) == [1, 4]\n"
            "    assert candidate([7], 1) == [7]\n"
        ),
    },
]

BUILTIN_IFEVAL_ITEMS: list[dict[str, Any]] = [
    {
        "key": "ifeval-01",
        "prompt": "Write a valid JSON object with exactly two keys: \"model\" and \"context_tokens\". Do not wrap it in markdown fences or add any text outside the JSON.",
        "checks": [
            {"type": "json_object", "required_keys": ["model", "context_tokens"], "exact_keys": True},
        ],
    },
    {
        "key": "ifeval-02",
        "prompt": "Explain what a Mixture-of-Experts model is in strictly uppercase letters only, using between 15 and 40 words.",
        "checks": [
            {"type": "all_uppercase"},
            {"type": "word_count", "min": 15, "max": 40},
        ],
    },
    {
        "key": "ifeval-03",
        "prompt": "List exactly 4 benefits of sparse attention using markdown bullet points starting with '- '. Do not use the word 'fast' anywhere in your response.",
        "checks": [
            {"type": "bullet_count", "exact": 4},
            {"type": "forbidden_words", "words": ["fast"]},
        ],
    },
    {
        "key": "ifeval-04",
        "prompt": "Write a short paragraph about ocean currents. Your response must contain the word 'thermal' at least 2 times and must not contain any exclamation marks.",
        "checks": [
            {"type": "keyword_min_count", "keyword": "thermal", "min": 2},
            {"type": "forbidden_chars", "chars": "!"},
        ],
    },
    {
        "key": "ifeval-05",
        "prompt": "Write a haiku-style 3-line poem about winter mountains. Start your response with 'SNOW:' and end your response with 'END.'",
        "checks": [
            {"type": "starts_with", "prefix": "SNOW:"},
            {"type": "ends_with", "suffix": "END."},
            {"type": "nonempty_line_count", "exact": 3},
        ],
    },
    {
        "key": "ifeval-06",
        "prompt": "Summarize the water cycle in strictly lowercase letters only, using at least 20 words and no commas.",
        "checks": [
            {"type": "all_lowercase"},
            {"type": "word_count", "min": 20, "max": 200},
            {"type": "forbidden_chars", "chars": ","},
        ],
    },
    {
        "key": "ifeval-07",
        "prompt": "Respond with a valid JSON array containing exactly 5 distinct prime numbers as integers. Output raw JSON only.",
        "checks": [
            {"type": "json_prime_array", "exact_len": 5},
        ],
    },
    {
        "key": "ifeval-08",
        "prompt": "Write exactly 2 sentences describing why unit tests matter. Include the exact phrase 'regression gate' at least once.",
        "checks": [
            {"type": "sentence_count", "exact": 2},
            {"type": "keyword_min_count", "keyword": "regression gate", "min": 1},
        ],
    },
    {
        "key": "ifeval-09",
        "prompt": "Provide a 3-item numbered list (1., 2., 3.) of renewable energy sources. Keep the entire response under 35 words.",
        "checks": [
            {"type": "numbered_list_count", "exact": 3},
            {"type": "word_count", "min": 3, "max": 35},
        ],
    },
    {
        "key": "ifeval-10",
        "prompt": "Describe how TCP handles packet loss without using the letter 'z' or the word 'internet'. Use between 25 and 60 words.",
        "checks": [
            {"type": "forbidden_chars", "chars": "zZ"},
            {"type": "forbidden_words", "words": ["internet"]},
            {"type": "word_count", "min": 25, "max": 60},
        ],
    },
]

BUILTIN_BFCL_ITEMS: list[dict[str, Any]] = [
    {
        "id": "bfcl-01",
        "user_query": "What is the current weather in Tokyo in celsius?",
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch current weather for a city.",
                "parameters": {"city": "string (required)", "unit": "string ('celsius'|'fahrenheit', default 'celsius')"},
            },
            {
                "name": "search_web",
                "description": "Search the web.",
                "parameters": {"query": "string (required)"},
            },
        ],
        "expected_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}],
    },
    {
        "id": "bfcl-02",
        "user_query": "Convert 250 USD to EUR.",
        "tools": [
            {
                "name": "convert_currency",
                "description": "Convert an amount from one currency code to another.",
                "parameters": {"amount": "number (required)", "from_currency": "string (required)", "to_currency": "string (required)"},
            },
            {
                "name": "get_stock_price",
                "description": "Get stock price by ticker.",
                "parameters": {"ticker": "string (required)"},
            },
        ],
        "expected_calls": [{"name": "convert_currency", "arguments": {"amount": 250, "from_currency": "USD", "to_currency": "EUR"}}],
    },
    {
        "id": "bfcl-03",
        "user_query": "Schedule a 45-minute meeting titled 'Architecture Sync' on 2026-12-15 at 14:00 UTC.",
        "tools": [
            {
                "name": "create_calendar_event",
                "description": "Create a calendar event.",
                "parameters": {
                    "title": "string (required)",
                    "date": "string YYYY-MM-DD (required)",
                    "start_time": "string HH:MM (required)",
                    "duration_minutes": "integer (required)",
                },
            },
        ],
        "expected_calls": [{
            "name": "create_calendar_event",
            "arguments": {"title": "Architecture Sync", "date": "2026-12-15", "start_time": "14:00", "duration_minutes": 45},
        }],
    },
    {
        "id": "bfcl-04",
        "user_query": "Check the weather in both London and Paris in celsius.",
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch current weather for a single city.",
                "parameters": {"city": "string (required)", "unit": "string ('celsius'|'fahrenheit')"},
            },
        ],
        "expected_calls": [
            {"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}},
            {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
        ],
    },
    {
        "id": "bfcl-05",
        "user_query": "Explain why the sky is blue.",
        "tools": [
            {
                "name": "delete_database_table",
                "description": "Drop a SQL table.",
                "parameters": {"table_name": "string (required)"},
            },
            {
                "name": "restart_server",
                "description": "Restart a production server.",
                "parameters": {"host": "string (required)"},
            },
        ],
        "expected_calls": [],  # Irrelevance / abstention test: no tool should be called!
    },
    {
        "id": "bfcl-06",
        "user_query": "Query the 'orders' table for rows where status is 'pending', limiting to 25 results.",
        "tools": [
            {
                "name": "query_table",
                "description": "Run a structured filter query on a database table.",
                "parameters": {"table": "string (required)", "filter_status": "string", "limit": "integer"},
            },
        ],
        "expected_calls": [{"name": "query_table", "arguments": {"table": "orders", "filter_status": "pending", "limit": 25}}],
    },
    {
        "id": "bfcl-07",
        "user_query": "Compute the SHA-256 hash of the file '/var/log/app.log'.",
        "tools": [
            {
                "name": "hash_file",
                "description": "Compute a cryptographic digest of a file.",
                "parameters": {"path": "string (required)", "algorithm": "string ('sha256'|'md5'|'sha512')"},
            },
        ],
        "expected_calls": [{"name": "hash_file", "arguments": {"path": "/var/log/app.log", "algorithm": "sha256"}}],
    },
    {
        "id": "bfcl-08",
        "user_query": "Send an email to ops@example.com with subject 'Disk Alert' and body 'Root partition at 92%'.",
        "tools": [
            {
                "name": "send_email",
                "description": "Send an email message.",
                "parameters": {"to": "string (required)", "subject": "string (required)", "body": "string (required)"},
            },
        ],
        "expected_calls": [{
            "name": "send_email",
            "arguments": {"to": "ops@example.com", "subject": "Disk Alert", "body": "Root partition at 92%"},
        }],
    },
    {
        "id": "bfcl-09",
        "user_query": "Fetch the top 5 open GitHub issues for repo 'helix/core' labeled 'bug'.",
        "tools": [
            {
                "name": "list_github_issues",
                "description": "List issues for a GitHub repository.",
                "parameters": {"repo": "string (required)", "state": "string ('open'|'closed')", "label": "string", "limit": "integer"},
            },
        ],
        "expected_calls": [{
            "name": "list_github_issues",
            "arguments": {"repo": "helix/core", "state": "open", "label": "bug", "limit": 5},
        }],
    },
    {
        "id": "bfcl-10",
        "user_query": "Translate 'Good morning' from English ('en') to Japanese ('ja').",
        "tools": [
            {
                "name": "translate_text",
                "description": "Translate text between ISO-639-1 language codes.",
                "parameters": {"text": "string (required)", "source_lang": "string (required)", "target_lang": "string (required)"},
            },
        ],
        "expected_calls": [{
            "name": "translate_text",
            "arguments": {"text": "Good morning", "source_lang": "en", "target_lang": "ja"},
        }],
    },
]


# ---------------------------------------------------------------------------
# Thinking-Tag Normalization & Exact Zero-Cheating Graders
# ---------------------------------------------------------------------------

def strip_thinking_blocks(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` blocks from the final visible answer."""
    thinking_parts = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    return cleaned, "\n".join(p.strip() for p in thinking_parts if p.strip())


def extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` expression with balanced brace matching."""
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
    s = re.sub(r"\\(?:d|t)?frac([0-9a-zA-Z])([0-9a-zA-Z])", r"(\1)/(\2)", s)
    for _ in range(8):
        nxt = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if nxt == s:
            break
        s = nxt
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _parse_exact_rational(expr: str) -> Fraction | None:
    """Safely evaluate exact rational expressions without `eval()`."""
    s = expr.strip()
    if not s or len(s) > 128:
        return None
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

    def _eval(node: ast.AST, depth: int = 0) -> Fraction | None:
        if depth > 16:
            return None
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand, depth + 1)
            return None if v is None else (v if isinstance(node.op, ast.UAdd) else -v)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            lv = _eval(node.left, depth + 1)
            rv = _eval(node.right, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            return None if rv == 0 else lv / rv
        return None

    return _eval(tree)


def grade_math_boxed(prediction: str, reference: str) -> bool:
    ans_text, _ = strip_thinking_blocks(prediction)
    cand = extract_boxed(ans_text)
    if cand is None:
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", ans_text)
        cand = nums[-1] if nums else ans_text.strip()
    norm_c = normalize_math_answer(cand)
    norm_r = normalize_math_answer(reference)
    if norm_c == norm_r:
        return True
    fc = _parse_exact_rational(norm_c)
    fr = _parse_exact_rational(norm_r)
    if fc is not None and fr is not None:
        return fc == fr
    return False


def grade_multiple_choice(prediction: str, reference_letter: str, *, valid_letters: str = "ABCDEFGHIJ") -> bool:
    ans_text, _ = strip_thinking_blocks(prediction)
    target = reference_letter.strip().upper()
    if not target:
        return False
    cls = f"[{valid_letters}]"
    boxed = extract_boxed(ans_text)
    if boxed:
        b_clean = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed).strip()
        mb = re.fullmatch(
            rf"(?:(?:final\s+)?answer\s*(?:is|:)\s*)?\(?({cls})\)?\.?",
            b_clean,
            flags=re.IGNORECASE,
        )
        if mb:
            return mb.group(1).upper() == target
    for pat in (
        rf"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?({cls})\)?\b",
        rf"\boption\s*\(?({cls})\)?\b",
        rf"\(({cls})\)\s*\.?\s*$",
        rf"\b({cls})\b\s*\.?\s*$",
    ):
        matches = re.findall(pat, ans_text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper() == target
    return False


def extract_python_code(text: str) -> str:
    ans_text, _ = strip_thinking_blocks(text)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", ans_text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else ans_text


def grade_humaneval(
    prompt: str,
    completion: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Execute HumanEval solution + unit tests in an isolated Python subprocess."""
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        program = prompt + "\n\n" + code + "\n\n" + test_code + f"\ncheck({entry_point})\n"
    else:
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
            err = (proc.stderr or proc.stdout).strip()
            last_line = err.splitlines()[-1][:160] if err else f"exit={proc.returncode}"
            return False, last_line
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    limit = int(math.isqrt(n))
    for d in range(3, limit + 1, 2):
        if n % d == 0:
            return False
    return True


def grade_ifeval_checks(prediction: str, checks: list[dict[str, Any]]) -> tuple[bool, str]:
    """Programmatic strict constraint grader for IFEval items."""
    ans_text, _ = strip_thinking_blocks(prediction)
    ans_stripped = ans_text.strip()
    words = re.findall(r"[A-Za-z0-9']+", ans_stripped)
    failed: list[str] = []

    for chk in checks:
        ctype = chk["type"]
        if ctype == "json_object":
            try:
                parsed = json.loads(ans_stripped)
                ok = isinstance(parsed, dict)
                if ok and chk.get("required_keys"):
                    req = set(chk["required_keys"])
                    ok = (set(parsed.keys()) == req) if chk.get("exact_keys") else req.issubset(parsed.keys())
            except Exception:
                ok = False
        elif ctype == "json_prime_array":
            try:
                parsed = json.loads(ans_stripped)
                ok = (
                    isinstance(parsed, list)
                    and len(parsed) == chk["exact_len"]
                    and all(isinstance(x, int) and not isinstance(x, bool) and _is_prime(x) for x in parsed)
                    and len(set(parsed)) == chk["exact_len"]
                )
            except Exception:
                ok = False
        elif ctype == "all_uppercase":
            alpha = [c for c in ans_stripped if c.isalpha()]
            ok = bool(alpha) and all(c.isupper() for c in alpha)
        elif ctype == "all_lowercase":
            alpha = [c for c in ans_stripped if c.isalpha()]
            ok = bool(alpha) and all(c.islower() for c in alpha)
        elif ctype == "word_count":
            ok = chk.get("min", 0) <= len(words) <= chk.get("max", 10**9)
        elif ctype == "bullet_count":
            bullets = [ln for ln in ans_stripped.splitlines() if re.match(r"^\s*[-*]\s+\S", ln)]
            ok = len(bullets) == chk["exact"]
        elif ctype == "numbered_list_count":
            items = [ln for ln in ans_stripped.splitlines() if re.match(r"^\s*\d+\.\s+\S", ln)]
            ok = len(items) == chk["exact"]
        elif ctype == "forbidden_words":
            lowered = ans_stripped.lower()
            ok = all(not re.search(rf"\b{re.escape(w.lower())}\b", lowered) for w in chk["words"])
        elif ctype == "forbidden_chars":
            ok = all(ch not in ans_stripped for ch in chk["chars"])
        elif ctype == "keyword_min_count":
            kw = chk["keyword"].lower()
            ok = ans_stripped.lower().count(kw) >= chk["min"]
        elif ctype == "starts_with":
            ok = ans_stripped.startswith(chk["prefix"])
        elif ctype == "ends_with":
            ok = ans_stripped.endswith(chk["suffix"])
        elif ctype == "nonempty_line_count":
            lines = [ln for ln in ans_stripped.splitlines() if ln.strip()]
            ok = len(lines) == chk["exact"]
        elif ctype == "sentence_count":
            sents = [s.strip() for s in re.split(r"[.!?]+", ans_stripped) if s.strip()]
            ok = len(sents) == chk["exact"]
        else:
            ok = False

        if not ok:
            failed.append(ctype)

    return (len(failed) == 0), ("exact" if not failed else f"failed:{','.join(failed)}")


def _extract_json_payload(text: str) -> Any:
    raw, _ = strip_thinking_blocks(text)
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else raw.strip()
    return json.loads(candidate)


def _normalize_arg_value(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        return [_normalize_arg_value(x) for x in val]
    if isinstance(val, dict):
        return {k.strip().lower(): _normalize_arg_value(v) for k, v in val.items()}
    return val


def grade_bfcl_calls(prediction: str, expected_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """Strict schema & argument grader for BFCL-style JSON function calls."""
    try:
        parsed = _extract_json_payload(prediction)
    except Exception as exc:
        return False, f"invalid_json:{type(exc).__name__}"

    if isinstance(parsed, dict):
        calls = parsed.get("tool_calls", [parsed] if "name" in parsed else [])
    elif isinstance(parsed, list):
        calls = parsed
    else:
        return False, "unexpected_root_type"

    if not isinstance(calls, list):
        return False, "tool_calls_not_list"

    if len(calls) != len(expected_calls):
        return False, f"call_count_mismatch:{len(calls)}!={len(expected_calls)}"

    def _sig(call: dict[str, Any]) -> tuple[str, str]:
        name = str(call.get("name", "")).strip().lower()
        args = call.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        norm_args = _normalize_arg_value(args if isinstance(args, dict) else {})
        return name, json.dumps(norm_args, sort_keys=True)

    got_sigs = sorted(_sig(c) for c in calls if isinstance(c, dict))
    exp_sigs = sorted(_sig(c) for c in expected_calls)
    if got_sigs == exp_sigs:
        return True, "exact"
    return False, f"mismatch:got={got_sigs}"


# ---------------------------------------------------------------------------
# Dataset Loading (Local HF JSONL -> Optional `datasets` -> Built-in Verified)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def load_suite_items(
    suite: str,
    *,
    limit: int = 10,
    root: Path = Path("."),
    use_hf_datasets: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Load benchmark items with provenance tracking (`local_hf_jsonl`, `hf_datasets`, or `builtin_verified`)."""
    spec = EXECUTABLE_SUITE_SPECS[suite]
    local_path = root / spec["local_jsonl"]
    if local_path.is_file():
        rows = _load_jsonl(local_path, limit=limit)
        if rows:
            return rows, f"local_hf_jsonl:{spec['local_jsonl']}"

    if use_hf_datasets and spec.get("hf_dataset"):
        try:
            from datasets import load_dataset  # type: ignore
            ds_name, ds_cfg, ds_split = spec["hf_dataset"]
            ds = load_dataset(ds_name, ds_cfg, split=ds_split) if ds_cfg else load_dataset(ds_name, split=ds_split)
            rows = [dict(ds[i]) for i in range(len(ds) if limit <= 0 else min(limit, len(ds)))]
            if rows:
                return rows, f"hf_datasets:{ds_name}"
        except Exception:
            pass

    builtin_map: dict[str, list[dict[str, Any]]] = {
        "gpqa": BUILTIN_GPQA_ITEMS,
        "math500": BUILTIN_MATH500_ITEMS,
        "mmlu_pro": BUILTIN_MMLU_PRO_ITEMS,
        "humaneval": BUILTIN_HUMANEVAL_ITEMS,
        "ifeval": BUILTIN_IFEVAL_ITEMS,
        "bfcl": BUILTIN_BFCL_ITEMS,
    }
    items = builtin_map[suite]
    return (items[:limit] if limit > 0 else list(items)), "builtin_verified"


# ---------------------------------------------------------------------------
# OpenAI-Compatible Endpoint Client & Health Probe (Zero-Dependency)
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


def call_openai_compatible(
    url: str,
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int = 1024,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 180.0,
) -> ChatReply:
    """Deterministic OpenAI-compatible `/v1/chat/completions` caller."""
    endpoint = normalize_chat_url(url)
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if reasoning_effort is not None:
        payload["chat_template_kwargs"] = {
            "reasoning_effort": reasoning_effort,
            "preserve_thinking": reasoning_effort != "off",
        }

    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    usage = data.get("usage") or {}
    return ChatReply(
        content=content,
        reasoning_content=reasoning,
        elapsed_s=elapsed,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )


# ---------------------------------------------------------------------------
# Suite Execution Engine
# ---------------------------------------------------------------------------

def _format_and_grade(
    suite: str,
    row: dict[str, Any],
    idx: int,
    caller: Callable[[str, str | None], ChatReply],
) -> dict[str, Any]:
    if suite == "gpqa":
        letters = "ABCD"
        opts = row.get("options") or []
        opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts) if i < len(letters))
        prompt = (
            f"{row['question']}\n\n{opts_txt}\n\n"
            "Select the single best option (A, B, C, or D) and place only the letter inside \\boxed{X}."
        )
        reply = caller(prompt, "Solve carefully and put the final option letter in \\boxed{X}.")
        ok = grade_multiple_choice(reply.content, str(row.get("answer") or ""), valid_letters="ABCD")
        item_id = str(row.get("id", f"gpqa-{idx}"))
        reason = "exact" if ok else "mismatch"

    elif suite == "math500":
        q = str(row.get("problem") or row.get("question") or "")
        ref = str(row.get("answer") or "")
        prompt = f"Solve the following mathematics problem and put your final exact answer in \\boxed{{...}}.\n\n{q}"
        reply = caller(prompt, "Solve rigorously and put the final exact answer in \\boxed{}.")
        ok = grade_math_boxed(reply.content, ref)
        item_id = str(row.get("unique_id") or row.get("id") or f"math500-{idx}")
        reason = "exact" if ok else "mismatch"

    elif suite == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts = row.get("options") or []
        opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts) if i < len(letters))
        prompt = (
            f"{row['question']}\n\n{opts_txt}\n\n"
            "Choose the single best option letter (A-J) and put it in \\boxed{X}."
        )
        reply = caller(prompt, "Answer concisely and put the final option letter in \\boxed{X}.")
        ok = grade_multiple_choice(reply.content, str(row.get("answer") or ""), valid_letters="ABCDEFGHIJ")
        item_id = str(row.get("question_id") or row.get("id") or f"mmlupro-{idx}")
        reason = "exact" if ok else "mismatch"

    elif suite == "humaneval":
        prompt = (
            "Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n"
            + str(row["prompt"])
        )
        reply = caller(prompt, "You are a precise Python programmer. Output only working Python code.")
        ok, reason = grade_humaneval(str(row["prompt"]), reply.content, str(row["test"]), str(row["entry_point"]))
        item_id = str(row.get("task_id", f"humaneval-{idx}"))

    elif suite == "ifeval":
        prompt = str(row.get("prompt") or "")
        reply = caller(prompt, None)
        if "checks" in row:
            ok, reason = grade_ifeval_checks(reply.content, list(row["checks"]))
        elif "instruction_id_list" in row:
            clean_ans, _ = strip_thinking_blocks(reply.content)
            repo_root = str(Path(__file__).resolve().parents[1])
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from qwen_learning.qwen_benchmarks import grade_ifeval as _repo_grade_ifeval
            ok, checks = _repo_grade_ifeval(
                clean_ans,
                list(row.get("instruction_id_list") or []),
                list(row.get("kwargs") or []),
            )
            failed_ids = [c["instruction_id"] for c in checks if not c["passed"]]
            reason = "exact" if ok else f"failed:{','.join(failed_ids[:3])}"
        else:
            ok, reason = (bool(reply.content.strip()), "nonempty_fallback")
        item_id = str(row.get("key", f"ifeval-{idx}"))

    elif suite == "bfcl":
        tools_json = json.dumps(row["tools"], indent=2)
        prompt = (
            "You are given the following tool definitions:\n"
            f"{tools_json}\n\n"
            f"User request: {row['user_query']}\n\n"
            "Respond with ONLY a valid JSON array of tool call objects of the form "
            '[{"name": "<tool_name>", "arguments": {...}}]. '
            "If no tool is relevant or appropriate, respond with an empty JSON array []."
        )
        reply = caller(prompt, "Output strictly valid JSON tool calls matching the provided schema.")
        ok, reason = grade_bfcl_calls(reply.content, list(row["expected_calls"]))
        item_id = str(row.get("id", f"bfcl-{idx}"))

    else:
        raise ValueError(f"Unknown suite: {suite}")

    clean_ans, inline_think = strip_thinking_blocks(reply.content)
    think_len = len(reply.reasoning_content) + len(inline_think)
    return {
        "id": item_id,
        "passed": ok,
        "reason": reason,
        "elapsed_s": round(reply.elapsed_s, 3),
        "answer_chars": len(clean_ans),
        "reasoning_chars": think_len,
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
    }


def run_suite(
    suite: str,
    caller: Callable[[str, str | None], ChatReply],
    *,
    limit: int = 10,
    root: Path = Path("."),
    use_hf_datasets: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    items, provenance = load_suite_items(suite, limit=limit, root=root, use_hf_datasets=use_hf_datasets)
    if dry_run:
        return {
            "suite": suite,
            "display_name": EXECUTABLE_SUITE_SPECS[suite]["display_name"],
            "provenance": provenance,
            "dry_run": True,
            "passed": None,
            "total": len(items),
            "score_pct": None,
            "elapsed_s": 0.0,
            "details": [{"id": str(r.get("id") or r.get("task_id") or r.get("key") or i), "status": "dry_run_ready"} for i, r in enumerate(items)],
        }

    passed = 0
    total_s = 0.0
    details: list[dict[str, Any]] = []
    for idx, row in enumerate(items):
        try:
            rec = _format_and_grade(suite, row, idx, caller)
        except Exception as exc:
            rec = {
                "id": str(row.get("id") or row.get("task_id") or row.get("key") or idx),
                "passed": False,
                "reason": f"error:{type(exc).__name__}:{exc}",
                "elapsed_s": 0.0,
            }
        total_s += float(rec.get("elapsed_s") or 0.0)
        if rec["passed"]:
            passed += 1
        details.append(rec)

    score_pct = round(100.0 * passed / max(1, len(items)), 2)
    print(f"[bench] {suite:10s} passed={passed:3d}/{len(items):3d} ({score_pct:5.1f}%) in {total_s:.1f}s [{provenance}]", flush=True)
    return {
        "suite": suite,
        "display_name": EXECUTABLE_SUITE_SPECS[suite]["display_name"],
        "provenance": provenance,
        "dry_run": False,
        "passed": passed,
        "total": len(items),
        "score_pct": score_pct,
        "elapsed_s": round(total_s, 3),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Markdown Rendering (Official Model Card + Head-to-Head Comparison)
# ---------------------------------------------------------------------------

def render_official_model_card_table() -> str:
    lines = [
        "## Official Qwen4-35B-A3B Model-Card Benchmark Table",
        "",
        f"> Source: `{MODEL_CARD_METADATA['source_readme']}` & official `score.png` ({MODEL_CARD_METADATA['release_date']}).",
        "",
        "| Benchmark | Category | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B | Inkling2 Mini | Eval Track |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in OFFICIAL_MODEL_CARD_BASELINES:
        unit = "" if row["unit"] == "Elo" else "%"
        def _v(x: Any) -> str:
            return f"{x}" if unit == "" else f"{x:.1f}%"
        lines.append(
            f"| {row['name']} | {row['category']} | **{_v(row['qwen4_35b_a3b'])}** | "
            f"{_v(row['qwen38_flash_next'])} | {_v(row['qwen38_27b'])} | "
            f"{_v(row['inkling2_mini'])} | `{row['eval_track']}` |"
        )
    return "\n".join(lines) + "\n"


def render_head_to_head_markdown(
    raw_results: dict[str, dict[str, Any]],
    helix_results: dict[str, dict[str, Any]],
    *,
    suites: list[str],
    dry_run: bool = False,
) -> str:
    lines = [
        "# Qwen4-35B-A3B Model-Card vs Live Head-to-Head Benchmark Report",
        "",
        render_official_model_card_table().rstrip(),
        "",
        "## Head-to-Head Standardized Evaluation (Raw Qwen4 `:8000` vs HELIX Omni `:18080`)",
        "",
        "| Suite | Model-Card Qwen4 | Raw Qwen4 (`:8000`) | HELIX Omni (`:18080`) | HELIX vs Raw | Data Source |",
        "|---|---:|---:|---:|---:|---|",
    ]

    def _fmt(res: dict[str, Any] | None) -> str:
        if not res:
            return "—"
        if res.get("dry_run"):
            return f"dry-run ({res.get('total')} items)"
        sc = res.get("score_pct")
        if sc is None:
            return "—"
        return f"**{sc:.1f}%** ({res.get('passed')}/{res.get('total')})"

    for suite in suites:
        spec = EXECUTABLE_SUITE_SPECS[suite]
        mc = spec["model_card_baseline"]
        mc_str = f"{mc:.1f}%" if isinstance(mc, (int, float)) else "— (proxy)"
        r_res = raw_results.get(suite)
        h_res = helix_results.get(suite)
        if (
            r_res and h_res
            and not dry_run
            and isinstance(r_res.get("score_pct"), (int, float))
            and isinstance(h_res.get("score_pct"), (int, float))
        ):
            delta = f"{h_res['score_pct'] - r_res['score_pct']:+.1f} pp"
        else:
            delta = "—"
        prov = (r_res or h_res or {}).get("provenance", "—")
        lines.append(
            f"| {spec['display_name']} | {mc_str} | {_fmt(r_res)} | {_fmt(h_res)} | {delta} | `{prov}` |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Built-In CPU Self-Test (Zero Network, Zero GPU)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    # 1. Verify official model card table completeness (12 official benchmarks)
    assert len(OFFICIAL_MODEL_CARD_BASELINES) == 12, f"Expected 12 official benchmarks, got {len(OFFICIAL_MODEL_CARD_BASELINES)}"
    by_key = {r["key"]: r for r in OFFICIAL_MODEL_CARD_BASELINES}
    assert by_key["gpqa"]["qwen4_35b_a3b"] == 86.9
    assert by_key["deepswe_v1.1"]["qwen4_35b_a3b"] == 61.8
    assert by_key["aa_briefcase_v1.1"]["qwen4_35b_a3b"] == 1486

    # 2. Verify thinking-tag stripping & math grader
    assert grade_math_boxed("<think>Let me compute 1/30.</think>Therefore \\boxed{\\frac{2}{60}}.", "1/30")
    assert grade_math_boxed("Answer is \\boxed{34,650}.", "34650")
    assert not grade_math_boxed("Answer is \\boxed{34651}.", "34650")

    # 3. Verify multiple-choice grader (GPQA A-D & MMLU-Pro A-J)
    assert grade_multiple_choice("<think>C looks right</think>Final answer: \\boxed{C}", "C", valid_letters="ABCD")
    assert grade_multiple_choice("The determinant is 34, so option (F).", "F", valid_letters="ABCDEFGHIJ")
    assert not grade_multiple_choice("Final answer: \\boxed{A}", "B", valid_letters="ABCD")

    # 4. Verify HumanEval isolated subprocess grader
    he0 = BUILTIN_HUMANEVAL_ITEMS[0]
    good_code = (
        "```python\n"
        "def has_close_elements(numbers, threshold):\n"
        "    for i in range(len(numbers)):\n"
        "        for j in range(i + 1, len(numbers)):\n"
        "            if abs(numbers[i] - numbers[j]) < threshold:\n"
        "                return True\n"
        "    return False\n"
        "```\n"
    )
    ok, reason = grade_humaneval(he0["prompt"], good_code, he0["test"], he0["entry_point"])
    assert ok, f"HumanEval good solution failed: {reason}"
    bad_ok, _ = grade_humaneval(he0["prompt"], "```python\ndef has_close_elements(a, b): return False\n```", he0["test"], he0["entry_point"])
    assert not bad_ok, "HumanEval bad solution unexpectedly passed"

    # 5. Verify IFEval grader
    ok_json, _ = grade_ifeval_checks('{"model": "Qwen4-35B-A3B", "context_tokens": 1048576}', BUILTIN_IFEVAL_ITEMS[0]["checks"])
    assert ok_json
    ok_primes, _ = grade_ifeval_checks("[2, 3, 5, 7, 11]", BUILTIN_IFEVAL_ITEMS[6]["checks"])
    assert ok_primes
    bad_primes, _ = grade_ifeval_checks("[2, 3, 4, 7, 11]", BUILTIN_IFEVAL_ITEMS[6]["checks"])
    assert not bad_primes

    # 6. Verify BFCL tool-calling grader (single, parallel, abstention)
    ok_single, _ = grade_bfcl_calls(
        '[{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}]',
        BUILTIN_BFCL_ITEMS[0]["expected_calls"],
    )
    assert ok_single
    ok_abstain, _ = grade_bfcl_calls("[]", BUILTIN_BFCL_ITEMS[4]["expected_calls"])
    assert ok_abstain
    bad_abstain, _ = grade_bfcl_calls('[{"name": "restart_server", "arguments": {"host": "prod"}}]', BUILTIN_BFCL_ITEMS[4]["expected_calls"])
    assert not bad_abstain

    # 7. Verify URL normalization
    assert normalize_chat_url("http://192.168.68.63:18080") == "http://192.168.68.63:18080/v1/chat/completions"
    assert normalize_chat_url("http://192.168.68.63:8000/v1") == "http://192.168.68.63:8000/v1/chat/completions"
    assert normalize_chat_url(DEFAULT_RAW_URL) == DEFAULT_RAW_URL

    print("[self-test] ALL 7 ASSERTION GROUPS PASSED (0 network, 0 GPU).", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Official Qwen4-35B-A3B Model-Card Benchmark Harness & Head-to-Head Evaluator."
    )
    p.add_argument("--mode", choices=("raw", "helix", "both"), default="both", help="Which endpoint(s) to evaluate.")
    p.add_argument("--raw-url", default=DEFAULT_RAW_URL, help=f"Raw Qwen4 chat completions URL (default: {DEFAULT_RAW_URL})")
    p.add_argument("--helix-url", default=DEFAULT_GATEWAY_URL, help=f"HELIX Omni chat completions URL (default: {DEFAULT_GATEWAY_URL})")
    p.add_argument("--raw-model", default="Qwen/Qwen4-35B-A3B", help="Model name for raw Qwen4 endpoint.")
    p.add_argument("--helix-model", default="helix", help="Model name for HELIX Omni endpoint.")
    p.add_argument("--suites", default=",".join(DEFAULT_SUITES), help="Comma-separated suites to run.")
    p.add_argument("--limit", type=int, default=10, help="Max items per suite (0 = all available).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0 for determinism).")
    p.add_argument("--qwen4-thinking-defaults", action="store_true", help="Use Qwen4 model-card thinking sampling defaults (temp=1.0, top_p=0.95, top_k=20).")
    p.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default=None, help="Optional Qwen4 chat_template_kwargs.reasoning_effort.")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per item.")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    p.add_argument("--use-hf-datasets", action="store_true", help="Attempt to load datasets via HuggingFace `datasets` package if local JSONL is absent.")
    p.add_argument("--dry-run", action="store_true", help="Validate suites, baselines, and report formatting without calling remote endpoints.")
    p.add_argument("--health-check", action="store_true", help="Read-only probe of raw & HELIX endpoints and exit.")
    p.add_argument("--self-test", action="store_true", help="Run built-in CPU unit tests on graders and baselines and exit.")
    p.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help=f"JSON receipt output path (default: {DEFAULT_OUTPUT_PATH}).")
    p.add_argument("--markdown-out", default=None, help="Optional path to write the Markdown comparison report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.health_check:
        raw_h = probe_endpoint_health(args.raw_url)
        helix_h = probe_endpoint_health(args.helix_url)
        print(json.dumps({"raw": raw_h, "helix": helix_h}, indent=2))
        return 0 if (raw_h["alive"] or helix_h["alive"]) else 2

    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in EXECUTABLE_SUITE_SPECS:
            raise SystemExit(f"Unsupported suite '{s}'. Choose from: {', '.join(EXECUTABLE_SUITE_SPECS)}")

    temp = 1.0 if args.qwen4_thinking_defaults else args.temperature
    top_p = 0.95 if args.qwen4_thinking_defaults else None
    top_k = 20 if args.qwen4_thinking_defaults else None
    root = Path(__file__).resolve().parents[1]

    raw_results: dict[str, dict[str, Any]] = {}
    helix_results: dict[str, dict[str, Any]] = {}
    health_snapshot: dict[str, Any] = {}

    if not args.dry_run:
        if args.mode in ("raw", "both"):
            health_snapshot["raw"] = probe_endpoint_health(args.raw_url)
        if args.mode in ("helix", "both"):
            health_snapshot["helix"] = probe_endpoint_health(args.helix_url)

    def _make_caller(url: str, model: str) -> Callable[[str, str | None], ChatReply]:
        return lambda prompt, system: call_openai_compatible(
            url,
            model,
            prompt,
            system=system,
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            api_key=args.api_key,
            timeout_s=args.timeout,
        )

    if args.mode in ("raw", "both"):
        raw_caller = _make_caller(args.raw_url, args.raw_model)
        if not args.dry_run and not health_snapshot.get("raw", {}).get("alive"):
            print(f"[warn] Raw Qwen4 endpoint unreachable ({args.raw_url}): {health_snapshot.get('raw')}", file=sys.stderr)
        else:
            for s in suites:
                raw_results[s] = run_suite(
                    s, raw_caller, limit=args.limit, root=root,
                    use_hf_datasets=args.use_hf_datasets, dry_run=args.dry_run,
                )

    if args.mode in ("helix", "both"):
        helix_caller = _make_caller(args.helix_url, args.helix_model)
        if not args.dry_run and not health_snapshot.get("helix", {}).get("alive"):
            print(f"[warn] HELIX endpoint unreachable ({args.helix_url}): {health_snapshot.get('helix')}", file=sys.stderr)
        else:
            for s in suites:
                helix_results[s] = run_suite(
                    s, helix_caller, limit=args.limit, root=root,
                    use_hf_datasets=args.use_hf_datasets, dry_run=args.dry_run,
                )

    md_report = render_head_to_head_markdown(raw_results, helix_results, suites=suites, dry_run=args.dry_run)
    print("\n" + md_report, flush=True)

    receipt = {
        "schema_version": "qwen4_modelcard_bench_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "mode": args.mode,
        "limit": args.limit,
        "suites": suites,
        "sampling": {
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
        },
        "endpoints": {
            "raw_url": normalize_chat_url(args.raw_url),
            "raw_model": args.raw_model,
            "helix_url": normalize_chat_url(args.helix_url),
            "helix_model": args.helix_model,
            "health": health_snapshot,
        },
        "model_card_metadata": MODEL_CARD_METADATA,
        "official_model_card_baselines": OFFICIAL_MODEL_CARD_BASELINES,
        "results": {
            "raw": raw_results,
            "helix": helix_results,
        },
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[receipt] wrote {out_path}", flush=True)

    if args.markdown_out:
        md_path = Path(args.markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_report, encoding="utf-8")
        print(f"[markdown] wrote {md_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
