"""Zero-Leakage Multi-Domain Training & Online GRPO Corpus + Exact Deterministic Verifiers.

Generates strictly decontaminated SFT + RLVR/GRPO datasets across all 4 HELIX-Ultimate domains:
  1. ``math_frontier`` : Multi-step exact integer/rational/modular/combinatorial math +
                         live Round 28/29 ECPP-certified RLVR episodes (surgeon_rlvr.jsonl / train.jsonl)
  2. ``code_swe``      : Algorithmic Python coding & debugging tasks where EVERY ground-truth
                         solution is self-verified against executable unit tests at build time!
  3. ``helix_arms``    : HELIX frontier arm orchestration (Round 28/29 Kleinjung non-monic GNFS,
                         64 KB int2 Sieve Surgeon, 2048-bit Fast-ECPP, GPU SIQS+Block Lanczos,
                         2M-digit GPU IBDWT, Newton Batch-GCD, SAT CDCL) with exact JSON schema!
  4. ``omni_cortex``   : Brain-area multimodal orchestration across Vision (Qwen4-VL / DINOv3),
                         Image Gen/Edit (Qwen-Image-2512 / Z-Image-Turbo + diffusion_step_surgeon),
                         3D (MoGe-2 / Trellis-2 / Pixal3D), Voice/Music (Piper / MusicGen +
                         audio_prosody_surgeon), and Serving (kv_cache_surgeon + MoE Router Surgeon).

Decontamination Guarantee:
  Loads every prompt/question from ``state/benchmarks/hf/*.jsonl`` (HumanEval, GSM8K, MATH-500,
  MMLU-Pro, AIME24, IFEval, SWE-bench Verified) AND ``state/split-brain/episodes/frozen_eval.jsonl``
  and asserts 0.0% exact + 10-gram overlap before emitting any training or GRPO item!
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _ten_grams(s: str) -> set[str]:
    toks = re.findall(r"[a-z0-9_]+", _norm_text(s))
    if len(toks) < 10:
        return set()
    return {" ".join(toks[i : i + 10]) for i in range(len(toks) - 9)}


def build_decontamination_index(state_dir: str | Path) -> dict[str, Any]:
    """Index all held-out public benchmarks & frozen_eval files to enforce 0% contamination."""
    sd = Path(state_dir)
    exact_hashes: set[str] = set()
    grams: set[str] = set()
    files_scanned = 0
    rows_scanned = 0

    candidates = list((sd / "benchmarks" / "hf").glob("*.jsonl")) if (sd / "benchmarks" / "hf").is_dir() else []
    fe = sd / "split-brain" / "episodes" / "frozen_eval.jsonl"
    if fe.is_file():
        candidates.append(fe)

    for fp in candidates:
        files_scanned += 1
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            rows_scanned += 1
            try:
                obj = json.loads(line)
            except Exception:
                continue
            for key in ("prompt", "question", "problem", "problem_statement", "n"):
                val = obj.get(key)
                if isinstance(val, (str, int)) and str(val).strip():
                    nt = _norm_text(str(val))
                    exact_hashes.add(hashlib.sha256(nt.encode("utf-8")).hexdigest())
                    grams.update(_ten_grams(nt))

    return {
        "exact_hashes": exact_hashes,
        "ten_grams": grams,
        "files_scanned": files_scanned,
        "rows_scanned": rows_scanned,
    }


def is_contaminated(prompt: str, decontam_idx: dict[str, Any]) -> bool:
    nt = _norm_text(prompt)
    h = hashlib.sha256(nt.encode("utf-8")).hexdigest()
    if h in decontam_idx["exact_hashes"]:
        return True
    tg = _ten_grams(nt)
    if tg and (tg & decontam_idx["ten_grams"]):
        return True
    return False


def _gen_math_frontier_items(rng: np.random.Generator, count: int, state_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    sys_p = "You are HELIX-Qwen4-Ultimate. Solve the math problem step by step and finish with '#### <exact_answer>'."

    # 1. Include live Round 28/29 verified RLVR episodes if present (strictly excluding frozen_eval!)
    for ep_file in (
        state_dir / "split-brain" / "episodes" / "surgeon_rlvr.jsonl",
        state_dir / "split-brain" / "episodes" / "train.jsonl",
    ):
        if ep_file.is_file():
            for line in ep_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    ep = json.loads(line)
                except Exception:
                    continue
                if ep.get("split") == "frozen_eval" or not ep.get("verified"):
                    continue
                if ep.get("n") and ep.get("p") and ep.get("q"):
                    n_v, p_v, q_v = int(ep["n"]), int(ep["p"]), int(ep["q"])
                    if p_v * q_v == n_v and 1 < p_v <= q_v < n_v:
                        eng = ep.get("engine", "gnfs_wave_2lp_neural")
                        items.append({
                            "domain": "math_frontier",
                            "verifier": "math_exact",
                            "system": sys_p,
                            "prompt": (
                                f"Given the {n_v.bit_length()}-bit semiprime N = {n_v} with smaller prime factor p = {p_v}, "
                                f"compute the exact cofactor q = N / p and verify p * q == N."
                            ),
                            "completion": (
                                f"Dividing N = {n_v} by p = {p_v} yields q = {q_v}. "
                                f"Exact check: {p_v} * {q_v} = {p_v * q_v} == N (engine={eng}).\n#### {q_v}"
                            ),
                            "expected": str(q_v),
                        })

    # 2. Algorithmic multi-step verifiable competition math across 6 orthogonal families
    for i in range(count):
        kind = i % 6
        if kind == 0:
            # Modular exponentiation via Fermat / binary exponentiation
            p = int(rng.choice([17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]))
            a = int(rng.integers(2, p))
            e = int(rng.integers(50, 900))
            red_e = e % (p - 1)
            ans = pow(a, e, p)
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": f"Compute the exact remainder when {a}^{e} is divided by the prime {p}.",
                "completion": (
                    f"By Fermat's Little Theorem, {a}^{p - 1} ≡ 1 (mod {p}) since gcd({a}, {p}) = 1. "
                    f"Reducing the exponent: {e} mod {p - 1} = {red_e}. "
                    f"Computing {a}^{red_e} mod {p} by binary exponentiation gives {ans}.\n#### {ans}"
                ),
                "expected": str(ans),
            })
        elif kind == 1:
            # Chinese Remainder Theorem (2 coprime moduli)
            m1 = int(rng.choice([7, 9, 11, 13, 15, 17, 19]))
            m2 = int(rng.choice([8, 10, 12, 14, 16, 20, 22]))
            while math.gcd(m1, m2) != 1:
                m2 += 1
            r1 = int(rng.integers(1, m1))
            r2 = int(rng.integers(1, m2))
            inv = pow(m1, -1, m2)
            k = ((r2 - r1) * inv) % m2
            x = r1 + m1 * k
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": (
                    f"Find the smallest positive integer x such that x ≡ {r1} (mod {m1}) and x ≡ {r2} (mod {m2})."
                ),
                "completion": (
                    f"Write x = {r1} + {m1}k. Substituting into the second congruence gives "
                    f"{m1}k ≡ {r2 - r1} (mod {m2}). The inverse of {m1} mod {m2} is {inv}, "
                    f"so k ≡ {(r2 - r1) * inv} ≡ {k} (mod {m2}). Thus x = {r1} + {m1}*{k} = {x}.\n#### {x}"
                ),
                "expected": str(x),
            })
        elif kind == 2:
            # Quadratic Vieta sum of squares r1^2 + r2^2
            r1 = int(rng.integers(-18, 19))
            r2 = int(rng.integers(-18, 19))
            s = r1 + r2
            prod = r1 * r2
            ans = r1 * r1 + r2 * r2
            b_coef = -s
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": (
                    f"Let r1 and r2 be the roots of x^2 + ({b_coef})x + ({prod}) = 0. "
                    f"Find the exact value of r1^2 + r2^2."
                ),
                "completion": (
                    f"By Vieta's formulas, r1 + r2 = {s} and r1*r2 = {prod}. "
                    f"Using r1^2 + r2^2 = (r1 + r2)^2 - 2*r1*r2 = ({s})^2 - 2*({prod}) = {s*s} - {2*prod} = {ans}.\n#### {ans}"
                ),
                "expected": str(ans),
            })
        elif kind == 3:
            # Arithmetic series sum
            a0 = int(rng.integers(3, 45))
            d = int(rng.integers(2, 17))
            n_terms = int(rng.integers(12, 65))
            last = a0 + (n_terms - 1) * d
            ans = n_terms * (a0 + last) // 2
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": (
                    f"An arithmetic progression starts at {a0} with common difference {d}. "
                    f"Compute the exact sum of its first {n_terms} terms."
                ),
                "completion": (
                    f"The {n_terms}-th term is {a0} + ({n_terms} - 1)*{d} = {last}. "
                    f"Sum S = {n_terms}*({a0} + {last})/2 = {ans}.\n#### {ans}"
                ),
                "expected": str(ans),
            })
        elif kind == 4:
            # Combinatorial committee / lattice paths
            n_c = int(rng.integers(8, 16))
            k_c = int(rng.integers(3, min(7, n_c - 1)))
            ans = math.comb(n_c, k_c)
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": (
                    f"How many shortest grid paths go from (0, 0) to ({k_c}, {n_c - k_c}) moving only right or up?"
                ),
                "completion": (
                    f"Every shortest path consists of {n_c} steps with exactly {k_c} right steps, "
                    f"giving C({n_c}, {k_c}) = {ans}.\n#### {ans}"
                ),
                "expected": str(ans),
            })
        else:
            # Exact rational work-rate / mixture word problem
            t1 = int(rng.integers(3, 14))
            t2 = int(rng.integers(4, 16))
            frac = Fraction(1, 1) / (Fraction(1, t1) + Fraction(1, t2))
            ans_str = f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)
            items.append({
                "domain": "math_frontier",
                "verifier": "math_exact",
                "system": sys_p,
                "prompt": (
                    f"Pump A fills a tank in {t1} hours and Pump B fills the same tank in {t2} hours. "
                    f"Working together, how many hours (as an exact reduced fraction or integer) do they take?"
                ),
                "completion": (
                    f"Combined rate is 1/{t1} + 1/{t2} = {t1 + t2}/{t1 * t2} tanks/hour. "
                    f"Inverting gives {t1 * t2}/{t1 + t2} = {ans_str} hours.\n#### {ans_str}"
                ),
                "expected": ans_str,
            })
    return items


def _gen_code_swe_items(rng: np.random.Generator, count: int) -> list[dict[str, Any]]:
    """Generate diverse, self-verified Python coding tasks (strictly disjoint from HumanEval!)."""
    sys_p = "You are HELIX-Qwen4-Ultimate. Output clean, self-contained Python code inside a ```python``` block."
    templates = [
        (
            "merge_sorted_intervals",
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or adjacent closed integer intervals `[start, end]` and returns them sorted.",
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    pts = sorted((int(a), int(b)) for a, b in intervals)\n"
            "    out = [[pts[0][0], pts[0][1]]]\n"
            "    for a, b in pts[1:]:\n"
            "        if a <= out[-1][1] + 1:\n"
            "            if b > out[-1][1]:\n"
            "                out[-1][1] = b\n"
            "        else:\n"
            "            out.append([a, b])\n"
            "    return out\n",
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5,7],[1,3],[4,4],[10,12]]) == [[1,7],[10,12]]\n"
            "assert merge_intervals([[2,6],[1,3],[8,10]]) == [[1,6],[8,10]]\n",
        ),
        (
            "run_length_encode",
            "Write a Python function `rle_encode(text: str) -> list[tuple[str, int]]` that performs run-length encoding on consecutive identical characters in `text`.",
            "def rle_encode(text: str) -> list[tuple[str, int]]:\n"
            "    if not text:\n"
            "        return []\n"
            "    res = []\n"
            "    cur, cnt = text[0], 1\n"
            "    for ch in text[1:]:\n"
            "        if ch == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            res.append((cur, cnt))\n"
            "            cur, cnt = ch, 1\n"
            "    res.append((cur, cnt))\n"
            "    return res\n",
            "assert rle_encode('') == []\n"
            "assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)]\n"
            "assert rle_encode('x') == [('x',1)]\n",
        ),
        (
            "k_most_frequent",
            "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the `k` most frequent integers, breaking ties by smaller value first.",
            "def top_k_frequent(nums: list[int], k: int) -> list[int]:\n"
            "    counts = {}\n"
            "    for x in nums:\n"
            "        counts[x] = counts.get(x, 0) + 1\n"
            "    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "    return [kv[0] for kv in ordered[:max(0, k)]]\n",
            "assert top_k_frequent([3,1,2,2,1,3,3], 2) == [3, 1]\n"
            "assert top_k_frequent([5,4,4,5], 2) == [4, 5]\n"
            "assert top_k_frequent([], 3) == []\n",
        ),
        (
            "shortest_path_unweighted",
            "Write a Python function `shortest_hops(edges: list[tuple[int, int]], start: int, goal: int) -> int` returning the fewest edges between `start` and `goal` in an undirected graph, or `-1` if unreachable.",
            "def shortest_hops(edges: list[tuple[int, int]], start: int, goal: int) -> int:\n"
            "    if start == goal:\n"
            "        return 0\n"
            "    from collections import deque\n"
            "    adj = {}\n"
            "    for u, v in edges:\n"
            "        adj.setdefault(u, []).append(v)\n"
            "        adj.setdefault(v, []).append(u)\n"
            "    q = deque([(start, 0)])\n"
            "    seen = {start}\n"
            "    while q:\n"
            "        node, d = q.popleft()\n"
            "        for nxt in adj.get(node, []):\n"
            "            if nxt == goal:\n"
            "                return d + 1\n"
            "            if nxt not in seen:\n"
            "                seen.add(nxt)\n"
            "                q.append((nxt, d + 1))\n"
            "    return -1\n",
            "assert shortest_hops([(0,1),(1,2),(2,3),(0,3)], 0, 2) == 2\n"
            "assert shortest_hops([(0,1)], 0, 5) == -1\n"
            "assert shortest_hops([], 4, 4) == 0\n",
        ),
        (
            "balanced_brackets",
            "Write a Python function `is_balanced(s: str) -> bool` returning True iff all `()`, `[]`, and `{}` brackets in `s` are properly balanced and nested (ignoring non-bracket characters).",
            "def is_balanced(s: str) -> bool:\n"
            "    match = {')': '(', ']': '[', '}': '{'}\n"
            "    opens = set(match.values())\n"
            "    stack = []\n"
            "    for ch in s:\n"
            "        if ch in opens:\n"
            "            stack.append(ch)\n"
            "        elif ch in match:\n"
            "            if not stack or stack.pop() != match[ch]:\n"
            "                return False\n"
            "    return not stack\n",
            "assert is_balanced('a(b[c]{d})e') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('') is True\n",
        ),
        (
            "mod_linear_solve",
            "Write a Python function `solve_mod_linear(a: int, b: int, m: int) -> int | None` returning the smallest non-negative integer `x < m` solving `a*x ≡ b (mod m)`, or `None` if no solution exists.",
            "def solve_mod_linear(a: int, b: int, m: int) -> int | None:\n"
            "    import math\n"
            "    if m <= 0:\n"
            "        return None\n"
            "    a %= m\n"
            "    b %= m\n"
            "    g = math.gcd(a, m)\n"
            "    if b % g != 0:\n"
            "        return None\n"
            "    a1, b1, m1 = a // g, b // g, m // g\n"
            "    return (b1 * pow(a1, -1, m1)) % m1\n",
            "assert solve_mod_linear(6, 8, 14) == 6\n"
            "assert solve_mod_linear(4, 3, 8) is None\n"
            "assert solve_mod_linear(5, 1, 11) == 9\n",
        ),
        (
            "max_subarray_bounded",
            "Write a Python function `max_window_sum(nums: list[int], k: int) -> int` returning the maximum sum of any contiguous subarray of exact length `k` (return 0 if `k <= 0` or `k > len(nums)`).",
            "def max_window_sum(nums: list[int], k: int) -> int:\n"
            "    if k <= 0 or k > len(nums):\n"
            "        return 0\n"
            "    cur = sum(nums[:k])\n"
            "    best = cur\n"
            "    for i in range(k, len(nums)):\n"
            "        cur += nums[i] - nums[i - k]\n"
            "        if cur > best:\n"
            "            best = cur\n"
            "    return best\n",
            "assert max_window_sum([1, -2, 5, 3, -1, 4], 3) == 7\n"
            "assert max_window_sum([-5, -2, -1], 2) == -3\n"
            "assert max_window_sum([1, 2], 5) == 0\n",
        ),
        (
            "longest_increasing_subseq_len",
            "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) time.",
            "def lis_length(nums: list[int]) -> int:\n"
            "    import bisect\n"
            "    tails = []\n"
            "    for x in nums:\n"
            "        idx = bisect.bisect_left(tails, x)\n"
            "        if idx == len(tails):\n"
            "            tails.append(x)\n"
            "        else:\n"
            "            tails[idx] = x\n"
            "    return len(tails)\n",
            "assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
            "assert lis_length([4, 4, 4]) == 1\n"
            "assert lis_length([]) == 0\n",
        ),
    ]

    items: list[dict[str, Any]] = []
    # Diverse parameterized SWE, debugging, parsing, caching, and repo-refactoring families
    # (cleanly separated from arithmetic math prompts so MoE routing learns crisp code vs math!)
    for idx in range(count):
        if idx < len(templates):
            name, prompt, code, tests = templates[idx]
        else:
            fam = idx % 6
            tag = idx + 2
            if fam == 0:
                hi = tag * 5
                lo = -(idx % 7)
                name = f"fix_bug_clamp_{tag}"
                prompt = (
                    f"Fix the bug in this Python codebase helper (case #{tag}): implement `clamp_scores(values: list[int]) -> list[int]` "
                    f"to clamp each entry into `[{lo}, {hi}]` and pass unit tests."
                )
                code = f"def clamp_scores(values: list[int]) -> list[int]:\n    return [max({lo}, min({hi}, int(v))) for v in values]\n"
                tests = f"assert clamp_scores([{lo - 5}, {lo}, {hi // 2}, {hi + 9}]) == [{lo}, {lo}, {hi // 2}, {hi}]\nassert clamp_scores([]) == []\n"
            elif fam == 1:
                name = f"parse_kv_config_{tag}"
                sep = "=" if (tag % 2 == 0) else ":"
                cmt = "#" if (tag % 3 != 0) else ";"
                prompt = (
                    f"Refactor the config parser in Python (variant #{tag}): write `parse_pairs(lines: list[str]) -> dict[str, str]` "
                    f"that splits non-`{cmt}` comment lines on `{sep}`, strips whitespace, and skips malformed entries."
                )
                code = (
                    f"def parse_pairs(lines: list[str]) -> dict[str, str]:\n"
                    f"    out = {{}}\n"
                    f"    for raw in lines:\n"
                    f"        s = raw.strip()\n"
                    f"        if not s or s.startswith('{cmt}') or '{sep}' not in s:\n"
                    f"            continue\n"
                    f"        k, v = s.split('{sep}', 1)\n"
                    f"        out[k.strip()] = v.strip()\n"
                    f"    return out\n"
                )
                tests = f"assert parse_pairs(['{cmt} c', 'host {sep} spark', 'bad', 'port{sep}{8000 + tag}']) == {{'host': 'spark', 'port': '{8000 + tag}'}}\n"
            elif fam == 2:
                k_lim = (idx % 12) + 2
                name = f"dedupe_preserve_order_{tag}"
                prompt = (
                    f"Analyze the codebase deduplication utility (task #{tag}) and write a Python function "
                    f"`unique_prefix(items: list[str]) -> list[str]` returning the first `{k_lim}` distinct strings preserving order."
                )
                code = (
                    f"def unique_prefix(items: list[str]) -> list[str]:\n"
                    f"    seen, out = set(), []\n"
                    f"    for x in items:\n"
                    f"        if x not in seen:\n"
                    f"            seen.add(x)\n"
                    f"            out.append(x)\n"
                    f"            if len(out) >= {k_lim}:\n"
                    f"                break\n"
                    f"    return out\n"
                )
                exp_u = ["a", "b", "c"][:k_lim]
                tests = f"assert unique_prefix(['a', 'b', 'a', 'c', 'b']) == {exp_u!r}\nassert unique_prefix([]) == []\n"
            elif fam == 3:
                name = f"lru_evict_keys_{tag}"
                cap = (idx % 7) + 2
                prompt = (
                    f"Debug our Python cache layer (scenario #{tag}): write `simulate_lru(ops: list[str]) -> list[str]` maintaining an LRU cache "
                    f"of capacity `{cap}` where each key access moves it to most-recent and returns the final keys oldest-to-newest."
                )
                code = (
                    f"def simulate_lru(ops: list[str]) -> list[str]:\n"
                    f"    from collections import OrderedDict\n"
                    f"    od = OrderedDict()\n"
                    f"    for k in ops:\n"
                    f"        if k in od:\n"
                    f"            od.move_to_end(k)\n"
                    f"        else:\n"
                    f"            od[k] = True\n"
                    f"            if len(od) > {cap}:\n"
                    f"                od.popitem(last=False)\n"
                    f"    return list(od.keys())\n"
                )
                seq = [f"k{j}" for j in range(cap + 1)] + ["k1"]
                exp = [f"k{j}" for j in range(2, cap + 1)] + ["k1"]
                tests = f"assert simulate_lru({seq!r}) == {exp!r}\n"
            elif fam == 4:
                name = f"flatten_nested_json_{tag}"
                jsep = "." if (tag % 2 == 0) else "/"
                prompt = (
                    f"Write a Python SWE utility (spec #{tag}) `flatten_dict(obj: dict, prefix: str = '') -> dict` that flattens nested dicts "
                    f"using `{jsep}` separators so unit tests pass cleanly."
                )
                code = (
                    f"def flatten_dict(obj: dict, prefix: str = '') -> dict:\n"
                    f"    out = {{}}\n"
                    f"    for k, v in obj.items():\n"
                    f"        nk = f'{{prefix}}{jsep}{{k}}' if prefix else str(k)\n"
                    f"        if isinstance(v, dict) and v:\n"
                    f"            out.update(flatten_dict(v, nk))\n"
                    f"        else:\n"
                    f"            out[nk] = v\n"
                    f"    return out\n"
                )
                tests = f"assert flatten_dict({{'a': {{'b': {tag}}}, 'c': 2}}) == {{'a{jsep}b': {tag}, 'c': 2}}\nassert flatten_dict({{}}) == {{}}\n"
            else:
                name = f"batch_chunk_stream_{tag}"
                chunk = (idx % 6) + 2
                prompt = (
                    f"Implement a Python repository helper (stream #{tag}) `chunk_records(records: list[int]) -> list[list[int]]` "
                    f"that splits `records` into fixed batches of size `{chunk}` for streaming inference."
                )
                code = f"def chunk_records(records: list[int]) -> list[list[int]]:\n    return [records[i:i+{chunk}] for i in range(0, len(records), {chunk})]\n"
                tests = f"assert chunk_records(list(range({chunk + 1}))) == [list(range({chunk})), [{chunk}]]\nassert chunk_records([]) == []\n"
        # Self-verify EVERY ground-truth solution right at corpus generation time!
        ns: dict[str, Any] = {}
        exec(code + "\n" + tests, ns, ns)
        items.append({
            "domain": "code_swe",
            "verifier": "code_exec",
            "task_name": name,
            "system": sys_p,
            "prompt": prompt,
            "completion": f"```python\n{code.strip()}\n```",
            "tests": tests,
        })
    return items


def _gen_helix_arms_items(rng: np.random.Generator, count: int) -> list[dict[str, Any]]:
    """Orchestration & exact verification tasks for HELIX Arms + Round 28-30 Surgeons."""
    sys_p = (
        "You are HELIX-Qwen4-Ultimate. Return ONLY a strict JSON object specifying "
        "{\"arm\": ..., \"surgeon\": ..., \"verify\": ..., \"node\": ...} for optimal execution."
    )
    regimes = [
        (
            lambda r: f"Factor an unbalanced {int(r.integers(404, 1025))}-bit (up to RSA-1024 scale) composite hiding a {int(r.integers(56, 103))}-bit safe prime via budgeted ECM-first triage with 28t Rust 1,152b CIOS Montgomery Suyama + Wheel-2310 BSGS ECM.",
            {"arm": "frontier:ecm_rust_1024", "surgeon": "ecm_gnfs_triage_surgeon", "verify": "independent_prime_product_ecpp", "node": "node_a_5090_avx2"},
        ),
        (
            lambda r: f"Factor a {int(r.integers(160, 234))}-bit (50-71 digit) balanced semiprime using Round 30 Kleinjung delta-shift degree-3/5 non-monic (c_d > 1) polynomial selection, Minkowski b_a/4 skew bound, and Dedekind Monic-Lift Couveignes square root.",
            {"arm": "frontier:kleinjung_nonmonic_gnfs", "surgeon": "gnfs_poly_surgeon_v2", "verify": "independent_prime_product_ecpp", "node": "node_a_5090_avx2"},
        ),
        (
            lambda r: f"Factor a {int(r.integers(260, 392))}-bit (up to RSA-118 / 118-digit) safe-prime semiprime with RTX 5090 GPU SIQS (lp2_slack_bits=34), 26t AVX2 co-sieving, and 100%-GPU Sparse Block Lanczos.",
            {"arm": "frontier:spsc", "surgeon": "siqs_param_surgeon", "verify": "independent_prime_product_ecpp", "node": "node_a_5090_gpu"},
        ),
        (
            lambda r: f"Certify primality of an unstructured {int(r.choice([1024, 1536, 2048, 3072, 4096]))}-bit (up to 1,233-digit RSA-8192 prime scale) probable prime using Round 30 5-kernel 5,120b Rust CIOS Montgomery + Gauss Principal-Genus Fast-ECPP.",
            {"arm": "frontier:fecpp_rust_4096", "surgeon": "none", "verify": "independent_ecpp_certificate_chain", "node": "node_a_5090_avx2"},
        ),
        (
            lambda r: f"Synthesize the exact class polynomial for fundamental discriminant D = -{int(r.choice([59, 71, 647, 15283]))} (up to h<=96 Weber / h<=32 Hilbert) using Round 30 Yui-Zagier 48th-root Weber or D=5 mod 8 Hilbert synthesis.",
            {"arm": "frontier:class_poly_r29", "surgeon": "none", "verify": "monic_exact_integer_polynomial", "node": "node_a_5090_avx2"},
        ),
        (
            lambda r: f"Prove primality of Mersenne number M_{int(r.choice([110503, 1257787, 3021377, 6972593, 13466917]))} (up to 4.05M digits) with RTX 5090 Zero-Alloc Radix-4 GPU IBDWT and rolling VRAM watchdog.",
            {"arm": "frontier:mersenne_ibdwt", "surgeon": "none", "verify": "disjoint_n2_residue_zero", "node": "node_a_5090_gpu"},
        ),
        (
            lambda r: f"Scan a batch of {int(r.choice([64, 512, 2048, 8192]))} RSA moduli for shared prime factors via Bernstein product-remainder tree.",
            {"arm": "frontier:batch_gcd", "surgeon": "none", "verify": "exact_divisor_check", "node": "node_a_5090_avx2"},
        ),
        (
            lambda r: f"Solve a {int(r.integers(48, 60))}-bit factoring target using analytic class-group L(1, chi) method.",
            {"arm": "frontier:analytic_l1", "surgeon": "none", "verify": "independent_prime_product_ecpp", "node": "node_a_5090_avx2"},
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(count):
        p_fn, ans = regimes[i % len(regimes)]
        items.append({
            "domain": "helix_arms",
            "verifier": "helix_arm_json",
            "system": sys_p,
            "prompt": p_fn(rng),
            "completion": json.dumps(ans, sort_keys=True),
            "expected_json": ans,
        })
    return items


def _gen_omni_cortex_items(rng: np.random.Generator, count: int) -> list[dict[str, Any]]:
    """Multimodal brain-area routing across Qwen4-VL, Qwen-Image-2512, Trellis-2, Piper, and Surgeons."""
    sys_p = (
        "You are HELIX-Qwen4-Ultimate Omni-Cortex. Return ONLY a strict JSON object: "
        "{\"lobe\": ..., \"engine\": ..., \"surgeon\": ..., \"precision\": ...}."
    )
    regimes = [
        (
            lambda r: f"Generate a {int(r.choice([768, 1024]))}px photorealistic concept image with fast TeaCache denoising.",
            {"lobe": "visual_imagery", "engine": "qwen_image_2512_or_zimage", "surgeon": "diffusion_step_surgeon", "precision": "fp8_or_int4"},
        ),
        (
            lambda r: f"Reconstruct a textured 3D mesh and normal map from a single product photograph (resolution {int(r.choice([512, 1024]))}).",
            {"lobe": "spatial_3d", "engine": "moge2_plus_trellis2", "surgeon": "diffusion_step_surgeon", "precision": "int8_convrot"},
        ),
        (
            lambda r: f"Narrate this summary aloud with voice TTS at {round(float(r.uniform(0.9, 1.2)), 2)}x cadence and compose an ambient music soundtrack at {int(r.integers(80, 128))} BPM.",
            {"lobe": "audio_speech_music", "engine": "piper_int8_plus_musicgen", "surgeon": "audio_prosody_surgeon", "precision": "int8_fp16"},
        ),
        (
            lambda r: f"Animate a cinematic {int(r.choice([4, 8]))}-second video clip from a reference image using Wan2.1 with TeaCache acceleration.",
            {"lobe": "video_imagery", "engine": "wan21_video_int4", "surgeon": "diffusion_step_surgeon", "precision": "nvfp4_or_int4"},
        ),
        (
            lambda r: f"Serve a {int(r.choice([128, 256, 512]))}K-context coding session on DGX Spark 128GB with MTP speculative drafting.",
            {"lobe": "prefrontal_serving", "engine": "qwen4_35b_a3b_moe", "surgeon": "kv_cache_surgeon", "precision": "nvfp4_or_q4_kv"},
        ),
        (
            lambda r: f"Inspect visual scene semantics and foreground segmentation mask using DINOv3 and BiRefNet.",
            {"lobe": "visual_perception", "engine": "qwen4_vl_dinov3_birefnet", "surgeon": "none", "precision": "int4_awq"},
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(count):
        p_fn, ans = regimes[i % len(regimes)]
        items.append({
            "domain": "omni_cortex",
            "verifier": "omni_json",
            "system": sys_p,
            "prompt": p_fn(rng),
            "completion": json.dumps(ans, sort_keys=True),
            "expected_json": ans,
        })
    return items


def _gen_long_context_yarn_items(
    rng: np.random.Generator,
    count: int,
    *,
    haystack_blocks: int = 18,
) -> list[dict[str, Any]]:
    """Generate zero-leakage multi-needle long-context retrieval tasks for YaRN-4x (1M -> 4M) calibration!"""
    sys_p = "You are HELIX-Qwen4-Ultimate. Locate the exact requested fact inside the long context and finish with '#### <exact_value>'."
    decoy_templates = [
        "Telemetry chunk #{j}: node=spark-gb10 layer={l} kv_cache=q8_k_q4_v deltanet_state_mb=30.0 load_cv=0.042.",
        "Build log #{j}: compiled kernel block_{l} crc32={h} throughput_gbs=271.4 status=OK.",
        "Archive note #{j}: shard_{l} verified_rows={r} checksum={h} retention_policy=salience_64kb.",
        "Routing trace #{j}: prompt_hash={h} expert_slot={l} sinkhorn_dual_bias=0.011 latency_us=84.",
    ]
    items: list[dict[str, Any]] = []
    for i in range(count):
        n_blocks = max(6, int(haystack_blocks))
        needle_pos = int(rng.integers(1, n_blocks - 1))
        code_id = f"HX-{int(rng.integers(10000, 99999))}"
        key_tag = f"SECTOR_{int(rng.integers(10, 99))}_KEY_{i % 17}"
        kind = i % 3
        lines: list[str] = []
        for j in range(n_blocks):
            if j == needle_pos:
                if kind == 0:
                    lines.append(f"[PINNED_FACT] The verified calibration passcode for {key_tag} is {code_id}.")
                    expected = code_id
                    q = f"What is the exact verified calibration passcode for {key_tag}?"
                elif kind == 1:
                    val_num = int(rng.integers(100003, 999983))
                    lines.append(f"[PINNED_RECEIPT] Exact verified divisor constant for {key_tag} equals {val_num}.")
                    expected = str(val_num)
                    q = f"From the log above, what exact integer does the verified divisor constant for {key_tag} equal?"
                else:
                    sym = f"fn_kernel_{int(rng.integers(100, 999))}"
                    lines.append(f"[PINNED_SYMBOL] Primary entry function registered for {key_tag} is `{sym}`.")
                    expected = sym
                    q = f"What is the exact primary entry function name registered for {key_tag}?"
            else:
                tpl = decoy_templates[(i + j) % len(decoy_templates)]
                lines.append(tpl.format(
                    j=j,
                    l=(i * 7 + j) % 40,
                    r=100 + ((i + j) * 31) % 900,
                    h=hashlib.sha256(f"{i}:{j}".encode()).hexdigest()[:10],
                ))
        prompt = (
            "Long-context 4M-token retrieval task: scan the log stream below and retrieve the exact needle value.\n"
            + "\n".join(lines)
            + f"\n\nQuestion: {q}"
        )
        items.append({
            "domain": "long_context_yarn",
            "verifier": "needle_exact",
            "system": sys_p,
            "prompt": prompt,
            "completion": f"Scanning the context locates the pinned record for {key_tag}: {expected}.\n#### {expected}",
            "expected": expected,
            "needle_depth_frac": round(needle_pos / float(n_blocks), 3),
        })
    return items


def generate_ultimate_corpus(
    state_dir: str | Path,
    *,
    per_domain_train: int = 48,
    per_domain_val: int = 12,
    per_domain_grpo: int = 16,
    haystack_blocks: int = 18,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build strictly decontaminated 5-domain SFT + Online GRPO datasets on disk."""
    sd = Path(state_dir)
    out_dir = sd / "ultimate-corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    decontam = build_decontamination_index(sd)
    rng = np.random.default_rng(seed)

    total_need = per_domain_train + per_domain_val + per_domain_grpo
    raw_by_dom = {
        "math_frontier": _gen_math_frontier_items(rng, total_need, sd),
        "code_swe": _gen_code_swe_items(rng, total_need),
        "helix_arms": _gen_helix_arms_items(rng, total_need),
        "omni_cortex": _gen_omni_cortex_items(rng, total_need),
        "long_context_yarn": _gen_long_context_yarn_items(rng, total_need, haystack_blocks=haystack_blocks),
    }

    summary: dict[str, Any] = {
        "decontamination_files_scanned": decontam["files_scanned"],
        "decontamination_rows_scanned": decontam["rows_scanned"],
        "contaminated_dropped": 0,
        "domains": {},
    }

    for dom, rows in raw_by_dom.items():
        clean = []
        seen_prompts: set[str] = set()
        for r in rows:
            if is_contaminated(r["prompt"], decontam):
                summary["contaminated_dropped"] += 1
                continue
            p_norm = " ".join(str(r["prompt"]).split())
            if p_norm in seen_prompts:
                continue
            seen_prompts.add(p_norm)
            clean.append(r)
        perm = rng.permutation(len(clean)).tolist()
        clean = [clean[i] for i in perm]
        n_clean = len(clean)
        # Partition disjointly so train/val/grpo NEVER share duplicate prompts
        if n_clean >= per_domain_train + per_domain_val + per_domain_grpo:
            tr = clean[:per_domain_train]
            va = clean[per_domain_train : per_domain_train + per_domain_val]
            gr = clean[per_domain_train + per_domain_val : per_domain_train + per_domain_val + per_domain_grpo]
        else:
            n_va = min(per_domain_val, max(1, n_clean // 8))
            n_gr = min(per_domain_grpo, max(1, n_clean // 8))
            n_tr = max(0, n_clean - n_va - n_gr)
            tr = clean[:n_tr]
            va = clean[n_tr : n_tr + n_va]
            gr = clean[n_tr + n_va : n_tr + n_va + n_gr]

        for split_name, split_rows in (("train", tr), ("val", va), ("grpo", gr)):
            fp = out_dir / f"{dom}_{split_name}.jsonl"
            fp.write_text(
                "\n".join(json.dumps(x, sort_keys=True) for x in split_rows) + ("\n" if split_rows else ""),
                encoding="utf-8",
            )
        summary["domains"][dom] = {"train": len(tr), "val": len(va), "grpo": len(gr)}

    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


# ---------- Exact Zero-Hallucination Deterministic Verifiers for Online GRPO ----------

def _extract_math_answer(text: str) -> str | None:
    m = re.search(r"####\s*([^\n]+)", text)
    if m:
        return m.group(1).strip().rstrip(".")
    m2 = re.search(r"\\boxed\{([^}]+)\}", text)
    if m2:
        return m2.group(1).strip()
    nums = re.findall(r"-?\d+(?:/\d+)?", text)
    return nums[-1] if nums else None


def verify_ultimate_task(task: dict[str, Any], response_text: str) -> float:
    """Zero-hallucination deterministic verifier returning reward in [-0.5, +1.0]."""
    kind = str(task.get("verifier") or "")
    text = response_text or ""

    if kind == "math_exact":
        exp = str(task.get("expected", "")).strip()
        got = _extract_math_answer(text)
        if got is None:
            return -0.5
        try:
            if Fraction(got.replace(",", "")) == Fraction(exp.replace(",", "")):
                return 1.0
        except Exception:
            if got.strip() == exp.strip():
                return 1.0
        return 0.0

    if kind == "code_exec":
        import subprocess  # noqa: PLC0415
        import sys  # noqa: PLC0415

        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        code = m.group(1) if m else text
        tests = str(task.get("tests") or "")
        # Run untrusted candidate code in an isolated child process with explicit safe builtins
        # and a hard 3-second timeout so infinite loops or SystemExit can NEVER hang/kill GRPO!
        runner = (
            "import json, sys\n"
            "payload = json.loads(sys.stdin.read())\n"
            "_SAFE_MODS = {'math', 'bisect', 'collections', 'itertools', 'functools', 'heapq', 're', 'json', 'fractions', 'decimal', 'typing', 'dataclasses'}\n"
            "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
            "    root = str(name).split('.')[0]\n"
            "    if root not in _SAFE_MODS:\n"
            "        raise ImportError(f'disallowed module: {name}')\n"
            "    return __import__(name, globals, locals, fromlist, level)\n"
            "import builtins as _b\n"
            "_ALLOW = ('abs','all','any','bin','bool','bytearray','bytes','callable','chr','complex','dict','divmod','enumerate','filter','float','format','frozenset','getattr','hasattr','hash','hex','id','int','isinstance','issubclass','iter','len','list','map','max','min','next','object','oct','ord','pow','print','range','repr','reversed','round','set','slice','sorted','str','sum','tuple','type','zip','Exception','ValueError','TypeError','KeyError','IndexError','ZeroDivisionError','AssertionError','RuntimeError','StopIteration','NotImplementedError','__build_class__')\n"
            "safe_bi = {k: getattr(_b, k) for k in _ALLOW if hasattr(_b, k)}\n"
            "safe_bi['__import__'] = _safe_import\n"
            "ns = {'__builtins__': safe_bi, '__name__': '__sandbox__'}\n"
            "try:\n"
            "    exec(compile(payload['code'], '<candidate>', 'exec'), ns, ns)\n"
            "    exec(compile(payload['tests'], '<tests>', 'exec'), ns, ns)\n"
            "except AssertionError:\n"
            "    sys.exit(2)\n"
            "except BaseException:\n"
            "    sys.exit(3)\n"
            "sys.exit(0)\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", runner],
                input=json.dumps({"code": code, "tests": tests}),
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode == 0:
                return 1.0
            if proc.returncode == 2:
                return 0.0
            return -0.5
        except Exception:
            return -0.5

    if kind in ("helix_arm_json", "omni_json"):
        exp_obj = task.get("expected_json") or {}
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return -0.5
        try:
            got_obj = json.loads(m.group(0))
        except Exception:
            return -0.5
        if not isinstance(got_obj, dict) or not exp_obj:
            return -0.5
        hits = sum(1 for k, v in exp_obj.items() if str(got_obj.get(k)) == str(v))
        if hits == len(exp_obj):
            return 1.0
        return round(0.5 * (hits / len(exp_obj)), 3) if hits > 0 else 0.0

    if kind == "needle_exact":
        exp = str(task.get("expected", "")).strip()
        if not exp:
            return 0.0
        m = re.search(r"####\s*([^\n]+)", text)
        got = m.group(1).strip().strip("`").rstrip(".") if m else ""
        if got == exp:
            return 1.0
        return 0.5 if exp in text else 0.0

    return 0.0
