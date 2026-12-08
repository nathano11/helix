"""The quantum wing, kept honest.

- shor_cost: a LITERATURE-BASED cost estimate (qubits/gates), never a run.
- classical_period_factor: the exact post-processing of Shor's algorithm -
  order finding is computed classically here (a quantum machine does it in
  one QFT evaluation), then gcd(a^(r/2)+-1, n) splits n exactly. The famous
  n=15, a=2 demo: period 4 -> gcd(4+1,15)=5 and gcd(4-1,15)=3.
- lattice_attack_sis: small SIS instances solved with the pinned LLL and
  verified by exact modular re-checking. It reports the recovered vector's
  norm honestly; it never claims a shortness guarantee LLL did not deliver.
No result here is a quantum computation claim: every number is either an
exact classical computation or an explicitly labeled literature estimate.
"""
from __future__ import annotations

import json
import math


def shor_cost(n: int) -> dict:
    """Qubit/gate estimates for factoring n by Shor's algorithm. These are
    literature formulas (Beauregard-style 2n+3 qubits, O(n^3) gates), NOT
    a simulation run - labeled as such."""
    if type(n) is not int or n < 4:
        raise ValueError("shor_cost needs an integer n >= 4")
    bits = n.bit_length()
    return {"bits": bits, "qubits_estimate": 2 * bits + 3,
            "gate_depth_estimate": bits ** 3,
            "model": "literature estimate (Beauregard 2n+3 qubits, O(n^3) gates); not a run",
            "classical_verdict": ("classical sieving feasible" if bits <= 144
                                  else "classically infeasible in practice at this size")}


def classical_period_factor(n: int, a: int = 2, max_steps: int = 10_000_000) -> dict:
    """Shor's post-processing with an exactly computed classical period:
    find r = ord_n(a), then gcd(a^(r/2) +- 1, n). Factors are verified by
    exact division; the note states plainly that the period was computed
    classically (a quantum machine gets r from one QFT evaluation)."""
    if type(n) is not int or n < 4 or n % 2 == 0:
        raise ValueError("n must be an odd integer >= 5")
    if type(a) is not int or not 1 < a < n:
        raise ValueError("a must satisfy 1 < a < n")
    g = math.gcd(a, n)
    if g != 1:
        return {"n": n, "a": a, "instant_factor": g,
                "note": "gcd(a, n) already factors n; no period needed"}
    steps = max(1, min(int(max_steps), 10_000_000))
    r = None
    power = a % n
    for candidate in range(1, steps + 1):
        if power == 1:
            r = candidate
            break
        power = (power * a) % n
    if r is None:
        return {"n": n, "a": a, "failed": True,
                "reason": f"period not found within {steps} steps"}
    if r % 2 == 1:
        return {"n": n, "a": a, "period": r, "failed": True,
                "reason": "period is odd; choose another a"}
    half = pow(a, r // 2, n)
    if half == n - 1:
        return {"n": n, "a": a, "period": r, "failed": True,
                "reason": "a^(r/2) == -1 mod n; choose another a"}
    factors = sorted({math.gcd(half - 1, n), math.gcd(half + 1, n)} - {1, n})
    return {"n": n, "a": a, "period": r, "a_half": half,
            "factors": factors,
            "verified": bool(factors) and math.prod(factors) == n
                        and all(n % f == 0 for f in factors),
            "note": "period computed classically; a quantum machine finds r in one QFT evaluation"}


def lattice_attack_sis(A, t, q: int) -> dict:
    """Solve A . e == t (mod q) for a SHORT e using the pinned LLL on the
    standard SIS embedding; small dimensions only (m,n <= 20). The result
    is re-verified by exact modular arithmetic; the reported norm is the
    honest norm of what LLL actually returned."""
    if type(q) is not int or q < 2:
        raise ValueError("q must be an integer >= 2")
    if not isinstance(A, list) or not A or not isinstance(t, list):
        raise ValueError("A must be a nonempty list of rows and t a list")
    m, n = len(A), len(A[0])
    if not all(isinstance(row, list) and len(row) == n for row in A) or len(t) != m:
        raise ValueError("A must be m x n and t of length m")
    if m < 1 or n < 1 or m > 20 or n > 20:
        raise ValueError("lattice_attack_sis stays bounded to 1 <= m,n <= 20")
    for row in A:
        for value in row:
            if type(value) is not int or not 0 <= value < q:
                raise ValueError("A entries must be integers in [0, q)")
    for value in t:
        if type(value) is not int or not 0 <= value < q:
            raise ValueError("t entries must be integers in [0, q)")
    try:
        from .coppersmith import lll as _lll_fn  # the pinned exact-LLL
    except ImportError:
        return {"failed": True, "reason": "pinned LLL unavailable"}

    # Kannan SIS embedding with large modular-residual penalty W so short vectors
    # MUST satisfy A*e == t (mod q) (residual == 0) instead of trading off residual vs target:
    #   [W * q * I_m | 0_n | 0]      (m rows)
    #   [W * A^T     | I_n | 0]      (n rows)
    #   [W * t       | 0_n | scale]  (target row when t != 0)
    penalty = max(q * q, 1024)
    homogeneous = all((v % q) == 0 for v in t)
    scale = max(1, int(round(math.sqrt(n))))
    dim_cols = m + n if homogeneous else m + n + 1
    basis = []
    for row in range(m):
        vector = [0] * dim_cols
        vector[row] = penalty * q
        basis.append(vector)
    for col in range(n):
        vector = [0] * dim_cols
        for row in range(m):
            vector[row] = penalty * (A[row][col] % q)
        vector[m + col] = 1
        basis.append(vector)
    if not homogeneous:
        vector = [0] * dim_cols
        for row in range(m):
            vector[row] = penalty * (t[row] % q)
        vector[m + n] = scale
        basis.append(vector)
    reduced = _lll_fn(basis)
    # Candidates: exact zero-residual rows (and +-scale target marker for inhomogeneous SIS)
    candidates = []
    for vector in reduced[:min(len(reduced), 64)]:
        if not homogeneous and vector[m + n] in (scale, -scale):
            for sign in (1, -1):
                e = [sign * int(vector[m + col]) for col in range(n)]
                if any(e) and e not in candidates:
                    candidates.append(e)
        e = [int(vector[m + col]) for col in range(n)]
        if any(e) and e not in candidates:
            candidates.append(e)
    # Prefer shortest verified solution among reduced basis candidates
    valid = [
        e for e in candidates
        if all(sum(A[row][col] * e[col] for col in range(n)) % q == t[row] % q for row in range(m))
    ]
    if valid:
        best_e = min(valid, key=lambda v: sum(x * x for x in v))
        return {"solved": True, "e": best_e, "norm": round(math.sqrt(sum(x * x for x in best_e)), 3),
                "verified": True, "note": "exact modular re-check passed; shortness is whatever LLL returned"}
    return {"solved": False, "note": "LLL found no vector satisfying A e == t (mod q) at this size"}


def quantum_command(args: str) -> dict:
    """The /quantum command parser: cost N | shor N [A] | lattice {...}."""
    parts = args.split()
    if not parts:
        return {"usage": "/quantum cost N | shor N [A] | lattice {'A': [[..]], 't': [..], 'q': N}"}
    if parts[0] == "cost":
        return {"quantum": "cost", **shor_cost(int(parts[1]))}
    if parts[0] == "shor":
        a = int(parts[2]) if len(parts) > 2 else 2
        return {"quantum": "shor", **classical_period_factor(int(parts[1]), a)}
    if parts[0] == "lattice":
        spec = json.loads(args[len("lattice"):].strip())
        return {"quantum": "lattice",
                **lattice_attack_sis(spec["A"], spec["t"], int(spec["q"]))}
    return {"error": "unknown /quantum subcommand",
            "usage": "/quantum cost N | shor N [A] | lattice {...}"}
