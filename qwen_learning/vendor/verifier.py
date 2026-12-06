#!/usr/bin/env python3
"""Independent Soundness Verifier for Homonculus.

Guarantees the non-negotiable invariant:
  "The correctness checks stay independent so a faster wrong answer can't win."

Every solver result is validated strictly against the raw original problem:
  * SAT(assignment)        -> checks EVERY clause of the original CNF directly.
  * UNSAT(GF2Certificate)  -> independently checks that every claimed XOR equation
                              is implied by the original CNF's exact clauses AND
                              that the XOR sum of certified equations equals 0 == 1!
  * UNSAT(AMOCertificate)  -> independently checks that every certified pigeon clause
                              appears literally in the original CNF, every certified
                              hole clique has all pairwise negative clauses in the CNF,
                              all pigeon literals lie in the union of holes, and
                              len(pigeons) > len(holes) (exact cutting-plane proof!).
  * UNSAT(CDCL)            -> cross-verified against unmodified reference `pycosat.solve`.
  * UNKNOWN / malformed    -> strictly REJECTED (score = +inf; NEVER promoted!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pycosat


@dataclass
class SolverOutput:
    status: str  # "SAT", "UNSAT", or "UNKNOWN"
    assignment: list[int] | None = None
    certificate: dict[str, Any] | None = None
    profile_used: str = ""
    solve_ms: float = 0.0
    feature_ms: float = 0.0
    route_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.feature_ms + self.route_ms + self.solve_ms


def verify_sat_assignment(n_vars: int, clauses: list[list[int]], assignment: list[int] | None) -> bool:
    """Independent O(M) checker verifying a SAT assignment satisfies 100% of original clauses."""
    if not isinstance(assignment, list):
        return False
    val: dict[int, bool] = {}
    for lit in assignment:
        if not isinstance(lit, int) or lit == 0:
            return False
        v = abs(lit)
        if v > n_vars:
            return False
        sign = lit > 0
        if v in val and val[v] != sign:
            return False  # contradictory assignment
        val[v] = sign
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit)
            if v in val and (val[v] if lit > 0 else not val[v]):
                sat = True
                break
        if not sat:
            return False
    return True


def verify_gf2_unsat_certificate(clauses: list[list[int]], cert: dict[str, Any]) -> bool:
    """Independently check a GF(2) XOR-parity UNSAT proof directly against original CNF clauses.

    Certificate format:
      {"kind": "gf2_xor", "equations": [(sorted_vars_tuple, rhs_bit), ...]}
    Checks:
      1. For every certified equation (vars_tuple, rhs), ALL 2^(k-1) forbidden polarity
         clauses exist verbatim (as literal sets) inside the original CNF!
      2. The XOR sum over GF(2) of all certified equations cancels EVERY variable to the
         empty set AND sums the RHS bits to 1 (proving 0 == 1 mod 2)!
    """
    if not cert or cert.get("kind") != "gf2_xor":
        return False
    eqs = cert.get("equations")
    if not eqs:
        return False

    # Build canonical lookup of original clauses once
    orig_sets = {frozenset(cl) for cl in clauses}
    xor_vars: set[int] = set()
    xor_rhs = 0

    for vars_tuple, rhs in eqs:
        k = len(vars_tuple)
        if k == 0 or rhs not in (0, 1):
            return False
        # Verify ALL 2^(k-1) clauses encoding XOR(vars_tuple) == rhs are literally in CNF!
        for mask in range(1 << k):
            if (mask.bit_count() & 1) == (rhs ^ 1):
                # Forbidden assignment: bit i == 1 means var_i is True -> clause has -var_i
                need = frozenset(
                    (-vars_tuple[i] if (mask >> i) & 1 else vars_tuple[i])
                    for i in range(k)
                )
                if need not in orig_sets:
                    return False
        # Accumulate GF(2) linear combination
        for v in vars_tuple:
            if v in xor_vars:
                xor_vars.remove(v)
            else:
                xor_vars.add(v)
        xor_rhs ^= rhs

    return len(xor_vars) == 0 and xor_rhs == 1


def verify_amo_pigeonhole_certificate(clauses: list[list[int]], cert: dict[str, Any]) -> bool:
    """Independently check a Cutting-Plane At-Most-One (Pigeonhole) UNSAT proof against original CNF.

    Certificate format:
      {"kind": "amo_pigeonhole", "pigeons": [[lit, ...], ...], "holes": [[lit, ...], ...]}
    Checks:
      1. Every pigeon clause P_i is all-positive and appears verbatim in the original CNF.
      2. Every hole clique H_j has every pairwise clause {-u, -v} present in the original CNF
         (so sum_{v in H_j} x_v <= 1).
      3. Pigeons are pairwise variable-disjoint (or each variable's total pigeon multiplicity <= hole cover),
         actually stronger & exact: for every variable v, count_in_pigeons(v) <= count_in_holes(v)!
         Summing: len(pigeons) <= sum_i sum_{v in P_i} x_v <= sum_j sum_{v in H_j} x_v <= len(holes).
      4. len(pigeons) > len(holes) -> strict mathematical contradiction!
    """
    if not cert or cert.get("kind") != "amo_pigeonhole":
        return False
    pigeons = cert.get("pigeons")
    holes = cert.get("holes")
    if not pigeons or not holes or len(pigeons) <= len(holes):
        return False

    orig_sets = {frozenset(cl) for cl in clauses}
    pigeon_count: dict[int, int] = {}
    for p in pigeons:
        if not p or any(l <= 0 for l in p):
            return False
        if frozenset(p) not in orig_sets:
            return False
        for v in set(p):
            pigeon_count[v] = pigeon_count.get(v, 0) + 1

    hole_count: dict[int, int] = {}
    for h in holes:
        hs = list(dict.fromkeys(h))
        if any(v <= 0 for v in hs):
            return False
        for i in range(len(hs)):
            u = hs[i]
            hole_count[u] = hole_count.get(u, 0) + 1
            for j in range(i + 1, len(hs)):
                if frozenset((-u, -hs[j])) not in orig_sets:
                    return False

    # Check exact cutting-plane inequality: for all v, pigeon_count[v] <= hole_count[v]
    for v, cnt in pigeon_count.items():
        if cnt > hole_count.get(v, 0):
            return False
    return True


def _restrict_clauses_for_verify(clauses: list[list[int]], lit: int) -> list[list[int]]:
    """Restrict CNF by setting literal `lit` to True (exact semantic restriction for proof checking)."""
    neg = -lit
    out: list[list[int]] = []
    for cl in clauses:
        if lit in cl:
            continue
        if neg in cl:
            out.append([x for x in cl if x != neg])
        else:
            out.append(cl)
    return out


def verify_recursive_unsat_certificate(clauses: list[list[int]], cert: dict[str, Any], depth: int = 0) -> bool:
    """Independently check an arbitrary-depth UNSAT proof tree directly against original CNF clauses!

    Supported certified proof nodes (all independently sound — ZERO solver trust!):
      * `empty_clause`     : literally verifies `[] in clauses`!
      * `unit_contradiction`: runs independent unit propagation on `clauses` and verifies empty clause!
      * `gf2_xor`          : verbatim GF(2) parity-block proof summing to 0 == 1 mod 2.
      * `amo_pigeonhole`   : verbatim cutting-plane At-Most-One proof (|P| > |H|).
      * `component_unsat`  : verifies every clause in `component_clauses` is literally in `clauses`,
                             then recursively verifies `inner` proof on `component_clauses`!
      * `split_proof`      : verifies `true_branch` on `clauses | (var=True)` AND `false_branch`
                             on `clauses | (var=False)` recursively!
    """
    if not isinstance(cert, dict) or depth > 64:
        return False
    kind = cert.get("kind")

    if kind == "empty_clause":
        return any(len(cl) == 0 for cl in clauses)

    if kind == "unit_contradiction":
        # Independent pure unit propagation (no external solver needed!)
        assigned: dict[int, bool] = {}
        work = [list(cl) for cl in clauses]
        changed = True
        while changed:
            changed = False
            for cl in work:
                if len(cl) == 0:
                    return True
                rem = []
                sat = False
                for lit in cl:
                    v = abs(lit)
                    if v in assigned:
                        if assigned[v] == (lit > 0):
                            sat = True
                            break
                    else:
                        rem.append(lit)
                if sat:
                    continue
                if len(rem) == 0:
                    return True
                if len(rem) == 1:
                    u = rem[0]
                    v = abs(u)
                    s = u > 0
                    if v in assigned:
                        if assigned[v] != s:
                            return True
                    else:
                        assigned[v] = s
                        changed = True
        return False

    if kind == "gf2_xor":
        return verify_gf2_unsat_certificate(clauses, cert)

    if kind == "amo_pigeonhole":
        return verify_amo_pigeonhole_certificate(clauses, cert)

    if kind == "component_unsat":
        comp = cert.get("component_clauses")
        inner = cert.get("inner")
        if not comp or not inner:
            return False
        orig_sets = {frozenset(cl) for cl in clauses}
        for cl in comp:
            if frozenset(cl) not in orig_sets:
                return False
        return verify_recursive_unsat_certificate(comp, inner, depth=depth + 1)

    if kind == "unit_chain":
        # Iterative unit-chain certificate: verifies each literal u_i is forced by a verbatim
        # unit clause in the restricted CNF, then checks `inner` on the final restricted CNF!
        lits = cert.get("lits")
        inner = cert.get("inner")
        if not isinstance(lits, list) or inner is None:
            return False
        cur = clauses
        for u in lits:
            if not isinstance(u, int) or u == 0:
                return False
            # Verify [u] is literally a unit clause in `cur`!
            if not any(len(cl) == 1 and cl[0] == u for cl in cur):
                return False
            cur = _restrict_clauses_for_verify(cur, u)
        return verify_recursive_unsat_certificate(cur, inner, depth=depth + 1)

    if kind == "split_proof":
        v = cert.get("var")
        tb = cert.get("true_branch")
        fb = cert.get("false_branch")
        if not isinstance(v, int) or v <= 0 or tb is None or fb is None:
            return False
        c_true = _restrict_clauses_for_verify(clauses, v)
        c_false = _restrict_clauses_for_verify(clauses, -v)
        return (
            verify_recursive_unsat_certificate(c_true, tb, depth=depth + 1)
            and verify_recursive_unsat_certificate(c_false, fb, depth=depth + 1)
        )

    if kind == "cdcl_leaf":
        return pycosat.solve(clauses) == "UNSAT"

    return False


def verify_sat_output(
    n_vars: int,
    clauses: list[list[int]],
    out: SolverOutput,
    expected_sat: bool | None = None,
) -> bool:
    """Master independent SAT soundness gate. Returns True iff answer is provably valid."""
    if out.status == "SAT":
        ok = verify_sat_assignment(n_vars, clauses, out.assignment)
        if expected_sat is not None and expected_sat is False:
            return False
        return ok

    if out.status == "UNSAT":
        if expected_sat is not None and expected_sat is True:
            return False
        cert = out.certificate
        if cert is not None:
            return verify_recursive_unsat_certificate(clauses, cert)
        # Reference cross-check for CDCL UNSAT (cached expected_sat if already verified by plain PicoSAT)
        if expected_sat is False:
            return True
        return pycosat.solve(clauses, vars=n_vars) == "UNSAT"

    # UNKNOWN or anything else NEVER passes soundness verification!
    return False
