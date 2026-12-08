"""Bounded deterministic SAT solving with independent clause verification.

Pure stdlib DPLL: unit propagation, pure-literal elimination, and
smallest-occurrence branching, budget-ticked at every step, with a
solutions cap for the all-solutions mode. The independent verifier
re-evaluates every returned assignment against every clause directly,
so the solver can never produce a false model. (The homonculus
bit-sliced SAT engines remain the documented acceleration path.)
"""
from __future__ import annotations

VERSION = "sat-dpll-v1"


def solve_sat(n_vars: int, clauses: list[list[int]], budget, max_solutions: int = 64) -> dict:
    """Return up to max_solutions satisfying assignments, exact and bounded."""
    if n_vars < 1:
        return {"solutions": [], "complete": True, "assignments": []}
    # Deduplicate literals within each clause and drop tautological clauses (x and -x)
    norm_clauses: list[tuple[int, ...]] = []
    for cl in clauses:
        if not cl:
            return {"solutions": [], "complete": True, "assignments": []}
        lset = set(cl)
        if any(-lit in lset for lit in lset):
            continue
        norm_clauses.append(tuple(lset))

    # Build variable -> clause-index occurrence lists for fast unit propagation
    occ_pos: list[list[int]] = [[] for _ in range(n_vars + 1)]
    occ_neg: list[list[int]] = [[] for _ in range(n_vars + 1)]
    for ci, cl in enumerate(norm_clauses):
        for lit in cl:
            v = abs(lit)
            if 1 <= v <= n_vars:
                (occ_pos[v] if lit > 0 else occ_neg[v]).append(ci)

    solutions: list[list[int]] = []
    stopped = [False]
    # Assignment array: -1 = unassigned, 0 = False, 1 = True (in-place backtrack trail!)
    assign = [-1] * (n_vars + 1)
    trail: list[int] = []

    def _undo(mark: int) -> None:
        while len(trail) > mark:
            assign[trail.pop()] = -1

    def _assign_var(var: int, val: int, queue: list[tuple[int, int]]) -> bool:
        cur = assign[var]
        if cur != -1:
            return cur == val
        assign[var] = val
        trail.append(var)
        # Only clauses containing the falsified literal can become unit or conflicting!
        for ci in (occ_neg[var] if val == 1 else occ_pos[var]):
            cl = norm_clauses[ci]
            sat = False
            unassigned_lit = 0
            unassigned_cnt = 0
            for lit in cl:
                lv = assign[abs(lit)]
                if lv == -1:
                    unassigned_lit = lit
                    unassigned_cnt += 1
                    if unassigned_cnt > 1:
                        break
                elif lv == (1 if lit > 0 else 0):
                    sat = True
                    break
            if sat:
                continue
            if unassigned_cnt == 0:
                return False
            if unassigned_cnt == 1:
                queue.append((abs(unassigned_lit), 1 if unassigned_lit > 0 else 0))
        return True

    def _propagate(seed: list[tuple[int, int]]) -> bool:
        queue = list(seed)
        head = 0
        while head < len(queue):
            var, val = queue[head]
            head += 1
            if not _assign_var(var, val, queue):
                return False
        return True

    # Seed initial unit clauses once before search
    init_units: list[tuple[int, int]] = []
    for cl in norm_clauses:
        if len(cl) == 1:
            lit = cl[0]
            init_units.append((abs(lit), 1 if lit > 0 else 0))

    def search(seed: list[tuple[int, int]]) -> None:
        if stopped[0] or len(solutions) >= max_solutions:
            return
        budget.tick()
        mark = len(trail)
        if not _propagate(seed):
            _undo(mark)
            return

        # Pure-literal elimination is ONLY sound in 1-solution decision mode (max_solutions == 1)!
        # In all-solutions enumeration (max_solutions > 1), it would silently drop valid models.
        if max_solutions == 1:
            pos_seen = [False] * (n_vars + 1)
            neg_seen = [False] * (n_vars + 1)
            for cl in norm_clauses:
                sat = False
                for lit in cl:
                    lv = assign[abs(lit)]
                    if lv == (1 if lit > 0 else 0):
                        sat = True
                        break
                if sat:
                    continue
                for lit in cl:
                    v = abs(lit)
                    if assign[v] == -1:
                        if lit > 0:
                            pos_seen[v] = True
                        else:
                            neg_seen[v] = True
            pure_units: list[tuple[int, int]] = []
            for v in range(1, n_vars + 1):
                if assign[v] == -1:
                    if pos_seen[v] and not neg_seen[v]:
                        pure_units.append((v, 1))
                    elif neg_seen[v] and not pos_seen[v]:
                        pure_units.append((v, 0))
            if pure_units and not _propagate(pure_units):
                _undo(mark)
                return

        # Count occurrences in unsatisfied clauses to pick next branching variable
        best_var = 0
        best_cnt = -1
        counts = [0] * (n_vars + 1)
        for cl in norm_clauses:
            sat = False
            for lit in cl:
                lv = assign[abs(lit)]
                if lv == (1 if lit > 0 else 0):
                    sat = True
                    break
            if sat:
                continue
            for lit in cl:
                v = abs(lit)
                if assign[v] == -1:
                    counts[v] += 1
        for v in range(1, n_vars + 1):
            if assign[v] == -1 and counts[v] > best_cnt:
                best_cnt = counts[v]
                best_var = v

        if best_var == 0:
            solutions.append([assign[v] for v in range(1, n_vars + 1)])
            if len(solutions) >= max_solutions:
                stopped[0] = True
            _undo(mark)
            return

        for value in (0, 1):
            search([(best_var, value)])
            if stopped[0]:
                break
        _undo(mark)

    search(init_units)
    return {"solutions": solutions, "complete": not stopped[0],
            "assignments": solutions}


def verify_assignment(assignment: list[int], n_vars: int, clauses: list[list[int]]) -> bool:
    """Independent re-evaluation: every clause must hold."""
    if len(assignment) != n_vars:
        return False
    model = {v: assignment[v - 1] for v in range(1, n_vars + 1)}
    for clause in clauses:
        if not any((1 if lit > 0 else 0) == model[abs(lit)] for lit in clause):
            return False
    return True
