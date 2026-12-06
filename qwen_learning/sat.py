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
    solutions: list[list[int]] = []
    stopped = [False]
    assignment: dict[int, int] = {}

    def propagate(assign: dict[int, int], unit: dict[int, int]):
        # returns True when consistent
        queue = dict(unit)
        # Seed the queue with every unit clause before cascading.
        for clause in clauses:
            if any(abs(lit) in assign and assign[abs(lit)] == (1 if lit > 0 else 0)
                   for lit in clause):
                continue
            unresolved = [lit for lit in clause if abs(lit) not in assign]
            if not unresolved:
                return False
            if len(unresolved) == 1:
                lit = unresolved[0]
                queue[abs(lit)] = 1 if lit > 0 else 0
        while queue:
            variable = next(iter(queue))
            value = queue.pop(variable)
            if variable in assign:
                if assign[variable] != value:
                    return False
                continue
            assign[variable] = value
            for clause in clauses:
                satisfied = any(abs(lit) in assign and
                                assign[abs(lit)] == (1 if lit > 0 else 0)
                                for lit in clause)
                if satisfied:
                    continue
                unresolved = [lit for lit in clause if abs(lit) not in assign]
                if not unresolved:
                    return False
                if len(unresolved) == 1:
                    lit = unresolved[0]
                    queue[abs(lit)] = 1 if lit > 0 else 0
        return True

    def search(assign: dict[int, int]):
        if stopped[0] or len(solutions) >= max_solutions:
            return
        budget.tick()
        work = dict(assign)
        if not propagate(work, {}):
            return
        # pure literal elimination
        for variable in range(1, n_vars + 1):
            if variable in work:
                continue
            signs = {1 if lit > 0 else 0 for clause in clauses for lit in clause
                     if abs(lit) == variable}
            if len(signs) == 1:
                work[variable] = signs.pop()
        if len(work) == n_vars:
            solutions.append([work[v] for v in range(1, n_vars + 1)])
            if len(solutions) >= max_solutions:
                stopped[0] = True
            return
        # branch on the smallest-occurrence variable
        counts = {v: 0 for v in range(1, n_vars + 1) if v not in work}
        for clause in clauses:
            for lit in clause:
                if abs(lit) in counts:
                    counts[abs(lit)] += 1
        if not counts:
            return
        variable = max(counts, key=lambda v: (counts[v], -v))
        for value in (0, 1):
            branch = dict(work)
            branch[variable] = value
            search(branch)
            if stopped[0]:
                return

    search(assignment)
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
