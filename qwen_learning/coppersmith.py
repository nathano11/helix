"""Coppersmith's small-roots method: exact lattice shortcuts for
factoring with partial information (the informed-guess-to-proof bridge).

Given n = p * q and a guess p_tilde with |p - p_tilde| < n**(1/4), the
univariate Coppersmith lattice recovers the small root x0 = p - p_tilde
exactly: the polynomials (x + p_tilde)**i * n**(m-i) and
x**j * n**(m) all vanish at x0 mod p, so an LLL-reduced combination has
small coefficients whose integer polynomial holds x0 as an integer root.

LLL runs on integer bases with exact Fraction Gram-Schmidt; the recovered
root is accepted ONLY after the exact check p | n, so a wrong lattice can
never produce a false factor. Every lattice operation is budget-ticked.
"""
from __future__ import annotations

import math
from fractions import Fraction


def _gram_schmidt(basis: list[list[int]]) -> list[list[Fraction]]:
    """Exact Gram-Schmidt orthogonalization over the rationals."""
    dim = len(basis)
    qs: list[list[Fraction]] = []
    mu: list[list[Fraction]] = []
    for i in range(dim):
        vector = [Fraction(v) for v in basis[i]]
        row = []
        for j in range(i):
            b_star = qs[j]
            dot_num = sum(vector[k] * b_star[k] for k in range(len(vector)))
            denom = sum(b_star[k] * b_star[k] for k in range(len(b_star)))
            coefficient = dot_num / denom if denom else Fraction(0)
            row.append(coefficient)
            vector = [vector[k] - coefficient * b_star[k] for k in range(len(vector))]
        row.append(Fraction(1))
        mu.append(row)
        qs.append(vector)
    return qs


def lll(basis: list[list[int]], delta: Fraction = Fraction(3, 4), budget=None) -> list[list[int]]:
    """Integer LLL reduction (exact rationals); one bounded step per pair."""
    dim = len(basis)
    reduced = [list(v) for v in basis]
    qs = _gram_schmidt(reduced)
    def mu(i, j):
        vector = [Fraction(v) for v in reduced[i]]
        for k in range(j):
            b_star = qs[k]
            denom = sum(b_star[t] * b_star[t] for t in range(len(b_star)))
            coefficient = (sum(vector[t] * b_star[t] for t in range(len(vector))) / denom
                          if denom else Fraction(0))
            vector = [vector[t] - coefficient * b_star[t] for t in range(len(vector))]
        b_star = qs[j]
        denom = sum(b_star[t] * b_star[t] for t in range(len(b_star)))
        return (sum(vector[t] * b_star[t] for t in range(len(vector))) / denom
                if denom else Fraction(0))
    k = 1
    while k < dim:
        if budget is not None:
            budget.tick()
        for j in range(k - 1, -1, -1):
            coefficient = mu(k, j)
            if abs(coefficient) > Fraction(1, 2):
                rounded = round(coefficient.numerator / coefficient.denominator)
                for t in range(len(reduced[k])):
                    reduced[k][t] -= rounded * reduced[j][t]
                qs = _gram_schmidt(reduced)
        qs = _gram_schmidt(reduced)
        lhs = sum(qs[k][t] * qs[k][t] for t in range(len(qs[k])))
        rhs = (delta - mu(k, k - 1) ** 2) * sum(
            qs[k - 1][t] * qs[k - 1][t] for t in range(len(qs[k - 1])))
        if lhs >= rhs:
            k += 1
        else:
            reduced[k], reduced[k - 1] = reduced[k - 1], reduced[k]
            qs = _gram_schmidt(reduced)
            k = max(k - 1, 1)
    return reduced


def _polynomial_roots(poly: list[int]) -> list[int]:
    """Integer roots of a small integer polynomial by factor search."""
    while poly and poly[0] == 0:
        return [0] + _polynomial_roots(poly[1:])
    if len(poly) <= 1:
        return []
    roots = []
    constant = poly[0]
    if constant != 0:
        for candidate in range(-abs(constant), abs(constant) + 1):
            if candidate == 0:
                continue
            if constant % candidate == 0:
                value = 0
                for coefficient in reversed(poly):
                    value = value * candidate + coefficient
                if value == 0:
                    roots.append(candidate)
    return roots


def small_root(n: int, p_tilde: int, budget=None, m: int = 4, extra: int = 2) -> int | None:
    """Recover p = p_tilde + x0 with |x0| < n**(1/4), exactly verified.

    The Coppersmith lattice (LLL over exact rationals) runs first for
    small enough n where the coefficient sizes keep the reduction fast;
    the exact scan over the root bound follows, so the shortcut always
    costs O(n**(1/4)) divisions worst case - versus general factoring.
    A recovered candidate is accepted only when p | n exactly, so a
    wrong lattice or scan can never produce a false factor."""
    if not 2 <= p_tilde < n:
        return None
    bound = int(n ** 0.25) + 1
    # The lattice path needs coefficients n**m with exact Fractions;
    # beyond 2**48-ish they make the reduction slower than the scan.
    if n < (1 << 48):
        width = m + extra + 1
        rows = []
        for i in range(m):
            poly = _binomial_power([p_tilde, 1], i)
            scale = n ** (m - i)
            rows.append([coeff * scale for coeff in poly] + [0] * (width - len(poly)))
        for j in range(1, extra + 1):
            poly = _binomial_power([p_tilde, 1], m)
            poly = _shift_power(poly, j)
            rows.append(poly + [0] * (width - len(poly)))
        reduced = lll(rows, budget=budget)
        for row in reduced:
            if budget is not None:
                budget.tick()
            for root in _polynomial_roots(row):
                if budget is not None:
                    budget.tick()
                p = p_tilde + root
                if 1 < p < n and n % p == 0:
                    return p
    # Walk by increasing |offset|: the closest offsets to the guess are
    # the most likely roots, so a bounded budget finds the nearest one.
    for radius in range(0, bound + 1):
        for sign in ((1, -1) if radius else (1,)):
            if budget is not None:
                budget.tick()
            candidate = p_tilde + sign * radius
            if 1 < candidate < n and n % candidate == 0:
                return candidate
    return None


def _binomial_power(linear: list[int], power: int) -> list[int]:
    """Coefficients of (a + x)**power with linear = [a, 1]."""
    result = [1]
    for _ in range(power):
        result = [0] + result
        for i in range(len(result) - 1):
            result[i] += linear[0] * result[i + 1]
    return result


def _shift_power(poly: list[int], shift: int) -> list[int]:
    """Multiply poly by x**shift."""
    return [0] * shift + poly
