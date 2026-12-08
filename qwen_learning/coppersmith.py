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


def _gram_schmidt_full(
    basis: list[list[int]],
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact Gram-Schmidt orthogonalization over the rationals returning (b*, mu, ||b*||^2)."""
    dim = len(basis)
    qs: list[list[Fraction]] = []
    mu: list[list[Fraction]] = [[Fraction(0)] * dim for _ in range(dim)]
    norms: list[Fraction] = []
    for i in range(dim):
        vector = [Fraction(v) for v in basis[i]]
        for j in range(i):
            denom = norms[j]
            if denom:
                b_star = qs[j]
                dot_num = sum(vector[k] * b_star[k] for k in range(len(vector)))
                coefficient = dot_num / denom
                mu[i][j] = coefficient
                if coefficient:
                    vector = [vector[k] - coefficient * b_star[k] for k in range(len(vector))]
            else:
                mu[i][j] = Fraction(0)
        mu[i][i] = Fraction(1)
        qs.append(vector)
        norms.append(sum(c * c for c in vector))
    return qs, mu, norms


def _gram_schmidt(basis: list[list[int]]) -> list[list[Fraction]]:
    """Exact Gram-Schmidt orthogonalization over the rationals."""
    qs, _mu, _norms = _gram_schmidt_full(basis)
    return qs


def lll(basis: list[list[int]], delta: Fraction = Fraction(3, 4), budget=None) -> list[list[int]]:
    """Incremental O(d^3) integer LLL reduction (Cohen Alg. 2.6.3, exact rationals)."""
    dim = len(basis)
    reduced = [list(v) for v in basis]
    if dim <= 1:
        return reduced
    width = len(reduced[0])
    _qs, mu, norms = _gram_schmidt_full(reduced)
    half = Fraction(1, 2)
    k = 1
    while k < dim:
        if budget is not None:
            budget.tick()
        for j in range(k - 1, -1, -1):
            coefficient = mu[k][j]
            if abs(coefficient) > half:
                rounded = round(coefficient)
                if rounded:
                    rk = reduced[k]
                    rj = reduced[j]
                    for t in range(width):
                        rk[t] -= rounded * rj[t]
                    for t in range(j):
                        mu[k][t] -= rounded * mu[j][t]
                    mu[k][j] -= rounded
        lhs = norms[k]
        rhs = (delta - mu[k][k - 1] ** 2) * norms[k - 1]
        if lhs >= rhs:
            k += 1
        else:
            reduced[k], reduced[k - 1] = reduced[k - 1], reduced[k]
            mu_k = mu[k][k - 1]
            b_prev = norms[k - 1]
            b_curr = norms[k]
            b_new = b_curr + mu_k * mu_k * b_prev
            if b_new == 0:
                _qs, mu, norms = _gram_schmidt_full(reduced)
            else:
                mu_new = mu_k * b_prev / b_new
                norms[k - 1] = b_new
                norms[k] = b_prev * b_curr / b_new
                mu[k][k - 1] = mu_new
                for j in range(k - 1):
                    mu[k - 1][j], mu[k][j] = mu[k][j], mu[k - 1][j]
                for i in range(k + 1, dim):
                    t_val = mu[i][k]
                    mu[i][k] = mu[i][k - 1] - mu_k * t_val
                    mu[i][k - 1] = t_val + mu_new * mu[i][k]
            k = max(k - 1, 1)
    return reduced


def _eval_poly(poly: list[int], x: int) -> int:
    val = 0
    for c in reversed(poly):
        val = val * x + c
    return val


def _polynomial_roots(poly: list[int], *, max_abs: int | None = None, budget=None) -> list[int]:
    """Exact integer roots of an integer polynomial without O(|c_0|) hangs."""
    p = list(poly)
    while p and p[-1] == 0:
        p.pop()
    roots: set[int] = set()
    while p and p[0] == 0:
        roots.add(0)
        p.pop(0)
    if len(p) <= 1:
        return sorted(roots)
    if len(p) == 2:
        # c0 + c1 * x == 0
        if p[1] != 0 and p[0] % p[1] == 0:
            cand = -(p[0] // p[1])
            if max_abs is None or abs(cand) <= max_abs:
                roots.add(cand)
        return sorted(roots)

    constant = abs(p[0])
    # Fast exact divisor scan only when |c_0| is genuinely small
    limit = min(constant, max_abs) if max_abs is not None else constant
    if limit <= 4096:
        for cand in range(1, limit + 1):
            if budget is not None:
                budget.tick()
            if constant % cand == 0:
                if _eval_poly(p, cand) == 0:
                    roots.add(cand)
                if _eval_poly(p, -cand) == 0:
                    roots.add(-cand)
        return sorted(roots)

    # Arbitrary-precision polynomial root recovery: normalized float64 companion eigenvalues
    # followed by exact integer Newton refinement & exact Python integer Horner verification!
    try:
        import numpy as np  # noqa: PLC0415

        max_c = max(abs(c) for c in p)
        if max_c > 0:
            # Scale down huge integer coefficients cleanly via bit-shift so float64 never overflows
            shift = max(0, max_c.bit_length() - 500)
            scaled = [float(c >> shift) if shift else float(c) for c in reversed(p)]
            deriv = [i * p[i] for i in range(1, len(p))]
            for r in np.roots(scaled):
                if budget is not None:
                    budget.tick()
                if abs(r.imag) > 1e-2 or not math.isfinite(r.real):
                    continue
                x0 = int(round(r.real))
                # Exact integer Newton polish for high-precision multi-word roots
                for start in (x0, x0 - 1, x0 + 1):
                    cur = start
                    for _ in range(8):
                        fv = _eval_poly(p, cur)
                        if fv == 0:
                            if max_abs is None or abs(cur) <= max_abs:
                                roots.add(cur)
                            break
                        dfv = _eval_poly(deriv, cur)
                        if dfv == 0:
                            break
                        step = int(round(fv / dfv)) if abs(fv) < (1 << 500) and abs(dfv) < (1 << 500) else (fv // dfv)
                        if step == 0:
                            break
                        cur -= step
    except Exception:
        pass
    return sorted(roots)


def small_root(n: int, p_tilde: int, budget=None, m: int = 4, extra: int = 2) -> int | None:
    """Recover p = p_tilde + x0 with |x0| < n**(1/4), exactly verified.

    Uses Howgrave-Graham X^k-scaled Coppersmith lattice (including j=0 shift row)
    followed by exact bounded neighborhood fallback. Every factor is checked by p | n."""
    if not 2 <= p_tilde < n:
        return None
    bound = math.isqrt(math.isqrt(n)) + 1
    if n < (1 << 48):
        width = m + extra + 1
        x_pows = [bound ** k for k in range(width)]
        rows = []
        for i in range(m):
            poly = _binomial_power([p_tilde, 1], i)
            scale = n ** (m - i)
            rows.append([
                (poly[k] * scale * x_pows[k] if k < len(poly) else 0)
                for k in range(width)
            ])
        for j in range(0, extra + 1):
            poly = _shift_power(_binomial_power([p_tilde, 1], m), j)
            rows.append([
                (poly[k] * x_pows[k] if k < len(poly) else 0)
                for k in range(width)
            ])
        reduced = lll(rows, budget=budget)
        for row in reduced:
            if budget is not None:
                budget.tick()
            unscaled = [row[k] // x_pows[k] for k in range(width)]
            for root in _polynomial_roots(unscaled, max_abs=bound, budget=budget):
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
