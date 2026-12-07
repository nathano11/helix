"""Self-initializing quadratic sieve (SIQS), built on the frozen MPQS pieces.

Extends the Reimann-tree single-polynomial sieve: each a is now the product
of two primes near sqrt(2n)/M, giving four b roots per a via CRT, so the
expensive a-selection runs once per four polynomials. The packed GF(2)
kernel yields dependencies in the frozen MPQS solver's order. The exact
square congruence includes matched cofactors and polynomial coefficients.

This is still the heuristic smooth-relations method. In pure Python + numpy
it is practical to roughly 130-bit semiprimes; a random 2048-bit modulus is
out of reach, as for every classical method.
"""
from __future__ import annotations

from math import gcd, isqrt, log2
from typing import NamedTuple

LOG_SCALE = 1 << 16

import numpy as np

from .gf2 import dependency_masks, selected_indices
from .vendor.reimann_mpqs import is_prime, jacobi, primes_upto, tonelli


def fast_kernel_dependency(rows: list[list[int]], tick=None):
    """Indices for the first left-null dependency; None for independent rows."""
    mask = next(dependency_masks(rows, tick=tick), None)
    return list(selected_indices(mask)) if mask is not None else None


def batch_inverses(values: list[int], modulus: int) -> list[int]:
    """Montgomery batch inversion: one modular inverse for the whole
    list via prefix products; used for the large-prime a-inverses so the
    double-large-prime sieve costs one pow per a, not one per prime."""
    if not values:
        return []
    prefixes = [1]
    for value in values:
        prefixes.append(prefixes[-1] * (value % modulus) % modulus)
    inverse = pow(prefixes[-1], -1, modulus)
    inverses = [0] * len(values)
    for i in range(len(values) - 1, -1, -1):
        inverses[i] = inverse * prefixes[i] % modulus
        inverse = inverse * (values[i] % modulus) % modulus
    return inverses


def _ith_odd_prime_like(n: int, start: int, index: int, skip: int = 0) -> int:
    """The index-th odd prime p >= start, p != skip, p % 4 == 3, (n / p) = 1."""
    cand = start | 1
    seen = 0
    while True:
        if cand % 4 == 3 and cand != skip and is_prime(cand) and jacobi(n, cand) == 1:
            if seen == index:
                return cand
            seen += 1
        cand += 2


def _b_roots(n: int, q1: int, q2: int) -> list[int]:
    """The four b roots of b^2 = n mod (q1 q2) via CRT; q1, q2 are 3 mod 4."""
    r1 = pow(n, (q1 + 1) // 4, q1)
    r2 = pow(n, (q2 + 1) // 4, q2)
    a = q1 * q2
    t1 = (q2 * pow(q2, -1, q1)) % a
    t2 = (q1 * pow(q1, -1, q2)) % a
    roots = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            b = (s1 * r1 * t1 + s2 * r2 * t2) % a
            if b % 2 == 0:
                b = a - b
            if (b * b - n) % (2 * a) != 0:
                b += a
            roots.append(b)
    # Parity adjustments can collapse pairs of CRT combinations onto
    # the same odd b; keep each distinct polynomial once.
    return sorted(set(roots))


class _Relation(NamedTuple):
    lhs: int                         # product of (a*x+b), modulo n
    factors: tuple[int, ...]         # polynomial a's and stripped large primes
    exponents: list[int]             # factor base followed by the sign column
    square_root: int                 # matched residual, whose square divides RHS


def _collect_relation(rels, partials, cap, n, lhs, factors, exponents, residual, tick):
    """Pair on the remaining cofactor and preserve every factor on both sides."""
    if tick is not None:
        tick()
    if residual == 1:
        rels.append(_Relation(lhs % n, factors, exponents, 1))
        return
    partner = partials.pop(residual, None)
    if partner is None:
        if len(partials) < cap:
            partials[residual] = _Relation(lhs % n, factors, exponents, 1)
        return
    if tick is not None:
        tick()
    totals = [left + right for left, right in zip(partner.exponents, exponents)]
    rels.append(_Relation(partner.lhs * lhs % n, partner.factors + factors, totals, residual))


def _relation_rows(rels, columns):
    rows = []
    for rel in rels:
        row = [e & 1 for e in rel.exponents] + [0] * len(columns)
        for factor in rel.factors:
            row[len(rel.exponents) + columns[factor]] ^= 1
        rows.append(row)
    return rows


def _factor_from_dependency(mask, n, rels, fb, columns):
    exponents = [0] * (len(fb) + 1 + len(columns))
    left = right = 1
    for index in selected_indices(mask):
        rel = rels[index]
        left = left * rel.lhs % n
        right = right * rel.square_root % n
        for i, exponent in enumerate(rel.exponents):
            exponents[i] += exponent
        for factor in rel.factors:
            exponents[len(fb) + 1 + columns[factor]] += 1
    for i, prime in enumerate(fb):
        right = right * pow(prime, exponents[i] // 2, n) % n
    for factor, col in columns.items():
        right = right * pow(factor, exponents[len(fb) + 1 + col] // 2, n) % n
    for difference in (left - right, left + right):
        candidate = gcd(difference, n)
        if 1 < candidate < n:
            return candidate
    return None


def siqs(n: int, B: int = 4000, M: int = 1 << 16, max_a: int = 400, tick=None,
         large_bound: int | None = None, threshold: float = 10.0,
         double_lp: bool = False, fast_kernel: bool = False):
    """Return a nontrivial factor of n, or None.

    Single-large-prime variation: a candidate whose residual is one value
    in (B, large_bound] is kept as a partial relation keyed by that value;
    two partials with the same residual combine into a full relation whose
    residual is the square of the large prime - automatically even, so the
    combined row enters the kernel with no extra columns and spans both
    polynomials' a-parity bits. Budget-bounded: every stored partial and
    every combination is one bounded step, and the partial store is capped.
    """
    if n % 2 == 0:
        return 2
    r = isqrt(n)
    if r * r == n:
        return r
    if large_bound is None:
        large_bound = B * B
    large_bound = min(large_bound, B * B)
    partial_cap = 1 << 16
    fb = [p for p in primes_upto(B) if jacobi(n, p) == 1]
    lp_primes: list[int] = []
    lp_roots: dict[int, int] = {}
    if double_lp:
        lp_bound = min(4 * B, 100000)
        lp_primes = [p for p in primes_upto(lp_bound) if p > B and jacobi(n, p) == 1]
        for p in lp_primes:
            try:
                lp_roots[p] = tonelli(n % p, p)
            except ValueError:
                continue
        lp_primes = [p for p in lp_primes if p in lp_roots]
    size = 2 * M + 1
    idx = np.arange(-M, M + 1, dtype=np.int64)
    target = max(isqrt(2 * n) // M, 7)
    half = max(isqrt(target), 5)
    # Precompute factor-base Tonelli-Shanks roots and quantized log weights
    # once per n instead of 4 * max_a times inside the polynomial loop.
    fb_roots = [tonelli(n % p, p) for p in fb]
    fb_quants = [int(round(log2(p) * LOG_SCALE)) for p in fb]
    fb_entries = list(zip(range(len(fb)), fb, fb_roots, fb_quants))
    # Incremental prime cursor reproducing the exact (q1, q2) sequence of
    # _ith_odd_prime_like(n, half, a_no) / _ith_odd_prime_like(n, half+2, a_no, skip=q1)
    # in O(max_a) instead of O(max_a^2) primality tests.
    good_primes: list[int] = []
    next_cand = half | 1
    if next_cand % 4 == 1:
        next_cand += 2
    start2 = (half + 2) | 1

    def _ensure_good_primes(count: int) -> None:
        nonlocal next_cand
        while len(good_primes) < count:
            if is_prime(next_cand) and jacobi(n, next_cand) == 1:
                good_primes.append(next_cand)
            next_cand += 4

    rels = []
    partials = {}
    distinct: set[int] = set()
    for a_no in range(max_a):
        if tick is not None:
            tick()
        _ensure_good_primes(a_no + 3)
        offset2 = 1 if good_primes[0] < start2 else 0
        q1 = good_primes[a_no]
        q2_index = offset2 + a_no + (1 if a_no >= offset2 else 0)
        q2 = good_primes[q2_index]
        a = q1 * q2
        # Hoist per-a modular inverses out of the four-polynomial b loop.
        active = [(i, p, rp, quant, pow(a % p, -1, p))
                  for i, p, rp, quant in fb_entries if a % p]
        active_ip = [(i, p) for i, p, _rp, _q, _ainv in active]
        lp_active: list[tuple[int, int, int]] = []
        if double_lp and lp_primes:
            lp_active = [(p, lp_roots[p], pow(a % p, -1, p))
                         for p in lp_primes if a % p]
        for b in _b_roots(n, q1, q2):
            if tick is not None:
                tick()
            c0 = (b * b - n) // a
            # Exact quantized int64 slice-add sieve: bit-identical sums to
            # bincount without giant temporary index/weight allocations or
            # float64 weight coercion.
            logs = np.zeros(size, dtype=np.int64)
            seed_count = 0
            for _i, p, rp, quant, ainv in active:
                for sgn in (1, -1):
                    x0 = ((-b + sgn * rp) * ainv) % p
                    if x0 > M:
                        x0 -= p
                    start = x0 + M
                    if 0 <= start < size:
                        logs[start::p] += quant
                        seed_count += 1
            lp_hits = None
            if double_lp and lp_active:
                lp_hits = np.zeros(size, dtype=bool)
                for p, rp, ainv in lp_active:
                    for sgn in (1, -1):
                        x0 = ((-b + sgn * rp) * ainv) % p
                        if x0 > M:
                            x0 -= p
                        start = x0 + M
                        if 0 <= start < size:
                            lp_hits[start::p] = True
            value_log = int(round((log2(a) + 2.0 * log2(M) - threshold) * LOG_SCALE))
            # Provable catch-all: every term rounds within half a unit,
            # so a candidate's quantized sum is within seed_count/2 units
            # of its true sum; widening by that bound admits everything
            # the real-valued sieve would admit.
            band = seed_count // 2 + 1
            for xi in np.where(logs > value_log - band)[0]:
                x = int(idx[xi])
                v = a * x * x + 2 * b * x + c0
                sign = 1 if v > 0 else -1
                v = abs(v)
                e = [0] * len(fb)
                for i, p in active_ip:
                    while v % p == 0:
                        e[i] += 1
                        v //= p
                    if v == 1:
                        break  # fully factored: stop testing primes
                    if v < p * p and v > B:
                        break  # v is a large prime (factor-base primes were
                        # all tested below p): the single-large-prime path
                        # handles it; v <= B keeps dividing factor-base primes
                factors = (a,)
                if (v > 1 and double_lp and v < large_bound * B
                        and lp_hits is not None and lp_hits[xi]):
                    # Keep the stripped prime as an ordinary parity column.
                    # A shared remaining cofactor alone cannot cancel two
                    # different stripped primes.
                    for p in lp_primes:
                        if p * p > v:
                            break
                        if v % p == 0:
                            v //= p
                            factors = (a, p)
                            break
                if v == 1 or v < large_bound:
                    e.append(int(sign < 0))
                    prev_len = len(rels)
                    _collect_relation(rels, partials, partial_cap, n, a * x + b,
                                      factors, e, v, tick)
                    if len(rels) > prev_len:
                        distinct.update(rels[-1].factors)
        if len(rels) >= len(fb) + 1 + len(distinct) + 16:
            break
    distinct_sorted = sorted(distinct)
    if len(rels) < len(fb) + 1 + len(distinct_sorted) + 4:
        return None
    columns = {factor: index for index, factor in enumerate(distinct_sorted)}
    rows = _relation_rows(rels, columns)
    # fast_kernel is retained for callers. Both settings use one ordered
    # basis, so a trivial gcd continues the existing reduction.
    for c in dependency_masks(rows, tick=tick):
        if tick is not None:
            tick()
        factor = _factor_from_dependency(c, n, rels, fb, columns)
        if factor is not None:
            return factor
    return None
