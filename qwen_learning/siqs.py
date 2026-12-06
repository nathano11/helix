"""Self-initializing quadratic sieve (SIQS), built on the frozen MPQS pieces.

Extends the Reimann-tree single-polynomial sieve: each a is now the product
of two primes near sqrt(2n)/M, giving four b roots per a via CRT, so the
expensive a-selection runs once per four polynomials. Sieving, the exact
candidate check and the GF(2) kernel follow the hash-pinned
vendor.reimann_mpqs module (with its a-parity columns).

This is still the heuristic smooth-relations method. In pure Python + numpy
it is practical to roughly 130-bit semiprimes; a random 2048-bit modulus is
out of reach, as for every classical method.
"""
from __future__ import annotations

from math import gcd, isqrt, log2

LOG_SCALE = 1 << 16

import numpy as np

from .vendor.reimann_mpqs import (_gf2_kernel_combinations, is_prime, jacobi,
                                  primes_upto, tonelli)


def fast_kernel_dependency(rows: list[list[int]], tick=None):
    """One GF(2) dependency via packed-uint64 Gaussian elimination.

    The matrix rows are augmented with the identity; row-reduction makes a
    zero row whose identity part is a left null vector - a dependency. The
    caller then runs the exact same gcd verification as the pure kernel,
    so a wrong dependency can never produce a factor (gcd = 1 or n only).
    Pure numpy word ops; one bounded step per elimination sweep.
    """
    import numpy as np
    height = len(rows)
    width = len(rows[0])
    words = (width + 63) // 64
    matrix = np.zeros((height, words), dtype=np.uint64)
    for i, row in enumerate(rows):
        for j, bit in enumerate(row):
            if bit:
                matrix[i, j >> 6] |= np.uint64(1) << (j & 63)
    identity = np.eye(height, dtype=np.uint64)
    pivot_row = 0
    for column in range(width):
        word, offset = column >> 6, column & 63
        mask = np.uint64(1) << offset
        chosen = None
        for i in range(pivot_row, height):
            if matrix[i, word] & mask:
                chosen = i
                break
        if chosen is None:
            continue
        if chosen != pivot_row:
            matrix[[pivot_row, chosen]] = matrix[[chosen, pivot_row]]
            identity[[pivot_row, chosen]] = identity[[chosen, pivot_row]]
        for i in range(height):
            if tick is not None:
                tick()
            if i != pivot_row and matrix[i, word] & mask:
                matrix[i] ^= matrix[pivot_row]
                identity[i] ^= identity[pivot_row]
        pivot_row += 1
        if pivot_row == height:
            break
    for i in range(height):
        if not np.any(matrix[i]):
            dependency = identity[i].astype(bool)
            if np.any(dependency):
                return [int(j) for j, value in enumerate(dependency) if value]
    return None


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
    rels = []
    partials = {}
    for a_no in range(max_a):
        if tick is not None:
            tick()
        q1 = _ith_odd_prime_like(n, half, a_no)
        q2 = _ith_odd_prime_like(n, half + 2, a_no, skip=q1)
        a = q1 * q2
        active = [(i, p) for i, p in enumerate(fb) if a % p]
        # Large-prime a-inverses: one inversion modulo the product of the
        # lp primes, then per-prime reductions (the CRT batch trick).
        lp_ainv: dict[int, int] = {}
        if double_lp and lp_primes:
            lp_coprime = [p for p in lp_primes if a % p]
            if lp_coprime:
                big_modulus = 1
                for p in lp_coprime:
                    big_modulus *= p
                big_inverse = pow(a % big_modulus, -1, big_modulus)
                for p in lp_coprime:
                    lp_ainv[p] = big_inverse % p
        c0s = {}
        for b in _b_roots(n, q1, q2):
            if tick is not None:
                tick()
            c0 = (b * b - n) // a
            c0s[b] = c0
            # Quantized integer logs: sums are order-independent, so the
            # slice loop, the bincount scatter, and the GPU scatter_add
            # produce bit-identical sieves. LOG_SCALE = 2**16 puts the
            # per-term rounding error at 2**-17 log2 units, and the
            # admission threshold widens by the provable catch-all band
            # (term count * 0.5 units): every candidate whose true
            # log-sum exceeds the threshold passes the quantized filter,
            # so no smooth relation can ever be lost to quantization,
            # while the integer scatter costs the same as a coarse one.
            logs = np.zeros(size, dtype=np.int64)
            seeds = []
            for _i, p in active:
                rp = tonelli(n % p, p)
                ainv = pow(a, -1, p)
                quant = int(round(log2(p) * LOG_SCALE))
                for sgn in (1, -1):
                    x0 = ((-b + sgn * rp) * ainv) % p
                    if x0 > M:
                        x0 -= p
                    start = x0 + M
                    if 0 <= start < size:
                        seeds.append((start, p, quant))
            indices = np.concatenate([np.arange(start, size, p, dtype=np.int64)
                                      for start, p, _quant in seeds])
            weights = np.concatenate([np.full((size - start + _p - 1) // _p, quant, dtype=np.int64)
                                      for start, _p, quant in seeds])
            logs = np.bincount(indices, weights=weights, minlength=size)
            lp_hits = None
            if double_lp and lp_ainv:
                lp_seeds = []
                for p in lp_ainv:
                    rp = lp_roots[p]
                    ainv = lp_ainv[p]
                    for sgn in (1, -1):
                        x0 = ((-b + sgn * rp) * ainv) % p
                        if x0 > M:
                            x0 -= p
                        start = x0 + M
                        if 0 <= start < size:
                            lp_seeds.append((start, p))
                if lp_seeds:
                    lp_indices = np.concatenate([np.arange(s, size, p, dtype=np.int64)
                                                 for s, p in lp_seeds])
                    lp_hits = np.zeros(size, dtype=bool)
                    lp_hits[lp_indices] = True
            value_log = int(round((log2(a) + 2.0 * log2(M) - threshold) * LOG_SCALE))
            # Provable catch-all: every term rounds within half a unit,
            # so a candidate's quantized sum is within len(seeds)/2 units
            # of its true sum; widening by that bound admits everything
            # the real-valued sieve would admit.
            band = len(seeds) // 2 + 1
            for xi in np.where(logs > value_log - band)[0]:
                x = int(idx[xi])
                v = a * x * x + 2 * b * x + c0
                sign = 1 if v > 0 else -1
                v = abs(v)
                e = [0] * len(fb)
                for i, p in active:
                    while v % p == 0:
                        e[i] += 1
                        v //= p
                    if v == 1:
                        break  # fully factored: stop testing primes
                    if v < p * p and v > B:
                        break  # v is a large prime (factor-base primes were
                        # all tested below p): the single-large-prime path
                        # handles it; v <= B keeps dividing factor-base primes
                if v == 1:
                    if tick is not None:
                        tick()
                    e.append(1 if sign < 0 else 0)
                    rels.append(([x], [a], [b], e))
                elif double_lp and v < large_bound * B and lp_hits is not None and lp_hits[xi]:
                    # Two-large-prime band: the lp-sieve marked this
                    # candidate, so one lp prime divides the residual;
                    # stripping it leaves a single-large-prime partial.
                    for p in lp_primes:
                        if p * p > v:
                            break
                        if v % p == 0:
                            v //= p
                            break
                    if v < large_bound:
                        if tick is not None:
                            tick()
                        e.append(1 if sign < 0 else 0)
                        stored = partials.get(v)
                        if stored is None:
                            if len(partials) < partial_cap:
                                partials[v] = ([x], [a], [b], e)
                        else:
                            if tick is not None:
                                tick()
                            combined = ([x] + stored[0], [a] + stored[1],
                                        [b] + stored[2],
                                        [e[i] + stored[3][i] for i in range(len(e))])
                            rels.append(combined)
                            del partials[v]
                elif v < large_bound:
                    if tick is not None:
                        tick()
                    e.append(1 if sign < 0 else 0)
                    stored = partials.get(v)
                    if stored is None:
                        if len(partials) < partial_cap:
                            partials[v] = ([x], [a], [b], e)
                    else:
                        if tick is not None:
                            tick()
                        combined = ([x] + stored[0], [a] + stored[1],
                                    [b] + stored[2],
                                    [e[i] + stored[3][i] for i in range(len(e))])
                        rels.append(combined)
                        del partials[v]
        if len(rels) >= len(fb) + 1 + len({a for _, a_list, _, _ in rels for a in a_list}) + 16:
            break
    distinct_a = sorted({a for _, a_list, _, _ in rels for a in a_list})
    if len(rels) < len(fb) + 1 + len(distinct_a) + 4:
        return None
    a_index = {a: i for i, a in enumerate(distinct_a)}
    width = len(fb) + 1 + len(distinct_a)
    rows = []
    for _, a_list, _, e in rels:
        row = [e[i] & 1 for i in range(len(fb) + 1)] + [0] * len(distinct_a)
        for a in a_list:
            row[len(fb) + 1 + a_index[a]] = 1
        rows.append(row)

    def evaluate_dependency(c):
        """The exact square-root gcd check for one dependency vector; only
        a genuine dependency can produce a factor, so this is the gate
        every fast path must pass through (gcd = 1 or n otherwise)."""
        X, tot = 1, [0] * width
        for j, (x_list, a_list, b_list, e) in enumerate(rels):
            if c[j]:
                for x, a, b in zip(x_list, a_list, b_list):
                    X = X * (a * x + b) % n
                for i in range(len(fb) + 1):
                    tot[i] += e[i]
                for a in a_list:
                    tot[len(fb) + 1 + a_index[a]] += 1
        Y = 1
        for i, p in enumerate(fb):
            Y = Y * pow(p, tot[i] // 2, n) % n
        for i, a in enumerate(distinct_a):
            Y = Y * pow(a, tot[len(fb) + 1 + i] // 2, n) % n
        g = gcd((X - Y) % n, n)
        if 1 < g < n:
            return g
        g = gcd((X + Y) % n, n)
        if 1 < g < n:
            return g
        return None

    if fast_kernel:
        # The packed-GF(2) elimination finds one dependency in word ops;
        # the exact gcd gate above re-verifies it, and the pure kernel
        # remains the fallback whenever the fast path misses.
        dependency = fast_kernel_dependency(rows, tick=tick)
        if dependency is not None:
            vector = [False] * len(rels)
            for j in dependency:
                vector[j] = True
            factor = evaluate_dependency(vector)
            if factor is not None:
                return factor
    for c in _gf2_kernel_combinations(rows):
        if tick is not None:
            tick()
        factor = evaluate_dependency(c)
        if factor is not None:
            return factor
    return None