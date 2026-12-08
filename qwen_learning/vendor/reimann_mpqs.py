"""Frozen single-polynomial MPQS, adapted from the Reimann factorization tree.

Provenance: C:\\code\\reimann\\factorization\\mpqs.py, dixon.py
(_gf2_kernel_combinations), mod_laws.py (jacobi) and primality.py (is_prime,
primes_upto), read 2026-12-04 and adapted into this self-contained frozen
module. Adaptations from the originals:

- The numpy array Q(x) = a x^2 + 2 b x + c0 overflows int64 above ~64-bit
  inputs; here numpy log-sieving only ranks candidates and every candidate
  value is recomputed exactly in Python integers, so results are exact at
  any size.
- Optional tick callable charges one bounded step per sieve polynomial
  and per candidate relation, letting the harness budget and deadline
  bound a run.
- The probable-prime early exit is removed: this module never returns a
  primality claim. It returns a proper divisor or None, and the harness's
  independent exact checker certifies the complete factorization.

The MPQS here is the heuristic smooth-relations method (Lenstra-Pomerance
style, without the rigorization); it remains a subexponential classical
algorithm. It finds factors in the ~96-160 bit semiprime range in practice;
a random 2048-bit RSA-style modulus is out of reach, as it is for every
classical method.
"""
from __future__ import annotations

from math import gcd, isqrt, log2

import numpy as np


def jacobi(a: int, m: int) -> int:
    a %= m
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if m % 8 in (3, 5):
                result = -result
        a, m = m, a
        if a % 4 == m % 4 == 3:
            result = -result
        a %= m
    return result if m == 1 else 0


_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
                 59, 61, 67, 71, 73, 79, 83, 89, 97]
_MR_BASES_64 = [2, 325, 9375, 28178, 450775, 9780504, 1795265022]


def primes_upto(limit: int) -> list[int]:
    if limit < 2:
        return []
    sieve = bytearray(b'\x01') * (limit + 1)
    sieve[0] = 0
    sieve[1] = 0
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            start = i * i
            sieve[start::i] = b'\x00' * len(sieve[start::i])
    return [i for i in range(2, limit + 1) if sieve[i]]


def is_prime(n: int) -> bool:
    """Deterministic for n < 2**64 (fixed seven bases); used only to choose
    the polynomial coefficient a, never to certify a factor."""
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES_64:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def tonelli(n: int, p: int) -> int:
    if p == 2:
        return n & 1
    if p < 3 or p % 2 == 0:
        raise ValueError("tonelli requires an odd modulus >= 3")
    n %= p
    if n == 0:
        return 0
    if p % 4 == 3:
        r = pow(n, (p + 1) // 4, p)
        if (r * r) % p != n:
            raise ValueError("not a quadratic residue mod p")
        return r
    if pow(n, (p - 1) // 2, p) != 1:
        raise ValueError("not a quadratic residue mod p")
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    z_limit = min(p, 1000)
    while z < z_limit and pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    if z >= z_limit:
        raise ValueError("no quadratic nonresidue found (composite modulus)")
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, tt = 0, t
        while tt != 1:
            tt = tt * tt % p
            i += 1
            if i >= m:
                raise ValueError("tonelli failed to converge (non-residue or composite modulus)")
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    if (r * r) % p != n:
        raise ValueError("tonelli verification failed")
    return r


def _gf2_kernel_combinations(mat: list[list[int]]):
    """Yield nonzero 0/1 vectors c with sum c[i]*mat[i] == 0 (mod 2)."""
    n = len(mat)
    if n == 0:
        return
    k = len(mat[0])
    rows = [mat[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    pivot_rows = set()
    for col in range(k):
        pivrow = None
        for r in range(n):
            if r not in pivot_rows and rows[r][col] == 1:
                pivrow = r
                break
        if pivrow is None:
            continue
        pivot_rows.add(pivrow)
        prow = rows[pivrow]
        for r in range(n):
            if r != pivrow and rows[r][col] == 1:
                rows[r] = [a ^ b for a, b in zip(rows[r], prow)]
    for r in range(n):
        if all(rows[r][c] == 0 for c in range(k)) and any(rows[r][k:]):
            yield rows[r][k:]


def _choose_a(n: int, M: int, skip: int = 0) -> int:
    target = max(isqrt(2 * n) // M, 3)
    seen = 0
    for cand in range(target | 1, target + 100_000_000, 2):
        if is_prime(cand) and jacobi(n, cand) == 1:
            if seen == skip:
                return cand
            seen += 1
    raise RuntimeError("no a found")


def mpqs(n: int, B: int = 2000, M: int = 1 << 16, max_polys: int = 24, tick=None):
    """Return a nontrivial factor of n, or None. See the module docstring."""
    if n % 2 == 0:
        return 2
    r = isqrt(n)
    if r * r == n:
        return r
    fb = [p for p in primes_upto(B) if jacobi(n, p) == 1]
    size = 2 * M + 1
    idx = np.arange(-M, M + 1, dtype=np.int64)
    rels = []
    for poly in range(max_polys):
        if tick is not None:
            tick()
        a = _choose_a(n, M, skip=poly)
        b = tonelli(n % a, a)
        if b % 2 == 0:
            b = a - b
        if (b * b - n) % (2 * a) != 0:
            b += a
        c0 = (b * b - n) // a
        logs = np.zeros(size)
        for p in fb:
            if a % p == 0:
                continue
            rp = tonelli(n % p, p)
            ainv = pow(a, -1, p)
            for sgn in ((1,) if (p == 2 or rp == 0) else (1, -1)):
                x0 = ((-b + sgn * rp) * ainv) % p
                start = (x0 + M) % p
                if 0 <= start < size:
                    logs[start::p] += log2(p)
        # |Q(x)| ~ a*M^2 dominates the window; rank candidates by how close
        # their accumulated factor-base log comes to the value magnitude.
        value_log = log2(a) + 2.0 * log2(M)
        thresh = value_log - 10.0
        cand = np.where(logs > thresh)[0]
        for xi in cand:
            x = int(idx[xi])
            v = a * x * x + 2 * b * x + c0      # exact Python integer
            sign = 1 if v > 0 else -1
            v = abs(v)
            e = [0] * len(fb)
            for i, p in enumerate(fb):
                if a % p == 0:
                    continue
                while v % p == 0:
                    e[i] += 1
                    v //= p
            if v != 1:
                continue
            if tick is not None:
                tick()
            e.append(1 if sign < 0 else 0)
            rels.append((x, a, b, e))
        if len(rels) >= len(fb) + 1 + len({a for _, a, _, _ in rels}) + 16:
            break
    if len(rels) < len(fb) + 1 + len({a for _, a, _, _ in rels}) + 4:
        return None
    # Each distinct polynomial coefficient a contributes its own parity
    # column, so the GF(2) kernel enforces every a-count parity instead of
    # filtering dependencies afterwards.
    distinct_a = sorted({a for _, a, _, _ in rels})
    a_index = {a: i for i, a in enumerate(distinct_a)}
    width = len(fb) + 1 + len(distinct_a)
    rows = []
    for _, a, _, e in rels:
        row = [e[i] & 1 for i in range(len(fb) + 1)] + [0] * len(distinct_a)
        row[len(fb) + 1 + a_index[a]] = 1
        rows.append(row)
    for c in _gf2_kernel_combinations(rows):
        if tick is not None:
            tick()
        X, tot = 1, [0] * width
        for j, (x, a, b, e) in enumerate(rels):
            if c[j]:
                X = X * (a * x + b) % n
                for i in range(len(fb) + 1):
                    tot[i] += e[i]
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