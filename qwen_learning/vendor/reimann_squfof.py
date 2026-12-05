"""Frozen SQUFOF (Shanks square forms factorization), adapted from the
Reimann factorization tree.

Provenance: C:\\code\\reimann\\factorization\\squfof.py, read 2026-12-04 and
copied into this self-contained frozen module. Adaptations from the
original:

- Optional tick callable charges one bounded step per cycle iteration,
  per queue append and per multiplier, so the harness budget and deadline
  bound a run.

This is the Gower-Wagstaff continued-fraction description of SQUFOF with
the 16-multiplier race and the queue condition for proper square forms.
It walks the principal cycle of reduced forms of discriminant 4mN and
reads a factor from an ambiguous form -- the practical realization of
factoring through the 2-part of Cl(Q(sqrt N)). It returns a proper
divisor or None; the harness's independent exact checker certifies the
complete factorization.
"""
from __future__ import annotations

from math import gcd, isqrt


_MULTIPLIERS = [1, 3, 5, 7, 11, 3 * 5, 3 * 7, 3 * 11, 5 * 7, 5 * 11, 7 * 11,
                3 * 5 * 7, 3 * 5 * 11, 3 * 7 * 11, 5 * 7 * 11, 3 * 5 * 7 * 11]


def _squfof_one(n: int, m: int, tick):
    """Single-multiplier SQUFOF. Returns a factor of n, or None."""
    d = (2 * m * n) if (m * n) % 4 == 1 else (m * n)
    s = isqrt(d)
    if s * s == d:
        g = gcd(n, s)
        return g if 1 < g < n else None
    qhat = 1
    p = s
    q = d - p * p
    ell = 2 * isqrt(2 * isqrt(d))
    b = 2 * ell
    i = 0
    queue = []

    while True:
        if tick is not None:
            tick()
        little_q = (s + p) // q
        p_prime = little_q * q - p
        g = q // gcd(q, 2 * m)
        if g <= ell:
            queue.append(g)
            queue.append(p % g)
        t = qhat + little_q * (p - p_prime)
        qhat = q
        q = t
        p = p_prime
        if i % 2 == 0:
            r = isqrt(q)
            if r * r == q:
                z = 0
                while z < len(queue):
                    if r == queue[z] and (p - queue[z + 1]) % r == 0:
                        break
                    z += 2
                if z < len(queue):
                    if r > 1:
                        queue = queue[z + 2:]
                    elif r == 1:
                        return None
                else:
                    break
        i += 1
        if i > b:
            return None

    qhat = r
    p = p + r * ((s - p) // r)
    q = (d - p * p) // qhat

    for _ in range(1, b):
        if tick is not None:
            tick()
        little_q = (s + p) // q
        p_prime = little_q * q - p
        if p == p_prime:
            break
        t = qhat + little_q * (p - p_prime)
        qhat = q
        q = t
        p = p_prime

    q = q // gcd(q, 2 * m)
    return q


def squfof(n: int, tick=None):
    """Return a nontrivial factor of n, or None. Suitable to roughly 2**64."""
    if n < 4:
        return None
    if n % 2 == 0:
        return 2
    r = isqrt(n)
    if r * r == n:
        return r
    for m in _MULTIPLIERS:
        if tick is not None:
            tick()
        if m != 1:
            g = gcd(n, m)
            if 1 < g < n:
                return g
        f = _squfof_one(n, m, tick)
        if f is not None and 1 < f < n and n % f == 0:
            return f
    return None