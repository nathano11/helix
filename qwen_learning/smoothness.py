"""Dickman's rho: exact smoothness probabilities for parameter choice.

rho(u) solves rho'(u) = -rho(u-1)/u with rho(u) = 1 on (0, 1]; it is the
probability that a random integer of size ~B**u is B-smooth. The table
is integrated once (trapezoid over fine u-steps, exact initial segment),
and the scheduler turns it into per-band parameters: B is chosen so the
expected smooth yield per polynomial meets the kernel requirement within
the a budget - measured in the constants study, adopted only if it wins.
"""
from __future__ import annotations

import math

VERSION = "smoothness-v1"
_RHO_STEP = 0.01
_RHO_MAX = 30.0
_RHO_TABLE: list[float] | None = None


def _build_table() -> list[float]:
    """Exact all-positive Dickman rho(u) via u*rho(u) = int_{u-1}^{u} rho(t) dt.

    - u in [0, 1] : rho(u) = 1.0 exactly
    - u in (1, 2] : rho(u) = 1 - ln(u) exactly
    - u > 2       : composite Simpson quadrature over the strictly positive
                    interval [u - 1, u] (100 even steps, ZERO subtraction ->
                    zero catastrophic cancellation even at u = 30 ~ 1e-46!).
    """
    steps_per_unit = int(round(1.0 / _RHO_STEP))  # 100 (even)
    count = int(round(_RHO_MAX / _RHO_STEP)) + 1
    table = [1.0] * count
    h = _RHO_STEP
    for i in range(steps_per_unit + 1, min(count, 2 * steps_per_unit + 1)):
        table[i] = 1.0 - math.log(i * h)
    # Composite Simpson over [i - S, i]:
    # u * rho[i] = (h/3) * (rho[i-S] + 4*rho[i-S+1] + 2*rho[i-S+2] + ... + 4*rho[i-1] + rho[i])
    # => rho[i] = ((h/3) * S_known) / (u - h/3)  (strictly positive!)
    h_over_3 = h / 3.0
    for i in range(2 * steps_per_unit + 1, count):
        u = i * h
        base = i - steps_per_unit
        acc = table[base]
        for k in range(1, steps_per_unit):
            acc += (4.0 if (k & 1) else 2.0) * table[base + k]
        table[i] = (h_over_3 * acc) / (u - h_over_3)
    return table


def _at(table: list[float], u: float) -> float:
    if u <= 0.0:
        return 1.0
    index = u / _RHO_STEP
    i = int(index)
    if i + 1 >= len(table):
        return table[-1]
    fraction = index - i
    return table[i] * (1.0 - fraction) + table[i + 1] * fraction


def rho(u: float) -> float:
    """Dickman's rho at u (cached table, built once)."""
    global _RHO_TABLE
    if _RHO_TABLE is None:
        _RHO_TABLE = _build_table()
    return _at(_RHO_TABLE, u)


def smooth_probability(bits: int, B: int) -> float:
    """Probability that a random bits-bit integer is B-smooth."""
    if bits <= 0 or B < 2:
        return 0.0
    u = bits * math.log(2.0) / math.log(B)
    return rho(u)


def expected_full_relations(bits: int, B: int, width: int, polynomials: int) -> float:
    """Expected count of B-smooth candidates across the sieve window."""
    # The sieve values are ~2**bits / sqrt-ish; the canonical estimate
    # uses the polynomial value size directly.
    probability = smooth_probability(bits, B)
    return width * polynomials * probability


def scheduled_siqs_params(bits: int) -> tuple[int, int, int]:
    """The smallest B whose expected full-smooth yield covers the kernel
    need (len(fb) + a-parity + margin) within the max_a budget, bounded
    by the same caps as the fixed bands."""
    width = 1 << 17 if bits > 110 else 1 << 16
    max_a_cap = 2400 if bits > 120 else (1200 if bits > 110 else (600 if bits > 96 else 200))
    kernel_margin = 24
    # SIQS polynomial values |Q(x)| ~ sqrt(n/2) * M have bit-length ~ bits/2 + log2(width);
    # size B so a modest ~120 polynomials (30 a-values) already cover the GF(2) kernel need.
    val_bits = max(8, bits // 2 + int(math.log2(width)))
    target_polys = min(4 * max_a_cap, 120)
    window_positions = 2 * width + 1
    for B in (2000, 3000, 4000, 6000, 8000, 12000, 16000, 20000, 24000):
        yield_ = expected_full_relations(val_bits, B, window_positions, target_polys)
        need = int(B / math.log(B)) + kernel_margin
        if yield_ >= need:
            max_a = max_a_cap
            return B, max_a, width
    return 16000, max_a_cap, width
