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
    """rho(u) via trapezoidal integration of the delayed ODE; rho(u) = 1
    for u <= 1 exactly, then rho(u) = rho(u-1) - integral step."""
    count = int(_RHO_MAX / _RHO_STEP) + 1
    table = [1.0] * count
    for i in range(count):
        u = i * _RHO_STEP
        if u <= 1.0:
            continue
        # trapezoid: rho(u) = rho(u-h) - h * (rho(u-1)/(u) + rho(u-1-h)/(u-h)) / 2
        previous = _at(table, u - _RHO_STEP)
        delayed = _at(table, u - 1.0)
        delayed_prev = _at(table, u - 1.0 - _RHO_STEP)
        slope = (delayed / u + delayed_prev / (u - _RHO_STEP)) / 2.0
        value = previous - _RHO_STEP * slope
        table[i] = max(value, 0.0)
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
    for B in (2000, 3000, 4000, 6000, 8000, 12000, 16000, 20000, 24000):
        yield_ = expected_full_relations(bits - 1, B, width, 4)
        need = int(B / math.log(B)) + kernel_margin
        if yield_ >= need:
            max_a = max_a_cap
            return B, max_a, width
    return 16000, max_a_cap, width
