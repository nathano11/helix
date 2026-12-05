"""Exact two-coordinate mod-2 codec and bounded experimental factor search.

The alphabet fixes low bits first: A=00, C=01, G=10, T=11, with the first
bit belonging to x. A point retains depth, including trailing A letters.

The search lifts x*y == n (mod 2**depth), pruning only impossible residue
classes and sound finite-domain/product intervals. A recipe may permute all
four children; it cannot remove a child, change the checker, or extend budgets.
This is elementary modular pruning, not a general factorization speed claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

ALPHABET = ("A", "C", "G", "T")
LETTER_BITS = {"A": (0, 0), "C": (0, 1), "G": (1, 0), "T": (1, 1)}
BITS_LETTER = {bits: letter for letter, bits in LETTER_BITS.items()}
CODEC_VERSION = "dyadic-point-v1"
FACTOR_VERSION = "dyadic-factor-v1"
MAX_CODEC_DEPTH = 64
MAX_N = 65535
MAX_EVALUATIONS = 1_000_000


@dataclass(frozen=True)
class DyadicPoint:
    x: int
    y: int
    depth: int

    def __post_init__(self):
        if type(self.depth) is not int or not 0 <= self.depth <= MAX_CODEC_DEPTH:
            raise ValueError(f"depth must be an integer from 0 through {MAX_CODEC_DEPTH}")
        if any(type(value) is not int or not 0 <= value < (1 << self.depth) for value in (self.x, self.y)):
            raise ValueError("coordinates must be integers in the depth's residue range")


def _point(value):
    if not isinstance(value, DyadicPoint):
        raise ValueError("expected DyadicPoint(x, y, depth)")
    return value


def encode(strand):
    """Encode low-bit-first strand to an immutable point with explicit depth."""
    if not isinstance(strand, str) or len(strand) > MAX_CODEC_DEPTH or any(letter not in LETTER_BITS for letter in strand):
        raise ValueError("strand must contain only A, C, G and T within the codec depth limit")
    x = y = 0
    for bit, letter in enumerate(strand):
        a, b = LETTER_BITS[letter]
        x |= a << bit
        y |= b << bit
    return DyadicPoint(x, y, len(strand))


def decode(point):
    """Recover the entire strand, including trailing A letters."""
    point = _point(point)
    return "".join(BITS_LETTER[((point.x >> bit) & 1, (point.y >> bit) & 1)] for bit in range(point.depth))


def lift(point, letter):
    """Append one bit to each coordinate, preserving every earlier bit."""
    point = _point(point)
    if not isinstance(letter, str) or letter not in LETTER_BITS or point.depth >= MAX_CODEC_DEPTH:
        raise ValueError("lift requires one alphabet letter and room for another depth")
    a, b = LETTER_BITS[letter]
    return DyadicPoint(point.x + (a << point.depth), point.y + (b << point.depth), point.depth + 1)


def truncate(point, depth):
    """Reduce both residues to a specified earlier depth."""
    point = _point(point)
    if type(depth) is not int or not 0 <= depth <= point.depth:
        raise ValueError("truncation depth must lie between zero and the current depth")
    mask = (1 << depth) - 1
    return DyadicPoint(point.x & mask, point.y & mask, depth)


def crossover(lower_parent, upper_parent, depth):
    """Keep the low `depth` letters of lower_parent and the rest of upper_parent.

    Parents must share a total depth; crossover never changes resolution.
    """
    lower_parent, upper_parent = _point(lower_parent), _point(upper_parent)
    if lower_parent.depth != upper_parent.depth:
        raise ValueError("crossover parents must have equal depth")
    if type(depth) is not int or not 0 <= depth <= lower_parent.depth:
        raise ValueError("crossover depth must lie within the parents")
    low = (1 << depth) - 1
    high = ((1 << lower_parent.depth) - 1) ^ low
    return DyadicPoint((lower_parent.x & low) | (upper_parent.x & high),
                       (lower_parent.y & low) | (upper_parent.y & high), lower_parent.depth)


# Explicit aliases make the codec convenient without changing its representation.
encode_strand = encode
decode_point = decode


class _Exhausted(Exception):
    pass


def _first_at_least(residue, modulus, lower):
    return residue + ((lower - residue + modulus - 1) // modulus) * modulus


def _last_at_most(residue, modulus, upper):
    return residue + ((upper - residue) // modulus) * modulus


def run_dyadic_factor(n, max_evaluations=100_000, timeout_ms=1000, *, child_order=ALPHABET):
    """Find a nontrivial factor pair of 2 <= n <= 65535 within hard budgets.

    Evaluations count the root and every generated child, including rejected
    children, before generation. Each node has a constant number of bounded
    integer checks. `work_units` separately counts the named check stages; it
    is not a CPU instruction count or a claim of equivalence to trial division.
    A prime result is emitted only after exhaustive coverage by sound pruning.
    Exhaustion never implies primality. No generated code, I/O or persistence.
    """
    started = time.perf_counter()
    trace = {"evaluations": 0, "generated_children": 0, "expanded_nodes": 0,
             "congruence_checks": 0, "domain_checks": 0, "product_bound_checks": 0,
             "exact_checks": 0, "pruned_congruence": 0, "pruned_domain": 0,
             "pruned_product": 0, "terminal_nodes": 0, "max_depth_reached": 0,
             "work_units": 0}

    def receipt(status, *, pair=None, reason=None, exhaustive=False):
        return {"schema_version": 1, "arm_version": FACTOR_VERSION, "n": n if type(n) is int and 0 <= n <= MAX_N else None,
                "status": status, "pair": pair, "reason": reason,
                "verification": {"passed": status in ("factored", "prime"),
                    "method": "exact_product" if status == "factored" else "exhaustive_sound_pruning" if status == "prime" else None,
                    "exhaustive_completion": exhaustive},
                "trace": dict(trace), "elapsed_ms": round((time.perf_counter() - started) * 1000, 6),
                "cost_unit": "one root/child proposal including all its bounded checks",
                "work_unit_scope": "proposal + congruence/domain/product/verification stages, not CPU instructions",
                "speed_claim": "none"}

    if type(n) is not int or not 2 <= n <= MAX_N:
        return receipt("rejected", reason=f"n must be an integer from 2 through {MAX_N}")
    if type(max_evaluations) is not int or not 0 <= max_evaluations <= MAX_EVALUATIONS:
        return receipt("rejected", reason=f"max_evaluations must be an integer from 0 through {MAX_EVALUATIONS}")
    if type(timeout_ms) not in (int, float) or not 0 <= timeout_ms <= 60000 or not math.isfinite(timeout_ms):
        return receipt("rejected", reason="timeout_ms must be finite and between 0 and 60000")
    if not isinstance(child_order, (list, tuple)) or len(child_order) != 4 or any(type(x) is not str for x in child_order) or set(child_order) != set(ALPHABET):
        return receipt("rejected", reason="child_order must be a permutation of A,C,G,T")
    child_order = tuple(child_order)
    max_depth = n.bit_length()
    x_upper, y_upper = math.isqrt(n), n // 2
    deadline = started + timeout_ms / 1000
    exhaustion_reason = None

    def check_time():
        nonlocal exhaustion_reason
        if time.perf_counter() >= deadline:
            exhaustion_reason = "timeout_ms reached"
            raise _Exhausted

    def charge(child=False):
        nonlocal exhaustion_reason
        check_time()
        if trace["evaluations"] >= max_evaluations:
            exhaustion_reason = "max_evaluations reached"
            raise _Exhausted
        trace["evaluations"] += 1
        trace["work_units"] += 1
        if child:
            trace["generated_children"] += 1

    def visit(x, y, depth):
        # Caller charges before constructing this node, including eventual rejects.
        trace["max_depth_reached"] = max(trace["max_depth_reached"], depth)
        modulus = 1 << depth
        trace["congruence_checks"] += 1
        trace["work_units"] += 1
        if (x * y - n) % modulus:
            trace["pruned_congruence"] += 1
            return None

        # Every valid completion has 2 <= x <= sqrt(n), x <= y <= n//2.
        # Intersect residue classes with those necessary finite bounds.
        trace["domain_checks"] += 1
        trace["work_units"] += 1
        xlo = _first_at_least(x, modulus, 2)
        yhi = _last_at_most(y, modulus, y_upper)
        xhi = _last_at_most(x, modulus, min(x_upper, yhi))
        ylo = _first_at_least(y, modulus, max(2, xlo))
        if xlo > xhi or ylo > yhi:
            trace["pruned_domain"] += 1
            return None

        trace["product_bound_checks"] += 1
        trace["work_units"] += 1
        if not xlo * ylo <= n <= xhi * yhi:
            trace["pruned_product"] += 1
            return None
        if xlo == xhi and ylo == yhi:
            trace["terminal_nodes"] += 1
            trace["exact_checks"] += 1
            trace["work_units"] += 1
            verified = 2 <= xlo <= ylo and xlo * ylo == n
            check_time()
            return [xlo, ylo] if verified else None
        if depth >= max_depth:
            # At 2**depth > n both bounded residue intervals are singletons.
            # An unreachable inconsistency must never turn into a prime claim.
            raise RuntimeError("Dyadic depth invariant failed")
        trace["expanded_nodes"] += 1
        for letter in child_order:
            charge(child=True)
            a, b = LETTER_BITS[letter]
            result = visit(x + a * modulus, y + b * modulus, depth + 1)
            if result is not None:
                return result
        return None

    try:
        charge()
        pair = visit(0, 0, 0)
        check_time()
    except _Exhausted:
        result = receipt("budget_exhausted", reason=exhaustion_reason)
    except RuntimeError as exc:
        result = receipt("rejected", reason=str(exc))
    else:
        result = receipt("factored", pair=pair) if pair is not None else receipt("prime", exhaustive=True)
    result.update({"budget": {"max_evaluations": max_evaluations, "timeout_ms": timeout_ms},
                   "max_depth": max_depth, "child_order": list(child_order),
                   "domain": {"x_min": 2, "x_max": x_upper, "y_min": 2, "y_max": y_upper, "x_le_y": True}})
    return result
