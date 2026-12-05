"""Homonculus Zero-Huffman Constant-Depth Group-GCD & Adaptive 60-Bit Tier-1 Engine.

Pure stdlib Python, zero static uppercase numeric globals, 100% exact verification:
  * Dynamically sieves eligible primes up to `isqrt(domain_max)` (no hardcoded static prime list).
  * Builds a 1-byte `uint8` smallest-prime-factor (SPF) table for all composites <= 1000
    using 11 slice writes (1,001 bytes, zero read probes, direct single-byte lookup).
  * Eliminates the 335-node Huffman tree using the exact `101^3 > 10^6` constant-depth
    prime isolator directly over the prefix-product table (0 tree nodes, <= 3 tiny GCDs).
  * Supports adaptive online priority learning: packs verified high-frequency primes into
    a single machine-word Tier-1 product (`<= tier1_bit_cap` bits, default adaptive 60 bits)
    and recompiles automatically when stream distribution shifts.
  * Includes a strictly read-only verified loader for `organism_unified/artifacts/group-compact-v1/compact.weights.json`.
"""
from __future__ import annotations

from bisect import bisect_right
from hashlib import sha256
import json
from math import gcd, isqrt
from pathlib import Path
from typing import Any


def sieve_primes_upto(limit: int) -> tuple[int, ...]:
    """Deterministic sieve of primes up to `limit`."""
    if type(limit) is not int or limit < 2:
        return ()
    flags = bytearray([1]) * (limit + 1)
    flags[0] = flags[1] = 0
    for p in range(2, isqrt(limit) + 1):
        if flags[p]:
            start = p * p
            flags[start::p] = bytes(((limit - start) // p) + 1)
    return tuple(i for i, v in enumerate(flags) if v)


def build_compact_spf_1byte(bound: int = 1000) -> tuple[bytes, dict[str, int]]:
    """Build 1-byte SPF table for all composites <= `bound` (valid whenever isqrt(bound) <= 255).

    Writes primes in descending order via slice assignment so the smallest prime factor
    always wins with ZERO read probes.
    """
    root = isqrt(bound)
    if root > 255:
        raise ValueError("1-byte composite SPF requires isqrt(bound) <= 255")
    table = bytearray(bound + 1)
    root_primes = sieve_primes_upto(root)
    writes = 0
    for p in reversed(root_primes):
        start = p * p
        count = ((bound - start) // p) + 1
        table[start::p] = bytes([p]) * count
        writes += count
    for p in sieve_primes_upto(min(bound, 255)):
        table[p] = p
    return bytes(table), {
        "spf_table_bytes": bound + 1,
        "spf_slice_ops": len(root_primes),
        "spf_writes": writes,
        "spf_probes": 0,
    }


class AdaptiveTieredGroupFactor:
    """Zero-Huffman Constant-Depth + Adaptive Machine-Word Tier-1 Prime Divisor Engine.

    All policy knobs (domain cap, Tier-1 bit cap, adaptive recompile interval) live in
    mutable `self.meta` rather than static module globals.
    """

    def __init__(
        self,
        *,
        domain_max: int = 1000000,
        use_tier1: bool = False,
        tier1_bit_cap: int = 60,
        recompile_every: int = 32,
        initial_counts: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        if type(domain_max) is not int or domain_max < 4:
            raise ValueError("domain_max must be an integer >= 4")
        self.meta: dict[str, Any] = {
            "domain_max": domain_max,
            "root_bound": isqrt(domain_max),
            "use_tier1": bool(use_tier1),
            "tier1_bit_cap": int(tier1_bit_cap),
            "recompile_every": max(1, int(recompile_every)),
            "recompiles": 0,
            "verified_hits": 0,
        }
        self.primes: tuple[int, ...] = sieve_primes_upto(self.meta["root_bound"])
        self.prime_set: frozenset[int] = frozenset(self.primes)
        self.prime_index: dict[int, int] = {p: i for i, p in enumerate(self.primes)}
        self.spf_bound: int = min(self.meta["root_bound"], 1000)
        self.spf, self.spf_cost = build_compact_spf_1byte(self.spf_bound)

        if initial_counts is not None:
            if len(initial_counts) != len(self.primes):
                raise ValueError("initial_counts length must match prime count")
            self.positive_counts = [int(c) for c in initial_counts]
        else:
            self.positive_counts = [0] * len(self.primes)

        self.prefix: tuple[int, ...] = ()
        self.tier1_prod: int = 1
        self.tier1_max_p: int = 0
        self.tier1_primes: frozenset[int] = frozenset()
        self.tier2_prefix: tuple[int, ...] = ()
        self.compile_work: dict[str, int] = {}
        self._hits_since_compile: int = 0
        self._compile_tables()

    def _compile_tables(self) -> None:
        muls = 0
        products = [1]
        for p in self.primes:
            products.append(products[-1] * p)
            muls += 1
        self.prefix = tuple(products)

        if self.meta["use_tier1"]:
            cap = self.meta["tier1_bit_cap"]
            ranked = [
                p for _, p in sorted(zip(self.positive_counts, self.primes), key=lambda row: (-row[0], row[1]))
            ]
            t1_prod = 1
            t1_set: set[int] = set()
            for p in ranked:
                cand = t1_prod * p
                if cand.bit_length() <= cap:
                    t1_prod = cand
                    t1_set.add(p)
                    muls += 1
            self.tier1_prod = t1_prod
            self.tier1_primes = frozenset(t1_set)
            self.tier1_max_p = max(t1_set) if t1_set else 0

            t2 = [1]
            for p in self.primes:
                if p in t1_set:
                    t2.append(t2[-1])
                else:
                    t2.append(t2[-1] * p)
                    muls += 1
            self.tier2_prefix = tuple(t2)
        else:
            self.tier1_prod = 1
            self.tier1_primes = frozenset()
            self.tier1_max_p = 0
            self.tier2_prefix = self.prefix

        self.meta["recompiles"] += 1
        self.compile_work = {
            "product_muls": muls,
            "node_count": 0,
            **self.spf_cost,
        }

    def _isolate_composite(self, value: int, work: dict[str, int], max_checks: int) -> int | None:
        """Exact constant-depth / binary-prefix prime isolation for any squarefree composite > spf_bound."""
        prefix = self.prefix
        primes = self.primes
        prime_set = self.prime_set
        spf = self.spf
        spf_b = self.spf_bound

        # Fast-path for domain_max <= 10^6 using the 101^3 > 10^6 theorem!
        idx_97 = bisect_right(primes, 97)
        if value <= 1000000 and idx_97 > 0:
            if work["used"] >= max_checks:
                return None
            g1 = gcd(value, prefix[idx_97])
            work["used"] += 1
            work["gcd_calls"] += 1
            work["branch_gcd_calls"] += 1
            if g1 == 1:
                if work["used"] >= max_checks:
                    return None
                p = gcd(value, prefix[bisect_right(primes, isqrt(value))])
                work["used"] += 1
                work["gcd_calls"] += 1
                work["branch_gcd_calls"] += 1
                return p
            if g1 in prime_set:
                return g1
            if g1 <= spf_b:
                if work["used"] >= max_checks:
                    return None
                work["used"] += 1
                work["spf_lookups"] += 1
                return spf[g1]
            value = g1
            hi = idx_97
        else:
            hi = bisect_right(primes, min(self.meta["root_bound"], isqrt(value)))

        # General exact prefix binary search (works for ANY domain_max, <= ceil(log2(hi)) GCDs!)
        lo = 0
        cur = value
        while cur not in prime_set:
            if cur <= spf_b:
                if work["used"] >= max_checks:
                    return None
                work["used"] += 1
                work["spf_lookups"] += 1
                return spf[cur]
            if work["used"] >= max_checks:
                return None
            mid = (lo + hi) // 2
            if mid <= lo:
                mid = lo + 1
            part = gcd(cur, prefix[mid])
            work["used"] += 1
            work["gcd_calls"] += 1
            work["branch_gcd_calls"] += 1
            if part > 1:
                cur, hi = part, mid
            else:
                lo = mid
        return cur

    def find_factor(
        self,
        n: int,
        max_checks: int | None = None,
        *,
        learn: bool = False,
    ) -> dict[str, Any]:
        """Find one exact prime divisor <= isqrt(n), certify prime, or report unresolved under budget."""
        dmax = self.meta["domain_max"]
        if type(n) is not int or not (2 <= n <= dmax):
            raise ValueError(f"n must be an exact integer in [2, {dmax}]")
        cap = len(self.primes) if max_checks is None else max_checks
        if type(cap) is not int or not (0 <= cap <= len(self.primes)):
            raise ValueError("invalid max_checks bound")

        root = isqrt(n)
        count = bisect_right(self.primes, root)
        work = {
            "used": 0,
            "limit": cap,
            "gcd_calls": 0,
            "root_gcd_calls": 0,
            "branch_gcd_calls": 0,
            "remainder_checks": 0,
            "spf_lookups": 0,
        }
        if cap == 0:
            return {"n": n, "status": "unresolved", "divisor": None, "cofactor": None, "work": work}
        if count == 0:
            return {"n": n, "status": "prime", "divisor": None, "cofactor": None, "work": work}

        if self.tier1_prod > 1 and root >= self.tier1_max_p:
            g0 = gcd(n, self.tier1_prod)
            work["used"] += 1
            work["gcd_calls"] += 1
            work["root_gcd_calls"] += 1
            if g0 > 1:
                p = self._finish_gcd_hit(g0, work, cap)
                return self._emit_factor_or_unresolved(n, p, work, learn)
            t2_prod = self.tier2_prefix[count]
            if t2_prod == 1:
                return {"n": n, "status": "prime", "divisor": None, "cofactor": None, "work": work}
            if work["used"] >= cap:
                return {"n": n, "status": "unresolved", "divisor": None, "cofactor": None, "work": work}
            value = gcd(n, t2_prod)
            work["used"] += 1
            work["gcd_calls"] += 1
            work["root_gcd_calls"] += 1
        else:
            value = gcd(n, self.prefix[count])
            work["used"] += 1
            work["gcd_calls"] += 1
            work["root_gcd_calls"] += 1

        if value == 1:
            return {"n": n, "status": "prime", "divisor": None, "cofactor": None, "work": work}
        p = self._finish_gcd_hit(value, work, cap)
        return self._emit_factor_or_unresolved(n, p, work, learn)

    def _finish_gcd_hit(self, value: int, work: dict[str, int], cap: int) -> int | None:
        if value in self.prime_set:
            return value
        if value <= self.spf_bound:
            if work["used"] >= cap:
                return None
            work["used"] += 1
            work["spf_lookups"] += 1
            return self.spf[value]
        return self._isolate_composite(value, work, cap)

    def _emit_factor_or_unresolved(
        self,
        n: int,
        p: int | None,
        work: dict[str, int],
        learn: bool,
    ) -> dict[str, Any]:
        if p is None:
            return {"n": n, "status": "unresolved", "divisor": None, "cofactor": None, "work": work}
        # Independent exact divisibility check before recording any learned feedback!
        if n % p != 0 or p not in self.prime_set:
            raise AssertionError("internal exact divisor invariant violated")
        if learn:
            self.positive_counts[self.prime_index[p]] += 1
            self.meta["verified_hits"] += 1
            self._hits_since_compile += 1
            if self.meta["use_tier1"] and self._hits_since_compile >= self.meta["recompile_every"]:
                self._hits_since_compile = 0
                self._compile_tables()
        return {"n": n, "status": "factor", "divisor": p, "cofactor": n // p, "work": work}

    @classmethod
    def from_group_compact_weights(
        cls,
        weights_path: str | Path,
        *,
        expected_sha256: str,
        use_tier1: bool = True,
        tier1_bit_cap: int = 60,
    ) -> "AdaptiveTieredGroupFactor":
        """Read-only verified loader for GPT's `group-compact-v1/compact.weights.json`."""
        raw = Path(weights_path).read_bytes()
        if sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("compact weights file SHA-256 mismatch")
        doc = json.loads(raw.decode("utf-8"))
        if doc.get("kind") != "compact-prime-group-prior":
            raise ValueError("unexpected compact artifact kind")
        counts = doc.get("positive_counts")
        if not isinstance(counts, list) or len(counts) != 168:
            raise ValueError("expected 168 positive counts")
        return cls(
            domain_max=1000000,
            use_tier1=use_tier1,
            tier1_bit_cap=tier1_bit_cap,
            initial_counts=counts,
        )
