"""Native exact Mersenne Lucas-Lehmer engine for HELIX.

This is a HELIX-native translation of the frontier Mersenne engine:
  - Crandall-Fagin (1994) irrational-base discrete weighted transform (IBDWT)
    real FFT for exponents >= 10,000, with a strict per-step rounding guard
    (max_round_err < 0.20) and automatic exact fallback if the guard is ever
    threatened,
  - zero-division Mersenne shift-add reduction for smaller exponents,
  - independent dual-radix verification: the prover uses the smallest 5-smooth
    FFT length N1, the verifier recomputes from scratch with the next larger
    5-smooth length N2.

The engine is exact and self-contained (NumPy only; gmpy2 is optional for the
small-exponent path). It never claims primality for a composite exponent and
always recomputes the sequence rather than trusting a prover.
"""
from __future__ import annotations

import math
import sys
from time import perf_counter
from typing import Any

import numpy as np

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

METHOD_IBDWT = "helix_mersenne_ibdwt"
METHOD_SHIFT = "helix_mersenne_shift"


def _is_prime_u64(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2^64 (fixed bases)."""
    if type(n) is not int or n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def choose_fft_len(exponent: int, *, alt: bool = False) -> int:
    """Choose a 5-smooth even FFT length N targeting ~16.8 bits/limb."""
    target = max(256, (exponent * 10 + 167) // 168)
    limit = target * 3 + 64
    smooths: list[int] = []
    v2 = 2
    while v2 <= limit:
        v3 = v2
        while v3 <= limit:
            v5 = v3
            while v5 <= limit:
                if v5 >= target:
                    smooths.append(v5)
                v5 *= 5
            v3 *= 3
        v2 <<= 1
    smooths.sort()
    if alt and len(smooths) >= 2:
        return smooths[1]
    return smooths[0] if smooths else (1 << target.bit_length())


def _ibdwt_ll(exponent: int, fft_len: int) -> tuple[bool, float] | None:
    """Exact Crandall-Fagin IBDWT Lucas-Lehmer core; None if the rounding guard fires."""
    j = np.arange(fft_len, dtype=np.int64)
    c0 = (j * exponent + fft_len - 1) // fft_len
    c1 = ((j + 1) * exponent + fft_len - 1) // fft_len
    widths = (c1 - c0).astype(np.int64)
    bases_i = (1 << widths).astype(np.int64)
    bases = bases_i.astype(np.float64)
    inv_bases = 1.0 / bases
    frac = (c0 * fft_len - j * exponent) / float(fft_len)
    w = np.exp2(frac)
    w_inv = np.exp2(-frac)

    x = np.zeros(fft_len, dtype=np.float64)
    x[0] = 4.0
    buf = np.empty(fft_len, dtype=np.float64)
    carry = np.empty(fft_len, dtype=np.float64)
    diff = np.empty(fft_len, dtype=np.float64)
    max_err = 0.0

    for _ in range(exponent - 2):
        np.multiply(x, w, out=buf)
        y = np.fft.rfft(buf)
        y *= y
        raw = np.fft.irfft(y, n=fft_len)
        raw *= w_inv
        np.rint(raw, out=x)
        np.subtract(raw, x, out=diff)
        np.abs(diff, out=diff)
        err = float(diff.max())
        if err > max_err:
            max_err = err
            if max_err >= 0.20:
                return None
        x[0] -= 2.0
        while True:
            np.multiply(x, inv_bases, out=carry)
            np.rint(carry, out=carry)
            if not carry.any():
                break
            np.multiply(carry, bases, out=diff)
            x -= diff
            x[1:] += carry[:-1]
            x[0] += carry[-1]

    xi = x.astype(np.int64)
    for _ in range(6):
        c = xi >> widths
        if not c.any():
            break
        xi -= c << widths
        xi[1:] += c[:-1]
        xi[0] += c[-1]
    is_zero = bool(np.all(xi == 0) or np.all(xi == bases_i - 1))
    return is_zero, max_err


def _ll_exact(exponent: int, *, alt_fft: bool = False) -> tuple[bool, str, dict[str, Any]]:
    """Exact LL core: IBDWT above 10,000, shift-add below."""
    if exponent == 2:
        return True, METHOD_SHIFT, {}
    if exponent >= 10000:
        n_fft = choose_fft_len(exponent, alt=alt_fft)
        res = _ibdwt_ll(exponent, n_fft)
        if res is not None:
            ok, max_err = res
            return ok, METHOD_IBDWT, {"fft_len": n_fft, "max_round_err": round(max_err, 8)}
    n = (1 << exponent) - 1
    try:
        from gmpy2 import mpz

        m = mpz(n)
        s = mpz(4)
        for _ in range(exponent - 2):
            sq = s * s - 2
            s = (sq & m) + (sq >> exponent)
            if s >= m:
                s -= m
        return bool(s == 0 or s == m), METHOD_SHIFT, {}
    except ImportError:
        s = 4
        for _ in range(exponent - 2):
            sq = s * s - 2
            s = (sq & n) + (sq >> exponent)
            if s >= n:
                s -= n
        return bool(s == 0 or s == n), METHOD_SHIFT, {}


def lucas_lehmer(exponent: int, *, alt_fft: bool = False) -> dict[str, Any]:
    """Exact Lucas-Lehmer test for M_p = 2^p - 1 with honest composite-exponent handling."""
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    if not _is_prime_u64(exponent):
        return {
            "exponent": exponent,
            "mersenne_prime": False,
            "method": "exponent_composite",
            "elapsed_ms": 0.0,
        }
    started = perf_counter()
    prime, method, extra = _ll_exact(exponent, alt_fft=alt_fft)
    # 2^p - 1 is never a power of 10, so floor(p * log10(2)) + 1 is exact in O(1).
    digits = int(exponent * math.log10(2.0)) + 1
    out = {
        "exponent": exponent,
        "bits": exponent,
        "digits": digits,
        "mersenne_prime": bool(prime),
        "method": method,
        "elapsed_ms": round((perf_counter() - started) * 1000.0, 3),
    }
    out.update(extra)
    return out


def prove_mersenne(exponent: int) -> dict[str, Any]:
    """Prove M_p with N1 and independently re-verify with a distinct N2 > N1."""
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    total_started = perf_counter()
    prove = lucas_lehmer(exponent, alt_fft=False)
    if not prove["mersenne_prime"]:
        result = dict(prove)
        result["verified"] = False
        result["verify_ms"] = 0.0
        result["total_ms"] = round((perf_counter() - total_started) * 1000.0, 3)
        return result
    verify = lucas_lehmer(exponent, alt_fft=True)
    verified = bool(verify["mersenne_prime"] and verify["method"] == prove["method"] == METHOD_IBDWT)
    if prove["method"] != METHOD_IBDWT:
        verified = bool(verify["mersenne_prime"])
    out = dict(prove)
    out.update({
        "verified": verified,
        "verify_alt_fft_len": verify.get("fft_len"),
        "verify_alt_max_round_err": verify.get("max_round_err"),
        "verify_ms": verify["elapsed_ms"],
        "total_ms": round((perf_counter() - total_started) * 1000.0, 3),
    })
    return out


def engine_capabilities() -> dict[str, Any]:
    """Report the native Mersenne engine capability (no external checkout needed)."""
    return {
        "engine": "helix_mersenne_ll",
        "native": True,
        "ibdwt_fft": True,
        "dual_radix_verification": True,
        "rounding_guard": 0.20,
        "numpy": np.__version__,
    }
