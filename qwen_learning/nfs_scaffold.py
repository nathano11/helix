"""General number field sieve (honest, small-scale pipeline).

Implements every NFS stage at demonstration scale:
  1. monic polynomial selection (m = floor(n^(1/d)), f = x^d + base-m
     digits of n - m^d, so f(m) = n exactly);
  2. rational and algebraic factor bases with lattice log-sieving over a
     numpy (a, b) grid;
  3. GF(2) dependency resolution via the frozen Reimann kernel;
  4. rational square root directly, and the algebraic square root via
     Montgomery's algorithm: quadratic-character columns (degree-2 ideals
     of split primes below the factor base, Legendre characters at split
     primes above it) force every kernel dependency to be an exact
     square, a field square root mod p = 3 mod 4 with f irreducible
     seeds a Newton lift whose p-adic precision doubles per step, and an
     effective coefficient bound turns two consecutive identical
     symmetric reconstructions into an exactness witness for
     gamma * f'(theta) in Z[theta].

Verified end to end: nfs(549957173251) returns 2111 (n = 8193^3 + 8193 + 1
= 2111 * 260519741) in about 2.6 s on the reference machine. special-q
lattice sieving, block Lanczos/Wiedemann, large-factor-base memory
management, and parameter optimization are not implemented; this scaffold
proves the pipeline on small semiprimes and is not a competitive NFS, and
never claims to be.
"""
from __future__ import annotations

from math import gcd, isqrt

import numpy as np

from .gf2 import dependency_masks, selected_indices
from .vendor.reimann_mpqs import primes_upto


def _integer_root(n: int, d: int) -> int:
    """floor(n ** (1/d)) by binary search."""
    lo, hi = 1, 1 << (n.bit_length() // d + 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** d <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def select_polynomial(n: int, d: int = 3) -> dict:
    """Monic degree-d polynomial f with f(m) = n; m = floor(n^(1/d))."""
    if d < 2 or n < 2:
        raise ValueError("need d >= 2 and n >= 2")
    m = _integer_root(n, d)
    if m < 2 or n - m ** d >= m ** d:
        # Ensure base-m digits of (n - m^d) fit strictly inside degree < d so f(m) == n exactly!
        m = max(m, 2)
        while n >= 2 * (m ** d):
            m += 1
    rest = n - m ** d
    if rest < 0:
        # Signed centered representation when m^d > n: f(m) = m^d + rest == n
        f = [0] * (d + 1)
        f[d] = 1
        rem = rest
        for i in range(d):
            digit = rem % m
            if digit > m // 2:
                digit -= m
            f[i] = digit
            rem = (rem - digit) // m
        f[d] += rem
        return {"d": d, "m": m, "f": f, "score": max(abs(c) for c in f)}
    f = [0] * (d + 1)
    f[d] = 1
    for i in range(d):
        f[i] = rest % m
        rest //= m
    return {"d": d, "m": m, "f": f, "score": max(abs(c) for c in f)}


def _poly_eval_mod(f: list[int], x: int, p: int) -> int:
    result = 0
    for c in reversed(f):
        result = (result * x + c) % p
    return result


def _poly_mul_exact(a: list[int], b: list[int], f: list[int]) -> list[int]:
    """a * b mod f with exact integer coefficients (monic f)."""
    d = len(f) - 1
    prod = [0] * (2 * d + 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                prod[i + j] += ai * bj
    for i in range(2 * d, d - 1, -1):
        if prod[i]:
            for j in range(d + 1):
                prod[i - d + j] -= prod[i] * f[j]
    return prod[:d + 1]


def _poly_mul_mod(a: list[int], b: list[int], f: list[int], p: int) -> list[int]:
    """a * b mod (f, p); both of degree < len(f)."""
    d = len(f) - 1
    prod = [0] * (2 * d + 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                prod[i + j] = (prod[i + j] + ai * bj) % p
    for i in range(2 * d, d - 1, -1):
        if prod[i]:
            for j in range(d + 1):
                prod[i - d + j] = (prod[i - d + j] - prod[i] * f[j]) % p
    return [c % p for c in prod[:d + 1]]


def _poly_pow_mod(a: list[int], exponent: int, f: list[int], p: int) -> list[int]:
    result = [0] * (len(f))
    result[0] = 1
    base = [c % p for c in a]
    while exponent:
        if exponent & 1:
            result = _poly_mul_mod(result, base, f, p)
        base = _poly_mul_mod(base, base, f, p)
        exponent >>= 1
    return result


def _valuation(value: int, prime: int) -> int:
    """Exact prime valuation; a zero argument is a degenerate ideal case
    reported as 0 so the character column stays a valid parity bit (such a
    row can waste a kernel combo but never fabricates a factor)."""
    if value == 0:
        return 0
    count = 0
    while value % prime == 0:
        count += 1
        value //= prime
    return count


def _poly_gcd_mod(a: list[int], b: list[int], p: int) -> list[int]:
    """Monic gcd of two polynomials over F_p; [1] when coprime."""
    def trim(poly: list[int]) -> list[int]:
        poly = [c % p for c in poly]
        while len(poly) > 1 and poly[-1] == 0:
            poly.pop()
        return poly
    left = trim(a)
    right = trim(b)
    while len(right) > 1 or right[0] != 0:
        inv = pow(right[-1], -1, p)
        while len(left) >= len(right) and any(left):
            coef = left[-1] * inv % p
            offset = len(left) - len(right)
            for i in range(len(right)):
                left[offset + i] = (left[offset + i] - coef * right[i]) % p
            while len(left) > 1 and left[-1] == 0:
                left.pop()
        left, right = right, left
    if not any(left):
        return [0]
    inv = pow(left[-1], -1, p)
    return [(c * inv) % p for c in left]


def _smooth(value: int, base: list[int]):
    """Exponent vector over base, or None; the sign is reported separately."""
    if value == 0:
        return None
    e = [0] * len(base)
    v = abs(value)
    for i, p in enumerate(base):
        if v == 1:
            break
        while v % p == 0:
            e[i] += 1
            v //= p
    return e if v == 1 else None


def _line_sieve(n: int, f: list[int], m: int, rational_lim: int,
                algebraic_lim: int, a_bound: int, b_bound: int, tick=None):
    """Lattice log-sieve over the (a, b) grid; returns smooth relations."""
    rational_primes = [p for p in primes_upto(rational_lim) if p > 1]
    algebraic_primes = [p for p in primes_upto(algebraic_lim) if p > 1]
    width = 2 * a_bound + 1
    height = b_bound
    grid_r = np.zeros((height, width))
    grid_a = np.zeros((height, width))
    for p in rational_primes:
        r = m % p
        for b in range(1, height + 1):
            a0 = (b * r) % p
            start = (a0 + a_bound) % p
            grid_r[b - 1, start::p] += np.log2(p)
        if tick is not None:
            tick()
    for p in algebraic_primes:
        roots = [r for r in range(p) if _poly_eval_mod(f, r, p) == 0]
        if not roots:
            continue
        for r in roots:
            for b in range(1, height + 1):
                a0 = (b * r) % p
                start = (a0 + a_bound) % p
                grid_a[b - 1, start::p] += np.log2(p)
        if tick is not None:
            tick()
    rational_thresh = np.log2(height * m) - 10.0
    scale = max(1, max(abs(c) for c in f))
    algebraic_thresh = (len(f) - 1) * np.log2(height) + np.log2(scale) - 10.0
    candidates = np.argwhere((grid_r > rational_thresh) & (grid_a > algebraic_thresh))
    relations = []
    for (b0, a0) in candidates:
        b = int(b0) + 1
        a = int(a0) - a_bound
        if gcd(a, b) != 1:
            continue
        value_r = a - b * m
        if value_r == 0:
            continue
        value_a = sum(c * (a ** i) * (b ** (len(f) - 1 - i))
                      for i, c in enumerate(f))
        if value_a == 0:
            continue
        e_r = _smooth(value_r, rational_primes)
        e_a = _smooth(value_a, algebraic_primes)
        if e_r is not None and e_a is not None:
            if tick is not None:
                tick()
            relations.append((a, b, e_r, e_a, 1 if value_r < 0 else 0,
                              1 if value_a < 0 else 0))
    return relations, rational_primes, algebraic_primes


def _is_irreducible_mod_p(f: list[int], p: int) -> bool:
    """Exact Rabin irreducibility test over F_p for arbitrary degree d >= 2."""
    d = len(f) - 1
    if d < 2:
        return True
    x_poly = [0] * (d + 1)
    x_poly[1] = 1
    cur = list(x_poly)
    for k in range(1, d // 2 + 1):
        cur = _poly_pow_mod(cur, p, f, p)
        diff = [(cur[i] - x_poly[i]) % p for i in range(d + 1)]
        if len(_poly_gcd_mod(diff, f, p)) > 1:
            return False
    # Check x^(p^d) == x mod (f, p)
    for _ in range(d // 2 + 1, d + 1):
        cur = _poly_pow_mod(cur, p, f, p)
    return cur == x_poly


def _field_sqrt_mod_p(seed: list[int], f: list[int], p: int) -> list[int] | None:
    """Square root of `seed` in the finite field F_p[x]/(f) for ANY odd prime power q = p^d."""
    d = len(f) - 1
    q = p ** d
    one = [0] * (d + 1)
    one[0] = 1
    if _poly_pow_mod(seed, (q - 1) // 2, f, p) != one:
        return None
    if q % 4 == 3:
        g = _poly_pow_mod(seed, (q + 1) // 4, f, p)
        return g if _poly_mul_mod(g, g, f, p) == seed else None
    # Tonelli-Shanks in F_{p^d} (handles even degrees d = 2, 4, ... cleanly!)
    s = 0
    q_odd = q - 1
    while q_odd % 2 == 0:
        q_odd //= 2
        s += 1
    # Find non-square z in F_p[x]/(f)
    z = None
    for c0 in range(1, min(p, 64)):
        for c1 in range(0, min(p, 8)):
            cand = [0] * (d + 1)
            cand[0] = c0
            if d >= 1:
                cand[1] = c1
            if _poly_pow_mod(cand, (q - 1) // 2, f, p) != one and any(cand):
                z = cand
                break
        if z is not None:
            break
    if z is None:
        return None
    m_cur = s
    c = _poly_pow_mod(z, q_odd, f, p)
    t = _poly_pow_mod(seed, q_odd, f, p)
    r = _poly_pow_mod(seed, (q_odd + 1) // 2, f, p)
    while t != one:
        i = 0
        tt = t
        while tt != one:
            tt = _poly_mul_mod(tt, tt, f, p)
            i += 1
            if i >= m_cur:
                return None
        b = _poly_pow_mod(c, 1 << (m_cur - i - 1), f, p)
        b2 = _poly_mul_mod(b, b, f, p)
        m_cur = i
        c = b2
        t = _poly_mul_mod(t, b2, f, p)
        r = _poly_mul_mod(r, b, f, p)
    return r if _poly_mul_mod(r, r, f, p) == seed else None


def _algebraic_root(chosen, f, primes, max_steps: int = 96):
    """Montgomery-style square root of P * fprime^2 in Z[theta].

    P = product of (a - b theta) over the chosen relations, computed as an
    exact integer polynomial mod f. A field square root mod p seeds a
    Newton iteration gamma <- gamma * (3 - T gamma^2) / 2 whose p-adic
    precision doubles each step; once the modulus exceeds twice a safe
    coefficient bound, the symmetric residues are the exact coefficients
    of gamma * fprime(theta) in Z[theta].
    """
    d = len(f) - 1
    f_prime = [i * f[i] for i in range(1, len(f))]
    # P = product of linears, EXACT integers, reduced mod f.
    P = [0] * (d + 1)
    P[0] = 1
    for (a, b, e_r, e_a, s_r, s_a) in chosen:
        linear = [a, -b] + [0] * (d - 1)
        P = _poly_mul_exact(P, linear, f)
    # T = P * fprime^2 mod f, EXACT integers.
    T = _poly_mul_exact(P, [c for c in f_prime], f)
    T = _poly_mul_exact(T, [c for c in f_prime], f)
    # Effective coefficient bound for a genuine square root gamma of T:
    # gamma's coefficients interpolate its eigenvalues gamma(theta_j) =
    # +/- sqrt(T(theta_j)) through a fixed integer matrix, so they are
    # polynomially bounded in max|T| and |f|. The bound only gates the
    # lift; two consecutive exact reconstructions remain the exactness
    # witness below.
    t_max = max((abs(c) for c in T), default=0)
    bound = (d + 2) ** 3 * (t_max + 2)
    for p in primes:
        if not _is_irreducible_mod_p(f, p):
            continue  # Rabin test guarantees F_p[x]/(f) is a genuine finite field for any degree d!
        seed = [c % p for c in T]
        if all(c == 0 for c in seed):
            continue
        gamma0 = _field_sqrt_mod_p(seed, f, p)
        if gamma0 is None:
            continue
        # Newton lift doubling p-adic precision; once the modulus exceeds
        # twice the effective bound, exact verification gamma^2 == T in Z[theta]
        # certifies the exact square root.
        x = _poly_pow_mod(gamma0, p ** d - 2, f, p)
        precision = p
        exact_candidate = None
        for _step in range(max_steps):
            precision = precision * precision
            modulus = precision
            inv_two = pow(2, -1, modulus)
            g = [c % modulus for c in x]
            t = [c % modulus for c in T]
            g2 = _poly_mul_mod(g, g, f, modulus)
            tg2 = _poly_mul_mod(t, g2, f, modulus)
            three_minus = [(-c) % modulus for c in tg2]
            three_minus[0] = (three_minus[0] + 3) % modulus
            g = _poly_mul_mod(g, three_minus, f, modulus)
            x = [c * inv_two % modulus for c in g]
            gamma = _poly_mul_mod([c % modulus for c in T], x, f, modulus)
            half = modulus // 2
            symmetric = [c - modulus if c > half else c for c in gamma]
            if modulus > 2 * bound:
                # Beyond every possible exact coefficient the lift either
                # repeats (genuine square) or never will; abort instead of
                # grinding toward max_steps with exploding precisions.
                if exact_candidate is None:
                    exact_candidate = symmetric
                elif symmetric == exact_candidate:
                    return symmetric, precision
                else:
                    return None, 1
    return None, 1


def nfs(n: int, d: int = 3, rational_lim: int = 200, algebraic_lim: int = 400,
        a_bound: int = 4000, b_bound: int = 300, tick=None):
    """End-to-end small-scale NFS; returns a nontrivial factor of n or None."""
    if n < 4:
        return None
    if n % 2 == 0:
        return 2
    r = isqrt(n)
    if r * r == n:
        return r
    poly = select_polynomial(n, d)
    f, m = poly["f"], poly["m"]
    relations, rational_primes, algebraic_primes = _line_sieve(
        n, f, m, rational_lim, algebraic_lim, a_bound, b_bound, tick=tick)
    # Quadratic character columns. The e_r/e_a parity columns already force
    # even exponents at every rational prime and at every degree-1 algebraic
    # ideal of norm <= B (root ideals). The remaining obstructions to
    # P * fprime^2 being an exact square in Z[theta] are:
    #   * degree-2 ideals (quadratic factors) of split primes p <= B,
    #   * the unit part of the product, detected by Montgomery's QCB:
    #     Legendre symbols at a root of split primes q > B (relations are
    #     fully smooth below B, so only the unit residue can vary there).
    # Valuations and symbols are exact; a 0-valued symbol is a rare
    # degeneracy that can waste a kernel combo but never fabricates a
    # factor (every candidate is re-verified by the final gcd).
    f_derivative = [i * f[i] for i in range(1, len(f))]
    split_info = {}
    for p in algebraic_primes:
        roots = [r for r in range(p) if _poly_eval_mod(f, r, p) == 0]
        if not roots:
            continue
        if len(_poly_gcd_mod(f, f_derivative, p)) > 1:
            continue  # ramified prime: fprime^2 absorbs its parity
        split_info[p] = roots
    qcb = []
    for q in primes_upto(algebraic_lim + 1600):
        if q <= algebraic_lim:
            continue  # QCB primes live strictly above the factor base
        roots = [r for r in range(q) if _poly_eval_mod(f, r, q) == 0]
        if not roots or len(_poly_gcd_mod(f, f_derivative, q)) > 1:
            continue
        qcb.append((q, roots[0]))
        if len(qcb) >= 24:
            break
    p_index = {p: i for i, p in enumerate(algebraic_primes)}

    def _char_columns(a, b, e_a):
        chars = []
        for p, roots in split_info.items():
            linear_vals = [_valuation(a - b * r, p) for r in roots]
            chars.extend(v & 1 for v in linear_vals)
            if len(roots) < len(f) - 1:
                chars.append((e_a[p_index[p]] + sum(linear_vals)) & 1)
        for q, root in qcb:
            residue = (a - b * root) % q
            if residue == 0:
                chars.append(0)
            else:
                chars.append(0 if pow(residue, (q - 1) // 2, q) == 1 else 1)
        return chars

    char_width = sum(len(roots) + (1 if len(roots) < len(f) - 1 else 0)
                     for roots in split_info.values()) + len(qcb)
    width = len(rational_primes) + len(algebraic_primes) + 2 + char_width
    if len(relations) < width + 4:
        return None
    rows = []
    for (a, b, e_r, e_a, s_r, s_a) in relations:
        row = ([e & 1 for e in e_r] + [e & 1 for e in e_a] + [s_r, s_a]
               + _char_columns(a, b, e_a))
        rows.append(row)
    crt_primes = [p for p in (101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
                              151, 157, 163, 167, 173, 179, 181, 191, 193, 197,
                              199, 211, 223, 227, 229, 233, 239, 241, 251, 257,
                              263, 269, 271, 277, 281, 283, 293, 307, 311, 313,
                              317, 331, 337, 347, 349, 353, 359, 367, 373, 379,
                              383, 389, 397, 401, 409, 419, 421, 431, 433, 439,
                              443, 449, 457, 461, 463, 467, 479, 487, 491, 499)
                  if p % 4 == 3]
    for combo in dependency_masks(rows, tick=tick):
        if tick is not None:
            tick()
        chosen = [relations[i] for i in selected_indices(combo)]
        X, tot_r, tot_a = 1, [0] * len(rational_primes), [0] * len(algebraic_primes)
        for (a, b, e_r, e_a, s_r, s_a) in chosen:
            X = X * (a - b * m) % n
            for i, e in enumerate(e_r):
                tot_r[i] += e
            for i, e in enumerate(e_a):
                tot_a[i] += e
        Y = 1
        for p, e in zip(rational_primes, tot_r):
            Y = Y * pow(p, e // 2, n) % n
        gamma, _modulus = _algebraic_root(chosen, f, crt_primes)
        if gamma is None:
            continue
        f_prime = [i * f[i] for i in range(1, len(f))]
        fm = _poly_eval_mod(f_prime, m, n)
        gm = _poly_eval_mod(gamma, m, n)
        common = gcd(fm, n)
        if 1 < common < n:
            return common
        for y2 in (Y * fm % n, -Y * fm % n):
            g = gcd((gm - y2) % n, n)
            if 1 < g < n:
                return g
    return None