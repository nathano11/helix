"""ECPP (Atkin-Morain style) with the seven class-number-one discriminants.

Honest scope: the full ECPP needs Hilbert/Weber class polynomials for
arbitrary discriminants (precomputed tables); this module implements the
complete downrun for the seven class-number-one Weber polynomials
f_D(x) = x + c with D in {-7, -11, -19, -43, -67, -163} (the classic
constants; j(-163) = -640320^3 is the Ramanujan family). For those D the
root mod N is trivial, Cornacchia solves 4N = a^2 + |D| b^2, the curve
y^2 = x^3 + 3k x + 2k with k = j/(1728-j) has order N + 1 +- a on the
two twists, and the Goldwasser-Kilian certificate (a point P with
q * P = O for a prime q > (N^(1/4) + 1)^2) proves primality exactly, with
q recursively certified by the proven Miller-Rabin bound when q < 2**64.
Every step is bounded and ticked; the arithmetic mod N doubles as a
compositeness test (a failed inverse exposes a factor).
"""
from __future__ import annotations

import math

from .vendor.reimann_mpqs import primes_upto, tonelli

VERSION = "ecpp-class-one-v1"
_ODD_PRIMES_CACHE: dict[int, tuple[int, ...]] = {}


def _odd_primes_upto(limit: int) -> tuple[int, ...]:
    cached = _ODD_PRIMES_CACHE.get(limit)
    if cached is None:
        cached = tuple(p for p in primes_upto(limit) if p > 2)
        if len(_ODD_PRIMES_CACHE) < 8:
            _ODD_PRIMES_CACHE[limit] = cached
    return cached

# Weber polynomials f_D(x) = x + c for the class-number-one discriminants
# (D = -3 gives j = 0 and is excluded: the curve construction needs j != 0).
WEBER_C = {-7: 15, -11: 32, -19: 96, -43: 960, -67: 5280, -163: 640320}

# Learned discriminant order (measured on the 65-66 bit class): the
# downrun tries discriminants in this order per size class so the
# measured winners come first. Re-measured by measure_discriminant_order.
DISCRIMINANT_ORDER = (-3, -11, -19, -43, -163, -67, -7, -4, -15, -20, -24, -35, -40)

# Hilbert class polynomials for the h = 2 discriminants, computed by
# this repository's own mpmath j(tau) q-expansion (mp.dps = 120) and
# verified by the imaginary parts vanishing below 1e-100 plus the
# known root products: H_D(x) = x^2 + b x + c with (b, c) below.
# Coefficients are exact integers, never trusted from memory.
CLASS_POLYS = {
    -15: (1, 191025, -121287375),
    -20: (1, -1264000, -681472000),
    -24: (1, -4834944, 14670139392),
    -35: (1, 117964800, -134217728000),
    -40: (1, -425692800, 9103145472000),
}


def _jacobi_symbol(a: int, n: int) -> int:
    """Jacobi symbol (a | n) for odd positive n."""
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def measure_discriminant_order(samples: list[int], budget_factory=None) -> dict:
    """Count which discriminant's descent certifies each sample prime;
    the measured order becomes the downrun's iteration order (learning)."""
    import time
    from . import arms
    counts = {d: 0 for d in (-3, -7, -11, -19, -43, -67, -163)}
    for value in samples:
        for d in (-3, -7, -11, -19, -43, -67, -163):
            budget = (budget_factory() if budget_factory is not None
                      else arms._Budget(16_000_000, time.perf_counter() + 120))
            if d == -3:
                if _jacobi_symbol(-3, value) != 1:
                    continue
                try:
                    r0 = tonelli((-3) % value, value)
                except ValueError:
                    continue
                if (r0 + 3) % 2:
                    r0 = value - r0
                solution = cornacchia_4n(value, 3, r0)
                if solution is None:
                    continue
                a_value, _b_value = solution
                m_candidate = value + 1 + a_value
            else:
                if _jacobi_symbol(d, value) != 1:
                    continue
                try:
                    r0 = tonelli((-abs(d)) % value, value)
                except ValueError:
                    continue
                if (r0 - d) % 2:
                    r0 = value - r0
                solution = cornacchia_4n(value, abs(d), r0)
                if solution is None:
                    continue
                a_value, _b_value = solution
                m_candidate = value + 1 - a_value
            hit = False
            for m_candidate in (value + 1 - a_value, value + 1 + a_value):
                if m_candidate <= 0:
                    continue
                q = _large_prime_factor(m_candidate, budget, 100_000)
                if (q is not None
                        and q > (math.isqrt(math.isqrt(value)) + 1) ** 2
                        and q < arms._DETERMINISTIC_MR_BOUND and q != value):
                    counts[d] += 1
                    hit = True
                    break
            if hit:
                break  # first-hit attribution per sample
    ranked = sorted(counts, key=lambda d: (-counts[d], d))
    return {"counts": counts, "order": ranked}


def cornacchia(m: int, d: int, r0: int) -> tuple[int, int] | None:
    """Solve x^2 + d y^2 = m given r0^2 == -d (mod m); standard walk."""
    limit = math.isqrt(m)
    r, r_prev = r0 % m, m
    while r > limit and r > 0:
        r, r_prev = r_prev % r, r
    if (m - r * r) % d:
        return None
    y2 = (m - r * r) // d
    y = math.isqrt(y2)
    if y * y != y2:
        return None
    return r, y


def cornacchia_4n(n: int, d: int, r0: int) -> tuple[int, int] | None:
    """Modified Cornacchia (Cohen Alg. 1.5.3): solve x^2 + d y^2 = 4*n starting at r_prev = 2*n."""
    two_n = 2 * n
    four_n = 4 * n
    limit = math.isqrt(four_n)
    r_prev = two_n
    r = r0 % two_n
    if r < n:
        r = two_n - r
    while r > limit and r > 0:
        r, r_prev = r_prev % r, r
    rem = four_n - r * r
    if rem < 0 or rem % d:
        return None
    y2 = rem // d
    y = math.isqrt(y2)
    if y * y != y2:
        return None
    return r, y


def _weber_j(d: int, n: int) -> int | None:
    """j-invariant from the simplified Weber root w = -c: j = w^3.
    Verified against the classic values: j(-7) = -15^3, j(-11) = -32^3,
    j(-19) = -96^3, j(-43) = -960^3, j(-67) = -5280^3 and the Ramanujan
    family j(-163) = -640320^3."""
    c = WEBER_C[d] % n
    if c == 0:
        return None
    return pow((-c) % n, 3, n)


def _curve_params(j: int, n: int) -> tuple[int, int] | None:
    """E: y^2 = x^3 + 3k x + 2k with k = j / (1728 - j); None if singular."""
    try:
        k = j * pow((1728 - j) % n, -1, n) % n
    except (ValueError, ZeroDivisionError):
        return None
    if k == 0 or k == (-1 % n):
        return None  # singular mod n
    return (3 * k) % n, (2 * k) % n


def _point(n: int, a_coef: int, b_coef: int, budget, start_x: int = 1):
    """A point on y^2 = x^3 + a x + b mod n, or None when the search
    fails (non-residues); every sqrt and inverse is one bounded step."""
    for x in range(start_x, start_x + 256):
        budget.tick()
        xm = x % n
        rhs = (xm * xm * xm + a_coef * xm + b_coef) % n
        try:
            y = tonelli(rhs, n)
        except ValueError:
            continue
        if (y * y) % n != rhs:
            continue
        return (xm, y % n)
    return None


def _ec_add(p1, p2, a_coef, n):
    """Affine chord-tangent addition; raises ValueError on a non-unit,"""
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1[0] % n, p1[1] % n
    x2, y2 = p2[0] % n, p2[1] % n
    if x1 == x2:
        if (y1 + y2) % n == 0:
            return None
        if y1 != y2:
            raise ValueError("non-unit y difference on equal x (composite modulus)")
        slope = (3 * x1 * x1 + a_coef) * pow((2 * y1) % n, -1, n) % n
    else:
        slope = (y2 - y1) * pow((x2 - x1) % n, -1, n) % n
    x3 = (slope * slope - x1 - x2) % n
    y3 = (slope * (x1 - x3) - y1) % n
    return x3, y3


def _ec_mul(point, exponent, a_coef, n, budget) -> tuple | None:
    """exponent * point with the double-and-add law; every bit is one
    bounded step. A failed inverse means n is composite: the gcd is
    checked by the caller via the raised ValueError."""
    result = None
    addend = point
    while exponent:
        if exponent & 1:
            result = _ec_add(result, addend, a_coef, n)
        exponent >>= 1
        if exponent:
            budget.tick()
            addend = _ec_add(addend, addend, a_coef, n)
    return result


def _large_prime_factor(m: int, budget, trial_limit: int) -> int | None:
    """A prime factor q of m above trial_limit's reach, found by bounded
    prime trial division (including factors of 2) plus the caller's
    deterministic primality test on the cofactor."""
    from . import arms
    if m < 2:
        return None
    remaining = m
    small = 1
    while remaining % 2 == 0:
        budget.tick()
        remaining //= 2
        small *= 2
    if remaining == 1:
        return None
    for divisor in _odd_primes_upto(trial_limit):
        if divisor * divisor > remaining:
            break
        budget.tick()
        if remaining % divisor == 0:
            while remaining % divisor == 0:
                budget.tick()
                remaining //= divisor
                small *= divisor
            if remaining == 1:
                return None
    if remaining > 1:
        budget.tick()
        if arms._is_prime_deterministic(remaining, budget) is True:
            return remaining
        if arms._is_prime_deterministic(small, budget) is False and small > 1:
            return None
    return None


def _quadratic_nonresidue(n: int, budget) -> int | None:
    """Smallest integer g >= 2 with Jacobi symbol (g | n) == -1."""
    for g in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73):
        budget.tick()
        if _jacobi_symbol(g, n) == -1:
            return g
    return None


def ecpp_certify(n: int, budget, *, lower_q: int = 1) -> bool | None:
    """Goldwasser-Kilian certificate over class-number-1 and h=2 curves.

    True = proven prime, False = proven composite (a factor exposed),
    None = this module's discriminants cannot decide n.
    """
    from . import arms
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    r2 = math.isqrt(n)
    if r2 * r2 == n:
        return False
    # Exact Goldwasser-Kilian ceiling 4th-root soundness bound: q > (ceil(n^(1/4)) + 1)^2
    r4 = math.isqrt(math.isqrt(n))
    if r4 ** 4 < n:
        r4 += 1
    gk_bound = (r4 + 1) ** 2
    bound = max(int(lower_q), gk_bound)
    nr = _quadratic_nonresidue(n, budget)
    nr2 = (nr * nr) % n if nr is not None else 4 % n
    nr3 = (nr2 * nr) % n if nr is not None else 8 % n
    for d in DISCRIMINANT_ORDER:
        budget.tick()
        if d == -4:
            if n % 4 != 1:
                continue
            budget.tick()
            try:
                r0_neg1 = tonelli(n - 1, n)
            except ValueError:
                continue
            if (r0_neg1 * r0_neg1) % n != n - 1:
                continue
            solution = cornacchia(n, 1, r0_neg1)
            if solution is None:
                continue
            u_val, v_val = solution
            a_value, b_value = 2 * u_val, v_val
        else:
            if _jacobi_symbol(d, n) != 1:
                continue
            budget.tick()
            try:
                r0 = tonelli((-abs(d)) % n, n)
            except ValueError:
                continue
            if (r0 * r0) % n != (-abs(d)) % n:
                continue
            if (r0 - d) % 2:
                r0 = n - r0
            solution = cornacchia_4n(n, abs(d), r0)
            if solution is None:
                continue
            a_value, b_value = solution
        # Filter candidate group orders through _large_prime_factor BEFORE
        # constructing curves or searching for points so hopeless orders cost
        # no EC arithmetic.
        if d == -4:
            candidate_orders = (n + 1 - a_value, n + 1 + a_value,
                                n + 1 - 2 * b_value, n + 1 + 2 * b_value)
            g = nr if nr is not None else 2
            curves = ((1, 0), (g % n, 0), (g * g % n, 0), (g * g * g % n, 0))
            options = []
            for m_candidate in candidate_orders:
                q = _large_prime_factor(m_candidate, budget, 100_000)
                if q is None or q <= bound or q == n or q >= arms._DETERMINISTIC_MR_BOUND:
                    continue
                for a_t, b_t in curves:
                    options.append((a_t, b_t, m_candidate, q))
        elif d == -3:
            if (n - 1) % 3 != 0:
                continue
            candidate_orders = (
                n + 1 + a_value, n + 1 - a_value,
                n + 1 + (a_value + 3 * b_value) // 2, n + 1 - (a_value + 3 * b_value) // 2,
                n + 1 + (a_value - 3 * b_value) // 2, n + 1 - (a_value - 3 * b_value) // 2,
            )
            valid_orders = []
            for m_candidate in dict.fromkeys(candidate_orders):
                q = _large_prime_factor(m_candidate, budget, 100_000)
                if q is not None and bound < q < arms._DETERMINISTIC_MR_BOUND and q != n:
                    valid_orders.append((m_candidate, q))
            if not valid_orders:
                continue
            noncube = 2
            while noncube < 64:
                budget.tick()
                if pow(noncube, (n - 1) // 3, n) != 1:
                    break
                noncube += 1
            nc = noncube % n
            nc2 = (nc * nc) % n
            curves = [(0, 1), (0, nc), (0, nc2)]
            if nr is not None:
                curves.extend([(0, nr3), (0, nc * nr3 % n), (0, nc2 * nr3 % n)])
            options = [(a_t, b_t, m_c, q_c) for m_c, q_c in valid_orders for a_t, b_t in curves]
        else:
            valid_orders = []
            for m_candidate in (n + 1 - a_value, n + 1 + a_value):
                q = _large_prime_factor(m_candidate, budget, 100_000)
                if q is not None and bound < q < arms._DETERMINISTIC_MR_BOUND and q != n:
                    valid_orders.append((m_candidate, q))
            if not valid_orders:
                continue
            curves = []
            if d in CLASS_POLYS:
                _lead, b_poly, c_poly = CLASS_POLYS[d]
                disc = (b_poly * b_poly - 4 * c_poly) % n
                try:
                    root_disc = tonelli(disc, n)
                except ValueError:
                    continue
                if (root_disc * root_disc) % n != disc:
                    continue
                half_inv = pow(2, -1, n)
                for sgn in (1, -1):
                    j_root = ((-b_poly + sgn * root_disc) * half_inv) % n
                    params = _curve_params(j_root, n)
                    if params is None:
                        continue
                    a_poly, b_poly_coef = params
                    curves.append((a_poly, b_poly_coef))
                    curves.append((a_poly * nr2 % n, b_poly_coef * nr3 % n))
            else:
                j = _weber_j(d, n)
                if j is None:
                    continue
                params = _curve_params(j, n)
                if params is None:
                    continue
                a_coef, b_coef = params
                curves.append((a_coef, b_coef))
                curves.append((a_coef * nr2 % n, b_coef * nr3 % n))
            options = [(a_t, b_t, m_c, q_c) for m_c, q_c in valid_orders for a_t, b_t in curves]
        for a_t, b_t, m_candidate, q in options:
            # Verify curve non-singularity mod n before EC arithmetic: gcd(4 a^3 + 27 b^2, n) == 1
            disc_g = math.gcd((4 * pow(a_t, 3, n) + 27 * pow(b_t, 2, n)) % n, n)
            if 1 < disc_g < n:
                return False
            if disc_g == n:
                continue
            cur_x = 1
            for _attempt in range(39):
                point = _point(n, a_t, b_t, budget, start_x=cur_x)
                if point is None:
                    break
                cur_x = point[0] + 1
                try:
                    budget.tick()
                    witness = _ec_mul(point, m_candidate // q, a_t, n, budget)
                    if witness is None:
                        continue
                    budget.tick()
                    check_zero = _ec_mul(witness, q, a_t, n, budget)
                except (ValueError, ZeroDivisionError):
                    # a non-invertible denominator exposes a factor
                    return False
                if check_zero is None:
                    # Exact Goldwasser-Kilian proof: witness != O, q * witness == O,
                    # q prime and q > (n^(1/4) + 1)^2, and gcd(4 a^3 + 27 b^2, n) == 1.
                    return True
                # Order does not divide m_candidate: wrong twist for this order
                break
    return None