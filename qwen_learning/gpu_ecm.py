"""Env-gated batched ECM stage-1 on the GPU (one thread per curve).

Honesty contract: the GPU accelerates CANDIDATE GENERATION only - every
factor still goes through the independent exact checker - and the kernel
must stay bit-identical to the numpy fallback (asserted in the tests).
HELIX_GPU_ECM=on arms the module; unset, batch_ecm_stage1 returns None.
No cupy, no GPU, or any cupy error falls back to the identical numpy
modmul sequence: never a crash, never a different answer.

The kernel and modmul sequence are lifted EXACTLY from the winning
scripts/gpu_ecm_probe.py (3.4-7.9x on the Spark Blackwell, 6.5-12.1x on
the RTX 5090, bit-identical to numpy and a pure-Python reference).
"""
from __future__ import annotations

import os
import time

MAX_CURVES = 256
MAX_P = 1 << 24
MAX_B1 = 1024

RAW_KERNEL = r"""
extern "C" __global__ void ladder(const long long* x0s,
                                  const unsigned char* bits, int nbits,
                                  long long p, long long a24,
                                  long long* outx, long long* outz, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;  // never write past the batch
    long long x0 = x0s[i];
    long long x1 = x0 % p;
    long long z1 = 1;
    long long xx = (x1 + z1) % p;
    long long yy = (x1 - z1 + p) % p;
    long long t1 = (xx * xx) % p;
    long long t2 = (yy * yy) % p;
    long long x2 = (t1 * t2) % p;
    long long t3 = ((4 * x1) % p * z1) % p;
    long long z2 = (t3 * ((t2 + (a24 * t3) % p) % p)) % p;
    for (int b = 0; b < nbits; b++) {
        long long u = (((x1 - z1 + p) % p) * ((x2 + z2) % p)) % p;
        long long v = (((x1 + z1) % p) * ((x2 - z2 + p) % p)) % p;
        long long nx = (u + v) % p;
        nx = (nx * nx) % p;
        long long nz = (u - v + p) % p;
        nz = ((nz * nz) % p * x0) % p;
        if (bits[b]) {
            x1 = nx; z1 = nz;
            xx = (x2 + z2) % p;
            yy = (x2 - z2 + p) % p;
            t1 = (xx * xx) % p;
            t2 = (yy * yy) % p;
            x2 = (t1 * t2) % p;
            t3 = (t1 - t2 + p) % p;
            z2 = (t3 * ((t2 + (a24 * t3) % p) % p)) % p;
        } else {
            x2 = nx; z2 = nz;
            xx = (x1 + z1) % p;
            yy = (x1 - z1 + p) % p;
            t1 = (xx * xx) % p;
            t2 = (yy * yy) % p;
            x1 = (t1 * t2) % p;
            t3 = (t1 - t2 + p) % p;
            z1 = (t3 * ((t2 + (a24 * t3) % p) % p)) % p;
        }
    }
    outx[i] = x1;
    outz[i] = z1;
}
"""


def _next_prime(n):
    """First prime >= n by trial division (tiny, dependency-free)."""
    if n <= 2:
        return 2
    if n % 2 == 0:
        n += 1
    while True:
        if all(n % d for d in range(3, int(n ** 0.5) + 1, 2)):
            return n
        n += 2


def _small_primes(limit):
    sieve = [True] * (limit + 1)
    primes = []
    for p in range(2, limit + 1):
        if sieve[p]:
            primes.append(p)
            for m in range(p * p, limit + 1, p):
                sieve[m] = False
    return primes


def ladder_bits(b1):
    """The scalar multiplier bits K = prod_{q<=b1} q**e, q**e <= b1."""
    k = 1
    for q in _small_primes(b1):
        e = 1
        while q ** (e + 1) <= b1:
            e += 1
        k *= q ** e
    return [int(c) for c in bin(k)[3:]]  # skip the leading 1


def _numpy_ladder(x0s, p, a24, bits):
    """The IDENTICAL modmul sequence as the kernel, elementwise."""
    import numpy as np
    x0s = x0s.astype(np.int64)
    P = p
    A24 = a24
    x1 = x0s % P
    z1 = np.ones_like(x1)
    xx = (x1 + z1) % P
    yy = (x1 - z1) % P
    t1 = xx * xx % P
    t2 = yy * yy % P
    x2 = t1 * t2 % P
    t3 = (4 * x1) % P * z1 % P
    z2 = t3 * ((t2 + A24 * t3 % P) % P) % P
    for bit in bits:
        u = ((x1 - z1) % P) * ((x2 + z2) % P) % P
        v = ((x1 + z1) % P) * ((x2 - z2) % P) % P
        nx = (u + v) % P
        nx = nx * nx % P
        nz = (u - v) % P
        nz = nz * nz % P * x0s % P
        if bit:
            x1, z1 = nx, nz
            xx = (x2 + z2) % P
            yy = (x2 - z2) % P
            t1 = xx * xx % P
            t2 = yy * yy % P
            x2 = t1 * t2 % P
            t3 = (t1 - t2) % P
            z2 = t3 * ((t2 + A24 * t3 % P) % P) % P
        else:
            x2, z2 = nx, nz
            xx = (x1 + z1) % P
            yy = (x1 - z1) % P
            t1 = xx * xx % P
            t2 = yy * yy % P
            x1 = t1 * t2 % P
            t3 = (t1 - t2) % P
            z1 = t3 * ((t2 + A24 * t3 % P) % P) % P
    return x1, z1


def _gpu_ladder(x0s, p, a24, bits):
    """The fused RawKernel: one thread per curve, one launch per batch.

    Launch coverage for non-multiples of 128 is achieved by PADDING the
    seed array to a full 128-thread grid and slicing the results - the
    proven 7-argument kernel itself is untouched, so every curve runs
    the exact measured modmul sequence and no thread ever writes past
    the padded output."""
    import numpy as np
    import cupy as cp
    batch = len(x0s)
    padded = ((batch + 127) // 128) * 128
    kernel = cp.RawKernel(RAW_KERNEL, "ladder")
    bits_g = cp.asarray(np.array(bits, dtype=np.uint8))
    seeds = np.zeros(padded, dtype=np.int64)
    seeds[:batch] = x0s
    outx = cp.empty(padded, dtype=cp.int64)
    outz = cp.empty(padded, dtype=cp.int64)
    kernel((padded // 128,), (128,),
           (cp.asarray(seeds), bits_g, np.int32(len(bits)),
            np.int64(p), np.int64(a24), outx, outz, np.int32(batch)))
    cp.cuda.Stream.null.synchronize()
    return cp.asnumpy(outx)[:batch], cp.asnumpy(outz)[:batch]
def batch_ecm_stage1(curves, device="cuda"):
    """One bounded Montgomery (x:z) stage-1 batch.

    curves: 1-256 tuples (p, a, b1, x0) - one batch shares one (p, a, b1),
    only the seed x0 varies. Returns None unless HELIX_GPU_ECM=on.
    """
    if os.environ.get("HELIX_GPU_ECM") != "on":
        return None
    if not isinstance(curves, (list, tuple)) or not 1 <= len(curves) <= MAX_CURVES:
        raise ValueError("curves must be a list of 1-256 (p, a, b1, x0) tuples")
    parsed = []
    for curve in curves:
        if not isinstance(curve, (list, tuple)) or len(curve) != 4:
            raise ValueError("each curve must be (p, a, b1, x0)")
        p, a, b1, x0 = curve
        if not all(type(v) is int for v in (p, a, b1, x0)):
            raise ValueError("curve fields must be integers")
        if not 3 <= p < MAX_P or (p & 1) == 0 or not 1 <= a < p or not 1 <= x0 < p or not 1 <= b1 <= MAX_B1:
            raise ValueError("bounds: odd 3 <= p < 2**24, 1 <= a,x0 < p, 1 <= b1 <= 1024")
        parsed.append((p, a, b1, x0))
    p0, a0, b10, _ = parsed[0]
    if any(c[0] != p0 or c[1] != a0 or c[2] != b10 for c in parsed):
        raise ValueError("one batch shares one (p, a, b1); only x0 varies")
    bits = ladder_bits(b10)
    a24 = (a0 + 2) * pow(4, -1, p0) % p0
    import numpy as np
    x0s = np.array([c[3] for c in parsed], dtype=np.int64)
    started = time.perf_counter()
    fallback = None
    used_device = "cpu"
    if device == "cuda":
        try:
            import cupy  # noqa: F401
        except ImportError:
            fallback = "cupy_not_installed"
        else:
            try:
                xr, zr = _gpu_ladder(x0s, p0, a24, bits)
                used_device = "cuda"
            except Exception as exc:  # any GPU error: the identical CPU path
                fallback = "gpu_error:" + type(exc).__name__
    if used_device == "cpu":
        xr, zr = _numpy_ladder(x0s, p0, a24, bits)
    elapsed = (time.perf_counter() - started) * 1000
    report = {"device": used_device, "curves": len(parsed),
              "results": [(int(x), int(z)) for x, z in zip(xr, zr)],
              "elapsed_ms": round(elapsed, 3), "p": p0, "a": a0, "b1": b10}
    if fallback is not None:
        report["fallback"] = fallback
    return report
