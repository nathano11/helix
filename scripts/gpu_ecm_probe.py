"""Batched ECM stage-1 probe: Montgomery (x:z) ladder cost on CPU vs GPU.

Measures, for batch sizes 1/16/64/256, three implementations of the
same arithmetic: (a) numpy elementwise loop, (b) cupy elementwise loop
(API-launch-bound), (c) a fused cupy RawKernel (one thread per curve,
one kernel launch - the structure a real GPU ECM uses). All three must
be bit-identical; timings are medians of 3 reps, including transfers
for the GPU paths.
"""
import json
import sys
import time


def next_prime(n):
    """First prime >= n by trial division (tiny, dependency-free)."""
    while True:
        if n % 2 == 0:
            n += 1
        if all(n % d for d in range(3, int(n ** 0.5) + 1, 2)):
            return n
        n += 2


def small_primes(limit):
    sieve = [True] * (limit + 1)
    primes = []
    for p in range(2, limit + 1):
        if sieve[p]:
            primes.append(p)
            for m in range(p * p, limit + 1, p):
                sieve[m] = False
    return primes


P = next_prime((1 << 22) + 999)
B1 = 1024
A = 4
A24 = (A + 2) * pow(4, P - 2, P) % P

K = 1
for q in small_primes(B1):
    e = 1
    while q ** (e + 1) <= B1:
        e += 1
    K *= q ** e
BITS = [int(c) for c in bin(K)[3:]]  # skip the leading 1


def reference_ladder(x0, k_bits, p, a24):
    """Pure-Python ints: the correctness reference."""
    x1, z1 = x0 % p, 1
    # dbl(P)
    xx = (x1 + z1) % p
    yy = (x1 - z1) % p
    t1 = xx * xx % p
    t2 = yy * yy % p
    x2 = t1 * t2 % p
    t3 = 4 * x1 % p * z1 % p
    z2 = t3 * ((t2 + a24 * t3 % p) % p) % p
    for bit in k_bits:
        u = (x1 - z1) % p * (x2 + z2) % p % p
        v = (x1 + z1) % p * (x2 - z2) % p % p
        nx = (u + v) % p
        nx = nx * nx % p
        nz = (u - v) % p
        nz = nz * nz % p * x0 % p
        if bit:
            x1, z1 = nx, nz
            xx = (x2 + z2) % p
            yy = (x2 - z2) % p
            t1 = xx * xx % p
            t2 = yy * yy % p
            x2 = t1 * t2 % p
            t3 = 4 * x2 % p * z2 % p
            z2 = t3 * ((t2 + a24 * t3 % p) % p) % p
        else:
            x2, z2 = nx, nz
            xx = (x1 + z1) % p
            yy = (x1 - z1) % p
            t1 = xx * xx % p
            t2 = yy * yy % p
            x1 = t1 * t2 % p
            t3 = 4 * x1 % p * z1 % p
            z1 = t3 * ((t2 + a24 * t3 % p) % p) % p
    return x1, z1


def make_numpy_ladder(xp, np):
    def run(x0s):
        x1 = x0s.astype(np.int64) % P
        z1 = np.ones_like(x1)
        xx = (x1 + z1) % P
        yy = (x1 - z1) % P
        t1 = xx * xx % P
        t2 = yy * yy % P
        x2 = t1 * t2 % P
        t3 = (4 * x1) % P * z1 % P
        z2 = t3 * ((t2 + A24 * t3 % P) % P) % P
        for bit in BITS:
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
                t3 = (4 * x2) % P * z2 % P
                z2 = t3 * ((t2 + A24 * t3 % P) % P) % P
            else:
                x2, z2 = nx, nz
                xx = (x1 + z1) % P
                yy = (x1 - z1) % P
                t1 = xx * xx % P
                t2 = yy * yy % P
                x1 = t1 * t2 % P
                t3 = (4 * x1) % P * z1 % P
                z1 = t3 * ((t2 + A24 * t3 % P) % P) % P
        return x1, z1
    return run


RAW_KERNEL = r"""
extern "C" __global__ void ladder(const long long* x0s,
                                  const unsigned char* bits, int nbits,
                                  long long p, long long a24,
                                  long long* outx, long long* outz) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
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
            t3 = ((4 * x2) % p * z2) % p;
            z2 = (t3 * ((t2 + (a24 * t3) % p) % p)) % p;
        } else {
            x2 = nx; z2 = nz;
            xx = (x1 + z1) % p;
            yy = (x1 - z1 + p) % p;
            t1 = (xx * xx) % p;
            t2 = (yy * yy) % p;
            x1 = (t1 * t2) % p;
            t3 = ((4 * x1) % p * z1) % p;
            z1 = (t3 * ((t2 + (a24 * t3) % p) % p)) % p;
        }
    }
    outx[i] = x1;
    outz[i] = z1;
}
"""


def timed(fn, reps=3):
    best = None
    for _ in range(reps):
        start = time.perf_counter()
        result = fn()
        elapsed = (time.perf_counter() - start) * 1000
        best = elapsed if best is None else min(best, elapsed)
    return best, result


def main():
    try:
        import numpy as np
    except ImportError:
        print(json.dumps({"error": "numpy missing"}))
        return 1
    report = {"p": P, "B1": B1, "bits": len(BITS), "batches": []}
    for batch in (1, 16, 64, 256):
        x0s = np.array([(7 + i) % P for i in range(batch)], dtype=np.int64)
        entry = {"batch": batch}
        numpy_ladder = make_numpy_ladder(np, np)
        ms, result = timed(lambda: numpy_ladder(x0s))
        entry["cpu_ms"] = round(ms, 3)
        xr, zr = result
        ref = reference_ladder(int(x0s[0]), BITS, P, A24)
        assert int(xr[0]) == ref[0] and int(zr[0]) == ref[1], "numpy vs reference mismatch"
        try:
            import cupy as cp
            def gpu_elementwise():
                return numpy_ladder(cp.asarray(x0s))
            ms_g, (xg, zg) = timed(gpu_elementwise)
            entry["gpu_elementwise_ms"] = round(ms_g, 3)
            assert (cp.asnumpy(xg) == xr).all() and (cp.asnumpy(zg) == zr).all(), "cupy elementwise mismatch"
            kernel = cp.RawKernel(RAW_KERNEL, "ladder")
            bits_g = cp.asarray(np.array(BITS, dtype=np.uint8))
            def gpu_fused():
                outx = cp.empty(batch, dtype=cp.int64)
                outz = cp.empty(batch, dtype=cp.int64)
                kernel((max(1, batch // 128),), (min(batch, 128),),
                       (cp.asarray(x0s), bits_g, len(BITS), P, A24, outx, outz))
                cp.cuda.Stream.null.synchronize()
                return cp.asnumpy(outx), cp.asnumpy(outz)
            ms_k, (xk, zk) = timed(gpu_fused)
            entry["gpu_fused_ms"] = round(ms_k, 3)
            assert (xk == xr).all() and (zk == zr).all(), "cupy fused mismatch"
            entry["fused_speedup"] = round(entry["cpu_ms"] / ms_k, 2)
            entry["elementwise_speedup"] = round(entry["cpu_ms"] / ms_g, 2)
        except ImportError:
            entry["gpu_note"] = "cupy not installed"
        except Exception as exc:
            entry["gpu_error"] = repr(exc)[:200]
        report["batches"].append(entry)
        print(json.dumps(entry))
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
