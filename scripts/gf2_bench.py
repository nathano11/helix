"""Benchmark complete GF(2) bases on actual SIQS and NFS relation rows.

Run from the project root with python -m scripts.gf2_bench. Optionally pass
--rust-library PATH to compare the two Homonculus C ABI implementations.
"""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np

from qwen_learning import nfs_scaffold, siqs
from qwen_learning.gf2 import dependency_masks
from qwen_learning.vendor.reimann_mpqs import _gf2_kernel_combinations


def relation_cases():
    def capture(module, solver, *args, **opts):
        saved = []

        def collect(rows, **unused):
            saved.extend(rows)
            return iter(())

        with patch.object(module, "dependency_masks", collect):
            solver(*args, **opts)
        if not saved:
            raise RuntimeError("Solver did not reach linear algebra")
        return saved

    yield "siqs97", capture(siqs, siqs.siqs, 281474976710677 * 281474993487889,
                            B=8000, M=1 << 16, max_a=600)
    yield "nfs39", capture(nfs_scaffold, nfs_scaffold.nfs, 8193**3 + 8193 + 1,
                           d=3, rational_lim=200, algebraic_lim=500,
                           a_bound=24000, b_bound=1000)


def list_masks(rows):
    for vec in _gf2_kernel_combinations(rows):
        yield int.from_bytes(np.packbits(vec, bitorder="little"), "little")


def native_masks(rows, library, block):
    nr, nc = len(rows), len(rows[0])
    nw, cw = (nc + 63) // 64, (nr + 63) // 64
    matrix = np.zeros((nr, nw), dtype=np.uint64)
    source = np.frombuffer(b"".join(bytes(row) for row in rows), dtype=np.uint8).reshape(nr, nc)
    bits = np.packbits(source, axis=1, bitorder="little")
    matrix.view(np.uint8)[:, :bits.shape[1]] = bits
    identity = np.zeros((nr, cw), dtype=np.uint64)
    indices = np.arange(nr, dtype=np.uint64)
    identity[indices, indices >> 6] = np.left_shift(np.uint64(1), indices & 63)
    used = np.zeros(nr, dtype=np.uint8)
    size = ctypes.c_size_t
    u64 = ctypes.POINTER(ctypes.c_uint64)
    u8 = ctypes.POINTER(ctypes.c_uint8)
    kernel = library.gf2_eliminate_u64_m4ri if block else library.gf2_eliminate_u64
    kernel.argtypes = [size, size, size, size, u64, u64, u8] + ([size] if block else [])
    kernel.restype = size
    rank = kernel(nr, nc, nw, cw, matrix.ctypes.data_as(u64), identity.ctypes.data_as(u64),
                  used.ctypes.data_as(u8), *([2] if block else []))
    if rank != np.count_nonzero(used):
        raise AssertionError("Native rank disagrees with the pivot flags")
    for row in np.flatnonzero(used == 0):
        if matrix[row].any():
            raise AssertionError("Native free row still contains a nonzero coefficient")
        yield int.from_bytes(identity[row], "little")


def measure(fn, repeats):
    first, total = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        iterator = fn()
        head = next(iterator)
        first.append((time.perf_counter() - start) * 1000)
        masks = [head, *iterator]
        total.append((time.perf_counter() - start) * 1000)
    return masks, {"first_ms": round(statistics.median(first), 3),
                   "basis_ms": round(statistics.median(total), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust-library", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    library = ctypes.CDLL(str(args.rust_library.resolve())) if args.rust_library else None
    if library:
        print("library sha256", hashlib.sha256(args.rust_library.read_bytes()).hexdigest())
    for name, rows in relation_cases():
        oracle, baseline = measure(lambda: list_masks(rows), args.repeats)
        summary = {"shape": [len(rows), len(rows[0])], "nullity": len(oracle), "list": baseline}
        implementations = {"packed": lambda: dependency_masks(rows)}
        if library:
            implementations.update(rust=lambda: native_masks(rows, library, False),
                                   m4ri=lambda: native_masks(rows, library, True))
        for algorithm, implementation in implementations.items():
            masks, timing = measure(implementation, args.repeats)
            if masks != oracle:
                raise AssertionError(f"{name} {algorithm}: ordered basis differs from scalar oracle")
            summary[algorithm] = timing
        print(name, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
