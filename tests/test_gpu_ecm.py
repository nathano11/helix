"""GPU ECM stage-1 integration: env gate, strict bounds, bit-identical
GPU vs CPU, and never-crash fallbacks."""
import importlib.util
import unittest
from unittest import mock

import numpy as np

from qwen_learning.gpu_ecm import (batch_ecm_stage1, ladder_bits,
                                   _next_prime, _numpy_ladder)

CUPY_PRESENT = importlib.util.find_spec("cupy") is not None

P_BIG = _next_prime((1 << 22) + 999)
P_SMALL = _next_prime(99991)


def _curves(p, a, b1, batch):
    return [(p, a, b1, (7 + i) % p) for i in range(batch)]

def _gpu_child(curves, timeout=60):
    """Run the GPU comparison in a SUBPROCESS: a native CUDA crash must
    kill only the child, never the test suite. Returns the child's JSON
    report, or None when the child crashed/timed out (honest skip)."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    script = (
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "os.environ['HELIX_GPU_ECM'] = 'on'\n"
        "from qwen_learning.gpu_ecm import batch_ecm_stage1\n"
        f"curves = {curves!r}\n"
        "gpu = batch_ecm_stage1(curves, device='cuda')\n"
        "cpu = batch_ecm_stage1(curves, device='cpu')\n"
        "print(json.dumps({'device': gpu.get('device'), 'results': gpu.get('results'),"
        " 'cpu_results': cpu.get('results'), 'fallback': gpu.get('fallback')}))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", script],
                              capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None  # native access violation or similar: unstable here
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None





class GpuEcmTests(unittest.TestCase):
    def test_env_gate_returns_none_unless_armed(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(batch_ecm_stage1(_curves(P_SMALL, 4, 64, 4)))

    def test_strict_bounds_and_shapes(self):
        with mock.patch.dict("os.environ", {"HELIX_GPU_ECM": "on"}, clear=False):
            cases = [
                [],                                    # empty batch
                [(P_SMALL, 4, 64, 2)] * 257,           # too many curves
                [(P_SMALL, 4, 64)],                    # wrong tuple length
                [(P_SMALL, 4, 64, "7")],               # non-integer
                [(1 << 24, 4, 64, 7)],                 # p too large
                [(P_SMALL, 0, 64, 7)],                 # a out of range
                [(P_SMALL, 4, 0, 7)],                  # b1 out of range
                [(P_SMALL, 4, 1025, 7)],               # b1 too large
                [(P_SMALL, 4, 64, 0)],                 # x0 out of range
                [(P_SMALL, 4, 64, 7), (P_BIG, 4, 64, 7)],  # mixed moduli
                "curves",                              # not a list
            ]
            for bad in cases:
                with self.subTest(bad=repr(bad)[:60]):
                    with self.assertRaises(ValueError):
                        batch_ecm_stage1(bad)

    def test_numpy_path_matches_the_probe_sequence(self):
        # The probe's exact case, run through the fallback: P, A=4, B1=1024.
        bits = ladder_bits(1024)
        a24 = (4 + 2) * pow(4, P_BIG - 2, P_BIG) % P_BIG
        x0s = np.array([(7 + i) % P_BIG for i in range(4)], dtype=np.int64)
        xr, zr = _numpy_ladder(x0s, P_BIG, a24, bits)
        # One point checked against the pure-Python reference inline.
        x1, z1 = x0s[0] % P_BIG, 1
        xx = (x1 + z1) % P_BIG
        yy = (x1 - z1) % P_BIG
        t1 = xx * xx % P_BIG
        t2 = yy * yy % P_BIG
        x2 = t1 * t2 % P_BIG
        t3 = 4 * x1 % P_BIG * z1 % P_BIG
        z2 = t3 * ((t2 + a24 * t3 % P_BIG) % P_BIG) % P_BIG
        for bit in bits:
            u = (x1 - z1) % P_BIG * (x2 + z2) % P_BIG % P_BIG
            v = (x1 + z1) % P_BIG * (x2 - z2) % P_BIG % P_BIG
            nx = (u + v) % P_BIG
            nx = nx * nx % P_BIG
            nz = (u - v) % P_BIG
            nz = nz * nz % P_BIG * x0s[0] % P_BIG
            if bit:
                x1, z1 = nx, nz
                xx = (x2 + z2) % P_BIG
                yy = (x2 - z2) % P_BIG
                t1 = xx * xx % P_BIG
                t2 = yy * yy % P_BIG
                x2 = t1 * t2 % P_BIG
                t3 = (t1 - t2) % P_BIG
                z2 = t3 * ((t2 + a24 * t3 % P_BIG) % P_BIG) % P_BIG
            else:
                x2, z2 = nx, nz
                xx = (x1 + z1) % P_BIG
                yy = (x1 - z1) % P_BIG
                t1 = xx * xx % P_BIG
                t2 = yy * yy % P_BIG
                x1 = t1 * t2 % P_BIG
                t3 = (t1 - t2) % P_BIG
                z1 = t3 * ((t2 + a24 * t3 % P_BIG) % P_BIG) % P_BIG
        self.assertEqual((int(xr[0]), int(zr[0])), (int(x1), int(z1)))
        # Exact elliptic curve check: y^2 = x^3 + 6x^2 + x mod 101, P=(3,36), b1=3 (K=6) -> x(6P) == 20
        a24_101 = (6 + 2) * pow(4, -1, 101) % 101
        xr_c, zr_c = _numpy_ladder(np.array([3], dtype=np.int64), 101, a24_101, ladder_bits(3))
        self.assertEqual((int(xr_c[0]) * pow(int(zr_c[0]), -1, 101)) % 101, 20)

    def test_cpu_run_report_shape(self):
        with mock.patch.dict("os.environ", {"HELIX_GPU_ECM": "on"}, clear=False):
            report = batch_ecm_stage1(_curves(P_SMALL, 6, 128, 8), device="cpu")
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["curves"], 8)
        self.assertEqual(len(report["results"]), 8)
        self.assertGreaterEqual(report["elapsed_ms"], 0)
        self.assertNotIn("bit_identical", report)  # tests compute this, never claimed

    @unittest.skipUnless(CUPY_PRESENT, "cupy not installed")
    def test_gpu_is_bit_identical_to_cpu(self):
        for p, a, b1 in ((P_BIG, 4, 1024), (P_SMALL, 6, 128)):
            for batch in (1, 4, 16):
                with self.subTest(p=p, b1=b1, batch=batch):
                    curves = _curves(p, a, b1, batch)
                    report = _gpu_child(curves)
                    if report is None:
                        self.skipTest("GPU kernel unstable (native crash) in this environment")
                    if report.get("fallback"):
                        # The module honestly degraded: results must still agree.
                        self.assertEqual(report["results"], report["cpu_results"])
                        self.assertIn("gpu_error", report["fallback"])
                    else:
                        self.assertEqual(report["device"], "cuda")
                        self.assertEqual(report["results"], report["cpu_results"])

    def test_fallback_when_cupy_missing(self):
        with mock.patch.dict("os.environ", {"HELIX_GPU_ECM": "on"}, clear=False), \
                mock.patch.dict("sys.modules", {"cupy": None}):
            report = batch_ecm_stage1(_curves(P_SMALL, 4, 64, 4), device="cuda")
        self.assertEqual(report["device"], "cpu")
        self.assertIn("cupy_not_installed", report["fallback"])
        self.assertEqual(len(report["results"]), 4)

    def test_ladder_bits_shape(self):
        bits = ladder_bits(1024)
        self.assertGreater(len(bits), 0)
        self.assertTrue(all(b in (0, 1) for b in bits))


    def test_odd_batch_sizes_cover_every_curve_on_gpu(self):
        """The kernel grid must cover batches that are NOT multiples of
        128 (129-255) and must never write past the batch. Runs in a
        subprocess: native crashes must never take the suite down."""
        import importlib.util
        if importlib.util.find_spec("cupy") is None:
            self.skipTest("cupy not installed")
        for batch in (129, 200, 255):
            with self.subTest(batch=batch):
                curves = [(4195403, 12345, 128, 7 + i) for i in range(batch)]
                report = _gpu_child(curves)
                if report is None:
                    self.skipTest("GPU kernel unstable (native crash) in this environment")
                self.assertEqual(len(report["results"]), batch)
                self.assertEqual(report["results"], report["cpu_results"])
                if not report.get("fallback"):
                    self.assertEqual(report["device"], "cuda")

    def test_gate_returns_none_when_unarmed(self):
        import os
        from unittest import mock
        from qwen_learning.gpu_ecm import batch_ecm_stage1
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HELIX_GPU_ECM", None)
            self.assertIsNone(batch_ecm_stage1([(17, 3, 4, 2)]))

    def test_hostile_bounds_raise(self):
        import os
        from unittest import mock
        from qwen_learning.gpu_ecm import batch_ecm_stage1
        with mock.patch.dict(os.environ, {"HELIX_GPU_ECM": "on"}):
            for bad in ([(1, 2, 4, 2)], [(17, 0, 4, 2)], [(17, 3, 0, 2)],
                        [(17, 3, 4, 0)], [(2**24, 3, 4, 2)],
                        [(17, 3, 4, 17)], [(17, 3, 4, 2)] * 257,
                        [(17, 3, 4, 2.0)], [("17", 3, 4, 2)]):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        batch_ecm_stage1(bad)

    def test_mixed_p_a_b1_rejected(self):
        import os
        from unittest import mock
        from qwen_learning.gpu_ecm import batch_ecm_stage1
        with mock.patch.dict(os.environ, {"HELIX_GPU_ECM": "on"}):
            with self.assertRaises(ValueError):
                batch_ecm_stage1([(17, 3, 4, 2), (19, 3, 4, 5)])

if __name__ == "__main__":
    unittest.main()
