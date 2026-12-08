"""Tests for the optional frontier-engine bridge (homonculus checkout)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

from qwen_learning import frontier_engines


ROOT = frontier_engines.frontier_root()


@unittest.skipIf(ROOT is None, "optional homonculus frontier checkout is not installed")
class TestFrontierEngines(unittest.TestCase):
    def test_status_reports_capabilities(self) -> None:
        status = frontier_engines.frontier_status()
        self.assertTrue(status["available"], status.get("reason"))
        self.assertEqual(Path(status["root"]), ROOT)
        engines = status["engines"]
        self.assertEqual(engines["weber_extended_polynomials"], 126)
        self.assertEqual(engines["weber_total_discriminants"], 242)
        self.assertIsInstance(engines["rust_kernels_active"], bool)
        self.assertTrue(engines["ibdwt_fft"])
        self.assertIsInstance(engines["gpu_siqs"], bool)
        self.assertIsInstance(engines["spsc_siqs"], bool)
        self.assertIsInstance(engines["ecpp_verifier"], bool)
        self.assertIsInstance(engines["gpu_ibdwt_ll"], bool)
        self.assertIsInstance(engines["gnfs"], bool)
        self.assertIsInstance(engines["gpu_block_lanczos"], bool)
        self.assertIsInstance(engines["batch_gcd"], bool)

    def test_mersenne_certificate_is_verified(self) -> None:
        out = frontier_engines.mersenne_certificate(2281)
        self.assertTrue(out["proven"])
        self.assertTrue(out["certificate_verified"])
        self.assertEqual(out["digits"], len(str(2 ** 2281 - 1)))
        self.assertIn("lucas_lehmer", str(out["method"]))

    def test_prove_prime_small(self) -> None:
        p = 633825300114114700748353858799
        out = frontier_engines.prove_prime(p, budget_s=10.0)
        self.assertTrue(out["proven"])
        self.assertTrue(out["certificate_verified"])
        self.assertEqual(out["bits"], p.bit_length())
        self.assertIn("provenance", out)

    def test_factor_small_semiprime(self) -> None:
        p = 633825300114114700748353858799
        q = 633825300114114700748353858813
        while True:
            n = p * q
            if n % p == 0:
                break
            q += 2
        out = frontier_engines.factor(n, budget_s=20.0)
        self.assertEqual(out["engine"], "homonculus:siqs_portfolio")
        self.assertEqual(out["bits"], n.bit_length())
        if out["complete"]:
            self.assertEqual(__import__("math").prod(int(f) for f in out["factors"]), n)

    def test_mersenne_safety_cap_prevents_accidental_marathon(self) -> None:
        old = os.environ.pop("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT", None)
        try:
            with self.assertRaises(ValueError):
                frontier_engines.mersenne_certificate(300_001)
            limits = frontier_engines.frontier_limits()
            self.assertEqual(limits["mersenne_exponent_cap"], 300_000)
            os.environ["HELIX_FRONTIER_MAX_MERSENNE_EXPONENT"] = "not-an-int"
            with self.assertRaises(ValueError):
                frontier_engines.frontier_limits()
        finally:
            os.environ.pop("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT", None)
            if old is not None:
                os.environ["HELIX_FRONTIER_MAX_MERSENNE_EXPONENT"] = old

    def test_unavailable_checkout_abstains_honestly(self) -> None:
        old = os.environ.get("HELIX_FRONTIER_ROOT")
        os.environ["HELIX_FRONTIER_ROOT"] = str(Path(__file__).resolve().parent / "does-not-exist")
        try:
            status = frontier_engines.frontier_status()
            self.assertFalse(status["available"])
            self.assertTrue(status["reason"])
            with self.assertRaises(frontier_engines.FrontierUnavailable):
                frontier_engines.prove_prime(101)
        finally:
            if old is None:
                os.environ.pop("HELIX_FRONTIER_ROOT", None)
            else:
                os.environ["HELIX_FRONTIER_ROOT"] = old


    def test_ecpp_certificate_verifier_rejects_tampering(self) -> None:
        hub = frontier_engines._load_hub()
        certificate = hub.prove_prime(101, time_budget_s=5.0)
        self.assertTrue(certificate.get("proven"))
        out = frontier_engines.verify_ecpp(101, certificate)
        self.assertTrue(out["verified"])
        self.assertTrue(out["certificate_verified"])
        forged = dict(certificate)
        forged["proven"] = False
        self.assertFalse(frontier_engines.verify_ecpp(101, forged)["verified"])


    def test_gpu_ibdwt_lucas_lehmer_small_exponent(self) -> None:
        status = frontier_engines.frontier_status()
        if not status.get("engines", {}).get("gpu_ibdwt_ll"):
            self.skipTest("provider GPU IBDWT is not available")
        try:
            out = frontier_engines.mersenne_gpu(1279)
        except frontier_engines.FrontierUnavailable:
            self.skipTest("no OpenCL GPU available for the provider GPU IBDWT")
        self.assertTrue(out["proven"])
        self.assertEqual(out["exponent"], 1279)
        self.assertIn("RTX", str(out.get("device") or ""))
        self.assertEqual(out["max_round_err"], 0.0)


    def test_gnfs_small_semiprime(self) -> None:
        status = frontier_engines.frontier_status()
        if not status.get("engines", {}).get("gnfs"):
            self.skipTest("provider GNFS is not available")
        out = frontier_engines.factor_gnfs(1000003 * 1000033, budget_s=30.0)
        self.assertTrue(out["complete"], out)
        self.assertEqual(sorted(out["factors"]), ["1000003", "1000033"])
        self.assertEqual(out["engine"], "homonculus:gnfs")


    def test_sparse_block_lanczos_verifies_dependencies(self) -> None:
        status = frontier_engines.frontier_status()
        if not status.get("engines", {}).get("gpu_block_lanczos"):
            self.skipTest("provider Block Lanczos is not available")
        try:
            out = frontier_engines.gf2_sparse_nullspace([[0, 1], [1, 2], [0, 2]], max_deps=4)
        except frontier_engines.FrontierUnavailable:
            self.skipTest("no OpenCL GPU available for Block Lanczos")
        self.assertTrue(out["verified"])
        self.assertEqual(out["engine"], "homonculus:gpu_block_lanczos")
        self.assertGreaterEqual(out["dependencies"], 1)
        independent = frontier_engines.gf2_sparse_nullspace([[0], [1]], max_deps=4)
        self.assertEqual(independent["dependencies"], 0)

    def test_round27_frontier_caps_and_spsc_cosieve(self) -> None:
        from unittest import mock
        import types

        # 1. Mersenne hard cap raised to 20,000,000 (Round 30 M13,466,917) + O(1) digit counts
        old = os.environ.get("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT")
        try:
            os.environ["HELIX_FRONTIER_MAX_MERSENNE_EXPONENT"] = "20000000"
            limits = frontier_engines.frontier_limits()
            self.assertEqual(limits["mersenne_exponent_cap"], 20_000_000)
            self.assertEqual(limits["mersenne_exponent_hard_cap"], 20_000_000)
            self.assertEqual(limits["spsc_max_polys_350b"], 32_000_000)
            self.assertEqual(limits["batch_gcd_max_keys"], 8_192)
            self.assertEqual(frontier_engines._mersenne_digits(3_021_377), 909_526)
            self.assertEqual(frontier_engines._mersenne_digits(13_466_917), 4_053_946)
            os.environ["HELIX_FRONTIER_MAX_MERSENNE_EXPONENT"] = "20000001"
            with self.assertRaises(ValueError):
                frontier_engines.frontier_limits()
        finally:
            if old is None:
                os.environ.pop("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT", None)
            else:
                os.environ["HELIX_FRONTIER_MAX_MERSENNE_EXPONENT"] = old

        # 2. factor_spsc passes use_cpu_cosieve=True alongside use_gpu=True and
        # allows max_polys up to 32,000,000 for >=350b targets.
        captured: list[dict] = []

        def fake_spsc(n, *, threads=None, use_u8=True, use_gpu=True,
                      use_cpu_cosieve=False, max_polys=6_000_000, time_budget_s=600.0):
            captured.append({"bits": n.bit_length(), "use_gpu": use_gpu,
                             "use_cpu_cosieve": use_cpu_cosieve, "max_polys": max_polys})
            return (None, {"backend": "rtx_gpu", "gpu_device": "RTX 5090"})

        fake_mod = types.SimpleNamespace(siqs_factor_spsc=fake_spsc)
        with mock.patch.object(frontier_engines, "_provider_module", return_value=fake_mod):
            frontier_engines.factor_spsc((1 << 329) + 15, use_gpu=True)
            frontier_engines.factor_spsc((1 << 379) + 15, use_gpu=True)
            frontier_engines.factor_spsc((1 << 379) + 15, use_gpu=False)
        self.assertEqual(captured[0]["max_polys"], 20_000_000)
        self.assertTrue(captured[0]["use_gpu"])
        self.assertTrue(captured[0]["use_cpu_cosieve"])
        self.assertEqual(captured[1]["max_polys"], 32_000_000)
        self.assertTrue(captured[1]["use_gpu"])
        self.assertTrue(captured[1]["use_cpu_cosieve"])
        self.assertFalse(captured[2]["use_gpu"])
        self.assertFalse(captured[2]["use_cpu_cosieve"])

        # 3. batch_gcd cap raised to 8,192 + live shared-factor check
        with self.assertRaises(ValueError):
            frontier_engines.batch_gcd([15] * 8_193)
        status = frontier_engines.frontier_status()
        if status.get("engines", {}).get("batch_gcd"):
            shared = 1000003
            out = frontier_engines.batch_gcd([shared * 1000033, shared * 1000037, 1000039 * 1000081])
            self.assertEqual(out["engine"], "homonculus:batch_gcd")
            self.assertEqual(out["keys"], 3)
            self.assertEqual(out["factors"].get("0"), str(shared))
            self.assertEqual(out["factors"].get("1"), str(shared))


if __name__ == "__main__":
    unittest.main()
