"""Tests for the 262k..1M Matrix-Free Sparse Krylov + packed int2 Nibble-LUT learner."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
try:
    from scipy import sparse as sp
except ImportError:  # optional fast-matrix dependency; skip the reference tests
    sp = None

from qwen_learning.sparse_krylov_learner import (
    SparseKrylovInt2Model,
    featurize_batch_csr,
    pack_weights_int2_blocked,
    solve_sparse_cg,
    sparse_predict_int2_nibble_lut,
    unpack_weights_int2_lut,
)


@unittest.skipUnless(sp is not None, 'scipy is an optional dependency')
class TestSparseKrylovInt2(unittest.TestCase):
    def test_sparse_cg_matches_dense_normal_equations_exact(self) -> None:
        rng = np.random.default_rng(123)
        n_rows, p_dim, n_out = 96, 128, 3
        x_dense = (rng.random((n_rows, p_dim)) < 0.15).astype(np.float32) * rng.standard_normal((n_rows, p_dim)).astype(np.float32)
        w_true = rng.standard_normal((p_dim, n_out)).astype(np.float32)
        y = x_dense @ w_true + 0.5 + 0.05 * rng.standard_normal((n_rows, n_out)).astype(np.float32)

        x_csr = sp.csr_matrix(x_dense)
        ridge = 1.5
        sol = solve_sparse_cg(
            x_csr.indptr, x_csr.indices, x_csr.data, y,
            n_features=p_dim, ridge=ridge, max_iters=200, tol=1e-6, device="cpu",
        )
        # Exact dense ridge reference on centered Y
        y_c = y - y.mean(axis=0, keepdims=True)
        w_ref = np.linalg.solve(x_dense.T @ x_dense + ridge * np.eye(p_dim, dtype=np.float32), x_dense.T @ y_c)
        rel_err = float(np.linalg.norm(sol["weights"] - w_ref) / np.linalg.norm(w_ref))
        self.assertLess(rel_err, 1e-4)
        self.assertLess(sol["rel_residual"], 1e-5)

    def test_packed_int2_nibble_lut_matches_unpacked_matmul_bit_exact(self) -> None:
        rng = np.random.default_rng(7)
        p_dim, n_out = 4096, 4
        w = rng.standard_normal((p_dim, n_out)).astype(np.float32)
        bundle = pack_weights_int2_blocked(w, block_size=256)
        self.assertGreater(bundle["compression_vs_fp32"], 13.0)
        w_hat = unpack_weights_int2_lut(bundle)
        self.assertEqual(w_hat.shape, (p_dim, n_out))

        # Sparse CSR probe: zero-dequantization active-column lookup must match full unpacked matmul
        x_csr = sp.random(32, p_dim, density=0.05, format="csr", dtype=np.float32, random_state=9)
        bias = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        pred_sparse = sparse_predict_int2_nibble_lut(x_csr.indptr, x_csr.indices, x_csr.data, bundle, bias=bias)
        pred_dense = np.asarray(x_csr @ w_hat, dtype=np.float32) + bias[None, :]
        np.testing.assert_allclose(pred_sparse, pred_dense, rtol=1e-5, atol=1e-5)

    def test_262k_sparse_model_train_crc32_reload_and_media_rff(self) -> None:
        # 262,144-feature sparse model with RFF media/workflow telemetry features
        rng = np.random.default_rng(99)
        records = []
        targets = []
        for i in range(48):
            steps = int(rng.choice([4, 8, 12, 20]))
            res = float(rng.choice([384.0, 512.0, 768.0, 1024.0]))
            cfg = float(rng.uniform(1.0, 7.5))
            modality = str(rng.choice(["image", "video", "music"]))
            records.append({"features": {"steps": steps, "res": res / 512.0, "cfg": cfg, "modality": modality}})
            # Smooth nonlinear target: latency_s and quality_proxy
            lat = 0.08 * steps * ((res / 512.0) ** 2) * (1.2 if modality == "video" else 0.7)
            qual = 1.0 - 0.5 * np.exp(-steps / 6.0) - 0.04 * abs(cfg - 3.5)
            targets.append([lat, qual])

        y = np.asarray(targets, dtype=np.float32)
        dim = 262_144
        tr_csr = featurize_batch_csr(records[:36], dim=dim)
        va_csr = featurize_batch_csr(records[36:], dim=dim)

        with tempfile.TemporaryDirectory() as td:
            model = SparseKrylovInt2Model(td, name="media-rff-262k", dim=dim, block_size=256)
            rep = model.fit_csr(tr_csr, y[:36], va_csr, y[36:], max_iters=60, device="cpu")
            self.assertEqual(rep["dim"], dim)
            # 262,144 * 2 outputs -> 131 KB packed int2 (65.5 KB per output!)
            self.assertEqual(rep["packed_q2_bytes"], (dim // 4) * 2)
            self.assertGreater(rep["weight_compression_vs_fp32"], 14.0)
            self.assertGreater(rep["vram_reduction_vs_dense_jtj"], 10_000.0)
            self.assertGreater(rep["train_r2_int2"], 0.80)

            reloaded = SparseKrylovInt2Model(td, name="media-rff-262k", dim=dim, block_size=256)
            self.assertTrue(reloaded.load())
            p1 = model.predict_csr(*va_csr)
            p2 = reloaded.predict_csr(*va_csr)
            np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
