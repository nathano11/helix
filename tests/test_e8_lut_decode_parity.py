"""CPU-only parity test for the proposed E8 2-bit *LUT decode* (NOT wired into the runtime).

The live decode (`blackwell_triton_kernels._triton_e8_2bit_gemv_kernel`, and the per-expert variants in
`qwen4_e8_native_runtime`) recomputes a Conway-Sloane Voronoi snap for every 8-weight block (~150 PTX
instructions / weight).  The proposal replaces it by a 65,536 x 8 int8 table (half-unit coordinates) indexed by
the 16-bit code.  This test proves, with the *repo's own kernel as oracle* and the Triton CPU interpreter
(`TRITON_INTERPRET=1`, no GPU), that:

  1. every table entry probed from the live kernel is half-integer exact and fits int4/int8;
  2. a LUT GEMV kernel reproduces the live kernel's output (shift != 0 included, speculative batch B=1..4,
     per-expert shift added in-loop: `lut*0.5 + shift` is bit-identical to `snap + shift`);
  3. (opt-in, slow ~5 min) the full 65,536-entry table is exact and has 65,536 distinct vectors.

It runs in a subprocess because `TRITON_INTERPRET` must be set before triton is imported.  It is skipped when
torch/triton are unavailable (the default system Python has neither); point `HELIX_TEST_TRITON_PYTHON` at a
Python that has them (e.g. the helix-blackwell venv).  Full-table check: `HELIX_E8_LUT_FULL=1`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = os.environ.get("HELIX_TEST_TRITON_PYTHON") or sys.executable

_CHILD = r'''
import json, os, sys
os.environ["TRITON_INTERPRET"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
FULL = sys.argv[2] == "1"
import numpy as np, torch, triton, triton.language as tl
import qwen_learning.blackwell_triton_kernels as K

base_kernel = K._triton_e8_2bit_gemv_kernel
BM = 16


@triton.jit
def e8_lut_gemv(codes_ptr, lut_ptr, row_scales_ptr, x_ptr, y_ptr, M, b_per_row, shift_val, stride_cm, stride_xb, stride_yb,
                BLOCK_M: tl.constexpr, BATCH: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_8 = tl.arange(0, 8)
    offs_b = tl.arange(0, BATCH)
    acc = tl.zeros((BLOCK_M, BATCH), dtype=tl.float32)
    for v in range(0, b_per_row):
        code16 = tl.load(codes_ptr + offs_m * stride_cm + v, mask=mask_m, other=0).to(tl.int32) & 0xFFFF
        c = tl.load(lut_ptr + code16[:, None] * 8 + offs_8[None, :]).to(tl.float32) * 0.5 + shift_val   # == snap + shift exactly
        x8 = tl.load(x_ptr + offs_b[:, None] * stride_xb + v * 8 + offs_8[None, :]).to(tl.float32)
        acc += tl.sum(c[:, None, :] * x8[None, :, :], axis=2)
    r = tl.load(row_scales_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc * r[:, None]
    tl.store(y_ptr + offs_b[None, :] * stride_yb + offs_m[:, None], acc, mask=mask_m[:, None])


def run_base(codes, scales, x, shift, bper):
    M, B = codes.shape[0], x.shape[0]
    y = torch.zeros((B, M), dtype=torch.float32)
    d = torch.zeros(1, dtype=torch.float32)
    base_kernel[((M + BM - 1) // BM, B)](codes, scales, x, d, d, d, y, M, bper, 1, shift, 0.0, codes.stride(0), x.stride(0), 0, 0, y.stride(0),
                                         BLOCK_M=BM, BLOCK_R=16, HAS_TOWER=False, HAS_BIAS=False, HAS_CUBIC=False)
    return y


def probe_lut(code_list):
    """Probe decode(code) for the given 16-bit codes using the live kernel with unit vectors (scale 1, shift 0)."""
    n = len(code_list)
    codes = torch.from_numpy(np.array(code_list, dtype=np.uint16).view(np.int16).reshape(n, 1).copy())
    sc = torch.ones(n, dtype=torch.float16)
    cols = []
    for j in range(8):
        e = torch.zeros((1, 8), dtype=torch.float32); e[0, j] = 1.0
        cols.append(run_base(codes, sc, e, 0.0, 1)[0])
    return torch.stack(cols, dim=1)   # (n, 8) float32


out = {}
rng = np.random.default_rng(7)
edge = [0, 1, 0xFFFF, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x8000, 0x7FFF, 0x1234, 0xBEEF, 0x0F0F]
rand = rng.integers(0, 65536, size=1012).tolist()
used = sorted(set(edge + rand))
vals = probe_lut(used)
half = vals * 2.0
out["probe_n"] = len(used)
out["half_integer_exact"] = bool(torch.equal(half, torch.round(half)))
out["half_range"] = [float(half.min()), float(half.max())]
out["fits_int4"] = bool(half.min() >= -8 and half.max() <= 7)

# sparse LUT: full-size table, only probed rows filled (every code used below is probed)
lut = torch.zeros((65536, 8), dtype=torch.int8)
lut[torch.tensor(used)] = half.to(torch.int8)

# parity vs live kernel on random weights drawn from the probed code set (shift != 0, B=1..4)
M, bper = 48, 12
pick = rng.choice(np.array(used), size=(M, bper))
codes = torch.from_numpy(pick.astype(np.uint16).view(np.int16).copy())
scales = (torch.rand(M) * 0.1 + 0.01).to(torch.float16)
worst = 0.0
for B in (1, 2, 4):
    for shift in (0.0, 0.37):
        x = torch.randn((B, 8 * bper))
        yb = run_base(codes, scales, x, shift, bper)
        yl = torch.zeros((B, M), dtype=torch.float32)
        e8_lut_gemv[((M + BM - 1) // BM,)](codes, lut, scales, x, yl, M, bper, shift, codes.stride(0), x.stride(0), yl.stride(0), BLOCK_M=BM, BATCH=B)
        rel = float((yb - yl).abs().max() / yb.abs().max())
        worst = max(worst, rel)
out["parity_worst_rel_err"] = worst

if FULL:
    allv = probe_lut(list(range(65536)))
    h = allv * 2.0
    out["full_exact"] = bool(torch.equal(h, torch.round(h)))
    out["full_distinct"] = len({tuple(r) for r in allv.tolist()})
print("RESULT " + json.dumps(out))
'''


def _probe(py: str) -> bool:
    try:
        r = subprocess.run([py, "-c", "import torch, triton"], capture_output=True, timeout=120)
        return r.returncode == 0
    except Exception:
        return False


@unittest.skipUnless(_probe(PY), "needs a Python with torch + triton (set HELIX_TEST_TRITON_PYTHON)")
class TestE8LutDecodeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        full = "1" if os.environ.get("HELIX_E8_LUT_FULL") == "1" else "0"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([PY, "-B", "-c", _CHILD, str(REPO), full], capture_output=True, text=True, env=env, timeout=1500)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if line is None:
            raise RuntimeError(f"child failed rc={p.returncode}: {(p.stderr or p.stdout)[-800:]}")
        cls.res = json.loads(line[len("RESULT "):])
        cls.full = full == "1"

    def test_probed_entries_are_half_integer_and_int4(self):
        self.assertGreaterEqual(self.res["probe_n"], 1000)
        self.assertTrue(self.res["half_integer_exact"])
        self.assertTrue(self.res["fits_int4"], self.res["half_range"])

    def test_lut_gemv_matches_live_kernel(self):
        # Same op order as the live kernel => expected exactly 0.0 (GB10 G3 measured 0.0); allow fp32 reduction-order slack.
        self.assertLess(self.res["parity_worst_rel_err"], 1e-6)

    @unittest.skipUnless(os.environ.get("HELIX_E8_LUT_FULL") == "1", "set HELIX_E8_LUT_FULL=1 (~5 min)")
    def test_full_table_exact_and_injective(self):
        self.assertTrue(self.res["full_exact"])
        self.assertEqual(self.res["full_distinct"], 65536)


if __name__ == "__main__":
    unittest.main()
