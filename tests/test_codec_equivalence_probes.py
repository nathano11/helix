"""Falsifiable CPU probes behind the codec-registry findings (docs/REGISTRIES.md section 5).

* ``torch_int2.decode_int2`` decodes exactly the byte layout ``packed_int2._pack_2bit_codes`` writes
  (census open question 5).
* The FP8-E4M3 "copies" are NOT interchangeable: ties-to-even (torch / hlx) vs ties-up (uva numpy)
  vs ties-down (iqhq positive encoder).  This is a *characterisation* test: when someone dedupes the
  FP8 encoders they must either keep these behaviours or consciously change this test with a
  cross-decode parity report.  Small random tensors, CPU only, well under a second each.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # AGENTS.md: CPU only
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("shape", [(1, 4), (3, 8), (5, 7), (2, 13), (64, 128)])
def test_torch_int2_decodes_the_packed_int2_layout(shape):
    from qwen_learning import packed_int2 as P
    from qwen_learning import torch_int2 as T

    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, size=shape).astype(np.uint8)
    rows = [np.frombuffer(P._pack_2bit_codes(codes[r]), dtype=np.uint8) for r in range(shape[0])]
    packed = torch.from_numpy(np.stack(rows))
    levels = torch.tensor([0.0, 1.0, 2.0, 3.0])
    decoded = T.decode_int2(packed, levels, count=shape[1]).to(torch.int64).numpy()
    assert np.array_equal(decoded, codes.astype(np.int64))
    for r in range(shape[0]):                           # and the numpy unpacker agrees too
        unpacked = P._unpack_2bit_codes(P._pack_2bit_codes(codes[r]), (shape[1],), levels=np.arange(4, dtype=np.float32))
        assert np.array_equal(np.asarray(unpacked).astype(np.int64), codes[r].astype(np.int64))


def _fp8_reference_codes(x32):
    return torch.from_numpy(np.ascontiguousarray(x32, dtype=np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def _tie_inputs():
    codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    vals = torch.from_numpy(codes).view(torch.float8_e4m3fn).to(torch.float64).numpy()
    pos = np.sort(np.unique(vals[(vals >= 0) & (vals <= 448)]))
    mids = (pos[:-1] + pos[1:]) / 2.0
    mids = mids[(mids > 0) & (mids < 448)]
    row = np.zeros(128, dtype=np.float32)
    row[:mids.size] = mids[:128]
    row[0] = 448.0                                    # anchor so the per-row scale is exactly 1
    return np.stack([row, row]).astype(np.float32), mids


def test_hlx_fp8_encoder_matches_torch_cast_on_ties_and_random():
    from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import quantize_ocp_fp8_e4m3fn_f64

    ties, _ = _tie_inputs()
    rand = np.random.default_rng(0).standard_normal((16, 128)).astype(np.float32)
    for x in (ties, rand):
        codes, scales = quantize_ocp_fp8_e4m3fn_f64(x)
        s = np.asarray(scales, dtype=np.float64).reshape(x.shape[0], 1)
        scaled = (x.astype(np.float64) / s).clip(-448, 448).astype(np.float32)
        assert np.array_equal(np.asarray(codes, dtype=np.uint8), _fp8_reference_codes(scaled))


def test_uva_numpy_fp8_encoder_breaks_ties_upward_unlike_torch():
    from qwen_learning.blackwell_elastic_vram_uva_engine import quantize_fp8_e4m3fn_np

    ties, mids = _tie_inputs()
    codes, scales = quantize_fp8_e4m3fn_np(ties, group_size=0, scale_dtype="fp32")
    s = np.asarray(scales, dtype=np.float64).reshape(ties.shape[0], -1)[:, :1]
    ref = _fp8_reference_codes((ties.astype(np.float64) / s).clip(-448, 448).astype(np.float32))
    differing = int((np.asarray(codes, dtype=np.uint8) != ref).sum())
    assert differing > 0, "uva FP8 encoder now agrees with torch on ties: update docs/REGISTRIES.md section 5"
    assert differing <= ties.shape[0] * mids.size       # only the tie columns may differ


def test_iqhq_positive_encoder_breaks_ties_downward_unlike_torch():
    from qwen_learning.blackwell_iqhq_to_speedpack_compiler import _encode_fp8_positive_u8_np

    _, mids = _tie_inputs()
    codes, _deq = _encode_fp8_positive_u8_np(mids.astype(np.float32))
    ref = _fp8_reference_codes(mids.astype(np.float32))
    codes = np.asarray(codes, dtype=np.uint8)
    diff = codes.astype(np.int64) - ref.astype(np.int64)
    assert (diff != 0).any(), "iqhq positive FP8 encoder now agrees with torch on ties"
    assert set(np.unique(diff)) <= {-1, 0}              # ties-down vs torch's ties-to-even: never above
